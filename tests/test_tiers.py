import os
import sys

import pandas as pd
import pytest

from inferx.harness import tiers
from inferx.serving import vllm_proc as vp

SPEC = vp.ServerSpec(repo="Qwen/Fake-1B", port=8299, gpu_fraction=0.25)


def test_docker_cmd_is_local_only_and_pinned():
    cmd = SPEC.docker_cmd()
    assert "127.0.0.1:8299:8000" in cmd and "--enable-sleep-mode" in cmd
    assert cmd[cmd.index("--max-num-seqs") + 1] == "32"
    assert any(c.startswith("vllm/vllm-openai@sha256:") for c in cmd)      # digest, never a moving tag
    assert not any(c.startswith("0.0.0.0") for c in cmd)
    assert "--quantization" not in cmd
    quant = vp.ServerSpec(repo="x/y", port=1, gpu_fraction=0.2, quantization="fp8_per_tensor").docker_cmd()
    assert quant[-2:] == ["--quantization", "fp8_per_tensor"]
    with pytest.raises(ValueError):
        vp.ServerSpec(repo="x/y", port=1, gpu_fraction=1.5).docker_cmd()


def test_sleep_level_is_checked():
    with pytest.raises(ValueError):
        vp.sleep(SPEC, 3)


@pytest.mark.skipif(sys.platform != "linux", reason="posix_fadvise is Linux only")
def test_evict_file_cache_counts_bytes(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(os.urandom(4096))
    assert vp.evict_file_cache([f]) == 4096


def test_run_walks_every_tier_and_records_memory(tmp_path):
    state = {"avail": 90.0, "evictions": 0}
    effect = {"start_cold": -40, "sleep1": +10, "wake1": -10, "sleep2": +40, "wake2": -40,
              "stop": +40, "start_warm": -40, "stop_final": +40}

    def fake_steps(spec, evict):
        def make(name):
            def act():
                if name == "start_cold":
                    evict()
                state["avail"] += effect[name]
                return 1.5
            return act
        return [(n, make(n), n in ("start_cold", "wake1", "wake2", "start_warm")) for n in effect]

    def evict():
        state["evictions"] += 1
        return 0

    rows = tiers.run(SPEC, "fake-1b@fp8", "testnode", tmp_path, repeats=2, settle=0,
                     mem=lambda: {"MemAvailable": state["avail"], "MemFree": 1.0, "Cached": 5.0},
                     step_fn=fake_steps, probe_fn=lambda spec: 0.2, evict=evict,
                     sampler_args={"interval": 0.01, "reader": lambda: (30.0, 40.0, 2400.0, 90.0)})
    df = pd.read_parquet(tmp_path / "swap_events.parquet")
    assert len(df) == len(rows) == 16 and state["evictions"] == 2
    assert list(df["transition"][:8]) == list(effect)
    assert df.loc[df.transition == "sleep2", "mem_delta_gb"].tolist() == [40.0, 40.0]
    assert df.loc[df.transition == "sleep1", "first_request_s"].isna().all()
    assert (df.loc[df.transition == "wake2", "first_request_s"] == 0.2).all()
    assert state["avail"] == 90.0                      # every repeat ends where it began
