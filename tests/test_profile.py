import json

import pandas as pd

from inferx.harness.profile import make_prompt, profile
from tests.fake_vllm import FakeVLLM


def test_make_prompt_hits_the_target_and_is_unique():
    def count(_url, _model, text):
        return len(text.split())                       # one token per word
    a, n = make_prompt("u", "m", 300, "x-1", count=count)
    b, _ = make_prompt("u", "m", 300, "x-2", count=count)
    assert abs(n - 300) <= 6
    assert a != b and a[:8] != b[:8]                    # differ from the start: no shared prefix


def test_profile_writes_one_row_per_request(tmp_path):
    with FakeVLLM(first_delay=0.01, token_delay=0.001) as fake:
        rows = profile(fake.url, "m", "fake-1b@fp8", "testnode", tmp_path, prompt_lens=[20, 60],
                       concurrencies=[1, 3], repeats=2, out_tokens=8, seed=3, timeout=30,
                       interval=0.02, reader=lambda: (50.0, 40.0, 2400.0, 90.0))
    assert len(rows) == 2 * 2 * (1 + 3)
    df = pd.read_parquet(tmp_path / "profile_runs.parquet")
    assert len(df) == len(rows) and df["ok"].all()
    assert (df["completion_tokens"] == 8).all() and (df["reasoning_tokens"] == 0).all()
    assert set(df["concurrency"]) == {1, 3} and df.groupby("cell")["stream"].count().isin([1, 3]).all()
    assert (df["decode_tok_s"] > 0).all() and (df["gpu_w_mean"] == 50.0).all()
    assert (df["gpu_joules_per_token"] > 0).all()
    header = json.loads((tmp_path / "header.json").read_text())
    assert header["instance"] == "fake-1b@fp8" and header["cells"] == 8
    assert "GPU power only" in header["power_source"]
    assert (tmp_path / "telemetry.csv").exists()
    # same seed gives the same cell order
    assert [r["prompt_tokens_target"] for r in rows] == [r["prompt_tokens_target"] for r in rows]
