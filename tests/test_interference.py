import pandas as pd
import pytest

from inferx.harness.interference import Target, measure, run_phase
from tests.fake_vllm import FakeVLLM


def test_target_parse():
    t = Target.parse("a@fp8=http://localhost:8201=Qwen/A")
    assert (t.instance, t.url, t.model) == ("a@fp8", "http://localhost:8201", "Qwen/A")
    with pytest.raises(ValueError):
        Target.parse("a@fp8=http://x")


def test_run_phase_counts_only_finished_requests():
    with FakeVLLM(first_delay=0.0, token_delay=0.002) as fake:
        out = run_phase([Target("a@fp8", fake.url, "m")], level=2, duration=0.5, out_tokens=10, tag="t")
    d = out["a@fp8"]
    assert d["failed"] == 0 and d["tokens"] > 0 and d["tokens"] % 10 == 0
    assert len(d["stream_rates"]) == 2 and d["tok_s_per_stream"] > 50
    prompts = [r["messages"][0]["content"] for r in fake.server.requests]
    assert len(set(prompts)) == len(prompts)            # every request unique: no prefix-cache hits


def test_measure_writes_rows_for_every_mix(tmp_path):
    with FakeVLLM(0.0, 0.002) as a, FakeVLLM(0.0, 0.004) as b, FakeVLLM(0.0, 0.002) as c:
        targets = [Target("a@fp8", a.url, "m"), Target("b@fp8", b.url, "m"), Target("c@fp8", c.url, "m")]
        rows = measure(targets, levels=[1], duration=0.4, out_tokens=10, repeats=1, mix_sizes=[2, 3],
                       node="testnode", out_dir=tmp_path,
                       sampler_args={"interval": 0.02, "reader": lambda: (20.0, 40.0, 2400.0, 90.0)})
    df = pd.read_parquet(tmp_path / "interference.parquet")
    assert len(df) == len(rows) == 3 * 2 + 3            # three pairs and one triple
    assert set(df["mix_size"]) == {2, 3} and (df["failed_requests"] == 0).all()
    assert (df["slowdown"] > 0).all() and df["slowdown"].notna().all()
    fast = df[df.instance_id == "a@fp8"]["tok_s_alone"].mean()
    slow = df[df.instance_id == "b@fp8"]["tok_s_alone"].mean()
    assert fast > slow


def test_failed_requests_are_counted_not_fatal():
    with FakeVLLM(fail_with="boom") as fake:
        out = run_phase([Target("a@fp8", fake.url, "m")], level=1, duration=0.5, out_tokens=10, tag="t")
    assert out["a@fp8"]["failed"] >= 1 and out["a@fp8"]["tokens"] == 0
    assert out["a@fp8"]["tok_s_per_stream"] != out["a@fp8"]["tok_s_per_stream"]      # NaN
