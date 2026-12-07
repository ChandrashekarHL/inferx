"""P1: what each swap transition costs on this node (plan sections 5.6 and 8).

    python -m inferx.harness.tiers --repo Qwen/Qwen3.6-35B-A3B-FP8 --instance qwen3.6-35b-a3b@fp8 \
        --port 8201 --fraction 0.40 --out data/p1/<run-id> --repeats 5

One repeat walks the instance through every tier:
    start_cold -> sleep1 -> wake1 -> sleep2 -> wake2 -> stop -> start_warm -> stop
and records seconds, GPU joules and available memory before and after each step, plus the time of the
first request after the step (a transition is only finished when the model answers again).
Run it as ONE run-job job: it starts and stops its own container.
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

from ..serving import vllm_proc as vp
from .client import build_body, chat
from .header import collect, write
from .telemetry import Sampler


def meminfo() -> dict[str, float]:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemAvailable", "MemFree", "Cached"):
            out[k] = int(v.split()[0]) / 1048576
    return out


def probe(spec: vp.ServerSpec) -> float:
    """Seconds for one short request; raises if the model does not answer."""
    r = chat(spec.url, build_body(spec.repo, [{"role": "user", "content": "Reply with the word ok."}],
                                  max_tokens=8, thinking=0, temperature=0.0), timeout=600, keep_text=False)
    if not r.ok:
        raise RuntimeError(f"model did not answer after transition: {r.error}")
    return r.e2e_s


def steps(spec: vp.ServerSpec, evict: Callable[[], int]) -> list[tuple[str, Callable[[], float], bool]]:
    """(name, action returning seconds, model should answer afterwards)."""
    def start_cold() -> float:
        evict()
        return vp.start(spec)
    return [
        ("start_cold", start_cold, True),
        ("sleep1", lambda: vp.sleep(spec, 1), False),
        ("wake1", lambda: vp.wake(spec, 1), True),
        ("sleep2", lambda: vp.sleep(spec, 2), False),
        ("wake2", lambda: vp.wake(spec, 2), True),
        ("stop", lambda: vp.stop(spec), False),
        ("start_warm", lambda: vp.start(spec), True),
        ("stop_final", lambda: vp.stop(spec), False),
    ]


def run(spec: vp.ServerSpec, instance: str, node: str, out_dir: Path, repeats: int, settle: float,
        mem: Callable[[], dict[str, float]] = meminfo, step_fn=steps, probe_fn=probe,
        evict: Callable[[], int] | None = None, sampler_args: dict | None = None) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if evict is None:
        def evict() -> int:
            return vp.evict_file_cache(vp.snapshot_files(spec))
    write(out_dir / "header.json", collect(node, "p1", {
        "instance": instance, "repo": spec.repo, "gpu_fraction": spec.gpu_fraction, "repeats": repeats,
        "settle_s": settle, "cold_method": "posix_fadvise(DONTNEED) on this model's files only"}))
    rows: list[dict] = []
    with Sampler(csv_path=out_dir / "telemetry.csv", **(sampler_args or {})) as sampler:
        for rep in range(repeats):
            for name, action, answers in step_fn(spec, evict):
                before = mem()
                t0 = time.time()
                seconds = action()
                t1 = time.time()
                first = probe_fn(spec) if answers else float("nan")
                after = mem()
                time.sleep(settle)                      # memory can keep moving after the call returns
                settled = mem()
                win = sampler.window(t0, t1)
                rows.append({
                    "instance_id": instance, "node": node, "transition": name, "repeat": rep,
                    "seconds": seconds, "first_request_s": first, "gpu_joules": win.gpu_joules,
                    "gpu_w_mean": win.gpu_w_mean,
                    "mem_before_gb": before["MemAvailable"], "mem_after_gb": after["MemAvailable"],
                    "mem_settled_gb": settled["MemAvailable"], "file_cache_before_gb": before["Cached"],
                    "file_cache_after_gb": settled["Cached"],
                    "mem_delta_gb": settled["MemAvailable"] - before["MemAvailable"],
                })
                print(f"[rep {rep}] {name:11s} {seconds:7.1f} s  first request {first:6.2f} s  "
                      f"available {before['MemAvailable']:6.1f} -> {settled['MemAvailable']:6.1f} GB", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_parquet(out_dir / "swap_events.parquet", index=False)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--node", default="spark")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--settle", type=float, default=10.0)
    a = ap.parse_args()
    spec = vp.ServerSpec(repo=a.repo, port=a.port, gpu_fraction=a.fraction)
    if vp.running(spec):
        raise SystemExit(f"{spec.name} is already running; stop it first")
    try:
        run(spec, a.instance, a.node, a.out, a.repeats, a.settle)
    finally:
        if vp.running(spec):
            vp.stop(spec)


if __name__ == "__main__":
    main()
