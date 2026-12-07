"""P4: how much each instance slows down when other instances generate at the same time.

    python -m inferx.harness.interference --target qwen3.6-35b-a3b@fp8=http://localhost:8201=Qwen/Qwen3.6-35B-A3B-FP8 \
        --target qwen3.6-27b@fp8=http://localhost:8202=Qwen/Qwen3.6-27B-FP8 --out data/p4/<run-id>

Loads are time-boxed, not token-boxed: every stream sends short forced-length requests back to back
until a shared deadline, so in the shared phase all instances overlap for the whole window. (The first
smoke test used equal token counts; the fast model finished early and the slow model's slowdown was
understated.) Only requests that finish before the deadline are counted.
"""
from __future__ import annotations

import argparse
import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .client import build_body, chat
from .header import collect, write
from .telemetry import Sampler

PROMPT = "Write a long, detailed technical essay about how suspension bridges carry load."


@dataclass(frozen=True)
class Target:
    instance: str
    url: str
    model: str

    @classmethod
    def parse(cls, text: str) -> Target:
        parts = text.split("=", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"target must be <instance>=<url>=<model>, got {text!r}")
        return cls(*parts)


def _stream(target: Target, deadline: float, out_tokens: int, tag: str) -> tuple[int, float, int]:
    """One closed-loop stream. Returns (tokens counted, seconds they took, failed requests)."""
    tokens, failed, n = 0, 0, 0
    start = time.perf_counter()
    last_done = start
    while time.perf_counter() < deadline:
        body = build_body(target.model, [{"role": "user", "content": f"[{tag}-{n}] {PROMPT}"}],
                          max_tokens=out_tokens, thinking=0, force_tokens=True, temperature=0.0)
        r = chat(target.url, body, timeout=900, keep_text=False)
        n += 1
        now = time.perf_counter()
        if not r.ok:
            failed += 1
            time.sleep(0.2)
        elif now <= deadline:
            tokens += r.completion_tokens
            last_done = now
    return tokens, last_done - start, failed


def run_phase(targets: list[Target], level: int, duration: float, out_tokens: int, tag: str) -> dict[str, dict]:
    """Run `level` streams on every target at once for `duration` seconds."""
    deadline = time.perf_counter() + duration
    with ThreadPoolExecutor(max_workers=len(targets) * level) as pool:
        futs = [(t, pool.submit(_stream, t, deadline, out_tokens, f"{tag}-{k}")) for t in targets for k in range(level)]
        out: dict[str, dict] = {}
        for t, f in futs:
            tokens, seconds, failed = f.result()
            d = out.setdefault(t.instance, {"tokens": 0, "stream_rates": [], "failed": 0})
            d["tokens"] += tokens
            d["failed"] += failed
            if tokens and seconds > 0:
                d["stream_rates"].append(tokens / seconds)
    for d in out.values():
        d["tok_s_per_stream"] = sum(d["stream_rates"]) / len(d["stream_rates"]) if d["stream_rates"] else float("nan")
    return out


def measure(targets: list[Target], levels: list[int], duration: float, out_tokens: int, repeats: int,
            mix_sizes: list[int], node: str, out_dir: Path, mps: bool = False,
            sampler_args: dict | None = None) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mixes = [m for k in mix_sizes for m in itertools.combinations(targets, k) if k <= len(targets)]
    write(out_dir / "header.json", collect(node, "p4", {
        "targets": [t.instance for t in targets], "levels": levels, "duration_s": duration,
        "out_tokens": out_tokens, "repeats": repeats, "mixes": [[t.instance for t in m] for m in mixes], "mps": mps}))
    for t in targets:                                           # warm-up, not timed
        chat(t.url, build_body(t.model, [{"role": "user", "content": PROMPT}], max_tokens=16, thinking=0))
    rows: list[dict] = []
    with Sampler(csv_path=out_dir / "telemetry.csv", **(sampler_args or {})) as sampler:
        for level in levels:
            for rep in range(repeats):
                alone: dict[str, float] = {}
                for t in targets:
                    alone[t.instance] = run_phase([t], level, duration, out_tokens, f"a{level}{rep}")[t.instance][
                        "tok_s_per_stream"]
                for mix in mixes:
                    t0 = time.time()
                    shared = run_phase(list(mix), level, duration, out_tokens, f"s{level}{rep}")
                    win = sampler.window(t0, time.time())
                    for t in mix:
                        s = shared[t.instance]
                        rate = s["tok_s_per_stream"]
                        rows.append({
                            "mix": "+".join(m.instance for m in mix), "mix_size": len(mix), "load_level": level,
                            "repeat": rep, "mps": mps, "instance_id": t.instance, "node": node,
                            "tok_s_alone": alone[t.instance], "tok_s_shared": rate,
                            "tpot_alone_s": 1 / alone[t.instance], "tpot_shared_s": 1 / rate,
                            "slowdown": alone[t.instance] / rate, "failed_requests": s["failed"],
                            "gpu_w_mean": win.gpu_w_mean, "temp_c_max": win.temp_c_max,
                        })
                        print(f"level {level} rep {rep} {rows[-1]['mix']}: {t.instance} alone {alone[t.instance]:.2f} "
                              f"shared {rate:.2f} slowdown x{rows[-1]['slowdown']:.2f}", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_parquet(out_dir / "interference.parquet", index=False)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", action="append", required=True, help="<instance>=<url>=<model>")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--node", default="spark")
    ap.add_argument("--levels", default="1,4")
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--out-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--mix-sizes", default="2,3")
    ap.add_argument("--mps", action="store_true")
    a = ap.parse_args()
    measure([Target.parse(t) for t in a.target], [int(x) for x in a.levels.split(",")], a.duration,
            a.out_tokens, a.repeats, [int(x) for x in a.mix_sizes.split(",")], a.node, a.out, a.mps)


if __name__ == "__main__":
    main()
