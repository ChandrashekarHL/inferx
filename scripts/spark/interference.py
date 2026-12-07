"""First look at P4: does a model slow down when another model generates at the same time?

    interference.py <port>=<model> <port>=<model> [--tokens 400] [--repeats 3] [--levels 1,4]

Standard library only. Each request generates exactly --tokens tokens (ignore_eos, thinking off),
so tokens per second = tokens / wall time. For each load level (parallel requests per model) it
times every model alone and then all models together, and prints the slowdown.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT = "Write a long, detailed technical essay about how suspension bridges carry load."


def one_request(port: int, model: str, tokens: int) -> float:
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": tokens, "min_tokens": tokens, "ignore_eos": True, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        out = json.load(resp)
    dt = time.perf_counter() - t0
    got = out["usage"]["completion_tokens"]
    if got != tokens:
        raise RuntimeError(f"{model}: asked for {tokens} tokens, got {got}")
    return tokens / dt


def run(targets: list[tuple[int, str]], level: int, tokens: int) -> dict[str, float]:
    """Run `level` parallel requests on every target at once; return per-stream tok/s per model."""
    with ThreadPoolExecutor(max_workers=len(targets) * level) as pool:
        futs = {(m, i): pool.submit(one_request, p, m, tokens) for p, m in targets for i in range(level)}
        rates: dict[str, list[float]] = {}
        for (m, _), f in futs.items():
            rates.setdefault(m, []).append(f.result())
    return {m: statistics.mean(v) for m, v in rates.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--levels", default="1,4")
    a = ap.parse_args()
    targets = [(int(t.split("=", 1)[0]), t.split("=", 1)[1]) for t in a.targets]
    for p, m in targets:                       # warm-up, not timed
        one_request(p, m, 32)
    print(f"tokens={a.tokens} repeats={a.repeats}; rates are tokens/s per stream")
    for level in [int(x) for x in a.levels.split(",")]:
        alone: dict[str, float] = {}
        for t in targets:
            alone[t[1]] = statistics.mean(run([t], level, a.tokens)[t[1]] for _ in range(a.repeats))
        shared_runs = [run(targets, level, a.tokens) for _ in range(a.repeats)]
        for _, m in targets:
            shared = statistics.mean(r[m] for r in shared_runs)
            print(f"level {level}: {m:32s} alone {alone[m]:7.2f}  shared {shared:7.2f}  "
                  f"slowdown x{alone[m] / shared:.2f}")


if __name__ == "__main__":
    main()
