"""P3: speed of one running instance over prompt length and concurrency (plan section 8).

    python -m inferx.harness.profile --url http://localhost:8201 --model Qwen/... \
        --instance qwen3.6-35b-a3b@fp8 --node spark --out data/p3/<run-id>

For every cell (prompt length, concurrency, repeat) it sends `concurrency` requests at once, each
forced to generate exactly --out-tokens tokens with thinking off, and writes one row per request to
profile_runs.parquet, plus telemetry.csv and header.json. Cells run in a seeded random order so
drift (temperature, other tenants) does not line up with the grid.
"""
from __future__ import annotations

import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import ChatResult, build_body, chat, tokenize_count
from .header import collect, write
from .telemetry import Sampler

_WORDS = ("the bridge carries load through its cables into the towers and down to the anchorages while "
          "engineers measure strain wind and temperature along every span to keep the structure safe ").split()


def make_prompt(base_url: str, model: str, target_tokens: int, tag: str, tolerance: float = 0.02,
                count=tokenize_count) -> tuple[str, int]:
    """Build filler text of about target_tokens tokens. `tag` makes each prompt unique at its start,
    so prefix caching cannot reuse another request's prompt."""
    n_words = max(8, target_tokens)
    for _ in range(12):
        text = f"[{tag}] Summarise in one line: " + " ".join(_WORDS[i % len(_WORDS)] for i in range(n_words))
        got = count(base_url, model, text)
        if abs(got - target_tokens) <= max(2, tolerance * target_tokens):
            return text, got
        n_words = max(8, round(n_words * target_tokens / got))
    return text, got


def run_cell(base_url: str, model: str, prompts: list[str], out_tokens: int, timeout: float) -> list[ChatResult]:
    bodies = [build_body(model, [{"role": "user", "content": p}], max_tokens=out_tokens, thinking=0,
                         force_tokens=True, temperature=0.0) for p in prompts]
    with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
        return list(pool.map(lambda b: chat(base_url, b, timeout=timeout, keep_text=False), bodies))


def profile(base_url: str, model: str, instance: str, node: str, out_dir: Path, prompt_lens: list[int],
            concurrencies: list[int], repeats: int, out_tokens: int, seed: int, timeout: float,
            interval: float = 1.0, reader=None) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = [(pl, c, r) for pl in prompt_lens for c in concurrencies for r in range(repeats)]
    random.Random(seed).shuffle(cells)
    write(out_dir / "header.json", collect(node, "p3", {
        "instance": instance, "model": model, "url": base_url, "prompt_lens": prompt_lens,
        "concurrencies": concurrencies, "repeats": repeats, "out_tokens": out_tokens, "seed": seed,
        "cells": len(cells)}))
    run_cell(base_url, model, ["warm-up request, not timed"], 16, timeout)
    rows: list[dict] = []
    sampler_args = {"interval": interval, "csv_path": out_dir / "telemetry.csv"}
    if reader is not None:
        sampler_args["reader"] = reader
    with Sampler(**sampler_args) as sampler:
        for idx, (pl, conc, rep) in enumerate(cells):
            prompts = [make_prompt(base_url, model, pl, f"{seed}-{idx}-{k}")[0] for k in range(conc)]
            t0 = time.time()
            results = run_cell(base_url, model, prompts, out_tokens, timeout)
            t1 = time.time()
            time.sleep(interval)                       # let the sampler see the end of the cell
            win = sampler.window(t0, t1)
            total_tokens = sum(r.completion_tokens for r in results if r.ok)
            for k, r in enumerate(results):
                rows.append({
                    "instance_id": instance, "node": node, "cell": idx, "prompt_tokens_target": pl,
                    "concurrency": conc, "repeat": rep, "stream": k, **r.row(),
                    "prefill_tok_s": r.prompt_tokens / r.ttft_s if r.ok and r.ttft_s > 0 else float("nan"),
                    "decode_tok_s": 1 / r.tpot_s if r.ok and r.tpot_s > 0 else float("nan"),
                    "cell_seconds": t1 - t0, "cell_tokens": total_tokens,
                    "gpu_w_mean": win.gpu_w_mean, "gpu_joules_cell": win.gpu_joules,
                    "gpu_joules_per_token": win.gpu_joules / total_tokens if total_tokens else float("nan"),
                    "clock_mhz": win.clock_mhz_mean, "temp_c_max": win.temp_c_max,
                    "mem_available_gb_min": win.mem_available_gb_min,
                })
            print(f"[{idx + 1}/{len(cells)}] prompt={pl} conc={conc} rep={rep}: "
                  f"{total_tokens / (t1 - t0):.1f} tok/s total, ok={sum(r.ok for r in results)}/{conc}", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_parquet(out_dir / "profile_runs.parquet", index=False)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--node", default="spark")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompt-lens", default="256,2048,8192")
    ap.add_argument("--concurrencies", default="1,2,4,6,8")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()
    profile(a.url, a.model, a.instance, a.node, a.out, [int(x) for x in a.prompt_lens.split(",")],
            [int(x) for x in a.concurrencies.split(",")], a.repeats, a.out_tokens, a.seed, a.timeout)


if __name__ == "__main__":
    main()
