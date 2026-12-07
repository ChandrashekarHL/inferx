"""Collect labels for one instance: every pool query at every thinking budget (plan section 9.1).

    python -m inferx.bench.labels --url http://localhost:8203 --model Qwen/Qwen3.5-4B \
        --instance qwen3.5-4b@bf16 --pool data/pool/pool.parquet --out data/labels/<instance>

Stages, each resumable (one JSON line per finished query, appended as it finishes):
    off        thinking off
    full       thinking with the largest budget; keeps the reasoning token ids
    trunc-N    budget N made from `full`: the reasoning cut where a budget of N would cut it, the
               end-of-reasoning marker appended, and only the answer generated
    direct-N   budget N run directly with thinking_token_budget (the check for hypothesis H7)

Measured on vLLM 0.34.0 with Qwen3.5-4B (7 Dec 2026): a budget of N lets the model write N-1 reasoning
tokens and then forces the marker, and with a fixed seed those N-1 tokens are identical to the first
N-1 tokens of the full run. So `trunc-N` repeats exactly what `direct-N` saw; only the sampling of the
answer differs. If the full reasoning is shorter than the cut, the budget never bites and the full
result is copied.

Sampling follows the Qwen model card ("general tasks") for each mode. Grading is a separate step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUDGETS = (512, 2048)            # made by truncation
FULL_BUDGET = 8192
ANSWER_CAP = 2048
TOTAL_CAP = 10240
END_MARKER = "</think>"
SAMPLING_THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
SAMPLING_OFF = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}

Post = Callable[[str, dict], dict]


def http_post(base_url: str, timeout: float = 3600.0) -> Post:
    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(base_url.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"}
        except Exception as e:  # noqa: BLE001 - a failed request is recorded and retried on resume
            return {"error": f"{type(e).__name__}: {e}"[:300]}
    return post


def seed_for(qid: str, sample: int) -> int:
    """A stable per-query seed, so a rerun asks for exactly the same sample."""
    return int.from_bytes(hashlib.sha256(f"{qid}#{sample}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def end_marker_id(post: Post, model: str) -> int:
    out = post("/tokenize", {"model": model, "prompt": END_MARKER, "add_special_tokens": False})
    tokens = out.get("tokens") or []
    if len(tokens) != 1:
        raise RuntimeError(f"{END_MARKER!r} is not a single token for {model}: {out}")
    return tokens[0]


def _chat_record(out: dict, method: str, t0: float, keep_ids: bool) -> dict:
    if "error" in out or not out.get("choices"):
        return {"ok": False, "error": str(out.get("error", "no choices"))[:300], "method": method}
    choice, usage = out["choices"][0], out["usage"]
    msg = choice["message"]
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    rec = {"ok": True, "error": "", "method": method, "answer": msg.get("content") or "",
           "reasoning_tokens": reasoning_tokens, "completion_tokens": usage["completion_tokens"],
           "answer_tokens": usage["completion_tokens"] - reasoning_tokens,
           "prompt_tokens": usage["prompt_tokens"], "finish_reason": choice.get("finish_reason") or "",
           "e2e_s": time.perf_counter() - t0}
    if keep_ids:
        rec["reasoning"] = msg.get("reasoning") or msg.get("reasoning_content") or ""
        rec["token_ids"] = choice.get("token_ids") or []
        rec["prompt_token_ids"] = out.get("prompt_token_ids") or []
    return rec


def run_off(post: Post, model: str, item: dict, sample: int = 0) -> dict:
    t0 = time.perf_counter()
    out = post("/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": item["prompt"]}], "max_tokens": ANSWER_CAP,
        "seed": seed_for(item["qid"], sample), "chat_template_kwargs": {"enable_thinking": False}, **SAMPLING_OFF})
    return _chat_record(out, "off", t0, keep_ids=False)


def run_budget(post: Post, model: str, item: dict, budget: int, sample: int = 0, keep_ids: bool = False) -> dict:
    """A direct run with thinking_token_budget. budget = FULL_BUDGET with keep_ids is the `full` stage."""
    t0 = time.perf_counter()
    out = post("/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": min(TOTAL_CAP, budget + ANSWER_CAP), "thinking_token_budget": budget,
        "seed": seed_for(item["qid"], sample), "return_token_ids": keep_ids, **SAMPLING_THINK})
    return _chat_record(out, "direct", t0, keep_ids)


def run_trunc(post: Post, model: str, item: dict, budget: int, full: dict, marker: int, sample: int = 0) -> dict:
    """Budget `budget` from a finished full run, without thinking again."""
    cut = budget - 1                                    # what thinking_token_budget = budget allows
    if not full.get("ok"):
        return {"ok": False, "error": "full run missing or failed", "method": "trunc"}
    ids = full["token_ids"]
    n_reason = ids.index(marker) if marker in ids else len(ids)
    if n_reason <= cut:                                 # the budget would never have cut this reasoning
        rec = {k: v for k, v in full.items() if k not in ("reasoning", "token_ids", "prompt_token_ids")}
        return {**rec, "method": "copied", "e2e_s": 0.0, "cut_tokens": n_reason}
    t0 = time.perf_counter()
    out = post("/v1/completions", {
        "model": model, "prompt": full["prompt_token_ids"] + ids[:cut] + [marker], "max_tokens": ANSWER_CAP,
        "seed": seed_for(item["qid"], sample), **SAMPLING_THINK})
    if "error" in out or not out.get("choices"):
        return {"ok": False, "error": str(out.get("error", "no choices"))[:300], "method": "trunc"}
    choice, usage = out["choices"][0], out["usage"]
    return {"ok": True, "error": "", "method": "trunc", "answer": choice.get("text") or "",
            "reasoning_tokens": cut, "answer_tokens": usage["completion_tokens"],
            "completion_tokens": cut + 1 + usage["completion_tokens"],      # reasoning + marker + answer
            "prompt_tokens": full["prompt_tokens"], "finish_reason": choice.get("finish_reason") or "",
            "e2e_s": time.perf_counter() - t0, "cut_tokens": cut}


def read_stage(path: Path) -> dict[str, dict]:
    """The last successful record per qid in a stage file."""
    done: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:            # a line cut off by a crash: ignore, it reruns
                    continue
                if rec.get("ok"):
                    done[rec["qid"]] = rec
    return done


def run_stage(path: Path, items: Iterable[dict], fn: Callable[[dict], dict], concurrency: int,
              log_every: int = 50, name: str = "") -> dict[str, dict]:
    """Run fn over the items not yet done in `path`, appending each result as it finishes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_stage(path)
    todo = [it for it in items if it["qid"] not in done]
    lock = threading.Lock()
    count = {"n": 0, "failed": 0}
    t0 = time.time()

    def work(item: dict) -> None:
        try:
            rec = fn(item)
        except Exception as e:  # noqa: BLE001 - one bad item must not stop an 11-day run
            rec = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        rec["qid"] = item["qid"]
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if rec.get("ok"):
                done[item["qid"]] = rec
            else:
                count["failed"] += 1
            count["n"] += 1
            if count["n"] % log_every == 0 or count["n"] == len(todo):
                rate = count["n"] / max(time.time() - t0, 1e-9)
                print(f"[{name}] {count['n']}/{len(todo)} done, {count['failed']} failed, "
                      f"{rate * 3600:.0f} queries/h", flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(work, todo))
    return done


def collect(post: Post, model: str, items: list[dict], out_dir: Path, concurrency: int = 8,
            budgets: tuple[int, ...] = BUDGETS, direct_budgets: tuple[int, ...] = (),
            direct_items: list[dict] | None = None, sample: int = 0) -> dict[str, dict[str, dict]]:
    """Run every stage for one instance. Returns {stage: {qid: record}}."""
    marker = end_marker_id(post, model)
    suffix = "" if sample == 0 else f".s{sample}"
    stages: dict[str, dict[str, dict]] = {}
    stages["off"] = run_stage(out_dir / f"off{suffix}.jsonl", items,
                              lambda it: run_off(post, model, it, sample), concurrency, name="off")
    stages["full"] = run_stage(out_dir / f"full{suffix}.jsonl", items,
                               lambda it: run_budget(post, model, it, FULL_BUDGET, sample, keep_ids=True),
                               concurrency, name="full")
    full = stages["full"]
    for b in budgets:
        stages[f"trunc-{b}"] = run_stage(
            out_dir / f"trunc-{b}{suffix}.jsonl", [it for it in items if it["qid"] in full],
            lambda it, b=b: run_trunc(post, model, it, b, full[it["qid"]], marker, sample), concurrency,
            name=f"trunc-{b}")
    for b in direct_budgets:
        stages[f"direct-{b}"] = run_stage(
            out_dir / f"direct-{b}{suffix}.jsonl", direct_items if direct_items is not None else items,
            lambda it, b=b: run_budget(post, model, it, b, sample), concurrency, name=f"direct-{b}")
    return stages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pool items of a seeded shuffle (pilot)")
    ap.add_argument("--direct-budgets", default="", help="e.g. 512,2048 to also run those budgets directly (H7)")
    ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    import random

    import pandas as pd
    items = pd.read_parquet(a.pool).to_dict("records")
    if a.limit:
        random.Random(20261207).shuffle(items)
        items = sorted(items[: a.limit], key=lambda r: r["qid"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run.json").write_text(json.dumps({
        "instance": a.instance, "model": a.model, "items": len(items), "concurrency": a.concurrency,
        "sample": a.sample, "budgets": [0, *BUDGETS, FULL_BUDGET], "direct_budgets": a.direct_budgets,
        "sampling_think": SAMPLING_THINK, "sampling_off": SAMPLING_OFF, "answer_cap": ANSWER_CAP,
        "started_unix": time.time()}, indent=2), encoding="utf-8")
    direct = tuple(int(x) for x in a.direct_budgets.split(",") if x)
    stages = collect(http_post(a.url), a.model, items, a.out, a.concurrency, direct_budgets=direct, sample=a.sample)
    for name, recs in stages.items():
        print(f"{name}: {len(recs)}/{len(items)} ok")


if __name__ == "__main__":
    main()
