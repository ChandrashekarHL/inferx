"""Grade collected labels: stage files + pool -> one row per (query, configuration).

    python -m inferx.bench.score --labels data/labels/<instance> --instance qwen3.5-4b@bf16 \
        --pool data/pool/pool.parquet

Writes labels.parquet in the labels directory: qid, dataset, instance_id, config_id, budget, stage,
method, correct, reasoning_tokens, answer_tokens, completion_tokens, finish_reason, grade_note.
Grading is separate from generation so graders can be fixed and re-run without spending GPU time.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..naming import config_id
from .grade import GRADERS
from .labels import FULL_BUDGET, read_stage

CodeGrader = Callable[[str, dict], tuple[bool, str]]
IfevalGrader = Callable[[str, str, dict], bool]


def stage_budget(stage: str) -> int:
    """The thinking budget a stage file stands for."""
    base = stage.split(".")[0]                         # drop a sample suffix such as ".s1"
    if base == "off":
        return 0
    if base == "full":
        return FULL_BUDGET
    kind, _, n = base.partition("-")
    if kind in ("trunc", "direct") and n.isdigit():
        return int(n)
    raise ValueError(f"unknown stage name: {stage!r}")


def grade_one(item: dict, answer: str, code_grader: CodeGrader | None, ifeval_grader: IfevalGrader | None
              ) -> tuple[bool, str]:
    """(correct, note). Never raises: a grader crash is a wrong answer with the reason kept."""
    grader = item["grader"]
    try:
        if grader in GRADERS:
            return GRADERS[grader](answer, item["reference"]), ""
        meta = json.loads(item["meta"])
        if grader == "code":
            if code_grader is None:
                return False, "no code grader configured"
            return code_grader(answer, meta)
        if grader == "ifeval":
            if ifeval_grader is None:
                return False, "no ifeval grader configured"
            return bool(ifeval_grader(answer, item["prompt"], meta)), ""
    except Exception as e:  # noqa: BLE001
        return False, f"grader error: {type(e).__name__}: {e}"[:200]
    return False, f"unknown grader {grader!r}"


def score_dir(labels_dir: Path, instance: str, pool: list[dict], code_grader: CodeGrader | None = None,
              ifeval_grader: IfevalGrader | None = None, workers: int = 8) -> list[dict]:
    by_qid = {it["qid"]: it for it in pool}
    jobs: list[tuple[str, dict, dict]] = []
    for path in sorted(labels_dir.glob("*.jsonl")):
        stage = path.stem
        for qid, rec in sorted(read_stage(path).items()):
            if qid in by_qid:
                jobs.append((stage, by_qid[qid], rec))

    def work(job: tuple[str, dict, dict]) -> dict:
        stage, item, rec = job
        correct, note = grade_one(item, rec.get("answer") or "", code_grader, ifeval_grader)
        budget = stage_budget(stage)
        return {"qid": item["qid"], "dataset": item["dataset"], "subject": item["subject"],
                "instance_id": instance, "config_id": config_id(instance, budget), "budget": budget,
                "stage": stage, "method": rec.get("method", ""), "correct": bool(correct),
                "reasoning_tokens": rec.get("reasoning_tokens", 0), "answer_tokens": rec.get("answer_tokens", 0),
                "completion_tokens": rec.get("completion_tokens", 0),
                "finish_reason": rec.get("finish_reason", ""), "grade_note": note}

    with ThreadPoolExecutor(max_workers=workers) as pool_exec:
        return list(pool_exec.map(work, jobs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import pandas as pd

    from .ifeval import grade_ifeval
    from .sandbox import ensure_image, grade_code
    ensure_image()
    rows = score_dir(a.labels, a.instance, pd.read_parquet(a.pool).to_dict("records"), grade_code, grade_ifeval,
                     a.workers)
    df = pd.DataFrame(rows)
    df.to_parquet(a.labels / "labels.parquet", index=False)
    print(df.groupby(["stage"])["correct"].agg(["mean", "size"]).round(3).to_string())
    print(df.pivot_table(index="dataset", columns="stage", values="correct", aggfunc="mean").round(2).to_string())
    notes = df[df.grade_note.str.startswith("grader error")]
    print(f"{len(df)} graded rows, {len(notes)} grader errors -> {a.labels / 'labels.parquet'}")


if __name__ == "__main__":
    main()
