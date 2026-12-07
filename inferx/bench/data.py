"""Build the INFERX query pool (plan section 6.5): fixed-seed subsets of eight graded datasets.

    python -m inferx.bench.data --out data/pool/pool.parquet

Every item is one row: qid, dataset, subject, prompt, reference, grader, meta (JSON string).
The sampling is deterministic: the same seed and the same dataset revisions give the same pool.
(The module is named `data`, not `datasets`, so it cannot shadow the Hugging Face library.)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

SEED = 20261207
TARGETS = {"gsm8k": 600, "math500": 500, "aime": 90, "humaneval": 164, "mbpp": 378,
           "mmlupro": 1000, "bbh": 600, "ifeval": 541}

BBH_TASKS = [
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa", "dyck_languages",
    "formal_fallacies", "geometric_shapes", "hyperbaton", "logical_deduction_five_objects",
    "logical_deduction_seven_objects", "logical_deduction_three_objects", "movie_recommendation",
    "multistep_arithmetic_two", "navigate", "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection", "snarks",
    "sports_understanding", "temporal_sequences", "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects", "web_of_lies",
    "word_sorting",
]


def stratified_sample(rows: list[dict], key: Callable[[dict], str], n: int, seed: int) -> list[dict]:
    """Pick n rows, spread over the groups in proportion to their size (largest remainder), seeded."""
    if n >= len(rows):
        return list(rows)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    names = sorted(groups)
    exact = {g: n * len(groups[g]) / len(rows) for g in names}
    take = {g: int(exact[g]) for g in names}
    for g in sorted(names, key=lambda g: (-(exact[g] - take[g]), g))[: n - sum(take.values())]:
        take[g] += 1
    out: list[dict] = []
    for g in names:
        rng = random.Random(f"{seed}:{g}")
        out.extend(rng.sample(groups[g], take[g]))
    return out


def _item(dataset: str, source_id: str, subject: str, prompt: str, reference: str, grader: str,
          meta: dict | None = None) -> dict:
    return {"qid": f"{dataset}:{source_id}", "dataset": dataset, "subject": subject, "prompt": prompt,
            "reference": str(reference), "grader": grader, "meta": json.dumps(meta or {}, sort_keys=True)}


def gsm8k(rows: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        ref = r["answer"].split("####")[-1].strip().replace(",", "")
        prompt = r["question"].strip() + "\n\nSolve the problem. End with the final answer as a number on its own line."
        out.append(_item("gsm8k", str(i), "arithmetic", prompt, ref, "number"))
    return out


def math500(rows: list[dict]) -> list[dict]:
    return [_item("math500", r["unique_id"], r["subject"], r["problem"].strip()
                  + "\n\nPut your final answer in \\boxed{}.", r["answer"], "math", {"level": r["level"]})
            for r in rows]


def aime(rows: list[dict]) -> list[dict]:
    return [_item("aime", str(r["id"]), "competition", r["problem"].strip()
                  + "\n\nThe answer is an integer. End with that integer on its own line.", r["answer"], "number")
            for r in rows]


def humaneval(rows: list[dict]) -> list[dict]:
    return [_item("humaneval", r["task_id"], "python",
                  "Complete the following Python function. "
                  "Reply with the whole function in one ```python code block.\n\n" + r["prompt"], "", "code",
                  {"entry_point": r["entry_point"], "test": r["test"], "prompt": r["prompt"], "kind": "humaneval"})
            for r in rows]


def mbpp(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        tests = r["test_list"] if isinstance(r["test_list"], list) else ast.literal_eval(r["test_list"])
        imports = r["test_imports"] if isinstance(r["test_imports"], list) else ast.literal_eval(r["test_imports"])
        out.append(_item("mbpp", str(r["task_id"]), "python",
                         r["prompt"].strip() + "\n\nYour code must pass this test:\n" + tests[0]
                         + "\n\nReply with the code in one ```python code block.", "", "code",
                         {"test": r["test"], "test_imports": imports, "kind": "mbpp"}))
    return out


def mmlupro(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        options = r["options"] if isinstance(r["options"], list) else ast.literal_eval(r["options"])
        letters = "ABCDEFGHIJ"[: len(options)]
        body = "\n".join(f"({letter}) {opt}" for letter, opt in zip(letters, options, strict=True))
        out.append(_item("mmlupro", str(r["question_id"]), r["category"],
                         f"{r['question'].strip()}\n\n{body}\n\nFinish with: The answer is (X), where X is the letter.",
                         r["answer"], "option"))
    return out


def bbh(rows_by_task: dict[str, list[dict]]) -> list[dict]:
    out = []
    for task in sorted(rows_by_task):
        for i, r in enumerate(rows_by_task[task]):
            target = r["target"].strip()
            is_option = len(target) == 3 and target[0] == "(" and target[2] == ")"
            suffix = ("\n\nFinish with: The answer is (X), where X is the letter." if is_option
                      else "\n\nFinish with: The answer is <answer>.")
            out.append(_item("bbh", f"{task}/{i}", task, r["input"].strip() + suffix,
                             target.strip("()") if is_option else target, "option" if is_option else "exact"))
    return out


def ifeval(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ids = r["instruction_id_list"]
        kwargs = r["kwargs"]
        out.append(_item("ifeval", str(r["key"]), "instructions", r["prompt"], "", "ifeval",
                         {"instruction_id_list": ids if isinstance(ids, list) else ast.literal_eval(ids),
                          "kwargs": kwargs if isinstance(kwargs, list) else ast.literal_eval(kwargs)}))
    return out


def build_pool(load: Callable[..., list[dict]], seed: int = SEED, targets: dict[str, int] | None = None) -> list[dict]:
    """`load(name, config, split)` returns the rows of one dataset split as a list of dicts."""
    t = {**TARGETS, **(targets or {})}
    built = {
        "gsm8k": (gsm8k(load("openai/gsm8k", "main", "test")), lambda r: "all"),
        "math500": (math500(load("HuggingFaceH4/MATH-500", None, "test")), lambda r: r["subject"]),
        "aime": (aime(load("project-numina/aimo-validation-aime", None, "train")), lambda r: "all"),
        "humaneval": (humaneval(load("evalplus/humanevalplus", None, "test")), lambda r: "all"),
        "mbpp": (mbpp(load("evalplus/mbppplus", None, "test")), lambda r: "all"),
        "mmlupro": (mmlupro(load("TIGER-Lab/MMLU-Pro", None, "test")), lambda r: r["subject"]),
        "bbh": (bbh({task: load("lukaemon/bbh", task, "test") for task in BBH_TASKS}), lambda r: r["subject"]),
        "ifeval": (ifeval(load("google/IFEval", None, "train")), lambda r: "all"),
    }
    pool: list[dict] = []
    for name in sorted(built):
        items, key = built[name]
        pool.extend(sorted(stratified_sample(items, key, t[name], seed), key=lambda r: r["qid"]))
    qids = [r["qid"] for r in pool]
    if len(set(qids)) != len(qids):
        raise ValueError("duplicate qids in pool")
    return pool


def pool_digest(pool: list[dict]) -> str:
    """A short fingerprint of the pool's contents, for run headers and the datasheet."""
    h = hashlib.sha256()
    for r in pool:
        h.update(json.dumps(r, sort_keys=True).encode())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    import pandas as pd
    from datasets import load_dataset

    def load(name, config, split):
        ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        return [dict(r) for r in ds]

    pool = build_pool(load, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pool).to_parquet(a.out, index=False)
    counts = pd.DataFrame(pool).groupby(["dataset", "grader"]).size()
    print(counts.to_string())
    print(f"total {len(pool)} items, digest {pool_digest(pool)}, seed {a.seed} -> {a.out}")


if __name__ == "__main__":
    main()
