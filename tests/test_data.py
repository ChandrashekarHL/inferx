import json

import pytest

from inferx.bench import data
from inferx.bench.grade import GRADERS


def test_stratified_sample_is_proportional_and_seeded():
    rows = [{"id": i, "g": "a" if i < 60 else ("b" if i < 90 else "c")} for i in range(100)]
    s1 = data.stratified_sample(rows, lambda r: r["g"], 10, seed=1)
    s2 = data.stratified_sample(rows, lambda r: r["g"], 10, seed=1)
    s3 = data.stratified_sample(rows, lambda r: r["g"], 10, seed=2)
    assert s1 == s2 and s1 != s3
    assert [sum(r["g"] == g for r in s1) for g in "abc"] == [6, 3, 1]
    assert len({r["id"] for r in s1}) == 10
    assert data.stratified_sample(rows, lambda r: r["g"], 500, seed=1) == rows


def fake_load(name, config, split):
    n = 40
    if name == "openai/gsm8k":
        return [{"question": f"q{i}", "answer": f"work\n#### {1000 + i:,}"} for i in range(n)]
    if name == "HuggingFaceH4/MATH-500":
        return [{"unique_id": f"t/{i}", "problem": f"p{i}", "answer": "\\frac{1}{2}", "level": "3",
                 "subject": "Algebra" if i % 2 else "Geometry"} for i in range(n)]
    if name == "project-numina/aimo-validation-aime":
        return [{"id": str(i), "problem": f"p{i}", "answer": str(i)} for i in range(n)]
    if name == "evalplus/humanevalplus":
        return [{"task_id": f"HumanEval/{i}", "prompt": "def f(x):\n", "entry_point": "f", "test": "def check(c): pass"}
                for i in range(n)]
    if name == "evalplus/mbppplus":
        return [{"task_id": i, "prompt": "Write f.", "test_list": "['assert f(1) == 1']", "test_imports": "[]",
                 "test": "assert f(1) == 1"} for i in range(n)]
    if name == "TIGER-Lab/MMLU-Pro":
        return [{"question_id": i, "question": f"q{i}", "options": "['x', 'y', 'z']", "answer": "B",
                 "category": "law" if i % 4 else "physics"} for i in range(n)]
    if name == "lukaemon/bbh":
        target = "(B)" if config.startswith("d") else "yes"
        return [{"input": f"{config} {i}", "target": target} for i in range(6)]
    if name == "google/IFEval":
        return [{"key": i, "prompt": f"write {i}", "instruction_id_list": "['punctuation:no_comma']", "kwargs": "[{}]"}
                for i in range(n)]
    raise AssertionError(name)


SMALL = {"gsm8k": 10, "math500": 10, "aime": 10, "humaneval": 10, "mbpp": 10, "mmlupro": 12, "bbh": 54, "ifeval": 10}


def test_build_pool_shapes_and_determinism():
    pool = data.build_pool(fake_load, seed=5, targets=SMALL)
    assert len(pool) == sum(SMALL.values())
    assert pool == data.build_pool(fake_load, seed=5, targets=SMALL)
    assert data.pool_digest(pool) == data.pool_digest(data.build_pool(fake_load, seed=5, targets=SMALL))
    assert data.pool_digest(pool) != data.pool_digest(data.build_pool(fake_load, seed=6, targets=SMALL))
    by = {}
    for r in pool:
        by.setdefault(r["dataset"], []).append(r)
        assert set(r) == {"qid", "dataset", "subject", "prompt", "reference", "grader", "meta"}
        json.loads(r["meta"])
    assert {k: len(v) for k, v in by.items()} == SMALL
    assert by["gsm8k"][0]["reference"].isdigit()                      # "1,005" -> "1005"
    assert sum(r["subject"] == "physics" for r in by["mmlupro"]) == 3  # a quarter of 12
    assert "(A) x\n(B) y\n(C) z" in by["mmlupro"][0]["prompt"]
    assert {r["subject"] for r in by["bbh"]} == set(data.BBH_TASKS)   # every task is represented
    assert {r["grader"] for r in by["bbh"]} == {"option", "exact"}
    assert all(r["reference"] in ("B", "yes") for r in by["bbh"])
    assert json.loads(by["mbpp"][0]["meta"])["kind"] == "mbpp"
    assert json.loads(by["ifeval"][0]["meta"])["instruction_id_list"] == ["punctuation:no_comma"]


def test_plan_totals_and_graders_exist():
    assert sum(data.TARGETS.values()) == 3873           # plan says 3,874 with "~" on three datasets
    assert len(data.BBH_TASKS) == 27
    pool = data.build_pool(fake_load, seed=5, targets=SMALL)
    assert {r["grader"] for r in pool} - {"code", "ifeval"} <= set(GRADERS)


def test_duplicate_qids_are_rejected():
    def dup(name, config, split):
        rows = fake_load(name, config, split)
        return rows + rows[:1] if name == "project-numina/aimo-validation-aime" else rows
    with pytest.raises(ValueError, match="duplicate"):
        data.build_pool(dup, seed=5, targets={**SMALL, "aime": 1000})
