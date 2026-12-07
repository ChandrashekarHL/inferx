import json

import pytest

from inferx.bench import score

POOL = [
    {"qid": "gsm8k:1", "dataset": "gsm8k", "subject": "arithmetic", "prompt": "p", "reference": "42",
     "grader": "number", "meta": "{}"},
    {"qid": "mbpp:1", "dataset": "mbpp", "subject": "python", "prompt": "p", "reference": "", "grader": "code",
     "meta": json.dumps({"kind": "mbpp", "test": "assert f() == 1"})},
    {"qid": "ifeval:1", "dataset": "ifeval", "subject": "instructions", "prompt": "write", "reference": "",
     "grader": "ifeval", "meta": json.dumps({"instruction_id_list": ["x"], "kwargs": [{}]})},
]


def write_stage(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


@pytest.mark.parametrize("stage,budget", [("off", 0), ("full", 8192), ("trunc-512", 512), ("direct-2048", 2048),
                                          ("full.s1", 8192), ("trunc-2048.s2", 2048)])
def test_stage_budget(stage, budget):
    assert score.stage_budget(stage) == budget


def test_stage_budget_rejects_unknown_names():
    with pytest.raises(ValueError):
        score.stage_budget("warmup")


def test_score_dir_grades_every_stage(tmp_path):
    base = {"ok": True, "method": "off", "reasoning_tokens": 0, "answer_tokens": 5, "completion_tokens": 5,
            "finish_reason": "stop"}
    write_stage(tmp_path / "off.jsonl", [
        {**base, "qid": "gsm8k:1", "answer": "The total is 42"},
        {**base, "qid": "mbpp:1", "answer": "```python\ndef f(): return 1\n```"},
        {**base, "qid": "ifeval:1", "answer": "fine"},
        {**base, "qid": "not-in-pool", "answer": "x"},
        {"qid": "gsm8k:1", "ok": False, "error": "boom"},                       # failed attempts are ignored
    ])
    write_stage(tmp_path / "trunc-512.jsonl", [
        {**base, "qid": "gsm8k:1", "answer": "41", "method": "trunc", "reasoning_tokens": 511},
    ])
    rows = score.score_dir(tmp_path, "fake-1b@fp8", POOL,
                           code_grader=lambda answer, meta: ("return 1" in answer, "ran"),
                           ifeval_grader=lambda answer, prompt, meta: answer == "fine", workers=2)
    got = {(r["qid"], r["stage"]): r for r in rows}
    assert len(rows) == 4
    assert got[("gsm8k:1", "off")]["correct"] is True and got[("gsm8k:1", "off")]["config_id"] == "fake-1b@fp8#t0"
    assert got[("mbpp:1", "off")]["correct"] is True and got[("mbpp:1", "off")]["grade_note"] == "ran"
    assert got[("ifeval:1", "off")]["correct"] is True
    cut = got[("gsm8k:1", "trunc-512")]
    assert cut["correct"] is False and cut["budget"] == 512 and cut["config_id"] == "fake-1b@fp8#t512"
    assert cut["method"] == "trunc" and cut["reasoning_tokens"] == 511


def test_grader_problems_count_as_wrong_with_a_note():
    def crash(answer, meta):
        raise RuntimeError("docker down")
    assert score.grade_one(POOL[1], "x", crash, None) == (False, "grader error: RuntimeError: docker down")
    assert score.grade_one(POOL[1], "x", None, None) == (False, "no code grader configured")
    assert score.grade_one(POOL[2], "x", None, None) == (False, "no ifeval grader configured")
    assert score.grade_one({**POOL[0], "grader": "mystery"}, "x", None, None)[1].startswith("unknown grader")
