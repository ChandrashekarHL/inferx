import json

import pytest

from inferx.bench import labels

MARK = 999
ITEMS = [{"qid": f"q:{i}", "prompt": f"question {i}"} for i in range(6)]


class FakeModel:
    """Reasoning length depends on the question: q:0 thinks 5 tokens, q:1 600, q:2 3000, and so on."""

    LENGTHS = {"question 0": 5, "question 1": 600, "question 2": 3000, "question 3": 100,
               "question 4": 2047, "question 5": 9000}

    def __init__(self, fail_first=0):
        self.calls, self.fail_first = [], fail_first

    def __call__(self, path, body):
        self.calls.append((path, body))
        if path == "/tokenize":
            return {"tokens": [MARK]}
        if self.fail_first > 0:
            self.fail_first -= 1
            return {"error": "HTTP 500: boom"}
        if path == "/v1/completions":
            prompt = body["prompt"]
            assert prompt[-1] == MARK and isinstance(prompt[0], int)
            return {"choices": [{"text": "\n\nanswer after cut", "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(prompt), "completion_tokens": 7}}
        question = body["messages"][0]["content"]
        if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False:
            return {"choices": [{"message": {"content": "quick answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "completion_tokens_details": None}}
        budget = body["thinking_token_budget"]
        n = min(self.LENGTHS[question], budget - 1)
        ids = [7] * n + [MARK] + [5000, 5001, 5002]      # reasoning ids never equal the marker
        out = {"choices": [{"message": {"content": "full answer", "reasoning": "r" * n}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 10, "completion_tokens": len(ids),
                         "completion_tokens_details": {"reasoning_tokens": n}}}
        if body.get("return_token_ids"):
            out["choices"][0]["token_ids"] = ids
            out["prompt_token_ids"] = [1, 2, 3]
        return out


def test_seed_is_stable_and_differs_by_sample():
    assert labels.seed_for("q:1", 0) == labels.seed_for("q:1", 0)
    assert labels.seed_for("q:1", 0) != labels.seed_for("q:1", 1) != labels.seed_for("q:2", 1)
    assert 0 <= labels.seed_for("q:1", 0) < 2**31


def test_end_marker_must_be_one_token():
    assert labels.end_marker_id(FakeModel(), "m") == MARK
    with pytest.raises(RuntimeError, match="not a single token"):
        labels.end_marker_id(lambda path, body: {"tokens": [1, 2]}, "m")


def test_collect_runs_every_stage_and_truncates_only_when_the_budget_bites(tmp_path):
    model = FakeModel()
    stages = labels.collect(model, "m", ITEMS, tmp_path, concurrency=3)
    assert set(stages) == {"off", "full", "trunc-512", "trunc-2048"}
    assert all(len(s) == 6 for s in stages.values())
    assert stages["off"]["q:0"]["reasoning_tokens"] == 0 and stages["off"]["q:0"]["answer_tokens"] == 4
    full = stages["full"]
    assert full["q:2"]["reasoning_tokens"] == 3000 and full["q:2"]["answer_tokens"] == 4   # marker + 3
    assert full["q:5"]["reasoning_tokens"] == 8191                                           # budget - 1

    t512, t2048 = stages["trunc-512"], stages["trunc-2048"]
    # reasoning of 5 and 100 tokens fits under both cuts: copied, no extra generation
    assert [t512[q]["method"] for q in ("q:0", "q:3")] == ["copied", "copied"]
    assert t512["q:0"]["answer"] == "full answer" and "token_ids" not in t512["q:0"]
    # 600 tokens: cut at 511 for budget 512, but fits under 2048
    assert t512["q:1"]["method"] == "trunc" and t512["q:1"]["reasoning_tokens"] == 511
    assert t512["q:1"]["completion_tokens"] == 511 + 1 + 7 and t512["q:1"]["answer"] == "\n\nanswer after cut"
    assert t2048["q:1"]["method"] == "copied"
    # exactly 2047 reasoning tokens is what a 2048 budget allows: not cut
    assert t2048["q:4"]["method"] == "copied" and t2048["q:2"]["method"] == "trunc"

    cut_calls = [b for p, b in model.calls if p == "/v1/completions"]
    assert len(cut_calls) == 4 + 2                       # 512: q1,q2,q4,q5; 2048: q2,q5
    assert all(c["prompt"][:3] == [1, 2, 3] and c["max_tokens"] == labels.ANSWER_CAP for c in cut_calls)
    think_calls = [b for p, b in model.calls if p == "/v1/chat/completions" and "thinking_token_budget" in b]
    assert all(b["temperature"] == 1.0 and b["top_k"] == 20 for b in think_calls)
    off_calls = [b for p, b in model.calls if p == "/v1/chat/completions" and "chat_template_kwargs" in b]
    assert all(b["temperature"] == 0.7 and b["max_tokens"] == labels.ANSWER_CAP for b in off_calls)


def test_resume_skips_finished_queries_and_retries_failures(tmp_path):
    first = FakeModel(fail_first=2)                      # two requests fail in the first pass
    labels.run_stage(tmp_path / "off.jsonl", ITEMS, lambda it: labels.run_off(first, "m", it), concurrency=1)
    lines = [json.loads(x) for x in (tmp_path / "off.jsonl").read_text().splitlines()]
    assert len(lines) == 6 and sum(not r["ok"] for r in lines) == 2
    (tmp_path / "off.jsonl").open("a").write('{"qid": "q:0", "ok": tr')          # a line cut off by a crash
    second = FakeModel()
    done = labels.run_stage(tmp_path / "off.jsonl", ITEMS, lambda it: labels.run_off(second, "m", it), concurrency=2)
    assert len(done) == 6
    assert len([c for c in second.calls if c[0] == "/v1/chat/completions"]) == 2  # only the two failures reran


def test_direct_budget_stage_and_sample_suffix(tmp_path):
    model = FakeModel()
    stages = labels.collect(model, "m", ITEMS, tmp_path, concurrency=2, budgets=(), direct_budgets=(512,),
                            direct_items=ITEMS[:2], sample=1)
    assert len(stages["direct-512"]) == 2 and stages["direct-512"]["q:1"]["reasoning_tokens"] == 511
    assert (tmp_path / "direct-512.s1.jsonl").exists() and (tmp_path / "full.s1.jsonl").exists()
    seeds = {b["seed"] for p, b in model.calls
             if p == "/v1/chat/completions" and b["messages"][0]["content"] == "question 1"}
    assert seeds == {labels.seed_for("q:1", 1)}          # the direct run uses the same seed as the full run


def test_trunc_without_a_full_run_fails_cleanly():
    rec = labels.run_trunc(FakeModel(), "m", ITEMS[0], 512, {"ok": False}, MARK)
    assert rec["ok"] is False and "full run" in rec["error"]


def test_a_crashing_item_is_recorded_not_fatal(tmp_path):
    def boom(item):
        raise ValueError("bad item")
    done = labels.run_stage(tmp_path / "x.jsonl", ITEMS[:2], boom, concurrency=1)
    assert done == {} and "ValueError" in (tmp_path / "x.jsonl").read_text()
