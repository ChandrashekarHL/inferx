import json

import pytest

from inferx.bench import labels

MARK = 999
STOP = [11, 12, MARK, 13]                                # the early-stop sentence, as token ids
ITEMS = [{"qid": f"q:{i}", "prompt": f"question {i}"} for i in range(6)]


class FakeModel:
    """Reasoning length depends on the question: q:0 thinks 5 tokens, q:1 600, q:2 3000, and so on."""

    LENGTHS = {"question 0": 5, "question 1": 600, "question 2": 3000, "question 3": 100,
               "question 4": 2047, "question 5": 9000, "question 9": 509}

    def __init__(self, fail_first=0, fail_continue=False):
        self.calls, self.fail_first, self.fail_continue = [], fail_first, fail_continue

    def __call__(self, path, body):
        self.calls.append((path, body))
        if path == "/tokenize":
            return {"tokens": [MARK] if body["prompt"] == labels.END_MARKER else STOP}
        if self.fail_first > 0:
            self.fail_first -= 1
            return {"error": "HTTP 500: boom"}
        if path == "/v1/completions":
            prompt = body["prompt"]
            assert MARK in prompt and isinstance(prompt[0], int)
            if self.fail_continue:
                return {"error": "HTTP 500: boom"}
            return {"choices": [{"text": " after cut", "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(prompt), "completion_tokens": 7}}
        question = body["messages"][0]["content"]
        if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False:
            return {"choices": [{"message": {"content": "quick answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "completion_tokens_details": None}}
        assert "thinking_token_budget" not in body and body["return_token_ids"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        whole = [7] * self.LENGTHS[question] + [MARK] + [5000, 5001, 5002]   # reasoning ids never equal the marker
        ids = whole[: body["max_tokens"]]
        answered = MARK in ids
        return {"choices": [{"message": {"content": "full answer" if answered else None},
                             "finish_reason": "stop" if len(ids) == len(whole) else "length", "token_ids": ids}],
                "prompt_token_ids": [1, 2, 3], "usage": {"prompt_tokens": 10, "completion_tokens": len(ids)}}


def test_seed_is_stable_and_differs_by_sample():
    assert labels.seed_for("q:1", 0) == labels.seed_for("q:1", 0)
    assert labels.seed_for("q:1", 0) != labels.seed_for("q:1", 1) != labels.seed_for("q:2", 1)
    assert 0 <= labels.seed_for("q:1", 0) < 2**31


def test_end_marker_must_be_one_token():
    assert labels.end_marker_id(FakeModel(), "m") == MARK
    with pytest.raises(RuntimeError, match="not a single token"):
        labels.end_marker_id(lambda path, body: {"tokens": [1, 2]}, "m")


def test_early_stop_sentence_must_close_the_reasoning_once():
    assert labels.early_stop_ids(FakeModel(), "m", MARK) == STOP
    assert labels.EARLY_STOP.count(labels.END_MARKER) == 1
    with pytest.raises(RuntimeError, match="early-stop"):
        labels.early_stop_ids(lambda path, body: {"tokens": [1, 2]}, "m", MARK)


def test_collect_runs_every_stage_and_truncates_only_when_the_budget_bites(tmp_path):
    model = FakeModel()
    stages = labels.collect(model, "m", ITEMS, tmp_path, concurrency=3)
    assert set(stages) == {"off", "full", "trunc-512", "trunc-2048"}
    assert all(len(s) == 6 for s in stages.values())
    assert stages["off"]["q:0"]["reasoning_tokens"] == 0 and stages["off"]["q:0"]["answer_tokens"] == 4
    full = stages["full"]
    assert full["q:2"]["reasoning_tokens"] == 3000 and full["q:2"]["answer_tokens"] == 4   # marker + 3
    assert full["q:2"]["calls"] == 1 and full["q:2"]["answer"] == "full answer"
    # 9000 reasoning tokens: cut at budget - 1, then the early-stop sentence and a second call
    assert full["q:5"]["reasoning_tokens"] == 8191 and full["q:5"]["calls"] == 2
    assert full["q:5"]["completion_tokens"] == 8191 + len(STOP) + 7 and full["q:5"]["answer"] == " after cut"

    t512, t2048 = stages["trunc-512"], stages["trunc-2048"]
    # reasoning of 5 and 100 tokens fits under both cuts: copied, no extra generation
    assert [t512[q]["method"] for q in ("q:0", "q:3")] == ["copied", "copied"]
    assert t512["q:0"]["answer"] == "full answer" and "token_ids" not in t512["q:0"]
    # 600 tokens: cut at 511 for budget 512, but fits under 2048
    assert t512["q:1"]["method"] == "trunc" and t512["q:1"]["reasoning_tokens"] == 511
    assert t512["q:1"]["completion_tokens"] == 511 + len(STOP) + 7 and t512["q:1"]["answer"] == " after cut"
    assert t512["q:1"]["answer_tokens"] == len(STOP) + 7
    assert t2048["q:1"]["method"] == "copied"
    # exactly 2047 reasoning tokens is what a 2048 budget allows: not cut
    assert t2048["q:4"]["method"] == "copied" and t2048["q:2"]["method"] == "trunc"

    cut_calls = [b for p, b in model.calls if p == "/v1/completions"]
    assert len(cut_calls) == 1 + 4 + 2                   # full: q5; 512: q1,q2,q4,q5; 2048: q2,q5
    assert all(c["prompt"][:3] == [1, 2, 3] and c["prompt"][-4:] == STOP for c in cut_calls)
    assert all(c["max_tokens"] == labels.ANSWER_CAP and c["temperature"] == 1.0 for c in cut_calls)
    assert sorted(len(c["prompt"]) for c in cut_calls)[:4] == [3 + 511 + 4] * 4
    think_calls = [b for p, b in model.calls if p == "/v1/chat/completions" and "return_token_ids" in b]
    assert all(b["temperature"] == 1.0 and b["top_k"] == 20 and b["max_tokens"] == 8191 for b in think_calls)
    off_calls = [b for p, b in model.calls if p == "/v1/chat/completions" and "return_token_ids" not in b]
    assert all(b["temperature"] == 0.7 and b["max_tokens"] == labels.ANSWER_CAP for b in off_calls)


def test_an_answer_cut_by_the_budget_is_finished_without_the_early_stop_sentence():
    model = FakeModel()                                  # 509 reasoning + marker + 1 of 3 answer tokens = 511
    rec = labels.run_budget(model, "m", {"qid": "q:9", "prompt": "question 9"}, 512, MARK, STOP)
    assert rec["ok"] and rec["calls"] == 2 and rec["reasoning_tokens"] == 509
    assert rec["answer"] == "full answer after cut" and rec["finish_reason"] == "stop"
    assert rec["completion_tokens"] == 511 + 7 and rec["answer_tokens"] == 2 + 7
    cont = [b for p, b in model.calls if p == "/v1/completions"][0]
    assert cont["prompt"] == [1, 2, 3] + [7] * 509 + [MARK, 5000] and cont["max_tokens"] == labels.ANSWER_CAP - 1


def test_budget_run_reports_failures():
    item = {"qid": "q:1", "prompt": "question 1"}
    assert labels.run_budget(FakeModel(fail_first=1), "m", item, 512, MARK, STOP)["ok"] is False
    rec = labels.run_budget(FakeModel(fail_continue=True), "m", item, 512, MARK, STOP)
    assert rec["ok"] is False and "boom" in rec["error"]
    no_ids = labels.run_budget(lambda p, b: {"choices": [{"message": {"content": "x"}}], "usage": {}}, "m", item,
                               512, MARK, STOP)
    assert no_ids["ok"] is False and "token ids" in no_ids["error"]
    off_template = labels.run_budget(lambda p, b: {
        "choices": [{"message": {"content": "x"}, "token_ids": [5], "finish_reason": "stop"}],
        "prompt_token_ids": [1, 2, MARK, 3], "usage": {"prompt_tokens": 4}}, "m", item, 512, MARK, STOP)
    assert off_template["ok"] is False and "thinking is off" in off_template["error"]
    full = labels.run_budget(FakeModel(), "m", item, 8192, MARK, STOP, keep_ids=True)
    cut = labels.run_trunc(FakeModel(fail_continue=True), "m", item, 512, full, MARK, STOP)
    assert cut["ok"] is False and cut["method"] == "trunc"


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
    rec = labels.run_trunc(FakeModel(), "m", ITEMS[0], 512, {"ok": False}, MARK, STOP)
    assert rec["ok"] is False and "full run" in rec["error"]


def test_a_crashing_item_is_recorded_not_fatal(tmp_path):
    def boom(item):
        raise ValueError("bad item")
    done = labels.run_stage(tmp_path / "x.jsonl", ITEMS[:2], boom, concurrency=1)
    assert done == {} and "ValueError" in (tmp_path / "x.jsonl").read_text()
