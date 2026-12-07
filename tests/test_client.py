import math

import pytest

from inferx.harness.client import build_body, chat, tokenize_count
from tests.fake_vllm import FakeVLLM

MSG = [{"role": "user", "content": "hi"}]


def test_build_body_thinking_modes():
    off = build_body("m", MSG, max_tokens=10, thinking=0)
    assert off["chat_template_kwargs"] == {"enable_thinking": False} and "thinking_token_budget" not in off
    budget = build_body("m", MSG, max_tokens=10, thinking=512)
    assert budget["thinking_token_budget"] == 512 and "chat_template_kwargs" not in budget
    free = build_body("m", MSG, max_tokens=10, thinking=None)
    assert "thinking_token_budget" not in free and "chat_template_kwargs" not in free
    forced = build_body("m", MSG, max_tokens=10, force_tokens=True)
    assert forced["min_tokens"] == 10 and forced["ignore_eos"] is True
    with pytest.raises(ValueError):
        build_body("m", MSG, max_tokens=10, thinking=-1)


def test_chat_times_reasoning_and_answer_separately():
    with FakeVLLM(first_delay=0.08, token_delay=0.02) as fake:
        r = chat(fake.url, build_body("m", MSG, max_tokens=50, thinking=512))
    assert r.ok and r.finish_reason == "stop"
    assert (r.prompt_tokens, r.completion_tokens, r.reasoning_tokens) == (7, 8, 5)
    assert 0.07 < r.ttft_s < r.ttfa_s < r.e2e_s          # the answer starts after the reasoning
    assert r.ttfa_s - r.ttft_s > 0.08                     # five reasoning tokens at 20 ms
    assert r.tpot_s == pytest.approx((r.e2e_s - r.ttft_s) / 7)
    assert r.answer == "a0 a1 a2 " and r.reasoning.startswith("r0 ")
    assert "answer" not in r.row()


def test_chat_thinking_off_and_forced_length():
    with FakeVLLM() as fake:
        r = chat(fake.url, build_body("m", MSG, max_tokens=20, thinking=0, force_tokens=True), keep_text=False)
    assert r.ok and r.completion_tokens == 20 and r.reasoning_tokens == 0
    assert r.ttft_s == pytest.approx(r.ttfa_s) and r.answer == ""


def test_chat_reports_errors_without_raising():
    with FakeVLLM(fail_with="bad request") as fake:
        r = chat(fake.url, build_body("m", MSG, max_tokens=5))
    assert not r.ok and "HTTP 400" in r.error and math.isnan(r.e2e_s)
    r = chat("http://127.0.0.1:9", build_body("m", MSG, max_tokens=5), timeout=2)
    assert not r.ok and r.error


def test_tokenize_count():
    with FakeVLLM() as fake:
        assert tokenize_count(fake.url, "m", "one two three") == 3
