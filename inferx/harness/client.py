"""Timed client for one OpenAI-compatible chat request (standard library only).

Streams the response so it can time the first token, the first answer token (a reasoning
model's first token opens its reasoning, not its answer) and the end of the request.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass


@dataclass
class ChatResult:
    ok: bool
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    t_start: float = 0.0          # wall clock (time.time) when the request was sent
    ttft_s: float = float("nan")  # first token of any kind
    ttfa_s: float = float("nan")  # first answer token
    e2e_s: float = float("nan")
    tpot_s: float = float("nan")  # seconds per output token after the first
    finish_reason: str = ""
    answer: str = ""
    reasoning: str = ""

    def row(self) -> dict:
        d = asdict(self)
        d.pop("answer"), d.pop("reasoning")
        return d


def build_body(model: str, messages: list[dict], *, max_tokens: int, thinking: int | None = 0,
               force_tokens: bool = False, seed: int = 0, temperature: float | None = None) -> dict:
    """thinking: 0 = off, None = on with no budget, N > 0 = on with a budget of N reasoning tokens."""
    body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens, "seed": seed,
                  "stream": True, "stream_options": {"include_usage": True}}
    if thinking == 0:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking is not None:
        if thinking < 0:
            raise ValueError("thinking budget cannot be negative")
        body["thinking_token_budget"] = thinking
    if force_tokens:                      # exactly max_tokens output tokens, for speed measurements
        body.update(min_tokens=max_tokens, ignore_eos=True)
    if temperature is not None:
        body["temperature"] = temperature
    return body


def chat(base_url: str, body: dict, timeout: float = 1800.0, keep_text: bool = True) -> ChatResult:
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    res = ChatResult(ok=False, t_start=time.time())
    t0 = time.perf_counter()
    answer: list[str] = []
    reasoning: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                now = time.perf_counter() - t0
                if chunk.get("error"):
                    res.error = json.dumps(chunk["error"])[:500]
                    return res
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    c = delta.get("content") or ""
                    if (r or c) and res.ttft_s != res.ttft_s:      # NaN check: first token
                        res.ttft_s = now
                    if c and res.ttfa_s != res.ttfa_s:
                        res.ttfa_s = now
                    if r:
                        reasoning.append(r)
                    if c:
                        answer.append(c)
                    if choice.get("finish_reason"):
                        res.finish_reason = choice["finish_reason"]
                usage = chunk.get("usage")
                if usage:
                    res.prompt_tokens = usage.get("prompt_tokens", 0)
                    res.completion_tokens = usage.get("completion_tokens", 0)
                    details = usage.get("completion_tokens_details") or {}
                    res.reasoning_tokens = details.get("reasoning_tokens") or 0
    except urllib.error.HTTPError as e:
        res.error = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"
        return res
    except Exception as e:  # noqa: BLE001 - a failed request is a data point, not a crash
        res.error = f"{type(e).__name__}: {e}"[:500]
        return res
    res.e2e_s = time.perf_counter() - t0
    if res.completion_tokens == 0:
        res.error = "no usage in stream (completion_tokens = 0)"
        return res
    if res.completion_tokens > 1 and res.ttft_s == res.ttft_s:
        res.tpot_s = (res.e2e_s - res.ttft_s) / (res.completion_tokens - 1)
    if keep_text:
        res.answer, res.reasoning = "".join(answer), "".join(reasoning)
    res.ok = True
    return res


def tokenize_count(base_url: str, model: str, text: str, timeout: float = 60.0) -> int:
    req = urllib.request.Request(base_url.rstrip("/") + "/tokenize",
                                 data=json.dumps({"model": model, "prompt": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(json.load(resp)["count"])
