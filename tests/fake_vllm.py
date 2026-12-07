"""A tiny fake of the vLLM chat endpoint for tests: streams SSE chunks with a fixed delay."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        srv = self.server
        srv.requests.append(body)
        if self.path == "/tokenize":
            out = json.dumps({"count": len(body["prompt"].split())}).encode()
            self.send_response(200), self.send_header("Content-Length", str(len(out))), self.end_headers()
            self.wfile.write(out)
            return
        if srv.fail_with:
            out = json.dumps({"error": {"message": srv.fail_with}}).encode()
            self.send_response(400), self.send_header("Content-Length", str(len(out))), self.end_headers()
            self.wfile.write(out)
            return
        self.send_response(200), self.send_header("Content-Type", "text/event-stream"), self.end_headers()
        thinking_off = (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False
        n_reason = 0 if thinking_off else min(body.get("thinking_token_budget", 5), 5)
        n_answer = body["max_tokens"] if body.get("ignore_eos") else 3

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        time.sleep(srv.first_delay)
        for i in range(n_reason):
            send({"choices": [{"delta": {"reasoning": f"r{i} "}}]})
            time.sleep(srv.token_delay)
        for i in range(n_answer):
            last = i == n_answer - 1
            send({"choices": [{"delta": {"content": f"a{i} "}, "finish_reason": "stop" if last else None}]})
            time.sleep(srv.token_delay)
        send({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": n_reason + n_answer,
                                       "completion_tokens_details": {"reasoning_tokens": n_reason}}})
        self.wfile.write(b"data: [DONE]\n\n")


class FakeVLLM:
    def __init__(self, first_delay=0.05, token_delay=0.01, fail_with=""):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.requests = []
        self.server.first_delay, self.server.token_delay, self.server.fail_with = first_delay, token_delay, fail_with
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
