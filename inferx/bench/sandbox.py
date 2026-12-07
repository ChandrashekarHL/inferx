"""Grade coding answers (HumanEval+, MBPP+) by running their unit tests in a locked-down container.

Model-written code is untrusted. Each program runs in its own Docker container with no network,
a read-only root, a memory and process cap, as an unprivileged user, and a hard time limit.
`runner` is injectable so tests can use a plain subprocess on code they wrote themselves.
"""
from __future__ import annotations

import re
import secrets
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

SANDBOX_IMAGE = "inferx-sandbox:1"
DOCKERFILE = """FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.1.3 && useradd -m -u 1500 runner
USER runner
WORKDIR /tmp
"""
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.S)

Runner = Callable[[str, float], tuple[int, str, str]]   # (exit code, stdout, stderr); -1 = timeout


def extract_code(answer: str) -> str | None:
    """The last python (or unlabelled) fenced block; None if the answer has no code block."""
    blocks = [(lang.lower(), body) for lang, body in _FENCE.findall(answer)]
    for lang, body in reversed(blocks):
        if lang in ("python", "py", "python3", ""):
            return body
    return None


def build_program(code: str, meta: dict) -> str:
    """Join the model's code with the dataset's tests into one script that exits 0 only if all pass."""
    if meta["kind"] == "humaneval":
        # The model was asked for the whole function; if it returned only a body, prepend the signature.
        if f"def {meta['entry_point']}" not in code:
            code = meta["prompt"] + code
        return f"{code}\n\n{meta['test']}\n\ncheck({meta['entry_point']})\n"
    if meta["kind"] == "mbpp":
        imports = "\n".join(meta.get("test_imports") or [])
        return f"{imports}\n{code}\n\n{meta['test']}\n"
    raise ValueError(f"unknown code task kind: {meta['kind']!r}")


def docker_runner(program: str, timeout: float) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="inferx-sbx-") as d:
        path = Path(d) / "prog.py"
        path.write_text(program, encoding="utf-8")
        Path(d).chmod(0o755)
        path.chmod(0o644)
        cmd = ["docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp:size=64m",
               "--memory", "2g", "--memory-swap", "2g", "--cpus", "1", "--pids-limit", "128",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "-v", f"{d}:/prog:ro", SANDBOX_IMAGE,
               "timeout", "-k", "2", str(int(timeout)), "python", "/prog/prog.py"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30)
        except subprocess.TimeoutExpired:
            return -1, "", "timeout (container did not exit)"
        return p.returncode, p.stdout, p.stderr


def subprocess_runner(program: str, timeout: float) -> tuple[int, str, str]:
    """NOT a sandbox. For tests and for code you wrote yourself."""
    with tempfile.TemporaryDirectory(prefix="inferx-sbx-") as d:
        path = Path(d) / "prog.py"
        path.write_text(program, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(path)], capture_output=True, text=True,
                               timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return -1, "", "timeout"
        return p.returncode, p.stdout, p.stderr


def grade_code(answer: str, meta: dict, runner: Runner = docker_runner, timeout: float = 60.0) -> tuple[bool, str]:
    """(passed, short reason). An answer with no code block is wrong without running anything."""
    code = extract_code(answer)
    if code is None:
        return False, "no code block"
    # A program can exit 0 without running the tests (sys.exit, os._exit). It passes only if it also
    # reaches the last line and prints a token it could not have known.
    token = secrets.token_hex(16)
    rc, out, err = runner(build_program(code, meta) + f"\nprint({token!r})\n", timeout)
    if rc == 124 or rc == -1:
        return False, "timeout"
    if rc == 0 and out.strip().endswith(token):
        return True, ""
    return False, (err or "exited before the tests finished")[-400:]


def ensure_image() -> None:
    """Build the sandbox image if it is missing."""
    have = subprocess.run(["docker", "images", "-q", SANDBOX_IMAGE], capture_output=True, text=True).stdout.strip()
    if not have:
        subprocess.run(["docker", "build", "-t", SANDBOX_IMAGE, "-"], input=DOCKERFILE, text=True, check=True)
