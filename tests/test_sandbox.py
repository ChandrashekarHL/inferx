import pytest

from inferx.bench.sandbox import build_program, docker_runner, extract_code, grade_code, subprocess_runner

HE = {"kind": "humaneval", "entry_point": "add", "prompt": "def add(a, b):\n",
      "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n"}
MB = {"kind": "mbpp", "test_imports": ["import math"], "test": "assert area(1) == math.pi\n"}


def fence(code, lang="python"):
    return f"Here you go:\n```{lang}\n{code}\n```\nDone."


def test_extract_code_takes_the_last_python_block():
    answer = "```python\nx = 1\n```\ntext\n```bash\nls\n```\n```python\nx = 2\n```"
    assert extract_code(answer) == "x = 2\n"
    assert extract_code(fence("y = 3", lang="")) == "y = 3\n"
    assert extract_code("no code here") is None
    assert extract_code("```bash\nls\n```") is None


def test_build_program_adds_signature_when_only_a_body_came_back():
    full = build_program("def add(a, b):\n    return a + b\n", HE)
    assert full.count("def add") == 1 and full.rstrip().endswith("check(add)")
    body_only = build_program("    return a + b\n", HE)
    assert body_only.startswith("def add(a, b):\n    return a + b")
    assert build_program("def area(r):\n    return 3\n", MB).startswith("import math\n")
    with pytest.raises(ValueError):
        build_program("x", {"kind": "other"})


@pytest.mark.parametrize("code,ok", [
    ("def add(a, b):\n    return a + b", True),
    ("def add(a, b):\n    return a - b", False),
    ("def add(a, b)\n    return a + b", False),             # syntax error
    ("def add(a, b):\n    raise SystemExit(0)", False),      # exiting early must not count as a pass
])
def test_grade_code_humaneval(code, ok):
    passed, _ = grade_code(fence(code), HE, runner=subprocess_runner, timeout=20)
    assert passed is ok


def test_grade_code_mbpp_timeout_and_missing_block():
    assert grade_code(fence("import math\ndef area(r):\n    return math.pi * r * r"), MB, runner=subprocess_runner)[0]
    loop = fence("def area(r):\n    while True:\n        pass")
    passed, why = grade_code(loop, MB, runner=subprocess_runner, timeout=2)
    assert not passed and "timeout" in why
    assert grade_code("I would use a loop.", HE, runner=subprocess_runner) == (False, "no code block")


def test_printing_a_fake_success_line_does_not_pass():
    cheat = "def add(a, b):\n    print('ok')\n    import os\n    os._exit(0)"
    assert grade_code(fence(cheat), HE, runner=subprocess_runner, timeout=20)[0] is False


def test_docker_runner_is_locked_down(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd

        class P:
            returncode, stdout, stderr = 0, "", ""
        return P()
    monkeypatch.setattr("inferx.bench.sandbox.subprocess.run", fake_run)
    assert docker_runner("print(1)", 10) == (0, "", "")
    cmd = seen["cmd"]
    for flag in ("--network", "none", "--read-only", "--cap-drop", "ALL", "--pids-limit", "no-new-privileges"):
        assert flag in cmd
    assert cmd[cmd.index("--memory") + 1] == "2g" and any(c.endswith(":/prog:ro") for c in cmd)
