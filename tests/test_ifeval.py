import sys

import pytest

from inferx.bench import ifeval

FAKE_REGISTRY = '''
class NoComma:
    def __init__(self, iid): self.iid = iid
    def build_description(self, **kw): self.kw = kw
    def get_instruction_args(self): return None
    def check_following(self, response): return "," not in response

class MinWords:
    def __init__(self, iid): self.iid = iid
    def build_description(self, **kw):
        if "prompt" in kw: self.prompt = kw["prompt"]
        else: self.n = kw.get("num_words", 1)
    def get_instruction_args(self): return {"num_words": self.n, "prompt": None}
    def check_following(self, response): return len(response.split()) >= self.n and hasattr(self, "prompt")

INSTRUCTION_DICT = {"punctuation:no_comma": NoComma, "length:min_words": MinWords}
'''

META = {"instruction_id_list": ["punctuation:no_comma", "length:min_words"],
        "kwargs": [{}, {"num_words": 3, "relation": None}]}


def _forget_lm_eval():
    for name in [m for m in sys.modules if m == "lm_eval" or m.startswith("lm_eval.")]:
        sys.modules.pop(name, None)
    ifeval.registry.cache_clear()


@pytest.fixture
def fake_lm_eval(tmp_path, monkeypatch):
    """A fake lm_eval whose tasks package refuses to import, like the real one without its dependencies."""
    pkg = tmp_path / "lm_eval"
    (pkg / "tasks" / "ifeval").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tasks" / "__init__.py").write_text("raise ImportError('heavy framework not installed')")
    (pkg / "tasks" / "ifeval" / "instructions_registry.py").write_text(FAKE_REGISTRY)
    monkeypatch.syspath_prepend(str(tmp_path))
    _forget_lm_eval()
    yield
    _forget_lm_eval()


def test_registry_loads_without_the_framework(fake_lm_eval):
    assert set(ifeval.registry()) == {"punctuation:no_comma", "length:min_words"}


def test_strict_grading_needs_every_instruction(fake_lm_eval):
    checks = ifeval.check_instructions("one two three", "p", META["instruction_id_list"], META["kwargs"])
    assert checks == [True, True]
    assert ifeval.grade_ifeval("one two three", "p", META) is True
    assert ifeval.grade_ifeval("one, two three", "p", META) is False      # comma
    assert ifeval.grade_ifeval("one two", "p", META) is False             # too short
    assert ifeval.grade_ifeval("   ", "p", META) is False                 # empty answers never pass


def test_missing_lm_eval_gives_a_clear_error(monkeypatch):
    _forget_lm_eval()
    monkeypatch.setattr(ifeval.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="lm-eval is not installed"):
        ifeval.registry()
    _forget_lm_eval()
