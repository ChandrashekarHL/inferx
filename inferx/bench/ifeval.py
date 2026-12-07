"""IFEval grading in strict mode, using the original Google Research checkers as shipped in lm-eval.

lm-eval's own package pulls in a large evaluation framework. Only three files are needed
(instructions.py, instructions_registry.py, instructions_util.py), so this module registers bare
stand-ins for the parent packages and imports those files directly. Install on the node with:
    uv pip install --no-deps lm-eval && uv pip install langdetect nltk immutabledict
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def registry() -> dict:
    spec = importlib.util.find_spec("lm_eval")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("lm-eval is not installed; see the docstring of inferx.bench.ifeval")
    root = Path(next(iter(spec.submodule_search_locations)))
    for name, path in (("lm_eval.tasks", root / "tasks"), ("lm_eval.tasks.ifeval", root / "tasks" / "ifeval")):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__path__ = [str(path)]
            sys.modules[name] = stub
    return importlib.import_module("lm_eval.tasks.ifeval.instructions_registry").INSTRUCTION_DICT


def check_instructions(answer: str, prompt: str, instruction_ids: list[str], kwargs: list[dict]) -> list[bool]:
    """One True/False per instruction, exactly as lm-eval's test_instruction_following_strict does it."""
    reg = registry()
    out = []
    for instruction_id, kw in zip(instruction_ids, kwargs, strict=True):
        instruction = reg[instruction_id](instruction_id)
        instruction.build_description(**{k: v for k, v in (kw or {}).items() if v})
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=prompt)
        out.append(bool(answer.strip()) and bool(instruction.check_following(answer)))
    return out


def grade_ifeval(answer: str, prompt: str, meta: dict) -> bool:
    """Strict, prompt-level: correct only if every instruction is followed."""
    return all(check_instructions(answer, prompt, meta["instruction_id_list"], meta["kwargs"]))
