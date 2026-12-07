"""Programmatic graders for the exact-match datasets (plan section 6.5). No LLM judge.

Each grader takes the model's answer text (reasoning already stripped by the server) and the
reference, and returns True or False. Extraction is deliberately strict and deterministic:
when the answer cannot be found, the item is wrong.
"""
from __future__ import annotations

import re
from fractions import Fraction

_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?|-?\.\d+")
_BOXED = re.compile(r"\\boxed\s*\{")
_OPTION_PATTERNS = (
    re.compile(r"answer\s*(?:is|:)?\s*\(?\*{0,2}([A-J])\*{0,2}\)?(?![A-Za-z])", re.I),
    re.compile(r"^\s*\(?\*{0,2}([A-J])\*{0,2}\)?\s*[.):]?\s*$", re.M),
)


def _to_number(text: str) -> Fraction | None:
    t = text.replace(",", "").replace("$", "").replace(" ", "")
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def last_number(text: str) -> Fraction | None:
    """The last number in the text; '1,234', '$5', '3/4' and '2.50' are understood."""
    found = _NUM.findall(text)
    for raw in reversed(found):
        n = _to_number(raw)
        if n is not None:
            return n
    return None


def last_boxed(text: str) -> str | None:
    r"""Contents of the last \boxed{...}, with nested braces handled."""
    last = None
    for m in _BOXED.finditer(text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            last = text[m.end():i - 1]
    return last


def normalise_math(ans: str) -> str:
    """Light normalisation for competition-maths answers, in the spirit of the MATH graders."""
    s = ans.strip().rstrip(".").strip().strip("$").strip()
    s = re.sub(r"\\(?:left|right|!|,|;|:| )", "", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:d|t)frac", r"\\frac", s)
    s = s.replace("\\%", "").replace("%", "").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)                       # "x = 5" -> "5"
    s = s.replace(" ", "").rstrip(".")
    s = re.sub(r"(\d),(?=\d{3}(?:\D|$))", r"\1", s)                # thousands separators
    return s


def grade_number(answer: str, reference: str) -> bool:
    """GSM8K, AIME: the final number must equal the reference number."""
    got, want = last_number(answer), _to_number(str(reference))
    return got is not None and want is not None and got == want


def grade_math(answer: str, reference: str) -> bool:
    """MATH-500: compare the last boxed expression (or the last number) after normalisation."""
    boxed = last_boxed(answer)
    want = normalise_math(str(reference))
    if boxed is not None:
        got = normalise_math(boxed)
        if got == want:
            return True
        a, b = _to_number(got), _to_number(want)
        return a is not None and b is not None and a == b
    n, w = last_number(answer), _to_number(want)
    return n is not None and w is not None and n == w


def extract_option(answer: str) -> str | None:
    """The chosen option letter for multiple choice: the last 'answer is X', else a bare letter line."""
    for pat in _OPTION_PATTERNS:
        hits = pat.findall(answer)
        if hits:
            return hits[-1].upper()
    return None


def grade_option(answer: str, reference: str) -> bool:
    """MMLU-Pro and multiple-choice BBH tasks."""
    got = extract_option(answer)
    return got is not None and got == str(reference).strip().strip("()").upper()


def grade_exact(answer: str, reference: str) -> bool:
    """Free-form BBH tasks: the reference must be the final line or follow 'answer is', ignoring case."""
    want = str(reference).strip().lower().rstrip(".")
    text = answer.strip().lower()
    m = re.findall(r"answer\s*(?:is|:)\s*(.+)", text)
    cands = [m[-1]] if m else []
    cands.append(text.splitlines()[-1] if text else "")
    return any(c.strip().strip("*").rstrip(".").strip() == want for c in cands)


GRADERS = {"number": grade_number, "math": grade_math, "option": grade_option, "exact": grade_exact}
