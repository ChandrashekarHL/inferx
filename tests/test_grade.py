import pytest

from inferx.bench.grade import (
    GRADERS,
    extract_option,
    grade_exact,
    grade_math,
    grade_number,
    grade_option,
    last_boxed,
    normalise_math,
)


@pytest.mark.parametrize("answer,ref,ok", [
    ("The train is moving for 169 minutes.", "169", True),
    ("So 205 - 36 = 169", "169", True),
    ("She earns $1,234.00 in total", "1234", True),
    ("The answer is 3/4", "0.75", True),
    ("It is 170.", "169", False),
    ("I cannot tell.", "169", False),
    ("First 169, then finally 12", "169", False),          # last number wins
    ("-5", "-5", True),
])
def test_grade_number(answer, ref, ok):
    assert grade_number(answer, ref) is ok


def test_last_boxed_handles_nesting():
    assert last_boxed(r"so \boxed{1} and then \boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert last_boxed("no box") is None
    assert last_boxed(r"\boxed{unclosed") is None


@pytest.mark.parametrize("raw,norm", [
    (r"\dfrac{3}{4}", "3/4"), (r"x = 5", "5"), (r"\text{east}", "east"), ("1,000", "1000"),
    (r"90^\circ", "90"), (r"\left(1, 2\right)", "(1,2)"), ("$12$.", "12"),
])
def test_normalise_math(raw, norm):
    assert normalise_math(raw) == norm


@pytest.mark.parametrize("answer,ref,ok", [
    (r"Thus \boxed{\dfrac{3}{4}}", r"\frac{3}{4}", True),
    (r"\boxed{0.75}", r"\frac{3}{4}", True),
    (r"\boxed{x=5}", "5", True),
    (r"\boxed{(1, 2)}", "(1,2)", True),
    (r"\boxed{7}", "8", False),
    ("The result is 42", "42", True),                      # no box: fall back to the last number
    ("no idea", "42", False),
])
def test_grade_math(answer, ref, ok):
    assert grade_math(answer, ref) is ok


@pytest.mark.parametrize("answer,want", [
    ("The answer is (C).", "C"), ("Answer: **B**", "B"), ("I think A, but the answer is D", "D"),
    ("reasoning...\n\nE", "E"), ("(J)", "J"), ("An apple is a fruit", None), ("", None),
])
def test_extract_option(answer, want):
    assert extract_option(answer) == want


def test_grade_option_and_exact():
    assert grade_option("The answer is (C)", "C") and grade_option("answer: c", "(C)")
    assert not grade_option("The answer is (C)", "D") and not grade_option("unsure", "C")
    assert grade_exact("Let me think.\nThe answer is Yes.", "yes")
    assert grade_exact("valid", "Valid") and not grade_exact("It might be valid or invalid", "valid")
    assert set(GRADERS) == {"number", "math", "option", "exact"}
