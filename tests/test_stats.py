import numpy as np
import pytest

from inferx.analysis.stats import paired_bootstrap


def test_identical_policies_have_zero_interval():
    x = np.random.default_rng(1).integers(0, 2, size=(3, 200))
    r = paired_bootstrap(x, x, draws=500)
    assert r.diff == 0
    assert not r.significant


def test_clear_difference_is_significant_and_seeded():
    rng = np.random.default_rng(2)
    a = (rng.random((5, 400)) < 0.80).astype(float)
    b = (rng.random((5, 400)) < 0.60).astype(float)
    r1 = paired_bootstrap(a, b, draws=2000, seed=7)
    r2 = paired_bootstrap(a, b, draws=2000, seed=7)
    assert r1 == r2                                   # deterministic
    assert r1.significant and r1.low < r1.diff < r1.high
    assert r1.diff == pytest.approx(0.2, abs=0.05)
    assert paired_bootstrap(b, a, draws=2000, seed=7).high < 0


def test_pairing_tightens_the_interval():
    # Both policies share a large per-query difficulty term; pairing must cancel it.
    rng = np.random.default_rng(3)
    difficulty = rng.normal(0, 5, size=300)
    a = difficulty + 0.3 + rng.normal(0, 0.1, size=(1, 300))
    b = difficulty + rng.normal(0, 0.1, size=(1, 300))
    r = paired_bootstrap(a, b, draws=2000)
    assert r.significant and (r.high - r.low) < 0.1


def test_coverage_of_the_interval():
    # With no true difference, a 95% interval should include zero about 95% of the time.
    rng = np.random.default_rng(4)
    misses = 0
    for i in range(200):
        a = (rng.random((1, 150)) < 0.7).astype(float)
        b = (rng.random((1, 150)) < 0.7).astype(float)
        misses += paired_bootstrap(a, b, draws=400, seed=i).significant
    assert misses <= 24                               # 12%: loose bound around the nominal 5%


def test_one_dimensional_input_and_errors():
    assert paired_bootstrap([1, 0, 1, 1], [0, 0, 1, 0], draws=200).diff == pytest.approx(0.5)
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1, 0, 1])
    with pytest.raises(ValueError):
        paired_bootstrap([1, float("nan")], [1, 0])
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1, 0], level=1.5)
