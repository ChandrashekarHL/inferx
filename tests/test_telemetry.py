import math

import pytest

from inferx.harness.telemetry import Sampler


def make(samples):
    it = iter(samples)
    clock = iter(range(1000))
    return Sampler(reader=lambda: next(it), clock=lambda: float(next(clock)))


def test_window_integrates_power():
    s = make([(10, 40, 2400, 90), (20, 45, 2400, 80), (30, 50, 2300, 85), (40, 41, 2400, 88)])
    for _ in range(4):
        s.sample_once()                      # samples at t = 0, 1, 2, 3
    w = s.window(0, 3)
    assert w.samples == 4 and w.seconds == 3
    assert w.gpu_joules == pytest.approx(15 + 25 + 35)      # trapezoids
    assert w.gpu_w_mean == pytest.approx(25)
    assert (w.temp_c_max, w.mem_available_gb_min) == (50, 80)
    part = s.window(0.5, 2.5)                # edges extend the nearest sample
    assert part.samples == 2 and part.gpu_joules == pytest.approx(0.5 * 20 + 25 + 0.5 * 30)


def test_empty_window_is_nan_not_zero():
    w = make([]).window(0, 5)
    assert w.samples == 0 and math.isnan(w.gpu_joules)


def test_short_window_between_samples_uses_neighbours():
    s = make([(10, 40, 2400, 90), (30, 50, 2300, 85)])
    s.sample_once(), s.sample_once()         # t = 0 and t = 1
    w = s.window(0.4, 0.6)
    assert w.samples == 0 and w.gpu_w_mean == pytest.approx(20)
    assert w.gpu_joules == pytest.approx(20 * 0.2) and w.temp_c_max == 50


def test_sampler_thread_and_csv(tmp_path):
    out = tmp_path / "t.csv"
    with Sampler(interval=0.01, reader=lambda: (1.0, 2.0, 3.0, 4.0), csv_path=out) as s:
        import time
        time.sleep(0.1)
    assert len(s.rows) >= 3
    lines = out.read_text().splitlines()
    assert lines[0] == "t,gpu_w,temp_c,clock_mhz,mem_available_gb" and len(lines) == len(s.rows) + 1
