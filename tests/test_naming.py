from datetime import date

import pytest

from inferx.naming import config_id, instance_id, parse_config, parse_instance, run_id


def test_round_trip():
    inst = instance_id("qwen3.6-27b", "fp8")
    assert inst == "qwen3.6-27b@fp8"
    assert parse_instance(inst) == ("qwen3.6-27b", "fp8")
    cfg = config_id(inst, 2048)
    assert cfg == "qwen3.6-27b@fp8#t2048"
    assert parse_config(cfg) == (inst, 2048)


@pytest.mark.parametrize("bad", ["qwen3.6-27b", "Qwen@fp8", "a@b@c", "@fp8", "x@"])
def test_bad_instance(bad):
    with pytest.raises(ValueError):
        parse_instance(bad)


@pytest.mark.parametrize("bad", ["qwen3.6-27b@fp8", "qwen3.6-27b@fp8#2048", "qwen3.6-27b#t0", "a@b#t-1"])
def test_bad_config(bad):
    with pytest.raises(ValueError):
        parse_config(bad)


def test_run_id():
    assert run_id(date(2026, 12, 9), "p3", "spark", "a1b2c3d4") == "2026-12-09_p3_spark_a1b2c3"
    with pytest.raises(ValueError):
        run_id(date(2026, 12, 9), "p3", "spark", "nothex")
