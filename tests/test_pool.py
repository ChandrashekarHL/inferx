import pytest

from inferx.pool import load_pool


@pytest.fixture(scope="module")
def pool():
    return load_pool()


def test_pool_matches_plan(pool):
    assert len(pool.instances) == 11
    assert len(pool.configs()) == 44
    assert len(set(pool.configs())) == 44
    assert sum(i.weights_gb for i in pool.instances if i.bits == 8) == pytest.approx(77.0)
    assert sum(i.weights_gb for i in pool.instances if i.bits == 4) == pytest.approx(117.5)


def test_plan_figure_2_sets(pool):
    by = pool.by_id()

    def fp(ids):
        return sum(by[i].footprint_gb for i in ids)

    small8 = ["qwen3.5-2b@fp8", "qwen3.5-4b@fp8", "qwen3.5-9b@fp8", "qwen3.6-27b@fp8", "qwen3.6-35b-a3b@fp8"]
    assert fp(small8) == pytest.approx(97.0)
    big_plus_small = ["qwen3.5-122b-a10b@gptq-int4", "qwen3.5-2b@4bit", "qwen3.5-4b@4bit", "qwen3.5-9b@4bit"]
    assert fp(big_plus_small) == pytest.approx(97.5)
    assert fp(["qwen3.5-122b-a10b@gptq-int4", "qwen3.6-35b-a3b@nvfp4"]) == pytest.approx(105.0)


def test_feasible_sets(pool):
    everything = pool.feasible_sets(1e9)
    assert len(everything) == 2**11 - 1
    at72 = pool.feasible_sets(72)
    by = pool.by_id()
    assert at72 and all(sum(by[i].footprint_gb for i in s) <= 72 for s in at72)
    assert not any("qwen3.5-122b-a10b@gptq-int4" in s for s in at72)   # 78 GB alone
    assert any("qwen3.5-122b-a10b@gptq-int4" in s for s in pool.feasible_sets(92))
    assert pool.feasible_sets(72) == pool.feasible_sets(72)             # deterministic order
    dedup = pool.feasible_sets(72, one_precision_per_model=True)
    assert len(dedup) < len(at72)
    assert all(len({i.split("@")[0] for i in s}) == len(s) for s in dedup)
