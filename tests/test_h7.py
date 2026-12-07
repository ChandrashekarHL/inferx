import pytest

from inferx.analysis.h7 import compare


def rows(instance, budget, trunc, direct, suffix=""):
    out = []
    for kind, flags in (("trunc", trunc), ("direct", direct)):
        for i, c in enumerate(flags):
            out.append({"instance_id": instance, "budget": budget, "stage": f"{kind}-{budget}{suffix}",
                        "qid": f"q{i}", "correct": c})
    return out


def test_identical_labels_pass():
    r = compare(rows("a@fp8", 512, [1, 0, 1, 1] * 25, [1, 0, 1, 1] * 25))
    assert len(r) == 1 and r[0]["agreement"] == 1.0 and r[0]["accuracy_gap"] == 0 and r[0]["passes"]
    assert r[0]["pairs"] == 100


def test_offsetting_disagreements_fail_on_agreement():
    # Same accuracy (50%) but the two methods get different questions right: agreement is 0.
    r = compare(rows("a@fp8", 512, [1, 0] * 50, [0, 1] * 50))[0]
    assert r["accuracy_gap"] == 0 and r["agreement"] == 0 and not r["passes"]
    assert r["only_trunc_correct"] == 50 and r["only_direct_correct"] == 50


def test_accuracy_gap_over_one_point_fails_even_with_high_agreement():
    trunc = [1] * 95 + [0] * 5
    direct = [1] * 97 + [0] * 3                       # 98% agreement, 2 point gap
    r = compare(rows("a@fp8", 2048, trunc, direct))[0]
    assert r["agreement"] == pytest.approx(0.98) and r["accuracy_gap"] == pytest.approx(-0.02)
    assert not r["passes"]


def test_exactly_at_the_thresholds_passes():
    trunc = [1] * 90 + [0] * 10 + [1] * 100           # 190/200
    direct = [1] * 80 + [0] * 10 + [1] * 10 + [1] * 100
    r = compare(rows("a@fp8", 512, trunc, direct))[0]
    assert r["agreement"] == pytest.approx(0.90) and r["accuracy_gap"] == pytest.approx(0.0)
    assert r["passes"]


def test_cells_are_per_instance_and_budget_and_need_both_stages():
    data = rows("a@fp8", 512, [1, 1], [1, 1]) + rows("b@fp8", 2048, [1, 0], [0, 0], suffix=".s1")
    data += [{"instance_id": "c@fp8", "budget": 512, "stage": "trunc-512", "qid": "q0", "correct": True}]
    data += [{"instance_id": "a@fp8", "budget": 0, "stage": "off", "qid": "q0", "correct": True}]
    res = compare(data)
    assert [(r["instance_id"], r["budget"]) for r in res] == [("a@fp8", 512), ("b@fp8", 2048)]
    assert res[1]["agreement"] == 0.5 and not res[1]["passes"]
    assert compare([]) == []
