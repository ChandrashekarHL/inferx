"""H7 / experiment E10: do labels made by truncation match direct thinking-budget runs?

    python -m inferx.analysis.h7 --labels data/labels/<instance>/labels.parquet

Pass rule, fixed in the plan before any data: on the pilot, correctness agrees on at least 90% of pairs
and accuracy differs by at most 1 point, per instance and budget.
"""
from __future__ import annotations

import argparse
from pathlib import Path

AGREEMENT_MIN = 0.90
ACCURACY_GAP_MAX = 0.01


def compare(rows: list[dict]) -> list[dict]:
    """One result per (instance, budget) that has both a trunc-N and a direct-N stage."""
    by: dict[tuple[str, int, str], dict[str, bool]] = {}
    for r in rows:
        kind = r["stage"].split(".")[0].partition("-")[0]
        if kind in ("trunc", "direct"):
            by.setdefault((r["instance_id"], r["budget"], kind), {})[r["qid"]] = bool(r["correct"])
    out = []
    for instance, budget in sorted({(i, b) for i, b, _ in by}):
        trunc, direct = by.get((instance, budget, "trunc")), by.get((instance, budget, "direct"))
        if not trunc or not direct:
            continue
        qids = sorted(set(trunc) & set(direct))
        if not qids:
            continue
        agree = sum(trunc[q] == direct[q] for q in qids) / len(qids)
        acc_t = sum(trunc[q] for q in qids) / len(qids)
        acc_d = sum(direct[q] for q in qids) / len(qids)
        out.append({
            "instance_id": instance, "budget": budget, "pairs": len(qids), "agreement": agree,
            "accuracy_trunc": acc_t, "accuracy_direct": acc_d, "accuracy_gap": acc_t - acc_d,
            "only_trunc_correct": sum(trunc[q] and not direct[q] for q in qids),
            "only_direct_correct": sum(direct[q] and not trunc[q] for q in qids),
            "passes": agree >= AGREEMENT_MIN and abs(acc_t - acc_d) <= ACCURACY_GAP_MAX + 1e-12,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True, type=Path, nargs="+")
    a = ap.parse_args()
    import pandas as pd
    rows = pd.concat([pd.read_parquet(p) for p in a.labels]).to_dict("records")
    res = compare(rows)
    if not res:
        raise SystemExit("no (trunc, direct) stage pairs found")
    print(pd.DataFrame(res).round(3).to_string(index=False))
    print("H7:", "PASS" if all(r["passes"] for r in res) else "FAIL", f"({len(res)} instance-budget cells)")


if __name__ == "__main__":
    main()
