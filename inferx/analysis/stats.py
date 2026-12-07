"""Paired bootstrap for policy comparisons (plan section 6.8).

Scores are arrays of shape (runs, queries): one row per run (trace seed or sample),
one column per query, the same queries in the same order for both policies.
Queries are resampled together for both policies (paired); runs are resampled
separately for each policy. A difference is "significant" only if its interval excludes zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    diff: float          # mean(a) - mean(b) on the observed data
    low: float
    high: float
    level: float
    draws: int

    @property
    def significant(self) -> bool:
        return self.low > 0 or self.high < 0


def _as_2d(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("scores must have shape (runs, queries)")
    if np.isnan(arr).any():
        raise ValueError("scores contain NaN; drop or fill missing cells first")
    return arr


def paired_bootstrap(a, b, draws: int = 10_000, level: float = 0.95, seed: int = 0,
                     chunk: int = 500) -> BootstrapResult:
    a, b = _as_2d(a), _as_2d(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"policies cover different query counts: {a.shape[1]} vs {b.shape[1]}")
    if not 0 < level < 1 or draws < 1:
        raise ValueError("need 0 < level < 1 and draws >= 1")
    rng = np.random.default_rng(seed)
    n_q = a.shape[1]
    out = np.empty(draws)
    done = 0
    while done < draws:
        m = min(chunk, draws - done)
        q = rng.integers(0, n_q, size=(m, n_q))                 # same queries for both
        ra = rng.integers(0, a.shape[0], size=(m, a.shape[0]))  # runs, separately
        rb = rng.integers(0, b.shape[0], size=(m, b.shape[0]))
        # mean over resampled runs first, per query, then over resampled queries
        a_runs = a[ra].mean(axis=1)                              # (m, n_q)
        b_runs = b[rb].mean(axis=1)
        rows = np.arange(m)[:, None]
        out[done:done + m] = (a_runs[rows, q] - b_runs[rows, q]).mean(axis=1)
        done += m
    tail = (1 - level) / 2
    low, high = np.quantile(out, [tail, 1 - tail])
    return BootstrapResult(diff=float(a.mean() - b.mean()), low=float(low), high=float(high),
                           level=level, draws=draws)
