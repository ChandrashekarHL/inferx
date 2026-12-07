"""The model pool: instances, configurations and the resident sets that fit in memory."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import yaml

from .naming import config_id, instance_id

DEFAULT_POOL = Path(__file__).resolve().parent.parent / "configs" / "instances.yaml"


@dataclass(frozen=True)
class Instance:
    model: str
    fmt: str
    bits: int
    kind: str          # "dense" or "moe"
    active_b: float    # billions of parameters read per token
    weights_gb: float
    cache_gb: float
    repo: str | None

    @property
    def id(self) -> str:
        return instance_id(self.model, self.fmt)

    @property
    def footprint_gb(self) -> float:
        return self.weights_gb + self.cache_gb


@dataclass(frozen=True)
class Pool:
    instances: tuple[Instance, ...]
    thinking_budgets: tuple[int, ...]

    def by_id(self) -> dict[str, Instance]:
        return {i.id: i for i in self.instances}

    def configs(self) -> list[str]:
        return [config_id(i.id, b) for i in self.instances for b in self.thinking_budgets]

    def feasible_sets(self, budget_gb: float, one_precision_per_model: bool = False) -> list[frozenset[str]]:
        """Every non-empty resident set whose weights plus cache reserve fit in budget_gb.

        The pool is small (2^11 sets), so this is an exact enumeration, in a fixed order.
        """
        out: list[frozenset[str]] = []
        for k in range(1, len(self.instances) + 1):
            for combo in combinations(self.instances, k):
                if sum(i.footprint_gb for i in combo) > budget_gb + 1e-9:
                    continue
                if one_precision_per_model and len({i.model for i in combo}) < len(combo):
                    continue
                out.append(frozenset(i.id for i in combo))
        return out


def load_pool(path: str | Path = DEFAULT_POOL) -> Pool:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    instances = tuple(Instance(**row) for row in raw["instances"])
    ids = [i.id for i in instances]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate instance ids in pool")
    budgets = tuple(raw["thinking_budgets"])
    if list(budgets) != sorted(set(budgets)):
        raise ValueError("thinking budgets must be unique and ascending")
    return Pool(instances=instances, thinking_budgets=budgets)
