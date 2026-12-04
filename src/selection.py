"""Model selection over (decision cost, compute budget).

Picks the cheapest model among those whose latency fits a per-cycle compute budget, and
checks the rule with leave-one-dataset-out regret. Used by analysis/run_all.py.
"""
import numpy as np


def admissible(latency_ms: dict, budget_ms: float) -> list:
    return [m for m, lat in latency_ms.items() if lat <= budget_ms]


def select(cost: dict, latency_ms: dict, budget_ms: float):
    """Cheapest decision cost among models that fit the budget. None if none fit."""
    cands = [m for m in admissible(latency_ms, budget_ms) if m in cost]
    if not cands:
        return None
    return min(cands, key=lambda m: cost[m])


def lodo_regret(cost_per_dataset: dict, latency_ms: dict, budget_ms: float) -> dict:
    """Leave-one-dataset-out validation of the selection rule.

    For each held-out dataset: fit the rule on the others (lowest MEAN decision cost
    among admissible models), apply it to the held-out set, and report the regret
    against that set's oracle choice.
    """
    out = {}
    names = list(cost_per_dataset)
    for held in names:
        train = [d for d in names if d != held]
        models = set(latency_ms) & set.intersection(
            *[set(cost_per_dataset[d]) for d in names]
        )
        adm = sorted(m for m in models if latency_ms[m] <= budget_ms)
        if not adm:
            out[held] = {"chosen": None, "regret": float("nan")}
            continue
        mean_cost = {m: float(np.mean([cost_per_dataset[d][m] for d in train])) for m in adm}
        chosen = min(adm, key=lambda m: mean_cost[m])
        held_costs = {m: cost_per_dataset[held][m] for m in adm}
        oracle = min(adm, key=lambda m: held_costs[m])
        out[held] = {
            "chosen": chosen,
            "oracle": oracle,
            "chosen_cost": held_costs[chosen],
            "oracle_cost": held_costs[oracle],
            "regret": float(held_costs[chosen] - held_costs[oracle]),
        }
    return out
