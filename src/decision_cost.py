"""Cost-loss ratio evaluation of event-triggered control decisions.

Follows the relative-value framework of Richardson (Q. J. R. Meteorol. Soc., 2000) and its
discrete-event form in Buizza (Monthly Weather Review, 2001), as applied to wind-turbine icing
forecasts by Strauss et al. (J. Appl. Meteorol. Climatol., 2020).

cost(rho) = (FA + rho * Miss) / n,  rho = C_miss / C_FA
relative_value(rho) = 1 - cost_model / cost_trivial, where cost_trivial is the cheaper
of always-alarm and never-alarm at that rho. 1 = perfect, 0 = no better than trivial.
"""
import numpy as np


def contingency(pred_event: np.ndarray, true_event: np.ndarray) -> dict:
    p = np.asarray(pred_event, dtype=bool).ravel()
    t = np.asarray(true_event, dtype=bool).ravel()
    return {
        "hit": int(np.sum(p & t)),
        "false_alarm": int(np.sum(p & ~t)),
        "miss": int(np.sum(~p & t)),
        "correct_negative": int(np.sum(~p & ~t)),
        "n": int(p.size),
    }


def decision_cost(c: dict, rho: float) -> float:
    return (c["false_alarm"] + rho * c["miss"]) / c["n"]


def _trivial_cost(c: dict, rho: float) -> float:
    n = c["n"]
    n_events = c["hit"] + c["miss"]
    always_alarm = (n - n_events) / n          # false alarm on every non-event
    never_alarm = rho * n_events / n           # miss every event
    return min(always_alarm, never_alarm)


def relative_value(c: dict, rho: float) -> float:
    ref = _trivial_cost(c, rho)
    if ref <= 0:
        return float("nan")
    return 1.0 - decision_cost(c, rho) / ref


def rho_grid(lo: float = 1.0, hi: float = 100.0, n: int = 25) -> np.ndarray:
    return np.geomspace(lo, hi, n)


def cost_curve(c: dict, rhos: np.ndarray) -> np.ndarray:
    return np.array([decision_cost(c, r) for r in rhos])


def value_curve(c: dict, rhos: np.ndarray) -> np.ndarray:
    return np.array([relative_value(c, r) for r in rhos])


def crossover_rho(rhos: np.ndarray, cost_a: np.ndarray, cost_b: np.ndarray):
    """First rho at which the cheaper model changes. None if the ranking never flips."""
    sign = np.sign(cost_a - cost_b)
    nz = sign[sign != 0]
    if len(nz) == 0 or np.all(nz == nz[0]):
        return None
    for i in range(1, len(sign)):
        if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
            return float(rhos[i])
    return None
