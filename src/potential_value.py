"""Potential economic value: each model scored at its own optimal alarm threshold.

Buizza (Monthly Weather Review, 2001) defines potential economic value for discrete events
using the decision threshold that minimises cost at each cost-loss ratio, rather than one
threshold shared by all forecast systems; the underlying relative-value framework is
Richardson (Q. J. R. Meteorol. Soc., 2000). Binary ramp and congestion alarms are exactly
Buizza's discrete-event case. A single fixed threshold penalises smooth forecasts: point
forecasts have smaller swings than reality, so they under-alarm against a threshold
calibrated on reality.

The observed-event definition stays fixed; only the model's alarm threshold is swept.

The threshold is selected on the same data it is scored on, so these values are an optimistic
envelope, which is what "potential" means in this literature. They are not out-of-sample
estimates.
"""
import numpy as np

from src.decision_cost import contingency, decision_cost, relative_value

# Alarm-threshold grids. They span both trivial limits, always-alarm and never-alarm, so
# that potential value is a true best-case envelope. Buizza's potential
# value cannot be negative when the sweep reaches the trivial strategies, because a forecaster
# can always fall back to one; a negative value therefore signals a grid that is too narrow.
# The fixed operational thresholds (ramp 0.20, congestion 0.60) are both retained as grid points.
RAMP_GRID = [
    # Sentinel: `swing` is non-negative by construction, so a negative threshold alarms
    # unconditionally. This is the always-alarm limit, which delta = 0.0 does not reach:
    # `swing > 0` is False wherever a forecast reproduces the anchor exactly, which
    # seasonal_naive does on 16.2% of sdwpf (window, node) pairs. Without this point the
    # sweep cannot reach always-alarm and potential value can come out spuriously negative.
    -1.0,
    0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10,
    0.14, 0.20, 0.26, 0.34, 0.42, 0.50, 0.60, 0.80, 1.0, 1.5, 2.0, 3.0,
]
CONGESTION_GRID = [
    0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90,
    0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0,
]


def grid_for(kind):
    return RAMP_GRID if kind == "ramp" else CONGESTION_GRID


def alarm_mask(values, anchor, kind, basis, param):
    """Boolean [W, N] alarm mask at one threshold. NaN forecasts never alarm."""
    thr = (np.asarray(basis, dtype=np.float64) * float(param))[None, :, None]
    if kind == "ramp":
        swing = np.abs(np.asarray(values, dtype=np.float64)
                       - np.asarray(anchor, dtype=np.float64)[:, :, None])
        return (np.nan_to_num(swing, nan=-np.inf) > thr).any(axis=2)
    stat = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=np.inf)
    return (stat < thr).any(axis=2)


def decision_stat(values, anchor, kind):
    """Statistic compared against the alarm threshold, and the comparison direction.

    values: [W, N, H] forecasts; anchor: [W, N] value at decision time (ignored for congestion).
    Returns (stat [W, N, H], greater). A (window, node) alarms iff, at any horizon step,
    stat > threshold (greater=True, ramp: |forecast - anchor|) or stat < threshold
    (greater=False, congestion: the forecast itself). Comparisons are strict.
    NaN forecasts never alarm: -inf never exceeds a ramp threshold, +inf is never below a
    congestion threshold.
    """
    if kind == "ramp":
        stat = np.abs(np.asarray(values, dtype=np.float64)
                      - np.asarray(anchor, dtype=np.float64)[:, :, None])
        return np.nan_to_num(stat, nan=-np.inf), True
    return np.nan_to_num(np.asarray(values, dtype=np.float64), nan=np.inf), False


def sweep(values, anchor, kind, basis, e_true, grid):
    """[(threshold, contingency)] over the grid.

    The decision statistic is computed once and reused across thresholds; only the
    comparison is repeated, which keeps this affordable on the larger datasets.
    """
    basis = np.asarray(basis, dtype=np.float64)
    stat, greater = decision_stat(values, anchor, kind)
    out = []
    for g in grid:
        thr = (basis * float(g))[None, :, None]
        e_pred = (stat > thr).any(axis=2) if greater else (stat < thr).any(axis=2)
        out.append((float(g), contingency(e_pred, e_true)))
    return out


def potential_curve(swept, rhos):
    """Per rho: (min cost over thresholds, argmin threshold, relative value at that threshold)."""
    costs, params, values = [], [], []
    for r in rhos:
        best_p, best_c, best_cost = None, None, np.inf
        for p, c in swept:
            cost = decision_cost(c, r)
            if cost < best_cost:
                best_p, best_c, best_cost = p, c, cost
        costs.append(best_cost)
        params.append(best_p)
        values.append(relative_value(best_c, r))
    return np.array(costs), np.array(params), np.array(values)
