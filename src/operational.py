"""Out-of-sample (operational) decision value.

Potential value (src/potential_value.py) picks each model's alarm threshold on the data it is
scored on, which gives an optimistic envelope. Here the threshold for each rho is chosen on the
validation split and frozen before the test split is read. Counts are kept per test window so
that uncertainty can be estimated by a block bootstrap over time: the moving-block bootstrap of
Kunsch (Ann. Statist. 1989) in its circular form (Politis and Romano 1992). Resampling whole
windows keeps the spatial correlation between nodes; resampling blocks of consecutive windows
keeps the temporal dependence. The intervals hold the calibrated thresholds and the
training-period climatology fixed, so they do not include calibration uncertainty.
"""
import numpy as np

from src.potential_value import decision_stat


def per_window_counts(alarm, e_true, population):
    """Per-window false alarms and misses over the decision population: ([W], [W])."""
    a = np.asarray(alarm, dtype=bool)
    e = np.asarray(e_true, dtype=bool)
    p = np.asarray(population, dtype=bool)
    fa = np.sum(a & ~e & p, axis=1)
    miss = np.sum(~a & e & p, axis=1)
    return fa.astype(np.int64), miss.astype(np.int64)


def threshold_counts(values, anchor, kind, basis, e_true, population, grid):
    """Per-threshold, per-window counts: (fa [G, W], miss [G, W])."""
    stat, greater = decision_stat(values, anchor, kind)
    # Alarm iff some horizon step crosses the threshold, i.e. iff the extreme over the horizon does.
    extreme = stat.max(axis=2) if greater else stat.min(axis=2)
    del stat
    basis = np.asarray(basis, dtype=np.float64)
    fa, miss = [], []
    for g in grid:
        thr = (basis * float(g))[None, :]
        alarm = extreme > thr if greater else extreme < thr
        f, m = per_window_counts(alarm, e_true, population)
        fa.append(f)
        miss.append(m)
    return np.stack(fa), np.stack(miss)


def total_cost(fa, miss, n, rho):
    """(sum FA + rho * sum miss) / n over the last axis."""
    return (np.sum(fa, axis=-1) + float(rho) * np.sum(miss, axis=-1)) / float(n)


def calibrate(fa_val, miss_val, n_val, rhos):
    """[R] grid index that minimises validation cost at each rho.

    fa_val, miss_val: [G, W] per-threshold, per-window counts. Passing [G] totals would collapse
    to a scalar and silently return index 0, the always-alarm sentinel for ramps.
    Ties go to the lowest index: the most-alarming threshold for ramps (the -1.0 sentinel first),
    the least-alarming one for congestion. Exact ties between different alarm sets can occur
    only at whole-number rho.
    """
    if np.ndim(fa_val) != 2 or np.shape(fa_val) != np.shape(miss_val) or n_val <= 0:
        raise ValueError("calibrate expects [G, W] count arrays of equal shape and n_val > 0")
    return np.array([int(np.argmin(total_cost(fa_val, miss_val, n_val, r))) for r in rhos])


def value_vs_trivial(cost, base_rate, rho):
    """Richardson/Buizza relative value against the cheaper of always- and never-alarm."""
    ref = min(1.0 - base_rate, float(rho) * base_rate)
    return float("nan") if ref <= 0 else float(1.0 - cost / ref)


def value_vs_reference(cost, ref_cost):
    """Relative value against a reference strategy's cost (here: the calendar climatology)."""
    return float("nan") if ref_cost <= 0 else float(1.0 - cost / ref_cost)


def block_bootstrap(n_windows, block, n_boot, seed=0):
    """[n_boot, n_windows] circular moving-block resample of window indices."""
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_windows // block)
    starts = rng.integers(0, n_windows, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_windows
    return idx.reshape(n_boot, -1)[:, :n_windows]
