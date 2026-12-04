import numpy as np
import pytest

from src.events import ramp_events
from src.operational import (block_bootstrap, calibrate, per_window_counts, threshold_counts,
                             total_cost, value_vs_reference, value_vs_trivial)
from src.potential_value import alarm_mask, grid_for, sweep


def test_per_window_counts_ignore_pairs_outside_the_population():
    alarm = np.array([[1, 1], [0, 0]], bool)
    e = np.array([[0, 1], [1, 1]], bool)
    pop = np.array([[1, 0], [1, 1]], bool)
    fa, miss = per_window_counts(alarm, e, pop)
    assert fa.tolist() == [1, 0] and miss.tolist() == [0, 2]


def test_threshold_counts_agree_with_sweep_when_population_is_everything():
    rng = np.random.default_rng(0)
    values = rng.normal(50, 20, (30, 4, 6))
    anchor = rng.normal(50, 5, (30, 4))
    cap = np.full(4, 100.0)
    grid = [0.05, 0.2, 0.5]
    e_true = ramp_events(rng.normal(50, 20, (30, 4, 6)), anchor, cap, 0.2)
    fa, miss = threshold_counts(values, anchor, "ramp", cap, e_true, np.ones((30, 4), bool), grid)
    for g, (_, c) in enumerate(sweep(values, anchor, "ramp", cap, e_true, grid)):
        assert fa[g].sum() == c["false_alarm"] and miss[g].sum() == c["miss"]


def test_calibrate_picks_the_validation_cost_minimiser_per_rho():
    fa = np.array([[4], [0]])     # threshold A: 4 false alarms, no miss
    miss = np.array([[0], [1]])   # threshold B: no false alarm, 1 miss
    assert calibrate(fa, miss, 10, np.array([1.0, 100.0])).tolist() == [1, 0]


def test_total_cost_and_values():
    assert np.isclose(total_cost(np.array([4, 0]), np.array([0, 1]), 10, 10.0), 1.4)
    assert np.isclose(value_vs_trivial(0.4, 0.2, 10.0), 0.5)      # ref = min(0.8, 2.0)
    assert np.isclose(value_vs_reference(0.3, 0.6), 0.5)
    assert np.isnan(value_vs_reference(0.3, 0.0))


def test_block_bootstrap_shape_range_and_contiguity():
    idx = block_bootstrap(n_windows=10, block=4, n_boot=3, seed=1)
    assert idx.shape == (3, 10) and idx.min() >= 0 and idx.max() < 10
    assert np.all(np.diff(idx[:, :4], axis=1) % 10 == 1)          # first block is contiguous


def test_per_window_counts_mask_both_false_alarms_and_misses():
    alarm = np.array([[1, 1], [0, 0]], bool)
    e = np.array([[0, 0], [1, 1]], bool)
    pop = np.array([[1, 0], [0, 1]], bool)
    fa, miss = per_window_counts(alarm, e, pop)
    assert fa.tolist() == [1, 0] and miss.tolist() == [0, 1]   # unmasked would be [2,0]/[0,2]


def test_threshold_counts_match_alarm_mask_for_both_kinds_with_population():
    rng = np.random.default_rng(3)
    W, N, H = 40, 5, 6
    anchor = rng.normal(50, 5, (W, N))
    values = rng.normal(50, 20, (W, N, H))
    values[:5] = anchor[:5, :, None]                 # exact-anchor forecasts (zero swing)
    values[rng.random(values.shape) < 0.05] = np.nan
    basis = rng.uniform(40, 120, N)
    e_true = rng.random((W, N)) < 0.3
    pop = rng.random((W, N)) < 0.7
    for kind in ("ramp", "congestion"):
        grid = grid_for(kind)
        fa, miss = threshold_counts(values, anchor, kind, basis, e_true, pop, grid)
        for g, thr in enumerate(grid):
            a = alarm_mask(values, anchor, kind, basis, thr)
            assert fa[g].sum() == int((a & ~e_true & pop).sum())
            assert miss[g].sum() == int((~a & e_true & pop).sum())


def test_calibrate_rejects_totals_instead_of_per_window_counts():
    with pytest.raises(ValueError):
        calibrate(np.array([4, 0]), np.array([0, 1]), 10, np.array([1.0]))


def test_block_bootstrap_is_seeded_uniform_and_mixes_blocks():
    a = block_bootstrap(1000, 50, 200, seed=7)
    assert np.array_equal(a, block_bootstrap(1000, 50, 200, seed=7))
    assert not np.array_equal(a, block_bootstrap(1000, 50, 200, seed=8))
    mult = np.bincount(a.ravel(), minlength=1000) / 200
    assert mult.min() > 0.5 and mult.max() < 1.5           # every window sampled about once
    assert all(len(np.unique(row)) > 1 for row in a[:, ::50])   # blocks start in different places
