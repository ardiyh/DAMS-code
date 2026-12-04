import numpy as np
from src.events import ramp_events
from src.potential_value import alarm_mask, decision_stat, grid_for, sweep, potential_curve
from src.decision_cost import contingency


def test_alarm_mask_matches_ramp_events_at_the_same_threshold():
    rng = np.random.default_rng(0)
    values = rng.normal(50, 20, (7, 3, 4))
    anchor = rng.normal(50, 5, (7, 3))
    cap = np.array([100.0, 80.0, 120.0])
    expected = ramp_events(values, anchor, cap, 0.2)
    got = alarm_mask(values, anchor, "ramp", cap, 0.2)
    assert np.array_equal(got, expected)


def test_alarm_mask_is_monotone_in_the_threshold():
    rng = np.random.default_rng(1)
    values = rng.normal(50, 20, (20, 4, 6))
    anchor = np.full((20, 4), 50.0)
    cap = np.full(4, 100.0)
    loose = alarm_mask(values, anchor, "ramp", cap, 0.05).sum()
    tight = alarm_mask(values, anchor, "ramp", cap, 0.50).sum()
    assert loose >= tight


def test_sweep_returns_one_contingency_per_threshold():
    values = np.zeros((5, 2, 3))
    anchor = np.zeros((5, 2))
    e_true = np.zeros((5, 2), dtype=bool)
    out = sweep(values, anchor, "ramp", np.ones(2), e_true, [0.1, 0.2, 0.3])
    assert [p for p, _ in out] == [0.1, 0.2, 0.3]
    assert all(c["n"] == 10 for _, c in out)


def test_potential_curve_picks_the_cheapest_threshold_per_rho():
    # threshold A: 4 false alarms, 0 misses. threshold B: 0 false alarms, 1 miss.
    a = {"hit": 1, "false_alarm": 4, "miss": 0, "correct_negative": 5, "n": 10}
    b = {"hit": 0, "false_alarm": 0, "miss": 1, "correct_negative": 9, "n": 10}
    swept = [(0.1, a), (0.9, b)]
    rhos = np.array([1.0, 100.0])
    costs, params, values = potential_curve(swept, rhos)
    # rho=1: A costs 0.4, B costs 0.1 -> B wins
    assert params[0] == 0.9
    # rho=100: A costs 0.4, B costs 10.0 -> A wins
    assert params[1] == 0.1
    assert np.isclose(costs[0], 0.1)
    assert np.isclose(costs[1], 0.4)


def test_grids_span_both_trivial_limits():
    """A grid that cannot reach always-alarm makes potential value meaningless."""
    from src.potential_value import CONGESTION_GRID, RAMP_GRID
    assert min(RAMP_GRID) < 0.0, "ramp grid needs a sentinel below 0 to reach always-alarm"
    assert max(RAMP_GRID) >= 2.0
    assert min(CONGESTION_GRID) == 0.0
    assert max(CONGESTION_GRID) >= 2.0
    # the fixed operational thresholds must remain available
    assert 0.20 in RAMP_GRID
    assert 0.60 in CONGESTION_GRID


def test_loosest_ramp_threshold_alarms_unconditionally():
    """The always-alarm limit must fire even where the forecast equals the anchor exactly.

    This is the exact failure that delta=0.0 could not cover: seasonal_naive reproduces the
    anchor on a sizeable fraction of windows, so `swing > 0` leaves those silent.
    """
    from src.potential_value import RAMP_GRID, alarm_mask
    anchor = np.full((4, 3), 25.0)
    values = np.full((4, 3, 5), 25.0)          # swing identically zero everywhere
    cap = np.full(3, 100.0)
    assert not alarm_mask(values, anchor, "ramp", cap, 0.0).any(), "delta=0 should stay silent here"
    assert alarm_mask(values, anchor, "ramp", cap, min(RAMP_GRID)).all(), "sentinel must alarm"


def test_potential_value_is_non_negative_when_grid_reaches_trivial_limits():
    """With a real decision statistic and a full grid, falling back to a trivial
    strategy is always available, so potential value cannot be negative."""
    from src.decision_cost import rho_grid
    from src.potential_value import RAMP_GRID, potential_curve, sweep
    rng = np.random.default_rng(3)
    # a deliberately useless forecast: pure noise, uncorrelated with truth
    values = rng.normal(50.0, 10.0, (200, 5, 6))
    anchor = np.full((200, 5), 50.0)
    cap = np.full(5, 100.0)
    truth = rng.normal(50.0, 30.0, (200, 5, 6))
    e_true = ramp_events(truth, anchor, cap, 0.2)
    swept = sweep(values, anchor, "ramp", cap, e_true, RAMP_GRID)
    _, _, vals = potential_curve(swept, rho_grid())
    assert np.nanmin(vals) >= -1e-9, f"negative potential value: {np.nanmin(vals)}"


def test_decision_stat_direction_and_nan_handling():
    values = np.array([[[0.0, np.nan]]])
    anchor = np.array([[0.5]])
    stat, greater = decision_stat(values, anchor, "ramp")
    assert greater and stat[0, 0, 0] == 0.5 and stat[0, 0, 1] == -np.inf   # |0.0 - 0.5|
    stat, greater = decision_stat(values, anchor, "congestion")
    assert not greater and stat[0, 0, 0] == 0.0 and stat[0, 0, 1] == np.inf


def test_sweep_matches_alarm_mask_for_both_kinds():
    rng = np.random.default_rng(4)
    values = rng.normal(50, 20, (30, 4, 5))
    values[rng.random(values.shape) < 0.1] = np.nan
    anchor = rng.normal(50, 5, (30, 4))
    basis = rng.uniform(40, 120, 4)
    e_true = rng.random((30, 4)) < 0.3
    for kind in ("ramp", "congestion"):
        for g, c in sweep(values, anchor, kind, basis, e_true, grid_for(kind)):
            assert c == contingency(alarm_mask(values, anchor, kind, basis, g), e_true)
