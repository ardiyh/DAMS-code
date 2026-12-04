import numpy as np
import pytest

from analysis.diagnostics_v2 import (COST_RTOL, check_cost, rates, reference_in_force,
                                     zero_anchor_stats)

# Two windows, three nodes. Decisions outside pop (cells (1, 2) only) must be ignored.
ALARM = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
EVENT = np.array([[1, 0, 0], [1, 1, 1]], dtype=bool)
POP = np.array([[1, 1, 1], [1, 1, 0]], dtype=bool)
# In pop: events at (0,0) alarm, (1,0) quiet, (1,1) alarm; non-events at (0,1) alarm, (0,2) quiet.


def test_rates_exact_values():
    r = rates(ALARM, EVENT, POP)
    assert r["hit_rate"] == 2 / 3
    assert r["false_alarm_rate"] == 1 / 2
    assert r["alarm_share"] == 3 / 5
    assert r["quiet_share"] == 2 / 5
    assert r["p_event_given_quiet"] == 1 / 2


def _random_case(seed=0, shape=(40, 7)):
    rng = np.random.default_rng(seed)
    a, e, p = (rng.random(shape) < q for q in (0.4, 0.3, 0.7))
    return a, e, p, rng.choice([0.0, 1.0, np.nan], size=shape)


def test_rates_equal_flat_in_population_subset():
    a, e, p, _ = _random_case()
    assert rates(a, e, p) == rates(a[p], e[p], np.ones(p.sum(), dtype=bool))


def test_zero_anchor_stats_equal_flat_in_population_subset():
    a, e, p, anchor = _random_case()
    assert (zero_anchor_stats(a, e, p, anchor)
            == zero_anchor_stats(a[p], e[p], np.ones(p.sum(), dtype=bool), anchor[p]))


def test_shape_mismatch_is_refused_not_broadcast():
    a, e, p, anchor = _random_case(shape=(4, 3))
    with pytest.raises(ValueError):
        rates(a, e[:, :1], p)                       # broadcastable, still refused
    with pytest.raises(ValueError):
        rates(a[0], e, p)
    with pytest.raises(ValueError):
        zero_anchor_stats(a, e, p[:1], anchor)
    with pytest.raises(ValueError):
        zero_anchor_stats(a, e, p, anchor[:, :1])
    with pytest.raises(ValueError):
        zero_anchor_stats(a, e, p, anchor[0])


def test_check_cost_tolerance():
    assert COST_RTOL == 2e-5
    assert check_cost("x", 0.1 * (1 + 2e-6), 0.1) == pytest.approx(2e-6)   # inside tolerance
    assert check_cost("x", 0.1, 0.1) == 0.0
    with pytest.raises(AssertionError):
        check_cost("x", 0.1 * (1 + 1e-3), 0.1)
    with pytest.raises(AssertionError):
        check_cost("x", 1e-9 * 3, 0.0)                                    # absolute floor is 1e-9


def test_rates_none_without_events():
    r = rates(ALARM, np.zeros_like(EVENT), POP)
    assert r["hit_rate"] is None
    assert r["false_alarm_rate"] == 3 / 5          # every in-pop alarm is a false alarm
    assert r["p_event_given_quiet"] == 0.0


def test_rates_none_without_non_events():
    r = rates(ALARM, np.ones_like(EVENT), POP)
    assert r["false_alarm_rate"] is None
    assert r["hit_rate"] == 3 / 5


def test_rates_none_without_quiet_decisions():
    r = rates(np.ones_like(ALARM), EVENT, POP)
    assert r["quiet_share"] == 0.0
    assert r["p_event_given_quiet"] is None
    assert r["hit_rate"] == 1.0 and r["false_alarm_rate"] == 1.0 and r["alarm_share"] == 1.0


def test_rates_empty_population_is_all_none():
    r = rates(ALARM, EVENT, np.zeros_like(POP))
    assert all(v is None for v in r.values())


def test_zero_anchor_stats():
    anchor = np.array([[0.0, 5.0, 0.0], [0.0, 0.0, 0.0]])         # (1, 2) is outside pop
    z = zero_anchor_stats(ALARM, EVENT, POP, anchor)
    # In pop the zero anchors are (0,0), (0,2), (1,0), (1,1): 4 of 5 decisions.
    assert z["zero_anchor_share"] == 4 / 5
    assert z["p_event_given_zero_anchor"] == 3 / 4                  # events at (0,0), (1,0), (1,1)
    assert z["alarm_share_at_zero_anchor"] == 2 / 4                 # alarms at (0,0), (1,1)
    # Quiet in pop: (0,2) and (1,0), both zero anchors.
    assert z["zero_anchor_share_of_quiet"] == 1.0


def test_zero_anchor_stats_none_without_zero_anchor_or_quiet():
    anchor = np.ones((2, 3))
    z = zero_anchor_stats(ALARM, EVENT, POP, anchor)
    assert z["zero_anchor_share"] == 0.0
    assert z["p_event_given_zero_anchor"] is None
    assert z["alarm_share_at_zero_anchor"] is None
    assert z["zero_anchor_share_of_quiet"] == 0.0
    z = zero_anchor_stats(np.ones_like(ALARM), EVENT, POP, np.zeros((2, 3)))
    assert z["zero_anchor_share_of_quiet"] is None


def test_zero_anchor_nan_is_not_zero():
    anchor = np.full((2, 3), np.nan)
    assert zero_anchor_stats(ALARM, EVENT, POP, anchor)["zero_anchor_share"] == 0.0


def test_reference_calendar_branch_uses_chosen_slot_type():
    # Realistic shapes: slot ids [W] (W = 3), climatology [n_slot, N] (N = 2), events [W, N].
    clim = {False: np.array([[0.0, 0.5], [0.5, 0.0]]),
            True: np.array([[0.5, 0.5], [0.0, 0.0], [0.0, 0.5]])}
    slots = {False: np.array([0, 1, 1]), True: np.array([2, 0, 1])}
    event = np.zeros((3, 2), dtype=bool)
    # rho = 10: alarm iff P(event | slot, node) > 1/11.
    daily = reference_in_force("calendar", False, clim, slots, event, 0.5, 10.0)
    assert daily.shape == (3, 2)
    assert daily.tolist() == [[False, True], [True, False], [True, False]]
    weekly = reference_in_force("calendar", True, clim, slots, event, 0.5, 10.0)
    assert weekly.shape == (3, 2)
    assert weekly.tolist() == [[False, True], [True, True], [False, False]]


def test_reference_trivial_branch_always_or_never():
    # W = 3 differs from N = 2, so a (W,) result would not broadcast against [W, N] arrays.
    slots = {False: np.zeros(3, dtype=int), True: np.zeros(3, dtype=int)}
    event = np.zeros((3, 2), dtype=bool)
    always = reference_in_force("trivial", False, None, slots, event, 0.5, 10.0)   # 0.5 < 5.0
    never = reference_in_force("trivial", False, None, slots, event, 0.05, 10.0)   # 0.95 > 0.5
    assert always.shape == (3, 2) and always.all()
    assert never.shape == (3, 2) and not never.any()
    tie = reference_in_force("trivial", False, None, slots, event, 0.5, 1.0)       # 1 - s == rho s
    assert tie.shape == (3, 2) and not tie.any()    # a tie is never-alarm, as in analyse()


def test_reference_trivial_branch_feeds_rates():
    slots = {False: np.zeros(2, dtype=int), True: np.zeros(2, dtype=int)}
    ref = reference_in_force("trivial", False, None, slots, EVENT, 0.5, 10.0)
    r = rates(ref, EVENT, POP)
    assert r["hit_rate"] == 1.0 and r["false_alarm_rate"] == 1.0 and r["alarm_share"] == 1.0
