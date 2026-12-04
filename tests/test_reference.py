import numpy as np
import pandas as pd

from src.reference import calendar_slots, fit_climatology, n_slots, reference_alarm


def test_calendar_slots_daily_and_weekly():
    ts = pd.to_datetime(["2020-01-06 00:00", "2020-01-06 00:10", "2020-01-06 23:50",
                         "2020-01-07 00:10", "2020-01-12 23:50"])   # Mon, Mon, Mon, Tue, Sun
    assert calendar_slots(ts, 600, weekly=False).tolist() == [0, 1, 143, 1, 143]
    assert calendar_slots(ts, 600, weekly=True).tolist() == [0, 1, 143, 145, 1007]
    assert n_slots(600, weekly=False) == 144 and n_slots(300, weekly=True) == 2016


def test_fit_climatology_shrinks_to_node_rate_and_respects_population():
    e = np.array([[1, 0], [1, 0], [1, 1], [0, 0]], bool)
    slots = np.array([0, 0, 1, 1])
    p = fit_climatology(e, np.ones((4, 2), bool), slots, 2)
    r0, r1 = 4 / 6, 2 / 6                             # Laplace node rates (3/4 and 1/4 events)
    assert np.allclose(p[:, 0], [(2 + 2 * r0) / 4, (1 + 2 * r0) / 4])
    assert np.allclose(p[:, 1], [(0 + 2 * r1) / 4, (1 + 2 * r1) / 4])
    pop = np.ones((4, 2), bool)
    pop[1] = False                                    # row 1 is an event for node 0, not a decision
    p = fit_climatology(e, pop, slots, 2)
    assert np.isclose(p[0, 0], (1 + 2 * 3 / 5) / 3)  # node-0 rate (2+1)/(3+2)


def test_sparse_event_free_cell_does_not_alarm_at_high_rho():
    # 10 event-free decisions in slot 0; 1 event in 100 decisions in slot 1 (low node base rate).
    slots = np.array([0] * 10 + [1] * 100)
    e = np.zeros((110, 1), bool)
    e[10] = True
    p = fit_climatology(e, np.ones((110, 1), bool), slots, 2)
    assert not reference_alarm(p, np.array([0]), 20.0)[0, 0]   # flat Laplace would alarm here


def test_reference_alarm_uses_the_bayes_threshold():
    p = np.array([[0.5]])
    slots = np.array([0])
    assert not reference_alarm(p, slots, 1.0)[0, 0]   # 0.5 > 1/2 is False
    assert reference_alarm(p, slots, 2.0)[0, 0]       # 0.5 > 1/3
