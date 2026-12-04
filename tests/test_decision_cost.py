import numpy as np
from src.decision_cost import contingency, decision_cost, relative_value, crossover_rho


def test_contingency_counts_all_four_cells():
    truth = np.array([[True, False], [True, False]])
    pred = np.array([[True, True], [False, False]])
    c = contingency(pred, truth)
    assert c["hit"] == 1
    assert c["false_alarm"] == 1
    assert c["miss"] == 1
    assert c["correct_negative"] == 1


def test_decision_cost_weights_misses_by_rho():
    c = {"false_alarm": 2, "miss": 3, "hit": 0, "correct_negative": 5, "n": 10}
    assert np.isclose(decision_cost(c, rho=1.0), (2 + 3) / 10)
    assert np.isclose(decision_cost(c, rho=10.0), (2 + 30) / 10)


def test_relative_value_is_one_for_perfect_forecast():
    c = {"false_alarm": 0, "miss": 0, "hit": 2, "correct_negative": 8, "n": 10}
    assert np.isclose(relative_value(c, rho=5.0), 1.0)


def test_relative_value_is_zero_for_trivial_always_alarm():
    # base rate 0.2 ; always-alarm gives FA on every non-event
    c = {"false_alarm": 8, "miss": 0, "hit": 2, "correct_negative": 0, "n": 10}
    # at large rho, never-alarm costs rho*0.2 which exceeds 0.8, so always-alarm is the
    # reference and value must be 0
    assert np.isclose(relative_value(c, rho=100.0), 0.0)


def test_crossover_returns_none_when_ranking_never_flips():
    rhos = np.array([1.0, 10.0, 100.0])
    a = np.array([0.1, 0.2, 0.3])
    b = np.array([0.2, 0.3, 0.4])
    assert crossover_rho(rhos, a, b) is None


def test_crossover_finds_the_flip_point():
    rhos = np.array([1.0, 10.0, 100.0])
    a = np.array([0.1, 0.5, 0.9])
    b = np.array([0.3, 0.4, 0.5])
    assert crossover_rho(rhos, a, b) == 10.0
