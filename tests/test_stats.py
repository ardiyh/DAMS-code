import numpy as np
from src.stats import bootstrap_ci, paired_node_test, win_rate, median_delta


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 1.0, 500)
    lo, hi = bootstrap_ci(x, n_boot=500, seed=1)
    assert lo < x.mean() < hi


def test_win_rate_counts_strict_improvements():
    a = np.array([1.0, 2.0, 3.0])   # candidate
    b = np.array([2.0, 2.0, 1.0])   # reference
    assert np.isclose(win_rate(a, b), 1 / 3)


def test_median_delta_is_signed_candidate_minus_reference():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 2.0, 2.0])
    assert np.isclose(median_delta(a, b), 0.0)


def test_paired_node_test_detects_consistent_difference():
    rng = np.random.default_rng(2)
    b = rng.normal(1.0, 0.1, 60)
    a = b - 0.5
    res = paired_node_test(a, b)
    assert res["p_value"] < 0.01
    assert res["win_rate"] > 0.9


def test_paired_node_test_reports_no_effect_for_identical_input():
    x = np.linspace(1, 2, 40)
    res = paired_node_test(x, x.copy())
    assert res["p_value"] == 1.0
    assert res["win_rate"] == 0.0
