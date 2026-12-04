import numpy as np
import pytest

from analysis.revision_evidence import paired_contrasts


def test_paired_gain_uses_same_draw_for_both_policies_and_reference():
    gap = np.array([[2, -1], [2, -1]])
    decisions = np.array([2, 1])
    reference = np.array([[3, 2], [0, 0]])
    # Identity draw, repeated first cycle, and repeated second cycle.
    weights = {1: np.array([[1, 1], [2, 0], [0, 2]])}
    first, zero_reference = paired_contrasts(gap, decisions, reference, weights, 0.05)
    assert first["cost_gain"] == pytest.approx(1 / 3)
    assert first["value_gain"] == pytest.approx(1 / 5)
    assert first["cost_1d_lo"] == pytest.approx(np.quantile([1 / 3, 1, -1], 0.025))
    assert first["value_1d_hi"] == pytest.approx(np.quantile([1 / 5, 2 / 3, -1 / 2], 0.975))
    assert zero_reference["cost_gain"] == pytest.approx(1 / 3)
    assert np.isnan(zero_reference["value_gain"])
    assert zero_reference["value_1d_defined_draws"] == 0
