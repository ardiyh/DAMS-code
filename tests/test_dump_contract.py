import numpy as np
import pytest
from scripts.dump_predictions import split_bounds, validate_dump


def test_validate_dump_accepts_consistent_arrays():
    pred = np.zeros((5, 3, 12))
    true = np.zeros((5, 3, 12))
    validate_dump(pred, true)  # must not raise


def test_validate_dump_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape"):
        validate_dump(np.zeros((5, 3, 12)), np.zeros((5, 4, 12)))


def test_validate_dump_rejects_all_nan_predictions():
    with pytest.raises(ValueError, match="NaN"):
        validate_dump(np.full((5, 3, 12), np.nan), np.zeros((5, 3, 12)))


def test_split_bounds_follow_companion_chronological_split():
    assert split_bounds(100, "val") == (70, 80)
    assert split_bounds(100, "test") == (80, 100)
    with pytest.raises(ValueError):
        split_bounds(100, "train")
