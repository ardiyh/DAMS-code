import numpy as np
import pandas as pd
import pytest

from src.validity import (contiguous_windows, index_seconds, sdwpf_point_valid,
                          traffic_point_valid, window_validity)

COLS = ["TurbID", "Day", "Tmstamp", "Wspd", "Wdir", "Etmp", "Itmp", "Ndir",
        "Pab1", "Pab2", "Pab3", "Prtv", "Patv"]


def _row(tid, ts, wspd=5.0, wdir=0.0, ndir=0.0, pab=1.0, patv=300.0):
    return [tid, 1, ts, wspd, wdir, 20.0, 30.0, ndir, pab, pab, pab, 0.0, patv]


def test_contiguous_windows_flags_index_gaps():
    idx = np.array([0, 600, 1200, 3000, 3600, 4200])
    got = contiguous_windows(idx, start=0, n_windows=5, input_len=1, horizon=1, step_s=600)
    assert got.tolist() == [True, True, False, True, True]


def test_index_seconds_is_unit_agnostic():
    # One stored copy of sdwpf.h5 uses datetime64[us], another datetime64[ns].
    ns = pd.date_range("2020-01-01 00:10", periods=4, freq="10min")
    us = ns.as_unit("us")
    assert np.median(np.diff(us.asi8)) // 10**9 == 0        # the old expression collapses to 0
    np.testing.assert_array_equal(index_seconds(us), index_seconds(ns))
    assert index_seconds(ns)[0] == 1577837400                # 2020-01-01 00:10:00 UTC
    assert np.all(np.diff(index_seconds(us)) == 600)
    gapped = us.delete(2)
    np.testing.assert_array_equal(contiguous_windows(index_seconds(gapped), 0, 2, 1, 1, 600),
                                  [True, False])


def test_window_validity_needs_anchor_and_every_target():
    pv = np.ones((5, 2), bool)
    pv[3, 1] = False   # a target of both windows, node 1
    pv[1, 0] = False   # the anchor of window 0, node 0
    got = window_validity(pv, start=0, n_windows=2, input_len=2, horizon=2)
    assert got.tolist() == [[False, False], [True, False]]


def test_contiguous_windows_honours_start_and_uneven_lengths():
    idx = 600 * np.arange(10)
    idx[7:] += 600                      # gap between rows 6 and 7
    got = contiguous_windows(idx, start=2, n_windows=4, input_len=3, horizon=2, step_s=600)
    assert got.tolist() == [True, False, False, False]


def test_window_validity_honours_start_and_reaches_last_row():
    pv = np.ones((8, 1), bool)
    pv[7] = False                       # last row of the series
    got = window_validity(pv, start=2, n_windows=3, input_len=2, horizon=2)
    assert got[:, 0].tolist() == [True, True, False]


def test_traffic_zero_is_missing():
    assert traffic_point_valid(np.array([[0.0, 50.0]])).tolist() == [[False, True]]


def _basic_fixture(tmp_path):
    nan = float("nan")
    rows = [
        _row(1, "00:00"), _row(2, "00:00", patv=0.0),                        # T2 stopped in wind
        _row(1, "00:10", wspd=1.0, patv=0.0), _row(2, "00:10", pab=95.0, patv=10.0),
        [1, 1, "00:20"] + [nan] * 10, [2, 1, "00:20"] + [nan] * 10,         # absent from h5
        _row(1, "00:30", wdir=200.0), _row(2, "00:30", ndir=800.0, patv=250.0),
    ]
    csv = tmp_path / "raw.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(csv, index=False)
    h5 = pd.DataFrame([[300.0, 0.0], [0.0, 10.0], [300.0, 250.0]],
                      index=pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:10",
                                            "2020-01-01 00:30"]),
                      columns=["turbine_0", "turbine_1"])
    return csv, h5


def test_sdwpf_point_valid_applies_dataset_rules_and_aligns_to_h5(tmp_path):
    csv, h5 = _basic_fixture(tmp_path)
    got = sdwpf_point_valid(csv, h5)
    assert got.tolist() == [[True, False], [True, False], [False, False]]


def test_sdwpf_point_valid_covers_every_rule_and_strict_boundaries(tmp_path):
    nan = float("nan")
    rows = [
        _row(1, "00:00"),
        [2, 1, "00:00", 5.0, 0.0, 20.0, 30.0, 0.0, 1.0, 1.0, 1.0, 0.0, nan],     # Patv missing
        [1, 1, "00:10", 5.0, 0.0, 20.0, 30.0, 0.0, 1.0, 95.0, 1.0, 0.0, 10.0],   # only Pab2 > 89
        _row(2, "00:10", wdir=-200.0),                                           # Wdir below -180
        _row(1, "00:20", ndir=-800.0),                                           # Ndir below -720
        _row(2, "00:20", wspd=2.5, patv=0.0),                                    # Wspd == 2.5: valid (strict >)
        _row(1, "00:30", pab=89.0, patv=50.0),                                   # Pab == 89: valid (strict >)
        _row(2, "00:30"),
    ]
    csv = tmp_path / "rules.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(csv, index=False)
    h5 = pd.DataFrame([[300.0, 0.0], [10.0, 300.0], [300.0, 0.0], [50.0, 300.0]],
                      index=pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:10",
                                            "2020-01-01 00:20", "2020-01-01 00:30"]),
                      columns=["turbine_0", "turbine_1"])
    got = sdwpf_point_valid(csv, h5)
    assert got.tolist() == [[True, False], [False, False], [False, True], [True, True]]


def test_sdwpf_point_valid_rejects_misaligned_h5(tmp_path):
    csv, h5 = _basic_fixture(tmp_path)
    with pytest.raises(ValueError):
        sdwpf_point_valid(csv, h5[["turbine_1", "turbine_0"]])   # columns swapped: values differ
    with pytest.raises(ValueError):
        sdwpf_point_valid(csv, h5[["turbine_0"]])                # turbine count differs


def test_sdwpf_point_valid_rejects_turbine_count_mismatch(tmp_path):
    # Identical Patv for both turbines, so the allclose broadcast cannot raise before the guard.
    rows = [_row(1, "00:00"), _row(2, "00:00"), _row(1, "00:10"), _row(2, "00:10")]
    csv = tmp_path / "same.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(csv, index=False)
    h5 = pd.DataFrame([[300.0], [300.0]],
                      index=pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:10"]),
                      columns=["turbine_0"])
    with pytest.raises(ValueError, match="turbines"):
        sdwpf_point_valid(csv, h5)
