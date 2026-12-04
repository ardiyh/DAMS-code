"""Decision-population masks: which (window, node) pairs a controller can be scored on.

- SDWPF: missing, unknown and abnormal SCADA records are excluded, following the dataset's own
  evaluation rules (Zhou et al., Scientific Data 2024): Patv missing; Patv <= 0 while
  Wspd > 2.5 (stopped or curtailed in wind); any blade pitch > 89 deg (feathered); abnormal
  Wdir / Ndir readings.
- Traffic speed: an exact zero is the missing-data sentinel (Li et al., DCRNN, 2018).
- Every dataset: a window whose timestamps are not evenly spaced spans a gap in the index.
  The companion SDWPF pivot drops rows in which every turbine is NaN, which leaves 37 gaps.
Solar-AL night zeros are genuine and are NOT masked; the calendar reference handles them.
"""
import numpy as np
import pandas as pd

SDWPF_COLS = ["Patv", "Wspd", "Pab1", "Pab2", "Pab3", "Wdir", "Ndir"]
WDIR_LIMIT = 180.0   # degrees; abnormal outside [-180, 180]
NDIR_LIMIT = 720.0   # degrees; abnormal outside [-720, 720]


def index_seconds(index):
    """[T] integer POSIX seconds of a DatetimeIndex, whatever unit it is stored in.

    `asi8 // 10**9` is only right for datetime64[ns]; one stored copy of sdwpf.h5 is datetime64[us].
    """
    return pd.DatetimeIndex(index).as_unit("s").asi8


def contiguous_windows(index_s, start, n_windows, input_len, horizon, step_s):
    """[W] True where every timestamp of input + horizon is exactly step_s apart.

    index_s: [T] timestamps in integer SECONDS (use index_seconds(); nanoseconds would mark
    every window as a gap). Window w covers rows
    start + w ... start + w + input_len + horizon - 1.
    """
    gap = np.diff(np.asarray(index_s, dtype=np.int64)) != int(step_s)   # [T-1]
    prefix = np.concatenate([[0], np.cumsum(gap)])                       # [T]
    span = input_len + horizon - 1
    s = start + np.arange(n_windows)
    return (prefix[s + span] - prefix[s]) == 0


def window_validity(point_valid, start, n_windows, input_len, horizon):
    """[W, N] True where the decision-time anchor and every horizon target are valid."""
    pv = np.asarray(point_valid, dtype=bool)
    s = start + np.arange(n_windows)
    out = pv[s + input_len - 1].copy()
    for k in range(horizon):
        out &= pv[s + input_len + k]
    return out


def traffic_point_valid(series):
    """[T, N] False where speed is exactly zero (missing-data sentinel).

    series: raw or inverse-transformed speeds, never z-scored values (on z-scores "> 0"
    would mean "above the mean").
    """
    return np.asarray(series) > 0


def sdwpf_point_valid(csv_path, h5_frame):
    """[T, N] validity aligned to the companion sdwpf.h5 rows and turbine order.

    Uses the same datetime construction and aggregation as scripts/preprocessing/preprocess_sdwpf.py,
    but pivots all rule columns with dropna=False and reindexes to the h5 rows (the upstream
    default dropna drops all-NaN timestamps). Asserts that Patv (NaN -> 0, clipped at 0)
    reproduces the h5 values before applying the rules.
    """
    raw = pd.read_csv(csv_path)
    raw["datetime"] = (pd.Timestamp("2020-01-01")
                       + pd.to_timedelta(raw["Day"].astype(int) - 1, unit="D")
                       + pd.to_timedelta(raw["Tmstamp"] + ":00"))
    wide = raw.pivot_table(index="datetime", columns="TurbID", values=SDWPF_COLS,
                           aggfunc="mean", dropna=False).sort_index()
    idx = pd.DatetimeIndex(h5_frame.index)

    def col(name):
        frame = wide[name].reindex(idx)
        if frame.shape[1] != h5_frame.shape[1]:
            raise ValueError(f"{name}: {frame.shape[1]} turbines vs {h5_frame.shape[1]} in h5")
        return frame.to_numpy(dtype=np.float64)

    patv, wspd = col("Patv"), col("Wspd")
    rebuilt = np.clip(np.nan_to_num(patv, nan=0.0), 0.0, None)
    if not np.allclose(rebuilt, h5_frame.to_numpy(dtype=np.float64), atol=1e-4):
        raise ValueError("raw CSV pivot does not reproduce sdwpf.h5; alignment is wrong")

    with np.errstate(invalid="ignore"):
        ok = ~np.isnan(patv)
        ok &= ~((patv <= 0) & (wspd > 2.5))
        for name in ("Pab1", "Pab2", "Pab3"):
            ok &= ~(col(name) > 89.0)
        wdir, ndir = col("Wdir"), col("Ndir")
        ok &= ~((wdir < -WDIR_LIMIT) | (wdir > WDIR_LIMIT))
        ok &= ~((ndir < -NDIR_LIMIT) | (ndir > NDIR_LIMIT))
    return ok
