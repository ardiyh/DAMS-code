"""Zero-parameter reference forecasters.

Both operate on numpy arrays only and never load torch or a checkpoint.
"""
import numpy as np


def persistence_forecast(x: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the last observed value across the horizon.

    x: [W, N, In] input windows. Returns [W, N, horizon].
    """
    last = x[:, :, -1:]
    return np.repeat(last, horizon, axis=2)


def seasonal_naive_forecast(
    series: np.ndarray,
    window_starts: np.ndarray,
    input_len: int,
    horizon: int,
    period: int,
):
    """Forecast target t+k as the value observed one seasonal period earlier.

    series: [T, N] the FULL series (train+test) so the lookback is available.
    window_starts: indices s such that inputs are series[s : s+input_len]
        and targets are series[s+input_len : s+input_len+horizon].
    Returns (forecast [W, N, horizon], valid mask [W]).
    Windows whose lookback falls before the start of the series are marked invalid
    and their forecast rows are filled with NaN.
    """
    n_nodes = series.shape[1]
    out = np.full((len(window_starts), n_nodes, horizon), np.nan, dtype=float)
    valid = np.zeros(len(window_starts), dtype=bool)
    for i, s in enumerate(window_starts):
        t0 = s + input_len
        src0 = t0 - period
        if src0 < 0:
            continue
        out[i] = series[src0 : src0 + horizon].T
        valid[i] = True
    return out, valid


def seasonal_naive_by_timestamp(series, seconds, point_valid, window_starts, input_len, horizon):
    """Match each target at an exact 24-hour lag, with per-node persistence fallback.

    Input timestamps are strictly increasing POSIX seconds. A node uses persistence for the
    entire horizon if any lagged reading is missing, invalid or after the decision time.
    Returns forecasts [W, N, H] and the fallback mask [W, N].
    """
    seconds = np.asarray(seconds)
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("seasonal lookup requires strictly increasing timestamps")

    origins = window_starts + input_len - 1
    targets = origins[:, None] + np.arange(1, horizon + 1)
    lag_seconds = seconds[targets] - 86400
    rows = np.minimum(np.searchsorted(seconds, lag_seconds), len(seconds) - 1)
    readings = series[rows]
    matched = (seconds[rows] == lag_seconds) & (rows <= origins[:, None])
    usable = matched[:, :, None] & point_valid[rows] & np.isfinite(readings)
    fallback = ~usable.all(axis=1)
    forecast = np.where(fallback[:, :, None], series[origins, :, None], readings.transpose(0, 2, 1))
    return forecast, fallback
