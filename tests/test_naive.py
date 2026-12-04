import numpy as np
from src.naive import persistence_forecast, seasonal_naive_forecast


def test_persistence_repeats_last_observed_step():
    # x: [W, N, In]
    x = np.array([[[1.0, 2.0, 3.0], [10.0, 11.0, 12.0]]])
    out = persistence_forecast(x, horizon=4)
    assert out.shape == (1, 2, 4)
    assert np.allclose(out[0, 0], [3.0, 3.0, 3.0, 3.0])
    assert np.allclose(out[0, 1], [12.0, 12.0, 12.0, 12.0])


def test_seasonal_naive_reads_one_period_back():
    # series: [T, N]; period 4, input_len 2, horizon 2
    series = np.arange(20, dtype=float).reshape(10, 2)
    # window 0 forecasts t=2,3 using t=2-4=-2 -> unavailable, so start_index must skip it
    out, valid = seasonal_naive_forecast(
        series, window_starts=np.array([4]), input_len=2, horizon=2, period=4
    )
    assert valid.tolist() == [True]
    # targets are t=6,7 ; lookback t=2,3
    assert np.allclose(out[0], series[2:4].T)


def test_seasonal_naive_marks_unavailable_windows_invalid():
    series = np.arange(20, dtype=float).reshape(10, 2)
    out, valid = seasonal_naive_forecast(
        series, window_starts=np.array([0]), input_len=2, horizon=2, period=4
    )
    assert valid.tolist() == [False]


def test_exact_day_lag_uses_timestamps_and_falls_back_per_node():
    from src.naive import seasonal_naive_by_timestamp

    seconds = np.array([0, 600, 1800, 86400, 87000, 87600, 88200])
    series = np.arange(14, dtype=float).reshape(7, 2)
    point_valid = np.ones_like(series, dtype=bool)
    point_valid[1, 1] = False
    forecast, fallback = seasonal_naive_by_timestamp(
        series, seconds, point_valid, np.array([2, 3]), input_len=1, horizon=2
    )
    # At 1800 the next two stored targets are 86400 and 87000.
    np.testing.assert_array_equal(forecast[0, 0], series[[0, 1], 0])
    np.testing.assert_array_equal(forecast[0, 1], [series[2, 1]] * 2)
    # The 87600 target lacks the 1200 lag. Both nodes use their anchor.
    np.testing.assert_array_equal(forecast[1], np.repeat(series[3, :, None], 2, axis=1))
    np.testing.assert_array_equal(fallback, [[False, True], [True, True]])
