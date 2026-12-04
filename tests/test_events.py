import numpy as np
from src.events import ramp_events, congestion_events, onset_population


def test_ramp_event_fires_when_swing_exceeds_threshold():
    # [W, N, H]; capacity 100, delta 0.2 -> threshold 20
    series = np.array([[[10.0, 12.0, 45.0]]])   # swing from anchor 10 -> 45 = 35
    anchor = np.array([[10.0]])
    out = ramp_events(series, anchor, capacity=np.array([100.0]), delta=0.2)
    assert out.tolist() == [[True]]


def test_ramp_event_silent_when_swing_below_threshold():
    series = np.array([[[10.0, 12.0, 15.0]]])
    anchor = np.array([[10.0]])
    out = ramp_events(series, anchor, capacity=np.array([100.0]), delta=0.2)
    assert out.tolist() == [[False]]


def test_ramp_event_detects_downward_swing():
    series = np.array([[[90.0, 60.0, 55.0]]])
    anchor = np.array([[90.0]])
    out = ramp_events(series, anchor, capacity=np.array([100.0]), delta=0.2)
    assert out.tolist() == [[True]]


def test_congestion_event_fires_below_speed_fraction():
    # free_flow 60, theta 0.6 -> threshold 36
    series = np.array([[[55.0, 40.0, 30.0]]])
    out = congestion_events(series, free_flow=np.array([60.0]), theta=0.6)
    assert out.tolist() == [[True]]


def test_congestion_event_silent_above_threshold():
    series = np.array([[[55.0, 50.0, 45.0]]])
    out = congestion_events(series, free_flow=np.array([60.0]), theta=0.6)
    assert out.tolist() == [[False]]


def test_events_ignore_nan_horizon_steps():
    series = np.array([[[np.nan, np.nan, np.nan]]])
    anchor = np.array([[10.0]])
    out = ramp_events(series, anchor, capacity=np.array([100.0]), delta=0.2)
    assert out.tolist() == [[False]]


def test_ramp_events_rejects_wrongly_shaped_anchor():
    import pytest
    series = np.zeros((2, 3, 4))
    anchor = np.zeros((2, 3, 1))          # [W, N, 1] instead of [W, N]
    with pytest.raises(ValueError, match="anchor"):
        ramp_events(series, anchor, capacity=np.ones(3), delta=0.2)


def test_congestion_events_ignore_nan_horizon_steps():
    series = np.array([[[np.nan, np.nan, np.nan]]])
    out = congestion_events(series, free_flow=np.array([60.0]), theta=0.6)
    assert out.tolist() == [[False]]


def test_onset_population_excludes_already_congested_links():
    anchor = np.array([[30.0, 50.0]])
    free_flow = np.array([60.0, 60.0])
    # threshold 0.6 * 60 = 36: link 0 is already congested, link 1 is not
    assert onset_population(anchor, free_flow, 0.6).tolist() == [[False, True]]
