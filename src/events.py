"""Control-relevant event indicators.

Ramp definition follows the magnitude-over-window convention used by the wind ramp
detection literature (swinging-door / segmentation family): an event occurs when the
power deviates from its anchor value by more than a fraction of installed capacity at
any point inside the forecast window.

Capacity and free-flow speed are per-node proxies estimated from the TRAIN split only
(see estimate_capacity / estimate_free_flow) because turbine nameplate ratings and
posted free-flow speeds are not distributed with these datasets.
"""
import numpy as np


def ramp_events(series, anchor, capacity, delta):
    """series: [W, N, H] forecast/actual horizon values.
    anchor: [W, N] value at decision time t.
    capacity: [N] per-node capacity proxy. delta: fraction of capacity.
    Returns [W, N] boolean.
    """
    series = np.asarray(series)
    anchor = np.asarray(anchor)
    if anchor.shape != series.shape[:2]:
        raise ValueError(
            f"anchor must be [W, N] matching series[:2]; got {anchor.shape} vs {series.shape}"
        )
    thr = (np.asarray(capacity) * float(delta))[None, :]
    swing = np.abs(series - anchor[:, :, None])
    with np.errstate(invalid="ignore"):
        hit = np.nan_to_num(swing, nan=-np.inf) > thr[:, :, None]
    return hit.any(axis=2)


def congestion_events(series, free_flow, theta):
    """Congestion onset: speed drops below theta * free-flow anywhere in the window."""
    thr = (np.asarray(free_flow) * float(theta))[None, :]
    with np.errstate(invalid="ignore"):
        hit = np.nan_to_num(series, nan=np.inf) < thr[:, :, None]
    return hit.any(axis=2)


def estimate_capacity(train_series, quantile=0.99):
    """train_series: [T, N] -> [N] capacity proxy."""
    return np.nanquantile(train_series, quantile, axis=0)


def estimate_free_flow(train_series, quantile=0.95):
    """train_series: [T, N] -> [N] free-flow speed proxy."""
    return np.nanquantile(train_series, quantile, axis=0)


def onset_population(anchor, free_flow, theta):
    """[W, N] True where the link is NOT congested at decision time, so an onset is still possible.

    congestion_events() marks a window as an event if speed is below theta * free-flow
    anywhere in the horizon, which includes links that are already congested at decision
    time. Restricting the decision population to this mask turns it into a congestion ONSET.
    """
    return np.asarray(anchor) >= (np.asarray(free_flow) * float(theta))[None, :]
