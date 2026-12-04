"""Calendar-climatology reference strategy.

Relative economic value (Richardson 2000; Buizza 2001) scores a forecast against the cheaper
of always- and never-alarm, i.e. against an unconditional climatology. When the event
frequency varies with the clock (solar night, traffic rush hour), that reference is too weak:
a forecast that only knows the time of day earns value it did not forecast (Hamill and Juras,
QJRMS 2006). This reference alarms from the training-split event frequency of
(time-of-day [x weekday], node) alone, i.e. a calendar-only rule that uses no forecast and no
current measurement.
"""
import numpy as np
import pandas as pd


def calendar_slots(timestamps, step_s, weekly):
    """[W] slot id: time-of-day bin, optionally crossed with weekday (Monday = 0)."""
    ts = pd.DatetimeIndex(timestamps)
    tod = (ts.hour * 3600 + ts.minute * 60 + ts.second) // int(step_s)
    slot = np.asarray(tod, dtype=np.int64)
    if weekly:
        slot = slot + (86400 // int(step_s)) * np.asarray(ts.dayofweek, dtype=np.int64)
    return slot


def n_slots(step_s, weekly):
    """Number of calendar slots: time-of-day bins, times 7 if weekly."""
    return (86400 // int(step_s)) * (7 if weekly else 1)


def fit_climatology(e_true, population, slots, n_slot):
    """[n_slot, N] P(event | slot, node) over the decision population, shrunk toward the node's
    overall training rate with a pseudo-count of 2 (empirical-Bayes prior).

    A flat Laplace prior, (k+1)/(n+2), pulls sparse cells toward 0.5. With weekly traffic slots
    (median 11-18 decisions per cell, 72-85% of cells event-free) that made the reference alarm
    on every decision for rho >~ 15. Shrinking toward the node base rate keeps a sparse cell at
    the node's own climatology.
    """
    pop = np.asarray(population, dtype=bool)
    ev = (np.asarray(e_true, dtype=bool) & pop).astype(np.float64)
    events = np.zeros((n_slot, pop.shape[1]))
    counts = np.zeros((n_slot, pop.shape[1]))
    np.add.at(events, slots, ev)
    np.add.at(counts, slots, pop.astype(np.float64))
    node = (events.sum(axis=0) + 1.0) / (counts.sum(axis=0) + 2.0)   # [N] node base rate
    return (events + 2.0 * node) / (counts + 2.0)


def reference_alarm(p_event, slots, rho):
    """[W, N] alarm where the expected miss cost exceeds the false-alarm cost: rho*p > 1-p."""
    return np.asarray(p_event)[slots] > 1.0 / (1.0 + float(rho))
