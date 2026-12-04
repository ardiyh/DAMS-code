import numpy as np
from src.staleness import staleness_steps, effective_horizon


def test_no_staleness_when_latency_fits_the_cycle():
    assert staleness_steps(latency_ms=50.0, cycle_s=300.0) == 0


def test_staleness_grows_once_latency_exceeds_the_cycle():
    assert staleness_steps(latency_ms=450_000.0, cycle_s=300.0) == 1
    assert staleness_steps(latency_ms=700_000.0, cycle_s=300.0) == 2


def test_effective_horizon_adds_the_delay():
    assert effective_horizon(horizon=12, delay_steps=0) == 12
    assert effective_horizon(horizon=12, delay_steps=2) == 14
