"""Latency-induced forecast staleness.

If inference takes longer than one control cycle, the controller acts on a forecast
issued d cycles ago, so the forecast it needs is effectively h + d steps ahead.

At SCADA cycles of minutes and latency of tens of milliseconds, d = 0 and this has no
effect. It matters only with very many nodes or sites per cycle.
"""
import math


def staleness_steps(latency_ms: float, cycle_s: float) -> int:
    """Number of whole control cycles of delay introduced by inference latency."""
    cycles = latency_ms / 1000.0 / cycle_s
    return max(0, math.ceil(cycles) - 1)


def effective_horizon(horizon: int, delay_steps: int) -> int:
    return horizon + delay_steps
