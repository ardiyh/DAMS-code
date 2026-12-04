import numpy as np
from src.selection import admissible, select, lodo_regret


def test_admissible_filters_by_latency_budget():
    lat = {"dcrnn": 50.0, "student": 1.2}
    assert admissible(lat, budget_ms=10.0) == ["student"]
    assert sorted(admissible(lat, budget_ms=100.0)) == ["dcrnn", "student"]


def test_select_picks_cheapest_admissible_model():
    lat = {"dcrnn": 50.0, "student": 1.2}
    cost = {"dcrnn": 0.10, "student": 0.20}
    assert select(cost, lat, budget_ms=100.0) == "dcrnn"
    assert select(cost, lat, budget_ms=10.0) == "student"


def test_select_returns_none_when_nothing_fits_the_budget():
    assert select({"dcrnn": 0.1}, {"dcrnn": 50.0}, budget_ms=1.0) is None


def test_lodo_regret_is_zero_when_rule_matches_oracle():
    per_ds = {
        "a": {"m1": 0.1, "m2": 0.5},
        "b": {"m1": 0.2, "m2": 0.6},
        "c": {"m1": 0.3, "m2": 0.7},
    }
    lat = {"m1": 1.0, "m2": 1.0}
    out = lodo_regret(per_ds, lat, budget_ms=10.0)
    assert all(np.isclose(v["regret"], 0.0) for v in out.values())


def test_lodo_regret_is_positive_when_held_out_prefers_another_model():
    per_ds = {
        "a": {"m1": 0.1, "m2": 0.5},
        "b": {"m1": 0.1, "m2": 0.5},
        "c": {"m1": 0.9, "m2": 0.2},   # held-out flips
    }
    lat = {"m1": 1.0, "m2": 1.0}
    out = lodo_regret(per_ds, lat, budget_ms=10.0)
    assert out["c"]["chosen"] == "m1"
    assert np.isclose(out["c"]["regret"], 0.7)


def test_lodo_regret_breaks_ties_deterministically():
    """A tie must resolve the same way regardless of set iteration order."""
    per_ds = {
        "a": {"m_alpha": 0.5, "m_beta": 0.5, "m_gamma": 0.5},
        "b": {"m_alpha": 0.5, "m_beta": 0.5, "m_gamma": 0.5},
    }
    lat = {"m_alpha": 1.0, "m_beta": 1.0, "m_gamma": 1.0}
    chosen = {lodo_regret(per_ds, lat, budget_ms=10.0)["a"]["chosen"] for _ in range(1)}
    # all costs tie, so the winner must be the first name in sorted order
    assert chosen == {"m_alpha"}
