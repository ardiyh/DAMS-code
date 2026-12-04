"""Decision diagnostics at rho = 10 for the protocol-v2 run: why forecasters add no value.

results/v2/<ds>.json keeps each model's calibrated alarm threshold but not the per-decision
alarms. This script rebuilds the alarms on the test period from the stored thresholds (same
frame, basis, validity, splits and alarm function as analysis/run_operational.py), checks that
they reproduce the stored test cost at rho = 10, and summarises them over the decision
population: hit and false-alarm rates, the share of quiet decisions (no alarm) and what the
quiet decisions contain, and how the alarms behave where the anchor is exactly zero (night, for
solar and wind). The reference in force at rho = 10 (calendar or the better trivial rule) is
summarised the same way. Writes results/v2/diagnostics.json.

Usage (repo root):  python3 -m analysis.diagnostics_v2
"""
import json

import numpy as np

from analysis.run_operational import (CFG, DATASETS, I10, OUT, RHOS, ROOT, build_split,
                                      load_pred, point_validity, raw_frame, split_ranges)
from src.events import estimate_capacity, estimate_free_flow
from src.operational import per_window_counts, total_cost
from src.potential_value import alarm_mask
from src.reference import fit_climatology, n_slots, reference_alarm
from src.validity import index_seconds

RHO = 10.0
# Relative tolerance of the recomputed-vs-stored cost check (plus 1e-9 absolute). Observed max
# 3.6e-6 with test dumps from a second host, 0 with the dumps of the run itself.
COST_RTOL = 2e-5
if float(RHOS[I10]) != RHO:
    raise AssertionError(f"I10 must index rho = 10, got {RHOS[I10]}")


def _ratio(num, den):
    """num / den as a float, or None when the denominator is zero."""
    return None if den == 0 else float(num) / float(den)


def _masks(alarm, event, pop):
    """The three inputs as bool arrays; a shape mismatch would broadcast silently, so refuse."""
    a, e, p = (np.asarray(x, dtype=bool) for x in (alarm, event, pop))
    if not a.shape == e.shape == p.shape:
        raise ValueError(f"alarm, event and pop must share one shape, got "
                         f"{a.shape}, {e.shape}, {p.shape}")
    return a, e, p


def rates(alarm, event, pop):
    """Alarm statistics over the decision population (all inputs bool arrays of one shape).

    hit_rate P(alarm | event), false_alarm_rate P(alarm | no event), alarm_share P(alarm),
    quiet_share P(no alarm), p_event_given_quiet P(event | no alarm); every probability is
    conditional on pop and is None when its conditioning set is empty.
    """
    a, e, p = _masks(alarm, event, pop)
    n, n_ev = int(p.sum()), int((e & p).sum())
    n_alarm, n_quiet = int((a & p).sum()), int((~a & p).sum())
    return {"hit_rate": _ratio((a & e & p).sum(), n_ev),
            "false_alarm_rate": _ratio((a & ~e & p).sum(), n - n_ev),
            "alarm_share": _ratio(n_alarm, n),
            "quiet_share": _ratio(n_quiet, n),
            "p_event_given_quiet": _ratio((~a & e & p).sum(), n_quiet)}


def zero_anchor_stats(alarm, event, pop, anchor):
    """Statistics tied to decisions whose anchor is exactly zero (NaN anchors are not zero)."""
    a, e, p = _masks(alarm, event, pop)
    z = np.asarray(anchor) == 0
    if z.shape != p.shape:
        raise ValueError(f"anchor shape {z.shape} differs from the masks' shape {p.shape}")
    n_quiet = int((~a & p).sum())
    return {"zero_anchor_share": _ratio((z & p).sum(), p.sum()),
            "p_event_given_zero_anchor": _ratio((z & e & p).sum(), (z & p).sum()),
            "alarm_share_at_zero_anchor": _ratio((z & a & p).sum(), (z & p).sum()),
            "zero_anchor_share_of_quiet": _ratio((z & ~a & p).sum(), n_quiet)}


def reference_in_force(rule, weekly, clim, slots, event, base_rate, rho):
    """[W, N] alarm of the reference in force: calendar climatology or the better trivial rule.

    slots: {False: daily, True: weekly} slot ids, each [W]; clim: {weekly: [n_slot, N]};
    event: [W, N], which only sets the shape of the trivial rule's constant alarm.

    Mirrors the anatomy reference in analysis.run_operational.analyse(): the calendar rule with
    the chosen slot type when it is the reference, otherwise always-alarm iff (1 - s) < rho s.
    """
    if rule == "calendar":
        return reference_alarm(clim[weekly], slots[weekly], rho)
    return np.full(np.shape(event), (1.0 - base_rate) < rho * base_rate)


def prepare(ds):
    """Test split, train climatology and basis, rebuilt exactly as analyse() does."""
    cfg, kind = CFG[ds], CFG[ds]["event"]
    frame = raw_frame(ds)
    series = frame.to_numpy(dtype=np.float64)
    T = series.shape[0]
    step_s = int(np.median(np.diff(index_seconds(frame.index))))
    scale = float(np.nanstd(series))
    n_tr = int(T * 0.7)
    basis = (estimate_capacity(series[:n_tr], cfg["capacity_quantile"]) if kind == "ramp"
             else estimate_free_flow(series[:n_tr], cfg["free_flow_quantile"]))
    pv = point_validity(ds, frame, series)
    ranges = split_ranges(T)
    tr = build_split(ds, frame, series, pv, basis, *ranges["train"], step_s)
    te = build_split(ds, frame, series, pv, basis, *ranges["test"], step_s)
    clim = {w: fit_climatology(tr["e"], tr["pop"], tr["slots"][w], n_slots(step_s, w))
            for w in (False, True)}
    return {"basis": basis, "scale": scale, "te": te, "clim": clim}


def check_cost(label, recomputed, stored):
    """Relative deviation of a recomputed cost from the stored one; raises beyond tolerance."""
    dev = abs(recomputed - stored)
    rel = float(dev / max(abs(stored), 1e-12))
    if dev > 1e-9 + COST_RTOL * abs(stored):
        raise AssertionError(f"{label}: recomputed cost {recomputed!r} != stored {stored!r} "
                             f"(abs dev {dev:.3e}, rel {rel:.3e})")
    return rel


def diagnose(ds):
    """(diagnostics dict, max relative test-cost deviation) for one dataset."""
    stored = json.loads((OUT / f"{ds}.json").read_text())
    meta, kind = stored["meta"], CFG[ds]["event"]
    prep = prepare(ds)
    te, basis = prep["te"], prep["basis"]
    e, pop, anchor = te["e"], te["pop"], te["anchor"]
    n_te = int(pop.sum())
    s_te = float((e & pop).sum() / n_te)
    if n_te != meta["n_decisions_test"] or not np.isclose(s_te, meta["base_rate_population"],
                                                         rtol=0, atol=1e-12):
        raise AssertionError(f"{ds}: rebuilt test population ({n_te}, {s_te}) differs from the "
                             f"stored one ({meta['n_decisions_test']}, "
                             f"{meta['base_rate_population']})")

    rule, weekly = meta["reference_rule"][I10], meta["calendar_weekly"][I10]
    ref = reference_in_force(rule, weekly, prep["clim"], te["slots"], e, s_te, RHO)
    ref_cost = total_cost(*per_window_counts(ref, e, pop), n_te, RHO)
    check_cost(f"{ds}/reference", ref_cost, meta["reference_cost"][I10])

    models = sorted(p.stem.split("__", 1)[1]
                    for p in (ROOT / "results" / "preds").glob(f"{ds}__*.npz"))
    absent = [m for m in models if m not in stored["models"]]
    if absent:
        raise AssertionError(f"{ds}: test dumps without a stored result: {absent}")
    out_models, worst = {}, 0.0
    for m in models:
        thr = float(stored["models"][m]["threshold"][I10])
        alarm = alarm_mask(load_pred(ds, m, "test", te, prep["scale"]), anchor, kind, basis, thr)
        cost = total_cost(*per_window_counts(alarm, e, pop), n_te, RHO)
        dev = check_cost(f"{ds}/{m}", cost, stored["models"][m]["test_cost"][I10])
        worst = max(worst, dev)
        zs = zero_anchor_stats(alarm, e, pop, anchor)
        out_models[m] = {**rates(alarm, e, pop),
                         "n_quiet": int((~alarm & pop).sum()),
                         "zero_anchor_share_of_quiet": zs["zero_anchor_share_of_quiet"],
                         "alarm_share_at_zero_anchor": zs["alarm_share_at_zero_anchor"],
                         "test_cost_check_rel_dev": dev}
    z = zero_anchor_stats(ref, e, pop, anchor)    # the two dataset-level keys do not use the alarm
    ref_rates = rates(ref, e, pop)
    reference = {"rule": rule, **({"weekly": bool(weekly)} if rule == "calendar" else {}),
                 **{k: ref_rates[k] for k in ("hit_rate", "false_alarm_rate", "alarm_share")}}
    return {"n_decisions": n_te, "base_rate": s_te,
            "n_zero_anchor": int(((anchor == 0) & pop).sum()),
            "zero_anchor_share": z["zero_anchor_share"],
            "p_event_given_zero_anchor": z["p_event_given_zero_anchor"],
            "reference": reference, "models": out_models}, worst


def main():
    result = {}
    for ds in DATASETS:
        result[ds], worst = diagnose(ds)
        print(f"[{ds}] decisions={result[ds]['n_decisions']} models={len(result[ds]['models'])} "
              f"max relative cost deviation={worst:.3e}")
    (OUT / "diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
