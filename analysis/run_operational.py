"""Decision-value analysis using validation and test prediction dumps.

Outputs default to results/revision_b/. The earlier protocol-v2 outputs are in results/v2/.

Stepwise protocol analysis at rho = 10; each step adds one correction to the step before, and
every step uses the same dense alarm-threshold grid (OP_GRID):
  P0  conventional: in-sample threshold, all pairs, congestion state, trivial reference
  P1  + validity mask (missing / unknown / abnormal records, index gaps)
  P2  + congestion ONSET (traffic only; identical to P1 for ramps)
  P3  + calendar reference instead of always/never-alarm
  P4  + threshold calibrated on validation, frozen, scored on test   <- reported protocol
P0_reported keeps the conventional value as first computed (coarser grid,
results/decision_cost/<ds>.json) for traceability.

V_cal uses the retrospective minimum of calendar, always and never on test. V_frozen
scores the reference strategy selected by validation cost. OR and 2T are scored separately.

Usage (repo root):  python -m analysis.run_operational --dataset all
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import stc_bridge
from src.decision_cost import rho_grid
from src.events import (congestion_events, estimate_capacity, estimate_free_flow,
                        onset_population, ramp_events)
from src.naive import seasonal_naive_by_timestamp
from src.operational import (block_bootstrap, calibrate, per_window_counts, threshold_counts,
                             total_cost, value_vs_reference, value_vs_trivial)
from src.potential_value import alarm_mask
from src.reference import calendar_slots, fit_climatology, n_slots, reference_alarm
from src.validity import (contiguous_windows, index_seconds, sdwpf_point_valid,
                          traffic_point_valid, window_validity)

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "datasets.yaml").read_text())
DATASETS = ["sdwpf", "metr-la", "pems-bay", "solar-al"]
IN_LEN = HORIZON = 12
RHOS = rho_grid()
I10 = int(np.argmin(np.abs(RHOS - 10.0)))
RHO_HYBRID = (1.0, 10.0, 100.0)
N_BOOT = 1000
PARAMS = {"persistence": 0, "seasonal_naive": 0, "dcrnn": 371393,
          "student_mlp_baseline": 1868, "student_mlp_kd": 1868,
          "student_attn_baseline": 10412, "student_attn_kd_at": 10412,
          "student_attn_int8": 10412}
OUT = ROOT / "results" / "v2"
REVISED_OUT = ROOT / "results" / "revision_b"
# Solar-AL students used a graph derived from the full series. Reused learned checkpoints
# require verified lineage before entering the primary Solar-AL analysis.
SOLAR_ELIGIBLE = {"persistence", "seasonal_naive"}
# Dense operational alarm-threshold grids: a fraction of capacity for ramps, of free-flow speed
# for congestion. The coarse grids in src/potential_value.py quantised the optimum (the
# DCRNN optimum near 0.865 fell between 0.8 and 0.9 and flipped a pairwise ranking). Both
# grids keep the trivial limits: -1.0 (always alarm) for ramps; 0.0 (never) and 3.0 (always,
# for positive speeds) for congestion.
OP_GRID = {
    "ramp": [-1.0, 0.0, 0.0005, 0.001, 0.002] + [round(0.005 * k, 3) for k in range(1, 121)]
            + [0.7, 0.8, 1.0, 1.5, 2.0, 3.0],
    # -inf is the true never-alarm for congestion: some students forecast negative speeds,
    # so 0.0 can still alarm.
    "congestion": [-np.inf, 0.0] + [round(0.01 * k, 2) for k in range(40, 131)] + [1.5, 2.0, 3.0],
}


def raw_frame(ds):
    reg = stc_bridge.datasets_registry()[ds]
    return pd.read_hdf(stc_bridge.stc_root() / "data" / reg["data_subdir"] / reg["h5_file"])


def point_validity(ds, frame, series):
    if ds == "sdwpf":
        return sdwpf_point_valid(
            stc_bridge.stc_root() / "data" / "SDWPF" / "sdwpf_245days_v1.csv", frame)
    if CFG[ds]["event"] == "congestion":
        return traffic_point_valid(series)
    return np.ones_like(series, dtype=bool)


def split_ranges(T):
    """(start, n_windows) per split; windows lie entirely inside their split."""
    tr, va, win = int(T * 0.7), int(T * 0.8), IN_LEN + HORIZON - 1
    return {"train": (0, tr - win), "val": (tr, va - tr - win), "test": (va, T - va - win)}


def build_split(ds, frame, series, pv, basis, start, n, step_s, *, event_threshold=None):
    cfg = CFG[ds]
    s = start + np.arange(n)
    anchor = series[s + IN_LEN - 1]
    future = np.stack([series[s + IN_LEN + k] for k in range(HORIZON)], axis=2)
    tvalid = np.stack([pv[s + IN_LEN + k] for k in range(HORIZON)], axis=2)   # [W, N, H]
    contiguous = contiguous_windows(index_seconds(frame.index), start, n, IN_LEN, HORIZON, step_s)
    valid = window_validity(pv, start, n, IN_LEN, HORIZON) & contiguous[:, None]
    if cfg["event"] == "ramp":
        delta = cfg["delta"] if event_threshold is None else event_threshold
        e_state = ramp_events(future, anchor, basis, delta)
        pop = valid
    else:
        theta = cfg["theta"] if event_threshold is None else event_threshold
        e_state = congestion_events(future, basis, theta)
        pop = valid & onset_population(anchor, basis, theta)
    t_dec = frame.index[s + IN_LEN - 1]
    slots = {w: calendar_slots(t_dec, step_s, weekly=w) for w in (False, True)}
    return {"anchor": anchor, "future": future, "tvalid": tvalid, "valid": valid, "pop": pop,
            "e": e_state, "slots": slots, "t_dec": t_dec}


def load_pred(ds, model, split, sp, scale):
    """Dumped forecast for one split. Persistence is rebuilt exactly from the raw anchor,
    because the dump went through a float32 scaler round-trip and a residual swing of
    ~1e-4 would let persistence alarm at the zero threshold."""
    sub = "preds" if split == "test" else "preds_val"
    d = np.load(ROOT / "results" / sub / f"{ds}__{model}.npz")
    pred, true = d["pred"].astype(np.float64), d["true"].astype(np.float64)
    tol = 1e-3 * scale + 1e-6
    if not np.isfinite(true).any() or np.nanmax(np.abs(true - sp["future"])) > tol:
        raise AssertionError(f"{ds}/{model}/{split}: dump is not aligned with the raw series")
    if model == "persistence":
        exact = np.repeat(sp["anchor"][:, :, None], HORIZON, axis=2)
        if np.nanmax(np.abs(pred - exact)) > tol:
            raise AssertionError(f"{ds}: persistence dump differs from the raw anchor")
        pred = exact
    return pred


def resampled_value(fa, miss, ref_fa, ref_miss, ev_w, n_w, rho, idx, *, retrospective=True):
    """Resample paired counts for either a fixed reference or the retrospective minimum."""
    cost = fa[idx].sum(axis=1) + rho * miss[idx].sum(axis=1)
    ref = ref_fa[idx].sum(axis=1) + rho * ref_miss[idx].sum(axis=1)
    if retrospective:
        n = n_w[idx].sum(axis=1)
        events = ev_w[idx].sum(axis=1)
        ref = np.minimum(ref, np.minimum(n - events, rho * events))
    return 1.0 - np.divide(cost, ref, out=np.full(cost.shape, np.nan), where=ref > 0)


def analyse(ds, *, output_dir=REVISED_OUT, event_threshold=None):
    output_dir = Path(output_dir)
    if output_dir.resolve() == OUT.resolve():
        raise ValueError("use a separate output directory for the revised analysis")
    cfg, kind = CFG[ds], CFG[ds]["event"]
    grid = OP_GRID[kind]
    main_protocol = event_threshold is None
    threshold_name = "delta" if kind == "ramp" else "theta"
    if not main_protocol and event_threshold not in cfg[f"{threshold_name}_sweep"]:
        raise ValueError(f"{ds}: event threshold must be on the prespecified grid")
    hybrid_rhos = RHO_HYBRID if main_protocol else ()
    frame = raw_frame(ds)
    series = frame.to_numpy(dtype=np.float64)
    T, N = series.shape
    n_tr = int(T * 0.7)
    step_s = int(np.median(np.diff(index_seconds(frame.index[:n_tr]))))
    scale = float(np.nanstd(series[:n_tr]))
    basis = (estimate_capacity(series[:n_tr], cfg["capacity_quantile"]) if kind == "ramp"
             else estimate_free_flow(series[:n_tr], cfg["free_flow_quantile"]))
    pv = point_validity(ds, frame, series)
    splits = split_ranges(T)
    tr = build_split(ds, frame, series, pv, basis, *splits["train"], step_s,
                     event_threshold=event_threshold)
    clim = {w: fit_climatology(tr["e"], tr["pop"], tr["slots"][w], n_slots(step_s, w))
            for w in (False, True)}
    s_train = float((tr["e"] & tr["pop"]).sum() / tr["pop"].sum())
    del tr
    va = build_split(ds, frame, series, pv, basis, *splits["val"], step_s,
                     event_threshold=event_threshold)
    n_va = int(va["pop"].sum())
    if not n_va:
        raise ValueError(f"{ds}: empty validation decision population")

    def calendar(sp, weekly, rho):
        return reference_alarm(clim[weekly], sp["slots"][weekly], rho)

    def seasonal_prediction(split, sp):
        start, n = splits[split]
        pred, fallback = seasonal_naive_by_timestamp(
            series, index_seconds(frame.index), pv, start + np.arange(n), IN_LEN, HORIZON
        )
        return pred, int((fallback & sp["pop"]).sum())

    # Resolve the candidate pool without inspecting test artifacts.
    models = sorted(p.stem.split("__", 1)[1]
                    for p in (ROOT / "results" / "preds_val").glob(f"{ds}__*.npz"))
    excluded = [m for m in models if ds == "solar-al" and m not in SOLAR_ELIGIBLE]
    models = [m for m in models if m not in excluded]
    lat = json.loads((ROOT / "results" / "quant" / "latency_b1_m2.json").read_text())
    cands = sorted((m for m in models if lat[m] <= step_s * 1000.0),
                   key=lambda m: (PARAMS[m], m))
    if not {"persistence", "seasonal_naive"} <= set(cands):
        raise ValueError(f"{ds}: both naïve baselines are required in validation")
    R = range(len(RHOS))

    # Resolve ties in the listed order. Hybrids use the best validation calendar
    # even when the validation-selected reference is a constant strategy.
    val_events = int((va["e"] & va["pop"]).sum())
    weekly_choice, frozen_rule = [], []
    for r in RHOS:
        val_costs = {
            name: total_cost(*per_window_counts(calendar(va, w, r), va["e"], va["pop"]), n_va, r)
            for name, w in (("daily", False), ("weekly", True))
        }
        weekly_choice.append(min(val_costs, key=val_costs.get) == "weekly")
        val_costs.update(never=r * val_events / n_va, always=(n_va - val_events) / n_va)
        frozen_rule.append(min(val_costs, key=val_costs.get))

    out, standalone_indices, seasonal_fallback, val_recalibration = {}, {}, {}, {}
    for m in models:
        if ds == "sdwpf" and m == "seasonal_naive":
            p_va, seasonal_fallback["val"] = seasonal_prediction("val", va)
        else:
            p_va = load_pred(ds, m, "val", va, scale)
        fa, miss = threshold_counts(p_va, va["anchor"], kind, basis, va["e"], va["pop"], grid)
        g = calibrate(fa, miss, n_va, RHOS)
        standalone_indices[m] = g
        if main_protocol and ds == "sdwpf":
            val_abs_error = np.where(va["tvalid"], np.abs(p_va - va["future"]), 0.0).sum(axis=(1, 2))
            val_recalibration[f"val_alarm_loss__{m}"] = fa + 10 * miss
            val_recalibration[f"val_abs_error__{m}"] = val_abs_error
        thresholds, chosen, hybrid_costs = {}, {}, {}
        for r in hybrid_rhos:
            ir = int(np.argmin(np.abs(RHOS - r)))
            alarm = calendar(va, weekly_choice[ir], r)
            quiet, active = va["pop"] & ~alarm, va["pop"] & alarm
            fitted = {}
            for name, population in (("quiet", quiet), ("veto", active)):
                if population.any():
                    f, miss_ = threshold_counts(
                        p_va, va["anchor"], kind, basis, va["e"], population, grid
                    )
                    gi = calibrate(f, miss_, n_va, [r])[0]
                    fitted[name] = (float(grid[gi]), total_cost(f[gi], miss_[gi], n_va, r))
                else:
                    # With no validation support, keep the calendar action in that partition.
                    fitted[name] = (None, 0.0)
            threshold_q, cost_q = fitted["quiet"]
            threshold_a, cost_a = fitted["veto"]
            keep_fa, _ = per_window_counts(alarm, va["e"], va["pop"])
            costs = {"or": cost_q + keep_fa.sum() / n_va, "2t": cost_q + cost_a}
            thresholds[str(r)] = {"quiet": threshold_q, "veto": threshold_a}
            chosen[str(r)] = min(costs, key=costs.get)
            hybrid_costs[str(r)] = costs
        out[m] = {
            "params": PARAMS[m],
            "mae_val_masked": float(np.nanmean(np.abs(p_va - va["future"])[va["tvalid"]])),
            "threshold": [float(grid[i]) for i in g],
            "val_cost": [total_cost(fa[gi], miss[gi], n_va, r) for gi, r in zip(g, RHOS)],
            "hybrid_thresholds": thresholds,
            "hybrid_chosen": chosen,
            "hybrid_val_cost": hybrid_costs,
        }
    rules = {
        "value": [min(cands, key=lambda m: out[m]["val_cost"][i]) for i in R],
        "mae": [min(cands, key=lambda m: out[m]["mae_val_masked"])] * len(RHOS),
        "largest": [max(cands, key=PARAMS.get)] * len(RHOS),
        "persistence": ["persistence"] * len(RHOS),
    }
    if val_recalibration:
        val_n = va["pop"].sum(axis=1)
        val_e = (va["pop"] & va["e"]).sum(axis=1)
        ref_losses = []
        for weekly in (False, True):
            fa, miss = per_window_counts(calendar(va, weekly, 10.0), va["e"], va["pop"])
            ref_losses.append(fa + 10 * miss)
        val_recalibration.update(
            val_ref_loss=np.stack([*ref_losses, 10 * val_e, val_n - val_e]),
            val_n=val_n,
            val_mae_n=va["tvalid"].sum(axis=(1, 2)),
        )
    del va, p_va

    # All thresholds and policy IDs are fixed before the test split is constructed.
    te = build_split(ds, frame, series, pv, basis, *splits["test"], step_s,
                     event_threshold=event_threshold)
    n_w = te["pop"].sum(axis=1)
    ev_w = (te["e"] & te["pop"]).sum(axis=1)
    n_te = int(n_w.sum())
    if not n_te:
        raise ValueError(f"{ds}: empty test decision population")
    s_te = float(ev_w.sum() / n_te)
    ref_fa, ref_miss, frozen_fa, frozen_miss = [], [], [], []
    no_counts = np.zeros_like(n_w)
    for r, w, rule in zip(RHOS, weekly_choice, frozen_rule):
        f, miss = per_window_counts(calendar(te, w, r), te["e"], te["pop"])
        ref_fa.append(f)
        ref_miss.append(miss)
        counts = {"never": (no_counts, ev_w), "always": (n_w - ev_w, no_counts)}
        f_frozen, miss_frozen = counts.get(rule, (f, miss))
        frozen_fa.append(f_frozen)
        frozen_miss.append(miss_frozen)
    ref_fa, ref_miss = np.stack(ref_fa), np.stack(ref_miss)
    frozen_fa, frozen_miss = np.stack(frozen_fa), np.stack(frozen_miss)
    cal_cost = np.array([total_cost(ref_fa[i], ref_miss[i], n_te, r) for i, r in enumerate(RHOS)])
    test_events = int(ev_w.sum())
    triv_cost = np.minimum(n_te - test_events, RHOS * test_events) / n_te
    ref_cost = np.minimum(cal_cost, triv_cost)
    frozen_cost = np.array([total_cost(frozen_fa[i], frozen_miss[i], n_te, r)
                            for i, r in enumerate(RHOS)])

    all_pairs = np.ones_like(te["valid"])             # P0: every (window, node) pair
    s_all = float(te["e"].mean())
    pop_state = te["valid"]                           # P1: validity only, state events
    s_state = float((te["e"] & pop_state).sum() / pop_state.sum())

    if main_protocol:
        old = json.loads((ROOT / "results" / "decision_cost" / f"{ds}.json").read_text())
        boot = block_bootstrap(len(n_w), block=86400 // step_s, n_boot=N_BOOT, seed=0)
        boot3 = block_bootstrap(len(n_w), block=3 * 86400 // step_s, n_boot=N_BOOT, seed=1)
    ident = np.arange(len(n_w))[None, :]

    windows, alarms10, hyb_windows = {}, {}, {}
    for m in models:
        if ds == "sdwpf" and m == "seasonal_naive":
            p_te, seasonal_fallback["test"] = seasonal_prediction("test", te)
        else:
            p_te = load_pred(ds, m, "test", te, scale)
        fa_te, miss_te = threshold_counts(p_te, te["anchor"], kind, basis, te["e"], te["pop"], grid)
        g = standalone_indices[m]
        fa_w, miss_w = fa_te[g], miss_te[g]                          # [R, W]
        if fa_w.shape[-1] != len(n_w):
            raise AssertionError(f"{ds}/{m}: window count differs from the bootstrap index")
        test_cost = np.array([total_cost(fa_w[i], miss_w[i], n_te, r) for i, r in enumerate(RHOS)])
        if main_protocol:
            insample = total_cost(fa_te, miss_te, n_te, 10.0).min()
            fa0, miss0 = threshold_counts(p_te, te["anchor"], kind, basis, te["e"], all_pairs, grid)
            p0 = value_vs_trivial(total_cost(fa0, miss0, all_pairs.size, 10.0).min(), s_all, 10.0)
            if kind == "congestion":
                fa_s, miss_s = threshold_counts(p_te, te["anchor"], kind, basis, te["e"], pop_state, grid)
                state_cost = total_cost(fa_s, miss_s, int(pop_state.sum()), 10.0).min()
            else:
                state_cost = insample
            out[m]["ladder_rho10"] = {
                "P0": p0, "P1": value_vs_trivial(state_cost, s_state, 10.0),
                "P2": value_vs_trivial(insample, s_te, 10.0),
                "P3": value_vs_reference(insample, ref_cost[I10]),
                "P4": value_vs_reference(test_cost[I10], ref_cost[I10]),
                "P0_reported": old[m]["potential_at_rho"]["10.0"]["value"] if m in old else None,
            }

        # Score both forms with thresholds from validation.
        hybrid_costs, hyb_share = {"or": {}, "2t": {}}, {}
        hyb_windows[m] = {"or": [], "2t": []}
        for r in hybrid_rhos:
            ir = int(np.argmin(np.abs(RHOS - r)))
            ra = calendar(te, weekly_choice[ir], r)
            thresholds = out[m]["hybrid_thresholds"][str(r)]
            quiet = (False if thresholds["quiet"] is None else
                     alarm_mask(p_te, te["anchor"], kind, basis, thresholds["quiet"]))
            active = (True if thresholds["veto"] is None else
                      alarm_mask(p_te, te["anchor"], kind, basis, thresholds["veto"]))
            for form, alarm in (("or", ra | quiet), ("2t", np.where(ra, active, quiet))):
                counts = per_window_counts(alarm, te["e"], te["pop"])
                hybrid_costs[form][str(r)] = total_cost(*counts, n_te, r)
                hyb_windows[m][form].append(counts)
            hyb_share[str(r)] = float((te["pop"] & ~ra).sum() / n_te)

        out[m].update({
            "mae_masked": float(np.nanmean(np.abs(p_te - te["future"])[te["tvalid"]])),
            "mae_window_masked": float(np.nanmean(
                np.abs(p_te - te["future"])[np.broadcast_to(te["valid"][:, :, None], p_te.shape)])),
            "test_cost": test_cost.tolist(),
            "V_triv": [value_vs_trivial(c, s_te, r) for c, r in zip(test_cost, RHOS)],
            "V_cal": [value_vs_reference(c, rc) for c, rc in zip(test_cost, ref_cost)],
            "V_frozen": [value_vs_reference(c, rc) for c, rc in zip(test_cost, frozen_cost)],
            "hybrid_test_cost": hybrid_costs,
            "hybrid_open_share": hyb_share,
        })
        for form, costs in hybrid_costs.items():
            for suffix, refs in (("", ref_cost), ("_frozen", frozen_cost), ("_vs_calendar", cal_cost)):
                out[m][f"V_hybrid_{form}{suffix}"] = {
                    str(r): value_vs_reference(costs[str(r)], refs[np.argmin(np.abs(RHOS - r))])
                    for r in hybrid_rhos
                }
        windows[m] = (fa_w, miss_w)
        alarms10[m] = alarm_mask(p_te, te["anchor"], kind, basis, grid[g[I10]])

    # Identity self-check: the one bootstrap function must reproduce every point estimate.
    for m, (fa_w, miss_w) in windows.items():
        for key, fs, ms, retrospective in (
            ("V_cal", ref_fa, ref_miss, True), ("V_frozen", frozen_fa, frozen_miss, False)
        ):
            for i, r in enumerate(RHOS):
                v0 = resampled_value(fa_w[i], miss_w[i], fs[i], ms[i], ev_w, n_w, r, ident,
                                     retrospective=retrospective)[0]
                if not np.isclose(v0, out[m][key][i], equal_nan=True):
                    raise AssertionError(f"{ds}/{m}: {key} bootstrap != point estimate at rho={r}")
            suffix = "" if retrospective else "_frozen"
            for form in ("or", "2t") if main_protocol else ():
                fa_h, miss_h = hyb_windows[m][form][RHO_HYBRID.index(10.0)]
                v0 = resampled_value(fa_h, miss_h, fs[I10], ms[I10], ev_w, n_w, RHOS[I10], ident,
                                     retrospective=retrospective)[0]
                if not np.isclose(v0, out[m][f"V_hybrid_{form}{suffix}"]["10.0"], equal_nan=True):
                    raise AssertionError(f"{ds}/{m}: hybrid {form}{suffix} != point estimate")

    vb = {}
    for m, (fa_w, miss_w) in (windows.items() if main_protocol else ()):
        v = np.stack([resampled_value(fa_w[i], miss_w[i], ref_fa[i], ref_miss[i], ev_w, n_w, r, boot)
                      for i, r in enumerate(RHOS)], axis=1)          # [B, R]
        vb[m] = v
        out[m]["V_cal_ci95"] = np.nanpercentile(v, [2.5, 97.5], axis=0).T.tolist()
        v_frozen = np.stack([
            resampled_value(fa_w[i], miss_w[i], frozen_fa[i], frozen_miss[i], ev_w, n_w, r, boot,
                            retrospective=False)
            for i, r in enumerate(RHOS)
        ], axis=1)
        out[m]["V_frozen_ci95"] = np.nanpercentile(v_frozen, [2.5, 97.5], axis=0).T.tolist()
        v3 = resampled_value(fa_w[I10], miss_w[I10], ref_fa[I10], ref_miss[I10], ev_w, n_w,
                             RHOS[I10], boot3)
        out[m]["V_cal_rho10_ci95_block3d"] = np.nanpercentile(v3, [2.5, 97.5]).tolist()
        for form in ("or", "2t"):
            fa_h, miss_h = hyb_windows[m][form][RHO_HYBRID.index(10.0)]
            vh = resampled_value(fa_h, miss_h, ref_fa[I10], ref_miss[I10], ev_w, n_w,
                                 RHOS[I10], boot)
            # 95% interval, and the Bonferroni 97.5% interval for the two hybrid forms.
            out[m][f"V_hybrid_{form}_rho10_ci95"] = np.nanpercentile(vh, [2.5, 97.5]).tolist()
            out[m][f"V_hybrid_{form}_rho10_ci975"] = np.nanpercentile(vh, [1.25, 98.75]).tolist()
    if "dcrnn" in vb:
        for m in models:
            if m != "dcrnn":
                out[m]["dV_cal_vs_dcrnn_ci95"] = np.nanpercentile(
                    vb[m] - vb["dcrnn"], [2.5, 97.5], axis=0).T.tolist()
    pairs_rho10 = {f"{a}|{b}": np.nanpercentile(vb[a][:, I10] - vb[b][:, I10], [2.5, 97.5]).tolist()
                   for a in vb for b in vb if a < b}

    def node_cost(alarm):
        e, p = te["e"], te["pop"]
        n = p.sum(axis=0)
        c = ((alarm & ~e & p).sum(axis=0) + 10.0 * (~alarm & e & p).sum(axis=0)) / np.maximum(n, 1)
        return np.where(n > 0, c, np.nan)

    if "dcrnn" in alarms10:
        base = node_cost(alarms10["dcrnn"])
        for m in models:
            if m != "dcrnn":
                c = node_cost(alarms10[m])
                ok = ~np.isnan(c) & ~np.isnan(base)
                out[m]["node_win_rate_vs_dcrnn_rho10"] = float(np.mean(c[ok] < base[ok]))
                out[m]["node_tie_rate_vs_dcrnn_rho10"] = float(np.mean(c[ok] == base[ok]))

    oracle = [min(cands, key=lambda m: out[m]["test_cost"][i]) for i in R]
    selection = {"oracle": oracle}
    for name, chosen in rules.items():
        regret = np.array([out[c]["test_cost"][i] - out[o]["test_cost"][i]
                           for i, (c, o) in enumerate(zip(chosen, oracle))])
        selection[name] = {
            "chosen": chosen,
            "regret_cost": regret.tolist(),
            "regret_cal": [np.nan if ref <= 0 else gap / ref for gap, ref in zip(regret, ref_cost)],
            "regret_frozen": [np.nan if ref <= 0 else gap / ref for gap, ref in zip(regret, frozen_cost)],
        }

    node = int(np.argsort(basis)[N // 2])               # median-capacity node, fixed rule
    span = 2 * 86400 // step_s                          # two days of decisions
    k = int(np.argmax(np.convolve((te["e"] & te["pop"])[:, node].astype(int),
                                  np.ones(span, int), "valid")))
    sl = slice(k, k + span)
    if cal_cost[I10] <= triv_cost[I10]:                 # the reference actually in force at rho=10
        w10 = weekly_choice[I10]
        ref_sl = reference_alarm(clim[w10], te["slots"][w10][sl], 10.0)[:, node]
    else:
        ref_sl = np.full(span, (1.0 - s_te) < 10.0 * s_te)   # always-alarm iff it is the cheaper
    output_dir.mkdir(parents=True, exist_ok=True)
    if main_protocol:
        counts = {
            "n": n_w, "events": ev_w, "time": te["t_dec"].as_unit("ns").asi8,
            "calendar_fa": ref_fa, "calendar_miss": ref_miss,
            "frozen_fa": frozen_fa, "frozen_miss": frozen_miss,
            **val_recalibration,
        }
        for m, (fa, miss) in windows.items():
            counts[f"fa__{m}"], counts[f"miss__{m}"] = fa, miss
            for form, per_rho in hyb_windows[m].items():
                counts[f"hybrid_fa__{m}__{form}"], counts[f"hybrid_miss__{m}__{form}"] = (
                    np.stack(column) for column in zip(*per_rho)
                )
        np.savez_compressed(output_dir / f"{ds}_counts.npz", **counts)
    np.savez_compressed(
        output_dir / f"{ds}_anatomy.npz", node=node, t=te["t_dec"][sl].as_unit("ns").asi8,
        anchor=te["anchor"][sl, node],
        e=te["e"][sl, node], pop=te["pop"][sl, node], ref=ref_sl,
        **{f"alarm__{m}": alarms10[m][sl, node] for m in models})

    meta = {
        "event": kind, "nodes": N, "cycle_s": step_s, "test_windows": int(len(n_w)),
        "event_threshold": cfg[threshold_name] if main_protocol else event_threshold,
        "valid_fraction_test": float(te["valid"].mean()),
        "population_fraction_test": float(te["pop"].mean()),
        "base_rate_state_all": s_all,                   # P0 base rate: state event, all pairs
        "base_rate_population": s_te, "n_decisions_test": n_te,
        "base_rate_train": s_train,
        "base_rate_val": float(val_events / n_va),
        "n_decisions_val": n_va,
        "rhos": RHOS.tolist(),
        "reference_cost": ref_cost.tolist(),
        "reference_rule": ["calendar" if c <= t else "trivial" for c, t in zip(cal_cost, triv_cost)],
        "reference_cost_frozen": frozen_cost.tolist(),
        "reference_rule_frozen": frozen_rule,
        "calendar_cost": cal_cost.tolist(),
        "calendar_weekly": weekly_choice,
        "reference_V_triv": [value_vs_trivial(c, s_te, r) for c, r in zip(ref_cost, RHOS)],
        "op_grid_size": len(grid),
        "bootstrap": {"n_boot": N_BOOT, "block_windows": int(86400 // step_s), "seed": 0,
                      "block3d_windows": int(3 * 86400 // step_s), "seed3d": 1},
        "anatomy": {"node": node, "rule": "median-capacity node; 2-day span with most events"},
        "candidates": cands, "latency_source": "results/quant/latency_b1_m2.json",
        "excluded_candidates": excluded,
        "seasonal_persistence_fallback": seasonal_fallback,
        "dV_cal_rho10_ci95_pairs": pairs_rho10,    # key "a|b" (a < b alphabetically) = V_a - V_b
    }
    return {"meta": meta, "models": out, "selection": selection}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--output-dir", type=Path, default=REVISED_OUT)
    ap.add_argument("--event-threshold", type=float)
    args = ap.parse_args()
    if args.event_threshold is not None and (args.dataset == "all" or args.output_dir == REVISED_OUT):
        ap.error("--event-threshold requires one --dataset and a distinct --output-dir")
    for ds in (DATASETS if args.dataset == "all" else [args.dataset]):
        res = analyse(ds, output_dir=args.output_dir, event_threshold=args.event_threshold)
        (args.output_dir / f"{ds}.json").write_text(json.dumps(res, indent=2))
        v10 = {m: round(d["V_frozen"][I10], 4) for m, d in res["models"].items()}
        print(f"[{ds}] valid={res['meta']['valid_fraction_test']:.3f} "
              f"base={res['meta']['base_rate_population']:.4f} V_frozen@10={v10}")


if __name__ == "__main__":
    main()
