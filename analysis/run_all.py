"""Compute every reported number from the dumped prediction arrays.

Reads results/preds/*.npz, writes results/decision_cost/*.json,
results/decision_cost/diagnostics.json and results/selection/lodo.json.
"""
import json
from pathlib import Path

import numpy as np
import yaml

from src import stc_bridge
from src.decision_cost import contingency, cost_curve, crossover_rho, rho_grid, value_curve
from src.events import (congestion_events, estimate_capacity, estimate_free_flow,
                        ramp_events)
from src.potential_value import alarm_mask, grid_for, potential_curve, sweep
from src.selection import lodo_regret
from src.stats import bootstrap_ci, paired_node_test

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "results" / "preds"
OUT = ROOT / "results" / "decision_cost"
CFG = yaml.safe_load((ROOT / "configs" / "datasets.yaml").read_text())
DATASETS = ["sdwpf", "metr-la", "pems-bay", "solar-al"]
RHO_REPORT = (1.0, 10.0, 100.0)


def train_series(dataset):
    load_traffic_data, _, _ = stc_bridge.data_api()
    data, _, _, _ = load_traffic_data(dataset)
    data = np.asarray(data)
    series = data.squeeze(-1) if data.ndim == 3 and data.shape[-1] == 1 else data
    return series[: int(len(series) * 0.7)]


def thresholds_for(dataset, ref):
    """Return (kind, per-node threshold basis) for this dataset."""
    cfg = CFG[dataset]
    if cfg["event"] == "ramp":
        return "ramp", estimate_capacity(ref, cfg["capacity_quantile"])
    return "congestion", estimate_free_flow(ref, cfg["free_flow_quantile"])


def events_for(dataset, values, anchor, kind, basis):
    cfg = CFG[dataset]
    if kind == "ramp":
        return ramp_events(values, anchor, basis, cfg["delta"])
    return congestion_events(values, basis, cfg["theta"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rhos = rho_grid()
    per_dataset, per_dataset_value, diagnostics = {}, {}, {}

    for ds in DATASETS:
        files = sorted(PREDS.glob(f"{ds}__*.npz"))
        if not files:
            print(f"SKIP {ds}: no dumps")
            continue

        anchor_path = PREDS / f"{ds}__persistence.npz"
        if not anchor_path.is_file():
            raise RuntimeError(
                f"{ds}: persistence dump missing; it supplies the decision-time anchor"
            )
        anchor = np.load(anchor_path)["pred"][:, :, 0]

        ref = train_series(ds)
        kind, basis = thresholds_for(ds, ref)

        # Diagnostic: nodes whose threshold basis has collapsed toward zero. On SDWPF these
        # are turbines offline for most of the train split; their ramp threshold is ~0 so
        # every window fires as an event.
        med = float(np.nanmedian(basis))
        degenerate = int(np.sum(np.asarray(basis) <= 0.01 * med))

        results, node_costs_fixed, node_costs_potential = {}, {}, {}
        base_rate = None
        for f in files:
            model = f.stem.split("__", 1)[1]
            d = np.load(f)
            pred, true = d["pred"], d["true"]
            e_true = events_for(ds, true, anchor, kind, basis)
            e_pred = events_for(ds, pred, anchor, kind, basis)
            base_rate = float(e_true.mean())
            c = contingency(e_pred, e_true)
            results[model] = {
                "contingency": c,
                "rhos": rhos.tolist(),
                "cost": cost_curve(c, rhos).tolist(),
                "value": value_curve(c, rhos).tolist(),
                "mae": float(np.nanmean(np.abs(pred - true))),
                "pred_event_rate": float(e_pred.mean()),
            }
            # per-node cost at rho=10 for the paired test, FIXED shared threshold (the
            # naive shared-threshold controller scenario -- kept for comparison).
            node_costs_fixed[model] = np.array([
                (np.sum(e_pred[:, n] & ~e_true[:, n])
                 + 10.0 * np.sum(~e_pred[:, n] & e_true[:, n])) / e_true.shape[0]
                for n in range(e_true.shape[1])
            ])
            for r in RHO_REPORT:
                results[model].setdefault("cost_at_rho", {})[str(r)] = float(
                    np.interp(r, rhos, results[model]["cost"])
                )
            # Bootstrap CI over test windows for the rho=10 decision cost.
            per_window = (
                np.sum(e_pred & ~e_true, axis=1) + 10.0 * np.sum(~e_pred & e_true, axis=1)
            ) / e_true.shape[1]
            lo, hi = bootstrap_ci(per_window, n_boot=2000, seed=0)
            results[model]["cost_rho10_window_ci95"] = [lo, hi]

            # POTENTIAL economic value (Buizza 2001, discrete events): sweep this model's own alarm
            # threshold and score it at the threshold that minimises cost at each rho. The
            # ground-truth event definition (e_true, the fixed operational delta/theta)
            # never moves -- only the model's alarm threshold does. This is an optimistic
            # envelope (threshold chosen on the same data it is scored on), not an
            # out-of-sample estimate -- see src/potential_value.py docstring.
            grid = grid_for(kind)
            swept = sweep(pred, anchor, kind, basis, e_true, grid)
            pcost, pparam, pvalue = potential_curve(swept, rhos)
            results[model]["potential_cost"] = pcost.tolist()
            results[model]["potential_threshold"] = pparam.tolist()
            results[model]["potential_value"] = pvalue.tolist()
            for r in RHO_REPORT:
                idx = int(np.argmin(np.abs(rhos - r)))  # categorical threshold: nearest, no interp
                results[model].setdefault("potential_at_rho", {})[str(r)] = {
                    "cost": float(pcost[idx]),
                    "threshold": float(pparam[idx]),
                    "value": float(pvalue[idx]),
                }

            # per-node cost at rho=10, evaluated at THIS model's own rho=10-optimal
            # threshold, for the potential-value paired test below.
            rho10_idx = int(np.argmin(np.abs(rhos - 10.0)))
            best_thr_rho10 = float(pparam[rho10_idx])
            e_pred_potential = alarm_mask(pred, anchor, kind, basis, best_thr_rho10)
            node_costs_potential[model] = np.array([
                (np.sum(e_pred_potential[:, n] & ~e_true[:, n])
                 + 10.0 * np.sum(~e_pred_potential[:, n] & e_true[:, n])) / e_true.shape[0]
                for n in range(e_true.shape[1])
            ])

        if "dcrnn" in results:
            base = np.array(results["dcrnn"]["cost"])
            for model in results:
                if model == "dcrnn":
                    continue
                results[model]["crossover_rho_vs_dcrnn"] = crossover_rho(
                    rhos, np.array(results[model]["cost"]), base
                )
                results[model]["paired_vs_dcrnn_rho10_fixed"] = paired_node_test(
                    node_costs_fixed[model], node_costs_fixed["dcrnn"]
                )
                results[model]["paired_vs_dcrnn_rho10_potential"] = paired_node_test(
                    node_costs_potential[model], node_costs_potential["dcrnn"]
                )

        diagnostics[ds] = {
            "event_kind": kind,
            "event_base_rate": base_rate,
            "n_nodes": int(np.asarray(basis).size),
            "threshold_basis_median": med,
            "degenerate_nodes": degenerate,
            "degenerate_fraction": degenerate / float(np.asarray(basis).size),
            "n_windows": int(anchor.shape[0]),
        }

        (OUT / f"{ds}.json").write_text(json.dumps(results, indent=2))
        per_dataset[ds] = {m: results[m]["cost_at_rho"]["10.0"] for m in results}
        # Selection ranks by potential relative value. select() and lodo_regret() minimise
        # their score, so they receive the negated value.
        per_dataset_value[ds] = {
            m: -results[m]["potential_at_rho"]["10.0"]["value"] for m in results
        }
        print(f"[{ds}] {len(results)} models | base_rate={base_rate:.4f} "
              f"| degenerate nodes={degenerate}/{diagnostics[ds]['n_nodes']}")

    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))

    latency = json.loads((ROOT / "results" / "quant" / "latency_table.json").read_text())
    # A model absent from the latency table would silently vanish from selection.
    missing = sorted({m for d in per_dataset.values() for m in d} - set(latency))
    if missing:
        print(f"  WARNING: no latency for {missing}; excluded from selection")
    sel = {
        str(b): lodo_regret(per_dataset, latency, budget_ms=b)
        for b in (1.0, 2.0, 10.0, 100.0)
    }
    (ROOT / "results" / "selection").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "selection" / "lodo.json").write_text(json.dumps(sel, indent=2))
    print("wrote selection/lodo.json")

    # Kept on record for comparison: the fixed-threshold, cost-ranked selection above is
    # degenerate (it can pick an almost-exact always-alarm strategy such as seasonal_naive
    # on SDWPF). The value-ranked LODO below is the primary selection.
    sel_value = {
        str(b): lodo_regret(per_dataset_value, latency, budget_ms=b)
        for b in (1.0, 2.0, 10.0, 100.0)
    }
    (ROOT / "results" / "selection" / "lodo_potential_value.json").write_text(
        json.dumps(sel_value, indent=2)
    )
    print("wrote selection/lodo_potential_value.json")


if __name__ == "__main__":
    main()
