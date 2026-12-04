"""Summarize the scoring runs as CSV tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis.run_operational import CFG, DATASETS, OP_GRID, RHO_HYBRID
from src.operational import block_bootstrap


def ratio(numerator, denominator):
    return np.divide(numerator, denominator,
                     out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def block_weights(windows, cycle_s, repeats, days, seed):
    draws = block_bootstrap(windows, days * 86400 // cycle_s, repeats, seed)
    return np.stack([np.bincount(row, minlength=windows) for row in draws]).astype(float)


def interval_fields(values, prefix, alpha):
    finite = values[np.isfinite(values)]
    lo, hi = (np.quantile(finite, [alpha / 2, 1 - alpha / 2])
              if finite.size else (np.nan, np.nan))
    return {f"{prefix}_lo": lo, f"{prefix}_hi": hi, f"{prefix}_defined_draws": finite.size}


def paired_contrasts(gap, n, reference, weights, alpha):
    """Positive gap means candidate improvement. Arrays are [contrast, cycle]."""
    total = gap.sum(axis=1)
    point_cost = ratio(total, n.sum())
    point_value = ratio(total, reference.sum(axis=1))
    rows = []
    for i, (cost, value) in enumerate(zip(point_cost, point_value)):
        rows.append({"cost_gain": cost, "value_gain": value})
    for days, draw_weights in weights.items():
        drawn_gap = draw_weights @ gap.T
        n_draw = (draw_weights @ n)[:, None]
        for label, denominator in (("cost", n_draw), ("value", draw_weights @ reference.T)):
            values = ratio(drawn_gap, denominator)
            for i, row in enumerate(rows):
                row.update(interval_fields(values[:, i], f"{label}_{days}d", alpha))
    return rows


def model_loss(counts, chosen, rhos):
    return np.stack([counts[f"fa__{m}"][i] + r * counts[f"miss__{m}"][i]
                     for i, (m, r) in enumerate(zip(chosen, rhos))])


def selection_rows(ds, data, counts, weights):
    meta, selection = data["meta"], data["selection"]
    rhos = np.array(meta["rhos"])
    n = counts["n"]
    reference = counts["frozen_fa"] + rhos[:, None] * counts["frozen_miss"]
    value = selection["value"]["chosen"]
    mae = selection["mae"]["chosen"]
    cost_gap = model_loss(counts, mae, rhos) - model_loss(counts, value, rhos)
    contrasts = paired_contrasts(cost_gap, n, reference, weights, 0.05)
    results = []
    for i, (rho, contrast) in enumerate(zip(rhos, contrasts)):
        row = {"dataset": ds, "rho": rho, "decisions": int(n.sum()),
               "reference": meta["reference_rule_frozen"][i],
               "oracle": selection["oracle"][i], **contrast}
        for rule in ("mae", "value", "largest", "persistence"):
            row[f"{rule}_model"] = selection[rule]["chosen"][i]
            for metric in ("regret_cost", "regret_frozen", "regret_cal"):
                row[f"{rule}_{metric}"] = selection[rule][metric][i]
        np.testing.assert_allclose(row["cost_gain"], row["mae_regret_cost"] - row["value_regret_cost"],
                                   atol=1e-12)
        np.testing.assert_allclose(row["value_gain"],
                                   row["mae_regret_frozen"] - row["value_regret_frozen"], atol=1e-12)
        results.append(row)
    return results, cost_gap, reference


def dataset_summary(ds, data, n, gap, reference, weights):
    meta, selection = data["meta"], data["selection"]
    supported = reference.sum(axis=1) > 0
    row = {"dataset": ds, "scope": "naive_diagnostic" if ds == "solar-al" else "primary",
           "rhos": len(gap), "normalized_rhos": int(supported.sum()),
           "train_event_rate": meta["base_rate_train"], "val_event_rate": meta["base_rate_val"],
           "test_event_rate": meta["base_rate_population"], "test_decisions": int(n.sum())}
    for rule in ("mae", "value", "largest", "persistence"):
        row[f"{rule}_mean_regret_cost"] = np.mean(selection[rule]["regret_cost"])
        row[f"{rule}_mean_regret_frozen"] = (np.mean(np.array(selection[rule]["regret_frozen"])[supported])
                                            if supported.any() else np.nan)
    row["mean_cost_gain"] = row["mae_mean_regret_cost"] - row["value_mean_regret_cost"]
    row["mean_value_gain"] = row["mae_mean_regret_frozen"] - row["value_mean_regret_frozen"]
    for days, draw_weights in weights.items():
        cost = ratio(draw_weights @ gap.mean(axis=0), draw_weights @ n)
        value = np.full(len(draw_weights), np.nan)
        if supported.any():
            selected_gap = draw_weights @ gap[supported].T
            selected_reference = draw_weights @ reference[supported].T
            value = ratio(selected_gap, selected_reference).mean(axis=1)
        row.update(interval_fields(cost, f"cost_{days}d", 0.05))
        row.update(interval_fields(value, f"value_{days}d", 0.05))
    return row


def hybrid_rows(ds, data, counts, weights):
    rhos = np.array(RHO_HYBRID)
    index = np.searchsorted(data["meta"]["rhos"], rhos)
    calendar = counts["calendar_fa"][index] + rhos[:, None] * counts["calendar_miss"][index]
    entries = []
    model_costs = {}
    for m in data["models"]:
        for form in ("or", "2t"):
            loss = counts[f"hybrid_fa__{m}__{form}"] + rhos[:, None] * counts[f"hybrid_miss__{m}__{form}"]
            model_costs[m, form] = loss
            # Two forms are the family within each dataset/model/rho/contrast.
            stats = paired_contrasts(calendar - loss, counts["n"], calendar, weights, 0.025)
            for rho, row in zip(rhos, stats):
                expected = data["models"][m][f"V_hybrid_{form}_vs_calendar"][str(rho)]
                np.testing.assert_allclose(row["value_gain"], expected, atol=1e-12)
                entries.append({"dataset": ds, "rho": rho, "model": m, "form": form,
                                "comparator": "calendar", "ci_level": 0.975, **row})
    if ds in ("metr-la", "pems-bay"):
        for form in ("or", "2t"):
            reference = model_costs["persistence", form]
            gap = reference - model_costs["dcrnn", form]
            stats = paired_contrasts(gap, counts["n"], calendar, weights, 0.025)
            entries.extend({"dataset": ds, "rho": rho, "model": "dcrnn", "form": form,
                            "comparator": "persistence_same_form", "ci_level": 0.975, **row}
                           for rho, row in zip(rhos, stats))
    return entries


def policy_rows(ds, data, counts, weights):
    index = data["meta"]["rhos"].index(10.0)
    hybrid_index = RHO_HYBRID.index(10.0)
    population = counts["n"].sum()
    events = counts["events"].sum()
    ref_loss = counts["frozen_fa"][index] + 10 * counts["frozen_miss"][index]
    entries = []
    policies = [(name, "reference", counts[f"{name}_fa"][index], counts[f"{name}_miss"][index])
                for name in ("calendar", "frozen")]
    for m in data["models"]:
        policies.append((m, "standalone", counts[f"fa__{m}"][index], counts[f"miss__{m}"][index]))
        for form in ("or", "2t"):
            policies.append((m, form, counts[f"hybrid_fa__{m}__{form}"][hybrid_index],
                             counts[f"hybrid_miss__{m}__{form}"][hybrid_index]))
    for name, form, fa, miss in policies:
        loss = fa + 10 * miss
        bounds = paired_contrasts((ref_loss - loss)[None, :], counts["n"], ref_loss[None, :],
                                  weights, 0.05)[0]
        entries.append({"dataset": ds, "rho": 10, "policy": name, "form": form,
                        "decisions": population, "events": events, "false_alarms": fa.sum(),
                        "misses": miss.sum(), "cost": ratio(loss.sum(), population).item(), **bounds})
    return entries


def chronological_rows(ds, data, counts, gap, reference):
    indices = np.array_split(np.arange(len(counts["n"])), 2)
    rhos = np.array(data["meta"]["rhos"])
    rows = []
    for period, index in zip(("early", "late"), indices):
        n = counts["n"][index].sum()
        events = counts["events"][index].sum()
        cost = ratio(gap[:, index].sum(axis=1), n)
        normalized = ratio(gap[:, index].sum(axis=1), reference[:, index].sum(axis=1))
        for i, rho in enumerate(rhos):
            rows.append({"dataset": ds, "period": period, "rho": rho,
                         "first_origin": str(np.datetime64(int(counts["time"][index[0]]), "ns")),
                         "last_origin": str(np.datetime64(int(counts["time"][index[-1]]), "ns")),
                         "decisions": n, "events": events, "event_rate": ratio(events, n).item(),
                         "cost_gain": cost[i], "value_gain": normalized[i]})
    return rows


def validation_refits(data, counts):
    """Validation-only sensitivity at rho=10, conditional on training and reusable checkpoints."""
    meta, candidates = data["meta"], data["meta"]["candidates"]
    n = counts["val_n"]
    index = meta["rhos"].index(10.0)
    grid = np.array(OP_GRID[meta["event"]])
    rows = []
    for days, seed in ((1, 0), (3, 1)):
        weights = block_weights(len(n), meta["cycle_s"], meta["bootstrap"]["n_boot"], days, seed)
        for identity, weight in ((True, np.ones((1, len(n)))), (False, weights)):
            keep = (weight @ n > 0) & (weight @ counts["val_mae_n"] > 0)
            weight = weight[keep]
            costs = np.stack([weight @ counts[f"val_alarm_loss__{m}"].T for m in candidates])
            errors = np.stack([weight @ counts[f"val_abs_error__{m}"] for m in candidates])
            best_threshold = np.argmin(costs, axis=2)
            best_cost_model = np.argmin(costs.min(axis=2), axis=0)
            best_mae_model = np.argmin(errors, axis=0)
            best_reference = np.argmin(weight @ counts["val_ref_loss"].T, axis=1)
            reference_ids = ("daily", "weekly", "never", "always")
            if identity:
                for k, choices in (("value", best_cost_model), ("mae", best_mae_model)):
                    assert candidates[choices[0]] == data["selection"][k]["chosen"][index]
                assert reference_ids[best_reference[0]] == meta["reference_rule_frozen"][index]
                for j, m in enumerate(candidates):
                    assert grid[best_threshold[j, 0]] == data["models"][m]["threshold"][index]
                continue
            for name, ids, choices in (
                ("value_model", candidates, best_cost_model),
                ("mae_model", candidates, best_mae_model),
                ("reference", reference_ids, best_reference),
                *((f"threshold:{m}", grid, best_threshold[j]) for j, m in enumerate(candidates)),
            ):
                for j in np.unique(choices):
                    rows.append({"dataset": "sdwpf", "rho": 10, "block_days": days,
                                 "quantity": name, "selected": ids[j],
                                 "draws": int((choices == j).sum()), "defined_draws": len(weight)})
    return rows


def sensitivity_rows(root, ds, main):
    meta = main["meta"]
    kind = "delta" if meta["event"] == "ramp" else "theta"
    for cutoff in CFG[ds][f"{kind}_sweep"]:
        data = main if cutoff == meta["event_threshold"] else json.loads(
            (root / "sensitivity" / f"{cutoff:.2f}" / f"{ds}.json").read_text()
        )
        assert data["meta"]["event_threshold"] == cutoff
        assert data["meta"]["candidates"] == meta["candidates"]
        rates = data["meta"]
        sel = data["selection"]
        for i, rho in enumerate(meta["rhos"]):
            yield {"dataset": ds, "cutoff": cutoff, "rho": rho,
                   "train_event_rate": rates["base_rate_train"], "val_event_rate": rates["base_rate_val"],
                   "test_event_rate": rates["base_rate_population"], "decisions": rates["n_decisions_test"],
                   "reference": rates["reference_rule_frozen"][i], "oracle": sel["oracle"][i],
                   "value_model": sel["value"]["chosen"][i], "mae_model": sel["mae"]["chosen"][i],
                   "value_regret_cost": sel["value"]["regret_cost"][i],
                   "mae_regret_cost": sel["mae"]["regret_cost"][i],
                   "value_regret_frozen": sel["value"]["regret_frozen"][i],
                   "mae_regret_frozen": sel["mae"]["regret_frozen"][i]}


def write_table(root, name, rows):
    with (root / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value if not isinstance(value, float) or np.isfinite(value) else ""
                             for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    selections, hybrids, chronology, sensitivity, refits, summaries, policies = (
        [], [], [], [], [], [], []
    )
    for ds in DATASETS:
        data = json.loads((root / f"{ds}.json").read_text())
        meta = data["meta"]
        with np.load(root / f"{ds}_counts.npz", allow_pickle=False) as archive:
            counts = dict(archive)
        weights = {days: block_weights(len(counts["n"]), meta["cycle_s"], meta["bootstrap"]["n_boot"],
                                      days, seed) for days, seed in ((1, 0), (3, 1))}
        rows, gap, reference = selection_rows(ds, data, counts, weights)
        selections.extend(rows)
        summaries.append(dataset_summary(ds, data, counts["n"], gap, reference, weights))
        hybrids.extend(hybrid_rows(ds, data, counts, weights))
        policies.extend(policy_rows(ds, data, counts, weights))
        chronology.extend(chronological_rows(ds, data, counts, gap, reference))
        sensitivity.extend(sensitivity_rows(root, ds, data))
        if ds == "sdwpf":
            refits.extend(validation_refits(data, counts))
        del weights, counts
    for name, rows in (("selection", selections), ("hybrids", hybrids), ("chronology", chronology),
                       ("sensitivity", sensitivity), ("validation_refits", refits),
                       ("dataset_summary", summaries), ("policies_rho10", policies)):
        write_table(root, name, rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
