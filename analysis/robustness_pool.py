"""Repeat the validation selection with some candidates removed from the pool.

Used to check whether the main selection result depends on the attention students,
whose historical training code let the first 11 test rows enter checkpoint selection
(validation-loss targets) and the first 11 validation rows enter training targets.

The selectors and the oracle are recomputed on the reduced pool from the stored
validation costs, validation MAE and test costs in `<dataset>.json`; tie-breaking follows
run_operational (pool ordered by parameter count, then name). The paired intervals reuse
revision_evidence with the same block bootstrap. A full-pool recomputation must reproduce
the stored selection exactly before the reduced pool is scored.

Usage (repo root):
  python -B -m analysis.robustness_pool results/revision_b
"""
import argparse
import csv
import copy
import json
from pathlib import Path

import numpy as np

from analysis.revision_evidence import block_weights, dataset_summary, selection_rows
from analysis.run_operational import PARAMS

PRIMARY = ["sdwpf", "metr-la", "pems-bay"]
ATTENTION = ("student_attn_baseline", "student_attn_kd_at", "student_attn_int8")


def select(data, pool):
    """Selection dict in the run_operational format, restricted to `pool`."""
    meta, models = data["meta"], data["models"]
    cands = sorted(pool, key=lambda m: (PARAMS[m], m))
    R = range(len(meta["rhos"]))
    rules = {
        "value": [min(cands, key=lambda m: models[m]["val_cost"][i]) for i in R],
        "mae": [min(cands, key=lambda m: models[m]["mae_val_masked"])] * len(R),
        "largest": [max(cands, key=PARAMS.get)] * len(R),
        "persistence": ["persistence"] * len(R),
    }
    oracle = [min(cands, key=lambda m: models[m]["test_cost"][i]) for i in R]
    selection = {"oracle": oracle}
    for name, chosen in rules.items():
        regret = np.array([models[c]["test_cost"][i] - models[o]["test_cost"][i]
                           for i, (c, o) in enumerate(zip(chosen, oracle))])
        selection[name] = {
            "chosen": chosen,
            "regret_cost": regret.tolist(),
            "regret_cal": [np.nan if r <= 0 else g / r
                           for g, r in zip(regret, meta["reference_cost"])],
            "regret_frozen": [np.nan if r <= 0 else g / r
                              for g, r in zip(regret, meta["reference_cost_frozen"])],
        }
    return selection


def check_full_pool(ds, data):
    stored, redone = data["selection"], select(data, data["meta"]["candidates"])
    if redone["oracle"] != stored["oracle"]:
        raise AssertionError(f"{ds}: oracle differs from the stored selection")
    for rule in ("value", "mae", "largest", "persistence"):
        if redone[rule]["chosen"] != stored[rule]["chosen"]:
            raise AssertionError(f"{ds}: {rule} choices differ from the stored selection")
        for metric in ("regret_cost", "regret_frozen"):
            np.testing.assert_allclose(redone[rule][metric], stored[rule][metric],
                                       atol=1e-12, equal_nan=True, err_msg=f"{ds} {rule} {metric}")


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--exclude", nargs="+", default=list(ATTENTION))
    parser.add_argument("--name", default="no_attention")
    args = parser.parse_args()
    out = args.results / f"robustness_{args.name}"
    out.mkdir(exist_ok=True)
    summaries, selections = [], []
    for ds in PRIMARY:
        data = json.loads((args.results / f"{ds}.json").read_text())
        check_full_pool(ds, data)
        pool = [m for m in data["meta"]["candidates"] if m not in args.exclude]
        reduced = copy.deepcopy(data)
        reduced["selection"] = select(data, pool)
        with np.load(args.results / f"{ds}_counts.npz", allow_pickle=False) as archive:
            counts = dict(archive)
        meta = data["meta"]
        weights = {days: block_weights(len(counts["n"]), meta["cycle_s"],
                                       meta["bootstrap"]["n_boot"], days, seed)
                   for days, seed in ((1, 0), (3, 1))}
        rows, gap, reference = selection_rows(ds, reduced, counts, weights)
        for row in rows:
            row["pool"] = " ".join(sorted(pool, key=lambda m: (PARAMS[m], m)))
        selections.extend(rows)
        summary = dataset_summary(ds, reduced, counts["n"], gap, reference, weights)
        summary["excluded"] = " ".join(args.exclude)
        summaries.append(summary)
        del counts, weights
    write(out / "dataset_summary.csv", summaries)
    write(out / "selection.csv", selections)
    for label, keep in (("three datasets", PRIMARY), ("without METR-LA", ["sdwpf", "pems-bay"])):
        rows = [s for s in summaries if s["dataset"] in keep]
        mean = lambda key: float(np.mean([s[key] for s in rows]))
        print(f"{label}: absolute {mean('mae_mean_regret_cost'):.5f} -> "
              f"{mean('value_mean_regret_cost'):.5f}; normalized "
              f"{mean('mae_mean_regret_frozen'):.5f} -> {mean('value_mean_regret_frozen'):.5f}")
    for s in summaries:
        print(f"{s['dataset']}: abs {s['mae_mean_regret_cost']:.5f} -> {s['value_mean_regret_cost']:.5f} "
              f"gain {s['mean_cost_gain']:+.5f} [{s['cost_1d_lo']:+.5f}, {s['cost_1d_hi']:+.5f}]; "
              f"norm {s['mae_mean_regret_frozen']:.5f} -> {s['value_mean_regret_frozen']:.5f} "
              f"gain {s['mean_value_gain']:+.5f} [{s['value_1d_lo']:+.5f}, {s['value_1d_hi']:+.5f}]")


if __name__ == "__main__":
    main()
