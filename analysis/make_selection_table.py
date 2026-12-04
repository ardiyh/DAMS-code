"""Table rows for the per-benchmark selection comparison (supplementary Table S1).

Reads results/revision_b/dataset_summary.csv and writes
outputs/tables/tab_selection_revision.tex. Regret is averaged over the 25 ratios
within a dataset; the summary rows weight the datasets equally. Gains are MAE-selection
regret minus cost-selection regret (positive favors cost selection), with the one-day
block-bootstrap 95% interval.

Usage (repo root): python -B -m analysis.make_selection_table
"""
import csv
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
SUMMARY = CODE / "results" / "revision_b" / "dataset_summary.csv"
OUT = CODE / "outputs" / "tables" / "tab_selection_revision.tex"
NAMES = {"sdwpf": "SDWPF", "metr-la": "METR-LA", "pems-bay": "PEMS-BAY"}


def num(x):
    return f"{x:.5f}"


def signed(x):
    return f"${x:+.5f}$".replace("+", "{+}")


def interval(lo, hi):
    return f"$[{lo:.5f}, {hi:.5f}]$"


def main():
    rows = {r["dataset"]: r for r in csv.DictReader(SUMMARY.open()) if r["scope"] == "primary"}
    if set(rows) != set(NAMES):
        raise ValueError(f"unexpected primary datasets {sorted(rows)}")
    lines = []
    for ds, name in NAMES.items():
        r = {k: float(v) for k, v in rows[ds].items() if k not in ("dataset", "scope")}
        np.testing.assert_allclose(r["mean_cost_gain"],
                                   r["mae_mean_regret_cost"] - r["value_mean_regret_cost"], atol=1e-12)
        lines.append(" & ".join((
            name,
            f'{num(r["mae_mean_regret_cost"])} & {num(r["value_mean_regret_cost"])}',
            f'{signed(r["mean_cost_gain"])} {interval(r["cost_1d_lo"], r["cost_1d_hi"])}',
            f'{num(r["mae_mean_regret_frozen"])} & {num(r["value_mean_regret_frozen"])}',
            f'{signed(r["mean_value_gain"])} {interval(r["value_1d_lo"], r["value_1d_hi"])}',
        )) + r" \\")
    for label, keep in (("Mean", list(NAMES)), ("Mean without METR-LA", ["sdwpf", "pems-bay"])):
        mean = lambda key: float(np.mean([float(rows[d][key]) for d in keep]))
        a, b = mean("mae_mean_regret_cost"), mean("value_mean_regret_cost")
        c, e = mean("mae_mean_regret_frozen"), mean("value_mean_regret_frozen")
        lines.append(f"{label} & {num(a)} & {num(b)} & {signed(a - b)} & {num(c)} & {num(e)} & "
                     f"{signed(c - e)}" + r" \\")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
