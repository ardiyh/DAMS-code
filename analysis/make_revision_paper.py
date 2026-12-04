"""Write the article figures, table rows and supplement files from the stored results."""
import csv
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CODE = Path(__file__).resolve().parents[1]
PAPER = CODE / "outputs"
RUN = CODE / "results" / "revision_b"
SUP = PAPER / "supplement"
DATASETS = {"sdwpf": ("SDWPF", "kW"), "solar-al": ("Solar-AL", "MW"),
            "metr-la": ("METR-LA", "mph"), "pems-bay": ("PEMS-BAY", "mph")}
NAMES = {"persistence": "Persistence", "seasonal_naive": "Seasonal-naive",
         "dcrnn": "Recurrent", "student_attn_kd_at": "Distilled attention"}
MAIN_MODELS = {"sdwpf": ("persistence", "seasonal_naive", "dcrnn"),
               "solar-al": ("persistence", "seasonal_naive"),
               "metr-la": ("persistence", "dcrnn"), "pems-bay": ("persistence", "dcrnn")}
TRACE_STYLE = {"persistence": ("#434343", "s", "--"),
               "seasonal_naive": ("#117a65", "^", ":"),
               "dcrnn": ("#235f9c", "o", "-"),
               "student_attn_kd_at": ("#8c4d1d", "D", "-.")}


def write_rows(name, rows):
    (PAPER / "tables" / name).write_text(
        "\n".join(" & ".join(row) + r" \\" for row in rows) + "\n")


def write_csv(name, rows):
    with (SUP / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def value(x):
    if not np.isfinite(x):
        return "--"
    return "$" + format(x if abs(x) >= 0.0005 else 0, ".3f") + "$"


def tables(results):
    dataset_rows, main_rows, full_rows = [], [], []
    for ds, (name, unit) in DATASETS.items():
        d = results[ds]
        meta = d["meta"]
        i = meta["rhos"].index(10.0)
        dataset_rows.append((name, "Onset" if meta["event"] == "congestion" else "Ramp",
                             str(meta["cycle_s"] // 60), str(meta["nodes"]),
                             f'{meta["test_windows"]:,}', f'{meta["n_decisions_test"]:,}',
                             f'{100 * meta["population_fraction_test"]:.1f}',
                             f'{100 * meta["base_rate_population"]:.1f}'))
        for m in MAIN_MODELS[ds]:
            model = d["models"][m]
            main_rows.append((name, NAMES[m], f'{model["mae_masked"]:.2f} {unit}',
                              value(model["V_frozen"][i]),
                              value(model["V_hybrid_or_vs_calendar"]["10.0"]),
                              value(model["V_hybrid_2t_vs_calendar"]["10.0"])))
        for m, model in d["models"].items():
            full_rows.append({"dataset": ds, "model": m, "parameters": model["params"],
                              "mae": model["mae_masked"], "unit": unit,
                              "frozen_value": model["V_frozen"][i],
                              "retrospective_value": model["V_cal"][i],
                              "or_vs_calendar": model["V_hybrid_or_vs_calendar"]["10.0"],
                              "veto_vs_calendar": model["V_hybrid_2t_vs_calendar"]["10.0"]})
    write_rows("tab_datasets_revision.tex", dataset_rows)
    write_rows("tab_main_revision.tex", main_rows)
    write_csv("all_models_rho10.csv", full_rows)


def protocol_figure(results):
    steps = ("Unmasked", "Validity", "Onset", "Clock", "Calibrated")
    fig, axes = plt.subplots(2, 2, figsize=(6.1, 3.4), sharex=True, layout="constrained")
    rows = []
    for ax, (ds, (name, _)) in zip(axes.flat, DATASETS.items()):
        models = results[ds]["models"]
        featured = (("persistence", "seasonal_naive") if ds == "solar-al" else
                    ("student_attn_kd_at", "persistence") if ds == "sdwpf" else
                    ("dcrnn", "seasonal_naive"))
        for m, model in models.items():
            for i, step in enumerate(steps):
                rows.append({"dataset": ds, "model": m, "step": step,
                             "value": model["ladder_rho10"][f"P{i}"]})
        for j, m in enumerate(featured):
            color, marker, line = TRACE_STYLE[m]
            # Small horizontal offset keeps coinciding values of the two traces visible.
            ax.plot(np.arange(5) + (j - 0.5) * 0.12,
                    [models[m]["ladder_rho10"][f"P{i}"] for i in range(5)],
                    color=color, marker=marker, linestyle=line, label=NAMES[m])
        ax.axhline(0, color="#9a9a9a", lw=0.6, zorder=0)
        ax.set_title(name, loc="left", y=1.21, pad=2)
        ax.set_xticks(range(5), steps, rotation=20, ha="right", rotation_mode="anchor")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0,
                  frameon=False, ncol=2, handlelength=1.2, columnspacing=0.8)
        ax.margins(y=0.22)
    fig.supylabel("Decision value")
    fig.savefig(PAPER / "figures" / "fig_revision_protocol.pdf")
    plt.close(fig)
    write_csv("protocol_ladder.csv", rows)


def selection_figure():
    with (RUN / "selection.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(6.1, 2.25), layout="constrained")
    for ax, ds in zip(axes, ("sdwpf", "metr-la", "pems-bay")):
        data = [r for r in rows if r["dataset"] == ds]
        rhos, gain, lower, upper = [np.array([float(r[name]) if r[name] else np.nan for r in data])
                                   for name in ("rho", "value_gain", "value_1d_lo", "value_1d_hi")]
        ax.fill_between(rhos, lower, upper, color="#235f9c", alpha=0.3, lw=0)
        ax.plot(rhos, gain, color="#235f9c")
        ax.axhline(0, color="#606060", lw=0.6)
        ax.axvline(10, color="#404040", ls=":", lw=0.9)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100], [1, 10, 100])
        ax.set_title(DATASETS[ds][0], loc="left")
    fig.supxlabel(r"Miss-to-false-alarm cost ratio $\rho$")
    fig.supylabel("Normalized regret reduction")
    fig.savefig(PAPER / "figures" / "fig_revision_selection.pdf")
    plt.close(fig)


def sil_figure():
    """Median time per software-in-the-loop cycle by step, with the P99 cycle time."""
    summary = json.loads((CODE / "results" / "scada_sil" / "sdwpf_sil_summary.json").read_text())
    rows = [("Recurrent (MAE)", summary["policies"]["mae"]),
            ("Distilled attention (cost)", summary["policies"]["value"])]
    steps = (("Poll 134 turbines", ("poll",), "#c8c8c8"), ("Inference", ("inference",), "#4a4a4a"),
             ("Other steps", ("preprocess", "decision", "write"), "#8c8c8c"))
    fig, ax = plt.subplots(figsize=(3.05, 1.0), layout="constrained")
    for y, (_, policy) in enumerate(rows):
        left = 0.0
        for label, keys, color in steps:
            width = sum(policy["median_component_ms"][k] for k in keys)
            ax.barh(y, width, left=left, height=0.5, color=color, label=label if y == 0 else None)
            left += width
        p99 = policy["end_to_end_ms"]["p99"]
        ax.plot([p99, p99], [y - 0.32, y + 0.32], color="black", lw=1.0,
                label="P99" if y == 0 else None)
        ax.text(p99 + 3.0, y, f'{policy["end_to_end_ms"]["median"]:.1f} ms', va="center")
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_xlim(0, 82)
    ax.set_xlabel("Time per cycle (ms)")
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    order = [label for label, _, _ in steps] + ["P99"]
    ax.legend([handles[k] for k in order], order, loc="lower right", bbox_to_anchor=(1, 1),
              ncol=2, frameon=False, handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)
    fig.savefig(PAPER / "figures" / "fig_revision_sil.pdf")
    plt.close(fig)


def supplement(results):
    rows, timings = [], []
    for ds, data in results.items():
        meta = data["meta"]
        for m, model in data["models"].items():
            for i, rho in enumerate(meta["rhos"]):
                rows.append({"dataset": ds, "model": m, "rho": rho,
                             "threshold": model["threshold"][i], "test_cost": model["test_cost"][i],
                             "frozen_reference": meta["reference_rule_frozen"][i],
                             "frozen_reference_cost": meta["reference_cost_frozen"][i],
                             "retrospective_reference_cost": meta["reference_cost"][i],
                             "frozen_value": model["V_frozen"][i], "retrospective_value": model["V_cal"][i],
                             "frozen_ci_low": model["V_frozen_ci95"][i][0],
                             "frozen_ci_high": model["V_frozen_ci95"][i][1]})
    for path in sorted((CODE / "results" / "quant").glob("latency_b1_*_detail.json")):
        data = json.loads(path.read_text())
        for m, d in data.items():
            if m == "_host":
                continue
            timings.append({"platform": path.stem.removeprefix("latency_b1_").removesuffix("_detail"),
                            "model": m, "median_ms": d["median_ms"], "p90_ms": d["p90_ms"],
                            "bytes": d["bytes"], "threads": d["threads"], "repeats": d["repeats"],
                            "warmup": d["warmup"]})
    write_csv("decision_curves.csv", rows)
    write_csv("cpu_latency.csv", timings)
    historical = CODE / "results" / "v2"
    earlier = {ds: json.loads((historical / f"{ds}.json").read_text()) for ds in DATASETS}
    write_csv("historical_selection.csv", [
        {"dataset": ds, "rho": rho,
         "mae_regret": d["selection"]["mae"]["regret_cal"][i],
         "value_regret": d["selection"]["value"]["regret_cal"][i]}
        for ds, d in earlier.items() for i, rho in enumerate(d["meta"]["rhos"])
    ])
    diag = json.loads((historical / "diagnostics.json").read_text())["solar-al"]
    assert diag["n_decisions"] == results["solar-al"]["meta"]["n_decisions_test"]
    solar_rows = []
    for m in ("persistence", "seasonal_naive"):
        old, new = earlier["solar-al"]["models"][m], results["solar-al"]["models"][m]
        assert old["threshold"][12] == new["threshold"][12]
        assert np.isclose(old["test_cost"][12], new["test_cost"][12])
        solar_rows.append({"model": m, "zero_anchor_share": diag["zero_anchor_share"],
                           "event_rate_given_zero_anchor": diag["p_event_given_zero_anchor"],
                           "alarm_share_given_zero_anchor": diag["models"][m]["alarm_share_at_zero_anchor"]})
    write_csv("solar_zero_anchor.csv", solar_rows)
    write_csv("historical_sdwpf_seasonal.csv", [{
        "rho": 10, "historical_retrospective_value": earlier["sdwpf"]["models"]["seasonal_naive"]["V_cal"][12],
        "revised_frozen_value": results["sdwpf"]["models"]["seasonal_naive"]["V_frozen"][12],
    }])
    for path in sorted(RUN.glob("*.csv")):
        shutil.copyfile(path, SUP / path.name)
    shutil.copyfile(CODE / "results" / "revision_inputs" / "workstation.json", SUP / "input_manifest.json")
    for name in ("sdwpf_replay.csv", "sdwpf_replay_summary.json"):
        shutil.copyfile(CODE / "results" / "scada_replay" / name, SUP / name)
    for name in ("sdwpf_sil_summary.json", "sdwpf_sil_cycles.csv"):
        shutil.copyfile(CODE / "results" / "scada_sil" / name, SUP / name)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 1.1, "lines.markersize": 3.0, "pdf.fonttype": 42,
                         # Match the Times body text of the IJRA template.
                         "font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix"})
    for folder in (SUP, PAPER / "tables", PAPER / "figures"):
        folder.mkdir(parents=True, exist_ok=True)
    results = {ds: json.loads((RUN / f"{ds}.json").read_text()) for ds in DATASETS}
    tables(results)
    protocol_figure(results)
    selection_figure()
    sil_figure()
    supplement(results)
