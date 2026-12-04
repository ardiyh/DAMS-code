"""Potential-value figures from results/decision_cost/.

The panels plot potential economic value, with each model at its own cost-minimising alarm
threshold. A single threshold shared by all models would penalise smooth forecasts, so the
figures do not use one.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COST = ROOT / "results" / "decision_cost"
FIGS = ROOT / "outputs" / "figures"
BUDGETS_MS = (1.0, 2.0, 10.0, 100.0)

LABELS = {
    "dcrnn": "DCRNN (371k)",
    "student_attn_kd_at": "Student-Attn distilled (10k)",
    "student_attn_baseline": "Student-Attn (10k)",
    "student_attn_int8": "Student-Attn INT8 (10k)",
    "student_mlp_kd": "Student-MLP distilled (1.9k)",
    "student_mlp_baseline": "Student-MLP (1.9k)",
    "persistence": "Persistence (0)",
    "seasonal_naive": "Seasonal-naive (0)",
}


def fig_value_vs_rho(dataset):
    """Potential value across the cost-loss ratio sweep."""
    data = json.loads((COST / f"{dataset}.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for model, d in sorted(data.items()):
        ax.plot(d["rhos"], d["potential_value"],
                label=LABELS.get(model, model), linewidth=1.4)
    # V = 0 is the trivial-strategy floor: a model on this line offers a controller
    # nothing it could not get by always or never alarming.
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"cost-loss ratio $\rho = C_{\mathrm{miss}}/C_{\mathrm{FA}}$")
    ax.set_ylabel("potential economic value")
    ax.legend(fontsize=6, frameon=False, loc="best")
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"value_vs_rho_{dataset}.pdf")
    plt.close(fig)
    print(f"wrote value_vs_rho_{dataset}.pdf")


def fig_value_latency_frontier(dataset):
    """The selection rule's two axes: value against measured latency, with budgets."""
    data = json.loads((COST / f"{dataset}.json").read_text())
    lat = json.loads((ROOT / "results" / "quant" / "latency_table.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for b in BUDGETS_MS:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle="--")
        ax.annotate(f"{b:g} ms", (b, 1.02), fontsize=5.5, rotation=90,
                    va="bottom", ha="center", color="grey")
    for model, d in sorted(data.items()):
        if model not in lat:
            continue
        value = d["potential_at_rho"]["10.0"]["value"]
        # Zero-parameter references are array indexing, recorded at 0.0 ms; place them
        # at the left edge of the log axis so they remain visible.
        xx = max(lat[model], 0.3)
        ax.scatter(xx, value, s=28, zorder=3)
        ax.annotate(LABELS.get(model, model), (xx, value), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel("CPU inference latency (ms, log; 0-latency baselines at left edge)")
    ax.set_ylabel(r"potential economic value at $\rho=10$")
    fig.tight_layout()
    fig.savefig(FIGS / f"value_latency_frontier_{dataset}.pdf")
    plt.close(fig)
    print(f"wrote value_latency_frontier_{dataset}.pdf")


if __name__ == "__main__":
    for ds in ("sdwpf", "metr-la", "pems-bay", "solar-al"):
        fig_value_vs_rho(ds)
    fig_value_latency_frontier("sdwpf")
