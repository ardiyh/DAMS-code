"""Protocol-v2 figures from results/v2/.

Usage (repo root): python -m analysis.make_figures_v2
The PDFs are written to outputs/figures/ at natural size (bbox tight).

Three categorical colours were checked for colour-vision deficiency, and every other series
is neutral grey. Line style and marker also identify each series, so the figures remain
readable in greyscale. The checkpoint keyed `dcrnn` is labelled "Recurrent enc.-dec." because
its graph-diffusion step is inactive in the reused implementation.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results" / "v2"
FIGS = ROOT / "outputs" / "figures"
DATASETS = [("sdwpf", "SDWPF (wind)"), ("solar-al", "Solar-AL (PV)"),
            ("metr-la", "METR-LA (traffic)"), ("pems-bay", "PEMS-BAY (traffic)")]
FULL_W = 6.1
YMIN = -1.0
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RECURRENT_LABEL = "Recurrent enc.–dec."
STYLE = {
    "dcrnn": (RECURRENT_LABEL, "#2a78d6", "-", "o"),
    "student_attn_kd_at": ("Student-Attn (distilled)", "#eb6834", "-", "s"),
    "seasonal_naive": ("Seasonal-naive", "#1baf7a", "--", "^"),
    "persistence": ("Persistence", MUTED, ":", "v"),
}
OTHER = ("Other students", "#b5b4ae", "-", None)
CALENDAR = ("Calendar reference", INK, "--", None)
# Rules reuse a model's colour only where the rule always picks that model: largest = recurrent
# enc.-dec. (blue) and persistence (grey). The MAE rule uses orange only to stand apart; in the
# regret figure, colours identify rules, not models.
RULES = {
    "value": ("Decision-value rule", INK, "-", "o"),
    "mae": ("Lowest validation MAE", "#eb6834", "--", "s"),
    "largest": ("Always largest model", "#2a78d6", "-.", "^"),
    "persistence": ("Always persistence", MUTED, ":", "v"),
}
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def _load(ds):
    return json.loads((V2 / f"{ds}.json").read_text())


def _style(m):
    return STYLE.get(m, OTHER)


def _ordered(models):
    """Grey series first so the highlighted ones draw on top."""
    return sorted(models.items(), key=lambda kv: (kv[0] in STYLE, kv[0]))


def _clip(y):
    return np.clip(y, YMIN, None)


def _clip_note(ax, clipped, short=False):
    """One note per axis, only if some plotted value was below YMIN."""
    if clipped:   # top-right corner: empty in every clipped panel, so the note covers no data
        note = "clipped at -1" if short else "values below −1\ndrawn at −1"
        ax.text(0.99, 0.98, note, transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color=MUTED, linespacing=1.1)


def _legend(fig, spec, extra=(), ncol=None):
    h = [Line2D([], [], color=c, linestyle=ls, marker=mk, markersize=3.5, linewidth=1.4, label=l)
         for l, c, ls, mk in spec.values()]
    for l, c, ls, mk in extra:
        h.append(Line2D([], [], color=c, linestyle=ls, marker=mk, linewidth=0.9, label=l))
    fig.legend(handles=h, loc="lower center", ncol=ncol or len(h), frameon=False,
               bbox_to_anchor=(0.5, 0), columnspacing=1.6, handlelength=2.4)


def _runs(on):
    """(start, length) pairs of consecutive True values in a boolean array."""
    d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    start, end = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(start, end - start))


def _save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name)
    plt.close(fig)
    print(f"wrote {name}")


def fig_anatomy():
    """Figure 3: observed power, true events, and alarms at rho = 10 over two days."""
    rows = [("e", "True event", INK), ("alarm__dcrnn", RECURRENT_LABEL, STYLE["dcrnn"][1]),
            ("alarm__student_attn_kd_at", "Student-Attn (dist.)", STYLE["student_attn_kd_at"][1]),
            ("alarm__seasonal_naive", "Seasonal-naive", STYLE["seasonal_naive"][1]),
            ("ref", "Calendar reference", INK)]   # black, as the calendar line in Figure 5
    fig = plt.figure(figsize=(FULL_W, 4.2))
    outer = fig.add_gridspec(2, 1, hspace=0.65, top=0.96, bottom=0.14)
    for k, (ds, title) in enumerate(DATASETS[:2]):
        a = np.load(V2 / f"{ds}_anatomy.npz")
        t = pd.to_datetime(a["t"])          # int64 nanoseconds
        x = mdates.date2num(t)              # float days, for the run-length bars
        step = np.median(np.diff(x))        # one decision cycle
        assert np.allclose(np.diff(x), step), f"{ds}: decision times are not evenly spaced"
        pop = a["pop"].astype(bool)
        inner = outer[k].subgridspec(2, 1, height_ratios=[1.5, 1.7], hspace=0.08)
        ax0 = fig.add_subplot(inner[0])
        ax1 = fig.add_subplot(inner[1], sharex=ax0)
        ax0.plot(t, a["anchor"], color=INK, linewidth=0.9)
        ax0.fill_between(t, 0, 1, where=~pop, transform=ax0.get_xaxis_transform(),
                         color=GRID, linewidth=0, step="mid")
        ax0.set_ylabel("power (kW)" if ds == "sdwpf" else "power (MW)")
        ax0.set_title(f"({'ab'[k]}) {title}, node {int(a['node'])}", loc="left")
        plt.setp(ax0.get_xticklabels(), visible=False)
        for j, (key, _, col) in enumerate(rows):
            on = a[key].astype(bool) & pop
            # each decision occupies one cycle centred on its decision time, so isolated
            # single decisions stay visible as narrow bars
            spans = [(x[s] - step / 2, n * step) for s, n in _runs(on)]
            ax1.broken_barh(spans, (j - 0.25, 0.5), facecolors=col, linewidth=0)
        ax1.axhline(0.5, color=GRID, linewidth=0.6)   # separates true events from alarm rows
        ax1.set_yticks(range(len(rows)))
        ax1.set_yticklabels([r[1] for r in rows])
        ax1.set_ylim(len(rows) - 0.5, -0.5)
        ax1.grid(False)
        ax1.set_xlabel("decision time")
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
        plt.setp(ax1.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    _save(fig, "fig3_event_anatomy.pdf")


def fig_ladder():
    """Figure 4: value at rho = 10 as each protocol correction is added."""
    steps = ["P0", "P1", "P2", "P3", "P4"]
    names = ["Conventional", "+ mask", "+ onset", "+ calendar", "+ held-out"]
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 2.1), sharey=True)
    for k, (ax, (ds, title)) in enumerate(zip(axes, DATASETS)):
        clipped = False
        for m, d in _ordered(_load(ds)["models"]):
            _, col, ls, mk = _style(m)
            y = np.array([d["ladder_rho10"][s] for s in steps], dtype=float)
            clipped |= bool(np.nanmin(y) < YMIN)
            hi = m in STYLE
            ax.plot(range(5), _clip(y), color=col, linestyle=ls, marker=mk if hi else None,
                    markersize=3.5, linewidth=1.4 if hi else 0.8, zorder=3 if hi else 2)
        _clip_note(ax, clipped)
        ax.axvline(2.5, color=MUTED, linewidth=0.6, linestyle="--")
        ax.axhline(0.0, color=INK, linewidth=0.8)
        ax.set_ylim(YMIN - 0.05, 1.0)
        ax.set_title(f"({'abcd'[k]}) {title}", loc="left")
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, rotation=40, ha="right")
    axes[0].set_ylabel(r"relative value at $\rho = 10$")
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.49, top=0.86, wspace=0.38)
    _legend(fig, STYLE, extra=[OTHER], ncol=3)
    _save(fig, "fig4_protocol_ladder.pdf")


def fig_value_curves():
    """Figure 5: held-out value beyond the calendar reference across rho, 95% bootstrap band."""
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 2.15), sharey=True)
    panel_names = ["SDWPF", "Solar-AL", "METR-LA", "PEMS-BAY"]
    for k, (ax, (ds, _)) in enumerate(zip(axes, DATASETS)):
        r = _load(ds)
        rhos = np.array(r["meta"]["rhos"])
        clipped = False
        for m, d in _ordered(r["models"]):
            _, col, ls, mk = _style(m)
            hi = m in STYLE
            y = np.array(d["V_cal"], dtype=float)
            clipped |= bool(np.nanmin(y) < YMIN)
            if hi:
                ci_raw = np.array(d["V_cal_ci95"], dtype=float)
                clipped |= bool(np.nanmin(ci_raw) < YMIN)
                ci = _clip(ci_raw)
                ax.fill_between(rhos, ci[:, 0], ci[:, 1], color=col, alpha=0.15, linewidth=0)
            ax.plot(rhos, _clip(y), color=col, linestyle=ls,
                    marker=mk if hi else None, markevery=4, markersize=3.5,
                    linewidth=1.4 if hi else 0.8, zorder=3 if hi else 2)
        _clip_note(ax, clipped, short=True)
        ax.axhline(0.0, color=INK, linewidth=0.9, linestyle="--")   # V_cal = 0: calendar reference
        ax.axvline(10.0, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xscale("log")
        ax.set_ylim(YMIN - 0.05, 1.0)
        ax.set_title(f"({'abcd'[k]}) {panel_names[k]}", loc="left")
    axes[0].set_ylabel(r"value beyond calendar, $V^{\mathrm{cal}}$")
    fig.supxlabel(r"cost-loss ratio $\rho = C_{\mathrm{miss}}/C_{\mathrm{FA}}$", y=0.30)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.48, top=0.86, wspace=0.36)
    _legend(fig, STYLE, extra=[OTHER, CALENDAR], ncol=3)
    _save(fig, "fig5_value_curves.pdf")


def fig_regret():
    """Figure 6: test regret of four selection rules under temporal hold-out."""
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.3), sharex=True)
    for k, (ax, (ds, title)) in enumerate(zip(axes.flat, DATASETS)):
        r = _load(ds)
        rhos = np.array(r["meta"]["rhos"])
        for rule, (_, col, ls, mk) in RULES.items():
            ax.plot(rhos, r["selection"][rule]["regret_cal"], color=col, linestyle=ls,
                    marker=mk, markevery=4, markersize=3.5, linewidth=1.4)
        ax.axvline(10.0, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xscale("log")
        top = ax.get_ylim()[1]
        ax.set_ylim(-0.04 * top, top)   # small margin so zero regret sits clear of the spine
        ax.set_title(f"({'abcd'[k]}) {title}", loc="left")
    for ax in axes[1]:
        ax.set_xlabel(r"cost-loss ratio $\rho$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"regret (units of $V^{\mathrm{cal}}$)")
    fig.subplots_adjust(bottom=0.2, top=0.94, hspace=0.38)
    _legend(fig, RULES)
    _save(fig, "fig6_selection_regret.pdf")


if __name__ == "__main__":
    fig_anatomy()
    fig_ladder()
    fig_value_curves()
    fig_regret()
