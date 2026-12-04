"""LaTeX table bodies for the protocol-v2 analysis, generated from results/ so that every number
traces to an artefact. Only the rows are written; captions and column headers are not. The
checkpoint keyed `dcrnn` is labelled "Recurrent enc.-dec." because its graph-diffusion step is
inactive in the reused implementation.

Usage (repo root): python -m analysis.make_tables_v2   -> outputs/tables/*.tex
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results" / "v2"
QUANT = ROOT / "results" / "quant"
TABS = ROOT / "outputs" / "tables"
I10 = 12            # index of rho = 10 in meta.rhos
V3_MARGIN = 0.01    # pre-registered margin on the hybrid lower bound
TIE = 1e-9          # values this close to the best are all printed bold
LATENCY_DATASET = "sdwpf"   # make_latency_table.py measures on the SDWPF graph
DAGGER = r"^{\dagger}"
ASTERISK = r"^{\ast}"
ORDER = ["persistence", "seasonal_naive", "student_mlp_baseline", "student_mlp_kd",
         "student_attn_baseline", "student_attn_kd_at", "student_attn_int8", "dcrnn"]
NAMES = {"persistence": "Persistence", "seasonal_naive": "Seasonal-naive",
         "student_mlp_baseline": "Student-MLP (baseline)", "student_mlp_kd": "Student-MLP (distilled)",
         "student_attn_baseline": "Student-Attn (baseline)",
         "student_attn_kd_at": "Student-Attn (distilled)", "student_attn_int8": "Student-Attn (INT8)",
         "dcrnn": "Recurrent enc.-dec."}
EVENT = {"ramp": "Ramp", "congestion": "Congestion onset"}
DATASETS = [("sdwpf", "SDWPF"), ("solar-al", "Solar-AL"), ("metr-la", "METR-LA"),
            ("pems-bay", "PEMS-BAY")]


def _load(ds):
    """One dataset's result file, after checking the schema this script relies on."""
    d = json.loads((V2 / f"{ds}.json").read_text())
    assert d["meta"]["rhos"][I10] == 10.0, f"{ds}: index {I10} is not rho = 10"
    assert d["meta"]["reference_rule"][I10] == "calendar", f"{ds}: reference at rho = 10 is not calendar"
    assert set(d["models"]) <= set(ORDER), f"{ds}: unexpected models {set(d['models']) - set(ORDER)}"
    return d


def load_all():
    return {ds: _load(ds) for ds, _ in DATASETS}


def _write(name, lines):
    TABS.mkdir(parents=True, exist_ok=True)
    (TABS / name).write_text("\n".join(lines) + "\n")
    print(f"wrote {name}")


def num(x, digits=3, bold=False, mark=""):
    """Math-mode number with a true minus sign and an optional superscript `mark` inside the same
    math group. Bold uses \\boldmath so the sign and the point are bold too. Only exact zeros
    print without a sign: a small negative such as -0.0003 prints as -0.000."""
    assert math.isfinite(x), x
    s = f"{x:.{digits}f}"
    if abs(x) < 1e-9:
        s = f"{0.0:.{digits}f}"
    cell = f"${s}{mark}$"
    return f"{{\\boldmath{cell}}}" if bold else cell


def pair_ci(pairs, a, b):
    """95% CI of V_cal(a) - V_cal(b) at rho = 10; pairs are stored once as 'x|y' = V_x - V_y."""
    if f"{a}|{b}" in pairs:
        lo, hi = pairs[f"{a}|{b}"]
        return lo, hi
    lo, hi = pairs[f"{b}|{a}"]
    return -hi, -lo


def hybrid(d):
    """Hybrid value at rho = 10 of the form (OR or veto) whose Bonferroni 97.5% lower bound is
    larger, and whether that bound clears the pre-registered V3 margin."""
    forms = [(d["V_hybrid_or"]["10.0"], d["V_hybrid_or_rho10_ci975"][0]),
             (d["V_hybrid_2t"]["10.0"], d["V_hybrid_2t_rho10_ci975"][0])]
    assert all(math.isfinite(lower) for _, lower in forms), forms
    value, lower = max(forms, key=lambda f: f[1])
    return value, lower > V3_MARGIN


def datasets_rows(res):
    """Table 1 rows: dataset, event, cycle (min), nodes, test cycles, valid (%), base rate over
    all pairs (state events), base rate in the decision population, calendar value at rho = 10."""
    names = dict(DATASETS)
    lines = []
    for ds, r in res.items():
        m = r["meta"]
        lines.append(f"{names[ds]} & {EVENT[m['event']]} & {m['cycle_s'] // 60} & {m['nodes']} & "
                     f"{m['test_windows']:,} & {100 * m['valid_fraction_test']:.1f} & "
                     f"{m['base_rate_state_all']:.3f} & {m['base_rate_population']:.3f} & "
                     f"{num(m['reference_V_triv'][I10])} \\\\")
    return lines


def _best_per_dataset(res):
    """Per dataset: MAE and V_cal (rho = 10) by model, the lowest-MAE model (the comparator for
    the paired tests), the best values, and the MAE precision (1 decimal if any MAE >= 100)."""
    best = {}
    for ds, r in res.items():
        mae = {m: d["mae_masked"] for m, d in r["models"].items()}
        v = {m: d["V_cal"][I10] for m, d in r["models"].items()}
        ref = min(mae, key=mae.get)
        best[ds] = {"mae": mae, "v": v, "ref": ref, "best_mae": mae[ref], "best_v": max(v.values()),
                    "digits": 1 if max(mae.values()) >= 100 else 2}
    return best


def main_rows(res):
    """Table 2 rows: model, parameters, then per dataset MAE, V_cal at rho = 10, hybrid value.
    Bold: lowest MAE and highest V_cal per dataset (ties all bold). Dagger: the paired 95% CI of
    the V_cal difference to the lowest-MAE model excludes 0 (strictly). Asterisk: hybrid lower
    bound > V3_MARGIN. Models absent from a dataset print `n/a`; models absent from every dataset
    get no row."""
    params = {m: d["params"] for r in res.values() for m, d in r["models"].items()}
    best = _best_per_dataset(res)
    lines = []
    for m in ORDER:
        if m not in params:
            continue
        cells = [NAMES[m], f"{params[m]:,}"]
        for ds, r in res.items():
            d = r["models"].get(m)
            if d is None:
                cells += ["n/a"] * 3
                continue
            b = best[ds]
            cells.append(num(b["mae"][m], b["digits"], bold=abs(b["mae"][m] - b["best_mae"]) < TIE))
            mark = ""
            if m != b["ref"]:
                lo, hi = pair_ci(r["meta"]["dV_cal_rho10_ci95_pairs"], m, b["ref"])
                if lo > 0 or hi < 0:
                    mark = DAGGER
            cells.append(num(b["v"][m], bold=abs(b["v"][m] - b["best_v"]) < TIE, mark=mark))
            value, passes = hybrid(d)
            cells.append(num(value, mark=ASTERISK if passes else ""))
        lines.append(" & ".join(cells) + " \\\\")
    return lines


def latency_rows(params, cycle_ms, m2, i7q, i7f, size):
    """Table 3 rows: learned models only (zero-parameter references need no inference), with
    parameters, serialized size (KiB), batch-1 median latency on an Apple M2 and an Intel i7-10700 (ms),
    and the worst latency as a share (%) of the control cycle on which it was measured.
    FP32 rows use the FBGEMM run on the i7 (the quantized engine does not affect FP32 models)."""
    fp32 = [m for m in ORDER if params[m] > 0 and m != "student_attn_int8"]
    rows = [(m, NAMES[m], m2[m], i7f[m]) for m in fp32]
    rows += [("student_attn_int8", "Student-Attn (INT8, QNNPACK)", m2["student_attn_int8"],
              i7q["student_attn_int8"]),
             ("student_attn_int8", "Student-Attn (INT8, FBGEMM)", None, i7f["student_attn_int8"])]
    lines = []
    for key, name, m2_ms, i7_ms in rows:
        worst = max(v for v in (m2_ms, i7_ms) if v is not None)
        m2_cell = "--" if m2_ms is None else f"{m2_ms:.2f}"
        kib = size[key]["bytes"] / 1024
        lines.append(f"{name} & {params[key]:,} & {kib:,.1f} & {m2_cell} & {i7_ms:.2f} & "
                     f"{100 * worst / cycle_ms:.5f} \\\\")
    return lines


def table_datasets(res):
    _write("tab_datasets.tex", datasets_rows(res))


def table_main(res):
    _write("tab_main.tex", main_rows(res))


def table_latency(res):
    def read(name):
        return json.loads((QUANT / name).read_text())

    r = res[LATENCY_DATASET]
    params = {m: d["params"] for m, d in r["models"].items()}
    _write("tab_latency.tex", latency_rows(
        params, 1000.0 * r["meta"]["cycle_s"], read("latency_b1_m2.json"),
        read("latency_b1_i7_qnnpack.json"), read("latency_b1_i7_fbgemm.json"),
        read("latency_b1_m2_detail.json")))


if __name__ == "__main__":
    results = load_all()
    table_datasets(results)
    table_main(results)
    table_latency(results)
