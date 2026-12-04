import pytest

from analysis.make_tables_v2 import (DAGGER, ORDER, datasets_rows, hybrid, latency_rows,
                                     main_rows, num, pair_ci)


def test_num_keeps_sign_of_small_negative():
    assert num(-0.0003) == "$-0.000$"


def test_num_exact_zeros_have_no_sign():
    assert num(0.0) == "$0.000$"
    assert num(-0.0) == "$0.000$"
    assert num(-2e-16) == "$0.000$"


def test_num_keeps_sign_and_digits():
    assert num(-0.7322) == "$-0.732$"


def test_num_bold_uses_boldmath_around_the_whole_math_group():
    assert num(125.549, 1, bold=True) == "{\\boldmath$125.5$}"


def test_num_mark_sits_inside_the_math_group():
    assert num(-0.821, mark=DAGGER) == "$-0.821^{\\dagger}$"
    assert num(0.0381, bold=True, mark=DAGGER) == "{\\boldmath$0.038^{\\dagger}$}"


@pytest.mark.parametrize("x", [float("nan"), float("inf"), float("-inf")])
def test_num_rejects_non_finite(x):
    with pytest.raises(AssertionError):
        num(x)


def test_pair_ci_direct_and_reversed():
    pairs = {"a|b": [0.1, 0.3]}
    assert pair_ci(pairs, "a", "b") == (0.1, 0.3)
    assert pair_ci(pairs, "b", "a") == (-0.3, -0.1)


def _model(or_v, or_ci, t2_v, t2_ci):
    return {"V_hybrid_or": {"10.0": or_v}, "V_hybrid_or_rho10_ci975": or_ci,
            "V_hybrid_2t": {"10.0": t2_v}, "V_hybrid_2t_rho10_ci975": t2_ci}


def test_hybrid_picks_larger_lower_bound_and_passes_margin():
    d = _model(0.066, [0.054, 0.08], 0.021, [-0.007, 0.05])
    assert hybrid(d) == (0.066, True)


def test_hybrid_fails_when_both_bounds_below_margin():
    d = _model(0.03, [0.01, 0.05], 0.02, [-0.01, 0.05])
    assert hybrid(d) == (0.03, False)


def test_hybrid_uses_2t_when_its_bound_is_larger():
    d = _model(0.04, [0.005, 0.07], 0.038, [0.02, 0.06])
    assert hybrid(d) == (0.038, True)


def test_hybrid_rejects_non_finite_lower_bound():
    with pytest.raises(AssertionError):
        hybrid(_model(0.04, [float("nan"), 0.07], 0.038, [0.02, 0.06]))


def _fit(params, mae, v10, hyb_or=(0.0, -0.02), hyb_2t=(0.0, -0.03)):
    """A model entry with only the fields main_rows reads."""
    return {"params": params, "mae_masked": mae, "V_cal": [0.0] * 12 + [v10] + [0.0] * 12,
            "V_hybrid_or": {"10.0": hyb_or[0]}, "V_hybrid_or_rho10_ci975": [hyb_or[1], hyb_or[1] + 0.1],
            "V_hybrid_2t": {"10.0": hyb_2t[0]}, "V_hybrid_2t_rho10_ci975": [hyb_2t[1], hyb_2t[1] + 0.1]}


def _two_datasets():
    sdwpf = {"meta": {"dV_cal_rho10_ci95_pairs": {"dcrnn|persistence": [0.1, 0.3],
                                                    "dcrnn|seasonal_naive": [-0.1, 0.3]}},
             "models": {"persistence": _fit(0, 100.04, 0.0, hyb_or=(0.05, 0.02)),
                        "seasonal_naive": _fit(0, 150.0, 0.5),
                        "dcrnn": _fit(371393, 90.0, -0.3, hyb_2t=(0.038, 0.015))}}
    solar = {"meta": {"dV_cal_rho10_ci95_pairs": {"persistence|seasonal_naive": [0.1, 0.3],
                                                    "seasonal_naive|student_attn_baseline": [0.0, 0.3]}},
             "models": {"persistence": _fit(0, 1.96, -1.8),
                        "seasonal_naive": _fit(0, 1.47, 0.2),
                        "student_attn_baseline": _fit(10412, 2.1, -1.2)}}
    return {"sdwpf": sdwpf, "solar-al": solar}


def test_main_rows_exact_cells():
    rows = main_rows(_two_datasets())
    assert rows == [
        # dagger from a reversed pair [0.1, 0.3]; asterisk because the OR bound 0.02 > 0.01
        "Persistence & 0 & $100.0$ & $0.000^{\\dagger}$ & $0.050^{\\ast}$ & "
        "$1.96$ & $-1.800^{\\dagger}$ & $0.000$ \\\\",
        # [-0.1, 0.3] gives no dagger; seasonal-naive has the highest V_cal on both datasets;
        # on Solar-AL it is the lowest-MAE model (bold MAE) and so carries no dagger
        "Seasonal-naive & 0 & $150.0$ & {\\boldmath$0.500$} & $0.000$ & "
        "{\\boldmath$1.47$} & {\\boldmath$0.200$} & $0.000$ \\\\",
        # absent from SDWPF; [0.0, 0.3] is not strictly positive, so no dagger
        "Student-Attn (baseline) & 10,412 & n/a & n/a & n/a & $2.10$ & $-1.200$ & $0.000$ \\\\",
        # lowest MAE (bold, comparator, no dagger); 2T form wins and its bound 0.015 > 0.01;
        # absent from Solar-AL
        "Recurrent enc.-dec. & 371,393 & {\\boldmath$90.0$} & $-0.300$ & $0.038^{\\ast}$ & "
        "n/a & n/a & n/a \\\\",
    ]


def test_main_rows_bolds_every_tied_best():
    res = {"sdwpf": {"meta": {"dV_cal_rho10_ci95_pairs": {"persistence|seasonal_naive": [0.0, 0.0]}},
                     "models": {"persistence": _fit(0, 5.0, 0.2), "seasonal_naive": _fit(0, 5.0, 0.2)}}}
    assert main_rows(res) == [
        "Persistence & 0 & {\\boldmath$5.00$} & {\\boldmath$0.200$} & $0.000$ \\\\",
        "Seasonal-naive & 0 & {\\boldmath$5.00$} & {\\boldmath$0.200$} & $0.000$ \\\\"]


def test_main_rows_skip_models_absent_everywhere():
    res = _two_datasets()
    names = [row.split(" & ")[0] for row in main_rows(res)]
    assert names == ["Persistence", "Seasonal-naive", "Student-Attn (baseline)",
                     "Recurrent enc.-dec."]


def test_datasets_rows_exact_cells():
    meta = {"event": "ramp", "cycle_s": 600, "nodes": 134, "test_windows": 6981,
            "valid_fraction_test": 0.612, "base_rate_state_all": 0.229,
            "base_rate_population": 0.324, "reference_V_triv": [0.0] * 25}
    assert datasets_rows({"sdwpf": {"meta": meta}}) == [
        "SDWPF & Ramp & 10 & 134 & 6,981 & 61.2 & 0.229 & 0.324 & $0.000$ \\\\"]


def test_latency_rows_format_share_and_labels():
    params = {m: 0 for m in ORDER}
    params.update(student_mlp_baseline=1868, student_attn_int8=10412)
    rows = latency_rows(
        params, 100000.0,
        m2={"student_mlp_baseline": 0.38, "student_attn_int8": 0.95},
        i7q={"student_attn_int8": 1.23},
        i7f={"student_mlp_baseline": 0.44, "student_attn_int8": 1.12},
        size={"student_mlp_baseline": {"bytes": 10240}, "student_attn_int8": {"bytes": 1492070}})
    assert rows == [
        "Student-MLP (baseline) & 1,868 & 10.0 & 0.38 & 0.44 & 0.00044 \\\\",
        "Student-Attn (INT8, QNNPACK) & 10,412 & 1,457.1 & 0.95 & 1.23 & 0.00123 \\\\",
        "Student-Attn (INT8, FBGEMM) & 10,412 & 1,457.1 & -- & 1.12 & 0.00112 \\\\"]
