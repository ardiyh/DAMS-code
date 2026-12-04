import json

import numpy as np
import pandas as pd

from analysis import run_operational as run


def test_solar_policies_are_independent_of_test_labels(tmp_path, monkeypatch):
    frame = pd.DataFrame({"site": np.ones(480)},
                         index=pd.date_range("2020-01-01", periods=480, freq="h"))
    monkeypatch.setattr(run, "raw_frame", lambda ds: frame)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "N_BOOT", 12)
    results = tmp_path / "results"
    splits = run.split_ranges(len(frame))
    for split, directory in (("val", "preds_val"), ("test", "preds")):
        path = results / directory
        path.mkdir(parents=True)
        targets = np.ones((splits[split][1], 1, 12))
        for model in ("persistence", "seasonal_naive", "dcrnn", "student_attn_baseline"):
            pred = targets.copy()
            if split == "test" and model == "seasonal_naive":
                pred[:int(len(pred) * 0.60)] = 3
            np.savez(path / f"solar-al__{model}.npz", pred=pred, true=targets)
    (results / "quant").mkdir()
    (results / "quant" / "latency_b1_m2.json").write_text(
        json.dumps({"persistence": 0, "seasonal_naive": 0, "dcrnn": 1, "student_attn_baseline": 1})
    )
    (results / "decision_cost").mkdir()
    (results / "decision_cost" / "solar-al.json").write_text("{}")

    build_split = run.build_split

    def analyse_test_event_rate(event_fraction, output_dir):
        def with_test_labels(ds, frame, series, pv, basis, start, n, step_s, *, event_threshold):
            split = build_split(ds, frame, series, pv, basis, start, n, step_s,
                                event_threshold=event_threshold)
            if start == splits["test"][0]:
                split["e"][:int(n * event_fraction)] = True
            return split

        monkeypatch.setattr(run, "build_split", with_test_labels)
        return run.analyse("solar-al", output_dir=output_dir)

    before = analyse_test_event_rate(0.15, tmp_path / "before")
    after = analyse_test_event_rate(0.80, tmp_path / "after")
    assert before["meta"]["candidates"] == ["persistence", "seasonal_naive"]
    assert before["meta"]["excluded_candidates"] == ["dcrnn", "student_attn_baseline"]
    assert before["meta"]["reference_rule_frozen"] == after["meta"]["reference_rule_frozen"]
    assert set(before["meta"]["reference_rule_frozen"]) == {"daily"}
    assert before["meta"]["calendar_weekly"] == after["meta"]["calendar_weekly"]
    assert before["meta"]["reference_cost_frozen"] != after["meta"]["reference_cost_frozen"]
    assert before["meta"]["reference_rule"][0] != after["meta"]["reference_rule"][0]
    assert before["selection"]["oracle"][0] == "persistence"
    assert after["selection"]["oracle"][0] == "seasonal_naive"
    for key in ("value", "mae"):
        assert before["selection"][key]["chosen"] == after["selection"][key]["chosen"]
    for model in before["meta"]["candidates"]:
        for key in ("threshold", "hybrid_thresholds", "hybrid_chosen"):
            assert before["models"][model][key] == after["models"][model][key]
        assert after["models"][model]["hybrid_chosen"]["10.0"] == "or"
        assert after["models"][model]["hybrid_thresholds"]["10.0"]["veto"] is None
        assert {"V_hybrid_or_frozen", "V_hybrid_2t_frozen"} <= after["models"][model].keys()


def test_frozen_bootstrap_scores_one_reference_and_handles_zero_cost():
    fa, miss = np.array([1, 0, 0]), np.array([0, 1, 1])
    ref_fa, ref_miss = np.array([0, 0, 0]), np.array([1, 2, 0])
    events, counts = np.array([1, 2, 0]), np.array([3, 3, 2])
    draws = np.array([[0, 1, 2], [0, 0, 0], [2, 2, 2]])
    frozen = run.resampled_value(fa, miss, ref_fa, ref_miss, events, counts, 10, draws,
                                 retrospective=False)
    historical = run.resampled_value(fa, miss, ref_fa, ref_miss, events, counts, 10, draws)
    np.testing.assert_allclose(frozen, [1 - 21 / 30, 1 - 3 / 30, np.nan])
    np.testing.assert_allclose(historical, [1 - 21 / 5, 1 - 3 / 6, np.nan])
