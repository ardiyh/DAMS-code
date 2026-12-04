"""Trace one SDWPF commissioning example and reconcile every cycle with the stored revision results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis.run_operational import (CFG, HORIZON, IN_LEN, build_split, load_pred,
                                      point_validity, raw_frame, split_ranges)
from src.events import estimate_capacity
from src.naive import seasonal_naive_by_timestamp
from src.operational import per_window_counts, total_cost
from src.potential_value import alarm_mask
from src.reference import fit_climatology, n_slots, reference_alarm
from src.validity import contiguous_windows, index_seconds


def replay(results, output):
    ds = "sdwpf"
    data = json.loads((results / f"{ds}.json").read_text())
    meta, models = data["meta"], data["models"]
    index = meta["rhos"].index(float(np.sqrt(10)))
    rho = meta["rhos"][index]
    frame = raw_frame(ds)
    values = frame.to_numpy(dtype=np.float64)
    seconds = index_seconds(frame.index)
    splits = split_ranges(len(frame))
    start, windows = splits["test"]
    step_s = meta["cycle_s"]
    train = values[:splits["val"][0]]
    basis = estimate_capacity(train, CFG[ds]["capacity_quantile"])
    valid = point_validity(ds, frame, values)
    test = build_split(ds, frame, values, valid, basis, start, windows, step_s)

    # Choose the first 24 hours and the median training-capacity node independently of test results.
    node = int(np.argsort(basis)[len(basis) // 2])
    timestamps = test["t_dec"]
    first = seconds[start + IN_LEN - 1]
    origins = start + IN_LEN - 1 + np.arange(windows)
    interval = np.flatnonzero(seconds[origins] < first + 86400)
    past_contiguous = contiguous_windows(seconds, start, windows, IN_LEN, 0, step_s)
    event, population = test["e"], test["pop"]

    def reconcile(counts, fa, miss, expected_fa, expected_miss, expected_cost):
        np.testing.assert_array_equal(fa, counts[expected_fa][index])
        np.testing.assert_array_equal(miss, counts[expected_miss][index])
        np.testing.assert_allclose(total_cost(fa, miss, counts["n"].sum(), rho),
                                   expected_cost, atol=1e-12)
        return {"false_alarms": int(fa[interval].sum()), "misses": int(miss[interval].sum())}

    trace = [
        {"decision_time": str(timestamps[i]), "turbine": str(frame.columns[node]),
         "power_kw": float(test["anchor"][i, node]), "anchor_available": bool(valid[origins[i], node]),
         "history_contiguous": bool(past_contiguous[i]),
         "score_eligible": bool(population[i, node]),
         "observed_event": int(event[i, node]) if population[i, node] else ""}
        for i in interval
    ]
    policies = {
        "alarm_cost": data["selection"]["value"]["chosen"][index],
        "mae": data["selection"]["mae"]["chosen"][index],
        "persistence": "persistence",
        "seasonal": "seasonal_naive",
    }
    summary = {"dataset": ds, "rho": rho, "first_origin": str(timestamps[interval[0]]),
               "last_origin": str(timestamps[interval[-1]]), "origins": len(interval),
               "turbine": str(frame.columns[node]), "capacity_proxy_kw": float(basis[node]),
               "event_threshold_kw": float(meta["event_threshold"] * basis[node]),
               "farm_decisions": int(population[interval].sum()),
               "farm_events": int((event[interval] & population[interval]).sum()),
               "policies": {}}
    with np.load(results / f"{ds}_counts.npz", allow_pickle=False) as counts:
        np.testing.assert_array_equal(counts["time"], timestamps.as_unit("ns").asi8)
        np.testing.assert_array_equal(counts["n"], population.sum(axis=1))
        np.testing.assert_array_equal(counts["events"], (event & population).sum(axis=1))
        for role, model in policies.items():
            fallback = np.zeros(len(interval), dtype=bool)
            if model == "seasonal_naive":
                forecast, fallback_mask = seasonal_naive_by_timestamp(
                    values, seconds, valid, start + np.arange(windows), IN_LEN, HORIZON
                )
                fallback = fallback_mask[interval, node]
            else:
                forecast = load_pred(ds, model, "test", test, float(train.std()))
            threshold = models[model]["threshold"][index]
            alarm = alarm_mask(forecast, test["anchor"], "ramp", basis, threshold)
            fa, miss = per_window_counts(alarm, event, population)
            totals = reconcile(counts, fa, miss, f"fa__{model}", f"miss__{model}",
                               models[model]["test_cost"][index])
            summary["policies"][role] = {"model": model, "threshold_fraction": threshold, **totals}
            swing = np.abs(forecast[interval, node] - test["anchor"][interval, node, None])
            for row, i, magnitudes, back in zip(trace, interval, swing, fallback):
                crossing = np.flatnonzero(magnitudes > threshold * basis[node])
                row[f"{role}_peak_swing_kw"] = float(magnitudes.max())
                row[f"{role}_first_crossing_min"] = (
                    int((crossing[0] + 1) * step_s / 60) if crossing.size and threshold >= 0 else ""
                )
                row[f"{role}_alarm"] = int(alarm[i, node])
                if role == "seasonal":
                    row["seasonal_fallback_to_persistence"] = bool(back)
        rule = meta["reference_rule_frozen"][index]
        if rule in ("daily", "weekly"):
            weekly = rule == "weekly"
            training = build_split(ds, frame, values, valid, basis, *splits["train"], step_s)
            p = fit_climatology(training["e"], training["pop"], training["slots"][weekly],
                                n_slots(step_s, weekly))
            frozen_alarm = reference_alarm(p, test["slots"][weekly], rho)
        else:
            frozen_alarm = np.full_like(population, rule == "always")
        fa, miss = per_window_counts(frozen_alarm, event, population)
        totals = reconcile(counts, fa, miss, "frozen_fa", "frozen_miss",
                           meta["reference_cost_frozen"][index])
        summary["policies"]["reference"] = {"model": rule, **totals}
        for row, i in zip(trace, interval):
            row["frozen_reference_alarm"] = int(frozen_alarm[i, node])
            if not (row["history_contiguous"] and row["anchor_available"]):
                disposition = "check telemetry"
            elif row["alarm_cost_alarm"]:
                disposition = "request operator review"
            else:
                disposition = "continue monitoring"
            row["illustrative_disposition"] = disposition

    output.mkdir(parents=True, exist_ok=True)
    with (output / "sdwpf_replay.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    (output / "sdwpf_replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Reconciled {len(interval)} illustrated origins and {windows} full-test origins with the stored results.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    replay(args.results, args.output_dir)


if __name__ == "__main__":
    main()
