"""Software-in-the-loop SCADA replay of the frozen SDWPF alarm policies.

A Modbus TCP server stands in for the turbine controllers: one unit per turbine serves the
recorded active power (float64 in four holding registers) and a data-quality flag. A supervisory
client polls every turbine once per cycle, keeps the last 12 readings, runs the frozen forecaster
with one PyTorch thread on one pinned core, applies the validation-frozen alarm threshold and
writes the alarm vector back to the server. The replay advances one recorded cycle per poll
(accelerated clock, loopback TCP). Timings cover the client cycle from the first poll to the
acknowledged alarm write. The run also checks that every SIL forecast and alarm matches the
offline replay built from the stored test forecasts.

Usage (repo root, Linux CPU environment):
    python -B -m analysis.scada_sil results/revision_b --output-dir results/scada_sil
"""
import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from analysis.run_operational import (CFG, HORIZON, IN_LEN, build_split, load_pred,
                                      point_validity, raw_frame, split_ranges)
from scripts.dump_predictions import CHECKPOINTS
from src import stc_bridge
from src.events import estimate_capacity
from src.potential_value import alarm_mask

PORT, CONTROL_UNIT, ALARM_UNIT = 5020, 200, 201
CLIENT_CORE, SERVER_CORE = 2, 4


def to_registers(values):
    """[..., N] float64 -> [..., N, 4] big-endian 16-bit registers."""
    return np.ascontiguousarray(values, dtype=">f8").view(">u2").reshape(*np.shape(values), 4)


def serve(registers, quality):
    """Modbus TCP server: turbine units 1..N, a replay-control unit and an alarm-log unit."""
    from pymodbus.datastore import (ModbusSequentialDataBlock, ModbusServerContext,
                                    ModbusSlaveContext)
    from pymodbus.server import StartTcpServer

    os.sched_setaffinity(0, {SERVER_CORE})
    logging.getLogger("pymodbus").setLevel(logging.ERROR)
    block = lambda n: ModbusSequentialDataBlock(0, [0] * n)
    turbines = [block(5) for _ in range(registers.shape[1])]

    class Control(ModbusSequentialDataBlock):
        def setValues(self, address, values):  # writing the cycle index loads that record
            super().setValues(address, values)
            row = values[0]
            for n, hr in enumerate(turbines):
                hr.setValues(0, [*registers[row, n].tolist(), int(quality[row, n])])

    units = {n + 1: ModbusSlaveContext(di=block(1), co=block(1), ir=block(1), hr=hr, zero_mode=True)
             for n, hr in enumerate(turbines)}
    units[CONTROL_UNIT] = ModbusSlaveContext(di=block(1), co=block(1), ir=block(1),
                                             hr=Control(0, [0]), zero_mode=True)
    units[ALARM_UNIT] = ModbusSlaveContext(di=block(1), co=block(len(turbines)), ir=block(1),
                                           hr=block(1), zero_mode=True)
    StartTcpServer(context=ModbusServerContext(slaves=units, single=False),
                   address=("127.0.0.1", PORT))


def run_policy(client, model, edge_index, scaler, basis, threshold, rows, n_nodes):
    """Poll, forecast, decide and write for every recorded cycle; return forecasts, alarms, times."""
    history = np.zeros((IN_LEN, n_nodes))
    preds, alarms, unavailable, times = [], [], 0, []
    with torch.no_grad():
        for cycle in range(rows):
            client.write_register(0, cycle, slave=CONTROL_UNIT)          # replay clock, untimed
            t0 = time.perf_counter()
            power, quality = np.empty(n_nodes), np.empty(n_nodes, dtype=bool)
            for n in range(n_nodes):
                regs = client.read_holding_registers(0, 5, slave=n + 1).registers
                power[n] = np.array(regs[:4], dtype=">u2").view(">f8")[0]
                quality[n] = regs[4] == 1
            history = np.roll(history, -1, axis=0)
            history[-1] = power
            if cycle < IN_LEN - 1:
                continue
            t1 = time.perf_counter()
            unavailable += int((~quality).sum())                          # telemetry check
            x = scaler.transform(torch.tensor(history[:, :, None], dtype=torch.float32))
            x = x.squeeze(-1).transpose(0, 1)[None]
            t2 = time.perf_counter()
            out = model(x, edge_index)
            t3 = time.perf_counter()
            pred = scaler.inverse_transform(out.cpu().float().numpy()).astype(np.float32)
            alarm = alarm_mask(pred.astype(np.float64), power[None], "ramp", basis, threshold)[0]
            t4 = time.perf_counter()
            client.write_coils(0, alarm.tolist(), slave=ALARM_UNIT)
            t5 = time.perf_counter()
            preds.append(pred[0])
            alarms.append(alarm)
            times.append((t5 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4))
    return np.stack(preds), np.stack(alarms), unavailable, 1000.0 * np.array(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from pymodbus import __version__ as pymodbus_version
    from pymodbus.client import ModbusTcpClient

    ds = "sdwpf"
    data = json.loads((args.results / f"{ds}.json").read_text())
    index = data["meta"]["rhos"].index(float(np.sqrt(10)))
    frame = raw_frame(ds)
    values = frame.to_numpy(dtype=np.float64)
    splits = split_ranges(len(frame))
    start, windows = splits["test"]
    basis = estimate_capacity(values[:splits["val"][0]], CFG[ds]["capacity_quantile"])
    quality = point_validity(ds, frame, values)
    test = build_split(ds, frame, values, quality, basis, start, windows, data["meta"]["cycle_s"])
    rows = slice(start, start + windows + IN_LEN - 1)                    # inputs of every test window

    # Commissioning artifacts, built exactly as for the stored forecasts.
    load_traffic_data, _, get_scaler = stc_bridge.data_api()
    data_tensor, edge_index, _, _ = load_traffic_data(ds)
    scaler = get_scaler(data_tensor, train_ratio=0.7,
                        per_node=stc_bridge.norm_recommendation()[ds] == "per_node")
    load_dcrnn, _, load_student_attention = stc_bridge.model_loaders()

    server = mp.get_context("fork").Process(
        target=serve, args=(to_registers(values[rows]), quality[rows]), daemon=True)
    server.start()
    os.sched_setaffinity(0, {CLIENT_CORE})
    torch.set_num_threads(1)
    client = ModbusTcpClient("127.0.0.1", port=PORT)
    for _ in range(100):
        if client.connect():
            break
        time.sleep(0.1)

    summary = {"dataset": ds, "rho": data["meta"]["rhos"][index], "decisions_per_cycle": len(basis),
               "cycles": windows, "client_core": CLIENT_CORE, "server_core": SERVER_CORE,
               "torch": torch.__version__, "pymodbus": pymodbus_version,
               "cpu": platform.processor() or platform.machine(), "policies": {}}
    per_cycle = []
    try:
        for role in ("value", "mae"):
            name = data["selection"][role]["chosen"][index]
            ckpt = CHECKPOINTS[name].format(ds=ds)
            model = (load_dcrnn(len(basis), ds, torch.device("cpu"), ckpt) if name == "dcrnn"
                     else load_student_attention(len(basis), ckpt, torch.device("cpu")))
            model.eval()
            threshold = data["models"][name]["threshold"][index]
            with torch.no_grad():                                          # 10 warm-up passes
                for _ in range(10):
                    model(torch.zeros(1, len(basis), IN_LEN), edge_index)
            pred, alarm, unavailable, ms = run_policy(client, model, edge_index, scaler, basis,
                                                      threshold, windows + IN_LEN - 1, len(basis))
            stored = load_pred(ds, name, "test", test, float(values[:splits["val"][0]].std()))
            offline = alarm_mask(stored, test["anchor"], "ramp", basis, threshold)
            total = ms[:, 0]
            summary["policies"][role] = {
                "model": name, "threshold_fraction": threshold,
                "end_to_end_ms": {"median": float(np.median(total)),
                                  "p95": float(np.quantile(total, 0.95)),
                                  "p99": float(np.quantile(total, 0.99)), "max": float(total.max())},
                "median_component_ms": dict(zip(("poll", "preprocess", "inference", "decision",
                                                 "write"), np.median(ms[:, 1:], axis=0).tolist())),
                "unavailable_anchor_readings": unavailable,
                "max_abs_forecast_difference_kw": float(np.abs(pred - stored).max()),
                "alarm_mismatches": int((alarm != offline).sum()), "alarms": int(alarm.sum()),
            }
            per_cycle += [{"policy": role, "model": name, "cycle": i,
                           **dict(zip(("total_ms", "poll_ms", "preprocess_ms", "inference_ms",
                                       "decision_ms", "write_ms"), row.round(4).tolist()))}
                          for i, row in enumerate(ms)]
            print(role, name, json.dumps(summary["policies"][role]["end_to_end_ms"]))
    finally:
        client.close()
        server.terminate()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sdwpf_sil_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output_dir / "sdwpf_sil_cycles.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_cycle[0]))
        writer.writeheader()
        writer.writerows(per_cycle)


if __name__ == "__main__":
    main()
