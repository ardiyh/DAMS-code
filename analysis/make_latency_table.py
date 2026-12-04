"""Measure CPU latency and model size for every model on the anchor dataset.

Writes results/quant/latency_b{batch}_{tag}.json (median ms per model) and
results/quant/latency_b{batch}_{tag}_detail.json (full stats, bytes, INT8 engine, host).

    python -m analysis.make_latency_table --batch 1 --tag m2
    DAMS_QENGINE=fbgemm python -m analysis.make_latency_table --batch 1 --tag i7_fbgemm

Latency is measured on the host CPU as a proxy for an embedded-class CPU. It is not a
measurement on edge hardware.
"""
import argparse
import json
import subprocess
from pathlib import Path

import torch

from scripts.dump_predictions import CHECKPOINTS, build_test_split
from src import stc_bridge
from src.cpu_latency import benchmark_module, host_description, model_size_bytes
from src.quantize import quantize_dynamic_int8

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "quant"
DATASET = "sdwpf"   # primary anchor; latency is reported on the anchor dataset


def cpu_name() -> str:
    """Readable CPU model: sysctl on macOS, /proc/cpuinfo on Linux."""
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return host_description()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", type=str, default="m2")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split = build_test_split(DATASET)
    x, _ = next(iter(split["loader"]))
    x = x[: args.batch]
    inputs = (x, split["edge_index"])
    load_dcrnn, load_student_mlp, load_student_attention = stc_bridge.model_loaders()
    models_dir = stc_bridge.stc_root() / "models"
    table, detail = {}, {}

    for name, template in CHECKPOINTS.items():
        ckpt = template.format(ds=DATASET)
        if not (models_dir / ckpt).is_file():
            print(f"  SKIP {name}: {ckpt} missing")
            continue
        if name == "dcrnn":
            m = load_dcrnn(split["num_nodes"], DATASET, torch.device("cpu"), ckpt)
        elif name.startswith("student_mlp"):
            m = load_student_mlp(split["num_nodes"], ckpt, torch.device("cpu"))
        else:
            m = load_student_attention(split["num_nodes"], ckpt, torch.device("cpu"))
        res = benchmark_module(m, inputs, threads=1)
        res["bytes"] = model_size_bytes(m)
        table[name] = res["median_ms"]
        detail[name] = res
        if name == "student_attn_kd_at":
            qm = quantize_dynamic_int8(m)
            q = benchmark_module(qm, inputs, threads=1)
            q["bytes"] = model_size_bytes(qm)
            q["engine"] = torch.backends.quantized.engine
            table["student_attn_int8"] = q["median_ms"]
            detail["student_attn_int8"] = q

    # Zero-parameter references: cost is a numpy indexing operation, recorded as 0.0 ms
    table["persistence"] = 0.0
    table["seasonal_naive"] = 0.0

    detail["_host"] = {"cpu": cpu_name(), "platform": host_description(),
                       "batch_size": int(x.shape[0]), "dataset": DATASET,
                       "note": "embedded-class CPU proxy, not real edge hardware"}

    (OUT / f"latency_b{args.batch}_{args.tag}.json").write_text(json.dumps(table, indent=2))
    (OUT / f"latency_b{args.batch}_{args.tag}_detail.json").write_text(json.dumps(detail, indent=2))
    print(f"  host: {detail['_host']['cpu']}  batch={detail['_host']['batch_size']}")
    for k, v in sorted(table.items(), key=lambda kv: kv[1]):
        print(f"  {k:26} {v:8.3f} ms")


if __name__ == "__main__":
    main()
