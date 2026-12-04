"""Quantize the attention student per dataset, then measure cost and accuracy delta.

Writes results/quant/<dataset>.json and results/preds/<dataset>__student_attn_int8.npz
so the quantized model flows through the same decision-cost analysis as every other model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.dump_predictions import build_test_split, run_torch_model, save, validate_dump
from src import stc_bridge
from src.cpu_latency import benchmark_module, model_size_bytes
from src.quantize import quantize_dynamic_int8

DATASETS = ["sdwpf", "metr-la", "pems-bay", "solar-al"]
OUT = Path(__file__).resolve().parents[1] / "results" / "quant"


def run_one(ds, load_student_attention):
    split = build_test_split(ds)
    ckpt = f"best_student_attention_{ds}_v1.pth"
    if not (stc_bridge.stc_root() / "models" / ckpt).is_file():
        print(f"SKIP {ds}: {ckpt} missing")
        return
    fp32 = load_student_attention(split["num_nodes"], ckpt, torch.device("cpu"))
    int8 = quantize_dynamic_int8(fp32)

    x, _ = next(iter(split["loader"]))
    inputs = (x, split["edge_index"])
    bench = {
        "fp32_1thread": benchmark_module(fp32, inputs, threads=1),
        "int8_1thread": benchmark_module(int8, inputs, threads=1),
        "fp32_4thread": benchmark_module(fp32, inputs, threads=4),
        "int8_4thread": benchmark_module(int8, inputs, threads=4),
        "fp32_bytes": model_size_bytes(fp32),
        "int8_bytes": model_size_bytes(int8),
    }

    pred, true = run_torch_model(int8, split["loader"], split["edge_index"], split["scaler"])
    validate_dump(pred, true)
    save(ds, "student_attn_int8", pred, true, {"checkpoint": ckpt, "quantized": "dynamic qint8"})

    bench["mae_int8"] = float(np.nanmean(np.abs(pred - true)))
    bench["speedup_1thread"] = float(
        bench["fp32_1thread"]["median_ms"] / bench["int8_1thread"]["median_ms"]
    )
    bench["speedup_4thread"] = float(
        bench["fp32_4thread"]["median_ms"] / bench["int8_4thread"]["median_ms"]
    )
    (OUT / f"{ds}.json").write_text(json.dumps(bench, indent=2))
    print(f"[{ds}] speedup 1t={bench['speedup_1thread']:.2f}x "
          f"4t={bench['speedup_4thread']:.2f}x  "
          f"size {bench['fp32_bytes']}->{bench['int8_bytes']}  "
          f"MAE={bench['mae_int8']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, load_student_attention = stc_bridge.model_loaders()
    targets = DATASETS if args.dataset == "all" else [args.dataset]
    for ds in targets:
        run_one(ds, load_student_attention)


if __name__ == "__main__":
    main()
