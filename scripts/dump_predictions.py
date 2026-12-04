"""Run every model once per dataset on CPU and save per-window predictions.

Everything downstream reads these arrays. Models are loaded read-only from the companion code.

Usage (run from the repository root so `src` resolves on sys.path):
    python -m scripts.dump_predictions --dataset sdwpf
    python -m scripts.dump_predictions --dataset all
    python -m scripts.dump_predictions --dataset sdwpf --split val   # -> results/preds_val/
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import stc_bridge
from src.naive import persistence_forecast, seasonal_naive_forecast
from src.quantize import quantize_dynamic_int8

DATASETS = ["sdwpf", "metr-la", "pems-bay", "solar-al"]
INPUT_LEN = 12
HORIZON = 12
BATCH_SIZE = 16
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "preds"
VAL_DIR = OUT_DIR.parent / "preds_val"

# Checkpoint filename templates, resolved against <STC_ROOT>/models/
CHECKPOINTS = {
    "dcrnn": "dcrnn_{ds}.pth",
    "student_mlp_baseline": "student_baseline_{ds}.pth",
    "student_mlp_kd": "best_student_{ds}.pth",
    "student_attn_baseline": "student_attention_baseline_{ds}.pth",
    "student_attn_kd_at": "best_student_attention_{ds}_v1.pth",
}


def validate_dump(pred: np.ndarray, true: np.ndarray) -> None:
    if pred.shape != true.shape:
        raise ValueError(f"pred/true shape mismatch: {pred.shape} vs {true.shape}")
    if pred.ndim != 3:
        raise ValueError(f"expected 3 dims [W, N, H], got shape {pred.shape}")
    if np.isnan(pred).all():
        raise ValueError("all predictions are NaN")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def split_bounds(L: int, split: str):
    """The companion chronological 70/10/20 split: (start, end) rows of the normalised series."""
    if split == "val":
        return int(L * 0.7), int(L * 0.8)
    if split == "test":
        return int(L * 0.8), L
    raise ValueError(f"unknown split {split!r}")


def build_test_split(dataset: str, split: str = "test"):
    """Reproduce the companion split exactly; `split` selects val or test."""
    load_traffic_data, SlidingWindowDataset, get_scaler = stc_bridge.data_api()
    data_tensor, edge_index, _, _ = load_traffic_data(dataset)
    num_nodes = data_tensor.shape[1]
    per_node = stc_bridge.norm_recommendation()[dataset] == "per_node"
    scaler = get_scaler(data_tensor, train_ratio=0.7, per_node=per_node)
    data_norm = scaler.transform(data_tensor)
    start, end = split_bounds(len(data_norm), split)
    ds = SlidingWindowDataset(data_norm[start:end], input_len=INPUT_LEN, output_len=HORIZON)
    return {
        "loader": DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False),
        "n_windows": len(ds),
        "num_nodes": num_nodes,
        "edge_index": edge_index,
        "scaler": scaler,
        "raw": data_tensor,
        "start": start,
        "split": split,
        "per_node": per_node,
    }


def run_torch_model(model, loader, edge_index, scaler):
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x, edge_index)
            preds.append(out.cpu())
            trues.append(y.cpu())
    pred = torch.cat(preds).float().numpy()
    true = torch.cat(trues).float().numpy()
    return scaler.inverse_transform(pred), scaler.inverse_transform(true)


def sampling_period_steps(dataset: str) -> int:
    """Steps per day, read from the HDF5 DatetimeIndex rather than assumed."""
    import pandas as pd

    reg = stc_bridge.datasets_registry()[dataset]
    path = stc_bridge.stc_root() / "data" / reg["data_subdir"] / reg["h5_file"]
    idx = pd.read_hdf(path).index[:3]
    delta = (idx[1] - idx[0]).total_seconds()
    return int(round(86400 / delta))


def dump_dataset(dataset: str, split: str = "test") -> None:
    out_dir = OUT_DIR if split == "test" else VAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    split_info = build_test_split(dataset, split)
    edge_index = split_info["edge_index"]
    models_dir = stc_bridge.stc_root() / "models"
    load_dcrnn, load_student_mlp, load_student_attention = stc_bridge.model_loaders()

    device = torch.device("cpu")
    true_ref = None
    norm = f"{'per-node' if split_info['per_node'] else 'global'} z-score, train split (ratio=0.7)"

    for name, template in CHECKPOINTS.items():
        ckpt_name = template.format(ds=dataset)
        ckpt_path = models_dir / ckpt_name
        if not ckpt_path.is_file():
            print(f"  SKIP {name}: {ckpt_name} not found")
            continue
        if name == "dcrnn":
            model = load_dcrnn(split_info["num_nodes"], dataset, device, ckpt_name)
        elif name.startswith("student_mlp"):
            model = load_student_mlp(split_info["num_nodes"], ckpt_name, device)
        else:
            model = load_student_attention(split_info["num_nodes"], ckpt_name, device)
        model.eval()
        pred, true = run_torch_model(model, split_info["loader"], edge_index, split_info["scaler"])
        validate_dump(pred, true)
        true_ref = true
        save(dataset, name, pred, true,
             {"checkpoint": ckpt_name, "sha256": sha256_of(ckpt_path), "normalize": norm},
             out_dir)
        if name == "student_attn_kd_at":
            qmodel = quantize_dynamic_int8(model)
            qpred, qtrue = run_torch_model(qmodel, split_info["loader"], edge_index,
                                           split_info["scaler"])
            validate_dump(qpred, qtrue)
            save(dataset, "student_attn_int8", qpred, qtrue,
                 {"checkpoint": ckpt_name, "quantized": "dynamic qint8",
                  "engine": torch.backends.quantized.engine, "normalize": norm}, out_dir)

    if true_ref is None:
        raise RuntimeError(f"no checkpoints found for {dataset}; nothing to compare against")

    # Naive references, aligned to the same windows.
    x_windows = np.stack(
        [b[0].numpy() for b in DataLoader(
            split_info["loader"].dataset, batch_size=1, shuffle=False)]
    ).squeeze(1)
    pers = split_info["scaler"].inverse_transform(persistence_forecast(x_windows, HORIZON))
    validate_dump(pers, true_ref)
    save(dataset, "persistence", pers, true_ref, {"checkpoint": None, "normalize": norm},
         out_dir)

    period = sampling_period_steps(dataset)
    series = split_info["raw"].squeeze(-1) if split_info["raw"].ndim == 3 else split_info["raw"]
    series = np.asarray(series)
    starts = split_info["start"] + np.arange(split_info["n_windows"])
    sn, valid = seasonal_naive_forecast(series, starts, INPUT_LEN, HORIZON, period)
    save(dataset, "seasonal_naive", sn, true_ref,
         {"checkpoint": None, "period_steps": period, "n_valid": int(valid.sum()),
          "normalize": "none (raw series lookback)"}, out_dir)


def save(dataset, model, pred, true, extra, out_dir=OUT_DIR):
    path = out_dir / f"{dataset}__{model}.npz"
    np.savez_compressed(path, pred=pred.astype(np.float32), true=true.astype(np.float32))
    meta = {
        "dataset": dataset,
        "model": model,
        "shape": list(pred.shape),
        "input_len": INPUT_LEN,
        "horizon": HORIZON,
        "batch_size": BATCH_SIZE,
        "split_dir": out_dir.name,
        "device": "cpu",
        **extra,
    }
    (out_dir / f"{dataset}__{model}.json").write_text(json.dumps(meta, indent=2))
    print(f"  wrote {path.name}  shape={pred.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    args = ap.parse_args()
    targets = DATASETS if args.dataset == "all" else [args.dataset]
    for ds in targets:
        print(f"[{ds}]")
        dump_dataset(ds, args.split)


if __name__ == "__main__":
    main()
