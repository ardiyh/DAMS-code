"""Verify split, archive and checkpoint identities and print a JSON manifest."""
import argparse
import hashlib
import json
from importlib import metadata
from pathlib import Path
import pickle
import platform
import subprocess

import numpy as np
import pandas as pd

from analysis.run_operational import DATASETS, HORIZON, IN_LEN, ROOT, split_ranges
from scripts.dump_predictions import CHECKPOINTS
from src import stc_bridge
from src.validity import index_seconds


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def head(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def verify_archive(directory, stem, split, values, start, windows, checkpoint, weight_hash):
    path = directory / f"{stem}.npz"
    sidecar = path.with_suffix(".json")
    details = json.loads(sidecar.read_text())
    dataset, model = stem.split("__")
    shape = (windows, values.shape[1], HORIZON)
    expected = (dataset, model, list(shape), IN_LEN, HORIZON, "cpu", checkpoint)
    keys = ("dataset", "model", "shape", "input_len", "horizon", "device", "checkpoint")
    if tuple(details[key] for key in keys) != expected:
        raise ValueError(f"{path}: metadata does not match expected dataset, split or model")
    artifact_dir = "preds_val" if split == "val" else "preds"
    if details.get("split_dir") != artifact_dir:
        if split != "test" or details.get("test_split") != "data[int(0.8*L):]":
            raise ValueError(f"{path}: unexpected split label")
    if weight_hash and model != "student_attn_int8":
        if not (prefix := details.get("sha256")) or not weight_hash.startswith(prefix):
            raise ValueError(f"{path}: checkpoint hash does not match")
    if model == "student_attn_int8" and details.get("quantized") != "dynamic qint8":
        raise ValueError(f"{path}: expected dynamic qint8 metadata")

    with np.load(path, allow_pickle=False) as archive:
        pred, true = archive["pred"], archive["true"]
        for array in (pred, true):
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"{path}: expected finite float32 forecasts and targets of shape {shape}")
        max_error = 0.0
        for lead in range(HORIZON):
            first = start + IN_LEN + lead
            error = np.abs(true[:, :, lead] - values[first:first + windows]).max()
            max_error = max(max_error, float(error))
        tolerance = 1e-3 * float(np.std(values[:int(len(values) * 0.7)])) + 1e-6
        if max_error > tolerance:
            raise ValueError(f"{path}: targets differ from source rows by {max_error}, limit {tolerance}")

    return {
        "artifact": f"results/{artifact_dir}/{path.name}",
        "archive_sha256": sha256(path),
        "sidecar_sha256": sha256(sidecar),
        "shape": list(shape),
        "target_max_absolute_error": max_error,
        "target_alignment_tolerance": tolerance,
        "checkpoint": checkpoint,
        "local_checkpoint_sha256": weight_hash,
        "checkpoint_hash_in_sidecar": details.get("sha256"),
        "quantization_engine": details.get("engine"),
    }


def verify_dataset(dataset, reg, stc_root, staged_validation):
    data_dir = stc_root / "data" / reg["data_subdir"]
    raw, adjacency = data_dir / reg["h5_file"], data_dir / reg["adj_file"]
    inputs = [raw, adjacency]
    if dataset == "sdwpf":
        inputs.extend(data_dir / name for name in (
            "sdwpf_245days_v1.csv", "sdwpf_baidukddcup2022_turb_location.csv"
        ))
    frame = pd.read_hdf(raw)
    values = frame.to_numpy(dtype=np.float64)
    seconds = index_seconds(frame.index)
    if np.any(np.diff(seconds) <= 0) or not np.isfinite(values).all():
        raise ValueError(f"{dataset}: expected finite series on a strictly increasing index")
    with adjacency.open("rb") as stream:
        node_ids, _, matrix = pickle.load(stream, encoding="latin1")
    if list(map(str, node_ids)) != list(map(str, frame.columns)):
        raise ValueError(f"{dataset}: graph node IDs are not in HDF column order")
    if matrix.shape != (values.shape[1], values.shape[1]) or not np.isfinite(matrix).all():
        raise ValueError(f"{dataset}: invalid graph matrix")
    support = np.asarray(matrix, dtype=np.float32) != 0
    np.fill_diagonal(support, False)
    splits = split_ranges(len(frame))
    series_hash = hashlib.sha256("\0".join(map(str, frame.columns)).encode())
    series_hash.update(np.ascontiguousarray(seconds, dtype="<i8"))
    series_hash.update(np.ascontiguousarray(values, dtype="<f8"))

    weights = {model: template.format(ds=dataset) for model, template in CHECKPOINTS.items()
               if (stc_root / "models" / template.format(ds=dataset)).is_file()}
    hashes = {name: sha256(stc_root / "models" / name) for name in weights.values()}
    models = {"persistence": None, "seasonal_naive": None, **weights,
              "student_attn_int8": weights["student_attn_kd_at"]}
    details = {"inputs": {str(p.relative_to(stc_root)): sha256(p) for p in inputs},
               "series_sha256": series_hash.hexdigest(),
               "graph_edges_off_diagonal": int(support.sum()),
               "graph_support_sha256": hashlib.sha256(support.tobytes()).hexdigest(),
               "splits": {}, "forecasts": {}}
    for split, (start, windows) in splits.items():
        end = start + windows + IN_LEN + HORIZON - 1
        details["splits"][split] = {
            "rows": [start, end], "first": str(frame.index[start]), "last": str(frame.index[end - 1]),
            "windows": windows, "first_target_row": start + IN_LEN, "last_target_row": end - 1,
        }
        if split == "train":
            continue
        directory = ROOT / "results" / ("preds_val" if split == "val" else "preds")
        sources = [directory]
        if split == "val" and staged_validation:
            sources.append(staged_validation)
        for suffix in (".npz", ".json"):
            present = {p.stem.split("__")[1] for source in sources
                       for p in source.glob(f"{dataset}__*{suffix}")}
            if present != models.keys():
                raise ValueError(f"{dataset}/{split}: unexpected {suffix} files: "
                                 f"missing {sorted(models.keys() - present)}, "
                                 f"extra {sorted(present - models.keys())}")
        archives = {}
        for model, checkpoint in sorted(models.items()):
            stem = f"{dataset}__{model}"
            source = directory
            if split == "val" and staged_validation and (staged_validation / f"{stem}.npz").is_file():
                source = staged_validation
            archives[model] = verify_archive(source, stem, split, values, start, windows,
                                             checkpoint, hashes.get(checkpoint))
        details["forecasts"][split] = archives
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged-validation", type=Path)
    args = parser.parse_args()
    stc_root = stc_bridge.stc_root()
    registry = stc_bridge.datasets_registry()
    versions = ("torch", "torch-geometric", "numpy", "pandas", "tables", "scipy", "matplotlib",
                "PyYAML", "pytest")
    manifest = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in versions},
        "analysis_base_commit": head(ROOT),
        "st_chronos_checkout": head(stc_root),
        "datasets": {ds: verify_dataset(ds, registry[ds], stc_root, args.staged_validation)
                     for ds in DATASETS},
    }
    print(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
