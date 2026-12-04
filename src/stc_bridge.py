"""Single point of contact with the companion forecasting codebase that holds the checkpoints.

The companion code is a read-only dependency. This evaluation code never modifies it.
Override the location with the STC_ROOT environment variable if needed.

Note: datasets_registry() and data_api() import the companion `utils` package by name. This code
therefore never creates a top-level `utils/` or `models/` package; a regular package would shadow
the companion one the same way a local `scripts/` package would shadow `scripts.evaluate_all`.
Keep local modules under src/.
"""
import importlib.util
import os
import sys
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[2] / "STC-code"
_EVAL_MODULE = "stc_evaluate_all"

# File layout of the four benchmarks under <STC_ROOT>/data/, identical to the companion
# registry. Used when STC_ROOT holds the data but not the companion code, so that the
# fixed forecasts can be rescored without it.
DATA_LAYOUT = {
    "sdwpf": {"h5_file": "sdwpf.h5", "adj_file": "adj_mx_sdwpf.pkl", "data_subdir": "SDWPF"},
    "metr-la": {"h5_file": "metr-la.h5", "adj_file": "adj_mx.pkl", "data_subdir": "MetrLA"},
    "pems-bay": {"h5_file": "pems-bay.h5", "adj_file": "adj_mx_bay.pkl", "data_subdir": "PEMS-BAY"},
    "solar-al": {"h5_file": "solar_al.h5", "adj_file": "adj_mx_solar.pkl", "data_subdir": "SolarAl"},
}


def has_companion_code() -> bool:
    return (stc_root() / "utils" / "data_loader.py").is_file()


def stc_root() -> Path:
    return Path(os.environ.get("STC_ROOT", _DEFAULT)).resolve()


def _ensure_on_path() -> None:
    root = stc_root()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Companion forecasting codebase not found at {root} (set STC_ROOT to override)"
        )
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)


def datasets_registry() -> dict:
    """Dataset file layout: the companion registry if installed, else DATA_LAYOUT."""
    _ensure_on_path()
    if not has_companion_code():
        return {name: dict(entry) for name, entry in DATA_LAYOUT.items()}
    from utils.data_loader import DATASETS
    return dict(DATASETS)


def data_api():
    """Return (load_traffic_data, SlidingWindowDataset, get_scaler)."""
    _ensure_on_path()
    from utils.data_loader import load_traffic_data, SlidingWindowDataset, get_scaler
    return load_traffic_data, SlidingWindowDataset, get_scaler


def model_loaders():
    """Return the checkpoint-loading helpers from the companion evaluate_all.

    Loaded from an explicit file path, not `import scripts.evaluate_all`. This code has its
    own `scripts` package, and a regular package shadows the companion namespace-portion
    `scripts/` no matter what order sys.path is in.
    """
    _ensure_on_path()
    path = stc_root() / "scripts" / "evaluate_all.py"
    if not path.is_file():
        raise FileNotFoundError(f"Companion evaluate_all.py not found at {path}")
    if _EVAL_MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(_EVAL_MODULE, path)
        module = importlib.util.module_from_spec(spec)
        # Registered before exec_module so the module survives its own internal imports.
        sys.modules[_EVAL_MODULE] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[_EVAL_MODULE]
            raise
    module = sys.modules[_EVAL_MODULE]
    return module.load_dcrnn, module.load_student_mlp, module.load_student_attention


def norm_recommendation() -> dict:
    """Companion per-dataset normalization policy ('global' or 'per_node')."""
    _ensure_on_path()
    from utils.data_loader import NORM_RECOMMENDATION
    return dict(NORM_RECOMMENDATION)
