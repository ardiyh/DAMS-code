import pytest
from src import stc_bridge

pytestmark = pytest.mark.skipif(
    not stc_bridge.has_companion_code(), reason="companion forecasting code and data not installed")


def test_sdwpf_files_exist():
    root = stc_bridge.stc_root()
    d = root / "data" / "SDWPF"
    assert (d / "sdwpf.h5").is_file(), "run scripts/preprocess_sdwpf.py in STC-code"
    assert (d / "adj_mx_sdwpf.pkl").is_file()


def test_sdwpf_loads_with_expected_shape():
    load_traffic_data, _, _ = stc_bridge.data_api()
    data, edge_index, edge_weight, _ = load_traffic_data("sdwpf")
    assert data.ndim == 3, f"expected [T, N, F], got {tuple(data.shape)}"
    assert data.shape[1] > 100, f"SDWPF should have >100 turbines, got {data.shape[1]}"
    assert edge_index.shape[0] == 2
