import torch
from src.quantize import quantize_dynamic_int8


def test_quantized_model_still_produces_same_shaped_output():
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    q = quantize_dynamic_int8(m)
    x = torch.randn(3, 8)
    with torch.no_grad():
        assert q(x).shape == m(x).shape


def test_quantization_replaces_linear_layers():
    m = torch.nn.Sequential(torch.nn.Linear(8, 16))
    q = quantize_dynamic_int8(m)
    # type(mod).__name__ is literally "Linear" for torch's dynamically-quantized
    # module (the class is torch.ao.nn.quantized.dynamic.modules.linear.Linear);
    # only its repr (via _get_name()) says "DynamicQuantizedLinear", so check that.
    kinds = {str(mod).split("(")[0] for mod in q.modules()}
    assert any("Linear" in k and "Dynamic" in k for k in kinds), kinds


def test_selected_engine_is_supported_and_overridable(monkeypatch):
    import importlib
    import src.quantize as q
    monkeypatch.setenv("DAMS_QENGINE", "qnnpack")
    importlib.reload(q)
    assert q.ENGINE == "qnnpack"
    assert torch.backends.quantized.engine in torch.backends.quantized.supported_engines
