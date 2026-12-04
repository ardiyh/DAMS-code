"""Post-training dynamic INT8 quantization of the attention student.

Weights are quantized; the model is not retrained.
"""
import copy
import os

import torch

# fbgemm is x86-only and raises NoQEngine on Apple Silicon; qnnpack is the ARM-targeted
# backend and also exists on x86 builds. DAMS_QENGINE=fbgemm selects fbgemm on the x86 host.
ENGINE = os.environ.get("DAMS_QENGINE", "qnnpack")
if ENGINE in torch.backends.quantized.supported_engines:
    torch.backends.quantized.engine = ENGINE


def quantize_dynamic_int8(module: torch.nn.Module) -> torch.nn.Module:
    m = copy.deepcopy(module).eval()
    return torch.ao.quantization.quantize_dynamic(
        m, {torch.nn.Linear}, dtype=torch.qint8
    )
