"""CPU inference-cost measurement, used as a proxy for an embedded-class CPU.

The numbers come from the host CPU, not from an edge controller, so report the host CPU
with them.
"""
import io
import platform
import time

import numpy as np
import torch


def host_description() -> str:
    return f"{platform.processor() or platform.machine()} / {platform.system()} {platform.release()}"


def model_size_bytes(module: torch.nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.getbuffer().nbytes


def benchmark_module(module, inputs, warmup: int = 10, repeats: int = 100, threads: int = 1) -> dict:
    """Median wall-clock latency in ms over `repeats` runs after `warmup` runs."""
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    module.eval()
    try:
        with torch.no_grad():
            for _ in range(warmup):
                module(*inputs)
            samples = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                module(*inputs)
                samples.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev)
    s = np.array(samples)
    return {
        "median_ms": float(np.median(s)),
        "p90_ms": float(np.quantile(s, 0.9)),
        "mean_ms": float(s.mean()),
        "repeats": repeats,
        "warmup": warmup,
        "threads": threads,
        "host": host_description(),
    }
