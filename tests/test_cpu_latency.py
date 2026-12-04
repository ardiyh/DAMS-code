import torch
from src.cpu_latency import benchmark_module, model_size_bytes


def test_benchmark_returns_positive_median_and_requested_repeats():
    m = torch.nn.Linear(16, 16)
    res = benchmark_module(m, (torch.randn(4, 16),), warmup=2, repeats=5, threads=1)
    assert res["median_ms"] > 0
    assert res["repeats"] == 5
    assert res["threads"] == 1


def test_model_size_is_positive_and_smaller_for_smaller_model():
    small = torch.nn.Linear(4, 4)
    big = torch.nn.Linear(256, 256)
    assert 0 < model_size_bytes(small) < model_size_bytes(big)
