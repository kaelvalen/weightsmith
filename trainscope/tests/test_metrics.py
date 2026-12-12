import math

import pytest
import torch

from trainscope.core.metrics import (
    _fused_param_metrics,
    compute_activation_metrics,
    compute_gradient_metrics,
    compute_param_metrics,
    compute_weight_histogram,
    compute_weight_metrics,
)


class TestComputeActivationMetrics:
    def test_normal_tensor_finite(self):
        t = torch.randn(16, 32)
        m = compute_activation_metrics(t)
        assert all(math.isfinite(v) for v in m.values())
        assert set(m.keys()) == {
            "act_mean",
            "act_std",
            "act_max_abs",
            "act_kurtosis",
            "act_min",
            "act_max",
            "act_median",
        }

    def test_empty_tensor(self):
        t = torch.empty(0)
        m = compute_activation_metrics(t)
        assert m["act_mean"] == 0.0
        assert m["act_std"] == 0.0
        assert m["act_max_abs"] == 0.0
        assert m["act_kurtosis"] == 0.0

    def test_all_zero_tensor(self):
        t = torch.zeros(8, 8)
        m = compute_activation_metrics(t)
        assert m["act_mean"] == 0.0
        assert m["act_std"] == 0.0
        assert m["act_kurtosis"] == 0.0

    def test_returns_python_float(self):
        t = torch.randn(4, 4)
        m = compute_activation_metrics(t)
        for v in m.values():
            assert isinstance(v, float)

    def test_kurtosis_gaussian_approx_zero(self):
        torch.manual_seed(0)
        t = torch.randn(10000)
        m = compute_activation_metrics(t)
        assert abs(m["act_kurtosis"]) < 0.5


class TestComputeGradientMetrics:
    def test_normal_grad(self):
        g = torch.randn(16, 32)
        m = compute_gradient_metrics(g)
        assert m["grad_l2_norm"] > 0.0
        assert m["grad_nan_inf_ratio"] == 0.0

    def test_none_grad(self):
        m = compute_gradient_metrics(None)
        assert m["grad_l2_norm"] == 0.0
        assert m["grad_nan_inf_ratio"] == 0.0

    def test_empty_grad(self):
        m = compute_gradient_metrics(torch.empty(0))
        assert m["grad_l2_norm"] == 0.0

    def test_nan_inf_ratio(self):
        g = torch.tensor([1.0, float("nan"), float("inf"), 2.0])
        m = compute_gradient_metrics(g)
        assert abs(m["grad_nan_inf_ratio"] - 0.5) < 1e-6

    def test_returns_python_float(self):
        g = torch.randn(4, 4)
        m = compute_gradient_metrics(g)
        for v in m.values():
            assert isinstance(v, float)


class TestComputeWeightMetrics:
    def test_normal_weight(self):
        w = torch.randn(16, 32)
        m = compute_weight_metrics(w)
        assert m["weight_l2_norm"] > 0.0

    def test_empty_weight(self):
        m = compute_weight_metrics(torch.empty(0))
        assert m["weight_l2_norm"] == 0.0

    def test_known_norm(self):
        w = torch.ones(3, 4)
        m = compute_weight_metrics(w)
        expected = math.sqrt(12)
        assert abs(m["weight_l2_norm"] - expected) < 1e-4

    def test_returns_python_float(self):
        w = torch.randn(4, 4)
        m = compute_weight_metrics(w)
        assert isinstance(m["weight_l2_norm"], float)


class TestComputeWeightHistogram:
    def test_counts_sum_to_numel(self):
        w = torch.randn(64)
        counts, edges = compute_weight_histogram(w, n_bins=16)
        assert abs(sum(counts) - w.numel()) < 1e-3

    def test_correct_bin_count(self):
        w = torch.randn(32)
        counts, edges = compute_weight_histogram(w, n_bins=16)
        assert len(counts) == 16
        assert len(edges) == 17

    def test_all_same_value(self):
        w = torch.full((20,), 3.14)
        counts, edges = compute_weight_histogram(w, n_bins=16)
        assert len(counts) == 16
        assert len(edges) == 16 + 1

    def test_empty_tensor(self):
        counts, edges = compute_weight_histogram(torch.empty(0), n_bins=16)
        assert len(counts) == 16
        assert len(edges) == 17

    def test_returns_python_floats(self):
        w = torch.randn(32)
        counts, edges = compute_weight_histogram(w, n_bins=16)
        for v in counts:
            assert isinstance(v, float)
        for v in edges:
            assert isinstance(v, float)

    def test_histogram_with_nan_inf(self):
        w = torch.tensor([1.0, 2.0, float("nan"), float("inf")])
        counts, edges = compute_weight_histogram(w, n_bins=4)
        assert len(counts) == 4
        assert len(edges) == 5
        assert sum(counts) == 2.0


class TestNewMetricFields:
    def test_activation_min_max_median(self):
        t = torch.tensor([1.0, 2.0, 3.0, 4.0])
        m = compute_activation_metrics(t)
        assert m["act_min"] == 1.0
        assert m["act_max"] == 4.0
        # torch.median returns the lower median for an even-length tensor.
        assert m["act_median"] == 2.0

    def test_gradient_max_abs_and_mean(self):
        g = torch.tensor([-3.0, 1.0, 2.0])
        m = compute_gradient_metrics(g)
        assert m["grad_max_abs"] == 3.0
        assert m["grad_mean"] == 0.0

    def test_weight_mean_std_min_max(self):
        w = torch.tensor([1.0, 2.0, 3.0, 4.0])
        m = compute_weight_metrics(w)
        assert m["weight_mean"] == 2.5
        assert abs(m["weight_std"] - 1.1180) < 1e-3
        assert m["weight_max_abs"] == 4.0
        assert m["weight_min"] == 1.0


class TestDeviceOffloading:
    def test_cpu_offloading_from_cuda_if_available(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        t = torch.randn(4, 4, device="cuda")
        m = compute_activation_metrics(t, device="cpu")
        assert isinstance(m["act_mean"], float)
        assert m["act_mean"] == pytest.approx(t.float().mean().item())

    def test_same_device_when_requested(self):
        t = torch.randn(4, 4)
        m = compute_weight_metrics(t, device="cpu")
        assert m["weight_mean"] == pytest.approx(t.mean().item())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
        ),
    ],
)
def test_param_metrics_match_per_tensor_functions(device):
    torch.manual_seed(0)
    nan_grad = torch.randn(7, 3)
    nan_grad[0, 0] = float("nan")
    weights = [
        torch.randn(32, 16),
        torch.ones(8),  # constant: std 0
        torch.randn(5).bfloat16(),
        torch.empty(0),
        torch.randn(7, 3),
    ]
    grads = [torch.randn(32, 16), None, torch.randn(5).bfloat16(), torch.empty(0), nan_grad]
    weights, grads = (
        [w.to(device) for w in weights],
        [g if g is None else g.to(device) for g in grads],
    )

    batched = compute_param_metrics(weights, grads, [device] * len(weights))
    # CPU dispatches to the per-tensor path, so exercise the fused one directly.
    fused = _fused_param_metrics(
        [weights[i] for i in (0, 1, 2, 4)], [grads[i] for i in (0, 1, 2, 4)], device
    )
    batched[:3], batched[4] = fused[:3], fused[3]
    for w, g, (wm, gm) in zip(weights, grads, batched):
        assert wm == pytest.approx(compute_weight_metrics(w, device), rel=1e-5, abs=1e-6)
        ref = compute_gradient_metrics(g, device)
        assert gm.keys() == ref.keys()
        for k in ref:
            assert gm[k] == pytest.approx(ref[k], rel=1e-5, abs=1e-6, nan_ok=True)


def test_activation_median_is_exact_when_small_and_close_when_sampled():
    small = torch.randn(1000)
    assert compute_activation_metrics(small)["act_median"] == small.median().item()
    # Channel-structured activation: a naive stride would sample one channel.
    big = (torch.randn(8, 128, 768) + torch.linspace(-3, 3, 768)).flatten()
    exact = big.median().item()
    assert compute_activation_metrics(big)["act_median"] == pytest.approx(
        exact, abs=0.02 * big.std().item()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_fused_metrics_hold_one_float_copy_at_a_time():
    """A frozen bf16 model used to OOM: every parameter's fp32 copy was alive at once."""
    weights = [
        torch.randn(4096, 4096, device="cuda").bfloat16() for _ in range(4)
    ]  # fp32 copy: 64 MB each
    copy = 4096 * 4096 * 4
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    _fused_param_metrics(weights, [None] * len(weights), "cuda")
    assert torch.cuda.max_memory_allocated() - base < 2 * copy


def test_histogram_in_chunks_matches_one_pass(monkeypatch):
    from trainscope.core import metrics

    w = torch.randn(1003)
    w[[5, 600]] = float("nan")
    w[900] = float("inf")
    whole = metrics.compute_weight_histogram(w, n_bins=8)
    monkeypatch.setattr(metrics, "HIST_CHUNK", 100)  # 11 chunks, non-finite values in two of them
    assert metrics.compute_weight_histogram(w, n_bins=8) == whole
    assert sum(whole[0]) == 1000
