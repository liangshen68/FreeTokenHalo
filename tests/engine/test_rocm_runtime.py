from types import SimpleNamespace

import pytest
import torch


def test_cuda_only_optional_kernels_are_unavailable_on_rocm(monkeypatch):
    from freetoken.kernel import backend

    backend.torch_accelerator_backend.cache_clear()
    backend.is_flashinfer_installed.cache_clear()
    backend.is_sgl_kernel_installed.cache_clear()

    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setattr(torch.version, "cuda", None, raising=False)
    monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: object())

    try:
        assert backend.torch_accelerator_backend() == "rocm"
        assert backend.is_flashinfer_installed() is False
        assert backend.is_sgl_kernel_installed() is False
        assert backend.driver_cuda_version() is None
    finally:
        backend.torch_accelerator_backend.cache_clear()
        backend.is_flashinfer_installed.cache_clear()
        backend.is_sgl_kernel_installed.cache_clear()
        backend.driver_cuda_version.cache_clear()


def test_strix_halo_arch_detection(monkeypatch):
    from freetoken.kernel import backend

    backend.torch_accelerator_backend.cache_clear()
    backend.rocm_arch.cache_clear()
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setattr(torch.version, "cuda", None, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(gcnArchName="gfx1151:sramecc+:xnack-"),
    )

    try:
        assert backend.rocm_arch(0) == "gfx1151"
        assert backend.is_amd_strix_halo(0)
    finally:
        backend.torch_accelerator_backend.cache_clear()
        backend.rocm_arch.cache_clear()


def test_moe_auto_defaults_to_fused_on_rocm(monkeypatch):
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import _adjust_config

    config = EngineConfig(
        model_path="/tmp/freetoken-test-model",
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        attention_backend="triton",
        moe_backend="auto",
    )
    object.__setattr__(
        config,
        "model_config",
        SimpleNamespace(
            has_swa_attention=False,
            has_linear_attention=False,
            is_moe=True,
            num_layers=4,
            num_moe_layers=4,
            num_experts=8,
            expert_quant="none",
            hidden_act="silu",
            moe_weight_format=None,
        ),
    )

    monkeypatch.setattr("freetoken.engine.engine._is_rocm_torch", lambda: True)

    _adjust_config(config)

    assert config.moe_backend == "fused"
    assert config.moe_cache_auto is False


@pytest.mark.skipif(
    not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None,
    reason="needs ROCm",
)
def test_rocm_indexing_avoids_cuda_runtime_jit(monkeypatch):
    import freetoken.kernel.index as index_kernel

    monkeypatch.setattr(
        index_kernel,
        "_jit_index_module",
        lambda *args, **kwargs: pytest.fail("ROCm indexing must not load the CUDA JIT kernel"),
    )

    weights = torch.arange(32, device="cuda", dtype=torch.float32).view(8, 4)
    indices = torch.tensor([5, 1, 7], device="cuda", dtype=torch.int32)
    output = index_kernel.indexing(weights, indices)
    torch.testing.assert_close(output, weights[indices.long()])

    masked = index_kernel.indexing(weights[2:6], indices, vocab_range=(2, 4))
    expected = torch.stack((weights[5], torch.zeros_like(weights[0]), torch.zeros_like(weights[0])))
    torch.testing.assert_close(masked, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None,
    reason="needs ROCm",
)
def test_rocm_store_cache_avoids_cuda_runtime_jit(monkeypatch):
    import freetoken.kernel.store as store_kernel

    monkeypatch.setattr(
        store_kernel,
        "_jit_store_module",
        lambda *args, **kwargs: pytest.fail("ROCm KV store must not load the CUDA JIT kernel"),
    )

    k_cache = torch.zeros((8, 2, 4), device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    indices = torch.tensor([6, 2], device="cuda", dtype=torch.int32)
    k = torch.randn((2, 2, 4), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    store_kernel.store_cache(k_cache, v_cache, indices, k, v)

    torch.testing.assert_close(k_cache[6], k[0])
    torch.testing.assert_close(k_cache[2], k[1])
    torch.testing.assert_close(v_cache[6], v[0])
    torch.testing.assert_close(v_cache[2], v[1])
