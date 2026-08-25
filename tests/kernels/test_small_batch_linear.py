import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU is required")
@pytest.mark.parametrize(
    ("batch", "out_features", "in_features", "has_bias"),
    [
        (1, 1, 2048, False),
        (1, 256, 2048, True),
        (4, 1024, 2048, False),
        (4, 2048, 512, True),
    ],
)
def test_small_batch_linear_matches_torch(batch, out_features, in_features, has_bias):
    from freetoken.kernel.triton.small_batch_linear import small_batch_linear

    torch.manual_seed(batch + out_features + in_features)
    x = 0.02 * torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
    weight = 0.02 * torch.randn(
        out_features, in_features, device="cuda", dtype=torch.bfloat16
    )
    bias = (
        0.02 * torch.randn(out_features, device="cuda", dtype=torch.bfloat16)
        if has_bias
        else None
    )

    actual = small_batch_linear(x, weight, bias)
    expected = F.linear(x, weight, bias)
    torch.cuda.synchronize()

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None,
    reason="needs ROCm graph capture",
)
def test_strix_halo_linear_dispatch_is_graph_capturable():
    from freetoken.kernel.linear import linear

    x = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((1024, 512), device="cuda", dtype=torch.bfloat16)
    output = torch.empty((4, 1024), device="cuda", dtype=torch.bfloat16)

    def run():
        output.copy_(linear(x, weight))

    for _ in range(3):
        run()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()


def test_linear_dispatch_falls_back_for_cpu(monkeypatch):
    import freetoken.kernel.linear as linear_module

    called = False

    def fake_linear(x, weight, bias=None):
        nonlocal called
        called = True
        return torch.zeros((*x.shape[:-1], weight.shape[0]), dtype=x.dtype)

    monkeypatch.setattr(linear_module.F, "linear", fake_linear)
    x = torch.randn((2, 8), dtype=torch.bfloat16)
    weight = torch.randn((4, 8), dtype=torch.bfloat16)

    output = linear_module.linear(x, weight)

    assert called
    assert output.shape == (2, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU is required")
def test_linear_dispatch_falls_back_for_invalid_bias_shape(monkeypatch):
    import freetoken.kernel.linear as linear_module

    called = False

    def fake_linear(x, weight, bias=None):
        nonlocal called
        called = True
        raise RuntimeError("invalid bias shape")

    monkeypatch.setattr(linear_module.F, "linear", fake_linear)
    x = torch.randn((1, 8), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((4, 8), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((3,), device="cuda", dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="invalid bias shape"):
        linear_module.linear(x, weight, bias)

    assert called
