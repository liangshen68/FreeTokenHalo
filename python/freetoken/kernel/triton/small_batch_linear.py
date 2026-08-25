"""Small-batch bf16 linear kernel tuned for AMD Strix Halo (gfx1151).

rocBLAS has substantial dispatch overhead for the narrow-M GEMMs used during
autoregressive decode.  This GEMV-style kernel gives every output tile its own
program and performs the K reduction in fp32.  The launch parameters were swept
on Radeon 8060S for the Qwen3.6-35B-A3B decode shapes at M=1,2,4.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _small_batch_linear_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    n_start = tl.program_id(1) * BLOCK_N
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < N

    x_ptrs = x_ptr + row * stride_xm + offs_k * stride_xk
    w_ptrs = weight_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_start in range(tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k < K - k_start * BLOCK_K
        x = tl.load(x_ptrs, mask=k_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(
            tl.float32
        )
        acc += tl.sum(w * x[None, :], axis=1)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + row * stride_om + offs_n * stride_on,
        acc.to(out_ptr.dtype.element_ty),
        mask=n_mask,
    )


def small_batch_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``F.linear`` for contiguous bf16 inputs with flattened M <= 4."""
    assert x.is_cuda and weight.is_cuda
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
    assert weight.dim() == 2 and x.shape[-1] == weight.shape[1]
    if bias is not None:
        assert bias.is_cuda and bias.is_contiguous() and bias.dtype == x.dtype
        assert bias.shape == (weight.shape[0],)

    K = x.shape[-1]
    N = weight.shape[0]
    M = x.numel() // K
    assert 0 < M <= 4
    x2 = x.reshape(M, K)
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)

    # Radeon 8060S / gfx1151 sweep: N=8 and K=512 gave the best or near-best
    # result across every Qwen3.6 decode projection, including the 248320-row
    # LM head. Eight wave32 warps provide enough reduction parallelism per CTA.
    block_n = 8
    block_k = 512
    _small_batch_linear_kernel[(M, triton.cdiv(N, block_n))](
        x2,
        weight,
        bias if bias is not None else x2,
        out,
        M,
        N,
        K,
        x2.stride(0),
        x2.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=8,
        num_stages=2,
    )
    return out.reshape(*x.shape[:-1], N)


__all__ = ["small_batch_linear"]
