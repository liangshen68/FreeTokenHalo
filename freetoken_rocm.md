# FreeToken ROCm / AMD StrixHalo Bring-up Notes

This document records the source-build and runtime changes made to get FreeToken
working on the local AMD StrixHalo environment with:

```bash
uv pip install -e ".[accel]"
```

The local machine exposes ROCm through PyTorch's CUDA-compatible namespace:

```text
torch 2.11.0+rocm7.2
torch.version.cuda = None
torch.version.hip = 7.2.26015
torch.cuda.is_available() = True
device = Radeon 8060S Graphics
capability = (11, 5)
Triton target = hip:gfx1151
```

## Original Install Failure

The editable install failed because `setup.py` assumed a CUDA build and required
`CUDA_HOME` unconditionally. On this StrixHalo host, PyTorch is ROCm-backed and
`CUDA_HOME` is not present.

The system has `hipcc` and `libamdhip64`, but the HIP development headers are not
installed:

```text
/opt/rocm/core-7.13/lib/libamdhip64.so
hipcc present
hip/hip_runtime_api.h not present
```

That means FreeToken must install and run without building the native pinned
host-memory extension on this particular host.

## Packaging And Install Changes

### `uv.toml`

Added:

```toml
[pip]
torch-backend = "auto"
```

This allows the exact install command to resolve a ROCm PyTorch wheel on this
machine instead of a CUDA wheel.

### `pyproject.toml`

Changed `optional-dependencies` to be dynamic:

```toml
dynamic = ["version", "optional-dependencies"]
```

Removed CUDA-only packages from the core dependency set:

- `flashlib`
- `triton==3.6.0`

Removed hard CUDA uv index/source pins for torch and sglang. The ROCm backend is
now selected by `uv.toml`.

### `setup.py`

`setup.py` now detects the torch accelerator runtime:

- `cuda`
- `hip`
- `cpu`

CUDA behavior remains strict:

- validates CUDA toolchain compatibility
- builds `_pinned_tensor`
- builds `_cpu_moe`
- links with `cudart`

ROCm behavior:

- searches `ROCM_HOME`, `ROCM_PATH`, `HIP_PATH`, `torch.utils.cpp_extension.ROCM_HOME`,
  `hipconfig`, and `hipcc`
- builds native extensions only if HIP headers and libraries are both present
- links with `amdhip64` when possible
- if headers/libraries are missing, warns and builds without native extensions
  instead of failing install

Dynamic extras are generated in `setup.py`:

- `accel` expands to CUDA-only packages only on CUDA-like hosts
- `cuda-accel` remains available for explicit CUDA installs
- `fi`, `sgl`, and `slot-cache` remain explicit CUDA extras
- on ROCm/CPU, `accel = []`

This is the key packaging fix that makes the user's exact command work on
StrixHalo.

## Original Serve Failure

After the editable install succeeded, the exact serve command still failed:

```bash
ft serve --model /mnt/nas_share/models/Qwen/Qwen3.6-35B-A3B
```

The server successfully completed the following work before failing:

- detected the ROCm-backed PyTorch runtime
- auto-selected the Triton attention backend
- auto-selected the resident fused MoE backend
- loaded all 26 model weight shards
- allocated a 21.82 GiB KV cache

The failure happened while capturing the decode graphs for batch sizes
`[1, 2, 4]`. The embedding layer called FreeToken's runtime-JIT indexing
kernel through this path:

```text
models/qwen3_5_moe/model.py
  -> layers/embedding.py
  -> kernel/index.py
  -> load_jit()
```

`load_jit()` correctly selected `hipcc`, but the JIT source includes
`freetoken/utils.cuh`, which directly uses CUDA runtime declarations. HIP could
not compile symbols including:

```text
cudaError_t
cudaSuccess
cudaStream_t
cudaLaunchConfig_t
cudaLaunchAttribute
cudaLaunchKernelEx
```

The same CUDA-specific runtime-JIT infrastructure is also used by the KV-cache
store kernel. Fixing only the first embedding failure would therefore have
moved the serve failure to the cache-write path.

## Native C++ Runtime Compatibility

Added:

```text
python/freetoken/kernel/csrc/include/freetoken/gpu_runtime_compat.h
```

This header abstracts common CUDA/HIP runtime symbols behind `ftGpu*` names.

Updated native extension sources:

- `python/freetoken/kernel/csrc/pinned_tensor.cpp`
- `python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp`

The changes keep CUDA behavior intact while allowing these extensions to compile
against HIP when HIP development headers are available. CUDA stream memory-op
support remains CUDA-only; HIP uses safe fallback/stub behavior for unsupported
operations.

## Runtime Backend Changes

### Optional CUDA Package Detection

`python/freetoken/kernel/backend.py` now has:

- `torch_accelerator_backend()`
- `is_cuda_torch()`
- `is_rocm_torch()`

CUDA-only optional packages are now disabled on ROCm:

- `flashinfer`
- `sgl_kernel`

`driver_cuda_version()` returns `None` off CUDA.

### Engine Defaults

`python/freetoken/engine/engine.py` now detects ROCm and resolves MoE
`auto` to the resident `fused` backend on ROCm.

Rationale: the CUDA offload path depends on CUDA-only pieces such as `flashlib`
slot-cache kernels and device-visible host-pointer registration. On StrixHalo,
the portable ROCm default is resident fused MoE.

The offload cache import was also moved out of module top level and made lazy, so
importing the engine does not require CUDA-only optional packages.

### Offload Cache And Slot Cache

`python/freetoken/moe/offload_cache.py` now has a small local `Stat` fallback if
`flashlib` is not importable.

`python/freetoken/moe/offload_kernels.py` now imports `flashlib` lazily. Behavior:

- CPU tensors can use a Python LRU fallback for tests and CPU tooling.
- CUDA/ROCm device tensors without `flashlib` get a clear runtime error that
  explains to install CUDA slot-cache support or use a non-offload backend.

### Pinned Memory

`python/freetoken/kernel/pinned.py` now tolerates a missing
`freetoken.kernel._pinned_tensor` extension:

- CPU pinned allocation helpers fall back to PyTorch pinned memory.
- host registration and device-pointer translation still require the native
  extension and raise clear errors if unavailable.

This lets installation and non-offload paths work on this local ROCm install
without HIP headers.

### Fast Index Copy

`python/freetoken/kernel/fast_index_copy.py` now uses a PyTorch fallback on ROCm:

- `index_select` from source rows
- optional transfer to destination device/dtype
- `index_copy_` into destination rows

This avoids runtime JIT-compiling the CUDA-style fast-index-copy kernel through
HIP on StrixHalo.

`python/freetoken/kernel/utils.py` no longer passes
`--expt-relaxed-constexpr` to HIP builds. That nvcc-only flag is still added for
CUDA, but not for ROCm.

### Embedding Index And KV-Cache Store

`python/freetoken/kernel/index.py` now uses PyTorch indexing primitives on ROCm
instead of loading the CUDA-style runtime-JIT kernel:

- ordinary embedding lookup uses `torch.index_select(..., out=output)`
- tensor-parallel vocabulary lookup subtracts the local vocabulary start
- local indices are clamped before lookup so out-of-range global token IDs do
  not access invalid rows
- rows outside the local vocabulary range are zeroed after lookup, preserving
  the existing tensor-parallel reduction contract
- the caller-provided output tensor is retained, avoiding a changed API or
  output allocation contract

CUDA continues to use the original `_jit_index_module` implementation.

`python/freetoken/kernel/store.py` now uses `Tensor.index_copy_` on ROCm for K
and V cache writes:

- cache tensors and incoming K/V tensors are flattened by token exactly as in
  the JIT path
- cache positions are converted to `torch.int64`, the index type required by
  `index_copy_`
- K and V rows are copied in place into their respective cache tensors

CUDA continues to use the original `_jit_store_module` implementation.

Both PyTorch operations were explicitly exercised inside ROCm graph capture.
They capture and replay successfully on gfx1151, so this fallback fixes startup
without disabling graph execution or changing the server's batching behavior.

## Triton Kernel Changes

### E4M3 / FP8 Compatibility

`python/freetoken/kernel/triton/e4m3_compat.py` now treats HIP targets as
non-native e4m3 targets.

Reason: PyTorch reports gfx targets through `torch.cuda.get_device_capability()`,
and StrixHalo reports `(11, 5)`. The old host-side check interpreted this as
native CUDA fp8 support because `(11, 5) >= (8, 9)`. That sent ROCm kernels down
CUDA fp8 pointer paths that HIP Triton could not compile.

ROCm now uses the uint8 e4m3 emulation path:

- fp8 tensors are passed to affected kernels as `.view(torch.uint8)`
- kernels decode e4m3 bytes explicitly
- `e4m3_native()` returns `False` in normal HIP execution

The helper still respects patched CUDA targets used by the existing CUDA
cross-compile test harness.

This fixed the MXFP8 and per-tensor FP8 linear failures on StrixHalo.

### Activation Kernels

`python/freetoken/kernel/triton/activation.py` was made ROCm-safe:

- avoids `launch_pdl` unless it is actually true
- avoids CUDA inline PTX fast math on ROCm
- uses Triton/libdevice math fallbacks for ROCm

### Norm Kernels

`python/freetoken/kernel/triton/norm.py` was made ROCm-safe:

- omits `launch_pdl` unless actually true

### Gemma4 Router

`python/freetoken/kernel/triton/gemma4_fused.py` now uses a PyTorch top-k and
softmax fallback on HIP.

Reason: the local Triton fused routing path selected the same top-k experts but
did not match PyTorch/SGL-style tie ordering for equal bf16 logits. The HIP
fallback preserves expected router semantics on StrixHalo.

### DeepSeek-V4 Sparse Attention

`python/freetoken/kernel/triton/dsv4/sparse_attn.py` now avoids vector
`tl.where` over two pointer bases on HIP.

Reason: Triton's AMD pointer canonicalization asserted on this pattern:

```text
expected can narrow to be the same for both fatPtrT and fatPtrF
```

The HIP path now uses two disjoint masked loads, one from the window pool and one
from the compressed pool, and adds them. CUDA keeps the original single-load
pointer-select path.

## Test Additions And Updates

Added:

```text
tests/engine/test_rocm_runtime.py
```

Updated:

- attention backend tests to cover ROCm auto behavior
- e4m3 tests to skip native CUDA fp8 reference tests on HIP
- pinned tests to skip native-extension-only checks when the extension is not built
- cache/offload tests to use portable `triton` attention fixtures where FlashInfer
  is not relevant
- CUDA slot-cache tests to skip when `flashlib` is intentionally absent

## Verification Performed

### Exact Install Command

```bash
uv pip install -e ".[accel]"
```

Result:

```text
Resolved 60 packages
Built freetoken
Installed freetoken==0.1.2
```

### Package Check

```bash
uv pip check
```

Result:

```text
All installed packages are compatible
```

### ROCm Smoke

```python
import torch
from freetoken.kernel import backend
from freetoken.kernel.triton.e4m3_compat import e4m3_native

print(torch.__version__)
print(torch.version.cuda)
print(torch.version.hip)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0))
print(backend.torch_accelerator_backend())
print(backend.is_flashinfer_installed())
print(backend.is_sgl_kernel_installed())
print(e4m3_native())
```

Result:

```text
torch 2.11.0+rocm7.2
cuda_version None
hip_version 7.2.26015
cuda_available True
device Radeon 8060S Graphics
capability (11, 5)
backend rocm
flashinfer False
sgl_kernel False
e4m3_native False
```

### CLI Smoke

```bash
ft --version
```

Result:

```text
freetoken version 0.1.2
```

### ROCm Matmul Smoke

```python
import torch
x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
y = x @ x.T
torch.cuda.synchronize()
print(y.shape, y.dtype, torch.isfinite(y).all().item())
```

Result:

```text
torch.Size([64, 64]) torch.bfloat16 True
```

### Focused ROCm Regression Set

```bash
python -m pytest -q \
  tests/engine/test_rocm_runtime.py \
  tests/engine/test_attention_backend_arch.py \
  tests/kernels/test_gemma4_fused_ops.py \
  tests/kernels/test_mxfp8_linear.py \
  tests/kernels/test_fp8_pertensor_linear.py \
  tests/kernels/test_dsv4_sparse_attn.py \
  tests/kernels/test_pinned_tensor.py
```

Result:

```text
137 passed, 14 skipped
```

### Full Kernel Suite

```bash
python -m pytest -q tests/kernels
```

Result:

```text
198 passed, 18 skipped
```

### Engine Suite

```bash
python -m pytest -q tests/engine
```

Result:

```text
101 passed
```

### ROCm Runtime-JIT Regression Tests

The ROCm-specific tests verify that:

- embedding lookup does not load `_jit_index_module` on ROCm
- normal embedding lookup matches PyTorch indexing
- tensor-parallel masked vocabulary lookup adjusts local indices and zeroes
  non-local rows
- KV-cache writes do not load `_jit_store_module` on ROCm
- K and V rows are written to the requested cache positions

Command:

```bash
python -m pytest -q tests/engine/test_rocm_runtime.py
```

Result:

```text
4 passed
```

### ROCm Graph-Capture Smoke

A standalone smoke test captured and replayed both fallback operations in a
`torch.cuda.CUDAGraph` on the ROCm runtime.

Result:

```text
ROCm indexing/store graph capture: OK
```

### Dummy-Weight Serve Verification

The model architecture was first tested without the NAS weight-loading cost:

```bash
ft serve --model /mnt/nas_share/models/Qwen/Qwen3.6-35B-A3B --dummy-weight
```

This completed model initialization, captured decode graphs for batch sizes
`[1, 2, 4]`, completed prefill warmup for lengths `[80, 128]`, and reported:

```text
API server is ready to serve on 127.0.0.1:1919
```

A non-streaming `/v1/chat/completions` request then completed prefill and decode
and returned HTTP 200. Random output is expected with dummy weights; this test
was specifically for the request, graph replay, and decode execution paths.

### Exact Real-Weight Serve Verification

The user's exact command was rerun after the runtime changes:

```bash
ft serve --model /mnt/nas_share/models/Qwen/Qwen3.6-35B-A3B
```

Observed initialization details:

```text
Auto-selected attention backend: triton
Auto-selected MoE backend: fused
Resolved config: moe_backend='fused', attention_backend='triton', cache_type='hybrid_radix', page_size=1
Free memory before loading model: 98.00 GiB
Loading weights: 26/26 in 10:14
Allocating 1144020 tokens for KV cache, K + V = 21.82 GiB
Free memory after initialization: 9.80 GiB
Start capturing CUDA graphs with sizes: [1, 2, 4]
Free GPU memory after capturing CUDA graphs: 9.57 GiB
Prefill warmup complete for lengths [80, 128]
API server is ready to serve on 127.0.0.1:1919
```

The log says "CUDA graphs" because PyTorch exposes HIP graphs through its
CUDA-compatible Python API. The active compiler/runtime remained ROCm/HIP.

The real server was then tested with:

```bash
curl -sS --max-time 120 http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.6-35B-A3B",
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    "max_tokens": 8,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

Result:

```json
{
  "model": "Qwen3.6-35B-A3B",
  "choices": [
    {
      "message": {"role": "assistant", "content": "OK"},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 17, "completion_tokens": 2, "total_tokens": 19}
}
```

The endpoint returned HTTP 200, and the server log showed a 17-token prefill,
decode completion, and a return to the idle scheduler state. The validation
server was then stopped cleanly with graceful scheduler and API shutdown.

### Non-Fatal Runtime Warnings

The successful real-weight run emitted two platform-related warnings:

```text
expandable_segments not supported on this platform
fused_topk: triton_kernels is not installed -> pure-torch router fallback
```

Neither warning prevents serving. PyTorch ignores the unsupported allocator
option on this ROCm platform. The router fallback is numerically equivalent but
may be slower than the optional fused CUDA-oriented `triton_kernels` package.
The resident fused MoE backend itself remains active.

### Offload Unit Tests

```bash
python -m pytest -q tests/moe/test_offload.py
```

Result:

```text
22 passed, 2 skipped
```

## Strix Halo Decode Kernel Optimization

After the initial ROCm bring-up, the decode path for
`Qwen3.6-35B-A3B` was profiled and tuned specifically for the local
Radeon 8060S / `gfx1151` target. All optimized dispatches are restricted to
`gfx1151`; CUDA and other ROCm architectures retain their previous behavior.

### Hardware And Software Target

```text
GPU: Radeon 8060S Graphics (AMD Strix Halo)
GCN architecture: gfx1151
compute units: 20
wavefront size: 32
PyTorch: 2.11.0+rocm7.2
Triton: 3.6.0
free unified GPU memory before model load: about 98 GiB
```

`python/freetoken/kernel/backend.py` now exposes cached `rocm_arch()` and
`is_amd_strix_halo()` helpers. Kernel selection uses the actual GCN architecture
name rather than treating PyTorch's CUDA-compatible `(11, 5)` capability tuple
as an NVIDIA compute capability.

### Model Shape Map

The tuning workload was derived from the checkpoint configuration rather than
generic square GEMMs:

```text
layers: 40
hidden size: 2048
experts: 256
experts selected per token: 8
MoE intermediate size: 512
Gated DeltaNet layers: 30
full-attention layers: 10
attention query heads: 16
attention KV heads: 2
attention head dimension: 256
GDN key heads: 16
GDN value heads: 32
GDN key/value head dimension: 128
vocabulary size: 248320
checkpoint dtype: bfloat16
```

### Baseline

The pre-optimization real-weight server was benchmarked after warmup with fixed
64-token, ignore-EOS requests:

```text
single request wall time: 6.921846 s
single requested throughput: about 9.1 token/s

four concurrent requests wall time: 7.441456 s
four-request aggregate requested throughput: 34.402 token/s
```

### Resident MoE Expert Kernels

The resident bf16 MoE implementation had two available execution strategies:

- grouped/padded expert GEMMs
- one decode program per token/expert/output tile

The original decode configuration was not suitable for gfx1151. A full sweep of
output tile, reduction tile, and warp count selected:

```python
BLOCK_SIZE_N = 8
BLOCK_SIZE_K = 512
num_warps = 8
```

Measured kernel times for the complete two-projection expert operation were:

```text
tokens   grouped path   tuned decode   speedup
1        1.806 ms       0.565 ms       3.20x
2        2.904 ms       0.792 ms       3.67x
4        3.669 ms       1.191 ms       3.08x
8        4.860 ms       2.038 ms       2.38x
16       6.840 ms       3.433 ms       1.99x
32       9.532 ms       6.024 ms       1.58x
64       11.440 ms      8.754 ms       1.31x
128      12.292 ms      14.221 ms      0.86x
```

`FusedMoe` therefore dispatches to the tuned decode path on gfx1151 when the
flattened token count is at most 64 and retains the grouped path above that
crossover. The previous configuration remains in use on every other target.

### Small-Batch Dense Linear Kernel

rocBLAS launch and narrow-GEMM overhead was significant for decode projections.
A contiguous bf16 GEMV-style Triton kernel was added in:

```text
python/freetoken/kernel/triton/small_batch_linear.py
```

The selected configuration is:

```python
BLOCK_N = 8
BLOCK_K = 512
num_warps = 8
num_stages = 2
```

Each program computes one input row and eight output channels, reducing K in
fp32 before storing bf16. It supports an optional bf16 bias. The dispatcher in
`python/freetoken/kernel/linear.py` uses it only when all of these conditions
hold:

- target is `gfx1151`
- input and weight are contiguous bf16 tensors on the same GPU
- no input, weight, or bias gradient is required
- flattened row count is between 1 and 4
- optional bias is contiguous, on the same GPU, and has the exact output shape

All other cases call `torch.nn.functional.linear`. The dispatcher is used by
ordinary linear layers, tensor-parallel row/output projections, and the LM head.

Measured against `F.linear`:

```text
shape                 M=1 torch/custom   speedup   M=4 torch/custom   speedup
2048 -> 1             0.129/0.009 ms     14.66x    0.130/0.009 ms     14.80x
2048 -> 256           0.115/0.029 ms      3.96x    0.118/0.033 ms      3.59x
2048 -> 1024          0.197/0.109 ms      1.80x    0.199/0.080 ms      2.48x
512 -> 2048           0.056/0.025 ms      2.22x    0.056/0.026 ms      2.18x
4096 -> 2048          0.475/0.294 ms      1.62x    0.461/0.222 ms      2.08x
2048 -> 9216          1.236/0.485 ms      2.55x    1.215/0.389 ms      3.12x
2048 -> 12352         1.379/0.543 ms      2.54x    1.364/0.458 ms      2.98x
2048 -> 248320        9.390/5.190 ms      1.81x    9.396/5.475 ms      1.72x
```

The custom kernel matched the PyTorch reference within bf16 tolerance and was
captured and replayed successfully in a ROCm graph.

### Router Optimization

The portable router fallback previously evaluated:

```text
softmax(all expert logits) -> top-k -> renormalize selected weights
```

For the model's `renormalize=True` path this is algebraically equivalent to:

```text
top-k(logits) -> softmax(selected logits)
```

The latter avoids the full 256-expert softmax and a separate normalization
operation while preserving `torch.topk` tie selection. Measured router latency
fell from about `0.035 ms` to `0.024 ms`, approximately `1.4x` faster.

A fully fused Triton router reached about `0.009 ms`, but it was not selected for
production because equal bf16 logits could produce a different expert-ID order
than `torch.topk`. Deterministic routing semantics were favored over the small
additional gain.

### Gated DeltaNet Decode Kernel

The recurrent GDN update was swept at the checkpoint's exact `K=V=128` shape.
The previous and selected launch configurations were:

```text
previous: num_warps=1, num_stages=3
gfx1151:  num_warps=8, num_stages=2
```

```text
batch   previous   tuned
1       0.0403 ms  0.0321 ms
4       0.1432 ms  0.0934 ms
```

The selected configuration is approximately `1.25x` faster at batch 1 and
`1.53x` faster at batch 4.

### Decode Attention Kernel

Qwen's grouped paged-attention stage 1 was swept at context lengths 128, 1024,
and 8192 for graph batch sizes 1 and 4. The gfx1151 selection is:

```python
BLOCK_N = 16
num_warps = 4
num_stages = 2
```

The generic path retains `BLOCK_N=32`. The narrower tile gives the 20-CU GPU
more split-K parallelism and reduces per-program state for 256-wide heads.
Stage 2 was already near optimal and was left unchanged.

Representative stage-1-plus-stage-2 timings:

```text
shape       previous   tuned
B1 L128     0.0315 ms  0.0267 ms
B1 L1024    0.1133 ms  0.0769 ms
B1 L8192    0.7206 ms  0.4750 ms
B4 L128     0.0651 ms  0.0465 ms
B4 L1024    0.2646 ms  0.1894 ms
B4 L8192    1.2513 ms  1.0885 ms
```

### Sweeps Not Applied

Activation, MoE output reduction, and causal-convolution decode kernels were
also swept. Their improvements were too small to justify more architecture
branches:

```text
activation: mostly measurement noise or only a few percent
MoE sum reduction: less than one microsecond in practical shapes
causal convolution: about 6% on an approximately 0.008 ms kernel
```

No production changes were made for these kernels.

### Optimized End-To-End Results

The final real-weight server used the exact requested model and default command,
with decode logging enabled only for measurement:

```bash
ft serve --model /mnt/nas_share/models/Qwen/Qwen3.6-35B-A3B \
  --decode-log-interval 1
```

It loaded all 26 shards in `10:28`, allocated a 21.82 GiB KV cache, captured
ROCm graphs for `[1, 2, 4]`, completed prefill warmup, and returned `OK` for the
semantic validation prompt.

Warm fixed-64-token, ignore-EOS measurements:

```text
case                 baseline wall   optimized wall   baseline TPS   optimized TPS   speedup
single request       6.921846 s      3.178284 s       about 9.1      20.137          2.18x
4 identical requests 7.441456 s      3.948979 s       34.402 agg.    64.827 agg.     1.88x
```

Steady scheduler logs during the four-request run generally reported
`72-80 aggregate token/s`; the end-to-end number includes tokenization, prefill,
HTTP, and completion-finalization overhead.

The first runs of previously unseen prompt/batch shapes include Triton compile
latency and are not representative steady-state benchmarks. Four different
uncached prompt shapes initially took 28.21 seconds and then 13.87 seconds while
additional prefill specializations were compiled; their steady decode portion
still ran at approximately `67-74 aggregate token/s`. The comparable baseline
and optimized figures above use warm, identical request payloads.

Long-context real-weight validation used a 4,118-token prompt and generated 15
tokens in `3.923785 s`. The response was semantically correct, and steady decode
at this context length was approximately `19.7 token/s`. This exercised the
narrower decode-attention tile with real KV-cache data.

Before the final attention tile change, a dummy-weight full server measured:

```text
single fixed-64-token request: 2.767788 s
four-request wall time: 3.533224 s
four-request aggregate requested throughput: 72.455 token/s
steady scheduler decode: about 24 token/s at B=1 and 80-88 aggregate at B=4
```

After the final attention change, dummy-weight startup again captured graph
sizes `[1, 2, 4]`, completed prefill warmup, returned HTTP 200, and sustained
about `24 token/s` at batch 1.

### Optimization Validation

Final test commands and results:

```text
python -m pytest -q tests/kernels
198 passed, 18 skipped

python -m pytest -q tests/engine
101 passed

python -m pytest -q tests/moe/test_fused_moe.py
25 passed

uv pip check
All installed packages are compatible
```

An earlier broad `python -m pytest -q tests/engine tests/moe` run produced
`165 passed, 12 skipped, 36 failed`. The failures are confined to unavailable
native-extension/offload functionality on this host:

```text
_cpu_moe extension unavailable
_pinned_tensor extension unavailable because HIP development headers are absent
host registration and device-visible host-pointer tests unavailable as a result
```

The engine suite, resident fused-MoE suite, complete kernel suite, ROCm graph
capture, dummy server, and exact real-weight server all pass. The unavailable
tests do not cover the resident inference path selected on Strix Halo.

### Optimization Files

Added:

- `python/freetoken/kernel/linear.py`
- `python/freetoken/kernel/triton/small_batch_linear.py`
- `tests/kernels/test_small_batch_linear.py`

Modified:

- `python/freetoken/kernel/backend.py`
- `python/freetoken/kernel/fla/fused_sigmoid_gating_recurrent.py`
- `python/freetoken/kernel/triton/attention.py`
- `python/freetoken/layers/embedding.py`
- `python/freetoken/layers/linear.py`
- `python/freetoken/moe/fused.py`
- `tests/engine/test_rocm_runtime.py`
- `tests/moe/test_fused_moe.py`

## Known Limitations On This Host

The native pinned-memory extension is not built on this local machine because HIP
development headers are missing. Confirmed:

```text
pinned_extension_available False
```

Consequences:

- host-memory registration via `host_register()` is unavailable
- host-pointer device alias translation via `device_ptr()` is unavailable for CPU
  host tensors
- CUDA-style GPU offload cache fast paths that require `flashlib` and registered
  mapped host memory are not available
- MoE `auto` intentionally selects the resident fused backend on ROCm

This is an environment limitation, not an install failure. If HIP development
headers are installed later, `setup.py` is prepared to build the native runtime
extensions against ROCm.

## Files Touched

Packaging:

- `uv.toml`
- `pyproject.toml`
- `setup.py`

Runtime/backend:

- `python/freetoken/kernel/backend.py`
- `python/freetoken/kernel/pinned.py`
- `python/freetoken/kernel/fast_index_copy.py`
- `python/freetoken/kernel/index.py`
- `python/freetoken/kernel/store.py`
- `python/freetoken/kernel/utils.py`
- `python/freetoken/engine/engine.py`
- `python/freetoken/moe/offload_cache.py`
- `python/freetoken/moe/offload_kernels.py`

Native code:

- `python/freetoken/kernel/csrc/include/freetoken/gpu_runtime_compat.h`
- `python/freetoken/kernel/csrc/pinned_tensor.cpp`
- `python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp`

Triton kernels:

- `python/freetoken/kernel/triton/e4m3_compat.py`
- `python/freetoken/kernel/triton/activation.py`
- `python/freetoken/kernel/triton/norm.py`
- `python/freetoken/kernel/triton/gemma4_fused.py`
- `python/freetoken/kernel/triton/dsv4/sparse_attn.py`

Tests:

- `tests/engine/test_rocm_runtime.py`
- `tests/engine/test_attention_backend_arch.py`
- `tests/engine/test_cache_budget.py`
- `tests/kernels/test_e4m3_compat.py`
- `tests/kernels/test_pinned_tensor.py`
- `tests/moe/test_offload.py`
