# Radmind Knowledge Base and GFX1151 FreeToken Skill

## Document Purpose

This document records the complete technical work performed during the
subsession requested as:

> Please create a set of knowledge and skills based on what you did and learnt
> for gfx1151 based on Radmind structure.

The requested filename contains `gfx11551`; the hardware target documented
throughout this file is the actual AMD target `gfx1151`.

The work produced two connected deliverables:

1. A validated, cross-linked gfx1151 knowledge cluster in the local Radmind
   repository.
2. An automatically discoverable Codex skill named
   `$gfx1151-inference-optimization` that turns the knowledge into an
   executable optimization workflow.

The knowledge is based on measured FreeToken optimization for:

```bash
ft serve --model /mnt/nas_share/models/Qwen/Qwen3.6-35B-A3B
ft serve --model /mnt/nas_share/models/google/gemma-4-26B-A4B-it
```

Primary public evidence:

```text
FreeTokenHalo commit: 76984fadc8a34ff7ef582765c41fdd125973ff02
Repository: https://github.com/liangshen68/FreeTokenHalo
Technical record: freetoken_rocm.md at commit 76984fa
```

## Deliverable Locations

### Radmind Knowledge Base

Local root:

```text
/mnt/nas_share/develop/lshen/radmind-main
```

New concept entries:

```text
platforms/_arch/gfx1151.md
software/kernels/triton/gfx1151-decode-attention.md
software/kernels/triton/gfx1151-small-batch-moe.md
software/kernels/triton/gfx1151-gemma4-router-fusion.md
practice/methodology/model-shape-aware-inference-tuning.md
software/inference/benchmarking/freetoken-gfx1151-qwen-gemma.md
```

Updated supporting files:

```text
_taxonomy.yaml
platforms/index.md
platforms/_arch/index.md
platforms/_arch/log.md
software/kernels/triton/index.md
software/kernels/triton/log.md
practice/methodology/index.md
practice/methodology/log.md
software/inference/benchmarking/index.md
software/inference/benchmarking/log.md
log.md
tooling/build_manifest.py
MANIFEST.json
```

### Codex Skill

Installed skill root:

```text
/home/lshen/.codex/skills/gfx1151-inference-optimization
```

Skill files:

```text
gfx1151-inference-optimization/
|-- SKILL.md
|-- agents/
|   `-- openai.yaml
`-- references/
    |-- benchmark-playbook.md
    |-- radmind-cluster.md
    `-- validated-configs.md
```

Invocation name:

```text
$gfx1151-inference-optimization
```

## Source Material and Evidence Policy

### Radmind Material Consulted

The work followed Radmind's progressive-disclosure model. The root files were
read first:

```text
README.md
index.md
SPEC.md
CONTRIBUTING.md
TAXONOMY.md
_taxonomy.yaml
tags.yaml
MANIFEST.json
```

The relevant existing knowledge cluster included:

```text
platforms/_arch/gfx1100.md
platforms/_arch/porting.md
platforms/_guides/kernel-optimization-workflow.md
platforms/_guides/kernel-architecture.md
platforms/_guides/register-allocation.md
platforms/_guides/lds-patterns.md
platforms/_guides/debugging-playbook.md
practice/methodology/ghost-baseline-trap.md
practice/methodology/three-level-benchmarking.md
software/kernels/triton/triton-kernel-patterns.md
software/kernels/triton/triton-gemm-tuning.md
software/kernels/triton/ds-read-scheduling-vgpr-tradeoff.md
software/kernels/gemv/gemv-uses-mfma.md
software/inference/serving/graph-capture.md
software/inference/benchmarking/e2e-speedup.md
```

### Status Handling

The existing gfx1100 and related Triton entries were predominantly marked
`status: unverified`. They were used to generate hypotheses, not copied into
the gfx1151 knowledge as fact.

The new entries use:

```yaml
status: validated
classification: public
author: liangshen68
origin: hybrid
```

Each entry links to public implementation, benchmark, test, and real-serving
artifacts. `origin: hybrid` records that the work combined human direction
with agent implementation and analysis.

### Validation Environment

The validated constants apply to:

```text
GPU: Radeon 8060S Graphics
GCN target: gfx1151
Wave size: 32
Compute units: 20
L2 cache: 2 MiB
PyTorch: 2.11.0+rocm7.2
HIP: 7.2.26015
Triton: 3.6.0
Model dtype: bf16
FreeTokenHalo commit: 76984fa
```

The PyTorch-reported device-visible memory was approximately 100352 MiB. On
this unified-memory platform, that value is an allocation view and must not be
described as discrete VRAM capacity.

## Radmind Structural Decisions

### Why Multiple Entries Were Created

Radmind requires one concept per file and places each fact under its root
cause. The work was split by concern:

- Hardware identity belongs under `platforms/_arch`.
- Triton implementation and tuning belong under `software/kernels/triton`.
- Reusable experimental method belongs under `practice/methodology`.
- Whole-model results belong under `software/inference/benchmarking`.

Combining everything into one gfx1151 page would have mixed hardware facts,
software techniques, methodology, and benchmark results. It would also have
made cross-linking and future supersession difficult.

### Taxonomy Extension

The original controlled architecture vocabulary did not contain gfx1151 or an
RDNA 3.5 class. `_taxonomy.yaml` was extended with:

```yaml
arch:
  - gfx1151

arch_class:
  - RDNA3.5

arch_alias:
  strix-halo: gfx1151
  radeon-8060s: gfx1151
```

No new top-level Radmind root was required.

### Relation Graph

The new concepts form a connected evidence graph:

```text
gfx1151 architecture identity
    |
    +--> gfx1151 decode attention
    +--> gfx1151 small-batch MoE
    +--> gfx1151 Gemma4 router fusion
                 |
                 v
model-shape-aware inference methodology
                 |
                 v
FreeToken Qwen/Gemma real-serving benchmark
```

The entries also link to existing Radmind concepts:

```text
three-level-benchmarking
ghost-baseline-trap
graph-capture
triton-kernel-patterns
triton-gemm-tuning
register-allocation
cross-architecture porting
```

Typed frontmatter relations use `depends_on`, `related`,
`validated_against`, and `see_also`. Each relation is mirrored with an
absolute bundle-relative Markdown link in the body.

## Knowledge Entry Details

### 1. GFX1151 Architecture Identity

File:

```text
platforms/_arch/gfx1151.md
```

Purpose:

- Establish the measured target identity.
- Record only locally observed properties.
- Define the boundary between measured gfx1151 facts and unverified gfx1100
  reference material.

Validated observations:

```text
wave size: 32
compute units: 20
L2 cache: 2 MiB
graph-captured FreeToken decode: batches 1, 2, and 4
```

The entry does not claim that all gfx1100 ISA behavior transfers to gfx1151.
No gfx1151-specific NOP, descriptor, WMMA, or LDS hazard was established in
this work.

### 2. Shape-Aware Decode Attention

File:

```text
software/kernels/triton/gfx1151-decode-attention.md
```

Central finding:

> A single gfx1151 attention launch configuration is not suitable for all GQA
> groups and head dimensions.

Validated Gemma full-attention configuration:

```text
query heads: 16
KV heads: 2
GQA group: 8
head dimension: 512
VALID_BLOCK_H=8
BLOCK_N=32
num_warps=8
num_stages=1
```

Validated Gemma sliding-window configuration:

```text
query heads: 16
KV heads: 8
GQA group: 2
head dimension: 256
window: 1024

batch 1:    VALID_BLOCK_H=2, BLOCK_N=32, num_warps=2, num_stages=1
batch >= 2: VALID_BLOCK_H=2, BLOCK_N=16, num_warps=2, num_stages=1
```

Measured event-time examples:

| Workload | Previous | Selected | Improvement |
|----------|----------|----------|-------------|
| Full attention, B1, context 128 | 0.0547 ms | 0.0334 ms | 1.64x |
| Full attention, B1, context 1024 | 0.2150 ms | 0.1178 ms | 1.83x |
| Full attention, B1, context 8192 | 1.9445 ms | 0.9598 ms | 2.03x |
| Full attention, B4, context 8192 | 3.0790 ms | 2.4182 ms | 1.27x |
| SWA, B1, window 1024 | 0.1189 ms | 0.0683 ms | 1.74x |
| SWA, B2, window 1024 | 0.2718 ms | 0.1098 ms | 2.48x |
| SWA, B4, window 1024 | 0.5030 ms | 0.3112 ms | 1.62x |

Rejected assumptions and variants:

- The Qwen-tuned 256-wide policy should not be applied globally.
- Reducing the full-attention head tile duplicated K/V work and did not recover
  enough occupancy.
- Several wide two-warp configurations hit severe runtime cliffs consistent
  with register pressure or spilling.
- Stage 1 cannot be selected in isolation; stage 2 and scratch behavior must be
  included in the timing.

### 3. Small-Batch MoE Crossover Tuning

File:

```text
software/kernels/triton/gfx1151-small-batch-moe.md
```

Central finding:

> The direct decode versus grouped MoE crossover depends on exact model
> geometry and route diversity, not only token count.

Validated Qwen policy:

```text
experts: 256
top-k: 8
hidden size: 2048
intermediate size: 512
activation: SiLU
direct decode for M <= 16
gate/up: BLOCK_SIZE_N=8, BLOCK_SIZE_K=512, num_warps=8
down:    BLOCK_SIZE_N=8, BLOCK_SIZE_K=512, num_warps=8
grouped MoE for M >= 17
```

Validated Gemma policy:

```text
experts: 128
top-k: 8
hidden size: 2816
intermediate size: 704
activation: GELU-tanh
direct decode for M <= 4
gate/up: BLOCK_SIZE_N=8,  BLOCK_SIZE_K=256, num_warps=8
down:    BLOCK_SIZE_N=32, BLOCK_SIZE_K=64,  num_warps=4
grouped MoE for M >= 5
```

Representative graph-replay crossover data:

```text
Qwen M=16: direct 1.870 ms, grouped 2.277 ms
Qwen M=24: direct 2.760 ms, grouped 2.269 ms
Qwen M=32: direct 3.598 ms, grouped 2.267 ms

Gemma M=1: tuned direct 0.423 ms, grouped 0.564 ms
Gemma M=4: tuned direct 1.500 ms, grouped 1.568 ms
Gemma M=8: tuned direct 1.853 ms, grouped 1.751 ms
```

Using the same eight experts for every token made grouped MoE look
unrealistically cheap. The production threshold was selected using routes
spread over a deterministic 32-expert working set.

Gemma also exposed an integration issue: its external router called
`MoELayer.routed_forward()` and bypassed the generic `FusedMoe.forward()`
optimization. The final policy is centralized so both routes use the same
shape-aware decision.

### 4. Graph-Safe Gemma4 Router Fusion

File:

```text
software/kernels/triton/gfx1151-gemma4-router-fusion.md
```

Gemma4 routing contains several individually small operations that are paid in
every MoE layer during decode. On a launch-sensitive integrated GPU, combining
these operations is useful, but only if routing semantics remain identical.

#### Preserve `torch.topk` Tie Semantics

An all-in-one Triton router that also selected the top-k experts was faster in
isolation. It was not promoted because bf16 values frequently contain ties and
the custom selection order did not always match `torch.topk` on HIP. Different
expert IDs can change model output even when the tied logits are numerically
equal.

The validated path therefore keeps:

```python
torch.topk(logits.float(), k)
```

and fuses only the operations after selection:

```text
selected-logit softmax
per-expert scale gather and multiplication
int64 top-k ID conversion to int32
```

This retains PyTorch's backend-specific tie behavior while eliminating
separate softmax, gather/multiply, and conversion launches.

#### Fuse Router RMSNorm and Scaling

The router input previously required RMSNorm followed by learned-vector and
scalar scaling. A single Triton reduction kernel now performs:

```text
fp32 sum-of-squares reduction
unscaled RMS normalization
learned vector multiplication
hidden_size**-0.5 multiplication
bf16 output write
```

The fused operation is contiguous and graph-capturable. It was numerically
tested for token counts 1, 2, 4, and 80.

#### Clone Only for Mutating Backends

The resident MoE backend treats selected expert IDs as read-only. The offload
backend can rewrite expert IDs into cache-slot IDs. The final interface records
this mutation contract and clones IDs only for a backend that can modify them.
Removing the clone unconditionally would corrupt routing under offload.

Measured M=1 HIP event times:

| Operation | Previous | Fused/selected | Result |
|-----------|----------|----------------|--------|
| Router RMSNorm + scale | 0.01750 ms | 0.01083 ms | 1.62x faster |
| Complete safe router | about 0.0229 ms | about 0.0211 ms | about 8% faster |
| Resident top-k ID clone | about 0.0022 ms | removed | one launch/copy removed |

The per-call differences are small, but Gemma4 executes this routing work
across 30 layers for each decode step.

### 5. Model-Shape-Aware Inference Tuning Methodology

File:

```text
practice/methodology/model-shape-aware-inference-tuning.md
```

This entry captures the reusable experimental method rather than a particular
kernel constant. Its central rule is that a microbenchmark result is a
candidate, not production evidence.

Candidates were promoted through this sequence:

```text
sub-kernel -> complete operation/layer -> graph replay ->
dummy server -> real-weight server
```

The method requires recording the exact workload geometry before tuning:

- hidden and intermediate dimensions;
- expert count, top-k, activation, and dtype;
- query and KV head counts, GQA group, and head dimension;
- attention window and tested context lengths;
- eager and captured graph batch sizes;
- actual backend and model-specific dispatch path.

Every materially different sweep used an isolated `TRITON_CACHE_DIR`. This
avoids the ghost-baseline problem, where stale JIT artifacts make a source
change appear ineffective or make an old binary appear to validate a new
configuration.

MoE inputs used deterministic routes distributed over a bounded expert
working set. A repeated-single-expert case was retained as a sensitivity test,
not used as the production crossover workload.

The Qwen study demonstrates why the promotion sequence matters. New gate/up
and down projection configurations won isolated projection measurements, but
lost when both projections, activation, routing, and accumulation were timed
as the complete MoE layer. Those candidates were rejected and the existing
Qwen projection configuration was retained.

### 6. Real-Serving Benchmark Record

File:

```text
software/inference/benchmarking/freetoken-gfx1151-qwen-gemma.md
```

The benchmark entry connects kernel measurements to real-weight serving. Both
models selected resident fused MoE and Triton attention and completed graph
capture for batches `[1, 2, 4]`.

Warm requested-token throughput:

| Model | Batch 1 | Batch 4 aggregate |
|-------|---------|-------------------|
| Qwen3.6-35B-A3B | 20.76-21.45 tok/s | 60.71 tok/s |
| Gemma-4-26B-A4B-it | 21.53-23.69 tok/s | 63.90-63.94 tok/s |

Gemma's earlier batch-4 result was approximately 20.06 aggregate requested
tokens/s. The final approximately 63.9 tokens/s result is roughly 3.2x that
baseline. Its batch-1 baseline was 20.63-21.11 tokens/s, making the complete
optimization set approximately 7-15% faster in that mode.

Qwen had already received its major batch-1 improvement in the preceding
optimization round. This Radmind-guided round did not establish an additional
batch-1 throughput gain. It did correct the larger-batch crossover so grouped
MoE is selected above `M=16` instead of continuing direct decode through
`M=64`.

Long-context validation used approximately 4.8k-token prompts:

```text
Qwen input tokens: 4,818; deterministic response: OK
Gemma input tokens: 4,820; deterministic response: OK
```

The first request at a newly introduced concurrency shape was excluded from
steady-state throughput because it included compilation and warmup. Repeated
warm runs were reported separately. Requested-token throughput was not mixed
with the engine's internal generated-token rate.

## Manifest and Tooling Changes

Radmind's manifest generator originally depended on a hard-coded checkout
location and date. That prevented reliable regeneration from the user's local
clone. `tooling/build_manifest.py` was made location- and date-independent:

```python
ROOT = str(Path(__file__).resolve().parents[1])
TS = datetime.date.today().isoformat()
```

The script continues to:

- parse frontmatter from all concept Markdown files;
- verify required `type` fields;
- collect typed relations;
- check absolute bundle-relative Markdown links;
- rebuild instruction indexes;
- regenerate `MANIFEST.json`;
- fail on malformed entries or dead links;
- report unknown taxonomy tags as advisory warnings.

The generated manifest contained 146 entries. Validation reported:

```text
ERRORS: 0
DEAD LINKS: 0
new gfx1151 IDs present: true
```

There were 491 advisory unknown-tag warnings already present across the
knowledge base. They do not invalidate the six new gfx1151 entries and were
not silently rewritten as part of this scoped work.

## Codex Skill Architecture

The Codex skill turns the Radmind evidence into operational instructions while
keeping the larger knowledge base out of the default prompt context.

### Skill Metadata

`SKILL.md` frontmatter defines:

```yaml
name: gfx1151-inference-optimization
description: >-
  Profile, tune, and validate ROCm/Triton inference kernels on AMD Strix Halo
  gfx1151, especially attention, MoE, routing, graph capture, and real-model
  serving. Use for FreeToken or similar inference workloads on Radeon 8060S;
  do not apply its measured constants to other GPU architectures without
  retuning.
```

The description is deliberately explicit about both triggering conditions and
the architecture boundary. This lets Codex discover the skill for relevant
Strix Halo work without treating the constants as portable GPU defaults.

`agents/openai.yaml` supplies the user-visible metadata:

```yaml
interface:
  display_name: "GFX1151 Inference Optimization"
  short_description: "Tune ROCm inference kernels for Strix Halo"
  default_prompt: >-
    Use $gfx1151-inference-optimization to profile and optimize this inference
    workload on AMD Strix Halo.
```

### Required Workflow

The skill requires an optimizer to:

1. Record hardware, toolchain, and exact model geometry.
2. Trace the actual model call path before editing a kernel.
3. Read the relevant Radmind cluster and honor entry status.
4. Isolate Triton compilation caches.
5. Benchmark exact production shapes and graph batches.
6. Use representative route distributions.
7. Promote only complete-operation or complete-layer wins.
8. Gate optimized dispatch by architecture and supported shape.
9. Validate graph capture, numerical behavior, real weights, concurrency, and
   long context.
10. Document selected and rejected configurations and first-use effects.

### Progressive-Disclosure References

The skill keeps three detailed references outside its concise main workflow:

`references/radmind-cluster.md`:
: Lists the validated gfx1151 entries, supporting cross-links, and evidence
  order. It explicitly prevents copying unverified gfx1100 claims as facts.

`references/benchmark-playbook.md`:
: Defines workload capture, isolated-cache use, HIP event/wall/graph timing,
  sweep construction, dispatch safety, real-server checks, and regression
  commands.

`references/validated-configs.md`:
: Records the exact Qwen and Gemma attention, MoE, router, and serving values.
  It states the toolchain and shape boundaries under which reuse is allowed.

This arrangement keeps the default skill context short. An agent loads exact
constants or benchmark procedures only when the current task needs them.

### Completion Standard

The skill does not consider a kernel optimization complete until:

- correctness tests pass;
- the candidate wins a production-relevant timing level;
- server graph batches capture and replay;
- the exact real model serves a deterministic response;
- warm throughput and long-context behavior are recorded;
- temporary sweep artifacts remain outside the product repository unless they
  are intentionally maintained tools or tests.

## Validation Performed

### Radmind Validation

The Radmind additions were validated at both syntax and graph levels:

1. Frontmatter was parsed for all new entries.
2. YAML list and mapping syntax was checked.
3. Every new relation ID was checked against a manifest concept ID.
4. Every absolute Radmind Markdown link was checked for a target file.
5. `tooling/build_manifest.py` regenerated indexes and `MANIFEST.json`.
6. The generated manifest was checked for all six new concept IDs.

The manifest command is:

```bash
cd /mnt/nas_share/develop/lshen/radmind-main
python tooling/build_manifest.py
```

Expected blocking results for this snapshot:

```text
entries: 146
ERRORS (0)
DEAD LINKS (0)
```

### Skill Validation

The skill was checked with the `skill-creator` validator:

```bash
python /home/lshen/.codex/skills/.system/skill-creator/scripts/quick_validate.py \
  /home/lshen/.codex/skills/gfx1151-inference-optimization
```

Expected result:

```text
Skill is valid!
```

This verifies the skill directory structure and `SKILL.md` metadata. It does
not replace kernel correctness, graph-capture, or serving tests.

### FreeToken Evidence Validation

The underlying implementation evidence recorded in the Radmind benchmark is:

```text
python -m pytest -q tests/kernels tests/engine tests/moe/test_fused_moe.py
330 passed, 18 skipped

uv pip install -e ".[accel]"
success

uv pip check
all installed packages compatible
```

Both model servers captured the requested graphs, served deterministic
requests, completed concurrent decode, and completed long-context requests.

## How to Use the Knowledge and Skill

### Invoke the Skill

For a new optimization task, invoke:

```text
$gfx1151-inference-optimization
```

The agent should then read the Radmind cluster in this order:

1. Root `README.md`, `index.md`, and `MANIFEST.json`.
2. `platforms/_arch/gfx1151.md` for measured architecture facts.
3. The task-specific attention, MoE, or routing entry.
4. `model-shape-aware-inference-tuning.md` and its methodology dependencies.
5. The real-serving benchmark entry.
6. All relevant `depends_on`, `validated_against`, `related`, and `see_also`
   links.

### Conditions for Reusing a Configuration

The recorded constants may be reused as a starting point only when all
material conditions match:

```text
architecture: gfx1151 / Radeon 8060S
toolchain: PyTorch 2.11.0+rocm7.2, HIP 7.2.26015, Triton 3.6.0
dtype: bf16
model geometry: exact recorded dimensions, heads, experts, and top-k
execution: resident FreeToken backend and equivalent graph batches
```

A compiler update, model revision, dtype change, different backend, changed
route distribution, or different tensor dimension requires retesting. On
another AMD architecture, the constants are hypotheses only.

### Adding or Superseding Radmind Entries

When new evidence is available:

1. Put the fact under its root-cause directory.
2. Keep one concept per file.
3. Use controlled taxonomy values and a globally unique `id`.
4. Link code, tests, benchmark output, or disassembly as evidence.
5. Mark unconfirmed observations `experimental` or `unverified`.
6. Use `supersedes` and `superseded_by` instead of silently rewriting an old
   result when the environment or conclusion changes materially.
7. Add typed relations and mirrored body links.
8. Rebuild the manifest and resolve every blocking error and dead link.

### Updating the Skill

When a new validated result changes the workflow or supported constants:

1. Update `SKILL.md` only for broadly reusable instructions.
2. Update `references/validated-configs.md` for measured constants.
3. Update `references/radmind-cluster.md` for new evidence paths.
4. Update `references/benchmark-playbook.md` only when methodology changes.
5. Run `quick_validate.py` again.
6. Re-run the affected FreeToken correctness and real-serving tests before
   describing the result as validated.

## Known Limitations

- `/mnt/nas_share/develop/lshen/radmind-main` is a plain local directory, not a
  Git checkout. The knowledge files and generated manifest exist locally, but
  they could not be committed or pushed from that directory.
- No validated gfx1151-specific NOP insertion rule, LDS hazard, WMMA behavior,
  buffer descriptor quirk, or assembly scheduling rule was established. The
  gfx1100 architecture page remains reference material, not proof.
- The throughput values are regression references for one machine and
  software snapshot, not universal performance guarantees. Clocks, thermals,
  background load, NAS state, prefix caching, and prompt shape can change
  results.
- First use of a new Triton shape or server concurrency can include compile and
  warmup cost. Such runs must remain separate from warm throughput.
- The MoE crossover depends on route diversity. A different router
  distribution or expert cache behavior may move the threshold.
- The optimized dispatch deliberately falls back for unknown dimensions,
  architectures, devices, dtypes, and backends. This is a correctness feature,
  not an incomplete optimization.

## Main Technical Lessons

### Radmind Is an Evidence System

Radmind helped most by structuring evidence, uncertainty, and cross-links. It
did not provide a ready-made gfx1151 launch configuration. Its validated versus
unverified status distinction prevented gfx1100 guidance from being presented
as established Strix Halo behavior.

### Trace Dispatch Before Tuning

An optimized kernel has no effect if the model bypasses its dispatch path.
Gemma's external `routed_forward()` path was the important example: tracing it
explained the batch-4 anomaly and led to a centralized direct/grouped policy.

### Exact Geometry Dominates Generic Rules

Qwen and Gemma use different hidden sizes, intermediate sizes, expert counts,
attention head dimensions, and GQA groups. Their best attention launch and MoE
crossover policies differ even on the same GPU and software stack.

### Route Diversity Is Part of the Workload

A repeated expert ID sequence measures unusually favorable weight reuse.
Production crossover tuning must include a realistic spread of expert IDs,
with repeated routes used only to characterize sensitivity.

### Graph Replay Is a Required Measurement Level

Decode runs under captured graphs. Eager event timing alone does not include
the complete execution mode used by the server. A candidate must survive graph
capture and replay before promotion.

### Correctness Semantics Bound Fusion

The faster all-Triton top-k implementation was rejected because it did not
preserve tie ordering. Fusion stops where observable model semantics would
change. Likewise, the expert-ID clone was removed only from the read-only
resident backend.

### Conservative Fallbacks Make Tuning Deployable

Every specialized policy is gated by architecture and exact shape. Existing
portable behavior remains in place for unsupported cases. This limits the
blast radius of measured, platform-specific optimizations.

## Reproduction Checklist

Use this checklist to reproduce or extend the work:

1. Confirm the device reports `gfx1151`, wave32, and the expected toolchain.
2. Check out FreeTokenHalo commit `76984fa` or record the newer commit used.
3. Install with `uv pip install -e ".[accel]"` and run `uv pip check`.
4. Read the Radmind root documents and validated gfx1151 cluster.
5. Record the target model's exact geometry and trace its real kernel dispatch.
6. Create unique Triton caches for candidate sweeps.
7. Measure numerical correctness before timing.
8. Time HIP events, synchronized wall execution, and graph replay.
9. Use exact attention contexts and realistic MoE route diversity.
10. Reject lower-level wins that lose at the complete layer or operation.
11. Add architecture- and shape-gated dispatch with a portable fallback.
12. Run kernel, engine, MoE, and affected model tests.
13. Capture server graphs for `[1, 2, 4]` or the production batch set.
14. Run deterministic, repeated batch-1, concurrent, and long-context requests.
15. Exclude first-use compilation from warm throughput.
16. Record selected and rejected variants and all environment versions.
17. Add or supersede Radmind entries and rebuild `MANIFEST.json`.
18. Update and revalidate the Codex skill when reusable guidance changes.

## Conclusion

This subsession converted one-machine FreeToken optimization work into a
reusable, evidence-linked system. The Radmind cluster records what was measured,
where it applies, how it was validated, and which related concepts must be read.
The Codex skill turns that record into a repeatable workflow with conservative
architecture and shape boundaries.

The resulting knowledge does not claim that gfx1100 rules automatically apply
to gfx1151. It records validated Strix Halo behavior for the exact FreeToken
Qwen3.6 and Gemma4 workloads, preserves rejected results and correctness
constraints, and provides a disciplined path for future tuning.
