# BatchnormInference Test Plan

> **Draft (ALMIOPEN-2903).** The plan module and the generator exist, and the bundles of every
> level are generated from them; the case counts in §4.1 are the generator's `--report`. No golden
> data exists yet (§5). Engine behaviour was audited on `develop` at `023e6534122`, after
> `HIP_MLOPS_ENGINE` was replaced by `hipkernel:BatchnormInference` (#16796).

This plan lists every feature of batchnorm inference (`BatchnormInferenceAttributes`) that a
complete test sweep must exercise, plain and fused with one pointwise epilogue, and how the sweep
is spread across levels. The sweep describes the problem space and does not derive it from any
engine; each engine's support claims decide which cases it runs. Out of scope: training
(`Batchnorm/`, `BatchnormPointwise/`), the backward chains (`BatchnormBackward/`,
`BatchnormInferencePointwiseBatchnormBackward/`), the VarianceExt node
(`BatchnormInferenceAttributesVarianceExt*`: raw variance plus an epsilon tensor, its own plan),
layer and RMS norm, and data types other than fp32, fp16 and bf16 (the references also accept
fp8 x and y; fp8 is not covered here).

The plan follows [RFC 0022](../../../../projects/hipdnn/docs/rfcs/0022_PerOpTestPlans.md) (Per-Op
Test Plans); [§8](#8-how-the-sweep-was-built) states the method this plan used. See
[the test-plans index](README.md) for the plans and the tier definitions.

The bundles are **generated** from this plan, as the
[convolution forward plan](convolution-fwd.md) does it. Nobody edits them by hand:

```bash
python dnn-providers/integration-tests/reference-data-scripts/generate_batchnorm_inference_bundles.py \
    --bundle-dir dnn-providers/integration-tests/integration-test-bundles --report
```

| Plan item | Where it lives |
|---|---|
| Axes, legality, shape catalog, ceilings, epilogues, value recipes, golden selection, trade-off register | `reference-data-scripts/batchnorm_inference_plan.py` |
| Level rules, graph templates, sweep writer, purpose tags | `reference-data-scripts/generate_batchnorm_inference_bundles.py` (deterministic, idempotent, `--dry-run` and `--report`) |
| Helpers shared with other generators (placeholders, seeds, strides, case identity, sidecar text) | `reference-data-scripts/bundle_generator_common.py` |
| Golden data (§5) | `reference-data-scripts/generate_batchnorm_inference_golden.py` (to be written) |
| Bundles | `integration-test-bundles/<level>/BatchnormInference/{Default,Alignment}` and `BatchnormInferencePointwise/{Default,Residual}`; a directory exists in a level only when the level holds a case of it |
| Checks | `reference-data-scripts/tests/test_generate_batchnorm_inference_bundles.py` (CTest), which also checks that the tables of this plan match the module |

Every sweep case records the plan items it implements (`metadata.plan_items`), its `purpose`
(§4.2) and its size class, as the convolution bundles do. That is the traceability in both
directions: a plan item names its cases with a filter on `plan_items`, and a case names its items.
When two candidates produce the same graph, the generator keeps the one from the lower level (or
the earlier rule) and writes the union of their plan items. The generator fails on a plan item
with no case and on a case item the plan does not declare.

The generator replaced every captured case in `BatchnormInference/Default` and
`BatchnormInferencePointwise/Default`; the captured cases had no purpose or plan items, used fp32
statistics only, and had golden data that cannot be reproduced. §4.6 maps each kind of captured
case to the plan items that now hold its behaviour. `BatchnormFwdInference/` holds the same graph
under other uids and is retired once the golden cases of §5 pass (T8, §4.3).

The features come from the graph API:

- [batchnorm_inference_attributes.fbs](../../../../projects/hipdnn/flatbuffers_sdk/schemas/batchnorm_inference_attributes.fbs), plus `tensor_attributes.fbs`, `pointwise_attributes.fbs`, `data_types.fbs`, `graph.fbs`
- [BatchnormInferenceNode.hpp](../../../../projects/hipdnn/frontend/include/hipdnn_frontend/node/BatchnormInferenceNode.hpp) and [Utilities.hpp](../../../../projects/hipdnn/frontend/include/hipdnn_frontend/node/detail/Utilities.hpp) (`validateChannelOnlyTensorShape`)
- [BatchnormRules.hpp](../../../../projects/hipdnn/test_sdk/include/hipdnn_test_sdk/utilities/reference_rules/BatchnormRules.hpp) (`acceptsBatchnormInference`, the data types both references accept)

## 1. The operation

```text
y[n, c, s...] = scale[c] · (x[n, c, s...] − mean[c]) · inv_variance[c] + bias[c]
```

`inv_variance` is an input, already inverted: `1 / sqrt(variance + epsilon)` is computed outside
the op, so epsilon is not an axis of this plan. The epsilon contract (variance plus epsilon, as
frameworks hand it over) belongs to the VarianceExt bundles and their plan. Every statistic is
supplied, so the op is elementwise per channel: no reduction, no accumulation order. Its risks are
layout and stride handling, channel broadcast, data types and the fused epilogue.

Quantized batchnorm (int8, fp8) and convolution-batchnorm folding are out of scope: no reference
accepts int8, fp8 x and y are outside this plan's data types (§2.3), and folding removes the batchnorm node
(`W' = W · scale · inv_variance`), so there is no node to test.

| Tensor | Dims | Rule |
|---|---|---|
| x | N, C, spatial… | at least 2 dims; the API sets no upper limit |
| y | same as x | shape must equal x when set; dims and strides are inferred from x when not set |
| mean, inv_variance, scale, bias | 1, C, 1… | at least 2 dims; `dims[0] == 1`, `dims[1] == C`, every later dim 1. The frontend does not require the rank to equal x's rank (F12). |

The node has no attributes besides the six tensor uids. The node `compute_data_type` and the graph's
io, intermediate and compute data types are set separately. Unlike training, inference does not
require `N × spatial > 1` (comment in `BatchnormInferenceNode::pre_validate_node`).

| Topology | Bundle | Nodes | uid map |
|---|---|---|---|
| `plain` | `BatchnormInference/Default` | batchnorm inference | Y 0, X 1, bias 2, inv_variance 3, mean 4, scale 5 |
| `aligned` | `BatchnormInference/Alignment` | batchnorm inference; X and Y start past an aligned address and declare that alignment (F10) | as `plain` |
| `fused` | `BatchnormInferencePointwise/Default` | batchnorm inference → one pointwise node: a ReLU variant (`relu_fwd` with `relu_lower_clip`, `relu_upper_clip`, `relu_lower_clip_slope`) or another epilogue (F22) | Y 0 (virtual unless F23), OUT 1, bias 2, inv_variance 3, mean 4, scale 5, X 6 |
| `residual` | `BatchnormInferencePointwise/Residual` | batchnorm inference → add a residual tensor → `relu_fwd` (F22) | Y 0 (virtual), T1 1 (virtual), OUT 2, bias 3, inv_variance 4, mean 5, scale 6, X 7, residual 8 |

The fused template takes the pointwise mode and Y's `virtual` flag from the case
(`attributes.pointwise_op`, `attributes.y_virtual`); the aligned template takes each tensor's
declared `alignment` from the case (`alignment.<uid>`).

**Legality** is declared once, in `batchnorm_inference_plan.legal()`, and copies
`pre_validate_node`: all six tensors set; x at least 2 dims; y shape equal to x; each statistic and
affine tensor at least 2 dims, `dims[0] == 1`, `dims[1] == C`, every later dim 1. The generator
writes an illegal graph only as a probe of a rule that a bundle can reach: the harness
deserializes the graph without the frontend's `validate()` (§2.6), so the engines see it. Today
that is R6 only (F24, per-activation statistics).

## 2. Feature inventory

Each feature lists the values a complete sweep must hit. The **Oracle** column says whether the
verification references can judge the feature today (§6). The **Earliest level** column is the
lowest level that holds a case of the feature (`Q` quick, `PR`, `N` nightly, `F` full; `—` means
the sweep cannot express it yet).

### 2.1 Geometry

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F1 | Rank | 3, 4, 5 (1D, 2D, 3D spatial). Also rank 2 (`[N, C]`, no spatial) and rank 6 (4D spatial): the API accepts both, so either support or a clean rejection must be shown. | ranks 3–5: ready. Ranks 2 and 6: CPU reference only; the GPU reference's plan builder accepts them and the reference then throws `std::invalid_argument` (ranks 3 to 5 only) instead of declining (§6) | Q (3–5), PR (2, 6) |
| F2 | Batch N | 1, 2 (default), odd (3), 4, 8, 32, 64 | ready | PR (quick holds the defaults only) |
| F3 | Channels C | 1, 3, odd prime (13), 15, 17, 18, 31, 33, 45, 63, 65, 96, 256, 2048 | ready | PR (quick holds the defaults only) |
| F4 | Spatial extent | 1 per axis; one axis 1 (16×1, 1×16, 8×1×8); odd (7, 15, 17, 55, 2047); model sizes (7, 28, 56, 112, 512); long 1D (1024, 2048, 1,048,576); a plane above the GPU reference's launch grid (4501²) | ready, except the 4501² plane (X6): the GPU reference cannot launch it (grid Y above 65,535), so the case sets `no_gpu_reference` and runs on the CPU reference (§6) | PR (quick holds the defaults only) |
| F5 | One element per channel | `N × spatial == 1` (`1 × 256 × 1 × 1`): legal for inference, not for training | ready | PR |
| F6 | Output shape | y dims and strides explicit vs inferred. **Inferred outputs are not a bundle case:** the graph JSON loader requires `dims` on every tensor (`hipdnn_flatbuffers_sdk/utilities/json/TensorAttributes.hpp`). They stay a frontend C++ test. | explicit: ready | Q (explicit, tagged on the core cells) |

### 2.2 Memory layout and tensor kind

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F7 | Layout | channels-first and channels-last for each rank: NCL, NLC, NCHW, NHWC, NCDHW, NDHWC | ready | Q |
| F8 | Mixed layouts | x channels-first with y channels-last (the statistic tensors have no layout) | ready | PR |
| F9 | Non-packed strides | on x and y: `np_row` pads the fastest dim by 3 (the rows of channels-first, the channel vector of channels-last); `np_chan` pads the outermost spatial dim by 1 (the channel stride of channels-first, the batch stride of channels-last); `np_batch` pads C by 16, so a channels-first x is a channel slice of a wider tensor. On x only: `np_overlap` gives the two fastest dims strides 2 and 3, so elements overlap. On mean and inv_variance: `np_stats` doubles their strides. | ready (stride-based) | PR |
| F10 | Alignment | x and y placed 1, 2 or 4 bytes past a 256-byte boundary (`start_offsets`), each declaring that alignment (below the default 16), as in the convolution plan (F17 there) | ready (the references read the tensors at aligned addresses) | PR |
| F11 | 64-bit indexing | x with more than 2³¹ elements: X3 (N 1, C 1) and X5 (N 3, C 45, every stride below 2³¹) | X5: both references (grid Y 62,500). X3: CPU reference only; its grid Y is above 65,535, so it sets `no_gpu_reference` (§6) | F |
| F12 | Statistic rank below x rank | `[1, C]` tensors with a rank-4 x: all four, scale and bias only, or mean and inv_variance only. Legal: the frontend checks `dims[0]`, `dims[1]` and the later dims, not the rank. | ready: the GPU reference unit test `AcceptsAffineBroadcast` runs `[1, C]` statistics with a rank-4 x, and the CPU reference reads the statistics at `(0, c)` | PR |

**Tensor kind.** All six tensors are device tensors in every case. A constant or runtime
pass-by-value operand is not covered: the GPU reference declines any pass-by-value operand
(`GpuBatchnormFwdInfPlan.hpp`), and a per-channel tensor is a scalar only when C is 1.

**Alignment.** The `aligned` cases move x and y by `start_offset` bytes off a 256-byte boundary
and declare `alignment` equal to that offset on both (the harness rejects an offset that is not a
multiple of the declared alignment). The offsets are the element size (fp32 4, fp16 and bf16 2) and
one fp16 case at 1 byte, below the element size. The statistics keep the default alignment of 16
and an aligned address. The CPU and GPU references read the tensors at aligned addresses; only the
engine sees the offset copies. See
[file formats](../file-formats.md#tensors-that-start-past-an-aligned-address--start_offsets).

### 2.3 Data types

Both references accept the same data types (`acceptsBatchnormInference` in `BatchnormRules.hpp`):

- x and y: fp32, fp16, bf16 or fp8, chosen independently.
- scale and bias: the same type, fp32, fp16 or bf16.
- mean and inv_variance: the same type, fp32, fp16 or bf16, independent of scale and bias.
- compute: fp32, fp64, fp16 or bf16.

The plan sweeps the combinations below; the rest are probes (F14, F15) or left to the provider
unit tests (F16).

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F13 | IO data type | fp32, fp16, bf16 | ready | Q |
| F14 | Output type | upcast: y fp32 with x fp16 or bf16, fp32 statistics. Downcast (x fp32, y fp16) and cross-type (x fp16, y bf16) as probes. | upcast: ready. Downcast and cross-type: ready (both references) | Q (upcast), PR (probes) |
| F15 | Statistic data type equal to io | fp16 or bf16 for all four statistic tensors; for scale and bias only; for mean and inv_variance only | ready (both references) | PR (probe) |
| F16 | Node compute type | fp16 or bf16 compute, with statistics in the same type. Fp16 or bf16 compute with fp32 statistics is not swept; it is left to the provider unit tests. | ready (both references) | PR |

### 2.4 Values and numerics

The fill recipes of a bundle are `free` (uniform in [lo, hi]) and `fixed` (constant), set per
tensor in `metadata.inputs`. The harness defaults (`FillInputs.cpp`) are x, scale and bias uniform
in [−1, 1], mean in [−0.1, 0.1] and inv_variance in [0.5, 1.5]. The generator writes the fill of
every case explicitly, and changes the defaults in three places:

- **Fp16 outputs stay below 2.** The default fp16 fill narrows bias to [−0.5, 0.5] and
  inv_variance to [0.5, 1.25], so |y| ≤ 1.875. Below 2, one fp16 step is inside the static fp16
  tolerance (atol = rtol = 5e-4) wherever it rounds, so an engine that evaluates the formula in
  another order than the reference cannot fail on a rounding tie. The generator refuses a
  default-fill fp16 case whose bound reaches 2. The F17 regimes with fp16 outputs above 2 (large
  magnitude, tiny variance) use the tolerance override of §6 instead.
- **Every upper clip is reached.** ReLU6 fills x in [−16, 16], so |y| reaches 25. Clamp [0.1, 0.5]
  keeps the default x and draws bias inside the band, so about half the outputs fall between the
  clips and the rest on either side. The other inputs stay random per channel for every output
  type: the fused graph is graded at its loosest node, the pointwise fp16 tolerance (atol = rtol =
  1e-3), which covers one fp16 step at any magnitude, so the fp16 bound above does not apply. The
  generator refuses a case whose fill never reaches its upper clip.
- **Few channels stay live.** A fused case with C 1 or 3 fixes scale 1 and the bias at the middle
  of the clip band (0 without one), so random per-channel parameters cannot clip every output.

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F17 | Value regimes | default; constant (every input fixed, so y is exact); zero scale (y = bias); tiny variance (inv_variance uniform in [100, 1000]); mid variance (inv_variance in [2, 30], x in [−4, 4], the range of trained networks); large magnitude (x uniform in [−a, a], with `a` chosen so that \|y\| reaches about a quarter of the io type's maximum); cancellation (x uniform in [0.99, 1.01], mean fixed at 1). Tiny variance also on the fused graph. | ready | PR |
| F18 | Special values | NaN and ±Inf in x or a statistic must propagate to the right outputs | needs I4 and the `allclose_matching_infinities` validator | — |
| F19 | Determinism | repeated execution gives bitwise-identical output | **C++ test** (I5) | — |

### 2.5 Fusion

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F20 | ReLU variant | plain (all three fields unset); lower clip 0 written explicitly (`relu_lo0`); ReLU6 (upper 6); clamp (lower 0.1, upper 0.5); a non-zero lower clip with no upper clip (`relu_lo0p1`); leaky (slope 0.01); slope 0 written explicitly (`relu_slope0`), which must run as plain ReLU | ready: both references pass all three fields to the ReLU functor | Q |
| F21 | Fused intermediate type | virtual y in fp32 (template default) vs in the io type | ready | PR |
| F22 | Other epilogues | `identity` (a claim); sigmoid, tanh, swish and tanh-approximated GELU (probes); a residual add before the ReLU (probe, `residual` topology) | ready | PR |
| F23 | Batchnorm output also a graph output | the fused graph with y non-virtual, as a skip-connection tap | ready | PR |

### 2.6 Execution

Workspace limits, plan reuse with new pointers, and serialise → deserialise → execute cannot be
expressed as a bundle case. They stay C++ tests until the harness can repeat and compare (I5).
Inferring y dims and strides from x (F6) is frontend behaviour: the harness loads a serialized graph
and never runs the frontend's `validate()` or property inference.

### 2.7 Invalid problems

These are frontend unit tests, not sweep cases. Each must be rejected with `INVALID_VALUE` or
`ATTRIBUTE_NOT_SET`:

- R1 a missing tensor (any of the six)
- R2 x with fewer than 2 dims
- R3 a statistic or affine tensor with fewer than 2 dims, including the bare `[C]` form
- R4 a statistic or affine tensor with `dims[0] != 1`
- R5 a statistic or affine tensor with `dims[1] != C`
- R6 a statistic or affine tensor with a later dim other than 1
- R7 y dims different from x
- R8 a dim of 0 or less
- R9 a negative stride

The bare `[C]` form is the "reduced-rank statistics" case the ticket names. The frontend rejects it
(R3), so it is not a legal graph and not a sweep case, even though `hipkernel:BatchnormInference` accepts `[C]`
scale and bias when x is channels-last (`BatchnormApplicabilityChecks.cpp`; a channels-first x of
rank 3 to 5 needs statistics of rank x or x − 1). See D1 in §4.3.

R6 includes cuDNN's per-activation shape `[1, C, H, W]`. hipDNN supports spatial batchnorm only
([KNOWN_DIVERGENCES.md](../../../../projects/hipdnn/docs/KNOWN_DIVERGENCES.md), ALMIOPEN-3207), and
cuDNN's persistent mode does not apply to inference. A serialized graph reaches the engines
without the frontend check, so the sweep holds one per-activation probe (F24, §4.2), which reports
`unclaimed_support` the day an engine runs it.

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F24 | Per-activation statistics | scale, bias, mean and inv_variance at `[1, C, spatial…]` on S1 2D, fp32 | none: the GPU reference throws `std::invalid_argument` on non-unit spatial dims in the statistics, and the CPU reference reads them at `(0, c)` only | PR (probe) |

## 3. Shape catalog

Batchnorm inference does about five arithmetic operations per element, so the RFC's FLOP ceilings
never bind. The ceilings bound the elements of x; bytes are x plus y in fp32. A timing run replaces
them.

| Level | Per-case ceiling | Shape sets of the level's own cases |
|---|---|---|
| quick | ≤ 64K elements (≤ 0.5 MB) | S |
| PR | ≤ 1M elements (≤ 8 MB) | S, H, M7–M9, M14 |
| nightly | ≤ 8M elements (≤ 64 MB) | S, L, M, H |
| full | none | L, M, X |

The classes are C in {1, 3, 13, 15–65, 96, 256, 2048}, spatial in {1, 7, 15, 17, 55, 56, 112, 512,
2048} and N in {1, 2, 3, 4, 8, 32, 64}. The boundaries are N = 1, one element per channel, tiny
variance, rank 2 and rank 6; the hazards are C either side of 16, 32 and 64, vector widths of 2,
odd spatial extents and non-packed strides.

**Defaults are non-degenerate.** Every S and L default has N, C and every spatial dim above 1. N is
2 rather than 1, so that no default dimension collapses to 1 (RFC 0022 §7); S2, S9 and the
batch-1 model shapes keep the batch-1 cases.

### 3.1 Small (S)

Defaults: N 2, C 16; spatial 64 (1D), 16×16 (2D), 8×8×8 (3D).

| Id | Features | Change from the defaults | Ranks |
|---|---|---|---|
| S1 | core | none | 1D 2D 3D |
| S2 | F2 | N 1 | 1D 2D 3D |
| S3 | F3 | C 1 | 1D 2D 3D |
| S4 | F3 | C 3 | 1D 2D 3D |
| S5 | F3 | C 13 | 1D 2D 3D |
| S6 | F4 odd | spatial 7 per dimension | 1D 2D 3D |
| S7a, S7b | F4 one axis 1 | S7a: 16×1 (2D), 8×1×8 (3D). S7b: 1×16. | S7a 2D 3D; S7b 2D |
| S8 | F4 | spatial 1 per dimension | 1D 2D 3D |
| S9 | F5 | N 1, C 256, spatial 1 per dimension | 1D 2D 3D |

### 3.2 Medium (L)

| Rank | N | C | Spatial |
|---|---|---|---|
| 1D | 8 | 64 | 2048 |
| 2D | 8 | 64 | 56² |
| 3D | 4 | 32 | 8×28² |

L1 has the base size. L4 and L5 set C to 3 and 13; L6 sets odd spatial (2047, 55², 7×27²). Size:
about 0.05–1.6M elements per case.

### 3.3 Model (M)

| Id | Source | N, C, spatial | Elements |
|---|---|---|---|
| M1 | ResNet-50 stem batchnorm | 8, 64, 112² | 6.4M |
| M2 | ResNet-50 stage-1 batchnorm | 8, 256, 56² | 6.4M |
| M3 | ResNet-50 stage-4 batchnorm | 32, 2048, 7² | 3.2M |
| M4 | MobileNetV2 depthwise-block batchnorm | 8, 96, 56² | 2.4M |
| M5 | 3D U-Net batchnorm | 2, 32, 32³ | 2.1M |
| M6 | I3D batchnorm | 2, 64, 8×56² | 3.2M |
| M7 | Conformer convolution-module batchnorm (1D) | 8, 256, 128 | 262K |
| M8 | batch-1 image plane (detection and segmentation) | 1, 16, 112² | 201K |
| M9 | ResNet-50 stage-1 batchnorm at batch 1 | 1, 64, 56² | 201K |
| M10 | ResNet-50 stem batchnorm at batch 1 | 1, 64, 112² | 803K |
| M11 | MobileNetV2 depthwise-block batchnorm at batch 2 | 2, 96, 56² | 602K |
| M12 | segmentation-size plane | 1, 16, 512² | 4.2M |
| M13 | C3D and I3D stem batchnorm at batch 1 | 1, 16, 8×112² | 1.6M |
| M14 | long 1D sequence | 4, 64, 1024 | 262K |

These are published layer sizes chosen by hand; M8 to M14 are the batch sizes inference serves,
which the training-sized M1 to M7 do not. Whether the
[dnn-benchmarking](https://github.com/ROCm/dnn-benchmarking) corpus records batchnorm geometries
that could replace them with a pinned R set, as the convolution plan does, is open.

### 3.4 Hazard (H)

One change from the S defaults. Channel counts either side of the common vector and workgroup
widths, odd spatial extents, and batch sizes that real models use.

| Id | Change |
|---|---|
| H1–H6 | C 15, 17, 31, 33, 63, 65 |
| H7, H8 | spatial 15, 17 per dimension |
| H9 | N 3 |
| H10 | N 64 |
| H11 | C 2048, spatial 1 per dimension (wide channel, nothing else to index) |
| H12 | spatial 14 (1D), 7×2 (2D), 3×2×1 (3D): a plane that only a vector width of 2 divides, channels-first |
| H13 | C 18: a channel vector that only a width of 2 divides, channels-last |

### 3.5 Stress (X)

| Id | Shape | Features |
|---|---|---|
| X1 | M1 at N 32 (25.7M elements) | F2 |
| X2 | M2 at N 32 (25.7M elements), channels-last | F2, F7 |
| X3 | N 1, C 1, 46341² (2,147,488,281 elements > 2³¹); fp16 and bf16 | F11 |
| X4 | 1D, N 1, C 16, 1,048,576 (16.8M elements) | F4 |
| X5 | N 3, C 45, 4000² (2,160,000,000 elements > 2³¹, batch and channel strides below 2³¹); fp16 and bf16 | F11 |
| X6 | N 1, C 2, 4501² (40.5M elements), fp32: a plane above the GPU reference's launch grid | F4 |

## 4. Building the sweep

### 4.1 Level contents

- **Core axes:** rank (3) × layout (2) × io data type (3) = 18 cells, fp32 statistics.
- **Feature axes:** everything in §2 that is not core.

| Rule | Meaning |
|---|---|
| Core cover | The PR gate (quick and PR together) holds every core cell on S1 for `plain` and for `fused` with plain ReLU (36 cells). Quick holds the fp32 cells and the quick golden cases (D3). |
| One feature at a time | Each S and L shape changes one feature from the defaults, so a failure points at that feature. Each probe changes one property: the statistic type of one tensor group, one stride kind, one output type. |
| Size grows with level | Each level has a size ceiling (§3). PR proves a feature works; nightly retests layout, data type, channel count, spatial extent, upcast and the ReLU variants at L and M, and the other features at S (T2–T4, T11). |
| Pair cover | The level rules loop over rank, layout and data type and rotate the other values by position (`PAIRS[(i + offset) % 6]` over the six layout × data type pairs, `UPAIRS[…]` over the four upcast pairs, `CLAIM_ACTS[…]` over the four claimed ReLU variants). By the end of nightly every S shape has every pair of its rank, every upcast pair, and every claimed ReLU variant. |
| Full | Complete products only where two features plausibly interact: ReLU variant × L × every pair, M × every pair. §4.3 lists what is deliberately not run. |
| Probes | Every unsupported feature and awkward combination has a probe (§4.2). PR and nightly hold rejection probes; quick holds none (D3). |
| Regressions | Escaped bugs are pinned as `regression` cases in the lowest affordable level, written as generator rules after the rotated cases so they move no other case id (§4.2). |
| Concrete graphs | Each level runs checked-in graphs only. The generator is deterministic; random sampling belongs to the exhaustive tool (§7). |
| Unsupported stays in | A feature that no engine supports today is still in the sweep. It is unclaimed and skipped, and it shows up as `unclaimed_support` once an engine adds it. |

Each level answers one question (RFC 0022 §8.2). A case sits in the lowest level that holds its
graph; the levels cascade through each provider's tier YAML. TheRock runs PR CI on `standard/`
(quick and PR) and the nightly on `comprehensive/`; no CI lane runs `full/` today.

| Feature group | quick — what catches gross breakage? | PR — what must every PR test? | nightly — wider per engine | full — wider sweeps |
|---|---|---|---|---|
| Shape size | ≤ 64K elements | ≤ 1M | ≤ 8M | unbounded |
| Plain core (18) | S1 fp32 × rank × layout | S1 × every other cell; every other S shape × rank once, pair rotated | every S shape × every pair of its rank | — |
| F14 output type | — | upcast: S1 × rank (fp16 channels-first, bf16 channels-last), S4, S6, S9 × rank, upcast pair rotated; downcast and cross-type probes (2D) | every S shape × every upcast pair | L × every upcast pair |
| L | — | — | L1, L4–L6 × every pair | (upcast pairs above) |
| H hazards | — | each H once (2D), pair rotated; H12 and H13 × rank, data type rotated | each H × every pair (2D); 1D and 3D × 2 pairs | — |
| Model (M) | — | M7 × 2 pairs; M8 × layout × (fp32, fp16), plain and fused; M9 fp16 × layout; M14 (fp32 channels-first, bf16 channels-last) | M1–M6 × 2 pairs; M7 × every pair; M10 × every pair, plain and fused; M11 fused; M12 × 2 | M1–M7 × every pair; M13 × 3 |
| Stress (X) | — | — | — | X1, X2, X4 × 3 data types; X3 and X5 fp16 and bf16; X6 fp32 |
| F17 values | default | constant × rank; zero scale (2D); tiny variance (2D) × data type; mid variance (2D channels-last, fp32 and bf16); fused tiny variance (fp32, bf16) | tiny variance and large magnitude × rank × data type; mid variance × rank (fp32, bf16); cancellation (2D) × data type | — |
| Rejection probes (`plain`) | — | F15 × rank × 2, and each tensor group alone (2D); F16 fp16 and bf16 (2D); F9 `np_row` and `np_chan` × rank, `np_batch` (fp32, fp16), `np_overlap`; F8 × rank; F1 rank 2 × 3 data types and rank 6; F12 three forms; F24 | F15 and F16 × rank × layout × (fp16, bf16); F9 and F8 × rank × data type; F9 `np_stats` (fp32, fp16) | — |
| F10 alignment (`aligned`) | — | S1 2D channels-first × data type at the element size; fp16 at 1 byte | S1 channels-last × rank × data type at the element size | — |
| Fused core (18) | — (plain ReLU on S1 in the quick golden cases) | S1 × every cell, plain ReLU | — | — |
| F20 claimed clips (`relu_lo0`, ReLU6, clamp) | ReLU6 and clamp in the quick golden cases | each clip once per rank, pair rotated; each clip × every core cell; `relu_slope0` (2D, fp32 and fp16, regression) | every S shape × every pair, ReLU variant rotated | L × every pair × every claimed variant; X1 fp16 × every claimed variant |
| Fused shapes and upcast | — | S1 upcast × rank; each claimed clip × every upcast pair, rank rotated (12); S4, S6, S9 × rank, variant rotated | L1 × every pair; L1 upcast × rank × upcast pair, variant rotated; L4–L6 once; M1, M2, M5 × 2 pairs; M3 ReLU and M4 ReLU6 upcast × 2 | M1, M2 upcast × 2 |
| F22, F23 and fused probes | — | `identity` (2D) × data type; sigmoid, tanh, swish, GELU, residual (2D fp32); leaky, `relu_lo0p1` × rank; F21 fp16 and bf16; F15 fused; F23 (2D fp32) | `identity` × rank × 2 pairs; leaky × every core cell; `relu_lo0p1` × rank × data type | — |
| Regressions | — | #14363 (`relu_slope0`, fp32 and fp16); #16803 (S5 clamp then `relu_lo0p1`) | — | — |
| Golden (§5) | G1–G4, G7–G9, G11 | G5, G6, G10, G12, G13, G15 | G14 | — |

Cases generated (own level / cumulative), from the generator's `--report`:

| Level | Plain | Fused | Residual | Aligned | Own | Cumulative | Claim | Probe | Regression |
|---|---|---|---|---|---|---|---|---|---|
| quick | 9 | 3 | 0 | 0 | **12** | 12 | 12 | 0 | 0 |
| PR | 121 | 120 | 1 | 4 | **246** | 258 | 192 | 50 | 4 |
| nightly | 475 | 217 | 0 | 9 | **701** | 959 | 647 | 54 | 0 |
| full | 89 | 275 | 0 | 0 | **364** | 1,323 | 364 | 0 | 0 |

By size class: quick S 12. PR S 213, H 19, M 14. Nightly S 442, L 105, H 113, M 41. Full L 315,
M 31, X 18. The rules build 194 more candidates that repeat a graph of a lower level or an earlier
rule; their plan items are merged into that case. The captured sweeps held 462 cases in the two
Default directories. Budgets from RFC 0022 §8.2 apply to the suite, not this op alone; §4.5 has the
measured run.

**Files.**

- **Topology:** `{level}/BatchnormInference/{Default,Alignment}/graph.template.json` and `{level}/BatchnormInferencePointwise/{Default,Residual}/graph.template.json`, written by the generator. The Default templates keep the captured templates' names and uids; the batchnorm node's `compute_data_type` is the placeholder `attributes.bn_compute` (F16).
- **Cases, purpose, plan items:** `sweep.json` per level, written by the generator. The aligned cases use metadata `format_version` 2 for `start_offsets`.
- **Golden:** `golden/{case-id}/tensors.dvc`, written by the golden generator.
- **Claims:** `support.json`, harvested from runs, never hand-written. The generator keeps a claim of a claim or regression case for as long as its case id exists in the sweep, in any level, so regenerating never erases a harvest.
- **Tolerances and skips:** [MIOPEN_ENGINE.toml](../../../miopen-provider/config/MIOPEN_ENGINE.toml) and [hipkernel_BatchnormInference.toml](../../../hip-kernel-provider/config/hipkernel_BatchnormInference.toml), only from observed error. One override in each names `BatchnormInference` cases: the fp16 large-magnitude and tiny-variance cases (§6).
- **Lanes:** [test_categories_integration.yaml](../../../miopen-provider/test_categories_integration.yaml) and [hipkernel_BatchnormInference_test_categories_integration.yaml](../../../hip-kernel-provider/hipkernel_BatchnormInference_test_categories_integration.yaml) select every directory of both operations by suite name (`<level>_BatchnormInference_*.*`, `<level>_BatchnormInferencePointwise_*.*`), so `Alignment` and `Residual` need no edit. No case id pins today.
- **CMake:** `dnn-providers/miopen-provider/CMakeLists.txt` sets `BENCHMARK_REFERENCE_SMOKE_FILTER "quick_BatchnormFwdInference_Inference.*"`; it moves to the new quick ids when `BatchnormFwdInference/` is retired.

**Case ids.** The scheme is
`<shape>_<rank>d[_i<spatial>]_n<N>c<C>_<dtype>[_p[a|s]<dtype>][_y<dtype>][_c<dtype>]_<layout>[_<stride>][_npstat][_<stats>][_al<k>][_<epilogue>][_tap][_v<dtype>][_<value>]`:

- `<shape>` is the S, L, M, H or X id of the case (`s1`, `l4`, `m7`, `h10`, `x3`); the full list of plan items is in `metadata.plan_items`.
- `<rank>d` counts the spatial dims: `0d` is the `[N, C]` probe (rank 2, no `_i` token) and `4d` the rank-6 probe.
- `_p` names a statistic type different from fp32 (F15): `_pa` for scale and bias only, `_ps` for mean and inv_variance only. `_y` names a y type different from x (F14), `_c` a node compute type different from fp32 (F16).
- The layout is `cf` or `cl`, or `xcfycl` for F8. `_nprow`, `_npchan`, `_npbatch` and `_npoverlap` name the F9 strides of x and y, `_npstat` those of mean and inv_variance. `_stat2d`, `_aff2d` and `_mv2d` name the `[1, C]` forms of F12, `_statact` the per-activation statistics of F24. `_al<k>` names the alignment and start offset of F10.
- The fused graph adds its epilogue (`relu`, `relu_lo0`, `relu6`, `clamp`, `relu_slope0`, `relu_lo0p1`, `leaky`, `identity`, `sigmoid`, `tanh`, `swish`, `gelu_tanh`), `_tap` for a non-virtual y (F23) and `_v<dtype>` for an io-type intermediate (F21). The residual graph adds `addrelu`.
- The value regime of F17 is `const`, `zscale`, `tinyvar`, `midvar`, `large` or `cancel`.

Ids are lowercase, as the bundle verifier requires, and an id that collides inside one sweep gets a
`_<hash6>` suffix (none does today). Input seeds come from the id, so an id's data does not change
between runs. Every captured case id is retired; §4.6 records which plan items now hold their
behaviour. Engine TOML entries name the fp16 regimes by pattern (§6); a generator change that
renames ids updates any filter that names them in the same pull request.

### 4.2 Probes and regressions

| Purpose | Expected outcome | Claims |
|---|---|---|
| `claim` | A claiming engine accepts and is correct. | `--write-support-claims` records them. |
| `probe` | A decline, which the harness reports as a skip, or a correct accept. A probe has no verdict until an engine accepts it. | Excluded from claims: the generator drops any claim of a probe from `support.json`. The harvester has no purpose filter yet (I2, as for the convolution plan). |
| `regression` | Same as the original bug case. | Same as a claim. |
| `expected_rejection` | — | None: every rejection for this op is a frontend rule (§2.7, D1). |

A case is a **probe** when it has at least one of these features. The generator writes the reasons
into `metadata.notes`:

| Probe class | Items |
|---|---|
| Unsupported feature | F1 rank 2 and rank 6; F14 downcast and cross-type; F15 statistics in the io type; F16 fp16 or bf16 compute; F20 leaky; F22 sigmoid, tanh, swish, GELU and the residual add; F24 per-activation statistics |
| Awkward combination | F8 mixed layouts; F9 non-packed strides; F10 alignment below 16; F12 statistic rank below x rank; F21 io-type intermediate; F23 non-virtual batchnorm output |

- **claim:** ranks 3–5, both layouts, fp32, fp16 and bf16, upcast, the S, L, M and H shapes, X1 to X6, every value regime of F17, plain ReLU, `relu_lo0`, ReLU6, clamp, `relu_lo0p1` (`hipkernel:BatchnormInference` runs it), the `identity` epilogue (`hipkernel:BatchnormInference` accepts it, `ApplicabilityChecks.cpp`), and the golden cases. Hazard shapes are claims here, not probes as in the convolution plan (D2).
- **regression:** the bug cases below. A new escaped bug is added as a generator rule in the lowest affordable level, after the rotated cases, with its issue in `metadata.notes`; never by editing a bundle.

| Issue | Cases | Level |
|---|---|---|
| #14363: an explicit `relu_lower_clip_slope` of 0 must run as plain ReLU | `s1_2d_i16x16_n2c16_{fp32,fp16}_cf_relu_slope0` | PR |
| #16803: MIOpen's fused batchnorm invoker cache ignores the clip values, so a lower-clip-only ReLU after a clamp reuses the clamp | `s5_2d_i16x16_n2c13_fp32_cf_clamp`, then `s5_2d_i16x16_n2c13_fp32_cf_relu_lo0p1`, adjacent in the sweep | PR |

The #16803 pair reproduces the bug only when both cases run in one process, in order. TheRock
shards the provider test jobs case by case (`GTEST_TOTAL_SHARDS`), so adjacent cases run on
different shards and the pair holds only in an unsharded run. While MIOpen declines the
lower-clip-only case (`REJECT_IF_WORKAROUND_ISSUE_16803`) nothing depends on it. A provider test
that runs both graphs on one handle must replace it before that workaround is removed.

When an engine adds a probe feature, the run reports `unclaimed_support`; the plan then moves those
cases to `claim` and the generator is edited, not the bundles.

**From plan to engine.** No engine is named in the plan. What the engines accept, read from
source and confirmed by the gfx1030 run (§4.5), is an input to the claim harvest only:

- The batchnorm engine of the hip kernel provider is `hipkernel:BatchnormInference`, the kernel ingestor's engine that replaced `HIP_MLOPS_ENGINE` (#16796) and runs the same kernels.
- Both engines require packed tensors with one layout, fp32 statistics and affine tensors, fp32 intermediates, a virtual batchnorm output, and mean and inv_variance of the full derived shape `[1, C, 1, …]` (`getDerivedShape`), so both decline F9, F10 as written, F12, F23 and F24; both decline leaky and the non-ReLU epilogues other than `identity`. MIOpen runs a lower-clip-only ReLU as CLAMP elsewhere since #16513, but declines it after a batchnorm until ROCm/rocm-libraries#16803 is fixed (`REJECT_IF_WORKAROUND_ISSUE_16803`). `hipkernel:BatchnormInference` runs it as `CLAMP(lower_clip, FLT_MAX)` since #17043 (`Utils.cpp`).
- MIOpen also requires x and y in the same type (no upcast), every tensor of the same rank as x, and ranks 3 to 5 in every graph (`validateDimensionCount`), so it declines F1 and F12 whatever the probes hold. Its `N × spatial > 1` check (`validateSpatialDimensions`) runs for training only. It declines the `identity` epilogue.
- On a slope of exactly 0, MIOpen treats it as no leaky ramp (`MiopenUtils.hpp`); `hipkernel:BatchnormInference` declines any graph whose slope is set (`checkNormalizationActivationModeSupported`, `ApplicabilityChecks.cpp`).

Those limits show up as skips and harvested claims, not as plan edits.

### 4.3 Products deliberately not run

| Id | Product not run | Cases it would add | Why it adds little | Covered instead by | Add it back when |
|---|---|---|---|---|---|
| T1 | Every claimed ReLU variant × every S and M shape × every pair | ~700 | The epilogue is applied element by element to y. It depends on the data type, the layout and the fusion path, not on the shape. | Every variant × every core cell (PR); variant rotated over every S shape × every pair (nightly); L × every pair × every variant (full). | A defect needs a variant together with a specific shape. |
| T2 | Upcast × every S shape before nightly | ~50 | Upcast changes the output type, which every rank and layout shows. | S1 × rank, S4, S6, S9 (PR), every S shape × every upcast pair (nightly). | An upcast defect depends on a shape class. |
| T3 | F15 and F16 × every S shape | ~200 | No engine accepts them; each case repeats one decline. | S1 × rank × layout × (fp16, bf16) in nightly. | An engine claims the type: then run it × core × S shapes. |
| T4 | F8 and F9 × every S shape | ~225 | Layout and stride handling is per tensor, not per shape. No engine accepts them. | S1 × rank × data type in nightly. | An engine accepts them, or a stride defect depends on a shape. |
| T5 | Leaky × every S, L and M shape | ~260 | Both engines decline any non-zero slope; each case repeats one decline. | Leaky × every core cell (nightly) and once per rank in PR. | An engine executes leaky: the references already model the slope. |
| T6 | H × every pair in 1D and 3D | 104 | Hazards act on N, C and the spatial extent; layout and data type multiply runs, not hazard coverage. | 2D × every pair; 1D and 3D × 2 pairs (nightly). | A hazard is found that depends on rank. |
| T7 | Any 3-way product beyond variant × layout × data type | not counted | Pairwise cover catches most interaction faults at a fraction of the cases. | Pairwise (§4.1). | A 3-way fault is found. Add that triple. |
| T8 | A separate `BatchnormFwdInference` sweep | 11 sweep cases and 6 single-graph bundles today | Same graph as `BatchnormInference/Default` under different uids. | The golden cases of §5, on the generated sweep. | Reviewers want a twin directory. |
| T9 | Every F22 epilogue × every S shape × every pair | not counted | No engine runs an epilogue other than the ReLU family and `identity`; each other case repeats one decline. | `identity` × data type (PR) and × rank × 2 pairs (nightly); one probe of each other epilogue (PR). | An engine fuses another epilogue: cross it with the core cells. |
| T10 | The captured full-tier clip products of `full/BatchnormInferencePointwise` (135 cases) | retired | They mostly repeat one check. | Pair cover by nightly and variant × L in full. | A clip regression escapes nightly. |
| T11 | F17 value regimes at L and M | not counted | Values act element by element; a larger tensor adds nothing a value regime at S misses. | Every regime at S × rank × data type (PR, nightly). | A value defect depends on size. |

The register records products the level rules never build; no step removes a case after ids are
assigned. The case counts in the table are estimates, except T6 (13 H shapes × 2 ranks × 4 pairs).

**Deviations from RFC 0022.**

| Id | RFC rule | This plan | Why |
|---|---|---|---|
| D1 | §6: each rejection an engine can see is an `expected_rejection` bundle | The invalid problems of §2.7 are frontend unit tests. The harness never calls the frontend's `validate()`, so an engine that accepts an illegal graph (for example `hipkernel:BatchnormInference`, which accepts bare `[C]` scale and bias with a channels-last x of rank 3 to 5) is not caught by a bundle. | Same gap as the convolution plan's D1 (ALMIOPEN-3232). |
| D2 | §9 (as applied by the convolution plan): hazard shapes are probes | H shapes, S8, S9 and X1 to X6 are claims. | The op is elementwise: an engine that accepts the op is expected to run any legal shape. |
| D3 | §8.1: quick executes every core cell | Quick holds the six fp32 core cells and the quick golden cases (12 cases); the PR level holds every core cell, plain and fused, and the PR gate runs quick and PR together. Quick has no probes. | The captured quick level held 27 cases; executing all 36 core cells there doubled it. Every pull request still runs every core cell. The `ffm-quick` lanes of both providers select quick alone, so FFM runs 12 cases where it ran 27 and no longer runs the fused 3D cells, the plain fp16 and bf16 3D cells or a fused upcast case; the PR gate still runs them on hardware. The `--graph-capture` lane of `hipkernel:BatchnormInference` also selects quick alone (`quick_BatchnormInference_Default.*` in `GRAPH_CAPTURE_test_categories_integration.yaml` and `HKP_GRAPH_CAPTURE_GTEST_FILTER` in `src/CMakeLists.txt`; `test_mlops_bundle_filters.py` keeps it on `quick_*`). It replayed 10 C=3 cases and now replays 9 C=16 S1 cases: it gains the fp32 core cells, and loses the `vector_size` 1 kernel (C=3), the 1D, 3D, bf16 and channels-last upcast cases, and the 3D fp16 and bf16 cells. Those still run without capture at the PR level. |

### 4.4 Cost

| Estimate | Value |
|---|---|
| Elements per case | quick ≤ 16K; PR ≤ 262K (M7, M14, H10); nightly ≤ 6.4M (M1, M2); full ≤ 40.5M (X6), plus X3 and X5 at about 2.1G |
| Oracle | GPU reference first. The CPU reference is parallel but costs seconds on M and X shapes. X3 and X6 exceed the GPU reference's launch grid, so they set `no_gpu_reference` and run on the CPU reference until the grid-stride fix (§6). |
| Compile | Paid once per distinct graph (shape, layout, data types, topology) on a cold cache by `hipkernel:BatchnormInference`; measured per level on gfx1030 only (§4.5). |
| Device memory | X3's x and y are about 8.6 GB in fp16, X5's about 8.6 GB. The generator sets `minimum_vram_mb` to twice the tensor bytes on every case whose tensors exceed 1 GiB, as the convolution generator does, so both skip on 16 GB cards. On a GPU that shares system memory (gfx1151) the guard does not skip them. |

### 4.5 Measured run

One run of every level on gfx1030 (Linux, 16 GB), both engines, levels in order, on `develop` at
`023e6534122` with this plan's bundles and the engine TOMLs of this change. Seconds are the gtest
total for the level's directories, with warm kernel caches.

| Level | Cases | MIOPEN_ENGINE ran / skipped | s | hipkernel:BatchnormInference ran / skipped | s |
|---|---|---|---|---|---|
| quick | 12 | 11 / 1 | 0 | 12 / 0 | 1 |
| PR | 246 | 160 / 86 | 3 | 194 / 52 | 11 |
| nightly | 701 | 527 / 174 | 3 | 647 / 54 | 29 |
| full | 364 | 308 / 56 | 2 | 360 / 4 | 11 |

- No case failed. Every case except X3 and X5 runs on at least one engine exactly when its purpose
  is `claim` or `regression`: 1,004 run on both, 209 on `hipkernel:BatchnormInference` only (the
  upcast, `identity` and `relu_lo0p1` cases MIOpen declines), 2 on MIOpen only (the `relu_slope0`
  regression cases the hip kernel engine declined at that commit), and the 104 probes on neither.
  Since #16654 the hip kernel engine accepts a zero slope; its claims for the two `relu_slope0`
  cases come with the next harvest.
- X3 and X5 (both data types) skip on this card: their `minimum_vram_mb` is above the 16,368 MB the
  device reports.
- The hip kernel engine compiles once per distinct graph, so a cold level costs seconds and a warm
  one milliseconds per case.

### 4.6 Captured cases retired

The generator replaced the 462 captured cases of the two Default directories (quick 27, standard
195, comprehensive 45, full 195). All used fp32 statistics, the 18 shapes below, and ids of the
form `<dims>_<dtype>_<layout>[_<clips>][_upcast]`. What each kind of captured case tested, and
where the plan holds it now:

| Captured cases | Count | Now held by |
|---|---|---|
| Plain batchnorm, every rank × layout × fp32, fp16, bf16 | 108 | Core cells on S1 in the PR gate (F1, F7, F13); every S shape × every pair by nightly |
| Plain upcast, fp16 and bf16 to fp32 | 72 | F14: S1 × rank, S4, S6, S9 in PR, every S shape × every upcast pair in nightly, L × every upcast pair in full |
| Fused, plain ReLU or lower clip 0 written explicitly | 96 | Fused core cells in PR (plain ReLU); `relu_lo0` from PR |
| Fused upcast, plain ReLU | 64 | S1 upcast × rank in PR; L1, M1–M4 upcast in nightly and full |
| Fused ReLU6 and clamp (0.1, 0.5) | 48 | F20 claimed clips from quick; each clip × every core cell in PR; L × every pair × every claimed variant in full |
| Fused ReLU6 and clamp with upcast | 32 | Each claimed clip × every upcast pair in PR |
| Fused leaky (slope 0.01), with and without upcast | 40 | F20 leaky probes: PR, nightly × every core cell (T5) |
| Fused lower clip 0.1 with no upper clip (added by #16513) | 2 | F20 `relu_lo0p1` cases from PR, claims (§4.2), and the #16803 regression pair |

| Captured shape (N, C, spatial) | Now held by |
|---|---|
| 4×3×1, 2×3×1×1, 2×3×3×1×1 | S4 (C 3) and S8 (spatial 1 per dimension) |
| 32×3×1×14, 32×3×14×1 | S7a and S7b (one spatial axis 1), H12 (plane % 4 == 2) |
| 32×1×14×14 | S3 (C 1) |
| 1×3×14×14, 1×3×224 | S2 (N 1) and S4 (C 3) |
| 1×256×1×1 | S9 (one element per channel) |
| 2×16×512, 1×64×1024, 8×32×2048, 16×128×512 | L1 1D (8×64×2048), M7 (8×256×128) and M14 (4×64×1024); L6 for an odd 1D extent |
| 16×3×8×14×14 | L4 3D (C 3) |
| 5×256×14×14, 5×256×4×14×14 | M2 (C 256), M5 and M6 (3D model layers), H9 (odd batch) |
| 1×16×112×112, 1×16×8×112×112 | M8 and M13 exactly; M1 and M6, X1 |

The captured full tier crossed every clip with four large shapes and every pair (135 fused cases);
T10 retires that product. The captured shapes kept N or C at 1 or 3 in most cases, so no default
dimension exercised N, C and spatial above 1 at once (RFC 0022 §7); the S and L defaults do.

**Support claims of the captured ids.** The captured claims went with their ids. The generated ids
are claimed per engine and target from the runs listed in the pull request, claim and regression
cases only. Every target the captured sidecars claimed is claimed again, except three with no test
runner in TheRock: 924 captured cells (482 in quick and PR). On those targets an engine that
declines a case skips it instead of failing with `CLAIM_BROKEN`, and a case that runs and computes
wrongly still fails:

| Target | Engine | Captured cells | Why unclaimed | Decision |
|---|---|---|---|---|
| Windows gfx1030 | MIOpen | 252 | No Windows gfx103X test runner: TheRock builds the family and skips its tests | Accepted gap until a Windows gfx103X runner exists |
| Linux gfx1150 | both | 252 and 420 | No gfx1150 test runner: TheRock skips its tests | Accepted gap until a gfx1150 runner exists |

Some claimed targets hold fewer cells than their engine runs, because the jobs that would have
reached the remaining cases stopped first. A missing cell is unenforced, not unsupported:

| Target | Engine | Cells per level (quick / PR / nightly / full) | Why partial |
|---|---|---|---|
| Linux gfx90a, gfx942, gfx950 | MIOpen | 11 / 160 / 527 / 161 | One full-level MIOpen shard stopped on a convolution memory fault before the batchnorm suites |
| Linux gfx1100 | `hipkernel:BatchnormInference` | 5 / 47 / 162 / 90 | The gfx110X pool is mostly gfx1101; one hip kernel shard (a quarter of the cases) ran on a gfx1100 runner, with the same outcomes as gfx1101 |
| Linux gfx1151 | MIOpen | 11 / 160 / 527 / 0 | The full-level shards aborted in a convolution case before the batchnorm suites |
| Linux gfx1200 | MIOpen | 11 / 160 / 351 / 301 | Shards stopped before the remaining batchnorm cases |
| Linux gfx1200, gfx1201 | `hipkernel:BatchnormInference` | 12 / 112 / 335 / 200 and 12 / 181 / 585 / 217 | Shards hang or time out before the batchnorm suites |
| Windows gfx1151 | both | MIOpen 11 / 160 / 527 / 0; hip kernel 6 / 96 / 323 / 0 | No full-level job reached the batchnorm suites; three of four hip kernel shards hit the 30-minute job limit |
| Windows gfx1200, gfx1201 | both | split between the two | The shards run on either GPU, so each case is claimed on the one that ran it; a MIOpen shard failed on a runner that also exposes an integrated gfx1036 GPU |

Every other target holds every case its engine runs there. On 16 GB cards (gfx1030, gfx1201) X3
and X5 skip through `minimum_vram_mb`, and X6 is unclaimed on gfx1201 (§6). gfx1170 is not
claimed: its cases run and pass at the quick level, but `GPUS` in
`scripts/support_features/feature_matrix.py` does not list the arch yet, and the support overview
refuses a claim on an arch it does not know. Its claims follow once the arch is added there.

## 5. Golden reference

Policy: baseline, not exhaustive. Golden cases are chosen by the criteria in
[RFC 0022 §12.2](../../../../projects/hipdnn/docs/rfcs/0022_PerOpTestPlans.md#122-policy-and-selection-criteria).
Each one is generated by PyTorch and fits the 2 MiB per-case budget with finite values. **G-A
covers every rank × layout family once with a rotating data type, so each data type appears twice,
and each fused form once.** Each golden case is also an ordinary claim case, so no level that runs
without `dvc pull` loses coverage.

| Id | Graph | Bundle | Case | Criterion | Level |
|---|---|---|---|---|---|
| G1 | 1D NCL fp32, S1 | `BatchnormInference/Default` | `s1_1d_i64_n2c16_fp32_cf` | G-A baseline | quick |
| G2 | 1D NLC fp16, S1 | `BatchnormInference/Default` | `s1_1d_i64_n2c16_fp16_cl` | G-A baseline | quick |
| G3 | 2D NCHW bf16, S1 | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_bf16_cf` | G-A baseline | quick |
| G4 | 2D NHWC fp32, S1 | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_fp32_cl` | G-A baseline | quick |
| G5 | 3D NCDHW fp16, S1 | `BatchnormInference/Default` | `s1_3d_i8x8x8_n2c16_fp16_cf` | G-A baseline | PR |
| G6 | 3D NDHWC bf16, S1 | `BatchnormInference/Default` | `s1_3d_i8x8x8_n2c16_bf16_cl` | G-A baseline | PR |
| G7 | → ReLU, 2D NCHW fp32, S1 | `BatchnormInferencePointwise/Default` | `s1_2d_i16x16_n2c16_fp32_cf_relu` | G-A fused baseline | quick |
| G8 | → ReLU6, 2D NHWC fp16, S1 | `BatchnormInferencePointwise/Default` | `s1_2d_i16x16_n2c16_fp16_cl_relu6` | G-C upper-clip semantics (the exact fp16 fill reaches the clip) | quick |
| G9 | → clamp, 1D NCL bf16, S1 | `BatchnormInferencePointwise/Default` | `s1_1d_i64_n2c16_bf16_cf_clamp` | G-C lower and upper clip semantics | quick |
| G10 | → ReLU with slope 0, 2D NCHW fp32, S1 | `BatchnormInferencePointwise/Default` | `s1_2d_i16x16_n2c16_fp32_cf_relu_slope0` | G-C: an explicit zero slope is plain ReLU (#14363) | PR |
| G11 | upcast fp16 → fp32, 2D NCHW, S1 | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_fp16_yfp32_cf` | G-B: the upcast signatures have no independent check | quick |
| G12 | 2D NHWC bf16, S9 (`1 × 256 × 1 × 1`) | `BatchnormInference/Default` | `s9_2d_i1x1_n1c256_bf16_cl` | G-C: one element per channel | PR |
| G13 | 2D NCHW fp16, S1, tiny variance | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_fp16_cf_tinyvar` | G-D: large inv_variance | PR |
| G14 | 2D NHWC bf16, S1, large magnitude | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_bf16_cl_large` | G-D: outputs near the type's range | nightly |
| G15 | 1D NCL fp16, M7 (Conformer; 1.0 MiB) | `BatchnormInference/Default` | `m7_1d_i128_n8c256_fp16_cf` | G-F production anchor | PR |

Fifteen cases, inside the 6–20 range of RFC 0022 §12.2.

- **Generator.** `generate_batchnorm_inference_golden.py` computes the bundle inputs with `torch.nn.functional.batch_norm(x, mean, running_var, scale, bias, training=False, eps=0)` on CPU, with `running_var = inv_variance ** -2`, then applies the epilogue for the fused cases. It does not reuse the conversion in [utilities/batchnorm_inference.py](../../reference-data-scripts/utilities/batchnorm_inference.py), which computes `1 / inv_variance² − 1e-5` in the statistics' own type and relies on `batch_norm`'s default `eps = 1e-5` to add it back. With fp32 statistics that round trip is accurate (relative error about 1e-7). With fp16 statistics `inv_variance²` overflows from about 256, `variance + eps` becomes 0 and the recovered inv_variance is infinite; with bf16 statistics the error reaches about 0.7 %. Converting in fp64 with `eps = 0` avoids both, which matters once F15 cases get golden data.
- **Precision strategy.** Precision uplift (fp64, rounded once to the output type), the RFC 0022 §12.3 default. With no accumulation, matched precision would differ by at most one rounding, so the plan does not deviate. G13's outputs reach about 1,000 in fp16, where an engine computing in fp32 and the fp64 value can round to adjacent fp16 values; it is graded with the fp16 override of §6. Pin the PyTorch version and seed in `meta.json`.
- **Confirmation.** `hipdnn_golden_data_tests --reference both` passes for every case, and an independent NumPy fp64 evaluation of the formula in §1 matches the PyTorch output before commit. Never regenerate from a hipDNN reference.
- **Storage.** `golden/<case-id>/tensors.dvc` beside the sweep, on the `golden-data` DVC remote.
- **Existing golden data.** `BatchnormFwdInference/Inference` holds six golden sweep cases and the single-graph bundles hold six more, all marked `reference_source: PyTorch 2.12.0+rocm7.2`. Their notes say "Dummy metadata (placeholder)" and their generator (`generate_batchnorm_fwd_golden.py`) is not in the tree, so they cannot be reproduced or counted as third-party confirmation. They are retired with T8 once G1–G15 pass.

## 6. Pass criteria and reference prerequisites

`auto` order: golden, GPU reference, CPU reference. See
[Verification modes](../running-tests.md#verification-modes).

- **GPU reference:** BatchNorm Forward Inference, stride-based, the data types of `acceptsBatchnormInference` (§2.3), ranks 3 to 5 only (its plan builder has no rank check, and the reference throws `std::invalid_argument` on other ranks instead of declining); Pointwise `RELU_FWD` takes the lower clip, upper clip and slope ([OperationSupport-GpuReferenceImpl.md](../OperationSupport-GpuReferenceImpl.md), `GpuPointwisePlan.hpp`). Its element offsets are 64-bit, but its launch grid puts the spatial positions on grid Y, limited to 65,535 blocks, so it cannot launch a plane of more than about 16.8M positions (channels-first; fewer channels-last). `isApplicable` does not check the grid, so the generator sets `no_gpu_reference` on those cases (X3 and X6) and they run on the CPU reference.
- **CPU reference:** BatchNorm Forward Inference, the same data types as the GPU reference (§2.3); the plan builder checks rank ≥ 2 only, while [OperationSupport-ReferenceImpl.md](../../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md) lists NCHW, NHWC, NCDHW and NDHWC. Pointwise `RELU_FWD` takes all three fields (`ReferencePointwiseBase.hpp`).

| Item | Rule |
|---|---|
| Verification | `auto`; a case with no oracle fails as unverifiable. |
| Tolerance | `ToleranceResolver` uses `tol::batchnorm::getToleranceInference<T>()` in `hipdnn_test_sdk/utilities/TestTolerances.hpp`: fp32 2e-4, fp16 5e-4, bf16 8e-3. For the fused graph the maximum across nodes applies (`TolerancePolicy::MAX_ACROSS_NODES`), so an fp16 fused output takes the pointwise fp16 tolerance, atol = rtol = 1e-3, which covers one fp16 step at any magnitude. On the plain graph one fp16 step exceeds the fp16 bound once \|y\| ≥ 2; the bf16 bound always covers one bf16 step. Default fp16 fills without an upper clip therefore stay below 2 (§2.4). The fp16 large-magnitude and tiny-variance cases (G13 among them) reach the thousands; each engine TOML grades them with `atol` 5e-4 and `rtol` 1e-3, which allows one fp16 step (2⁻¹⁰ of \|y\|) at any magnitude. That override comes from observed error: `s1_3d_i8x8x8_n2c16_fp16_cl_large` differed from the GPU reference by one step at 2 of 16,384 elements on gfx90a, gfx942 and gfx950, on both engines. A dynamic inference tolerance exists (`DynamicTolerancesBatchNorm.hpp`, `calculateBatchnormInferenceTolerance`) but the harness does not use it. Never loosen a tolerance to make a case pass. |
| Support claims | Enforced. See [support-claim-enforcement.md](../support-claim-enforcement.md). Claims harvested per engine and arch; probes never claimed. |
| Quick gate | Every quick case executed and matched on at least one engine; every core cell executed in the PR gate (D3). |
| Traceability | The generator checks two-way traceability on every run and exits 2 on a failure; `test_generate_batchnorm_inference_bundles.py` checks it in CTest, with the fill checks of §2.4, the probe reasons, and the agreement of this plan's tables with the module. |

Gaps and fixes. The generator emits these cases now; they are unclaimed until the work lands. The
ids are those of RFC 0022 §15.

| Feature | Gap | Needed | RFC 0022 §15 |
|---|---|---|---|
| F1 rank 2 and rank 6 on the GPU reference | No rank check in `GpuBatchnormFwdInfPlanBuilder::isApplicable`: the reference throws `std::invalid_argument` for any rank outside 3 to 5. The engines decline first today, so the fault appears only when an engine claims rank 2 or 6. | Decline ranks outside 3 to 5 in `isApplicable`. | I6 |
| F1 rank 3 and rank 6 on the CPU reference | The document lists 4D and 5D layouts only; the plan builder accepts any rank ≥ 2 and indexes the statistics by `(0, c)`. | Confirm on a 1D bundle, then fix the document or the builder. | I6 |
| F4 and F11 on the GPU reference | The launch grid cannot hold X3 and X6 (grid Y above 65,535) and `isApplicable` does not check it, so both set `no_gpu_reference` and run on the CPU reference at about 10 s per case. X5 (grid Y 62,500) runs on the GPU reference. | A grid-stride loop on the spatial axis of the launcher, as the batch axis has, then drop `no_gpu_reference`. | I6 |
| F4 X6 on gfx1201 | Both engines fail `x6_2d_i4501x4501_n1c2_fp32_cf` on gfx1201 and pass it on every other architecture. The validator (`CpuFpReferenceValidation::allClose`) fails while the diff report shows 0 mismatched elements and a largest difference of 0. That points to a NaN or Inf in the output, most likely an element left unwritten: the harness fills outputs with a quiet-NaN sentinel, `allClose` rejects NaN and Inf, and `TensorDiff` counts neither, because a NaN difference never exceeds the threshold. Valid arithmetic cannot overflow here (fp32, \|y\| ≤ 2.65). The `NaN or Inf detected` error line is not in the CI logs, which run without `HIPDNN_LOG_LEVEL`. X6 is unclaimed on gfx1201. | Rerun on gfx1201 with `HIPDNN_LOG_LEVEL=error` to find the elements, then fix the engines or the launch; make `TensorDiff` count NaN and Inf mismatches. | — |
| F11 on `hipkernel:BatchnormInference` | It declines X3 cleanly ("does not support this graph"). | 64-bit indexing in the engine would make X3 and X5 claims there. | — |
| F18 NaN / Inf | The fill recipes cannot place special values, and the default comparison treats NaN as a mismatch. | I4, plus `allclose_matching_infinities` on those cases. | I4 |
| F19, §2.6 | Bundles run one execution. | Repeat-and-compare on bundles. Until then, C++ tests. | I5 |
| Golden | No golden generator for the sweep; `generate_batchnorm_reference.py` writes one golden graph, and the existing helper's variance conversion is lossy for fp16 and bf16 statistics with large inv_variance (§5). | `generate_batchnorm_inference_golden.py`. | I7 |
| `purpose` | The harness ignores the tag; `--write-support-claims` and `scripts/harvest_support_claims.py` record every accepted case, probes included. | A purpose filter in the harvester. Until then, harvest claim and regression cases only. | I2 |
| Timing | Measured on gfx1030 only (§4.5). | Cold-cache timing and claim harvest on the other claimed architectures from CI runs. | I9 |

The gaps this plan logs instead of covering are F6 inferred outputs, F18 and F19.

## 7. Exhaustive mode

Batchnorm inference has an exhaustive mode. It is a separate tool (RFC 0022 §14); this plan only
declares what the tool reads. The declarations live in
`reference-data-scripts/batchnorm_inference_plan.py`, the same module the bundle generator reads,
so there is one copy of the legality rules.

| Declaration | Where | Content |
|---|---|---|
| Axes | `RANKS`, `LAYOUTS`, `CORE_DTYPES`, `SIGNATURES`, `ACTS`, `TOPOLOGIES`, `STATS_RANKS`, and the case fields of `DEFAULTS` | every feature of §2 |
| Feature rows | `AXES` | the plan item and probe reason each case field implies |
| Legality | `legal()`, `BUNDLE_REACHABLE_RULES` | the frontend validation of §1 and §2.7 |
| Shape ranges | — | rank 2–6; N 1–256; C 1–4096; spatial 1–4501 per dimension (1D up to 2²⁰); size budget x + y ≤ 1 GiB |
| Value domains | `value_recipes()`, `fill_problem()` | uniform; constant; zero scale; tiny variance; mid variance; large magnitude; cancellation; NaN, Inf and subnormal once I4 lands |
| Return path | — | minimized reproducers become `regression` cases written by the generator; reference disagreements become G-B golden candidates |

## 8. How the sweep was built

This section states the method of this plan. The general rules (the authoring process, sweep
rules, levels, purpose, trade-off register, oracles, golden tests and review checklist) are in
[RFC 0022](../../../../projects/hipdnn/docs/rfcs/0022_PerOpTestPlans.md).

- **Inventory.** §2 comes from the graph API sources listed at the top of this plan: each field of the batchnorm and pointwise attributes and each frontend validation rule is a feature (RFC 0022 §6). The references' data type rules (`BatchnormRules.hpp`) bound the data type axes. Existing bundles and engine support do not decide what is listed.
- **Defaults.** The S and L defaults make every dimension that can exceed 1 exceed 1 (§3).
- **Construction.** The level rules build each level from loops over rank, layout and data type and from positional rotation of the other values (§4.1). There is no all-pairs construction or selection seed. Levels are built in order, and a graph that a lower level or an earlier rule already holds is not written again.
- **Plan items.** Rules tag a case with its shape id and, on the core cells, F1 and F6; every other feature item (F7 to F24) is derived from the case fields through `AXES`, so a case cannot hold a feature without naming it.
- **Sizing.** Element ceilings bound each shape; the op's cost is per element, and compile time is measured per level on gfx1030 only (§4.5).
- **Register.** T3, T4, T5 and T9 rest on what the engines decline today; the others follow from the op being elementwise (§4.3). Its case counts are estimates, except T6.
- **Oracles.** Each feature was checked against both references before it was listed (§6).
- **Golden.** §5 selects cases by the criteria of RFC 0022 §12.2; none exists yet.

Review checklist (RFC 0022 §13.3):

- [x] Each feature traces to a schema field or validation rule.
- [x] Each tensor has dtype, layout, stride, kind and alignment axes; legality declared.
- [x] No degenerate default.
- [x] Each case has a purpose; the PR gate executes each core cell (D3); nightly retests the size-sensitive features at L and M, and the rest at S (T2–T4, T11). Checked on gfx1030 (§4.5).
- [x] Each unrun product is in the register; PR and nightly have rejection probes.
- [x] Each oracle gap listed with its fix.
- [ ] Counts fit budgets after timing.
- [ ] Golden follows §5 and is confirmed.
- [x] Exhaustive section present.
- [x] Bundles and plan items map both ways (the generator and its CTest).
