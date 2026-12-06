# BatchnormInference Test Plan

> **Status: draft for review (ALMIOPEN-2903).** This plan has not been reviewed yet. The plan
> module and the generator exist, the bundles of every level are generated from them, and the
> case counts in §4.1 are the generator's `--report`. Every level ran on gfx1030 with both engines
> (§4.5) and in TheRock CI on seven more architectures (§9.1); the claims of both are harvested.
> No golden data exists yet (§5). Engine
> behaviour was audited on `develop` at `023e6534122`, after `HIP_MLOPS_ENGINE` was replaced by
> `hipkernel:BatchnormInference` (#16796).

This plan lists every feature of batchnorm inference (`BatchnormInferenceAttributes`), plain and
fused with a `relu_fwd` pointwise node, that a complete test sweep must exercise, and how the sweep
is spread across levels. The sweep describes the problem space and does not derive it from any
engine; each engine's support claims decide which cases it runs. Out of scope: training
(`Batchnorm/`, `BatchnormPointwise/`), the backward chains (`BatchnormBackward/`,
`BatchnormInferencePointwiseBatchnormBackward/`), the VarianceExt node
(`BatchnormInferenceAttributesVarianceExt*`: raw variance plus an epsilon tensor, its own plan),
layer and RMS norm, and data types other than fp32, fp16 and bf16, for which no reference
registers a signature.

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
| Axes, legality, shape catalog, ceilings, activations, value recipes, golden selection, trade-off register | `reference-data-scripts/batchnorm_inference_plan.py` |
| Level rules, graph templates, sweep writer, purpose tags | `reference-data-scripts/generate_batchnorm_inference_bundles.py` (deterministic, idempotent, `--dry-run` and `--report`) |
| Golden data (§5) | `reference-data-scripts/generate_batchnorm_inference_golden.py` (to be written) |
| Bundles | `integration-test-bundles/<level>/BatchnormInference/Default` and `BatchnormInferencePointwise/Default` in every level |

Every sweep case records the plan items it implements (`metadata.plan_items`), its `purpose`
(§4.2) and its size class, as the convolution bundles do. That is the traceability in both
directions: a plan item names its cases with a filter on `plan_items`, and a case names its items.
When two candidates produce the same graph, the generator keeps the one from the lower level (or
the earlier rule) and writes the union of their plan items. `--report` fails on an orphan either
way.

The generator replaces every captured case in the two directories; the captured cases have no
purpose or plan items, use fp32 statistics only, and have golden data that cannot be reproduced.
§4.6 maps each kind of captured case to the plan items that now hold its behaviour.
`BatchnormFwdInference/` holds the same graph under other uids and is retired once the golden cases
of §5 pass (T8, §4.3).

The features come from the graph API:

- [batchnorm_inference_attributes.fbs](../../../../projects/hipdnn/flatbuffers_sdk/schemas/batchnorm_inference_attributes.fbs), plus `tensor_attributes.fbs`, `pointwise_attributes.fbs`, `data_types.fbs`, `graph.fbs`
- [BatchnormInferenceNode.hpp](../../../../projects/hipdnn/frontend/include/hipdnn_frontend/node/BatchnormInferenceNode.hpp) and [Utilities.hpp](../../../../projects/hipdnn/frontend/include/hipdnn_frontend/node/detail/Utilities.hpp) (`validateChannelOnlyTensorShape`)
- [GpuBatchnormFwdInfSignatureKey.hpp](../../src/harness/gpu-graph-executor/detail/GpuBatchnormFwdInfSignatureKey.hpp) and the CPU `BatchnormFwdInferenceSignatureKey.hpp`

## 1. The operation

```text
y[n, c, s...] = scale[c] · (x[n, c, s...] − mean[c]) · inv_variance[c] + bias[c]
```

`inv_variance` is an input, already inverted: `1 / sqrt(variance + epsilon)` is computed outside
the op, so epsilon is not an axis of this plan. Every statistic is supplied, so the op is
elementwise per channel: no reduction, no accumulation order. Its risks are layout and stride
handling, channel broadcast, data types and the fused epilogue.

| Tensor | Dims | Rule |
|---|---|---|
| x | N, C, spatial… | at least 2 dims; the API sets no upper limit |
| y | same as x | shape must equal x when set; dims and strides are inferred from x when not set |
| mean, inv_variance, scale, bias | 1, C, 1… | at least 2 dims; `dims[0] == 1`, `dims[1] == C`, every later dim 1. The frontend does not require the rank to equal x's rank (F12). |

The node has no attributes besides the six tensor uids. The node `compute_data_type` and the graph's
io, intermediate and compute data types are set separately. Unlike training, inference does not
require `N × spatial > 1` (comment in `BatchnormInferenceNode::pre_validate_node`). The fused graph
feeds a virtual y into a `relu_fwd` pointwise node with `relu_lower_clip`, `relu_upper_clip` and
`relu_lower_clip_slope`.

| Topology | Bundle | Nodes | uid map |
|---|---|---|---|
| `plain` | `BatchnormInference/Default` | batchnorm inference | Y 0, X 1, bias 2, inv_variance 3, mean 4, scale 5 |
| `relu` | `BatchnormInferencePointwise/Default` | batchnorm inference → `relu_fwd` | Y 0 (virtual), OUT 1, bias 2, inv_variance 3, mean 4, scale 5, X 6 |

**Legality** is declared once, in `batchnorm_inference_plan.legal()`, and copies
`pre_validate_node`: all six tensors set; x at least 2 dims; y shape equal to x; each statistic and
affine tensor at least 2 dims, `dims[0] == 1`, `dims[1] == C`, every later dim 1. The generator
never writes an illegal graph.

## 2. Feature inventory

Each feature lists the values a complete sweep must hit. The **Oracle** column says whether the
verification references can judge the feature today (§6). The **Earliest level** column is the
lowest level that holds a case of the feature (`Q` quick, `PR`, `N` nightly, `F` full; `—` means
the sweep cannot express it yet).

### 2.1 Geometry

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F1 | Rank | 3, 4, 5 (1D, 2D, 3D spatial). Also rank 2 (`[N, C]`, no spatial) and rank 6 (4D spatial): the API accepts both, so either support or a clean rejection must be shown. | ready (both references are stride-based; the CPU reference document lists 4D and 5D only, §6) | Q (3–5), PR (2, 6) |
| F2 | Batch N | 1, 2 (default), odd (3), 8, 32, 64 | ready | PR (quick holds the defaults only) |
| F3 | Channels C | 1, 3, odd prime (13), 15, 17, 31, 33, 63, 65, 96, 256, 2048 | ready | PR (quick holds the defaults only) |
| F4 | Spatial extent | 1 per axis; one axis 1 (16×1, 1×16, 8×1×8); odd (7, 15, 17, 55, 2047); model sizes (7, 28, 56, 112); long 1D (2048, 1,048,576) | ready | PR (quick holds the defaults only) |
| F5 | One element per channel | `N × spatial == 1` (`1 × 256 × 1 × 1`): legal for inference, not for training | ready | PR |
| F6 | Output shape | y dims and strides explicit vs inferred. **Inferred outputs are not a bundle case:** the graph JSON loader requires `dims` on every tensor (`hipdnn_flatbuffers_sdk/utilities/json/TensorAttributes.hpp`). They stay a frontend C++ test. | explicit: ready | Q (explicit, tagged on the core cells) |

### 2.2 Memory layout and tensor kind

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F7 | Layout | channels-first and channels-last for each rank: NCL, NLC, NCHW, NHWC, NCDHW, NDHWC | ready | Q |
| F8 | Mixed layouts | x channels-first with y channels-last (the statistic tensors have no layout) | ready | PR |
| F9 | Non-packed strides | on x and y: `np_row` pads the fastest dim by 3 (the rows of channels-first, the channel vector of channels-last); `np_chan` pads the outermost spatial dim by 1 (the channel stride of channels-first, the batch stride of channels-last) | ready (stride-based) | Q |
| F10 | Alignment | declared alignment below 16 tested by placement, as in the convolution plan (F17 there) | ready: `start_offsets` with a per-tensor `alignment` (format_version 2, [file formats](../file-formats.md#tensors-that-start-past-an-aligned-address--start_offsets)); no case yet | — |
| F11 | 64-bit indexing | x with more than 2³¹ elements (X3) | ready (CPU reference; confirmed on MIOpen in CI, §9.1) | F |
| F12 | Statistic rank below x rank | `[1, C]` statistics and affine tensors with a rank-4 x. Legal: the frontend checks `dims[0]`, `dims[1]` and the later dims, not the rank. | to confirm (§6) | PR |

**Tensor kind.** All six tensors are device tensors in every case. A constant or runtime
pass-by-value operand is not covered: the GPU reference declines any pass-by-value operand
(`GpuBatchnormFwdInfPlan.hpp`), and a per-channel tensor is a scalar only when C is 1.

### 2.3 Data types

The reference signatures are (x, scale and bias, mean and inv_variance, y, compute):

| Signature | GPU reference | CPU reference |
|---|---|---|
| fp32, fp32, fp32, fp32, fp32 | yes | yes |
| fp16, fp32, fp32, fp16, fp32 | yes | yes |
| bf16, fp32, fp32, bf16, fp32 | yes | yes |
| fp16, fp32, fp32, fp32, fp32 (upcast) | yes | yes |
| bf16, fp32, fp32, fp32, fp32 (upcast) | yes | yes |
| fp16, fp16, fp16, fp16, fp32 | yes | yes |
| bf16, bf16, bf16, bf16, fp32 | yes | yes |
| fp16, fp16, fp16, fp16, fp16 | — | yes |
| bf16, bf16, bf16, bf16, bf16 | — | yes |

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F13 | IO data type | fp32, fp16, bf16 | ready | Q |
| F14 | Upcast | y fp32 with x fp16 or bf16, fp32 statistics | ready | Q |
| F15 | Statistic data type equal to io | fp16 or bf16 scale, bias, mean and inv_variance | ready | Q (probe) |
| F16 | Node compute type | fp16 or bf16 compute, with statistics in the same type | CPU reference only | PR |

### 2.4 Values and numerics

The fill recipes of a bundle are `free` (uniform in [lo, hi]) and `fixed` (constant), set per
tensor in `metadata.inputs`. The harness defaults (`FillInputs.cpp`) are x, scale and bias uniform
in [−1, 1], mean in [−0.1, 0.1] and inv_variance in [0.5, 1.5]. The generator writes the fill of
every case explicitly.

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F17 | Value regimes | default; constant (every input fixed, so y is exact); zero scale (y = bias); tiny variance (inv_variance uniform in [100, 1000]); large magnitude (x uniform in [−a, a], with `a` chosen so that \|y\| reaches about a quarter of the io type's maximum); cancellation (x uniform in [0.99, 1.01], mean fixed at 1) | ready | PR |
| F18 | Special values | NaN and ±Inf in x or a statistic must propagate to the right outputs | needs I4 and the `allclose_matching_infinities` validator | — |
| F19 | Determinism | repeated execution gives bitwise-identical output | **C++ test** (I5) | — |

### 2.5 Fusion

| Id | Feature | Values to cover | Oracle | Earliest level |
|---|---|---|---|---|
| F20 | ReLU variant | plain (all three fields unset); lower clip 0 written explicitly (`relu_lo0`); ReLU6 (upper 6); clamp (lower 0.1, upper 0.5); a non-zero lower clip with no upper clip (`relu_lo0p1`); leaky (slope 0.01); slope 0 written explicitly (`relu_slope0`), which must run as plain ReLU | ready: both references pass all three fields to the ReLU functor | Q |
| F21 | Fused intermediate type | virtual y in fp32 (template default) vs in the io type | ready | PR |
| F22 | Other epilogues | `identity`, sigmoid, tanh, a bias or residual add after the batchnorm | ready | — (T9) |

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

The bare `[C]` form is the "reduced-rank statistics" case the ticket names. The frontend rejects it
(R3), so it is not a legal graph and not a sweep case, even though `hipkernel:BatchnormInference` accepts `[C]`
scale and bias. See D1 in §4.3.

## 3. Shape catalog

Batchnorm inference does about five arithmetic operations per element, so the RFC's FLOP ceilings
never bind. The ceilings bound the elements of x; bytes are x plus y in fp32. A timing run replaces
them.

| Level | Per-case ceiling | Shape sets of the level's own cases |
|---|---|---|
| quick | ≤ 64K elements (≤ 0.5 MB) | S |
| PR | ≤ 1M elements (≤ 8 MB) | S, H, M7 |
| nightly | ≤ 8M elements (≤ 64 MB) | S, L, M, H |
| full | none | L, M, X |

The classes are C in {1, 3, 13, 15–65, 96, 256, 2048}, spatial in {1, 7, 15, 17, 55, 56, 112,
2048} and N in {1, 2, 3, 4, 8, 32, 64}. The boundaries are N = 1, one element per channel, tiny
variance, rank 2 and rank 6; the hazards are C either side of 16, 32 and 64, odd spatial extents
and non-packed strides.

**Defaults are non-degenerate.** Every S and L default has N, C and every spatial dim above 1. N is
2 rather than 1, so that no default dimension collapses to 1 (RFC 0022 §7); S2 and S9 keep the
batch-1 cases.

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

These are published layer sizes chosen by hand. Whether the
[dnn-benchmarking](https://github.com/ROCm/dnn-benchmarking) corpus records batchnorm geometries
that could replace them with a pinned R set, as the convolution plan does, is to be confirmed in
review.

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

### 3.5 Stress (X)

| Id | Shape | Features |
|---|---|---|
| X1 | M1 at N 32 (25.7M elements) | F2 |
| X2 | M2 at N 32 (25.7M elements), channels-last | F2, F7 |
| X3 | N 1, C 1, 46341² (2,147,488,281 elements > 2³¹); fp16 and bf16 | F11 |
| X4 | 1D, N 1, C 16, 1,048,576 (16.8M elements) | F4 |

## 4. Building the sweep

### 4.1 Level contents

- **Core axes:** rank (3) × layout (2) × io data type (3) = 18 cells, fp32 statistics.
- **Feature axes:** everything in §2 that is not core.

| Rule | Meaning |
|---|---|
| Core cover | Quick holds every core cell on S1 for `plain` and for `relu` with plain ReLU (36 cells). At least one engine must execute each cell in quick (RFC 0022 §8.1). |
| One feature at a time | Each S and L shape changes one feature from the defaults, so a failure points at that feature. |
| Size grows with level | Each level has a size ceiling (§3). PR proves a feature works; nightly retests layout, data type, channel count, spatial extent, upcast and the ReLU variants at L and M, and the other features at S (T2–T4, T11). |
| Pair cover | The level rules loop over rank, layout and data type and rotate the other values by position (`PAIRS[(i + offset) % 6]` over the six layout × data type pairs, `UPAIRS[…]` over the four upcast pairs, `CLAIM_ACTS[…]` over the four claimed ReLU variants). By the end of nightly every S shape has every pair of its rank, every upcast pair, and every claimed ReLU variant. |
| Full | Complete products only where two features plausibly interact: ReLU variant × L × every pair, M × every pair. §4.3 lists what is deliberately not run. |
| Probes | Every unsupported feature and awkward combination has a probe (§4.2). Every level from quick to nightly holds rejection probes. |
| Regressions | None pinned yet. |
| Concrete graphs | Each level runs checked-in graphs only. The generator is deterministic; random sampling belongs to the exhaustive tool (§7). |
| Unsupported stays in | A feature that no engine supports today is still in the sweep. It is unclaimed and skipped, and it shows up as `unclaimed_support` once an engine adds it. |

Each level answers one question (RFC 0022 §8.2). A case sits in the lowest level that holds its
graph; the levels cascade through each provider's tier YAML.

| Feature group | quick — what catches gross breakage? | PR — what must every PR test? | nightly — wider per engine | full — wider sweeps |
|---|---|---|---|---|
| Shape size | ≤ 64K elements | ≤ 1M | ≤ 8M | unbounded |
| Plain core (18) | S1 × every cell | every other S shape × rank once, pair rotated | every S shape × every pair of its rank | — |
| F14 upcast | S1 × rank (fp16 channels-first, bf16 channels-last) | S4, S6, S9 × rank, upcast pair rotated | every S shape × every upcast pair | L × every upcast pair |
| L | — | — | L1, L4–L6 × every pair | (upcast pairs above) |
| H hazards | — | each H once (2D), pair rotated | each H × every pair (2D); 1D and 3D × 2 pairs | — |
| Model (M) | — | M7 × 2 pairs | M1–M6 × 2 pairs; M7 × every pair | M1–M7 × every pair |
| Stress (X) | — | — | — | X1, X2, X4 × 3 data types; X3 fp16 and bf16 |
| F17 values | default | constant × rank; zero scale (2D) | tiny variance and large magnitude × rank × data type; cancellation (2D) × data type | — |
| Rejection probes (`plain`) | F15 (2D fp16); F9 `np_row` (2D) | F15 × rank × 2; F16 fp16 and bf16 (2D); F9 `np_row` and `np_chan` × rank; F8 × rank; F1 rank 2 × 3 data types and rank 6; F12 | F15 and F16 × rank × layout × (fp16, bf16); F9 and F8 × rank × data type | X3 |
| Fused core (18) | S1 × every cell, plain ReLU | — | — | — |
| F20 claimed clips (`relu_lo0`, ReLU6, clamp) | each clip once per rank, pair rotated (9) | each clip × every core cell; `relu_slope0` (2D, fp32 and fp16) | every S shape × every pair, ReLU variant rotated | L × every pair × every claimed variant; X1 fp16 × every claimed variant |
| Fused shapes and upcast | — | S1 upcast × rank; each claimed clip × every upcast pair, rank rotated (12); S4, S6, S9 × rank, variant rotated | L1 × every pair; L4–L6 once; M1, M2, M5 × 2 pairs | — |
| Fused probes and `relu_lo0p1` | leaky; `relu_lo0p1` (2D) | leaky and `relu_lo0p1` × rank; F21 fp16 and bf16; F15 fused | leaky × every core cell; `relu_lo0p1` × rank × data type | — |
| Golden (§5) | G1–G9, G11 | G10, G12, G15 | G13, G14 | — |

G8 and G9 sit in quick because the quick clip rotation already builds their graphs; a golden case
is written once, in the lowest level that holds it.

Cases generated (own level / cumulative), from the generator's `--report`:

| Level | Plain | Fused | Own | Cumulative | Claim | Probe | Regression |
|---|---|---|---|---|---|---|---|
| quick | 26 | 29 | **55** | 55 | 52 | 3 | 0 |
| PR | 71 | 78 | **149** | 204 | 124 | 25 | 0 |
| nightly | 448 | 189 | **637** | 841 | 594 | 43 | 0 |
| full | 83 | 271 | **354** | 1,195 | 354 | 0 | 0 |

By size class: quick S 55. PR S 136, H 11, M 2. Nightly S 423, L 93, H 99, M 22. Full L 315, M 24,
X 15. The rules build 178 more candidates that repeat a graph of a lower level or an earlier rule;
their plan items are merged into that case. The captured sweeps held 462 cases in the same two
directories. Quick goes from 27 to 55 cases so that it executes every core cell. Budgets from
RFC 0022 §8.2 apply to the suite, not this op alone; §4.5 has the measured run.

**Files.**

- **Topology:** `{level}/BatchnormInference/Default/graph.template.json` and `{level}/BatchnormInferencePointwise/Default/graph.template.json`, written by the generator. They keep the captured templates' names and uids; the batchnorm node's `compute_data_type` is the placeholder `attributes.bn_compute` (F16).
- **Cases, purpose, plan items:** `sweep.json` per level, written by the generator.
- **Golden:** `golden/{case-id}/tensors.dvc`, written by the golden generator.
- **Claims:** `support.json`, harvested from runs, never hand-written. The generator keeps a claim only while its case id exists, so regenerating never erases a harvest; every captured id was retired, so the sidecars were re-harvested (§4.5).
- **Tolerances and skips:** [MIOPEN_ENGINE.toml](../../../miopen-provider/config/MIOPEN_ENGINE.toml) and [hipkernel_BatchnormInference.toml](../../../hip-kernel-provider/config/hipkernel_BatchnormInference.toml), only from observed error. No entry names a `BatchnormInference` case id today.
- **Lanes:** [test_categories_integration.yaml](../../../miopen-provider/test_categories_integration.yaml) and [hipkernel_BatchnormInference_test_categories_integration.yaml](../../../hip-kernel-provider/hipkernel_BatchnormInference_test_categories_integration.yaml), which selects both directories by suite name. No case id pins today.
- **CMake:** `dnn-providers/miopen-provider/CMakeLists.txt` sets `BENCHMARK_REFERENCE_SMOKE_FILTER "quick_BatchnormFwdInference_Inference.*"`; it moves to the new quick ids when `BatchnormFwdInference/` is retired.

**Case ids.** The scheme is
`<shape>_<rank>d[_i<spatial>]_n<N>c<C>_<dtype>[_p<dtype>][_y<dtype>][_c<dtype>]_<layout>[_<stride>][_stat2d][_<activation>][_v<dtype>][_<value>]`:

- `<shape>` is the S, L, M, H or X id of the case (`s1`, `l4`, `m7`, `h10`, `x3`); the full list of plan items is in `metadata.plan_items`.
- `<rank>d` counts the spatial dims: `0d` is the `[N, C]` probe (rank 2, no `_i` token) and `4d` the rank-6 probe.
- `_p` names a statistic type different from fp32 (F15), `_y` a y type different from x (upcast), `_c` a node compute type different from fp32 (F16).
- The layout is `cf` or `cl`, or `xcfycl` for F8. `_nprow` and `_npchan` name the F9 strides, `_stat2d` the `[1, C]` statistics of F12.
- The fused graph adds its ReLU variant (`relu`, `relu_lo0`, `relu6`, `clamp`, `relu_slope0`, `relu_lo0p1`, `leaky`) and `_v<dtype>` for an io-type intermediate (F21).
- The value regime of F17 is `const`, `zscale`, `tinyvar`, `large` or `cancel`.

Ids are lowercase, as the bundle verifier requires, and an id that collides inside one sweep gets a
`_<hash6>` suffix (none does today). Input seeds come from the id, so an id's data does not change
between runs. Every captured case id is retired; §4.6 records which plan items now hold their
behaviour. No engine TOML, tier YAML or CMake filter names a `BatchnormInference` or
`BatchnormInferencePointwise` case id; a generator change that renames ids updates any that do in
the same pull request.

### 4.2 Probes and regressions

| Purpose | Expected outcome | Claims |
|---|---|---|
| `claim` | A claiming engine accepts and is correct. | `--write-support-claims` records them. |
| `probe` | A decline, which the harness reports as a skip, or a correct accept. A probe has no verdict until an engine accepts it. | Excluded from claims: the generator drops any claim of a probe from `support.json`. The harvester has no purpose filter yet (I2, as for the convolution plan). |
| `regression` | Same as the original bug case. | Same as the original case. |
| `expected_rejection` | — | None: every rejection for this op is a frontend rule (§2.7, D1). |

A case is a **probe** when it has at least one of these features. The generator writes the reasons
into `metadata.notes`:

| Probe class | Items |
|---|---|
| Unsupported feature | F1 rank 2 and rank 6; F15 statistics in the io type; F16 fp16 or bf16 compute; F20 leaky |
| Awkward combination | F8 mixed layouts; F9 non-packed strides; F12 statistic rank below x rank; F21 io-type intermediate |

- **claim:** ranks 3–5, both layouts, fp32, fp16 and bf16, upcast, the S, L, M and H shapes, X1 to X4 (X3 is a claim because MIOpen runs it, §9.1), every value regime of F17, plain ReLU, `relu_lo0`, ReLU6, clamp, `relu_slope0` and `relu_lo0p1` (a claim because `hipkernel:BatchnormInference` runs it, §4.5), and the golden cases. Hazard shapes are claims here, not probes as in the convolution plan (D2).
- **`relu_slope0`** is a claim: an explicit slope of 0 means plain ReLU. The engines disagree on it today (below); the case gives the accept side of that check a bundle.
- **regression:** none yet. The exhaustive tool or an escaped bug adds them as concrete cases in the lowest affordable level, written after the rotated cases so they move no other case id.
- When an engine adds a probe feature, the run reports `unclaimed_support`; the plan then moves those cases to `claim` and the generator is edited, not the bundles.

**From plan to engine.** No engine is named in the plan. What the engines accept, read from
source and confirmed by the gfx1030 run (§4.5), is an input to the claim harvest only:

- The batchnorm engine of the hip kernel provider is `hipkernel:BatchnormInference`, the kernel ingestor's engine that replaced `HIP_MLOPS_ENGINE` (#16796) and runs the same kernels.
- Both engines require packed tensors with one layout, fp32 statistics and affine tensors, fp32 intermediates, and mean and inv_variance of the full derived shape `[1, C, 1, …]` (`getDerivedShape`), so both decline F12; both decline leaky. MIOpen runs a lower-clip-only ReLU as CLAMP elsewhere since #16513, but declines it after a batchnorm until ROCm/rocm-libraries#16803 is fixed (`REJECT_IF_WORKAROUND_ISSUE_16803`: the fused batchnorm invoker cache ignores the clip values). `hipkernel:BatchnormInference` runs it as `CLAMP(lower_clip, FLT_MAX)` since #17043 (`Utils.cpp`), so the `relu_lo0p1` cases are claims.
- MIOpen also requires x and y in the same type (no upcast), every tensor of the same rank as x, and ranks 3 to 5 in every graph (`validateDimensionCount`), so it declines F1 and F12 whatever the probes hold. Its `N × spatial > 1` check (`validateSpatialDimensions`) runs for training only.
- On a slope of exactly 0, MIOpen treats it as no leaky ramp (`MiopenUtils.hpp`); `hipkernel:BatchnormInference` declines any graph whose slope is set (`checkNormalizationActivationModeSupported`, `ApplicabilityChecks.cpp`). The same function accepts an IDENTITY epilogue, which no topology here holds (T9).

Those limits show up as skips and harvested claims, not as plan edits. In the captured sweeps,
`MIOPEN_ENGINE` claimed exactly the cases that were neither upcast, leaky nor `relu_lo0p1`, and
`HIP_MLOPS_ENGINE` every case that was neither leaky nor `relu_lo0p1`, including the 1D layouts and
`1 × 256 × 1 × 1`.

### 4.3 Products deliberately not run

| Id | Product not run | Cases it would add | Why it adds little | Covered instead by | Add it back when |
|---|---|---|---|---|---|
| T1 | Every claimed ReLU variant × every S and M shape × every pair | ~700 | The epilogue is applied element by element to y. It depends on the data type, the layout and the fusion path, not on the shape. | Every variant × every core cell (PR); variant rotated over every S shape × every pair (nightly); L × every pair × every variant (full). | A defect needs a variant together with a specific shape. |
| T2 | Upcast × every S shape before nightly | ~50 | Upcast changes the output type, which every rank and layout shows. | S1 × rank (quick), S4, S6, S9 (PR), every S shape × every upcast pair (nightly). | An upcast defect depends on a shape class. |
| T3 | F15 and F16 × every S shape | ~200 | No engine accepts them; each case repeats one decline. | S1 × rank × layout × (fp16, bf16) in nightly. | An engine claims the type: then run it × core × S shapes. |
| T4 | F8 and F9 × every S shape | ~225 | Layout and stride handling is per tensor, not per shape. No engine accepts them. | S1 × rank × data type in nightly. | An engine accepts them, or a stride defect depends on a shape. |
| T5 | Leaky × every S, L and M shape | ~260 | Both engines decline any non-zero slope; each case repeats one decline. | Leaky × every core cell (nightly) and once per rank in PR. | An engine executes leaky: the references already model the slope. |
| T6 | H × every pair in 1D and 3D | 88 | Hazards act on N, C and the spatial extent; layout and data type multiply runs, not hazard coverage. | 2D × every pair; 1D and 3D × 2 pairs (nightly). | A hazard is found that depends on rank. |
| T7 | Any 3-way product beyond variant × layout × data type | not counted | Pairwise cover catches most interaction faults at a fraction of the cases. | Pairwise (§4.1). | A 3-way fault is found. Add that triple. |
| T8 | A separate `BatchnormFwdInference` sweep | 11 sweep cases and 6 single-graph bundles today | Same graph as `BatchnormInference/Default` under different uids. | The golden cases of §5, on the generated sweep. | Reviewers want a twin directory. |
| T9 | F22 epilogues other than `relu_fwd` | not counted | The graph template holds a `relu_fwd` node. MIOpen fuses only the ReLU family after batchnorm; `hipkernel:BatchnormInference` also accepts IDENTITY. | `plain` covers the batchnorm itself. | An engine fuses another epilogue: add a topology and its template. |
| T10 | Today's full-tier clip products in `full/BatchnormInferencePointwise` (135 cases) | retired | They mostly repeat one check. | Pair cover by nightly and variant × L in full. | A clip regression escapes nightly. |
| T11 | F17 value regimes at L and M | not counted | Values act element by element; a larger tensor adds nothing a value regime at S misses. | Every regime at S × rank × data type (PR, nightly). | A value defect depends on size. |

The register records products the level rules never build; no step removes a case after ids are
assigned. The case counts in the table are estimates, except T6.

**Deviations from RFC 0022.**

| Id | RFC rule | This plan | Why |
|---|---|---|---|
| D1 | §6: each rejection an engine can see is an `expected_rejection` bundle | The invalid problems of §2.7 are frontend unit tests. The harness never calls the frontend's `validate()`, so an engine that accepts an illegal graph (for example `hipkernel:BatchnormInference` with bare `[C]` scale and bias) is not caught by a bundle. | Same gap as the convolution plan's D1 (ALMIOPEN-3232). |
| D2 | §9 (as applied by the convolution plan): hazard shapes are probes | H shapes, S8, S9 and X1 to X4 are claims. | The op is elementwise: an engine that accepts the op is expected to run any legal shape, and today's `support.json` already claims `1 × 256 × 1 × 1` for both engines. |

### 4.4 Cost

| Estimate | Value |
|---|---|
| Elements per case | quick ≤ 16K; PR ≤ 262K (M7); nightly ≤ 6.4M (M1, M2); full ≤ 25.7M (X1, X2), plus X3 at 2.1G |
| Oracle | GPU reference first. The CPU reference is parallel but costs seconds on M and X shapes, so X shapes must find a GPU reference. |
| Compile | Paid once per distinct graph (shape, layout, data types, topology) on a cold cache by `hipkernel:BatchnormInference`; measured per level on gfx1030 only (§4.5). The other architectures are not timed yet (I9). |
| Device memory | X3's x and y are about 8.6 GB in fp16. The generator sets `minimum_vram_mb` to twice the tensor bytes on every case whose tensors exceed 1 GiB, as the convolution generator does; X3 asks for 16,385 MB, so it skips on 16 GB cards. On gfx1151, whose GPU shares system memory, the guard does not skip X3, and the test process was killed while running it (§9.1, finding 4). |

### 4.5 Measured run

One run of every level on gfx1030 (Linux, 16 GB), both engines, levels in order on a fresh build
of `develop` at `023e6534122`, so each engine's kernel cache was cold at the start of quick only.
Seconds are the gtest total for the level's two directories.

| Level | Cases | MIOPEN_ENGINE ran / skipped | s | hipkernel:BatchnormInference ran / skipped | s |
|---|---|---|---|---|---|
| quick | 55 | 45 / 10 | 6 | 52 / 3 | 17 |
| PR | 149 | 98 / 51 | 4 | 122 / 27 | 36 |
| nightly | 637 | 495 / 142 | 12 | 594 / 43 | 165 |
| full | 354 | 304 / 50 | 2 | 352 / 2 | 97 |

- No case failed. Every case except X3 runs on at least one engine exactly when its purpose is
  `claim`: 940 run on both, 180 on `hipkernel:BatchnormInference` only (the 171 upcast cases MIOpen
  declines and the 9 `relu_lo0p1` cases), 2 on MIOpen only (the `relu_slope0` cases the hip kernel
  engine declines), and the 71 probes on neither.
- Against the same run on `HIP_MLOPS_ENGINE` before #16796, MIOpen gave the same result for every
  case, and the hip kernel engine differed only on the 9 `relu_lo0p1` cases, which it now runs
  (#17043).
- X3 (both data types) skips on this card: it sets `minimum_vram_mb` 16,385 and the device reports
  16,368 MB. It runs only on cards with more memory; MIOpen ran it in CI (§9.1).
- The hip kernel engine compiles once per distinct graph, so a cold level costs seconds and a warm
  one milliseconds per case. A warm rerun of quick and PR takes under 10 s for both engines
  together.
- The claims of all four levels were harvested from this run for gfx1030 Linux (2,062 cells, claim
  cases only) and enforced on a second run of quick and PR: no claim failure, nothing unclaimed.
  The claims of the captured sweeps spanned gfx90a, gfx942, gfx950, gfx1030, gfx1100, gfx1101,
  gfx1150, gfx1151, gfx1200 and gfx1201; the other architectures are harvested from CI (§9.1).

The captured sweeps this plan replaces are green: TheRock's nightly test run on gfx94X of
2026-11-19 ([rockrel run 44450853090](https://github.com/ROCm/rockrel/actions/runs/44450853090),
quick through comprehensive) ran 265 of their 267 cases below full. `HIP_MLOPS_ENGINE` passed 265;
`MIOPEN_ENGINE` passed 159 and skipped 106, each a case it does not claim. No case failed, no claim
broke, and no case reported `unclaimed_support`. Their 195 full cases have no measured run.

### 4.6 Captured cases retired

The generator replaced the 462 captured cases of the two directories (quick 27, standard 195,
comprehensive 45, full 195). All used fp32 statistics, the 18 shapes below, and ids of the form
`<dims>_<dtype>_<layout>[_<clips>][_upcast]`. What each kind of captured case tested, and where the
plan holds it now:

| Captured cases | Count | Now held by |
|---|---|---|
| Plain batchnorm, every rank × layout × fp32, fp16, bf16 | 108 | Core cells on S1 in quick (F1, F7, F13); every S shape × every pair by nightly |
| Plain upcast, fp16 and bf16 to fp32 | 72 | F14: S1 × rank in quick, S4, S6, S9 in PR, every S shape × every upcast pair in nightly, L × every upcast pair in full |
| Fused, plain ReLU or lower clip 0 written explicitly | 96 | Fused core cells in quick (plain ReLU); `relu_lo0` in every level from quick |
| Fused upcast, plain ReLU | 64 | S1 upcast × rank in PR |
| Fused ReLU6 and clamp (0.1, 0.5) | 48 | F20 claimed clips from quick; each clip × every core cell in PR; L × every pair × every claimed variant in full |
| Fused ReLU6 and clamp with upcast | 32 | Each claimed clip × every upcast pair in PR |
| Fused leaky (slope 0.01), with and without upcast | 40 | F20 leaky probes: quick, PR, nightly × every core cell (T5) |
| Fused lower clip 0.1 with no upper clip (added by #16513) | 2 | F20 `relu_lo0p1` cases from quick, now claims (§4.2) |

| Captured shape (N, C, spatial) | Now held by |
|---|---|
| 4×3×1, 2×3×1×1, 2×3×3×1×1 | S4 (C 3) and S8 (spatial 1 per dimension) |
| 32×3×1×14, 32×3×14×1 | S7a and S7b (one spatial axis 1) |
| 32×1×14×14 | S3 (C 1) |
| 1×3×14×14, 1×3×224 | S2 (N 1) and S4 (C 3) |
| 1×256×1×1 | S9 (one element per channel) |
| 2×16×512, 1×64×1024, 8×32×2048, 16×128×512 | L1 1D (8×64×2048) and M7 (8×256×128); L6 for an odd 1D extent |
| 16×3×8×14×14 | L4 3D (C 3) |
| 5×256×14×14, 5×256×4×14×14 | M2 (C 256), M5 and M6 (3D model layers), H9 (odd batch) |
| 1×16×112×112, 1×16×8×112×112 | M1 and M6 (112² and 8×56²), X1 |

The captured full tier crossed every clip with four large shapes and every pair (135 fused cases);
T10 retires that product. The captured shapes kept N or C at 1 or 3 in most cases, so no default
dimension exercised N, C and spatial above 1 at once (RFC 0022 §7); the S and L defaults do.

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
| G5 | 3D NCDHW fp16, S1 | `BatchnormInference/Default` | `s1_3d_i8x8x8_n2c16_fp16_cf` | G-A baseline | quick |
| G6 | 3D NDHWC bf16, S1 | `BatchnormInference/Default` | `s1_3d_i8x8x8_n2c16_bf16_cl` | G-A baseline | quick |
| G7 | → ReLU, 2D NCHW fp32, S1 | `BatchnormInferencePointwise/Default` | `s1_2d_i16x16_n2c16_fp32_cf_relu` | G-A fused baseline | quick |
| G8 | → ReLU6, 2D NHWC fp16, S1 | `BatchnormInferencePointwise/Default` | `s1_2d_i16x16_n2c16_fp16_cl_relu6` | G-C upper-clip semantics | quick |
| G9 | → clamp, 1D NCL bf16, S1 | `BatchnormInferencePointwise/Default` | `s1_1d_i64_n2c16_bf16_cf_clamp` | G-C lower and upper clip semantics | quick |
| G10 | → ReLU with slope 0, 2D NCHW fp32, S1 | `BatchnormInferencePointwise/Default` | `s1_2d_i16x16_n2c16_fp32_cf_relu_slope0` | G-C: an explicit zero slope is plain ReLU | PR |
| G11 | upcast fp16 → fp32, 2D NCHW, S1 | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_fp16_yfp32_cf` | G-B: the upcast signatures have no independent check | quick |
| G12 | 2D NHWC bf16, S9 (`1 × 256 × 1 × 1`) | `BatchnormInference/Default` | `s9_2d_i1x1_n1c256_bf16_cl` | G-C: one element per channel | PR |
| G13 | 2D NCHW fp16, S1, tiny variance | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_fp16_cf_tinyvar` | G-D: large inv_variance | nightly |
| G14 | 2D NHWC bf16, S1, large magnitude | `BatchnormInference/Default` | `s1_2d_i16x16_n2c16_bf16_cl_large` | G-D: outputs near the type's range | nightly |
| G15 | 1D NCL fp16, M7 (Conformer; 1.0 MiB) | `BatchnormInference/Default` | `m7_1d_i128_n8c256_fp16_cf` | G-F production anchor | PR |

Fifteen cases, inside the 6–20 range of RFC 0022 §12.2.

- **Generator.** `generate_batchnorm_inference_golden.py` computes the bundle inputs with `torch.nn.functional.batch_norm(x, mean, running_var, scale, bias, training=False, eps=0)` on CPU, with `running_var = inv_variance ** -2`, then applies the ReLU variant for the fused cases. It does not reuse the conversion in [utilities/batchnorm_inference.py](../../reference-data-scripts/utilities/batchnorm_inference.py), which computes `1 / inv_variance² − 1e-5` in the statistics' own type and relies on `batch_norm`'s default `eps = 1e-5` to add it back. With fp32 statistics that round trip is accurate (relative error about 1e-7, so G13 is safe either way). With fp16 statistics `inv_variance²` overflows from about 256, `variance + eps` becomes 0 and the recovered inv_variance is infinite; with bf16 statistics the error reaches about 0.7 %. Converting in fp64 with `eps = 0` avoids both, which matters once F15 cases get golden data.
- **Precision strategy.** Precision uplift (fp64, rounded once to the output type), the RFC 0022 §12.3 default. With no accumulation, matched precision would differ by at most one rounding, so the plan does not deviate. Pin the PyTorch version and seed in `meta.json`.
- **Confirmation.** `hipdnn_golden_data_tests --reference both` passes for every case, and an independent NumPy fp64 evaluation of the formula in §1 matches the PyTorch output before commit. Never regenerate from a hipDNN reference.
- **Storage.** `golden/<case-id>/tensors.dvc` beside the sweep, on the `golden-data` DVC remote.
- **Existing golden data.** `BatchnormFwdInference/Inference` holds six golden sweep cases and the single-graph bundles hold six more, all marked `reference_source: PyTorch 2.12.0+rocm7.2`. Their notes say "Dummy metadata (placeholder)" and their generator (`generate_batchnorm_fwd_golden.py`) is not in the tree, so they cannot be reproduced or counted as third-party confirmation. They are retired with T8 once G1–G15 pass.

## 6. Pass criteria and reference prerequisites

`auto` order: golden, GPU reference, CPU reference. See
[Verification modes](../running-tests.md#verification-modes).

- **GPU reference:** BatchNorm Forward Inference, stride-based, seven signatures with fp32 compute (§2.3); Pointwise `RELU_FWD` takes the lower clip, upper clip and slope ([OperationSupport-GpuReferenceImpl.md](../OperationSupport-GpuReferenceImpl.md), `GpuPointwisePlan.hpp`).
- **CPU reference:** BatchNorm Forward Inference, nine signatures including fp16 and bf16 compute; the plan builder checks rank ≥ 2 only, while [OperationSupport-ReferenceImpl.md](../../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md) lists NCHW, NHWC, NCDHW and NDHWC. Pointwise `RELU_FWD` takes all three fields (`ReferencePointwiseBase.hpp`).

| Item | Rule |
|---|---|
| Verification | `auto`; a case with no oracle fails as unverifiable. |
| Tolerance | `ToleranceResolver` uses `tol::batchnorm::getToleranceInference<T>()` in `hipdnn_test_sdk/utilities/TestTolerances.hpp`: fp32 2e-4, fp16 5e-4, bf16 8e-3. For the fused graph the maximum across nodes applies. A dynamic inference tolerance exists (`DynamicTolerancesBatchNorm.hpp`, `calculateBatchnormInferenceTolerance`) but the harness does not use it; [Tolerances](../tolerances.md) describes the harness's dynamic tolerance, which covers convolution forward only. The F17 regimes with large outputs (tiny variance in fp16, G13; large magnitude in bf16, G14) may exceed the static value; calibrate from observed error on the golden cases, put overrides in the engine TOML, and never loosen a tolerance to make a case pass. Whether to use the dynamic inference tolerance instead is to be decided in review. |
| Support claims | Enforced. See [support-claim-enforcement.md](../support-claim-enforcement.md). Claims harvested per engine and arch; probes never claimed. |
| Quick gate | All 36 core cells executed and matched on at least one engine. |
| Traceability | The generator checks two-way traceability on every run and exits 2 on a failure; `test_generate_batchnorm_inference_bundles.py` checks it in CTest. |

Gaps and fixes. The generator emits these cases now; they are unclaimed until the work lands. The
ids are those of RFC 0022 §15.

| Feature | Gap | Needed | RFC 0022 §15 |
|---|---|---|---|
| F1 rank 3 and rank 6 on the CPU reference | The document lists 4D and 5D layouts only; the plan builder accepts any rank ≥ 2 and indexes the statistics by `(0, c)`. | Confirm on a 1D bundle, then fix the document or the builder. | I6 |
| F11 64-bit indexing | Not checked whether the GPU reference kernel indexes with 64 bits; in CI the X3 cases were verified by the CPU reference (§9.1). | Read `GpuFpReferenceBatchnorm::fwdInference`; fix if needed. | I6 |
| F11 on `hipkernel:BatchnormInference` | `HIP_MLOPS_ENGINE` accepted X3, then failed to finalize a plan (`engine -247`) instead of declining (§9.1). Its replacement declines X3 on every architecture CI ran (§9.1, finding 2), so X3 is claimed on MIOpen only. | None while the engine declines; 64-bit indexing in the engine would make X3 a claim there. | — |
| F13 fp16 tolerance on gfx942 and gfx950 | Three fp16 claim cases differ from the GPU reference by one fp16 ULP, beyond the static tolerance (§9.1). | A tolerance decision in review: calibrated overrides in the engine TOMLs, or the dynamic inference tolerance. | — |
| F12 statistic rank below x rank | Both references index the statistics through their own dims and strides; not checked with `[1, C]` against a rank-4 x. | Confirm both references before the probe can pass. | I6 |
| F16 fp16 and bf16 compute | Only the CPU reference registers these signatures. | Add them to the GPU registry, or accept the CPU cost. | I6 |
| F17 values | The fill recipes `free` and `fixed` are enough for every regime listed. | — | I4 |
| F18 NaN / Inf | The fill recipes cannot place special values, and the default comparison treats NaN as a mismatch. | I4, plus `allclose_matching_infinities` on those cases. | I4 |
| F10 alignment | No case places a tensor past an aligned address. The harness can: `start_offsets` (1 to 255 bytes past a 256-byte boundary) with a smaller declared `alignment` on the tensor. | Add F10 cases with `start_offsets`. | I3 |
| F19, §2.6 | Bundles run one execution. | Repeat-and-compare on bundles. Until then, C++ tests. | I5 |
| Generator | Closed: `generate_batchnorm_inference_bundles.py` writes every level. | — | I1 |
| Golden | No golden generator for the sweep; `generate_batchnorm_reference.py` writes one golden graph, and the existing helper's variance conversion is lossy for fp16 and bf16 statistics with large inv_variance (§5). | `generate_batchnorm_inference_golden.py`. | I7 |
| `purpose` | The harness ignores the tag; `--write-support-claims` and `scripts/harvest_support_claims.py` record every accepted case, probes included. | A purpose filter in the harvester. Until then, harvest claim cases only. | I2 |
| Timing | Measured on gfx1030 only (§4.5). | Cold-cache timing and claim harvest on the other claimed architectures from CI runs. | I9 |

The gaps this plan logs instead of covering (F6 inferred outputs, F10, F18, F19, F22) are linked
from [KNOWN_TESTING_GAPS.md](../../../../projects/hipdnn/docs/testing/KNOWN_TESTING_GAPS.md) in the
same PR as the bundles.

## 7. Exhaustive mode

Batchnorm inference has an exhaustive mode. It is a separate tool (RFC 0022 §14); this plan only
declares what the tool reads. The declarations live in
`reference-data-scripts/batchnorm_inference_plan.py`, the same module the bundle generator reads,
so there is one copy of the legality rules.

| Declaration | Where | Content |
|---|---|---|
| Axes | `RANKS`, `LAYOUTS`, `CORE_DTYPES`, `SIGNATURES`, `ACTS`, `TOPOLOGIES`, and the case fields of `DEFAULTS` | every feature of §2 |
| Legality | `legal()` | the frontend validation of §1 and §2.7 |
| Shape ranges | — | rank 2–6; N 1–256; C 1–4096; spatial 1–2048 per dimension (1D up to 2²⁰); size budget x + y ≤ 1 GiB |
| Value domains | `value_recipes()` | uniform; constant; zero scale; tiny variance; large magnitude; cancellation; NaN, Inf and subnormal once I4 lands |
| Return path | — | minimized reproducers become `regression` cases written by the generator; reference disagreements become G-B golden candidates |

## 8. How the sweep was built

This section states the method of this plan. The general rules (the authoring process, sweep
rules, levels, purpose, trade-off register, oracles, golden tests and review checklist) are in
[RFC 0022](../../../../projects/hipdnn/docs/rfcs/0022_PerOpTestPlans.md).

- **Inventory.** §2 comes from the graph API sources listed at the top of this plan: each field of the batchnorm and pointwise attributes and each frontend validation rule is a feature (RFC 0022 §6). The reference signature registries set the data type axes. Existing bundles and engine support do not decide what is listed.
- **Defaults.** The S and L defaults make every dimension that can exceed 1 exceed 1 (§3).
- **Construction.** The level rules build each level from loops over rank, layout and data type and from positional rotation of the other values (§4.1). There is no all-pairs construction or selection seed. Levels are built in order, and a graph that a lower level or an earlier rule already holds is not written again.
- **Sizing.** Element ceilings bound each shape; the op's cost is per element, and compile time is measured per level on gfx1030 only (§4.5).
- **Register.** T3, T4 and T5 rest on what the engines decline today; the others follow from the op being elementwise (§4.3). Its case counts are estimates, except T6.
- **Oracles.** Each feature was checked against both reference registries before it was listed (§6).
- **Golden.** §5 selects cases by the criteria of RFC 0022 §12.2; none exists yet.

Review checklist (RFC 0022 §13.3):

- [x] Each feature traces to a schema field or validation rule.
- [x] Each tensor has dtype, layout, stride, kind and alignment axes; legality declared.
- [x] No degenerate default.
- [x] Each case has a purpose; quick executes each core cell; nightly retests the size-sensitive features at L and M, and the rest at S (T2–T4, T11). Checked on gfx1030 (§4.5).
- [x] Each unrun product is in the register; each level has rejection probes.
- [x] Each oracle gap listed with its fix.
- [ ] Counts fit budgets after timing.
- [ ] Golden follows §5 and is confirmed.
- [x] Exhaustive section present.
- [x] Bundles and plan items map both ways (`--report`).

## 9. Questions and findings

The findings below come from these runs and baselines.

| Item | Value |
|---|---|
| CI runs | TheRock Multi-Arch CI on commit `ead0c70051d`: [run 46628708933](https://github.com/ROCm/rocm-libraries/actions/runs/46628708933) (pull request; Linux gfx94X, Windows gfx110X) and [run 46628927238](https://github.com/ROCm/rocm-libraries/actions/runs/46628927238) (dispatch; Linux gfx94X, gfx950). Both succeeded. |
| Build path | `Linux::release` and `Windows::release`, artifact group `multi-arch-release`; stage `Build Multi-Arch Stages / math-libs` for `gfx94X-dcgpu` (gfx942), `gfx950-dcgpu` (gfx950) and `gfx110X-all` (gfx1100–gfx1103; the test runner is gfx1101). |
| Test jobs | `Test <family> / Test miopenprovider` (2 shards) and `Test <family> / Test hipkernelprovider` (4 shards), each running `ctest -L ^standard$ -LE ex_gpu` on `hipdnn_integration_tests`, which runs the quick and standard levels. |
| Engines | `MIOPEN_ENGINE` (MIOpen provider, `build/bin/miopen_plugin`) and `HIP_MLOPS_ENGINE` (hip kernel provider, `build/bin/hip_kernel_provider`). These CI runs predate #16796, which replaced `HIP_MLOPS_ENGINE` with `hipkernel:BatchnormInference`; the local reference ran the new engine. |
| Code baseline | `origin/develop` at `94a668bfbfd`: the 462 captured cases of §4.6. |
| CI baseline | [Run 45343234841](https://github.com/ROCm/rocm-libraries/actions/runs/45343234841) on commit `80255e5dda1` (Linux gfx94X, gfx950): 225 cases (quick 30, standard 195). |
| Full-level run | [Run 46904271717](https://github.com/ROCm/rocm-libraries/actions/runs/46904271717) on commit `82213bd0f8b` (dispatch; Linux gfx94X, gfx950, Windows gfx110X), `pr_labels=test:miopenprovider,test:hipkernelprovider,test_filter:full`, reusing the build of run 46665136062. `ctest -L ^full$` runs all four levels. |
| Rebased full-level run | [Run 47539328771](https://github.com/ROCm/rocm-libraries/actions/runs/47539328771) on commit `6c4dd9d4666` (dispatch, after #16796), the same labels, on every family of the support matrix: Linux gfx94X, gfx950, gfx90a, gfx110X, gfx1150, gfx1151, gfx120X and Windows gfx110X, gfx1151, gfx103X. Runs `MIOPEN_ENGINE` and `hipkernel:BatchnormInference`. |
| Local reference | gfx1030 Linux, all four levels, both engines (§4.5). |

### 9.1 Findings

Coverage per level, develop (the captured cases this plan retires, §4.6) against this plan.
"All > 1" counts cases whose N, C and spatial dimensions all exceed 1. "Cells" counts the layout
and data type cells of §4.1. "Value regimes" counts the F17 regimes a level holds, the default
included. "Activations" counts ReLU variants.

| Level | Cases | Shapes | C values | Cells | Ranks | All > 1 | Upcast | Activations | Statistic dtypes | Value regimes | Probes | Plan items |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quick, develop | 27 | 4 | 2 | 8 | 3–5 | 0 | 10 | 5 | 1 | 1 | 0 | 0 |
| quick, plan | 55 | 3 | 1 | 18 | 3–5 | 55 | 6 | 6 | 2 | 1 | 3 | 19 |
| standard, develop | 195 | 13 | 5 | 18 | 3–5 | 23 | 79 | 4 | 1 | 1 | 0 | 0 |
| standard, plan | 149 | 41 | 12 | 22 | 2–6 | 126 | 24 | 7 | 3 | 3 | 25 | 39 |
| comprehensive, develop | 45 | 6 | 4 | 11 | 3–5 | 12 | 17 | 4 | 1 | 1 | 0 | 0 |
| comprehensive, plan | 637 | 79 | 15 | 18 | 3–5 | 408 | 93 | 6 | 3 | 4 | 43 | 45 |
| full, develop | 195 | 7 | 5 | 18 | 3–5 | 165 | 78 | 5 | 1 | 1 | 0 | 0 |
| full, plan | 354 | 22 | 9 | 18 | 3–5 | 349 | 48 | 4 | 1 | 1 | 0 | 21 |
| all levels, develop | 462 | 18 | 7 | 18 | 3–5 | 200 | 184 | 6 | 1 | 1 | 0 | 0 |
| all levels, plan | 1,195 | 85 | 15 | 22 | 2–6 | 938 | 171 | 7 | 3 | 6 | 71 | 69 |

Quick holds the S defaults only, so it has few shapes by design; shape breadth starts at
standard. Standard has fewer cases than develop because develop repeated the same upcast
pattern across 13 shapes; the plan keeps one upcast case per cell in standard and moves further
combinations to comprehensive (§4.1).

TheRock CI on this PR ran quick and standard (204 cases) on Linux gfx942, Linux gfx950 and
Windows gfx1101, with identical results on each and no failures. The results matched the
gfx1030 run of the same commit. Skips are the engine declines of §4.3; probes skip on both
engines. The `relu_lo0p1` cases were probes then (4 of them in these two levels); they are
claims since the rebase (§4.5).

| Level | Engine | Passed | Claim cases skipped | Probes skipped |
|---|---|---|---|---|
| quick | MIOpen | 45 | 6 (upcast) | 4 |
| quick | HIP_MLOPS | 51 | 0 | 4 |
| standard | MIOpen | 98 | 24 (upcast) | 27 |
| standard | HIP_MLOPS | 120 | 2 (`relu` slope 0) | 27 |

The CI baseline run ran 225 cases per architecture and engine: HIP_MLOPS passed 224 and skipped
1; MIOpen passed 134 and skipped 91. It had no failures.

The full-level run executed all 1,195 cases on each architecture, except 101 quick and standard
cases on Linux MIOpen. Every job failed, for reasons outside this op:

- **hip kernel provider:** the jobs hit the 30-minute job limit, because `full` runs every
  operation's cases. All batchnorm cases had run by then.
- **MIOpen provider:** the external integration suite aborted in a convolution or SDPA test.

Batchnorm results of that run:

| Architecture | Engine | comprehensive | full |
|---|---|---|---|
| gfx942, gfx950 Linux | HIP_MLOPS | 587 passed, 1 failed, 49 probes skipped | 350 passed, 2 failed, X3 failed |
| gfx942, gfx950 Linux | MIOpen | 494 passed, 1 failed, 93 skipped, 49 probes skipped | 302 passed, 2 failed, 48 skipped, X3 passed |
| gfx1101 Windows | HIP_MLOPS | 588 passed, 49 probes skipped | 352 passed, X3 failed |
| gfx1101 Windows | MIOpen | 495 passed, 93 skipped, 49 probes skipped | 304 passed, 48 skipped, X3 passed |

- **Finding 1: fp16 tolerance on gfx942 and gfx950.** Three fp16 claim cases fail on both
  engines with identical output:
  - `comprehensive` `s1_3d_i8x8x8_n2c16_fp16_cl_large`: 2 of 16,384 elements, worst
    reference −5708 against −5704.
  - `full` `m3_2d_i7x7_n32c2048_fp16_cl`: 2 of 3,211,264 elements, worst 2.064453 against
    2.066406.
  - `full` `m6_3d_i8x56x56_n2c64_fp16_cf`: 10 of 3,211,264 elements, worst −2.052734 against
    −2.050781.

  Each difference is exactly one fp16 ULP at that magnitude, and the static fp16 tolerance
  (atol = rtol = 5e-4) is smaller than one ULP there. The engines agree with each other, so the
  GPU reference rounds differently. The cases pass on gfx1101 and gfx1030. They are kept as they
  are; the tolerance choice is question 9.
- **Finding 2: 64-bit indexing (F11).** MIOpen runs both X3 cases (2,147,488,281 elements) and
  matches the CPU reference on all three architectures, so X3 is a claim (§4.2).
  `HIP_MLOPS_ENGINE` accepts X3, then fails to finalize a plan (`engine -247`) instead of
  declining (§6). Its replacement, `hipkernel:BatchnormInference`, declines X3 (rebased run below).
- **Finding 3: CI cannot run the full level for these providers today.** It needs a longer job
  limit and a fix for the aborting convolution and SDPA tests, or a filter to one op.

The rebased full-level run tested Linux gfx942, gfx950, gfx90a, gfx1101, gfx1151, gfx1200 and
gfx1201. It ran no tests on Windows, where the hipBLASLt client build failed on develop
(`matmul_gtest.cpp`, undeclared `RUN_TEST_ON_THREADS_STREAMS`), nor on Linux gfx1150, whose test
runner TheRock's runner configuration had disabled. All provider jobs except MIOpen on gfx120X
failed; apart from findings 1 and 4 below, for reasons outside this op:

- **hip kernel provider:** 22 of 24 jobs hit the 30-minute limit in the flydsl SDPA suites, which
  run after the batchnorm inference suite. The batchnorm inference suite finished in 23 of 24
  jobs, in 1 to 3 minutes.
- **MIOpen provider:** in one job on each of gfx90a, gfx942, gfx950 and gfx1151 the external
  integration suite aborted on a memory access fault in the convolution X3 case, before the
  remaining batchnorm cases of that job ran.

- **Finding 1 on the new engine.** The same three fp16 cases fail on `hipkernel:BatchnormInference`
  and MIOpen with the same differences, now on gfx90a as well as gfx942 and gfx950. They pass on
  gfx1101, gfx1151, gfx1200 and gfx1201. They stay unclaimed on gfx90a, gfx942 and gfx950 until
  question 9 is answered.
- **Finding 2 on the new engine.** `hipkernel:BatchnormInference` declines both X3 cases on every
  architecture ("does not support this graph"), so the finalize failure is gone. MIOpen passes X3
  on gfx90a, gfx942, gfx950 and gfx1101.
- **Finding 4: X3 on gfx1151.** The MIOpen test process was killed twice while running
  `full` `x3_2d_i46341x46341_n1c1_bf16_cf`. gfx1151 shares system memory with the GPU, so the
  `minimum_vram_mb` guard (§4.4) does not skip the case; the host most likely ran out of memory.
  The kill also stopped the rest of that job.

No claimed case failed. The harvest kept the cells whose gtest passed in a job that printed its
support summary, for claim cases only.

| Architecture (Linux) | MIOPEN_ENGINE | hipkernel:BatchnormInference | Source |
|---|---|---|---|
| gfx1030 | 942 | 1,120 | Local run (§4.5) |
| gfx1101 | 944 | 1,120 | Run 47539328771 |
| gfx1151 | — | 1,120 | Run 47539328771; both MIOpen jobs stopped early (finding 4 and the convolution abort) |
| gfx1200 | 469 | 278 | Run 47539328771; the gfx120X runners split the cases between gfx1200 and gfx1201, and one hip kernel job did not reach the suite |
| gfx1201 | 473 | 560 | Run 47539328771 |
| gfx90a, gfx942, gfx950 | 468 each | 1,117 each | Run 47539328771; one MIOpen job each aborted (convolution) |

That makes 11,781 claims. gfx1100, gfx1150 and every Windows target have none yet.

### 9.2 Questions

Open questions for review. Each needs an answer before the plan is final.

1. **Coverage dashboard.** How do we view the latest coverage: through the existing dashboard, or
   is there a new one?
2. **Platforms.** Which platforms does this plan target: TheRock CI, NPI pre-silicon, or both?
   Which architectures and operating systems on each?
3. **Deadline.** What is the deadline or tapeout date for this task?
4. **Golden references and DVC.** §5 selects G1–G15, but no golden data exists yet. Who generates
   it, on which reference, and is it stored through DVC like the other golden data?
5. **Tier categorization.** Is the split of tests across quick, standard, comprehensive and full
   in §4.1 right? Which tests matter most in each tier?
6. **Matrix cases.** Which tensors, shapes, strides and depths (ranks) must the matrix cover?
   §2 and §3 list what the plan uses today.
7. **Support claims.** Claims exist for eight Linux architectures (11,781, §9.1). Windows,
   gfx1100 and gfx1150 have none: the rebased run could not test them. MIOpen claims on gfx90a,
   gfx942, gfx950 and gfx1151 are partial because other operations' tests aborted the suite.
   Unclaimed cases report `unclaimed_support`, and a regression there would not fail CI. Which
   architectures need complete claims: those TheRock tests on a pull request (gfx942, gfx950,
   Windows gfx1101), or every target of the support matrix? Should X3 skip on GPUs that share
   system memory (finding 4)?
8. **Coverage in CI.** PR CI runs quick and standard only: 204 cases per architecture and engine,
   against 222 captured cases on develop (§9.1). Those 204 cases cover 41 distinct shapes against
   13, 181 cases with N, C and spatial all greater than 1 against 23, and 28 probes against none.
   Comprehensive and full (991 cases) ran twice in CI, in dispatched full-level runs that could
   not finish for other operations (§9.1).
   Is this coverage enough to gate PRs, and when do comprehensive and full run nightly and weekly?
9. **fp16 tolerance.** On gfx90a, gfx942 and gfx950, three fp16 claim cases differ from the GPU
   reference by one fp16 ULP, beyond the static tolerance (§9.1, finding 1). Should we add
   calibrated per-case overrides in the engine TOMLs, or switch batchnorm inference to the
   dynamic tolerance (`calculateBatchnormInferenceTolerance`)?
