# hipDNN GPU Reference Implementation - Operation Support

This document provides an overview of the operations currently supported by the GPU reference
implementation in the hipDNN integration test project (`dnn-providers/integration-tests/`) and the
details of their implementation support.

> [!IMPORTANT]
> ⚠️ **The GPU Reference Implementation is for testing and validation purposes only.** It exists to
> produce ground-truth results for the integration tests, favors simplicity over performance, and
> is not a production engine.

> [!NOTE]
> A CPU-based reference implementation lives in the hipDNN Test SDK. See
> [CPU Reference Implementation - Operation Support](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md) for the operations it covers.
> The two implementations cover different sets of operations; see
> [CPU and GPU Coverage Comparison](#cpu-and-gpu-coverage-comparison).

## Purpose

The GPU Reference Implementation serves as:
- **Oracle for graph-only bundles**: Provides the expected output when a bundle carries no golden data
- **Fast alternative to the CPU reference**: Runs the same shapes in milliseconds where the scalar CPU reference takes seconds to minutes
- **Device-side validation**: Compares engine output with the reference on the GPU, without copying large tensors to the host

## Architecture

| Component | Location | Role |
|-----------|----------|------|
| `gpu-ref` library | `gpu-ref/` | `GpuFpReference*` classes that launch the reference kernels. Kernel sources (`gpu-ref/kernels/`) are embedded at build time and compiled with hipRTC on first use; compiled kernels are cached per source, defines and function. |
| GPU graph executor | `src/harness/gpu-graph-executor/` | `GpuReferenceGraphExecutor` executes a serialized graph node by node. A node is accepted only if a plan builder is registered for its **signature key** (operation + datatypes) and that builder's `isApplicable` check passes. |
| Validators | `gpu-ref/include/hipdnn-gpu-ref/` | Device-side tensor comparison: `GpuFpReferenceValidation` (allclose), `GpuFpReferenceRmsValidation` (RMS error) and `GpuIntReferenceValidation` (integer), created through `GpuReferenceValidationFactory`. |

The executor requires device memory (`requiresDeviceMemory()` is `true`). A node type the executor does
not handle raises a `ReferenceCapabilityError`; the harness treats that as "this reference declines the
graph" and moves on to the next oracle.

### Selecting the GPU reference

| Mechanism | Behavior |
|-----------|----------|
| `--verification-mode gpu` (`HIPDNN_TEST_VERIFICATION_MODE`) | Verify bundles on the GPU reference only; **FAIL** if it cannot run the op |
| `--verification-mode auto` (default) | golden, then GPU reference, then CPU reference |
| `--reference-executor gpu\|cpu` | Selects the reference for C++ graph tests |
| `--validator auto\|cpu\|gpu` | Selects where the comparison runs. `auto` follows the reference, so GPU-reference output is compared on the device |

See the [integration test README](../README.md#verification-modes) for the full description.

## Current Operation Support

The following table lists the operations currently executable through the GPU graph executor:

| Operation | Datatypes | Layouts | Implementation | Notes |
|-----------|-----------|---------|----------------|-------|
| Convolution Forward | FP16, BFP16, FP32 | Stride-based | GPU Reference | 1D, 2D and 3D spatial; FP32 output with FP16/BFP16 inputs also registered |
| Convolution Backward Data | FP16, BFP16, FP32 | Stride-based | GPU Reference | FP32 compute for all datatypes |
| Convolution Backward Weights | FP16, BFP16, FP32 | Stride-based | GPU Reference | FP32 compute for all datatypes |
| Matmul | FP16, BFP16, FP32 | Stride-based | GPU Reference | FP32 inputs with FP16/BFP16 output also registered |
| BatchNorm Forward Inference | FP16, BFP16, FP32 | Stride-based | GPU Reference | Mean and variance are required inputs |
| BatchNorm Forward Inference with Variance | FP16, BFP16, FP32 | Stride-based | GPU Reference | Same signatures as BatchNorm Forward Inference |
| BatchNorm Forward Training | FP16, BFP16, FP32 | Stride-based | GPU Reference | Mean/variance outputs optional |
| BatchNorm Backward | FP16, BFP16, FP32 | Packed channel-first or channel-last | GPU Reference | Saved mean/inv-variance optional; FP32 compute and scale/bias gradients |
| BlockScale Quantize / Dequantize | FP4 E2M1, FP6 E2M3/E3M2, FP8 E4M3/E5M2, FP16, BFP16, FP32 | Stride-based | GPU Reference | Compact MX formats use FP8 E8M0 scales; FP32 compute |
| Layernorm Forward | FP16, BFP16, FP32 | Stride-based | GPU Reference | Mean/inv-variance outputs optional |
| Layernorm Backward | FP16, BFP16, FP32 | Stride-based | GPU Reference | Mean/inv-variance optional |
| RMSNorm Forward | FP16, BFP16, FP32 | Stride-based | GPU Reference |  |
| RMSNorm Backward | FP16, BFP16, FP32 | Stride-based | GPU Reference |  |
| Reduction | FP16, BFP16, FP32 | Stride-based | GPU Reference | FP32 or FP64 compute; see [Reduction Modes](#reduction-modes) |
| Resample Forward | FP16, BFP16, FP32 | Stride-based | GPU Reference | FP32 compute; MAXPOOL may produce INT32 indices |
| Resample Backward | FP16, BFP16, FP32 | Stride-based | GPU Reference | FP32 compute; MAXPOOL requires INT32 indices |
| SDPA Forward (dense) | FP16, BFP16, FP32, FP8 (E4M3, E5M2 and their FNUZ forms) | Op-defined | GPU Reference | See [SDPA Restrictions](#sdpa-restrictions) |
| SDPA Forward (ragged) | Native: BFP16, FP8 E4M3; other dtypes through the dense rewrite | Op-defined | GPU Reference | Selected when a Q/K/V/O tensor carries a `ragged_offset` |
| SDPA Backward | FP16, BFP16, FP32 | Op-defined | GPU Reference | dQ/dK/dV and dBias; LSE (rank 3 or 4); bias, band, padding, GQA, Dqk != Dv, explicit-mask dropout, Philox dropout with an `rng_dump` output, sink with or without `dsink` (FLOAT, or BFLOAT16/HALF equal to Q's data type; fp32 accumulation), ALiBi; `is_deterministic_algorithm` accepted (fixed-order kernels), `max_total_seq_len_q/kv` not read; ragged through the dense rewrite |
| Pointwise Unary | FP16, BFP16, FP32 | All | GPU Reference | See [Pointwise Modes](#pointwise-modes) |
| Pointwise Binary | FP16, BFP16, FP32 (INT32 for CMP_GT) | All | GPU Reference | See [Pointwise Modes](#pointwise-modes) |
| Pointwise Ternary | FP16, BFP16, FP32, INT32 (BOOLEAN mask) | All | GPU Reference | BINARY_SELECT; see [Pointwise Modes](#pointwise-modes) |

### Not Yet Supported by the GPU Graph Executor

| Operation | Executor behavior | `gpu-ref` library |
|-----------|-------------------|-------------------|
| MoE Grouped Matmul (forward and backward) | "Unsupported node type" error | None |
| Pointwise modes the GPU lacks (see [Pointwise Modes](#pointwise-modes)) | Not applicable (plan builders reject the mode) | Not implemented |
| Custom operations | `ReferenceCapabilityError` | None |

Operations with a `gpu-ref` library entry but no executor plan can be called directly from C++ code
but are not reachable through graph-level verification.

## Implementation Details

### Convolution and Matmul Operations

| Operation | Plan Builder | Signature Key | Description |
|-----------|-------------|---------------|-------------|
| Convolution Forward | `GpuConvolutionFwdPlanBuilder` | `GpuConvolutionFwdSignatureKey` | Forward convolution |
| Convolution Backward Data | `GpuConvolutionBwdPlanBuilder` | `GpuConvolutionBwdSignatureKey` | Data gradient (dgrad) |
| Convolution Backward Weights | `GpuConvolutionWrwPlanBuilder` | `GpuConvolutionWrwSignatureKey` | Weight gradient (wgrad) |
| Matmul | `GpuMatmulPlanBuilder` | `GpuMatmulSignatureKey` | Generic matrix multiplication |

### BlockScale Operations

Quantize and dequantize support matching input/output dimensions of rank 1 to 5,
with independent input, output and scale strides. Block sizes must be positive;
scale dimensions must match the block partition. Quantize defaults to the last
axis when `axis` is absent. Dequantize aligns its block-size vector to the trailing
dimensions and supports `is_negative_scale`.

Both GPU plans decline runtime pass-by-value operands, which are host pointers
rather than device buffers. HIP FP4/FP6/FP8 headers are needed at run time only for
block-scale kernels; other GPU reference kernels remain self-contained.

### BatchNormalization Operations

| Operation | Plan Builder | Signature Key | Description |
|-----------|-------------|---------------|-------------|
| BatchNorm Forward Inference | `GpuBatchnormFwdInfPlanBuilder` | `GpuBatchnormFwdInfSignatureKey` | Inference-mode forward pass |
| BatchNorm Forward Inference with Variance | `GpuBatchnormFwdInfVariancePlanBuilder` | `GpuBatchnormFwdInfVarianceSignatureKey` | Inference-mode with variance forward pass |
| BatchNorm Forward Training | `GpuBatchnormFwdTrainPlanBuilder` | `GpuBatchnormFwdTrainSignatureKey` | Training-mode forward pass with statistics |
| BatchNorm Backward | `GpuBatchnormBwdPlanBuilder` | `GpuBatchnormBwdSignatureKey` | Input, scale and bias gradients, with optional saved statistics |

BatchNorm backward registers seven `(dy, x, dx)` combinations: `(FP32, FP32, FP32)`,
`(FP16, FP16, FP16)`, `(BFP16, BFP16, BFP16)`, `(FP16, FP16, FP32)`,
`(BFP16, BFP16, FP32)`, `(FP32, BFP16, BFP16)` and `(FP32, FP16, FP16)`.
Scale, scale/bias gradients, saved statistics and compute use FP32. Without saved statistics,
the operation computes mean and variance internally. Tensor dimensions and layouts are validated
by the operation at execution time, not by the graph plan's applicability check.

The direct `GpuFpReferenceBatchnorm::backward` API also supports FP64 data and compute.
Its compute type defaults to the mean/variance type, as in the other BatchNorm operations.
Backward compute must be FP32 or FP64; callers using FP16 or BFP16 statistics must explicitly
select FP32 compute.

### Normalization Operations

| Operation | Plan Builder | Signature Key | Description |
|-----------|-------------|---------------|-------------|
| Layernorm Forward | `GpuLayernormFwdPlanBuilder` | `GpuLayernormFwdSignatureKey` | Layer normalization forward pass |
| Layernorm Backward | `GpuLayernormBwdPlanBuilder` | `GpuLayernormBwdSignatureKey` | Layer normalization gradients |
| RMSNorm Forward | `GpuRMSNormFwdPlanBuilder` | `GpuRMSNormFwdSignatureKey` | RMS normalization forward pass |
| RMSNorm Backward | `GpuRMSNormBwdPlanBuilder` | `GpuRMSNormBwdSignatureKey` | RMS normalization gradients |

### Reduction and SDPA Operations

| Operation | Plan Builder | Signature Key | Description |
|-----------|-------------|---------------|-------------|
| Reduction | `GpuReductionPlanBuilder` | `GpuReductionSignatureKey` | Reduction over the requested dimensions |
| SDPA Forward (dense) | `GpuSdpaFwdPlanBuilder` | `GpuSdpaFwdSignatureKey` | Scaled dot-product attention forward pass |
| SDPA Forward (ragged) | `GpuSdpaRaggedFwdPlanBuilder` | `GpuSdpaRaggedFwdSignatureKey` | Packed (ragged) attention forward pass |
| SDPA Backward | `GpuSdpaBwdPlanBuilder` | `GpuSdpaBwdSignatureKey` | Scaled dot-product attention gradients (dQ, dK, dV, dBias) |

### Resample Operations

| Operation | Plan Builder | Signature Key | Description |
|-----------|-------------|---------------|-------------|
| Resample Forward | `GpuResampleFwdPlanBuilder` | `GpuResampleFwdSignatureKey` | Forward resampling with MAXPOOL or AVGPOOL modes |
| Resample Backward | `GpuResampleBwdPlanBuilder` | `GpuResampleBwdSignatureKey` | Backward resampling with MAXPOOL or AVGPOOL modes |

Both plans support ZERO_PAD and NEG_INF_PAD. Index tensors are supported only for MAXPOOL:
forward indices are optional, while backward MAXPOOL requires indices. AVGPOOL uses no index tensor.

### Pointwise Operations

| Operation Type | Plan Builder | Signature Key | Supported Operations |
|----------------|-------------|---------------|---------------------|
| Unary Operations | `GpuPointwiseUnaryPlanBuilder` | `GpuPointwiseSignatureKey` | IDENTITY, ABS, NEG, RELU_FWD, SIGMOID_FWD, TANH_FWD, GELU_FWD, GELU_APPROX_TANH_FWD, SWISH_FWD, EXP, LOG, SQRT, RSQRT, RECIPROCAL, SIN, TAN, ERF, CEIL, FLOOR, ELU_FWD, SOFTPLUS_FWD |
| Binary Operations | `GpuPointwiseBinaryPlanBuilder` | `GpuPointwiseSignatureKey` | ADD, SUB, MUL, MAX_OP, MIN_OP, RELU_BWD, SIGMOID_BWD, TANH_BWD, CMP_GT (BOOLEAN output) |
| Ternary Operations | `GpuPointwiseTernaryPlanBuilder` | `GpuPointwiseSignatureKey` | BINARY_SELECT (BOOLEAN mask) |

## Operation Restrictions

### Pointwise Modes

The GPU executor accepts a subset of the pointwise modes the CPU reference implements.

| Group | GPU modes | Modes the CPU reference has that GPU lacks |
|-------|-----------|---------------------------------------------|
| Unary | IDENTITY, ABS, NEG, RELU_FWD, SIGMOID_FWD, TANH_FWD, GELU_FWD, GELU_APPROX_TANH_FWD, SWISH_FWD, EXP, LOG, SQRT, RSQRT, RECIPROCAL, SIN, TAN, ERF, CEIL, FLOOR, ELU_FWD, SOFTPLUS_FWD | LOGICAL_NOT, GEN_INDEX |
| Binary | ADD, SUB, MUL, MAX_OP, MIN_OP, CMP_GT, RELU_BWD, SIGMOID_BWD, TANH_BWD | DIV, ADD_SQUARE, CMP_EQ, CMP_NEQ, CMP_GE, CMP_LT, CMP_LE, LOGICAL_AND, LOGICAL_OR, GELU_BWD, GELU_APPROX_TANH_BWD, SWISH_BWD, ELU_BWD, SOFTPLUS_BWD |
| Ternary | BINARY_SELECT | - |

The names are the `PointwiseMode` values of the serialized graph. The frontend spells `MAX_OP` and `MIN_OP` as
`PointwiseMode::MAX` and `PointwiseMode::MIN`.

**Datatype tuples.** The signature key holds the datatypes of the inputs, the output and the compute type, and
no mode: the plan builders switch on it, so every mode of an arity accepts every tuple of that arity's table.
The compute type is FP32 unless the table says otherwise.

Unary modes:

| Input | Output |
|-------|--------|
| FP32 | FP32 |
| FP16 | FP16 |
| BFP16 | BFP16 |
| FP16 | FP32 |
| BFP16 | FP32 |
| FP32 | FP16 |
| FP32 | BFP16 |
| FP16 | BFP16 |
| BFP16 | FP16 |

Binary arithmetic and backward modes:

| First input | Second input | Output | Compute |
|-------------|--------------|--------|---------|
| FP32 | FP32 | FP32 | FP32 |
| FP16 | FP16 | FP16 | FP32 |
| BFP16 | BFP16 | BFP16 | FP32 |
| FP16 | FP16 | FP32 | FP32 |
| BFP16 | BFP16 | FP32 | FP32 |
| BFP16 | FP16 | FP32 | FP32 |
| FP16 | BFP16 | FP32 | FP32 |
| BFP16 | FP16 | FP16 | FP32 |
| FP16 | BFP16 | BFP16 | FP32 |
| BFP16 | FP16 | BFP16 | FP32 |
| FP16 | BFP16 | FP16 | FP32 |
| FP16 | FP16 | FP16 | FP16 |
| BFP16 | BFP16 | BFP16 | BFP16 |
| FP16 | FP32 | FP32 | FP32 |
| BFP16 | FP32 | FP32 | FP32 |
| FP32 | FP16 | FP32 | FP32 |
| FP32 | BFP16 | FP32 | FP32 |
| FP32 | FP16 | FP16 | FP32 |
| FP32 | BFP16 | BFP16 | FP32 |

`CMP_GT` takes a `BOOLEAN` output and FP32 compute: same-type FP32, FP16, BFP16 and INT32 operands, the mixes of
FP32, FP16 and BFP16 operands, and nothing else. Two integer operands compare exactly, not through the compute
type. No other binary mode accepts a `BOOLEAN` output.

`BINARY_SELECT` computes `mask ? input0 : input1` with a `BOOLEAN` mask and FP32 compute. Input0, input1 and the
output have one type, FP32, FP16, BFP16 or INT32, and each of the three inputs broadcasts independently.

`MAX_OP` and `MIN_OP` follow the CPU reference's `std::max` and `std::min`: a NaN first operand propagates and a
NaN second operand is dropped.

There are no `FP64` or `FP8` tensors, `INT32` appears only in `CMP_GT` and `BINARY_SELECT`, and `BOOLEAN` only
as the `CMP_GT` output or the select mask, so no logical modes, no `GEN_INDEX` and no `BOOLEAN` select data. The
CPU reference registers those.

**Mixed-datatype tuples.** The GPU reference registers the mixes the CPU reference does not: unary conversions
that widen a 16-bit input to FP32 or go between FP16 and BFP16, and arithmetic binary nodes that mix FP16 with
BFP16 (the CPU reference mixes them only in `CMP_GT`). See the
[CPU document](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#pointwise-restrictions) for the
other direction.

**Compute datatype.** The kernels compute in the node's compute type, which has to match a tuple: FP32, or
the operand's own type for the FP16 and BFP16 tuples above. The CPU reference also registers FP64 compute and an
FP32 operand beside a 16-bit one computed in the 16-bit type and written as FP32, which a convolution with a bias
add produces. A graph with such a node runs on the CPU reference.

**Parameters.** `relu_lower_clip`, `relu_upper_clip` and `relu_lower_clip_slope` apply to `RELU_FWD` and
`RELU_BWD`, `swish_beta` to `SWISH_FWD`, `elu_alpha` to `ELU_FWD` and `softplus_beta` to `SOFTPLUS_FWD`. A
parameter a mode does not use is ignored, as in the CPU reference.

**Shapes and layouts.** Every tensor is addressed through its own strides, and every input broadcasts to the
output. The kernels address at most 5 dimensions (`GpuReferencePointwise::MAX_DIMS`). A node whose output is
deeper is declined in `isApplicable`, which is a capability miss: the default `auto` verification chain moves
on to the CPU reference, and `--verification-mode gpu` fails the bundle, as it does for any op the GPU cannot
run. The node never reaches the kernel launch, which would throw.

A pointwise node with a runtime pass-by-value operand is rejected, as are Convolution Forward, Backward Data and
Backward Weights nodes with such an operand.

`TestPointwiseReferenceParity` (`tests/TestGpuPointwiseSignatureKey.cpp`) asks both executors about every mode
and datatype tuple either registry can express, and fails when the two differ in a way `knownGaps()` does not list
or when a listed difference no longer exists. Update these two documents together with `knownGaps()`.
`TestGpuPointwiseExecutorDevice` in the same file runs one mode of every unary and binary datatype tuple the GPU registers
on the device and compares the result with the CPU reference.

### Reduction Modes

`ADD`, `AVG`, `AMAX`, `NORM1`, `NORM2`, `MUL`, `MUL_NO_ZEROS`, `MIN_OP`, `MAX_OP`. Compute type is `FP32` or `FP64`.

### SDPA Restrictions

Design, the full feature table for both references, and how they are tested:
[SdpaReferenceImplementations.md](../../../projects/hipdnn/docs/SdpaReferenceImplementations.md).

| Feature | Dense SDPA Forward | Ragged SDPA Forward |
|---------|--------------------|---------------------|
| Log-sum-exp `stats` output | Supported | Supported (`FP32`): dense `[B, H, Sq, 1]`, or ragged with its own `INT32` `ragged_offset` in any layout the ragged container accepts (`[H, T]` or `[T, H]`), with Q's per-batch lengths |
| Variable sequence lengths (`seq_len_q` / `seq_len_kv`, padding) | Supported: both INT32 tensors, one value per batch; matches the CPU reference | Supported, both or neither: they bound the per-batch lengths. Without them each `ragged_offset` block, clamped to `S_max`, is the length |
| Cumulative sequence lengths (`cu_seq_len_q` / `cu_seq_len_kv`, cuDNN 9.24+, 9.25+ when mixed with `seq_len_*` on the other side; forward only) | Supported: INT32 `[B + 1, 1, 1, 1]` with stride 1; requires `padding_mask = true` and a length tensor on both sides (`cu_seq_len_*` or `seq_len_*`); effective length `clamp(cu[b + 1] - cu[b], 0, S_max)` | Supported under the same validation rules (native and through the dense rewrite) |
| FP8 (descale) inputs | `FP8_E4M3`, `FP8_E5M2` and their FNUZ forms, with `BFP16` output; requires all three `FLOAT` Q/K/V descales (scalar or `[B, H_kv, 1, 1]`; a paged K or V needs a scalar), rejected for other inputs. Q/K/V are dequantized on the device first, as in the CPU reference. cuDNN `sdpa_fp8` softmax and output scaling (`scale_s` with `descale_s`, `scale_o`, `amax_s`, `amax_o`; one-element `FLOAT`; not with dropout) as in the CPU reference (SEM-024); `BFP16` or input-format FP8 output | `FP8_E4M3` with `BFP16` output. Optional `FLOAT` Q/K/V descales (scalar `[1]` or per KV head `[B, H_kv, 1, 1]`) for any registered dtype; softmax descale, softmax/output scales and amax go through the dense rewrite |
| Paged KV cache (cuDNN layout; requires both seq_len tensors) | Supported: K/V read in place through INT32 page tables, as the CPU reference (SEM-009) | Through the dense rewrite (ragged Q over paged K/V) |
| ALiBi (`alibi_mask`) | Supported: cuDNN slopes, `(skv - sq) * slope(h)` added after the bias; needs top-left causal (`right_bound = 0`) (SEM-021) | Through the dense rewrite |
| `padding_mask` without both length tensors (`seq_len_q/kv` or `cu_seq_len_q/kv`) | Not supported | Not supported |
| Attention sink (`sink_token`, FLOAT or Q's data type (the graph I/O data type when Q's is unset), [1, H, 1, 1]; backward `dsink_token` with the sink's dtype) | Supported | Through the dense rewrite |
| Dropout with an explicit mask (`dropout_mask` + `dropout_scale`; backward `dropout_scale_inv`) | Supported (forward and backward) | Through the dense rewrite |
| Diagonal band (`left_bound`, `right_bound`, `diagonal_alignment`) | cuDNN semantics: `left_bound = L` keeps L keys up to and including the diagonal, `right_bound = R` keeps R keys past it; `left_bound = 0` is rejected | Same (band anchored per the ragged batch's lengths) |
| Philox dropout (`dropout_probability`, seed, offset) | Supported only with an `rng_dump` output, as in the CPU reference; the backward takes its own `rng_dump` output under the same rule | Through the dense rewrite (same rule) |
| Block-sparse attention (`block_mask`, UINT8, one bit per 128 x 128 tile; SEM-025) | Supported, as in the CPU reference | Through the dense rewrite (below) |
| Softmax max / sum-exp stats outputs (cuDNN `Max`, `Sum_exp`) | Supported, as in the CPU reference | Through the dense rewrite (below) |
| Additive attention bias (`attn_mask`) | Supported, as in the CPU reference | Through the dense rewrite |

The ragged plan requires RFC-0014 tensors with logical `[B, H, S, D]` dims, an `INT32` `ragged_offset`
aux on every primary, and strides the ragged container accepts: token-major, head-major, a padded token
stride, and shifted or non-monotonic origins with `seq_len`. The container rejects layouts that alias. Applicability sees only graph attributes, not offset values: layouts that depend on the values are rejected when the tensor is built (bundle load), or with `std::invalid_argument` at execute for callers passing raw pointers.
Per-batch lengths come from `seq_len_q/kv` or `cu_seq_len_q/kv` when bound (both sides when
cumulative or with `padding_mask`, else both or neither for `seq_len_*`), else from the
`ragged_offset` blocks clamped to `S_max`. A node is keyed as ragged when any of
its Q/K/V/O tensors has a `ragged_offset`. The ragged plan needs all four to be ragged, and the dense
plan rejects any ragged tensor. So a partly ragged node is declined by both plans and goes to the dense
rewrite. The CPU reference keys and gates ragged nodes the same way. "Through the dense rewrite" in the
table means the native ragged plan declines the feature and the executor runs the graph through the dense
rewrite (below) under the dense column's rules.

Ragged graphs the native ragged plan declines, and ragged backward graphs, run through the dense
rewrite (`RaggedSdpaDensify.hpp`, shared with the CPU reference; the GPU executor stages the packed buffers
through the host): the packed tensors are unpacked into dense padded ones with the
per-batch lengths (`seq_len` when supplied, else the offset blocks) as `seq_len_q/kv`, the dense plan runs,
and the outputs are packed back. They therefore support everything the dense forward column and the SDPA
Backward row list. The rewrite serves `Max` and `Sum_exp` (bound by `seq_len_q`), `INT64` offsets and
ragged Q over non-ragged paged K/V; it declines a `ragged_offset` on a paged K/V container.

## Validators

`GpuReferenceValidationFactory` creates the validators the harness uses when the GPU reference is the
oracle:

| Factory | Validator | Datatypes |
|---------|-----------|-----------|
| `createGpuAllCloseValidator` | `GpuFpReferenceValidation<T>` (allclose, on the device) | FP32, FP16, BFP16, FP64 |
| `createGpuAllCloseValidator` | `GpuIntReferenceValidation<T>` (exact match) | INT8, UINT8, INT32 |
| `createGpuRmsValidator` | `GpuFpReferenceRmsValidation<T>` (relative RMS error, on the device) | FP32, FP16, BFP16, FP64 |

Unsupported datatypes throw. `[[validator_overrides]]` of type `allclose_matching_infinities` have only a
host validator.

## CPU and GPU Coverage Comparison

| Operation | CPU reference | GPU reference |
|-----------|:-------------:|:-------------:|
| BatchNorm Forward Inference | Yes | Yes |
| BatchNorm Forward Inference with Variance | Yes | Yes |
| BatchNorm Forward Training | Yes | Yes |
| BatchNorm Backward | Yes | No (library only) |
| Convolution Forward | Yes | Yes |
| Convolution Backward Data | Yes | Yes |
| Convolution Backward Weights | Yes | Yes |
| Matmul | Yes | Yes |
| MoE Grouped Matmul (forward, backward) | Yes | No |
| Layernorm Forward / Backward | Yes | Yes |
| RMSNorm Forward / Backward | Yes | Yes |
| Reduction | Yes | Yes |
| Resample Forward | Yes | Yes |
| Resample Backward | Yes | Yes |
| SDPA Forward | Yes (FP8 E4M3, E5M2 and their FNUZ forms; variable seq. len.; ragged BFP16 and FP8 E4M3 native, other dtypes through the dense rewrite) | Yes (dense incl. FP8 E4M3, E5M2 and their FNUZ forms and variable seq. len.; ragged incl. FP8 E4M3) |
| SDPA Backward | Yes | Yes (dense; ragged through the dense rewrite) |
| BlockScale Quantize / Dequantize | Yes | Yes |
| Pointwise Unary | Yes (incl. IDENTITY, the math, ELU, softplus, logical and GEN_INDEX modes) | Yes (incl. IDENTITY, the math, ELU and softplus modes; not logical or GEN_INDEX) |
| Pointwise Binary | Yes (arithmetic, comparison, logical and backward modes, incl. MAX_OP, MIN_OP, CMP_GT) | Yes (ADD, SUB, MUL, MAX_OP, MIN_OP, CMP_GT and the three backward modes) |
| Pointwise Ternary | Yes (BINARY_SELECT) | Yes (BINARY_SELECT) |

## Operations Required of the GPU Reference in Bundle Verification

Support above is what the executor *can* run. The bundle harness additionally keeps a required-op set per
reference (`gpuSupportedOps()` in `src/harness/reference-validation/ReferenceOpCoverage.cpp`). A bundle
is verified against the GPU reference only when every node type in its graph is in that set;
otherwise the GPU lane reports `OUTSIDE_OP_SET` for it. The set is currently **Convolution Forward** and
**SDPA** (forward and backward), so it is narrower than the table above. The CPU reference set is documented in
[CPU Reference Implementation - Operation Support](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#use-in-the-integration-tests).

Pointwise is not in the set because the GPU reference still lacks pointwise graphs the CPU reference takes (see
[Pointwise Modes](#pointwise-modes)), which is why a Convolution Forward + Pointwise bundle reports
`OUTSIDE_OP_SET` for the GPU lane. `TestPointwiseReferenceParity` requires adding `PointwiseAttributes` to the
set as soon as the last of those gaps closes, and fails if it is added before.

## Legend

### Datatypes
- **FP16**: Half-precision floating point (16-bit)
- **BFP16**: Brain floating point (16-bit)
- **FP32**: Single-precision floating point (32-bit)
- **FP64**: Double-precision floating point (64-bit), reduction compute type only
- **FP8 E4M3**: 8-bit floating point (OCP, and the gfx942 FNUZ encoding for dense SDPA), SDPA forward inputs only
- **INT8, UINT8, INT32**: Integer datatypes, validators only

### Layouts
- **Stride-based**: Tensors are addressed through their dims and strides; the reference checks that the tensors of a node use consistent layouts
- **All**: Any stride layout; the operation does not constrain dimension ordering
- **Op-defined**: Dimension ordering is fixed by the operation's definition, not by a layout name

> **Note:** Layout names (NCHW, NHWC, etc.) describe the **memory layout** controlled by strides. See the
> [Porting Guide](../../../projects/hipdnn/docs/PortingGuide.md#tensor-dimensions-and-layouts) for details.

### Implementation
- **GPU Reference**: hipRTC-compiled GPU kernels used as a validation oracle

## Related Documentation

- [Integration Tests README](../README.md) - Bundles, verification modes and validators
- [Support Claim Enforcement](./support-claim-enforcement.md) - How engine support claims are verified
- [CPU Reference Implementation - Operation Support](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md) - CPU counterpart in hipDNN
- [hipDNN Operation Support](../../../projects/hipdnn/docs/OperationSupport.md) - Central hub for hipDNN operation support
