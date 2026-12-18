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
| GPU graph executor | `src/harness/gpu-graph-executor/` | `GpuReferenceGraphExecutor` executes a serialized graph node by node. Plans are keyed by operation: `detail::GpuOperationSignatureKey` (`detail/GpuOperationSignatureKey.hpp`) holds the node attribute type, plus a `RAGGED` variant that tells the ragged SDPA plan from the dense one, and its `getPlanBuilders()` is the one registration list. A node is accepted only if a plan builder is registered for its operation and that builder's `isApplicable` check passes. `isApplicable` asks the operation's shared data-type rule (see [Data-Type Rules](#data-type-rules)) and then applies the builder's own mode and feature limits. Tensor data types are read from the graph at run time and passed to HipRTC (`hipRtcTypeName`, `gpu-ref/include/hipdnn-gpu-ref/detail/HipRtcTypeName.hpp`); nothing registers data-type combinations. |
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
| `--reference-compute float\|graph` (`HIPDNN_TEST_REFERENCE_COMPUTE`) | Selects the precision of nodes whose compute type is a floating-point type narrower than FP32 (FP16, BFP16, FP8, FP6, FP4), for both references; see [Compute precision](#compute-precision) |
| `--validator auto\|cpu\|gpu` | Selects where the comparison runs. `auto` follows the reference, so GPU-reference output is compared on the device |

See the [integration test README](../README.md#verification-modes) for the full description.

## Current Operation Support

The following table lists the operations currently executable through the GPU graph executor:

| Operation | Datatypes | Layouts | Implementation | Notes |
|-----------|-----------|---------|----------------|-------|
| Convolution Forward | Float storage + FP64, or INT8/UINT8 inputs with INT32/INT8/FLOAT output (INT32 compute), each tensor independent | Stride-based | GPU Reference | Rule: `ConvolutionRules.hpp`; 1D/2D/3D fast kernels + 4D+ arbitrary spatial `Nd` kernels; `CROSS_CORRELATION` and `CONVOLUTION` (filter flip; `UNSET` declined); channel/group divisibility checks |
| Convolution Backward Data | Same as Convolution Forward | Stride-based | GPU Reference | Rule: `ConvolutionRules.hpp`; 1D/2D/3D fast kernels + 4D+ arbitrary spatial `Nd` kernels; `CROSS_CORRELATION` and `CONVOLUTION`; channel/group divisibility checks |
| Convolution Backward Weights | Same as Convolution Forward | Stride-based | GPU Reference | Rule: `ConvolutionRules.hpp`; 1D/2D/3D fast kernels + 4D+ arbitrary spatial `Nd` kernels; `CROSS_CORRELATION` and `CONVOLUTION`; channel/group divisibility checks |
| Matmul | Float storage, each tensor independent | Stride-based | GPU Reference | Rule: `MatmulRules.hpp`; arbitrary rank >= 2, batch dims broadcast, grid-stride batch loop; stride/PBV validation |
| MoE Grouped Matmul Forward | Float storage, each tensor independent; INT32 routing tensors | Stride-based | GPU Reference | Rule: `MatmulRules.hpp`; `NONE`, `GATHER`, `SCATTER`, `top_k`, multi-batch (`G = B * E`), arbitrary weight strides |
| MoE Grouped Matmul Backward | Float storage, each tensor independent; INT32 `first_token_offset` | Stride-based | GPU Reference | Rule: `MatmulRules.hpp`; `dweight` gradient with arbitrary `dweight` strides |
| BatchNorm Forward Inference | Data: float storage; scale/bias, statistics: FP32, FP16, BFP16 | Packed channel-first or channel-last, rank 3 to 5, y in the layout of x | GPU Reference | Rule: `BatchnormRules.hpp`; mean and variance are required inputs; ragged guards and `W == 1` non-canonical stride handling |
| BatchNorm Forward Inference with Variance | Same as inference | Packed channel-first or channel-last, rank 3 to 5, y in the layout of x | GPU Reference | Rule: `BatchnormRules.hpp`; runtime/baked PBV `epsilon`, ragged guards, `W == 1` non-canonical stride handling, `1/sqrt` rounding parity |
| BatchNorm Forward Training | Data: float storage; scale/bias, statistics, running statistics: FP32, FP16, BFP16 | Stride-based | GPU Reference | Rule: `BatchnormRules.hpp`; runtime/baked PBV `epsilon`/`momentum`, ragged guards, Welford `double` accumulation, `±inf` running mean handling; see [BatchNormalization Operations](#batchnormalization-operations) |
| BatchNorm Backward | Data: float storage; scale and its gradients, saved statistics: FP32, FP16, BFP16 | Packed channel-first or channel-last | GPU Reference | Rule: `BatchnormRules.hpp`; saved mean/inv-variance optional as a pair; Welford `double` accumulation |
| BlockScale Quantize / Dequantize | FP32, FP16, BFP16, FP8, FP6 E2M3/E3M2, FP4 E2M1; FP8 E8M0 scales | Stride-based | GPU Reference | Rule: `BlockScaleRules.hpp`; arbitrary rank >= 1; padded scale tensors (`scaleDims >= ceil(xDims / block)`); packed FP4/FP6 device ABI; `transpose` frontend stride-inference contract; self-contained MX codecs; FP32 compute |
| Layernorm Forward | Data: float storage; scale/bias, mean/inv-variance: FP32, FP16, BFP16 | Stride-based (arbitrary non-packed) | GPU Reference | Rule: `LayernormRules.hpp`; arbitrary rank >= 1; runtime PBV `epsilon`; `double` accumulation for float/double compute; scale = bias; mean = inv-variance; mean/inv-variance outputs optional |
| Layernorm Backward | Data: float storage; scale and its gradients, statistics: FP32, FP16, BFP16 | Stride-based (arbitrary non-packed) | GPU Reference | Rule: `LayernormRules.hpp`; arbitrary rank >= 1; runtime PBV `epsilon`; `double` accumulation for float/double compute; scale = dscale = dbias; mean = inv-variance; mean/inv-variance optional |
| RMSNorm Forward | Data: float storage; scale/bias: FP32, FP16, BFP16; inverse RMS in FP32, FP64, FP16 or BFP16 | Stride-based (arbitrary non-packed) | GPU Reference | Rule: `RMSNormRules.hpp`; arbitrary rank >= 2; runtime PBV `epsilon`; `double` accumulation for float/double compute; scale = bias; bias and inverse-RMS output optional |
| RMSNorm Backward | Data: float storage; scale and its gradients: FP32, FP16, BFP16; inverse RMS in FP32, FP64, FP16 or BFP16 | Stride-based (arbitrary non-packed) | GPU Reference | Rule: `RMSNormRules.hpp`; arbitrary rank >= 2; `double` accumulation for float/double compute; scale = dscale = dbias; dbias optional |
| Reduction | Float storage, input and output independent | Stride-based | GPU Reference | Rule: `ReductionRules.hpp`; arbitrary rank >= 1; NaN propagation parity in `MIN_OP`/`MAX_OP`/`AMAX`; see [Reduction Modes](#reduction-modes) |
| Resample Forward | Float storage, input and output independent; INT32 index | Stride-based | GPU Reference | Rule: `ResampleRules.hpp`; 1D/2D/3D spatial (rank 3–5); arbitrary strides + independent index strides; shared `ResampleValidation`; MAXPOOL may produce INT32 indices |
| Resample Backward | Float storage, input and output independent; INT32 index | Stride-based | GPU Reference | Rule: `ResampleRules.hpp`; 1D/2D/3D spatial (rank 3–5); arbitrary strides + independent index strides; shared `ResampleValidation`; MAXPOOL requires INT32 indices |
| SDPA Forward (dense) | Q = K = V one float storage type; O any | Op-defined | GPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaFwd`); see [SDPA Restrictions](#sdpa-restrictions) |
| SDPA Forward (ragged) | Native: all BFP16, or FP8 E4M3 Q/K/V with BFP16 O; other types through the dense rewrite | Op-defined | GPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaRaggedFwd`); selected when a Q/K/V/O tensor carries a `ragged_offset` |
| SDPA Backward | FP32, FP16, BFP16, each tensor independent | Op-defined | GPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaBwd`); dQ/dK/dV and dBias; LSE (rank 3 or 4); bias, band, padding, GQA, Dqk != Dv, explicit-mask dropout, Philox dropout with an `rng_dump` output, sink with or without `dsink` (each absent, FLOAT, or Q's data type; fp32 accumulation), ALiBi; `is_deterministic_algorithm` accepted (fixed-order kernels), `max_total_seq_len_q/kv` not read; ragged through the dense rewrite |
| Pointwise Unary | Float storage and FP64; INT32 for a few modes | All | GPU Reference | Rule: `PointwiseRules.hpp`; the modes in [Pointwise Modes](#pointwise-modes) only |
| Pointwise Binary | Float storage and FP64; INT32 for a few modes | All | GPU Reference | Rule: `PointwiseRules.hpp`; the modes in [Pointwise Modes](#pointwise-modes) only; `CMP_GT` outputs BOOLEAN |
| Pointwise Ternary | Float storage, FP64 or INT32 data; BOOLEAN mask | All | GPU Reference | Rule: `PointwiseRules.hpp`; `BINARY_SELECT` only |

### Not Yet Supported by the GPU Graph Executor

| Operation | Executor behavior | `gpu-ref` library |
|-----------|-------------------|-------------------|
| Pointwise modes the GPU lacks (see [Pointwise Modes](#pointwise-modes)) | Not applicable (plan builders reject the mode) | Not implemented |
| Custom operations | `ReferenceCapabilityError` | None |

Operations with a `gpu-ref` library entry but no executor plan can be called directly from C++ code
but are not reachable through graph-level verification.

## Data-Type Rules

Both references decide which data types a node may carry by asking one shared rule per operation, in the
Test SDK (`projects/hipdnn/test_sdk/include/hipdnn_test_sdk/utilities/reference_rules/`; `RuleCommon.hpp`
holds the shared helpers and `ReferenceDataTypeRules.hpp` includes every rule). The GPU plan builders call
the rule from `isApplicable`. A rule header holds a `<Op>DataTypes` struct (one member per tensor role plus
the compute type; an optional tensor the node does not carry is `UNSET`), a reader `<op>DataTypes(node,
tensorMap)`, `accepts<Op>(types)`, and, for operations with defaults, `resolve<Op>DataTypes(types)`, which fills
the type an absent tensor takes. A rule names type families per tensor role, not tuples. The GPU passes the
resolved types to HipRTC as kernel defines; the kernel for a combination is compiled the first time it is
launched and cached. FP16 and BFP16 compute uses native `_Float16` / `__bf16` arithmetic, where the CPU reference
rounds after every operation; the two agree within tolerance. See the
[CPU document](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#data-type-rules) for the same
rules from the CPU side.

Terms used below:

- **Float storage types**: FP32, FP16, BFP16 and the four FP8 formats (`FP8_E4M3`, `FP8_E5M2`,
  `FP8_E4M3_FNUZ`, `FP8_E5M2_FNUZ`).
- **Compute types**: FP32, FP64, FP16 and BFP16, unless a row says otherwise.
- "Independent" means the roles may each take any accepted type; "A = B" is a tie that the node must satisfy.

| Rule header | Operations | Accepted data types |
|-------------|------------|---------------------|
| `BatchnormRules.hpp` | BatchNorm forward inference, forward inference with variance, forward training, backward | The data tensors (`x`, `y`; backward `dy`, `x`, `dx`) are independent float storage types. The per-channel tensors (`scale`, `bias`; backward `scale`, `dscale`, `dbias`) are one type, FP32, FP16 or BFP16 (no FP8). The statistics tensors (`mean`, inverse variance or variance, and in training the running statistics) are one type, FP32, FP16 or BFP16, and need not equal the scale type. Compute type: FP32, FP64, FP16 or BFP16. `epsilon` and `momentum` are scalars read as double and can have any type. Optional roles: in training the batch statistics, `momentum` and the running statistics; in backward the saved statistics. An absent statistics tensor takes the type of the first statistics tensor the node does carry, else the scale's type |
| `ConvolutionRules.hpp` | Convolution forward (`x`, `w`, `y`), backward data (`dy`, `w`, `dx`), backward weights (`x`, `dy`, `dw`) | Floating-point branch: each tensor any float storage type or FP64, in any combination, with FP32, FP64, FP16 or BFP16 compute. Quantized integer branch: INT8 or UINT8 inputs (`x`/`w`, `dy`/`w`, `x`/`dy`) with INT32, INT8 or FLOAT output and INT32 compute. FP8/INT8 data is not scaled by the node; a graph scales with separate pointwise nodes |
| `MatmulRules.hpp` | Matmul (`a`, `b`, `c`) | Each tensor any float storage type, in any combination; the products accumulate in the compute type and `c` is that accumulator converted to its own type. Compute type: FP32, FP64, FP16 or BFP16 |
| `MatmulRules.hpp` | MoE grouped matmul forward (`token`, `weight`, `output`) and backward (`doutput`, `token`, `dweight`) | Float storage types in any combination, accumulated in FP32, FP64, FP16 or BFP16 compute. Forward: `first_token_offset` is INT32; `token_index` and `token_ks` are INT32 or absent (routing checked by `checkMoeGroupedMatmulRouting`). Backward: `first_token_offset` is INT32 |
| `LayernormRules.hpp` | Layernorm forward | `x` and `y` each a float storage type; `scale`, `bias`, `mean` and inverse variance each FP32, FP16 or BFP16 (no FP8); `scale` = `bias`; `mean` = inverse variance. `mean` and inverse variance are optional (inference phase); an absent one takes the type of the one the node carries, else `scale`'s type. Compute type: FP32, FP64, FP16 or BFP16 |
| `LayernormRules.hpp` | Layernorm backward | `dy`, `x`, `dx` independent float storage types; `scale`, `dscale`, `dbias` one type, FP32, FP16 or BFP16 (no FP8); `mean` = inverse variance, FP32, FP16 or BFP16 (no FP8), optional and defaulted as in forward. Compute type: FP32, FP64, FP16 or BFP16 |
| `RMSNormRules.hpp` | RMSNorm forward | `x` and `y` float storage types; `scale` and `bias` FP32, FP16 or BFP16 (no FP8), `scale` = `bias`. `bias` is optional and takes the scale's type when absent. The inverse RMS is computed in the compute type and converted to its tensor's type, FP32, FP64, FP16 or BFP16 (an absent one resolves to the compute type); the kernels take it as `INV_RMS_TYPE`. Compute type: FP32, FP64, FP16 or BFP16 |
| `RMSNormRules.hpp` | RMSNorm backward | `dy`, `x`, `dx` independent float storage types; `scale`, `dscale`, `dbias` one type, FP32, FP16 or BFP16 (no FP8); `dbias` is optional and takes the scale's type when absent. The inverse RMS input is FP32, FP64, FP16 or BFP16 and is converted to the compute type when read (`INV_RMS_TYPE`). Compute type: FP32, FP64, FP16 or BFP16 |
| `ReductionRules.hpp` | Reduction (`x`, `y`) | Each any float storage type, in any combination; the reduction runs in the compute type (FP32, FP64, FP16 or BFP16). Modes are a builder limit, see [Reduction Modes](#reduction-modes) |
| `ResampleRules.hpp` | Resample forward (`x`, `y`) and backward (`dy`, `dx`) | Each any float storage type, in any combination; compute type FP32, FP64, FP16 or BFP16. The index tensor is absent or INT32. Whether a mode takes or needs an index is a builder limit, see [Resample Operations](#resample-operations) |
| `SdpaRules.hpp` | SDPA forward (dense), ragged forward, backward | The arithmetic is always FP32; `compute_data_type` is read but not checked (the GPU kernels assert a float compute type). See the SDPA summary below and [SDPA Restrictions](#sdpa-restrictions) |
| `BlockScaleRules.hpp` | BlockScale quantize, dequantize | Compute type FP32 only (FP64, FP16 and BFP16 are not enabled: the kernels' `max`, `min`, `nearbyint` and `exp2` calls are not verified for double and are ambiguous overloads for 16-bit types). Quantize: `x` FP32, FP16 or BFP16; `y` FP32, FP16, BFP16, an FP8 format, FP4 (`FP4_E2M1`) or FP6 (`FP6_E2M3`, `FP6_E3M2`). Dequantize: `x` any of those block types; `y` FP32, FP16 or BFP16. The scale depends on the block-scaled operand (`y` of a quantize, `x` of a dequantize): FP32, FP16 and BFP16 take an FP32 scale; an FP8 format takes an FP32 or an `FP8_E8M0` scale; FP4 and FP6 take an `FP8_E8M0` scale. A scale type that cannot span the block's magnitude ratio, such as `FP8_E8M0` for an FP32 `y`, is not accepted |
| `PointwiseRules.hpp` | Pointwise unary, binary, ternary | Per mode class; see [Pointwise Modes](#pointwise-modes) |

SDPA rule summary:

| Operation | Q, K, V | O and gradients | Additive mask (`attn_mask`) |
|-----------|---------|-----------------|-----------------------------|
| Dense forward (`acceptsSdpaFwd`) | One type: FP32, FP16, BFP16 or an FP8 format. FP8 Q/K/V need the Q/K/V descales, which the builder's structural gate checks | `O` any float storage type, independent of Q | Absent, or FP32, FP16 or BFP16 |
| Ragged forward, native plan (`acceptsSdpaRaggedFwd`) | One type: BFP16, or `FP8_E4M3` | `O` BFP16 | None: the native plan declines a mask, and the graph goes to the dense rewrite |
| Backward (`acceptsSdpaBwd`) | Q, K, V, O, dO each FP32, FP16 or BFP16, independent; no FP8, because the backward node has no descale operands and the data would be read undecoded | dQ, dK, dV each FP32, FP16 or BFP16, independent | Absent, or FP32, FP16 or BFP16; a `dbias` output, when present, has the mask's type |

The auxiliary SDPA operands have one fixed type each and are checked with their shapes by the structural gates:
FP32 for `stats`, `Max`, `Sum_exp`, the scales, descales, `amax` outputs and the dropout mask; INT32 for `seq_len`
and page tables; UINT8 for the block mask. The attention sink (forward and backward) and the backward
`dsink_token` output are each absent, FP32, or the Q tensor's data type.

## Compute precision

By default the GPU reference computes in at least float. A node whose `compute_data_type` is a
floating-point type narrower than FP32 (FP16, BFP16, or an FP8, FP6 or FP4 type) runs in FP32. FP32 and FP64
run as the node states them, and so do the integer types, BOOLEAN and UNSET. SDPA always computes in FP32,
whatever the node says. The data-type rules therefore see the raised compute type: a node that names FP16
or FP8 compute is accepted wherever the same node with FP32 compute is, even for a pointwise mode whose
rule declines FP16 compute.

`ReferenceComputePolicy::GRAPH` keeps the node's compute type exactly. Choose the policy when you create
the executor, or for a whole run with the harness flag:

```cpp
GpuReferenceGraphExecutor floatCompute; // default: AT_LEAST_FLOAT
GpuReferenceGraphExecutor graphCompute(hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);
```

`--reference-compute graph` (or `HIPDNN_TEST_REFERENCE_COMPUTE=graph`) gives both the GPU and the CPU
reference the GRAPH policy; the value reaches them through `TestConfig`, `ReferenceExecutorPool` and
`ReferenceGraphExecutorFactory`. The executor applies the policy when a graph enters `isApplicable()` or
`execute()`, by rewriting the node compute types in a copy of the graph; the plans and rules are unaware
of it. The CPU reference is described in
[its operation-support page](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#compute-precision).

## Implementation Details

### Convolution, Matmul and MoE Grouped Matmul Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Convolution Forward | `GpuConvolutionFwdPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionFwd`) | Forward convolution (1D/2D/3D fast + 4D+ `Nd`) |
| Convolution Backward Data | `GpuConvolutionBwdPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionBwd`) | Data gradient (dgrad; 1D/2D/3D fast + 4D+ `Nd`) |
| Convolution Backward Weights | `GpuConvolutionWrwPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionWrw`) | Weight gradient (wgrad; 1D/2D/3D fast + 4D+ `Nd`) |
| Matmul | `GpuMatmulPlanBuilder` | `MatmulRules.hpp` (`acceptsMatmul`) | Generic matrix multiplication |
| MoE Grouped Matmul Forward | `GpuMoeGroupedMatmulPlanBuilder` | `MatmulRules.hpp` (`acceptsMoeGroupedMatmul`) | Mixture-of-experts grouped matmul (`NONE`, `GATHER`, `SCATTER`) |
| MoE Grouped Matmul Backward | `GpuMoeGroupedMatmulBwdPlanBuilder` | `MatmulRules.hpp` (`acceptsMoeGroupedMatmulBwd`) | MoE grouped matmul weight gradient (`dweight`) |

The convolution builders accept both `CROSS_CORRELATION` and `CONVOLUTION` (filter flip) and decline
`ConvMode::UNSET`. They validate positive dimensions, channel/group divisibility (`xDims[1] % wDims[1] == 0`,
`wDims[0] % nGroups == 0`), matching rank >= 3 and non-pass-by-value operands in `isApplicable`; fast
kernels handle 1D–3D spatial tensors while 4D+ spatial tensors use arbitrary-rank `Nd` kernels.

The matmul builder accepts arbitrary rank >= 2 with equal ranks on `a`, `b` and `c`, valid strides,
batch dimensions that broadcast, non-pass-by-value operands and a grid-stride loop across large batch counts.

MoE forward validates routing tensors (`first_token_offset`, `token_index`, `token_ks`) and zero-fills
unrouted output rows across `NONE`, `GATHER` and `SCATTER` modes (`top_k >= 1`, multi-batch `G = B * E`)
with arbitrary weight strides; MoE backward validates `first_token_offset` and supports row-major,
column-major and arbitrary non-packed `dweight` strides.

### BlockScale Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| BlockScale Quantize | `GpuBlockScaleQuantizePlanBuilder` | `BlockScaleRules.hpp` (`acceptsBlockScaleQuantize`) | Quantize to a narrow type with per-block scales |
| BlockScale Dequantize | `GpuBlockScaleDequantizePlanBuilder` | `BlockScaleRules.hpp` (`acceptsBlockScaleDequantize`) | Dequantize a narrow type with per-block scales |

Quantize and dequantize support matching input/output dimensions of arbitrary rank >= 1,
with independent input, output and scale strides. Block sizes must be positive;
quantize requires exact block-partition scale dimensions and defaults to the last axis when `axis` is
absent. Dequantize aligns its block-size vector to the trailing dimensions, accepts padded scale tensors
(`scaleDims[d] >= ceil(xDims[d] / block)`), and supports `is_negative_scale`.
`BlockScaleQuantizeAttributes::transpose` is a frontend stride-inference hint only; both references
honor the materialized `y` and `scale` strides.

In graph execution (and `GpuReferenceGraphExecutor` virtual intermediates), narrow MX sub-byte formats
(`FP4_E2M1`, `FP6_E2M3`, `FP6_E3M2`) use the packed sub-byte device ABI. All GPU reference kernels
provide self-contained device MX codecs and require no runtime HIP FP4/FP6/FP8 headers. Both GPU plans
decline pass-by-value operands.

### BatchNormalization Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| BatchNorm Forward Inference | `GpuBatchnormFwdInfPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormInference`) | Inference-mode forward pass |
| BatchNorm Forward Inference with Variance | `GpuBatchnormFwdInfVariancePlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormInferenceVariance`) | Inference-mode with variance forward pass |
| BatchNorm Forward Training | `GpuBatchnormFwdTrainPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormTrain`) | Training-mode forward pass with statistics |
| BatchNorm Backward | `GpuBatchnormBwdPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormBackward`) | Input, scale and bias gradients, with optional saved statistics |

Builder-level limits, which are not data-type questions: all four plans decline ragged tensors and
non-scalar pass-by-value operands. The two forward inference plans decline in their applicability check
any shape the operation would reject: a rank other than 3 to 5, a zero dimension, strides that are not
packed channel-first or channel-last, a y whose stride order differs from x's (unless at most one of
y's dimensions is above 1), or statistics that are not channel-only; within those shapes they handle
`W == 1` with non-canonical spatial strides. Inference-with-variance accepts runtime and baked
pass-by-value `epsilon`, and uses `1 / sqrt(var + epsilon)` to match CPU rounding parity. The training
and backward plans decline a node with peer statistics tensors and validate tensor dimensions and
layouts at execution time, not in the graph plan's applicability check; the training plan requires
`momentum` (runtime or baked pass-by-value `epsilon`/`momentum`), takes `mean` and `inv_variance`
together or not at all, takes the four running-statistics tensors together or not at all, preserves
`±inf` in running-mean updates, and accumulates batch statistics via Welford in `double` for
`float`/`double` compute. The backward plan takes saved `mean` and `inv_variance` together or not at
all, computes statistics via Welford in `double` when absent, and reduces channel gradients in `double`
for `float`/`double` compute.

The direct `GpuFpReferenceBatchnorm` API has run-time typed entry points that take the same data types as the
rule and compile the kernel for the combination on first use. Its static type checks accept `double`, `float`,
`half` and `bfloat16` for every tensor and for the compute type.

### Normalization Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Layernorm Forward | `GpuLayernormFwdPlanBuilder` | `LayernormRules.hpp` (`acceptsLayernormFwd`) | Layer normalization forward pass |
| Layernorm Backward | `GpuLayernormBwdPlanBuilder` | `LayernormRules.hpp` (`acceptsLayernormBwd`) | Layer normalization gradients |
| RMSNorm Forward | `GpuRMSNormFwdPlanBuilder` | `RMSNormRules.hpp` (`acceptsRMSNormFwd`) | RMS normalization forward pass |
| RMSNorm Backward | `GpuRMSNormBwdPlanBuilder` | `RMSNormRules.hpp` (`acceptsRMSNormBwd`) | RMS normalization gradients |

All four plans support arbitrary rank (`>= 1` for Layernorm, `>= 2` for RMSNorm) and arbitrary
non-packed/permuted operand strides, validate operand shapes and bounds (`1 <= normalized_dim_count <= rank`),
decline ragged and non-scalar pass-by-value operands, and accumulate reductions in `double` for `float`
or `double` compute. Layernorm Forward, Layernorm Backward and RMSNorm Forward accept runtime and baked
pass-by-value `epsilon`.

### Reduction and SDPA Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Reduction | `GpuReductionPlanBuilder` | `ReductionRules.hpp` (`acceptsReduction`) | Reduction over the requested dimensions |
| SDPA Forward (dense) | `GpuSdpaFwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaFwd`) | Scaled dot-product attention forward pass |
| SDPA Forward (ragged) | `GpuSdpaRaggedFwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaRaggedFwd`) | Packed (ragged) attention forward pass |
| SDPA Backward | `GpuSdpaBwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaBwd`) | Scaled dot-product attention gradients (dQ, dK, dV, dBias) |

`GpuReductionPlanBuilder` supports arbitrary rank >= 1, validates matching tensor rank and reduced
dimensions, and declines `ReductionMode::NOT_SET` and pass-by-value operands. `MIN_OP`, `MAX_OP` and
`AMAX` propagate NaN across elements and block reductions to match the CPU reference.

### Resample Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Resample Forward | `GpuResampleFwdPlanBuilder` | `ResampleRules.hpp` (`acceptsResampleFwd`) | Forward resampling with MAXPOOL or AVGPOOL modes |
| Resample Backward | `GpuResampleBwdPlanBuilder` | `ResampleRules.hpp` (`acceptsResampleBwd`) | Backward resampling with MAXPOOL or AVGPOOL modes |

Both plans support 1D, 2D and 3D spatial tensors (rank 3 to 5), arbitrary non-packed operand strides and
independent index strides, `ZERO_PAD` and `NEG_INF_PAD`, and shared structural validation
(`ResampleValidation.hpp`: matching rank/N/C, positive dims, `pre_padding` / `post_padding` bounds,
`generate_index` consistency with `index_tensor_uid`, AVGPOOL-with-index rejection, and ragged/PBV
rejection). Forward `MAXPOOL` indices are optional; backward `MAXPOOL` requires indices; `AVGPOOL` uses
no index tensor.

### Pointwise Operations

| Operation Type | Plan Builder | Rule header | Supported Operations |
|----------------|-------------|-------------|---------------------|
| Unary Operations | `GpuPointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | IDENTITY, ABS, NEG, RELU_FWD, SIGMOID_FWD, TANH_FWD, GELU_FWD, GELU_APPROX_TANH_FWD, SWISH_FWD, EXP, LOG, SQRT, RSQRT, RECIPROCAL, SIN, TAN, ERF, CEIL, FLOOR, ELU_FWD, SOFTPLUS_FWD |
| Binary Operations | `GpuPointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | ADD, SUB, MUL, MAX_OP, MIN_OP, RELU_BWD, SIGMOID_BWD, TANH_BWD, CMP_GT (BOOLEAN output) |
| Ternary Operations | `GpuPointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | BINARY_SELECT (BOOLEAN mask) |

One builder serves all three arities; it dispatches on the mode's arity.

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

**Data types.** The GPU builder calls `acceptsPointwise(mode, types)` from `PointwiseRules.hpp`, the same rule the
CPU reference uses, after it has checked that the mode is one the kernels implement
(`isGpuPointwiseMode` in `GpuPointwisePlan.hpp`). There is no per-tuple list: `in0`, `in1`, `in2`, the output
and the compute type are each checked against a family chosen by the mode's class (`pointwiseModeClass`).
Pointwise operands may be FP64 (alongside Convolution storage and RMSNorm `inv_rms`), so the pointwise float storage
types are FP32, FP16, BFP16, FP64 and the four FP8 formats. "Wide" compute is FP32 or FP64.

| Mode class | GPU modes | Operand and output types | Compute type |
|------------|-----------|--------------------------|--------------|
| Arithmetic | The unary modes in the table above, and the binary `ADD`, `SUB`, `MUL`, `MAX_OP`, `MIN_OP`, `RELU_BWD`, `SIGMOID_BWD`, `TANH_BWD` | `in0`, `in1` (binary) and the output each any pointwise float storage type, in any combination. Or, for `RELU_FWD`, `ADD`, `SUB`, `MUL`, `MAX_OP` and `MIN_OP` only, all INT32 | Wide. FP16 or BFP16 only for every binary mode and for the unary modes `IDENTITY`, `ABS`, `NEG`, `RELU_FWD`, `SIGMOID_FWD`, `TANH_FWD`, `SWISH_FWD`, `EXP`, `RECIPROCAL`, `GELU_APPROX_TANH_FWD`, `ELU_FWD` and `SOFTPLUS_FWD`. INT32 data: wide only |
| Comparison | `CMP_GT` | Two inputs of any pointwise float storage type, in any combination, or two INT32 inputs, which compare exactly as integers. The output is BOOLEAN. An INT32 input beside a float one is declined | FP32, FP64, FP16 or BFP16 for float inputs; wide for INT32 inputs |
| Select | `BINARY_SELECT` | `in0`, `in1` and the output one type (a pointwise float storage type, INT32 or BOOLEAN); BOOLEAN mask in `in2` | Not used, but the rule still requires one of FP32, FP64, FP16, BFP16 |

The rule also has the logical class (`LOGICAL_*`) and the index class (`GEN_INDEX`); the GPU has no kernel for either,
so `isGpuPointwiseMode` declines those modes before the rule is asked.

Notes:

- With INT32 data the arithmetic runs in FP32 or FP64; `ABS` and `NEG` are declined for INT32 because their
  result overflows `int32` for `INT32_MIN`.
- The unary modes `GELU_FWD`, `LOG`, `SQRT`, `RSQRT`, `SIN`, `TAN`, `ERF`, `CEIL` and `FLOOR` compute in FP32
  or FP64 only. The GPU kernels only have FP16 and BFP16 overloads of `fabs`, `exp` and `tanh` (`GpuRefTypes.h`),
  so those modes do not compile for a 16-bit compute type; the shared rule applies the limit to both references.
- `BINARY_SELECT` computes `mask ? input0 : input1`, and each of the three inputs broadcasts independently.
- `MAX_OP` and `MIN_OP` follow the CPU reference's `std::max` and `std::min`: a NaN first operand propagates and a
  NaN second operand is dropped.

**Where the references differ.** Data types are not a difference: both executors call the same rule. The
differences are builder-level mode and feature limits. The GPU lacks the sixteen modes in the table above, addresses
at most 5 dimensions, and declines ragged tensors and runtime pass-by-value operands. The CPU reference
implements every mode and has no rank limit. See the
[CPU document](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#pointwise-restrictions).

**Parameters.** `relu_lower_clip`, `relu_upper_clip` and `relu_lower_clip_slope` apply to `RELU_FWD` and
`RELU_BWD`, `swish_beta` to `SWISH_FWD`, `elu_alpha` to `ELU_FWD` and `softplus_beta` to `SOFTPLUS_FWD`. A
parameter a mode does not use is ignored, as in the CPU reference.

**Shapes and layouts.** Every tensor is addressed through its own strides, and every input broadcasts to the
output. The kernels address at most 5 dimensions (`GpuReferencePointwise::MAX_DIMS`). A node whose output is
deeper is declined in `isApplicable`, which is a capability miss: the default `auto` verification chain moves
on to the CPU reference, and `--verification-mode gpu` fails the bundle, as it does for any op the GPU cannot
run. The node never reaches the kernel launch, which would throw.

A pointwise node with a pass-by-value operand is rejected, as are Convolution Forward, Backward Data and
Backward Weights nodes with such an operand.

`TestPointwiseReferenceParity` and `TestGpuPointwiseDataTypeParity` (`tests/TestGpuPointwiseDataTypeParity.cpp`)
check that both executors accept a pointwise graph exactly when the rule accepts its data types, with the GPU
additionally limited to the modes of `isGpuPointwiseMode`, and that the GPU declines a graph deeper than 5
dimensions while the CPU accepts it. Update this document when `isGpuPointwiseMode` changes.
`TestGpuPointwiseDataTypeParityDevice` in the same file runs a sample of data-type combinations on the device on
both executors and compares the outputs: one combination per data type in the standard tier, the rest in the
comprehensive tier.

### Reduction Modes

`ADD`, `AVG`, `AMAX`, `NORM1`, `NORM2`, `MUL`, `MUL_NO_ZEROS`, `MIN_OP`, `MAX_OP`. The data types are those of `ReductionRules.hpp`: the compute type is FP32, FP64, FP16 or BFP16.

### SDPA Restrictions

Design, the full feature table for both references, and how they are tested:
[SdpaReferenceImplementations.md](../../../projects/hipdnn/docs/SdpaReferenceImplementations.md).

| Feature | Dense SDPA Forward | Ragged SDPA Forward |
|---------|--------------------|---------------------|
| Log-sum-exp `stats` output | Supported | Supported (`FP32`): dense `[B, H, Sq, 1]`, or ragged with its own `INT32` `ragged_offset` in any layout the ragged container accepts (`[H, T]` or `[T, H]`), with Q's per-batch lengths |
| Variable sequence lengths (`seq_len_q` / `seq_len_kv`, padding) | Supported: both INT32 tensors, one value per batch; matches the CPU reference | Supported, both or neither: they bound the per-batch lengths. Without them each `ragged_offset` block, clamped to `S_max`, is the length |
| Cumulative sequence lengths (`cu_seq_len_q` / `cu_seq_len_kv`, cuDNN 9.24+, 9.25+ when mixed with `seq_len_*` on the other side; forward only) | Supported: INT32 `[B + 1, 1, 1, 1]` with stride 1; requires `padding_mask = true` and a length tensor on both sides (`cu_seq_len_*` or `seq_len_*`); effective length `clamp(cu[b + 1] - cu[b], 0, S_max)` | Supported under the same validation rules (native and through the dense rewrite) |
| FP8 (descale) inputs | `FP8_E4M3`, `FP8_E5M2` and their FNUZ forms (Q = K = V one type; `O` any float storage type, per the rule); requires all three `FLOAT` Q/K/V descales (scalar or `[B, H_kv, 1, 1]`; a paged K or V needs a scalar), rejected for other inputs. Q/K/V are dequantized on the device first, as in the CPU reference. cuDNN `sdpa_fp8` softmax and output scaling (`scale_s` with `descale_s`, `scale_o`, `amax_s`, `amax_o`; one-element `FLOAT`; not with dropout) as in the CPU reference (SEM-024) | `FP8_E4M3` Q/K/V with `BFP16` output natively. Optional `FLOAT` Q/K/V descales (scalar `[1]` or per KV head `[B, H_kv, 1, 1]`) for any Q/K/V type; softmax descale, softmax/output scales and amax go through the dense rewrite |
| Paged KV cache (cuDNN layout; requires both seq_len tensors) | Supported: K/V read in place through INT32 page tables, as the CPU reference (SEM-009) | Through the dense rewrite (ragged Q over paged K/V) |
| ALiBi (`alibi_mask`) | Supported: cuDNN slopes, `(skv - sq) * slope(h)` added after the bias; needs top-left causal (`right_bound = 0`) (SEM-021) | Through the dense rewrite |
| `padding_mask` without both length tensors (`seq_len_q/kv` or `cu_seq_len_q/kv`) | Not supported | Not supported |
| Attention sink (`sink_token`: absent, FLOAT, or Q's data type; `[1, H, 1, 1]`; backward `dsink_token`: absent, FLOAT, or Q's data type) | Supported | Through the dense rewrite |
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
| `createGpuAllCloseValidator` | `GpuFpReferenceValidation<T>` (allclose, on the device) | 12 FP/MX types: FP32, FP16, BFP16, FP64, FP8 (`E4M3`, `E4M3_FNUZ`, `E5M2`, `E5M2_FNUZ`, `E8M0`), packed/unpacked FP4 (`FP4_E2M1`) and FP6 (`FP6_E2M3`, `FP6_E3M2`) |
| `createGpuAllCloseValidator` | `GpuIntReferenceValidation<T>` (exact match, on the device) | 5 int/bool types: INT8, UINT8, INT32, INT64, BOOLEAN |
| `createGpuAllCloseMatchingInfinitiesValidator` | `GpuFpReferenceValidation<T>` (`MatchingInfinities::ACCEPTED`, on the device) | All 12 FP/MX types above (throws on integer/boolean types) |
| `createGpuRmsValidator` | `GpuFpReferenceRmsValidation<T>` (relative RMS error, on the device) | 8 types: FP32, FP16, BFP16, FP64, and the four FP8 formats (`E4M3`, `E4M3_FNUZ`, `E5M2`, `E5M2_FNUZ`, with unrounded float tolerance) |

Unsupported datatypes throw. All GPU validators support arbitrary strided tensor rank (including
rank > 8 via device metadata buffers), and `GpuFpReferenceValidation` / `GpuIntReferenceValidation`
collect top-N mismatch diagnostics on failure (`maxMismatchesToReport = 20` by default, zero fast-path
overhead when tensors pass). `[[validator_overrides]]` of type `allclose_matching_infinities` run
natively on the device via `createGpuAllCloseMatchingInfinitiesValidator`.

## CPU and GPU Coverage Comparison

| Operation | CPU reference | GPU reference |
|-----------|:-------------:|:-------------:|
| BatchNorm Forward Inference | Yes | Yes |
| BatchNorm Forward Inference with Variance | Yes | Yes |
| BatchNorm Forward Training | Yes | Yes |
| BatchNorm Backward | Yes | Yes |
| Convolution Forward | Yes | Yes |
| Convolution Backward Data | Yes | Yes |
| Convolution Backward Weights | Yes | Yes |
| Matmul | Yes | Yes |
| MoE Grouped Matmul (forward, backward) | Yes | Yes |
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
otherwise the GPU lane reports `OUTSIDE_OP_SET` for it. The set covers all **21** GPU-implemented
operations (BatchNorm inference / inference-with-variance / training / backward, BlockScale quantize /
dequantize, Convolution forward / backward data / backward weights, Layernorm forward / backward,
Matmul, MoE Grouped Matmul forward / backward, Reduction, Resample forward / backward, RMSNorm forward /
backward, and SDPA forward / backward). The CPU reference set is documented in
[CPU Reference Implementation - Operation Support](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#use-in-the-integration-tests).

Only `PointwiseAttributes` is absent from `gpuSupportedOps()` because the GPU reference still lacks pointwise
graphs the CPU reference takes (see [Pointwise Modes](#pointwise-modes)), which is why a Convolution
Forward + Pointwise bundle reports `OUTSIDE_OP_SET` for the GPU lane. `TestPointwiseReferenceParity`
requires adding `PointwiseAttributes` to the set as soon as the last of those gaps closes, and fails if
it is added before.

## Legend

### Datatypes
- **FP16**: Half-precision floating point (16-bit)
- **BFP16**: Brain floating point (16-bit)
- **FP32**: Single-precision floating point (32-bit)
- **FP64**: Double-precision floating point (64-bit): convolution, pointwise and RMSNorm `inv_rms` tensors, validators, and a compute type for the operations whose rule lists it
- **FP8 (E4M3, E5M2, E4M3_FNUZ, E5M2_FNUZ)**: 8-bit floating point storage types; `FP8_E8M0` is the exponent-only block scale type
- **FP6 (E2M3, E3M2), FP4 (E2M1)**: Micro-scaling (MX) narrow floating point types, used by block-scale operations and validators (packed or unpacked)
- **INT8, UINT8**: Quantized convolution storage types (`INT8` also a quantized output) and validator types
- **INT32**: Quantized convolution compute/output, resample index tensors, MoE routing tensors, SDPA `seq_len` and page tables, the pointwise INT32 data, `CMP_GT` and `BINARY_SELECT` operands; also a validator type
- **INT64**: Validator type (also SDPA `ragged_offset` in the dense rewrite)
- **BOOLEAN**: The `CMP_GT` output and `BINARY_SELECT` masks; also a validator type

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
