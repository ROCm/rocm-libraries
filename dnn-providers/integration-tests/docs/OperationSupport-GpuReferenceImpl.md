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
| Convolution Forward | Float storage, each tensor independent | Stride-based | GPU Reference | Rule: `ConvolutionRules.hpp`; 1D, 2D and 3D spatial; cross-correlation only |
| Convolution Backward Data | Float storage, each tensor independent | Stride-based | GPU Reference | Rule: `ConvolutionRules.hpp`; cross-correlation only |
| Convolution Backward Weights | Float storage, each tensor independent | Stride-based | GPU Reference | Rule: `ConvolutionRules.hpp`; cross-correlation only |
| Matmul | Float storage, each tensor independent | Stride-based | GPU Reference | Rule: `MatmulRules.hpp`; rank 2 to 5 |
| BatchNorm Forward Inference | Data: float storage; scale/bias, statistics: FP32, FP16, BFP16 | Packed channel-first or channel-last, rank 3 to 5, y in the layout of x | GPU Reference | Rule: `BatchnormRules.hpp`; mean and variance are required inputs |
| BatchNorm Forward Inference with Variance | Same as inference | Packed channel-first or channel-last, rank 3 to 5, y in the layout of x | GPU Reference | Rule: `BatchnormRules.hpp` |
| BatchNorm Forward Training | Data: float storage; scale/bias, statistics, running statistics: FP32, FP16, BFP16 | Stride-based | GPU Reference | Rule: `BatchnormRules.hpp`; mean/variance outputs optional; see [BatchNormalization Operations](#batchnormalization-operations) for the node shapes the plan declines |
| BatchNorm Backward | Data: float storage; scale and its gradients, saved statistics: FP32, FP16, BFP16 | Packed channel-first or channel-last | GPU Reference | Rule: `BatchnormRules.hpp`; saved mean/inv-variance optional, as a pair |
| BlockScale Quantize / Dequantize | FP32, FP16, BFP16, FP8, FP6 E2M3/E3M2, FP4 E2M1; FP8 E8M0 scales | Stride-based | GPU Reference | Rule: `BlockScaleRules.hpp`; compact MX formats use FP8 E8M0 scales; FP32 compute |
| Layernorm Forward | Data: float storage; scale/bias, mean/inv-variance: FP32, FP16, BFP16 | Stride-based | GPU Reference | Rule: `LayernormRules.hpp`; scale = bias; mean = inv-variance; mean/inv-variance outputs optional |
| Layernorm Backward | Data: float storage; scale and its gradients, statistics: FP32, FP16, BFP16 | Stride-based | GPU Reference | Rule: `LayernormRules.hpp`; scale = dscale = dbias; mean = inv-variance; mean/inv-variance optional |
| RMSNorm Forward | Data: float storage; scale/bias: FP32, FP16, BFP16; inverse RMS in FP32, FP64, FP16 or BFP16 | Stride-based | GPU Reference | Rule: `RMSNormRules.hpp`; scale = bias; bias and inverse-RMS output optional |
| RMSNorm Backward | Data: float storage; scale and its gradients: FP32, FP16, BFP16; inverse RMS in FP32, FP64, FP16 or BFP16 | Stride-based | GPU Reference | Rule: `RMSNormRules.hpp`; scale = dscale = dbias; dbias optional |
| Reduction | Float storage, input and output independent | Stride-based | GPU Reference | Rule: `ReductionRules.hpp`; see [Reduction Modes](#reduction-modes) |
| Resample Forward | Float storage, input and output independent; INT32 index | Stride-based | GPU Reference | Rule: `ResampleRules.hpp`; MAXPOOL may produce INT32 indices |
| Resample Backward | Float storage, input and output independent; INT32 index | Stride-based | GPU Reference | Rule: `ResampleRules.hpp`; MAXPOOL requires INT32 indices |
| SDPA Forward (dense) | Q = K = V one float storage type; O any | Op-defined | GPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaFwd`); see [SDPA Restrictions](#sdpa-restrictions) |
| SDPA Forward (ragged) | Native: all BFP16, or FP8 E4M3 Q/K/V with BFP16 O; other types through the dense rewrite | Op-defined | GPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaRaggedFwd`); selected when a Q/K/V/O tensor carries a `ragged_offset` |
| SDPA Backward | FP32, FP16, BFP16, each tensor independent | Op-defined | GPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaBwd`); dQ/dK/dV and dBias; LSE (rank 3 or 4); bias, band, padding, GQA, Dqk != Dv, explicit-mask dropout, Philox dropout with an `rng_dump` output, sink with or without `dsink` (each absent, FLOAT, or Q's data type; fp32 accumulation), ALiBi; `is_deterministic_algorithm` accepted (fixed-order kernels), `max_total_seq_len_q/kv` not read; ragged through the dense rewrite |
| Pointwise Unary | Float storage and FP64; INT32 for a few modes; BOOLEAN for `LOGICAL_NOT` | All | GPU Reference | Rule: `PointwiseRules.hpp`; every mode the CPU reference has, up to 5 dimensions; `GEN_INDEX` outputs INT32 and needs its axis; see [Pointwise Modes](#pointwise-modes) |
| Pointwise Binary | Float storage and FP64; INT32 for a few modes; BOOLEAN for logical modes | All | GPU Reference | Rule: `PointwiseRules.hpp`; every mode the CPU reference has, up to 5 dimensions, no pass-by-value operands; `CMP_*` outputs BOOLEAN; see [Pointwise Modes](#pointwise-modes) |
| Pointwise Ternary | Float storage, FP64, INT32 or BOOLEAN data; BOOLEAN mask | All | GPU Reference | Rule: `PointwiseRules.hpp`; `BINARY_SELECT` only; up to 5 dimensions |

### Not Yet Supported by the GPU Graph Executor

| Operation | Executor behavior | `gpu-ref` library |
|-----------|-------------------|-------------------|
| MoE Grouped Matmul (forward and backward) | "Unsupported node type" error | None |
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
| `ConvolutionRules.hpp` | Convolution forward (`x`, `w`, `y`), backward data (`dy`, `w`, `dx`), backward weights (`x`, `dy`, `dw`) | Each tensor any float storage type, in any combination. Compute type: FP32, FP64, FP16 or BFP16. FP8 data is not scaled by the node; a graph scales with separate pointwise nodes |
| `MatmulRules.hpp` | Matmul (`a`, `b`, `c`) | Each tensor any float storage type, in any combination; the products accumulate in the compute type and `c` is that accumulator converted to its own type. Compute type: FP32, FP64, FP16 or BFP16. (The same header holds the MoE grouped matmul rules, which only the CPU reference implements.) |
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

### Convolution and Matmul Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Convolution Forward | `GpuConvolutionFwdPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionFwd`) | Forward convolution |
| Convolution Backward Data | `GpuConvolutionBwdPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionBwd`) | Data gradient (dgrad) |
| Convolution Backward Weights | `GpuConvolutionWrwPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionWrw`) | Weight gradient (wgrad) |
| Matmul | `GpuMatmulPlanBuilder` | `MatmulRules.hpp` (`acceptsMatmul`) | Generic matrix multiplication |

The convolution builders accept cross-correlation only (the kernels do not flip the filter). The matmul builder
takes ranks 2 to 5 with equal ranks on `a`, `b` and `c`, and batch dimensions that broadcast.

### BlockScale Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| BlockScale Quantize | `GpuBlockScaleQuantizePlanBuilder` | `BlockScaleRules.hpp` (`acceptsBlockScaleQuantize`) | Quantize to a narrow type with per-block scales |
| BlockScale Dequantize | `GpuBlockScaleDequantizePlanBuilder` | `BlockScaleRules.hpp` (`acceptsBlockScaleDequantize`) | Dequantize a narrow type with per-block scales |

Quantize and dequantize support matching input/output dimensions of rank 1 to 5,
with independent input, output and scale strides. Block sizes must be positive;
scale dimensions must match the block partition. Quantize defaults to the last
axis when `axis` is absent. Dequantize aligns its block-size vector to the trailing
dimensions and supports `is_negative_scale`.

Both GPU plans decline runtime pass-by-value operands, which are host pointers
rather than device buffers. HIP FP4/FP6/FP8 headers are needed at run time only for
block-scale kernels; other GPU reference kernels remain self-contained.

### BatchNormalization Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| BatchNorm Forward Inference | `GpuBatchnormFwdInfPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormInference`) | Inference-mode forward pass |
| BatchNorm Forward Inference with Variance | `GpuBatchnormFwdInfVariancePlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormInferenceVariance`) | Inference-mode with variance forward pass |
| BatchNorm Forward Training | `GpuBatchnormFwdTrainPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormTrain`) | Training-mode forward pass with statistics |
| BatchNorm Backward | `GpuBatchnormBwdPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormBackward`) | Input, scale and bias gradients, with optional saved statistics |

Builder-level limits, which are not data-type questions: the training and backward plans decline a node with
peer statistics tensors; the training plan requires `momentum`, takes `mean` and `inv_variance` together or not
at all, and takes the four running-statistics tensors together or not at all; the backward plan takes the saved
`mean` and `inv_variance` together or not at all. Without saved statistics the backward operation computes mean
and variance internally. The two forward inference plans decline in their applicability check any shape the
operation would reject: a rank other than 3 to 5, a zero dimension, strides that are not packed channel-first or
channel-last, a y whose stride order differs from x's (unless at most one of y's dimensions is above 1), or
statistics that are not channel-only. The training and backward plans validate tensor dimensions
and layouts at execution time, not in the graph plan's applicability check.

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

### Reduction and SDPA Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Reduction | `GpuReductionPlanBuilder` | `ReductionRules.hpp` (`acceptsReduction`) | Reduction over the requested dimensions |
| SDPA Forward (dense) | `GpuSdpaFwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaFwd`) | Scaled dot-product attention forward pass |
| SDPA Forward (ragged) | `GpuSdpaRaggedFwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaRaggedFwd`) | Packed (ragged) attention forward pass |
| SDPA Backward | `GpuSdpaBwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaBwd`) | Scaled dot-product attention gradients (dQ, dK, dV, dBias) |

### Resample Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Resample Forward | `GpuResampleFwdPlanBuilder` | `ResampleRules.hpp` (`acceptsResampleFwd`) | Forward resampling with MAXPOOL or AVGPOOL modes |
| Resample Backward | `GpuResampleBwdPlanBuilder` | `ResampleRules.hpp` (`acceptsResampleBwd`) | Backward resampling with MAXPOOL or AVGPOOL modes |

Both plans support ZERO_PAD and NEG_INF_PAD. Index tensors are supported only for MAXPOOL:
forward indices are optional, while backward MAXPOOL requires indices. AVGPOOL uses no index tensor.

### Pointwise Operations

| Operation Type | Plan Builder | Rule header | Supported Operations |
|----------------|-------------|-------------|---------------------|
| Unary Operations | `GpuPointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | RELU_FWD, SIGMOID_FWD, TANH_FWD, ABS, NEG, GELU_FWD, GELU_APPROX_TANH_FWD, SWISH_FWD, IDENTITY, EXP, LOG, SQRT, RSQRT, RECIPROCAL, SIN, TAN, ERF, CEIL, FLOOR, ELU_FWD, SOFTPLUS_FWD, LOGICAL_NOT (BOOLEAN only), GEN_INDEX (INT32 output only) |
| Binary Operations | `GpuPointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | ADD, SUB, MUL, DIV, ADD_SQUARE, MAX_OP, MIN_OP, CMP_EQ, CMP_NEQ, CMP_GT, CMP_GE, CMP_LT, CMP_LE (BOOLEAN output), LOGICAL_AND (BOOLEAN only), LOGICAL_OR (BOOLEAN only), RELU_BWD, SIGMOID_BWD, TANH_BWD, GELU_BWD, GELU_APPROX_TANH_BWD, SWISH_BWD, ELU_BWD, SOFTPLUS_BWD |
| Ternary Operations | `GpuPointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | BINARY_SELECT (BOOLEAN mask) |

One builder serves all arities; it dispatches on the mode's arity (`GEN_INDEX` has none: it reads no input). The
unary, binary, ternary and gen index modes each have their own kernel (`GpuRefPointwiseUnary.cpp`,
`GpuRefPointwiseBinary.cpp`, `GpuRefPointwiseTernary.cpp`, `GpuRefPointwiseGenIndex.cpp`), reached through
`GpuReferencePointwise::computeUnary`, `computeBinary`, `computeTernary` and `computeGenIndex`.

## Operation Restrictions

### Pointwise Modes

The GPU executor implements every pointwise mode the CPU reference does, the unary, binary, ternary and gen index
modes listed under [Pointwise Operations](#pointwise-operations). The names are the `PointwiseMode` values of the
serialized graph. The frontend spells `MAX_OP` and `MIN_OP` as `PointwiseMode::MAX` and `PointwiseMode::MIN`.

**Data types.** The GPU builder calls `acceptsPointwise(mode, types)` from `PointwiseRules.hpp`, the same rule the
CPU reference uses, after it has checked that the mode is one the kernels implement
(`isGpuPointwiseMode` in `GpuPointwisePlan.hpp`, which lists every mode the CPU reference runs). There is no
per-tuple list: `in0`, `in1`, `in2`, the output and the compute type are each checked against a family chosen by
the mode's class (`pointwiseModeClass`). Pointwise operands may be FP64 (the only operation that takes FP64
tensors), so the pointwise float storage types are FP32, FP16, BFP16, FP64 and the four FP8 formats. "Wide"
compute is FP32 or FP64.

| Mode class | Modes | Operand and output types | Compute type |
|------------|-------|--------------------------|--------------|
| Arithmetic | Every unary mode except `LOGICAL_NOT` and `GEN_INDEX`; every binary mode except `CMP_*` and `LOGICAL_*` (the backward modes are binary) | `in0`, `in1` (binary) and the output each any pointwise float storage type, in any combination. Or, for `RELU_FWD`, `ADD`, `SUB`, `MUL`, `MAX_OP` and `MIN_OP` only, all INT32 | Wide. FP16 or BFP16 only for every binary mode and for the unary modes `IDENTITY`, `ABS`, `NEG`, `RELU_FWD`, `SIGMOID_FWD`, `TANH_FWD`, `SWISH_FWD`, `EXP`, `RECIPROCAL`, `GELU_APPROX_TANH_FWD`, `ELU_FWD` and `SOFTPLUS_FWD`. INT32 data: wide only |
| Comparison | `CMP_EQ`, `CMP_NEQ`, `CMP_GT`, `CMP_GE`, `CMP_LT`, `CMP_LE` | Two inputs of any pointwise float storage type, in any combination, or two INT32 inputs, which compare exactly as integers. The output is BOOLEAN. An INT32 input beside a float one is declined | FP32, FP64, FP16 or BFP16 for float inputs; wide for INT32 inputs |
| Logical | `LOGICAL_AND`, `LOGICAL_OR`, `LOGICAL_NOT` | BOOLEAN in and out | Not used, but the rule still requires one of FP32, FP64, FP16, BFP16 |
| Index | `GEN_INDEX` | An INT32 output. The input is never read; it may be a pointwise float storage type or INT32 | Not used, but one of FP32, FP64, FP16, BFP16 or INT32 |
| Select | `BINARY_SELECT` | `in0`, `in1` and the output one type (a pointwise float storage type, INT32 or BOOLEAN); BOOLEAN mask in `in2` | Not used, but the rule still requires one of FP32, FP64, FP16, BFP16 |

Notes:

- With INT32 data the arithmetic runs in FP32 or FP64; `ABS` and `NEG` are declined for INT32 because their
  result overflows `int32` for `INT32_MIN`.
- The unary modes `GELU_FWD`, `LOG`, `SQRT`, `RSQRT`, `SIN`, `TAN`, `ERF`, `CEIL` and `FLOOR` compute in FP32
  or FP64 only (`acceptsNarrowCompute` in `PointwiseRules.hpp`). The shared rule applies the limit to both
  references: a node that names FP16 or BFP16 compute for one is declined under the `GRAPH` policy and runs in
  FP32 under the default one.
- The comparison modes compare two INT32 inputs as 64-bit integers, not through the compute type; ordered
  and equality comparisons with a NaN are false while `CMP_NEQ` with a NaN is true (IEEE-754), as on the CPU.
- `GEN_INDEX` writes each element's index along `axis_tensor_uid` as INT32. The kernel does not check the axis, so
  the plan builder declines a node whose axis is missing or outside `0..rank-1` of the output, as the CPU reference
  does, and `GpuReferencePointwise::computeGenIndex` throws for such an axis and for a rank above 5.
- `BINARY_SELECT` computes `mask ? input0 : input1`, and each of the three inputs broadcasts independently.
- `MAX_OP` and `MIN_OP` follow the CPU reference's `std::max` and `std::min`: a NaN first operand propagates and a
  NaN second operand is dropped.

**Where the references differ.** Neither the modes nor the data types are a difference: both executors implement
every mode and call the same rule. The differences are builder-level feature limits. The GPU reference addresses at
most 5 dimensions and declines a node with a pass-by-value operand; the CPU reference has no rank limit and runs
scalar operands. Both decline ragged tensors. See the
[CPU document](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#pointwise-restrictions).

**Parameters.** `relu_lower_clip`, `relu_upper_clip` and `relu_lower_clip_slope` apply to `RELU_FWD` and
`RELU_BWD`, `swish_beta` to `SWISH_FWD` and `SWISH_BWD`, `elu_alpha` to `ELU_FWD` and `ELU_BWD`, and
`softplus_beta` to `SOFTPLUS_FWD` and `SOFTPLUS_BWD`; an unset one takes the default in the
[CPU document](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#pointwise-restrictions). A
parameter a mode does not use is ignored, as in the CPU reference. The frontend sends only the parameters of the
node's mode, so only a serialized graph or a caller of the backend API carries a stray one.

**Shapes and layouts.** Every tensor is addressed through its own strides, and every input broadcasts to the
output. The kernels address at most 5 dimensions (`GpuReferencePointwise::MAX_DIMS`). A node whose output is
deeper is declined in `isApplicable`, which is a capability miss: the default `auto` verification chain moves
on to the CPU reference, and `--verification-mode gpu` fails the bundle, as it does for any op the GPU cannot
run. The node never reaches the kernel launch, which would throw.

**Scalar operands.** A pointwise node with a pass-by-value operand is declined in `isApplicable`, whether the scalar
is baked, a runtime scalar with a default or a pure runtime scalar (`anyOperandIsPassByValue`): the plan reads every
operand from a device buffer, which no scalar has. The CPU reference runs such a node and treats the scalar as a
one-element tensor. This is a capability miss like the rank limit. Convolution Forward, Backward Data and Backward
Weights nodes with a runtime pass-by-value operand are rejected as well.

**Tests.** `TestPointwiseReferenceParity` and `TestGpuPointwiseDataTypeParity` (`tests/TestGpuPointwiseDataTypeParity.cpp`)
check that both executors accept a pointwise graph exactly when the rule accepts its data types, that the GPU runs
every mode the CPU reference does (which the `PointwiseAttributes` entry of `gpuSupportedOps()` depends on), and that
it declines a graph deeper than 5 dimensions while the CPU accepts it. Update this document when
`isGpuPointwiseMode` changes. `TestGpuPointwisePlanBuilder` (`tests/TestGpuPointwisePlan.cpp`) covers the builder's
own checks: missing and ragged tensors, pass-by-value operands, the `GEN_INDEX` axis, and BOOLEAN outputs and masks.
`TestGpuPointwiseDataTypeParityDevice` in the first file runs a sample of data-type combinations on the device on
both executors under the `GRAPH` policy and compares the outputs: one combination per data type in the standard
tier, the rest in the comprehensive tier. The sample includes `DIV`, `ADD_SQUARE`, `CMP_EQ`, `LOGICAL_AND`,
`GELU_BWD` and `GEN_INDEX`, FP8 and mixed 16-bit operands with 16-bit compute, and an FNUZ output. The library
suites in `tests/gpu-ref/TestGpuFpReferencePointwise.cpp` compare every mode with the CPU reference over a shape
catalog (`PointwiseShapeCatalog.hpp`) in FP32, FP64, FP16, BFP16, FP8 E4M3 and FP8 E5M2, and add mixed-type,
INT32 and BOOLEAN cases.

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
| BatchNorm Backward | Yes | Yes |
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
| Pointwise Unary | Yes (incl. IDENTITY, the math, ELU, softplus, logical and GEN_INDEX modes) | Yes (the same modes; up to 5 dimensions) |
| Pointwise Binary | Yes (arithmetic, comparison, logical and backward modes, incl. MAX_OP, MIN_OP, CMP_GT) | Yes (the same modes; up to 5 dimensions, no pass-by-value operands) |
| Pointwise Ternary | Yes (BINARY_SELECT) | Yes (BINARY_SELECT; up to 5 dimensions) |

## Operations Required of the GPU Reference in Bundle Verification

Support above is what the executor *can* run. The bundle harness additionally keeps a required-op set per
reference (`gpuSupportedOps()` in `src/harness/reference-validation/ReferenceOpCoverage.cpp`). A bundle
is verified against the GPU reference only when every node type in its graph is in that set;
otherwise the GPU lane reports `OUTSIDE_OP_SET` for it. The set is currently **Convolution Forward**,
**Pointwise** and **SDPA** (forward and backward), so it is narrower than the table above. The CPU reference set is
documented in
[CPU Reference Implementation - Operation Support](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md#use-in-the-integration-tests).

Pointwise is in the set because the GPU reference implements every pointwise mode the CPU reference does, so a
Convolution Forward + Pointwise bundle is verified by the GPU lane instead of reporting `OUTSIDE_OP_SET`.
`TestPointwiseReferenceParity` keeps the entry in step with the modes: it requires `PointwiseAttributes` in the set
exactly while the GPU reference lacks none of the CPU reference's pointwise modes. A pointwise node the GPU still
declines (an output of rank above 5, a pass-by-value operand) is a capability miss, not an `OUTSIDE_OP_SET`; see
[Pointwise Modes](#pointwise-modes).

## Legend

### Datatypes
- **FP16**: Half-precision floating point (16-bit)
- **BFP16**: Brain floating point (16-bit)
- **FP32**: Single-precision floating point (32-bit)
- **FP64**: Double-precision floating point (64-bit): pointwise tensors, and a compute type for the operations whose rule lists it
- **FP8 (E4M3, E5M2, E4M3_FNUZ, E5M2_FNUZ)**: 8-bit floating point storage types; `FP8_E8M0` is the exponent-only block scale type
- **FP6 (E2M3, E3M2), FP4 (E2M1)**: Micro-scaling (MX) narrow floating point types, used by block-scale operations only
- **INT8, UINT8**: Integer datatypes, validators only
- **INT32**: Resample index tensors, SDPA `seq_len` and page tables, the pointwise INT32 data, `CMP_*` and `BINARY_SELECT` operands, and `GEN_INDEX` outputs; also a validator type
- **BOOLEAN**: Comparison and logical operands and outputs, and `BINARY_SELECT` masks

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
