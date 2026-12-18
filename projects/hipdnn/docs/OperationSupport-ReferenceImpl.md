# hipDNN CPU Reference Implementation - Operation Support

This document provides a comprehensive overview of the operations currently supported in the hipDNN CPU Reference Implementation and the details of their implementation support.

> [!IMPORTANT]
> ⚠️ **The CPU Reference Implementation is for testing and validation purposes only.** This implementation provides ground-truth results for validating GPU implementations and is not optimized for performance.

> [!NOTE]
> A GPU-based reference implementation also exists in the integration test project. See
> [GPU Reference Implementation - Operation Support](../../../dnn-providers/integration-tests/docs/OperationSupport-GpuReferenceImpl.md) for the operations it covers.

## Purpose

The CPU Reference Implementation serves as:
- **Reference Implementation**: Provides ground-truth results for validating GPU implementations
- **Testing Infrastructure**: Enables comprehensive testing of graph execution
- **Validation Tool**: Ensures correctness of GPU-accelerated operations

It is exposed through `CpuReferenceGraphExecutor`
(`test_sdk/include/hipdnn_test_sdk/utilities/cpu_graph_executor/`), which executes a serialized
graph node by node. Plans are keyed by operation: `detail::OperationSignatureKey`
(`cpu_graph_executor/detail/OperationSignatureKey.hpp`) holds the node attribute type, plus a
`RAGGED` variant that tells the ragged SDPA plan from the dense one, and its `getPlanBuilders()` is the
one registration list. A node is accepted only if a plan builder is registered for its operation and
that builder's `isApplicable` check passes. `isApplicable` asks the operation's shared data-type rule
(see [Data-Type Rules](#data-type-rules)) and then applies the builder's own mode and feature limits.
Tensor data types are read from the graph at run time; nothing registers data-type combinations.

## Current Operation Support

The following table lists all operations currently supported in the CPU Reference Implementation:

| Operation | Datatypes | Layouts | Implementation | Notes |
|-----------|-----------|---------|----------------|-------|
| BatchNorm Forward Inference | Data: float storage; scale/bias, statistics: FP32, FP16, BFP16 | Any rank >= 2 (N, C, then any spatial dims), stride-based | CPU Reference | Rule: `BatchnormRules.hpp`; scale, bias and statistics channel-only (rank >= 2), read at `(0, c)` |
| BatchNorm Forward Inference with Variance | Same as inference | Any rank >= 2 (N, C, then any spatial dims), stride-based | CPU Reference | Rule: `BatchnormRules.hpp`; scale, bias and statistics channel-only (rank >= 2), read at `(0, c)` |
| BatchNorm Forward Training | Data: float storage; scale/bias, statistics, running statistics: FP32, FP16, BFP16 | Any rank >= 2 (N, C, then any spatial dims), stride-based | CPU Reference | Rule: `BatchnormRules.hpp`; statistics, momentum and running statistics optional; scale, bias, statistics and running statistics channel-only (rank >= 2), indexed at `(0, c)` |
| BatchNorm Backward | Data: float storage; scale and its gradients, saved statistics: FP32, FP16, BFP16 | Any rank >= 2 (N, C, then any spatial dims), stride-based | CPU Reference | Rule: `BatchnormRules.hpp`; saved statistics optional, as a pair; scale, its gradients and saved statistics channel-only (rank >= 2), indexed at `(0, c)` |
| Convolution Backward Data | Float storage, each tensor independent | NCHW, NHWC, NCDHW, NDHWC | CPU Reference | Rule: `ConvolutionRules.hpp` |
| Convolution Forward | Float storage, each tensor independent | NCHW, NHWC, NCDHW, NDHWC | CPU Reference | Rule: `ConvolutionRules.hpp` |
| Convolution Backward Weights | Float storage, each tensor independent | NCHW, NHWC, NCDHW, NDHWC | CPU Reference | Rule: `ConvolutionRules.hpp` |
| Matmul | Float storage, each tensor independent | Any rank >= 2 | CPU Reference | Rule: `MatmulRules.hpp`; batch dims broadcast; ragged tensors rejected |
| MoE Grouped Matmul Forward | Float storage; INT32 routing tensors | Op-defined | CPU Reference | Rule: `MatmulRules.hpp`; ragged tensors rejected; CPU only |
| MoE Grouped Matmul Backward | Float storage; INT32 `first_token_offset` | Op-defined | CPU Reference | Rule: `MatmulRules.hpp`; CPU only |
| Layernorm Forward | Data: float storage; scale/bias, mean/inv-variance: FP32, FP16, BFP16 | All | CPU Reference | Rule: `LayernormRules.hpp`; normalizes the trailing `normalizedDimCount` dims; scale = bias; mean = inv-variance; mean/inv-variance outputs optional |
| Layernorm Backward | Data: float storage; scale and its gradients, statistics: FP32, FP16, BFP16 | All | CPU Reference | Rule: `LayernormRules.hpp`; scale = dscale = dbias; mean = inv-variance; `mean` and `inv_variance` must be provided together or not at all |
| RMSNorm Forward | Data: float storage; scale/bias: FP32, FP16, BFP16; inverse RMS in FP32, FP64, FP16 or BFP16 | All | CPU Reference | Rule: `RMSNormRules.hpp`; input rank >= 2; scale rank equals input rank; scale = bias; bias and inverse-RMS output optional |
| RMSNorm Backward | Data: float storage; scale and its gradients: FP32, FP16, BFP16; inverse RMS in FP32, FP64, FP16 or BFP16 | All | CPU Reference | Rule: `RMSNormRules.hpp`; input rank >= 2; scale = dscale = dbias; requires the inverse-RMS tensor; dbias optional |
| Reduction | Float storage, input and output independent | All | CPU Reference | Rule: `ReductionRules.hpp`; ragged tensors rejected; see [Reduction Modes](#reduction-modes) |
| Resample Forward | Float storage, input and output independent; INT32 index | Op-defined | CPU Reference | Rule: `ResampleRules.hpp`; MAXPOOL / AVGPOOL modes only; optional index output |
| Resample Backward | Float storage, input and output independent; INT32 index | Op-defined | CPU Reference | Rule: `ResampleRules.hpp`; same modes as forward; MAXPOOL requires the index tensor |
| SDPA Forward (dense) | Q = K = V one float storage type; O any | Op-defined | CPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaFwd`); see [SDPA Restrictions](#sdpa-restrictions) |
| SDPA Forward (ragged) | Native: all BFP16, or FP8 E4M3 Q/K/V with BFP16 O; other types through the dense rewrite | Op-defined | CPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaRaggedFwd`); selected when a Q/K/V/O tensor carries a `ragged_offset`; see [SDPA Restrictions](#sdpa-restrictions) |
| SDPA Backward | FP32, FP16, BFP16, each tensor independent | Op-defined | CPU Reference | Rule: `SdpaRules.hpp` (`acceptsSdpaBwd`); see [SDPA Restrictions](#sdpa-restrictions) |
| BlockScale Quantize | FP32, FP16, BFP16 in; float storage, FP6, FP4 out | Op-defined | CPU Reference | Rule: `BlockScaleRules.hpp`; see [Block-Scale Quantization](#block-scale-quantization) |
| BlockScale Dequantize | float storage, FP6, FP4 in; FP32, FP16, BFP16 out | Op-defined | CPU Reference | Rule: `BlockScaleRules.hpp`; see [Block-Scale Quantization](#block-scale-quantization) |
| Pointwise Unary | Float storage and FP64; INT32 for a few modes; BOOLEAN for `LOGICAL_NOT` | All | CPU Reference | Rule: `PointwiseRules.hpp`; `GEN_INDEX` outputs INT32; see [Pointwise Restrictions](#pointwise-restrictions) |
| Pointwise Binary | Float storage and FP64; INT32 for a few modes; BOOLEAN for logical modes | All | CPU Reference | Rule: `PointwiseRules.hpp`; `CMP_*` outputs BOOLEAN; see [Pointwise Restrictions](#pointwise-restrictions) |
| Pointwise Ternary | Float storage, FP64, INT32 or BOOLEAN data; BOOLEAN mask | All | CPU Reference | Rule: `PointwiseRules.hpp`; `BINARY_SELECT` only |

## Data-Type Rules

Both references decide which data types a node may carry by asking one shared rule per operation, in
`test_sdk/include/hipdnn_test_sdk/utilities/reference_rules/` (`RuleCommon.hpp` holds the shared
helpers; `ReferenceDataTypeRules.hpp` includes every rule). A rule header holds, for its operation:

- a `<Op>DataTypes` struct with the data type of every tensor role and the compute type; an optional
  tensor the node does not carry reads as `UNSET`;
- a reader, `<op>DataTypes(node, tensorMap)`, which throws `std::invalid_argument` for a missing
  required tensor or a node of another operation;
- `accepts<Op>(types)`, the rule itself;
- for operations with defaults, `resolve<Op>DataTypes(types)`, which fills the type an absent tensor
  takes. Both executors run with the resolved types.

A rule names type families per tensor role, not tuples. The CPU plans are not templated: each operand is
converted to the node's compute type on load (`ComputeTypeTensor`,
`cpu_graph_executor/detail/ComputeTypeTensor.hpp`), the reference runs in that type, and each result is
stored back with the rounding of its storage type. FP8 stores round to nearest even and saturate. The
GPU reference passes the same run-time types to HipRTC, so the two agree on what a node may carry.

Terms used below:

- **Float storage types**: FP32, FP16, BFP16 and the four FP8 formats (`FP8_E4M3`, `FP8_E5M2`,
  `FP8_E4M3_FNUZ`, `FP8_E5M2_FNUZ`).
- **Compute types**: FP32, FP64, FP16 and BFP16, unless a row says otherwise. FP16 and BFP16 compute rounds
  after every operation on the CPU. By default the executors raise every floating-point compute type
  narrower than FP32 (FP16, BFP16, FP8, FP6, FP4) to FP32 before the rules see it; see
  [Compute precision](#compute-precision).
- "Independent" means the roles may each take any accepted type; "A = B" is a tie that the node must
  satisfy.

| Rule header | Operations | Accepted data types |
|-------------|------------|---------------------|
| `BatchnormRules.hpp` | BatchNorm forward inference, forward inference with variance, forward training, backward | The data tensors (`x`, `y`; backward `dy`, `x`, `dx`) are independent float storage types. The per-channel tensors (`scale`, `bias`; backward `scale`, `dscale`, `dbias`) are one type, FP32, FP16 or BFP16 (no FP8). The statistics tensors (`mean`, inverse variance or variance, and in training the running statistics) are one type, FP32, FP16 or BFP16, and need not equal the scale type. Compute type: FP32, FP64, FP16 or BFP16. `epsilon` and `momentum` are scalars read as double and can have any type. Optional roles: in training the batch statistics, `momentum` and the running statistics; in backward the saved statistics. An absent statistics tensor takes the type of the first statistics tensor the node does carry, else the scale's type |
| `ConvolutionRules.hpp` | Convolution forward (`x`, `w`, `y`), backward data (`dy`, `w`, `dx`), backward weights (`x`, `dy`, `dw`) | Each tensor any float storage type, in any combination. Compute type: FP32, FP64, FP16 or BFP16. FP8 data is not scaled by the node; a graph scales with separate pointwise nodes |
| `MatmulRules.hpp` | Matmul (`a`, `b`, `c`) | Each tensor any float storage type, in any combination; the products accumulate in the compute type and `c` is that accumulator converted to its own type. Compute type: FP32, FP64, FP16 or BFP16 |
| `MatmulRules.hpp` | MoE grouped matmul forward (`token`, `weight`, `output`) | Float storage types, in any combination, accumulated in the compute type. `first_token_offset` is INT32; `token_index` and `token_ks` are INT32 or absent. Which routing tensors a mode needs is the routing contract (`checkMoeGroupedMatmulRouting`), not a data-type rule |
| `MatmulRules.hpp` | MoE grouped matmul backward (`doutput`, `token`, `dweight`) | Float storage types, in any combination, accumulated in the compute type; `first_token_offset` is INT32 |
| `LayernormRules.hpp` | Layernorm forward | `x` and `y` each a float storage type; `scale`, `bias`, `mean` and inverse variance each FP32, FP16 or BFP16 (no FP8); `scale` = `bias`; `mean` = inverse variance. `mean` and inverse variance are optional (inference phase); an absent one takes the type of the one the node carries, else `scale`'s type. Compute type: FP32, FP64, FP16 or BFP16 |
| `LayernormRules.hpp` | Layernorm backward | `dy`, `x`, `dx` independent float storage types; `scale`, `dscale`, `dbias` one type, FP32, FP16 or BFP16 (no FP8); `mean` = inverse variance, FP32, FP16 or BFP16 (no FP8), optional and defaulted as in forward. Compute type: FP32, FP64, FP16 or BFP16 |
| `RMSNormRules.hpp` | RMSNorm forward | `x` and `y` float storage types; `scale` and `bias` FP32, FP16 or BFP16 (no FP8), `scale` = `bias`. `bias` is optional and takes the scale's type when absent. The inverse RMS is computed in the compute type and converted to its tensor's type, FP32, FP64, FP16 or BFP16 (an absent one resolves to the compute type). Compute type: FP32, FP64, FP16 or BFP16 |
| `RMSNormRules.hpp` | RMSNorm backward | `dy`, `x`, `dx` independent float storage types; `scale`, `dscale`, `dbias` one type, FP32, FP16 or BFP16 (no FP8); `dbias` is optional and takes the scale's type when absent. The inverse RMS input is FP32, FP64, FP16 or BFP16 and is converted to the compute type when read. Compute type: FP32, FP64, FP16 or BFP16 |
| `ReductionRules.hpp` | Reduction (`x`, `y`) | Each any float storage type, in any combination; the reduction runs in the compute type (FP32, FP64, FP16 or BFP16). Modes and ranks are a builder limit, see [Reduction Modes](#reduction-modes) |
| `ResampleRules.hpp` | Resample forward (`x`, `y`) and backward (`dy`, `dx`) | Each any float storage type, in any combination; compute type FP32, FP64, FP16 or BFP16. The index tensor is absent or INT32. Whether a mode needs an index is a builder limit, see [Resample Modes](#resample-modes) |
| `SdpaRules.hpp` | SDPA forward (dense), ragged forward, backward | The arithmetic is always FP32; `compute_data_type` is read but not checked (bundles name FP16 and BFP16 there). See the SDPA summary below and [SDPA Restrictions](#sdpa-restrictions) |
| `BlockScaleRules.hpp` | BlockScale quantize, dequantize | See [Block-Scale Quantization](#block-scale-quantization) |
| `PointwiseRules.hpp` | Pointwise unary, binary, ternary | Per mode class; see [Pointwise Restrictions](#pointwise-restrictions) |

SDPA rule summary:

| Operation | Q, K, V | O and gradients | Additive mask (`attn_mask`) |
|-----------|---------|-----------------|-----------------------------|
| Dense forward (`acceptsSdpaFwd`) | One type: FP32, FP16, BFP16 or an FP8 format. FP8 Q/K/V need the Q/K/V descales, which the builder's structural gate checks | `O` any float storage type, independent of Q | Absent, or FP32, FP16 or BFP16 |
| Ragged forward, native plan (`acceptsSdpaRaggedFwd`) | One type: BFP16, or `FP8_E4M3` | `O` BFP16 | None: the native plan declines a mask, and the graph goes to the dense rewrite |
| Backward (`acceptsSdpaBwd`) | Q, K, V, O, dO each FP32, FP16 or BFP16, independent; no FP8, because the backward node has no descale operands and the data would be read undecoded | dQ, dK, dV each FP32, FP16 or BFP16, independent | Absent, or FP32, FP16 or BFP16; a `dbias` output, when present, has the mask's type |

The auxiliary SDPA operands have one fixed type each and are checked with their shapes by the structural
gates (`isSupportedSdpaFwdNode`, `isSupportedSdpaBwdNode`, `isSupportedRaggedSdpaFwdNode`): FP32 for
`stats`, `Max`, `Sum_exp`, the scales, descales, `amax` outputs and the dropout mask; INT32 for `seq_len`
and page tables; UINT8 for the block mask. The attention sink (forward and backward) and the backward
`dsink_token` output are each absent, FP32, or the Q tensor's data type.

## Compute precision

By default the reference computes in at least float. A node whose `compute_data_type` is a floating-point
type narrower than FP32 (FP16, BFP16, or an FP8, FP6 or FP4 type) runs in FP32. FP32 and FP64 run as the
node states them, and so do the integer types, BOOLEAN and UNSET. SDPA always computes in FP32, whatever
the node says. The data-type rules therefore see the raised compute type: a node that names FP16 or FP8
compute is accepted wherever the same node with FP32 compute is, even for a pointwise mode whose rule
declines FP16 compute.

`ReferenceComputePolicy::GRAPH` keeps the node's compute type exactly, so FP16 and BFP16 compute round
after every operation, as the graph asks. Choose the policy when you create the executor:

```cpp
hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor floatCompute; // default: AT_LEAST_FLOAT
hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor graphCompute(
    hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);
```

The executor applies the policy when a graph enters `isApplicable()` or `execute()`, by rewriting the node
compute types in a copy of the graph (`applyReferenceComputePolicy`, `ReferenceComputePolicy.hpp`). The
caller's buffer is not changed, and the plans and rules are unaware of the policy. In the integration
tests the policy is `--reference-compute float|graph` (`HIPDNN_TEST_REFERENCE_COMPUTE`), which applies to
the CPU and the GPU reference alike; see the
[integration test docs](../../../dnn-providers/integration-tests/docs/running-tests.md#command-line-reference--hipdnn_integration_tests).

## Implementation Details

### BatchNormalization Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| BatchNorm Forward Inference | `BatchnormFwdInferencePlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormInference`) | Inference-mode forward pass |
| BatchNorm Forward Inference with Variance | `BatchnormFwdInferenceWithVariancePlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormInferenceVariance`) | Inference-mode with variance forward pass |
| BatchNorm Forward Training | `BatchnormTrainPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormTrain`) | Training-mode forward pass with statistics |
| BatchNorm Backward | `BatchnormBwdPlanBuilder` | `BatchnormRules.hpp` (`acceptsBatchnormBackward`) | Gradient computation |

### Convolution Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Convolution Forward | `ConvolutionFwdPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionFwd`) | Forward convolution |
| Convolution Backward Data | `ConvolutionBwdPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionBwd`) | Data gradient computation |
| Convolution Backward Weights | `ConvolutionWrwPlanBuilder` | `ConvolutionRules.hpp` (`acceptsConvolutionWrw`) | Weight gradient computation |

### Matmul Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Matmul | `MatmulPlanBuilder` | `MatmulRules.hpp` (`acceptsMatmul`) | Generic matrix multiplication |
| MoE Grouped Matmul Forward | `MoeGroupedMatmulPlanBuilder` | `MatmulRules.hpp` (`acceptsMoeGroupedMatmul`) | Mixture-of-experts grouped matrix multiplication |
| MoE Grouped Matmul Backward | `MoeGroupedMatmulBwdPlanBuilder` | `MatmulRules.hpp` (`acceptsMoeGroupedMatmulBwd`) | Gradient of the grouped matrix multiplication |

### Normalization Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Layernorm Forward | `LayernormFpropPlanBuilder` | `LayernormRules.hpp` (`acceptsLayernormFwd`) | Layer normalization forward pass |
| Layernorm Backward | `LayernormBpropPlanBuilder` | `LayernormRules.hpp` (`acceptsLayernormBwd`) | Layer normalization gradients |
| RMSNorm Forward | `RMSNormFwdPlanBuilder` | `RMSNormRules.hpp` (`acceptsRMSNormFwd`) | RMS normalization forward pass |
| RMSNorm Backward | `RMSNormBwdPlanBuilder` | `RMSNormRules.hpp` (`acceptsRMSNormBwd`) | RMS normalization gradients |

### Reduction, Resample and SDPA Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| Reduction | `ReductionPlanBuilder` | `ReductionRules.hpp` (`acceptsReduction`) | Reduction over the dimensions where the output size is 1 |
| Resample Forward | `ResampleFwdPlanBuilder` | `ResampleRules.hpp` (`acceptsResampleFwd`) | Pooling-style resampling |
| Resample Backward | `ResampleBwdPlanBuilder` | `ResampleRules.hpp` (`acceptsResampleBwd`) | Resampling gradient |
| SDPA Forward (dense) | `SdpaFwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaFwd`) | Scaled dot-product attention forward pass |
| SDPA Forward (ragged) | `SdpaRaggedFwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaRaggedFwd`) | Packed (RFC-0014 ragged) attention forward pass |
| SDPA Backward | `SdpaBwdPlanBuilder` | `SdpaRules.hpp` (`acceptsSdpaBwd`) | Scaled dot-product attention gradients |

### Block-Scale Quantization Operations

| Operation | Plan Builder | Rule header | Description |
|-----------|-------------|-------------|-------------|
| BlockScale Quantize | `BlockScaleQuantizePlanBuilder` | `BlockScaleRules.hpp` (`acceptsBlockScaleQuantize`) | Quantize to a narrow type with per-block scales |
| BlockScale Dequantize | `BlockScaleDequantizePlanBuilder` | `BlockScaleRules.hpp` (`acceptsBlockScaleDequantize`) | Dequantize a narrow type with per-block scales |

### Pointwise Operations

| Operation Type | Plan Builder | Rule header | Supported Operations |
|----------------|-------------|-------------|---------------------|
| Unary Operations | `PointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | RELU_FWD, SIGMOID_FWD, TANH_FWD, ABS, NEG, GELU_FWD, GELU_APPROX_TANH_FWD, SWISH_FWD, IDENTITY, EXP, LOG, SQRT, RSQRT, RECIPROCAL, SIN, TAN, ERF, CEIL, FLOOR, ELU_FWD, SOFTPLUS_FWD, LOGICAL_NOT (BOOLEAN only), GEN_INDEX (INT32 output only) |
| Binary Operations | `PointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | ADD, SUB, MUL, DIV, ADD_SQUARE, MAX_OP, MIN_OP, CMP_EQ, CMP_NEQ, CMP_GT, CMP_GE, CMP_LT, CMP_LE, LOGICAL_AND (BOOLEAN only), LOGICAL_OR (BOOLEAN only), RELU_BWD, SIGMOID_BWD, TANH_BWD, GELU_BWD, GELU_APPROX_TANH_BWD, SWISH_BWD, ELU_BWD, SOFTPLUS_BWD |
| Ternary Operations | `PointwisePlanBuilder` | `PointwiseRules.hpp` (`acceptsPointwise`) | BINARY_SELECT (BOOLEAN mask) |

The names are the `PointwiseMode` values of the serialized graph. The frontend spells `MAX_OP` and
`MIN_OP` as `PointwiseMode::MAX` and `PointwiseMode::MIN`.

The pointwise reference honors the node `compute_data_type`: operations that perform arithmetic
evaluate their intermediate math in that compute type before rounding to the output type. The compute
types a node may name depend on its mode, see [Pointwise Restrictions](#pointwise-restrictions); a node
whose compute type the rule does not accept is declined.

`CMP_*` and `LOGICAL_*` outputs must have their tensor data type explicitly set to `BOOLEAN`, and
`GEN_INDEX` outputs must be set to `INT32`; generic pointwise output inference otherwise uses the
graph's intermediate data type.

`GEN_INDEX` requires `axis_tensor_uid` (an axis index, not a tensor UID, despite the name) in the range
`0..rank-1` of the output tensor. The frontend sends an unset axis as `-1`, and the backend rejects a
missing or out-of-range axis when it finalizes the pointwise operation (`HIPDNN_STATUS_BAD_PARAM`), so a
graph built through the frontend never reaches an engine or a reference with one. A serialized graph that
bypasses the backend can, and this reference declines it in `isApplicable`, with the same range.

Scalar attributes (`relu_*`, `swish_beta`, `elu_alpha`, `softplus_beta`) that a mode does not use are
ignored. The frontend sends only the attributes of the node's mode, so a graph built through it carries no
other; see **API parity with cuDNN** under [Pointwise Restrictions](#pointwise-restrictions).

A pointwise node is declined, rather than failing at execution, when an input does not broadcast to
the output shape.

Input operands may be scalars: a baked compile-time constant, a runtime scalar with a default, or a
pure runtime scalar read from the variant pack. A scalar is treated as a one-element tensor that
broadcasts to the output shape. The GPU reference declines a node with such an operand.

The data types a pointwise node may carry, by mode class, are in
[Pointwise Restrictions](#pointwise-restrictions).

## Operation Restrictions

### Pointwise Restrictions

**Data types.** `acceptsPointwise(mode, types)` in `PointwiseRules.hpp` dispatches on the mode's class
(`pointwiseModeClass`). It has no per-tuple list: `in0`, `in1`, `in2`, the output and the compute type are
each checked against a family. Pointwise operands may be FP64 (the only operation that takes FP64 tensors),
so the pointwise float storage types are FP32, FP16, BFP16, FP64 and the four FP8 formats. "Wide" compute
is FP32 or FP64.

| Mode class | Modes | Operand and output types | Compute type |
|------------|-------|--------------------------|--------------|
| Arithmetic | Every unary mode except `LOGICAL_NOT` and `GEN_INDEX`; every binary mode except `CMP_*` and `LOGICAL_*` (the backward modes are binary) | `in0`, `in1` (binary) and the output each any pointwise float storage type, in any combination. Or, for `RELU_FWD`, `ADD`, `SUB`, `MUL`, `MAX_OP` and `MIN_OP` only, all INT32 | Wide. FP16 or BFP16 only for every binary mode and for the unary modes `IDENTITY`, `ABS`, `NEG`, `RELU_FWD`, `SIGMOID_FWD`, `TANH_FWD`, `SWISH_FWD`, `EXP`, `RECIPROCAL`, `GELU_APPROX_TANH_FWD`, `ELU_FWD` and `SOFTPLUS_FWD`. INT32 data: wide only |
| Comparison | `CMP_EQ`, `CMP_NEQ`, `CMP_GT`, `CMP_GE`, `CMP_LT`, `CMP_LE` | Two inputs of any pointwise float storage type, in any combination (FP32 with FP16, FP16 with BFP16, FP64 with FP32, ...), or two INT32 inputs, which compare exactly as integers. The output is BOOLEAN. An INT32 input beside a float one is declined | FP32, FP64, FP16 or BFP16 for float inputs; wide for INT32 inputs |
| Logical | `LOGICAL_AND`, `LOGICAL_OR`, `LOGICAL_NOT` | BOOLEAN in and out | Not used, but the rule still requires one of FP32, FP64, FP16, BFP16 |
| Index | `GEN_INDEX` | An INT32 output. `IN_0` is never read and may be any pointwise float storage type or INT32 | Not used, but one of FP32, FP64, FP16, BFP16 or INT32 |
| Select | `BINARY_SELECT` | `in0`, `in1` and the output one type (a pointwise float storage type, INT32 or BOOLEAN); BOOLEAN mask in `in2` | Not used, but as for the logical modes |

Notes on the arithmetic class:

- With INT32 data the arithmetic runs in FP32 or FP64. In FP32, integer values above 2^24 lose exactness;
  comparisons of integer inputs are exact. `ABS` and `NEG` are declined for INT32 because their result
  overflows `int32` for `INT32_MIN`, and every other mode has no integer meaning.
- The unary modes `GELU_FWD`, `LOG`, `SQRT`, `RSQRT`, `SIN`, `TAN`, `ERF`, `CEIL` and `FLOOR` compute in FP32
  or FP64 only (`acceptsNarrowCompute` in `PointwiseRules.hpp`). The shared rule applies the limit to both
  references: a node that names FP16 or BFP16 compute for one is declined under the `GRAPH` policy and runs in
  FP32 under the default one.
- FP8 operands load exactly and results are stored as the output's FP8 format with round-to-nearest-even,
  saturating.

**Where the references differ.** Neither the modes nor the data types are a difference: both executors
implement every mode in the tables above and call the same rule. The differences are builder-level feature
limits. The CPU reference has no rank limit and runs scalar operands. The GPU reference addresses at most 5
dimensions and declines a node with a pass-by-value operand (a baked or runtime scalar). Both decline ragged
tensors. See
[GPU Reference Implementation - Operation Support](../../../dnn-providers/integration-tests/docs/OperationSupport-GpuReferenceImpl.md#pointwise-modes).

**Parameters.**

| Parameter | Used by | Default when unset |
|-----------|---------|--------------------|
| `relu_lower_clip` | `RELU_FWD`, `RELU_BWD` | 0 |
| `relu_upper_clip` | `RELU_FWD`, `RELU_BWD` | largest finite FP32 value |
| `relu_lower_clip_slope` | `RELU_FWD`, `RELU_BWD` | 0 |
| `swish_beta` | `SWISH_FWD`, `SWISH_BWD` | 1 |
| `elu_alpha` | `ELU_FWD`, `ELU_BWD` | 1 |
| `softplus_beta` | `SOFTPLUS_FWD`, `SOFTPLUS_BWD` | 1 |
| `axis_tensor_uid` (the axis) | `GEN_INDEX` | None: required, in `0..rank-1` |

A parameter a mode does not use is ignored by both references: neither declines the node nor throws at
execution. The frontend never sends one, so only a serialized graph or a caller of the backend API can carry one.

**API parity with cuDNN.** The `GEN_INDEX` axis and the mode parameters follow cudnn-frontend v1.24.0
(`include/cudnn_frontend/node/pointwise.h`, the mode-specific chain in `create_cudnn_operations`) and the cuDNN
backend reference (`CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` / `CUDNN_BACKEND_POINTWISE_DESCRIPTOR`):

| Item | cuDNN | hipDNN |
|------|-------|--------|
| `GEN_INDEX` axis not set | cudnn-frontend v1.24.0 sends `get_axis().value_or(-1)` as `CUDNN_ATTR_POINTWISE_AXIS`. `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` documents `CUDNN_STATUS_BAD_PARAM` when an axis is outside the valid range `[0, input_dim_size - 1]` (`CUDNN_BACKEND_POINTWISE_DESCRIPTOR` sets the attribute's default to `-1`) | The frontend sends `-1` as well. The backend rejects it, and any axis outside `[0, out0_rank - 1]`, when `PointwiseOperationDescriptor` is finalized (`finalize()` / `fromNode()`) with `HIPDNN_STATUS_BAD_PARAM`, so building the operation graph (`Graph::build_operation_graph`) fails; the frontend's `validate()` does not check the axis |
| `GEN_INDEX` axis range | `[0, input_dim_size - 1]` (`CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR`) | `[0, out0_rank - 1]` of `OUT_0` (a documented divergence; see [KNOWN_DIVERGENCES.md](KNOWN_DIVERGENCES.md)). `IN_0` is required by the API (supplies `OUT_0` shape when `OUT_0` dims are inferred) and is never read |
| A parameter of another mode | cudnn-frontend v1.24.0 sets the parameters in a chain gated by the node's mode (ReLU, ELU, softplus, swish, `GEN_INDEX`), so another mode's parameter is never sent | The frontend gates the same way. Stray C-API attributes on `PointwiseOperationDescriptor` are not rejected at finalize, and the reference implementations ignore them |


**Shapes and layouts.** Every tensor is addressed through its own strides, so channels-last (NHWC), mixed
layouts across the operands and the output, and padded (non-packed) strides all work. Every input broadcasts
to the output: right-aligned, each dimension equal to the output's or 1, and an input may have a lower rank
than the output. There is no rank limit. The GPU reference addresses at most 5 dimensions
(`GpuReferencePointwise::MAX_DIMS`) and declines a deeper pointwise node, so a graph with a 6-D or deeper
output is only ever run by this reference.

### Reduction Modes

`ADD`, `AVG`, `AMAX`, `NORM1`, `NORM2`, `MUL`, `MUL_NO_ZEROS`, `MIN_OP`, `MAX_OP`. Input and output must
have the same rank; each output dimension must equal the input dimension or be 1, and at least one
dimension must be reduced.

### SDPA Restrictions

Design, the full feature table for both references, and how they are tested:
[SdpaReferenceImplementations.md](SdpaReferenceImplementations.md).

| Feature | Dense SDPA Forward | Ragged SDPA Forward | SDPA Backward |
|---------|--------------------|---------------------|---------------|
| Log-sum-exp `stats` output | Supported | Supported (`FP32`): dense `[B, H, Sq, 1]`, or ragged with its own `INT32` `ragged_offset` in any layout the ragged container accepts (`[H, T]` or `[T, H]`), with Q's per-batch lengths | Required input |
| Variable sequence lengths (`seq_len_q` / `seq_len_kv`, padding) | Supported: both INT32 tensors, one value per batch | Supported, both or neither: they bound the per-batch lengths. Without them each `ragged_offset` block, clamped to `S_max`, is the length | Supported (same rules as dense forward) |
| Cumulative sequence lengths (`cu_seq_len_q` / `cu_seq_len_kv`, cuDNN 9.24+, 9.25+ when mixed with `seq_len_*` on the other side; forward only) | Supported: INT32 `[B + 1, 1, 1, 1]`, stride 1, requires `padding_mask = true`; mutually exclusive with `seq_len_*` per side; mixed forms supported | Supported (same rules as dense forward) | Not applicable (forward-only) |
| Diagonal band (`left_bound`, `right_bound`, `diagonal_alignment`) | cuDNN semantics: `left_bound = L` keeps L keys up to and including the diagonal, `right_bound = R` keeps R keys past it; `left_bound = 0` is rejected | Same | Same |
| Dropout with an explicit mask (`dropout_mask` FLOAT [B or 1, H or 1, Sq, Skv] + one-element `dropout_scale`; backward also `dropout_scale_inv`) | Supported | Through the dense rewrite | Supported |
| Philox dropout (`dropout_probability`, seed, offset; SEM-015) | Supported only with an `rng_dump` output (FLOAT [B, H, Sq, Skv]): the engine's dumped keep mask is applied as the explicit mask with scale 1/(1−p). Without `rng_dump`, not supported | Through the dense rewrite (same rule) | Supported only with an `rng_dump` output, same rule: the dumped mask is applied with `dropout_scale = 1/(1−p)` and `dropout_scale_inv = 1−p` |
| `is_deterministic_algorithm`, `max_total_seq_len_q/kv` (backward; SEM-029) | - | - | Accepted: the reference is deterministic and does not read `max_total_seq_len_q/kv` |
| ALiBi (`alibi_mask`) | Supported: cuDNN slopes, `(skv - sq) * slope(h)` added after the bias; needs top-left causal (`right_bound = 0`) (SEM-021) | Through the dense rewrite | Supported (same rules) |
| `padding_mask` without both sides having a length tensor (`seq_len_*` or `cu_seq_len_*`) | Not supported | Not supported | Not supported |
| Additive attention bias (`attn_mask`) | Supported | Through the dense rewrite | Supported |
| Bias gradient (`dbias` output) | - | - | Supported when a bias is set; `dbias` must have the bias tensor's shape and dtype |
| Paged KV cache (cuDNN layout; requires both seq_len tensors) | Supported: K, V or both, each with its own block size; table width `ceil(max_seq_len_kv / block_size)`; an unset extent is inferred as cuDNN does (SEM-009) | Through the dense rewrite (ragged Q over paged K/V) | - |
| Attention sink (`sink_token`: absent, FLOAT, or Q's data type; `[1, H, 1, 1]`; backward `dsink_token`: absent, FLOAT, or Q's data type, `-Σ exp(sink - LSE) * D`; SEM-022) | Supported; the log-sum-exp `stats` include the sink | Through the dense rewrite | Supported: `dsink_token` requires `sink_token`, and `stats` must include the sink |
| Block-sparse attention (`block_mask`, UINT8, one bit per 128 x 128 tile; SEM-025) | Supported | Through the dense rewrite (below) | - |
| Softmax max / sum-exp stats outputs (cuDNN `Max`, `Sum_exp`; FLOAT [B, H, Sq, 1]) | Supported: `Max` includes the sink logit; a row with no live key and no sink has `Max` = -inf, `Sum_exp` = 0 | Through the dense rewrite (below) | - |
| Ragged tensors | Through the dense rewrite (below) | Required on every Q/K/V/O | Through the dense rewrite (below) |
| FP8 inputs | Requires Q/K/V descale tensors; descales rejected for non-FP8 inputs. cuDNN `sdpa_fp8` softmax and output scaling: `scale_s` with `descale_s`, `scale_o`, and the `amax_s` / `amax_o` outputs, each a one-element `FLOAT` tensor (SEM-024); not with dropout | Optional `FLOAT` Q/K/V descales (scalar `[1]` or per KV head `[B, H_kv, 1, 1]`) for any Q/K/V type; softmax descale, softmax/output scales and amax go through the dense rewrite | - |

"Not supported" means the reference reports the graph as not applicable. Every attribute is implemented,
declined, or an accepted engine hint (`generate_stats`, `mma_core_mode`, `implementation`, `compute_data_type`).
"Through the dense rewrite" means the native ragged plan declines the feature and the executor runs the
graph through the dense rewrite (below) under the dense column's rules.
The rule header (`SdpaRules.hpp`) states the accepted types per role: dense forward takes Q = K = V in one of
FP32, FP16, BFP16 or the four FP8 formats with any float storage type for O; native ragged forward takes all
BFP16 or `FP8_E4M3` Q/K/V with BFP16 O; backward takes FP32, FP16 or BFP16 for every tensor.

The ragged plan matches the GPU reference's ragged plan. It needs RFC-0014 tensors with logical
`[B, H, S, D]` dims, an `INT32` `ragged_offset` aux on every primary, and strides the ragged container
accepts: token-major, head-major, a padded token stride, and shifted or non-monotonic origins with
`seq_len` / `cu_seq_len`. The container rejects layouts that alias. Applicability sees only graph attributes, not offset values: layouts that depend on the values are rejected when the tensor is built (bundle load), or with `std::invalid_argument` at execute for callers passing raw pointers. Per-batch lengths come from `seq_len_q/kv` or `cu_seq_len_q/kv` when
bound (both sides or neither; `cu_seq_len_*` requires `padding_mask = true`, as `isSupportedSdpaPadding`), else from the
`ragged_offset` blocks clamped to `S_max`. A node is keyed as ragged when any of its Q/K/V/O tensors
has a `ragged_offset`. The ragged plan needs all four to be ragged, and the dense plan rejects any
ragged tensor. So a partly ragged node is declined by both plans and left to the dense rewrite, which declines it too.

Ragged graphs the native ragged plan declines, and ragged backward graphs, run through the dense
rewrite when it accepts them (`RaggedSdpaDensify.hpp`): the packed tensors are unpacked into dense padded ones with the
per-batch lengths (`seq_len` when supplied, else the offset blocks) as `seq_len_q/kv`, the dense plan
runs, and the outputs are packed back. They therefore support everything the dense forward and
backward columns list. The rewrite serves `Max` and `Sum_exp` (bound by `seq_len_q`), `INT64`
offsets and ragged Q over non-ragged paged K/V. What it declines (for example a `ragged_offset` on
paged K/V, a non-`INT32` `seq_len`) is listed in RFC 0014 §4.10; such a graph is unsupported.

The semantics the references implement (cuDNN's), and every place where cuDNN, PyTorch, vLLM and
FlashAttention-style kernels disagree, are recorded in the [SDPA semantics register](SdpaSemanticsRegister.md).
A row with no live key produces O = 0 and LSE = -inf in forward and contributes zero to every gradient in
backward.

### Resample Modes

Forward and backward accept `MAXPOOL`, `AVGPOOL_EXCLUDE_PADDING` and `AVGPOOL_INCLUDE_PADDING` with
`NEG_INF_PAD` or `ZERO_PAD` padding. The rule's index role is either `UNSET` (no index tensor) or `INT32`
(index tensor present); `ResampleRules.hpp` does not say whether a node needs one. That follows from the
mode: backward `MAXPOOL` requires the index tensor.

### Block-Scale Quantization

`BlockScaleRules.hpp` accepts, for both operations, compute type FP32 only. FP64 is implemented on the CPU but
not enabled: the GPU kernels' `max`, `min`, `nearbyint` and `exp2` calls are not verified for double and are
ambiguous overloads for FP16 and BFP16.

| Operation | Value / input (`x`) | Block-scaled operand | Scale |
|-----------|--------------------|----------------------|-------|
| Quantize | FP32, FP16 or BFP16 | `y`: FP32, FP16, BFP16, an FP8 format, FP4 (`FP4_E2M1`) or FP6 (`FP6_E2M3`, `FP6_E3M2`) | By the type of `y` (below) |
| Dequantize | `x`: FP32, FP16, BFP16, an FP8 format, FP4 or FP6 | `y`: FP32, FP16 or BFP16 | By the type of `x` (below) |

The scale type depends on the block-scaled operand (`y` of a quantize, `x` of a dequantize): FP32, FP16 and
BFP16 take an FP32 scale; an FP8 format takes an FP32 or an `FP8_E8M0` scale; FP4 and FP6 take an `FP8_E8M0` scale
(`isMxNarrowStorageType`). A scale type that cannot span the ratio of a block's largest magnitude to the output
type's largest finite value, such as `FP8_E8M0` for an FP32 `y`, is not accepted.

## Use in the Integration Tests

The integration test project selects this implementation with `--verification-mode cpu` (or as the last
step of the default `auto` chain). The harness only registers bundles for CPU validation when every
node type in the graph is in its CPU-required set. That set is a subset of the operations above:
BatchNorm (all four variants), Layernorm (forward/backward), RMSNorm (forward/backward), Pointwise, and
SDPA forward and backward (see `ReferenceOpCoverage.cpp` in the integration test project). SDPA bundles are
additionally limited to `quick`-tier bundles with a bounded working set, to keep CPU time down. See the
[integration test docs](../../../dnn-providers/integration-tests/docs/running-tests.md#verification-modes)
for the verification modes.

A graph is covered only when every one of its nodes is in the set, so a fused graph such as Convolution
Forward + Pointwise is outside it. Convolution Forward and Matmul are not in the CPU set on purpose: no
golden-bearing bundle uses them, and the CPU lane has a cost gate only for SDPA. The GPU lane is the fast route
for them. Its set holds Convolution Forward, Pointwise and SDPA, so it covers Convolution Forward + Pointwise
too. Pointwise is in it because the GPU reference implements every pointwise mode this one does, which
`TestPointwiseReferenceParity` requires of the entry. A pointwise node the GPU reference still declines (an output
of rank above 5, a pass-by-value operand) is a capability miss, as for any operation the GPU cannot run; see the
[GPU document](../../../dnn-providers/integration-tests/docs/OperationSupport-GpuReferenceImpl.md#pointwise-modes).

## Legend

### Datatypes
- **FP16**: Half-precision floating point (16-bit)
- **BFP16**: Brain floating point (16-bit)
- **FP32**: Single-precision floating point (32-bit)
- **FP8 (E4M3, E5M2, E4M3_FNUZ, E8M0)**: 8-bit floating point; E8M0 is the exponent-only block scale type
- **FP6 (E2M3, E3M2), FP4 (E2M1)**: Micro-scaling (MX) narrow floating point types, used by block-scale quantization only
- **FP64**: Pointwise tensors; also a compute type for the operations whose rule lists it
- **INT32**: Index tensors (resample), MoE routing tensors, `GEN_INDEX` outputs, SDPA `seq_len` and page tables, and the pointwise INT32 data, `CMP_*` and `BINARY_SELECT` operands
- **BOOLEAN**: Comparison and logical outputs, and `BINARY_SELECT` masks

### Layouts
- **NCHW**: Batch, Channels, Height, Width (2D, channel-first)
- **NHWC**: Batch, Height, Width, Channels (2D, channel-last)
- **NCDHW**: Batch, Channels, Depth, Height, Width (3D, channel-first)
- **NDHWC**: Batch, Depth, Height, Width, Channels (3D, channel-last)
- **All**: Any stride layout; the operation does not constrain dimension ordering
- **Any rank >= 2**: Matmul `(...batch, M, K)` x `(...batch, K, N)`; batch normalization `(N, C, ...spatial)`
- **Op-defined**: Dimension ordering is fixed by the operation's definition, not by a layout name

> **Note:** The layout names (NCHW, NHWC, etc.) describe the **memory layout** controlled by
> strides. Dimension ordering is operation-specific: convolution uses `(N, C, H, W)` /
> `(N, C, D, H, W)` ordering, batch normalization uses `(N, C, ...spatial)` with any number of
> spatial dims, matmul uses `(...batch, M, K)` ordering,
> and pointwise operations are dimension-agnostic. See the
> [Porting Guide](./PortingGuide.md#tensor-dimensions-and-layouts) for details.

### Implementation
- **CPU Reference**: CPU-based reference implementation for validation

## Extension Guidelines

- **A new data-type combination of an existing operation** is a change to that operation's rule header in
  `reference_rules/` (its `accepts<Op>` and, when a type needs a default, `resolve<Op>DataTypes`). When the
  storage type is new to the references, also add its load and store to `ComputeTypeTensor` on the CPU, and its
  name to `hipRtcTypeName` (`gpu-ref/include/hipdnn-gpu-ref/detail/HipRtcTypeName.hpp`) and the kernels'
  `GpuRefTypes.h` on the GPU. No plan builder or key changes.
- **A new operation** adds a rule header (included from `ReferenceDataTypeRules.hpp`), a plan builder whose
  `isApplicable` calls the rule, and one `add(...)` line in `getPlanBuilders()` of
  `OperationSignatureKey` (and of `GpuOperationSignatureKey` when the GPU reference implements it). It also
  adds a rule test, `test_sdk/tests/utilities/reference_rules/Test<Op>Rules.cpp`, and a parity test,
  `dnn-providers/integration-tests/tests/TestGpu<Op>DataTypeParity.cpp`, which checks that both executors
  accept a node exactly when the rule does.
- A mode or feature limit that is not a data-type question (a pointwise rank the GPU kernels cannot address, a
  layout, a required optional tensor) lives in the plan builder, not in the rule.

## Related Documentation

- [hipDNN Operation Support](./OperationSupport.md) - Central hub for hipDNN operation support
- [GPU Reference Implementation - Operation Support](../../../dnn-providers/integration-tests/docs/OperationSupport-GpuReferenceImpl.md) - GPU counterpart in the integration test project
- [CPU Graph Executor Design](./rfcs/0001_CpuGraphExecutorDesign.md) - Detailed architecture documentation
- [Release Testing](./testing/RELEASE_TESTING.md) - Testing strategy and procedures
