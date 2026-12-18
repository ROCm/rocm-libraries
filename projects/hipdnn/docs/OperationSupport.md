# hipDNN Operation Support

This document provides an overview of operation support in hipDNN and guides you to detailed information about specific plugin implementations.

## About hipDNN Operation Support

hipDNN is a plugin-based deep learning library that provides graph-based operation support through various backend plugins. Each plugin implements specific operations with support for different datatypes, layouts, and features.

> [!IMPORTANT]
> ⚠️ **hipDNN is in the early phase of development.** Operation support continues to expand as the library matures. Check individual plugin documentation for current support details.

## Plugin-Specific Operation Support

hipDNN operations are implemented through plugins. Each plugin provides its own set of supported operations. For detailed information about what operations are available, please refer to the plugin-specific documentation:

### Available Plugins

- **[MIOpen Provider Plugin](../../../dnn-providers/miopen-provider/docs/OperationSupport.md)** - Integration with AMD's MIOpen library for GPU-accelerated deep learning operations
  - Convolution operations (Forward, Dgrad, Wgrad)
  - Batchnorm operations (Training, Backward, Inference)
  - Fused operation graphs
  - Standalone pointwise activation
  - Standalone pointwise unary elementwise (ABS, IDENTITY)
  - Standalone pointwise binary elementwise (ADD, SUB, MUL, MAX_OP, MIN_OP; the frontend spells the last two MAX and MIN)
  - Standalone reduction (ADD, MUL, MIN, MAX, AMAX, AVG, NORM1, NORM2)
  - Standalone resample forward (also served by the HIP MLops engine; the static engine ordering ranks `MIOPEN_ENGINE` first, so graphs both engines accept run on MIOpen, and when the HIP kernel provider is installed, graphs MIOpen declines fall through to HIP MLops if it accepts them)

- **[hipBLASLt Provider Plugin](../../../dnn-providers/hipblaslt-provider/docs/OperationSupport.md)** - Integration with AMD's hipBLASLt library that provides optimized GEMM operations.
  - Stand-alone Matmul (FP32/FP16/BF16 inputs and outputs, with optional fused bias and activation)
  - MX BlockScaleDequantize + GEMM (FP8 OCP, OCP MX FP6, and OCP MX FP4 inputs, including mixed pairs; gfx950 with any packed operand layout (FP8 A with FP6 B needs a row-major A), gfx1250 with K-contiguous A and B and the type pairs hipBLASLt has kernels for; on by default in TheRock — opt out with `-DTHEROCK_FLAG_HIPBLASLTPROVIDER_ENABLE_MX_GEMM=OFF`; off by default in standalone `hipblaslt-provider` and `rocm-libraries` superbuild builds — enable with `-DHIPBLASLTPROVIDER_ENABLE_MX_GEMM=ON`)

- **[HIP Kernel Provider Plugin](../../../dnn-providers/hip-kernel-provider/README.md)** - Custom HIP kernels compiled at run time with HIPRTC, plus assembly SDPA kernels. This provider has no separate operation support document.
  - HIP MLops operations: Batchnorm, Layernorm and RMSNorm (forward and backward), Resample (forward and backward). Served by the kernel ingestor's per-operation engines (`hipkernel:ResampleFwd`, `hipkernel:LayernormFwd`, ...), which accept the graphs below; a build with `-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF` serves none of them. The hand-written HIP MLops engine (`HIP_MLOPS_ENGINE`) was removed
    - Layernorm and RMSNorm need an input `x` of rank 4 or 5. The engine declines lower-rank graphs, such as the `[B, S, D]` transformer form.
    - Layernorm declines a graph whose scale, bias, mean, inverse variance, dscale or dbias tensor:
      - is passed by value;
      - is padded, overlaps itself, or orders its strides differently from `x`;
      - has dims other than `x`'s extents on the normalized dims and 1 elsewhere (scale, bias, dscale, dbias), or `x`'s extents on the other dims and 1 on the normalized dims (mean, inverse variance).
    - Layernorm backward needs `dx` to have the same data type as `x`.
    - Layernorm supports at most 2^22 - 1 rows and RMSNorm at most 2^24 - 1 rows, forward and backward. Rows are the product of `x`'s dims outside the normalized dims.
    - Resample declines graphs where an input extent plus its pre- and post-padding, or the product of the window extents, overflows int64. Its output (`y` forward, `dx` backward) may hold at most 2^32 - 256 elements.
  - ASM SDPA engine: SDPA forward and backward
  - Optional engines, off by default: HIP Flash2 SDPA forward (`ENABLE_HIP_FLASH2_ENGINE`). The kernel ingestor (`HIPDNN_ENABLE_KERNEL_INGESTOR`, RFC 0017) is on by default

#### HIP provider pointwise engines

Standalone pointwise is served by its own kernel-ingestor engine, separate from the per-operation normalization engines:

| Engine | Pointwise support | Constraints |
| --- | --- | --- |
| `hipkernel:StandalonePointwise` (`4178892485795623278`) | One pointwise node: 25 unary, binary and select modes, including parameterized/leaky ReLU, ELU, softplus, swish and GEN_INDEX | Optional kernel-ingestor pack. Rank 1-5, right-aligned broadcasting, positive padded/permuted strides, FLOAT compute and supported FLOAT/HALF/BFLOAT16 storage signatures. BOOLEAN masks/comparison outputs and GEN_INDEX INT32 outputs are supported. No normalization fusion. |

See the provider's [pointwise support notes](../../../dnn-providers/hip-kernel-provider/README.md#pointwise-support-by-engine)
and the [standalone contract](../../../dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/hip/standalone_pointwise/README.md)
for exact modes, dtype combinations, parameter rules and scalar operands.
Runtime pass-by-value scalar plans cannot be saved.
Standalone support does not imply support for normalization fusion.

Bundle claims record exact engine/architecture/platform combinations, not a
blanket operation guarantee. See the integration tests'
[support matrix instructions](../../../dnn-providers/integration-tests/docs/support-matrix.md)
to render current claims; the committed overview can lag merged claims.

### Reference Implementation

- **[CPU Reference Implementation](./OperationSupport-ReferenceImpl.md)** - CPU-based reference implementation for validation and testing
  - Provides ground-truth results for validating GPU implementations
  - Supports Convolution, Batchnorm, Matmul, Layernorm, RMSNorm, Reduction, Resample, SDPA, block-scale quantization, MoE grouped matmul and Pointwise
  - Not intended for performance or production use

- **[GPU Reference Implementation](../../../dnn-providers/integration-tests/docs/OperationSupport-GpuReferenceImpl.md)** - GPU-based reference implementation in the integration test project
  - Used as the oracle for graph-only integration test bundles
  - Supports a subset of the CPU operations (e.g. Convolution forward, Batchnorm forward, Layernorm, RMSNorm, Reduction, SDPA forward, Matmul, Pointwise)
  - Not intended for performance or production use

> [!NOTE]
> The CPU and GPU references accept the same pointwise modes and data types: both implement every mode and ask one
> shared rule (`PointwiseRules.hpp`) which data types a node may carry. What differs is what a node may look like:
>
> - **Datatypes.** Both take `FP64`, `FP8`, `BOOLEAN` and `INT32` tensors, mixed operand and output types (an FP32
>   operand beside a 16-bit one, FP16 with BFP16) and the node's compute type.
> - **Compute type.** By default both run a node whose compute type is narrower than FP32 (FP16, BFP16, FP8) in
>   FP32. With `--reference-compute graph` they keep the node's FP16 or BFP16 compute, except for the unary modes
>   `GELU_FWD`, `LOG`, `SQRT`, `RSQRT`, `SIN`, `TAN`, `ERF`, `CEIL` and `FLOOR`, which the rule keeps at FP32 or FP64.
> - **Parameters.** Both ignore a parameter the mode does not use. The frontend sends only the parameters of the
>   node's mode, and the backend rejects a `GEN_INDEX` node whose axis is unset or outside `0..rank-1`.
> - **Rank and scalars.** The GPU reference addresses at most 5 dimensions and declines a node with a pass-by-value
>   operand (a baked or runtime scalar). The CPU reference has no rank limit and runs such a node.
>
> The full data-type rules, parameter behavior and shape rules are in the
> [CPU](./OperationSupport-ReferenceImpl.md#pointwise-restrictions) and
> [GPU](../../../dnn-providers/integration-tests/docs/OperationSupport-GpuReferenceImpl.md#pointwise-modes)
> documents. `TestPointwiseReferenceParity` and `TestGpuPointwiseDataTypeParity` (integration test project) fail when
> the two references stop accepting the same pointwise graphs apart from these limits.

## Roadmap

For information about planned features, upcoming operations, and the development roadmap, please see:

- **[hipDNN Roadmap](./Roadmap.md)** - Comprehensive roadmap covering all hipDNN components, including planned plugin enhancements and new operation support

## Contributing

We welcome contributions to expand operation support in hipDNN!

For detailed contribution guidelines, please see:

- **[Contributing Guide](../CONTRIBUTING.md)** - Complete guide to contributing to hipDNN
- **[Plugin Development](./PluginDevelopment.md)** - Guide for creating and extending plugins

### Getting Started

1. Review the [hipDNN Design](./Design.md) to understand the architecture
2. Check the [Roadmap](./Roadmap.md) for planned features and contribution opportunities
3. Open a GitHub issue to discuss your planned contribution
4. Follow the [Contributing Guide](../CONTRIBUTING.md) for code quality and testing requirements
