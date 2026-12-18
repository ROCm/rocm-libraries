# RFC 0024 — Supporting Reference: Verified cuDNN FE v0.x and backend C API surface

This document is the long-form companion to
[RFC 0024: cuDNN v8 compatibility layer for hipDNN](./0024_CuDNN_V8_Compatibility.md). It collects the verified tables the
main RFC summarises: the cuDNN backend C API identifiers upstream's v0.x frontend uses, what hipDNN
offers for each and what the compatibility layer does with them, the C surface the compatibility layer declares, the v0.x class
inventory with the members the compatibility layer rewrites, per-operation setters, the consumer surfaces, NVIDIA's legacy
sample catalogue, and the `CUDNN_VERSION` gates.

Citations are against the local copy of
[NVIDIA/cudnn-frontend](https://github.com/NVIDIA/cudnn-frontend) at tag **v1.24.0**
(`CUDNN_FRONTEND_VERSION = 12400`) and the hipDNN tree at the time of writing. Upstream is cited as
`upstream:include/<file>:<line>` (or `upstream:samples/...`); hipDNN as a repo-relative `path:line`.
Inside a table, a bare `:N` refers to the file named in that table's caption.

No numeric value of any cuDNN enum appears here: cuDNN's C headers are proprietary, and the compatibility layer
assigns its own values (RFC §3.7). Enums are compared by name only (§1.4). Consumer sources (§4) are
pinned to a commit per repository.

## Table of Contents

1. [Identifier mapping: cuDNN backend C API to hipDNN](#1-identifier-mapping-cudnn-backend-c-api-to-hipdnn)
2. [v0.x class and builder inventory](#2-v0x-class-and-builder-inventory)
3. [Operation setters and attributes per op type](#3-operation-setters-and-attributes-per-op-type)
4. [Consumer surfaces](#4-consumer-surfaces)
5. [Legacy sample catalogue](#5-legacy-sample-catalogue)
6. [Version gates in the v0.x headers](#6-version-gates-in-the-v0x-headers)

---

## 1. Identifier mapping: cuDNN backend C API to hipDNN

Upstream's builders reach cuDNN through the backend descriptor C API. The compatibility layer declares only part of
that API (§1.5): its builders hand the same values to the core (`detail/v8`, RFC §3.3), which lowers
them to hipDNN. The tables below map upstream's identifiers to hipDNN and state what the compatibility layer does
with each value. They name `CUDNN_ATTR_*` attributes, which the compatibility layer does not declare, because those
identify the upstream code that a re-diff compares against (§2.6).

Legend for the "hipDNN" columns:

| Mark | Meaning |
|---|---|
| `=` | Same identifier modulo the `CUDNN_` / `HIPDNN_` prefix |
| `≈` | Renamed equivalent (named in the cell) |
| **MISSING** | No hipDNN identifier |
| NS | hipDNN identifier exists, but its setter or getter returns `HIPDNN_STATUS_NOT_SUPPORTED` |
| T! | hipDNN identifier exists but expects a different attribute type |

The "Compatibility layer" column states what RFC 0024 does with the row; section references are to the main RFC.

### 1.1 C entry points

hipDNN declarations are in `projects/hipdnn/backend/include/hipdnn_backend.h` (caption file for
`:N`) and implemented in `projects/hipdnn/backend/src/HipdnnBackend.cpp`. The v9 compatibility layer's existing
functions are in `projects/hipdnn/frontend/include/hipdnn_compatibility/cudnn/cudnn.h`.

| cuDNN entry point | hipDNN | Compatibility layer |
|---|---|---|
| `cudnnCreate` | `=` `hipdnnCreate` :88 | exists (v9 compatibility layer `cudnn.h:52`) |
| `cudnnDestroy` | `=` :98 | exists (`cudnn.h:60`) |
| `cudnnSetStream` | `=` :109 | exists (`cudnn.h:67`) |
| `cudnnGetStream` | `=` :126 | exists (`cudnn.h:74`) |
| `cudnnGetErrorString` | `=` :296 | exists (`cudnn.h:81`) |
| `cudnnGetVersion`, `cudnnGetCudartVersion` | **MISSING** as integers (`hipdnnVersionString_ext` :1009 returns a string) | exist; return the claimed `CUDNN_VERSION` 92200 and `CUDNN_CUDART_VERSION` (`cudnn.h:88,94`) |
| `cudnnBackendCreateDescriptor`, `cudnnBackendDestroyDescriptor`, `cudnnBackendSetAttribute`, `cudnnBackendGetAttribute`, `cudnnBackendFinalize` | `=` :141-142, :160-161, :280-285, :246-252, :209 | not provided (RFC §9 R1); builders create, set and finalize hipDNN descriptors through the core |
| `cudnnBackendExecute` | `=` :185-187 | `toCudnnStatus(hipdnnBackendExecute(...))`, no checks (`cudnn_graph.h:34`; RFC §3.6) |
| `cudnnGetLastErrorString` | `=` `hipdnnGetLastErrorString` :311 | hipDNN's: copies and clears the calling thread's last hipDNN error (`cudnn_graph.h:48`; RFC §3.6) |
| `cudnnBackendInitialize` | **MISSING** (named only in a comment, :193) | not provided: deprecated in cuDNN 9.2 and called nowhere in upstream `include/` or `legacy_samples` (RFC §3.7) |
| `cudnnBackendPopulateCudaGraph`, `cudnnBackendUpdateCudaGraph` | **MISSING** | not provided; v9-only, dropped from the `cudnn_frontend_shim.h` port (RFC §3.8) |
| `cudnnReorderFilterAndBias` (legacy v7, behind `cudnnReorderFilterAndBiasInt8x32`) | **MISSING** | not provided; the C++ helper `cudnnReorderFilterAndBiasInt8x32` runs upstream's argument checks (`BAD_PARAM`), then returns `NOT_SUPPORTED` (§1.5; RFC §3.8) |

hipDNN extensions the compatibility layer builds on: `hipdnnBackendGetSerializedExecutionPlan_ext` :446,
`hipdnnBackendCreateAndDeserializeExecutionPlan_ext` :468 and the engine attribute
`HIPDNN_ATTR_ENGINE_NAME_EXT`. All compatibility layer calls go through `hipdnn_frontend::detail::hipdnnBackend()`, so
they are mockable and work with the dynamically loaded frontend.

### 1.2 Descriptor types

hipDNN's source of truth for "implemented" is the `switch` in `DescriptorFactory::create`
(`projects/hipdnn/backend/src/descriptors/DescriptorFactory.cpp:59-165`, caption file for `:N`); enum
declarations are in `projects/hipdnn/backend/include/HipdnnBackendDescriptorType.h:27-355`. The compatibility layer
keeps `cudnnBackendDescriptorType_t` whole (RFC §9 R6); "record" in the Compatibility layer column is the
core's immutable value for the built object (RFC §3.3).

| cuDNN descriptor type | hipDNN | hipDNN status | Compatibility layer |
|---|---|---|---|
| `CUDNN_BACKEND_TENSOR_DESCRIPTOR` | `=` | implemented (:79-80) | record at `TensorBuilder::build()`; lowered at graph build, one hipDNN tensor per UID (RFC §3.4) |
| `CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR` | **MISSING** | — | record; folded onto the convolution op at graph build |
| `CUDNN_BACKEND_POINTWISE_DESCRIPTOR` | **MISSING** | — | folded onto `OPERATION_POINTWISE` |
| `CUDNN_BACKEND_MATMUL_DESCRIPTOR` | **MISSING** | — | folded onto `OPERATION_MATMUL` |
| `CUDNN_BACKEND_REDUCTION_DESCRIPTOR` | **MISSING** | — | folded onto `OPERATION_REDUCTION` |
| `CUDNN_BACKEND_RESAMPLE_DESCRIPTOR` | **MISSING** | — | folded onto the resample ops |
| `CUDNN_BACKEND_RNG_DESCRIPTOR` | **MISSING** | — | record, validated; any op using it is `NOT_SUPPORTED` |
| `CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR` | `=` | implemented (:82-83) | lowered, params folded (RFC §3.4) |
| `CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR` | `=` | implemented (:100-101) | lowered, params folded |
| `CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR` | `=` | implemented (:85-86) | lowered, params folded |
| `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` | `=` | implemented (:97-98) | lowered with slot mapping and default elision |
| `CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR` | `=` | implemented (:112-113) | lowered |
| `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR` | `=` | implemented (:145-146) | lowered |
| `CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR` | `=` | implemented (:148-149) | lowered |
| `CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR` | `=` | implemented (:151-152) | lowered |
| `CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR` | **MISSING**; `≈` per-norm `BATCHNORM_DESCRIPTOR_EXT` (:133-134), `BATCHNORM_INFERENCE_DESCRIPTOR_EXT` (:88-89), `LAYERNORM_DESCRIPTOR_EXT` (:127-128), `RMSNORM_DESCRIPTOR_EXT` (:121-122) | implemented (ext) | dispatched on `NORM_FWD_MODE` and phase |
| `CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR` | **MISSING**; `≈` `BATCHNORM_BACKWARD_DESCRIPTOR_EXT` (:103-104), `LAYERNORM_BACKWARD_DESCRIPTOR_EXT` (:130-131), `RMSNORM_BACKWARD_DESCRIPTOR_EXT` (:154-155) | implemented (ext) | dispatched on `NORM_BWD_MODE` |
| `CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR` | `=` | declared only | `NOT_SUPPORTED` at `OperationBuilder::build()`, naming the op |
| `CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR` | **MISSING** | — | `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR` | **MISSING** | — | `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR` | **MISSING** | — | `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR` | **MISSING** | — | `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR` | `=` | declared only | `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR` | `=` | implemented (:70-71) | built by `OperationGraphBuilder::build()`: handle required; canonicalize, stable topological sort, lower through `hipdnn_frontend` nodes and packers (RFC §3.4) |
| `CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR` | `=` | implemented (:76-77) | one FALLBACK run per graph at enumeration, plus at most one run per mode for A/INSTANT and B; never per `EngineHeuristicsBuilder::build()` (RFC §3.5) |
| `CUDNN_BACKEND_ENGINE_DESCRIPTOR` | `=` | implemented (:64-65) | dense per-graph index over the enumerated engines, sorted by signed engine ID; `Engine_v8`'s raw descriptor is the graph's cached `ENGINE` (RFC §3.5) |
| `CUDNN_BACKEND_ENGINECFG_DESCRIPTOR` | `=` | implemented (:61-62) | heuristic results and knob-free configs share the engine's cached default hipDNN config; a config with knob choices builds and finalizes its own at `EngineConfigBuilder::build()` (RFC §3.5) |
| `CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR` | `=` | implemented (:94-95) | read at `EngineBuilder::build()` and projected onto `cudnnBackendKnobType_t`; no compatibility layer object of this type (RFC §3.5) |
| `CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR` | `=` | implemented (:91-92) | `EngineConfig_v8` keeps `(type, value)` pairs; reverse-mapped to hipDNN string knob IDs at config build (RFC §3.5) |
| `CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR` | `=` | implemented (:67-68) | built or deserialized by `ExecutionPlanBuilder` (RFC §3.6) |
| `CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR` | `=` | implemented (:73-74) | built by `VariantPackBuilder::build()` (RFC §3.6) |
| `CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR` | `=` | declared only | `setKernelCache` with a non-null cache → `NOT_SUPPORTED` |
| `CUDNN_BACKEND_DEVICEPROP_DESCRIPTOR` | **MISSING** | — | `setDeviceProperties` with non-null properties → `NOT_SUPPORTED` |
| `CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR`, `CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR` | `=` | declared only | enumerators only; no v0.x class uses them |

hipDNN-only operation types (SDPA, block-scale (de)quantize, MoE grouped matmul, custom op, profiling
control) are unreachable from the v0.x surface; the upstream `OperationBuilder_v8` rejects those modes
itself (§3.1).

### 1.3 Identifier tables per descriptor

In the "Compatibility layer" columns, *forwarded*, *folded* and *set on the op* mean the value is placed on the
matching `hipdnn_frontend` attribute object (`TensorAttributes`, `ConvFpropAttributes`,
`PointwiseAttributes`, ...) of a standalone `hipdnn_frontend` node, whose validation, inference and
packer (`projects/hipdnn/frontend/include/hipdnn_frontend/detail/*Packer.hpp`) emit the hipDNN
attributes (RFC §3.4). The compatibility layer issues no hand-written `hipdnnBackendSetAttribute` sequences for
operations or tensors.

**Tensor.** Caption: `upstream:include/cudnn_frontend_Tensor.h`.

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_ATTR_TENSOR_DATA_TYPE` :372 | `=` | translated by name; unmappable types (`INT8x4`, `UINT8x4`, `INT8x32`, `FAST_FLOAT_FOR_FP8`, `COMPLEX_*`) fail closed |
| `CUDNN_ATTR_TENSOR_DIMENSIONS` :382, `STRIDES` :392, `UNIQUE_ID` :402, `IS_VIRTUAL` :422 | `=` | forwarded; one hipDNN tensor per UID, conflicting definitions → `BAD_PARAM`; a virtual tensor that is by-value or holds a constant builds, and graph build rejects it with `BAD_PARAM` (hipDNN's tensor rule; `NOT_SUPPORTED` first for a constant of a type hipDNN cannot carry) |
| `CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT` :409 | `=` | ≥ 16 not set; < 16 forwarded (the graph then needs plugin API ≥ 1.3.0, which the MIOpen and hipBLASLt providers do not report; hip-kernel-provider reports it, but its engines decline tensors aligned below 16 bytes, `dnn-providers/hip-kernel-provider/src/core/Utils.cpp:175` — divergence); never forwards > 16 |
| `CUDNN_ATTR_TENSOR_IS_BY_VALUE` :436 (set) | NS on set (read-only) | `≈` `HIPDNN_ATTR_TENSOR_IS_RUNTIME_PASS_BY_VALUE_EXT`; variant-pack entries are host pointers |
| `CUDNN_ATTR_TENSOR_CONSTANT_VALUE` :527-557 | `≈` `HIPDNN_ATTR_TENSOR_VALUE_EXT` | forwarded; bytes copied at `TensorBuilder::build()` (upstream passes a pointer into builder-owned storage); takes precedence over `IS_BY_VALUE`. A constant whose size differs from the data type's element size → `BAD_PARAM`, except a wider integer whose value fits an `INT8`, `UINT8`, `INT32` or `BOOLEAN` (0 or 1) tensor, which is stored as one element (the value cuDNN reads); a constant on a type other than FLOAT, DOUBLE, HALF, BFLOAT16, UINT8, INT32, INT64 or BOOLEAN → `NOT_SUPPORTED` at graph build |
| `CUDNN_ATTR_TENSOR_VECTOR_COUNT` :451, `VECTORIZED_DIMENSION` :465 | **MISSING** | `VECTOR_COUNT` above 1 → `NOT_SUPPORTED`; a count of 1 or less is not sent, as upstream |
| `CUDNN_ATTR_TENSOR_REORDERING_MODE` :514 | **MISSING** (the attribute type exists) | ≠ NONE → `NOT_SUPPORTED` |
| `CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC` :488 | `=` | forwarded; the graph then needs plugin API ≥ 1.3.0 (`K_RAGGED_TENSOR_MIN_API_VERSION`, `projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/PluginVersionConstants.hpp:32`), which the MIOpen and hipBLASLt providers do not report; hip-kernel-provider reports it, but accepts ragged tensors only in SDPA forward, which the layer does not lower — divergence |

Evidence: hipDNN's tensor setter switch has no `IS_BY_VALUE` case
(`projects/hipdnn/backend/src/descriptors/TensorDescriptor.cpp:168-250`); the attribute is documented
read-only (`projects/hipdnn/backend/include/HipdnnBackendAttributeName.h:548-549`). The graph's minimum
plugin API version is computed from ragged tensors and non-default alignment
(`projects/hipdnn/backend/src/descriptors/GraphDescriptor.cpp:161-169`; detection `:654-703`, which also
covers the ragged offset multiplier the layer never sets); both
floors are 1.3.0 (`projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/PluginVersionConstants.hpp:32-39`).

**Convolution.** Caption: `upstream:include/cudnn_frontend_Operation.h` unless prefixed `ConvDesc.h`
(= `upstream:include/cudnn_frontend_ConvDesc.h`).

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR` | **MISSING** | parameter record held by the builder object |
| `CUDNN_ATTR_CONVOLUTION_COMP_TYPE` / `CONV_MODE` / `DILATIONS` / `FILTER_STRIDES` / `PRE_PADDINGS` / `POST_PADDINGS` (ConvDesc.h:307-390) | `=`, but set on the **operation** descriptor | folded onto the hipDNN conv op at graph build |
| `CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS` (ConvDesc.h:335) | **MISSING** (implied by array lengths) | checked against the array lengths |
| `CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X` / `W` / `Y` (:1970-1997) | `=` | forwarded |
| `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX` / `W` / `DY` (:596-626) | `=` | forwarded |
| `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X` / `DW` / `DY` (:976-1007) | `=` | forwarded |
| `CUDNN_ATTR_OPERATION_CONVOLUTION_{FORWARD,BWD_DATA,BWD_FILTER}_CONV_DESC` (:2006, :636, :1017) | **MISSING** | consumed by the compatibility layer; parameters folded |
| `CUDNN_ATTR_OPERATION_CONVOLUTION_{FORWARD,BWD_DATA,BWD_FILTER}_ALPHA` / `BETA` (:2022-2037, :653-668, :1033-1048) | **MISSING** | alpha ≠ 1 or beta ≠ 0 → `NOT_SUPPORTED` at `OperationBuilder::build()`, naming the scale |

Evidence: conv ops route the parameter attributes to `setConvolutionAttribute`
(`projects/hipdnn/backend/src/descriptors/DescriptorAttributeUtils.hpp:519-575`).

**Pointwise.** Caption: `upstream:include/cudnn_frontend_Operation.h` unless prefixed `PW.h`
(= `upstream:include/cudnn_frontend_PointWiseDesc.h`).

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_BACKEND_POINTWISE_DESCRIPTOR` | **MISSING** | parameter record held by the builder object |
| `CUDNN_ATTR_POINTWISE_MODE` (PW.h:231) | `=`, on the op | translated by name; `COS`, `MOD`, `POW` have no hipDNN mode and fail closed |
| `CUDNN_ATTR_POINTWISE_MATH_PREC` (PW.h:253) | `=`, on the op | forwarded |
| `CUDNN_ATTR_POINTWISE_NAN_PROPAGATION` (PW.h:267) | **MISSING** | stored and ignored (divergence) |
| `CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP` / `RELU_UPPER_CLIP` / `RELU_LOWER_CLIP_SLOPE` / `ELU_ALPHA` / `SOFTPLUS_BETA` / `SWISH_BETA` (PW.h:280-362, double) | `=`, T! (hipDNN requires float) | sent only for the modes that use them (ReLU, ELU, softplus, Swish), as cudnn-frontend's mode-gated chain does; a value equal to cuDNN's default for the mode → not set, except `SWISH_BETA`, which is always set on the Swish modes (hipBLASLt's Swish epilogue requires it); otherwise narrowed to float; clips saturate at ±`FLT_MAX` (an infinite clip included), except an upper clip at or above `FLT_MAX`, which is not set (it clips no float); a NaN clip or a non-finite slope, alpha or beta → `BAD_PARAM` |
| `CUDNN_ATTR_POINTWISE_AXIS` (PW.h:372) | `=` | sent on `GEN_INDEX` only, as cudnn-frontend v1.24.0 does: the axis, or −1 (the default) when none was set. The hipDNN backend rejects −1 and any axis outside `[0, out0_rank - 1]` when `PointwiseOperationDescriptor` is finalized (`HIPDNN_STATUS_BAD_PARAM`); cuDNN's `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` documents `[0, input_dim_size - 1]` (`CUDNN_STATUS_BAD_PARAM`) |

| `CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR` (:455) | **MISSING** | consumed by the compatibility layer |
| `CUDNN_ATTR_OPERATION_POINTWISE_XDESC` / `BDESC` / `TDESC` / `YDESC` (:468, :552, :567, :482) | `≈` `HIPDNN_ATTR_OPERATION_POINTWISE_IN_0_EXT` / `IN_1_EXT` / `IN_2_EXT` / `OUT_0_EXT` | X→IN_0, B→IN_1, T→IN_2, Y→OUT_0 |
| `CUDNN_ATTR_OPERATION_POINTWISE_DXDESC` / `DYDESC` (:508, :495) | **MISSING** | backward activations: DY→IN_0, X→IN_1, DX→OUT_0 |
| `CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1` / `ALPHA2` (:526, :538) | **MISSING** | `ALPHA1` ≠ 1 → `NOT_SUPPORTED` at `OperationBuilder::build()`; `ALPHA2` ≠ 1 → `NOT_SUPPORTED` on modes with a B input and on backward activations, ignored on one-input forward modes (as cuDNN) |

Evidence: float-typed parameter setters at
`projects/hipdnn/backend/src/descriptors/PointwiseOperationDescriptor.cpp:109-156`; the `GEN_INDEX` axis check
at `:32-43`; the frontend's mode-gated parameters and −1 axis in
`projects/hipdnn/frontend/include/hipdnn_frontend/detail/PointwisePacker.hpp`; the cuDNN side in
cudnn-frontend v1.24.0 `include/cudnn_frontend/node/pointwise.h:108-171` (`create_cudnn_operations`, the
`GEN_INDEX` branch sending `get_axis().value_or(-1)` at :166-170).

**Matmul.** Caption: `upstream:include/cudnn_frontend_Operation.h` unless prefixed `MM.h`
(= `upstream:include/cudnn_frontend_MatMulDesc.h`).

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_BACKEND_MATMUL_DESCRIPTOR` | **MISSING** | parameter record held by the builder object |
| `CUDNN_ATTR_MATMUL_COMP_TYPE` (MM.h:140) | `=`, on the op | folded onto the op |
| `CUDNN_ATTR_MATMUL_PADDING_VALUE` (MM.h:160) | **MISSING** | `NOT_SUPPORTED` when set |
| `CUDNN_ATTR_OPERATION_MATMUL_ADESC` / `BDESC` / `CDESC` (:350-373) | `=` | forwarded |
| `CUDNN_ATTR_OPERATION_MATMUL_DESC` (:426) | **MISSING** | consumed by the compatibility layer |
| `CUDNN_ATTR_OPERATION_MATMUL_GEMM_{M,N,K}_OVERRIDE_DESC` (:384-415) | **MISSING** | `NOT_SUPPORTED` when set |

**Reduction.** Caption: `upstream:include/cudnn_frontend_Operation.h` unless prefixed `RD.h`
(= `upstream:include/cudnn_frontend_ReductionDesc.h`).

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_BACKEND_REDUCTION_DESCRIPTOR` | **MISSING** | parameter record held by the builder object |
| `CUDNN_ATTR_REDUCTION_OPERATOR` / `COMP_TYPE` / `IS_DETERMINISTIC` (RD.h:177, :155, :205) | `=`, on the op | folded; operator translated by name |
| `CUDNN_ATTR_OPERATION_REDUCTION_XDESC` / `YDESC` (:314, :326) | `=` | forwarded |
| `CUDNN_ATTR_OPERATION_REDUCTION_DESC` (:301) | **MISSING** | consumed by the compatibility layer |

**Resample.** Caption: `upstream:include/cudnn_frontend_Operation.h` unless prefixed `RS.h`
(= `upstream:include/cudnn_frontend_Resample.h`).

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_BACKEND_RESAMPLE_DESCRIPTOR` | **MISSING** | parameter record held by the builder object |
| `CUDNN_ATTR_RESAMPLE_MODE` / `COMP_TYPE` / `PADDING_MODE` (RS.h:339, :361, :396) | `=`, on the op | folded; NEAREST and BILINEAR → `NOT_SUPPORTED`; `EDGE_VAL_PAD` has no hipDNN mode and fails closed |
| `CUDNN_ATTR_RESAMPLE_WINDOW_DIMS` / `PRE_PADDINGS` / `POST_PADDINGS` / `STRIDES` (RS.h:422-464, `cudnnFraction_t`) | `=`, T! (hipDNN stores `int64` vectors) | integer fractions converted; non-integer → `NOT_SUPPORTED` |
| `CUDNN_ATTR_RESAMPLE_NAN_PROPAGATION` (RS.h:374) | **MISSING** | stored and ignored (divergence) |
| `CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS` (RS.h:409) | **MISSING** | checked against the array lengths |
| `CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC` / `YDESC` / `IDXDESC` (:1385-1451) | `=` | forwarded; `IDXDESC` in a mode other than `MAXPOOL` → `NOT_SUPPORTED` (only max pooling produces indices) |
| `CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC` / `DYDESC` / `IDXDESC` (:1477, :1527, :1578) | `=` | forwarded; `IDXDESC` in a mode other than `MAXPOOL` → `NOT_SUPPORTED`, as forward; `MAXPOOL` without `IDXDESC` → `BAD_PARAM` |
| `CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC` / `YDESC` (:1495, :1513) | **MISSING** | `NOT_SUPPORTED` when set (hipDNN's backward resample has no such inputs) |
| `CUDNN_ATTR_OPERATION_RESAMPLE_{FWD,BWD}_ALPHA` / `BETA` (:1409-1436, :1539-1566) | **MISSING** | alpha ≠ 1 or beta ≠ 0 → `NOT_SUPPORTED` |
| `CUDNN_ATTR_OPERATION_RESAMPLE_{FWD,BWD}_DESC` | **MISSING** | consumed by the compatibility layer |

**Norm, BN, GenStats, RNG, Reshape, paged cache.** Caption: `upstream:include/cudnn_frontend_Operation.h`
unless prefixed `Rng.h` (= `upstream:include/cudnn_frontend_Rng.h`).

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_ATTR_OPERATION_NORM_FWD_*` (`MODE`, `PHASE`, `XDESC`, `MEAN_DESC`, `INV_VARIANCE_DESC`, `SCALE_DESC`, `BIAS_DESC`, `EPSILON_DESC`, `EXP_AVG_FACTOR_DESC`, `INPUT/OUTPUT_RUNNING_MEAN/VAR_DESC`, `YDESC`, `PEER_STAT_DESCS`; :1094-1238) | **MISSING** as one op; `≈` split per norm (`BATCHNORM*_EXT`, `LAYERNORM_EXT`, `RMSNORM_EXT`); no `NORM_MODE` type | BATCH → `BatchnormAttributes` (training) or `BatchnormInferenceAttributes` (mean + inverse variance); LAYER → `LayernormAttributes` with the normalized-dimension count set by the compatibility layer (`layernormNormalizedDimCount`, `detail/v8/validate.h`): a scale of X's rank gives that rank minus the index of the scale's first non-1 dimension, at least 1, so cuDNN's canonical layout (X `[B·S, H, 1, 1]`, scale `[1, H, 1, 1]`) normalizes over the last three dimensions; a lower-rank scale gives its own rank. hipDNN's `LayerNormNode` inference, which the explicit count bypasses, counts only a full-rank scale's trailing non-1 dimensions (1 for `[1, H, 1, 1]`). RMS → `RMSNormAttributes` (inverse variance → inverse RMS); `EXP_AVG_FACTOR_DESC` → hipDNN `MOMENTUM`; epsilon / momentum become runtime pass-by-value scalars when the caller marks them by-value; compute type synthesized as FLOAT (cuDNN norm ops carry none, hipDNN requires one — divergence); INSTANCE, GROUP, ADA_LAYER, `PEER_STAT_DESCS` → `NOT_SUPPORTED` |
| `CUDNN_ATTR_OPERATION_NORM_BWD_*` (:1273-1365) | **MISSING**; `≈` `BATCHNORM_BACKWARD_DESCRIPTOR_EXT`, `LAYERNORM_BACKWARD_DESCRIPTOR_EXT`, `RMSNORM_BACKWARD_DESCRIPTOR_EXT` | BATCH / LAYER / RMS → `BatchnormBackwardAttributes` / `LayernormBackwardAttributes` / `RMSNormBackwardAttributes`; LAYER's normalized-dimension count as forward; compute type FLOAT as forward; peer stats and other modes → `NOT_SUPPORTED` |
| `CUDNN_ATTR_OPERATION_BN_FINALIZE_*` (:705-876) | **MISSING** | upstream's slot checks, then `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_ATTR_OPERATION_BN_BWD_WEIGHTS_*` (:1836-1951) | **MISSING** | upstream's slot checks, then `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_ATTR_OPERATION_GENSTATS_*` (:896-951) | descriptor type declared, no class or attributes | upstream's slot checks, then `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_ATTR_RNG_*` (Rng.h:236-302) | **MISSING** | validated at `RngDescBuilder::build()`; never lowered |
| `CUDNN_ATTR_OPERATION_RNG_YDESC` / `SEED` / `DESC` / `OFFSET_DESC` (:1612-1675) | **MISSING** | upstream's slot checks, then `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_ATTR_OPERATION_RESHAPE_XDESC` / `YDESC` / `MODE` (:1771-1805) | **MISSING** | upstream's slot checks, then `NOT_SUPPORTED` at `OperationBuilder::build()` |
| `CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_*` (:1731-1752) | descriptor type declared only | upstream's slot checks, then `NOT_SUPPORTED` at `OperationBuilder::build()` |

**Operation graph.** Caption: `upstream:include/cudnn_frontend_OperationGraph.h`.

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_ATTR_OPERATIONGRAPH_OPS` :265 | `=`; hipDNN **appends** on repeated sets and requires finalized ops | the core sets hipDNN `OPS` once, after a stable topological sort |
| `CUDNN_ATTR_OPERATIONGRAPH_HANDLE` :279 | `=`, set-only; hipDNN graph finalize rejects a null handle (`projects/hipdnn/backend/src/descriptors/GraphDescriptor.cpp:34`) | **required**: missing → `BAD_PARAM` at `OperationGraphBuilder::build()`, as the v9 compatibility layer's handle-less build; cuDNN ≥ 9.8 accepts a handle-less graph (divergence, §6) |
| `CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT` :77 (get) | NS | `getEngineCount()`: number of enumerated engines; the first engine query runs the enumeration and needs a HIP device (RFC §3.5) |
| `CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED` :299 | NS | `true` → `NOT_SUPPORTED` |
| `CUDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED` :320 | `≈` `HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT` | `true` → `NOT_SUPPORTED` (the v8 variant pack has no override attributes) |

Evidence: `setOperations` requires finalized ops and appends
(`projects/hipdnn/backend/src/descriptors/GraphDescriptor.cpp:348-388`); setter switch `:401-435`;
getter switch `:246-300` has no `HANDLE` or `ENGINE_GLOBAL_COUNT` case.

**Engine heuristics.** Caption: `upstream:include/cudnn_frontend_Heuristics.h`.

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH` :210 | `=` | forwarded |
| `CUDNN_ATTR_ENGINEHEUR_MODE` :223; `CUDNN_HEUR_MODE_INSTANT` / `A` / `B` / `FALLBACK` | `=`; the backend accepts `HIPDNN_HEUR_MODE_FALLBACK`, `HIPDNN_HEUR_MODE_A` (alias `HIPDNN_HEUR_MODE_INSTANT`) and `HIPDNN_HEUR_MODE_B` | forwarded as `HIPDNN_HEUR_MODE_A` for `A` and `INSTANT`, `HIPDNN_HEUR_MODE_B` for `B`, `HIPDNN_HEUR_MODE_FALLBACK` for `FALLBACK`. The mode selects the backend policy list: `[Config, ModeA, StaticOrdering]` for `A` and `INSTANT`, `[Config, ModeB, StaticOrdering]` for `B`, `[Config, StaticOrdering]` for `FALLBACK`; at most one heuristic per graph and mode; a value outside the enum → `BAD_PARAM` |
| `CUDNN_ATTR_ENGINEHEUR_RESULTS` :92, :112 (get) | `=`; fills caller ENGINECFGs in place but leaves them **unfinalized** | not read per build: results are the graph's FALLBACK engines in the mode's cached rank order, each viewing the engine's cached, finalized default hipDNN config; a mode query's configs are read only for their engine IDs; `getEngineConfig(n)` returns the first `n` |
| `CUDNN_ATTR_ENGINEHEUR_DEVICEPROP` :238, `SM_COUNT_TARGET` :260 | NS | non-null device properties or a positive SM count → `NOT_SUPPORTED`; an SM count of 0 or less is the default and accepted |

Evidence: mode acceptance and the mode-to-policy-list selection in
`projects/hipdnn/backend/src/descriptors/EngineHeuristicDescriptor.cpp`.

**Engine and knobs.** Caption: `upstream:include/cudnn_frontend_Engine.h` unless prefixed
`EC.h` (= `cudnn_frontend_EngineConfig.h`), `EP.h` (= `cudnn_frontend_ExecutionPlan.h`) or `F.h`
(= `cudnn_frontend_Filters.h`), all under `upstream:include/`.

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_ATTR_ENGINE_OPERATION_GRAPH` :266 | `=` | forwarded |
| `CUDNN_ATTR_ENGINE_GLOBAL_INDEX` :279 | `=`, but the value is a 64-bit hash of the engine name | dense `0..N-1` index ↔ hipDNN ID. The engines are those returned by hipDNN's FALLBACK heuristic whose default config finalizes, sorted by **signed** engine ID; enumerated lazily on the first engine query of a graph (needs a HIP device) and cached per graph (RFC §3.5). At `EngineBuilder::build()`, a negative index → `BAD_PARAM`, an index past the count → `NOT_SUPPORTED` |
| `CUDNN_ATTR_ENGINE_KNOB_INFO` :315 (get) | `=`; get allocates new descriptors | read at `EngineBuilder::build()`; `getSupportedKnobs()` lists the projected knobs |
| `CUDNN_ATTR_ENGINE_NUMERICAL_NOTE` (EP.h:167, F.h:56) | `=`; get-only | read from hipDNN; an engine that declares none is reported `NONDETERMINISTIC` (RFC §3.5, [RFC 0025](./0025_NumericalNotes.md)); mapped to hipDNN's by name |
| `CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE` (EP.h:193, F.h:84) | `=`; enumerators differ | read from hipDNN, mapped by name; only `RUNTIME_COMPILATION` exists on both sides |
| `CUDNN_ATTR_ENGINE_LAYOUT_INFO`, `SM_COUNT_TARGET`, `DEVICEPROP` | NS (`SM_COUNT_TARGET` `≈` `CU_COUNT_TARGET_EXT`) | not read by the builders |
| `CUDNN_ATTR_KNOB_INFO_TYPE` / `MAXIMUM_VALUE` / `MINIMUM_VALUE` / `STRIDE` :126-150 | `=`; `TYPE` is a string, T! | projected through the v9 compatibility layer's `detail/knob_wrapper.h`; a knob with no cuDNN type, or whose valid values cannot be expressed as min / max / stride, is hidden; when two projectable knobs of one engine map to the same cuDNN type, both are hidden |
| `CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE` / `KNOB_VALUE` (EC.h:122, :134) | `=`; `KNOB_TYPE` is a string, T! | reverse-mapped; a hidden type → `NOT_SUPPORTED`; a duplicate type → `BAD_PARAM`; values checked with hipDNN's knob validation, all at `EngineConfigBuilder::build()`. A value of `-1` (upstream's "unset", sent for every knob not chosen once one is) is ignored unless the knob is visible and accepts `-1`; the plan tag keeps it |
| `cudnnBackendKnobType_t`, `CUDNN_KNOB_TYPE_*`, `CUDNN_KNOB_TYPE_COUNTS` | **MISSING** (knobs are plugin-defined string IDs) | compatibility-layer-defined enum, values compatibility-layer-assigned |
| `CUDNN_ATTR_ENGINECFG_ENGINE` (EC.h:184; get EP.h:447, F.h:50) | `=`; get allocates | `hasNumericalNote` / `hasBehaviorNote` get it from the hipDNN config and destroy it after use |
| `CUDNN_ATTR_ENGINECFG_KNOB_CHOICES` (EC.h:202 set; EP.h:253 get) | `=`; set supported, get NS | kept in the config record; set on the config's own hipDNN `ENGINECFG` |
| `CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE` | `=`, get-only | not read by the builders (the plan's workspace size is) |
| `CUDNN_ATTR_ENGINECFG_INTERMEDIATE_INFO` | NS | not read by the builders |

Evidence: `projects/hipdnn/backend/src/descriptors/EngineDescriptor.cpp:201-206` (numerical note served;
layout info, CU count, device properties → `NOT_SUPPORTED`);
`projects/hipdnn/backend/src/descriptors/EngineConfigDescriptor.cpp:103-108` (`KNOB_CHOICES` get →
`NOT_SUPPORTED`).

**Execution plan.** Caption: `upstream:include/cudnn_frontend_ExecutionPlan.h`.

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_ATTR_EXECUTION_PLAN_HANDLE` :505 | `=`; accepted and ignored | `build()`: not sent, as upstream; the plan is created on the graph's handle. `loadFromJson`: required (`BAD_PARAM` otherwise), as upstream; the plan is deserialized on it. `cudnnBackendExecute` adds no check; hipDNN rejects a handle on another device than the plan's with `BAD_PARAM` |
| `CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG` :399 (get :537) | `=`; set requires a finalized config; get allocates | must be a built `EngineConfig` (a config record); its hipDNN `ENGINECFG` is set on the plan |
| `CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE` :298 | `=` | forwarded |
| `CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION` :128, :492 | NS both ways | get: compatibility-layer-generated JSON object; `"engine"` is always an object with `globalIndex`, `id` (a decimal string, since hashed IDs exceed JSON's exact integer range), optional `name` and `behaviorNotes`; `knobs` holds the validated choices, and `requestedKnobs` the requested ones when they differ (an ignored unset `-1`, for example), so a reloaded plan's tag keeps every requested choice; `payload` (base64) only when `hipdnnBackendGetSerializedExecutionPlan_ext` succeeds (RFC §3.6). `loadFromJson`: parsed by a fixed-format reader; any other format → `BAD_PARAM`; no `payload` → `NOT_SUPPORTED`; otherwise deserialized via `hipdnnBackendCreateAndDeserializeExecutionPlan_ext` |
| `CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE` :414 | NS | `setKernelCache` with a non-null cache → `NOT_SUPPORTED` |
| `CUDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS` / `RUN_ONLY_INTERMEDIATE_UIDS` / `DEVICEPROP` | NS | not set by the builders |

Evidence: `projects/hipdnn/backend/src/descriptors/ExecutionPlanDescriptor.cpp:159-170` (get NS),
`:217-230` (set NS), `:255` (handle ignored), `:277-280` (unfinalized config rejected).

**Variant pack.** Caption: `upstream:include/cudnn_frontend_VariantPack.h`.

| cuDNN identifier | hipDNN | Compatibility layer |
|---|---|---|
| `CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS` :139, `UNIQUE_IDS` :152, `WORKSPACE` :165 | `=` | forwarded; the hipDNN variant pack is built at `VariantPackBuilder::build()` |
| `CUDNN_ATTR_VARIANT_PACK_INTERMEDIATES` | NS | not set by the builders |

**Attribute types.** Every `CUDNN_TYPE_*` upstream's v0.x headers use exists by name in hipDNN except
`CUDNN_TYPE_NORM_MODE` and `CUDNN_TYPE_RESHAPE_MODE` (**MISSING**). The compatibility layer declares no attribute
types: the core passes typed values, and sets hipDNN attributes through `hipdnn_frontend`'s packers.

### 1.4 Enum name comparison

Only names are compared. The design never relies on NVIDIA's numeric values: the compatibility layer assigns its own
(RFC §3.7), every translation between cuDNN and hipDNN enums is a name-to-name table
(`detail/type_mapping.h`), never a cast, and unknown values fail closed. Status codes are translated
by the v9 compatibility layer's existing switch
(`projects/hipdnn/frontend/include/hipdnn_compatibility/cudnn/detail/status_translation.h`).

| Enum family | Name differences (cuDNN v0.x usage vs hipDNN) |
|---|---|
| Attribute names | prefix rename for the shared core; many hipDNN `_EXT` additions; see §1.3 for missing names. Not declared by the compatibility layer (§1.5) |
| Descriptor types | prefix rename; see §1.2 for missing types |
| Attribute types | all v0.x types exist except `NORM_MODE`, `RESHAPE_MODE`. Not declared by the compatibility layer (§1.5) |
| Data types | hipDNN lacks `INT8x4`, `UINT8x4`, `INT8x32`, `FAST_FLOAT_FOR_FP8`, `COMPLEX_FP32`, `COMPLEX_FP64`; hipDNN adds `FP6_*_EXT`, `FP8_*_FNUZ` |
| Pointwise modes | hipDNN lacks `COS`, `MOD`, `POW` |
| Convolution mode | same names |
| Heuristic modes | hipDNN's backend has `FALLBACK`, `A` (alias `INSTANT`) and `B`. The compatibility layer has no converter between `cudnnBackendHeurMode_t` and `HeurMode_t`; the v8 heuristics accept every `cudnnBackendHeurMode_t` mode and set the matching hipDNN backend mode (A and INSTANT as `HIPDNN_HEUR_MODE_A`, B as `HIPDNN_HEUR_MODE_B`, FALLBACK as `HIPDNN_HEUR_MODE_FALLBACK`), so the mode selects the policy list rather than a policy order being sent (§1.3) |
| Behavior notes | shared: `RUNTIME_COMPILATION`. cuDNN-only: `REQUIRES_FILTER_INT8x32_REORDER`, `REQUIRES_BIAS_INT8x32_REORDER`, `SUPPORTS_CUDA_GRAPH_NATIVE_API`, `CUBLASLT_DEPENDENCY`. hipDNN-only: `REQUIRES_LAYOUT_TRANSFORM`, `SUPPORTS_GRAPH_CAPTURE`, `EXTERNAL_LIBRARY_DEPENDENCY`, `SUPPORTS_EXECUTION_PLAN_SERIALIZATION` |
| Numerical notes | same names; in-tree engines report only `NONDETERMINISTIC` ([RFC 0025](./0025_NumericalNotes.md)) |
| Reduce-tensor ops | same names |
| Resample modes | hipDNN lacks `NEAREST`, `BILINEAR`. cuDNN's `AVGPOOL`, an alias of `AVGPOOL_INCLUDE_PADDING`, has no hipDNN name; the compatibility layer declares it as the same alias |
| Padding modes | hipDNN lacks `EDGE_VAL_PAD`; adds `NOT_SET` |
| Norm forward phase | same names |
| Status codes | the compatibility layer keeps the v9 compatibility layer's single `cudnnStatus_t` (`cudnn_status.h`) |

### 1.5 Declared C surface

The compatibility layer declares the C identifiers that upstream's v0.x headers, NVIDIA's legacy samples and the
PyTorch consumers name (RFC §3.7). Types and enums are in
`detail/c_types.h`, which ends with a `detail::LAST_ENUMERATOR<E>` range bound per enum;
functions in `cudnn.h` and `cudnn_graph.h`.

| Kind | Declared | Not declared (RFC §9 R4) |
|---|---|---|
| Functions | `cudnnCreate`, `cudnnDestroy`, `cudnnSetStream`, `cudnnGetStream`, `cudnnGetErrorString`, `cudnnGetVersion`, `cudnnGetCudartVersion`, `cudnnBackendExecute`, `cudnnGetLastErrorString` | `cudnnBackendCreateDescriptor`, `cudnnBackendDestroyDescriptor`, `cudnnBackendSetAttribute`, `cudnnBackendGetAttribute`, `cudnnBackendFinalize`; also not declared: the v7 filter and reorder API, the CUDA-graph and causal-conv1d functions and `cudnnGetExecutionPlanWorkspaceSize` |
| C++ helper (namespace `cudnn_frontend`, not C) | `cudnnReorderFilterAndBiasInt8x32` (`cudnn_frontend_Reorder_Tensor.h`): upstream's argument checks (`BAD_PARAM`), then `NOT_SUPPORTED` | — |
| Handle and descriptor types | `cudnnHandle_t` = `hipdnnHandle_t`, `cudnnBackendDescriptor_t` = `hipdnnBackendDescriptor_t`, `cudnnFraction_t` | — |
| Enums | `cudnnBackendBehaviorNote_t`, `cudnnBackendDescriptorType_t`, `cudnnBackendHeurMode_t`, `cudnnBackendKnobType_t`, `cudnnBackendNormFwdPhase_t`, `cudnnBackendNormMode_t`, `cudnnBackendNumericalNote_t`, `cudnnBackendReshapeMode_t`, `cudnnBackendTensorReordering_t`, `cudnnBnFinalizeStatsMode_t`, `cudnnConvolutionMode_t`, `cudnnDataType_t`, `cudnnGenStatsMode_t`, `cudnnNanPropagation_t`, `cudnnPaddingMode_t`, `cudnnPointwiseMode_t`, `cudnnReduceTensorOp_t`, `cudnnResampleMode_t`, `cudnnRngDistribution_t`, `cudnnTensorFormat_t`; `cudnnStatus_t` from the v9 compatibility layer | `cudnnBackendAttributeName_t` (`CUDNN_ATTR_*`), `cudnnBackendAttributeType_t` (`CUDNN_TYPE_*`), `cudnnMoeGroupedMatmulMode_t` (named only by enum converters, removed with it) |

The legacy-corpus harness declares the five `CUDNN_ATTR_TENSOR_*` names, `CUDNN_TYPE_DATA_TYPE`,
`CUDNN_TYPE_INT64` and `NOT_SUPPORTED` stubs of the four functions "Tensor creation comparison" calls
in its own `tests/cudnn_samples/legacy/overlay/cudnn.h`, which is never installed under `include/`
(RFC §9 R3; §5.2).

---

## 2. v0.x class and builder inventory

### 2.1 Header inventory

Line counts are `wc -l`. Caption directory: `upstream:include/`. "Compatibility layer" is the RFC 0024 disposition
(RFC §3.1).

| Header | Lines | Main public contents | Compatibility layer |
|---|---:|---|---|
| `cudnn_frontend.h` (umbrella) | 152 | includes every v0.x header and the v1 graph API; `_v8` alias block :137-152 | extend (existing v9 umbrella) |
| `cudnn_backend_base.h` | 165 | `OpaqueBackendPointer`, `ManagedOpaqueDescriptor`, `make_shared_backend_pointer`, `BackendDescriptor` | port |
| `cudnn_frontend_utils.h` (shared with v1) | 2616 | JSON glue, `cudnnException`, `set_error_and_throw_exception`, `AllowAll`, `to_string`, FE enums, `detail::convert_*` | extend (existing) |
| `cudnn_frontend_shim.h` (shared with v1) | 722 | `detail::create_descriptor` / `set_attribute` / `get_attribute` / `finalize` / `execute`, CUDA wrappers, dynamic loading | port subset |
| `cudnn_frontend_Logging.h` | 174 | env-driven logging, `CUDNN_FE_LOG*` | port subset |
| `cudnn_frontend_Tensor.h` | 583 | `Tensor_v8`, `TensorBuilder_v8` | port |
| `cudnn_frontend_ConvDesc.h` | 425 | `ConvDesc_v8`, `ConvDescBuilder_v8` | port |
| `cudnn_frontend_PointWiseDesc.h` | 411 | `PointWiseDesc_v8`, `PointWiseDescBuilder_v8` | port |
| `cudnn_frontend_MatMulDesc.h` | 198 | `MatMulDesc_v8`, `MatMulDescBuilder_v8` | port |
| `cudnn_frontend_ReductionDesc.h` | 245 | `ReductionDesc_v8`, `ReductionDescBuilder_v8` | port |
| `cudnn_frontend_Resample.h` | 494 | `ResampleDesc_v8`, `ResampleDescBuilder_v8` | port |
| `cudnn_frontend_Rng.h` | 339 | `RngDesc_v8`, `RngDescBuilder_v8` | port |
| `cudnn_frontend_Operation.h` | 3115 | `Operation_v8`, `OperationBuilder_v8` | port |
| `cudnn_frontend_OperationGraph.h` | 360 | `OperationGraph_v8`, `OperationGraphBuilder_v8`, `MAX_OPGRAPH_OPS = 250` (:36) | port |
| `cudnn_frontend_Heuristics.h` | 491 | `EngineHeuristics_v8`, `EngineHeuristicsBuilder_v8`, `get_heuristics_list` | port |
| `cudnn_frontend_Engine.h` | 341 | `Engine_v8` (nested `Knob`), `EngineBuilder_v8` | port |
| `cudnn_frontend_EngineConfig.h` | 246 | `EngineConfig_v8`, `EngineConfigBuilder_v8`, `EngineConfigList` | port |
| `cudnn_frontend_EngineFallbackList.h` | 180 | `get_fallback_engine_list`, `EngineFallbackList_v8`, `EngineFallbackListBuilder_v8` | port |
| `cudnn_frontend_Filters.h` | 96 | `filter`, `hasNumericalNote<>`, `hasBehaviorNote<>` | port |
| `cudnn_frontend_ExecutionPlan.h` | 599 | `ExecutionPlan_v8`, `ExecutionPlanBuilder_v8` | port |
| `cudnn_frontend_VariantPack.h` | 202 | `VariantPack_v8`, `VariantPackBuilder_v8` | port |
| `cudnn_frontend_Errata.h` | 293 | `load_from_config`, `check_shape`, `check_rule`, `check_errata` | port |
| `cudnn_frontend_ExecutionPlanCache.h` | 183 | `ExecutionPlanCache_v1`, `ExecutionPlanCache_v2`, `ExecutionPlanCache` | port |
| `cudnn_frontend_Reorder_Tensor.h` | 105 | `cudnnReorderFilterAndBiasInt8x32` | port (`NOT_SUPPORTED`) |
| `cudnn_frontend_EngineConfigGenerator.h` | 123 | `executionPlans_t`, `Predicate`, `GeneratorSource`, `CudnnFindSamplingTechnique`, `EngineConfigGenerator`, `filter(Predicate, plans)` | port |
| `cudnn_frontend_get_plan.h` | 62 | `EngineConfigGenerator::cudnnGetPlan` definitions | port |
| `cudnn_frontend_find_plan.h` | 163 | `time_sorted_plan<>`, `cudnnFindPlan<>`, `cudnnFindPlanAndCache<>` | port (hipDNN profiling-control descriptor for timing; includes `get_plan.h`, since its `cudnnFindPlan*` call `cudnnGetPlan`) |

Totals: v0.x-only headers excluding the umbrella, `utils` and `shim`: **9,593 lines**; including
`utils` and `shim`: **12,931 lines**. `Operation.h` alone is about 32% of the v0.x-only code.

The umbrella includes the v0.x headers at :106-127 but **not** `EngineConfigGenerator.h`,
`get_plan.h` or `find_plan.h`; samples include those explicitly. `cudnn_frontend_Rng.h` and
`cudnn_frontend_ReductionDesc.h` arrive transitively.

### 2.2 `_v8` aliases

| Aliases | Defined at (`upstream:include/`) |
|---|---|
| `ConvDesc`, `ConvDescBuilder`, `ReductionDesc`, `ReductionDescBuilder`, `EngineHeuristicsBuilder`, `EngineHeuristics`, `EngineBuilder`, `Engine`, `EngineConfig`, `EngineConfigBuilder`, `EngineFallbackList`, `EngineFallbackListBuilder`, `ResampleDesc`, `ResampleDescBuilder` | `cudnn_frontend.h:138-151` |
| `Tensor`, `TensorBuilder` | `cudnn_frontend_Tensor.h:580-581` |
| `Operation`, `OperationBuilder` | `cudnn_frontend_Operation.h:3113-3114` |
| `OperationGraph`, `OperationGraphBuilder` | `cudnn_frontend_OperationGraph.h:357-358` |
| `ExecutionPlan`, `ExecutionPlanBuilder` | `cudnn_frontend_ExecutionPlan.h:596-597` |
| `VariantPack`, `VariantPackBuilder` | `cudnn_frontend_VariantPack.h:199-200` |
| `MatMulDesc`, `MatMulDescBuilder` | `cudnn_frontend_MatMulDesc.h:196-197` |
| `PointWiseDescBuilder`, `PointWiseDesc`, `PointwiseDescBuilder`, `PointwiseDesc` | `cudnn_frontend_PointWiseDesc.h:407-410` |
| `ConvDesc`, `ConvDescBuilder` (duplicate of the umbrella's) | `cudnn_frontend_ConvDesc.h:422-423` |
| `ReductionDesc`, `ReductionDescBuilder` (duplicate of the umbrella's) | `cudnn_frontend_ReductionDesc.h:242-243` |
| `RngDesc`, `RngDescBuilder` | `cudnn_frontend_Rng.h:337-338` |
| `EngineHeuristicsBuilde` (sic, kept for source compatibility), `EngineHeuristics` (duplicate) | `cudnn_frontend_Heuristics.h:485-486` |
| `ExecutionPlanCache = ExecutionPlanCache_v2` | `cudnn_frontend_ExecutionPlanCache.h:181` |
| `EngineConfigList = std::vector<ManagedOpaqueDescriptor>` | `cudnn_frontend_EngineConfig.h:245` |
| `executionPlans_t`, `Predicate`, `GeneratorSource` | `cudnn_frontend_EngineConfigGenerator.h:30-32` |
| `feature_vector_t = std::vector<int64_t>` | `cudnn_frontend_utils.h:203` |

### 2.3 Base infrastructure

| Symbol | Location (`upstream:include/`) | Notes |
|---|---|---|
| `OpaqueBackendPointer` | `cudnn_backend_base.h` | ctor creates the descriptor, dtor destroys it; move-only; `get_backend_descriptor()`, `get_status()`, `is_good()` |
| `ManagedOpaqueDescriptor`, `make_shared_backend_pointer(type)` | `cudnn_backend_base.h` | `std::shared_ptr<OpaqueBackendPointer>` |
| `BackendDescriptor` | `cudnn_backend_base.h` | abstract base of every `*_v8`: `describe()`, `get_raw_desc()`, `get_status()`, `set_status()`, `set_error()`, `get_error()`, `get_desc()`, public `initialize_managed_backend_pointer(type)` (v9 graph nodes call it) |
| `cudnnException : std::runtime_error` | `cudnn_frontend_utils.h:205` | `what()`, `getCudnnStatus()` |
| `set_error_and_throw_exception` | `cudnn_frontend_utils.h:237` | appends `cudnnGetLastErrorString`; throws unless `NV_CUDNN_DISABLE_EXCEPTION` |
| `AllowAll` | `cudnn_frontend_utils.h:223` | always `false` (keep everything) |
| `get_pointwise_mode_port_count` | `cudnn_frontend_utils.h:796` | decides which pointwise slots are set |
| `detail::create_descriptor` / `destroy_descriptor` / `set_attribute` / `get_attribute` / `finalize` / `execute` | `cudnn_frontend_shim.h:531-581` | the only path from builders to the C API; the compatibility layer keeps only `execute` (§2.6) |
| Macros | `CUDNN_FRONTEND_UNUSED` (`utils.h:199`), `NV_CUDNN_DISABLE_EXCEPTION`, `CUDNN_FRONTEND_SKIP_JSON_LIB`, `NV_FE_CALL_TO_BACKEND` (`shim.h:171-180`), `NV_FE_CALL_TO_CUDA` / `NV_FE_CALL_TO_CU` (`shim.h:182-194`), `CUDNN_FE_LOG*` (`Logging.h:125-164`), `NV_CUDNN_FRONTEND_DISABLE_LOGGING` | `CUDNN_FE_LOG*` already exist, `#ifndef`-guarded, in the v9 compatibility layer |
| FE enums | `cudnn_frontend_utils.h:334-794` | `DescriptorType_t`, `NormMode_t`, `RngDistribution_t` become compatibility-layer-owned (RFC §3.7); the compatibility layer's FE enums are in `detail/frontend_types.h` |

### 2.4 Classes and public methods

Builders return `XxxBuilder_v8&` from setters and `Xxx_v8&&` from `build()`; built objects are
move-only. Exceptions: `PointWiseDescBuilder_v8::build()` returns by value
(`cudnn_frontend_PointWiseDesc.h:210-211`), and `ExecutionPlan_v8` is **copyable**
(`cudnn_frontend_ExecutionPlan.h:156-158`). Caption directory: `upstream:include/`.

| Class (line) / builder (line) | Getters | Builder setters |
|---|---|---|
| `Tensor_v8` (`Tensor.h:54`) / `TensorBuilder_v8` (:195) | `getPackedElementCount`, `getDimCount`, `getDim`, `getStride`, `getDimArray`, `getStrideArray`, `getDataType`, `getId`, `getAlignment`, `isVirtualTensor`, `getDimensionCount` | `setDataType` ×2, `setDim`, `setStride`, `setStrides` (deprecated), `setId`, `setAlignment`, `setVirtual`, `setByValue`, `setConstValue<T>` (:254), `setVectorCountAndDimension`, `setReorderType` ×2, `setRaggedOffset`, `cloneFrom`, `build` (:317) |
| `ConvDesc_v8` (`ConvDesc.h:67`) / builder (:179) | `getComputePrecision`, `getComputeType`, `getSpatialDimCount`, `getPadding`, `getSpatialStride`, `getDilation`, `getMathMode`, `getDimensionCount`, `getStride` | `setComputeType` ×2, `setPrePadding`, `setPostPadding`, `setDilation`, `setSpatialStride`, `setSpatialDimCount`, `setMathMode` ×2; deprecated `setNDims`, `setDataType`, `setComputePrecision`, `setStrides` |
| `PointWiseDesc_v8` (`PointWiseDesc.h:59`) / builder (:113) | `getPortCount`, `getPointWiseMode` | `setComputeType` ×2, `setClipping`, `setMode` ×3 (the `cudnnNanPropagation_t` overload sets NaN propagation), `setMathPrecision`, `setReluLowerClip`, `setReluUpperClip`, `setReluLowerClipSlope`, `setEluAlpha`, `setSoftplusBeta`, `setSwishBeta`, `setAxis` |
| `MatMulDesc_v8` (`MatMulDesc.h:50`) / builder (:85) | — | `setComputeType` ×2, `setMathPrecision`, `setPaddingValue` |
| `ReductionDesc_v8` (`ReductionDesc.h:52`) / builder (:91) | — | `setComputeType` ×2, `setReductionOp` ×2, `setMathPrecision`, `setIsDeterministic` |
| `ResampleDesc_v8` (`Resample.h:50`) / builder (:172) | `getComputeType`, `getSpatialDimCount`, `getNanOpt`, `getMode`, `getPaddingMode`, `getSpatialStride`, `getPrePadding`, `getPostPadding`, `getWindowDim` | `setComputeType` ×2, `setNanPropagation`, `setPostPadding` / `setPrePadding` / `setSpatialStride` / `setSpatialDim` (fraction and `int64_t*` overloads), `setResampleMode` ×2, `setPaddingMode` ×2 |
| `RngDesc_v8` (`Rng.h:50`) / builder (:134) | `getNormalDistMean`, `getNormalDistStdDev`, `getUniformDistMax`, `getUniformDistMin` (**upstream bug**: returns the std-dev, :99-100), `getBernoulliDistProbability`, `getDistribution` | `setRngDistribution` ×2, `setNormalDistParams`, `setNormalDistMean`, `setNormalDistStdDev`, `setUniformDistParams`, `setUniformDistMax`, `setUniformDistMin`, `setBernoulliDistProbability` |
| `Operation_v8` (`Operation.h:105`) / builder (:258) | `getOutputTensor` (deprecated), `getTag`, `getFeatureVector` | §3 (ctors :2979, :3003; `build` :3011) |
| `OperationGraph_v8` (`OperationGraph.h:51`) / builder (:140) | `getEngineCount` (:74), `getOpCount`, `getTag`, `getFeatureVector` (first op's vector, :109-115), `getOps`; `setFeatureVector` | `setHandle`, `setOperationGraph` ×2, `addOperation`, `setIsDynamicShapeEnabled`, `setIsOverrideShapeEnabled`; tag = concatenation of `op.getTag() + '_'` (:165) |
| `EngineHeuristics_v8` (`Heuristics.h:50`) / builder (:150) | `getEngineConfig(count)`, `getEngineConfigCount` | `setOperationGraph` ×2, `setDeviceProperties`, `setHeurMode`, `setSMCount` |
| `get_heuristics_list` (`Heuristics.h`) | — | overloads :306 (`std::array<cudnnBackendHeurMode_t, N>`), :384 (`std::vector<std::string>`, substring match on `heuristics_instant` / `heuristics_mode_a` / `heuristics_fallback` / `heuristics_mode_b`, :396-411), :446 (`std::vector<HeurMode_t>`), :469 (`std::array<std::string, N>`) |
| `Engine_v8` (`Engine.h:49`) / builder (:210) | `getTag`, `getSupportedKnobs`, `getFinalizedKnobs`, `knobs_set`; nested `Knob` with `getMaxValue` (**upstream bug**: returns `minValue`, :95-96) | `setOperationGraph` ×2, `setGlobalEngineIdx` |
| `EngineConfig_v8` (`EngineConfig.h:48`) / builder (:101) | `getTag`; ctor eagerly creates `CUDNN_KNOB_TYPE_COUNTS` knob-choice descriptors (:73-76) | `setEngine` |
| `EngineFallbackList_v8` (`EngineFallbackList.h:78`) / builder (:121) | `getFallbackList` | `setOperationGraph`, `setOperation` ×2; `build` = heuristics in FALLBACK mode |
| `filter`, `hasNumericalNote<>`, `hasBehaviorNote<>` (`Filters.h:31, :43, :71`) | — | `filter` moves a config to `to` when the predicate returns **false** |
| `ExecutionPlan_v8` (`ExecutionPlan.h:52`) / builder (:333) | `getWorkspaceSize`, `getTag`, `setExecutionTime`, `getExecutionTime`, `getAllNumericNotes`, `getNumericNotes`, `getBehaviorNotes`, `getAllBehaviorNotes`, `getJsonRepresentation` (:123) | `setHandle`, `setEngineConfig` ×3, `setKernelCache`, `loadFromJson` (:469). No `execute()`: callers use `cudnnBackendExecute` directly |
| `VariantPack_v8` (`VariantPack.h:49`) / builder (:80) | — | `setDataPointers` ×2, `setUids` ×2, `setWorkspacePointer` |
| Errata (`Errata.h`, JSON builds only) | — | `load_from_config` (reads `CUDNN_ERRATA_JSON_FILE`), `check_shape`, `check_rule` :120, `check_errata`; a rule blocks tag prefix `<Op>_eng<N>_` within a `CUDNN_VERSION` range (:131-135) |
| `ExecutionPlanCache_v1` / `_v2` (`ExecutionPlanCache.h`) | — | keyed by conv feature vectors; `_v2` adds a saturation tracker |
| `EngineConfigGenerator` (`EngineConfigGenerator.h`) | — | `generate_engine_config`, `cudnnGetPlan` ×2, `cudnnFindPlan<Sampling>` ×2, `cudnnFindPlanAndCache<Sampling>`; `CudnnFindSamplingTechnique` |
| `time_sorted_plan<Sampling>` (`find_plan.h`) | — | one warm-up, then 1, 3 or 100 timed runs; timed in the compatibility layer with hipDNN's profiling-control descriptor |

### 2.5 Class → record → raw descriptor

Upstream's `build()` does Create(type), one SetAttribute per attribute, Finalize; "Get" marks
`cudnnBackendGetAttribute`. The compatibility layer's `build()` passes the same values to a `detail/v8` factory, which
returns an immutable record (RFC §3.3). `get_raw_desc()` is the hipDNN descriptor the record owns, or
null, as it is after any failed `build()`; `TestCudnnCompatibilityV8BuilderContracts.RawDescriptorFollowsClassTable`
pins the last column.

| Class | Upstream: backend descriptor and attributes (attribute type) | Compatibility layer record | Compatibility layer `get_raw_desc()` |
|---|---|---|---|
| `Tensor_v8` | `TENSOR`: `DATA_TYPE` (DATA_TYPE), `DIMENSIONS`, `STRIDES` (INT64×n), `UNIQUE_ID`, `BYTE_ALIGNMENT` (INT64), `IS_VIRTUAL`, `IS_BY_VALUE` (BOOLEAN), `VECTOR_COUNT`, `VECTORIZED_DIMENSION` (INT64), `RAGGED_OFFSET_DESC` (BACKEND_DESCRIPTOR), `REORDERING_MODE` (TENSOR_REORDERING_MODE), `CONSTANT_VALUE` (VOID_PTR) | `TensorRecord` | null |
| `ConvDesc_v8` | `CONVOLUTION`: `COMP_TYPE` (DATA_TYPE), `CONV_MODE` (CONVOLUTION_MODE), `SPATIAL_DIMS` (INT64), `PRE_PADDINGS`, `POST_PADDINGS`, `DILATIONS`, `FILTER_STRIDES` (INT64×n) | `ConvolutionRecord` | null |
| `PointWiseDesc_v8` | `POINTWISE`: `MODE` (POINTWISE_MODE), `MATH_PREC` (DATA_TYPE), `NAN_PROPAGATION` (NAN_PROPOGATION), ReLU/ELU/softplus/swish parameters (DOUBLE), `AXIS` (INT64); mode-dependent | `PointwiseRecord` | null |
| `MatMulDesc_v8` | `MATMUL`: `COMP_TYPE` (DATA_TYPE), `PADDING_VALUE` (DOUBLE) | `MatmulRecord` | null |
| `ReductionDesc_v8` | `REDUCTION`: `COMP_TYPE` (DATA_TYPE), `OPERATOR` (REDUCTION_OPERATOR_TYPE), `IS_DETERMINISTIC` (BOOLEAN) | `ReductionRecord` | null |
| `ResampleDesc_v8` | `RESAMPLE`: `MODE` (RESAMPLE_MODE), `COMP_TYPE` (DATA_TYPE), `NAN_PROPAGATION`, `PADDING_MODE` (PADDING_MODE), `SPATIAL_DIMS` (INT64), `WINDOW_DIMS`, `PRE_PADDINGS`, `POST_PADDINGS`, `STRIDES` (FRACTION×n) | `ResampleRecord` | null |
| `RngDesc_v8` | `RNG`: `DISTRIBUTION` (RNG_DISTRIBUTION), normal / uniform / Bernoulli parameters (DOUBLE) | `RngRecord` | null |
| `Operation_v8` | `OPERATION_*`, chosen by mode: §3 | one `*OperationRecord` per lowered kind (convolution forward / backward data / backward filter, pointwise, matmul, reduction, resample forward / backward, norm forward / backward); unsupported kinds build none (§3.3) | null |
| `OperationGraph_v8` | `OPERATIONGRAPH`: `OPS` (BACKEND_DESCRIPTOR×n), `HANDLE` (HANDLE), `IS_DYNAMIC_SHAPE_ENABLED`, `IS_OVERRIDE_SHAPE_ENABLED` (BOOLEAN); Get `ENGINE_GLOBAL_COUNT` (INT64) | `GraphCore`: the finalized hipDNN graph, its tag and engine space | the hipDNN `OPERATIONGRAPH` |
| `EngineHeuristics_v8` | `ENGINEHEUR`, results are pre-created `ENGINECFG`s: `OPERATION_GRAPH` (BACKEND_DESCRIPTOR), `MODE` (HEUR_MODE), `DEVICEPROP` (BACKEND_DESCRIPTOR), `SM_COUNT_TARGET` (INT32); Get `RESULTS` (BACKEND_DESCRIPTOR×n; n = 0 queries the count) | none; results are `ConfigRecord`s | null; each result: the engine's default `ENGINECFG` |
| `EngineFallbackList_v8` | as heuristics, FALLBACK mode | none; results are `ConfigRecord`s | null; each result as heuristics |
| `Engine_v8` | `ENGINE`, `KNOB_INFO` ×`CUDNN_KNOB_TYPE_COUNTS`: `OPERATION_GRAPH`, `GLOBAL_INDEX` (INT64); Get `KNOB_INFO`; Get `KNOB_INFO_TYPE` (KNOB_TYPE), `MAXIMUM_VALUE`, `MINIMUM_VALUE`, `STRIDE` (INT64) | `EngineRecord`: graph, dense index, engine ID | the graph's `ENGINE` for that ID |
| `EngineConfig_v8` | `ENGINECFG`, `KNOB_CHOICE` ×COUNTS: `KNOB_CHOICE_KNOB_TYPE` (KNOB_TYPE), `KNOB_CHOICE_KNOB_VALUE` (INT64), `ENGINECFG_ENGINE`, `ENGINECFG_KNOB_CHOICES` (BACKEND_DESCRIPTOR) | `ConfigRecord`: engine, knob choices | knob-free: the engine's default `ENGINECFG`; with knob choices: its own `ENGINECFG`, built and finalized at `EngineConfigBuilder::build()` |
| `ExecutionPlan_v8` | `EXECUTION_PLAN`, temporaries `ENGINE`, `KNOB_CHOICE`: `ENGINE_CONFIG` (set and get), `KERNEL_CACHE`, `HANDLE` (`loadFromJson` only), `JSON_REPRESENTATION` (CHAR, set and get), Get `WORKSPACE_SIZE`; Get on config `ENGINECFG_ENGINE`, `ENGINECFG_KNOB_CHOICES`; Get on engine `GLOBAL_INDEX`, `NUMERICAL_NOTE`, `BEHAVIOR_NOTE`; Get on knob `KNOB_TYPE`, `KNOB_VALUE` | `PlanRecord`: config record, plan, workspace size, tag, notes; a loaded plan's config record holds the JSON's engine index, ID, name, notes, knobs and requested knob choices | the finalized `EXECUTION_PLAN`, built or deserialized |
| `VariantPack_v8` | `VARIANT_PACK`: `DATA_POINTERS` (VOID_PTR×n), `UNIQUE_IDS` (INT64×n), `WORKSPACE` (VOID_PTR) | `VariantPackRecord` | the finalized `VARIANT_PACK` |
| Filters | temporary `ENGINE`: Get `ENGINECFG_ENGINE`, `ENGINE_NUMERICAL_NOTE` / `ENGINE_BEHAVIOR_NOTE` (`Filters.h:47-90`) | — | `hasNumericalNote` reads `ENGINE_NUMERICAL_NOTE`, `hasBehaviorNote` reads `ENGINE_BEHAVIOR_NOTE`; a failed query answers false |
| Errata | temporary `TENSOR`: Get the conv op's X/W, X/DW or DX/W tensors, then `TENSOR_DIMENSIONS` | — | reads the operation record's tensor records |
| find/get plan, cache | `cudnnBackendExecute`, `cudnnGetStream`, CUDA events | — | `cudnnBackendExecute` passthrough; hipDNN profiling-control descriptor for timing; no `cudnnGetStream` |

### 2.6 Ported headers: rewritten and verbatim members

For re-diffing a ported header against a new upstream tag. "Verbatim" means upstream's logic with only
the mechanical edits of RFC §3.8 (namespace, includes, formatting, `-Werror` fixes, message text).
"Rewritten" members either called the backend C API upstream and call the core (`detail/v8`) here,
keeping upstream's check order and statuses, or replace upstream logic as the row states. Headers are under
`projects/hipdnn/frontend/include/hipdnn_compatibility/cudnn/`; upstream's are under `include/`.

| Header | Rewritten | Removed | Verbatim |
|---|---|---|---|
| `cudnn_backend_base.h` | `OpaqueBackendPointer`: holds a record and a non-owning view of its hipDNN descriptor; creates and destroys nothing. Its public members are upstream's plus a record constructor that takes a key only `detail::v8::RecordAccess` creates; the record and type are private, reached only through `RecordAccess`. `BackendDescriptor::get_raw_desc` returns null when `build()` failed before creating the pointer (upstream dereferences it) | — | the rest of `BackendDescriptor`, `ManagedOpaqueDescriptor`, `make_shared_backend_pointer` (returns a pointer with no descriptor). Compatibility-layer-own: `detail::v8::RecordAccess`, `makeManaged`, `recordOf` |
| `cudnn_frontend_shim.h` (subset) | `get_backend_version` (returns `CUDNN_VERSION`; in `detail/frontend_types.h`); `NV_CUDNN_FE_DYNAMIC_CHECK_*` (empty) | `detail::create_descriptor`, `destroy_descriptor`, `set_attribute`, `get_attribute`, `finalize`; the `NV_FE_CALL_TO_*` macros and dynamic loading; the CUDA wrappers; `causal_conv1d_*`; `get_execution_plan_workspace_size`; `populate_cuda_graph`, `update_cuda_graph`; the v7 filter and reorder helpers | `create_handle`, `destroy_handle`, `get_compiled_version`, `convert_version_to_str`, `get_backend_version_string`, `execute` (calls `cudnnBackendExecute`), `get_error_string`, `get_last_error_string`, `get_last_error_string_`, `set_stream`, `get_stream`. Compatibility-layer-own: `PlanTimer`, `deviceSynchronize`, `profilingStatus` (logs a failed profiling call's hipDNN message at INFO and clears it) |
| `cudnn_frontend_Tensor.h` | `TensorBuilder_v8::build` (prechecks before the record, in upstream order; private `failPrecheck`; then the shared `detail::v8::buildDescriptor`, which also resets status and error on success); `setConstValue` and `setRaggedOffset` store into the builder, which `build()` copies from, so a fixed builder can build again | the `CUDNN_VERSION >= 8900` / `92200` gates; `Tensor_v8::hasConstValue` and `constValueBytes` (the builder holds the constant) | the rest of `Tensor_v8`, the other setters, `cloneFrom`, special members, aliases |
| `cudnn_frontend_ConvDesc.h`, `_PointWiseDesc.h`, `_MatMulDesc.h`, `_ReductionDesc.h`, `_Resample.h`, `_Rng.h` | `<X>Builder_v8::build` through the shared `detail::v8::buildDescriptor` (also resets status and error on success); `RngDesc_v8::getUniformDistMin` (returns the uniform minimum; upstream returns the normal standard deviation) | version gates around plumbing only (`MatMulDesc` ≥ 8900, `ReductionDesc` ≥ 91100 branch, `Rng` ≥ 8700) | the rest of the `<X>_v8` class, every setter, special members, aliases |
| `cudnn_frontend_Operation.h` | `build()` dispatch; `build_conv_forward`, `build_conv_backward_data`, `build_conv_backward_filter`, `build_pointwise_op`, `build_matmul_op`, `build_reduction_op`, `build_resample_fwd_operation`, `build_resample_bwd_operation`, `build_norm_forward`, `build_norm_backward`; `build_genstats_op`, `build_bn_finalize_op`, `build_bn_bwd_weight_op`, `build_rng_operation`, `build_reshape_operation`, `build_paged_cache_load_op` (slot checks, then `NOT_SUPPORTED`). New private helpers: `slot_record`, `tensor_record`, `required_record`, `peer_stats_present`, `scale_value`, `commit_record`, `reject_unsupported`, `convolution_labels`, `commit_convolution`. `Operation_v8::alphabetaType` retyped to `cudnnDataType_t`; `norm_fwd_phase`, `norm_mode` initialized to `NOT_SET` | every `detail::set_attribute` / `finalize` call; `NV_CUDNN_FE_DYNAMIC_CHECK_BACKEND_DESCRIPTOR` and `CUDNN_VERSION` gates that wrapped only plumbing; `validate_norm_op`'s cuDNN 8.5.0 X-dimension check (`get_backend_version() == 8500`, false at 92200) | `Operation_v8` (`describe`, `getOutputTensor`, `getTag`, `getFeatureVector`), every setter including `setpwDesc`'s mode classification, `extract_feature_vector`, `copy_dims_and_strides`, every `validate_*` (`validate_norm_op` keeps its X check), constructors, aliases |
| `cudnn_frontend_OperationGraph.h` | `OperationGraph_v8::getEngineCount`, `OperationGraphBuilder_v8::build` | — | `OperationGraph_v8` (`describe`, `getOpCount`, `getTag`, feature vectors, `getOps`), the other setters, special members, aliases |
| `cudnn_frontend_Heuristics.h` | `EngineHeuristicsBuilder_v8::build`, `EngineHeuristics_v8::getEngineConfig`, `getEngineConfigCount`; `get_heuristics_list(std::vector<HeurMode_t>, ...)` (`OPENSOURCE` runs fallback selection where upstream's `.at()` throws `std::out_of_range`; a value outside `HeurMode_t` throws `std::out_of_range`, as upstream) | `get_heur_b_mutex` | the other `get_heuristics_list` overloads, `get_heuristics_list_impl`, the `NV_CUDNN_FE_TRY` / `NV_CUDNN_FE_CATCH` macros, builder setters, aliases |
| `cudnn_frontend_Engine.h` | `EngineBuilder_v8::build`; `Engine_v8::Knob::getMaxValue` (returns the maximum; upstream returns `minValue`) | `Engine_v8::bKnobs`, `Engine_v8::buildKnobs` | the rest of `Engine_v8::Knob`, `describe`, `getTag`, `getSupportedKnobs`, `getFinalizedKnobs`, `knobs_set`, builder setters |
| `cudnn_frontend_EngineConfig.h` | `EngineConfigBuilder_v8::setEngine` (keeps knob choices as values), `EngineConfigBuilder_v8::build` (builds the knob `ENGINECFG`) | the `EngineConfig_v8()` constructor that created `KNOB_CHOICE` descriptors, `bChoices` | `describe`, `getTag`, `EngineConfigList` |
| `cudnn_frontend_EngineFallbackList.h` | `EngineFallbackListBuilder_v8::build` | — | `get_fallback_engine_list`, `EngineFallbackList_v8`, setters |
| `cudnn_frontend_Filters.h` | `hasNumericalNote`, `hasBehaviorNote` | — | `filter` |
| `cudnn_frontend_ExecutionPlan.h` | `ExecutionPlan_v8::getJsonRepresentation`, `fetchNotes`, `buildTag`, `computeWorkSpaceSize`, new private `adopt`; `ExecutionPlanBuilder_v8::build`, `loadFromJson` | — | class layout and members, `getWorkspaceSize`, `describe`, `getTag`, `setExecutionTime` / `getExecutionTime`, `getAllNumericNotes`, `getNumericNotes`, `getBehaviorNotes`, `getAllBehaviorNotes`, copy and move members, every builder setter, aliases |
| `cudnn_frontend_VariantPack.h` | `VariantPackBuilder_v8::build` | — | `VariantPack_v8`, the other setters, special members, aliases |
| `cudnn_frontend_Errata.h` | `check_shape` (takes the operation's `ManagedOpaqueDescriptor` and `detail::ErrataTensorSlot`; reads the tensor record's dimensions; throws `BAD_PARAM` when the graph's first operation is not the rule's operation), `check_rule`'s graph overload (passes `getOps()[0]` and the slot). New: `detail::ErrataTensorSlot`, `detail::convolutionTensor`, `detail::errataTensor` | the raw `ops_` descriptor array | `load_from_config`, `check_errata`, the tag, version, knob and shape matching (`check_shape` compares `blocked_shape[i]` with the tensor's `dims[i + 1]`, checked in N, C, H, W order, i.e. `blocked_shape[0]`, `[3]`, `[1]`, `[2]` for `"NHWC"`; a `-1` resets the result, so only the entries checked after the last `-1` decide) |
| `cudnn_frontend_utils.h` | the `detail::convert_to_cudnn_type` / `convert_from_cudnn_type` overloads (through `toCudnn` / `toFe`, keeping upstream's fallback values); the `NLOHMANN_JSON_SERIALIZE_ENUM` tables (`enumName` / `enumJson` render the same strings); `using json = nlohmann::json` in the compatibility layer namespace, not at global scope | `detail::get_data_type_size`, `get_alibi_slope`, `get_engine_tag`; the `nlohmann::adl_serializer` specializations; the `MoeGroupedMatmulMode_t` converters (RFC §9 R4). Moved to `detail/frontend_types.h`: the FE enums (most as aliases of `hipdnn_frontend` enums), the knob types and `get_element_size_in_bits` | `cudnnException`, `set_error_and_throw_exception`, `AllowAll`, `to_string`, `get_pointwise_mode_port_count`, `feature_vector_t` |
| `cudnn_frontend_find_plan.h` | `time_sorted_plan` (times with `detail::PlanTimer` instead of CUDA events; a `std::multiset` keeps plans whose times tie; a plan whose timed execution or timing fails on any run is kept with `FLT_MAX` and sorts last); `cudnnFindPlanAndCache` (no plan ran → `NOT_SUPPORTED` instead of reading an empty list) | the CUDA event calls | `cudnnFindPlan` ×2 |
| `cudnn_frontend_Logging.h` | `get_environment` (reads `detail::getCudnnEnv` into a `thread_local` string), `getLogLevel` (`detail::cudnnLogLevel()`) | the `CUDNN_FE_LOG*` macros (from `cudnn_frontend/graph_helpers.h`) | `isLoggingEnabled`, `isLoggingTensorDumpEnabled`, `getStream`, `ConditionalStreamer`, `getLogger`, `operator<<` for `BackendDescriptor` |
| `cudnn_frontend_Reorder_Tensor.h` | `cudnnReorderFilterAndBiasInt8x32`: upstream's argument checks (`BAD_PARAM`), then `NOT_SUPPORTED`; `inline` instead of `[[maybe_unused]] static` | the v7 filter and reorder calls | — |
| `cudnn_frontend_get_plan.h`, `_ExecutionPlanCache.h`, `_EngineConfigGenerator.h` | — | — | everything; no backend calls |

---

## 3. Operation setters and attributes per op type

Caption for this section: `upstream:include/cudnn_frontend_Operation.h`.

### 3.1 Operation modes

`OperationBuilder_v8` accepts **16** modes (constructor :2979-2998; build dispatch :3072-3107):
convolution forward / backward-filter / backward-data, pointwise, matmul, reduction, gen-stats,
BN-finalize-statistics, BN-backward-weights, resample forward / backward, norm forward / backward, RNG,
reshape, paged-cache-load. Every other `DescriptorType_t` (concat, signal, block-scale
(de)quantize, MoE grouped matmul, transpose, slice) fails validation with
`CUDNN_STATUS_BAD_PARAM` "Unsupported cudnn backend descriptor type" (:3046-3051).

### 3.2 Common and op-specific setters

| Setter | Line | Notes |
|---|---|---|
| `setxDesc` (tensor and `ManagedOpaqueDescriptor` overloads) | :2415, :2409 | |
| `setyDesc` | :2448 | |
| `setwDesc` | :2456 | convolution only |
| `setbDesc`, `settDesc` | :2424, :2436 | pointwise only |
| `setdyDesc`, `setdxDesc`, `setdwDesc` | :2477, :2485, :2494 | |
| `setAlpha`, `setAlpha2`, `setBeta` (float and double) | :2920-2955 | |
| `setComputeType`, `setMathPrecision` | :2963, :2969 | |
| `setcDesc(ConvDesc_v8)` | :2544 | wrong op kind → `BAD_PARAM` |
| `setpwDesc(PointWiseDesc_v8)` | :2849 | wrong op kind → `BAD_PARAM`; classifies the mode as math / identity / act-fwd / act-bwd (:2858+) |
| `setmatmulDesc`, `setreductionDesc` | :2827, :2838 | wrong op kind → `BAD_PARAM` |
| `setResampleDesc`, `setRngDesc` | :2502, :2513 | wrong op kind → `BAD_PARAM` |

About 60 public setters share one builder holding about 44 descriptor slots; each `build_*` maps a
subset to op-specific attribute names (for example `setSavedMeanAndInvVar` feeds BN-finalize, norm
forward, norm backward and BN-backward-weights).

### 3.3 Per-op build table

| Op (tag) | `build_*` | Setters used | Backend attributes | hipDNN lowering (RFC §3.4): `hipdnn_frontend` attribute object + node + packer |
|---|---|---|---|---|
| Conv forward (`ConvFwd`) | :1964 | `setxDesc`, `setwDesc`, `setyDesc`, `setcDesc`, `setAlpha`, `setBeta` | `CONVOLUTION_FORWARD_X`, `_W`, `_Y`, `_CONV_DESC`, `_ALPHA`, `_BETA` (float, or double for a double conv compute type) (:1970-2037) | `ConvFpropAttributes` + conv-fprop node and `ConvolutionFpropPacker`; conv parameters folded into the attributes; alpha ≠ 1 / beta ≠ 0 → `NOT_SUPPORTED` |
| Conv backward-data (`ConvBwdData`) | :589 | `setwDesc`, one of `setdyDesc`/`setyDesc`, one of `setdxDesc`/`setxDesc`, `setcDesc`, alpha, beta | `CONVOLUTION_BWD_DATA_DX`, `_W`, `_DY`, `_CONV_DESC`, `_ALPHA`, `_BETA` (:596-668) | `ConvDgradAttributes` + `ConvolutionDgradPacker`; as above |
| Conv backward-filter (`ConvBwdFilter`) | :970 | `setxDesc`, one of `setdyDesc`/`setyDesc`, one of `setdwDesc`/`setwDesc`, `setcDesc`, alpha, beta | `CONVOLUTION_BWD_FILTER_X`, `_DW`, `_DY`, `_CONV_DESC`, `_ALPHA`, `_BETA` (:976-1048) | `ConvWgradAttributes` + `ConvolutionWgradPacker`; as above |
| Pointwise (JSON name of the mode, :449) | :444 | `setpwDesc`, `setxDesc`; forward: `setyDesc`; backward activation: `setdyDesc` + `setdxDesc`; `setbDesc` (≥ 3 ports), `settDesc` (4 ports); `setAlpha`, `setAlpha2` | `PW_DESCRIPTOR`, `XDESC`, `YDESC` or `DYDESC` + `DXDESC`, `ALPHA1`, `ALPHA2`, `BDESC`, `TDESC` (:455-567) | `PointwiseAttributes` + `PointwisePacker`; slots X/B/T/Y → IN_0/IN_1/IN_2/OUT_0, backward DY/X/DX → IN_0/IN_1/OUT_0; default-valued parameters left unset (the packer elides unset optionals); alpha1 ≠ 1 → `NOT_SUPPORTED`; alpha2 ≠ 1 → `NOT_SUPPORTED` with a B input or a backward activation, ignored otherwise |
| Matmul (`Matmul`) | :346 | `setaMatDesc`, `setbMatDesc`, `setcMatDesc`, `setmatmulDesc`, optional `setm/n/kOverrideDesc` | `MATMUL_ADESC`, `BDESC`, `CDESC`, `GEMM_M/N/K_OVERRIDE_DESC`, `MATMUL_DESC` (:350-426) | `MatmulAttributes` + `MatmulPacker` with the comp type; padding value and M/N/K overrides → `NOT_SUPPORTED` |
| Reduction (`Reduction`) | :298 | `setreductionDesc`, `setxDesc`, `setyDesc` | `REDUCTION_DESC`, `XDESC`, `YDESC` (:301-326) | `ReductionAttributes` + `ReductionPacker` (operator, comp type, determinism) |
| GenStats (`GenStats`) | :891 | `setxDesc`, `setSumDesc`, `setSqSumDesc`, `setGenStatsMode`, `setComputeType` | `GENSTATS_XDESC`, `SUMDESC`, `SQSUMDESC`, `MODE`, `MATH_PREC` (:896-951) | upstream's slot checks, then `NOT_SUPPORTED` at `build()` |
| BN finalize (`BNFinalize`) | :688 | `setBNFinalizeMode`, `setComputeType`, `setSumDesc`, `setSqSumDesc`, `setScaleAndBias`, `setEqScaleAndBias`, `setPrev/NextRunningMeanAndVar`, `setSavedMeanAndInvVar`, `setEpsilonTensor`, `setExpDecayFactorTensor`, `setAccumCountTensor` | `BN_FINALIZE_*` (:705-876); optional attributes set only when non-null | upstream's slot checks, then `NOT_SUPPORTED` at `build()` |
| BN backward weights (`Dgrad_Drelu_BN_Bwd`) | :1831 | `setComputeType`, `setxDesc`, `setSavedMeanAndInvVar`, `setScale`, `setdyDesc`, `setDScaleAndDBias`, `setEqScalesAndBias` | `BN_BWD_WEIGHTS_*` (:1836-1951) | upstream's slot checks, then `NOT_SUPPORTED` at `build()` |
| Norm forward (`Norm_Fwd`) | :1068 | `setNormalizationMode`, `setNormFwdPhase`, `setxDesc`, `setScaleAndBias`, `setSavedMeanAndInvVar`, `setEpsilonTensor`, `setExpDecayFactorTensor`, `setPrev/NextRunningMeanAndVar`, `setyDesc`, `addPeerStatTensor` / `setPeerStatTensor` | `NORM_FWD_*` incl. `PEER_STAT_DESCS` (:1094-1238) | BATCH → `BatchnormAttributes` (training) / `BatchnormInferenceAttributes` (mean + inverse variance); LAYER → `LayernormAttributes` with the normalized-dimension count computed by the compatibility layer from the scale (§1.3); RMS → `RMSNormAttributes`; `EXP_AVG_FACTOR_DESC` → `MOMENTUM`; epsilon required in every phase, not lowered for batch-norm inference; compute type synthesized as FLOAT; other modes and peer stats → `NOT_SUPPORTED` |
| Norm backward (`Norm_Bwd`) | :1255 | `setNormalizationMode`, `setxDesc`, `setSavedMeanAndInvVar`, `setdyDesc`, `setScale`, `setdxDesc`, `setDScaleAndDBias`, `addPeerStatTensor`, `setEpsilonTensor` | `NORM_BWD_*` (:1273-1365) | BATCH / LAYER / RMS → `BatchnormBackwardAttributes` / `LayernormBackwardAttributes` / `RMSNormBackwardAttributes`; LAYER's normalized-dimension count as forward; compute type FLOAT; other modes and peer stats → `NOT_SUPPORTED` |
| Resample forward (`Resample_fwd`) | :1381 | `setxDesc`, `setyDesc`, `setResampleDesc`, `setAlpha`/`setBeta` (sent as double), `setidxDesc` | `RESAMPLE_FWD_XDESC`, `YDESC`, `ALPHA`, `BETA`, `DESC`, `IDXDESC` (:1385-1451) | `ResampleFwdAttributes` + `ResampleFwdPacker`; fractions → integers; NEAREST/BILINEAR → `NOT_SUPPORTED`; alpha ≠ 1 / beta ≠ 0 → `NOT_SUPPORTED`; an index tensor in a mode other than MAXPOOL → `NOT_SUPPORTED` |
| Resample backward (`Resample_bwd`) | :1470 | `setdxDesc`, `setdyDesc`, `setResampleDesc`, alpha, beta, `setidxDesc`, optional `setxDesc`/`setyDesc` | `RESAMPLE_BWD_DXDESC`, `XDESC`, `YDESC`, `DYDESC`, `ALPHA`, `BETA`, `DESC`, `IDXDESC` (:1477-1578) | `ResampleBwdAttributes` + `ResampleBwdPacker`; as forward; `XDESC` / `YDESC` set → `NOT_SUPPORTED` |
| RNG (`Rng`) | :1605 | `setyDesc`, `setRngDesc`, `setSeed` or `setSeedDesc`, `setOffsetDesc` | `RNG_YDESC`, `RNG_SEED`, `RNG_DESC`, `RNG_OFFSET_DESC` (:1612-1675) | upstream's slot checks, then `NOT_SUPPORTED` at `build()` |
| Reshape (`Reshape`) | :1764 | `setxDesc`, `setyDesc`, `setReshapeMode` | `RESHAPE_XDESC`, `YDESC`, `RESHAPE_MODE` (:1771-1805) | upstream's slot checks, then `NOT_SUPPORTED` at `build()` |
| Paged cache load (no tag set) | :1700 | `setcontainerDesc`, `setpageTableDesc`, `setsequenceDesc`, `setyDesc` | `PAGED_CACHE_LOAD_CONTAINER_DESC`, `PAGE_TABLE_DESC`, `SEQUENCE_DESC`, `YDESC` (:1731-1752) | upstream's slot checks, then `NOT_SUPPORTED` at `build()` |

### 3.4 Feature vector

`extract_feature_vector` (:2057-2120) runs only for the three convolution builds (:683, :1063, :2052).
It records the op type; x/w/y dimensions; padding, dilation and stride padded to 3-D; x/w/y/compute
types and the conv mode; x/w/y strides; and alpha and beta as bit patterns.
`OperationGraph_v8::getFeatureVector()` returns the first op's vector, which keys
`ExecutionPlanCache`. The compatibility layer keeps the algorithm; the enum-derived entries take the compatibility layer's own
values, which only matters within one process.

---

## 4. Consumer surfaces

Sources, each pinned to one commit (line numbers below refer to these exact files):

| Consumer | Commit | Files |
|---|---|---|
| PyTorch v2.14.1 | `5c4886908584029761b579af026dcfb627c84070` | <https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cudnn/Conv_v8.cpp>, <https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/ConvUtils.h>, <https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cudnn/MHA.cpp>, <https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/CMakeLists.txt>, <https://github.com/pytorch/pytorch/tree/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/quantized/cudnn> |
| OpenXLA | `df27398e46b6e6116094e51c190cb7c2355002a8` | <https://github.com/openxla/xla/blob/df27398e46b6e6116094e51c190cb7c2355002a8/xla/stream_executor/cuda/cuda_dnn.cc> |
| PaddlePaddle | `81b1dc6e10dac0b7d0daf37d8dceb7167779a827` | <https://github.com/PaddlePaddle/Paddle/blob/81b1dc6e10dac0b7d0daf37d8dceb7167779a827/paddle/phi/kernels/gpudnn/conv_cudnn_frontend.h> |
| ONNX Runtime | `648f708a73450c2f484f56c83ef9b6621e3c2b6b` | <https://github.com/microsoft/onnxruntime/blob/648f708a73450c2f484f56c83ef9b6621e3c2b6b/onnxruntime/core/providers/cuda/nn/conv.cc> |
| TransformerEngine | `33f3b3561943fcd9dd2f544f67dc2dfd62efdc9e` | <https://github.com/NVIDIA/TransformerEngine/blob/33f3b3561943fcd9dd2f544f67dc2dfd62efdc9e/transformer_engine/common/fused_attn/fused_attn_f16_arbitrary_seqlen.cu> |

### 4.1 PyTorch: status

| Question | Answer | Evidence (under `aten/src/ATen/`) |
|---|---|---|
| Does convolution still use v0.x builders? | Yes: forward, backward-data, backward-filter and conv+add+bias+ReLU | `native/cudnn/Conv_v8.cpp` L12, L22-23 (includes), L445-576 (graph builders) |
| Compiled by default? | Yes, whenever `AT_CUDNN_ENABLED()` | `CMakeLists.txt` L162 (`native/cudnn/*.cpp`), L167 (`native/quantized/cudnn/*.cpp`) |
| Runtime default? | v8 path on; `TORCH_CUDNN_V8_API_DISABLED=1` falls back to `Conv_v7.cpp` | `native/ConvUtils.h` L96-105 (flag read at L97) |
| Other knobs | `TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT`; `TORCH_CUDNN_V8_API_DEBUG`; `TORCH_CUDNN_USE_HEURISTIC_MODE_B` | `native/cudnn/Conv_v8.cpp` L263; `native/ConvUtils.h` L98; `native/ConvUtils.h` L91 |
| Other `cudnn_frontend.h` users | `native/cudnn/MHA.cpp` uses the v9 graph API (RFC 0012 scope) | `native/cudnn/MHA.cpp` L133 (include), L156 (`namespace fe = cudnn_frontend`) |
| Quantized ops | `quantized/cudnn/{Conv,Linear,BinaryOps}.cpp` and `utils.h` use v0.x builders; `Pooling.cpp` is legacy v7 API only | §4.3 |

Under ROCm, PyTorch's own build uses MIOpen sources, so the compatibility layer targets hipified builds of these CUDA
files (RFC 0024 Phase 10).

### 4.2 `Conv_v8.cpp` surface

| Symbol | Lines | Notes |
|---|---|---|
| `TensorBuilder` `.setDim .setStrides .setId .setAlignment .setDataType .setVirtual .build` | 63-108 | UIDs are chars (`'x'`, `'y'`, `'w'`, ...). Alignment is the data pointer's power-of-two alignment capped at 32 (`getAlignment`, L51-61): 32 for freshly allocated tensors, possibly less than 16 for offset views, which then need plugin API ≥ 1.3.0 (§1.3) |
| `ConvDescBuilder` `.setDataType .setMathMode .setNDims .setStrides .setPrePadding .setPostPadding .setDilation .build` | 119-138 | float compute for fp16/bf16 (L126-128) |
| `PointWiseDescBuilder` `.setMode(ADD, RELU_FWD) .setMathPrecision` | 492-503 | |
| `OperationBuilder(cudnnBackendDescriptorType_t)` `.setxDesc .setyDesc .setwDesc .setbDesc .setcDesc .setpwDesc .setAlpha .setAlpha2 .build`; `getOutputTensor` | 455-468, 508-568 | modes conv fwd / bwd-data / bwd-filter, pointwise; fused path is 4 ops (L569-570); bias viewed as `{1, C, 1, 1[, 1]}` (L1615-1616) |
| `OperationGraphBuilder` `.setHandle .setOperationGraph(n, ops) .build`; `getTag` | 469-474, 571-574 | tag feeds errata |
| `EngineHeuristicsBuilder` `.setOperationGraph .setHeurMode .build`; `getEngineConfigCount`, `getEngineConfig` | 597-605 | modes INSTANT, B |
| `EngineFallbackListBuilder` `.setOperationGraph .setOperation .build`; `getFallbackList` | 619-623 | |
| `filter`, `hasNumericalNote<NONDETERMINISTIC / DOWN_CONVERT_INPUTS / TENSOR_CORE>` | 140-168 | |
| `GeneratorSource`, `EngineConfigGenerator`, `generate_engine_config`, `cudnnGetPlan` | 634-641, 762-1002 | benchmark mode; `cudnnGetPlan` at L774 |
| `time_sorted_plan<CUDNN_FIND_SAMPLE_ONCE>` | 857-859, 913-915 | |
| `ExecutionPlanBuilder` `.setHandle .setEngineConfig(cfg, tag) .build`; `ExecutionPlan` stored by value in an LRU (L288-340); `getWorkspaceSize`, `get_raw_desc`, `getTag`, `getJsonRepresentation` | 1067-1104 | JSON parsed by the errata lambda (L742) |
| `VariantPackBuilder` `.setWorkspacePointer .setDataPointers .setUids .build` | 410-442 | built on every call |
| `load_from_config`, `check_errata` | 661-760 | §4.5 |
| `cudnnBackendExecute(handle, plan.get_raw_desc(), vp.get_raw_desc())` | 416, 441 | the only direct C call |
| `cudnnException` | 1019-1111 | |

### 4.3 Quantized cuDNN surface (`aten/src/ATen/native/quantized/cudnn/`)

| File | v0.x usage |
|---|---|
| `utils.h` | `TensorBuilder` (L224-264), `PointWiseDescBuilder` MUL / ADD / RELU_FWD (L268-291), `filterEngineConfigs` with `hasNumericalNote` + `filter` (L294-310) |
| `Conv.cpp` | `ConvDescBuilder` (L28-39), int32 compute (L101); int8 conv → fp32 virtual → MUL(bias) → ADD → [ReLU] → MUL(requant) → int8 (L143-222); `getOutputTensor` as `shared_ptr<OpaqueBackendPointer>` (L187); `std::optional<Operation>::emplace` (L152-163); heuristics INSTANT + fallback (L225-234); iterates the **unfiltered** config list (L238-241); `ExecutionPlan` cache (L52); execute (L131) |
| `Linear.cpp` | `MatMulDescBuilder().setMathPrecision(...)` (L29-33), int32 compute (L66); matmul + the same requant chain (L177-261); heuristics + fallback (L264-273); unfiltered loop (L277-280) |
| `BinaryOps.cpp` | MUL → ADD → [ReLU] → MUL, all non-virtual (L170-217); fallback on pointwise (L224-226); caches `ManagedOpaqueDescriptor` (`plan.get_desc()`, L65, L241) and executes via `get_backend_descriptor()` (L159); workspace forced to 0 (L138) |
| `Pooling.cpp` | legacy v7 C API only (out of scope) |

### 4.4 De-duplicated minimum surface (PyTorch)

| Area | Required |
|---|---|
| Headers | `cudnn_frontend.h`, `cudnn_frontend_find_plan.h`, `cudnn_frontend_get_plan.h`; `nlohmann::json` reachable |
| Descriptor builders | `TensorBuilder` (`setDim`, `setStrides`, `setId`, `setAlignment`, `setDataType`, `setVirtual`); `ConvDescBuilder` (`setDataType`, `setMathMode`, `setNDims`, `setStrides`, `setPrePadding`, `setPostPadding`, `setDilation`); `PointWiseDescBuilder` (`setMode`, `setMathPrecision`; ADD, MUL, RELU_FWD); `MatMulDescBuilder` (`setMathPrecision`) |
| Operations | `OperationBuilder(cudnnBackendDescriptorType_t)` with `setxDesc` (tensor or `shared_ptr<OpaqueBackendPointer>`), `setyDesc`, `setwDesc`, `setbDesc`, `setcDesc`, `setpwDesc`, `setaMatDesc`, `setbMatDesc`, `setcMatDesc`, `setmatmulDesc`, `setAlpha(float)`, `setAlpha2(float)`; `getOutputTensor`, `getTag`; move-constructible. Kinds: conv fwd / bwd-data / bwd-filter, pointwise, matmul |
| Graph and engines | `OperationGraphBuilder` (`setHandle`, `setOperationGraph(n, ops)`); `EngineHeuristicsBuilder`; `EngineFallbackListBuilder`; `EngineConfigList`, `ManagedOpaqueDescriptor`, `OpaqueBackendPointer` |
| Plans | `ExecutionPlanBuilder` (`setHandle`, `setEngineConfig(desc, tag)`); `ExecutionPlan` copyable, `getWorkspaceSize`, `get_raw_desc`, `get_desc`, `getTag`, `getJsonRepresentation`; `VariantPackBuilder` |
| Utilities | `filter`, `hasNumericalNote<>` (3 notes), `GeneratorSource`, `EngineConfigGenerator`, `generate_engine_config`, `cudnnGetPlan`, `executionPlans_t`, `Predicate`, `time_sorted_plan<CUDNN_FIND_SAMPLE_ONCE>`, `load_from_config`, `check_errata`, `cudnnException` |
| C surface | `cudnnBackendExecute`; `cudnnBackendDescriptor_t`, `cudnnBackendDescriptorType_t`, `cudnnBackendHeurMode_t` (INSTANT, B), `cudnnBackendNumericalNote_t`, `cudnnPointwiseMode_t` (ADD, MUL, RELU_FWD), `cudnnDataType_t` (FLOAT, HALF, BFLOAT16, INT8, INT32, DOUBLE), `CUDNN_CROSS_CORRELATION`, `CUDNN_MAJOR` / `CUDNN_MINOR` / `CUDNN_VERSION`, `cudnnStatus_t` |
| Not needed | `ExecutionPlanCache`, `get_heuristics_list`, `cudnnFindPlan`, `EngineBuilder` / `EngineConfigBuilder` / knobs, reduction / resample / norm, plan JSON load |

### 4.5 PyTorch's hard-coded errata

`plan_errata_exception` (`Conv_v8.cpp` L661-760) blocks plans by tag prefix `<Op>_eng<N>_` and
`CUDNN_VERSION` range (upstream `cudnn_frontend_Errata.h:120-135`; a `-1` end is open-ended). Rules
name **cuDNN** engine numbers:

| Rule | Op, engine | `CUDNN_VERSION` range | Extra condition | Live at the compatibility layer's 92200? |
|---|---|---|---|---|
| `rule_id` 188288 | ConvFwd eng5 | [92301, 92400) | — | no |
| `rule_id` `sm120_*` | ConvFwd eng58; ConvBwdData eng63; ConvBwdFilter eng63 | [92300, ∞) | `CUBLAS_VERSION < 130601` and plan JSON `engine.smVersion == 1200` | no |
| `rule_id` 163539 (3-D) | ConvFwd eng23 | [90800, 91500) | no `CUDNN_ERRATA_JSON_FILE` and `x.dim() > 4` | no |
| `rule_id` `ConvBwdData` (3-D) | ConvBwdData eng23 | [8000, ∞) | no `CUDNN_ERRATA_JSON_FILE` and `x.dim() > 4` | **yes** |

Only the 3-D `ConvBwdData eng23` rule is live. Compatibility layer indices are dense per graph over the enumerated
engines, sorted by signed hipDNN engine ID (RFC §3.5), so `eng23` names a hipDNN engine only when a
graph has ≥ 24 enumerated engines (none does today), and then an arbitrary one — a documented
divergence. The sm_120 lambda (L740-745) parses the plan JSON and reads `engine.smVersion` only when the
JSON has an `"engine"` key (L743-744); the compatibility layer's `"engine"` object carries no `smVersion`, and the rule is
not live at 92200 anyway.

### 4.6 Other consumers

| Consumer | API generation | v0.x surface beyond PyTorch (line numbers at the pinned commit) |
|---|---|---|
| OpenXLA / TensorFlow (`cuda_dnn.cc`; TF vendors it under `third_party/xla/`) | Mixed: conv, fused conv, matmul fusion, norm on v0.x; attention, block-scaled matmul, serialized graphs on v9 (`graph.deserialize`, L6876) | `TensorBuilder.cloneFrom` (L2870); `ConvDescBuilder.setComputeType` / `setSpatialDimCount` (L2946-2949, L3293-3296, L3615-3618); pointwise MIN / MAX / ELU / RELU / DIV (L3021-3031), RELU6 via `setReluUpperClip` (L3700), leaky ReLU via `setReluLowerClipSlope` (L3715), GELU / TANH / SIGMOID (L3860-3866); reduction (L3435); `NORM_FORWARD` / `NORM_BACKWARD` with `setNormalizationMode` / `setNormFwdPhase` (L5832-5858); `get_heuristics_list<N>` with string modes (L3917-3921, L5396-5410); `EngineBuilder.setGlobalEngineIdx` (L3965); `Engine::getSupportedKnobs` / `setChoice` keyed by the raw knob-type value (L3981-3984); `EngineConfigBuilder` (L3989); raw `cudnnBackendCreateDescriptor` / `GetAttribute` / `DestroyDescriptor` on `EXECUTION_PLAN_ENGINE_CONFIG`, `ENGINECFG_ENGINE`, `ENGINE_GLOBAL_INDEX`, `ENGINECFG_KNOB_CHOICES`, `KNOB_CHOICE_KNOB_TYPE/VALUE` to persist autotune results (L5081-5199), which the compatibility layer does not provide (RFC §9 R1) |
| PaddlePaddle (`conv_cudnn_frontend.h`) | v0.x | conv + pointwise via `TensorBuilder` / `OperationBuilder` / `OperationGraphBuilder` (L101, L172, L182, L492-496); `hasNumericalNote` (L40, L199-211); `get_heuristics_list<2>` (L222); `EngineConfigGenerator` (L235); `cudnnFindPlan<CUDNN_FIND_SAMPLE_MEDIAN_OF_THREE>` (L262-263); `cudnnGetPlan` (L272); `getTag` / `getExecutionTime` (L277-278); own plan cache keyed by the feature vector, with stability tracked per plan tag (L384-403) |
| ONNX Runtime CUDA EP (`nn/conv.cc`) | v9 graph API only (L117-245, L416-430) | none (RFC 0012 scope) |
| TransformerEngine (fused attention) | v9 graph API only (L9, L26-29, L93, L593) | none (RFC 0012 scope) |

XLA persists `(GLOBAL_INDEX, knob choices)` keyed by the raw knob-type value (L5199) and replays it
(L3982); Paddle tracks plan stability by tag. This is why the compatibility layer's engine index is stable across
hipDNN re-rankings and its enum values are append-only (RFC §3.5, §3.7). The index is not stable across
changes to the set of enumerated engines (provider added, removed or upgraded, different GPU).

---

## 5. Legacy sample catalogue

### 5.1 Build and framework

- Catch2 v3 (`upstream:samples/legacy_samples/test_list.cpp:24`); one executable `legacy_samples`
  built from seven TUs: `test_list.cpp`, `conv_sample.cpp`, `fusion_sample.cpp`, `fp8_sample.cpp`,
  `norm_samples.cpp`, `helpers.cpp`, `fp16_emu.cpp`. `fp16_dev.cu` is present but not built and has
  no callers.
- **41** `TEST_CASE`s, all in `test_list.cpp` (verified: `rg -c "^\s*TEST_CASE\("` = 41).
- Every sample executes with `cudnnBackendExecute(handle, plan.get_raw_desc(), vp.get_raw_desc())`
  directly.

CUDA-only dependencies (all under `upstream:samples/legacy_samples/`):

| Dependency | Where | Harness treatment (RFC 0024 Phase 9) |
|---|---|---|
| `cuda_runtime.h` | `conv_sample.h:30`, `fusion_sample.h:30`, `fp8_sample.h:30`, `utils/helpers.h:29` | existing overlay |
| `driver_types.h`, `cuda_fp16.h`, `cuda_runtime_api.h` | `utils/fp16_emu.h:26-30` | shared overlay; adds `driver_types.h` |
| `cudnn_frontend_find_plan.h`, `cudnn_frontend_get_plan.h` | `conv_sample.cpp:24-25` | shared overlay forwards to the compatibility layer headers |
| `cudaMalloc` / `cudaMemcpy` / `cudaFree` / `cudaDeviceSynchronize` | `utils/helpers.h:244-306`, `test_list.cpp` | overlay |
| `struct cudaDeviceProp`, `cudaGetDeviceProperties`, `prop.major` arch gating | `helpers.cpp:27-28`; catch blocks (`fusion_sample.cpp:330-331`, `fp8_sample.cpp:168-169`, `norm_samples.cpp:248-249`) | shared overlay maps `cudaDeviceProp` to `hipDeviceProp_t`; the substituted `utils/helpers.h` prologue redefines `cudaGetDeviceProperties` to report compute capability 8.0 for the legacy binary only |
| `cudaDeviceReset` (via `FatalError`) | `utils/error_util.h:39` | shared overlay maps it to `hipDeviceReset` |
| `CudnnHandleDeleter`, `create_cudnn_handle` | `utils/helpers.h:69-86` | deleted from the substituted `utils/helpers.h`; the compatibility layer's `cudnn.h` defines both |
| `throw_if` in a reopened `namespace cudnn_frontend` | `utils/error_util.h:52-69` | substituted `utils/error_util.h` reopens `hipdnn_frontend::compatibility::cudnn_frontend` instead; the bodies are upstream's |
| CPU references | `cpu_references.h` | kept |

### 5.2 Test cases

Caption: `upstream:samples/legacy_samples/test_list.cpp`. Driver functions are in `conv_sample.cpp`
(C), `fusion_sample.cpp` (F), `fp8_sample.cpp` (P) or `norm_samples.cpp` (N).

Tiers (RFC 0024 Phase 9): each case runs in its own process and is judged against its manifest
entry. **RUN_CLEAN** must end `ran-clean`; **VACUOUS** must not crash or fail to run, and is reported
Skipped because it never reaches the compatibility layer; **XFAIL_RUN** must end with a
listed outcome and print that outcome's anchor. Outcomes below are for a gfx1151 Windows host with
the MIOpen and hipBLASLt providers and the 8.0 compute capability of §5.1. Every `crashed` case is
upstream undefined behaviour: with no applicable engine the compatibility layer returns an empty heuristics or plan
list with SUCCESS, as hipDNN does, and the sample reads element 0 of it. "Alignment 4" means the
graph's tensors use a `BYTE_ALIGNMENT` below 16, which leaves the graph with no engine
([Known divergences](../KNOWN_DIVERGENCES.md#tensors)). Against an ASAN build of hipDNN the
sanitizer runtime catches such a crash, reports it and exits 1; the probe still counts that run
as `crashed` because its report names a signal "on unknown address".

No legacy case executes a kernel on gfx1151: #1 and #32 never reach a device, and every other case
stops before `cudnnBackendExecute` or crashes in the sample.

| # | Test case (line) | Gate | Pattern | Data type | Driver and key APIs | Tier and expected outcome |
|---:|---|---|---|---|---|---|
| 1 | "Tensor creation comparison" :33 | — | raw backend tensor vs `TensorBuilder` | FLOAT | raw `cudnnBackendCreateDescriptor` / `SetAttribute` / `Finalize` / `DestroyDescriptor` (:68-86), `TensorBuilder` | XFAIL_RUN, `ran-with-assertion-failures`: the builder half runs clean; the compatibility layer has no raw descriptor C API, so the raw half compiles against the harness stub `legacy/overlay/cudnn.h` (§1.5), whose calls return `NOT_SUPPORTED`, and its first `REQUIRE` fails |
| 2 | "Use global(index) for execution" :92 | — | conv backward-filter | FLOAT + CPU ref | C `run_from_global_index`: `EngineBuilder.setGlobalEngineIdx(0)`, knobs, `EngineConfigBuilder`, plan, variant pack | XFAIL_RUN, `ran-with-assertion-failures`: alignment 4 (`conv_sample.cpp:179-227`) leaves zero engines, so engine index 0 is out of range |
| 3 | "Use heuristics for execution" :165 | — | conv forward | FLOAT + CPU ref | C `run_from_heuristics`: static `ExecutionPlanCache`, `EngineConfigGenerator`, `cudnnFindPlanAndCache<MEDIAN_OF_THREE>` | XFAIL_RUN, `ran-with-assertion-failures`: zero engines, so `cudnnFindPlanAndCache` throws because no plan ran |
| 4 | "Use DNN based heuristics for execution" :241 | — | conv forward | FLOAT | C `run_from_heuristics` (mode argument ignored) | XFAIL_RUN, `ran-with-assertion-failures`: as #3 |
| 5 | "Use fallback for execution" :317 | — | conv backward-data | FLOAT + CPU ref | C `run_with_external_config`: `get_heuristics_list<2>({"heuristics_instant","heuristics_fallback"})`, plan from a raw `ManagedOpaqueDescriptor` | XFAIL_RUN, `ran-with-assertion-failures`: zero configurations; the driver returns SUCCESS and only the numerics check fails |
| 6 | "ConvBiasAct sample" :393 | — | conv → add(z) → add(bias) → ReLU | FLOAT | C `run_conv_add_bias_activation`: 4 `OperationBuilder`s, `getEngineCount`, `get_heuristics_list<2>` | XFAIL_RUN, `ran-with-assertion-failures`: `ALPHA2` = 0.5 → `NOT_SUPPORTED` at operation build |
| 7 | "Use cudnnFindPlan for execution" :447 | — | conv forward | FLOAT + CPU ref | C `run_from_cudnn_find`: `cudnnFindPlan<MEDIAN_OF_THREE>` with predicate | XFAIL_RUN, `crashed`: zero plans, then the sample reads the front of the empty list |
| 8 | "ConvBiasAct sample with cudnnFindPlan" :522 | — | conv → add → add → ReLU | HALF | C `run_conv_add_bias_activation_with_cudnn_find` | XFAIL_RUN, `ran-with-assertion-failures`: as #6 |
| 9 | "Use cudnnGetPlan for execution" :576 | — | conv forward | FLOAT + CPU ref | C `run_from_cudnn_get`: `cudnnGetPlan`, max-workspace scan | XFAIL_RUN, `crashed`: as #7 |
| 10 | "ConvScaleBiasAddAct sample" :651 | — | conv → mul → add → add → leaky ReLU | HALF | F `run_conv_scale_bias_add_leaky_relu` | XFAIL_RUN, `crashed`: no engine for the 5-op fusion |
| 11 | "ConvScaleBiasAddAct sample_float" :711 | — | same | FLOAT | same | XFAIL_RUN, `crashed`: as #10 |
| 12 | "ConvBiasScaleAct sample" :771 | — | conv → add → mul → ReLU | HALF | F `run_conv_bias_scale_relu` | XFAIL_RUN, `crashed`: no engine for conv → add → mul → ReLU |
| 13 | "ConvBiasScaleActSerialization sample" :826 | — | same + plan serialization | HALF | F `run_serialization_conv_bias_scale_relu`: `getJsonRepresentation`, `loadFromJson` | XFAIL_RUN, `crashed`: no engine, so it crashes before serialization. With an engine, `loadFromJson` would still be `NOT_SUPPORTED`: no provider serializes plans |
| 14 | "ConvScaleBiasActGenIndexSelection sample" :881 | — | conv → mul → add → ReLU → GEN_INDEX → CMP_LT / CMP_GT → LOGICAL_OR → BINARY_SELECT | HALF, INT32, BOOLEAN | F `run_conv_scale_bias_relu_gen_index_selection`: `setAxis`, `settDesc` | XFAIL_RUN, `crashed`: no engine for the 9-op graph |
| 15 | "ConvScaleBiasAct_int8 sample" :954 | — | conv (int32 compute) → mul → add → ReLU | INT8 I/O | F `run_conv_scale_bias_relu_int8` | XFAIL_RUN, `crashed`: no int8 conv engine |
| 16 | "PoolScaleBiasAct_int8 sample" :1009 | — | resample fwd (avgpool) → mul → add → ReLU | INT8 I/O, FLOAT compute | F `run_pool_scale_bias_relu_int8`: `ResampleDescBuilder` | XFAIL_RUN, `crashed`: no int8 pool engine |
| 17 | "MatmulBiasAct sample" :1086 | — | matmul → add(bias) → GELU_APPROX_TANH_FWD | HALF | F `run_matmul_bias_gelu` | XFAIL_RUN, `crashed`: no matmul engine (hipBLASLt is not applicable on gfx115x Windows); `ran-clean` is also accepted where hipBLASLt matmul + bias + GELU applies |
| 18 | "MatmulBiasAct sample_float" :1130 | — | same | FLOAT | same | XFAIL_RUN, `crashed`: as #17 |
| 19 | "MatmulDGeluDBias sample" :1174 | — | matmul → GELU_APPROX_TANH_BWD → reduction ADD | HALF | F `run_matmul_dgelu_dbias` | XFAIL_RUN, `crashed`: no backward-GELU or dbias engine |
| 20 | "ConvDrelu sample" :1219 | — | conv → RELU_BWD | HALF | F `run_conv_drelu` | XFAIL_RUN, `crashed`: alignment 4 (`fusion_sample.cpp:1898-1931`) leaves zero engines |
| 21 | "DgradDrelu sample" :1285 | — | conv backward-data → RELU_BWD | HALF | F `run_dgrad_drelu` | XFAIL_RUN, `crashed`: alignment 4 (`fusion_sample.cpp:2062-2095`) leaves zero engines |
| 22 | "ConvColReduction sample" :1352 | — | conv → reduction ADD | HALF | F `run_conv_reduction` | XFAIL_RUN, `crashed`: no conv + reduction engine |
| 23 | "Use errata to block global(index) for execution" :1405 | — | conv backward-filter, engine index 20 | FLOAT | C `block_using_errata`: `setGlobalEngineIdx(20)`, `check_errata` ×3 (tag, tag + shape, wildcard) | XFAIL_RUN, `ran-with-assertion-failures`: engine index 20 is out of range (see note) |
| 24 | "DP4A execution with cudnnFindPlan" :1456 | — | conv forward, INT8x4 vectorized | INT8, INT32 compute | C `run_dp4a`: `setVectorCountAndDimension` | XFAIL_RUN, `ran-with-assertion-failures`: `CUDNN_DATA_INT8` with `VECTOR_COUNT` 4 (`conv_sample.cpp:1192-1193`) → `NOT_SUPPORTED` at `TensorBuilder::build()` |
| 25 | "IMMA execution with manual autotuning" :1514 | — | conv forward, INT8x32 | INT8, INT32 compute | C `run_imma`: `setReorderType(INT8x32)`, `filter` ×2, `cudnnReorderFilterAndBiasInt8x32`, `check_errata` | XFAIL_RUN, `ran-with-assertion-failures`: `CUDNN_DATA_INT8` with `VECTOR_COUNT` 32 (`conv_sample.cpp:1308-1309`) → `NOT_SUPPORTED` at `TensorBuilder::build()`; the reorder helper is `NOT_SUPPORTED` too |
| 26 | "Use Plan cache for rerunning the same convolution" :1572 | — | conv forward, twice | FLOAT | C `run_from_heuristics` ×2; second run hits `ExecutionPlanCache` | XFAIL_RUN, `ran-with-assertion-failures`: zero engines, so the first run throws and the cache check fails (see note) |
| 27 | "Scale Bias Conv BNGenstats" :1669 | — | mul → add → leaky ReLU → conv → GEN_STATS | HALF, FLOAT stats | F `run_bn_conv_gen_stat` | XFAIL_RUN, `ran-with-assertion-failures`: GEN_STATS → `NOT_SUPPORTED` |
| 28 | "Dual Scale Bias Act Relu" :1714 | — | (mul → add) ×2 → add → ReLU | HALF | F `run_dsbar` | XFAIL_RUN, `crashed`: no engine for the 6-op pointwise chain |
| 29 | "Dual Scale Bias Act Relu with CPU Reference" :1744 | — | same | FLOAT | same | XFAIL_RUN, `crashed`: as #28 |
| 30 | "Scale Bias Conv BNGenstats with CPU Reference" :1818 | — | as #27 | HALF, FLOAT stats | same; arch-gated (`is_ampere_arch` / `is_hopper_arch`) | XFAIL_RUN, `ran-with-assertion-failures`: GEN_STATS; compute capability 8.0 keeps the case from skipping |
| 31 | "BN Finalize" :1953 | — | BN_FINALIZE_STATISTICS (training) | FLOAT stats, DOUBLE, INT64 by-value scalars | F `run_bn_finalize` | XFAIL_RUN, `ran-with-assertion-failures`: BN finalize → `NOT_SUPPORTED` |
| 32 | "Tensor cloning" :2027 | — | `cloneFrom` + data type / virtual changes | FLOAT → HALF | `TensorBuilder().cloneFrom(...)` (2 sections) | RUN_CLEAN, `ran-clean`: no engine involved |
| 33 | "Max pooling idx tensor dump" :2154 | ≥ 8600 | resample fwd maxpool with index tensor | HALF, INT8 index | F `run_maxpool_with_idx` | XFAIL_RUN, `crashed`: hipDNN accepts the INT8 index, but no provider does |
| 34 | "Backward pooling" :2234 | ≥ 8600 | resample bwd avgpool and maxpool (2 sections) | HALF, INT8 index | F `run_backward_avgpool`, `run_backward_maxpool` | XFAIL_RUN, `crashed`: no engine for the INT8-index max-pool backward |
| 35 | "Conv two global scales" :2351 | ≥ 8300 | conv → mul → mul | HALF, FLOAT compute | F `run_conv_two_global_scales` | XFAIL_RUN, `ran-with-assertion-failures`: zero configurations, so the sample throws `NOT_SUPPORTED` |
| 36 | "Conv Scale" :2425 | ≥ 8600 | conv → mul(scale) | FP8_E4M3 | P `run_fp8_conv_scale`: deprecated `ConvDescBuilder` setters, `setAlpha`/`setBeta` | VACUOUS, `ran-clean`, reported Skipped: the sample's own pre-Hopper gate throws `ARCH_MISMATCH`, which its catch accepts; the compatibility layer is never reached |
| 37 | "Conv Descale Descale Amax Scale sample" :2482 | ≥ 8600 | conv → mul ×3 + reduction AMAX | FP8_E4M3 | P `run_fp8_conv_descale_descale_amax_scale` | VACUOUS: as #36 |
| 38 | "Scale transpose convert amax sample" :2549 | ≥ 8600 | mul → IDENTITY (transpose/convert) + AMAX | FP16 → FP8_E4M3 | P `run_tranpose_scale_convert_fp16_fp8_amax` | VACUOUS: as #36 |
| 39 | "Dgrad Descale Descale Amax Scale sample" :2596 | ≥ 8700 | conv backward-data → mul ×3 + AMAX | FP8_E4M3 | P `run_fp8_dgrad_descale_descale_amax_scale` | VACUOUS, reported Skipped: the sample skips before Hopper |
| 40 | "BN BWD Weights sample" :2669 | ≥ 90800 | pointwise + RELU_BWD → conv backward-data → BN_BWD_WEIGHTS | HALF, FLOAT stats | F `run_bn_bwd_weight`: `setEqScalesAndBias` | XFAIL_RUN, `ran-with-assertion-failures`: BN backward weights → `NOT_SUPPORTED` |
| 41 | "Batch normalization" :2744 | ≥ 8800 | NORM_FORWARD / NORM_BACKWARD batch norm with 2 peer-stat tensors (2 sections) | HALF, FLOAT stats | N `run_batch_norm_forward`, `execute_batch_norm_forward`, `run_batch_norm_backward`; caches copyable plans by feature vector | XFAIL_RUN, `ran-with-assertion-failures`: peer statistics → `NOT_SUPPORTED` |

Tally: 1 RUN_CLEAN, 4 VACUOUS, 36 XFAIL_RUN (17 `ran-with-assertion-failures`, 19 `crashed`).

Note on #23 and #26: plan-cache and errata cases would be natural RUN_CLEAN candidates, but both build
their graph with `create_common_descriptors` (alignment 4), which has no engine, and #23 also needs
NVIDIA engine 20. With engines, #26's second run would execute the cached plan on a new handle, which the compatibility layer
passes to hipDNN unchecked (the `cudnnBackendExecute` handle row of
[Known divergences](../KNOWN_DIVERGENCES.md#engines-plans-and-execution)). A RUN_CLEAN errata or
plan-cache check would need a 16-byte-aligned variant, which the upstream corpus does not have.

Filter predicates the samples use: `isNonDeterministic`, `isReducedPrecisionReduction`,
`isDownConvertingInputs` (`hasNumericalNote<>`, `conv_sample.cpp:30-47`); `allowAll`
(`conv_sample.cpp:50`); `isRuntimeCompilation` (`hasBehaviorNote<>`, `fusion_sample.cpp:35-37`).

### 5.3 Coverage

| Area | Exercised |
|---|---|
| Ops | conv fwd / bwd-data / bwd-filter; pointwise (ADD, MUL, SUB, RELU_FWD/BWD, GELU / GELU_APPROX_TANH FWD/BWD, GEN_INDEX, CMP_LT/GT, LOGICAL_OR, BINARY_SELECT, IDENTITY); matmul; reduction (ADD, AMAX); GEN_STATS; BN_FINALIZE; BN_BWD_WEIGHTS; NORM_FWD/BWD (batch); RESAMPLE_FWD/BWD |
| Not exercised | RNG, RESHAPE, PAGED_CACHE_LOAD |
| Infrastructure | `EngineBuilder` and knobs, `EngineConfigBuilder`, heuristics, fallback list, `get_heuristics_list`, `filter`, notes, `EngineConfigGenerator` with get/find plan, `ExecutionPlanCache`, errata, plan JSON round trip, INT8x32 reorder, `cloneFrom`, by-value tensors, peer stats |
| Data types | FLOAT, HALF, INT8 (incl. x4 / x32), INT32, INT64, DOUBLE, BOOLEAN, FP8_E4M3 |

---

## 6. Version gates in the v0.x headers

The compatibility layer claims `CUDNN_VERSION` **92200**
(`projects/hipdnn/frontend/include/hipdnn_compatibility/cudnn/cudnn_runtime_version.h:19-22`), so
every `>=` gate at or below 92200 compiles in. The few `<` gates and the gates above 92200 compile
out; the right-hand column states the effect.

Caption directory: `upstream:include/`.

| Gate | Controls | Location | At 92200 |
|---|---|---|---|
| ≥ 8300 && < 8600 | heuristics mode B → INSTANT retry | `cudnn_frontend_Heuristics.h:420,427` | compiled out |
| ≥ 8600 | resample backward op | `cudnn_frontend_Operation.h:1471` | in |
| ≥ 8700 | matmul M/N/K override | `cudnn_frontend_Operation.h:379` | in |
| ≥ 8700 | resample backward X/Y | `cudnn_frontend_Operation.h:1488` | in |
| ≥ 8700 | RNG op | `cudnn_frontend_Operation.h:1606` | in |
| ≥ 8700 | reshape op | `cudnn_frontend_Operation.h:1765` | in |
| ≥ 8700 | `RngDesc` | `cudnn_frontend_Rng.h:57,148,215` | in |
| ≥ 8800 | RNG seed tensor, offset descriptor | `cudnn_frontend_Operation.h:1622,1665` | in |
| ≥ 8900 | tensor ragged offset | `cudnn_frontend_Tensor.h:479` | in |
| ≥ 8900 | matmul padding value | `cudnn_frontend_MatMulDesc.h:152` | in |
| ≥ 8905 | heuristics SM count | `cudnn_frontend_Heuristics.h:252` | in |
| ≥ 90400 | operation-graph dynamic shape | `cudnn_frontend_OperationGraph.h:292` | in; `true` → `NOT_SUPPORTED` at `OperationGraphBuilder::build()` |
| ≥ 90400 | plan kernel cache | `cudnn_frontend_ExecutionPlan.h:411` | in |
| < 90500 | paged-cache-load → `NOT_SUPPORTED` in the builder | `cudnn_frontend_Operation.h:1701` | compiled out: `OperationBuilder::build()` runs upstream's slot checks, then returns `NOT_SUPPORTED` |
| < 90800 | operation graph requires a handle | `cudnn_frontend_OperationGraph.h:241` | compiled out, but `OperationGraphBuilder::build()` still returns `BAD_PARAM` without a handle (§1.3) |
| ≥ 90800 | heuristics device properties | `cudnn_frontend_Heuristics.h:236` | in |
| ≥ 91100 | reduction determinism | `cudnn_frontend_ReductionDesc.h:189` | in |
| ≥ 92100 | operation-graph override shape | `cudnn_frontend_OperationGraph.h:313` | in; `true` → `NOT_SUPPORTED` at `OperationGraphBuilder::build()` |
| ≥ 92200 | tensor constant value | `cudnn_frontend_Tensor.h:528` | in |
| ≥ 92200 | reshape-mode setter and attribute | `cudnn_frontend_Operation.h:1795,2594` | in |

`cudnn_frontend_utils.h` adds 66 enum-mapping gates (:262-2504) on 8600, 8700, 8800, 8900, 8906,
90100, 90500, 90700, 90900, 91100, 91400, 91500 and 92200, five of them `≥ 92200 && < 99900` (:1704,
:1712, :1720, :2173, :2178). All compile in except one dead `#elif CUDNN_VERSION >= 8700` (:2038),
whose `≥ 8800` branch (:2024) is taken.

`cudnn_frontend_shim.h` gates; the port keeps only the last-error call:

| Gate | Controls | Location | At 92200 |
|---|---|---|---|
| ≥ 90000 | `cudnnGetLastErrorString` | `:646` | in |
| ≥ 90500 | CUDA-graph populate / update | `:609`, `:626` | in, but dropped from the port |
| ≥ 92200 | causal conv1d wrapper | `:430` | in, but dropped from the port |
| ≥ 92300 && < 99900 | workspace-size query | `:588` | compiled out; dropped from the port |

Legacy-sample gates (`upstream:samples/legacy_samples/test_list.cpp`) are ≥ 8300, 8600, 8700, 8800
and 90800 around test cases (§5.2), plus in-body `≥ 8301` gates at :1781 and :1880; all compile in.
PyTorch's errata ranges are evaluated against the same 92200 (§4.5).

### Runtime version checks

Upstream also branches at run time on `detail::get_backend_version()`. In the compatibility layer it returns the
claimed `CUDNN_VERSION`, 92200 (`detail::get_backend_version` in
`projects/hipdnn/frontend/include/hipdnn_compatibility/cudnn/detail/frontend_types.h`), as does
`cudnnGetVersion()`.

| Check | Location (`upstream:include/`) | At 92200 |
|---|---|---|
| `== 8500` (cuDNN 8.5 norm shape restriction in `validate_norm_op`) | `cudnn_frontend_Operation.h:2152` | false; the compatibility layer omits the check |
| `< 91100` (reject `IS_DETERMINISTIC` on old backends) | `cudnn_frontend_ReductionDesc.h:193` | false |
| `>= 8800` / `>= 8700` (F16x16 reordering) | `cudnn_frontend_utils.h:2026-2029` | not compiled: inside `NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING`, which the compatibility layer ignores; the static branch (:2036) applies |
| `MINIMUM_VERSION > get_backend_version()` (`NV_CUDNN_FE_DYNAMIC_CHECK_*`) | `cudnn_frontend_shim.h:154`, `:164` | not compiled: dynamic loading only |
| `>= 90000` (fetch the last error string) | `cudnn_frontend_shim.h:645` | true |
| major = version / 1000, minor = (version / 100) % 10; cuDNN ≤ 8.2 table when major ≥ 8 and minor ≤ 2 | `cudnn_frontend_EngineFallbackList.h:32-37` | decodes 92200 as major 92, minor 2, so `get_fallback_engine_list` returns its hard-coded cuDNN 8.0-8.2 engine numbers (for example `iota(50)` for conv forward, :43-44). **Meaningless under the compatibility layer.** The function is `[[maybe_unused]] static` and is called by nothing in upstream `include/`, the legacy samples, PyTorch or XLA; `EngineFallbackListBuilder_v8::build()` uses FALLBACK heuristics instead (`cudnn_frontend_EngineFallbackList.h:160-165`) |
