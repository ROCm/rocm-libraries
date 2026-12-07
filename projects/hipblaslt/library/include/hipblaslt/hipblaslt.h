/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

/** \file
 *  \brief hipblaslt.h provides general matrix-matrix operations with
 *  flexible API to let user set attributes for solution selection.
 */

/*! \defgroup types_module Data types
 *
 *
 *  \defgroup library_module Library management functions
 *  Provides the library handle
 *
 *  \defgroup aux_module Auxilary functions
 *  Initializes hipBLASLt for the current HIP device
 */

#pragma once

#include "hipblaslt/hipblaslt-export.h"
#include "hipblaslt/hipblaslt-opt-in-features.h"
#include "hipblaslt/hipblaslt-version.h"
#ifndef LEGACY_HIPBLAS_DIRECT
#include <hipblas-common/hipblas-common.h>
#else
#include <hipblas/hipblas.h>
#endif

/*! \brief 1 if hipblas-common provides the emulation types, 0 otherwise.
 *
 *  hipblas-common 1.5.0 added ``HIPBLAS_COMPUTE_{64F,32F}_EMULATED_FIXEDPOINT`` and
 *  ``hipblasEmulationStrategy_t``. Earlier releases do not define ``HIPBLAS_COMMON_VERSION``.
 *  Without them, fixed-point emulation is still available: enable it through the environment
 *  variables, or pass the strategy attribute as a plain ``int32_t``. */
#ifndef HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES
#if defined(HIPBLAS_COMMON_VERSION) && HIPBLAS_COMMON_VERSION >= 10500
#define HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES 1
#else
#define HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES 0
#endif
#endif

#ifdef __cplusplus
#include <memory>
#include <vector>
#endif

#include <hip/hip_bfloat16.h>
#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_version.h>

#if defined(__HIP_PLATFORM_AMD__)
#include "hipblaslt-types.h"
#endif

/* Opaque structures holding information */
// clang-format off

#ifdef __cplusplus
#define HIPBLASLT_DATATYPE_INVALID static_cast<hipDataType>(255)
// TODO: Replace static_cast<hipblasComputeType_t>(0) with the appropriate value since 0 represents f16_r
#define HIPBLASLT_COMPUTE_TYPE_INVALID static_cast<hipblasComputeType_t>(0)
#define HIPBLASLT_OPERATION_INVALID static_cast<hipblasOperation_t>(0)
#define ROCBLASLT_COMPUTE_TYPE_INVALID static_cast<rocblaslt_compute_type>(255)
#else
#define HIPBLASLT_DATATYPE_INVALID ((hipDataType)255)
#define HIPBLASLT_COMPUTE_TYPE_INVALID ((hipblasComputeType_t)0)
#define HIPBLASLT_OPERATION_INVALID ((hipblasOperation_t)0)
#define ROCBLASLT_COMPUTE_TYPE_INVALID ((rocblaslt_compute_type)255)
#endif

// C has no expression form of static_assert. Leaving these removed names
// undefined in C still makes any use fail to compile.
#ifdef __cplusplus
#define HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER_VEC_EXT \
    static_assert(false, "HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER_VEC_EXT is deprecated and not supported. Please set HIPBLASLT_MATMUL_DESC_A_SCALE_MODE as HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F instead.")
#define HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER_VEC_EXT \
    static_assert(false, "HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER_VEC_EXT is deprecated and not supported. Please set HIPBLASLT_MATMUL_DESC_B_SCALE_MODE as HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F instead.")
#endif

/*! \ingroup types_module
 *  \brief Attributes of a ``hipblasLtEmulationDesc_t`` descriptor.
 *
 *  \note The strategy attribute takes ``hipblasEmulationStrategy_t`` (defined in
 *  ``hipblas-common``, counterpart of ``cublasEmulationStrategy_t``). The special-values
 *  attribute takes an ``int32_t`` bitmask (bit 0 = Inf, bit 1 = NaN) with the same values as
 *  CUDA's ``cudaEmulationSpecialValuesSupport``; a matching ``hipEmulationSpecialValuesSupport_t``
 *  type is planned for the HIP headers.
 *
 *  \details
 *  Used with ``hipblasLtEmulationDescSetAttribute`` and
 *  ``hipblasLtEmulationDescGetAttribute`` to configure per-matmul
 *  FP64/FP32 emulation settings.  Attach the descriptor to a matmul
 *  descriptor via ``HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR``; detach (set
 *  to NULL) to fall back to env-var / built-in defaults.  Attaching it does
 *  not enable emulation: emulation is requested by the compute type
 *  (``HIPBLAS_COMPUTE_{64F,32F}_EMULATED_FIXEDPOINT``) or, for plain
 *  ``HIPBLAS_COMPUTE_{64F,32F}``, by setting the environment variable
 *  ``HIPBLAS_EMULATE_{DOUBLE,SINGLE}_PRECISION=1``.
 */
typedef enum {
    HIPBLASLT_EMULATION_DESC_STRATEGY                              = 0, /**<Emulation strategy. Data type: ``int32_t`` (``hipblasEmulationStrategy_t``). ``DEFAULT`` (0) = use process-wide env-var default (PERFORMANT unless overridden); ``PERFORMANT`` (1) = only when predicted faster; ``EAGER`` (2) = always emulate. Default: ``DEFAULT``. */
    HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT                = 1, /**<Inf/NaN detection support level. Data type: ``int32_t`` bitmask (bit 0 = Inf, bit 1 = NaN; values match ``cudaEmulationSpecialValuesSupport``). ``0`` = skip detection; ``1`` = Inf; ``2`` = NaN; ``3`` = both; ``0xFFFF`` (default) = use the ``HIPBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK`` env var (both Inf and NaN unless overridden). */
    HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL           = 2, /**<Not used at the moment: the value is stored and returned by ``hipblasLtEmulationDescGetAttribute``, but has no effect. Data type: ``int32_t``. Default: ``0``. */
    HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT     = 3, /**<ADP precision target in mantissa bits. Data type: ``int32_t``. ``1``..``52`` for FP64 (``1``..``23`` for FP32; larger values are clamped to ``23`` for an FP32 matmul); ``0`` = inherit from env var (default). Only affects ADP mode. */
    HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET        = 4, /**<Not used at the moment: the value is stored and returned by ``hipblasLtEmulationDescGetAttribute``, but has no effect. Data type: ``int32_t``. Default: ``0``. */
    HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER = 5, /**<Not used at the moment: the pointer is stored as-is (never dereferenced) and returned by ``hipblasLtEmulationDescGetAttribute``, but has no effect. Data type: ``int32_t*``. Default: ``NULL``. */
} hipblasLtEmulationDescAttributes_t;


/*! \ingroup types_module
 *  \brief Specifies the enumeration type to set the postprocessing options for the epilogue.
 */
typedef enum {
  HIPBLASLT_EPILOGUE_DEFAULT = 1,                 /**<No special postprocessing. Scale and quantize the results if necessary.*/
  HIPBLASLT_EPILOGUE_RELU = 2,                    /**<Apply ReLU pointwise transform to the results (``x:=max(x, 0)``)*/
  HIPBLASLT_EPILOGUE_BIAS = 4,                    /**<Apply bias from the bias vector, and broadcast to all columns if HIPBLAST_MATMUL_DESC_BIAS_BATCH_STRIDE = 0. The bias vector length must match the number of rows in matrix D, and it must be packed (so the stride between vector elements is one). The bias vector is broadcast to all columns if HIPBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE is 0 and added before applying the final postprocessing.*/
  HIPBLASLT_EPILOGUE_RELU_BIAS = 6,               /**<Apply bias and then ReLU transform.*/
  HIPBLASLT_EPILOGUE_GELU = 32,                   /**<Apply GELU pointwise transform to the results (``x:=GELU(x)``).*/
  HIPBLASLT_EPILOGUE_GELU_BIAS = 36,              /**<Apply Bias and then GELU transform.*/
  HIPBLASLT_EPILOGUE_RELU_AUX = 130,              /**<Output GEMM results before applying RELU transform.*/
  HIPBLASLT_EPILOGUE_RELU_AUX_BIAS = 134,         /**<Output GEMM results after applying bias but before applying RELU transform.*/
  HIPBLASLT_EPILOGUE_DRELU = 136,      
  HIPBLASLT_EPILOGUE_DRELU_BGRAD = 152,           /**<Apply gradient RELU transform and bias gradient to the results. Requires additional auxiliary input. */           /**<Apply gradient RELU transform. Requires additional auxiliary input. */
  HIPBLASLT_EPILOGUE_GELU_AUX = 160,              /**<Output GEMM results before applying GELU transform.*/
  HIPBLASLT_EPILOGUE_GELU_AUX_BIAS = 164,         /**<Output GEMM results after applying bias but before applying GELU transform.*/
  HIPBLASLT_EPILOGUE_DGELU = 192,                 /**<Apply gradient GELU transform. Requires additional auxiliary input. */
  HIPBLASLT_EPILOGUE_DGELU_BGRAD = 208,           /**<Apply gradient GELU transform and bias gradient to the results. Requires additional auxiliary input. */
  HIPBLASLT_EPILOGUE_BGRADA = 256,                /**<Apply bias gradient to A and output GEMM result. */
  HIPBLASLT_EPILOGUE_BGRADB = 512,                /**<Apply bias gradient to B and output GEMM result. */
  HIPBLASLT_EPILOGUE_SIGMOID = 1024,              /**<Apply sigmoid activation function pointwise. */
  HIPBLASLT_EPILOGUE_SWISH_EXT = 65536,           /**<Apply Swish pointwise transform to the results (``x:=Swish(x, 1)``).*/
  HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT = 65540,      /**<Apply Bias and then Swish transform.*/
  HIPBLASLT_EPILOGUE_SWISH_AUX_EXT = 65664,       /**<Output GEMM results before applying Swish transform.*/
  HIPBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT = 65668,  /**<Output GEMM results after applying bias but before applying Swish transform.*/
  HIPBLASLT_EPILOGUE_CLAMP_EXT = 131072,          /**<Apply pointwise clamp to the results (``x:=max(alpha, min(x, beta))``).*/
  HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT = 131076,     /**<Apply Bias and then clamp.*/
  HIPBLASLT_EPILOGUE_CLAMP_AUX_EXT = 131200,      /**<Output GEMM results before applying clamp transform.*/
  HIPBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT = 131204, /**<Output GEMM results after applying bias but before applying clamp transform.*/
} hipblasLtEpilogue_t;

#if HIPBLASLT_HAS_GEMM_A2A_FUSION
/*! \ingroup types_module
 *  \brief Stages that can be selected on a fused epilogue descriptor.
 *
 *  \details
 *  Unlike the flat ``hipblasLtEpilogue_t`` enum, these values name epilogue stages that are
 *  accumulated into a ``hipblasLtFusionDescriptor_t`` via ``hipblasLtFusionAddEpilogue``
 *  and attached to a matmul descriptor through ``HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE``.
 *
 *  The fused epilogue API offers several families, each with its own composition rule. Values
 *  ``0``-``6`` are reserved for the chainable family (residual add, RMSNorm, partial RMSNorm
 *  stats, RMSNorm scale-apply, AMax, requant) and for the gated linear units, which compose
 *  by their own rules. All-to-all is the collective family: a single stage that does not
 *  compose with any other, so adding a companion stage is rejected at ``Add`` time.
 *
 *  Epilogue stages stay below ``64``; values from ``64`` belong to
 *  ``hipblasLtFuseablePrologue_t``.
 */
typedef enum {
  HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX = 7, /**<Collective family: redistribute a leading run of D's free-0 (feature) positions across the ranks of the registered device communicator, from the GEMM's own store path. Single stage; not chainable. The ``PREFIX`` suffix names the dispatch criterion - the exported region is the positional run ``[0, AM)`` given by ``HIPBLASLT_FUSION_A2A_EXTENT``.*/
} hipblasLtFuseableEpilogue_t;

/*! \ingroup types_module
 *  \brief Stages that can be selected on a fused prologue.
 *
 *  \details
 *  A prologue stage acts on an operand before the main loop. Its stages are accumulated into a
 *  ``hipblasLtFusionDescriptor_t`` via ``hipblasLtFusionAddPrologue`` and attached to a
 *  matmul descriptor through ``HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE``; the descriptor type, its
 *  attributes, and ``hipblasLtFusionSetAttribute`` are shared with the fused epilogue. A
 *  descriptor holds the stages of one side only. All-to-all is a single stage that does not
 *  compose with any other.
 *
 *  Prologue stages start at ``64``, disjoint from ``hipblasLtFuseableEpilogue_t``.
 */
typedef enum {
  HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX = 64, /**<Collective: before the main loop, gather a leading run ``[0, AK)`` of B's K positions from the ranks of the registered device communicator, so that rank ``r`` multiplies A by the K run assembled from block ``r`` of every rank's B; see ``HIPBLASLT_FUSION_A2A_PEER_B_PTRS`` for the layout. ``AK`` is K in this release. Single stage; not chainable.*/
} hipblasLtFuseablePrologue_t;

/*! \ingroup types_module
 *  \brief Attributes settable on a fusion descriptor.
 *
 *  \details
 *  Values ``0``-``11`` are reserved for the chainable family's attributes.
 */
typedef enum {
  HIPBLASLT_FUSION_A2A_SDMA_QUEUES = 12, /**<Required by a solution using the SDMA transport. Host array of ``world`` ``hipblasLtSdmaQueue_t`` entries; entry ``j`` is this device's copy-engine queue targeting rank ``j``, with ``j == rank`` the loopback queue. On gfx942 and gfx950 every other queue must be on an even xGMI SDMA engine in 2..14. On a prologue the entry ``j == rank`` is not used and may be all null, and without this attribute ``hipblasLtMatmulAlgoGetHeuristic`` returns no algorithm. The library copies the entries and never interprets the addresses, so the caller's array need not outlive the call - but the queues themselves must outlive the launch group. Data type: ``const hipblasLtSdmaQueue_t*``.*/
  HIPBLASLT_FUSION_A2A_RECV_PTRS = 13, /**<Required on an epilogue; not used on a prologue. Host array of ``world`` pointers in rank order; entry ``j`` is the address, in this process, of rank ``j``'s receive buffer. The buffer holds ``world * N * (AM / world)`` elements of D's type, laid out ``[source, token, feature]`` with feature contiguous and the unpadded ``N`` as the source stride. Data type: ``void* const*``.*/
  HIPBLASLT_FUSION_A2A_EXTENT = 14, /**<Required on an epilogue; optional on a prologue. ``AM``, the number of leading free-0 (feature) positions of D that are redistributed; the per-rank shard is ``AM / world``. Must be positive and divide by ``world``. This participates in solution selection, so it has the same standing as M, N, and K: setting it after ``hipblasLtMatmulAlgoGetHeuristic`` invalidates the returned algo. On a prologue it is ``AK``, the number of leading K positions gathered, defaulting to K; it must equal K in this release. Data type: ``int64_t``.*/
  HIPBLASLT_FUSION_A2A_COMPLETION_MODE = 15, /**<Optional. How receive completion is established. ``HIPBLASLT_A2A_COMPLETION_IN_KERNEL_FULL`` is the only accepted value in this release, and the default. Data type: ``hipblasLtA2ACompletionMode_t``.*/
  HIPBLASLT_FUSION_COMM_CHANNEL = 16, /**<Optional, default ``0``. Which of the communicator's ``nChannels`` flag channels this operation uses. Concurrent operations need distinct channels and disjoint queue sets; those on different streams additionally need separate handles, since a ``hipblasLtHandle_t`` is not safe for concurrent use across multiple HIP streams. Reuse requires every rank's previous operation on the channel to have retired, which a stream sync does not establish; recv buffers carry the same requirement. Epilogue and prologue operations share the channels, so the reuse rule applies across both. Every rank of one launch group must pass the same channel, which the library cannot verify. Data type: ``uint32_t``.*/
  HIPBLASLT_FUSION_A2A_PEER_B_PTRS = 17, /**<Required on a prologue. Host array of ``world`` pointers in rank order; entry ``j`` is the address, in this process, of rank ``j``'s B. The entry ``j == rank`` is not used and may be null; this rank's B is the one passed to ``hipblasLtMatmul``, and it must be the allocation every peer holds as its entry ``rank``, which the library does not check. Each rank's B holds ``world * N * (K / world)`` elements of B's type laid out ``[destination, token, k]`` with k contiguous; block ``d`` is the part rank ``d`` consumes. The B layout passed to the matmul is nominal (``K x N``, column-major, ``ldb == K``) and does not describe this memory. This is the layout of an epilogue's receive buffer with ``AM == K``, so B can be allocated and IPC-mapped the same way. Every rank's B must be written and visible to its peers before any rank launches, which the library does not establish: for example, each rank synchronizes the stream that writes its B and then joins a host barrier. Once this rank's stream is synchronized after the call, its B may be overwritten. Data type: ``void* const*``.*/
  HIPBLASLT_FUSION_A2A_GATHER_BUFFER = 18, /**<Required on a prologue. Device buffer of at least ``N * K`` elements of B's type that receives the blocks gathered from the other ranks. Its base must be 128-byte aligned and it must not overlap A, B, C, or D. Its contents after the call are undefined. Data type: ``void*``.*/
} hipblasLtFusionAttribute_t;

/*! \ingroup types_module
 *  \brief How a fused all-to-all establishes receive completion.
 */
typedef enum {
  HIPBLASLT_A2A_COMPLETION_IN_KERNEL_FULL = 3, /**<The kernel does not retire until this rank's receive buffer is fully populated and this rank's engines have finished reading \p D, so ordinary stream semantics cover the collective: once this rank's stream is synchronized the receive buffer is safe to read and \p D is safe to overwrite. On a prologue, the kernel does not retire until every peer's engines have finished reading this rank's \p B, so once this rank's stream is synchronized \p B is safe to overwrite; every rank of the launch group must launch the call.*/

  /* Value 0 is reserved for a deferred mode, in which the kernel retires before
     inbound data lands. It ships together with the primitive a caller would wait
     on, not before it. */
} hipblasLtA2ACompletionMode_t;

/*! \ingroup types_module
 *  \brief One caller-created copy-engine (SDMA) queue, as four addresses.
 *
 *  \details
 *  Creating a copy-engine queue means allocating its ring and creating the queue against a
 *  topology node and engine, all of which goes through the kernel-mode thunk. Leaving that to
 *  the caller is what keeps the thunk out of hipBLASLt's build: the caller reads these four
 *  values out of the queue it created, and the library stores them and hands them to the kernel
 *  without interpreting any of them.
 */
typedef struct {
  void* queueBuf; /**<Copy-engine ring base.*/
  void* rptr;     /**<Hardware read pointer.*/
  void* wptr;     /**<Hardware write pointer.*/
  void* doorbell; /**<Doorbell.*/
} hipblasLtSdmaQueue_t;

/*! \ingroup types_module
 *  \brief Opaque handle representing a fused epilogue or prologue.
 *
 *  \details
 *  Use the following functions to manipulate this handle:
 *
 *  \ref hipblasLtFusionCreate(): To create one instance of the handle.
 *
 *  \ref hipblasLtFusionAddEpilogue(): To select a fused epilogue stage.
 *
 *  \ref hipblasLtFusionAddPrologue(): To select a fused prologue stage.
 *
 *  \ref hipblasLtFusionSetAttribute(): To configure that stage's parameters.
 *
 *  \ref hipblasLtFusionDestroy(): To destroy a previously created handle and release
 *  the resources.
 *
 *  The side the descriptor is attached to, ``HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE`` or
 *  ``HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE``, must match the side its stages were added to.
 *
 *  Every rank of one launch group passes the same matmul problem, algo, and descriptor
 *  attributes; only the per-rank array entries differ. The library cannot verify this.
 */
typedef struct hipblasLtFusionDescriptor* hipblasLtFusionDescriptor_t;

/*! \ingroup types_module
 *  \brief Largest world size a device communicator supports.
 *
 *  \details
 *  An implementation limit rather than an API one: the kernel's per-peer state is a fixed-size
 *  array and the drain wait's lane mask also bounds it.
 */
#define HIPBLASLT_DEVICE_COMM_MAX_WORLD 8

/*! \ingroup types_module
 *  \brief Alignment, in bytes, every flag region passed to ``hipblasLtSetDeviceComm`` must have.
 */
#define HIPBLASLT_DEVICE_COMM_FLAG_ALIGNMENT 64
#endif

/*! \ingroup types_module
 *  \brief Opaque descriptor for per-matmul FP64/FP32 emulation settings.
 *
 *  \details
 *  Use the following functions to manipulate this handle:
 *
 *  \ref hipblasLtEmulationDescCreate(): To create one instance.
 *
 *  \ref hipblasLtEmulationDescSetAttribute(): To configure emulation settings.
 *
 *  \ref hipblasLtEmulationDescGetAttribute(): To query emulation settings.
 *
 *  \ref hipblasLtEmulationDescDestroy(): To destroy a previously created handle.
 *
 *  Attach the descriptor to a matmul descriptor via
 *  \c HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR.  The descriptor is non-owning:
 *  it must remain valid for the lifetime of any matmul descriptor that
 *  references it.
 */
typedef struct hipblasLtEmulationDescriptor* hipblasLtEmulationDesc_t;

/*! \ingroup types_module
 *  \brief Specify the batch mode of the matrices.
 */

typedef enum {
	HIPBLASLT_BATCH_MODE_STRIDED = 0,
	HIPBLASLT_BATCH_MODE_POINTER_ARRAY = 1,
	HIPBLASLT_BATCH_MODE_GROUPED = 2, /**<Grouped GEMM: each group has its own shape. Set only by ``hipblasLtGroupedMatrixLayoutCreate``. */
} hipblasLtBatchMode_t;

/*! \ingroup types_module
 *  \brief Specifies the attributes that define the details of the matrix.
 *
 *  \details
 *  Size limit: the rows, columns, leading dimension, and batch stride are set as 64-bit
 *  values, but the GPU kernels receive them as 32-bit unsigned integers. The library refuses
 *  a matmul when M, N, K, the leading dimension of A, B, C, or D, or (for a batch count above
 *  1) the batch stride of A, B, C, or D is 2^32 (4294967296) elements or more. With a batch
 *  count of 1 the batch stride is not used, so it is not checked. For a refused problem,
 *  ``hipblasLtMatmulAlgoGetHeuristic`` returns ``HIPBLAS_STATUS_SUCCESS`` with
 *  ``returnAlgoCount`` set to 0, and ``hipblasLtMatmul`` returns
 *  ``HIPBLAS_STATUS_INTERNAL_ERROR``. With error logging on (``HIPBLASLT_LOG_LEVEL=1`` or
 *  higher), the log says that sizes, leading dimensions and batch strides of 2^32 elements or
 *  more are not supported. The ``hipblaslt_ext`` ``Gemm`` and ``GroupedGemm`` ``setProblem``
 *  functions return ``HIPBLAS_STATUS_INTERNAL_ERROR`` for the same problems. Grouped layouts
 *  (``HIPBLASLT_BATCH_MODE_GROUPED``) have the same 32-bit limit, but the library does not
 *  check all of it; see ``hipblasLtGroupedMatrixLayoutCreate``.
 */

typedef enum {
  HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 0,         /**<Number of batches of this matrix. Default value is 1. Data type: ``int32_t``. */
  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 1, /**<Stride (in elements) to the next matrix for the strided batch operation. With a batch count above 1, a stride of 2^32 elements or more is refused; see ``hipblasLtMatrixLayoutAttribute_t``. Default value is 0. Data type: ``int64_t``. */
  /** Data type. See ``hipDataType``.
   *
   * ``uint32_t``
   */
  HIPBLASLT_MATRIX_LAYOUT_TYPE = 2,

  /** Memory order of the data. See ``hipblasLtOrder_t``.
   *
   * ``hipblasLtMatmul`` and ``hipblasLtMatmulAlgoGetHeuristic`` accept ``HIPBLASLT_ORDER_ROW`` for A
   * and B; see ``hipblasLtOrder_t`` for the limits. The ``hipblaslt_ext`` ``Gemm`` and
   * ``GroupedGemm`` APIs return ``HIPBLAS_STATUS_NOT_SUPPORTED`` when any of A, B, C, or D uses
   * ``HIPBLASLT_ORDER_ROW``. Swizzled orders apply to A and B only: those APIs,
   * ``hipblasLtMatmul``, and ``hipblasLtMatmulAlgoGetHeuristic`` return
   * ``HIPBLAS_STATUS_NOT_SUPPORTED`` when C or D uses any order other than ``HIPBLASLT_ORDER_COL``.
   * Grouped layouts (``HIPBLASLT_BATCH_MODE_GROUPED``) accept only
   * ``HIPBLASLT_ORDER_COL`` and return ``HIPBLAS_STATUS_INVALID_VALUE`` for any other order.
   *
   * ``int32_t``, default: ``HIPBLASLT_ORDER_COL``.
   */
  HIPBLASLT_MATRIX_LAYOUT_ORDER = 3,

  /** Number of rows.
   *
   * Typically only values that can be expressed as ``int32_t`` are supported. A matmul
   * with 2^32 rows or more is refused; see ``hipblasLtMatrixLayoutAttribute_t``.
   *
   * ``uint64_t``
   */
  HIPBLASLT_MATRIX_LAYOUT_ROWS = 4,

  /** Number of columns.
   *
   * Typically only values that can be expressed as ``int32_t`` are supported. A matmul
   * with 2^32 columns or more is refused; see ``hipblasLtMatrixLayoutAttribute_t``.
   *
   * ``uint64_t``
   */
  HIPBLASLT_MATRIX_LAYOUT_COLS = 5,

  /** Matrix leading dimension.
   *
   * For ``HIPBLASLT_ORDER_COL``, this is the stride (in elements) of the matrix column. For more details and documentation for
   * other memory orders, see the documentation for ``hipblasLtOrder_t`` values.
   *
   * Currently only non-negative values are supported. The value must be large enough so that matrix memory locations are not
   * overlapping (that is, greater or equal to ``HIPBLASLT_MATRIX_LAYOUT_ROWS`` in the case of ``HIPBLASLT_ORDER_COL``).
   * A matmul with a leading dimension of 2^32 elements or more is refused; see
   * ``hipblasLtMatrixLayoutAttribute_t``.
   *
   * ``int64_t``
   */
  HIPBLASLT_MATRIX_LAYOUT_LD = 6,

  /** Matrix Batch Mode.
   * Batched GEMM can be either:
   * 1. Strided Batch: Single contiguous memory allocation and stride between matrices in
   * the batch is specified in terms of number of elements.
   * 2. General Batched: This uses pointer array with each pointer storing the base address
   * of the matrices in the batch.
   * See hipblasLtBatchMode_t. Other values are rejected with ``HIPBLAS_STATUS_INVALID_VALUE``.
   * ``HIPBLASLT_BATCH_MODE_GROUPED`` is set only by ``hipblasLtGroupedMatrixLayoutCreate``:
   * setting it on another layout, or another mode on a grouped layout, also returns
   * ``HIPBLAS_STATUS_INVALID_VALUE``.
   */
  HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE = 7,

  /** Matrix Offset.
   *
   * For ``General Batched GEMM``, we can support for users to access a sub-matrix of
   * the original matrix by adding an ``offset`` value (in elements) from the base address.
   * Note that for non-batched or Strided Batch GEMM case, we can directly apply
   * the offset value by using the strided-offset value.
   */
  HIPBLASLT_MATRIX_LAYOUT_OFFSET = 8,

  /** Grouped layouts only: device array of ``groupCount`` row counts, or NULL to use
   * ``HIPBLASLT_MATRIX_LAYOUT_ROWS`` for every group. Each value must be less than 2^32;
   * see ``hipblasLtGroupedMatrixLayoutCreate``.
   *
   * ``void*``
   */
  HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY = 9,

  /** Grouped layouts only: device array of ``groupCount`` column counts, or NULL to
   * use ``HIPBLASLT_MATRIX_LAYOUT_COLS`` for every group. Each value must be less than
   * 2^32; see ``hipblasLtGroupedMatrixLayoutCreate``.
   *
   * ``void*``
   */
  HIPBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY = 10,

  /** Grouped layouts only: device array of ``groupCount`` leading dimensions, or
   * NULL to use ``HIPBLASLT_MATRIX_LAYOUT_LD`` for every group. Each value must be less
   * than 2^32; see ``hipblasLtGroupedMatrixLayoutCreate``.
   *
   * ``void*``
   */
  HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY = 11,

  /** Width of the integers in the rows and cols arrays. See ``hipblasLtIntegerWidth_t``.
   *
   * ``int32_t``, default: ``HIPBLASLT_INTEGER_WIDTH_32``.
   */
  HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH = 12,

  /** Width of the integers in the leading-dimension array. See ``hipblasLtIntegerWidth_t``.
   *
   * ``int32_t``, default: ``HIPBLASLT_INTEGER_WIDTH_32``.
   */
  HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH = 13
} hipblasLtMatrixLayoutAttribute_t;

/*! \ingroup types_module
 *  \brief Width of the integers in the dimension arrays of a grouped matrix layout.
 */

typedef enum {
  HIPBLASLT_INTEGER_WIDTH_32 = 0, /**<32-bit integers (``int32_t``). */
  HIPBLASLT_INTEGER_WIDTH_64 = 1, /**<64-bit integers (``int64_t``). */
} hipblasLtIntegerWidth_t;

/*! \ingroup types_module
 *  \brief Pointer mode to use for alpha.
 */
typedef enum {
    HIPBLASLT_POINTER_MODE_HOST = 0,                          /**<Targets host memory. */
    HIPBLASLT_POINTER_MODE_DEVICE = 1,                        /**<Targets device memory. */
    HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST = 4, /**<Alpha pointer targets a device memory vector of length equal to the number of rows of matrix D. Beta is a single value in host memory. */
    HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT = 1000, /**<Alpha pointer targets a single FP32 value in device memory. Requires scaleType HIP_R_32F. Beta is a single value in host memory. */
} hipblasLtPointerMode_t;

/*! \ingroup types_module
 *  \brief Block scale mode for A and B.
 */
typedef enum {
    HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0,    /**<Scaling factors are single-precision scalars applied to the whole tensors (this mode is the default for ``fp8``). */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1,   /**<Not supported yet. Scaling factors are tensors that contain a dedicated scaling factor stored as an 8-bit ``HIP_R_8F_E4M3`` value for each 16-element block in the innermost dimension of the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2,   /**<Scaling factors are tensors that contain a dedicated scaling factor stored as an 8-bit ``R_8F_UE8M0`` value for each 32-element block in the innermost dimension of the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F = 3, /**<Scaling factors are single-precision vectors. This mode is only applicable to matrices A and B, in which case the vectors are expected to have M and N elements respectively, and each (i, j)-th element of product of A and B is multiplied by i-th element of A scale and j-th element of B scale. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F = 4,    /**<Not supported yet. Scaling factors are tensors that contain a dedicated ``FP32`` scaling factor for each 128-element block in the innermost dimension of the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F = 5, /**<Not supported yet. Scaling factors are tensors that contain a dedicated ``FP32`` scaling factor for each 128x128-element block in the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT = 1001, /**< Scaling factors are tensors that contain a dedicated 8-bit ``R_8F_UE8M0`` value for each 32-element block in the innermost dimension of the corresponding data tensor. The scale data is pre-swizzled to match the memory access pattern expected by the kernel. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT = 1002, /**<Not supported yet. Scaling factors are tensors that contain a dedicated scaling factor stored as an 8-bit ``R_8F_UE8M0`` value for each 16-element block in the innermost dimension of the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT = 1003, /**<Not supported yet. Scaling factors are tensors that contain a dedicated scaling factor stored as an 8-bit ``HIP_R_8F_E4M3`` value for each 32-element block in the innermost dimension of the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT = 1004, /**<Not supported yet. Scaling factors are tensors that contain a dedicated scaling factor stored as an 8-bit ``HIP_R_8F_E5M3_EXT`` value for each 16-element block in the innermost dimension of the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT = 1005, /**<Not supported yet. Scaling factors are tensors that contain a dedicated scaling factor stored as an 8-bit ``HIP_R_8F_E5M3_EXT`` value for each 32-element block in the innermost dimension of the corresponding data tensor. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT = 1006, /**<Scaling factors are a dense ``[M][ceil(K/32)]`` tensor that contains a dedicated ``HIP_R_16BF`` scaling factor for each 32-element block in the K dimension of the corresponding data tensor, with the K/32 dimension innermost. Symmetric quantization only (no zero-point). Currently supported for matrix A only, with A of type ``HIP_R_4I``, and the scale type named here must equal the type of matrix B. On gfx1150 and gfx1151, pad every row of A, B, C, and D to an odd multiple of 128 bytes: row strides that are a multiple of 256 bytes hit the same DRAM channels (channel camping) and run slower. The scale tensor is dense and takes no padding. Also on gfx1150 and gfx1151, pass a workspace of at least 8 MiB: with less, the Stream-K kernels fall back to grids slower than the one the heuristic ranked. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_EXT = 1007, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT`` with a block size of 64. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_EXT = 1008, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT`` with a block size of 128. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_ZP_EXT = 1009, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT`` plus int4 zero-points (asymmetric quantization). The scale pointer addresses one allocation: the ``[M][ceil(K/32)]`` scales as in ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT``, then, at the next 256-byte boundary, ``ceil(M/8) * ceil(K/32)`` 32-bit words of packed int4 zero-points. Word ``(m/8)*ceil(K/32) + k/32`` holds the zero-point of row ``m`` and K element ``k`` in bits ``4*(m%8)`` to ``4*(m%8)+3``, in the domain selected by ``HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT``. The dequantized weight is ``(q - z) * s``. Currently supported for matrix A only, with A of type ``HIP_R_4I``. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_ZP_EXT = 1010, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_ZP_EXT`` with a block size of 64. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_ZP_EXT = 1011, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_ZP_EXT`` with a block size of 128. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT = 1012, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT`` with ``HIP_R_16F`` scales. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_EXT = 1013, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT`` with a block size of 64. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_EXT = 1014, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT`` with a block size of 128. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_ZP_EXT = 1015, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_ZP_EXT`` with ``HIP_R_16F`` scales. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_ZP_EXT = 1016, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_ZP_EXT`` with a block size of 64. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_ZP_EXT = 1017, /**<Equivalent to ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_ZP_EXT`` with a block size of 128. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT = 1018, /**<Scaling factors are 8-bit ``R_8F_UE8M0`` values, one for each 32-element block in the K dimension, shuffled in tiles of 128 rows by 4 blocks. For an operand with ``R`` rows (M for A, N for B), the scale of row ``r`` and K block ``kb`` is at byte ``((s*(R/128) + r/128)*64 + 16*g + r%16)*8 + (r%128)/16``, where ``s = kb/4`` and ``g = kb%4``. ``R`` must be a multiple of 128 and the number of K blocks a multiple of 4. Supported for ``HIP_R_6F_E2M3`` and ``HIP_R_6F_E3M2`` A and B only, on both A and B together, with ``HIPBLASLT_ORDER_COL256_R128_EXT`` on A and on B or ``HIPBLASLT_ORDER_COL`` with ``ldb = K`` on B, ``HIPBLASLT_ORDER_COL256_R128_P48_EXT`` on A and B, or ``HIPBLASLT_ORDER_COL256_R128_P16_EXT`` on A and ``HIPBLASLT_ORDER_COL`` with ``ldb = K`` on B, ``HIPBLAS_OP_T`` for A and ``HIPBLAS_OP_N`` for B. Also supported on B alone, with ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT`` on A. Solutions are specific to an architecture and to exact problem sizes, and need beta = 0, which hipblasLtMatmulAlgoGetHeuristic() does not assume: query them with the extension API's heuristic. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT = 1019, /**<Scaling factors are tensors that contain a dedicated 8-bit ``R_8F_UE8M0`` value for each 128-element block in the innermost (K) dimension of the corresponding data tensor, laid out like ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`` with K/128 blocks. K must be a multiple of 128. Currently supported on gfx1250 for ``HIP_R_8F_E4M3`` A and B with ``HIP_R_16BF`` D, ``HIPBLAS_OP_T`` for A and ``HIPBLAS_OP_N`` for B, with this mode set on both A and B. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT = 1020, /**<``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT`` scales of 4096 rows placed in 2 MiB pages, each 8 KiB written twice. With ``s = kb/4``, the scale at byte ``x`` of the dense layout, ``y = x%16384``, goes to ``2*(s/24)*2097152 + (s%24)*32768 + 16384*(y/8192) + 8192*h + y%8192`` for both ``h = 0`` and ``h = 1``. The buffer is ``(2*ceil((K/128)/24) + 2)*2097152`` bytes. Supported on A only, with A in ``HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT`` and ``m = 4096``, and with ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT`` on B. ``hipblasLtMatrixTransform`` writes these scales from the dense layout on gfx950, for ``K = 65536`` only. */
    HIPBLASLT_MATMUL_MATRIX_SCALE_END
} hipblasLtMatmulMatrixScale_t;

/*! \ingroup types_module
 *  \brief Encoding of the int4 weights in matrix A on the w4a16 path; independent of the
 *  scale mode.
 */
typedef enum
{
    /*! Two's-complement int4 in ``[-8, 7]``, nibbles in K order: element ``2n``
     *  in the low nibble of byte ``n``. Default. */
    HIPBLASLT_INT4_ENCODING_SIGNED_EXT = 0,
    /*! Unsigned int4 in ``[0, 15]``, element ``2n`` in the low nibble of byte ``n``; implicit zero-point 8 when no zero-point tensor is supplied. Matches the GPTQ / compressed-tensors ``qweight`` byte layout. */
    HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT = 1,
    HIPBLASLT_INT4_ENCODING_END_EXT
} hipblasLtInt4Encoding_t;

/*! \ingroup types_module
 *  \brief Mode values for the ``HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT``
 *  attribute and the C++ ext ``GemmPreference::setStreamKTileSchedulingMode``.
 *
 *  The attribute storage stays ``int32_t``; values outside ``{0, 1, 2}`` are
 *  rejected by the setter with ``HIPBLAS_STATUS_INVALID_VALUE``.
 */
typedef enum {
  HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF  = 0, /**< Default hybrid assignment policy: StaticGrid unless the CU-budget heuristic runs. When ``HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET`` is positive the library heuristic still runs per launch to pick SK4 when appropriate. */
  HIPBLASLT_STREAMK_TILE_SCHEDULING_ON   = 1, /**< Always request DynamicWorkQueue on kernels compiled with WorkAssignment=Hybrid. */
  HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO = 2, /**< Always let hipBLASLt's heuristic pick StaticGrid or DynamicWorkQueue for each hybrid launch. */
} hipblasLtStreamKTileSchedulingMode_t;

/*! \ingroup types_module
 *  \brief Specifies the attributes that define the specifics of the matrix multiply operation.
 */
typedef enum {
  HIPBLASLT_MATMUL_DESC_TRANSA = 0,                     /**<Specifies the type of transformation operation that should be performed on matrix A. Default value is ``HIPBLAS_OP_N`` (for example, non-transpose operation). See ``hipblasOperation_t``. Data type: ``int32_t``. */
  HIPBLASLT_MATMUL_DESC_TRANSB = 1,                     /**<Specifies the type of transformation operation that should be performed on matrix B. Default value is ``HIPBLAS_OP_N`` (for example, non-transpose operation). See ``hipblasOperation_t``. Data type: ``int32_t``. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE = 2,                   /**<Epilogue function. See ``hipblasLtEpilogue_t``. Default value is ``HIPBLASLT_EPILOGUE_DEFAULT``. Data type: ``uint32_t``. */
  HIPBLASLT_MATMUL_DESC_BIAS_POINTER = 3,               /**<Bias or bias gradient vector pointer in the device memory. Data type: ``void*`` / ``const void*``. */
  HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 4,             /**<Type of the bias vector in the device memory. Can be set the same as the D matrix type or Scale type. Bias case: see ``HIPBLASLT_EPILOGUE_BIAS``. Data type: ``int32_t`` based on ``hipDataType``. */
  HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER = 5,            /**<Device pointer to the scale factor value that converts data in matrix A to the compute data type range. The scaling factor must have the same type as the compute type. If not specified, or set to NULL, the scaling factor is assumed to be ``1``. If set for an unsupported matrix data, scale, and compute type combination, calling hipblasLtMatmul() will return ``HIPBLAS_INVALID_VALUE``. In grouped GEMM, scaling is supported only with the same MX block scale mode on both A and B (``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0``, ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT``, ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3``, ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT``, ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT``, ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT``, or ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT``), and this is a device array of ``groupCount`` pointers to each group's scale tensor. Each group's K must then be a multiple of the mode's block size, 16 or 32. Default value: NULL. Data type: ``void*`` ``/const void*``. */
  HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER = 6,            /**<Equivalent to ``HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER`` for matrix B, including the per-group pointer array in grouped GEMM. Default value: NULL. Data type: ``void*`` / ``const void*``. */
  HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER = 7,            /**<Equivalent to ``HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER`` for matrix C. Default value: NULL. Data type: ``void*`` / ``const void*``. */
  HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER = 8,            /**<Equivalent to ``HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER`` for matrix D. Default value: NULL. Data type: ``void*`` / ``const void*``. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER = 9, /**<Not supported: no kernel applies a scale to the AUX output. Setting a non-NULL pointer returns ``HIPBLAS_STATUS_NOT_SUPPORTED``; setting NULL succeeds. Default value: NULL. Data type: ``void*`` / ``const void*``. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER = 10,      /**<Epilogue auxiliary buffer pointer in the device memory. Data type: ``void*`` / ``const void*``. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = 11,           /**<The leading dimension of the epilogue auxiliary buffer pointer in the device memory. When the epilogue uses the auxiliary buffer, the kernels receive this value as a 32-bit unsigned integer, so it must be less than 2^32 elements. The library does not check this, and a larger value is undefined behavior. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE = 12, /**<The batch stride of the epilogue auxiliary buffer pointer in the device memory. With a batch count above 1 it must be less than 2^32 elements, for the same reason as ``HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD``, and the library does not check it either. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_DESC_POINTER_MODE = 13,              /**<Specifies that alpha and beta are passed by reference, whether they are scalars on the host or on the device, or device vectors. Default value is: ``HIPBLASLT_POINTER_MODE_HOST`` (on the host). Data type: ``int32_t`` based on ``hipblasLtPointerMode_t``. */
  HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER = 14,           /**<Device pointer to the memory location that on completion will be set to the maximum of the absolute values in the output matrix. Data type: ``void*`` / ``const void*``. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE = 22,    /**<Type of the auxiliary vector in the device memory. Default value is: ``HIPBLASLT_DATATYPE_INVALID`` (using D matrix type). Data type: ``int32_t`` based on ``hipDataType``. */
  HIPBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE = 23,              /**<The batch stride of the bias vector pointer in the device memory. This is only applicable for hipblasltBatchMode_t is 0 (Strided Batched GEMM) and hipblasltEpilogue_t is BIAS enabled. Default value is 0 meaning same bias value broadcast across all batches. Data type: ``int32_t``. */
  HIPBLASLT_MATMUL_DESC_A_SCALE_MODE = 31,                   /**<Scaling mode that defines how the matrix scaling factor for matrix A is interpreted. See ``hipblasLtMatmulMatrixScale_t``. */
  HIPBLASLT_MATMUL_DESC_B_SCALE_MODE = 32,                   /**<Scaling mode that defines how the matrix scaling factor for matrix B is interpreted. See ``hipblasLtMatmulMatrixScale_t``. */
  HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET = 33,                /**<Target the matmul kernel selection and persistent-grid sizing for this many compute units (CUs). Set to ``0`` (the default) to use all CUs the device exposes. Negative values are rejected with ``HIPBLAS_STATUS_INVALID_VALUE``. This is a hint to the library heuristics; the launched grid is not guaranteed to use exactly this many CUs. Data type: ``int32_t``. */
  HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE = 34,             /**<Grouped GEMM only. ``0`` (default): one alpha for all groups. ``1``: with ``HIPBLASLT_POINTER_MODE_DEVICE``, ``alpha`` is a device array of ``groupCount`` pointers, one per group. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE = 35,              /**<Grouped GEMM only. Same as ``HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE`` for ``beta``. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT = 100,     /**<Compute input A types. Defines the data type used for the input A of a matrix multiply. */
  HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT,           /**<Compute input B types. Defines the data type used for the input B of a matrix multiply. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT,              /**<First extra argument for the activation function. Data type: ``float``. */
  HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT,              /**<Second extra argument for the activation function. Data type: ``float``. */
  HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT = 104,      /**<Select the hipBLASLt StreamK tile scheduling mode for kernels compiled with TileProcessingStrategy=StreamK and WorkAssignment=Hybrid. Provided as an ``_EXT`` attribute. Accepts values from ``hipblasLtStreamKTileSchedulingMode_t``: ``0`` (``OFF``, default) uses the SK3 static sub-path; when ``HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET`` is set to a positive value the library heuristic still runs per launch to pick SK4 when appropriate; ``1`` (``ON``) always requests the SK4 dynamic work-queue sub-path when the selected kernel supports it; ``2`` (``AUTO``) always lets the library's heuristic pick between static and dynamic per launch. Values outside ``{0, 1, 2}`` are rejected with ``HIPBLAS_STATUS_INVALID_VALUE``. Data type: ``int32_t``. */
  HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT = 105, /**<Request a uniform summation order across the M and N dimensions. Provided as an ``_EXT`` attribute. When enabled, hipBLASLt guarantees that if every row of op(A) is the identical vector, every row of the output matrix D is bitwise identical, and that if every column of op(B) is the identical vector, every column of D is bitwise identical (provided C, any bias or scale vectors, any block scales of op(A) (for rows) or op(B) (for columns), and the auxiliary buffer a gradient epilogue reads are uniform along the same dimension). This is uniformity within a single run; it is **not** run-to-run determinism. ``-1`` (default) inherits the handle-level request (``hipblasLtSetUniformSummationOrder``); ``0`` disables this GEMM; ``1`` enables this GEMM. Other values are rejected with ``HIPBLAS_STATUS_INVALID_VALUE``. Enabling the mode restricts kernel selection and the launch configuration, so it can reduce performance, and hipblasLtMatmul() returns ``HIPBLAS_STATUS_INVALID_VALUE`` when no uniform-safe configuration exists for the resolved launch rather than silently producing a non-uniform result. In a build without rocRoller (``HIPBLASLT_ENABLE_ROCROLLER=OFF``), a rocRoller Stream-K launch whose grid does not divide the output tiles is rejected with ``HIPBLAS_STATUS_INVALID_VALUE`` while this request is on. In that build the kernel runs when the request is off, and when the grid divides the tiles. A GEMM is routed to rocRoller on devices other than gfx1250 when A or B uses ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`` or ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT``. Other scale modes are not treated as block scaling. These GEMMs are not routed: FP4 x FP4 and FP8 E4M3 x E4M3 whose A and B scales are both ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT``; FP6 x FP6 whose A and B scales are both ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT``; and a fused all-to-all. ``HIPBLASLT_USE_ROCROLLER`` routes every remaining GEMM when its first character is ``1`` (``1``, ``10`` and ``1abc`` all route) and routes none for any other value. Unset uses the block-scaling rule above. Routing applies to hipblasLtMatmul() and, when hipBLASLt is built without rocRoller (``HIPBLASLT_ENABLE_ROCROLLER=OFF``), also to the ``hipblaslt_ext`` API; in a build with rocRoller the ``hipblaslt_ext`` API is not routed and honors this request. Data type: ``int32_t``. */
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
  HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE = 106,              /**<Attach a fused epilogue to this matmul. The value is a ``hipblasLtFusionDescriptor_t`` built with ``hipblasLtFusionCreate`` / ``hipblasLtFusionAddEpilogue`` / ``hipblasLtFusionSetAttribute``. The descriptor is referenced, not copied, so it must outlive every matmul call that uses this matmul descriptor. Required parameters are validated when the matmul runs: ``hipblasLtMatmulAlgoGetHeuristic`` and ``hipblasLtMatmul`` reject a descriptor whose selected stages are incomplete. Set the value to NULL to detach. Data type: ``hipblasLtFusionDescriptor_t``. */
#endif
  HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT = 107, /**<Encoding of the int4 weights in matrix A. Provided as an ``_EXT`` attribute. Accepts values from ``hipblasLtInt4Encoding_t``, default ``HIPBLASLT_INT4_ENCODING_SIGNED_EXT``; others are rejected with ``HIPBLAS_STATUS_INVALID_VALUE``. Only used when A is ``HIP_R_4I`` with a w4a16 ``VEC*_16BF``/``VEC*_16F`` scale mode. Data type: ``int32_t``. */
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
  HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE = 108,              /**<Attach a fused prologue to this matmul. The value is a ``hipblasLtFusionDescriptor_t`` whose stages were added with ``hipblasLtFusionAddPrologue``. It is referenced, not copied, and validated, as for ``HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE``. A matmul runs at most one all-to-all, so ``hipblasLtMatmulAlgoGetHeuristic`` and ``hipblasLtMatmul`` reject a matmul with all-to-all stages attached through both attributes, and a descriptor attached through the attribute that does not match its stages. With an all-to-all attached through either attribute, ``HIPBLASLT_MATMUL_DESC_EPILOGUE`` must stay ``HIPBLASLT_EPILOGUE_DEFAULT`` now. Set the value to NULL to detach. Data type: ``hipblasLtFusionDescriptor_t``. */
#endif
  HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR = 109, /**<Attach an emulation descriptor to this matmul. The value is a ``hipblasLtEmulationDesc_t`` built with ``hipblasLtEmulationDescCreate`` / ``...SetAttribute``. The descriptor is referenced, not copied, so it must outlive every matmul call that uses this matmul descriptor. Set to NULL to detach. Data type: ``hipblasLtEmulationDesc_t``. */
  HIPBLASLT_MATMUL_DESC_MAX,
} hipblasLtMatmulDescAttributes_t;

/*! \ingroup types_module
 *  \brief This is an enumerated type used to apply algorithm search preferences while fine-tuning the heuristic function.
 */
typedef enum {
  HIPBLASLT_MATMUL_PREF_SEARCH_MODE = 0,          /**<Search mode. Data type: ``uint32_t``. */
  HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,  /**<Maximum allowed workspace memory. Default is 0 (no workspace memory allowed). ``SIZE_MAX`` means no limit. The value is stored and read back as set. Native kernels address the workspace with 32-bit offsets and are selected as if the limit were at most ``UINT32_MAX`` (4 GiB - 1); FP64/FP32 emulation can use a larger workspace. Data type: ``uint64_t``. */
  HIPBLASLT_MATMUL_PREF_SM_COUNT_TARGET = 2,      /**<Bias heuristic algorithm selection toward kernels that perform well at this targeted compute-unit count. ``0`` (default) means no constraint. Negative values are rejected with ``HIPBLAS_STATUS_INVALID_VALUE``. Data type: ``int32_t``. */
  HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS = 3,    /**<Grouped GEMM only. Expected average number of rows of D per group. ``0`` (default) means not set. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS = 4,    /**<Grouped GEMM only. Expected average number of columns of D per group. ``0`` (default) means not set. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM = 5,  /**<Grouped GEMM only. Expected average K per group. ``0`` (default) means not set. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT = 100,       /**<Grouped GEMM only. Upper bound on the rows of D in any group. Sizes beyond the bounds are undefined behavior. ``0`` (default) means not set. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT = 101,       /**<Grouped GEMM only. Upper bound on the columns of D in any group. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT = 102, /**<Grouped GEMM only. Upper bound on the sum of the rows of D over all groups. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT = 103, /**<Grouped GEMM only. Upper bound on the sum of the columns of D over all groups. Data type: ``int64_t``. */
  HIPBLASLT_MATMUL_PREF_MAX
} hipblasLtMatmulPreferenceAttributes_t;

/*! \ingroup types_module
 *  \brief Enumeration for data ordering.
 */
typedef enum {
  /** Column-major.
   *
   * Leading dimension is the stride (in elements) to the beginning of the next column in memory.
   */
  HIPBLASLT_ORDER_COL = 0,
  /** Row-major.
   *
   * Leading dimension is the stride (in elements) to the beginning of the next row in memory.
   *
   * Supported by ``hipblasLtMatrixTransform``, and by ``hipblasLtMatmul`` and
   * ``hipblasLtMatmulAlgoGetHeuristic`` for A and B. For the supported combinations, the library
   * rewrites internal copies of the layouts and transpose operations into an equivalent
   * column-major problem. This rewrite does not copy or reorder matrix data and does not launch
   * a separate transpose kernel. The heuristic and matmul use the same rewritten problem.
   *
   * Matmul returns ``HIPBLAS_STATUS_NOT_SUPPORTED`` for a row-major C or D, and for a row-major
   * A or B combined with an operation other than ``HIPBLAS_OP_N`` or
   * ``HIPBLAS_OP_T``, a block or vector scale mode, or an ``HIP_R_4I`` matrix. With a fused
   * all-to-all epilogue, a row-major D returns ``HIPBLAS_STATUS_INVALID_VALUE`` instead, because
   * the epilogue's own check runs first.
   *
   * Argument errors such as a null handle, descriptor, layout, or data pointer keep their usual
   * status, and so does ``HIPBLASLT_OPERATION_INVALID``. The ``hipblaslt_ext`` APIs return
   * ``HIPBLAS_STATUS_NOT_SUPPORTED`` for this order.
   */
  HIPBLASLT_ORDER_ROW = 1,
  
  /**
   * Data is ordered in column-major ordered tiles of composite tiles with a total of 32 columns and 128 rows.
   * A tile is composed of 4 inner tiles in column-major with a total of 32 rows and 128 columns.
   * The element offset within the tile is calculated as ``row%32+32*col+(row/32)*32*32``.
   * Note that for this order, the number of columns (rows) of the tensor has to be a multiple of 32(128) or
   * pre-padded to 32(128).
   */
  HIPBLASLT_ORDER_COL16_4R32 = 99,
  /**
   * Data is ordered in column-major ordered tiles of composite tiles with a total of 16 columns and 64 rows.
   * A tile is composed of 4 inner tiles in column-major with a total of 16 rows and 16 columns.
   * The element offset within the tile is calculated as ``row%16+16*col+(row/16)*16*16``.
   * Note that for this order, the number of columns (rows) of the tensor has to be a multiple of 16(64) or
   * pre-padded to 16(64).
   */
  HIPBLASLT_ORDER_COL16_4R16 = 100,
  /**
   * Data is ordered in column-major ordered tiles of composite tiles with a total of 16 columns and 32 rows.
   * A tile is composed of 4 inner tiles in column-major with a total of 8 rows and 16 columns.
   * Element offset within the tile is calculated as ``row%8+8*col+(row/8)*16*8``.
   * Note that for this order, the number of columns (rows) of the tensor has to be a multiple of 16(32) or
   * pre-padded to 16(32).
   */
  HIPBLASLT_ORDER_COL16_4R8 = 101,
  HIPBLASLT_ORDER_COL16_4R4 = 102,
  HIPBLASLT_ORDER_COL16_4R2 = 103,
  /**
   * 6-bit data (``HIP_R_6F_E2M3``, ``HIP_R_6F_E3M2``) ordered in tiles of 256 columns and 128 rows,
   * column tiles outermost. Column ``c`` stores its rows as a 6-bit bitstream, least significant bit
   * first. A tile holds two planes: the first 16 bytes of each 32-row group of each column, then the
   * last 8. With ``rows`` the number of rows, ``ct = c/256``, ``rt = row/128``, ``kg = (row%128)/32``
   * and ``o = 64*((c%256)/16) + 16*kg + c%16``, the tile starts at byte
   * ``(ct*(rows/128) + rt)*24576``; byte ``j`` of the group's 24 is at ``16*o + j`` for ``j < 16`` and
   * at ``16384 + 8*o + (j - 16)`` otherwise. The number of columns (rows) has to be a multiple of
   * 256 (128), and the leading dimension has to equal the number of rows. Requires
   * ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT``. Set on A, with B in this order or in
   * ``HIPBLASLT_ORDER_COL``.
   */
  HIPBLASLT_ORDER_COL256_R128_EXT = 104,
  /**
   * The tiles, tile offsets, and 24-byte column groups of ``HIPBLASLT_ORDER_COL256_R128_EXT``, with a
   * different order inside the tile. With ``j = (c%256)/32``, ``p = ((c%256)/16)%2`` and
   * ``l = 16*kg + c%16``, byte ``b`` of the group is at ``3072*j + 48*l + 24*p + b`` in the tile.
   * Same size and leading-dimension rules as ``HIPBLASLT_ORDER_COL256_R128_EXT``. Requires
   * ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT``. Set on both A and B.
   */
  HIPBLASLT_ORDER_COL256_R128_P48_EXT = 105,
  /**
   * As ``HIPBLASLT_ORDER_COL256_R128_P48_EXT``, with the 48 bytes at ``3072*j + 48*l`` split into three
   * 16-byte planes: byte ``t = 24*p + b`` is at ``3072*j + 1024*(t/16) + 16*l + t%16`` in the tile.
   * Requires ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT``. Set on A, with B in
   * ``HIPBLASLT_ORDER_COL``. ``hipblasLtMatrixTransform`` writes this order from
   * ``HIPBLASLT_ORDER_COL`` on gfx950, for ``rows = 65536`` and ``cols = 4096`` only.
   */
  HIPBLASLT_ORDER_COL256_R128_P16_EXT = 106,
  /**
   * ``HIPBLASLT_ORDER_COL256_R128_P48_EXT`` tiles placed in 64 KiB blocks of 2 MiB pages, each tile
   * written to both 8 KiB halves of its pieces. Tile ``t = c/256`` at K step ``s = row/128`` goes to
   * block row ``t``; its byte ``x`` goes to
   * ``16384*(x/6144) + 8192*h + 4096*((x%6144)/3072) + x%3072`` in the block, for both ``h = 0`` and
   * ``h = 1``. Block row ``r`` at step ``s`` starts at byte
   * ``(64*r + 2*(s/24) + (r/2)%2)*2097152 + (s%24 + r%8)*65536``. The GEMM chooses which of the two
   * halves each work-group reads from the device's ``xgmi_physical_id``, so that each 8 KiB is read
   * by the die it is on when the buffer starts at a 512 MiB-aligned offset of a 2 MiB-aligned,
   * physically contiguous allocation (``hipExtMallocWithFlags`` with ``hipDeviceMallocContiguous``).
   * That affects speed only: in any other buffer the GEMM reads the same bytes and gives the same
   * results, more slowly. That rule is known on amdgpu 6.19 and 7.1 only, and solutions for this
   * order are not selected on other drivers. The buffer is ``(64*(cols/256) + 2)*2097152`` bytes,
   * and bytes outside the blocks are not read. ``K/128`` has to be at most 768. Requires
   * ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT``. Set on A, with B in
   * ``HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT``. ``hipblasLtMatrixTransform`` writes this
   * order from ``HIPBLASLT_ORDER_COL256_R128_P48_EXT`` on gfx950, for ``rows = 65536`` and
   * ``cols = 4096`` only.
   */
  HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT = 107,
  /**
   * As ``HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT``, with 16 tiles (``cols = 4096``) sharing 8 block
   * rows: tile ``t`` goes to block row ``t%8``, in half ``h = t/8`` only, so tiles ``t`` and ``t^8``
   * fill the two halves of one block. The buffer is ``514*2097152`` bytes. Requires
   * ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT``. Set on B, with A in
   * ``HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT``. ``hipblasLtMatrixTransform`` writes this order
   * from ``HIPBLASLT_ORDER_COL256_R128_P48_EXT`` on gfx950, for ``rows = 65536`` and ``cols = 4096``
   * only.
   */
  HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT = 108
} hipblasLtOrder_t;

/** Matrix transform descriptor attributes to define details of the operation.
 */
typedef enum {
  /** Scale type, see hipDataType. Inputs are converted to scale type for scaling and summation and results are then
   * converted to output type to store in memory.
   *
   * int32_t
   */
  HIPBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE,

  /** Pointer mode of alpha and beta, see hipblasLtPointerMode_t.
   *
   * int32_t, default: HIPBLASLT_POINTER_MODE_HOST
   */
  HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,

  /** Transform of matrix A, see hipblasOperation_t.
   *
   * int32_t, default: HIPBLAS_OP_N
   */
  HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,

  /** Transform of matrix B, see hipblasOperation_t.
   *
   * int32_t, default: HIPBLAS_OP_N
   */
  HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB,

  /** Block-scale layout written to C, see hipblasLtMatmulMatrixScale_t.
   *
   * With ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT``, A holds the
   * ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`` scales of an operand with ``R`` rows (M for A,
   * N for B) and ``K`` elements per row, as a ``HIP_R_8F_UE8M0`` matrix in ``HIPBLASLT_ORDER_COL``
   * with ``K/32`` rows, ``R`` columns and a leading dimension of ``K/32``. Cdesc must equal Adesc,
   * and the transform writes those scales to C in the 128x4 layout. Supported on gfx950 for
   * ``R = 4096`` and ``K = 65536`` only.
   *
   * With ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT``, A holds the GEMM's A scales already
   * in the ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT`` layout, described as above, and the
   * transform places them in C, a buffer of the size that mode gives. Same devices and shape. No
   * other block-scale mode is supported.
   *
   * int32_t, default: ``HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F``, for which A, B and C hold
   * matrices.
   */
  HIPBLASLT_MATRIX_TRANSFORM_DESC_C_SCALE_MODE_EXT,
} hipblasLtMatrixTransformDescAttributes_t;

#if defined(__HIP_PLATFORM_AMD__)
typedef struct {
  uint64_t data[4];
} hipblasLtMatmulDescOpaque_t;
typedef struct {
  uint64_t data[4];
} hipblasLtMatrixLayoutOpaque_t;
typedef struct {
  uint64_t data[5];
} hipblasLtMatmulPreferenceOpaque_t;
/*! Semi-opaque descriptor for hipblasLtMatrixTransform() operation details
 */
typedef struct {
  uint64_t data[8];
} hipblasLtMatrixTransformDescOpaque_t;

/*! \ingroup types_module
 *  \brief Opaque descriptor for hipblasLtMatrixTransform() operation details.
 *
 *  \details
 *  The ``hipblasLtMatrixTransformDesc_t`` is a pointer to an opaque structure holding the description of a matrix transformation operation.
 *
 *  \ref hipblasLtMatrixTransformDescCreate():
 *  To create one instance of the descriptor.
 *
 *  \ref hipblasLtMatrixTransformDescDestroy():
 *  To destroy a previously created descriptor and release the resources.
 */
typedef hipblasLtMatrixTransformDescOpaque_t* hipblasLtMatrixTransformDesc_t;
/*! \ingroup types_module
 *  \brief Handle to the hipBLASLt library context queue.
 *
 *  \details
 *  The ``hipblasLtHandle_t`` type is a pointer type to an opaque structure holding the hipBLASLt library context.
 *  A handle encapsulates the execution state and manages device-side resources associated with the submitted operations.
 *
 *  A hipBLASLt handle is not safe for concurrent use across multiple HIP streams. Applications must ensure any previously submitted work associated with a handle has completed
 *  before reusing that handle on a different stream. For multi-stream execution, create one handle per stream.  
 *
 *  Use the following functions to manipulate this library context:  
 *
 *  \ref hipblasLtCreate():
 *  To initialize the hipBLASLt library context and return a handle to an opaque structure holding the hipBLASLt library context.  
 *  
 *  \ref hipblasLtDestroy():
 *  To destroy a previously created hipBLASLt library context descriptor and release the resources.
 *
 *  Distinct handles may be used at the same time from different threads, for example one handle per stream.
 *  Handles in one process share the loaded solution libraries, code-object adapters, and heuristic caches.
 */
typedef void* hipblasLtHandle_t;
/*! \ingroup types_module
 *  \brief Descriptor of the matrix multiplication operation
 *
 *  \details
 *  This is a pointer to an opaque structure holding the description of the matrix multiplication operation \ref hipblasLtMatmul().
 *  Use the following functions to manipulate this descriptor:
 *
 *  \ref hipblasLtMatmulDescCreate(): To create one instance of the descriptor.
 *
 *  \ref hipblasLtMatmulDescDestroy(): To destroy a previously created descriptor and release the resources.
 */
typedef hipblasLtMatmulDescOpaque_t* hipblasLtMatmulDesc_t;

/*! \ingroup types_module
 *  \brief Descriptor of the matrix layout.
 *
 *  \details
 *  This is a pointer to an opaque structure holding the description of a matrix layout.
 *  Use the following functions to manipulate this descriptor:
 *
 *  \ref hipblasLtMatrixLayoutCreate(): To create one instance of the descriptor.
 *
 *  \ref hipblasLtMatrixLayoutDestroy(): To destroy a previously created descriptor and release the resources.
 */
typedef hipblasLtMatrixLayoutOpaque_t* hipblasLtMatrixLayout_t;

/*! \ingroup types_module
 *  \brief Descriptor of the matrix multiplication preference.
 *
 *  \details
 *  This is a pointer to an opaque structure holding the description of the preferences for \ref hipblasLtMatmulAlgoGetHeuristic() configuration.
 *  Use the following functions to manipulate this descriptor:
 *
 *  \ref hipblasLtMatmulPreferenceCreate(): To create one instance of the descriptor.
 *
 *  \ref hipblasLtMatmulPreferenceDestroy(): To destroy a previously created descriptor and release the resources.
 */
typedef hipblasLtMatmulPreferenceOpaque_t* hipblasLtMatmulPreference_t;

/*! \ingroup types_module
 *  \struct hipblasLtMatmulAlgo_t
 *  \brief Description of the matrix multiplication algorithm.
 *
 *  \details
 *  This is an opaque structure holding the description of the matrix multiplication algorithm.
 *  This structure can be trivially serialized and later restored for use with the same version of the hipBLASLt library to save compute time when selecting the right configuration again.
 */
typedef struct _hipblasLtMatmulAlgo_t{
#ifdef __cplusplus
  uint8_t data[16] = {0};
  size_t max_workspace_bytes = 0;
#else
  uint8_t data[16];
  size_t max_workspace_bytes;
#endif
} hipblasLtMatmulAlgo_t;

/*! \ingroup types_module
 *  \struct hipblasLtMatmulHeuristicResult_t
 *  \brief Description of the matrix multiplication algorithm.
 *
 *  \details
 *  This is a descriptor that holds the configured matrix multiplication algorithm descriptor and its runtime properties.
 *  This structure can be trivially serialized and later restored for use with the same version of the hipBLASLt library to save compute time when selecting the right configuration again.
 *  @param algo \ref hipblasLtMatmulAlgo_t struct.
 *  @param workspaceSize Actual size of workspace memory required.
 *  @param state Result status. The other fields are valid only if, after a call to hipblasLtMatmulAlgoGetHeuristic(), this member is set to ``HIPBLAS_STATUS_SUCCESS``.
 */
typedef struct _hipblasLtMatmulHeuristicResult_t{
  hipblasLtMatmulAlgo_t algo;                      /**<Algo struct*/
#ifdef __cplusplus
  size_t workspaceSize = 0;                        /**<Actual size of workspace memory required.*/
  hipblasStatus_t state = HIPBLAS_STATUS_SUCCESS;  /**<Result status. Other fields are valid only if, after call to hipblasLtMatmulAlgoGetHeuristic(), this member is set to HIPBLAS_STATUS_SUCCESS..*/
  float wavesCount = 1.0;                          /**<Waves count is a device utilization metric. A wavesCount value of 1.0f suggests that when the kernel is launched it will fully occupy the GPU.*/
#else
  size_t workspaceSize;                            /**<Actual size of workspace memory required.*/
  hipblasStatus_t state;                           /**<Result status. Other fields are valid only if, after call to hipblasLtMatmulAlgoGetHeuristic(), this member is set to HIPBLAS_STATUS_SUCCESS..*/
  float wavesCount;                                /**<Waves count is a device utilization metric. A wavesCount value of 1.0f suggests that when the kernel is launched it will fully occupy the GPU.*/
#endif
  int reserved[4];                                 /**<Reserved.*/
} hipblasLtMatmulHeuristicResult_t;
#endif
// clang-format on

#ifdef __cplusplus
extern "C" {
#endif

HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtGetVersion(hipblasLtHandle_t handle, int* version);
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtGetGitRevision(hipblasLtHandle_t handle, char* rev);

HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtGetArchName(char** archName);
/*! \ingroup library_module
 *  \brief Create a hipBLASLt handle
 *
 *  \details
 *  This function initializes the hipBLASLt library and creates a handle to an
 * opaque structure holding the hipBLASLt library context. It allocates light
 * hardware resources on the host and device and must be called prior to making
 * any other hipBLASLt library calls. The hipBLASLt library context is tied to
 * the current ROCm device. To use the library on multiple devices, one
 * hipBLASLt handle should be created for each device.
 *
 *  @param[out]
 *  handle  Pointer to the allocated hipBLASLt handle for the created hipBLASLt
 * context.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS The allocation completed successfully.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p handle == NULL.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t* handle);

/*! \ingroup library_module
 *  \brief Destroy a hipBLASLt handle.
 *
 *  \details
 *  This function releases hardware resources used by the hipBLASLt library.
 *  It is usually the last call with a particular handle to the
 * hipBLASLt library. Because hipblasLtCreate() allocates some internal
 * resources and the release of those resources by calling hipblasLtDestroy()
 * implicitly calls ``hipDeviceSynchronize``, it is recommended to minimize
 * the number of hipblasLtCreate() / hipblasLtDestroy() occurrences.
 *
 *  @param[in]
 *  handle  Pointer to the hipBLASLt handle to be destroyed.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS The hipBLASLt context was successfully
 * destroyed. \retval HIPBLAS_STATUS_NOT_INITIALIZED The hipBLASLt library was
 * not initialized. \retval HIPBLAS_STATUS_INVALID_VALUE \p handle == NULL.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtDestroy(const hipblasLtHandle_t handle);

/*! \ingroup library_module
 *  \brief Set the handle-level target compute-unit (CU / SM) count.
 *
 *  \details
 *  The hipBLASLt analogue of cuBLAS's ``cublasSetSmCountTarget``. The value
 *  hints how many compute units hipBLASLt should target for kernel selection
 *  and persistent-grid sizing on subsequent matmul calls that use this handle.
 *
 *  ``0`` (the default) means "no override; use all CUs the device exposes".
 *  Negative values are rejected with ``HIPBLAS_STATUS_INVALID_VALUE``. A
 *  per-matmul-descriptor (``HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET``) or
 *  per-preference (``HIPBLASLT_MATMUL_PREF_SM_COUNT_TARGET``) attribute, when
 *  set to a non-zero value, takes precedence over this handle-level value.
 *
 *  The user must ensure thread safety when modifying handle state from
 *  multiple threads, the same as for any other handle-mutating helper.
 *
 *  @param[in]
 *  handle           hipBLASLt library context.
 *  @param[in]
 *  smCountTarget    target CU/SM count; ``0`` for "use all CUs".
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         value stored.
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null / uninitialized.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE   \p smCountTarget is negative.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtSetSmCountTarget(hipblasLtHandle_t handle,
                                          int32_t           smCountTarget);

/*! \ingroup library_module
 *  \brief Return the handle-level target compute-unit (CU / SM) count.
 *
 *  \details
 *  Returns the value previously programmed via ``hipblasLtSetSmCountTarget``.
 *  Equivalent to cuBLAS's ``cublasGetSmCountTarget``.
 *
 *  @param[in]
 *  handle           hipBLASLt library context.
 *  @param[out]
 *  smCountTarget    receives the previously stored value (``0`` if never set).
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         value returned.
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null / uninitialized.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE   \p smCountTarget is null.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtGetSmCountTarget(hipblasLtHandle_t handle,
                                          int32_t*          smCountTarget);

/*! \ingroup library_module
 *  \brief Set the handle-level uniform-summation-order request.
 *
 *  \details
 *  Enables or disables uniform summation order for subsequent GEMMs on
 *  this handle. ``0`` off, ``1`` on. The default is ``1``, except on gfx11,
 *  gfx120x, and gfx942, where it is ``0``. See
 *  ``HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT``. In a build without
 *  rocRoller, a routed Stream-K kernel is rejected when this request is on
 *  and its grid does not divide the output tiles. A kernel whose grid divides
 *  the tiles, and a data-parallel rocRoller kernel, still run.
 *
 *  @param[in]
 *  handle                     hipBLASLt library context.
 *  @param[in]
 *  uniformSummationOrder      ``0`` (off) or ``1`` (on).
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         value stored.
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null / uninitialized.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE   \p uniformSummationOrder is not ``0`` or ``1``.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtSetUniformSummationOrder(hipblasLtHandle_t handle,
                                                  int32_t           uniformSummationOrder);

/*! \ingroup library_module
 *  \brief Return the handle-level uniform-summation-order request.
 *
 *  \details
 *  Returns the value previously programmed via
 *  ``hipblasLtSetUniformSummationOrder``, or the device default if never set.
 *
 *  @param[in]
 *  handle                     hipBLASLt library context.
 *  @param[out]
 *  uniformSummationOrder      receives the previously stored value (the device default if never set).
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         value returned.
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null / uninitialized.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE   \p uniformSummationOrder is null.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtGetUniformSummationOrder(hipblasLtHandle_t handle,
                                                  int32_t*          uniformSummationOrder);

/*! \ingroup library_module
 *  \brief Drain the post-GEMM check-numerics flag without destroying the handle.
 *
 *  \details
 *  When \c HIPBLASLT_CHECK_NUMERICS is set, this function performs a
 *  device-wide synchronize, reads the persistent NaN flag, and resets it.
 *  The matmul \c call_id of the FIRST scanned NaN observed since the
 *  previous drain (or handle creation) is written to \p first_nan_call_id
 *  if non-null. Zero means no NaN was observed in that window. Frameworks
 *  (e.g. PyTorch) call this to obtain a result without relying on the
 *  handle destructor (which may not run if the process is killed).
 *
 *  When the env var is not set, the function is a no-op and returns
 *  \c HIPBLAS_STATUS_SUCCESS with \p *first_nan_call_id set to 0.
 *
 *  @param[in]
 *  handle Pointer to the allocated hipBLASLt handle.
 *  @param[out]
 *  first_nan_call_id Optional. If non-null, receives the call_id of the
 *  first NaN seen in this drain window (0 = none).
 *
 *  \retval HIPBLAS_STATUS_SUCCESS Drain completed (or scanning disabled).
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtCheckNumericsDrain(hipblasLtHandle_t handle,
                                            uint32_t*         first_nan_call_id);

#if HIPBLASLT_HAS_GEMM_A2A_FUSION
/*! \ingroup library_module
 *  \brief Size of the flag region one rank of a device communicator needs.
 *
 *  \details
 *  Each rank owns one flag region of this size, which the caller allocates and every peer then
 *  addresses; see ``hipblasLtSetDeviceComm``. The size is a property of the kernels the library
 *  was built with, so query it rather than hard-coding it.
 *
 *  @param[in]
 *  nChannels   number of independent channels the region holds; at least ``1``.
 *  @param[out]
 *  bytes       receives the region's size in bytes.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       \p bytes holds the size.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p nChannels is zero or \p bytes is NULL.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtDeviceCommFlagBytes(uint32_t nChannels, size_t* bytes);

/*! \ingroup library_module
 *  \brief Register this handle's view of a device communicator.
 *
 *  \details
 *  A collective fused epilogue or prologue needs to know which rank it is, how many peers it has,
 *  and where each peer's flag region lives. This call records all three. The caller allocates
 *  the flag regions and makes them addressable across the group, with whatever transport it
 *  already uses for the receive buffers or peer B: RCCL symmetric windows
 *  (``ncclGetPeerDevicePointer``), rocSHMEM (``rocshmem_ptr``), or HIP IPC. The library performs
 *  no rendezvous, allocation or mapping of its own, and the same entry point serves ranks that
 *  are threads of one process and ranks that are separate processes.
 *
 *  Each rank owns one region of ``hipblasLtDeviceCommFlagBytes(nChannels)`` bytes, holding
 *  \p nChannels independent channels. A region must
 *
 *  - be resident on its owner's device, and allocated fine-grained or uncached
 *    (``hipDeviceMallocFinegrained``, ``hipDeviceMallocUncached``, or a VMM allocation of type
 *    ``hipMemAllocationTypeUncached``): peers write it (copy engines or kernel stores) while
 *    the owner's kernel polls it;
 *  - be aligned to ``HIPBLASLT_DEVICE_COMM_FLAG_ALIGNMENT`` bytes;
 *  - be zero-filled, and every write to it complete, before the first collective that uses it;
 *  - not be written by the caller while a collective that uses it is in flight on any rank.
 *    The kernel sets each flag back to zero when a collective completes, so another handle
 *    can register the same region later. If a collective does not complete, stop all ranks
 *    and zero-fill the region again before a handle registers it; and
 *  - outlive every handle that registered it, and every collective launched on those handles.
 *
 *  Every rank must register with the same \p world and \p nChannels, and \p peerFlags must
 *  name the same regions on every rank, each as addressed from that rank's process. The
 *  library checks only that this rank's own entry is device memory on the handle's device; it
 *  cannot verify the rest. A mismatch does not return an error: a peer can write past the end
 *  of a smaller region and corrupt memory on the GPU that owns it.
 *
 *  Registration may be made at most once per handle, which makes \p world immutable: \p world
 *  participates in solution selection, so changing communicators means destroying the handle.
 *  Registration is optional but is not a fallback - a collective stage on a handle with no
 *  communicator fails at ``hipblasLtMatmul`` rather than degrading to an unfused GEMM.
 *
 *  @param[in]
 *  handle      hipBLASLt library context. Must not already carry a communicator.
 *  @param[in]
 *  rank        this rank's index; must be less than \p world.
 *  @param[in]
 *  world       number of ranks in the group; ``1`` to ``HIPBLASLT_DEVICE_COMM_MAX_WORLD``.
 *  @param[in]
 *  nChannels   number of independent channels in each region, one per concurrent operation.
 *              Must be at least ``1``. See ``HIPBLASLT_FUSION_COMM_CHANNEL``.
 *  @param[in]
 *  peerFlags   host array of \p world pointers in rank order; entry ``j`` is the address, from
 *              this rank's device, of rank ``j``'s flag region, and entry \p rank is this rank's
 *              own. Peer entries must already be accessible from this rank's device, through
 *              peer access, an IPC mapping, or a VMM access descriptor. The library copies the
 *              entries, so the array need not outlive the call.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         the communicator is registered on this handle.
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null / uninitialized.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE   \p rank is not less than \p world, \p world is outside
 *                                         its range, \p nChannels is zero, \p peerFlags or one of
 *                                         its entries is NULL or misaligned, or this handle
 *                                         already carries a communicator.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtSetDeviceComm(hipblasLtHandle_t handle,
                                       uint32_t          rank,
                                       uint32_t          world,
                                       uint32_t          nChannels,
                                       void* const*      peerFlags);
#endif

/*! \ingroup library_module
 *  \brief Create a matrix layout descriptor.
 *
 *  \details
 *  This function creates a matrix layout descriptor by allocating the memory
 * needed to hold its opaque structure.
 *
 *  @param[out]
 *  matLayout Pointer to the structure holding the matrix layout descriptor
 * created by this function. See \ref hipblasLtMatrixLayout_t.
 *  @param[in]
 *  type Enumerant that specifies the data precision for the matrix layout
 * descriptor created by this function. See hipDataType.
 *  @param[in]
 *  rows Number of rows of the matrix.
 *  @param[in]
 *  cols Number of columns of the matrix.
 *  @param[in]
 *  ld The leading dimension of the matrix. In column major layout, this is the
 * number of elements to jump to reach the next column. Therefore, ld >= m (number of
 * rows).
 *
 *  This function accepts any \p rows, \p cols, and \p ld, but a matmul refuses values of
 *  2^32 or more; see \ref hipblasLtMatrixLayoutAttribute_t.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If the descriptor was created successfully.
 *  \retval HIPBLAS_STATUS_ALLOC_FAILED If the memory could not be allocated.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixLayoutCreate(
    hipblasLtMatrixLayout_t* matLayout, hipDataType type, uint64_t rows, uint64_t cols, int64_t ld);

/*! \ingroup library_module
 *  \brief Create a grouped matrix layout descriptor
 *
 *  \details
 *  Creates a layout whose batch mode is ``HIPBLASLT_BATCH_MODE_GROUPED``. Each of the
 *  ``groupCount`` groups has its own shape, read on the device when ``hipblasLtMatmul`` runs.
 *  In grouped mode, the matrix arguments of ``hipblasLtMatmul`` are device arrays of
 *  ``groupCount`` pointers.
 *
 *  The kernels receive each group's M, N, K, and leading dimensions as 32-bit unsigned
 *  integers, so every value must be less than 2^32. The library does not check the values
 *  it reads from the device arrays or the leading dimension, and a larger value is undefined
 *  behavior. Arrays of the default
 *  ``HIPBLASLT_INTEGER_WIDTH_32`` cannot hold such a value; the limit matters for
 *  ``HIPBLASLT_INTEGER_WIDTH_64`` arrays and for the ``HIPBLASLT_MATRIX_LAYOUT_ROWS``,
 *  ``_COLS``, and ``_LD`` values used when an array is NULL.
 *
 *  @param[out]
 *  matLayout Pointer to the grouped layout descriptor.
 *  @param[in]
 *  type Data type of every group's matrix.
 *  @param[in]
 *  groupCount Number of groups, on the host.
 *  @param[in]
 *  rowsArray Device array of ``groupCount`` row counts, or NULL to use the
 *  ``HIPBLASLT_MATRIX_LAYOUT_ROWS`` attribute for every group.
 *  @param[in]
 *  colsArray Device array of column counts, or NULL to use ``HIPBLASLT_MATRIX_LAYOUT_COLS``.
 *  @param[in]
 *  ldArray Device array of leading dimensions, or NULL to use ``HIPBLASLT_MATRIX_LAYOUT_LD``.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If the descriptor was created successfully.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE If ``groupCount`` is negative.
 *  \retval HIPBLAS_STATUS_ALLOC_FAILED If the memory could not be allocated.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtGroupedMatrixLayoutCreate(hipblasLtMatrixLayout_t* matLayout,
                                                   hipDataType              type,
                                                   int                      groupCount,
                                                   const void*              rowsArray,
                                                   const void*              colsArray,
                                                   const void*              ldArray);

/*! \ingroup library_module
 *  \brief Destroy a matrix layout descriptor
 *
 *  \details
 *  This function destroys a previously created matrix layout descriptor object.
 *
 *  @param[in]
 *  matLayout Pointer to the structure holding the matrix layout descriptor to
 *  be destroyed by this function. see \ref hipblasLtMatrixLayout_t.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If the operation was successful.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixLayoutDestroy(const hipblasLtMatrixLayout_t matLayout);

/*! \ingroup library_module
 *  \brief  Set an attribute for a matrix descriptor.
 *
 *  \details
 *  This function sets the value of the specified attribute belonging to a
 * previously created matrix descriptor.
 *
 *  @param[in]
 *  matLayout  Pointer to the previously created structure holding the matrix
 *  descriptor queried by this function. See \ref hipblasLtMatrixLayout_t.
 *  @param[in]
 *  attr    The attribute that will be set by this function. See \ref
 * hipblasLtMatrixLayoutAttribute_t.
 *  @param[in]
 *  buf  The value to which the specified attribute should be set.
 *  @param[in]
 *  sizeInBytes Size of the buf buffer (in bytes) for verification.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If the attribute was set successfully.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE If \p buf is NULL or \p sizeInBytes
 * doesn't match the size of the internal storage for the selected attribute.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixLayoutSetAttribute(hipblasLtMatrixLayout_t          matLayout,
                                                  hipblasLtMatrixLayoutAttribute_t attr,
                                                  const void*                      buf,
                                                  size_t                           sizeInBytes);

/*! \ingroup library_module
 *  \brief Query an attribute from a matrix descriptor.
 *
 *  \details
 *  This function returns the value of the queried attribute belonging to a
 * previously created matrix descriptor.
 *
 *  @param[in]
 *  matLayout  Pointer to the previously created structure holding the matrix
 * descriptor queried by this function. See \ref hipblasLtMatrixLayout_t.
 *  @param[in]
 *  attr        The attribute that will be retrieved by this function. See
 * \ref hipblasLtMatrixLayoutAttribute_t.
 *  @param[out]
 *  buf         Memory address containing the attribute value retrieved by this
 * function.
 *  @param[in]
 *  sizeInBytes Size of the \p buf buffer (in bytes) for verification.
 *  @param[out]
 *  sizeWritten Valid only when the return value is HIPBLAS_STATUS_SUCCESS. If
 * sizeInBytes is non-zero, then sizeWritten is the number of bytes actually
 * written. If sizeInBytes is 0, then sizeWritten is the number of bytes needed
 * to write the full contents.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       If the attribute's value was successfully
 * written to user memory. \retval HIPBLAS_STATUS_INVALID_VALUE If \p
 * sizeInBytes is 0 and \p sizeWritten is NULL, or if \p sizeInBytes is non-zero
 * and \p buf is NULL, or \p sizeInBytes doesn't match the size of the internal storage
 * for the selected attribute.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixLayoutGetAttribute(hipblasLtMatrixLayout_t          matLayout,
                                                  hipblasLtMatrixLayoutAttribute_t attr,
                                                  void*                            buf,
                                                  size_t                           sizeInBytes,
                                                  size_t*                          sizeWritten);

/*! \ingroup library_module
 *  \brief Create a matrix multiply descriptor.
 *
 *  \details
 *  This function creates a matrix multiply descriptor by allocating the memory
 * needed to hold its opaque structure.
 *
 *  @param[out]
 *  matmulDesc  Pointer to the structure holding the matrix multiply descriptor
 * created by this function. See \ref hipblasLtMatmulDesc_t.
 *  @param[in]
 *  computeType  Enumerant that specifies the data precision for the matrix
 * multiply descriptor this function creates. See hipblasComputeType_t.
 *  @param[in]
 *  scaleType  Enumerant that specifies the data precision for the matrix
 * transform descriptor this function creates. See hipDataType.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If the descriptor was created successfully.
 *  \retval HIPBLAS_STATUS_ALLOC_FAILED If the memory could not be allocated.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulDescCreate(hipblasLtMatmulDesc_t* matmulDesc,
                                          hipblasComputeType_t   computeType,
                                          hipDataType            scaleType);

/*! \ingroup library_module
 *  \brief Destroy a matrix multiply descriptor.
 *
 *  \details
 *  This function destroys a previously created matrix multiply descriptor
 * object.
 *
 *  @param[in]
 *  matmulDesc  Pointer to the structure holding the matrix multiply descriptor
 *  to be destroyed by this function. See \ref hipblasLtMatmulDesc_t.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If operation was successful.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulDescDestroy(const hipblasLtMatmulDesc_t matmulDesc);

/*! \ingroup library_module
 *  \brief  Set attribute to a matrix multiply descriptor.
 *
 *  \details
 *  This function sets the value of the specified attribute belonging to a
 * previously created matrix multiply descriptor.
 *
 *  @param[in]
 *  matmulDesc  Pointer to the previously created structure holding the matrix
 * multiply descriptor queried by this function. See \ref hipblasLtMatmulDesc_t.
 *  @param[in]
 *  attr    The attribute that will be set by this function. See \ref
 * hipblasLtMatmulDescAttributes_t.
 *  @param[in]
 *  buf  The value to which the specified attribute should be set.
 *  @param[in]
 *  sizeInBytes Size of the buf buffer (in bytes) for verification.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If the attribute was set successfully.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE If \p buf is NULL or \p sizeInBytes
 * doesn't match the size of the internal storage for the selected attribute.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulDescSetAttribute(hipblasLtMatmulDesc_t           matmulDesc,
                                                hipblasLtMatmulDescAttributes_t attr,
                                                const void*                     buf,
                                                size_t                          sizeInBytes);

/*! \ingroup library_module
 *  \brief Query attribute from a matrix multiply descriptor.
 *
 *  \details
 *  This function returns the value of the queried attribute belonging to a
 * previously created matrix multiply descriptor.
 *
 *  @param[in]
 *  matmulDesc  Pointer to the previously created structure holding the matrix
 * multiply descriptor queried by this function. See \ref hipblasLtMatmulDesc_t.
 *  @param[in]
 *  attr        The attribute that will be retrieved by this function. See
 * \ref hipblasLtMatmulDescAttributes_t.
 *  @param[out]
 *  buf         Memory address containing the attribute value retrieved by this
 * function.
 *  @param[in]
 *  sizeInBytes Size of the \p buf buffer (in bytes) for verification.
 *  @param[out]
 *  sizeWritten Valid only when the return value is HIPBLAS_STATUS_SUCCESS. If
 * sizeInBytes is non-zero, then sizeWritten is the number of bytes actually
 * written. If sizeInBytes is 0, then sizeWritten is the number of bytes needed
 * to write the full contents.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       If the attribute's value was successfully
 * written to user memory. \retval HIPBLAS_STATUS_INVALID_VALUE If \p
 * sizeInBytes is 0 and \p sizeWritten is NULL, or if \p sizeInBytes is non-zero
 * and \p buf is NULL, or \p sizeInBytes doesn't match the size of the internal storage
 * for the selected attribute.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulDescGetAttribute(hipblasLtMatmulDesc_t           matmulDesc,
                                                hipblasLtMatmulDescAttributes_t attr,
                                                void*                           buf,
                                                size_t                          sizeInBytes,
                                                size_t*                         sizeWritten);

#if HIPBLASLT_HAS_GEMM_A2A_FUSION
/*! \ingroup library_module
 *  \brief Create a fusion descriptor.
 *
 *  \details
 *  Creates an empty fusion descriptor. Select a stage with ``hipblasLtFusionAddEpilogue`` or
 *  ``hipblasLtFusionAddPrologue``, configure it with ``hipblasLtFusionSetAttribute``, and attach
 *  it to a matmul descriptor through ``HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE`` or
 *  ``HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE`` respectively.
 *
 *  @param[out]
 *  desc  receives the created descriptor.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the descriptor was created.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null.
 *  \retval HIPBLAS_STATUS_ALLOC_FAILED  the descriptor could not be allocated.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtFusionCreate(hipblasLtFusionDescriptor_t* desc);

/*! \ingroup library_module
 *  \brief Select a fused epilogue stage on a descriptor.
 *
 *  \details
 *  Appends \p epilogue to the descriptor's stages. Every stage belongs to a family, derived from
 *  \p epilogue rather than declared by the caller, and each family defines which of its stages
 *  may be combined and in what order. A stage that does not compose with those already present
 *  is rejected here rather than at launch. See \ref hipblasLtFuseableEpilogue_t for the
 *  per-family rules.
 *
 *  @param[in]
 *  desc      the descriptor to add to.
 *  @param[in]
 *  epilogue  the stage to select.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the stage was added.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null, \p epilogue is unrecognized, \p epilogue
 *                                       is already present, it does not compose with the
 *                                       stages already on the descriptor, or the descriptor
 *                                       holds prologue stages.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtFusionAddEpilogue(hipblasLtFusionDescriptor_t desc,
                                           hipblasLtFuseableEpilogue_t epilogue);

/*! \ingroup library_module
 *  \brief Select a fused prologue stage on a descriptor.
 *
 *  \details
 *  Appends \p prologue to the descriptor's stages, as ``hipblasLtFusionAddEpilogue`` does for an
 *  epilogue stage. A descriptor carrying prologue stages is attached through
 *  ``HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE``. See \ref hipblasLtFuseablePrologue_t for the
 *  per-family rules.
 *
 *  @param[in]
 *  desc      the descriptor to add to.
 *  @param[in]
 *  prologue  the stage to select.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the stage was added.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null, \p prologue is unrecognized, \p prologue
 *                                       is already present, it does not compose with the stages
 *                                       already on the descriptor, or the descriptor holds
 *                                       epilogue stages.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtFusionAddPrologue(hipblasLtFusionDescriptor_t desc,
                                           hipblasLtFuseablePrologue_t prologue);

/*! \ingroup library_module
 *  \brief Set a parameter of a fused stage.
 *
 *  \details
 *  Stage parameters travel with the stage that consumes them, so they are set here rather than on
 *  the matmul descriptor. Which attributes apply, and which of them are required, follows from
 *  the stages added to \p desc; see \ref hipblasLtFusionAttribute_t. An array-valued
 *  attribute takes the address of a host array together with the size of all of its elements,
 *  and the library copies the entries, so the caller's array need not outlive the call.
 *
 *  @param[in]
 *  desc         the descriptor to configure.
 *  @param[in]
 *  attr         which parameter to set.
 *  @param[in]
 *  buf          the value to set. Must not be null.
 *  @param[in]
 *  sizeInBytes  size of \p buf. Must be at least the attribute's element size, and for an
 *               array-valued attribute an exact multiple of it.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the value was stored.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc or \p buf is null, \p attr is unrecognized,
 *                                       \p sizeInBytes does not match the attribute, or the
 *                                       value is outside the attribute's accepted range.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtFusionSetAttribute(hipblasLtFusionDescriptor_t desc,
                                            hipblasLtFusionAttribute_t  attr,
                                            const void*                 buf,
                                            size_t                      sizeInBytes);

/*! \ingroup library_module
 *  \brief Destroy a fusion descriptor.
 *
 *  \details
 *  Releases the descriptor. Any matmul descriptor still referencing it must not be used
 *  afterwards. Destroying the descriptor does not touch the memory its attributes named, which
 *  stays the caller's to free.
 *
 *  @param[in]
 *  desc  the descriptor to destroy. Passing NULL is not an error.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS the descriptor was destroyed.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtFusionDestroy(hipblasLtFusionDescriptor_t desc);
#endif

/*! \ingroup library_module
 *  \brief Create a preference descriptor.
 *
 *  \details
 *  This function creates a matrix multiply heuristic search preferences
 * descriptor by allocating the memory needed to hold its opaque structure.
 *
 *  @param[out]
 *  pref  Pointer to the structure holding the matrix multiply preferences
 * descriptor created by this function. see \ref hipblasLtMatmulPreference_t.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         If the descriptor was created
 * successfully. \retval HIPBLAS_STATUS_ALLOC_FAILED    If memory could not be
 * allocated.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulPreferenceCreate(hipblasLtMatmulPreference_t* pref);

/*! \ingroup library_module
 *  \brief Destroy a preference descriptor.
 *
 *  \details
 *  This function destroys a previously created matrix multiply preferences
 * descriptor object.
 *
 *  @param[in]
 *  pref  Pointer to the structure holding the matrix multiply preferences
 * descriptor to be destroyed by this function. See \ref
 * hipblasLtMatmulPreference_t.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If operation was successful.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulPreferenceDestroy(const hipblasLtMatmulPreference_t pref);

/*! \ingroup library_module
 *  \brief Set attribute in a preference descriptor.
 *
 *  \details
 *  This function sets the value of the specified attribute belonging to a
 * previously created matrix multiply preferences descriptor.
 *
 *  @param[in]
 *  pref        Pointer to the previously created structure holding the matrix
 * multiply preferences descriptor queried by this function. See \ref
 * hipblasLtMatmulPreference_t.
 *  @param[in]
 *  attr        The attribute that will be set by this function. See \ref
 * hipblasLtMatmulPreferenceAttributes_t.
 *  @param[in]
 *  buf         The value to which the specified attribute should be set.
 *  @param[in]
 *  sizeInBytes Size of the \p buf buffer (in bytes) for verification.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS If the attribute was set successfully.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE If \p buf is NULL or \p sizeInBytes
 * doesn't match the size of the internal storage for the selected attribute.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulPreferenceSetAttribute(hipblasLtMatmulPreference_t           pref,
                                                      hipblasLtMatmulPreferenceAttributes_t attr,
                                                      const void*                           buf,
                                                      size_t sizeInBytes);

/*! \ingroup library_module
 *  \brief Query attribute from a preference descriptor.
 *
 *  \details
 *  This function returns the value of the queried attribute belonging to a
 * previously created matrix multiply heuristic search preferences descriptor.
 *
 *  @param[in]
 *  pref        Pointer to the previously created structure holding the matrix
 * multiply heuristic search preferences descriptor queried by this function.
 * See \ref hipblasLtMatmulPreference_t.
 *  @param[in]
 *  attr        The attribute that will be retrieved by this function. See
 * \ref hipblasLtMatmulPreferenceAttributes_t.
 *  @param[out]
 *  buf         Memory address containing the attribute value retrieved by this
 * function.
 *  @param[in]
 *  sizeInBytes Size of the \p buf buffer (in bytes) for verification.
 *  @param[out]
 *  sizeWritten Valid only when the return value is HIPBLAS_STATUS_SUCCESS. If
 * sizeInBytes is non-zero, then sizeWritten is the number of bytes actually
 * written. If sizeInBytes is 0, then sizeWritten is the number of bytes needed
 * to write the full contents.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       If the attribute's value was successfully
 * written to user memory. \retval HIPBLAS_STATUS_INVALID_VALUE If \p
 * sizeInBytes is 0 and \p sizeWritten is NULL, or if \p sizeInBytes is non-zero
 * and \p buf is NULL, or \p sizeInBytes doesn't match the size of the internal storage
 * for the selected attribute.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmulPreferenceGetAttribute(hipblasLtMatmulPreference_t           pref,
                                                      hipblasLtMatmulPreferenceAttributes_t attr,
                                                      void*                                 buf,
                                                      size_t  sizeInBytes,
                                                      size_t* sizeWritten);

/*! \ingroup library_module
 *  \brief Retrieve the possible algorithms.
 *
 *  \details
 *  This function retrieves the possible algorithms for the matrix multiply
 * operation hipblasLtMatmul() with the given input matrices A, B, and
 * C, and the output matrix D. The output is placed in ``heuristicResultsArray``
 * in order of increasing estimated compute time. Note that the wall duration
 * increases if the ``requestedAlgoCount`` increases. For a problem (other than a grouped
 * one) with a size or leading dimension, or, for a batch count above 1, a batch stride, of
 * 2^32 elements or more, it returns ``HIPBLAS_STATUS_SUCCESS`` with \p returnAlgoCount set
 * to 0; see \ref hipblasLtMatrixLayoutAttribute_t.
 *
 *  @param[in]
 *  handle                  Pointer to the allocated hipBLASLt handle for the
 * hipBLASLt context. See \ref hipblasLtHandle_t.
 *  @param[in]
 *  matmulDesc              Handle to a previously created matrix multiplication
 * descriptor of type \ref hipblasLtMatmulDesc_t.
 *  @param[in]
 *  Adesc,Bdesc,Cdesc,Ddesc Handles to the previously created matrix layout
 * descriptors of the type \ref hipblasLtMatrixLayout_t.
 *  @param[in]
 *  pref                    Pointer to the structure holding the heuristic
 * search preferences descriptor. See \ref hipblasLtMatmulPreference_t.
 *  @param[in]
 *  requestedAlgoCount      Size of the \p heuristicResultsArray (in elements).
 * This is the requested maximum number of algorithms to return.
 *  @param[out]
 *  heuristicResultsArray[] Array containing the algorithm heuristics and
 * associated runtime characteristics returned by this function, in order
 * of increasing estimated compute time.
 *  @param[out]
 *  returnAlgoCount         Number of algorithms returned by this function. This
 * is the number of \p heuristicResultsArray elements written.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS           If query was successful. Inspect
 * ``heuristicResultsArray[0 to (returnAlgoCount -1)].state`` for the status of the
 * results. \retval HIPBLAS_STATUS_NOT_SUPPORTED     If no heuristic function is
 * available for current configuration. \retval HIPBLAS_STATUS_INVALID_VALUE If
 * \p requestedAlgoCount is less than or equal to zero.
 */
HIPBLASLT_EXPORT
hipblasStatus_t
    hipblasLtMatmulAlgoGetHeuristic(hipblasLtHandle_t                handle,
                                    hipblasLtMatmulDesc_t            matmulDesc,
                                    hipblasLtMatrixLayout_t          Adesc,
                                    hipblasLtMatrixLayout_t          Bdesc,
                                    hipblasLtMatrixLayout_t          Cdesc,
                                    hipblasLtMatrixLayout_t          Ddesc,
                                    hipblasLtMatmulPreference_t      pref,
                                    int                              requestedAlgoCount,
                                    hipblasLtMatmulHeuristicResult_t heuristicResultsArray[],
                                    int*                             returnAlgoCount);

/*! \ingroup library_module
 *  \brief Compute a matrix multiplication on the described inputs.
 *
 *  \details
 *  This function computes the matrix multiplication of matrices A and B to
 * produce the output matrix D, according to the following operation: \p D = \p
 * alpha*( \p A *\p B) + \p beta*( \p C ), where \p A, \p B, and \p C are input
 * matrices, and \p alpha and \p beta are input scalars. Note: This function
 * supports both in-place matrix multiplication (``C == D`` and ``Cdesc == Ddesc``) and
 * out-of-place matrix multiplication (``C != D``, both matrices must have the same
 * data type, number of rows, number of columns, batch size, and memory order).
 * In the out-of-place case, the leading dimension of ``C`` can be different from
 * the leading dimension of ``D``. Specifically, the leading dimension of ``C`` can be 0
 * to achieve row or column broadcast. If ``Cdesc`` is omitted, this function
 * assumes it to be equal to ``Ddesc``.
 *
 *  @param[in]
 *  handle                  Pointer to the allocated hipBLASLt handle for the
 * hipBLASLt context. See \ref hipblasLtHandle_t.
 *  @param[in]
 *  matmulDesc              Handle to a previously created matrix multiplication
 * descriptor of type \ref hipblasLtMatmulDesc_t.
 *  @param[in]
 *  alpha,beta              Pointers to the scalars used in the multiplication.
 *  @param[in]
 *  Adesc,Bdesc,Cdesc,Ddesc Handles to the previously created matrix layout
 * descriptors of the type \ref hipblasLtMatrixLayout_t.
 *  @param[in]
 *  A,B,C                   Pointers to the GPU memory associated with the
 * corresponding descriptors \p Adesc, \p Bdesc, and \p Cdesc.
 *  @param[out]
 *  D                       Pointer to the GPU memory associated with the
 * descriptor \p Ddesc.
 *  @param[in]
 *  algo                    Handle for matrix multiplication algorithm to be
 * used. See \ref hipblasLtMatmulAlgo_t. When NULL, an implicit heuristics query
 * with default search preferences will be performed to determine the actual
 * algorithm to use. If no algorithm supports the problem, the call returns
 * HIPBLAS_STATUS_NOT_SUPPORTED, except for a block-scaled problem that rocRoller
 * generates kernels for, which returns HIPBLAS_STATUS_INTERNAL_ERROR.
 *  @param[in]
 *  workspace               Pointer to the workspace buffer allocated in the GPU
 * memory. Pointer must be 16B aligned (that is, the lowest 4 bits of the address must
 * be 0).
 *  @param[in]
 *  workspaceSizeInBytes    Size of the workspace. Native kernels use at most
 * ``UINT32_MAX`` (4 GiB - 1) bytes of it; FP64/FP32 emulation can use more.
 *  @param[in]
 *  stream                  The HIP stream where all GPU work is
 * submitted.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
 * successfully. \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an
 * execution error from the device. \retval HIPBLAS_STATUS_ARCH_MISMATCH     If
 * the configured operation cannot be run using the selected device. \retval
 * HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the
 * selected device doesn't support the configured operation. \retval
 * HIPBLAS_STATUS_INVALID_VALUE     If the parameters are unexpectedly NULL, in
 * conflict, or in an impossible configuration. For example, when
 * workspaceSizeInBytes is less than the workspace required by the configured algorithm.
 *  \retval HIPBLAS_STATUS_INTERNAL_ERROR    If a size or leading dimension, or, for a batch
 * count above 1, a batch stride, of a non-grouped problem is 2^32 elements or more (see
 * \ref hipblasLtMatrixLayoutAttribute_t), or if another internal step fails.
 *  \retval HIBLAS_STATUS_NOT_INITIALIZED    If the hipBLASLt handle has not been
 * initialized.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatmul(hipblasLtHandle_t            handle,
                                hipblasLtMatmulDesc_t        matmulDesc,
                                const void*                  alpha,
                                const void*                  A,
                                hipblasLtMatrixLayout_t      Adesc,
                                const void*                  B,
                                hipblasLtMatrixLayout_t      Bdesc,
                                const void*                  beta,
                                const void*                  C,
                                hipblasLtMatrixLayout_t      Cdesc,
                                void*                        D,
                                hipblasLtMatrixLayout_t      Ddesc,
                                const hipblasLtMatmulAlgo_t* algo,
                                void*                        workspace,
                                size_t                       workspaceSizeInBytes,
                                hipStream_t                  stream);

/** Create a new matrix transform operation descriptor.
 *
 * \retval     HIPBLAS_STATUS_ALLOC_FAILED  If memory could not be allocated.
 * \retval     HIPBLAS_STATUS_SUCCESS       If the descriptor was created successfully.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixTransformDescCreate(hipblasLtMatrixTransformDesc_t* transformDesc,
                                                   hipDataType                     scaleType);

/** Destroy a matrix transform operation descriptor.
 *
 * \retval     HIPBLAS_STATUS_SUCCESS  If the operation was successful.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixTransformDescDestroy(hipblasLtMatrixTransformDesc_t transformDesc);

/** Set a matrix transform operation descriptor attribute.
 *
 * \param[in]  transformDesc  The descriptor.
 * \param[in]  attr           The attribute.
 * \param[in]  buf            Memory address containing the new value.
 * \param[in]  sizeInBytes    Size of the buf buffer for verification (in bytes).
 *
 * \retval     HIPBLAS_STATUS_INVALID_VALUE  If buf is NULL or sizeInBytes doesn't match the size of the internal storage for
 *                                          the selected attribute.
 * \retval     HIPBLAS_STATUS_SUCCESS        If the attribute was set successfully.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixTransformDescSetAttribute( //
    hipblasLtMatrixTransformDesc_t           transformDesc,
    hipblasLtMatrixTransformDescAttributes_t attr,
    const void*                              buf,
    size_t                                   sizeInBytes);

/*! \ingroup library_module
 *  \brief Gets the matrix transform attribute.
 *  \details Gets the attribute from the matrix transform operation descriptor.
 *
 * @param[in]  transformDesc  The descriptor.
 * @param[in]  attr           The attribute.
 * @param[out] buf            Memory address containing the new value.
 * @param[in]  sizeInBytes    Size of the buf buffer for verification (in bytes).
 * @param[out] sizeWritten    Only valid when return value is HIPBLAS_STATUS_SUCCESS. If sizeInBytes is non-zero, the number
 * of bytes actually written. If sizeInBytes is 0, the number of bytes needed to write the full contents.
 *
 * \retval HIPBLAS_STATUS_INVALID_VALUE  If sizeInBytes is 0 and sizeWritten is NULL, or sizeInBytes is non-zero
 *                                          and buf is NULL, or sizeInBytes doesn't match the size of the internal storage for
 *                                          the selected attribute.
 * \retval HIPBLAS_STATUS_SUCCESS        If the attribute's value was successfully written to user memory.
 */
HIPBLASLT_EXPORT
hipblasStatus_t
    hipblasLtMatrixTransformDescGetAttribute(hipblasLtMatrixTransformDesc_t           transformDesc,
                                             hipblasLtMatrixTransformDescAttributes_t attr,
                                             void*                                    buf,
                                             size_t                                   sizeInBytes,
                                             size_t*                                  sizeWritten);

/*! \ingroup library_module
 *  \brief Matrix layout conversion helper.
 *  \details
 *   The matrix layout conversion helper (``C = alpha * op(A) + beta * op(B)``),
 * can be used to change the memory order of the data or to scale and shift the values.
 *
 *   It also packs a 4096-row MXFP6 operand with ``K = 65536`` on gfx950: its data from
 * ``HIPBLASLT_ORDER_COL`` to ``HIPBLASLT_ORDER_COL256_R128_P16_EXT`` (same type, shape and
 * leading dimension in Adesc and Cdesc), and its scales to
 * ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT`` (see
 * ``HIPBLASLT_MATRIX_TRANSFORM_DESC_C_SCALE_MODE_EXT``). It also places such an operand for the
 * near-die GEMM: data from ``HIPBLASLT_ORDER_COL256_R128_P48_EXT`` to
 * ``HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT`` (A) or
 * ``HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT`` (B), and A's scales from
 * ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT`` to
 * ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT``, writing only the bytes those
 * layouts place. A pack reads A and writes C, which must
 * not overlap. It needs ``HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA`` to be ``HIPBLAS_OP_N`` and B
 * to be NULL, does not read alpha or beta, and returns ``HIPBLAS_STATUS_ARCH_MISMATCH`` on other
 * devices. A near-die placement reads ``/sys/module/amdgpu/version`` and returns
 * ``HIPBLAS_STATUS_NOT_SUPPORTED`` without writing C on a driver other than amdgpu 6.19 or 7.1. Any other ``HIPBLASLT_ORDER_COL256_R128_*`` order or
 * block-scale mode, and any other shape, returns ``HIPBLAS_STATUS_INVALID_VALUE``.
 * @param[in]  lightHandle   Pointer to the allocated hipBLASLt handle for the
 * hipBLASLt context. See \ref hipblasLtHandle_t.
 * @param[in]  transformDesc Pointer to the allocated matrix transform descriptor.
 * @param[in]  alpha         Pointer to scalar alpha. Pointer to either the host or device address.
 * @param[in]  A             Pointer to matrix A. Must be a pointer to the device address.
 * @param[in]  Adesc         Pointer to the layout for input matrix A.
 * @param[in]  beta          Pointer to scalar beta. Pointer to either the host or device address.
 * @param[in]  B             Pointer to the layout for matrix B. Must be a pointer to the device address.
 * @param[in]  Bdesc         Pointer to the layout for input matrix B.
 * @param[in]  C             Pointer to matrix C. Must be a pointer to the device address.
 * @param[out] Cdesc         Pointer to the layout for output matrix C.
 * @param[in] stream         The HIP stream where all the GPU work will be submitted.
 *
 * \retval HIPBLAS_STATUS_NOT_INITIALIZED   If the hipBLASLt handle has not been initialized.
 * \retval HIPBLAS_STATUS_INVALID_VALUE     If the parameters are in conflict or in an impossible configuration, for example,
 *                                              when A is not NULL but Adesc is NULL.
 * \retval HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the selected device doesn't support the configured
 *                                              operation.
 * \retval HIPBLAS_STATUS_ARCH_MISMATCH     If the configured operation cannot be run using the selected device.
 * \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an execution error from the device.
 * \retval HIPBLAS_STATUS_SUCCESS           If the operation completed successfully.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtMatrixTransform(hipblasLtHandle_t              lightHandle,
                                         hipblasLtMatrixTransformDesc_t transformDesc,
                                         const void*             alpha, /* host or device pointer */
                                         const void*             A,
                                         hipblasLtMatrixLayout_t Adesc,
                                         const void*             beta, /* host or device pointer */
                                         const void*             B,
                                         hipblasLtMatrixLayout_t Bdesc,
                                         void*                   C,
                                         hipblasLtMatrixLayout_t Cdesc,
                                         hipStream_t             stream);

/*! \ingroup library_module
 *  \brief Create an emulation descriptor.
 *
 *  \details
 *  Creates an emulation descriptor with all settings initialised to their
 *  sentinel values ("inherit from env var").  Configure settings with
 *  ``hipblasLtEmulationDescSetAttribute`` and attach to a matmul descriptor
 *  via ``HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR``.
 *
 *  @param[out] desc  receives the created descriptor.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the descriptor was created.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null.
 *  \retval HIPBLAS_STATUS_ALLOC_FAILED  the descriptor could not be allocated.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtEmulationDescCreate(hipblasLtEmulationDesc_t* desc);

/*! \ingroup library_module
 *  \brief Destroy an emulation descriptor.
 *
 *  \details
 *  Releases the descriptor.  Any matmul descriptor still referencing it must
 *  not be used afterwards.  Passing NULL is not an error.
 *
 *  @param[in] desc  the descriptor to destroy.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS the descriptor was destroyed.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtEmulationDescDestroy(hipblasLtEmulationDesc_t desc);

/*! \ingroup library_module
 *  \brief Set an attribute on an emulation descriptor.
 *
 *  @param[in] desc         the descriptor to configure.
 *  @param[in] attr         which attribute to set (see \ref hipblasLtEmulationDescAttributes_t).
 *  @param[in] buf          pointer to the new value; must not be null.
 *  @param[in] sizeInBytes  size of \p buf in bytes; must match the attribute's type.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the value was stored.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc or \p buf is null, \p attr is unrecognized,
 *                                       \p sizeInBytes does not match the attribute, or the
 *                                       value is outside the attribute's accepted range.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtEmulationDescSetAttribute(hipblasLtEmulationDesc_t          desc,
                                                   hipblasLtEmulationDescAttributes_t attr,
                                                   const void*                        buf,
                                                   size_t                             sizeInBytes);

/*! \ingroup library_module
 *  \brief Get an attribute from an emulation descriptor.
 *
 *  @param[in]  desc         the descriptor to query.
 *  @param[in]  attr         which attribute to retrieve.
 *  @param[out] buf          receives the attribute value.
 *  @param[in]  sizeInBytes  size of \p buf in bytes.
 *  @param[out] sizeWritten  if non-null, receives the number of bytes written.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the value was written to \p buf.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null, \p attr is unrecognized, or
 *                                       \p sizeInBytes is insufficient.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtEmulationDescGetAttribute(hipblasLtEmulationDesc_t          desc,
                                                   hipblasLtEmulationDescAttributes_t attr,
                                                   void*                              buf,
                                                   size_t                             sizeInBytes,
                                                   size_t*                            sizeWritten);

/*! \ingroup library_module
 *  \brief Compute the GPU workspace required by FP64/FP32 emulation for a given problem.
 *
 *  \details
 *  Returns the number of bytes needed in the workspace buffer that must be
 *  passed to \ref hipblasLtMatmul when emulation is active.  The size depends
 *  on the matrix dimensions and on the input precision: the workspace layout
 *  always covers the maximum number of CRT moduli for the requested precision.
 *
 *  The transpose modes for A and B are read from \p matmulDesc
 *  (``HIPBLASLT_MATMUL_DESC_TRANSA`` / ``HIPBLASLT_MATMUL_DESC_TRANSB``); they
 *  do not need to be passed separately.  When \p matmulDesc is NULL both
 *  transposes default to ``HIPBLAS_OP_N``.
 *
 *  Pass the return value to \ref hipblasLtMatmulPreferenceSetAttribute as
 *  \c HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES to guarantee that the
 *  heuristic selects a compatible algorithm, and allocate at least this many
 *  bytes for the workspace pointer supplied to \ref hipblasLtMatmul.
 *
 *  @param[in]  handle           hipBLASLt handle (provides device selection).
 *  @param[in]  matmulDesc       Matmul descriptor carrying emulation settings
 *                               (reads its compute type, the emulation
 *                               descriptor attached via
 *                               ``HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR``,
 *                               and ``HIPBLASLT_MATMUL_DESC_TRANSA`` /
 *                               ``HIPBLASLT_MATMUL_DESC_TRANSB``).  May be NULL
 *                               to use env-var / built-in defaults and
 *                               ``HIPBLAS_OP_N`` transposes.
 *  @param[in]  computeInputType Element precision of the A/B inputs to the
 *                               emulated GEMM.  Only ``HIP_R_64F`` and
 *                               ``HIP_R_32F`` are supported; any other value
 *                               returns 0.
 *  @param[in]  m           Number of rows of op(A) and D.
 *  @param[in]  n           Number of columns of op(B) and D.
 *  @param[in]  k           Shared dimension of op(A) and op(B).
 *  @param[in]  batch_count Number of matrices in the batch.  Currently only
 *                          ``batch_count=1`` is supported; any other value
 *                          returns 0 (reserved for future batched support).
 *
 *  \retval  Workspace size in bytes, or 0 if emulation is not applicable
 *           (device not supported, emulation disabled, unsupported
 *           \p computeInputType, or ``batch_count != 1``).
 */
HIPBLASLT_EXPORT
size_t hipblasLtEmulationWorkspaceSize(hipblasLtHandle_t     handle,
                                       hipblasLtMatmulDesc_t matmulDesc,
                                       hipDataType           computeInputType,
                                       int64_t               m,
                                       int64_t               n,
                                       int64_t               k,
                                       int32_t               batch_count);

#ifdef __cplusplus
}
#endif
