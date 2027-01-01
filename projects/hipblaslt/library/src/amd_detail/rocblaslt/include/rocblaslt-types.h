/* ************************************************************************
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

/*! \file
 * \brief rocblaslt-types.h defines data types used by rocblaslt
 */

#pragma once

#include <array>
#include <hip/hip_bfloat16.h>
#ifndef LEGACY_HIPBLAS_DIRECT
#include <hipblas-common/hipblas-common.h>
#else
#include <hipblas/hipblas.h>
#endif
#include <hipblaslt/hipblaslt.h>
#include <memory>
#include <stddef.h>
#include <stdint.h>
#include <vector>

#include <hipblaslt/hipblaslt-ext.hpp>

// The library compiles in every experimental feature, so it enables the switch.
#ifndef ROCM_ENABLE_EXPERIMENTAL_APIS
#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#endif
#include <hipblaslt/hipblaslt-experimental.h>

#define ROCBLASLT_KERNEL __global__
#define ROCBLASLT_DEVICE_ILF __device__

/* Forward declaration of hipStream_t */
typedef struct ihipStream_t* hipStream_t;

/*! \ingroup types_module
 *  \brief Handle to the rocBLASLt library context queue.
 *
 *  \details
 *  The rocBLASLt handle is a structure holding the rocBLASLt library context.
 * It must be initialized using \ref rocblaslt_create_handle and the returned
 * handle must be passed to all subsequent library function calls. It should be
 * destroyed at the end using \ref rocblaslt_destroy_handle.
 */
typedef struct _rocblaslt_handle* rocblaslt_handle;

/*! \ingroup types_module
 *  \brief Descriptor of the matrix.
 *
 *  \details
 *  The rocBLASLt matrix descriptor is a structure holding all properties of a
 * matrix. It must be initialized using \ref rocblaslt_create_mat_descr and the
 * returned descriptor must be passed to all subsequent library calls that
 * involve the matrix. It should be destroyed at the end using \ref
 * rocblaslt_destroy_mat_descr.
 */
typedef struct _rocblaslt_matrix_layout* rocblaslt_matrix_layout;

/*! \ingroup types_module
 *  \brief Descriptor of the matrix multiplication operation
 *
 *  \details
 *  The rocBLASLt matrix multiplication descriptor is a structure holding
 *  the description of the matrix multiplication operation.
 *  It is initialized with \ref rocblaslt_matmul_desc_create function.
 */
typedef struct _rocblaslt_matmul_desc* rocblaslt_matmul_desc;

/*! \ingroup types_module
 *  \brief Descriptor of the matrix multiplication preference.
 *
 *  \details
 *  It is initialized with \ref rocblaslt_matmul_preference_create function.
 */
typedef struct _rocblaslt_matmul_preference* rocblaslt_matmul_preference;

/*! \ingroup types_module
 *  \brief Descriptor of the matrix multiplication algorithm.
 *
 *  \details
 *  It is initialized with \ref rocblaslt_matmul_algo_get_heuristic function.
 */
// typedef struct _rocblaslt_matmul_algo rocblaslt_matmul_algo;

/*! \ingroup types_module
 *  \brief Descriptor of the heristic result.
 *
 *  \details
 *  It is initialized with \ref rocblaslt_matmul_algo_get_heuristic function.
 */
// typedef struct _rocblaslt_matmul_heuristic_result
// rocblaslt_matmul_heuristic_result;
extern "C" {

/*! \brief Single precision floating point type */
typedef float rocblaslt_float;

typedef hip_bfloat16 rocblaslt_bfloat16;

#ifdef ROCM_USE_FLOAT16
typedef _Float16 rocblaslt_half;
#else
/*! \brief Structure definition for rocblaslt_half */
typedef struct rocblaslt_half
{
    uint16_t data;
} rocblaslt_half;
#endif

typedef struct
{
    uint8_t data;
} rocblaslt_f8_fnuz;

typedef struct
{
    uint8_t data;
} rocblaslt_bf8_fnuz;

typedef struct
{
    uint8_t data;
} rocblaslt_f8;

typedef struct
{
    uint8_t data;
} rocblaslt_bf8;

typedef int8_t  rocblasltInt8;
typedef int32_t rocblasltInt32;

/*! \ingroup types_module
 *  \brief Specify the postprocessing options for the epilogue
 *
 *  \details
 *  The \ref rocblaslt_epilogue indicates the postprocessing for the epilogue.
 */
typedef enum rocblaslt_epilogue_
{
    ROCBLASLT_EPILOGUE_DEFAULT            = 1,
    ROCBLASLT_EPILOGUE_RELU               = 2,
    ROCBLASLT_EPILOGUE_BIAS               = 4,
    ROCBLASLT_EPILOGUE_RELU_BIAS          = 6,
    ROCBLASLT_EPILOGUE_GELU               = 32,
    ROCBLASLT_EPILOGUE_GELU_BIAS          = 36,
    ROCBLASLT_EPILOGUE_RELU_AUX           = 130,
    ROCBLASLT_EPILOGUE_RELU_AUX_BIAS      = 134,
    ROCBLASLT_EPILOGUE_DRELU              = 136,
    ROCBLASLT_EPILOGUE_DRELU_BGRAD        = 152,
    ROCBLASLT_EPILOGUE_GELU_AUX           = 160,
    ROCBLASLT_EPILOGUE_GELU_AUX_BIAS      = 164,
    ROCBLASLT_EPILOGUE_DGELU              = 192,
    ROCBLASLT_EPILOGUE_DGELU_BGRAD        = 208,
    ROCBLASLT_EPILOGUE_BGRADA             = 256,
    ROCBLASLT_EPILOGUE_BGRADB             = 512,
    ROCBLASLT_EPILOGUE_SIGMOID            = 1024,
    ROCBLASLT_EPILOGUE_SWISH_EXT          = 65536,
    ROCBLASLT_EPILOGUE_SWISH_BIAS_EXT     = 65540,
    ROCBLASLT_EPILOGUE_SWISH_AUX_EXT      = 65664,
    ROCBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT = 65668,
    ROCBLASLT_EPILOGUE_CLAMP_EXT          = 131072,
    ROCBLASLT_EPILOGUE_CLAMP_BIAS_EXT     = 131076,
    ROCBLASLT_EPILOGUE_CLAMP_AUX_EXT      = 131200,
    ROCBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT = 131204,
} rocblaslt_epilogue;

/*! \ingroup types_module
 *  \brief Indicates if the pointer is device pointer or host pointer.
 *
 *  \details
 *  The \ref rocblaslt_pointer_mode indicates whether scalar values are passed
 * by reference on the host or device. The \ref rocblaslt_pointer_mode can be
 * changed by rocblaslt_set_pointer_mode(). The currently used pointer mode can
 * be obtained by rocblaslt_get_pointer_mode().
 */
typedef enum rocblaslt_pointer_mode_
{
    rocblaslt_pointer_mode_host   = 0, /**< scalar pointers are in host memory. */
    rocblaslt_pointer_mode_device = 1, /**< scalar pointers are in device memory. */
    rocblaslt_pointer_mode_alpha_device_vector_beta_host
    = 4, /** alpha pointer targets a device memory vector of length equal to the number of rows of matrix D, and beta is a single value in host memory. */
    rocblaslt_pointer_mode_alpha_device_scalar_beta_host_ext
    = 1000 /** alpha pointer targets a single value in device memory, and beta is a single value in host memory. */
} rocblaslt_pointer_mode;

/*! \ingroup types_module
 *  \brief Indicates if layer is active with bitmask.
 *
 *  \details
 *  The \ref rocblaslt_layer_mode bit mask indicates the logging
 * characteristics.
 */
typedef enum rocblaslt_layer_mode
{
    rocblaslt_layer_mode_none                 = 0, /**< layer is not active. */
    rocblaslt_layer_mode_log_error            = 1, /**< layer is in error mode. */
    rocblaslt_layer_mode_log_trace            = 2, /**< layer is in trace mode. */
    rocblaslt_layer_mode_log_hints            = 4, /**< layer is in hints mode. */
    rocblaslt_layer_mode_log_info             = 8, /**< layer is in info mode. */
    rocblaslt_layer_mode_log_api              = 16, /**< layer is in api mode. */
    rocblaslt_layer_mode_log_bench            = 32, /**< layer is in bench mode. */
    rocblaslt_layer_mode_log_profile          = 64, /**< layer is in profile mode. */
    rocblaslt_layer_mode_log_extended_profile = 128, /**< layer is in Extended profile mode. */
} rocblaslt_layer_mode;

/*! \ingroup types_module
 *  \brief Indicates if layer is active with level.
 *
 *  \details
 *  The \ref rocblaslt_layer_level number indicates the logging characteristics.
 *  A higher log level will show logs including the lower log level.
 */
typedef enum rocblaslt_layer_level
{
    rocblaslt_layer_level_none      = 0, /**< layer is not active. */
    rocblaslt_layer_level_log_error = 1, /**< layer is in error mode. */
    rocblaslt_layer_level_log_trace = 2, /**< layer is in trace mode. */
    rocblaslt_layer_level_log_hints = 3, /**< layer is in hints mode. */
    rocblaslt_layer_level_log_info  = 4, /**< layer is in info mode. */
    rocblaslt_layer_level_log_api   = 5, /**< layer is in api mode. */
} rocblaslt_layer_level;

/*! \ingroup types_module
 *  \brief List of rocblaslt status codes definition.
 *
 *  \details
 *  This is a list of the \ref rocblaslt_status types that are used by the
 * rocBLASLt library.
 */
typedef enum rocblaslt_status_
{
    rocblaslt_status_success                 = 0, /**< success. */
    rocblaslt_status_invalid_handle          = 1, /**< handle not initialized, invalid or null. */
    rocblaslt_status_not_implemented         = 2, /**< function is not implemented. */
    rocblaslt_status_invalid_pointer         = 3, /**< invalid pointer parameter. */
    rocblaslt_status_invalid_size            = 4, /**< invalid size parameter. */
    rocblaslt_status_memory_error            = 5, /**< failed memory allocation, copy, dealloc. */
    rocblaslt_status_internal_error          = 6, /**< other internal library failure. */
    rocblaslt_status_invalid_value           = 7, /**< invalid value parameter. */
    rocblaslt_status_arch_mismatch           = 8, /**< device arch is not supported. */
    rocblaslt_status_zero_pivot              = 9, /**< encountered zero pivot. */
    rocblaslt_status_not_initialized         = 10, /**< descriptor has not been initialized. */
    rocblaslt_status_type_mismatch           = 11, /**< index types do not match. */
    rocblaslt_status_requires_sorted_storage = 12, /**< sorted storage required. */
    rocblaslt_status_continue                = 13, /**< nothing preventing function to proceed. */
    rocblaslt_status_not_supported           = 14  /**< no algorithm supports the problem. */
} rocblaslt_status;

/*! \ingroup types_module
 *  \brief Bitmask controlling the post-GEMM NaN-check feature.
 *
 *  Set the env var \c HIPBLASLT_CHECK_NUMERICS to one of these values to
 *  enable scanning of every \c hipblasLtMatmul output (D) for NaN. The env
 *  var also accepts case-insensitive words: "none"/"off", "info", "warn".
 */
typedef enum hipblaslt_check_numerics_mode_
{
    hipblaslt_check_numerics_mode_no_check = 0, /**< feature disabled (default). */
    hipblaslt_check_numerics_mode_info     = 1, /**< always print check results. */
    hipblaslt_check_numerics_mode_warn     = 2, /**< print only when NaN is found. */
} hipblaslt_check_numerics_mode;

/*! \ingroup types_module
 *  \brief Specify the compute precision modes of the matrix
 *
 *  \details
 */
typedef enum rocblaslt_compute_type_
{
    rocblaslt_compute_f16          = 0, /**< 16-bit floating-point precision. */
    rocblaslt_compute_f16_pedantic = 1, /**< compute will be exactly 16-bit precision */
    rocblaslt_compute_f32          = 2, /**< 32-bit floating-point precision. */
    rocblaslt_compute_f32_pedantic = 3, /**< compute will be exactly 32-bit precision */
    rocblaslt_compute_f32_fast_f16
    = 4, /**< F16 compute for 16-bit input and 32-bit output matrices */
    rocblaslt_compute_f32_fast_bf16
    = 5, /**< BF16 compute for 16-bit input and 32-bit output matrices */
    rocblaslt_compute_f32_fast_xf32 = 6, /**< XF32 compute for 32-bit input and output matrices */
    rocblaslt_compute_f64           = 7, /**< 64-bit floating-point precision. */
    rocblaslt_compute_f64_pedantic  = 8, /**< compute will be exactly 64-bit precision */
    rocblaslt_compute_i32           = 9, /**< 32-bit integer precision. */
    rocblaslt_compute_i32_pedantic  = 10, /**< compute will be exactly 32-bit integer precision */
    rocblaslt_compute_f32_fast_f8_fnuz  = 100, /**< 32-bit input can use fp8 compute */
    rocblaslt_compute_f32_fast_bf8_fnuz = 101, /**< 32-bit input can use bf8 compute */
    rocblaslt_compute_f32_fast_f8bf8_fnuz
    = 102, /**< 32-bit input can use fp8 for A and bf8 for B compute */
    rocblaslt_compute_f32_fast_bf8f8_fnuz
    = 103, /**< 32-bit input can use bf8 for A and fp8 for B compute */
    rocblaslt_compute_f32_fast_f8  = 104, /**< 32-bit input can use fp8 compute */
    rocblaslt_compute_f32_fast_bf8 = 105, /**< 32-bit input can use bf8 compute */
    rocblaslt_compute_f32_fast_f8bf8
    = 106, /**< 32-bit input can use fp8 for A and bf8 for B compute */
    rocblaslt_compute_f32_fast_bf8f8
    = 107, /**< 32-bit input can use bf8 for A and fp8 for B compute */
    rocblaslt_compute_f64_emulated_fixedpoint
    = 200, /**< FP64 GEMM emulated with INT8 fixed-point arithmetic (Ozaki Scheme II).
                Must match HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT. */
    rocblaslt_compute_f32_emulated_fixedpoint
    = 201, /**< FP32 GEMM emulated with INT8 fixed-point arithmetic (Ozaki Scheme II).
                Must match HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT. */
} rocblaslt_compute_type;

/*! \brief Internal emulation strategy.
 *
 *  Mirrors ``hipblasEmulationStrategy_t``, which only exists in hipblas-common >= 1.5.0. The
 *  library uses this enum so that it builds, and emulation still works (through the
 *  environment variables and the ``int32_t`` strategy attribute), against older
 *  hipblas-common releases. */
typedef enum rocblaslt_emulation_strategy_
{
    rocblaslt_emulation_strategy_default
    = 0, /**< Use the process-wide default. Must match HIPBLAS_EMULATION_STRATEGY_DEFAULT. */
    rocblaslt_emulation_strategy_performant
    = 1, /**< Emulate only when predicted faster. Must match HIPBLAS_EMULATION_STRATEGY_PERFORMANT. */
    rocblaslt_emulation_strategy_eager
    = 2, /**< Always emulate when supported. Must match HIPBLAS_EMULATION_STRATEGY_EAGER. */
} rocblaslt_emulation_strategy;

#if HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES
static_assert(static_cast<int>(rocblaslt_compute_f64_emulated_fixedpoint)
                  == static_cast<int>(HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT),
              "rocblaslt_compute_f64_emulated_fixedpoint out of sync with hipblas-common");
static_assert(static_cast<int>(rocblaslt_compute_f32_emulated_fixedpoint)
                  == static_cast<int>(HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT),
              "rocblaslt_compute_f32_emulated_fixedpoint out of sync with hipblas-common");
static_assert(static_cast<int>(rocblaslt_emulation_strategy_default)
                  == static_cast<int>(HIPBLAS_EMULATION_STRATEGY_DEFAULT),
              "rocblaslt_emulation_strategy_default out of sync with hipblas-common");
static_assert(static_cast<int>(rocblaslt_emulation_strategy_performant)
                  == static_cast<int>(HIPBLAS_EMULATION_STRATEGY_PERFORMANT),
              "rocblaslt_emulation_strategy_performant out of sync with hipblas-common");
static_assert(static_cast<int>(rocblaslt_emulation_strategy_eager)
                  == static_cast<int>(HIPBLAS_EMULATION_STRATEGY_EAGER),
              "rocblaslt_emulation_strategy_eager out of sync with hipblas-common");
#endif

/*! \ingroup types_module
 *  \brief Specify the additional attributes of a matrix descriptor
 *
 *  \details
 *  The rocblaslt_matrix_layout_attribute is used in the
 *  \ref rocblaslt_matrix_layout_set_attribute and \ref
 * rocblaslt_matrix_layout_get_attribute functions
 */
typedef enum rocblaslt_matrix_layout_attribute_
{
    ROCBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 0, /**< number of matrices in a batch. */
    ROCBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
    = 1, /**< stride between consecutive matrices in a batch expressed in terms
            of matrix elements. */
    ROCBLASLT_MATRIX_LAYOUT_TYPE       = 2,
    ROCBLASLT_MATRIX_LAYOUT_ORDER      = 3,
    ROCBLASLT_MATRIX_LAYOUT_ROWS       = 4,
    ROCBLASLT_MATRIX_LAYOUT_COLS       = 5,
    ROCBLASLT_MATRIX_LAYOUT_LD         = 6,
    ROCBLASLT_MATRIX_LAYOUT_BATCH_MODE = 7,
    ROCBLASLT_MATRIX_LAYOUT_OFFSET     = 8,
    ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY                   = 9,
    ROCBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY                   = 10,
    ROCBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY                     = 11,
    ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH = 12,
    ROCBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH       = 13,
    ROCBLASLT_MATRIX_LAYOUT_MAX                                  = 14
} rocblaslt_matrix_layout_attribute;

typedef enum
{
    /** Column-major
   *
   * Leading dimension is the stride (in elements) to the beginning of next column in memory.
   */
    ROCBLASLT_ORDER_COL = 0,
    /** Row major
   *
   * Leading dimension is the stride (in elements) to the beginning of next row in memory.
   */
    ROCBLASLT_ORDER_ROW = 1,
} rocblasLtOrder_t;

/*! \ingroup types_module
 *  \brief Specify the additional attributes of a matrix multiplication
 * descriptor
 *
 *  \details
 *  The rocblaslt_matmul_descr_attribute_ is used in the
 *  \ref rocblaslt_matmul_descr_set_attribute and \ref
 * rocblaslt_matmul_descr_get_attribute functions
 */
typedef enum rocblaslt_matmul_desc_attributes_
{
    ROCBLASLT_MATMUL_DESC_TRANSA                     = 0,
    ROCBLASLT_MATMUL_DESC_TRANSB                     = 1,
    ROCBLASLT_MATMUL_DESC_EPILOGUE                   = 2,
    ROCBLASLT_MATMUL_DESC_BIAS_POINTER               = 3,
    ROCBLASLT_MATMUL_DESC_BIAS_DATA_TYPE             = 4,
    ROCBLASLT_MATMUL_DESC_A_SCALE_POINTER            = 5,
    ROCBLASLT_MATMUL_DESC_B_SCALE_POINTER            = 6,
    ROCBLASLT_MATMUL_DESC_C_SCALE_POINTER            = 7,
    ROCBLASLT_MATMUL_DESC_D_SCALE_POINTER            = 8,
    ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER = 9,
    ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER       = 10,
    ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD            = 11,
    ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE  = 12,
    ROCBLASLT_MATMUL_DESC_POINTER_MODE               = 13,
    ROCBLASLT_MATMUL_DESC_AMAX_D_POINTER             = 14,
    ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE     = 22,
    ROCBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE          = 23,
    ROCBLASLT_MATMUL_DESC_FAST_ACCUM                 = 25,
    ROCBLASLT_MATMUL_DESC_A_SCALE_MODE               = 31,
    ROCBLASLT_MATMUL_DESC_B_SCALE_MODE               = 32,
    ROCBLASLT_MATMUL_DESC_SM_COUNT_TARGET            = 33,
    ROCBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE         = 34,
    ROCBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE          = 35,
    ROCBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT   = 100,
    ROCBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT,
    ROCBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT,
    ROCBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT,
    ROCBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT = 104,
    ROCBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT = 105,
    ROCBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT         = 107,
    ROCBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR        = 109,
    ROCBLASLT_MATMUL_DESC_MAX,
    ROCBLASLT_MATMUL_DESC_FUSED_EPILOGUE = HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
    ROCBLASLT_MATMUL_DESC_FUSED_PROLOGUE = HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE,
} rocblaslt_matmul_desc_attributes;

/*! \ingroup types_module
 *  \brief Specify the matrix multiplication preference attributes.
 *
 *  \details
 *  The \ref rocblaslt_matmul_preference_attributes is used in the
 *  \ref rocblaslt_matmul_preference_get_attribute and \ref
 * rocblaslt_matmul_preference_set_attribute functions.
 */
typedef enum rocblaslt_matmul_preference_attributes_
{
    ROCBLASLT_MATMUL_PREF_SEARCH_MODE         = 0,
    ROCBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,
    ROCBLASLT_MATMUL_PREF_SM_COUNT_TARGET     = 2,
    ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS       = 3,
    ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS       = 4,
    ROCBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM     = 5,
    ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT       = 100,
    ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT       = 101,
    ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT = 102,
    ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT = 103,
    ROCBLASLT_MATMUL_PREF_MAX
} rocblaslt_matmul_preference_attributes;

/********************************************************************************
 * \brief rocblaslt_matmul_algo holds the description of the matrix
 * multiplication algorithm.
 *
 * It must match hipblasLtMatmulAlgo_t byte for byte: the library converts
 * between the two with reinterpret_cast. Read and write the fields only through
 * rocblaslt_algo_fields.hpp, which documents what each byte holds.
 *******************************************************************************/
typedef struct _rocblaslt_matmul_algo
{
    uint8_t  data[8]             = {0}; // build index (bytes 0-3), flags and adaptive-SM tag
    uint64_t uid                 = 0; // SolutionUID, valid only when data[4] bit 1 is set
    size_t   max_workspace_bytes = 0;
} rocblaslt_matmul_algo;

// Check each field's offset, not only the total size. From Dec 2022 to Feb 2025
// the two structs had the same size but max_workspace_bytes at different
// offsets, and a size-only check did not catch it.
static_assert(sizeof(hipblasLtMatmulAlgo_t) == 24, "hipblasLtMatmulAlgo_t must stay 24 bytes");
static_assert(sizeof(rocblaslt_matmul_algo) == sizeof(hipblasLtMatmulAlgo_t),
              "rocblaslt_matmul_algo struct does not match size of hipblasLtMatmulAlgo_t");
static_assert(offsetof(rocblaslt_matmul_algo, data) == offsetof(hipblasLtMatmulAlgo_t, data),
              "rocblaslt_matmul_algo::data must start where hipblasLtMatmulAlgo_t::data does");
static_assert(offsetof(rocblaslt_matmul_algo, uid) == 8,
              "rocblaslt_matmul_algo::uid must be bytes 8-15 of hipblasLtMatmulAlgo_t::data");
static_assert(offsetof(rocblaslt_matmul_algo, max_workspace_bytes)
                  == offsetof(hipblasLtMatmulAlgo_t, max_workspace_bytes),
              "max_workspace_bytes offset differs between rocblaslt_matmul_algo and "
              "hipblasLtMatmulAlgo_t");
static_assert(offsetof(hipblasLtMatmulAlgo_t, max_workspace_bytes) == 16,
              "hipblasLtMatmulAlgo_t::max_workspace_bytes must stay at offset 16");

/********************************************************************************
 * \brief rocblaslt_matmul_heuristic holds the configured matrix
 * multiplication algorithm descriptor and its runtime properties.
 *******************************************************************************/
typedef struct _rocblaslt_matmul_heuristic_result
{
    rocblaslt_matmul_algo algo;
    size_t                workspaceSize = 0;
    rocblaslt_status      state         = rocblaslt_status_success;
    float                 wavesCount    = 1.0;
    int                   reserved[4];
} rocblaslt_matmul_heuristic_result;

typedef struct _rocblaslt_solutions
{
    rocblaslt_matmul_heuristic_result* heuristicResults;
    int                                algoCount;
} rocblaslt_solutions;

typedef struct _rocblaslt_matrix_transform_desc
{
    hipDataType            scaleType;
    hipblasLtPointerMode_t pointerMode{HIPBLASLT_POINTER_MODE_HOST};
    hipblasOperation_t     opA{HIPBLAS_OP_N};
    hipblasOperation_t     opB{HIPBLAS_OP_N};
} rocblaslt_matrix_transform_desc;
}

namespace rocblaslt
{
    namespace adaptive_sm
    {
        class Launch;
    }
}

/********************************************************************
 * RocblasltContractionProblem captures the arguments for a GEMM-like *
 * contraction problem, to be passed to runContractionProblem.      *
 ********************************************************************/
struct RocblasltContractionProblem
{
    enum class ScalingFormat
    {
        None = 0,
        Scalar,
        Vector,
        Block_32_UE8M0,
        Block_16_UE8M0,
        Block_32_UE4M3,
        Block_16_UE4M3,
        Block_32_UE5M3,
        Block_16_UE5M3,
        Block_32_UE8M0_32_8_EXT,
        // w4a16: dense [M][ceil(K/G)] scales; _ZP adds packed int4 zero-points.
        // Scale type must equal B's (validateW4A16Args).
        Block_32_BF16,
        Block_64_BF16,
        Block_128_BF16,
        Block_32_BF16_ZP,
        Block_64_BF16_ZP,
        Block_128_BF16_ZP,
        Block_32_F16,
        Block_64_F16,
        Block_128_F16,
        Block_32_F16_ZP,
        Block_64_F16_ZP,
        Block_128_F16_ZP,
        // E8M0 per 32 K elements, shuffled in 128-row by 4-K-block tiles.
        Block_32_UE8M0_128_4_EXT,
        // E8M0 per 128 elements along K (1x128 blocks), packed like Block_32_UE8M0.
        Block_128_UE8M0,
    };

    hipblasOperation_t trans_a;
    hipblasOperation_t trans_b;

    // The RocblasltContractionProblem data members should exactly match
    // Tensile's parameter types, even if rocBLAS uses differently
    // sized or signed types. The constructors should convert rocBLAS
    // types into the corresponding Tensile types stored in this class.
    size_t m;
    size_t n;
    size_t k;

    const void* alpha;
    // When certain features (e.g., scaleAlphaVec) require overriding alpha to a constant 1.0,
    // we must ensure the backing storage outlives the scope that constructs the problem.
    // ASAN caught a stack-use-after-return where alpha pointed to a stack-local buffer.
    // This owned buffer is used to hold such overridden alpha values.
    // NOTE: sized to 16 bytes to hold any supported scalar type representation.
    std::array<int8_t, 16> alpha_owned = {0};
    // Same for beta. A stored problem must not keep the caller's scalar pointer:
    // scaleAlphaVec points alpha at a stack temporary, and a later heuristic
    // reads both scalars again.
    std::array<int8_t, 16> beta_owned = {0};

    hipDataType        a_type;
    const void*        A;
    const void* const* batch_A;
    size_t             row_stride_a;
    size_t             col_stride_a;
    size_t             batch_stride_a;
    int64_t            batch_offset_a;

    hipDataType        b_type;
    const void*        B;
    const void* const* batch_B;
    size_t             row_stride_b;
    size_t             col_stride_b;
    size_t             batch_stride_b;
    int64_t            batch_offset_b;

    const void* beta;

    hipDataType        c_type;
    const void*        C;
    const void* const* batch_C;
    size_t             row_stride_c;
    size_t             col_stride_c;
    size_t             batch_stride_c;
    int64_t            batch_offset_c;

    hipDataType  d_type;
    void*        D;
    void* const* batch_D;
    size_t       row_stride_d;
    size_t       col_stride_d;
    size_t       batch_stride_d;
    int64_t      batch_offset_d;

    void*        E;
    void* const* batch_E;
    size_t       row_stride_e;
    size_t       col_stride_e;
    size_t       batch_stride_e;

    size_t batch_count;
    bool   strided_batch;
    bool   grouped_gemm;
    bool   gradient;

    rocblaslt_compute_type compute_type;
    hipDataType            scale_type;

    const void*   bias;
    const void*   scaleA;
    const void*   scaleB;
    const void*   scaleC;
    const void*   scaleD;
    const void*   scaleE;
    const void*   scaleAlphaVec;
    // scaleAlphaVec aliases alpha for both device pointer modes. This flag
    // distinguishes a single per-tensor scalar from the existing row vector.
    bool          deviceScalarAlpha = false;
    ScalingFormat scaleAType;
    ScalingFormat scaleBType;

    hipDataType        bias_type;
    hipDataType        aux_type;
    rocblaslt_epilogue epilogue;
    void*              amaxD;
    void*              workspace;
    size_t             workspaceSize;
    float              act0;
    float              act1;

    hipStream_t stream;
    void*       Synchronizer;
    // Stream-K flag region, private to this (stream, problem index) pair. Not a
    // constructor parameter: the object API builds the problem before it knows
    // its stream, so this is assigned once the stream is available rather than
    // threaded through a 60-argument constructor that every caller spells out.
    // HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT. Set after construction, like streamKFlags.
    int32_t     int4EncodingA = 0;
    // HIPBLASLT_MATMUL_DESC_FAST_ACCUM, set post-construction on every path that has a
    // descriptor. It selects the library variant, so solution search needs it too.
    bool        fastAccum = true;
    // Second D buffer: every D tile is also stored there (OutputPeerD kernels only).
    void*       dPeer = nullptr;
    void*       streamKFlags = nullptr;
    bool        swizzleA;
    bool        swizzleB;
    hipblasLtBatchMode_t batchMode;   
    int32_t bias_stride; 
    // Mirrors HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT. Forwarded
    // into ContractionProblemParameters::setStreamKTileSchedulingMode by
    // tensile_host.cpp so that ContractionSolution::solve can populate
    // StreamKSettings::streamKTileSchedulingMode. Tri-state:
    //   0 = OFF  (default; SK3 static unless sm_count_target > 0),
    //   1 = ON   (SK4 dynamic per-XCD work-queue on SK5 kernels),
    //   2 = AUTO (always delegate to origami::streamk::select_hybrid_mode;
    //             sm_count_target <= 0 means contention is unknown).
    // Ignored for non-StreamK=5 solutions.
    int32_t streamk_tile_scheduling_ext = 0;
    // Effective sm_count_target after the (pref > desc > handle)
    // precedence resolution. 0 = "use all CUs the device exposes".
    int32_t sm_count_target = 0;
    // Effective uniform-summation-order request after first-on-wins
    // (preference true, desc==1, handle==1) resolution. 0 = off (default),
    // 1 = on. Forwarded into ContractionProblemParameters::setUniformSummationOrder
    // by tensile_host.cpp.
    int32_t uniform_summation_order = 0;
    // The C API launch's adaptive state (null: none), set post-construction.
    // runContractionProblem forwards its probe target into
    // ContractionProblemParameters::setOccupancyProbe, re-selects a tagged
    // heuristic algo under its hint and sets its `probed`.
    rocblaslt::adaptive_sm::Launch* adaptive_launch = nullptr;
    // sm_count_target came from the adaptive estimator rather than the user.
    bool adaptive_sm_count = false;

    // The six below are set post-construction, not through the constructor.
    // fused_epilogue, fused_prologue, fused_a2a_peer_flag and fused_a2a_direct are
    // non-owning.
    const struct hipblasLtExperimentalFusionDescriptor* fused_epilogue      = nullptr;
    const struct hipblasLtExperimentalFusionDescriptor* fused_prologue      = nullptr;
    uint32_t                                            fused_a2a_world     = 0;
    uint32_t                                            fused_a2a_rank      = 0;
    void* const*                                        fused_a2a_peer_flag = nullptr;
    const bool*                                         fused_a2a_direct    = nullptr;

    // The bias type used when the caller leaves it HIPBLASLT_DATATYPE_INVALID.
    static hipDataType defaultBiasType(hipDataType            a_type,
                                       hipDataType            b_type,
                                       hipDataType            d_type,
                                       rocblaslt_compute_type compute_type);
    // Bytes of a scaleAlphaVec or outer-vector scaleA/scaleB element: the Tensile compute type,
    // which widens an f16 compute type to f32.
    static size_t scaleVectorElementBytes(rocblaslt_compute_type compute_type);

    // gemm_ex
    // gemm_strided_batched_ex
    // Value-initializing this builds a problem the host unit tests can fill
    // without calling the out-of-line constructor.
    RocblasltContractionProblem() = default;

    RocblasltContractionProblem(hipblasOperation_t     trans_a,
                                hipblasOperation_t     trans_b,
                                int64_t                m,
                                int64_t                n,
                                int64_t                k,
                                const void*            alpha,
                                hipDataType            a_type,
                                const void*            A,
                                const void* const*     batch_A,
                                int64_t                ld_a,
                                int64_t                batch_stride_a,
                                int64_t                batch_offset_a,
                                hipDataType            b_type,
                                const void*            B,
                                const void* const*     batch_B,
                                int64_t                ld_b,
                                int64_t                batch_stride_b,
                                int64_t                batch_offset_b,
                                const void*            beta,
                                hipDataType            c_type,
                                const void*            C,
                                const void* const*     batch_C,
                                int64_t                ld_c,
                                int64_t                batch_stride_c,
                                int64_t                batch_offset_c,
                                hipDataType            d_type,
                                void*                  D,
                                void* const*           batch_D,
                                int64_t                ld_d,
                                int64_t                batch_stride_d,
                                int64_t                batch_offset_d,
                                void*                  E,
                                void* const*           batch_E,
                                int64_t                ld_e,
                                int64_t                batch_stride_e,
                                int64_t                batch_count,
                                bool                   strided_batch,
                                bool                   grouped_gemm,
                                bool                   gradient,
                                rocblaslt_compute_type compute_type,
                                hipDataType            scale_type,
                                const void*            bias,
                                const void*            scaleA,
                                const void*            scaleB,
                                const void*            scaleC,
                                const void*            scaleD,
                                const void*            scaleE,
                                const void*            scaleAlphaVec,
                                ScalingFormat          scaleAType,
                                ScalingFormat          scaleBType,
                                hipDataType            bias_type,
                                hipDataType            aux_type,
                                rocblaslt_epilogue     epilogue,
                                void*                  amaxD,
                                void*                  workspace,
                                size_t                 workspaceSize,
                                float                  act0,
                                float                  act1,
                                hipStream_t            stream,
                                void*                  Synchronizer,
                                bool                   swizzleA,
                                bool                   swizzleB,
                                hipblasLtBatchMode_t   batchMode,
                                int32_t                bias_stride,
                                int32_t                streamk_tile_scheduling_ext = 0,
                                int32_t                sm_count_target         = 0,
                                int32_t                uniform_summation_order = 0);
};

// Fields of hipblasLtExperimentalFusionDescriptor, flattened for this layer.
struct RocblasltFusionInfo
{
    enum class Mode
    {
        Disabled,
        GemmA2A,
        A2AGemm,
    };

    Mode                                     mode             = Mode::Disabled;
    const hipblasLtExperimentalSdmaQueue_t*  a2aSdmaQueues    = nullptr;
    void* const*                             a2aRecvPtrs      = nullptr;
    void* const*                             a2aPeerBPtrs     = nullptr;
    size_t                                   a2aPeerBCount    = 0;
    void*                                    a2aStagingBuffer = nullptr;
    bool                                     a2aStagingKeep   = false;
    int64_t                                  a2aExtent        = 0;
    hipblasLtExperimentalA2ACompletionMode_t a2aCompletionMode
        = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
    uint32_t commChannel = 0;
    // A descriptor carries stages of the side it is not attached to, or both
    // sides carry an all-to-all.
    bool misattached = false;
};

// Returns false when both descriptors are nullptr.
bool rocblaslt_resolve_fusion(const struct hipblasLtExperimentalFusionDescriptor* epilogue,
                              const struct hipblasLtExperimentalFusionDescriptor* prologue,
                              RocblasltFusionInfo&                                out);

// Returns false unless prob requests a fused all-to-all.
inline bool rocblaslt_resolve_fused_a2a(const RocblasltContractionProblem& prob,
                                        RocblasltFusionInfo&               out)
{
    return rocblaslt_resolve_fusion(prob.fused_epilogue, prob.fused_prologue, out)
           && out.mode != RocblasltFusionInfo::Mode::Disabled;
}

// Every rejection is reported as rocblaslt_status_invalid_value.
rocblaslt_status rocblaslt_validate_fusion_dispatch(rocblaslt_handle        handle,
                                                    rocblaslt_matmul_desc   matmulDesc,
                                                    rocblaslt_matrix_layout matB,
                                                    rocblaslt_matrix_layout matD);

namespace rocblaslt
{

    enum class RocGemmType
    {
        ROCBLASLT_GEMM             = 1,
        ROCBLASLT_GROUPED_GEMM     = 2,
        ROCBLASLT_GEMMTYPE_UNKNOWN = 3
    };

    class RocGemmProblemTypeV2
    {
    public:
        hipblasOperation_t     op_a;
        hipblasOperation_t     op_b;
        hipDataType            type_a;
        hipDataType            type_b;
        hipDataType            type_c;
        hipDataType            type_d;
        rocblaslt_compute_type type_compute;
        hipblasLtOrder_t       order_a;
        hipblasLtOrder_t       order_b;
        // Mirrors GemmProblemType::GemmProblemTypeImpl, which is
        // reinterpret_cast to this; keep the two field lists identical.
        int32_t int4_encoding_a = 0;
    };

    class RocGemmEpilogueV2
    {
    public:
        rocblaslt_epilogue                         mode           = ROCBLASLT_EPILOGUE_DEFAULT;
        hipDataType                                bias_data_type = HIPBLASLT_DATATYPE_INVALID;
        hipDataType                                aux_data_type  = HIPBLASLT_DATATYPE_INVALID;
        int                                        aux_ld         = 0;
        int                                        aux_stride     = 0;
        RocblasltContractionProblem::ScalingFormat scaling_a_type
            = RocblasltContractionProblem::ScalingFormat::None;
        RocblasltContractionProblem::ScalingFormat scaling_b_type
            = RocblasltContractionProblem::ScalingFormat::None;
        float act0 = 0.f;
        float act1 = 0.f;
    };

    class RocTuningV2
    {
    public:
        uint16_t gsu = 0;
        int16_t  wgm = 0;
    };

    struct RocGemmInputsV2
    {
        void* a     = nullptr;
        void* b     = nullptr;
        void* c     = nullptr;
        void* d     = nullptr;
        void* alpha = nullptr;
        void* beta  = nullptr;
        // Epilogue inputs
        void* bias          = nullptr;
        void* scaleA        = nullptr;
        void* scaleB        = nullptr;
        void* scaleC        = nullptr;
        void* scaleD        = nullptr;
        void* scaleE        = nullptr;
        void* scaleAlphaVec = nullptr;
        void* aux           = nullptr;
        void* amaxD         = nullptr;
        void* dPeer         = nullptr;
        // Keep this layout in sync with hipblaslt_ext::GemmInputs::GemmInputsImpl.
        bool deviceScalarAlpha = false;
    };
} // End of namespace rocblaslt
