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

#pragma once

#include "auxiliary.hpp"
#include "handle.h"
#include "mx_scale_format.hpp"
#include "utility.hpp"

#include <cstdint>
#include <limits>

/*******************************************************************************
 * Clamp Workspace Size
 * Kernels and helper kernels address the workspace with 32-bit byte offsets
 * and buffer sizes, so a larger workspace cannot be used. A workspace size or
 * limit is a ceiling, so larger values (e.g. SIZE_MAX for "no limit") are
 * clamped.
 ******************************************************************************/
constexpr size_t rocblaslt_max_workspace_bytes = std::numeric_limits<uint32_t>::max();

inline size_t clampWorkspaceSize(const char* func, size_t workspaceBytes)
{
    if(workspaceBytes <= rocblaslt_max_workspace_bytes)
        return workspaceBytes;
    log_hints(func,
              "workspace size",
              workspaceBytes,
              "clamped to the maximum of",
              rocblaslt_max_workspace_bytes,
              "bytes");
    return rocblaslt_max_workspace_bytes;
}

/// Scale type named by a w4a16 mode, or HIPBLASLT_DATATYPE_INVALID.
inline hipDataType w4a16ScaleType(RocblasltContractionProblem::ScalingFormat format)
{
    using Format = RocblasltContractionProblem::ScalingFormat;
    switch(format)
    {
    case Format::Block_32_BF16:
    case Format::Block_64_BF16:
    case Format::Block_128_BF16:
    case Format::Block_32_BF16_ZP:
    case Format::Block_64_BF16_ZP:
    case Format::Block_128_BF16_ZP:
        return HIP_R_16BF;
    case Format::Block_32_F16:
    case Format::Block_64_F16:
    case Format::Block_128_F16:
    case Format::Block_32_F16_ZP:
    case Format::Block_64_F16_ZP:
    case Format::Block_128_F16_ZP:
        return HIP_R_16F;
    default:
        return HIPBLASLT_DATATYPE_INVALID;
    }
}

/// w4a16 checks shared by rocblaslt_matmul_valid_args and the ext setProblem paths.
/// Returns rocblaslt_status_continue if not w4a16 or valid.
inline rocblaslt_status
    validateW4A16Args(hipDataType                                typeA,
                      hipDataType                                typeB,
                      RocblasltContractionProblem::ScalingFormat scaleAType,
                      const void*                                scaleA,
                      int64_t                                    numBatchesA,
                      int64_t                                    rowsA,
                      int64_t                                    lda)
{
    // int4 A and a group A-scale only make sense together.
    const bool int4A       = (typeA == HIP_R_4I);
    const bool blockScaleA = isW4A16ScaleFormat(scaleAType);
    if(int4A != blockScaleA)
    {
        log_error(__func__,
                  "w4a16 requires HIP_R_4I matrix A together with a "
                  "HIPBLASLT_MATMUL_MATRIX_SCALE_VEC*_{16BF,16F}[_ZP]_EXT A scale mode; "
                  "got a_type=",
                  static_cast<int>(typeA),
                  " scaleAType=",
                  rocblaslt_scaling_format_to_string(scaleAType));
        return rocblaslt_status_invalid_value;
    }
    if(int4A && scaleA == nullptr)
    {
        log_error(__func__, "w4a16 requires a non-null A scale pointer");
        return rocblaslt_status_invalid_pointer;
    }
    // Only scales of B's type are implemented.
    if(int4A && w4a16ScaleType(scaleAType) != typeB)
    {
        log_error(__func__,
                  "w4a16 A scale mode names scale type ",
                  static_cast<int>(w4a16ScaleType(scaleAType)),
                  " but matrix B is type ",
                  static_cast<int>(typeB),
                  "; the scale type must equal B's");
        return rocblaslt_status_invalid_value;
    }
    // The scale tensor has no batch dimension.
    if(int4A && numBatchesA > 1)
    {
        log_error(
            __func__, "w4a16 does not support batch_count > 1 yet (got ", numBatchesA, ")");
        return rocblaslt_status_not_implemented;
    }
    // Kernels step A rows by lda >> 3 dwords.
    if(int4A && (lda < rowsA || lda % 8 != 0))
    {
        log_error(__func__,
                  "w4a16 requires lda >= rows of A and lda % 8 == 0; lda",
                  lda,
                  "rows_A",
                  rowsA);
        return rocblaslt_status_invalid_value;
    }
    return rocblaslt_status_continue;
}

inline bool isScaleAlphaVecPointerMode(rocblaslt_pointer_mode pointermode)
{
    return pointermode == rocblaslt_pointer_mode_alpha_device_vector_beta_host
           || pointermode == rocblaslt_pointer_mode_alpha_device_scalar_beta_host_ext;
}

inline bool isDeviceScalarAlphaPointerMode(rocblaslt_pointer_mode pointermode)
{
    return pointermode == rocblaslt_pointer_mode_alpha_device_scalar_beta_host_ext;
}

inline rocblaslt_status validateDeviceScalarAlphaType(const rocblaslt_matmul_desc descriptor)
{
    // Device scalar kernels load one FP32 value from the alpha pointer.
    if(isDeviceScalarAlphaPointerMode(descriptor->pointermode)
       && descriptor->scale_type != HIP_R_32F)
        return rocblaslt_status_invalid_value;
    return rocblaslt_status_continue;
}

inline bool isFp6Datatype(hipDataType datatype)
{
    return datatype == static_cast<hipDataType>(HIP_R_6F_E2M3)
           || datatype == static_cast<hipDataType>(HIP_R_6F_E3M2);
}

// TensileLite's subtile swizzled read also accepts OCP E5M2 (isSubtileSwizzledTensor), but hipBLASLt
// deliberately exposes pre-swizzled A/B for E4M3 only: this check enforces an order for E4M3 and none
// for E5M2, and the test client's isSwizzleSupported / orderForDatatype list E4M3 only. Supporting E5M2
// means extending all of them together.
inline bool isValidOrderForDatatype(hipDataType datatype, hipblasLtOrder_t order)
{
    if((datatype == HIP_R_16F && order != HIPBLASLT_ORDER_COL16_4R8)
       || (datatype == HIP_R_16BF && order != HIPBLASLT_ORDER_COL16_4R8)
       || (datatype == HIP_R_8F_E4M3 && order != HIPBLASLT_ORDER_COL16_4R16)
       || (datatype == HIP_R_8F_E4M3_FNUZ && order != HIPBLASLT_ORDER_COL16_4R16)
       || (datatype == HIP_R_4F_E2M1 && order != HIPBLASLT_ORDER_COL16_4R32)
       || (isFp6Datatype(datatype) && order != HIPBLASLT_ORDER_COL256_R128_EXT))
    {
        return false;
    }
    return true;
}

/// No grouped kernel exists for the 32x32 A scale, so every grouped entry point refuses it.
/// Returns rocblaslt_status_continue if neither scale uses it.
inline rocblaslt_status
    validateGroupedScaleFormat(RocblasltContractionProblem::ScalingFormat scaleAType,
                               RocblasltContractionProblem::ScalingFormat scaleBType)
{
    constexpr RocblasltContractionProblem::ScalingFormat scale32x32
        = RocblasltContractionProblem::ScalingFormat::Block_32x32_UE8M0_EXT;
    if(scaleAType != scale32x32 && scaleBType != scale32x32)
        return rocblaslt_status_continue;
    log_error(__func__, "grouped GEMM does not support the BLK32x32_UE8M0_EXT scale mode");
    return rocblaslt_status_invalid_value;
}

/// HIPBLASLT_ORDER_COL256_R128_EXT and HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT
/// describe one input layout: accepted only together, on both A and B of an FP6 TN GEMM,
/// except that B may keep HIPBLASLT_ORDER_COL.
/// Shared by rocblaslt_matmul_valid_args and the ext and grouped setProblem paths.
/// Returns rocblaslt_status_continue if the problem uses neither or uses them validly.
inline rocblaslt_status
    validateFp6Tile128x4Args(hipDataType                                typeA,
                             hipDataType                                typeB,
                             hipblasOperation_t                         opA,
                             hipblasOperation_t                         opB,
                             hipblasLtOrder_t                           orderA,
                             hipblasLtOrder_t                           orderB,
                             RocblasltContractionProblem::ScalingFormat scaleAType,
                             RocblasltContractionProblem::ScalingFormat scaleBType,
                             int64_t                                    m,
                             int64_t                                    n,
                             int64_t                                    k,
                             int64_t                                    lda,
                             int64_t                                    ldb)
{
    constexpr auto kScale = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT;
    const bool     tiledA = orderA == HIPBLASLT_ORDER_COL256_R128_EXT;
    const bool     tiledB = orderB == HIPBLASLT_ORDER_COL256_R128_EXT;
    const bool     scaleA = scaleAType == kScale;
    const bool     scaleB = scaleBType == kScale;
    // isValidOrderForDatatype for FP6, which the ext and grouped paths do not call.
    auto fp6OrderOk = [](hipDataType type, hipblasLtOrder_t order) {
        return !isFp6Datatype(type) || order == HIPBLASLT_ORDER_COL
               || order == HIPBLASLT_ORDER_ROW || order == HIPBLASLT_ORDER_COL256_R128_EXT;
    };
    if(!fp6OrderOk(typeA, orderA) || !fp6OrderOk(typeB, orderB))
    {
        log_error(__func__,
                  "HIP_R_6F_E2M3 and HIP_R_6F_E3M2 support only HIPBLASLT_ORDER_COL, "
                  "HIPBLASLT_ORDER_ROW and HIPBLASLT_ORDER_COL256_R128_EXT; got orderA=",
                  static_cast<int>(orderA),
                  " orderB=",
                  static_cast<int>(orderB));
        return rocblaslt_status_invalid_value;
    }
    if(!tiledA && !tiledB && !scaleA && !scaleB)
        return rocblaslt_status_continue;
    if(!(tiledA && (tiledB || orderB == HIPBLASLT_ORDER_COL) && scaleA && scaleB))
    {
        log_error(__func__,
                  "HIPBLASLT_ORDER_COL256_R128_EXT and "
                  "HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT must be set together on "
                  "both A and B, except that B may use HIPBLASLT_ORDER_COL; got orderA=",
                  static_cast<int>(orderA),
                  " orderB=",
                  static_cast<int>(orderB),
                  " scaleAType=",
                  rocblaslt_scaling_format_to_string(scaleAType),
                  " scaleBType=",
                  rocblaslt_scaling_format_to_string(scaleBType));
        return rocblaslt_status_invalid_value;
    }
    if(!isFp6Datatype(typeA) || !isFp6Datatype(typeB))
    {
        log_error(__func__,
                  "HIPBLASLT_ORDER_COL256_R128_EXT requires HIP_R_6F_E2M3 or HIP_R_6F_E3M2 A and "
                  "B; got a_type=",
                  static_cast<int>(typeA),
                  " b_type=",
                  static_cast<int>(typeB));
        return rocblaslt_status_invalid_value;
    }
    if(opA != HIPBLAS_OP_T || opB != HIPBLAS_OP_N)
    {
        log_error(__func__,
                  "HIPBLASLT_ORDER_COL256_R128_EXT requires opA = HIPBLAS_OP_T and opB = "
                  "HIPBLAS_OP_N");
        return rocblaslt_status_invalid_value;
    }
    if(m % 256 != 0 || k % 128 != 0 || n % (tiledB ? 256 : 128) != 0 || lda != k || ldb != k)
    {
        log_error(__func__,
                  "HIPBLASLT_ORDER_COL256_R128_EXT requires m to be a multiple of 256, k a "
                  "multiple of 128, n a multiple of 256 with B in that order and of 128 "
                  "otherwise, and lda = ldb = k; got m=",
                  m,
                  " n=",
                  n,
                  " k=",
                  k,
                  " lda=",
                  lda,
                  " ldb=",
                  ldb);
        return rocblaslt_status_invalid_value;
    }
    return rocblaslt_status_continue;
}

/// The documented requirements of HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT on A: E4M3
/// A and B, opA = T, opB = N, and K a multiple of 32. M is free and the architecture is not
/// visible here: gfx950 is the only one with a kernel, so another one finds no solution.
/// A swizzled A is further restricted by validateMxFp8SwizzleArgs (K % 128, M % 16).
/// Shared by rocblaslt_matmul_valid_args and the ext Gemm setProblem path.
/// Returns rocblaslt_status_continue if A does not use the mode or uses it validly.
inline rocblaslt_status
    validateBlock32x32Args(hipDataType                                typeA,
                           hipDataType                                typeB,
                           hipblasOperation_t                         opA,
                           hipblasOperation_t                         opB,
                           RocblasltContractionProblem::ScalingFormat scaleAType,
                           int64_t                                    k)
{
    if(scaleAType != RocblasltContractionProblem::ScalingFormat::Block_32x32_UE8M0_EXT)
        return rocblaslt_status_continue;
    if(typeA != HIP_R_8F_E4M3 || typeB != HIP_R_8F_E4M3)
    {
        log_error(__func__,
                  "HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT requires HIP_R_8F_E4M3 A and "
                  "B; got a_type=",
                  static_cast<int>(typeA),
                  " b_type=",
                  static_cast<int>(typeB));
        return rocblaslt_status_invalid_value;
    }
    if(opA != HIPBLAS_OP_T || opB != HIPBLAS_OP_N)
    {
        log_error(__func__,
                  "HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT requires opA = HIPBLAS_OP_T "
                  "and opB = HIPBLAS_OP_N; got opA=",
                  static_cast<int>(opA),
                  " opB=",
                  static_cast<int>(opB));
        return rocblaslt_status_invalid_value;
    }
    if(k % 32 != 0)
    {
        log_error(__func__,
                  "HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT requires k to be a multiple "
                  "of 32; got k=",
                  k);
        return rocblaslt_status_invalid_value;
    }
    return rocblaslt_status_continue;
}

/// Swizzled (HIPBLASLT_ORDER_COL16_4R16) MX FP8 E4M3 GEMM, scale modes 1001 on B and 1001 or 1020
/// on A: K must be a multiple of 128 and the swizzled operand's free dimension (M for A, N for B)
/// a multiple of 16. The kernels read whole 128-K windows and 16-row blocks past the host
/// padding. It covers E4M3 x E4M3 only; hipBLASLt exposes pre-swizzled A/B for E4M3 only, so
/// mixed or E5M2 problems are not checked here. FP4 (HIPBLASLT_ORDER_COL16_4R32) is deliberately
/// not checked.
/// Returns rocblaslt_status_continue if the problem is not swizzled MX FP8 or is valid.
inline rocblaslt_status
    validateMxFp8SwizzleArgs(hipDataType                                typeA,
                             hipDataType                                typeB,
                             hipblasLtOrder_t                           orderA,
                             hipblasLtOrder_t                           orderB,
                             RocblasltContractionProblem::ScalingFormat scaleAType,
                             RocblasltContractionProblem::ScalingFormat scaleBType,
                             int64_t                                    m,
                             int64_t                                    n,
                             int64_t                                    k)
{
    using ScalingFormat  = RocblasltContractionProblem::ScalingFormat;
    const bool swizzledA = orderA == HIPBLASLT_ORDER_COL16_4R16;
    const bool swizzledB = orderB == HIPBLASLT_ORDER_COL16_4R16;
    if(!swizzledA && !swizzledB)
        return rocblaslt_status_continue;
    if(typeA != HIP_R_8F_E4M3 || typeB != HIP_R_8F_E4M3)
        return rocblaslt_status_continue;
    const bool mxScaleA = scaleAType == ScalingFormat::Block_32_UE8M0_32_8_EXT
                          || scaleAType == ScalingFormat::Block_32x32_UE8M0_EXT;
    if(!mxScaleA || scaleBType != ScalingFormat::Block_32_UE8M0_32_8_EXT)
        return rocblaslt_status_continue;
    if(k % 128 == 0 && !(swizzledA && m % 16 != 0) && !(swizzledB && n % 16 != 0))
        return rocblaslt_status_continue;
    log_error(__func__,
              "swizzled MX FP8 requires k to be a multiple of 128 and the swizzled operand's "
              "free dimension (m for A, n for B) to be a multiple of 16; got m=",
              m,
              " n=",
              n,
              " k=",
              k);
    return rocblaslt_status_invalid_value;
}

/*******************************************************************************
 * Validate Matmul Swizzle Arguments
 ******************************************************************************/
inline rocblaslt_status validateMatmulSwizzleArgs(const rocblaslt_matmul_desc   matmul_descr,
                                                  const rocblaslt_matrix_layout matA,
                                                  const rocblaslt_matrix_layout matB,
                                                  hipDataType                   a_type,
                                                  hipDataType                   b_type,
                                                  bool                          swizzleA,
                                                  bool                          swizzleB)
{
    //support TN for swizzle
    if(swizzleA && matmul_descr->op_A != HIPBLAS_OP_T)
        return rocblaslt_status_invalid_value;

    if(swizzleB && matmul_descr->op_B != HIPBLAS_OP_N)
        return rocblaslt_status_invalid_value;

    if(swizzleA && !isValidOrderForDatatype(a_type, matA->order))
    {
        log_error(__func__, "Error: Invalid Order for hipDataType A.");
        return rocblaslt_status_invalid_value;
    }

    if(swizzleB && !isValidOrderForDatatype(b_type, matB->order))
    {
        log_error(__func__, "Error: Invalid Order for hipDataType B.");
        return rocblaslt_status_invalid_value;
    }

    const bool    transA = matmul_descr->op_A != HIPBLAS_OP_N;
    const int64_t m      = transA ? matA->n : matA->m;
    const int64_t n      = matmul_descr->op_B == HIPBLAS_OP_N ? matB->n : matB->m;
    const int64_t k      = transA ? matA->m : matA->n;
    if(auto status = validateFp6Tile128x4Args(a_type,
                                              b_type,
                                              matmul_descr->op_A,
                                              matmul_descr->op_B,
                                              matA->order,
                                              matB->order,
                                              matmul_descr->scaleAType,
                                              matmul_descr->scaleBType,
                                              m,
                                              n,
                                              k,
                                              matA->ld,
                                              matB->ld);
       status != rocblaslt_status_continue)
        return status;

    if(auto status = validateMxFp8SwizzleArgs(a_type,
                                              b_type,
                                              matA->order,
                                              matB->order,
                                              matmul_descr->scaleAType,
                                              matmul_descr->scaleBType,
                                              m,
                                              n,
                                              k);
       status != rocblaslt_status_continue)
        return status;

    if(swizzleA && matA->ld != matA->m)
        log_hints(__func__,
                  "Warning: The lda parameter is ignored and disabled when swizzle_a is true. "
                  "There's no need to set lda.");

    if(swizzleB && matB->ld != matB->m)
        log_hints(__func__,
                  "Warning: The ldb parameter is ignored and disabled when swizzle_b is true. "
                  "There's no need to set ldb.");

    return rocblaslt_status_continue;
}

/*******************************************************************************
 * Validate the Matmul Arguments for General Batched GEMM Case
 * In General Batched GEMM case:
 * 1. Only Tensorwide scaling is supported.
 * 2. Only HIPBLASLT_EPILOGUE_DEFAULT is supported.
 ******************************************************************************/
 inline rocblaslt_status validateMatmulArgsForGeneralBatchedGemm(RocblasltContractionProblem::ScalingFormat scaleAType,
                                                                 RocblasltContractionProblem::ScalingFormat scaleBType,
                                                                 const rocblaslt_epilogue& epilogue)
{
    rocblaslt_status status = rocblaslt_status_continue;
    
    if((scaleAType == RocblasltContractionProblem::ScalingFormat::Scalar || 
       scaleAType == RocblasltContractionProblem::ScalingFormat::None) &&
       (scaleBType == RocblasltContractionProblem::ScalingFormat::Scalar || 
       scaleBType == RocblasltContractionProblem::ScalingFormat::None))
        status = rocblaslt_status_continue;
    else
        status = rocblaslt_status_invalid_value;

    if(epilogue != ROCBLASLT_EPILOGUE_DEFAULT)
        status = rocblaslt_status_invalid_value;
    
    if(status != rocblaslt_status_continue)
    {
        log_error(__func__,
                  "invalid args for General Batched GEMM",
                  "scaleAType",
                  rocblaslt_scaling_format_to_string(scaleAType),
                  "scaleBtype",
                  rocblaslt_scaling_format_to_string(scaleBType),
                  "epilogue",
                  rocblaslt_epilogue_to_string(epilogue));
    }   
    return status;
}

/*******************************************************************************
 * Validate Kernel Argument Widths
 * Kernels receive M, N, K, the leading dimensions and the batch strides as 32-bit
 * values; a single batch never uses its batch stride.
 ******************************************************************************/
inline bool problemFitsKernelArgs(int64_t m,
                                  int64_t n,
                                  int64_t k,
                                  int64_t lda,
                                  int64_t ldb,
                                  int64_t ldc,
                                  int64_t ldd,
                                  int64_t num_batches,
                                  int64_t batch_stride_a,
                                  int64_t batch_stride_b,
                                  int64_t batch_stride_c,
                                  int64_t batch_stride_d)
{
    constexpr int64_t max_arg = std::numeric_limits<uint32_t>::max();
    for(int64_t value : {m, n, k, lda, ldb, ldc, ldd})
        if(value > max_arg)
            return false;
    return num_batches <= 1
           || (batch_stride_a <= max_arg && batch_stride_b <= max_arg && batch_stride_c <= max_arg
               && batch_stride_d <= max_arg);
}

/*******************************************************************************
 * Host alpha/beta scalar
 *
 * Alpha and beta are scalars of the matmul scale type. The ext API does not
 * carry a scale type (the problem stores HIPBLASLT_DATATYPE_INVALID). The
 * scalar width then follows the compute type, except for complex A: compute
 * type is real, so a complex alpha must follow the A type or only the real
 * part is read. A fixed 4-byte load over-reads a 2-byte HIP_R_16F scalar and
 * can treat a zero half as nonzero when the next two bytes are nonzero
 * (ROCM-31553).
 ******************************************************************************/
inline hipDataType scalarTypeFromCompute(rocblaslt_compute_type compute_type)
{
    switch(compute_type)
    {
    case rocblaslt_compute_f16:
    case rocblaslt_compute_f16_pedantic:
        return HIP_R_16F;
    case rocblaslt_compute_f64:
    case rocblaslt_compute_f64_pedantic:
        return HIP_R_64F;
    case rocblaslt_compute_i32:
    case rocblaslt_compute_i32_pedantic:
        return HIP_R_32I;
    default:
        return HIP_R_32F;
    }
}

inline hipDataType alphaBetaScalarType(hipDataType             scale_type,
                                       rocblaslt_compute_type  compute_type,
                                       hipDataType             type_a = HIPBLASLT_DATATYPE_INVALID)
{
    switch(scale_type)
    {
    case HIP_R_16F:
    case HIP_R_32F:
    case HIP_R_64F:
    case HIP_R_32I:
    case HIP_C_32F:
    case HIP_C_64F:
        return scale_type;
    default:
        break;
    }
    // Ext API: no scale type. Complex alpha is the A type, not the real compute type.
    if(type_a == HIP_C_32F || type_a == HIP_C_64F)
        return type_a;
    return scalarTypeFromCompute(compute_type);
}

// Reads only the bytes `type` occupies. Unknown types are not loaded and
// compare as nonzero, so a null A or B stays rejected.
inline bool hostScalarIsZero(hipDataType type, const void* ptr)
{
    if(!ptr)
        return false;

    switch(type)
    {
    case HIP_R_16F:
        return static_cast<float>(*reinterpret_cast<const hipblasLtHalf*>(ptr)) == 0.f;
    case HIP_R_32F:
        return *reinterpret_cast<const float*>(ptr) == 0.f;
    case HIP_R_64F:
        return *reinterpret_cast<const double*>(ptr) == 0.0;
    case HIP_R_32I:
        return *reinterpret_cast<const int32_t*>(ptr) == 0;
    case HIP_C_32F:
    {
        const auto value = *reinterpret_cast<const hipblaslt_complex_float*>(ptr);
        return value.real() == 0.f && value.imag() == 0.f;
    }
    case HIP_C_64F:
    {
        const auto value = *reinterpret_cast<const hipblaslt_complex_double*>(ptr);
        return value.real() == 0.0 && value.imag() == 0.0;
    }
    default:
        return false;
    }
}

// True when a null A or B is not allowed. Host scalars are loaded with the
// width of `scalar_type`. Device pointer modes are not dereferenced.
inline bool alphaForbidsNullAB(hipDataType            scalar_type,
                               rocblaslt_pointer_mode pointermode,
                               const void*            alpha,
                               const void*            a,
                               const void*            b)
{
    if(!alpha)
        return true;
    if(a && b)
        return false;
    if(pointermode != rocblaslt_pointer_mode_host)
        return true;
    return !hostScalarIsZero(scalar_type, alpha);
}

/*******************************************************************************
 * Validate Matmul Arguments
 ******************************************************************************/
inline rocblaslt_status validateMatmulArgs(int64_t                       m,
                                           int64_t                       n,
                                           int64_t                       k,
                                           const void*                   alpha,
                                           const void*                   a,
                                           const void*                   b,
                                           const void*                   beta,
                                           const void*                   c,
                                           const void*                   d,
                                           hipDataType                   type_a,
                                           hipDataType                   type_b,
                                           hipDataType                   type_c,
                                           hipDataType                   type_d,
                                           rocblaslt_compute_type        compute_type,
                                           hipblasOperation_t            opA,
                                           hipblasOperation_t            opB,
                                           int64_t                       lda,
                                           int64_t                       ldb,
                                           int64_t                       ldc,
                                           int64_t                       ldd,
                                           int                           num_batches_a  = 1,
                                           int                           num_batches_b  = 1,
                                           int                           num_batches_c  = 1,
                                           int                           num_batches_d  = 1,
                                           int64_t                       batch_stride_a = 0,
                                           int64_t                       batch_stride_b = 0,
                                           int64_t                       batch_stride_c = 0,
                                           int64_t                       batch_stride_d = 0,
                                           int64_t                       batch_offset_a = 0,
                                           int64_t                       batch_offset_b = 0,
                                           int64_t                       batch_offset_c = 0,
                                           int64_t                       batch_offset_d = 0,
                                           const rocblaslt_pointer_mode& pointermode
                                           = rocblaslt_pointer_mode_host,
                                           hipDataType scale_type = HIPBLASLT_DATATYPE_INVALID)
{
    rocblaslt_status status = rocblaslt_status_continue;

    // The current Matmul host path dereferences both scalars. Keep DEVICE reserved until
    // device-resident alpha and beta plumbing is implemented; MatrixTransform handles it separately.
    if(pointermode == rocblaslt_pointer_mode_device)
        return rocblaslt_status_not_implemented;

    if(pointermode != rocblaslt_pointer_mode_host
       && !isScaleAlphaVecPointerMode(pointermode))
        return rocblaslt_status_invalid_value;

    if(!(type_a == HIP_R_32F && type_b == HIP_R_32F && type_c == HIP_R_32F && type_d == HIP_R_32F)
       && compute_type == rocblaslt_compute_f32_fast_xf32)
        status = rocblaslt_status_not_implemented;
    if(!((type_a == HIP_R_8I && type_b == HIP_R_8I && type_c == HIP_R_32I && type_d == HIP_R_32I)
         || (type_a == HIP_R_8I && type_b == HIP_R_8I && type_c == HIP_R_8I && type_d == HIP_R_8I))
       && compute_type == rocblaslt_compute_i32)
        status = rocblaslt_status_not_implemented;
    /* Fixed-point emulated compute types require A/B/C/D all of the emulated
     * data type (FP64 for 64F_EMULATED_FIXEDPOINT, FP32 for 32F_...).       */
    if(isFixedPointEmulatedComputeType(compute_type))
    {
        const hipDataType et = fixedPointEmulatedComputeDataType(compute_type);
        if(!(type_a == et && type_b == et && type_c == et && type_d == et))
            status = rocblaslt_status_not_implemented;
    }
    if(!strcmp(hip_datatype_to_string(type_a), hip_datatype_to_string(HIPBLASLT_DATATYPE_INVALID))
       || !strcmp(hip_datatype_to_string(type_b),
                  hip_datatype_to_string(HIPBLASLT_DATATYPE_INVALID))
       || !strcmp(hip_datatype_to_string(type_c),
                  hip_datatype_to_string(HIPBLASLT_DATATYPE_INVALID))
       || !strcmp(hip_datatype_to_string(type_d),
                  hip_datatype_to_string(HIPBLASLT_DATATYPE_INVALID))
       || !strcmp(rocblaslt_compute_type_string(compute_type),
                  rocblaslt_compute_type_string(ROCBLASLT_COMPUTE_TYPE_INVALID)))
        status = rocblaslt_status_not_implemented;

    if(status != rocblaslt_status_continue)
    {
        log_error(__func__,
                  "invalid args",
                  "datatype",
                  "matA",
                  hipDataType_to_string(type_a),
                  "matB",
                  hipDataType_to_string(type_b),
                  "matC",
                  hipDataType_to_string(type_c),
                  "matD",
                  hipDataType_to_string(type_d),
                  "computeType",
                  rocblaslt_compute_type_string(compute_type));
        return status;
    }

    if(opA == HIPBLASLT_OPERATION_INVALID || opB == HIPBLASLT_OPERATION_INVALID)
        status = rocblaslt_status_not_implemented;

    if(status != rocblaslt_status_continue)
    {
        log_error(__func__,
                  "invalid args",
                  "op",
                  "opA",
                  hipblasOperation_to_string(opA),
                  "opB",
                  hipblasOperation_to_string(opB));
        return status;
    }

    // sizes must not be negative
    if(m < 0 || n < 0 || k < 0 || lda < 0 || ldb < 0 || ldc < 0 || ldd < 0 || batch_stride_a < 0
       || batch_stride_b < 0 || batch_stride_c < 0 || batch_stride_d < 0)
    {
        log_error(__func__,
                  "sizes, leading dimensions and batch strides must be zero or positive",
                  "m",
                  m,
                  "n",
                  n,
                  "k",
                  k,
                  "lda",
                  lda,
                  "ldb",
                  ldb,
                  "ldc",
                  ldc,
                  "ldd",
                  ldd,
                  "stride_a",
                  batch_stride_a,
                  "stride_b",
                  batch_stride_b,
                  "stride_c",
                  batch_stride_c,
                  "stride_d",
                  batch_stride_d);
        return rocblaslt_status_invalid_size;
    }

    // Batch offsets are expressed in elements and converted to bytes; sub-byte
    // (MX) data types are not byte-addressable, so a nonzero offset is unsupported.
    if((batch_offset_a != 0 && hip_datatype_is_mxtype(type_a))
       || (batch_offset_b != 0 && hip_datatype_is_mxtype(type_b))
       || (batch_offset_c != 0 && hip_datatype_is_mxtype(type_c))
       || (batch_offset_d != 0 && hip_datatype_is_mxtype(type_d)))
    {
#ifndef CODE_COVERAGE
        std::cerr << "matrix offset is not supported for sub-byte (MX) data types" << std::endl;
#endif
        return rocblaslt_status_not_implemented;
    }

    // number of batches of matrics A,B,C,D must be the same and positive
    if(num_batches_a != num_batches_b || num_batches_a != num_batches_c
       || num_batches_a != num_batches_d || num_batches_a < 1)
    {
#ifndef CODE_COVERAGE
        std::cerr << " number of batches of matrics A,B,C,D must be the same and positive"
                  << std::endl;
#endif
        return rocblaslt_status_invalid_size;
    }

    if(!problemFitsKernelArgs(m,
                              n,
                              k,
                              lda,
                              ldb,
                              ldc,
                              ldd,
                              num_batches_a,
                              batch_stride_a,
                              batch_stride_b,
                              batch_stride_c,
                              batch_stride_d))
    {
        log_error(__func__,
                  "sizes, leading dimensions and batch strides of 2^32 elements or more are not "
                  "supported",
                  "m",
                  m,
                  "n",
                  n,
                  "k",
                  k,
                  "lda",
                  lda,
                  "ldb",
                  ldb,
                  "ldc",
                  ldc,
                  "ldd",
                  ldd,
                  "stride_a",
                  batch_stride_a,
                  "stride_b",
                  batch_stride_b,
                  "stride_c",
                  batch_stride_c,
                  "stride_d",
                  batch_stride_d);
        return rocblaslt_status_not_implemented;
    }

    // quick return 0 is valid in BLAS
    // Note: k==0 is not a quick return, because C must still be multiplied by
    // beta
    // Note: we don't check n here since grouped gemm accept some n == 0
    if(!m || !num_batches_a)
        return rocblaslt_status_success;

    if(!beta)
        return rocblaslt_status_invalid_pointer;

    // A host alpha of 0 may leave A or B null. Load alpha at the scalar width:
    // a 4-byte read of a HIP_R_16F alpha over-reads the caller (ROCM-31553).
    const bool alpha_A_B_violation = alphaForbidsNullAB(
        alphaBetaScalarType(scale_type, compute_type, type_a), pointermode, alpha, a, b);
    // pointers must be valid
    if(n && ((k && alpha_A_B_violation) || !c || !d))
        return rocblaslt_status_invalid_pointer;

    return rocblaslt_status_continue;
}

inline rocblaslt_status
    rocblaslt_epilogue_valid_args(const rocblaslt_epilogue& epilogue,
                                  const int64_t&            num_rows_e,
                                  const int64_t&            num_cols_e,
                                  const hipDataType&        d_type,
                                  const hipDataType&        original_bias_type,
                                  const void*               e_ptr,
                                  const hipDataType&        original_aux_type,
                                  const int64_t&            original_lde,
                                  const int64_t&            original_stride_e,
                                  const void*               original_bias,
                                  const void*               original_scaleAlphaVec,
                                  const void*               alpha,
                                  const RocblasltContractionProblem::ScalingFormat scaleAType,
                                  const RocblasltContractionProblem::ScalingFormat scaleBType,
                                  void*&                                           E,
                                  hipDataType&                                     aux_type,
                                  int64_t&                                         lde,
                                  int64_t&                                         batch_stride_e,
                                  void*&                                           bias,
                                  hipDataType&                                     bias_type,
                                  void*&                                           scaleAlphaVec,
                                  bool&                                            gradient)
{
    // Set status
    rocblaslt_status status = rocblaslt_status_continue;
    // External update args
    bias_type = original_bias_type; // == HIPBLASLT_DATATYPE_INVALID ? d_type : original_bias_type;
    gradient  = is_grad_enabled(epilogue);

    bias = nullptr;
    if(is_bias_enabled(epilogue))
    {
        if(original_bias == nullptr)
            status = rocblaslt_status_invalid_pointer;
        bias = (void*)original_bias;
    }

    if(original_scaleAlphaVec)
        scaleAlphaVec = (void*)original_scaleAlphaVec; //pointer mode alpha vector pass by alpha
    else
        scaleAlphaVec = nullptr;

    // matrix E
    E = nullptr;
    if(is_e_enabled(epilogue))
    {
        if(e_ptr == nullptr)
            status = rocblaslt_status_invalid_pointer;
        E = (void*)e_ptr;
    }
    aux_type       = original_aux_type;
    lde            = original_lde > 0 ? original_lde : num_rows_e;
    batch_stride_e = original_stride_e > 0 ? original_stride_e : original_lde * num_cols_e;
    if(E != nullptr && ((lde < num_rows_e) || (batch_stride_e < (num_cols_e * num_rows_e))))
        status = rocblaslt_status_invalid_value;
    if(!rocblaslt_scale_pair_valid(scaleAType, scaleBType))
    {
        log_error(__func__,
                  "invalid scale A and scale B combination; they must be both scalar, vector or "
                  "block, and Block_32x32_UE8M0_EXT needs Block_32_UE8M0_32_8_EXT on B",
                  "scaleAType",
                  rocblaslt_scaling_format_to_string(scaleAType),
                  "scaleBType",
                  rocblaslt_scaling_format_to_string(scaleBType));
        status = rocblaslt_status_invalid_value;
    }
    return status;
}

inline rocblaslt_status rocblaslt_matmul_valid_args(const rocblaslt_matmul_desc matmul_descr,
                                                    const void*                 A,
                                                    const void*                 B,
                                                    const void*                 C,
                                                    const void*                 D,
                                                    rocblaslt_matrix_layout     matA,
                                                    rocblaslt_matrix_layout     matB,
                                                    rocblaslt_matrix_layout     matC,
                                                    rocblaslt_matrix_layout     matD,
                                                    const void*                 alpha,
                                                    const void*                 beta,
                                                    int64_t&                    m,
                                                    int64_t&                    n,
                                                    int64_t&                    k,
                                                    hipDataType&                a_type,
                                                    int64_t&                    lda,
                                                    int64_t&                    batch_stride_a,
                                                    int64_t&                    batch_offset_a,
                                                    hipDataType&                b_type,
                                                    int64_t&                    ldb,
                                                    int64_t&                    batch_stride_b,
                                                    int64_t&                    batch_offset_b,
                                                    hipDataType&                c_type,
                                                    int64_t&                    ldc,
                                                    int64_t&                    batch_stride_c,
                                                    int64_t&                    batch_offset_c,
                                                    hipDataType&                d_type,
                                                    int64_t&                    ldd,
                                                    int64_t&                    batch_stride_d,
                                                    int64_t&                    batch_offset_d,
                                                    int64_t&                    lde,
                                                    int64_t&                    batch_stride_e,
                                                    void*&                      bias,
                                                    hipDataType&                bias_type,
                                                    void*&                      scaleAlphaVec,
                                                    void*&                      E,
                                                    hipDataType&                aux_type,
                                                    bool&                       gradient,
                                                    rocblaslt_compute_type&     compute_type,
                                                    bool                        swizzleA,
                                                    bool                        swizzleB)
{
    // Internal assign
    hipblasOperation_t opA = matmul_descr->op_A;
    hipblasOperation_t opB = matmul_descr->op_B;

    auto matmul_swizzle_status
        = validateMatmulSwizzleArgs(matmul_descr, matA, matB, matA->type, matB->type, swizzleA, swizzleB);

    if(matmul_swizzle_status != rocblaslt_status_continue)
        return matmul_swizzle_status;

    const rocblaslt_status block32x32Status
        = validateBlock32x32Args(matA->type,
                                 matB->type,
                                 opA,
                                 opB,
                                 matmul_descr->scaleAType,
                                 opA != HIPBLAS_OP_N ? matA->m : matA->n);
    if(block32x32Status != rocblaslt_status_continue)
        return block32x32Status;

    // matrix A
    int64_t num_rows_a    = matA->m;
    int64_t num_cols_a    = matA->n;
    int     num_batches_a = matA->batch_count;
    a_type                = matA->type;
    lda                   = matA->ld;
    batch_stride_a        = matA->batch_stride;
    batch_offset_a        = matA->batch_offset;

    // matrix B
    int num_batches_b = matB->batch_count;
    b_type            = matB->type;
    ldb               = matB->ld;
    batch_stride_b    = matB->batch_stride;
    batch_offset_b    = matB->batch_offset;

    // matrix C
    int num_batches_c = matC->batch_count;
    c_type            = matC->type;
    ldc               = matC->ld;
    batch_stride_c    = matC->batch_stride;
    batch_offset_c    = matC->batch_offset;

    // matrix D
    int64_t num_rows_d    = matD->m;
    int64_t num_cols_d    = matD->n;
    int     num_batches_d = matD->batch_count;
    d_type                = matD->type;
    ldd                   = matD->ld;
    batch_stride_d        = matD->batch_stride;
    batch_offset_d        = matD->batch_offset;

    compute_type = matmul_descr->compute_type;

    m = num_rows_d;
    n = num_cols_d;
    k = (opA == HIPBLAS_OP_N) ? num_cols_a : num_rows_a;

    // Validate: batch offsets are only valid with POINTER_ARRAY mode (general batched)
    bool hasNonZeroOffset = (batch_offset_a != 0) || (batch_offset_b != 0)
                         || (batch_offset_c != 0) || (batch_offset_d != 0);

    if(hasNonZeroOffset)
    {
        // Check that all matrices are using POINTER_ARRAY mode
        if(matA->batch_mode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY
           || matB->batch_mode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY
           || matC->batch_mode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY
           || matD->batch_mode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
        {
            log_error(__func__,
                      "Batch offsets require all matrices to use batch_mode=POINTER_ARRAY. ",
                      "Current modes: A=", matA->batch_mode,
                      ", B=", matB->batch_mode,
                      ", C=", matC->batch_mode,
                      ", D=", matD->batch_mode,
                      ". Offsets: A=", batch_offset_a,
                      ", B=", batch_offset_b,
                      ", C=", batch_offset_c,
                      ", D=", batch_offset_d);
            return rocblaslt_status_invalid_value;
        }
    }

    if(auto status = validateW4A16Args(matA->type,
                             matB->type,
                             matmul_descr->scaleAType,
                             matmul_descr->scaleA,
                             num_batches_a,
                             num_rows_a,
                             lda);
       status != rocblaslt_status_continue)
        return status;

    auto matmul_status = validateMatmulArgs(m,
                                            n,
                                            k,
                                            alpha,
                                            A,
                                            B,
                                            beta,
                                            C,
                                            D,
                                            matA->type,
                                            matB->type,
                                            matC->type,
                                            matD->type,
                                            compute_type,
                                            matmul_descr->op_A,
                                            matmul_descr->op_B,
                                            lda,
                                            ldb,
                                            ldc,
                                            ldd,
                                            num_batches_a,
                                            num_batches_b,
                                            num_batches_c,
                                            num_batches_d,
                                            batch_stride_a,
                                            batch_stride_b,
                                            batch_stride_c,
                                            batch_stride_d,
                                            batch_offset_a,
                                            batch_offset_b,
                                            batch_offset_c,
                                            batch_offset_d,
                                            matmul_descr->pointermode,
                                            matmul_descr->scale_type);

    const void* alphaVecPtr
        = isScaleAlphaVecPointerMode(matmul_descr->pointermode) ? alpha : nullptr;
    auto        epilogue_status = rocblaslt_epilogue_valid_args(matmul_descr->epilogue,
                                                         num_rows_d,
                                                         num_cols_d,
                                                         matD->type,
                                                         matmul_descr->bias_type,
                                                         matmul_descr->e,
                                                         matmul_descr->aux_type,
                                                         matmul_descr->lde,
                                                         matmul_descr->stride_e,
                                                         matmul_descr->bias,
                                                         alphaVecPtr,
                                                         alpha,
                                                         matmul_descr->scaleAType,
                                                         matmul_descr->scaleBType,
                                                         E,
                                                         aux_type,
                                                         lde,
                                                         batch_stride_e,
                                                         bias,
                                                         bias_type,
                                                         scaleAlphaVec,
                                                         gradient);

    // rocblaslt_epilogue_valid_args must to be called otherwise bias_type will be garbage value
    auto alphaTypeStatus = validateDeviceScalarAlphaType(matmul_descr);
    if(alphaTypeStatus != rocblaslt_status_continue)
        return alphaTypeStatus;

    if(matmul_status != rocblaslt_status_continue)
        return matmul_status;

    if(epilogue_status != rocblaslt_status_continue)
        return epilogue_status;

    return rocblaslt_status_continue;
}

// Assign 1 to onePtr then set set the address to dst.
inline void setTo1(const rocblaslt_compute_type& compute_type, const void* onePtr, const void** dst)
{
    if(compute_type == rocblaslt_compute_f64
       || compute_type == rocblaslt_compute_f64_emulated_fixedpoint)
    {
        *((double*)onePtr) = 1.f;
        *dst               = onePtr;
    }
    else if(compute_type == rocblaslt_compute_i32)
    {
        *((int32_t*)onePtr) = 1.f;
        *dst                = onePtr;
    }
    else if(compute_type == rocblaslt_compute_f16 || compute_type == rocblaslt_compute_f16_pedantic)
    {
        // A float 1.0 (0x3f800000) read back as a half is 0.
        *((hipblasLtHalf*)onePtr) = hipblasLtHalf(1.f);
        *dst                      = onePtr;
    }
    else
    {
        *((float*)onePtr) = 1.f;
        *dst              = onePtr;
    }
}

inline hipblaslt_complex_double get_alpha_beta_scalar(hipDataType type, const void* ptr)
{
    if (!ptr) {
        return {0.0, 0.0};
    }

    switch (type)
    {
        case HIP_R_32F:
            return {static_cast<double>(*(reinterpret_cast<const float*>(ptr))), 0.0};
        case HIP_R_64F:
            return {*(reinterpret_cast<const double*>(ptr)), 0.0};
        case HIP_R_32I:
            return {static_cast<double>(*(reinterpret_cast<const int32_t*>(ptr))), 0.0};
        
        case HIP_R_16F:
            return {static_cast<double>(*reinterpret_cast<const hipblasLtHalf*>(ptr)), 0.0};
        case HIP_R_16BF:
            return {static_cast<double>(static_cast<float>(
                        *reinterpret_cast<const hipblasLtBfloat16*>(ptr))),
                    0.0};

        case HIP_C_32F:
        case HIP_C_16F: // complex fp16/bf16 use complex-f32 alpha/beta
        case HIP_C_16BF:
        {
            auto val = *(reinterpret_cast<const hipblaslt_complex_float*>(ptr));
            return {static_cast<double>(val.real()), static_cast<double>(val.imag())};
        }
        case HIP_C_64F:
        {
            return *(reinterpret_cast<const hipblaslt_complex_double*>(ptr));
        }
            
        default:
            return {0.0, 0.0};
    }
}
