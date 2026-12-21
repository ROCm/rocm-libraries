/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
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

#pragma once

// --partitions runs through the experimental PartitionedGemm, so a target that includes this
// header links roc::hipblaslt_experimental (hipblaslt-clients-common does).
#if !defined(ROCM_ENABLE_EXPERIMENTAL_APIS) || !ROCM_ENABLE_EXPERIMENTAL_APIS
#error "testing_matmul.hpp needs roc::hipblaslt_experimental (ROCM_ENABLE_EXPERIMENTAL_APIS=1)"
#endif
#include <hipblaslt/hipblaslt-experimental.h>

#include "candidate_search.hpp"
#include "cotenant.hpp"
#include "device_validation.hpp"
#include "device_vector.hpp"
#include "efficiency_monitor.hpp"
#include "flops.hpp"
#include "hipBuffer.hpp"
#include "hipblaslt_bench_options.hpp"
#include "hipblaslt_datatype2string.hpp"
#include "hipblaslt_math.hpp"
#include "hipblaslt_parse_data.hpp"
#include "hipblaslt_test.hpp"
#include "memory_estimate_check.hpp"
#include "mx_tile128x4.hpp"
#include "partition_devices.hpp"
#include "relaunch_compare.hpp"
#include "solution_uid.hpp"
#include "testing_matmul_grouped_c.hpp"
#include "uniform_check.hpp"
#include "utility.hpp"
#include "w4a16_datagen.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <hipblaslt/client/DeviceHpl.hpp>
#include <hipblaslt/client/FreivaldsCheck.hpp>
#include <hipblaslt/client/MatmulPreparation.hpp>
#include <hipblaslt/client/MatmulProblem.hpp>
#include <hipblaslt/hipblaslt-ext-op.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hostnumerics/HipblasltDataInitialization.hpp>
#include <hipblaslt/hostnumerics/MatmulValidation.hpp>
#include <hipblaslt/hostnumerics/Types.hpp>
#include <hipblaslt/hostnumerics/near.hpp>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <omp.h>
#include <optional>
#include <roc/hostnumerics/amd_gpu_layout/mx.hpp>
#include <roc/hostnumerics/backends/blas.hpp>
#include <roc/hostnumerics/epilogue.hpp>
#include <roc/hostnumerics/mx.hpp>
#include <roc/hostnumerics/reduction.hpp>
#include <roc/hostnumerics/tensor_operations.hpp>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef GOOGLE_TEST
namespace hipblaslt_bench
{
    // Inspect the C++ problems after algorithm queries, including rejected candidates.
    inline thread_local std::function<void(hipblaslt_ext::GemmInstance&)>
        gemm_selection_observer_for_test;
    // Inspect the algos an index or UID search selected, before they run.
    inline thread_local std::function<void(const std::vector<hipblasLtMatmulHeuristicResult_t>&)>
        algo_selection_observer_for_test;
    // Edit the keys an index or UID search tries, after getAllAlgos found them.
    inline thread_local std::function<void(std::vector<uint64_t>&)> search_keys_for_test;
    // Replace getAlgosFromUid in an algo_method uid selection.
    inline thread_local std::function<hipblasStatus_t(
        const std::vector<uint64_t>&, std::vector<hipblasLtMatmulHeuristicResult_t>&)>
        uid_lookup_for_test;
}
#endif

template <typename T>
void swizzle_tensor(T*               dst,
                    const T*         src,
                    hipDataType      datatype,
                    const Arguments& arg,
                    size_t           b,
                    size_t           m_n,
                    size_t           k,
                    size_t           ld,
                    bool             colMaj)
{
    if(ld < k)
        throw std::runtime_error("invalid value of ld in swizzle_tensor: ld must be >= k.");

    // currently, if A then it means MiM = 16, if B then it means MiN = 16
    constexpr size_t MiM_N      = 16;
    const auto       parameters = hipblaslt::client::matmulSwizzleParameters(
        datatype, arg.compute_type, hipblaslt_get_arch());
    const size_t MiK   = parameters.innerBlock;
    const size_t MiKv  = parameters.vectorWidth;
    const size_t PackK = parameters.packingFactor;

    // [b, M/16, 16, K/(MiK*PackK), MiK/MiKv, MiKv*PackK] permuted to
    // [b, M/16, K/(MiK*PackK), MiK/MiKv, 16, MiKv*PackK], zero padded.
    const size_t KV  = MiKv * PackK;
    const size_t K1  = MiK / MiKv;
    const size_t MK  = MiK * PackK;
    const size_t nMo = (m_n + MiM_N - 1) / MiM_N;
    const size_t nKo = ((k + MK - 1) / MK + parameters.kBlockMultiple - 1)
                       / parameters.kBlockMultiple * parameters.kBlockMultiple;
#pragma omp parallel for collapse(2) schedule(static)
    for(size_t bb = 0; bb < b; bb++)
        for(size_t mo = 0; mo < nMo; mo++)
        {
            T* out = dst + (bb * nMo + mo) * MiM_N * nKo * MK;
            for(size_t ko = 0; ko < nKo; ko++)
                for(size_t k1 = 0; k1 < K1; k1++)
                    for(size_t mm = 0; mm < MiM_N; mm++)
                        for(size_t k2 = 0; k2 < KV; k2++)
                        {
                            size_t m  = mo * MiM_N + mm;
                            size_t kk = (ko * K1 + k1) * KV + k2;
                            T      v  = T(0);
                            if(m < m_n && kk < k)
                                v = colMaj ? src[(bb * k + kk) * ld + m]
                                           : src[(bb * m_n + m) * ld + kk];
                            *out++ = v;
                        }
        }
}

void swizzle_tensor_type(HipHostBuffer&       dst,
                         const HipHostBuffer& src,
                         hipDataType          datatype,
                         const Arguments&     arg,
                         size_t               b,
                         size_t               m_n,
                         size_t               k,
                         size_t               ld,
                         bool                 colMaj)
{
    switch(datatype)
    {
    case HIP_R_32F:
        swizzle_tensor<float>(
            dst.as<float>(), src.as<float>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_16F:
        swizzle_tensor<hipblasLtHalf>(
            dst.as<hipblasLtHalf>(), src.as<hipblasLtHalf>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_16BF:
        swizzle_tensor<hip_bfloat16>(
            dst.as<hip_bfloat16>(), src.as<hip_bfloat16>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_8F_E4M3_FNUZ:
        swizzle_tensor<hipblaslt_f8_fnuz>(dst.as<hipblaslt_f8_fnuz>(),
                                          src.as<hipblaslt_f8_fnuz>(),
                                          datatype,
                                          arg,
                                          b,
                                          m_n,
                                          k,
                                          ld,
                                          colMaj);
        return;
    case HIP_R_8F_E5M2_FNUZ:
        swizzle_tensor<hipblaslt_bf8_fnuz>(dst.as<hipblaslt_bf8_fnuz>(),
                                           src.as<hipblaslt_bf8_fnuz>(),
                                           datatype,
                                           arg,
                                           b,
                                           m_n,
                                           k,
                                           ld,
                                           colMaj);
        return;
    case HIP_R_8F_E4M3:
        swizzle_tensor<hipblaslt_f8>(
            dst.as<hipblaslt_f8>(), src.as<hipblaslt_f8>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_8F_E5M2:
        swizzle_tensor<hipblaslt_bf8>(
            dst.as<hipblaslt_bf8>(), src.as<hipblaslt_bf8>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_4F_E2M1:
        // fp4: 2 elements per byte, so k_bytes = k/2, ld_bytes = ld/2
        swizzle_tensor<uint8_t>(
            dst.as<uint8_t>(), src.as<uint8_t>(), datatype, arg, b, m_n, k / 2, ld / 2, colMaj);
        return;
    default:
        throw std::invalid_argument("Unsupported datatype in swizzle_tensor_type().");
    }
}

inline bool isFp6Datatype(hipDataType datatype)
{
    return static_cast<int>(datatype) == HIP_R_6F_E2M3
           || static_cast<int>(datatype) == HIP_R_6F_E3M2;
}

// HIPBLASLT_ORDER_COL256_R128_EXT. src holds m_n packed FP6 rows of k elements.
void tile_fp6_tensor(
    HipHostBuffer& dst, const HipHostBuffer& src, size_t b, size_t m_n, size_t k, size_t ld)
{
    if(ld != k)
        throw std::invalid_argument("HIPBLASLT_ORDER_COL256_R128_EXT requires ld equal to K");
    if(b != 1)
        throw std::invalid_argument("HIPBLASLT_ORDER_COL256_R128_EXT requires batch count 1");
    mx_tile128x4::tileFp6Data(dst.as<uint8_t>(), src.as<uint8_t>(), m_n, k);
}

void swizzle_operand(HipHostBuffer&       dst,
                     const HipHostBuffer& src,
                     hipDataType          datatype,
                     const Arguments&     arg,
                     size_t               b,
                     size_t               m_n,
                     size_t               k,
                     size_t               ld)
{
    if(isFp6Datatype(datatype))
        tile_fp6_tensor(dst, src, b, m_n, k, ld);
    else
        swizzle_tensor_type(dst, src, datatype, arg, b, m_n, k, ld, false);
}

// Device version of swizzle_tensor with colMaj == false and ld == k. Elements are moved as raw
// bits, so the padding is the all-zero encoding, which is zero in every swizzled type.
template <typename T>
__global__ void swizzle_tensor_kernel(T*       dst,
                                      const T* src,
                                      size_t   total,
                                      size_t   m_n,
                                      size_t   k,
                                      size_t   KV,
                                      size_t   K1,
                                      size_t   nMo,
                                      size_t   nKo)
{
    constexpr size_t MiM_N = 16;
    const size_t     step  = size_t(gridDim.x) * blockDim.x;
    for(size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step)
    {
        size_t t  = i;
        size_t k2 = t % KV;
        t /= KV;
        size_t mm = t % MiM_N;
        t /= MiM_N;
        size_t k1 = t % K1;
        t /= K1;
        size_t ko = t % nKo;
        t /= nKo;
        size_t m  = (t % nMo) * MiM_N + mm;
        size_t bb = t / nMo;
        size_t kk = (ko * K1 + k1) * KV + k2;
        dst[i]    = (m < m_n && kk < k) ? src[(bb * m_n + m) * k + kk] : T(0);
    }
}

// Swizzles every block of dBuf on the device, producing what swizzle_operand produces on the
// host. Block 0 must hold the b x m_n x k operand at row stride k. Sets swizzled to false, leaving
// dBuf untouched, when the caller has to use swizzle_operand instead.
hipError_t swizzle_operand_device(HipDeviceBuffer& dBuf,
                                  hipDataType      datatype,
                                  const Arguments& arg,
                                  size_t           b,
                                  size_t           m_n,
                                  size_t           k,
                                  size_t           ld,
                                  size_t           block_count,
                                  hipStream_t      stream,
                                  bool&            swizzled)
{
    swizzled       = false;
    const bool fp4 = static_cast<int>(datatype) == HIP_R_4F_E2M1;
    // The host path reads fp4 rows at a stride of ld / 2 bytes, which is the device row stride
    // only when ld == k.
    if(isFp6Datatype(datatype) || (fp4 && ld != k) || dBuf.use_HMM)
        return hipSuccess;

    const auto parameters = hipblaslt::client::matmulSwizzleParameters(
        datatype, arg.compute_type, hipblaslt_get_arch());
    const size_t MiK        = parameters.innerBlock;
    const size_t MiKv       = parameters.vectorWidth;
    const size_t PackK      = parameters.packingFactor;
    const size_t kElems     = fp4 ? k / 2 : k;
    const size_t elemBytes  = fp4 ? 1 : realDataTypeSize(datatype);
    const size_t KV         = MiKv * PackK;
    const size_t K1         = MiK / MiKv;
    const size_t MK         = MiK * PackK;
    const size_t nMo        = (m_n + 15) / 16;
    const size_t kMult      = parameters.kBlockMultiple;
    const size_t nKo        = ((kElems + MK - 1) / MK + kMult - 1) / kMult * kMult;
    const size_t total      = b * nMo * 16 * nKo * MK;
    const size_t outBytes   = total * elemBytes;
    const size_t blockBytes = dBuf.getNumBytes() / block_count;
    if((elemBytes != 1 && elemBytes != 2) || total == 0 || outBytes > blockBytes)
        return hipSuccess;

    void*      tmp = nullptr;
    hipError_t err = hipMalloc(&tmp, outBytes);
    // Also drops any earlier unchecked error, so the launch check below sees only this launch.
    (void)hipGetLastError();
    if(err != hipSuccess)
        return hipSuccess;

    const dim3 block(256);
    const dim3 grid(std::min<size_t>((total + block.x - 1) / block.x, 1 << 20));
    if(elemBytes == 1)
        swizzle_tensor_kernel<<<grid, block, 0, stream>>>(
            (uint8_t*)tmp, dBuf.as<uint8_t>(), total, m_n, kElems, KV, K1, nMo, nKo);
    else
        swizzle_tensor_kernel<<<grid, block, 0, stream>>>(
            (uint16_t*)tmp, dBuf.as<uint16_t>(), total, m_n, kElems, KV, K1, nMo, nKo);
    err = hipGetLastError();
    for(size_t i = 0; err == hipSuccess && i < block_count; i++)
        err = hipMemcpyAsync(
            dBuf.as<char>() + i * blockBytes, tmp, outBytes, hipMemcpyDeviceToDevice, stream);
    if(err == hipSuccess)
        err = hipStreamSynchronize(stream);
    (void)hipFree(tmp);
    swizzled = err == hipSuccess;
    return err;
}

void testing_matmul_bad_arg(const Arguments& arg)
{
    const int64_t M = 128;
    const int64_t N = 128;
    const int64_t K = 128;

    const int64_t lda = 128;
    const int64_t ldb = 128;
    const int64_t ldc = 128;

    const size_t safe_size = N * lda;

    const hipblasOperation_t transA = HIPBLAS_OP_T;
    const hipblasOperation_t transB = HIPBLAS_OP_N;

    // allocate memory on device
    HipDeviceBuffer dA(arg.a_type, safe_size / 2, arg.HMM);
    HipDeviceBuffer dB(arg.b_type, safe_size, arg.HMM);
    HipDeviceBuffer dC(arg.c_type, safe_size, arg.HMM);
    HipDeviceBuffer dD(arg.d_type, safe_size, arg.HMM);
    CHECK_DEVICE_ALLOCATION(dA.memcheck());
    CHECK_DEVICE_ALLOCATION(dB.memcheck());
    CHECK_DEVICE_ALLOCATION(dC.memcheck());
    CHECK_DEVICE_ALLOCATION(dD.memcheck());

    hipblaslt_local_handle        handle{arg};
    hipblaslt_local_matrix_layout matA(M, K, lda, arg.a_type);
    hipblaslt_local_matrix_layout matB(K, N, ldb, arg.b_type);
    hipblaslt_local_matrix_layout matC(M, N, ldc, arg.c_type);
    hipblaslt_local_matrix_layout matD(M, N, ldc, arg.d_type);
    hipblaslt_local_matmul_descr  matmul(transA, transB, arg.compute_type, arg.scale_type);

    size_t                     workspace_size = 0;
    hipblaslt_local_preference pref;

    void* workspace = nullptr;
    float alpha = 1.0, beta = 0.0;

    hipStream_t stream = nullptr;
}

void copy_gemm_to_host(hipStream_t                   stream,
                       const uint32_t&               problem_count,
                       std::vector<HipHostBuffer>&   hDst,
                       std::vector<HipDeviceBuffer>& dSrc)
{

    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
    for(int gemmIdx = 0; gemmIdx < problem_count; gemmIdx++)
    {
        CHECK_HIP_ERROR(synchronize(hDst[gemmIdx], dSrc[gemmIdx], 0, 0, 0, 0, 1, false, stream));
    }
}

template <typename T>
void dumpBuffer(const char* title, T* buf, size_t M, size_t N)
{
    hipblaslt_cout << "----- DUMP: " << title << " -----" << std::endl;
    for(int n = 0; n < N; n++)
    {
        for(int m = 0; m < M; m++)
        {
            hipblaslt_cout << buf[m + n * M] << " ";
        }
        hipblaslt_cout << std::endl;
    }
}

void dumpBuffer(const char* title, hipDataType To, HipHostBuffer& buf, size_t M, size_t N)
{
    switch(To)
    {
    case HIP_R_32F:
        dumpBuffer(title, buf.as<float>(), M, N);
        break;
    default:
        hipblaslt_cerr << "Unsupported dumpBuffer data type" << std::endl;
        break;
    }

    return;
}

// Length of one bias vector, before any padding or stride between batches.
inline int64_t bias_vector_length(hipblaslt_bias_source source, int64_t m, int64_t n)
{
    return source == hipblaslt_bias_source::b ? n : m;
}

// The CPU bias-gradient reference supports one batch. Check before computing or reading it.
inline void validate_bias_gradient_batch_count(const Arguments& arg, int64_t batches)
{
    if(arg.gradient && arg.bias_vector && batches > 1
       && (arg.unit_check || arg.norm_check || arg.allclose_check))
        throw std::invalid_argument("bias-gradient verification supports only one batch");
}

// The MX element types for which integer_exact data is generated.
inline bool integer_exact_mx_element_type(hipDataType t)
{
    return t == HIP_R_8F_E4M3 || t == HIP_R_8F_E5M2 || t == HIP_R_6F_E2M3 || t == HIP_R_6F_E3M2;
}

inline std::string mx_initialization_unsupported_reason(hipblaslt_initialization init,
                                                        hipDataType              elementType)
{
    using Init = hipblaslt_initialization;
    static constexpr std::array modes{Init::hpl,
                                      Init::trig_float,
                                      Init::uniform_01,
                                      Init::zero,
                                      Init::norm_dist,
                                      Init::rand_int,
                                      Init::uniform_low_precision,
                                      Init::maf1_0,
                                      Init::maf2_0,
                                      Init::maf2_0_unit_scale};
    if(std::find(modes.begin(), modes.end(), init) != modes.end()
       || (init == Init::integer_exact && integer_exact_mx_element_type(elementType)))
        return {};

    std::string reason = "Initialization of microscaling data only allows ";
    for(auto mode : modes)
        reason.append(hipblaslt_initialization2string(mode)).append(", ");
    return reason + "or integer_exact with fp8 or fp6 elements, not "
           + hipblaslt_initialization2string(init);
}

// Returns why freivalds cannot verify this configuration, or an empty string when it can.
inline std::string freivalds_unsupported_reason(const Arguments&     arg,
                                                hipblasLtBatchMode_t batchMode,
                                                bool                 do_swizzle,
                                                hipDataType          TiA,
                                                hipDataType          TiB,
                                                hipDataType          TiC,
                                                hipDataType          To,
                                                hipDataType          Tc)
{
    // Numerical eligibility is certified from the actual inputs by HostNumerics.
    if(batchMode != HIPBLASLT_BATCH_MODE_STRIDED || arg.grouped_gemm > 0)
        return "freivalds supports single strided-batched GEMMs only";
    if(arg.gradient
       && (arg.activation_type != hipblaslt_activation_type::none || arg.use_e || !arg.bias_vector
           || arg.bias_source == hipblaslt_bias_source::d))
        return "freivalds supports a gradient epilogue only as a bias gradient from A or B "
               "(BGRADA, BGRADB), with no activation and no E input";
    if(arg.gradient && arg.batch_count > 1)
        return "freivalds checks a bias gradient for a single batch only";
    if(!arg.gradient && arg.activation_type != hipblaslt_activation_type::none
       && arg.activation_type != hipblaslt_activation_type::relu
       && arg.activation_type != hipblaslt_activation_type::clamp)
        return "freivalds checks only the relu and clamp activations, which keep integers "
               "exact; GELU, SiLU and sigmoid do not";
    if(!arg.gradient && arg.activation_type != hipblaslt_activation_type::none && !arg.use_e)
        return "freivalds checks an activation through E, the pre-activation output, so it "
               "requires use_e";
    // MX: integer_exact fills fp8 elements with small integers and E8M0 scales with 1, 2 or 4,
    // and freivalds checks against the dequantized values, so both operands must be MX fp8.
    if(isBlockScaling(arg.scaleA) || isBlockScaling(arg.scaleB))
    {
        auto isMxFp8 = [](hipDataType t) { return t == HIP_R_8F_E4M3 || t == HIP_R_8F_E5M2; };
        if(!isBlockScaling(arg.scaleA) || !isBlockScaling(arg.scaleB))
            return "freivalds supports MX scales only on both A and B";
        if(!isMxFp8(TiA) || !isMxFp8(TiB))
            return "freivalds supports MX scales only with fp8 (E4M3, E5M2) A and B";
        // integer_exact writes E8M0 scale codes, which a UE4M3 or UE5M3 format would read as
        // other values.
        if(scaleDataType(arg.scaleA) != HIP_R_8F_UE8M0
           || scaleDataType(arg.scaleB) != HIP_R_8F_UE8M0)
            return "freivalds supports MX scales only in an E8M0 (UE8M0) format";
        // Other orientations have not established agreement between the generator's
        // reference and the device scale layout. In particular, the MX caller currently
        // treats C differently from T even for real inputs. Refuse before allocation.
        if(char_to_hipblas_operation(arg.transA) != HIPBLAS_OP_T
           || char_to_hipblas_operation(arg.transB) != HIPBLAS_OP_N)
            return "freivalds with MX scales requires transA=T and transB=N";
        // Keep the established freivalds MX coverage to complete K blocks.
        if(arg.K[0] % blockSize(arg.scaleA) != 0 || arg.K[0] % blockSize(arg.scaleB) != 0)
            return "freivalds supports MX scales only when K is a multiple of the scale block";
        if(arg.batch_count > 1)
            return "freivalds supports MX scales for a single batch only";
    }
    if(do_swizzle)
        return "freivalds does not support swizzled A or B";
    // Without a gradient, freivalds models the bias as one value per row of D, which is what
    // bias_source a and d allocate. bias_source b allocates one value per column.
    if(!arg.gradient && arg.bias_vector && arg.bias_source == hipblaslt_bias_source::b)
        return "freivalds supports a bias with one value per row of D (bias_source a or d), not "
               "bias_source b";
    const int64_t bias_length = bias_vector_length(arg.bias_source, arg.M[0], arg.N[0]);
    if(arg.bias_vector && arg.bias_stride > 0 && arg.bias_stride < bias_length)
        return "freivalds requires bias_stride to be at least the bias vector's length, "
               + std::to_string(bias_length);
    for(hipDataType t : {TiA, TiB, TiC, To, Tc})
    {
        std::string why;
        if(!supported_validation_type(t, &why))
            return why;
    }
    return {};
}

// Returns why --partitions cannot run this configuration, or an empty string when it can.
// PartitionedGemm takes what the extension Gemm takes; setProblem refuses the epilogue and MX
// combinations it cannot slice, and the run is skipped then.
inline std::string partitioned_unsupported_reason(const Arguments& arg,
                                                  hipDataType      TiA,
                                                  hipDataType      TiB,
                                                  hipDataType      To)
{
    if(arg.split_dim != 'M' && arg.split_dim != 'N' && arg.split_dim != 'B')
        return "split_dim must be M, N or B";
    // Every partition needs at least one index of the split dimension.
    const int64_t splitSize = arg.split_dim == 'M'   ? arg.M[0]
                              : arg.split_dim == 'N' ? arg.N[0]
                                                     : int64_t(arg.batch_count);
    if(splitSize < int64_t(arg.partitions))
        return std::string("the split dimension (") + arg.split_dim + " = "
               + std::to_string(splitSize) + ") is smaller than --partitions "
               + std::to_string(int(arg.partitions));
    if(arg.grouped_gemm > 0 || arg.batch_mode != 0)
        return "partitions support a single strided-batched GEMM only";
    if(arg.scaleE)
        return "partitions do not support an aux scale (scaleE), as the extension Gemm does not";
    if(arg.bias_vector && arg.bias_stride > 0)
        return "partitions do not support a bias per batch (bias_stride)";
    if(isW4A16Scaling(arg.scaleA))
        return "partitions do not support int4 group scales (w4a16)";
    if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT
       || arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT)
        return "partitions do not support BLK32_UE8M0_128_4 scales (they need an order"
               " PartitionedGemm cannot set)";
    // gatherOutputs() reduces amaxD over the partitions in the bench's alpha type.
    const hipDataType Talpha = (TiA == HIP_C_32F || TiA == HIP_C_64F)
                                   ? TiA
                                   : computeTypeToRealDataType(arg.compute_type);
    if(arg.amaxD && Talpha != HIP_R_32F && Talpha != HIP_R_64F)
        return "partitions reduce amaxD over the partitions in f32 or f64 only";
    if(arg.swizzle_a || arg.swizzle_b)
        return "partitions do not support swizzled A or B";
    if(arg.rotating != 0)
        return "partitions do not support rotating buffers";
    if(arg.algo_method != 0)
        return "partitions use the heuristic solution selection only (algo_method 0)";
    if(arg.use_user_args)
        return "partitions do not support user arguments";
    // These check D on the device before the slices of a replicated D are gathered.
    if(arg.freivalds || arg.bounds_check)
        return "partitions do not support freivalds or bounds_check";
    return {};
}

// Returns why this process cannot select Stream-K solutions, or an empty string when it can.
// TensileLite reads TENSILE_SOLUTION_SELECTION_METHOD once per process (Debug::Instance). A case's
// tensile_solution_selection_method sets the variable per handle, after that read, so a case that
// needs the Stream-K solutions needs the variable set when the process starts; this is that value.
// On gfx950 the Stream-K library is the only one, and the variable has no effect.
inline const bool kStreamKSelectedAtStartup = [] {
    const char* method = getenv("TENSILE_SOLUTION_SELECTION_METHOD");
    return method && !strcmp(method, "2");
}();

inline std::string streamk_unavailable_reason()
{
    int device = 0;
    if(hipGetDevice(&device) == hipSuccess)
    {
        hipDeviceProp_t props;
        if(hipGetDeviceProperties(&props, device) == hipSuccess
           && !strncmp(props.gcnArchName, "gfx950", 6))
            return {};
    }
    if(kStreamKSelectedAtStartup)
        return {};
    return "this case covers Stream-K solutions, which the library offers only when the process "
           "starts with TENSILE_SOLUTION_SELECTION_METHOD=2";
}

// Skips the test when buffer placement is unavailable on this platform, and fails it when the
// placement request is invalid.
#ifdef GOOGLE_TEST
#define CHECK_PLACEMENT(ok, unsupported, why) \
    do                                        \
    {                                         \
        if(!(ok))                             \
        {                                     \
            if(unsupported)                   \
                GTEST_SKIP() << (why);        \
            else                              \
                FAIL() << (why);              \
        }                                     \
    } while(0)
#else
#define CHECK_PLACEMENT(ok, unsupported, why)     \
    do                                            \
    {                                             \
        if(!(ok))                                 \
        {                                         \
            hipblaslt_cerr << (why) << std::endl; \
            return;                               \
        }                                         \
    } while(0)
#endif

// Seed for the freivalds probe vectors: FNV-1a over the test name, so a failure reproduces.
inline uint64_t freivalds_seed(const Arguments& arg)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for(const char* c = arg.name; *c; c++)
        h = (h ^ uint8_t(*c)) * 0x100000001b3ull;
    return h;
}

// Names one solution for failure messages: its position in this test's list and its library
// index. with_kernel adds the kernel name.
inline std::string solution_description(hipblasLtHandle_t      handle,
                                        hipblasLtMatmulAlgo_t& algo,
                                        size_t                 sol,
                                        size_t                 count,
                                        bool                   with_kernel)
{
    std::ostringstream s;
    s << "solution " << sol << " of " << count << " (library index "
      << hipblaslt_ext::getIndexFromAlgo(algo);
    if(with_kernel)
        s << ", kernel " << hipblaslt_ext::getKernelNameFromAlgo(handle, algo);
    s << ")";
    return s.str();
}

std::vector<std::optional<roc::hostnumerics::ComparisonTolerance>>
    matmulValidationTolerances(const Arguments&                                  arg,
                               std::span<const hipblaslt::client::MatmulProblem> matmulProblems,
                               hipDataType                                       inputTypeA,
                               hipDataType                                       inputTypeB,
                               hipDataType                                       outputType,
                               hipDataType                                       computeType)
{
    // Unset tolerances select the unit check.
    std::vector<std::optional<roc::hostnumerics::ComparisonTolerance>> tolerances(
        matmulProblems.size());
    const bool bfloat16Output = outputType == HIP_R_16BF;

    if(arg.unit_check && hipblaslt_get_arch_major() == 11 && realDataTypeSize(inputTypeA) == 2
       && realDataTypeSize(inputTypeB) == 2)
    {
        for(size_t i = 0; i < matmulProblems.size(); ++i)
        {
            const double coefficient = gfx11_low_precision_accumulation_tolerance_coefficient(
                computeType, matmulProblems[i].k);
            roc::hostnumerics::ComparisonTolerance tolerance{.absolute = coefficient,
                                                             .relative = 2.0 * coefficient};
            if(bfloat16Output)
            {
                const double outputCoefficient = bfloat16_output_rounding_tolerance_coefficient();
                tolerance.absolute             = std::max(tolerance.absolute, outputCoefficient);
                tolerance.relative = std::max(tolerance.relative, 2.0 * outputCoefficient);
            }
            tolerances[i] = tolerance;
        }
    }

    if(arg.initialization == hipblaslt_initialization::fp16_accumulator_probe
       || arg.initialization == hipblaslt_initialization::norm_dist_one_special)
    {
        for(auto& tolerance : tolerances)
            tolerance = roc::hostnumerics::ComparisonTolerance{.absolute = 1e-2};
    }
    return tolerances;
}

// The skip_launch_solution self-test, after check(): the solution that was never launched must
// fail the checks of D, and every other solution must pass them. outputsFilled names each other
// output the case checks (E, the bias gradient, amaxD) and whether check() read the NaN fill back
// from it, which only the solution that was never launched may leave. Returns whether sol is the
// solution that was never launched.
inline bool
    check_skip_launch_self_test(const Arguments&                                 arg,
                                int64_t                                          failures_before,
                                const std::vector<std::pair<std::string, bool>>& outputsFilled,
                                hipblasLtHandle_t                                handle,
                                hipblasLtMatmulAlgo_t&                           algo,
                                size_t                                           sol,
                                size_t                                           count)
{
    if(arg.skip_launch_solution < 0)
        return false;
    const bool skipped  = int64_t(sol) == arg.skip_launch_solution;
    const bool reported = hipblaslt_bench_options::verification_failures() > failures_before;
    std::vector<std::string> errors;
    if(skipped != reported)
        errors.push_back(skipped ? "was never launched, but D passed its checks"
                                 : "failed the checks of D");
    for(const auto& [output, filled] : outputsFilled)
        if(filled != skipped)
            errors.push_back(skipped
                                 ? "was never launched, but " + output + " did not hold the fill"
                                 : "left the fill in " + output);
    for(const auto& error : errors)
    {
        const std::string message
            = "skip_launch_solution: " + solution_description(handle, algo, sol, count, true) + " "
              + error;
        HIPBLASLT_REPORT_FAILURE(message);
    }
    return skipped;
}

void testing_matmul_with_bias(const Arguments&                                  arg,
                              std::span<const hipblaslt::client::MatmulProblem> matmulProblems,
                              const hipblaslt::client::MatmulDataTypes&         dataTypes);

// Owns a hipStream_t and destroys it when it goes out of scope, including on early returns
// (gtest assertions) and exceptions.
class HipStreamOwner
{
public:
    HipStreamOwner() = default;
    ~HipStreamOwner()
    {
        if(m_stream)
            (void)hipStreamDestroy(m_stream);
    }
    HipStreamOwner(const HipStreamOwner&) = delete;
    HipStreamOwner& operator=(const HipStreamOwner&) = delete;

    hipStream_t* put()
    {
        return &m_stream;
    }
    operator hipStream_t() const
    {
        return m_stream;
    }

private:
    hipStream_t m_stream = nullptr;
};

void testing_matmul(const Arguments& arguments)
{
    Arguments  arg                  = arguments;
    const auto transA               = char_to_hipblas_operation(arg.transA);
    const auto transB               = char_to_hipblas_operation(arg.transB);
    const bool preswizzledAnyLayout = arg.a_type == HIP_R_4F_E2M1 && arg.b_type == HIP_R_4F_E2M1;
    if(!preswizzledAnyLayout)
    {
        if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT
           && transA != HIPBLAS_OP_T)
            throw std::runtime_error("scaleA=1001 requires transA=T");
        if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT
           && transB != HIPBLAS_OP_N)
            throw std::runtime_error("scaleB=1001 requires transB=N");
    }
    hipblaslt_apply_validation_options(arg);
    // After the validation options, so --verify cannot restore the norm assertion that
    // --verify_strict turns off to count every failure.
    hipblaslt_bench_options::apply_to(arg);
    const auto dataTypes   = hipblaslt::client::resolveMatmulDataTypes(arg);
    Arguments  arg_revised = arg;
    arg_revised.bias_type  = dataTypes.bias;
    arg_revised.aux_type   = dataTypes.auxiliary;

    const auto matmulProblems = hipblaslt::client::normalizeMatmulProblems(arg_revised);

    for(const auto& problem : matmulProblems)
    {
        if(isBlockScaling(arg.scaleA) && problem.a.leadingDimension() < problem.a.rows())
            throw std::runtime_error("MX scales require lda at least the rows stored");
        if(isBlockScaling(arg.scaleA) && arg.swizzle_a
           && problem.a.leadingDimension() != problem.a.rows())
            throw std::runtime_error("Swizzled MX operand A requires lda equal to the rows stored");
        if(isBlockScaling(arg.scaleB) && problem.b.leadingDimension() < problem.b.rows())
            throw std::runtime_error("MX scales require ldb at least the rows stored");
        if(isBlockScaling(arg.scaleB) && arg.swizzle_b
           && problem.b.leadingDimension() != problem.b.rows())
            throw std::runtime_error("Swizzled MX operand B requires ldb equal to the rows stored");
    }

    if(arg.validation_inject >= 0
       && (arg.batch_count == 0 || matmulProblems.front().m == 0 || matmulProblems.front().n == 0))
        throw std::invalid_argument("validation_inject requires a nonempty output");

    if(arg.batch_count == 0)
        return;

    // Set the values of flush, rotating size, cold_iters and hot_iters only for internal use
    hipblasltSetFlushValue(arg.flush);
    hipblasltSetRotatingBufferSizeValue(arg.rotating);
    hipblasltSetColdIterationsValue(arg.cold_iters);
    hipblasltSetHotIterationsValue(arg.iters);

    // maf2_0_unit_scale is the MAF2.0 plan for block-scaled FP8 and FP4 (all scales 1, N(0,1)
    // data); reject block-scaled FP6 before any resources are created.
    auto const unitScaleType = [](hipDataType t) {
        return t == HIP_R_8F_E4M3 || t == HIP_R_8F_E5M2
               || t == static_cast<hipDataType>(HIP_R_4F_E2M1);
    };
    if(arg.initialization == hipblaslt_initialization::maf2_0_unit_scale
       && ((isBlockScaling(arg.scaleA) && !unitScaleType(arg.a_type))
           || (isBlockScaling(arg.scaleB) && !unitScaleType(arg.b_type))))
        throw std::invalid_argument(
            "maf2_0_unit_scale applies to block-scaled fp8 and fp4 inputs only; use maf2_0");

    // integer_exact: skip gfx11 only for 16-bit A (fp16/bf16)—GPU vs CPU exact match unreliable there;
    // f32/f64 (and TF32x1 f32 path) still run on Navi.
    if(arg.initialization == hipblaslt_initialization::integer_exact)
    {
        const bool is_16bit = (arg.a_type == HIP_R_16F || arg.a_type == HIP_R_16BF);
        if(hipblaslt_get_arch_major() == 11 && is_16bit)
        {
            hipblaslt_cout << "Skipping integer_exact on gfx11 for 16-bit float (fp16/bf16 A)"
                           << std::endl;
            return;
        }
        // freivalds models the rounding of large results into 16-bit outputs, so the limit
        // applies only when a host reference comparison runs.
        // A misspelled pattern must fail here rather than be hidden by the skip below.
        hipblaslt::hostnumerics::IntegerExactPattern pattern
            = hipblaslt::hostnumerics::IntegerExactPattern::Standard;
        if(!hipblaslt::hostnumerics::parseIntegerExactPattern(arg.integer_exact_pattern, pattern))
        {
            std::string why = std::string("unknown integer_exact_pattern '")
                              + arg.integer_exact_pattern + "'; use ternary or sparse_k";
            HIPBLASLT_FAIL(why);
        }
        // sparse_k keeps every result below 2 * 17 * 4 + 4 = 140 whatever K is, as long as alpha
        // and beta are at most 2 and nothing else scales the result.
        const bool host_reference = arg.unit_check || arg.norm_check || arg.allclose_check;
        const bool sparse_k_bounded
            = pattern == hipblaslt::hostnumerics::IntegerExactPattern::SparseK
              && std::fabs(arg.alpha) <= 2 && std::fabs(arg.beta) <= 2 && !arg.scaleAlpha_vector
              && !arg.bias_vector && arg.scaleA == hipblaslt_scaling_format::none
              && arg.scaleB == hipblaslt_scaling_format::none && !arg.scaleC && !arg.scaleD;
        // MX integer_exact data is exact against the fp32 host reference only while
        // integerExactMxSumBound(K) * |alpha| stays below 2^24.
        if(host_reference && (isBlockScaling(arg.scaleA) || isBlockScaling(arg.scaleB)))
        {
            for(const auto& problem : matmulProblems)
            {
                const double bound
                    = double(hipblaslt::hostnumerics::integerExactMxSumBound(problem.k))
                      * std::max(1.0, std::fabs(double(arg.alpha)));
                if(bound >= double(hipblaslt::hostnumerics::integerExactMxExactLimit))
                {
                    std::string why = "integer_exact MX data with K=" + std::to_string(problem.k)
                                      + " bounds |alpha * D| by " + std::to_string(bound)
                                      + ", which is not below 2^24, so the exact host check "
                                        "does not hold";
                    HIPBLASLT_FAIL(why);
                }
            }
        }
        if(is_16bit && (host_reference || !arg.freivalds) && !sparse_k_bounded)
        {
            // alpha=2: |2*dot|<=8K; beta=-2 adds 2*C. fp16 exact int ~2048 => K<=256 for both betas used
            const int32_t k_limit
                = (arg.alpha == 2.0f && (arg.beta == 0.0f || arg.beta == -2.0f)) ? 256 : 512;
            for(const auto& problem : matmulProblems)
            {
                if(problem.k > k_limit)
                {
                    hipblaslt_cout << "Skipping integer_exact: 16-bit format with K=" << problem.k
                                   << " > " << k_limit << " (exact representability limit)"
                                   << std::endl;
                    return;
                }
            }
        }
    }

    // FP16 full-matrix accumulator probe: alternate large products so premature
    // Float16 accumulation rounding is visible without overflowing the final sum.
    if(arg.initialization == hipblaslt_initialization::fp16_accumulator_probe)
    {
        if(arg.a_type != HIP_R_16F || arg.b_type != HIP_R_16F || arg.c_type != HIP_R_16F
           || arg.d_type != HIP_R_16F || arg.compute_type != HIPBLAS_COMPUTE_32F)
        {
            hipblaslt_cout
                << "Skipping fp16_accumulator_probe: requires f16 A/B/C/D and HIPBLAS_COMPUTE_32F"
                << std::endl;
            return;
        }
        if(matmulProblems.front().operationA != HIPBLAS_OP_N
           || matmulProblems.front().operationB != HIPBLAS_OP_N)
        {
            hipblaslt_cout << "Skipping fp16_accumulator_probe: only NN transposes supported"
                           << std::endl;
            return;
        }
        if(arg.grouped_gemm > 0)
        {
            hipblaslt_cout << "Skipping fp16_accumulator_probe: grouped_gemm not supported"
                           << std::endl;
            return;
        }
        if(arg.bias_vector || arg.activation_type != hipblaslt_activation_type::none || arg.use_e
           || arg.gradient || arg.scaleA != hipblaslt_scaling_format::none
           || arg.scaleB != hipblaslt_scaling_format::none || arg.scaleC || arg.scaleD || arg.scaleE
           || arg.scaleAlpha_vector || arg.device_scalar_alpha || arg.amaxScaleA || arg.amaxScaleB
           || arg.amaxD)
        {
            hipblaslt_cout
                << "Skipping fp16_accumulator_probe: requires default epilogue (no bias, "
                   "activation, aux, or scaling)"
                << std::endl;
            return;
        }
        if(arg.beta != 0.0f)
        {
            hipblaslt_cout << "Skipping fp16_accumulator_probe: requires beta == 0" << std::endl;
            return;
        }
        for(const auto& problem : matmulProblems)
        {
            if((problem.k & 1) != 0)
            {
                hipblaslt_cout << "Skipping fp16_accumulator_probe: odd K not supported (K="
                               << problem.k << ")" << std::endl;
                return;
            }
        }
    }

    if(isW4A16Scaling(arg.scaleA))
    {
        const int   groupSize = w4a16GroupSize(arg.scaleA);
        const char* why       = nullptr;
        if(arg.a_type != HIP_R_4I)
            why = "requires --a_type i4_r";
        else if(arg.b_type != HIP_R_16BF && arg.b_type != HIP_R_16F)
            why = "requires a bf16 or f16 B";
        else if(arg.c_type != arg.b_type || arg.d_type != arg.b_type)
            why = "requires C and D to have B's type";
        else if(arg.transA != 'T' || arg.transB != 'N')
            why = "requires TN (--transA T --transB N)";
        else if(arg.grouped_gemm > 0)
            why = "does not support grouped GEMM";
        else if(arg.batch_count > 1)
            why = "does not support batch_count > 1 (the scale tensor has no batch dimension)";
        else if(arg.lda[0] < arg.K[0] || arg.lda[0] % 8 != 0)
            why = "requires lda >= K and lda % 8 == 0";
        else if(arg.K[0] % groupSize != 0)
            why = "requires K to be a multiple of the scale group size";
        else if(arg.K[0] % 8 != 0)
            why = "requires K to be a multiple of 8 (one dword of int4 per global load)";
        if(why)
        {
            HIPBLASLT_SKIP("Skipping w4a16: " << why);
        }
    }

    if(arg.partitions > 1)
    {
        const std::string reason
            = partitioned_unsupported_reason(arg, arg.a_type, arg.b_type, arg.c_type);
        if(!reason.empty())
        {
            HIPBLASLT_SKIP("Skipping partitions: " << reason);
        }
    }

    const bool lowPrecisionInput
        = (realDataTypeSize(arg.a_type) == 1 || realDataTypeSize(arg.b_type) == 1)
          && dataTypes.computeScalar != HIP_R_32I;
    if(!lowPrecisionInput && arg.d_type != HIP_R_16F && arg.d_type != HIP_R_16BF
       && arg.d_type != HIP_R_32F && arg.d_type != HIP_R_32I && arg.d_type != HIP_R_8I
       && arg.d_type != HIP_R_64F && arg.d_type != HIP_C_32F && arg.d_type != HIP_C_64F)
    {
        hipblaslt_test_invalid{}(arg);
        return;
    }

    if(arg.api_method == kApiMethodGroupedC)
    {
        const std::string reason = groupedCApiUnsupportedReason(arg);
        if(!reason.empty())
            hipblaslt_cerr << "api_method grouped_gemm_c " << reason << std::endl;
        CHECK_SUCCESS(reason.empty());
    }

    testing_matmul_with_bias(arg_revised, matmulProblems, dataTypes);
}

// --partitions N: one GEMM run as N slices with hipblaslt_experimental::PartitionedGemm. The slices run on the
// partitions of a GPU in DPX mode when the current device is one of them (see partition_devices.hpp),
// and all on the current device otherwise (SPX: the same result, only for checking results, not for speed).
// Partition 0 runs on the caller's handle and stream; this holds the others (handle, stream,
// workspace, counters). A, B, C and D live in the caller's device 0 buffers. A tensor placed Shared
// is read (or written) by the other partitions over peer access; a Replicated one gets a full
// copy on every partition device (inputs copied from device 0 in initialize(), the slices of a
// replicated D gathered back into the device 0 D by gatherOutputs()), so the copy-back, the check
// and the reporting of testing_matmul still see one full D. The epilogue tensors follow the
// placement of a matrix (see PartitionedExtras); amaxD is always one per partition, and the
// largest goes to the device 0 amaxD. run() joins every partition's stream back into the caller's
// stream, so a timer or an event on that stream covers the whole span.
struct PartitionedExtras
{
    enum Index
    {
        Bias,
        ScaleA,
        ScaleB,
        ScaleC,
        ScaleD,
        AlphaVec,
        Aux,
        AmaxD,
        Count
    };
    const void* ptr[Count]   = {}; // device 0 buffers, null when unused
    size_t      bytes[Count] = {};
    bool        alphaScalar  = false; // AlphaVec is the device scalar alpha
    bool        biasOut      = false; // a bias gradient
    bool        auxOut       = false;
    size_t      biasElem = 0, auxElem = 0;
    int64_t     lde = 0, strideE = 0;
    hipDataType amaxType = HIP_R_32F;

    // The matrix (A, B, C, D) whose placement extra `t` follows; -1: one per partition.
    int follows(int t) const
    {
        switch(t)
        {
        case Bias:
            return biasOut ? 3 : 2;
        case ScaleA:
            return 0;
        case ScaleB:
            return 1;
        case Aux:
            return 3;
        case AmaxD:
            return -1;
        default:
            return 2;
        }
    }
};

class PartitionedRun
{
public:
    PartitionedRun(const Arguments&   arg,
                   hipblasLtHandle_t  handle0,
                   hipStream_t        stream0,
                   hipblasOperation_t transA,
                   hipblasOperation_t transB)
        : m_dim(arg.split_dim == 'M'   ? hipblaslt_experimental::SplitDim::M
                : arg.split_dim == 'B' ? hipblaslt_experimental::SplitDim::Batch
                                       : hipblaslt_experimental::SplitDim::N)
        , m_dElem(realDataTypeSize(arg.d_type))
    {
        for(int t = 0; t < 4; t++)
            m_replicated[t] = arg.part_place[t] == 'R';
        // Only a shared tensor is reached across devices; replicas are copied with hipMemcpy.
        const bool anyShared = std::any_of(
            std::begin(m_replicated), std::end(m_replicated), [](bool r) { return !r; });
        int previous = 0;
        check(hipGetDevice(&previous), "hipGetDevice");
        m_devices = hipblaslt_partitions::partitionDevices(size_t(arg.partitions), previous);
        try
        {
            std::vector<hipblasLtHandle_t> handles{handle0};
            m_streams.push_back(stream0);
            // One counter per partition plus one for checkpoint(), in host memory every device
            // can reach: the partitions are ordered with stream writes and waits on them.
            // Created here, so that run() only enqueues.
            for(int i = 0; i <= int(arg.partitions); i++)
            {
                void* word = nullptr;
                check(hipHostMalloc(
                          &word, sizeof(uint64_t), hipHostMallocCoherent | hipHostMallocPortable),
                      "hipHostMalloc");
                m_counters.push_back(static_cast<uint64_t*>(word));
                *m_counters.back() = 0;
            }
            for(int i = 1; i < int(arg.partitions); i++)
            {
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                m_handleOwners.push_back(std::make_unique<hipblaslt_local_handle>(arg));
                handles.push_back(static_cast<hipblasLtHandle_t&>(*m_handleOwners.back()));
                hipStream_t stream = nullptr;
                check(hipStreamCreate(&stream), "hipStreamCreate");
                m_streams.push_back(stream);
                if(anyShared && m_devices[i] != previous) // reach the caller's buffers
                {
                    hipError_t peer = hipDeviceEnablePeerAccess(previous, 0);
                    if(peer != hipSuccess && peer != hipErrorPeerAccessAlreadyEnabled)
                        throw std::runtime_error("no peer access from device "
                                                 + std::to_string(m_devices[i]) + " to device "
                                                 + std::to_string(previous));
                    static_cast<void>(hipGetLastError());
                }
            }
            check(hipSetDevice(previous), "hipSetDevice");
            m_gemm = std::make_unique<hipblaslt_experimental::PartitionedGemm>(handles,
                                                                               transA,
                                                                               transB,
                                                                               arg.a_type,
                                                                               arg.b_type,
                                                                               arg.c_type,
                                                                               arg.d_type,
                                                                               arg.compute_type);
        }
        catch(...)
        {
            release(); // a throwing constructor does not run the destructor
            throw;
        }
    }

    ~PartitionedRun()
    {
        release();
    }

    void release()
    {
        int previous = 0;
        static_cast<void>(hipGetDevice(&previous));
        for(size_t i = 1; i < m_streams.size(); i++)
        {
            static_cast<void>(hipSetDevice(m_devices[i]));
            static_cast<void>(hipStreamSynchronize(m_streams[i]));
            static_cast<void>(hipStreamDestroy(m_streams[i]));
            if(i - 1 < m_workspaces.size())
                static_cast<void>(hipFree(m_workspaces[i - 1]));
            for(auto& replica : m_replica)
                if(i - 1 < replica.size())
                    static_cast<void>(hipFree(replica[i - 1]));
            for(auto& replica : m_extraReplica)
                if(i - 1 < replica.size())
                    static_cast<void>(hipFree(replica[i - 1]));
        }
        static_cast<void>(hipSetDevice(previous));
        for(uint64_t* word : m_counters)
            static_cast<void>(hipHostFree(word));
        m_counters.clear();
        m_streams.resize(std::min<size_t>(m_streams.size(), 1));
        m_workspaces.clear();
        for(auto& replica : m_replica)
            replica.clear();
        for(auto& replica : m_extraReplica)
            replica.clear();
    }
    PartitionedRun(const PartitionedRun&)            = delete;
    PartitionedRun& operator=(const PartitionedRun&) = delete;

    // The full problem; A, B, C and D are the device 0 buffers (`*Bytes` is their size, which a
    // replica copies), and `extras` the epilogue tensors of `epilogue`.
    hipblasStatus_t setProblem(int64_t                            m,
                               int64_t                            n,
                               int64_t                            k,
                               int64_t                            batch,
                               int64_t                            lda,
                               int64_t                            ldb,
                               int64_t                            ldc,
                               int64_t                            ldd,
                               int64_t                            strideA,
                               int64_t                            strideB,
                               int64_t                            strideC,
                               int64_t                            strideD,
                               const void*                        a,
                               const void*                        b,
                               const void*                        c,
                               void*                              d,
                               size_t                             aBytes,
                               size_t                             bBytes,
                               size_t                             cBytes,
                               size_t                             dBytes,
                               const void*                        alpha,
                               const void*                        beta,
                               const hipblaslt_ext::GemmEpilogue& epilogue,
                               const PartitionedExtras&           extras)
    {
        const void*  src[4]   = {a, b, c, d};
        const size_t bytes[4] = {aBytes, bBytes, cBytes, dBytes};
        int          previous = 0;
        check(hipGetDevice(&previous), "hipGetDevice");
        for(int t = 0; t < 4; t++)
        {
            m_src[t]   = src[t];
            m_bytes[t] = bytes[t];
            if(!m_replicated[t] || !m_replica[t].empty())
                continue;
            for(size_t i = 1; i < m_streams.size(); i++)
            {
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                void* ptr = nullptr;
                check(hipMalloc(&ptr, std::max<size_t>(bytes[t], 1)), "hipMalloc");
                m_replica[t].push_back(ptr);
            }
        }
        m_extras = extras;
        for(int t = 0; t < PartitionedExtras::Count; t++)
        {
            if(extras.ptr[t] == nullptr || !extraReplicated(t) || !m_extraReplica[t].empty())
                continue;
            for(size_t i = 1; i < m_streams.size(); i++)
            {
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                void* ptr = nullptr;
                check(hipMalloc(&ptr, std::max<size_t>(extras.bytes[t], 1)), "hipMalloc");
                m_extraReplica[t].push_back(ptr);
            }
        }
        check(hipSetDevice(previous), "hipSetDevice");

        // One pointer per partition: the device 0 buffer repeated for a shared tensor, the device 0
        // buffer then the replicas for a replicated one.
        auto pointers = [&](int t) {
            std::vector<const void*> v{src[t]};
            for(size_t i = 1; i < m_streams.size(); i++)
                v.push_back(m_replicated[t] ? m_replica[t][i - 1] : src[t]);
            return v;
        };
        const auto pa = pointers(0), pb = pointers(1), pc = pointers(2), pd = pointers(3);
        std::vector<hipblaslt_ext::GemmInputs> in(m_streams.size());
        for(size_t i = 0; i < in.size(); i++)
        {
            in[i].setA(pa[i]);
            in[i].setB(pb[i]);
            in[i].setC(pc[i]);
            in[i].setD(pd[i]);
            in[i].setAlpha(alpha);
            in[i].setBeta(beta);
            auto extra = [&](int t) { return i == 0 ? extras.ptr[t] : extraPointer(t, i); };
            in[i].setBias(extra(PartitionedExtras::Bias));
            in[i].setScaleA(extra(PartitionedExtras::ScaleA));
            in[i].setScaleB(extra(PartitionedExtras::ScaleB));
            in[i].setScaleC(extra(PartitionedExtras::ScaleC));
            in[i].setScaleD(extra(PartitionedExtras::ScaleD));
            if(extras.alphaScalar)
                in[i].setScaleAlphaScalar(extra(PartitionedExtras::AlphaVec));
            else
                in[i].setScaleAlphaVec(extra(PartitionedExtras::AlphaVec));
            in[i].setAux(extra(PartitionedExtras::Aux));
            in[i].setAmaxD(extra(PartitionedExtras::AmaxD));
        }
        m_m      = m;
        m_n      = n;
        m_batch   = batch;
        m_ldd     = ldd;
        m_strideD = strideD;
        return m_gemm->setProblem(m,
                                  n,
                                  k,
                                  batch,
                                  lda,
                                  ldb,
                                  ldc,
                                  ldd,
                                  strideA,
                                  strideB,
                                  strideC,
                                  strideD,
                                  m_dim,
                                  epilogue,
                                  in);
    }

    // Copies the replicated inputs from the device 0 buffers to the partition devices. The
    // epilogue tensors are all copied: aux is an input of the gradient epilogues.
    void syncReplicas()
    {
        check(hipStreamSynchronize(m_streams[0]), "hipStreamSynchronize");
        for(int t = 0; t < 3; t++)
            for(size_t i = 1; i < m_streams.size() && m_replicated[t]; i++)
                check(hipMemcpy(m_replica[t][i - 1], m_src[t], m_bytes[t], hipMemcpyDefault),
                      "hipMemcpy");
        for(int t = 0; t < PartitionedExtras::Count; t++)
            for(size_t i = 1; i < m_extraReplica[t].size() + 1; i++)
                check(hipMemcpy(m_extraReplica[t][i - 1],
                                m_extras.ptr[t],
                                m_extras.bytes[t],
                                hipMemcpyDefault),
                      "hipMemcpy");
    }

    // After a run: copies each partition's slice of a replicated D (and aux and bias gradient)
    // into the device 0 buffer, and the largest amaxD into the device 0 amaxD, where the copy-back
    // and the check read them. Not part of a timed run.
    void gatherOutputs()
    {
        check(hipStreamSynchronize(m_streams[0]), "hipStreamSynchronize");
        using X = PartitionedExtras;
        for(size_t i = 1; i < m_streams.size(); i++)
        {
            int64_t offset = 0, size = 0;
            if(m_gemm->getSlice(i, offset, size) != HIPBLAS_STATUS_SUCCESS)
                throw std::runtime_error("getSlice failed");
            if(m_replicated[3])
                gatherMatrix(
                    m_src[3], m_replica[3][i - 1], m_ldd, m_strideD, m_dElem, offset, size);
            if(m_extras.auxOut && extraReplicated(X::Aux))
                gatherMatrix(m_extras.ptr[X::Aux],
                             m_extraReplica[X::Aux][i - 1],
                             m_extras.lde,
                             m_extras.strideE,
                             m_extras.auxElem,
                             offset,
                             size);
            // A bias gradient runs along the split dimension (setProblem refuses the others).
            if(m_extras.biasOut && extraReplicated(X::Bias))
                check(hipMemcpy(static_cast<char*>(const_cast<void*>(m_extras.ptr[X::Bias]))
                                    + offset * m_extras.biasElem,
                                static_cast<char*>(m_extraReplica[X::Bias][i - 1])
                                    + offset * m_extras.biasElem,
                                size * m_extras.biasElem,
                                hipMemcpyDefault),
                      "hipMemcpy");
        }
        // Each partition wrote the amax of its own slice; NaN (an unwritten sentinel) wins.
        if(m_extras.ptr[X::AmaxD] != nullptr && m_streams.size() > 1)
        {
            const bool f64  = m_extras.amaxType == HIP_R_64F;
            auto       read = [&](const void* p) {
                double v = 0;
                float  f = 0;
                check(hipMemcpy(f64 ? static_cast<void*>(&v) : static_cast<void*>(&f),
                                p,
                                f64 ? sizeof(double) : sizeof(float),
                                hipMemcpyDefault),
                      "hipMemcpy");
                return f64 ? v : double(f);
            };
            double amax = read(m_extras.ptr[X::AmaxD]);
            for(void* replica : m_extraReplica[X::AmaxD])
            {
                const double v = read(replica);
                amax = std::isnan(amax) || std::isnan(v) ? std::nan("") : std::max(amax, v);
            }
            const float amaxF = float(amax);
            check(
                hipMemcpy(const_cast<void*>(m_extras.ptr[X::AmaxD]),
                          f64 ? static_cast<const void*>(&amax) : static_cast<const void*>(&amaxF),
                          f64 ? sizeof(double) : sizeof(float),
                          hipMemcpyDefault),
                "hipMemcpy");
        }
    }

    hipblasStatus_t algoGetHeuristic(int                                            requestCount,
                                     const hipblaslt_ext::GemmPreference&           pref,
                                     std::vector<hipblasLtMatmulHeuristicResult_t>& results)
    {
        return m_gemm->algoGetHeuristic(requestCount, pref, results);
    }

    // The workspace size that every partition needs for `algo`, or a failure status.
    hipblasStatus_t isAlgoSupported(hipblasLtMatmulAlgo_t& algo, size_t& workspaceBytes)
    {
        std::vector<size_t> sizes;
        auto                status = m_gemm->isAlgoSupported(algo, sizes);
        workspaceBytes             = sizes.empty() ? 0 : *std::max_element(sizes.begin(), sizes.end());
        return status;
    }

    // `workspace0` is partition 0's workspace (the caller's); the others are allocated here.
    hipblasStatus_t initialize(const hipblasLtMatmulAlgo_t& algo, void* workspace0, size_t bytes)
    {
        syncReplicas();
        std::vector<void*> workspaces{workspace0};
        if(m_workspaces.empty())
            for(size_t i = 1; i < m_streams.size(); i++)
            {
                int previous = 0;
                check(hipGetDevice(&previous), "hipGetDevice");
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                void* ptr = nullptr;
                check(hipMalloc(&ptr, std::max<size_t>(bytes, 1)), "hipMalloc");
                m_workspaces.push_back(ptr);
                check(hipSetDevice(previous), "hipSetDevice");
            }
        workspaces.insert(workspaces.end(), m_workspaces.begin(), m_workspaces.end());
        m_gemm->setMaxWorkspaceBytes(bytes);
        return m_gemm->initialize(algo, workspaces, true, m_streams);
    }

    // Ready, set, go: the other partitions wait for the work already queued on stream0 (a
    // sentinel fill of D, for example). Needed once after such work, not on every launch.
    void checkpoint()
    {
        const uint64_t gate = ++m_gate;
        check(hipStreamWriteValue64(m_streams[0], m_counters.back(), gate, 0),
              "hipStreamWriteValue64");
        for(size_t i = 1; i < m_streams.size(); i++)
            check(hipStreamWaitValue64(
                      m_streams[i], m_counters.back(), gate, hipStreamWaitValueGte),
                  "hipStreamWaitValue64");
    }

    // The instruction cache flush of --flush on the other partitions; the caller's stream gets
    // its own from the timing loop. So every partition starts its next slice after a flush.
    void flushOthers(int32_t grid)
    {
        int previous = 0;
        check(hipGetDevice(&previous), "hipGetDevice");
        for(size_t i = 1; i < m_streams.size(); i++)
        {
            check(hipSetDevice(m_devices[i]), "hipSetDevice");
            hipblaslt_bench::launch_flush_icache(grid, m_streams[i]);
        }
        check(hipSetDevice(previous), "hipSetDevice");
    }

    // One launch of every partition, joined on the GPU (PartitionedGemm::run does not join
    // them), the way the TensileLite client joins a split: after its slice every partition
    // writes the launch number into its own counter and waits for the other counters. So
    // stream0 sees the whole span, and the next launch starts when this one has finished
    // everywhere.
    hipblasStatus_t run()
    {
        auto status = m_gemm->run(m_streams);
        if(status != HIPBLAS_STATUS_SUCCESS || m_streams.size() < 2)
            return status;
        const uint64_t launch = ++m_launch;
        const size_t count = m_streams.size();
        for(size_t i = 0; i < count; i++)
        {
            check(hipStreamWriteValue64(m_streams[i], m_counters[i], launch, 0),
                  "hipStreamWriteValue64");
            for(size_t k = 1; k < count; k++)
                check(hipStreamWaitValue64(m_streams[i],
                                           m_counters[(i + k) % count],
                                           launch,
                                           hipStreamWaitValueGte),
                      "hipStreamWaitValue64");
        }
        return status;
    }

private:
    static void check(hipError_t e, const char* what)
    {
        if(e != hipSuccess)
            throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }

    // Whether epilogue tensor `t` has a copy per partition: amaxD always, the others when the
    // matrix they follow is replicated.
    bool extraReplicated(int t) const
    {
        const int follows = m_extras.follows(t);
        return follows < 0 || m_replicated[follows];
    }

    // Partition i's pointer to epilogue tensor `t` (i >= 1).
    const void* extraPointer(int t, size_t i) const
    {
        if(m_extras.ptr[t] == nullptr)
            return nullptr;
        return extraReplicated(t) ? m_extraReplica[t][i - 1] : m_extras.ptr[t];
    }

    // Copies slice [offset, offset + size) of a column-major m x n matrix (per batch) from a
    // partition's copy into the device 0 one. An M slice is `size` rows of every column, an N
    // slice is `size` whole columns, and a batch slice is `size` whole matrices.
    void gatherMatrix(const void* dst0,
                      const void* src,
                      int64_t     ld,
                      int64_t     stride,
                      size_t      elem,
                      int64_t     offset,
                      int64_t     size)
    {
        char*        dst   = static_cast<char*>(const_cast<void*>(dst0));
        const char*  from  = static_cast<const char*>(src);
        const size_t pitch = size_t(ld) * elem;
        if(m_dim == hipblaslt_experimental::SplitDim::Batch)
        {
            for(int64_t b = offset; b < offset + size; b++)
            {
                const size_t at = size_t(b) * size_t(stride) * elem;
                check(hipMemcpy2D(dst + at,
                                  pitch,
                                  from + at,
                                  pitch,
                                  size_t(m_m) * elem,
                                  size_t(m_n),
                                  hipMemcpyDefault),
                      "hipMemcpy2D");
            }
            return;
        }
        const bool   splitM     = m_dim == hipblaslt_experimental::SplitDim::M;
        const size_t elemOffset = splitM ? size_t(offset) : size_t(offset) * size_t(ld);
        const size_t width      = (splitM ? size_t(size) : size_t(m_m)) * elem;
        const size_t height     = splitM ? size_t(m_n) : size_t(size);
        for(int64_t b = 0; b < m_batch; b++)
        {
            const size_t at = (size_t(b) * size_t(stride) + elemOffset) * elem;
            check(hipMemcpy2D(dst + at, pitch, from + at, pitch, width, height, hipMemcpyDefault),
                  "hipMemcpy2D");
        }
    }

    hipblaslt_experimental::SplitDim                       m_dim;
    size_t                                                 m_dElem = 0;
    bool                                                   m_replicated[4] = {};
    std::vector<void*>                                     m_replica[4]; // partitions 1..N-1
    PartitionedExtras                                      m_extras;
    std::vector<void*> m_extraReplica[PartitionedExtras::Count]; // partitions 1..N-1
    const void*                                            m_src[4]   = {};
    size_t                                                 m_bytes[4] = {};
    int64_t m_m = 0, m_n = 0, m_batch = 1, m_ldd = 0, m_strideD = 0;
    std::vector<std::unique_ptr<hipblaslt_local_handle>>   m_handleOwners;
    std::vector<int>                                       m_devices; // device of each partition
    std::vector<hipStream_t>                               m_streams; // [0] is the caller's
    std::vector<void*>                                     m_workspaces; // partitions 1..N-1
    std::vector<uint64_t*>                                 m_counters; // per partition + gate, host memory
    uint64_t                                               m_launch = 0;
    uint64_t                                               m_gate   = 0;
    std::unique_ptr<hipblaslt_experimental::PartitionedGemm> m_gemm;
};

void testing_matmul_with_bias(const Arguments&                                  arg,
                              std::span<const hipblaslt::client::MatmulProblem> matmulProblems,
                              const hipblaslt::client::MatmulDataTypes&         dataTypes)
{
    validate_bias_gradient_batch_count(arg, arg.batch_count);
    const auto& firstProblem = matmulProblems.front();

    const hipDataType          TiA             = firstProblem.a.apiType;
    const hipDataType          TiB             = firstProblem.b.apiType;
    const hipDataType          TiC             = firstProblem.c.apiType;
    const hipDataType          To              = firstProblem.d.apiType;
    const hipDataType          Tc              = dataTypes.computeScalar;
    const hipDataType          TciA            = dataTypes.computeInputA;
    const hipDataType          TciB            = dataTypes.computeInputB;
    const hipDataType          Talpha          = dataTypes.coefficient;
    const hipDataType          Tbias           = dataTypes.biasStorage;
    const hipDataType          Taux            = dataTypes.auxiliary;
    const hipblasOperation_t   transA          = firstProblem.operationA;
    const hipblasOperation_t   transB          = firstProblem.operationB;
    const hipblasLtBatchMode_t batchMode       = firstProblem.batchMode;
    const bool                 do_grouped_gemm = arg.grouped_gemm > 0;
    const int32_t              problem_count   = static_cast<int32_t>(matmulProblems.size());
    const bool do_swizzle_a = arg.swizzle_a && hipblaslt::client::supportsMatmulSwizzle(TiA);
    const bool do_swizzle_b = arg.swizzle_b && hipblaslt::client::supportsMatmulSwizzle(TiB);

    hipDeviceProp_t mxProperties{};
    if(isBlockScaling(arg.scaleA) || isBlockScaling(arg.scaleB))
        CHECK_HIP_ERROR(hipGetDeviceProperties(&mxProperties, 0));
    const auto mxScaleLayout = [&](hipblaslt_scaling_format format) {
        return isBlockScaling(format) ? hipblaslt::hostnumerics::mxScaleStorageLayoutForFormat(
                   format, mxProperties.gcnArchName)
                                      : hipblaslt::hostnumerics::MxScaleStorageLayout::Natural;
    };

    const auto mxScaleLayoutA = mxScaleLayout(arg.scaleA);
    const auto mxScaleLayoutB = mxScaleLayout(arg.scaleB);

    if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        if(arg.scaleA != hipblaslt_scaling_format::none
           && arg.scaleA != hipblaslt_scaling_format::Scalar)
        {
            hipblaslt_cout << "Only Tensorwide scaling is supported for General Batched GEMM"
                           << std::endl;
            return;
        }
        if(arg.scaleB != hipblaslt_scaling_format::none
           && arg.scaleB != hipblaslt_scaling_format::Scalar)
        {
            hipblaslt_cout << "Only Tensorwide scaling is supported for General Batched GEMM"
                           << std::endl;
            return;
        }
    }

    auto  preparation          = hipblaslt::client::prepareMatmulProblems(arg,
                                                                matmulProblems,
                                                                dataTypes,
                                                                do_swizzle_a,
                                                                do_swizzle_b,
                                                                mxScaleLayoutA,
                                                                mxScaleLayoutB,
                                                                hipblaslt_get_arch());
    auto& preparedProblems     = preparation.problems;
    auto& firstPreparedProblem = preparedProblems.front();
    for(const auto& preparedProblem : preparedProblems)
    {
        if(preparedProblem.a.replacedUnsupportedBatchStride)
            hipblaslt_cerr << "Warning: swizzle_a does not yet support arbitrary stride_a!"
                           << std::endl;
        if(preparedProblem.b.replacedUnsupportedBatchStride)
            hipblaslt_cerr << "Warning: swizzle_b does not yet support arbitrary stride_b!"
                           << std::endl;
    }

    double gpu_time_used, cpu_time_used, gpu_mem_gbytes;
    gpu_time_used = cpu_time_used = gpu_mem_gbytes = 0.0;
    bool                   HMM                     = arg.HMM;
    hipblaslt_local_handle handle{arg};
    CHECK_HIPBLASLT_ERROR(
        hipblasLtSetSmCountTarget(handle, hipblaslt_bench_options::sm_count_target()));
    // The stream must be declared before every device buffer, including placedWorkspace. Locals
    // are destroyed in reverse order, so the buffers go first and ~PlacedRegion's
    // hipDeviceSynchronize() drains this stream before it is destroyed. Before ROCm 7.1,
    // destroying a stream with pending work leaks its last command, which keeps a placed window
    // alive and breaks a later hipMemAddressFree at the same address.
    HipStreamOwner stream_owner;
    CHECK_HIP_ERROR(hipStreamCreate(stream_owner.put()));
    hipStream_t stream = stream_owner; // non-owning copy; some helpers take hipStream_t&

    using HipEventOwner
        = std::unique_ptr<std::remove_pointer_t<hipEvent_t>, decltype(&hipEventDestroy)>;
    hipEvent_t event_gpu_time_start, event_gpu_time_end;
    CHECK_HIP_ERROR(hipEventCreate(&event_gpu_time_start));
    HipEventOwner event_gpu_time_start_owner{event_gpu_time_start, &hipEventDestroy};
    CHECK_HIP_ERROR(hipEventCreate(&event_gpu_time_end));
    HipEventOwner event_gpu_time_end_owner{event_gpu_time_end, &hipEventDestroy};

    // --partitions N (validated in testing_matmul): the problem is run as slices on N devices.
    const bool                      partitioned = arg.partitions > 1;
    std::unique_ptr<PartitionedRun> partitionedRun;
    if(partitioned)
        partitionedRun = std::make_unique<PartitionedRun>(arg, handle, stream, transA, transB);
    // Whether the C++ extension objects (Gemm, or PartitionedGemm) launch the problem.
    const bool useExtPath = arg.use_ext || partitioned;

    const bool useDeviceAlpha = arg.scaleAlpha_vector || arg.device_scalar_alpha;
    if(arg.device_scalar_alpha && arg.scaleAlpha_vector)
    {
        hipblaslt_cout << "device_scalar_alpha and scaleAlpha_vector are mutually exclusive."
                       << std::endl;
        return;
    }

    int64_t rotating = static_cast<int64_t>(arg.rotating) * 1024 * 1024;

    struct MatmulRuntimeProblem
    {
        explicit MatmulRuntimeProblem(const hipblaslt::client::MatmulProblem& problem)
            : matrixA(problem.a.rows(),
                      problem.a.columns(),
                      problem.a.leadingDimension(),
                      problem.a.apiType)
            , matrixB(problem.b.rows(),
                      problem.b.columns(),
                      problem.b.leadingDimension(),
                      problem.b.apiType)
            , matrixC(problem.c.rows(),
                      problem.c.columns(),
                      problem.c.leadingDimension(),
                      problem.c.apiType)
            , matrixD(problem.d.rows(),
                      problem.d.columns(),
                      problem.d.leadingDimension(),
                      problem.d.apiType)
        {
        }

        void*                                     alphaPointer = nullptr;
        hipblaslt_local_matrix_layout             matrixA;
        hipblaslt_local_matrix_layout             matrixB;
        hipblaslt_local_matrix_layout             matrixC;
        hipblaslt_local_matrix_layout             matrixD;
        std::vector<hipblaslt_local_matmul_descr> matmulDescriptors;
    };
    std::vector<MatmulRuntimeProblem> runtimeProblems;
    runtimeProblems.reserve(matmulProblems.size());
    for(const auto& problem : matmulProblems)
        runtimeProblems.emplace_back(problem);
    const auto& firstRuntimeProblem = runtimeProblems.front();

    std::vector<HipDeviceBuffer> dA, dB, dC, dD, dE, dBias;
    auto&                        dOutput = firstProblem.cEqualsD ? dC : dD;
    std::vector<HipDeviceBuffer> dScaleAlphaVec, dScaleA, dScaleB, dScaleC, dScaleD, dScaleE,
        dAmaxD;

    std::vector<HipHostBuffer> hE, hE_gold, hBias, hBias_gold;
    std::vector<HipHostBuffer> hA, hB, hC, hD_gold, hD_1;
    // Views of the initialized inputs and their immutable verification plans,
    // shared by every solution.
    std::vector<std::vector<roc::hostnumerics::Tensor>> freivaldsA(problem_count),
        freivaldsB(problem_count), freivaldsC(problem_count);
    std::vector<std::vector<roc::hostnumerics::FreivaldsPlan>> freivaldsPlans(problem_count);
    std::vector<HipHostBuffer> hScaleAlphaVec, hScaleA, hScaleB, hScaleC, hScaleD, hScaleE,
        hAmaxD_gold, hAmaxD, hD_gold_epl, hBias_gold_epl;

    // Keep the decoded MX values as Tensors, one per problem and batch. This
    // preserves their compact logical layout without reconstructing it from
    // product allocation strides or converting element offsets to bytes.
    std::vector<std::vector<roc::hostnumerics::Tensor>> refA, refB;

    gpu_mem_gbytes = static_cast<double>(preparation.rotatingBytes) / (1024 * 1024 * 1024);

    // freivalds alone needs compact host inputs and no full host reference.
    const bool freivalds_only
        = arg.freivalds && !(arg.unit_check || arg.norm_check || arg.allclose_check);
    const bool compactHostInputs = freivalds_only && !arg.dump_matrix;
    const auto hostInputElements = [&](const hipblaslt::client::MatmulMatrix& matrix) {
        return compactHostInputs ? matrix.layout.shape().elementCount() : matrix.allocationElements;
    };
    const auto hostInputLayout = [&](const hipblaslt::client::MatmulMatrix& matrix) {
        return compactHostInputs ? roc::hostnumerics::Layout::contiguousFirstDimensionFastest(
                   matrix.layout.shape())
                                 : matrix.layout;
    };
    const bool numericalValidation
        = arg.freivalds || arg.unit_check || arg.norm_check || arg.allclose_check;
    const bool checkOutputs = numericalValidation || arg.bounds_check;
    const bool inputChecks  = checkOutputs || arg.uniform_check != hipblaslt_uniform_check::none;
    const bool prepareC     = hipblaslt::client::needsMatmulHostC(arg, inputChecks);
    const bool deviceHplInputs
        = hipblaslt::client::canGenerateDenseHplInputs(arg, matmulProblems, inputChecks);
    if(arg.freivalds || arg.bounds_check)
    {
        std::string why;
        if(arg.freivalds)
            why = freivalds_unsupported_reason(
                arg, batchMode, do_swizzle_a || do_swizzle_b, TiA, TiB, TiC, To, Tc);
        if(why.empty() && arg.bounds_check)
        {
            if(batchMode != HIPBLASLT_BATCH_MODE_STRIDED || arg.grouped_gemm > 0)
                why = "bounds_check supports single strided-batched GEMMs only";
            else if(do_swizzle_a || do_swizzle_b)
                why = "bounds_check does not support swizzled operands";
            else
                for(hipDataType type : {TiA, TiB, TiC, To, Taux, Tbias})
                    if(!supported_validation_type(type, &why))
                        break;
        }
        for(int i = 0; i < problem_count && why.empty(); i++)
        {
            if(isBlockScaling(arg.scaleA)
               && (matmulProblems[i].a.leadingDimension() != matmulProblems[i].a.rows()
                   || matmulProblems[i].b.leadingDimension() != matmulProblems[i].b.rows()))
                why = "validation with MX scales requires lda and ldb equal to the rows stored";
            else if(matmulProblems[i].a.leadingDimension() < matmulProblems[i].a.rows()
                    || matmulProblems[i].b.leadingDimension() < matmulProblems[i].b.rows()
                    || matmulProblems[i].c.leadingDimension() < matmulProblems[i].m
                    || matmulProblems[i].d.leadingDimension() < matmulProblems[i].m)
                why = "validation requires each leading dimension to be at least the number of "
                      "rows stored";
            else if(matmulProblems[i].batchCount > 1
                    && (matmulProblems[i].a.batchStride()
                            < matmulProblems[i].a.leadingDimension() * matmulProblems[i].a.columns()
                        || matmulProblems[i].b.batchStride()
                               < matmulProblems[i].b.leadingDimension()
                                     * matmulProblems[i].b.columns()
                        || matmulProblems[i].c.batchStride()
                               < matmulProblems[i].c.leadingDimension() * matmulProblems[i].n
                        || matmulProblems[i].d.batchStride()
                               < matmulProblems[i].d.leadingDimension() * matmulProblems[i].n))
                why = "validation requires batch strides that do not overlap";
        }
        if(!why.empty())
        {
            HIPBLASLT_FAIL(why);
        }
    }

    if(arg.placement[0])
    {
        static const char* operands[]
            = {"a", "b", "c", "d", "bias", "scale_alpha_vec", "scale_a", "scale_b", "workspace"};
        std::string why;
        if(!arg.bounds_check)
            why = "placement requires bounds_check";
        else if(std::none_of(std::begin(operands), std::end(operands), [&](const char* o) {
                    return !strcmp(o, arg.placement);
                }))
            why = std::string("unknown placement operand '") + arg.placement + "'";
        else if(HMM)
            why = "placement does not support HMM";
        else if(rotating > 0)
            why = "placement requires a single buffer; disable rotating buffers";
        else if(arg.c_equal_d && !strcmp(arg.placement, "d"))
            why = "with c_equal_d, D is C: place c instead of d";
        else if(!strcmp(arg.placement, "bias") && !arg.bias_vector)
            why = "placing the bias requires bias_vector";
        else if(!strcmp(arg.placement, "scale_alpha_vec") && !arg.scaleAlpha_vector)
            why = "placing the scaleAlpha vector requires scaleAlpha_vector";
        else if((!strcmp(arg.placement, "scale_a") && !isBlockScaling(arg.scaleA))
                || (!strcmp(arg.placement, "scale_b") && !isBlockScaling(arg.scaleB)))
            why = "placing scale_a or scale_b requires MX block scales";
        if(!why.empty())
        {
            HIPBLASLT_FAIL(why);
        }
    }

    if(arg.validation_iters != 1 || arg.validation_inject != -1)
    {
        std::string why;
        if(!checkOutputs)
            why = "validation_iters requires a numerical verifier or bounds_check";
        else if(arg.validation_iters < 1)
            why = "validation_iters must be at least 1";
        else if(arg.validation_inject < -1)
            why = "validation_inject must be -1 (no injection) or an iteration number";
        else if(arg.validation_inject >= arg.validation_iters)
            why = "validation_inject must name an iteration below validation_iters";
        else if(arg.validation_inject >= 0
                && (batchMode != HIPBLASLT_BATCH_MODE_STRIDED || arg.grouped_gemm > 0))
            why = "validation_inject supports single strided-batched GEMMs only";
        else if(arg.validation_inject >= 0 && !numericalValidation)
            why = "validation_inject requires a numerical verifier";
        if(!why.empty())
        {
            HIPBLASLT_FAIL(why);
        }
    }

    if(arg.uniform_check_inject && arg.uniform_check == hipblaslt_uniform_check::none)
    {
        HIPBLASLT_FAIL("uniform_check_inject requires uniform_check");
    }

    // The self-test counts the allclose failures that validation reports per solution: unit_check
    // and norm_check would fail the case outright on the NaN in the skipped solution's D. The
    // skipped solution follows one that wrote D.
    if(arg.skip_launch_solution != -1)
    {
        std::string why;
        if(arg.skip_launch_solution < 1)
            why = "skip_launch_solution must be -1 (none) or a position after the first solution";
        else if(!arg.allclose_check || arg.unit_check || arg.norm_check || arg.freivalds
                || arg.bounds_check || arg.c_equal_d)
            why = "skip_launch_solution requires allclose_check, without unit_check, norm_check, "
                  "freivalds, bounds_check or c_equal_d";
        else if(arg.use_ext || arg.grouped_gemm || batchMode != HIPBLASLT_BATCH_MODE_STRIDED)
            why = "skip_launch_solution supports only the C API with strided batches";
        if(!why.empty())
        {
            HIPBLASLT_FAIL(why);
        }
    }

    // uniform_check: ucRows and ucCols say whether the row or column direction runs. A requested
    // direction that cannot run says why on stderr and its solutions report skip; a reason found
    // here also leaves its inputs as generated.
    const bool  ucRowOn = arg.uniform_check == hipblaslt_uniform_check::row;
    const bool  ucColOn = arg.uniform_check == hipblaslt_uniform_check::column;
    bool        ucRows = ucRowOn, ucCols = ucColOn;
    std::string ucSkip;
    auto        skipUniformCheck = [&](bool& on, const char* direction, const std::string& why) {
        on     = false;
        ucSkip = why;
        hipblaslt_cerr << "uniform_check " << direction << " not done: " << why << std::endl;
    };
    auto subByte = [](hipDataType t) {
        const int v = static_cast<int>(t);
        return v == HIP_R_4F_E2M1 || v == HIP_R_6F_E2M3 || v == HIP_R_6F_E3M2 || t == HIP_R_4I
               || t == HIP_R_4U;
    };
    const char* cEqualD = arg.c_equal_d && (arg.beta != 0 || arg.betai != 0)
                              ? "c_equal_d with a nonzero beta: each launch reads the D the "
                                "previous launch wrote"
                              : nullptr;
    if(ucRows)
    {
        if(std::ranges::all_of(matmulProblems, [](const auto& problem) { return problem.m <= 1; }))
            skipUniformCheck(ucRows, "row", "M is 1: D has a single row, so no row is compared");
        else if(arg.partitions > 1)
            skipUniformCheck(ucRows,
                             "row",
                             "--partitions: each partition runs its own GEMM on its slice of D");
        else if(cEqualD)
            skipUniformCheck(ucRows, "row", cEqualD);
        else if(isW4A16Scaling(arg.scaleA))
            skipUniformCheck(ucRows, "row", "w4a16 group scales");
        else if(isBlockScaling(arg.scaleA))
        {
            if(transA != HIPBLAS_OP_T)
                skipUniformCheck(ucRows, "row", "MX A requires transA=T");
            else if(mxScaleLayoutA != hipblaslt::hostnumerics::MxScaleStorageLayout::Natural)
                skipUniformCheck(ucRows, "row", "MX A with padded or preswizzled scales");
            for(const auto& problem : matmulProblems)
                if(ucRows && (problem.a.leadingDimension() != problem.k || problem.k % 128 != 0))
                    skipUniformCheck(
                        ucRows, "row", "MX A requires lda equal to K and K a multiple of 128");
        }
        else if(subByte(TiA))
            skipUniformCheck(ucRows, "row", "sub-byte A without MX scales");
    }
    if(ucCols)
    {
        if(std::ranges::all_of(matmulProblems, [](const auto& problem) { return problem.n <= 1; }))
            skipUniformCheck(
                ucCols, "column", "N is 1: D has a single column, so no column is compared");
        else if(arg.partitions > 1)
            skipUniformCheck(ucCols,
                             "column",
                             "--partitions: each partition runs its own GEMM on its slice of D");
        else if(cEqualD)
            skipUniformCheck(ucCols, "column", cEqualD);
        else if(isBlockScaling(arg.scaleB))
            skipUniformCheck(ucCols, "column", "block-scaled B");
        else if(subByte(TiB))
            skipUniformCheck(ucCols, "column", "sub-byte B without block scales");
    }
    if(ucRows || ucCols)
    {
        // Every summation order gives the same D for these inputs.
        const auto init    = arg.initialization;
        auto       integer = [](hipDataType t) {
            return t == HIP_R_8I || t == HIP_R_8U || t == HIP_R_32I || t == HIP_R_4I
                   || t == HIP_R_4U;
        };
        if(init == hipblaslt_initialization::rand_int
           || init == hipblaslt_initialization::integer_exact
           || init == hipblaslt_initialization::zero || init == hipblaslt_initialization::special
           || init == hipblaslt_initialization::fp16_accumulator_probe
           || init == hipblaslt_initialization::inf || init == hipblaslt_initialization::neg_inf
           || init == hipblaslt_initialization::inf_neg_inf || init == hipblaslt_initialization::nan
           || init == hipblaslt_initialization::neg_zero)
            hipblaslt_cerr << "warning: --uniform_check with initialization "
                           << hipblaslt_initialization2string(init)
                           << ": these inputs sum exactly in any order, so a pass shows little; "
                              "use hpl, trig_float or norm_dist"
                           << std::endl;
        else if(integer(TiA) || integer(TiB))
            hipblaslt_cerr << "warning: --uniform_check with integer input types: they sum "
                              "exactly in any order, so a pass shows little"
                           << std::endl;
    }

    hipblaslt::hostnumerics::IntegerExactPattern iePattern
        = hipblaslt::hostnumerics::IntegerExactPattern::Standard;
    if(arg.integer_exact_pattern[0])
    {
        std::string why;
        if(arg.initialization != hipblaslt_initialization::integer_exact)
            why = "integer_exact_pattern requires initialization: integer_exact";
        else if(!hipblaslt::hostnumerics::parseIntegerExactPattern(arg.integer_exact_pattern,
                                                                   iePattern))
            why = std::string("unknown integer_exact_pattern '") + arg.integer_exact_pattern
                  + "'; use ternary or sparse_k";
        if(!why.empty())
        {
            HIPBLASLT_FAIL(why);
        }
    }

    if(arg.requires_streamk)
    {
        std::string why = streamk_unavailable_reason();
        if(!why.empty())
        {
#ifdef GOOGLE_TEST
            GTEST_SKIP() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
    }

    // Calculating block count
    auto    plan        = hipblaslt_bench::compute_rotating_buffer_plan(arg.adaptive,
                                                              arg.max_iters,
                                                              arg.cold_iters,
                                                              arg.iters,
                                                              rotating,
                                                              preparation.rotatingBytes);
    int32_t block_count = plan.block_count;
    if(block_count <= 0)
        throw std::logic_error("Rotating-buffer planning produced no storage blocks.");
    const auto rotatingBlockAddress = [block_count](HipDeviceBuffer& buffer, int32_t block) {
        if(block < 0 || block >= block_count)
            throw std::out_of_range("Rotating-buffer block index is out of range.");
        const size_t blockCount = static_cast<size_t>(block_count);
        if(buffer.getNumBytes() % blockCount != 0)
            throw std::logic_error("Rotating-buffer allocation cannot be divided into blocks.");
        return static_cast<void*>(buffer.as<std::byte>()
                                  + static_cast<size_t>(block)
                                        * (buffer.getNumBytes() / blockCount));
    };
    // Scatter compact generated inputs without allocating their device padding on the host.
    // Copying only the logical region also preserves C's poison when C and D share storage.
    const auto copyHostInputToDevice = [&](HipDeviceBuffer&                       device,
                                           const HipHostBuffer&                   host,
                                           const hipblaslt::client::MatmulMatrix& matrix) {
        if(!compactHostInputs)
            return synchronize(device, host, block_count, stream);
        const size_t elementBytes = device_element_size(matrix.apiType);
        const size_t rows         = static_cast<size_t>(matrix.rows());
        const size_t columns      = static_cast<size_t>(matrix.columns());
        if(rows == 0 || columns == 0)
            return hipSuccess;
        for(int32_t block = 0; block < block_count; ++block)
            for(size_t batch = 0; batch < matrix.layout.shape()[2]; ++batch)
            {
                const size_t offset = static_cast<size_t>(block) * matrix.allocationElements
                                      + batch * static_cast<size_t>(matrix.batchStride());
                const auto error = hipMemcpy2DAsync(
                    device.as<char>() + offset * elementBytes,
                    static_cast<size_t>(matrix.leadingDimension()) * elementBytes,
                    host.as<char>() + batch * rows * columns * elementBytes,
                    rows * elementBytes,
                    rows * elementBytes,
                    columns,
                    device.use_HMM ? hipMemcpyHostToHost : hipMemcpyHostToDevice,
                    stream);
                if(error != hipSuccess)
                    return error;
            }
        return hipStreamSynchronize(stream);
    };
    if(rotating > 0)
    {
        hipblaslt_cout << "Rotating buffer " << rotating / (1024 * 1024) << " MiB. "
                       << "Needed Size: " << preparation.rotatingBytes / (1024 * 1024) << " MiB. "
                       << "Needed block count: " << block_count;
        if(plan.capped)
            hipblaslt_cout << " (Capped to max iters: " << plan.iter_cap << ")";
        hipblaslt_cout << std::endl;
    }

    // Check every test and the benchmark's large validation cases before allocating.
    // Include retained inputs and reference plans as well as temporary conversion storage.
#ifdef GOOGLE_TEST
    const bool                         memoryPreflight = true;
    std::optional<MemoryEstimateCheck> memoryEstimateCheck;
#else
    const bool memoryPreflight = arg.freivalds;
#endif
    // Strided batches: once the CPU reference has read hC, it is needed again only to restore C
    // under c_equal_d, so it is released before hD_1, the device result, is allocated. Freivalds
    // keeps views of hC, which would keep its memory allocated. This lowers the host peak.
    const auto hD_1_follows_hC = [&](int i) {
        return prepareC && batchMode == HIPBLASLT_BATCH_MODE_STRIDED
               && preparedProblems[i].outputCopyElements != 0 && !arg.c_equal_d && !arg.freivalds;
    };

    if(memoryPreflight)
    {
        const size_t sizeTo = realDataTypeSize(To), sizeC = realDataTypeSize(TiC),
                     sizeAlpha = realDataTypeSize(Talpha);
        const size_t copies
            = batchMode == HIPBLASLT_BATCH_MODE_STRIDED ? 1 : size_t(std::max(arg.batch_count, 1));
        const bool hostReference = arg.unit_check || arg.norm_check || arg.allclose_check;
        size_t     hostBytes = 0, deviceBytes = 0, transientBytes = 0;
        for(int i = 0; i < problem_count; ++i)
        {
            const auto&  problem  = matmulProblems[i];
            const auto&  prepared = preparedProblems[i];
            const size_t m = size_t(problem.m), n = size_t(problem.n), k = size_t(problem.k);
            const size_t batches   = size_t(problem.batchCount);
            const size_t auxiliary = problem.auxiliaryAllocationElements();
            deviceBytes += (prepared.a.elements * realDataTypeSize(TiA)
                            + prepared.b.elements * realDataTypeSize(TiB)
                            + problem.c.allocationElements * sizeC
                            + (arg.c_equal_d ? 0 : problem.d.allocationElements) * sizeTo
                            + auxiliary * realDataTypeSize(Taux)
                            + prepared.biasElements * realDataTypeSize(Tbias)
                            + (prepared.scaleAlphaElements
                               + (prepared.a.scaleElements + prepared.b.scaleElements) * batches)
                                  * sizeAlpha)
                           * size_t(block_count) * copies;
            const bool mxA = isBlockScaling(arg.scaleA), mxB = isBlockScaling(arg.scaleB);
            if(arg.freivalds)
            {
                hostBytes += batches
                             * (m * k * (mxA ? 2 * sizeof(float) : realDataTypeSize(TiA))
                                + k * n * (mxB ? 2 * sizeof(float) : realDataTypeSize(TiB))
                                + m * n * sizeC);
                const size_t planCount = batches * (arg.use_e && !arg.gradient ? 2 : 1);
                hostBytes += planCount
                                 * (m * k * (mxA ? sizeof(float) : realDataTypeSize(TiA))
                                    + k * n * (mxB ? sizeof(float) : realDataTypeSize(TiB))
                                    + m * n * sizeC + m * realDataTypeSize(Tbias)
                                    + 3 * (m + n) * sizeof(uint64_t))
                             + 12 * (m + n + k) * sizeof(uint64_t);
            }
            else
                hostBytes += batches * ((mxA ? m * k : 0) + (mxB ? k * n : 0)) * sizeof(float);
            if(isW4A16Scaling(arg.scaleA) && numericalValidation)
            {
                hostBytes += m * k * realDataTypeSize(TiB);
                if(isW4A16ZeroPoint(arg.scaleA))
                    transientBytes = std::max(
                        transientBytes, w4a16::zeroPointBytes(m, k / w4a16GroupSize(arg.scaleA)));
            }

            size_t     pinned = 0;
            const auto pin
                = [&](size_t bytes, size_t count) { pinned += host_pool_capacity(bytes) * count; };
            if(!deviceHplInputs)
            {
                pin(hostInputElements(problem.a) * realDataTypeSize(TiA), copies);
                pin(hostInputElements(problem.b) * realDataTypeSize(TiB), copies);
            }
            const size_t bytesC = hostInputElements(problem.c) * sizeC;
            const size_t bytesD = prepared.outputCopyElements * sizeTo;
            // hD_1 reuses hC's memory when the pool would hand it out for that size.
            const bool hD_1_reuses_hC = hD_1_follows_hC(i) && host_pool_capacity(bytesC) >= bytesD
                                        && host_pool_capacity(bytesC) < 2 * bytesD;
            if(prepareC)
                pin(bytesC, copies);
            pin(bytesD, hD_1_reuses_hC ? 1 : 2 * copies);
            pin(prepared.biasElements * realDataTypeSize(Tbias), 2 * copies);
            if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
            {
                // hD_gold_epl and hBias_gold_epl, which only the epilogue reference reads.
                if(prepared.epilogueEnabled)
                    pin(prepared.outputCopyElements * sizeAlpha, 2);
                pin(auxiliary * realDataTypeSize(Taux), arg.use_e && !arg.gradient ? 2 : 1);
            }
            pin(prepared.scaleAlphaElements * sizeAlpha, 1);
            pin(prepared.a.scaleElements * batches * sizeAlpha, 1);
            pin(prepared.b.scaleElements * batches * sizeAlpha, 1);
            hostBytes += pinned;
            if(do_swizzle_a)
                transientBytes
                    = std::max(transientBytes,
                               host_pool_capacity(prepared.a.elements * realDataTypeSize(TiA))
                                   + 3 * prepared.a.elements * realDataTypeSize(TiA));
            if(do_swizzle_b)
                transientBytes
                    = std::max(transientBytes,
                               host_pool_capacity(prepared.b.elements * realDataTypeSize(TiB))
                                   + 3 * prepared.b.elements * realDataTypeSize(TiB));
            if(hostReference && batches != 0)
            {
                using namespace hipblaslt::hostnumerics;
                const auto coefficient = [&](const computeTypeInterface& value) {
                    return scalarValue(value, Talpha).item<std::complex<double>>(castConversion);
                };
                // A separate output scale is generated after preflight. Allow for a non-unit
                // value unless the product's scale is applied in a later epilogue.
                const auto product
                    = referenceProduct(k,
                                       coefficient(prepared.alpha),
                                       coefficient(prepared.beta),
                                       !arg.scaleD || prepared.epilogueEnabled,
                                       scalarType(prepared.epilogueEnabled ? Talpha : To));
                transientBytes = std::max(
                    transientBytes,
                    referenceWorkspaceBytes(product, m, n, k, referenceAccumulatorType(Talpha)));
            }
        }
        const size_t sideScalars
            = size_t(arg.scaleC) + size_t(arg.scaleD) + size_t(arg.scaleE) + 2 * size_t(arg.amaxD);
        deviceBytes += size_t(arg.user_allocated_workspace) * size_t(block_count)
                       + size_t(problem_count) * sideScalars * sizeAlpha;
        hostBytes
            += size_t(problem_count) * sideScalars * host_pool_capacity(sizeAlpha) + transientBytes;
        const std::string why = validation_memory_shortfall(deviceBytes, hostBytes);
        if(!why.empty())
            SKIP_FOR_MEMORY(why);
#ifdef GOOGLE_TEST
        if(arg.threads <= 1)
            memoryEstimateCheck.emplace(hostBytes);
#endif
    }

    // Calculating block count end
    for(auto& runtimeProblem : runtimeProblems)
        runtimeProblem.matmulDescriptors.reserve(block_count);

    for(int i = 0; i < problem_count; i++)
    {
        const auto&   problem         = matmulProblems[i];
        auto&         preparedProblem = preparedProblems[i];
        auto&         runtimeProblem  = runtimeProblems[i];
        const int64_t batchStrideC    = problem.c.batchStride();
        const int64_t batchStrideD    = problem.d.batchStride();

        CHECK_HIPBLASLT_ERROR(runtimeProblem.matrixA.status());
        CHECK_HIPBLASLT_ERROR(runtimeProblem.matrixB.status());
        CHECK_HIPBLASLT_ERROR(runtimeProblem.matrixC.status());
        CHECK_HIPBLASLT_ERROR(runtimeProblem.matrixD.status());

        if(do_swizzle_a)
        {
            hipblasLtOrder_t orderA = hipblaslt::client::matmulOrderForDataType(TiA);
            CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                runtimeProblem.matrixA, HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderA, sizeof(orderA)));
        }

        if(do_swizzle_b)
        {
            hipblasLtOrder_t orderB = hipblaslt::client::matmulOrderForDataType(TiB);
            CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                runtimeProblem.matrixB, HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderB, sizeof(orderB)));
        }

        if((problem.batchCount > 1) || batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
        {
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixA,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                  &(problem.batchCount),
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixB,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                  &(problem.batchCount),
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixC,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                  &(problem.batchCount),
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixD,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                  &(problem.batchCount),
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixA,
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &(preparedProblem.a.batchStride),
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixB,
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &(preparedProblem.b.batchStride),
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixC,
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &batchStrideC,
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixD,
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &batchStrideD,
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
        {
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixA,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE,
                                                  &batchMode,
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixB,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE,
                                                  &batchMode,
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixC,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE,
                                                  &batchMode,
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(runtimeProblem.matrixD,
                                                  HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE,
                                                  &batchMode,
                                                  sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
        }

        runtimeProblem.matmulDescriptors.emplace_back(arg.compute_type, arg.scale_type);
        auto& primaryMatmul = runtimeProblem.matmulDescriptors.front();
        CHECK_HIPBLASLT_ERROR(primaryMatmul.status());

        EXPECT_HIPBLAS_STATUS(
            hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                            HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT,
                                            &TciA,
                                            sizeof(void*)),
            HIPBLAS_STATUS_SUCCESS);

        EXPECT_HIPBLAS_STATUS(
            hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                            HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT,
                                            &TciB,
                                            sizeof(void*)),
            HIPBLAS_STATUS_SUCCESS);
        CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
            primaryMatmul, HIPBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(int32_t)));
        CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
            primaryMatmul, HIPBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(int32_t)));

        // Forward CLI knobs from hipblaslt-bench into the matmul descriptor.
        {
            int32_t dyn = hipblaslt_bench_options::streamk_tile_scheduling_mode();
            if(dyn >= 0)
            {
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    primaryMatmul,
                    HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                    &dyn,
                    sizeof(dyn)));
            }
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            // allocate memory on device; the operand named by arg.placement crosses a 4 GiB
            // boundary. allocate() returns false when that placement failed.
            std::string placement_why;
            bool        placement_unsupported = false;
            auto        allocate              = [&](std::vector<HipDeviceBuffer>& v,
                                hipDataType                   type,
                                size_t                        elements,
                                const char*                   operand) {
                if(i == 0 && !strcmp(arg.placement, operand))
                {
                    v.emplace_back(type,
                                   elements,
                                   size_t(arg.placement_offset),
                                   &placement_why,
                                   &placement_unsupported);
                    return v.back().buf() != nullptr;
                }
                v.emplace_back(type, elements, HMM);
                return true;
            };
            CHECK_PLACEMENT(allocate(dA, TiA, preparedProblems[i].a.elements * block_count, "a"),
                            placement_unsupported,
                            placement_why);
            CHECK_DEVICE_ALLOCATION(hipGetLastError());
            CHECK_PLACEMENT(allocate(dB, TiB, preparedProblems[i].b.elements * block_count, "b"),
                            placement_unsupported,
                            placement_why);
            CHECK_DEVICE_ALLOCATION(hipGetLastError());
            CHECK_PLACEMENT(
                allocate(dC, TiC, matmulProblems[i].c.allocationElements * block_count, "c"),
                placement_unsupported,
                placement_why);
            CHECK_DEVICE_ALLOCATION(hipGetLastError());

            if(!firstProblem.cEqualsD)
            {
                CHECK_PLACEMENT(
                    allocate(dD, To, matmulProblems[i].d.allocationElements * block_count, "d"),
                    placement_unsupported,
                    placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            if(preparedProblem.biasElements * block_count != 0)
            {
                CHECK_PLACEMENT(
                    allocate(dBias, Tbias, preparedProblems[i].biasElements * block_count, "bias"),
                    placement_unsupported,
                    placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            if(useDeviceAlpha)
            {
                CHECK_PLACEMENT(allocate(dScaleAlphaVec,
                                         Talpha,
                                         preparedProblems[i].scaleAlphaElements * block_count,
                                         "scale_alpha_vec"),
                                placement_unsupported,
                                placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            if(arg.use_e)
            {
                dE.emplace_back(Taux, problem.auxiliaryAllocationElements() * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                dScaleA.emplace_back(Talpha, preparedProblem.a.scaleElements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else if(isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA))
            {
                // For MX format, use uint8_t for the scale (E8M0), allocate for all batches. A
                // placed scale buffer is typed int8 so its poison windows hold 0x28, which E8M0
                // reads as 2^-87: a misdirected scale read collapses its block toward zero.
                if(!strcmp(arg.placement, "scale_a"))
                    CHECK_PLACEMENT(allocate(dScaleA,
                                             HIP_R_8I,
                                             preparedProblems[i].a.scaleElements
                                                 * matmulProblems[i].batchCount * block_count,
                                             "scale_a"),
                                    placement_unsupported,
                                    placement_why);
                else
                    dScaleA.emplace_back(HIP_R_8U,
                                         preparedProblems[i].a.scaleElements
                                             * matmulProblems[i].batchCount * block_count,
                                         HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                dScaleB.emplace_back(Talpha, preparedProblem.b.scaleElements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else if(isBlockScaling(arg.scaleB))
            {
                // For MX format, use uint8_t for the scale (E8M0), allocate for all batches
                if(!strcmp(arg.placement, "scale_b"))
                    CHECK_PLACEMENT(allocate(dScaleB,
                                             HIP_R_8I,
                                             preparedProblems[i].b.scaleElements
                                                 * matmulProblems[i].batchCount * block_count,
                                             "scale_b"),
                                    placement_unsupported,
                                    placement_why);
                else
                    dScaleB.emplace_back(HIP_R_8U,
                                         preparedProblems[i].b.scaleElements
                                             * matmulProblems[i].batchCount * block_count,
                                         HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleC)
            {
                dScaleC.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleD)
            {
                dScaleD.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.amaxD)
            {
                dAmaxD.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleE)
            {
                dScaleE.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            // Naming: dX is in GPU (device) memory. hK is in CPU (host) memory
            if(!deviceHplInputs)
            {
                hA.emplace_back(TiA, hostInputElements(problem.a));
                hB.emplace_back(TiB, hostInputElements(problem.b));
            }
            if(prepareC)
                hC.emplace_back(TiC, hostInputElements(problem.c));
            hD_gold.emplace_back(To, preparedProblems[i].outputCopyElements);
            // hD_1 is allocated after the CPU reference, which may release hC first.
            if(preparedProblems[i].biasElements * block_count != 0)
            {
                hBias.emplace_back(Tbias, preparedProblem.biasElements);
                hBias_gold.emplace_back(Tbias, preparedProblem.biasElements);
            }

            // Only the epilogue reference reads these. Without an epilogue they are empty, so
            // that index i still means gemm i.
            const size_t epilogueElements
                = preparedProblem.epilogueEnabled ? preparedProblem.outputCopyElements : 0;
            hD_gold_epl.emplace_back(Talpha, epilogueElements);
            hBias_gold_epl.emplace_back(Talpha, epilogueElements); // Reduction for matrix D

            if(useDeviceAlpha)
                hScaleAlphaVec.emplace_back(Talpha, preparedProblem.scaleAlphaElements);

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                hScaleA.emplace_back(Talpha, preparedProblem.a.scaleElements);
            }
            else if(isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA))
            {
                hScaleA.emplace_back(HIP_R_8U,
                                     preparedProblem.a.scaleElements * problem.batchCount);
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                hScaleB.emplace_back(Talpha, preparedProblem.b.scaleElements);
            }
            else if(isBlockScaling(arg.scaleB))
            {
                hScaleB.emplace_back(HIP_R_8U,
                                     preparedProblem.b.scaleElements * problem.batchCount);
            }
            if(arg.scaleC)
                hScaleC.emplace_back(Talpha, 1);
            if(arg.scaleD)
                hScaleD.emplace_back(Talpha, 1);
            if(arg.amaxD)
            {
                hAmaxD_gold.emplace_back(Talpha, 1);
                hAmaxD.emplace_back(Talpha, 1);
            }
            if(arg.scaleE)
                hScaleE.emplace_back(Talpha, 1);

            if(arg.use_e)
            {
                hE.emplace_back(Taux, problem.auxiliaryAllocationElements());
                if(!arg.gradient)
                {
                    hE_gold.emplace_back(Taux, problem.auxiliaryAllocationElements());
                }
            }
        }
        else
        {
            if(arg.device_scalar_alpha)
            {
                dScaleAlphaVec.emplace_back(
                    Talpha, preparedProblem.scaleAlphaElements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                hScaleAlphaVec.emplace_back(Talpha, preparedProblem.scaleAlphaElements);
            }

            for(int batchCount = 0; batchCount < arg.batch_count; batchCount++)
            {
                // allocate memory on device
                dA.emplace_back(TiA, preparedProblem.a.elements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                dB.emplace_back(TiB, preparedProblem.b.elements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                dC.emplace_back(TiC, problem.c.allocationElements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());

                if(!firstProblem.cEqualsD)
                {
                    dD.emplace_back(To, problem.d.allocationElements * block_count, HMM);
                    CHECK_DEVICE_ALLOCATION(hipGetLastError());
                }

                if(preparedProblem.biasElements * block_count != 0)
                {
                    dBias.emplace_back(Tbias, preparedProblem.biasElements * block_count, HMM);
                    CHECK_DEVICE_ALLOCATION(hipGetLastError());
                }

                if(arg.scaleAlpha_vector)
                {
                    hipblaslt_cout << "General Batched GEMM does not support scaleAlpha_vector."
                                   << std::endl;
                    return;
                }

                if(arg.use_e)
                {
                    hipblaslt_cout << "General Batched GEMM does not support use_e." << std::endl;
                    return;
                }

                // Naming: dX is in GPU (device) memory. hK is in CPU (host) memory
                hA.emplace_back(TiA, problem.a.allocationElements);
                hB.emplace_back(TiB, problem.b.allocationElements);
                hC.emplace_back(TiC, problem.c.allocationElements);
                hD_gold.emplace_back(To, preparedProblem.outputCopyElements);
                hD_1.emplace_back(To, preparedProblem.outputCopyElements);
                if(preparedProblem.biasElements * block_count != 0)
                {
                    hBias.emplace_back(Tbias, preparedProblem.biasElements);
                    hBias_gold.emplace_back(Tbias, preparedProblem.biasElements);
                }
            }
            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::none)
            {
                dScaleA.emplace_back(Talpha, preparedProblem.a.scaleElements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::none)
            {
                dScaleB.emplace_back(Talpha, preparedProblem.b.scaleElements * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleC)
            {
                dScaleC.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleD)
            {
                dScaleD.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.amaxD)
            {
                hipblaslt_cout << "General Batched GEMM doesn't support Epilogues."
                               << "Only Scaling and Quantization is supported for post processing"
                               << std::endl;
                return;
            }
            if(arg.scaleE)
            {
                hipblaslt_cout << "General Batched GEMM doesn't support Epilogues."
                               << "Only Scaling and Quantization is supported for post processing"
                               << std::endl;
                return;
            }
            if(arg.scaleAlpha_vector)
            {
                hipblaslt_cout << "General Batched GEMM does not support scaleAlpha_vector."
                               << std::endl;
                return;
            }

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::none)
            {
                hScaleA.emplace_back(Talpha, preparedProblem.a.scaleElements);
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::none)
            {
                hScaleB.emplace_back(Talpha, preparedProblem.b.scaleElements);
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleC)
                hScaleC.emplace_back(Talpha, 1);
            if(arg.scaleD)
                hScaleD.emplace_back(Talpha, 1);
        }

        // A failed pinned allocation leaves a null buffer that the initialization below would
        // write through.
        CHECK_HOST_ALLOCATION(host_allocation_failure({&hA,
                                                       &hB,
                                                       &hC,
                                                       &hD_gold,
                                                       &hD_1,
                                                       &hBias,
                                                       &hBias_gold,
                                                       &hE,
                                                       &hE_gold,
                                                       &hScaleAlphaVec,
                                                       &hScaleA,
                                                       &hScaleB,
                                                       &hScaleC,
                                                       &hScaleD,
                                                       &hScaleE,
                                                       &hAmaxD_gold,
                                                       &hAmaxD,
                                                       &hD_gold_epl,
                                                       &hBias_gold_epl}));

        const bool positiveOnlyInitialization
            = arg.ulp_check
              && (arg.initialization == hipblaslt_initialization::hpl
                  || arg.initialization == hipblaslt_initialization::trig_float);

        const uint64_t initializationBaseSeed
            = arg.initialization == hipblaslt_initialization::norm_dist_one_special
                  ? hipblaslt::hostnumerics::oneSpecialInitializationSeed
                  : hipblaslt::hostnumerics::defaultInitializationSeed;
        const auto initializationSeed
            = [&](hipblaslt::hostnumerics::initialization::OperandSequence sequence,
                  size_t                                                   batch = 0,
                  uint64_t baseSeed = hipblaslt::hostnumerics::defaultInitializationSeed) {
                  const uint64_t sequencesPerBatch = static_cast<uint64_t>(
                      hipblaslt::hostnumerics::initialization::OperandSequence::Count);
                  const uint64_t batchesPerProblem
                      = static_cast<uint64_t>(std::max(problem.batchCount, 1));
                  const uint64_t sequenceIndex
                      = (static_cast<uint64_t>(i) * batchesPerProblem + batch) * sequencesPerBatch
                        + static_cast<uint64_t>(sequence);
                  return hipblaslt::hostnumerics::initialization::seedForSequence(baseSeed,
                                                                                  sequenceIndex);
              };
        const auto matrixSeed = [&](hipblaslt::hostnumerics::MatrixRole role, size_t batch = 0) {
            const auto sequence = [&] {
                switch(role)
                {
                case hipblaslt::hostnumerics::MatrixRole::A:
                    return hipblaslt::hostnumerics::initialization::OperandSequence::MatrixA;
                case hipblaslt::hostnumerics::MatrixRole::B:
                    return hipblaslt::hostnumerics::initialization::OperandSequence::MatrixB;
                case hipblaslt::hostnumerics::MatrixRole::C:
                    return hipblaslt::hostnumerics::initialization::OperandSequence::MatrixC;
                }
                throw std::invalid_argument("Unsupported hipBLASLt matrix role.");
            }();
            return initializationSeed(sequence, batch, initializationBaseSeed);
        };

        const auto initializeHostTensor = [&](HipHostBuffer&                             buffer,
                                              hipDataType                                type,
                                              const roc::hostnumerics::Layout&           layout,
                                              const roc::hostnumerics::GenerationRecipe& recipe) {
            auto tensor = buffer.tensor(hipblaslt::hostnumerics::scalarType(type), layout);
            std::ranges::fill(tensor.rawEncodedBackingStorage(), std::byte{0});
            const auto order = roc::hostnumerics::Permutation::reverse(layout.shape().rank());
            roc::hostnumerics::generate(tensor, recipe.withIndexOrder(order));
        };
        const auto randomInitializationRecipe =
            [&](hipDataType                                              type,
                hipblaslt::hostnumerics::initialization::OperandSequence sequence,
                bool                                                     small = false) {
                if(arg.initialization == hipblaslt_initialization::maf1_0
                   && (sequence == hipblaslt::hostnumerics::initialization::OperandSequence::ScaleA
                       || sequence
                              == hipblaslt::hostnumerics::initialization::OperandSequence::ScaleB))
                    return roc::hostnumerics::GenerationRecipe::realOnly(
                        roc::hostnumerics::GenerationRecipe::constant({.value = 0.5}),
                        0,
                        roc::hostnumerics::LastDimensionFastest{});
                const auto scalar = hipblaslt::hostnumerics::scalarType(type);
                const auto seed   = initializationSeed(sequence);
                if(small)
                {
                    return roc::hostnumerics::GenerationRecipe::realOnly(
                        roc::hostnumerics::GenerationRecipe::uniformInteger(
                            {.lower = 1, .upper = 10})
                            .withAffineValueMapping({.scale = 0.1}),
                        seed,
                        roc::hostnumerics::LastDimensionFastest{});
                }
                return hipblaslt::hostnumerics::initializationRecipe(
                    scalar,
                    hipblaslt_initialization::rand_int,
                    seed,
                    hipblaslt::hostnumerics::TrigonometricComponent::Cosine);
            };

        const auto initializeHostMatrix = [&](HipHostBuffer&                         buffer,
                                              const hipblaslt::client::MatmulMatrix& matrix,
                                              hipblaslt::hostnumerics::MatrixRole    role,
                                              bool                                   forceNaN,
                                              bool   separateBatchStorage,
                                              size_t batch) {
            const size_t                    rows    = static_cast<size_t>(matrix.rows());
            const size_t                    columns = static_cast<size_t>(matrix.columns());
            const roc::hostnumerics::Layout layout
                = separateBatchStorage ? roc::hostnumerics::Layout(
                      roc::hostnumerics::Shape{rows, columns},
                      {matrix.layout.stride(0), matrix.layout.stride(1)},
                      0)
                                       : hostInputLayout(matrix);
            auto tensor
                = buffer.tensor(hipblaslt::hostnumerics::scalarType(matrix.apiType), layout);
            std::ranges::fill(tensor.rawEncodedBackingStorage(), std::byte{0});
            hipblaslt::hostnumerics::initializeMatrix(
                tensor,
                role,
                arg.initialization,
                matrixSeed(role, batch),
                {.forceNaN     = forceNaN,
                 .positiveOnly = positiveOnlyInitialization,
                 .integerExact
                 = {.pattern = iePattern, .reductionAxis = transA != HIPBLAS_OP_N ? 0u : 1u},
                 .batchIndex = separateBatchStorage && matrix.batchStride() != 0 ? batch : 0});
            using hipblaslt::hostnumerics::MatrixRole;
            const bool fillRows = (ucRows && role == MatrixRole::A && transA == HIPBLAS_OP_N)
                                  || (ucCols && role == MatrixRole::B && transB != HIPBLAS_OP_N)
                                  || (ucRows && role == MatrixRole::C);
            const bool fillCols = (ucRows && role == MatrixRole::A && transA != HIPBLAS_OP_N)
                                  || (ucCols && role == MatrixRole::B && transB == HIPBLAS_OP_N)
                                  || (ucCols && role == MatrixRole::C);
            if(fillRows || fillCols)
            {
                const auto fill
                    = fillRows ? uniform_check_fill_rows_host : uniform_check_fill_cols_host;
                fill(buffer.buf(),
                     realDataTypeSize(matrix.apiType),
                     rows,
                     columns,
                     layout.stride(1),
                     separateBatchStorage ? 0 : layout.stride(2),
                     separateBatchStorage ? 1 : problem.batchCount);
            }
        };

        auto mxScaleBatchOutput = [](HipHostBuffer& buffer, size_t offset, size_t batchBytes) {
            if(offset > buffer.getNumBytes())
                throw std::invalid_argument("MX output offset exceeds host buffer capacity.");
            size_t capacity = buffer.getNumBytes() - offset;
            if(batchBytes != 0)
                capacity = std::min(capacity, batchBytes);
            return std::span<uint8_t>(buffer.as<uint8_t>() + offset, capacity);
        };
        auto generateMxBatch =
            [&](hipDataType                                                  dataType,
                hipDataType                                                  scaleType,
                const roc::hostnumerics::Tensor&                             dataOutput,
                std::span<uint8_t>                                           scaleOutput,
                uint64_t                                                     rows,
                uint64_t                                                     columns,
                uint64_t                                                     leadingDimension,
                size_t                                                       blockRows,
                size_t                                                       blockColumns,
                const roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan& scalePlan,
                hipblaslt::hostnumerics::MxScaleStorageLayout                scaleLayout,
                uint64_t                                                     seed,
                hipblaslt::hostnumerics::MatrixRole                          role,
                size_t                                                       batch) {
                if(blockRows == 0 || blockColumns == 0
                   || blockColumns > std::numeric_limits<size_t>::max() / blockRows)
                    throw std::invalid_argument("Invalid hipBLASLt MX scale block dimensions.");
                auto generated = hipblaslt::hostnumerics::generateMxData(
                    dataType,
                    scaleType,
                    roc::hostnumerics::Shape{static_cast<size_t>(rows),
                                             static_cast<size_t>(columns)},
                    leadingDimension,
                    blockColumns > 1 ? 1 : 0,
                    blockRows * blockColumns,
                    arg.initialization,
                    seed,
                    role,
                    batch);
                if(ucRows && role == hipblaslt::hostnumerics::MatrixRole::A)
                {
                    // Each stored column is one logical row of op(A). Both its
                    // packed data and its natural-order scales must match column zero.
                    const auto bits
                        = roc::hostnumerics::scalarTypeInfo(generated.data.type()).storageBits;
                    uniform_check_fill_cols_host(generated.data.rawEncodedBackingStorage().data(),
                                                 1,
                                                 rows * bits / 8,
                                                 columns,
                                                 leadingDimension * bits / 8,
                                                 0,
                                                 1);
                    uniform_check_fill_cols_host(generated.scales.rawEncodedBackingStorage().data(),
                                                 1,
                                                 rows / blockRows,
                                                 columns,
                                                 rows / blockRows,
                                                 0,
                                                 1);
                }
                dataOutput.copyLogicalElementsFrom(generated.data);

                const std::vector<std::byte> scaleStorage
                    = hipblaslt::hostnumerics::mxScaleBytesForDevice(
                        generated, blockColumns > 1 ? 1 : 0, scalePlan, scaleLayout);
                if(scaleOutput.size() < scaleStorage.size())
                    throw std::invalid_argument("hipBLASLt MX scale output is too small.");
                if(!scaleStorage.empty())
                    std::memcpy(scaleOutput.data(), scaleStorage.data(), scaleStorage.size());

                return generated;
            };
        size_t scaleA_row = ((transA == HIPBLAS_OP_T) ? blockSize(arg.scaleA) : 1);
        size_t scaleA_col = ((transA == HIPBLAS_OP_T) ? 1 : blockSize(arg.scaleA));
        if(isW4A16Scaling(arg.scaleA))
        {
            const int  groupSize = w4a16GroupSize(arg.scaleA);
            const bool zeroPoint = isW4A16ZeroPoint(arg.scaleA);
            generateW4A16Input(hA[i].buf(),
                               hScaleA[i].buf(),
                               TiB,
                               problem.m,
                               problem.k,
                               problem.a.leadingDimension(),
                               groupSize,
                               zeroPoint);
            if(numericalValidation)
            {
                const auto weights
                    = hA[i].tensor(w4a16::weightType(arg.int4_encoding),
                                   problem.a.logicalBatchLayout(HIPBLAS_OP_N, 0, false));
                const auto groups = static_cast<size_t>(problem.k / groupSize);
                const auto scales
                    = hScaleA[i].tensor(hipblaslt::hostnumerics::scalarType(TiB),
                                        roc::hostnumerics::Layout::contiguousFirstDimensionFastest(
                                            {groups, static_cast<size_t>(problem.m)}));
                refA.push_back({w4a16::dequantize(weights, scales, groupSize, zeroPoint)});
            }
            CHECK_HIP_ERROR(synchronize(dA[i], hA[i], block_count));
            CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
        }
        else if(isBlockScaling(arg.scaleA))
        {
            if(auto reason = mx_initialization_unsupported_reason(arg.initialization, TiA);
               !reason.empty())
                HIPBLASLT_SKIP(reason);
            if(arg.algo_method == 1)
            {
                HIPBLASLT_SKIP("MX data types do not support algorithm \"all\"");
            }
            const auto& scalePlanA = *preparedProblem.a.mxScaleStorage;
            size_t      scaleBatchBytesA
                = (problem.batchCount > 1) ? preparedProblem.a.scaleElements : 0;
            std::vector<roc::hostnumerics::Tensor> refAAll;
            refAAll.reserve(static_cast<size_t>(problem.batchCount));
            for(int64_t b = 0; b < problem.batchCount; b++)
            {
                const auto dataOutputA = hA[i].tensor(
                    hipblaslt::hostnumerics::scalarType(TiA),
                    problem.a.logicalBatchLayout(HIPBLAS_OP_N, static_cast<size_t>(b), false));
                auto scaleOutputA
                    = mxScaleBatchOutput(hScaleA[i], b * scaleBatchBytesA, scaleBatchBytesA);
                auto generated = generateMxBatch(
                    TiA,
                    scaleDataType(arg.scaleA),
                    dataOutputA,
                    scaleOutputA,
                    problem.a.rows(),
                    problem.a.columns(),
                    problem.a.leadingDimension(),
                    scaleA_row,
                    scaleA_col,
                    scalePlanA,
                    mxScaleLayoutA,
                    matrixSeed(hipblaslt::hostnumerics::MatrixRole::A,
                               problem.a.batchStride() == 0 ? 0 : static_cast<size_t>(b)),
                    hipblaslt::hostnumerics::MatrixRole::A,
                    problem.a.batchStride() == 0 ? 0 : static_cast<size_t>(b));
                if(numericalValidation)
                    refAAll.emplace_back(generated.dequantize());
            }
            refA.emplace_back(std::move(refAAll));
            CHECK_HIP_ERROR(copyHostInputToDevice(dA[i], hA[i], problem.a));
            CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
        }
        else if(!deviceHplInputs)
        {
            if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
            {
                initializeHostMatrix(hA[i],
                                     problem.a,
                                     hipblaslt::hostnumerics::MatrixRole::A,
                                     alpha_isnan_type(arg, Talpha),
                                     false,
                                     0);
            }
            else
            {
                for(int batchCount = 0; batchCount < problem.batchCount; batchCount++)
                {
                    initializeHostMatrix(hA[batchCount],
                                         problem.a,
                                         hipblaslt::hostnumerics::MatrixRole::A,
                                         alpha_isnan_type(arg, Talpha),
                                         true,
                                         static_cast<size_t>(batchCount));
                    if(!do_swizzle_a)
                        CHECK_HIP_ERROR(synchronize(dA[batchCount], hA[batchCount], block_count));
                }
            }
        }

        size_t scaleB_row = ((transB == HIPBLAS_OP_T) ? 1 : blockSize(arg.scaleB));
        size_t scaleB_col = ((transB == HIPBLAS_OP_T) ? blockSize(arg.scaleB) : 1);
        if(isBlockScaling(arg.scaleB))
        {
            // MX B always goes through HostNumerics (mirrors the A side above).
            if(auto reason = mx_initialization_unsupported_reason(arg.initialization, TiB);
               !reason.empty())
                HIPBLASLT_SKIP(reason);
            if(arg.algo_method == 1)
            {
                HIPBLASLT_SKIP("MX data types do not support algorithm \"all\"");
            }
            const auto& scalePlanB = *preparedProblem.b.mxScaleStorage;
            size_t      scaleBatchBytesB
                = (problem.batchCount > 1) ? preparedProblem.b.scaleElements : 0;
            std::vector<roc::hostnumerics::Tensor> refBAll;
            refBAll.reserve(static_cast<size_t>(problem.batchCount));
            for(int64_t b = 0; b < problem.batchCount; b++)
            {
                const auto dataOutputB = hB[i].tensor(
                    hipblaslt::hostnumerics::scalarType(TiB),
                    problem.b.logicalBatchLayout(HIPBLAS_OP_N, static_cast<size_t>(b), false));
                auto scaleOutputB
                    = mxScaleBatchOutput(hScaleB[i], b * scaleBatchBytesB, scaleBatchBytesB);
                auto generated = generateMxBatch(
                    TiB,
                    scaleDataType(arg.scaleB),
                    dataOutputB,
                    scaleOutputB,
                    problem.b.rows(),
                    problem.b.columns(),
                    problem.b.leadingDimension(),
                    scaleB_row,
                    scaleB_col,
                    scalePlanB,
                    mxScaleLayoutB,
                    matrixSeed(hipblaslt::hostnumerics::MatrixRole::B,
                               problem.b.batchStride() == 0 ? 0 : static_cast<size_t>(b)),
                    hipblaslt::hostnumerics::MatrixRole::B,
                    problem.b.batchStride() == 0 ? 0 : static_cast<size_t>(b));
                if(numericalValidation)
                    refBAll.emplace_back(generated.dequantize());
            }
            refB.emplace_back(std::move(refBAll));
            CHECK_HIP_ERROR(copyHostInputToDevice(dB[i], hB[i], problem.b));
            CHECK_HIP_ERROR(synchronize(dScaleB[i], hScaleB[i], block_count));
        }
        else if(!deviceHplInputs)
        {
            if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
            {
                initializeHostMatrix(hB[i],
                                     problem.b,
                                     hipblaslt::hostnumerics::MatrixRole::B,
                                     alpha_isnan_type(arg, Talpha),
                                     false,
                                     0);
            }
            else
            {
                for(int batchCount = 0; batchCount < problem.batchCount; batchCount++)
                {
                    initializeHostMatrix(hB[batchCount],
                                         problem.b,
                                         hipblaslt::hostnumerics::MatrixRole::B,
                                         alpha_isnan_type(arg, Talpha),
                                         true,
                                         static_cast<size_t>(batchCount));
                    if(!do_swizzle_b)
                        CHECK_HIP_ERROR(synchronize(dB[batchCount], hB[batchCount], block_count));
                }
            }
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            if(deviceHplInputs)
            {
                using hipblaslt::hostnumerics::MatrixRole;
                CHECK_HIP_ERROR(
                    hipblaslt::client::generateDenseHplInput(dA[i].buf(),
                                                             TiA,
                                                             problem.a.allocationElements,
                                                             block_count,
                                                             matrixSeed(MatrixRole::A),
                                                             stream));
                CHECK_HIP_ERROR(
                    hipblaslt::client::generateDenseHplInput(dB[i].buf(),
                                                             TiB,
                                                             problem.b.allocationElements,
                                                             block_count,
                                                             matrixSeed(MatrixRole::B),
                                                             stream));
                CHECK_HIP_ERROR(hipStreamSynchronize(stream));
            }
            else
            {
                if(!isBlockScaling(arg.scaleA) && !isW4A16Scaling(arg.scaleA) && !do_swizzle_a)
                    CHECK_HIP_ERROR(copyHostInputToDevice(dA[i], hA[i], problem.a));
                if(!isBlockScaling(arg.scaleB) && !do_swizzle_b)
                    CHECK_HIP_ERROR(copyHostInputToDevice(dB[i], hB[i], problem.b));
            }
            if(prepareC)
            {
                initializeHostMatrix(hC[i],
                                     problem.c,
                                     hipblaslt::hostnumerics::MatrixRole::C,
                                     beta_isnan_type(arg, Talpha),
                                     false,
                                     0);
                CHECK_HIP_ERROR(copyHostInputToDevice(dC[i], hC[i], problem.c));
            }

            if(arg.bounds_check)
            {
                CHECK_HIP_ERROR(poison_padding_device({dA[i].buf(),
                                                       TiA,
                                                       matmulProblems[i].a.rows(),
                                                       matmulProblems[i].a.columns(),
                                                       matmulProblems[i].a.leadingDimension(),
                                                       matmulProblems[i].a.batchStride()},
                                                      matmulProblems[i].batchCount,
                                                      matmulProblems[i].a.allocationElements,
                                                      stream));
                CHECK_HIP_ERROR(poison_padding_device({dB[i].buf(),
                                                       TiB,
                                                       matmulProblems[i].b.rows(),
                                                       matmulProblems[i].b.columns(),
                                                       matmulProblems[i].b.leadingDimension(),
                                                       matmulProblems[i].b.batchStride()},
                                                      matmulProblems[i].batchCount,
                                                      matmulProblems[i].b.allocationElements,
                                                      stream));
                CHECK_HIP_ERROR(poison_padding_device({dC[i].buf(),
                                                       TiC,
                                                       matmulProblems[i].m,
                                                       matmulProblems[i].n,
                                                       matmulProblems[i].c.leadingDimension(),
                                                       matmulProblems[i].c.batchStride()},
                                                      matmulProblems[i].batchCount,
                                                      matmulProblems[i].c.allocationElements,
                                                      stream));
                CHECK_HIP_ERROR(hipStreamSynchronize(stream));

                if(!compactHostInputs && arg.c_equal_d)
                    CHECK_HIP_ERROR(synchronize(hC[i], dC[i], 0, 0, 0, 0, 1, false, stream));
            }

            if(arg.freivalds)
            {
                using namespace roc::hostnumerics;
                // Initialization already owns the encoded inputs copied to the device.
                // Keep views of that storage; prepareFreivalds makes immutable snapshots.
                const auto batches = [&](const HipHostBuffer&                   buffer,
                                         const hipblaslt::client::MatmulMatrix& matrix) {
                    const auto input
                        = buffer.tensor(hipblaslt::hostnumerics::scalarType(matrix.apiType),
                                        hostInputLayout(matrix));
                    std::vector<Tensor> result;
                    for(size_t batch = 0; batch < size_t(problem.batchCount); ++batch)
                        result.push_back(input.shareStorageWithLayout(
                            Layout(Shape{size_t(matrix.rows()), size_t(matrix.columns())},
                                   {input.layout().stride(0), input.layout().stride(1)},
                                   input.layout().offset()
                                       + ptrdiff_t(batch) * input.layout().stride(2))));
                    return result;
                };
                const auto transpose
                    = [](std::vector<Tensor>& inputs, hipblasOperation_t operation) {
                          if(operation != HIPBLAS_OP_N)
                              for(auto& input : inputs)
                                  input = input.shareStorageWithLayout(
                                      Layout(Shape{input.shape()[1], input.shape()[0]},
                                             {input.layout().stride(1), input.layout().stride(0)},
                                             input.layout().offset()));
                      };
                freivaldsA[i] = isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA)
                                    ? refA[i]
                                    : batches(hA[i], problem.a);
                freivaldsB[i] = isBlockScaling(arg.scaleB) ? refB[i] : batches(hB[i], problem.b);
                transpose(freivaldsA[i], problem.operationA);
                transpose(freivaldsB[i], problem.operationB);
                if(compute_type_value_as_double(preparedProblems[i].beta, Tc) != 0)
                    freivaldsC[i] = batches(hC[i], problem.c);
            }

            if(arg.dump_matrix)
            {
                for(int batchId = 0; batchId < problem.batchCount; batchId++)
                {
                    hipblasltDispatchValuesToFile(transA,
                                                  TiA,
                                                  problem.m,
                                                  problem.k,
                                                  problem.a.leadingDimension(),
                                                  hA[i].buf(),
                                                  "batch_" + std::to_string(batchId) + "_"
                                                      + std::to_string(i) + "_A_input.txt");
                    hipblasltDispatchValuesToFile(transB,
                                                  TiB,
                                                  problem.k,
                                                  problem.n,
                                                  problem.b.leadingDimension(),
                                                  hB[i].buf(),
                                                  "batch_" + std::to_string(batchId) + "_"
                                                      + std::to_string(i) + "_B_input.txt");
                    hipblasltDispatchValuesToFile(HIPBLAS_OP_N,
                                                  TiC,
                                                  problem.m,
                                                  problem.n,
                                                  problem.c.leadingDimension(),
                                                  hC[i].buf(),
                                                  "batch_" + std::to_string(batchId) + "_"
                                                      + std::to_string(i) + "_C_input.txt");
                }
            }

            // Swizzles an operand of m_n rows of k elements on the device when the host copy is
            // dense at row stride k, which is what swizzle_operand_device reads from block 0.
            // Leaves swizzled false when the host path has to swizzle it.
            const auto swizzleOnDevice = [&](HipDeviceBuffer&                       device,
                                             const HipHostBuffer&                   host,
                                             const hipblaslt::client::MatmulMatrix& matrix,
                                             size_t                                 m_n,
                                             bool&                                  swizzled) {
                swizzled             = false;
                const size_t k       = static_cast<size_t>(problem.k);
                const size_t batches = static_cast<size_t>(problem.batchCount);
                const bool   dense
                    = static_cast<size_t>(matrix.rows()) == k
                      && static_cast<size_t>(matrix.leadingDimension()) == k
                      && (batches <= 1 || static_cast<size_t>(matrix.batchStride()) == m_n * k);
                const size_t bytes = matrix.apiType == HIP_R_4F_E2M1
                                         ? batches * m_n * k / 2
                                         : batches * m_n * k * realDataTypeSize(matrix.apiType);
                if(!dense || isFp6Datatype(matrix.apiType) || device.use_HMM || bytes == 0
                   || bytes > host.getNumBytes() || bytes > device.getNumBytes() / block_count)
                    return;
                CHECK_HIP_ERROR(
                    hipMemcpyAsync(device.buf(), host.buf(), bytes, hipMemcpyHostToDevice, stream));
                CHECK_HIP_ERROR(swizzle_operand_device(device,
                                                       matrix.apiType,
                                                       arg,
                                                       batches,
                                                       m_n,
                                                       k,
                                                       k,
                                                       block_count,
                                                       stream,
                                                       swizzled));
            };
            bool swizzled = false;
            if(do_swizzle_a)
                swizzleOnDevice(dA[i], hA[i], problem.a, problem.m, swizzled);
            if(do_swizzle_a && !swizzled)
            {
                HipHostBuffer tmp(TiA, preparedProblem.a.elements);
                CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                swizzle_operand(tmp,
                                hA[i],
                                TiA,
                                arg,
                                problem.batchCount,
                                problem.m,
                                problem.k,
                                problem.a.leadingDimension());
                CHECK_HIP_ERROR(synchronize(dA[i], tmp, block_count));
            }

            swizzled = false;
            if(do_swizzle_b)
                swizzleOnDevice(dB[i], hB[i], problem.b, problem.n, swizzled);
            if(do_swizzle_b && !swizzled)
            {
                HipHostBuffer tmp(TiB, preparedProblem.b.elements);
                CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                swizzle_operand(tmp,
                                hB[i],
                                TiB,
                                arg,
                                problem.batchCount,
                                problem.n,
                                problem.k,
                                problem.b.leadingDimension());
                CHECK_HIP_ERROR(synchronize(dB[i], tmp, block_count));
            }

            if(arg.gradient && arg.use_e)
            {
                const auto& auxiliary = *problem.auxiliary;
                initializeHostTensor(
                    hE[i],
                    Taux,
                    auxiliary.layout,
                    randomInitializationRecipe(
                        Taux, hipblaslt::hostnumerics::initialization::OperandSequence::Auxiliary));
                if(ucRows)
                    uniform_check_fill_rows_host(hE[i].buf(),
                                                 realDataTypeSize(Taux),
                                                 matmulProblems[i].m,
                                                 matmulProblems[i].n,
                                                 matmulProblems[i].auxiliary->leadingDimension(),
                                                 matmulProblems[i].auxiliary->batchStride(),
                                                 matmulProblems[i].batchCount);
                if(ucCols)
                    uniform_check_fill_cols_host(hE[i].buf(),
                                                 realDataTypeSize(Taux),
                                                 matmulProblems[i].m,
                                                 matmulProblems[i].n,
                                                 matmulProblems[i].auxiliary->leadingDimension(),
                                                 matmulProblems[i].auxiliary->batchStride(),
                                                 matmulProblems[i].batchCount);
            }

            if(arg.bias_vector)
            {
                // Filling up unique bias values for each batch in Strided Batch
                if(arg.bias_stride > 0)
                    initializeHostTensor(
                        hBias[i],
                        Tbias,
                        roc::hostnumerics::Layout(
                            roc::hostnumerics::Shape{static_cast<size_t>(arg.bias_stride),
                                                     1,
                                                     static_cast<size_t>(problem.batchCount)},
                            {1, arg.bias_stride, arg.bias_stride},
                            0),
                        randomInitializationRecipe(
                            Tbias, hipblaslt::hostnumerics::initialization::OperandSequence::Bias));
                else
                    initializeHostTensor(
                        hBias[i],
                        Tbias,
                        roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                            roc::hostnumerics::Shape{preparedProblem.biasElements}),
                        randomInitializationRecipe(
                            Tbias, hipblaslt::hostnumerics::initialization::OperandSequence::Bias));
                if(ucRows && !arg.gradient)
                    uniform_check_fill_constant_host(
                        hBias[i].buf(), realDataTypeSize(Tbias), preparedProblems[i].biasElements);
            }

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                if(arg.norm_check)
                    initializeHostTensor(
                        hScaleA[i],
                        Talpha,
                        roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                            roc::hostnumerics::Shape{preparedProblem.a.scaleElements}),
                        randomInitializationRecipe(
                            Talpha,
                            hipblaslt::hostnumerics::initialization::OperandSequence::ScaleA,
                            true));
                else
                    initializeHostTensor(
                        hScaleA[i],
                        Talpha,
                        roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                            roc::hostnumerics::Shape{preparedProblem.a.scaleElements}),
                        randomInitializationRecipe(
                            Talpha,
                            hipblaslt::hostnumerics::initialization::OperandSequence::ScaleA));
                if(ucRows)
                    uniform_check_fill_constant_host(hScaleA[i].buf(),
                                                     realDataTypeSize(Talpha),
                                                     preparedProblems[i].a.scaleElements);
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                if(arg.norm_check)
                    initializeHostTensor(
                        hScaleB[i],
                        Talpha,
                        roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                            roc::hostnumerics::Shape{preparedProblem.b.scaleElements}),
                        randomInitializationRecipe(
                            Talpha,
                            hipblaslt::hostnumerics::initialization::OperandSequence::ScaleB,
                            true));
                else
                    initializeHostTensor(
                        hScaleB[i],
                        Talpha,
                        roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                            roc::hostnumerics::Shape{preparedProblem.b.scaleElements}),
                        randomInitializationRecipe(
                            Talpha,
                            hipblaslt::hostnumerics::initialization::OperandSequence::ScaleB));
                if(ucCols)
                    uniform_check_fill_constant_host(hScaleB[i].buf(),
                                                     realDataTypeSize(Talpha),
                                                     preparedProblems[i].b.scaleElements);
            }

            if(arg.scaleC)
            {
                const bool small = TiC == HIP_R_8F_E4M3_FNUZ || TiC == HIP_R_8F_E5M2_FNUZ;
                initializeHostTensor(
                    hScaleC[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest({1}),
                    randomInitializationRecipe(
                        Talpha,
                        hipblaslt::hostnumerics::initialization::OperandSequence::ScaleC,
                        small));
            }

            if(arg.scaleD)
            {
                const bool small = To == HIP_R_8F_E4M3_FNUZ || To == HIP_R_8F_E5M2_FNUZ;
                initializeHostTensor(
                    hScaleD[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest({1}),
                    randomInitializationRecipe(
                        Talpha,
                        hipblaslt::hostnumerics::initialization::OperandSequence::ScaleD,
                        small));
            }

            if(arg.amaxD)
                initializeHostTensor(hAmaxD_gold[i],
                                     Talpha,
                                     roc::hostnumerics::Layout::contiguousLastDimensionFastest({1}),
                                     roc::hostnumerics::GenerationRecipe::realOnly(
                                         roc::hostnumerics::GenerationRecipe::zero(),
                                         0,
                                         roc::hostnumerics::LastDimensionFastest{}));

            if(arg.scaleE)
                initializeHostTensor(
                    hScaleE[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest({1}),
                    randomInitializationRecipe(
                        Talpha, hipblaslt::hostnumerics::initialization::OperandSequence::ScaleE));

            if(arg.scaleAlpha_vector)
            {
                initializeHostTensor(
                    hScaleAlphaVec[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                        {static_cast<size_t>(problem.m)}),
                    randomInitializationRecipe(
                        Talpha,
                        hipblaslt::hostnumerics::initialization::OperandSequence::AlphaVector));
                if(ucRows)
                    uniform_check_fill_constant_host(
                        hScaleAlphaVec[i].buf(), realDataTypeSize(Talpha), matmulProblems[i].m);
            }
            else if(arg.device_scalar_alpha)
                std::memcpy(
                    hScaleAlphaVec[i].buf(), &preparedProblem.alpha, realDataTypeSize(Talpha));

            if(arg.gradient && arg.use_e)
            {
                CHECK_HIP_ERROR(synchronize(dE[i], hE[i], block_count));
            }
            if(!arg.gradient && arg.bias_vector)
            {
                CHECK_HIP_ERROR(synchronize(dBias[i], hBias[i], block_count));
                // A kernel that reads a bias entry past M, in the gap before the next batch's
                // vector, reads poison and produces a wrong D.
                if(arg.bounds_check && arg.bias_stride > matmulProblems[i].m)
                {
                    CHECK_HIP_ERROR(poison_padding_device({dBias[i].buf(),
                                                           Tbias,
                                                           matmulProblems[i].m,
                                                           1,
                                                           arg.bias_stride,
                                                           arg.bias_stride},
                                                          matmulProblems[i].batchCount,
                                                          preparedProblems[i].biasElements,
                                                          stream));
                    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
                }
            }

            if(useDeviceAlpha)
            {
                CHECK_HIP_ERROR(synchronize(dScaleAlphaVec[i], hScaleAlphaVec[i], block_count));
                runtimeProblem.alphaPointer = dScaleAlphaVec[i].buf();
            }
            else
                runtimeProblem.alphaPointer = &(preparedProblem.alpha);

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                if(arg.amaxScaleA && (arg.a_type == HIP_R_32F || arg.a_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.a_type,
                                                           HIP_R_32F,
                                                           dScaleA[i].buf(),
                                                           dA[i].buf(),
                                                           problem.a.rows(),
                                                           problem.a.columns(),
                                                           stream));

                    CHECK_HIP_ERROR(synchronize(hScaleA[i], dScaleA[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                if(arg.amaxScaleB && (arg.b_type == HIP_R_32F || arg.b_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.b_type,
                                                           HIP_R_32F,
                                                           dScaleB[i].buf(),
                                                           dB[i].buf(),
                                                           problem.b.rows(),
                                                           problem.b.columns(),
                                                           stream));
                    CHECK_HIP_ERROR(synchronize(hScaleB[i], dScaleB[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleB[i], hScaleB[i], block_count));
            }

            if(arg.scaleC)
                CHECK_HIP_ERROR(synchronize(dScaleC[i], hScaleC[i]));

            if(arg.scaleD)
                CHECK_HIP_ERROR(synchronize(dScaleD[i], hScaleD[i]));

            if(arg.scaleE)
                CHECK_HIP_ERROR(synchronize(dScaleE[i], hScaleE[i]));

            if(preparedProblem.epilogueEnabled)
            {
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                                    &(preparedProblem.epilogue),
                                                    sizeof(preparedProblem.epilogue)),
                    HIPBLAS_STATUS_SUCCESS);
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT,
                                                    &arg.activation_arg1,
                                                    sizeof(arg.activation_arg1)));
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT,
                                                    &arg.activation_arg2,
                                                    sizeof(arg.activation_arg2)));
            }

            if(arg.use_e)
            {
                const auto&   auxiliary                 = *problem.auxiliary;
                const int64_t auxiliaryLeadingDimension = auxiliary.leadingDimension();
                const int64_t auxiliaryBatchStride      = auxiliary.batchStride();
                void*         e_addr                    = dE[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                                                    &e_addr,
                                                    sizeof(void*)));
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE,
                                                    &arg.aux_type,
                                                    sizeof(hipDataType)));
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD,
                                                    &auxiliaryLeadingDimension,
                                                    sizeof(int64_t)));
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE,
                                                    &auxiliaryBatchStride,
                                                    sizeof(int64_t)));
            }

            if(arg.bias_vector)
            {
                const void* bias_addr;
                int32_t     bias_stride = arg.bias_stride;
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                    &arg.bias_type,
                                                    sizeof(hipDataType)),
                    HIPBLAS_STATUS_SUCCESS);
                bias_addr = dBias[i].buf();

                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                    &bias_addr,
                                                    sizeof(void*)),
                    HIPBLAS_STATUS_SUCCESS);

                if(bias_stride > 0)
                    EXPECT_HIPBLAS_STATUS(
                        hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                        HIPBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                                                        &bias_stride,
                                                        sizeof(bias_stride)),
                        HIPBLAS_STATUS_SUCCESS);
            }

            if(arg.scaleA != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr = HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER;

                void* scaleA_addr = (void*)(dScaleA[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    primaryMatmul, attr, &scaleA_addr, sizeof(void*)));

                hipblasLtMatmulMatrixScale_t mode = hipblaslt::client::matmulScaleMode(arg.scaleA);
                if(isW4A16Scaling(arg.scaleA))
                    CHECK_HIPBLASLT_ERROR(
                        hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                        HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT,
                                                        &arg.int4_encoding,
                                                        sizeof(arg.int4_encoding)));

                if(mode != HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                {
                    auto attr = HIPBLASLT_MATMUL_DESC_A_SCALE_MODE;
                    CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                        primaryMatmul, attr, &mode, sizeof(uint32_t)));
                }
            }

            if(arg.scaleB != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr = HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER;

                void* scaleB_addr = (void*)(dScaleB[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    primaryMatmul, attr, &scaleB_addr, sizeof(void*)));

                hipblasLtMatmulMatrixScale_t mode = hipblaslt::client::matmulScaleMode(arg.scaleB);

                if(mode != HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                {
                    auto attr = HIPBLASLT_MATMUL_DESC_B_SCALE_MODE;
                    CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                        primaryMatmul, attr, &mode, sizeof(uint32_t)));
                }
            }

            if(arg.scaleC)
            {
                void* scaleC_addr = dScaleC[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER,
                                                    &scaleC_addr,
                                                    sizeof(void*)));
            }

            if(arg.scaleD)
            {
                void* scaleD_addr = dScaleD[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                                    &scaleD_addr,
                                                    sizeof(void*)));
            }

            if(arg.amaxD)
            {
                void* amaxD_addr = dAmaxD[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                                                    &amaxD_addr,
                                                    sizeof(void*)));
            }

            if(arg.scaleE)
            {
                void* scaleE_addr = dScaleE[i].buf();
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    primaryMatmul,
                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER,
                    &scaleE_addr,
                    sizeof(void*)));
            }

            if(useDeviceAlpha)
            {
                hipblasLtPointerMode_t scale_mode
                    = arg.device_scalar_alpha
                          ? HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT
                          : HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_POINTER_MODE,
                                                    &scale_mode,
                                                    sizeof(scale_mode)),
                    HIPBLAS_STATUS_SUCCESS);
            }
        }
        else
        {
            runtimeProblem.alphaPointer = &(preparedProblem.alpha);
            for(int batchCount = 0; batchCount < problem.batchCount; batchCount++)
            {
                initializeHostMatrix(hC[batchCount],
                                     problem.c,
                                     hipblaslt::hostnumerics::MatrixRole::C,
                                     beta_isnan_type(arg, Talpha),
                                     true,
                                     static_cast<size_t>(batchCount));
                CHECK_HIP_ERROR(synchronize(dC[batchCount], hC[batchCount], block_count));
                if(arg.dump_matrix)
                {
                    hipblasltDispatchValuesToFile(transA,
                                                  TiA,
                                                  problem.m,
                                                  problem.k,
                                                  problem.a.leadingDimension(),
                                                  hA[batchCount].buf(),
                                                  "batch_" + std::to_string(i) + "_A_"
                                                      + std::to_string(batchCount) + "_input.txt");
                    hipblasltDispatchValuesToFile(transB,
                                                  TiB,
                                                  problem.k,
                                                  problem.n,
                                                  problem.b.leadingDimension(),
                                                  hB[batchCount].buf(),
                                                  "batch_" + std::to_string(i) + "_B_"
                                                      + std::to_string(batchCount) + "_input.txt");
                    hipblasltDispatchValuesToFile(HIPBLAS_OP_N,
                                                  TiC,
                                                  problem.m,
                                                  problem.n,
                                                  problem.c.leadingDimension(),
                                                  hC[batchCount].buf(),
                                                  "batch_" + std::to_string(i) + "_C_"
                                                      + std::to_string(batchCount) + "_input.txt");
                }
                if(do_swizzle_a)
                {
                    HipHostBuffer tmp(TiA, preparedProblem.a.elements);
                    CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                    swizzle_operand(tmp,
                                    hA[batchCount],
                                    TiA,
                                    arg,
                                    1,
                                    problem.m,
                                    problem.k,
                                    problem.a.leadingDimension());
                    CHECK_HIP_ERROR(synchronize(dA[batchCount], tmp, block_count));
                }

                if(do_swizzle_b)
                {
                    HipHostBuffer tmp(TiB, preparedProblem.b.elements);
                    CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                    swizzle_operand(tmp,
                                    hB[batchCount],
                                    TiB,
                                    arg,
                                    1,
                                    problem.n,
                                    problem.k,
                                    problem.b.leadingDimension());
                    CHECK_HIP_ERROR(synchronize(dB[batchCount], tmp, block_count));
                }
            }
            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
            {
                initializeHostTensor(
                    hScaleA[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                        {preparedProblem.a.scaleElements}),
                    randomInitializationRecipe(
                        Talpha,
                        hipblaslt::hostnumerics::initialization::OperandSequence::ScaleA,
                        arg.norm_check));
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
            {
                initializeHostTensor(
                    hScaleB[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                        {preparedProblem.b.scaleElements}),
                    randomInitializationRecipe(
                        Talpha,
                        hipblaslt::hostnumerics::initialization::OperandSequence::ScaleB,
                        arg.norm_check));
            }
            if(arg.scaleC)
            {
                const bool small = TiC == HIP_R_8F_E4M3_FNUZ || TiC == HIP_R_8F_E5M2_FNUZ;
                initializeHostTensor(
                    hScaleC[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest({1}),
                    randomInitializationRecipe(
                        Talpha,
                        hipblaslt::hostnumerics::initialization::OperandSequence::ScaleC,
                        small));
            }

            if(arg.scaleD)
            {
                const bool small = To == HIP_R_8F_E4M3_FNUZ || To == HIP_R_8F_E5M2_FNUZ;
                initializeHostTensor(
                    hScaleD[i],
                    Talpha,
                    roc::hostnumerics::Layout::contiguousLastDimensionFastest({1}),
                    randomInitializationRecipe(
                        Talpha,
                        hipblaslt::hostnumerics::initialization::OperandSequence::ScaleD,
                        small));
            }
            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
            {
                if(arg.amaxScaleA && (arg.a_type == HIP_R_32F || arg.a_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.a_type,
                                                           HIP_R_32F,
                                                           dScaleA[i].buf(),
                                                           dA[i].buf(),
                                                           problem.a.rows(),
                                                           problem.a.columns(),
                                                           stream));

                    CHECK_HIP_ERROR(synchronize(hScaleA[i], dScaleA[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
            {
                if(arg.amaxScaleB && (arg.b_type == HIP_R_32F || arg.b_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.b_type,
                                                           HIP_R_32F,
                                                           dScaleB[i].buf(),
                                                           dB[i].buf(),
                                                           problem.b.rows(),
                                                           problem.b.columns(),
                                                           stream));
                    CHECK_HIP_ERROR(synchronize(hScaleB[i], dScaleB[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleB[i], hScaleB[i], block_count));
            }

            if(arg.scaleC)
                CHECK_HIP_ERROR(synchronize(dScaleC[i], hScaleC[i]));
            if(arg.scaleD)
                CHECK_HIP_ERROR(synchronize(dScaleD[i], hScaleD[i]));

            if(arg.device_scalar_alpha)
            {
                std::memcpy(
                    hScaleAlphaVec[i].buf(), &preparedProblem.alpha, realDataTypeSize(Talpha));
                CHECK_HIP_ERROR(synchronize(dScaleAlphaVec[i], hScaleAlphaVec[i], block_count));
                runtimeProblem.alphaPointer = dScaleAlphaVec[i].buf();
            }

            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
            {
                hipblasLtMatmulDescAttributes_t attr        = HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER;
                void*                           scaleA_addr = (void*)(dScaleA[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    primaryMatmul, attr, &scaleA_addr, sizeof(void*)));
                hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                attr                              = HIPBLASLT_MATMUL_DESC_A_SCALE_MODE;
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul, attr, &mode, sizeof(uint32_t)));
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
            {
                hipblasLtMatmulDescAttributes_t attr        = HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER;
                void*                           scaleB_addr = (void*)(dScaleB[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    primaryMatmul, attr, &scaleB_addr, sizeof(void*)));
                hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                attr                              = HIPBLASLT_MATMUL_DESC_B_SCALE_MODE;
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul, attr, &mode, sizeof(uint32_t)));
            }
            if(arg.scaleC)
            {
                void* scaleC_addr = dScaleC[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER,
                                                    &scaleC_addr,
                                                    sizeof(void*)));
            }
            if(arg.scaleD)
            {
                void* scaleD_addr = dScaleD[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                                    &scaleD_addr,
                                                    sizeof(void*)));
            }

            if(arg.device_scalar_alpha)
            {
                hipblasLtPointerMode_t scale_mode
                    = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT;
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(primaryMatmul,
                                                    HIPBLASLT_MATMUL_DESC_POINTER_MODE,
                                                    &scale_mode,
                                                    sizeof(scale_mode)),
                    HIPBLAS_STATUS_SUCCESS);
            }
        }
        for(int32_t b = 1; b < block_count; b++)
        {
            runtimeProblem.matmulDescriptors.emplace_back(arg.compute_type, arg.scale_type);
            auto& blockMatmul = runtimeProblem.matmulDescriptors.back();
            CHECK_HIPBLASLT_ERROR(blockMatmul.status());
            CHECK_HIPBLASLT_ERROR(hipblaslt_ext::copyMatmul(primaryMatmul, blockMatmul));

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatmulDescSetAttribute(blockMatmul,
                                                HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT,
                                                &TciA,
                                                sizeof(void*)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatmulDescSetAttribute(blockMatmul,
                                                HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT,
                                                &TciB,
                                                sizeof(void*)),
                HIPBLAS_STATUS_SUCCESS);

            // Forward CLI knobs from hipblaslt-bench into the matmul descriptor.
            {
                int32_t dyn = hipblaslt_bench_options::streamk_tile_scheduling_mode();
                if(dyn >= 0)
                {
                    CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                        blockMatmul,
                        HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                        &dyn,
                        sizeof(dyn)));
                }
            }

            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                // Update bias, E
                if(arg.bias_vector)
                {
                    const void* bias_addr = rotatingBlockAddress(dBias[i], b);
                    EXPECT_HIPBLAS_STATUS(
                        hipblasLtMatmulDescSetAttribute(blockMatmul,
                                                        HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                        &bias_addr,
                                                        sizeof(void*)),
                        HIPBLAS_STATUS_SUCCESS);
                }
                if(arg.use_e)
                {
                    void* e_addr = rotatingBlockAddress(dE[i], b);
                    CHECK_HIPBLASLT_ERROR(
                        hipblasLtMatmulDescSetAttribute(blockMatmul,
                                                        HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                                                        &e_addr,
                                                        sizeof(void*)));
                }
            }
            if(arg.scaleA != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr        = HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER;
                void*                           scaleA_addr = rotatingBlockAddress(dScaleA[i], b);
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    blockMatmul, attr, &scaleA_addr, sizeof(void*)));
            }

            if(arg.scaleB != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr        = HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER;
                void*                           scaleB_addr = rotatingBlockAddress(dScaleB[i], b);
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    blockMatmul, attr, &scaleB_addr, sizeof(void*)));
            }
        }
    }

    // set preference
    size_t                     max_workspace_size = arg.user_allocated_workspace;
    hipblaslt_local_preference pref;
    EXPECT_HIPBLAS_STATUS(
        hipblasLtMatmulPreferenceSetAttribute(pref,
                                              HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &max_workspace_size,
                                              sizeof(max_workspace_size)),
        HIPBLAS_STATUS_SUCCESS);

    // set workspace
    std::unique_ptr<device_vector<unsigned char>> dWorkspace;
    size_t                                        workspace_size = 0;

    // set user args
    hipblaslt_ext::UserArguments* userArgs   = nullptr;
    hipblaslt_ext::UserArguments* d_userArgs = nullptr;

    // Get Heuristic results
    int32_t requestAlgoCount = arg.requested_solution_num < 0 ? HIPBLASLT_MAX_REQUESTED_SOLUTION_NUM
                                                              : arg.requested_solution_num;
    int     returnedAlgoCount = 0;
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResult;
    std::vector<size_t>                           heuristicTuningIndex;
    std::unique_ptr<GroupedCApiProblem>           groupedC;

    // Cpp API
    hipblaslt_ext::GemmPreference gemmPref;
    gemmPref.setMaxWorkspaceBytes(max_workspace_size);
    const int32_t schedulingMode = hipblaslt_bench_options::streamk_tile_scheduling_mode();
    if(schedulingMode >= 0)
        gemmPref.setStreamKTileSchedulingMode(
            static_cast<hipblasLtStreamKTileSchedulingMode_t>(schedulingMode));
    std::vector<hipblaslt_ext::Gemm>                    gemmVec;
    std::vector<hipblaslt_ext::GroupedGemm>             groupedGemmVec;
    std::vector<std::vector<hipblaslt_ext::GemmInputs>> extinputs;

    // Pointer-array GEMM has one logical problem with one pointer binding per batch.
    const int32_t binding_count
        = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY ? arg.batch_count : problem_count;
    // C to Cpp API for GG
    const auto                      groupedGemmBlockCount = do_grouped_gemm ? block_count : 0;
    std::vector<std::vector<void*>> da(groupedGemmBlockCount, std::vector<void*>(problem_count));
    std::vector<std::vector<void*>> db(groupedGemmBlockCount, std::vector<void*>(problem_count));
    std::vector<std::vector<void*>> dc(groupedGemmBlockCount, std::vector<void*>(problem_count));
    std::vector<std::vector<void*>> dd(groupedGemmBlockCount, std::vector<void*>(problem_count));
    std::vector<uint64_t*>          dda, ddb, ddc, ddd;
    // Frees what the arrays still hold on any return, such as CHECK_SOLUTION_FOUND's,
    // so a --yaml or --data run does not leak them into its next case.
    struct PointerArraysOwner
    {
        std::vector<std::vector<uint64_t*>*> arrays;
        ~PointerArraysOwner()
        {
            for(auto* array : arrays)
                for(auto* ptr : *array)
                    static_cast<void>(hipFree(ptr));
        }
    } pointerArraysOwner{{&dda, &ddb, &ddc, &ddd}};
    if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        for(int i = 0; i < block_count; i++)
        {
            uint64_t* ptr = nullptr;
            CHECK_HIP_ERROR(hipMalloc(&ptr, binding_count * sizeof(uint64_t*)));
            dda.push_back(ptr);

            CHECK_HIP_ERROR(hipMalloc(&ptr, binding_count * sizeof(uint64_t*)));
            ddb.push_back(ptr);

            CHECK_HIP_ERROR(hipMalloc(&ptr, binding_count * sizeof(uint64_t*)));
            ddc.push_back(ptr);

            CHECK_HIP_ERROR(hipMalloc(&ptr, binding_count * sizeof(uint64_t*)));
            ddd.push_back(ptr);
        }
    }

    for(int32_t b = 0; b < block_count; b++)
    {
        if(!do_grouped_gemm)
        {
            gemmVec.push_back(hipblaslt_ext::Gemm(handle,
                                                  transA,
                                                  transB,
                                                  arg.a_type,
                                                  arg.b_type,
                                                  arg.c_type,
                                                  arg.d_type,
                                                  arg.compute_type));
            if(schedulingMode >= 0)
                gemmVec.back().setStreamKTileSchedulingMode(
                    static_cast<hipblasLtStreamKTileSchedulingMode_t>(schedulingMode));
        }
        else
        {
            groupedGemmVec.push_back(hipblaslt_ext::GroupedGemm(handle,
                                                                transA,
                                                                transB,
                                                                arg.a_type,
                                                                arg.b_type,
                                                                arg.c_type,
                                                                arg.d_type,
                                                                arg.compute_type));
            if(schedulingMode >= 0)
                groupedGemmVec.back().setStreamKTileSchedulingMode(
                    static_cast<hipblasLtStreamKTileSchedulingMode_t>(schedulingMode));
        }
    }

    std::vector<hipblaslt_ext::GemmEpilogue> extepilogue;
    hipblaslt_ext::GemmProblemType           extproblemtype;
    if(arg.use_ext_setproblem && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        extinputs.resize(block_count, std::vector<hipblaslt_ext::GemmInputs>(problem_count));
        extepilogue.reserve(problem_count);

        for(int gemmIdx = 0; gemmIdx < problem_count; gemmIdx++)
        {
            const auto& problem         = matmulProblems[gemmIdx];
            const auto& preparedProblem = preparedProblems[gemmIdx];
            extepilogue.push_back(
                hipblaslt::client::makeExtEpilogue(arg, problem, preparedProblem.epilogue));
            for(int32_t b = 0; b < block_count; b++)
            {
                extinputs[b][gemmIdx].setA(rotatingBlockAddress(dA[gemmIdx], b));
                extinputs[b][gemmIdx].setB(rotatingBlockAddress(dB[gemmIdx], b));
                extinputs[b][gemmIdx].setC(rotatingBlockAddress(dC[gemmIdx], b));
                extinputs[b][gemmIdx].setD(rotatingBlockAddress(dOutput[gemmIdx], b));
                extinputs[b][gemmIdx].setAlpha(&preparedProblem.alpha);
                extinputs[b][gemmIdx].setBeta(&preparedProblem.beta);
                extinputs[b][gemmIdx].setBias(
                    arg.bias_vector ? rotatingBlockAddress(dBias[gemmIdx], b) : nullptr);
                extinputs[b][gemmIdx].setScaleA(arg.scaleA != hipblaslt_scaling_format::none
                                                    ? rotatingBlockAddress(dScaleA[gemmIdx], b)
                                                    : nullptr);
                extinputs[b][gemmIdx].setScaleB(arg.scaleB != hipblaslt_scaling_format::none
                                                    ? rotatingBlockAddress(dScaleB[gemmIdx], b)
                                                    : nullptr);
                extinputs[b][gemmIdx].setScaleC(arg.scaleC ? dScaleC[gemmIdx].as<char>() : nullptr);
                extinputs[b][gemmIdx].setScaleD(arg.scaleD ? dScaleD[gemmIdx].as<char>() : nullptr);
                extinputs[b][gemmIdx].setScaleAux(arg.scaleE ? dScaleE[gemmIdx].as<char>()
                                                             : nullptr);
                extinputs[b][gemmIdx].setAmaxD(arg.amaxD ? dAmaxD[gemmIdx].as<char>() : nullptr);
                if(arg.use_e)
                    extinputs[b][gemmIdx].setAux(rotatingBlockAddress(dE[gemmIdx], b));
                if(arg.scaleAlpha_vector)
                    extinputs[b][gemmIdx].setScaleAlphaVec(
                        rotatingBlockAddress(dScaleAlphaVec[gemmIdx], b));
                else if(arg.device_scalar_alpha)
                    extinputs[b][gemmIdx].setScaleAlphaScalar(
                        rotatingBlockAddress(dScaleAlphaVec[gemmIdx], b));
            }
        }
        extproblemtype.setOpA(transA);
        extproblemtype.setOpB(transB);
        extproblemtype.setTypeA(arg.a_type);
        extproblemtype.setTypeB(arg.b_type);
        extproblemtype.setTypeC(arg.c_type);
        extproblemtype.setTypeD(arg.d_type);
        extproblemtype.setTypeCompute(arg.compute_type);
        if(isW4A16Scaling(arg.scaleA))
            extproblemtype.setInt4EncodingA(
                static_cast<hipblasLtInt4Encoding_t>(arg.int4_encoding));

        if(do_swizzle_a)
        {
            hipblasLtOrder_t orderA = hipblaslt::client::matmulOrderForDataType(TiA);
            extproblemtype.setOrderA(orderA);
        }
        if(do_swizzle_b)
        {
            hipblasLtOrder_t orderB = hipblaslt::client::matmulOrderForDataType(TiB);
            extproblemtype.setOrderB(orderB);
        }
    }
    else if(arg.grouped_gemm)
    {
        for(int gemmIdx = 0; gemmIdx < problem_count; gemmIdx++)
        {
            const auto& problem         = matmulProblems[gemmIdx];
            const auto& preparedProblem = preparedProblems[gemmIdx];
            for(int32_t b = 0; b < block_count; b++)
            {
                da[b][gemmIdx] = rotatingBlockAddress(dA[gemmIdx], b);
                db[b][gemmIdx] = rotatingBlockAddress(dB[gemmIdx], b);
                dc[b][gemmIdx] = rotatingBlockAddress(dC[gemmIdx], b);
                dd[b][gemmIdx] = rotatingBlockAddress(dOutput[gemmIdx], b);
            }
        }
    }
    else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        std::vector<uint64_t*> da1(binding_count), db1(binding_count), dc1(binding_count),
            dd1(binding_count);
        for(int32_t b = 0; b < block_count; b++)
        {
            for(int gemmIdx = 0; gemmIdx < binding_count; gemmIdx++)
            {
                da1[gemmIdx] = reinterpret_cast<uint64_t*>(rotatingBlockAddress(dA[gemmIdx], b));
                db1[gemmIdx] = reinterpret_cast<uint64_t*>(rotatingBlockAddress(dB[gemmIdx], b));
                dc1[gemmIdx] = reinterpret_cast<uint64_t*>(rotatingBlockAddress(dC[gemmIdx], b));
                dd1[gemmIdx]
                    = reinterpret_cast<uint64_t*>(rotatingBlockAddress(dOutput[gemmIdx], b));
            }
            CHECK_HIP_ERROR(hipMemcpy(
                dda[b], da1.data(), binding_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
            CHECK_HIP_ERROR(hipMemcpy(
                ddb[b], db1.data(), binding_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
            CHECK_HIP_ERROR(hipMemcpy(
                ddc[b], dc1.data(), binding_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
            CHECK_HIP_ERROR(hipMemcpy(
                ddd[b], dd1.data(), binding_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
        }
    }

    hipblaslt_ext::GemmType gemmType = do_grouped_gemm
                                           ? hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM
                                           : hipblaslt_ext::GemmType::HIPBLASLT_GEMM;

    // Remove duplicate
    std::vector<uint32_t> gsu_vector;
    std::vector<uint32_t> wgm_vector;
    for(int32_t i = 0; i < MAX_SUPPORTED_NUM_PROBLEMS; i++)
    {
        if(arg.gsu_vector[i] == -1)
            break;
        gsu_vector.push_back(arg.gsu_vector[i]);
    }
    for(int32_t i = 0; i < MAX_SUPPORTED_NUM_PROBLEMS; i++)
    {
        if(arg.wgm_vector[i] == -1)
            break;
        wgm_vector.push_back(arg.wgm_vector[i]);
    }
    std::set<uint32_t> remove_duplicate(gsu_vector.begin(), gsu_vector.end());
    gsu_vector.assign(remove_duplicate.begin(), remove_duplicate.end());
    remove_duplicate = std::set<uint32_t>(wgm_vector.begin(), wgm_vector.end());
    wgm_vector.assign(remove_duplicate.begin(), remove_duplicate.end());
    std::vector<hipblaslt_ext::GemmTuning> tuningVec;
    if(arg.use_ext)
    {
        for(size_t wgm = 0; wgm < wgm_vector.size(); wgm++)
            for(size_t gsu = 0; gsu < gsu_vector.size(); gsu++)
            {
                hipblaslt_ext::GemmTuning tuning;
                tuning.setSplitK(gsu_vector[gsu]);
                tuning.setWgm(wgm_vector[wgm]);
                tuningVec.push_back(tuning);
            }
    }
    else
    {
        // C API does not support
        tuningVec.push_back(hipblaslt_ext::GemmTuning());
    }

    auto collectProblemValues = [&](auto projection) {
        std::vector<int64_t> values;
        values.reserve(matmulProblems.size());
        for(const auto& problem : matmulProblems)
            values.push_back(projection(problem));
        return values;
    };
    hipblaslt_ext::GemmInstance* extProblem = nullptr;
    if(do_grouped_gemm && arg.api_method != kApiMethodGroupedC)
    {
        if(arg.use_ext_setproblem)
        {
            auto rows       = collectProblemValues([](const auto& problem) { return problem.m; });
            auto columns    = collectProblemValues([](const auto& problem) { return problem.n; });
            auto reductions = collectProblemValues([](const auto& problem) { return problem.k; });
            std::vector<int64_t> batchCounts;
            batchCounts.reserve(matmulProblems.size());
            for(const auto& problem : matmulProblems)
                batchCounts.push_back(problem.batchCount);
            auto leadingDimensionsA = collectProblemValues(
                [](const auto& problem) { return problem.a.leadingDimension(); });
            auto leadingDimensionsB = collectProblemValues(
                [](const auto& problem) { return problem.b.leadingDimension(); });
            auto leadingDimensionsC = collectProblemValues(
                [](const auto& problem) { return problem.c.leadingDimension(); });
            auto leadingDimensionsD = collectProblemValues(
                [](const auto& problem) { return problem.d.leadingDimension(); });
            auto batchStridesC
                = collectProblemValues([](const auto& problem) { return problem.c.batchStride(); });
            auto batchStridesD
                = collectProblemValues([](const auto& problem) { return problem.d.batchStride(); });
            std::vector<int64_t> deviceBatchStridesA;
            std::vector<int64_t> deviceBatchStridesB;
            deviceBatchStridesA.reserve(preparedProblems.size());
            deviceBatchStridesB.reserve(preparedProblems.size());
            for(const auto& preparedProblem : preparedProblems)
            {
                deviceBatchStridesA.push_back(preparedProblem.a.batchStride);
                deviceBatchStridesB.push_back(preparedProblem.b.batchStride);
            }
            for(int32_t block = 0; block < block_count; ++block)
            {
                CHECK_HIPBLASLT_ERROR(groupedGemmVec[block].setProblem(rows,
                                                                       columns,
                                                                       reductions,
                                                                       batchCounts,
                                                                       leadingDimensionsA,
                                                                       leadingDimensionsB,
                                                                       leadingDimensionsC,
                                                                       leadingDimensionsD,
                                                                       deviceBatchStridesA,
                                                                       deviceBatchStridesB,
                                                                       batchStridesC,
                                                                       batchStridesD,
                                                                       extepilogue,
                                                                       extinputs[block],
                                                                       extproblemtype));
            }
        }
        else
        {
            std::vector<void*>                   alphaPointers;
            std::vector<void*>                   betaPointers;
            std::vector<hipblasLtMatrixLayout_t> matrixLayoutsA;
            std::vector<hipblasLtMatrixLayout_t> matrixLayoutsB;
            std::vector<hipblasLtMatrixLayout_t> matrixLayoutsC;
            std::vector<hipblasLtMatrixLayout_t> matrixLayoutsD;
            alphaPointers.reserve(preparedProblems.size());
            betaPointers.reserve(preparedProblems.size());
            matrixLayoutsA.reserve(preparedProblems.size());
            matrixLayoutsB.reserve(preparedProblems.size());
            matrixLayoutsC.reserve(preparedProblems.size());
            matrixLayoutsD.reserve(preparedProblems.size());
            for(size_t i = 0; i < preparedProblems.size(); ++i)
            {
                auto& preparedProblem = preparedProblems[i];
                auto& runtimeProblem  = runtimeProblems[i];
                alphaPointers.push_back(&preparedProblem.alpha);
                betaPointers.push_back(&preparedProblem.beta);
                matrixLayoutsA.push_back(runtimeProblem.matrixA);
                matrixLayoutsB.push_back(runtimeProblem.matrixB);
                matrixLayoutsC.push_back(runtimeProblem.matrixC);
                matrixLayoutsD.push_back(runtimeProblem.matrixD);
            }
            for(int32_t block = 0; block < block_count; ++block)
            {
                std::vector<hipblasLtMatmulDesc_t> blockDescriptors;
                blockDescriptors.reserve(runtimeProblems.size());
                for(auto& runtimeProblem : runtimeProblems)
                    blockDescriptors.push_back(runtimeProblem.matmulDescriptors[block]);
                // A device scalar alpha is read from this rotation block's copy.
                if(arg.device_scalar_alpha)
                    for(size_t i = 0; i < alphaPointers.size(); ++i)
                        alphaPointers[i] = rotatingBlockAddress(dScaleAlphaVec[i], block);

                CHECK_HIPBLASLT_ERROR(groupedGemmVec[block].setProblem(blockDescriptors,
                                                                       alphaPointers,
                                                                       da[block],
                                                                       matrixLayoutsA,
                                                                       db[block],
                                                                       matrixLayoutsB,
                                                                       betaPointers,
                                                                       dc[block],
                                                                       matrixLayoutsC,
                                                                       dd[block],
                                                                       matrixLayoutsD));
            }
        }
        extProblem = &groupedGemmVec.front();
    }
    else if(arg.use_ext && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        for(int32_t block = 0; block < block_count; ++block)
        {
            if(arg.use_ext_setproblem)
            {
                CHECK_HIPBLASLT_ERROR(gemmVec[block].setProblem(firstProblem.m,
                                                                firstProblem.n,
                                                                firstProblem.k,
                                                                firstProblem.batchCount,
                                                                firstProblem.a.leadingDimension(),
                                                                firstProblem.b.leadingDimension(),
                                                                firstProblem.c.leadingDimension(),
                                                                firstProblem.d.leadingDimension(),
                                                                firstPreparedProblem.a.batchStride,
                                                                firstPreparedProblem.b.batchStride,
                                                                firstProblem.c.batchStride(),
                                                                firstProblem.d.batchStride(),
                                                                extepilogue[0],
                                                                extinputs[block][0],
                                                                extproblemtype));
            }
            else
            {
                CHECK_HIPBLASLT_ERROR(gemmVec[block].setProblem(
                    firstRuntimeProblem.matmulDescriptors[block],
                    useDeviceAlpha ? rotatingBlockAddress(dScaleAlphaVec[0], block)
                                   : firstRuntimeProblem.alphaPointer,
                    rotatingBlockAddress(dA[0], block),
                    firstRuntimeProblem.matrixA,
                    rotatingBlockAddress(dB[0], block),
                    firstRuntimeProblem.matrixB,
                    &firstPreparedProblem.beta,
                    rotatingBlockAddress(dC[0], block),
                    firstRuntimeProblem.matrixC,
                    rotatingBlockAddress(dOutput[0], block),
                    firstRuntimeProblem.matrixD));
            }
        }
        extProblem = &gemmVec.front();
    }

#ifdef GOOGLE_TEST
    auto observeSelectionForTest = [&] {
        if(hipblaslt_bench::gemm_selection_observer_for_test)
        {
            for(auto& gemm : gemmVec)
                hipblaslt_bench::gemm_selection_observer_for_test(gemm);
            for(auto& gemm : groupedGemmVec)
                hipblaslt_bench::gemm_selection_observer_for_test(gemm);
        }
    };
#endif

    auto collectSupportedAlgorithms
        = [&](std::span<hipblasLtMatmulHeuristicResult_t> candidates, size_t maximumAlgorithms) {
              size_t acceptedAlgorithms = 0;
              for(auto& candidate : candidates)
              {
                  bool accepted = false;
                  if(extProblem != nullptr)
                  {
                      for(size_t tuningIndex = 0; tuningIndex < tuningVec.size(); ++tuningIndex)
                      {
                          size_t requiredWorkspace = 0;
                          if(extProblem->isAlgoSupported(
                                 candidate.algo, tuningVec[tuningIndex], requiredWorkspace)
                                 != HIPBLAS_STATUS_SUCCESS
                             || requiredWorkspace > max_workspace_size)
                              continue;
                          heuristicResult.push_back(candidate);
                          heuristicTuningIndex.push_back(tuningIndex);
                          workspace_size = std::max(workspace_size, requiredWorkspace);
                          accepted       = true;
                      }
                  }
                  else
                  {
                      size_t requiredWorkspace            = 0;
                      candidate.algo.max_workspace_bytes  = max_workspace_size;
                      const hipblasStatus_t supportStatus = hipblaslt_ext::matmulIsAlgoSupported(
                          handle,
                          firstRuntimeProblem.matmulDescriptors.front(),
                          firstRuntimeProblem.alphaPointer,
                          firstRuntimeProblem.matrixA,
                          firstRuntimeProblem.matrixB,
                          &firstPreparedProblem.beta,
                          firstRuntimeProblem.matrixC,
                          firstRuntimeProblem.matrixD,
                          candidate.algo,
                          requiredWorkspace);
                      if(supportStatus == HIPBLAS_STATUS_SUCCESS
                         && requiredWorkspace <= max_workspace_size)
                      {
                          heuristicResult.push_back(candidate);
                          heuristicTuningIndex.push_back(0);
                          workspace_size = std::max(workspace_size, requiredWorkspace);
                          accepted       = true;
                      }
                  }
                  CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                  acceptedAlgorithms += accepted;
                  if(acceptedAlgorithms >= maximumAlgorithms)
                      break;
              }
          };

    if(arg.algo_method == 2 || arg.algo_method == 3)
    {
        heuristicResult.clear();
        heuristicTuningIndex.clear();

        // algo_method 2 selects by solution index, 3 by SolutionUID. Both search the
        // same way, so a solution is named by a key: its UID, or its index as an unsigned
        // value, which converts back to the same index.
        const bool byUid = (arg.algo_method == 3);
        const auto keyOfIndex
            = [](int index) { return static_cast<uint64_t>(static_cast<uint32_t>(index)); };
        const auto indexOfKey
            = [](uint64_t key) { return static_cast<int>(static_cast<uint32_t>(key)); };
        const char* const selectorName = byUid ? "Uid" : "Index";
        const std::string explicitKeyText
            = byUid ? hipblaslt_client::format_solution_uid(arg.solution_uid)
                    : std::to_string(arg.solution_index);

        const bool indicesAreDiscovered
            = byUid ? (arg.solution_uid == 0) : (arg.solution_index == -1);

        std::vector<uint64_t> validIndices;
        if(indicesAreDiscovered)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> allAlgos;
            EXPECT_HIPBLAS_STATUS(hipblaslt_ext::getAllAlgos(handle,
                                                             gemmType,
                                                             transA,
                                                             transB,
                                                             arg.a_type,
                                                             arg.b_type,
                                                             arg.c_type,
                                                             arg.d_type,
                                                             arg.compute_type,
                                                             allAlgos),
                                  HIPBLAS_STATUS_SUCCESS);
            validIndices.reserve(allAlgos.size());
            for(auto& result : allAlgos)
            {
                if(!byUid)
                {
                    validIndices.push_back(
                        keyOfIndex(hipblaslt_ext::getIndexFromAlgo(result.algo)));
                    continue;
                }
                // An algo with no UID (a JIT kernel, a local kernel that kept no
                // UID, or a non-TensileLite algo) cannot be selected by UID.
                const uint64_t uid = hipblaslt_ext::getUidFromAlgo(handle, result.algo);
                if(uid != 0)
                    validIndices.push_back(uid);
            }
        }
        std::vector<uint64_t> searchKeys = validIndices;
#ifdef GOOGLE_TEST
        if(indicesAreDiscovered && hipblaslt_bench::search_keys_for_test)
            hipblaslt_bench::search_keys_for_test(searchKeys);
#endif
        if(!indicesAreDiscovered)
            searchKeys.push_back(byUid ? arg.solution_uid : keyOfIndex(arg.solution_index));

        auto getAlgosFromKeys = [&](const std::vector<uint64_t>&                   keys,
                                    std::vector<hipblasLtMatmulHeuristicResult_t>& out) {
#ifdef GOOGLE_TEST
            if(byUid && hipblaslt_bench::uid_lookup_for_test)
                return hipblaslt_bench::uid_lookup_for_test(keys, out);
#endif
            if(byUid)
                return hipblaslt_ext::getAlgosFromUid(handle, keys, out);
            std::vector<int> indices;
            indices.reserve(keys.size());
            for(uint64_t key : keys)
                indices.push_back(indexOfKey(key));
            return hipblaslt_ext::getAlgosFromIndex(handle, indices, out);
        };

        bool selectionWasAttempted = false;
        // NOT_SUPPORTED without a map, ARCH_MISMATCH with a map for another
        // architecture: either way no UID can resolve on this device.
        hipblasStatus_t uidLookupFailure = HIPBLAS_STATUS_SUCCESS;
        // What getAlgosFrom* returned for an explicit selector.
        hipblasStatus_t explicitLookupStatus = HIPBLAS_STATUS_SUCCESS;
        // Searched keys that getAlgosFrom* did not resolve, such as a UID whose map
        // entry names a solution with another UID.
        size_t unresolvedKeys = 0;

        auto fetchAlgosForBatch = [&](const std::vector<uint64_t>&                   batch,
                                      std::vector<hipblasLtMatmulHeuristicResult_t>& candidates) {
            candidates.clear();
            const auto status = getAlgosFromKeys(batch, candidates);
            // Algos store their UID without a map, but only the map looks
            // one up, and a map for another architecture serves no UID
            // here, so no batch can resolve.
            if(byUid
               && (status == HIPBLAS_STATUS_NOT_SUPPORTED
                   || status == HIPBLAS_STATUS_ARCH_MISMATCH))
            {
                uidLookupFailure = status;
                return;
            }
            if(!indicesAreDiscovered)
            {
                explicitLookupStatus = status;
                return;
            }
            // A key the library does not resolve does not stop the others:
            // getAlgosFrom* still returns every candidate it resolves.
            if(status == HIPBLAS_STATUS_INVALID_VALUE)
            {
                unresolvedKeys += batch.size() - std::min(batch.size(), candidates.size());
                return;
            }
            EXPECT_HIPBLAS_STATUS(status, HIPBLAS_STATUS_SUCCESS);
        };

        // With no UID to search, an empty lookup still reports a missing map or
        // one for another architecture, so that is not taken for a catalog
        // without UIDs.
        if(byUid && indicesAreDiscovered && searchKeys.empty())
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
            fetchAlgosForBatch({}, candidates);
        }
        constexpr size_t batchSize = 100;
        for(size_t batchStart = 0; batchStart < searchKeys.size(); batchStart += batchSize)
        {
            const size_t batchEnd = std::min(batchStart + batchSize, searchKeys.size());
            const std::vector<uint64_t>                   batch(searchKeys.begin() + batchStart,
                                              searchKeys.begin() + batchEnd);
            std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
            fetchAlgosForBatch(batch, candidates);
            if(uidLookupFailure != HIPBLAS_STATUS_SUCCESS)
                break;
            // A batch whose keys all miss does not end the search: a later one
            // can still hold a solution.
            if(candidates.empty())
                continue;
            selectionWasAttempted            = true;
            const size_t previousResultCount = heuristicResult.size();
            const size_t maximumAlgorithms
                = indicesAreDiscovered && extProblem == nullptr ? candidates.size() : 1;
            collectSupportedAlgorithms(candidates, maximumAlgorithms);
            if(heuristicResult.size() != previousResultCount)
                break;
        }

#ifdef GOOGLE_TEST
        // A check of getAlgosFrom*, not of the GEMM, so the bench does not run it.
        auto verifyMixedValidityContract = [&]() {
            auto verifyShape = [&](const char*                  shapeName,
                                   const std::vector<uint64_t>& keys,
                                   hipblasStatus_t              expectedStatus,
                                   size_t                       expectedValidCount) {
                std::vector<hipblasLtMatmulHeuristicResult_t> mixedOut;
                const auto status = getAlgosFromKeys(keys, mixedOut);
                if(status != expectedStatus || mixedOut.size() != expectedValidCount)
                {
                    hipblaslt_cerr
                        << "verifyMixedValidityContract[" << shapeName
                        << "]: status=" << hipblas_status_to_string(status) << " (expected "
                        << hipblas_status_to_string(expectedStatus)
                        << "), mixedOut.size()=" << mixedOut.size() << " (expected "
                        << expectedValidCount << ")" << std::endl;
                }
                EXPECT_HIPBLAS_STATUS(status, expectedStatus);
#ifdef GOOGLE_TEST
                EXPECT_EQ(mixedOut.size(), expectedValidCount) << "shape: " << shapeName;
#endif
            };

            const size_t numValid = validIndices.size();

            // Two keys the library does not have. For an index, INT_MIN is avoided
            // because under HIPBLASLT_USE_ROCROLLER negative indices route to a
            // different (rocroller) code path; two large positive out-of-range
            // values pin the all-miss return in both build configs. Zero is the
            // only value that is never a UID, so both UID misses are zero.
            const uint64_t invalidKey = byUid ? 0 : keyOfIndex(std::numeric_limits<int>::max());
            const uint64_t otherInvalidKey
                = byUid ? 0 : keyOfIndex(std::numeric_limits<int>::max() - 1);

            {
                std::vector<uint64_t> shape = validIndices;
                shape.push_back(invalidKey);
                verifyShape("trailing-invalid", shape, HIPBLAS_STATUS_INVALID_VALUE, numValid);
            }
            {
                std::vector<uint64_t> shape = validIndices;
                shape.insert(shape.begin() + (numValid / 2), invalidKey);
                verifyShape("middle-invalid", shape, HIPBLAS_STATUS_INVALID_VALUE, numValid);
            }
            {
                std::vector<uint64_t> shape = validIndices;
                std::reverse(shape.begin(), shape.end());
                verifyShape("reversed", shape, HIPBLAS_STATUS_SUCCESS, numValid);
            }
            {
                std::vector<uint64_t> shape;
                shape.reserve(2 * numValid);
                for(uint64_t idx : validIndices)
                {
                    shape.push_back(idx);
                    shape.push_back(idx);
                }
                verifyShape("duplicated", shape, HIPBLAS_STATUS_SUCCESS, 2 * numValid);
            }
            {
                verifyShape("empty", {}, HIPBLAS_STATUS_SUCCESS, 0);
            }
            {
                const std::vector<uint64_t> shape{invalidKey, otherInvalidKey};
                verifyShape("all-invalid", shape, HIPBLAS_STATUS_INVALID_VALUE, 0);
            }
        };
#endif

        // A missing map, or one for another architecture, resolves no UID; report it
        // before the observers inspect a selection.
        const std::string uidLookupTarget = indicesAreDiscovered
                                                ? "search the solutions by UID"
                                                : "select solution_uid=" + explicitKeyText;
        if(uidLookupFailure == HIPBLAS_STATUS_NOT_SUPPORTED)
        {
#if defined(GOOGLE_TEST) && defined(HIPBLASLT_TEST_NO_UID_MAP)
            HIPBLASLT_SKIP("this build has no lazy loading, so it ships no SolutionUID map");
#else
            hipblaslt_cerr << "MatmulAlgoUid: this library has no SolutionUID map, so it cannot "
                           << uidLookupTarget
                           << " (a build without lazy loading has none, or the map failed to load)"
                           << std::endl;
#ifdef GOOGLE_TEST
            FAIL() << "NO SolutionUID map";
#else
            CHECK_SOLUTION_FOUND(0);
#endif
#endif
        }
        if(uidLookupFailure == HIPBLAS_STATUS_ARCH_MISMATCH)
        {
            hipblaslt_cerr << "MatmulAlgoUid: the SolutionUID map was loaded for another "
                              "architecture than this device's, so it cannot "
                           << uidLookupTarget << std::endl;
#ifdef GOOGLE_TEST
            FAIL() << "SolutionUID map for another architecture";
#else
            CHECK_SOLUTION_FOUND(0);
#endif
        }

#ifdef GOOGLE_TEST
        observeSelectionForTest();
        if(hipblaslt_bench::algo_selection_observer_for_test)
            hipblaslt_bench::algo_selection_observer_for_test(heuristicResult);
#endif

        if(!indicesAreDiscovered)
        {
            if(!selectionWasAttempted)
            {
                hipblaslt_cerr << "MatmulAlgo" << selectorName << ": explicit solution_"
                               << (byUid ? "uid=" : "index=") << explicitKeyText
                               << " returned no candidates from getAlgosFrom" << selectorName
                               << "() with " << hipblas_status_to_string(explicitLookupStatus)
                               << " (M=" << firstProblem.m << " N=" << firstProblem.n
                               << " K=" << firstProblem.k << " batch=" << firstProblem.batchCount
                               << " transA=" << arg.transA << " transB=" << arg.transB
                               << " a=" << hip_datatype_to_string(arg.a_type)
                               << " b=" << hip_datatype_to_string(arg.b_type)
                               << " c=" << hip_datatype_to_string(arg.c_type)
                               << " d=" << hip_datatype_to_string(arg.d_type)
                               << " compute=" << hipblas_computetype_to_string(arg.compute_type)
                               << ")" << std::endl;
                CHECK_SOLUTION_FOUND(0);
            }
            else if(heuristicResult.empty())
            {
                // A tuning that needs more workspace than the limit is dropped like an
                // unsupported one, so the limit is part of the reason. The checks after
                // the selection decide whether that passes, skips or fails.
                hipblaslt_cerr << "MatmulAlgo" << selectorName
                               << ": the solution of explicit solution_"
                               << (byUid ? "uid=" : "index=") << explicitKeyText
                               << " does not support this problem within max_workspace_size="
                               << max_workspace_size << std::endl;
            }
        }
        else if(validIndices.empty())
        {
            // The checks after the selection decide whether no solution passes, skips or fails.
            if(byUid)
                hipblaslt_cerr << "MatmulAlgoUid: no algo from getAllAlgos() has a SolutionUID, "
                                  "so --solution_uid 0 has nothing to search (each one is a JIT "
                                  "kernel, a local kernel without a UID or a rocRoller kernel)"
                               << std::endl;
        }
        else
        {
            if(unresolvedKeys > 0)
                hipblaslt_cerr << "MatmulAlgo" << selectorName << ": getAlgosFrom" << selectorName
                               << "() did not resolve " << unresolvedKeys << " of "
                               << searchKeys.size() << " discovered "
                               << (byUid ? "UIDs" : "indices") << "; the search tried the rest"
                               << std::endl;
            if(heuristicResult.empty())
            {
                hipblaslt_cerr << "MatmulAlgo" << selectorName << ": " << validIndices.size()
                               << " algo " << (byUid ? "UIDs" : "indices")
                               << " discovered via getAllAlgos() but none produced a "
                                  "viable algo+tuning under the workspace budget (M="
                               << firstProblem.m << " N=" << firstProblem.n
                               << " K=" << firstProblem.k << " batch=" << firstProblem.batchCount
                               << " transA=" << arg.transA << " transB=" << arg.transB
                               << " a=" << hip_datatype_to_string(arg.a_type)
                               << " b=" << hip_datatype_to_string(arg.b_type)
                               << " c=" << hip_datatype_to_string(arg.c_type)
                               << " d=" << hip_datatype_to_string(arg.d_type)
                               << " compute=" << hipblas_computetype_to_string(arg.compute_type)
                               << ")" << std::endl;
                CHECK_SOLUTION_FOUND(0);
            }
#ifdef GOOGLE_TEST
            verifyMixedValidityContract();
#endif
        }
    }
    else if(arg.algo_method == 1)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> tmpAlgo;
        EXPECT_HIPBLAS_STATUS(hipblaslt_ext::getAllAlgos(handle,
                                                         gemmType,
                                                         transA,
                                                         transB,
                                                         arg.a_type,
                                                         arg.b_type,
                                                         arg.c_type,
                                                         arg.d_type,
                                                         arg.compute_type,
                                                         tmpAlgo),
                              HIPBLAS_STATUS_SUCCESS);
        heuristicResult.clear();
        heuristicTuningIndex.clear();
        collectSupportedAlgorithms(tmpAlgo, requestAlgoCount);
    }
    else
    {
        heuristicResult.clear();
        heuristicTuningIndex.clear();
        if(partitioned)
        {
            using X           = PartitionedExtras;
            auto partEpilogue = hipblaslt::client::makeExtEpilogue(
                arg, firstProblem, firstPreparedProblem.epilogue);
            PartitionedExtras extras;
            auto              put = [&](int t, std::vector<HipDeviceBuffer>& v) {
                if(!v.empty())
                {
                    extras.ptr[t]   = v[0].buf();
                    extras.bytes[t] = v[0].getNumBytes();
                }
            };
            if(arg.bias_vector)
            {
                put(X::Bias, dBias);
                extras.biasOut  = arg.gradient;
                extras.biasElem = realDataTypeSize(Tbias);
            }
            if(firstProblem.auxiliary)
            {
                put(X::Aux, dE);
                extras.auxOut  = !arg.gradient;
                extras.auxElem = realDataTypeSize(Taux);
                extras.lde     = firstProblem.auxiliary->leadingDimension();
                extras.strideE = firstProblem.auxiliary->batchStride();
            }
            if(arg.scaleA != hipblaslt_scaling_format::none)
                put(X::ScaleA, dScaleA);
            if(arg.scaleB != hipblaslt_scaling_format::none)
                put(X::ScaleB, dScaleB);
            if(arg.scaleC)
                put(X::ScaleC, dScaleC);
            if(arg.scaleD)
                put(X::ScaleD, dScaleD);
            if(useDeviceAlpha)
                put(X::AlphaVec, dScaleAlphaVec);
            extras.alphaScalar = arg.device_scalar_alpha;
            if(arg.amaxD)
                put(X::AmaxD, dAmaxD);
            extras.amaxType = Talpha; // f32 or f64 (partitioned_unsupported_reason)
            const hipblasStatus_t partStatus
                = partitionedRun->setProblem(firstProblem.m,
                                             firstProblem.n,
                                             firstProblem.k,
                                             firstProblem.batchCount,
                                             firstProblem.a.leadingDimension(),
                                             firstProblem.b.leadingDimension(),
                                             firstProblem.c.leadingDimension(),
                                             firstProblem.d.leadingDimension(),
                                             firstPreparedProblem.a.batchStride,
                                             firstPreparedProblem.b.batchStride,
                                             firstProblem.c.batchStride(),
                                             firstProblem.d.batchStride(),
                                             dA[0].buf(),
                                             dB[0].buf(),
                                             dC[0].buf(),
                                             dOutput[0].buf(),
                                             dA[0].getNumBytes(),
                                             dB[0].getNumBytes(),
                                             dC[0].getNumBytes(),
                                             dOutput[0].getNumBytes(),
                                             &firstPreparedProblem.alpha,
                                             &firstPreparedProblem.beta,
                                             partEpilogue,
                                             extras);
            // A combination PartitionedGemm cannot slice (the reason is in the error log).
            if(partStatus == HIPBLAS_STATUS_NOT_SUPPORTED)
            {
#ifdef GOOGLE_TEST
                GTEST_SKIP() << "PartitionedGemm does not support this split of the problem";
#else
                hipblaslt_cout << "Skipping partitions: PartitionedGemm does not support this"
                                  " split of the problem (see the error log)"
                               << std::endl;
                return;
#endif
            }
            CHECK_HIPBLASLT_ERROR(partStatus);
            std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
            CHECK_HIPBLASLT_ERROR(
                partitionedRun->algoGetHeuristic(requestAlgoCount, gemmPref, candidates));
            for(auto& candidate : candidates)
            {
                size_t requiredWorkspace = 0;
                if(partitionedRun->isAlgoSupported(candidate.algo, requiredWorkspace)
                       == HIPBLAS_STATUS_SUCCESS
                   && requiredWorkspace <= max_workspace_size)
                {
                    heuristicResult.push_back(candidate);
                    heuristicTuningIndex.push_back(0);
                    workspace_size = std::max(workspace_size, requiredWorkspace);
                }
                CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
            }
        }
        else if(extProblem != nullptr)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
            CHECK_HIPBLASLT_ERROR(
                extProblem->algoGetHeuristic(requestAlgoCount, gemmPref, candidates));
            collectSupportedAlgorithms(candidates, std::numeric_limits<size_t>::max());
        }
        else if(arg.api_method == kApiMethodGroupedC)
        {
            const bool                      mx = arg.scaleA != hipblaslt_scaling_format::none;
            std::vector<std::vector<void*>> sa(mx ? block_count : 0,
                                               std::vector<void*>(problem_count));
            std::vector<std::vector<void*>> sb(sa);
            for(int32_t b = 0; b < int32_t(sa.size()); b++)
                for(int gemmIdx = 0; gemmIdx < problem_count; gemmIdx++)
                {
                    sa[b][gemmIdx] = rotatingBlockAddress(dScaleA[gemmIdx], b);
                    sb[b][gemmIdx] = rotatingBlockAddress(dScaleB[gemmIdx], b);
                }
            groupedC = std::make_unique<GroupedCApiProblem>(
                handle,
                arg,
                transA,
                transB,
                collectProblemValues([](const auto& problem) { return problem.m; }),
                collectProblemValues([](const auto& problem) { return problem.n; }),
                collectProblemValues([](const auto& problem) { return problem.k; }),
                collectProblemValues(
                    [](const auto& problem) { return problem.a.leadingDimension(); }),
                collectProblemValues(
                    [](const auto& problem) { return problem.b.leadingDimension(); }),
                collectProblemValues(
                    [](const auto& problem) { return problem.c.leadingDimension(); }),
                collectProblemValues(
                    [](const auto& problem) { return problem.d.leadingDimension(); }),
                da,
                db,
                dc,
                dd,
                sa,
                sb,
                max_workspace_size);
            EXPECT_HIPBLAS_STATUS(groupedC->status(), HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(groupedC->heuristic(requestAlgoCount, heuristicResult),
                                  HIPBLAS_STATUS_SUCCESS);
            heuristicTuningIndex.assign(heuristicResult.size(), 0);
            for(auto& result : heuristicResult)
                workspace_size = std::max(workspace_size, result.workspaceSize);
            CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
        }
        else
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> candidates(requestAlgoCount);
            EXPECT_HIPBLAS_STATUS(
                (hipblasLtMatmulAlgoGetHeuristic(handle,
                                                 firstRuntimeProblem.matmulDescriptors.front(),
                                                 firstRuntimeProblem.matrixA,
                                                 firstRuntimeProblem.matrixB,
                                                 firstRuntimeProblem.matrixC,
                                                 firstRuntimeProblem.matrixD,
                                                 pref,
                                                 requestAlgoCount,
                                                 candidates.data(),
                                                 &returnedAlgoCount)),
                HIPBLAS_STATUS_SUCCESS);
            candidates.resize(returnedAlgoCount);
            for(auto& candidate : candidates)
            {
                heuristicResult.push_back(candidate);
                heuristicTuningIndex.push_back(0);
                workspace_size = std::max(workspace_size, candidate.workspaceSize);
            }
            CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
        }
    }

#ifdef GOOGLE_TEST
    if(arg.algo_method != 2 && arg.algo_method != 3)
        observeSelectionForTest();
#endif

    returnedAlgoCount = heuristicResult.size();

    if(arg.expect_no_solution)
    {
#ifdef GOOGLE_TEST
        EXPECT_EQ(returnedAlgoCount, 0)
            << "the library offers a solution for a case expecting none";
#else
        if(returnedAlgoCount != 0)
            hipblaslt_cerr << "the library offers a solution for a case expecting none"
                           << std::endl;
#endif
        return;
    }

    // A size-threshold sweep may reach shapes the library declines; that is a correct answer.
    // On a chip a case names in require_solution_chip_ids, a solution must exist.
    bool requireSolution = false;
    if(arg.require_solution_chip_ids[0] != 0)
    {
        int device = 0;
        int chipId = 0;
        if(hipGetDevice(&device) == hipSuccess
           && hipDeviceGetAttribute(&chipId, hipDeviceAttributePciChipId, device) == hipSuccess
           && chipId != 0)
            requireSolution = std::find(std::begin(arg.require_solution_chip_ids),
                                        std::end(arg.require_solution_chip_ids),
                                        chipId)
                              != std::end(arg.require_solution_chip_ids);
    }
    if(arg.allow_no_solution && !requireSolution && returnedAlgoCount == 0)
    {
        HIPBLASLT_SKIP("the library offers no solution for this shape");
    }
    CHECK_SOLUTION_FOUND(returnedAlgoCount);

    // A Stream-K case that got no Stream-K kernel (TileProcessingStrategy StreamK, "TPSSK" in the
    // kernel name) would pass while testing none.
    if(arg.requires_streamk)
    {
        bool streamk = false;
        for(auto& r : heuristicResult)
            streamk |= hipblaslt_ext::getKernelNameFromAlgo(handle, r.algo).find("_TPSSK_")
                       != std::string::npos;
        if(!streamk)
        {
            const std::string why = "none of the " + std::to_string(heuristicResult.size())
                                    + " solutions for this case is a Stream-K kernel";
            HIPBLASLT_SKIP(why);
        }
    }

    if(arg.skip_launch_solution >= int64_t(heuristicResult.size()))
    {
        const std::string why = "skip_launch_solution " + std::to_string(arg.skip_launch_solution)
                                + " needs at least " + std::to_string(arg.skip_launch_solution + 1)
                                + " solutions, and this case has "
                                + std::to_string(heuristicResult.size());
        HIPBLASLT_SKIP(why);
    }

    // A placed workspace replaces the ordinary allocation for all launches.
    const bool placeWorkspace = !strcmp(arg.placement, "workspace");
    dWorkspace                = std::make_unique<device_vector<unsigned char>>(
        placeWorkspace ? 0 : workspace_size * block_count, 1, HMM);
    CHECK_DEVICE_ALLOCATION(dWorkspace->memcheck());

    // One initialize and one run of candidate `sol` on rotation block `b`, whichever API
    // launches the problem: a Gemm, or the PartitionedGemm of --partitions.
    auto initializeCandidate = [&](int32_t b, size_t sol, void* workspace) {
        if(partitioned)
        {
            CHECK_HIPBLASLT_ERROR(
                partitionedRun->initialize(heuristicResult[sol].algo, workspace, workspace_size));
            return;
        }
        gemmVec[b].setMaxWorkspaceBytes(workspace_size);
        CHECK_HIPBLASLT_ERROR(gemmVec[b].initialize(
            heuristicResult[sol].algo, tuningVec[heuristicTuningIndex[sol]], workspace));
    };
    auto runCandidate = [&](int32_t b) {
        if(partitioned)
            CHECK_HIPBLASLT_ERROR(partitionedRun->run());
        else
            CHECK_HIPBLASLT_ERROR(gemmVec[b].run(stream));
    };

    // The workspace the checked solutions use. A placed workspace moves for each solution, so
    // that solution's own workspace straddles the 4 GiB boundary.
    std::unique_ptr<PlacedRegion> placedWorkspace;
    void*                         workspacePtr   = static_cast<unsigned char*>(*dWorkspace);
    size_t                        workspaceBytes = workspace_size;
    if(placeWorkspace)
    {
        std::string why;
        bool        unsupported = false;
        // Whether any solution needs a workspace depends on the library and GPU, so a run with
        // none has nothing to place: a skip, not a failure.
        if(workspace_size == 0)
        {
            why         = "no solution here uses a workspace, so there is nothing to place";
            unsupported = true;
        }
        else
            // Twice the workspace (plus room for the boundary to land on a mapping granule), so
            // that each solution's start can sit below the boundary with the whole workspace
            // size, which any solution may use, still mapped after it.
            placedWorkspace = PlacedRegion::create(2 * workspace_size + (size_t(4) << 20),
                                                   size_t(arg.placement_offset),
                                                   HIP_R_8I,
                                                   &why,
                                                   &unsupported);
        CHECK_PLACEMENT(placedWorkspace != nullptr, unsupported, why);
        workspacePtr = placedWorkspace->ptr();
    }

    if(arg.use_user_args)
    {
        CHECK_HIP_ERROR(
            hipHostMalloc(&userArgs, problem_count * sizeof(hipblaslt_ext::UserArguments)));
        CHECK_HIP_ERROR(hipMalloc(
            &d_userArgs, block_count * problem_count * sizeof(hipblaslt_ext::UserArguments)));
    }

    auto ptrs = benchmark_allocation();

    if(arg.adaptive)
    {
        hipblaslt_bench::TimingConfig cfg;
        cfg.warmup_time         = arg.warmup_time;
        cfg.sample_time         = arg.sample_time;
        cfg.measure_time        = arg.measure_time;
        cfg.max_measure_time    = arg.max_measure_time;
        cfg.min_iters           = arg.min_iters;
        cfg.max_iters           = arg.max_iters;
        cfg.noise_threshold     = arg.noise_threshold;
        cfg.stability_threshold = arg.stability_threshold;
        cfg.stability_window    = arg.stability_window;
        cfg.stability_interval  = arg.stability_interval;
        hipblaslt_cout << hipblaslt_bench::format_adaptive_timing_summary(cfg) << std::endl;
    }

    if(arg.print_solution_found)
        hipblaslt_cout << "Is supported " << heuristicResult.size()
                       << " / Total solutions: " << returnedAlgoCount * tuningVec.size()
                       << std::endl;

    if(heuristicResult.size() != heuristicTuningIndex.size())
    {
        hipblaslt_cerr << "Internal error, heuristicResult.size() != heuristicTuningIndex.size() "
                       << heuristicResult.size() << " != " << heuristicTuningIndex.size()
                       << std::endl;
        exit(EXIT_FAILURE);
    }

    // Reference GEMM and Freivalds use the same operand transforms. Tensor
    // layouts already express transpose, while MX inputs are already decoded.
    auto makeMatmulOptions =
        [&](int gemmIdx, roc::hostnumerics::ScalarType typeA, roc::hostnumerics::ScalarType typeB) {
            using namespace roc::hostnumerics;
            const auto&      problem         = matmulProblems[gemmIdx];
            const auto&      preparedProblem = preparedProblems[gemmIdx];
            const ScalarType computeTypeA
                = isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA)
                      ? typeA
                      : hipblaslt::hostnumerics::referenceComputeType(dataTypes.computeInputA);
            const ScalarType computeTypeB
                = isBlockScaling(arg.scaleB)
                      ? typeB
                      : hipblaslt::hostnumerics::referenceComputeType(dataTypes.computeInputB);
            const ScalarType accumulatorType
                = hipblaslt::hostnumerics::referenceAccumulatorType(dataTypes.coefficient);
            MatmulOptions matmulOptions(accumulatorType);
            matmulOptions.conjugateA = problem.operationA == HIPBLAS_OP_C;
            matmulOptions.conjugateB = problem.operationB == HIPBLAS_OP_C;
            if(computeTypeA != typeA)
                matmulOptions.computeTypeA = computeTypeA;
            if(computeTypeB != typeB)
                matmulOptions.computeTypeB = computeTypeB;
            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                matmulOptions.preQuantizationScalesA.push_back(
                    hScaleA.at(gemmIdx)
                        .tensor(hipblaslt::hostnumerics::scalarType(Talpha),
                                Layout::contiguousLastDimensionFastest(
                                    Shape{preparedProblem.a.scaleElements}))
                        .expandDims(1));
            }
            if(arg.scaleAlpha_vector)
            {
                matmulOptions.preQuantizationScalesA.push_back(
                    hScaleAlphaVec.at(gemmIdx)
                        .tensor(hipblaslt::hostnumerics::scalarType(Talpha),
                                Layout::contiguousLastDimensionFastest(
                                    Shape{preparedProblem.scaleAlphaElements}))
                        .expandDims(1));
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                matmulOptions.preQuantizationScalesB.push_back(
                    hScaleB.at(gemmIdx)
                        .tensor(hipblaslt::hostnumerics::scalarType(Talpha),
                                Layout::contiguousLastDimensionFastest(
                                    Shape{preparedProblem.b.scaleElements}))
                        .expandDims(0));
            }

            return matmulOptions;
        };

    // get CPU result
    if(arg.unit_check || arg.norm_check || arg.allclose_check)
    {
        if(arg.timing)
        {
            cpu_time_used = get_time_us_no_sync();
        }

        for(int gemmIdx = 0; gemmIdx < problem_count; gemmIdx++)
        {
            const auto& problem         = matmulProblems[gemmIdx];
            const auto& preparedProblem = preparedProblems[gemmIdx];

            computeTypeInterface scale{};
            set_compute_type_value_from_double(scale, 1, Talpha, TiA);
            void* scaleCValue = arg.scaleC ? hScaleC[gemmIdx].buf() : (void*)(&scale);
            void* scaleDValue = arg.scaleD ? hScaleD[gemmIdx].buf() : (void*)(&scale);
            void* scaleEValue = arg.scaleE ? hScaleE[gemmIdx].buf() : (void*)(&scale);

            // Reference A is already dequantized; do not apply its scale again.
            bool const isScaleAMXFormat = isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA);
            bool const isScaleBMXFormat = isBlockScaling(arg.scaleB);
            const bool pointerArrayMode = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY;

            for(int batchIdx = 0; batchIdx < problem.batchCount; batchIdx++)
            {
                const auto hostBufferTensor = [&](std::vector<HipHostBuffer>&      buffers,
                                                  hipDataType                      type,
                                                  const roc::hostnumerics::Layout& layout,
                                                  bool separateStorage) {
                    const size_t bufferIndex = separateStorage ? static_cast<size_t>(batchIdx)
                                                               : static_cast<size_t>(gemmIdx);
                    return buffers.at(bufferIndex)
                        .tensor(hipblaslt::hostnumerics::scalarType(type), layout);
                };
                const auto decodedMxTensor
                    = [](const roc::hostnumerics::Tensor& tensor, hipblasOperation_t operation) {
                          if(operation == HIPBLAS_OP_N)
                              return tensor;
                          return tensor.shareStorageWithLayout(roc::hostnumerics::Layout(
                              roc::hostnumerics::Shape{tensor.shape()[1], tensor.shape()[0]},
                              {tensor.layout().stride(1), tensor.layout().stride(0)},
                              tensor.layout().offset()));
                      };

                const auto aLayout = problem.a.logicalBatchLayout(
                    problem.operationA, static_cast<size_t>(batchIdx), pointerArrayMode);
                const auto bLayout = problem.b.logicalBatchLayout(
                    problem.operationB, static_cast<size_t>(batchIdx), pointerArrayMode);
                const auto cLayout = problem.c.logicalBatchLayout(
                    HIPBLAS_OP_N, static_cast<size_t>(batchIdx), pointerArrayMode);
                const auto dLayout = problem.d.logicalBatchLayout(
                    HIPBLAS_OP_N,
                    static_cast<size_t>(batchIdx),
                    pointerArrayMode && !preparedProblem.epilogueEnabled);

                roc::hostnumerics::Tensor referenceA
                    = isScaleAMXFormat
                          ? decodedMxTensor(refA.at(gemmIdx).at(batchIdx), problem.operationA)
                          : hostBufferTensor(hA, TiA, aLayout, pointerArrayMode);
                roc::hostnumerics::Tensor referenceB
                    = isScaleBMXFormat
                          ? decodedMxTensor(refB.at(gemmIdx).at(batchIdx), problem.operationB)
                          : hostBufferTensor(hB, TiB, bLayout, pointerArrayMode);
                roc::hostnumerics::Tensor referenceC
                    = hostBufferTensor(hC, TiC, cLayout, pointerArrayMode);
                roc::hostnumerics::Tensor referenceD
                    = preparedProblem.epilogueEnabled
                          ? hostBufferTensor(hD_gold_epl, Talpha, dLayout, false)
                          : hostBufferTensor(hD_gold, To, dLayout, pointerArrayMode);

                using roc::hostnumerics::ActivationApplication;
                using roc::hostnumerics::ClampActivation;
                using roc::hostnumerics::EpilogueOptions;
                using roc::hostnumerics::EpilogueOutputs;
                using roc::hostnumerics::GeluActivation;
                using roc::hostnumerics::IdentityActivation;
                using roc::hostnumerics::Layout;
                using roc::hostnumerics::matmulIntoWithBlasBackend;
                using roc::hostnumerics::MatmulOptions;
                using roc::hostnumerics::multiply;
                using roc::hostnumerics::OutputConversion;
                using roc::hostnumerics::referenceEpilogueInto;
                using roc::hostnumerics::referenceSumInto;
                using roc::hostnumerics::ReluActivation;
                using roc::hostnumerics::ScalarType;
                using roc::hostnumerics::Shape;
                using roc::hostnumerics::SiluActivation;
                using roc::hostnumerics::Tensor;

                const ScalarType accumulatorType
                    = hipblaslt::hostnumerics::referenceAccumulatorType(dataTypes.coefficient);
                auto matmulOptions
                    = makeMatmulOptions(gemmIdx, referenceA.type(), referenceB.type());

                const Tensor alpha = hipblaslt::hostnumerics::scalarValue(preparedProblem.alpha,
                                                                          dataTypes.coefficient);
                const Tensor beta  = hipblaslt::hostnumerics::scalarValue(preparedProblem.beta,
                                                                         dataTypes.coefficient);
                const Tensor scaleC
                    = arg.scaleC ? hipblaslt::hostnumerics::realOnlyScalarValue(scaleCValue, Talpha)
                                 : Tensor::scalar(
                                     accumulatorType, 1, hipblaslt::hostnumerics::castConversion);
                const Tensor outputScale
                    = arg.scaleD && !preparedProblem.epilogueEnabled
                          ? hipblaslt::hostnumerics::scalarValue(scaleDValue, Talpha)
                          : Tensor::scalar(
                              accumulatorType, 1, hipblaslt::hostnumerics::castConversion);

                const std::complex<double> alphaValue
                    = alpha.item<std::complex<double>>(hipblaslt::hostnumerics::castConversion);
                const std::complex<double> betaValue
                    = beta.item<std::complex<double>>(hipblaslt::hostnumerics::castConversion);
                const std::complex<double> outputScaleValue
                    = outputScale.item<std::complex<double>>(
                        hipblaslt::hostnumerics::castConversion);
                using hipblaslt::hostnumerics::ReferenceProduct;
                const auto product
                    = hipblaslt::hostnumerics::referenceProduct(referenceA.shape()[1],
                                                                alphaValue,
                                                                betaValue,
                                                                outputScaleValue == 1.0,
                                                                referenceD.type());
                if(product == ReferenceProduct::Final)
                {
                    matmulIntoWithBlasBackend(
                        referenceA,
                        referenceB,
                        referenceD,
                        matmulOptions,
                        roc::hostnumerics::IndexRange::all(referenceD.elementCount()),
                        roc::hostnumerics::LastDimensionFastest{});
                }
                else
                {
                    const Shape  referenceShape{referenceA.shape()[0], referenceB.shape()[1]};
                    const Layout referenceLayout
                        = referenceD.layout().stride(0) <= referenceD.layout().stride(1)
                              ? Layout::contiguousFirstDimensionFastest(referenceShape)
                              : Layout::contiguousLastDimensionFastest(referenceShape);
                    Tensor referenceAccumulator
                        = product != ReferenceProduct::Zero
                              ? Tensor::allocateUninitialized(accumulatorType, referenceLayout)
                              : Tensor(accumulatorType, referenceLayout);
                    EpilogueOptions conversion(accumulatorType);
                    if(product != ReferenceProduct::Zero)
                    {
                        matmulIntoWithBlasBackend(
                            referenceA,
                            referenceB,
                            referenceAccumulator,
                            matmulOptions,
                            roc::hostnumerics::IndexRange::all(referenceAccumulator.elementCount()),
                            roc::hostnumerics::LastDimensionFastest{});
                        conversion.inputScale = alpha;
                    }
                    if(betaValue != std::complex<double>(0.0, 0.0))
                    {
                        conversion.addend      = referenceC;
                        conversion.addendScale = multiply(
                            beta, scaleC, accumulatorType, accumulatorType, std::nullopt);
                    }

                    conversion.outputScale = outputScale;
                    if(referenceD.type() == ScalarType::Int8)
                        conversion.outputConversion = OutputConversion::SaturatingInt8;
                    referenceEpilogueInto(referenceAccumulator, {.output = referenceD}, conversion);
                }

                if(preparedProblem.epilogueEnabled)
                {
                    EpilogueOutputs epilogueOutputs{
                        .output = hostBufferTensor(hD_gold, To, dLayout, pointerArrayMode),
                        .rawOutput
                        = hostBufferTensor(hBias_gold_epl, Talpha, dLayout, pointerArrayMode),
                    };
                    EpilogueOptions epilogueOptions(hipblaslt::hostnumerics::scalarType(Talpha));
                    epilogueOptions.outputScale
                        = hipblaslt::hostnumerics::scalarValue(scaleDValue, Talpha);
                    epilogueOptions.auxiliaryScale
                        = hipblaslt::hostnumerics::scalarValue(scaleEValue, Talpha);

                    if(arg.amaxD)
                    {
                        epilogueOutputs.amax = hAmaxD_gold[gemmIdx].tensor(
                            hipblaslt::hostnumerics::scalarType(Talpha),
                            Layout::contiguousLastDimensionFastest(Shape{1}));
                        epilogueOptions.accumulateAmax = true;
                    }

                    std::vector<HipHostBuffer>& auxiliaryBuffers = arg.gradient ? hE : hE_gold;
                    if(auxiliaryBuffers.size() > static_cast<size_t>(gemmIdx))
                    {
                        const auto auxiliaryLayout = problem.auxiliary->logicalBatchLayout(
                            HIPBLAS_OP_N, static_cast<size_t>(batchIdx), pointerArrayMode);
                        Tensor auxiliary = hostBufferTensor(
                            auxiliaryBuffers, Taux, auxiliaryLayout, pointerArrayMode);
                        if(arg.gradient)
                            epilogueOptions.auxiliaryInput = auxiliary;
                        else
                            epilogueOutputs.auxiliaryOutput = auxiliary;
                    }

                    const bool applyBias = !arg.gradient && arg.bias_vector;
                    if(applyBias)
                    {
                        const ptrdiff_t biasOffset
                            = arg.bias_stride > 0 ? arg.bias_stride * batchIdx : 0;
                        epilogueOptions.bias
                            = hBias[gemmIdx]
                                  .tensor(hipblaslt::hostnumerics::scalarType(Tbias),
                                          Layout(Shape{static_cast<size_t>(problem.m)},
                                                 {1},
                                                 biasOffset))
                                  .expandDims(1);
                    }

                    switch(arg.activation_type)
                    {
                    case hipblaslt_activation_type::gelu:
                        epilogueOptions.activation = GeluActivation{};
                        break;
                    case hipblaslt_activation_type::relu:
                        epilogueOptions.activation = ReluActivation{};
                        break;
                    case hipblaslt_activation_type::swish:
                        // hipBLASLt's historical SWISH_EXT path implements
                        // SiLU and ignores the activation parameter.
                        epilogueOptions.activation = SiluActivation{};
                        break;
                    case hipblaslt_activation_type::clamp:
                        epilogueOptions.activation
                            = ClampActivation{arg.activation_arg1, arg.activation_arg2};
                        break;
                    case hipblaslt_activation_type::none:
                    case hipblaslt_activation_type::sigmoid:
                        epilogueOptions.activation = IdentityActivation{};
                        break;
                    default:
                        throw std::invalid_argument("Invalid hipBLASLt activation type.");
                    }
                    epilogueOptions.activationApplication
                        = arg.gradient && arg.activation_type != hipblaslt_activation_type::none
                              ? ActivationApplication::Gradient
                              : ActivationApplication::Forward;
                    if(hipblaslt::hostnumerics::scalarType(To) == ScalarType::Int8)
                        epilogueOptions.outputConversion = OutputConversion::SaturatingInt8;
                    referenceEpilogueInto(referenceD, epilogueOutputs, epilogueOptions);

                    if(arg.gradient && arg.bias_vector && batchIdx == problem.batchCount - 1)
                    {
                        const ptrdiff_t biasOffset
                            = arg.bias_stride > 0 ? arg.bias_stride * batchIdx : 0;
                        const size_t biasElements = static_cast<size_t>(
                            bias_vector_length(arg.bias_source, problem.m, problem.n));
                        Tensor biasOutput = hBias_gold[gemmIdx].tensor(
                            hipblaslt::hostnumerics::scalarType(Tbias),
                            Layout(Shape{biasElements}, {1}, biasOffset));
                        const auto reduceBias = [&](const Tensor& input) {
                            referenceSumInto(input, biasOutput, {1}, ScalarType::Float32);
                        };

                        if(arg.bias_source == hipblaslt_bias_source::d)
                            reduceBias(*epilogueOutputs.rawOutput);
                        else if(arg.bias_source == hipblaslt_bias_source::a)
                            reduceBias(referenceA);
                        else if(arg.bias_source == hipblaslt_bias_source::b)
                        {
                            const Layout transposedB(
                                Shape{static_cast<size_t>(preparedProblem.biasElements),
                                      static_cast<size_t>(problem.k)},
                                {referenceB.layout().stride(1), referenceB.layout().stride(0)},
                                referenceB.layout().offset());
                            reduceBias(referenceB.shareStorageWithLayout(transposedB));
                        }
                    }
                }
            }
        }

        if(arg.timing)
        {
            cpu_time_used = get_time_us_no_sync() - cpu_time_used;
        }
    }

    // The CPU reference has read hC, so hD_1 can take a released hC's place instead of adding to
    // the host peak.
    if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
    {
        for(int i = 0; i < problem_count; i++)
        {
            if(hD_1_follows_hC(i))
                hC[i].release();
            hD_1.emplace_back(To, preparedProblems[i].outputCopyElements);
            CHECK_HOST_ALLOCATION(host_allocation_failure(hD_1.back()));
        }
    }
    void* alpha_ptr = nullptr;
    void* beta_ptr  = nullptr;

    if(problem_count > 0)
    {
        if(TiA == HIP_C_32F || TiA == HIP_C_64F)
        {
            if(TiA == HIP_C_32F)
            {
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(firstPreparedProblem.alpha.cf);
                beta_ptr  = (void*)&(firstPreparedProblem.beta.cf);
            }
            else if(TiA == HIP_C_64F)
            {

                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(firstPreparedProblem.alpha.cd);
                beta_ptr  = (void*)&(firstPreparedProblem.beta.cd);
            }
        }
        else
        {
            switch(Tc)
            {
            case HIP_R_32F:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(firstPreparedProblem.alpha.f32);
                beta_ptr  = (void*)&(firstPreparedProblem.beta.f32);
                break;
            case HIP_R_64F:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(firstPreparedProblem.alpha.f64);
                beta_ptr  = (void*)&(firstPreparedProblem.beta.f64);
                break;
            case HIP_R_16F:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(firstPreparedProblem.alpha.f16);
                beta_ptr  = (void*)&(firstPreparedProblem.beta.f16);
                break;
            case HIP_R_32I:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(firstPreparedProblem.alpha.i32);
                beta_ptr  = (void*)&(firstPreparedProblem.beta.i32);
                break;
            default:
                throw std::invalid_argument(
                    "Unsupported coefficient type in hipblasLtMatmul pointer setup.");
            }
        }
    }

    // The checks compare the first launch of each solution. Copy its outputs to the host before a
    // later launch can change them: under c_equal_d each launch reads the previous launch's D as
    // C. dCount is the number of D buffers (batch_count in pointer-array mode).
    auto copyOutputsToHost = [&](uint32_t dCount) {
        // A replicated D of --partitions holds each slice on its own device: bring them to D.
        if(partitioned)
            partitionedRun->gatherOutputs();
        copy_gemm_to_host(stream, dCount, hD_1, dOutput);
        if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            return;

        for(int gemmIdx = 0; gemmIdx < problem_count; ++gemmIdx)
        {
            if(!arg.gradient && arg.use_e)
            {
                CHECK_HIP_ERROR(
                    synchronize(hE[gemmIdx], dE[gemmIdx], 0, 0, 0, 0, 1, false, stream));
            }
            if(arg.amaxD)
            {
                CHECK_HIP_ERROR(
                    synchronize(hAmaxD[gemmIdx], dAmaxD[gemmIdx], 0, 0, 0, 0, 1, false, stream));
            }
            if(arg.gradient && arg.bias_vector)
            {
                CHECK_HIP_ERROR(
                    synchronize(hBias[gemmIdx], dBias[gemmIdx], 0, 0, 0, 0, 1, false, stream));
            }
        }
    };

    const hipblaslt::hostnumerics::MatmulValidationOptions validationOptions{
        .compareAllClose = bool(arg.unit_check),
        .compareNorm     = bool(arg.norm_check),
        .searchAllClose  = bool(arg.allclose_check),
        .computeUlp      = bool(arg.ulp_check),
        .assertNorm      = arg.norm_check_assert,
        // The skip_launch_solution self-test expects the solution it never launched to fail the
        // all-close check, and fails the case itself when any other solution does.
        .assertAllClose = arg.norm_check_assert && arg.skip_launch_solution < 0,
        .computeType    = arg.compute_type,
        .inputTypeA     = hipblaslt::hostnumerics::scalarType(arg.a_type),
        .inputTypeB     = hipblaslt::hostnumerics::scalarType(arg.b_type),
    };

    auto makeValidationCases = [&](const std::vector<
                                   std::optional<roc::hostnumerics::ComparisonTolerance>>&
                                       allCloseTolerances) {
        using hipblaslt::hostnumerics::MatmulValidationCase;
        using roc::hostnumerics::Layout;
        using roc::hostnumerics::Shape;

        auto output = [](const HipHostBuffer& expected,
                         const HipHostBuffer& observed,
                         hipDataType          type,
                         const Layout&        layout) {
            const auto scalar = hipblaslt::hostnumerics::scalarType(type);
            return MatmulValidationCase::TensorPair{expected.tensor(scalar, layout),
                                                    observed.tensor(scalar, layout)};
        };

        std::vector<MatmulValidationCase> validationCases;
        if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
        {
            MatmulValidationCase validationCase;
            validationCase.allCloseTolerance = allCloseTolerances.front();
            validationCase.outputs.reserve(matmulProblems.front().batchCount);
            for(int batch = 0; batch < matmulProblems.front().batchCount; ++batch)
            {
                const auto& matrix = matmulProblems.front().d;
                validationCase.outputs.push_back(
                    output(hD_gold[batch],
                           hD_1[batch],
                           To,
                           Layout(Shape{static_cast<size_t>(matrix.rows()),
                                        static_cast<size_t>(matrix.columns())},
                                  {matrix.layout.stride(0), matrix.layout.stride(1)},
                                  0)));
            }
            validationCases.push_back(std::move(validationCase));
            return validationCases;
        }

        validationCases.reserve(problem_count);
        for(int gemmIdx = 0; gemmIdx < problem_count; ++gemmIdx)
        {
            const auto&          normalizedProblem = matmulProblems[gemmIdx];
            const auto&          preparedProblem   = preparedProblems[gemmIdx];
            MatmulValidationCase validationCase;
            validationCase.allCloseTolerance = allCloseTolerances[gemmIdx];
            validationCase.outputs.push_back(
                output(hD_gold[gemmIdx], hD_1[gemmIdx], To, normalizedProblem.d.layout));
            if(arg.amaxD)
            {
                auto request           = output(hAmaxD_gold[gemmIdx],
                                      hAmaxD[gemmIdx],
                                      Talpha,
                                      Layout::contiguousLastDimensionFastest(Shape{1}));
                validationCase.maximum = MatmulValidationCase::SideOutput{request, request, false};
            }
            if(!arg.gradient && arg.use_e)
            {
                const auto& auxiliary = *normalizedProblem.auxiliary;
                auto        request = output(hE_gold[gemmIdx], hE[gemmIdx], Taux, auxiliary.layout);
                validationCase.auxiliary = MatmulValidationCase::SideOutput{request, request, true};
            }
            if(arg.gradient && arg.bias_vector)
            {
                const auto selected = output(
                    hBias_gold[gemmIdx],
                    hBias[gemmIdx],
                    Tbias,
                    Layout::contiguousLastDimensionFastest(Shape{preparedProblem.biasElements}));
                const size_t biasElements = static_cast<size_t>(
                    bias_vector_length(arg.bias_source, normalizedProblem.m, normalizedProblem.n));
                const auto norm
                    = output(hBias_gold[gemmIdx],
                             hBias[gemmIdx],
                             Tbias,
                             Layout::contiguousLastDimensionFastest(Shape{biasElements}));
                validationCase.bias = MatmulValidationCase::SideOutput{selected, norm, false};
            }
            validationCases.push_back(std::move(validationCase));
        }
        return validationCases;
    };

    auto validateOutputs = [&] {
        const auto allCloseTolerances
            = matmulValidationTolerances(arg, matmulProblems, TiA, TiB, To, Tc);
        const auto validationCases = makeValidationCases(allCloseTolerances);
        auto       summary
            = hipblaslt::hostnumerics::validateMatmulOutputs(validationOptions, validationCases);
        // Failed checks of D count toward hipblaslt-bench --verify_strict; those of E, amaxD and
        // the bias gradient are counted apart and do not.
        for(const auto& failure : summary.outputCheckFailures)
        {
            using Kind   = hipblaslt::hostnumerics::MatmulOutputCheckFailure::Kind;
            using Output = hipblaslt::hostnumerics::MatmulOutputCheckFailure::Output;
            if(failure.output == Output::D)
                hipblaslt_bench_options::verification_failures()++;
            else
                hipblaslt_bench_options::extra_check_failures()++;
            const char*       name = hipblaslt::hostnumerics::outputName(failure.output);
            const hipDataType type = failure.output == Output::D           ? To
                                     : failure.output == Output::Auxiliary ? Taux
                                     : failure.output == Output::Bias      ? Tbias
                                                                           : Talpha;
            if(failure.kind == Kind::Norm)
                hipblaslt_cerr << "norm check failed for " << name << " of gemm " << failure.gemm
                               << ": batch " << failure.batch << " has norm_error " << failure.error
                               << ", at or above the limit of " << failure.limit << std::endl;
            else if(failure.kind == Kind::NormUnavailable)
                hipblaslt_cerr << "norm check of " << name << " of gemm " << failure.gemm
                               << " not done: no norm limit for " << hip_datatype_to_string(type)
                               << ", so " << name << " was not verified" << std::endl;
        }
        if(summary.allCloseFailure)
            hipblaslt_cerr << "Allclose check failed: "
                           << hipblaslt::hostnumerics::formatAllCloseFailure(
                                  *summary.allCloseFailure)
                           << std::endl;
        return summary;
    };

    // Every solution writes the same outputs, so one that leaves an output unwritten would be
    // checked against the previous solution's result. Fill every output buffer, including
    // pointer-array batches and rotating blocks, before each verified launch so that cannot pass.
    const bool verifiesOutputs  = arg.unit_check || arg.norm_check || arg.allclose_check;
    auto       fillWithSentinel = [&](HipDeviceBuffer& buffer, hipDataType type) {
        hipError_t err = fill_sentinel_device(
            buffer.buf(), type, buffer.getNumBytes() / realDataTypeSize(type), stream);
        // Types without a sentinel are still poisoned by all-ones bytes.
        if(err == hipErrorInvalidValue)
            err = hipMemsetAsync(buffer.buf(), 0xFF, buffer.getNumBytes(), stream);
        CHECK_HIP_ERROR(err);
    };
    auto fillOutputsWithSentinel = [&] {
        // When C is D, D holds the C input.
        if((verifiesOutputs || !(ucRows || ucCols)) && !firstProblem.cEqualsD)
            for(auto& d : dOutput)
                fillWithSentinel(d, To);
        // When uniform_check is the only check, an element of D the kernel leaves unwritten keeps
        // its row index, or column index for the column check (see
        // uniform_check_fill_row_index_device). With c_equal_d beta is 0 (else uniform_check is
        // skipped), so C, which is D, is not read. With c_equal_d and a value check, the later C
        // restore replaces this fill and the value check catches unwritten elements.
        else if(ucRows || ucCols)
        {
            const size_t elem = realDataTypeSize(To);
            if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                for(int b = 0; b < arg.batch_count; b++)
                    CHECK_HIP_ERROR(
                        uniform_check_fill_row_index_device(dOutput[b].buf(),
                                                            elem,
                                                            matmulProblems[0].m,
                                                            matmulProblems[0].n,
                                                            matmulProblems[0].d.leadingDimension(),
                                                            0,
                                                            1,
                                                            stream,
                                                            ucCols));
            else
                for(int i = 0; i < problem_count; i++)
                    CHECK_HIP_ERROR(
                        uniform_check_fill_row_index_device(dOutput[i].buf(),
                                                            elem,
                                                            matmulProblems[i].m,
                                                            matmulProblems[i].n,
                                                            matmulProblems[i].d.leadingDimension(),
                                                            matmulProblems[i].d.batchStride(),
                                                            matmulProblems[i].batchCount,
                                                            stream,
                                                            ucCols));
        }
        if(!verifiesOutputs && !arg.bounds_check && !arg.freivalds)
            return;
        // E is an input when the gradient reads it, and the bias vector is an output only as a
        // gradient.
        if(arg.use_e && !arg.gradient)
            for(auto& e : dE)
                fillWithSentinel(e, Taux);
        if(arg.gradient && arg.bias_vector)
            for(auto& bias : dBias)
                fillWithSentinel(bias, Tbias);
        // All ones reads back as NaN (or -1 in int32), which no kernel's amaxD can equal.
        if(arg.amaxD)
            for(auto& amax : dAmaxD)
                CHECK_HIP_ERROR(hipMemsetAsync(amax.buf(), 0xFF, amax.getNumBytes(), stream));
        // The fills are queued on this stream only; hold the other partitions until they ran.
        if(partitionedRun)
            partitionedRun->checkpoint();
    };

    // For the skip_launch_solution self-test: each output besides D that the case checks, and
    // whether validation read the fill back from it.
    auto outputsFilled = [&] {
        std::vector<std::pair<std::string, bool>> filled;
        if(arg.skip_launch_solution < 0)
            return filled;
        const auto holdsNaN = [](const HipHostBuffer& buffer, hipDataType type) {
            return std::isnan(buffer
                                  .tensor(hipblaslt::hostnumerics::scalarType(type),
                                          roc::hostnumerics::Layout::contiguousLastDimensionFastest(
                                              roc::hostnumerics::Shape{1}))
                                  .loadAs<double>({0}, hipblaslt::hostnumerics::castConversion));
        };
        for(int i = 0; i < problem_count; i++)
        {
            if(arg.use_e && !arg.gradient)
                filled.emplace_back("E", holdsNaN(hE[i], Taux));
            if(arg.gradient && arg.bias_vector)
                filled.emplace_back("the bias gradient", holdsNaN(hBias[i], Tbias));
            if(arg.amaxD)
                filled.emplace_back("amaxD", holdsNaN(hAmaxD[i], Talpha));
        }
        return filled;
    };
    // uniform_check: checks on the device that the D of rotation block 0 is uniform in the running
    // direction, and reports a failure on stderr without stopping the run. With uniform summation
    // order on, a failure counts toward --verify_strict.
    std::unique_ptr<HipDeviceBuffer> dUniformResult, dUniformFlags;
    if(ucRows || ucCols)
    {
        // Flags for every (batch, line) pair of the largest D checked in one call; a
        // pointer-array call checks one batch.
        const bool pointerArray = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
        size_t     flagsBytes   = 0;
        for(int i = 0; i < (pointerArray ? 1 : problem_count); i++)
            flagsBytes = std::max(
                flagsBytes,
                uniform_check_flags_bytes(ucCols ? matmulProblems[i].m : matmulProblems[i].n,
                                          pointerArray ? 1 : matmulProblems[i].batchCount));
        dUniformResult
            = std::make_unique<HipDeviceBuffer>(HIP_R_8I, sizeof(UniformCheckDeviceResult));
        dUniformFlags = std::make_unique<HipDeviceBuffer>(HIP_R_8I, flagsBytes);
        CHECK_HIP_ERROR(dUniformResult->memcheck());
        CHECK_HIP_ERROR(dUniformFlags->memcheck());
    }
    // How many solutions the uniform check ran on; a case that checked none skips at the end.
    size_t  ucChecked = 0;
    int32_t ucUso     = 0;
    if(ucRows || ucCols)
        CHECK_HIPBLASLT_ERROR(hipblasLtGetUniformSummationOrder(handle, &ucUso));
    // void, since CHECK_HIP_ERROR returns from it under gtest.
    auto checkUniform = [&](size_t sol, UniformCheckResult& result) {
        if(ucRowOn != ucRows || ucColOn != ucCols)
            result.status = UniformCheckResult::Status::skip;
        if(!ucRows && !ucCols)
            return;
        ++ucChecked;
        auto*        dResult = dUniformResult->as<UniformCheckDeviceResult>();
        void*        flags   = dUniformFlags->buf();
        const size_t elem    = realDataTypeSize(To);
        // uniform_check_inject flips one bit of the last element of line 0 of the first D, in
        // batch 0, for the compare only. It needs that line to have more than one element (M > 1
        // for the row direction, N > 1 for the column one), else the flipped element is the
        // reference.
        auto flipInjected = [&]() -> hipError_t {
            const int64_t row = ucCols ? 0 : matmulProblems[0].m - 1,
                          col = ucCols ? matmulProblems[0].n - 1 : 0;
            unsigned char* p  = static_cast<unsigned char*>(dOutput[0].buf())
                               + (col * matmulProblems[0].d.leadingDimension() + row) * elem;
            unsigned char byte = 0;
            hipError_t    err  = hipMemcpyAsync(&byte, p, 1, hipMemcpyDeviceToHost, stream);
            if(err == hipSuccess)
                err = hipStreamSynchronize(stream);
            byte ^= 1;
            if(err == hipSuccess)
                err = hipMemcpyAsync(p, &byte, 1, hipMemcpyHostToDevice, stream);
            if(err == hipSuccess)
                err = hipStreamSynchronize(stream);
            return err;
        };
        if(arg.uniform_check_inject)
            CHECK_HIP_ERROR(flipInjected());
        // One GEMM of a group at a time, so the first difference names its GEMM.
        const int groups     = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY ? 1 : problem_count;
        int       failedGemm = -1;
        UniformCheckDeviceResult h{};
        for(int i = 0; i < groups; i++)
        {
            CHECK_HIP_ERROR(uniform_check_reset_device(dResult, stream));
            if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                for(int b = 0; b < arg.batch_count; b++)
                    CHECK_HIP_ERROR(uniform_check_device(dOutput[b].buf(),
                                                         elem,
                                                         matmulProblems[0].m,
                                                         matmulProblems[0].n,
                                                         matmulProblems[0].d.leadingDimension(),
                                                         0,
                                                         1,
                                                         ucCols,
                                                         flags,
                                                         dResult,
                                                         stream));
            else
                CHECK_HIP_ERROR(uniform_check_device(dOutput[i].buf(),
                                                     elem,
                                                     matmulProblems[i].m,
                                                     matmulProblems[i].n,
                                                     matmulProblems[i].d.leadingDimension(),
                                                     matmulProblems[i].d.batchStride(),
                                                     matmulProblems[i].batchCount,
                                                     ucCols,
                                                     flags,
                                                     dResult,
                                                     stream));
            UniformCheckDeviceResult g;
            CHECK_HIP_ERROR(hipMemcpyAsync(&g, dResult, sizeof(g), hipMemcpyDeviceToHost, stream));
            CHECK_HIP_ERROR(hipStreamSynchronize(stream));
            if(g.bad && failedGemm < 0)
            {
                failedGemm = i;
                h.first    = g.first;
            }
            h.bad += g.bad;
        }
        if(arg.uniform_check_inject)
            CHECK_HIP_ERROR(flipInjected());
        result = {h.bad ? UniformCheckResult::Status::fail : UniformCheckResult::Status::pass,
                  int64_t(h.bad),
                  h.first_pos()};
        if(h.bad)
        {
            std::ostringstream msg;
            msg << "uniform_check " << (ucCols ? "column" : "row") << " failed for "
                << solution_description(
                       handle, heuristicResult[sol].algo, sol, heuristicResult.size(), true)
                << ": " << h.bad << (ucCols ? " rows" : " columns")
                << " of D are not uniform; the first difference is";
            if(problem_count > 1)
                msg << " in GEMM " << failedGemm;
            msg << " at " << (ucCols ? "column " : "row ") << h.first_pos()
                << (ucCols ? ", row " : ", column ") << h.first_line();
            HIPBLASLT_REPORT_FAILURE(msg.str());
            if(ucUso)
                hipblaslt_bench_options::verification_failures()++;
        }
    };

    bool skippedSolutionChecked = false;

    // Validates the outputs of solution sol and names it after any failure lines.
    auto validateSolutionOutputs = [&](size_t sol) {
        const int64_t failuresBefore = hipblaslt_bench_options::verification_failures();
        const int64_t reportedBefore = hipblaslt_bench_options::reported_failures();
        auto          summary        = validateOutputs();
        skippedSolutionChecked |= check_skip_launch_self_test(arg,
                                                              failuresBefore,
                                                              outputsFilled(),
                                                              handle,
                                                              heuristicResult[sol].algo,
                                                              sol,
                                                              heuristicResult.size());
        if(hipblaslt_bench_options::reported_failures() > reportedBefore)
            hipblaslt_cerr << "the failed checks above are for "
                           << solution_description(handle,
                                                   heuristicResult[sol].algo,
                                                   sol,
                                                   heuristicResult.size(),
                                                   true)
                           << std::endl;
        return summary;
    };

    if(!arg.timing || checkOutputs)
    {
        // Every selected verifier runs on each checked launch, outside benchmark timing.
        DeviceVerificationStatistics freivaldsStatistics;
        const int                    validationIterations = std::max(1, arg.validation_iters);
        const bool resetOutputs = arg.freivalds || arg.bounds_check || validationIterations > 1
                                  || verifiesOutputs || ucRows || ucCols;
        const bool freivaldsCheckE = arg.freivalds && arg.use_e && !arg.gradient;
        const bool checkActivation
            = arg.freivalds && arg.activation_type != hipblaslt_activation_type::none;
        roc::hostnumerics::ActivationFunction activation = roc::hostnumerics::IdentityActivation{};
        if(arg.activation_type == hipblaslt_activation_type::relu)
            activation = roc::hostnumerics::ReluActivation{};
        else if(arg.activation_type == hipblaslt_activation_type::clamp)
            activation
                = roc::hostnumerics::ClampActivation{arg.activation_arg1, arg.activation_arg2};
        auto outputE = [&](int i) {
            const auto& problem = matmulProblems[i];
            return DeviceMatrix{dE[i].buf(),
                                Taux,
                                problem.m,
                                problem.n,
                                problem.auxiliary->leadingDimension(),
                                problem.auxiliary->batchStride()};
        };
        auto scalarScale = [&](const std::vector<HipHostBuffer>& buffers, int i, bool enabled) {
            return enabled ? load_validation_scalar(buffers[i].buf(), Talpha, 0) : 1.0;
        };
        auto exceptionBudget = [&](int i) {
            return roc::hostnumerics::FreivaldsLimits{}.maxRecomputeMultiplyAdds
                   / std::max<size_t>(1, matmulProblems[i].k);
        };
        std::vector<std::vector<roc::hostnumerics::FreivaldsPlan>> freivaldsPlansE(
            freivaldsCheckE ? problem_count : 0);
        std::vector<roc::hostnumerics::FreivaldsCheckOptions> freivaldsOptions(problem_count);
        std::vector<roc::hostnumerics::FreivaldsCheckOptions> freivaldsOptionsE(problem_count);
        // Only prepare numerical plans here; no dense reference output is allocated.
        // Certification and numerical failure reasons come from HostNumerics.
        if(arg.freivalds)
            for(int i = 0; i < problem_count; ++i)
            {
                using namespace roc::hostnumerics;
                const auto& problem         = matmulProblems[i];
                const auto& preparedProblem = preparedProblems[i];
                auto        prepare         = [&](bool auxiliary) {
                    auto& plans = auxiliary ? freivaldsPlansE[i] : freivaldsPlans[i];
                    for(size_t batch = 0; batch < size_t(problem.batchCount); ++batch)
                    {
                        const auto&     a         = freivaldsA[i].at(batch);
                        const auto&     b         = freivaldsB[i].at(batch);
                        auto            operation = makeMatmulOptions(i, a.type(), b.type());
                        EpilogueOptions epilogue(operation.accumulatorType);
                        epilogue.inputScale = hipblaslt::hostnumerics::scalarValue(
                            preparedProblem.alpha, dataTypes.coefficient);
                        const auto beta = hipblaslt::hostnumerics::scalarValue(
                            preparedProblem.beta, dataTypes.coefficient);
                        epilogue.addendScale = multiply(beta,
                                                        Tensor(scalarScale(hScaleC, i, arg.scaleC)),
                                                        operation.accumulatorType,
                                                        operation.accumulatorType,
                                                        std::nullopt);
                        if(beta.item<double>(hipblaslt::hostnumerics::castConversion) != 0)
                            epilogue.addend = freivaldsC[i].at(batch);
                        epilogue.outputScale
                            = Tensor(auxiliary ? scalarScale(hScaleE, i, arg.scaleE)
                                               : scalarScale(hScaleD, i, arg.scaleD));
                        if(arg.bias_vector && !arg.gradient)
                            epilogue.bias = hBias[i].tensor(
                                hipblaslt::hostnumerics::scalarType(Tbias),
                                Layout(Shape{size_t(problem.m), 1},
                                       {1, 1},
                                       ptrdiff_t(batch) * std::max<int64_t>(0, arg.bias_stride)));
                        auto result = prepareFreivalds(
                            a,
                            b,
                            operation,
                            epilogue,
                            hipblaslt::hostnumerics::scalarType(auxiliary ? Taux : To),
                            freivalds_seed(arg),
                            {});
                        if(const auto* failure = std::get_if<FreivaldsPreparationFailure>(&result))
                            throw std::invalid_argument("Freivalds: " + failure->reason);
                        plans.push_back(std::get<FreivaldsPlan>(std::move(result)));
                        // Activation and amax reconstruction still require exact stored integers.
                        if(!checkActivation && !arg.amaxD)
                        {
                            auto& options = auxiliary ? freivaldsOptionsE[i] : freivaldsOptions[i];
                            const auto batchOptions = hipblaslt::client::freivaldsCheckOptions(
                                hipblaslt_get_arch_major(),
                                plans.back(),
                                problem.k,
                                hipblaslt::hostnumerics::scalarType(TiA),
                                hipblaslt::hostnumerics::scalarType(TiB),
                                operation.accumulatorType);
                            options.maximumAbsoluteComputationError
                                = std::max(options.maximumAbsoluteComputationError,
                                           batchOptions.maximumAbsoluteComputationError);
                        }
                    }
                };
                prepare(false);
                if(freivaldsCheckE)
                    prepare(true);
            }
        for(size_t run = 0; run < heuristicResult.size() * validationIterations; run++)
        {
            const size_t sol  = run / validationIterations;
            const int    iter = int(run % validationIterations);
#ifdef GOOGLE_TEST
            SCOPED_TRACE(solution_description(
                             handle, heuristicResult[sol].algo, sol, heuristicResult.size(), false)
                         + (validationIterations > 1 ? ", iteration " + std::to_string(iter) : ""));
#endif
            auto reportFailure = [&](const std::string& what, const std::string& text) {
                const std::string report
                    = what + ", "
                      + solution_description(
                          handle, heuristicResult[sol].algo, sol, heuristicResult.size(), true)
                      + ", iteration " + std::to_string(iter) + " of "
                      + std::to_string(validationIterations) + ":\n" + text;
#ifdef GOOGLE_TEST
                ADD_FAILURE() << report;
#else
                throw std::runtime_error(report);
#endif
            };
            if(placedWorkspace)
            {
                workspacePtr
                    = placedWorkspace->straddle(heuristicResult[sol].workspaceSize, workspace_size);
                workspaceBytes = heuristicResult[sol].workspaceSize;
            }
            if(resetOutputs)
                fillOutputsWithSentinel();
            // Return the workspace to the zeros of a fresh allocation, so that a launch cannot
            // pass on the partial sums an earlier launch left there (a Stream-K fixup that reads
            // too early, for example). Zero rather than poison: kernels may rely on their flags
            // starting at zero.
            if(checkOutputs && workspacePtr && workspace_size)
                CHECK_HIP_ERROR(hipMemsetAsync(workspacePtr, 0, workspace_size, stream));
            if(checkOutputs && firstProblem.cEqualsD)
            {
                if(batchMode
                   == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) // Iterate for batch_count for General Batched GEMM
                {
                    for(int i = 0; i < arg.batch_count; i++)
                    {
                        CHECK_HIP_ERROR(synchronize(dC[i], hC[i], block_count));
                    }
                }
                else
                {
                    for(int i = 0; i < problem_count; i++)
                    {
                        const auto& problem = matmulProblems[i];
                        if(compactHostInputs && arg.bounds_check)
                            CHECK_HIP_ERROR(poison_padding_device({dC[i].buf(),
                                                                   TiC,
                                                                   problem.m,
                                                                   problem.n,
                                                                   problem.c.leadingDimension(),
                                                                   problem.c.batchStride()},
                                                                  problem.batchCount,
                                                                  problem.c.allocationElements,
                                                                  stream));
                        CHECK_HIP_ERROR(copyHostInputToDevice(dC[i], hC[i], problem.c));
                    }
                }
            }
            if(!do_grouped_gemm)
            {
                if(useExtPath && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                {
                    initializeCandidate(0, sol, workspacePtr);
                    runCandidate(0);
                }
                else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
                {
                    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
                    // Added this logic to mimic the rocblas test quick_gemm_batched_bad_arg_f32_r_bad_arg_F
                    // This rocblas test passes alpha, A and B as 0 but beta as non-zero with valid C and D
                    // To mimic this behavior if --sizek is passed as 0 in hipblaslt-bench for
                    // --batch_mode 1, the prepared A and B element counts are zero since A is MxK
                    // and B is KxN. In this case, we pass the pointer arrays A and B as nullptr.
                    // General batched GEMM as nullptr and introduced an explicit check for AddressA and AddressB != 0
                    // in KernelWriterAssembly.py since the dereference of AddressA and AddressB for
                    // General Batched GEMM happens before the alphaNonZero check.
                    void* ptrA = firstPreparedProblem.a.elements ? dda[0] : nullptr;
                    void* ptrB = firstPreparedProblem.b.elements ? ddb[0] : nullptr;
                    EXPECT_HIPBLAS_STATUS(
                        hipblasLtMatmul(handle,
                                        firstRuntimeProblem.matmulDescriptors.front(),
                                        firstRuntimeProblem.alphaPointer,
                                        ptrA,
                                        firstRuntimeProblem.matrixA,
                                        ptrB,
                                        firstRuntimeProblem.matrixB,
                                        &(firstPreparedProblem.beta),
                                        ddc[0],
                                        firstRuntimeProblem.matrixC,
                                        ddd[0],
                                        firstRuntimeProblem.matrixD,
                                        &heuristicResult[sol].algo,
                                        workspacePtr,
                                        workspace_size,
                                        stream),
                        HIPBLAS_STATUS_SUCCESS);
                }
                else if(int64_t(sol) != arg.skip_launch_solution)
                {
                    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
                    EXPECT_HIPBLAS_STATUS(
                        hipblasLtMatmul(handle,
                                        firstRuntimeProblem.matmulDescriptors.front(),
                                        alpha_ptr,
                                        dA[0].buf(),
                                        firstRuntimeProblem.matrixA,
                                        dB[0].buf(),
                                        firstRuntimeProblem.matrixB,
                                        beta_ptr,
                                        dC[0].buf(),
                                        firstRuntimeProblem.matrixC,
                                        dOutput[0].buf(),
                                        firstRuntimeProblem.matrixD,
                                        &heuristicResult[sol].algo,
                                        workspacePtr,
                                        workspace_size,
                                        stream),
                        HIPBLAS_STATUS_SUCCESS);
                }
            }
            else
            {
                //grouped gemm
                if(groupedC)
                {
                    EXPECT_HIPBLAS_STATUS(groupedC->run(0,
                                                        heuristicResult[sol].algo,
                                                        firstRuntimeProblem.alphaPointer,
                                                        &firstPreparedProblem.beta,
                                                        *dWorkspace,
                                                        workspace_size,
                                                        stream),
                                          HIPBLAS_STATUS_SUCCESS);
                }
                else if(arg.use_user_args)
                {
                    groupedGemmVec[0].setMaxWorkspaceBytes(workspace_size);
                    CHECK_HIPBLASLT_ERROR(
                        groupedGemmVec[0].initialize(heuristicResult[sol].algo,
                                                     tuningVec[heuristicTuningIndex[0]],
                                                     workspacePtr));
                    groupedGemmVec[0].getDefaultValueForDeviceUserArguments(userArgs);
                    // Copy them to device memory
                    CHECK_HIP_ERROR(hipMemcpy(d_userArgs,
                                              userArgs,
                                              problem_count * sizeof(hipblaslt_ext::UserArguments),
                                              hipMemcpyHostToDevice));

                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(d_userArgs, stream));
                }
                else
                {
                    groupedGemmVec[0].setMaxWorkspaceBytes(workspace_size);
                    CHECK_HIPBLASLT_ERROR(
                        groupedGemmVec[0].initialize(heuristicResult[sol].algo,
                                                     tuningVec[heuristicTuningIndex[0]],
                                                     workspacePtr,
                                                     false,
                                                     stream));

                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(stream));
                }
            }

            if(iter == arg.validation_inject)
            {
                const auto& problem = matmulProblems[0];
                CHECK_HIP_ERROR(corrupt_element_device({dOutput[0].buf(),
                                                        To,
                                                        problem.m,
                                                        problem.n,
                                                        problem.d.leadingDimension(),
                                                        problem.d.batchStride()},
                                                       problem.batchCount - 1,
                                                       problem.m / 2,
                                                       problem.n / 2,
                                                       stream));
            }

            double hipblaslt_error   = 0.0;
            double hipblaslt_atol    = 1;
            double hipblaslt_rtol    = 1;
            double hipblaslt_max_ulp = 0.0;
            double hipblaslt_avg_ulp = 0.0;

            if(arg.unit_check || arg.norm_check || arg.allclose_check)
            {
                if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
                {
                    copyOutputsToHost(arg.batch_count);
                }
                else
                {
                    copyOutputsToHost(problem_count);
                }
                const auto validation = validateSolutionOutputs(sol);
                if(!validation.passed)
                    reportFailure("reference validation",
                                  "GPU results differ from the CPU reference");
                hipblaslt_error   = validation.relativeFrobeniusError;
                hipblaslt_max_ulp = validation.maximumUlp;
                hipblaslt_avg_ulp = validation.averageUlp;
                if(validationOptions.searchAllClose)
                {
                    hipblaslt_atol = validation.absoluteTolerance;
                    hipblaslt_rtol = validation.relativeTolerance;
                }
            }
            if(iter == 0)
            {
                UniformCheckResult uniform;
                checkUniform(sol, uniform);
            }
            if(arg.freivalds || arg.bounds_check)
            {
                CHECK_HIP_ERROR(hipStreamSynchronize(stream));

                for(int i = 0; i < problem_count; i++)
                {
                    DeviceMatrix     d_dev{dOutput[i].buf(),
                                       To,
                                       matmulProblems[i].m,
                                       matmulProblems[i].n,
                                       matmulProblems[i].d.leadingDimension(),
                                       matmulProblems[i].d.batchStride()};
                    ValidationResult scan;
                    if(arg.bounds_check)
                        scan = scan_padding_device(d_dev,
                                                   matmulProblems[i].batchCount,
                                                   matmulProblems[i].d.allocationElements,
                                                   arg.c_equal_d,
                                                   stream);

                    // With an activation D is not linear in the inputs; it is checked through E.
                    ValidationResult res = arg.freivalds && !checkActivation
                                               ? verify_freivalds_device(d_dev,
                                                                         freivaldsPlans[i],
                                                                         stream,
                                                                         exceptionBudget(i),
                                                                         freivaldsOptions[i])
                                               : ValidationResult{};
                    freivaldsStatistics.checked_elements += res.statistics.checked_elements;
                    freivaldsStatistics.recomputed_elements += res.statistics.recomputed_elements;
                    freivaldsStatistics.readback_bytes += res.statistics.readback_bytes;
                    freivaldsStatistics.used_host_fallback |= res.statistics.used_host_fallback;
                    if(arg.use_e && !arg.gradient)
                    {
                        const auto       e_dev = outputE(i);
                        ValidationResult scanE;
                        if(arg.bounds_check)
                            scanE = scan_padding_device(
                                e_dev,
                                matmulProblems[i].batchCount,
                                (matmulProblems[i].auxiliary
                                     ? matmulProblems[i].auxiliary->allocationElements
                                     : 0),
                                false,
                                stream);
                        ValidationResult resE;
                        if(arg.freivalds)
                            resE = verify_freivalds_device(e_dev,
                                                           freivaldsPlansE[i],
                                                           stream,
                                                           exceptionBudget(i),
                                                           freivaldsOptionsE[i]);
                        freivaldsStatistics.checked_elements += resE.statistics.checked_elements;
                        freivaldsStatistics.recomputed_elements
                            += resE.statistics.recomputed_elements;
                        freivaldsStatistics.readback_bytes += resE.statistics.readback_bytes;
                        freivaldsStatistics.used_host_fallback
                            |= resE.statistics.used_host_fallback;
                        if(!scanE.passed || !resE.passed)
                            reportFailure("E validation", scanE.message + resE.message);
                        else if(checkActivation)
                        {
                            res = verify_activation_device(d_dev,
                                                           e_dev,
                                                           matmulProblems[i].batchCount,
                                                           scalarScale(hScaleD, i, arg.scaleD),
                                                           scalarScale(hScaleE, i, arg.scaleE),
                                                           activation,
                                                           stream,
                                                           nullptr);
                        }
                    }
                    if(arg.freivalds && arg.amaxD && scan.passed && res.passed)
                    {
                        double want = 0;
                        if(checkActivation)
                            verify_activation_device(d_dev,
                                                     outputE(i),
                                                     matmulProblems[i].batchCount,
                                                     scalarScale(hScaleD, i, arg.scaleD),
                                                     scalarScale(hScaleE, i, arg.scaleE),
                                                     activation,
                                                     stream,
                                                     &want);
                        else
                            want = recover_amax_device(d_dev,
                                                       matmulProblems[i].batchCount,
                                                       scalarScale(hScaleD, i, arg.scaleD),
                                                       stream);
                        double got = 0;
                        CHECK_HIP_ERROR(
                            synchronize(hAmaxD[i], dAmaxD[i], 0, 0, 0, 0, 1, false, stream));
                        got = load_validation_scalar(hAmaxD[i].buf(), Talpha, 0);
                        if(std::isnan(want))
                            reportFailure("freivalds amaxD",
                                          "amaxD cannot be checked: the verified D or E holds "
                                          "values outside the range its type stores exactly, "
                                          "or is scaled by 0\n");
                        else if(!(got == want))
                            reportFailure("freivalds amaxD",
                                          "amaxD holds " + std::to_string(got)
                                              + ", the verified D gives " + std::to_string(want)
                                              + "\n");
                    }
                    if(arg.freivalds && arg.gradient && arg.bias_vector)
                    {
                        using namespace roc::hostnumerics;
                        const auto biasType = hipblaslt::hostnumerics::scalarType(Tbias);
                        auto       hb       = Tensor::allocateUninitialized(
                            biasType, Shape{preparedProblems[i].biasElements});
                        const auto storage = hb.rawEncodedBackingStorage();
                        CHECK_HIP_ERROR(hipMemcpy(
                            storage.data(), dBias[i].buf(), storage.size(), hipMemcpyDeviceToHost));
                        const char source = arg.bias_source == hipblaslt_bias_source::a ? 'a' : 'b';
                        ValidationResult grad   = verify_bias_gradient(
                            source == 'a' ? freivaldsA[i].at(0) : freivaldsB[i].at(0),
                            source,
                            hipblaslt::hostnumerics::scalarType(Tc),
                            hb.shareStorageWithLayout(
                                Layout(Shape{size_t(source == 'a' ? matmulProblems[i].m
                                                                  : matmulProblems[i].n)},
                                       {1},
                                       0)));
                        if(!grad.passed)
                            reportFailure("freivalds bias gradient", grad.message);
                    }
                    if(!scan.passed || !res.passed)
                    {
                        std::vector<DeviceBufferRange> buffers
                            = {{"A",
                                dA[i].buf(),
                                matmulProblems[i].a.allocationElements * realDataTypeSize(TiA)},
                               {"B",
                                dB[i].buf(),
                                matmulProblems[i].b.allocationElements * realDataTypeSize(TiB)},
                               {"C",
                                dC[i].buf(),
                                matmulProblems[i].c.allocationElements * realDataTypeSize(TiC)},
                               {"D",
                                dOutput[i].buf(),
                                matmulProblems[i].d.allocationElements * realDataTypeSize(To)},
                               {"workspace", workspacePtr, workspaceBytes}};
                        if(arg.bias_vector)
                            buffers.push_back(
                                {"bias",
                                 dBias[i].buf(),
                                 preparedProblems[i].biasElements * realDataTypeSize(Tbias)});
                        if(arg.scaleAlpha_vector)
                            buffers.push_back({"scaleAlpha_vector",
                                               dScaleAlphaVec[i].buf(),
                                               preparedProblems[i].scaleAlphaElements
                                                   * realDataTypeSize(Talpha)});
                        // MX scales are one byte each, and either can be placed.
                        if(isBlockScaling(arg.scaleA))
                            buffers.push_back({"scale_a",
                                               dScaleA[i].buf(),
                                               preparedProblems[i].a.scaleElements
                                                   * matmulProblems[i].batchCount});
                        if(isBlockScaling(arg.scaleB))
                            buffers.push_back({"scale_b",
                                               dScaleB[i].buf(),
                                               preparedProblems[i].b.scaleElements
                                                   * matmulProblems[i].batchCount});
                        reportFailure("output validation",
                                      scan.message + res.message
                                          + describe_device_buffers(buffers));
                    }
                }

                // A write that missed a placed operand by exactly 4 GiB lands in its poison.
                const PlacedRegion* placed = placedWorkspace.get();
                for(auto* v : {&dA, &dB, &dC, &dD, &dBias, &dScaleAlphaVec, &dScaleA, &dScaleB})
                    if(!placed && !v->empty() && (*v)[0].placement())
                        placed = (*v)[0].placement();
                // A placement that silently fell back to a normal allocation would pass while
                // testing nothing.
                const bool straddles = placed
                                       && (placed != placedWorkspace.get() || workspaceBytes <= 256
                                           || placed->crosses(workspacePtr, workspaceBytes));
                if(*arg.placement && !straddles)
                {
                    const std::string report
                        = std::string("placement: ") + arg.placement
                          + " was to cross a 4 GiB boundary but "
                          + (placed ? "this solution's range does not" : "no buffer was placed");
                    reportFailure("placement", report);
                }
                if(placed)
                {
                    ValidationResult poison = placed->verify_poison(arg.placement, stream);
                    if(!poison.passed)
                        reportFailure("placement", poison.message);
                    CHECK_HIP_ERROR(placed->fill_poison(stream));
                }
            }
        }

        if(arg.freivalds)
            hipblaslt_cout << "Freivalds: checked_launches="
                           << heuristicResult.size() * validationIterations
                           << ", checked_elements=" << freivaldsStatistics.checked_elements
                           << ", readback_bytes=" << freivaldsStatistics.readback_bytes
                           << ", recomputed_elements=" << freivaldsStatistics.recomputed_elements
                           << ", full_output_fallback=" << freivaldsStatistics.used_host_fallback
                           << std::endl;
        if(arg.bounds_check)
            hipblaslt_cout << "Bounds check: checked_launches="
                           << heuristicResult.size() * validationIterations << std::endl;
    }
    if(arg.timing)
    {
        // Get device information
        hipDeviceProp_t deviceProps;
        CHECK_HIP_ERROR(hipGetDeviceProperties(&deviceProps, 0));
        int32_t gpu_block3 = hipblaslt_bench::flush_icache_grid(deviceProps);

        // What the Winner line reports about a candidate, recorded when it is measured.
        struct CandidateReport
        {
            double      flops = 0.0;
            std::string s_name;
            std::string k_name;
            double      norm    = 0.0;
            double      atol    = 0.0;
            double      rtol    = 0.0;
            double      max_ulp = 0.0;
            double      avg_ulp = 0.0;

            UniformCheckResult uniform;
        };
        std::vector<CandidateReport> reports(heuristicResult.size());
        int                          number_cold_calls
            = ((arg.unit_check || arg.norm_check || arg.allclose_check) && arg.cold_iters == 0)
                  ? 1
                  : arg.cold_iters;
        // Adaptive timing ignores --cold_iters/--iters: warmup and batch are sized
        // inside run_measurement. Keep one cold call only when a result copy or the
        // skip-slow screen needs it.
        if(arg.adaptive)
            number_cold_calls = (arg.unit_check || arg.norm_check || arg.allclose_check
                                 || arg.skip_slow_solution_ratio != 0.0f)
                                    ? 1
                                    : 0;
        int number_hot_calls = arg.iters;

        // Adaptive timing configuration shared by every solution measured below.
        // Adaptive timing is gated on --adaptive; the per-knob settings apply only then.
        hipblaslt_bench::TimingConfig timingCfg;
        timingCfg.iters         = number_hot_calls;
        timingCfg.use_gpu_timer = arg.use_gpu_timer;
        timingCfg.adaptive      = arg.adaptive;
        if(arg.adaptive)
        {
            timingCfg.warmup_time         = arg.warmup_time;
            timingCfg.sample_time         = arg.sample_time;
            timingCfg.measure_time        = arg.measure_time;
            timingCfg.max_measure_time    = arg.max_measure_time;
            timingCfg.min_iters           = arg.min_iters;
            timingCfg.max_iters           = arg.max_iters;
            timingCfg.noise_threshold     = arg.noise_threshold;
            timingCfg.stability_threshold = arg.stability_threshold;
            timingCfg.stability_window    = arg.stability_window;
            timingCfg.stability_interval  = arg.stability_interval;
        }
        if(arg.adaptive)
        {
            if(const auto err = hipblaslt_bench::validate_adaptive_config(timingCfg); !err.empty())
            {
                hipblaslt_cerr << "error: invalid adaptive timing config: " << err << std::endl;
                return;
            }
        }

        // Stop the sample loop if a launch hits a gtest fatal failure.
        auto timingAbort = []() -> bool {
#ifdef GOOGLE_TEST
            return ::testing::Test::HasFatalFailure();
#else
            return false;
#endif
        };

        const bool flushCalibrated
            = !arg.flush
              || hipblaslt_bench::flush_cost_us<ClientBenchmarkHooks>(arg.use_gpu_timer,
                                                                      deviceProps,
                                                                      event_gpu_time_start,
                                                                      event_gpu_time_end,
                                                                      stream,
                                                                      timingCfg.flush_us);

        hipblaslt_bench::SearchConfig searchCfg;
        searchCfg.cold_calls      = number_cold_calls;
        searchCfg.skip_slow_ratio = arg.skip_slow_solution_ratio;
        searchCfg.flush_grid      = gpu_block3;

        std::shared_ptr<EfficiencyMonitor>        perf_monitor;
        std::optional<hipblaslt_cotenant::Scoped> cotenant;

        // Cotenant startup (stream sync, launch, residency wait) stays before the timed region.
        auto startCotenant = [&]() {
            cotenant.emplace(hipblaslt_bench_options::cotenant_cus(),
                             hipblaslt_bench_options::cotenant_max_occupancy(),
                             stream);
        };

        // Every path prepares a candidate with this first.
        auto prepareCandidate = [&](size_t sol) {
            if(placedWorkspace)
                workspacePtr
                    = placedWorkspace->straddle(heuristicResult[sol].workspaceSize, workspace_size);
            if(verifiesOutputs || ucRows || ucCols)
                fillOutputsWithSentinel();
            if((arg.unit_check || arg.norm_check || arg.allclose_check) && firstProblem.cEqualsD)
            {
                if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
                {
                    for(int i = 0; i < arg.batch_count; i++)
                    {
                        CHECK_HIP_ERROR(synchronize(dC[i], hC[i], block_count));
                    }
                }
                else
                {
                    for(int i = 0; i < problem_count; i++)
                    {
                        const auto& problem = matmulProblems[i];
                        if(compactHostInputs && arg.bounds_check)
                            CHECK_HIP_ERROR(poison_padding_device({dC[i].buf(),
                                                                   TiC,
                                                                   problem.m,
                                                                   problem.n,
                                                                   problem.c.leadingDimension(),
                                                                   problem.c.batchStride()},
                                                                  problem.batchCount,
                                                                  problem.c.allocationElements,
                                                                  stream));
                        CHECK_HIP_ERROR(copyHostInputToDevice(dC[i], hC[i], problem.c));
                    }
                }
            }
            perf_monitor = EfficiencyMonitor::create();
        };
        auto skipped = [&](size_t sol, double warm_time, double best_warm_time) {
            hipblaslt_cout << std::setprecision(2) << "Skip solution: " << sol
                           << " (best warm-up = " << best_warm_time / number_cold_calls
                           << " us , warm-up = " << warm_time / number_cold_calls
                           << " us, skip ratio = " << arg.skip_slow_solution_ratio << ")"
                           << std::endl;
            cotenant.reset();
        };
        auto measuring = [&](size_t) {
            assert(perf_monitor);
            perf_monitor->start();
        };
        // --post_bench_verify_iters: each launch path sets relaunch to one launch of rotation
        // block 0, which writes the D that the first cold launch copied to hD_1.
        std::function<void(size_t)>  relaunch;
        std::vector<HipDeviceBuffer> dD_reference;
        const int                    d_copies
            = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY ? arg.batch_count : problem_count;
        const int    post_iters          = hipblaslt_bench_options::post_bench_verify_iters();
        const size_t reference_elem_size = post_iters > 0 ? realDataTypeSize(To) : 0;
        auto elementsOf = [&](int c) { return hD_1[c].getNumBytes() / reference_elem_size; };
        std::unique_ptr<HipDeviceBuffer> dRelaunchSlots;
        if(post_iters > 0)
        {
            // Allocate the reference copy of D and the per-relaunch slots before the search, so
            // that a problem that is too big for the extra memory stops here with a message.
            size_t reference_bytes = 0;
            for(int c = 0; c < d_copies; c++)
                reference_bytes += hD_1[c].getNumBytes();
            const size_t slot_bytes = size_t(post_iters) * sizeof(RelaunchSlot);
            for(int c = 0; c < d_copies; c++)
                dD_reference.emplace_back(To, elementsOf(c));
            dRelaunchSlots        = std::make_unique<HipDeviceBuffer>(HIP_R_8I, slot_bytes);
            hipError_t allocation = dRelaunchSlots->memcheck();
            for(int c = 0; allocation == hipSuccess && c < d_copies; c++)
                allocation = dD_reference[c].memcheck();
            if(allocation != hipSuccess)
                hipblaslt_cerr << "--post_bench_verify_iters needs " << reference_bytes + slot_bytes
                               << " bytes of device memory for the reference copy of D and the "
                                  "per-relaunch results, and the allocation failed"
                               << std::endl;
            CHECK_DEVICE_ALLOCATION(allocation);
        }
        // Where element e of D copy c sits: copy c is gemm c, or batch c in pointer-array mode.
        auto describeElement = [&](int c, uint64_t e) {
            const bool    pointer_array = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
            const int     gemm          = pointer_array ? 0 : c;
            const int64_t stride        = pointer_array ? 0 : matmulProblems[gemm].d.batchStride();
            const int64_t ld            = matmulProblems[gemm].d.leadingDimension();
            const int64_t batch         = pointer_array ? c : (stride ? int64_t(e) / stride : 0);
            const int64_t within        = int64_t(e) - (pointer_array ? 0 : batch * stride);
            return "gemm " + std::to_string(gemm) + ", batch " + std::to_string(batch) + ", row "
                   + std::to_string(within % ld) + ", column " + std::to_string(within / ld);
        };
        // An element's bytes in hex, most significant byte first (little-endian), followed by its
        // decoded value when the type can be decoded and the value isn't NaN. The raw bytes are
        // what the compare kernel compared, so two NaNs with different bits stay distinguishable.
        auto describeValue = [&](const void* element) {
            std::ostringstream out;
            out << "0x" << std::hex << std::setfill('0');
            for(size_t i = reference_elem_size; i-- > 0;)
                out << std::setw(2) << int(static_cast<const unsigned char*>(element)[i]);
            double decoded = std::numeric_limits<double>::quiet_NaN();
            try
            {
                decoded = load_validation_scalar(element, To, 0);
            }
            catch(const std::exception&)
            {
            }
            if(!std::isnan(decoded))
                out << " (" << std::dec << std::setprecision(9) << decoded << ")";
            return out.str();
        };
        // Relaunches solution sol back to back, comparing each D bit for bit with hD_1 on the
        // device, and copies the per-relaunch results to the host once at the end.
        auto verifyRelaunches
            =
                [&](size_t sol, bool first_launch_failed) {
                    const int relaunches = post_iters;
                    for(int c = 0; c < d_copies; c++)
                        CHECK_HIP_ERROR(hipMemcpyAsync(dD_reference[c].buf(),
                                                       hD_1[c].buf(),
                                                       hD_1[c].getNumBytes(),
                                                       hipMemcpyHostToDevice,
                                                       stream));

                    RelaunchSlot* dSlots = dRelaunchSlots->as<RelaunchSlot>();
                    CHECK_HIP_ERROR(relaunch_slots_reset_device(dSlots, relaunches, stream));
                    for(int k = 0; k < relaunches; k++)
                    {
                        relaunch(sol);
                        uint64_t offset = 0;
                        for(int c = 0; c < d_copies; c++)
                        {
                            CHECK_HIP_ERROR(relaunch_compare_device(dOutput[c].buf(),
                                                                    dD_reference[c].buf(),
                                                                    elementsOf(c),
                                                                    reference_elem_size,
                                                                    offset,
                                                                    dSlots + k,
                                                                    stream));
                            CHECK_HIP_ERROR(relaunch_capture_first_device(dOutput[c].buf(),
                                                                          elementsOf(c),
                                                                          reference_elem_size,
                                                                          offset,
                                                                          dSlots + k,
                                                                          stream));
                            offset += elementsOf(c);
                        }
                    }
                    std::vector<RelaunchSlot> hSlots(relaunches);
                    CHECK_HIP_ERROR(hipMemcpyAsync(hSlots.data(),
                                                   dSlots,
                                                   relaunches * sizeof(RelaunchSlot),
                                                   hipMemcpyDeviceToHost,
                                                   stream));
                    CHECK_HIP_ERROR(hipStreamSynchronize(stream));

                    int differing = 0;
                    int first     = -1;
                    for(int k = 0; k < relaunches; k++)
                    {
                        if(hSlots[k].count == 0)
                            continue;
                        differing++;
                        if(first < 0)
                            first = k;
                    }
                    if(!differing)
                    {
                        if(first_launch_failed)
                            hipblaslt_cerr
                                << "post_bench_verify_iters: all " << relaunches
                                << " relaunches matched the first launch, which already failed "
                                   "the checks above, so a match doesn't mean the result is right"
                                << std::endl;
                        return;
                    }

                    const RelaunchSlot& slot = hSlots[first];
                    int                 c    = 0;
                    uint64_t            e    = slot.first;
                    while(c + 1 < d_copies && e >= elementsOf(c))
                        e -= elementsOf(c++);
                    hipblaslt_bench_options::verification_failures()++;
                    hipblaslt_cerr
                        << "post_bench_verify_iters failed for "
                        << solution_description(
                               handle, heuristicResult[sol].algo, sol, heuristicResult.size(), true)
                        << ": " << differing << " of " << relaunches
                        << " relaunches gave a different D than the first launch"
                        << (first_launch_failed ? " (which already failed the checks above)" : "")
                        << ". In relaunch " << first + 1 << ", " << slot.count
                        << " elements of D differ; the first is " << describeElement(c, e) << ": "
                        << describeValue(slot.bits) << " instead of "
                        << describeValue(hD_1[c].as<char>() + e * reference_elem_size) << std::endl;
                };
        auto measured = [&](size_t sol, hipblaslt_bench::TimingResult& timing) {
            // hipblaslt-bench stops a single GEMM's cotenant before the efficiency
            // monitor and a grouped GEMM's after it; keep both orders.
            if(!do_grouped_gemm)
                cotenant.reset();
            gpu_time_used = timing.median_us;
            perf_monitor->stop();
            cotenant.reset();

            double flops = 0;
            for(int gemmIdx = 0; gemmIdx < problem_count; gemmIdx++)
            {
                const auto& problem = matmulProblems[gemmIdx];
                flops += gemm_gflop_count(problem.m, problem.n, problem.k, Talpha);
                switch(arg.activation_type)
                {
                case hipblaslt_activation_type::relu:
                    flops += relu_gflop_count(problem.m, problem.n, Talpha);
                    break;
                case hipblaslt_activation_type::gelu:
                    flops += gelu_gflop_count(problem.m, problem.n, Talpha);
                    break;
                case hipblaslt_activation_type::swish:
                    flops += silu_gflop_count(problem.m, problem.n, Talpha);
                    break;
                case hipblaslt_activation_type::clamp:
                    flops += clamp_gflop_count(problem.m, problem.n, Talpha);
                    break;
                case hipblaslt_activation_type::sigmoid:
                    flops += sigmoid_gflop_count(problem.m, problem.n, Talpha);
                    break;
                default:
                    break;
                }
            }

            double hipblaslt_error     = 0.0;
            double hipblaslt_atol      = 1;
            double hipblaslt_rtol      = 1;
            double hipblaslt_max_ulp   = 0.0;
            double hipblaslt_avg_ulp   = 0.0;
            bool   first_launch_failed = false;
            if(arg.unit_check || arg.norm_check || arg.allclose_check)
            {
                if(arg.dump_matrix)
                {
                    for(int batchId = 0; batchId < firstProblem.batchCount; batchId++)
                    {
                        hipblasltDispatchValuesToFile(
                            HIPBLAS_OP_N,
                            To,
                            firstProblem.m,
                            firstProblem.n,
                            firstProblem.d.leadingDimension(),
                            hD_1[0].as<char>()
                                + batchId * firstProblem.d.batchStride() * realDataTypeSize(To),
                            "batch_" + std::to_string(batchId) + "_D_output.txt");
                        hipblasltDispatchValuesToFile(
                            HIPBLAS_OP_N,
                            To,
                            firstProblem.m,
                            firstProblem.n,
                            firstProblem.d.leadingDimension(),
                            hD_gold[0].as<char>()
                                + batchId * firstProblem.d.batchStride() * realDataTypeSize(To),
                            "batch_" + std::to_string(batchId) + "_D_Gold_output.txt");
                    }
                }
                const int64_t failures_before = hipblaslt_bench_options::verification_failures();
                const auto    validation      = validateSolutionOutputs(sol);
                CHECK_SUCCESS(validation.passed);
                hipblaslt_error   = validation.relativeFrobeniusError;
                hipblaslt_max_ulp = validation.maximumUlp;
                hipblaslt_avg_ulp = validation.averageUlp;
                if(validationOptions.searchAllClose)
                {
                    hipblaslt_atol = validation.absoluteTolerance;
                    hipblaslt_rtol = validation.relativeTolerance;
                }
                first_launch_failed
                    = hipblaslt_bench_options::verification_failures() > failures_before;
            }
            UniformCheckResult uniform;
            checkUniform(sol, uniform);
            if(post_iters > 0 && relaunch)
                verifyRelaunches(sol, first_launch_failed);
            else if(post_iters > 0)
            {
                // A launch path without a relaunch hook must not look verified.
                hipblaslt_bench_options::verification_failures()++;
                hipblaslt_cerr << "post_bench_verify_iters is not supported for this launch path, "
                                  "so the relaunches of solution "
                               << sol << " were not checked" << std::endl;
            }

#define argument_param                                                                            \
    e_transA, e_transB, e_grouped_gemm, e_batch_count, e_M, e_N, e_K, e_alpha, e_lda, e_stride_a, \
        e_beta, e_ldb, e_stride_b, e_ldc, e_stride_c, e_ldd, e_stride_d, e_a_type, e_b_type,      \
        e_c_type, e_d_type, e_compute_type, e_scaleA, e_scaleB, e_scaleC, e_scaleD, e_amaxD,      \
        e_swizzle_a, e_swizzle_b, e_activation_type, e_bias_vector, e_bias_type, e_aux_type

            const char* tuningEnv     = getenv("HIPBLASLT_TUNING_FILE");
            int32_t     solutionIndex = ((tuningEnv && heuristicResult.size() == 1)
                                     || (arg.print_solution_found && arg.print_kernel_info))
                                            ? hipblaslt_ext::getIndexFromAlgo(heuristicResult[sol].algo)
                                            : -1;
            uint64_t    solutionUid   = 0;
            std::string solutionName  = "";
            std::string kernelName    = "";
            std::string archName      = "";
            std::string cuNum         = "";

            // The tuning file has no grouped GEMM key, so a grouped winner would
            // be read back as a single GEMM of the same shape.
            if(tuningEnv && !do_grouped_gemm && heuristicResult.size() == 1)
            {
                archName = deviceProps.gcnArchName;
                cuNum    = std::to_string(deviceProps.multiProcessorCount);
            }

            if(arg.print_solution_found || tuningEnv)
            {
                // A tuning run records the winner's kernel name, which comes
                // from best_k_name below.
                if(arg.print_kernel_info || tuningEnv)
                {
                    if(arg.use_ext && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                    {
                        if(!do_grouped_gemm)
                        {
                            solutionName = gemmVec[0].getSolutionName();
                            kernelName   = gemmVec[0].getKernelName();
                        }
                        else
                        {
                            solutionName = groupedGemmVec[0].getSolutionName();
                            kernelName   = groupedGemmVec[0].getKernelName();
                        }

                        // The ext accessor joins every kernel the solution
                        // launches with "; ". Replay compares against the main
                        // kernel's name alone, which the algo accessor returns.
                        if(tuningEnv)
                            kernelName = hipblaslt_ext::getKernelNameFromAlgo(
                                handle, heuristicResult[sol].algo);
                    }
                    else
                    {
                        solutionName = hipblaslt_ext::getSolutionNameFromAlgo(
                            handle, heuristicResult[sol].algo);
                        kernelName = hipblaslt_ext::getKernelNameFromAlgo(
                            handle, heuristicResult[sol].algo);
                    }
                    solutionUid = hipblaslt_ext::getUidFromAlgo(
                        handle, heuristicResult[sol].algo);
                }
                ArgumentModel<argument_param>{}.log_args(
                    Talpha,
                    hipblaslt_cout,
                    sol,
                    solutionIndex,
                    solutionUid,
                    solutionName,
                    kernelName,
                    archName,
                    cuNum,
                    arg,
                    (uint32_t)tuningVec[heuristicTuningIndex[sol]].getSplitK(),
                    (uint32_t)tuningVec[heuristicTuningIndex[sol]].getWgm(),
                    gpu_time_used,
                    flops,
                    gpu_mem_gbytes,
                    cpu_time_used,
                    hipblaslt_error,
                    hipblaslt_atol,
                    hipblaslt_rtol,
                    hipblaslt_max_ulp,
                    hipblaslt_avg_ulp,
                    timing,
                    uniform);
            }

            reports[sol] = {flops,
                            solutionName,
                            kernelName,
                            hipblaslt_error,
                            hipblaslt_atol,
                            hipblaslt_rtol,
                            hipblaslt_max_ulp,
                            hipblaslt_avg_ulp,
                            uniform};
        };

        // Every path reports its candidates through these.
        const auto reporting
            = hipblaslt_bench::search_callbacks().skipped(skipped).measuring(measuring).measured(
                measured);

        // A calibration that failed has already failed the test or exited, through
        // ClientBenchmarkHooks; without it nothing can be timed.
        hipblaslt_bench::SearchResult search;
        if(!flushCalibrated)
            search.aborted = true;
        else if(!do_grouped_gemm)
        {
            searchCfg.flush = arg.flush;
            if(useExtPath && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                relaunch = [&](size_t) { runCandidate(0); };
                search   = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            for(int32_t b = 0; b < block_count; b++)
                                initializeCandidate(b, sol, workspacePtr);
                            startCotenant();
                        })
                        .cold([&](size_t, int32_t i) {
                            runCandidate(i % block_count);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(problem_count);
                        })
                        .launch([&](size_t, int64_t i) {
                            int b = static_cast<int>(i % block_count);
                            runCandidate(b);
                            if(partitioned && searchCfg.flush)
                                partitionedRun->flushOthers(searchCfg.flush_grid);
                        }),
                    timingAbort);
            }
            else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
            {
                // One launch of candidate sol on rotation block i % block_count, cold or timed.
                auto launchBatched = [&](size_t sol, int64_t i) {
                    int   b          = static_cast<int>(i % block_count);
                    auto& ptr_matmul = firstRuntimeProblem.matmulDescriptors[b];
                    auto  ptr_alpha  = useDeviceAlpha ? rotatingBlockAddress(dScaleAlphaVec[0], b)
                                                      : firstRuntimeProblem.alphaPointer;
                    // Empty prepared A and B buffers must pass null pointer arrays when K is zero.
                    void* ptrA = firstPreparedProblem.a.elements ? dda[b] : nullptr;
                    void* ptrB = firstPreparedProblem.b.elements ? ddb[b] : nullptr;
                    return hipblasLtMatmul(handle,
                                           ptr_matmul,
                                           ptr_alpha,
                                           ptrA,
                                           firstRuntimeProblem.matrixA,
                                           ptrB,
                                           firstRuntimeProblem.matrixB,
                                           &(firstPreparedProblem.beta),
                                           ddc[b],
                                           firstRuntimeProblem.matrixC,
                                           ddd[b],
                                           firstRuntimeProblem.matrixD,
                                           &heuristicResult[sol].algo,
                                           workspacePtr,
                                           workspace_size,
                                           stream);
                };
                relaunch = [&](size_t sol) {
                    EXPECT_HIPBLAS_STATUS(launchBatched(sol, 0), HIPBLAS_STATUS_SUCCESS);
                };
                search = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            startCotenant();
                        })
                        .cold([&](size_t sol, int32_t i) {
                            EXPECT_HIPBLAS_STATUS(launchBatched(sol, i), HIPBLAS_STATUS_SUCCESS);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(arg.batch_count);
                        })
                        .launch([&](size_t sol, int64_t i) {
                            EXPECT_HIPBLAS_STATUS(launchBatched(sol, i), HIPBLAS_STATUS_SUCCESS);
                        }),
                    timingAbort);
            }
            else
            {
                // One launch of candidate sol on rotation block i % block_count, cold or timed.
                auto launchMatmul = [&](size_t sol, int64_t i) {
                    if(int64_t(sol) == arg.skip_launch_solution)
                        return HIPBLAS_STATUS_SUCCESS;
                    int   b          = static_cast<int>(i % block_count);
                    auto& ptr_matmul = firstRuntimeProblem.matmulDescriptors[b];
                    return hipblasLtMatmul(handle,
                                           ptr_matmul,
                                           useDeviceAlpha
                                               ? rotatingBlockAddress(dScaleAlphaVec[0], b)
                                               : firstRuntimeProblem.alphaPointer,
                                           rotatingBlockAddress(dA[0], b),
                                           firstRuntimeProblem.matrixA,
                                           rotatingBlockAddress(dB[0], b),
                                           firstRuntimeProblem.matrixB,
                                           beta_ptr,
                                           rotatingBlockAddress(dC[0], b),
                                           firstRuntimeProblem.matrixC,
                                           rotatingBlockAddress(dOutput[0], b),
                                           firstRuntimeProblem.matrixD,
                                           &heuristicResult[sol].algo,
                                           workspacePtr,
                                           workspace_size,
                                           stream);
                };
                relaunch = [&](size_t sol) {
                    EXPECT_HIPBLAS_STATUS(launchMatmul(sol, 0), HIPBLAS_STATUS_SUCCESS);
                };
                search = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            startCotenant();
                        })
                        .cold([&](size_t sol, int32_t i) {
                            EXPECT_HIPBLAS_STATUS(launchMatmul(sol, i), HIPBLAS_STATUS_SUCCESS);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(problem_count);
                        })
                        .launch([&](size_t sol, int64_t i) {
                            EXPECT_HIPBLAS_STATUS(launchMatmul(sol, i), HIPBLAS_STATUS_SUCCESS);
                        }),
                    timingAbort);
            }
        }
        else
        {
            // Grouped GEMM launches are timed back to back, with no flush between them.
            searchCfg.flush = false;
            if(groupedC)
            {
                auto runBlock = [&](size_t sol, int b) {
                    EXPECT_HIPBLAS_STATUS(groupedC->run(b,
                                                        heuristicResult[sol].algo,
                                                        firstRuntimeProblem.alphaPointer,
                                                        &firstPreparedProblem.beta,
                                                        static_cast<unsigned char*>(workspacePtr)
                                                            + b * workspace_size,
                                                        workspace_size,
                                                        stream),
                                          HIPBLAS_STATUS_SUCCESS);
                };
                relaunch = [&](size_t sol) { runBlock(sol, 0); };
                search   = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            // A descriptor sets up its launch on its first hipblasLtMatmul.
                            // Block 0's first run is the first cold call, which the
                            // result check reads.
                            for(int32_t b = 1; b < block_count; b++)
                                runBlock(sol, b);
                            startCotenant();
                        })
                        .cold([&](size_t sol, int32_t i) {
                            runBlock(sol, i % block_count);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(problem_count);
                        })
                        .launch([&](size_t sol, int64_t i) {
                            runBlock(sol, static_cast<int>(i % block_count));
                        }),
                    timingAbort);
            }
            else if(arg.use_user_args)
            {
                std::vector<unsigned char*> d_userArgsVec(block_count);
                relaunch = [&](size_t) {
                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(d_userArgsVec[0], stream));
                };
                search = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            //grouped gemm
                            for(int32_t b = 0; b < block_count; b++)
                            {
                                groupedGemmVec[b].setMaxWorkspaceBytes(workspace_size);
                                CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].initialize(
                                    heuristicResult[sol].algo,
                                    tuningVec[heuristicTuningIndex[sol]],
                                    ((unsigned char*)(workspacePtr) + b * workspace_size)));
                                groupedGemmVec[b].getDefaultValueForDeviceUserArguments(userArgs);
                                d_userArgsVec[b]
                                    = (unsigned char*)d_userArgs
                                      + b * problem_count * sizeof(hipblaslt_ext::UserArguments);
                                // Copy them to device memory
                                CHECK_HIP_ERROR(
                                    hipMemcpy(d_userArgsVec[b],
                                              userArgs,
                                              problem_count * sizeof(hipblaslt_ext::UserArguments),
                                              hipMemcpyHostToDevice));
                            }
                            startCotenant();
                        })
                        .cold([&](size_t, int32_t i) {
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[i % block_count].run(
                                d_userArgsVec[i % block_count], stream));
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(problem_count);
                        })
                        .launch([&](size_t, int64_t i) {
                            int b = static_cast<int>(i % block_count);
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].run(d_userArgsVec[b], stream));
                        }),
                    timingAbort);
            }
            else
            {
                relaunch = [&](size_t) { CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(stream)); };
                search   = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            //grouped gemm
                            for(int32_t b = 0; b < block_count; b++)
                            {
                                groupedGemmVec[b].setMaxWorkspaceBytes(workspace_size);
                                CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].initialize(
                                    heuristicResult[sol].algo,
                                    tuningVec[heuristicTuningIndex[sol]],
                                    ((unsigned char*)(workspacePtr) + b * workspace_size),
                                    false,
                                    stream));
                            }
                            startCotenant();
                        })
                        .cold([&](size_t, int32_t i) {
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[i % block_count].run(stream));
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(problem_count);
                        })
                        .launch([&](size_t, int64_t i) {
                            int b = static_cast<int>(i % block_count);
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].run(stream));
                        }),
                    timingAbort);
            }
        }
        cotenant.reset();

        // An aborted search, or one that skipped every candidate, has no winner to report,
        // and the teardown below must still run.
        const size_t best_sol = search.best;
        if(!search.aborted && best_sol < heuristicResult.size() && heuristicResult.size() > 1)
        {
            const CandidateReport& best      = reports[best_sol];
            const char*            tuningEnv = getenv("HIPBLASLT_TUNING_FILE");
            int32_t                solutionIndex
                = (tuningEnv || arg.print_kernel_info)
                      ? hipblaslt_ext::getIndexFromAlgo(heuristicResult[best_sol].algo)
                      : -1;
            uint64_t    solutionUid  = 0;
            std::string solutionName = "";
            std::string kernelName   = "";
            std::string archName     = "";
            std::string cuNum        = "";
            if(tuningEnv && !do_grouped_gemm)
            {
                archName = deviceProps.gcnArchName;
                cuNum    = std::to_string(deviceProps.multiProcessorCount);
            }

            // Same reason as the per-candidate loop above.
            if(arg.print_kernel_info || tuningEnv)
            {
                solutionName = best.s_name;
                kernelName   = best.k_name;
                solutionUid  = hipblaslt_ext::getUidFromAlgo(
                    handle, heuristicResult[best_sol].algo);
            }

            hipblaslt_cout << "Winner: " << std::endl;
            ArgumentModel<argument_param>{}.log_args(
                Talpha,
                hipblaslt_cout,
                best_sol,
                solutionIndex,
                solutionUid,
                solutionName,
                kernelName,
                archName,
                cuNum,
                arg,
                (uint32_t)tuningVec[heuristicTuningIndex[best_sol]].getSplitK(),
                (uint32_t)tuningVec[heuristicTuningIndex[best_sol]].getWgm(),
                search.best_timing.median_us,
                best.flops,
                gpu_mem_gbytes,
                cpu_time_used,
                best.norm,
                best.atol,
                best.rtol,
                best.max_ulp,
                best.avg_ulp,
                search.best_timing,
                best.uniform);
        }
    }

    if(arg.skip_launch_solution >= 0 && !skippedSolutionChecked)
    {
        const std::string error = "skip_launch_solution: solution "
                                  + std::to_string(arg.skip_launch_solution) + " was never checked";
        HIPBLASLT_REPORT_FAILURE(error);
    }

    for(auto it : ptrs)
    {
        CHECK_HIP_ERROR(hipFree(it));
    }

    //Freeing the device memory allocated for the General Batched GEMM Pointer Arrays
    if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        // One pointer at a time leaves the owner, so a failed free is not freed
        // again, and the owner still frees the ones after it if the check returns.
        for(auto* array : pointerArraysOwner.arrays)
        {
            while(!array->empty())
            {
                uint64_t* ptr = array->back();
                array->pop_back();
                CHECK_HIP_ERROR(hipFree(ptr));
            }
        }
    }

    if(userArgs != nullptr)
        CHECK_HIP_ERROR(hipFree(userArgs));
    if(d_userArgs != nullptr)
        CHECK_HIP_ERROR(hipFree(d_userArgs));

    // The stream is destroyed by stream_owner after the device buffers (see its declaration).
    CHECK_HIP_ERROR(hipEventDestroy(event_gpu_time_start_owner.release()));
    CHECK_HIP_ERROR(hipEventDestroy(event_gpu_time_end_owner.release()));

#ifdef GOOGLE_TEST
    // A uniform_check case that checked no solution would otherwise pass while testing nothing.
    if(arg.uniform_check != hipblaslt_uniform_check::none && ucChecked == 0)
        GTEST_SKIP() << "uniform_check checked no solution"
                     << (ucSkip.empty() ? std::string() : ": " + ucSkip);
#endif
}
