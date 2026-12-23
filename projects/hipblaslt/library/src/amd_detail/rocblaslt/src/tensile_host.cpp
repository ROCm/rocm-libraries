/* ************************************************************************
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

// The implementation of the rocblaslt<->Tensile interface layer.

#include "rocblaslt.h"

/*****************************************************************************
 * This is the only file in rocblaslt which should #include Tensile headers    *
 * or reference Tensile identifiers. tensile_host.hpp defines the interface. *
 *****************************************************************************/

#include "Debug.hpp"
#include "OnlineTuner.hpp"
#include "alpha_mode_logging.hpp"
#include "candidate_preparation.hpp"
#include "device_identity_for_test.hpp"
#include "gemm_scheduling_for_test.hpp"
#include "get_all_search_type_for_test.hpp"
#include "grouped_predicate_problem.hpp"
#include "include/check_numerics_matrix.hpp"
#include "mx_scale_format.hpp"
#include "rocblaslt-types.h"
#include "rocblaslt_algo_fields.hpp"
#include "rocblaslt_fused_a2a_peers.hpp"
#include "rocblaslt_mat_utils.hpp"
#include "rocblaslt_secure_env.hpp"
#include "solution_hardware.hpp"
#include "solution_lookup_miss_for_test.hpp"
#include "solution_uid_text.hpp"
#include "tensile_host.hpp"
#include "tuning_scratch.hpp"
#include "uid_mapping_arch.hpp"

#ifdef HIPBLASLT_USE_ROCROLLER
#include "rocroller_host.hpp"
#endif
#include "include/mx_scale_setup.hpp"
#include "include/rocroller_kernel_fields.hpp"
#include "include/rocroller_selected.hpp"

#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
#include "local_kernel_store.hpp"
#endif

#include <Tensile/Comparison.hpp>
#include <Tensile/ContractionProblem_Detail.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Contractions.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/EmbeddedLibrary.hpp>
#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/LocalKernelIndex.hpp>
#include <Tensile/LongPath.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#if ORIGAMI_ENABLE_OLC
#include <Tensile/OrigamiOLC.hpp>
#endif
#include <Tensile/PlaceholderLibrary.hpp>
#include <Tensile/ScaleAlphaVec.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/TensorDescriptor.hpp>
#include <Tensile/Utils.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/hip/HipSolutionAdapter.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#ifdef HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST
#include <thread>
#endif
#endif

#include <hipblaslt_benchmark/candidate_search.hpp>

#define HIPBLASLT_LIB_PATH "/opt/rocm/lib"

#define INTERNAL_HIPHOSTMEM_SIZE 32768

// Declared in rocblaslt-auxiliary.h, and defined here because this is the only
// translation unit that may name the constant it forwards. Reporting the
// kernel's own number is what keeps the flag region defined in one place; the
// callers that allocate it name no Tensile identifier and gain no Tensile
// include, which is the arrangement tensile_host.hpp's contract asks for.
size_t rocblaslt_device_comm_flag_block_bytes(void)
{
    return TensileLite::FUSED_A2A_FLAG_BLOCK_BYTES;
}

// The maximum world is the one piece of the communicator's geometry the host has
// to declare for itself: it is public API, and it sizes the per-rank arrays in
// the handle, so it cannot be fetched at runtime the way the block size above is.
// That leaves two independent declarations of one number, which is what this
// reconciles.
static_assert(HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD == TensileLite::FUSED_A2A_MAX_RANKS,
              "the communicator's maximum world and the kernarg ABI's rank slot count have "
              "diverged: peer slots would be allocated for ranks the kernel cannot address, or "
              "the kernel would scan slots the host never filled");

RocblasltContractionProblem::RocblasltContractionProblem(hipblasOperation_t     trans_a,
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
                                                         int32_t                streamk_tile_scheduling_ext,
                                                         int32_t                sm_count_target,
                                                         int32_t                uniform_summation_order)
    : trans_a(trans_a)
    , trans_b(trans_b)
    , m(m)
    , n(n)
    , k(k)
    , alpha(alpha)
    , a_type(a_type)
    , A(A)
    , batch_A(batch_A)
    , row_stride_a(1)
    , col_stride_a(ld_a)
    , batch_stride_a(batch_stride_a)
    , batch_offset_a(batch_offset_a)
    , b_type(b_type)
    , B(B)
    , batch_B(batch_B)
    , row_stride_b(1)
    , col_stride_b(ld_b)
    , batch_stride_b(batch_stride_b)
    , batch_offset_b(batch_offset_b)
    , beta(beta)
    , c_type(c_type)
    , C(C)
    , batch_C(batch_C)
    , row_stride_c(1)
    , col_stride_c(ld_c)
    , batch_stride_c(batch_stride_c)
    , batch_offset_c(batch_offset_c)
    , d_type(d_type)
    , D(D)
    , batch_D(batch_D)
    , row_stride_d(1)
    , col_stride_d(ld_d)
    , batch_stride_d(batch_stride_d)
    , batch_offset_d(batch_offset_d)
    , E(E)
    , batch_E(batch_E)
    , row_stride_e(1)
    , col_stride_e(ld_e)
    , batch_stride_e(batch_stride_e)
    , batch_count(batch_count)
    , strided_batch(strided_batch)
    , grouped_gemm(grouped_gemm)
    , gradient(gradient)
    , compute_type(compute_type)
    , bias(bias)
    , scale_type(scale_type)
    , scaleA(scaleA)
    , scaleB(scaleB)
    , scaleC(scaleC)
    , scaleD(scaleD)
    , scaleE(scaleE)
    , scaleAlphaVec(scaleAlphaVec)
    , scaleAType(scaleAType)
    , scaleBType(scaleBType)
    , bias_type(bias_type)
    , aux_type(aux_type)
    , epilogue(epilogue)
    , amaxD(amaxD)
    , workspace(workspace)
    , workspaceSize(workspaceSize)
    , act0(act0)
    , act1(act1)
    , stream(stream)
    , Synchronizer(Synchronizer)
    , swizzleA(swizzleA)
    , swizzleB(swizzleB)
    , batchMode(batchMode)
    , bias_stride(bias_stride)
    , streamk_tile_scheduling_ext(streamk_tile_scheduling_ext)
    , sm_count_target(sm_count_target)
    , uniform_summation_order(uniform_summation_order)
{
    if(this->bias_type == HIPBLASLT_DATATYPE_INVALID)
        this->bias_type
            = defaultBiasType(this->a_type, this->b_type, this->d_type, this->compute_type);

    if(this->aux_type == HIPBLASLT_DATATYPE_INVALID)
    {
        this->aux_type = this->d_type;
    }
}

namespace
{
    /**
     * The SolutionUID an algo for this solution stores.
     *
     * Args:
     *     solution: The solution the algo names.
     *
     * Returns:
     *     uint64_t. The solution's UID, or 0 for a JIT kernel. For a registered
     *     local kernel, the UID the local kernel library holds for it now, or
     *     0: it can give up the UID it kept at registration.
     *
     * Raises:
     *     None.
     */
    uint64_t storedUidOf(const TensileLite::ContractionSolution& solution)
    {
#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
        if(TensileLite::isLocalKernelIndex(solution.index))
        {
            auto const local = TensileLite::globalLocalKernelLibrary<
                TensileLite::ContractionProblemGemm,
                TensileLite::ContractionSolution>();
            return local ? local->uidOfIndex(solution.index) : 0;
        }
#endif
        return rocblaslt::algo::storableUid(solution.index, solution.solutionUid);
    }

    // Complex fp16/bf16 inputs use complex-f32 alpha/beta and accumulation.
    inline bool isLowpComplex(rocisa::DataType type)
    {
        return type == rocisa::DataType::ComplexHalf || type == rocisa::DataType::ComplexBFloat16;
    }

    template <typename T>
    inline const T& read_scalar_from_ptr(const void* ptr)
    {
        return *(reinterpret_cast<const T*>(ptr));
    }

    // Classify alpha/beta via its storage type (alphaBetaType), not the matrix type.
    static TensileLite::ScalarValue get_scalar_value_from_void_ptr(const void*      ptr,
                                                                   rocisa::DataType type)
    {
        if(!ptr)
            return TensileLite::ScalarValue::Any; // Safety check

        switch(type)
        {
        case rocisa::DataType::ComplexDouble:
            return TensileLite::toScalarValueEnum(
                *reinterpret_cast<const hipblaslt_complex_double*>(ptr));
        case rocisa::DataType::ComplexFloat:
            return TensileLite::toScalarValueEnum(
                *reinterpret_cast<const hipblaslt_complex_float*>(ptr));
        case rocisa::DataType::Double:
            return TensileLite::toScalarValueEnum(*reinterpret_cast<const double*>(ptr));
        case rocisa::DataType::Int32:
            return TensileLite::toScalarValueEnum(*reinterpret_cast<const int32_t*>(ptr));
        case rocisa::DataType::Half:
            return TensileLite::toScalarValueEnum(*reinterpret_cast<const hipblasLtHalf*>(ptr));
        case rocisa::DataType::Float:
        case rocisa::DataType::XFloat32:
            return TensileLite::toScalarValueEnum(*reinterpret_cast<const float*>(ptr));
        default:
            throw std::runtime_error(
                "get_scalar_value_from_void_ptr: unsupported alpha/beta storage type.");
        }
    }

    static void assignAlphaBeta(rocisa::DataType computeType,
                                rocisa::DataType typeA,
                                const void*      alphaPtr,
                                const void*      betaPtr,
                                double*          alpha,
                                double*          beta)
    {

        if(typeA == rocisa::DataType::ComplexFloat || typeA == rocisa::DataType::ComplexDouble
           || isLowpComplex(typeA))
        {
            if(typeA == rocisa::DataType::ComplexDouble)
            {
                const hipblaslt_complex_double alpha_val
                    = read_scalar_from_ptr<hipblaslt_complex_double>(alphaPtr);
                const hipblaslt_complex_double beta_val
                    = read_scalar_from_ptr<hipblaslt_complex_double>(betaPtr);
                // Calculate magnitude and assign to double pointers
                *alpha = std::abs(alpha_val);
                *beta  = std::abs(beta_val);
            }
            else // typeA == rocisa::DataType::ComplexFloat
            {
                const hipblaslt_complex_float alpha_val
                    = read_scalar_from_ptr<hipblaslt_complex_float>(alphaPtr);
                const hipblaslt_complex_float beta_val
                    = read_scalar_from_ptr<hipblaslt_complex_float>(betaPtr);
                // Calculate magnitude and assign to double pointers
                *alpha = std::abs(alpha_val);
                *beta  = std::abs(beta_val);
            }
        }
        else
        {
            switch(computeType)
            {
            case rocisa::DataType::Float:
            case rocisa::DataType::XFloat32:
            case rocisa::DataType::BFloat16:
            case rocisa::DataType::Float8_fnuz:
            case rocisa::DataType::BFloat8_fnuz:
            case rocisa::DataType::Float8:
            case rocisa::DataType::BFloat8:
            {
                *alpha = read_scalar_from_ptr<float>(alphaPtr);
                *beta  = read_scalar_from_ptr<float>(betaPtr);
                break;
            }
            case rocisa::DataType::Double:
            {
                *alpha = read_scalar_from_ptr<double>(alphaPtr);
                *beta  = read_scalar_from_ptr<double>(betaPtr);
                break;
            }
            case rocisa::DataType::Half:
            {
                *alpha = read_scalar_from_ptr<hipblasLtHalf>(alphaPtr);
                *beta  = read_scalar_from_ptr<hipblasLtHalf>(betaPtr);
                break;
            }
            case rocisa::DataType::Int32:
            {
                *alpha = read_scalar_from_ptr<int32_t>(alphaPtr);
                *beta  = read_scalar_from_ptr<int32_t>(betaPtr);
                break;
            }
            default:
                throw std::runtime_error("Unsupported alpha/beta conversion type.");
            }
        }
    }
    inline TensileLite::ActivationType getTensileActivationType(rocblaslt_epilogue epilogue)
    {
        switch(epilogue)
        {
        case ROCBLASLT_EPILOGUE_RELU:
        case ROCBLASLT_EPILOGUE_RELU_BIAS:
        case ROCBLASLT_EPILOGUE_RELU_AUX:
        case ROCBLASLT_EPILOGUE_RELU_AUX_BIAS:
            return TensileLite::ActivationType::Relu;
            break;
        case ROCBLASLT_EPILOGUE_GELU:
        case ROCBLASLT_EPILOGUE_GELU_BIAS:
        case ROCBLASLT_EPILOGUE_GELU_AUX:
        case ROCBLASLT_EPILOGUE_GELU_AUX_BIAS:
            return TensileLite::ActivationType::Gelu;
            break;
        case ROCBLASLT_EPILOGUE_DGELU:
        case ROCBLASLT_EPILOGUE_DGELU_BGRAD:
            return TensileLite::ActivationType::DGelu;
        case ROCBLASLT_EPILOGUE_DRELU:
        case ROCBLASLT_EPILOGUE_DRELU_BGRAD:
            return TensileLite::ActivationType::DRelu;
        case ROCBLASLT_EPILOGUE_SWISH_EXT:
        case ROCBLASLT_EPILOGUE_SWISH_BIAS_EXT:
        case ROCBLASLT_EPILOGUE_SWISH_AUX_EXT:
        case ROCBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT:
            return TensileLite::ActivationType::Silu;
        case ROCBLASLT_EPILOGUE_CLAMP_EXT:
        case ROCBLASLT_EPILOGUE_CLAMP_BIAS_EXT:
        case ROCBLASLT_EPILOGUE_CLAMP_AUX_EXT:
        case ROCBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT:
            return TensileLite::ActivationType::Clamp;
        case ROCBLASLT_EPILOGUE_SIGMOID:
            return TensileLite::ActivationType::Sigmoid;
        case ROCBLASLT_EPILOGUE_BIAS:
        case ROCBLASLT_EPILOGUE_DEFAULT:
        case ROCBLASLT_EPILOGUE_BGRADA:
        case ROCBLASLT_EPILOGUE_BGRADB:
            break;
        }
        return TensileLite::ActivationType::None;
    }

    inline TensileLite::ContractionProblemGemm::TENSOR getBiasSrc(rocblaslt_epilogue epilogue)
    {
        switch(epilogue)
        {
        case ROCBLASLT_EPILOGUE_BGRADA:
            return TensileLite::ContractionProblemGemm::TENSOR::A;
            break;
        case ROCBLASLT_EPILOGUE_BGRADB:
            return TensileLite::ContractionProblemGemm::TENSOR::B;
            break;
        default:
            break;
        }
        return TensileLite::ContractionProblemGemm::TENSOR::D;
    }

    inline bool tensileUseBias(rocblaslt_epilogue epilogue)
    {
        switch(epilogue)
        {
        case ROCBLASLT_EPILOGUE_RELU_BIAS:
        case ROCBLASLT_EPILOGUE_GELU_BIAS:
        case ROCBLASLT_EPILOGUE_GELU_AUX_BIAS:
        case ROCBLASLT_EPILOGUE_DGELU_BGRAD:
        case ROCBLASLT_EPILOGUE_DRELU_BGRAD:
        case ROCBLASLT_EPILOGUE_BIAS:
        case ROCBLASLT_EPILOGUE_BGRADA:
        case ROCBLASLT_EPILOGUE_BGRADB:
        case ROCBLASLT_EPILOGUE_SWISH_BIAS_EXT:
        case ROCBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT:
        case ROCBLASLT_EPILOGUE_CLAMP_BIAS_EXT:
            return true;
            break;
        default:
            return false;
            break;
        }
        return false;
    }

    rocisa::DataType hip2TensileType(hipDataType type)
    {
        switch(type)
        {
        case HIP_R_32F:
            return rocisa::DataType::Float;
        case HIP_R_16F:
            return rocisa::DataType::Half;
        case HIP_R_64F:
            return rocisa::DataType::Double;
        case HIP_R_16BF:
            return rocisa::DataType::BFloat16;
        case HIP_R_8F_E4M3_FNUZ:
            return rocisa::DataType::Float8_fnuz;
        case HIP_R_8F_E5M2_FNUZ:
            return rocisa::DataType::BFloat8_fnuz;
        case HIP_R_8F_E4M3:
            return rocisa::DataType::Float8;
        case HIP_R_8F_E5M2:
            return rocisa::DataType::BFloat8;
        case HIP_R_8I:
            return rocisa::DataType::Int8;
        case HIP_R_32I:
            return rocisa::DataType::Int32;
        case HIP_C_32F:
            return rocisa::DataType::ComplexFloat;
        case HIP_C_64F:
            return rocisa::DataType::ComplexDouble;    
        case HIP_C_16F:
            return rocisa::DataType::ComplexHalf;
        case HIP_C_16BF:
            return rocisa::DataType::ComplexBFloat16;
        case HIP_R_6F_E2M3:
            return rocisa::DataType::Float6;
        case HIP_R_6F_E3M2:
            return rocisa::DataType::BFloat6;
        case HIP_R_4F_E2M1:
            return rocisa::DataType::Float4;
        // Signedness comes from HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT.
        case HIP_R_4I:
            return rocisa::DataType::Int4;
        default:
            throw std::runtime_error("Unsupported type.");
        }
        return rocisa::DataType::None;
    }

    hipDataType tensile2HipType(rocisa::DataType type)
    {
        switch(type)
        {
        case rocisa::DataType::Float:
            return HIP_R_32F;
        case rocisa::DataType::Half:
            return HIP_R_16F;
        case rocisa::DataType::Double:
            return HIP_R_64F;
        case rocisa::DataType::BFloat16:
            return HIP_R_16BF;
        case rocisa::DataType::Float8_fnuz:
            return HIP_R_8F_E4M3_FNUZ;
        case rocisa::DataType::BFloat8_fnuz:
            return HIP_R_8F_E5M2_FNUZ;
        case rocisa::DataType::Float8:
            return HIP_R_8F_E4M3;
        case rocisa::DataType::BFloat8:
            return HIP_R_8F_E5M2;
        case rocisa::DataType::Int8:
            return HIP_R_8I;
        case rocisa::DataType::Int32:
            return HIP_R_32I;
        case rocisa::DataType::ComplexFloat:
            return HIP_C_32F;
        case rocisa::DataType::ComplexDouble:
            return HIP_C_64F;    
        case rocisa::DataType::ComplexHalf:
            return HIP_C_16F;
        case rocisa::DataType::ComplexBFloat16:
            return HIP_C_16BF;
        case rocisa::DataType::Float6:
            return static_cast<hipDataType>(HIP_R_6F_E2M3);
        case rocisa::DataType::BFloat6:
            return static_cast<hipDataType>(HIP_R_6F_E3M2);
        case rocisa::DataType::Float4:
            return static_cast<hipDataType>(HIP_R_4F_E2M1);
        case rocisa::DataType::Int4:
            return HIP_R_4I;
        default:
            throw std::runtime_error("Unsupported type.");
        }
        return HIP_R_32F;
    }

    // Adapter: extract shape from a Tensile problem and forward to scan_D.
    rocblaslt_status maybe_check_numerics_problem(
        rocblaslt_handle                           handle,
        hipStream_t                                stream,
        const TensileLite::ContractionProblemGemm& prob,
        const TensileLite::ContractionInputs&      inputs,
        uint32_t                                   call_id)
    {
        if(!handle || !handle->check_numerics || (!inputs.d && !inputs.batchD) || call_id == 0)
            return rocblaslt_status_success;

        const int64_t m        = prob.c().sizes()[0];
        const int64_t n        = prob.c().sizes()[1];
        const int64_t ldd      = prob.d().strides()[1];
        const int64_t stride_d = prob.d().strides()[2];
        const int32_t batch    = static_cast<int32_t>(prob.batchSize(0));
        // Tensile builds column-major strides; row-major D has strides()[0] != 1.
        const bool        row_major = (prob.d().strides()[0] != 1);
        const hipDataType type_d    = tensile2HipType(prob.d().dataType());
        const bool        ptr_array
            = (prob.batchMode() == TensileLite::ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
        const void* D
            = ptr_array && inputs.batchD ? static_cast<const void*>(inputs.batchD) : inputs.d;
        // Tensile stores offsets in bytes; the scanner adds an element offset.
        const int64_t offset_d
            = ptr_array && inputs.batchOffsetD != 0
                  ? inputs.batchOffsetD
                        / static_cast<int64_t>(
                            TensileLite::DataTypeInfo::Get(prob.d().dataType()).elementSize)
                  : 0;

        return hipblaslt_check_numerics_scan_D(handle,
                                               stream,
                                               call_id,
                                               m, n, batch,
                                               type_d,
                                               D,
                                               ldd,
                                               stride_d,
                                               row_major,
                                               ptr_array,
                                               offset_d);
    }

    // Post-launch hook shared by single- and grouped-GEMM. Acquires one
    // call_id then invokes enumerate(call_id, scan_one) for each sub-problem.
    template <typename Enumerate>
    rocblaslt_status check_numerics_post_launch(rocblaslt_handle handle,
                                                hipStream_t      stream,
                                                Enumerate&&      enumerate)
    {
        const uint32_t call_id = hipblaslt_check_numerics_begin_call(handle);
        if(call_id == 0)
            return rocblaslt_status_success;
        rocblaslt_status agg = rocblaslt_status_success;
        enumerate(call_id,
                  [&](const TensileLite::ContractionProblemGemm& prob,
                      const TensileLite::ContractionInputs&      inputs) {
                      const auto st = maybe_check_numerics_problem(
                          handle, stream, prob, inputs, call_id);
                      if(st != rocblaslt_status_success && agg == rocblaslt_status_success)
                          agg = st;
                  });
        return agg;
    }

    // inputType: complex fp16/bf16 inputs with compute f32 accumulate in complex-f32.
    rocisa::DataType roc2TensileType(rocblaslt_compute_type type,
                                     bool                   fallback  = true,
                                     rocisa::DataType       inputType = rocisa::DataType::None)
    {
        if(type == rocblaslt_compute_f32 && isLowpComplex(inputType))
            return rocisa::DataType::ComplexFloat;
        switch(type)
        {
        case rocblaslt_compute_f16: // setting compute_type to f16_r will fallback to f32_r
            return fallback ? rocisa::DataType::Float : rocisa::DataType::Half;
        case rocblaslt_compute_f32:
        case rocblaslt_compute_f32_fast_xf32:
        case rocblaslt_compute_f32_fast_f16:
        case rocblaslt_compute_f32_fast_bf16:
        case rocblaslt_compute_f32_fast_f8_fnuz:
        case rocblaslt_compute_f32_fast_bf8_fnuz:
        case rocblaslt_compute_f32_fast_f8bf8_fnuz:
        case rocblaslt_compute_f32_fast_bf8f8_fnuz:
        case rocblaslt_compute_f32_fast_f8:
        case rocblaslt_compute_f32_fast_bf8:
        case rocblaslt_compute_f32_fast_f8bf8:
        case rocblaslt_compute_f32_fast_bf8f8:
            return rocisa::DataType::Float;
        case rocblaslt_compute_f64:
        case rocblaslt_compute_f64_emulated_fixedpoint: // native fallback path
            return rocisa::DataType::Double;
        case rocblaslt_compute_f32_emulated_fixedpoint: // native fallback path
            return rocisa::DataType::Float;
        case rocblaslt_compute_i32:
            return rocisa::DataType::Int32;
        default:
            throw std::runtime_error("Unsupported type.");
        }
        return rocisa::DataType::None;
    }

    /// K-group size implied by a w4a16 block scaling format (0 when it is not one).
    inline int blockScaleAGroupSize(RocblasltContractionProblem::ScalingFormat fmt)
    {
        switch(fmt)
        {
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP:
            return 32;
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP:
            return 64;
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP:
            return 128;
        default:
            return 0;
        }
    }

    /// Public layout contract; w4a16_datagen.hpp must match.
    constexpr size_t c_blockScaleAZeroPointAlignment = 256;

    /// Zero-points follow scales at the next alignment boundary.
    inline size_t blockScaleAZeroPointOffset(int64_t m, int64_t k, int groupSize)
    {
        const size_t scaleBytes
            = static_cast<size_t>(m) * TensileLite::CeilDivide<size_t>(k, groupSize) * 2;
        return TensileLite::RoundUpToMultiple<size_t>(scaleBytes,
                                                      c_blockScaleAZeroPointAlignment);
    }

    /// True for the asymmetric w4a16 modes (scales followed by zero-points).
    inline bool isBlockScaleAZeroPoint(RocblasltContractionProblem::ScalingFormat fmt)
    {
        switch(fmt)
        {
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP:
            return true;
        default:
            return false;
        }
    }

    TensileLite::FusedA2A toTensileFusedA2A(RocblasltFusionInfo::Mode mode)
    {
        switch(mode)
        {
        case RocblasltFusionInfo::Mode::GemmA2A:
            return TensileLite::FusedA2A::GemmA2A;
        case RocblasltFusionInfo::Mode::A2AGemm:
            return TensileLite::FusedA2A::A2AGemm;
        case RocblasltFusionInfo::Mode::Disabled:
            break;
        }
        return TensileLite::FusedA2A::Disabled;
    }

    // An A2AGemm prologue gathers all of K unless the caller set the extent.
    int64_t fusedA2AExtent(const RocblasltFusionInfo& info, const RocblasltContractionProblem& prob)
    {
        if(info.mode == RocblasltFusionInfo::Mode::A2AGemm && info.a2aExtent == 0)
            return prob.k;
        return info.a2aExtent;
    }

    // Entry j of the kernel's buffer table: for GemmA2A rank j's receive buffer;
    // for A2AGemm rank j's B, except this rank's own entry, which is its staging
    // buffer.
    std::array<void*, HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD>
        fusedA2ABufferTable(const RocblasltFusionInfo&         info,
                            const RocblasltContractionProblem& prob)
    {
        const size_t world
            = std::min<size_t>(prob.fused_a2a_world, HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD);
        std::array<void*, HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD> table = {};
        if(info.mode != RocblasltFusionInfo::Mode::A2AGemm)
        {
            if(info.a2aRecvPtrs != nullptr)
                std::copy_n(info.a2aRecvPtrs, world, table.begin());
            return table;
        }
        for(size_t j = 0; j < world && j < info.a2aPeerBCount; ++j)
            table[j] = info.a2aPeerBPtrs[j];
        if(prob.fused_a2a_rank < world)
            table[prob.fused_a2a_rank] = info.a2aStagingBuffer;
        return table;
    }

    /// Shared scale-mode mapping for problem construction and updates.
    inline void setTensileScaleAB(const RocblasltContractionProblem&   prob,
                                  TensileLite::ContractionProblemGemm& tensileProblem)
    {
        // w4a16 group scaling: A carries a dense [M][ceil(K/G)] fp16/bf16 scale
        // tensor, consumed in the main loop rather than the epilogue.
        if(isW4A16ScaleFormat(prob.scaleAType))
        {
            const int gs = blockScaleAGroupSize(prob.scaleAType);
            tensileProblem.setUseScaleAB(prob.scaleB ? "Scalar" : "");
            tensileProblem.setW4A16ScaleBlockSizeA(
                gs,
                hipDataType_to_tensile_type(prob.b_type),
                static_cast<size_t>(prob.m),
                TensileLite::CeilDivide<size_t>(prob.k, gs),
                isBlockScaleAZeroPoint(prob.scaleAType));
            // HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT.
            tensileProblem.setInt4EncodingA(
                static_cast<TensileLite::ContractionProblemGemm::Int4Encoding>(
                    prob.int4EncodingA));
            return;
        }
        tensileProblem.setW4A16ScaleBlockSizeA(0, rocisa::DataType::None, 0, 0);
        if(prob.scaleA == nullptr && prob.scaleB == nullptr)
            tensileProblem.setUseScaleAB("");
        else if(prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Vector
                || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Vector)
            tensileProblem.setUseScaleAB("Vector");
        else if(prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Scalar
                || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Scalar)
            tensileProblem.setUseScaleAB("Scalar");
        else
            tensileProblem.setUseScaleAB("");
    }

    inline const rocisa::DataType
        roc2TensileComputeInputTypeA(const rocisa::DataType&       typeA,
                                     const rocisa::DataType&       typeB,
                                     const rocblaslt_compute_type& typeCompute)
    {
        switch(typeCompute)
        {
        case rocblaslt_compute_f32_fast_f16:
            return rocisa::DataType::Half;
        case rocblaslt_compute_f32_fast_bf16:
            return rocisa::DataType::BFloat16;
        case rocblaslt_compute_f32_fast_f8_fnuz:
            return rocisa::DataType::Float8_fnuz;
        case rocblaslt_compute_f32_fast_bf8_fnuz:
            return rocisa::DataType::BFloat8_fnuz;
        case rocblaslt_compute_f32_fast_f8bf8_fnuz:
            return rocisa::DataType::Float8_fnuz;
        case rocblaslt_compute_f32_fast_bf8f8_fnuz:
            return rocisa::DataType::BFloat8_fnuz;
        case rocblaslt_compute_f32_fast_f8:
            return rocisa::DataType::Float8;
        case rocblaslt_compute_f32_fast_bf8:
            return rocisa::DataType::BFloat8;
        case rocblaslt_compute_f32_fast_f8bf8:
            return rocisa::DataType::Float8;
        case rocblaslt_compute_f32_fast_bf8f8:
            return rocisa::DataType::BFloat8;
        default:;
        }

        // A dequantizes to B's type before the MAC; both compute input types match B.
        if(typeA == rocisa::DataType::Int4)
        {
            return typeB;
        }

        if(typeA == rocisa::DataType::Float8_fnuz && typeB == rocisa::DataType::BFloat8_fnuz)
        {
            return rocisa::DataType::Float8_fnuz;
        }
        else if(typeA == rocisa::DataType::BFloat8_fnuz && typeB == rocisa::DataType::Float8_fnuz)
        {
            return rocisa::DataType::BFloat8_fnuz;
        }

        if(typeA == rocisa::DataType::Float8 && typeB == rocisa::DataType::BFloat8)
        {
            return rocisa::DataType::Float8;
        }
        else if(typeA == rocisa::DataType::BFloat8 && typeB == rocisa::DataType::Float8)
        {
            return rocisa::DataType::BFloat8;
        }

        if(typeA == rocisa::DataType::Float8 || typeA == rocisa::DataType::BFloat8 || typeA == rocisa::DataType::Float8_fnuz || typeA == rocisa::DataType::BFloat8_fnuz || typeA == rocisa::DataType::Float6 || typeA == rocisa::DataType::BFloat6 || typeA == rocisa::DataType::Float4) return typeA;
        

        return TensileLite::DataTypeInfo::Get(typeA).elementSize
                       <= TensileLite::DataTypeInfo::Get(typeB).elementSize
                   ? typeA
                   : typeB;
    }
	
	inline const rocisa::DataType
        roc2TensileComputeInputTypeB(const rocisa::DataType&       typeA,
                                     const rocisa::DataType&       typeB,
                                     const rocblaslt_compute_type& typeCompute)
    {
        switch(typeCompute)
        {
        case rocblaslt_compute_f32_fast_f16:
            return rocisa::DataType::Half;
        case rocblaslt_compute_f32_fast_bf16:
            return rocisa::DataType::BFloat16;
        case rocblaslt_compute_f32_fast_f8_fnuz:
            return rocisa::DataType::Float8_fnuz;
        case rocblaslt_compute_f32_fast_bf8_fnuz:
            return rocisa::DataType::BFloat8_fnuz;
        case rocblaslt_compute_f32_fast_f8bf8_fnuz:
            return rocisa::DataType::BFloat8_fnuz;
        case rocblaslt_compute_f32_fast_bf8f8_fnuz:
            return rocisa::DataType::Float8_fnuz;
        case rocblaslt_compute_f32_fast_f8:
            return rocisa::DataType::Float8;
        case rocblaslt_compute_f32_fast_bf8:
            return rocisa::DataType::BFloat8;
        case rocblaslt_compute_f32_fast_f8bf8:
            return rocisa::DataType::BFloat8;
        case rocblaslt_compute_f32_fast_bf8f8:
            return rocisa::DataType::Float8;
        default:;
        }

        if(typeA == rocisa::DataType::Float8_fnuz && typeB == rocisa::DataType::BFloat8_fnuz)
        {
            return rocisa::DataType::BFloat8_fnuz;
        }
        else if(typeA == rocisa::DataType::BFloat8_fnuz && typeB == rocisa::DataType::Float8_fnuz)
        {
            return rocisa::DataType::Float8_fnuz;
        }

        if(typeA == rocisa::DataType::Float8 && typeB == rocisa::DataType::BFloat8)
        {
            return rocisa::DataType::BFloat8;
        }
        else if(typeA == rocisa::DataType::BFloat8 && typeB == rocisa::DataType::Float8)
        {
            return rocisa::DataType::Float8;
        }

        // w4a16: A being int4 must not drag B's compute input type down.
        if(typeA == rocisa::DataType::Int4)
        {
            return typeB;
        }

        if(typeB == rocisa::DataType::Float8 || typeB == rocisa::DataType::BFloat8 || typeB == rocisa::DataType::Float8_fnuz || typeB == rocisa::DataType::BFloat8_fnuz ||typeB == rocisa::DataType::Float6 || typeB == rocisa::DataType::BFloat6 || typeB == rocisa::DataType::Float4) return typeB;
        

        return TensileLite::DataTypeInfo::Get(typeA).elementSize
                       <= TensileLite::DataTypeInfo::Get(typeB).elementSize
                   ? typeA
                   : typeB;
    }

    rocblaslt_status hip2RocStatus(hipError_t status)
    {
        switch(status)
        {
        case hipSuccess:
            return rocblaslt_status_success;
        case hipErrorUnknown:
        case hipErrorRuntimeOther:
        case hipErrorInvalidDevice:
            return rocblaslt_status_internal_error;
        default:
            return rocblaslt_status_not_implemented;
        }
    }

    inline auto CreateTensileProblem(hipblasOperation_t     opA,
                                     hipblasOperation_t     opB,
                                     hipDataType            typeA,
                                     hipDataType            typeB,
                                     hipDataType            typeC,
                                     hipDataType            typeD,
                                     rocblaslt_compute_type typeCompute,
                                     float                  alpha,
                                     float                  beta,
                                     bool                   isGroupedGemm,
                                     size_t                 maxWorkspaceBytes)
    {
        auto                          typeATensile = hip2TensileType(typeA);
        auto                          typeBTensile = hip2TensileType(typeB);
        std::vector<rocisa::DataType> biasDataTypeWhiteList; // dummy
        std::vector<int>              biasSrcWhiteList; // dummy

        TensileLite::TensorOps aOps, bOps, cOps, dOps;

        if(opA == HIPBLAS_OP_C)
            aOps = {TensileLite::TensorOp::ComplexConjugate()};

        if(opB == HIPBLAS_OP_C)
            bOps = {TensileLite::TensorOp::ComplexConjugate()};

        bool isComplexInput = (typeATensile == rocisa::DataType::ComplexFloat
                               || typeATensile == rocisa::DataType::ComplexDouble);

        auto alphaBetaType = isComplexInput ? typeATensile
                                            : roc2TensileType(typeCompute, true, typeATensile);

        return TensileLite::ContractionProblemGemm::createDefaultProblem(
            (opA != HIPBLAS_OP_N),
            (opB != HIPBLAS_OP_N),
            typeATensile,
            typeBTensile,
            hip2TensileType(typeC),
            hip2TensileType(typeD),
            alphaBetaType,
            alphaBetaType,
            roc2TensileComputeInputTypeA(typeATensile, typeBTensile, typeCompute),
            roc2TensileComputeInputTypeB(typeATensile, typeBTensile, typeCompute),
            roc2TensileType(typeCompute, true, typeATensile),
            alpha,
            beta,
            false,
            false,
            biasDataTypeWhiteList,
            biasSrcWhiteList,
            isGroupedGemm,
            maxWorkspaceBytes,
            aOps,
            bOps,
            cOps,
            dOps);
    }

    const char* tensileComputeInputType_to_bench_string(rocisa::DataType typeCompute,
                                                        rocisa::DataType F32XdlMathOp,
                                                        rocisa::DataType typeComputeInputA,
                                                        rocisa::DataType typeComputeInputB,
                                                        rocisa::DataType typeA,
                                                        rocisa::DataType typeB)
    {
        switch(typeCompute)
        {
        case rocisa::DataType::Float:
            break;
        case rocisa::DataType::Double:
            return "f64_r";
            break;
        case rocisa::DataType::Int32:
            return "i32_r";
            break;
        case rocisa::DataType::ComplexFloat:
            return "f32_r";
            break;
        case rocisa::DataType::ComplexDouble:
            return "f64_r";
            break;       
        default:
            throw std::runtime_error("Unsupported type.");
        }

        if(F32XdlMathOp == rocisa::DataType::XFloat32)
        {
            return "xf32_r";
        }
        else if(typeComputeInputA == rocisa::DataType::BFloat16
                && typeComputeInputB == rocisa::DataType::BFloat16
                && (typeA == rocisa::DataType::Half && typeB == rocisa::DataType::Half
                    || typeA == rocisa::DataType::Float && typeB == rocisa::DataType::Float))
        {
            return "f32_bf16_r";
        }
        else if(typeComputeInputA == rocisa::DataType::Half
                && typeComputeInputB == rocisa::DataType::Half
                && (typeA == rocisa::DataType::Float8_fnuz && typeB == rocisa::DataType::Half
                    || typeA == rocisa::DataType::Half && typeB == rocisa::DataType::Float8_fnuz))
        {
            return "f32_f16_r";
        }
        else
        {
            return "f32_r";
        }
    }

    const char* tensileComputeInputType_to_profile_string(rocisa::DataType typeCompute,
                                                          rocisa::DataType F32XdlMathOp,
                                                          rocisa::DataType typeComputeInputA,
                                                          rocisa::DataType typeComputeInputB,
                                                          rocisa::DataType typeA,
                                                          rocisa::DataType typeB)
    {
        switch(typeCompute)
        {
        case rocisa::DataType::Float:
            break;
        case rocisa::DataType::Double:
            return "c_f64_r";
            break;
        case rocisa::DataType::Int32:
            return "c_i32_r";
            break;
        case rocisa::DataType::ComplexFloat:
            return "c_f32_r";
            break;
        case rocisa::DataType::ComplexDouble:
            return "c_f64_r";
            break;    
        default:
            throw std::runtime_error("Unsupported type.");
        }

        if(F32XdlMathOp == rocisa::DataType::XFloat32)
        {
            return "c_xf32_r";
        }
        else if(typeComputeInputA == rocisa::DataType::BFloat16
                && typeComputeInputB == rocisa::DataType::BFloat16
                && (typeA == rocisa::DataType::Half && typeB == rocisa::DataType::Half
                    || typeA == rocisa::DataType::Float && typeB == rocisa::DataType::Float))
        {
            return "c_f32_fast_bf16_r";
        }
        else if(typeComputeInputA == rocisa::DataType::Half
                && typeComputeInputB == rocisa::DataType::Half
                && (typeA == rocisa::DataType::Float8_fnuz && typeB == rocisa::DataType::Half
                    || typeA == rocisa::DataType::Half && typeB == rocisa::DataType::Float8_fnuz))
        {
            return "c_f32_fast_f16_r";
        }
        else
        {
            return "c_f32_r";
        }
    }

    const char* tensileActivationtType_to_bench_string(TensileLite::ActivationType activation)
    {
        switch(activation)
        {
        case TensileLite::ActivationType::DGelu:
        case TensileLite::ActivationType::Gelu:
            return "gelu";
            break;
        case TensileLite::ActivationType::DRelu:
        case TensileLite::ActivationType::Relu:
            return "relu";
            break;
        case TensileLite::ActivationType::Silu:
        case TensileLite::ActivationType::Swish:
            return "swish";
        case TensileLite::ActivationType::Clamp:
            return "clamp";
        case TensileLite::ActivationType::None:
        default:
            return "none";
            break;
        }
    }

    inline std::string getAlphaRealAsString(const TensileLite::ContractionInputs& inputs, bool isComplex)
    {
        return isComplex 
            ?  (std::holds_alternative<hipblaslt_complex_float>(inputs.alpha)
                ?  std::to_string(std::get<hipblaslt_complex_float>(inputs.alpha).real())
                : std::to_string(std::get<hipblaslt_complex_double>(inputs.alpha).real()))
            : ToString(inputs.alpha);
    }

    inline std::string getAlphaImagAsString(const TensileLite::ContractionInputs& inputs, bool isComplex)
    {
        return isComplex
            ?  (std::holds_alternative<hipblaslt_complex_float>(inputs.alpha)
                ?  std::to_string(std::get<hipblaslt_complex_float>(inputs.alpha).imag())
                : std::to_string(std::get<hipblaslt_complex_double>(inputs.alpha).imag()))
            : std::to_string(0.0);
    }

    inline std::string getBetaRealAsString(const TensileLite::ContractionInputs& inputs, bool isComplex)
    {
        return isComplex
            ?  (std::holds_alternative<hipblaslt_complex_float>(inputs.beta)
                ?  std::to_string(std::get<hipblaslt_complex_float>(inputs.beta).real())
                : std::to_string(std::get<hipblaslt_complex_double>(inputs.beta).real()))
            : ToString(inputs.beta);
    }

    inline std::string getBetaImagAsString(const TensileLite::ContractionInputs& inputs, bool isComplex)
    {
        return isComplex
            ?  (std::holds_alternative<hipblaslt_complex_float>(inputs.beta)
                ?  std::to_string(std::get<hipblaslt_complex_float>(inputs.beta).imag())
                : std::to_string(std::get<hipblaslt_complex_double>(inputs.beta).imag()))
            : std::to_string(0.0f);
    }

    // Maps one operand's scale configuration onto the hipblaslt-bench --scaleA/--scaleB
    // option values (hipblaslt_scaling_format). Block scaling is carried by the MX scale
    // tensor: useScaleAB() is deliberately left empty for MX problems so that they match
    // the UseScaleAB: '' ProblemType in the MX logic files, so it cannot be the only
    // source here. Block_32_UE8M0_32_8_EXT is indistinguishable from Block_32_UE8M0 at
    // this layer -- both set an E8 scale with block 32, and the pre-swizzled layout is a
    // property of the selected solution -- so it is reported as the former.
    inline int benchScaleFormat(rocisa::DataType   mxType,
                                size_t             mxBlock,
                                const std::string& useScaleAB)
    {
        if(mxBlock)
        {
            switch(mxType)
            {
            case rocisa::DataType::E8:
                // 128: hipblaslt_scaling_format::Block_128_UE8M0, numbered as
                // HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT.
                return mxBlock == 32    ? 3
                       : mxBlock == 16  ? 4
                       : mxBlock == 128 ? HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT
                                        : 0;
            case rocisa::DataType::Float8:
                return mxBlock == 32 ? 5 : mxBlock == 16 ? 6 : 0;
            case rocisa::DataType::E5M3:
                return mxBlock == 32 ? 7 : mxBlock == 16 ? 8 : 0;
            default:
                return 0;
            }
        }
        if(useScaleAB == "Vector")
            return 2;
        if(useScaleAB == "Scalar")
            return 1;
        return 0;
    }

    // MXScaleFormat id of HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT, the only
    // layout that sets it.
    constexpr int kMXScaleFormatHostPreSwizzle128x4
        = static_cast<int>(TensileLite::MXScaleFormat::HostPreSwizzle128x4);

    inline int benchScaleAFormat(const TensileLite::ContractionProblemGemm& problem)
    {
        if(problem.mxBlockA() && problem.mxScaleFormat() == kMXScaleFormatHostPreSwizzle128x4)
            return HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
        return benchScaleFormat(problem.mxTypeA(), problem.mxBlockA(), problem.useScaleAB());
    }

    inline int benchScaleBFormat(const TensileLite::ContractionProblemGemm& problem)
    {
        if(problem.mxBlockB() && problem.mxScaleFormat() == kMXScaleFormatHostPreSwizzle128x4)
            return HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
        return benchScaleFormat(problem.mxTypeB(), problem.mxBlockB(), problem.useScaleAB());
    }
    /// True on the W4A16 group-scale path.
    inline bool isW4A16(const TensileLite::ContractionProblemGemm& problem)
    {
        return problem.scaleBlockSizeA() != 0;
    }

    /// hipblaslt-bench --scaleA value (client scaleInt2Enum); MX formats unchanged.
    inline int benchScaleModeA(const TensileLite::ContractionProblemGemm& problem)
    {
        if(!isW4A16(problem))
            return benchScaleAFormat(problem);
        // Public VEC*_{16BF,16F}[_ZP]_EXT values 1006..1017,
        // laid out [scale type][zero-point][group size].
        int base;
        switch(problem.tensor(TensileLite::ContractionProblemGemm::TENSOR::SCALEA).dataType())
        {
        case rocisa::DataType::BFloat16:
            base = 1006;
            break;
        case rocisa::DataType::Half:
            base = 1012;
            break;
        default:
            return 0;
        }
        int group;
        switch(problem.scaleBlockSizeA())
        {
        case 32:
            group = 0;
            break;
        case 64:
            group = 1;
            break;
        case 128:
            group = 2;
            break;
        default:
            return 0;
        }
        return base + group + (problem.scaleZeroPointA() ? 3 : 0);
    }

    /// Same for B, which carries no scale on the w4a16 path.
    inline int benchScaleModeB(const TensileLite::ContractionProblemGemm& problem)
    {
        return isW4A16(problem) ? 0 : benchScaleBFormat(problem);
    }

    /// Return the bench encoding name, or empty to omit an inapplicable/unknown encoding.
    inline const char* benchInt4Encoding(const TensileLite::ContractionProblemGemm& problem)
    {
        if(!isW4A16(problem))
            return "";
        const int encoding = static_cast<int>(problem.int4EncodingA());
        if(encoding < 0 || encoding >= HIPBLASLT_INT4_ENCODING_END_EXT)
            return "";
        return hipblaslt_int4_encoding_to_string(static_cast<hipblasLtInt4Encoding_t>(encoding));
    }

    int codeObjectRotationCopies();

    // The bench options for the code object rotation the library runs with, so the
    // logged command times the GEMM the same way; empty without rotation.
    std::string benchIcacheRotateOption()
    {
        int const copies = codeObjectRotationCopies();
        return copies > 0 ? "--icache_rotate " + std::to_string(copies) : std::string();
    }

    /**
     * Whether `library`'s SolutionUID map can resolve UIDs on a device. The
     * process loads one library, for the first device it initializes, so its
     * map cannot name the solutions of a device of another architecture.
     *
     * @param library  The library.
     * @param deviceId The device.
     * @return rocblaslt_status_success, rocblaslt_status_not_supported when no
     *         map is loaded, or rocblaslt_status_arch_mismatch when the map is
     *         for another architecture.
     * @throws Nothing beyond what loading the map throws.
     */
    rocblaslt_status uidMapStatusForDevice(
        TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm> const& library,
        int                                                                            deviceId)
    {
        using UidMappingStatus = TensileLite::MasterSolutionLibrary<
            TensileLite::ContractionProblemGemm>::UidMappingStatus;
        if(library.uidMappingStatus() != UidMappingStatus::Loaded)
            return rocblaslt_status_not_supported;
        if(!rocblaslt::uidMappingServesArch(library.uidMappingPath,
                                            rocblaslt_internal_get_arch_name(deviceId)))
            return rocblaslt_status_arch_mismatch;
        return rocblaslt_status_success;
    }

    /**
     * The UID a logged hipblaslt-bench command may select the solution at
     * `index` by, or 0 when the command has to name the index.
     *
     * @param library   The library the solution is launched from.
     * @param hardware  The device's hardware.
     * @param deviceId  The device; a UID map that cannot resolve UIDs on it
     *                  makes the command name the index.
     * @param index     The index of the launched solution.
     * @param storedUid The UID the algo of `index` stores, or 0 when it stores
     *                  none, in which case the solution's own UID is logged.
     * @return The UID, or 0. 0 when the solution at `index` stores another UID
     *         than `storedUid`, as replay, through getSolutionByUid, would
     *         reject that UID.
     * @throws Nothing beyond what resolving the solution throws.
     */
    uint64_t loggedSolutionUid(
        TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm> const& library,
        TensileLite::Hardware const&                                                   hardware,
        int                                                                            deviceId,
        int                                                                            index,
        uint64_t                                                                       storedUid)
    {
        // A JIT or local index would make the shipped library load a shard.
        if(!rocblaslt::isShippedSolutionIndex(index))
            return 0;
        if(uidMapStatusForDevice(library, deviceId) != rocblaslt_status_success)
            return 0;
        auto solution = library.resolveSolutionByIndex(hardware, index);
        if(!solution)
            return 0;
        const uint64_t uid = storedUid != 0 ? storedUid : solution->solutionUid;
        return rocblaslt::replayableSolutionUid(
            index, uid, solution->solutionUid, library.uidMapping());
    }

    inline void logBenchFromTensileDataGemm(const TensileLite::ContractionProblemGemm& problem,
                                            const TensileLite::ContractionInputs&      inputs,
                                            const int&     solutionIndex,
                                            uint64_t       solutionUid,
                                            bool           flush,
                                            const int32_t& rotatingBufferSize,
                                            const int32_t& coldIterations,
                                            const int32_t& hotIterations,
                                            bool           isCpp)
    {
        bool isComplexInput = (problem.a().dataType() == rocisa::DataType::ComplexFloat
                               || problem.a().dataType() == rocisa::DataType::ComplexDouble
                               || isLowpComplex(problem.a().dataType()));
        const char* int4Encoding = benchInt4Encoding(problem);
        const auto  selector       = rocblaslt::benchSolutionSelector(solutionIndex, solutionUid);

        auto s = log_str(
            __func__,
            "--api_method",
            isCpp ? "cpp" : "c",
            "-m",
            problem.c().sizes()[0],
            "-n",
            problem.c().sizes()[1],
            "-k",
            problem.a().sizes()[problem.boundIndices()[0].a],
            "--lda",
            problem.a().strides()[1],
            "--ldb",
            problem.b().strides()[1],
            "--ldc",
            problem.c().strides()[1],
            "--ldd",
            problem.d().strides()[1],
            problem.tensor(TensileLite::ContractionProblemGemm::TENSOR::E).strides().size()
                ? "--lde"
                : "",
            problem.tensor(TensileLite::ContractionProblemGemm::TENSOR::E).strides().size()
                ? std::to_string(
                      problem.tensor(TensileLite::ContractionProblemGemm::TENSOR::E).strides()[1])
                : "",
            "--stride_a",
            problem.a().strides()[2],
            "--stride_b",
            problem.b().strides()[2],
            "--stride_c",
            problem.c().strides()[2],
            "--stride_d",
            problem.d().strides()[2],
            problem.tensor(TensileLite::ContractionProblemGemm::TENSOR::E).strides().size()
                ? "--stride_e"
                : "",
            problem.tensor(TensileLite::ContractionProblemGemm::TENSOR::E).strides().size()
                ? std::to_string(
                      problem.tensor(TensileLite::ContractionProblemGemm::TENSOR::E).strides()[2])
                : "",
            "--alpha",
            getAlphaRealAsString(inputs, isComplexInput),
            "--alphai",
            getAlphaImagAsString(inputs, isComplexInput),
            "--beta",
            getBetaRealAsString(inputs, isComplexInput),
            "--betai",
            getBetaImagAsString(inputs, isComplexInput),
            "--transA",
            problem.transA() ? "T" : "N",
            "--transB",
            problem.transB() ? "T" : "N",
            "--batch_count",
            problem.batchSize(0),
            "--batch_mode",
            problem.batchMode(),
            "--scaleA",
            benchScaleModeA(problem),
            "--scaleB",
            benchScaleModeB(problem),
            int4Encoding[0] ? "--int4_encoding" : "",
            int4Encoding,
            problem.useScaleCD() ? "--scaleC" : "",
            problem.useScaleCD() ? "--scaleD" : "",
            problem.swizzleTensorA() ? "--swizzleA" : "",
            problem.swizzleTensorB() ? "--swizzleB" : "",
            rocblaslt::benchAlphaFlag(problem),
            problem.useGradient() ? "--gradient" : "",
            problem.useE() ? "--use_e" : "",
            problem.useBias() ? "--bias_vector" : "",
            problem.useBias() ? "--bias_source" : "",
            problem.useBias() ? problem.tensor(problem.biasSrc()).getName() : "",
            problem.useBias() ? "--bias_stride" : "",
            problem.useBias() ? std::to_string((problem.bias().strides())[2]) : "",
            "--a_type",
            hipDataType_to_bench_string(tensile2HipType(problem.a().dataType())),
            "--b_type",
            hipDataType_to_bench_string(tensile2HipType(problem.b().dataType())),
            "--c_type",
            hipDataType_to_bench_string(tensile2HipType(problem.c().dataType())),
            "--d_type",
            hipDataType_to_bench_string(tensile2HipType(problem.d().dataType())),
            "--scale_type",
            hipDataType_to_bench_string(tensile2HipType(problem.alphaType())),
            "--bias_type",
            hipDataType_to_bench_string(tensile2HipType(problem.bias().dataType())),
            problem.useE() ? "--aux_type" : "",
            problem.useE() ? hipDataType_to_bench_string(tensile2HipType(problem.e().dataType()))
                           : "",
            problem.getParams().gsu() ? "--splitk" : "",
            problem.getParams().gsu() ? std::to_string(problem.getParams().gsu()) : "",
            problem.getParams().wgm() ? "--wgm" : "",
            problem.getParams().wgm() ? std::to_string(problem.getParams().wgm()) : "",
            "--compute_type",
            tensileComputeInputType_to_bench_string(problem.computeType(),
                                                    problem.f32XdlMathOp(),
                                                    problem.computeInputTypeA(),
                                                    problem.computeInputTypeB(),
                                                    problem.a().dataType(),
                                                    problem.b().dataType()),
            "--algo_method",
            selector.algoMethod,
            selector.option,
            selector.value,
            "--activation_type",
            tensileActivationtType_to_bench_string(problem.getParams().activationEnum()),
            flush ? "--flush" : "",
            benchIcacheRotateOption(),
            "--any_stride",
            "--rotating",
            rotatingBufferSize,
            "--cold_iters",
            coldIterations,
            "--iters",
            hotIterations);

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
            log_bench_from_str(s);
        if(rocblaslt::Debug::Instance().printLogAsMarker())
        {
            rocblaslt::Debug::Instance().logMarkerStart(s.c_str());
        }
        if(rocblaslt::Debug::Instance().benchPrintCommand())
        {
            std::cout << s << std::endl;
            rocblaslt::Debug::Instance().setBenchPrint(false);
        }
    }

    inline void logProfileFromTensileDataGemm(const TensileLite::ContractionProblemGemm& problem,
                                              const TensileLite::ContractionInputs&      inputs,
                                              const int&     solutionIndex,
                                              uint64_t       solutionUid,
                                              bool           flush,
                                              const int32_t& rotatingBufferSize,
                                              const int32_t& coldIterations,
                                              const int32_t& hotIterations,
                                              bool           isCpp)
    {
        bool isComplexInput = (problem.a().dataType() == rocisa::DataType::ComplexFloat
                               || problem.a().dataType() == rocisa::DataType::ComplexDouble
                               || isLowpComplex(problem.a().dataType()));
        const auto selector       = rocblaslt::benchSolutionSelector(solutionIndex, solutionUid);

        log_profile("matmul",
                    "M",
                    problem.c().sizes()[0],
                    "N",
                    problem.c().sizes()[1],
                    "K",
                    problem.a().sizes()[problem.boundIndices()[0].a],
                    "lda",
                    problem.a().strides()[1],
                    "ldb",
                    problem.b().strides()[1],
                    "ldc",
                    problem.c().strides()[1],
                    "ldd",
                    problem.d().strides()[1],
                    "stride_a",
                    problem.a().strides()[2],
                    "stride_b",
                    problem.b().strides()[2],
                    "stride_c",
                    problem.c().strides()[2],
                    "stride_d",
                    problem.d().strides()[2],
                    "alpha",
                    getAlphaRealAsString(inputs, isComplexInput),
                    "alphai",
                    getAlphaImagAsString(inputs, isComplexInput),
                    "beta",
                    getBetaRealAsString(inputs, isComplexInput),
                    "betai",
                    getBetaImagAsString(inputs, isComplexInput),
                    "transA",
                    problem.transA() ? "T" : "N",
                    "transB",
                    problem.transB() ? "T" : "N",
                    "batch_count",
                    problem.batchSize(0),
                    "batch_mode",
                    problem.batchMode(),
                    "scaleA",
                    benchScaleAFormat(problem),
                    "scaleB",
                    benchScaleBFormat(problem),
                    "scaleC",
                    problem.useScaleCD() ? 1 : 0,
                    "scaleD",
                    problem.useScaleCD() ? 1 : 0,
                    "swizzleA",
                    problem.swizzleTensorA() ? "true" : "false",
                    "swizzleB",
                    problem.swizzleTensorB() ? "true" : "false",
                    "scaleAlpha_vector",
                    rocblaslt::logVectorAlpha(problem) ? "true" : "false",
                    "device_scalar_alpha",
                    problem.getParams().deviceScalarAlpha() ? "true" : "false",
                    "gradient",
                    problem.useGradient() ? "true" : "false",
                    "use_e",
                    problem.useE() ? "true" : "false",
                    "bias_vector",
                    problem.useBias() ? "true" : "false",
                    "bias_source",
                    problem.useBias() ? problem.tensor(problem.biasSrc()).getName() : "d",
                    "bias_stride",
                    problem.useBias() ? (problem.bias().strides())[2] : 0,
                    "a_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.a().dataType())),
                    "b_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.b().dataType())),
                    "c_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.c().dataType())),
                    "d_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.d().dataType())),
                    "scale_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.alphaType())),
                    "bias_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.bias().dataType())),
                    "aux_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.e().dataType())),
                    "compute_type",
                    tensileComputeInputType_to_profile_string(problem.computeType(),
                                                              problem.f32XdlMathOp(),
                                                              problem.computeInputTypeA(),
                                                              problem.computeInputTypeB(),
                                                              problem.a().dataType(),
                                                              problem.b().dataType()),
                    "algo_method",
                    selector.profileAlgoMethod,
                    "solution_index",
                    solutionIndex,
                    "solution_uid",
                    selector.uidText,
                    "activation_type",
                    tensileActivationtType_to_bench_string(problem.getParams().activationEnum()),
                    "flush",
                    flush ? "true" : "false",
                    "any_stride",
                    "true",
                    "rotating",
                    rotatingBufferSize,
                    "cold_iters",
                    coldIterations,
                    "iters",
                    hotIterations);
    }

    inline void
        logExtendedProfileFromTensileDataGemm(const TensileLite::ContractionProblemGemm& problem,
                                              const TensileLite::ContractionInputs&      inputs,
                                              const int&         solutionIndex,
                                              uint64_t           solutionUid,
                                              const std::string& kernelName,
                                              const std::string& solutionName,
                                              bool               flush,
                                              const int32_t&     rotatingBufferSize,
                                              const int32_t&     coldIterations,
                                              const int32_t&     hotIterations,
                                              bool               isCpp)
    {
        bool isComplexInput = (problem.a().dataType() == rocisa::DataType::ComplexFloat
                               || problem.a().dataType() == rocisa::DataType::ComplexDouble
                               || isLowpComplex(problem.a().dataType()));

        log_profile("matmul",
                    "M",
                    problem.c().sizes()[0],
                    "N",
                    problem.c().sizes()[1],
                    "K",
                    problem.a().sizes()[problem.boundIndices()[0].a],
                    "lda",
                    problem.a().strides()[1],
                    "ldb",
                    problem.b().strides()[1],
                    "ldc",
                    problem.c().strides()[1],
                    "ldd",
                    problem.d().strides()[1],
                    "stride_a",
                    problem.a().strides()[2],
                    "stride_b",
                    problem.b().strides()[2],
                    "stride_c",
                    problem.c().strides()[2],
                    "stride_d",
                    problem.d().strides()[2],
                    "alpha",
                    getAlphaRealAsString(inputs, isComplexInput),
                    "alphai",
                    getAlphaImagAsString(inputs, isComplexInput),
                    "beta",
                    getBetaRealAsString(inputs, isComplexInput),
                    "betai",
                    getBetaImagAsString(inputs, isComplexInput),
                    "transA",
                    problem.transA() ? "T" : "N",
                    "transB",
                    problem.transB() ? "T" : "N",
                    "batch_count",
                    problem.batchSize(0),
                    "batch_mode",
                    problem.batchMode(),
                    "scaleA",
                    benchScaleAFormat(problem),
                    "scaleB",
                    benchScaleBFormat(problem),
                    "scaleC",
                    problem.useScaleCD() ? 1 : 0,
                    "scaleD",
                    problem.useScaleCD() ? 1 : 0,
                    "swizzleA",
                    problem.swizzleTensorA() ? "true" : "false",
                    "swizzleB",
                    problem.swizzleTensorB() ? "true" : "false",
                    "scaleAlpha_vector",
                    rocblaslt::logVectorAlpha(problem) ? "true" : "false",
                    "device_scalar_alpha",
                    problem.getParams().deviceScalarAlpha() ? "true" : "false",
                    "gradient",
                    problem.useGradient() ? "true" : "false",
                    "use_e",
                    problem.useE() ? "true" : "false",
                    "bias_vector",
                    problem.useBias() ? "true" : "false",
                    "bias_source",
                    problem.useBias() ? problem.tensor(problem.biasSrc()).getName() : "d",
                    "bias_stride",
                    problem.useBias() ? (problem.bias().strides())[2] : 0,
                    "a_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.a().dataType())),
                    "b_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.b().dataType())),
                    "c_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.c().dataType())),
                    "d_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.d().dataType())),
                    "scale_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.alphaType())),
                    "bias_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.bias().dataType())),
                    "aux_type",
                    hipDataType_to_bench_string(tensile2HipType(problem.e().dataType())),
                    "compute_type",
                    tensileComputeInputType_to_profile_string(problem.computeType(),
                                                              problem.f32XdlMathOp(),
                                                              problem.computeInputTypeA(),
                                                              problem.computeInputTypeB(),
                                                              problem.a().dataType(),
                                                              problem.b().dataType()),
                    "activation_type",
                    tensileActivationtType_to_bench_string(problem.getParams().activationEnum()),
                    "flush",
                    flush ? "true" : "false",
                    "any_stride",
                    "true",
                    "rotating",
                    rotatingBufferSize,
                    "cold_iters",
                    coldIterations,
                    "iters",
                    hotIterations,
                    "algo_method",
                    rocblaslt::extendedProfileAlgoMethod(solutionUid),
                    "solution_index",
                    solutionIndex,
                    "solution_uid",
                    rocblaslt::profileSolutionUid(solutionUid),
                    "solution_Name",
                    solutionName,
                    "kernel_name",
                    kernelName);
    }

    inline void
        logBenchFromTensileDataGemm(const TensileLite::ContractionProblemGroupedGemm& problem,
                                    const TensileLite::ContractionGroupedInputs&      inputs,
                                    const int&                                        solutionIndex,
                                    uint64_t                                          solutionUid,
                                    bool                                              flush,
                                    const int32_t& rotatingBufferSize,
                                    const int32_t& coldIterations,
                                    const int32_t& hotIterations,
                                    bool           isCpp)
    {
        size_t            gemmCount = problem.gemms.size();
        std::stringstream grouped_gemm_bench_string;
        for(int i = 0; i < gemmCount; ++i)
        {
            grouped_gemm_bench_string << " -m " << problem.gemms[i].c().sizes()[0];
            grouped_gemm_bench_string << " -n " << problem.gemms[i].c().sizes()[1];
            grouped_gemm_bench_string
                << " -k " << problem.gemms[i].a().sizes()[problem.gemms[i].boundIndices()[0].a];
            grouped_gemm_bench_string << " --lda " << problem.gemms[i].a().strides()[1];
            grouped_gemm_bench_string << " --ldb " << problem.gemms[i].b().strides()[1];
            grouped_gemm_bench_string << " --ldc " << problem.gemms[i].c().strides()[1];
            grouped_gemm_bench_string << " --ldd " << problem.gemms[i].d().strides()[1];
            if(problem.gemms[i]
                   .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                   .strides()
                   .size())
                grouped_gemm_bench_string
                    << " --lde "
                    << problem.gemms[i]
                           .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                           .strides()[1];
            grouped_gemm_bench_string << " --stride_a " << problem.gemms[i].a().strides()[2];
            grouped_gemm_bench_string << " --stride_b " << problem.gemms[i].b().strides()[2];
            grouped_gemm_bench_string << " --stride_c " << problem.gemms[i].c().strides()[2];
            grouped_gemm_bench_string << " --stride_d " << problem.gemms[i].d().strides()[2];
            if(problem.gemms[i]
                   .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                   .strides()
                   .size())
                grouped_gemm_bench_string
                    << " --stride_e "
                    << problem.gemms[i]
                           .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                           .strides()[2];
        }
        const char* int4Encoding = benchInt4Encoding(problem.gemms[0]);
        const auto  selector     = rocblaslt::benchSolutionSelector(solutionIndex, solutionUid);

        auto s = log_str(
            __func__,
            "--api_method",
            isCpp ? "cpp" : "c",
            "--grouped_gemm",
            grouped_gemm_bench_string.str(),
            "--alpha",
            ToString(inputs.grouped[0].alpha),
            "--beta",
            ToString(inputs.grouped[0].beta),
            "--transA",
            problem.gemms[0].transA() ? "T" : "N",
            "--transB",
            problem.gemms[0].transB() ? "T" : "N",
            "--batch_count",
            problem.gemms[0].batchSize(0),
            "--scaleA",
            benchScaleModeA(problem.gemms[0]),
            "--scaleB",
            benchScaleModeB(problem.gemms[0]),
            int4Encoding[0] ? "--int4_encoding" : "",
            int4Encoding,
            problem.gemms[0].useScaleCD() ? "--scaleC" : "",
            problem.gemms[0].useScaleCD() ? "--scaleD" : "",
            problem.gemms[0].swizzleTensorA() ? "--swizzleA" : "",
            problem.gemms[0].swizzleTensorB() ? "--swizzleB" : "",
            rocblaslt::benchAlphaFlag(problem.gemms[0]),
            problem.gemms[0].useGradient() ? "--gradient" : "",
            problem.gemms[0].useE() ? "--use_e" : "",
            problem.gemms[0].useBias() ? "--bias_vector" : "",
            problem.gemms[0].useBias() ? "--bias_source" : "",
            problem.gemms[0].useBias()
                ? problem.gemms[0].tensor(problem.gemms[0].biasSrc()).getName()
                : "",
            "--a_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].a().dataType())),
            "--b_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].b().dataType())),
            "--c_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].c().dataType())),
            "--d_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].d().dataType())),
            "--scale_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].alphaType())),
            "--bias_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].bias().dataType())),
            problem.gemms[0].useE() ? "--aux_type" : "",
            problem.gemms[0].useE()
                ? hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].e().dataType()))
                : "",
            problem.gemms[0].getParams().gsu() ? "--splitk" : "",
            problem.gemms[0].getParams().gsu() ? std::to_string(problem.gemms[0].getParams().gsu())
                                               : "",
            problem.gemms[0].getParams().wgm() ? "--wgm" : "",
            problem.gemms[0].getParams().wgm() ? std::to_string(problem.gemms[0].getParams().wgm())
                                               : "",
            "--compute_type",
            tensileComputeInputType_to_bench_string(problem.gemms[0].computeType(),
                                                    problem.gemms[0].f32XdlMathOp(),
                                                    problem.gemms[0].computeInputTypeA(),
                                                    problem.gemms[0].computeInputTypeB(),
                                                    problem.gemms[0].a().dataType(),
                                                    problem.gemms[0].b().dataType()),
            "--algo_method",
            selector.algoMethod,
            selector.option,
            selector.value,
            "--activation_type",
            tensileActivationtType_to_bench_string(problem.gemms[0].getParams().activationEnum()),
            flush ? "--flush" : "",
            benchIcacheRotateOption(),
            "--any_stride",
            "--rotating",
            rotatingBufferSize,
            "--cold_iters",
            coldIterations,
            "--iters",
            hotIterations);

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
            log_bench_from_str(s);
        if(rocblaslt::Debug::Instance().printLogAsMarker())
        {
            rocblaslt::Debug::Instance().logMarkerStart(s.c_str());
        }
        if(rocblaslt::Debug::Instance().benchPrintCommand())
        {
            std::cout << s << std::endl;
            rocblaslt::Debug::Instance().setBenchPrint(false);
        }
    }

    inline void
        logProfileFromTensileDataGemm(const TensileLite::ContractionProblemGroupedGemm& problem,
                                      const TensileLite::ContractionGroupedInputs&      inputs,
                                      const int&     solutionIndex,
                                      uint64_t       solutionUid,
                                      bool           flush,
                                      const int32_t& rotatingBufferSize,
                                      const int32_t& coldIterations,
                                      const int32_t& hotIterations,
                                      bool           isCpp)
    {
        const auto        selector  = rocblaslt::benchSolutionSelector(solutionIndex, solutionUid);
        size_t            gemmCount = problem.gemms.size();
        std::stringstream grouped_gemm_profile_string;
        for(int i = 0; i < gemmCount; ++i)
        {
            grouped_gemm_profile_string << " m: " << problem.gemms[i].c().sizes()[0] << ",";
            grouped_gemm_profile_string << " n: " << problem.gemms[i].c().sizes()[1] << ",";
            grouped_gemm_profile_string
                << " k: " << problem.gemms[i].a().sizes()[problem.gemms[i].boundIndices()[0].a]
                << ",";
            grouped_gemm_profile_string << " lda: " << problem.gemms[i].a().strides()[1] << ",";
            grouped_gemm_profile_string << " ldb: " << problem.gemms[i].b().strides()[1] << ",";
            grouped_gemm_profile_string << " ldc: " << problem.gemms[i].c().strides()[1] << ",";
            grouped_gemm_profile_string << " ldd: " << problem.gemms[i].d().strides()[1] << ",";
            if(problem.gemms[i]
                   .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                   .strides()
                   .size())
                grouped_gemm_profile_string
                    << " lde: "
                    << problem.gemms[i]
                           .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                           .strides()[1]
                    << ",";
            grouped_gemm_profile_string << " stride_a: " << problem.gemms[i].a().strides()[2]
                                        << ",";
            grouped_gemm_profile_string << " stride_b: " << problem.gemms[i].b().strides()[2]
                                        << ",";
            grouped_gemm_profile_string << " stride_c: " << problem.gemms[i].c().strides()[2]
                                        << ",";
            if(i != (gemmCount - 1))
            {
                grouped_gemm_profile_string << " stride_d: " << problem.gemms[i].d().strides()[2]
                                            << ",";
                if(problem.gemms[i]
                       .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                       .strides()
                       .size())
                    grouped_gemm_profile_string
                        << " stride_e: "
                        << problem.gemms[i]
                               .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                               .strides()[2]
                        << ",";
            }
            else
            {
                grouped_gemm_profile_string << " stride_d: " << problem.gemms[i].d().strides()[2];
                if(problem.gemms[i]
                       .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                       .strides()
                       .size())
                    grouped_gemm_profile_string
                        << " stride_e: "
                        << problem.gemms[i]
                               .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                               .strides()[2];
            }
        }
        log_profile(
            "matmul",
            "grouped_gemm",
            grouped_gemm_profile_string.str(),
            "alpha",
            ToString(inputs.grouped[0].alpha),
            "beta",
            ToString(inputs.grouped[0].beta),
            "transA",
            problem.gemms[0].transA() ? "T" : "N",
            "transB",
            problem.gemms[0].transB() ? "T" : "N",
            "batch_count",
            problem.gemms[0].batchSize(0),
            "scaleA",
            benchScaleAFormat(problem.gemms[0]),
            "scaleB",
            benchScaleBFormat(problem.gemms[0]),
            "scaleC",
            problem.gemms[0].useScaleCD() ? 1 : 0,
            "scaleD",
            problem.gemms[0].useScaleCD() ? 1 : 0,
            "swizzleA",
            problem.gemms[0].swizzleTensorA() ? "true" : "false",
            "swizzleB",
            problem.gemms[0].swizzleTensorB() ? "true" : "false",
            "scaleAlpha_vector",
            rocblaslt::logVectorAlpha(problem.gemms[0]) ? "true" : "false",
            "device_scalar_alpha",
            problem.gemms[0].getParams().deviceScalarAlpha() ? "true" : "false",
            "gradient",
            problem.gemms[0].useGradient() ? "true" : "false",
            "use_e",
            problem.gemms[0].useE() ? "true" : "false",
            "bias_vector",
            problem.gemms[0].useBias() ? "true" : "false",
            "bias_source",
            problem.gemms[0].useBias()
                ? problem.gemms[0].tensor(problem.gemms[0].biasSrc()).getName()
                : "d",
            "a_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].a().dataType())),
            "b_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].b().dataType())),
            "c_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].c().dataType())),
            "d_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].d().dataType())),
            "scale_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].alphaType())),
            "bias_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].bias().dataType())),
            "aux_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].e().dataType())),
            "compute_type",
            tensileComputeInputType_to_profile_string(problem.gemms[0].computeType(),
                                                      problem.gemms[0].f32XdlMathOp(),
                                                      problem.gemms[0].computeInputTypeA(),
                                                      problem.gemms[0].computeInputTypeB(),
                                                      problem.gemms[0].a().dataType(),
                                                      problem.gemms[0].b().dataType()),
            "algo_method",
            selector.profileAlgoMethod,
            "solution_index",
            solutionIndex,
            "solution_uid",
            selector.uidText,
            "activation_type",
            tensileActivationtType_to_bench_string(problem.gemms[0].getParams().activationEnum()),
            "flush",
            flush ? "true" : "false",
            "any_stride",
            "true",
            "rotating",
            rotatingBufferSize,
            "cold_iters",
            coldIterations,
            "iters",
            hotIterations);
    }
    inline void logExtendedProfileFromTensileDataGemm(
        const TensileLite::ContractionProblemGroupedGemm& problem,
        const TensileLite::ContractionGroupedInputs&      inputs,
        const int&                                        solutionIndex,
        uint64_t                                          solutionUid,
        const std::string&                                kernelName,
        const std::string&                                solutionName,
        bool                                              flush,
        const int32_t&                                    rotatingBufferSize,
        const int32_t&                                    coldIterations,
        const int32_t&                                    hotIterations,
        bool                                              isCpp)
    {
        size_t            gemmCount = problem.gemms.size();
        std::stringstream grouped_gemm_profile_string;
        for(int i = 0; i < gemmCount; ++i)
        {
            grouped_gemm_profile_string << " m: " << problem.gemms[i].c().sizes()[0] << ",";
            grouped_gemm_profile_string << " n: " << problem.gemms[i].c().sizes()[1] << ",";
            grouped_gemm_profile_string
                << " k: " << problem.gemms[i].a().sizes()[problem.gemms[i].boundIndices()[0].a]
                << ",";
            grouped_gemm_profile_string << " lda: " << problem.gemms[i].a().strides()[1] << ",";
            grouped_gemm_profile_string << " ldb: " << problem.gemms[i].b().strides()[1] << ",";
            grouped_gemm_profile_string << " ldc: " << problem.gemms[i].c().strides()[1] << ",";
            grouped_gemm_profile_string << " ldd: " << problem.gemms[i].d().strides()[1] << ",";
            if(problem.gemms[i]
                   .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                   .strides()
                   .size())
                grouped_gemm_profile_string
                    << " lde: "
                    << problem.gemms[i]
                           .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                           .strides()[1]
                    << ",";
            grouped_gemm_profile_string << " stride_a: " << problem.gemms[i].a().strides()[2]
                                        << ",";
            grouped_gemm_profile_string << " stride_b: " << problem.gemms[i].b().strides()[2]
                                        << ",";
            grouped_gemm_profile_string << " stride_c: " << problem.gemms[i].c().strides()[2]
                                        << ",";
            if(i != (gemmCount - 1))
            {
                grouped_gemm_profile_string << " stride_d: " << problem.gemms[i].d().strides()[2]
                                            << ",";
                if(problem.gemms[i]
                       .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                       .strides()
                       .size())
                    grouped_gemm_profile_string
                        << " stride_e: "
                        << problem.gemms[i]
                               .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                               .strides()[2]
                        << ",";
            }
            else
            {
                grouped_gemm_profile_string << " stride_d: " << problem.gemms[i].d().strides()[2];
                if(problem.gemms[i]
                       .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                       .strides()
                       .size())
                    grouped_gemm_profile_string
                        << " stride_e: "
                        << problem.gemms[i]
                               .tensor(TensileLite::ContractionProblemGemm::TENSOR::E)
                               .strides()[2];
            }
        }
        log_profile(
            "matmul",
            "grouped_gemm",
            grouped_gemm_profile_string.str(),
            "alpha",
            ToString(inputs.grouped[0].alpha),
            "beta",
            ToString(inputs.grouped[0].beta),
            "transA",
            problem.gemms[0].transA() ? "T" : "N",
            "transB",
            problem.gemms[0].transB() ? "T" : "N",
            "batch_count",
            problem.gemms[0].batchSize(0),
            "scaleA",
            benchScaleAFormat(problem.gemms[0]),
            "scaleB",
            benchScaleBFormat(problem.gemms[0]),
            "scaleC",
            problem.gemms[0].useScaleCD() ? 1 : 0,
            "scaleD",
            problem.gemms[0].useScaleCD() ? 1 : 0,
            "swizzleA",
            problem.gemms[0].swizzleTensorA() ? "true" : "false",
            "swizzleB",
            problem.gemms[0].swizzleTensorB() ? "true" : "false",
            "scaleAlpha_vector",
            rocblaslt::logVectorAlpha(problem.gemms[0]) ? "true" : "false",
            "device_scalar_alpha",
            problem.gemms[0].getParams().deviceScalarAlpha() ? "true" : "false",
            "gradient",
            problem.gemms[0].useGradient() ? "true" : "false",
            "use_e",
            problem.gemms[0].useE() ? "true" : "false",
            "bias_vector",
            problem.gemms[0].useBias() ? "true" : "false",
            "bias_source",
            problem.gemms[0].useBias()
                ? problem.gemms[0].tensor(problem.gemms[0].biasSrc()).getName()
                : "d",
            "a_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].a().dataType())),
            "b_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].b().dataType())),
            "c_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].c().dataType())),
            "d_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].d().dataType())),
            "scale_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].alphaType())),
            "bias_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].bias().dataType())),
            "aux_type",
            hipDataType_to_bench_string(tensile2HipType(problem.gemms[0].e().dataType())),
            "compute_type",
            tensileComputeInputType_to_profile_string(problem.gemms[0].computeType(),
                                                      problem.gemms[0].f32XdlMathOp(),
                                                      problem.gemms[0].computeInputTypeA(),
                                                      problem.gemms[0].computeInputTypeB(),
                                                      problem.gemms[0].a().dataType(),
                                                      problem.gemms[0].b().dataType()),
            "activation_type",
            tensileActivationtType_to_bench_string(problem.gemms[0].getParams().activationEnum()),
            "flush",
            flush ? "true" : "false",
            "any_stride",
            "true",
            "rotating",
            rotatingBufferSize,
            "cold_iters",
            coldIterations,
            "iters",
            hotIterations,
            "algo_method",
            rocblaslt::extendedProfileAlgoMethod(solutionUid),
            "solution_index",
            solutionIndex,
            "solution_uid",
            rocblaslt::profileSolutionUid(solutionUid),
            "solution_Name",
            solutionName,
            "kernel_name",
            kernelName);
    }
#undef GEN_BENCH_ARG

    bool mxScaleTensorNeedsPaddingFreeDim()
    {
        int deviceId = 0;
        HIP_CHECK_EXC(hipGetDevice(&deviceId));

        return rocblaslt_internal_get_arch_name(deviceId).find("gfx950") != std::string::npos;
    }

    // A Block_32_UE8M0_32_8_EXT caller pre-swizzled its scales into the padded
    // gfx950 layout the descriptor describes; every other MX caller passes its
    // own packed buffer.
    bool hostMXScalesArePacked(RocblasltContractionProblem::ScalingFormat format)
    {
        return format != RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT;
    }

    // MXScaleFormat id (tensilelite Contractions.py) that the caller's scale layout
    // requires of a solution; 0 for the layouts selection does not tell apart.
    int hostMXScaleFormat(const RocblasltContractionProblem& prob)
    {
        return (prob.scaleAType
                    == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT
                || prob.scaleBType
                       == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT)
                   ? kMXScaleFormatHostPreSwizzle128x4
                   : 0;
    }

    // The adaptive launch's occupancy probe target; none outside one.
    void setOccupancyProbe(TensileLite::ContractionProblemParameters& params,
                           const RocblasltContractionProblem&         prob)
    {
        if(const auto* launch = prob.adaptive_launch)
            params.setOccupancyProbe(launch->probeAddr, launch->epoch, launch->minGrid);
        else
            params.setOccupancyProbe(nullptr, 0, 0);
    }

    /****************************************************************
 * Construct a Tensile Problem from a RocblasltContractionProblem *
 ****************************************************************/
    auto ConstructTensileProblem(const RocblasltContractionProblem& prob)
    {
        auto a_type       = hipDataType_to_tensile_type(prob.a_type);
        auto b_type       = hipDataType_to_tensile_type(prob.b_type);
        auto c_type       = hipDataType_to_tensile_type(prob.c_type);
        auto d_type       = hipDataType_to_tensile_type(prob.d_type);
        auto compute_type = roc2TensileType(prob.compute_type, false, a_type);

        // Tensor descriptors for a, b
        TensileLite::TensorDescriptor a, b;

        // Tensile Indices for contraction problem
        TensileLite::ContractionProblemGemm::FreeIndices  freeIndex(2);
        TensileLite::ContractionProblemGemm::BoundIndices boundIndex(1);
        TensileLite::ContractionProblemGemm::BatchIndices batchIndex{{2, 2, 2, 2}};

        // Set up GEMM indices
        freeIndex[0].isA = true;
        freeIndex[1].isA = false;
        freeIndex[0].c = freeIndex[0].d = 0;
        freeIndex[1].c = freeIndex[1].d = 1;

        // We set K=0 when alpha==0.
        // This makes alpha==0 a change in the problem, and not just a change in the
        // inputs. It optimizes all problems with alpha==0 into K=0 and alpha=(don't
        // care)
        double alpha = 0, beta = 0;
        assignAlphaBeta(compute_type, a_type, prob.alpha, prob.beta, &alpha, &beta);
        auto k = prob.k && alpha ? prob.k : 0;

        // The caller pointer keeps this width. The f16 fallback below widens only
        // the tensile compute type, because those kernels accumulate in float.
        const auto scalarStorageType = compute_type;

        // fallback to f32 for f16 compute type after alpha/beta assignment
        if(prob.compute_type == rocblaslt_compute_f16)
        {
            compute_type = roc2TensileType(prob.compute_type);
        }

        // clang-format off

        // If A is transposed, swap the free and bound dimensions and their ranks
        if(prob.trans_a != HIPBLAS_OP_N)
        {
            a = {
                    "a",
                    a_type,
                    {k, prob.m, prob.batch_count},
                    {prob.row_stride_a, prob.col_stride_a, prob.batch_stride_a}
                };
            freeIndex[0].i  = 1;
            boundIndex[0].a = 0;
        }
        else
        {
            a = {
                    "a",
                    a_type,
                    {prob.m, k, prob.batch_count},
                    {prob.row_stride_a, prob.col_stride_a, prob.batch_stride_a}
                };
            freeIndex[0].i  = 0;
            boundIndex[0].a = 1;
        }

        // If B is transposed, swap the free and bound dimensions and their ranks
        if(prob.trans_b != HIPBLAS_OP_N)
        {
            b = {
                    "b",
                    b_type,
                    {prob.n, k, prob.batch_count},
                    {prob.row_stride_b, prob.col_stride_b, prob.batch_stride_b}
                };
            freeIndex[1].i  = 0;
            boundIndex[0].b = 1;
        }
        else
        {
            b = {
                    "b",
                    b_type,
                    {k, prob.n, prob.batch_count},
                    {prob.row_stride_b, prob.col_stride_b, prob.batch_stride_b}
                };
            freeIndex[1].i  = 1;
            boundIndex[0].b = 0;
        }

        // clang-format on

        // Descriptor for input matrix C
        TensileLite::TensorDescriptor c{
            "c",
            c_type,
            {prob.m, prob.n, prob.batch_count},
            {prob.row_stride_c, prob.col_stride_c, prob.batch_stride_c}};

        // Descriptor for output matrix D
        TensileLite::TensorDescriptor d{
            "d",
            d_type,
            {prob.m, prob.n, prob.batch_count},
            {prob.row_stride_d, prob.col_stride_d, prob.batch_stride_d}};

        TensileLite::TensorDescriptor e{"e"};
        TensileLite::TensorDescriptor bias{"bias"};
        TensileLite::TensorDescriptor scaleA{"scaleA"};
        TensileLite::TensorDescriptor scaleB{"scaleB"};
        TensileLite::TensorDescriptor scaleC{"scaleC"};
        TensileLite::TensorDescriptor scaleD{"scaleD"};
        TensileLite::TensorDescriptor scaleAlphaVec{"scaleAlphaVec"};

        const TensileLite::TensorOps aOps
            = prob.trans_a == HIPBLAS_OP_C
                  ? TensileLite::TensorOps{TensileLite::TensorOp::ComplexConjugate()}
                  : TensileLite::TensorOps{};
        const TensileLite::TensorOps bOps
            = prob.trans_b == HIPBLAS_OP_C
                  ? TensileLite::TensorOps{TensileLite::TensorOp::ComplexConjugate()}
                  : TensileLite::TensorOps{};

        // Pass tensor operations at construction so the cached operation identifier includes them.
        TensileLite::ContractionProblemGemm tensileProblem{a,
                                                           b,
                                                           c,
                                                           d,
                                                           e,
                                                           bias,
                                                           scaleA,
                                                           scaleB,
                                                           scaleC,
                                                           scaleD,
                                                           scaleAlphaVec,
                                                           freeIndex,
                                                           batchIndex,
                                                           boundIndex,
                                                           value_category(beta),
                                                           aOps,
                                                           bOps,
                                                           {},
                                                           {},
                                                           prob.workspaceSize};

        tensileProblem.setComputeInputTypeA(
            roc2TensileComputeInputTypeA(a_type, b_type, prob.compute_type));
        tensileProblem.setComputeInputTypeB(
            roc2TensileComputeInputTypeB(a_type, b_type, prob.compute_type));

        bool isComplexInput = (a_type == rocisa::DataType::ComplexFloat
                               || a_type == rocisa::DataType::ComplexDouble);

        auto alphaBetaType = isComplexInput ? a_type : compute_type;
        // Do not load through alphaBetaType: for f16 compute it is the f32 fallback.
        const auto scalarLoadType = isComplexInput ? a_type : scalarStorageType;

        tensileProblem.setAlphaType(alphaBetaType);
        tensileProblem.setBetaType(alphaBetaType);

        // HPA is active iff sizeof(compute type) > sizeof(input type)
        tensileProblem.setHighPrecisionAccumulate(
            TensileLite::DataTypeInfo::Get(compute_type).elementSize
            > TensileLite::DataTypeInfo::Get(a_type).elementSize);

        // set batch mode
        tensileProblem.setStridedBatched(prob.strided_batch);
        tensileProblem.setBatchMode(static_cast<TensileLite::ContractionProblemGemm::BATCHMODE>(static_cast<int>(prob.batchMode)));        
        tensileProblem.setGroupedGemm(prob.grouped_gemm);
        if(prob.grouped_gemm)
            tensileProblem.setUseDeviceUserArguments(true);
        else
            tensileProblem.setUseDeviceUserArguments(false);

        if(prob.k == 0)
            tensileProblem.setAlphaRestriction(TensileLite::toScalarValueEnum(0.0));
        else
            tensileProblem.setAlphaRestriction(
                get_scalar_value_from_void_ptr(prob.alpha, scalarLoadType));

        tensileProblem.setBetaRestriction(
            get_scalar_value_from_void_ptr(prob.beta, scalarLoadType));

        // Add problem predicates for CEqualsD
        tensileProblem.setCEqualsD(prob.C == prob.D);

        if(is_e_enabled(prob.epilogue))
        {
            bool isOutput = prob.gradient ? false : true;
            auto aux_type = hipDataType_to_tensile_type(prob.aux_type);
            tensileProblem.setUseE(true);
            tensileProblem.setE(aux_type,
                                {prob.m, prob.n, prob.batch_count},
                                {prob.row_stride_e, prob.col_stride_e, prob.batch_stride_e},
                                isOutput);
        }

        // set bias mode
        auto biasSrc  = getBiasSrc(prob.epilogue);
        auto biasSize = (biasSrc == TensileLite::ContractionProblemGemm::TENSOR::B) ? d.sizes()[1]
                                                                                    : d.sizes()[0];
        tensileProblem.setUseBias(prob.bias != nullptr);
        auto biasType = hipDataType_to_tensile_type(prob.bias_type);
        tensileProblem.setBias(biasType, biasSize, prob.bias_stride, prob.gradient, biasSrc);
        tensileProblem.setParams().setBiasEnum(
            tensileUseBias(prob.epilogue) ? biasType : rocisa::DataType::None);

        // Diagnose removal of all MX setup that consumes this padding choice.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wunused-variable"
#endif
        const bool padMXScaleTensorFreeDim = mxScaleTensorNeedsPaddingFreeDim();
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

        switch(prob.scaleAType)
        {
        case RocblasltContractionProblem::ScalingFormat::None:
        case RocblasltContractionProblem::ScalingFormat::Scalar:
        case RocblasltContractionProblem::ScalingFormat::Vector:
        // Block scales use the ordinary scaleA pointer.
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP:
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT:
	    // Block_32_UE8M0_32_8_EXT (commit fe9a04d) is pre-swizzled scale data in `32x8` tile
            rocblaslt::setHostMXScaleA(tensileProblem,
                                       rocisa::DataType::E8,
                                       32,
                                       padMXScaleTensorFreeDim,
                                       hostMXScalesArePacked(prob.scaleAType));
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E8, 128, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::Float8, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::Float8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E5M3, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E5M3, 16, padMXScaleTensorFreeDim);
            break;
        }

        switch(prob.scaleBType)
        {
        case RocblasltContractionProblem::ScalingFormat::None:
        case RocblasltContractionProblem::ScalingFormat::Scalar:
        case RocblasltContractionProblem::ScalingFormat::Vector:
        // Block scales use the ordinary scaleA pointer.
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP:
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT:
	    // Block_32_UE8M0_32_8_EXT (commit fe9a04d) is pre-swizzled scale data in `32x8` tile
            rocblaslt::setHostMXScaleB(tensileProblem,
                                       rocisa::DataType::E8,
                                       32,
                                       padMXScaleTensorFreeDim,
                                       hostMXScalesArePacked(prob.scaleBType));
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E8, 128, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::Float8, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::Float8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E5M3, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E5M3, 16, padMXScaleTensorFreeDim);
            break;
        }

        setTensileScaleAB(prob, tensileProblem);

        tensileProblem.setUseScaleCD(prob.scaleC != nullptr || prob.scaleD != nullptr);
        tensileProblem.setUseScaleAlphaVec(prob.deviceScalarAlpha ? TensileLite::ScaleAlphaVecDeviceScalarBit
                                                                : prob.scaleAlphaVec != nullptr);
        tensileProblem.setParams().setDeviceScalarAlpha(prob.deviceScalarAlpha);
        tensileProblem.setScaleAlphaVec(compute_type, prob.deviceScalarAlpha ? 1 : d.sizes()[0]);
        tensileProblem.setScaleA(compute_type, 1);
        tensileProblem.setScaleB(compute_type, 1);
        tensileProblem.setScaleC(compute_type);
        tensileProblem.setScaleD(compute_type);

        RocblasltFusionInfo fusedInfo;
        if(rocblaslt_resolve_fused_a2a(prob, fusedInfo))
        {
            tensileProblem.setFusedA2A(toTensileFusedA2A(fusedInfo.mode));
            tensileProblem.setFusedA2AExtent(fusedA2AExtent(fusedInfo, prob));
            tensileProblem.setWorld(prob.fused_a2a_world);
            tensileProblem.setA2AStagingKeep(fusedInfo.a2aStagingKeep);
        }

        // set Actvation
        tensileProblem.setActivationType(is_act_enabled(prob.epilogue)
                                             ? TensileLite::ActivationType::Hipblaslt_all
                                             : TensileLite::ActivationType::None);
        tensileProblem.setActivationComputeType(compute_type);
        tensileProblem.setParams().setActivationEnum(getTensileActivationType(prob.epilogue));
        // set use gradient
        tensileProblem.setUseGradient(is_grad_enabled(prob.epilogue));

        // Forward HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT. Tri-state
        // {OFF=0, ON=1, AUTO=2}. The mode is consumed in
        // ContractionSolution::solve's SK5 arg-pack: AUTO delegates to
        // origami::streamk::select_hybrid_mode using sm_count_target as
        // the effective CU budget. Non-StreamK=5 solutions ignore it.
        tensileProblem.setParams().setStreamKTileSchedulingMode(prob.streamk_tile_scheduling_ext);
        tensileProblem.setParams().setSmCountTarget(prob.sm_count_target);
        setOccupancyProbe(tensileProblem.setParams(), prob);

        tensileProblem.setParams().setUniformSummationOrder(prob.uniform_summation_order != 0);

        // set AmaxD
        tensileProblem.setOutputAmaxD(prob.amaxD != nullptr);
        tensileProblem.setOutputPeerD(prob.dPeer != nullptr);
        tensileProblem.setAmaxD(compute_type, true);

        if(prob.compute_type == rocblaslt_compute_f32_fast_xf32)
            tensileProblem.setF32XdlMathOp(rocisa::DataType::XFloat32);

        tensileProblem.setSwizzleTensorA(prob.swizzleA);
        tensileProblem.setSwizzleTensorB(prob.swizzleB);
        tensileProblem.setMXScaleFormat(hostMXScaleFormat(prob));

        if(prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0 or
            prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT or
            prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT)
          rocblaslt::setHostMXScaleA(tensileProblem,
                                     rocisa::DataType::E8,
                                     32,
                                     padMXScaleTensorFreeDim,
                                     hostMXScalesArePacked(prob.scaleAType));
        if(prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0 or
            prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT or
            prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT)
          rocblaslt::setHostMXScaleB(tensileProblem,
                                     rocisa::DataType::E8,
                                     32,
                                     padMXScaleTensorFreeDim,
                                     hostMXScalesArePacked(prob.scaleBType));

        return tensileProblem;
    }

    void updateTensileProblem(const RocblasltContractionProblem&   prob,
                              TensileLite::ContractionProblemGemm& tensileProblem)
    {
        auto a_type       = hipDataType_to_tensile_type(prob.a_type);
        auto b_type       = hipDataType_to_tensile_type(prob.b_type);
        auto c_type       = hipDataType_to_tensile_type(prob.c_type);
        auto d_type       = hipDataType_to_tensile_type(prob.d_type);
        auto compute_type = roc2TensileType(prob.compute_type, false, a_type);

        // Tensile Indices for contraction problem
        TensileLite::ContractionProblemGemm::FreeIndices  freeIndex(2);
        TensileLite::ContractionProblemGemm::BoundIndices boundIndex(1);
        TensileLite::ContractionProblemGemm::BatchIndices batchIndex{{2, 2, 2, 2}};

        // Set up GEMM indices
        freeIndex[0].isA = true;
        freeIndex[1].isA = false;
        freeIndex[0].c = freeIndex[0].d = 0;
        freeIndex[1].c = freeIndex[1].d = 1;

        // We set K=0 when alpha==0.
        // This makes alpha==0 a change in the problem, and not just a change in the
        // inputs. It optimizes all problems with alpha==0 into K=0 and alpha=(don't
        // care)
        auto k = prob.k; // && *prob.alpha ? prob.k : 0;

        // clang-format off

        // If A is transposed, swap the free and bound dimensions and their ranks
        if(prob.trans_a != HIPBLAS_OP_N)
        {
            tensileProblem.resetTensor(TensileLite::ContractionProblemGemm::TENSOR::A,
                    a_type,
                    {k, prob.m, prob.batch_count},
                    {prob.row_stride_a, prob.col_stride_a, prob.batch_stride_a});
            freeIndex[0].i  = 1;
            boundIndex[0].a = 0;
        }
        else
        {
            tensileProblem.resetTensor(TensileLite::ContractionProblemGemm::TENSOR::A,
                    a_type,
                    {prob.m, k, prob.batch_count},
                    {prob.row_stride_a, prob.col_stride_a, prob.batch_stride_a});
            freeIndex[0].i  = 0;
            boundIndex[0].a = 1;
        }

        // If B is transposed, swap the free and bound dimensions and their ranks
        if(prob.trans_b != HIPBLAS_OP_N)
        {
            tensileProblem.resetTensor(TensileLite::ContractionProblemGemm::TENSOR::B,
                    b_type,
                    {prob.n, k, prob.batch_count},
                    {prob.row_stride_b, prob.col_stride_b, prob.batch_stride_b});
            freeIndex[1].i  = 0;
            boundIndex[0].b = 1;
        }
        else
        {
            tensileProblem.resetTensor(TensileLite::ContractionProblemGemm::TENSOR::B,
                    b_type,
                    {k, prob.n, prob.batch_count},
                    {prob.row_stride_b, prob.col_stride_b, prob.batch_stride_b});
            freeIndex[1].i  = 1;
            boundIndex[0].b = 0;
        }

        // clang-format on

        // Descriptor for input matrix C
        tensileProblem.resetTensor(TensileLite::ContractionProblemGemm::TENSOR::C,
                                   c_type,
                                   {prob.m, prob.n, prob.batch_count},
                                   {prob.row_stride_c, prob.col_stride_c, prob.batch_stride_c});

        // Descriptor for output matrix D
        tensileProblem.resetTensor(TensileLite::ContractionProblemGemm::TENSOR::D,
                                   d_type,
                                   {prob.m, prob.n, prob.batch_count},
                                   {prob.row_stride_d, prob.col_stride_d, prob.batch_stride_d});

        tensileProblem.setAOps(
            prob.trans_a == HIPBLAS_OP_C
                ? TensileLite::TensorOps{TensileLite::TensorOp::ComplexConjugate()}
                : TensileLite::TensorOps{});
        tensileProblem.setBOps(
            prob.trans_b == HIPBLAS_OP_C
                ? TensileLite::TensorOps{TensileLite::TensorOp::ComplexConjugate()}
                : TensileLite::TensorOps{});

        double alpha = 0, beta = 0;
        assignAlphaBeta(compute_type, a_type, prob.alpha, prob.beta, &alpha, &beta);

        // The caller pointer keeps this width. The f16 fallback below widens only
        // the tensile compute type, because those kernels accumulate in float.
        const auto scalarStorageType = compute_type;

        // fallback to f32 for f16 compute type after alpha/beta assignment
        if(prob.compute_type == rocblaslt_compute_f16)
        {
            compute_type = roc2TensileType(prob.compute_type);
        }

        tensileProblem.updateProblem(freeIndex, batchIndex, boundIndex, beta, prob.workspaceSize);

        tensileProblem.setComputeInputTypeA(
            roc2TensileComputeInputTypeA(a_type, b_type, prob.compute_type));
        tensileProblem.setComputeInputTypeB(
            roc2TensileComputeInputTypeB(a_type, b_type, prob.compute_type));

        bool isComplexInput = (a_type == rocisa::DataType::ComplexFloat
                               || a_type == rocisa::DataType::ComplexDouble);

        auto alphaBetaType = isComplexInput ? a_type : compute_type;
        // Do not load through alphaBetaType: for f16 compute it is the f32 fallback.
        const auto scalarLoadType = isComplexInput ? a_type : scalarStorageType;

        tensileProblem.setAlphaType(alphaBetaType);
        tensileProblem.setBetaType(alphaBetaType);

        // HPA is active iff sizeof(compute type) > sizeof(input type)
        tensileProblem.setHighPrecisionAccumulate(
            TensileLite::DataTypeInfo::Get(compute_type).elementSize
            > TensileLite::DataTypeInfo::Get(a_type).elementSize);

        // set batch mode
        tensileProblem.setStridedBatched(prob.strided_batch);
        tensileProblem.setGroupedGemm(prob.grouped_gemm);
        tensileProblem.setBatchMode(static_cast<TensileLite::ContractionProblemGemm::BATCHMODE>(static_cast<int>(prob.batchMode)));
        if(prob.grouped_gemm)
            tensileProblem.setUseDeviceUserArguments(true);
        else
            tensileProblem.setUseDeviceUserArguments(false);

        if(prob.k == 0)
            tensileProblem.setAlphaRestriction(TensileLite::toScalarValueEnum(0.0));
        else
            tensileProblem.setAlphaRestriction(
                get_scalar_value_from_void_ptr(prob.alpha, scalarLoadType));

        tensileProblem.setBetaRestriction(
            get_scalar_value_from_void_ptr(prob.beta, scalarLoadType));

        // Add problem predicates for CEqualsD
        tensileProblem.setCEqualsD(prob.C == prob.D);

        auto tensileAct = getTensileActivationType(prob.epilogue);

        auto& d = tensileProblem.tensor(TensileLite::ContractionProblemGemm::TENSOR::D);
        // set bias mode
        auto biasSrc  = getBiasSrc(prob.epilogue);
        auto biasSize = (biasSrc == TensileLite::ContractionProblemGemm::TENSOR::B) ? d.sizes()[1]
                                                                                    : d.sizes()[0];

        tensileProblem.setUseBias(prob.bias != nullptr);
        auto biasType = hipDataType_to_tensile_type(prob.bias_type);
        tensileProblem.setBias(biasType, biasSize, prob.bias_stride, prob.gradient, biasSrc);
        tensileProblem.setParams().setBiasEnum(
            tensileUseBias(prob.epilogue) ? biasType : rocisa::DataType::None);

        // Diagnose removal of all MX setup that consumes this padding choice.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wunused-variable"
#endif
        const bool padMXScaleTensorFreeDim = mxScaleTensorNeedsPaddingFreeDim();
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

        switch(prob.scaleAType)
        {
        case RocblasltContractionProblem::ScalingFormat::None:
        case RocblasltContractionProblem::ScalingFormat::Scalar:
        case RocblasltContractionProblem::ScalingFormat::Vector:
        // Block scales use the ordinary scaleA pointer.
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP:
            // The problem is reused: drop an MX block left by an earlier call.
            if(tensileProblem.mxBlockA() != 0)
                tensileProblem.setMXScaleA(rocisa::DataType::None, 0);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT:
            rocblaslt::setHostMXScaleA(tensileProblem,
                                       rocisa::DataType::E8,
                                       32,
                                       padMXScaleTensorFreeDim,
                                       hostMXScalesArePacked(prob.scaleAType));
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E8, 128, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::Float8, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::Float8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E5M3, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3:
            rocblaslt::setHostMXScaleA(
                tensileProblem, rocisa::DataType::E5M3, 16, padMXScaleTensorFreeDim);
            break;
        }

        switch(prob.scaleBType)
        {
        case RocblasltContractionProblem::ScalingFormat::None:
        case RocblasltContractionProblem::ScalingFormat::Scalar:
        case RocblasltContractionProblem::ScalingFormat::Vector:
        // Block scales use the ordinary scaleA pointer.
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16:
        case RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP:
        case RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP:
            if(tensileProblem.mxBlockB() != 0)
                tensileProblem.setMXScaleB(rocisa::DataType::None, 0);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT:
            rocblaslt::setHostMXScaleB(tensileProblem,
                                       rocisa::DataType::E8,
                                       32,
                                       padMXScaleTensorFreeDim,
                                       hostMXScalesArePacked(prob.scaleBType));
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E8, 128, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::Float8, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::Float8, 16, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E5M3, 32, padMXScaleTensorFreeDim);
            break;
        case RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3:
            rocblaslt::setHostMXScaleB(
                tensileProblem, rocisa::DataType::E5M3, 16, padMXScaleTensorFreeDim);
            break;
        }

        setTensileScaleAB(prob, tensileProblem);

        tensileProblem.setUseScaleCD(prob.scaleC != nullptr || prob.scaleD != nullptr);
        tensileProblem.setUseScaleAlphaVec(prob.deviceScalarAlpha ? TensileLite::ScaleAlphaVecDeviceScalarBit
                                                                : prob.scaleAlphaVec != nullptr);
        tensileProblem.setParams().setDeviceScalarAlpha(prob.deviceScalarAlpha);
        tensileProblem.setScaleAlphaVec(compute_type, prob.deviceScalarAlpha ? 1 : d.sizes()[0]);
        tensileProblem.setScaleA(compute_type, 1);
        tensileProblem.setScaleB(compute_type, 1);
        tensileProblem.setScaleC(compute_type);
        tensileProblem.setScaleD(compute_type);

        RocblasltFusionInfo fusedInfo;
        if(rocblaslt_resolve_fused_a2a(prob, fusedInfo))
        {
            tensileProblem.setFusedA2A(toTensileFusedA2A(fusedInfo.mode));
            tensileProblem.setFusedA2AExtent(fusedA2AExtent(fusedInfo, prob));
            tensileProblem.setWorld(prob.fused_a2a_world);
            tensileProblem.setA2AStagingKeep(fusedInfo.a2aStagingKeep);
        }
        else
        {
            tensileProblem.setFusedA2A(TensileLite::FusedA2A::Disabled);
            tensileProblem.setFusedA2AExtent(0);
            tensileProblem.setWorld(1);
            tensileProblem.setA2AStagingKeep(false);
        }

        // set Actvation
        tensileProblem.setActivationType(is_act_enabled(prob.epilogue)
                                             ? TensileLite::ActivationType::Hipblaslt_all
                                             : TensileLite::ActivationType::None);
        tensileProblem.setActivationComputeType(compute_type);
        tensileProblem.setParams().setActivationEnum(getTensileActivationType(prob.epilogue));

        // Forward HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT. See
        // companion block in ConstructTensileProblem for details.
        tensileProblem.setParams().setStreamKTileSchedulingMode(prob.streamk_tile_scheduling_ext);
        tensileProblem.setParams().setSmCountTarget(prob.sm_count_target);
        setOccupancyProbe(tensileProblem.setParams(), prob);

        tensileProblem.setParams().setUniformSummationOrder(prob.uniform_summation_order != 0);

        // set E
        if(is_e_enabled(prob.epilogue))
        {
            bool isOutput = prob.gradient ? false : true;
            auto aux_type = hipDataType_to_tensile_type(prob.aux_type);
            tensileProblem.setUseE(true);
            tensileProblem.setE(aux_type,
                                {prob.m, prob.n, prob.batch_count},
                                {prob.row_stride_e, prob.col_stride_e, prob.batch_stride_e},
                                isOutput);
        }

        // set gradient
        tensileProblem.setUseGradient(is_grad_enabled(prob.epilogue));

        // set AmaxD
        tensileProblem.setOutputAmaxD(prob.amaxD != nullptr);
        tensileProblem.setOutputPeerD(prob.dPeer != nullptr);
        tensileProblem.setAmaxD(compute_type, true);

        if(prob.compute_type == rocblaslt_compute_f32_fast_xf32)
            tensileProblem.setF32XdlMathOp(rocisa::DataType::XFloat32);
        else
            tensileProblem.setF32XdlMathOp(rocisa::DataType::Float);

        tensileProblem.setSwizzleTensorA(prob.swizzleA);
        tensileProblem.setSwizzleTensorB(prob.swizzleB);
        tensileProblem.setMXScaleFormat(hostMXScaleFormat(prob));

	if(prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0 or
   	   prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT or
   	   prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT)
	    rocblaslt::setHostMXScaleA(tensileProblem,
	                               rocisa::DataType::E8,
	                               32,
	                               padMXScaleTensorFreeDim,
	                               hostMXScalesArePacked(prob.scaleAType));
	if(prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0 or
   	   prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT or
   	   prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT)
	    rocblaslt::setHostMXScaleB(tensileProblem,
	                               rocisa::DataType::E8,
	                               32,
	                               padMXScaleTensorFreeDim,
	                               hostMXScalesArePacked(prob.scaleBType));
    }

    rocisa::DataType computeTypeToRocisaDataType(rocblaslt_compute_type compute_type)
    {
        switch(compute_type)
        {
        case rocblaslt_compute_f16:
            return rocisa::DataType::Half;

        case rocblaslt_compute_f32:
            // Case f32 is often the base type for f32_r compute
            return rocisa::DataType::Float;

        case rocblaslt_compute_f32_fast_xf32:
            return rocisa::DataType::XFloat32;

        case rocblaslt_compute_f64:
        case rocblaslt_compute_f64_emulated_fixedpoint: // native fallback path
            return rocisa::DataType::Double;

        case rocblaslt_compute_f32_emulated_fixedpoint: // native fallback path
            return rocisa::DataType::Float;

        case rocblaslt_compute_i32:
            return rocisa::DataType::Int32;

        case rocblaslt_compute_f32_fast_f16:
        case rocblaslt_compute_f32_fast_bf16:
        case rocblaslt_compute_f32_fast_f8_fnuz:
        case rocblaslt_compute_f32_fast_bf8_fnuz:
        case rocblaslt_compute_f32_fast_f8bf8_fnuz:
        case rocblaslt_compute_f32_fast_bf8f8_fnuz:
        case rocblaslt_compute_f32_fast_f8:
        case rocblaslt_compute_f32_fast_bf8:
        case rocblaslt_compute_f32_fast_f8bf8:
        case rocblaslt_compute_f32_fast_bf8f8:
            return rocisa::DataType::Float;

        default:
            return rocisa::DataType::None;
        }
    }

    /***************************************************************
 * Construct the inputs to a Tensile ContractionProblemGemm        *
 ***************************************************************/
    auto GetTensileInputs(const RocblasltContractionProblem& prob)
    {
        auto compute_type = roc2TensileType(prob.compute_type, false);

        // Structure describing the inputs (A, B, C, D, alpha, beta)
        TensileLite::ContractionInputs inputs;

        // Set the A, B, C, D matrices pointers in Tensile
        inputs.a = reinterpret_cast<const void*>(prob.A);
        inputs.b = reinterpret_cast<const void*>(prob.B);
        inputs.c = reinterpret_cast<const void*>(prob.C);
        inputs.d = reinterpret_cast<void*>(prob.D);
        inputs.e = reinterpret_cast<void*>(prob.E);

        inputs.batchA = reinterpret_cast<void const* const*>(prob.batch_A);
        inputs.batchB = reinterpret_cast<void const* const*>(prob.batch_B);
        inputs.batchC = reinterpret_cast<void const* const*>(prob.batch_C);
        inputs.batchD = reinterpret_cast<void* const*>(prob.batch_D);

        // The batch offsets are specified by the user in elements; convert them to
        // bytes here so the kernel/assembly can add them straight to byte addresses.
        // Only data types whose element size is at least one byte are supported
        // (sub-byte types such as fp4/fp6 are rejected during argument validation).
        inputs.batchOffsetA
            = prob.batch_offset_a
              * size_t(TensileLite::DataTypeInfo::Get(hip2TensileType(prob.a_type)).elementSize);
        inputs.batchOffsetB
            = prob.batch_offset_b
              * size_t(TensileLite::DataTypeInfo::Get(hip2TensileType(prob.b_type)).elementSize);
        inputs.batchOffsetC
            = prob.batch_offset_c
              * size_t(TensileLite::DataTypeInfo::Get(hip2TensileType(prob.c_type)).elementSize);
        inputs.batchOffsetD
            = prob.batch_offset_d
              * size_t(TensileLite::DataTypeInfo::Get(hip2TensileType(prob.d_type)).elementSize);

        // Set the GSU workspace
        inputs.ws            = prob.workspace;
        inputs.workspaceSize = prob.workspaceSize;

        inputs.Synchronizer = prob.Synchronizer;

        // set bias vector
        if(is_bias_enabled(prob.epilogue))
            inputs.bias = reinterpret_cast<const void*>(prob.bias);
        else
            inputs.bias = nullptr;

        if(prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3
            || prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0)
        {
            inputs.scaleA = nullptr;
            inputs.mxsa   = reinterpret_cast<const void*>(prob.scaleA);
        }
        else
        {
            inputs.scaleA = reinterpret_cast<const void*>(prob.scaleA);
            inputs.mxsa   = nullptr;
        }

        // Zero-points share the scaleA allocation, after the scales.
        if(isBlockScaleAZeroPoint(prob.scaleAType))
        {
            inputs.scaleZeroA = reinterpret_cast<const void*>(
                static_cast<const uint8_t*>(prob.scaleA)
                + blockScaleAZeroPointOffset(
                    prob.m, prob.k, blockScaleAGroupSize(prob.scaleAType)));
        }
        else
            inputs.scaleZeroA = nullptr;

        if(prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3
            || prob.scaleBType == RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0)
        {
            inputs.scaleB = nullptr;
            inputs.mxsb   = reinterpret_cast<const void*>(prob.scaleB);
        }
        else
        {
            inputs.scaleB = reinterpret_cast<const void*>(prob.scaleB);
            inputs.mxsb   = nullptr;
        }

        inputs.scaleC        = reinterpret_cast<const void*>(prob.scaleC);
        inputs.scaleD        = reinterpret_cast<const void*>(prob.scaleD);
        inputs.scaleAlphaVec = reinterpret_cast<const void*>(prob.scaleAlphaVec);
        inputs.amaxD         = reinterpret_cast<void*>(prob.amaxD);
        inputs.peerD         = prob.dPeer;

        static const std::map<rocisa::DataType, TensileLite::ConstantVariant> argument_vals = {
            {rocisa::DataType::Float, 0.0f},
            {rocisa::DataType::XFloat32, 0.0f},
            {rocisa::DataType::Half, (hipblasLtHalf)0.0},
            {rocisa::DataType::Int32, (int32_t)0},
            {rocisa::DataType::Double, (double)0.0},
        };

        if(argument_vals.find(compute_type) == argument_vals.end())
        {
            log_error(__func__, "Unsupported compute type");
            throw std::runtime_error("[GetTensileInputs] unsupported compute type.");
        }

        {
            const rocisa::DataType complex_check_type
                = (prob.a_type == HIP_C_64F)   ? rocisa::DataType::ComplexDouble
                  : (prob.a_type == HIP_C_32F || prob.a_type == HIP_C_16F
                     || prob.a_type == HIP_C_16BF) ? rocisa::DataType::ComplexFloat
                                               : rocisa::DataType::None;

            TensileLite::ConstantVariant visitable_alpha_beta_arg;

            // If the matrix type is complex, manually inject the complex zero variant.
            if(complex_check_type != rocisa::DataType::None)
            {
                if(complex_check_type == rocisa::DataType::ComplexDouble)
                {
                    visitable_alpha_beta_arg = hipblaslt_complex_double(0.0, 0.0);
                }
                else
                {
                    visitable_alpha_beta_arg = hipblaslt_complex_float(0.0f, 0.0f);
                }
            }
            else
            {
                // If not complex, fall back to the compute type map.
                rocisa::DataType key_type = computeTypeToRocisaDataType(prob.compute_type);

                auto it = argument_vals.find(key_type);
                if(it == argument_vals.end())
                {
                    // Handle error/default case for unsupported compute types here
                    log_error(__func__, "Unsupported compute type in argument_vals map.");
                    throw std::runtime_error("[GetTensileInputs] unsupported compute type.");
                }
                visitable_alpha_beta_arg = it->second;
            }

            // Now run the visit with the correctly type-resolved variant
            std::visit(
                [&inputs, &prob](auto val) {
                    using T = decltype(val);
                    if(prob.k)
                        inputs.alpha = *(decltype(val)*)(prob.alpha);
                    else
                        inputs.alpha = val;
                    inputs.beta = *(decltype(val)*)(prob.beta);
                },
                visitable_alpha_beta_arg);
        }

        {
            rocisa::DataType key_type = computeTypeToRocisaDataType(prob.compute_type);

            auto it = argument_vals.find(key_type);

            if(it == argument_vals.end())
            {
                // Handle error as before
                log_error(__func__, "Unsupported compute type for activation args");
                throw std::runtime_error("[GetTensileInputs] unsupported compute type.");
            }

            std::visit(
                [&inputs, &prob](auto val) {
                    using ValType = decltype(val);
                    if constexpr (std::is_constructible_v<ValType, float>)
                    {
                        inputs.activationArgs.push_back(static_cast<ValType>(prob.act0));
                        inputs.activationArgs.push_back(static_cast<ValType>(prob.act1));
                    }
                    else
                    {
                        inputs.activationArgs.push_back(prob.act0);
                        inputs.activationArgs.push_back(prob.act1);
                    }
                },
                it->second);
        }

        // convert alpha and beta to float if compute type is half
        if(prob.compute_type == rocblaslt_compute_f16)
        {
            inputs.activationArgs = {prob.act0, prob.act1};
            inputs.alpha          = static_cast<float>(std::get<hipblasLtHalf>(inputs.alpha));
            inputs.beta           = static_cast<float>(std::get<hipblasLtHalf>(inputs.beta));
        }

        // Device-side fused-A2A operands.
        RocblasltFusionInfo fusedInfo;
        if(rocblaslt_resolve_fused_a2a(prob, fusedInfo))
        {
            const auto buffers     = fusedA2ABufferTable(fusedInfo, prob);
            inputs.fusedA2ACounter = prob.Synchronizer;
            inputs.fusedA2APeers   = rocblaslt::buildFusedA2APeerFields(
                prob.fused_a2a_peer_flag,
                buffers.data(),
                prob.fused_a2a_world,
                fusedInfo.commChannel,
                fusedInfo.a2aSdmaQueues,
                fusedInfo.mode == RocblasltFusionInfo::Mode::GemmA2A ? prob.fused_a2a_direct
                                                                       : nullptr);
            inputs.fusedA2AMyRank  = prob.fused_a2a_rank;
            inputs.fusedA2ADrain   = rocblaslt::fusedA2ADrainFor(fusedInfo.a2aCompletionMode);
        }

        return inputs;
    }

    // True when `filename` is a code object built for exactly `processor`. The
    // architecture is the trailing token of the stem, and matching it whole
    // matters where several architectures share one directory -- which
    // HIPBLASLT_TENSILE_LIBPATH permits: a bare gfx1250 would otherwise claim
    // gfx1250-strict's objects, which share its ISA but carry an ELF machine
    // code it cannot load.
    bool codeObjectTargets(const std::filesystem::path& filename, const std::string& processor)
    {
        if(filename.extension().string() != ".co")
            return false;

        const std::string stem = filename.stem().string();
        if(stem.size() < processor.size()
           || stem.compare(stem.size() - processor.size(), processor.size(), processor) != 0)
            return false;

        if(stem.size() == processor.size())
            return true;

        // Both separators the producers use: TensileLibrary_..._gfx942 and
        // extop_gfx942 underscore it, Kernels.so-000-gfx942 hyphenates it.
        const char preceding = stem[stem.size() - processor.size() - 1];
        return preceding == '_' || preceding == '-';
    }

    TensileLite::LazyLoadingInit getLazyLoadingArch(int deviceID)
    {
        hipDeviceProp_t deviceProperties;
        HIP_CHECK_EXC(hipGetDeviceProperties(&deviceProperties, deviceID));
        // strip out xnack/ecc from name
        std::string deviceFullString(deviceProperties.gcnArchName);
        std::string deviceString = deviceFullString.substr(0, deviceFullString.find(":"));

        if(deviceString.find("gfx803") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx803;
        }
        else if(deviceString.find("gfx900") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx900;
        }
        else if(deviceString.find("gfx906") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx906;
        }
        else if(deviceString.find("gfx908") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx908;
        }
        else if(deviceString.find("gfx90a") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx90a;
        }
        else if(deviceString.find("gfx942") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx942;
        }
        else if(deviceString.find("gfx950") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx950;
        }
        else if(deviceString.find("gfx1010") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1010;
        }
        else if(deviceString.find("gfx1011") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1011;
        }
        else if(deviceString.find("gfx1012") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1012;
        }
        else if(deviceString.find("gfx1030") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1030;
        }
        else if(deviceString.find("gfx1100") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1100;
        }
        else if(deviceString.find("gfx1101") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1101;
        }
        else if(deviceString.find("gfx1102") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1102;
        }
        else if(deviceString.find("gfx1103") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1103;
        }
        else if(deviceString.find("gfx1150") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1150;
        }
        else if(deviceString.find("gfx1151") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1151;
        }
        else if(deviceString.find("gfx1152") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1152;
        }
        else if(deviceString.find("gfx1153") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1153;
        }
        else if(deviceString.find("gfx1170") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1170;
        }
        else if(deviceString.find("gfx1171") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1171;
        }
        else if(deviceString.find("gfx1200") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1200;
        }
        else if(deviceString.find("gfx1201") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1201;
        }
        // Must precede gfx1250, whose substring test this name also satisfies.
        // The caller de-duplicates devices by this value, so sharing gfx1250's
        // would drop the second stepping on a machine holding both.
        else if(deviceString.find("gfx1250-strict") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1250_strict;
        }
        else if(deviceString.find("gfx1250") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1250;
        }
        else if(deviceString.find("gfx1251") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1251;
        }
        return TensileLite::LazyLoadingInit::None;
    }

    /**************************************************
 * The TensileHost struct interfaces with Tensile *
 **************************************************/
    class TensileHost
    {
        // The library object
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
            m_library;
#if ROCBLASLT_TENSILE_LAZY_LOAD
        std::unordered_set<TensileLite::LazyLoadingInit>                  m_deviceSet;
        std::unordered_map<std::string, std::shared_ptr<hipDeviceProp_t>> m_devicePropMap;
        std::unordered_map<std::string, std::shared_ptr<TensileLite::Hardware>> m_hardwareMap;
#else
        std::shared_ptr<hipDeviceProp_t>       m_deviceProp;
        std::shared_ptr<TensileLite::Hardware> m_hardware;
#endif
        std::string m_tensileLibPath;

        // The adapter object. mutable is used to allow adapters to be modified
        // even when they are stored in a const vector which is immutable in size
        struct adapter_s
        {
            mutable std::atomic<TensileLite::hip::SolutionAdapter*> adapter{nullptr};
            mutable std::mutex                                      mutex;
        };

        // Each device contains an adapter
        std::vector<adapter_s> const m_adapters;

    public:
        TensileHost()
            : m_adapters(GetDeviceCount())
        {
            // We mark TensileHost as initialized. This is so that CI tests can
            // verify that the initialization occurs in the "multiheaded" tests
            rocblaslt_internal_tensile_is_initialized() = true;
        }

        // TensileHost is not copyable or assignable
        TensileHost(const TensileHost&)            = delete;
        TensileHost& operator=(const TensileHost&) = delete;

        // Get the number of devices
        static int GetDeviceCount()
        {
            int count;
            if(hipGetDeviceCount(&count) != hipSuccess)
            {
                std::cerr << "\nrocblaslt error: Could not initialize Tensile host: No "
                             "devices found"
                          << std::endl;
                // rocblaslt_abort();
            }
            return count;
        }

        ~TensileHost()
        {
            for(auto& a : m_adapters)
                delete a.adapter;
        }

        auto& get_library() const
        {
            return m_library;
        }
#if ROCBLASLT_TENSILE_LAZY_LOAD
        auto& get_device_property(const std::string& deviceName) const
        {
            return m_devicePropMap.at(deviceName);
        }
        auto& get_hardware(const std::string& deviceName) const
        {
            return m_hardwareMap.at(deviceName);
        }
#else
        auto& get_device_property() const
        {
            return m_deviceProp;
        }
        auto& get_hardware() const
        {
            return m_hardware;
        }
#endif
        auto& get_adapters() const
        {
            return m_adapters;
        }

        /*********************************************************************
   * Initialize adapter and library according to environment variables *
   * and default paths based on librocblaslt.so location and GPU         *
   *********************************************************************/
        void initialize(TensileLite::hip::SolutionAdapter& adapter, int32_t deviceId)
        {
            bool enableYaml = false;
            bool staticLib  = false;
            bool lazyLoad   = ROCBLASLT_TENSILE_LAZY_LOAD;
#ifdef TENSILE_YAML
            enableYaml = true;
#endif
#ifdef HIPBLASLT_STATIC_LIB
            staticLib = true;
#endif

            std::filesystem::path path;

            // The name of the current GPU platform
            std::string processor = rocblaslt_internal_get_arch_name();

            // ROCM-26729 / SEC-00896: use the privilege-aware accessor so a
            // process in a secure execution context cannot be redirected to an
            // attacker-controlled code-object directory via inherited
            // environment. Probe the privilege state once and reuse it for both
            // the lookup and the suppression diagnostic.
            const bool  is_privileged = rocblaslt_process_is_privileged();
            const char* env
                = rocblaslt_secure_getenv_impl("HIPBLASLT_TENSILE_LIBPATH", is_privileged);
            if(env)
            {
                if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                {
                    std::ostringstream msg;
                    msg << "Using HIPBLASLT_TENSILE_LIBPATH=" << env << std::endl;
                    log_info(__func__, msg.str());
                }
                path = env;
            }
            else
            {
                if(rocblaslt_env_suppressed_for_security_impl("HIPBLASLT_TENSILE_LIBPATH",
                                                              is_privileged))
                {
                    std::ostringstream msg;
                    msg << "Ignoring HIPBLASLT_TENSILE_LIBPATH because the process is running "
                           "in a secure execution context (set-uid/set-gid or another "
                           "credential-changing exec, such as file capabilities); falling back "
                           "to the default library location."
                        << std::endl;
                    log_error(__func__, msg.str());
                }
                // Find the location of librocblaslt.so
                // Fall back on hard-coded path if static library or not found
                std::optional<std::filesystem::path> default_lib_path;
                if(staticLib)
                {
                    default_lib_path = HIPBLASLT_LIB_PATH;
                }
                if(auto maybe_path = rocblaslt_find_library_relative_path(
                       /*relpath=*/std::nullopt, default_lib_path))
                    path = std::move(*maybe_path);
                // Optionally, look for a per-architecture sub-directory under the library
                // path. Only use the subdir if a Tensile mapping file is actually present
                // there; otherwise the directory may have been created by ExtOp/Transform
                // installs without a corresponding Tensile library (multi-arch non-TheRock
                // builds). Both the subdir and the mapping filenames carry `processor`,
                // the name the runtime reports for this device -- which is the compiler
                // target the kernels in it were built for, including a silicon-revision
                // variant such as gfx1250-strict.
                {
                    auto processor_path     = path / processor;
                    auto mapping_msgpack    = processor_path / ("TensileLibrary_lazy_" + processor + ".dat");
                    auto mapping_msgpack_gz = processor_path / ("TensileLibrary_lazy_" + processor + ".dat.zlib");
                    auto mapping_yaml       = processor_path / ("TensileLibrary_lazy_" + processor + ".yaml");
                    if(std::filesystem::exists(TensileLite::longPathSafe(mapping_msgpack.string()))
                       || std::filesystem::exists(
                           TensileLite::longPathSafe(mapping_msgpack_gz.string()))
                       || std::filesystem::exists(TensileLite::longPathSafe(mapping_yaml.string())))
                    {
                        path = std::move(processor_path);
                    }
                }

                if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                {
                    std::ostringstream msg;
                    msg << "HIPBLASLT_TENSILE_LIBPATH not set: Using " << path << std::endl;
                    log_info(__func__, msg.str());
                }
            }

            // only load modules for the current architecture (named for the processor
            // and ending in "co").
            if(!lazyLoad)
            {
                bool no_match = true;
                for(const auto& entry :
                    std::filesystem::directory_iterator(TensileLite::longPathSafe(path.string())))
                {
                    auto filename = entry.path().filename();
                    if(codeObjectTargets(filename, processor))
                    {
                        static_cast<void>(adapter.loadCodeObjectFile(entry.path().string()));
                        no_match = false;
                    }
                }
                if(no_match)
                {
                    // static rocblaslt_internal_ostream& once
                    //    = rocblaslt_cerr
                    std::cerr << "\nrocblaslt warning: No paths matched " << path
                              << ". Make sure that HIPBLASLT_TENSILE_LIBPATH is set correctly."
                              << std::endl;
                }
            }

            // We initialize a local static variable with a lambda function call to
            // avoid race conditions when multiple threads with different device IDs try
            // to initialize library. This ensures that only one thread initializes
            // library, and other threads trying to initialize library wait for it to
            // complete.
            static int once = [&] {
                // Determine library path. This is always the logical name with
                // a single ".dat"/".yaml" extension, never ".dat.zlib": the
                // loader resolves a compressed variant by appending ".zlib", and
                // downstream filename parsing (initLibraryMapping, placeholder
                // suffix derivation) assumes a single extension.
                std::filesystem::path tensileLibPath;
                if(lazyLoad)
                {
                    if(enableYaml)
                    {
                        tensileLibPath
                            = path / (std::string("TensileLibrary_lazy_") + processor + ".yaml");
                    }
                    else
                    {
                        tensileLibPath
                            = path / (std::string("TensileLibrary_lazy_") + processor + ".dat");
                    }
                }
                else
                {
                    if(enableYaml)
                    {
                        tensileLibPath
                            = path / (std::string("TensileLibrary_") + processor + ".yaml");
                    }
                    else
                    {
                        tensileLibPath
                            = path / (std::string("TensileLibrary_") + processor + ".dat");
                    }
                }
                if(!std::filesystem::exists(TensileLite::longPathSafe(tensileLibPath.string()))
                   && !std::filesystem::exists(
                       TensileLite::longPathSafe(tensileLibPath.string() + ".zlib")))
                {
                    std::cerr << "\nrocblaslt error: Cannot read " << tensileLibPath
                              << " (or .zlib variant): " << strerror(errno) << std::endl;
                    // rocblaslt_abort();
                }

#if ORIGAMI_ENABLE_OLC
                // Origami Learned Correction (OLC) models load with the prediction rows
                // that use them (OrigamiOLC::loadForLogic), so the sinks are set before the
                // library.
                if(TensileLite::OrigamiOLC::enabled())
                {
                    TensileLite::OrigamiOLC::setLoadLoggers(
                        [](std::string const& msg) { log_info("loadLibrary", msg); },
                        [](std::string const& msg) { log_error("loadLibrary", msg); });
                    if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                        TensileLite::OrigamiOLC::setCallLogger(
                            [](std::string const& msg) { log_info("findTopSolutions", msg); });
                }
#endif

#if ROCBLASLT_TENSILE_LAZY_LOAD
                // Get devices
                hipDeviceProp_t prop;
                int             count;
                HIP_CHECK_EXC(hipGetDeviceCount(&count));
                for(int devId = 0; devId < count; devId++)
                {
                    auto deviceArch = getLazyLoadingArch(devId);
                    if(m_deviceSet.find(deviceArch) == m_deviceSet.end())
                    {
                        // populate the arch list for lazy loading
                        m_deviceSet.insert(deviceArch);
                        // populate device property map, used in finding solutions based on arch
                        HIP_CHECK_EXC(hipGetDeviceProperties(&prop, devId));
                        // strip out xnack/ecc from name
                        std::string deviceFullString(prop.gcnArchName);
                        std::string deviceString
                            = deviceFullString.substr(0, deviceFullString.find(":"));
                        m_devicePropMap[deviceString] = std::make_shared<hipDeviceProp_t>(prop);
                        m_hardwareMap[deviceString] = TensileLite::hip::GetDevice(devId);
                    }
                }

                // Load library
                auto lib = TensileLite::LoadLibraryFilePreload<TensileLite::ContractionProblemGemm>(
                    tensileLibPath.string(), std::vector<TensileLite::LazyLoadingInit>{});
#else
                // Get device prop
                hipDeviceProp_t prop;
                HIP_CHECK_EXC(hipGetDeviceProperties(&prop, deviceId));
                m_deviceProp = std::make_shared<hipDeviceProp_t>(prop);
                m_hardware = TensileLite::hip::GetDevice(deviceId);

                // Load library
                auto lib = TensileLite::LoadLibraryFile<TensileLite::ContractionProblemGemm>(
                    tensileLibPath.string());
#endif
                if(!lib)
                    std::cerr << "\nrocblaslt error: Could not load " << tensileLibPath
                              << std::endl;
                else
                {
                    using MSL
                        = TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>;
                    m_library = std::dynamic_pointer_cast<MSL>(lib);
                    if(!m_library->initLibraryMapping(tensileLibPath.string()))
                    {
                        std::cerr << "\nrocblaslt error: Could not initialize Tensile library "
                                     "mapping"
                                  << std::endl;
                    }
                    m_tensileLibPath = tensileLibPath.string();
                }
                return 0;
            }();

            static_cast<void>(adapter.initializeLazyLoading(processor, path.string()));

            if(!m_library && once != 0)
            {
                std::cerr << "\nrocblaslt error: Could not initialize Tensile library" << std::endl;
                // rocblaslt_abort();
            }
        }
    };

#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
    // Loads the kernels saved for the device's architecture and compute unit
    // count, once per process. Does nothing unless
    // HIPBLASLT_LOCAL_KERNEL_LIBRARY names a usable library.
    void autoloadLocalKernels(
        std::shared_ptr<
            TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>> const& library,
        int                                                                                 device);
#endif

    // HIPBLASLT_ICACHE_ROTATE_COPIES=N, with N > 0, makes each adapter load every code object N
    // more times and run each kernel launch from the next copy, so that no launch finds its
    // code in the instruction cache. A workload that runs other kernels between its GEMMs
    // starts them that way; a benchmark that runs one GEMM back to back does not.
    // hipblaslt-bench sets it with --icache_rotate. Read once, through the secure accessor, so
    // a process in a secure execution context ignores it.
    int codeObjectRotationCopies()
    {
        // Each copy holds its own device memory for every code object loaded.
        constexpr long kMaxCopies = 1024;
        static int const copies = [] {
            const char* env = rocblaslt_secure_getenv("HIPBLASLT_ICACHE_ROTATE_COPIES");
            if(env == nullptr || *env == '\0')
                return 0;
            char* end = nullptr;
            errno     = 0;
            long const value = std::strtol(env, &end, 10);
            if(errno != 0 || end == env || *end != '\0' || value < 0 || value > kMaxCopies)
            {
                std::ostringstream msg;
                msg << "Ignoring HIPBLASLT_ICACHE_ROTATE_COPIES=" << env
                    << ": expected an integer from 0 to " << kMaxCopies << std::endl;
                log_error(__func__, msg.str());
                return 0;
            }
            return static_cast<int>(value);
        }();
        return copies;
    }

    // A shared_ptr that points at p's object without owning it, so copying and
    // destroying it never touches p's reference count.
    template <typename T>
    std::shared_ptr<T> nonOwning(std::shared_ptr<T> const& p)
    {
        return std::shared_ptr<T>(std::shared_ptr<T>(), p.get());
    }

    // Return the library and adapter for the current HIP device. The library,
    // device properties and hardware are owned by the static TensileHost and
    // never replaced, so the out-params do not own them: every thread copying
    // them would otherwise update reference counts in shared cache lines.
    // Use nonOwning only for TensileHost-owned objects; hand out anything that
    // can be replaced while a call uses it as an owning copy.
    TensileLite::hip::SolutionAdapter* get_library_and_adapter(
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>*
            library
        = nullptr,
        std::shared_ptr<hipDeviceProp_t>*       deviceProp = nullptr,
        std::shared_ptr<TensileLite::Hardware>* hardware   = nullptr,
        int                                     device     = -1)
    try
    {
        // TensileHost is initialized on the first call
        static TensileHost host;

        if(device == -1)
            static_cast<void>(hipGetDevice(&device));

        // Adapter entry for the current HIP device ID
        auto& a       = host.get_adapters().at(device);
        auto* adapter = a.adapter.load(std::memory_order_acquire);

        // Once set, a.adapter contains the adapter for the current HIP device ID
        if(!adapter)
        {
            // Lock so that only one thread performs initialization of the adapter
            std::lock_guard<std::mutex> lock(a.mutex);

            adapter = a.adapter.load(std::memory_order_relaxed);
            if(!adapter)
            {
                // Allocate a new adapter using the current HIP device. It is
                // owned here until published, so a throwing initialize frees it.
                auto owned = std::make_unique<TensileLite::hip::SolutionAdapter>();

                // Before initialize loads the first code object: only code objects
                // loaded afterwards get rotation copies.
                if(int const copies = codeObjectRotationCopies(); copies > 0)
                {
                    hipError_t const err = owned->setCodeObjectRotation(copies);
                    if(err != hipSuccess)
                    {
                        std::ostringstream msg;
                        msg << "Code object rotation is off: setCodeObjectRotation(" << copies
                            << ") failed: " << hipGetErrorString(err) << std::endl;
                        log_error(__func__, msg.str());
                    }
                    else if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                    {
                        std::ostringstream msg;
                        msg << "Code object rotation on device " << device << ": " << copies
                            << " extra copies of each code object" << std::endl;
                        log_info(__func__, msg.str());
                    }
                }

                // Initialize the adapter and possibly the library
                host.initialize(*owned, device);

#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
                // Before the adapter is published, so the first heuristic query
                // on this device already sees saved kernels.
                autoloadLocalKernels(host.get_library(), device);
#endif

                // Atomically change the adapter stored for this device ID
                adapter = owned.release();
                a.adapter.store(adapter, std::memory_order_release);
            }
        }

        // If an adapter is found, it is assumed that the library is initialized
        if(library)
            *library = nonOwning(host.get_library());
#if ROCBLASLT_TENSILE_LAZY_LOAD
        if(deviceProp || hardware)
        {
            int current = 0;
            HIP_CHECK_EXC(hipGetDevice(&current));
            const std::string& arch = rocblaslt_internal_get_arch_name(current);
            if(deviceProp)
                *deviceProp = nonOwning(host.get_device_property(arch));
            if(hardware)
                *hardware = nonOwning(host.get_hardware(arch));
        }
#else
        if(deviceProp)
            *deviceProp = nonOwning(host.get_device_property());
        if(hardware)
            *hardware = nonOwning(host.get_hardware());
#endif

        return adapter;
    }
    catch(const std::exception& e)
    {
        std::cerr << "\nrocblaslt error: Could not initialize Tensile host:\n"
                  << e.what() << std::endl;
        return nullptr;
    }
    catch(...)
    {
        std::cerr << "\nrocblaslt error: Could not initialize Tensile host:\nUnknown "
                     "exception thrown"
                  << std::endl;
        return nullptr;
    }

} // namespace

hipDataType RocblasltContractionProblem::defaultBiasType(hipDataType            a_type,
                                                         hipDataType            b_type,
                                                         hipDataType            d_type,
                                                         rocblaslt_compute_type compute_type)
{
    // FIXME: Currently the default bias_type is set to match the yamls' configuration, should add the default type when the yamls are fixed.
    if(compute_type == rocblaslt_compute_i32)
    {
        return HIP_R_32I;
    }
    else if(compute_type == rocblaslt_compute_f32_fast_xf32)
    {
        return HIP_R_32F;
    }
    else if((a_type == HIP_R_8F_E4M3_FNUZ || a_type == HIP_R_8F_E5M2_FNUZ)
            && (b_type == HIP_R_8F_E4M3_FNUZ || b_type == HIP_R_8F_E5M2_FNUZ))
    {
        if(d_type == HIP_R_32F || d_type == HIP_R_16BF)
            return HIP_R_16BF;
        else if(d_type == HIP_R_16F)
            return HIP_R_16F;
        else //more default cases once support C != D
            return HIP_R_16F;
    }
    else if((a_type == HIP_R_8F_E4M3 || a_type == HIP_R_8F_E5M2)
            && (b_type == HIP_R_8F_E4M3 || b_type == HIP_R_8F_E5M2))
    {
        if(d_type == HIP_R_32F || d_type == HIP_R_16BF)
            return HIP_R_16BF;
        else if(d_type == HIP_R_16F)
            return HIP_R_16F;
        else //more default cases once support C != D
            return HIP_R_16F;
    }
    else
    {
        return d_type;
    }
}

size_t RocblasltContractionProblem::scaleVectorElementBytes(rocblaslt_compute_type compute_type)
{
    // The f16 fallback, as for the compute type passed to setScaleAlphaVec and setScaleA/B.
    return TensileLite::DataTypeInfo::Get(roc2TensileType(compute_type)).elementSize;
}

bool mxScaleTensorPadsFreeDim()
{
    return mxScaleTensorNeedsPaddingFreeDim();
}

// What a launch-time re-selection depends on: the launch problem (which holds
// the launch hint and the caller's workspace), the tagged solution, the hint
// it was ranked under and the workspace limit of that ranking.
struct AdaptiveReselectionKey
{
    TensileLite::ContractionProblemGemm launchProblem;
    int                                 taggedSolution = -1;
    uint32_t                            queryHint      = 0;
    size_t                              rankWorkspace  = 0;
    rocblaslt_mx_scale_need             mxScaleNeed    = rocblaslt_mx_scale_need::Any;

    bool operator==(const AdaptiveReselectionKey& o) const
    {
        return taggedSolution == o.taggedSolution && queryHint == o.queryHint
               && rankWorkspace == o.rankWorkspace && mxScaleNeed == o.mxScaleNeed
               && launchProblem == o.launchProblem;
    }
};

// The solution a launch runs for an AdaptiveReselectionKey.
struct AdaptiveReselection
{
    AdaptiveReselectionKey key;
    int                    solution    = -1;
    uint64_t               solutionUid = 0;
    // The tagged solution runs at the query hint: at the launch hint, neither
    // the heuristic's pick nor the tagged solution fits the caller's
    // workspace (or keeps uniform summation order).
    bool atQueryHint = false;
};

// The last c_reselectMemo re-selections of one TensileDataGemm, the oldest
// replaced first.
class AdaptiveReselectionMemo
{
public:
    const AdaptiveReselection* find(const AdaptiveReselectionKey& key) const
    {
        for(auto const& r : m_entries)
            if(r.key == key)
                return &r;
        return nullptr;
    }

    const AdaptiveReselection& insert(AdaptiveReselection r)
    {
        using rocblaslt::adaptive_sm::c_reselectMemo;
        AdaptiveReselection& slot = m_entries.size() < c_reselectMemo
                                        ? m_entries.emplace_back()
                                        : m_entries[m_inserted % c_reselectMemo];
        ++m_inserted;
        return slot = std::move(r);
    }

    size_t size() const
    {
        return m_entries.size();
    }

private:
    std::vector<AdaptiveReselection> m_entries;
    size_t                           m_inserted = 0;
};

struct TensileDataGemm
{
    bool                                       enableEpilogue = true;
    TensileLite::ContractionProblemGemm        problem;
    TensileLite::ContractionInputs             inputs;
    std::vector<TensileLite::KernelInvocation> kernels;
    int                                        algoIndex = std::numeric_limits<int>::max();
    // The UID the algo of algoIndex stores, or 0 when it stores none or
    // algoIndex is not the algo's own index.
    uint64_t algoUid = 0;
    // Written with problem, from the same RocblasltContractionProblem.
    rocblaslt_mx_scale_need mxScaleNeed = rocblaslt_mx_scale_need::Any;

    // Built from the RocblasltContractionProblem this object was created from,
    // by the same builder the C API uses, so both APIs look up the same key.
    // Only set while a tuning file is in play.
    TensileLite::ProblemOverride tuningKey;

    // Recent launch-time re-selections of an adaptive heuristic algo.
    AdaptiveReselectionMemo adaptiveReselections;

#ifndef HIPBLASLT_USE_ROCROLLER
    // The RocblasltContractionProblem this object was last created or set
    // from. useRocRoller() and the rocRoller-off selector read it; the Tensile
    // problem above does not carry everything they need.
    std::optional<RocRollerSelectionProblem> rocProblem;

    RocblasltContractionProblem selectionProblem() const
    {
        // applyUniformSummationOrder writes the request onto this problem
        // after create. The copy kept at create still has the earlier value.
        return selectionProblemWithUniformSummation(
            *rocProblem, problem.getParams().uniformSummationOrder());
    }
#endif
};

struct TensileDataGroupedGemm
{
    bool                                       enableEpilogue = true;
    TensileLite::ContractionProblemGroupedGemm problem;
    TensileLite::ContractionGroupedInputs      inputs;
    std::vector<TensileLite::KernelInvocation> kernels;
    int                                        algoIndex = std::numeric_limits<int>::max();
    // The UID the algo of algoIndex stores, or 0 when it stores none.
    uint64_t                                   algoUid = 0;
    std::shared_ptr<void>                      hipHostMemory;
    size_t                                     hipHostMemorySize;
    bool                                       useUserArgs = false;
    // Combined over every group's scale types by groupedGemmCreate.
    rocblaslt_mx_scale_need mxScaleNeed = rocblaslt_mx_scale_need::Any;
};

inline bool isCustomKernelForPointerArray(TensileLite::ContractionProblemGemm const& problem,
                                          TensileLite::ContractionSolution const&    solution);

namespace
{
    void updateTensileData(const RocblasltContractionProblem& prob, TensileDataGemm& data)
    {
        updateTensileProblem(prob, data.problem);
        data.mxScaleNeed = rocblaslt_mx_scale_need_for(prob.scaleAType, prob.scaleBType);
    }

    // Puts back everything updateTensileData writes, on every exit.
    class TensileDataRestore
    {
    public:
        explicit TensileDataRestore(TensileDataGemm& data)
            : m_data(data)
            , m_problem(data.problem)
            , m_mxScaleNeed(data.mxScaleNeed)
        {
        }

        ~TensileDataRestore()
        {
            m_data.problem     = std::move(m_problem);
            m_data.mxScaleNeed = m_mxScaleNeed;
        }

        TensileDataRestore(const TensileDataRestore&)            = delete;
        TensileDataRestore& operator=(const TensileDataRestore&) = delete;

    private:
        TensileDataGemm&                    m_data;
        TensileLite::ContractionProblemGemm m_problem;
        rocblaslt_mx_scale_need             m_mxScaleNeed;
    };

    // One kernel runs every group, so it must suit all of their scale types.
    rocblaslt_mx_scale_need
        groupedMxScaleNeed(const std::vector<RocblasltContractionProblem>& probs)
    {
        auto need = rocblaslt_mx_scale_need::Any;
        for(const auto& prob : probs)
            need = rocblaslt_mx_scale_need_combine(
                need, rocblaslt_mx_scale_need_for(prob.scaleAType, prob.scaleBType));
        return need;
    }

    bool mxScaleLayoutFits(rocblaslt_mx_scale_need need, const TensileLite::ContractionSolution& s)
    {
        return need == rocblaslt_mx_scale_need::Any
               || rocblaslt_mx_scale_layout_ok(need, s.problemType.mxScaleFormat);
    }

    // The refusal every support check and launch path returns for a kernel
    // whose MX scale layout the scale modes cannot use.
    rocblaslt_status checkMxScaleLayout(const char*                             caller,
                                        rocblaslt_mx_scale_need                 need,
                                        const TensileLite::ContractionSolution& solution)
    {
        if(mxScaleLayoutFits(need, solution))
            return rocblaslt_status_success;
        log_error(caller, rocblaslt_mx_scale_mismatch_message(need));
        return rocblaslt_status_invalid_value;
    }

    // A device library built before OutputPeerD has no PeerDCheck predicate, so its
    // plain kernels match a problem that asks for a second D and would never write it.
    // Those libraries also read the flag as false, so it tells them apart.
    bool peerDKernelFits(bool problemWantsPeerD, const TensileLite::ContractionSolution& solution)
    {
        return !problemWantsPeerD || solution.problemType.outputPeerD;
    }

    rocblaslt_status checkPeerDKernelMatch(const char* caller,
                                           bool        problemWantsPeerD,
                                           const TensileLite::ContractionSolution& solution)
    {
        if(peerDKernelFits(problemWantsPeerD, solution))
            return rocblaslt_status_success;
        log_error(caller,
                  "the problem has a peer D, but the algo's solution does not store one "
                  "(device library built without OutputPeerD?)");
        return rocblaslt_status_invalid_value;
    }

    // An algo index can name a solution of the other kind, grouped or not, whose
    // kernel takes different arguments.
    rocblaslt_status checkGroupedGemmMatch(const char*                             caller,
                                           bool                                    grouped,
                                           const TensileLite::ContractionSolution& solution)
    {
        if(solution.problemType.groupedGemm == grouped)
            return rocblaslt_status_success;
        log_error(caller,
                  grouped ? "the algo's solution is not a grouped GEMM solution"
                          : "the algo's solution is a grouped GEMM solution");
        return rocblaslt_status_invalid_value;
    }

    // A hand-written kernel may rely on its problem predicates to stay inside the
    // tensors (fixed sizes or strides, no bounds checks) and takes plain tensor
    // addresses, so an algo for one is refused once the problem it runs no longer
    // satisfies them or is a pointer-array batch. Generated kernels keep their
    // existing launch checks.
    rocblaslt_status checkHandwrittenKernelPredicates(
        const char*                                caller,
        const TensileLite::ContractionProblemGemm& problem,
        const TensileLite::ContractionSolution&    solution)
    {
        if(isCustomKernelForPointerArray(problem, solution))
        {
            log_error(caller, "custom kernels do not support batch_mode=POINTER_ARRAY");
            return rocblaslt_status_invalid_value;
        }
        if(solution.customKernel.name.empty() || solution.customKernel.generated
           || (*solution.problemPredicate)(problem))
            return rocblaslt_status_success;
        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
        {
            std::ostringstream msg;
            msg << "Software match: " << solution.description();
            solution.problemPredicate->debugEval(problem, msg);
            log_info(caller, msg.str());
        }
        log_error(caller,
                  "the algo's solution does not support this problem; query an algo for "
                  "this problem instead");
        return rocblaslt_status_invalid_value;
    }
}

namespace
{
    struct DeviceIdentity
    {
        std::string archName;
        int32_t     cuCount = 0;
    };

    std::atomic<rocblaslt_testing_device_identity_fn> deviceIdentityForTest{nullptr};

    /**
     * The identity of `deviceId`, the device a handle dispatches to, which is
     * not always the thread's current device. The full gcnArchName, not the
     * colon-stripped form rocblaslt_internal_get_arch_name() returns: sramecc
     * and xnack can change which kernels apply.
     */
    DeviceIdentity getDeviceIdentity(int deviceId)
    {
        if(const auto fake = deviceIdentityForTest.load())
        {
            char           archName[256] = {};
            DeviceIdentity identity;
            if(fake(deviceId, archName, sizeof(archName), &identity.cuCount))
                identity.archName = archName;
            return identity;
        }

        static std::mutex                    mtx;
        static std::map<int, DeviceIdentity> cache;

        std::lock_guard<std::mutex> lock(mtx);

        auto found = cache.find(deviceId);
        if(found != cache.end())
            return found->second;

        DeviceIdentity  identity;
        hipDeviceProp_t props;
        if(hipGetDeviceProperties(&props, deviceId) == hipSuccess)
        {
            identity.archName = props.gcnArchName;
            identity.cuCount  = props.multiProcessorCount;
        }

        return cache.emplace(deviceId, std::move(identity)).first->second;
    }
} // namespace

extern "C" HIPBLASLT_EXPORT void
    rocblaslt_testing_set_device_identity_for_test(rocblaslt_testing_device_identity_fn identity)
{
    deviceIdentityForTest.store(identity);
}

/**
 * The one key builder. The C API calls it for each lookup, and the C++ API
 * calls it when a gemm is created and keeps the result on TensileDataGemm, so
 * a problem has the same key whichever API it arrives through. `deviceId` is
 * the handle's device, so a tuning row is keyed and ranked for the device the
 * problem runs on even after the thread switches to another one.
 */
TensileLite::ProblemOverride
    RocblasltContractionProblem2ProblemOverride(const RocblasltContractionProblem& problem,
                                                int                                deviceId)
{
    TensileLite::ProblemOverride po;

    po.transA     = problem.trans_a != HIPBLAS_OP_N;
    po.transB     = problem.trans_b != HIPBLAS_OP_N;
    po.conjugateA = problem.trans_a == HIPBLAS_OP_C;
    po.conjugateB = problem.trans_b == HIPBLAS_OP_C;
    po.m          = problem.m;
    po.n          = problem.n;
    po.k          = problem.k;
    po.batchSize  = problem.batch_count;

    const auto typeA = hipDataType_to_tensile_type(problem.a_type);
    const auto typeB = hipDataType_to_tensile_type(problem.b_type);
    po.inputTypeA    = typeA;
    po.inputTypeB    = typeB;
    po.outputTypeC   = hipDataType_to_tensile_type(problem.c_type);
    po.outputTypeD   = hipDataType_to_tensile_type(problem.d_type);
    po.computeType   = rocComputeType_to_tensile_type(problem.compute_type);
    po.computeInputTypeA
        = static_cast<int32_t>(roc2TensileComputeInputTypeA(typeA, typeB, problem.compute_type));
    po.computeInputTypeB
        = static_cast<int32_t>(roc2TensileComputeInputTypeB(typeA, typeB, problem.compute_type));

    // Strides a problem does not use are keyed as zero. Callers leave them at
    // whatever their API defaults to: a single-batch C layout leaves its batch
    // stride at zero where the C++ extension fills in m*k, and an epilogue with
    // no E tensor still carries an E stride. Keyed as given, one problem would
    // miss its own entry when it arrives through the other API.
    const bool batched = problem.batch_count > 1;
    const bool usesE   = is_e_enabled(problem.epilogue);

    po.colStrideA   = problem.col_stride_a;
    po.colStrideB   = problem.col_stride_b;
    po.colStrideC   = problem.col_stride_c;
    po.colStrideD   = problem.col_stride_d;
    po.batchStrideA = batched ? problem.batch_stride_a : 0;
    po.batchStrideB = batched ? problem.batch_stride_b : 0;
    po.batchStrideC = batched ? problem.batch_stride_c : 0;
    po.batchStrideD = batched ? problem.batch_stride_d : 0;
    po.colStrideE   = usesE ? problem.col_stride_e : 0;
    po.batchStrideE = usesE && batched ? problem.batch_stride_e : 0;
    po.batchMode    = static_cast<int32_t>(problem.batchMode);

    po.epilogue   = static_cast<int32_t>(problem.epilogue);
    po.gradient   = problem.gradient;
    po.biasType   = static_cast<int32_t>(problem.bias_type);
    po.biasStride = problem.bias_stride;
    po.hasBias    = problem.bias != nullptr;
    po.auxType    = static_cast<int32_t>(problem.aux_type);

    // Without an A or B scale, a scalar or vector format scales nothing: the
    // problem uses no scaling either way. The C API leaves the format unset
    // there, while a C++ extension caller may set it to scalar, as
    // hipblaslt-bench does, so it is keyed as unset. A block format shapes the
    // problem on its own and is always keyed.
    using ScalingFormat    = RocblasltContractionProblem::ScalingFormat;
    const bool scalesAB    = problem.scaleA != nullptr || problem.scaleB != nullptr;
    auto       scaleFormat = [&](ScalingFormat format) {
        const bool perTensor = format == ScalingFormat::None || format == ScalingFormat::Scalar
                               || format == ScalingFormat::Vector;
        return static_cast<int32_t>(perTensor && !scalesAB ? ScalingFormat::None : format);
    };

    po.scaleAFormat     = scaleFormat(problem.scaleAType);
    po.scaleBFormat     = scaleFormat(problem.scaleBType);
    po.hasScaleA        = problem.scaleA != nullptr;
    po.hasScaleB        = problem.scaleB != nullptr;
    po.hasScaleC        = problem.scaleC != nullptr;
    po.hasScaleD        = problem.scaleD != nullptr;
    po.hasScaleE        = problem.scaleE != nullptr;
    po.hasScaleAlphaVec = problem.scaleAlphaVec != nullptr;
    po.hasAmaxD         = problem.amaxD != nullptr;
    po.hasPeerD         = problem.dPeer != nullptr;

    po.swizzleA              = problem.swizzleA;
    po.swizzleB              = problem.swizzleB;
    po.streamkTileScheduling = problem.streamk_tile_scheduling_ext;
    // An adaptive hint is transient; the requested target is 0 then.
    po.smCountTarget         = problem.adaptive_sm_count ? 0 : problem.sm_count_target;
    po.uniformSummationOrder = problem.uniform_summation_order != 0;

    DeviceIdentity device = getDeviceIdentity(deviceId);
    po.archName           = std::move(device.archName);
    po.cuCount            = device.cuCount;

    return po;
}

TensileLite::ProblemOverride TensileDataGemm2ProblemOverride(std::shared_ptr<void> gemmData)
{
    std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    return data->tuningKey;
}

TensileLite::ContractionProblemGemm* ExtractProblemGemm(std::shared_ptr<void> gemmData)
{
    std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);

    return &data->problem;
}

// Whether the tuning cache can key on this problem: a grouped GEMM has no single
// shape, and the key does not describe a pointer-array batch.
inline bool tuningCacheKeyable(const RocblasltContractionProblem& prob)
{
    return !prob.grouped_gemm && prob.batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
}

namespace
{
    bool isFusedAllToAll(const RocblasltContractionProblem& prob);
}

// Which problems online tuning explores, of the hipblasLtMatmul calls that pass
// no algo (see the note on rocblaslt::OnlineTuner). A fused all-to-all call is
// left out for the reason tune leaves it out: the ranks do not coordinate a search.
inline bool onlineTunable(const RocblasltContractionProblem& prob)
{
    return tuningCacheKeyable(prob) && !prob.adaptive_sm_count && !isFusedAllToAll(prob);
}

extern "C" HIPBLASLT_EXPORT bool hipblaslt_gemm_scheduling_for_test(
    std::shared_ptr<void> gemmData, bool grouped, size_t index, int32_t* smCount, int32_t* mode)
{
    if(!gemmData || !smCount || !mode)
        return false;
    const TensileLite::ContractionProblemGemm* problem = nullptr;
    if(grouped)
    {
        const auto data = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        if(index >= data->problem.gemms.size())
            return false;
        problem = &data->problem.gemms[index];
    }
    else
    {
        if(index != 0)
            return false;
        problem = ExtractProblemGemm(gemmData);
    }
    *smCount = problem->getParams().smCountTarget();
    *mode    = problem->getParams().streamKTileSchedulingMode();
    return true;
}

extern "C" HIPBLASLT_EXPORT bool hipblaslt_gemm_argument_for_test(std::shared_ptr<void> gemmData,
                                                                  const char*           name,
                                                                  uint32_t*             value)
{
    if(!gemmData || !name || !value)
        return false;
    const auto data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    for(const auto& kernel : data->kernels)
    {
        const TensileLite::KernelArguments::const_iterator arg(kernel.args, name);
        if(arg != kernel.args.end() && arg->second == sizeof(*value))
        {
            std::memcpy(value, arg->first, sizeof(*value));
            return true;
        }
    }
    return false;
}

// The concrete GEMM data types only exist here. A negative mode inherits the
// setting resolved when the problem was created from its descriptor or defaults.
void applyStreamKTileSchedulingMode(std::shared_ptr<void>  gemmData,
                                rocblaslt::RocGemmType gemmType,
                                int32_t                mode)
{
    if(!gemmData || mode < 0)
        return;
    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        auto data = std::static_pointer_cast<TensileDataGemm>(gemmData);
        if(data)
        {
            data->problem.setParams().setStreamKTileSchedulingMode(mode);

            // The tuning key was built when the gemm was created, before any
            // preference applied, and it keys on this mode.
            data->tuningKey.streamkTileScheduling = mode;
        }
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        auto data = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        if(data)
        {
            for(auto& g : data->problem.gemms)
                g.setParams().setStreamKTileSchedulingMode(mode);
        }
    }
}

// Likewise for the uniform-summation-order request, applied before solution
// ranking and before each isAlgoSupported query so the selection-time filter
// and the launch gate see the same value. OR into any value already on the
// problem so a default-false preference cannot clear a desc- or handle-level
// enable.
void applyUniformSummationOrder(std::shared_ptr<void>  gemmData,
                                rocblaslt::RocGemmType gemmType,
                                int32_t                value)
{
    if(!gemmData)
        return;
    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        auto data = std::static_pointer_cast<TensileDataGemm>(gemmData);
        if(data)
        {
            data->problem.setParams().setUniformSummationOrder(value);

            // Kept in step for the same reason as the stream-K mode above.
            data->tuningKey.uniformSummationOrder = value;
        }
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        auto data = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        if(data)
        {
            for(auto& g : data->problem.gemms)
            {
                g.setParams().setUniformSummationOrder(value);
            }
        }
    }
}

void initTensileGemmData(rocblaslt_handle       handle,
                         rocblaslt::RocGemmType gemmType,
                         hipblasOperation_t     opA,
                         hipblasOperation_t     opB,
                         hipDataType            typeA,
                         hipDataType            typeB,
                         hipDataType            typeC,
                         hipDataType            typeD,
                         rocblaslt_compute_type typeCompute,
                         size_t                 maxWorkspaceBytes,
                         std::shared_ptr<void>& gemmData)
{
    float alpha = 1.0;
    float beta  = 1.0;
    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        TensileDataGemm data;
        data.problem = CreateTensileProblem(opA,
                                            opB,
                                            typeA,
                                            typeB,
                                            typeC,
                                            typeD,
                                            typeCompute,
                                            alpha,
                                            beta,
                                            false,
                                            maxWorkspaceBytes);
        gemmData     = std::static_pointer_cast<void>(std::make_shared<TensileDataGemm>(data));
        return;
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        TensileDataGroupedGemm                      data;
        TensileLite::ContractionProblemGroupedGemm& tensile_probs = data.problem;
        TensileLite::ContractionGroupedInputs&      groupedInputs = data.inputs;

        tensile_probs.gemms.push_back(CreateTensileProblem(opA,
                                                           opB,
                                                           typeA,
                                                           typeB,
                                                           typeC,
                                                           typeD,
                                                           typeCompute,
                                                           alpha,
                                                           beta,
                                                           true,
                                                           maxWorkspaceBytes));
        groupedInputs.grouped.resize(1);

        void* tmp = nullptr;
        static_cast<void>(hipHostMalloc(&tmp, INTERNAL_HIPHOSTMEM_SIZE, 0));
        data.hipHostMemory
            = std::shared_ptr<void>(tmp, [](auto p) { static_cast<void>(hipFree(p)); });
        data.hipHostMemorySize = INTERNAL_HIPHOSTMEM_SIZE;

        gemmData = std::static_pointer_cast<void>(std::make_shared<TensileDataGroupedGemm>(data));
        return;
    }

    throw std::runtime_error("Gemm problem type initialization not implemented.");
}

namespace
{
    TensileDataGemm makeDefaultDescData(hipDataType dataType, rocblaslt_compute_type typeCompute)
    {
        return {.problem = CreateTensileProblem(HIPBLAS_OP_N,
                                                HIPBLAS_OP_N,
                                                dataType,
                                                dataType,
                                                dataType,
                                                dataType,
                                                typeCompute,
                                                1.0f,
                                                1.0f,
                                                false,
                                                0)};
    }

    struct DescDataSlot
    {
        DescDataSlot(hipDataType dataType, rocblaslt_compute_type typeCompute)
            : pristine(makeDefaultDescData(dataType, typeCompute))
        {
        }

        const TensileDataGemm            pristine;
        std::shared_ptr<TensileDataGemm> spare;
    };

    thread_local bool descDataSlotsDestroyed = false;

    struct DescDataSlots
    {
        std::unordered_map<int, DescDataSlot> entries;

        ~DescDataSlots()
        {
            descDataSlotsDestroyed = true;
        }
    };

    DescDataSlots* descDataSlots()
    {
        // A caller's thread-local destructor can use descriptors after the slots are destroyed.
        if(descDataSlotsDestroyed)
            return nullptr;
        thread_local DescDataSlots slots;
        return &slots;
    }
}

int acquireTensileGemmData(hipDataType            dataType,
                           rocblaslt_compute_type typeCompute,
                           std::shared_ptr<void>& gemmData)
{
    auto slots = descDataSlots();
    if(!slots)
    {
        gemmData = std::make_shared<TensileDataGemm>(makeDefaultDescData(dataType, typeCompute));
        return -1;
    }

    const int key  = (static_cast<int>(dataType) << 16) | static_cast<int>(typeCompute);
    auto&     slot = slots->entries.try_emplace(key, dataType, typeCompute).first->second;
    if(auto data = std::move(slot.spare))
    {
        // Assignment resets every field and lets the vectors reuse their allocations.
        *data    = slot.pristine;
        gemmData = std::move(data);
    }
    else
    {
        gemmData = std::make_shared<TensileDataGemm>(slot.pristine);
    }
    return key;
}

void releaseTensileGemmData(int poolKey, std::shared_ptr<void>& gemmData)
{
    if(gemmData.use_count() != 1)
        return;
    auto slots = descDataSlots();
    if(!slots)
        return;
    auto it = slots->entries.find(poolKey);
    if(it != slots->entries.end() && !it->second.spare)
        it->second.spare = std::static_pointer_cast<TensileDataGemm>(std::move(gemmData));
}

bool useRocRoller(rocblaslt_handle handle, const RocblasltContractionProblem& prob)
{
    // Do not use rocRoller for a fused all-to-all
    RocblasltFusionInfo fusedInfo;
    if(rocblaslt_resolve_fused_a2a(prob, fusedInfo))
        return false;

    // Do not use rocRoller for FP4 A + FP4 B with pre-swizzled (shuffled) scale layout
    bool isFp4A = (prob.a_type == static_cast<hipDataType>(HIP_R_4F_E2M1));
    bool isFp4B = (prob.b_type == static_cast<hipDataType>(HIP_R_4F_E2M1));
    bool isShuffledScale
        = (prob.scaleAType
               == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT
           && prob.scaleBType
                  == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT);
    if(isFp4A && isFp4B && isShuffledScale)
        return false;

    // Do not use rocRoller for FP8 E4M3 A + FP8 E4M3 B with pre-swizzled (shuffled) scale layout
    bool isFp8A = (prob.a_type == static_cast<hipDataType>(HIP_R_8F_E4M3));
    bool isFp8B = (prob.b_type == static_cast<hipDataType>(HIP_R_8F_E4M3));
    if(isFp8A && isFp8B && isShuffledScale)
        return false;

    // Nor for FP6 A + FP6 B with scales shuffled in 128-row by 4-K-block tiles
    bool isScale128x4
        = (prob.scaleAType == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT
           && prob.scaleBType
                  == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT);
    if(isFp6Datatype(prob.a_type) && isFp6Datatype(prob.b_type) && isScale128x4)
        return false;

    return handle->useRocRoller == 1
           || (handle->useRocRoller == -1
               && (isBlockScaling(prob.scaleAType) || isBlockScaling(prob.scaleBType)));
}

rocblaslt_status validateFp8InputEncoding(rocblaslt_handle                   handle,
                                          const RocblasltContractionProblem& prob)
{
    const auto isFnuz
        = [](hipDataType type) { return type == HIP_R_8F_E4M3_FNUZ || type == HIP_R_8F_E5M2_FNUZ; };
    if(!isFnuz(prob.a_type) && !isFnuz(prob.b_type))
        return rocblaslt_status_success;

    const bool gfx950 = std::string_view(handle->properties.gcnArchName).substr(0, 6) == "gfx950";
    // gfx950 has no FNUZ MX kernels, including in the TensileLite library.
    if(gfx950 && (isBlockScaling(prob.scaleAType) || isBlockScaling(prob.scaleBType)))
        return rocblaslt_status_not_supported;

    // Check the original types before rocRoller folds FNUZ and OCP into the same kernel key.
    if(useRocRoller(handle, prob)
#ifdef HIPBLASLT_USE_ROCROLLER
       && rocRollerUsesOcpFp8(handle)
#else
       // Checked-in gfx950 kernels already require exact types. Return the same
       // status as the JIT build when forcing this backend with FNUZ.
       && gfx950
#endif
    )
        return rocblaslt_status_not_supported;

    return rocblaslt_status_success;
}

namespace
{
    /**
     * How much work a single shape's tuning does.
     *
     * Deliberately the same measurement hipblaslt-bench performs: a fixed count
     * of untimed launches followed by a fixed count of timed ones, over rotating
     * buffers, with every candidate measured the same way. Matching it is the
     * point, since the two are expected to reach the same winner on the same
     * shape, and a cheaper or differently-shaped measurement here would show up
     * as the tuner and the bench client disagreeing.
     */
    struct TuningPolicy
    {
        // Through the secure accessor like the mode itself, so a process in a
        // secure execution context runs every knob at its default.
        static int envInt(const char* name, int fallback)
        {
            if(const char* env = rocblaslt_secure_getenv(name))
            {
                try
                {
                    return std::stoi(env);
                }
                catch(...)
                {
                }
            }
            return fallback;
        }

        /**
         * Measure every kernel that can run the problem rather than the ranked
         * prefix the prediction model returns.
         *
         * The prefix is a hard ceiling on quality: on a 1024x512x1024 fp16 case
         * the fastest kernel sat outside the top 128 entirely, so no amount of
         * timing care could reach it. Enumerating removes that ceiling and makes
         * the per-shape budget the only bound.
         */
        static bool allKernels()
        {
            return envInt("HIPBLASLT_TUNING_ALL_KERNELS", 1) != 0;
        }
        /** Ranked-prefix size. Ignored when allKernels() is on. */
        static int candidateCap()
        {
            return std::max(1, envInt("HIPBLASLT_TUNING_MAX_CANDIDATES", 128));
        }

        // Online's defaults are smaller: each timed launch is a caller's call.
        // Unclamped, so the notice for a cap below 2 shows the value given; the
        // tuner clamps it.
        static int onlineCandidateCap()
        {
            return envInt("HIPBLASLT_TUNING_MAX_CANDIDATES", 5);
        }
        static int onlineHotIterations()
        {
            return std::max(1, envInt("HIPBLASLT_TUNING_HOT_ITERS", 3));
        }
        // A few untimed calls let the clocks settle before timing starts. They
        // run default selection's pick, so they cost nothing over tuning off.
        static int onlineColdIterations()
        {
            return std::max(0, envInt("HIPBLASLT_TUNING_COLD_ITERS", 3));
        }
        static int onlineMinImprovementPercent()
        {
            return envInt("HIPBLASLT_TUNING_MIN_IMPROVEMENT_PCT", 0);
        }
        static int onlineLivePairCap()
        {
            return std::max(1,
                            envInt("HIPBLASLT_TUNING_MAX_EVENT_PAIRS",
                                   rocblaslt::OnlineTunerConfig::c_defaultLivePairCap));
        }

        /**
         * Invalidate the instruction cache between timed launches, as the bench
         * client does when tuning.
         *
         * On by default because it demonstrably improves agreement with bench:
         * across three fp16 shapes the tuner reached bench's exact winner on
         * two of them with the flush on, and repeated runs picked the same
         * kernel on those two. It is not a cure-all. On a shape whose leading
         * kernels sit within a couple of percent of each other the choice stays
         * unstable with the flush on, because at that separation the ordering
         * is below what either tool can resolve.
         *
         * The cost is about 5% of tuning time (135.6s to 142.5s on
         * 2048x1024x2048), far less than the ~10 us per flush suggests, because
         * the flush launches pipeline behind the GEMMs rather than serialising
         * with them.
         */
        static bool flushICache()
        {
            return envInt("HIPBLASLT_TUNING_FLUSH_ICACHE", 1) != 0;
        }
        /**
         * Untimed launches before measuring, then launches in the timed batch.
         *
         * The same fixed counts hipblaslt-bench uses when tuning, so a candidate
         * is measured over exactly the work bench would measure it over. Counts
         * rather than durations on purpose: matching bench's numbers is what
         * makes the two comparable, and the tuner still finishes sooner because
         * its launches cost about an eighth of what bench's do.
         */
        static int coldIterations()
        {
            return std::max(0, envInt("HIPBLASLT_TUNING_COLD_ITERS", 1000));
        }
        static int hotIterations()
        {
            return std::max(1, envInt("HIPBLASLT_TUNING_HOT_ITERS", 1000));
        }
        /**
         * Whether candidates are timed with HIP events rather than the host clock.
         * Not on Windows until the minimum supported runtime has ROCm/rocm-systems#13190.
         * Without it, HIP's PAL backend writes later launches' end times into an event
         * record's timestamp and derives elapsed time from the host clock, so an event
         * pair does not time the batch it brackets.
         */
        static constexpr bool gpuTimer()
        {
#ifdef _WIN32
            return false;
#else
            return true;
#endif
        }
        /**
         * Wall-clock ceiling for one shape, or zero for no ceiling.
         *
         * Five minutes by default, to bound how long a first matmul can block
         * inside a live application. An exhaustive search at bench's iteration
         * counts costs minutes and grows with the shape; fp16 shapes up to
         * 2048x1024x2048 tune in 53 to 146 seconds on MI300X, inside the
         * default.
         *
         * A search the ceiling cuts short keeps its winner, marked incomplete.
         * Candidates are not enumerated in order of expected performance, so the
         * best of an arbitrary prefix is usually not the shape's best kernel,
         * but default selection's own pick is measured first and so is always in
         * that prefix, which makes the recorded winner no slower than not tuning
         * at all. The row carries the ceiling it ran under, and only a run whose
         * ceiling beats it benchmarks the shape again, so a workload rerun at
         * the same setting pays nothing and appends nothing.
         *
         * Zero removes the ceiling, which is how a shape too large to finish
         * inside it gets a final answer.
         */
        static double perShapeBudgetUs()
        {
            constexpr int kDefaultBudgetMs = 5 * 60 * 1000;
            return 1000.0
                   * std::max(0, envInt("HIPBLASLT_TUNING_BUDGET_MS_PER_SHAPE", kDefaultBudgetMs));
        }
        /**
         * Device memory the rotation may use, so successive launches do not read
         * and write the same lines.
         *
         * Every tensor a candidate touches is rotated, not just the operands:
         * A, B, C, D, the aux tensor and a gradient bias. Leaving any of them
         * unrotated leaves that part of the footprint resident and partially
         * defeats the point. The workspace is one buffer every block shares, as
         * in hipblaslt-bench.
         *
         * Without this the inputs stay resident after the first iteration and
         * every candidate is measured cache-hot, which is not how a production
         * GEMM runs and which measurably reorders the field: on MI300X, with
         * 256 MB of last-level cache to defeat, a hot measurement picked a
         * different kernel than hipblaslt-bench did on the same shape. 512 MB
         * matches what the bench client uses when tuning. Zero disables
         * rotation and restores the cache-hot behaviour.
         */
        static int rotatingMegabytes()
        {
            return std::max(0, envInt("HIPBLASLT_TUNING_ROTATING_MB", 512));
        }
        static size_t rotatingBytes()
        {
            return size_t(rotatingMegabytes()) * 1024 * 1024;
        }

        /**
         * The search this run would perform for a caller with this workspace,
         * as recorded on the rows it writes and compared against old rows.
         */
        static TensileLite::TuningSearch search(size_t workspaceBytes)
        {
            TensileLite::TuningSearch s;
            s.mode           = TensileLite::TuningMode::Tune;
            s.allKernels     = allKernels();
            s.maxCandidates  = s.allKernels ? 0 : candidateCap();
            s.workspaceBytes = workspaceBytes;
            s.coldIters      = coldIterations();
            s.hotIters       = hotIterations();
            s.flushICache    = flushICache();
            s.rotatingMb     = rotatingMegabytes();
            return s;
        }

        /** The settings an online row was explored under, as the tuner applied them. */
        static TensileLite::TuningSearch onlineSearch(size_t workspaceBytes)
        {
            const auto&               tuner = rocblaslt::OnlineTuner::getInstance();
            TensileLite::TuningSearch s;
            s.mode           = TensileLite::TuningMode::Online;
            s.allKernels     = false;
            s.maxCandidates  = tuner.topK();
            s.workspaceBytes = workspaceBytes;
            s.coldIters      = tuner.coldCalls();
            s.hotIters       = tuner.repeats();
            s.flushICache    = false;
            s.rotatingMb     = 0;
            return s;
        }
    };

    // Where a test makes later tuning attempts go wrong on purpose. Without the
    // test hooks nothing can set one, and every check below is constant false.
    enum class TuningFailureStage : int
    {
        None               = 0,
        Setup              = 1,
        Enumeration        = 2,
        MidSearch          = 3,
        TruncateAfterFirst = 4,
        BudgetSpent        = 5,
        ScratchAlloc       = 6,
        Seeding            = 7,
        FlushCost          = 8,
    };

    std::atomic<int> g_injectedTuningFailure{0};

    bool tuningFailureInjected(TuningFailureStage stage)
    {
        return g_injectedTuningFailure.load(std::memory_order_relaxed) == static_cast<int>(stage);
    }

    /**
     * Device memory owned by the tuning path.
     *
     * Candidates must never write the caller's buffers, and the library has no
     * general workspace allocator to borrow, so tuning brings its own. Gating on
     * the caller's workspace being large enough to cover isolation instead would
     * mean tuning essentially never runs under a framework.
     *
     * One allocation per device, grown on demand, freed at process exit. All
     * tuning on a device is serialised, so a single buffer is enough.
     */
    class TuningScratch
    {
    public:
        static TuningScratch& instance()
        {
            static TuningScratch gInstance;
            return gInstance;
        }

        ~TuningScratch()
        {
            for(const auto& entry : m_slots)
                static_cast<void>(hipFree(entry.second.ptr));
        }

        size_t cap() const
        {
            return m_cap;
        }

        /** Why acquire() returned null, so the caller can tell policy from failure. */
        enum class Denial
        {
            None = 0,
            OverCap,
            Unavailable,
        };

        /**
         * Null when the request exceeds the cap or allocation fails.
         *
         * Those two are reported apart through denial. Refusing a request over
         * the cap is the cap working as configured, while a device that will not
         * give up the memory is a failure, and folding both into one outcome
         * told a user whose GPU was out of memory to raise a limit that was
         * never reached.
         *
         * One buffer per device, keyed by whichever device is current, because
         * that is the device hipMalloc will allocate on. A single process-wide
         * buffer handed the pointer allocated on the first device tuned to every
         * later device, so a candidate on device 1 read and wrote device 0
         * memory: on a peer-capable pair that silently measures cross-device
         * traffic, and otherwise it faults.
         */
        void* acquire(size_t bytes, Denial* denial = nullptr)
        {
            const auto deny = [&](Denial why) -> void* {
                if(denial)
                    *denial = why;
                return nullptr;
            };

            if(denial)
                *denial = Denial::None;

            if(bytes == 0 || bytes > m_cap)
                return deny(Denial::OverCap);

            int device = 0;
            if(hipGetDevice(&device) != hipSuccess)
                return deny(Denial::Unavailable);

            Slot& slot = m_slots[device];

            // A test's refusal goes through hipMalloc too, past a buffer that
            // would fit, so HIP records the failure as it does for a full device.
            const bool refuse = tuningFailureInjected(TuningFailureStage::ScratchAlloc);
            if(bytes <= slot.size && !refuse)
                return slot.ptr;

            // Taken before the calls below, so an error it sees is the caller's.
            const bool callerErrorPending = hipPeekAtLastError() != hipSuccess;

            if(slot.ptr)
                static_cast<void>(hipFree(slot.ptr));
            slot.ptr  = nullptr;
            slot.size = 0;

            void* fresh = nullptr;
            if(hipMalloc(&fresh, refuse ? SIZE_MAX : bytes) != hipSuccess)
            {
                // The matmul goes on without this search and succeeds, so this
                // error must not reach the caller's next hipGetLastError, unless
                // it replaced one the caller had: clearing it would then leave
                // the caller nothing to read.
                if(!callerErrorPending)
                    static_cast<void>(hipGetLastError());
                return deny(Denial::Unavailable);
            }

            slot.ptr  = fresh;
            slot.size = bytes;
            return slot.ptr;
        }

    private:
        TuningScratch()
        {
            if(const char* env = rocblaslt_secure_getenv("HIPBLASLT_TUNING_SCRATCH_MAX_BYTES"))
            {
                try
                {
                    m_cap = static_cast<size_t>(std::stoull(env));
                }
                catch(...)
                {
                }
            }
        }

        struct Slot
        {
            void*  ptr  = nullptr;
            size_t size = 0;
        };

        // Only ever touched with the tuning lock held.
        std::map<int, Slot> m_slots;
        size_t              m_cap = size_t(1) << 30;
    };

    /**
     * Byte span each output tensor covers, computed from the strides actually in
     * the problem rather than assumed to be dense.
     *
     * Returns 0 when the span cannot be established, which makes the caller skip
     * tuning. Guessing here would mean handing a kernel a buffer smaller than it
     * writes, so every uncertain case declines instead.
     *
     * `expanded` reports that a stride was rounded up to keep the result an
     * upper bound, which happens for broadcast layouts such as a zero batch
     * stride. Over-allocating scratch to write into is harmless, but the same
     * span used as a read length against the caller's buffer runs off the end of
     * an allocation that only ever held one batch, so rotation asks for this
     * flag on the tensors it copies from.
     */
    size_t tensorSpanBytes(size_t elementSize,
                           size_t rows,
                           size_t cols,
                           size_t colStride,
                           size_t batchCount,
                           size_t batchStride,
                           bool*  expanded = nullptr)
    {
        if(expanded)
            *expanded = false;

        if(elementSize == 0 || rows == 0 || cols == 0)
            return 0;

        const size_t batches = std::max<size_t>(batchCount, 1);

        // A column stride below the row count would overlap columns; treat as
        // dense rather than under-allocating.
        const size_t effectiveColStride = std::max(colStride, rows);
        if(expanded && effectiveColStride != colStride)
            *expanded = true;

        // Every guard precedes the multiplication it protects. Checking after
        // the fact reads an already-wrapped value and lets a too-small buffer
        // through.
        if(cols > 1 && effectiveColStride > (SIZE_MAX - rows) / (cols - 1))
            return 0;

        const size_t perBatch = effectiveColStride * (cols - 1) + rows;
        const size_t effectiveBatchStride
            = (batches > 1) ? std::max(batchStride, perBatch) : perBatch;
        if(expanded && batches > 1 && effectiveBatchStride != batchStride)
            *expanded = true;

        if(batches > 1 && effectiveBatchStride > (SIZE_MAX - perBatch) / (batches - 1))
            return 0;

        const size_t elements = effectiveBatchStride * (batches - 1) + perBatch;
        if(elements > (SIZE_MAX / elementSize))
            return 0;

        return elements * elementSize;
    }

    size_t elementSizeOf(hipDataType type)
    {
        return static_cast<size_t>(
            TensileLite::DataTypeInfo::Get(hipDataType_to_tensile_type(type)).elementSize);
    }

    /** Same shape as the Synchronizer the handle allocates. */
    constexpr size_t kSynchronizerBytes = 16 * 409600 * sizeof(int);

    struct ScratchLayout
    {
        bool   usable = false;
        size_t total  = 0;

        size_t offsetD            = 0;
        size_t bytesD             = 0;
        size_t bytesInPlaceC      = 0;
        size_t offsetE            = 0;
        size_t bytesE             = 0;
        size_t offsetBias         = 0;
        size_t bytesBias          = 0;
        size_t offsetAmaxD        = 0;
        size_t bytesAmaxD         = 0;
        size_t offsetWorkspace    = 0;
        size_t bytesWorkspace     = 0;
        size_t offsetSynchronizer = 0;

        // Rotation. Every tensor a candidate touches gets blockCount copies,
        // strided by its aligned span; block 0 of each input holds a copy of the
        // caller's data and the rest are broadcast from it. blockCount is always
        // at least 1, so the unrotated case is just the degenerate one.
        //
        // C is rotated whenever it is a distinct buffer, as hipblaslt-bench
        // rotates it, though at beta zero the kernel never reads the copies.
        // When C aliases D it is covered by D's rotation instead.
        size_t blockCount      = 1;
        size_t offsetA         = 0;
        size_t bytesA          = 0;
        size_t strideA         = 0;
        size_t offsetB         = 0;
        size_t bytesB          = 0;
        size_t strideB         = 0;
        size_t offsetC         = 0;
        size_t bytesC          = 0;
        size_t strideC         = 0;
        size_t strideD         = 0;
        size_t strideE         = 0;
        size_t strideBias      = 0;

        // The vectors a candidate only reads rotate with A, B and C, as
        // hipblaslt-bench's do: a bias the epilogue reads, scalar or vector
        // scales, and the alpha vector. A read bias's block is sized like a
        // gradient's, but each block copies only the caller's extent of it,
        // copyBiasIn.
        size_t offsetBiasIn        = 0;
        size_t bytesBiasIn         = 0;
        size_t copyBiasIn          = 0;
        size_t strideBiasIn        = 0;
        size_t offsetScaleA        = 0;
        size_t bytesScaleA         = 0;
        size_t strideScaleA        = 0;
        size_t offsetScaleB        = 0;
        size_t bytesScaleB         = 0;
        size_t strideScaleB        = 0;
        size_t offsetScaleAlphaVec = 0;
        size_t bytesScaleAlphaVec  = 0;
        size_t strideScaleAlphaVec = 0;
    };

    // Saturating, so an overflowing layout ends up obviously too large rather
    // than wrapping to a plausible-looking small number.
    size_t addSat(size_t a, size_t b)
    {
        return (a > SIZE_MAX - b) ? SIZE_MAX : a + b;
    }

    size_t mulSat(size_t a, size_t b)
    {
        if(a == 0 || b == 0)
            return 0;
        return (a > SIZE_MAX / b) ? SIZE_MAX : a * b;
    }

    int64_t toInt64(size_t v)
    {
        return static_cast<int64_t>(std::min<size_t>(v, std::numeric_limits<int64_t>::max()));
    }

    // Whether a launch reads C. hipBLASLt's beta is a host scalar, decoded here
    // as updateTensileProblem decodes it, and a zero one leaves C unread.
    bool readsC(const RocblasltContractionProblem& prob)
    {
        if(prob.C == nullptr)
            return false;
        if(prob.alpha == nullptr || prob.beta == nullptr)
            return true;
        double alpha = 0, beta = 0;
        assignAlphaBeta(roc2TensileType(prob.compute_type, false),
                        hipDataType_to_tensile_type(prob.a_type),
                        prob.alpha,
                        prob.beta,
                        &alpha,
                        &beta);
        return beta != 0;
    }

    size_t alignUp(size_t v, size_t a = 256)
    {
        if(v > SIZE_MAX - (a - 1))
            return SIZE_MAX;
        return (v + a - 1) / a * a;
    }

    /**
     * Everything a candidate can write, laid out in one buffer.
     *
     * D is the obvious one, but an epilogue can also write the aux tensor, the
     * bias buffer when it is a gradient, and amaxD; a solution can write its own
     * workspace; and Stream-K writes the Synchronizer, which is shared across
     * every matmul on the handle.
     *
     * rotatingBytes is the budget the rotation copies aim to fill and cap the
     * most scratch the layout may take, normally TuningPolicy::rotatingBytes()
     * and TuningScratch's cap. coldIters and hotIters are the launches each
     * candidate gets, which bound the block count.
     */
    ScratchLayout planScratch(const RocblasltContractionProblem& prob,
                              size_t                             rotatingBytes,
                              size_t                             cap,
                              int32_t                            coldIters,
                              int32_t                            hotIters)
    {
        ScratchLayout layout;

        // Every span below is sized from the extents and strides alone, and the
        // measurement rebases A, B, C and D onto those spans. A batch offset is
        // added to the rebased pointer by the kernel and is not part of any of
        // that arithmetic, so a nonzero one would read or write outside the
        // block it was given.
        //
        // Today this cannot happen: rocblaslt_matmul_valid_args rejects a
        // nonzero offset unless the batch mode is POINTER_ARRAY, and tuning
        // already declines that mode. The check is here because that invariant
        // lives in another file, and if it ever relaxes this code must decline
        // rather than silently run off the end of a block.
        if(prob.batch_offset_a != 0 || prob.batch_offset_b != 0 || prob.batch_offset_c != 0
           || prob.batch_offset_d != 0)
            return layout;

        layout.bytesD = tensorSpanBytes(elementSizeOf(prob.d_type),
                                        prob.m,
                                        prob.n,
                                        prob.col_stride_d,
                                        prob.batch_count,
                                        prob.batch_stride_d);
        if(layout.bytesD == 0)
            return layout;

        // An in-place problem reads C through the D block, so that block has to
        // cover whichever tensor reaches further. C and D share a type but not
        // necessarily a leading dimension or batch stride, and sizing from D
        // alone lets a wider C read off the end of its block into whatever the
        // layout placed next.
        if(prob.C != nullptr && prob.C == prob.D)
        {
            bool expandedInPlaceC = false;
            layout.bytesInPlaceC  = tensorSpanBytes(elementSizeOf(prob.c_type),
                                                   prob.m,
                                                   prob.n,
                                                   prob.col_stride_c,
                                                   prob.batch_count,
                                                   prob.batch_stride_c,
                                                   &expandedInPlaceC);
            if(layout.bytesInPlaceC == 0 || expandedInPlaceC)
                return layout;

            layout.bytesD = std::max(layout.bytesD, layout.bytesInPlaceC);
        }

        if(is_e_enabled(prob.epilogue))
        {
            bool expandedE = false;
            layout.bytesE  = tensorSpanBytes(elementSizeOf(prob.aux_type),
                                            prob.m,
                                            prob.n,
                                            prob.col_stride_e,
                                            prob.batch_count,
                                            prob.batch_stride_e,
                                            &expandedE);
            if(layout.bytesE == 0 || (is_grad_enabled(prob.epilogue) && expandedE))
                return layout;
        }

        // A gradient epilogue writes the bias buffer instead of reading it. The
        // length is a full D row or column depending on the source tensor, so
        // take the larger and stay conservative.
        if(is_grad_enabled(prob.epilogue) && prob.bias != nullptr)
        {
            // Through the same span helper as D and E. Multiplying length by
            // batch count ignores the stride, so a bias_stride larger than the
            // vector length under-allocates and the kernel writes past the end.
            const size_t biasElements = std::max(prob.m, prob.n);
            layout.bytesBias          = tensorSpanBytes(elementSizeOf(prob.bias_type),
                                               biasElements,
                                               1,
                                               biasElements,
                                               prob.batch_count,
                                               static_cast<size_t>(prob.bias_stride));
            if(layout.bytesBias == 0)
                return layout;
        }

        // A bias the epilogue only reads. Its block is sized as conservatively
        // as a gradient's, but the copy into it is the caller's actual extent:
        // the source tensor's length once per batch at the bias batch stride,
        // a single vector when that stride is zero. Left in place when either
        // cannot be sized.
        const size_t biasLength
            = getBiasSrc(prob.epilogue) == TensileLite::ContractionProblemGemm::TENSOR::B ? prob.n
                                                                                          : prob.m;
        if(is_bias_enabled(prob.epilogue) && !is_grad_enabled(prob.epilogue)
           && prob.bias != nullptr)
        {
            const size_t elementSize  = elementSizeOf(prob.bias_type);
            const size_t biasElements = std::max(prob.m, prob.n);
            const size_t biasStride   = prob.bias_stride > 0 ? size_t(prob.bias_stride) : 0;
            const size_t span         = tensorSpanBytes(
                elementSize, biasElements, 1, biasElements, prob.batch_count, biasStride);
            const size_t batches = std::max<size_t>(prob.batch_count, 1);
            const size_t extent
                = mulSat(addSat(mulSat(batches - 1, biasStride), biasLength), elementSize);
            if(span != 0 && extent <= span)
            {
                layout.bytesBiasIn = span;
                layout.copyBiasIn  = extent;
            }
        }

        // Scalar and vector scales and the alpha vector are of the compute
        // type, f32 for an f16 one. A block-scaled or w4a16 scale is left in
        // place: its length depends on a layout only the caller knows.
        const size_t scaleElementSize
            = TensileLite::DataTypeInfo::Get(roc2TensileType(prob.compute_type)).elementSize;
        auto scaleBytes = [&](const void*                                scale,
                              RocblasltContractionProblem::ScalingFormat format,
                              size_t                                     length) -> size_t {
            if(scale == nullptr)
                return 0;
            switch(format)
            {
            case RocblasltContractionProblem::ScalingFormat::Scalar:
                return scaleElementSize;
            case RocblasltContractionProblem::ScalingFormat::Vector:
                return mulSat(length, scaleElementSize);
            default:
                return 0;
            }
        };
        layout.bytesScaleA = scaleBytes(prob.scaleA, prob.scaleAType, prob.m);
        layout.bytesScaleB = scaleBytes(prob.scaleB, prob.scaleBType, prob.n);
        if(prob.scaleAlphaVec != nullptr)
            layout.bytesScaleAlphaVec = mulSat(prob.m, scaleElementSize);

        if(prob.amaxD != nullptr)
            layout.bytesAmaxD = 256;

        layout.bytesWorkspace = prob.workspaceSize;

        // op(A) is m by k and op(B) is k by n, so the stored extents depend on
        // the transposes; col_stride is the leading dimension.
        const size_t rowsA = (prob.trans_a == HIPBLAS_OP_N) ? prob.m : prob.k;
        const size_t colsA = (prob.trans_a == HIPBLAS_OP_N) ? prob.k : prob.m;
        const size_t rowsB = (prob.trans_b == HIPBLAS_OP_N) ? prob.k : prob.n;
        const size_t colsB = (prob.trans_b == HIPBLAS_OP_N) ? prob.n : prob.k;

        bool expandedA = false, expandedB = false, expandedC = false;

        layout.bytesA = tensorSpanBytes(elementSizeOf(prob.a_type),
                                        rowsA,
                                        colsA,
                                        prob.col_stride_a,
                                        prob.batch_count,
                                        prob.batch_stride_a,
                                        &expandedA);
        layout.bytesB = tensorSpanBytes(elementSizeOf(prob.b_type),
                                        rowsB,
                                        colsB,
                                        prob.col_stride_b,
                                        prob.batch_count,
                                        prob.batch_stride_b,
                                        &expandedB);

        // Only when C is its own buffer. An in-place problem reaches C through
        // D, which rotates already.
        if(prob.C != nullptr && prob.C != prob.D && prob.batch_C == nullptr)
        {
            layout.bytesC = tensorSpanBytes(elementSizeOf(prob.c_type),
                                            prob.m,
                                            prob.n,
                                            prob.col_stride_c,
                                            prob.batch_count,
                                            prob.batch_stride_c,
                                            &expandedC);
        }

        layout.strideD             = alignUp(layout.bytesD);
        layout.strideA             = alignUp(layout.bytesA);
        layout.strideB             = alignUp(layout.bytesB);
        layout.strideC             = alignUp(layout.bytesC);
        layout.strideE             = alignUp(layout.bytesE);
        layout.strideBias          = alignUp(layout.bytesBias);
        layout.strideBiasIn        = alignUp(layout.bytesBiasIn);
        layout.strideScaleA        = alignUp(layout.bytesScaleA);
        layout.strideScaleB        = alignUp(layout.bytesScaleB);
        layout.strideScaleAlphaVec = alignUp(layout.bytesScaleAlphaVec);

        // Rotation needs a readable source for A and B, and spans it can size.
        // C is optional: a problem with no separate C still rotates the rest.
        //
        // A span that had to be expanded is an upper bound, not the size of the
        // caller's allocation, so copying it would read past the end of a
        // broadcast input. Swizzled A and B are declined for the mirror-image
        // reason: their physical layout is a re-tiled, padded form whose size is
        // not the logical span at all, so both the copy length and the per-block
        // stride would be wrong. Neither case is worth guessing at, and
        // declining only costs a cache-hot measurement.
        const bool rotatable
            = layout.bytesA != 0 && layout.bytesB != 0 && prob.A != nullptr && prob.B != nullptr
              && prob.batch_A == nullptr && prob.batch_B == nullptr && !expandedA && !expandedB
              && !(expandedC && layout.bytesC != 0) && !prob.swizzleA && !prob.swizzleB;

        // What one block adds to the layout. The workspace is not rotated:
        // every block shares one, as hipblaslt-bench's blocks do. It is sized to
        // the caller's whole limit, often far larger than the tensors, so a copy
        // per block would leave a small problem only a few blocks and measure
        // its inputs cache-hot.
        size_t perBlock = 0;
        for(size_t stride : {layout.strideA,
                             layout.strideB,
                             layout.strideC,
                             layout.strideD,
                             layout.strideE,
                             layout.strideBias,
                             layout.strideBiasIn,
                             layout.strideScaleA,
                             layout.strideScaleB,
                             layout.strideScaleAlphaVec})
            perBlock = addSat(perBlock, stride);

        // Size rotation with the shared benchmark formulas and actual tensor
        // bytes, rather than the allocation spans above. C counts only when
        // beta reads it; matrices count whole columns and batches. Block-scaled
        // and w4a16 scales remain caller-owned and do not count here.
        const auto elements = [&](size_t ld, size_t cols, size_t batchStride) {
            return hipblaslt_bench::rotating_tensor_elements(
                toInt64(ld), toInt64(cols), toInt64(prob.batch_count), toInt64(batchStride));
        };
        const auto bytesOf = [](int64_t elements, hipDataType type) {
            return hipblaslt_bench::size_mul(elements, toInt64(elementSizeOf(type)));
        };
        hipblaslt_bench::RotatingTensors tensors;
        tensors.a = bytesOf(elements(prob.col_stride_a, colsA, prob.batch_stride_a), prob.a_type);
        tensors.b = bytesOf(elements(prob.col_stride_b, colsB, prob.batch_stride_b), prob.b_type);
        if(prob.C != nullptr)
            tensors.c
                = bytesOf(elements(prob.col_stride_c, prob.n, prob.batch_stride_c), prob.c_type);
        tensors.d = bytesOf(elements(prob.col_stride_d, prob.n, prob.batch_stride_d), prob.d_type);
        if(is_e_enabled(prob.epilogue))
            tensors.e
                = bytesOf(elements(prob.col_stride_e, prob.n, prob.batch_stride_e), prob.aux_type);
        if(is_bias_enabled(prob.epilogue) && prob.bias != nullptr)
            tensors.bias
                = bytesOf(hipblaslt_bench::rotating_bias_elements(
                              toInt64(biasLength), prob.bias_stride, toInt64(prob.batch_count)),
                          prob.bias_type);
        tensors.scale_alpha_vec = toInt64(layout.bytesScaleAlphaVec);
        tensors.scale_a         = toInt64(layout.bytesScaleA);
        tensors.scale_b         = toInt64(layout.bytesScaleB);
        tensors.reads_c         = readsC(prob);
        const int64_t footprint = hipblaslt_bench::rotating_block_bytes(tensors);

        // Enough blocks to cover the rotating budget, but no more than the
        // launches that will cycle through them. Each block costs a solve() per
        // candidate, so the iteration count is also what keeps a tiny problem
        // from asking for hundreds of thousands.
        size_t blocks = 1;
        if(rotatable && perBlock != 0 && perBlock != SIZE_MAX && footprint > 0
           && footprint != std::numeric_limits<int64_t>::max())
        {
            const auto plan = hipblaslt_bench::compute_rotating_buffer_plan(
                false, 0, coldIters, hotIters, toInt64(rotatingBytes), footprint);
            blocks = static_cast<size_t>(plan.block_count);
        }

        // Offsets are a pure function of the block count, so sizing is just
        // "lay it out, and if it does not fit, lay out fewer blocks".
        //
        // Saturating arithmetic throughout: a wrapped cursor would produce a
        // total small enough to pass the cap check below and offsets pointing
        // outside the allocation that total then reserves.
        auto place = [&](size_t n) {
            layout.blockCount = n;

            // A single block never has an input's pointer redirected into
            // scratch, so reserving room for them would be dead space that can
            // push an otherwise fine shape over the cap.
            const bool rotating = n > 1;

            size_t cursor  = 0;
            auto   reserve = [&](size_t& offset, size_t span, size_t count) {
                offset = cursor;
                cursor = addSat(cursor, mulSat(span, count));
                cursor = alignUp(cursor);
            };

            reserve(layout.offsetD, layout.strideD, n);
            reserve(layout.offsetE, layout.strideE, n);
            reserve(layout.offsetBias, layout.strideBias, n);
            reserve(layout.offsetAmaxD, layout.bytesAmaxD, 1);
            reserve(layout.offsetWorkspace, layout.bytesWorkspace, 1);
            reserve(layout.offsetSynchronizer, kSynchronizerBytes, 1);
            reserve(layout.offsetA, layout.strideA, rotating ? n : 0);
            reserve(layout.offsetB, layout.strideB, rotating ? n : 0);
            reserve(layout.offsetC, layout.strideC, rotating ? n : 0);
            reserve(layout.offsetBiasIn, layout.strideBiasIn, rotating ? n : 0);
            reserve(layout.offsetScaleA, layout.strideScaleA, rotating ? n : 0);
            reserve(layout.offsetScaleB, layout.strideScaleB, rotating ? n : 0);
            reserve(layout.offsetScaleAlphaVec, layout.strideScaleAlphaVec, rotating ? n : 0);

            return cursor;
        };

        // Trim rather than decline when the full rotation exceeds the cap:
        // fewer blocks still beats measuring everything cache-hot.
        size_t total = place(blocks);
        while(blocks > 1 && total > cap)
        {
            // At least one block goes each pass, so this terminates.
            const size_t over   = total - cap;
            const size_t excess = over / perBlock + (over % perBlock != 0);
            blocks              = (excess >= blocks) ? 1 : blocks - excess;
            total               = place(blocks);
        }

        // A single block over the cap, including a saturated total, is left for
        // acquire to reject so it is reported as the capacity skip it is.
        layout.total  = total;
        layout.usable = true;
        return layout;
    }

    /**
     * Serialises tuning within this process, so the process-owned scratch has
     * exactly one writer. A thread that reaches an untuned shape while another
     * is tuning waits for it rather than skipping its own shape: what tune mode
     * records must not depend on how the threads happened to be scheduled.
     *
     * Work that other threads or streams submit to the device while a search
     * runs still shares the GPU with it and can shift the timings, so tune in a
     * process whose GPU work is quiet enough to measure.
     *
     * Process-local by construction, and sufficient for what it guards: the
     * scratch buffer belongs to this process, so a separate process tuning at
     * the same time cannot corrupt it. What it does not do is coordinate ranks
     * of a multi-process job. Several ranks in tune mode will each benchmark the
     * same shapes, duplicating the work, and if they share one cache file they
     * append to it unsynchronised. Tune once in a single-rank warm-up and run
     * the job in cache mode, which never writes.
     */
    std::mutex& tuningLock()
    {
        static std::mutex gLock;
        return gLock;
    }

    bool streamIsCapturing(hipStream_t stream)
    {
        // HIP cannot capture the null or legacy stream, and asking about them
        // during another stream's capture leaves hipErrorStreamCaptureImplicit.
        if(stream == nullptr || stream == hipStreamLegacy)
            return false;

        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        return hipStreamIsCapturing(stream, &status) == hipSuccess
               && status != hipStreamCaptureStatusNone;
    }

    // A fused all-to-all call signals and writes to its peer ranks, which a
    // candidate launched on scratch would still do, and the ranks do not
    // coordinate a search between them.
    bool isFusedAllToAll(const RocblasltContractionProblem& prob)
    {
        RocblasltFusionInfo info;
        return rocblaslt_resolve_fused_a2a(prob, info);
    }

    /**
     * The indexes tune mode measures for prob, before the baseline is moved to
     * the front, or nothing when they cannot be enumerated.
     *
     * All-kernel enumeration reuses the public getAllSolutions, which already
     * dedups repeated indexes and drops custom kernels that cannot run
     * pointer-array batch. Otherwise it is the list hipblasLtMatmulAlgoGetHeuristic
     * returns, in its order, without the tuning file's entry: the ranked
     * libraries' best, topped up from the size-independent ones when they
     * return fewer than the cap.
     */
    std::optional<std::vector<int>> tuningCandidates(const RocblasltContractionProblem& prob,
                                                     rocblaslt_handle                   handle,
                                                     std::shared_ptr<void>              gemmData)
    {
        std::vector<int> indexes;
        if(gemmData)
            updateTensileData(prob, *std::static_pointer_cast<TensileDataGemm>(gemmData));
        if(TuningPolicy::allKernels())
        {
            std::vector<rocblaslt_matmul_heuristic_result> all;
            if(getAllSolutions(gemmData,
                               handle,
                               rocblaslt::RocGemmType::ROCBLASLT_GEMM,
                               all,
                               prob.workspaceSize)
               != rocblaslt_status_success)
                return std::nullopt;

            // In solution-index order, as getAllSolutions returns them, so a
            // search the budget stops covers the same prefix in every process,
            // which is what lets a rerun under the same ceiling be skipped.
            indexes.reserve(all.size());
            for(const auto& result : all)
                indexes.push_back(rocblaslt::algo::buildIndex(result.algo));
            return indexes;
        }

        const int                                      cap = TuningPolicy::candidateCap();
        std::vector<rocblaslt_matmul_heuristic_result> ranked(cap);
        int                                            returned = 0;
        RocblasltContractionProblem                    probe    = prob;

        bool       layoutRuledOut = false;
        const bool found          = getBestSolutions(probe,
                                                     handle,
                                                     gemmData,
                                                     cap,
                                                     ranked.data(),
                                                     &returned,
                                                     prob.workspaceSize,
                                                     SolutionLookup::Heuristic,
                                                     nullptr,
                                                     &layoutRuledOut)
                                    == rocblaslt_status_success;
        const bool toppedUp
            = returned < cap && !layoutRuledOut
              && topUpWithSizeIndependentSolutions(
                  handle, probe, gemmData, ranked.data(), &returned, cap, prob.workspaceSize);
        if(!found && !toppedUp)
            return std::nullopt;

        indexes.reserve(returned);
        for(int i = 0; i < returned; i++)
            indexes.push_back(rocblaslt::algo::buildIndex(ranked[i].algo));
        return indexes;
    }

    /**
     * Benchmark candidates on isolated scratch and say what happened.
     *
     * Returns a reason rather than a bare -1 so the caller can report exactly
     * one terminal event per attempt. On TuningAttempt::Tuned, and only then,
     * winnerIndexOut and winnerOut describe the winner.
     *
     * Nothing here touches the caller's buffers. The winner is launched once by
     * the normal path afterwards, on the real ones.
     *
     * baselineIndex is the kernel the call launches if tuning finds nothing
     * faster. It is measured first, and a search the budget stops is recorded
     * only when it was measured, so a partial winner can never be slower than
     * what the caller would have run untuned.
     */
    TensileLite::TuningAttempt benchmarkAndSelectWinner(
        rocblaslt_handle                    handle,
        const RocblasltContractionProblem&  prob,
        const TensileLite::ProblemOverride& key,
        std::shared_ptr<void>               gemmData,
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>&
                                                library,
        std::shared_ptr<TensileLite::Hardware>& hardware,
        TensileLite::hip::SolutionAdapter*      adapter,
        int                                     baselineIndex,
        TensileLite::TunedEntry&                winnerOut,
        int&                                    winnerIndexOut)
    {
        using TensileLite::TuningAttempt;

        // An error the thread already had is the caller's and stays: the
        // cleanups below clear the last error only when there was none.
        const bool callerErrorPending = hipPeekAtLastError() != hipSuccess;

        // Wall clock from function entry, not the sum of the timed spans.
        // Scratch allocation, rotation seeding, enumeration, support checks,
        // solve() and code-object loading are most of the cost and none of them
        // land in a span, so a span-only total said 10 seconds while the call
        // took 17. Starting the clock at entry also stops a slow setup from
        // handing the measurement loop a budget that is already spent.
        const double budgetUs  = TuningPolicy::perShapeBudgetUs();
        const auto   started   = std::chrono::steady_clock::now();
        auto         elapsedUs = [&] {
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()
                                                             - started)
                .count();
        };
        auto outOfBudget = [&] {
            return budgetUs > 0.0
                   && (tuningFailureInjected(TuningFailureStage::BudgetSpent)
                       || elapsedUs() > budgetUs);
        };

        const bool inPlace = (prob.C == prob.D);
        if(inPlace)
        {
            double alpha = 0.0, beta = 0.0;
            assignAlphaBeta(roc2TensileType(prob.compute_type, false),
                            hipDataType_to_tensile_type(prob.a_type),
                            prob.alpha,
                            prob.beta,
                            &alpha,
                            &beta);
            if(beta != 0.0)
            {
                // With C and D aliased, every launch overwrites the input for
                // the next launch. The cold and the timed launches each cycle
                // through the same rotation blocks, so a nonzero beta compounds
                // C repeatedly and quickly measures Inf/NaN rather than the
                // caller's problem. Resetting C
                // inside the one event span would time the copies, so decline
                // this case until the timing loop can provide an untimed reset
                // before every reuse.
                TensileLite::TuningCounters::instance().skipped++;
                return TuningAttempt::SkippedInPlaceBeta;
            }
        }

        const ScratchLayout layout = planScratch(prob,
                                                 TuningPolicy::rotatingBytes(),
                                                 TuningScratch::instance().cap(),
                                                 TuningPolicy::coldIterations(),
                                                 TuningPolicy::hotIterations());
        if(!layout.usable)
        {
            TensileLite::TuningCounters::instance().skipped++;
            return TuningAttempt::SkippedExtentUnknown;
        }

        TuningScratch::Denial denial = TuningScratch::Denial::None;
        void*                 base   = TuningScratch::instance().acquire(layout.total, &denial);
        if(base == nullptr)
        {
            // Only the cap is a policy decline. An allocation the device refused
            // is a failure, and counting it as skipped would hide it among the
            // shapes tuning is expected to pass over.
            if(denial != TuningScratch::Denial::OverCap)
                return TuningAttempt::FallbackScratchAlloc;

            TensileLite::TuningCounters::instance().skipped++;
            return TuningAttempt::SkippedScratchCap;
        }

        // Announced here, past the declines and before enumeration, because this
        // is the first point at which the caller is certainly about to block.
        // getAllSolutions over a thousand-odd candidates is itself part of that
        // wait, so saying it afterwards would explain a pause only once it was
        // nearly over.
        TensileLite::TuningCounters::instance().attempts++;
        if(TensileLite::shouldLogTuningStart(key))
        {
            std::ostringstream msg;
            auto               opChar = [](hipblasOperation_t op) {
                return op == HIPBLAS_OP_N ? 'N' : op == HIPBLAS_OP_C ? 'C' : 'T';
            };
            msg << "tuning-start m=" << prob.m << " n=" << prob.n << " k=" << prob.k
                << " batch=" << prob.batch_count << " trans=" << opChar(prob.trans_a)
                << opChar(prob.trans_b) << " types=" << hip_datatype_to_string(prob.a_type) << "/"
                << hip_datatype_to_string(prob.d_type)
                << "; this call will block until it finishes";
            log_tuning_lifecycle(__func__, msg.str());
        }

        auto* bytes = static_cast<uint8_t*>(base);

        // Candidates run against a copy of the problem whose outputs point into
        // scratch. C is left alone unless it aliases D, in which case both move
        // so setCEqualsD stays true and the predicate set does not change.
        RocblasltContractionProblem scratchProb = prob;

        scratchProb.D            = bytes + layout.offsetD;
        scratchProb.E            = layout.bytesE ? bytes + layout.offsetE : prob.E;
        scratchProb.workspace    = layout.bytesWorkspace ? bytes + layout.offsetWorkspace : nullptr;
        scratchProb.Synchronizer = bytes + layout.offsetSynchronizer;
        if(layout.bytesAmaxD)
            scratchProb.amaxD = bytes + layout.offsetAmaxD;
        if(layout.bytesBias)
            scratchProb.bias = bytes + layout.offsetBias;
        if(inPlace)
            scratchProb.C = scratchProb.D;

        auto resetSynchronizer = [&] {
            return hipMemsetAsync(
                       bytes + layout.offsetSynchronizer, 0, kSynchronizerBytes, prob.stream)
                   == hipSuccess;
        };

        // Zero the whole buffer before anything reads it.
        //
        // Scratch comes from a raw hipMalloc, and not every span in it gets
        // seeded: an in-place problem reads C through D, and a solution can read
        // its own workspace. Those reads would land on whatever the allocator
        // handed back, where a denormal pattern changes the timing of the very
        // thing being measured and a NaN or Inf can change it a great deal. Zero
        // is uniform, cheap and cannot denormal. A gradient epilogue's E, which
        // it reads, is seeded with the caller's below.
        if(tuningFailureInjected(TuningFailureStage::Setup)
           || hipMemsetAsync(bytes, 0, layout.total, prob.stream) != hipSuccess)
        {
            if(!callerErrorPending)
                static_cast<void>(hipGetLastError());
            return TuningAttempt::FallbackSetup;
        }

        // Every path after the first scratch operation must drain this stream
        // before the function releases the process-wide tuning lock. Most
        // successful paths are already synchronized by the timing events, but
        // enumeration failures, allocation exceptions and an exhausted budget
        // can return earlier. Without this guard, another thread can acquire the
        // lock on a different stream and reuse the same scratch while the
        // memset/copies above are still in flight.
        struct StreamDrain
        {
            hipStream_t stream;
            bool        keepLastError;
            ~StreamDrain()
            {
                static_cast<void>(hipStreamSynchronize(stream));
                if(!keepLastError)
                    static_cast<void>(hipGetLastError());
            }
        } streamDrain{prob.stream, callerErrorPending};

        if(is_grad_enabled(prob.epilogue) && layout.bytesE
           && !rocblaslt::seedGradientAuxiliary(bytes + layout.offsetE,
                                                prob.E,
                                                layout.bytesE,
                                                layout.strideE,
                                                layout.blockCount,
                                                prob.stream))
            return TuningAttempt::FallbackSetup;

        // Seed the rotation inputs over the zeros. Block 0 takes the caller's
        // inputs so the data is representative of what the kernel will really
        // see, and the rest are broadcast from it.
        size_t blocks = layout.blockCount;
        if(blocks > 1)
        {
            auto seed = [&](size_t offset, size_t stride, const void* src, size_t span) {
                if(hipMemcpyAsync(bytes + offset, src, span, hipMemcpyDeviceToDevice, prob.stream)
                   != hipSuccess)
                    return false;
                for(size_t b = 1; b < blocks; b++)
                    if(hipMemcpyAsync(bytes + offset + b * stride,
                                      bytes + offset,
                                      span,
                                      hipMemcpyDeviceToDevice,
                                      prob.stream)
                       != hipSuccess)
                        return false;
                return true;
            };

            const bool seeded
                = seed(layout.offsetA, layout.strideA, prob.A, layout.bytesA)
                  && seed(layout.offsetB, layout.strideB, prob.B, layout.bytesB)
                  && (layout.bytesC == 0
                      || seed(layout.offsetC, layout.strideC, prob.C, layout.bytesC))
                  && (layout.bytesBiasIn == 0
                      || seed(
                          layout.offsetBiasIn, layout.strideBiasIn, prob.bias, layout.copyBiasIn))
                  && (layout.bytesScaleA == 0
                      || seed(layout.offsetScaleA,
                              layout.strideScaleA,
                              prob.scaleA,
                              layout.bytesScaleA))
                  && (layout.bytesScaleB == 0
                      || seed(layout.offsetScaleB,
                              layout.strideScaleB,
                              prob.scaleB,
                              layout.bytesScaleB))
                  && (layout.bytesScaleAlphaVec == 0
                      || seed(layout.offsetScaleAlphaVec,
                              layout.strideScaleAlphaVec,
                              prob.scaleAlphaVec,
                              layout.bytesScaleAlphaVec));

            if(tuningFailureInjected(TuningFailureStage::Seeding) || !seeded
               || hipStreamSynchronize(prob.stream) != hipSuccess)
            {
                // Fall back to a single block rather than abandoning the shape.
                if(!callerErrorPending)
                    static_cast<void>(hipGetLastError());
                blocks = 1;
            }
        }

        auto enumerated = tuningCandidates(prob, handle, gemmData);
        if(!enumerated || tuningFailureInjected(TuningFailureStage::Enumeration))
            return TuningAttempt::FallbackEnumeration;
        std::vector<int> candidateIndexes = std::move(*enumerated);

        // Moved to the front with the rest left in order, so it is measured
        // first whichever way the candidates were enumerated.
        if(baselineIndex >= 0)
        {
            auto at = std::find(candidateIndexes.begin(), candidateIndexes.end(), baselineIndex);
            if(at != candidateIndexes.end())
                std::rotate(candidateIndexes.begin(), at, at + 1);
            else
                candidateIndexes.insert(candidateIndexes.begin(), baselineIndex);
        }

        // Resolve through the same path replay uses. Enumeration and
        // getSolutionByIndex are different lookups and can disagree for one
        // index depending on which placeholder libraries have been
        // materialised; benchmarking the enumerated object and replaying the
        // resolved one would measure a kernel the cache never runs. Resolving
        // here makes the two identical by construction.
        std::vector<std::shared_ptr<TensileLite::ContractionSolution>> candidates;
        candidates.reserve(candidateIndexes.size());
        for(int index : candidateIndexes)
            if(auto solution = library->getSolutionByIndex(*hardware, index))
                candidates.push_back(std::move(solution));

        if(candidates.empty())
            return TuningAttempt::FallbackEnumeration;

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
        {
            std::ostringstream msg;
            msg << "tuning-cache: setup candidates=" << candidates.size()
                << (TuningPolicy::allKernels() ? " (all kernels)" : " (ranked prefix)")
                << " baseline=" << baselineIndex << " scratch=" << layout.total
                << "B blocks=" << blocks << " workspace=" << prob.workspaceSize << "B";
            log_info(__func__, msg.str());
        }

        std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);

        // Owned, because the exits below are not all returns. isSolutionSupported
        // is called outside the per-candidate try block and can throw, and that
        // exception unwinds all the way to the tuning fallback in the caller. A
        // pair of raw handles destroyed only on the success path leaked two
        // events per such failure until event creation itself started failing.
        struct EventPair
        {
            hipEvent_t start = nullptr;
            hipEvent_t stop  = nullptr;

            ~EventPair()
            {
                if(start)
                    static_cast<void>(hipEventDestroy(start));
                if(stop)
                    static_cast<void>(hipEventDestroy(stop));
            }
        } events;

        if(hipEventCreate(&events.start) != hipSuccess
           || hipEventCreate(&events.stop) != hipSuccess)
            return TuningAttempt::FallbackSetup;

        // hipblaslt-bench's measurement, from the same code: per candidate the cold
        // launches, then one timed batch of hot launches with the instruction cache
        // flushed after each and the flush's per-device cost taken back out, the
        // lowest time winning. Tune mode times on HIP events, or on the host clock
        // between stream synchronizations where events cannot time a batch.
        hipblaslt_bench::TimingConfig timing;
        timing.iters         = TuningPolicy::hotIterations();
        timing.use_gpu_timer = TuningPolicy::gpuTimer();

        hipblaslt_bench::SearchConfig search;
        search.cold_calls = TuningPolicy::coldIterations();
        search.flush      = TuningPolicy::flushICache();

        hipStream_t stream = prob.stream;
        if(search.flush)
        {
            int             device = 0;
            hipDeviceProp_t props{};
            if(hipGetDevice(&device) != hipSuccess
               || hipGetDeviceProperties(&props, device) != hipSuccess)
                return TuningAttempt::FallbackSetup;

            search.flush_grid = hipblaslt_bench::flush_icache_grid(props);
            if(tuningFailureInjected(TuningFailureStage::FlushCost)
               || !hipblaslt_bench::flush_cost_us(
                   timing.use_gpu_timer, props, events.start, events.stop, stream, timing.flush_us))
            {
                if(!callerErrorPending)
                    static_cast<void>(hipGetLastError());
                return TuningAttempt::FallbackSetup;
            }

            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            {
                std::ostringstream msg;
                msg << "tuning-cache: icache flush enabled, " << timing.flush_us
                    << " us per launch";
                log_info(__func__, msg.str());
            }
        }

        // The candidate being measured: one kernel set per rotation block. Only
        // the buffer pointers differ, so the problem description built by
        // isSolutionSupported is shared; solve() bakes the pointers from inputs
        // into the invocation, which is why each block needs its own set rather
        // than one set relaunched.
        std::vector<std::vector<TensileLite::KernelInvocation>> perBlock;
        size_t                                                  required     = 0;
        bool                                                    launchFailed = false;

        std::vector<double> measuredUs(candidates.size(), -1.0);
        std::vector<size_t> requiredBytes(candidates.size(), 0);
        size_t              measured  = 0;
        size_t              attempted = 0;

        auto discardCandidate = [&] {
            static_cast<void>(hipStreamSynchronize(prob.stream));

            // Clear any sticky async error so it cannot be attributed to the
            // caller's real launch further down.
            if(!callerErrorPending)
                static_cast<void>(hipGetLastError());
        };

        // Opened as a candidate's timed phase starts and closed by recordMeasurement.
        // One still open later could not be timed, and the search passed it over
        // without recording it.
        bool timedPhaseOpen      = false;
        auto discardUntimedPhase = [&] {
            if(timedPhaseOpen)
            {
                timedPhaseOpen = false;
                discardCandidate();
            }
        };

        auto prepare = [&](size_t c) -> bool {
            discardUntimedPhase();
            attempted++;
            perBlock.clear();
            required     = 0;
            launchFailed = false;

            const auto& solution = candidates[c];
            try
            {
                static_cast<void>(resetSynchronizer());

                rocblaslt_matmul_algo algo{};
                rocblaslt::algo::setSolution(algo, solution->index, storedUidOf(*solution));
                rocblaslt::algo::setMaxWorkspaceBytes(algo, prob.workspaceSize);

                // Inside the guard, not before it. isSolutionSupported resolves
                // and predicate-checks the candidate, and a lazily materialised
                // library can throw while doing so. Checking outside meant one
                // bad candidate aborted the whole search rather than being
                // skipped, which on the default exhaustive path threw away
                // every remaining candidate for that shape.
                if(rocblaslt_status_success
                       == isSolutionSupported(handle, scratchProb, gemmData, &algo, &required)
                   && required <= prob.workspaceSize)
                {
                    rocblaslt::prepareCandidateXcc(data->problem, *solution, *hardware);
                    perBlock.reserve(blocks);
                    for(size_t b = 0; b < blocks; b++)
                    {
                        RocblasltContractionProblem blockProb = scratchProb;
                        blockProb.D = bytes + layout.offsetD + b * layout.strideD;
                        if(layout.bytesE)
                            blockProb.E = bytes + layout.offsetE + b * layout.strideE;
                        if(layout.bytesBias)
                            blockProb.bias = bytes + layout.offsetBias + b * layout.strideBias;
                        if(inPlace)
                            blockProb.C = blockProb.D;
                        if(blocks > 1)
                        {
                            blockProb.A = bytes + layout.offsetA + b * layout.strideA;
                            blockProb.B = bytes + layout.offsetB + b * layout.strideB;
                            if(!inPlace && layout.bytesC != 0)
                                blockProb.C = bytes + layout.offsetC + b * layout.strideC;
                            if(layout.bytesBiasIn)
                                blockProb.bias
                                    = bytes + layout.offsetBiasIn + b * layout.strideBiasIn;
                            if(layout.bytesScaleA)
                                blockProb.scaleA
                                    = bytes + layout.offsetScaleA + b * layout.strideScaleA;
                            if(layout.bytesScaleB)
                                blockProb.scaleB
                                    = bytes + layout.offsetScaleB + b * layout.strideScaleB;
                            if(layout.bytesScaleAlphaVec)
                                blockProb.scaleAlphaVec = bytes + layout.offsetScaleAlphaVec
                                                          + b * layout.strideScaleAlphaVec;
                        }

                        auto inputs = GetTensileInputs(blockProb);
                        perBlock.push_back(solution->solve(data->problem, inputs, *hardware));
                    }
                    return true;
                }
            }
            catch(...)
            {
                // solve() can throw. One bad candidate must not fail the call.
            }
            discardCandidate();
            return false;
        };

        // Launch i of a phase uses block i, as hipblaslt-bench's launches do.
        auto launchBlock = [&](int64_t i) {
            if(!launchFailed
               && adapter->launchKernels(
                      perBlock[static_cast<size_t>(i) % perBlock.size()], stream, nullptr, nullptr)
                      != hipSuccess)
                launchFailed = true;
        };

        auto recordMeasurement = [&](size_t c, hipblaslt_bench::TimingResult& result) -> bool {
            timedPhaseOpen = false;
            if(launchFailed)
            {
                discardCandidate();
                return false;
            }

            measured++;
            measuredUs[c]    = result.median_us;
            requiredBytes[c] = required;

            if(measured == 1 && tuningFailureInjected(TuningFailureStage::MidSearch))
                throw std::runtime_error("tuning failure injected for a test");
            return true;
        };

        // Time-based rather than every N candidates: a heartbeat tied to the
        // candidate count fires hundreds of times on a shape whose kernels are
        // quick and barely at all on one whose kernels are slow. Checked between
        // candidates, so a single very long candidate can delay it.
        const bool   wantProgress = (get_logger_layer_mode() & rocblaslt_layer_mode_log_info) != 0;
        const double progressEveryUs = 10.0 * 1000.0 * 1000.0;
        double       nextProgressUs  = progressEveryUs;

        auto shouldStop = [&] {
            if(outOfBudget()
               || (measured > 0 && tuningFailureInjected(TuningFailureStage::TruncateAfterFirst)))
                return true;

            if(wantProgress && elapsedUs() >= nextProgressUs)
            {
                std::ostringstream msg;
                msg << "tuning-cache: progress attempted=" << attempted << " measured=" << measured
                    << " total=" << candidates.size()
                    << " elapsed=" << static_cast<long long>(elapsedUs() / 1.0e6) << "s";
                log_info(__func__, msg.str());

                // Advanced past now rather than by one interval, so a long gap
                // does not queue up a burst of catch-up lines.
                while(nextProgressUs <= elapsedUs())
                    nextProgressUs += progressEveryUs;
            }
            return false;
        };

        // One pass, every candidate measured the same way. There is no cheap
        // ranking round to drop a candidate before it has been measured
        // properly, which is what a shortlist did: on a large shape the eventual
        // winner screened 396th of 1025 and never reached the decision round.
        const auto found = hipblaslt_bench::search_candidates(
            candidates.size(),
            search,
            timing,
            events.start,
            events.stop,
            stream,
            hipblaslt_bench::search_callbacks()
                .prepare(prepare)
                .cold([&](size_t, int32_t i) { launchBlock(i); })
                .launch([&](size_t, int64_t i) { launchBlock(i); })
                .measuring([&](size_t) { timedPhaseOpen = true; })
                .measured(recordMeasurement)
                .should_stop(shouldStop));
        discardUntimedPhase();

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
        {
            std::ostringstream msg;
            msg << "tuning-cache: measured attempted=" << attempted << " measured=" << measured
                << " total=" << candidates.size()
                << " elapsed_ms=" << static_cast<long long>(elapsedUs() / 1000.0);
            log_info(__func__, msg.str());
        }

        // Nothing measured leaves nothing to record, whichever way the search
        // ended. A budget that expires before the first candidate is timed is
        // the common way to reach this with the search stopped.
        //
        // A stopped search whose baseline was not measured is treated the same
        // way. Its best candidate was compared against nothing the caller would
        // otherwise run, so recording it could make the shape slower.
        bool baselineMeasured = false;
        for(size_t c = 0; c < candidates.size(); c++)
            if(candidates[c]->index == baselineIndex && measuredUs[c] >= 0.0)
                baselineMeasured = true;

        if(found.best >= candidates.size() || (found.stopped && !baselineMeasured))
        {
            if(found.stopped)
            {
                TensileLite::TuningCounters::instance().skipped++;
                return TuningAttempt::SkippedBudget;
            }
            return TuningAttempt::FallbackNoWinner;
        }

        // Clamped because a kernel faster than the flush's own jitter can read at
        // or below zero, and a row records a positive time.
        auto recordedUs = [](double us) { return std::max(1e-3, us); };

        for(size_t c = 0; c < candidates.size(); c++)
            if(candidates[c]->index == baselineIndex && measuredUs[c] >= 0.0)
                winnerOut.baselineTimeUs = recordedUs(measuredUs[c]);

        const auto& winner               = candidates[found.best];
        winnerOut.solutionIndex          = winner->index;
        winnerOut.solutionUid = rocblaslt::recordedSolutionUid(winner->index, winner->solutionUid);
        winnerOut.requiredWorkspaceBytes = requiredBytes[found.best];
        winnerOut.winnerTimeUs           = recordedUs(measuredUs[found.best]);
        winnerOut.baselineIndex          = baselineIndex;

        // From the measured object, which candidate resolution above guarantees
        // is the one getSolutionByIndex returns for this index, so the name
        // written here is the name replay will compare against via
        // getKernelNameFromAlgoIndex.
        winnerOut.kernelName = winner->kernelName;

        // This records an entry even when the winner is the default pick: it
        // says the shape was measured, so tune mode does not benchmark it again
        // on every process start.
        winnerIndexOut = winner->index;

        // Recorded on every row, so a later run can tell whether it could get
        // any further than this one: the ceiling rounded down to milliseconds,
        // zero meaning unlimited, and the search as configured for this caller.
        winnerOut.budgetMs = static_cast<int64_t>(budgetUs / 1000.0);
        winnerOut.search   = TuningPolicy::search(prob.workspaceSize);

        // A search the budget stopped keeps its winner, marked incomplete: the
        // baseline was measured, so the best of the prefix is no slower than
        // what this call runs untuned, and the flag makes tune mode revisit the
        // shape in a later run whose budget can finish the search.
        if(found.stopped)
        {
            winnerOut.complete = false;
            return TuningAttempt::TunedPartial;
        }
        return TuningAttempt::Tuned;
    }
} // namespace

size_t tuningTensorSpanForTest(size_t elementSize,
                               size_t rows,
                               size_t cols,
                               size_t colStride,
                               size_t batchCount,
                               size_t batchStride,
                               bool*  expanded)
{
    return tensorSpanBytes(elementSize, rows, cols, colStride, batchCount, batchStride, expanded);
}

size_t tuningScratchPlanForTest(const RocblasltContractionProblem& prob,
                                size_t                             rotatingBytes,
                                size_t                             cap,
                                int32_t                            coldIters,
                                int32_t                            hotIters,
                                uint64_t*                          values,
                                size_t                             count)
{
    const ScratchLayout layout  = planScratch(prob, rotatingBytes, cap, coldIters, hotIters);
    const uint64_t      known[] = {layout.usable,
                                   layout.blockCount,
                                   layout.total,
                                   layout.bytesA,
                                   layout.bytesB,
                                   layout.bytesC,
                                   layout.bytesD,
                                   layout.bytesInPlaceC,
                                   layout.bytesE,
                                   layout.bytesBias,
                                   layout.bytesBiasIn,
                                   layout.copyBiasIn,
                                   layout.bytesScaleA,
                                   layout.bytesScaleB,
                                   layout.bytesScaleAlphaVec};
    for(size_t i = 0; i < count && i < std::size(known); i++)
        values[i] = known[i];
    return std::size(known);
}

size_t tuningCandidatesForTest(const RocblasltContractionProblem& prob,
                               rocblaslt_handle                   handle,
                               std::shared_ptr<void>              gemmData,
                               int*                               indexes,
                               size_t                             count)
{
    const auto found = tuningCandidates(prob, handle, gemmData);
    if(!found)
        return 0;
    for(size_t i = 0; i < count && i < found->size(); i++)
        indexes[i] = (*found)[i];
    return found->size();
}

namespace rocblaslt
{
    namespace
    {
        // The tuner's per-event lines, at info level. Called under the tuner's
        // lock from inside a matmul, so a logging failure is swallowed.
        void traceOnlineTuner(const char* func, const std::string& message)
        {
            try
            {
                log_info(func, message);
            }
            catch(...)
            {
            }
        }
    }

    // Here, next to the mode singleton and the secure environment accessor.
    OnlineTunerConfig onlineTunerConfig()
    {
        const auto& tuning = TensileLite::TuningModeSingleton::getInstance();

        OnlineTunerConfig config;
        config.enabled
            = tuning.mode() == TensileLite::TuningMode::Online && !tuning.cachePath().empty();

        config.topK        = TuningPolicy::onlineCandidateCap();
        config.repeats     = TuningPolicy::onlineHotIterations();
        config.coldCalls   = TuningPolicy::onlineColdIterations();
        config.livePairCap = TuningPolicy::onlineLivePairCap();

        config.minImprovementPct = TuningPolicy::onlineMinImprovementPercent();
        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            config.trace = traceOnlineTuner;

        config.livePairCapReached = TensileLite::noteOnlineEventPairCap;

        // The startup line still names online as the mode, so say it is off.
        if(config.enabled && config.topK < 2)
            log_tuning_lifecycle(__func__,
                                 "online-off max-candidates=" + std::to_string(config.topK)
                                     + "; online tuning needs at least 2");

#ifdef _WIN32
        // HIP's Windows (PAL) backend doesn't time event pairs correctly: later launches
        // overwrite a record's timestamp, so a pair can't time a launch. Online is off
        // on Windows for now.
        if(config.enabled)
        {
            log_tuning_lifecycle(__func__,
                                 "online-off platform=windows; HIP event timing does not "
                                 "measure launches there");
            config.enabled = false;
        }
#endif

        return config;
    }
} // namespace rocblaslt

#ifndef HIPBLASLT_USE_ROCROLLER
// useRocRoller() for the object API. False when the object holds no
// RocblasltContractionProblem.
static bool gemmDataUsesRocRoller(rocblaslt_handle                        handle,
                                  const std::shared_ptr<TensileDataGemm>& data)
{
    return data && data->rocProblem && useRocRoller(handle, data->rocProblem->get());
}

bool rocblaslt_routed_to_rocroller(rocblaslt_handle handle, const std::shared_ptr<void>& gemmData)
{
    return gemmDataUsesRocRoller(handle, std::static_pointer_cast<TensileDataGemm>(gemmData));
}
#endif

#ifndef HIPBLASLT_USE_ROCROLLER
namespace
{
    size_t rocRollerHostScalarBytes(hipDataType type)
    {
        switch(type)
        {
        case HIP_R_16F:
            return sizeof(hipblasLtHalf);
        case HIP_R_32F:
            return sizeof(float);
        case HIP_R_64F:
            return sizeof(double);
        case HIP_R_32I:
            return sizeof(int32_t);
        case HIP_C_32F:
            return sizeof(hipblaslt_complex_float);
        case HIP_C_64F:
            return sizeof(hipblaslt_complex_double);
        default:
            return sizeof(float);
        }
    }
}

static void storeSelectionProblem(TensileDataGemm& data, const RocblasltContractionProblem& problem)
{
    data.rocProblem
        = selectionProblemKeptFor(problem,
                                  rocRollerHostScalarBytes(alphaBetaScalarType(
                                      problem.scale_type, problem.compute_type, problem.a_type)));
}
#endif

static bool isCheckedInRocRollerSolution(TensileLite::ContractionSolution const& solution)
{
    // unroll > 0 marks rocRoller: getCustomKernelConfig refuses unroll on any other origin.
    return !solution.customKernel.generated && !solution.customKernel.name.empty()
           && solution.customKernel.unroll > 0;
}

static rocblaslt_status
    requireCheckedInRocRollerSolution(const char*                              caller,
                                      TensileLite::ContractionSolution const& solution)
{
    if(isCheckedInRocRollerSolution(solution))
        return rocblaslt_status_success;
    if(!solution.customKernel.generated && !solution.customKernel.name.empty()
       && solution.customKernel.unroll <= 0)
    {
        log_error(caller,
                  "a GEMM routed to rocRoller was given an algorithm that declares no unroll");
        return rocblaslt_status_invalid_value;
    }
    log_error(caller,
              "a GEMM routed to rocRoller was given an algorithm that is not a rocRoller kernel");
    return rocblaslt_status_invalid_value;
}

static bool readsStreamKFlags(const TensileLite::ContractionSolution& solution)
{
    // A handwritten rocRoller Stream-K custom kernel has sizeMapping.isStreamK()
    // == false. Its Stream-K flags live on customKernel: one int per workgroup,
    // zeroed before and after each launch, private to the stream. The GSU
    // region is shared across streams.
    // Same predicate as ContractionSolution::usesRocRollerStreamK and the
    // client synchronizer scan: grid, workspace type, or any RR_SK kernarg.
    if(solution.usesRocRollerStreamK())
        return true;

    // A K-split custom kernel (TilesKPartials) keeps its arrival counters in its
    // Synchronizer and leaves them at zero; in the stream's block, two streams
    // sharing a handle never meet in them. Its predicates bound m so the
    // counters fit the whole block.
    static_assert(_rocblaslt_handle::c_syncSkStreamBlockElements == 32768,
                  "the TilesKPartials kernels' predicates assume a 32,768-int block");
    if(solution.customKernel.workspaceType == TensileLite::CustomWorkspaceType::TilesKPartials)
        return true;

    // Amax uses Synchronizer for its counter, so retain its GSU region.
    return solution.sizeMapping.isStreamK() && solution.sizeMapping.streamKAtomic == 0
           && !solution.problemType.outputAmaxD;
}

// Stream-K needs one flag per workgroup; GSU reduction needs a much larger
// region. Reuse the existing input pointer: adding a ContractionInputs field
// would change a layout also exported by other libraries embedding TensileLite.
// Direct dispatch already has both regions. Inputs may outlive the solution
// that selected them, so the caller must assign the result on every solve.
static void* synchronizerForSolution(const TensileLite::ContractionSolution& solution,
                                     void*                                   streamKRegion,
                                     void*                                   gsuRegion)
{
    if(readsStreamKFlags(solution) && streamKRegion != nullptr)
        return streamKRegion;
    return gsuRegion;
}

// The object API learns its stream at initialize(). Bind one input or a
// contiguous group before solve() embeds these pointers in kernel arguments.
static rocblaslt_status bindSynchronizers(rocblaslt_handle                        handle,
                                          const TensileLite::ContractionSolution& solution,
                                          hipStream_t                             stream,
                                          TensileLite::ContractionInputs*         inputs,
                                          size_t                                  count = 1)
{
    const bool readsFlags = readsStreamKFlags(solution);
    // Reject before changing bindings: problems in one launch must never
    // wrap onto another problem's flags.
    if(readsFlags && count > _rocblaslt_handle::c_syncSkSlotsPerStream)
        return rocblaslt_status_invalid_value;

    for(size_t i = 0; i < count; ++i)
    {
        void* region = nullptr;
        if(readsFlags)
        {
            auto status = handle->streamKFlagsForStream(stream, i, &region);
            if(status != rocblaslt_status_success)
                return status;
        }
        // Always replace the old binding, including when Stream-K storage
        // is unavailable or the newly selected solution does not read flags.
        if(region == nullptr)
            region = handle->gsuFlagsForProblem(i);
        inputs[i].Synchronizer = region;
    }
    return rocblaslt_status_success;
}

namespace
{
    thread_local int      t_lastLaunchedIndex = -1;
    thread_local uint64_t t_lastReselectedUid = 0;
} // namespace

int tuningLastLaunchedIndexForTest()
{
    const int index     = t_lastLaunchedIndex;
    t_lastLaunchedIndex = -1;
    return index;
}

uint64_t adaptiveLastReselectedUidForTest()
{
    const uint64_t uid  = t_lastReselectedUid;
    t_lastReselectedUid = 0;
    return uid;
}

void tuningInjectFailureForTest(int stage)
{
    g_injectedTuningFailure.store(stage, std::memory_order_relaxed);
}

size_t adaptiveReselectionCount(std::shared_ptr<void> gemmData)
{
    auto data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    return data ? data->adaptiveReselections.size() : 0;
}

namespace
{
    // The heuristic's pick at the launch hint, ranked with the query's
    // workspace limit, if it fits the caller's workspace there; otherwise the
    // tagged solution, at the launch hint if it fits there, else at the query
    // hint.
    AdaptiveReselection chooseForLaunchHint(
        rocblaslt_handle                                                               handle,
        const RocblasltContractionProblem&                                             prob,
        std::shared_ptr<void>                                                          gemmData,
        const TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>& library,
        const TensileLite::Hardware&                                                   hardware,
        AdaptiveReselectionKey                                                         key)
    {
        auto data = std::static_pointer_cast<TensileDataGemm>(gemmData);

        // getBestRawSolutions takes its workspace limit from the problem and
        // rewrites data->problem, restored after.
        RocblasltContractionProblem rankProblem = prob;
        rankProblem.workspaceSize               = key.rankWorkspace;

        auto picked   = getBestRawSolutions(rankProblem, handle, gemmData, 1, 0);
        data->problem = key.launchProblem;

        // Fits the caller's workspace at the launch hint and, under uniform
        // summation order, keeps that order there.
        auto fits = [&](const std::shared_ptr<TensileLite::ContractionSolution>& s) {
            return s && s->requiredWorkspaceSize(data->problem, hardware) <= prob.workspaceSize
                   && s->uniformSummationOrderSupported(data->problem, hardware);
        };

        AdaptiveReselection choice;
        const bool          pickFits = !picked.empty() && fits(picked[0]);
        if(pickFits)
        {
            choice.solution    = picked[0]->index;
            choice.solutionUid = storedUidOf(*picked[0]);
        }
        else
        {
            choice.solution = key.taggedSolution;
            choice.atQueryHint
                = !fits(library.getSolutionByIndex(data->problem, hardware, key.taggedSolution));
        }

        if(rocblaslt_adaptive_sm_config().log)
        {
            const char* noFit = "";
            if(!pickFits)
                noFit = choice.atQueryHint ? " (no fit, query hint)" : " (no fit)";
            std::ostringstream msg;
            msg << "reselect m=" << prob.m << " n=" << prob.n << " k=" << prob.k
                << " hint=" << key.queryHint << "->" << prob.adaptive_launch->hint
                << " solution=" << key.taggedSolution << "->" << choice.solution
                << " workspace=" << prob.workspaceSize << noFit;
            rocblaslt_adaptive_sm_log(msg.str());
        }

        choice.key = std::move(key);
        return choice;
    }

    // Swaps a heuristic algo tagged with the hint it was ranked under
    // (rocblaslt::adaptive_sm::tagAlgo) for the solution the heuristic picks
    // at the adaptive launch's hint, when the two hints differ. Memoised per
    // TensileDataGemm. Returns the algo to launch: `algo`, or `reselectedAlgo`
    // holding the swapped solution. `atQueryHint` is the hint the launch must
    // run at instead of its own, or -1 for none.
    const rocblaslt_matmul_algo* reselectForAdaptiveHint(
        rocblaslt_handle                                                               handle,
        const rocblaslt_matmul_algo*                                                   algo,
        const RocblasltContractionProblem&                                             prob,
        std::shared_ptr<void>                                                          gemmData,
        const TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>& library,
        const TensileLite::Hardware&                                                   hardware,
        rocblaslt_matmul_algo& reselectedAlgo,
        int*                   atQueryHint)
    {
        *atQueryHint = -1;

        const auto* launch    = prob.adaptive_launch;
        uint32_t    queryHint = 0;
        if(!launch || !rocblaslt::adaptive_sm::algoTag(algo->data, &queryHint)
           || queryHint == launch->hint)
            return algo;

        auto data = std::static_pointer_cast<TensileDataGemm>(gemmData);
        // Ranked with the workspace limit the query used, which hipblasLtMatmul
        // clamps the caller's workspace to.
        AdaptiveReselectionKey key{data->problem,
                                   rocblaslt::algo::buildIndex(*algo),
                                   queryHint,
                                   rocblaslt::algo::maxWorkspaceBytes(*algo),
                                   data->mxScaleNeed};

        const AdaptiveReselection* choice = data->adaptiveReselections.find(key);
        if(!choice)
            choice = &data->adaptiveReselections.insert(
                chooseForLaunchHint(handle, prob, gemmData, library, hardware, std::move(key)));

        // Neither the heuristic's pick nor the tagged solution fits at the
        // launch hint, so the tagged solution runs at the hint it was queried
        // under: the only launch whose hint is not its Launch's.
        if(choice->atQueryHint)
        {
            *atQueryHint = int(queryHint);
            data->problem.setParams().setSmCountTarget(*atQueryHint);
        }
        if(choice->solution == choice->key.taggedSolution)
            return algo;
        // setSolution, not a write of bytes 0-3: the copy would otherwise keep
        // the UID of the solution the caller's algo named, while running another.
        reselectedAlgo = *algo;
        rocblaslt::algo::setSolution(reselectedAlgo, choice->solution, choice->solutionUid);
        t_lastReselectedUid = rocblaslt::algo::uid(reselectedAlgo);
        return &reselectedAlgo;
    }
} // namespace

/******************************************************************************
 * runContractionProblem calls Tensile to run a contraction problem described *
 * by RocblasltContractionProblem *
 ******************************************************************************/
rocblaslt_status runContractionProblem(rocblaslt_handle                   handle,
                                       const rocblaslt_matmul_algo*       algo,
                                       const RocblasltContractionProblem& prob,
                                       std::shared_ptr<void>              gemmData)
{
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
#ifdef HIPBLASLT_USE_ROCROLLER
        if(useRocRoller(handle, prob))
        {
            // rocRoller loads its kernels itself, not through the adapter that
            // loads the copies, so every launch would run from one address and
            // the time would not be of a cold instruction cache.
            if(codeObjectRotationCopies() > 0)
            {
                log_error(__func__,
                          "HIPBLASLT_ICACHE_ROTATE_COPIES does not apply to a GEMM that runs "
                          "on the rocRoller backend; unset it, or set "
                          "HIPBLASLT_USE_ROCROLLER=0 to run the GEMM on TensileLite");
                return rocblaslt_status_not_implemented;
            }
            return runRocRollerContractionProblem(handle, algo, prob);
        }
#endif
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;

        auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

        if(!library)
        {
            return rocblaslt_status_invalid_pointer;
        }

#ifndef HIPBLASLT_USE_ROCROLLER
        // A rocRoller-routed problem is served by the checked-in walk. The
        // Tensile override file, cache replay, adaptive re-rank and tune mode
        // would replace that pick with a Tensile-ranked kernel.
        const bool routedToRocRoller = useRocRoller(handle, prob);
#else
        const bool routedToRocRoller = false;
#endif

        std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
        rocblaslt_matmul_heuristic_result heuristicResult;

        if(prob.trans_a == HIPBLAS_OP_C)
            data->problem.setAOps({TensileLite::TensorOp::ComplexConjugate()});
        if(prob.trans_b == HIPBLAS_OP_C)
            data->problem.setBOps({TensileLite::TensorOp::ComplexConjugate()});

        // Noted before algo is filled in below. An explicit algo launches as
        // given, whatever the cache holds, though in tune mode its call can
        // still tune the shape.
        const bool callerSuppliedAlgo = (algo != nullptr);

        const auto& tuning = TensileLite::TuningModeSingleton::getInstance();
        const bool  keyed  = tuning.reads() && tuningCacheKeyable(prob);
        // Not writes(): online writes the file too but never searches here.
        // A rocRoller-off pick is the checked-in kernel, so it does not search
        // the Tensile cache.
        const bool tunes = !routedToRocRoller && keyed
                           && tuning.mode() == TensileLite::TuningMode::Tune
                           && !streamIsCapturing(prob.stream) && !isFusedAllToAll(prob);

        // A mode set without a path is otherwise reported by the heuristic
        // query, which a matmul-only caller never makes.
        if(tuning.mode() != TensileLite::TuningMode::Off && tuning.cachePath().empty())
            TensileLite::announceTuningModeOnce(TensileLite::TuningLoadStatus::NoPath);

        // Built by whichever of replay and the tuner needs it first.
        std::optional<TensileLite::ProblemOverride> tuningKey;

        // An error the thread already had is the caller's and stays: the
        // handlers below clear the last error only when there was none.
        const bool callerErrorPending = hipPeekAtLastError() != hipSuccess;

        if(!callerSuppliedAlgo && keyed && !routedToRocRoller)
        {
            // Cache replay for a call that passed no algo. hipblasLtMatmul
            // accepts algo == nullptr and then runs getBestSolutions below
            // without ever entering hipblasLtMatmulAlgoGetHeuristic, so without
            // this such a call would never be served from the cache.
            try
            {
                // A matmul-only caller never reaches the heuristic entry
                // point, which is the only other place that loads the file.
                TensileLite::loadTuningFileForReplay(tuning.cachePath());
                tuningKey = RocblasltContractionProblem2ProblemOverride(prob, handle->device);

                // A miss that may go on to tune is counted by the tuner, by
                // what the call finds once it can tune.
                if(tuning_cache_replay(
                       handle, *tuningKey, prob, gemmData, &heuristicResult.algo, !tunes)
                   >= 0)
                    algo = &heuristicResult.algo;
            }
            catch(...)
            {
                // The cache is an optimisation: a lookup that throws leaves the
                // call on default selection rather than failing it.
                if(!callerErrorPending)
                    static_cast<void>(hipGetLastError());
                algo = nullptr;
            }
        }
        const bool replayed = !callerSuppliedAlgo && algo != nullptr;

        if(algo == nullptr)
        {
            int  returnAlgoCount = 0;
            bool layoutRuledOut  = false;
            status               = getBestSolutions(prob,
                                      handle,
                                      gemmData,
                                      1,
                                      &heuristicResult,
                                      &returnAlgoCount,
                                      prob.workspaceSize,
                                      SolutionLookup::PerDispatch,
                                      tuningKey ? &*tuningKey : nullptr,
                                      &layoutRuledOut);
            // Both builds. An ON rocRoller problem already returned at the JIT
            // call above. A failed lookup here reports that status instead of
            // falling through to "no algorithm".
            if(status != rocblaslt_status_success)
                return status;
            // As hipblasLtMatmulAlgoGetHeuristic does, so a problem the heuristic finds an
            // algorithm for also runs with a null algo. A lookup that returns an error adds
            // nothing, and the call then reports no algorithm. A library shard that fails to
            // load throws instead, and the handler at the end of this function reports an
            // internal error.
            // A routed walk already returned every kernel it will serve. The
            // size-independent top-up would rank the same tiles again and add none.
            if(returnAlgoCount == 0 && !layoutRuledOut && !routedToRocRoller)
            {
                RocblasltContractionProblem probe = prob;
                static_cast<void>(topUpWithSizeIndependentSolutions(
                    handle, probe, gemmData, &heuristicResult, &returnAlgoCount, 1, prob.workspaceSize));
            }
            if(returnAlgoCount == 0)
            {
                log_error(__func__,
                          "no algorithm supports this problem: arch",
                          deviceProp ? deviceProp->gcnArchName : "unknown",
                          "m",
                          prob.m,
                          "n",
                          prob.n,
                          "k",
                          prob.k,
                          "batch_count",
                          prob.batch_count,
                          "trans_a",
                          hipblasOperation_to_string(prob.trans_a),
                          "trans_b",
                          hipblasOperation_to_string(prob.trans_b),
                          "lda",
                          prob.col_stride_a,
                          "ldb",
                          prob.col_stride_b,
                          "ldc",
                          prob.col_stride_c,
                          "ldd",
                          prob.col_stride_d,
                          "stride_a",
                          prob.batch_stride_a,
                          "stride_b",
                          prob.batch_stride_b,
                          "stride_c",
                          prob.batch_stride_c,
                          "stride_d",
                          prob.batch_stride_d,
                          "type_a",
                          hip_datatype_to_string(prob.a_type),
                          "type_b",
                          hip_datatype_to_string(prob.b_type),
                          "type_c",
                          hip_datatype_to_string(prob.c_type),
                          "type_d",
                          hip_datatype_to_string(prob.d_type),
                          "compute_type",
                          rocblaslt_compute_type_string(prob.compute_type),
                          "epilogue",
                          rocblaslt_epilogue_to_string(prob.epilogue),
                          "scale_a",
                          rocblaslt_scaling_format_to_string(prob.scaleAType),
                          "scale_b",
                          rocblaslt_scaling_format_to_string(prob.scaleBType),
                          "swizzle_a",
                          prob.swizzleA,
                          "swizzle_b",
                          prob.swizzleB,
                          "workspace_size",
                          prob.workspaceSize);
                return rocblaslt_status_not_supported;
            }
            algo = &heuristicResult.algo;
        }
        updateTensileData(prob, *data);

        // The solution at the index looked up last, so an index that re-selection
        // and tuning leave alone is looked up once. knownOwner holds it only
        // when the library does not keep it for its lifetime.
        int                                               knownIndex = -1;
        TensileLite::ContractionSolution const*           known      = nullptr;
        std::shared_ptr<TensileLite::ContractionSolution> knownOwner;
        auto                                              solutionAt = [&](int index) {
            if(!known || index != knownIndex)
            {
                knownOwner.reset();
                known = library->getSolutionByIndexForCall(
                    data->problem, *hardware, index, knownOwner);
                knownIndex = index;
            }
            return known;
        };

        // Before re-selection, tuning or logging act on it. The index they settle
        // on is checked again below, before the launch state is written.
        if(data->mxScaleNeed != rocblaslt_mx_scale_need::Any)
        {
            if(auto chosen = solutionAt(rocblaslt::algo::buildIndex(*algo)))
            {
                if(auto st = checkMxScaleLayout(__func__, data->mxScaleNeed, *chosen);
                   st != rocblaslt_status_success)
                    return st;
            }
        }

#ifndef HIPBLASLT_USE_ROCROLLER
        // A routed problem runs a rocRoller kernel or nothing. A Tensile index
        // would launch a different kernel.
        if(routedToRocRoller)
        {
            auto chosen = solutionAt(rocblaslt::algo::buildIndex(*algo));
            if(!chosen)
            {
                log_error(__func__, "No solution for a routed rocRoller GEMM");
                return rocblaslt_status_invalid_value;
            }
            if(auto st = requireCheckedInRocRollerSolution(__func__, *chosen);
               st != rocblaslt_status_success)
                return st;
        }
#endif

        // A re-selected solution runs through a copy of the caller's algo with
        // its index replaced; the caller's algo stays as queried.
        rocblaslt_matmul_algo reselectedAlgo;
        int                   atQueryHint = -1;

        if(!routedToRocRoller)
            algo = reselectForAdaptiveHint(
                handle, algo, prob, gemmData, *library, *hardware, reselectedAlgo, &atQueryHint);

        // Get the values of static member variables flush and rotating size from UserClientArguments
        UserClientArguments ClientArguments;
        bool                flush              = ClientArguments.GetFlushValue();
        int32_t             rotatingBufferSize = ClientArguments.GetRotatingBufferSizeValue();
        int32_t             hotIterations      = ClientArguments.GetHotIterationsValue();
        int32_t             coldIterations     = ClientArguments.GetColdIterationsValue();

        const int  callerIndex   = rocblaslt::algo::buildIndex(*algo);
        const int* solutionIndex = &callerIndex;

        // Online tuning's measurement half, under the key replay looked up. A
        // replayed call has nothing to measure. Nothing here waits on the GPU.
        auto&      onlineTuner  = rocblaslt::OnlineTuner::getInstance();
        const bool onlineTuning = onlineTuner.enabled() && !callerSuppliedAlgo
                                  && onlineTunable(prob) && !replayed && tuningKey.has_value();

        if(onlineTuning)
            onlineTuner.harvestPending(*tuningKey);
        else if(onlineTuner.enabled())
        {
            if(callerSuppliedAlgo)
                TensileLite::noteOnlineScopeEvent(
                    TensileLite::OnlineScopeEvent::CallerSuppliedAlgo);
            else if(prob.adaptive_sm_count && tuningCacheKeyable(prob))
                TensileLite::noteOnlineScopeEvent(TensileLite::OnlineScopeEvent::AdaptiveSmCount);
        }

        // Tune mode: a shape no entry serves is benchmarked at its first matmul,
        // through either entry point, since a call that passes no algo never
        // enters hipblasLtMatmulAlgoGetHeuristic.
        //
        // The caller's algo is const. When the tuner picks the kernel, or finds
        // another thread's winner, only the index used for this launch changes,
        // and only for a caller that passed no algo.
        int  launchIndex = -1;
        int  tunedIndex  = -1;
        int  servedIndex = -1;
        bool benchmarked = false;

        // Set when an attempt begins, so the handler below can tell an exception
        // thrown while benchmarking from one thrown before the attempt started.
        // The clock is here with it because a call whose attempt threw has still
        // blocked for however long it ran.
        std::optional<TensileLite::ProblemOverride> attemptKey;
        std::chrono::steady_clock::time_point       attemptStart;

        // __func__ inside the lambda would name the lambda.
        const char* const funcName = __func__;

        // Turns an attempt into its one terminal line, for the normal path and
        // the exception handler alike.
        auto reportAttempt = [&](const TensileLite::ProblemOverride& key,
                                 TensileLite::TuningAttempt          result,
                                 double                              elapsedSeconds,
                                 int                                 winnerIndex,
                                 bool                                persisted) {
            if(!TensileLite::shouldLogTuningTerminal(key, result))
                return;

            std::ostringstream msg;
            if(result == TensileLite::TuningAttempt::Tuned
               || result == TensileLite::TuningAttempt::TunedPartial)
            {
                const bool partial = result == TensileLite::TuningAttempt::TunedPartial;

                msg << (partial ? "tuning-partial winner=" : "tuning-done winner=") << winnerIndex
                    << " elapsed=" << std::fixed << std::setprecision(1) << elapsedSeconds
                    << "s persisted=" << (persisted ? "yes" : "no");
                if(!persisted)
                    msg << " (could not write "
                        << TensileLite::TuningModeSingleton::getInstance().cachePath()
                        << "; the winner is used now but lost at exit)";

                // The entry is usable but not final: it beats default selection,
                // it is replayed, and a run with a higher ceiling replaces it.
                if(partial)
                    msg << "; the time budget stopped the search, so this is the best of the "
                           "candidates measured, not of all of them. Raise or unset "
                           "HIPBLASLT_TUNING_BUDGET_MS_PER_SHAPE to finish it";
            }
            else
            {
                msg << (TensileLite::tuningAttemptIsSkip(result) ? "tuning-skipped "
                                                                 : "tuning-fallback ")
                    << TensileLite::tuningAttemptReason(result);

                // A decline made before anything is measured would always read
                // 0.0s. A budget stop or a benchmarker that threw partway is
                // where the time the call blocked is worth reporting.
                if(elapsedSeconds >= 0.05)
                    msg << "; elapsed=" << std::fixed << std::setprecision(1) << elapsedSeconds
                        << "s";

                msg << "; using default selection";
            }

            log_tuning_lifecycle(funcName, msg.str());
        };

        try
        {
            if(tunes)
            {
                if(!tuningKey)
                {
                    // An explicit algo skipped replay. Without the file this
                    // call would tune every shape again on every process start.
                    TensileLite::loadTuningFileForReplay(tuning.cachePath());
                    tuningKey = RocblasltContractionProblem2ProblemOverride(prob, handle->device);
                }
                const TensileLite::ProblemOverride& key   = *tuningKey;
                TensileLite::OverrideMap&           cache = TensileLite::OverrideMap::getMap();

                // A shape this process has settled is neither searched nor
                // asked about again.
                const bool settled = TensileLite::tuningAlreadyAttempted(key);

                // "No usable entry", not "no entry": rows that failed name
                // validation after a rebuild stay in the map, and must not keep
                // their shape from being tuned again. Replay has already looked
                // for a call that passed no algo, and launches what it found; a
                // call with its own algo needs the answer only to decide whether
                // to tune.
                const int cachedIndex = replayed ? *solutionIndex
                                        : callerSuppliedAlgo && !settled
                                            ? tuning_cache_find_valid_entry(
                                                  handle, key, prob, gemmData, prob.workspaceSize)
                                            : -1;

                // Counted once, by whether this call launches a cached entry,
                // and only when the caller left the choice to the library. A
                // call that waits for the tuning lock is counted by what it
                // finds once it has it, before any search of its own; one that
                // replay served was counted there.
                auto countLookup = [&](bool servedFromCache) {
                    if(callerSuppliedAlgo || replayed)
                        return;
                    TensileLite::recordTuningLookup(key, servedFromCache);
                    auto& counters = TensileLite::TuningCounters::instance();
                    if(servedFromCache)
                        counters.hits++;
                    else
                        counters.misses++;
                };

                // A usable entry is not necessarily final. needsRetune says yes
                // for an entry the budget cut short when this run can get
                // further, and for a finished entry whose recorded search covered
                // less than this run would, such as a ranked prefix when this run
                // searches every kernel. The ceiling is rounded to milliseconds
                // the way the benchmarker records it, so the two compare on equal
                // terms.
                auto needsRetune = [&] {
                    const int64_t currentBudgetMs
                        = static_cast<int64_t>(TuningPolicy::perShapeBudgetUs() / 1000.0);
                    return cache.needsRetune(
                        key,
                        TuningPolicy::search(prob.workspaceSize),
                        currentBudgetMs,
                        [&](const auto& entry) {
                            return tuning_cache_entry_is_usable(
                                handle, key, entry, prob, gemmData, prob.workspaceSize);
                        });
                };

                bool searches = false;
                if(!settled)
                {
                    searches = cachedIndex < 0 || needsRetune();

                    // Settled at the shape's first matmul when its search is
                    // final for this run: asking reads the settings and checks
                    // every row, and a shape is searched at most once per
                    // process in any case.
                    if(!searches)
                        TensileLite::recordTuningAttempt(key);
                }

                if(searches)
                {
                    // Waits rather than skipping: every shape tune mode meets is
                    // tuned whatever the thread timing, and the shared scratch
                    // keeps one writer.
                    std::unique_lock<std::mutex> guard(tuningLock());

                    // Re-read under the lock. A thread that waited while another
                    // tuned this shape launches that winner instead of repeating
                    // the search.
                    const int lockedIndex = tuning_cache_find_valid_entry(
                        handle, key, prob, gemmData, prob.workspaceSize);
                    if(!callerSuppliedAlgo && lockedIndex >= 0)
                        launchIndex = lockedIndex;
                    countLookup(lockedIndex >= 0);

                    if(!TensileLite::tuningAlreadyAttempted(key)
                       && (lockedIndex < 0 || needsRetune()))
                    {
                        TensileLite::TunedEntry winner;
                        benchmarked = true;

                        // What this call launches if tuning finds nothing
                        // faster: the caller's algo, else the cached entry, else
                        // default selection's pick.
                        const int untunedIndex = launchIndex >= 0 ? launchIndex : *solutionIndex;

                        // Started before the key is stored, so the handler's
                        // test for an attempt under way never sees the clock at
                        // its default.
                        attemptStart = std::chrono::steady_clock::now();
                        attemptKey   = key;

                        const TensileLite::TuningAttempt result
                            = benchmarkAndSelectWinner(handle,
                                                       prob,
                                                       key,
                                                       gemmData,
                                                       library,
                                                       hardware,
                                                       adapter,
                                                       untunedIndex,
                                                       winner,
                                                       tunedIndex);

                        const double elapsedSeconds
                            = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                            - attemptStart)
                                  .count();

                        bool persisted = false;

                        if(result == TensileLite::TuningAttempt::Tuned
                           || result == TensileLite::TuningAttempt::TunedPartial)
                        {
                            winner.schemaVersion = TensileLite::kCurrentTuningSchemaVersion;
                            winner.buildStamp    = TensileLite::currentBuildStamp();

                            // Added beside the rows already here rather than in
                            // their place, so this process holds what a later one
                            // reads back from the file, and find's order, finished
                            // searches first and the newest first within each,
                            // picks the same winner for both. A partial winner
                            // therefore leaves a usable completed row in use.
                            // Rows that failed validation stay too; replay and
                            // needsRetune both pass over them.
                            cache.addIfAbsent(key, winner);

                            // What this call launches is then what replay picks.
                            if(!callerSuppliedAlgo)
                                servedIndex = tuning_cache_find_valid_entry(
                                    handle, key, prob, gemmData, prob.workspaceSize);

                            persisted
                                = TensileLite::appendTunedEntry(tuning.cachePath(), key, prob, winner);

                            auto& counters = TensileLite::TuningCounters::instance();
                            if(persisted)
                                counters.tuned++;

                            // Served by a tuned kernel from here on, so the summary
                            // counts the shape as matched rather than as the
                            // fallback its first lookup recorded.
                            TensileLite::recordTuningLookup(key, true);

                            // Whether or not the append succeeded: the winner is
                            // in the in-memory cache, so the shape was tuned in
                            // this run either way. persisted= on the outcome line
                            // says whether the next run inherits it.
                            TensileLite::recordTuningWinner(key);

                            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                            {
                                std::ostringstream msg;
                                msg << "tuning-cache: winner " << tunedIndex << " at "
                                    << winner.winnerTimeUs << " us vs baseline "
                                    << winner.baselineIndex << " at " << winner.baselineTimeUs
                                    << " us [" << counters.summary() << "]";
                                log_info(__func__, msg.str());
                            }
                        }

                        // Latched for every outcome that spent the search. A
                        // shape is searched at most once per process, whatever
                        // settings later matmuls bring, and repeating a search
                        // that stopped or failed would stall the next matmul as
                        // long again for the same result, at the default log
                        // level silently, since a shape's start and failure are
                        // each reported once. A partial winner would measure the
                        // same prefix under the same ceiling. The declines made
                        // before tuning-start cost microseconds and are retried,
                        // so a transient condition can clear.
                        if(result == TensileLite::TuningAttempt::Tuned
                           || result == TensileLite::TuningAttempt::TunedPartial
                           || result == TensileLite::TuningAttempt::SkippedBudget
                           || result == TensileLite::TuningAttempt::FallbackSetup
                           || result == TensileLite::TuningAttempt::FallbackEnumeration
                           || result == TensileLite::TuningAttempt::FallbackNoWinner)
                            TensileLite::recordTuningAttempt(key);

                        reportAttempt(key, result, elapsedSeconds, tunedIndex, persisted);
                    }
                }
                else
                {
                    countLookup(cachedIndex >= 0);
                }
            }
        }
        catch(...)
        {
            // The cache and the tuner are optimisations, so a failure leaves the
            // call on default selection rather than failing it. Caught here
            // rather than by the function-level handler, because lazy library
            // loading, enumeration and solve() can all throw after the call's
            // own algo was chosen. benchmarked stays set, so data->problem is
            // restored below.
            if(!callerErrorPending)
                static_cast<void>(hipGetLastError());
            tunedIndex  = -1;
            servedIndex = -1;
            launchIndex = -1;

            // Only for an attempt that was announced: an exception from the
            // lookup or the file load never reached the benchmarker. An
            // announced one is latched like any other failure after tuning-start.
            if(attemptKey)
            {
                const double elapsedSeconds
                    = std::chrono::duration<double>(std::chrono::steady_clock::now() - attemptStart)
                          .count();

                TensileLite::recordTuningAttempt(*attemptKey);
                reportAttempt(*attemptKey,
                              TensileLite::TuningAttempt::FallbackException,
                              elapsedSeconds,
                              -1,
                              false);
            }
        }

        if(benchmarked)
        {
            // Whether or not a winner emerged. isSolutionSupported rewrites
            // data->problem from whatever it is handed, so after benchmarking it
            // describes the scratch problem, whose D and possibly C point
            // elsewhere. That also resets the hint a re-selection pinned.
            updateTensileData(prob, *data);
            if(atQueryHint >= 0)
                data->problem.setParams().setSmCountTarget(atQueryHint);
        }

        if(!callerSuppliedAlgo && tunedIndex >= 0)
            launchIndex = servedIndex >= 0 ? servedIndex : tunedIndex;
        if(launchIndex >= 0)
            solutionIndex = &launchIndex;

        if(data->mxScaleNeed != rocblaslt_mx_scale_need::Any)
        {
            if(auto chosen = solutionAt(*solutionIndex))
            {
                if(auto st = checkMxScaleLayout(__func__, data->mxScaleNeed, *chosen);
                   st != rocblaslt_status_success)
                    return st;
            }
        }

        data->algoIndex    = *solutionIndex;
        // A tuned or served index launches another solution than algo names.
        data->algoUid      = *solutionIndex == callerIndex ? rocblaslt::algo::uid(*algo) : 0;
        data->inputs       = GetTensileInputs(prob);

        // A Stream-K solution reads these flags as one int per workgroup, and
        // needs a region nobody else is touching; everything else reads them as
        // the GSU reduction area, which is far larger and stays shared. The two
        // never coincide in one kernel, so a single pointer serves both and the
        // choice is made here, where the solution is finally known.
        auto solution = solutionAt(*solutionIndex);
        if(solution)
            data->inputs.Synchronizer
                = synchronizerForSolution(*solution, prob.streamKFlags, prob.Synchronizer);

        if((get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
           || rocblaslt::Debug::Instance().printLogAsMarker()
           || rocblaslt::Debug::Instance().benchPrintCommand())
        {
            logBenchFromTensileDataGemm(
                data->problem,
                data->inputs,
                data->algoIndex,
                loggedSolutionUid(
                    *library, *hardware, handle->device, data->algoIndex, data->algoUid),
                flush,
                rotatingBufferSize,
                coldIterations,
                hotIterations,
                false);
        }

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_profile)
        {
            logProfileFromTensileDataGemm(
                data->problem,
                data->inputs,
                data->algoIndex,
                loggedSolutionUid(
                    *library, *hardware, handle->device, data->algoIndex, data->algoUid),
                flush,
                rotatingBufferSize,
                coldIterations,
                hotIterations,
                false);
        }

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_extended_profile)
        {
            // The tuner can launch an index other than algo's.
            // setSolution, so the copy does not keep the UID of algo's solution.
            auto loggedAlgo = *algo;
            rocblaslt::algo::setSolution(loggedAlgo, *solutionIndex, 0);
            std::string kernel_name   = getKernelNameFromAlgoIndex(handle, loggedAlgo);
            std::string Solution_name = getSolutionNameFromAlgoIndex(handle, loggedAlgo);

            const uint64_t loggedUid = loggedSolutionUid(
                *library, *hardware, handle->device, data->algoIndex, data->algoUid);
            logExtendedProfileFromTensileDataGemm(data->problem,
                                                  data->inputs,
                                                  data->algoIndex,
                                                  loggedUid,
                                                  kernel_name,
                                                  Solution_name,
                                                  flush,
                                                  rotatingBufferSize,
                                                  coldIterations,
                                                  hotIterations,
                                                  false);
        }

        if(!solution)
            return rocblaslt_status_not_implemented;
        if(auto st = checkGroupedGemmMatch(__func__, false, *solution);
           st != rocblaslt_status_success)
            return st;
        if(prob.workspaceSize < solution->requiredWorkspaceSize(data->problem, *hardware))
        {
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            {
                std::ostringstream msg;
                msg << "Input workspace size " << prob.workspaceSize
                    << " is less than the required workspace size ";
                msg << solution->requiredWorkspaceSize(data->problem, *hardware) << std::endl;
                log_info(__func__, msg.str());
            }
            return rocblaslt_status_invalid_value;
        }

        if(getenv("HIPBLASLT_BENCH_PERF") != nullptr)
        {
            auto autoGsuVal  = solution->calculateAutoGSU(data->problem, &(*hardware));
            auto Granularity = solution->computeGranularities(
                *hardware,
                data->problem.c().sizes()[0],
                data->problem.c().sizes()[1],
                data->problem.a().sizes()[data->problem.boundIndices()[0].a],
                data->problem.batchSize(0),
                autoGsuVal);

            hipblasltClientPerformanceArgs::totalGranularity = Granularity.totalGranularity;
            hipblasltClientPerformanceArgs::tilesPerCu       = Granularity.tilesPerCu;
            hipblasltClientPerformanceArgs::tile0Granularity
                = Granularity.tile0Granularity; // loss due to tile0
            hipblasltClientPerformanceArgs::tile1Granularity = Granularity.tile1Granularity;
            hipblasltClientPerformanceArgs::cuGranularity    = Granularity.cuGranularity;
            hipblasltClientPerformanceArgs::waveGranularity  = Granularity.waveGranularity;
            hipblasltClientPerformanceArgs::CUs              = Granularity.CUs;

            auto staticPerformanceModel = solution->staticPerformanceModel(
                data->problem.c().sizes()[0],
                data->problem.c().sizes()[1],
                data->problem.a().sizes()[data->problem.boundIndices()[0].a],
                data->problem.batchSize(0),
                Granularity.MT0,
                Granularity.MT1,
                Granularity.CUs,
                Granularity.totalGranularity,
                solution->sizeMapping.globalSplitU);

            hipblasltClientPerformanceArgs::memWriteBytesD
                = staticPerformanceModel.memWriteBytesD; //! Estimated memory writes D
            hipblasltClientPerformanceArgs::memReadBytes = staticPerformanceModel.memReadBytes;
        }

        if(!solution)
        {
            status = rocblaslt_status_not_implemented;
        }
        else
        {
            // cu-fallback detection
            bool isCUFallback = rocblaslt::prepareCandidateXcc(data->problem, *solution, *hardware);
            if(isCUFallback)
            {
                if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                {
                    std::ostringstream msg;
                    msg << "The solution is a cu-fallback for current HW. Use XCC=1 kernelArg."
                        << std::endl;
                    log_info(__func__, msg.str());
                }
            }

            if(callerSuppliedAlgo)
            {
                if(auto st = checkHandwrittenKernelPredicates(__func__, data->problem, *solution);
                   st != rocblaslt_status_success)
                    return st;
            }

            // Build the inputs here rather than inline, so the flag pointer can
            // be pointed at this solution's region before the kernel arguments
            // are packed. Passing GetTensileInputs(prob) straight in would use
            // the problem's original pointer and drop the choice.
            auto skInputs = GetTensileInputs(prob);
            skInputs.Synchronizer
                = synchronizerForSolution(*solution, prob.streamKFlags, prob.Synchronizer);
            auto kernels = solution->solve(data->problem, skInputs, *hardware);

            std::optional<PendingCommWait> pendingWait;
            RocblasltFusionInfo            fusedInfo;
            if(rocblaslt_resolve_fused_a2a(prob, fusedInfo)
               && fusedInfo.mode == RocblasltFusionInfo::Mode::GemmA2A
               && fusedInfo.a2aCompletionMode == HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED)
            {
                if(kernels.size() != 1)
                {
                    log_error(__func__, "a deferred all-to-all expects exactly one kernel");
                    if(rocblaslt::Debug::Instance().printLogAsMarker())
                        rocblaslt::Debug::Instance().logMarkerStop();
                    return rocblaslt_status_internal_error;
                }
                pendingWait.emplace();
                pendingWait->streamKey = _rocblaslt_handle::streamKey(prob.stream);
                pendingWait->kernels.push_back(
                    solution->generateCommWaitCall(data->problem, skInputs));
                auto const& wait = pendingWait->kernels.back();
                if(adapter->initKernel(wait.kernelName, wait.codeObjectFile, wait.isHelperKernel)
                   != hipSuccess)
                {
                    log_error(__func__, "the deferred all-to-all's wait kernel is not loaded");
                    if(rocblaslt::Debug::Instance().printLogAsMarker())
                        rocblaslt::Debug::Instance().logMarkerStop();
                    return rocblaslt_status_not_supported;
                }
            }

            // Remove this after supports getting comgr buffers from hip.
            bool isPreloaded = false;
            if(rocblaslt::Debug::Instance().preload())
            {
                for(size_t i = 0; i < kernels.size(); i++)
                {
                    if(!kernels[i].codeObjectFile.empty())
                    {
                        auto isAlreadyLoaded = adapter->FindCodeObject(kernels[i].codeObjectFile);
                        if(!isAlreadyLoaded || !kernels[i].isSingleCall)
                        {
                            if(kernels[i].isSingleCall)
                            {
                                auto solutions = library->findAllSolutions(
                                    data->problem,
                                    *hardware,
                                    TensileLite::SolutionLibrarySearchType::GEMM_TYPE_ONLY);
                                std::vector<std::string> kernelNames;
                                for(auto s : solutions)
                                {
                                    kernelNames.push_back(s->KernelName());
                                }
                                static_cast<void>(adapter->initKernels(kernelNames));
                            }
                            else
                                static_cast<void>(adapter->initKernel(kernels[i].kernelName,
                                                                      kernels[i].codeObjectFile,
                                                                      kernels[i].isHelperKernel));
                        }
                    }
                }
                isPreloaded = true;
            }
            // Events only if the tuner offered this launch at selection, on this
            // thread (t_offer in OnlineTuner.cpp), and never in a capture. The
            // handle hands them back however the launch returns.
            const auto measurement
                = onlineTuning && !streamIsCapturing(prob.stream)
                      ? onlineTuner.measure(*tuningKey, solution->index, prob.stream)
                      : rocblaslt::OnlineTuner::Measurement();

            // An event that cannot be recorded costs the sample, not the GEMM.
            t_lastLaunchedIndex = solution->index;
            status              = hip2RocStatus(
                adapter->launchKernels(kernels,
                                       prob.stream,
                                       measurement.start(),
                                       measurement.stop(),
                                       isPreloaded,
                                       TensileLite::hip::EventRecording::BestEffort));
            if(prob.adaptive_launch)
                prob.adaptive_launch->probed
                    = status == rocblaslt_status_success
                      && std::any_of(kernels.begin(), kernels.end(), [](auto const& k) {
                             return k.occupancyProbe;
                         });
            if(pendingWait && status == rocblaslt_status_success)
                handle->pending_comm_wait[fusedInfo.commChannel] = std::move(pendingWait);
            if(rocblaslt::Debug::Instance().printLogAsMarker())
                rocblaslt::Debug::Instance().logMarkerStop();
        }
    }
    // Must precede the generic handler: a user-input rejection, not an internal
    // failure.
    catch(const TensileLite::RocRollerStreamKDataParallelError& e)
    {
        log_error(__func__, e.what());
        status = rocblaslt::statusForRocRollerStreamKDataParallel(e);
    }
    catch(const TensileLite::RocRollerStreamKBatchError& e)
    {
        log_error(__func__, e.what());
        status = rocblaslt::statusForRocRollerStreamKBatch(e);
    }
    catch(const TensileLite::UniformSummationOrderError& e)
    {
        log_error(__func__, e.what());
        status = rocblaslt_status_invalid_value;
    }
    catch(const std::exception& e)
    {
        log_error(__func__, e.what());
        // status may already hold getBestSolutions' success for a call that
        // passed no algo.
        status = rocblaslt_status_internal_error;
    }
    catch(...)
    {
        log_error(__func__, "unknown exception");
        status = rocblaslt_status_internal_error;
    }

    return status;
}

rocblaslt_status rocblaslt_device_comm_wait(rocblaslt_handle handle,
                                            uint32_t         channel,
                                            hipStream_t      stream)
{
    try
    {
        auto  adapter = get_library_and_adapter(nullptr, nullptr, nullptr, handle->device);
        auto& pending = handle->pending_comm_wait[channel];
        for(auto const& kernel : pending->kernels)
        {
            const hipError_t err = adapter->launchKernel(kernel, stream, nullptr, nullptr);
            if(err != hipSuccess)
                return hip2RocStatus(err);
        }
        pending.reset();
        return rocblaslt_status_success;
    }
    catch(const std::exception& e)
    {
        log_error(__func__, e.what());
        return rocblaslt_status_internal_error;
    }
    catch(...)
    {
        log_error(__func__, "unknown exception");
        return rocblaslt_status_internal_error;
    }
}

rocblaslt_status gemmCreate(rocblaslt_handle                   handle,
                            RocblasltContractionProblem const& problem,
                            std::shared_ptr<void>&             gemmData,
                            size_t&                            gemmCount)
{
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
        // Check if pointer is valid.
        // A host alpha of 0 may leave A or B null. Load alpha at the scalar
        // width: a 4-byte read of a HIP_R_16F alpha over-reads the caller
        // (ROCM-31553). The ext API leaves scale_type invalid; the width then
        // follows the compute type, or the A type when A is complex.
        const hipDataType scalar_type
            = alphaBetaScalarType(problem.scale_type, problem.compute_type, problem.a_type);
        if(problem.alpha == nullptr || problem.beta == nullptr || problem.C == nullptr
           || problem.D == nullptr
           || alphaForbidsNullAB(scalar_type,
                                 rocblaslt_pointer_mode_host,
                                 problem.alpha,
                                 problem.A,
                                 problem.B))
        {
            log_error(__func__, "invalid data pointer");
            return rocblaslt_status_invalid_pointer;
        }
        if(auto status = validateFp8InputEncoding(handle, problem);
           status != rocblaslt_status_success)
            return status;

        gemmCount = 1;

        // Building the key queries the device, and this runs on every gemm
        // object creation, so only when a tuning file will be consulted.
        const bool cacheTuningKey = TensileLite::selectTuningFile().active;

        if(gemmData)
        {
            std::shared_ptr<TensileDataGemm> data
                = std::static_pointer_cast<TensileDataGemm>(gemmData);
            updateTensileData(problem, *data);
            data->inputs         = GetTensileInputs(problem);
            data->enableEpilogue = problem.epilogue == ROCBLASLT_EPILOGUE_DEFAULT ? false : true;
#ifndef HIPBLASLT_USE_ROCROLLER
            storeSelectionProblem(*data, problem);
#endif
            if(cacheTuningKey)
                data->tuningKey = RocblasltContractionProblem2ProblemOverride(problem, handle->device);
        }
        else
        {
            TensileDataGemm data;
            data.problem        = ConstructTensileProblem(problem);
            data.inputs         = GetTensileInputs(problem);
            data.enableEpilogue = problem.epilogue == ROCBLASLT_EPILOGUE_DEFAULT ? false : true;
            data.mxScaleNeed = rocblaslt_mx_scale_need_for(problem.scaleAType, problem.scaleBType);
#ifndef HIPBLASLT_USE_ROCROLLER
            storeSelectionProblem(data, problem);
#endif
            if(cacheTuningKey)
                data.tuningKey = RocblasltContractionProblem2ProblemOverride(problem, handle->device);

            gemmData = std::static_pointer_cast<void>(std::make_shared<TensileDataGemm>(data));
        }

        status = rocblaslt_status_success;
    }
    catch(const std::exception& e)
    {
    }
    catch(...)
    {
    }

    return status;
}

rocblaslt_status groupedGemmCreate(std::vector<RocblasltContractionProblem>& probs,
                                   std::shared_ptr<void>&                    gemmData,
                                   size_t&                                   gemmCount)
{
    gemmCount = probs.size();
    if(gemmCount == 0)
        return rocblaslt_status_success;
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
        bool enableEpilogue = false;
        if(gemmData)
        {
            // Need to check if is same type?
            std::shared_ptr<TensileDataGroupedGemm> data
                = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
            TensileLite::ContractionProblemGroupedGemm& tensile_probs = data->problem;
            TensileLite::ContractionGroupedInputs&      groupedInputs = data->inputs;

            groupedInputs.grouped.clear();
            if(tensile_probs.gemms.size() != probs.size())
                tensile_probs.gemms.clear();

            for(int i = 0; i < probs.size(); i++)
            {
                // Check if pointer is valid for n != 0
                if(probs[i].n)
                {
                    if(probs[i].alpha == nullptr || probs[i].beta == nullptr
                       || probs[i].A == nullptr || probs[i].B == nullptr || probs[i].C == nullptr
                       || probs[i].D == nullptr)
                    {
                        log_error(__func__, "invalid data pointer");
                        return rocblaslt_status_invalid_pointer;
                    }
                }
                if(tensile_probs.gemms.size() != probs.size())
                    tensile_probs.gemms.push_back(ConstructTensileProblem(probs[i]));
                else
                    updateTensileProblem(probs[i], tensile_probs.gemms[i]);
                groupedInputs.grouped.push_back(GetTensileInputs(probs[i]));
                if(probs[i].epilogue != ROCBLASLT_EPILOGUE_DEFAULT)
                    enableEpilogue = true;
            }
            data->enableEpilogue = enableEpilogue;
            data->mxScaleNeed    = groupedMxScaleNeed(probs);
        }
        else
        {
            TensileDataGroupedGemm                      data;
            TensileLite::ContractionProblemGroupedGemm& tensile_probs = data.problem;
            TensileLite::ContractionGroupedInputs&      groupedInputs = data.inputs;

            for(int i = 0; i < probs.size(); i++)
            {
                // Check if pointer is valid for n != 0
                if(probs[i].n)
                {
                    if(probs[i].alpha == nullptr || probs[i].beta == nullptr
                       || probs[i].A == nullptr || probs[i].B == nullptr || probs[i].C == nullptr
                       || probs[i].D == nullptr)
                    {
                        log_error(__func__, "invalid data pointer");
                        return rocblaslt_status_invalid_pointer;
                    }
                }
                tensile_probs.gemms.push_back(ConstructTensileProblem(probs[i]));
                groupedInputs.grouped.push_back(GetTensileInputs(probs[i]));
                if(probs[i].epilogue != ROCBLASLT_EPILOGUE_DEFAULT)
                    enableEpilogue = true;
            }
            data.enableEpilogue = enableEpilogue;
            data.mxScaleNeed    = groupedMxScaleNeed(probs);

            gemmData
                = std::static_pointer_cast<void>(std::make_shared<TensileDataGroupedGemm>(data));
        }
        status = rocblaslt_status_success;
    }
    catch(const std::exception& e)
    {
    }
    catch(...)
    {
    }

    return status;
}

// An explicit solution index skips softwarePredicate entirely, and the ext
// GemmTuning splitK/wgm overrides reshape the launch after selection, so neither
// is covered by the uniform-summation-order selection filter. Warn rather than
// reject: the launch gate still runs, and a caller deliberately overriding the
// heuristic should not be blocked.
static void warnUniformSummationOrderBypass(const char* caller, bool hasTuning)
{
    std::ostringstream msg;
    msg << "uniform summation order is enabled but this solution was selected by explicit index";
    if(hasTuning)
        msg << " with GemmTuning splitK/wgm overrides";
    msg << "; the selection filter was bypassed";
    log_error(caller, msg.str());
}

template <typename Tuning>
rocblaslt_status makeArgument(rocblaslt_handle             handle,
                              const rocblaslt::RocGemmType gemmType,
                              const rocblaslt_matmul_algo& algo,
                              const Tuning*                tuning,
                              void*                        workspace,
                              size_t                       workspaceSizeInBytes,
                              bool                         useUserArgs,
                              hipStream_t                  stream,
                              std::shared_ptr<void>        gemmData)
{
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;

        auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

        if(!library)
        {
            return rocblaslt_status_invalid_pointer;
        }

        const int32_t solutionIndex = rocblaslt::algo::buildIndex(algo);
        if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
        {
            std::shared_ptr<TensileDataGemm> data
                = std::static_pointer_cast<TensileDataGemm>(gemmData);

            auto solution = library->getSolutionByIndex(data->problem, *hardware, solutionIndex);
            if(!solution)
            {
                log_error(__func__, "No solution for index", solutionIndex);
                return rocblaslt_status_invalid_value;
            }
            if(auto st = checkGroupedGemmMatch(__func__, false, *solution);
               st != rocblaslt_status_success)
                return st;
            if(auto st = checkMxScaleLayout(__func__, data->mxScaleNeed, *solution);
               st != rocblaslt_status_success)
                return st;
            if(auto st = checkPeerDKernelMatch(__func__, data->problem.outputPeerD(), *solution);
               st != rocblaslt_status_success)
                return st;

#ifndef HIPBLASLT_USE_ROCROLLER
            if(gemmDataUsesRocRoller(handle, data))
            {
                if(auto st = requireCheckedInRocRollerSolution(__func__, *solution);
                   st != rocblaslt_status_success)
                    return st;
            }
#endif
            data->algoIndex = solutionIndex;
            data->algoUid   = rocblaslt::algo::uid(algo);
            if(data->problem.getParams().uniformSummationOrder() == 1)
                warnUniformSummationOrderBypass(__func__, tuning != nullptr);

            if(tuning)
            {
                data->problem.setParams().setGSU(tuning->gsu);
                data->problem.setParams().setWgm(tuning->wgm);
                std::stringstream ss;
                if(!solution->checkInternalArgumentsSupport(data->problem, ss, true))
                {
                    data->problem.setParams().resetInternalArgs();
                    log_error(__func__, ss.str().c_str());
                    return rocblaslt_status_invalid_value;
                }
            }
            else
            {
                data->problem.setParams().resetInternalArgs();
            }

            // cu-fallback detection
            bool isCUFallback = rocblaslt::prepareCandidateXcc(data->problem, *solution, *hardware);
            if(isCUFallback)
            {
                if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                {
                    std::ostringstream msg;
                    msg << "The solution is a cu-fallback for current HW. Use XCC=1 kernelArg."
                        << std::endl;
                    log_info(__func__, msg.str());
                }
            }

            data->inputs.ws = workspace;

            // set workspace size from argument
            data->inputs.workspaceSize = workspaceSizeInBytes;
            data->problem.setWorkspaceSize(workspaceSizeInBytes);
            if(workspaceSizeInBytes < solution->requiredWorkspaceSize(data->problem, *hardware))
            {
                log_error(__func__, "workspace size is less than the solution requires");
                return rocblaslt_status_invalid_value;
            }
            if(auto st = checkHandwrittenKernelPredicates(__func__, data->problem, *solution);
               st != rocblaslt_status_success)
                return st;

            // The object API learns its stream here, not at create time, and the
            // flag pointer is baked into the kernel arguments by solve() just
            // below. If this solution reads the flags as Stream-K, point them at
            // a region private to this stream so two Gemm objects initialized on
            // different streams cannot share one. Every other solution is put
            // back on the shared GSU region: `data->inputs` survives across
            // initialize() calls, so a Stream-K binding left in place would send
            // an MBSK reduction into the small Stream-K region.
            if(auto s = bindSynchronizers(handle, *solution, stream, &data->inputs);
               s != rocblaslt_status_success)
            {
                log_error(__func__, "no Stream-K flag region left for this stream");
                return s;
            }

            data->kernels = solution->solve(data->problem, data->inputs, *hardware);
        }
        else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
        {
            std::shared_ptr<TensileDataGroupedGemm> data
                = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);

            auto solution
                = library->getSolutionByIndex(data->problem.gemms[0], *hardware, solutionIndex);
            if(!solution || !solution->deviceScalarAlphaSupported(data->problem.gemms))
            {
                log_error(__func__, "No solution for index", solutionIndex);
                return rocblaslt_status_invalid_value;
            }
            if(auto st = checkGroupedGemmMatch(__func__, true, *solution);
               st != rocblaslt_status_success)
                return st;
            if(auto st = checkMxScaleLayout(__func__, data->mxScaleNeed, *solution);
               st != rocblaslt_status_success)
                return st;
            data->algoIndex = solutionIndex;
            data->algoUid   = rocblaslt::algo::uid(algo);

            if(!data->problem.gemms.empty()
               && data->problem.gemms[0].getParams().uniformSummationOrder() == 1)
                warnUniformSummationOrderBypass(__func__, tuning != nullptr);

            if(tuning)
            {
                data->problem.gemms[0].setParams().setGSU(tuning->gsu);
                data->problem.gemms[0].setParams().setWgm(tuning->wgm);
                std::stringstream ss;
                if(!solution->checkInternalArgumentsSupport(data->problem.gemms[0], ss, true))
                {
                    data->problem.gemms[0].setParams().resetInternalArgs();
                    log_error(__func__, ss.str().c_str());
                    return rocblaslt_status_invalid_value;
                }
                for(size_t i = 1; i < data->problem.gemms.size(); i++)
                {
                    data->problem.gemms[i].setParams().setGSU(tuning->gsu);
                    data->problem.gemms[i].setParams().setWgm(tuning->wgm);
                }
            }
            else
            {
                for(size_t i = 0; i < data->problem.gemms.size(); i++)
                {
                    data->problem.gemms[i].setParams().resetInternalArgs();
                }
            }

            // cu-fallback detection
            bool isCUFallback = solution->isFallbackForHW(*hardware);
            if(isCUFallback)
            {
                if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                {
                    std::ostringstream msg;
                    msg << "The solution is a cu-fallback for current HW. Use XCC=1 kernelArg."
                        << std::endl;
                    log_info(__func__, msg.str()); // set xcc to 1 in the for-loop below
                }
            }
            uint16_t xcc_param = isCUFallback ? 1 : 0;
            for(size_t i = 0; i < data->problem.gemms.size(); i++)
            {
                // set XCC=1 to param when this is a fallback solution
                data->problem.gemms[i].setParams().setWGMXCC(xcc_param);
            }

            for(int i = 0; i < data->inputs.grouped.size(); i++)
            {
                data->inputs.grouped[i].ws = workspace;
            }
            data->inputs.ws = workspace;

            // set workspace size from argument
            data->problem.setWorkspaceSizeGroupedGemm(workspaceSizeInBytes);
            data->problem.setWorkspaceSize(workspaceSizeInBytes);
            for(int i = 0; i < data->inputs.grouped.size(); i++)
            {
                data->inputs.grouped[i].workspaceSize = workspaceSizeInBytes;
            }
            for(size_t i = 0; i < data->problem.gemms.size(); i++)
            {
                data->problem.gemms[i].setWorkspaceSizeGroupedGemm(workspaceSizeInBytes);
                data->problem.gemms[i].setWorkspaceSize(workspaceSizeInBytes);
            }
            if(useUserArgs && data->problem.gemms[0].getParams().deviceScalarAlpha())
            {
                const auto& first = data->problem.gemms[0];
                const auto  gsu   = first.getParams().gsu() > 0
                                        ? first.getParams().gsu()
                                        : solution->calculateAutoGSU(first, hardware.get());
                if(gsu > 1)
                {
                    log_error(__func__,
                              "Device scalar alpha with device user args requires GSU=1.");
                    return rocblaslt_status_invalid_value;
                }
            }

            // Clustered StreamK rejects grouped GEMM by throwing from workspace
            // sizing. Report that as an unsupported solution instead.
            if(solution->usesStreamKSpatialCluster())
            {
                log_error(__func__, "StreamK cluster multicast does not support grouped GEMM");
                return rocblaslt_status_invalid_value;
            }

            // User-args workspace holds no host args, only per-problem workspaces.
            size_t requiredWorkspace = 0;
            if(useUserArgs)
            {
                for(const auto& gemm : data->problem.gemms)
                    requiredWorkspace += solution->requiredWorkspaceSize(gemm, *hardware);
            }
            else
            {
                requiredWorkspace
                    = solution->requiredWorkspaceSizeGroupedGemm(data->problem.gemms, *hardware);
            }
            if(workspaceSizeInBytes < requiredWorkspace)
            {
                log_error(__func__, "workspace size is less than the solution requires");
                return rocblaslt_status_invalid_value;
            }
            // With user args every launch reads its sizes from device memory, and
            // the host sizes may be placeholders, so only the host problem is checked.
            if(!useUserArgs)
            {
                for(size_t i = 0; i < data->problem.gemms.size(); i++)
                {
                    if(auto st = checkHandwrittenKernelPredicates(
                           __func__,
                           rocblaslt::groupedPredicateProblem(data->problem, i, isCUFallback),
                           *solution);
                       st != rocblaslt_status_success)
                        return st;
                }
            }

            // Grouped GEMM does select Stream-K solutions, so isolation has to
            // cover the stream as well as the problem index: offsetting by index
            // alone keeps one grouped call internally safe but still shares the
            // region with every other stream. Every other solution is put back
            // on the GSU region its own problem index owns, for the reason the
            // single-GEMM branch above assigns unconditionally.
            if(auto s = bindSynchronizers(handle,
                                          *solution,
                                          stream,
                                          data->inputs.grouped.data(),
                                          data->inputs.grouped.size());
               s != rocblaslt_status_success)
            {
                if(s == rocblaslt_status_invalid_value)
                    log_error(__func__, "a Stream-K group exceeds c_syncSkSlotsPerStream problems");
                else
                    log_error(__func__, "no Stream-K flag region left for this stream");
                return s;
            }

            data->useUserArgs = useUserArgs;
            if(useUserArgs)
            {
                data->kernels = solution->solveGroupedGemmGPU(
                    data->problem.gemms, data->inputs, *hardware, nullptr, workspace, stream);
            }
            else
            {
                size_t requiedHostSize
                    = solution->requiredHostWorkspaceSizePerProblem * data->problem.gemms.size();
                if(requiedHostSize > data->hipHostMemorySize)
                {
                    void* tmp = nullptr;
                    static_cast<void>(hipHostMalloc(&tmp, requiedHostSize, 0));
                    data->hipHostMemory
                        = std::shared_ptr<void>(tmp, [](auto p) { static_cast<void>(hipFree(p)); });
                    data->hipHostMemorySize = requiedHostSize;
                }

                data->kernels = solution->solveGroupedGemm(data->problem.gemms,
                                                           data->inputs,
                                                           *hardware,
                                                           data->hipHostMemory.get(),
                                                           data->hipHostMemorySize,
                                                           stream);
            }
        }
        status = rocblaslt_status_success;
    }
    catch(const TensileLite::RocRollerStreamKDataParallelError& e)
    {
        log_error(__func__, e.what());
        status = rocblaslt::statusForRocRollerStreamKDataParallel(e);
    }
    catch(const TensileLite::RocRollerStreamKBatchError& e)
    {
        log_error(__func__, e.what());
        status = rocblaslt::statusForRocRollerStreamKBatch(e);
    }
    catch(const TensileLite::UniformSummationOrderError& e)
    {
        log_error(__func__, e.what());
        status = rocblaslt_status_invalid_value;
    }
    catch(const std::exception& e)
    {
        log_error(__func__, e.what());
    }
    catch(...)
    {
        log_error(__func__, "unknown exception");
    }

    return status;
}

rocblaslt_status runKernelFromInvocation(rocblaslt_handle       handle,
                                         rocblaslt::RocGemmType gemmType,
                                         std::shared_ptr<void>  gemmData,
                                         hipStream_t            stream,
                                         hipEvent_t             start,
                                         hipEvent_t             stop)
{
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;

        auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

        if(!library)
        {
            return rocblaslt_status_invalid_pointer;
        }

        // Get the values of static member variables flush and rotating size from UserClientArguments
        UserClientArguments ClientArguments;
        bool                flush              = ClientArguments.GetFlushValue();
        int32_t             rotatingBufferSize = ClientArguments.GetRotatingBufferSizeValue();
        int32_t             hotIterations      = ClientArguments.GetHotIterationsValue();
        int32_t             coldIterations     = ClientArguments.GetColdIterationsValue();

        if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
        {
            std::shared_ptr<TensileDataGemm> data
                = std::static_pointer_cast<TensileDataGemm>(gemmData);
            if((get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
               || rocblaslt::Debug::Instance().printLogAsMarker()
               || rocblaslt::Debug::Instance().benchPrintCommand())
            {
                const uint64_t loggedUid = loggedSolutionUid(
                    *library, *hardware, handle->device, data->algoIndex, data->algoUid);
                logBenchFromTensileDataGemm(data->problem,
                                            data->inputs,
                                            data->algoIndex,
                                            loggedUid,
                                            flush,
                                            rotatingBufferSize,
                                            coldIterations,
                                            hotIterations,
                                            true);
            }
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_profile)
            {
                const uint64_t loggedUid = loggedSolutionUid(
                    *library, *hardware, handle->device, data->algoIndex, data->algoUid);
                logProfileFromTensileDataGemm(data->problem,
                                              data->inputs,
                                              data->algoIndex,
                                              loggedUid,
                                              flush,
                                              rotatingBufferSize,
                                              coldIterations,
                                              hotIterations,
                                              true);
            }
            status = hip2RocStatus(adapter->launchKernels(data->kernels, stream, start, stop));
            if(rocblaslt::Debug::Instance().printLogAsMarker())
                rocblaslt::Debug::Instance().logMarkerStop();

            if(status == rocblaslt_status_success)
            {
                auto st = check_numerics_post_launch(
                    handle, stream, [&](uint32_t /*cid*/, auto visit) {
                        visit(data->problem, data->inputs);
                    });
                if(st != rocblaslt_status_success)
                    status = st;
            }
        }
        else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
        {
            std::shared_ptr<TensileDataGroupedGemm> data
                = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
            if(data->useUserArgs)
            {
                log_error(__func__,
                          "GG is initialized with useUserArgs = true, workspace has no arguments.");
                return rocblaslt_status_not_initialized;
            }

            if((get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
               || rocblaslt::Debug::Instance().printLogAsMarker()
               || rocblaslt::Debug::Instance().benchPrintCommand())
            {
                const uint64_t loggedUid = loggedSolutionUid(
                    *library, *hardware, handle->device, data->algoIndex, data->algoUid);
                logBenchFromTensileDataGemm(data->problem,
                                            data->inputs,
                                            data->algoIndex,
                                            loggedUid,
                                            flush,
                                            rotatingBufferSize,
                                            coldIterations,
                                            hotIterations,
                                            true);
            }
            if((get_logger_layer_mode() & rocblaslt_layer_mode_log_profile))
            {
                const uint64_t loggedUid = loggedSolutionUid(
                    *library, *hardware, handle->device, data->algoIndex, data->algoUid);
                logProfileFromTensileDataGemm(data->problem,
                                              data->inputs,
                                              data->algoIndex,
                                              loggedUid,
                                              flush,
                                              rotatingBufferSize,
                                              coldIterations,
                                              hotIterations,
                                              false);
            }
            auto solution = library->getSolutionByIndex(*hardware, data->algoIndex);
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_extended_profile)
            {
                const uint64_t loggedUid = loggedSolutionUid(
                    *library, *hardware, handle->device, data->algoIndex, data->algoUid);
                logExtendedProfileFromTensileDataGemm(data->problem,
                                                      data->inputs,
                                                      data->algoIndex,
                                                      loggedUid,
                                                      solution->kernelName,
                                                      solution->solutionName,
                                                      flush,
                                                      rotatingBufferSize,
                                                      coldIterations,
                                                      hotIterations,
                                                      false);
            }

            status = hip2RocStatus(adapter->launchKernels(data->kernels, stream, start, stop));
            if(rocblaslt::Debug::Instance().printLogAsMarker())
                rocblaslt::Debug::Instance().logMarkerStop();

            if(status == rocblaslt_status_success)
            {
                // One launchKernels = one matmul = one call_id, shared across
                // all sub-problems so the first NaN'd sub-problem claims the
                // slot at the matmul-level id.
                auto st = check_numerics_post_launch(
                    handle, stream, [&](uint32_t /*cid*/, auto visit) {
                        const size_t N = std::min(data->problem.gemms.size(),
                                                  data->inputs.grouped.size());
                        for(size_t i = 0; i < N; ++i)
                            visit(data->problem.gemms[i], data->inputs.grouped[i]);
                    });
                if(st != rocblaslt_status_success && status == rocblaslt_status_success)
                    status = st;
            }
        }
        else
        {
            return rocblaslt_status_invalid_value;
        }
    }
    catch(const std::exception& e)
    {
    }
    catch(...)
    {
    }

    return status;
}

rocblaslt_status getDeviceUserArgumentsValuesFromContractionProblem(rocblaslt_handle       handle,
                                                                    rocblaslt::RocGemmType gemmType,
                                                                    std::shared_ptr<void>  gemmData,
                                                                    void* hostDeviceUserArgs)
{
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;

        auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

        if(!library)
        {
            return rocblaslt_status_invalid_pointer;
        }

        if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
        {
            std::shared_ptr<TensileDataGroupedGemm> data
                = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
            auto  solution = library->getSolutionByIndex(*hardware, data->algoIndex);
            auto& problem  = data->problem.gemms[0];
            if(problem.activationComputeType() == rocisa::DataType::Float)
            {
                setDeviceUserArgs(data->problem.gemms,
                                  data->inputs,
                                  (TensileLite::DeviceUserArguments<float>*)hostDeviceUserArgs);
            }
            else
            {
                throw std::runtime_error("Currently only supports DeviceUserArguments<float>");
            }
        }
        else
        {
            return rocblaslt_status_not_implemented;
        }
        status = rocblaslt_status_success;
    }
    catch(const std::exception& e)
    {
    }
    catch(...)
    {
    }

    return status;
}

static_assert(kGroupedNativeArgsOffset == TENSILE_COMMON_KERNEL_ARGS_SIZE,
              "the native argument block starts over the ArgType 2 records pointer");

namespace
{
    /**
     * Log a grouped GEMM run to the bench, profile and extended profile logs
     * that are enabled, naming the solution by the UID replay selects it by.
     *
     * @param data     The grouped GEMM being run.
     * @param solution The solution at `data.algoIndex`.
     * @param library  The library the solution is launched from.
     * @param hardware The device's hardware.
     * @param deviceId The device.
     * @return Nothing.
     * @throws What resolving the solution for the logged UID throws.
     */
    void logGroupedRun(
        const TensileDataGroupedGemm&                                                  data,
        const TensileLite::ContractionSolution&                                        solution,
        TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm> const& library,
        TensileLite::Hardware const&                                                   hardware,
        int                                                                            deviceId)
    {
        UserClientArguments ClientArguments;
        bool                flush              = ClientArguments.GetFlushValue();
        int32_t             rotatingBufferSize = ClientArguments.GetRotatingBufferSizeValue();
        int32_t             hotIterations      = ClientArguments.GetHotIterationsValue();
        int32_t             coldIterations     = ClientArguments.GetColdIterationsValue();
        const auto          loggedUid          = [&] {
            return loggedSolutionUid(library, hardware, deviceId, data.algoIndex, data.algoUid);
        };
        if((get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
           || rocblaslt::Debug::Instance().printLogAsMarker()
           || rocblaslt::Debug::Instance().benchPrintCommand())
        {
            logBenchFromTensileDataGemm(data.problem,
                                        data.inputs,
                                        data.algoIndex,
                                        loggedUid(),
                                        flush,
                                        rotatingBufferSize,
                                        coldIterations,
                                        hotIterations,
                                        true);
        }
        if((get_logger_layer_mode() & rocblaslt_layer_mode_log_profile))
        {
            logProfileFromTensileDataGemm(data.problem,
                                          data.inputs,
                                          data.algoIndex,
                                          loggedUid(),
                                          flush,
                                          rotatingBufferSize,
                                          coldIterations,
                                          hotIterations,
                                          false);
        }
        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_extended_profile)
        {
            logExtendedProfileFromTensileDataGemm(data.problem,
                                                  data.inputs,
                                                  data.algoIndex,
                                                  loggedUid(),
                                                  solution.kernelName,
                                                  solution.solutionName,
                                                  flush,
                                                  rotatingBufferSize,
                                                  coldIterations,
                                                  hotIterations,
                                                  false);
        }
    }
} // namespace

// HIPBLASLT_CHECK_NUMERICS is intentionally NOT wired here: the kernel reads
// per-gemm D pointers from `deviceUserArgs` (a GPU buffer), which may differ
// from the host-side `data->inputs.grouped[i].d` captured at create time.
// Scanning the wrong buffer is worse than not scanning. Tracked as known gap.
rocblaslt_status runKernelFromNewDeviceUserArguments(rocblaslt_handle       handle,
                                                     rocblaslt::RocGemmType gemmType,
                                                     std::shared_ptr<void>  gemmData,
                                                     void*                  deviceUserArgs,
                                                     hipStream_t            stream)
{
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;

        auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

        if(!library)
        {
            return rocblaslt_status_invalid_pointer;
        }

        if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
        {
            std::shared_ptr<TensileDataGroupedGemm> data
                = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
            auto solution = library->getSolutionByIndex(*hardware, data->algoIndex);
            logGroupedRun(*data, *solution, *library, *hardware, handle->device);

            for(auto& it : data->kernels)
            {
                uint8_t* arg = it.args.rawdata();
                if(solution->internalArgsSupport.useUniversalArgs)
                {
                    if(deviceUserArgs != nullptr)
                    {
                        uint32_t gemmCount = 0;
                        memcpy(&gemmCount, arg, sizeof(gemmCount));
                        // Device user args: the per-gemm epilogue is unknown on the host. These
                        // calls come from the grouped path, which never sets the pure-gemm bit
                        // (ContractionSolution::PureGemmArgBit); clearing it is only defensive.
                        gemmCount = gemmCount & 0x1FFFFFFF & ~kGroupedNativeArgsFlag;
                        gemmCount = gemmCount | (2u << 30);
                        memcpy(arg, &gemmCount, sizeof(gemmCount));
                    }
                    memcpy(arg + TENSILE_COMMON_KERNEL_ARGS_SIZE, &deviceUserArgs, sizeof(void*));
                }
                else
                {
                    memcpy(arg + 4, &deviceUserArgs, sizeof(void*));
                }
            }
            status = hip2RocStatus(adapter->launchKernels(data->kernels, stream, nullptr, nullptr));
            if(rocblaslt::Debug::Instance().printLogAsMarker())
                rocblaslt::Debug::Instance().logMarkerStop();
        }
        else
        {
            return rocblaslt_status_not_implemented;
        }
    }
    catch(const std::exception& e)
    {
    }
    catch(...)
    {
    }

    return status;
}

bool groupedNativeArgsDeclared(rocblaslt_handle      handle,
                               std::shared_ptr<void> gemmData,
                               size_t*               kernels)
{
    try
    {
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;
        get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);
        auto data = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        *kernels  = data->kernels.size();
        if(!library)
            return false;
        auto solution = library->getSolutionByIndex(*hardware, data->algoIndex);
        return solution && solution->internalArgsSupport.groupedNativeArgs
               && solution->internalArgsSupport.useUniversalArgs;
    }
    catch(const std::exception& e)
    {
        log_info(__func__, "packing records after an exception:", e.what());
        return false;
    }
    catch(...)
    {
        log_info(__func__, "packing records after an unknown exception");
        return false;
    }
}

bool groupedNativeArgsSupported(rocblaslt_handle handle, std::shared_ptr<void> gemmData)
{
    // A GSU reduction kernel after the GEMM reads records, so the GEMM must run alone.
    size_t kernels = 0;
    return groupedNativeArgsDeclared(handle, gemmData, &kernels) && kernels == 1;
}

// HIPBLASLT_CHECK_NUMERICS is not wired here, for the reason given above
// runKernelFromNewDeviceUserArguments.
rocblaslt_status runKernelFromGroupedNativeArgs(rocblaslt_handle      handle,
                                                std::shared_ptr<void> gemmData,
                                                const void*           native,
                                                size_t                nativeBytes,
                                                hipStream_t           stream)
{
    try
    {
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;
        auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);
        if(!library)
            return rocblaslt_status_invalid_pointer;

        auto data     = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        auto solution = library->getSolutionByIndex(*hardware, data->algoIndex);
        if(!solution || !solution->internalArgsSupport.groupedNativeArgs
           || data->kernels.size() != 1)
            return rocblaslt_status_internal_error;
        logGroupedRun(*data, *solution, *library, *hardware, handle->device);

        // HIP passes only the bytes of declared arguments, which run through the block.
        auto&        args = data->kernels[0].args;
        const size_t end  = (kGroupedNativeArgsOffset + nativeBytes + 7) / 8 * 8;
        if(args.size() < end)
            args.appendPadding(end - args.size());
        uint8_t* arg       = args.rawdata();
        uint32_t gemmCount = 0;
        memcpy(&gemmCount, arg, sizeof(gemmCount));
        gemmCount = (gemmCount & 0x1FFFFFFF & ~kGroupedNativeArgsFlag) | (2u << 30)
                    | kGroupedNativeArgsFlag;
        memcpy(arg, &gemmCount, sizeof(gemmCount));
        memcpy(arg + kGroupedNativeArgsOffset, native, nativeBytes);

        rocblaslt_status status
            = hip2RocStatus(adapter->launchKernels(data->kernels, stream, nullptr, nullptr));
        if(rocblaslt::Debug::Instance().printLogAsMarker())
            rocblaslt::Debug::Instance().logMarkerStop();
        return status;
    }
    catch(...)
    {
        return rocblaslt_status_internal_error;
    }
}

// HIPBLASLT_CHECK_NUMERICS is intentionally NOT wired here: same reason as
// runKernelFromNewDeviceUserArguments above -- D pointers come from
// `deviceUserArgs` and may not match host-side records.
rocblaslt_status runKernelFromDeviceUserArguments(rocblaslt_handle             handle,
                                                  rocblaslt::RocGemmType       gemmType,
                                                  size_t                       gemmCount,
                                                  std::shared_ptr<void>        gemmData,
                                                  const rocblaslt_matmul_algo& algo,
                                                  void*                        deviceUserArgs,
                                                  void*                        workspace,
                                                  hipStream_t                  stream)
{
    rocblaslt_status status = rocblaslt_status_internal_error;
    try
    {
        std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                               library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;

        auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

        if(!library)
        {
            return rocblaslt_status_invalid_pointer;
        }

        const int32_t solutionIndex = rocblaslt::algo::buildIndex(algo);
        // don't overwrite data->algoIndex = solutionIndex; here
        if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
        {
            auto solution = library->getSolutionByIndex(*hardware, solutionIndex);
            std::shared_ptr<TensileDataGroupedGemm> data
                = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
            auto kernel = solution->solveGroupedGemmGPU(
                data->problem.gemms, data->inputs, *hardware, deviceUserArgs, workspace, stream);
            status = hip2RocStatus(adapter->launchKernels(kernel, stream, nullptr, nullptr));
        }
        else
        {
            return rocblaslt_status_not_implemented;
        }
    }
    catch(const std::exception& e)
    {
        log_error(__func__, e.what());
    }
    catch(...)
    {
        log_error(__func__, "unknown exception");
    }

    return status;
}

/******************************************************************************
 * getBestSolutions calls Tensile's findTopSolutions and converts to          *
 * rocblaslt_matmul_heuristic_result.                                         *
 ******************************************************************************/

void _convertToHeuristicResultArray(
    std::vector<std::shared_ptr<TensileLite::ContractionSolution>>& solutions,
    int                                                             requestedAlgoCount,
    rocblaslt_matmul_heuristic_result                               heuristicResultsArray[],
    int*                                                            returnAlgoCount,
    size_t                                                          maxWorkSpaceBytes,
    const TensileLite::ContractionProblemGemm&                      problem,
    const TensileLite::Hardware&                                    hardware)
{
    *returnAlgoCount = std::min((int)solutions.size(), requestedAlgoCount);
    for(size_t i = 0; i < *returnAlgoCount; i++)
    {
        auto solution = solutions[i];
        heuristicResultsArray[i].algo = rocblaslt_matmul_algo{};
        rocblaslt::algo::setSolution(
            heuristicResultsArray[i].algo, solution->index, storedUidOf(*solution));
        rocblaslt::algo::setMaxWorkspaceBytes(heuristicResultsArray[i].algo, maxWorkSpaceBytes);
        heuristicResultsArray[i].state                    = rocblaslt_status_success;
        heuristicResultsArray[i].workspaceSize = solution->requiredWorkspaceSize(problem, hardware);
    }
    for(size_t i = *returnAlgoCount; i < requestedAlgoCount; i++)
    {
        heuristicResultsArray[i].state = rocblaslt_status_invalid_value;
    }
}

// One stderr record per problem whose solution lookup came back with nothing,
// naming the uniform-summation-order clauses that eliminated the candidates.
//
// "No solution found" is all a caller can see today, and it does not say
// whether uniform summation order was responsible or, if so, which of its
// clauses did the work. Both are ordinary questions to ask when the feature is
// switched on and a previously working problem stops resolving.
//
// The record is written on the selection path, so it only ever describes a
// problem that produced no kernel and therefore no work.
//
// Format, one line, stable so it can be consumed by a script:
//
//   hipBLASLt-USO-NOSOLUTION uso=<0|1> op=<identifier> m=<M> n=<N> k=<K>
//     batch=<B> transA=<0|1> transB=<0|1> a=<type> b=<type> c=<type> d=<type>
//     compute=<type> candidates=<count> refused=<count>
//     reasons=<Token:count,...|none>
//
// candidates counts the solutions that reached the uniform-summation-order
// filter, that is, the ones that had already satisfied every other selection
// predicate. candidates=0 therefore means the set was empty before the filter
// ran and uniform summation order is not the reason.
//
// m/n/k/batch are the products over the free, bound and batch indices, which is
// how the Stream-K resolution reduces the problem, so they agree with the
// numbers the rest of the library reasons about even for a multi-index
// contraction.
inline void reportNoSolutionFound(TensileLite::ContractionProblemGemm const& tensile_prob)
{
    using TensileLite::DataTypeInfo;

    size_t m = 1, n = 1, k = 1, batch = 1;
    for(size_t i = 0; i < tensile_prob.freeIndicesA().size(); ++i)
        m *= tensile_prob.freeSizeA(i);
    for(size_t i = 0; i < tensile_prob.freeIndicesB().size(); ++i)
        n *= tensile_prob.freeSizeB(i);
    for(size_t i = 0; i < tensile_prob.boundIndices().size(); ++i)
        k *= tensile_prob.boundSize(i);
    for(size_t i = 0; i < tensile_prob.batchIndices().size(); ++i)
        batch *= tensile_prob.batchSize(i);

    size_t            examined = 0;
    size_t            refused  = 0;
    const std::string reasons
        = TensileLite::uniformSummationOrderSelectionTallyReport(examined, refused);

    std::ostringstream msg;
    msg << "hipBLASLt-USO-NOSOLUTION"
        << " uso=" << (tensile_prob.getParams().uniformSummationOrder())
        << " op=" << tensile_prob.operationIdentifier() << " m=" << m << " n=" << n << " k=" << k
        << " batch=" << batch << " transA=" << (tensile_prob.transA() ? 1 : 0)
        << " transB=" << (tensile_prob.transB() ? 1 : 0)
        << " a=" << DataTypeInfo::Get(tensile_prob.a().dataType()).abbrev
        << " b=" << DataTypeInfo::Get(tensile_prob.b().dataType()).abbrev
        << " c=" << DataTypeInfo::Get(tensile_prob.c().dataType()).abbrev
        << " d=" << DataTypeInfo::Get(tensile_prob.d().dataType()).abbrev
        << " compute=" << DataTypeInfo::Get(tensile_prob.computeType()).abbrev
        << " candidates=" << examined << " refused=" << refused << " reasons=" << reasons << "\n";

    // stderr, so a caller parsing the bench CSV on stdout is unaffected.
    std::cerr << msg.str();
}

// Handwritten custom kernels take plain A/B/C/D addresses, so they cannot run a
// general-batched (pointer-array) problem.
inline bool isCustomKernelForPointerArray(TensileLite::ContractionProblemGemm const& problem,
                                          TensileLite::ContractionSolution const&    solution)
{
    return problem.batchMode() == TensileLite::ContractionProblemGemm::BATCHMODE::POINTER_ARRAY
           && !solution.customKernel.name.empty() && !solution.customKernel.generated;
}

// Counted, and reported once. Runs in an exception handler, so must not throw.
inline void noteUnrecordedOnlineWinner(const char* what)
{
    TensileLite::TuningCounters::instance().unrecorded++;

    static std::atomic<bool> reported{false};
    if(reported.exchange(true))
        return;

    try
    {
        std::ostringstream msg;
        msg << "online-winner not recorded: " << (what ? what : "unknown exception")
            << "; nothing written to "
            << TensileLite::TuningModeSingleton::getInstance().cachePath();

        log_tuning_lifecycle("recordOnlineTuningWinner", msg.str());
    }
    catch(...)
    {
    }
}

inline void recordOnlineTuningWinner(const RocblasltContractionProblem&      prob,
                                     const TensileLite::ProblemOverride&     key,
                                     const TensileLite::ContractionSolution& winner,
                                     size_t                                  requiredWorkspace,
                                     const rocblaslt::OnlineTuner::Record&   record)
{
    const auto& tuning = TensileLite::TuningModeSingleton::getInstance();
    if(!tuning.writes())
        return;

    // Must never fail the caller's matmul.
    try
    {
        TensileLite::TunedEntry entry;
        entry.solutionIndex          = winner.index;
        entry.solutionUid = rocblaslt::recordedSolutionUid(winner.index, winner.solutionUid);
        entry.kernelName             = winner.kernelName;
        entry.schemaVersion          = TensileLite::kCurrentTuningSchemaVersion;
        entry.buildStamp             = TensileLite::currentBuildStamp();
        entry.requiredWorkspaceBytes = requiredWorkspace;
        entry.winnerTimeUs           = record.us;
        entry.complete               = record.complete;
        entry.budgetMs               = 0;

        const TensileLite::TuningSearch search = TuningPolicy::onlineSearch(record.workspaceBytes);
        entry.search                           = search;

        // In memory first, so the winner is replayed even if the append throws.
        static_cast<void>(TensileLite::OverrideMap::getMap().addIfAbsent(key, entry));

        const bool persisted = TensileLite::appendTunedEntry(tuning.cachePath(), key, prob, entry);

        // Matched whether or not the append reached the file; tuned counts
        // the rows that did.
        auto& counters = TensileLite::TuningCounters::instance();
        if(persisted)
            counters.tuned++;
        TensileLite::recordTuningLookup(key, true);
        TensileLite::recordTuningWinner(key);

        // Under the same per-key gate as tune's terminal line.
        if(TensileLite::shouldLogTuningTerminal(key, TensileLite::TuningAttempt::Tuned))
        {
            std::ostringstream msg;
            msg << "online-winner=" << entry.solutionIndex << " us=" << std::fixed
                << std::setprecision(2) << entry.winnerTimeUs << " candidates=" << record.candidates
                << " repeats=" << search.hotIters << " persisted=" << (persisted ? "yes" : "no");
            if(!persisted)
                msg << " (could not write " << tuning.cachePath() << ")";

            log_tuning_lifecycle(__func__, msg.str());
        }
    }
    catch(const std::exception& e)
    {
        noteUnrecordedOnlineWinner(e.what());
    }
    catch(...)
    {
        noteUnrecordedOnlineWinner(nullptr);
    }
}

// What online tuning needs from a dispatch it may serve or explore: the problem
// and the key its row is written under.
struct OnlineLookup
{
    const RocblasltContractionProblem*  prob;
    const TensileLite::ProblemOverride* key;
};

// Move the candidate online tuning wants next to the front of the ranking and,
// on the call that claims a resolved key, record the winner. Candidates the
// caller's workspace cannot cover are withheld from the tuner.
inline void
    applyOnlineTuning(std::vector<std::shared_ptr<TensileLite::ContractionSolution>>& solutions,
                      const TensileLite::ContractionProblemGemm&                      tensile_prob,
                      const TensileLite::Hardware&                                    hardware,
                      const OnlineLookup&                                             online)
{
    const RocblasltContractionProblem&  prob = *online.prob;
    const TensileLite::ProblemOverride& key  = *online.key;

    std::vector<int>    rankedSolutionIndices;
    std::vector<size_t> rankedPositions;
    rankedSolutionIndices.reserve(solutions.size());
    rankedPositions.reserve(solutions.size());

    for(size_t i = 0; i < solutions.size(); ++i)
    {
        if(solutions[i]->requiredWorkspaceSize(tensile_prob, hardware)
           > tensile_prob.workspaceSize())
            continue;

        rankedSolutionIndices.push_back(solutions[i]->index);
        rankedPositions.push_back(i);
    }

    // Which problem under the key is asking. The problem's hash leaves out
    // whether C and D alias, which can change which kernels run.
    const size_t problemIdentity = TensileLite::hash_combine(
        std::hash<TensileLite::ContractionProblemGemm>{}(tensile_prob), tensile_prob.cEqualsD());

    const bool mayProbe = !streamIsCapturing(prob.stream);

    rocblaslt::OnlineTuner::Record record;
    const int                      promote
        = rocblaslt::OnlineTuner::getInstance().selectCandidate(key,
                                                                problemIdentity,
                                                                tensile_prob.workspaceSize(),
                                                                rankedSolutionIndices,
                                                                mayProbe,
                                                                &record);
    if(promote < 0)
        return;

    const size_t position = rankedPositions[promote];

    if(record.us >= 0.0f)
        recordOnlineTuningWinner(prob,
                                 key,
                                 *solutions[position],
                                 solutions[position]->requiredWorkspaceSize(tensile_prob, hardware),
                                 record);

    const auto picked = solutions.begin() + position;
    std::rotate(solutions.begin(), picked, picked + 1);
}

// online, if not null, puts online tuning into this lookup.
template <typename T>
inline auto getSolutions(
    const T& inputs,
    const std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>&
                                                  library,
    const std::shared_ptr<TensileLite::Hardware>& hardware,
    TensileLite::ContractionProblemGemm&          tensile_prob,
    bool                                          enableEpilogue,
    const int&                                    requestedAlgoCount,
    rocblaslt_mx_scale_need                       mxScaleNeed,
    bool*                                         layoutRuledOut = nullptr,
    const OnlineLookup*                           online         = nullptr)
{
    // Cached from TENSILE_DB at first use; off by default, so the whole
    // diagnostic costs one predictable branch per lookup.
    const bool reportEmpty
        = TensileLite::Debug::Instance().printNoSolutionUniformSummationOrder();
    if(reportEmpty)
        TensileLite::uniformSummationOrderSelectionTallyReset();

    const bool onlineTuning = online != nullptr;

    const int fetchCount
        = onlineTuning ? std::max(requestedAlgoCount, rocblaslt::OnlineTuner::getInstance().topK())
                       : requestedAlgoCount;

    // Library logic can rank a custom kernel ahead of the kernels it replaces,
    // and ranks kernels of every MX scale layout together. Drop the ones this
    // problem cannot run and widen the search, so the caller still gets up to
    // requestedAlgoCount solutions it can.
    bool layoutDropped = false;
    auto drop          = [&](auto const& s) {
        if(isCustomKernelForPointerArray(tensile_prob, *s))
            return true;
        if(!peerDKernelFits(tensile_prob.outputPeerD(), *s))
            return true;
        if(mxScaleLayoutFits(mxScaleNeed, *s))
            return false;
        layoutDropped = true;
        return true;
    };
    TensileLite::SolutionVector<TensileLite::ContractionSolution> solutions;
    if(mxScaleNeed != rocblaslt_mx_scale_need::Conflict)
        solutions = rocblaslt_find_top_kept(
            [&](int count) { return library->findTopSolutions(tensile_prob, *hardware, count); },
            fetchCount,
            drop);

    if(solutions.empty() && layoutDropped)
        log_info(__func__, rocblaslt_mx_scale_mismatch_message(mxScaleNeed));
    if(layoutRuledOut)
        *layoutRuledOut = solutions.empty()
                          && (layoutDropped || mxScaleNeed == rocblaslt_mx_scale_need::Conflict);

    if(reportEmpty && solutions.empty())
        reportNoSolutionFound(tensile_prob);

    if(onlineTuning)
    {
        applyOnlineTuning(solutions, tensile_prob, *hardware, *online);

        if(solutions.size() > static_cast<size_t>(requestedAlgoCount))
            solutions.resize(requestedAlgoCount);
    }

    return solutions;
}

std::vector<std::shared_ptr<TensileLite::ContractionSolution>>
    getBestRawSolutions(RocblasltContractionProblem const& prob,
                        rocblaslt_handle                   handle,
                        std::shared_ptr<void>              gemmData,
                        int                                requestedAlgoCount,
                        size_t                             maxWorkSpaceBytes)
{
    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    static_cast<void>(get_library_and_adapter(&library, &deviceProp, &hardware, handle->device));

    if(!library)
    {
        return {};
    }

    std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    updateTensileData(prob, *data);

    bool enableEpilogue = prob.epilogue == ROCBLASLT_EPILOGUE_DEFAULT ? false : true;

    auto solutions = getSolutions(prob,
                                  library,
                                  hardware,
                                  data->problem,
                                  enableEpilogue,
                                  requestedAlgoCount,
                                  data->mxScaleNeed);

    // when there is no solution for xfloat32, fallback comput_type to fp32
    if(solutions.size() == 0 && prob.compute_type == rocblaslt_compute_f32_fast_xf32)
    {
        log_api(__func__, "no solutions found, try to fallback");
        data->problem.setF32XdlMathOp(rocisa::DataType::Float);
        solutions = getSolutions(prob,
                                 library,
                                 hardware,
                                 data->problem,
                                 enableEpilogue,
                                 requestedAlgoCount,
                                 data->mxScaleNeed);
    }

    return solutions;
}

bool bestRawSolutionIsExactMatch(RocblasltContractionProblem const& prob,
                                 rocblaslt_handle                   handle,
                                 std::shared_ptr<void>              gemmData,
                                 size_t                             maxWorkSpaceBytes)
{
    TensileLite::QueryMatchScope<TensileLite::ContractionSolution::MatchingTag> matches;
    auto solutions = getBestRawSolutions(prob, handle, gemmData, 1, maxWorkSpaceBytes);
    if(solutions.empty())
        return false;
    return matches.matchOf(solutions.front()->index)
           == TensileLite::ContractionSolution::MatchingTag::Equal;
}

static const char* rocRollerWalkStopReason(RocRollerWalkStop stop)
{
    switch(stop)
    {
    case RocRollerWalkStop::Exhausted:
        return "every ranked tile visited";
    case RocRollerWalkStop::CountReached:
        return "requested count reached";
    case RocRollerWalkStop::NoKernel:
        return "no checked-in kernel for this tile";
    case RocRollerWalkStop::Ambiguous:
        return "more than one checked-in kernel for this tile";
    case RocRollerWalkStop::KernelRefusesProblem:
        return "the kernel refuses this problem";
    }
    return "";
}

// rocRoller-off counterpart of getRocRollerBestSolutions. It walks the same
// ranked tiles and returns, in the same order, the checked-in kernel for each
// tile that rocRoller would build and run. A kernel matches a tile only on its
// declared fields, and only where its own predicates accept the problem. The
// walk ends at the first tile rocRoller would run that has no such kernel, so
// no other kernel is substituted for rocRoller's pick. An empty list is
// reported by the caller as no algorithm.
// Problems outside useRocRoller() never reach this function.
static rocblaslt_status
    getRocRollerSelectedSolutions(rocblaslt_handle                   handle,
                                  const RocblasltContractionProblem& prob,
                                  int                                requestedAlgoCount,
                                  rocblaslt_matmul_heuristic_result  heuristicResultsArray[],
                                  size_t                             maxWorkSpaceBytes,
                                  int*                               returnAlgoCount,
                                  bool*                              layoutRuledOut,
                                  const std::vector<RocRollerSelectedTile>* rankedAlready = nullptr)
{
    if(layoutRuledOut)
        *layoutRuledOut = false;
    // Rank before the architecture gate. rankRocRollerSelectedTiles rejects
    // bias and batch_count != 1 with invalid_value; those problems must not
    // come back as an empty success on a device that has no block scaling.
    std::vector<RocRollerSelectedTile> rankedStorage;
    rocblaslt_status                   status = rocblaslt_status_success;
    if(rankedAlready == nullptr)
    {
        status
            = rankRocRollerSelectedTiles(prob, handle->device, handle->properties, rankedStorage);
        if(status != rocblaslt_status_success)
            return status;
    }
    const std::vector<RocRollerSelectedTile>& ranked
        = rankedAlready != nullptr ? *rankedAlready : rankedStorage;
    // ON asks HasCapability(HasBlockScaling32). rocRoller's architecture files
    // list that for gfx950 and gfx1250, not gfx942. gfx1250 and gfx1251 never route, and
    // the OFF build does not link the architecture library.
    if((isBlockScaling(prob.scaleAType) || isBlockScaling(prob.scaleBType))
       && std::string(handle->properties.gcnArchName).find("gfx950") == std::string::npos)
    {
        if(returnAlgoCount)
            *returnAlgoCount = 0;
        log_info(__func__,
                 "no block-scaled rocRoller kernels for ",
                 handle->properties.gcnArchName);
        return rocblaslt_status_success;
    }
    // Nothing ranked leaves nothing to look up, so the library is not loaded.
    if(ranked.empty())
    {
        if(returnAlgoCount)
            *returnAlgoCount = 0;
        for(int i = 0; i < requestedAlgoCount; i++)
            heuristicResultsArray[i].state = rocblaslt_status_invalid_value;
        return rocblaslt_status_success;
    }
    const auto needed = rocblaslt_mx_scale_need_for(prob.scaleAType, prob.scaleBType);

    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;
    static_cast<void>(get_library_and_adapter(&library, &deviceProp, &hardware, handle->device));
    if(!library || !hardware)
        return rocblaslt_status_invalid_pointer;

    library->materializeAllSolutions();

    auto tensileProblem = ConstructTensileProblem(prob);

    // The rocRoller candidates of one library do not change between calls.
    // materializeAll is memoized, but scanning every Tensile solution is not.
    struct RocRollerCandidates
    {
        std::vector<std::shared_ptr<TensileLite::ContractionSolution>> kernels;
        std::vector<RocRollerKernelFields>                             fields;
    };
    struct RocRollerCandidateCache
    {
        // weak_ptr so a library freed and reallocated at the same address,
        // or two libraries taking turns, cannot be served the other snapshot.
        std::weak_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                                   library;
        size_t                                     count = 0;
        std::shared_ptr<const RocRollerCandidates> snap;
    };
    static RocRollerCandidateCache cached;
    static std::mutex              cachedMu;

    std::shared_ptr<const RocRollerCandidates> snap;
    {
        std::lock_guard<std::mutex> lock(library->solutionsGuard);
        std::lock_guard<std::mutex> cacheLock(cachedMu);
        const auto                  live = cached.library.lock();
        if(live.get() != library.get() || cached.count != library->solutions.size()
           || !cached.snap)
        {
            auto built = std::make_shared<RocRollerCandidates>();
            size_t skippedUnroll = 0;
            for(auto const& entry : library->solutions)
            {
                const auto& solution = entry.second;
                if(!solution || solution->customKernel.name.empty()
                   || solution->customKernel.generated)
                    continue;
                if(solution->customKernel.unroll <= 0)
                {
                    ++skippedUnroll;
                    continue;
                }
                built->kernels.push_back(solution);
                built->fields.push_back(rocRollerKernelFields(*solution));
            }
            cached.snap    = std::move(built);
            cached.library = library;
            cached.count   = library->solutions.size();
            if(skippedUnroll > 0)
                log_info(__func__,
                         "rocRoller-off walk skipped ",
                         skippedUnroll,
                         " kernel(s) that declare no unroll");
        }
        snap = cached.snap;
    }
    std::vector<std::shared_ptr<TensileLite::ContractionSolution>> kernels;
    std::vector<RocRollerKernelFields>                             fields;
    std::vector<RocRollerKernelFields>                             layoutRejected;
    {
        kernels.reserve(snap->kernels.size());
        fields.reserve(snap->fields.size());
        for(size_t i = 0; i < snap->kernels.size(); ++i)
        {
            if(!rocRollerKernelAccepts(*snap->kernels[i], tensileProblem, *hardware))
                continue;
            if(!mxScaleLayoutFits(needed, *snap->kernels[i]))
            {
                layoutRejected.push_back(snap->fields[i]);
                continue;
            }
            kernels.push_back(snap->kernels[i]);
            fields.push_back(snap->fields[i]);
        }
    }

    const size_t budget = std::min(maxWorkSpaceBytes, prob.workspaceSize);
    // The Stream-K grid reads workspace size. Use the budget the heuristic
    // is offering, which is the workspace a later launch is asked to pass.
    tensileProblem.setWorkspaceSize(budget);
    bool         usoRejected = false;
    const auto   walk        = walkRocRollerTiles(
        ranked,
        prob.m,
        prob.n,
        prob.k,
        fields,
        requestedAlgoCount,
        [&](size_t i) {
            return rocRollerKernelFitsWorkspace(*kernels[i], tensileProblem, *hardware, budget);
        },
        [&](size_t i) {
            const auto why = rocRollerKernelRefusal(*kernels[i], tensileProblem, *hardware);
            if(why == RocRollerRefusal::UniformSummationOrder)
                usoRejected = true;
            return why != RocRollerRefusal::None;
        });

    if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
    {
        std::ostringstream msg;
        msg << "rocRoller-off walk: " << walk.picks.size()
            << " kernel(s); stopped: " << rocRollerWalkStopReason(walk.stop);
        if(walk.stopTile < ranked.size())
        {
            const auto& tile = ranked[walk.stopTile];
            msg << " at rank " << walk.stopTile << " (" << tile.m << "x" << tile.n << "x" << tile.k
                << " unroll " << tile.unroll << (tile.streamK ? " sk" : "")
                << (tile.workgroupMapping && !tile.streamK ? " wgm" : "") << ")";
        }
        log_info(__func__, msg.str());
    }

    // A later tile that fails the check does not throw away kernels the walk
    // already accepted. No algorithm, and the error, only when the first does.
    // Under uniform summation order rocRoller ranks no Stream-K tile, so the
    // refusing kernel is a data-parallel one that does not declare
    // uniformSummationOrder.
    if(usoRejected && walk.stop == RocRollerWalkStop::KernelRefusesProblem && walk.picks.empty())
    {
        log_info(__func__, "rocRoller kernel does not support uniform summation order");
        return rocblaslt_status_invalid_value;
    }

    // A tile whose only kernel was dropped by the MX scale layout is #14625's
    // layout mismatch, not an empty algorithm list. The caller then skips the
    // size-independent top-up and the log carries the same message.
    if(layoutRuledOut && walk.stop == RocRollerWalkStop::NoKernel && walk.stopTile < ranked.size()
       && rocRollerLayoutRejectionCoversTile(layoutRejected, ranked[walk.stopTile]))
    {
        *layoutRuledOut = true;
        log_info(__func__, rocblaslt_mx_scale_mismatch_message(needed));
    }

    std::vector<std::shared_ptr<TensileLite::ContractionSolution>> chosen;
    chosen.reserve(walk.picks.size());
    for(size_t i : walk.picks)
        chosen.push_back(kernels[i]);

    const int convertCount = requestedAlgoCount < 0 ? static_cast<int>(chosen.size())
                                                    : requestedAlgoCount;
    _convertToHeuristicResultArray(chosen,
                                   convertCount,
                                   heuristicResultsArray,
                                   returnAlgoCount,
                                   maxWorkSpaceBytes,
                                   tensileProblem,
                                   *hardware);
    return rocblaslt_status_success;
}

namespace
{
    std::atomic<int> g_solutionLookupMissForTest{rocblaslt_testing_solution_lookup_miss_none};

    rocblaslt_testing_solution_lookup_miss solutionLookupMissForTest()
    {
        return static_cast<rocblaslt_testing_solution_lookup_miss>(
            g_solutionLookupMissForTest.load(std::memory_order_relaxed));
    }
}

extern "C" HIPBLASLT_EXPORT void
    rocblaslt_testing_set_solution_lookup_miss_for_test(rocblaslt_testing_solution_lookup_miss miss)
{
    g_solutionLookupMissForTest.store(miss, std::memory_order_relaxed);
}

#ifndef HIPBLASLT_USE_ROCROLLER
// getRocRollerSelectedSolutions for the object API, which selects with the
// workspace budget it is given rather than the one it was created with.
static rocblaslt_status rocRollerSelectedSolutionsVector(
    rocblaslt_handle                                handle,
    RocblasltContractionProblem                     prob,
    int                                             requestedAlgoCount,
    size_t                                          maxWorkSpaceBytes,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
    bool*                                           layoutRuledOut)
{
    heuristicResults.clear();
    if(layoutRuledOut)
        *layoutRuledOut = false;
    if(requestedAlgoCount <= 0)
        return rocblaslt_status_success;

    prob.workspaceSize = maxWorkSpaceBytes;
    std::vector<rocblaslt_matmul_heuristic_result> results(requestedAlgoCount);
    int                                            returnAlgoCount = 0;
    const rocblaslt_status                         status          = getRocRollerSelectedSolutions(
        handle, prob, requestedAlgoCount, results.data(), maxWorkSpaceBytes, &returnAlgoCount, layoutRuledOut);
    if(status != rocblaslt_status_success)
        return status;

    results.resize(std::clamp(returnAlgoCount, 0, requestedAlgoCount));
    heuristicResults = std::move(results);
    return rocblaslt_status_success;
}
#endif

rocblaslt_status getBestSolutions(RocblasltContractionProblem const&  prob,
                                  rocblaslt_handle                    handle,
                                  std::shared_ptr<void>               gemmData,
                                  int                                 requestedAlgoCount,
                                  rocblaslt_matmul_heuristic_result   heuristicResultsArray[],
                                  int*                                returnAlgoCount,
                                  size_t                              maxWorkSpaceBytes,
                                  SolutionLookup                      lookup,
                                  const TensileLite::ProblemOverride* tuningKey,
                                  bool*                               layoutRuledOut)
{
    *returnAlgoCount = 0;
    if(layoutRuledOut)
        *layoutRuledOut = false;
#ifdef HIPBLASLT_USE_ROCROLLER
    if(useRocRoller(handle, prob))
        return getRocRollerBestSolutions(handle,
                                         prob,
                                         requestedAlgoCount,
                                         heuristicResultsArray,
                                         maxWorkSpaceBytes,
                                         returnAlgoCount);
#else
    if(useRocRoller(handle, prob))
        return getRocRollerSelectedSolutions(handle,
                                   prob,
                                   requestedAlgoCount,
                                   heuristicResultsArray,
                                   maxWorkSpaceBytes,
                                   returnAlgoCount,
                                   layoutRuledOut);
#endif
    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    // auto &adapter =
    static_cast<void>(get_library_and_adapter(&library, &deviceProp, &hardware, handle->device));

    if(!library)
    {
        return rocblaslt_status_invalid_pointer;
    }

    std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    updateTensileData(prob, *data);

    bool enableEpilogue = prob.epilogue == ROCBLASLT_EPILOGUE_DEFAULT ? false : true;

    // A heuristic query never reaches the tuner; see rocblaslt::OnlineTuner. Nor
    // does a call under a settled key, which replay could not serve.
    auto&      tuner        = rocblaslt::OnlineTuner::getInstance();
    const bool onlineTuning = lookup == SolutionLookup::PerDispatch && tuningKey && tuner.enabled()
                              && onlineTunable(prob) && !tuner.settled(*tuningKey);

    const OnlineLookup  onlineLookup{&prob, tuningKey};
    const OnlineLookup* online = onlineTuning ? &onlineLookup : nullptr;

    bool ruledOut  = false;
    auto solutions = getSolutions(prob,
                                  library,
                                  hardware,
                                  data->problem,
                                  enableEpilogue,
                                  requestedAlgoCount,
                                  data->mxScaleNeed,
                                  &ruledOut,
                                  online);

    // when there is no solution for xfloat32, fallback comput_type to fp32
    if(solutions.size() == 0 && prob.compute_type == rocblaslt_compute_f32_fast_xf32)
    {
        log_api(__func__, "no xf32 solutions found, try to fallback fp32");
        data->problem.setF32XdlMathOp(rocisa::DataType::Float);
        bool fallbackRuledOut = false;

        solutions = getSolutions(prob,
                                 library,
                                 hardware,
                                 data->problem,
                                 enableEpilogue,
                                 requestedAlgoCount,
                                 data->mxScaleNeed,
                                 &fallbackRuledOut,
                                 online);
        ruledOut  = solutions.empty() && (ruledOut || fallbackRuledOut);
    }
    if(solutionLookupMissForTest() != rocblaslt_testing_solution_lookup_miss_none)
        solutions.clear();
    if(layoutRuledOut)
        *layoutRuledOut = ruledOut;

    auto algoCount = min(static_cast<size_t>(requestedAlgoCount), solutions.size());
    memset(heuristicResultsArray, 0, sizeof(rocblaslt_matmul_heuristic_result) * algoCount);

    if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
    {
        std::ostringstream msg;
        for(size_t i = 0; i < algoCount; ++i)
        {
            auto& solution = solutions[i];
            msg << "getBestSolutions(): sol-idx = " << solution->index << ", (require TENSILE_DB set 0x2|0x4) sol-tag = " << solution->matchingTag() << std::endl;
        }
        log_info(__func__, msg.str());
    }

    _convertToHeuristicResultArray(solutions,
                                   requestedAlgoCount,
                                   heuristicResultsArray,
                                   returnAlgoCount,
                                   maxWorkSpaceBytes,
                                   data->problem,
                                   *hardware);

    return rocblaslt_status_success;
}

namespace
{
    std::atomic<int> g_lastGetAllSearchType{-1};
}

extern "C" HIPBLASLT_EXPORT void rocblaslt_testing_reset_last_get_all_search_type_for_test()
{
    g_lastGetAllSearchType.store(-1, std::memory_order_relaxed);
}

extern "C" HIPBLASLT_EXPORT int rocblaslt_testing_last_get_all_search_type_for_test()
{
    return g_lastGetAllSearchType.load(std::memory_order_relaxed);
}

template <typename MyProblem>
rocblaslt_status getAllSolutions(MyProblem&                                      prob,
                                 rocblaslt_handle                                handle,
                                 std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                 size_t                                          maxWorkSpaceBytes,
                                 rocblaslt_mx_scale_need                         mxScaleNeed,
                                 TensileLite::SolutionLibrarySearchType          searchType)
{
    g_lastGetAllSearchType.store(static_cast<int>(searchType), std::memory_order_relaxed);
    log_api(__func__, "Entering function");
    if(solutionLookupMissForTest() == rocblaslt_testing_solution_lookup_miss_all)
    {
        heuristicResults.clear();
        return rocblaslt_status_success;
    }

    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    // auto &adapter =
    static_cast<void>(get_library_and_adapter(&library, &deviceProp, &hardware, handle->device));

    if(!library)
    {
        return rocblaslt_status_invalid_pointer;
    }

    std::string deviceFullString(deviceProp->gcnArchName);
    std::string deviceString = deviceFullString.substr(0, deviceFullString.find(":"));

    std::set<std::shared_ptr<TensileLite::ContractionSolution>> solutions;
    std::shared_ptr<void>                                       tensile_prob;

    if constexpr(std::is_same<MyProblem, TensileLite::ContractionProblemGemm>::value)
    {
        solutions = library->findAllSolutions(prob, *hardware, searchType);
    }
    else if constexpr(std::is_same<MyProblem, TensileLite::ContractionProblemGroupedGemm>::value)
    {
        solutions = library->findAllSolutionsGroupedGemm(prob.gemms, *hardware, searchType);
    }
    log_api(__func__, "Found hardware solutions: ", solutions.size());

    // when there is no solution for xfloat32, fallback comput_type to fp32
    if(solutions.size() == 0 && prob.f32XdlMathOp() == rocisa::DataType::XFloat32)
    {
        prob.setF32XdlMathOp(rocisa::DataType::Float);
        if constexpr(std::is_same<MyProblem, TensileLite::ContractionProblemGemm>::value)
        {
            solutions = library->findAllSolutions(prob, *hardware, searchType);
        }
        else if constexpr(std::is_same<MyProblem,
                                       TensileLite::ContractionProblemGroupedGemm>::value)
        {
            solutions = library->findAllSolutionsGroupedGemm(prob.gemms, *hardware, searchType);
        }
    }

    heuristicResults.resize(solutions.size());

    // findAllSolutions() returns a std::set of solution pointers, whose iteration order is not
    // stable across processes. Callers index into the returned vector, so flatten the set by
    // durable solution index to keep the result reproducible.
    std::vector<std::shared_ptr<TensileLite::ContractionSolution>> orderedSolutions(
        solutions.begin(), solutions.end());
    std::sort(orderedSolutions.begin(),
              orderedSolutions.end(),
              [](const std::shared_ptr<TensileLite::ContractionSolution>& lhs,
                 const std::shared_ptr<TensileLite::ContractionSolution>& rhs) {
                  return lhs->index < rhs->index;
              });

    int i                 = 0;
    int duplicated_counts = 0;
    for(auto solution : orderedSolutions)
    {
        if(!mxScaleLayoutFits(mxScaleNeed, *solution))
            continue;
        // Only check for ContractionProblemGemm (grouped gemm doesn't use batchMode)
        if constexpr(std::is_same<MyProblem, TensileLite::ContractionProblemGemm>::value)
        {
            if(isCustomKernelForPointerArray(prob, *solution))
            {
                if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                {
                    std::ostringstream msg;
                    msg << "Skipping custom kernel " << solution->customKernel.name
                        << " - does not support batch_mode=POINTER_ARRAY" << std::endl;
                    log_info(__func__, msg.str());
                }
                continue;
            }
            if(!peerDKernelFits(prob.outputPeerD(), *solution))
                continue;
        }

        //workaround: findAllSolutions should get all solutions without duplications.
        //Sorting by index makes duplicates adjacent, so only the last kept entry can match.
        if(i > 0 && rocblaslt::algo::buildIndex(heuristicResults[i - 1].algo) == solution->index)
        {
            ++duplicated_counts;
            continue;
        }
        memset(&heuristicResults[i], 0, sizeof(rocblaslt_matmul_heuristic_result));
        rocblaslt::algo::setSolution(
            heuristicResults[i].algo, solution->index, storedUidOf(*solution));
        rocblaslt::algo::setMaxWorkspaceBytes(heuristicResults[i].algo, maxWorkSpaceBytes);
        heuristicResults[i].state                    = rocblaslt_status_success;
        if constexpr(std::is_same<MyProblem, TensileLite::ContractionProblemGemm>::value)
            heuristicResults[i].workspaceSize = solution->requiredWorkspaceSize(prob, *hardware);
        else
            heuristicResults[i].workspaceSize = 0;

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
        {
            std::ostringstream msg;
            msg << "getAllSolutions(): sol-idx = " << solution->index << ", (require TENSILE_DB set 0x2|0x4) sol-tag = " << solution->matchingTag() << std::endl;
            log_info(__func__, msg.str());
        }

        i++;
    }
    heuristicResults.resize(i);
    log_api(__func__, "Final hardware solutions: ", heuristicResults.size());
    log_api(__func__, "Leaving function, duplicated counts: ", duplicated_counts);

    return rocblaslt_status_success;
}

rocblaslt_status getAllSolutions(RocblasltContractionProblem&                    prob,
                                 rocblaslt_handle                                handle,
                                 std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                 size_t                                          maxWorkSpaceBytes,
                                 TensileLite::SolutionLibrarySearchType          searchType)
{
    if(auto status = validateFp8InputEncoding(handle, prob); status != rocblaslt_status_success)
    {
        heuristicResults.clear();
        return status;
    }

#ifdef HIPBLASLT_USE_ROCROLLER
    if(useRocRoller(handle, prob))
        return getAllSolutionsRocRoller(prob, handle, heuristicResults, maxWorkSpaceBytes);
#else
    if(useRocRoller(handle, prob))
    {
        std::vector<RocRollerSelectedTile>             rankedTiles;
        rocblaslt_status                               status
            = rankRocRollerSelectedTiles(prob, handle->device, handle->properties, rankedTiles);
        if(status != rocblaslt_status_success)
            return status;
        std::vector<rocblaslt_matmul_heuristic_result> ranked(rankedTiles.size());
        int                                            count = 0;
        if(!ranked.empty())
            status = getRocRollerSelectedSolutions(
                handle, prob, -1, ranked.data(), maxWorkSpaceBytes, &count, nullptr, &rankedTiles);
        if(status != rocblaslt_status_success)
            return status;
        ranked.resize(static_cast<size_t>(std::max(count, 0)));
        heuristicResults = std::move(ranked);
        return rocblaslt_status_success;
    }
#endif
    auto tensile_prob = ConstructTensileProblem(prob);
    return getAllSolutions(tensile_prob,
                           handle,
                           heuristicResults,
                           maxWorkSpaceBytes,
                           rocblaslt_mx_scale_need_for(prob.scaleAType, prob.scaleBType),
                           searchType);
}

rocblaslt_status getAllSolutions(std::vector<RocblasltContractionProblem>&       probs,
                                 rocblaslt_handle                                handle,
                                 std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                 size_t                                          maxWorkSpaceBytes,
                                 TensileLite::SolutionLibrarySearchType          searchType)
{
    TensileLite::ContractionProblemGroupedGemm tensile_probs;
    for(int i = 0; i < probs.size(); i++)
    {
        tensile_probs.gemms.push_back(ConstructTensileProblem(probs[i]));
        tensile_probs.gemms[i].setGroupedGemm(true);
    }
    return getAllSolutions(tensile_probs,
                           handle,
                           heuristicResults,
                           maxWorkSpaceBytes,
                           groupedMxScaleNeed(probs),
                           searchType);
}

rocblaslt_status getAllSolutions(std::shared_ptr<void>                           gemmData,
                                 rocblaslt_handle                                handle,
                                 rocblaslt::RocGemmType                          gemmType,
                                 std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                 size_t                                          maxWorkSpaceBytes,
                                 TensileLite::SolutionLibrarySearchType          searchType)
{
    rocblaslt_status status = rocblaslt_status_success;
    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
#ifndef HIPBLASLT_USE_ROCROLLER
        if(gemmDataUsesRocRoller(handle, data))
        {
            RocblasltContractionProblem prob = data->selectionProblem();
            prob.workspaceSize               = maxWorkSpaceBytes;
            return getAllSolutions(prob, handle, heuristicResults, maxWorkSpaceBytes, searchType);
        }
#endif
        status = getAllSolutions(data->problem,
                                 handle,
                                 heuristicResults,
                                 maxWorkSpaceBytes,
                                 data->mxScaleNeed,
                                 searchType);
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        std::shared_ptr<TensileDataGroupedGemm> data
            = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        status = getAllSolutions(data->problem,
                                 handle,
                                 heuristicResults,
                                 maxWorkSpaceBytes,
                                 data->mxScaleNeed,
                                 searchType);
    }
    else
    {
        log_api(__func__, "Invalid gemm type", static_cast<int>(gemmType));
        status = rocblaslt_status_not_implemented;
    }
    return status;
}

using GemmMasterLibraryPtr
    = std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>;

static rocblaslt_status validateGemmLibraryAndHardware(const GemmMasterLibraryPtr&            library,
                                                       const std::shared_ptr<TensileLite::Hardware>& hardware,
                                                       const char* caller,
                                                       const char* nullHardwareMessage)
{
    if(!library)
        return rocblaslt_status_invalid_pointer;
    if(!hardware)
    {
        log_error(caller, nullHardwareMessage);
        return rocblaslt_status_invalid_pointer;
    }
    return rocblaslt_status_success;
}

/**
 * Build the heuristic result for a solution looked up by index or by UID. The
 * algo carries the solution's build index, which is what every later call on the
 * algo runs, and the solution's SolutionUID, or none for a solution without one.
 *
 * Args:
 *     solution: The solution found in the library.
 *     maxWorkSpaceBytes: Workspace limit recorded in the algo.
 *
 * Returns:
 *     A successful result whose algo names the solution.
 *
 * Raises:
 *     None.
 */
static rocblaslt_matmul_heuristic_result
    makeIndexAlgoResult(const TensileLite::ContractionSolution& solution, size_t maxWorkSpaceBytes)
{
    rocblaslt_matmul_heuristic_result result;
    memset(&result, 0, sizeof(rocblaslt_matmul_heuristic_result));
    rocblaslt::algo::setSolution(result.algo, solution.index, storedUidOf(solution));
    rocblaslt::algo::setMaxWorkspaceBytes(result.algo, maxWorkSpaceBytes);
    result.state         = rocblaslt_status_success;
    result.workspaceSize = 0;
    return result;
}

rocblaslt_status
    getSolutionsFromIndex(rocblaslt_handle                                handle,
                          std::vector<int>&                               solutionIndex,
                          std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                          size_t                                          maxWorkSpaceBytes)
{
    GemmMasterLibraryPtr                   library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

    if(rocblaslt_status const st = validateGemmLibraryAndHardware(
           library,
           hardware,
           __func__,
           "Tensile Hardware is null; cannot resolve solution indices (library not "
           "initialized for this device?)");
       st != rocblaslt_status_success)
        return st;

    bool isOutOfBound = false;
    int  i            = 0;
    for(auto index : solutionIndex)
    {
#ifdef HIPBLASLT_USE_ROCROLLER
        if(index < 0)
        {
            isOutOfBound = false;
            getRocRollerSolutionsFromIndex(handle, index, heuristicResults, maxWorkSpaceBytes);
            continue;
        }

#endif
        auto solution = library->getSolutionByIndex(*hardware, index);
        if(!solution)
        {
            isOutOfBound = true;
            continue;
        }
        i++;
        heuristicResults.push_back(makeIndexAlgoResult(*solution, maxWorkSpaceBytes));
    }
    if(isOutOfBound)
        return rocblaslt_status_invalid_value;
    return rocblaslt_status_success;
}

rocblaslt_status
    getSolutionsFromUid(rocblaslt_handle                                handle,
                        const std::vector<uint64_t>&                    solutionUid,
                        std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                        size_t                                          maxWorkSpaceBytes)
{
    GemmMasterLibraryPtr                   library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

    if(rocblaslt_status const st = validateGemmLibraryAndHardware(
           library,
           hardware,
           __func__,
           "Tensile Hardware is null; cannot resolve solution UIDs (library not "
           "initialized for this device?)");
       st != rocblaslt_status_success)
        return st;

    // Without a usable map no UID can resolve on this device, which a caller
    // must be able to tell from a UID that is not in this build.
    const rocblaslt_status mapStatus = uidMapStatusForDevice(*library, handle->device);
    if(mapStatus == rocblaslt_status_not_supported)
    {
        log_error(__func__,
                  "no SolutionUID map loaded from",
                  library->uidMappingPath.empty() ? std::string("(no lazy-load library)")
                                                  : library->uidMappingPath);
        return mapStatus;
    }
    if(mapStatus != rocblaslt_status_success)
    {
        log_error(__func__,
                  "the SolutionUID map",
                  library->uidMappingPath,
                  "is for",
                  rocblaslt::uidMappingArch(library->uidMappingPath),
                  "and cannot resolve UIDs for a",
                  rocblaslt_internal_get_arch_name(handle->device),
                  "device");
        return mapStatus;
    }

    // A UID the library does not know does not stop the others: a caller that
    // passes several still gets every solution it can have, and learns of the
    // rest from the status. Zero is never a stored UID, so it is unknown too.
    bool hasUnknownUid = false;
    for(auto uid : solutionUid)
    {
        auto solution = library->getSolutionByUid(*hardware, uid);
        if(!solution)
        {
            hasUnknownUid = true;
            continue;
        }
        heuristicResults.push_back(makeIndexAlgoResult(*solution, maxWorkSpaceBytes));
    }
    if(hasUnknownUid)
        return rocblaslt_status_invalid_value;
    return rocblaslt_status_success;
}

rocblaslt_status solutionUidMapStatus(rocblaslt_handle handle)
{
    GemmMasterLibraryPtr                   library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;
    get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);
    if(!library || !hardware)
        return rocblaslt_status_invalid_pointer;
    return uidMapStatusForDevice(*library, handle->device);
}

template <typename MyProblem, typename Inputs, typename Tuning>
rocblaslt_status isSolutionSupported(rocblaslt_handle        handle,
                                     MyProblem&              tensile_prob,
                                     Inputs&                 inputs,
                                     rocblaslt_matmul_algo*  algo,
                                     const Tuning*           tuning,
                                     size_t*                 workspaceSizeInBytes,
                                     rocblaslt_mx_scale_need mxScaleNeed,
                                     bool                    routedToRocRoller = false)
{
    GemmMasterLibraryPtr                   library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

    if(rocblaslt_status const st = validateGemmLibraryAndHardware(
           library,
           hardware,
           __func__,
           "Tensile Hardware is null; cannot evaluate solution support (library not "
           "initialized for this device?)");
       st != rocblaslt_status_success)
        return st;

    *workspaceSizeInBytes = 0;

    const int32_t solutionIndex = rocblaslt::algo::buildIndex(*algo);
    // don't overwrite data->algoIndex = solutionIndex; here
    if constexpr(std::is_same<MyProblem, TensileLite::ContractionProblemGemm>::value)
    {
        auto solution = library->getSolutionByIndex(tensile_prob, *hardware, solutionIndex);
        if(!solution)
        {
            std::ostringstream msg;
            msg << "getSolutionByIndex returned null for index " << solutionIndex
                << " (solution missing from library map; check Tensile packaging or version "
                   "skew)";
            log_error(__func__, msg.str());
            return rocblaslt_status_invalid_value;
        }

        if(auto st = checkMxScaleLayout(__func__, mxScaleNeed, *solution);
           st != rocblaslt_status_success)
            return st;
        if(routedToRocRoller)
        {
            if(auto st = requireCheckedInRocRollerSolution(__func__, *solution);
               st != rocblaslt_status_success)
                return st;
        }
        if(auto st = checkPeerDKernelMatch(__func__, tensile_prob.outputPeerD(), *solution);
           st != rocblaslt_status_success)
            return st;

        if(isCustomKernelForPointerArray(tensile_prob, *solution))
        {
            log_error(__func__, "custom kernels do not support batch_mode=POINTER_ARRAY");
            return rocblaslt_status_invalid_value;
        }

        if(tuning)
        {
            tensile_prob.setParams().setGSU(tuning->gsu);
            tensile_prob.setParams().setWgm(tuning->wgm);
            std::stringstream ss;
            if(!solution->checkInternalArgumentsSupport(tensile_prob, ss, true))
            {
                tensile_prob.setParams().resetInternalArgs();
                log_error(__func__, ss.str().c_str());
                return rocblaslt_status_invalid_value;
            }
        }
        else
        {
            tensile_prob.setParams().resetInternalArgs();
        }

        // cu-fallback detection
        bool isCUFallback = solution->isFallbackForHW(*hardware);
        if(isCUFallback)
        {
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            {
                std::ostringstream msg;
                msg << "The solution is a cu-fallback for current HW. Use XCC=1 for predicate."
                    << std::endl;
                log_info(__func__, msg.str());
            }
        }
        // set this flag for SW predicate
        tensile_prob.setParams().setFallbackStatus(isCUFallback);

        tensile_prob.setWorkspaceSize(rocblaslt::algo::maxWorkspaceBytes(*algo));
        TensileLite::Task task(*hardware, tensile_prob, *solution);
        if(!rocblaslt::runsOnHardware(*library, *solution, tensile_prob, *hardware))
        {
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            {
                std::ostringstream msg;
                msg << "Hardware match: " << solution->description();
                solution->hardwarePredicate->debugEval(*hardware, msg);
                msg << std::endl;
                log_info(__func__, msg.str());
            }
            log_error(__func__, "Solution is not supported");
            return rocblaslt_status_invalid_value;
        }
        // Under USO, the same predicate findTopSolutions uses: problem, task,
        // StreamK dynamic-queue, uniform summation order (Synchronizer pointer
        // is checked only at launch, which throws if it is missing). With USO
        // off, retain the original filters and independently require device-scalar capability.
        bool swMatch;
        if(tensile_prob.getParams().uniformSummationOrder() == 1)
        {
            swMatch = TensileLite::softwarePredicate(TensileLite::SolutionLibrarySearchType::DEFAULT,
                                                     task,
                                                     *hardware,
                                                     *solution,
                                                     tensile_prob);
        }
        else
        {
            swMatch = (*solution->problemPredicate)(tensile_prob)
                      && (*solution->taskPredicate)(task)
                      && solution->deviceScalarAlphaSupported(tensile_prob);
        }
        if(!swMatch)
        {
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            {
                std::ostringstream msg;
                msg << "Software match: " << solution->description();
                solution->problemPredicate->debugEval(tensile_prob, msg);
                solution->taskPredicate->debugEval(task, msg);
                msg << std::endl;
                log_info(__func__, msg.str());
            }

            log_error(__func__, "Solution is not supported");
            return rocblaslt_status_invalid_value;
        }
        if(solution->rocRollerStreamKHasDataParallelTiles(tensile_prob, *hardware))
        {
            log_error(__func__,
                      "rocRoller Stream-K solution would run data-parallel tiles for this "
                      "problem; not supported");
            return rocblaslt_status_invalid_value;
        }
        *workspaceSizeInBytes = solution->requiredWorkspaceSize(tensile_prob, *hardware);
    }
    else if constexpr(std::is_same<MyProblem, TensileLite::ContractionProblemGroupedGemm>::value)
    {
        auto solution
            = library->getSolutionByIndex(tensile_prob.gemms[0], *hardware, solutionIndex);
        if(!solution)
        {
            std::ostringstream msg;
            msg << "getSolutionByIndex returned null for grouped gemm, index " << solutionIndex
                << " (solution missing from library map; check Tensile packaging or version "
                   "skew)";
            log_error(__func__, msg.str());
            return rocblaslt_status_invalid_value;
        }
        // Only grouped solutions run grouped problems. Rejecting the rest here skips the
        // workspace sizing below, which walks every group for each candidate solution.
        if(!solution->problemType.groupedGemm
           || !rocblaslt::runsOnHardware(*library, *solution, tensile_prob.gemms[0], *hardware))
        {
            log_error(__func__, "Solution is not supported");
            return rocblaslt_status_invalid_value;
        }
        if(auto st = checkMxScaleLayout(__func__, mxScaleNeed, *solution);
           st != rocblaslt_status_success)
            return st;
        if(!solution->deviceScalarAlphaSupported(tensile_prob.gemms))
        {
            log_error(__func__, "Unsupported or mixed grouped device scalar alpha modes.");
            return rocblaslt_status_invalid_value;
        }
        // Workspace sizing for a clustered StreamK solution throws on a grouped
        // problem. That rejection has to stay a skipped candidate: the throw
        // would escape this search and fail the heuristic, including solutions
        // already found.
        if(solution->usesStreamKSpatialCluster())
        {
            log_error(__func__, "StreamK cluster multicast does not support grouped GEMM");
            return rocblaslt_status_invalid_value;
        }

        if(tuning)
        {
            tensile_prob.gemms[0].setParams().setGSU(tuning->gsu);
            tensile_prob.gemms[0].setParams().setWgm(tuning->wgm);
            std::stringstream ss;
            if(!solution->checkInternalArgumentsSupport(tensile_prob.gemms[0], ss, true))
            {
                tensile_prob.gemms[0].setParams().resetInternalArgs();
                log_error(__func__, ss.str().c_str());
                return rocblaslt_status_invalid_value;
            }
            for(size_t i = 1; i < tensile_prob.gemms.size(); i++)
            {
                tensile_prob.gemms[i].setParams().setGSU(tuning->gsu);
                tensile_prob.gemms[i].setParams().setWgm(tuning->wgm);
            }
        }
        else
        {
            for(size_t i = 0; i < tensile_prob.gemms.size(); i++)
            {
                tensile_prob.gemms[i].setParams().resetInternalArgs();
            }
        }

        bool isSupported  = true;
        bool isNormalGemm = true;
        // cu-fallback detection
        bool isCUFallback = solution->isFallbackForHW(*hardware);
        if(isCUFallback)
        {
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            {
                std::ostringstream msg;
                msg << "The solution is a cu-fallback for current HW. Use XCC=1 for predicate."
                    << std::endl;
                log_info(__func__, msg.str()); // will set status in the for-loop below
            }
        }
        auto problemWs = solution->requiredWorkspaceSizeGroupedGemm(tensile_prob.gemms, *hardware);
        for(int i = 0; i < tensile_prob.gemms.size(); i++)
        {
            tensile_prob.gemms[i].setWorkspaceSize(rocblaslt::algo::maxWorkspaceBytes(*algo));
            tensile_prob.gemms[i].setWorkspaceSizeGroupedGemm(problemWs);
            tensile_prob.gemms[i].setGroupedGemmCount(tensile_prob.gemms.size());
            // setGroupedGemm(true) feeds the grouped-GEMM branch of
            // uniformSummationOrderSupported(), but it persists on the caller's
            // problem, so guard it to leave USO-off selection unchanged.
            if(tensile_prob.gemms[i].getParams().uniformSummationOrder() == 1)
                tensile_prob.gemms[i].setGroupedGemm(true);
            // set this flag for SW predicate
            tensile_prob.gemms[i].setParams().setFallbackStatus(isCUFallback);
        }
        for(int i = 0; i < tensile_prob.gemms.size(); i++)
        {
            TensileLite::Task task(*hardware, tensile_prob.gemms[i], *solution);
            // With uniform summation order off, the filter stays
            // hardwarePredicate && problemPredicate, no taskPredicate.
            bool match
                = rocblaslt::runsOnHardware(*library, *solution, tensile_prob.gemms[i], *hardware);
            if(match)
            {
                if(tensile_prob.gemms[i].getParams().uniformSummationOrder() == 1)
                    match = TensileLite::softwarePredicate(
                        TensileLite::SolutionLibrarySearchType::DEFAULT,
                        task,
                        *hardware,
                        *solution,
                        tensile_prob.gemms[i]);
                else
                    match = (*solution->problemPredicate)(tensile_prob.gemms[i]);
            }
            if(!match)
            {
                if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
                {
                    std::ostringstream msg;
                    msg << "Match " << "[" << i << "]: " << solution->description();
                    solution->problemPredicate->debugEval(tensile_prob.gemms[i], msg);
                    solution->taskPredicate->debugEval(task, msg);
                    msg << std::endl;
                    log_info(__func__, msg.str());
                }
                isSupported = false;
            }
        }
        if(!isSupported)
        {
            log_error(__func__, "Solution is not supported");
            return rocblaslt_status_invalid_value;
        }
        *workspaceSizeInBytes = problemWs;
    }
    return rocblaslt_status_success;
}

rocblaslt_status isSolutionSupported(rocblaslt_handle             handle,
                                     RocblasltContractionProblem& prob,
                                     std::shared_ptr<void>        gemmData,
                                     rocblaslt_matmul_algo*       algo,
                                     size_t*                      workspaceSizeInBytes)
{
#ifdef HIPBLASLT_USE_ROCROLLER
    if(useRocRoller(handle, prob))
        return isRocRollerSolutionSupported(handle, prob, algo, workspaceSizeInBytes);
#endif
    std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    updateTensileData(prob, *data);
    rocblaslt::RocTuningV2* tuning = nullptr;
    return isSolutionSupported(handle,
                               data->problem,
                               prob,
                               algo,
                               tuning,
                               workspaceSizeInBytes,
                               rocblaslt_mx_scale_need_for(prob.scaleAType, prob.scaleBType),
#ifndef HIPBLASLT_USE_ROCROLLER
                               useRocRoller(handle, prob)
#else
                               false
#endif
    );
}

rocblaslt_status isSolutionSupportedNoMutation(rocblaslt_handle                   handle,
                                               const RocblasltContractionProblem& prob,
                                               std::shared_ptr<void>              gemmData,
                                               rocblaslt_matmul_algo*             algo,
                                               size_t* workspaceSizeInBytes)
{
#ifdef HIPBLASLT_USE_ROCROLLER
    if(useRocRoller(handle, prob))
    {
        RocblasltContractionProblem probe = prob;
        return isRocRollerSolutionSupported(handle, probe, algo, workspaceSizeInBytes);
    }
#endif

    std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    TensileDataRestore               restore(*data);
    RocblasltContractionProblem      probe = prob;
    return isSolutionSupported(handle, probe, gemmData, algo, workspaceSizeInBytes);
}

rocblaslt_status isSolutionSupportedInPlace(rocblaslt_handle                   handle,
                                            const RocblasltContractionProblem& prob,
                                            std::shared_ptr<void>              gemmData,
                                            rocblaslt_matmul_algo*             algo,
                                            size_t*                            workspaceSizeInBytes)
{
#ifdef HIPBLASLT_USE_ROCROLLER
    if(useRocRoller(handle, prob))
        return isSolutionSupportedNoMutation(handle, prob, gemmData, algo, workspaceSizeInBytes);
#endif

    std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
    updateTensileData(prob, *data);

    // All that the check below sets on the problem.
    const auto params    = data->problem.getParams();
    const auto workspace = data->problem.workspaceSize();
    auto       restore   = [&] {
        data->problem.setParams() = params;
        data->problem.setWorkspaceSize(workspace);
    };

    RocblasltContractionProblem inputs = prob;
    rocblaslt::RocTuningV2*     tuning = nullptr;
    try
    {
        const rocblaslt_status status
            = isSolutionSupported(handle,
                                  data->problem,
                                  inputs,
                                  algo,
                                  tuning,
                                  workspaceSizeInBytes,
                                  rocblaslt_mx_scale_need_for(prob.scaleAType, prob.scaleBType),
#ifndef HIPBLASLT_USE_ROCROLLER
                                  useRocRoller(handle, prob)
#else
                                  false
#endif
            );
        restore();
        return status;
    }
    catch(...)
    {
        restore();
        throw;
    }
}

template <typename T>
void setRestrictions(TensileLite::ContractionProblemGemm& tensile_prob,
                     const T*                             alpha,
                     const T*                             beta)
{
    tensile_prob.setAlphaRestriction(TensileLite::toScalarValueEnum(*alpha));
    tensile_prob.setBetaRestriction(TensileLite::toScalarValueEnum(*beta));
}

// Centralized type dispatch: maps rocisa::DataType to a pointer tag.
template <typename F>
rocblaslt_status dispatchByComputeType(rocisa::DataType dt, F&& f)
{
    switch(dt)
    {
    case rocisa::DataType::Float:
        return f(static_cast<float*>(nullptr));
    case rocisa::DataType::Double:
        return f(static_cast<double*>(nullptr));
    case rocisa::DataType::Int32:
        return f(static_cast<int32_t*>(nullptr));
    case rocisa::DataType::ComplexFloat:
        return f(static_cast<hipblaslt_complex_float*>(nullptr));
    case rocisa::DataType::ComplexDouble:
        return f(static_cast<hipblaslt_complex_double*>(nullptr));
    case rocisa::DataType::Half:
        return f(static_cast<hipblasLtHalf*>(nullptr));
    default:
        return rocblaslt_status_not_implemented;
    }
}

template <typename Tuning>
rocblaslt_status isSolutionSupported(rocblaslt_handle              handle,
                                     const rocblaslt::RocGemmType& gemmType,
                                     std::shared_ptr<void>         gemmData,
                                     rocblaslt_matmul_algo&        algo,
                                     const Tuning*                 tuning,
                                     size_t&                       workspaceSizeInBytes)
{
    if(!gemmData)
        return rocblaslt_status_invalid_pointer;
    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        auto data = std::static_pointer_cast<TensileDataGemm>(gemmData);
        if(!data)
            return rocblaslt_status_invalid_pointer;

        auto checkSupportForTypeTag = [&](auto tag) -> rocblaslt_status {
            using T = std::remove_pointer_t<decltype(tag)>;

            const T* a = std::get_if<T>(&data->inputs.alpha);
            const T* b = std::get_if<T>(&data->inputs.beta);
            if(!a || !b)
                return rocblaslt_status_not_implemented;

            setRestrictions<T>(data->problem, a, b);

            return isSolutionSupported(handle,
                                       data->problem,
                                       data->inputs,
                                       &algo,
                                       tuning,
                                       &workspaceSizeInBytes,
                                       data->mxScaleNeed,
#ifndef HIPBLASLT_USE_ROCROLLER
                                       gemmDataUsesRocRoller(handle, data)
#else
                                       false
#endif
            );
        };

        return dispatchByComputeType(data->problem.computeType(), checkSupportForTypeTag);
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        auto data = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        if(!data)
            return rocblaslt_status_invalid_pointer;

        if(data->problem.gemms.empty())
            return rocblaslt_status_invalid_size;

        const rocisa::DataType dt = data->problem.gemms[0].computeType();

        // If mixed compute types are unsupported, enforce uniformity.
        for(const auto& p : data->problem.gemms)
        {
            if(p.computeType() != dt)
                return rocblaslt_status_not_implemented;
        }

        auto checkGroupedSupportForTypeTag = [&](auto tag) -> rocblaslt_status {
            using T = std::remove_pointer_t<decltype(tag)>;

            if(data->problem.gemms.size() != data->inputs.grouped.size())
                return rocblaslt_status_invalid_size;

            for(size_t i = 0; i < data->problem.gemms.size(); ++i)
            {
                TensileLite::ContractionProblemGemm&  prob = data->problem.gemms[i];
                const TensileLite::ContractionInputs& in   = data->inputs.grouped[i];

                const T* a = std::get_if<T>(&in.alpha);
                const T* b = std::get_if<T>(&in.beta);
                if(!a || !b)
                    return rocblaslt_status_not_implemented;

                setRestrictions<T>(prob, a, b);
            }

            return isSolutionSupported(handle,
                                       data->problem,
                                       data->inputs,
                                       &algo,
                                       tuning,
                                       &workspaceSizeInBytes,
                                       data->mxScaleNeed);
        };

        return dispatchByComputeType(dt, checkGroupedSupportForTypeTag);
    }
    return rocblaslt_status_not_implemented;
}

rocblaslt_status getBestSolutions(rocblaslt_handle       handle,
                                  rocblaslt::RocGemmType gemmType,
                                  std::shared_ptr<void>  gemmData,
                                  const size_t           workspaceBytes,
                                  const int              requestedAlgoCount,
                                  std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                  bool*                                           layoutRuledOut)
{
    log_api(__func__, "Entering function");
    if(layoutRuledOut)
        *layoutRuledOut = false;

    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    // auto &adapter =
    static_cast<void>(get_library_and_adapter(&library, &deviceProp, &hardware, handle->device));

    if(!library)
    {
        return rocblaslt_status_invalid_pointer;
    }

    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
#ifndef HIPBLASLT_USE_ROCROLLER
        if(gemmDataUsesRocRoller(handle, data))
            return rocRollerSelectedSolutionsVector(handle,
                                                       data->selectionProblem(),
                                                       requestedAlgoCount,
                                                       workspaceBytes,
                                                       heuristicResults,
                                                       layoutRuledOut);
#endif
        data->problem.setWorkspaceSize(workspaceBytes);
        bool ruledOut  = false;
        auto solutions = getSolutions(data->inputs,
                                      library,
                                      hardware,
                                      data->problem,
                                      data->enableEpilogue,
                                      requestedAlgoCount,
                                      data->mxScaleNeed,
                                      &ruledOut);

        // when there is no solution for xfloat32, fallback comput_type to fp32
        if(solutions.size() == 0 && data->problem.f32XdlMathOp() == rocisa::DataType::XFloat32)
        {
            data->problem.setF32XdlMathOp(rocisa::DataType::Float);
            bool fallbackRuledOut = false;

            solutions = getSolutions(data->inputs,
                                     library,
                                     hardware,
                                     data->problem,
                                     data->enableEpilogue,
                                     requestedAlgoCount,
                                     data->mxScaleNeed,
                                     &fallbackRuledOut);
            ruledOut  = solutions.empty() && (ruledOut || fallbackRuledOut);
        }
        if(layoutRuledOut)
            *layoutRuledOut = ruledOut;

        auto algoCount       = min(static_cast<size_t>(requestedAlgoCount), solutions.size());
        int  returnAlgoCount = 0;
        heuristicResults.clear();
        heuristicResults.resize(algoCount);

        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
        {
            std::ostringstream msg;
            for(size_t i = 0; i < algoCount; ++i)
            {
                auto& solution = solutions[i];
                msg << "getBestSolutions(): sol-idx = " << solution->index << ", (require TENSILE_DB set 0x2|0x4) sol-tag = " << solution->matchingTag() << std::endl;
            }
            log_info(__func__, msg.str());
        }

        _convertToHeuristicResultArray(solutions,
                                       algoCount,
                                       heuristicResults.data(),
                                       &returnAlgoCount,
                                       workspaceBytes,
                                       data->problem,
                                       *hardware);
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        std::shared_ptr<TensileDataGroupedGemm> data
            = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        for(int i = 0; i < data->problem.gemms.size(); i++)
        {
            data->problem.gemms[i].setWorkspaceSize(workspaceBytes);
            data->problem.gemms[i].setGroupedGemmCount(data->problem.gemms.size());
            // setGroupedGemm(true) feeds the grouped-GEMM branch of
            // uniformSummationOrderSupported(), but it persists on data->problem,
            // so guard it to leave USO-off selection unchanged.
            if(data->problem.gemms[i].getParams().uniformSummationOrder() == 1)
                data->problem.gemms[i].setGroupedGemm(true);
        }

        bool layoutDropped = false;
        auto drop          = [&](auto const& s) {
            if(mxScaleLayoutFits(data->mxScaleNeed, *s))
                return false;
            layoutDropped = true;
            return true;
        };
        TensileLite::SolutionVector<TensileLite::ContractionSolution> solutions;
        if(data->mxScaleNeed != rocblaslt_mx_scale_need::Conflict)
            solutions = rocblaslt_find_top_kept(
                [&](int count) {
                    return library->findTopSolutionsGroupedGemm(
                        data->problem.gemms, *hardware, count);
                },
                requestedAlgoCount,
                drop);
        if(solutions.empty() && layoutDropped)
            log_info(__func__, rocblaslt_mx_scale_mismatch_message(data->mxScaleNeed));
        if(layoutRuledOut)
            *layoutRuledOut
                = solutions.empty()
                  && (layoutDropped || data->mxScaleNeed == rocblaslt_mx_scale_need::Conflict);

        auto algoCount       = min(static_cast<size_t>(requestedAlgoCount), solutions.size());
        int  returnAlgoCount = 0;
        heuristicResults.clear();
        heuristicResults.resize(algoCount);

        _convertToHeuristicResultArray(solutions,
                                       algoCount,
                                       heuristicResults.data(),
                                       &returnAlgoCount,
                                       workspaceBytes,
                                       data->problem.gemms[0],
                                       *hardware);
    }

    return rocblaslt_status_success;
}

std::string getKernelNameFromData(rocblaslt_handle             handle,
                                  const rocblaslt::RocGemmType gemmType,
                                  std::shared_ptr<void>        gemmData)
{
    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                     library;
    std::shared_ptr<hipDeviceProp_t> deviceProp;

    auto adapter = get_library_and_adapter(&library, &deviceProp, nullptr, handle->device);

    if(!library)
    {
        return std::string();
    }

    int                                        gsu = 0;
    int                                        wgm = 0;
    std::vector<TensileLite::KernelInvocation> kernels;

    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
        kernels                               = data->kernels;
        gsu                                   = data->problem.getParams().gsu();
        wgm                                   = data->problem.getParams().wgm();
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        std::shared_ptr<TensileDataGroupedGemm> data
            = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        kernels = data->kernels;
        gsu     = data->problem.gemms[0].getParams().gsu();
        wgm     = data->problem.gemms[0].getParams().wgm();
    }
    std::string kernelName = "";
    if(kernels.empty())
        return kernelName;
    kernelName += kernels[0].kernelName;
    for(size_t i = 1; i < kernels.size(); i++)
    {
        kernelName += "; " + kernels[i].kernelName;
    }
    return kernelName;
}

std::string getSolutionNameFromData(rocblaslt_handle             handle,
                                    const rocblaslt::RocGemmType gemmType,
                                    std::shared_ptr<void>        gemmData)
{
    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

    if(!library)
    {
        return std::string();
    }

    int gsu           = 0;
    int wgm           = 0;
    int solutionIndex = -1;

    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        std::shared_ptr<TensileDataGemm> data = std::static_pointer_cast<TensileDataGemm>(gemmData);
        solutionIndex                         = data->algoIndex;
        gsu                                   = data->problem.getParams().gsu();
        wgm                                   = data->problem.getParams().wgm();
    }
    else if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        std::shared_ptr<TensileDataGroupedGemm> data
            = std::static_pointer_cast<TensileDataGroupedGemm>(gemmData);
        solutionIndex = data->algoIndex;
        gsu           = data->problem.gemms[0].getParams().gsu();
        wgm           = data->problem.gemms[0].getParams().wgm();
    }
    if(solutionIndex == -1)
        return "";

#ifdef HIPBLASLT_USE_ROCROLLER
    if(solutionIndex < 0)
    {
        return rocRollerShortKernelNameFromEncodedSolutionIndex(solutionIndex);
    }
#endif

    auto solution = library->getSolutionByIndex(*hardware, solutionIndex);
    if(!solution)
        return "";

    std::string modifiedString = "";
    if(gsu != solution->sizeMapping.globalSplitU && gsu != 0)
    {
        modifiedString += "GSU: " + std::to_string(gsu);
    }

    if(wgm != solution->sizeMapping.workGroupMapping && wgm != 0)
    {
        if(modifiedString != "")
            modifiedString += ", ";
        modifiedString += "WGM: " + std::to_string(wgm);
    }
    auto solutionName = solution->solutionName;
    if(modifiedString != "")
        solutionName += " (Custom tuning: " + modifiedString + ")";
    return solutionName;
}

std::string getKernelNameFromAlgoIndex(rocblaslt_handle handle, const rocblaslt_matmul_algo& algo)
{
    const int32_t solutionIndex = rocblaslt::algo::buildIndex(algo);

#ifdef HIPBLASLT_USE_ROCROLLER
    if(solutionIndex < 0)
    {
        return rocRollerShortKernelNameFromEncodedSolutionIndex(solutionIndex);
    }
#endif

    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

    if(!library)
    {
        return std::string();
    }

    auto solution = library->getSolutionByIndex(*hardware, solutionIndex);
    return solution ? solution->kernelName : std::string();
}

std::string getSolutionNameFromAlgoIndex(rocblaslt_handle handle, const rocblaslt_matmul_algo& algo)
{
    const int32_t solutionIndex = rocblaslt::algo::buildIndex(algo);

#ifdef HIPBLASLT_USE_ROCROLLER
    if(solutionIndex < 0)
    {
        return rocRollerShortKernelNameFromEncodedSolutionIndex(solutionIndex);
    }
#endif

    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

    if(!library)
    {
        return std::string();
    }

    auto solution = library->getSolutionByIndex(*hardware, solutionIndex);
    return solution ? solution->solutionName : std::string();
}

int getMXScaleFormatFromAlgoIndex(rocblaslt_handle handle, const rocblaslt_matmul_algo& algo)
{
    const int32_t solutionIndex = rocblaslt::algo::buildIndex(algo);
    if(solutionIndex < 0)
        return -1;

    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);
    if(!library)
        return -1;

    auto solution = library->getSolutionByIndex(*hardware, solutionIndex);
    return solution ? solution->problemType.mxScaleFormat : -1;
}

uint64_t getSolutionUidFromAlgoIndex(rocblaslt_handle handle, const rocblaslt_matmul_algo& algo)
{
    const int32_t solutionIndex = rocblaslt::algo::buildIndex(algo);

    // A negative index is not a TensileLite solution. A JIT kernel stores no
    // UID (see storableUid), and without local kernels compiled in nothing
    // resolves the local range: resolveSolutionByIndex would load an unrelated
    // shard for it. A registered local kernel reports the UID it has now, or 0
    // (see storedUidOf).
#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
    const bool unresolvable = solutionIndex < 0 || TensileLite::isJitKernelIndex(solutionIndex);
#else
    const bool unresolvable = solutionIndex < 0 || solutionIndex >= TensileLite::JitKernelIndexBase;
#endif
    if(unresolvable)
        return 0;

    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
                                           library;
    std::shared_ptr<hipDeviceProp_t>       deviceProp;
    std::shared_ptr<TensileLite::Hardware> hardware;

    auto adapter = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);

    // get_library_and_adapter can set the library and then fail to find the hardware.
    if(!library || !hardware)
        return 0;

    auto solution = library->resolveSolutionByIndex(*hardware, solutionIndex);
    if(!solution)
        return 0;
    return storedUidOf(*solution);
}

/***************************************************************
 * ! \brief  Initialize rocblaslt for the current HIP device, to *
 * avoid costly startup time at the first call on that device. *
 ***************************************************************/
extern "C" void rocblaslt_createialize()
{
    static_cast<void>(get_library_and_adapter());
}

/***********************************************************************************
 * Whether Tensile has been initialized for at least one device (used for
 *testing) *
 ***********************************************************************************/
std::atomic_bool& rocblaslt_internal_tensile_is_initialized()
{
    static std::atomic_bool init;
    return init;
}

/***********************************************************************************
 * Templates for backward compatibility with old rocBLASLt API
 ***********************************************************************************/
// clang-format off
#define CREATECOMPATIBILITYFUNCTION(Tuning)                                                    \
    template rocblaslt_status makeArgument<Tuning>(rocblaslt_handle             handle,                        \
                                                   const rocblaslt::RocGemmType gemmType,                      \
                                                   const rocblaslt_matmul_algo& algo,                          \
                                                   const Tuning*                tuning,                        \
                                                   void*                        workspace,                     \
                                                   size_t                       workspaceSizeInBytes,          \
                                                   bool                         useUserArgs,                   \
                                                   hipStream_t                  stream,                        \
                                                   std::shared_ptr<void>        gemmData);                     \
    template rocblaslt_status isSolutionSupported<Tuning>(rocblaslt_handle       handle,                       \
                                                          const rocblaslt::RocGemmType& gemmType,              \
                                                          std::shared_ptr<void>         gemmData,              \
                                                          rocblaslt_matmul_algo&        algo,                  \
                                                          const Tuning*                 tuning,                \
                                                          size_t&                       workspaceSizeInBytes);
// clang-format on
CREATECOMPATIBILITYFUNCTION(rocblaslt::RocTuningV2)

#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
/***********************************************************************************
 * Local kernel library
 ***********************************************************************************/

namespace
{
    using LocalKernelLibrary = TensileLite::LocalKernelLibrary<TensileLite::ContractionProblemGemm,
                                                               TensileLite::ContractionSolution>;
    using LocalKernelSolutions
        = std::vector<std::pair<int, std::shared_ptr<TensileLite::ContractionSolution>>>;
    namespace uks = rocblaslt::local_kernel_store;

    struct LocalKernelPayload
    {
        uks::PayloadRecord record;
        std::vector<int>   indices;
        std::map<int, int> indexByPayloadIndex;
    };

    struct LocalKernelOrigin
    {
        uks::PayloadId id;
        int            payloadIndex = -1;
    };

    // What this process has registered for each scope (see localKernelScope),
    // so that registering or reloading a payload again returns the indices it
    // already has. A payload registered for one scope is registered for
    // another by sharing its solutions, once every one is found to run on that
    // scope's device.
    struct LocalKernelRegistry
    {
        using Key = std::pair<std::string, uks::PayloadId>;

        std::mutex                                 mutex;
        std::map<Key, LocalKernelPayload>          payloads;
        std::unordered_map<int, LocalKernelOrigin> origins;
        // A scope each payload is registered for.
        std::map<uks::PayloadId, std::string> scopeOf;
        // What has been applied of each scope's journal.
        std::map<std::string, uks::JournalCursor> journals;

        // A saved payload skipped because its objects did not verify: their
        // state then, so they are checked again only once it changes, and
        // where its R record starts, to read its mappings again from there
        // once it loads.
        struct Unverified
        {
            std::string        state;
            uks::PayloadRecord record;
            uint64_t           offset = 0;
        };
        std::map<Key, Unverified> unverified;
        // Saved payloads that verified but cannot be registered for their
        // scope's device, with their objects' state then, so they are passed
        // quietly until it changes.
        std::map<Key, std::string> rejected;
        // Where to read a scope's journal again from, because a payload
        // skipped there has been registered since, or a mapping saved there
        // was published without being read back.
        std::map<std::string, uint64_t> rewind;
        // Replays of one scope run one at a time, and take `mutex` only to
        // look up and to publish.
        std::map<std::string, std::mutex> replays;

        // Registers `payload` for `key` unless it is already; requires mutex.
        void add(Key const& key, LocalKernelPayload const& payload)
        {
            if(!payloads.emplace(key, payload).second)
                return;
            scopeOf.emplace(key.second, key.first);
            rejected.erase(key);
            auto skipped = unverified.find(key);
            if(skipped == unverified.end())
                return;
            auto& from = rewind.try_emplace(key.first, skipped->second.offset).first->second;
            from       = std::min(from, skipped->second.offset);
            unverified.erase(skipped);
        }

        // The payload as registered for any scope, or null; requires mutex.
        LocalKernelPayload const* anyScope(uks::PayloadId const& id) const
        {
            auto scope = scopeOf.find(id);
            if(scope == scopeOf.end())
                return nullptr;
            auto found = payloads.find({scope->second, id});
            return found == payloads.end() ? nullptr : &found->second;
        }
    };

    LocalKernelRegistry& localKernelRegistry()
    {
        static LocalKernelRegistry registry;
        return registry;
    }

#ifdef HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST
    // A test-only override of the form <device>=<value>, or {-1, ""}.
    std::pair<int, std::string> localKernelTestOverride(char const* name)
    {
        const char* env   = rocblaslt_secure_getenv_impl(name, rocblaslt_process_is_privileged());
        const char* split = env ? std::strchr(env, '=') : nullptr;
        if(!split || split == env)
            return {-1, {}};
        return {std::atoi(env), split + 1};
    }
#endif

    // A device class as a name, e.g. "gfx942_CU304", "gfx950_CU256_ID75a3" or
    // "gfx1250-strict_CU<n>", or empty if its target is unknown.
    std::string localDeviceClassName(TensileLite::LocalDeviceClass const& kind)
    {
        std::string name = kind.target + "_CU" + std::to_string(kind.computeUnitCount);
        if(kind.pciChipId)
        {
            char id[16];
            std::snprintf(id, sizeof(id), "_ID%04x", unsigned(*kind.pciChipId));
            name += id;
        }
        return kind.target.empty() ? std::string() : name;
    }

    // Names the journal a device's kernels are saved in: the device class its
    // mappings are for (TensileLite::LocalDeviceClass), which is its kernel
    // target, compute unit count and PCI chip ID.
    //
    // In a build with HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST, which is for tests
    // only, HIPBLASLT_LOCAL_KERNEL_TEST_SCOPE=<device>=<name> names one device's
    // scope instead, for tests on machines whose devices are all alike.
    std::string localKernelScope(int device, TensileLite::AMDGPU const& gpu)
    {
#ifdef HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST
        static const auto testScope = localKernelTestOverride("HIPBLASLT_LOCAL_KERNEL_TEST_SCOPE");
        if(device == testScope.first && !testScope.second.empty())
            return testScope.second;
#else
        static_cast<void>(device);
#endif
        return localDeviceClassName(TensileLite::LocalDeviceClass::of(gpu));
    }

    // Fails unless `gpu`, the handle's device, is of the class of the Hardware
    // that hipBLASLt gives every query on its architecture name. Exact
    // matches are found under that Hardware's class, but a device's mappings
    // are made and saved under its own, so on a device of another class they
    // would never be selected.
    //
    // In a build with HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST, which is for tests
    // only, HIPBLASLT_LOCAL_KERNEL_TEST_CU=<device>=<count> gives one device's
    // class that compute unit count here, for tests on machines whose devices
    // are all alike.
    rocblaslt_status checkLocalKernelDevice(rocblaslt_handle handle, TensileLite::AMDGPU const& gpu)
    {
        std::shared_ptr<TensileLite::Hardware> hardware;
        static_cast<void>(get_library_and_adapter(nullptr, nullptr, &hardware, handle->device));
        auto const* queried = dynamic_cast<TensileLite::AMDGPU const*>(hardware.get());
        if(!queried)
            return rocblaslt_status_internal_error;

        auto kind = TensileLite::LocalDeviceClass::of(gpu);
#ifdef HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST
        static const auto testCu = localKernelTestOverride("HIPBLASLT_LOCAL_KERNEL_TEST_CU");
        if(handle->device == testCu.first && !testCu.second.empty())
            kind.computeUnitCount = std::atoi(testCu.second.c_str());
#endif
        auto const queriedKind = TensileLite::LocalDeviceClass::of(*queried);
        if(kind == queriedKind)
            return rocblaslt_status_success;
        log_error(__func__,
                  "local kernels are not supported on this device: it is a",
                  localDeviceClassName(kind),
                  "but hipBLASLt describes its architecture by another device, a",
                  localDeviceClassName(queriedKind));
        return rocblaslt_status_arch_mismatch;
    }

    // Loads a payload shard with all of its solutions parsed, or returns null
    // if it cannot be read or parsed. The loader returns null for most
    // malformed files but lets msgpack's type errors through, which a bad
    // payload must not turn into an internal error.
    std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>
        loadPayloadShard(std::string const& path)
    {
        try
        {
            auto shard = std::dynamic_pointer_cast<
                TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>(
                TensileLite::LoadLibraryFile<TensileLite::ContractionProblemGemm,
                                             TensileLite::ContractionSolution>(path));
            // Indexed parsing returns null for a bad record. Enumeration skips
            // those records, but registration must reject the entire payload.
            if(shard && shard->blobCache)
                for(int index : shard->blobCache->indices())
                    if(!shard->blobCache->get(index))
                    {
                        log_error(__func__, "cannot parse payload solution", path, index);
                        return nullptr;
                    }

            // An indexed shard parses solutions on demand; parse them all first.
            if(shard)
                shard->materializeAllSolutions();
            return shard;
        }
        catch(std::bad_alloc const&)
        {
            throw;
        }
        catch(std::exception const& e)
        {
            log_error(__func__, path, e.what());
            return nullptr;
        }
    }

    std::shared_ptr<TensileLite::AMDGPU> localKernelDevice(int device)
    {
        return std::dynamic_pointer_cast<TensileLite::AMDGPU>(TensileLite::hip::GetDevice(device));
    }

    // Parses a payload, checks that it was built for `gpu`, pins it to that
    // architecture, and points its solutions at `coPath`. The pin is not
    // saved, so a payload loaded from the library is pinned again here.
    bool parseLocalKernelPayload(std::string const&         shardFile,
                                 std::string const&         coPath,
                                 TensileLite::AMDGPU const& gpu,
                                 LocalKernelSolutions*      out)
    {
        out->clear();

        auto shard = loadPayloadShard(shardFile);
        if(!shard)
        {
            log_error(__func__, "cannot load library", shardFile);
            return false;
        }

        LocalKernelSolutions solutions;
        for(auto const& entry : shard->solutions)
        {
            if(!entry.second)
                continue;
            if(!(*entry.second->hardwarePredicate)(gpu))
            {
                log_error(__func__, "library was not built for this device", shardFile);
                return false;
            }
            if(!TensileLite::pinToProcessor(*entry.second, gpu.processor))
            {
                log_error(__func__, "library has an unrecognized hardware predicate", shardFile);
                return false;
            }
            // The file's index is kept as the key; addSolutions takes only unindexed
            // solutions. This shard was parsed for this call, so nothing else shares them.
            entry.second->index = -1;
            solutions.emplace_back(entry.first, entry.second);
        }
        if(solutions.empty())
        {
            log_error(__func__, "library holds no solutions", shardFile);
            return false;
        }

        for(auto const& entry : solutions)
            entry.second->codeObjectFilename = coPath;
        *out = std::move(solutions);
        return true;
    }

    // Loads a parsed payload's code object on the adapter's device, which must
    // be current, and checks that it defines every kernel, so a payload that
    // cannot run there fails before anything is registered.
    bool checkLocalKernelCodeObject(TensileLite::hip::SolutionAdapter& adapter,
                                    std::string const&                 coPath,
                                    LocalKernelSolutions const&        solutions)
    {
        // Loaded at most once per path and without the shipped modules'
        // out-of-memory recovery, so a bad file cannot unload shipped kernels.
        if(adapter.loadLocalCodeObject(coPath) != hipSuccess)
        {
            log_error(__func__, "cannot load code object", coPath);
            return false;
        }

        // Kernels resolve only within their own code object, so every one must
        // be there; otherwise a launch would fail after selection had returned
        // it.
        for(auto const& entry : solutions)
        {
            hipFunction_t function;
            if(adapter.getLocalKernel(function, coPath, entry.second->KernelName()) != hipSuccess)
            {
                log_error(
                    __func__, "code object does not define kernel", entry.second->KernelName());
                return false;
            }
        }
        return true;
    }

    // Whether every kernel of a payload registered for another scope can run
    // on `gpu`, so that it can be registered for gpu's scope as well.
    bool payloadSuits(LocalKernelLibrary const&  localLibrary,
                      LocalKernelPayload const&  payload,
                      TensileLite::AMDGPU const& gpu)
    {
        for(int index : payload.indices)
        {
            auto solution = localLibrary.lookupIndex(index);
            if(!solution || !(*solution->hardwarePredicate)(gpu))
                return false;
        }
        return true;
    }

    struct LoadedPayload
    {
        uks::PayloadRecord   record;
        LocalKernelSolutions solutions;
        // This process may not have registered every payload saved before
        // this one, so its UIDs might be theirs: it keeps none and reserves
        // them (LocalKernelLibrary::addSolutions).
        bool reserveUids = false;
    };

    using UidTaken = std::function<bool(uint64_t)>;

    bool carriesUid(LocalKernelSolutions const& solutions)
    {
        return std::any_of(solutions.begin(), solutions.end(), [](auto const& entry) {
            return entry.second->solutionUid != 0;
        });
    }

    // Whether a payload solution's UID is a shipped solution's, so that it
    // keeps none (LocalKernelLibrary::addSolutions): getAlgosFromUid must find
    // one solution by a UID, in this process and in one that has not
    // registered the payload. Without this architecture's UID map no shipped
    // UID can be ruled out, so every UID counts as taken.
    //
    // Loads the map when `needed`, which is when a payload solution carries a
    // UID, so callers make this before taking registry.mutex.
    UidTaken shippedUidTaken(GemmMasterLibraryPtr const& library,
                             TensileLite::AMDGPU const&  gpu,
                             bool                        needed)
    {
        using Status = TensileLite::MasterSolutionLibrary<
            TensileLite::ContractionProblemGemm>::UidMappingStatus;
        if(!needed || !library || library->uidMappingStatus() != Status::Loaded
           || !rocblaslt::uidMappingServesArch(library->uidMappingPath,
                                               TensileLite::LocalDeviceClass::of(gpu).target))
            return [](uint64_t) { return true; };
        return [library](uint64_t uid) { return library->uidMapping().count(uid) != 0; };
    }

    // Registers the payloads' solutions in one call, so loading many copies
    // the library's snapshot once. Registers all of them or none. A solution
    // keeps its UID unless `uidTaken` or an earlier registered kernel has it.
    // Requires registry.mutex.
    bool publishLocalKernelPayloads(LocalKernelRegistry&              registry,
                                    LocalKernelLibrary&               localLibrary,
                                    std::string const&                scope,
                                    std::vector<LoadedPayload> const& payloads,
                                    UidTaken const&                   uidTaken)
    {
        std::vector<std::shared_ptr<TensileLite::ContractionSolution>> list;
        std::vector<bool>                                              reserve;
        for(auto const& payload : payloads)
            for(auto const& entry : payload.solutions)
            {
                list.push_back(entry.second);
                reserve.push_back(payload.reserveUids);
            }
        if(list.empty())
            return true;

        const auto assigned = localLibrary.addSolutions(list, uidTaken, reserve);
        if(assigned.size() != list.size())
        {
            log_error(__func__, "local kernel index range exhausted");
            return false;
        }

        size_t next = 0;
        for(auto const& loaded : payloads)
        {
            LocalKernelPayload payload;
            payload.record = loaded.record;
            for(auto const& entry : loaded.solutions)
            {
                const int index = assigned[next++];
                payload.indices.push_back(index);
                payload.indexByPayloadIndex[entry.first] = index;
                registry.origins[index]                  = {loaded.record.id, entry.first};
            }
            registry.add({scope, loaded.record.id}, payload);
        }
        return true;
    }

    // Applies the records of the journal for `scope` that this process has not
    // read yet, and sets `added` to the number of kernels registered.
    //
    // A saved payload's objects must still match their names, and its
    // solutions must accept the device. Registration loaded those same bytes
    // and found every kernel, on a device of this scope and with this build,
    // so the code object is not loaded again here: like the shipped library's,
    // it is loaded when one of its kernels first runs. Loading it here would
    // cost every process the load of every saved payload, used or not. A
    // payload this process registered for another scope shares those
    // solutions.
    //
    // A payload that is skipped is skipped with its mappings, and is not
    // checked again until its objects' state changes. One whose objects did
    // not verify, which another process may repair, is then checked again and
    // the journal read again from its record, as it is once this process
    // registers that payload itself. One that verified but cannot be
    // registered for the device is passed quietly until then.
    //
    // Mappings are applied in journal order, the order they were made in
    // across all processes, this one included, for devices of gpu's class.
    // Reading again from an earlier record therefore leaves each key with the
    // journal's last mapping for it. A journal that was replaced is read again
    // from the start.
    //
    // Replays of one scope take turns. Each takes registry.mutex, which device
    // initialization and registration also take, only to look up what it needs
    // and to publish: reading the journal, which can wait for another
    // process's lock on it, hashing objects and parsing shards happen outside
    // it. With `onlyIfUnread`, a journal this process has already applied is
    // left alone. With `start`, the journal is read from there if this
    // process has read past it.
    //
    // Returns false, applying nothing and leaving the registry's cursor as it
    // was, if the journal cannot be read: a scope with no cursor yet is then
    // read again when the next device of it is initialized. Otherwise `read`,
    // if not null, receives the V line of the journal that was read.
    //
    // Payloads keep their UIDs as on registration, against `shipped`'s.
    // Replay registers them in journal order, so every process that reads a
    // journal keeps the same UIDs for its kernels.
    bool replayLocalKernelJournal(LocalKernelRegistry&        registry,
                                  uks::Store const&           store,
                                  std::string const&          scope,
                                  TensileLite::AMDGPU const&  gpu,
                                  LocalKernelLibrary&         localLibrary,
                                  GemmMasterLibraryPtr const& shipped,
                                  size_t*                     added,
                                  std::string*                error,
                                  bool                        onlyIfUnread = false,
                                  uks::JournalCursor const*   start        = nullptr,
                                  std::string*                read         = nullptr)
    {
        using Key = LocalKernelRegistry::Key;
        *added    = 0;

        std::unique_lock<std::mutex> lock(registry.mutex);
        std::mutex&                  turn = registry.replays[scope];
        lock.unlock();
        std::lock_guard<std::mutex> inTurn(turn);

        // Where to read from: this scope's cursor, or earlier where a payload
        // skipped there has since been registered or had its objects change,
        // or at `start`. A cursor in another journal is read from the
        // beginning anyway.
        uks::JournalCursor                                                cursor;
        std::vector<std::pair<uint64_t, LocalKernelRegistry::Unverified>> waiting;
        lock.lock();
        auto const known = registry.journals.find(scope);
        if(onlyIfUnread && known != registry.journals.end())
            return true;
        if(known != registry.journals.end())
            cursor = known->second;
        if(start && start->journal == cursor.journal)
            cursor.offset = std::min(cursor.offset, start->offset);
        if(auto from = registry.rewind.find(scope); from != registry.rewind.end())
            cursor.offset = std::min(cursor.offset, from->second);
        for(auto const& [key, skipped] : registry.unverified)
            if(key.first == scope)
                waiting.emplace_back(skipped.offset, skipped);
        lock.unlock();
        for(auto const& [offset, skipped] : waiting)
            if(store.objectState(skipped.record) != skipped.state)
                cursor.offset = std::min(cursor.offset, offset);
        const uint64_t    readFrom = cursor.offset;
        const std::string readIn   = cursor.journal;

        std::vector<uks::JournalEntry> entries;
        if(!store.read(scope, &cursor, &entries, error))
            return false;

        // What each new payload record needs, looked up under the lock and
        // worked out without it.
        struct Candidate
        {
            uks::JournalEntry const*          entry;
            std::optional<LocalKernelPayload> other;
            std::optional<std::string>        unverified, rejected;
            std::string                       state;
            bool                              verified = false;
            LoadedPayload                     loaded;
        };
        std::vector<Candidate> candidates;
        {
            std::set<uks::PayloadId> seen;
            lock.lock();
            for(auto const& entry : entries)
            {
                if(entry.kind != uks::JournalEntry::Kind::Payload)
                    continue;
                const Key key{scope, entry.payload.id};
                if(registry.payloads.count(key) || !seen.insert(entry.payload.id).second)
                    continue;
                Candidate c{&entry};
                if(auto const* other = registry.anyScope(entry.payload.id))
                    c.other = *other;
                if(auto u = registry.unverified.find(key); u != registry.unverified.end())
                    c.unverified = u->second.state;
                if(auto r = registry.rejected.find(key); r != registry.rejected.end())
                    c.rejected = r->second;
                candidates.push_back(std::move(c));
            }
            lock.unlock();
        }

        for(auto& c : candidates)
        {
            auto const& record = c.entry->payload;
            auto const& id     = record.id;
            c.state            = store.objectState(record);
            if((c.unverified && *c.unverified == c.state) || (c.rejected && *c.rejected == c.state))
                continue;

            if(c.other)
            {
                c.verified = true;
                if(!payloadSuits(localLibrary, *c.other, gpu))
                {
                    std::cerr << "\nrocblaslt warning: skipping saved local kernel payload "
                              << id.datHash << " " << id.coHash << ": not for this device"
                              << std::endl;
                    c.other.reset();
                }
                continue;
            }

            std::string why;
            if(!store.verifyObjects(record, &why))
            {
                std::cerr << "\nrocblaslt warning: skipping saved local kernel payload "
                          << id.datHash << " " << id.coHash << " for now: " << why << std::endl;
                continue;
            }
            c.verified = true;
            c.loaded   = LoadedPayload{record, {}};
            if(!parseLocalKernelPayload(
                   store.shardPath(record), store.codeObjectPath(id), gpu, &c.loaded.solutions))
                std::cerr << "\nrocblaslt warning: skipping saved local kernel payload "
                          << id.datHash << " " << id.coHash << std::endl;
        }
        const bool needUidMap
            = std::any_of(candidates.begin(), candidates.end(), [](auto const& c) {
                  return carriesUid(c.loaded.solutions);
              });
        const UidTaken uidTaken = shippedUidTaken(shipped, gpu, needUidMap);

        lock.lock();

        // A journal that replaced the one this process read can order its
        // payloads differently, or give a UID to a payload this process never
        // saw, so the owners the old one decided can no longer be told: the
        // kernels registered for this scope give up the UIDs they kept, which
        // stay reserved. The payloads of the new journal register after them.
        const bool replaced = !readIn.empty() && cursor.journal != readIn;
        if(replaced)
        {
            std::vector<int> indices;
            for(auto const& [key, payload] : registry.payloads)
                if(key.first == scope)
                    indices.insert(indices.end(), payload.indices.begin(), payload.indices.end());
            localLibrary.reserveKeptUids(indices);
        }

        // The first record of a payload skipped for now, because its objects
        // did not verify: this process has not registered it, though every
        // process that can read it does, before the payloads saved after it.
        // Those keep no UID here, since it might be the skipped payload's.
        // A payload skipped for not suiting the device is skipped everywhere.
        // A payload skipped in a replaced journal is a gap only if the new one
        // has it, which makes it a candidate here.
        uint64_t                 gapAt = std::numeric_limits<uint64_t>::max();
        std::set<uks::PayloadId> reread;
        for(auto const& c : candidates)
            reread.insert(c.entry->payload.id);
        for(auto const& [skippedKey, skipped] : registry.unverified)
            if(!replaced && skippedKey.first == scope && !reread.count(skippedKey.second))
                gapAt = std::min(gapAt, skipped.offset);

        std::vector<LoadedPayload> loaded;
        for(auto& c : candidates)
        {
            const Key key{scope, c.entry->payload.id};
            if(registry.payloads.count(key))
                continue; // registered meanwhile
            const bool stillUnverified = c.unverified && *c.unverified == c.state;
            if(stillUnverified || (c.rejected && *c.rejected == c.state))
            {
                if(stillUnverified)
                    gapAt = std::min(gapAt, c.entry->offset);
                continue;
            }
            if(!c.verified)
            {
                registry.rejected.erase(key);
                registry.unverified[key] = {c.state, c.entry->payload, c.entry->offset};
                gapAt = std::min(gapAt, c.entry->offset);
                continue;
            }
            registry.unverified.erase(key);
            if(c.other)
                registry.add(key, *c.other);
            else if(!c.loaded.solutions.empty())
            {
                c.loaded.reserveUids = c.entry->offset > gapAt;
                loaded.push_back(std::move(c.loaded));
            }
            else
                registry.rejected[key] = c.state;
        }
        if(publishLocalKernelPayloads(registry, localLibrary, scope, loaded, uidTaken))
        {
            for(auto const& payload : loaded)
                *added += payload.solutions.size();
        }
        else
        {
            std::cerr << "\nrocblaslt warning: skipping " << loaded.size()
                      << " saved local kernel payloads" << std::endl;
        }

        std::vector<std::pair<TensileLite::LocalExactShape, int>> mappings;
        for(auto const& entry : entries)
        {
            if(entry.kind != uks::JournalEntry::Kind::Exact)
                continue;
            auto const& e       = entry.exact;
            auto        payload = registry.payloads.find({scope, e.id});
            if(payload == registry.payloads.end())
                continue; // its payload was skipped
            auto index = payload->second.indexByPayloadIndex.find(e.payloadIndex);
            if(index == payload->second.indexByPayloadIndex.end())
                continue;
            mappings.emplace_back(TensileLite::LocalExactShape{e.m, e.n, e.batch, e.k},
                                  index->second);
        }
        static_cast<void>(
            localLibrary.setExactMatches(mappings, TensileLite::LocalDeviceClass::of(gpu)));

        // A rewind asked for while the journal was read, from an earlier
        // record, or from one this read did not reach, is for the next replay.
        // One into a journal that was replaced is spent: the one that
        // replaced it was read from the start.
        if(auto from = registry.rewind.find(scope);
           from != registry.rewind.end() && from->second >= readFrom
           && (from->second < cursor.offset || cursor.journal != readIn))
            registry.rewind.erase(from);
        registry.journals[scope] = cursor;
        if(read)
            *read = cursor.journal;
        return true;
    }

    // Makes the handle's device current and restores the caller's on exit.
    // The adapter is the handle's device's, and hipModuleLoad, including the
    // adapter's own setup, loads onto the current device.
    class HandleDeviceScope
    {
    public:
        explicit HandleDeviceScope(int device)
        {
            if(hipGetDevice(&m_previous) != hipSuccess)
                m_previous = -1;
            if(m_previous == device)
                m_current = true;
            else
                m_current = m_changed = hipSetDevice(device) == hipSuccess;
        }
        ~HandleDeviceScope()
        {
            // Nothing can report a failed restore here, and the call's own
            // status has already been decided.
            if(m_changed && m_previous >= 0)
                static_cast<void>(hipSetDevice(m_previous));
        }
        HandleDeviceScope(HandleDeviceScope const&)            = delete;
        HandleDeviceScope& operator=(HandleDeviceScope const&) = delete;

        bool current() const
        {
            return m_current;
        }

    private:
        int  m_previous = -1;
        bool m_current  = false;
        bool m_changed  = false;
    };

    // Initializes the library for the handle's device if needed. `shipped`, if
    // not null, receives the shipped library.
    rocblaslt_status getLocalKernelLibrary(rocblaslt_handle                     handle,
                                           std::shared_ptr<LocalKernelLibrary>* localLibrary,
                                           TensileLite::hip::SolutionAdapter**  adapter,
                                           GemmMasterLibraryPtr*                shipped = nullptr)
    {
        GemmMasterLibraryPtr                   library;
        std::shared_ptr<hipDeviceProp_t>       deviceProp;
        std::shared_ptr<TensileLite::Hardware> hardware;

        auto* a = get_library_and_adapter(&library, &deviceProp, &hardware, handle->device);
        if(!library || !a || !library->localLibrary)
            return rocblaslt_status_internal_error;
        *localLibrary = library->localLibrary;
        if(adapter)
            *adapter = a;
        if(shipped)
            *shipped = library;
        return rocblaslt_status_success;
    }

    void autoloadLocalKernels(
        std::shared_ptr<
            TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>> const& library,
        int                                                                                 device)
    try
    {
        auto const* store = uks::Store::configured();
        if(!store || !library || !library->localLibrary)
            return;

        auto const gpu = localKernelDevice(device);
        if(!gpu)
            return;
        const std::string scope = localKernelScope(device, *gpu);
        if(scope.empty())
            return;

        size_t      added = 0;
        std::string error;
        if(!replayLocalKernelJournal(localKernelRegistry(),
                                     *store,
                                     scope,
                                     *gpu,
                                     *library->localLibrary,
                                     library,
                                     &added,
                                     &error,
                                     true))
            std::cerr << "\nrocblaslt warning: cannot load saved local kernels: " << error
                      << std::endl;
    }
    catch(const std::exception& e)
    {
        std::cerr << "\nrocblaslt warning: cannot load saved local kernels: " << e.what()
                  << std::endl;
    }
    catch(...)
    {
        std::cerr << "\nrocblaslt warning: cannot load saved local kernels" << std::endl;
    }
} // namespace

rocblaslt_status rocblaslt_local_kernel_register(rocblaslt_handle  handle,
                                                 const char*       libraryPath,
                                                 const char*       codeObjectPath,
                                                 std::vector<int>& kernelIndices)
{
    kernelIndices.clear();

    if(!handle)
        return rocblaslt_status_invalid_handle;
    if(!libraryPath || !codeObjectPath)
        return rocblaslt_status_invalid_pointer;

    HandleDeviceScope device(handle->device);
    if(!device.current())
        return rocblaslt_status_internal_error;

    // Before taking the registry lock: initializing a device loads its saved
    // kernels, which takes the lock too.
    std::shared_ptr<LocalKernelLibrary> localLibrary;
    TensileLite::hip::SolutionAdapter*  adapter = nullptr;
    GemmMasterLibraryPtr                shipped;
    if(auto st = getLocalKernelLibrary(handle, &localLibrary, &adapter, &shipped);
       st != rocblaslt_status_success)
        return st;
    auto const gpu = localKernelDevice(handle->device);
    if(!gpu)
        return rocblaslt_status_internal_error;
    if(auto st = checkLocalKernelDevice(handle, *gpu); st != rocblaslt_status_success)
        return st;

    // Every device loads the code object by this name the first time it runs
    // one of the kernels, so it must not depend on the working directory.
    std::error_code ec;
    const auto      coSource = std::filesystem::canonical(codeObjectPath, ec).string();
    if(ec)
    {
        log_error(__func__, "cannot resolve code object path", codeObjectPath);
        return rocblaslt_status_invalid_value;
    }
    const std::string shardSource = uks::resolveShardFile(libraryPath);

    uks::PayloadRecord record;
    std::string        error;
    if(!uks::identifyPayload(shardSource, coSource, &record, &error))
    {
        log_error(__func__, error);
        return rocblaslt_status_invalid_value;
    }

    const std::string scope = localKernelScope(handle->device, *gpu);
    if(scope.empty())
        return rocblaslt_status_internal_error;
    auto const* store    = uks::Store::configured();
    auto&       registry = localKernelRegistry();

    // With a library configured, the payload is staged in it: saved objects
    // that still match are used as they are, and missing or damaged ones are
    // copied. Nothing takes its name until the payload is known to suit this
    // device, so a payload for another device leaves nothing behind. Objects
    // published for a code object that then fails to load stay; see
    // Store::publishObjects. Staged copies are named by what was copied,
    // which is what the payload is then identified by.
    std::vector<LoadedPayload> loaded(1, LoadedPayload{record, {}});
    auto&                      payload = loaded[0];
    uks::StagedObjects         staged;
    std::string                shardFile = shardSource, coFile = coSource;
    if(store)
    {
        if(!store->stageObjects(shardSource, coSource, &payload.record, &staged, &error))
        {
            log_error(__func__, error);
            return rocblaslt_status_internal_error;
        }
        shardFile = staged.shardFile();
        coFile    = store->codeObjectPath(payload.record.id);
    }
    const LocalKernelRegistry::Key key{scope, payload.record.id};

    // The registry lock is taken only to look up and to publish: device
    // initialization takes it too, and must not wait for copies, code object
    // loads or another process's journal lock.
    std::optional<LocalKernelPayload> here, other;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        if(auto found = registry.payloads.find(key); found != registry.payloads.end())
            here = found->second;
        else if(auto const* registered = registry.anyScope(key.second))
            other = *registered;
    }

    // Registered already, or for another scope's device, whose solutions serve
    // this one if every kernel can run here. Either way the payload's objects
    // and record are saved for this scope, which also covers a library
    // cleaned since it was registered; nothing is written for what the
    // library still has.
    if(here || other)
    {
        auto const& existing = here ? *here : *other;
        if(!here && !payloadSuits(*localLibrary, existing, *gpu))
        {
            log_error(__func__, "library was not built for this device", libraryPath);
            return rocblaslt_status_invalid_value;
        }
        if(store
           && (!store->publishObjects(&staged, &error)
               || !store->appendPayload(scope, existing.record, &error)))
        {
            log_error(__func__, error);
            return rocblaslt_status_internal_error;
        }
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.add(key, existing);
        kernelIndices = registry.payloads.at(key).indices;
        return rocblaslt_status_success;
    }

    if(!parseLocalKernelPayload(shardFile, coFile, *gpu, &payload.solutions))
        return rocblaslt_status_invalid_value;
    if(store && !store->publishObjects(&staged, &error))
    {
        log_error(__func__, error);
        return rocblaslt_status_internal_error;
    }
    if(!checkLocalKernelCodeObject(*adapter, coFile, payload.solutions))
        return rocblaslt_status_invalid_value;
    if(store && !store->appendPayload(scope, payload.record, &error))
    {
        log_error(__func__, error);
        return rocblaslt_status_internal_error;
    }

    // With a library, the payload is registered by reading the journal back,
    // after what other processes saved before it, as every later process
    // registers it: it keeps a UID only if no payload saved before it has the
    // UID. If the read back fails, or does not register it, it is registered
    // directly below, possibly before payloads other processes saved earlier,
    // so it keeps no UID and reserves its UIDs.
    if(store)
    {
        size_t      added = 0;
        std::string readError;
        try
        {
            if(replayLocalKernelJournal(
                   registry, *store, scope, *gpu, *localLibrary, shipped, &added, &readError))
            {
                std::lock_guard<std::mutex> lock(registry.mutex);
                if(auto found = registry.payloads.find(key); found != registry.payloads.end())
                {
                    kernelIndices = found->second.indices;
                    return rocblaslt_status_success;
                }
            }
            else if(!readError.empty())
                std::cerr << "\nrocblaslt warning: cannot read back saved local kernels: "
                          << readError << std::endl;
        }
        catch(std::exception const& e)
        {
            std::cerr << "\nrocblaslt warning: cannot read back saved local kernels: " << e.what()
                      << std::endl;
        }
    }

    payload.reserveUids     = store != nullptr;
    const UidTaken uidTaken = shippedUidTaken(shipped, *gpu, carriesUid(payload.solutions));

    // Another thread may have registered it since the lookup, for this scope
    // or another, whose solutions are shared if they suit.
    std::lock_guard<std::mutex> lock(registry.mutex);
    if(!registry.payloads.count(key))
    {
        auto const* shared = registry.anyScope(payload.record.id);
        if(shared && payloadSuits(*localLibrary, *shared, *gpu))
        {
            LocalKernelPayload const copy = *shared;
            registry.add(key, copy);
        }
        else if(!publishLocalKernelPayloads(registry, *localLibrary, scope, loaded, uidTaken))
            return rocblaslt_status_internal_error;
    }
    kernelIndices = registry.payloads.at(key).indices;
    return rocblaslt_status_success;
}

rocblaslt_status rocblaslt_local_kernel_set_exact_match(
    rocblaslt_handle handle, int kernelIndex, size_t m, size_t n, size_t batch, size_t k)
{
    if(!handle)
        return rocblaslt_status_invalid_handle;
    if(!TensileLite::isLocalKernelIndex(kernelIndex))
        return rocblaslt_status_invalid_value;

    HandleDeviceScope device(handle->device);
    if(!device.current())
        return rocblaslt_status_internal_error;

    std::shared_ptr<LocalKernelLibrary> localLibrary;
    GemmMasterLibraryPtr                shipped;
    if(auto st = getLocalKernelLibrary(handle, &localLibrary, nullptr, &shipped);
       st != rocblaslt_status_success)
        return st;

    auto const gpu = localKernelDevice(handle->device);
    if(!gpu)
        return rocblaslt_status_internal_error;
    if(auto st = checkLocalKernelDevice(handle, *gpu); st != rocblaslt_status_success)
        return st;
    auto solution = localLibrary->lookupIndex(kernelIndex);
    if(!solution || !(*solution->hardwarePredicate)(*gpu))
        return rocblaslt_status_invalid_value;

    const std::string scope = localKernelScope(handle->device, *gpu);
    if(scope.empty())
        return rocblaslt_status_internal_error;
    auto const* store    = uks::Store::configured();
    auto&       registry = localKernelRegistry();

    uks::ExactRecord   record;
    LocalKernelPayload payload;
    bool               here = false;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto                        origin = registry.origins.find(kernelIndex);
        if(origin == registry.origins.end())
            return rocblaslt_status_invalid_value;
        record.id           = origin->second.id;
        record.payloadIndex = origin->second.payloadIndex;
        auto const* found   = registry.anyScope(record.id);
        if(auto local = registry.payloads.find({scope, record.id});
           local != registry.payloads.end())
            found = &local->second;
        if(!found)
            return rocblaslt_status_internal_error;
        payload = *found;
        here    = registry.payloads.count({scope, record.id}) != 0;
    }
    record.m     = m;
    record.n     = n;
    record.batch = batch;
    record.k     = k;

    // The mapping is saved for the handle's device. A kernel registered
    // through another scope's device has its payload registered for this
    // scope too, as registering it here would.
    if(!here)
    {
        if(!payloadSuits(*localLibrary, payload, *gpu))
            return rocblaslt_status_invalid_value;
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.add({scope, record.id}, payload);
    }

    // Recorded, with its payload's record unless the journal has that, which a
    // journal replaced since registration may not. It is then published only
    // by reading the journal back from its record, or from the record that
    // already ends the journal's mappings at this shape with it, which
    // appendExact does not append again. Every record after it, from any
    // thread or process, is applied after it, so whichever read back or
    // Refresh comes last, this process selects what every later one will:
    // the mapping appended last. Neither the append nor the read back holds
    // registry.mutex while it waits for the journal's file lock.
    const TensileLite::LocalExactShape shape{m, n, batch, k};
    const auto                         deviceClass = TensileLite::LocalDeviceClass::of(*gpu);

    auto publish = [&] {
        std::lock_guard<std::mutex> lock(registry.mutex);
        if(!localLibrary->setExactMatch(shape, kernelIndex, deviceClass))
            return rocblaslt_status_invalid_value;
        return rocblaslt_status_success;
    };
    if(!store)
        return publish();

    std::string        error;
    uks::JournalCursor saved;
    if(!store->appendExact(scope, payload.record, record, &saved, &error))
    {
        log_error(__func__, error);
        return rocblaslt_status_internal_error;
    }

#ifdef HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST
    // HIPBLASLT_LOCAL_KERNEL_TEST_PAUSE_MS=<ms> waits between saving a
    // mapping and reading it back, for tests of what may happen in between.
    static const int pauseMs = [] {
        const char* env = rocblaslt_secure_getenv_impl("HIPBLASLT_LOCAL_KERNEL_TEST_PAUSE_MS",
                                                       rocblaslt_process_is_privileged());
        return env ? std::atoi(env) : 0;
    }();
    if(pauseMs > 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(pauseMs));
#endif

    // The mapping is saved by now, so a read back that fails, throws, or reads
    // a journal that replaced the one it was saved in is reported, or not, and
    // the mapping published as it is. Another replay may already have applied
    // a later mapping at this key and read past it, so the next replay reads
    // again from this record, or from the start of a journal that replaced
    // it, and leaves the journal's last mapping on top again. Publishing and
    // asking for that together keeps a replay that ends meanwhile from taking
    // the request before the publish.
    auto publishAndRewind = [&] {
        std::lock_guard<std::mutex> lock(registry.mutex);
        if(!localLibrary->setExactMatch(shape, kernelIndex, deviceClass))
            return rocblaslt_status_invalid_value;
        auto const     known = registry.journals.find(scope);
        const uint64_t offset
            = known != registry.journals.end() && known->second.journal == saved.journal
                  ? saved.offset
                  : 0;
        auto& from = registry.rewind.try_emplace(scope, offset).first->second;
        from       = std::min(from, offset);
        return rocblaslt_status_success;
    };
    size_t      added = 0;
    std::string read;
    try
    {
        if(replayLocalKernelJournal(registry,
                                    *store,
                                    scope,
                                    *gpu,
                                    *localLibrary,
                                    shipped,
                                    &added,
                                    &error,
                                    false,
                                    &saved,
                                    &read)
           && read == saved.journal)
            return rocblaslt_status_success;
        if(!error.empty())
            std::cerr << "\nrocblaslt warning: cannot read back saved local kernels: " << error
                      << std::endl;
    }
    catch(std::exception const& e)
    {
        std::cerr << "\nrocblaslt warning: cannot read back saved local kernels: " << e.what()
                  << std::endl;
    }
    return publishAndRewind();
}

rocblaslt_status rocblaslt_local_kernel_refresh(rocblaslt_handle handle, size_t* registered)
{
    if(registered)
        *registered = 0;
    if(!handle)
        return rocblaslt_status_invalid_handle;

    HandleDeviceScope device(handle->device);
    if(!device.current())
        return rocblaslt_status_internal_error;

    std::shared_ptr<LocalKernelLibrary> localLibrary;
    GemmMasterLibraryPtr                shipped;
    if(auto st = getLocalKernelLibrary(handle, &localLibrary, nullptr, &shipped);
       st != rocblaslt_status_success)
        return st;

    auto const gpu = localKernelDevice(handle->device);
    if(!gpu)
        return rocblaslt_status_internal_error;
    if(auto st = checkLocalKernelDevice(handle, *gpu); st != rocblaslt_status_success)
        return st;

    auto const* store = uks::Store::configured();
    if(!store)
        return rocblaslt_status_success;

    const std::string scope = localKernelScope(handle->device, *gpu);
    if(scope.empty())
        return rocblaslt_status_internal_error;

    size_t      added = 0;
    std::string error;
    if(!replayLocalKernelJournal(
           localKernelRegistry(), *store, scope, *gpu, *localLibrary, shipped, &added, &error))
    {
        log_error(__func__, "cannot read the local kernel library", error);
        return rocblaslt_status_internal_error;
    }
    if(registered)
        *registered = added;
    return rocblaslt_status_success;
}

rocblaslt_status
    rocblaslt_local_kernel_counts(rocblaslt_handle handle, size_t* registered, size_t* selectable)
{
    if(!handle)
        return rocblaslt_status_invalid_handle;

    HandleDeviceScope device(handle->device);
    if(!device.current())
        return rocblaslt_status_internal_error;

    std::shared_ptr<LocalKernelLibrary> localLibrary;
    if(auto st = getLocalKernelLibrary(handle, &localLibrary, nullptr);
       st != rocblaslt_status_success)
        return st;

    if(registered)
        *registered = localLibrary->registeredCount();
    if(selectable)
        *selectable = localLibrary->selectableCount();
    return rocblaslt_status_success;
}

bool rocblaslt_is_local_kernel_index(int index)
{
    return TensileLite::isLocalKernelIndex(index);
}
#endif // HIPBLASLT_ENABLE_LOCAL_KERNELS
