/* ************************************************************************
 * Copyright (C) 2024-2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************/

// The implementation of the rocBLAS<->HipBlasLT interface layer.

#include "rocblas.h"

/*****************************************************************************
 * This is the only file in rocBLAS which should #include Hipblaslt headers    *
 * or reference Hipblaslt identifiers. hipblaslt_host.hpp defines the interface. *
 *****************************************************************************/

#include <functional>
#include <iostream>

#include "hipblaslt_host.hpp"
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

namespace
{
    /********************************************************************
     * Variable template to map a rocBLAS type into a hipblasltDatatype_t *
     ********************************************************************/
    template <typename>
    constexpr auto hipblaslt_datatype = HIPBLASLT_DATATYPE_INVALID;

    template <>
    constexpr auto hipblaslt_datatype<int8_t> = HIP_R_8I;

    template <>
    constexpr auto hipblaslt_datatype<int32_t> = HIP_R_32I;

    template <>
    constexpr auto hipblaslt_datatype<rocblas_half> = HIP_R_16F;

    template <>
    constexpr auto hipblaslt_datatype<rocblas_bfloat16> = HIP_R_16BF;

    template <>
    constexpr auto hipblaslt_datatype<float> = HIP_R_32F;

    template <>
    constexpr auto hipblaslt_datatype<double> = HIP_R_64F;

    template <>
    constexpr auto hipblaslt_datatype<rocblas_float_complex> = HIP_C_32F;

    template <>
    constexpr auto hipblaslt_datatype<rocblas_double_complex> = HIP_C_64F;

    /********************************************************************
     * Variable template to map a rocBLAS type into a hipblasLtComputeType_t *
     ********************************************************************/
    template <typename>
    constexpr auto hipblaslt_compute_type = HIPBLAS_COMPUTE_32F;

    template <>
    constexpr auto hipblaslt_compute_type<int32_t> = HIPBLAS_COMPUTE_32I;

    template <>
    constexpr auto hipblaslt_compute_type<rocblas_half> = HIPBLAS_COMPUTE_16F;

    template <>
    constexpr auto hipblaslt_compute_type<float> = HIPBLAS_COMPUTE_32F;

    template <>
    constexpr auto hipblaslt_compute_type<double> = HIPBLAS_COMPUTE_64F;

    // Compute type honouring the handle's math mode; mirrors the Tensile path's
    // setF32XdlMathOp(XFloat32). Without it the hipBLASLt backend silently runs
    // full fp32 while rocblas_get_math_mode still reports xf32.
    template <typename Ti, typename Tc>
    hipblasComputeType_t hipblaslt_compute_type_for(rocblas_handle handle)
    {
        if constexpr(std::is_same<Ti, float>{} && std::is_same<Tc, float>{})
        {
            if(handle && handle->math_mode == rocblas_xf32_xdl_math_op)
                return HIPBLAS_COMPUTE_32F_FAST_TF32;
        }
        return hipblaslt_compute_type<Tc>;
    }

    /**************************************************************************
    * We normally print error messages only once, to avoid excessive logging *
    **************************************************************************/
    void print_if_verbose(const rocblas_internal_ostream& msg)
    {
        if(rocblas_suppress_tensile_error_messages())
            return;
        static constexpr char varname[] = "ROCBLAS_VERBOSE_HIPBLASLT_ERROR";
        static const char*    verbose   = getenv(varname);
        if(verbose)
        {
            rocblas_cerr << std::endl << msg << std::endl;
        }
    }

#define CHECK_SOLUTION_FOUND(SOL_COUNT)                                                 \
    do                                                                                  \
    {                                                                                   \
        if(SOL_COUNT == 0)                                                              \
        {                                                                               \
            rocblas_internal_ostream msg;                                               \
            print_if_verbose(msg << "rocBLAS warning: No solution found in hipBLASLt. " \
                                    "Fallback to other GEMM backend.\n");               \
            throw rocblas_status_not_implemented;                                       \
        }                                                                               \
    } while(0)

#define CHECK_RETURNED_WORKSPACE_SIZE(WORKSPACE_SIZE, MAX_WORKSPACE_SIZE)                       \
    do                                                                                          \
    {                                                                                           \
        if(WORKSPACE_SIZE > MAX_WORKSPACE_SIZE)                                                 \
        {                                                                                       \
            rocblas_internal_ostream msg;                                                       \
            print_if_verbose(msg << "Returned workspace size (" << WORKSPACE_SIZE << ") is "    \
                                 << "larger than user allocated(" << MAX_WORKSPACE_SIZE << ")!" \
                                 << " at " __FILE__ ":" << __LINE__ << std::endl);              \
            throw rocblas_status_internal_error;                                                \
        }                                                                                       \
    } while(0)

    // User-requested hipBLASLt solution index (rocblas_gemm_algo_solution_index, index > 0).
    inline bool explicit_hipblaslt_solution_index(rocblas_gemm_algo algo, int32_t solution_index)
    {
        return algo == rocblas_gemm_algo_solution_index && solution_index > 0;
    }

    // Match Tensile behavior when canSolve fails for a chosen solution: invalid_value, not
    // internal_error, when the index does not apply to this problem.
    inline rocblas_status map_explicit_solution_index_status(rocblas_status    status,
                                                             rocblas_gemm_algo algo,
                                                             int32_t           solution_index)
    {
        if(!explicit_hipblaslt_solution_index(algo, solution_index))
            return status;

        switch(status)
        {
        case rocblas_status_success:
        case rocblas_status_invalid_value:
        case rocblas_status_memory_error:
        case rocblas_status_invalid_handle:
        case rocblas_status_invalid_pointer:
            return status;
        default:
            return rocblas_status_invalid_value;
        }
    }

    /********************************************************************
     * Variable template to map alpha and beta types to compute type    *
     ********************************************************************/
    template <typename T>
    using hipblaslt_alpha_beta_type = std::conditional_t<
        std::is_same_v<T, rocblas_float_complex>,
        std::complex<float>,
        std::conditional_t<std::is_same_v<T, rocblas_double_complex>,
                           std::complex<double>,
                           std::conditional_t<std::is_same_v<T, int8_t>, int32_t, T>>>;

    /***********************************************************************
     * Variable template to set scale type to F32 if the data type of BF16 *
     **********************************************************************/
    template <typename T>
    constexpr auto hipblaslt_scaletype = hipblaslt_datatype<T>;

    template <>
    constexpr auto hipblaslt_scaletype<rocblas_bfloat16> = HIP_R_32F;

    template <>
    constexpr auto hipblaslt_scaletype<int8_t> = HIP_R_32I;

    rocblas_status convertHipblasStatusToRocblasStatus(hipblasStatus_t status)
    {
        switch(status)
        {
        case HIPBLAS_STATUS_SUCCESS:
            return rocblas_status_success;
        case HIPBLAS_STATUS_NOT_INITIALIZED:
            return rocblas_status_invalid_handle;
        case HIPBLAS_STATUS_ALLOC_FAILED:
            return rocblas_status_memory_error;
        case HIPBLAS_STATUS_INVALID_VALUE:
            return rocblas_status_invalid_value;
        case HIPBLAS_STATUS_ARCH_MISMATCH:
            return rocblas_status_arch_mismatch;
        case HIPBLAS_STATUS_MAPPING_ERROR:
            return rocblas_status_memory_error;
        case HIPBLAS_STATUS_EXECUTION_FAILED:
            return rocblas_status_internal_error;
        case HIPBLAS_STATUS_INTERNAL_ERROR:
            return rocblas_status_internal_error;
        default:
            return rocblas_status_internal_error;
        }
    }

#define THROW_IF_HIPBLASLT_ERROR(INPUT_STATUS_FOR_CHECK)                   \
    do                                                                     \
    {                                                                      \
        rocblas_status TMP_STATUS_FOR_CHECK                                \
            = convertHipblasStatusToRocblasStatus(INPUT_STATUS_FOR_CHECK); \
        if(TMP_STATUS_FOR_CHECK != rocblas_status_success)                 \
        {                                                                  \
            throw TMP_STATUS_FOR_CHECK;                                    \
        }                                                                  \
    } while(0)

#define CATCH_AND_HANDLE_ERROR(RETURN_STATUS)                                                \
    catch(rocblas_status & e)                                                                \
    {                                                                                        \
        rocblas_internal_ostream msg;                                                        \
        print_if_verbose(msg << "rocBLAS error: hipBLASLt execution failed with exception: " \
                             << rocblas_status_to_string(e));                                \
        RETURN_STATUS = (RETURN_STATUS == rocblas_status_success) ? e : RETURN_STATUS;       \
    }

#define HANDLE_HIPBLASLT_ERROR(INPUT_STATUS_FOR_CHECK, RETURN_STATUS) \
    try                                                               \
    {                                                                 \
        THROW_IF_HIPBLASLT_ERROR(INPUT_STATUS_FOR_CHECK);             \
    }                                                                 \
    CATCH_AND_HANDLE_ERROR(RETURN_STATUS)

#define HANDLE_HIP_ERROR(INPUT_STATUS_FOR_CHECK, RETURN_STATUS) \
    try                                                         \
    {                                                           \
        THROW_IF_HIP_ERROR(INPUT_STATUS_FOR_CHECK);             \
    }                                                           \
    CATCH_AND_HANDLE_ERROR(RETURN_STATUS)

    /****************************************************************
     * Construct a HipBlasLT GEMM from a RocblasContractionProblem *
     ****************************************************************/
    template <typename Ti, typename To, typename Tc>
    auto ConstructHipBlasLTGemm(const RocblasContractionProblem<Ti, To, Tc>& prob)
    {
        hipblasLtHandle_t& handle = *(prob.handle->getHipblasLtHandle());

        hipblaslt_ext::Gemm gemm(handle,
                                 (hipblasOperation_t)prob.trans_a,
                                 (hipblasOperation_t)prob.trans_b,
                                 hipblaslt_datatype<Ti>,
                                 hipblaslt_datatype<Ti>,
                                 hipblaslt_datatype<To>,
                                 hipblaslt_datatype<To>,
                                 hipblaslt_compute_type_for<Ti, Tc>(prob.handle));

        hipblaslt_ext::GemmProblemType problemType;
        problemType.setOpA((hipblasOperation_t)prob.trans_a);
        problemType.setOpB((hipblasOperation_t)prob.trans_b);
        problemType.setTypeA(hipblaslt_datatype<Ti>);
        problemType.setTypeB(hipblaslt_datatype<Ti>);
        problemType.setTypeC(hipblaslt_datatype<To>);
        problemType.setTypeD(hipblaslt_datatype<To>);
        problemType.setTypeCompute(hipblaslt_compute_type_for<Ti, Tc>(prob.handle));

        hipblaslt_ext::GemmEpilogue epilogue;
        hipblaslt_ext::GemmInputs   inputs;
        inputs.setA((void*)(prob.A + prob.buffer_offset_a));
        inputs.setB((void*)(prob.B + prob.buffer_offset_b));
        inputs.setC((void*)(prob.C + prob.buffer_offset_c));
        inputs.setD((void*)(prob.D + prob.buffer_offset_d));
        inputs.setAlpha((void*)prob.alpha);
        inputs.setBeta((void*)prob.beta);

        gemm.setProblem(prob.m,
                        prob.n,
                        prob.k,
                        prob.batch_count,
                        prob.col_stride_a,
                        prob.col_stride_b,
                        prob.col_stride_c,
                        prob.col_stride_d,
                        prob.batch_stride_a,
                        prob.batch_stride_b,
                        prob.batch_stride_c,
                        prob.batch_stride_d,
                        epilogue,
                        inputs,
                        problemType);
        return gemm;
    }

    /****************************************************************
     * Construct a HipBlasLT Groupped GEMM from a RocblasContractionProblem *
     ****************************************************************/
    template <typename Ti, typename To, typename Tc>
    auto ConstructHipBlasLTGroupedGemm(const RocblasContractionProblem<Ti, To, Tc>& prob)
    {
        hipblasLtHandle_t& handle = *(prob.handle->getHipblasLtHandle());

        hipblaslt_ext::GroupedGemm gemm(handle,
                                        (hipblasOperation_t)prob.trans_a,
                                        (hipblasOperation_t)prob.trans_b,
                                        hipblaslt_datatype<Ti>,
                                        hipblaslt_datatype<Ti>,
                                        hipblaslt_datatype<To>,
                                        hipblaslt_datatype<To>,
                                        hipblaslt_compute_type_for<Ti, Tc>(prob.handle));

        try
        {
            hipblaslt_ext::GemmProblemType problemType;
            problemType.setOpA((hipblasOperation_t)prob.trans_a);
            problemType.setOpB((hipblasOperation_t)prob.trans_b);
            problemType.setTypeA(hipblaslt_datatype<Ti>);
            problemType.setTypeB(hipblaslt_datatype<Ti>);
            problemType.setTypeC(hipblaslt_datatype<To>);
            problemType.setTypeD(hipblaslt_datatype<To>);
            problemType.setTypeCompute(hipblaslt_compute_type_for<Ti, Tc>(prob.handle));

            std::vector<int64_t>                     Ms(prob.batch_count);
            std::vector<int64_t>                     Ns(prob.batch_count);
            std::vector<int64_t>                     Ks(prob.batch_count);
            std::vector<int64_t>                     ldas(prob.batch_count);
            std::vector<int64_t>                     ldbs(prob.batch_count);
            std::vector<int64_t>                     ldcs(prob.batch_count);
            std::vector<int64_t>                     ldds(prob.batch_count);
            std::vector<int64_t>                     strideas(prob.batch_count);
            std::vector<int64_t>                     stridebs(prob.batch_count);
            std::vector<int64_t>                     stridecs(prob.batch_count);
            std::vector<int64_t>                     strideds(prob.batch_count);
            std::vector<int64_t>                     batch_counts(prob.batch_count);
            std::vector<hipblaslt_ext::GemmEpilogue> epilogues(prob.batch_count);
            std::vector<hipblaslt_ext::GemmInputs>   inputs(prob.batch_count);

            int batch_count = prob.batch_count;

            std::vector<Ti const*> A(batch_count, nullptr);
            std::vector<Ti const*> B(batch_count, nullptr);
            std::vector<To*>       C(batch_count, nullptr);
            std::vector<To*>       D(batch_count, nullptr);
            if(prob.batch_A)
            {
                THROW_IF_HIP_ERROR(hipMemcpy((void*)(&A[0]),
                                             prob.batch_A,
                                             sizeof(void*) * batch_count,
                                             hipMemcpyDeviceToHost));
            }
            if(prob.batch_B)
            {
                THROW_IF_HIP_ERROR(hipMemcpy((void*)(&B[0]),
                                             prob.batch_B,
                                             sizeof(void*) * batch_count,
                                             hipMemcpyDeviceToHost));
            }
            if(prob.batch_C)
            {
                THROW_IF_HIP_ERROR(hipMemcpy((void*)(&C[0]),
                                             prob.batch_C,
                                             sizeof(void*) * batch_count,
                                             hipMemcpyDeviceToHost));
            }
            if(prob.batch_D)
            {
                THROW_IF_HIP_ERROR(hipMemcpy((void*)(&D[0]),
                                             prob.batch_D,
                                             sizeof(void*) * batch_count,
                                             hipMemcpyDeviceToHost));
            }

            for(int batch = 0; batch < batch_count; batch++)
            {
                Ms[batch]           = prob.m;
                Ns[batch]           = prob.n;
                Ks[batch]           = prob.k;
                ldas[batch]         = prob.col_stride_a;
                ldbs[batch]         = prob.col_stride_b;
                ldcs[batch]         = prob.col_stride_c;
                ldds[batch]         = prob.col_stride_d;
                strideas[batch]     = prob.batch_stride_a;
                stridebs[batch]     = prob.batch_stride_b;
                stridecs[batch]     = prob.batch_stride_c;
                strideds[batch]     = prob.batch_stride_d;
                batch_counts[batch] = 1;
                inputs[batch].setA((void*)(A[batch] + prob.buffer_offset_a));
                inputs[batch].setB((void*)(B[batch] + prob.buffer_offset_b));
                inputs[batch].setC((void*)(C[batch] + prob.buffer_offset_c));
                inputs[batch].setD((void*)(D[batch] + prob.buffer_offset_d));
                inputs[batch].setAlpha((void*)prob.alpha);
                inputs[batch].setBeta((void*)prob.beta);
            }

            gemm.setProblem(Ms,
                            Ns,
                            Ks,
                            batch_counts,
                            ldas,
                            ldbs,
                            ldcs,
                            ldds,
                            strideas,
                            stridebs,
                            stridecs,
                            strideds,
                            epilogues,
                            inputs,
                            problemType);
        }
        catch(...)
        {
            rocblas_internal_ostream msg;
            print_if_verbose(
                msg << "rocBLAS warning: hipBlasLT grouped gemm construction exception");
        }
        return gemm;
    }

    /*
     * Combine common initialization functionality for GEMM and Ggrouped GEMM.
    */
    auto hipBlasLTInit(hipblaslt_ext::GemmInstance&      gemm,
                       rocblas_gemm_algo                 algo,
                       int32_t                           solution_index,
                       bool                              solution_query,
                       const rocblas_handle              probHandle,
                       size_t&                           workspace_size,
                       hipblasLtMatmulHeuristicResult_t& heuristicResult,
                       size_t                            extra_malloc = 0)
    {
        hipblaslt_ext::GemmPreference gemmPref;
        auto                          max_workspace_size = probHandle->get_available_workspace();

        // Avoid size_t underflow, which would let the heuristic ignore the workspace limit
        if(extra_malloc > max_workspace_size)
        {
            if(!solution_query)
            {
                rocblas_internal_ostream msg;
                print_if_verbose(msg << "rocBLAS warning: hipBLASLt algo not supported due to "
                                        "insufficient workspace.");
                return rocblas_status_memory_error;
            }
            return rocblas_status_invalid_value; // solution queries report success or invalid value
        }
        gemmPref.setMaxWorkspaceBytes(max_workspace_size - extra_malloc);

        std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResults;

        bool query_failure = false;

        if(algo == rocblas_gemm_algo_solution_index && solution_index > 0)
        {
            hipblasLtHandle_t& handle = *(probHandle->getHipblasLtHandle());
            // indx - 1 maps to zero based hipblasLt indices
            std::vector<int> solution_index_vec(1, solution_index - 1);
            if(hipblaslt_ext::getAlgosFromIndex(handle, solution_index_vec, heuristicResults)
               != HIPBLAS_STATUS_SUCCESS)
            {
                if(!solution_query)
                {
                    rocblas_internal_ostream msg;
                    print_if_verbose(
                        msg << "rocBLAS warning: hipBLASLt cannot find specified solution index!");
                    return rocblas_status_invalid_value;
                }
                else
                    query_failure = true;
            }

            if(heuristicResults.empty())
            {
                if(!solution_query)
                {
                    rocblas_internal_ostream msg;
                    print_if_verbose(msg << "rocBLAS warning: No hipBLASLt solution found.");
                    return rocblas_status_invalid_value;
                }
                else
                    query_failure = true;
            }
        }
        else
        {
            const int request_solutions = 1;
            if(gemm.algoGetHeuristic(request_solutions, gemmPref, heuristicResults)
               != HIPBLAS_STATUS_SUCCESS)
            {
                if(!solution_query)
                {
                    rocblas_internal_ostream msg;
                    print_if_verbose(msg
                                     << "rocBLAS error: hipBLASLt default heuristic fetch failed.");
                    return rocblas_status_internal_error;
                }
                else
                    query_failure = true;
            }

            if(heuristicResults.empty())
            {
                if(!solution_query)
                {
                    rocblas_internal_ostream msg;
                    print_if_verbose(msg << "rocBLAS warning: No hipBLASLt default solution found. "
                                            "Falling back to other GEMM backend.");
                    return rocblas_status_not_implemented;
                }
                else
                    query_failure = true;
            }
        }

        if(!query_failure)
        {
            heuristicResult = heuristicResults[0];

            if(algo == rocblas_gemm_algo_solution_index && solution_index > 0)
            {
                workspace_size = 0;
                if(gemm.isAlgoSupported(heuristicResult.algo, workspace_size)
                   != HIPBLAS_STATUS_SUCCESS)
                {
                    if(!solution_query)
                    {
                        rocblas_internal_ostream msg;
                        print_if_verbose(msg << "rocBLAS warning: hipBLASLt algo not supported.");
                        return rocblas_status_invalid_value;
                    }
                    else
                        query_failure = true;
                }
            }
            else
            {
                workspace_size = heuristicResult.workspaceSize;
            }

            workspace_size += extra_malloc;

            if(workspace_size > max_workspace_size)
            {
                if(!solution_query)
                {
                    rocblas_internal_ostream msg;
                    print_if_verbose(msg << "rocBLAS warning: hipBLASLt algo not supported: "
                                            "insufficient workspace.");
                    return rocblas_status_invalid_value;
                }
                else
                    query_failure = true;
            }
        }

        if(query_failure)
            return rocblas_status_invalid_value;
        else
            return rocblas_status_success;
    }

    // The hipBLASLt objects runContractionProblemHipBlasLT creates for one GEMM problem. A plan
    // owns them, so it is moved and never copied: a call creates one and, at its end, hands it to
    // the plan cache or destroys it.
    struct hipblaslt_plan
    {
        hipblasLtMatrixLayout_t          matA{}, matB{}, matC{}, matD{};
        hipblasLtMatmulDesc_t            matmulDesc{};
        hipblasLtMatmulPreference_t      pref{};
        hipblasLtMatmulHeuristicResult_t heuristicResult{};
        uint64_t                         last_use = 0; // set by the plan cache at each use

        hipblaslt_plan() = default;

        // The objects go to the new plan; other is left without any.
        hipblaslt_plan(hipblaslt_plan&& other) noexcept
        {
            std::swap(matA, other.matA);
            std::swap(matB, other.matB);
            std::swap(matC, other.matC);
            std::swap(matD, other.matD);
            std::swap(matmulDesc, other.matmulDesc);
            std::swap(pref, other.pref);
            heuristicResult = other.heuristicResult;
            last_use        = other.last_use;
        }

        hipblaslt_plan(const hipblaslt_plan&)            = delete;
        hipblaslt_plan& operator=(const hipblaslt_plan&) = delete;
        hipblaslt_plan& operator=(hipblaslt_plan&&)      = delete;

        // Destroys the objects and leaves the plan without any. An error goes to status.
        void reset(rocblas_status& status)
        {
            if(pref)
            {
                HANDLE_HIPBLASLT_ERROR(hipblasLtMatmulPreferenceDestroy(pref), status);
            }
            if(matmulDesc)
            {
                HANDLE_HIPBLASLT_ERROR(hipblasLtMatmulDescDestroy(matmulDesc), status);
            }
            for(auto mat : {matD, matC, matB, matA})
            {
                if(mat)
                {
                    HANDLE_HIPBLASLT_ERROR(hipblasLtMatrixLayoutDestroy(mat), status);
                }
            }
            pref       = nullptr;
            matmulDesc = nullptr;
            matA = matB = matC = matD = nullptr;
        }

        ~hipblaslt_plan()
        {
            rocblas_status status = rocblas_status_success; // nobody to return an error to
            reset(status);
        }
    };

} // namespace

/******************************************************************************
 * The hipBLASLt objects runContractionProblemHipBlasLT builds for a GEMM     *
 * problem, kept on the rocBLAS handle for repeat calls. They do not depend   *
 * on the data pointers, alpha or beta.                                       *
 * No lock: a handle is used by one thread at a time,                         *
 * as for its gsu_workspace.                                                  *
 ******************************************************************************/
struct rocblas_hipblaslt_plan_cache
{
    // Cache size per handle = 64 x (4 x layout + matmul desc + pref + map node)
    //   = 64 x (4 x 112 + 5912 + 119 + 312) B = 64 x 6.8 KB = 0.43 MB
    static constexpr size_t max_plans = 64;

    // plan_key_size: we provide 20 size_t's per plan, the values rocBLAS passes to the layout,
    // descriptor and heuristic calls, in the order plan_key is built in
    // runContractionProblemHipBlasLT. Data pointers, alpha, beta and the stream are not passed to
    // those calls, so they are not in the key. Adding a value means changing plan_key and
    // plan_key_size together: plan_key deduces its size, and passing it to find_plan and
    // add_plan does not compile when the two differ.
    static constexpr size_t                                     plan_key_size = 20;
    std::map<std::array<size_t, plan_key_size>, hipblaslt_plan> plans;

    // Advances each time a plan is found or added; stamps hipblaslt_plan::last_use.
    uint64_t use_clock = 0;

    // The cache of this handle, created on first use. nullptr when the cache is off:
    // ROCBLAS_HIPBLASLT_PLAN_CACHE=0, or hipBLASLt runtime tuning, where the heuristic's answer
    // can change between calls; or when there is no memory to create it.
    static rocblas_hipblaslt_plan_cache* get_plan_cache(rocblas_handle handle)
    {
        static const bool enabled = [] {
            const char* cache     = getenv("ROCBLAS_HIPBLASLT_PLAN_CACHE");
            const char* tuning    = getenv("HIPBLASLT_TUNING_MODE");
            const bool  cache_off = cache && cache[0] == '0';
            const bool  tuning_on = tuning && tuning[0] && strcmp(tuning, "off") != 0;
            return !cache_off && !tuning_on;
        }();
        if(!enabled)
        {
            return nullptr;
        }
        if(!handle->hipblaslt_plan_cache)
        {
            try
            {
                handle->hipblaslt_plan_cache = std::make_shared<rocblas_hipblaslt_plan_cache>();
            }
            catch(const std::bad_alloc&)
            {
                // No memory for the cache. It is optional: this GEMM runs without it, and
                // an exception here would leave runContractionProblemHipBlasLT before its try
                // block, so the caller would give up on hipBLASLt.
                return nullptr;
            }
        }
        return handle->hipblaslt_plan_cache.get();
    }

    // The plan kept for key, or nullptr. It becomes the most recently used plan.
    hipblaslt_plan* find_plan(const std::array<size_t, plan_key_size>& key)
    {
        auto it = plans.find(key);
        if(it == plans.end())
        {
            return nullptr;
        }
        it->second.last_use = ++use_clock;
        return &it->second;
    }

    // Keeps plan for key. In a full cache it replaces the least recently used plan: erase runs
    // that plan's destructor.
    void add_plan(const std::array<size_t, plan_key_size>& key, hipblaslt_plan&& plan)
    {
        if(plans.size() >= max_plans)
        {
            plans.erase(
                std::min_element(plans.begin(), plans.end(), [](const auto& a, const auto& b) {
                    return a.second.last_use < b.second.last_use;
                }));
        }
        plan.last_use = ++use_clock;
        try
        {
            plans.emplace(key, std::move(plan));
        }
        catch(const std::bad_alloc&)
        {
            // No memory for the map node. The plan is not kept and still owns its objects; the
            // GEMM it was created for already ran, so this must not become an error.
        }
    }
};

/******************************************************************************
 * runContractionProblemHipBlasLT calls Hipblaslt to run a contraction problem described *
 * by RocblasContractionProblem                                               *
 ******************************************************************************/
template <typename Ti, typename To, typename Tc>
rocblas_status runContractionProblemHipBlasLT(const RocblasContractionProblem<Ti, To, Tc>& prob,
                                              rocblas_gemm_algo                            algo,
                                              int32_t solution_index)
{
    bool solution_query = algo == rocblas_gemm_algo_solution_index
                          && prob.flags & rocblas_gemm_flags_check_solution_index;

#if defined(HIPBLASLT_VERSION_MAJOR) && defined(HIPBLASLT_VERSION_MINOR) \
    && defined(HIPBLASLT_VERSION_PATCH)                                  \
    && (HIPBLASLT_VERSION_MAJOR > 1                                      \
        || (HIPBLASLT_VERSION_MAJOR == 1                                 \
            && (HIPBLASLT_VERSION_MINOR > 4                              \
                || (HIPBLASLT_VERSION_MINOR == 4 && HIPBLASLT_VERSION_PATCH >= 1))))
    hipblasLtHandle_t& handle             = *(prob.handle->getHipblasLtHandle());
    int                batchMode          = prob.strided_batch ? 0 : 1;
    int                batchCount         = prob.batch_count > 0 ? prob.batch_count
                                                                 : 1; // Default to batch count of 1 if not specified
    const int          requestedAlgoCount = 1;
    int                returnedAlgoCount  = 0;
    size_t             max_workspace_size = prob.handle->get_available_workspace();
    void*              workspace          = nullptr;
    int                row_dim, col_dim;
    hipblasOperation_t transA            = (hipblasOperation_t)prob.trans_a;
    hipblasOperation_t transB            = (hipblasOperation_t)prob.trans_b;
    rocblas_status     status            = rocblas_status_success;
    const bool         explicit_solution = explicit_hipblaslt_solution_index(algo, solution_index);
    // A cached plan holds the default heuristic's pick, so an explicit index bypasses the cache
    rocblas_hipblaslt_plan_cache* plan_cache
        = explicit_solution ? nullptr : rocblas_hipblaslt_plan_cache::get_plan_cache(prob.handle);
    const std::array plan_key{prob.m,
                              prob.n,
                              prob.k,
                              prob.col_stride_a,
                              prob.col_stride_b,
                              prob.col_stride_c,
                              prob.col_stride_d,
                              prob.strided_batch ? prob.batch_stride_a : prob.buffer_offset_a,
                              prob.strided_batch ? prob.batch_stride_b : prob.buffer_offset_b,
                              prob.strided_batch ? prob.batch_stride_c : prob.buffer_offset_c,
                              prob.strided_batch ? prob.batch_stride_d : prob.buffer_offset_d,
                              static_cast<size_t>(batchCount),
                              static_cast<size_t>(batchMode),
                              static_cast<size_t>(transA),
                              static_cast<size_t>(transB),
                              static_cast<size_t>(hipblaslt_datatype<Ti>),
                              static_cast<size_t>(hipblaslt_datatype<To>),
                              static_cast<size_t>(hipblaslt_compute_type_for<Ti, Tc>(prob.handle)),
                              static_cast<size_t>(hipblaslt_scaletype<Ti>),
                              max_workspace_size};
    // The hipBLASLt objects of this call: the plan the cache keeps for this problem, or a new one,
    // which the end of this call hands to the cache or destroys
    hipblaslt_plan  new_plan;
    hipblaslt_plan* cached_plan = plan_cache ? plan_cache->find_plan(plan_key) : nullptr;
    hipblaslt_plan& plan        = cached_plan ? *cached_plan : new_plan;
    // Short names for the objects of the plan, used by the code below
    auto &matA = plan.matA, &matB = plan.matB, &matC = plan.matC, &matD = plan.matD;
    auto& matmulDesc      = plan.matmulDesc;
    auto& pref            = plan.pref;
    auto& heuristicResult = plan.heuristicResult;
    auto& workspaceSize   = heuristicResult.workspaceSize;
    try
    {

        if(!cached_plan)
        {
            if(prob.trans_a == rocblas_operation_none)
            {
                row_dim = prob.m;
                col_dim = prob.k;
            }
            else
            {
                row_dim = prob.k;
                col_dim = prob.m;
            }
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutCreate(
                &matA, hipblaslt_datatype<Ti>, row_dim, col_dim, prob.col_stride_a));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matA, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(int)));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matA, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)));
            if(prob.trans_b == rocblas_operation_none)
            {
                row_dim = prob.k;
                col_dim = prob.n;
            }
            else
            {
                row_dim = prob.n;
                col_dim = prob.k;
            }
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutCreate(
                &matB, hipblaslt_datatype<Ti>, row_dim, col_dim, prob.col_stride_b));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matB, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(int)));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matB, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutCreate(
                &matC, hipblaslt_datatype<To>, prob.m, prob.n, prob.col_stride_c));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matC, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(int)));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matC, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutCreate(
                &matD, hipblaslt_datatype<To>, prob.m, prob.n, prob.col_stride_d));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matD, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(int)));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matD, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)));

            if(prob.strided_batch)
            {
                if(prob.batch_stride_a != 0)
                {
                    const int64_t stride_a = static_cast<int64_t>(prob.batch_stride_a);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matA,
                        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        &stride_a,
                        sizeof(stride_a)));
                }
                if(prob.batch_stride_b != 0)
                {
                    const int64_t stride_b = static_cast<int64_t>(prob.batch_stride_b);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matB,
                        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        &stride_b,
                        sizeof(stride_b)));
                }
                if(prob.batch_stride_c != 0)
                {
                    const int64_t stride_c = static_cast<int64_t>(prob.batch_stride_c);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matC,
                        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        &stride_c,
                        sizeof(stride_c)));
                }
                if(prob.batch_stride_d != 0)
                {
                    const int64_t stride_d = static_cast<int64_t>(prob.batch_stride_d);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matD,
                        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        &stride_d,
                        sizeof(stride_d)));
                }
            }
            else
            {
                if(prob.buffer_offset_a != 0)
                {
                    const int64_t offset_a = static_cast<int64_t>(prob.buffer_offset_a);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matA, HIPBLASLT_MATRIX_LAYOUT_OFFSET, &offset_a, sizeof(offset_a)));
                }
                if(prob.buffer_offset_b != 0)
                {
                    const int64_t offset_b = static_cast<int64_t>(prob.buffer_offset_b);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matB, HIPBLASLT_MATRIX_LAYOUT_OFFSET, &offset_b, sizeof(offset_b)));
                }
                if(prob.buffer_offset_c != 0)
                {
                    const int64_t offset_c = static_cast<int64_t>(prob.buffer_offset_c);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matC, HIPBLASLT_MATRIX_LAYOUT_OFFSET, &offset_c, sizeof(offset_c)));
                }
                if(prob.buffer_offset_d != 0)
                {
                    const int64_t offset_d = static_cast<int64_t>(prob.buffer_offset_d);
                    THROW_IF_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                        matD, HIPBLASLT_MATRIX_LAYOUT_OFFSET, &offset_d, sizeof(offset_d)));
                }
            }
            THROW_IF_HIPBLASLT_ERROR(
                hipblasLtMatmulDescCreate(&matmulDesc,
                                          hipblaslt_compute_type_for<Ti, Tc>(prob.handle),
                                          hipblaslt_scaletype<Ti>));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(int32_t)));
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(int32_t)));

            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatmulPreferenceCreate(&pref));
            THROW_IF_HIPBLASLT_ERROR(
                hipblasLtMatmulPreferenceSetAttribute(pref,
                                                      HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &max_workspace_size,
                                                      sizeof(max_workspace_size)));

            std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResults;
            if(explicit_solution)
            {
                std::vector<int> solution_index_vec(1, solution_index - 1);
                if(hipblaslt_ext::getAlgosFromIndex(handle, solution_index_vec, heuristicResults)
                       != HIPBLAS_STATUS_SUCCESS
                   || heuristicResults.empty())
                {
                    rocblas_internal_ostream msg;
                    print_if_verbose(
                        msg << "rocBLAS warning: hipBLASLt cannot find specified solution index!");
                    throw rocblas_status_invalid_value;
                }
                heuristicResult = heuristicResults[0];
            }
            if(heuristicResult.algo.data[0] != 0)
            {
                THROW_IF_HIPBLASLT_ERROR(hipblaslt_ext::isSolutionSupported(&heuristicResult,
                                                                            handle,
                                                                            matmulDesc,
                                                                            prob.alpha,
                                                                            matA,
                                                                            matB,
                                                                            prob.beta,
                                                                            matC,
                                                                            matD,
                                                                            &workspaceSize,
                                                                            &returnedAlgoCount));
            }
            else
            {
                THROW_IF_HIPBLASLT_ERROR(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                                         matmulDesc,
                                                                         matA,
                                                                         matB,
                                                                         matC,
                                                                         matD,
                                                                         pref,
                                                                         requestedAlgoCount,
                                                                         &heuristicResult,
                                                                         &returnedAlgoCount));
            }

            CHECK_SOLUTION_FOUND(returnedAlgoCount);
            CHECK_RETURNED_WORKSPACE_SIZE(workspaceSize, max_workspace_size);
        }
        if(solution_query)
            return rocblas_status_success;

        auto gsu_malloc = prob.handle->gsu_malloc_by_size(workspaceSize);
        if(!gsu_malloc)
        {
            throw rocblas_status_memory_error;
        }
        workspace = prob.handle->gsu_workspace;
        hipblaslt_alpha_beta_type<Tc> alpha, beta;
        if(prob.alpha != nullptr)
        {
            auto tmp = *prob.alpha;
            alpha    = tmp;
        }
        else
            throw rocblas_status_invalid_value;
        if(prob.beta != nullptr)
        {
            auto tmp = *prob.beta;
            beta     = tmp;
        }
        else
            throw rocblas_status_invalid_value;
        if(!prob.strided_batch)
        {
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatmul(handle,
                                                     matmulDesc,
                                                     &alpha,
                                                     (void*)prob.batch_A,
                                                     matA,
                                                     (void*)prob.batch_B,
                                                     matB,
                                                     &beta,
                                                     (void*)prob.batch_C,
                                                     matC,
                                                     (void*)prob.batch_D,
                                                     matD,
                                                     &heuristicResult.algo,
                                                     workspace,
                                                     workspaceSize,
                                                     prob.handle->get_stream()));
        }
        else
        {
            THROW_IF_HIPBLASLT_ERROR(hipblasLtMatmul(handle,
                                                     matmulDesc,
                                                     &alpha,
                                                     prob.A + prob.buffer_offset_a,
                                                     matA,
                                                     prob.B + prob.buffer_offset_b,
                                                     matB,
                                                     &beta,
                                                     prob.C + prob.buffer_offset_c,
                                                     matC,
                                                     prob.D + prob.buffer_offset_d,
                                                     matD,
                                                     &heuristicResult.algo,
                                                     workspace,
                                                     workspaceSize,
                                                     prob.handle->get_stream()));
        }
    }
    catch(rocblas_status& e)
    {
        rocblas_internal_ostream msg;
        print_if_verbose(msg << "rocBLAS error: hipBLASLt execution failed with rocblas_status: "
                             << rocblas_status_to_string(e));
        status = map_explicit_solution_index_status(e, algo, solution_index);
    }
    catch(std::exception& e)
    {
        rocblas_internal_ostream msg;
        print_if_verbose(msg << "rocBLAS error: hipBLASLt execution failed with exception: "
                             << e.what());
        status = explicit_solution ? rocblas_status_invalid_value : rocblas_status_internal_error;
    }
    if(!cached_plan)
    {
        if(plan_cache && status == rocblas_status_success)
        {
            plan_cache->add_plan(plan_key, std::move(new_plan));
        }
        else
        {
            new_plan.reset(status); // an error from a destroy call goes to status
        }
    }
    return map_explicit_solution_index_status(status, algo, solution_index);
#else

    if(prob.strided_batch) // strided or non batched
    {
        auto gemm = ConstructHipBlasLTGemm(prob);

        size_t                           workspace_size = 0;
        hipblasLtMatmulHeuristicResult_t heuristicResult;

        auto init = hipBlasLTInit(gemm,
                                  algo,
                                  solution_index,
                                  solution_query,
                                  prob.handle,
                                  workspace_size,
                                  heuristicResult);
        if(solution_query)
        {
            return init; // early return either success or invalid value
        }
        else if(rocblas_status_success != init)
        {
            return init;
        }

        auto gsu_malloc = prob.handle->gsu_malloc_by_size(workspace_size);

        if(!gsu_malloc)
        {
            return rocblas_status_memory_error;
        }

        void* d_workspace = prob.handle->gsu_workspace;

        if(gemm.initialize(heuristicResult.algo, d_workspace, false) != HIPBLAS_STATUS_SUCCESS)
        {
            rocblas_internal_ostream msg;
            print_if_verbose(msg << "rocBLAS error: hipBLASLt initialization failed!");
            return map_explicit_solution_index_status(
                rocblas_status_internal_error, algo, solution_index);
        }
        if(gemm.run(prob.handle->get_stream()) != HIPBLAS_STATUS_SUCCESS)
        {
            rocblas_internal_ostream msg;
            print_if_verbose(msg << "rocBLAS warning: hipBLASLt execution failed!");
            return map_explicit_solution_index_status(
                rocblas_status_internal_error, algo, solution_index);
        }
    }
    else
    {
        auto gemm         = ConstructHipBlasLTGroupedGemm(prob);
        auto userArgsSize = prob.batch_count * sizeof(hipblaslt_ext::UserArguments);

        size_t                           workspace_size = 0;
        hipblasLtMatmulHeuristicResult_t heuristicResult;

        auto init = hipBlasLTInit(gemm,
                                  algo,
                                  solution_index,
                                  solution_query,
                                  prob.handle,
                                  workspace_size,
                                  heuristicResult,
                                  userArgsSize);
        if(solution_query)
        {
            return init; // early return either success or invalid value
        }
        else if(rocblas_status_success != init)
        {
            return init;
        }

        auto gsu_malloc = prob.handle->gsu_malloc_by_size(workspace_size);

        if(!gsu_malloc)
        {
            return rocblas_status_memory_error;
        }
        void* d_workspace = prob.handle->gsu_workspace;

        if(gemm.initialize(heuristicResult.algo, d_workspace, false) != HIPBLAS_STATUS_SUCCESS)
        {
            rocblas_internal_ostream msg;
            print_if_verbose(msg << "rocBLAS error: hipBLASLt initialization failed!");
            return map_explicit_solution_index_status(
                rocblas_status_internal_error, algo, solution_index);
        }

        hipblaslt_ext::UserArguments* userArgs;
        RETURN_IF_HIP_ERROR(hipHostMalloc(&userArgs, userArgsSize));
        gemm.getDefaultValueForDeviceUserArguments(userArgs);

        // Copy them to device memory
        hipblaslt_ext::UserArguments* d_userArgs
            = (hipblaslt_ext::UserArguments*)((char*)(prob.handle->gsu_workspace)
                                              + (workspace_size - userArgsSize));
        RETURN_IF_HIP_ERROR(hipMemcpy(d_userArgs, userArgs, userArgsSize, hipMemcpyHostToDevice));
        RETURN_IF_HIP_ERROR(hipHostFree(userArgs));

        if(gemm.run(d_userArgs, prob.handle->get_stream()) != HIPBLAS_STATUS_SUCCESS)
        {
            rocblas_internal_ostream msg;
            print_if_verbose(msg << "rocBLAS warning: hipBLASLt execution failed!");
            return map_explicit_solution_index_status(
                rocblas_status_internal_error, algo, solution_index);
        }
    }
    return rocblas_status_success;
#endif
}

template <typename Ti, typename To, typename Tc>
rocblas_status getAllSolutionsHipBlasLT(const RocblasContractionProblem<Ti, To, Tc>& prob,
                                        rocblas_tensile_get_solution_option          option,
                                        rocblas_int*                                 list_array,
                                        rocblas_int*                                 list_size)
{

    constexpr bool is_complex = rocblas_is_complex<Ti> || rocblas_is_complex<Tc>;
    rocblas_status status     = rocblas_status_success;
    int            added_sols = 0;

    if(is_complex)
    {
        // TODO: revisit with any hipblaslt support changes, or with query of hipblaslt for support
        if(list_array == nullptr)
        {
            *list_size = 0;
        }
    }
    else
    {
        hipblasLtHandle_t& handle = *(prob.handle->getHipblasLtHandle());

        auto map_hipblaslt_to_rocblas_index = [](auto h) {
            // -1 getIndexFromAlgo if index is less than zero
            rocblas_int idx = hipblaslt_ext::getIndexFromAlgo(h.algo);
            if(idx < 0)
                return c_rocblas_bad_solution_index; // flag with bad index
            return idx + 1; // convert to one based index
        };

        if(option == MATCHES_TYPE)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResults;
            std::vector<hipblasOperation_t> ops = {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C};
            hipblaslt_ext::GemmType         gemmType;
#if defined(HIPBLASLT_VERSION_MAJOR) && defined(HIPBLASLT_VERSION_MINOR) \
    && defined(HIPBLASLT_VERSION_PATCH)                                  \
    && (HIPBLASLT_VERSION_MAJOR > 1                                      \
        || (HIPBLASLT_VERSION_MAJOR == 1                                 \
            && (HIPBLASLT_VERSION_MINOR > 4                              \
                || (HIPBLASLT_VERSION_MINOR == 4 && HIPBLASLT_VERSION_PATCH >= 1))))
            gemmType = hipblaslt_ext::GemmType::HIPBLASLT_GEMM;
#else
            gemmType = prob.strided_batch ? hipblaslt_ext::GemmType::HIPBLASLT_GEMM
                                          : hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM;
#endif
            for(auto op1 : ops)
            {
                for(auto op2 : ops)
                {
                    std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResults_temp;
                    auto fetch = hipblaslt_ext::getAllAlgos(
                        handle,
                        gemmType,
                        op1,
                        op2,
                        hipblaslt_datatype<Ti>,
                        hipblaslt_datatype<Ti>,
                        hipblaslt_datatype<To>,
                        hipblaslt_datatype<To>,
                        hipblaslt_compute_type_for<Ti, Tc>(prob.handle),
                        heuristicResults_temp);

                    heuristicResults.insert(heuristicResults.end(),
                                            heuristicResults_temp.begin(),
                                            heuristicResults_temp.end());
                }
            }

            // Convert to indexes and remove duplicates.
            std::vector<rocblas_int> heuristicIndexes(heuristicResults.size());
            std::transform(heuristicResults.begin(),
                           heuristicResults.end(),
                           heuristicIndexes.begin(),
                           map_hipblaslt_to_rocblas_index);
            std::sort(heuristicIndexes.begin(), heuristicIndexes.end());
            auto itr = std::unique(heuristicIndexes.begin(), heuristicIndexes.end());
            heuristicIndexes.resize(std::distance(heuristicIndexes.begin(), itr));
            if(!heuristicIndexes.empty() && heuristicIndexes.back() == c_rocblas_bad_solution_index)
            {
                heuristicIndexes.pop_back();
            }

            if(list_array == nullptr)
            {
                *list_size = heuristicIndexes.size();
            }
            else
            {
                auto it = heuristicIndexes.begin();
                while(added_sols < *list_size && it != heuristicIndexes.end())
                {
                    list_array[added_sols++] = *it;
                    ++it;
                }
                int i = added_sols;
                while(i < *list_size)
                {
                    list_array[i++] = c_rocblas_default_solution;
                }
            }
        }
        else if(option == CAN_SOLVE)
        {
            hipblaslt_ext::GemmType gemmType;
#if defined(HIPBLASLT_VERSION_MAJOR) && defined(HIPBLASLT_VERSION_MINOR) \
    && defined(HIPBLASLT_VERSION_PATCH)                                  \
    && (HIPBLASLT_VERSION_MAJOR > 1                                      \
        || (HIPBLASLT_VERSION_MAJOR == 1                                 \
            && (HIPBLASLT_VERSION_MINOR > 4                              \
                || (HIPBLASLT_VERSION_MINOR == 4 && HIPBLASLT_VERSION_PATCH >= 1))))
            gemmType = hipblaslt_ext::GemmType::HIPBLASLT_GEMM;
#else
            gemmType = prob.strided_batch ? hipblaslt_ext::GemmType::HIPBLASLT_GEMM
                                          : hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM;
#endif
            std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResults;
            auto                                          fetch = hipblaslt_ext::getAllAlgos(handle,
                                                    gemmType,
                                                    (hipblasOperation_t)prob.trans_a,
                                                    (hipblasOperation_t)prob.trans_b,
                                                    hipblaslt_datatype<Ti>,
                                                    hipblaslt_datatype<Ti>,
                                                    hipblaslt_datatype<To>,
                                                    hipblaslt_datatype<To>,
                                                    hipblaslt_compute_type_for<Ti, Tc>(prob.handle),
                                                    heuristicResults);

            std::shared_ptr<hipblaslt_ext::GemmInstance> gemm;

            if(prob.strided_batch)
            {
                gemm = std::make_shared<hipblaslt_ext::GemmInstance>(ConstructHipBlasLTGemm(prob));
            }
            else
            {
                gemm = std::make_shared<hipblaslt_ext::GemmInstance>(
                    ConstructHipBlasLTGroupedGemm(prob));
            }

            size_t retSize   = heuristicResults.size();
            size_t iter_size = list_array == nullptr ? retSize : *list_size;

            auto   it = heuristicResults.begin();
            size_t tmpWorkspaceSize;
            while(added_sols < iter_size && it != heuristicResults.end())
            {
                if(gemm->isAlgoSupported(it->algo, tmpWorkspaceSize) == HIPBLAS_STATUS_SUCCESS)
                {
                    if(list_array != nullptr)
                    {
                        int solution_index = map_hipblaslt_to_rocblas_index(*it);
                        if(solution_index != c_rocblas_bad_solution_index)
                            list_array[added_sols++] = solution_index;
                        else
                            --retSize;
                    }
                }
                else
                {
                    --retSize;
                }
                ++it;
            }

            if(list_array == nullptr)
            {
                *list_size = retSize;
            }
            else
            {
                int i = added_sols;
                while(i < *list_size)
                {
                    list_array[i++] = c_rocblas_default_solution;
                }
            }
        }
        else
        {
            return rocblas_status_invalid_value;
        }
    }

    // inject rocblas source-code gemv if applicable
    rocblas_status rocblasSolStatus
        = getRocblasSolutions(prob, option, list_array, list_size, added_sols);

    if(rocblasSolStatus != rocblas_status_continue)
        return rocblasSolStatus;

    return status;
}

/******************************************************************************
 * Intantiate the cases of runContractionProblemHipBlasLT which are needed to satisfy  *
 * rocBLAS dependencies. This file's template functions are not defined in a  *
 * header file, in order to keep hipBLASLt and rocBLAS separate.                *
 ******************************************************************************/

// Non-HPA/GEMM types
template rocblas_status runContractionProblemHipBlasLT(
    const RocblasContractionProblem<rocblas_half>&, rocblas_gemm_algo algo, int32_t solution_index);

template rocblas_status runContractionProblemHipBlasLT(const RocblasContractionProblem<float>&,
                                                       rocblas_gemm_algo algo,
                                                       int32_t           solution_index);

template rocblas_status runContractionProblemHipBlasLT(const RocblasContractionProblem<double>&,
                                                       rocblas_gemm_algo algo,
                                                       int32_t           solution_index);

template rocblas_status
    runContractionProblemHipBlasLT(const RocblasContractionProblem<rocblas_float_complex>&,
                                   rocblas_gemm_algo algo,
                                   int32_t           solution_index);

template rocblas_status
    runContractionProblemHipBlasLT(const RocblasContractionProblem<rocblas_double_complex>&,
                                   rocblas_gemm_algo algo,
                                   int32_t           solution_index);

// HPA types
template rocblas_status runContractionProblemHipBlasLT(
    const RocblasContractionProblem<rocblas_half, rocblas_half, float>&,
    rocblas_gemm_algo algo,
    int32_t           solution_index);

template rocblas_status
    runContractionProblemHipBlasLT(const RocblasContractionProblem<rocblas_half, float, float>&,
                                   rocblas_gemm_algo algo,
                                   int32_t           solution_index);

template rocblas_status runContractionProblemHipBlasLT(
    const RocblasContractionProblem<rocblas_bfloat16, rocblas_bfloat16, float>&,
    rocblas_gemm_algo algo,
    int32_t           solution_index);

template rocblas_status
    runContractionProblemHipBlasLT(const RocblasContractionProblem<rocblas_bfloat16, float, float>&,
                                   rocblas_gemm_algo algo,
                                   int32_t           solution_index);

template rocblas_status
    runContractionProblemHipBlasLT(const RocblasContractionProblem<int8_t, int32_t, int32_t>&,
                                   rocblas_gemm_algo algo,
                                   int32_t           solution_index);

// ********** get all solutions explicits ********
// Non-HPA/GEMM types
template rocblas_status getAllSolutionsHipBlasLT(const RocblasContractionProblem<rocblas_half>&,
                                                 rocblas_tensile_get_solution_option option,
                                                 rocblas_int*                        list_array,
                                                 rocblas_int*                        list_size);

template rocblas_status getAllSolutionsHipBlasLT(const RocblasContractionProblem<float>&,
                                                 rocblas_tensile_get_solution_option option,
                                                 rocblas_int*                        list_array,
                                                 rocblas_int*                        list_size);

template rocblas_status getAllSolutionsHipBlasLT(const RocblasContractionProblem<double>&,
                                                 rocblas_tensile_get_solution_option option,
                                                 rocblas_int*                        list_array,
                                                 rocblas_int*                        list_size);

template rocblas_status
    getAllSolutionsHipBlasLT(const RocblasContractionProblem<rocblas_float_complex>&,
                             rocblas_tensile_get_solution_option option,
                             rocblas_int*                        list_array,
                             rocblas_int*                        list_size);

template rocblas_status
    getAllSolutionsHipBlasLT(const RocblasContractionProblem<rocblas_double_complex>&,
                             rocblas_tensile_get_solution_option option,
                             rocblas_int*                        list_array,
                             rocblas_int*                        list_size);

// HPA types
template rocblas_status
    getAllSolutionsHipBlasLT(const RocblasContractionProblem<rocblas_half, rocblas_half, float>&,
                             rocblas_tensile_get_solution_option option,
                             rocblas_int*                        list_array,
                             rocblas_int*                        list_size);

template rocblas_status
    getAllSolutionsHipBlasLT(const RocblasContractionProblem<rocblas_half, float, float>&,
                             rocblas_tensile_get_solution_option option,
                             rocblas_int*                        list_array,
                             rocblas_int*                        list_size);

template rocblas_status getAllSolutionsHipBlasLT(
    const RocblasContractionProblem<rocblas_bfloat16, rocblas_bfloat16, float>&,
    rocblas_tensile_get_solution_option option,
    rocblas_int*                        list_array,
    rocblas_int*                        list_size);

template rocblas_status
    getAllSolutionsHipBlasLT(const RocblasContractionProblem<rocblas_bfloat16, float, float>&,
                             rocblas_tensile_get_solution_option option,
                             rocblas_int*                        list_array,
                             rocblas_int*                        list_size);

template rocblas_status
    getAllSolutionsHipBlasLT(const RocblasContractionProblem<int8_t, int32_t, int32_t>&,
                             rocblas_tensile_get_solution_option option,
                             rocblas_int*                        list_array,
                             rocblas_int*                        list_size);
