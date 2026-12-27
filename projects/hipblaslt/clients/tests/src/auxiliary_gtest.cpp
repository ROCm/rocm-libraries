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
#include "hipblaslt_data.hpp"
#include "hipblaslt_datatype2string.hpp"
#include "hipblaslt_test.hpp"
#include "testing_aux_check_numerics_gemm.hpp"
#include "testing_auxiliary.hpp"
#include <array>
#include <cctype>
#include <cstring>
#include <type_traits>

namespace
{
#if HIP_FP8_TYPE_FNUZ
    // Compile-time regression coverage: this conversion must be callable from
    // device code on architectures with native FNUZ support, including gfx942.
    __global__ void hipblaslt_bf8_fnuz_to_half(hipblaslt_bf8_fnuz value, _Float16* output)
    {
        *output = static_cast<_Float16>(value);
    }
#endif

    void checkTf32HeuristicAlgorithms(int64_t m, int64_t n, int64_t k)
    {
        const float                  alpha = 1.0f, beta = 0.0f;
        const size_t                 maxWorkspace = 32 * 1024 * 1024;
        hipblaslt_local_handle       handle;
        hipblaslt_local_matmul_descr desc(
            HIPBLAS_OP_N, HIPBLAS_OP_N, HIPBLAS_COMPUTE_32F_FAST_TF32, HIP_R_32F);
        hipblaslt_local_matmul_descr fp32(
            HIPBLAS_OP_N, HIPBLAS_OP_N, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblaslt_local_matrix_layout a(m, k, m, HIP_R_32F), b(k, n, k, HIP_R_32F),
            cd(m, n, m, HIP_R_32F);
        hipblaslt_local_preference pref;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &maxWorkspace,
                                                        sizeof(maxWorkspace)),
                  HIPBLAS_STATUS_SUCCESS);

        std::array<hipblasLtMatmulHeuristicResult_t, 32> results{};
        int                                              count = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, a, b, cd, cd, pref, results.size(), results.data(), &count),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(count, 0);

        for(int i = 0; i < count; ++i)
        {
            SCOPED_TRACE(i);
            auto&  result    = results[i];
            size_t workspace = size_t(-1);
            EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(
                          handle, desc, &alpha, a, b, &beta, cd, cd, result.algo, workspace),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(workspace, result.workspaceSize);

            if(result.workspaceSize != 0)
            {
                // Only the FP32 fallback has the explicit cap check. Native TF32
                // candidates still use their original support checks.
                auto   fp32Algo      = result.algo;
                size_t fp32Workspace = 0;
                if(hipblaslt_ext::matmulIsAlgoSupported(
                       handle, fp32, &alpha, a, b, &beta, cd, cd, fp32Algo, fp32Workspace)
                   != HIPBLAS_STATUS_SUCCESS)
                    continue;

                EXPECT_EQ(workspace, fp32Workspace);
                auto tooSmall                = result.algo;
                tooSmall.max_workspace_bytes = result.workspaceSize - 1;
                EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(
                              handle, desc, &alpha, a, b, &beta, cd, cd, tooSmall, workspace),
                          HIPBLAS_STATUS_INVALID_VALUE);
            }
        }
    }

    TEST(MatmulAlgoSupport, smoke_Tf32HeuristicAlgorithms)
    {
        // ROCM-36117: this problem uses FP32 fallback on gfx1151.
        checkTf32HeuristicAlgorithms(64, 48, 32);
    }

    TEST(MatmulAlgoSupport, smoke_Tf32HeuristicAlgorithmsWithLongReduction)
    {
        // Small output and long K give split-K algorithms with workspace a chance to rank.
        checkTf32HeuristicAlgorithms(128, 128, 4096);
    }

    // ----------------------------------------------------------------------------
    // aux
    // ----------------------------------------------------------------------------

    struct aux_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "aux_handle_init_bad_arg"))
                testing_aux_handle_init_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_handle_destroy_bad_arg"))
                testing_aux_handle_destroy_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_handle"))
                testing_aux_handle(arg);
            else if(!strcmp(arg.function, "aux_mat_init_bad_arg"))
                testing_aux_mat_init_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_mat_init_arg"))
                testing_aux_mat_init(arg);
            else if(!strcmp(arg.function, "aux_mat_destroy_bad_arg"))
                testing_aux_mat_destroy_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_mat_set_attr_bad_arg"))
                testing_aux_mat_set_attr_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_mat_get_attr_bad_arg"))
                testing_aux_mat_get_attr_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_mat_set_get_attr"))
                testing_aux_mat_set_get_attr(arg);
            else if(!strcmp(arg.function, "aux_matmul_init_bad_arg"))
                testing_aux_matmul_init_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_matmul_init"))
                testing_aux_matmul_init(arg);
            else if(!strcmp(arg.function, "aux_matmul_set_attr_bad_arg"))
                testing_aux_matmul_set_attr_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_matmul_get_attr_bad_arg"))
                testing_aux_matmul_get_attr_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_matmul_set_get_attr"))
                testing_aux_matmul_set_get_attr(arg);
            else if(!strcmp(arg.function, "aux_matmul_pref_get_attr_bad_arg"))
                testing_aux_matmul_pref_get_attr_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_matmul_pref_get_attr"))
                testing_aux_matmul_pref_get_attr(arg);
            else if(!strcmp(arg.function, "aux_matmul_sm_count_target"))
                testing_aux_matmul_sm_count_target(arg);
            else if(!strcmp(arg.function, "aux_matmul_streamk_tile_scheduling_ext"))
                testing_aux_matmul_streamk_tile_scheduling_ext(arg);
            else if(!strcmp(arg.function, "aux_matmul_uniform_summation_order_ext"))
                testing_aux_matmul_uniform_summation_order_ext(arg);
            else if(!strcmp(arg.function, "aux_matmul_pref_sm_count_target"))
                testing_aux_matmul_pref_sm_count_target(arg);
            else if(!strcmp(arg.function, "aux_matmul_alg_init_bad_arg"))
                testing_aux_matmul_alg_init_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_matmul_alg_init"))
                testing_aux_matmul_alg_init(arg);
            else if(!strcmp(arg.function, "aux_get_sol_with_null_biasaddr"))
                testing_aux_get_sol_with_null_biasaddr(arg);
            else if(!strcmp(arg.function, "aux_get_sol_with_zero_alpha_null_a_b"))
                testing_aux_get_sol_with_zero_alpha_null_a_b(arg);
            else if(!strcmp(arg.function, "aux_get_sol_with_zero_alpha_null_a_b_ext"))
                testing_aux_get_sol_with_zero_alpha_null_a_b_ext(arg);
            else if(!strcmp(arg.function, "aux_f16_alpha_null_a_b"))
                testing_aux_f16_alpha_null_a_b(arg);
            else if(!strcmp(arg.function, "aux_f16_alpha_null_a_b_ext"))
                testing_aux_f16_alpha_null_a_b_ext(arg);
            else if(!strcmp(arg.function, "aux_c32_alpha_null_a_b_ext"))
                testing_aux_c32_alpha_null_a_b_ext(arg);
            else if(!strcmp(arg.function, "aux_matmul_alg_get_attr_bad_arg"))
                testing_aux_matmul_alg_get_attr_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_matmul_plan_init_bad_arg"))
                testing_aux_matmul_pref_init_bad_arg(arg);
            else if(!strcmp(arg.function, "aux_matmul_plan_init"))
                testing_aux_matmul_pref_init(arg);
            else if(!strcmp(arg.function, "aux_matmul_alg_null_matmul"))
                testing_aux_matmul_alg_null_matmul(arg);
            else if(!strcmp(arg.function, "aux_matmul_swish"))
                testing_aux_matmul_swish(arg);
            else if(!strcmp(arg.function, "aux_matmul_bad_ws_size"))
                testing_aux_matmul_bad_ws_size(arg);
#ifdef CODE_COVERAGE
            else if(!strcmp(arg.function, "aux_auxiliary_func"))
                testing_aux_auxiliary_func(arg);
            else if(!strcmp(arg.function, "aux_float8_func"))
                testing_aux_float8_func(arg);
            else if(!strcmp(arg.function, "aux_hipblaslt_ext_op_func"))
                testing_aux_hipblaslt_ext_op_func(arg);
            else if(!strcmp(arg.function, "aux_rocblaslt_utility_func"))
                testing_aux_rocblaslt_utility_func(arg);
            else if(!strcmp(arg.function, "aux_status_func"))
                testing_aux_status_func(arg);
            else if(!strcmp(arg.function, "aux_hipblaslt_func"))
                testing_aux_hipblaslt_func(arg);
            else if(!strcmp(arg.function, "aux_tensile_host_func"))
                testing_aux_tensile_host_func(arg);
            else if(!strcmp(arg.function, "aux_tuple_helper_equal_func"))
                testing_aux_tuple_helper_equal_func(arg);
#ifdef HIPBLASLT_USE_ROCROLLER
            else if(!strcmp(arg.function, "aux_rocblaslt_rocroller_host_func"))
                testing_aux_rocblaslt_rocroller_host_func(arg);
#endif
            else if(!strcmp(arg.function, "aux_check_numerics_func"))
                testing_aux_check_numerics_func(arg);
#endif
            else if(!strcmp(arg.function, "aux_check_numerics_gemm"))
                testing_aux_check_numerics_gemm(arg);
            else if(!strcmp(arg.function, "aux_mat_copy"))
                testing_aux_mat_copy(arg);
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    struct aux_test : RocBlasLt_Test<aux_test, aux_testing>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "aux_handle_init_bad_arg")
                   || !strcmp(arg.function, "aux_handle_destroy_bad_arg")
                   || !strcmp(arg.function, "aux_handle")
                   || !strcmp(arg.function, "aux_mat_init_bad_arg")
                   || !strcmp(arg.function, "aux_mat_init_arg")
                   || !strcmp(arg.function, "aux_mat_destroy_bad_arg")
                   || !strcmp(arg.function, "aux_mat_set_attr_bad_arg")
                   || !strcmp(arg.function, "aux_mat_get_attr_bad_arg")
                   || !strcmp(arg.function, "aux_mat_set_get_attr")
                   || !strcmp(arg.function, "aux_matmul_init_bad_arg")
                   || !strcmp(arg.function, "aux_matmul_init")
                   || !strcmp(arg.function, "aux_matmul_set_attr_bad_arg")
                   || !strcmp(arg.function, "aux_matmul_get_attr_bad_arg")
                   || !strcmp(arg.function, "aux_matmul_set_get_attr")
                   || !strcmp(arg.function, "aux_matmul_alg_init_bad_arg")
                   || !strcmp(arg.function, "aux_matmul_alg_init")
                   || !strcmp(arg.function, "aux_get_sol_with_null_biasaddr")
                   || !strcmp(arg.function, "aux_get_sol_with_zero_alpha_null_a_b")
                   || !strcmp(arg.function, "aux_get_sol_with_zero_alpha_null_a_b_ext")
                   || !strcmp(arg.function, "aux_f16_alpha_null_a_b")
                   || !strcmp(arg.function, "aux_f16_alpha_null_a_b_ext")
                   || !strcmp(arg.function, "aux_c32_alpha_null_a_b_ext")
                   || !strcmp(arg.function, "aux_matmul_alg_get_attr_bad_arg")
                   || !strcmp(arg.function, "aux_matmul_plan_init_bad_arg")
                   || !strcmp(arg.function, "aux_matmul_plan_init")
                   || !strcmp(arg.function, "aux_matmul_alg_null_matmul")
                   || !strcmp(arg.function, "aux_matmul_bad_ws_size")
                   || !strcmp(arg.function, "aux_matmul_pref_get_attr_bad_arg")
                   || !strcmp(arg.function, "aux_matmul_pref_get_attr")
                   || !strcmp(arg.function, "aux_matmul_sm_count_target")
                   || !strcmp(arg.function, "aux_matmul_swish")
                   || !strcmp(arg.function, "aux_matmul_streamk_tile_scheduling_ext")
                   || !strcmp(arg.function, "aux_matmul_uniform_summation_order_ext")
                   || !strcmp(arg.function, "aux_matmul_pref_sm_count_target")
#ifdef CODE_COVERAGE
                   || !strcmp(arg.function, "aux_auxiliary_func")
                   || !strcmp(arg.function, "aux_float8_func")
                   || !strcmp(arg.function, "aux_hipblaslt_ext_op_func")
                   || !strcmp(arg.function, "aux_rocblaslt_utility_func")
                   || !strcmp(arg.function, "aux_status_func")
                   || !strcmp(arg.function, "aux_hipblaslt_func")
                   || !strcmp(arg.function, "aux_tensile_host_func")
                   || !strcmp(arg.function, "aux_tuple_helper_equal_func")
#ifdef HIPBLASLT_USE_ROCROLLER
                   || !strcmp(arg.function, "aux_rocblaslt_rocroller_host_func")
#endif
                   || !strcmp(arg.function, "aux_check_numerics_func")
#endif
                   || !strcmp(arg.function, "aux_check_numerics_gemm")
                   || !strcmp(arg.function, "aux_mat_copy");
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            RocBlasLt_TestName<aux_test> name(arg.name);

            name << hip_datatype_to_string(arg.a_type);

            return std::move(name);
        }
    };

    TEST_P(aux_test, conversion)
    {
        run_test_on_devices(GetParam(), aux_testing{});
    }
    INSTANTIATE_TEST_CATEGORIES(aux_test);

} // namespace
