// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The logs name the data types that the library accepts and the transposes it applies.

#include "device_vector.hpp"
#include "scoped_env.hpp"
#include "utility.hpp"

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt.h>

#include <complex>
#include <cstdlib>

namespace
{
    using test_env::ScopedEnv;

    void createLayoutAndExit(hipDataType type)
    {
        hipblasLtMatrixLayout_t layout = nullptr;
        if(hipblasLtMatrixLayoutCreate(&layout, type, 16, 16, 16) != HIPBLAS_STATUS_SUCCESS)
            std::exit(1);
        hipblasLtMatrixLayoutDestroy(layout);
        std::exit(0);
    }

    // Exits with 0 once a complex GEMM with these operations was launched.
    void complexMatmulAndExit(hipblasOperation_t opA, hipblasOperation_t opB)
    {
        constexpr int n      = 16;
        const auto    launch = [&] {
            hipblaslt_local_handle             handle;
            hipblaslt_local_matrix_layout      layout(n, n, n, HIP_C_32F);
            hipblaslt_local_matmul_descr       desc(opA, opB, HIPBLAS_COMPUTE_32F, HIP_C_32F);
            hipblaslt_local_preference         pref;
            device_vector<std::complex<float>> a(n * n), b(n * n), c(n * n), d(n * n);
            std::complex<float>                alpha = 1, beta = 0;
            hipblasLtMatmulHeuristicResult_t   result{};
            int                                returned = 0;
            return a.memcheck() == hipSuccess && b.memcheck() == hipSuccess
                   && c.memcheck() == hipSuccess && d.memcheck() == hipSuccess
                   && hipblasLtMatmulAlgoGetHeuristic(
                          handle, desc, layout, layout, layout, layout, pref, 1, &result, &returned)
                          == HIPBLAS_STATUS_SUCCESS
                   && returned == 1
                   && hipblasLtMatmul(handle,
                                      desc,
                                      &alpha,
                                      a,
                                      layout,
                                      b,
                                      layout,
                                      &beta,
                                      c,
                                      layout,
                                      d,
                                      layout,
                                      &result.algo,
                                      nullptr,
                                      0,
                                      nullptr)
                          == HIPBLAS_STATUS_SUCCESS
                   && hipDeviceSynchronize() == hipSuccess;
        };
        std::exit(launch() ? 0 : 1);
    }

    TEST(DataTypeNames, pre_checkin_LayoutLogNamesInt32AndComplexTypes)
    {
        // The logger reads its environment once per process, so each case runs in a
        // newly started copy of this binary and the test matches the copy's stderr.
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ScopedEnv level("HIPBLASLT_LOG_LEVEL", "5");
        ScopedEnv file("HIPBLASLT_LOG_FILE", nullptr);

        EXPECT_EXIT(createLayoutAndExit(HIP_R_32I), ::testing::ExitedWithCode(0), "type=R_32I ");
        EXPECT_EXIT(createLayoutAndExit(HIP_C_32F), ::testing::ExitedWithCode(0), "type=C_32F ");
        EXPECT_EXIT(createLayoutAndExit(HIP_C_64F), ::testing::ExitedWithCode(0), "type=C_64F ");
    }

    // A replayed command must conjugate the operands the GEMM conjugated: T in place of C computes
    // a different product.
    TEST(BenchLog, pre_checkin_ConjugateTransposeIsLoggedAsC)
    {
        const int arch = hipblaslt_get_arch();
        if(arch != 942 && arch != 950 && arch != 1250 && arch != 1251)
            GTEST_SKIP() << "No complex fp32 kernels";
        // As above, each case runs in a newly started copy of this binary.
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ScopedEnv level("HIPBLASLT_LOG_LEVEL", nullptr);
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32"); // bench commands
        ScopedEnv file("HIPBLASLT_LOG_FILE", nullptr);

        EXPECT_EXIT(complexMatmulAndExit(HIPBLAS_OP_C, HIPBLAS_OP_T),
                    ::testing::ExitedWithCode(0),
                    "--transA C --transB T ");
        EXPECT_EXIT(complexMatmulAndExit(HIPBLAS_OP_T, HIPBLAS_OP_C),
                    ::testing::ExitedWithCode(0),
                    "--transA T --transB C ");
    }
} // namespace
