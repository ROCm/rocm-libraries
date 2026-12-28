// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "cblas_interface.hpp"
#include "hipblaslt_arguments.hpp"

#include <gtest/gtest.h>

#include <vector>

// The FP64 CPU reference must compute in double. The small-size path used to accumulate in float,
// which is ~1e-8 relative error with non-integer data and alpha. Allow only double rounding
// differences (operation order), K = 1, beta = 0: D = alpha * a * b.
TEST(HostUnitCblasReference, smoke_Fp64GemmKeepsDoublePrecision)
{
    constexpr int64_t   m = 4, n = 3, k = 1;
    std::vector<double> A(m * k), B(k * n), D(m * n, 0.0);
    for(int64_t i = 0; i < m; i++)
        A[i] = 0.1 + 1e-3 * double(i);
    for(int64_t j = 0; j < n; j++)
        B[j] = 0.3 - 1e-3 * double(j);
    const double alphaValue = 0.1;

    computeTypeInterface alpha{}, beta{}, scale{};
    set_computeInterface(alpha, alphaValue, HIP_R_64F, HIP_R_64F);
    set_computeInterface(beta, 0.0, HIP_R_64F, HIP_R_64F);
    set_computeInterface(scale, 1.0, HIP_R_64F, HIP_R_64F);

    cblas_gemm(HIPBLAS_OP_N,
               HIPBLAS_OP_N,
               m,
               n,
               k,
               alpha,
               A.data(),
               m,
               B.data(),
               k,
               beta,
               D.data(),
               m,
               nullptr,
               &scale,
               &scale,
               &scale,
               false,
               false,
               HIP_R_64F,
               HIP_R_64F,
               HIP_R_64F,
               HIP_R_64F,
               HIP_R_64F,
               HIP_R_64F);

    for(int64_t j = 0; j < n; j++)
        for(int64_t i = 0; i < m; i++)
            EXPECT_DOUBLE_EQ(D[i + j * m], alphaValue * A[i] * B[j]) << "i=" << i << " j=" << j;
}

TEST(HostUnitCblasReference, smoke_Fp8ScalarScalesPreserveEpilogueRounding)
{
    const hipblaslt_f8 a[]    = {hipblaslt_f8(-9.0f), hipblaslt_f8(-7.0f), hipblaslt_f8(-3.0f)};
    const hipblaslt_f8 b[]    = {hipblaslt_f8(9.0f), hipblaslt_f8(3.0f), hipblaslt_f8(1.0f)};
    constexpr auto     fp8    = HIP_R_8F_E4M3;
    constexpr auto     fp32   = HIP_R_32F;
    const float        scaleA = 0.2f, scaleB = 0.5f;

    for(float beta : {0.0f, 0.5f})
    {
        SCOPED_TRACE(beta);
        float c = 4.0f;
        cblas_gemm(HIPBLAS_OP_N,
                   HIPBLAS_OP_N,
                   1,
                   1,
                   3,
                   1.0f,
                   a,
                   1,
                   b,
                   3,
                   beta,
                   &c,
                   1,
                   nullptr,
                   &scaleA,
                   &scaleB,
                   1.0f,
                   false,
                   false,
                   fp8,
                   fp8,
                   fp32,
                   fp32,
                   fp8,
                   fp8);

        // The dot product is -105. Add two through the bias or beta*C to
        // reach the E4M3 midpoint -8.5, which rounds to even (-8).
        EXPECT_EQ(c, beta == 0.0f ? -10.5f : -8.5f);
        const float bias = beta == 0.0f ? 2.0f : 0.0f;
        EXPECT_EQ(static_cast<float>(hipblaslt_f8(c + bias)), -8.0f);
    }
}
