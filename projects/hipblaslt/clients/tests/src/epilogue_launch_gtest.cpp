// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// A launch that sets an epilogue input the selected solution does not declare must fail with
// HIPBLAS_STATUS_INVALID_VALUE, because the kernel would otherwise run without the input.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <string>

static constexpr int32_t kSize         = 256;
static constexpr int32_t kAlgoCount    = 32;
static constexpr size_t  kWorkspaceMax = size_t(32) << 20;

static bool archIsGfx950()
{
    int32_t         device = 0;
    hipDeviceProp_t prop{};
    if(hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&prop, device) != hipSuccess)
        return false;
    return std::string(prop.gcnArchName).find("gfx950") != std::string::npos;
}

// An F8 TN problem with bf16 C and D. The probe is scale D because no F8 solution with a bf16
// destination declares scale C/D (their library names carry no such feature), while all of them
// declare bias.
class EpilogueLaunchInputs : public ::testing::Test
{
protected:
    hipblasLtHandle_t           handle  = nullptr;
    hipblasLtMatmulDesc_t       desc    = nullptr;
    hipblasLtMatrixLayout_t     layoutA = nullptr;
    hipblasLtMatrixLayout_t     layoutC = nullptr;
    hipblasLtMatmulPreference_t pref    = nullptr;
    void*                       a       = nullptr;
    void*                       c       = nullptr;
    void*                       scaleD  = nullptr;
    void*                       work    = nullptr;

    void SetUp() override
    {
        if(!archIsGfx950())
            GTEST_SKIP() << "requires gfx950";
        const hipblasOperation_t opA = HIPBLAS_OP_T;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
            HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutA, HIP_R_8F_E4M3, kSize, kSize, kSize),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutC, HIP_R_16BF, kSize, kSize, kSize),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &kWorkspaceMax,
                                                        sizeof(kWorkspaceMax)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipMalloc(&a, size_t(kSize) * kSize), hipSuccess);
        ASSERT_EQ(hipMalloc(&c, size_t(kSize) * kSize * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&scaleD, sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&work, kWorkspaceMax), hipSuccess);
        ASSERT_EQ(hipMemset(a, 0, size_t(kSize) * kSize), hipSuccess);
    }

    void TearDown() override
    {
        for(void* buffer : {a, c, scaleD, work})
            static_cast<void>(hipFree(buffer));
        if(pref)
            hipblasLtMatmulPreferenceDestroy(pref);
        if(layoutC)
            hipblasLtMatrixLayoutDestroy(layoutC);
        if(layoutA)
            hipblasLtMatrixLayoutDestroy(layoutA);
        if(desc)
            hipblasLtMatmulDescDestroy(desc);
        if(handle)
            hipblasLtDestroy(handle);
    }

    hipblasStatus_t matmul(const hipblasLtMatmulAlgo_t& algo)
    {
        const float alpha = 1.f, beta = 0.f;
        return hipblasLtMatmul(handle,
                               desc,
                               &alpha,
                               a,
                               layoutA,
                               a,
                               layoutA,
                               &beta,
                               c,
                               layoutC,
                               c,
                               layoutC,
                               &algo,
                               work,
                               kWorkspaceMax,
                               nullptr);
    }
};

TEST_F(EpilogueLaunchInputs, smoke_ScaleDOnASolutionWithoutScaleCDIsInvalidValue)
{
    hipblasLtMatmulHeuristicResult_t results[kAlgoCount];
    int32_t                          returned = 0;
    ASSERT_EQ(
        hipblasLtMatmulAlgoGetHeuristic(
            handle, desc, layoutA, layoutA, layoutC, layoutC, pref, kAlgoCount, results, &returned),
        HIPBLAS_STATUS_SUCCESS);
    if(returned == 0)
        GTEST_SKIP() << "no solution for the plain problem in the loaded library";

    // Control: every returned algorithm launches the plain problem it was selected for.
    for(int32_t i = 0; i < returned; ++i)
        EXPECT_EQ(matmul(results[i].algo), HIPBLAS_STATUS_SUCCESS) << "algo " << i;

    ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                  desc, HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER, &scaleD, sizeof(scaleD)),
              HIPBLAS_STATUS_SUCCESS);
    for(int32_t i = 0; i < returned; ++i)
        EXPECT_EQ(matmul(results[i].algo), HIPBLAS_STATUS_INVALID_VALUE) << "algo " << i;
}
