// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// hipblasLtMatmul with a host alpha of 0 accepts a null A and B, and D must then be beta * C.
// A gfx950 MXFP8 subtile kernel that issues its first A loads before it reads alpha would fault
// on a null A, so this runs tuned swizzled-A sizes, whose kernels include ones with such early
// loads, with the A scale modes 1001 and 1020. A fault ends the test process, so a regression
// shows as a crash. The kernels run on gfx950 only.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    constexpr hipblasLtMatmulMatrixScale_t kScale1001
        = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
    constexpr hipblasLtMatmulMatrixScale_t kScale1020
        = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT;

    struct NullCase
    {
        int64_t                      m;
        int64_t                      n;
        int64_t                      k;
        hipblasLtMatmulMatrixScale_t scaleA;
        float                        beta;
    };

}

// The sizes are tuned ones whose kernels load A early, DirectToLds A and DirectToVgpr A among them.
static std::vector<NullCase> cases()
{
    std::vector<NullCase> v;
    for(hipblasLtMatmulMatrixScale_t scaleA : {kScale1001, kScale1020})
        for(float beta : {0.0f, 1.0f})
        {
            v.push_back({1152, 16, 5120, scaleA, beta});
            v.push_back({1792, 4, 5120, scaleA, beta});
            v.push_back({5120, 32, 2048, scaleA, beta});
        }
    return v;
}

static uint16_t floatToBf16(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

static float bf16ToFloat(uint16_t h)
{
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float          f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

class MxFp8NullAlpha0_smoke : public ::testing::TestWithParam<NullCase>
{
protected:
    static constexpr uint64_t kWorkspaceBytes = uint64_t(64) << 20;

    hipblasLtHandle_t           handle = nullptr;
    hipblasLtMatmulDesc_t       desc   = nullptr;
    hipblasLtMatmulPreference_t pref   = nullptr;
    hipblasLtMatrixLayout_t     la = nullptr, lb = nullptr, lc = nullptr, ld = nullptr;
    void *dC = nullptr, *dD = nullptr, *scaleA = nullptr, *scaleB = nullptr, *workspace = nullptr;

    void SetUp() override
    {
        int32_t         count = 0;
        hipDeviceProp_t props{};
        if(hipGetDeviceCount(&count) != hipSuccess || count == 0
           || hipGetDeviceProperties(&props, 0) != hipSuccess)
            GTEST_SKIP() << "no GPU available";
        if(std::string(props.gcnArchName).rfind("gfx950", 0) != 0)
            GTEST_SKIP() << "the swizzled MXFP8 kernels are gfx950 only";
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        for(void* p : {dC, dD, scaleA, scaleB, workspace})
            if(p)
                EXPECT_EQ(hipFree(p), hipSuccess);
        if(la)
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(la), HIPBLAS_STATUS_SUCCESS);
        if(lb)
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(lb), HIPBLAS_STATUS_SUCCESS);
        if(lc)
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(lc), HIPBLAS_STATUS_SUCCESS);
        if(ld)
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(ld), HIPBLAS_STATUS_SUCCESS);
        if(pref)
            EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
        if(desc)
            EXPECT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
        if(handle)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
    }

    // A scale buffer of blank (1.0) scales, with rows padded to 32 and K blocks to 8 and room to
    // spare: the kernels never read it for alpha 0, but a faulty one must not fault on it.
    void* blankScales(int64_t rows, int64_t k)
    {
        const int64_t kBlocks = ((k / 32 + 7) / 8) * 8;
        const size_t  bytes   = static_cast<size_t>(((rows + 31) / 32) * 32 * kBlocks + (1 << 20));
        void*         p       = nullptr;
        EXPECT_EQ(hipMalloc(&p, bytes), hipSuccess);
        EXPECT_EQ(hipMemset(p, 127, bytes), hipSuccess);
        return p;
    }

    void createDescriptor(const NullCase& c)
    {
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opA   = HIPBLAS_OP_T;
        const hipblasOperation_t opB   = HIPBLAS_OP_N;
        const uint32_t           modeA = c.scaleA;
        const uint32_t           modeB = kScale1001;
        scaleA                         = blankScales(c.m, c.k);
        scaleB                         = blankScales(c.n, c.k);
        ASSERT_EQ(
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
            HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)),
            HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &modeA, sizeof(modeA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &modeB, sizeof(modeB)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scaleA, sizeof(scaleA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scaleB, sizeof(scaleB)),
                  HIPBLAS_STATUS_SUCCESS);
    }

    void createLayouts(const NullCase& c)
    {
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&la, HIP_R_8F_E4M3, c.k, c.m, c.k),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lb, HIP_R_8F_E4M3, c.k, c.n, c.k),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lc, HIP_R_16BF, c.m, c.n, c.m),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&ld, HIP_R_16BF, c.m, c.n, c.m),
                  HIPBLAS_STATUS_SUCCESS);
        const int32_t order = HIPBLASLT_ORDER_COL16_4R16;
        ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      la, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
                  HIPBLAS_STATUS_SUCCESS);
    }
};

TEST_P(MxFp8NullAlpha0_smoke, DEqualsBetaC)
{
    const NullCase c = GetParam();
    createDescriptor(c);
    ASSERT_FALSE(HasFatalFailure());
    createLayouts(c);
    ASSERT_FALSE(HasFatalFailure());

    const size_t          elements = static_cast<size_t>(c.m * c.n);
    std::vector<uint16_t> hostC(elements);
    for(size_t i = 0; i < elements; ++i)
        hostC[i] = floatToBf16(static_cast<float>(1 + i % 7));
    // D starts as a value no result takes, so an untouched D is a mismatch.
    const std::vector<uint16_t> sentinel(elements, floatToBf16(-12345.0f));
    ASSERT_EQ(hipMalloc(&dC, elements * sizeof(uint16_t)), hipSuccess);
    ASSERT_EQ(hipMalloc(&dD, elements * sizeof(uint16_t)), hipSuccess);
    ASSERT_EQ(hipMemcpy(dC, hostC.data(), elements * sizeof(uint16_t), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(dD, sentinel.data(), elements * sizeof(uint16_t), hipMemcpyHostToDevice),
              hipSuccess);

    ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
    uint64_t workspaceBytes = kWorkspaceBytes;
    ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &workspaceBytes,
                                                    sizeof(workspaceBytes)),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);

    hipblasLtMatmulHeuristicResult_t result{};
    int32_t                          found = 0;
    ASSERT_EQ(
        hipblasLtMatmulAlgoGetHeuristic(handle, desc, la, lb, lc, ld, pref, 1, &result, &found),
        HIPBLAS_STATUS_SUCCESS);
    ASSERT_GT(found, 0) << "no solution for this tuned size";

    const float alpha = 0.0f;
    const float beta  = c.beta;
    ASSERT_EQ(hipblasLtMatmul(handle,
                              desc,
                              &alpha,
                              nullptr,
                              la,
                              nullptr,
                              lb,
                              &beta,
                              dC,
                              lc,
                              dD,
                              ld,
                              &result.algo,
                              workspace,
                              workspaceBytes,
                              nullptr),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    std::vector<uint16_t> hostD(elements);
    ASSERT_EQ(hipMemcpy(hostD.data(), dD, elements * sizeof(uint16_t), hipMemcpyDeviceToHost),
              hipSuccess);
    int64_t mismatches = 0;
    for(size_t i = 0; i < elements; ++i)
        mismatches += bf16ToFloat(hostD[i]) != beta * bf16ToFloat(hostC[i]);
    EXPECT_EQ(mismatches, 0) << "of " << elements << " elements of D differ from beta * C";
}

INSTANTIATE_TEST_SUITE_P(MxFp8NullAlpha0_smoke,
                         MxFp8NullAlpha0_smoke,
                         ::testing::ValuesIn(cases()),
                         [](const ::testing::TestParamInfo<NullCase>& info) {
                             const NullCase& c = info.param;
                             return std::to_string(c.m) + "x" + std::to_string(c.n) + "x"
                                    + std::to_string(c.k) + "_scale"
                                    + std::to_string(static_cast<int32_t>(c.scaleA)) + "_beta"
                                    + std::to_string(static_cast<int32_t>(c.beta));
                         });
