// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Argument validation of host-pre-swizzled MX FP8 (HIPBLASLT_ORDER_COL16_4R16 with scale mode
// 1001, HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT, on A and B, or 1020 on A) through the
// C, ext and grouped ext APIs: K must be a multiple of 128 and the swizzled operand's free
// dimension a multiple of 16. An invalid combination is refused before solution selection on every
// architecture. A valid one is accepted whether or not a kernel exists; that search runs on
// gfx950 only, so the valid cases run there. The grouped test runs two groups, so a case can
// make the second one invalid.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace
{
    constexpr hipblasLtOrder_t             kSwz   = HIPBLASLT_ORDER_COL16_4R16;
    constexpr hipblasLtOrder_t             kSwzF4 = HIPBLASLT_ORDER_COL16_4R32;
    constexpr hipblasLtOrder_t             kCol   = HIPBLASLT_ORDER_COL;
    constexpr hipblasLtMatmulMatrixScale_t kMx = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
    constexpr hipblasLtMatmulMatrixScale_t kBlk32
        = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT;
    constexpr hipblasLtMatmulMatrixScale_t kNone = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;

    struct MxCase
    {
        const char*                  name;
        bool                         valid;
        hipblasLtOrder_t             orderA = kSwz;
        hipblasLtOrder_t             orderB = kCol;
        hipblasLtMatmulMatrixScale_t scaleA = kMx;
        hipblasLtMatmulMatrixScale_t scaleB = kMx;
        hipDataType                  typeA  = HIP_R_8F_E4M3;
        hipDataType                  typeB  = HIP_R_8F_E4M3;
        hipblasOperation_t           opA    = HIPBLAS_OP_T;
        hipblasOperation_t           opB    = HIPBLAS_OP_N;
        int64_t                      m      = 128;
        int64_t                      n      = 128;
        int64_t                      k      = 256;
        // Sizes of the second group of the grouped test, 0 for those of the first. The C and
        // ext single-GEMM tests use the first group only.
        int64_t m1          = 0;
        int64_t n1          = 0;
        int64_t k1          = 0;
        bool    secondValid = true;

        // A swizzled operand ignores the leading dimension, so both equal K.
        int64_t lda() const
        {
            return k;
        }
        int64_t ldb() const
        {
            return k;
        }
        int64_t strideB() const
        {
            return ldb() * n;
        }
        // Grouped GEMM refuses the BLK32x32 scale mode before any other check, so a case
        // with it would pass vacuously there.
        bool refusedByGrouped() const
        {
            return scaleA == kBlk32;
        }
        MxCase second() const
        {
            MxCase c = *this;
            c.m      = m1 ? m1 : m;
            c.n      = n1 ? n1 : n;
            c.k      = k1 ? k1 : k;
            return c;
        }
    };
}

static std::ostream& operator<<(std::ostream& os, const MxCase& c)
{
    return os << c.name;
}

static MxCase make(const char* name, bool valid)
{
    MxCase c{};
    c.name  = name;
    c.valid = valid;
    return c;
}

static std::vector<MxCase> cases()
{
    std::vector<MxCase> v;
    v.push_back(make("swizzled_a", true));
    v.push_back(make("swizzled_b", true));
    v.back().orderA = kCol;
    v.back().orderB = kSwz;
    v.push_back(make("both_swizzled", true));
    v.back().orderB = kSwz;
    v.push_back(make("swizzled_a_any_n", true));
    v.back().n = 100;
    v.push_back(make("swizzled_b_any_m", true));
    v.back().orderA = kCol;
    v.back().orderB = kSwz;
    v.back().m      = 100;
    v.push_back(make("non_mx_scales_k192", true));
    v.back().scaleA = v.back().scaleB = kNone;
    v.back().k                        = 192;
    // Mixed E4M3 and E5M2 is not exposed, hence not checked.
    v.push_back(make("mixed_e4m3_e5m2", true));
    v.back().typeB = HIP_R_8F_E5M2;
    v.push_back(make("grouped_second_k192", true));
    v.back().k1          = 192;
    v.back().secondValid = false;
    v.push_back(make("grouped_second_m136", true));
    v.back().m1          = 136;
    v.back().secondValid = false;
    // The fp4 swizzle is deliberately not checked.
    v.push_back(make("fp4_swizzle_k96", true));
    v.back().typeA = v.back().typeB = HIP_R_4F_E2M1;
    v.back().orderA                 = kSwzF4;
    v.back().k                      = 96;
    v.push_back(make("unswizzled_1020_any_m", true));
    v.back().orderA = kCol;
    v.back().scaleA = kBlk32;
    v.back().m      = 136;
    v.back().k      = 192;

    v.push_back(make("swizzled_a_k192", false));
    v.back().k = 192;
    v.push_back(make("swizzled_a_m136", false));
    v.back().m = 136;
    v.push_back(make("swizzled_b_n136", false));
    v.back().orderA = kCol;
    v.back().orderB = kSwz;
    v.back().n      = 136;
    v.push_back(make("swizzled_a_1020_k192", false));
    v.back().scaleA = kBlk32;
    v.back().k      = 192;
    v.push_back(make("swizzled_a_1020_m136", false));
    v.back().scaleA = kBlk32;
    v.back().m      = 136;
    // Regression guard of the existing validateBlock32x32Args check, not of the new validator.
    v.push_back(make("unswizzled_1020_k48", false));
    v.back().orderA = kCol;
    v.back().scaleA = kBlk32;
    v.back().k      = 48;
    return v;
}

namespace
{
    class MxFp8SwizzleArgs_smoke : public ::testing::TestWithParam<MxCase>
    {
    protected:
        // Holds A, B, D and the scales of every valid case, so a launch stays inside it.
        static constexpr int64_t kStorageBytes = 256 * 1024;

        hipblasLtHandle_t handle  = nullptr;
        void*             storage = nullptr;
        const float       alpha   = 1.0f;
        const float       beta    = 0.0f;

        void SetUp() override
        {
            int32_t         count = 0;
            hipDeviceProp_t props{};
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0
               || hipGetDeviceProperties(&props, 0) != hipSuccess)
                GTEST_SKIP() << "no GPU available";
            if(GetParam().valid && std::string(props.gcnArchName).rfind("gfx950", 0) != 0)
                GTEST_SKIP() << "a valid problem reaches solution selection, which these "
                                "tests cover on gfx950 only";
            ASSERT_EQ(hipMalloc(&storage, static_cast<size_t>(kStorageBytes)), hipSuccess);
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
            if(storage)
                EXPECT_EQ(hipFree(storage), hipSuccess);
        }

        hipblasStatus_t expected() const
        {
            return GetParam().valid ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE;
        }

        hipblasStatus_t expectedGrouped() const
        {
            return GetParam().valid && GetParam().secondValid ? HIPBLAS_STATUS_SUCCESS
                                                              : HIPBLAS_STATUS_INVALID_VALUE;
        }

        hipblaslt_ext::GemmProblemType problemType() const
        {
            const MxCase&                  c = GetParam();
            hipblaslt_ext::GemmProblemType p(
                c.opA, c.opB, c.typeA, c.typeB, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
            p.setOrderA(c.orderA);
            p.setOrderB(c.orderB);
            return p;
        }

        hipblaslt_ext::GemmEpilogue epilogue() const
        {
            hipblaslt_ext::GemmEpilogue e;
            e.setScalingAType(GetParam().scaleA);
            e.setScalingBType(GetParam().scaleB);
            return e;
        }

        hipblaslt_ext::GemmInputs inputs() const
        {
            hipblaslt_ext::GemmInputs in;
            in.setA(storage);
            in.setB(storage);
            in.setC(storage);
            in.setD(storage);
            in.setAlpha(&alpha);
            in.setBeta(&beta);
            in.setScaleA(storage);
            in.setScaleB(storage);
            return in;
        }
    };

    TEST_P(MxFp8SwizzleArgs_smoke, CApiHeuristic)
    {
        const MxCase& c     = GetParam();
        const int64_t rowsA = c.opA == HIPBLAS_OP_N ? c.m : c.k;
        const int64_t colsA = c.opA == HIPBLAS_OP_N ? c.k : c.m;
        const int64_t rowsB = c.opB == HIPBLAS_OP_N ? c.k : c.n;
        const int64_t colsB = c.opB == HIPBLAS_OP_N ? c.n : c.k;

        hipblasLtMatmulDesc_t       desc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        hipblasLtMatrixLayout_t     a = nullptr, b = nullptr, cl = nullptr, d = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&a, c.typeA, rowsA, colsA, c.lda()),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&b, c.typeB, rowsB, colsB, c.ldb()),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&cl, HIP_R_16BF, c.m, c.n, c.m),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&d, HIP_R_16BF, c.m, c.n, c.m),
                  HIPBLAS_STATUS_SUCCESS);
        const int32_t orderA = c.orderA;
        const int32_t orderB = c.orderB;
        ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      a, HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderA, sizeof(orderA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      b, HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderB, sizeof(orderB)),
                  HIPBLAS_STATUS_SUCCESS);
        const uint32_t scaleA = c.scaleA;
        const uint32_t scaleB = c.scaleB;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_TRANSA, &c.opA, sizeof(c.opA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_TRANSB, &c.opB, sizeof(c.opB)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleA, sizeof(scaleA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleB, sizeof(scaleB)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &storage, sizeof(storage)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &storage, sizeof(storage)),
                  HIPBLAS_STATUS_SUCCESS);

        // The C heuristic answers invalid arguments with no solution, as it answers a
        // valid problem no kernel supports; hipblasLtMatmul without an algo tells them
        // apart. It rejects invalid arguments during argument validation, before any
        // solution selection, and for a valid problem runs a kernel or reports no
        // solution, never HIPBLAS_STATUS_INVALID_VALUE.
        hipblasLtMatmulHeuristicResult_t result;
        int32_t                          count = -1;
        const hipblasStatus_t            heuristic
            = hipblasLtMatmulAlgoGetHeuristic(handle, desc, a, b, cl, d, pref, 1, &result, &count);
        const hipblasStatus_t run = hipblasLtMatmul(handle,
                                                    desc,
                                                    &alpha,
                                                    storage,
                                                    a,
                                                    storage,
                                                    b,
                                                    &beta,
                                                    storage,
                                                    cl,
                                                    storage,
                                                    d,
                                                    nullptr,
                                                    nullptr,
                                                    0,
                                                    nullptr);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        if(c.valid)
        {
            // A successful heuristic proves little (it also succeeds with no algorithm);
            // ExtSetProblem proves the acceptance.
            EXPECT_EQ(heuristic, HIPBLAS_STATUS_SUCCESS);
            EXPECT_NE(run, HIPBLAS_STATUS_INVALID_VALUE);
        }
        else
        {
            EXPECT_EQ(count, 0);
            EXPECT_EQ(run, HIPBLAS_STATUS_INVALID_VALUE);
        }

        for(hipblasLtMatrixLayout_t layout : {a, b, cl, d})
            hipblasLtMatrixLayoutDestroy(layout);
        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatmulDescDestroy(desc);
    }

    TEST_P(MxFp8SwizzleArgs_smoke, ExtSetProblem)
    {
        const MxCase&                  c  = GetParam();
        hipblaslt_ext::GemmProblemType pt = problemType();
        hipblaslt_ext::GemmEpilogue    ep = epilogue();
        hipblaslt_ext::GemmInputs      in = inputs();
        hipblaslt_ext::Gemm            gemm(
            handle, c.opA, c.opB, c.typeA, c.typeB, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
        EXPECT_EQ(gemm.setProblem(c.m,
                                  c.n,
                                  c.k,
                                  1,
                                  c.lda(),
                                  c.ldb(),
                                  c.m,
                                  c.m,
                                  c.lda() * c.m,
                                  c.strideB(),
                                  c.m * c.n,
                                  c.m * c.n,
                                  ep,
                                  in,
                                  pt),
                  expected());
    }

    TEST_P(MxFp8SwizzleArgs_smoke, GroupedExtSetProblem)
    {
        if(GetParam().refusedByGrouped())
            GTEST_SKIP() << "grouped GEMM refuses the BLK32x32 scale mode";
        const MxCase&                  c  = GetParam();
        hipblaslt_ext::GemmProblemType pt = problemType();
        hipblaslt_ext::GroupedGemm     grouped(
            handle, c.opA, c.opB, c.typeA, c.typeB, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
        const MxCase         g1 = c.second();
        std::vector<int64_t> m{c.m, g1.m}, n{c.n, g1.n}, k{c.k, g1.k}, batch{1, 1};
        std::vector<int64_t> lda{c.lda(), g1.lda()}, ldb{c.ldb(), g1.ldb()}, ldc{c.m, g1.m},
            ldd{c.m, g1.m};
        std::vector<int64_t> sa{c.lda() * c.m, g1.lda() * g1.m}, sb{c.strideB(), g1.strideB()},
            sc{c.m * c.n, g1.m * g1.n}, sd{c.m * c.n, g1.m * g1.n};
        std::vector<hipblaslt_ext::GemmEpilogue> ep{epilogue(), epilogue()};
        std::vector<hipblaslt_ext::GemmInputs>   in{inputs(), inputs()};
        EXPECT_EQ(
            grouped.setProblem(m, n, k, batch, lda, ldb, ldc, ldd, sa, sb, sc, sd, ep, in, pt),
            expectedGrouped());
    }

    INSTANTIATE_TEST_SUITE_P(MxFp8SwizzleArgs_smoke,
                             MxFp8SwizzleArgs_smoke,
                             ::testing::ValuesIn(cases()),
                             [](const ::testing::TestParamInfo<MxCase>& info) {
                                 return std::string(info.param.name);
                             });
}
