// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Error paths of algorithm selection and use, which must return a status rather than crash.

#include "scoped_env.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#if defined(CODE_COVERAGE) && !defined(_WIN32)
#include "handle.h"
#include "tensile_host.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

static hipblasStatus_t setScaleMode(hipblasLtMatmulDesc_t           desc,
                                    hipblasLtMatmulDescAttributes_t attr,
                                    hipblasLtMatmulMatrixScale_t    mode)
{
    return hipblasLtMatmulDescSetAttribute(desc, attr, &mode, sizeof(mode));
}

namespace
{
    using test_env::ScopedEnv;

    // Square, so one buffer size and one layout serve A, B, C and D.
    constexpr int64_t     kSize = 128;
    constexpr hipDataType kType = HIP_R_16F;

    // No solution library holds this many solutions.
    constexpr int kUnknownIndex = 0x3fffffff;

    using LayoutPtr
        = std::unique_ptr<hipblasLtMatrixLayoutOpaque_t, decltype(&hipblasLtMatrixLayoutDestroy)>;

    // A square layout with the given order, owned so a failed assertion still destroys it.
    LayoutPtr layoutWithOrder(hipblasLtOrder_t order)
    {
        hipblasLtMatrixLayout_t l = nullptr;
        EXPECT_EQ(hipblasLtMatrixLayoutCreate(&l, kType, kSize, kSize, kSize),
                  HIPBLAS_STATUS_SUCCESS);
        const int32_t value = order;
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      l, HIPBLASLT_MATRIX_LAYOUT_ORDER, &value, sizeof(value)),
                  HIPBLAS_STATUS_SUCCESS);
        return LayoutPtr(l, &hipblasLtMatrixLayoutDestroy);
    }

    hipblasLtMatmulAlgo_t algoWithUnknownIndex()
    {
        hipblasLtMatmulAlgo_t algo{};
        *reinterpret_cast<int*>(algo.data) = kUnknownIndex;
        return algo;
    }

    // One FP16 NN problem. Tests that launch a kernel fill the buffers it reads.
    class AlgoErrors : public ::testing::Test
    {
    protected:
        hipblasLtHandle_t           handle = nullptr;
        hipblasLtMatmulDesc_t       desc   = nullptr;
        hipblasLtMatrixLayout_t     layout = nullptr;
        hipblasLtMatmulPreference_t pref   = nullptr;
        void*                       a      = nullptr;
        void*                       b      = nullptr;
        void*                       c      = nullptr;
        void*                       d      = nullptr;
        float                       alpha  = 1.0f;
        float                       beta   = 0.0f;

        void SetUp() override
        {
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layout, kType, kSize, kSize, kSize),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            for(void** buffer : {&a, &b, &c, &d})
                ASSERT_EQ(hipMalloc(buffer, kSize * kSize * sizeof(uint16_t)), hipSuccess);
        }

        void TearDown() override
        {
            for(void* buffer : {a, b, c, d})
                static_cast<void>(hipFree(buffer));
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(layout)
                hipblasLtMatrixLayoutDestroy(layout);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            if(handle)
                hipblasLtDestroy(handle);
        }

        hipblaslt_ext::GemmInputs inputs()
        {
            hipblaslt_ext::GemmInputs in;
            in.setA(a);
            in.setB(b);
            in.setC(c);
            in.setD(d);
            in.setAlpha(&alpha);
            in.setBeta(&beta);
            return in;
        }

        void checkFp8FnuzRejection(bool forceRocRoller);

        hipblasStatus_t matmulWithUnknownIndex()
        {
            const hipblasLtMatmulAlgo_t algo = algoWithUnknownIndex();
            return hipblasLtMatmul(handle,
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
                                   &algo,
                                   nullptr,
                                   0,
                                   nullptr);
        }
    };

    TEST_F(AlgoErrors, smoke_GemmInitializeRejectsUnknownIndex)
    {
        hipblaslt_ext::Gemm gemm(
            handle, HIPBLAS_OP_N, HIPBLAS_OP_N, kType, kType, kType, kType, HIPBLAS_COMPUTE_32F);
        hipblaslt_ext::GemmEpilogue epilogue;
        hipblaslt_ext::GemmInputs   in = inputs();
        ASSERT_EQ(gemm.setProblem(kSize, kSize, kSize, 1, epilogue, in), HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(gemm.initialize(algoWithUnknownIndex(), nullptr), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(AlgoErrors, smoke_GroupedGemmInitializeRejectsUnknownIndex)
    {
        hipblaslt_ext::GroupedGemm gemm(
            handle, HIPBLAS_OP_N, HIPBLAS_OP_N, kType, kType, kType, kType, HIPBLAS_COMPUTE_32F);
        std::vector<int64_t>                     size(2, kSize), batch(2, 1);
        std::vector<hipblaslt_ext::GemmEpilogue> epilogue(2);
        std::vector<hipblaslt_ext::GemmInputs>   in(2, inputs());
        ASSERT_EQ(gemm.setProblem(size, size, size, batch, epilogue, in), HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(gemm.initialize(algoWithUnknownIndex(), nullptr), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // An algo index can name a grouped or a non-grouped solution, and their kernels take
    // different arguments, so each launch refuses an algo of the other kind. Uniform
    // summation order refuses some of these launches on its own, so both modes run.
    TEST_F(AlgoErrors, smoke_GroupedAndNonGroupedAlgosAreRefusedByTheOtherKind)
    {
        constexpr size_t kWorkspace = size_t(32) << 20;
        void*            workspace  = nullptr;
        ASSERT_EQ(hipMalloc(&workspace, kWorkspace), hipSuccess);
        auto freeBuffer = [](void* p) { static_cast<void>(hipFree(p)); };
        const std::unique_ptr<void, decltype(freeBuffer)> workspaceOwner(workspace, freeBuffer);

        // The grouped problems run concurrently, so the second writes its own D. Its
        // alpha differs, so a D shared with the first problem fails the check.
        void* secondD = nullptr;
        ASSERT_EQ(hipMalloc(&secondD, kSize * kSize * sizeof(uint16_t)), hipSuccess);
        const std::unique_ptr<void, decltype(freeBuffer)> secondDOwner(secondD, freeBuffer);
        float                                             secondAlpha = 2.0f;

        // FP16 bit patterns. With A and B all ones, each element of D is alpha * kSize.
        constexpr uint16_t kOne = 0x3c00, k128 = 0x5800, k256 = 0x5c00;
        for(void* buffer : {a, b, c})
            ASSERT_EQ(hipMemsetD16(buffer, kOne, kSize * kSize), hipSuccess);
        auto allEqual = [](const void* buffer, uint16_t value) {
            std::vector<uint16_t> host(kSize * kSize);
            EXPECT_EQ(hipMemcpy(host.data(),
                                buffer,
                                host.size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost),
                      hipSuccess);
            return std::all_of(
                host.begin(), host.end(), [value](uint16_t x) { return x == value; });
        };

        for(const int32_t uniformOrder : {1, 0})
        {
            SCOPED_TRACE("uniform summation order " + std::to_string(uniformOrder));
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                      HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT,
                                                      &uniformOrder,
                                                      sizeof(uniformOrder)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblaslt_ext::GemmPreference gemmPref;
            gemmPref.setMaxWorkspaceBytes(kWorkspace);
            gemmPref.setUniformSummationOrder(uniformOrder);

            hipblaslt_ext::Gemm gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs   in = inputs();
            ASSERT_EQ(gemm.setProblem(kSize, kSize, kSize, 1, epilogue, in),
                      HIPBLAS_STATUS_SUCCESS);
            gemm.setMaxWorkspaceBytes(kWorkspace);

            hipblaslt_ext::GroupedGemm grouped(handle,
                                               HIPBLAS_OP_N,
                                               HIPBLAS_OP_N,
                                               kType,
                                               kType,
                                               kType,
                                               kType,
                                               HIPBLAS_COMPUTE_32F);
            std::vector<int64_t>                     size(2, kSize), batch(2, 1);
            std::vector<hipblaslt_ext::GemmEpilogue> epilogues(2);
            std::vector<hipblaslt_ext::GemmInputs>   ins(2, inputs());
            ins[1].setD(secondD);
            ins[1].setAlpha(&secondAlpha);
            ASSERT_EQ(grouped.setProblem(size, size, size, batch, epilogues, ins),
                      HIPBLAS_STATUS_SUCCESS);
            grouped.setMaxWorkspaceBytes(kWorkspace);

            std::vector<hipblasLtMatmulHeuristicResult_t> plainResults, groupedResults;
            ASSERT_EQ(gemm.algoGetHeuristic(1, gemmPref, plainResults), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(grouped.algoGetHeuristic(1, gemmPref, groupedResults),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_FALSE(plainResults.empty());
            if(groupedResults.empty())
                GTEST_SKIP() << "the loaded library has no grouped solution for this problem";
            hipblasLtMatmulAlgo_t plainAlgo   = plainResults[0].algo;
            hipblasLtMatmulAlgo_t groupedAlgo = groupedResults[0].algo;

            auto matmul = [&](const hipblasLtMatmulAlgo_t& algo) {
                return hipblasLtMatmul(handle,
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
                                       &algo,
                                       workspace,
                                       kWorkspace,
                                       nullptr);
            };

            // Each algo still runs on its own kind of problem.
            EXPECT_EQ(matmul(plainAlgo), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(gemm.initialize(plainAlgo, workspace, false), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(gemm.run(nullptr), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(grouped.initialize(groupedAlgo, workspace, false), HIPBLAS_STATUS_SUCCESS);
            for(void* buffer : {d, secondD})
                ASSERT_EQ(hipMemset(buffer, 0, kSize * kSize * sizeof(uint16_t)), hipSuccess);
            EXPECT_EQ(grouped.run(nullptr), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_TRUE(allEqual(d, k128));
            EXPECT_TRUE(allEqual(secondD, k256));

            EXPECT_EQ(matmul(groupedAlgo), HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(gemm.initialize(groupedAlgo, workspace, false),
                      HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(grouped.initialize(plainAlgo, workspace, false),
                      HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);

            size_t required = 0;
            EXPECT_EQ(gemm.isAlgoSupported(groupedAlgo, required), HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(grouped.isAlgoSupported(plainAlgo, required), HIPBLAS_STATUS_INVALID_VALUE);
        }
    }

    TEST_F(AlgoErrors, smoke_HeuristicReportsZeroAlgosWhenRequestIsRejected)
    {
        hipblasLtMatmulHeuristicResult_t result{};
        int                              returned = -1;
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layout, layout, layout, layout, pref, 0, &result, &returned),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(returned, 0);
    }

    // The search zeroes the results array before writing it, so a NULL one must be refused.
    // As for the other NULL arguments, the call fails before it writes the count.
    TEST_F(AlgoErrors, smoke_HeuristicRejectsNullResultsArray)
    {
        constexpr int kStale   = 3;
        int           returned = kStale;
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layout, layout, layout, layout, pref, 4, nullptr, &returned),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(returned, kStale);
    }

    // Only a NULL handle means the library was not initialized; any other NULL argument is an
    // invalid value. Either way the call fails before it writes the count.
    TEST_F(AlgoErrors, smoke_HeuristicRejectsNullArgumentsAsInvalidValue)
    {
        // Case i passes NULL for argument i.
        const char* const names[]
            = {"handle", "matmulDesc", "Adesc", "Bdesc", "Cdesc", "Ddesc", "pref"};
        for(int i = 0; i < int(std::size(names)); ++i)
        {
            auto arg = [i](auto value, int position) {
                return i == position ? decltype(value){} : value;
            };
            constexpr int                    kStale = 3;
            hipblasLtMatmulHeuristicResult_t result{};
            int                              returned = kStale;
            EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(arg(handle, 0),
                                                      arg(desc, 1),
                                                      arg(layout, 2),
                                                      arg(layout, 3),
                                                      arg(layout, 4),
                                                      arg(layout, 5),
                                                      arg(pref, 6),
                                                      1,
                                                      &result,
                                                      &returned),
                      i == 0 ? HIPBLAS_STATUS_NOT_INITIALIZED : HIPBLAS_STATUS_INVALID_VALUE)
                << names[i] << " = NULL";
            EXPECT_EQ(returned, kStale) << names[i] << " = NULL";
        }

        hipblasLtMatmulHeuristicResult_t result{};
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layout, layout, layout, layout, pref, 1, &result, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE)
            << "returnAlgoCount = NULL";
    }

    // Kernels take batch strides as 32-bit values, so a strided batch whose stride does not fit
    // must get no algorithms, while the largest stride that fits still gets some.
    TEST_F(AlgoErrors, smoke_HeuristicRefusesBatchStridesPast32Bits)
    {
        auto algosFor = [&](int64_t stride) {
            hipblasLtMatrixLayout_t batched = nullptr;
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&batched, kType, kSize, kSize, kSize),
                      HIPBLAS_STATUS_SUCCESS);
            const int32_t count = 2;
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          batched, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(
                hipblasLtMatrixLayoutSetAttribute(
                    batched, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)),
                HIPBLAS_STATUS_SUCCESS);
            hipblasLtMatmulHeuristicResult_t result{};
            int                              returned = 0;
            static_cast<void>(hipblasLtMatmulAlgoGetHeuristic(
                handle, desc, batched, batched, batched, batched, pref, 1, &result, &returned));
            hipblasLtMatrixLayoutDestroy(batched);
            return returned;
        };
        EXPECT_GT(algosFor(std::numeric_limits<uint32_t>::max()), 0);
        EXPECT_EQ(algosFor(int64_t(1) << 32), 0);
    }

    // Kernels take M, N, K and the leading dimensions as 32-bit values too. With both
    // operations N, A is M x K, B is K x N, and C and D are M x N, so a K of 2^32 also makes
    // ldb 2^32 and an M of 2^32 also makes ldc and ldd 2^32.
    TEST_F(AlgoErrors, smoke_HeuristicRefusesSizesPast32Bits)
    {
        auto algosFor = [&](int64_t m, int64_t n, int64_t k, int64_t lda) {
            hipblasLtMatrixLayout_t a = nullptr, b = nullptr, cd = nullptr;
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&a, kType, m, k, lda), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&b, kType, k, n, k), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&cd, kType, m, n, m), HIPBLAS_STATUS_SUCCESS);
            hipblasLtMatmulHeuristicResult_t result{};
            int                              returned = 0;
            static_cast<void>(hipblasLtMatmulAlgoGetHeuristic(
                handle, desc, a, b, cd, cd, pref, 1, &result, &returned));
            hipblasLtMatrixLayoutDestroy(a);
            hipblasLtMatrixLayoutDestroy(b);
            hipblasLtMatrixLayoutDestroy(cd);
            return returned;
        };
        constexpr int64_t past = int64_t(1) << 32;
        EXPECT_GT(algosFor(kSize, kSize, kSize, kSize), 0);
        EXPECT_EQ(algosFor(kSize, kSize, kSize, past), 0);
        EXPECT_EQ(algosFor(kSize, past, kSize, kSize), 0);
        EXPECT_EQ(algosFor(kSize, kSize, past, kSize), 0);
        EXPECT_EQ(algosFor(past, kSize, kSize, past), 0);
    }

    // The kernels would read a negative M, N, K or leading dimension as a huge unsigned value,
    // so problem creation refuses one (ROCM-34592). None of these calls launches a kernel.
    TEST_F(AlgoErrors, smoke_SetProblemRefusesNegativeSizes)
    {
        struct Sizes
        {
            const char*     name;
            hipblasStatus_t expected;
            int64_t         m, n, k, lda, ldb, ldc, ldd;
        };
        constexpr int64_t s       = kSize;
        constexpr auto    ok      = HIPBLAS_STATUS_SUCCESS;
        constexpr auto    refused = HIPBLAS_STATUS_INVALID_VALUE;
        const Sizes       cases[] = {{"control", ok, s, s, s, s, s, s, s},
                                     {"negative M", refused, -s, s, s, s, s, s, s},
                                     {"negative N", refused, s, -s, s, s, s, s, s},
                                     {"negative K", refused, s, s, -64, s, s, s, s},
                                     {"negative M and K", refused, -s, s, -64, s, s, s, s},
                                     {"negative lda", refused, s, s, s, -1, s, s, s},
                                     {"negative ldb", refused, s, s, s, s, -1, s, s},
                                     {"negative ldc", refused, s, s, s, s, s, -1, s},
                                     {"negative ldd", refused, s, s, s, s, s, s, -1}};
        const int64_t     stride  = s * s;
        for(const Sizes& sizes : cases)
        {
            hipblaslt_ext::Gemm            gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmProblemType type = gemm.getProblemTypes();
            hipblaslt_ext::GemmEpilogue    epilogue;
            hipblaslt_ext::GemmInputs      in = inputs();
            EXPECT_EQ(gemm.setProblem(sizes.m,
                                      sizes.n,
                                      sizes.k,
                                      1,
                                      sizes.lda,
                                      sizes.ldb,
                                      sizes.ldc,
                                      sizes.ldd,
                                      stride,
                                      stride,
                                      stride,
                                      stride,
                                      epilogue,
                                      in,
                                      type),
                      sizes.expected)
                << "Gemm, " << sizes.name;

            // The bad values go in the second of two problems.
            hipblaslt_ext::GroupedGemm     grouped(handle,
                                               HIPBLAS_OP_N,
                                               HIPBLAS_OP_N,
                                               kType,
                                               kType,
                                               kType,
                                               kType,
                                               HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmProblemType groupedType = grouped.getProblemTypes()[0];
            std::vector<int64_t>           m{s, sizes.m}, n{s, sizes.n}, k{s, sizes.k}, batch(2, 1);
            std::vector<int64_t>           lda{s, sizes.lda}, ldb{s, sizes.ldb};
            std::vector<int64_t>           ldc{s, sizes.ldc}, ldd{s, sizes.ldd}, strides(2, stride);
            std::vector<hipblaslt_ext::GemmEpilogue> epilogues(2);
            std::vector<hipblaslt_ext::GemmInputs>   ins(2, inputs());
            EXPECT_EQ(grouped.setProblem(m,
                                         n,
                                         k,
                                         batch,
                                         lda,
                                         ldb,
                                         ldc,
                                         ldd,
                                         strides,
                                         strides,
                                         strides,
                                         strides,
                                         epilogues,
                                         ins,
                                         groupedType),
                      sizes.expected)
                << "GroupedGemm, " << sizes.name;
        }

        // A layout carries M and N unsigned, but its leading dimension is signed. The
        // heuristic reports no algorithms for it, as it does for sizes past 32 bits.
        hipblasLtMatmulHeuristicResult_t result{};
        int                              returned = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layout, layout, layout, layout, pref, 1, &result, &returned),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_GT(returned, 0) << "control";
        hipblasLtMatrixLayout_t negative = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&negative, kType, kSize, kSize, -1),
                  HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr negativeOwner(negative, &hipblasLtMatrixLayoutDestroy);
        for(int index = 0; index < 4; index++)
        {
            hipblasLtMatrixLayout_t mats[4] = {layout, layout, layout, layout};
            mats[index]                     = negative;
            hipblaslt_ext::Gemm gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            EXPECT_EQ(gemm.setProblem(
                          desc, &alpha, a, mats[0], b, mats[1], &beta, c, mats[2], d, mats[3]),
                      HIPBLAS_STATUS_INVALID_VALUE)
                << "layout with a negative ld as " << "ABCD"[index];

            returned = -1;
            EXPECT_EQ(
                hipblasLtMatmulAlgoGetHeuristic(
                    handle, desc, mats[0], mats[1], mats[2], mats[3], pref, 1, &result, &returned),
                HIPBLAS_STATUS_SUCCESS)
                << "heuristic, negative ld as " << "ABCD"[index];
            EXPECT_EQ(returned, 0) << "heuristic, negative ld as " << "ABCD"[index];
        }
    }

    // An empty problem (M = 0) returns before a kernel is chosen, so hipblasLtMatmul refuses
    // a negative leading dimension without a launch, which shows the check comes first
    // (ROCM-34592).
    TEST_F(AlgoErrors, smoke_EmptyMatmulRefusesNegativeLeadingDimension)
    {
        // With both operations N, A is M x K, B is K x N, and C and D are M x N.
        auto make = [](uint64_t rows, uint64_t cols, int64_t ld) {
            hipblasLtMatrixLayout_t l = nullptr;
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&l, kType, rows, cols, ld),
                      HIPBLAS_STATUS_SUCCESS);
            return LayoutPtr(l, &hipblasLtMatrixLayoutDestroy);
        };
        const LayoutPtr la = make(0, kSize, 1), lb = make(kSize, kSize, kSize);
        const LayoutPtr lcd  = make(0, kSize, 1);
        const LayoutPtr negA = make(0, kSize, -1), negB = make(kSize, kSize, -1);
        const LayoutPtr negCD = make(0, kSize, -1);

        struct Case
        {
            const char*             name;
            hipblasStatus_t         expected;
            hipblasLtMatrixLayout_t a, b, c, d;
        };
        constexpr auto refused = HIPBLAS_STATUS_INVALID_VALUE;
        const Case     cases[]
            = {{"control", HIPBLAS_STATUS_SUCCESS, la.get(), lb.get(), lcd.get(), lcd.get()},
               {"A ld -1", refused, negA.get(), lb.get(), lcd.get(), lcd.get()},
               {"B ld -1", refused, la.get(), negB.get(), lcd.get(), lcd.get()},
               {"C ld -1", refused, la.get(), lb.get(), negCD.get(), lcd.get()},
               {"D ld -1", refused, la.get(), lb.get(), lcd.get(), negCD.get()}};
        for(const Case& call : cases)
            EXPECT_EQ(hipblasLtMatmul(handle,
                                      desc,
                                      &alpha,
                                      a,
                                      call.a,
                                      b,
                                      call.b,
                                      &beta,
                                      c,
                                      call.c,
                                      d,
                                      call.d,
                                      nullptr,
                                      nullptr,
                                      0,
                                      nullptr),
                      call.expected)
                << "M = 0, " << call.name;
    }

    // Before the fix the search ran on these anyway: minutes on gfx942, SIGFPE on gfx950.
    TEST_F(AlgoErrors, smoke_HeuristicReportsNoAlgosForEmptyOrInvalidProblems)
    {
        auto algosFor = [&](int64_t m, int64_t n, int32_t batchA) {
            hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lcd = nullptr;
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&la, kType, m, kSize, kSize),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&lb, kType, kSize, n, kSize),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&lcd, kType, m, n, kSize),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          la, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchA, sizeof(batchA)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasLtMatmulHeuristicResult_t result{};
            int                              returned = -1;
            EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                          handle, desc, la, lb, lcd, lcd, pref, 1, &result, &returned),
                      HIPBLAS_STATUS_SUCCESS);
            for(auto l : {la, lb, lcd})
                hipblasLtMatrixLayoutDestroy(l);
            return returned;
        };
        EXPECT_GT(algosFor(kSize, kSize, 1), 0);
        EXPECT_EQ(algosFor(0, kSize, 1), 0) << "M = 0";
        EXPECT_EQ(algosFor(kSize, 0, 1), 0) << "N = 0";
        EXPECT_EQ(algosFor(kSize, kSize, 2), 0) << "A batch count differs from B, C and D";
    }

    TEST_F(AlgoErrors, smoke_MatmulRejectsUnknownIndex)
    {
        EXPECT_NE(matmulWithUnknownIndex(), HIPBLAS_STATUS_SUCCESS);
    }

    // As for the heuristic, only a NULL handle maps to HIPBLAS_STATUS_NOT_INITIALIZED. The algo
    // is valid, so the descriptor alone decides the status.
    TEST_F(AlgoErrors, smoke_MatmulRejectsNullArgumentsAsInvalidValue)
    {
        hipblasLtMatmulHeuristicResult_t result{};
        int                              returned = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layout, layout, layout, layout, pref, 1, &result, &returned),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(returned, 0);

        // Case i passes NULL for argument i. The header documents a NULL Cdesc as meaning Ddesc,
        // so it is not tested here.
        const char* const names[] = {"handle", "matmulDesc", "Adesc", "Bdesc", "Ddesc"};
        for(int i = 0; i < int(std::size(names)); ++i)
        {
            auto arg = [i](auto value, int position) {
                return i == position ? decltype(value){} : value;
            };
            EXPECT_EQ(hipblasLtMatmul(arg(handle, 0),
                                      arg(desc, 1),
                                      &alpha,
                                      a,
                                      arg(layout, 2),
                                      b,
                                      arg(layout, 3),
                                      &beta,
                                      c,
                                      layout,
                                      d,
                                      arg(layout, 4),
                                      &result.algo,
                                      nullptr,
                                      0,
                                      nullptr),
                      i == 0 ? HIPBLAS_STATUS_NOT_INITIALIZED : HIPBLAS_STATUS_INVALID_VALUE)
                << names[i] << " = NULL";
        }
    }

    TEST_F(AlgoErrors, smoke_TracePrintsWideMatrixLayouts)
    {
        // The logger reads its environment once, so capture stderr in a fresh process.
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ScopedEnv level("HIPBLASLT_LOG_LEVEL", nullptr);
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "2");
        ScopedEnv file("HIPBLASLT_LOG_FILE", nullptr);

        auto traceMatmul = [&] {
            // Exercise both layout spellings in one trace. These intentionally invalid
            // layouts are logged before validation; no large allocation or launch is needed.
            constexpr uint64_t rows = uint64_t{1} << 31, cols = rows + 1;
            constexpr int64_t  ld = (int64_t{1} << 32) + 2, stride = int64_t{1} << 31;
            constexpr int32_t  batchCount = 2;
            auto               makeLayout = [] {
                hipblasLtMatrixLayout_t wide = nullptr;
                if(hipblasLtMatrixLayoutCreate(&wide, kType, rows, cols, ld)
                   != HIPBLAS_STATUS_SUCCESS)
                    return LayoutPtr(nullptr, &hipblasLtMatrixLayoutDestroy);
                return LayoutPtr(wide, &hipblasLtMatrixLayoutDestroy);
            };
            const auto batched = makeLayout(), single = makeLayout();
            if(!batched || !single
               || hipblasLtMatrixLayoutSetAttribute(batched.get(),
                                                    HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                    &batchCount,
                                                    sizeof(batchCount))
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutSetAttribute(batched.get(),
                                                    HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                    &stride,
                                                    sizeof(stride))
                      != HIPBLAS_STATUS_SUCCESS)
                return false;

            return hipblasLtMatmul(handle,
                                   desc,
                                   &alpha,
                                   a,
                                   batched.get(),
                                   b,
                                   single.get(),
                                   &beta,
                                   c,
                                   batched.get(),
                                   d,
                                   batched.get(),
                                   nullptr,
                                   nullptr,
                                   0,
                                   nullptr)
                   != HIPBLAS_STATUS_SUCCESS;
        };
        EXPECT_EXIT(
            {
                const bool rejected = traceMatmul();
                // std::exit skips GoogleTest's fixture teardown.
                TearDown();
                std::exit(rejected ? EXIT_SUCCESS : EXIT_FAILURE);
            },
            ::testing::ExitedWithCode(EXIT_SUCCESS),
            "Adesc=\\[type=R_16F rows=2147483648 cols=2147483649 ld=4294967298 "
            "batch_count=2 batch_stride=2147483648 .*"
            "Bdesc=\\[type=R_16F rows=2147483648 cols=2147483649 ld=4294967298\\]");
    }

    // Extended-profile logging looks up the kernel and solution names of the unknown index
    // before the matmul rejects it. The logger reads its environment once per process, so
    // the call runs in a newly started copy of this binary.
    TEST_F(AlgoErrors, smoke_MatmulRejectsUnknownIndexWithAllLogging)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ScopedEnv level("HIPBLASLT_LOG_LEVEL", nullptr);
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "255");
        ScopedEnv file("HIPBLASLT_LOG_FILE", nullptr);

        EXPECT_EXIT(
            {
                const auto status = matmulWithUnknownIndex();
                // std::exit skips GoogleTest's fixture teardown, so invoke it manually.
                TearDown();
                std::exit(status != HIPBLAS_STATUS_SUCCESS ? 0 : 1);
            },
            ::testing::ExitedWithCode(0),
            "");
    }

    TEST_F(AlgoErrors, smoke_IsSolutionSupportedChecksIndexZero)
    {
        hipblasLtMatmulHeuristicResult_t result    = {};
        size_t                           workspace = 0;
        int                              count     = 0;
        const hipblasStatus_t            status    = hipblaslt_ext::isSolutionSupported(&result,
                                                                          handle,
                                                                          desc,
                                                                          &alpha,
                                                                          layout,
                                                                          layout,
                                                                          &beta,
                                                                          layout,
                                                                          layout,
                                                                          &workspace,
                                                                          &count);
        EXPECT_EQ(count, status == HIPBLAS_STATUS_SUCCESS ? 1 : 0);

        hipblasLtMatmulAlgo_t algo          = {};
        size_t                algoWorkspace = 0;
        const hipblasStatus_t direct        = hipblaslt_ext::matmulIsAlgoSupported(
            handle, desc, &alpha, layout, layout, &beta, layout, layout, algo, algoWorkspace);
        EXPECT_EQ(status == HIPBLAS_STATUS_SUCCESS, direct == HIPBLAS_STATUS_SUCCESS);
    }

#ifdef HIPBLASLT_USE_ROCROLLER
    // HIPBLASLT_USE_ROCROLLER=1 sends every problem down the rocRoller path, whose indices have
    // the top bit set. A non-negative index there belongs to a Tensile algo; decoded as a
    // rocRoller index it names an arbitrary tile, and building that kernel can take minutes.
    TEST_F(AlgoErrors, smoke_RocRollerHandleRejectsNonRocRollerIndex)
    {
        int             device = 0;
        hipDeviceProp_t props{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        if(std::string(props.gcnArchName).find("gfx1250") != std::string::npos
           || std::string(props.gcnArchName).find("gfx1251") != std::string::npos)
            GTEST_SKIP() << "gfx1250 and gfx1251 handles never use rocRoller";

        using HandlePtr = std::unique_ptr<void, decltype(&hipblasLtDestroy)>;
        auto createWith = [](const char* useRocRoller) {
            ScopedEnv         use("HIPBLASLT_USE_ROCROLLER", useRocRoller);
            hipblasLtHandle_t h = nullptr;
            EXPECT_EQ(hipblasLtCreate(&h), HIPBLAS_STATUS_SUCCESS);
            return HandlePtr(h, &hipblasLtDestroy);
        };
        HandlePtr         rocrollerOwner = createWith("1");
        HandlePtr         tensileOwner   = createWith("0");
        hipblasLtHandle_t rocroller      = rocrollerOwner.get();
        ASSERT_NE(rocroller, nullptr);
        ASSERT_NE(tensileOwner.get(), nullptr);

        auto isSupported = [&](hipblasLtMatmulAlgo_t algo) {
            size_t workspace = 0;
            return hipblaslt_ext::matmulIsAlgoSupported(
                rocroller, desc, &alpha, layout, layout, &beta, layout, layout, algo, workspace);
        };

        hipblasLtMatmulHeuristicResult_t result{};
        int                              count = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      rocroller, desc, layout, layout, layout, layout, pref, 1, &result, &count),
                  HIPBLAS_STATUS_SUCCESS);
        if(count == 0)
            GTEST_SKIP() << "rocRoller has no kernel for this problem on " << props.gcnArchName;

        int index = 0;
        std::memcpy(&index, result.algo.data, sizeof(index));
        ASSERT_LT(index, 0);
        EXPECT_EQ(isSupported(result.algo), HIPBLAS_STATUS_SUCCESS);

        // Clearing only the top bit leaves an index that decodes to the same kernel, so only
        // the top-bit check can refuse it.
        hipblasLtMatmulAlgo_t unmarked = result.algo;
        const int             cleared  = index & std::numeric_limits<int>::max();
        std::memcpy(unmarked.data, &cleared, sizeof(cleared));
        EXPECT_EQ(isSupported(unmarked), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtMatmul(rocroller,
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
                                  &unmarked,
                                  nullptr,
                                  0,
                                  nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);

        // The case from the field: an algo a Tensile handle chose, passed to a rocRoller handle.
        hipblasLtMatmulHeuristicResult_t tensile{};
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(tensileOwner.get(),
                                                  desc,
                                                  layout,
                                                  layout,
                                                  layout,
                                                  layout,
                                                  pref,
                                                  1,
                                                  &tensile,
                                                  &count),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(count, 0);
        std::memcpy(&index, tensile.algo.data, sizeof(index));
        ASSERT_GE(index, 0);
        EXPECT_EQ(isSupported(tensile.algo), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // rocRoller's Stream-K kernels split K across workgroups, so an algo naming one is
    // refused once uniform summation order is on, even when it was chosen with it off.
    TEST_F(AlgoErrors, pre_checkin_RocRollerStreamKAlgoIsRefusedUnderUniformSummationOrder)
    {
        int             device = 0;
        hipDeviceProp_t props{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        if(std::string(props.gcnArchName).find("gfx1250") != std::string::npos
           || std::string(props.gcnArchName).find("gfx1251") != std::string::npos)
            GTEST_SKIP() << "gfx1250 and gfx1251 handles never use rocRoller";

        hipblasLtHandle_t rocroller = nullptr;
        {
            ScopedEnv use("HIPBLASLT_USE_ROCROLLER", "1");
            ASSERT_EQ(hipblasLtCreate(&rocroller), HIPBLAS_STATUS_SUCCESS);
        }
        const std::unique_ptr<void, decltype(&hipblasLtDestroy)> owner(rocroller,
                                                                       &hipblasLtDestroy);

        // One output tile with a long K, which rocRoller runs as Stream-K.
        constexpr int64_t       m = 128, n = 256, k = 4096;
        hipblasLtMatrixLayout_t lA = nullptr, lB = nullptr, lCD = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lA, kType, m, k, m), HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr ownA(lA, &hipblasLtMatrixLayoutDestroy);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lB, kType, k, n, k), HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr ownB(lB, &hipblasLtMatrixLayoutDestroy);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lCD, kType, m, n, m), HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr ownCD(lCD, &hipblasLtMatrixLayoutDestroy);

        auto setUniformOrder = [&](int32_t value) {
            return hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT, &value, sizeof(value));
        };
        // The heuristic and matmulIsAlgoSupported both cap the workspace at this, and rocRoller
        // drops a Stream-K kernel whose workspace does not fit.
        constexpr size_t kMaxWorkspace = size_t(64) << 20;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &kMaxWorkspace,
                                                        sizeof(kMaxWorkspace)),
                  HIPBLAS_STATUS_SUCCESS);
        auto isSupported = [&](hipblasLtMatmulAlgo_t algo, size_t& workspace) {
            workspace = kMaxWorkspace;
            return hipblaslt_ext::matmulIsAlgoSupported(
                rocroller, desc, &alpha, lA, lB, &beta, lCD, lCD, algo, workspace);
        };

        ASSERT_EQ(setUniformOrder(0), HIPBLAS_STATUS_SUCCESS);
        hipblasLtMatmulHeuristicResult_t result{};
        int                              count = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      rocroller, desc, lA, lB, lCD, lCD, pref, 1, &result, &count),
                  HIPBLAS_STATUS_SUCCESS);
        if(count == 0
           || hipblaslt_ext::getKernelNameFromAlgo(rocroller, result.algo).find("_sk")
                  == std::string::npos)
            GTEST_SKIP() << "rocRoller chose no Stream-K kernel for this problem on "
                         << props.gcnArchName;
        size_t workspaceSize = 0;
        ASSERT_EQ(isSupported(result.algo, workspaceSize), HIPBLAS_STATUS_SUCCESS);

        // Sized for the Stream-K kernel, so only uniform summation order can refuse it.
        auto  freeBuffer = [](void* p) { static_cast<void>(hipFree(p)); };
        void *bigA = nullptr, *bigB = nullptr, *bigCD = nullptr, *workspace = nullptr;
        ASSERT_EQ(hipMalloc(&bigA, m * k * sizeof(uint16_t)), hipSuccess);
        const std::unique_ptr<void, decltype(freeBuffer)> ownBigA(bigA, freeBuffer);
        ASSERT_EQ(hipMalloc(&bigB, k * n * sizeof(uint16_t)), hipSuccess);
        const std::unique_ptr<void, decltype(freeBuffer)> ownBigB(bigB, freeBuffer);
        ASSERT_EQ(hipMalloc(&bigCD, m * n * sizeof(uint16_t)), hipSuccess);
        const std::unique_ptr<void, decltype(freeBuffer)> ownBigCD(bigCD, freeBuffer);
        ASSERT_EQ(hipMalloc(&workspace, std::max<size_t>(workspaceSize, 1)), hipSuccess);
        const std::unique_ptr<void, decltype(freeBuffer)> ownWorkspace(workspace, freeBuffer);

        auto matmul = [&]() {
            return hipblasLtMatmul(rocroller,
                                   desc,
                                   &alpha,
                                   bigA,
                                   lA,
                                   bigB,
                                   lB,
                                   &beta,
                                   bigCD,
                                   lCD,
                                   bigCD,
                                   lCD,
                                   &result.algo,
                                   workspace,
                                   workspaceSize,
                                   nullptr);
        };
        ASSERT_EQ(matmul(), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        ASSERT_EQ(setUniformOrder(1), HIPBLAS_STATUS_SUCCESS);
        size_t unused = 0;
        EXPECT_EQ(isSupported(result.algo, unused), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(matmul(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // Under uniform summation order, a tile rocRoller would run as Stream-K is kept with
    // Stream-K off, so the problem still gets kernels.
    TEST_F(AlgoErrors, pre_checkin_RocRollerKeepsStreamKTilesWithoutStreamKUnderUniformSummationOrder)
    {
        int             device = 0;
        hipDeviceProp_t props{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        if(std::string(props.gcnArchName).find("gfx1250") != std::string::npos
           || std::string(props.gcnArchName).find("gfx1251") != std::string::npos)
            GTEST_SKIP() << "gfx1250 and gfx1251 handles never use rocRoller";

        hipblasLtHandle_t rocroller = nullptr;
        {
            ScopedEnv use("HIPBLASLT_USE_ROCROLLER", "1");
            ASSERT_EQ(hipblasLtCreate(&rocroller), HIPBLAS_STATUS_SUCCESS);
        }
        const std::unique_ptr<void, decltype(&hipblasLtDestroy)> owner(rocroller,
                                                                       &hipblasLtDestroy);

        // One output tile with a long K, which rocRoller runs as Stream-K.
        constexpr int64_t       m = 128, n = 256, k = 4096;
        hipblasLtMatrixLayout_t lA = nullptr, lB = nullptr, lCD = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lA, kType, m, k, m), HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr ownA(lA, &hipblasLtMatrixLayoutDestroy);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lB, kType, k, n, k), HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr ownB(lB, &hipblasLtMatrixLayoutDestroy);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lCD, kType, m, n, m), HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr ownCD(lCD, &hipblasLtMatrixLayoutDestroy);

        constexpr size_t kMaxWorkspace = size_t(64) << 20;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &kMaxWorkspace,
                                                        sizeof(kMaxWorkspace)),
                  HIPBLAS_STATUS_SUCCESS);

        // Each candidate is a JIT-compiled kernel, so only a few are requested.
        std::array<hipblasLtMatmulHeuristicResult_t, 2> results{};
        auto heuristicWithUniformOrder = [&](int32_t value, int& count) {
            count = 0;
            ASSERT_EQ(
                hipblasLtMatmulDescSetAttribute(
                    desc, HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT, &value, sizeof(value)),
                HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(rocroller,
                                                      desc,
                                                      lA,
                                                      lB,
                                                      lCD,
                                                      lCD,
                                                      pref,
                                                      results.size(),
                                                      results.data(),
                                                      &count),
                      HIPBLAS_STATUS_SUCCESS);
        };
        auto nameOf = [&](hipblasLtMatmulAlgo_t algo) {
            return hipblaslt_ext::getKernelNameFromAlgo(rocroller, algo);
        };

        int count = 0;
        ASSERT_NO_FATAL_FAILURE(heuristicWithUniformOrder(0, count));
        if(count == 0 || nameOf(results[0].algo).find("_sk") == std::string::npos)
            GTEST_SKIP() << "rocRoller chose no Stream-K kernel for this problem on "
                         << props.gcnArchName;

        ASSERT_NO_FATAL_FAILURE(heuristicWithUniformOrder(1, count));
        ASSERT_GT(count, 0);
        for(int i = 0; i < count; ++i)
            EXPECT_EQ(nameOf(results[i].algo).find("_sk"), std::string::npos)
                << nameOf(results[i].algo);
        size_t workspaceSize = kMaxWorkspace;
        EXPECT_EQ(
            hipblaslt_ext::matmulIsAlgoSupported(
                rocroller, desc, &alpha, lA, lB, &beta, lCD, lCD, results[0].algo, workspaceSize),
            HIPBLAS_STATUS_SUCCESS);
    }
#endif

    TEST_F(AlgoErrors, MxFnuz_pre_checkin)
    {
        checkFp8FnuzRejection(false);
    }

#ifdef HIPBLASLT_USE_ROCROLLER
    TEST_F(AlgoErrors, ForcedRocRollerFnuz_pre_checkin)
    {
        checkFp8FnuzRejection(true);
    }
#endif

    void AlgoErrors::checkFp8FnuzRejection(bool forceRocRoller)
    {
        int             device = 0;
        hipDeviceProp_t props{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        if(std::string(props.gcnArchName).compare(0, 6, "gfx950") != 0)
            GTEST_SKIP() << "gfx950 OCP FP8 kernels";

        // The handle reads the override at creation, not when selecting a kernel.
        const ScopedEnv   rocRoller("HIPBLASLT_USE_ROCROLLER", forceRocRoller ? "1" : nullptr);
        hipblasLtHandle_t fp8Handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&fp8Handle), HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<void, decltype(&hipblasLtDestroy)> ownHandle(fp8Handle,
                                                                           &hipblasLtDestroy);

        const auto opA = HIPBLAS_OP_T;
        ASSERT_EQ(
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
            HIPBLAS_STATUS_SUCCESS);
        hipblasLtMatmulDesc_t mxDesc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&mxDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<hipblasLtMatmulDescOpaque_t, decltype(&hipblasLtMatmulDescDestroy)>
            ownDesc(mxDesc, &hipblasLtMatmulDescDestroy);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      mxDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                  HIPBLAS_STATUS_SUCCESS);

        constexpr size_t workspaceSize = size_t(8) << 20;
        void*            workspace     = nullptr;
        ASSERT_EQ(hipMalloc(&workspace, workspaceSize), hipSuccess);
        const std::unique_ptr<void, decltype(&hipFree)> ownWorkspace(workspace, &hipFree);
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &workspaceSize,
                                                        sizeof(workspaceSize)),
                  HIPBLAS_STATUS_SUCCESS);

        void*        scales     = nullptr;
        const size_t scaleBytes = kSize * (kSize / 32);
        ASSERT_EQ(hipMalloc(&scales, scaleBytes), hipSuccess);
        const std::unique_ptr<void, decltype(&hipFree)> ownScales(scales, &hipFree);
        ASSERT_EQ(hipMemset(scales, 0x7f, scaleBytes), hipSuccess); // UE8M0 1.0
        const auto mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        for(auto attr : {HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE})
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(mxDesc, attr, &mode, sizeof(mode)),
                      HIPBLAS_STATUS_SUCCESS);
        for(auto attr :
            {HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER})
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(mxDesc, attr, &scales, sizeof(scales)),
                      HIPBLAS_STATUS_SUCCESS);

        const auto testedDesc = forceRocRoller ? desc : mxDesc;
        // Both OCP inputs are 1.0, with unit block scales if used, so D must equal K.
        for(const auto& [ocpType, fnuzType, one] :
            {std::tuple{HIP_R_8F_E4M3, HIP_R_8F_E4M3_FNUZ, 0x38},
             std::tuple{HIP_R_8F_E5M2, HIP_R_8F_E5M2_FNUZ, 0x3c}})
        {
            SCOPED_TRACE(int(fnuzType));
            hipblasLtMatrixLayout_t ocp = nullptr, fnuz = nullptr;
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&ocp, ocpType, kSize, kSize, kSize),
                      HIPBLAS_STATUS_SUCCESS);
            const LayoutPtr ownOcp(ocp, &hipblasLtMatrixLayoutDestroy);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&fnuz, fnuzType, kSize, kSize, kSize),
                      HIPBLAS_STATUS_SUCCESS);
            const LayoutPtr ownFnuz(fnuz, &hipblasLtMatrixLayoutDestroy);
            ASSERT_EQ(hipMemset(a, one, kSize * kSize), hipSuccess);
            ASSERT_EQ(hipMemset(b, one, kSize * kSize), hipSuccess);

            auto heuristic = [&](hipblasLtMatmulDesc_t             problem,
                                 hipblasLtMatrixLayout_t           aLayout,
                                 hipblasLtMatrixLayout_t           bLayout,
                                 hipblasLtMatmulHeuristicResult_t& result,
                                 int&                              count) {
                return hipblasLtMatmulAlgoGetHeuristic(
                    fp8Handle, problem, aLayout, bLayout, layout, layout, pref, 1, &result, &count);
            };
            auto matmul = [&](hipblasLtMatrixLayout_t      aLayout,
                              hipblasLtMatrixLayout_t      bLayout,
                              const hipblasLtMatmulAlgo_t* algo) {
                return hipblasLtMatmul(fp8Handle,
                                       testedDesc,
                                       &alpha,
                                       a,
                                       aLayout,
                                       b,
                                       bLayout,
                                       &beta,
                                       c,
                                       layout,
                                       d,
                                       layout,
                                       algo,
                                       workspace,
                                       workspaceSize,
                                       nullptr);
            };

            hipblasLtMatmulHeuristicResult_t control{}, rejected{};
            int                              count = 0;
            ASSERT_EQ(heuristic(testedDesc, ocp, ocp, control, count), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(count, 1);
            ASSERT_EQ(hipMemset(d, 0, kSize * kSize * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(matmul(ocp, ocp, &control.algo), HIPBLAS_STATUS_SUCCESS);
            std::vector<uint16_t> output(kSize * kSize);
            ASSERT_EQ(
                hipMemcpy(
                    output.data(), d, output.size() * sizeof(output[0]), hipMemcpyDeviceToHost),
                hipSuccess);
            // 0x5800 is 128 in binary16.
            EXPECT_TRUE(
                std::all_of(output.begin(), output.end(), [](uint16_t v) { return v == 0x5800; }));

            if(!forceRocRoller)
            {
                // Without MX or an override, gfx950 already reports no FNUZ algorithm.
                EXPECT_EQ(heuristic(desc, fnuz, fnuz, rejected, count), HIPBLAS_STATUS_SUCCESS);
                EXPECT_EQ(count, 0);
            }

            for(const auto& [aLayout, bLayout] :
                {std::pair{fnuz, fnuz}, std::pair{fnuz, ocp}, std::pair{ocp, fnuz}})
            {
                SCOPED_TRACE(::testing::Message()
                             << "FNUZ on A/B: " << (aLayout == fnuz) << '/' << (bLayout == fnuz));
                count = -1;
                EXPECT_EQ(heuristic(testedDesc, aLayout, bLayout, rejected, count),
                          HIPBLAS_STATUS_NOT_SUPPORTED);
                EXPECT_EQ(count, 0);

                if(forceRocRoller)
                {
                    // This enumeration has no descriptor or scaling mode.
                    std::vector<hipblasLtMatmulHeuristicResult_t> all;
                    EXPECT_EQ(hipblaslt_ext::getAllAlgos(fp8Handle,
                                                         hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                                         opA,
                                                         HIPBLAS_OP_N,
                                                         aLayout == fnuz ? fnuzType : ocpType,
                                                         bLayout == fnuz ? fnuzType : ocpType,
                                                         HIP_R_32F,
                                                         HIP_R_32F,
                                                         HIPBLAS_COMPUTE_32F,
                                                         all),
                              HIPBLAS_STATUS_NOT_SUPPORTED);
                    EXPECT_TRUE(all.empty());
                }

                // Replay a valid OCP algorithm to exercise validation without a fresh heuristic.
                auto   algo     = control.algo;
                size_t required = 0;
                EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(fp8Handle,
                                                               testedDesc,
                                                               &alpha,
                                                               aLayout,
                                                               bLayout,
                                                               &beta,
                                                               layout,
                                                               layout,
                                                               algo,
                                                               required),
                          HIPBLAS_STATUS_NOT_SUPPORTED);
                EXPECT_EQ(matmul(aLayout, bLayout, &control.algo), HIPBLAS_STATUS_NOT_SUPPORTED);
                EXPECT_EQ(matmul(aLayout, bLayout, nullptr), HIPBLAS_STATUS_NOT_SUPPORTED);

                hipblaslt_ext::Gemm gemm(fp8Handle,
                                         opA,
                                         HIPBLAS_OP_N,
                                         ocpType,
                                         ocpType,
                                         kType,
                                         kType,
                                         HIPBLAS_COMPUTE_32F);
                EXPECT_EQ(
                    gemm.setProblem(
                        testedDesc, &alpha, a, aLayout, b, bLayout, &beta, c, layout, d, layout),
                    HIPBLAS_STATUS_NOT_SUPPORTED);
            }
        }
    }

    // No kernel applies an aux scale, so both APIs refuse a non-null one.
    TEST_F(AlgoErrors, smoke_AuxScaleIsRefused)
    {
        void* scaleAux = c;
        EXPECT_EQ(
            hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER, &scaleAux, sizeof(void*)),
            HIPBLAS_STATUS_NOT_SUPPORTED);

        void* noScale = nullptr;
        EXPECT_EQ(
            hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER, &noScale, sizeof(void*)),
            HIPBLAS_STATUS_SUCCESS);

        hipblaslt_ext::GemmEpilogue epilogue;
        hipblaslt_ext::GemmInputs   in = inputs();
        in.setScaleAux(scaleAux);

        hipblaslt_ext::Gemm gemm(
            handle, HIPBLAS_OP_N, HIPBLAS_OP_N, kType, kType, kType, kType, HIPBLAS_COMPUTE_32F);
        EXPECT_EQ(gemm.setProblem(kSize, kSize, kSize, 1, epilogue, in),
                  HIPBLAS_STATUS_NOT_SUPPORTED);

        hipblaslt_ext::GroupedGemm grouped(
            handle, HIPBLAS_OP_N, HIPBLAS_OP_N, kType, kType, kType, kType, HIPBLAS_COMPUTE_32F);
        std::vector<int64_t>                     size(2, kSize), batch(2, 1);
        std::vector<hipblaslt_ext::GemmEpilogue> epilogues(2);
        std::vector<hipblaslt_ext::GemmInputs>   ins{inputs(), in};
        EXPECT_EQ(grouped.setProblem(size, size, size, batch, epilogues, ins),
                  HIPBLAS_STATUS_NOT_SUPPORTED);
    }

    // A grouped problem reads its epilogue entry per group; none is refused, not read out of
    // bounds.
    TEST_F(AlgoErrors, smoke_ExtGroupedGemmRefusesNoEpilogue)
    {
        constexpr hipDataType      bf16 = HIP_R_16BF;
        hipblaslt_ext::GroupedGemm grouped(
            handle, HIPBLAS_OP_T, HIPBLAS_OP_N, bf16, bf16, bf16, bf16, HIPBLAS_COMPUTE_32F);
        std::vector<int64_t>                     size(2, kSize), batch(2, 1);
        std::vector<hipblaslt_ext::GemmEpilogue> epilogues;
        std::vector<hipblaslt_ext::GemmInputs>   ins{inputs(), inputs()};
        EXPECT_EQ(grouped.setProblem(size, size, size, batch, epilogues, ins),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    // The extension API computes every layout as column-major, so a row-major A, B, C or D is
    // refused rather than multiplied as if it were column-major (ROCM-29960). The C API
    // rewrites a row-major A or B as its column-major transpose, but still refuses C and D
    // with different orders. ORDER_COL set explicitly on all four is the control: it must
    // still get algorithms and pass every call.
    TEST_F(AlgoErrors, smoke_RowOrderIsRefused)
    {
        const LayoutPtr         colOwner = layoutWithOrder(HIPBLASLT_ORDER_COL);
        const LayoutPtr         rowOwner = layoutWithOrder(HIPBLASLT_ORDER_ROW);
        hipblasLtMatrixLayout_t col = colOwner.get(), row = rowOwner.get();

        hipblasLtMatmulHeuristicResult_t control{};
        int                              controlCount = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, col, col, col, col, pref, 1, &control, &controlCount),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(controlCount, 0);

        // rowIndex -1 is the all-column control; 0..3 puts ROW on A, B, C or D alone.
        for(int rowIndex = -1; rowIndex < 4; rowIndex++)
        {
            hipblasLtMatrixLayout_t mats[4] = {col, col, col, col};
            if(rowIndex >= 0)
                mats[rowIndex] = row;
            const hipblasStatus_t expected
                = rowIndex < 0 ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_NOT_SUPPORTED;
            const std::string which = rowIndex < 0 ? "control" : std::string(1, "ABCD"[rowIndex]);
            const bool        cApiRewrites = rowIndex == 0 || rowIndex == 1;

            hipblasLtMatmulHeuristicResult_t result{};
            int                              returned = -1;
            EXPECT_EQ(
                hipblasLtMatmulAlgoGetHeuristic(
                    handle, desc, mats[0], mats[1], mats[2], mats[3], pref, 1, &result, &returned),
                cApiRewrites ? HIPBLAS_STATUS_SUCCESS : expected)
                << which;
            if(cApiRewrites)
                EXPECT_GT(returned, 0) << which;
            else if(rowIndex >= 0)
                EXPECT_EQ(returned, 0) << which;
            EXPECT_EQ(hipblasLtMatmul(handle,
                                      desc,
                                      &alpha,
                                      a,
                                      mats[0],
                                      b,
                                      mats[1],
                                      &beta,
                                      c,
                                      mats[2],
                                      d,
                                      mats[3],
                                      nullptr,
                                      nullptr,
                                      0,
                                      nullptr),
                      cApiRewrites ? HIPBLAS_STATUS_SUCCESS : expected)
                << which;

            hipblaslt_ext::Gemm gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            EXPECT_EQ(gemm.setProblem(
                          desc, &alpha, a, mats[0], b, mats[1], &beta, c, mats[2], d, mats[3]),
                      expected)
                << which;

            hipblaslt_ext::GroupedGemm           grouped(handle,
                                               HIPBLAS_OP_N,
                                               HIPBLAS_OP_N,
                                               kType,
                                               kType,
                                               kType,
                                               kType,
                                               HIPBLAS_COMPUTE_32F);
            std::vector<hipblasLtMatmulDesc_t>   descs{desc, desc};
            std::vector<void*>                   alphas{&alpha, &alpha}, betas{&beta, &beta};
            std::vector<void*>                   as{a, a}, bs{b, b}, cs{c, c}, ds{d, d};
            std::vector<hipblasLtMatrixLayout_t> la{col, mats[0]}, lb{col, mats[1]};
            std::vector<hipblasLtMatrixLayout_t> lc{col, mats[2]}, ld{col, mats[3]};
            EXPECT_EQ(grouped.setProblem(descs, alphas, as, la, bs, lb, betas, cs, lc, ds, ld),
                      expected)
                << which << " in the second of two grouped GEMMs";

            size_t workspace = 0;
            EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                           desc,
                                                           &alpha,
                                                           mats[0],
                                                           mats[1],
                                                           &beta,
                                                           mats[2],
                                                           mats[3],
                                                           control.algo,
                                                           workspace),
                      expected)
                << which;

            hipblasLtMatmulHeuristicResult_t supported      = control;
            int                              supportedCount = 0;
            EXPECT_EQ(hipblaslt_ext::isSolutionSupported(&supported,
                                                         handle,
                                                         desc,
                                                         &alpha,
                                                         mats[0],
                                                         mats[1],
                                                         &beta,
                                                         mats[2],
                                                         mats[3],
                                                         nullptr,
                                                         &supportedCount),
                      expected)
                << which;

            // 1 is tuned and 0 is untuned; -1 is a problem the library cannot answer for.
            const int tuned
                = hipblaslt_ext::matmulIsTuned(handle, desc, mats[0], mats[1], mats[2], mats[3]);
            if(rowIndex < 0)
                EXPECT_GE(tuned, 0) << which;
            else
                EXPECT_EQ(tuned, -1) << which;
        }

        // GemmProblemType carries an order for A and B only.
        for(int rowIndex = -1; rowIndex < 2; rowIndex++)
        {
            const hipblasStatus_t expected
                = rowIndex < 0 ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_NOT_SUPPORTED;
            const std::string which = rowIndex < 0 ? "control" : std::string(1, "AB"[rowIndex]);

            hipblaslt_ext::Gemm            gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmProblemType problemType = gemm.getProblemTypes();
            problemType.setOrderA(rowIndex == 0 ? HIPBLASLT_ORDER_ROW : HIPBLASLT_ORDER_COL);
            problemType.setOrderB(rowIndex == 1 ? HIPBLASLT_ORDER_ROW : HIPBLASLT_ORDER_COL);

            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs   in     = inputs();
            const int64_t               stride = kSize * kSize;
            EXPECT_EQ(gemm.setProblem(kSize,
                                      kSize,
                                      kSize,
                                      1,
                                      kSize,
                                      kSize,
                                      kSize,
                                      kSize,
                                      stride,
                                      stride,
                                      stride,
                                      stride,
                                      epilogue,
                                      in,
                                      problemType),
                      expected)
                << which;

            hipblaslt_ext::GroupedGemm grouped(handle,
                                               HIPBLAS_OP_N,
                                               HIPBLAS_OP_N,
                                               kType,
                                               kType,
                                               kType,
                                               kType,
                                               HIPBLAS_COMPUTE_32F);
            std::vector<int64_t>       size(2, kSize), batch(2, 1), strides(2, stride);
            std::vector<hipblaslt_ext::GemmEpilogue> epilogues(2);
            std::vector<hipblaslt_ext::GemmInputs>   ins(2, inputs());
            EXPECT_EQ(grouped.setProblem(size,
                                         size,
                                         size,
                                         batch,
                                         size,
                                         size,
                                         size,
                                         size,
                                         strides,
                                         strides,
                                         strides,
                                         strides,
                                         epilogues,
                                         ins,
                                         problemType),
                      expected)
                << which;
        }
    }

    // The kernels write D, and read C, column-major only; swizzled orders exist only for A and B.
    // A swizzled order, or a value no enumerator names, on C or D is refused rather than computed
    // as column-major.
    TEST_F(AlgoErrors, smoke_OutputOrderOtherThanColIsRefused)
    {
        const LayoutPtr         colOwner = layoutWithOrder(HIPBLASLT_ORDER_COL);
        hipblasLtMatrixLayout_t col      = colOwner.get();

        hipblasLtMatmulHeuristicResult_t control{};
        int                              controlCount = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, col, col, col, col, pref, 1, &control, &controlCount),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(controlCount, 0);

        for(const auto order : {HIPBLASLT_ORDER_COL16_4R8,
                                HIPBLASLT_ORDER_COL16_4R16,
                                HIPBLASLT_ORDER_COL16_4R32,
                                hipblasLtOrder_t(7)})
            for(int index = 2; index < 4; index++)
            {
                const LayoutPtr         owner   = layoutWithOrder(order);
                hipblasLtMatrixLayout_t mats[4] = {col, col, col, col};
                mats[index]                     = owner.get();
                const std::string which
                    = std::string(1, "ABCD"[index]) + " order " + std::to_string(int(order));

                hipblasLtMatmulHeuristicResult_t result{};
                int                              returned = -1;
                EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                          desc,
                                                          mats[0],
                                                          mats[1],
                                                          mats[2],
                                                          mats[3],
                                                          pref,
                                                          1,
                                                          &result,
                                                          &returned),
                          HIPBLAS_STATUS_NOT_SUPPORTED)
                    << which;
                EXPECT_EQ(returned, 0) << which;
                EXPECT_EQ(hipblasLtMatmul(handle,
                                          desc,
                                          &alpha,
                                          a,
                                          mats[0],
                                          b,
                                          mats[1],
                                          &beta,
                                          c,
                                          mats[2],
                                          d,
                                          mats[3],
                                          nullptr,
                                          nullptr,
                                          0,
                                          nullptr),
                          HIPBLAS_STATUS_NOT_SUPPORTED)
                    << which;

                hipblaslt_ext::Gemm gemm(handle,
                                         HIPBLAS_OP_N,
                                         HIPBLAS_OP_N,
                                         kType,
                                         kType,
                                         kType,
                                         kType,
                                         HIPBLAS_COMPUTE_32F);
                EXPECT_EQ(gemm.setProblem(
                              desc, &alpha, a, mats[0], b, mats[1], &beta, c, mats[2], d, mats[3]),
                          HIPBLAS_STATUS_NOT_SUPPORTED)
                    << which;

                size_t workspace = 0;
                EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                               desc,
                                                               &alpha,
                                                               mats[0],
                                                               mats[1],
                                                               &beta,
                                                               mats[2],
                                                               mats[3],
                                                               control.algo,
                                                               workspace),
                          HIPBLAS_STATUS_NOT_SUPPORTED)
                    << which;
                hipblasLtMatmulHeuristicResult_t supported      = control;
                int                              supportedCount = 0;
                EXPECT_EQ(hipblaslt_ext::isSolutionSupported(&supported,
                                                             handle,
                                                             desc,
                                                             &alpha,
                                                             mats[0],
                                                             mats[1],
                                                             &beta,
                                                             mats[2],
                                                             mats[3],
                                                             nullptr,
                                                             &supportedCount),
                          HIPBLAS_STATUS_NOT_SUPPORTED)
                    << which;
                EXPECT_EQ(
                    hipblaslt_ext::matmulIsTuned(handle, desc, mats[0], mats[1], mats[2], mats[3]),
                    -1)
                    << which;
            }
    }

    // A missing handle, descriptor, layout or pointer is reported the same way whatever the
    // layouts' order is: each invalid call below must return the status it returns with
    // column-major layouts, not HIPBLAS_STATUS_NOT_SUPPORTED.
    TEST_F(AlgoErrors, smoke_RowOrderKeepsArgumentValidationFirst)
    {
        const LayoutPtr         colOwner = layoutWithOrder(HIPBLASLT_ORDER_COL);
        const LayoutPtr         rowOwner = layoutWithOrder(HIPBLASLT_ORDER_ROW);
        hipblasLtMatrixLayout_t col = colOwner.get(), row = rowOwner.get();

        hipblasLtMatmulHeuristicResult_t control{};
        int                              controlCount = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, col, col, col, col, pref, 1, &control, &controlCount),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(controlCount, 0);

        // Each case gets the layout under test as A (it decides the order) and column-major
        // layouts elsewhere.
        using Call     = std::function<int(hipblasLtMatrixLayout_t)>;
        auto heuristic = [&](hipblasLtHandle_t           h,
                             hipblasLtMatmulDesc_t       d,
                             hipblasLtMatmulPreference_t p,
                             int                         requested,
                             bool                        count) {
            return [=](hipblasLtMatrixLayout_t l) {
                hipblasLtMatmulHeuristicResult_t result{};
                int                              returned = 0;
                return int(hipblasLtMatmulAlgoGetHeuristic(
                    h, d, l, col, col, col, p, requested, &result, count ? &returned : nullptr));
            };
        };
        auto matmul = [&](hipblasLtHandle_t       h,
                          hipblasLtMatmulDesc_t   d,
                          const void*             alphaPtr,
                          const void*             aPtr,
                          hipblasLtMatrixLayout_t layoutB,
                          void*                   dPtr,
                          size_t                  workspaceSize) {
            return [=, bPtr = b, cPtr = c, betaPtr = &beta, algo = control.algo](
                       hipblasLtMatrixLayout_t l) {
                return int(hipblasLtMatmul(h,
                                           d,
                                           alphaPtr,
                                           aPtr,
                                           l,
                                           bPtr,
                                           layoutB,
                                           betaPtr,
                                           cPtr,
                                           col,
                                           dPtr,
                                           col,
                                           &algo,
                                           nullptr,
                                           workspaceSize,
                                           nullptr));
            };
        };
        // The layout under test goes in A, or in B when A is the one left null.
        auto layoutsWithNull = [col](hipblasLtMatrixLayout_t l, int nullSlot) {
            std::array<hipblasLtMatrixLayout_t, 4> mats{l, col, col, col};
            if(nullSlot == 0)
                mats[1] = l;
            if(nullSlot >= 0)
                mats[nullSlot] = nullptr;
            return mats;
        };
        auto heuristicNullLayout = [&](int nullSlot) {
            return [=, this](hipblasLtMatrixLayout_t l) {
                const auto                       mats = layoutsWithNull(l, nullSlot);
                hipblasLtMatmulHeuristicResult_t result{};
                int                              returned = 0;
                return int(hipblasLtMatmulAlgoGetHeuristic(
                    handle, desc, mats[0], mats[1], mats[2], mats[3], pref, 1, &result, &returned));
            };
        };
        auto matmulWith = [&](const void* betaPtr, const void* cPtr, int nullSlot) {
            return [=, this, alphaPtr = &alpha, aPtr = a, bPtr = b, dPtr = d, algo = control.algo](
                       hipblasLtMatrixLayout_t l) {
                const auto mats = layoutsWithNull(l, nullSlot);
                return int(hipblasLtMatmul(handle,
                                           desc,
                                           alphaPtr,
                                           aPtr,
                                           mats[0],
                                           bPtr,
                                           mats[1],
                                           betaPtr,
                                           cPtr,
                                           mats[2],
                                           dPtr,
                                           mats[3],
                                           &algo,
                                           nullptr,
                                           0,
                                           nullptr));
            };
        };
        auto gemmNullLayout = [&](int nullSlot) {
            return [=, this](hipblasLtMatrixLayout_t l) {
                const auto          mats = layoutsWithNull(l, nullSlot);
                hipblaslt_ext::Gemm gemm(handle,
                                         HIPBLAS_OP_N,
                                         HIPBLAS_OP_N,
                                         kType,
                                         kType,
                                         kType,
                                         kType,
                                         HIPBLAS_COMPUTE_32F);
                return int(gemm.setProblem(
                    desc, &alpha, a, mats[0], b, mats[1], &beta, c, mats[2], d, mats[3]));
            };
        };
        auto algoSupported
            = [&](hipblasLtMatmulDesc_t matmulDesc, const void* alphaPtr, const void* betaPtr) {
                  return [=, this, algo = control.algo](hipblasLtMatrixLayout_t l) mutable {
                      size_t workspace = 0;
                      return int(hipblaslt_ext::matmulIsAlgoSupported(
                          handle, matmulDesc, alphaPtr, l, col, betaPtr, col, col, algo, workspace));
                  };
              };
        auto solutionSupported
            = [&](hipblasLtMatmulDesc_t matmulDesc, const void* alphaPtr, const void* betaPtr) {
                  return [=, this, result = control](hipblasLtMatrixLayout_t l) mutable {
                      int count = 0;
                      return int(hipblaslt_ext::isSolutionSupported(
                          &result, handle, matmulDesc, alphaPtr, l, col, betaPtr, col, col, nullptr, &count));
                  };
              };
        // The extension cases vary one scalar or data pointer; the layout under test is A, or
        // for GemmProblemType the order it gives A.
        auto gemmDesc = [&](const void* alphaPtr,
                            const void* betaPtr,
                            const void* aPtr,
                            const void* cPtr,
                            void*       dPtr) {
            return [=, this](hipblasLtMatrixLayout_t l) {
                hipblaslt_ext::Gemm gemm(handle,
                                         HIPBLAS_OP_N,
                                         HIPBLAS_OP_N,
                                         kType,
                                         kType,
                                         kType,
                                         kType,
                                         HIPBLAS_COMPUTE_32F);
                return int(gemm.setProblem(
                    desc, alphaPtr, aPtr, l, b, col, betaPtr, cPtr, col, dPtr, col));
            };
        };
        auto groupedDesc = [&](void* alphaPtr, void* betaPtr, void* aPtr, void* dPtr) {
            return [=, this](hipblasLtMatrixLayout_t l) {
                hipblaslt_ext::GroupedGemm         grouped(handle,
                                                   HIPBLAS_OP_N,
                                                   HIPBLAS_OP_N,
                                                   kType,
                                                   kType,
                                                   kType,
                                                   kType,
                                                   HIPBLAS_COMPUTE_32F);
                std::vector<hipblasLtMatmulDesc_t> descs{desc, desc};
                std::vector<void*>                 alphas{&alpha, alphaPtr}, betas{&beta, betaPtr};
                std::vector<void*>                 as{a, aPtr}, bs{b, b}, cs{c, c}, ds{d, dPtr};
                std::vector<hipblasLtMatrixLayout_t> la{col, l}, lb{col, col}, lc{col, col},
                    ld{col, col};
                return int(
                    grouped.setProblem(descs, alphas, as, la, bs, lb, betas, cs, lc, ds, ld));
            };
        };
        auto inputsWith = [&](const void* alphaPtr, const void* betaPtr, void* aPtr, void* dPtr) {
            hipblaslt_ext::GemmInputs in = inputs();
            in.setAlpha(alphaPtr);
            in.setBeta(betaPtr);
            in.setA(aPtr);
            in.setD(dPtr);
            return in;
        };
        auto problemTypeFor
            = [](hipblaslt_ext::GemmProblemType type, hipblasLtMatrixLayout_t l, bool rowMajor) {
                  type.setOrderA(rowMajor ? HIPBLASLT_ORDER_ROW : HIPBLASLT_ORDER_COL);
                  return type;
              };
        const int64_t stride          = kSize * kSize;
        auto          gemmProblemType = [&](const void* alphaPtr,
                                   const void* betaPtr,
                                   void*       aPtr,
                                   void*       dPtr,
                                   int64_t     k = kSize) {
            return [=, this](hipblasLtMatrixLayout_t l) {
                hipblaslt_ext::Gemm            gemm(handle,
                                         HIPBLAS_OP_N,
                                         HIPBLAS_OP_N,
                                         kType,
                                         kType,
                                         kType,
                                         kType,
                                         HIPBLAS_COMPUTE_32F);
                hipblaslt_ext::GemmProblemType type
                    = problemTypeFor(gemm.getProblemTypes(), l, l == row);
                hipblaslt_ext::GemmEpilogue epilogue;
                hipblaslt_ext::GemmInputs   in = inputsWith(alphaPtr, betaPtr, aPtr, dPtr);
                return int(gemm.setProblem(kSize,
                                           kSize,
                                           k,
                                           1,
                                           kSize,
                                           kSize,
                                           kSize,
                                           kSize,
                                           stride,
                                           stride,
                                           stride,
                                           stride,
                                           epilogue,
                                           in,
                                           type));
            };
        };
        auto groupedProblemType = [&](const void* alphaPtr,
                                      const void* betaPtr,
                                      void*       aPtr,
                                      void*       dPtr,
                                      int64_t     k = kSize) {
            return [=, this](hipblasLtMatrixLayout_t l) {
                hipblaslt_ext::GroupedGemm     grouped(handle,
                                                   HIPBLAS_OP_N,
                                                   HIPBLAS_OP_N,
                                                   kType,
                                                   kType,
                                                   kType,
                                                   kType,
                                                   HIPBLAS_COMPUTE_32F);
                hipblaslt_ext::GemmProblemType type
                    = problemTypeFor(grouped.getProblemTypes()[0], l, l == row);
                std::vector<int64_t> size(2, kSize), batch(2, 1), strides(2, stride);
                std::vector<int64_t> ks{kSize, k};
                std::vector<hipblaslt_ext::GemmEpilogue> epilogues(2);
                std::vector<hipblaslt_ext::GemmInputs>   ins{
                    inputs(), inputsWith(alphaPtr, betaPtr, aPtr, dPtr)};
                return int(grouped.setProblem(size,
                                              size,
                                              ks,
                                              batch,
                                              size,
                                              size,
                                              size,
                                              size,
                                              strides,
                                              strides,
                                              strides,
                                              strides,
                                              epilogues,
                                              ins,
                                              type));
            };
        };
        const std::vector<std::pair<std::string, Call>> cases = {
            {"heuristic, null handle", heuristic(nullptr, desc, pref, 1, true)},
            {"heuristic, null descriptor", heuristic(handle, nullptr, pref, 1, true)},
            {"heuristic, null preference", heuristic(handle, desc, nullptr, 1, true)},
            {"heuristic, zero algos requested", heuristic(handle, desc, pref, 0, true)},
            {"heuristic, null algo count", heuristic(handle, desc, pref, 1, false)},
            {"heuristic, null A layout", heuristicNullLayout(0)},
            {"heuristic, null B layout", heuristicNullLayout(1)},
            {"heuristic, null C layout", heuristicNullLayout(2)},
            {"heuristic, null D layout", heuristicNullLayout(3)},
            {"matmul, null handle", matmul(nullptr, desc, &alpha, a, col, d, 0)},
            {"matmul, null descriptor", matmul(handle, nullptr, &alpha, a, col, d, 0)},
            {"matmul, null B layout", matmul(handle, desc, &alpha, a, nullptr, d, 0)},
            {"matmul, null alpha", matmul(handle, desc, nullptr, a, col, d, 0)},
            {"matmul, null A with nonzero alpha", matmul(handle, desc, &alpha, nullptr, col, d, 0)},
            {"matmul, null D", matmul(handle, desc, &alpha, a, col, nullptr, 0)},
            {"matmul, null workspace with a size", matmul(handle, desc, &alpha, a, col, d, 1024)},
            {"matmul, null A layout", matmulWith(&beta, c, 0)},
            {"matmul, null C layout", matmulWith(&beta, c, 2)},
            {"matmul, null D layout", matmulWith(&beta, c, 3)},
            {"matmul, null beta", matmulWith(nullptr, c, -1)},
            {"matmul, null C", matmulWith(&beta, nullptr, -1)},
            {"Gemm::setProblem, null A layout", gemmNullLayout(0)},
            {"Gemm::setProblem, null B layout", gemmNullLayout(1)},
            {"Gemm::setProblem, null C layout", gemmNullLayout(2)},
            {"Gemm::setProblem, null D layout", gemmNullLayout(3)},
            {"Gemm::setProblem, null descriptor",
             [&](hipblasLtMatrixLayout_t l) {
                 hipblaslt_ext::Gemm gemm(handle,
                                          HIPBLAS_OP_N,
                                          HIPBLAS_OP_N,
                                          kType,
                                          kType,
                                          kType,
                                          kType,
                                          HIPBLAS_COMPUTE_32F);
                 return int(gemm.setProblem(nullptr, &alpha, a, l, b, col, &beta, c, col, d, col));
             }},
            {"GroupedGemm::setProblem, null second descriptor",
             [&](hipblasLtMatrixLayout_t l) {
                 hipblaslt_ext::GroupedGemm           grouped(handle,
                                                    HIPBLAS_OP_N,
                                                    HIPBLAS_OP_N,
                                                    kType,
                                                    kType,
                                                    kType,
                                                    kType,
                                                    HIPBLAS_COMPUTE_32F);
                 std::vector<hipblasLtMatmulDesc_t>   descs{desc, nullptr};
                 std::vector<void*>                   alphas{&alpha, &alpha}, betas{&beta, &beta};
                 std::vector<void*>                   as{a, a}, bs{b, b}, cs{c, c}, ds{d, d};
                 std::vector<hipblasLtMatrixLayout_t> la{l, col}, lb{col, col}, lc{col, col},
                     ld{col, col};
                 return int(
                     grouped.setProblem(descs, alphas, as, la, bs, lb, betas, cs, lc, ds, ld));
             }},
            {"Gemm::setProblem, null alpha", gemmDesc(nullptr, &beta, a, c, d)},
            {"Gemm::setProblem, null beta", gemmDesc(&alpha, nullptr, a, c, d)},
            {"Gemm::setProblem, null A with nonzero alpha", gemmDesc(&alpha, &beta, nullptr, c, d)},
            {"Gemm::setProblem, null C", gemmDesc(&alpha, &beta, a, nullptr, d)},
            {"Gemm::setProblem, null D", gemmDesc(&alpha, &beta, a, c, nullptr)},
            {"GroupedGemm::setProblem, null second alpha", groupedDesc(nullptr, &beta, a, d)},
            {"GroupedGemm::setProblem, null second beta", groupedDesc(&alpha, nullptr, a, d)},
            {"GroupedGemm::setProblem, null second A", groupedDesc(&alpha, &beta, nullptr, d)},
            {"GroupedGemm::setProblem, null second D", groupedDesc(&alpha, &beta, a, nullptr)},
            {"Gemm::setProblem with GemmProblemType, null alpha",
             gemmProblemType(nullptr, &beta, a, d)},
            {"Gemm::setProblem with GemmProblemType, null beta",
             gemmProblemType(&alpha, nullptr, a, d)},
            {"Gemm::setProblem with GemmProblemType, null A",
             gemmProblemType(&alpha, &beta, nullptr, d)},
            {"Gemm::setProblem with GemmProblemType, null D",
             gemmProblemType(&alpha, &beta, a, nullptr)},
            {"GroupedGemm::setProblem with GemmProblemType, null second alpha",
             groupedProblemType(nullptr, &beta, a, d)},
            {"GroupedGemm::setProblem with GemmProblemType, null second beta",
             groupedProblemType(&alpha, nullptr, a, d)},
            {"GroupedGemm::setProblem with GemmProblemType, null second A",
             groupedProblemType(&alpha, &beta, nullptr, d)},
            // Creation, after the argument checks, rejects a null alpha even when K is 0.
            {"Gemm::setProblem with GemmProblemType, K of 0, null alpha",
             gemmProblemType(nullptr, &beta, a, d, 0)},
            {"GroupedGemm::setProblem with GemmProblemType, K of 0, null second alpha",
             groupedProblemType(nullptr, &beta, a, d, 0)},
            {"GroupedGemm::setProblem with GemmProblemType, null second D",
             groupedProblemType(&alpha, &beta, a, nullptr)},
            {"matmulIsAlgoSupported, null handle",
             [&](hipblasLtMatrixLayout_t l) {
                 size_t workspace = 0;
                 return int(hipblaslt_ext::matmulIsAlgoSupported(
                     nullptr, desc, &alpha, l, col, &beta, col, col, control.algo, workspace));
             }},
            {"matmulIsAlgoSupported, null alpha",
             [&](hipblasLtMatrixLayout_t l) {
                 size_t workspace = 0;
                 return int(hipblaslt_ext::matmulIsAlgoSupported(
                     handle, desc, nullptr, l, col, &beta, col, col, control.algo, workspace));
             }},
            {"matmulIsAlgoSupported, null descriptor", algoSupported(nullptr, &alpha, &beta)},
            {"matmulIsAlgoSupported, null beta", algoSupported(desc, &alpha, nullptr)},
            {"isSolutionSupported, null descriptor", solutionSupported(nullptr, &alpha, &beta)},
            {"isSolutionSupported, null alpha", solutionSupported(desc, nullptr, &beta)},
            {"isSolutionSupported, null beta", solutionSupported(desc, &alpha, nullptr)},
            {"isSolutionSupported, null handle",
             [&](hipblasLtMatrixLayout_t l) {
                 hipblasLtMatmulHeuristicResult_t supported = control;
                 int                              count     = 0;
                 return int(hipblaslt_ext::isSolutionSupported(
                     &supported, nullptr, desc, &alpha, l, col, &beta, col, col, nullptr, &count));
             }},
            {"matmulIsTuned, null handle",
             [&](hipblasLtMatrixLayout_t l) {
                 return hipblaslt_ext::matmulIsTuned(nullptr, desc, l, col, col, col);
             }},
        };
        for(const auto& [name, call] : cases)
        {
            const int columnMajor = call(col);
            EXPECT_NE(columnMajor, int(HIPBLAS_STATUS_SUCCESS)) << name;
            EXPECT_NE(columnMajor, int(HIPBLAS_STATUS_NOT_SUPPORTED)) << name;
            EXPECT_EQ(call(row), columnMajor) << name;
        }
    }

    // An empty problem returns before its pointers are checked, so a null alpha is accepted with
    // column-major layouts, and a row-major one is still refused.
    TEST_F(AlgoErrors, smoke_EmptyRowMajorProblemIsRefused)
    {
        for(const bool rowMajor : {false, true})
        {
            hipblaslt_ext::Gemm gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmProblemType type = gemm.getProblemTypes();
            type.setOrderA(rowMajor ? HIPBLASLT_ORDER_ROW : HIPBLASLT_ORDER_COL);
            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs   in = inputs();
            in.setAlpha(nullptr);
            const int64_t stride = kSize * kSize;
            EXPECT_EQ(gemm.setProblem(0,
                                      kSize,
                                      kSize,
                                      1,
                                      kSize,
                                      kSize,
                                      kSize,
                                      kSize,
                                      stride,
                                      stride,
                                      stride,
                                      stride,
                                      epilogue,
                                      in,
                                      type),
                      rowMajor ? HIPBLAS_STATUS_NOT_SUPPORTED : HIPBLAS_STATUS_SUCCESS)
                << (rowMajor ? "row-major A" : "column-major A");
        }
    }

    // The extension API never sends grouped layouts to the grouped path, so a grouped layout
    // must not let a row-major one through. The C API sends the call to the grouped path, which
    // rejects the mix itself.
    TEST_F(AlgoErrors, smoke_RowOrderIsRefusedBesideAGroupedLayout)
    {
        const LayoutPtr         colOwner = layoutWithOrder(HIPBLASLT_ORDER_COL);
        const LayoutPtr         rowOwner = layoutWithOrder(HIPBLASLT_ORDER_ROW);
        hipblasLtMatrixLayout_t col = colOwner.get(), row = rowOwner.get();

        hipblasLtMatrixLayout_t groupedLayout = nullptr;
        ASSERT_EQ(
            hipblasLtGroupedMatrixLayoutCreate(&groupedLayout, kType, 2, nullptr, nullptr, nullptr),
            HIPBLAS_STATUS_SUCCESS);
        const LayoutPtr groupedOwner(groupedLayout, &hipblasLtMatrixLayoutDestroy);
        const uint64_t  extent = kSize;
        const int64_t   ld     = kSize;
        for(auto attr : {HIPBLASLT_MATRIX_LAYOUT_ROWS, HIPBLASLT_MATRIX_LAYOUT_COLS})
            ASSERT_EQ(
                hipblasLtMatrixLayoutSetAttribute(groupedLayout, attr, &extent, sizeof(extent)),
                HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      groupedLayout, HIPBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulHeuristicResult_t control{};
        int                              controlCount = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, col, col, col, col, pref, 1, &control, &controlCount),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(controlCount, 0);

        hipblaslt_ext::Gemm gemm(
            handle, HIPBLAS_OP_N, HIPBLAS_OP_N, kType, kType, kType, kType, HIPBLAS_COMPUTE_32F);
        EXPECT_EQ(gemm.setProblem(desc, &alpha, a, row, b, col, &beta, c, groupedLayout, d, col),
                  HIPBLAS_STATUS_NOT_SUPPORTED);

        hipblaslt_ext::GroupedGemm grouped(
            handle, HIPBLAS_OP_N, HIPBLAS_OP_N, kType, kType, kType, kType, HIPBLAS_COMPUTE_32F);
        std::vector<hipblasLtMatmulDesc_t>   descs{desc, desc};
        std::vector<void*>                   alphas{&alpha, &alpha}, betas{&beta, &beta};
        std::vector<void*>                   as{a, a}, bs{b, b}, cs{c, c}, ds{d, d};
        std::vector<hipblasLtMatrixLayout_t> la{col, row}, lb{col, col}, lc{col, groupedLayout},
            ldl{col, col};
        EXPECT_EQ(grouped.setProblem(descs, alphas, as, la, bs, lb, betas, cs, lc, ds, ldl),
                  HIPBLAS_STATUS_NOT_SUPPORTED);

        size_t workspace = 0;
        EXPECT_EQ(
            hipblaslt_ext::matmulIsAlgoSupported(
                handle, desc, &alpha, row, col, &beta, groupedLayout, col, control.algo, workspace),
            HIPBLAS_STATUS_NOT_SUPPORTED);
        hipblasLtMatmulHeuristicResult_t supported      = control;
        int                              supportedCount = 0;
        EXPECT_EQ(hipblaslt_ext::isSolutionSupported(&supported,
                                                     handle,
                                                     desc,
                                                     &alpha,
                                                     row,
                                                     col,
                                                     &beta,
                                                     groupedLayout,
                                                     col,
                                                     nullptr,
                                                     &supportedCount),
                  HIPBLAS_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipblaslt_ext::matmulIsTuned(handle, desc, row, col, groupedLayout, col), -1);

        hipblasLtMatmulHeuristicResult_t result{};
        int                              returned = -1;
        EXPECT_NE(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, row, col, groupedLayout, col, pref, 1, &result, &returned),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_NE(hipblasLtMatmul(handle,
                                  desc,
                                  &alpha,
                                  a,
                                  row,
                                  b,
                                  col,
                                  &beta,
                                  c,
                                  groupedLayout,
                                  d,
                                  col,
                                  nullptr,
                                  nullptr,
                                  0,
                                  nullptr),
                  HIPBLAS_STATUS_SUCCESS);
    }

    struct WorkspaceConfig
    {
        hipDataType typeAB;
        hipDataType typeCD;
        bool        scaled; // device scalar A/B scale pointers
    };

    // Returns how many algos the C API rejects for an undersized workspace.
    int checkUndersizedWorkspace(const WorkspaceConfig& config)
    {
        constexpr int64_t m = 256, n = 256, k = 65536;

        const size_t elementAB = config.typeAB == HIP_R_16BF ? 2 : 1;
        const size_t elementCD = 2;

        hipblasLtHandle_t handle = nullptr;
        EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulDesc_t desc = nullptr;
        EXPECT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

        float* scale = nullptr;
        if(config.scaled)
        {
            EXPECT_EQ(hipMalloc(&scale, sizeof(float)), hipSuccess);
            const float one = 1.0f;
            EXPECT_EQ(hipMemcpy(scale, &one, sizeof(float), hipMemcpyHostToDevice), hipSuccess);
            hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale, sizeof(scale));
            hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale, sizeof(scale));
        }

        hipblasLtMatrixLayout_t layoutA = nullptr, layoutB = nullptr, layoutCD = nullptr;
        EXPECT_EQ(hipblasLtMatrixLayoutCreate(&layoutA, config.typeAB, k, m, k),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutCreate(&layoutB, config.typeAB, k, n, k),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutCreate(&layoutCD, config.typeCD, m, n, m),
                  HIPBLAS_STATUS_SUCCESS);

        void *a = nullptr, *b = nullptr, *d = nullptr, *workspaceBuffer = nullptr;
        EXPECT_EQ(hipMalloc(&a, k * m * elementAB), hipSuccess);
        EXPECT_EQ(hipMalloc(&b, k * n * elementAB), hipSuccess);
        EXPECT_EQ(hipMalloc(&d, m * n * elementCD), hipSuccess);
        constexpr size_t maxWorkspace = size_t(1) << 30;
        EXPECT_EQ(hipMalloc(&workspaceBuffer, maxWorkspace), hipSuccess);

        hipStream_t stream = nullptr;
        EXPECT_EQ(hipStreamCreate(&stream), hipSuccess);

        const float         alpha = 1.0f, beta = 0.0f;
        hipblaslt_ext::Gemm gemm(
            handle, desc, &alpha, a, layoutA, b, layoutB, &beta, d, layoutCD, d, layoutCD);
        hipblaslt_ext::GemmPreference pref;
        pref.setMaxWorkspaceBytes(maxWorkspace);
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        EXPECT_EQ(gemm.algoGetHeuristic(2000, pref, results), HIPBLAS_STATUS_SUCCESS);

        int rejected = 0;
        for(size_t i = 0; i < results.size(); i++)
        {
            auto&  algo     = results[i].algo;
            size_t required = 0;
            if(gemm.isAlgoSupported(algo, required) != HIPBLAS_STATUS_SUCCESS || required == 0)
                continue;

            // Use the C API's status without running the GEMM when it accepts the
            // short workspace. Discard the captured graph without launching it.
            const auto begin = hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed);
            EXPECT_EQ(begin, hipSuccess);
            if(begin != hipSuccess)
                break;

            const hipblasStatus_t reference = hipblasLtMatmul(handle,
                                                              desc,
                                                              &alpha,
                                                              a,
                                                              layoutA,
                                                              b,
                                                              layoutB,
                                                              &beta,
                                                              d,
                                                              layoutCD,
                                                              d,
                                                              layoutCD,
                                                              &algo,
                                                              workspaceBuffer,
                                                              required - 1,
                                                              stream);

            hipGraph_t graph = nullptr;
            const auto end   = hipStreamEndCapture(stream, &graph);
            EXPECT_EQ(end, hipSuccess);
            if(graph != nullptr)
                EXPECT_EQ(hipGraphDestroy(graph), hipSuccess);
            if(end != hipSuccess)
                break;

            if(reference == HIPBLAS_STATUS_INVALID_VALUE)
            {
                rejected++;
                gemm.setMaxWorkspaceBytes(required - 1);
                EXPECT_EQ(gemm.initialize(algo, workspaceBuffer, false, stream),
                          HIPBLAS_STATUS_INVALID_VALUE)
                    << "algo " << i << ": " << hipblaslt_ext::getSolutionNameFromAlgo(handle, algo);
            }

            gemm.setMaxWorkspaceBytes(required);
            EXPECT_EQ(gemm.initialize(algo, workspaceBuffer, false, stream), HIPBLAS_STATUS_SUCCESS)
                << "algo " << i << ": " << hipblaslt_ext::getSolutionNameFromAlgo(handle, algo);
        }

        static_cast<void>(hipStreamDestroy(stream));
        for(void* buffer : {a, b, d, workspaceBuffer, static_cast<void*>(scale)})
            static_cast<void>(hipFree(buffer));
        hipblasLtMatrixLayoutDestroy(layoutA);
        hipblasLtMatrixLayoutDestroy(layoutB);
        hipblasLtMatrixLayoutDestroy(layoutCD);
        hipblasLtMatmulDescDestroy(desc);
        hipblasLtDestroy(handle);
        return rejected;
    }

    // Wherever the C API rejects a workspace smaller than a solution requires, the ext API
    // must too. Stream-K solutions can accept a short workspace.
    TEST(AlgoWorkspace, smoke_GemmInitializeRejectsUndersizedWorkspace)
    {
        int rejected = 0;
        for(const WorkspaceConfig& config : {WorkspaceConfig{HIP_R_8F_E4M3, HIP_R_16BF, true},
                                             WorkspaceConfig{HIP_R_16BF, HIP_R_16BF, false}})
            rejected += checkUndersizedWorkspace(config);

        if(rejected == 0)
            GTEST_SKIP() << "no solution in the loaded library requires a fixed workspace";
    }

    constexpr hipblasLtMatmulMatrixScale_t kBlk32x32
        = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT;
    constexpr hipblasLtMatmulMatrixScale_t kBlk32x8
        = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
    constexpr hipblasLtMatmulMatrixScale_t kVec32 = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;

    // A handle and a device buffer for the extension API tests; both stay null without a device.
    class Block32x32ScaleMode : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int deviceCount = 0;
            if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
                return;
            hipblasLtHandle_t created = nullptr;
            ASSERT_EQ(hipblasLtCreate(&created), HIPBLAS_STATUS_SUCCESS);
            handle.reset(created);
            void* allocated = nullptr;
            ASSERT_EQ(hipMalloc(&allocated, 1 << 20), hipSuccess);
            buffer.reset(allocated);
        }

        bool hasDevice() const
        {
            return handle != nullptr;
        }

        // Inputs over the buffer for the problems of two GEMMs, with scale pointers if asked.
        hipblaslt_ext::GemmInputs makeInputs(bool withScales)
        {
            hipblaslt_ext::GemmInputs input;
            input.setA(buffer.get());
            input.setB(buffer.get());
            input.setC(buffer.get());
            input.setD(buffer.get());
            if(withScales)
            {
                input.setScaleA(buffer.get());
                input.setScaleB(buffer.get());
            }
            input.setAlpha(&alpha);
            input.setBeta(&beta);
            return input;
        }

        std::unique_ptr<void, decltype(&hipblasLtDestroy)> handle{nullptr, &hipblasLtDestroy};
        std::unique_ptr<void, decltype(&hipFree)>          buffer{nullptr, &hipFree};
        float                                              alpha = 1.0f;
        float                                              beta  = 0.0f;
    };

    // The A mode converts to the internal format and back, and the mode is refused on B,
    // where a refused set leaves the previous mode in place.
    TEST_F(Block32x32ScaleMode, smoke_DescRoundTripsOnAAndIsRefusedOnB)
    {
        hipblasLtMatmulDesc_t desc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<hipblasLtMatmulDescOpaque_t, decltype(&hipblasLtMatmulDescDestroy)>
            descOwner(desc, &hipblasLtMatmulDescDestroy);

        auto getMode = [&](hipblasLtMatmulDescAttributes_t attr) {
            hipblasLtMatmulMatrixScale_t mode    = HIPBLASLT_MATMUL_MATRIX_SCALE_END;
            size_t                       written = 0;
            EXPECT_EQ(hipblasLtMatmulDescGetAttribute(desc, attr, &mode, sizeof(mode), &written),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(written, sizeof(mode));
            return mode;
        };

        EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, kBlk32x32),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(getMode(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE), kBlk32x32);

        // A buffer or size smaller than the mode is refused, with the required size reported.
        hipblasLtMatmulMatrixScale_t mode    = HIPBLASLT_MATMUL_MATRIX_SCALE_END;
        size_t                       written = 0;
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(desc,
                                                  HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                                  &mode,
                                                  sizeof(mode) - 1,
                                                  &written),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(written, sizeof(mode));
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &kBlk32x32, sizeof(mode) - 1),
                  HIPBLAS_STATUS_INVALID_VALUE);

        EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, kBlk32x8),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(getMode(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE), kBlk32x8);
        EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, kBlk32x32),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(getMode(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE), kBlk32x8);

        // Another mode replaces it on A.
        EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, kVec32),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(getMode(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE), kVec32);
    }

    // The extension API takes the mode on A only.
    TEST_F(Block32x32ScaleMode, smoke_ExtEpilogueAcceptsOnlyA)
    {
        hipblaslt_ext::GemmEpilogue epilogue;
        epilogue.setScalingAType(kBlk32x32);
        EXPECT_EQ(epilogue.getScalingAType(), kBlk32x32);
        EXPECT_THROW(epilogue.setScalingBType(kBlk32x32), std::invalid_argument);
        epilogue.setScalingBType(kBlk32x8);
        EXPECT_EQ(epilogue.getScalingBType(), kBlk32x8);
    }

    // No grouped kernel exists for the 32x32 A scale, so the extension GroupedGemm refuses it
    // while the 32x8 pair stays accepted.
    TEST_F(Block32x32ScaleMode, smoke_ExtGroupedGemmRefusesIt)
    {
        if(!hasDevice())
            GTEST_SKIP() << "no HIP device";

        constexpr int64_t    size = 128;
        std::vector<int64_t> sizes{size, size}, batches{1, 1};
        const hipblaslt_ext::GemmInputs        input = makeInputs(/*withScales=*/true);
        std::vector<hipblaslt_ext::GemmInputs> inputs{input, input};

        auto setProblem = [&](hipblasLtMatmulMatrixScale_t scaleA) {
            hipblaslt_ext::GroupedGemm grouped(handle.get(),
                                               HIPBLAS_OP_T,
                                               HIPBLAS_OP_N,
                                               HIP_R_8F_E4M3,
                                               HIP_R_8F_E4M3,
                                               HIP_R_16BF,
                                               HIP_R_16BF,
                                               HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmEpilogue epilogue;
            epilogue.setScalingAType(scaleA);
            epilogue.setScalingBType(kBlk32x8);
            std::vector<hipblaslt_ext::GemmEpilogue> epilogues{epilogue, epilogue};
            return grouped.setProblem(sizes, sizes, sizes, batches, epilogues, inputs);
        };
        EXPECT_EQ(setProblem(kBlk32x32), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(setProblem(kBlk32x8), HIPBLAS_STATUS_SUCCESS);
    }

    // The matmul descriptor overload of the extension GroupedGemm refuses the 32x32 A scale too.
    TEST_F(Block32x32ScaleMode, smoke_ExtGroupedGemmDescriptorsRefuseIt)
    {
        if(!hasDevice())
            GTEST_SKIP() << "no HIP device";

        constexpr int64_t size = 128;
        auto setProblem = [&](hipblasLtMatmulMatrixScale_t scaleA) {
            hipblasLtMatmulDesc_t desc = nullptr;
            EXPECT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<hipblasLtMatmulDescOpaque_t,
                                  decltype(&hipblasLtMatmulDescDestroy)>
                descOwner(desc, &hipblasLtMatmulDescDestroy);
            const hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, scaleA),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, kBlk32x8),
                      HIPBLAS_STATUS_SUCCESS);

            hipblasLtMatrixLayout_t in = nullptr, out = nullptr;
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&in, HIP_R_8F_E4M3, size, size, size),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&out, HIP_R_16BF, size, size, size),
                      HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<hipblasLtMatrixLayoutOpaque_t,
                                  decltype(&hipblasLtMatrixLayoutDestroy)>
                inOwner(in, &hipblasLtMatrixLayoutDestroy),
                outOwner(out, &hipblasLtMatrixLayoutDestroy);

            std::vector<hipblasLtMatmulDesc_t>   descs{desc, desc};
            std::vector<void*>                   alphas{&alpha, &alpha}, betas{&beta, &beta};
            std::vector<void*>                   data{buffer.get(), buffer.get()};
            std::vector<hipblasLtMatrixLayout_t> inLayouts{in, in}, outLayouts{out, out};
            hipblaslt_ext::GroupedGemm           grouped(handle.get(),
                                               HIPBLAS_OP_T,
                                               HIPBLAS_OP_N,
                                               HIP_R_8F_E4M3,
                                               HIP_R_8F_E4M3,
                                               HIP_R_16BF,
                                               HIP_R_16BF,
                                               HIPBLAS_COMPUTE_32F);
            return grouped.setProblem(descs,
                                      alphas,
                                      data,
                                      inLayouts,
                                      data,
                                      inLayouts,
                                      betas,
                                      data,
                                      outLayouts,
                                      data,
                                      outLayouts);
        };
        EXPECT_EQ(setProblem(kBlk32x32), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(setProblem(kBlk32x8), HIPBLAS_STATUS_SUCCESS);
    }

    // The mode is refused on B whatever A holds, and the refused set leaves B as it was.
    TEST_F(Block32x32ScaleMode, smoke_BIsRefusedWhateverAHolds)
    {
        for(hipblasLtMatmulMatrixScale_t scaleA :
            {HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F, kBlk32x8, kBlk32x32})
        {
            SCOPED_TRACE(static_cast<int>(scaleA));
            hipblasLtMatmulDesc_t desc = nullptr;
            ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<hipblasLtMatmulDescOpaque_t,
                                  decltype(&hipblasLtMatmulDescDestroy)>
                descOwner(desc, &hipblasLtMatmulDescDestroy);
            ASSERT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, scaleA),
                      HIPBLAS_STATUS_SUCCESS);
            // A mode that was never set cannot be read back, so give B one first.
            ASSERT_EQ(setScaleMode(desc,
                                   HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                   HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, kBlk32x32),
                      HIPBLAS_STATUS_INVALID_VALUE);
            hipblasLtMatmulMatrixScale_t mode    = kBlk32x32;
            size_t                       written = 0;
            EXPECT_EQ(hipblasLtMatmulDescGetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode), &written),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(mode, HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
        }
    }

    // A GEMM with the 32x32 A scale. The defaults are a valid gfx950 TN E4M3 problem.
    struct Block32x32Problem
    {
        int64_t                      m = 128, n = 128, k = 128;
        hipDataType                  typeA  = HIP_R_8F_E4M3;
        hipDataType                  typeB  = HIP_R_8F_E4M3;
        hipDataType                  typeD  = HIP_R_16BF;
        hipblasOperation_t           opA    = HIPBLAS_OP_T;
        hipblasOperation_t           opB    = HIPBLAS_OP_N;
        hipblasLtMatmulMatrixScale_t scaleA = kBlk32x32;
        hipblasLtMatmulMatrixScale_t scaleB = kBlk32x8;
        // False leaves the B scale mode at its default.
        bool setScaleB = true;
        // A device pointer for the D scale and for the D amax, none if false.
        bool setScaleD = false;
        bool setAmaxD  = false;
        // A in HIPBLASLT_ORDER_COL16_4R16, the only layout the tuned solutions serve.
        bool swizzleA = false;

        // A swizzled-A problem at a tuned size. A count above zero does not tell a tuned solution
        // from the untuned fallback, so the asserts only show that swizzled A has kernels at all;
        // every negative assert is paired with this problem as a positive control.
        static Block32x32Problem tunedSwizzledA()
        {
            Block32x32Problem p;
            p.m        = 1152;
            p.n        = 32;
            p.k        = 5120;
            p.swizzleA = true;
            return p;
        }

        hipblasLtOrder_t orderA() const
        {
            return swizzleA ? HIPBLASLT_ORDER_COL16_4R16 : HIPBLASLT_ORDER_COL;
        }
    };

    // A GEMM with the given scale modes, through the heuristic and hipblasLtMatmul.
    class Block32x32Heuristic : public ::testing::Test
    {
    protected:
        struct Result
        {
            hipblasStatus_t heuristic = HIPBLAS_STATUS_NOT_INITIALIZED;
            int             count     = -1;
            hipblasStatus_t matmul    = HIPBLAS_STATUS_NOT_INITIALIZED;
        };

        // The extension Gemm: setProblem, then the heuristic if the problem was accepted.
        struct ExtResult
        {
            hipblasStatus_t setProblem = HIPBLAS_STATUS_NOT_INITIALIZED;
            hipblasStatus_t heuristic  = HIPBLAS_STATUS_NOT_INITIALIZED;
            int             count      = -1;
        };

        static constexpr size_t workspaceBytes = size_t(32) << 20;

        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no HIP device";
        }

        // Only gfx950 carries the 2D logic; elsewhere a valid problem has no algorithm to count.
        static bool isGfx950()
        {
            hipDeviceProp_t props;
            EXPECT_EQ(hipGetDeviceProperties(&props, 0), hipSuccess);
            return std::string(props.gcnArchName).find("gfx950") != std::string::npos;
        }

        // hipblasLtMatmul without an algo runs the heuristic first, so an invalid problem is
        // refused before any kernel runs. A valid pair is not launched: the buffers are blank.
        Result run(const Block32x32Problem& p, bool launch = true) const
        {
            Result            result;
            hipblasLtHandle_t handle = nullptr;
            EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<void, decltype(&hipblasLtDestroy)> handleOwner(
                handle, &hipblasLtDestroy);

            hipblasLtMatmulDesc_t desc = nullptr;
            EXPECT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<hipblasLtMatmulDescOpaque_t,
                                  decltype(&hipblasLtMatmulDescDestroy)>
                descOwner(desc, &hipblasLtMatmulDescDestroy);
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSA, &p.opA, sizeof(p.opA)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSB, &p.opB, sizeof(p.opB)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, p.scaleA),
                      HIPBLAS_STATUS_SUCCESS);
            if(p.setScaleB)
                EXPECT_EQ(setScaleMode(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, p.scaleB),
                          HIPBLAS_STATUS_SUCCESS);

            // The pointers are only read by a launch, which these problems never reach.
            void* const scalePointer = reinterpret_cast<void*>(size_t(0x1000));
            if(p.setScaleD)
                EXPECT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                          HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                                          &scalePointer,
                                                          sizeof(scalePointer)),
                          HIPBLAS_STATUS_SUCCESS);
            if(p.setAmaxD)
                EXPECT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                          HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                                                          &scalePointer,
                                                          sizeof(scalePointer)),
                          HIPBLAS_STATUS_SUCCESS);

            const bool                    transA = p.opA != HIPBLAS_OP_N;
            const bool                    transB = p.opB != HIPBLAS_OP_N;
            hipblasLtMatrixLayout_t       la = nullptr, lb = nullptr, lcd = nullptr;
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&la,
                                                  p.typeA,
                                                  transA ? p.k : p.m,
                                                  transA ? p.m : p.k,
                                                  transA ? p.k : p.m),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&lb,
                                                  p.typeB,
                                                  transB ? p.n : p.k,
                                                  transB ? p.k : p.n,
                                                  transB ? p.n : p.k),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&lcd, p.typeD, p.m, p.n, p.m),
                      HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<hipblasLtMatrixLayoutOpaque_t,
                                  decltype(&hipblasLtMatrixLayoutDestroy)>
                ownA(la, &hipblasLtMatrixLayoutDestroy), ownB(lb, &hipblasLtMatrixLayoutDestroy),
                ownCD(lcd, &hipblasLtMatrixLayoutDestroy);
            const int32_t orderA = p.orderA();
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          la, HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderA, sizeof(orderA)),
                      HIPBLAS_STATUS_SUCCESS);

            hipblasLtMatmulPreference_t pref = nullptr;
            EXPECT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<hipblasLtMatmulPreferenceOpaque_t,
                                  decltype(&hipblasLtMatmulPreferenceDestroy)>
                prefOwner(pref, &hipblasLtMatmulPreferenceDestroy);
            EXPECT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                          pref,
                          HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                          &workspaceBytes,
                          sizeof(workspaceBytes)),
                      HIPBLAS_STATUS_SUCCESS);

            hipblasLtMatmulHeuristicResult_t found{};
            result.heuristic = hipblasLtMatmulAlgoGetHeuristic(
                handle, desc, la, lb, lcd, lcd, pref, 1, &found, &result.count);
            if(!launch)
                return result;

            Buffer       buffer(bufferBytes(p));
            char* const  a     = buffer.data();
            char* const  b     = a + p.m * p.k;
            char* const  c     = b + p.n * p.k;
            const float  alpha = 1.f, beta = 0.f;
            result.matmul = hipblasLtMatmul(handle,
                                            desc,
                                            &alpha,
                                            a,
                                            la,
                                            b,
                                            lb,
                                            &beta,
                                            c,
                                            lcd,
                                            c + 2 * p.m * p.n,
                                            lcd,
                                            nullptr,
                                            nullptr,
                                            0,
                                            nullptr);
            return result;
        }

        Result run(hipblasLtMatmulMatrixScale_t scaleA,
                   hipblasLtMatmulMatrixScale_t scaleB,
                   bool                         launch = true) const
        {
            Block32x32Problem p;
            p.scaleA = scaleA;
            p.scaleB = scaleB;
            return run(p, launch);
        }

        ExtResult runExt(const Block32x32Problem& p) const
        {
            ExtResult         result;
            hipblasLtHandle_t handle = nullptr;
            EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            const std::unique_ptr<void, decltype(&hipblasLtDestroy)> handleOwner(
                handle, &hipblasLtDestroy);
            Buffer buffer(bufferBytes(p));

            hipblaslt_ext::Gemm gemm(handle,
                                     p.opA,
                                     p.opB,
                                     p.typeA,
                                     p.typeB,
                                     p.typeD,
                                     p.typeD,
                                     HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmEpilogue epilogue;
            epilogue.setScalingAType(p.scaleA);
            if(p.setScaleB)
                epilogue.setScalingBType(p.scaleB);
            hipblaslt_ext::GemmInputs inputs;
            inputs.setA(buffer.data());
            inputs.setB(buffer.data());
            inputs.setC(buffer.data());
            inputs.setD(buffer.data());
            inputs.setScaleA(buffer.data());
            inputs.setScaleB(buffer.data());
            float alpha = 1.0f, beta = 0.0f;
            inputs.setAlpha(&alpha);
            inputs.setBeta(&beta);
            result.setProblem = setExtProblem(gemm, p, epilogue, inputs);
            if(result.setProblem != HIPBLAS_STATUS_SUCCESS)
                return result;

            hipblaslt_ext::GemmPreference pref;
            pref.setMaxWorkspaceBytes(workspaceBytes);
            std::vector<hipblasLtMatmulHeuristicResult_t> found;
            result.heuristic = gemm.algoGetHeuristic(1, pref, found);
            result.count     = static_cast<int>(found.size());
            return result;
        }

    private:
        // The swizzled order is a problem type property, which only the overload with leading
        // dimensions takes; a swizzled operand ignores its leading dimension, so it equals K.
        static hipblasStatus_t setExtProblem(hipblaslt_ext::Gemm&         gemm,
                                             const Block32x32Problem&     p,
                                             hipblaslt_ext::GemmEpilogue& epilogue,
                                             hipblaslt_ext::GemmInputs&   inputs)
        {
            if(!p.swizzleA)
                return gemm.setProblem(p.m, p.n, p.k, 1, epilogue, inputs);
            hipblaslt_ext::GemmProblemType type(
                p.opA, p.opB, p.typeA, p.typeB, p.typeD, p.typeD, HIPBLAS_COMPUTE_32F);
            type.setOrderA(p.orderA());
            return gemm.setProblem(p.m,
                                   p.n,
                                   p.k,
                                   1,
                                   p.k,
                                   p.k,
                                   p.m,
                                   p.m,
                                   p.k * p.m,
                                   p.k * p.n,
                                   p.m * p.n,
                                   p.m * p.n,
                                   epilogue,
                                   inputs,
                                   type);
        }

        // Device memory for A, B, C, D and the scale tensors, all of them at most one byte
        // per element in A and B.
        class Buffer
        {
        public:
            explicit Buffer(size_t bytes)
            {
                EXPECT_EQ(hipMalloc(&m_data, bytes), hipSuccess);
            }
            ~Buffer()
            {
                (void)hipFree(m_data);
            }
            Buffer(const Buffer&)            = delete;
            Buffer& operator=(const Buffer&) = delete;
            char* data() const
            {
                return static_cast<char*>(m_data);
            }

        private:
            void* m_data = nullptr;
        };

        static size_t bufferBytes(const Block32x32Problem& p)
        {
            return size_t(p.m * p.k + p.n * p.k + 4 * p.m * p.n) + (size_t(1) << 20);
        }
    };

    // The 32x32 A mode is valid only with the 32x8 mode on B, on every device. hipblasLtMatmul
    // refuses another pair, also a B mode left at its default; the heuristic reports no algorithm
    // for it instead, and one for the valid pair only where the library has a kernel.
    TEST_F(Block32x32Heuristic, smoke_OnlyThe32x8BPairsWithIt)
    {
        for(hipblasLtMatmulMatrixScale_t scaleB : {kVec32,
                                                   HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F,
                                                   HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F})
        {
            SCOPED_TRACE(static_cast<int>(scaleB));
            const Result invalid = run(kBlk32x32, scaleB);
            EXPECT_EQ(invalid.heuristic, HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(invalid.count, 0);
            EXPECT_EQ(invalid.matmul, HIPBLAS_STATUS_INVALID_VALUE);
            Block32x32Problem p;
            p.scaleB = scaleB;
            EXPECT_EQ(runExt(p).setProblem, HIPBLAS_STATUS_INVALID_VALUE);
        }
        Block32x32Problem unset;
        unset.setScaleB        = false;
        const Result unsetB    = run(unset);
        EXPECT_EQ(unsetB.heuristic, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(unsetB.count, 0);
        EXPECT_EQ(unsetB.matmul, HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(runExt(unset).setProblem, HIPBLAS_STATUS_INVALID_VALUE);
        if(!isGfx950())
            GTEST_SKIP() << "the 32x32 A scale logic is gfx950 only";
        const Result valid = run(Block32x32Problem::tunedSwizzledA(), /*launch=*/false);
        EXPECT_EQ(valid.heuristic, HIPBLAS_STATUS_SUCCESS);
        EXPECT_GT(valid.count, 0);
    }

    // Every documented requirement of the 32x32 A scale that the library can see is refused
    // with an invalid value, not left to a missing solution: hipblasLtMatmul and the extension
    // setProblem return it, while the heuristic reports no algorithm.
    TEST_F(Block32x32Heuristic, smoke_UnmetRequirementsAreRefused)
    {
        const std::vector<std::pair<const char*, std::function<void(Block32x32Problem&)>>> cases{
            {"k is not a multiple of 32", [](Block32x32Problem& p) { p.k = 48; }},
            {"k is below 32", [](Block32x32Problem& p) { p.k = 16; }},
            {"k is one past a block", [](Block32x32Problem& p) { p.k = 33; }},
            {"opA is N", [](Block32x32Problem& p) { p.opA = HIPBLAS_OP_N; }},
            {"opB is T", [](Block32x32Problem& p) { p.opB = HIPBLAS_OP_T; }},
            {"A and B are E5M2",
             [](Block32x32Problem& p) { p.typeA = p.typeB = HIP_R_8F_E5M2; }},
            {"A is E4M3 and B is E5M2", [](Block32x32Problem& p) { p.typeB = HIP_R_8F_E5M2; }},
            {"A is E5M2 and B is E4M3", [](Block32x32Problem& p) { p.typeA = HIP_R_8F_E5M2; }},
            {"A and B are fp4",
             [](Block32x32Problem& p) { p.typeA = p.typeB = HIP_R_4F_E2M1; }},
            {"A and B are f16", [](Block32x32Problem& p) { p.typeA = p.typeB = HIP_R_16F; }},
        };
        for(const auto& [name, edit] : cases)
        {
            SCOPED_TRACE(name);
            Block32x32Problem p;
            edit(p);
            const Result result = run(p);
            EXPECT_EQ(result.heuristic, HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(result.count, 0);
            EXPECT_EQ(result.matmul, HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(runExt(p).setProblem, HIPBLAS_STATUS_INVALID_VALUE);
        }
    }

    // The 1020 solutions exist for a BF16 C and D only, while unswizzled 1001 also has FP16 and
    // FP32 ones. Another D type is valid for the library, so it is refused for want of a solution,
    // not as an invalid value: setProblem accepts it and the heuristic finds nothing.
    TEST_F(Block32x32Heuristic, smoke_OnlyBF16OutputHasSolutions)
    {
        if(!isGfx950())
            GTEST_SKIP() << "the 32x32 A scale logic is gfx950 only";
        const Block32x32Problem control = Block32x32Problem::tunedSwizzledA();
        EXPECT_GT(run(control, /*launch=*/false).count, 0);
        EXPECT_GT(runExt(control).count, 0);
        for(hipDataType typeD : {HIP_R_16F, HIP_R_32F})
        {
            SCOPED_TRACE(static_cast<int>(typeD));
            Block32x32Problem p = control;
            p.typeD             = typeD;
            const Result result = run(p);
            EXPECT_EQ(result.heuristic, HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(result.count, 0);
            EXPECT_EQ(result.matmul, HIPBLAS_STATUS_NOT_SUPPORTED);
            const ExtResult ext = runExt(p);
            EXPECT_EQ(ext.setProblem, HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(ext.count, 0);
        }
    }

    // The 1020 solutions take no D scale and no D amax, as the 1001 ones in the same logic
    // family do not.
    TEST_F(Block32x32Heuristic, smoke_ScaleDAndAmaxDHaveNoSolutions)
    {
        if(!isGfx950())
            GTEST_SKIP() << "the 32x32 A scale logic is gfx950 only";
        EXPECT_GT(run(Block32x32Problem::tunedSwizzledA(), /*launch=*/false).count, 0);
        for(bool amax : {false, true})
        {
            SCOPED_TRACE(amax);
            Block32x32Problem p = Block32x32Problem::tunedSwizzledA();
            p.setScaleD         = !amax;
            p.setAmaxD          = amax;
            const Result result = run(p);
            EXPECT_EQ(result.heuristic, HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(result.count, 0);
            EXPECT_EQ(result.matmul, HIPBLAS_STATUS_NOT_SUPPORTED);
        }
    }

    // M is free: it need not be a multiple of 32, so these problems pass validation. They are not
    // tuned sizes, so only the tuned problem is checked for a solution.
    TEST_F(Block32x32Heuristic, smoke_AnyMIsNotRefused)
    {
        for(auto [m, k] : {std::pair<int64_t, int64_t>{128, 128}, {33, 256}, {1, 256}})
        {
            SCOPED_TRACE(m);
            Block32x32Problem p;
            p.m = m;
            p.k = k;
            const Result result = run(p, /*launch=*/false);
            EXPECT_EQ(result.heuristic, HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(runExt(p).setProblem, HIPBLAS_STATUS_SUCCESS);
        }
        if(!isGfx950())
            GTEST_SKIP() << "the 32x32 A scale logic is gfx950 only";
        const Block32x32Problem tuned = Block32x32Problem::tunedSwizzledA();
        EXPECT_GT(run(tuned, /*launch=*/false).count, 0);
        EXPECT_GT(runExt(tuned).count, 0);
    }

#if defined(CODE_COVERAGE) && !defined(_WIN32)
    // useRocRoller is not exported from libhipblaslt, so this runs where the library objects
    // are linked into the test, the coverage build. The 32x32 A scale mode has no rocRoller
    // kernel, so it is never routed there, whatever the routing request.
    TEST(RocRollerRouting, smoke_Block32x32AScaleIsNeverRouted)
    {
        hipblasLtHandle_t handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<void, decltype(&hipblasLtDestroy)> handleOwner(handle,
                                                                             &hipblasLtDestroy);
        auto* const impl = reinterpret_cast<rocblaslt_handle>(handle);

        using Scale = RocblasltContractionProblem::ScalingFormat;
        auto problem = [](Scale scaleA, Scale scaleB) {
            RocblasltContractionProblem p;
            p.a_type     = HIP_R_8F_E4M3;
            p.b_type     = HIP_R_8F_E4M3;
            p.scaleAType = scaleA;
            p.scaleBType = scaleB;
            return p;
        };
        const int saved = impl->useRocRoller;
        // -1 is the default, which routes block scales; 1 routes every problem.
        for(int routing : {-1, 1})
        {
            SCOPED_TRACE(routing);
            impl->useRocRoller = routing;
            EXPECT_FALSE(useRocRoller(impl, problem(Scale::Block_32x32_UE8M0_EXT,
                                                    Scale::Block_32_UE8M0_32_8_EXT)));
            // The existing exclusion of fp8 with 32x8 scales on both sides.
            EXPECT_FALSE(useRocRoller(impl, problem(Scale::Block_32_UE8M0_32_8_EXT,
                                                    Scale::Block_32_UE8M0_32_8_EXT)));
            // Packed block scales are routed.
            EXPECT_TRUE(useRocRoller(impl, problem(Scale::Block_32_UE8M0, Scale::Block_32_UE8M0)));
        }
        impl->useRocRoller = saved;
    }
#endif

#ifndef HIPBLASLT_USE_ROCROLLER
    // The rocRoller-off walk lives in tensile_host.cpp. Host-unit tests compile
    // the header only, so they never mark those lines. This calls the public
    // heuristic, which is what the coverage build executes.
    TEST(RocRollerOffSelection, smoke_BlockScaledHeuristicEntersCheckedInWalk)
    {
        int device = 0;
        if(hipGetDevice(&device) != hipSuccess)
            GTEST_SKIP() << "no HIP device";
        hipDeviceProp_t props{};
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);

        hipblasLtHandle_t handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<void, decltype(&hipblasLtDestroy)> handleOwner(handle,
                                                                             &hipblasLtDestroy);

        const hipblasOperation_t opA  = HIPBLAS_OP_T;
        const hipblasOperation_t opB  = HIPBLAS_OP_N;
        const uint32_t           mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        hipblasLtMatmulDesc_t    desc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<hipblasLtMatmulDescOpaque_t, decltype(&hipblasLtMatmulDescDestroy)>
            descOwner(desc, &hipblasLtMatmulDescDestroy);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)),
                  HIPBLAS_STATUS_SUCCESS);

        constexpr int64_t       m = 128, n = 128, k = 128;
        hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lcd = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&la, HIP_R_8F_E4M3, k, m, k), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lb, HIP_R_8F_E4M3, k, n, k), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lcd, HIP_R_16F, m, n, m), HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<hipblasLtMatrixLayoutOpaque_t, decltype(&hipblasLtMatrixLayoutDestroy)>
            ownA(la, &hipblasLtMatrixLayoutDestroy);
        const std::unique_ptr<hipblasLtMatrixLayoutOpaque_t, decltype(&hipblasLtMatrixLayoutDestroy)>
            ownB(lb, &hipblasLtMatrixLayoutDestroy);
        const std::unique_ptr<hipblasLtMatrixLayoutOpaque_t, decltype(&hipblasLtMatrixLayoutDestroy)>
            ownCD(lcd, &hipblasLtMatrixLayoutDestroy);

        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        const std::unique_ptr<hipblasLtMatmulPreferenceOpaque_t,
                              decltype(&hipblasLtMatmulPreferenceDestroy)>
            prefOwner(pref, &hipblasLtMatmulPreferenceDestroy);
        constexpr size_t workspace = size_t(32) << 20;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &workspace,
                                                        sizeof(workspace)),
                  HIPBLAS_STATUS_SUCCESS);

        const float                      alpha = 1.f, beta = 0.f;
        hipblasLtMatmulHeuristicResult_t result{};
        int                              count = 0;
        // Bias is declined before the architecture gate, on every device.
        void* bias = nullptr;
        ASSERT_EQ(hipMalloc(&bias, sizeof(float) * static_cast<size_t>(m)), hipSuccess);
        const std::unique_ptr<void, decltype(&hipFree)> biasOwner(bias, &hipFree);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)),
                  HIPBLAS_STATUS_SUCCESS);
        // Rank rejects bias before the architecture gate, so a routed problem
        // comes back invalid. The Windows library stubs the ranker, gfx1250
        // and gfx1251 force rocRoller off, and HIPBLASLT_USE_ROCROLLER other than 1 does
        // the same: the ranker is not called, and the heuristic reports no
        // algorithm.
        const hipblasStatus_t biasStatus = hipblasLtMatmulAlgoGetHeuristic(
            handle, desc, la, lb, lcd, lcd, pref, 1, &result, &count);
        const char*       rocRollerEnv = std::getenv("HIPBLASLT_USE_ROCROLLER");
        const std::string arch(props.gcnArchName);
#ifdef _WIN32
        const bool routed = false;
#else
        const bool routed = arch.find("gfx1250") == std::string::npos
                            && arch.find("gfx1251") == std::string::npos
                            && !(rocRollerEnv != nullptr && rocRollerEnv[0] != '1');
#endif
        EXPECT_EQ(biasStatus,
                  routed ? HIPBLAS_STATUS_INVALID_VALUE : HIPBLAS_STATUS_SUCCESS);

        void* noBias = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &noBias, sizeof(noBias)),
                  HIPBLAS_STATUS_SUCCESS);
        // On gfx950 this walks the checked-in kernels. Elsewhere it returns
        // before that walk, because block-scaled rocRoller kernels are gfx950.
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, la, lb, lcd, lcd, pref, 1, &result, &count),
                  HIPBLAS_STATUS_SUCCESS);
    }
#endif
} // namespace
