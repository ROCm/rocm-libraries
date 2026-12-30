// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The C and C++ heuristic query APIs clamp the effective workspace limit to UINT32_MAX at
// invocation time, because kernels address the workspace with 32-bit offsets.  The preference
// stores the raw user value without clamping (so that the emulation path, which uses 64-bit
// addressing, is not unnecessarily constrained).  Callers pass SIZE_MAX to mean "no limit",
// so a value above UINT32_MAX must not be an error.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <Tensile/SolutionLibrary.hpp>

#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

#include "../../../library/src/amd_detail/rocblaslt/src/include/get_all_search_type_for_test.hpp"

namespace
{
    // FP16 NN with a long K, so that split-K and Stream-K solutions, which need a
    // workspace, rank among the first results.
    constexpr int64_t     kM         = 256;
    constexpr int64_t     kN         = 256;
    constexpr int64_t     kK         = 16384;
    constexpr hipDataType kType      = HIP_R_16F;
    constexpr int         kRequested = 32;
    constexpr uint64_t    kGiB       = uint64_t{1} << 30;
    constexpr uint64_t    kUint32Max = std::numeric_limits<uint32_t>::max();
    // Covers any solution the heuristic picks for this problem, whose split-K partials are
    // capped at 128 MiB.
    constexpr size_t kWorkspace = size_t{128} << 20;

    // Solution index, required workspace and workspace limit of each result.
    std::vector<std::tuple<int, size_t, size_t>>
        summary(const std::vector<hipblasLtMatmulHeuristicResult_t>& results)
    {
        std::vector<std::tuple<int, size_t, size_t>> out;
        for(const auto& result : results)
            out.emplace_back(*reinterpret_cast<const int*>(result.algo.data),
                             result.workspaceSize,
                             result.algo.max_workspace_bytes);
        return out;
    }

    // The buffers hold no data: the tests check statuses and heuristic results only.
    class HeuristicWorkspaceLimit : public ::testing::Test
    {
    protected:
        hipblasLtHandle_t       handle  = nullptr;
        hipblasLtMatmulDesc_t   desc    = nullptr;
        hipblasLtMatrixLayout_t layoutA = nullptr;
        hipblasLtMatrixLayout_t layoutB = nullptr;
        hipblasLtMatrixLayout_t layoutD = nullptr;
        void*                   a       = nullptr;
        void*                   b       = nullptr;
        void*                   d       = nullptr;
        void*                   ws      = nullptr;
        float                   alpha   = 1.0f;
        float                   beta    = 0.0f;

        void SetUp() override
        {
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutA, kType, kM, kK, kM),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutB, kType, kK, kN, kK),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutD, kType, kM, kN, kM),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipMalloc(&a, kM * kK * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&b, kK * kN * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&d, kM * kN * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&ws, kWorkspace), hipSuccess);
        }

        void TearDown() override
        {
            for(void* buffer : {a, b, d, ws})
                static_cast<void>(hipFree(buffer));
            for(hipblasLtMatrixLayout_t layout : {layoutA, layoutB, layoutD})
                if(layout)
                    hipblasLtMatrixLayoutDestroy(layout);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            if(handle)
                hipblasLtDestroy(handle);
        }

        // `fill` is written over every byte of the results before the call.
        hipblasStatus_t cHeuristic(uint64_t                                       limit,
                                   std::vector<hipblasLtMatmulHeuristicResult_t>& out,
                                   int     requested = kRequested,
                                   uint8_t fill      = 0)
        {
            hipblasLtMatmulPreference_t pref   = nullptr;
            hipblasStatus_t             status = hipblasLtMatmulPreferenceCreate(&pref);
            if(status != HIPBLAS_STATUS_SUCCESS)
                return status;
            status = hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit));
            out.assign(requested, {});
            std::memset(out.data(), fill, out.size() * sizeof(out[0]));
            int count = 0;
            if(status == HIPBLAS_STATUS_SUCCESS)
                status = hipblasLtMatmulAlgoGetHeuristic(handle,
                                                         desc,
                                                         layoutA,
                                                         layoutB,
                                                         layoutD,
                                                         layoutD,
                                                         pref,
                                                         requested,
                                                         out.data(),
                                                         &count);
            out.resize(status == HIPBLAS_STATUS_SUCCESS ? count : 0);
            hipblasLtMatmulPreferenceDestroy(pref);
            return status;
        }

        hipblasStatus_t setLimit(uint64_t limit)
        {
            hipblasLtMatmulPreference_t pref   = nullptr;
            hipblasStatus_t             status = hipblasLtMatmulPreferenceCreate(&pref);
            if(status != HIPBLAS_STATUS_SUCCESS)
                return status;
            status = hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit));
            hipblasLtMatmulPreferenceDestroy(pref);
            return status;
        }

        hipblasStatus_t setProblem(hipblaslt_ext::Gemm& gemm)
        {
            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs   in;
            in.setA(a);
            in.setB(b);
            in.setC(d);
            in.setD(d);
            in.setAlpha(&alpha);
            in.setBeta(&beta);
            return gemm.setProblem(kM, kN, kK, 1, epilogue, in);
        }

        hipblasStatus_t cppHeuristic(uint64_t                                       limit,
                                     std::vector<hipblasLtMatmulHeuristicResult_t>& out,
                                     int requested = kRequested)
        {
            hipblaslt_ext::Gemm gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            hipblasStatus_t     status = setProblem(gemm);
            if(status != HIPBLAS_STATUS_SUCCESS)
                return status;
            hipblaslt_ext::GemmPreference pref;
            pref.setMaxWorkspaceBytes(limit);
            return gemm.algoGetHeuristic(requested, pref, out);
        }
    };

    TEST_F(HeuristicWorkspaceLimit, smoke_CppQueryKeepsLimitsFrom2GiBToUint32Max)
    {
        for(uint64_t limit : {2 * kGiB, 3 * kGiB, kUint32Max})
        {
            SCOPED_TRACE(limit);
            ASSERT_EQ(setLimit(limit), HIPBLAS_STATUS_SUCCESS);
            std::vector<hipblasLtMatmulHeuristicResult_t> c, cpp;
            if(cHeuristic(limit, c) != HIPBLAS_STATUS_SUCCESS || c.empty())
                GTEST_SKIP() << "No solution for this problem in the loaded library";
            ASSERT_EQ(cppHeuristic(limit, cpp), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(c.front().algo.max_workspace_bytes, limit);
            EXPECT_EQ(summary(cpp), summary(c));
        }
    }

    // Every entry point that takes a workspace size or limit treats a value above UINT32_MAX
    // as UINT32_MAX.
    TEST_F(HeuristicWorkspaceLimit, smoke_ClampsWorkspaceAboveUint32Max)
    {
        // Results at the cap are the reference. Solutions that fit the real buffer are run.
        std::vector<hipblasLtMatmulHeuristicResult_t> capped, fitting;
        if(cHeuristic(kUint32Max, capped) != HIPBLAS_STATUS_SUCCESS || capped.empty()
           || cHeuristic(kWorkspace, fitting) != HIPBLAS_STATUS_SUCCESS || fitting.empty())
            GTEST_SKIP() << "No solution for this problem in the loaded library";

        for(uint64_t limit : {4 * kGiB, std::numeric_limits<uint64_t>::max()})
        {
            SCOPED_TRACE(limit);
            std::vector<hipblasLtMatmulHeuristicResult_t> c, cpp;
            ASSERT_EQ(cHeuristic(limit, c), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(summary(c), summary(capped));
            ASSERT_EQ(cppHeuristic(limit, cpp), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(summary(cpp), summary(capped));

            // The algo's own workspace limit keeps the kernel inside the real buffer.
            EXPECT_EQ(hipblasLtMatmul(handle,
                                      desc,
                                      &alpha,
                                      a,
                                      layoutA,
                                      b,
                                      layoutB,
                                      &beta,
                                      d,
                                      layoutD,
                                      d,
                                      layoutD,
                                      &fitting.front().algo,
                                      ws,
                                      limit,
                                      nullptr),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

            hipblaslt_ext::Gemm gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     kType,
                                     kType,
                                     kType,
                                     kType,
                                     HIPBLAS_COMPUTE_32F);
            ASSERT_EQ(setProblem(gemm), HIPBLAS_STATUS_SUCCESS);
            gemm.setMaxWorkspaceBytes(limit);
            hipblasLtMatmulAlgo_t algo = fitting.front().algo;
            EXPECT_EQ(gemm.initialize(algo, ws), HIPBLAS_STATUS_SUCCESS);
        }
    }

    // Ranking a single algo does not call getAllSolutions. Asking for more algos
    // than the ranking returns does, through both top-up call sites, and the
    // search type is the no-ranking one. The hook is cleared before each query.
    TEST_F(HeuristicWorkspaceLimit, smoke_TopUpPassesNoRankingSearch)
    {
        constexpr int kNoCall = -1;
        constexpr int kNoRank
            = static_cast<int>(TensileLite::SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING);
        constexpr int kMany = 100000;

        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        rocblaslt_testing_reset_last_get_all_search_type_for_test();
        if(cHeuristic(kWorkspace, results, 1) != HIPBLAS_STATUS_SUCCESS || results.empty())
            GTEST_SKIP() << "No solution for this problem in the loaded library";
        EXPECT_EQ(rocblaslt_testing_last_get_all_search_type_for_test(), kNoCall)
            << "hipblasLtMatmulAlgoGetHeuristic called getAllSolutions while the ranking "
               "already filled the request";

        rocblaslt_testing_reset_last_get_all_search_type_for_test();
        ASSERT_EQ(cHeuristic(kWorkspace, results, kMany), HIPBLAS_STATUS_SUCCESS);
        ASSERT_LT(results.size(), static_cast<size_t>(kMany));
        EXPECT_EQ(rocblaslt_testing_last_get_all_search_type_for_test(), kNoRank)
            << "topUpWithSizeIndependentSolutions did not pass a no-ranking search";

        rocblaslt_testing_reset_last_get_all_search_type_for_test();
        ASSERT_EQ(cppHeuristic(kWorkspace, results, 1), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(results.size(), 1u);
        EXPECT_EQ(rocblaslt_testing_last_get_all_search_type_for_test(), kNoCall)
            << "rocblaslt_algo_get_heuristic_cpp called getAllSolutions while the ranking "
               "already filled the request";

        rocblaslt_testing_reset_last_get_all_search_type_for_test();
        ASSERT_EQ(cppHeuristic(kWorkspace, results, kMany), HIPBLAS_STATUS_SUCCESS);
        ASSERT_LT(results.size(), static_cast<size_t>(kMany));
        EXPECT_EQ(rocblaslt_testing_last_get_all_search_type_for_test(), kNoRank)
            << "rocblaslt_algo_get_heuristic_cpp top-up did not pass a no-ranking search";
    }

    // The top-up copies the algos getAllSolutions found into the caller's results
    // (heuristicResult_copy). Each copy keeps the UID of its own solution. The
    // results start as garbage, so a copy of data[] alone, which leaves bytes 8-15
    // as they were, fails.
    TEST_F(HeuristicWorkspaceLimit, smoke_TopUpKeepsTheUidOfEachSolution)
    {
        constexpr int     kMany    = 100000;
        constexpr uint8_t kGarbage = 0xA5;

        // The ranking alone fills a request for `ranked` results without
        // calling getAllSolutions, so results past it come from the top-up.
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        ASSERT_EQ(cHeuristic(kWorkspace, results, kMany, kGarbage), HIPBLAS_STATUS_SUCCESS);
        if(results.empty())
            GTEST_SKIP() << "No solution for this problem in the loaded library";
        auto toppedUp = [&](int requested) {
            std::vector<hipblasLtMatmulHeuristicResult_t> few;
            rocblaslt_testing_reset_last_get_all_search_type_for_test();
            EXPECT_EQ(cHeuristic(kWorkspace, few, requested), HIPBLAS_STATUS_SUCCESS);
            return rocblaslt_testing_last_get_all_search_type_for_test() != -1;
        };
        int ranked = 0, toppedAt = static_cast<int>(results.size());
        while(ranked + 1 < toppedAt)
        {
            const int middle                       = (ranked + toppedAt) / 2;
            (toppedUp(middle) ? toppedAt : ranked) = middle;
        }
        if(!toppedUp(toppedAt))
            GTEST_SKIP() << "the ranking returned every result, so nothing was topped up";

        int withUid = 0;
        for(size_t i = ranked; i < results.size(); i++)
        {
            const auto& algo = results[i].algo;
            SCOPED_TRACE(i);
            hipblasLtMatmulAlgo_t indexOnly{};
            std::memcpy(indexOnly.data, algo.data, 4);
            const uint64_t looked = hipblaslt_ext::getUidFromAlgo(handle, indexOnly);
            uint64_t       stored = 0;
            std::memcpy(&stored, algo.data + 8, sizeof(stored));
            if(looked == 0)
            {
                EXPECT_EQ(algo.data[4] & 0x02, 0) << "a solution without a UID stores one";
                continue;
            }
            ++withUid;
            EXPECT_EQ(algo.data[4] & 0x02, 0x02);
            EXPECT_EQ(stored, looked);
        }
        if(withUid == 0)
            GTEST_SKIP() << "no topped-up solution has a UID";
    }

    // A null preference fails before the library writes the count. The count the
    // caller passed in, left from an earlier call, must not copy any result over the
    // caller's array.
    TEST_F(HeuristicWorkspaceLimit, smoke_NullPreferenceLeavesTheCallersResults)
    {
        constexpr uint8_t                             kFill  = 0x5A;
        constexpr int                                 kStale = 3;
        std::vector<hipblasLtMatmulHeuristicResult_t> results(kRequested);
        std::memset(results.data(), kFill, results.size() * sizeof(results[0]));
        const std::vector<hipblasLtMatmulHeuristicResult_t> before = results;
        int                                                 count  = kStale;

        EXPECT_NE(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                  desc,
                                                  layoutA,
                                                  layoutB,
                                                  layoutD,
                                                  layoutD,
                                                  nullptr,
                                                  kRequested,
                                                  results.data(),
                                                  &count),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(count, kStale);
        EXPECT_EQ(std::memcmp(results.data(), before.data(), results.size() * sizeof(results[0])),
                  0);
    }
} // namespace
