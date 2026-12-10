// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// getUidFromAlgo reports 0 for an algo whose index is not a shipped TensileLite
// solution: a negative index, an index the library does not have, and the JIT and
// local-kernel ranges, which are not in the UID map. getAlgosFromUid is the inverse:
// it is checked to return the algo each UID was read from, to keep the order of the
// UIDs asked for, and to report an unknown UID without dropping the others. That the
// UID of a shipped solution is the one TensileCreateLibrary stored is checked against the installed
// UID map by SolutionUidMapping_pre_checkin.GetUidFromAlgoMapsBackToItsIndex in
// row_uniformity_gtest.cpp. That a registered local kernel reports 0 is checked in
// local_kernel_register_test.cpp.
//
// The suite name carries the "pre_checkin" token so the ctest presets in
// clients/tests/test_categories.yaml select it.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <Tensile/LocalKernelIndex.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace
{
    bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    // An algo as a caller holding an opaque one could build it: only the index is read.
    hipblasLtMatmulAlgo_t algoWithIndex(int index)
    {
        hipblasLtMatmulAlgo_t algo{};
        std::memcpy(algo.data, &index, sizeof(index));
        return algo;
    }

    // getUidFromAlgo is 0 for each index; skips without a GPU.
    void expectZeroUidForIndices(std::initializer_list<int> indices)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";

        hipblasLtHandle_t handle;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        for(int index : indices)
        {
            hipblasLtMatmulAlgo_t algo = algoWithIndex(index);
            ASSERT_EQ(hipblaslt_ext::getIndexFromAlgo(algo), index);
            EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, algo), 0u) << "index " << index;
        }

        hipblasLtDestroy(handle);
    }

    // Not a TensileLite solution, so there is no UID to report.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoIsZeroForANegativeIndex)
    {
        expectZeroUidForIndices({-1});
    }

    // A caller holding an opaque algo can pass an index the library does not
    // have. The largest index below the JIT range is never shipped.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoIsZeroForAnUnknownIndex)
    {
        expectZeroUidForIndices({TensileLite::JitKernelIndexBase - 1});
    }

    // JIT kernels and registered local kernels are not in the UID map.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoIsZeroForJitAndLocalIndices)
    {
        expectZeroUidForIndices(
            {TensileLite::JitKernelIndexBase, TensileLite::LocalKernelIndexBase});
    }

    // A handle and the TensileLite algos of one data type, each with its UID.
    // The algos that report no UID (a non-TensileLite algo, or a JIT kernel) are left out.
    struct UidAlgos
    {
        hipblasLtHandle_t                             handle = nullptr;
        std::vector<hipblasLtMatmulHeuristicResult_t> algos;
        std::vector<uint64_t>                         uids;

        UidAlgos()                           = default;
        UidAlgos(const UidAlgos&)            = delete;
        UidAlgos& operator=(const UidAlgos&) = delete;

        ~UidAlgos()
        {
            if(handle)
                hipblasLtDestroy(handle);
        }
    };

    /**
     * Collect the algos that have a UID for a float32 GEMM.
     *
     * Args:
     *     out: Receives the handle, the algos and their UIDs.
     *
     * Returns:
     *     void. A failed assertion leaves out with no algos.
     *
     * Raises:
     *     None.
     */
    void collectUidAlgos(UidAlgos& out)
    {
        ASSERT_EQ(hipblasLtCreate(&out.handle), HIPBLAS_STATUS_SUCCESS);
        std::vector<hipblasLtMatmulHeuristicResult_t> all;
        ASSERT_EQ(hipblaslt_ext::getAllAlgos(out.handle,
                                             hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                             HIPBLAS_OP_N,
                                             HIPBLAS_OP_N,
                                             HIP_R_32F,
                                             HIP_R_32F,
                                             HIP_R_32F,
                                             HIP_R_32F,
                                             HIPBLAS_COMPUTE_32F,
                                             all),
                  HIPBLAS_STATUS_SUCCESS);
        for(auto& result : all)
        {
            const uint64_t uid = hipblaslt_ext::getUidFromAlgo(out.handle, result.algo);
            if(uid == 0)
                continue;
            out.algos.push_back(result);
            out.uids.push_back(uid);
        }
        ASSERT_FALSE(out.algos.empty()) << "No TensileLite algorithms available on this device";
    }

    // An algo found by its UID is the algo the UID was read from: the same
    // solution index, and the same UID again.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidReturnsTheSolutionOfEachUid)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        UidAlgos found;
        ASSERT_NO_FATAL_FAILURE(collectUidAlgos(found));

        // One UID at a time, and the first algos only: each call loads a lazy library.
        const size_t samples = std::min<size_t>(found.uids.size(), 16);
        for(size_t i = 0; i < samples; ++i)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> results;
            ASSERT_EQ(hipblaslt_ext::getAlgosFromUid(found.handle, {found.uids[i]}, results),
                      HIPBLAS_STATUS_SUCCESS)
                << "uid " << found.uids[i];
            ASSERT_EQ(results.size(), 1u) << "uid " << found.uids[i];
            EXPECT_EQ(hipblaslt_ext::getIndexFromAlgo(results[0].algo),
                      hipblaslt_ext::getIndexFromAlgo(found.algos[i].algo))
                << "uid " << found.uids[i];
            EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(found.handle, results[0].algo), found.uids[i]);
        }
    }

    // Several UIDs resolve in one call, in the order given, and a previous
    // content of the result vector is replaced.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidKeepsTheOrderAndClearsTheResults)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        UidAlgos found;
        ASSERT_NO_FATAL_FAILURE(collectUidAlgos(found));

        const size_t          count = std::min<size_t>(found.uids.size(), 8);
        std::vector<uint64_t> wanted(found.uids.begin(), found.uids.begin() + count);
        std::reverse(wanted.begin(), wanted.end());
        std::vector<hipblasLtMatmulHeuristicResult_t> results = found.algos;
        ASSERT_EQ(hipblaslt_ext::getAlgosFromUid(found.handle, wanted, results),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(results.size(), wanted.size());
        for(size_t i = 0; i < wanted.size(); ++i)
            EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(found.handle, results[i].algo), wanted[i])
                << "position " << i;
    }

    // An unknown UID has no result and makes the call fail, and it does not hide
    // the UIDs around it: zero, a value no generator draws, and a valid UID.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidReportsUnknownUidsAndKeepsTheOthers)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        UidAlgos found;
        ASSERT_NO_FATAL_FAILURE(collectUidAlgos(found));

        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(found.handle, {0}, results),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_TRUE(results.empty());

        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(found.handle, {UINT64_MAX}, results),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_TRUE(results.empty());

        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(
                      found.handle, {UINT64_MAX, found.uids.front(), 0}, results),
                  HIPBLAS_STATUS_INVALID_VALUE);
        ASSERT_EQ(results.size(), 1u);
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(found.handle, results[0].algo), found.uids.front());
    }

    // A UID listed twice is resolved twice: one result per UID asked for.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidReturnsARepeatedUidOncePerOccurrence)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        UidAlgos found;
        ASSERT_NO_FATAL_FAILURE(collectUidAlgos(found));

        const uint64_t                                uid = found.uids.front();
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        ASSERT_EQ(hipblaslt_ext::getAlgosFromUid(found.handle, {uid, uid}, results),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(results.size(), 2u);
        EXPECT_EQ(hipblaslt_ext::getIndexFromAlgo(results[0].algo),
                  hipblaslt_ext::getIndexFromAlgo(results[1].algo));
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(found.handle, results[1].algo), uid);
    }

    // A null handle is reported, not dereferenced.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidRejectsANullHandle)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> results(1);
        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(nullptr, {1}, results),
                  HIPBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_TRUE(results.empty());
    }

    // No UID asked for is a successful query with nothing to return.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidWithNoUidsReturnsNothing)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        hipblasLtHandle_t handle;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        std::vector<hipblasLtMatmulHeuristicResult_t> results(1);
        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(handle, {}, results), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(results.empty());

        hipblasLtDestroy(handle);
    }
} // namespace
