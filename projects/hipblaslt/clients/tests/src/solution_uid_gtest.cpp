// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// getUidFromAlgo reports 0 for an algo whose index is not a shipped TensileLite
// solution: a negative index, an index the library does not have, and the JIT and
// local-kernel ranges, which are not in the UID map. getAlgosFromUid is the inverse:
// it is checked to return the algo each UID was read from, to keep the order of the
// UIDs asked for, to report an unknown UID without dropping the others, and to
// return, for the UID of a heuristic algo, an algo that is supported for that
// problem. The algos the heuristic, getAllAlgos, getAlgosFromIndex and
// getAlgosFromUid return store the UID their index names, and getUidFromAlgo
// looks up the UID of an algo that stores none, whatever bytes 8-15 hold. That the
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
#include <functional>
#include <initializer_list>
#include <vector>

namespace
{
    bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    /**
     * Whether this process can look UIDs up. A library built without lazy
     * loading has no UID map, and the clients cannot tell how it was built, so
     * an empty getAlgosFromUid call asks.
     *
     * Args:
     *     None.
     *
     * Returns:
     *     bool: True when getAlgosFromUid succeeds with no UIDs.
     *
     * Raises:
     *     None.
     */
    bool uidMapLoaded()
    {
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        const bool                                    loaded
            = hipblaslt_ext::getAlgosFromUid(handle, {}, results) == HIPBLAS_STATUS_SUCCESS;
        hipblasLtDestroy(handle);
        return loaded;
    }

    // An algo as a caller holding an opaque one could build it: only the index is read.
    hipblasLtMatmulAlgo_t algoWithIndex(int index)
    {
        hipblasLtMatmulAlgo_t algo{};
        std::memcpy(algo.data, &index, sizeof(index));
        return algo;
    }

    // Bit 1 of byte 4 says bytes 8-15 hold the algo's SolutionUID.
    constexpr uint8_t c_uidPresent = 0x2;

    /**
     * Whether the algo says it stores a SolutionUID.
     *
     * Args:
     *     algo: The algo to read.
     *
     * Returns:
     *     bool. True when bit 1 of byte 4 is set.
     *
     * Raises:
     *     None.
     */
    bool storesUid(const hipblasLtMatmulAlgo_t& algo)
    {
        return algo.data[4] & c_uidPresent;
    }

    /**
     * The value in the algo's UID bytes, whether or not it stores a UID.
     *
     * Args:
     *     algo: The algo to read.
     *
     * Returns:
     *     uint64_t. Bytes 8-15 of the algo.
     *
     * Raises:
     *     None.
     */
    uint64_t storedUid(const hipblasLtMatmulAlgo_t& algo)
    {
        uint64_t uid = 0;
        std::memcpy(&uid, algo.data + 8, sizeof(uid));
        return uid;
    }

    /**
     * The algo with its stored UID dropped and bytes 8-15 overwritten, as an
     * algo from an earlier build can have them.
     *
     * Args:
     *     algo: The algo to copy.
     *
     * Returns:
     *     hipblasLtMatmulAlgo_t. The copy, with bit 1 of byte 4 clear and the
     *     other bytes of algo unchanged.
     *
     * Raises:
     *     None.
     */
    hipblasLtMatmulAlgo_t withoutStoredUid(hipblasLtMatmulAlgo_t algo)
    {
        algo.data[4] &= uint8_t(~c_uidPresent);
        std::memset(algo.data + 8, 0xA5, 8);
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

    // A JIT kernel stores no UID, and no local kernel is registered in this process.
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
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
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

            EXPECT_TRUE(storesUid(results[0].algo)) << "uid " << found.uids[i];
            EXPECT_EQ(storedUid(results[0].algo), found.uids[i]);

            // The UID path builds the algo the index path builds, including
            // its workspace limit, which matmulIsAlgoSupported reads.
            std::vector<int> index{hipblaslt_ext::getIndexFromAlgo(found.algos[i].algo)};
            std::vector<hipblasLtMatmulHeuristicResult_t> byIndex;
            ASSERT_EQ(hipblaslt_ext::getAlgosFromIndex(found.handle, index, byIndex),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(byIndex.size(), 1u);
            EXPECT_EQ(std::memcmp(
                          results[0].algo.data, byIndex[0].algo.data, sizeof(results[0].algo.data)),
                      0)
                << "uid " << found.uids[i];
            EXPECT_EQ(results[0].algo.max_workspace_bytes, byIndex[0].algo.max_workspace_bytes);
            EXPECT_EQ(results[0].workspaceSize, byIndex[0].workspaceSize);
            EXPECT_EQ(results[0].wavesCount, byIndex[0].wavesCount);
            EXPECT_EQ(results[0].state, byIndex[0].state);
        }
    }

    // getAllAlgos stores in each algo the UID its index names, which is what
    // getUidFromAlgo looks up for an algo holding only that index.
    TEST(SolutionUid_pre_checkin, GetAllAlgosStoresTheUidOfEachIndex)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
        UidAlgos found;
        ASSERT_NO_FATAL_FAILURE(collectUidAlgos(found));

        // The first algos only: each lookup can load a lazy library.
        const size_t samples = std::min<size_t>(found.uids.size(), 16);
        for(size_t i = 0; i < samples; ++i)
        {
            auto&     algo  = found.algos[i].algo;
            const int index = hipblaslt_ext::getIndexFromAlgo(algo);
            EXPECT_TRUE(storesUid(algo)) << "index " << index;
            EXPECT_EQ(storedUid(algo), found.uids[i]) << "index " << index;
            EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(found.handle, algoWithIndex(index)),
                      found.uids[i])
                << "index " << index;
        }
    }

    // An algo that stores no UID, whatever bytes 8-15 hold, gets the UID of its
    // index, so an algo from an earlier build reports the solution it runs.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoLooksUpAnAlgoThatStoresNone)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
        UidAlgos found;
        ASSERT_NO_FATAL_FAILURE(collectUidAlgos(found));

        const hipblasLtMatmulAlgo_t algo = withoutStoredUid(found.algos.front().algo);
        ASSERT_FALSE(storesUid(algo));
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(found.handle, algo), found.uids.front());
    }

    // A stored UID is returned as stored: getUidFromAlgo does not look it up.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoReturnsTheStoredUid)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
        UidAlgos found;
        ASSERT_NO_FATAL_FAILURE(collectUidAlgos(found));

        hipblasLtMatmulAlgo_t algo  = found.algos.front().algo;
        const uint64_t        other = found.uids.front() ^ 1;
        std::memcpy(algo.data + 8, &other, sizeof(other));
        ASSERT_TRUE(storesUid(algo));
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(found.handle, algo), other);
    }

    // Several UIDs resolve in one call, in the order given, and a previous
    // content of the result vector is replaced.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidKeepsTheOrderAndClearsTheResults)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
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
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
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
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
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

    // With the UID map loaded, no UID asked for is a successful query with
    // nothing to return.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidWithNoUidsReturnsNothing)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
        hipblasLtHandle_t handle;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        std::vector<hipblasLtMatmulHeuristicResult_t> results(1);
        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(handle, {}, results), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(results.empty());

        hipblasLtDestroy(handle);
    }

    // Without a UID map no UID can be found, so every call, even one with no
    // UIDs, is not supported and returns no results.
    TEST(SolutionUid_pre_checkin, GetAlgosFromUidWithoutAUidMapIsNotSupported)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(uidMapLoaded())
            GTEST_SKIP() << "A SolutionUID map is loaded";
        hipblasLtHandle_t handle;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        std::vector<hipblasLtMatmulHeuristicResult_t> results(1);
        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(handle, {}, results),
                  HIPBLAS_STATUS_NOT_SUPPORTED);
        EXPECT_TRUE(results.empty());

        results.resize(1);
        EXPECT_EQ(hipblaslt_ext::getAlgosFromUid(handle, {UINT64_MAX}, results),
                  HIPBLAS_STATUS_NOT_SUPPORTED);
        EXPECT_TRUE(results.empty());

        hipblasLtDestroy(handle);
    }

    // A small float32 GEMM taken through the flow a caller that saves UIDs uses:
    // the heuristic's algo, its UID, the algo getAlgosFromUid returns for it, and
    // matmulIsAlgoSupported accepting that algo for the problem.
    TEST(SolutionUid_pre_checkin, AlgoFoundByUidIsSupportedForItsProblem)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!uidMapLoaded())
            GTEST_SKIP() << "No SolutionUID map loaded";
        constexpr int64_t m = 128, n = 128, k = 128;

        hipblasLtHandle_t           handle     = nullptr;
        hipblasLtMatmulDesc_t       matmulDesc = nullptr;
        hipblasLtMatrixLayout_t     layoutA = nullptr, layoutB = nullptr, layoutC = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        struct Release
        {
            std::function<void()> release;
            ~Release()
            {
                release();
            }
        } release{[&] {
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(layoutC)
                hipblasLtMatrixLayoutDestroy(layoutC);
            if(layoutB)
                hipblasLtMatrixLayoutDestroy(layoutB);
            if(layoutA)
                hipblasLtMatrixLayoutDestroy(layoutA);
            if(matmulDesc)
                hipblasLtMatmulDescDestroy(matmulDesc);
            if(handle)
                hipblasLtDestroy(handle);
        }};

        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutA, HIP_R_32F, m, k, m),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutB, HIP_R_32F, k, n, k),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutC, HIP_R_32F, m, n, m),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        uint64_t maxWorkspace = 32 * 1024 * 1024;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &maxWorkspace,
                                                        sizeof(maxWorkspace)),
                  HIPBLAS_STATUS_SUCCESS);

        constexpr int                                 requested = 8;
        std::vector<hipblasLtMatmulHeuristicResult_t> heuristic(requested);
        int                                           returned = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                  matmulDesc,
                                                  layoutA,
                                                  layoutB,
                                                  layoutC,
                                                  layoutC,
                                                  pref,
                                                  requested,
                                                  heuristic.data(),
                                                  &returned),
                  HIPBLAS_STATUS_SUCCESS);
        heuristic.resize(returned);
        auto withUid = std::find_if(heuristic.begin(), heuristic.end(), [&](auto& result) {
            return hipblaslt_ext::getUidFromAlgo(handle, result.algo) != 0;
        });
        if(withUid == heuristic.end())
            GTEST_SKIP() << "The heuristic returned no algo with a SolutionUID";
        const uint64_t uid = hipblaslt_ext::getUidFromAlgo(handle, withUid->algo);

        // The heuristic's algo stores the UID its index names.
        const int index = hipblaslt_ext::getIndexFromAlgo(withUid->algo);
        EXPECT_TRUE(storesUid(withUid->algo));
        EXPECT_EQ(storedUid(withUid->algo), uid);
        EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, algoWithIndex(index)), uid);

        std::vector<hipblasLtMatmulHeuristicResult_t> found;
        ASSERT_EQ(hipblaslt_ext::getAlgosFromUid(handle, {uid}, found), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(found.size(), 1u);

        const float alpha = 1.0f, beta = 0.0f;
        size_t      workspaceSize = 0;
        EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                       matmulDesc,
                                                       &alpha,
                                                       layoutA,
                                                       layoutB,
                                                       &beta,
                                                       layoutC,
                                                       layoutC,
                                                       found[0].algo,
                                                       workspaceSize),
                  HIPBLAS_STATUS_SUCCESS)
            << "uid " << uid;

        // The library runs an algo by its index, so one that stores no UID is
        // supported all the same.
        hipblasLtMatmulAlgo_t noUid = withoutStoredUid(withUid->algo);
        workspaceSize               = 0;
        EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                       matmulDesc,
                                                       &alpha,
                                                       layoutA,
                                                       layoutB,
                                                       &beta,
                                                       layoutC,
                                                       layoutC,
                                                       noUid,
                                                       workspaceSize),
                  HIPBLAS_STATUS_SUCCESS)
            << "index " << index;
    }
} // namespace
