// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The bench and profile logs of an extension-API GEMM name the solution that ran
// by its SolutionUID.

#include "scoped_env.hpp"
#include "solution_uid.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace
{
    using test_env::ScopedEnv;

    /// What the algo the GEMM runs stores in its UID bytes.
    enum class StoredUid
    {
        Kept, ///< The UID the heuristic stored.
        Dropped, ///< None: the present bit is clear and bytes 8-15 hold garbage.
        Foreign, ///< The UID of the heuristic's second solution.
    };

    /**
     * Write a UID into an algo's UID bytes and mark it present, or drop it.
     *
     * Args:
     *     algo: The algo to change.
     *     uid: The UID to store, or 0 to drop the stored one and fill bytes 8-15
     *         with 0xA5, as an algo from an earlier build can have them.
     *
     * Returns:
     *     void.
     *
     * Raises:
     *     None.
     */
    void storeUid(hipblasLtMatmulAlgo_t& algo, uint64_t uid)
    {
        constexpr uint8_t c_uidPresent = 0x2;
        if(uid == 0)
        {
            algo.data[4] &= uint8_t(~c_uidPresent);
            std::memset(algo.data + 8, 0xA5, 8);
            return;
        }
        algo.data[4] |= c_uidPresent;
        std::memcpy(algo.data + 8, &uid, sizeof(uid));
    }

    // Sets up one f16 GEMM and asks the heuristic for a solution. With `run`, also
    // runs the GEMM with it, its UID bytes changed as `stored` says. Sets `uid` to
    // that solution's SolutionUID and `index` to its index, and returns false when
    // a HIP or hipBLASLt call fails, or `stored` is Foreign and the heuristic has
    // no second solution with another UID.
    bool gemmSolutionUid(bool      run,
                         uint64_t& uid,
                         StoredUid stored = StoredUid::Kept,
                         int*      index  = nullptr)
    {
        constexpr int64_t m = 256, n = 256, k = 256;
        constexpr size_t  workspaceBytes = 32 * 1024 * 1024;

        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        void* a         = nullptr;
        void* b         = nullptr;
        void* c         = nullptr;
        void* workspace = nullptr;
        bool  ok = hipMalloc(&a, m * k * 2) == hipSuccess && hipMalloc(&b, k * n * 2) == hipSuccess
                  && hipMalloc(&c, m * n * 2) == hipSuccess
                  && hipMalloc(&workspace, workspaceBytes) == hipSuccess;
        if(ok)
        {
            float                       alpha = 1.f, beta = 0.f;
            hipblaslt_ext::Gemm         gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     HIP_R_16F,
                                     HIP_R_16F,
                                     HIP_R_16F,
                                     HIP_R_16F,
                                     HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs   inputs;
            inputs.setA(a);
            inputs.setB(b);
            inputs.setC(c);
            inputs.setD(c);
            inputs.setAlpha(&alpha);
            inputs.setBeta(&beta);
            gemm.setProblem(m, n, k, 1, epilogue, inputs);

            hipblaslt_ext::GemmPreference pref;
            pref.setMaxWorkspaceBytes(workspaceBytes);
            std::vector<hipblasLtMatmulHeuristicResult_t> results;
            const int requested = stored == StoredUid::Foreign ? 2 : 1;
            ok = gemm.algoGetHeuristic(requested, pref, results) == HIPBLAS_STATUS_SUCCESS
                 && int(results.size()) == requested;
            hipblasLtMatmulAlgo_t algo{};
            if(ok)
            {
                uid  = hipblaslt_ext::getUidFromAlgo(handle, results[0].algo);
                algo = results[0].algo;
                if(index)
                    *index = hipblaslt_ext::getIndexFromAlgo(algo);
                if(stored == StoredUid::Dropped)
                    storeUid(algo, 0);
                if(stored == StoredUid::Foreign)
                {
                    const uint64_t other = hipblaslt_ext::getUidFromAlgo(handle, results[1].algo);
                    ok                   = other != 0 && other != uid;
                    storeUid(algo, other);
                }
            }
            if(ok && run)
                ok = gemm.initialize(algo, workspace) == HIPBLAS_STATUS_SUCCESS
                     && gemm.run(nullptr) == HIPBLAS_STATUS_SUCCESS
                     && hipDeviceSynchronize() == hipSuccess;
        }

        static_cast<void>(hipFree(workspace));
        static_cast<void>(hipFree(c));
        static_cast<void>(hipFree(b));
        static_cast<void>(hipFree(a));
        hipblasLtDestroy(handle);
        return ok;
    }

    // Runs the GEMM with its UID bytes changed as `stored` says, then exits with 0
    // when its solution has a UID, 2 when it has none, and 1 on any failure.
    void runGemmAndExit(StoredUid stored = StoredUid::Kept)
    {
        uint64_t uid = 0;
        if(!gemmSolutionUid(true, uid, stored))
            std::exit(1);
        std::exit(uid != 0 ? 0 : 2);
    }

    // As gemmSolutionUid, through hipblasLtMatmulAlgoGetHeuristic and, with `run`,
    // hipblasLtMatmul. The extension API writes no extended profile line for a
    // single GEMM; the C API does.
    bool cApiGemmSolutionUid(bool run, uint64_t& uid)
    {
        constexpr int64_t  m = 256, n = 256, k = 256;
        constexpr uint64_t workspaceBytes = 32 * 1024 * 1024;

        hipblasLtHandle_t           handle    = nullptr;
        void*                       a         = nullptr;
        void*                       b         = nullptr;
        void*                       c         = nullptr;
        void*                       workspace = nullptr;
        hipblasLtMatmulDesc_t       matmul    = nullptr;
        hipblasLtMatrixLayout_t     la = nullptr, lb = nullptr, lc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        // The parent calls this too, so every return releases what was created.
        struct Release
        {
            std::function<void()> release;
            ~Release()
            {
                release();
            }
        } releaseAll{[&] {
            if(pref)
                static_cast<void>(hipblasLtMatmulPreferenceDestroy(pref));
            for(auto layout : {lc, lb, la})
                if(layout)
                    static_cast<void>(hipblasLtMatrixLayoutDestroy(layout));
            if(matmul)
                static_cast<void>(hipblasLtMatmulDescDestroy(matmul));
            for(void* buffer : {workspace, c, b, a})
                static_cast<void>(hipFree(buffer));
            if(handle)
                static_cast<void>(hipblasLtDestroy(handle));
        }};

        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        if(hipMalloc(&a, m * k * 2) != hipSuccess || hipMalloc(&b, k * n * 2) != hipSuccess
           || hipMalloc(&c, m * n * 2) != hipSuccess
           || hipMalloc(&workspace, workspaceBytes) != hipSuccess)
            return false;

        if(hipblasLtMatmulDescCreate(&matmul, HIPBLAS_COMPUTE_32F, HIP_R_32F)
               != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, m, k, m) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, k, n, k) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatrixLayoutCreate(&lc, HIP_R_16F, m, n, m) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatmulPreferenceSetAttribute(pref,
                                                    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &workspaceBytes,
                                                    sizeof(workspaceBytes))
                  != HIPBLAS_STATUS_SUCCESS)
            return false;

        hipblasLtMatmulHeuristicResult_t result{};
        int                              returned = 0;
        if(hipblasLtMatmulAlgoGetHeuristic(
               handle, matmul, la, lb, lc, lc, pref, 1, &result, &returned)
               != HIPBLAS_STATUS_SUCCESS
           || returned == 0)
            return false;

        float alpha = 1.f, beta = 0.f;
        if(run
           && (hipblasLtMatmul(handle,
                               matmul,
                               &alpha,
                               a,
                               la,
                               b,
                               lb,
                               &beta,
                               c,
                               lc,
                               c,
                               lc,
                               &result.algo,
                               workspace,
                               workspaceBytes,
                               nullptr)
                   != HIPBLAS_STATUS_SUCCESS
               || hipDeviceSynchronize() != hipSuccess))
            return false;
        uid = hipblaslt_ext::getUidFromAlgo(handle, result.algo);
        return true;
    }

    // As runGemmAndExit, through the C API.
    void runCApiGemmAndExit()
    {
        uint64_t uid = 0;
        if(!cApiGemmSolutionUid(true, uid))
            std::exit(1);
        std::exit(uid != 0 ? 0 : 2);
    }

    // The cases match the exact UID of the solution that runs, which the parent
    // finds from the same heuristic, so a log naming another solution fails.
    class SolutionUidLibraryLog_pre_checkin : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int devices = 0;
            if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
                GTEST_SKIP() << "no GPU";
            ASSERT_TRUE(gemmSolutionUid(false, m_uid)) << "the heuristic found no solution";
            if(m_uid == 0)
                GTEST_SKIP() << "the heuristic's solution has no SolutionUID, such as a JIT kernel";
            // The logger reads its environment once per process, so each case runs
            // in a newly started copy of this binary and matches the copy's stderr.
            GTEST_FLAG_SET(death_test_style, "threadsafe");
        }

        ScopedEnv m_level{"HIPBLASLT_LOG_LEVEL", nullptr};
        ScopedEnv m_file{"HIPBLASLT_LOG_FILE", nullptr};
        ScopedEnv m_tuningMode{"HIPBLASLT_TUNING_MODE", nullptr};
        ScopedEnv m_tuningCache{"HIPBLASLT_TUNING_CACHE_PATH", nullptr};
        ScopedEnv m_override{"HIPBLASLT_TUNING_OVERRIDE_FILE", nullptr};
        uint64_t  m_uid = 0;
    };

    TEST_F(SolutionUidLibraryLog_pre_checkin, BenchLineSelectsTheSolutionByUid)
    {
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32");
        EXPECT_EXIT(runGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "--algo_method uid --solution_uid "
                        + hipblaslt_client::format_solution_uid(m_uid) + " ");
    }

    // The log reads the UID the algo stores. With none stored it looks the UID up.
    TEST_F(SolutionUidLibraryLog_pre_checkin, BenchLineLooksUpTheUidOfAnAlgoThatStoresNone)
    {
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32");
        EXPECT_EXIT(runGemmAndExit(StoredUid::Dropped),
                    ::testing::ExitedWithCode(0),
                    "--algo_method uid --solution_uid "
                        + hipblaslt_client::format_solution_uid(m_uid) + " ");
    }

    // A stored UID that names another solution than the index that runs is not
    // logged, so the command names the index. A log that looked the UID up instead
    // of reading the stored one would select by the running solution's UID.
    TEST_F(SolutionUidLibraryLog_pre_checkin, BenchLineNamesTheIndexWhenTheStoredUidIsAnother)
    {
        uint64_t uid   = 0;
        int      index = -1;
        if(!gemmSolutionUid(false, uid, StoredUid::Foreign, &index))
            GTEST_SKIP() << "the heuristic has no second solution with another SolutionUID";
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32");
        EXPECT_EXIT(runGemmAndExit(StoredUid::Foreign),
                    ::testing::ExitedWithCode(0),
                    "--algo_method index --solution_index " + std::to_string(index) + " ");
    }

    TEST_F(SolutionUidLibraryLog_pre_checkin, ProfileLineHasTheSolutionUid)
    {
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "64");
        EXPECT_EXIT(runGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "solution_index: [0-9]+, solution_uid: "
                        + hipblaslt_client::format_solution_uid(m_uid) + ",");
    }

    TEST_F(SolutionUidLibraryLog_pre_checkin, ExtendedProfileLineHasTheSolutionUid)
    {
        uint64_t uid = 0;
        ASSERT_TRUE(cApiGemmSolutionUid(false, uid)) << "the heuristic found no solution";
        if(uid == 0)
            GTEST_SKIP() << "the C API heuristic's solution has no SolutionUID";
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "128");
        EXPECT_EXIT(runCApiGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "solution_index: [0-9]+, solution_uid: "
                        + hipblaslt_client::format_solution_uid(uid) + ", solution_Name: ");
    }
} // namespace
