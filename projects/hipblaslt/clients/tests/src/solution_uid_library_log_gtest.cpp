// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The bench and profile logs of an extension-API GEMM name the solution that ran
// by its SolutionUID.

#include "scoped_env.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace
{
    using test_env::ScopedEnv;

    // Sets up one f16 GEMM and asks the heuristic for a solution. With `run`, also
    // runs the GEMM with it. Sets `uid` to that solution's SolutionUID and returns
    // false when a HIP or hipBLASLt call fails.
    bool gemmSolutionUid(bool run, uint64_t& uid)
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
            ok = gemm.algoGetHeuristic(1, pref, results) == HIPBLAS_STATUS_SUCCESS
                 && !results.empty();
            if(ok && run)
                ok = gemm.initialize(results[0].algo, workspace) == HIPBLAS_STATUS_SUCCESS
                     && gemm.run(nullptr) == HIPBLAS_STATUS_SUCCESS
                     && hipDeviceSynchronize() == hipSuccess;
            if(ok)
                uid = hipblaslt_ext::getUidFromAlgo(handle, results[0].algo);
        }

        static_cast<void>(hipFree(workspace));
        static_cast<void>(hipFree(c));
        static_cast<void>(hipFree(b));
        static_cast<void>(hipFree(a));
        hipblasLtDestroy(handle);
        return ok;
    }

    // Runs the GEMM, then exits with 0 when its solution has a UID, 2 when it has
    // none, and 1 on any failure.
    void runGemmAndExit()
    {
        uint64_t uid = 0;
        if(!gemmSolutionUid(true, uid))
            std::exit(1);
        std::exit(uid != 0 ? 0 : 2);
    }

    // As runGemmAndExit, through hipblasLtMatmul. The extension API writes no
    // extended profile line for a single GEMM; the C API does.
    void runCApiGemmAndExit()
    {
        constexpr int64_t  m = 256, n = 256, k = 256;
        constexpr uint64_t workspaceBytes = 32 * 1024 * 1024;

        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            std::exit(1);

        void* a         = nullptr;
        void* b         = nullptr;
        void* c         = nullptr;
        void* workspace = nullptr;
        if(hipMalloc(&a, m * k * 2) != hipSuccess || hipMalloc(&b, k * n * 2) != hipSuccess
           || hipMalloc(&c, m * n * 2) != hipSuccess
           || hipMalloc(&workspace, workspaceBytes) != hipSuccess)
            std::exit(1);

        hipblasLtMatmulDesc_t       matmul = nullptr;
        hipblasLtMatrixLayout_t     la = nullptr, lb = nullptr, lc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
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
            std::exit(1);

        hipblasLtMatmulHeuristicResult_t result{};
        int                              returned = 0;
        if(hipblasLtMatmulAlgoGetHeuristic(
               handle, matmul, la, lb, lc, lc, pref, 1, &result, &returned)
               != HIPBLAS_STATUS_SUCCESS
           || returned == 0)
            std::exit(1);

        float alpha = 1.f, beta = 0.f;
        if(hipblasLtMatmul(handle,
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
           || hipDeviceSynchronize() != hipSuccess)
            std::exit(1);
        std::exit(hipblaslt_ext::getUidFromAlgo(handle, result.algo) != 0 ? 0 : 2);
    }

    class SolutionUidLibraryLog : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int devices = 0;
            if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
                GTEST_SKIP() << "no GPU";
            uint64_t uid = 0;
            ASSERT_TRUE(gemmSolutionUid(false, uid)) << "the heuristic found no solution";
            if(uid == 0)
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
    };

    TEST_F(SolutionUidLibraryLog, BenchLineSelectsTheSolutionByUid)
    {
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32");
        EXPECT_EXIT(runGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "--algo_method uid --solution_uid 0u[0-9A-Za-z]+ ");
    }

    TEST_F(SolutionUidLibraryLog, ProfileLineHasTheSolutionUid)
    {
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "64");
        EXPECT_EXIT(runGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "solution_index: [0-9]+, solution_uid: 0u[0-9A-Za-z]+,");
    }

    TEST_F(SolutionUidLibraryLog, ExtendedProfileLineHasTheSolutionUid)
    {
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "128");
        EXPECT_EXIT(runCApiGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "solution_index: [0-9]+, solution_uid: 0u[0-9A-Za-z]+, solution_Name: ");
    }
} // namespace
