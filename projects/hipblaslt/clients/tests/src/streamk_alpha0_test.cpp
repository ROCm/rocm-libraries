// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// alpha == 0 with a NaN-filled workspace must leave D == beta * C, for every
// heuristic candidate. Aimed at the static StreamK parallel reduction, where
// every part of a split tile has its own workspace slot that the PostGSU
// kernel sums: a slot left unwritten keeps the NaN, and NaN * 0 is NaN.
//
// The StreamK launch summary (TENSILE_DB 0x200000) tells which launches took
// the parallel reduction on a static grid; with none the test skips.
//
// This is a hipBLASLt gtest because the TensileLite client allocates the
// workspace once and never fills it (client/src/DataInitialization.cpp), so a
// client config cannot put NaN in the workspace. Here the test owns it.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include "streamk_test_util.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Re-reads TENSILE_DB inside libhipblaslt.so; see streamk5_test.cpp.
extern "C" void hipblaslt_debug_reload();

namespace
{
    constexpr int kMaxCandidates = 32;

    // A null value unsets the variable.
    void setEnv(const char* name, const char* value)
    {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if(value)
            setenv(name, value, 1);
        else
            unsetenv(name);
#endif
    }

    // Small integers are exact in bf16, so truncating their f32 bits is exact.
    uint16_t toBf16(float f)
    {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        return static_cast<uint16_t>(u >> 16);
    }

    float fromBf16(uint16_t b)
    {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float          f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    // Whether a captured launch summary shows the parallel reduction with split
    // tiles on a static grid (StaticGrid, or the static sub-path of Hybrid).
    bool isStaticParallel(std::string summary)
    {
        summary.erase(std::remove(summary.begin(), summary.end(), ' '), summary.end());
        return summary.find("EffectiveWorkAssignment=StaticGrid") != std::string::npos
               && summary.find("\nreduction=parallel") != std::string::npos
               && summary.find("\ndpOnly=no") != std::string::npos
               && summary.find("\npartials=yes") != std::string::npos;
    }

    // bf16 NT GEMM with f32 compute, alpha 0 and beta 2.
    void runAlphaZeroNaNWorkspace(int64_t m, int64_t n, int64_t k, int64_t batch)
    {
        const std::string label = std::to_string(m) + "x" + std::to_string(n) + "x"
                                  + std::to_string(k) + " batch " + std::to_string(batch);

        streamk_test::Resources r;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);
        // C and D share one layout; batches are packed back to back.
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layA, HIP_R_16BF, m, k, m),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layB, HIP_R_16BF, n, k, n),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layD, HIP_R_16BF, m, n, m),
                  HIPBLAS_STATUS_SUCCESS);
        const int32_t                 count      = static_cast<int32_t>(batch);
        const int64_t                 strides[3] = {m * k, n * k, m * n};
        const hipblasLtMatrixLayout_t lays[3]    = {r.layA, r.layB, r.layD};
        for(int i = 0; i < 3; i++)
        {
            hipblasLtMatrixLayoutSetAttribute(
                lays[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count));
            hipblasLtMatrixLayoutSetAttribute(lays[i],
                                              HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                              &strides[i],
                                              sizeof(int64_t));
        }

        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opN = HIPBLAS_OP_N, opT = HIPBLAS_OP_T;
        const int32_t            schedOff = HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF;
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        hipblasLtMatmulDescSetAttribute(r.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT));
        hipblasLtMatmulDescSetAttribute(
            r.desc, HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT, &schedOff, sizeof(schedOff));

        const uint64_t wsBudget = streamk_test::kWsBudgetBytes;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&r.pref), HIPBLAS_STATUS_SUCCESS);
        hipblasLtMatmulPreferenceSetAttribute(
            r.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBudget, sizeof(wsBudget));

        std::vector<hipblasLtMatmulHeuristicResult_t> results(kMaxCandidates);
        int                                           returned = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(r.handle,
                                                  r.desc,
                                                  r.layA,
                                                  r.layB,
                                                  r.layD,
                                                  r.layD,
                                                  r.pref,
                                                  kMaxCandidates,
                                                  results.data(),
                                                  &returned),
                  HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "No solution for " << label;

        const size_t          elemsC = m * n * batch, bytesC = elemsC * sizeof(uint16_t);
        std::vector<uint16_t> hC(elemsC), hD(elemsC);
        for(size_t i = 0; i < elemsC; i++)
            hC[i] = toBf16(static_cast<float>(static_cast<int>(i % 7) - 3));
        size_t wsBytes = 0;
        for(int i = 0; i < returned; i++)
            wsBytes = std::max(wsBytes, results[i].workspaceSize);

        void *dC = nullptr, *dD = nullptr, *dWs = nullptr;
        ASSERT_EQ(hipMalloc(&r.dA, m * k * batch * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&r.dB, n * k * batch * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytesC), hipSuccess);
        r.dD.push_back(dC);
        ASSERT_EQ(hipMalloc(&dD, bytesC), hipSuccess);
        r.dD.push_back(dD);
        ASSERT_EQ(hipMalloc(&dWs, std::max<size_t>(wsBytes, 1)), hipSuccess);
        r.dWs.push_back(dWs);
        // A and B only need to be finite: 0x3f3f is about 0.75.
        ASSERT_EQ(hipMemset(r.dA, 0x3f, m * k * batch * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMemset(r.dB, 0x3f, n * k * batch * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMemcpy(dC, hC.data(), bytesC, hipMemcpyHostToDevice), hipSuccess);

        // Turn on the launch summary and capture std::cerr, restoring both on return.
        const char*        priorDb = std::getenv("TENSILE_DB");
        const std::string  savedDb = priorDb ? priorDb : "";
        const bool         hadDb   = priorDb != nullptr;
        std::ostringstream captured;
        std::streambuf*    savedCerr = std::cerr.rdbuf(captured.rdbuf());
        setEnv("TENSILE_DB", "0x200000");
        hipblaslt_debug_reload();

        int         staticParallel = 0;
        const float alpha = 0.f, beta = 2.f;
        for(int i = 0; i < returned; i++)
        {
            // 0xff bytes are a NaN in every float format the workspace can hold.
            EXPECT_EQ(hipMemset(dWs, 0xff, wsBytes), hipSuccess);
            EXPECT_EQ(hipMemset(dD, 0, bytesC), hipSuccess);
            captured.str("");
            EXPECT_EQ(hipblasLtMatmul(r.handle,
                                      r.desc,
                                      &alpha,
                                      r.dA,
                                      r.layA,
                                      r.dB,
                                      r.layB,
                                      &beta,
                                      dC,
                                      r.layD,
                                      dD,
                                      r.layD,
                                      &results[i].algo,
                                      dWs,
                                      results[i].workspaceSize,
                                      nullptr),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            staticParallel += isStaticParallel(captured.str());

            EXPECT_EQ(hipMemcpy(hD.data(), dD, bytesC, hipMemcpyDeviceToHost), hipSuccess);
            size_t mismatches = 0, first = 0;
            for(size_t e = 0; e < elemsC; e++)
                if(hD[e] != toBf16(beta * fromBf16(hC[e])) && mismatches++ == 0)
                    first = e;
            EXPECT_EQ(mismatches, 0u)
                << label << " candidate " << i << " ("
                << hipblaslt_ext::getKernelNameFromAlgo(r.handle, results[i].algo)
                << "): D != beta*C at " << mismatches << " of " << elemsC << " elements (first "
                << first << ": got " << fromBf16(hD[first]) << ", want "
                << beta * fromBf16(hC[first]) << ")";
        }

        setEnv("TENSILE_DB", hadDb ? savedDb.c_str() : nullptr);
        hipblaslt_debug_reload();
        std::cerr.rdbuf(savedCerr);

        std::cout << "[ INFO     ] " << label << ": " << returned << " candidates, "
                  << staticParallel << " static parallel launches" << std::endl;
        if(staticParallel == 0 && !::testing::Test::HasFailure())
            GTEST_SKIP() << "No candidate launched static StreamK with the parallel reduction, so "
                            "the alpha == 0 parallel path went untested ("
                         << label << ")";
    }

    // Edge tiles in M and N, three batches and a K tail.
    TEST(StreamKParallelAlphaZero_pre_checkin, NaNWorkspaceEdgeBatchTail)
    {
        if(!streamk_test::gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        runAlphaZeroNaNWorkspace(1000, 760, 12328, 3);
    }

    // Few tiles with a long K: many parts per tile.
    TEST(StreamKParallelAlphaZero_pre_checkin, NaNWorkspaceFewTilesLongK)
    {
        if(!streamk_test::gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        runAlphaZeroNaNWorkspace(512, 512, 32768, 1);
    }
} // namespace
