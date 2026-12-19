// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// hipblaslt_ext::matmulIsTuned() through the installed libraries. The scope that
// collects how a query matched is opened in libhipblaslt, while the library that
// records an exact match runs in libtensilelite-host. A size listed in an
// Equality file must read as tuned when it is asked first (a cache miss), when it
// is asked again (a cache hit) and after an ordinary heuristic query of it. The
// heuristic and matmulIsTuned() do not share a cache entry, so the case of an
// entry filled with no scope open is checked by
// ExactLogicLibraryTest.CacheFilledWithoutAScopeKeepsHowItsQueryMatched.
//
// The sizes come from the gfx950 Equality files of Cijk_Ailk_Bljk_HHS_BH
// (gfx950/ for chip 0x75a0 and gfx950_id75a3/ for 0x75a3); no shipped size is
// tuned on every architecture. That a local kernel's exact match crosses the same
// boundary is checked by LocalKernelRegister.MatmulIsTuned.
//
// The suite name carries the "pre_checkin" token so the ctest presets in
// clients/tests/test_categories.yaml select it.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <string>

namespace
{
    /**
     * Whether the current device is a gfx950 chip with the Equality files these
     * sizes come from.
     *
     * Args:
     *     None.
     *
     * Returns:
     *     bool: True on chips 0x75a0 and 0x75a3.
     *
     * Raises:
     *     None.
     */
    bool onChipWithTheseTunedSizes()
    {
        int             device = 0;
        int             chipId = 0;
        hipDeviceProp_t props{};
        return hipGetDevice(&device) == hipSuccess
               && hipGetDeviceProperties(&props, device) == hipSuccess
               && std::string(props.gcnArchName).rfind("gfx950", 0) == 0
               && hipDeviceGetAttribute(&chipId, hipDeviceAttributePciChipId, device) == hipSuccess
               && (chipId == 0x75a0 || chipId == 0x75a3);
    }

    /**
     * An f16 NN GEMM with f32 compute, column major, packed.
     */
    class NnHalfGemm
    {
    public:
        /**
         * Create the descriptor and layouts of an m x n x k GEMM.
         *
         * Args:
         *     m: Rows of A and D.
         *     n: Columns of B and D.
         *     k: Columns of A and rows of B.
         *
         * Returns:
         *     None.
         *
         * Raises:
         *     None. Each creation is checked with EXPECT_EQ.
         */
        NnHalfGemm(int64_t m, int64_t n, int64_t k)
        {
            EXPECT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&a, HIP_R_16F, m, k, m), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&b, HIP_R_16F, k, n, k), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&c, HIP_R_16F, m, n, m), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&d, HIP_R_16F, m, n, m), HIPBLAS_STATUS_SUCCESS);
        }

        /**
         * Destroy the descriptor and layouts.
         *
         * Args:
         *     None.
         *
         * Returns:
         *     None.
         *
         * Raises:
         *     None.
         */
        ~NnHalfGemm()
        {
            hipblasLtMatrixLayoutDestroy(d);
            hipblasLtMatrixLayoutDestroy(c);
            hipblasLtMatrixLayoutDestroy(b);
            hipblasLtMatrixLayoutDestroy(a);
            hipblasLtMatmulDescDestroy(desc);
        }

        NnHalfGemm(NnHalfGemm const&)            = delete;
        NnHalfGemm& operator=(NnHalfGemm const&) = delete;

        /**
         * Ask matmulIsTuned() about this GEMM.
         *
         * Args:
         *     handle: An open hipBLASLt handle.
         *
         * Returns:
         *     int: 1 for tuned, 0 for untuned, -1 when the library cannot answer.
         *
         * Raises:
         *     None.
         */
        int isTuned(hipblasLtHandle_t handle) const
        {
            return hipblaslt_ext::matmulIsTuned(handle, desc, a, b, c, d);
        }

        /**
         * Run an ordinary heuristic query of this GEMM, which opens no match scope.
         *
         * Args:
         *     handle: An open hipBLASLt handle.
         *
         * Returns:
         *     int: Number of algos the heuristic returned.
         *
         * Raises:
         *     None. The calls are checked with EXPECT_EQ.
         */
        int heuristicQuery(hipblasLtHandle_t handle) const
        {
            hipblasLtMatmulPreference_t      pref = nullptr;
            hipblasLtMatmulHeuristicResult_t result[1]{};
            int                              count = 0;
            EXPECT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(
                hipblasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, d, pref, 1, result, &count),
                HIPBLAS_STATUS_SUCCESS);
            hipblasLtMatmulPreferenceDestroy(pref);
            return count;
        }

    private:
        hipblasLtMatmulDesc_t   desc = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
    };

    // No other test queries these sizes, so the first query of each is a cache miss.
    TEST(MatmulIsTuned_pre_checkin, EqualitySizeIsTunedColdAndAfterAHeuristicQuery)
    {
#ifndef HIPBLASLT_TEST_FULL_DEVICE_LIBRARY
        GTEST_SKIP() << "a filtered or custom device library may leave out these Equality files";
#endif
        if(!onChipWithTheseTunedSizes())
            GTEST_SKIP() << "the tuned sizes are listed for gfx950 chips 0x75a0 and 0x75a3 only";

        hipblasLtHandle_t handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        const NnHalfGemm cold(20, 4096, 1);
        EXPECT_EQ(cold.isTuned(handle), 1) << "a tuned size asked first";
        EXPECT_EQ(cold.isTuned(handle), 1) << "the same size again, from the cache";

        const NnHalfGemm warm(24, 4096, 1);
        EXPECT_EQ(warm.heuristicQuery(handle), 1);
        EXPECT_EQ(warm.isTuned(handle), 1) << "a tuned size after a heuristic query of it";

        const NnHalfGemm untuned(21, 4093, 7);
        EXPECT_EQ(untuned.isTuned(handle), 0) << "a size no Equality file lists";
        EXPECT_EQ(untuned.heuristicQuery(handle), 1);
        EXPECT_EQ(untuned.isTuned(handle), 0) << "the untuned size after a heuristic query";

        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
    }
} // namespace
