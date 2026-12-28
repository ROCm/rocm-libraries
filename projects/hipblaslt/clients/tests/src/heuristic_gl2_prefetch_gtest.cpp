// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Kernels built with PrefetchGL2SAddr hold each lane's prefetch offset in a signed 32-bit
// register, so an offset of 2^31 bytes or more reaches a wrong address and can page-fault. The
// heuristic must not return such a kernel for a problem whose offsets get that large.
//
// These tests only query the heuristic. The matrix layouts are never backed by memory, so the
// problem needs no device allocation. They need a gfx1250 device. The logic library the
// heuristic searches depends on the device's compute-unit count.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cstdint>
#include <regex>
#include <string>
#include <vector>

namespace
{
    // Problem shape: TN bf16 with lda = ldb = K. A and B are stored K-first, so the rows a
    // cluster prefetches are K elements apart.
    constexpr int64_t  kM           = 944;
    constexpr int64_t  kN           = 2288;
    constexpr size_t   kWorkspace   = size_t{80} << 20;
    constexpr int      kRequested   = 512;
    constexpr uint64_t kOffsetLimit = uint64_t{1} << 31;

    // At the small K every kernel's offsets fit. At the large K, a kernel that prefetches 1152
    // rows of B reaches 2,358,500,542 bytes.
    constexpr int64_t kSmallK = 65536;
    constexpr int64_t kLargeK = 1024544;

    // Destroys whatever was created, on every exit from a test.
    struct Problem
    {
        hipblasLtMatmulDesc_t       desc = nullptr;
        hipblasLtMatrixLayout_t     a    = nullptr;
        hipblasLtMatrixLayout_t     b    = nullptr;
        hipblasLtMatrixLayout_t     d    = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;

        ~Problem()
        {
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            for(hipblasLtMatrixLayout_t layout : {a, b, d})
                if(layout)
                    hipblasLtMatrixLayoutDestroy(layout);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
        }
    };

    bool usesPrefetchGL2SAddr(std::string const& name)
    {
        return name.find("_PGLSA1") != std::string::npos;
    }

    // Largest prefetch offset in bytes, from the MT<m>x<n>x<depthU> and CD<m>_<n> tokens of the
    // kernel name: the last row the cluster prefetches, plus the last of DepthU elements in it.
    // Returns 0 for a name without an MT token. A name without a CD token has no cluster.
    uint64_t maxOffsetBytes(std::string const& name, int64_t k)
    {
        static const std::regex tile("_MT([0-9]+)x([0-9]+)x([0-9]+)_");
        static const std::regex cluster("_CD([0-9]+)_([0-9]+)_");
        std::smatch             mt, cd;
        if(!std::regex_search(name, mt, tile))
            return 0;
        const bool    hasCluster = std::regex_search(name, cd, cluster);
        const int64_t rowsA      = std::stoll(mt[1]) * (hasCluster ? std::stoll(cd[1]) : 1);
        const int64_t rowsB      = std::stoll(mt[2]) * (hasCluster ? std::stoll(cd[2]) : 1);
        const int64_t lastRow    = std::max(std::min(rowsA, kM), std::min(rowsB, kN)) - 1;
        return static_cast<uint64_t>(lastRow * k + std::stoll(mt[3]) - 1) * sizeof(uint16_t);
    }

    class HeuristicGL2Prefetch : public ::testing::Test
    {
    protected:
        hipblasLtHandle_t handle = nullptr;

        void SetUp() override
        {
            int             device = 0;
            hipDeviceProp_t prop{};
            if(hipGetDevice(&device) != hipSuccess
               || hipGetDeviceProperties(&prop, device) != hipSuccess)
                GTEST_SKIP() << "No GPU";
            if(std::string(prop.gcnArchName).rfind("gfx1250", 0) != 0)
                GTEST_SKIP() << "Needs gfx1250, found " << prop.gcnArchName;
            // The compute-unit count picks the logic library the heuristic searches, so a passing
            // run records which one it covered.
            RecordProperty("compute_units", prop.multiProcessorCount);
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(handle)
                hipblasLtDestroy(handle);
        }

        // Kernel names of the algos the heuristic returns, best first.
        void query(int64_t k, std::vector<std::string>& names)
        {
            constexpr hipDataType type = HIP_R_16BF;
            Problem               p;
            ASSERT_EQ(hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            const hipblasOperation_t transA = HIPBLAS_OP_T;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&p.a, type, k, kM, k), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&p.b, type, k, kN, k), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&p.d, type, kM, kN, kM), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&p.pref), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(
                hipblasLtMatmulPreferenceSetAttribute(p.pref,
                                                      HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &kWorkspace,
                                                      sizeof(kWorkspace)),
                HIPBLAS_STATUS_SUCCESS);

            std::vector<hipblasLtMatmulHeuristicResult_t> results(kRequested);
            int                                           count = 0;
            ASSERT_EQ(
                hipblasLtMatmulAlgoGetHeuristic(
                    handle, p.desc, p.a, p.b, p.d, p.d, p.pref, kRequested, results.data(), &count),
                HIPBLAS_STATUS_SUCCESS);
            ASSERT_GT(count, 0) << "No algorithm for K = " << k;
            for(int i = 0; i < count; ++i)
                names.push_back(hipblaslt_ext::getKernelNameFromAlgo(handle, results[i].algo));
        }
    };

    TEST_F(HeuristicGL2Prefetch, smoke_Bf16TnOffsetFitsSigned32Bits)
    {
        // Only a library with a kernel that would overflow at the large K can show the check.
        std::vector<std::string> small;
        ASSERT_NO_FATAL_FAILURE(query(kSmallK, small));
        if(std::none_of(small.begin(), small.end(), [](std::string const& name) {
               return usesPrefetchGL2SAddr(name) && maxOffsetBytes(name, kLargeK) >= kOffsetLimit;
           }))
            GTEST_SKIP() << "No PrefetchGL2SAddr kernel here overflows at K = " << kLargeK;

        std::vector<std::string> large;
        ASSERT_NO_FATAL_FAILURE(query(kLargeK, large));
        for(std::string const& name : large)
            if(usesPrefetchGL2SAddr(name))
                EXPECT_LT(maxOffsetBytes(name, kLargeK), kOffsetLimit) << name;
    }

} // namespace
