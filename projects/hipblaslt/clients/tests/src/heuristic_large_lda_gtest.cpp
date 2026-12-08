// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The heuristic must return at least one algorithm for an NN fp16 GEMM whose leading
// dimension is 2^26 or more. Buffer loads address A with a 32-bit byte offset, so a kernel is
// usable for this problem only if lda * DepthU * sizeof(T) stays below 2^32. For fp16 that
// limits the candidates to DepthU <= 16 at these leading dimensions.
//
// These tests only query the heuristic. The matrix layouts are never backed by memory, so the
// problem needs no device allocation. They need a gfx950 device. The logic library the
// heuristic searches depends on the device's compute-unit count, so the small-partition
// library is exercised only on devices with that count.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <regex>
#include <string>

namespace
{
    // Problem shape: NN, n = 16, k = 144, lda = ldc = ldd = m.
    constexpr int64_t  kN           = 16;
    constexpr int64_t  kK           = 144;
    constexpr size_t   kWorkspace   = size_t{80} << 20;
    constexpr int      kRequested   = 8;
    constexpr uint64_t kBufferLimit = uint64_t{1} << 32;

    // Leading dimensions at and above 2^26, where the 32-bit offset limit applies. The second
    // value is a larger size in the same range. Both stay below 2^27: there DepthU 16 fp16
    // reaches 2^32 bytes (lda * 16 * 2) and fails the offset check too, and the library holds no
    // smaller DepthU for this problem, so the heuristic returns success with no algorithm. That
    // is the expected answer from 2^27 up, so this test does not cover it.
    constexpr int64_t kLdaValues[] = {int64_t{1} << 26, 114278400};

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

    // DepthU of an algo, read from the MT<m>x<n>x<depthU> token of its kernel name. Returns 0 for
    // a name without that token, such as a kernel that is not a TensileLite one.
    int depthUOf(hipblasLtHandle_t handle, hipblasLtMatmulAlgo_t algo)
    {
        static const std::regex token("_MT[0-9]+x[0-9]+x([0-9]+)_");
        const std::string       name = hipblaslt_ext::getKernelNameFromAlgo(handle, algo);
        std::smatch             match;
        return std::regex_search(name, match, token) ? std::stoi(match[1]) : 0;
    }

    class HeuristicLargeLda : public ::testing::Test
    {
    protected:
        hipblasLtHandle_t handle       = nullptr;
        int               computeUnits = 0;

        void SetUp() override
        {
            int             device = 0;
            hipDeviceProp_t prop{};
            if(hipGetDevice(&device) != hipSuccess
               || hipGetDeviceProperties(&prop, device) != hipSuccess)
                GTEST_SKIP() << "No GPU";
            if(std::string(prop.gcnArchName).rfind("gfx950", 0) != 0)
                GTEST_SKIP() << "Needs gfx950, found " << prop.gcnArchName;
            computeUnits = prop.multiProcessorCount;
            // The compute-unit count picks the logic library the heuristic searches, so a passing
            // run records which one it covered.
            RecordProperty("compute_units", computeUnits);
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(handle)
                hipblasLtDestroy(handle);
        }

        // The heuristic must return an algo for NN `type` with m = lda = ldc = ldd, and each one
        // must keep A's 32-bit buffer offset in range.
        void expectAlgo(hipDataType type, int64_t lda, uint64_t elementBytes)
        {
            Problem p;
            ASSERT_EQ(hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&p.a, type, lda, kK, lda), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&p.b, type, kK, kN, kK), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&p.d, type, lda, kN, lda), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&p.pref), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(p.pref,
                                                            HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                            &kWorkspace,
                                                            sizeof(kWorkspace)),
                      HIPBLAS_STATUS_SUCCESS);

            hipblasLtMatmulHeuristicResult_t results[kRequested] = {};
            int                              count               = 0;
            ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                      p.desc,
                                                      p.a,
                                                      p.b,
                                                      p.d,
                                                      p.d,
                                                      p.pref,
                                                      kRequested,
                                                      results,
                                                      &count),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_GT(count, 0) << "No algorithm for lda = " << lda << " on a device with "
                                << computeUnits << " compute units";

            for(int i = 0; i < count; ++i)
            {
                const int depthU = depthUOf(handle, results[i].algo);
                SCOPED_TRACE(hipblaslt_ext::getKernelNameFromAlgo(handle, results[i].algo));
                if(depthU > 0)
                    EXPECT_LT(static_cast<uint64_t>(lda) * depthU * elementBytes, kBufferLimit)
                        << "DepthU " << depthU << " overflows the 32-bit buffer offset";
            }
        }
    };

    TEST_F(HeuristicLargeLda, smoke_Fp16NnReturnsAlgo)
    {
        for(int64_t lda : kLdaValues)
        {
            SCOPED_TRACE(lda);
            expectAlgo(HIP_R_16F, lda, sizeof(uint16_t));
        }
    }

} // namespace
