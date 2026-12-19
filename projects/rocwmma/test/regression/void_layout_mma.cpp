/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
// Fragments without a data layout (void) for matrix_a and matrix_b are loaded with
// the run-time layout overloads, then used in mma_sync. Every combination of A and B
// memory layouts must give the same result. With more than one mma block per fragment,
// all but the row_major A / col_major B combination used to be silently wrong.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "hip_device.hpp"

namespace
{
    using namespace rocwmma;

    float valueA(uint32_t m, uint32_t k)
    {
        return float((m * 3u + k * 7u) % 11u) - 5.0f;
    }

    float valueB(uint32_t k, uint32_t n)
    {
        return float((k * 5u + n * 2u) % 13u) - 6.0f;
    }

    template <uint32_t FragM, uint32_t FragN, uint32_t FragK, typename InputT>
    __global__ void voidLayoutMma(InputT const* a,
                                  InputT const* b,
                                  float32_t*    d,
                                  uint32_t      lda,
                                  uint32_t      ldb,
                                  layout_t      layoutA,
                                  layout_t      layoutB)
    {
#if ROCWMMA_BLOCK_DIM_16_SUPPORTED
        fragment<matrix_a, FragM, FragN, FragK, InputT, void>            fragA;
        fragment<matrix_b, FragM, FragN, FragK, InputT, void>            fragB;
        fragment<accumulator, FragM, FragN, FragK, float32_t, row_major> fragAcc;

        load_matrix_sync(fragA, a, lda, layoutA);
        load_matrix_sync(fragB, b, ldb, layoutB);
        fill_fragment(fragAcc, 0.0f);
        mma_sync(fragAcc, fragA, fragB, fragAcc);
        store_matrix_sync(d, fragAcc, FragN);
#endif
    }

    template <uint32_t FragM, uint32_t FragN, uint32_t FragK, typename InputT>
    void runVoidLayoutMma(layout_t layoutA, layout_t layoutB)
    {
        // HipDevice exits the process if there is no device, so check first.
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
            GTEST_SKIP() << "no ROCm-capable device";
        auto& device = HipDevice::instance();
        if(device->getGcnArch() == HipDevice::UNSUPPORTED_ARCH)
            GTEST_SKIP() << "unsupported host device";

        const bool     rowA = layoutA == mem_row_major;
        const bool     rowB = layoutB == mem_row_major;
        const uint32_t lda  = rowA ? FragK : FragM;
        const uint32_t ldb  = rowB ? FragN : FragK;

        std::vector<InputT>    hostA(FragM * FragK);
        std::vector<InputT>    hostB(FragK * FragN);
        std::vector<float32_t> hostD(FragM * FragN);
        for(uint32_t m = 0; m < FragM; ++m)
            for(uint32_t k = 0; k < FragK; ++k)
                hostA[rowA ? m * lda + k : k * lda + m] = static_cast<InputT>(valueA(m, k));
        for(uint32_t k = 0; k < FragK; ++k)
            for(uint32_t n = 0; n < FragN; ++n)
                hostB[rowB ? k * ldb + n : n * ldb + k] = static_cast<InputT>(valueB(k, n));

        InputT*    devA = nullptr;
        InputT*    devB = nullptr;
        float32_t* devD = nullptr;
        ASSERT_EQ(hipMalloc(&devA, hostA.size() * sizeof(InputT)), hipSuccess);
        ASSERT_EQ(hipMalloc(&devB, hostB.size() * sizeof(InputT)), hipSuccess);
        ASSERT_EQ(hipMalloc(&devD, hostD.size() * sizeof(float32_t)), hipSuccess);
        ASSERT_EQ(
            hipMemcpy(devA, hostA.data(), hostA.size() * sizeof(InputT), hipMemcpyHostToDevice),
            hipSuccess);
        ASSERT_EQ(
            hipMemcpy(devB, hostB.data(), hostB.size() * sizeof(InputT), hipMemcpyHostToDevice),
            hipSuccess);

        hipLaunchKernelGGL((voidLayoutMma<FragM, FragN, FragK, InputT>),
                           dim3(1),
                           dim3(device->warpSize()),
                           0,
                           0,
                           devA,
                           devB,
                           devD,
                           lda,
                           ldb,
                           layoutA,
                           layoutB);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(
            hipMemcpy(hostD.data(), devD, hostD.size() * sizeof(float32_t), hipMemcpyDeviceToHost),
            hipSuccess);

        // Small integer inputs: the products and sums are exact in fp32. gfx11 WMMA
        // can still be a few f32 ulps off when products have mixed signs, e.g.,
        // 13.999999 instead of 14. A wrong layout pairs the wrong elements, an error
        // of the size of the result, so this tolerance still catches it.
        uint32_t errors = 0u;
        for(uint32_t m = 0; m < FragM; ++m)
            for(uint32_t n = 0; n < FragN; ++n)
            {
                float32_t expected = 0.0f;
                for(uint32_t k = 0; k < FragK; ++k)
                    expected += valueA(m, k) * valueB(k, n);
                double const tolerance = 1e-5 * std::max(1.0, std::abs(double(expected)));
                if(std::abs(double(hostD[m * FragN + n]) - double(expected)) > tolerance
                   && errors++ < 8u)
                    ADD_FAILURE() << "row=" << m << ", col=" << n << ": " << hostD[m * FragN + n]
                                  << " != " << expected;
            }
        EXPECT_EQ(errors, 0u);

        EXPECT_EQ(hipFree(devA), hipSuccess);
        EXPECT_EQ(hipFree(devB), hipSuccess);
        EXPECT_EQ(hipFree(devD), hipSuccess);
    }
}

#define VOID_LAYOUT_MMA_TESTS(FRAG_M, FRAG_N, FRAG_K, INPUT_T)                           \
    TEST(VoidLayoutMma, INPUT_T##_##FRAG_M##x##FRAG_N##x##FRAG_K##_RowA_RowB)            \
    {                                                                                    \
        runVoidLayoutMma<FRAG_M, FRAG_N, FRAG_K, INPUT_T>(mem_row_major, mem_row_major); \
    }                                                                                    \
    TEST(VoidLayoutMma, INPUT_T##_##FRAG_M##x##FRAG_N##x##FRAG_K##_RowA_ColB)            \
    {                                                                                    \
        runVoidLayoutMma<FRAG_M, FRAG_N, FRAG_K, INPUT_T>(mem_row_major, mem_col_major); \
    }                                                                                    \
    TEST(VoidLayoutMma, INPUT_T##_##FRAG_M##x##FRAG_N##x##FRAG_K##_ColA_RowB)            \
    {                                                                                    \
        runVoidLayoutMma<FRAG_M, FRAG_N, FRAG_K, INPUT_T>(mem_col_major, mem_row_major); \
    }                                                                                    \
    TEST(VoidLayoutMma, INPUT_T##_##FRAG_M##x##FRAG_N##x##FRAG_K##_ColA_ColB)            \
    {                                                                                    \
        runVoidLayoutMma<FRAG_M, FRAG_N, FRAG_K, INPUT_T>(mem_col_major, mem_col_major); \
    }

VOID_LAYOUT_MMA_TESTS(16, 16, 16, float16_t)
VOID_LAYOUT_MMA_TESTS(32, 32, 16, float16_t)
VOID_LAYOUT_MMA_TESTS(64, 32, 32, float16_t)
VOID_LAYOUT_MMA_TESTS(32, 32, 16, bfloat16_t)
