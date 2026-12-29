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

// Regression test for ROCM-37586
//
// Bug: When FragK is smaller than the K of the mma block (e.g., 16x16x6 f16 padded to
//      16x16x8), fill_fragment on matrix_a and matrix_b also wrote the value into the
//      K padding. mma_sync multiplies and adds the padding, so A x B + C used the padded
//      K, e.g., 11 instead of 9 for A = B = 1, C = 3 at 16x16x6 f16 on gfx942.
// Fix: fill_fragment on padded matrix_a and matrix_b keeps the padding at 0, like
//      load_matrix_sync does.
//
// The device tests fill A and B, load C, and compare mma_sync against
// value_a x value_b x K + C. They skip sizes the current device does not support.
// A store can't show the bug, because it clips the padding.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <type_traits>
#include <vector>

namespace
{
    using namespace rocwmma;

    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool selectsSupportedOp()
    {
        using FragA = fragment<matrix_a, M, N, K, InputT, row_major>;
        using FragB = fragment<matrix_b, M, N, K, InputT, col_major>;
        using FragC = fragment<accumulator, M, N, K, ComputeT>;
        using Mma   = typename MmaConfig<FragA, FragB, FragC, FragC>::Mma;
        return MmaTraits<typename Mma::SelectedOp>::is_supported;
    }

    // Whether the current target supports the size. The operand types are tested first
    // with a fragment that needs no padding.
    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool isSupported()
    {
        if constexpr(ROCWMMA_DEVICE_COMPILE)
        {
            if constexpr(selectsSupportedOp<InputT, ComputeT, 16u, 16u, 64u>())
            {
                return selectsSupportedOp<InputT, ComputeT, M, N, K>();
            }
        }
        return false;
    }

    // D = A x B + C with A and B filled with a value, and C and D row major (M x N).
    // One lane sets ran if the current target supports the case.
    template <typename InputT,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename LayoutA,
              typename LayoutB>
    __global__ void fillMmaKernel(InputT valueA, InputT valueB, ComputeT* c, uint32_t* ran)
    {
        if constexpr(isSupported<InputT, ComputeT, M, N, K>())
        {
            fragment<matrix_a, M, N, K, InputT, LayoutA> fragA;
            fragment<matrix_b, M, N, K, InputT, LayoutB> fragB;
            fragment<accumulator, M, N, K, ComputeT>     fragC;
            fill_fragment(fragA, valueA);
            fill_fragment(fragB, valueB);
            load_matrix_sync(fragC, c, N, mem_row_major);
            mma_sync(fragC, fragA, fragB, fragC);
            store_matrix_sync(c, fragC, N, mem_row_major);
            if(threadIdx.x == 0u)
            {
                *ran = 1u;
            }
        }
    }

    class Rocm37586FillPadding : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no ROCm-capable device";
        }

        // Skip the test if the device supports none of its sizes.
        void skipIfNoneRan()
        {
            if(mSizesRan == 0u)
            {
                GTEST_SKIP() << "no size of this test is supported on this device";
            }
        }

        template <typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutA = row_major,
                  typename LayoutB = col_major>
        void runFillMma(float valueA, float valueB)
        {
            std::vector<ComputeT> c(M * N);
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                    c[i * N + j] = static_cast<ComputeT>(float((i + j) % 7u));

            ComputeT* devC = nullptr;
            uint32_t* ran  = nullptr;
            ASSERT_EQ(hipMalloc(&devC, c.size() * sizeof(ComputeT)), hipSuccess);
            ASSERT_EQ(hipMallocManaged(&ran, sizeof(uint32_t)), hipSuccess);
            *ran = 0u;
            ASSERT_EQ(hipMemcpy(devC, c.data(), c.size() * sizeof(ComputeT), hipMemcpyHostToDevice),
                      hipSuccess);

            int warpSize = 0;
            ASSERT_EQ(hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
            hipLaunchKernelGGL((fillMmaKernel<InputT, ComputeT, M, N, K, LayoutA, LayoutB>),
                               dim3(1),
                               dim3(warpSize),
                               0,
                               0,
                               static_cast<InputT>(valueA),
                               static_cast<InputT>(valueB),
                               devC,
                               ran);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::vector<ComputeT> d(M * N);
            ASSERT_EQ(hipMemcpy(d.data(), devC, d.size() * sizeof(ComputeT), hipMemcpyDeviceToHost),
                      hipSuccess);
            bool const supported = *ran != 0u;
            EXPECT_EQ(hipFree(devC), hipSuccess);
            EXPECT_EQ(hipFree(ran), hipSuccess);
            if(!supported)
            {
                // Skip only this size: the other sizes of the test still run and count.
                std::cout << M << "x" << N << "x" << K << " is not supported on this device\n";
                return;
            }
            ++mSizesRan;

            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                {
                    double const expected
                        = double(valueA) * double(valueB) * double(K) + double(c[i * N + j]);
                    // gfx11 f16 and bf16 WMMA results can differ from the exact sum by about one
                    // f32 ulp. The bug added value_a x value_b for each padded K, so this
                    // tolerance still catches it. Integers are exact.
                    double const tolerance = std::is_integral_v<ComputeT>
                                                 ? 0.0
                                                 : 1e-5 * std::max(1.0, std::abs(expected));
                    ASSERT_NEAR(double(d[i * N + j]), expected, tolerance)
                        << M << "x" << N << "x" << K << " row=" << i << ", col=" << j;
                }
        }

    private:
        uint32_t mSizesRan = 0u;
    };
}

TEST_F(Rocm37586FillPadding, Float16)
{
    // Padded K
    runFillMma<float16_t, float32_t, 16, 16, 6>(2.0f, 3.0f);
    runFillMma<float16_t, float32_t, 16, 16, 6, col_major, row_major>(2.0f, 3.0f);
    runFillMma<float16_t, float32_t, 32, 32, 4>(2.0f, 3.0f);
    runFillMma<float16_t, float32_t, 32, 32, 2>(2.0f, 3.0f);
    // Not padded
    runFillMma<float16_t, float32_t, 16, 16, 16>(2.0f, 3.0f);
    skipIfNoneRan();
}

TEST_F(Rocm37586FillPadding, Float32)
{
    runFillMma<float32_t, float32_t, 16, 16, 2>(1.5f, 2.0f);
    runFillMma<float32_t, float32_t, 16, 16, 1>(1.5f, 2.0f);
    skipIfNoneRan();
}

TEST_F(Rocm37586FillPadding, Int8)
{
    runFillMma<int8_t, int32_t, 16, 16, 12>(2.0f, 3.0f);
    runFillMma<int8_t, int32_t, 16, 16, 12, col_major, row_major>(2.0f, 3.0f);
    runFillMma<int8_t, int32_t, 32, 32, 8>(2.0f, 3.0f);
    skipIfNoneRan();
}
