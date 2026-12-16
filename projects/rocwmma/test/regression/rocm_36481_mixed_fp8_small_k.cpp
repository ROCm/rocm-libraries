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

// Regression test for ROCM-36481
//
// Bug: On gfx12, mma_sync with a FragK below the native K, e.g., 16x16x8 and 16x16x4, left
//      the accumulator unchanged for
//      - float8_t x bfloat8_t and bfloat8_t x float8_t with a float32_t accumulator on
//        gfx1170, gfx1171, gfx1200, gfx1201, gfx1250 and gfx1251, and
//      - float8_t and bfloat8_t inputs in any combination with a float16_t accumulator on
//        gfx1250 and gfx1251.
//      Since ROCM-36414 these sizes fail to compile instead. The WMMA operations listed no
//      paddable K of 8, while float8_t x float8_t with a float32_t accumulator does.
// Fix: These operations list the same paddable K as float8_t x float8_t with a float32_t
//      accumulator. A FragK of 4 or less is padded to 8 by IOTile first.
//
// The compile-time checks run in the device pass of every gfx12 target. The device tests
// compare mma_sync against a CPU reference and skip the cases that the device does not
// support. The kernels are only compiled for gfx12, so that the host pass and other
// targets do not instantiate mixed float8 fragments.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdint>
#include <iostream>
#include <vector>

namespace
{
    using namespace rocwmma;

#if ROCWMMA_ARCH_GFX12
    template <typename InputA,
              typename InputB,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K>
    constexpr bool selectsSupportedOp()
    {
        using FragA = fragment<matrix_a, M, N, K, InputA, row_major>;
        using FragB = fragment<matrix_b, M, N, K, InputB, col_major>;
        using FragC = fragment<accumulator, M, N, K, ComputeT>;
        using Mma   = typename MmaConfig<FragA, FragB, FragC, FragC>::Mma;
        return MmaTraits<typename Mma::SelectedOp>::is_supported;
    }

    // Whether the current target implements the operand types, tested with a native K.
    template <typename InputA, typename InputB, typename ComputeT>
    constexpr bool isTypeSupported()
    {
        return selectsSupportedOp<InputA, InputB, ComputeT, 16u, 16u, 64u>();
    }

    // WaveSize x WaveSize (32 x 32) is not padded by IOTile, see ROCM-36414.
    template <typename InputA, typename InputB, typename ComputeT, uint32_t... Ks>
    constexpr bool selectsSupportedOps()
    {
        return (...
                && (selectsSupportedOp<InputA, InputB, ComputeT, 16u, 16u, Ks>()
                    && selectsSupportedOp<InputA, InputB, ComputeT, 32u, 64u, Ks>()
                    && selectsSupportedOp<InputA, InputB, ComputeT, 64u, 32u, Ks>()
                    && selectsSupportedOp<InputA, InputB, ComputeT, 64u, 64u, Ks>()));
    }

    static_assert(selectsSupportedOps<float8_t, bfloat8_t, float32_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<bfloat8_t, float8_t, float32_t, 1u, 2u, 4u, 8u, 16u, 32u>());

#if ROCWMMA_ARCH_GFX1250 || ROCWMMA_ARCH_GFX1251
    static_assert(selectsSupportedOps<float8_t, float8_t, float16_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<bfloat8_t, bfloat8_t, float16_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<float8_t, bfloat8_t, float16_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<bfloat8_t, float8_t, float16_t, 1u, 2u, 4u, 8u, 16u, 32u>());
#else
    static_assert(!isTypeSupported<float8_t, float8_t, float16_t>());
#endif // ROCWMMA_ARCH_GFX1250 || ROCWMMA_ARCH_GFX1251
#endif // ROCWMMA_ARCH_GFX12

    // D = A x B + C with A row major (M x K), B col major (K x N) and C, D row major (M x N).
    // Leading dimensions are tight, so padded K must not read neighbouring rows or columns.
    // One lane sets ran if the current target supports the case.
    template <typename InputA,
              typename InputB,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K>
    __global__ void mmaKernel(InputA const* a, InputB const* b, ComputeT* c, uint32_t* ran)
    {
#if ROCWMMA_ARCH_GFX12
        if constexpr(isTypeSupported<InputA, InputB, ComputeT>())
        {
            fragment<matrix_a, M, N, K, InputA, row_major> fragA;
            fragment<matrix_b, M, N, K, InputB, col_major> fragB;
            fragment<accumulator, M, N, K, ComputeT>       fragC;
            load_matrix_sync(fragA, a, K);
            load_matrix_sync(fragB, b, K);
            load_matrix_sync(fragC, c, N, mem_row_major);
            mma_sync(fragC, fragA, fragB, fragC);
            store_matrix_sync(c, fragC, N, mem_row_major);
            if(threadIdx.x == 0u)
            {
                *ran = 1u;
            }
        }
#endif // ROCWMMA_ARCH_GFX12
    }

    class Rocm36481SmallK : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no ROCm-capable device";
        }

        // Skip the test if the device supports none of its cases.
        void skipIfNoneRan()
        {
            if(mSizesRan == 0u)
            {
                GTEST_SKIP() << "no case of this test is supported on this device";
            }
        }

        // The data are small non-negative integers: A and B in [0, 2] and C in [0, 6], or
        // A = 1, B = 1 and C = 5 with ones. Every partial sum is then an integer of at most
        // 6 + 4 * K, which float16_t and float32_t represent exactly in any summation order,
        // so the result must equal the reference exactly. For K >= 3 the A x B term of every
        // element is positive, so a D equal to C fails. With ones, 16x16x8 must give D = 13.
        template <typename InputA,
                  typename InputB,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K>
        void runMma(bool ones = false)
        {
            static_assert(6u + 4u * K <= 2048u, "partial sums must be exact in float16_t");

            std::vector<InputA>   a(M * K);
            std::vector<InputB>   b(K * N);
            std::vector<ComputeT> c(M * N);
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t k = 0; k < K; ++k)
                    a[i * K + k] = static_cast<InputA>(ones ? 1.0f : float((i + 2u * k) % 3u));
            for(uint32_t j = 0; j < N; ++j)
                for(uint32_t k = 0; k < K; ++k)
                    b[j * K + k] = static_cast<InputB>(ones ? 1.0f : float((2u * j + k) % 3u));
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                    c[i * N + j] = static_cast<ComputeT>(ones ? 5.0f : float((i + j) % 7u));

            InputA*   devA = nullptr;
            InputB*   devB = nullptr;
            ComputeT* devC = nullptr;
            uint32_t* ran  = nullptr;
            uint32_t  flag = 0u;
            ASSERT_EQ(hipMalloc(&devA, a.size() * sizeof(InputA)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devB, b.size() * sizeof(InputB)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devC, c.size() * sizeof(ComputeT)), hipSuccess);
            ASSERT_EQ(hipMalloc(&ran, sizeof(uint32_t)), hipSuccess);
            ASSERT_EQ(hipMemcpy(ran, &flag, sizeof(uint32_t), hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipMemcpy(devA, a.data(), a.size() * sizeof(InputA), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devB, b.data(), b.size() * sizeof(InputB), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devC, c.data(), c.size() * sizeof(ComputeT), hipMemcpyHostToDevice),
                      hipSuccess);

            int warpSize = 0;
            ASSERT_EQ(hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
            hipLaunchKernelGGL((mmaKernel<InputA, InputB, ComputeT, M, N, K>),
                               dim3(1),
                               dim3(warpSize),
                               0,
                               0,
                               devA,
                               devB,
                               devC,
                               ran);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::vector<ComputeT> d(M * N);
            ASSERT_EQ(hipMemcpy(d.data(), devC, d.size() * sizeof(ComputeT), hipMemcpyDeviceToHost),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(&flag, ran, sizeof(uint32_t), hipMemcpyDeviceToHost), hipSuccess);
            EXPECT_EQ(hipFree(devA), hipSuccess);
            EXPECT_EQ(hipFree(devB), hipSuccess);
            EXPECT_EQ(hipFree(devC), hipSuccess);
            EXPECT_EQ(hipFree(ran), hipSuccess);
            if(flag == 0u)
            {
                // Skip only this case: the other cases of the test still run and count.
                std::cout << M << "x" << N << "x" << K << " is not supported on this device\n";
                return;
            }
            ++mSizesRan;

            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                {
                    double expected = double(float(c[i * N + j]));
                    for(uint32_t k = 0; k < K; ++k)
                        expected += double(float(a[i * K + k])) * double(float(b[j * K + k]));
                    ASSERT_EQ(double(float(d[i * N + j])), expected)
                        << M << "x" << N << "x" << K << " row=" << i << ", col=" << j;
                }
        }

    private:
        uint32_t mSizesRan = 0u;
    };
}

// gfx1170, gfx1171, gfx1200, gfx1201, gfx1250 and gfx1251
TEST_F(Rocm36481SmallK, Float8BFloat8Float32)
{
    runMma<float8_t, bfloat8_t, float32_t, 16, 16, 8>(true);
    runMma<float8_t, bfloat8_t, float32_t, 16, 16, 8>();
    runMma<float8_t, bfloat8_t, float32_t, 16, 16, 4>();
    // Native K on gfx1170 to gfx1201, which worked before the fix
    runMma<float8_t, bfloat8_t, float32_t, 16, 16, 16>();
    skipIfNoneRan();
}

TEST_F(Rocm36481SmallK, BFloat8Float8Float32)
{
    runMma<bfloat8_t, float8_t, float32_t, 16, 16, 8>(true);
    runMma<bfloat8_t, float8_t, float32_t, 16, 16, 8>();
    runMma<bfloat8_t, float8_t, float32_t, 16, 16, 4>();
    runMma<bfloat8_t, float8_t, float32_t, 16, 16, 16>();
    skipIfNoneRan();
}

// gfx1250 and gfx1251. K = 16 worked before the fix.
TEST_F(Rocm36481SmallK, Float8Float8Float16)
{
    runMma<float8_t, float8_t, float16_t, 16, 16, 8>(true);
    runMma<float8_t, float8_t, float16_t, 16, 16, 8>();
    runMma<float8_t, float8_t, float16_t, 16, 16, 4>();
    runMma<float8_t, float8_t, float16_t, 16, 16, 16>();
    skipIfNoneRan();
}

TEST_F(Rocm36481SmallK, BFloat8BFloat8Float16)
{
    runMma<bfloat8_t, bfloat8_t, float16_t, 16, 16, 8>(true);
    runMma<bfloat8_t, bfloat8_t, float16_t, 16, 16, 8>();
    runMma<bfloat8_t, bfloat8_t, float16_t, 16, 16, 4>();
    runMma<bfloat8_t, bfloat8_t, float16_t, 16, 16, 16>();
    skipIfNoneRan();
}

TEST_F(Rocm36481SmallK, Float8BFloat8Float16)
{
    runMma<float8_t, bfloat8_t, float16_t, 16, 16, 8>(true);
    runMma<float8_t, bfloat8_t, float16_t, 16, 16, 8>();
    runMma<float8_t, bfloat8_t, float16_t, 16, 16, 4>();
    runMma<float8_t, bfloat8_t, float16_t, 16, 16, 16>();
    skipIfNoneRan();
}

TEST_F(Rocm36481SmallK, BFloat8Float8Float16)
{
    runMma<bfloat8_t, float8_t, float16_t, 16, 16, 8>(true);
    runMma<bfloat8_t, float8_t, float16_t, 16, 16, 8>();
    runMma<bfloat8_t, float8_t, float16_t, 16, 16, 4>();
    runMma<bfloat8_t, float8_t, float16_t, 16, 16, 16>();
    skipIfNoneRan();
}
