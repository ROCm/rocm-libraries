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

// Regression test for ROCM-37581
//
// Bug: mma_sync with mixed fp8 x bf8 inputs failed to compile on gfx942
//      (float8_fnuz_t x bfloat8_fnuz_t) and gfx950 (float8_t x bfloat8_t) with
//      "Input fragment register layouts do not match", although the MFMA backend has
//      the instructions. Only gfx12 accepted mixed fp8 inputs.
// Fix: MmaConfig accepts mixed fp8 x bf8 inputs on every target that has the
//      instructions: float8_t x bfloat8_t on gfx950 and gfx12, and float8_fnuz_t x
//      bfloat8_fnuz_t on gfx942.
//
// The compile-time checks run in the gfx942 and gfx950 device passes. The device tests
// compare mma_sync against a CPU reference on gfx9 and skip the cases that the device
// does not support. Mixed fp8 on gfx12 is not run here.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdint>
#include <iostream>
#include <vector>

namespace
{
    using namespace rocwmma;

    // Whether the device pass of the current target has the operand type.
    template <typename InputT>
    constexpr bool isTypeVisible()
    {
        if constexpr(is_same_v<InputT, float8_t> || is_same_v<InputT, bfloat8_t>)
        {
            return (bool)ROCWMMA_FP8;
        }
        else
        {
            return (bool)ROCWMMA_FP8_FNUZ;
        }
    }

    template <typename InputA, typename InputB, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool selectsSupportedOp()
    {
        using FragA = fragment<matrix_a, M, N, K, InputA, row_major>;
        using FragB = fragment<matrix_b, M, N, K, InputB, col_major>;
        using FragC = fragment<accumulator, M, N, K, float32_t>;
        using Mma   = typename MmaConfig<FragA, FragB, FragC, FragC>::Mma;
        return MmaTraits<typename Mma::SelectedOp>::is_supported;
    }

    // Whether the current gfx9 target implements the operand types, tested with a fragment
    // that needs no padding.
    template <typename InputA, typename InputB>
    constexpr bool isTypeSupported()
    {
        if constexpr((bool)ROCWMMA_DEVICE_COMPILE && (bool)ROCWMMA_ARCH_GFX9
                     && isTypeVisible<InputA>() && isTypeVisible<InputB>())
        {
            return selectsSupportedOp<InputA, InputB, 16u, 16u, 64u>();
        }
        else
        {
            return false;
        }
    }

    template <typename InputA, typename InputB, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool isSupported()
    {
        if constexpr(isTypeSupported<InputA, InputB>())
        {
            return selectsSupportedOp<InputA, InputB, M, N, K>();
        }
        else
        {
            return false;
        }
    }

#if ROCWMMA_ARCH_GFX942 || ROCWMMA_ARCH_GFX950
#if ROCWMMA_ARCH_GFX942
    using Fp8 = float8_fnuz_t;
    using Bf8 = bfloat8_fnuz_t;
#else
    using Fp8 = float8_t;
    using Bf8 = bfloat8_t;
#endif // ROCWMMA_ARCH_GFX942

    // Every fragment size of the same-type fp8 tests selects an mma instruction, see
    // ROCM-36414. WaveSize x WaveSize is not padded, so it needs a larger K.
    template <typename InputA, typename InputB, uint32_t... Ks>
    constexpr bool selectsSupportedOps()
    {
        return (...
                && (selectsSupportedOp<InputA, InputB, 16u, 16u, Ks>()
                    && selectsSupportedOp<InputA, InputB, 32u, 32u, Ks>()
                    && selectsSupportedOp<InputA, InputB, 32u, 64u, Ks>()
                    && selectsSupportedOp<InputA, InputB, 64u, 32u, Ks>()));
    }

    static_assert(isTypeSupported<Fp8, Bf8>() && isTypeSupported<Bf8, Fp8>());
    static_assert(selectsSupportedOps<Fp8, Bf8, 1u, 2u, 4u, 8u, 16u, 32u, 64u>());
    static_assert(selectsSupportedOps<Bf8, Fp8, 1u, 2u, 4u, 8u, 16u, 32u, 64u>());
    static_assert(selectsSupportedOp<Fp8, Bf8, 64u, 64u, 16u>());
    static_assert(selectsSupportedOp<Bf8, Fp8, 64u, 64u, 16u>());

    // The other fp8 format is not available on this target.
    static_assert(
        !isTypeVisible<conditional_t<is_same_v<Fp8, float8_t>, float8_fnuz_t, float8_t>>());
#endif // ROCWMMA_ARCH_GFX942 || ROCWMMA_ARCH_GFX950

    // D = A x B + C with A row major (M x K), B col major (K x N) and C, D row major (M x N).
    // One lane sets ran if the current target supports the case.
    template <typename InputA, typename InputB, uint32_t M, uint32_t N, uint32_t K>
    __global__ void mmaKernel(InputA const* a, InputB const* b, float32_t* c, uint32_t* ran)
    {
        if constexpr(isSupported<InputA, InputB, M, N, K>())
        {
            fragment<matrix_a, M, N, K, InputA, row_major> fragA;
            fragment<matrix_b, M, N, K, InputB, col_major> fragB;
            fragment<accumulator, M, N, K, float32_t>      fragC;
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
    }

    class Rocm37581MixedFp8 : public ::testing::Test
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

        // The data are small non-negative integers: A and B in [0, 2] and C in [0, 6], which
        // every fp8 and bf8 format represents exactly. Every partial sum is an integer of at
        // most 6 + 4 * K, which float32_t represents exactly in any summation order, so the
        // result must equal the reference exactly. For K >= 3 the A x B term of every element
        // is positive, so a D equal to C fails.
        template <typename InputA, typename InputB, uint32_t M, uint32_t N, uint32_t K>
        void runMma()
        {
            std::vector<InputA>    a(M * K);
            std::vector<InputB>    b(K * N);
            std::vector<float32_t> c(M * N);
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t k = 0; k < K; ++k)
                    a[i * K + k] = static_cast<InputA>(float((i + 2u * k) % 3u));
            for(uint32_t j = 0; j < N; ++j)
                for(uint32_t k = 0; k < K; ++k)
                    b[j * K + k] = static_cast<InputB>(float((2u * j + k) % 3u));
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                    c[i * N + j] = float((i + j) % 7u);

            InputA*    devA = nullptr;
            InputB*    devB = nullptr;
            float32_t* devC = nullptr;
            uint32_t*  ran  = nullptr;
            uint32_t   flag = 0u;
            ASSERT_EQ(hipMalloc(&devA, a.size() * sizeof(InputA)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devB, b.size() * sizeof(InputB)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devC, c.size() * sizeof(float32_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&ran, sizeof(uint32_t)), hipSuccess);
            ASSERT_EQ(hipMemcpy(ran, &flag, sizeof(uint32_t), hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipMemcpy(devA, a.data(), a.size() * sizeof(InputA), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devB, b.data(), b.size() * sizeof(InputB), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(
                hipMemcpy(devC, c.data(), c.size() * sizeof(float32_t), hipMemcpyHostToDevice),
                hipSuccess);

            int warpSize = 0;
            ASSERT_EQ(hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
            hipLaunchKernelGGL((mmaKernel<InputA, InputB, M, N, K>),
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

            std::vector<float32_t> d(M * N);
            ASSERT_EQ(
                hipMemcpy(d.data(), devC, d.size() * sizeof(float32_t), hipMemcpyDeviceToHost),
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
                    double expected = double(c[i * N + j]);
                    for(uint32_t k = 0; k < K; ++k)
                        expected += double(float(a[i * K + k])) * double(float(b[j * K + k]));
                    ASSERT_EQ(double(d[i * N + j]), expected)
                        << M << "x" << N << "x" << K << " row=" << i << ", col=" << j;
                }
        }

        // Native K (16x16x32, 32x32x16), the half K instructions (16x16x16, 32x32x8),
        // padded K, several K blocks and a WaveSize x WaveSize fragment.
        template <typename InputA, typename InputB>
        void runSizes()
        {
            runMma<InputA, InputB, 16, 16, 32>();
            runMma<InputA, InputB, 16, 16, 16>();
            runMma<InputA, InputB, 16, 16, 8>();
            runMma<InputA, InputB, 16, 16, 64>();
            runMma<InputA, InputB, 32, 32, 16>();
            runMma<InputA, InputB, 32, 32, 8>();
            runMma<InputA, InputB, 32, 32, 4>();
            runMma<InputA, InputB, 32, 32, 32>();
            runMma<InputA, InputB, 32, 64, 16>();
            runMma<InputA, InputB, 64, 64, 16>();
            skipIfNoneRan();
        }

    private:
        uint32_t mSizesRan = 0u;
    };
}

// gfx942
TEST_F(Rocm37581MixedFp8, Float8BFloat8Fnuz)
{
    runSizes<float8_fnuz_t, bfloat8_fnuz_t>();
}

TEST_F(Rocm37581MixedFp8, BFloat8Float8Fnuz)
{
    runSizes<bfloat8_fnuz_t, float8_fnuz_t>();
}

// gfx950
TEST_F(Rocm37581MixedFp8, Float8BFloat8)
{
    runSizes<float8_t, bfloat8_t>();
}

TEST_F(Rocm37581MixedFp8, BFloat8Float8)
{
    runSizes<bfloat8_t, float8_t>();
}
