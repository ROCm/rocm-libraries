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

// Regression test for ROCM-36414
//
// Bug: Fragments larger than 16 in both M and N with less than one register of K
//      per thread at 16 x 16 (e.g., 32x32x4 f16, 32x32x8 int8 and fp8 on gfx9)
//      decompose into 16 x 16 blocks for which no mma instruction exists. The
//      unsupported pass-through was selected and mma_sync left the accumulator
//      unchanged. Some sizes, e.g., 32x32x2 f32 on gfx9, failed to compile.
// Fix: IOTile pads FragK to fill one register per thread at 16 x 16, and
//      selecting an unsupported op for supported operand types is a compile-time
//      error in device code. WaveSize x WaveSize fragments are not padded, because
//      they are the register file geometry, so they still need a larger FragK.
//
// The compile-time checks run in every device pass. The device tests compare
// mma_sync against a CPU reference and skip sizes the current device does not support.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <algorithm>
#include <cmath>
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
        else if constexpr(is_same_v<InputT, float8_fnuz_t> || is_same_v<InputT, bfloat8_fnuz_t>)
        {
            return (bool)ROCWMMA_FP8_FNUZ;
        }
        else
        {
            return true;
        }
    }

    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool selectsSupportedOp()
    {
        using FragA = fragment<matrix_a, M, N, K, InputT, row_major>;
        using FragB = fragment<matrix_b, M, N, K, InputT, col_major>;
        using FragC = fragment<accumulator, M, N, K, ComputeT>;
        using Mma   = typename MmaConfig<FragA, FragB, FragC, FragC>::Mma;
        return MmaTraits<typename Mma::SelectedOp>::is_supported;
    }

    // Whether the current target implements the operand types, tested with a fragment that
    // needs no padding.
    template <typename InputT, typename ComputeT>
    constexpr bool isTypeSupported()
    {
        if constexpr(ROCWMMA_DEVICE_COMPILE && isTypeVisible<InputT>())
        {
            return selectsSupportedOp<InputT, ComputeT, 16u, 16u, 64u>();
        }
        else
        {
            return false;
        }
    }

    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool isSupported()
    {
        if constexpr(isTypeSupported<InputT, ComputeT>())
        {
            return selectsSupportedOp<InputT, ComputeT, M, N, K>();
        }
        else
        {
            return false;
        }
    }

    // Fragments of supported operand types must select a supported op, except for
    // WaveSize x WaveSize with a small K (see IOTile).
    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool checkShape()
    {
        if constexpr(M == Constants::AMDGCN_WAVE_SIZE && N == Constants::AMDGCN_WAVE_SIZE)
        {
            return true;
        }
        else
        {
            return selectsSupportedOp<InputT, ComputeT, M, N, K>();
        }
    }

    template <typename InputT, typename ComputeT, uint32_t... Ks>
    constexpr bool selectsSupportedOps()
    {
        if constexpr(isTypeSupported<InputT, ComputeT>())
        {
            return (...
                    && (checkShape<InputT, ComputeT, 16u, 16u, Ks>()
                        && checkShape<InputT, ComputeT, 32u, 32u, Ks>()
                        && checkShape<InputT, ComputeT, 64u, 64u, Ks>()
                        && checkShape<InputT, ComputeT, 32u, 64u, Ks>()
                        && checkShape<InputT, ComputeT, 64u, 32u, Ks>()));
        }
        else
        {
            return true;
        }
    }

    static_assert(selectsSupportedOps<float16_t, float32_t, 1u, 2u, 4u, 8u, 16u>());
    static_assert(selectsSupportedOps<float16_t, float16_t, 1u, 2u, 4u, 8u, 16u>());
    static_assert(selectsSupportedOps<bfloat16_t, float32_t, 1u, 2u, 4u, 8u, 16u>());
    static_assert(selectsSupportedOps<int8_t, int32_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<float8_t, float32_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<bfloat8_t, float32_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<float8_fnuz_t, float32_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<bfloat8_fnuz_t, float32_t, 1u, 2u, 4u, 8u, 16u, 32u>());
    static_assert(selectsSupportedOps<float32_t, float32_t, 1u, 2u, 4u, 8u>());
    static_assert(selectsSupportedOps<xfloat32_t, float32_t, 1u, 2u, 4u, 8u>());

    // D = A x B + C with A row major (M x K), B col major (K x N) and C, D row major (M x N).
    // Leading dimensions are tight, so padded K must not read neighbouring rows or columns.
    // One lane sets ran if the current target supports the case.
    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    __global__ void mmaKernel(InputT const* a, InputT const* b, ComputeT* c, uint32_t* ran)
    {
        if constexpr(isSupported<InputT, ComputeT, M, N, K>())
        {
            fragment<matrix_a, M, N, K, InputT, row_major> fragA;
            fragment<matrix_b, M, N, K, InputT, col_major> fragB;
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
    }

    class Rocm36414PaddedK : public ::testing::Test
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

        template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
        void runMma()
        {
            // Small integers are exact in all of the input types, including bfloat8_t.
            std::vector<InputT>   a(M * K), b(K * N);
            std::vector<ComputeT> c(M * N);
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t k = 0; k < K; ++k)
                    a[i * K + k] = static_cast<InputT>(float((i + 2u * k) % 5u) - 2.0f);
            for(uint32_t j = 0; j < N; ++j)
                for(uint32_t k = 0; k < K; ++k)
                    b[j * K + k] = static_cast<InputT>(float((2u * j + k) % 5u) - 2.0f);
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                    c[i * N + j] = static_cast<ComputeT>(float((i + j) % 7u));

            InputT*   devA = nullptr;
            InputT*   devB = nullptr;
            ComputeT* devC = nullptr;
            uint32_t* ran  = nullptr;
            ASSERT_EQ(hipMalloc(&devA, a.size() * sizeof(InputT)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devB, b.size() * sizeof(InputT)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devC, c.size() * sizeof(ComputeT)), hipSuccess);
            ASSERT_EQ(hipMallocManaged(&ran, sizeof(uint32_t)), hipSuccess);
            *ran = 0u;
            ASSERT_EQ(hipMemcpy(devA, a.data(), a.size() * sizeof(InputT), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devB, b.data(), b.size() * sizeof(InputT), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devC, c.data(), c.size() * sizeof(ComputeT), hipMemcpyHostToDevice),
                      hipSuccess);

            int warpSize = 0;
            ASSERT_EQ(hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
            hipLaunchKernelGGL((mmaKernel<InputT, ComputeT, M, N, K>),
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
            bool const supported = *ran != 0u;
            EXPECT_EQ(hipFree(devA), hipSuccess);
            EXPECT_EQ(hipFree(devB), hipSuccess);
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
                    double expected = double(c[i * N + j]);
                    for(uint32_t k = 0; k < K; ++k)
                        expected += double(a[i * K + k]) * double(b[j * K + k]);
                    // gfx11 f16 and bf16 WMMA results can differ from the exact sum by about one
                    // f32 ulp when products have mixed signs, e.g., 2.9999998 instead of 3.
                    // The bug left C unchanged, an error of the size of the result, so this
                    // tolerance still catches it.
                    double const tolerance = 1e-5 * std::max(1.0, std::abs(expected));
                    ASSERT_NEAR(double(d[i * N + j]), expected, tolerance)
                        << M << "x" << N << "x" << K << " row=" << i << ", col=" << j;
                }
        }

    private:
        uint32_t mSizesRan = 0u;
    };
}

TEST_F(Rocm36414PaddedK, Float16)
{
    runMma<float16_t, float32_t, 32, 32, 4>();
    runMma<float16_t, float32_t, 32, 64, 4>();
    runMma<float16_t, float32_t, 64, 32, 4>();
    runMma<float16_t, float32_t, 32, 32, 2>();
    runMma<float16_t, float16_t, 32, 32, 4>();
    // Padded or unpadded before the fix
    runMma<float16_t, float32_t, 16, 16, 4>();
    runMma<float16_t, float32_t, 32, 32, 8>();
    runMma<float16_t, float32_t, 64, 64, 8>();
    skipIfNoneRan();
}

TEST_F(Rocm36414PaddedK, BFloat16)
{
    runMma<bfloat16_t, float32_t, 32, 32, 4>();
    runMma<bfloat16_t, float32_t, 32, 64, 4>();
    skipIfNoneRan();
}

TEST_F(Rocm36414PaddedK, Int8)
{
    runMma<int8_t, int32_t, 32, 32, 8>();
    runMma<int8_t, int32_t, 32, 64, 8>();
    runMma<int8_t, int32_t, 32, 32, 4>();
    skipIfNoneRan();
}

TEST_F(Rocm36414PaddedK, Float8)
{
    runMma<float8_t, float32_t, 32, 32, 8>();
    runMma<bfloat8_t, float32_t, 32, 32, 8>();
    runMma<float8_t, float32_t, 64, 32, 8>();
    skipIfNoneRan();
}

TEST_F(Rocm36414PaddedK, Float8Fnuz)
{
    runMma<float8_fnuz_t, float32_t, 32, 32, 8>();
    runMma<bfloat8_fnuz_t, float32_t, 32, 32, 8>();
    runMma<float8_fnuz_t, float32_t, 64, 32, 8>();
    skipIfNoneRan();
}

TEST_F(Rocm36414PaddedK, Float32)
{
    // Failed to compile before the fix
    runMma<float32_t, float32_t, 32, 32, 2>();
    runMma<float32_t, float32_t, 32, 64, 2>();
    runMma<float32_t, float32_t, 64, 32, 1>();
    skipIfNoneRan();
}
