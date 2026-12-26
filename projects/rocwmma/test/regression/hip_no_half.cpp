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
// rocWMMA builds with HIP_NO_HALF, which removes __half (hfloat16_t).
// CMakeLists.txt compiles this file with -DHIP_NO_HALF. The hfloat16_t
// specializations of the MFMA backend used to break the build in every pass.
// The kernels cover fill, load, mma and store for float16, bfloat16, int8 and
// fp8 inputs with 32-bit and 16-bit accumulators.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <string>
#include <vector>

static_assert(ROCWMMA_NO_HALF, "This test must be compiled with HIP_NO_HALF");

namespace
{
    using namespace rocwmma;

    constexpr uint32_t BlockM = 16;
    constexpr uint32_t BlockN = 16;
    constexpr uint32_t BlockK = 32;

    // fp8 types are only available on some targets: OCP on gfx950 and gfx12,
    // FNUZ on gfx942. Discard the kernel body on the other targets.
    template <typename InputT>
    constexpr bool isTargetInput()
    {
        if constexpr(is_same_v<InputT, float8_t>)
        {
            return (bool)ROCWMMA_FP8;
        }
        else if constexpr(is_same_v<InputT, float8_fnuz_t>)
        {
            return (bool)ROCWMMA_FP8_FNUZ;
        }
        else
        {
            return true;
        }
    }

    template <typename InputT, typename ComputeT>
    __global__ void noHalfMma(InputT const* a, InputT const* b, ComputeT* d)
    {
        if constexpr(isTargetInput<InputT>())
        {
            fragment<matrix_a, BlockM, BlockN, BlockK, InputT, row_major> fragA;
            fragment<matrix_b, BlockM, BlockN, BlockK, InputT, col_major> fragB;
            fragment<accumulator, BlockM, BlockN, BlockK, ComputeT>       fragC;
            fill_fragment(fragC, static_cast<ComputeT>(1));
            load_matrix_sync(fragA, a, BlockK);
            load_matrix_sync(fragB, b, BlockK);
            mma_sync(fragC, fragA, fragB, fragC);
            store_matrix_sync(d, fragC, BlockN, mem_row_major);
        }
    }

    // Compile-only coverage of 16-bit accumulators.
    [[maybe_unused]] auto const compileF16  = &noHalfMma<float16_t, float16_t>;
    [[maybe_unused]] auto const compileBF16 = &noHalfMma<bfloat16_t, bfloat16_t>;

    uint32_t valueA(uint32_t row, uint32_t k)
    {
        return (row * 3u + k) % 4u;
    }

    uint32_t valueB(uint32_t col, uint32_t k)
    {
        return (col + k * 5u) % 3u;
    }

    template <typename InputT, typename ComputeT>
    void checkNoHalfMma()
    {
        int  count  = 0;
        auto status = hipGetDeviceCount(&count);
        if(status == hipErrorNoDevice || (status == hipSuccess && count == 0))
            GTEST_SKIP() << "No ROCm-capable device available";
        ASSERT_EQ(status, hipSuccess);

        int             device = 0;
        hipDeviceProp_t props{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        std::string name(props.gcnArchName);
        name = name.substr(0, name.find(':'));
        if constexpr(is_same_v<InputT, float8_fnuz_t>)
        {
            if(name != "gfx942")
                GTEST_SKIP() << "FNUZ fp8 requires gfx942";
        }
        else if constexpr(is_same_v<InputT, float8_t>)
        {
            if(name != "gfx950" && name.rfind("gfx12", 0) != 0)
                GTEST_SKIP() << "OCP fp8 requires gfx950 or gfx12";
        }

        InputT*   a = nullptr;
        InputT*   b = nullptr;
        ComputeT* d = nullptr;
        ASSERT_EQ(hipMallocManaged(&a, sizeof(InputT) * BlockM * BlockK), hipSuccess);
        ASSERT_EQ(hipMallocManaged(&b, sizeof(InputT) * BlockN * BlockK), hipSuccess);
        ASSERT_EQ(hipMallocManaged(&d, sizeof(ComputeT) * BlockM * BlockN), hipSuccess);
        for(uint32_t i = 0; i < BlockM; ++i)
        {
            for(uint32_t k = 0; k < BlockK; ++k)
            {
                a[i * BlockK + k] = static_cast<InputT>(static_cast<float>(valueA(i, k)));
                b[i * BlockK + k] = static_cast<InputT>(static_cast<float>(valueB(i, k)));
            }
        }
        for(uint32_t i = 0; i < BlockM * BlockN; ++i)
        {
            d[i] = static_cast<ComputeT>(0);
        }

        hipLaunchKernelGGL(
            (noHalfMma<InputT, ComputeT>), dim3(1), dim3(props.warpSize), 0, 0, a, b, d);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);

        for(uint32_t i = 0; i < BlockM; ++i)
        {
            for(uint32_t j = 0; j < BlockN; ++j)
            {
                uint32_t expected = 1u;
                for(uint32_t k = 0; k < BlockK; ++k)
                {
                    expected += valueA(i, k) * valueB(j, k);
                }
                EXPECT_EQ(static_cast<double>(d[i * BlockN + j]), static_cast<double>(expected))
                    << "row=" << i << ", col=" << j;
            }
        }

        EXPECT_EQ(hipFree(a), hipSuccess);
        EXPECT_EQ(hipFree(b), hipSuccess);
        EXPECT_EQ(hipFree(d), hipSuccess);
    }
}

TEST(HipNoHalf, Float16)
{
    checkNoHalfMma<float16_t, float32_t>();
}

TEST(HipNoHalf, BFloat16)
{
    checkNoHalfMma<bfloat16_t, float32_t>();
}

TEST(HipNoHalf, Int8)
{
    checkNoHalfMma<int8_t, int32_t>();
}

TEST(HipNoHalf, Float8Fnuz)
{
    checkNoHalfMma<float8_fnuz_t, float32_t>();
}

TEST(HipNoHalf, Float8)
{
    checkNoHalfMma<float8_t, float32_t>();
}
