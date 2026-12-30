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
// The opt-in device assert of the cooperative fragment schedulers (ROCM-37587).
// CMakeLists.txt compiles this file with ROCWMMA_DEVICE_ASSERTS=1 and without
// NDEBUG, so every cooperative load and store checks that blockDim equals the
// scheduler's (TBlockX, TBlockY, 1). Each scheduler kind copies a matrix_a and a
// matrix_b tile through a cooperative fragment, launched with the right block
// size. The check must not fire, and the data must be unchanged. This also keeps
// the assert code building on every target, as the default build compiles it out.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <vector>

static_assert(ROCWMMA_DEVICE_ASSERTS, "This test must be compiled with ROCWMMA_DEVICE_ASSERTS=1");
#if defined(NDEBUG)
#error "This test must be compiled without NDEBUG, otherwise assert is compiled out"
#endif

namespace
{
    using namespace rocwmma;

    // 2 x 2 waves with wave64, 4 x 2 waves with wave32.
    constexpr uint32_t TBlockX = 128u;
    constexpr uint32_t TBlockY = 2u;

    constexpr uint32_t FragM = 64u;
    constexpr uint32_t FragN = 64u;
    constexpr uint32_t FragK = 16u;

    // A is FragM x FragK row major, B is FragK x FragN col major. Both have
    // FragM * FragK = FragK * FragN elements and a leading dimension of FragK.
    constexpr uint32_t Ld       = FragK;
    constexpr uint32_t Elements = FragM * FragK;

    template <typename Scheduler>
    __global__ void
        coopCopy(float16_t const* a, float16_t* aOut, float16_t const* b, float16_t* bOut)
    {
        fragment<matrix_a, FragM, FragN, FragK, float16_t, row_major, Scheduler> fragA;
        load_matrix_sync(fragA, a, Ld);
        store_matrix_sync(aOut, fragA, Ld);

        fragment<matrix_b, FragM, FragN, FragK, float16_t, col_major, Scheduler> fragB;
        load_matrix_sync(fragB, b, Ld);
        store_matrix_sync(bOut, fragB, Ld);
    }

    class CoopDeviceAsserts : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no ROCm-capable device";
        }

        template <typename Scheduler>
        void run()
        {
            // Small integers are exact in float16.
            std::vector<float16_t> a(Elements), b(Elements);
            for(uint32_t i = 0; i < Elements; ++i)
            {
                a[i] = static_cast<float16_t>(float(i % 1024u));
                b[i] = static_cast<float16_t>(float((i * 7u) % 1024u));
            }

            size_t const bytes = Elements * sizeof(float16_t);
            float16_t*   devA  = nullptr;
            float16_t*   devAO = nullptr;
            float16_t*   devB  = nullptr;
            float16_t*   devBO = nullptr;
            ASSERT_EQ(hipMalloc(&devA, bytes), hipSuccess);
            ASSERT_EQ(hipMalloc(&devAO, bytes), hipSuccess);
            ASSERT_EQ(hipMalloc(&devB, bytes), hipSuccess);
            ASSERT_EQ(hipMalloc(&devBO, bytes), hipSuccess);
            ASSERT_EQ(hipMemcpy(devA, a.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipMemcpy(devB, b.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipMemset(devAO, 0, bytes), hipSuccess);
            ASSERT_EQ(hipMemset(devBO, 0, bytes), hipSuccess);

            hipLaunchKernelGGL((coopCopy<Scheduler>),
                               dim3(1),
                               dim3(TBlockX, TBlockY),
                               0,
                               0,
                               devA,
                               devAO,
                               devB,
                               devBO);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::vector<float16_t> aOut(Elements), bOut(Elements);
            ASSERT_EQ(hipMemcpy(aOut.data(), devAO, bytes, hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(hipMemcpy(bOut.data(), devBO, bytes, hipMemcpyDeviceToHost), hipSuccess);

            uint32_t errors = 0u;
            for(uint32_t i = 0; i < Elements; ++i)
            {
                if(float(aOut[i]) != float(a[i]) && errors++ < 8u)
                    ADD_FAILURE() << "A[" << i << "]: " << float(aOut[i]) << " != " << float(a[i]);
                if(float(bOut[i]) != float(b[i]) && errors++ < 8u)
                    ADD_FAILURE() << "B[" << i << "]: " << float(bOut[i]) << " != " << float(b[i]);
            }
            EXPECT_EQ(errors, 0u);

            EXPECT_EQ(hipFree(devA), hipSuccess);
            EXPECT_EQ(hipFree(devAO), hipSuccess);
            EXPECT_EQ(hipFree(devB), hipSuccess);
            EXPECT_EQ(hipFree(devBO), hipSuccess);
        }
    };
}

TEST_F(CoopDeviceAsserts, RowMajor2d)
{
    run<fragment_scheduler::coop_row_major_2d<TBlockX, TBlockY>>();
}

TEST_F(CoopDeviceAsserts, ColMajor2d)
{
    run<fragment_scheduler::coop_col_major_2d<TBlockX, TBlockY>>();
}

TEST_F(CoopDeviceAsserts, RowSlice2d)
{
    run<fragment_scheduler::coop_row_slice_2d<TBlockX, TBlockY>>();
}

TEST_F(CoopDeviceAsserts, ColSlice2d)
{
    run<fragment_scheduler::coop_col_slice_2d<TBlockX, TBlockY>>();
}

TEST_F(CoopDeviceAsserts, Single)
{
    run<fragment_scheduler::single<TBlockX, TBlockY, 0u>>();
}
