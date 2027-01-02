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
// Cooperative accumulator fragments without a data layout (void) are loaded and stored
// with the run-time layout overloads, which convert through row_major and col_major
// fragments. Loading in one memory layout and storing in the other must round trip
// the data. These fragments used to keep the mma register layout, which has no
// transform from the cooperative storage register layout.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <vector>

#include "hip_device.hpp"

namespace
{
    using namespace rocwmma;

    template <uint32_t BlockM, uint32_t BlockN, uint32_t Waves>
    __global__ void voidLayoutCoopAcc(float32_t const* in,
                                      float32_t*       out,
                                      uint32_t         ldIn,
                                      uint32_t         ldOut,
                                      layout_t         layoutIn,
                                      layout_t         layoutOut)
    {
#if ROCWMMA_BLOCK_DIM_16_SUPPORTED
        // All waves of the workgroup share one block, one wave per TBlockY.
        using Scheduler = IOScheduler::RowMajor2d<Constants::AMDGCN_WAVE_SIZE, Waves>;
        fragment<accumulator, BlockM, BlockN, 1, float32_t, void, Scheduler> frag;

        load_matrix_sync(frag, in, ldIn, layoutIn);
        store_matrix_sync(out, frag, ldOut, layoutOut);
#endif
    }

    template <uint32_t BlockM, uint32_t BlockN, uint32_t Waves>
    void runVoidLayoutCoopAcc(layout_t layoutIn, layout_t layoutOut)
    {
        // HipDevice exits the process if there is no device, so check first.
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
            GTEST_SKIP() << "no ROCm-capable device";
        auto& device = HipDevice::instance();
        if(device->getGcnArch() == HipDevice::UNSUPPORTED_ARCH)
            GTEST_SKIP() << "unsupported host device";

        const bool     rowIn  = layoutIn == mem_row_major;
        const bool     rowOut = layoutOut == mem_row_major;
        const uint32_t ldIn   = rowIn ? BlockN : BlockM;
        const uint32_t ldOut  = rowOut ? BlockN : BlockM;
        const uint32_t size   = BlockM * BlockN;

        std::vector<float32_t> hostIn(size);
        std::vector<float32_t> hostOut(size, -1.0f);
        for(uint32_t m = 0; m < BlockM; ++m)
            for(uint32_t n = 0; n < BlockN; ++n)
                hostIn[rowIn ? m * ldIn + n : n * ldIn + m] = float32_t(m * BlockN + n);

        float32_t* devIn  = nullptr;
        float32_t* devOut = nullptr;
        ASSERT_EQ(hipMalloc(&devIn, size * sizeof(float32_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&devOut, size * sizeof(float32_t)), hipSuccess);
        ASSERT_EQ(hipMemcpy(devIn, hostIn.data(), size * sizeof(float32_t), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(
            hipMemcpy(devOut, hostOut.data(), size * sizeof(float32_t), hipMemcpyHostToDevice),
            hipSuccess);

        hipLaunchKernelGGL((voidLayoutCoopAcc<BlockM, BlockN, Waves>),
                           dim3(1),
                           dim3(device->warpSize(), Waves),
                           0,
                           0,
                           devIn,
                           devOut,
                           ldIn,
                           ldOut,
                           layoutIn,
                           layoutOut);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(
            hipMemcpy(hostOut.data(), devOut, size * sizeof(float32_t), hipMemcpyDeviceToHost),
            hipSuccess);

        uint32_t errors = 0u;
        for(uint32_t m = 0; m < BlockM; ++m)
            for(uint32_t n = 0; n < BlockN; ++n)
            {
                const float32_t result   = hostOut[rowOut ? m * ldOut + n : n * ldOut + m];
                const float32_t expected = float32_t(m * BlockN + n);
                if(result != expected && errors++ < 8u)
                    ADD_FAILURE() << "row=" << m << ", col=" << n << ": " << result
                                  << " != " << expected;
            }
        EXPECT_EQ(errors, 0u);

        EXPECT_EQ(hipFree(devIn), hipSuccess);
        EXPECT_EQ(hipFree(devOut), hipSuccess);
    }
}

#define VOID_LAYOUT_COOP_ACC_TESTS(BLOCK_M, BLOCK_N, WAVES)                                \
    TEST(VoidLayoutCoopAcc, f32_##BLOCK_M##x##BLOCK_N##_##WAVES##Waves_RowIn_ColOut)       \
    {                                                                                      \
        runVoidLayoutCoopAcc<BLOCK_M, BLOCK_N, WAVES>(mem_row_major, mem_col_major);       \
    }                                                                                      \
    TEST(VoidLayoutCoopAcc, f32_##BLOCK_M##x##BLOCK_N##_##WAVES##Waves_ColIn_RowOut)       \
    {                                                                                      \
        runVoidLayoutCoopAcc<BLOCK_M, BLOCK_N, WAVES>(mem_col_major, mem_row_major);       \
    }

VOID_LAYOUT_COOP_ACC_TESTS(32, 32, 2)
VOID_LAYOUT_COOP_ACC_TESTS(32, 32, 4)
