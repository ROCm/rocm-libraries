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
// fill_fragment converts the value to the fragment data type. A value of
// another type, such as an int for a float32 accumulator, used to fail with
// -Wc++11-narrowing because the conversion used list initialization. The error
// shows when the rocWMMA headers are not system headers, as here and in hipRTC.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <vector>

namespace
{
    using namespace rocwmma;

    constexpr uint32_t BlockDim = 16;
    constexpr uint32_t Elements = BlockDim * BlockDim;

    __global__ void fillConversionKernel(float32_t* accF32, float16_t* f16, int8_t* i8)
    {
        fragment<accumulator, BlockDim, BlockDim, BlockDim, float32_t>         fragAcc;
        fragment<matrix_a, BlockDim, BlockDim, BlockDim, float16_t, row_major> fragF16;
        fragment<matrix_a, BlockDim, BlockDim, BlockDim, int8_t, row_major>    fragI8;

        fill_fragment(fragAcc, 3); // int -> float32_t
        fill_fragment(fragF16, 2.5f); // float -> float16_t
        fill_fragment(fragI8, 7); // int -> int8_t

        store_matrix_sync(accF32, fragAcc, BlockDim, mem_row_major);
        store_matrix_sync(f16, fragF16, BlockDim);
        store_matrix_sync(i8, fragI8, BlockDim);
    }
}

TEST(FillFragment, ConvertsValueType)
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

    float32_t* accF32 = nullptr;
    float16_t* f16    = nullptr;
    int8_t*    i8     = nullptr;
    ASSERT_EQ(hipMallocManaged(&accF32, sizeof(float32_t) * Elements), hipSuccess);
    ASSERT_EQ(hipMallocManaged(&f16, sizeof(float16_t) * Elements), hipSuccess);
    ASSERT_EQ(hipMallocManaged(&i8, sizeof(int8_t) * Elements), hipSuccess);
    for(uint32_t i = 0; i < Elements; ++i)
    {
        accF32[i] = 0.0f;
        f16[i]    = static_cast<float16_t>(0.0f);
        i8[i]     = 0;
    }

    hipLaunchKernelGGL(fillConversionKernel, dim3(1), dim3(props.warpSize), 0, 0, accF32, f16, i8);
    EXPECT_EQ(hipGetLastError(), hipSuccess);
    EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);

    for(uint32_t i = 0; i < Elements; ++i)
    {
        EXPECT_EQ(accF32[i], 3.0f) << "index=" << i;
        EXPECT_EQ(static_cast<float>(f16[i]), 2.5f) << "index=" << i;
        EXPECT_EQ(static_cast<int>(i8[i]), 7) << "index=" << i;
    }

    EXPECT_EQ(hipFree(accF32), hipSuccess);
    EXPECT_EQ(hipFree(f16), hipSuccess);
    EXPECT_EQ(hipFree(i8), hipSuccess);
}
