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
// rocwmma_transforms.hpp is self-contained: a TU can include it as its only
// (and first) rocWMMA header. rocwmma_impl.hpp uses apply_data_layout_t, so
// this used to fail with "use of undeclared identifier 'apply_data_layout_t'".
// Keep this include first.
#include <rocwmma/rocwmma_transforms.hpp>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <string>
#include <vector>

namespace
{
    using namespace rocwmma;

    constexpr uint32_t BlockDim = 16;

    // Both outputs are the transpose of the row-major input:
    // - outT: matrix_a (row_major) -> apply_transpose -> matrix_b (col_major)
    //         -> apply_data_layout<row_major> -> store row-major.
    // - outL: run-time layout load from col-major memory into a row-major
    //         fragment, which uses apply_data_layout_t in rocwmma_impl.hpp.
    __global__ void transformsKernel(float32_t const* in, float32_t* outT, float32_t* outL)
    {
        using FragA = fragment<matrix_a, BlockDim, BlockDim, BlockDim, float32_t, row_major>;

        FragA a;
        load_matrix_sync(a, in, BlockDim);
        auto b  = apply_transpose(a);
        auto br = apply_data_layout<row_major>(b);
        static_assert(
            is_same_v<decltype(br),
                      fragment<matrix_b, BlockDim, BlockDim, BlockDim, float32_t, row_major>>,
            "Unexpected transformed fragment type");
        store_matrix_sync(outT, br, BlockDim);

        FragA l;
        load_matrix_sync(l, in, BlockDim, mem_col_major);
        store_matrix_sync(outL, l, BlockDim);
    }
}

TEST(IncludeOrder, TransformsHeaderFirst)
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

    constexpr uint32_t Elements = BlockDim * BlockDim;
    float32_t*         in       = nullptr;
    float32_t*         outT     = nullptr;
    float32_t*         outL     = nullptr;
    ASSERT_EQ(hipMallocManaged(&in, sizeof(float32_t) * Elements), hipSuccess);
    ASSERT_EQ(hipMallocManaged(&outT, sizeof(float32_t) * Elements), hipSuccess);
    ASSERT_EQ(hipMallocManaged(&outL, sizeof(float32_t) * Elements), hipSuccess);
    for(uint32_t i = 0; i < Elements; ++i)
    {
        in[i]   = static_cast<float32_t>(i);
        outT[i] = -1.0f;
        outL[i] = -1.0f;
    }

    hipLaunchKernelGGL(transformsKernel, dim3(1), dim3(props.warpSize), 0, 0, in, outT, outL);
    EXPECT_EQ(hipGetLastError(), hipSuccess);
    EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);

    for(uint32_t r = 0; r < BlockDim; ++r)
    {
        for(uint32_t c = 0; c < BlockDim; ++c)
        {
            auto expected = in[c * BlockDim + r];
            EXPECT_EQ(outT[r * BlockDim + c], expected)
                << "apply_transpose row=" << r << ", col=" << c;
            EXPECT_EQ(outL[r * BlockDim + c], expected)
                << "mem_col_major row=" << r << ", col=" << c;
        }
    }

    EXPECT_EQ(hipFree(in), hipSuccess);
    EXPECT_EQ(hipFree(outT), hipSuccess);
    EXPECT_EQ(hipFree(outL), hipSuccess);
}
