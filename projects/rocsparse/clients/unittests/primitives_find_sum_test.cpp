/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

//
// Device (GPU) unit test for the int32 -> int64 find_sum primitive
// instantiation used by the csrgemm nnz stage to detect results that exceed
// 32-bit row offsets. Kept in its own *_test.cpp translation unit; compiled
// into rocsparse-unit-test-device like unit_test_primitives.cpp (see
// ROCSPARSE_UNIT_TEST_DEVICE_SOURCES in clients/unittests/CMakeLists.txt).
//
#include "rocsparse_primitives.hpp"

#include "unit_test_utils.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <vector>

namespace
{
    using rocsparse_ut::device_vector;
    using rocsparse_ut::to_host;

    namespace prim = rocsparse::primitives;

    class PrimitiveTest : public rocsparse_ut::HandleTest
    {
    };

    inline void expect_success(rocsparse_status status)
    {
        ASSERT_EQ(status, rocsparse_status_success);
    }
} // namespace

TEST_F(PrimitiveTest, find_sum_i32_to_i64)
{
    using I = int32_t;
    using J = int64_t;

    // The sum exceeds INT32_MAX: accumulating in I would wrap around.
    const std::vector<I> in{2000000000, 2000000000, 7};
    const size_t         length = in.size();

    device_vector<I> d_in(in);
    device_vector<J> d_sum(1);
    ASSERT_NE(d_in.ptr, nullptr);
    ASSERT_NE(d_sum.ptr, nullptr);

    size_t buffer_size = 0;
    expect_success(prim::find_sum_buffer_size<I, J>(handle, length, &buffer_size));

    device_vector<char> d_buffer(buffer_size ? buffer_size : 1);
    ASSERT_NE(d_buffer.ptr, nullptr);

    expect_success(prim::find_sum<I, J>(handle, d_in, d_sum, length, buffer_size, d_buffer));
    UT_CHECK_HIP(hipDeviceSynchronize());

    const std::vector<J> got = to_host(d_sum.ptr, 1);
    EXPECT_EQ(got, (std::vector<J>{4000000007LL}));
}
