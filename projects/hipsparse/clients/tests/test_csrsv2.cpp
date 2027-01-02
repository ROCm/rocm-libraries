/* ************************************************************************
 * Copyright (C) 2018-2025 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "test.hpp"
#include "testing_csrsv2.hpp"

#if(!defined(CUDART_VERSION) || CUDART_VERSION < 12000)
TEST_ROUTINE(csrsv2,
             level2,
             arg.M,
             arg.alpha,
             arg.alphai,
             arg.diag_type,
             arg.fill_mode,
             arg.solve_policy,
             arg.transA,
             arg.baseA,
             arg.graph_test);
#endif

#if(!defined(CUDART_VERSION))
namespace
{
    template <typename T>
    void verify_csrsv2_buffer_size_error_preserves_output()
    {
        hipsparseLocalHandle_t handle;
        descr_struct           descr;
        csrsv2_struct          info;
        constexpr int          sentinel = 0x12345678;

        // Failed query (null handle) must return an error without overwriting sentinel
        int buffer_size = sentinel;
        EXPECT_NE(hipsparseXcsrsv2_bufferSize(nullptr,
                                              HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                              1,
                                              1,
                                              descr.descr,
                                              (T*)nullptr,
                                              (const int*)nullptr,
                                              (const int*)nullptr,
                                              info.info,
                                              &buffer_size),
                  HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(buffer_size, sentinel);

        // Failed query (null descriptor) must return INVALID_VALUE without overwriting sentinel
        buffer_size = sentinel;
        EXPECT_EQ(hipsparseXcsrsv2_bufferSize(handle,
                                              HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                              1,
                                              1,
                                              nullptr,
                                              (T*)nullptr,
                                              (const int*)nullptr,
                                              (const int*)nullptr,
                                              info.info,
                                              &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        // Null output pointer must return INVALID_VALUE
        EXPECT_EQ(hipsparseXcsrsv2_bufferSize(handle,
                                              HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                              1,
                                              1,
                                              descr.descr,
                                              (T*)nullptr,
                                              (const int*)nullptr,
                                              (const int*)nullptr,
                                              info.info,
                                              (int*)nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
} // namespace

TEST(csrsv2_bufferSize, error_preserves_sentinel_and_checks_null_output)
{
    verify_csrsv2_buffer_size_error_preserves_output<float>();
    verify_csrsv2_buffer_size_error_preserves_output<double>();
    verify_csrsv2_buffer_size_error_preserves_output<hipComplex>();
    verify_csrsv2_buffer_size_error_preserves_output<hipDoubleComplex>();
}
#endif
