/* ************************************************************************
 * Copyright (C) 2018 Advanced Micro Devices, Inc. All rights Reserved.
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
#include "testing_csrgeam2.hpp"

#if(!defined(CUDART_VERSION))
TEST_ROUTINE(csrgeam2,
             extra,
             arg.N,
             arg.N,
             arg.alpha,
             arg.alphai,
             arg.beta,
             arg.betai,
             arg.baseA,
             arg.baseB,
             arg.baseC);

namespace
{
    template <typename T>
    void verify_csrgeam2_buffer_size_ext_bad_arg()
    {
        hipsparseLocalHandle_t handle;
        descr_struct           descr_A;
        descr_struct           descr_B;
        descr_struct           descr_C;

        const T      alpha    = make_DataType<T>(1.0);
        const T      beta     = make_DataType<T>(1.0);
        const size_t sentinel = 0x12345678;

        auto call_query = [&](hipsparseHandle_t         h,
                              int                       m,
                              int                       n,
                              const T*                  a,
                              const hipsparseMatDescr_t dA,
                              int                       nnzA,
                              const T*                  b,
                              const hipsparseMatDescr_t dB,
                              int                       nnzB,
                              const hipsparseMatDescr_t dC,
                              size_t*                   out) {
            return hipsparseXcsrgeam2_bufferSizeExt(h,
                                                    m,
                                                    n,
                                                    a,
                                                    dA,
                                                    nnzA,
                                                    (const T*)nullptr,
                                                    (const int*)nullptr,
                                                    (const int*)nullptr,
                                                    b,
                                                    dB,
                                                    nnzB,
                                                    (const T*)nullptr,
                                                    (const int*)nullptr,
                                                    (const int*)nullptr,
                                                    dC,
                                                    (const T*)nullptr,
                                                    (const int*)nullptr,
                                                    (const int*)nullptr,
                                                    out);
        };

        size_t buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(buffer_size, static_cast<size_t>(4));

        // Null handle
        buffer_size = sentinel;
        EXPECT_EQ(call_query(nullptr,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        // Null output pointer (must not crash)
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Null descriptors
        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             nullptr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             nullptr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             nullptr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        // Null scalars
        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             nullptr,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             nullptr,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        // Negative dimensions / nnz counts
        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             -1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             -1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             -1,
                             &beta,
                             descr_B.descr,
                             1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);

        buffer_size = sentinel;
        EXPECT_EQ(call_query(handle,
                             1,
                             1,
                             &alpha,
                             descr_A.descr,
                             1,
                             &beta,
                             descr_B.descr,
                             -1,
                             descr_C.descr,
                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(buffer_size, sentinel);
    }
} // namespace

TEST(csrgeam2_bufferSizeExt, bad_arg_validation)
{
    verify_csrgeam2_buffer_size_ext_bad_arg<float>();
    verify_csrgeam2_buffer_size_ext_bad_arg<double>();
    verify_csrgeam2_buffer_size_ext_bad_arg<hipComplex>();
    verify_csrgeam2_buffer_size_ext_bad_arg<hipDoubleComplex>();
}
#endif
