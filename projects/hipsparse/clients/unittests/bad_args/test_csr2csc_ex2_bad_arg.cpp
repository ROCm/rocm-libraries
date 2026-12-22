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

#include "simple_test_helpers.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <string>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::null_if;

    class Csr2cscEx2InvalidArgs : public ::testing::TestWithParam<hipDataType>
    {
    protected:
        hipsparseLocalHandle_t  handle;
        DeviceBuffer<int>       d_row_ptr;
        DeviceBuffer<int>       d_col_ind;
        DeviceBuffer<int>       d_out_ptr;
        DeviceBuffer<int>       d_out_ind;
        DeviceBuffer<std::byte> d_val;
        DeviceBuffer<std::byte> d_out_val;
        DeviceBuffer<std::byte> d_buffer;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_out_ptr.allocate(5));
            ASSERT_HIP_SUCCESS(d_out_ind.allocate(4));
            // Large enough for four values of the widest supported type
            ASSERT_HIP_SUCCESS(d_val.allocate(4 * sizeof(hipDoubleComplex)));
            ASSERT_HIP_SUCCESS(d_out_val.allocate(4 * sizeof(hipDoubleComplex)));
            ASSERT_HIP_SUCCESS(d_buffer.allocate(4096));
        }
    };

    TEST_P(Csr2cscEx2InvalidArgs, BufferSize)
    {
        hipsparseHandle_t h           = handle;
        size_t            buffer_size = 0;

        // The value and output arrays are not needed to compute the buffer size
        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(
                hipsparseCsr2cscEx2_bufferSize(
                    null_if(bad == 0, h),
                    bad == 1 ? -1 : 4,
                    bad == 2 ? -1 : 4,
                    bad == 3 ? -1 : 4,
                    d_val.data(),
                    null_if(bad == 4, d_row_ptr.data()),
                    null_if(bad == 5, d_col_ind.data()),
                    d_out_val.data(),
                    d_out_ptr.data(),
                    d_out_ind.data(),
                    bad == 6 ? static_cast<hipDataType>(-1) : GetParam(),
                    bad == 7 ? static_cast<hipsparseAction_t>(-1) : HIPSPARSE_ACTION_NUMERIC,
                    bad == 8 ? static_cast<hipsparseIndexBase_t>(-1) : HIPSPARSE_INDEX_BASE_ZERO,
                    bad == 9 ? static_cast<hipsparseCsr2CscAlg_t>(-1)
                             : HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                    null_if(bad == 10, &buffer_size)),
                HIPSPARSE_STATUS_INVALID_VALUE);
        }

        ASSERT_EQ(hipsparseCsr2cscEx2_bufferSize(h,
                                                 4,
                                                 4,
                                                 4,
                                                 d_val.data(),
                                                 d_row_ptr.data(),
                                                 d_col_ind.data(),
                                                 d_out_val.data(),
                                                 d_out_ptr.data(),
                                                 d_out_ind.data(),
                                                 HIP_R_8U,
                                                 HIPSPARSE_ACTION_NUMERIC,
                                                 HIPSPARSE_INDEX_BASE_ZERO,
                                                 HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                                 &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseCsr2cscEx2_bufferSize(h,
                                                 4,
                                                 4,
                                                 4,
                                                 d_val.data(),
                                                 d_row_ptr.data(),
                                                 d_col_ind.data(),
                                                 d_out_val.data(),
                                                 d_out_ptr.data(),
                                                 d_out_ind.data(),
                                                 HIP_C_16F,
                                                 HIPSPARSE_ACTION_NUMERIC,
                                                 HIPSPARSE_INDEX_BASE_ZERO,
                                                 HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                                 &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(Csr2cscEx2InvalidArgs, Csr2cscEx2)
    {
        hipsparseHandle_t h = handle;

        for(int bad = 0; bad < 15; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCsr2cscEx2(null_if(bad == 0, h),
                                          bad == 1 ? -1 : 4,
                                          bad == 2 ? -1 : 4,
                                          bad == 3 ? -1 : 4,
                                          null_if(bad == 4, d_val.data()),
                                          null_if(bad == 5, d_row_ptr.data()),
                                          null_if(bad == 6, d_col_ind.data()),
                                          null_if(bad == 7, d_out_val.data()),
                                          null_if(bad == 8, d_out_ptr.data()),
                                          null_if(bad == 9, d_out_ind.data()),
                                          bad == 10 ? static_cast<hipDataType>(-1) : GetParam(),
                                          bad == 11 ? static_cast<hipsparseAction_t>(-1)
                                                    : HIPSPARSE_ACTION_NUMERIC,
                                          bad == 12 ? static_cast<hipsparseIndexBase_t>(-1)
                                                    : HIPSPARSE_INDEX_BASE_ZERO,
                                          bad == 13 ? static_cast<hipsparseCsr2CscAlg_t>(-1)
                                                    : HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                          null_if(bad == 14, d_buffer.data())),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        ASSERT_EQ(hipsparseCsr2cscEx2(h,
                                      4,
                                      4,
                                      4,
                                      d_val.data(),
                                      d_row_ptr.data(),
                                      d_col_ind.data(),
                                      d_out_val.data(),
                                      d_out_ptr.data(),
                                      d_out_ind.data(),
                                      HIP_R_8U,
                                      HIPSPARSE_ACTION_NUMERIC,
                                      HIPSPARSE_INDEX_BASE_ZERO,
                                      HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseCsr2cscEx2(h,
                                      4,
                                      4,
                                      4,
                                      d_val.data(),
                                      d_row_ptr.data(),
                                      d_col_ind.data(),
                                      d_out_val.data(),
                                      d_out_ptr.data(),
                                      d_out_ind.data(),
                                      HIP_C_16F,
                                      HIPSPARSE_ACTION_NUMERIC,
                                      HIPSPARSE_INDEX_BASE_ZERO,
                                      HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    INSTANTIATE_TEST_SUITE_P(
        pre_checkin,
        Csr2cscEx2InvalidArgs,
        ::testing::Values(HIP_R_32F, HIP_R_64F, HIP_C_32F, HIP_C_64F, HIP_R_8I));
} // namespace
