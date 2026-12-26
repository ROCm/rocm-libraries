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

#include "unit_test_extra_common.hpp"

using namespace extra_ut;
using namespace rocsparse_ut;

namespace
{
    constexpr auto I32  = rocsparse_indextype_i32;
    constexpr auto F32  = rocsparse_datatype_f32_r;
    constexpr auto ZB   = rocsparse_index_base_zero;
    constexpr auto COL  = rocsparse_order_column;
    constexpr auto NONE = rocsparse_operation_none;

    class LcovPass2Level3 : public HandleTest
    {
    };
} // namespace

TEST_F(LcovPass2Level3, SpmmMismatchedAlgAndFormat)
{
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    DevBuf<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
    DevBuf<int32_t> d_row(std::vector<int32_t>{0, 1});
    DevBuf<int32_t> d_col(std::vector<int32_t>{0, 1});
    DevBuf<float>   d_val(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
    ASSERT_TRUE(d_ptr.ptr && d_row.ptr && d_col.ptr && d_val.ptr);

    DnmatH matB, matC;
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matB.p, 2, 2, 2, d_val.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matC.p, 2, 2, 2, d_val.ptr, F32, COL),
              rocsparse_status_success);

    size_t buf_size = 0;

    // BELL format with non-BELL algorithms -> spmm_alg2bellmm_alg returns invalid_value
    {
        SpmatH matA;
        ASSERT_EQ(
            rocsparse_create_bell_descr(
                &matA.p, 2, 2, rocsparse_direction_row, 1, 1, d_col.ptr, d_val.ptr, I32, ZB, F32),
            rocsparse_status_success);
        for(rocsparse_spmm_alg alg :
            {rocsparse_spmm_alg_csr, rocsparse_spmm_alg_bsr, rocsparse_spmm_alg_coo_atomic})
        {
            EXPECT_EQ(rocsparse_spmm(handle,
                                     NONE,
                                     NONE,
                                     &alpha,
                                     matA.p,
                                     matB.p,
                                     &beta,
                                     matC.p,
                                     F32,
                                     alg,
                                     rocsparse_spmm_stage_buffer_size,
                                     &buf_size,
                                     nullptr),
                      rocsparse_status_invalid_value);
        }
    }

    // CSR and CSC formats with non-CSR algorithms -> spmm_alg2csrmm_alg returns invalid_value
    {
        SpmatH matA_csr, matA_csc;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &matA_csr.p, 2, 2, 2, d_ptr.ptr, d_col.ptr, d_val.ptr, I32, I32, ZB, F32),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_csc_descr(
                      &matA_csc.p, 2, 2, 2, d_ptr.ptr, d_row.ptr, d_val.ptr, I32, I32, ZB, F32),
                  rocsparse_status_success);
        for(rocsparse_spmm_alg alg :
            {rocsparse_spmm_alg_bell, rocsparse_spmm_alg_bsr, rocsparse_spmm_alg_coo_segmented})
        {
            EXPECT_EQ(rocsparse_spmm(handle,
                                     NONE,
                                     NONE,
                                     &alpha,
                                     matA_csr.p,
                                     matB.p,
                                     &beta,
                                     matC.p,
                                     F32,
                                     alg,
                                     rocsparse_spmm_stage_buffer_size,
                                     &buf_size,
                                     nullptr),
                      rocsparse_status_invalid_value);
            EXPECT_EQ(rocsparse_spmm(handle,
                                     NONE,
                                     NONE,
                                     &alpha,
                                     matA_csc.p,
                                     matB.p,
                                     &beta,
                                     matC.p,
                                     F32,
                                     alg,
                                     rocsparse_spmm_stage_buffer_size,
                                     &buf_size,
                                     nullptr),
                      rocsparse_status_invalid_value);
        }
    }

    // COO format with non-COO algorithms -> spmm_alg2coomm_alg returns invalid_value
    {
        SpmatH matA;
        ASSERT_EQ(rocsparse_create_coo_descr(
                      &matA.p, 2, 2, 2, d_row.ptr, d_col.ptr, d_val.ptr, I32, ZB, F32),
                  rocsparse_status_success);
        for(rocsparse_spmm_alg alg :
            {rocsparse_spmm_alg_csr, rocsparse_spmm_alg_bell, rocsparse_spmm_alg_bsr})
        {
            EXPECT_EQ(rocsparse_spmm(handle,
                                     NONE,
                                     NONE,
                                     &alpha,
                                     matA.p,
                                     matB.p,
                                     &beta,
                                     matC.p,
                                     F32,
                                     alg,
                                     rocsparse_spmm_stage_buffer_size,
                                     &buf_size,
                                     nullptr),
                      rocsparse_status_invalid_value);
        }
    }

    // BSR format with non-BSR algorithms -> spmm_alg2bsrmm_alg returns invalid_value
    {
        SpmatH matA;
        ASSERT_EQ(rocsparse_create_bsr_descr(&matA.p,
                                             2,
                                             2,
                                             2,
                                             rocsparse_direction_row,
                                             1,
                                             d_ptr.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             I32,
                                             I32,
                                             ZB,
                                             F32),
                  rocsparse_status_success);
        for(rocsparse_spmm_alg alg :
            {rocsparse_spmm_alg_csr, rocsparse_spmm_alg_bell, rocsparse_spmm_alg_coo_atomic})
        {
            EXPECT_EQ(rocsparse_spmm(handle,
                                     NONE,
                                     NONE,
                                     &alpha,
                                     matA.p,
                                     matB.p,
                                     &beta,
                                     matC.p,
                                     F32,
                                     alg,
                                     rocsparse_spmm_stage_buffer_size,
                                     &buf_size,
                                     nullptr),
                      rocsparse_status_invalid_value);
        }
    }
}
