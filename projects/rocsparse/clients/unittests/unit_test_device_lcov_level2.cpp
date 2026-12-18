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

#include "unit_test_utils.hpp"

#include "rocsparse_control.hpp"
#include "rocsparse_handle.hpp"
#include "rocsparse_mat_info.hpp"
#include "rocsparse_sptrsv_descr.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace rocsparse
{
    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_1(rocsparse_handle          handle,
                                                      rocsparse_direction       dir,
                                                      rocsparse_operation       trans,
                                                      rocsparse_int             mb,
                                                      rocsparse_int             nb,
                                                      rocsparse_int             nnzb,
                                                      const T*                  alpha,
                                                      const rocsparse_mat_descr descr,
                                                      const T*                  bsr_val,
                                                      const rocsparse_int*      bsr_row_ptr,
                                                      const rocsparse_int*      bsr_col_ind,
                                                      rocsparse_int             row_block_dim,
                                                      rocsparse_int             col_block_dim,
                                                      const T*                  x,
                                                      const T*                  beta,
                                                      T*                        y);

    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_2(rocsparse_handle          handle,
                                                      rocsparse_direction       dir,
                                                      rocsparse_operation       trans,
                                                      rocsparse_int             mb,
                                                      rocsparse_int             nb,
                                                      rocsparse_int             nnzb,
                                                      const T*                  alpha,
                                                      const rocsparse_mat_descr descr,
                                                      const T*                  bsr_val,
                                                      const rocsparse_int*      bsr_row_ptr,
                                                      const rocsparse_int*      bsr_col_ind,
                                                      rocsparse_int             row_block_dim,
                                                      rocsparse_int             col_block_dim,
                                                      const T*                  x,
                                                      const T*                  beta,
                                                      T*                        y);

    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_3(rocsparse_handle          handle,
                                                      rocsparse_direction       dir,
                                                      rocsparse_operation       trans,
                                                      rocsparse_int             mb,
                                                      rocsparse_int             nb,
                                                      rocsparse_int             nnzb,
                                                      const T*                  alpha,
                                                      const rocsparse_mat_descr descr,
                                                      const T*                  bsr_val,
                                                      const rocsparse_int*      bsr_row_ptr,
                                                      const rocsparse_int*      bsr_col_ind,
                                                      rocsparse_int             row_block_dim,
                                                      rocsparse_int             col_block_dim,
                                                      const T*                  x,
                                                      const T*                  beta,
                                                      T*                        y);

    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_4(rocsparse_handle          handle,
                                                      rocsparse_direction       dir,
                                                      rocsparse_operation       trans,
                                                      rocsparse_int             mb,
                                                      rocsparse_int             nb,
                                                      rocsparse_int             nnzb,
                                                      const T*                  alpha,
                                                      const rocsparse_mat_descr descr,
                                                      const T*                  bsr_val,
                                                      const rocsparse_int*      bsr_row_ptr,
                                                      const rocsparse_int*      bsr_col_ind,
                                                      rocsparse_int             row_block_dim,
                                                      rocsparse_int             col_block_dim,
                                                      const T*                  x,
                                                      const T*                  beta,
                                                      T*                        y);

    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_5_8(rocsparse_handle          handle,
                                                        rocsparse_direction       dir,
                                                        rocsparse_operation       trans,
                                                        rocsparse_int             mb,
                                                        rocsparse_int             nb,
                                                        rocsparse_int             nnzb,
                                                        const T*                  alpha,
                                                        const rocsparse_mat_descr descr,
                                                        const T*                  bsr_val,
                                                        const rocsparse_int*      bsr_row_ptr,
                                                        const rocsparse_int*      bsr_col_ind,
                                                        rocsparse_int             row_block_dim,
                                                        rocsparse_int             col_block_dim,
                                                        const T*                  x,
                                                        const T*                  beta,
                                                        T*                        y);

    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_9_12(rocsparse_handle          handle,
                                                         rocsparse_direction       dir,
                                                         rocsparse_operation       trans,
                                                         rocsparse_int             mb,
                                                         rocsparse_int             nb,
                                                         rocsparse_int             nnzb,
                                                         const T*                  alpha,
                                                         const rocsparse_mat_descr descr,
                                                         const T*                  bsr_val,
                                                         const rocsparse_int*      bsr_row_ptr,
                                                         const rocsparse_int*      bsr_col_ind,
                                                         rocsparse_int             row_block_dim,
                                                         rocsparse_int             col_block_dim,
                                                         const T*                  x,
                                                         const T*                  beta,
                                                         T*                        y);

    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_13_16(rocsparse_handle          handle,
                                                          rocsparse_direction       dir,
                                                          rocsparse_operation       trans,
                                                          rocsparse_int             mb,
                                                          rocsparse_int             nb,
                                                          rocsparse_int             nnzb,
                                                          const T*                  alpha,
                                                          const rocsparse_mat_descr descr,
                                                          const T*                  bsr_val,
                                                          const rocsparse_int*      bsr_row_ptr,
                                                          const rocsparse_int*      bsr_col_ind,
                                                          rocsparse_int             row_block_dim,
                                                          rocsparse_int             col_block_dim,
                                                          const T*                  x,
                                                          const T*                  beta,
                                                          T*                        y);

    template <typename T>
    rocsparse_status gebsrmv_template_row_block_dim_17_inf(rocsparse_handle          handle,
                                                           rocsparse_direction       dir,
                                                           rocsparse_operation       trans,
                                                           rocsparse_int             mb,
                                                           rocsparse_int             nb,
                                                           rocsparse_int             nnzb,
                                                           const T*                  alpha,
                                                           const rocsparse_mat_descr descr,
                                                           const T*                  bsr_val,
                                                           const rocsparse_int*      bsr_row_ptr,
                                                           const rocsparse_int*      bsr_col_ind,
                                                           rocsparse_int             row_block_dim,
                                                           rocsparse_int             col_block_dim,
                                                           const T*                  x,
                                                           const T*                  beta,
                                                           T*                        y);
} // namespace rocsparse

namespace
{
    using rocsparse_ut::device_vector;

    struct LcovLevel2 : public rocsparse_ut::HandleTest
    {
    };

    struct SptrsvDescrAccess : _rocsparse_sptrsv_descr
    {
        void set_fmt(rocsparse_format f)
        {
            this->m_format = f;
        }
        rocsparse_format get_fmt() const
        {
            return this->m_format;
        }
    };

    // Covers the "invalid precision configuration" dispatch else-branches in:
    //   rocsparse_bsrmv.cpp, rocsparse_bsrmv_analysis.cpp,
    //   rocsparse_coomv.cpp, rocsparse_coomv_analysis.cpp,
    //   rocsparse_coomv_aos.cpp,
    //   rocsparse_cscmv.cpp, rocsparse_cscmv_analysis.cpp,
    //   rocsparse_csrmv.cpp, rocsparse_csrmv_analysis.cpp,
    //   rocsparse_ellmv.cpp, rocsparse_sellmv.cpp.
    TEST_F(LcovLevel2, MvAndAnalysisDispatchInvalidPrecision)
    {
        constexpr int64_t n = 2;
        device_vector<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
        device_vector<int32_t> d_ind(std::vector<int32_t>{0, 1});
        device_vector<int32_t> d_aos_ind(std::vector<int32_t>{0, 0, 1, 1});
        device_vector<float>   d_val_f32(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
        device_vector<uint8_t> d_val_u8(std::vector<uint8_t>{1, 1, 1, 1});
        device_vector<double>  d_x_f64(std::vector<double>{1.0, 2.0});
        device_vector<float>   d_x_f32(std::vector<float>{1.0f, 2.0f});
        device_vector<float>   d_y_f32(std::vector<float>{0.0f, 0.0f});

        rocsparse_dnvec_descr x_f64 = nullptr, x_f32 = nullptr, y_f32 = nullptr;
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x_f64, n, d_x_f64.ptr, rocsparse_datatype_f64_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x_f32, n, d_x_f32.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y_f32, n, d_y_f32.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const float alpha = 1.0f;
        const float beta  = 0.0f;
        size_t      bsz   = 0;
        char        buf[16];

        // 1. CSR: csrmv dispatch miss (f32 A, f64 x, f32 y, f32 compute) + csrmv_analysis miss (u8 A)
        {
            rocsparse_spmat_descr csr_f32 = nullptr, csr_u8 = nullptr;
            ASSERT_EQ(rocsparse_create_csr_descr(&csr_f32,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ptr.ptr,
                                                 d_ind.ptr,
                                                 d_val_f32.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     csr_f32,
                                     x_f64,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_csr_rowsplit,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            ASSERT_EQ(rocsparse_create_csr_descr(&csr_u8,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ptr.ptr,
                                                 d_ind.ptr,
                                                 d_val_u8.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_u8_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     csr_u8,
                                     x_f32,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_csr_adaptive,
                                     rocsparse_spmv_stage_preprocess,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            EXPECT_EQ(rocsparse_destroy_spmat_descr(csr_f32), rocsparse_status_success);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(csr_u8), rocsparse_status_success);
        }

        // 2. CSC: cscmv dispatch miss + cscmv_analysis miss
        {
            rocsparse_spmat_descr csc_f32 = nullptr, csc_u8 = nullptr;
            ASSERT_EQ(rocsparse_create_csc_descr(&csc_f32,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ptr.ptr,
                                                 d_ind.ptr,
                                                 d_val_f32.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     csc_f32,
                                     x_f64,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_csr_rowsplit,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            ASSERT_EQ(rocsparse_create_csc_descr(&csc_u8,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ptr.ptr,
                                                 d_ind.ptr,
                                                 d_val_u8.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_u8_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     csc_u8,
                                     x_f32,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_csr_adaptive,
                                     rocsparse_spmv_stage_preprocess,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            EXPECT_EQ(rocsparse_destroy_spmat_descr(csc_f32), rocsparse_status_success);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(csc_u8), rocsparse_status_success);
        }

        // 3. BSR: bsrmv dispatch miss + bsrmv_analysis miss
        {
            rocsparse_spmat_descr bsr_f32 = nullptr, bsr_u8 = nullptr;
            ASSERT_EQ(rocsparse_create_bsr_descr(&bsr_f32,
                                                 n,
                                                 n,
                                                 2,
                                                 rocsparse_direction_row,
                                                 1,
                                                 d_ptr.ptr,
                                                 d_ind.ptr,
                                                 d_val_f32.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     bsr_f32,
                                     x_f64,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_bsr,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            ASSERT_EQ(rocsparse_create_bsr_descr(&bsr_u8,
                                                 n,
                                                 n,
                                                 2,
                                                 rocsparse_direction_row,
                                                 1,
                                                 d_ptr.ptr,
                                                 d_ind.ptr,
                                                 d_val_u8.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_u8_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     bsr_u8,
                                     x_f32,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_bsr,
                                     rocsparse_spmv_stage_preprocess,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            EXPECT_EQ(rocsparse_destroy_spmat_descr(bsr_f32), rocsparse_status_success);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(bsr_u8), rocsparse_status_success);
        }

        // 4. COO: coomv dispatch miss + coomv_analysis miss
        {
            rocsparse_spmat_descr coo_f32 = nullptr, coo_u8 = nullptr;
            ASSERT_EQ(rocsparse_create_coo_descr(&coo_f32,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ind.ptr,
                                                 d_ind.ptr,
                                                 d_val_f32.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     coo_f32,
                                     x_f64,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_coo,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            ASSERT_EQ(rocsparse_create_coo_descr(&coo_u8,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ind.ptr,
                                                 d_ind.ptr,
                                                 d_val_u8.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_u8_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     coo_u8,
                                     x_f32,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_coo,
                                     rocsparse_spmv_stage_preprocess,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);

            EXPECT_EQ(rocsparse_destroy_spmat_descr(coo_f32), rocsparse_status_success);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(coo_u8), rocsparse_status_success);
        }

        // 5. COO AOS: coomv_aos dispatch miss
        {
            rocsparse_spmat_descr aos_f32 = nullptr;
            ASSERT_EQ(rocsparse_create_coo_aos_descr(&aos_f32,
                                                     n,
                                                     n,
                                                     2,
                                                     d_aos_ind.ptr,
                                                     d_val_f32.ptr,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_index_base_zero,
                                                     rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     aos_f32,
                                     x_f64,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_coo,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(aos_f32), rocsparse_status_success);
        }

        // 6. ELL: ellmv dispatch miss
        {
            rocsparse_spmat_descr ell_f32 = nullptr;
            ASSERT_EQ(rocsparse_create_ell_descr(&ell_f32,
                                                 n,
                                                 n,
                                                 d_ind.ptr,
                                                 d_val_f32.ptr,
                                                 1,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     ell_f32,
                                     x_f64,
                                     &beta,
                                     y_f32,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_ell,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     buf),
                      rocsparse_status_invalid_value);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(ell_f32), rocsparse_status_success);
        }

        // 7. SELL: sellmv dispatch miss via rocsparse_v2_spmv
        {
            device_vector<int32_t> d_slice_offsets(std::vector<int32_t>{0, 2});
            rocsparse_spmat_descr  sell_f32 = nullptr;
            ASSERT_EQ(rocsparse_create_sell_descr(&sell_f32,
                                                  n,
                                                  n,
                                                  2,
                                                  2,
                                                  2,
                                                  d_slice_offsets.ptr,
                                                  d_ind.ptr,
                                                  d_val_f32.ptr,
                                                  rocsparse_indextype_i32,
                                                  rocsparse_indextype_i32,
                                                  rocsparse_index_base_zero,
                                                  rocsparse_datatype_f32_r),
                      rocsparse_status_success);

            rocsparse_spmv_descr spmv_descr = nullptr;
            ASSERT_EQ(rocsparse_create_spmv_descr(&spmv_descr), rocsparse_status_success);
            const rocsparse_spmv_alg  alg = rocsparse_spmv_alg_sell;
            const rocsparse_operation op  = rocsparse_operation_none;
            const rocsparse_datatype  dt  = rocsparse_datatype_f32_r;
            ASSERT_EQ(rocsparse_spmv_set_input(
                          handle, spmv_descr, rocsparse_spmv_input_alg, &alg, sizeof(alg), nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(
                rocsparse_spmv_set_input(
                    handle, spmv_descr, rocsparse_spmv_input_operation, &op, sizeof(op), nullptr),
                rocsparse_status_success);
            ASSERT_EQ(rocsparse_spmv_set_input(handle,
                                               spmv_descr,
                                               rocsparse_spmv_input_scalar_datatype,
                                               &dt,
                                               sizeof(dt),
                                               nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_spmv_set_input(handle,
                                               spmv_descr,
                                               rocsparse_spmv_input_compute_datatype,
                                               &dt,
                                               sizeof(dt),
                                               nullptr),
                      rocsparse_status_success);

            size_t analysis_bsz = 0;
            ASSERT_EQ(rocsparse_v2_spmv_buffer_size(handle,
                                                    spmv_descr,
                                                    sell_f32,
                                                    x_f64,
                                                    y_f32,
                                                    rocsparse_v2_spmv_stage_analysis,
                                                    &analysis_bsz,
                                                    nullptr),
                      rocsparse_status_success);
            void* sell_buf = nullptr;
            device_vector<char> d_sell_buf(analysis_bsz > 0 ? analysis_bsz : 1);
            if(analysis_bsz > 0)
            {
                sell_buf = d_sell_buf.ptr;
            }
            ASSERT_EQ(rocsparse_v2_spmv(handle,
                                        spmv_descr,
                                        &alpha,
                                        sell_f32,
                                        x_f64,
                                        &beta,
                                        y_f32,
                                        rocsparse_v2_spmv_stage_analysis,
                                        analysis_bsz,
                                        sell_buf,
                                        nullptr),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_v2_spmv(handle,
                                        spmv_descr,
                                        &alpha,
                                        sell_f32,
                                        x_f64,
                                        &beta,
                                        y_f32,
                                        rocsparse_v2_spmv_stage_compute,
                                        analysis_bsz,
                                        sell_buf,
                                        nullptr),
                      rocsparse_status_invalid_value);

            EXPECT_EQ(rocsparse_destroy_spmv_descr(spmv_descr), rocsparse_status_success);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(sell_f32), rocsparse_status_success);
        }

        EXPECT_EQ(rocsparse_destroy_dnvec_descr(x_f64), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(x_f32), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(y_f32), rocsparse_status_success);
    }

    // Covers:
    //   rocsparse_csrmv_template_adaptive.cpp (hermitian -> not_implemented)
    //   rocsparse_csrmv_template_lrb.cpp      (hermitian -> not_implemented)
    //   rocsparse_csrmv_template_rowsplit.cpp (hermitian -> not_implemented)
    //   rocsparse_csrmv_template_nnzsplit.cpp (mismatched col indextype -> internal_error)
    TEST_F(LcovLevel2, CsrmvTemplateGuards)
    {
        constexpr int64_t      n = 4;
        device_vector<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2, 3, 4});
        device_vector<int32_t> d_col32(std::vector<int32_t>{0, 1, 2, 3});
        device_vector<int64_t> d_col64(std::vector<int64_t>{0, 1, 2, 3});
        device_vector<float>   d_val(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
        device_vector<float>   d_x(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
        device_vector<float>   d_y(std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f});

        rocsparse_dnvec_descr x = nullptr, y = nullptr;
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x, n, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y, n, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const float alpha = 1.0f;
        const float beta  = 0.0f;

        auto run_hermitian_guard = [&](rocsparse_spmv_alg alg) {
            rocsparse_spmat_descr mat = nullptr;
            ASSERT_EQ(rocsparse_create_csr_descr(&mat,
                                                 n,
                                                 n,
                                                 4,
                                                 d_ptr.ptr,
                                                 d_col32.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            size_t bsz = 0;
            ASSERT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     mat,
                                     x,
                                     &beta,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     alg,
                                     rocsparse_spmv_stage_buffer_size,
                                     &bsz,
                                     nullptr),
                      rocsparse_status_success);
            device_vector<char> d_buf(bsz > 0 ? bsz : 1);
            ASSERT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     mat,
                                     x,
                                     &beta,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     alg,
                                     rocsparse_spmv_stage_preprocess,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_success);

            mat->descr->type = rocsparse_matrix_type_hermitian;
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     mat,
                                     x,
                                     &beta,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     alg,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_not_implemented);
            mat->descr->type = rocsparse_matrix_type_general;

            EXPECT_EQ(rocsparse_destroy_spmat_descr(mat), rocsparse_status_success);
        };

        run_hermitian_guard(rocsparse_spmv_alg_csr_adaptive);
        run_hermitian_guard(rocsparse_spmv_alg_csr_lrb);
        run_hermitian_guard(rocsparse_spmv_alg_csr_rowsplit);

        // nnzsplit mismatched column index type
        {
            device_vector<int64_t> d_ptr64(std::vector<int64_t>{0, 1, 2, 3, 4});
            rocsparse_spmat_descr  mat = nullptr;
            ASSERT_EQ(rocsparse_create_csr_descr(&mat,
                                                 n,
                                                 n,
                                                 4,
                                                 d_ptr64.ptr,
                                                 d_col64.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i64,
                                                 rocsparse_indextype_i64,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            size_t bsz = 0;
            ASSERT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     mat,
                                     x,
                                     &beta,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_csr_nnzsplit,
                                     rocsparse_spmv_stage_buffer_size,
                                     &bsz,
                                     nullptr),
                      rocsparse_status_success);
            device_vector<char> d_buf(bsz > 0 ? bsz : 1);
            ASSERT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     mat,
                                     x,
                                     &beta,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_csr_nnzsplit,
                                     rocsparse_spmv_stage_preprocess,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_success);

            mat->col_type = rocsparse_indextype_i32;
            EXPECT_EQ(rocsparse_spmv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     mat,
                                     x,
                                     &beta,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spmv_alg_csr_nnzsplit,
                                     rocsparse_spmv_stage_compute,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_internal_error);
            mat->col_type = rocsparse_indextype_i64;

            EXPECT_EQ(rocsparse_destroy_spmat_descr(mat), rocsparse_status_success);
        }

        EXPECT_EQ(rocsparse_destroy_dnvec_descr(x), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(y), rocsparse_status_success);
    }

    // Covers:
    //   rocsparse_csrsv_solve_kernels.cpp (s_kernel_dispatch miss -> invalid_value)
    //   rocsparse_ellsv_solve.cpp         (launch == nullptr -> not_implemented)
    //   rocsparse_spsv.cpp                (bsr -> not_implemented, invalid format -> invalid_value)
    TEST_F(LcovLevel2, SpsvCsrsvEllsvGuards)
    {
        constexpr int64_t      n = 2;
        device_vector<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
        device_vector<int32_t> d_col(std::vector<int32_t>{0, 1});
        device_vector<float>   d_val(std::vector<float>{2.0f, 3.0f});
        device_vector<float>   d_x(std::vector<float>{2.0f, 6.0f});
        device_vector<float>   d_y(std::vector<float>{0.0f, 0.0f});

        rocsparse_dnvec_descr x = nullptr, y = nullptr;
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x, n, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y, n, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const float alpha = 1.0f;

        // 1. CSR spsv: preprocess f32, then mutate datatype to i8_r for compute -> csrsv_launch_kernel_find miss
        {
            rocsparse_spmat_descr csr = nullptr;
            ASSERT_EQ(rocsparse_create_csr_descr(&csr,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ptr.ptr,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            size_t bsz = 0;
            ASSERT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     csr,
                                     x,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_buffer_size,
                                     &bsz,
                                     nullptr),
                      rocsparse_status_success);
            device_vector<char> d_buf(bsz > 0 ? bsz : 1);
            ASSERT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     csr,
                                     x,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_preprocess,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_success);

            csr->data_type = rocsparse_datatype_i8_r;
            x->data_type   = rocsparse_datatype_i8_r;
            y->data_type   = rocsparse_datatype_i8_r;
            const int8_t alpha_i8 = 1;
            EXPECT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha_i8,
                                     csr,
                                     x,
                                     y,
                                     rocsparse_datatype_i8_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_compute,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_invalid_value);
            csr->data_type = rocsparse_datatype_f32_r;
            x->data_type   = rocsparse_datatype_f32_r;
            y->data_type   = rocsparse_datatype_f32_r;

            // spsv invalid format fallthrough
            const rocsparse_format saved_fmt = csr->format;
            csr->format                      = static_cast<rocsparse_format>(99);
            EXPECT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     csr,
                                     x,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_buffer_size,
                                     &bsz,
                                     nullptr),
                      rocsparse_status_invalid_value);
            csr->format = saved_fmt;

            EXPECT_EQ(rocsparse_destroy_spmat_descr(csr), rocsparse_status_success);
        }

        // 2. ELL spsv: u16 col_type in ellsv_analysis + i8_r in ellsv_solve
        {
            rocsparse_spmat_descr ell = nullptr;
            ASSERT_EQ(rocsparse_create_ell_descr(&ell,
                                                 n,
                                                 n,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 1,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            size_t bsz = 0;
            ASSERT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     ell,
                                     x,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_buffer_size,
                                     &bsz,
                                     nullptr),
                      rocsparse_status_success);
            device_vector<char> d_buf(bsz > 0 ? bsz : 1);

            // Preprocess, then i8_r in ellsv_solve
            ASSERT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     ell,
                                     x,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_preprocess,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_success);

            ell->data_type        = rocsparse_datatype_i8_r;
            x->data_type          = rocsparse_datatype_i8_r;
            y->data_type          = rocsparse_datatype_i8_r;
            const int8_t alpha_i8 = 1;
            EXPECT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha_i8,
                                     ell,
                                     x,
                                     y,
                                     rocsparse_datatype_i8_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_compute,
                                     &bsz,
                                     d_buf.ptr),
                      rocsparse_status_not_implemented);
            ell->data_type = rocsparse_datatype_f32_r;
            x->data_type   = rocsparse_datatype_f32_r;
            y->data_type   = rocsparse_datatype_f32_r;

            EXPECT_EQ(rocsparse_destroy_spmat_descr(ell), rocsparse_status_success);
        }

        // 3. BSR spsv -> not_implemented
        {
            rocsparse_spmat_descr bsr = nullptr;
            ASSERT_EQ(rocsparse_create_bsr_descr(&bsr,
                                                 n,
                                                 n,
                                                 2,
                                                 rocsparse_direction_row,
                                                 1,
                                                 d_ptr.ptr,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            size_t bsz = 0;
            EXPECT_EQ(rocsparse_spsv(handle,
                                     rocsparse_operation_none,
                                     &alpha,
                                     bsr,
                                     x,
                                     y,
                                     rocsparse_datatype_f32_r,
                                     rocsparse_spsv_alg_default,
                                     rocsparse_spsv_stage_buffer_size,
                                     &bsz,
                                     nullptr),
                      rocsparse_status_not_implemented);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(bsr), rocsparse_status_success);
        }

        EXPECT_EQ(rocsparse_destroy_dnvec_descr(x), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(y), rocsparse_status_success);
    }

    // Covers rocsparse_spitsv.cpp:
    //   format != csr -> not_implemented
    //   f16_r compute_type -> not_implemented
    //   init == false -> not_initialized
    //   batch_count != 1 -> not_implemented
    TEST_F(LcovLevel2, SpitsvGuards)
    {
        constexpr int64_t      n = 2;
        device_vector<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
        device_vector<int32_t> d_col(std::vector<int32_t>{0, 1});
        device_vector<float>   d_val(std::vector<float>{2.0f, 3.0f});
        device_vector<float>   d_x(std::vector<float>{2.0f, 6.0f});
        device_vector<float>   d_y(std::vector<float>{0.0f, 0.0f});

        rocsparse_dnvec_descr x = nullptr, y = nullptr;
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x, n, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y, n, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        rocsparse_int nmaxiter = 10;
        const float   tol      = 1e-4f;
        const float   alpha    = 1.0f;
        size_t        bsz      = 0;

        // 1. Non-CSR format (COO) -> not_implemented
        {
            rocsparse_spmat_descr coo = nullptr;
            ASSERT_EQ(rocsparse_create_coo_descr(&coo,
                                                 n,
                                                 n,
                                                 2,
                                                 d_col.ptr,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spitsv(handle,
                                       &nmaxiter,
                                       &tol,
                                       nullptr,
                                       rocsparse_operation_none,
                                       &alpha,
                                       coo,
                                       x,
                                       y,
                                       rocsparse_datatype_f32_r,
                                       rocsparse_spitsv_alg_default,
                                       rocsparse_spitsv_stage_buffer_size,
                                       &bsz,
                                       nullptr),
                      rocsparse_status_not_implemented);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(coo), rocsparse_status_success);
        }

        // 2. CSR guards: init == false, batch_count != 1, unsupported datatype (f16_r)
        {
            rocsparse_spmat_descr csr = nullptr;
            ASSERT_EQ(rocsparse_create_csr_descr(&csr,
                                                 n,
                                                 n,
                                                 2,
                                                 d_ptr.ptr,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);

            csr->init = false;
            EXPECT_EQ(rocsparse_spitsv(handle,
                                       &nmaxiter,
                                       &tol,
                                       nullptr,
                                       rocsparse_operation_none,
                                       &alpha,
                                       csr,
                                       x,
                                       y,
                                       rocsparse_datatype_f32_r,
                                       rocsparse_spitsv_alg_default,
                                       rocsparse_spitsv_stage_buffer_size,
                                       &bsz,
                                       nullptr),
                      rocsparse_status_not_initialized);
            csr->init = true;

            csr->batch_count = 2;
            EXPECT_EQ(rocsparse_spitsv(handle,
                                       &nmaxiter,
                                       &tol,
                                       nullptr,
                                       rocsparse_operation_none,
                                       &alpha,
                                       csr,
                                       x,
                                       y,
                                       rocsparse_datatype_f32_r,
                                       rocsparse_spitsv_alg_default,
                                       rocsparse_spitsv_stage_buffer_size,
                                       &bsz,
                                       nullptr),
                      rocsparse_status_not_implemented);
            csr->batch_count = 1;

            csr->data_type = rocsparse_datatype_f16_r;
            x->data_type   = rocsparse_datatype_f16_r;
            y->data_type   = rocsparse_datatype_f16_r;
            EXPECT_EQ(rocsparse_spitsv(handle,
                                       &nmaxiter,
                                       &tol,
                                       nullptr,
                                       rocsparse_operation_none,
                                       &alpha,
                                       csr,
                                       x,
                                       y,
                                       rocsparse_datatype_f16_r,
                                       rocsparse_spitsv_alg_default,
                                       rocsparse_spitsv_stage_buffer_size,
                                       &bsz,
                                       nullptr),
                      rocsparse_status_not_implemented);
            csr->data_type = rocsparse_datatype_f32_r;
            x->data_type   = rocsparse_datatype_f32_r;
            y->data_type   = rocsparse_datatype_f32_r;

            EXPECT_EQ(rocsparse_destroy_spmat_descr(csr), rocsparse_status_success);
        }

        EXPECT_EQ(rocsparse_destroy_dnvec_descr(x), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(y), rocsparse_status_success);
    }

    // Covers rocsparse_sptrsv.cpp:
    //   get_output with bsr format -> not_implemented
    //   sptrsv_buffer_size(analysis) with bsr -> not_implemented, invalid format -> invalid_value
    //   sptrsv(analysis) with bsr -> not_implemented
    //   sptrsv(compute) diagonal solve with coo -> not_implemented
    TEST_F(LcovLevel2, SptrsvGuards)
    {
        constexpr int64_t      n = 2;
        device_vector<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
        device_vector<int32_t> d_col(std::vector<int32_t>{0, 1});
        device_vector<float>   d_val(std::vector<float>{2.0f, 3.0f});
        device_vector<float>   d_x(std::vector<float>{2.0f, 6.0f});
        device_vector<float>   d_y(std::vector<float>{0.0f, 0.0f});

        rocsparse_dnvec_descr x = nullptr, y = nullptr;
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x, n, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y, n, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const float alpha = 1.0f;

        auto configure_sptrsv = [&](rocsparse_sptrsv_descr descr) {
            const rocsparse_sptrsv_alg      alg = rocsparse_sptrsv_alg_default;
            const rocsparse_operation       op  = rocsparse_operation_none;
            const rocsparse_datatype        dt  = rocsparse_datatype_f32_r;
            const rocsparse_analysis_policy ap  = rocsparse_analysis_policy_force;
            const void*                     aptr = &alpha;
            ASSERT_EQ(rocsparse_sptrsv_set_input(
                          handle, descr, rocsparse_sptrsv_input_alg, &alg, sizeof(alg), nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sptrsv_set_input(
                          handle, descr, rocsparse_sptrsv_input_operation, &op, sizeof(op), nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sptrsv_set_input(
                          handle, descr, rocsparse_sptrsv_input_scalar_datatype, &dt, sizeof(dt), nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sptrsv_set_input(
                          handle, descr, rocsparse_sptrsv_input_compute_datatype, &dt, sizeof(dt), nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sptrsv_set_input(
                          handle, descr, rocsparse_sptrsv_input_analysis_policy, &ap, sizeof(ap), nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sptrsv_set_input(
                          handle, descr, rocsparse_sptrsv_input_scalar_alpha, aptr, sizeof(aptr), nullptr),
                      rocsparse_status_success);
        };

        // 1. BSR: buffer_size(analysis), invalid format buffer_size(analysis), sptrsv(analysis), get_output
        {
            rocsparse_spmat_descr bsr = nullptr;
            ASSERT_EQ(rocsparse_create_bsr_descr(&bsr,
                                                 n,
                                                 n,
                                                 2,
                                                 rocsparse_direction_row,
                                                 1,
                                                 d_ptr.ptr,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            rocsparse_sptrsv_descr descr = nullptr;
            ASSERT_EQ(rocsparse_create_sptrsv_descr(&descr), rocsparse_status_success);
            configure_sptrsv(descr);

            size_t bsz = 0;
            EXPECT_EQ(rocsparse_sptrsv_buffer_size(handle,
                                                   descr,
                                                   bsr,
                                                   x,
                                                   y,
                                                   rocsparse_sptrsv_stage_analysis,
                                                   &bsz,
                                                   nullptr),
                      rocsparse_status_not_implemented);

            const rocsparse_format saved_fmt = bsr->format;
            bsr->format                      = static_cast<rocsparse_format>(99);
            EXPECT_EQ(rocsparse_sptrsv_buffer_size(handle,
                                                   descr,
                                                   bsr,
                                                   x,
                                                   y,
                                                   rocsparse_sptrsv_stage_analysis,
                                                   &bsz,
                                                   nullptr),
                      rocsparse_status_invalid_value);
            bsr->format = saved_fmt;

            char buf[16];
            EXPECT_EQ(rocsparse_sptrsv(handle,
                                       descr,
                                       bsr,
                                       x,
                                       y,
                                       rocsparse_sptrsv_stage_analysis,
                                       sizeof(buf),
                                       buf,
                                       nullptr),
                      rocsparse_status_not_implemented);

            auto*                  acc      = static_cast<SptrsvDescrAccess*>(descr);
            const rocsparse_format orig_fmt = acc->get_fmt();
            acc->set_fmt(rocsparse_format_bsr);
            int64_t zero_pos = -1;
            EXPECT_EQ(rocsparse_sptrsv_get_output(handle,
                                                  descr,
                                                  rocsparse_sptrsv_output_zero_pivot_position,
                                                  &zero_pos,
                                                  sizeof(zero_pos),
                                                  nullptr),
                      rocsparse_status_not_implemented);
            acc->set_fmt(orig_fmt);

            EXPECT_EQ(rocsparse_destroy_sptrsv_descr(descr), rocsparse_status_success);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(bsr), rocsparse_status_success);
        }

        // 2. COO diagonal solve mode in sptrsv(compute) -> not_implemented
        {
            rocsparse_spmat_descr coo = nullptr;
            ASSERT_EQ(rocsparse_create_coo_descr(&coo,
                                                 n,
                                                 n,
                                                 2,
                                                 d_col.ptr,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
            rocsparse_sptrsv_descr descr = nullptr;
            ASSERT_EQ(rocsparse_create_sptrsv_descr(&descr), rocsparse_status_success);
            configure_sptrsv(descr);

            size_t bsz_a = 0, bsz_c = 0;
            ASSERT_EQ(rocsparse_sptrsv_buffer_size(handle,
                                                   descr,
                                                   coo,
                                                   x,
                                                   y,
                                                   rocsparse_sptrsv_stage_analysis,
                                                   &bsz_a,
                                                   nullptr),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sptrsv_buffer_size(handle,
                                                   descr,
                                                   coo,
                                                   x,
                                                   y,
                                                   rocsparse_sptrsv_stage_compute,
                                                   &bsz_c,
                                                   nullptr),
                      rocsparse_status_success);
            device_vector<char> d_buf(std::max<size_t>({bsz_a, bsz_c, 16}));
            ASSERT_EQ(rocsparse_sptrsv(handle,
                                       descr,
                                       coo,
                                       x,
                                       y,
                                       rocsparse_sptrsv_stage_analysis,
                                       bsz_a,
                                       d_buf.ptr,
                                       nullptr),
                      rocsparse_status_success);

            const rocsparse_solve_mode sm = rocsparse_solve_mode_diagonal;
            ASSERT_EQ(rocsparse_sptrsv_set_input(
                          handle, descr, rocsparse_sptrsv_input_solve_mode, &sm, sizeof(sm), nullptr),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_sptrsv(handle,
                                       descr,
                                       coo,
                                       x,
                                       y,
                                       rocsparse_sptrsv_stage_compute,
                                       bsz_c,
                                       d_buf.ptr,
                                       nullptr),
                      rocsparse_status_not_implemented);

            EXPECT_EQ(rocsparse_destroy_sptrsv_descr(descr), rocsparse_status_success);
            EXPECT_EQ(rocsparse_destroy_spmat_descr(coo), rocsparse_status_success);
        }

        EXPECT_EQ(rocsparse_destroy_dnvec_descr(x), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(y), rocsparse_status_success);
    }

    // Covers all 12 LCOV_EXCL blocks in rocsparse_gebsrmv_template_row_block_dim_*.cpp:
    //   - trans != rocsparse_operation_none -> not_implemented in all 8 files
    //   - square 5x5, 6x6, 7x7, 8x8 kernels in row_block_dim_5_8.cpp
    TEST_F(LcovLevel2, GebsrmvTemplateInternalBranches)
    {
        rocsparse_mat_descr descr = nullptr;
        ASSERT_EQ(rocsparse_create_mat_descr(&descr), rocsparse_status_success);

        device_vector<rocsparse_int> d_row_ptr(std::vector<rocsparse_int>{0, 1});
        device_vector<rocsparse_int> d_col_ind(std::vector<rocsparse_int>{0});
        device_vector<float>         d_val(std::vector<float>(64, 1.0f));
        device_vector<float>         d_x(std::vector<float>(17, 1.0f));
        device_vector<float>         d_y(std::vector<float>(17, 0.0f));

        const float alpha = 1.0f;
        const float beta  = 0.0f;

        // trans != rocsparse_operation_none across all 8 row_block_dim specializations
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_1<float>(handle,
                                                                     rocsparse_direction_row,
                                                                     rocsparse_operation_transpose,
                                                                     1,
                                                                     1,
                                                                     1,
                                                                     &alpha,
                                                                     descr,
                                                                     d_val.ptr,
                                                                     d_row_ptr.ptr,
                                                                     d_col_ind.ptr,
                                                                     1,
                                                                     2,
                                                                     d_x.ptr,
                                                                     &beta,
                                                                     d_y.ptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_2<float>(handle,
                                                                     rocsparse_direction_row,
                                                                     rocsparse_operation_transpose,
                                                                     1,
                                                                     1,
                                                                     1,
                                                                     &alpha,
                                                                     descr,
                                                                     d_val.ptr,
                                                                     d_row_ptr.ptr,
                                                                     d_col_ind.ptr,
                                                                     2,
                                                                     3,
                                                                     d_x.ptr,
                                                                     &beta,
                                                                     d_y.ptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_3<float>(handle,
                                                                     rocsparse_direction_row,
                                                                     rocsparse_operation_transpose,
                                                                     1,
                                                                     1,
                                                                     1,
                                                                     &alpha,
                                                                     descr,
                                                                     d_val.ptr,
                                                                     d_row_ptr.ptr,
                                                                     d_col_ind.ptr,
                                                                     3,
                                                                     4,
                                                                     d_x.ptr,
                                                                     &beta,
                                                                     d_y.ptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_4<float>(handle,
                                                                     rocsparse_direction_row,
                                                                     rocsparse_operation_transpose,
                                                                     1,
                                                                     1,
                                                                     1,
                                                                     &alpha,
                                                                     descr,
                                                                     d_val.ptr,
                                                                     d_row_ptr.ptr,
                                                                     d_col_ind.ptr,
                                                                     4,
                                                                     5,
                                                                     d_x.ptr,
                                                                     &beta,
                                                                     d_y.ptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_5_8<float>(handle,
                                                                       rocsparse_direction_row,
                                                                       rocsparse_operation_transpose,
                                                                       1,
                                                                       1,
                                                                       1,
                                                                       &alpha,
                                                                       descr,
                                                                       d_val.ptr,
                                                                       d_row_ptr.ptr,
                                                                       d_col_ind.ptr,
                                                                       5,
                                                                       6,
                                                                       d_x.ptr,
                                                                       &beta,
                                                                       d_y.ptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_9_12<float>(handle,
                                                                        rocsparse_direction_row,
                                                                        rocsparse_operation_transpose,
                                                                        1,
                                                                        1,
                                                                        1,
                                                                        &alpha,
                                                                        descr,
                                                                        d_val.ptr,
                                                                        d_row_ptr.ptr,
                                                                        d_col_ind.ptr,
                                                                        9,
                                                                        10,
                                                                        d_x.ptr,
                                                                        &beta,
                                                                        d_y.ptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_13_16<float>(handle,
                                                                         rocsparse_direction_row,
                                                                         rocsparse_operation_transpose,
                                                                         1,
                                                                         1,
                                                                         1,
                                                                         &alpha,
                                                                         descr,
                                                                         d_val.ptr,
                                                                         d_row_ptr.ptr,
                                                                         d_col_ind.ptr,
                                                                         13,
                                                                         14,
                                                                         d_x.ptr,
                                                                         &beta,
                                                                         d_y.ptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_17_inf<float>(handle,
                                                                          rocsparse_direction_row,
                                                                          rocsparse_operation_transpose,
                                                                          1,
                                                                          1,
                                                                          1,
                                                                          &alpha,
                                                                          descr,
                                                                          d_val.ptr,
                                                                          d_row_ptr.ptr,
                                                                          d_col_ind.ptr,
                                                                          17,
                                                                          18,
                                                                          d_x.ptr,
                                                                          &beta,
                                                                          d_y.ptr),
                  rocsparse_status_not_implemented);

        // Square 5x5, 6x6, 7x7, 8x8 kernels in row_block_dim_5_8 (bypassed by bsrmv hook in public API)
        for(rocsparse_int dim : {5, 6, 7, 8})
        {
            EXPECT_EQ(rocsparse::gebsrmv_template_row_block_dim_5_8<float>(handle,
                                                                           rocsparse_direction_row,
                                                                           rocsparse_operation_none,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           &alpha,
                                                                           descr,
                                                                           d_val.ptr,
                                                                           d_row_ptr.ptr,
                                                                           d_col_ind.ptr,
                                                                           dim,
                                                                           dim,
                                                                           d_x.ptr,
                                                                           &beta,
                                                                           d_y.ptr),
                      rocsparse_status_success);
            ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);
            auto h_y = rocsparse_ut::to_host(d_y);
            for(rocsparse_int r = 0; r < dim; ++r)
            {
                EXPECT_FLOAT_EQ(h_y[r], static_cast<float>(dim));
            }
        }

        EXPECT_EQ(rocsparse_destroy_mat_descr(descr), rocsparse_status_success);
    }
} // namespace
