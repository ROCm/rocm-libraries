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

#include "unit_test_device_level2_common.hpp"
#include "unit_test_utils.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace
{
    using level2::device_vector;

    struct LcovPass2Level2 : public rocsparse_ut::HandleTest
    {
    };

    // Covers reachable format/algorithm mismatches in rocsparse::check_spmv_alg
    // (CSR, COO, ELL, BELL, SELL, BSR) and the SELL not-implemented branch in
    // rocsparse::spmv (library/src/level2/rocsparse_spmv.cpp).
    TEST_F(LcovPass2Level2, SpmvCheckAlgMismatchesAndSellNotImplemented)
    {
        device_vector<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
        device_vector<int32_t> d_row(std::vector<int32_t>{0, 1});
        device_vector<int32_t> d_col(std::vector<int32_t>{0, 1});
        device_vector<float>   d_val(std::vector<float>{1.0f, 1.0f});

        device_vector<int32_t> d_sell_off(std::vector<int32_t>{0, 2});

        device_vector<int32_t> d_bsr_ptr(std::vector<int32_t>{0, 1});
        device_vector<int32_t> d_bsr_col(std::vector<int32_t>{0});
        device_vector<float>   d_bsr_val(std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f});

        device_vector<float> d_x(std::vector<float>{1.0f, 2.0f});
        device_vector<float> d_y(std::vector<float>{0.0f, 0.0f});

        level2::spmat_guard csr_mat, coo_mat, ell_mat, bell_mat, sell_mat, bsr_mat;
        level2::dnvec_guard x, y;

        ASSERT_EQ(rocsparse_create_csr_descr(&csr_mat.d,
                                             2,
                                             2,
                                             2,
                                             d_ptr.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_coo_descr(&coo_mat.d,
                                             2,
                                             2,
                                             2,
                                             d_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_ell_descr(&ell_mat.d,
                                             2,
                                             2,
                                             d_col.ptr,
                                             d_val.ptr,
                                             1,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_bell_descr(&bell_mat.d,
                                              2,
                                              2,
                                              rocsparse_direction_row,
                                              1,
                                              1,
                                              d_col.ptr,
                                              d_val.ptr,
                                              rocsparse_indextype_i32,
                                              rocsparse_index_base_zero,
                                              rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_sell_descr(&sell_mat.d,
                                              2,
                                              2,
                                              2,
                                              2,
                                              2,
                                              d_sell_off.ptr,
                                              d_col.ptr,
                                              d_val.ptr,
                                              rocsparse_indextype_i32,
                                              rocsparse_indextype_i32,
                                              rocsparse_index_base_zero,
                                              rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_bsr_descr(&bsr_mat.d,
                                             1,
                                             1,
                                             1,
                                             rocsparse_direction_row,
                                             2,
                                             d_bsr_ptr.ptr,
                                             d_bsr_col.ptr,
                                             d_bsr_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x.d, 2, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y.d, 2, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const float alpha = 1.0f;
        const float beta  = 0.0f;
        size_t      bsz   = 0;

        auto call_spmv = [&](rocsparse_const_spmat_descr mat, rocsparse_spmv_alg alg) {
            return rocsparse_spmv(handle,
                                  rocsparse_operation_none,
                                  &alpha,
                                  mat,
                                  x.d,
                                  &beta,
                                  y.d,
                                  rocsparse_datatype_f32_r,
                                  alg,
                                  rocsparse_spmv_stage_buffer_size,
                                  &bsz,
                                  nullptr);
        };

        // Format/algorithm mismatches rejected by rocsparse::check_spmv_alg.
        EXPECT_EQ(call_spmv(csr_mat.d, rocsparse_spmv_alg_coo), rocsparse_status_invalid_value);
        EXPECT_EQ(call_spmv(coo_mat.d, rocsparse_spmv_alg_csr_rowsplit),
                  rocsparse_status_invalid_value);
        EXPECT_EQ(call_spmv(ell_mat.d, rocsparse_spmv_alg_csr_rowsplit),
                  rocsparse_status_invalid_value);
        EXPECT_EQ(call_spmv(bell_mat.d, rocsparse_spmv_alg_default),
                  rocsparse_status_invalid_value);
        EXPECT_EQ(call_spmv(sell_mat.d, rocsparse_spmv_alg_csr_rowsplit),
                  rocsparse_status_invalid_value);
        EXPECT_EQ(call_spmv(bsr_mat.d, rocsparse_spmv_alg_ell), rocsparse_status_invalid_value);

        // SELL + default passes check_spmv_alg and hits rocsparse_status_not_implemented in spmv.
        EXPECT_EQ(call_spmv(sell_mat.d, rocsparse_spmv_alg_default),
                  rocsparse_status_not_implemented);
    }

    // Covers the unsupported-format branches (BSR) in sptrsv_buffer_size and
    // rocsparse::sptrsv during rocsparse_sptrsv_stage_compute
    // (library/src/level2/rocsparse_sptrsv.cpp).
    TEST_F(LcovPass2Level2, SptrsvUnsupportedFormatInCompute)
    {
        device_vector<int32_t> d_csr_ptr(std::vector<int32_t>{0, 1, 2});
        device_vector<int32_t> d_csr_col(std::vector<int32_t>{0, 1});
        device_vector<float>   d_csr_val(std::vector<float>{2.0f, 3.0f});

        device_vector<int32_t> d_bsr_ptr(std::vector<int32_t>{0, 1});
        device_vector<int32_t> d_bsr_col(std::vector<int32_t>{0});
        device_vector<float>   d_bsr_val(std::vector<float>{2.0f, 0.0f, 0.0f, 3.0f});

        device_vector<float> d_x(std::vector<float>{4.0f, 9.0f});
        device_vector<float> d_y(std::vector<float>{0.0f, 0.0f});

        level2::spmat_guard        csr_mat, bsr_mat;
        level2::dnvec_guard        x, y;
        level2::sptrsv_descr_guard sptrsv_descr;

        ASSERT_EQ(rocsparse_create_csr_descr(&csr_mat.d,
                                             2,
                                             2,
                                             2,
                                             d_csr_ptr.ptr,
                                             d_csr_col.ptr,
                                             d_csr_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        const rocsparse_fill_mode fill_mode = rocsparse_fill_mode_lower;
        const rocsparse_diag_type diag_type = rocsparse_diag_type_non_unit;
        ASSERT_EQ(rocsparse_spmat_set_attribute(
                      csr_mat.d, rocsparse_spmat_fill_mode, &fill_mode, sizeof(fill_mode)),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_spmat_set_attribute(
                      csr_mat.d, rocsparse_spmat_diag_type, &diag_type, sizeof(diag_type)),
                  rocsparse_status_success);

        ASSERT_EQ(rocsparse_create_bsr_descr(&bsr_mat.d,
                                             1,
                                             1,
                                             1,
                                             rocsparse_direction_row,
                                             2,
                                             d_bsr_ptr.ptr,
                                             d_bsr_col.ptr,
                                             d_bsr_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x.d, 2, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y.d, 2, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const rocsparse_sptrsv_alg      alg    = rocsparse_sptrsv_alg_default;
        const rocsparse_operation       op     = rocsparse_operation_none;
        const rocsparse_datatype        dt     = rocsparse_datatype_f32_r;
        const rocsparse_analysis_policy policy = rocsparse_analysis_policy_force;
        const float                     alpha  = 1.0f;

        ASSERT_EQ(rocsparse_sptrsv_set_input(
                      handle, sptrsv_descr, rocsparse_sptrsv_input_alg, &alg, sizeof(alg), nullptr),
                  rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_sptrsv_set_input(
                handle, sptrsv_descr, rocsparse_sptrsv_input_operation, &op, sizeof(op), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(rocsparse_sptrsv_set_input(handle,
                                             sptrsv_descr,
                                             rocsparse_sptrsv_input_scalar_datatype,
                                             &dt,
                                             sizeof(dt),
                                             nullptr),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_sptrsv_set_input(handle,
                                             sptrsv_descr,
                                             rocsparse_sptrsv_input_compute_datatype,
                                             &dt,
                                             sizeof(dt),
                                             nullptr),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_sptrsv_set_input(handle,
                                             sptrsv_descr,
                                             rocsparse_sptrsv_input_analysis_policy,
                                             &policy,
                                             sizeof(policy),
                                             nullptr),
                  rocsparse_status_success);
        const float* alpha_ptr = &alpha;
        ASSERT_EQ(rocsparse_sptrsv_set_input(handle,
                                             sptrsv_descr,
                                             rocsparse_sptrsv_input_scalar_alpha,
                                             &alpha_ptr,
                                             sizeof(alpha_ptr),
                                             nullptr),
                  rocsparse_status_success);

        // Compute buffer size for unsupported BSR format.
        size_t bsz_bsr = 0;
        EXPECT_EQ(rocsparse_sptrsv_buffer_size(handle,
                                               sptrsv_descr,
                                               bsr_mat.d,
                                               x.d,
                                               y.d,
                                               rocsparse_sptrsv_stage_compute,
                                               &bsz_bsr,
                                               nullptr),
                  rocsparse_status_not_implemented);

        // Complete analysis on a valid CSR matrix so sptrsv_descr enters compute stage.
        size_t bsz_a = 0;
        ASSERT_EQ(rocsparse_sptrsv_buffer_size(handle,
                                               sptrsv_descr,
                                               csr_mat.d,
                                               x.d,
                                               y.d,
                                               rocsparse_sptrsv_stage_analysis,
                                               &bsz_a,
                                               nullptr),
                  rocsparse_status_success);
        device_vector<char> d_buf(std::max<size_t>(bsz_a, 1));
        ASSERT_EQ(rocsparse_sptrsv(handle,
                                   sptrsv_descr,
                                   csr_mat.d,
                                   x.d,
                                   y.d,
                                   rocsparse_sptrsv_stage_analysis,
                                   bsz_a,
                                   bsz_a > 0 ? d_buf.ptr : nullptr,
                                   nullptr),
                  rocsparse_status_success);

        // Compute stage with unsupported BSR format returns not_implemented.
        EXPECT_EQ(rocsparse_sptrsv(handle,
                                   sptrsv_descr,
                                   bsr_mat.d,
                                   x.d,
                                   y.d,
                                   rocsparse_sptrsv_stage_compute,
                                   bsz_a,
                                   bsz_a > 0 ? d_buf.ptr : nullptr,
                                   nullptr),
                  rocsparse_status_not_implemented);
    }

    // Covers the symmetric/hermitian matrix type branch in rocsparse::csritsv_info_analysis
    // (library/src/level2/rocsparse_csritsv_analysis.cpp) reached via rocsparse_spitsv.
    TEST_F(LcovPass2Level2, CsritsvAnalysisSymmetricAndHermitianNotImplemented)
    {
        device_vector<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
        device_vector<int32_t> d_col(std::vector<int32_t>{0, 1});
        device_vector<float>   d_val(std::vector<float>{2.0f, 3.0f});
        device_vector<float>   d_x(std::vector<float>{4.0f, 9.0f});
        device_vector<float>   d_y(std::vector<float>{0.0f, 0.0f});

        level2::spmat_guard mat;
        level2::dnvec_guard x, y;

        ASSERT_EQ(rocsparse_create_csr_descr(&mat.d,
                                             2,
                                             2,
                                             2,
                                             d_ptr.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&x.d, 2, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y.d, 2, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        rocsparse_int nmaxiter = 10;
        const float   tol      = 1.0e-5f;
        const float   alpha    = 1.0f;
        size_t        bsz      = 0;

        ASSERT_EQ(rocsparse_spitsv(handle,
                                   &nmaxiter,
                                   &tol,
                                   nullptr,
                                   rocsparse_operation_none,
                                   &alpha,
                                   mat.d,
                                   x.d,
                                   y.d,
                                   rocsparse_datatype_f32_r,
                                   rocsparse_spitsv_alg_default,
                                   rocsparse_spitsv_stage_buffer_size,
                                   &bsz,
                                   nullptr),
                  rocsparse_status_success);

        device_vector<char> d_buf(std::max<size_t>(bsz, 256));

        for(rocsparse_matrix_type mtype :
            {rocsparse_matrix_type_symmetric, rocsparse_matrix_type_hermitian})
        {
            ASSERT_EQ(rocsparse_spmat_set_attribute(
                          mat.d, rocsparse_spmat_matrix_type, &mtype, sizeof(mtype)),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spitsv(handle,
                                       &nmaxiter,
                                       &tol,
                                       nullptr,
                                       rocsparse_operation_none,
                                       &alpha,
                                       mat.d,
                                       x.d,
                                       y.d,
                                       rocsparse_datatype_f32_r,
                                       rocsparse_spitsv_alg_default,
                                       rocsparse_spitsv_stage_preprocess,
                                       &bsz,
                                       d_buf.ptr),
                      rocsparse_status_not_implemented);
        }
    }
}
