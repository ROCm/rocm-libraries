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

#include "rocsparse_coomm.hpp"
#include "rocsparse_enum_utils.hpp"
#include "rocsparse_handle.hpp"
#include "rocsparse_sddmm.hpp"

#include <cstring>

using namespace extra_ut;
using namespace rocsparse_ut;

namespace
{
    constexpr auto I32  = rocsparse_indextype_i32;
    constexpr auto F32  = rocsparse_datatype_f32_r;
    constexpr auto F64  = rocsparse_datatype_f64_r;
    constexpr auto DI32 = rocsparse_datatype_i32_r;
    constexpr auto ZB   = rocsparse_index_base_zero;
    constexpr auto COL  = rocsparse_order_column;
    constexpr auto NONE = rocsparse_operation_none;

    class LcovLevel3 : public HandleTest
    {
    };

    template <rocsparse_format FORMAT>
    void check_sddmm_st_invalid_alg(rocsparse_handle handle)
    {
        using ST = rocsparse::rocsparse_sddmm_st<FORMAT, float, int32_t, int32_t, float, float, float>;
        const auto bad_alg = static_cast<rocsparse_sddmm_alg>(-1);
        float      alpha   = 1.0f;
        float      beta    = 0.0f;
        int32_t    idx     = 0;
        float      val     = 1.0f;
        size_t     bytes   = 0;
        char       buf[16] = {};

        rocsparse_mat_descr descr = nullptr;
        ASSERT_EQ(rocsparse_create_mat_descr(&descr), rocsparse_status_success);

        EXPECT_EQ(ST::buffer_size(handle,
                                  NONE,
                                  NONE,
                                  COL,
                                  COL,
                                  1,
                                  1,
                                  1,
                                  1,
                                  &alpha,
                                  &val,
                                  1,
                                  &val,
                                  1,
                                  &beta,
                                  &idx,
                                  &idx,
                                  &val,
                                  ZB,
                                  descr,
                                  bad_alg,
                                  &bytes),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(ST::preprocess(handle,
                                 NONE,
                                 NONE,
                                 COL,
                                 COL,
                                 1,
                                 1,
                                 1,
                                 1,
                                 &alpha,
                                 &val,
                                 1,
                                 &val,
                                 1,
                                 &beta,
                                 &idx,
                                 &idx,
                                 &val,
                                 ZB,
                                 descr,
                                 bad_alg,
                                 buf),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(ST::compute(handle,
                              NONE,
                              NONE,
                              COL,
                              COL,
                              1,
                              1,
                              1,
                              1,
                              &alpha,
                              &val,
                              1,
                              0,
                              &val,
                              1,
                              0,
                              &beta,
                              &idx,
                              0,
                              &idx,
                              0,
                              &val,
                              0,
                              1,
                              ZB,
                              descr,
                              bad_alg,
                              buf),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_destroy_mat_descr(descr), rocsparse_status_success);
    }
} // namespace

TEST_F(LcovLevel3, SpmmInvalidPrecisionDispatch)
{
    const float  alpha_f = 1.0f;
    const float  beta_f  = 0.0f;
    const double alpha_d = 1.0;
    const double beta_d  = 0.0;

    DevBuf<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
    DevBuf<int32_t> d_row(std::vector<int32_t>{0, 1});
    DevBuf<int32_t> d_col(std::vector<int32_t>{0, 1});
    DevBuf<float>   d_val_f(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
    DevBuf<double>  d_val_d(std::vector<double>{1.0, 1.0, 1.0, 1.0});
    DevBuf<int32_t> d_val_i(std::vector<int32_t>{1, 1, 1, 1});
    DevBuf<char>    d_buf(std::vector<char>(64, 0));
    ASSERT_TRUE(d_ptr.ptr && d_row.ptr && d_col.ptr && d_val_f.ptr && d_val_d.ptr && d_val_i.ptr
                && d_buf.ptr);

    DnmatH matB_f, matB_d, matC_f, matC_d;
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matB_f.p, 2, 2, 2, d_val_f.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matB_d.p, 2, 2, 2, d_val_d.ptr, F64, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matC_f.p, 2, 2, 2, d_val_f.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matC_d.p, 2, 2, 2, d_val_d.ptr, F64, COL),
              rocsparse_status_success);

    size_t buf_size = 64;

    // BELL compute invalid precision (bellmm_find)
    {
        SpmatH matA;
        ASSERT_EQ(rocsparse_create_bell_descr(&matA.p,
                                              2,
                                              2,
                                              rocsparse_direction_row,
                                              1,
                                              1,
                                              d_col.ptr,
                                              d_val_f.ptr,
                                              I32,
                                              ZB,
                                              F32),
                  rocsparse_status_success);
        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA.p,
                                 matB_d.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_compute,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);
    }

    // BSR compute invalid precision (bsrmm_find)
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
                                             d_val_f.ptr,
                                             I32,
                                             I32,
                                             ZB,
                                             F32),
                  rocsparse_status_success);
        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA.p,
                                 matB_d.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_compute,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);
    }

    // COO buffer_size, analysis, compute invalid precision
    {
        SpmatH matA_f, matA_i;
        ASSERT_EQ(rocsparse_create_coo_descr(
                      &matA_f.p, 2, 2, 2, d_row.ptr, d_col.ptr, d_val_f.ptr, I32, ZB, F32),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_coo_descr(
                      &matA_i.p, 2, 2, 2, d_row.ptr, d_col.ptr, d_val_i.ptr, I32, ZB, DI32),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_d,
                                 matA_f.p,
                                 matB_d.p,
                                 &beta_d,
                                 matC_d.p,
                                 F64,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_buffer_size,
                                 &buf_size,
                                 nullptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA_i.p,
                                 matB_f.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_preprocess,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA_f.p,
                                 matB_d.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_compute,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);
    }

    // CSC buffer_size, analysis, compute invalid precision
    {
        SpmatH matA_f, matA_i;
        ASSERT_EQ(rocsparse_create_csc_descr(
                      &matA_f.p, 2, 2, 2, d_ptr.ptr, d_row.ptr, d_val_f.ptr, I32, I32, ZB, F32),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_csc_descr(
                      &matA_i.p, 2, 2, 2, d_ptr.ptr, d_row.ptr, d_val_i.ptr, I32, I32, ZB, DI32),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_d,
                                 matA_f.p,
                                 matB_d.p,
                                 &beta_d,
                                 matC_d.p,
                                 F64,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_buffer_size,
                                 &buf_size,
                                 nullptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA_i.p,
                                 matB_f.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_preprocess,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA_f.p,
                                 matB_d.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_compute,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);
    }

    // CSR buffer_size, analysis, compute invalid precision
    {
        SpmatH matA_f, matA_i;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &matA_f.p, 2, 2, 2, d_ptr.ptr, d_col.ptr, d_val_f.ptr, I32, I32, ZB, F32),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &matA_i.p, 2, 2, 2, d_ptr.ptr, d_col.ptr, d_val_i.ptr, I32, I32, ZB, DI32),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_d,
                                 matA_f.p,
                                 matB_d.p,
                                 &beta_d,
                                 matC_d.p,
                                 F64,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_buffer_size,
                                 &buf_size,
                                 nullptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA_i.p,
                                 matB_f.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_preprocess,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha_f,
                                 matA_f.p,
                                 matB_d.p,
                                 &beta_f,
                                 matC_f.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_compute,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);
    }
}

TEST_F(LcovLevel3, SpmmInvalidBatchAndFormat)
{
    const float     alpha = 1.0f;
    const float     beta  = 0.0f;
    DevBuf<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
    DevBuf<int32_t> d_row(std::vector<int32_t>{0, 1});
    DevBuf<int32_t> d_col(std::vector<int32_t>{0, 1});
    DevBuf<float>   d_val(std::vector<float>(16, 1.0f));
    DevBuf<char>    d_buf(std::vector<char>(64, 0));
    ASSERT_TRUE(d_ptr.ptr && d_row.ptr && d_col.ptr && d_val.ptr && d_buf.ptr);

    DnmatH matB, matC;
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matB.p, 2, 2, 2, d_val.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matC.p, 2, 2, 2, d_val.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_dnmat_set_strided_batch(matB.p, 3, 4), rocsparse_status_success);
    ASSERT_EQ(rocsparse_dnmat_set_strided_batch(matC.p, 2, 4), rocsparse_status_success);

    size_t buf_size = 64;

    // COO mismatched batch counts: A=2, B=3, C=2
    {
        SpmatH matA;
        ASSERT_EQ(rocsparse_create_coo_descr(
                      &matA.p, 2, 2, 2, d_row.ptr, d_col.ptr, d_val.ptr, I32, ZB, F32),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_coo_set_strided_batch(matA.p, 2, 2), rocsparse_status_success);
        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha,
                                 matA.p,
                                 matB.p,
                                 &beta,
                                 matC.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_compute,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);
    }

    // CSR mismatched batch counts: A=2, B=3, C=2, and invalid format
    {
        SpmatH matA;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &matA.p, 2, 2, 2, d_ptr.ptr, d_col.ptr, d_val.ptr, I32, I32, ZB, F32),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_csr_set_strided_batch(matA.p, 2, 0, 2), rocsparse_status_success);
        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha,
                                 matA.p,
                                 matB.p,
                                 &beta,
                                 matC.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_compute,
                                 &buf_size,
                                 d_buf.ptr),
                  rocsparse_status_invalid_value);

        const rocsparse_format saved_fmt = matA.p->format;
        matA.p->format                   = static_cast<rocsparse_format>(-1);
        EXPECT_EQ(rocsparse_spmm(handle,
                                 NONE,
                                 NONE,
                                 &alpha,
                                 matA.p,
                                 matB.p,
                                 &beta,
                                 matC.p,
                                 F32,
                                 rocsparse_spmm_alg_default,
                                 rocsparse_spmm_stage_buffer_size,
                                 &buf_size,
                                 nullptr),
                  rocsparse_status_invalid_value);
        matA.p->format = saved_fmt;
    }
}

TEST_F(LcovLevel3, CoommAnalysisInvalidAlg)
{
    int32_t row[2]  = {0, 1};
    int32_t col[2]  = {0, 1};
    float   val[2]  = {1.0f, 1.0f};
    char    buf[16] = {};

    rocsparse_mat_descr descr = nullptr;
    ASSERT_EQ(rocsparse_create_mat_descr(&descr), rocsparse_status_success);

    EXPECT_EQ((rocsparse::coomm_analysis_template<int32_t, float>(
                  handle,
                  NONE,
                  static_cast<rocsparse_coomm_alg>(-1),
                  2,
                  2,
                  2,
                  2,
                  descr,
                  val,
                  row,
                  col,
                  buf)),
              rocsparse_status_invalid_value);

    EXPECT_EQ(rocsparse_destroy_mat_descr(descr), rocsparse_status_success);
}

TEST_F(LcovLevel3, SptrsmDiagonalUnsupportedFormatAndInvalidFormat)
{
    const float     alpha = 1.0f;
    DevBuf<int32_t> d_row(std::vector<int32_t>{0, 1});
    DevBuf<int32_t> d_col(std::vector<int32_t>{0, 1});
    DevBuf<float>   d_val(std::vector<float>{1.0f, 1.0f});
    DevBuf<float>   d_x(std::vector<float>{1.0f, 2.0f});
    DevBuf<float>   d_y(std::vector<float>{0.0f, 0.0f});
    ASSERT_TRUE(d_row.ptr && d_col.ptr && d_val.ptr && d_x.ptr && d_y.ptr);

    SpmatH matA;
    DnmatH matX, matY;
    ASSERT_EQ(rocsparse_create_coo_descr(
                  &matA.p, 2, 2, 2, d_row.ptr, d_col.ptr, d_val.ptr, I32, ZB, F32),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matX.p, 2, 1, 2, d_x.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matY.p, 2, 1, 2, d_y.ptr, F32, COL),
              rocsparse_status_success);

    rocsparse_sptrsm_descr sptrsm_descr = nullptr;
    ASSERT_EQ(rocsparse_create_sptrsm_descr(&sptrsm_descr), rocsparse_status_success);

    const rocsparse_sptrsm_alg      alg      = rocsparse_sptrsm_alg_default;
    const rocsparse_datatype        dt       = F32;
    const rocsparse_operation       op       = NONE;
    const rocsparse_analysis_policy policy   = rocsparse_analysis_policy_reuse;
    const rocsparse_solve_mode      diagmode = rocsparse_solve_mode_diagonal;

    ASSERT_EQ(rocsparse_sptrsm_set_input(
                  handle, sptrsm_descr, rocsparse_sptrsm_input_alg, &alg, sizeof(alg), nullptr),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_sptrsm_set_input(handle,
                                         sptrsm_descr,
                                         rocsparse_sptrsm_input_scalar_datatype,
                                         &dt,
                                         sizeof(dt),
                                         nullptr),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_sptrsm_set_input(handle,
                                         sptrsm_descr,
                                         rocsparse_sptrsm_input_compute_datatype,
                                         &dt,
                                         sizeof(dt),
                                         nullptr),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_sptrsm_set_input(handle,
                                         sptrsm_descr,
                                         rocsparse_sptrsm_input_operation_A,
                                         &op,
                                         sizeof(op),
                                         nullptr),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_sptrsm_set_input(handle,
                                         sptrsm_descr,
                                         rocsparse_sptrsm_input_operation_X,
                                         &op,
                                         sizeof(op),
                                         nullptr),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_sptrsm_set_input(handle,
                                         sptrsm_descr,
                                         rocsparse_sptrsm_input_analysis_policy,
                                         &policy,
                                         sizeof(policy),
                                         nullptr),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_sptrsm_set_input(handle,
                                         sptrsm_descr,
                                         rocsparse_sptrsm_input_scalar_alpha,
                                         &alpha,
                                         sizeof(const void*),
                                         nullptr),
              rocsparse_status_success);

    // Run analysis in default triangular mode first, then switch to diagonal mode for compute.
    size_t analysis_bytes = 0;
    ASSERT_EQ(rocsparse_sptrsm_buffer_size(handle,
                                           sptrsm_descr,
                                           matA.p,
                                           matX.p,
                                           matY.p,
                                           rocsparse_sptrsm_stage_analysis,
                                           &analysis_bytes,
                                           nullptr),
              rocsparse_status_success);
    DevBuf<char> d_abuf(std::vector<char>(std::max<size_t>(analysis_bytes, 16), 0));
    ASSERT_TRUE(d_abuf.ptr);
    ASSERT_EQ(rocsparse_sptrsm(handle,
                               sptrsm_descr,
                               matA.p,
                               matX.p,
                               matY.p,
                               rocsparse_sptrsm_stage_analysis,
                               analysis_bytes,
                               d_abuf.ptr,
                               nullptr),
              rocsparse_status_success);

    ASSERT_EQ(rocsparse_sptrsm_set_input(handle,
                                         sptrsm_descr,
                                         rocsparse_sptrsm_input_solve_mode,
                                         &diagmode,
                                         sizeof(diagmode),
                                         nullptr),
              rocsparse_status_success);

    size_t compute_bytes = 0;
    ASSERT_EQ(rocsparse_sptrsm_buffer_size(handle,
                                           sptrsm_descr,
                                           matA.p,
                                           matX.p,
                                           matY.p,
                                           rocsparse_sptrsm_stage_compute,
                                           &compute_bytes,
                                           nullptr),
              rocsparse_status_success);
    DevBuf<char> d_cbuf(std::vector<char>(std::max<size_t>(compute_bytes, 16), 0));
    ASSERT_TRUE(d_cbuf.ptr);
    EXPECT_EQ(rocsparse_sptrsm(handle,
                               sptrsm_descr,
                               matA.p,
                               matX.p,
                               matY.p,
                               rocsparse_sptrsm_stage_compute,
                               compute_bytes,
                               d_cbuf.ptr,
                               nullptr),
              rocsparse_status_not_implemented);

    // Invalid format in rocsparse_sptrsm_buffer_size
    const rocsparse_format saved_fmt = matA.p->format;
    matA.p->format                   = static_cast<rocsparse_format>(-1);
    size_t bad_bytes                 = 0;
    EXPECT_EQ(rocsparse_sptrsm_buffer_size(handle,
                                           sptrsm_descr,
                                           matA.p,
                                           matX.p,
                                           matY.p,
                                           rocsparse_sptrsm_stage_analysis,
                                           &bad_bytes,
                                           nullptr),
              rocsparse_status_invalid_value);
    matA.p->format = saved_fmt;

    EXPECT_EQ(rocsparse_destroy_sptrsm_descr(sptrsm_descr), rocsparse_status_success);
}

TEST_F(LcovLevel3, SddmmEnumToStringAndPublicErrorPaths)
{
    // enum_utils::to_string(rocsparse_sddmm_alg)
    EXPECT_STREQ(rocsparse::enum_utils::to_string(rocsparse_sddmm_alg_default),
                 "rocsparse_sddmm_alg_default");
    EXPECT_STREQ(rocsparse::enum_utils::to_string(rocsparse_sddmm_alg_dense),
                 "rocsparse_sddmm_alg_dense");
    EXPECT_THROW(rocsparse::enum_utils::to_string(static_cast<rocsparse_sddmm_alg>(-1)),
                 rocsparse_status);

    const float     alpha = 1.0f;
    const float     beta  = 0.0f;
    DevBuf<int32_t> d_ptr(std::vector<int32_t>{0, 1, 2});
    DevBuf<int32_t> d_col(std::vector<int32_t>{0, 1});
    DevBuf<float>   d_val_f(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
    DevBuf<double>  d_val_d(std::vector<double>{1.0, 1.0, 1.0, 1.0});
    DevBuf<char>    d_buf(std::vector<char>(64, 0));
    ASSERT_TRUE(d_ptr.ptr && d_col.ptr && d_val_f.ptr && d_val_d.ptr && d_buf.ptr);

    DnmatH matA_f, matB_f, matB_d;
    SpmatH matC;
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matA_f.p, 2, 2, 2, d_val_f.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matB_f.p, 2, 2, 2, d_val_f.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matB_d.p, 2, 2, 2, d_val_d.ptr, F64, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_csr_descr(
                  &matC.p, 2, 2, 2, d_ptr.ptr, d_col.ptr, d_val_f.ptr, I32, I32, ZB, F32),
              rocsparse_status_success);

    size_t bytes = 0;

    // Invalid precision in sddmm_buffer_size_find and sddmm_preprocess_find
    EXPECT_EQ(rocsparse_sddmm_buffer_size(handle,
                                          NONE,
                                          NONE,
                                          &alpha,
                                          matA_f.p,
                                          matB_d.p,
                                          &beta,
                                          matC.p,
                                          F32,
                                          rocsparse_sddmm_alg_default,
                                          &bytes),
              rocsparse_status_invalid_value);

    EXPECT_EQ(rocsparse_sddmm_preprocess(handle,
                                         NONE,
                                         NONE,
                                         &alpha,
                                         matA_f.p,
                                         matB_d.p,
                                         &beta,
                                         matC.p,
                                         F32,
                                         rocsparse_sddmm_alg_default,
                                         d_buf.ptr),
              rocsparse_status_invalid_value);


}

TEST_F(LcovLevel3, SddmmStUnsupportedFormatAndInvalidAlg)
{
    const float     alpha = 1.0f;
    const float     beta  = 0.0f;
    DevBuf<int32_t> d_ptr(std::vector<int32_t>{0, 1});
    DevBuf<int32_t> d_col(std::vector<int32_t>{0});
    DevBuf<float>   d_val(std::vector<float>{1.0f});
    DevBuf<char>    d_buf(std::vector<char>(16, 0));
    ASSERT_TRUE(d_ptr.ptr && d_col.ptr && d_val.ptr && d_buf.ptr);

    DnmatH matA, matB;
    SpmatH matC;
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matA.p, 1, 1, 1, d_val.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(&matB.p, 1, 1, 1, d_val.ptr, F32, COL),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_csr_descr(
                  &matC.p, 1, 1, 1, d_ptr.ptr, d_col.ptr, d_val.ptr, I32, I32, ZB, F32),
              rocsparse_status_success);

    // Header template rocsparse_sddmm_st<FORMAT>::{buffer_size,preprocess,compute}_template
    // with unsupported FORMAT = rocsparse_format_bsr
    using BadST = rocsparse::
        rocsparse_sddmm_st<rocsparse_format_bsr, float, int32_t, int32_t, float, float, float>;
    size_t bytes = 0;
    EXPECT_EQ(BadST::buffer_size_template(handle,
                                          NONE,
                                          NONE,
                                          &alpha,
                                          matA.p,
                                          matB.p,
                                          &beta,
                                          matC.p,
                                          F32,
                                          rocsparse_sddmm_alg_default,
                                          &bytes),
              rocsparse_status_invalid_value);
    EXPECT_EQ(BadST::preprocess_template(handle,
                                         NONE,
                                         NONE,
                                         &alpha,
                                         matA.p,
                                         matB.p,
                                         &beta,
                                         matC.p,
                                         F32,
                                         rocsparse_sddmm_alg_default,
                                         d_buf.ptr),
              rocsparse_status_invalid_value);
    EXPECT_EQ(BadST::compute_template(handle,
                                      NONE,
                                      NONE,
                                      &alpha,
                                      matA.p,
                                      matB.p,
                                      &beta,
                                      matC.p,
                                      F32,
                                      rocsparse_sddmm_alg_default,
                                      d_buf.ptr),
              rocsparse_status_invalid_value);

    // Invalid alg in all 5 format specializations (15 blocks total)
    check_sddmm_st_invalid_alg<rocsparse_format_coo>(handle);
    check_sddmm_st_invalid_alg<rocsparse_format_coo_aos>(handle);
    check_sddmm_st_invalid_alg<rocsparse_format_csc>(handle);
    check_sddmm_st_invalid_alg<rocsparse_format_csr>(handle);
    check_sddmm_st_invalid_alg<rocsparse_format_ell>(handle);
}
