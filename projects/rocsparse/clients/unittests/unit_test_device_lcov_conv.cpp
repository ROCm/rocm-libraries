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

#include "unit_test_device_conv_common.hpp"

#include "rocsparse_csxsldu.hpp"
#include "rocsparse_gbsr2csr.hpp"
#include "rocsparse_gcreate_identity_permutation.hpp"
#include "rocsparse_gcsc2csr.hpp"
#include "rocsparse_gcsr2bsr.hpp"
#include "rocsparse_gcsr2coo.hpp"
#include "rocsparse_gcsr2csc.hpp"
#include "rocsparse_gcsr2ell.hpp"
#include "rocsparse_ggthr.hpp"
#include "rocsparse_nnz.hpp"
#include "rocsparse_sparse_to_csr_to_sparse.hpp"

#include <iostream>
#include <sstream>
#include <utility>
#include <vector>

namespace
{
    using namespace convut;

    struct LcovConv : ConvTest
    {
    };

    class Silence
    {
        std::ostringstream sink;
        std::streambuf*    saved_cerr;

    public:
        Silence()
            : saved_cerr(std::cerr.rdbuf(sink.rdbuf()))
        {
        }
        ~Silence()
        {
            std::cerr.rdbuf(saved_cerr);
        }
    };

    const auto u16_idx = static_cast<rocsparse_indextype>(1); // deprecated_rocsparse_indextype_u16
    const auto bad_idx = static_cast<rocsparse_indextype>(99);
    const auto bad_dt  = static_cast<rocsparse_datatype>(99);
    const auto bad_dir = static_cast<rocsparse_direction>(99);

    TEST_F(LcovConv, Bsr2CsrBlockDimNotImplemented)
    {
        Silence         silence;
        MatDescr        bsr_descr, csr_descr;
        DevBuf<float>   bsr_val(1), csr_val(1);
        DevBuf<int32_t> bsr_row_ptr(std::vector<int32_t>{0, 1});
        DevBuf<int32_t> bsr_col_ind(std::vector<int32_t>{0});
        DevBuf<int32_t> csr_row_ptr(258), csr_col_ind(1);

        EXPECT_EQ(rocsparse_sbsr2csr(handle,
                                     dir_r,
                                     1,
                                     1,
                                     bsr_descr,
                                     bsr_val.get(),
                                     bsr_row_ptr.get(),
                                     bsr_col_ind.get(),
                                     257,
                                     csr_descr,
                                     csr_val.get(),
                                     csr_row_ptr.get(),
                                     csr_col_ind.get()),
                  rocsparse_status_not_implemented);
    }

    TEST_F(LcovConv, Gebsr2CsrBlockDimNotImplemented)
    {
        Silence         silence;
        MatDescr        bsr_descr, csr_descr;
        DevBuf<float>   bsr_val(1), csr_val(1);
        DevBuf<int32_t> bsr_row_ptr(std::vector<int32_t>{0, 1});
        DevBuf<int32_t> bsr_col_ind(std::vector<int32_t>{0});
        DevBuf<int32_t> csr_row_ptr(130), csr_col_ind(1);

        const std::pair<rocsparse_int, rocsparse_int> cases[] = {
            {2, 129},
            {4, 129},
            {8, 129},
            {16, 129},
            {32, 129},
            {64, 129},
            {128, 129},
            {129, 2},
        };
        for(const auto& [rbd, cbd] : cases)
        {
            EXPECT_EQ(rocsparse_sgebsr2csr(handle,
                                           dir_r,
                                           1,
                                           1,
                                           bsr_descr,
                                           bsr_val.get(),
                                           bsr_row_ptr.get(),
                                           bsr_col_ind.get(),
                                           rbd,
                                           cbd,
                                           csr_descr,
                                           csr_val.get(),
                                           csr_row_ptr.get(),
                                           csr_col_ind.get()),
                      rocsparse_status_not_implemented)
                << "rbd=" << rbd << " cbd=" << cbd;
        }
    }

    TEST_F(LcovConv, Csr2HybInvalidEllWidth)
    {
        Silence           silence;
        MatDescr          descr;
        rocsparse_hyb_mat hyb = nullptr;
        ASSERT_EQ(rocsparse_create_hyb_mat(&hyb), st_ok);

        // 4x4 CSR with 4 nnz all in row 0 -> max_row_nnz = 2*(4-1)/4 + 1 = 2
        DevBuf<int32_t> row_ptr(std::vector<int32_t>{0, 4, 4, 4, 4});
        DevBuf<int32_t> col_ind(std::vector<int32_t>{0, 1, 2, 3});
        DevBuf<float>   val(std::vector<float>{1.f, 2.f, 3.f, 4.f});

        // user_ell_width < 0
        EXPECT_EQ(rocsparse_scsr2hyb(handle,
                                     4,
                                     4,
                                     descr,
                                     val.get(),
                                     row_ptr.get(),
                                     col_ind.get(),
                                     hyb,
                                     -1,
                                     rocsparse_hyb_partition_user),
                  st_val);

        // user_ell_width > max_row_nnz
        EXPECT_EQ(rocsparse_scsr2hyb(handle,
                                     4,
                                     4,
                                     descr,
                                     val.get(),
                                     row_ptr.get(),
                                     col_ind.get(),
                                     hyb,
                                     3,
                                     rocsparse_hyb_partition_user),
                  st_val);

        // partition_max computes hyb->ell_width = 4 > max_row_nnz = 2
        EXPECT_EQ(rocsparse_scsr2hyb(handle,
                                     4,
                                     4,
                                     descr,
                                     val.get(),
                                     row_ptr.get(),
                                     col_ind.get(),
                                     hyb,
                                     0,
                                     rocsparse_hyb_partition_max),
                  st_val);

        ASSERT_EQ(rocsparse_destroy_hyb_mat(hyb), st_ok);
    }

    TEST_F(LcovConv, CsxslduComputeBothNonUnit)
    {
        Silence         silence;
        DevBuf<int32_t> ptr(std::vector<int32_t>{0, 1});
        DevBuf<int32_t> ind(std::vector<int32_t>{0});
        DevBuf<int32_t> lptr(std::vector<int32_t>{0, 0});
        DevBuf<int32_t> lind(1);
        DevBuf<int32_t> uptr(std::vector<int32_t>{0, 0});
        DevBuf<int32_t> uind(1);
        DevBuf<float>   val(std::vector<float>{1.f});
        DevBuf<float>   lval(1), uval(1), diag(1);
        DevBuf<uint8_t> buf(64);

        EXPECT_EQ((rocsparse::csxsldu_compute_template<float, int32_t, int32_t>(
                      handle,
                      dir_r,
                      1,
                      1,
                      1,
                      ptr.get(),
                      ind.get(),
                      val.get(),
                      base0,
                      rocsparse_diag_type_non_unit,
                      dir_r,
                      0,
                      lptr.get(),
                      lind.get(),
                      lval.get(),
                      base0,
                      rocsparse_diag_type_non_unit,
                      dir_r,
                      0,
                      uptr.get(),
                      uind.get(),
                      uval.get(),
                      base0,
                      diag.get(),
                      buf.get())),
                  st_val);
    }

    TEST_F(LcovConv, DenseToSparseUnsupportedFormatAndPrecision)
    {
        Silence         silence;
        DevBuf<float>   dense_val(4), sp_val(4);
        DevBuf<int32_t> row_ptr(3), col_ind(4);
        DevBuf<int8_t>  i8_val(4);

        rocsparse_dnmat_descr mat_A = nullptr;
        ASSERT_EQ(rocsparse_create_dnmat_descr(
                      &mat_A, 2, 2, 2, dense_val.get(), f32, rocsparse_order_column),
                  st_ok);

        // Unsupported format (ELL) -> rocsparse_status_not_implemented
        rocsparse_spmat_descr mat_ell = nullptr;
        ASSERT_EQ(
            rocsparse_create_ell_descr(&mat_ell, 2, 2, col_ind.get(), sp_val.get(), 2, i32, base0, f32),
            st_ok);
        size_t          buf_sz = 64;
        DevBuf<uint8_t> buf(64);
        EXPECT_EQ(rocsparse_dense_to_sparse(
                      handle, mat_A, mat_ell, rocsparse_dense_to_sparse_alg_default, &buf_sz, buf.get()),
                  rocsparse_status_not_implemented);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(mat_ell), st_ok);

        // Unsupported precision config (i8_r) -> rocsparse_status_invalid_value
        rocsparse_spmat_descr mat_i8 = nullptr;
        ASSERT_EQ(rocsparse_create_csr_descr(&mat_i8,
                                             2,
                                             2,
                                             0,
                                             row_ptr.get(),
                                             col_ind.get(),
                                             i8_val.get(),
                                             i32,
                                             i32,
                                             base0,
                                             rocsparse_datatype_i8_r),
                  st_ok);
        EXPECT_EQ(rocsparse_dense_to_sparse(
                      handle, mat_A, mat_i8, rocsparse_dense_to_sparse_alg_default, &buf_sz, nullptr),
                  st_val);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(mat_i8), st_ok);

        ASSERT_EQ(rocsparse_destroy_dnmat_descr(mat_A), st_ok);
    }

    TEST_F(LcovConv, SparseToDenseUnsupportedFormatAndPrecision)
    {
        Silence         silence;
        DevBuf<float>   dense_val(4), sp_val(4);
        DevBuf<int32_t> row_ptr(3), col_ind(4);
        DevBuf<int8_t>  i8_val(4);

        rocsparse_dnmat_descr mat_B = nullptr;
        ASSERT_EQ(rocsparse_create_dnmat_descr(
                      &mat_B, 2, 2, 2, dense_val.get(), f32, rocsparse_order_column),
                  st_ok);

        // Unsupported format (ELL) -> rocsparse_status_not_implemented
        rocsparse_spmat_descr mat_ell = nullptr;
        ASSERT_EQ(
            rocsparse_create_ell_descr(&mat_ell, 2, 2, col_ind.get(), sp_val.get(), 2, i32, base0, f32),
            st_ok);
        size_t          buf_sz = 64;
        DevBuf<uint8_t> buf(64);
        EXPECT_EQ(rocsparse_sparse_to_dense(
                      handle, mat_ell, mat_B, rocsparse_sparse_to_dense_alg_default, &buf_sz, buf.get()),
                  rocsparse_status_not_implemented);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(mat_ell), st_ok);

        // Unsupported precision config (i8_r) -> rocsparse_status_invalid_value
        rocsparse_spmat_descr mat_i8 = nullptr;
        ASSERT_EQ(rocsparse_create_csr_descr(&mat_i8,
                                             2,
                                             2,
                                             0,
                                             row_ptr.get(),
                                             col_ind.get(),
                                             i8_val.get(),
                                             i32,
                                             i32,
                                             base0,
                                             rocsparse_datatype_i8_r),
                  st_ok);
        EXPECT_EQ(rocsparse_sparse_to_dense(
                      handle, mat_i8, mat_B, rocsparse_sparse_to_dense_alg_default, &buf_sz, nullptr),
                  st_val);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(mat_i8), st_ok);

        ASSERT_EQ(rocsparse_destroy_dnmat_descr(mat_B), st_ok);
    }

    TEST_F(LcovConv, ExtractAlgDefaultInvalidTypes)
    {
        Silence         silence;
        DevBuf<int32_t> src_rp(std::vector<int32_t>{0, 1});
        DevBuf<int32_t> src_ci(std::vector<int32_t>{0});
        DevBuf<int32_t> dst_rp(2), dst_ci(1);
        DevBuf<float>   src_v(std::vector<float>{1.f});
        DevBuf<float>   dst_v(1);

        rocsparse_spmat_descr source = nullptr;
        rocsparse_spmat_descr target = nullptr;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &source, 1, 1, 1, src_rp.get(), src_ci.get(), src_v.get(), i32, i32, base0, f32),
                  st_ok);
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &target, 1, 1, 1, dst_rp.get(), dst_ci.get(), dst_v.get(), i32, i32, base0, f32),
                  st_ok);

        rocsparse_extract_descr descr = nullptr;
        ASSERT_EQ(rocsparse_create_extract_descr(&descr, source, target, rocsparse_extract_alg_default),
                  st_ok);

        size_t          buf_sz = 0;
        DevBuf<uint8_t> buf(64);

        // 1. buffer_size dispatch: invalid indextype_I
        target->row_type = bad_idx;
        EXPECT_EQ(rocsparse_extract_buffer_size(
                      handle, descr, source, target, rocsparse_extract_stage_analysis, &buf_sz),
                  st_val);
        target->row_type = i32;

        // 2. analysis dispatch: invalid T, I, J
        source->data_type = bad_dt;
        EXPECT_EQ(rocsparse_extract(
                      handle, descr, source, target, rocsparse_extract_stage_analysis, 64, buf.get()),
                  st_val);
        source->data_type = f32;

        target->row_type = bad_idx;
        EXPECT_EQ(rocsparse_extract(
                      handle, descr, source, target, rocsparse_extract_stage_analysis, 64, buf.get()),
                  st_val);
        target->row_type = i32;

        target->col_type = bad_idx;
        EXPECT_EQ(rocsparse_extract(
                      handle, descr, source, target, rocsparse_extract_stage_analysis, 64, buf.get()),
                  st_val);
        target->col_type = i32;

        // 3. compute dispatch: invalid T, I, J
        source->data_type = bad_dt;
        EXPECT_EQ(rocsparse_extract(
                      handle, descr, source, target, rocsparse_extract_stage_compute, 64, buf.get()),
                  st_val);
        source->data_type = f32;

        target->row_type = bad_idx;
        EXPECT_EQ(rocsparse_extract(
                      handle, descr, source, target, rocsparse_extract_stage_compute, 64, buf.get()),
                  st_val);
        target->row_type = i32;

        target->col_type = bad_idx;
        EXPECT_EQ(rocsparse_extract(
                      handle, descr, source, target, rocsparse_extract_stage_compute, 64, buf.get()),
                  st_val);
        target->col_type = i32;

        ASSERT_EQ(rocsparse_destroy_extract_descr(descr), st_ok);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(source), st_ok);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(target), st_ok);
    }

    TEST_F(LcovConv, Gbsr2CsrInvalidTypes)
    {
        Silence  silence;
        MatDescr bsr_descr, csr_descr;
        EXPECT_EQ(rocsparse::gbsr2csr(handle,
                                      dir_r,
                                      1,
                                      1,
                                      bsr_descr,
                                      bad_dt,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      1,
                                      csr_descr,
                                      bad_dt,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      i32,
                                      nullptr),
                  st_val);
        EXPECT_EQ(rocsparse::gbsr2csr(handle,
                                      dir_r,
                                      1,
                                      1,
                                      bsr_descr,
                                      f32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      i32,
                                      nullptr),
                  st_val);
        EXPECT_EQ(rocsparse::gbsr2csr(handle,
                                      dir_r,
                                      1,
                                      1,
                                      bsr_descr,
                                      f32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      bad_idx,
                                      nullptr),
                  st_val);
    }

    TEST_F(LcovConv, GcreateIdentityPermutationInvalidAndDeprecatedTypes)
    {
        Silence silence;
        EXPECT_EQ(rocsparse::gcreate_identity_permutation(handle, 1, u16_idx, nullptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcreate_identity_permutation(handle, 1, bad_idx, nullptr), st_val);
    }

    TEST_F(LcovConv, Gcsc2CsrInvalidTypes)
    {
        Silence silence;
        size_t  buf_sz = 0;
        EXPECT_EQ(rocsparse::gcsc2csr_buffer_size(
                      handle, 1, 1, 1, bad_idx, i32, nullptr, nullptr, rocsparse_action_numeric, &buf_sz),
                  st_val);
        EXPECT_EQ(rocsparse::gcsc2csr(handle,
                                      1,
                                      1,
                                      1,
                                      bad_dt,
                                      i32,
                                      i32,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      rocsparse_action_numeric,
                                      base0,
                                      nullptr),
                  st_val);
    }

    TEST_F(LcovConv, Gcsr2BsrInvalidAndDeprecatedTypes)
    {
        Silence  silence;
        MatDescr csr_descr, bsr_descr;
        EXPECT_EQ(rocsparse::gcsr2bsr(handle,
                                      dir_r,
                                      1,
                                      1,
                                      csr_descr,
                                      bad_dt,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      1,
                                      bsr_descr,
                                      bad_dt,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      i32,
                                      nullptr),
                  st_val);
        EXPECT_EQ(rocsparse::gcsr2bsr(handle,
                                      dir_r,
                                      1,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      u16_idx,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      1,
                                      bsr_descr,
                                      f32,
                                      nullptr,
                                      u16_idx,
                                      nullptr,
                                      i32,
                                      nullptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcsr2bsr(handle,
                                      dir_r,
                                      1,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      1,
                                      bsr_descr,
                                      f32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      i32,
                                      nullptr),
                  st_val);
        EXPECT_EQ(rocsparse::gcsr2bsr(handle,
                                      dir_r,
                                      1,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      1,
                                      bsr_descr,
                                      f32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      bad_idx,
                                      nullptr),
                  st_val);
    }

    TEST_F(LcovConv, Gcsr2BsrNnzInvalidAndDeprecatedTypes)
    {
        Silence  silence;
        MatDescr csr_descr, bsr_descr;
        int64_t  bsr_nnz = 0;

        EXPECT_EQ(rocsparse::gcsr2bsr_nnz(handle,
                                          dir_r,
                                          1,
                                          1,
                                          csr_descr,
                                          u16_idx,
                                          nullptr,
                                          i32,
                                          nullptr,
                                          1,
                                          bsr_descr,
                                          u16_idx,
                                          nullptr,
                                          &bsr_nnz,
                                          rocsparse_pointer_mode_host),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcsr2bsr_nnz(handle,
                                          dir_r,
                                          1,
                                          1,
                                          csr_descr,
                                          bad_idx,
                                          nullptr,
                                          i32,
                                          nullptr,
                                          1,
                                          bsr_descr,
                                          bad_idx,
                                          nullptr,
                                          &bsr_nnz,
                                          rocsparse_pointer_mode_host),
                  st_val);
        EXPECT_EQ(rocsparse::gcsr2bsr_nnz(handle,
                                          dir_r,
                                          1,
                                          1,
                                          csr_descr,
                                          i32,
                                          nullptr,
                                          u16_idx,
                                          nullptr,
                                          1,
                                          bsr_descr,
                                          i32,
                                          nullptr,
                                          &bsr_nnz,
                                          rocsparse_pointer_mode_host),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcsr2bsr_nnz(handle,
                                          dir_r,
                                          1,
                                          1,
                                          csr_descr,
                                          i32,
                                          nullptr,
                                          bad_idx,
                                          nullptr,
                                          1,
                                          bsr_descr,
                                          i32,
                                          nullptr,
                                          &bsr_nnz,
                                          rocsparse_pointer_mode_host),
                  st_val);
    }

    TEST_F(LcovConv, Gcsr2CooInvalidAndDeprecatedTypes)
    {
        Silence silence;
        EXPECT_EQ(rocsparse::gcsr2coo(handle, u16_idx, nullptr, 1, 1, i32, nullptr, base0),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcsr2coo(handle, bad_idx, nullptr, 1, 1, i32, nullptr, base0), st_val);
        for(auto src_it : {i32, i64})
        {
            EXPECT_EQ(rocsparse::gcsr2coo(handle, src_it, nullptr, 1, 1, u16_idx, nullptr, base0),
                      rocsparse_status_not_implemented);
            EXPECT_EQ(rocsparse::gcsr2coo(handle, src_it, nullptr, 1, 1, bad_idx, nullptr, base0),
                      st_val);
        }
    }

    TEST_F(LcovConv, Gcsr2CscInvalidAndDeprecatedTypes)
    {
        Silence silence;
        size_t  buf_sz = 0;
        EXPECT_EQ(rocsparse::gcsr2csc_buffer_size(
                      handle, 1, 1, 1, u16_idx, i32, nullptr, nullptr, rocsparse_action_numeric, &buf_sz),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcsr2csc_buffer_size(
                      handle, 1, 1, 1, bad_idx, i32, nullptr, nullptr, rocsparse_action_numeric, &buf_sz),
                  st_val);
        EXPECT_EQ(rocsparse::gcsr2csc(handle,
                                      1,
                                      1,
                                      1,
                                      bad_dt,
                                      i32,
                                      i32,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      rocsparse_action_numeric,
                                      base0,
                                      nullptr),
                  st_val);
    }

    TEST_F(LcovConv, Gcsr2EllInvalidAndDeprecatedTypes)
    {
        Silence  silence;
        MatDescr csr_descr, ell_descr;
        int64_t  ell_width = 0;

        EXPECT_EQ(rocsparse::gcsr2ell_width(handle,
                                            1,
                                            csr_descr,
                                            u16_idx,
                                            nullptr,
                                            ell_descr,
                                            &ell_width,
                                            rocsparse_pointer_mode_host),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcsr2ell_width(handle,
                                            1,
                                            csr_descr,
                                            bad_idx,
                                            nullptr,
                                            ell_descr,
                                            &ell_width,
                                            rocsparse_pointer_mode_host),
                  st_val);

        EXPECT_EQ(rocsparse::gcsr2ell(handle,
                                      1,
                                      csr_descr,
                                      bad_dt,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      ell_descr,
                                      1,
                                      bad_dt,
                                      nullptr,
                                      i32,
                                      nullptr),
                  st_val);
        EXPECT_EQ(rocsparse::gcsr2ell(handle,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      u16_idx,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      ell_descr,
                                      1,
                                      f32,
                                      nullptr,
                                      i32,
                                      nullptr),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::gcsr2ell(handle,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      ell_descr,
                                      1,
                                      f32,
                                      nullptr,
                                      i32,
                                      nullptr),
                  st_val);
        EXPECT_EQ(rocsparse::gcsr2ell(handle,
                                      1,
                                      csr_descr,
                                      f32,
                                      nullptr,
                                      i32,
                                      nullptr,
                                      bad_idx,
                                      nullptr,
                                      ell_descr,
                                      1,
                                      f32,
                                      nullptr,
                                      bad_idx,
                                      nullptr),
                  st_val);
    }

    TEST_F(LcovConv, GgthrInvalidAndDeprecatedTypes)
    {
        Silence silence;
        EXPECT_EQ(rocsparse::ggthr(handle, 1, f32, nullptr, nullptr, u16_idx, nullptr, base0),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::ggthr(handle, 1, f32, nullptr, nullptr, bad_idx, nullptr, base0), st_val);
    }

    TEST_F(LcovConv, NnzTemplateInvalidDirection)
    {
        Silence silence;
        EXPECT_EQ((rocsparse::nnz_template<int32_t, int32_t, float>(
                      handle, bad_dir, rocsparse_order_column, 1, 1, nullptr, 1, nullptr)),
                  st_val);
    }

    TEST_F(LcovConv, SparseToCsrToSparseInvalidStage)
    {
        Silence               silence;
        DevBuf<int32_t>       rp(2), ci(1);
        DevBuf<float>         val(1);
        rocsparse_spmat_descr source = nullptr;
        rocsparse_spmat_descr target = nullptr;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &source, 1, 1, 1, rp.get(), ci.get(), val.get(), i32, i32, base0, f32),
                  st_ok);
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &target, 1, 1, 1, rp.get(), ci.get(), val.get(), i32, i32, base0, f32),
                  st_ok);

        rocsparse_sparse_to_sparse_descr descr = nullptr;
        ASSERT_EQ(rocsparse_create_sparse_to_sparse_descr(
                      &descr, source, target, rocsparse_sparse_to_sparse_alg_default),
                  st_ok);
        ASSERT_EQ(rocsparse_sparse_to_sparse_permissive(descr), st_ok);

        size_t     buf_sz    = 0;
        const auto bad_stage = static_cast<_rocsparse_sparse_to_sparse_descr::stage>(99);
        EXPECT_EQ(
            rocsparse::sparse_to_csr_to_sparse(handle, descr, source, target, bad_stage, &buf_sz, nullptr),
            st_val);

        ASSERT_EQ(rocsparse_destroy_sparse_to_sparse_descr(descr), st_ok);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(source), st_ok);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(target), st_ok);
    }

    TEST_F(LcovConv, SpsortUnsupportedAndInvalidFormats)
    {
        Silence         silence;
        DevBuf<int32_t> src_rp(std::vector<int32_t>{0, 1});
        DevBuf<int32_t> src_ci(std::vector<int32_t>{0});
        DevBuf<int32_t> dst_rp(2), dst_ci(1);
        DevBuf<float>   src_v(std::vector<float>{1.f});
        DevBuf<float>   dst_v(1);

        rocsparse_spmat_descr source = nullptr;
        rocsparse_spmat_descr target = nullptr;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &source, 1, 1, 1, src_rp.get(), src_ci.get(), src_v.get(), i32, i32, base0, f32),
                  st_ok);
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &target, 1, 1, 1, dst_rp.get(), dst_ci.get(), dst_v.get(), i32, i32, base0, f32),
                  st_ok);

        const rocsparse_spsort_alg alg = rocsparse_spsort_alg_default;

        // Fresh descr for analysis stage tests
        rocsparse_spsort_descr descr_analysis = nullptr;
        ASSERT_EQ(rocsparse_spsort_descr_create(handle, &descr_analysis, nullptr), st_ok);
        ASSERT_EQ(rocsparse_spsort_set_input(
                      handle, descr_analysis, rocsparse_spsort_input_alg, &alg, sizeof(alg), nullptr),
                  st_ok);

        // Descr with analysis already completed (on valid CSR) for compute stage tests
        rocsparse_spsort_descr descr_compute = nullptr;
        ASSERT_EQ(rocsparse_spsort_descr_create(handle, &descr_compute, nullptr), st_ok);
        ASSERT_EQ(rocsparse_spsort_set_input(
                      handle, descr_compute, rocsparse_spsort_input_alg, &alg, sizeof(alg), nullptr),
                  st_ok);
        size_t buf_sz = 0;
        ASSERT_EQ(rocsparse_spsort_buffer_size(handle,
                                               descr_compute,
                                               source,
                                               target,
                                               rocsparse_spsort_stage_analysis,
                                               &buf_sz,
                                               nullptr),
                  st_ok);
        DevBuf<uint8_t> buf(buf_sz > 0 ? buf_sz : 1);
        ASSERT_EQ(rocsparse_spsort(handle,
                                   descr_compute,
                                   source,
                                   target,
                                   rocsparse_spsort_stage_analysis,
                                   buf_sz,
                                   buf_sz > 0 ? buf.get() : nullptr,
                                   nullptr),
                  st_ok);

        const rocsparse_format unsupported_formats[] = {
            rocsparse_format_coo_aos,
            rocsparse_format_bsr,
            rocsparse_format_ell,
            rocsparse_format_bell,
            rocsparse_format_sell,
        };
        for(auto fmt : unsupported_formats)
        {
            source->format = fmt;
            target->format = fmt;
            EXPECT_EQ(rocsparse_spsort(handle,
                                       descr_analysis,
                                       source,
                                       target,
                                       rocsparse_spsort_stage_analysis,
                                       0,
                                       nullptr,
                                       nullptr),
                      rocsparse_status_not_implemented);
            EXPECT_EQ(rocsparse_spsort(handle,
                                       descr_compute,
                                       source,
                                       target,
                                       rocsparse_spsort_stage_compute,
                                       0,
                                       nullptr,
                                       nullptr),
                      rocsparse_status_not_implemented);
        }

        // Invalid format enum -> rocsparse_status_invalid_value
        const auto bad_fmt = static_cast<rocsparse_format>(99);
        source->format     = bad_fmt;
        target->format     = bad_fmt;
        EXPECT_EQ(rocsparse_spsort(handle,
                                   descr_analysis,
                                   source,
                                   target,
                                   rocsparse_spsort_stage_analysis,
                                   0,
                                   nullptr,
                                   nullptr),
                  st_val);
        EXPECT_EQ(rocsparse_spsort(handle,
                                   descr_compute,
                                   source,
                                   target,
                                   rocsparse_spsort_stage_compute,
                                   0,
                                   nullptr,
                                   nullptr),
                  st_val);

        // Restore valid format before destroying
        source->format = rocsparse_format_csr;
        target->format = rocsparse_format_csr;

        ASSERT_EQ(rocsparse_spsort_descr_destroy(handle, descr_analysis, nullptr), st_ok);
        ASSERT_EQ(rocsparse_spsort_descr_destroy(handle, descr_compute, nullptr), st_ok);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(source), st_ok);
        ASSERT_EQ(rocsparse_destroy_spmat_descr(target), st_ok);
    }
} // namespace
