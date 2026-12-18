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

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>

#include "rocsparse-roctx.h"
#include "rocsparse_assign_async.hpp"
#include "rocsparse_blas.hpp"
#include "rocsparse_control.hpp"
#include "rocsparse_csrgeam.hpp"
#include "rocsparse_csrgeam_numeric.hpp"
#include "rocsparse_csrgeam_symbolic.hpp"
#include "rocsparse_csritilu0x_buffer_size.hpp"
#include "rocsparse_csritilu0x_compute.hpp"
#include "rocsparse_csritilu0x_history.hpp"
#include "rocsparse_csritilu0x_preprocess.hpp"
#include "rocsparse_dnvec_descr.hpp"
#include "rocsparse_enum_utils.hpp"
#include "rocsparse_handle.hpp"
#include "rocsparse_spmat_descr.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    class Silence
    {
        std::ostringstream m_out, m_err;
        std::streambuf *   m_old_out, *m_old_err;

    public:
        Silence()
            : m_old_out(std::cout.rdbuf(m_out.rdbuf()))
            , m_old_err(std::cerr.rdbuf(m_err.rdbuf()))
        {
        }
        ~Silence()
        {
            std::cout.rdbuf(m_old_out);
            std::cerr.rdbuf(m_old_err);
        }
    };

    template <typename T>
    struct DevBuf
    {
        T* ptr{nullptr};

        DevBuf() = default;
        explicit DevBuf(size_t count)
        {
            if(count > 0)
            {
                EXPECT_EQ(hipMalloc(&ptr, count * sizeof(T)), hipSuccess);
            }
        }
        explicit DevBuf(const std::vector<T>& host)
            : DevBuf(host.size())
        {
            if(!host.empty())
            {
                EXPECT_EQ(
                    hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
                    hipSuccess);
            }
        }
        DevBuf(std::initializer_list<T> init)
            : DevBuf(std::vector<T>(init))
        {
        }
        ~DevBuf()
        {
            if(ptr != nullptr)
            {
                (void)hipFree(ptr);
            }
        }
        DevBuf(const DevBuf&)            = delete;
        DevBuf& operator=(const DevBuf&) = delete;
    };

    class LcovOtherTest : public ::testing::Test
    {
    protected:
        rocsparse_handle handle{nullptr};

        void SetUp() override
        {
            ASSERT_EQ(rocsparse_create_handle(&handle), rocsparse_status_success);
        }
        void TearDown() override
        {
            if(handle != nullptr)
            {
                EXPECT_EQ(rocsparse_destroy_handle(handle), rocsparse_status_success);
            }
        }
    };

    template <typename E>
    void check_to_string_all(std::initializer_list<std::pair<E, const char*>> valid_values)
    {
        for(const auto& [v, expected] : valid_values)
        {
            const char* s = rocsparse::enum_utils::to_string(v);
            ASSERT_NE(s, nullptr);
            EXPECT_STREQ(s, expected);
        }
    }

    // -------------------------------------------------------------------------
    // 1. Auxiliary: enum_utils::to_string specializations in rocsparse_auxiliary.cpp
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, AuxiliaryEnumToString)
    {
        check_to_string_all<rocsparse_status>(
            {{rocsparse_status_success, "success"},
             {rocsparse_status_invalid_handle, "invalid handle"},
             {rocsparse_status_not_implemented, "not implemented"},
             {rocsparse_status_invalid_pointer, "invalid pointer"},
             {rocsparse_status_invalid_size, "invalid size"},
             {rocsparse_status_memory_error, "memory error"},
             {rocsparse_status_internal_error, "internal error"},
             {rocsparse_status_invalid_value, "invalid value"},
             {rocsparse_status_arch_mismatch, "arch mismatch"},
             {rocsparse_status_zero_pivot, "zero pivot"},
             {rocsparse_status_not_initialized, "not initialized"},
             {rocsparse_status_type_mismatch, "type mismatch"},
             {rocsparse_status_requires_sorted_storage, "requires sorted storage"},
             {rocsparse_status_thrown_exception, "thrown exception"},
             {rocsparse_status_continue, "continue"}});

        check_to_string_all<rocsparse_pointer_mode>(
            {{rocsparse_pointer_mode_device, "rocsparse_pointer_mode_device"},
             {rocsparse_pointer_mode_host, "rocsparse_pointer_mode_host"}});

        check_to_string_all<rocsparse_spmat_attribute>(
            {{rocsparse_spmat_fill_mode, "rocsparse_spmat_fill_mode"},
             {rocsparse_spmat_diag_type, "rocsparse_spmat_diag_type"},
             {rocsparse_spmat_matrix_type, "rocsparse_spmat_matrix_type"},
             {rocsparse_spmat_storage_mode, "rocsparse_spmat_storage_mode"}});

        check_to_string_all<rocsparse_diag_type>(
            {{rocsparse_diag_type_unit, "rocsparse_diag_type_unit"},
             {rocsparse_diag_type_non_unit, "rocsparse_diag_type_non_unit"}});

        check_to_string_all<rocsparse_fill_mode>(
            {{rocsparse_fill_mode_lower, "rocsparse_fill_mode_lower"},
             {rocsparse_fill_mode_upper, "rocsparse_fill_mode_upper"}});

        check_to_string_all<rocsparse_storage_mode>(
            {{rocsparse_storage_mode_sorted, "rocsparse_storage_mode_sorted"},
             {rocsparse_storage_mode_unsorted, "rocsparse_storage_mode_unsorted"}});

        check_to_string_all<rocsparse_index_base>(
            {{rocsparse_index_base_zero, "rocsparse_index_base_zero"},
             {rocsparse_index_base_one, "rocsparse_index_base_one"}});

        check_to_string_all<rocsparse_matrix_type>(
            {{rocsparse_matrix_type_general, "rocsparse_matrix_type_general"},
             {rocsparse_matrix_type_symmetric, "rocsparse_matrix_type_symmetric"},
             {rocsparse_matrix_type_hermitian, "rocsparse_matrix_type_hermitian"},
             {rocsparse_matrix_type_triangular, "rocsparse_matrix_type_triangular"}});

        check_to_string_all<rocsparse_direction>(
            {{rocsparse_direction_row, "rocsparse_direction_row"},
             {rocsparse_direction_column, "rocsparse_direction_column"}});

        check_to_string_all<rocsparse_operation>(
            {{rocsparse_operation_none, "rocsparse_operation_none"},
             {rocsparse_operation_transpose, "rocsparse_operation_transpose"},
             {rocsparse_operation_conjugate_transpose, "rocsparse_operation_conjugate_transpose"}});

        check_to_string_all<rocsparse_indextype>(
            {{deprecated_rocsparse_indextype_u16, "deprecated_rocsparse_indextype_u16"},
             {rocsparse_indextype_i32, "rocsparse_indextype_i32"},
             {rocsparse_indextype_i64, "rocsparse_indextype_i64"}});

        check_to_string_all<rocsparse_datatype>(
            {{rocsparse_datatype_f16_r, "rocsparse_datatype_f16_r"},
             {rocsparse_datatype_f32_r, "rocsparse_datatype_f32_r"},
             {rocsparse_datatype_f64_r, "rocsparse_datatype_f64_r"},
             {rocsparse_datatype_f32_c, "rocsparse_datatype_f32_c"},
             {rocsparse_datatype_f64_c, "rocsparse_datatype_f64_c"},
             {rocsparse_datatype_i8_r, "rocsparse_datatype_i8_r"},
             {rocsparse_datatype_u8_r, "rocsparse_datatype_u8_r"},
             {rocsparse_datatype_i32_r, "rocsparse_datatype_i32_r"},
             {rocsparse_datatype_u32_r, "rocsparse_datatype_u32_r"},
             {rocsparse_datatype_bf16_r, "rocsparse_datatype_bf16_r"}});

        check_to_string_all<rocsparse_order>({{rocsparse_order_row, "rocsparse_order_row"},
                                              {rocsparse_order_column, "rocsparse_order_column"}});

        check_to_string_all<rocsparse_action>(
            {{rocsparse_action_numeric, "rocsparse_action_numeric"},
             {rocsparse_action_symbolic, "rocsparse_action_symbolic"}});

        check_to_string_all<rocsparse_solve_policy>(
            {{rocsparse_solve_policy_auto, "rocsparse_solve_policy_auto"}});

        check_to_string_all<rocsparse_analysis_policy>(
            {{rocsparse_analysis_policy_reuse, "rocsparse_analysis_policy_reuse"},
             {rocsparse_analysis_policy_force, "rocsparse_analysis_policy_force"}});

        check_to_string_all<rocsparse_format>(
            {{rocsparse_format_coo, "rocsparse_format_coo"},
             {rocsparse_format_coo_aos, "rocsparse_format_coo_aos"},
             {rocsparse_format_csr, "rocsparse_format_csr"},
             {rocsparse_format_csc, "rocsparse_format_csc"},
             {rocsparse_format_ell, "rocsparse_format_ell"},
             {rocsparse_format_bell, "rocsparse_format_bell"},
             {rocsparse_format_bsr, "rocsparse_format_bsr"},
             {rocsparse_format_sell, "rocsparse_format_sell"}});
    }

    // -------------------------------------------------------------------------
    // 2. Auxiliary: dnvec_copy_data kernel launch for f16, i32, u32, i8, u8, bf16
    // -------------------------------------------------------------------------
    template <typename T>
    void test_dnvec_copy_strided(rocsparse_handle handle, rocsparse_datatype dt)
    {
        // batch_count = 2, size = 2, inc = 2, batch_stride = 4 bypasses the
        // hipMemcpy fast paths and launches dnvec_copy_data_kernel via find_T.
        const int64_t size         = 2;
        const int64_t batch_count  = 2;
        const int64_t inc          = 2;
        const int64_t batch_stride = 4;
        const size_t  total        = static_cast<size_t>(batch_count * batch_stride);

        std::vector<T> h_src(total);
        for(size_t i = 0; i < total; ++i)
        {
            h_src[i] = static_cast<T>(static_cast<int32_t>(i + 1));
        }
        std::vector<T> h_dst(total, static_cast<T>(0));

        DevBuf<T> d_src(h_src);
        DevBuf<T> d_dst(h_dst);

        rocsparse_dnvec_descr src_descr{};
        rocsparse_dnvec_descr dst_descr{};
        ASSERT_EQ(rocsparse_create_dnvec_descr(&src_descr, size, d_src.ptr, dt),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&dst_descr, size, d_dst.ptr, dt),
                  rocsparse_status_success);

        src_descr->batch_count  = batch_count;
        src_descr->batch_stride = batch_stride;
        src_descr->inc          = inc;
        dst_descr->batch_count  = batch_count;
        dst_descr->batch_stride = batch_stride;
        dst_descr->inc          = inc;

        EXPECT_EQ(rocsparse::dnvec_copy_data(handle, src_descr, dst_descr, nullptr),
                  rocsparse_status_success);
        ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);

        ASSERT_EQ(hipMemcpy(h_dst.data(), d_dst.ptr, total * sizeof(T), hipMemcpyDeviceToHost),
                  hipSuccess);

        const T zero{};
        for(int64_t b = 0; b < batch_count; ++b)
        {
            for(int64_t i = 0; i < size; ++i)
            {
                const size_t idx = static_cast<size_t>(b * batch_stride + i * inc);
                EXPECT_EQ(std::memcmp(&h_dst[idx], &h_src[idx], sizeof(T)), 0);
                EXPECT_EQ(std::memcmp(&h_dst[idx + 1], &zero, sizeof(T)), 0);
            }
        }

        EXPECT_EQ(rocsparse_destroy_dnvec_descr(src_descr), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(dst_descr), rocsparse_status_success);
    }

    TEST_F(LcovOtherTest, DnvecCopyDataAllTypes)
    {
        test_dnvec_copy_strided<_Float16>(handle, rocsparse_datatype_f16_r);
        test_dnvec_copy_strided<int32_t>(handle, rocsparse_datatype_i32_r);
        test_dnvec_copy_strided<uint32_t>(handle, rocsparse_datatype_u32_r);
        test_dnvec_copy_strided<int8_t>(handle, rocsparse_datatype_i8_r);
        test_dnvec_copy_strided<uint8_t>(handle, rocsparse_datatype_u8_r);
        test_dnvec_copy_strided<rocsparse_bfloat16>(handle, rocsparse_datatype_bf16_r);
    }

    // -------------------------------------------------------------------------
    // 3. Common: assign_max_async u16 and invalid indextype
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, CommonAssignMaxAsync)
    {
        DevBuf<int32_t> d_buf(4);
        EXPECT_EQ(rocsparse::assign_max_async(
                      4, deprecated_rocsparse_indextype_u16, d_buf.ptr, handle->stream),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(rocsparse::assign_max_async(
                      4, static_cast<rocsparse_indextype>(0), d_buf.ptr, handle->stream),
                  rocsparse_status_invalid_value);
    }

    // -------------------------------------------------------------------------
    // 4. Common: rocsparse_blas to_string and invalid blas_impl fallbacks
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, CommonBlasInvalidImplAndToString)
    {
        check_to_string_all<rocsparse::blas_impl>(
            {{rocsparse::blas_impl_none, "rocsparse::blas_impl_none"},
             {rocsparse::blas_impl_default, "rocsparse::blas_impl_default"},
             {rocsparse::blas_impl_rocblas, "rocsparse::blas_impl_rocblas"}});

        rocsparse::blas_handle bh{nullptr};
        ASSERT_EQ(rocsparse::blas_create_handle(&bh, rocsparse::blas_impl_none),
                  rocsparse_status_success);
        ASSERT_NE(bh, nullptr);

        bh->blas_impl = static_cast<rocsparse::blas_impl>(99);

        EXPECT_EQ(rocsparse::blas_set_stream(bh, handle->stream), rocsparse_status_invalid_value);
        EXPECT_EQ(rocsparse::blas_set_pointer_mode(bh, rocsparse_pointer_mode_host),
                  rocsparse_status_invalid_value);
        EXPECT_EQ(rocsparse::blas_gemm_ex(bh,
                                          rocsparse_operation_none,
                                          rocsparse_operation_none,
                                          1,
                                          1,
                                          1,
                                          nullptr,
                                          nullptr,
                                          rocsparse_datatype_f32_r,
                                          1,
                                          nullptr,
                                          rocsparse_datatype_f32_r,
                                          1,
                                          nullptr,
                                          nullptr,
                                          rocsparse_datatype_f32_r,
                                          1,
                                          nullptr,
                                          rocsparse_datatype_f32_r,
                                          1,
                                          rocsparse_datatype_f32_r,
                                          rocsparse::blas_gemm_alg_standard,
                                          0,
                                          0),
                  rocsparse_status_invalid_value);

        bh->blas_impl = rocsparse::blas_impl_none;
        EXPECT_EQ(rocsparse::blas_destroy_handle(bh), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 5. Common: rocsparse_roctx enable/disable/state
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, CommonRoctx)
    {
        const int initial = rocsparse_state_roctx();

        rocsparse_enable_roctx();
        EXPECT_EQ(rocsparse_state_roctx(), 1);

        rocsparse_disable_roctx();
        EXPECT_EQ(rocsparse_state_roctx(), 0);

        if(initial != 0)
        {
            rocsparse_enable_roctx();
        }
    }

    // -------------------------------------------------------------------------
    // 6. Extra: bsrgeam with block_dim > 32
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, ExtraBsrgeamBlockDimGt32)
    {
        const rocsparse_int block_dim = 33;
        const size_t        blk_elems = static_cast<size_t>(block_dim * block_dim);

        DevBuf<rocsparse_int> d_row_ptr({0, 1});
        DevBuf<rocsparse_int> d_col_ind({0});
        DevBuf<float>         d_val(blk_elems);
        DevBuf<rocsparse_int> d_col_ind_C(1);
        DevBuf<float>         d_val_C(blk_elems);

        rocsparse_mat_descr descr{};
        ASSERT_EQ(rocsparse_create_mat_descr(&descr), rocsparse_status_success);

        const float alpha = 1.0f;
        const float beta  = 1.0f;
        EXPECT_EQ(rocsparse_sbsrgeam(handle,
                                     rocsparse_direction_row,
                                     1,
                                     1,
                                     block_dim,
                                     &alpha,
                                     descr,
                                     1,
                                     d_val.ptr,
                                     d_row_ptr.ptr,
                                     d_col_ind.ptr,
                                     &beta,
                                     descr,
                                     1,
                                     d_val.ptr,
                                     d_row_ptr.ptr,
                                     d_col_ind.ptr,
                                     descr,
                                     d_val_C.ptr,
                                     d_row_ptr.ptr,
                                     d_col_ind_C.ptr),
                  rocsparse_status_not_implemented);

        EXPECT_EQ(rocsparse_destroy_mat_descr(descr), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 7. Extra: bsrgemm_calc with block_dim > 32
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, ExtraBsrgemmCalcBlockDimGt32)
    {
        const rocsparse_int block_dim = 33;
        const size_t        blk_elems = static_cast<size_t>(block_dim * block_dim);

        DevBuf<rocsparse_int> d_row_ptr({0, 1});
        DevBuf<rocsparse_int> d_col_ind({0});
        DevBuf<float>         d_val(blk_elems);
        DevBuf<rocsparse_int> d_row_ptr_C(2);
        DevBuf<rocsparse_int> d_col_ind_C(1);
        DevBuf<float>         d_val_C(blk_elems);

        rocsparse_mat_descr descr{};
        rocsparse_mat_info  info_C{};
        ASSERT_EQ(rocsparse_create_mat_descr(&descr), rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_mat_info(&info_C), rocsparse_status_success);

        const float alpha    = 1.0f;
        size_t      buf_size = 0;
        ASSERT_EQ(rocsparse_sbsrgemm_buffer_size(handle,
                                                 rocsparse_direction_row,
                                                 rocsparse_operation_none,
                                                 rocsparse_operation_none,
                                                 1,
                                                 1,
                                                 1,
                                                 block_dim,
                                                 &alpha,
                                                 descr,
                                                 1,
                                                 d_row_ptr.ptr,
                                                 d_col_ind.ptr,
                                                 descr,
                                                 1,
                                                 d_row_ptr.ptr,
                                                 d_col_ind.ptr,
                                                 nullptr,
                                                 descr,
                                                 0,
                                                 nullptr,
                                                 nullptr,
                                                 info_C,
                                                 &buf_size),
                  rocsparse_status_success);

        DevBuf<char>  d_buf(buf_size > 0 ? buf_size : 1);
        rocsparse_int nnzb_C = 0;
        ASSERT_EQ(rocsparse_bsrgemm_nnzb(handle,
                                         rocsparse_direction_row,
                                         rocsparse_operation_none,
                                         rocsparse_operation_none,
                                         1,
                                         1,
                                         1,
                                         block_dim,
                                         descr,
                                         1,
                                         d_row_ptr.ptr,
                                         d_col_ind.ptr,
                                         descr,
                                         1,
                                         d_row_ptr.ptr,
                                         d_col_ind.ptr,
                                         descr,
                                         0,
                                         nullptr,
                                         nullptr,
                                         descr,
                                         d_row_ptr_C.ptr,
                                         &nnzb_C,
                                         info_C,
                                         d_buf.ptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_sbsrgemm(handle,
                                     rocsparse_direction_row,
                                     rocsparse_operation_none,
                                     rocsparse_operation_none,
                                     1,
                                     1,
                                     1,
                                     block_dim,
                                     &alpha,
                                     descr,
                                     1,
                                     d_val.ptr,
                                     d_row_ptr.ptr,
                                     d_col_ind.ptr,
                                     descr,
                                     1,
                                     d_val.ptr,
                                     d_row_ptr.ptr,
                                     d_col_ind.ptr,
                                     nullptr,
                                     descr,
                                     0,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     descr,
                                     d_val_C.ptr,
                                     d_row_ptr_C.ptr,
                                     d_col_ind_C.ptr,
                                     info_C,
                                     d_buf.ptr),
                  rocsparse_status_not_implemented);

        EXPECT_EQ(rocsparse_destroy_mat_info(info_C), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_mat_descr(descr), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 8. Extra: csrgeam{,_nnz,_numeric,_symbolic} invalid dispatch configs
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, ExtraCsrgeamFindInvalidConfig)
    {
        Silence             silence;
        rocsparse_mat_descr descr{};
        ASSERT_EQ(rocsparse_create_mat_descr(&descr), rocsparse_status_success);

        const int8_t alpha = 1;
        const int8_t beta  = 1;

        EXPECT_EQ(rocsparse::csrgeam(handle,
                                     rocsparse_operation_none,
                                     rocsparse_operation_none,
                                     1,
                                     1,
                                     rocsparse_datatype_i8_r,
                                     &alpha,
                                     descr,
                                     1,
                                     rocsparse_datatype_i8_r,
                                     nullptr,
                                     rocsparse_indextype_i32,
                                     nullptr,
                                     rocsparse_indextype_i32,
                                     nullptr,
                                     rocsparse_datatype_i8_r,
                                     &beta,
                                     descr,
                                     1,
                                     rocsparse_datatype_i8_r,
                                     nullptr,
                                     rocsparse_indextype_i32,
                                     nullptr,
                                     rocsparse_indextype_i32,
                                     nullptr,
                                     descr,
                                     rocsparse_datatype_i8_r,
                                     nullptr,
                                     rocsparse_indextype_i32,
                                     nullptr,
                                     rocsparse_indextype_i32,
                                     nullptr,
                                     nullptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse::csrgeam_nnz(handle,
                                         nullptr,
                                         rocsparse_operation_none,
                                         rocsparse_operation_none,
                                         1,
                                         1,
                                         descr,
                                         1,
                                         deprecated_rocsparse_indextype_u16,
                                         nullptr,
                                         rocsparse_indextype_i32,
                                         nullptr,
                                         descr,
                                         1,
                                         deprecated_rocsparse_indextype_u16,
                                         nullptr,
                                         rocsparse_indextype_i32,
                                         nullptr,
                                         descr,
                                         deprecated_rocsparse_indextype_u16,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         false),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse::csrgeam_numeric(handle,
                                             rocsparse_operation_none,
                                             rocsparse_operation_none,
                                             1,
                                             1,
                                             rocsparse_datatype_i8_r,
                                             &alpha,
                                             descr,
                                             1,
                                             rocsparse_datatype_i8_r,
                                             nullptr,
                                             rocsparse_indextype_i32,
                                             nullptr,
                                             rocsparse_indextype_i32,
                                             nullptr,
                                             rocsparse_datatype_i8_r,
                                             &beta,
                                             descr,
                                             1,
                                             rocsparse_datatype_i8_r,
                                             nullptr,
                                             rocsparse_indextype_i32,
                                             nullptr,
                                             rocsparse_indextype_i32,
                                             nullptr,
                                             descr,
                                             rocsparse_datatype_i8_r,
                                             nullptr,
                                             rocsparse_indextype_i32,
                                             nullptr,
                                             rocsparse_indextype_i32,
                                             nullptr,
                                             nullptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse::csrgeam_symbolic(handle,
                                              rocsparse_operation_none,
                                              rocsparse_operation_none,
                                              1,
                                              1,
                                              descr,
                                              1,
                                              deprecated_rocsparse_indextype_u16,
                                              nullptr,
                                              rocsparse_indextype_i32,
                                              nullptr,
                                              descr,
                                              1,
                                              deprecated_rocsparse_indextype_u16,
                                              nullptr,
                                              rocsparse_indextype_i32,
                                              nullptr,
                                              descr,
                                              deprecated_rocsparse_indextype_u16,
                                              nullptr,
                                              rocsparse_indextype_i32,
                                              nullptr,
                                              nullptr),
                  rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_destroy_mat_descr(descr), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 9. Extra: spgeam enum to_string + invalid format fallback
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, ExtraSpgeamEnumAndFallback)
    {
        check_to_string_all<rocsparse_spgeam_alg>(
            {{rocsparse_spgeam_alg_default, "rocsparse_spgeam_alg_default"}});

        check_to_string_all<rocsparse_spgeam_stage>(
            {{rocsparse_spgeam_stage_analysis, "rocsparse_spgeam_stage_analysis"},
             {rocsparse_spgeam_stage_compute, "rocsparse_spgeam_stage_compute"},
             {rocsparse_spgeam_stage_symbolic_compute, "rocsparse_spgeam_stage_symbolic_compute"},
             {rocsparse_spgeam_stage_numeric_compute, "rocsparse_spgeam_stage_numeric_compute"},
             {rocsparse_spgeam_stage_symbolic_analysis, "rocsparse_spgeam_stage_symbolic_analysis"},
             {rocsparse_spgeam_stage_numeric_analysis, "rocsparse_spgeam_stage_numeric_analysis"}});

        check_to_string_all<rocsparse_spgeam_input>(
            {{rocsparse_spgeam_input_alg, "rocsparse_spgeam_input_alg"},
             {rocsparse_spgeam_input_scalar_datatype, "rocsparse_spgeam_input_scalar_datatype"},
             {rocsparse_spgeam_input_compute_datatype, "rocsparse_spgeam_input_compute_datatype"},
             {rocsparse_spgeam_input_operation_A, "rocsparse_spgeam_input_operation_A"},
             {rocsparse_spgeam_input_operation_B, "rocsparse_spgeam_input_operation_B"},
             {rocsparse_spgeam_input_scalar_alpha, "rocsparse_spgeam_input_scalar_alpha"},
             {rocsparse_spgeam_input_scalar_beta, "rocsparse_spgeam_input_scalar_beta"}});

        check_to_string_all<rocsparse_spgeam_output>(
            {{rocsparse_spgeam_output_nnz, "rocsparse_spgeam_output_nnz"}});

        DevBuf<int32_t> d_row({0, 1});
        DevBuf<int32_t> d_col({0});
        DevBuf<float>   d_val({1.0f});
        DevBuf<int32_t> d_row_C(2);
        DevBuf<int32_t> d_col_C(1);
        DevBuf<float>   d_val_C(1);

        rocsparse_spmat_descr A{}, B{}, C{};
        ASSERT_EQ(rocsparse_create_csr_descr(&A,
                                             1,
                                             1,
                                             1,
                                             d_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_csr_descr(&B,
                                             1,
                                             1,
                                             1,
                                             d_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_csr_descr(&C,
                                             1,
                                             1,
                                             0,
                                             d_row_C.ptr,
                                             nullptr,
                                             nullptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        rocsparse_spgeam_descr descr{};
        ASSERT_EQ(rocsparse_create_spgeam_descr(&descr), rocsparse_status_success);

        const rocsparse_spgeam_alg alg   = rocsparse_spgeam_alg_default;
        const rocsparse_datatype   dt    = rocsparse_datatype_f32_r;
        const rocsparse_operation  op    = rocsparse_operation_none;
        const float                one   = 1.0f;
        const void*                p_one = &one;
        ASSERT_EQ(rocsparse_spgeam_set_input(
                      handle, descr, rocsparse_spgeam_input_alg, &alg, sizeof(alg), nullptr),
                  rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spgeam_set_input(
                handle, descr, rocsparse_spgeam_input_scalar_datatype, &dt, sizeof(dt), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spgeam_set_input(
                handle, descr, rocsparse_spgeam_input_compute_datatype, &dt, sizeof(dt), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(rocsparse_spgeam_set_input(
                      handle, descr, rocsparse_spgeam_input_operation_A, &op, sizeof(op), nullptr),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_spgeam_set_input(
                      handle, descr, rocsparse_spgeam_input_operation_B, &op, sizeof(op), nullptr),
                  rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spgeam_set_input(
                handle, descr, rocsparse_spgeam_input_scalar_alpha, &p_one, sizeof(p_one), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spgeam_set_input(
                handle, descr, rocsparse_spgeam_input_scalar_beta, &p_one, sizeof(p_one), nullptr),
            rocsparse_status_success);

        size_t buf_size = 0;
        ASSERT_EQ(rocsparse_spgeam_buffer_size(
                      handle, descr, A, B, C, rocsparse_spgeam_stage_analysis, &buf_size, nullptr),
                  rocsparse_status_success);
        DevBuf<char> d_buf(buf_size > 0 ? buf_size : 1);
        ASSERT_EQ(rocsparse_spgeam(handle,
                                   descr,
                                   A,
                                   B,
                                   C,
                                   rocsparse_spgeam_stage_analysis,
                                   buf_size,
                                   d_buf.ptr,
                                   nullptr),
                  rocsparse_status_success);

        ASSERT_EQ(rocsparse_csr_set_pointers(C, d_row_C.ptr, d_col_C.ptr, d_val_C.ptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_destroy_spgeam_descr(descr), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(B), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(C), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 10. Extra: spgemm invalid row_type fallback
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, ExtraSpgemmInvalidRowType)
    {
        DevBuf<int32_t> d_row({0, 1});
        DevBuf<int32_t> d_col({0});
        DevBuf<float>   d_val({1.0f});

        rocsparse_spmat_descr A{}, B{}, D{}, C{};
        for(auto** p : {&A, &B, &D, &C})
        {
            ASSERT_EQ(rocsparse_create_csr_descr(p,
                                                 1,
                                                 1,
                                                 1,
                                                 d_row.ptr,
                                                 d_col.ptr,
                                                 d_val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r),
                      rocsparse_status_success);
        }

        const rocsparse_indextype bad = static_cast<rocsparse_indextype>(0);
        A->row_type                   = bad;
        B->row_type                   = bad;
        D->row_type                   = bad;
        C->row_type                   = bad;

        const float alpha    = 1.0f;
        const float beta     = 0.0f;
        size_t      buf_size = 0;
        EXPECT_EQ(rocsparse_spgemm(handle,
                                   rocsparse_operation_none,
                                   rocsparse_operation_none,
                                   &alpha,
                                   A,
                                   B,
                                   &beta,
                                   D,
                                   C,
                                   rocsparse_datatype_f32_r,
                                   rocsparse_spgemm_alg_default,
                                   rocsparse_spgemm_stage_buffer_size,
                                   &buf_size,
                                   nullptr),
                  rocsparse_status_invalid_value);

        A->row_type = rocsparse_indextype_i32;
        B->row_type = rocsparse_indextype_i32;
        D->row_type = rocsparse_indextype_i32;
        C->row_type = rocsparse_indextype_i32;

        EXPECT_EQ(rocsparse_destroy_spmat_descr(A), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(B), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(D), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(C), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 11. Generic: spic0 unsupported format (analysis & compute) + invalid format
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, GenericSpic0UnsupportedAndInvalidFormat)
    {
        DevBuf<int32_t> d_row({0, 1, 2});
        DevBuf<int32_t> d_col({0, 1});
        DevBuf<float>   d_val({4.0f, 4.0f});
        DevBuf<int32_t> d_coo_row({0, 1});

        rocsparse_spmat_descr A_csr{}, A_coo{};
        ASSERT_EQ(rocsparse_create_csr_descr(&A_csr,
                                             2,
                                             2,
                                             2,
                                             d_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_coo_descr(&A_coo,
                                             2,
                                             2,
                                             2,
                                             d_coo_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        rocsparse_spic0_descr descr{};
        ASSERT_EQ(rocsparse_spic0_descr_create(handle, &descr, nullptr), rocsparse_status_success);
        const rocsparse_datatype        dt  = rocsparse_datatype_f32_r;
        const rocsparse_analysis_policy ap  = rocsparse_analysis_policy_reuse;
        const rocsparse_spic0_alg       alg = rocsparse_spic0_alg_default;
        ASSERT_EQ(
            rocsparse_spic0_set_input(
                handle, descr, rocsparse_spic0_input_compute_datatype, &dt, sizeof(dt), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spic0_set_input(
                handle, descr, rocsparse_spic0_input_analysis_policy, &ap, sizeof(ap), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(rocsparse_spic0_set_input(
                      handle, descr, rocsparse_spic0_input_alg, &alg, sizeof(alg), nullptr),
                  rocsparse_status_success);

        DevBuf<char> d_dummy(64);
        // Analysis with COO -> not_implemented
        EXPECT_EQ(rocsparse_spic0(handle,
                                  descr,
                                  A_coo,
                                  A_coo,
                                  rocsparse_spic0_stage_analysis,
                                  64,
                                  d_dummy.ptr,
                                  nullptr),
                  rocsparse_status_not_implemented);

        // Run valid CSR analysis so previous_stage != -1
        size_t buf_size = 0;
        ASSERT_EQ(
            rocsparse_spic0_buffer_size(
                handle, descr, A_csr, A_csr, rocsparse_spic0_stage_analysis, &buf_size, nullptr),
            rocsparse_status_success);
        DevBuf<char> d_buf(buf_size > 0 ? buf_size : 1);
        ASSERT_EQ(rocsparse_spic0(handle,
                                  descr,
                                  A_csr,
                                  A_csr,
                                  rocsparse_spic0_stage_analysis,
                                  buf_size,
                                  d_buf.ptr,
                                  nullptr),
                  rocsparse_status_success);

        // Compute with COO -> not_implemented
        EXPECT_EQ(rocsparse_spic0(handle,
                                  descr,
                                  A_coo,
                                  A_coo,
                                  rocsparse_spic0_stage_compute,
                                  64,
                                  d_dummy.ptr,
                                  nullptr),
                  rocsparse_status_not_implemented);

        EXPECT_EQ(rocsparse_spic0_descr_destroy(handle, descr, nullptr), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A_csr), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A_coo), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 12. Generic: spildlt0 unsupported format (analysis & compute) + invalid format
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, GenericSpildlt0UnsupportedAndInvalidFormat)
    {
        DevBuf<int32_t> d_row({0, 1, 2});
        DevBuf<int32_t> d_col({0, 1});
        DevBuf<float>   d_val({4.0f, 4.0f});
        DevBuf<int32_t> d_coo_row({0, 1});

        rocsparse_spmat_descr A_csr{}, A_coo{};
        ASSERT_EQ(rocsparse_create_csr_descr(&A_csr,
                                             2,
                                             2,
                                             2,
                                             d_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_coo_descr(&A_coo,
                                             2,
                                             2,
                                             2,
                                             d_coo_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        rocsparse_spildlt0_descr descr{};
        ASSERT_EQ(rocsparse_spildlt0_descr_create(handle, &descr, nullptr),
                  rocsparse_status_success);
        const rocsparse_datatype        dt  = rocsparse_datatype_f32_r;
        const rocsparse_analysis_policy ap  = rocsparse_analysis_policy_reuse;
        const rocsparse_spildlt0_alg    alg = rocsparse_spildlt0_alg_default;
        ASSERT_EQ(
            rocsparse_spildlt0_set_input(
                handle, descr, rocsparse_spildlt0_input_compute_datatype, &dt, sizeof(dt), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spildlt0_set_input(
                handle, descr, rocsparse_spildlt0_input_analysis_policy, &ap, sizeof(ap), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(rocsparse_spildlt0_set_input(
                      handle, descr, rocsparse_spildlt0_input_alg, &alg, sizeof(alg), nullptr),
                  rocsparse_status_success);

        DevBuf<char> d_dummy(64);
        EXPECT_EQ(rocsparse_spildlt0(handle,
                                     descr,
                                     A_coo,
                                     A_coo,
                                     rocsparse_spildlt0_stage_analysis,
                                     64,
                                     d_dummy.ptr,
                                     nullptr),
                  rocsparse_status_not_implemented);

        size_t buf_size = 0;
        ASSERT_EQ(
            rocsparse_spildlt0_buffer_size(
                handle, descr, A_csr, A_csr, rocsparse_spildlt0_stage_analysis, &buf_size, nullptr),
            rocsparse_status_success);
        DevBuf<char> d_buf(buf_size > 0 ? buf_size : 1);
        ASSERT_EQ(rocsparse_spildlt0(handle,
                                     descr,
                                     A_csr,
                                     A_csr,
                                     rocsparse_spildlt0_stage_analysis,
                                     buf_size,
                                     d_buf.ptr,
                                     nullptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_spildlt0(handle,
                                     descr,
                                     A_coo,
                                     A_coo,
                                     rocsparse_spildlt0_stage_compute,
                                     64,
                                     d_dummy.ptr,
                                     nullptr),
                  rocsparse_status_not_implemented);

        EXPECT_EQ(rocsparse_spildlt0_descr_destroy(handle, descr, nullptr),
                  rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A_csr), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A_coo), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 13. Generic: spilu0 unsupported format (analysis & compute) + invalid format
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, GenericSpilu0UnsupportedAndInvalidFormat)
    {
        DevBuf<int32_t> d_row({0, 1, 2});
        DevBuf<int32_t> d_col({0, 1});
        DevBuf<float>   d_val({4.0f, 4.0f});
        DevBuf<int32_t> d_coo_row({0, 1});

        rocsparse_spmat_descr A_csr{}, A_coo{};
        ASSERT_EQ(rocsparse_create_csr_descr(&A_csr,
                                             2,
                                             2,
                                             2,
                                             d_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_coo_descr(&A_coo,
                                             2,
                                             2,
                                             2,
                                             d_coo_row.ptr,
                                             d_col.ptr,
                                             d_val.ptr,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        rocsparse_spilu0_descr descr{};
        ASSERT_EQ(rocsparse_spilu0_descr_create(handle, &descr, nullptr), rocsparse_status_success);
        const rocsparse_datatype        dt  = rocsparse_datatype_f32_r;
        const rocsparse_analysis_policy ap  = rocsparse_analysis_policy_reuse;
        const rocsparse_spilu0_alg      alg = rocsparse_spilu0_alg_default;
        ASSERT_EQ(
            rocsparse_spilu0_set_input(
                handle, descr, rocsparse_spilu0_input_compute_datatype, &dt, sizeof(dt), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spilu0_set_input(
                handle, descr, rocsparse_spilu0_input_analysis_policy, &ap, sizeof(ap), nullptr),
            rocsparse_status_success);
        ASSERT_EQ(rocsparse_spilu0_set_input(
                      handle, descr, rocsparse_spilu0_input_alg, &alg, sizeof(alg), nullptr),
                  rocsparse_status_success);

        DevBuf<char> d_dummy(64);
        EXPECT_EQ(rocsparse_spilu0(handle,
                                   descr,
                                   A_coo,
                                   A_coo,
                                   rocsparse_spilu0_stage_analysis,
                                   64,
                                   d_dummy.ptr,
                                   nullptr),
                  rocsparse_status_not_implemented);

        size_t buf_size = 0;
        ASSERT_EQ(
            rocsparse_spilu0_buffer_size(
                handle, descr, A_csr, A_csr, rocsparse_spilu0_stage_analysis, &buf_size, nullptr),
            rocsparse_status_success);
        DevBuf<char> d_buf(buf_size > 0 ? buf_size : 1);
        ASSERT_EQ(rocsparse_spilu0(handle,
                                   descr,
                                   A_csr,
                                   A_csr,
                                   rocsparse_spilu0_stage_analysis,
                                   buf_size,
                                   d_buf.ptr,
                                   nullptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_spilu0(handle,
                                   descr,
                                   A_coo,
                                   A_coo,
                                   rocsparse_spilu0_stage_compute,
                                   64,
                                   d_dummy.ptr,
                                   nullptr),
                  rocsparse_status_not_implemented);

        EXPECT_EQ(rocsparse_spilu0_descr_destroy(handle, descr, nullptr), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A_csr), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A_coo), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 14. Level1: axpby, gthr, sctr invalid dispatch configs
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, Level1InvalidDispatchConfigs)
    {
        Silence         silence;
        DevBuf<int32_t> d_idx({0});
        DevBuf<uint8_t> d_x({1});
        DevBuf<uint8_t> d_y({2});

        rocsparse_spvec_descr x{};
        rocsparse_dnvec_descr y{};
        ASSERT_EQ(rocsparse_create_spvec_descr(&x,
                                               1,
                                               1,
                                               d_idx.ptr,
                                               d_x.ptr,
                                               rocsparse_indextype_i32,
                                               rocsparse_index_base_zero,
                                               rocsparse_datatype_u8_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&y, 1, d_y.ptr, rocsparse_datatype_u8_r),
                  rocsparse_status_success);

        const uint8_t alpha = 1;
        const uint8_t beta  = 1;
        EXPECT_EQ(rocsparse_axpby(handle, &alpha, x, &beta, y), rocsparse_status_invalid_value);
        EXPECT_EQ(rocsparse_gather(handle, y, x), rocsparse_status_invalid_value);
        EXPECT_EQ(rocsparse_scatter(handle, x, y), rocsparse_status_invalid_value);

        EXPECT_EQ(rocsparse_destroy_spvec_descr(x), rocsparse_status_success);
        EXPECT_EQ(rocsparse_destroy_dnvec_descr(y), rocsparse_status_success);
    }

    // -------------------------------------------------------------------------
    // 15. Precond: gtsv_interleaved_batch enum to_string
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, PrecondGtsvInterleavedAlgToString)
    {
        check_to_string_all<rocsparse_gtsv_interleaved_alg>(
            {{rocsparse_gtsv_interleaved_alg_default, "rocsparse_gtsv_interleaved_alg_default"},
             {rocsparse_gtsv_interleaved_alg_thomas, "rocsparse_gtsv_interleaved_alg_thomas"},
             {rocsparse_gtsv_interleaved_alg_lu, "rocsparse_gtsv_interleaved_alg_lu"},
             {rocsparse_gtsv_interleaved_alg_qr, "rocsparse_gtsv_interleaved_alg_qr"}});
    }

    // -------------------------------------------------------------------------
    // 16. Precond: itilu0 enum to_string, deprecated sync_split_fusion, and invalid alg
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, PrecondItilu0AlgToStringAndDeprecatedFusion)
    {
        check_to_string_all<rocsparse_itilu0_alg>(
            {{rocsparse_itilu0_alg_default, "rocsparse_itilu0_alg_default"},
             {rocsparse_itilu0_alg_async_inplace, "rocsparse_itilu0_alg_async_inplace"},
             {rocsparse_itilu0_alg_async_split, "rocsparse_itilu0_alg_async_split"},
             {rocsparse_itilu0_alg_sync_split, "rocsparse_itilu0_alg_sync_split"},
             {rocsparse_itilu0_alg_sync_split_fusion,
              "deprecated_rocsparse_itilu0_alg_sync_split_fusion"}});
        EXPECT_THROW(rocsparse::enum_utils::to_string(static_cast<rocsparse_itilu0_alg>(5)),
                     rocsparse_status);

        // 2x2 diagonal CSR matrix
        const rocsparse_int m       = 2;
        const rocsparse_int nnz     = 2;
        const rocsparse_int options = rocsparse_itilu0_option_compute_nrm_residual
                                      | rocsparse_itilu0_option_convergence_history
                                      | rocsparse_itilu0_option_stopping_criteria;
        rocsparse_int         nmaxiter = 5;
        const float           tol      = 1e-6f;
        DevBuf<rocsparse_int> d_ptr({0, 1, 2});
        DevBuf<rocsparse_int> d_ind({0, 1});
        DevBuf<float>         d_val({2.0f, 3.0f});
        DevBuf<float>         d_ilu0({2.0f, 3.0f});

        size_t buf_size = 0;
        ASSERT_EQ(rocsparse_csritilu0_buffer_size(handle,
                                                  rocsparse_itilu0_alg_sync_split_fusion,
                                                  options,
                                                  nmaxiter,
                                                  m,
                                                  nnz,
                                                  d_ptr.ptr,
                                                  d_ind.ptr,
                                                  rocsparse_index_base_zero,
                                                  rocsparse_datatype_f32_r,
                                                  &buf_size),
                  rocsparse_status_success);
        DevBuf<char> d_buf(buf_size > 0 ? buf_size : 1);

        ASSERT_EQ(rocsparse_csritilu0_preprocess(handle,
                                                 rocsparse_itilu0_alg_sync_split_fusion,
                                                 options,
                                                 nmaxiter,
                                                 m,
                                                 nnz,
                                                 d_ptr.ptr,
                                                 d_ind.ptr,
                                                 rocsparse_index_base_zero,
                                                 rocsparse_datatype_f32_r,
                                                 buf_size,
                                                 d_buf.ptr),
                  rocsparse_status_success);

        const std::vector<float> init_guess{1.0f, 1.0f};
        std::vector<float>       h_ilu0(2, 0.0f);
        ASSERT_EQ(
            hipMemcpy(d_ilu0.ptr, init_guess.data(), 2 * sizeof(float), hipMemcpyHostToDevice),
            hipSuccess);

        rocsparse_int niter_c = nmaxiter;
        ASSERT_EQ(rocsparse_scsritilu0_compute(handle,
                                               rocsparse_itilu0_alg_sync_split_fusion,
                                               options,
                                               &niter_c,
                                               tol,
                                               m,
                                               nnz,
                                               d_ptr.ptr,
                                               d_ind.ptr,
                                               d_val.ptr,
                                               d_ilu0.ptr,
                                               rocsparse_index_base_zero,
                                               buf_size,
                                               d_buf.ptr),
                  rocsparse_status_success);
        ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);
        ASSERT_EQ(hipMemcpy(h_ilu0.data(), d_ilu0.ptr, 2 * sizeof(float), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_NEAR(h_ilu0[0], 2.0f, 1e-5f);
        EXPECT_NEAR(h_ilu0[1], 3.0f, 1e-5f);

        ASSERT_EQ(
            hipMemcpy(d_ilu0.ptr, init_guess.data(), 2 * sizeof(float), hipMemcpyHostToDevice),
            hipSuccess);
        rocsparse_int niter_ex = nmaxiter;
        ASSERT_EQ(rocsparse_scsritilu0_compute_ex(handle,
                                                  rocsparse_itilu0_alg_sync_split_fusion,
                                                  options,
                                                  &niter_ex,
                                                  0,
                                                  tol,
                                                  m,
                                                  nnz,
                                                  d_ptr.ptr,
                                                  d_ind.ptr,
                                                  d_val.ptr,
                                                  d_ilu0.ptr,
                                                  rocsparse_index_base_zero,
                                                  buf_size,
                                                  d_buf.ptr),
                  rocsparse_status_success);
        ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);
        ASSERT_EQ(hipMemcpy(h_ilu0.data(), d_ilu0.ptr, 2 * sizeof(float), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_NEAR(h_ilu0[0], 2.0f, 1e-5f);
        EXPECT_NEAR(h_ilu0[1], 3.0f, 1e-5f);

        rocsparse_int      hist_niter = -1;
        std::vector<float> hist_nrms(static_cast<size_t>(nmaxiter) * 2, -1.0f);
        ASSERT_EQ(rocsparse_scsritilu0_history(handle,
                                               rocsparse_itilu0_alg_sync_split_fusion,
                                               &hist_niter,
                                               hist_nrms.data(),
                                               buf_size,
                                               d_buf.ptr),
                  rocsparse_status_success);
        ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);
        EXPECT_EQ(hist_niter, niter_ex);
        ASSERT_GT(hist_niter, 0);
        EXPECT_NEAR(
            hist_nrms[static_cast<size_t>(hist_niter) + static_cast<size_t>(hist_niter) - 1],
            0.0f,
            1e-5f);

        // csritilu0x_compute_template and csritilu0x_history_template:
        // 2x2 dense matrix [[4, -0.5], [-0.5, 4]] so L, U, D are all non-empty.
        const rocsparse_int   xnnz = 4;
        DevBuf<rocsparse_int> d_xptr({0, 2, 4});
        DevBuf<rocsparse_int> d_xind({0, 1, 0, 1});
        DevBuf<float>         d_xval({4.0f, -0.5f, -0.5f, 4.0f});
        DevBuf<rocsparse_int> d_lptr({0, 0, 1});
        DevBuf<rocsparse_int> d_lind({0});
        DevBuf<float>         d_lval({-0.5f});
        DevBuf<rocsparse_int> d_uptr({0, 0, 1});
        DevBuf<rocsparse_int> d_uind({0});
        DevBuf<float>         d_uval({-0.5f});
        DevBuf<float>         d_dval({4.0f, 4.0f});

        size_t xbuf_size = 0;
        ASSERT_EQ((rocsparse::csritilu0x_buffer_size_template<rocsparse_int, rocsparse_int>(
                      handle,
                      rocsparse_itilu0_alg_sync_split_fusion,
                      options,
                      nmaxiter,
                      m,
                      xnnz,
                      d_xptr.ptr,
                      d_xptr.ptr + 1,
                      d_xind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_row,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_column,
                      rocsparse_datatype_f32_r,
                      &xbuf_size)),
                  rocsparse_status_success);
        DevBuf<char> d_xbuf(xbuf_size > 0 ? xbuf_size : 1);

        ASSERT_EQ((rocsparse::csritilu0x_preprocess_template<rocsparse_int, rocsparse_int>(
                      handle,
                      rocsparse_itilu0_alg_sync_split_fusion,
                      options,
                      nmaxiter,
                      m,
                      xnnz,
                      d_xptr.ptr,
                      d_xptr.ptr + 1,
                      d_xind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_row,
                      1,
                      d_lptr.ptr,
                      d_lptr.ptr + 1,
                      d_lind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_column,
                      1,
                      d_uptr.ptr,
                      d_uptr.ptr + 1,
                      d_uind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_datatype_f32_r,
                      xbuf_size,
                      d_xbuf.ptr)),
                  rocsparse_status_success);

        rocsparse_int xnsweeps = nmaxiter;
        EXPECT_EQ((rocsparse::csritilu0x_compute_template<float, rocsparse_int, rocsparse_int>(
                      handle,
                      rocsparse_itilu0_alg_sync_split_fusion,
                      options,
                      &xnsweeps,
                      0,
                      tol,
                      m,
                      xnnz,
                      d_xptr.ptr,
                      d_xptr.ptr + 1,
                      d_xind.ptr,
                      d_xval.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_row,
                      1,
                      d_lptr.ptr,
                      d_lptr.ptr + 1,
                      d_lind.ptr,
                      d_lval.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_column,
                      1,
                      d_uptr.ptr,
                      d_uptr.ptr + 1,
                      d_uind.ptr,
                      d_uval.ptr,
                      rocsparse_index_base_zero,
                      d_dval.ptr,
                      xbuf_size,
                      d_xbuf.ptr)),
                  rocsparse_status_success);

        ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);
        float              h_l10 = 0.0f, h_u01 = 0.0f;
        std::vector<float> h_d(2, 0.0f);
        ASSERT_EQ(hipMemcpy(&h_l10, d_lval.ptr, sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(&h_u01, d_uval.ptr, sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(h_d.data(), d_dval.ptr, 2 * sizeof(float), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_NEAR(h_l10, -0.125f, 1e-5f);
        EXPECT_NEAR(h_u01, -0.5f, 1e-5f);
        EXPECT_NEAR(h_d[0], 4.0f, 1e-5f);
        EXPECT_NEAR(h_d[1], 3.9375f, 1e-5f);

        std::fill(hist_nrms.begin(), hist_nrms.end(), -1.0f);
        rocsparse_int xhist_niter = -1;
        ASSERT_EQ((rocsparse::csritilu0x_history_template<float, rocsparse_int>(
                      handle,
                      rocsparse_itilu0_alg_sync_split_fusion,
                      &xhist_niter,
                      hist_nrms.data(),
                      xbuf_size,
                      d_xbuf.ptr)),
                  rocsparse_status_success);
        ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);
        EXPECT_EQ(xhist_niter, xnsweeps);
        ASSERT_GT(xhist_niter, 0);
        EXPECT_NEAR(
            hist_nrms[static_cast<size_t>(xhist_niter) + static_cast<size_t>(xhist_niter) - 1],
            0.0f,
            1e-5f);

        // Invalid alg value for csritilu0x_compute_template & csritilu0x_history_template
        const rocsparse_itilu0_alg bad_alg = static_cast<rocsparse_itilu0_alg>(5);
        EXPECT_EQ((rocsparse::csritilu0x_compute_template<float, rocsparse_int, rocsparse_int>(
                      handle,
                      bad_alg,
                      options,
                      &xnsweeps,
                      0,
                      tol,
                      m,
                      nnz,
                      d_ptr.ptr,
                      d_ptr.ptr + 1,
                      d_ind.ptr,
                      d_val.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_row,
                      0,
                      d_lptr.ptr,
                      d_lptr.ptr + 1,
                      nullptr,
                      nullptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_column,
                      0,
                      d_uptr.ptr,
                      d_uptr.ptr + 1,
                      nullptr,
                      nullptr,
                      rocsparse_index_base_zero,
                      d_dval.ptr,
                      xbuf_size,
                      d_xbuf.ptr)),
                  rocsparse_status_invalid_value);

        EXPECT_EQ((rocsparse::csritilu0x_history_template<float, rocsparse_int>(
                      handle, bad_alg, &xhist_niter, hist_nrms.data(), xbuf_size, d_xbuf.ptr)),
                  rocsparse_status_invalid_value);
    }

    // -------------------------------------------------------------------------
    // 17. Util: check_matrix_csr / check_matrix_gebsr nnz mismatch + check_spmat to_string
    // -------------------------------------------------------------------------
    TEST_F(LcovOtherTest, UtilCheckMatrixAndEnumToString)
    {
        check_to_string_all<rocsparse_check_spmat_stage>(
            {{rocsparse_check_spmat_stage_buffer_size, "rocsparse_check_spmat_stage_buffer_size"},
             {rocsparse_check_spmat_stage_compute, "rocsparse_check_spmat_stage_compute"}});

        check_to_string_all<rocsparse_data_status>(
            {{rocsparse_data_status_success, "No errors in data detected"},
             {rocsparse_data_status_inf, "An inf value was found in the values array."},
             {rocsparse_data_status_nan, "An nan value was found in the values array."},
             {rocsparse_data_status_invalid_offset_ptr, "An invalid offset pointer was detected."},
             {rocsparse_data_status_invalid_index, "An invalid index was detected."},
             {rocsparse_data_status_duplicate_entry, "A duplicate entry was detected."},
             {rocsparse_data_status_invalid_sorting, "Sorting mode was detected to be invalid."},
             {rocsparse_data_status_invalid_fill, "Fill mode was detected to be invalid."}});

        // CSR: row_ptr has end - start = 2, but nnz = 5
        DevBuf<rocsparse_int> d_row({0, 1, 2});
        DevBuf<rocsparse_int> d_col({0, 1, 0, 1, 0});
        DevBuf<float>         d_val({1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

        size_t buf_size = 0;
        ASSERT_EQ(rocsparse_scheck_matrix_csr_buffer_size(handle,
                                                          2,
                                                          2,
                                                          5,
                                                          d_val.ptr,
                                                          d_row.ptr,
                                                          d_col.ptr,
                                                          rocsparse_index_base_zero,
                                                          rocsparse_matrix_type_general,
                                                          rocsparse_fill_mode_lower,
                                                          rocsparse_storage_mode_sorted,
                                                          &buf_size),
                  rocsparse_status_success);
        DevBuf<char>          d_buf(buf_size > 0 ? buf_size : 1);
        rocsparse_data_status data_status = rocsparse_data_status_success;
        EXPECT_EQ(rocsparse_scheck_matrix_csr(handle,
                                              2,
                                              2,
                                              5,
                                              d_val.ptr,
                                              d_row.ptr,
                                              d_col.ptr,
                                              rocsparse_index_base_zero,
                                              rocsparse_matrix_type_general,
                                              rocsparse_fill_mode_lower,
                                              rocsparse_storage_mode_sorted,
                                              &data_status,
                                              d_buf.ptr),
                  rocsparse_status_invalid_value);

        // GEBSR: row_ptr has end - start = 2, but nnzb = 5
        size_t gebsr_buf_size = 0;
        ASSERT_EQ(rocsparse_scheck_matrix_gebsr_buffer_size(handle,
                                                            rocsparse_direction_row,
                                                            2,
                                                            2,
                                                            5,
                                                            1,
                                                            1,
                                                            d_val.ptr,
                                                            d_row.ptr,
                                                            d_col.ptr,
                                                            rocsparse_index_base_zero,
                                                            rocsparse_matrix_type_general,
                                                            rocsparse_fill_mode_lower,
                                                            rocsparse_storage_mode_sorted,
                                                            &gebsr_buf_size),
                  rocsparse_status_success);
        DevBuf<char> d_gebsr_buf(gebsr_buf_size > 0 ? gebsr_buf_size : 1);
        EXPECT_EQ(rocsparse_scheck_matrix_gebsr(handle,
                                                rocsparse_direction_row,
                                                2,
                                                2,
                                                5,
                                                1,
                                                1,
                                                d_val.ptr,
                                                d_row.ptr,
                                                d_col.ptr,
                                                rocsparse_index_base_zero,
                                                rocsparse_matrix_type_general,
                                                rocsparse_fill_mode_lower,
                                                rocsparse_storage_mode_sorted,
                                                &data_status,
                                                d_gebsr_buf.ptr),
                  rocsparse_status_invalid_value);
    }
} // namespace
