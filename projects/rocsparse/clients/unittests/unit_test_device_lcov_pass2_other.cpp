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

#include "rocsparse_csritilu0_buffer_size.hpp"
#include "rocsparse_csritilu0_preprocess.hpp"
#include "rocsparse_csritilu0x_buffer_size.hpp"
#include "rocsparse_csritilu0x_preprocess.hpp"
#include "rocsparse_handle.hpp"
#include "rocsparse_spmat_descr.hpp"

#include <cstdint>
#include <vector>

namespace
{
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
        DevBuf(const DevBuf&) = delete;
        DevBuf& operator=(const DevBuf&) = delete;
    };

    struct SpMatGuard
    {
        rocsparse_spmat_descr descr{nullptr};

        ~SpMatGuard()
        {
            if(descr != nullptr)
            {
                EXPECT_EQ(rocsparse_destroy_spmat_descr(descr), rocsparse_status_success);
            }
        }
        SpMatGuard()                  = default;
        SpMatGuard(const SpMatGuard&) = delete;
        SpMatGuard& operator=(const SpMatGuard&) = delete;
    };

    class LcovPass2OtherTest : public ::testing::Test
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

    // -------------------------------------------------------------------------
    // 1. Precond: itilu0 & itilu0x buffer_size / preprocess invalid alg dispatch
    // -------------------------------------------------------------------------
    TEST_F(LcovPass2OtherTest, PrecondItilu0InvalidAlgDispatch)
    {
        // Unnamed in-range value for rocsparse_itilu0_alg (enumerators 0..4, range 0..7).
        const rocsparse_itilu0_alg bad_alg = static_cast<rocsparse_itilu0_alg>(5);

        const rocsparse_int   m        = 2;
        const rocsparse_int   nnz      = 2;
        const rocsparse_int   options  = rocsparse_itilu0_option_compute_nrm_residual;
        const rocsparse_int   nmaxiter = 5;
        DevBuf<rocsparse_int> d_ptr({0, 1, 2});
        DevBuf<rocsparse_int> d_ind({0, 1});
        DevBuf<rocsparse_int> d_lptr({0, 0, 0});
        DevBuf<rocsparse_int> d_uptr({0, 0, 0});
        DevBuf<char>          d_buf(64);
        size_t                buf_size = 0;

        EXPECT_EQ((rocsparse::csritilu0_buffer_size_template<rocsparse_int, rocsparse_int>(
                      handle,
                      bad_alg,
                      options,
                      nmaxiter,
                      m,
                      nnz,
                      d_ptr.ptr,
                      d_ind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_datatype_f32_r,
                      &buf_size)),
                  rocsparse_status_invalid_value);

        EXPECT_EQ((rocsparse::csritilu0_preprocess_template<rocsparse_int, rocsparse_int>(
                      handle,
                      bad_alg,
                      options,
                      nmaxiter,
                      m,
                      nnz,
                      d_ptr.ptr,
                      d_ind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_datatype_f32_r,
                      64,
                      d_buf.ptr)),
                  rocsparse_status_invalid_value);

        EXPECT_EQ((rocsparse::csritilu0x_buffer_size_template<rocsparse_int, rocsparse_int>(
                      handle,
                      bad_alg,
                      options,
                      nmaxiter,
                      m,
                      nnz,
                      d_ptr.ptr,
                      d_ptr.ptr + 1,
                      d_ind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_row,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_column,
                      rocsparse_datatype_f32_r,
                      &buf_size)),
                  rocsparse_status_invalid_value);

        EXPECT_EQ((rocsparse::csritilu0x_preprocess_template<rocsparse_int, rocsparse_int>(
                      handle,
                      bad_alg,
                      options,
                      nmaxiter,
                      m,
                      nnz,
                      d_ptr.ptr,
                      d_ptr.ptr + 1,
                      d_ind.ptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_row,
                      0,
                      d_lptr.ptr,
                      d_lptr.ptr + 1,
                      nullptr,
                      rocsparse_index_base_zero,
                      rocsparse_diag_type_unit,
                      rocsparse_direction_column,
                      0,
                      d_uptr.ptr,
                      d_uptr.ptr + 1,
                      nullptr,
                      rocsparse_index_base_zero,
                      rocsparse_datatype_f32_r,
                      64,
                      d_buf.ptr)),
                  rocsparse_status_invalid_value);
    }

    // -------------------------------------------------------------------------
    // 2. Precond: csritilu0_sync_split_fusion (deprecated) all instantiations
    // -------------------------------------------------------------------------
    TEST_F(LcovPass2OtherTest, PrecondItilu0SyncSplitFusionAllTypes)
    {
        const rocsparse_int m       = 2;
        const rocsparse_int nnz     = 2;
        const rocsparse_int options = rocsparse_itilu0_option_compute_nrm_residual
                                      | rocsparse_itilu0_option_convergence_history
                                      | rocsparse_itilu0_option_stopping_criteria;
        const rocsparse_int   nmaxiter = 5;
        DevBuf<rocsparse_int> d_ptr({0, 1, 2});
        DevBuf<rocsparse_int> d_ind({0, 1});

        // Double precision (covers double compute + double history + buffer_size + preprocess)
        {
            DevBuf<double> d_val({2.0, 3.0});
            DevBuf<double> d_ilu0({1.0, 1.0});
            size_t         buf_size = 0;

            ASSERT_EQ(rocsparse_csritilu0_buffer_size(handle,
                                                      rocsparse_itilu0_alg_sync_split_fusion,
                                                      options,
                                                      nmaxiter,
                                                      m,
                                                      nnz,
                                                      d_ptr.ptr,
                                                      d_ind.ptr,
                                                      rocsparse_index_base_zero,
                                                      rocsparse_datatype_f64_r,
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
                                                     rocsparse_datatype_f64_r,
                                                     buf_size,
                                                     d_buf.ptr),
                      rocsparse_status_success);

            rocsparse_int niter = nmaxiter;
            ASSERT_EQ(rocsparse_dcsritilu0_compute(handle,
                                                   rocsparse_itilu0_alg_sync_split_fusion,
                                                   options,
                                                   &niter,
                                                   1e-12,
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

            std::vector<double> h_ilu0(2, 0.0);
            ASSERT_EQ(
                hipMemcpy(h_ilu0.data(), d_ilu0.ptr, 2 * sizeof(double), hipMemcpyDeviceToHost),
                hipSuccess);
            EXPECT_NEAR(h_ilu0[0], 2.0, 1e-10);
            EXPECT_NEAR(h_ilu0[1], 3.0, 1e-10);

            rocsparse_int       hist_niter = -1;
            std::vector<double> hist_nrms(static_cast<size_t>(nmaxiter) * 2, -1.0);
            ASSERT_EQ(rocsparse_dcsritilu0_history(handle,
                                                   rocsparse_itilu0_alg_sync_split_fusion,
                                                   &hist_niter,
                                                   hist_nrms.data(),
                                                   buf_size,
                                                   d_buf.ptr),
                      rocsparse_status_success);
            ASSERT_EQ(hipStreamSynchronize(handle->stream), hipSuccess);
            EXPECT_EQ(hist_niter, niter);
            ASSERT_GT(hist_niter, 0);
            EXPECT_NEAR(
                hist_nrms[static_cast<size_t>(hist_niter) + static_cast<size_t>(hist_niter) - 1],
                0.0,
                1e-10);
        }

        // Single-precision complex (covers rocsparse_float_complex compute)
        {
            DevBuf<rocsparse_float_complex> d_val(
                {rocsparse_float_complex(2.0f, 0.0f), rocsparse_float_complex(3.0f, 0.0f)});
            DevBuf<rocsparse_float_complex> d_ilu0(
                {rocsparse_float_complex(1.0f, 0.0f), rocsparse_float_complex(1.0f, 0.0f)});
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
                                                      rocsparse_datatype_f32_c,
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
                                                     rocsparse_datatype_f32_c,
                                                     buf_size,
                                                     d_buf.ptr),
                      rocsparse_status_success);

            rocsparse_int niter = nmaxiter;
            ASSERT_EQ(rocsparse_ccsritilu0_compute(handle,
                                                   rocsparse_itilu0_alg_sync_split_fusion,
                                                   options,
                                                   &niter,
                                                   1e-6f,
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

            std::vector<rocsparse_float_complex> h_ilu0(2);
            ASSERT_EQ(hipMemcpy(h_ilu0.data(),
                                d_ilu0.ptr,
                                2 * sizeof(rocsparse_float_complex),
                                hipMemcpyDeviceToHost),
                      hipSuccess);
            EXPECT_NEAR(std::real(h_ilu0[0]), 2.0f, 1e-5f);
            EXPECT_NEAR(std::real(h_ilu0[1]), 3.0f, 1e-5f);
        }

        // Double-precision complex (covers rocsparse_double_complex compute)
        {
            DevBuf<rocsparse_double_complex> d_val(
                {rocsparse_double_complex(2.0, 0.0), rocsparse_double_complex(3.0, 0.0)});
            DevBuf<rocsparse_double_complex> d_ilu0(
                {rocsparse_double_complex(1.0, 0.0), rocsparse_double_complex(1.0, 0.0)});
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
                                                      rocsparse_datatype_f64_c,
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
                                                     rocsparse_datatype_f64_c,
                                                     buf_size,
                                                     d_buf.ptr),
                      rocsparse_status_success);

            rocsparse_int niter = nmaxiter;
            ASSERT_EQ(rocsparse_zcsritilu0_compute(handle,
                                                   rocsparse_itilu0_alg_sync_split_fusion,
                                                   options,
                                                   &niter,
                                                   1e-12,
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

            std::vector<rocsparse_double_complex> h_ilu0(2);
            ASSERT_EQ(hipMemcpy(h_ilu0.data(),
                                d_ilu0.ptr,
                                2 * sizeof(rocsparse_double_complex),
                                hipMemcpyDeviceToHost),
                      hipSuccess);
            EXPECT_NEAR(std::real(h_ilu0[0]), 2.0, 1e-10);
            EXPECT_NEAR(std::real(h_ilu0[1]), 3.0, 1e-10);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Util: rocsparse_check_spmat invalid index type fallback
    // -------------------------------------------------------------------------
    TEST_F(LcovPass2OtherTest, UtilCheckSpmatInvalidIndexType)
    {
        DevBuf<int32_t> d_row({0, 1, 2});
        DevBuf<int32_t> d_col({0, 1});
        DevBuf<float>   d_val({1.0f, 1.0f});

        SpMatGuard mat;
        ASSERT_EQ(rocsparse_create_csr_descr(&mat.descr,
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

        // Unnamed in-range value for rocsparse_indextype (enumerators 1..3, range 0..3).
        mat.descr->row_type = static_cast<rocsparse_indextype>(0);

        rocsparse_data_status data_status = rocsparse_data_status_success;
        size_t                buf_size    = 0;
        EXPECT_EQ(rocsparse_check_spmat(handle,
                                        mat.descr,
                                        &data_status,
                                        rocsparse_check_spmat_stage_buffer_size,
                                        &buf_size,
                                        nullptr),
                  rocsparse_status_invalid_value);

        mat.descr->row_type = rocsparse_indextype_i32;
    }
}
