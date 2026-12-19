/*! \file */
/* ************************************************************************
 * Copyright (C) 2019-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "testing_csrsv.hpp"

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>
#include <vector>

TEST_ROUTINE(csrsv,
             level2,
             arg.M,
             arg.alpha,
             arg.alphai,
             arg.transA,
             arg.diag,
             arg.uplo,
             arg.apol,
             arg.spol,
             arg.baseA,
             arg.matrix,
             arg.graph_test);

namespace
{
    // Device copy of a host vector, freed on scope exit.
    template <typename T>
    struct DeviceBuffer
    {
        T* ptr = nullptr;

        explicit DeviceBuffer(const std::vector<T>& host)
        {
            if(hipMalloc(&ptr, host.size() * sizeof(T)) == hipSuccess)
            {
                EXPECT_EQ(
                    hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
                    hipSuccess);
            }
        }

        ~DeviceBuffer()
        {
            if(ptr != nullptr)
            {
                EXPECT_EQ(hipFree(ptr), hipSuccess);
            }
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    };
}

// A forced analysis that is rejected because its buffer size is not representable must leave the
// analysis stored in info usable. The legacy csrsv, bsrsv, csrsm (more than one right-hand side)
// and csrilu0 analyses replace the analysis stored in info for the same operation and fill mode, so
// they check the size before they replace it. Each case runs a valid analysis of a diagonal matrix,
// then a rejected one on the same info with placeholder pointers, and then solves (or factors) with
// the first analysis. Only a 64-bit rocsparse_int (rocsparse_ILP64) can express a matrix whose
// analysis size overflows.
TEST(csrsv_pre_checkin, RejectedAnalysisKeepsStoredAnalysis)
{
    if(sizeof(rocsparse_int) < sizeof(int64_t))
    {
        GTEST_SKIP() << "a non-representable analysis size needs a 64-bit rocsparse_int";
    }

    const rocsparse_int m = 8;

    std::vector<rocsparse_int> h_row_ptr(m + 1);
    std::vector<rocsparse_int> h_col_ind(m);
    for(rocsparse_int i = 0; i <= m; ++i)
    {
        h_row_ptr[i] = i;
    }
    for(rocsparse_int i = 0; i < m; ++i)
    {
        h_col_ind[i] = i;
    }
    const std::vector<double> h_val(m, 2.0);

    DeviceBuffer<rocsparse_int> d_row(h_row_ptr);
    DeviceBuffer<rocsparse_int> d_col(h_col_ind);
    DeviceBuffer<double>        d_val(h_val);

    // Transposed, m = 2^30 and nnz = 2^60: each transposed work array takes 8 * 2^60 = 2^63 bytes and
    // fits, but the analysis buffer holds both and does not. Non-transposed, m = 2^60: the row-sized
    // arrays take 16 * 2^60 = 2^64 bytes together.
    const rocsparse_int big_m_trans = static_cast<rocsparse_int>(static_cast<int64_t>(1) << 30);
    const rocsparse_int big_nnz     = static_cast<rocsparse_int>(static_cast<int64_t>(1) << 60);
    const rocsparse_int big_m_none  = static_cast<rocsparse_int>(static_cast<int64_t>(1) << 60);

    const double*        p_val = reinterpret_cast<const double*>(0x10);
    const rocsparse_int* p_ind = reinterpret_cast<const rocsparse_int*>(0x10);
    void*                p_buf = reinterpret_cast<void*>(0x10);

    const rocsparse_operation trans = rocsparse_operation_transpose;
    const double              alpha = 1.0;

    rocsparse_handle handle = nullptr;
    ASSERT_EQ(rocsparse_create_handle(&handle), rocsparse_status_success);
    rocsparse_mat_descr descr = nullptr;
    ASSERT_EQ(rocsparse_create_mat_descr(&descr), rocsparse_status_success);

    {
        SCOPED_TRACE("csrsv");
        rocsparse_mat_info info = nullptr;
        ASSERT_EQ(rocsparse_create_mat_info(&info), rocsparse_status_success);

        size_t buffer_size = 0;
        ASSERT_EQ(
            rocsparse_dcsrsv_buffer_size(
                handle, trans, m, m, descr, d_val.ptr, d_row.ptr, d_col.ptr, info, &buffer_size),
            rocsparse_status_success);
        DeviceBuffer<char> d_buffer(std::vector<char>(std::max<size_t>(buffer_size, 1)));

        ASSERT_EQ(rocsparse_dcsrsv_analysis(handle,
                                            trans,
                                            m,
                                            m,
                                            descr,
                                            d_val.ptr,
                                            d_row.ptr,
                                            d_col.ptr,
                                            info,
                                            rocsparse_analysis_policy_force,
                                            rocsparse_solve_policy_auto,
                                            d_buffer.ptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_dcsrsv_analysis(handle,
                                            trans,
                                            big_m_trans,
                                            big_nnz,
                                            descr,
                                            p_val,
                                            p_ind,
                                            p_ind,
                                            info,
                                            rocsparse_analysis_policy_force,
                                            rocsparse_solve_policy_auto,
                                            p_buf),
                  rocsparse_status_invalid_size);

        DeviceBuffer<double> d_x(std::vector<double>(m, 1.0));
        DeviceBuffer<double> d_y(std::vector<double>(m, -7.0));
        EXPECT_EQ(rocsparse_dcsrsv_solve(handle,
                                         trans,
                                         m,
                                         m,
                                         &alpha,
                                         descr,
                                         d_val.ptr,
                                         d_row.ptr,
                                         d_col.ptr,
                                         info,
                                         d_x.ptr,
                                         d_y.ptr,
                                         rocsparse_solve_policy_auto,
                                         d_buffer.ptr),
                  rocsparse_status_success);
        std::vector<double> h_y(m);
        ASSERT_EQ(hipMemcpy(h_y.data(), d_y.ptr, m * sizeof(double), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(h_y, std::vector<double>(m, 0.5));

        EXPECT_EQ(rocsparse_destroy_mat_info(info), rocsparse_status_success);
    }

    {
        SCOPED_TRACE("bsrsv");
        const rocsparse_direction dir       = rocsparse_direction_row;
        const rocsparse_int       block_dim = 1;
        rocsparse_mat_info        info      = nullptr;
        ASSERT_EQ(rocsparse_create_mat_info(&info), rocsparse_status_success);

        size_t buffer_size = 0;
        ASSERT_EQ(rocsparse_dbsrsv_buffer_size(handle,
                                               dir,
                                               trans,
                                               m,
                                               m,
                                               descr,
                                               d_val.ptr,
                                               d_row.ptr,
                                               d_col.ptr,
                                               block_dim,
                                               info,
                                               &buffer_size),
                  rocsparse_status_success);
        DeviceBuffer<char> d_buffer(std::vector<char>(std::max<size_t>(buffer_size, 1)));

        ASSERT_EQ(rocsparse_dbsrsv_analysis(handle,
                                            dir,
                                            trans,
                                            m,
                                            m,
                                            descr,
                                            d_val.ptr,
                                            d_row.ptr,
                                            d_col.ptr,
                                            block_dim,
                                            info,
                                            rocsparse_analysis_policy_force,
                                            rocsparse_solve_policy_auto,
                                            d_buffer.ptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_dbsrsv_analysis(handle,
                                            dir,
                                            trans,
                                            big_m_trans,
                                            big_nnz,
                                            descr,
                                            p_val,
                                            p_ind,
                                            p_ind,
                                            block_dim,
                                            info,
                                            rocsparse_analysis_policy_force,
                                            rocsparse_solve_policy_auto,
                                            p_buf),
                  rocsparse_status_invalid_size);

        DeviceBuffer<double> d_x(std::vector<double>(m, 1.0));
        DeviceBuffer<double> d_y(std::vector<double>(m, -7.0));
        EXPECT_EQ(rocsparse_dbsrsv_solve(handle,
                                         dir,
                                         trans,
                                         m,
                                         m,
                                         &alpha,
                                         descr,
                                         d_val.ptr,
                                         d_row.ptr,
                                         d_col.ptr,
                                         block_dim,
                                         info,
                                         d_x.ptr,
                                         d_y.ptr,
                                         rocsparse_solve_policy_auto,
                                         d_buffer.ptr),
                  rocsparse_status_success);
        std::vector<double> h_y(m);
        ASSERT_EQ(hipMemcpy(h_y.data(), d_y.ptr, m * sizeof(double), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(h_y, std::vector<double>(m, 0.5));

        EXPECT_EQ(rocsparse_destroy_mat_info(info), rocsparse_status_success);
    }

    {
        SCOPED_TRACE("csrsm");
        const rocsparse_int nrhs = 2;
        rocsparse_mat_info  info = nullptr;
        ASSERT_EQ(rocsparse_create_mat_info(&info), rocsparse_status_success);

        DeviceBuffer<double> d_B(std::vector<double>(m * nrhs, 1.0));

        size_t buffer_size = 0;
        ASSERT_EQ(rocsparse_dcsrsm_buffer_size(handle,
                                               trans,
                                               rocsparse_operation_none,
                                               m,
                                               nrhs,
                                               m,
                                               &alpha,
                                               descr,
                                               d_val.ptr,
                                               d_row.ptr,
                                               d_col.ptr,
                                               d_B.ptr,
                                               m,
                                               info,
                                               rocsparse_solve_policy_auto,
                                               &buffer_size),
                  rocsparse_status_success);
        DeviceBuffer<char> d_buffer(std::vector<char>(std::max<size_t>(buffer_size, 1)));

        ASSERT_EQ(rocsparse_dcsrsm_analysis(handle,
                                            trans,
                                            rocsparse_operation_none,
                                            m,
                                            nrhs,
                                            m,
                                            &alpha,
                                            descr,
                                            d_val.ptr,
                                            d_row.ptr,
                                            d_col.ptr,
                                            d_B.ptr,
                                            m,
                                            info,
                                            rocsparse_analysis_policy_force,
                                            rocsparse_solve_policy_auto,
                                            d_buffer.ptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_dcsrsm_analysis(handle,
                                            trans,
                                            rocsparse_operation_none,
                                            big_m_trans,
                                            nrhs,
                                            big_nnz,
                                            &alpha,
                                            descr,
                                            p_val,
                                            p_ind,
                                            p_ind,
                                            p_val,
                                            big_m_trans,
                                            info,
                                            rocsparse_analysis_policy_force,
                                            rocsparse_solve_policy_auto,
                                            p_buf),
                  rocsparse_status_invalid_size);

        EXPECT_EQ(rocsparse_dcsrsm_solve(handle,
                                         trans,
                                         rocsparse_operation_none,
                                         m,
                                         nrhs,
                                         m,
                                         &alpha,
                                         descr,
                                         d_val.ptr,
                                         d_row.ptr,
                                         d_col.ptr,
                                         d_B.ptr,
                                         m,
                                         info,
                                         rocsparse_solve_policy_auto,
                                         d_buffer.ptr),
                  rocsparse_status_success);
        std::vector<double> h_B(m * nrhs);
        ASSERT_EQ(
            hipMemcpy(h_B.data(), d_B.ptr, h_B.size() * sizeof(double), hipMemcpyDeviceToHost),
            hipSuccess);
        EXPECT_EQ(h_B, std::vector<double>(m * nrhs, 0.5));

        EXPECT_EQ(rocsparse_destroy_mat_info(info), rocsparse_status_success);
    }

    {
        SCOPED_TRACE("csrilu0");
        rocsparse_mat_info info = nullptr;
        ASSERT_EQ(rocsparse_create_mat_info(&info), rocsparse_status_success);

        size_t buffer_size = 0;
        ASSERT_EQ(rocsparse_dcsrilu0_buffer_size(
                      handle, m, m, descr, d_val.ptr, d_row.ptr, d_col.ptr, info, &buffer_size),
                  rocsparse_status_success);
        DeviceBuffer<char> d_buffer(std::vector<char>(std::max<size_t>(buffer_size, 1)));

        ASSERT_EQ(rocsparse_dcsrilu0_analysis(handle,
                                              m,
                                              m,
                                              descr,
                                              d_val.ptr,
                                              d_row.ptr,
                                              d_col.ptr,
                                              info,
                                              rocsparse_analysis_policy_force,
                                              rocsparse_solve_policy_auto,
                                              d_buffer.ptr),
                  rocsparse_status_success);

        EXPECT_EQ(rocsparse_dcsrilu0_analysis(handle,
                                              big_m_none,
                                              m,
                                              descr,
                                              p_val,
                                              p_ind,
                                              p_ind,
                                              info,
                                              rocsparse_analysis_policy_force,
                                              rocsparse_solve_policy_auto,
                                              p_buf),
                  rocsparse_status_invalid_size);

        // The factorization of a diagonal matrix keeps its values.
        EXPECT_EQ(rocsparse_dcsrilu0(handle,
                                     m,
                                     m,
                                     descr,
                                     d_val.ptr,
                                     d_row.ptr,
                                     d_col.ptr,
                                     info,
                                     rocsparse_solve_policy_auto,
                                     d_buffer.ptr),
                  rocsparse_status_success);
        std::vector<double> h_out(m);
        ASSERT_EQ(hipMemcpy(h_out.data(), d_val.ptr, m * sizeof(double), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(h_out, h_val);

        EXPECT_EQ(rocsparse_destroy_mat_info(info), rocsparse_status_success);
    }

    EXPECT_EQ(rocsparse_destroy_mat_descr(descr), rocsparse_status_success);
    EXPECT_EQ(rocsparse_destroy_handle(handle), rocsparse_status_success);
}
