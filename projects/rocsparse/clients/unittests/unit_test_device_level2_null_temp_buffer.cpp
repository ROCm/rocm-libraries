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

// spsv, spsm and spitsv reject a null temp_buffer when they need a buffer.
#include "unit_test_device_level2_common.hpp"

using namespace level2;

namespace
{
    constexpr int32_t M     = 3;
    constexpr double  ALPHA = 2.0;

    void create_csr(
        spmat_guard& mat, int32_t m, int32_t nnz, int32_t* ptr, int32_t* ind, double* val)
    {
        ASSERT_EQ(rocsparse_create_csr_descr(&mat.d,
                                             m,
                                             m,
                                             nnz,
                                             ptr,
                                             ind,
                                             val,
                                             rocsparse_indextype_i32,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f64_r),
                  rocsparse_status_success);
    }

    void create_dnvec(dnvec_guard& v, int64_t n, double* p)
    {
        ASSERT_EQ(rocsparse_create_dnvec_descr(&v.d, n, p, rocsparse_datatype_f64_r),
                  rocsparse_status_success);
    }

    // Lower triangular A with right-hand side x and solution y.
    struct lower_system
    {
        host_csr<double> A = make_triangular_pattern<double>(M, 1, true, false, true);
        device_csr<double, int32_t, int32_t> dA{A};
        std::vector<double>                  x = make_vector<double>(M, 3);
        device_vector<double>                dx{x}, dy{std::vector<double>(M, 0.0)};
        spmat_guard                          mat;
        dnvec_guard                          vx, vy;

        void init()
        {
            ASSERT_TRUE(dA.ok());
            ASSERT_NO_FATAL_FAILURE(create_csr(mat, M, A.nnz(), dA.ptr, dA.ind, dA.val));
            const rocsparse_fill_mode fill = rocsparse_fill_mode_lower;
            ASSERT_EQ(rocsparse_spmat_set_attribute(
                          mat.d, rocsparse_spmat_fill_mode, &fill, sizeof(fill)),
                      rocsparse_status_success);
            ASSERT_NO_FATAL_FAILURE(create_dnvec(vx, M, dx));
            ASSERT_NO_FATAL_FAILURE(create_dnvec(vy, M, dy));
        }

        std::vector<double> solve(const std::vector<double>& b) const
        {
            return host_triangular_solve(A,
                                         rocsparse_fill_mode_lower,
                                         rocsparse_diag_type_non_unit,
                                         rocsparse_operation_none,
                                         ALPHA,
                                         b);
        }
    };

    // `call(stage, buffer)` takes the stage as 1 (buffer size), 2 (preprocess) or 3 (compute)
    // and writes the buffer size to `bytes`.
    template <typename Call>
    void run_stages(Call call, const size_t& bytes)
    {
        ASSERT_EQ(call(1, nullptr), rocsparse_status_success);
        const size_t queried = bytes;
        for(const int stage : {2, 3})
        {
            (void)hipGetLastError();
            EXPECT_EQ(call(stage, nullptr), rocsparse_status_invalid_pointer) << "stage " << stage;
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_EQ(hipGetLastError(), hipSuccess);
            EXPECT_EQ(bytes, queried);
        }
        device_vector<char> dbuf(bytes);
        ASSERT_EQ(call(2, dbuf), rocsparse_status_success);
        ASSERT_EQ(call(3, dbuf), rocsparse_status_success);
    }

    class L2DeviceNullTempBuffer : public rocsparse_ut::HandleTest
    {
    protected:
        rocsparse_int nmax  = 60;
        double        tol   = 1.0e-13;
        double        alpha = ALPHA;
        size_t        bytes = 0;

        rocsparse_status spsv(rocsparse_spmat_descr mat,
                              rocsparse_dnvec_descr x,
                              rocsparse_dnvec_descr y,
                              int                   stage,
                              size_t*               buffer_size,
                              void*                 buffer)
        {
            return rocsparse_spsv(handle,
                                  rocsparse_operation_none,
                                  &alpha,
                                  mat,
                                  x,
                                  y,
                                  rocsparse_datatype_f64_r,
                                  rocsparse_spsv_alg_default,
                                  static_cast<rocsparse_spsv_stage>(stage),
                                  buffer_size,
                                  buffer);
        }

        rocsparse_status spitsv(rocsparse_spmat_descr mat,
                                rocsparse_dnvec_descr x,
                                rocsparse_dnvec_descr y,
                                int                   stage,
                                void*                 buffer)
        {
            return rocsparse_spitsv(handle,
                                    &nmax,
                                    &tol,
                                    nullptr,
                                    rocsparse_operation_none,
                                    &alpha,
                                    mat,
                                    x,
                                    y,
                                    rocsparse_datatype_f64_r,
                                    rocsparse_spitsv_alg_default,
                                    static_cast<rocsparse_spitsv_stage>(stage),
                                    &bytes,
                                    buffer);
        }
    };

    TEST_F(L2DeviceNullTempBuffer, spsv)
    {
        lower_system s;
        ASSERT_NO_FATAL_FAILURE(s.init());
        auto call = [&](int stage, void* buffer) {
            return spsv(s.mat, s.vx, s.vy, stage, &bytes, buffer);
        };
        ASSERT_NO_FATAL_FAILURE(run_stages(call, bytes));
        EXPECT_TRUE(expect_near(s.solve(s.x), to_host(s.dy), "spsv y"));
        EXPECT_EQ(spsv(s.mat, s.vx, s.vy, 1, nullptr, s.dy), rocsparse_status_invalid_pointer);
    }

    TEST_F(L2DeviceNullTempBuffer, spsm_column_major)
    {
        lower_system s;
        ASSERT_NO_FATAL_FAILURE(s.init());
        const std::vector<double> B = make_vector<double>(2 * M, 5);
        device_vector<double>     dB(B), dC(std::vector<double>(2 * M, 0.0));
        dnmat_guard               mB, mC;
        ASSERT_EQ(rocsparse_create_dnmat_descr(
                      &mB.d, M, 2, M, dB, rocsparse_datatype_f64_r, rocsparse_order_column),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnmat_descr(
                      &mC.d, M, 2, M, dC, rocsparse_datatype_f64_r, rocsparse_order_column),
                  rocsparse_status_success);

        auto call = [&](int stage, void* buffer) {
            return rocsparse_spsm(handle,
                                  rocsparse_operation_none,
                                  rocsparse_operation_none,
                                  &alpha,
                                  s.mat,
                                  mB,
                                  mC,
                                  rocsparse_datatype_f64_r,
                                  rocsparse_spsm_alg_default,
                                  static_cast<rocsparse_spsm_stage>(stage),
                                  &bytes,
                                  buffer);
        };
        ASSERT_NO_FATAL_FAILURE(run_stages(call, bytes));
        std::vector<double> want = s.solve({B.begin(), B.begin() + M});
        const auto          c1   = s.solve({B.begin() + M, B.end()});
        want.insert(want.end(), c1.begin(), c1.end());
        EXPECT_TRUE(expect_near(want, to_host(dC), "spsm C"));
    }

    TEST_F(L2DeviceNullTempBuffer, spsm_row_major)
    {
        lower_system s;
        ASSERT_NO_FATAL_FAILURE(s.init());
        const std::vector<double> B = make_vector<double>(2 * M, 5);
        device_vector<double>     dB(B), dC(std::vector<double>(2 * M, 0.0));
        dnmat_guard               mB, mC;
        ASSERT_EQ(rocsparse_create_dnmat_descr(
                      &mB.d, M, 2, 2, dB, rocsparse_datatype_f64_r, rocsparse_order_row),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnmat_descr(
                      &mC.d, M, 2, 2, dC, rocsparse_datatype_f64_r, rocsparse_order_row),
                  rocsparse_status_success);

        auto call = [&](int stage, void* buffer) {
            return rocsparse_spsm(handle,
                                  rocsparse_operation_none,
                                  rocsparse_operation_none,
                                  &alpha,
                                  s.mat,
                                  mB,
                                  mC,
                                  rocsparse_datatype_f64_r,
                                  rocsparse_spsm_alg_default,
                                  static_cast<rocsparse_spsm_stage>(stage),
                                  &bytes,
                                  buffer);
        };
        ASSERT_NO_FATAL_FAILURE(run_stages(call, bytes));
        std::vector<double> want(2 * M);
        for(int j = 0; j < 2; ++j)
        {
            std::vector<double> b(M);
            for(int i = 0; i < M; ++i)
                b[i] = B[2 * i + j];
            const auto c = s.solve(b);
            for(int i = 0; i < M; ++i)
                want[2 * i + j] = c[i];
        }
        EXPECT_TRUE(expect_near(want, to_host(dC), "spsm C"));
    }

    TEST_F(L2DeviceNullTempBuffer, spitsv)
    {
        lower_system s;
        ASSERT_NO_FATAL_FAILURE(s.init());
        auto call
            = [&](int stage, void* buffer) { return spitsv(s.mat, s.vx, s.vy, stage, buffer); };
        ASSERT_NO_FATAL_FAILURE(run_stages(call, bytes));
        EXPECT_TRUE(expect_near(s.solve(s.x), to_host(s.dy), "spitsv y"));
    }

    TEST_F(L2DeviceNullTempBuffer, empty_matrix_needs_no_buffer)
    {
        device_vector<int32_t> ptr(std::vector<int32_t>(1, 0));
        spmat_guard            mat;
        dnvec_guard            vx, vy;
        ASSERT_NO_FATAL_FAILURE(create_csr(mat, 0, 0, ptr, nullptr, nullptr));
        ASSERT_NO_FATAL_FAILURE(create_dnvec(vx, 0, nullptr));
        ASSERT_NO_FATAL_FAILURE(create_dnvec(vy, 0, nullptr));
        bytes = 1;
        ASSERT_EQ(spsv(mat, vx, vy, 1, &bytes, nullptr), rocsparse_status_success);
        ASSERT_EQ(bytes, size_t{0});
        for(const int stage : {2, 3})
            EXPECT_EQ(spsv(mat, vx, vy, stage, nullptr, nullptr), rocsparse_status_success);
        bytes = 1;
        ASSERT_EQ(spitsv(mat, vx, vy, 1, nullptr), rocsparse_status_success);
        ASSERT_EQ(bytes, size_t{0});
        EXPECT_EQ(spitsv(mat, vx, vy, 2, nullptr), rocsparse_status_success);
        EXPECT_EQ(spitsv(mat, vx, vy, 3, nullptr), rocsparse_status_success);
    }

    // A matrix with rows but no entries still needs a buffer, for CSR and for CSC,
    // which is solved as the CSR transpose.
    TEST_F(L2DeviceNullTempBuffer, matrix_without_entries_needs_a_buffer)
    {
        device_vector<int32_t> ptr(std::vector<int32_t>(M + 1, 0));
        device_vector<double>  dx(std::vector<double>(M, 1.0)), dy(std::vector<double>(M, 0.0));
        for(const rocsparse_format format : {rocsparse_format_csr, rocsparse_format_csc})
        {
            SCOPED_TRACE(format == rocsparse_format_csr ? "csr" : "csc");
            spmat_guard mat;
            dnvec_guard vx, vy;
            if(format == rocsparse_format_csr)
            {
                ASSERT_NO_FATAL_FAILURE(create_csr(mat, M, 0, ptr, nullptr, nullptr));
            }
            else
            {
                ASSERT_EQ(rocsparse_create_csc_descr(&mat.d,
                                                     M,
                                                     M,
                                                     0,
                                                     ptr,
                                                     nullptr,
                                                     nullptr,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_index_base_zero,
                                                     rocsparse_datatype_f64_r),
                          rocsparse_status_success);
            }
            ASSERT_NO_FATAL_FAILURE(create_dnvec(vx, M, dx));
            ASSERT_NO_FATAL_FAILURE(create_dnvec(vy, M, dy));
            bytes = 0;
            ASSERT_EQ(spsv(mat, vx, vy, 1, &bytes, nullptr), rocsparse_status_success);
            EXPECT_GT(bytes, size_t{0});
            for(const int stage : {2, 3})
            {
                (void)hipGetLastError();
                EXPECT_EQ(spsv(mat, vx, vy, stage, nullptr, nullptr),
                          rocsparse_status_invalid_pointer)
                    << "stage " << stage;
                EXPECT_EQ(hipGetLastError(), hipSuccess);
            }
        }
    }
} // namespace
