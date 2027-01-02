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

// With alpha = 0 the products must give y = beta * y even when x or B holds NaN.
#include "unit_test_device_level2_common.hpp"

#include <limits>

using namespace level2;

namespace
{
    const auto op_n  = rocsparse_operation_none;
    const auto op_t  = rocsparse_operation_transpose;
    const auto i32   = rocsparse_indextype_i32;
    const auto f32   = rocsparse_datatype_f32_r;
    const auto base0 = rocsparse_index_base_zero;

    template <typename T>
    std::vector<T> nan_vector(size_t n)
    {
        return std::vector<T>(n, rocsparse_ut::scalar<T>(std::numeric_limits<float>::quiet_NaN()));
    }

    // Calls run(alpha, beta, y) with alpha = 0 and beta = 2 in device and, unless
    // device_only, host pointer mode and requires y = 2 * y0 exactly, so any NaN
    // reaching y is a mismatch.
    template <typename T, typename F>
    void expect_beta_y(rocsparse_handle handle, size_t size, F run, bool device_only = false)
    {
        const T              alpha = rocsparse_ut::scalar<T>(0.0f);
        const T              beta  = rocsparse_ut::scalar<T>(2.0f);
        const std::vector<T> y0    = make_vector<T>(size, 9);
        std::vector<T>       want(y0);
        for(auto& e : want)
            e = beta * e;

        device_vector<T> dalpha(std::vector<T>(1, alpha)), dbeta(std::vector<T>(1, beta));
        ASSERT_TRUE(dalpha.ptr && dbeta.ptr);
        for(const bool device : {false, true})
        {
            if(device_only && !device)
                continue;
            SCOPED_TRACE(::testing::Message() << "device pointer mode=" << device);
            device_vector<T>    dy(y0);
            scoped_pointer_mode mode(handle, device);
            ASSERT_TRUE(dy.ptr);
            run(device ? dalpha.ptr : &alpha, device ? dbeta.ptr : &beta, dy.ptr);
            if(::testing::Test::HasFatalFailure())
                return;
            EXPECT_TRUE(to_host(dy) == want);
        }
    }

    template <typename T>
    void spmv(rocsparse_handle      handle,
              rocsparse_spmv_alg    alg,
              rocsparse_spmat_descr A,
              int64_t               m,
              int64_t               n,
              bool                  device_only = false)
    {
        SCOPED_TRACE(::testing::Message() << "spmv alg=" << alg);
        const auto       dt = rocsparse_ut::dt_of<T>();
        device_vector<T> dx(nan_vector<T>(n));
        ASSERT_TRUE(dx.ptr);
        const auto run = [&](const T* alpha, const T* beta, T* y) {
            dnvec_guard      vx, vy;
            spmv_descr_guard descr;
            ASSERT_EQ(rocsparse_create_dnvec_descr(&vx.d, n, dx, dt), rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_dnvec_descr(&vy.d, m, y, dt), rocsparse_status_success);
            ASSERT_EQ(set_basic_inputs(handle, descr, alg, op_n, dt, dt), rocsparse_status_success);
            run_v2_spmv(handle, descr, A, vx, vy, alpha, beta);
        };
        expect_beta_y<T>(handle, m, run, device_only);
    }

    // Empty, short, medium and long rows, so that one matrix reaches every kernel of
    // the adaptive and LRB algorithms. Rows 1500 and 2500 span two and three
    // workgroups of the adaptive long-row kernel.
    template <typename T>
    host_csr<T> rows_matrix()
    {
        return make_csr_by_length<T>(3000, 7019, 0, [](int32_t i) {
            return i % 11 == 0   ? 0
                   : i == 1500   ? 4500
                   : i == 2500   ? 7000
                   : i % 97 == 5 ? 700
                                 : 1 + i % 61;
        });
    }

    template <typename T, typename I, typename J>
    rocsparse_status
        create_csr(spmat_guard& mat, const host_csr<T>& A, const device_csr<T, I, J>& dA)
    {
        const auto iI = rocsparse_ut::it_of<I>();
        const auto iJ = rocsparse_ut::it_of<J>();
        const auto dt = rocsparse_ut::dt_of<T>();
        return rocsparse_create_csr_descr(
            &mat.d, A.m, A.n, A.nnz(), dA.ptr, dA.ind, dA.val, iI, iJ, base0, dt);
    }

    template <typename T, typename I = int32_t, typename J = int32_t>
    void spmv_csr(rocsparse_handle      handle,
                  rocsparse_spmv_alg    alg,
                  const host_csr<T>&    A,
                  rocsparse_matrix_type type = rocsparse_matrix_type_general)
    {
        device_csr<T, I, J> dA(A);
        ASSERT_TRUE(dA.ok());
        spmat_guard mat;
        ASSERT_EQ(create_csr(mat, A, dA), rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spmat_set_attribute(mat, rocsparse_spmat_matrix_type, &type, sizeof(type)),
            rocsparse_status_success);
        spmv<T>(handle, alg, mat, A.m, A.n);
    }

    const rocsparse_spmv_alg csr_algs[] = {rocsparse_spmv_alg_csr_rowsplit,
                                           rocsparse_spmv_alg_csr_adaptive,
                                           rocsparse_spmv_alg_csr_lrb,
                                           rocsparse_spmv_alg_csr_nnzsplit};

    // NaN and Inf must match exactly, finite values within two ulps.
    void expect_values(const std::vector<float>& want, const std::vector<float>& got)
    {
        ASSERT_EQ(want.size(), got.size());
        const float eps   = std::numeric_limits<float>::epsilon();
        size_t      bad   = 0;
        size_t      first = 0;
        for(size_t i = 0; i < want.size(); ++i)
        {
            const bool ok = std::isnan(want[i]) ? std::isnan(got[i])
                            : std::isinf(want[i])
                                ? got[i] == want[i]
                                : std::abs(got[i] - want[i]) <= 2 * eps * std::abs(want[i]);
            if(!ok && bad++ == 0)
                first = i;
        }
        EXPECT_EQ(bad, 0u) << "first at " << first << " want=" << want[first]
                           << " got=" << got[first];
    }

    // A float CSR matrix on the device with its descriptor.
    struct csr_on_device
    {
        device_csr<float> dA;
        spmat_guard       mat;
        explicit csr_on_device(const host_csr<float>& A)
            : dA(A)
        {
            if(dA.ok())
                (void)create_csr(mat, A, dA);
        }
    };

    // One v2 spmv y = alpha * A * x + beta * y + gamma * z (analysis and compute),
    // without the extra term when z is null. gamma is a host or device pointer
    // like alpha.
    void spmv_csr_once(rocsparse_handle      handle,
                       rocsparse_spmv_alg    alg,
                       rocsparse_spmat_descr A,
                       int64_t               m,
                       int64_t               n,
                       const float*          x,
                       const float*          alpha,
                       const float*          beta,
                       float*                y,
                       const float*          gamma = nullptr,
                       const float*          z     = nullptr)
    {
        dnvec_guard      vx, vy, vgamma, vz;
        spmv_descr_guard descr;
        ASSERT_EQ(rocsparse_create_dnvec_descr(&vx.d, n, const_cast<float*>(x), f32),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(&vy.d, m, y, f32), rocsparse_status_success);
        ASSERT_EQ(set_basic_inputs(handle, descr, alg, op_n, f32, f32), rocsparse_status_success);
        if(z)
        {
            ASSERT_EQ(rocsparse_create_dnvec_descr(&vgamma.d, 1, const_cast<float*>(gamma), f32),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_dnvec_descr(&vz.d, m, const_cast<float*>(z), f32),
                      rocsparse_status_success);
            rocsparse_const_dnvec_descr zs[] = {vz.d};
            ASSERT_EQ(rocsparse_spmv_set_extra(handle, descr, 1, vgamma.d, zs, nullptr),
                      rocsparse_status_success);
        }
        run_v2_spmv(handle, descr, A, vx, vy, alpha, beta);
    }

    void spmm_csr(rocsparse_handle       handle,
                  const host_csr<float>& A,
                  rocsparse_spmm_alg     alg,
                  rocsparse_operation    op_A,
                  rocsparse_operation    op_B,
                  int64_t                n)
    {
        SCOPED_TRACE(::testing::Message()
                     << "spmm alg=" << alg << " op_A=" << op_A << " op_B=" << op_B << " n=" << n);
        const int64_t m      = (op_A == op_n) ? A.m : A.n;
        const int64_t k      = (op_A == op_n) ? A.n : A.m;
        const int64_t rows_B = (op_B == op_n) ? k : n;
        const int64_t cols_B = (op_B == op_n) ? n : k;

        device_csr<float>    dA(A);
        device_vector<float> dB(nan_vector<float>(rows_B * cols_B));
        ASSERT_TRUE(dA.ok() && dB.ptr);
        spmat_guard mat;
        dnmat_guard mB;
        ASSERT_EQ(create_csr(mat, A, dA), rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnmat_descr(
                      &mB.d, rows_B, cols_B, rows_B, dB, f32, rocsparse_order_column),
                  rocsparse_status_success);

        expect_beta_y<float>(handle, m * n, [&](const float* alpha, const float* beta, float* C) {
            dnmat_guard mC;
            ASSERT_EQ(rocsparse_create_dnmat_descr(&mC.d, m, n, m, C, f32, rocsparse_order_column),
                      rocsparse_status_success);
            size_t     bytes = 0;
            const auto spmm  = [&](rocsparse_spmm_stage stage, void* buf) {
                return rocsparse_spmm(
                    handle, op_A, op_B, alpha, mat, mB, beta, mC, f32, alg, stage, &bytes, buf);
            };
            ASSERT_EQ(spmm(rocsparse_spmm_stage_buffer_size, nullptr), rocsparse_status_success);
            device_vector<char> dbuf(std::max<size_t>(bytes, 1));
            ASSERT_EQ(spmm(rocsparse_spmm_stage_preprocess, dbuf), rocsparse_status_success);
            ASSERT_EQ(spmm(rocsparse_spmm_stage_compute, dbuf), rocsparse_status_success);
        });
    }

    struct AlphaZeroDevice : public rocsparse_ut::HandleTest
    {
    };

    TEST_F(AlphaZeroDevice, spmv_csr)
    {
        const host_csr<float> A = rows_matrix<float>();
        for(const auto alg : csr_algs)
            spmv_csr(handle, alg, A);
        spmv_csr(handle, rocsparse_spmv_alg_csr_lrb, rows_matrix<rocsparse_float_complex>());
        spmv_csr<double, int64_t, int64_t>(
            handle, rocsparse_spmv_alg_csr_adaptive, rows_matrix<double>());
    }

    // beta and y0 for which y + (beta - 1) * y differs from beta * y, x holding NaN.
    TEST_F(AlphaZeroDevice, spmv_csr_beta)
    {
        const host_csr<float> A = rows_matrix<float>();
        csr_on_device         dev(A);
        device_vector<float>  dx(nan_vector<float>(A.n));
        ASSERT_TRUE(dev.mat.d && dx.ptr);
        const float                   inf = std::numeric_limits<float>::infinity();
        const float                   nan = std::numeric_limits<float>::quiet_NaN();
        const std::pair<float, float> cases[]
            = {{0.0f, nan}, {0.5f, inf}, {-1.0f, inf}, {0.1f, 3.0f}, {2.0f, 3.0f}};
        const float alpha = 0.0f;
        for(const auto alg : csr_algs)
            for(const auto& c : cases)
                for(const bool device : {false, true})
                {
                    const float beta = c.first;
                    SCOPED_TRACE(::testing::Message() << "alg=" << alg << " beta=" << beta << " y0="
                                                      << c.second << " device=" << device);
                    device_vector<float> dy(std::vector<float>(A.m, c.second));
                    device_vector<float> dalpha(std::vector<float>(1, alpha)),
                        dbeta(std::vector<float>(1, beta));
                    ASSERT_TRUE(dy.ptr && dalpha.ptr && dbeta.ptr);
                    scoped_pointer_mode mode(handle, device);
                    spmv_csr_once(handle,
                                  alg,
                                  dev.mat,
                                  A.m,
                                  A.n,
                                  dx,
                                  device ? dalpha.ptr : &alpha,
                                  device ? dbeta.ptr : &beta,
                                  dy);
                    if(::testing::Test::HasFatalFailure())
                        return;
                    expect_values(std::vector<float>(A.m, beta == 0.0f ? 0.0f : beta * c.second),
                                  to_host(dy));
                }
    }

    // alpha = 0 with an extra term gamma * z, x holding NaN.
    TEST_F(AlphaZeroDevice, spmv_csr_extra)
    {
        const host_csr<float>    A = rows_matrix<float>();
        csr_on_device            dev(A);
        const std::vector<float> y0 = make_vector<float>(A.m, 9);
        const std::vector<float> z  = make_vector<float>(A.m, 20);
        device_vector<float>     dx(nan_vector<float>(A.n)), dz(z);
        ASSERT_TRUE(dev.mat.d && dx.ptr && dz.ptr);
        const float alpha = 0.0f, gamma = 1.5f;
        for(const auto alg : csr_algs)
            for(const float beta : {1.0f, 2.0f})
                for(const bool device : {false, true})
                {
                    SCOPED_TRACE(::testing::Message()
                                 << "alg=" << alg << " beta=" << beta << " device=" << device);
                    device_vector<float> dy(y0), dalpha(std::vector<float>(1, alpha)),
                        dbeta(std::vector<float>(1, beta)), dgamma(std::vector<float>(1, gamma));
                    ASSERT_TRUE(dy.ptr && dalpha.ptr && dbeta.ptr && dgamma.ptr);
                    scoped_pointer_mode mode(handle, device);
                    spmv_csr_once(handle,
                                  alg,
                                  dev.mat,
                                  A.m,
                                  A.n,
                                  dx,
                                  device ? dalpha.ptr : &alpha,
                                  device ? dbeta.ptr : &beta,
                                  dy,
                                  device ? dgamma.ptr : &gamma,
                                  dz);
                    if(::testing::Test::HasFatalFailure())
                        return;
                    std::vector<float> want(A.m);
                    for(int32_t i = 0; i < A.m; ++i)
                        want[i] = beta * y0[i] + gamma * z[i];
                    expect_values(want, to_host(dy));
                }
    }

    // One analysis, then a compute with alpha = 0 followed by one with alpha = 1, so
    // the long-row flags left by the first call must still be valid for the second.
    TEST_F(AlphaZeroDevice, spmv_csr_reuse_analysis)
    {
        const host_csr<float>    A = rows_matrix<float>();
        csr_on_device            dev(A);
        const std::vector<float> x  = make_vector<float>(A.n, 2);
        const std::vector<float> y0 = make_vector<float>(A.m, 9);
        device_vector<float>     dnan(nan_vector<float>(A.n)), dx(x);
        ASSERT_TRUE(dev.mat.d && dnan.ptr && dx.ptr);
        const float          zero = 0.0f, one = 1.0f, beta0 = 2.0f, beta1 = -0.5f;
        device_vector<float> dzero(std::vector<float>(1, zero)), done(std::vector<float>(1, one)),
            dbeta0(std::vector<float>(1, beta0)), dbeta1(std::vector<float>(1, beta1));
        ASSERT_TRUE(dzero.ptr && done.ptr && dbeta0.ptr && dbeta1.ptr);
        for(const auto alg : csr_algs)
            for(const bool device : {false, true})
            {
                SCOPED_TRACE(::testing::Message() << "alg=" << alg << " device=" << device);
                device_vector<float> dy(y0);
                ASSERT_TRUE(dy.ptr);
                scoped_pointer_mode mode(handle, device);
                dnvec_guard         vx, vy;
                spmv_descr_guard    descr;
                ASSERT_EQ(rocsparse_create_dnvec_descr(&vx.d, A.n, dnan, f32),
                          rocsparse_status_success);
                ASSERT_EQ(rocsparse_create_dnvec_descr(&vy.d, A.m, dy, f32),
                          rocsparse_status_success);
                ASSERT_EQ(set_basic_inputs(handle, descr, alg, op_n, f32, f32),
                          rocsparse_status_success);
                const auto stage = [&](rocsparse_v2_spmv_stage st, const float* a, const float* b) {
                    size_t bytes = 0;
                    ASSERT_EQ(rocsparse_v2_spmv_buffer_size(
                                  handle, descr, dev.mat, vx, vy, st, &bytes, nullptr),
                              rocsparse_status_success);
                    device_vector<char> dbuf(std::max<size_t>(bytes, 1));
                    ASSERT_TRUE(dbuf.ptr);
                    ASSERT_EQ(rocsparse_v2_spmv(handle,
                                                descr,
                                                a,
                                                dev.mat,
                                                vx,
                                                b,
                                                vy,
                                                st,
                                                bytes,
                                                bytes ? dbuf.ptr : nullptr,
                                                nullptr),
                              rocsparse_status_success);
                };
                const float* a0 = device ? dzero.ptr : &zero;
                const float* a1 = device ? done.ptr : &one;
                const float* b0 = device ? dbeta0.ptr : &beta0;
                const float* b1 = device ? dbeta1.ptr : &beta1;
                stage(rocsparse_v2_spmv_stage_analysis, a0, b0);
                stage(rocsparse_v2_spmv_stage_compute, a0, b0);
                if(::testing::Test::HasFatalFailure())
                    return;
                std::vector<float> y1 = to_host(dy);
                std::vector<float> want(y0);
                for(auto& e : want)
                    e = beta0 * e;
                expect_values(want, y1);

                ASSERT_EQ(rocsparse_dnvec_set_values(vx, dx), rocsparse_status_success);
                stage(rocsparse_v2_spmv_stage_compute, a1, b1);
                if(::testing::Test::HasFatalFailure())
                    return;
                EXPECT_TRUE(expect_near(
                    csr_gemv<float>(A, op_n, one, x, beta1, y1), to_host(dy), "y after alpha = 1"));
            }
    }

    TEST_F(AlphaZeroDevice, spmv_csr_symmetric)
    {
        const auto            sym  = rocsparse_matrix_type_symmetric;
        const host_csr<float> band = make_triangular_pattern<float>(2000, 40, true, false, true);
        spmv_csr(handle, rocsparse_spmv_alg_csr_rowsplit, band, sym);
        spmv_csr(handle, rocsparse_spmv_alg_csr_adaptive, band, sym);

        // Only rows 0 and 2999 hold an entry, so one row block spans more than 2048 rows
        // and the large symmetric adaptive kernel runs.
        host_csr<float> wide;
        wide.m = wide.n = 3000;
        wide.ptr.assign(wide.m + 1, 1);
        wide.ptr.front() = 0;
        wide.ptr.back()  = 2;
        wide.ind         = {0, wide.m - 1};
        wide.val         = {1.0f, 1.0f};
        spmv_csr(handle, rocsparse_spmv_alg_csr_adaptive, wide, sym);
    }

    TEST_F(AlphaZeroDevice, spmv_ell)
    {
        const host_csr<float>  A = make_matrix<float>(700, 400, 0, 150, 7);
        const host_ell<float>  E = to_ell(A);
        device_vector<int32_t> dcol(E.col);
        device_vector<float>   dval(E.val);
        ASSERT_TRUE(dcol.ptr && dval.ptr);
        spmat_guard ell;
        ASSERT_EQ(
            rocsparse_create_ell_descr(&ell.d, A.m, A.n, dcol, dval, E.width, i32, base0, f32),
            rocsparse_status_success);
        spmv<float>(handle, rocsparse_spmv_alg_ell, ell, A.m, A.n);
    }

    TEST_F(AlphaZeroDevice, spmv_sell)
    {
        const host_csr<float> A = make_matrix<float>(700, 400, 0, 150, 7);
        // Slices of more than 128 rows take the large slice kernel.
        for(const int32_t slice : {4, 256})
        {
            const host_sell<float> S = to_sell(A, slice);
            device_vector<int32_t> soff(S.offsets), scol(S.col);
            device_vector<float>   sval(S.val);
            ASSERT_TRUE(soff.ptr && scol.ptr && sval.ptr);
            spmat_guard            mat;
            const rocsparse_status st = rocsparse_create_sell_descr(
                &mat.d, A.m, A.n, A.nnz(), slice, S.colval, soff, scol, sval, i32, i32, base0, f32);
            ASSERT_EQ(st, rocsparse_status_success);
            spmv<float>(handle, rocsparse_spmv_alg_sell, mat, A.m, A.n, /* device_only */ true);
        }
    }

    TEST_F(AlphaZeroDevice, gebsrmv)
    {
        // One shape per kernel class 1xn, 2xn, 3xn, 4xn, mxn, mxn_16 and general.
        const std::pair<int32_t, int32_t> dims[]
            = {{1, 3}, {2, 3}, {3, 2}, {4, 5}, {6, 3}, {10, 4}, {20, 3}};
        for(const auto& d : dims)
        {
            SCOPED_TRACE(::testing::Message() << "gebsrmv " << d.first << "x" << d.second);
            const auto                   dir = rocsparse_direction_row;
            const host_bsr<float>        A   = make_bsr<float>(120, 90, 5, d.first, d.second, dir);
            device_vector<rocsparse_int> dptr(convert_vector<rocsparse_int>(A.ptr)),
                dind(convert_vector<rocsparse_int>(A.ind));
            device_vector<float> dval(A.val), dx(nan_vector<float>(size_t(A.nb) * A.cbd));
            mat_descr            descr;
            ASSERT_TRUE(dptr.ptr && dind.ptr && dval.ptr && dx.ptr && descr.d);
            expect_beta_y<float>(
                handle, size_t(A.mb) * A.rbd, [&](const float* alpha, const float* beta, float* y) {
                    ASSERT_EQ(gebsrmv<float>(handle,
                                             dir,
                                             op_n,
                                             A.mb,
                                             A.nb,
                                             A.nnzb(),
                                             alpha,
                                             descr.d,
                                             dval.ptr,
                                             dptr.ptr,
                                             dind.ptr,
                                             A.rbd,
                                             A.cbd,
                                             dx.ptr,
                                             beta,
                                             y),
                              rocsparse_status_success);
                });
        }
    }

    TEST_F(AlphaZeroDevice, gemvi)
    {
        const rocsparse_int        m = 300, n = 200;
        std::vector<rocsparse_int> ind;
        for(rocsparse_int j = 0; j < n; j += 4)
            ind.push_back(j);
        const rocsparse_int nnz   = static_cast<rocsparse_int>(ind.size());
        size_t              bytes = 0;
        ASSERT_EQ(gemvi_buffer_size<float>(handle, op_n, m, n, nnz, &bytes),
                  rocsparse_status_success);

        device_vector<float> dA(make_vector<float>(size_t(m) * n, 1)), dx(nan_vector<float>(nnz));
        device_vector<rocsparse_int> dind(ind);
        device_vector<char>          dbuf(std::max<size_t>(bytes, 1));
        ASSERT_TRUE(dA.ptr && dx.ptr && dind.ptr && dbuf.ptr);
        expect_beta_y<float>(handle, m, [&](const float* alpha, const float* beta, float* y) {
            ASSERT_EQ(
                gemvi<float>(handle, op_n, m, n, alpha, dA, m, nnz, dx, dind, beta, y, base0, dbuf),
                rocsparse_status_success);
        });
    }

    // n = 3 reaches the shared and remainder kernels, n = 103 the main column kernels
    // followed by a remainder.
    TEST_F(AlphaZeroDevice, spmm_csr)
    {
        const host_csr<float> A = make_matrix<float>(300, 250, 0, 200, 7);
        for(const auto trans_B : {op_n, op_t})
        {
            for(const auto alg : {rocsparse_spmm_alg_csr_row_split,
                                  rocsparse_spmm_alg_csr_nnz_split,
                                  rocsparse_spmm_alg_csr_merge_path})
                for(const int64_t n : {3, 103})
                    spmm_csr(handle, A, alg, op_n, trans_B, n);
            spmm_csr(handle, A, rocsparse_spmm_alg_csr_row_split, op_t, trans_B, 3);
        }
    }
}
