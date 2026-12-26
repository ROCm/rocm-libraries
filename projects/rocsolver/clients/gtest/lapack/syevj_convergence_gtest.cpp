/* **************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 * *************************************************************************/

/* Regression tests for the SYEVJ convergence test and its info output.
 *
 * The shared syevj test harness only generates diagonally dominant matrices,
 * which cannot reach these paths; each case below is built explicitly. */

#include <complex>
#include <limits>

#include "common/misc/client_util.hpp"
#include "common/misc/clientcommon.hpp"
#include "common/misc/rocsolver.hpp"
#include "common/misc/rocsolver_test.hpp"

using namespace std;

namespace
{
template <typename T>
using real_of = decltype(std::real(T{}));

template <typename T>
struct syevj_result
{
    vector<real_of<T>> W; // bc * n eigenvalues
    vector<T> V; // bc * n * n eigenvectors
    vector<real_of<T>> residual;
    vector<rocblas_int> n_sweeps;
    vector<rocblas_int> info;
};

/* Runs strided-batched syevj/heevj on bc column-major n-by-n matrices stored
   back to back in hA, with eigenvectors and ascending eigenvalues, into r. */
template <typename T>
void run_syevj(syevj_result<T>& r,
               rocblas_int n,
               const vector<T>& hA,
               rocblas_int bc = 1,
               rocblas_int max_sweeps = 100,
               rocblas_fill uplo = rocblas_fill_upper,
               real_of<T> reltol = 0)
{
    using S = real_of<T>;
    const rocblas_stride stA = rocblas_stride(n) * n;
    ASSERT_EQ(hA.size(), size_t(stA) * bc);
    rocblas_local_handle handle;

    device_strided_batch_vector<T> dA(stA, 1, stA, bc);
    device_strided_batch_vector<S> dW(n, 1, n, bc);
    device_strided_batch_vector<S> dres(1, 1, 1, bc);
    device_strided_batch_vector<rocblas_int> dsweeps(1, 1, 1, bc);
    device_strided_batch_vector<rocblas_int> dinfo(1, 1, 1, bc);
    CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dW.memcheck());
    CHECK_HIP_ERROR(dres.memcheck());
    CHECK_HIP_ERROR(dsweeps.memcheck());
    CHECK_HIP_ERROR(dinfo.memcheck());
    CHECK_HIP_ERROR(hipMemcpy(dA.data(), hA.data(), sizeof(T) * hA.size(), hipMemcpyHostToDevice));

    CHECK_ROCBLAS_ERROR(rocsolver_syevj_heevj(true, handle, rocblas_esort_ascending,
                                              rocblas_evect_original, uplo, n, dA.data(), n, stA,
                                              reltol, dres.data(), max_sweeps, dsweeps.data(),
                                              dW.data(), rocblas_stride(n), dinfo.data(), bc));

    r.W.resize(size_t(n) * bc);
    r.V.resize(size_t(stA) * bc);
    r.residual.resize(bc);
    r.n_sweeps.resize(bc);
    r.info.resize(bc);
    CHECK_HIP_ERROR(hipMemcpy(r.W.data(), dW.data(), sizeof(S) * r.W.size(), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(r.V.data(), dA.data(), sizeof(T) * r.V.size(), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(r.residual.data(), dres.data(), sizeof(S) * bc, hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(r.n_sweeps.data(), dsweeps.data(), sizeof(rocblas_int) * bc,
                              hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(
        hipMemcpy(r.info.data(), dinfo.data(), sizeof(rocblas_int) * bc, hipMemcpyDeviceToHost));
}

/* n-by-n Hilbert matrix: dense and far from diagonal, so one sweep cannot diagonalize it. */
vector<float> hilbert(rocblas_int n)
{
    vector<float> A(size_t(n) * n);
    for(rocblas_int i = 0; i < n; i++)
        for(rocblas_int j = 0; j < n; j++)
            A[i + j * n] = 1.0f / float(i + j + 1);
    return A;
}

/* n-by-n matrix with s on the diagonal and one off-diagonal pair t (i*t if complex) at
   (0, 1). Its eigenvalues, ascending, are s - t, s (n - 2 times) and s + t. */
template <typename T>
vector<T> pair_matrix(rocblas_int n, double s, double t)
{
    vector<T> A(size_t(n) * n, T(0));
    for(rocblas_int i = 0; i < n; i++)
        A[i + i * n] = T(s);
    if constexpr(rocblas_is_complex<T>)
    {
        A[0 + 1 * n] = T(0, t);
        A[1 + 0 * n] = T(0, -t);
    }
    else
    {
        A[0 + 1 * n] = T(t);
        A[1 + 0 * n] = T(t);
    }
    return A;
}

complex<double> as_cd(float x)
{
    return x;
}
complex<double> as_cd(double x)
{
    return x;
}
complex<double> as_cd(rocblas_float_complex x)
{
    return {x.real(), x.imag()};
}
complex<double> as_cd(rocblas_double_complex x)
{
    return {x.real(), x.imag()};
}

/* Checks batch b of r against pair_matrix(n, s, t): convergence, eigenvalues, a finite
   residual, and the eigenvectors (in units of s, so that nothing overflows in double). */
template <typename T>
void check_pair(const syevj_result<T>& r, rocblas_int b, rocblas_int n, double s, double t)
{
    using S = real_of<T>;
    const double tol = 16 * double(std::numeric_limits<S>::epsilon()) * n;
    const auto hA = pair_matrix<T>(n, s, t);
    const S* W = r.W.data() + size_t(b) * n;
    const T* V = r.V.data() + size_t(b) * n * n;

    EXPECT_EQ(r.info[b], 0);
    EXPECT_GT(r.n_sweeps[b], 0) << "the Jacobi loop never ran";
    EXPECT_TRUE(std::isfinite(r.residual[b]));
    EXPECT_LE(double(r.residual[b]) / s, tol);

    for(rocblas_int i = 0; i < n; i++)
    {
        double exact = (i == 0 ? s - t : (i == n - 1 ? s + t : s));
        EXPECT_NEAR(double(W[i]) / s, exact / s, tol) << "eigenvalue " << i;
    }

    double resid = 0, orth = 0;
    for(rocblas_int j = 0; j < n; j++)
    {
        for(rocblas_int i = 0; i < n; i++)
        {
            complex<double> av = 0, vv = 0;
            for(rocblas_int k = 0; k < n; k++)
            {
                av += as_cd(hA[i + k * n]) / s * as_cd(V[k + j * n]);
                vv += conj(as_cd(V[k + i * n])) * as_cd(V[k + j * n]);
            }
            av -= as_cd(V[i + j * n]) * (double(W[j]) / s);
            resid = rocblas_max_nan(abs(av), resid);
            orth = rocblas_max_nan(abs(vv - (i == j ? 1.0 : 0.0)), orth);
        }
    }
    EXPECT_LE(resid, tol) << "||A V - V L|| / s";
    EXPECT_LE(orth, tol) << "||V^H V - I||";
}

template <typename T>
void check_scale(rocblas_int n, double s, double t, rocblas_fill uplo = rocblas_fill_upper)
{
    SCOPED_TRACE(testing::Message() << "n = " << n << ", s = " << s << ", t = " << t
                                    << (uplo == rocblas_fill_lower ? ", lower" : ", upper"));
    syevj_result<T> r;
    run_syevj(r, n, pair_matrix<T>(n, s, t), 1, 100, uplo);
    check_pair(r, 0, n, s, t);
}

} // namespace

/* A run stopped by max_sweeps reports info = 1 on both sides of the small-kernel
   switch (n <= 58 small, n = 59 blocked). */
TEST(checkin_lapack, SYEVJ_reports_non_convergence)
{
    for(rocblas_int n : {8, 58, 59})
    {
        syevj_result<float> full, capped;
        run_syevj(full, n, hilbert(n));
        ASSERT_EQ(full.info[0], 0) << "n = " << n;
        ASSERT_GT(full.n_sweeps[0], 1) << "n = " << n << ": converges too fast to exercise the cap";

        run_syevj(capped, n, hilbert(n), 1, 1);
        EXPECT_EQ(capped.info[0], 1) << "n = " << n << ": capped at one sweep";
        EXPECT_EQ(capped.n_sweeps[0], 1) << "n = " << n;
    }
}

/* A NaN or Inf off-diagonal entry reports non-convergence on both paths. */
TEST(checkin_lapack, SYEVJ_nonfinite_reports_non_convergence)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for(float bad : {nan, inf})
        for(rocblas_int n : {8, 58, 59})
        {
            auto hA = hilbert(n);
            hA[0 + 1 * n] = hA[1 + 0 * n] = bad;
            syevj_result<float> r;
            run_syevj(r, n, hA);
            EXPECT_EQ(r.info[0], 1) << "n = " << n << ", entry " << bad;
        }
}

/* An Inf diagonal entry cannot be scaled away, so it reports non-convergence on both paths. */
TEST(checkin_lapack, SYEVJ_inf_diagonal_reports_non_convergence)
{
    for(rocblas_int n : {8, 58, 59})
    {
        auto hA = hilbert(n);
        hA[0] = std::numeric_limits<float>::infinity();
        syevj_result<float> r;
        run_syevj(r, n, hA);
        EXPECT_EQ(r.info[0], 1) << "n = " << n;
    }
}

/* A finite matrix whose ||A||_F^2 * reltol^2 overflows converges at once: reltol >= 1
   accepts A as it is. */
TEST(checkin_lapack, SYEVJ_large_reltol_converges)
{
    for(rocblas_int n : {8, 58, 59})
    {
        syevj_result<float> r;
        run_syevj(r, n, hilbert(n), 1, 100, rocblas_fill_upper, 1e30f);
        EXPECT_EQ(r.info[0], 0) << "n = " << n;
        EXPECT_EQ(r.n_sweeps[0], 0) << "n = " << n;
    }
}

/* Input whose squared Frobenius norm overflows still converges to the right eigenpairs.
   s = 1e38 and 1e308 are near the top of the range; s = 1 and 1e18 (fp32) and 1e150 (fp64)
   do not overflow and take the unscaled path. */
TEST(checkin_lapack, SYEVJ_overflowing_norm_is_scaled)
{
    for(double s : {1.0, 1e18, 1e20, 1e30, 1e38})
        check_scale<float>(4, s, s / 2);
    check_scale<float>(64, 1e18, 1e16);
    check_scale<float>(64, 1e19, 1e17); // off(A)^2 finite, so only the tolerance overflows
    check_scale<float>(4, 1e30, 5e29, rocblas_fill_lower);
    check_scale<float>(64, 1e19, 1e17, rocblas_fill_lower);

    for(double s : {1e150, 1e160, 1e308})
        check_scale<double>(4, s, s / 2);
    check_scale<double>(64, 1e160, 1e150);
}

TEST(checkin_lapack, HEEVJ_overflowing_norm_is_scaled)
{
    check_scale<rocblas_float_complex>(4, 1e30, 5e29);
    check_scale<rocblas_float_complex>(64, 1e19, 1e17);
    check_scale<rocblas_double_complex>(4, 1e160, 5e159);
}

/* Each matrix of a batch keeps its own scale. */
TEST(checkin_lapack, SYEVJ_overflowing_norm_is_scaled_per_matrix)
{
    for(rocblas_int n : {4, 64})
    {
        const double s[3] = {1.0, 1e30, 2.0};
        vector<float> hA;
        for(double sb : s)
        {
            auto Ab = pair_matrix<float>(n, sb, sb / 2);
            hA.insert(hA.end(), Ab.begin(), Ab.end());
        }
        syevj_result<float> r;
        run_syevj(r, n, hA, 3);
        for(rocblas_int b = 0; b < 3; b++)
        {
            SCOPED_TRACE(testing::Message() << "n = " << n << ", batch " << b);
            check_pair(r, b, n, s[b], s[b] / 2);
        }
    }
}

namespace
{
/* Graded diagonal input whose norm overflows, diag(big, big, tiny, 1) and zeros, is already
   diagonal, so W must be exact: the scaling must not flush tiny to zero. */
template <typename T>
void check_graded(rocblas_int n, double big, double tiny)
{
    vector<T> hA(size_t(n) * n, T(0));
    hA[0] = hA[1 + n] = T(big);
    hA[2 + 2 * n] = T(tiny);
    hA[3 + 3 * n] = T(1);
    syevj_result<T> r;
    run_syevj(r, n, hA);
    ASSERT_EQ(r.info[0], 0) << "n = " << n << ", big = " << big;
    vector<double> exact(n, 0.0);
    exact[n - 4] = tiny;
    exact[n - 3] = 1;
    exact[n - 2] = exact[n - 1] = big;
    for(rocblas_int i = 0; i < n; i++)
        EXPECT_EQ(r.W[i], T(exact[i])) << "eigenvalue " << i << ", n = " << n << ", big = " << big;
}
} // namespace

TEST(checkin_lapack, SYEVJ_overflow_scaling_keeps_small_eigenvalues)
{
    for(rocblas_int n : {4, 64})
    {
        check_graded<float>(n, 1e20, 1e-30);
        check_graded<double>(n, 1e160, 1e-290);
    }
}

/* GESVDJ runs SYEVJ on A^H A, whose squared Frobenius norm overflows in fp32 once
   sigma_max exceeds about 4e9, while A^H A itself is still representable. */
TEST(checkin_lapack, GESVDJ_overflowing_gram_norm_is_scaled)
{
    const rocblas_int n = 4;
    const double s = 1e12, t = 5e11; // singular values s + t, s, s, s - t
    auto hA = pair_matrix<float>(n, s, t);
    const rocblas_stride st = rocblas_stride(n) * n;

    rocblas_local_handle handle;
    device_strided_batch_vector<float> dA(st, 1, st, 1);
    device_strided_batch_vector<float> dS(n, 1, n, 1);
    device_strided_batch_vector<float> dU(st, 1, st, 1);
    device_strided_batch_vector<float> dV(st, 1, st, 1);
    device_strided_batch_vector<float> dres(1, 1, 1, 1);
    device_strided_batch_vector<rocblas_int> dsweeps(1, 1, 1, 1);
    device_strided_batch_vector<rocblas_int> dinfo(1, 1, 1, 1);
    CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dS.memcheck());
    CHECK_HIP_ERROR(dU.memcheck());
    CHECK_HIP_ERROR(dV.memcheck());
    CHECK_HIP_ERROR(dres.memcheck());
    CHECK_HIP_ERROR(dsweeps.memcheck());
    CHECK_HIP_ERROR(dinfo.memcheck());
    CHECK_HIP_ERROR(hipMemcpy(dA.data(), hA.data(), sizeof(float) * hA.size(), hipMemcpyHostToDevice));

    CHECK_ROCBLAS_ERROR(rocsolver_gesvdj(false, handle, rocblas_svect_singular,
                                         rocblas_svect_singular, n, n, dA.data(), n, st, 0.0f,
                                         dres.data(), 100, dsweeps.data(), dS.data(), n, dU.data(),
                                         n, st, dV.data(), n, st, dinfo.data(), 1));

    vector<float> hS(n);
    rocblas_int n_sweeps = -1, info = -1;
    CHECK_HIP_ERROR(hipMemcpy(hS.data(), dS.data(), sizeof(float) * n, hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(&n_sweeps, dsweeps.data(), sizeof(rocblas_int), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(&info, dinfo.data(), sizeof(rocblas_int), hipMemcpyDeviceToHost));

    EXPECT_EQ(info, 0);
    EXPECT_GT(n_sweeps, 0) << "the Jacobi loop never ran";
    const double exact[4] = {s + t, s, s, s - t};
    for(rocblas_int i = 0; i < n; i++)
        EXPECT_NEAR(double(hS[i]) / s, exact[i] / s, 1e-5) << "singular value " << i;
}
