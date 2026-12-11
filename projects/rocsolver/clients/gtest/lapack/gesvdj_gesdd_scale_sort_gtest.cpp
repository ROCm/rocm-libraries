/* **************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

/* GESVDJ, GESVDJ_NOTRANSV and GESDD on badly scaled input, and the descending order of S.
   The shared SVD harnesses only generate well-scaled, well-separated spectra. */

#include <complex>
#include <limits>
#include <memory>
#include <random>

#include "common/misc/client_util.hpp"
#include "common/misc/clientcommon.hpp"
#include "common/misc/rocsolver.hpp"
#include "common/misc/rocsolver_test.hpp"

using namespace std;

namespace
{
template <typename T>
using real_of = decltype(std::real(T{}));
using cd = complex<double>;

enum class svd_fn
{
    gesvdj,
    gesvdj_notransv,
    gesdd
};
enum class svd_mode
{
    normal,
    strided,
    batched
};

const char* name(svd_fn f)
{
    return f == svd_fn::gesvdj ? "gesvdj" : f == svd_fn::gesdd ? "gesdd" : "gesvdj_notransv";
}
const char* name(svd_mode md)
{
    return md == svd_mode::normal ? "normal"
        : md == svd_mode::strided ? "strided_batched"
                                  : "batched";
}

cd as_cd(float x)
{
    return x;
}
cd as_cd(double x)
{
    return x;
}
cd as_cd(rocblas_float_complex x)
{
    return {x.real(), x.imag()};
}
cd as_cd(rocblas_double_complex x)
{
    return {x.real(), x.imag()};
}
template <typename T>
T from_cd(cd x)
{
    if constexpr(rocblas_is_complex<T>)
        return T(real_of<T>(x.real()), real_of<T>(x.imag()));
    else
        return T(x.real());
}

template <typename T>
struct svd_result
{
    rocblas_int m, n, k;
    svd_fn fn;
    bool has_u, has_v;
    rocblas_status status = rocblas_status_internal_error; // stays so if a HIP call fails
    vector<real_of<T>> S; // bc * k
    vector<T> U; // bc * m * k: the first k left singular vectors, ldu = m
    vector<T> V; // bc * k * n: their V^H rows with ldv = k, or V columns with ldv = n (notransv)
    vector<real_of<T>> residual;
    vector<rocblas_int> info;
    bool pad_ok = true; // the padding rows of A, U and V came back untouched

    cd u(rocblas_int b, rocblas_int r, rocblas_int i) const
    {
        return as_cd(U[size_t(b) * m * k + r + size_t(i) * m]);
    }
    // entry r of right singular vector i
    cd v(rocblas_int b, rocblas_int r, rocblas_int i) const
    {
        const T* Vb = V.data() + size_t(b) * k * n;
        return fn == svd_fn::gesvdj_notransv ? as_cd(Vb[r + size_t(i) * n])
                                             : conj(as_cd(Vb[i + size_t(r) * k]));
    }
};

struct hip_ptr_array
{
    void* p = nullptr;
    ~hip_ptr_array()
    {
        if(p)
            (void)hipFree(p);
    }
};

/* Runs fn on bc column-major m-by-n matrices stored back to back in hA, with vector options
   lv and rv and every leading dimension pad rows longer than needed. The rocblas status goes
   to r.status; padding is filled with a sentinel and checked into r.pad_ok. */
template <typename T>
void run_svd(svd_result<T>& r,
             svd_fn fn,
             svd_mode mode,
             rocblas_int m,
             rocblas_int n,
             rocblas_int bc,
             const vector<T>& hA,
             rocblas_svect lv = rocblas_svect_singular,
             rocblas_svect rv = rocblas_svect_singular,
             rocblas_int pad = 0)
{
    using S = real_of<T>;
    const rocblas_int k = std::min(m, n);
    const bool notransv = fn == svd_fn::gesvdj_notransv;
    const rocblas_int ucols = lv == rocblas_svect_all ? m : k;
    const rocblas_int vk = rv == rocblas_svect_all ? n : k; // V^H rows, or notransv V columns
    const rocblas_int lda = std::max(m, 1) + pad, ldu = std::max(m, 1) + pad;
    const rocblas_int ldv = std::max(notransv ? n : vk, 1) + pad;
    const rocblas_stride stA = rocblas_stride(lda) * n, stS = std::max(k, 1);
    const rocblas_stride stU = rocblas_stride(ldu) * ucols,
                         stV = rocblas_stride(ldv) * (notransv ? vk : n);
    const rocblas_int nb = std::max(bc, 1);
    const T sentinel = from_cd<T>(cd(7, -7));
    auto is_sentinel = [&](const T& x) { return as_cd(x) == as_cd(sentinel); };

    r = svd_result<T>{m, n, k, fn, lv != rocblas_svect_none, rv != rocblas_svect_none};
    rocblas_local_handle handle;
    device_strided_batch_vector<T> dA(std::max<rocblas_stride>(stA, 1), 1,
                                      std::max<rocblas_stride>(stA, 1), nb);
    device_strided_batch_vector<S> dS(stS, 1, stS, nb);
    device_strided_batch_vector<T> dU(std::max<rocblas_stride>(stU, 1), 1,
                                      std::max<rocblas_stride>(stU, 1), nb);
    device_strided_batch_vector<T> dV(std::max<rocblas_stride>(stV, 1), 1,
                                      std::max<rocblas_stride>(stV, 1), nb);
    device_strided_batch_vector<S> dres(1, 1, 1, nb);
    device_strided_batch_vector<rocblas_int> dsweeps(1, 1, 1, nb);
    device_strided_batch_vector<rocblas_int> dinfo(1, 1, 1, nb);
    CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dS.memcheck());
    CHECK_HIP_ERROR(dU.memcheck());
    CHECK_HIP_ERROR(dV.memcheck());
    CHECK_HIP_ERROR(dres.memcheck());
    CHECK_HIP_ERROR(dsweeps.memcheck());
    CHECK_HIP_ERROR(dinfo.memcheck());
    vector<T> hApad(size_t(std::max<rocblas_stride>(stA, 1)) * nb, sentinel);
    for(rocblas_int b = 0; b < bc; b++)
        for(rocblas_int j = 0; j < n; j++)
            for(rocblas_int i = 0; i < m; i++)
                hApad[b * stA + i + size_t(j) * lda] = hA[(size_t(b) * n + j) * m + i];
    vector<T> hU(size_t(std::max<rocblas_stride>(stU, 1)) * nb, sentinel);
    vector<T> hV(size_t(std::max<rocblas_stride>(stV, 1)) * nb, sentinel);
    CHECK_HIP_ERROR(
        hipMemcpy(dA.data(), hApad.data(), sizeof(T) * hApad.size(), hipMemcpyHostToDevice));
    CHECK_HIP_ERROR(hipMemcpy(dU.data(), hU.data(), sizeof(T) * hU.size(), hipMemcpyHostToDevice));
    CHECK_HIP_ERROR(hipMemcpy(dV.data(), hV.data(), sizeof(T) * hV.size(), hipMemcpyHostToDevice));

    hip_ptr_array dAarr;
    if(mode == svd_mode::batched)
    {
        vector<T*> ptrs(nb);
        for(rocblas_int b = 0; b < nb; b++)
            ptrs[b] = dA.data() + b * stA;
        CHECK_HIP_ERROR(hipMalloc(&dAarr.p, sizeof(T*) * nb));
        CHECK_HIP_ERROR(hipMemcpy(dAarr.p, ptrs.data(), sizeof(T*) * nb, hipMemcpyHostToDevice));
    }

    auto call = [&](rocblas_int b0, rocblas_int count) {
        const bool strided = mode == svd_mode::strided;
        T* A = dA.data() + b0 * stA;
        S* Sp = dS.data() + b0 * stS;
        T* U = dU.data() + b0 * stU;
        T* V = dV.data() + b0 * stV;
        S* res = dres.data() + b0;
        rocblas_int* sw = dsweeps.data() + b0;
        rocblas_int* inf = dinfo.data() + b0;
        if(mode == svd_mode::batched)
        {
            T* const* Aarr = static_cast<T* const*>(dAarr.p);
            if(fn == svd_fn::gesdd)
                return rocsolver_gesdd(true, handle, lv, rv, m, n, Aarr, lda, stA, Sp, stS, U, ldu,
                                       stU, V, ldv, stV, inf, count);
            return rocsolver_gesvdj(true, handle, lv, rv, m, n, Aarr, lda, stA, S(0), res, 100, sw,
                                    Sp, stS, U, ldu, stU, V, ldv, stV, inf, count);
        }
        if(fn == svd_fn::gesdd)
            return rocsolver_gesdd(strided, handle, lv, rv, m, n, A, lda, stA, Sp, stS, U, ldu, stU,
                                   V, ldv, stV, inf, count);
        if(notransv)
            return rocsolver_gesvdj_notransv(strided, handle, lv, rv, m, n, A, lda, stA, S(0), res,
                                             100, sw, Sp, stS, U, ldu, stU, V, ldv, stV, inf, count);
        return rocsolver_gesvdj(strided, handle, lv, rv, m, n, A, lda, stA, S(0), res, 100, sw, Sp,
                                stS, U, ldu, stU, V, ldv, stV, inf, count);
    };

    rocblas_status st = rocblas_status_success;
    if(mode == svd_mode::normal)
        for(rocblas_int b = 0; b < bc && st == rocblas_status_success; b++)
            st = call(b, 1);
    else
        st = call(0, bc);
    if(st != rocblas_status_success)
    {
        r.status = st;
        return;
    }

    r.S.resize(size_t(k) * bc);
    r.U.resize(size_t(m) * k * bc);
    r.V.resize(size_t(k) * n * bc);
    r.residual.resize(bc);
    r.info.resize(bc);
    CHECK_HIP_ERROR(
        hipMemcpy(hApad.data(), dA.data(), sizeof(T) * hApad.size(), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(hU.data(), dU.data(), sizeof(T) * hU.size(), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(hV.data(), dV.data(), sizeof(T) * hV.size(), hipMemcpyDeviceToHost));
    for(rocblas_int b = 0; b < bc; b++)
    {
        CHECK_HIP_ERROR(hipMemcpy(r.S.data() + size_t(b) * k, dS.data() + b * stS, sizeof(S) * k,
                                  hipMemcpyDeviceToHost));
        for(rocblas_int j = 0; j < n; j++)
            for(rocblas_int i = m; i < lda; i++)
                r.pad_ok &= is_sentinel(hApad[b * stA + i + size_t(j) * lda]);
        for(rocblas_int c = 0; c < ucols; c++)
            for(rocblas_int p = 0; p < ldu; p++)
            {
                const T x = hU[b * stU + p + size_t(c) * ldu];
                if(p >= m)
                    r.pad_ok &= is_sentinel(x);
                else if(c < k)
                    r.U[size_t(b) * m * k + p + size_t(c) * m] = x;
            }
        // V: n-by-vk with ldv (notransv), else V^H: vk-by-n with ldv
        const rocblas_int vrows = notransv ? n : vk, vcols = notransv ? vk : n;
        for(rocblas_int c = 0; c < vcols; c++)
            for(rocblas_int p = 0; p < ldv; p++)
            {
                const T x = hV[b * stV + p + size_t(c) * ldv];
                if(p >= vrows)
                    r.pad_ok &= is_sentinel(x);
                else if(notransv ? c < k : p < k)
                    r.V[size_t(b) * k * n + (notransv ? p + size_t(c) * n : p + size_t(c) * k)] = x;
            }
    }
    CHECK_HIP_ERROR(hipMemcpy(r.residual.data(), dres.data(), sizeof(S) * bc, hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(
        hipMemcpy(r.info.data(), dinfo.data(), sizeof(rocblas_int) * bc, hipMemcpyDeviceToHost));
    r.status = st;
}

/* Random m-by-k matrix with orthonormal columns (modified Gram-Schmidt, twice). */
template <typename T>
vector<cd> random_orthonormal(rocblas_int m, rocblas_int k, mt19937& gen)
{
    normal_distribution<double> nd;
    vector<cd> Q(size_t(m) * k);
    for(auto& q : Q)
        q = rocblas_is_complex<T> ? cd(nd(gen), nd(gen)) : cd(nd(gen), 0);
    for(rocblas_int j = 0; j < k; j++)
        for(int pass = 0; pass < 2; pass++)
        {
            for(rocblas_int p = 0; p < j; p++)
            {
                cd d = 0;
                for(rocblas_int i = 0; i < m; i++)
                    d += conj(Q[i + p * m]) * Q[i + j * m];
                for(rocblas_int i = 0; i < m; i++)
                    Q[i + j * m] -= d * Q[i + p * m];
            }
            double nrm = 0;
            for(rocblas_int i = 0; i < m; i++)
                nrm += norm(Q[i + j * m]);
            for(rocblas_int i = 0; i < m; i++)
                Q[i + j * m] /= sqrt(nrm);
        }
    return Q;
}

/* Appends to hA the m-by-n matrix scale * Q diag(sigma) W^H, Q and W random orthonormal.
   sigma has min(m, n) entries; the product is formed in double before scaling. */
template <typename T>
void append_svd_matrix(vector<T>& hA,
                       rocblas_int m,
                       rocblas_int n,
                       const vector<double>& sigma,
                       double scale,
                       mt19937& gen)
{
    const rocblas_int k = std::min(m, n);
    auto Q = random_orthonormal<T>(m, k, gen);
    auto W = random_orthonormal<T>(n, k, gen);
    for(rocblas_int j = 0; j < n; j++)
        for(rocblas_int i = 0; i < m; i++)
        {
            cd a = 0;
            for(rocblas_int p = 0; p < k; p++)
                a += Q[i + p * m] * sigma[p] * conj(W[j + p * n]);
            hA.push_back(from_cd<T>(a * scale));
        }
}

/* max that keeps a NaN, so a NaN error fails the EXPECT_LE it reaches; std::max drops it. */
double nan_max(double acc, double x)
{
    return std::isnan(acc) || x <= acc ? acc : x;
}

/* Checks batch b of r against its input A (in hA): info, S descending, S against sigma_exact
   (if given) to relative tolerance tol, and, with vectors, orthonormality, u_i^H A v_i = s_i and
   ||A - U S V^H|| <= rec_tol * s_max. */
template <typename T>
void check_svd(const svd_result<T>& r,
               rocblas_int b,
               const vector<T>& hA,
               const vector<double>& sigma_exact,
               double tol,
               double rec_tol)
{
    using S = real_of<T>;
    const rocblas_int m = r.m, n = r.n, k = r.k;
    const T* A = hA.data() + size_t(b) * m * n;
    const S* Sb = r.S.data() + size_t(b) * k;
    SCOPED_TRACE(testing::Message() << "batch " << b);

    EXPECT_EQ(r.info[b], 0);
    for(rocblas_int i = 0; i < k; i++)
    {
        EXPECT_TRUE(std::isfinite(Sb[i]) && Sb[i] >= 0) << "s_" << i << " = " << Sb[i];
        if(i + 1 < k)
            EXPECT_GE(Sb[i], Sb[i + 1]) << "S not descending at " << i;
        if(!sigma_exact.empty())
            EXPECT_LE(std::abs(double(Sb[i]) - sigma_exact[i]), tol * sigma_exact[i])
                << "s_" << i << " = " << Sb[i] << ", expected " << sigma_exact[i];
    }
    const double smax = k > 0 ? double(Sb[0]) : 0;
    if(r.fn != svd_fn::gesdd && smax > 0)
    {
        // off(A^H A) itself overflows when eps * s_max^2 does
        const double res = r.residual[b];
        if(std::isinf(res))
            EXPECT_GT(tol * smax * smax, double(std::numeric_limits<S>::max()));
        else
            EXPECT_LE(res / smax / smax, tol) << "residual " << res;
    }
    if((!r.has_u && !r.has_v) || !(smax > 0) || !std::isfinite(smax))
        return;

    // everything in units of smax, so nothing over- or underflows in double
    double orth_u = 0, orth_v = 0, triplet = 0, rec = 0;
    for(rocblas_int i = 0; i < k; i++)
        for(rocblas_int j = 0; j < k; j++)
        {
            cd uu = 0, vv = 0;
            for(rocblas_int p = 0; r.has_u && p < m; p++)
                uu += conj(r.u(b, p, i)) * r.u(b, p, j);
            for(rocblas_int p = 0; r.has_v && p < n; p++)
                vv += conj(r.v(b, p, i)) * r.v(b, p, j);
            orth_u = nan_max(orth_u, r.has_u ? abs(uu - (i == j ? 1.0 : 0.0)) : 0.0);
            orth_v = nan_max(orth_v, r.has_v ? abs(vv - (i == j ? 1.0 : 0.0)) : 0.0);
        }
    EXPECT_LE(orth_u, tol) << "||U^H U - I||";
    EXPECT_LE(orth_v, tol) << "||V^H V - I||";
    if(!r.has_u || !r.has_v)
        return;
    for(rocblas_int i = 0; i < k; i++)
    {
        cd uav = 0;
        for(rocblas_int c = 0; c < n; c++)
            for(rocblas_int p = 0; p < m; p++)
                uav += conj(r.u(b, p, i)) * (as_cd(A[p + size_t(c) * m]) / smax) * r.v(b, c, i);
        triplet = nan_max(triplet, abs(uav - double(Sb[i]) / smax));
    }
    for(rocblas_int c = 0; c < n; c++)
        for(rocblas_int p = 0; p < m; p++)
        {
            cd a = as_cd(A[p + size_t(c) * m]) / smax;
            for(rocblas_int i = 0; i < k; i++)
                a -= r.u(b, p, i) * (double(Sb[i]) / smax) * conj(r.v(b, c, i));
            rec = nan_max(rec, abs(a));
        }
    // tighter than tol, so that swapping two singular values without their vectors is caught
    EXPECT_LE(triplet, tol / 4) << "max |u_i^H A v_i - s_i| / s_max";
    EXPECT_LE(rec, rec_tol) << "||A - U S V^H|| / s_max";
}

template <typename T>
double tolerance(rocblas_int m, rocblas_int n)
{
    return 64 * double(std::numeric_limits<real_of<T>>::epsilon()) * std::max(m, n);
}

const svd_fn all_fns[] = {svd_fn::gesvdj, svd_fn::gesvdj_notransv, svd_fn::gesdd};
const svd_mode all_modes[] = {svd_mode::normal, svd_mode::strided, svd_mode::batched};

/* Calls body(fn, mode) for every routine and batch mode that exists. */
template <typename F>
void for_each_variant(F body)
{
    for(svd_fn fn : all_fns)
        for(svd_mode md : all_modes)
        {
            if(fn == svd_fn::gesvdj_notransv && md == svd_mode::batched)
                continue;
            SCOPED_TRACE(testing::Message() << name(fn) << " " << name(md));
            body(fn, md);
        }
}

/* Extreme scales per precision: outside the range in which A^H A neither overflows nor falls
   below the Jacobi rotation floor. */
template <typename T>
vector<double> extreme_scales()
{
    if constexpr(std::is_same_v<real_of<T>, float>)
        return {1e-20, 1e20, 1e-30, 1e30};
    else
        return {1e-200, 1e200, 1e-300, 1e300};
}

/* diag(s, 2s), embedded in m-by-n. */
template <typename T>
void test_diag_pair()
{
    for(auto mn : {pair{2, 2}, pair{3, 2}, pair{2, 3}})
        for(double s : extreme_scales<T>())
        {
            const rocblas_int m = mn.first, n = mn.second;
            vector<T> hA(size_t(m) * n, T(0));
            hA[0] = T(s);
            hA[1 + m] = T(2 * s);
            for_each_variant([&](svd_fn fn, svd_mode md) {
                SCOPED_TRACE(testing::Message() << m << "x" << n << ", s = " << s);
                svd_result<T> r;
                run_svd(r, fn, md, m, n, 1, hA);
                ASSERT_EQ(r.status, rocblas_status_success);
                check_svd(r, 0, hA, {2 * s, s}, tolerance<T>(m, n), tolerance<T>(m, n));
            });
        }
}

/* One batch mixing well-scaled and extremely scaled well-conditioned matrices, so that each
   needs its own scale. Includes the 1e+-12 of PyTorch's test_svd_scaled_entries. The shapes
   cover the one-thread, one-workgroup and split-reduction scale kernels. */
template <typename T>
void test_mixed_scales()
{
    vector<double> scales = {1, 1e-12, 1e12};
    for(double s : extreme_scales<T>())
        scales.push_back(s);
    scales.push_back(1);
    const rocblas_int bc = rocblas_int(scales.size());

    for(auto mn : {pair{6, 4}, pair{4, 6}, pair{5, 5}, pair{24, 16}, pair{700, 40}, pair{40, 700}})
    {
        const rocblas_int m = mn.first, n = mn.second;
        const rocblas_int k = std::min(m, n);
        vector<double> sigma(k);
        for(rocblas_int i = 0; i < k; i++)
            sigma[i] = 2.0 - double(i) / k;
        mt19937 gen(42);
        vector<T> hA;
        for(double s : scales)
            append_svd_matrix(hA, m, n, sigma, s, gen);

        for_each_variant([&](svd_fn fn, svd_mode md) {
            SCOPED_TRACE(testing::Message() << m << "x" << n);
            svd_result<T> r;
            run_svd(r, fn, md, m, n, bc, hA);
            ASSERT_EQ(r.status, rocblas_status_success);
            for(rocblas_int b = 0; b < bc; b++)
            {
                SCOPED_TRACE(testing::Message() << "scale " << scales[b]);
                vector<double> exact(k);
                for(rocblas_int i = 0; i < k; i++)
                    exact[i] = sigma[i] * scales[b];
                check_svd(r, b, hA, exact, tolerance<T>(m, n), tolerance<T>(m, n));
            }
        });
    }
}

/* sigma = (1, t, 2t) with t^2 below eps, so A^H A cannot order t and 2t. Only order and
   consistency are checked; the small values themselves carry no correct digits. */
template <typename T>
void test_sort_below_floor()
{
    const double t = std::is_same_v<real_of<T>, float> ? 1e-4 : 1e-10;
    const rocblas_int bc = 64;
    for(auto mn : {pair{3, 3}, pair{5, 3}, pair{3, 5}, pair{40, 3}, pair{3, 40}, pair{3000, 3}})
    {
        const rocblas_int m = mn.first, n = mn.second;
        mt19937 gen(7);
        vector<T> hA;
        for(rocblas_int b = 0; b < bc; b++)
            append_svd_matrix(hA, m, n, {1, t, 2 * t}, 1, gen);

        for_each_variant([&](svd_fn fn, svd_mode md) {
            SCOPED_TRACE(testing::Message() << m << "x" << n);
            svd_result<T> r;
            run_svd(r, fn, md, m, n, bc, hA);
            ASSERT_EQ(r.status, rocblas_status_success);
            for(rocblas_int b = 0; b < bc; b++)
                check_svd(r, b, hA, {}, tolerance<T>(m, n), 8 * t);

            svd_result<T> rs;
            run_svd(rs, fn, md, m, n, bc, hA, rocblas_svect_none, rocblas_svect_none);
            ASSERT_EQ(rs.status, rocblas_status_success);
            for(rocblas_int b = 0; b < bc; b++)
                for(rocblas_int i = 0; i + 1 < 3; i++)
                    EXPECT_GE(rs.S[b * 3 + i], rs.S[b * 3 + i + 1]) << "no vectors, batch " << b;
        });
    }
}

/* Each pair of vector options, with every leading dimension padded: the sort permutes only the
   first k columns of a full U and rows of a full V^H, and nothing writes the padding. */
template <typename T>
void test_vector_options()
{
    const double t = std::is_same_v<real_of<T>, float> ? 1e-4 : 1e-10;
    const rocblas_int bc = 8;
    const rocblas_svect A = rocblas_svect_all, S = rocblas_svect_singular, N = rocblas_svect_none;
    for(auto mn : {pair{5, 3}, pair{3, 5}, pair{40, 3}, pair{3, 40}})
    {
        const rocblas_int m = mn.first, n = mn.second;
        mt19937 gen(11);
        vector<T> hA;
        for(rocblas_int b = 0; b < bc; b++)
            append_svd_matrix(hA, m, n, {1, t, 2 * t}, 1, gen);

        for(auto lr :
            {pair{A, A}, pair{A, N}, pair{N, A}, pair{S, A}, pair{A, S}, pair{S, N}, pair{N, S}})
            for_each_variant([&](svd_fn fn, svd_mode md) {
                SCOPED_TRACE(testing::Message()
                             << m << "x" << n << ", left " << lr.first << ", right " << lr.second);
                svd_result<T> r;
                run_svd(r, fn, md, m, n, bc, hA, lr.first, lr.second, 3);
                ASSERT_EQ(r.status, rocblas_status_success);
                EXPECT_TRUE(r.pad_ok) << "padding of A, U or V overwritten";
                for(rocblas_int b = 0; b < bc; b++)
                    check_svd(r, b, hA, {}, tolerance<T>(m, n), 8 * t);
            });
    }
}

/* Single rows and columns at extreme scale, the zero matrix, and empty problems. */
template <typename T>
void test_edge_cases()
{
    for(auto mn : {pair{1, 4}, pair{4, 1}, pair{1, 1}})
        for(double s : extreme_scales<T>())
        {
            const rocblas_int m = mn.first, n = mn.second;
            vector<T> hA(size_t(m) * n, T(s));
            for_each_variant([&](svd_fn fn, svd_mode md) {
                SCOPED_TRACE(testing::Message() << m << "x" << n << ", s = " << s);
                svd_result<T> r;
                run_svd(r, fn, md, m, n, 1, hA);
                ASSERT_EQ(r.status, rocblas_status_success);
                check_svd(r, 0, hA, {s * std::sqrt(double(m) * n)}, tolerance<T>(m, n),
                          tolerance<T>(m, n));
            });
        }

    for_each_variant([&](svd_fn fn, svd_mode md) {
        vector<T> zero(16, T(0));
        svd_result<T> r;
        run_svd(r, fn, md, 4, 4, 1, zero);
        ASSERT_EQ(r.status, rocblas_status_success);
        EXPECT_EQ(r.info[0], 0);
        for(auto s : r.S)
            EXPECT_EQ(s, 0);

        run_svd(r, fn, md, 0, 3, 2, vector<T>{});
        ASSERT_EQ(r.status, rocblas_status_success);
        run_svd(r, fn, md, 3, 3, 0, vector<T>{});
        ASSERT_EQ(r.status, rocblas_status_success);
    });
}

/* NaN and Inf entries, next to a finite matrix in the same batch: no crash or hang, and the
   finite matrix is unaffected. */
template <typename T>
void test_non_finite()
{
    using S = real_of<T>;
    for(auto mn : {pair{4, 3}, pair{600, 20}})
        for(S bad : {std::numeric_limits<S>::quiet_NaN(), std::numeric_limits<S>::infinity()})
        {
            const rocblas_int m = mn.first, n = mn.second;
            vector<double> sigma(n);
            for(rocblas_int i = 0; i < n; i++)
                sigma[i] = n - i;
            mt19937 gen(3);
            vector<T> hA;
            append_svd_matrix(hA, m, n, sigma, 1, gen);
            append_svd_matrix(hA, m, n, sigma, 1, gen);
            hA[m * n + 5] = T(bad);
            for_each_variant([&](svd_fn fn, svd_mode md) {
                if(md == svd_mode::normal)
                    return;
                SCOPED_TRACE(testing::Message() << m << "x" << n << ", bad entry " << bad);
                svd_result<T> r;
                run_svd(r, fn, md, m, n, 2, hA);
                ASSERT_EQ(r.status, rocblas_status_success);
                check_svd(r, 0, hA, sigma, tolerance<T>(m, n), tolerance<T>(m, n));
            });
        }
}
} // namespace

#define SVD_SCALE_SORT_TESTS(NAME, T)                            \
    TEST(checkin_lapack, GESVDJ_GESDD_diag_pair_extreme_##NAME)  \
    {                                                            \
        test_diag_pair<T>();                                     \
    }                                                            \
    TEST(checkin_lapack, GESVDJ_GESDD_mixed_scales_##NAME)       \
    {                                                            \
        test_mixed_scales<T>();                                  \
    }                                                            \
    TEST(checkin_lapack, GESVDJ_GESDD_sorted_below_floor_##NAME) \
    {                                                            \
        test_sort_below_floor<T>();                              \
    }                                                            \
    TEST(checkin_lapack, GESVDJ_GESDD_vector_options_##NAME)     \
    {                                                            \
        test_vector_options<T>();                                \
    }                                                            \
    TEST(checkin_lapack, GESVDJ_GESDD_edge_cases_##NAME)         \
    {                                                            \
        test_edge_cases<T>();                                    \
    }                                                            \
    TEST(checkin_lapack, GESVDJ_GESDD_non_finite_##NAME)         \
    {                                                            \
        test_non_finite<T>();                                    \
    }

SVD_SCALE_SORT_TESTS(float, float)
SVD_SCALE_SORT_TESTS(double, double)
SVD_SCALE_SORT_TESTS(float_complex, rocblas_float_complex)
SVD_SCALE_SORT_TESTS(double_complex, rocblas_double_complex)
