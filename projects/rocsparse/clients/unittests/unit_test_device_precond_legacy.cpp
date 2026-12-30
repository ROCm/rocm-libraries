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

// The mat_info based preconditioner entry points that the generic descriptor API does
// not use: the numerical tolerance and singular pivot of csrilu0 / csric0, the numeric
// boost of csrilu0 / bsrilu0 for the four value types, in both pointer modes and both
// index bases, and csric0 on Hermitian complex matrices whose Cholesky factor has
// complex row inner products. The tolerance and singular pivot cases use diagonally
// dominant matrices whose pivots sit away from the thresholds; the boost cases also put
// a pivot exactly on the boost tolerance; the Hermitian cases are built as L * L^H from
// a known factor; the zero pivot tests use small matrices with closed-form factors.

#include "unit_test_device_precond_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

using namespace precond_ut;

namespace
{
    // The boost value types of the numeric boost entry points: the standard ones
    // (tolerance and value of the precision of T) and the mixed ones (a double
    // tolerance with single precision values).
    enum class boost_api
    {
        standard,
        mixed
    };

    struct boost_request
    {
        bool      enable = false;
        double    tol    = 0.0;
        double    val    = 1.0;
        bool      device = false; // pointer mode of the boost parameters
        boost_api api    = boost_api::standard;
    };

    // The boost parameters in host and in device memory. The library keeps the pointers
    // it is given, so the object must outlive the factorization.
    template <typename T>
    struct boost_params
    {
        real_of<T>                tol_s;
        double                    tol_d;
        T                         val;
        device_vector<real_of<T>> dtol_s;
        device_vector<double>     dtol_d;
        device_vector<T>          dval;

        explicit boost_params(const boost_request& r)
            : tol_s(static_cast<real_of<T>>(r.tol))
            , tol_d(r.tol)
            , val(make_value<T>(r.val, 0.0))
            , dtol_s(std::vector<real_of<T>>{tol_s})
            , dtol_d(std::vector<double>{tol_d})
            , dval(std::vector<T>{val})
        {
        }

        template <bool BSR>
        rocsparse_status call(rocsparse_handle   handle,
                              rocsparse_mat_info info,
                              int                enable,
                              bool               device,
                              boost_api          api) const
        {
            const void* tol
                = device ? static_cast<const void*>(dtol_s.ptr) : static_cast<const void*>(&tol_s);
            const void* v
                = device ? static_cast<const void*>(dval.ptr) : static_cast<const void*>(&val);
            if(enable == 0)
                tol = v = nullptr;
            if(api == boost_api::mixed)
            {
                const void* tol_double = device ? static_cast<const void*>(dtol_d.ptr)
                                                : static_cast<const void*>(&tol_d);
                const auto  x          = static_cast<const T*>(v);
                if constexpr(std::is_same_v<T, float>)
                    return rocsparse_dscsrilu0_numeric_boost(
                        handle, info, enable, static_cast<const double*>(tol_double), x);
                else if constexpr(std::is_same_v<T, rocsparse_float_complex>)
                    return rocsparse_dccsrilu0_numeric_boost(
                        handle, info, enable, static_cast<const double*>(tol_double), x);
                else
                    return rocsparse_status_not_implemented;
            }
            const auto t = static_cast<const real_of<T>*>(tol);
            const auto x = static_cast<const T*>(v);
            if constexpr(BSR)
                return PRECOND_CALL(T, bsrilu0_numeric_boost, handle, info, enable, t, x);
            else
                return PRECOND_CALL(T, csrilu0_numeric_boost, handle, info, enable, t, x);
        }

        // Defines the boost the way `r` asks for: enabled in the pointer mode of the
        // request, or, when `r.tol` is not zero, enabled and then disabled again.
        template <bool BSR>
        rocsparse_status
            apply(rocsparse_handle handle, rocsparse_mat_info info, const boost_request& r) const
        {
            if(!r.enable)
            {
                if(r.tol == 0.0 || r.api != boost_api::standard)
                    return rocsparse_status_success;
                const auto status = call<BSR>(handle, info, 1, false, r.api);
                return (status != rocsparse_status_success)
                           ? status
                           : call<BSR>(handle, info, 0, false, r.api);
            }
            if(r.device)
            {
                const auto mode = rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_device);
                if(mode != rocsparse_status_success)
                    return mode;
            }
            const auto status = call<BSR>(handle, info, 1, r.device, r.api);
            // The pointer mode that counts is the one of the call that defined the boost;
            // the compute runs in host mode.
            if(r.device)
                (void)rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host);
            return status;
        }
    };

    // Index arrays of `ptr` / `ind` shifted for `base`.
    void upload_indices(const std::vector<int32_t>&   ptr,
                        const std::vector<int32_t>&   ind,
                        rocsparse_index_base          base,
                        device_vector<rocsparse_int>& drow,
                        device_vector<rocsparse_int>& dcol)
    {
        const rocsparse_int        shift = (base == rocsparse_index_base_one) ? 1 : 0;
        std::vector<rocsparse_int> hptr  = as_rocsparse_int(ptr);
        std::vector<rocsparse_int> hind  = as_rocsparse_int(ind);
        for(auto& v : hptr)
            v += shift;
        for(auto& v : hind)
            v += shift;
        upload(drow, hptr);
        upload(dcol, hind);
    }

    // ------------------------------------------------------------------
    // csrilu0 / csric0
    // ------------------------------------------------------------------
    template <Kind K, typename T>
    rocsparse_status csr_buffer_size(rocsparse_handle     handle,
                                     const csr_matrix<T>& a,
                                     rocsparse_mat_descr  descr,
                                     const T*             val,
                                     const rocsparse_int* row,
                                     const rocsparse_int* col,
                                     rocsparse_mat_info   info,
                                     size_t*              size)
    {
        if constexpr(K == Kind::ilu)
            return PRECOND_CALL(
                T, csrilu0_buffer_size, handle, a.n, a.nnz(), descr, val, row, col, info, size);
        else
            return PRECOND_CALL(
                T, csric0_buffer_size, handle, a.n, a.nnz(), descr, val, row, col, info, size);
    }

    template <Kind K, typename T>
    rocsparse_status csr_analysis(rocsparse_handle     handle,
                                  const csr_matrix<T>& a,
                                  rocsparse_mat_descr  descr,
                                  const T*             val,
                                  const rocsparse_int* row,
                                  const rocsparse_int* col,
                                  rocsparse_mat_info   info,
                                  void*                buffer)
    {
        const auto reuse = rocsparse_analysis_policy_reuse;
        const auto solve = rocsparse_solve_policy_auto;
        if constexpr(K == Kind::ilu)
            return PRECOND_CALL(T,
                                csrilu0_analysis,
                                handle,
                                a.n,
                                a.nnz(),
                                descr,
                                val,
                                row,
                                col,
                                info,
                                reuse,
                                solve,
                                buffer);
        else
            return PRECOND_CALL(T,
                                csric0_analysis,
                                handle,
                                a.n,
                                a.nnz(),
                                descr,
                                val,
                                row,
                                col,
                                info,
                                reuse,
                                solve,
                                buffer);
    }

    template <Kind K, typename T>
    rocsparse_status csr_compute(rocsparse_handle     handle,
                                 const csr_matrix<T>& a,
                                 rocsparse_mat_descr  descr,
                                 T*                   val,
                                 const rocsparse_int* row,
                                 const rocsparse_int* col,
                                 rocsparse_mat_info   info,
                                 void*                buffer)
    {
        const auto solve = rocsparse_solve_policy_auto;
        if constexpr(K == Kind::ilu)
            return PRECOND_CALL(
                T, csrilu0, handle, a.n, a.nnz(), descr, val, row, col, info, solve, buffer);
        else
            return PRECOND_CALL(
                T, csric0, handle, a.n, a.nnz(), descr, val, row, col, info, solve, buffer);
    }

    template <Kind K>
    rocsparse_status get_tolerance(rocsparse_handle handle, rocsparse_mat_info info, double* tol)
    {
        return (K == Kind::ilu) ? rocsparse_csrilu0_get_tolerance(handle, info, tol)
                                : rocsparse_csric0_get_tolerance(handle, info, tol);
    }

    template <Kind K>
    rocsparse_status set_tolerance(rocsparse_handle handle, rocsparse_mat_info info, double tol)
    {
        return (K == Kind::ilu) ? rocsparse_csrilu0_set_tolerance(handle, info, tol)
                                : rocsparse_csric0_set_tolerance(handle, info, tol);
    }

    template <Kind K>
    rocsparse_status
        singular_pivot(rocsparse_handle handle, rocsparse_mat_info info, rocsparse_int* position)
    {
        return (K == Kind::ilu) ? rocsparse_csrilu0_singular_pivot(handle, info, position)
                                : rocsparse_csric0_singular_pivot(handle, info, position);
    }

    template <Kind K>
    rocsparse_status
        zero_pivot(rocsparse_handle handle, rocsparse_mat_info info, rocsparse_int* position)
    {
        return (K == Kind::ilu) ? rocsparse_csrilu0_zero_pivot(handle, info, position)
                                : rocsparse_csric0_zero_pivot(handle, info, position);
    }

    template <Kind K>
    rocsparse_status clear(rocsparse_handle handle, rocsparse_mat_info info)
    {
        return (K == Kind::ilu) ? rocsparse_csrilu0_clear(handle, info)
                                : rocsparse_csric0_clear(handle, info);
    }

    template <typename T>
    struct csr_out
    {
        rocsparse_status compute_status = rocsparse_status_internal_error;
        std::vector<T>   values;
        rocsparse_int    singular_pivot    = -7;
        rocsparse_status zero_pivot_status = rocsparse_status_internal_error;
        rocsparse_int    zero_pivot        = -7;
        double           tolerance_back    = -1.0;
    };

    // Analysis and compute of `a` (kept zero based, the device copy is shifted for
    // `base`). `tolerance` < 0 keeps the default; it is set after the analysis, once the
    // data of the mat_info exists. The singular and zero pivots are read back in the
    // pointer mode selected by `device_position` and are expressed in `base`.
    template <Kind K, typename T>
    void run_csr(rocsparse_handle     handle,
                 const csr_matrix<T>& a,
                 rocsparse_index_base base,
                 double               tolerance,
                 const boost_request& boost,
                 bool                 device_position,
                 csr_out<T>&          out)
    {
        descr_info di;
        ASSERT_NE(di.info, nullptr);
        ASSERT_EQ(rocsparse_set_mat_index_base(di.descr, base), rocsparse_status_success);
        if(K == Kind::ic)
        {
            ASSERT_EQ(rocsparse_set_mat_fill_mode(di.descr, rocsparse_fill_mode_lower),
                      rocsparse_status_success);
        }
        device_vector<rocsparse_int> drow, dcol;
        upload_indices(a.ptr, a.ind, base, drow, dcol);
        device_vector<T> dval{a.val};
        ASSERT_TRUE(drow.ptr && dcol.ptr && dval.ptr);

        size_t size = 0;
        ASSERT_EQ((csr_buffer_size<K, T>(handle, a, di.descr, dval, drow, dcol, di.info, &size)),
                  rocsparse_status_success);
        device_vector<char> buffer{size ? size : size_t{1}};
        ASSERT_TRUE(buffer.ptr);
        ASSERT_EQ((csr_analysis<K, T>(handle, a, di.descr, dval, drow, dcol, di.info, buffer)),
                  rocsparse_status_success);
        if(tolerance >= 0.0)
        {
            ASSERT_EQ(set_tolerance<K>(handle, di.info, tolerance), rocsparse_status_success);
        }
        ASSERT_EQ(get_tolerance<K>(handle, di.info, &out.tolerance_back), rocsparse_status_success);

        const boost_params<T> params(boost);
        if constexpr(K == Kind::ilu)
        {
            ASSERT_EQ(params.template apply<false>(handle, di.info, boost),
                      rocsparse_status_success);
        }

        out.compute_status
            = csr_compute<K, T>(handle, a, di.descr, dval, drow, dcol, di.info, buffer);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        out.values = to_host(dval);

        out.singular_pivot = -7;
        out.zero_pivot     = -7;
        if(device_position)
        {
            device_vector<rocsparse_int> dpos{std::vector<rocsparse_int>{-7}};
            device_vector<rocsparse_int> dzero{std::vector<rocsparse_int>{-7}};
            ASSERT_TRUE(dpos.ptr && dzero.ptr);
            ASSERT_EQ(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_device),
                      rocsparse_status_success);
            const auto st         = singular_pivot<K>(handle, di.info, dpos.ptr);
            out.zero_pivot_status = zero_pivot<K>(handle, di.info, dzero.ptr);
            ASSERT_EQ(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host),
                      rocsparse_status_success);
            ASSERT_EQ(st, rocsparse_status_success);
            out.singular_pivot = to_host(dpos)[0];
            out.zero_pivot     = to_host(dzero)[0];
        }
        else
        {
            ASSERT_EQ(singular_pivot<K>(handle, di.info, &out.singular_pivot),
                      rocsparse_status_success);
            out.zero_pivot_status = zero_pivot<K>(handle, di.info, &out.zero_pivot);
        }
        ASSERT_EQ(clear<K>(handle, di.info), rocsparse_status_success);
    }

    // ------------------------------------------------------------------
    // bsrilu0
    // ------------------------------------------------------------------
    template <typename T>
    struct bsr_out
    {
        rocsparse_status compute_status = rocsparse_status_internal_error;
        std::vector<T>   values;
        rocsparse_status zero_pivot_status = rocsparse_status_internal_error;
        rocsparse_int    zero_pivot        = -7;
    };

    // The zero pivot is read back in the pointer mode selected by `device_position`.
    template <typename T>
    void run_bsrilu0(rocsparse_handle     handle,
                     const bsr_matrix<T>& bsr,
                     rocsparse_index_base base,
                     const boost_request& boost,
                     bsr_out<T>&          out,
                     bool                 device_position = false)
    {
        descr_info di;
        ASSERT_NE(di.info, nullptr);
        ASSERT_EQ(rocsparse_set_mat_index_base(di.descr, base), rocsparse_status_success);
        device_vector<rocsparse_int> drow, dcol;
        upload_indices(bsr.ptr, bsr.ind, base, drow, dcol);
        device_vector<T> dval{bsr.val};
        ASSERT_TRUE(drow.ptr && dcol.ptr && dval.ptr);

        const rocsparse_int mb = bsr.mb, nnzb = bsr.nnzb(), bd = bsr.block_dim;
        size_t              size = 0;
        ASSERT_EQ(PRECOND_CALL(T,
                               bsrilu0_buffer_size,
                               handle,
                               bsr.dir,
                               mb,
                               nnzb,
                               di.descr,
                               dval.ptr,
                               drow.ptr,
                               dcol.ptr,
                               bd,
                               di.info,
                               &size),
                  rocsparse_status_success);
        device_vector<char> buffer{size ? size : size_t{1}};
        ASSERT_TRUE(buffer.ptr);
        ASSERT_EQ(PRECOND_CALL(T,
                               bsrilu0_analysis,
                               handle,
                               bsr.dir,
                               mb,
                               nnzb,
                               di.descr,
                               dval.ptr,
                               drow.ptr,
                               dcol.ptr,
                               bd,
                               di.info,
                               rocsparse_analysis_policy_reuse,
                               rocsparse_solve_policy_auto,
                               buffer.ptr),
                  rocsparse_status_success);

        const boost_params<T> params(boost);
        ASSERT_EQ(params.template apply<true>(handle, di.info, boost), rocsparse_status_success);
        out.compute_status = PRECOND_CALL(T,
                                          bsrilu0,
                                          handle,
                                          bsr.dir,
                                          mb,
                                          nnzb,
                                          di.descr,
                                          dval.ptr,
                                          drow.ptr,
                                          dcol.ptr,
                                          bd,
                                          di.info,
                                          rocsparse_solve_policy_auto,
                                          buffer.ptr);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        out.values     = to_host(dval);
        out.zero_pivot = -7;
        if(device_position)
        {
            device_vector<rocsparse_int> dzero{std::vector<rocsparse_int>{-7}};
            ASSERT_TRUE(dzero.ptr);
            ASSERT_EQ(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_device),
                      rocsparse_status_success);
            out.zero_pivot_status = rocsparse_bsrilu0_zero_pivot(handle, di.info, dzero.ptr);
            ASSERT_EQ(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host),
                      rocsparse_status_success);
            out.zero_pivot = to_host(dzero)[0];
        }
        else
        {
            out.zero_pivot_status = rocsparse_bsrilu0_zero_pivot(handle, di.info, &out.zero_pivot);
        }
        ASSERT_EQ(rocsparse_bsrilu0_clear(handle, di.info), rocsparse_status_success);
    }

    // The factor of the block matrix `bsr` is the exact scalar ILU(0) of its expansion
    // (with the boost applied on the host).
    template <typename T>
    void expect_bsr_factor(const bsr_matrix<T>& bsr, const bsr_out<T>& out, const boost_request& b)
    {
        bsr_matrix<T> got = bsr;
        got.val           = out.values;
        expect_close(expand_bsr(got).val,
                     host_ilu0(expand_bsr(bsr), b.enable ? b.tol : -1.0, b.val));
    }
}

class PrecondLegacy : public HandleTest
{
};

template <typename KindTag>
class PrecondLegacyCsr : public KindFixture<KindTag>
{
};
TYPED_TEST_SUITE(PrecondLegacyCsr, IluIc);

// ---------------------------------------------------------------------------
// csrilu0 / csric0 tolerance and singular pivot
// ---------------------------------------------------------------------------

// The singular pivot is the first row whose pivot (|u_ii| for ILU(0), l_ii for IC(0)) is
// at most the tolerance, reported in the index base of the matrix (-1: none), and the
// factor is computed whether or not a pivot is flagged. The tolerances sit away from
// every pivot: one below all pivots, one between the smallest and the largest, one
// above all of them.
TYPED_TEST(PrecondLegacyCsr, tolerance_and_singular_pivot)
{
    constexpr Kind K        = TestFixture::K;
    const auto     handle   = this->handle;
    const auto     grid     = make_grid_matrix<double>(4, false);
    const auto     pivots   = pivots_of<K>(grid);
    const double   smallest = *std::min_element(pivots.begin(), pivots.end());
    const double   largest  = *std::max_element(pivots.begin(), pivots.end());
    ASSERT_LT(smallest, largest);
    const double middle = 0.5 * (smallest + largest);
    ASSERT_TRUE(clear_of_pivots(pivots, middle));
    ASSERT_GT(first_pivot_at_most(pivots, middle), 0);
    const std::vector<double> want
        = (K == Kind::ic) ? keep_lower_only(grid, host_ic0(grid)) : host_ilu0(grid);

    for(const auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for(const bool device_position : {false, true})
        {
            for(const double pivot_tol : {-1.0, 0.5 * smallest, middle, 2.0 * largest})
            {
                SCOPED_TRACE(::testing::Message()
                             << "tolerance " << pivot_tol << " device_position " << device_position
                             << " base " << static_cast<int>(base));
                csr_out<double> out;
                ASSERT_NO_FATAL_FAILURE((run_csr<K, double>(
                    handle, grid, base, pivot_tol, boost_request{}, device_position, out)));
                ASSERT_EQ(out.compute_status, rocsparse_status_success);
                if(pivot_tol >= 0.0)
                {
                    EXPECT_EQ(out.tolerance_back, pivot_tol);
                    const int64_t row = first_pivot_at_most(pivots, pivot_tol);
                    EXPECT_EQ(out.singular_pivot, position_in_base(row, base));
                }
                else
                {
                    EXPECT_GE(out.tolerance_back, 0.0); // the default
                }
                expect_close(K == Kind::ic ? keep_lower_only(grid, out.values) : out.values,
                             want,
                             tolerance<double>(max_row_length(grid)));
            }
        }
    }
}

TYPED_TEST(PrecondLegacyCsr, tolerance_argument_checks)
{
    constexpr Kind K      = TestFixture::K;
    const auto     handle = this->handle;
    descr_info     di;
    double         tol      = 0.0;
    rocsparse_int  position = 0;
    EXPECT_EQ(get_tolerance<K>(nullptr, di.info, &tol), rocsparse_status_invalid_handle);
    EXPECT_EQ(get_tolerance<K>(handle, nullptr, &tol), rocsparse_status_invalid_pointer);
    EXPECT_EQ(get_tolerance<K>(handle, di.info, nullptr), rocsparse_status_invalid_pointer);
    EXPECT_EQ(set_tolerance<K>(nullptr, di.info, 1.0), rocsparse_status_invalid_handle);
    EXPECT_EQ(set_tolerance<K>(handle, nullptr, 1.0), rocsparse_status_invalid_pointer);
    EXPECT_EQ(set_tolerance<K>(handle, di.info, 0.5), rocsparse_status_success);
    // A negative tolerance is rejected.
    EXPECT_EQ(set_tolerance<K>(handle, di.info, -1.0), rocsparse_status_invalid_value);
    // The rejected tolerance does not replace the stored one.
    EXPECT_EQ(get_tolerance<K>(handle, di.info, &tol), rocsparse_status_success);
    EXPECT_EQ(tol, 0.5);
    EXPECT_EQ(singular_pivot<K>(nullptr, di.info, &position), rocsparse_status_invalid_handle);
    EXPECT_EQ(singular_pivot<K>(handle, nullptr, &position), rocsparse_status_invalid_pointer);
    EXPECT_EQ(singular_pivot<K>(handle, di.info, nullptr), rocsparse_status_invalid_pointer);
    // Without an analysis there is no singular pivot.
    EXPECT_EQ(singular_pivot<K>(handle, di.info, &position), rocsparse_status_success);
    EXPECT_EQ(position, -1);
}

// IC(0) of a Hermitian positive definite matrix with every entry stored is its exact
// Cholesky factor, compared with L itself (issue #15943).
TEST_F(PrecondLegacy, csric0_exact_cholesky_factor)
{
    for_all_types([&](auto tag) {
        using T      = decltype(tag);
        const auto r = make_cholesky_reproducer<T>();
        for(const auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
        {
            csr_out<T> out;
            ASSERT_NO_FATAL_FAILURE(
                (run_csr<Kind::ic, T>(handle, r.a, base, -1.0, boost_request{}, false, out)));
            ASSERT_EQ(out.compute_status, rocsparse_status_success);
            EXPECT_EQ(out.singular_pivot, -1);
            expect_close(keep_lower_only(r.a, out.values), r.factor);
        }
    });
}

// ---------------------------------------------------------------------------
// csric0 on Hermitian complex matrices
// ---------------------------------------------------------------------------
namespace
{
    // Lower triangle of A = L * L^H (stored by rows) for a given lower triangular L
    // with a real positive diagonal: A is Hermitian positive definite and L is its
    // Cholesky factor. Every value is a small dyadic rational, so the factorization is
    // exact in every precision.
    template <typename T>
    csr_matrix<T> hermitian_from_factor(const std::vector<std::vector<std::complex<double>>>& l)
    {
        csr_matrix<T> a;
        a.n = static_cast<int32_t>(l.size());
        a.ptr.push_back(0);
        for(int32_t i = 0; i < a.n; ++i)
        {
            for(int32_t j = 0; j <= i; ++j)
            {
                std::complex<double> s = 0.0;
                for(int32_t k = 0; k <= j; ++k)
                    s += l[i][k] * std::conj(l[j][k]);
                a.ind.push_back(j);
                a.val.push_back(from_cd<T>(s));
            }
            a.ptr.push_back(static_cast<int32_t>(a.ind.size()));
        }
        return a;
    }

    template <typename T>
    std::vector<T> factor_values(const std::vector<std::vector<std::complex<double>>>& l)
    {
        std::vector<T> v;
        for(size_t i = 0; i < l.size(); ++i)
            for(size_t j = 0; j <= i; ++j)
                v.push_back(from_cd<T>(l[i][j]));
        return v;
    }

    // Before AISPARSE-903 was fixed, the csric0 kernels accumulated the inner product of
    // two rows of L as
    //   sum_k L(j,k) * conj(L(i,k))
    // where the Cholesky update of L(i,j) needs sum_k L(i,k) * conj(L(j,k)): the conjugate
    // sat on the wrong factor. The two agree whenever every product is real, which is the
    // case when the entries of each column of L share a phase.
    //
    // Same-phase factor (column 0 along 1 + i, column 1 along 1 + i, column 2 real):
    //   L = | 2                  |
    //       | 1+i   2            |
    //       | 2+2i  1+i   3      |
    //       | 3+3i  2+2i  1   2  |
    // The library's factor of A = L L^H must be L (the one host_ic0 computes), and L L^H
    // must reproduce A on the pattern. A kernel without any conjugate accumulates
    // L(1,0) * L(2,0) = (1+i)(2+2i) = 4i instead of (1+i)(2-2i) = 4 for L(2,1) and gets
    // L(2,1) = (6+2i - 4i) / 2 = 3 - i, L(2,2) = sqrt(19 - 8 - 10) = 1 instead of 1 + i, 3.
    std::vector<std::vector<std::complex<double>>> same_phase_factor()
    {
        using c = std::complex<double>;
        return {{c(2, 0)},
                {c(1, 1), c(2, 0)},
                {c(2, 2), c(1, 1), c(3, 0)},
                {c(3, 3), c(2, 2), c(1, 0), c(2, 0)}};
    }

    // General factor: L(2,0) * conj(L(1,0)) = (1-i)(1-i) = -2i is not real.
    //   L = | 2              |
    //       | 1+i   2        |
    //       | 1-i   1+2i  3  |
    // Cholesky: L(2,1) = (A(2,1) - L(2,0) conj(L(1,0))) / L(1,1) = (2+2i + 2i) / 2 = 1 + 2i,
    // L(2,2) = sqrt(16 - 2 - 5) = 3. The mirrored sum of AISPARSE-903 (now fixed) gave
    // L(2,1) = (2+2i - 2i) / 2 = 1 and L(2,2) = sqrt(16 - 2 - 1) = sqrt(13).
    std::vector<std::vector<std::complex<double>>> general_phase_factor()
    {
        using c = std::complex<double>;
        return {{c(2, 0)}, {c(1, 1), c(2, 0)}, {c(1, -1), c(1, 2), c(3, 0)}};
    }
}

// Hermitian positive definite complex input whose Cholesky factor has complex entries
// but real row inner products (same-phase columns, see same_phase_factor): the factor
// is the exact Cholesky factor and reproduces A.
TEST_F(PrecondLegacy, csric0_hermitian_same_phase_columns)
{
    for(const auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for_all_types([&](auto tag) {
            using T = decltype(tag);
            if constexpr(is_cplx<T>)
            {
                SCOPED_TRACE(::testing::Message() << "base " << static_cast<int>(base));
                const auto a    = hermitian_from_factor<T>(same_phase_factor());
                const auto want = factor_values<T>(same_phase_factor());
                csr_out<T> out;
                ASSERT_NO_FATAL_FAILURE(
                    (run_csr<Kind::ic, T>(handle, a, base, -1.0, boost_request{}, false, out)));
                ASSERT_EQ(out.compute_status, rocsparse_status_success);
                EXPECT_EQ(out.singular_pivot, -1);
                ASSERT_NO_FATAL_FAILURE(expect_close(out.values, want, tolerance<T>()));
                expect_close(out.values, host_ic0(a), tolerance<T>());
                expect_small_residual(ic_pattern_residual(a, out.values), a);
            }
        });
    }
}

// Hermitian positive definite complex input with a non-real inner product (see
// general_phase_factor). The factor must be the Cholesky factor of A and reproduce A on
// the pattern. The mirrored recurrence of AISPARSE-903 (now fixed) gave a different lower
// triangle, L(2,1) = 1 and L(2,2) = sqrt(13) instead of 1 + 2i and 3, which reproduces
// neither A, conj(A) nor A^T.
TEST_F(PrecondLegacy, csric0_hermitian_general_phase)
{
    for_all_types([&](auto tag) {
        using T = decltype(tag);
        if constexpr(is_cplx<T>)
        {
            const auto a    = hermitian_from_factor<T>(general_phase_factor());
            const auto want = factor_values<T>(general_phase_factor());
            csr_out<T> out;
            ASSERT_NO_FATAL_FAILURE((run_csr<Kind::ic, T>(
                handle, a, rocsparse_index_base_zero, -1.0, boost_request{}, false, out)));
            ASSERT_EQ(out.compute_status, rocsparse_status_success);
            EXPECT_EQ(out.singular_pivot, -1);
            ASSERT_NO_FATAL_FAILURE(expect_close(out.values, want, tolerance<T>()));
            expect_small_residual(ic_pattern_residual(a, out.values), a);
        }
    });
}

// ---------------------------------------------------------------------------
// csrilu0 numeric boost
// ---------------------------------------------------------------------------
TEST_F(PrecondLegacy, csrilu0_numeric_boost_types_and_pointer_modes)
{
    for_all_types([&](auto tag) {
        using T               = decltype(tag);
        const auto   grid     = make_grid_matrix<T>(4, true);
        const auto   pivots   = pivots_of<Kind::ilu>(grid);
        const double smallest = *std::min_element(pivots.begin(), pivots.end());
        const double largest  = *std::max_element(pivots.begin(), pivots.end());
        ASSERT_LT(smallest, largest);
        // Every pivot is at most 2 * largest (boosted to 7); only the first pivots of the
        // sweep are at most the middle value, later pivots follow from the boosted rows.
        const double                     middle   = 0.5 * (smallest + largest);
        const std::vector<boost_request> requests = {
            // enabled with a tolerance that catches every pivot
            {true, 2.0 * largest, 7.0, false, boost_api::standard},
            {true, 2.0 * largest, 7.0, true, boost_api::standard},
            // a tolerance in the middle of the pivot range
            {true, middle, 7.0, false, boost_api::standard},
            {true, middle, 7.0, true, boost_api::standard},
            // a tolerance below every pivot: nothing is replaced
            {true, 0.5 * smallest, 7.0, false, boost_api::standard},
            // disabled again after having been enabled
            {false, 2.0 * largest, 7.0, false, boost_api::standard},
        };
        for(const auto& req : requests)
        {
            SCOPED_TRACE(::testing::Message() << "enable " << req.enable << " tol " << req.tol
                                              << " device " << req.device);
            csr_out<T> out;
            ASSERT_NO_FATAL_FAILURE((run_csr<Kind::ilu, T>(
                handle, grid, rocsparse_index_base_zero, -1.0, req, false, out)));
            ASSERT_EQ(out.compute_status, rocsparse_status_success);
            EXPECT_EQ(out.singular_pivot, -1);
            expect_close(out.values,
                         host_ilu0(grid, req.enable ? req.tol : -1.0, req.val),
                         tolerance<T>(max_row_length(grid)));
        }
        // Mixed precision entry points: a double tolerance with single precision values.
        if constexpr(is_single_precision<T>)
        {
            for(const bool device : {false, true})
            {
                csr_out<T>          out;
                const boost_request req{true, 2.0 * largest, 7.0, device, boost_api::mixed};
                ASSERT_NO_FATAL_FAILURE((run_csr<Kind::ilu, T>(
                    handle, grid, rocsparse_index_base_zero, -1.0, req, false, out)));
                ASSERT_EQ(out.compute_status, rocsparse_status_success);
                EXPECT_EQ(out.singular_pivot, -1);
                expect_close(out.values,
                             host_ilu0(grid, req.tol, req.val),
                             tolerance<T>(max_row_length(grid)));
            }
        }
    });
}

// The boost replaces a pivot whose magnitude is at most the tolerance (|u_ii| <= tol, the
// rule host_ilu0 applies), so a pivot exactly equal to the tolerance is replaced. The
// pivots that are compared with the tolerance are exact in every precision (0.5 in (a),
// 1 - (1/2) * 1 in (b); |0.5 + 0i| is exactly 0.5 for the complex types), so the
// comparison sits on the boundary; the rest of the factor (not all of it representable,
// e.g. l(2,1) = 4/11 in (a) once boosted) is checked with the usual relative tolerance:
//   (a) | 0.5  1  0 |   the first pivot is a(0,0) = 0.5 = tol: boosted to 4, then
//       | 1    3  1 |   l(1,0) = 1/4, u(1,1) = 3 - 1/4 = 2.75 (kept at 0.5: l(1,0) = 2,
//       | 0    1  3 |   u(1,1) = 1, l(2,1) = 1, u(2,2) = 2);
//   (b) | 2  1  0 |     u(1,1) = 1 - (1/2) * 1 = 0.5 = tol after the elimination of row 1:
//       | 1  1  1 |     boosted to 4, then l(2,1) = 1/4, u(2,2) = 3 - 1/4 (kept at 0.5:
//       | 0  1  3 |     l(2,1) = 2, u(2,2) = 1).
// A negative pivot (-0.5 in (a)) keeps its sign (-4).
TEST_F(PrecondLegacy, csrilu0_numeric_boost_pivot_equal_to_tolerance)
{
    struct case_t
    {
        std::vector<double> values; // dense 3x3 by rows, zeros are not stored
        size_t              boosted; // position of the boosted diagonal in the CSR values
    };
    const std::vector<case_t> cases = {
        {{0.5, 1, 0, 1, 3, 1, 0, 1, 3}, 0},
        {{-0.5, 1, 0, 1, 3, 1, 0, 1, 3}, 0},
        {{2, 1, 0, 1, 1, 1, 0, 1, 3}, 3},
    };
    for(const auto& c : cases)
    {
        for_all_types([&](auto tag) {
            using T = decltype(tag);
            SCOPED_TRACE(::testing::Message()
                         << "a(0,0) " << c.values[0] << " a(1,1) " << c.values[4]);
            csr_matrix<T> a;
            a.n = 3;
            a.ptr.push_back(0);
            for(int32_t i = 0; i < 3; ++i)
            {
                for(int32_t j = 0; j < 3; ++j)
                {
                    if(c.values[static_cast<size_t>(i) * 3 + j] != 0.0)
                    {
                        a.ind.push_back(j);
                        a.val.push_back(make_value<T>(c.values[static_cast<size_t>(i) * 3 + j]));
                    }
                }
                a.ptr.push_back(static_cast<int32_t>(a.ind.size()));
            }
            for(const bool device : {false, true})
            {
                SCOPED_TRACE(::testing::Message() << "device " << device);
                const boost_request req{true, 0.5, 4.0, device, boost_api::standard};
                csr_out<T>          out;
                ASSERT_NO_FATAL_FAILURE((run_csr<Kind::ilu, T>(
                    handle, a, rocsparse_index_base_zero, -1.0, req, false, out)));
                ASSERT_EQ(out.compute_status, rocsparse_status_success);
                const double sign = (c.values[0] < 0.0 && c.boosted == 0) ? -1.0 : 1.0;
                EXPECT_EQ(to_cd(out.values[c.boosted]), std::complex<double>(4.0 * sign, 0.0));
                expect_close(out.values, host_ilu0(a, req.tol, req.val), tolerance<T>());
            }
            // The mixed precision entry point passes the tolerance as a double.
            if constexpr(is_single_precision<T>)
            {
                const boost_request req{true, 0.5, 4.0, false, boost_api::mixed};
                csr_out<T>          out;
                ASSERT_NO_FATAL_FAILURE((run_csr<Kind::ilu, T>(
                    handle, a, rocsparse_index_base_zero, -1.0, req, false, out)));
                ASSERT_EQ(out.compute_status, rocsparse_status_success);
                expect_close(out.values, host_ilu0(a, req.tol, req.val), tolerance<T>());
            }
        });
    }
}

// One dense 3x3 block (a single block row) whose first pivot is `pivot0`, the rest of
// the block being well conditioned. Without the boost an exactly zero first pivot is
// reported as a zero pivot at the block row (in the index base of the matrix); with a
// boost tolerance of `tol` (boost value 2) the pivots that are at most `tol` in magnitude
// (here only the first, of either sign) are replaced by 2 with their sign and the
// factor matches the host reference, with no zero pivot reported. The pivots +-0.5 with
// the tolerance 0.5 sit exactly on the boundary of the rule (|pivot| <= tol), and are
// boosted: with the pivot kept, l(1,0) = 1 / 0.5 = 2 instead of 1 / 2 and the rest of
// the block follows.
TEST_F(PrecondLegacy, bsrilu0_numeric_boost_first_pivot)
{
    struct case_t
    {
        double pivot0;
        bool   boost;
        double tol;
    };
    const case_t cases[] = {{0.0, false, 1.0e-2},
                            {0.0, true, 1.0e-2},
                            {1.0e-3, true, 1.0e-2},
                            {-1.0e-3, true, 1.0e-2},
                            {0.5, true, 0.5},
                            {-0.5, true, 0.5},
                            {0.75, true, 0.5}};
    for(const auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for_all_types([&](auto tag) {
            using T = decltype(tag);
            for(const auto& [pivot0, boost, tol] : cases)
            {
                SCOPED_TRACE(::testing::Message()
                             << "pivot0 " << pivot0 << " boost " << boost << " tol " << tol);
                bsr_matrix<T> bsr;
                bsr.mb        = 1;
                bsr.block_dim = 3;
                bsr.dir       = rocsparse_direction_row;
                bsr.ptr       = {0, 1};
                bsr.ind       = {0};
                for(const double x : {pivot0, 1.0, 0.5, 1.0, 4.0, 1.0, 0.5, 1.0, 5.0})
                    bsr.val.push_back(make_value<T>(x));
                const boost_request req{boost, tol, 2.0};
                bsr_out<T>          out;
                ASSERT_NO_FATAL_FAILURE(run_bsrilu0<T>(handle, bsr, base, req, out));
                ASSERT_EQ(out.compute_status, rocsparse_status_success);
                if(!boost && pivot0 == 0.0)
                {
                    EXPECT_EQ(out.zero_pivot_status, rocsparse_status_zero_pivot);
                    EXPECT_EQ(out.zero_pivot, base == rocsparse_index_base_one ? 1 : 0);
                    continue;
                }
                EXPECT_EQ(out.zero_pivot_status, rocsparse_status_success);
                EXPECT_EQ(out.zero_pivot, -1);
                // The boosted pivot (block (0,0), entry (0,0)) is exactly +-2; a pivot above
                // the tolerance is kept.
                if(boost && std::abs(pivot0) <= tol)
                {
                    const double sign = (pivot0 < 0.0) ? -1.0 : 1.0;
                    EXPECT_EQ(to_cd(out.values[0]), std::complex<double>(2.0 * sign, 0.0));
                }
                else
                {
                    EXPECT_EQ(to_cd(out.values[0]), std::complex<double>(pivot0, 0.0));
                }
                expect_bsr_factor(bsr, out, req);
            }
        });
    }
}

// A diagonal that is exactly zero after the optional numeric boost is a numerical zero
// pivot, whatever its value before the boost. The 2x2 matrix [[a00, 0], [0, 2]] (full
// pattern, so ILU(0) is the exact LU) has the pivot u00 = a00, boosted to |boost_val| *
// phase(a00) when |a00| <= tol; u11 = 2 is never boosted. Boosting to 0, boosting a
// nonzero pivot to 0, and a negative tolerance (no boost) all leave u00 = 0, reported at
// row 0 in the index base of the matrix, as the zero pivot and as the singular pivot (the
// boost only suppresses near-singular pivots); boosting to 5 repairs it. The mixed
// precision setters exist for the single precision types only. The binary-search kernel
// is covered in unit_test_device_precond_kernels.cpp.
TEST_F(PrecondLegacy, csrilu0_numeric_boost_to_zero_keeps_zero_pivot)
{
    struct boost_case
    {
        const char*   name;
        double        a00;
        boost_request req;
        double        u00;
        bool          zero_pivot;
    };
    const std::vector<boost_case> cases = {
        {"boost off", 0.0, boost_request{}, 0.0, true},
        {"boost to 0", 0.0, {true, 1.0, 0.0, false, boost_api::standard}, 0.0, true},
        {"boost to 0, device scalars", 0.0, {true, 1.0, 0.0, true, boost_api::standard}, 0.0, true},
        {"nonzero pivot boosted to 0",
         0.5,
         {true, 1.0, 0.0, false, boost_api::standard},
         0.0,
         true},
        {"negative tolerance", 0.0, {true, -1.0, 5.0, false, boost_api::standard}, 0.0, true},
        {"boost to 0, mixed setter", 0.0, {true, 1.0, 0.0, false, boost_api::mixed}, 0.0, true},
        {"boost to 5", 0.0, {true, 1.0, 5.0, false, boost_api::standard}, 5.0, false},
    };
    for(const auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for(const bool device_position : {false, true})
        {
            for_all_types([&](auto tag) {
                using T = decltype(tag);
                for(const auto& c : cases)
                {
                    if(c.req.api == boost_api::mixed && !is_single_precision<T>)
                        continue;
                    SCOPED_TRACE(::testing::Message()
                                 << c.name << " device_position " << device_position << " base "
                                 << static_cast<int>(base));
                    csr_matrix<T> a;
                    a.n   = 2;
                    a.ptr = {0, 2, 4};
                    a.ind = {0, 1, 0, 1};
                    for(const double x : {c.a00, 0.0, 0.0, 2.0})
                        a.val.push_back(make_value<T>(x));
                    csr_out<T> out;
                    run_csr<Kind::ilu, T>(handle, a, base, -1.0, c.req, device_position, out);
                    ASSERT_EQ(out.compute_status, rocsparse_status_success);
                    // The pivot is assigned, not computed, so it is compared exactly.
                    EXPECT_EQ(to_cd(out.values[0]), std::complex<double>(c.u00, 0.0));
                    EXPECT_EQ(to_cd(out.values[1]), std::complex<double>(0.0, 0.0));
                    if(c.zero_pivot)
                    {
                        EXPECT_EQ(out.zero_pivot_status, rocsparse_status_zero_pivot);
                        EXPECT_EQ(out.zero_pivot, position_in_base(0, base));
                        EXPECT_EQ(out.singular_pivot, position_in_base(0, base));
                    }
                    else
                    {
                        EXPECT_EQ(out.zero_pivot_status, rocsparse_status_success);
                        EXPECT_EQ(out.zero_pivot, -1);
                        EXPECT_EQ(out.singular_pivot, -1);
                        expect_close(out.values,
                                     host_ilu0(a, c.req.tol, c.req.val),
                                     tolerance<T>(max_row_length(a)));
                    }
                }
            });
        }
    }
}

// For [[a,b],[c,d]], the second pivot before boosting is d - (c / u00) * b,
// where u00 already includes the first boost. All factors are exactly representable.
TEST_F(PrecondLegacy, csrilu0_numeric_boost_second_pivot)
{
    struct boost_case
    {
        const char*           name;
        std::array<double, 4> input;
        boost_request         req;
        std::array<double, 4> factor; // u00, u01, l10, u11
        int                   pivot;
    };
    const boost_case cases[] = {
        // Elimination cancels the second pivot exactly.
        {"cancellation", {2, 1, 2, 1}, {true, 0.0, 0.0}, {2, 1, 1, 0}, 1},
        // The computed pivot is at the inclusive threshold, but the input diagonal is above it.
        {"at tolerance", {2, 1, 1, 1}, {true, 0.5, 0.0}, {2, 1, 0.5, 0}, 1},
        // Boosting 1 to 0.5 makes the second pivot -1, boosted to -0.5 with its sign intact.
        {"boosted first pivot", {1, 1, 1, 1}, {true, 1.0, -0.5}, {0.5, 1, 2, -0.5}, -1},
    };
    for(const auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for_all_types([&](auto tag) {
            using T = decltype(tag);
            for(const auto& c : cases)
            {
                SCOPED_TRACE(::testing::Message() << c.name << " base " << static_cast<int>(base));
                csr_matrix<T> a;
                a.n   = 2;
                a.ptr = {0, 2, 4};
                a.ind = {0, 1, 0, 1};
                for(const double x : c.input)
                    a.val.push_back(make_value<T>(x));

                csr_out<T> out;
                run_csr<Kind::ilu, T>(handle, a, base, -1.0, c.req, false, out);
                ASSERT_EQ(out.compute_status, rocsparse_status_success);
                EXPECT_EQ(out.zero_pivot_status,
                          c.pivot < 0 ? rocsparse_status_success : rocsparse_status_zero_pivot);
                EXPECT_EQ(out.zero_pivot, position_in_base(c.pivot, base));
                EXPECT_EQ(out.singular_pivot, position_in_base(c.pivot, base));
                ASSERT_EQ(out.values.size(), c.factor.size());
                for(size_t i = 0; i < c.factor.size(); ++i)
                {
                    EXPECT_EQ(to_cd(out.values[i]), std::complex<double>(c.factor[i], 0.0))
                        << "entry " << i;
                }
            }
        });
    }
}

// The block version: two block rows of dimension bd, block (0,0) = I, the off-diagonal
// blocks zero, and block (1,1) = I except its last diagonal entry `d`. With the boost
// tolerance 0.5 only `d` can be boosted. Boosting d = 0 to 0, boosting d = 0.25 to 0,
// and a negative tolerance (no boost) all leave a zero pivot in block row 1, reported
// in the index base of the matrix; boosting d = 0 to 5 repairs it. bd = 2 is the matrix
// of the issue; the block dimensions reach every bsrilu0 kernel on wave64 devices. The
// zero check does not depend on the direction or on the pointer mode of the position,
// so each (block dimension, case) pair runs one of their four combinations, in turn,
// and every block dimension and every case still meets all four.
TEST_F(PrecondLegacy, bsrilu0_numeric_boost_to_zero_keeps_zero_pivot)
{
    struct boost_case
    {
        const char*   name;
        double        d;
        boost_request req;
        double        want_d;
        bool          zero_pivot;
    };
    const std::vector<boost_case> cases = {
        {"boost off", 0.0, boost_request{}, 0.0, true},
        {"boost to 0", 0.0, {true, 0.5, 0.0, false, boost_api::standard}, 0.0, true},
        {"boost to 0, device scalars", 0.0, {true, 0.5, 0.0, true, boost_api::standard}, 0.0, true},
        {"nonzero pivot boosted to 0",
         0.25,
         {true, 0.5, 0.0, false, boost_api::standard},
         0.0,
         true},
        {"negative tolerance", 0.0, {true, -1.0, 5.0, false, boost_api::standard}, 0.0, true},
        {"boost to 5", 0.0, {true, 0.5, 5.0, false, boost_api::standard}, 5.0, false},
    };
    struct mode
    {
        rocsparse_direction dir;
        bool                device_position;
    };
    const std::vector<mode>    modes      = {{rocsparse_direction_row, false},
                                     {rocsparse_direction_column, false},
                                     {rocsparse_direction_row, true},
                                     {rocsparse_direction_column, true}};
    const std::vector<int32_t> block_dims = {2, 9, 33, 65};
    for(const auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for_all_types([&](auto tag) {
            using T = decltype(tag);
            for(size_t b = 0; b < block_dims.size(); ++b)
            {
                for(size_t k = 0; k < cases.size(); ++k)
                {
                    const int32_t bd              = block_dims[b];
                    const auto&   c               = cases[k];
                    const auto    dir             = modes[(b + k) % modes.size()].dir;
                    const bool    device_position = modes[(b + k) % modes.size()].device_position;
                    SCOPED_TRACE(::testing::Message()
                                 << c.name << " block_dim " << bd << " dir "
                                 << static_cast<int>(dir) << " device_position " << device_position
                                 << " base " << static_cast<int>(base));
                    const size_t  bsz = static_cast<size_t>(bd) * bd;
                    const size_t  pos = 3 * bsz + static_cast<size_t>(bd - 1) * (bd + 1);
                    bsr_matrix<T> bsr;
                    bsr.mb        = 2;
                    bsr.block_dim = bd;
                    bsr.dir       = dir;
                    bsr.ptr       = {0, 2, 4};
                    bsr.ind       = {0, 1, 0, 1};
                    bsr.val.assign(4 * bsz, make_value<T>(0.0));
                    for(int32_t i = 0; i < bd; ++i)
                    {
                        bsr.val[static_cast<size_t>(i) * (bd + 1)]           = make_value<T>(1.0);
                        bsr.val[3 * bsz + static_cast<size_t>(i) * (bd + 1)] = make_value<T>(1.0);
                    }
                    bsr.val[pos] = make_value<T>(c.d);

                    bsr_out<T> out;
                    run_bsrilu0<T>(handle, bsr, base, c.req, out, device_position);
                    ASSERT_EQ(out.compute_status, rocsparse_status_success);
                    ASSERT_EQ(out.values.size(), bsr.val.size());
                    // Every other entry is unchanged: the multipliers are 0 / 1 and
                    // the updates subtract exact zeros.
                    std::vector<T> want = bsr.val;
                    want[pos]           = make_value<T>(c.want_d);
                    for(size_t i = 0; i < want.size(); ++i)
                    {
                        ASSERT_EQ(to_cd(out.values[i]), to_cd(want[i])) << "entry " << i;
                    }
                    if(c.zero_pivot)
                    {
                        EXPECT_EQ(out.zero_pivot_status, rocsparse_status_zero_pivot);
                        EXPECT_EQ(out.zero_pivot, position_in_base(1, base));
                    }
                    else
                    {
                        EXPECT_EQ(out.zero_pivot_status, rocsparse_status_success);
                        EXPECT_EQ(out.zero_pivot, -1);
                        expect_bsr_factor(bsr, out, c.req);
                    }
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// numeric boost argument checks
// ---------------------------------------------------------------------------
namespace
{
    template <bool BSR, typename T>
    void check_boost_arguments(rocsparse_handle handle)
    {
        descr_info       di;
        const real_of<T> tol   = 1.0;
        const T          val   = make_value<T>(2.0);
        const auto       boost = [&](rocsparse_handle   h,
                               rocsparse_mat_info i,
                               int                enable,
                               const real_of<T>*  t,
                               const T*           v) {
            return BSR ? PRECOND_CALL(T, bsrilu0_numeric_boost, h, i, enable, t, v)
                             : PRECOND_CALL(T, csrilu0_numeric_boost, h, i, enable, t, v);
        };
        EXPECT_EQ(boost(nullptr, di.info, 1, &tol, &val), rocsparse_status_invalid_handle);
        EXPECT_EQ(boost(handle, nullptr, 1, &tol, &val), rocsparse_status_invalid_pointer);
        EXPECT_EQ(boost(handle, di.info, 1, nullptr, &val), rocsparse_status_invalid_pointer);
        EXPECT_EQ(boost(handle, di.info, 1, &tol, nullptr), rocsparse_status_invalid_pointer);
        EXPECT_EQ(boost(handle, di.info, 0, &tol, &val), rocsparse_status_success);
        EXPECT_EQ(boost(handle, di.info, 1, &tol, &val), rocsparse_status_success);
    }
}

TEST_F(PrecondLegacy, numeric_boost_argument_checks)
{
    for_all_types([&](auto tag) {
        using T = decltype(tag);
        check_boost_arguments<false, T>(handle);
        check_boost_arguments<true, T>(handle);
    });
}
