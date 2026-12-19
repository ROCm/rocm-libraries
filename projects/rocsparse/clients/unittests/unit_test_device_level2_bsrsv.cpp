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

//
// Device unit tests of the block triangular solve rocsparse_Xbsrsv_*: every block
// dimension class, both fill modes, unit and non-unit diagonals, no transpose and
// transpose, both block storage directions, index bases and pointer modes, through
// the public entry points and through the bsrsv templates at the 64-bit index
// types. The blocks of the matrices are strictly diagonally dominant (non-unit
// diagonal) or small enough for the triangular recurrence to stay bounded (unit
// diagonal). Entries stored in the other triangle of the matrix, including that of
// the diagonal blocks, hold 37, which the solve must not read and the host
// reference ignores.
//
#include "unit_test_device_level2_common.hpp"
#include "unit_test_grid_clamp.hpp"

#include "rocsparse_bsrsv.hpp"
#include "rocsparse_csrsv.hpp"
#include "rocsparse_mat_info.hpp"
#include "rocsparse_spmat_descr.hpp"

#include <limits>
#include <memory>
#include <type_traits>

using namespace level2;

namespace
{
    template <typename T>
    struct bsrsv_matrix
    {
        int32_t             mb   = 0;
        int32_t             bd   = 0;
        int                 base = 0;
        rocsparse_direction dir  = rocsparse_direction_row;
        // block structure (with the index base) and values in the block storage order
        std::vector<int32_t> ptr;
        std::vector<int32_t> ind;
        std::vector<T>       val;
        // the same matrix as a scalar CSR matrix (index base 0)
        host_csr<T> scalar;

        int32_t nnzb() const
        {
            return static_cast<int32_t>(ind.size());
        }
    };

    // Block rows with the block columns {i - 3, i - 1, i} (lower) or {i, i + 1, i + 3}
    // (upper), plus the last (lower) or first (upper) block column when it is in the
    // other triangle. With `diag_blocks` false the diagonal block is left out.
    template <typename T>
    bsrsv_matrix<T> make_bsrsv(int32_t             mb,
                               int32_t             bd,
                               rocsparse_fill_mode fill,
                               rocsparse_direction dir,
                               int                 base,
                               bool                diag_blocks = true)
    {
        bsrsv_matrix<T> a;
        a.mb   = mb;
        a.bd   = bd;
        a.base = base;
        a.dir  = dir;

        const bool lower = (fill == rocsparse_fill_mode_lower);

        // Off-diagonal entries are scaled so that a scalar row holds at most 3 * bd of them
        // with a combined magnitude below 1.
        const T scale = rocsparse_ut::scalar<T>(1.0f / (12.0f * static_cast<float>(bd)));

        std::vector<std::vector<int32_t>> cols(mb);
        for(int32_t i = 0; i < mb; ++i)
        {
            std::vector<int32_t> c;
            if(lower)
            {
                if(i >= 3)
                    c.push_back(i - 3);
                if(i >= 1)
                    c.push_back(i - 1);
                if(diag_blocks)
                    c.push_back(i);
            }
            else
            {
                if(diag_blocks)
                    c.push_back(i);
                if(i + 1 < mb)
                    c.push_back(i + 1);
                if(i + 3 < mb)
                    c.push_back(i + 3);
            }
            // A block in the other triangle, which the solve must not read.
            if(lower && i + 1 < mb)
                c.push_back(mb - 1);
            if(!lower && i > 0)
                c.insert(c.begin(), 0);
            cols[i] = c;
        }

        const size_t blk = static_cast<size_t>(bd) * bd;
        a.ptr.push_back(base);
        a.scalar.m    = mb * bd;
        a.scalar.n    = mb * bd;
        a.scalar.base = 0;
        a.scalar.ptr.assign(1, 0);
        int64_t counter = 0;

        // value of every scalar entry, by (scalar row, scalar column)
        std::vector<std::vector<std::pair<int32_t, T>>> rows(static_cast<size_t>(mb) * bd);

        for(int32_t i = 0; i < mb; ++i)
        {
            for(int32_t j : cols[i])
            {
                const size_t first = a.val.size();
                a.val.resize(first + blk, T{});
                for(int32_t r = 0; r < bd; ++r)
                    for(int32_t c = 0; c < bd; ++c)
                    {
                        T v{};
                        if(lower ? j > i : j < i)
                            v = rocsparse_ut::scalar<T>(37.0f);
                        else if(i == j)
                        {
                            // triangular diagonal block; the solve must not read the
                            // other triangle, so it holds 37
                            const bool keep = lower ? (c <= r) : (c >= r);
                            if(keep)
                            {
                                v = value_of<T>(counter++, true);
                                v = (r == c) ? v + rocsparse_ut::scalar<T>(5.0f) : v * scale;
                            }
                            else
                                v = rocsparse_ut::scalar<T>(37.0f);
                        }
                        else
                        {
                            v = value_of<T>(counter++, true) * scale;
                        }
                        const size_t pos
                            = (dir == rocsparse_direction_row) ? r * bd + c : c * bd + r;
                        a.val[first + pos] = v;
                        if(magnitude(v) != 0.0)
                            rows[static_cast<size_t>(i) * bd + r].push_back({j * bd + c, v});
                    }
                a.ind.push_back(j + base);
            }
            a.ptr.push_back(static_cast<int32_t>(a.ind.size()) + base);
        }
        for(auto& r : rows)
        {
            std::sort(
                r.begin(), r.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            for(const auto& e : r)
            {
                a.scalar.ind.push_back(e.first);
                a.scalar.val.push_back(e.second);
            }
            a.scalar.ptr.push_back(static_cast<int32_t>(a.scalar.ind.size()));
        }
        return a;
    }

    struct solve_case
    {
        int32_t             bd          = 4;
        int32_t             mb          = 12;
        rocsparse_fill_mode fill        = rocsparse_fill_mode_lower;
        rocsparse_diag_type diag        = rocsparse_diag_type_non_unit;
        rocsparse_operation trans       = rocsparse_operation_none;
        rocsparse_direction dir         = rocsparse_direction_row;
        int                 base        = 0;
        bool                device      = false;
        float               alpha       = 1.0f;
        bool                diag_blocks = true;
        // When positive, maxGridSize[0] of the solve. 1 is smaller than every grid
        // of these sizes, so each block of the solve walks a chunk of row groups.
        int max_grid_x = 0;
    };

    // With rocsparse_int indices the solve goes through the public
    // rocsparse_Xbsrsv_* entry points. Other index types call the bsrsv
    // templates, which run only the wide kernels, and read the zero pivot, of
    // type J, from the bsrsv container of the mat_info.
    template <typename T, typename I = rocsparse_int, typename J = rocsparse_int>
    void run_bsrsv(rocsparse_handle handle, const solve_case& c)
    {
        constexpr bool legacy
            = std::is_same<I, rocsparse_int>::value && std::is_same<J, rocsparse_int>::value;

        SCOPED_TRACE(::testing::Message()
                     << "bsrsv I=" << sizeof(I) * 8 << " J=" << sizeof(J) * 8 << " bd=" << c.bd
                     << " mb=" << c.mb << " fill=" << c.fill << " diag=" << c.diag << " trans="
                     << c.trans << " dir=" << c.dir << " base=" << c.base << " device=" << c.device
                     << " alpha=" << c.alpha << " max_grid_x=" << c.max_grid_x);

        const bsrsv_matrix<T> A = make_bsrsv<T>(c.mb, c.bd, c.fill, c.dir, c.base, c.diag_blocks);
        const int32_t         m = c.mb * c.bd;

        const T              alpha = scalar_of<T>(c.alpha, 0.25f);
        const std::vector<T> x     = make_vector<T>(m, 3);

        device_vector<I>   dptr(convert_vector<I>(A.ptr));
        guarded_indices<J> dind(A.ind);
        device_vector<T>   dval(A.val), dx(x), dy(std::vector<T>(m, T{})),
            dalpha(std::vector<T>(1, alpha));
        ASSERT_TRUE(dptr.ptr && dind.ptr && dval.ptr && dx.ptr && dy.ptr && dalpha.ptr);

        mat_descr descr;
        ASSERT_TRUE(descr.d);
        ASSERT_EQ(rocsparse_set_mat_index_base(descr.d, to_base(c.base)), rocsparse_status_success);
        ASSERT_EQ(rocsparse_set_mat_fill_mode(descr.d, c.fill), rocsparse_status_success);
        ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, c.diag), rocsparse_status_success);
        mat_info info;
        ASSERT_TRUE(info.d);

        scoped_pointer_mode mode(handle, c.device);

        size_t bytes = 0;
        if constexpr(legacy)
        {
            ASSERT_EQ(bsrsv_buffer_size<T>(handle,
                                           c.dir,
                                           c.trans,
                                           c.mb,
                                           A.nnzb(),
                                           descr.d,
                                           dval.ptr,
                                           dptr.ptr,
                                           dind.ptr,
                                           c.bd,
                                           info.d,
                                           &bytes),
                      rocsparse_status_success);
        }
        else
        {
            ASSERT_EQ((rocsparse::bsrsv_buffer_size_template<T, I, J>(handle,
                                                                      c.dir,
                                                                      c.trans,
                                                                      static_cast<J>(c.mb),
                                                                      static_cast<I>(A.nnzb()),
                                                                      descr.d,
                                                                      dval.ptr,
                                                                      dptr.ptr,
                                                                      dind.ptr,
                                                                      c.bd,
                                                                      info.d,
                                                                      &bytes)),
                      rocsparse_status_success);
        }
        device_vector<char> dbuf(std::max<size_t>(bytes, 1));
        ASSERT_TRUE(dbuf.ptr);
        if constexpr(legacy)
        {
            ASSERT_EQ(bsrsv_analysis<T>(handle,
                                        c.dir,
                                        c.trans,
                                        c.mb,
                                        A.nnzb(),
                                        descr.d,
                                        dval.ptr,
                                        dptr.ptr,
                                        dind.ptr,
                                        c.bd,
                                        info.d,
                                        rocsparse_analysis_policy_reuse,
                                        rocsparse_solve_policy_auto,
                                        dbuf.ptr),
                      rocsparse_status_success);
        }
        else
        {
            ASSERT_EQ((rocsparse::bsrsv_analysis_template<T, I, J>(handle,
                                                                   c.dir,
                                                                   c.trans,
                                                                   static_cast<J>(c.mb),
                                                                   static_cast<I>(A.nnzb()),
                                                                   descr.d,
                                                                   dval.ptr,
                                                                   dptr.ptr,
                                                                   dind.ptr,
                                                                   c.bd,
                                                                   info.d,
                                                                   info.d->get_bsrsv_info(),
                                                                   rocsparse_analysis_policy_reuse,
                                                                   rocsparse_solve_policy_auto,
                                                                   dbuf.ptr)),
                      rocsparse_status_success);
        }
        {
            std::unique_ptr<rocsparse_ut::ScopedMaxGridSizeX> clamp;
            if(c.max_grid_x > 0)
            {
                clamp = std::make_unique<rocsparse_ut::ScopedMaxGridSizeX>(handle, c.max_grid_x);
            }
            if constexpr(legacy)
            {
                ASSERT_EQ(bsrsv_solve<T>(handle,
                                         c.dir,
                                         c.trans,
                                         c.mb,
                                         A.nnzb(),
                                         c.device ? dalpha.ptr : &alpha,
                                         descr.d,
                                         dval.ptr,
                                         dptr.ptr,
                                         dind.ptr,
                                         c.bd,
                                         info.d,
                                         dx.ptr,
                                         dy.ptr,
                                         rocsparse_solve_policy_auto,
                                         dbuf.ptr),
                          rocsparse_status_success);
            }
            else
            {
                const rocsparse_bsrsv_info container = info.d->get_bsrsv_info();
                ASSERT_EQ((rocsparse::bsrsv_solve_core<T, I, J>(
                              handle,
                              c.dir,
                              c.trans,
                              static_cast<J>(c.mb),
                              static_cast<I>(A.nnzb()),
                              c.device ? dalpha.ptr : &alpha,
                              descr.d,
                              dval.ptr,
                              dptr.ptr,
                              dind.ptr,
                              c.bd,
                              info.d->get_bsrsv_info(c.trans, c.fill),
                              container->get_indextype(),
                              static_cast<J*>(container->get_position()),
                              dx.ptr,
                              dy.ptr,
                              rocsparse_solve_policy_auto,
                              dbuf.ptr)),
                          rocsparse_status_success);
            }
        }

        // A non-unit diagonal needs the diagonal blocks: without them the solve reports a
        // zero pivot (the matrix of a unit diagonal solve does not need them either).
        const bool singular = !c.diag_blocks && c.diag == rocsparse_diag_type_non_unit;
        int64_t    position = 0;
        if constexpr(legacy)
        {
            // The position lives in host or device memory according to the pointer mode.
            rocsparse_int                pos = 0;
            device_vector<rocsparse_int> dposition(std::vector<rocsparse_int>(1, 0));
            ASSERT_TRUE(dposition.ptr);
            ASSERT_EQ(rocsparse_bsrsv_zero_pivot(handle, info.d, c.device ? dposition.ptr : &pos),
                      singular ? rocsparse_status_zero_pivot : rocsparse_status_success);
            position = c.device ? to_host(dposition)[0] : pos;
        }
        else
        {
            const rocsparse_bsrsv_info container = info.d->get_bsrsv_info();
            ASSERT_EQ(container->get_indextype(), rocsparse::get_indextype<J>());
            ASSERT_NE(container->get_position(), nullptr);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            const J pivot
                = rocsparse_ut::to_host(static_cast<const J*>(container->get_position()), 1)[0];
            position = (pivot == std::numeric_limits<J>::max()) ? -1 : pivot;
        }
        if(singular)
        {
            // Every diagonal block is missing, so the first zero pivot is block row 0.
            EXPECT_EQ(position, c.base);
            ASSERT_EQ(rocsparse_bsrsv_clear(handle, info.d), rocsparse_status_success);
            return;
        }
        EXPECT_EQ(position, -1);

        const std::vector<T> want
            = host_triangular_solve<T>(A.scalar, c.fill, c.diag, c.trans, alpha, x);
        for(const auto& v : want)
            ASSERT_TRUE(std::isfinite(magnitude(v)));
        EXPECT_TRUE(expect_near(want, to_host(dy), "bsrsv y"));

        ASSERT_EQ(rocsparse_bsrsv_clear(handle, info.d), rocsparse_status_success);
    }

    // The transposed solve stores the transposed values after its done array,
    // and the analysis, which runs before it, does not use them. The buffer
    // size is the larger of the two stages, whichever it is.
    template <typename T, typename I, typename J>
    void expect_transpose_buffer_size(rocsparse_handle handle, int32_t bd, bool analysis_larger)
    {
        SCOPED_TRACE(::testing::Message() << "bsrsv buffer size I=" << sizeof(I) * 8
                                          << " J=" << sizeof(J) * 8 << " bd=" << bd);
        constexpr int32_t     mb = 8;
        const bsrsv_matrix<T> A
            = make_bsrsv<T>(mb, bd, rocsparse_fill_mode_lower, rocsparse_direction_row, 0);

        device_vector<I> dptr(convert_vector<I>(A.ptr));
        device_vector<J> dind(convert_vector<J>(A.ind));
        device_vector<T> dval(A.val);
        ASSERT_TRUE(dptr.ptr && dind.ptr && dval.ptr);
        mat_descr descr;
        mat_info  info;
        ASSERT_TRUE(descr.d && info.d);

        size_t bytes = 0;
        ASSERT_EQ((rocsparse::bsrsv_buffer_size_template<T, I, J>(handle,
                                                                  rocsparse_direction_row,
                                                                  rocsparse_operation_transpose,
                                                                  static_cast<J>(mb),
                                                                  static_cast<I>(A.nnzb()),
                                                                  descr.d,
                                                                  dval.ptr,
                                                                  dptr.ptr,
                                                                  dind.ptr,
                                                                  bd,
                                                                  info.d,
                                                                  &bytes)),
                  rocsparse_status_success);

        _rocsparse_spmat_descr csr(rocsparse_format_csr,
                                   static_cast<int64_t>(1),
                                   static_cast<int64_t>(mb),
                                   static_cast<int64_t>(mb),
                                   static_cast<int64_t>(A.nnzb()),
                                   rocsparse::get_datatype<T>(),
                                   dval.ptr,
                                   nullptr,
                                   static_cast<int64_t>(0),
                                   rocsparse::get_indextype<I>(),
                                   dptr.ptr,
                                   nullptr,
                                   static_cast<int64_t>(0),
                                   rocsparse::get_indextype<J>(),
                                   dind.ptr,
                                   nullptr,
                                   static_cast<int64_t>(0),
                                   rocsparse_index_base_zero,
                                   descr.d,
                                   info.d);
        size_t                 analysis = 0;
        ASSERT_EQ(rocsparse::csrsv_analysis_buffer_size(
                      handle, rocsparse_operation_transpose, &csr, &analysis),
                  rocsparse_status_success);

        // The layout bsrsv_solve_core carves: 256 bytes, the done array of mb
        // ints, then the nnzb * bd * bd transposed values.
        const auto   round256 = [](size_t b) { return ((b - 1) / 256 + 1) * 256; };
        const size_t solve    = 256 + round256(sizeof(int) * mb)
                             + round256(sizeof(T) * static_cast<size_t>(A.nnzb()) * bd * bd);

        EXPECT_EQ(analysis > solve, analysis_larger);
        EXPECT_EQ(bytes, std::max(analysis, solve));
    }

    class L2DeviceBsrsv : public rocsparse_ut::HandleTest
    {
    protected:
        template <typename T, typename I = rocsparse_int, typename J = rocsparse_int>
        void sweep_dims(const std::vector<int32_t>& dims, int32_t mb, int max_grid_x = 0)
        {
            int n = 0;
            for(const int32_t bd : dims)
                for(const auto fill : {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
                    for(const auto diag : {rocsparse_diag_type_non_unit, rocsparse_diag_type_unit})
                        for(const auto trans :
                            {rocsparse_operation_none, rocsparse_operation_transpose})
                        {
                            solve_case c;
                            c.bd         = bd;
                            c.mb         = mb;
                            c.fill       = fill;
                            c.diag       = diag;
                            c.trans      = trans;
                            c.dir        = ((n / 2) % 2) ? rocsparse_direction_column
                                                         : rocsparse_direction_row;
                            c.base       = (n / 3) % 2;
                            c.device     = (n % 3) == 1;
                            c.alpha      = (n % 4 == 3) ? -2.0f : 1.0f;
                            c.max_grid_x = max_grid_x;
                            ++n;
                            run_bsrsv<T, I, J>(handle, c);
                            if(HasFailure())
                                return;
                        }
        }
    };

    TEST_F(L2DeviceBsrsv, large_blocks_float)
    {
        sweep_dims<float>({33, 40, 65}, 6);
    }

    TEST_F(L2DeviceBsrsv, double_and_complex)
    {
        sweep_dims<double>({3, 9, 20}, 8);
        sweep_dims<rocsparse_float_complex>({4, 17}, 8);
        sweep_dims<rocsparse_double_complex>({2, 33}, 6);
    }

    // With 2-by-2 float blocks the analysis needs more than the solve, and with
    // 40-by-40 blocks the solve needs more.
    TEST_F(L2DeviceBsrsv, transpose_buffer_size_is_larger_stage)
    {
        expect_transpose_buffer_size<float, int32_t, int32_t>(handle, 2, true);
        expect_transpose_buffer_size<float, int64_t, int32_t>(handle, 2, true);
        expect_transpose_buffer_size<float, int64_t, int64_t>(handle, 2, true);
        expect_transpose_buffer_size<double, int32_t, int32_t>(handle, 40, false);
        expect_transpose_buffer_size<rocsparse_double_complex, int64_t, int64_t>(handle, 40, false);
    }

    // The transposed values of 4 float blocks of dimension 2^30 take exactly 2^64
    // bytes, which the query rejects instead of wrapping to a small size. The
    // query does not read the arrays, so they are only a few entries long.
    TEST_F(L2DeviceBsrsv, transpose_buffer_size_rejects_size_t_overflow)
    {
        constexpr rocsparse_int mb   = 4;
        constexpr rocsparse_int nnzb = 4;

        device_vector<rocsparse_int> dptr(std::vector<rocsparse_int>{0, 1, 2, 3, 4});
        device_vector<rocsparse_int> dind(std::vector<rocsparse_int>{0, 1, 2, 3});
        device_vector<float>         dval(std::vector<float>(1, 1.0f));
        ASSERT_TRUE(dptr.ptr && dind.ptr && dval.ptr);
        mat_descr descr;
        mat_info  info;
        ASSERT_TRUE(descr.d && info.d);

        const auto query = [&](rocsparse_operation trans, rocsparse_int bd, size_t* bytes) {
            return rocsparse_sbsrsv_buffer_size(handle,
                                                rocsparse_direction_row,
                                                trans,
                                                mb,
                                                nnzb,
                                                descr.d,
                                                dval.ptr,
                                                dptr.ptr,
                                                dind.ptr,
                                                bd,
                                                info.d,
                                                bytes);
        };

        size_t bytes = 0;
        EXPECT_EQ(query(rocsparse_operation_transpose, rocsparse_int(1) << 30, &bytes),
                  rocsparse_status_invalid_size);

        // The solve without transpose stores no values.
        EXPECT_EQ(query(rocsparse_operation_none, rocsparse_int(1) << 30, &bytes),
                  rocsparse_status_success);

        // Half the block dimension takes 2^62 bytes, which fits.
        bytes = 0;
        EXPECT_EQ(query(rocsparse_operation_transpose, rocsparse_int(1) << 29, &bytes),
                  rocsparse_status_success);
        EXPECT_GE(bytes, size_t(1) << 62);
    }

    TEST_F(L2DeviceBsrsv, missing_diagonal_block_is_a_zero_pivot)
    {
        for(const int32_t bd : {2, 9})
        {
            solve_case c;
            c.bd          = bd;
            c.mb          = 8;
            c.diag_blocks = false;
            run_bsrsv<float>(handle, c);
        }
    }

    // A grid of one block is smaller than the launch of 8 block rows on either
    // wavefront size. Every offset fits in rocsparse_int, so the host keeps the
    // narrow kernels, and the one block walks all the row groups: the general
    // kernels on wave32, and on wave64 the shared ones with BSRDIM 8, 16 and 32
    // and the general one above 32.
    TEST_F(L2DeviceBsrsv, clamped_grid_narrow_kernels)
    {
        sweep_dims<float>({2, 8, 9, 16, 17, 32, 33, 40}, 8, 1);
        sweep_dims<double>({3, 20}, 8, 1);
        sweep_dims<rocsparse_float_complex>({4, 17}, 8, 1);
        sweep_dims<rocsparse_double_complex>({2, 33}, 8, 1);

        for(const int32_t bd : {2, 9})
        {
            solve_case c;
            c.bd          = bd;
            c.mb          = 8;
            c.diag_blocks = false;
            c.max_grid_x  = 1;
            run_bsrsv<float>(handle, c);
        }
    }

    // The (int64, int32) and (int64, int64) templates run only the wide kernels:
    // the general ones on wave32, and on wave64 the shared ones with BSRDIM 8, 16
    // and 32 and the general one above 32. Block dimensions above the wavefront
    // size take more than one pass of the lane-strided loops: 33 and 40 on
    // wave32, and 65 on wave64 too.
    TEST_F(L2DeviceBsrsv, wide_index_types)
    {
        const std::vector<int32_t> dims{2, 3, 8, 9, 16, 17, 32, 33, 40, 65};
        sweep_dims<float, int64_t, int64_t>(dims, 8);
        sweep_dims<float, int64_t, int32_t>(dims, 8);
        sweep_dims<float, int64_t, int64_t>({2, 17, 33}, 8, 1);
        sweep_dims<double, int64_t, int32_t>({3, 20}, 8);
        sweep_dims<rocsparse_float_complex, int64_t, int64_t>({4, 17}, 8);
        sweep_dims<rocsparse_double_complex, int64_t, int32_t>({2, 33}, 6);

        for(const int32_t bd : {2, 9})
        {
            solve_case c;
            c.bd          = bd;
            c.mb          = 8;
            c.diag_blocks = false;
            run_bsrsv<float, int64_t, int64_t>(handle, c);
            run_bsrsv<float, int64_t, int32_t>(handle, c);
        }
    }
}
