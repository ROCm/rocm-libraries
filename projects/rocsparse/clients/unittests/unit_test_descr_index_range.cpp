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

#include "rocsparse.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <string>

extern "C" rocsparse_status
    rocsparse_create_csr_descr_SWDEV_453599(rocsparse_spmat_descr* descr,
                                            int64_t                rows,
                                            int64_t                cols,
                                            int64_t                nnz,
                                            void*                  csr_row_ptr,
                                            void*                  csr_col_ind,
                                            void*                  csr_val,
                                            rocsparse_indextype    row_ptr_type,
                                            rocsparse_indextype    col_ind_type,
                                            rocsparse_index_base   idx_base,
                                            rocsparse_datatype     data_type);

#define CREATE(FMT, ...)                                                                      \
    (c ? make<rocsparse_const_spmat_descr>(rocsparse_create_const_##FMT##_descr, __VA_ARGS__) \
       : make<rocsparse_spmat_descr>(rocsparse_create_##FMT##_descr, __VA_ARGS__))

namespace
{
    constexpr rocsparse_indextype i32   = rocsparse_indextype_i32;
    constexpr rocsparse_indextype i64   = rocsparse_indextype_i64;
    constexpr rocsparse_direction dir   = rocsparse_direction_row;
    constexpr rocsparse_status    ok    = rocsparse_status_success;
    constexpr rocsparse_status    bad   = rocsparse_status_invalid_size;
    constexpr int64_t             one   = 1;
    constexpr int64_t             max32 = std::numeric_limits<int32_t>::max();
    constexpr int64_t             over  = max32 + 1;

    int64_t dummy[8];
    void*   p = dummy;

    template <typename D, typename F, typename... Args>
    rocsparse_status make_base(rocsparse_index_base base, F create, Args... args)
    {
        D                      A      = nullptr;
        const rocsparse_status status = create(&A, args..., base, rocsparse_datatype_f32_r);
        if(status == ok)
        {
            EXPECT_EQ(rocsparse_destroy_spmat_descr(A), ok);
        }
        return status;
    }

    template <typename D, typename F, typename... Args>
    rocsparse_status make(F create, Args... args)
    {
        return make_base<D>(rocsparse_index_base_zero, create, args...);
    }

    struct sizes
    {
        int64_t             m, n, nnz;
        rocsparse_indextype pt, it;
    };

    rocsparse_status coo(const sizes& s, bool c)
    {
        return CREATE(coo, s.m, s.n, s.nnz, p, p, p, s.it);
    }

    rocsparse_status coo_aos(const sizes& s, bool)
    {
        return make<rocsparse_spmat_descr>(
            rocsparse_create_coo_aos_descr, s.m, s.n, s.nnz, p, p, s.it);
    }

    rocsparse_status csr(const sizes& s, bool c)
    {
        return CREATE(csr, s.m, s.n, s.nnz, p, p, p, s.pt, s.it);
    }

    rocsparse_status csr_swdev(const sizes& s, bool)
    {
        return make<rocsparse_spmat_descr>(
            rocsparse_create_csr_descr_SWDEV_453599, s.m, s.n, s.nnz, p, p, p, s.pt, s.it);
    }

    rocsparse_status csc(const sizes& s, bool c)
    {
        return CREATE(csc, s.m, s.n, s.nnz, p, p, p, s.pt, s.it);
    }

    rocsparse_status ell(const sizes& s, bool)
    {
        return make<rocsparse_spmat_descr>(rocsparse_create_ell_descr, s.m, s.n, p, p, one, s.it);
    }

    rocsparse_status bell(const sizes& s, bool c)
    {
        return CREATE(bell, s.m, s.n, dir, one, one, p, p, s.it);
    }

    rocsparse_status sell(const sizes& s, bool c)
    {
        return CREATE(sell, s.m, s.n, int64_t(0), one, s.nnz, p, p, p, s.pt, s.it);
    }

    rocsparse_status bsr(const sizes& s, bool c)
    {
        return CREATE(bsr, s.m, s.n, s.nnz, dir, one, p, p, p, s.pt, s.it);
    }

    struct format
    {
        const char* name;
        rocsparse_status (*create)(const sizes&, bool);
        bool has_const;
        int  major; // 1 or 2 when rows or cols index the offset array
        bool bounded; // nnz <= m * n is checked
    };

    const format formats[] = {{"coo", coo, true, 0, true},
                              {"coo_aos", coo_aos, false, 0, true},
                              {"csr", csr, true, 1, true},
                              {"csr_SWDEV_453599", csr_swdev, false, 1, true},
                              {"csc", csc, true, 2, true},
                              {"ell", ell, false, 0, false},
                              {"bell", bell, true, 0, false},
                              {"sell", sell, true, 1, false},
                              {"bsr", bsr, true, 1, true}};
}

TEST(descr_index_range, formats)
{
    for(const format& f : formats)
    {
        for(bool c : {false, true})
        {
            if(c && !f.has_const)
                continue;
            SCOPED_TRACE(std::string(c ? "const " : "") + f.name);
            auto run = [&](const sizes& s) { return f.create(s, c); };

            EXPECT_EQ(run({max32, 1, 0, i32, i32}), ok);
            EXPECT_EQ(run({1, max32, 0, i32, i32}), ok);
            EXPECT_EQ(run({over, 1, 0, i32, i32}), bad);
            EXPECT_EQ(run({1, over, 0, i32, i32}), bad);
            EXPECT_EQ(run({over, 1, 0, i64, i64}), ok);
            EXPECT_EQ(run({1, over, 0, i64, i64}), ok);
            EXPECT_EQ(run({over, 1, 0, i64, i32}), bad);
            EXPECT_EQ(run({1, over, 0, i64, i32}), bad);
            EXPECT_EQ(run({over, 1, 0, i32, i64}), f.major == 1 ? bad : ok);
            EXPECT_EQ(run({1, over, 0, i32, i64}), f.major == 2 ? bad : ok);

            EXPECT_EQ(run({100000, 100000, max32, i32, i32}), ok);
            EXPECT_EQ(run({100000, 100000, over, i32, i32}), f.major ? bad : ok);
            EXPECT_EQ(run({100000, 100000, over, i64, i32}), ok);

            if(f.bounded)
            {
                // m * n overflows int64_t
                EXPECT_EQ(run({one << 40, one << 40, 1, i64, i64}), ok);
                EXPECT_EQ(run({3, 4, 12, i32, i32}), ok);
                EXPECT_EQ(run({3, 4, 13, i32, i32}), bad);
                EXPECT_EQ(run({0, 4, 1, i32, i32}), bad);
                EXPECT_EQ(run({3, 0, 1, i32, i32}), bad);
            }
        }
    }
}

TEST(descr_index_range, block_sizes)
{
    constexpr int64_t max64 = std::numeric_limits<int64_t>::max();
    constexpr int64_t two   = 2;
    for(bool c : {false, true})
    {
        EXPECT_EQ(CREATE(bell, 2 * max32, one, dir, two, one, p, p, i32), ok);
        EXPECT_EQ(CREATE(bell, 2 * max32 + 1, one, dir, two, one, p, p, i32), bad);
        EXPECT_EQ(CREATE(bell, one, 2 * max32, dir, two, one, p, p, i32), bad);
        EXPECT_EQ(CREATE(bell, one, max32, dir, over, one, p, p, i32), bad);
        EXPECT_EQ(CREATE(bell, one, 2 * over, dir, over, over, p, p, i64), ok);
        EXPECT_EQ(CREATE(bell, max64, max64, dir, max64, one, p, p, i64), ok);

        EXPECT_EQ(CREATE(bsr, one, one, int64_t(0), dir, max32, p, p, p, i32, i32), ok);
        EXPECT_EQ(CREATE(bsr, one, one, int64_t(0), dir, over, p, p, p, i32, i32), bad);
        EXPECT_EQ(CREATE(bsr, one, one, int64_t(0), dir, over, p, p, p, i64, i64), ok);
        EXPECT_EQ(CREATE(bsr, two, one, int64_t(0), dir, over / 2, p, p, p, i32, i32), bad);
        EXPECT_EQ(CREATE(bsr, one, two, int64_t(0), dir, over / 2, p, p, p, i32, i32), bad);
        EXPECT_EQ(CREATE(bsr, two, two, int64_t(0), dir, over / 2, p, p, p, i64, i32), bad);
        EXPECT_EQ(CREATE(bsr, two, two, int64_t(0), dir, over / 2, p, p, p, i32, i64), ok);
    }
}

TEST(descr_index_range, spvec_size)
{
    for(int64_t size : {max32, over})
    {
        for(rocsparse_indextype t : {i32, i64})
        {
            const rocsparse_status expected = (size > max32 && t == i32) ? bad : ok;

            rocsparse_spvec_descr x = nullptr;
            EXPECT_EQ(
                rocsparse_create_spvec_descr(
                    &x, size, 1, p, p, t, rocsparse_index_base_zero, rocsparse_datatype_f32_r),
                expected);
            if(x != nullptr)
            {
                EXPECT_EQ(rocsparse_destroy_spvec_descr(x), ok);
            }

            rocsparse_const_spvec_descr cx = nullptr;
            EXPECT_EQ(
                rocsparse_create_const_spvec_descr(
                    &cx, size, 1, p, p, t, rocsparse_index_base_zero, rocsparse_datatype_f32_r),
                expected);
            if(cx != nullptr)
            {
                EXPECT_EQ(rocsparse_destroy_spvec_descr(cx), ok);
            }
        }
    }
}

namespace
{
    template <typename F, typename... Args>
    rocsparse_status set_nnz(int64_t nnz, F create, Args... args)
    {
        rocsparse_spmat_descr A = nullptr;
        EXPECT_EQ(create(&A, args..., rocsparse_index_base_zero, rocsparse_datatype_f32_r), ok);
        int64_t                before = 0;
        int64_t                after  = -1;
        const rocsparse_status status = rocsparse_spmat_set_nnz(A, nnz);
        EXPECT_EQ(rocsparse_spmat_get_nnz(A, &after), ok);
        if(status != ok)
        {
            EXPECT_EQ(after, before);
        }
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A), ok);
        return status;
    }
}

TEST(descr_index_range, set_nnz)
{
    constexpr int64_t big  = 100000;
    constexpr int64_t zero = 0;

    EXPECT_EQ(set_nnz(12, rocsparse_create_csr_descr, 3, 4, zero, p, p, p, i32, i32), ok);
    EXPECT_EQ(set_nnz(13, rocsparse_create_csr_descr, 3, 4, zero, p, p, p, i32, i32), bad);
    EXPECT_EQ(set_nnz(max32, rocsparse_create_csr_descr, big, big, zero, p, p, p, i32, i32), ok);
    EXPECT_EQ(set_nnz(over, rocsparse_create_csr_descr, big, big, zero, p, p, p, i32, i32), bad);
    EXPECT_EQ(set_nnz(over, rocsparse_create_csr_descr, big, big, zero, p, p, p, i64, i32), ok);

    EXPECT_EQ(set_nnz(13, rocsparse_create_csc_descr, 3, 4, zero, p, p, p, i32, i32), bad);
    EXPECT_EQ(set_nnz(over, rocsparse_create_csc_descr, big, big, zero, p, p, p, i32, i64), bad);
    EXPECT_EQ(set_nnz(over, rocsparse_create_csc_descr, big, big, zero, p, p, p, i64, i32), ok);

    EXPECT_EQ(
        set_nnz(4, rocsparse_create_bsr_descr, 2, 2, zero, dir, int64_t(3), p, p, p, i32, i32), ok);
    EXPECT_EQ(
        set_nnz(5, rocsparse_create_bsr_descr, 2, 2, zero, dir, int64_t(3), p, p, p, i32, i32),
        bad);
    EXPECT_EQ(
        set_nnz(over, rocsparse_create_bsr_descr, big, big, zero, dir, one, p, p, p, i32, i32),
        bad);
    EXPECT_EQ(
        set_nnz(over, rocsparse_create_bsr_descr, big, big, zero, dir, one, p, p, p, i64, i32), ok);

    EXPECT_EQ(set_nnz(12, rocsparse_create_coo_descr, 3, 4, zero, p, p, p, i32), ok);
    EXPECT_EQ(set_nnz(13, rocsparse_create_coo_descr, 3, 4, zero, p, p, p, i32), bad);
    EXPECT_EQ(set_nnz(over, rocsparse_create_coo_descr, big, big, zero, p, p, p, i32), ok);

    EXPECT_EQ(set_nnz(12, rocsparse_create_coo_aos_descr, 3, 4, zero, p, p, i32), ok);
    EXPECT_EQ(set_nnz(13, rocsparse_create_coo_aos_descr, 3, 4, zero, p, p, i32), bad);

    EXPECT_EQ(set_nnz(8, rocsparse_create_sell_descr, 4, 4, zero, 2, 8, p, p, p, i32, i32), ok);
    EXPECT_EQ(set_nnz(9, rocsparse_create_sell_descr, 4, 4, zero, 2, 8, p, p, p, i32, i32), bad);
}

TEST(descr_index_range, base_one)
{
    // The last offset is nnz + 1 with base one, so nnz = INT32_MAX does not fit 32-bit offsets.
    constexpr rocsparse_index_base b1   = rocsparse_index_base_one;
    constexpr int64_t              big  = 100000;
    constexpr int64_t              zero = 0;

    for(int64_t nnz : {max32 - 1, max32})
    {
        const rocsparse_status expected = nnz < max32 ? ok : bad;
        SCOPED_TRACE(nnz);

        EXPECT_EQ(make_base<rocsparse_spmat_descr>(
                      b1, rocsparse_create_csr_descr, big, big, nnz, p, p, p, i32, i32),
                  expected);
        EXPECT_EQ(make_base<rocsparse_const_spmat_descr>(
                      b1, rocsparse_create_const_csr_descr, big, big, nnz, p, p, p, i32, i32),
                  expected);
        EXPECT_EQ(
            make_base<rocsparse_spmat_descr>(
                b1, rocsparse_create_csr_descr_SWDEV_453599, big, big, nnz, p, p, p, i32, i32),
            expected);
        EXPECT_EQ(make_base<rocsparse_spmat_descr>(
                      b1, rocsparse_create_csc_descr, big, big, nnz, p, p, p, i32, i32),
                  expected);
        EXPECT_EQ(make_base<rocsparse_const_spmat_descr>(
                      b1, rocsparse_create_const_csc_descr, big, big, nnz, p, p, p, i32, i32),
                  expected);
        EXPECT_EQ(make_base<rocsparse_spmat_descr>(
                      b1, rocsparse_create_bsr_descr, big, big, nnz, dir, one, p, p, p, i32, i32),
                  expected);
        EXPECT_EQ(
            make_base<rocsparse_const_spmat_descr>(
                b1, rocsparse_create_const_bsr_descr, big, big, nnz, dir, one, p, p, p, i32, i32),
            expected);
        EXPECT_EQ(make_base<rocsparse_spmat_descr>(
                      b1, rocsparse_create_sell_descr, big, big, zero, one, nnz, p, p, p, i32, i32),
                  expected);
        EXPECT_EQ(
            make_base<rocsparse_const_spmat_descr>(
                b1, rocsparse_create_const_sell_descr, big, big, zero, one, nnz, p, p, p, i32, i32),
            expected);

        EXPECT_EQ(make_base<rocsparse_spmat_descr>(
                      b1, rocsparse_create_csr_descr, big, big, nnz, p, p, p, i64, i32),
                  ok);
        EXPECT_EQ(make_base<rocsparse_spmat_descr>(
                      b1, rocsparse_create_bsr_descr, big, big, nnz, dir, one, p, p, p, i64, i32),
                  ok);

        rocsparse_spmat_descr A = nullptr;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &A, big, big, zero, p, p, p, i32, i32, b1, rocsparse_datatype_f32_r),
                  ok);
        EXPECT_EQ(rocsparse_spmat_set_nnz(A, nnz), expected);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A), ok);

        ASSERT_EQ(rocsparse_create_csc_descr(
                      &A, big, big, zero, p, p, p, i32, i32, b1, rocsparse_datatype_f32_r),
                  ok);
        EXPECT_EQ(rocsparse_spmat_set_nnz(A, nnz), expected);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A), ok);

        ASSERT_EQ(
            rocsparse_create_bsr_descr(
                &A, big, big, zero, dir, one, p, p, p, i32, i32, b1, rocsparse_datatype_f32_r),
            ok);
        EXPECT_EQ(rocsparse_spmat_set_nnz(A, nnz), expected);
        EXPECT_EQ(rocsparse_destroy_spmat_descr(A), ok);
    }
}
