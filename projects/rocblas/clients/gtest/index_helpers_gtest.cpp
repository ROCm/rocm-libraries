/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 * ************************************************************************ */

#include "index_helpers.hpp"
#include "rocblas_test.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace
{
    struct quick_index_helpers : testing::TestWithParam<int>
    {
    };

    // Sizes around the int32 overflow of col * (col + 1) (n > 46340) and well beyond it
    const std::vector<int64_t> c_large_n = {46340, 46341, 46342, 65536, int64_t(1) << 20};

    // Packed triangle storage lists the stored triangle column by column, so walking it in that
    // order must produce consecutive offsets starting at 0.
    template <typename I>
    void check_packed_index_storage_order()
    {
        for(I n = 1; n <= 64; n++)
        {
            int64_t offset = 0;
            for(I col = 0; col < n; col++)
                for(I row = 0; row <= col; row++, offset++)
                {
                    ASSERT_EQ(rocblas_packed_triangle_upper_index(row, col), offset)
                        << n << " " << row << " " << col;
                    ASSERT_EQ(rocblas_packed_triangle_index(true, n, row, col), offset);
                }
            EXPECT_EQ(offset, int64_t(n) * (n + 1) / 2);

            offset = 0;
            for(I col = 0; col < n; col++)
                for(I row = col; row < n; row++, offset++)
                {
                    ASSERT_EQ(rocblas_packed_triangle_lower_index(n, row, col), offset)
                        << n << " " << row << " " << col;
                    ASSERT_EQ(rocblas_packed_triangle_index(false, n, row, col), offset);
                }
            EXPECT_EQ(offset, int64_t(n) * (n + 1) / 2);
        }
    }

    // The kernels call the helpers with int, int64_t and size_t indices
    TEST_P(quick_index_helpers, packed_index_follows_storage_order)
    {
        check_packed_index_storage_order<int>();
        check_packed_index_storage_order<int64_t>();
        check_packed_index_storage_order<size_t>();
    }

    // Column starts and ends for sizes whose offsets do not fit in int32
    template <typename I>
    void check_packed_index_large_n()
    {
        for(int64_t size : c_large_n)
        {
            const I n           = I(size);
            int64_t upper_start = 0, lower_start = 0;
            for(I col = 0; col < n; col++)
            {
                ASSERT_EQ(rocblas_packed_triangle_upper_index(I(0), col), upper_start)
                    << n << " " << col;
                ASSERT_EQ(rocblas_packed_triangle_upper_index(col, col), upper_start + col)
                    << n << " " << col;
                ASSERT_EQ(rocblas_packed_triangle_lower_index(n, col, col), lower_start)
                    << n << " " << col;
                ASSERT_EQ(rocblas_packed_triangle_lower_index(n, I(n - 1), col),
                          lower_start + (n - 1 - col))
                    << n << " " << col;
                upper_start += col + 1;
                lower_start += n - col;
            }
            EXPECT_EQ(rocblas_packed_triangle_upper_index(I(n - 1), I(n - 1)),
                      size * (size + 1) / 2 - 1);
            EXPECT_EQ(rocblas_packed_triangle_lower_index(n, I(n - 1), I(n - 1)),
                      size * (size + 1) / 2 - 1);
        }
    }

    TEST_P(quick_index_helpers, packed_index_large_n)
    {
        check_packed_index_large_n<int>();
        check_packed_index_large_n<int64_t>();
    }

    // Sizes where 2 * n or n + 1 overflow int: the int instantiation must still match int64_t.
    // No matrix of this size can be allocated, so only the index math is checked.
    TEST_P(quick_index_helpers, packed_index_int_extremes)
    {
        // 2 * n wraps to a negative int for n = 2^30
        EXPECT_EQ(rocblas_packed_triangle_lower_index(1 << 30, 1, 1), int64_t(1) << 30);

        for(int n : {1 << 30, (1 << 30) + 1, std::numeric_limits<int>::max()})
        {
            const int64_t n64 = n;
            for(int col : {0, 1, 2, n / 2, n - 2, n - 1})
            {
                const int64_t col64 = col;
                for(int row : {0, col})
                {
                    ASSERT_EQ(rocblas_packed_triangle_upper_index(row, col),
                              rocblas_packed_triangle_upper_index(int64_t(row), col64))
                        << n << " " << row << " " << col;
                    ASSERT_EQ(rocblas_packed_triangle_index(true, n, row, col),
                              rocblas_packed_triangle_index(true, n64, int64_t(row), col64));
                }
                for(int row : {col, n - 1})
                {
                    ASSERT_EQ(rocblas_packed_triangle_lower_index(n, row, col),
                              rocblas_packed_triangle_lower_index(n64, int64_t(row), col64))
                        << n << " " << row << " " << col;
                    ASSERT_EQ(rocblas_packed_triangle_index(false, n, row, col),
                              rocblas_packed_triangle_index(false, n64, int64_t(row), col64));
                }
            }

            // The last element of packed lower storage needs the packed size n * (n + 1) / 2
            const int64_t size = n64 * (n64 + 1) / 2;
            int           row, col;
            rocblas_packed_triangle_lower_coords(n, size - 1, row, col);
            EXPECT_EQ(row, n - 1) << n;
            EXPECT_EQ(col, n - 1) << n;
            rocblas_packed_triangle_coords(false, n, size - 1, row, col);
            EXPECT_EQ(row, n - 1) << n;
            EXPECT_EQ(col, n - 1) << n;
        }
    }

    template <typename I>
    void check_packed_coords_round_trip()
    {
        for(I n = 1; n <= 64; n++)
        {
            for(int64_t idx = 0; idx < int64_t(n) * (int64_t(n) + 1) / 2; idx++)
            {
                I row, col;
                rocblas_packed_triangle_upper_coords(idx, row, col);
                ASSERT_LE(row, col) << n << " " << idx;
                ASSERT_EQ(rocblas_packed_triangle_upper_index(row, col), idx) << n << " " << idx;
                rocblas_packed_triangle_coords(true, n, idx, row, col);
                ASSERT_EQ(rocblas_packed_triangle_upper_index(row, col), idx) << n << " " << idx;

                rocblas_packed_triangle_lower_coords(n, idx, row, col);
                ASSERT_GE(row, col) << n << " " << idx;
                ASSERT_LT(row, n) << n << " " << idx;
                ASSERT_EQ(rocblas_packed_triangle_lower_index(n, row, col), idx) << n << " " << idx;
                rocblas_packed_triangle_coords(false, n, idx, row, col);
                ASSERT_EQ(rocblas_packed_triangle_lower_index(n, row, col), idx) << n << " " << idx;
            }
        }
    }

    TEST_P(quick_index_helpers, packed_coords_invert_index)
    {
        check_packed_coords_round_trip<int>();
        check_packed_coords_round_trip<int64_t>();
        check_packed_coords_round_trip<size_t>();
    }

    // Column boundaries up to the documented exactness limit (n < 2^26), where the column
    // estimate from the double square root is most likely to round to a neighbouring column,
    // and the first and last elements of the packed lower storage of large matrices.
    template <typename I>
    void check_packed_coords_large_index()
    {
        const int64_t cols[] = {46341,
                                (int64_t(1) << 24),
                                (int64_t(1) << 25) - 1,
                                int64_t(1) << 25,
                                (int64_t(1) << 26) - 1};
        for(int64_t col : cols)
        {
            const int64_t start = col * (col + 1) / 2;
            for(int64_t row : {int64_t(0), int64_t(1), col - 1, col})
            {
                I r, c;
                rocblas_packed_triangle_upper_coords(start + row, r, c);
                ASSERT_EQ(int64_t(r), row) << col;
                ASSERT_EQ(int64_t(c), col) << col;
            }
            // The last element of the previous column
            I r, c;
            rocblas_packed_triangle_upper_coords(start - 1, r, c);
            ASSERT_EQ(int64_t(r), col - 1) << col;
            ASSERT_EQ(int64_t(c), col - 1) << col;
        }

        for(int64_t size : c_large_n)
        {
            const I       n     = I(size);
            const int64_t total = size * (size + 1) / 2;
            const struct
            {
                int64_t idx, row, col;
            } cases[] = {{0, 0, 0},
                         {size - 1, size - 1, 0},
                         {size, 1, 1},
                         {total - 2, size - 1, size - 2},
                         {total - 1, size - 1, size - 1}};
            for(auto& e : cases)
            {
                I row, col;
                rocblas_packed_triangle_lower_coords(n, e.idx, row, col);
                ASSERT_EQ(int64_t(row), e.row) << size << " " << e.idx;
                ASSERT_EQ(int64_t(col), e.col) << size << " " << e.idx;
                rocblas_packed_triangle_coords(false, n, e.idx, row, col);
                ASSERT_EQ(int64_t(row), e.row) << size << " " << e.idx;
                ASSERT_EQ(int64_t(col), e.col) << size << " " << e.idx;
            }
        }
    }

    TEST_P(quick_index_helpers, packed_coords_large_index)
    {
        check_packed_coords_large_index<int>();
        check_packed_coords_large_index<int64_t>();
    }

    // Banded triangle storage keeps column col of the band in A[col * lda, col * lda + k], with
    // the diagonal in band row k for upper and band row 0 for lower (reference BLAS layout).
    template <typename I>
    void check_banded_index_storage_layout()
    {
        for(I n = 1; n <= 24; n++)
            for(I k = 0; k < n + 2; k++)
                for(int64_t lda : {int64_t(k) + 1, int64_t(k) + 3})
                    for(I col = 0; col < n; col++)
                    {
                        // upper: rows col - k .. col fill band rows k - (col - row)
                        int64_t band_row = k - std::min(k, col);
                        for(I row = std::max(I(0), I(col - k)); row <= col; row++, band_row++)
                            ASSERT_EQ(rocblas_banded_triangle_upper_index(lda, k, row, col),
                                      col * lda + band_row)
                                << n << " " << k << " " << row << " " << col;
                        ASSERT_EQ(band_row, int64_t(k) + 1);

                        // lower: rows col .. col + k fill band rows 0 .. k
                        band_row = 0;
                        for(I row = col; row <= std::min(I(n - 1), I(col + k)); row++, band_row++)
                            ASSERT_EQ(rocblas_banded_triangle_lower_index(lda, row, col),
                                      col * lda + band_row)
                                << n << " " << k << " " << row << " " << col;
                    }

        // col * lda beyond int32
        const int64_t lda = 4096;
        const I       k = 64, col = I(1) << 20;
        EXPECT_EQ(rocblas_banded_triangle_upper_index(lda, k, col, col), col * lda + k);
        EXPECT_EQ(rocblas_banded_triangle_lower_index(lda, I(col + k), col), col * lda + k);
    }

    TEST_P(quick_index_helpers, banded_index_follows_storage_layout)
    {
        check_banded_index_storage_layout<int>();
        check_banded_index_storage_layout<int64_t>();
    }

    // op(A) overloads: element (row, col) of op(A) is element (col, row) of A when transposed,
    // so every stored element must be reachable both ways with the same offset.
    template <typename I>
    void check_transposed_overloads()
    {
        for(I n = 1; n <= 32; n++)
            for(bool is_upper : {true, false})
                for(I col = 0; col < n; col++)
                    for(I row = is_upper ? I(0) : col; row <= (is_upper ? col : I(n - 1)); row++)
                    {
                        const int64_t offset = rocblas_packed_triangle_index(is_upper, n, row, col);
                        ASSERT_EQ(rocblas_packed_triangle_index(is_upper, false, n, row, col),
                                  offset)
                            << n << " " << is_upper << " " << row << " " << col;
                        ASSERT_EQ(rocblas_packed_triangle_index(is_upper, true, n, col, row),
                                  offset)
                            << n << " " << is_upper << " " << row << " " << col;

                        for(I k = 0; k < n; k++)
                        {
                            if(is_upper ? col - row > k : row - col > k)
                                continue; // outside the band
                            const int64_t lda = int64_t(k) + 2;
                            const int64_t band
                                = is_upper ? rocblas_banded_triangle_upper_index(lda, k, row, col)
                                           : rocblas_banded_triangle_lower_index(lda, row, col);
                            ASSERT_EQ(
                                rocblas_banded_triangle_index(is_upper, false, lda, k, row, col),
                                band)
                                << n << " " << k << " " << is_upper << " " << row << " " << col;
                            ASSERT_EQ(
                                rocblas_banded_triangle_index(is_upper, true, lda, k, col, row),
                                band)
                                << n << " " << k << " " << is_upper << " " << row << " " << col;
                        }
                    }
    }

    TEST_P(quick_index_helpers, transposed_index_reads_mirrored_element)
    {
        check_transposed_overloads<int>();
        check_transposed_overloads<int64_t>();
    }

    // Signed and unsigned instantiations of the same width must agree: terms such as
    // k + (row - col) in upper banded storage wrap around in unsigned arithmetic before the
    // final sum brings them back into range.
    template <typename S, typename U>
    void check_signed_unsigned_agree()
    {
        static_assert(sizeof(S) == sizeof(U) && std::is_signed_v<S> && std::is_unsigned_v<U>);

        auto check_n = [](S n) {
            const U un = U(n);
            for(S col = 0; col < n; col++)
            {
                for(S row = 0; row < n; row++)
                {
                    const U urow = U(row), ucol = U(col);
                    if(row <= col)
                    {
                        ASSERT_EQ(rocblas_packed_triangle_upper_index(row, col),
                                  rocblas_packed_triangle_upper_index(urow, ucol))
                            << n << " " << row << " " << col;
                        ASSERT_EQ(rocblas_packed_triangle_index(true, n, row, col),
                                  rocblas_packed_triangle_index(true, un, urow, ucol));
                        ASSERT_EQ(rocblas_packed_triangle_index(true, true, n, col, row),
                                  rocblas_packed_triangle_index(true, true, un, ucol, urow));
                    }
                    if(row >= col)
                    {
                        ASSERT_EQ(rocblas_packed_triangle_lower_index(n, row, col),
                                  rocblas_packed_triangle_lower_index(un, urow, ucol))
                            << n << " " << row << " " << col;
                        ASSERT_EQ(rocblas_packed_triangle_index(false, n, row, col),
                                  rocblas_packed_triangle_index(false, un, urow, ucol));
                        ASSERT_EQ(rocblas_packed_triangle_index(false, true, n, col, row),
                                  rocblas_packed_triangle_index(false, true, un, ucol, urow));
                    }
                    for(S k = 0; k < n; k++)
                    {
                        const int64_t lda = int64_t(k) + 1;
                        if(row <= col && col - row <= k)
                        {
                            ASSERT_EQ(rocblas_banded_triangle_upper_index(lda, k, row, col),
                                      rocblas_banded_triangle_upper_index(lda, U(k), urow, ucol))
                                << n << " " << k << " " << row << " " << col;
                            ASSERT_EQ(
                                rocblas_banded_triangle_index(true, true, lda, k, col, row),
                                rocblas_banded_triangle_index(true, true, lda, U(k), ucol, urow));
                        }
                        if(row >= col && row - col <= k)
                        {
                            ASSERT_EQ(rocblas_banded_triangle_lower_index(lda, row, col),
                                      rocblas_banded_triangle_lower_index(lda, urow, ucol))
                                << n << " " << k << " " << row << " " << col;
                            ASSERT_EQ(
                                rocblas_banded_triangle_index(false, true, lda, k, col, row),
                                rocblas_banded_triangle_index(false, true, lda, U(k), ucol, urow));
                        }
                    }
                }
            }

            for(int64_t idx = 0; idx < int64_t(n) * (int64_t(n) + 1) / 2; idx++)
            {
                S srow, scol;
                U urow, ucol;
                rocblas_packed_triangle_upper_coords(idx, srow, scol);
                rocblas_packed_triangle_upper_coords(idx, urow, ucol);
                ASSERT_EQ(int64_t(srow), int64_t(urow)) << n << " " << idx;
                ASSERT_EQ(int64_t(scol), int64_t(ucol)) << n << " " << idx;
                for(bool is_upper : {true, false})
                {
                    rocblas_packed_triangle_coords(is_upper, n, idx, srow, scol);
                    rocblas_packed_triangle_coords(is_upper, un, idx, urow, ucol);
                    ASSERT_EQ(int64_t(srow), int64_t(urow)) << n << " " << is_upper << " " << idx;
                    ASSERT_EQ(int64_t(scol), int64_t(ucol)) << n << " " << is_upper << " " << idx;
                }
                rocblas_packed_triangle_lower_coords(n, idx, srow, scol);
                rocblas_packed_triangle_lower_coords(un, idx, urow, ucol);
                ASSERT_EQ(int64_t(srow), int64_t(urow)) << n << " " << idx;
                ASSERT_EQ(int64_t(scol), int64_t(ucol)) << n << " " << idx;
            }
        };

        for(S n = 1; n <= 24; n++)
            check_n(n);

        // Column boundaries of large matrices, where offsets exceed int32
        for(int64_t size : c_large_n)
        {
            const S n = S(size);
            for(S col : {S(0), S(1), S(n / 2), S(n - 2), S(n - 1)})
            {
                ASSERT_EQ(rocblas_packed_triangle_upper_index(S(0), col),
                          rocblas_packed_triangle_upper_index(U(0), U(col)))
                    << n << " " << col;
                ASSERT_EQ(rocblas_packed_triangle_lower_index(n, S(n - 1), col),
                          rocblas_packed_triangle_lower_index(U(n), U(n - 1), U(col)))
                    << n << " " << col;
            }
        }
    }

    TEST_P(quick_index_helpers, signed_and_unsigned_indices_agree)
    {
        check_signed_unsigned_agree<int32_t, uint32_t>();
        check_signed_unsigned_agree<int64_t, uint64_t>();
    }

    INSTANTIATE_STANDALONE_TEST_SUITE(quick_index_helpers);
}
