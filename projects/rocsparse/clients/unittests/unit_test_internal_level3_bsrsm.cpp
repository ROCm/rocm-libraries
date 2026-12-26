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
// Unit tests for the BSR triangular solve with multiple right hand sides
// (library/src/level3/bsrsm_device_large.h, bsrsm_device.h).
//
// FOCUS (AISPARSE-670): rocsparse_bsrsm_template_large.cpp carried three signed
// 32-bit product overflows in its launch grids. The fix forms each product in
// 64 bit, clamps it with rocsparse::get_grid_size_x and adds a grid-stride loop
// so the clamped grid still covers the whole iteration space:
//
//   1. the solve grid ((nrhs - 1) / NCOL + 1) * mb, which flattens a two
//      dimensional space (RHS panel, block row) onto grid.x and recovers BOTH
//      coordinates from the flattened index by dividing and remaindering against
//      mb -- so an undersized grid does not merely drop trailing work, it pairs
//      the wrong block row with the wrong RHS panel;
//   2. the transpose gather grid wfsize * nnzb (rocsparse::bsr_gather, shared
//      with bsrsv/AISPARSE-656);
//   3. the right hand side setup grid mb * block_dim
//      (rocsparse::bsrsm_copy_scale).
//
// Each clamp binds once the grid passes get_grid_size_x, (2^32 - 1) / blockDim.x:
// 4,194,303 solve blocks at 1024 threads up to 67,108,863 at 64. done_array is
// small at that point; X, mb * block_dim * nrhs values, is several GB. So this
// suite launches the three kernels DIRECTLY with deliberately undersized grids,
// which is exactly the situation the clamps create, and checks the full numerical
// output. Without the grid-stride loops the panels/elements past the first sweep
// keep their untouched input.
//
// The solve kernels come in two instantiations: the narrow one, one block per
// pair with 32 bit arithmetic, which the host launches when
// bsrsm_solve_needs_wide is false, and the WIDE grid-stride one. The full grid
// runs both; the undersized grids run WIDE; the solve_public_* tests shrink
// maxGridSize[0] and go through rocsparse_sbsrsm_solve, so they also check that
// the host selects WIDE whenever the grid is clamped. With trans_A = transpose
// they also run the bsr_gather launch and the transposed row map under the
// clamp.
//
// The solve problem is an 8 x 8 block-bidiagonal matrix of 2 x 2 blocks (16 scalar
// rows) with 100 right hand sides, so the whole footprint is a few tens of
// kilobytes and this runs on any GPU (including the 15 GB gfx1201). No memory
// guard: these tests always execute.
//
// TARGET: these are device headers, so this file builds into
// rocsparse-unit-test-device, NOT the host-only rocsparse-unit-test.
//

#include "unit_test_utils.hpp"

// ScopedMaxGridSizeX: shrinks handle->properties.maxGridSize[0], the limit
// get_grid_size_x clamps grid.x against.
#include "unit_test_grid_clamp.hpp"

#include "bsrsm_device.h"
#include "bsrsm_device_large.h"

#include "rocsparse.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

namespace
{
    using test_T = float;

    // The production launch picks NCOL = 16 columns per block and
    // M_ = max(4, fnp2(block_dim)) rows per column group, i.e. BLOCKSIZE 64 and
    // WFSIZE 4 for block_dim = 2.
    constexpr uint32_t bsrsm_ncols     = 16;
    constexpr uint32_t bsrsm_blocksize = 64;

    constexpr rocsparse_int bsrsm_mb        = 8;
    constexpr rocsparse_int bsrsm_block_dim = 2;
    constexpr rocsparse_int bsrsm_nrhs      = 100; // 7 panels of 16, the last partial
    constexpr rocsparse_int bsrsm_rows      = bsrsm_mb * bsrsm_block_dim;

    constexpr int64_t bsrsm_npanels = (bsrsm_nrhs - 1) / bsrsm_ncols + 1;
    constexpr int64_t bsrsm_blocks  = bsrsm_npanels * bsrsm_mb;

    // A is block bidiagonal with diagonal blocks I and off-diagonal blocks -I, so
    // the scalar system splits into block_dim independent chains of length mb. With
    // alpha = 1 and X(r, c) = c + 1 on entry:
    //
    //   lower: x(2i + k) - x(2i - 2 + k) = c + 1  =>  x(r, c) = (r / 2 + 1) * (c + 1)
    //   upper: x(2i + k) - x(2i + 2 + k) = c + 1  =>  x(r, c) = (mb - r / 2) * (c + 1)
    //
    // Both are exact floats for every value used here (at most 8 * 100), so the
    // expected result can be compared bit for bit.
    test_T expected_lower(rocsparse_int row, rocsparse_int col)
    {
        return static_cast<test_T>(row / bsrsm_block_dim + 1) * static_cast<test_T>(col + 1);
    }

    test_T expected_upper(rocsparse_int row, rocsparse_int col)
    {
        return static_cast<test_T>(bsrsm_mb - row / bsrsm_block_dim) * static_cast<test_T>(col + 1);
    }

    // BSR structure of A. `lower` selects the sub- or super-diagonal block. Column
    // indices stay ascending within a row, which is what both kernels expect: the
    // lower kernel walks the row forwards and stops at the diagonal, the upper
    // kernel walks it backwards and stops at the diagonal.
    void build_matrix(bool                        lower,
                      std::vector<rocsparse_int>& row_ptr,
                      std::vector<rocsparse_int>& col_ind,
                      std::vector<test_T>&        val,
                      std::vector<rocsparse_int>& map)
    {
        row_ptr.assign(1, 0);
        col_ind.clear();
        val.clear();

        for(rocsparse_int i = 0; i < bsrsm_mb; ++i)
        {
            const rocsparse_int off = lower ? (i - 1) : (i + 1);

            if(lower && off >= 0)
            {
                col_ind.push_back(off);
            }
            col_ind.push_back(i);
            if(!lower && off < bsrsm_mb)
            {
                col_ind.push_back(off);
            }

            row_ptr.push_back(static_cast<rocsparse_int>(col_ind.size()));
        }

        // Block values, row-major within each block (rocsparse_direction_row):
        // the diagonal block is the identity, the off-diagonal block is -I.
        val.assign(static_cast<size_t>(col_ind.size()) * bsrsm_block_dim * bsrsm_block_dim,
                   static_cast<test_T>(0));

        for(rocsparse_int i = 0; i < bsrsm_mb; ++i)
        {
            for(rocsparse_int j = row_ptr[i]; j < row_ptr[i + 1]; ++j)
            {
                const test_T diag
                    = (col_ind[j] == i) ? static_cast<test_T>(1) : static_cast<test_T>(-1);

                for(rocsparse_int b = 0; b < bsrsm_block_dim; ++b)
                {
                    val[static_cast<size_t>(j) * bsrsm_block_dim * bsrsm_block_dim
                        + b * bsrsm_block_dim + b]
                        = diag;
                }
            }
        }

        // Topological order of the dependency graph, which is what the analysis
        // phase produces: natural order for a lower triangular matrix, reversed for
        // an upper triangular one. A dependency always has a SMALLER map index than
        // its dependent, which is what makes the spin-wait deadlock-free.
        map.resize(bsrsm_mb);
        for(rocsparse_int i = 0; i < bsrsm_mb; ++i)
        {
            map[i] = lower ? i : (bsrsm_mb - 1 - i);
        }
    }

    // Run one of the two solve kernels on `grid_x` blocks and read X back. `grid_x`
    // is the caller's choice rather than the value bsrsm_solve_grid_size would
    // pick, so the grid-stride loop can be driven with far fewer blocks than the
    // flattened space needs.
    template <bool WIDE>
    void
        solve_on_grid(bool lower, int64_t grid_x, std::vector<test_T>& result, rocsparse_int& pivot)
    {
        std::vector<rocsparse_int> row_ptr;
        std::vector<rocsparse_int> col_ind;
        std::vector<test_T>        val;
        std::vector<rocsparse_int> map;
        build_matrix(lower, row_ptr, col_ind, val, map);

        // X is row major with ldx = nrhs, the layout bsrsm_solve_template_large
        // hands the kernel after transposing, and holds alpha * B on entry.
        std::vector<test_T> X(static_cast<size_t>(bsrsm_rows) * bsrsm_nrhs);
        for(rocsparse_int r = 0; r < bsrsm_rows; ++r)
        {
            for(rocsparse_int c = 0; c < bsrsm_nrhs; ++c)
            {
                X[static_cast<size_t>(r) * bsrsm_nrhs + c] = static_cast<test_T>(c + 1);
            }
        }

        rocsparse_ut::device_vector<rocsparse_int> d_row_ptr(row_ptr);
        rocsparse_ut::device_vector<rocsparse_int> d_col_ind(col_ind);
        rocsparse_ut::device_vector<test_T>        d_val(val);
        rocsparse_ut::device_vector<rocsparse_int> d_map(map);
        rocsparse_ut::device_vector<test_T>        d_X(X);
        rocsparse_ut::device_vector<int>           d_done(
            std::vector<int>(static_cast<size_t>(bsrsm_blocks), 0));
        rocsparse_ut::device_vector<rocsparse_int> d_pivot(
            std::vector<rocsparse_int>{std::numeric_limits<rocsparse_int>::max()});

        ASSERT_NE(d_row_ptr.ptr, nullptr);
        ASSERT_NE(d_col_ind.ptr, nullptr);
        ASSERT_NE(d_val.ptr, nullptr);
        ASSERT_NE(d_map.ptr, nullptr);
        ASSERT_NE(d_X.ptr, nullptr);
        ASSERT_NE(d_done.ptr, nullptr);
        ASSERT_NE(d_pivot.ptr, nullptr);

        if(lower)
        {
            hipLaunchKernelGGL(
                (rocsparse::
                     bsrsm_lower_large_kernel<bsrsm_blocksize, bsrsm_ncols, false, WIDE, test_T>),
                dim3(static_cast<uint32_t>(grid_x)),
                dim3(bsrsm_blocksize),
                0,
                0,
                bsrsm_mb,
                bsrsm_nrhs,
                d_row_ptr.ptr,
                d_col_ind.ptr,
                d_val.ptr,
                bsrsm_block_dim,
                d_X.ptr,
                bsrsm_nrhs,
                d_done.ptr,
                d_map.ptr,
                d_pivot.ptr,
                rocsparse_index_base_zero,
                rocsparse_diag_type_non_unit,
                rocsparse_direction_row);
        }
        else
        {
            hipLaunchKernelGGL(
                (rocsparse::
                     bsrsm_upper_large_kernel<bsrsm_blocksize, bsrsm_ncols, false, WIDE, test_T>),
                dim3(static_cast<uint32_t>(grid_x)),
                dim3(bsrsm_blocksize),
                0,
                0,
                bsrsm_mb,
                bsrsm_nrhs,
                d_row_ptr.ptr,
                d_col_ind.ptr,
                d_val.ptr,
                bsrsm_block_dim,
                d_X.ptr,
                bsrsm_nrhs,
                d_done.ptr,
                d_map.ptr,
                d_pivot.ptr,
                rocsparse_index_base_zero,
                rocsparse_diag_type_non_unit,
                rocsparse_direction_row);
        }

        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        result = rocsparse_ut::to_host(d_X);
        pivot  = rocsparse_ut::to_host(d_pivot)[0];
    }

    // Compare against the closed form solution and report the FIRST offending
    // (row, column) pair, so a failure names the coordinate that was skipped or
    // mispaired instead of drowning the log in 1600 expectations.
    void expect_exact_solution(bool lower, const std::vector<test_T>& got, int64_t grid_x)
    {
        ASSERT_EQ(static_cast<int64_t>(got.size()), static_cast<int64_t>(bsrsm_rows) * bsrsm_nrhs);

        for(rocsparse_int r = 0; r < bsrsm_rows; ++r)
        {
            for(rocsparse_int c = 0; c < bsrsm_nrhs; ++c)
            {
                const test_T value    = got[static_cast<size_t>(r) * bsrsm_nrhs + c];
                const test_T expected = lower ? expected_lower(r, c) : expected_upper(r, c);

                ASSERT_EQ(value, expected)
                    << "wrong solution at row " << r << ", rhs " << c << " ("
                    << (lower ? "lower" : "upper") << ", grid.x=" << grid_x
                    << ", flattened blocks=" << bsrsm_blocks << ", panels=" << bsrsm_npanels
                    << "). A grid smaller than the flattened space must be covered by the "
                       "kernel's grid-stride loop.";
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host-pure grid sizing (bsrsm_device_large.h).
// ---------------------------------------------------------------------------

TEST(internal_level3_bsrsm, num_blocks_is_computed_in_64_bit)
{
    EXPECT_EQ(rocsparse::bsrsm_num_blocks(0, 8, 16), 0);
    EXPECT_EQ(rocsparse::bsrsm_num_blocks(10, 1, 16), 10);
    EXPECT_EQ(rocsparse::bsrsm_num_blocks(10, 16, 16), 10);
    EXPECT_EQ(rocsparse::bsrsm_num_blocks(10, 17, 16), 20);

    // The configuration named in AISPARSE-670: 50,000 block rows and 700,000 right
    // hand sides give ((700000 - 1) / 16 + 1) * 50000 = 2,187,500,000 blocks, which
    // does not fit in the signed int32 the original expression evaluated it in.
    EXPECT_EQ(rocsparse::bsrsm_num_blocks(50000, 700000, 16), int64_t{2187500000});
    EXPECT_GT(rocsparse::bsrsm_num_blocks(50000, 700000, 16),
              int64_t{std::numeric_limits<int32_t>::max()});
}

TEST(internal_level3_bsrsm, solve_grid_size_clamps_to_whole_panels)
{
    constexpr int64_t max_grid_x = 2147483647;

    // Below the limit the grid is the full flattened space.
    EXPECT_EQ(rocsparse::bsrsm_solve_grid_size(1000, 16 * 8, 16, max_grid_x), 8000);

    // Above the limit it is clamped, and rounded DOWN to a whole number of RHS
    // panels so the kernels' stride stays a multiple of mb.
    EXPECT_EQ(rocsparse::bsrsm_solve_grid_size(1000, 16 * 8, 16, 2500), 2000);

    // mb alone above the limit: the grid is the limit itself, and the kernels
    // fall back to contiguous chunks of the flattened space.
    EXPECT_EQ(rocsparse::bsrsm_solve_grid_size(1000, 16 * 8, 16, 999), 999);

    // The overflowing configuration: 2,187,500,000 blocks clamped to the grid
    // limit, then trimmed to 42,949 whole panels of 50,000 block rows.
    EXPECT_EQ(rocsparse::bsrsm_solve_grid_size(50000, 700000, 16, max_grid_x),
              int64_t{42949} * 50000);
    EXPECT_LE(rocsparse::bsrsm_solve_grid_size(50000, 700000, 16, max_grid_x), max_grid_x);

    // Degenerate mb is not a division by zero.
    EXPECT_EQ(rocsparse::bsrsm_solve_grid_size(0, 8, 16, max_grid_x), 0);
}

TEST(internal_level3_bsrsm, solve_grid_size_is_a_multiple_of_mb_or_the_limit)
{
    // The kernels derive their stride as (gridDim.x / mb) * mb. If grid.x were not
    // a whole number of panels the stride would no longer pin a block to a single
    // row-map slot, and a block could wait on a done_array flag owned by a block
    // that has not been dispatched yet. A limit below mb gives the limit itself,
    // which the kernels walk in contiguous chunks.
    for(int64_t mb = 1; mb <= 37; ++mb)
    {
        for(int64_t max_grid_x = 1; max_grid_x <= 200; max_grid_x += 7)
        {
            const int64_t grid = rocsparse::bsrsm_solve_grid_size(mb, 16 * 5, 16, max_grid_x);
            if(max_grid_x < mb)
            {
                EXPECT_EQ(grid, max_grid_x) << "mb=" << mb << ", max_grid_x=" << max_grid_x;
            }
            else
            {
                EXPECT_EQ(grid % mb, 0) << "mb=" << mb << ", max_grid_x=" << max_grid_x;
                EXPECT_GE(grid, mb) << "mb=" << mb << ", max_grid_x=" << max_grid_x;
            }
            EXPECT_LE(grid, max_grid_x);
            EXPECT_LE(grid, rocsparse::bsrsm_num_blocks(mb, 16 * 5, 16));
        }
    }
}

// The host picks the narrow instantiation only when the grid covers every
// (RHS panel, block row) pair and every X offset fits in rocsparse_int.
TEST(internal_level3_bsrsm, solve_needs_wide_only_past_32_bit_or_clamped)
{
    const int64_t i32max = std::numeric_limits<int32_t>::max();
    // The narrow kernels use rocsparse_int offsets, which are int64_t with rocsparse_ILP64.
    const int64_t narrow_max = std::numeric_limits<rocsparse_int>::max();

    // Unclamped, small: narrow.
    EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(8, 2, 100, 16, 100, 56));
    EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(262144, 32, 1, 16, 1, 262144));

    // Clamped grid: wide, even though every offset is small.
    EXPECT_TRUE(rocsparse::bsrsm_solve_needs_wide(8, 2, 100, 16, 100, 55));
    EXPECT_TRUE(rocsparse::bsrsm_solve_needs_wide(8, 2, 100, 16, 100, 8));

    // X extent mb * block_dim * ldx at and just past INT32_MAX.
    EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(1, 1, 16, 16, i32max, 1));
    EXPECT_EQ(rocsparse::bsrsm_solve_needs_wide(1, 1, 16, 16, i32max + 1, 1),
              i32max + 1 > narrow_max);
    EXPECT_EQ(rocsparse::bsrsm_solve_needs_wide(65536, 32, 1024, 16, 1024, 65536 * 64),
              int64_t{65536} * 32 * 1024 > narrow_max);

    // A large ldx with a small nrhs (trans_X == transpose, caller's ldx).
    EXPECT_EQ(rocsparse::bsrsm_solve_needs_wide(262144, 8, 1, 16, 1024, 262144),
              int64_t{262144} * 8 * 1024 > narrow_max);

    // nrhs = INT32_MAX pads to 2^31 columns, but the largest col_X,
    // (134217728 - 1) * 16 + 15, is still 2^31 - 1, so the narrow kernels are fine.
    EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(1, 1, i32max, 16, i32max, 134217728));

    // The X extent does not fit in int32_t, and the grid is clamped anyway.
    EXPECT_TRUE(rocsparse::bsrsm_solve_needs_wide(
        50000,
        1,
        700000,
        16,
        700000,
        rocsparse::bsrsm_solve_grid_size(50000, 700000, 16, 2147483647)));
    EXPECT_EQ(rocsparse::bsrsm_solve_needs_wide(
                  50000, 1, 700000, 16, 700000, rocsparse::bsrsm_num_blocks(50000, 700000, 16)),
              int64_t{50000} * 700000 > narrow_max);

    if constexpr(sizeof(rocsparse_int) == sizeof(int64_t))
    {
        // mb * block_dim: 2^32 * (2^31 - 1) fits in int64_t, 2^32 * 2^31 does not.
        constexpr int64_t mb = int64_t{1} << 32;
        EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(mb, (int64_t{1} << 31) - 1, 1, 16, 1, mb));
        EXPECT_TRUE(rocsparse::bsrsm_solve_needs_wide(mb, int64_t{1} << 31, 1, 16, 1, mb));

        // X extent mb * block_dim * ldx: 2^62 * 1 fits in int64_t, 2^62 * 2 does not.
        EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(mb, int64_t{1} << 30, 1, 16, 1, mb));
        EXPECT_TRUE(rocsparse::bsrsm_solve_needs_wide(mb, int64_t{1} << 30, 1, 16, 2, mb));
    }

    // Degenerate sizes never need it.
    EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(0, 2, 100, 16, 100, 0));
    EXPECT_FALSE(rocsparse::bsrsm_solve_needs_wide(8, 2, 0, 16, 1, 0));
}

// ---------------------------------------------------------------------------
// Defect 1, end-to-end: the flattened solve grid-stride loop on the GPU.
// ---------------------------------------------------------------------------

// Control: the grid covers the whole flattened space. The narrow instantiation
// (one block per pair, 32 bit arithmetic) is what the host launches whenever the
// grid is not clamped; the WIDE one runs its stride loop exactly once here. Both
// must give the pre-existing result.
TEST(internal_level3_bsrsm, solve_lower_full_grid)
{
    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<false>(true, bsrsm_blocks, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(true, got, bsrsm_blocks);
}

TEST(internal_level3_bsrsm, solve_lower_full_grid_wide)
{
    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(true, bsrsm_blocks, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(true, got, bsrsm_blocks);
}

// Two RHS panels per sweep: 56 flattened blocks covered by 16, so four sweeps.
TEST(internal_level3_bsrsm, solve_lower_undersized_grid_two_panels)
{
    const int64_t grid_x = 2 * bsrsm_mb;
    ASSERT_LT(grid_x, bsrsm_blocks);

    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(true, grid_x, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(true, got, grid_x);
}

// The tightest grid that still strides: a single RHS panel, so all seven panels
// are reached only by striding. Also the case where gridDim.x == mb exactly.
TEST(internal_level3_bsrsm, solve_lower_undersized_grid_single_panel)
{
    const int64_t grid_x = bsrsm_mb;
    ASSERT_LT(grid_x, bsrsm_blocks);

    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(true, grid_x, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(true, got, grid_x);
}

// A grid that is NOT a whole number of RHS panels. bsrsm_solve_grid_size never
// produces one, but the kernels are launchable directly (this file does it), so
// the contract has to hold for any grid.x, and the failure mode is silent: the
// stride is rounded down to whole panels, so without a guard the ragged blocks
// past the last whole panel re-run (panel, block row) pairs that a lower numbered
// block already owns. The block body is NOT idempotent -- it reads its own X
// elements as the right hand side and overwrites them -- so a second visit
// corrupts the result.
TEST(internal_level3_bsrsm, solve_lower_ragged_grid_is_not_a_multiple_of_mb)
{
    const int64_t grid_x = 2 * bsrsm_mb + 3;
    ASSERT_LT(grid_x, bsrsm_blocks);
    ASSERT_NE(grid_x % bsrsm_mb, 0);

    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(true, grid_x, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(true, got, grid_x);
}

// Fewer blocks than mb, what bsrsm_solve_grid_size returns when mb alone
// exceeds the limit: the kernels walk contiguous chunks of the flattened space.
// 56 flattened blocks over 3 blocks, chunks of 19, 19 and 18.
TEST(internal_level3_bsrsm, solve_lower_undersized_grid_below_mb)
{
    const int64_t grid_x = 3;
    ASSERT_LT(grid_x, bsrsm_mb);

    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(true, grid_x, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(true, got, grid_x);
}

// The upper kernel carries the same flattened grid and the same reversed row map,
// so it gets the control plus the tightest undersized grid.
TEST(internal_level3_bsrsm, solve_upper_full_grid)
{
    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<false>(false, bsrsm_blocks, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(false, got, bsrsm_blocks);
}

TEST(internal_level3_bsrsm, solve_upper_full_grid_wide)
{
    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(false, bsrsm_blocks, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(false, got, bsrsm_blocks);
}

TEST(internal_level3_bsrsm, solve_upper_undersized_grid_single_panel)
{
    const int64_t grid_x = bsrsm_mb;
    ASSERT_LT(grid_x, bsrsm_blocks);

    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(false, grid_x, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(false, got, grid_x);
}

TEST(internal_level3_bsrsm, solve_upper_undersized_grid_two_panels)
{
    const int64_t grid_x = 2 * bsrsm_mb;
    ASSERT_LT(grid_x, bsrsm_blocks);

    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(false, grid_x, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(false, got, grid_x);
}

TEST(internal_level3_bsrsm, solve_upper_undersized_grid_below_mb)
{
    const int64_t grid_x = 3;
    ASSERT_LT(grid_x, bsrsm_mb);

    std::vector<test_T> got;
    rocsparse_int       pivot = 0;
    ASSERT_NO_FATAL_FAILURE(solve_on_grid<true>(false, grid_x, got, pivot));
    EXPECT_EQ(pivot, std::numeric_limits<rocsparse_int>::max());
    expect_exact_solution(false, got, grid_x);
}

// ---------------------------------------------------------------------------
// Defect 1 through the public API, with a forced clamp.
// ---------------------------------------------------------------------------
//
// The direct launches above pick the instantiation themselves. These run
// rocsparse_sbsrsm_solve with handle->properties.maxGridSize[0] shrunk, so the
// host's choice between the narrow kernels (one block per pair, 32 bit) and the
// WIDE ones is under test as well: a clamped grid launched on the narrow kernels
// leaves every RHS panel past the first sweep at alpha * B.
//
// Limits: 0 keeps the device limit (narrow path), 1 is below mb (a single block
// walks the whole flattened space as one chunk), 8 is exactly mb, 16 is two
// panels and 19 is ragged, rounded down to 16.

namespace
{
    constexpr int solve_clamp_limits[] = {0, 1, 8, 16, 19};

    struct bsrsm_public_objects
    {
        rocsparse_handle    handle = nullptr;
        rocsparse_mat_descr descr  = nullptr;
        rocsparse_mat_info  info   = nullptr;

        ~bsrsm_public_objects()
        {
            if(info != nullptr)
            {
                rocsparse_destroy_mat_info(info);
            }
            if(descr != nullptr)
            {
                rocsparse_destroy_mat_descr(descr);
            }
            if(handle != nullptr)
            {
                rocsparse_destroy_handle(handle);
            }
        }
    };

    // Solve through the public API and return X row major, as solve_on_grid does.
    // B(r, c) = c + 1 in the layout trans_X selects, and X starts poisoned.
    // `lower` is the stored triangle; with trans_A = transpose the solve is with
    // its transpose, which is the other triangle.
    void solve_public(bool                 lower,
                      rocsparse_operation  trans_A,
                      rocsparse_operation  trans_X,
                      int                  max_grid_x,
                      std::vector<test_T>& result)
    {
        std::vector<rocsparse_int> row_ptr;
        std::vector<rocsparse_int> col_ind;
        std::vector<test_T>        val;
        std::vector<rocsparse_int> map;
        build_matrix(lower, row_ptr, col_ind, val, map);

        const rocsparse_int nnzb  = static_cast<rocsparse_int>(col_ind.size());
        const bool          trans = (trans_X == rocsparse_operation_transpose);
        const rocsparse_int ld    = trans ? bsrsm_nrhs : bsrsm_rows;

        auto at = [&](rocsparse_int r, rocsparse_int c) {
            return trans ? static_cast<size_t>(r) * ld + c : static_cast<size_t>(c) * ld + r;
        };

        std::vector<test_T> B(static_cast<size_t>(bsrsm_rows) * bsrsm_nrhs);
        for(rocsparse_int r = 0; r < bsrsm_rows; ++r)
        {
            for(rocsparse_int c = 0; c < bsrsm_nrhs; ++c)
            {
                B[at(r, c)] = static_cast<test_T>(c + 1);
            }
        }

        rocsparse_ut::device_vector<rocsparse_int> d_row_ptr(row_ptr);
        rocsparse_ut::device_vector<rocsparse_int> d_col_ind(col_ind);
        rocsparse_ut::device_vector<test_T>        d_val(val);
        rocsparse_ut::device_vector<test_T>        d_B(B);
        rocsparse_ut::device_vector<test_T>        d_X(
            std::vector<test_T>(B.size(), static_cast<test_T>(-7)));

        ASSERT_NE(d_row_ptr.ptr, nullptr);
        ASSERT_NE(d_col_ind.ptr, nullptr);
        ASSERT_NE(d_val.ptr, nullptr);
        ASSERT_NE(d_B.ptr, nullptr);
        ASSERT_NE(d_X.ptr, nullptr);

        bsrsm_public_objects o;
        ASSERT_EQ(rocsparse_create_handle(&o.handle), rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_mat_descr(&o.descr), rocsparse_status_success);
        ASSERT_EQ(rocsparse_set_mat_fill_mode(
                      o.descr, lower ? rocsparse_fill_mode_lower : rocsparse_fill_mode_upper),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_mat_info(&o.info), rocsparse_status_success);

        size_t buffer_size = 0;
        ASSERT_EQ(rocsparse_sbsrsm_buffer_size(o.handle,
                                               rocsparse_direction_row,
                                               trans_A,
                                               trans_X,
                                               bsrsm_mb,
                                               bsrsm_nrhs,
                                               nnzb,
                                               o.descr,
                                               d_val.ptr,
                                               d_row_ptr.ptr,
                                               d_col_ind.ptr,
                                               bsrsm_block_dim,
                                               o.info,
                                               &buffer_size),
                  rocsparse_status_success);

        rocsparse_ut::device_vector<char> d_buffer(std::vector<char>(buffer_size + 1, 0));
        ASSERT_NE(d_buffer.ptr, nullptr);

        ASSERT_EQ(rocsparse_sbsrsm_analysis(o.handle,
                                            rocsparse_direction_row,
                                            trans_A,
                                            trans_X,
                                            bsrsm_mb,
                                            bsrsm_nrhs,
                                            nnzb,
                                            o.descr,
                                            d_val.ptr,
                                            d_row_ptr.ptr,
                                            d_col_ind.ptr,
                                            bsrsm_block_dim,
                                            o.info,
                                            rocsparse_analysis_policy_force,
                                            rocsparse_solve_policy_auto,
                                            d_buffer.ptr),
                  rocsparse_status_success);

        const test_T alpha = static_cast<test_T>(1);
        {
            std::unique_ptr<rocsparse_ut::ScopedMaxGridSizeX> clamp;
            if(max_grid_x > 0)
            {
                clamp = std::make_unique<rocsparse_ut::ScopedMaxGridSizeX>(o.handle, max_grid_x);
            }

            ASSERT_EQ(rocsparse_sbsrsm_solve(o.handle,
                                             rocsparse_direction_row,
                                             trans_A,
                                             trans_X,
                                             bsrsm_mb,
                                             bsrsm_nrhs,
                                             nnzb,
                                             &alpha,
                                             o.descr,
                                             d_val.ptr,
                                             d_row_ptr.ptr,
                                             d_col_ind.ptr,
                                             bsrsm_block_dim,
                                             o.info,
                                             d_B.ptr,
                                             ld,
                                             d_X.ptr,
                                             ld,
                                             rocsparse_solve_policy_auto,
                                             d_buffer.ptr),
                      rocsparse_status_success);
        }

        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        rocsparse_int pivot = 0;
        EXPECT_EQ(rocsparse_bsrsm_zero_pivot(o.handle, o.info, &pivot), rocsparse_status_success);

        const std::vector<test_T> X = rocsparse_ut::to_host(d_X);
        result.assign(X.size(), static_cast<test_T>(0));
        for(rocsparse_int r = 0; r < bsrsm_rows; ++r)
        {
            for(rocsparse_int c = 0; c < bsrsm_nrhs; ++c)
            {
                result[static_cast<size_t>(r) * bsrsm_nrhs + c] = X[at(r, c)];
            }
        }
    }

    void solve_public_all_limits(bool                lower,
                                 rocsparse_operation trans_A,
                                 rocsparse_operation trans_X)
    {
        const bool solved_lower = (lower != (trans_A == rocsparse_operation_transpose));

        for(int limit : solve_clamp_limits)
        {
            SCOPED_TRACE(::testing::Message() << "maxGridSize[0]=" << limit);

            const int64_t launched = rocsparse::bsrsm_solve_grid_size(
                bsrsm_mb, bsrsm_nrhs, bsrsm_ncols, (limit > 0) ? limit : bsrsm_blocks);

            std::vector<test_T> got;
            ASSERT_NO_FATAL_FAILURE(solve_public(lower, trans_A, trans_X, limit, got));
            ASSERT_NO_FATAL_FAILURE(expect_exact_solution(solved_lower, got, launched));
        }
    }
}

TEST(internal_level3_bsrsm, solve_public_lower_clamped)
{
    solve_public_all_limits(true, rocsparse_operation_none, rocsparse_operation_none);
}

TEST(internal_level3_bsrsm, solve_public_upper_clamped)
{
    solve_public_all_limits(false, rocsparse_operation_none, rocsparse_operation_none);
}

TEST(internal_level3_bsrsm, solve_public_lower_clamped_trans_X)
{
    solve_public_all_limits(true, rocsparse_operation_none, rocsparse_operation_transpose);
}

TEST(internal_level3_bsrsm, solve_public_upper_clamped_trans_X)
{
    solve_public_all_limits(false, rocsparse_operation_none, rocsparse_operation_transpose);
}

// trans_A = transpose runs the bsr_gather launch and the transposed row map and
// column indices under the clamp. The 15-block gather grid itself never binds
// here; the gather_* tests below cover its stride.
TEST(internal_level3_bsrsm, solve_public_lower_clamped_trans_A)
{
    solve_public_all_limits(true, rocsparse_operation_transpose, rocsparse_operation_none);
}

TEST(internal_level3_bsrsm, solve_public_upper_clamped_trans_A)
{
    solve_public_all_limits(false, rocsparse_operation_transpose, rocsparse_operation_none);
}

TEST(internal_level3_bsrsm, solve_public_lower_clamped_trans_A_trans_X)
{
    solve_public_all_limits(true, rocsparse_operation_transpose, rocsparse_operation_transpose);
}

TEST(internal_level3_bsrsm, solve_public_upper_clamped_trans_A_trans_X)
{
    solve_public_all_limits(false, rocsparse_operation_transpose, rocsparse_operation_transpose);
}

// ---------------------------------------------------------------------------
// Defect 2: the transpose gather (rocsparse::bsr_gather, shared with bsrsv).
// ---------------------------------------------------------------------------

namespace
{
    constexpr uint32_t      gather_wfsize    = 4;
    constexpr uint32_t      gather_dimy      = 64;
    constexpr rocsparse_int gather_block_dim = 2;
    constexpr rocsparse_int gather_nnzb      = 500;

    constexpr int64_t gather_full_grid = (gather_nnzb - 1) / gather_dimy + 1;

    // bsr_gather writes bsr_val_T[BSR_IND(j, bi, bj)] = bsr_val_A[BSR_IND(p, bj, bi)]
    // with BSR_IND_R(j, bi, bj) = block_dim * block_dim * j + bi * block_dim + bj,
    // i.e. it transposes each block while permuting the block order.
    void gather_on_grid(int64_t grid_x, std::vector<test_T>& result)
    {
        constexpr size_t block_elems = static_cast<size_t>(gather_block_dim) * gather_block_dim;

        std::vector<rocsparse_int> perm(gather_nnzb);
        std::vector<test_T>        A(static_cast<size_t>(gather_nnzb) * block_elems);
        for(rocsparse_int j = 0; j < gather_nnzb; ++j)
        {
            perm[j] = gather_nnzb - 1 - j;
            for(size_t q = 0; q < block_elems; ++q)
            {
                A[static_cast<size_t>(j) * block_elems + q]
                    = static_cast<test_T>(j * block_elems + q);
            }
        }

        rocsparse_ut::device_vector<rocsparse_int> d_perm(perm);
        rocsparse_ut::device_vector<test_T>        d_A(A);
        rocsparse_ut::device_vector<test_T>        d_T(
            std::vector<test_T>(A.size(), static_cast<test_T>(-1)));

        ASSERT_NE(d_perm.ptr, nullptr);
        ASSERT_NE(d_A.ptr, nullptr);
        ASSERT_NE(d_T.ptr, nullptr);

        hipLaunchKernelGGL(
            (rocsparse::
                 bsr_gather<gather_wfsize, gather_dimy, gather_block_dim, rocsparse_int, test_T>),
            dim3(static_cast<uint32_t>(grid_x)),
            dim3(gather_wfsize, gather_dimy),
            0,
            0,
            rocsparse_direction_row,
            gather_nnzb,
            d_perm.ptr,
            d_A.ptr,
            d_T.ptr,
            gather_block_dim);

        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        result = rocsparse_ut::to_host(d_T);
    }

    void expect_exact_gather(const std::vector<test_T>& got, int64_t grid_x)
    {
        constexpr rocsparse_int block_dim = gather_block_dim;

        for(rocsparse_int j = 0; j < gather_nnzb; ++j)
        {
            const rocsparse_int p = gather_nnzb - 1 - j;

            for(rocsparse_int bi = 0; bi < gather_block_dim; ++bi)
            {
                for(rocsparse_int bj = 0; bj < gather_block_dim; ++bj)
                {
                    const size_t dst = static_cast<size_t>(BSR_IND_R(j, bi, bj));
                    const size_t src = static_cast<size_t>(BSR_IND_R(p, bj, bi));

                    ASSERT_EQ(got[dst], static_cast<test_T>(src))
                        << "wrong gather at nnz " << j << ", block entry (" << bi << ", " << bj
                        << ") with grid.x=" << grid_x << " of " << gather_full_grid
                        << ". A clamped grid must be covered by the kernel's grid-stride loop.";
                }
            }
        }
    }
}

TEST(internal_level3_bsrsm, gather_full_grid)
{
    std::vector<test_T> got;
    ASSERT_NO_FATAL_FAILURE(gather_on_grid(gather_full_grid, got));
    expect_exact_gather(got, gather_full_grid);
}

TEST(internal_level3_bsrsm, gather_undersized_grid)
{
    constexpr int64_t grid_x = 2;
    static_assert(grid_x < gather_full_grid, "grid must be undersized");

    std::vector<test_T> got;
    ASSERT_NO_FATAL_FAILURE(gather_on_grid(grid_x, got));
    expect_exact_gather(got, grid_x);
}

TEST(internal_level3_bsrsm, gather_single_block_grid)
{
    std::vector<test_T> got;
    ASSERT_NO_FATAL_FAILURE(gather_on_grid(1, got));
    expect_exact_gather(got, 1);
}

// ---------------------------------------------------------------------------
// Defect 3: the right hand side setup (rocsparse::bsrsm_copy_scale).
// ---------------------------------------------------------------------------

namespace
{
    constexpr uint32_t      copy_blocksize = 1024; // the production instantiation
    constexpr int64_t       copy_rows      = 5000; // mb * block_dim
    constexpr rocsparse_int copy_ncols     = 3;

    constexpr int64_t copy_full_grid = (copy_rows - 1) / copy_blocksize + 1;

    void copy_scale_on_grid(int64_t grid_x, std::vector<test_T>& result)
    {
        const test_T alpha = static_cast<test_T>(2);

        std::vector<test_T> B(static_cast<size_t>(copy_rows) * copy_ncols);
        for(size_t i = 0; i < B.size(); ++i)
        {
            B[i] = static_cast<test_T>(i + 1);
        }

        rocsparse_ut::device_vector<test_T> d_B(B);
        rocsparse_ut::device_vector<test_T> d_X(
            std::vector<test_T>(B.size(), static_cast<test_T>(-1)));

        ASSERT_NE(d_B.ptr, nullptr);
        ASSERT_NE(d_X.ptr, nullptr);

        hipLaunchKernelGGL(
            (rocsparse::bsrsm_copy_scale<copy_blocksize, test_T>),
            dim3(static_cast<uint32_t>(grid_x)),
            dim3(copy_blocksize),
            0,
            0,
            copy_rows,
            copy_ncols,
            rocsparse::to_const_host_device_scalar(rocsparse_pointer_mode_host, &alpha),
            d_B.ptr,
            static_cast<int64_t>(copy_ncols),
            d_X.ptr,
            static_cast<int64_t>(copy_ncols),
            true);

        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        result = rocsparse_ut::to_host(d_X);
    }

    void expect_exact_copy(const std::vector<test_T>& got, int64_t grid_x)
    {
        ASSERT_EQ(static_cast<int64_t>(got.size()), copy_rows * copy_ncols);

        for(size_t i = 0; i < got.size(); ++i)
        {
            ASSERT_EQ(got[i], static_cast<test_T>(2 * (i + 1)))
                << "wrong copy at element " << i << " (row " << i / copy_ncols
                << ") with grid.x=" << grid_x << " of " << copy_full_grid
                << ". A clamped grid must be covered by the kernel's grid-stride loop.";
        }
    }
}

TEST(internal_level3_bsrsm, copy_scale_full_grid)
{
    std::vector<test_T> got;
    ASSERT_NO_FATAL_FAILURE(copy_scale_on_grid(copy_full_grid, got));
    expect_exact_copy(got, copy_full_grid);
}

TEST(internal_level3_bsrsm, copy_scale_undersized_grid)
{
    constexpr int64_t grid_x = 2;
    static_assert(grid_x < copy_full_grid, "grid must be undersized");

    std::vector<test_T> got;
    ASSERT_NO_FATAL_FAILURE(copy_scale_on_grid(grid_x, got));
    expect_exact_copy(got, grid_x);
}

TEST(internal_level3_bsrsm, copy_scale_single_block_grid)
{
    std::vector<test_T> got;
    ASSERT_NO_FATAL_FAILURE(copy_scale_on_grid(1, got));
    expect_exact_copy(got, 1);
}

// ---------------------------------------------------------------------------
// The leading dimension checks of rocsparse_Xbsrsm_solve.
// ---------------------------------------------------------------------------

// mb * block_dim = 2^31 does not fit in int32_t, so with trans_X = none and a
// 32-bit rocsparse_int every ldb is too small. The argument checks read only the handle,
// descr and alpha, so the matrix and vector pointers are placeholders that are
// never dereferenced. temp_buffer is null: if the ldb check let ldb through, the
// call would stop at the temp_buffer check instead of running the solve.
TEST(internal_level3_bsrsm, solve_rejects_ldb_below_mb_times_block_dim_past_int32)
{
    constexpr rocsparse_int mb        = 65536;
    constexpr rocsparse_int block_dim = 32768;
    static_assert(static_cast<int64_t>(mb) * block_dim > std::numeric_limits<int32_t>::max(),
                  "mb * block_dim must not fit in int32_t");

    bsrsm_public_objects o;
    ASSERT_EQ(rocsparse_create_handle(&o.handle), rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_mat_descr(&o.descr), rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_mat_info(&o.info), rocsparse_status_success);

    const test_T  alpha = static_cast<test_T>(1);
    test_T        placeholder_val[1]{};
    rocsparse_int placeholder_ind[1]{};

    EXPECT_EQ(rocsparse_sbsrsm_solve(o.handle,
                                     rocsparse_direction_row,
                                     rocsparse_operation_none,
                                     rocsparse_operation_none,
                                     mb,
                                     1,
                                     1,
                                     &alpha,
                                     o.descr,
                                     placeholder_val,
                                     placeholder_ind,
                                     placeholder_ind,
                                     block_dim,
                                     o.info,
                                     placeholder_val,
                                     1,
                                     placeholder_val,
                                     1,
                                     rocsparse_solve_policy_auto,
                                     nullptr),
              rocsparse_status_invalid_size);
}
