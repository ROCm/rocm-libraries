// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "../../shared/device_properties.h"
#include "rtc_realcomplex_gen.h"
#include "rtc_stockham_gen.h"
#include "rtc_transpose_gen.h"
#include "tree_node.h"
#include <gtest/gtest.h>
#include <stdexcept>

// A launch of more than 2^32 - 1 work items in grid x fails, so stockham_grid_y
// splits it over grid y.  The split must divide the block count exactly, since
// Stockham kernels do not skip spare blocks, and launches that already fit must
// stay unsplit so their kernels are generated exactly as before.  The real
// launches are too large for most GPUs, so check the decision directly.

static constexpr size_t max_items = std::numeric_limits<uint32_t>::max();

static hipDeviceProp_t prop_with_max_y(int max_y)
{
    hipDeviceProp_t prop{};
    prop.maxGridSize[1] = max_y;
    return prop;
}

static void expect_valid_split(size_t blocks, unsigned int wgs)
{
    const auto   prop = prop_with_max_y(65536);
    const size_t y    = stockham_grid_y(blocks, wgs, prop);
    EXPECT_GT(y, 1u);
    EXPECT_LE(y, 65536u);
    EXPECT_EQ(blocks % y, 0u) << blocks << " blocks split into " << y << " rows";
    EXPECT_LE(blocks / y * wgs, max_items) << blocks << " blocks split into " << y << " rows";
}

TEST(rocfft_internal, stockham_grid_y_leaves_launches_that_fit_unsplit)
{
    // no grid y limit at all: a launch that fits must not even look at it
    const hipDeviceProp_t prop{};
    EXPECT_EQ(stockham_grid_y(1, 64, prop), 1u);
    // 2^32 - 1 = 255 * 16843009 work items: exactly at the limit
    EXPECT_EQ(stockham_grid_y(16843009, 255, prop), 1u);
}

TEST(rocfft_internal, stockham_grid_y_splits_oversized_launches_exactly)
{
    // the reported 512^3 batch 128 case: 8388608 blocks of 512 threads
    expect_valid_split(8388608, 512);
    // one work item past the limit
    expect_valid_split(1u << 24, 256);
    // 2^24 + 1 = 97 * 257 * 673: the fewest rows that fit (2) do not divide
    // the block count, so a larger divisor has to be found
    expect_valid_split((1u << 24) + 1, 256);
}

TEST(rocfft_internal, stockham_grid_y_throws_when_no_split_fits)
{
    // 16777259 is prime, so no row count up to the grid y limit divides it;
    // plan creation must fail instead of launching an oversized grid
    EXPECT_THROW(stockham_grid_y(16777259, 256, prop_with_max_y(65536)), std::runtime_error);
}

TEST(rocfft_internal, stockham_grid_y_kernel_has_its_own_name)
{
    // kernels are cached by name: if a split kernel shared a name with the
    // unsplit one, a split launch could load the unsplit kernel and silently
    // skip blocks
    StockhamGeneratorSpecs specs(KIntType::U32,
                                 {8, 8},
                                 {},
                                 rocfft_precision_single,
                                 "gfx942",
                                 64,
                                 PrintScheme(CS_KERNEL_STOCKHAM_BLOCK_CC));
    auto                   split_specs = specs;
    split_specs.grid_y                 = true;

    auto name = [](const StockhamGeneratorSpecs& s) {
        return stockham_rtc_kernel_name(s,
                                        s,
                                        CS_KERNEL_STOCKHAM_BLOCK_CC,
                                        -1,
                                        rocfft_precision_single,
                                        rocfft_placement_inplace,
                                        rocfft_array_type_complex_interleaved,
                                        rocfft_array_type_complex_interleaved,
                                        true,
                                        0,
                                        0,
                                        false,
                                        FORCE_OFF_OR_NOT_SUPPORT,
                                        DISABLE_BOTH,
                                        NONE,
                                        CallbackType::NONE,
                                        BFT_NONE,
                                        PPT_NONE,
                                        {},
                                        std::nullopt,
                                        std::nullopt);
    };
    EXPECT_NE(name(specs), name(split_specs));
}

static hipDeviceProp_t prop_with_grid(int max_x, int max_y, int max_z)
{
    hipDeviceProp_t prop{};
    prop.maxThreadsDim[0]   = 1024;
    prop.maxThreadsDim[1]   = 1024;
    prop.maxThreadsDim[2]   = 1024;
    prop.maxThreadsPerBlock = 1024;
    prop.maxGridSize[0]     = max_x;
    prop.maxGridSize[1]     = max_y;
    prop.maxGridSize[2]     = max_z;
    return prop;
}

TEST(rocfft_internal, fits_3d_grid_checks_both_grid_and_work_item_limits)
{
    const auto prop = prop_with_grid(2147483647, 65535, 65535);
    const dim3 blk{32, 16, 1};

    EXPECT_TRUE(fits_3d_grid(2, 1, 65535, blk, prop));
    EXPECT_FALSE(fits_3d_grid(2, 1, 65536, blk, prop));
    EXPECT_FALSE(fits_3d_grid(2, 65536, 1, blk, prop));
    // 134217727 * 32 = 2^32 - 32 <= UINT32_MAX; 134217728 * 32 = 2^32 > UINT32_MAX
    EXPECT_TRUE(fits_3d_grid(134217727, 1, 1, blk, prop));
    EXPECT_FALSE(fits_3d_grid(134217728, 1, 1, blk, prop));
}

TEST(rocfft_internal, flat_block_grid_packs_1d_2d_and_3d_within_limits)
{
    const auto prop = prop_with_grid(2147483647, 65535, 65535);
    const dim3 blk{32, 16, 1}; // max_x = floor((2^32 - 1) / 32) = 134217727

    // AIFFT-637 reported cases fit in 1D once computed in blocks without 32-bit overflow
    const auto r2c_grid = flat_block_grid(3ull * 5592406ull, {16, 16, 1}, prop);
    EXPECT_EQ(r2c_grid.x, 16777218u);
    EXPECT_EQ(r2c_grid.y, 1u);
    EXPECT_EQ(r2c_grid.z, 1u);
    EXPECT_NO_THROW(launch_limits_check("r2c", r2c_grid, {16, 16, 1}, prop));

    const auto c2r_grid = flat_block_grid(2ull * 5703808ull, blk, prop);
    EXPECT_EQ(c2r_grid.x, 11407616u);
    EXPECT_EQ(c2r_grid.y, 1u);
    EXPECT_EQ(c2r_grid.z, 1u);
    EXPECT_NO_THROW(launch_limits_check("c2r", c2r_grid, blk, prop));

    // Exceeds 1D work-item limit (prime block count): spills cleanly into Y
    const size_t prime_2d = 134217757ull; // > 134217727, prime
    const auto   g2d      = flat_block_grid(prime_2d, blk, prop);
    EXPECT_GT(g2d.y, 1u);
    EXPECT_EQ(g2d.z, 1u);
    EXPECT_GE(static_cast<size_t>(g2d.x) * g2d.y * g2d.z, prime_2d);
    EXPECT_NO_THROW(launch_limits_check("spill_2d", g2d, blk, prop));

    // Exceeds 2D capacity (max_x * max_y): spills cleanly into Z
    const size_t huge_3d = 134217727ull * 65535ull + 17ull;
    const auto   g3d     = flat_block_grid(huge_3d, blk, prop);
    EXPECT_GT(g3d.y, 1u);
    EXPECT_GT(g3d.z, 1u);
    EXPECT_GE(static_cast<size_t>(g3d.x) * g3d.y * g3d.z, huge_3d);
    EXPECT_NO_THROW(launch_limits_check("spill_3d", g3d, blk, prop));

    // Exceeds 3D capacity (tiny synthetic limits): throws
    const auto tiny = prop_with_grid(10, 4, 3);
    EXPECT_NO_THROW(flat_block_grid(120, {1, 1, 1}, tiny));
    EXPECT_THROW(flat_block_grid(121, {1, 1, 1}, tiny), std::runtime_error);
}

TEST(rocfft_internal, transpose_launch_grid_selects_expected_mode)
{
    const auto prop = prop_with_grid(2147483647, 65535, 65535);
    const dim3 blk{32, 16, 1}; // max_x = 134217727

    // Natural 3-D grid fits -> Grid3D
    const auto g3d = transpose_launch_grid(2, 3, 65535, blk, prop);
    EXPECT_EQ(g3d.mode, TransposeGridMode::Grid3D);
    EXPECT_EQ(g3d.gridDim.x, 2u);
    EXPECT_EQ(g3d.gridDim.y, 3u);
    EXPECT_EQ(g3d.gridDim.z, 65535u);

    // AIFFT-637 reported cases exceed 3-D grid Z limit, fit in 1-D grid X -> Grid1D
    const auto r2c = transpose_launch_grid(1, 3, 5592406, {16, 16, 1}, prop);
    EXPECT_EQ(r2c.mode, TransposeGridMode::Grid1D);
    EXPECT_EQ(r2c.gridDim.x, 16777218u);
    EXPECT_EQ(r2c.gridDim.y, 1u);
    EXPECT_EQ(r2c.gridDim.z, 1u);

    const auto c2r = transpose_launch_grid(2, 1, 5703808, blk, prop);
    EXPECT_EQ(c2r.mode, TransposeGridMode::Grid1D);
    EXPECT_EQ(c2r.gridDim.x, 11407616u);
    EXPECT_EQ(c2r.gridDim.y, 1u);
    EXPECT_EQ(c2r.gridDim.z, 1u);

    // Spills into Y while launch block count <= UINT32_MAX -> GridFlat32
    const auto flat32 = transpose_launch_grid(1, 1, 134217757ull, blk, prop);
    EXPECT_EQ(flat32.mode, TransposeGridMode::GridFlat32);
    EXPECT_GT(flat32.gridDim.y, 1u);
    EXPECT_EQ(flat32.gridDim.z, 1u);
    EXPECT_LE(static_cast<size_t>(flat32.gridDim.x) * flat32.gridDim.y * flat32.gridDim.z,
              static_cast<size_t>(std::numeric_limits<uint32_t>::max()));

    // Exact UINT32_MAX boundary vs UINT32_MAX + 1 -> GridFlat32 vs GridFlat64
    const auto boundary_prop = prop_with_grid(65536, 65536, 65535);
    // 65535 * 65535 = 4294836225 <= UINT32_MAX -> GridFlat32
    const auto at_u32 = transpose_launch_grid(1, 1, 65535ull * 65535ull, {1, 1, 1}, boundary_prop);
    EXPECT_EQ(at_u32.mode, TransposeGridMode::GridFlat32);
    // 65536 * 65536 = 2^32 > UINT32_MAX -> GridFlat64
    const auto past_u32
        = transpose_launch_grid(1, 1, 65536ull * 65536ull, {1, 1, 1}, boundary_prop);
    EXPECT_EQ(past_u32.mode, TransposeGridMode::GridFlat64);
    // Also spills into Z past UINT32_MAX -> GridFlat64
    const auto flat64_z = transpose_launch_grid(1, 1, 134217727ull * 65535ull + 17ull, blk, prop);
    EXPECT_EQ(flat64_z.mode, TransposeGridMode::GridFlat64);
    EXPECT_GT(flat64_z.gridDim.z, 1u);
}

TEST(rocfft_internal, flattened_transpose_kernels_have_distinct_names)
{
    const auto modes = {TransposeGridMode::Grid3D,
                        TransposeGridMode::Grid1D,
                        TransposeGridMode::GridFlat32,
                        TransposeGridMode::GridFlat64};

    std::set<std::string> rc_names;
    for(auto mode : modes)
    {
        RealComplexEvenTransposeSpecs rc{{KIntType::U32,
                                          CS_KERNEL_R_TO_CMPLX_TRANSPOSE,
                                          2,
                                          2,
                                          rocfft_precision_single,
                                          rocfft_array_type_complex_interleaved,
                                          rocfft_array_type_hermitian_interleaved,
                                          CallbackType::NONE,
                                          {},
                                          {},
                                          mode == TransposeGridMode::Grid3D},
                                         mode};
        const auto                    name = realcomplex_even_transpose_rtc_kernel_name(rc);
        EXPECT_TRUE(rc_names.insert(name).second) << "duplicate name " << name;
    }

    std::set<std::string> tr_names;
    for(auto mode : modes)
    {
        TransposeSpecs tr{KIntType::U32,
                          64,
                          16,
                          2,
                          rocfft_precision_single,
                          rocfft_array_type_complex_interleaved,
                          rocfft_array_type_complex_interleaved,
                          0,
                          -1,
                          false,
                          false,
                          CallbackType::NONE,
                          {},
                          {},
                          mode};
        const auto     name = transpose_rtc_kernel_name(tr);
        EXPECT_TRUE(tr_names.insert(name).second) << "duplicate name " << name;
    }
}
