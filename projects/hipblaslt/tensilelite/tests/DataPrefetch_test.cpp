// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The GL2 prefetch that a gfx1250 launch asks for (DataPrefetch.hpp): which work-groups start
// first, the regions of A and B they read, and when a launch gets a prefetch at all. No GPU.

#include <gtest/gtest.h>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/DataPrefetch.hpp>

#include <origami/streamk.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>

using namespace TensileLite;
using DataPrefetch::Grid;
using DataPrefetch::kLine;
using DataPrefetch::kMaxHeight;
using DataPrefetch::kMaxWidth;
using DataPrefetch::Mode;
using DataPrefetch::Operand;
using DataPrefetch::parseMode;
using DataPrefetch::Region;
using DataPrefetch::Regions;
using DataPrefetch::regions;

namespace
{
    constexpr size_t KB = 1024;

    // Only the address is used. It is a multiple of kLine.
    char const* const matrix = reinterpret_cast<char const*>(uintptr_t(1) << 40);

    size_t offset(Region const& r, void const* base = matrix)
    {
        return static_cast<char const*>(r.address) - static_cast<char const*>(base);
    }

    // Why HIP rejects a region (validateDynDataPrefetchConfig), or how it leaves its matrix; empty
    // if it is fine. The numbers are those of HIP, not the constants under test.
    std::string regionError(Region const& r, Operand const& op)
    {
        auto const address = reinterpret_cast<uintptr_t>(r.address);
        auto const begin   = reinterpret_cast<uintptr_t>(op.base);
        if(address == 0 || address % 256 != 0)
            return "address: null or not a multiple of 256";
        if(r.width == 0 || r.width % 256 != 0 || r.width > 512 * KB)
            return "width: not a multiple of 256 up to 512 KB";
        if(r.stride == 0 || r.stride % 256 != 0 || r.stride < r.width
           || r.stride / 256 > (1 << 24) - 1)
            return "stride: not a multiple of 256, less than the width or too large";
        if(r.height == 0 || r.height > 65536)
            return "height: not 1 to 65536";
        if(address < begin)
            return "starts before the matrix";

        // Every burst inside one matrix, or inside all of them if there is no gap.
        size_t const matrixBytes = (op.rows - 1) * op.stride + op.rowBytes;
        bool const   gap         = op.batches > 1 && op.batchStride != op.rows * op.stride;
        size_t const pitch       = gap && op.batchStride > 0 ? op.batchStride : SIZE_MAX;
        size_t const end = gap ? matrixBytes : matrixBytes + (op.batches - 1) * op.batchStride;
        for(size_t i = 0; i < r.height; ++i)
        {
            size_t const start = address - begin + i * r.stride;
            if(start % pitch + r.width > end || (gap && start / pitch >= op.batches))
                return "burst " + std::to_string(i) + " leaves its matrix";
        }
        return "";
    }

    // Every region of the tests below goes through the check.
    Region regionOf(Mode mode, Operand const& op)
    {
        Region const r = regions(mode, op, op)[0];
        if(r.height > 0)
        {
            EXPECT_EQ(regionError(r, op), "");
        }
        return r;
    }

    // rows x K elements of 2 bytes, all of whose rows the first batch reads.
    Operand bf16(size_t rows, size_t K, size_t ld, size_t firstK, char const* base = matrix)
    {
        return {base, rows, K * 2, ld * 2, rows, std::min(K, firstK) * 2};
    }

    void expectRegion(Region const& r, size_t stride, size_t width, size_t height)
    {
        EXPECT_EQ(r.stride, stride);
        EXPECT_EQ(r.width, width);
        EXPECT_EQ(r.height, height);
    }

    // The first tiles of a GEMM that is no batch.
    Grid firstOfOne(size_t count, Grid tiles, Grid tileSize, Grid cluster, int wgm)
    {
        auto const first = DataPrefetch::firstTiles(count, tiles, 1, 1, tileSize, cluster, wgm);
        EXPECT_EQ(first.batches, 1u);
        return first.last;
    }

    // The tile that DefaultWGM gives to work-group id of a linear launch, which counts M first.
    Grid linearTile(size_t id, Grid grid, int wgm)
    {
        Grid const wg{id % grid.m, id / grid.m};
        if(wgm >= -1 && wgm <= 1)
            return wg;
        size_t const h     = std::abs(wgm);
        auto const   remap = [h](size_t first, size_t second, size_t firsts, size_t seconds) {
            size_t const band   = second / h;
            size_t const serial = first + second % h * firsts;
            size_t const cross  = std::min(h, seconds - band * h);
            return std::pair{serial / cross, serial % cross + band * h};
        };
        auto const [first, second]
            = wgm > 0 ? remap(wg.m, wg.n, grid.m, grid.n) : remap(wg.n, wg.m, grid.n, grid.m);
        return wgm > 0 ? Grid{first, second} : Grid{second, first};
    }

    // The cluster that ClusterAIDRemap gives to dispatch id with one GL2 in the partition.
    Grid remappedCluster(size_t id, Grid grid, int wgm, bool tall)
    {
        if(wgm >= -1 && wgm <= 1)
            return tall ? Grid{id / grid.n, id % grid.n} : Grid{id % grid.m, id / grid.m};
        size_t const h      = std::abs(wgm);
        size_t const across = wgm > 0 ? grid.n : grid.m;
        size_t const along  = wgm > 0 ? grid.m : grid.n;
        size_t const band   = id / (h * along);
        size_t const rest   = id % (h * along);
        size_t const cross  = std::min(h, across - band * h);
        size_t const p      = band * h + rest % cross;
        size_t const q      = rest / cross;
        return wgm > 0 ? Grid{q, p} : Grid{p, q};
    }
}

TEST(DataPrefetch, ValuesOfTheVariable)
{
    EXPECT_EQ(parseMode("0"), Mode::Off);
    EXPECT_EQ(parseMode("1"), Mode::OneD);
    EXPECT_EQ(parseMode("2"), Mode::TwoD);
    for(auto bad : {"", "3", "-1", "01", "10", " 1", "1 ", "1.0", "1d", "2d", "2D", "on"})
        EXPECT_EQ(parseMode(bad), std::nullopt) << bad;
}

// The box around the first count work-groups of a linear launch: without slack, except that a
// negative WorkGroupMapping takes all of N.
TEST(DataPrefetch, FirstTilesOfALinearLaunch)
{
    for(Grid grid : {Grid{26, 19}, Grid{17, 45}, Grid{2819, 19}, Grid{3, 200}, Grid{1, 9}})
        for(int wgm : {-1, 0, 1, 2, 8, 16, 32, -2, -16})
            for(size_t count : {1, 7, 31, 32, 33, 256, 300, 512})
            {
                SCOPED_TRACE(::testing::Message() << grid.m << "x" << grid.n << " WGM " << wgm
                                                  << ", " << count << " work-groups");
                Grid box{0, 0};
                for(size_t id = 0; id < std::min(count, grid.m * grid.n); ++id)
                {
                    Grid const tile = linearTile(id, grid, wgm);
                    box             = {std::max(box.m, tile.m + 1), std::max(box.n, tile.n + 1)};
                }
                Grid const got = firstOfOne(count, grid, {256, 256}, {1, 1}, wgm);
                if(wgm < -1)
                {
                    ASSERT_LE(box.m, got.m);
                    ASSERT_LE(got.m, std::min(grid.m, box.m - wgm));
                    ASSERT_EQ(got.n, grid.n);
                }
                else
                {
                    ASSERT_EQ(got.m, box.m);
                    ASSERT_EQ(got.n, box.n);
                }
            }
}

// The library does not record ClusterAIDMapping, so both cluster orders have to be covered.
TEST(DataPrefetch, FirstTilesOfAClusterLaunch)
{
    constexpr Grid tileSize{256, 320};
    for(Grid tiles : {Grid{28, 27}, Grid{31, 23}, Grid{2112, 24}, Grid{7, 340}})
        for(Grid cluster : {Grid{2, 1}, Grid{1, 4}, Grid{4, 2}, Grid{4, 4}})
            for(int wgm : {1, 4, 8, 32, -4})
                for(size_t resident : {64, 256, 512})
                {
                    SCOPED_TRACE(::testing::Message()
                                 << tiles.m << "x" << tiles.n << " tiles, ClusterDim " << cluster.m
                                 << "x" << cluster.n << ", WGM " << wgm << ", " << resident
                                 << " work-groups");
                    bool const tall = tiles.m * tileSize.m > tiles.n * tileSize.n;
                    Grid const grid{CeilDivide(tiles.m, cluster.m), CeilDivide(tiles.n, cluster.n)};
                    Grid const got = firstOfOne(resident, tiles, tileSize, cluster, wgm);
                    size_t const count
                        = std::min(grid.m * grid.n, resident / (cluster.m * cluster.n));
                    for(size_t id = 0; id < count; ++id)
                        for(Grid c :
                            {Grid{id % grid.m, id / grid.m}, remappedCluster(id, grid, wgm, tall)})
                        {
                            ASSERT_LE(std::min(tiles.m, (c.m + 1) * cluster.m), got.m);
                            ASSERT_LE(std::min(tiles.n, (c.n + 1) * cluster.n), got.n);
                        }
                }
}

TEST(DataPrefetch, FirstTilesAreAllOfThemWhenTheyFit)
{
    Grid const got = firstOfOne(256, {16, 16}, {192, 112}, {4, 4}, 1);
    EXPECT_EQ(got.m, 16u);
    EXPECT_EQ(got.n, 16u);
}

// Work-group id of a linear launch works on GEMM id / (tiles * GSU) of the batch.
TEST(DataPrefetch, FirstTilesOfABatch)
{
    for(Grid grid : {Grid{1, 1}, Grid{3, 5}, Grid{16, 16}, Grid{40, 9}})
        for(size_t batches : {1, 2, 7, 300})
            for(size_t gsu : {1, 2})
                for(size_t count : {1, 14, 15, 16, 31, 256, 512, 100000})
                {
                    SCOPED_TRACE(::testing::Message()
                                 << batches << " x " << grid.m << "x" << grid.n << " tiles, GSU "
                                 << gsu << ", " << count << " work-groups");
                    size_t const perGemm = grid.m * grid.n * gsu;
                    size_t const launch  = perGemm * batches;
                    size_t const last    = (std::min(count, launch) - 1) / perGemm;
                    Grid         box{0, 0}; // of the last GEMM they reach
                    for(size_t id = last * perGemm; id < std::min(count, launch); ++id)
                    {
                        Grid const tile = linearTile(id % perGemm % (grid.m * grid.n), grid, 8);
                        box = {std::max(box.m, tile.m + 1), std::max(box.n, tile.n + 1)};
                    }
                    auto const got = DataPrefetch::firstTiles(
                        count, grid, batches, gsu, {256, 256}, {1, 1}, 8);
                    ASSERT_EQ(got.batches, last + 1);
                    ASSERT_EQ(got.last.m, box.m);
                    ASSERT_EQ(got.last.n, box.n);
                }
}

// DepthU 256, two tiles: one burst per row would cover the whole row up to K = 512.
TEST(DataPrefetch, KOfTwoTilesIsOneRangeInBothForms)
{
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        Region const r = regionOf(mode, bf16(5000, 512, 512, 512));
        EXPECT_EQ(offset(r), 0u);
        expectRegion(r, 500 * KB, 500 * KB, 10);
    }
}

TEST(DataPrefetch, LongerKSeparatesTheForms)
{
    // K = 513, padded to 640: rows of 1280 bytes, of which two tiles are 1024.
    Operand const op = bf16(4000, 513, 640, 512);
    expectRegion(regionOf(Mode::OneD, op), 1999 * kLine, 1999 * kLine, 10);
    expectRegion(regionOf(Mode::TwoD, op), 1280, 1024, 4000);
}

// Small matrices are loaded whole, whatever the first work-groups read of them.
TEST(DataPrefetch, WholeMatrixUpTo4MB)
{
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        // 4096 rows of 1 KB, of which 10 are read first. No row at all for the other transposes.
        for(size_t firstRows : {10, 0})
        {
            Operand op   = bf16(4096, 512, 512, 128);
            op.firstRows = firstRows;
            expectRegion(regionOf(mode, op), 512 * KB, 512 * KB, 8);
        }

        // One line more: 3277 rows of 1280 bytes.
        Operand line = bf16(3277, 640, 640, 128);
        EXPECT_EQ(line.rows * line.stride, 4096 * KB + kLine);
        line.firstRows = 10;
        expectRegion(regionOf(mode, line), 12800, 12800, 1);
        line.firstRows = 0;
        EXPECT_EQ(regionOf(mode, line).height, 0u);

        // All of A, 320 KB, and the first 64 rows of 8 MB of B.
        Operand a       = bf16(160, 1024, 1024, 512);
        Operand b       = bf16(4096, 1024, 1024, 512);
        a.firstRows     = 32;
        b.firstRows     = 64;
        Regions const r = regions(mode, a, b);
        expectRegion(r[0], 320 * KB, 320 * KB, 1);
        expectRegion(r[1], 128 * KB, 128 * KB, 1);
    }
}

// The first rows of a larger matrix are one burst in the 2-D form as well if they fit into one,
// however little of them two tiles are.
TEST(DataPrefetch, FirstRowsUpTo512KBAreOneBurstInBothForms)
{
    // From row to row 1 KB, of which two tiles are 512 bytes.
    Operand op   = bf16(5000, 500, 512, 256);
    op.firstRows = 512;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        expectRegion(regionOf(mode, op), 512 * KB, 512 * KB, 1);
    op.firstRows = 513;
    expectRegion(regionOf(Mode::TwoD, op), KB, 512, 513);

    // 683 rows of 768 bytes are one line more than 512 KB.
    Operand line   = bf16(6000, 384, 384, 128);
    line.firstRows = 683;
    EXPECT_EQ(line.firstRows * line.stride, 512 * KB + kLine);
    expectRegion(regionOf(Mode::TwoD, line), 768, 256, 683);
    line.firstRows = 682;
    expectRegion(regionOf(Mode::TwoD, line), 682 * 768, 682 * 768, 1);

    // The padding counts: 800 KB of data in 4097 KB. The last row holds less than a line.
    expectRegion(regionOf(Mode::TwoD, bf16(4097, 100, 512, 128)), KB, 256, 4096);

    // 512 KB from an address within a line: that line stays out.
    expectRegion(
        regionOf(Mode::TwoD, bf16(512, 512, 512, 256, matrix + 2)), 2047 * kLine, 2047 * kLine, 1);
}

// Each matrix gets the form that suits its own rows.
TEST(DataPrefetch, OneMatrixWholeAndTheOtherByRow)
{
    // From row to row 2 KB, of which two tiles are 1 KB: 4 MB and 8 MB.
    Operand const small = bf16(2048, 1024, 1024, 512);
    Operand const large = bf16(4096, 1024, 1024, 512);
    Regions const r     = regions(Mode::TwoD, small, large);
    expectRegion(r[0], 512 * KB, 512 * KB, 8);
    expectRegion(r[1], 2 * KB, KB, 4096);
    Regions const swapped = regions(Mode::TwoD, large, small);
    expectRegion(swapped[0], 2 * KB, KB, 4096);
    expectRegion(swapped[1], 512 * KB, 512 * KB, 8);
}

// A burst holds 512 KB: of rows that are read in full and are longer, the first 512 KB each.
TEST(DataPrefetch, RowsLongerThanABurst)
{
    // K = 300000, 600000 bytes, padded to 300032.
    Operand const op = bf16(10, 300000, 300032, 300000);
    expectRegion(regionOf(Mode::TwoD, op), 300032 * 2, 512 * KB, 10);
    // Six of them are 3.4 MB, which is loaded whole.
    expectRegion(
        regionOf(Mode::TwoD, bf16(6, 300000, 300032, 300000)), 2009 * kLine, 2009 * kLine, 7);
    // Rows of up to 512 KB are one range.
    expectRegion(
        regionOf(Mode::TwoD, bf16(10, 256 * KB, 256 * KB, 256 * KB)), 512 * KB, 512 * KB, 10);
    // From row to row not a multiple of 256 bytes: one range, as for short rows.
    expectRegion(
        regionOf(Mode::TwoD, bf16(10, 300000, 300000, 300000)), 1953 * kLine, 1953 * kLine, 12);
}

// Between bursts, the padding of a short K stays out once it is a whole line.
TEST(DataPrefetch, PaddedRowsOfAShortK)
{
    Operand const op = bf16(5000, 128, 512, 512);
    expectRegion(regionOf(Mode::OneD, op), 1999 * kLine, 1999 * kLine, 10);
    expectRegion(regionOf(Mode::TwoD, op), KB, 256, 5000);
}

// A row pitch that is not a multiple of 256 bytes cannot be expressed.
TEST(DataPrefetch, UnalignedPitchFallsBackToOneRange)
{
    Region const r = regionOf(Mode::TwoD, bf16(2500, 1000, 1000, 512));
    expectRegion(r, 1953 * kLine, 1953 * kLine, 10); // the whole lines in 5000000 bytes

    // 600000 bytes: only the 1-D form needs a first burst of 512 KB and drops the rest for it.
    Operand const op = bf16(300, 1000, 1000, 512);
    expectRegion(regionOf(Mode::OneD, op), 512 * KB, 512 * KB, 1);
    expectRegion(regionOf(Mode::TwoD, op), 1171 * kLine, 1171 * kLine, 2);
}

// 2-D, K = 700 and DepthU 345: 690 elements round up to 1536 bytes, more than the 1400 of a row.
TEST(DataPrefetch, LastRowMayNotPassTheEnd)
{
    expectRegion(regionOf(Mode::TwoD, bf16(3000, 700, 1024, 690)), 2048, 1536, 2999);
    // With a single row, here with 6 MB to the next one, nothing is left of the 2-D form.
    expectRegion(regionOf(Mode::TwoD, bf16(1, 700, 3072 * KB, 690)), 1280, 1280, 1);
}

TEST(DataPrefetch, UnalignedBaseStartsAtTheNextLine)
{
    char const* const base = matrix + 2;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        Region const r = regionOf(mode, bf16(4, 512, 512, 512, base));
        EXPECT_EQ(offset(r, base), 254u);
        expectRegion(r, 3840, 3840, 1); // 4096 - 254 in whole lines
    }
    Region const byRow = regionOf(Mode::TwoD, bf16(2000, 2048, 2048, 512, base));
    EXPECT_EQ(offset(byRow, base), 254u);
    expectRegion(byRow, 4096, 1024, 2000);
}

TEST(DataPrefetch, LessThanALineIsSkipped)
{
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        EXPECT_EQ(regionOf(mode, bf16(1, 127, 127, 512)).height, 0u);
        EXPECT_EQ(regionOf(mode, bf16(1, 128, 128, 512)).height, 1u);
        EXPECT_EQ(regionOf(mode, bf16(1, 128, 128, 512, matrix + 2)).height, 0u);

        Operand none   = bf16(2000, 2048, 2048, 512);
        none.firstRows = 0;
        EXPECT_EQ(regionOf(mode, none).height, 0u);

        // B then takes the first slot.
        char const* const b = matrix + 4096;
        Regions const     r = regions(mode, bf16(1, 64, 64, 512), bf16(4, 512, 512, 512, b));
        EXPECT_EQ(r[0].address, b);
        EXPECT_EQ(r[1].height, 0u);
    }
}

// Current firmware puts all bursts on top of the first one, so it has to be a long one.
TEST(DataPrefetch, OneDUsesBurstsOf512KB)
{
    // 540 KB: a second burst would pass the end.
    expectRegion(regionOf(Mode::OneD, bf16(720, 384, 384, 512)), 512 * KB, 512 * KB, 1);
    // 1376 KB: three bursts would have to be 10 % shorter, so there are two.
    expectRegion(regionOf(Mode::OneD, bf16(688, 912, 1024, 1024)), 512 * KB, 512 * KB, 2);
    // 1536 KB less the padding of the last row: three bursts, shorter by one line.
    expectRegion(
        regionOf(Mode::OneD, bf16(768, 912, 1024, 1024)), 512 * KB - 256, 512 * KB - 256, 3);
    // Half of the rows of a larger matrix: the last burst may run into the other half.
    Operand op   = bf16(4096, 1024, 1024, 1024);
    op.firstRows = 300;
    expectRegion(regionOf(Mode::OneD, op), 512 * KB, 512 * KB, 2);
}

TEST(DataPrefetch, RegionsStayInsideTheMatrixAndTheBudget)
{
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        for(size_t rows : {1, 2, 33, 1000, 70000})
            for(size_t K : {1, 100, 128, 912, 7216, 300000})
                for(size_t pad : {0, 28, 128, 512})
                    for(size_t skew : {0, 2, 128, 254})
                        for(size_t firstRows : {size_t(1), CeilDivide<size_t>(rows, 3), rows})
                        {
                            SCOPED_TRACE(::testing::Message()
                                         << rows << " (" << firstRows << ") x " << K << ", ld "
                                         << K + pad << ", base + " << skew);
                            Operand op   = bf16(rows, K, K + pad, 256, matrix + skew);
                            op.firstRows = firstRows;

                            size_t total = 0;
                            for(Region const& r : regions(mode, op, op))
                            {
                                if(r.height == 0)
                                    continue;
                                ASSERT_EQ(regionError(r, op), "");
                                total += r.height * r.width;
                            }
                            ASSERT_LE(total, 96u << 20);
                        }
}

// Rows whose pitch is no multiple of 256 bytes, all of them read by the first batch. Both forms
// give one contiguous range then. Its bursts need not start at a row.
TEST(DataPrefetch, UnpaddedRows)
{
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        // K = 4032, 8064 bytes: 64 rows are 504 KB, a whole number of lines. 16 such bursts are
        // exactly the matrix.
        expectRegion(regionOf(mode, bf16(1024, 4032, 4032, 1024)), 516096, 516096, 16);
        EXPECT_EQ(16u * 516096, 1024u * 4032 * 2);

        // K = 4033, 8066 bytes: only 128 rows, more than a burst can hold, are whole lines. The
        // last 2 KB of the 8 MB stay out.
        expectRegion(regionOf(mode, bf16(1024, 4033, 4033, 1024)), 516096, 516096, 16);
        EXPECT_EQ(1024u * 4033 * 2 - 16 * 516096, 2 * KB);

        // The same from an address that is not a multiple of 256.
        Region const r = regionOf(mode, bf16(1024, 4033, 4033, 1024, matrix + 130));
        EXPECT_EQ(offset(r), 256u);
        expectRegion(r, 516096, 516096, 16);

        // Less than 512 KB: a single burst of the whole lines in 25500 bytes.
        expectRegion(regionOf(mode, bf16(50, 255, 255, 1024)), 99 * kLine, 99 * kLine, 1);
    }
}

// 70000 rows are more than one region can have. The rest gets no prefetch.
TEST(DataPrefetch, MoreRowsThanARegionHolds)
{
    // 1 KB of every 2 KB, 68 MB: more than half of the budget, so the budget decides.
    expectRegion(regionOf(Mode::TwoD, bf16(70000, 1024, 1024, 512)), 2 * KB, KB, 48u << 10);
    // 512 bytes of every 1 KB, 34 MB: the limit of HIP decides.
    expectRegion(regionOf(Mode::TwoD, bf16(70000, 512, 512, 256)), KB, 512, 65536);
    // One range has no such limit: these are all 70000 rows of 256 bytes.
    expectRegion(regionOf(Mode::OneD, bf16(70000, 128, 128, 128)), 512000, 512000, 35);
}

namespace
{
    // batches of the matrices of op, batchStride bytes apart, of which the first work-groups read
    // all of the first firstBatches - 1 and firstRows of the next one.
    Operand batchOf(Operand op, size_t batches, size_t batchStride, size_t firstBatches)
    {
        op.batches      = batches;
        op.batchStride  = batchStride;
        op.firstBatches = firstBatches;
        return op;
    }
}

// Without a gap the batch is one matrix with the rows of all.
TEST(DataPrefetch, BatchWithoutGaps)
{
    // 100 x 64 rows of 1000 bytes, padded to 1 KB. The first 8 matrices are 512 KB, one burst in
    // both forms. Of 9, the 2-D form takes the first 256 bytes of every row.
    Operand padded = batchOf(bf16(64, 500, 512, 128), 100, 64 * KB, 8);
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        expectRegion(regionOf(mode, padded), 512 * KB, 512 * KB, 1);
    padded.firstBatches = 9;
    expectRegion(regionOf(Mode::OneD, padded), 512 * KB, 512 * KB, 2);
    expectRegion(regionOf(Mode::TwoD, padded), KB, 256, 9 * 64);

    // The first work-groups read 10 rows of the last of 3 matrices, or of 9.
    padded.firstRows    = 10;
    padded.firstBatches = 3;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        expectRegion(regionOf(mode, padded), 138 * KB, 138 * KB, 1);
    padded.firstBatches = 9;
    expectRegion(regionOf(Mode::TwoD, padded), KB, 256, 8 * 64 + 10);

    // Up to 4 MB the whole batch, although the first work-groups read 10 rows of one matrix.
    padded.firstBatches = 1;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        padded.batches = 64;
        expectRegion(regionOf(mode, padded), 2047 * kLine, 2047 * kLine, 8);
        padded.batches = 65;
        expectRegion(regionOf(mode, padded), 10 * KB, 10 * KB, 1);
    }

    // Not padded: 1000 bytes from row to row, so 640000 bytes are one range in both forms.
    Operand const unpadded = batchOf(bf16(64, 500, 500, 128), 100, 64000, 10);
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        expectRegion(regionOf(mode, unpadded), 512 * KB, 512 * KB, 2);

    // All of a batch: its last row ends without padding.
    Operand const all = batchOf(bf16(64, 500, 512, 128), 100, 64 * KB, 100);
    expectRegion(regionOf(Mode::OneD, all), 1969 * kLine, 1969 * kLine, 13);

    // 100000 rows of 1 KB are more than a region can have.
    Operand const many = batchOf(bf16(100, 500, 512, 128), 1000, 100 * KB, 1000);
    expectRegion(regionOf(Mode::TwoD, many), KB, 256, 65536);

    // Two lines per matrix.
    Operand const lines = batchOf(bf16(2, 128, 128, 128), 100, 512, 100);
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        expectRegion(regionOf(mode, lines), 51200, 51200, 1);
}

// With a gap: one burst per matrix in the 2-D form, else the first matrix alone.
TEST(DataPrefetch, BatchWithGaps)
{
    // Matrices of 63 KB and 1000 bytes, 4 KB apart. 255 whole lines each.
    Operand const op     = bf16(64, 500, 512, 128);
    size_t const  stride = 68 * KB;
    expectRegion(regionOf(Mode::TwoD, batchOf(op, 100, stride, 7)), stride, 255 * kLine, 7);
    expectRegion(regionOf(Mode::OneD, batchOf(op, 100, stride, 7)), 255 * kLine, 255 * kLine, 1);

    // The first work-groups read a part of the first matrix only.
    Operand part   = op;
    part.firstRows = 10;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        expectRegion(regionOf(mode, batchOf(part, 100, stride, 1)), 10 * KB, 10 * KB, 1);

    // From an address that is not a multiple of 256: the whole lines behind it.
    Operand skewed = batchOf(op, 100, stride, 7);
    skewed.base    = matrix + 130;
    Region const r = regionOf(Mode::TwoD, skewed);
    EXPECT_EQ(offset(r), 256u);
    expectRegion(r, stride, 255 * kLine, 7);
    skewed.base = matrix + 2;
    expectRegion(regionOf(Mode::TwoD, skewed), stride, 254 * kLine, 7);

    // A distance that is not a multiple of 256: the first matrix, which is less than 512 KB.
    expectRegion(
        regionOf(Mode::TwoD, batchOf(op, 100, stride + 128, 7)), 255 * kLine, 255 * kLine, 1);
    // Matrices that a burst cannot hold: all rows of the first one, though the first work-groups
    // read only 10 of the last.
    Operand big   = batchOf(bf16(1024, 500, 512, 128), 100, 1032 * KB, 7);
    big.firstRows = 10;
    expectRegion(regionOf(Mode::TwoD, big), KB, 256, 1024);
    expectRegion(regionOf(Mode::OneD, big), 2047 * kLine, 2047 * kLine, 2);
    // The same matrix for the whole batch.
    expectRegion(regionOf(Mode::TwoD, batchOf(op, 100, 0, 7)), 255 * kLine, 255 * kLine, 1);

    // Two lines per matrix, and less than one.
    expectRegion(regionOf(Mode::TwoD, batchOf(bf16(2, 128, 128, 128), 100, KB, 100)), KB, 512, 100);
    EXPECT_EQ(regionOf(Mode::TwoD, batchOf(bf16(1, 50, 50, 128), 100, KB, 100)).height, 0u);
    // 70000 matrices.
    expectRegion(
        regionOf(Mode::TwoD, batchOf(bf16(1, 128, 128, 128), 70000, 512, 70000)), 512, 256, 65536);
    // 48 MB for A, 48 MB for B: 768 matrices of 64 KB.
    Operand const whole = batchOf(bf16(64, 512, 512, 128), 1000, 65 * KB, 1000);
    expectRegion(regionOf(Mode::TwoD, whole), 65 * KB, 64 * KB, 768);
}

TEST(DataPrefetch, BatchRegionsStayInsideTheMatricesAndTheBudget)
{
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        for(size_t rows : {1, 33, 1000})
            for(size_t K : {1, 100, 912, 7216})
                for(size_t pad : {0, 28, 128})
                    for(size_t skew : {0, 2, 254})
                        for(size_t batches : {2, 300})
                            for(size_t gap : {0, 128, 2048})
                                for(size_t firstBatches : {size_t(1), size_t(2), batches})
                                {
                                    SCOPED_TRACE(::testing::Message()
                                                 << batches << " (" << firstBatches << ") x "
                                                 << rows << " x " << K << ", ld " << K + pad
                                                 << ", gap " << gap << ", base + " << skew);
                                    Operand one      = bf16(rows, K, K + pad, 256, matrix + skew);
                                    one.firstRows    = CeilDivide<size_t>(rows, 2);
                                    Operand const op = batchOf(
                                        one, batches, rows * one.stride + gap, firstBatches);
                                    size_t total = 0;
                                    for(Region const& r : regions(mode, op, op))
                                    {
                                        if(r.height == 0)
                                            continue;
                                        ASSERT_EQ(regionError(r, op), "");
                                        total += r.height * r.width;
                                    }
                                    ASSERT_LE(total, 96u << 20);
                                }
}

// What one operand does not need of its half goes to the other one.
TEST(DataPrefetch, BudgetIsSharedByNeed)
{
    size_t const  limit = (96u << 20) / kMaxWidth;
    Operand const large = bf16(100000, 8192, 8192, 1024);
    Operand const small = bf16(64, 8192, 8192, 512); // 1 MB
    auto const    both  = regions(Mode::OneD, large, large);
    EXPECT_EQ(both[0].height, limit / 2);
    EXPECT_EQ(both[1].height, limit / 2);
    auto const smallA = regions(Mode::OneD, small, large);
    EXPECT_EQ(smallA[0].height, 2u);
    EXPECT_EQ(smallA[1].height, limit - 2);
    auto const smallB = regions(Mode::OneD, large, small);
    EXPECT_EQ(smallB[0].height, limit - 2);
    EXPECT_EQ(smallB[1].height, 2u);

    // A is one range of 1 MB and 8 KB, for which it takes 3 bursts of 512 KB. B gets the rest of
    // the budget, in bursts of 2 KB.
    Operand range    = bf16(100000, 4033, 4033, 512);
    range.firstRows  = 131;
    auto const mixed = regions(Mode::TwoD, range, large);
    expectRegion(mixed[0], 512 * KB, 512 * KB, 3);
    expectRegion(mixed[1], 16 * KB, 2 * KB, (48u << 10) - 3 * 256);
}

namespace
{
    struct Device : AMDGPU
    {
        Device(Processor processor = Processor::gfx1250, int regions = 2)
            : AMDGPU(processor, 256, "device")
            , regions(regions)
        {
        }

        int maxDataPrefetchRegions() const override
        {
            return regions;
        }

        int regions;
    };

    // A TN GEMM, 160 x 256 x 512 with lda = ldb = 512 (fp32): A 320 KB, B 512 KB. DepthU is 256.
    struct Launch
    {
        ContractionSolution    solution;
        ContractionProblemGemm problem = ContractionProblemGemm::GEMM(
            true, false, 160, 256, 512, 512, 512, 160, 0.0, false, 1);
        ContractionInputs                inputs;
        Device                           device;
        ContractionSolution::LaunchOrder order;

        Launch()
        {
            solution.sizeMapping.macroTile   = {32, 16, 1};
            solution.sizeMapping.depthU      = 256;
            solution.sizeMapping.CUOccupancy = 1;
            inputs.a                         = matrix;
            inputs.b                         = matrix + (1 << 20);
            inputs.alpha                     = 1.0f;
            setOrder();
        }

        void setOrder()
        {
            TensileLite::dim3 workGroupSize;
            solution.calculateGrid(workGroupSize, order.tiles, problem);
            order.workGroups = order.tiles.x * order.tiles.y * order.tiles.z;
        }

        void setProblem(size_t m, size_t n, size_t k, size_t ld, size_t batches = 1)
        {
            problem = ContractionProblemGemm::GEMM(
                true, false, m, n, k, ld, ld, std::max<size_t>(m, 1), 0.0, false, batches);
            setOrder();
        }

        void setBF16Problem(size_t m, size_t n, size_t k, size_t lda, size_t ldb)
        {
            auto const bf16 = rocisa::DataType::BFloat16;
            problem         = ContractionProblemGemm::GEMM_Strides(true,
                                                           false,
                                                           bf16,
                                                           bf16,
                                                           bf16,
                                                           bf16,
                                                           m,
                                                           n,
                                                           k,
                                                           1,
                                                           lda,
                                                           -1,
                                                           ldb,
                                                           -1,
                                                           m,
                                                           -1,
                                                           m,
                                                           -1,
                                                           0.0);
            setOrder();
        }

        // What the regions have to stay inside of.
        Operand operandOf(bool isA) const
        {
            TensorDescriptor const& t = isA ? problem.a() : problem.b();
            return {.base        = isA ? inputs.a : inputs.b,
                    .rows        = t.sizes()[1],
                    .rowBytes    = multiplyElementSize(t.sizes()[0], t.elementBytes()),
                    .stride      = multiplyElementSize(t.strides()[1], t.elementBytes()),
                    .firstRows   = 0,
                    .firstBytes  = 0,
                    .batches     = t.sizes()[2],
                    .batchStride = multiplyElementSize(t.strides()[2], t.elementBytes())};
        }

        // Every region of the tests below goes through the check.
        Regions prefetch(Mode mode = Mode::OneD) const
        {
            Regions const r = solution.dataPrefetch(mode, problem, inputs, device, order);
            for(size_t i = 0; i < r.size(); ++i)
                if(r[i].height > 0)
                {
                    bool const isA = r[i].address < inputs.b;
                    EXPECT_EQ(regionError(r[i], operandOf(isA)), "") << "region " << i;
                }
            return r;
        }
    };

    // All of the matrix as one contiguous range, but for less than a line per burst at its end.
    bool isOneRange(Region const& r, Operand const& op)
    {
        return r.address == op.base && r.stride == r.width
               && r.height * (r.width + kLine) >= (op.rows - 1) * op.stride + op.rowBytes;
    }
}

// BF16, 768 x 1024 x 4032, small enough that every work-group starts at once. LDA is padded to
// 4096. LDB is not, and the 8064 bytes from row to row of B are no multiple of 256.
TEST(DataPrefetchGate, PaddedAAndUnpaddedB)
{
    Launch launch;
    launch.solution.sizeMapping.macroTile = {256, 256, 1};
    launch.solution.sizeMapping.depthU    = 512;
    launch.inputs.b                       = matrix + (size_t(1) << 30);
    launch.setBF16Problem(768, 1024, 4032, 4096, 4032);

    // A: up to the last element, which is 128 bytes, the padding of the last row, before 6 MB.
    Regions const oneD = launch.prefetch(Mode::OneD);
    EXPECT_EQ(oneD[0].address, launch.inputs.a);
    expectRegion(oneD[0], 512 * KB - 256, 512 * KB - 256, 12);
    // B: all of it, 64 rows per burst.
    EXPECT_EQ(oneD[1].address, launch.inputs.b);
    expectRegion(oneD[1], 516096, 516096, 16);
    EXPECT_EQ(oneD[1].width * oneD[1].height, 1024u * 4032 * 2);

    // A: one burst per row, the two K tiles of 1 KB that are loaded first. B cannot have that.
    Regions const twoD = launch.prefetch(Mode::TwoD);
    expectRegion(twoD[0], 8192, 2 * KB, 768);
    expectRegion(twoD[1], 516096, 516096, 16);

    // The other way round, with K = 4033 and only LDA unpadded.
    launch.setBF16Problem(768, 1024, 4033, 4033, 4096);
    expectRegion(launch.prefetch(Mode::TwoD)[0], 516096, 516096, 12);
    expectRegion(launch.prefetch(Mode::TwoD)[1], 8192, 2 * KB, 1024);
}

// Up to 4 MB per matrix, although two K tiles are only a quarter of a row.
TEST(DataPrefetchGate, AllOfAAndBWhenTheyFit)
{
    Launch launch;
    launch.solution.sizeMapping.depthU = 64;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        launch.setProblem(160, 2048, 512, 512);
        Regions const r = launch.prefetch(mode);
        EXPECT_EQ(r[0].address, launch.inputs.a);
        expectRegion(r[0], 320 * KB, 320 * KB, 1);
        EXPECT_EQ(r[1].address, launch.inputs.b);
        expectRegion(r[1], 512 * KB, 512 * KB, 8);
    }

    // With one more row, B gets one burst for each row that the first 256 work-groups read, 5 of
    // them side by side along M. A stays as it is.
    launch.setProblem(160, 2049, 512, 512);
    Regions const r = launch.prefetch(Mode::TwoD);
    expectRegion(r[0], 320 * KB, 320 * KB, 1);
    expectRegion(r[1], 2 * KB, 512, 52 * 16);
}

// NN, NT and TT: K is not contiguous in one of the matrices. All of a small matrix, or nothing.
TEST(DataPrefetchGate, OtherTransposes)
{
    struct Case
    {
        bool   transA, transB;
        size_t M, N, K;
    };
    // 4 MB of A and 1 MB of B, or the other way round.
    for(auto [transA, transB, M, N, K] : {Case{false, false, 4096, 1024, 256},
                                          Case{false, true, 4096, 1024, 256},
                                          Case{true, true, 4096, 1024, 256},
                                          Case{false, false, 1024, 4096, 256}})
        for(Mode mode : {Mode::OneD, Mode::TwoD})
        {
            SCOPED_TRACE(::testing::Message() << transA << transB << " " << M << "x" << N);
            Launch     launch;
            auto const set = [&](size_t m, size_t n, size_t k) {
                launch.problem = ContractionProblemGemm::GEMM(
                    transA, transB, m, n, k, transA ? k : m, transB ? n : k, m, 0.0, false, 1);
                launch.setOrder();
            };
            set(M, N, K);
            Regions r = launch.prefetch(mode);
            expectRegion(r[0], 512 * KB, 512 * KB, M / 512);
            expectRegion(r[1], 512 * KB, 512 * KB, N / 512);

            // The larger matrix with one more row or column: only the other one is left.
            bool const largeA = M > N;
            set(M + largeA, N + !largeA, K);
            r = launch.prefetch(mode);
            EXPECT_EQ(r[0].address, largeA ? launch.inputs.b : launch.inputs.a);
            expectRegion(r[0], 512 * KB, 512 * KB, 2);
            EXPECT_EQ(r[1].height, 0u);
        }
}

// With ClusterAIDMapping -2, which the library does not know, the work-groups of the second GL2
// start in the middle of the longer side. That part is prefetched of a small matrix only.
TEST(DataPrefetchGate, SecondHalfOfClusterAIDMapping2)
{
    Launch launch;
    launch.solution.sizeMapping.macroTile  = {64, 64, 1};
    launch.solution.sizeMapping.clusterDim = {4, 2, 1};
    launch.solution.sizeMapping.depthU     = 128;
    launch.order.wgm                       = 4;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
        for(size_t N : {16384, 32768})
        {
            // Rows of 256 bytes: 512 KB of A, 4 or 8 MB of B.
            launch.setBF16Problem(2048, N, 128, 128, 128);
            Regions const r = launch.prefetch(mode);
            expectRegion(r[0], 512 * KB, 512 * KB, 1);
            EXPECT_EQ(r[1].width * r[1].height > N / 2 * 256, N == 16384) << N;
        }
}

// K does not gate the prefetch. In the 2-D form it only adds a gap between the bursts.
TEST(DataPrefetchGate, LongKKeepsThePrefetch)
{
    Launch launch;
    launch.setProblem(160, 2048, 513, 576);
    EXPECT_EQ(launch.prefetch(Mode::OneD)[0].width, 159 * 2304 / kLine * kLine + 2048);
    expectRegion(launch.prefetch(Mode::TwoD)[1], 2304, 2048, 52 * 16);
    launch.setProblem(160, 224, 5120, 5120);
    expectRegion(launch.prefetch(Mode::OneD)[1], 1991 * kLine, 1991 * kLine, 9); // 4480 KB
    expectRegion(launch.prefetch(Mode::TwoD)[1], 20 * KB, 2048, 224);
}

// No GEMM is too small or too large.
TEST(DataPrefetchGate, EverySize)
{
    Launch launch;
    for(Mode mode : {Mode::OneD, Mode::TwoD})
    {
        launch.setProblem(1, 1, 64, 64);
        for(Region const& r : launch.prefetch(mode))
            expectRegion(r, 256, 256, 1);
        launch.setProblem(size_t(1) << 22, size_t(1) << 22, size_t(1) << 22, size_t(1) << 22);
        for(Region const& r : launch.prefetch(mode))
            EXPECT_GT(r.height, 1u);
    }
}

// 256 work-groups of 100 x 100 tiles start first: with WorkGroupMapping 16, 16 x 16 tiles.
TEST(DataPrefetchGate, LargeGemmPrefetchesTheRowsOfTheFirstWorkGroups)
{
    Launch launch;
    launch.setProblem(3200, 1600, 1024, 1024);
    launch.order.wgm = 16;
    Regions r        = launch.prefetch(Mode::TwoD);
    expectRegion(r[0], 4096, 2048, 16 * 32);
    expectRegion(r[1], 4096, 2048, 16 * 16);

    // Two work-groups per CU, and a persistent launch with fewer work-groups than fit.
    launch.solution.sizeMapping.CUOccupancy = 2;
    EXPECT_EQ(launch.prefetch(Mode::TwoD)[0].height, 32u * 32);
    launch.order.workGroups = 128;
    EXPECT_EQ(launch.prefetch(Mode::TwoD)[0].height, 8u * 32);
}

// In the 2-D form: two K tiles of 1 KB, and those that StaggerU skips at first.
TEST(DataPrefetchGate, FirstKTiles)
{
    Launch launch;
    launch.setProblem(160, 224, 10240, 10240);
    auto const width = [&](size_t staggerU, size_t shift) {
        launch.order.staggerU            = staggerU;
        launch.order.staggerUStrideShift = shift;
        return launch.prefetch(Mode::TwoD)[0].width;
    };
    EXPECT_EQ(width(0, 0), 2 * KB);
    EXPECT_EQ(width(1, 0), 2 * KB);
    EXPECT_EQ(width(32, 0), 33 * KB);
    EXPECT_EQ(width(4, 1), 8 * KB);
}

// GSU > 1 deals the K tiles out in turn: 2 * GSU of them are read first. A coalesced one cuts K
// into one part for each. Equal parts that fill the leading dimension count as rows of their own.
TEST(DataPrefetchGate, GlobalSplitU)
{
    // Rows of 40 K tiles of 1 KB.
    Launch launch;
    launch.setProblem(160, 224, 10240, 10240);
    launch.order.gsu = 4;
    Regions r        = launch.prefetch(Mode::TwoD);
    expectRegion(r[0], 40 * KB, 8 * KB, 160);
    expectRegion(r[1], 40 * KB, 8 * KB, 224);
    launch.order.staggerU = 2; // one tile further in, of each GSU
    EXPECT_EQ(launch.prefetch(Mode::TwoD)[0].width, 12 * KB);
    launch.order.staggerU = 0;
    launch.order.gsu      = 20; // all 40 tiles
    EXPECT_TRUE(isOneRange(launch.prefetch(Mode::TwoD)[0], launch.operandOf(true)));

    // From the solution or from the problem.
    launch.order.gsu = 4;
    for(bool ofProblem : {false, true})
    {
        launch.solution.sizeMapping.globalSplitUCoalesced = !ofProblem;
        launch.problem.setParams().setGSUC(ofProblem);
        r = launch.prefetch(Mode::TwoD);
        expectRegion(r[0], 10 * KB, 2 * KB, 4 * 160);
        expectRegion(r[1], 10 * KB, 2 * KB, 4 * 224);
    }

    // Whole rows: 3 parts of 40 tiles are not equal, and with an lda of 41 tiles they are not at
    // equal distances. Of a row longer than 512 KB the first 512 KB.
    launch.order.gsu = 3;
    EXPECT_TRUE(isOneRange(launch.prefetch(Mode::TwoD)[0], launch.operandOf(true)));
    launch.order.gsu                                  = 4;
    launch.solution.sizeMapping.globalSplitUCoalesced = true;
    launch.setProblem(160, 224, 10240, 10496);
    expectRegion(launch.prefetch(Mode::TwoD)[0], 41 * KB, 40 * KB, 160);
    launch.setProblem(160, 224, 160 * KB, 160 * KB + 128);
    expectRegion(launch.prefetch(Mode::TwoD)[0], 640 * KB + 512, 512 * KB, 96);
}

// Stream-K starts work-groups inside of K, with one tile split into F parts or, without a uniform
// summation order, anywhere. Whatever two K tiles a work-group reads first are prefetched.
TEST(DataPrefetchGate, StreamKStartsInsideOfK)
{
    constexpr size_t tilesM = 2, tilesN = 5, tiles = tilesM * tilesN;
    constexpr size_t tileM = 160, tileN = 64; // too large to be loaded whole
    Launch           launch;
    launch.solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::StreamK;
    launch.solution.sizeMapping.macroTile              = {tileM, tileN, 1};
    // Whether all whole lines of [begin, end) of the matrix op are in r.
    auto const loads = [](Region const& r, Operand const& op, size_t begin, size_t end) {
        for(size_t at = begin; at + kLine <= end; at += kLine)
            if(at / r.stride >= r.height || at % r.stride >= r.width)
                return isOneRange(r, op);
        return true;
    };
    for(bool uniform : {true, false})
        for(size_t tilesK : {16, 24, 40, 41})
            for(size_t K : {tilesK * 256, tilesK * 256 - 64})
                for(size_t ld : {tilesK * 256, tilesK * 256 + 128})
                    for(size_t grid : {5, 7, 10, 15, 20, 30, 40, 80, 160})
                    {
                        SCOPED_TRACE(::testing::Message() << "K " << K << ", ld " << ld << ", "
                                                          << grid << " work-groups, " << uniform);
                        launch.setProblem(tilesM * tileM, tilesN * tileN, K, ld);
                        launch.problem.setParams().setUniformSummationOrder(uniform);
                        launch.order.workGroups = grid;
                        Regions const r         = launch.prefetch(Mode::TwoD);
                        Operand const a = launch.operandOf(true), b = launch.operandOf(false);
                        for(size_t w = 0; w < grid; ++w)
                        {
                            // Fewer work-groups than tiles: whole tiles, or first all that are not.
                            bool const whole = uniform ? grid < tiles : 2 * grid <= tiles;
                            size_t const start
                                = whole ? w * tilesK
                                        : origami::streamk::workgroup_iter_range(
                                              w, tiles, tilesK, grid, true, uniform)
                                              .start;
                            size_t const tile = start / tilesK, k = start % tilesK * KB;
                            size_t const end = std::min(k + 2 * KB, K * 4);
                            for(size_t row : {size_t(0), tileM - 1})
                            {
                                size_t const at = (tile % tilesM * tileM + row) * ld * 4;
                                ASSERT_TRUE(loads(r[0], a, at + k, at + end)) << w;
                            }
                            for(size_t row : {size_t(0), tileN - 1})
                            {
                                size_t const at = (tile / tilesM * tileN + row) * ld * 4;
                                ASSERT_TRUE(loads(r[1], b, at + k, at + end)) << w;
                            }
                        }
                    }

    // Four parts of 10 K tiles, and the first two of each. Whole rows if they are not equal.
    launch.setProblem(tilesM * tileM, tilesN * tileN, 10240, 10240);
    launch.order.workGroups = 4 * tiles;
    expectRegion(launch.prefetch(Mode::TwoD)[0], 10 * KB, 2 * KB, 4 * 320);
    expectRegion(launch.prefetch(Mode::TwoD)[1], 10 * KB, 2 * KB, 4 * 320);
    launch.order.workGroups = 3 * tiles;
    EXPECT_TRUE(isOneRange(launch.prefetch(Mode::TwoD)[0], launch.operandOf(true)));
}

// 256 work-groups start at once, on tiles of 32 rows of A by 16 of B, 2 KB each.
TEST(DataPrefetchGate, BatchPrefetchesWhatTheFirstWorkGroupsRead)
{
    // 5 x 16 tiles per GEMM: three of them and the first 16 tiles of the fourth, which are 4
    // times all of M.
    Launch launch;
    launch.setProblem(160, 256, 512, 512, 20);
    Regions r = launch.prefetch();
    expectRegion(r[0], 512 * KB, 512 * KB, 3); // 4 * 160 rows are 1.25 MB
    expectRegion(r[1], 512 * KB, 512 * KB, 4); // 3 * 256 + 64 rows are 1.6 MB

    // One tile per GEMM, 64 KB of A and 32 KB of B: all 6400 and 3200 KB of a batch of 100 (B
    // without the rest behind 6 bursts), or 256 of 1000.
    launch.setProblem(32, 16, 512, 512, 100);
    r = launch.prefetch();
    expectRegion(r[0], 1969 * kLine, 1969 * kLine, 13);
    expectRegion(r[1], 512 * KB, 512 * KB, 6);
    launch.setProblem(32, 16, 512, 512, 1000);
    r = launch.prefetch();
    expectRegion(r[0], 512 * KB, 512 * KB, 32);
    expectRegion(r[1], 512 * KB, 512 * KB, 16);

    // GSU 2 takes two work-groups per tile, so half as many GEMMs start.
    launch.order.gsu = 2;
    EXPECT_EQ(launch.prefetch()[0].height, 16u);
}

// Work-group i of a persistent launch starts with tile i and goes on with others. Stream-K splits
// all tiles from the start when it has more work-groups than tiles. Without a uniform summation
// order, fewer than two tiles per work-group are enough.
TEST(DataPrefetchGate, PersistentLaunches)
{
    using Strategy = TileProcessingStrategy;
    // 300 GEMMs of one tile, with 32 KB of B.
    Launch launch;
    launch.setProblem(32, 16, 512, 512, 300);
    auto const bursts = [&](Strategy strategy, size_t workGroups) {
        launch.solution.sizeMapping.tileProcessingStrategy = strategy;
        launch.order.workGroups                            = workGroups;
        return launch.prefetch()[1].height;
    };
    EXPECT_EQ(bursts(Strategy::DataParallel, 200), 13u); // 200 GEMMs, 6400 KB
    EXPECT_EQ(bursts(Strategy::StreamK, 200), 13u);
    EXPECT_EQ(bursts(Strategy::StreamK, 150), 10u); // 150 GEMMs, 4800 KB
    launch.problem.setParams().setUniformSummationOrder(0);
    EXPECT_EQ(bursts(Strategy::StreamK, 200), 19u); // all of them, 9600 KB
    EXPECT_EQ(bursts(Strategy::StreamK, 150), 10u);

    // 5 x 14 tiles, rows of 40 KB. One burst per row of whole tiles, more bytes of split ones.
    launch.setProblem(160, 224, 10240, 10240);
    auto const burstPerRow = [&](Strategy strategy, size_t workGroups, bool uniform) {
        launch.solution.sizeMapping.tileProcessingStrategy = strategy;
        launch.order.workGroups                            = workGroups;
        launch.problem.setParams().setUniformSummationOrder(uniform);
        Region const r = launch.prefetch(Mode::TwoD)[0];
        return r.stride == 40 * KB && r.width == 2 * KB;
    };
    for(bool uniform : {true, false})
    {
        launch.solution.sizeMapping.clusterDim = {1, 1, 1};
        EXPECT_FALSE(burstPerRow(Strategy::StreamK, 256, uniform));
        EXPECT_TRUE(burstPerRow(Strategy::StreamK, 70, uniform)); // a tile each
        EXPECT_EQ(burstPerRow(Strategy::StreamK, 36, uniform), uniform);
        EXPECT_TRUE(burstPerRow(Strategy::StreamK, 35, uniform)); // two tiles each
        EXPECT_TRUE(burstPerRow(Strategy::DataParallel, 36, uniform));

        // A tile each, and work-groups that fill up the clusters at the edge.
        launch.solution.sizeMapping.clusterDim = {2, 1, 1};
        EXPECT_TRUE(burstPerRow(Strategy::StreamK, 6 * 14, uniform));
        EXPECT_FALSE(burstPerRow(Strategy::StreamK, 2 * 6 * 14, uniform));
    }
}

// The host cannot read a scalar alpha in device memory, so it counts as nonzero.
TEST(DataPrefetchGate, DeviceScalarAlphaPrefetches)
{
    Launch launch;
    launch.inputs.alpha = 0.0f;
    launch.problem.setParams().setDeviceScalarAlpha(true);
    EXPECT_EQ(launch.prefetch()[1].height, 1u);
}

TEST(DataPrefetchGate, NoPrefetch)
{
    struct Case
    {
        char const*                  name;
        std::function<void(Launch&)> change;
    };
    auto const layout = [](bool transA, bool transB) {
        return [=](Launch& l) {
            l.problem = ContractionProblemGemm::GEMM(
                transA, transB, 1088, 1088, 1088, 1088, 1088, 1088, 0.0, false, 1);
        };
    };
    Case const cases[] = {
        {"another processor", [](Launch& l) { l.device = Device(AMDGPU::Processor::gfx000); }},
        {"runtime without the attribute",
         [](Launch& l) { l.device = Device(AMDGPU::Processor::gfx1250, 0); }},
        {"one region", [](Launch& l) { l.device = Device(AMDGPU::Processor::gfx1250, 1); }},
        {"NN, more than 4 MB each", layout(false, false)},
        {"TT, more than 4 MB each", layout(true, true)},
        {"M = 0", [](Launch& l) { l.setProblem(0, 224, 512, 512); }},
        {"N = 0", [](Launch& l) { l.setProblem(160, 0, 512, 512); }},
        {"K = 0", [](Launch& l) { l.setProblem(160, 224, 0, 512); }},
        {"alpha = 0", [](Launch& l) { l.inputs.alpha = 0.0f; }},
        {"pointer-array batch",
         [](Launch& l) {
             l.problem.setBatchMode(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
         }},
        {"batch pointers", [](Launch& l) { l.solution.problemType.stridedBatched = false; }},
        {"grouped", [](Launch& l) { l.solution.problemType.groupedGemm = true; }},
        {"sparse", [](Launch& l) { l.solution.problemType.sparse = 1; }},
        {"swizzled A", [](Launch& l) { l.solution.problemType.swizzleTensorA = true; }},
        {"swizzled B", [](Launch& l) { l.solution.problemType.swizzleTensorB = true; }},
        {"fused all-to-all",
         [](Launch& l) { l.solution.problemType.fusedA2A = FusedA2A::GemmA2A; }},
        {"no DepthU", [](Launch& l) { l.solution.sizeMapping.depthU = 0; }},
    };
    for(auto const& test : cases)
    {
        Launch launch;
        ASSERT_EQ(launch.prefetch()[1].height, 1u);
        test.change(launch);
        for(Region const& r : launch.prefetch())
            EXPECT_EQ(r.height, 0u) << test.name;
    }

    Launch const launch;
    EXPECT_EQ(launch.prefetch(Mode::Off)[0].height, 0u);
}

TEST(DataPrefetchGate, LaunchHasNoneByDefault)
{
    if(std::getenv("HIPBLASLT_LAUNCH_PREFETCH_AB") != nullptr)
        GTEST_SKIP() << "HIPBLASLT_LAUNCH_PREFETCH_AB is set";

    Launch launch;
    launch.solution.sizeMapping.workGroupSize            = {64, 1, 1};
    launch.solution.sizeMapping.workGroupMapping         = 1;
    launch.solution.sizeMapping.globalSplitU             = 1;
    launch.solution.internalArgsSupport.version          = 3;
    launch.solution.internalArgsSupport.useUniversalArgs = true;
    auto const kernel = launch.solution.generateSingleCall<false>(
        launch.problem, launch.inputs, launch.device, PersistentLaunchSettings{}, GSUSettings{});
    EXPECT_EQ(kernel.dataPrefetch[0].height, 0u);
}
