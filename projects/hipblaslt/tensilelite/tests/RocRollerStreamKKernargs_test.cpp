// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// RocRollerStreamKKernargs.hpp against a frozen table that
// tensilelite/tensilelite/RocRollerStreamK.py checks its Python oracle
// against. The oracle evaluates the .expression trees rocRoller serialises
// into each kernel's .amdgpu_metadata, so this table is the contract between
// the two implementations -- edit both together.

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <Tensile/KernelArguments/CustomArgSemantic.hpp>
#include <Tensile/Solution/Rocroller/RocRollerStreamKKernargs.hpp>

using namespace TensileLite;
using namespace TensileLite::RocRoller;

namespace
{
    struct StreamKCase
    {
        int64_t                  m;
        int64_t                  n;
        int64_t                  k;
        uint32_t                 tileM;
        uint32_t                 tileN;
        uint32_t                 tileK;
        uint32_t                 numWGs;
        std::array<uint32_t, 10> expected;
    };

    // expected is in RocRollerStreamKKernargs field order.
    const StreamKCase streamKCases[] = {
        // tiles (65536) > numWGs - 1: Stream-K remainder plus full DP rounds.
        {4096, 4096, 8192, 16, 16, 128, 224, {256, 224, 22528, 101, 4171776, 18624, 0, 5, 0, 7}},
        // tiles (256) just over numWGs: one SK round, fullRounds == 0.
        {256, 256, 32768, 16, 16, 128, 224, {16, 224, 65536, 293, 0, 0, 0, 7, 0, 3}},
        // tiles (128) <= numWGs - 1: all Stream-K, zero data-parallel.
        {32, 4096, 16384, 32, 32, 128, 304, {128, 304, 16384, 54, 0, 0, 0, 6, 0, 6}},
        // MT_N == 192 is not a power of two: ntN is a real ceil-divide (43),
        // and its libdivide magic is the non-trivial branch.
        {8192, 8192, 1024, 256, 192, 128, 224, {43, 224, 2048, 10, 8960, 40, 0, 2, 2097542168, 5}},
        {1024, 2048, 4096, 128, 128, 128, 256, {16, 256, 4096, 16, 0, 0, 0, 4, 0, 3}},
        // Degenerate: one tile, one iteration, one workgroup. iters == 1 takes
        // rocRollerMagicShiftsU32's 1u << 31 special case.
        {16, 16, 128, 16, 16, 128, 1, {1, 1, 1, 1, 0, 0, 0, 2147483648u, 0, 2147483648u}},
        // MT_N == 192 again, at the flag-region grid cap.
        {4096, 4096, 8192, 256, 192, 128, 2048, {22, 2048, 22528, 11, 0, 0, 0, 5, 1952257862, 4}},
    };

    std::array<uint32_t, 10> fields(RocRollerStreamKKernargs const& k)
    {
        return {k.numTilesN,
                k.numWGs,
                k.numSKTiles,
                k.numSKTilesPerWG,
                k.numDPTiles,
                k.numDPTilesPerWG,
                k.magicMultipleIters,
                k.magicShiftsIters,
                k.magicMultipleNumTilesN,
                k.magicShiftsNumTilesN};
    }
}

TEST(RocRollerStreamKKernargs, KernargsFollowTheHoistedFormula)
{
    for(auto const& c : streamKCases)
    {
        SCOPED_TRACE(::testing::Message()
                     << "m=" << c.m << " n=" << c.n << " k=" << c.k << " tile=" << c.tileM << "x"
                     << c.tileN << "x" << c.tileK << " numWGs=" << c.numWGs);
        EXPECT_EQ(fields(evaluateRocRollerStreamKKernargs(
                      c.m, c.n, c.k, c.tileM, c.tileN, c.tileK, c.numWGs)),
                  c.expected);
    }
}

TEST(RocRollerStreamKKernargs, NonPowerOfTwoMacroTileN)
{
    // 8192 / 192 is 42.67: ntN must be the ceil (43), not a shift.
    auto k = evaluateRocRollerStreamKKernargs(8192, 8192, 1024, 256, 192, 128, 224);
    EXPECT_EQ(k.numTilesN, 43u);
    EXPECT_EQ(k.magicMultipleNumTilesN, rocRollerMagicMultipleU32(43u));
    EXPECT_EQ(k.magicShiftsNumTilesN, rocRollerMagicShiftsU32(43u));
}

TEST(RocRollerStreamKKernargs, AllStreamKWhenTilesFitTheGrid)
{
    // tiles == 128, numWGs == 304: every tile is a Stream-K tile.
    auto k = evaluateRocRollerStreamKKernargs(32, 4096, 16384, 32, 32, 128, 304);
    EXPECT_EQ(k.numDPTiles, 0u);
    EXPECT_EQ(k.numDPTilesPerWG, 0u);
    EXPECT_EQ(k.numSKTiles, 128u * 128u);
}

TEST(RocRollerStreamKKernargs, KIsTruncatedNotRounded)
{
    // K = 200 with MT_K = 128 is one iteration, not two.
    auto k = evaluateRocRollerStreamKKernargs(16, 16, 200, 16, 16, 128, 1);
    EXPECT_EQ(k.numSKTiles, 1u);
}

TEST(RocRollerStreamKKernargs, RejectsZeroMacroTileOrGrid)
{
    EXPECT_THROW(evaluateRocRollerStreamKKernargs(4096, 4096, 8192, 16, 16, 128, 0),
                 std::runtime_error);
    EXPECT_THROW(evaluateRocRollerStreamKKernargs(4096, 4096, 8192, 0, 16, 128, 224),
                 std::runtime_error);
    EXPECT_THROW(evaluateRocRollerStreamKKernargs(4096, 4096, 8192, 16, 0, 128, 224),
                 std::runtime_error);
    EXPECT_THROW(evaluateRocRollerStreamKKernargs(4096, 4096, 8192, 16, 16, 0, 224),
                 std::runtime_error);
}

// Data-parallel tiles appear at two tiles per workgroup, not at one.
TEST(RocRollerStreamKKernargs, DataParallelTilesStartAtTwoTilesPerWorkgroup)
{
    constexpr uint64_t grid = 224;
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(grid - 1, 8, grid));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(grid, 8, grid));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(grid + 1, 8, grid));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(2 * grid - 1, 8, grid));
    EXPECT_TRUE(rocRollerStreamKHasDataParallelTiles(2 * grid, 8, grid));
    // No K iteration, no data-parallel work; no grid, no launch to refuse.
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(4 * grid, 0, grid));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(4 * grid, 8, 0));
}

TEST(RocRollerStreamKKernargs, UnevenTileSplit)
{
    EXPECT_FALSE(rocRollerStreamKSplitsTilesUnevenly(128, 256, 128, 128, 2));
    EXPECT_TRUE(rocRollerStreamKSplitsTilesUnevenly(128, 256, 128, 128, 3));
    EXPECT_FALSE(rocRollerStreamKSplitsTilesUnevenly(128, 256, 128, 128, 0));
}

// The predicate agrees with the kernargs the launch writes at each boundary.
TEST(RocRollerStreamKKernargs, DataParallelPredicateMatchesTheKernargs)
{
    // 16x16 tiles of 256x256 = 256 tiles; K = 1024 is 8 iterations.
    for(uint32_t grid : {255u, 256u, 200u, 129u, 128u, 64u})
    {
        auto const k = evaluateRocRollerStreamKKernargs(256, 256, 1024, 16, 16, 128, grid);
        EXPECT_EQ(rocRollerStreamKHasDataParallelTiles(256, 256, 1024, 16, 16, 128, grid),
                  k.numDPTilesPerWG != 0)
            << "grid " << grid;
    }
}

TEST(RocRollerStreamKKernargs, EmptyProblemHasNoDataParallelTiles)
{
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(0, 4096, 8192, 16, 16, 128, 1));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(4096, 0, 8192, 16, 16, 128, 1));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(4096, 4096, 0, 16, 16, 128, 1));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(4096, 4096, 64, 16, 16, 128, 1));
    EXPECT_FALSE(rocRollerStreamKHasDataParallelTiles(4096, 4096, 8192, 0, 16, 128, 1));
}

// A tile count past 2^32 wraps in the uint32 kernargs; the predicate still
// sees it.
TEST(RocRollerStreamKKernargs, DataParallelPredicateSeesTileCountsPastUint32)
{
    // 65536 x 65536 tiles = 2^32, which the kernargs wrap to 0.
    constexpr int64_t side = int64_t{1} << 20;
    auto const        k    = evaluateRocRollerStreamKKernargs(side, side, 1024, 16, 16, 128, 256);
    EXPECT_EQ(k.numDPTilesPerWG, 0u);
    EXPECT_TRUE(rocRollerStreamKHasDataParallelTiles(side, side, 1024, 16, 16, 128, 256));

    // 2^32 + 65536 tiles wrap to 65536, one per workgroup of a 65536 grid.
    EXPECT_TRUE(rocRollerStreamKHasDataParallelTiles(side + 16, side, 1024, 16, 16, 128, 65536));

    // A tile product past 2^64 saturates rather than wrapping.
    constexpr int64_t huge = std::numeric_limits<int64_t>::max();
    EXPECT_TRUE(rocRollerStreamKHasDataParallelTiles(huge, huge, 1024, 1, 1, 128, 2048));
}

// Logic files emit "RocRollerStreamK" for both the grid and the workspace.
// The grid enumerator is suffixed only because the enum is unscoped.
TEST(RocRollerStreamKKernargs, LogicNamesRoundTrip)
{
    EXPECT_EQ(toString(CustomGridSize::RocRollerStreamKGrid), "RocRollerStreamK");
    EXPECT_EQ(enumFromString<CustomGridSize>("RocRollerStreamK"),
              CustomGridSize::RocRollerStreamKGrid);
    EXPECT_EQ(toString(CustomWorkspaceType::RocRollerStreamK), "RocRollerStreamK");
    EXPECT_EQ(enumFromString<CustomWorkspaceType>("RocRollerStreamK"),
              CustomWorkspaceType::RocRollerStreamK);
    EXPECT_EQ(toString(CustomArgSemantic::RR_SKNumWGs), "RR_SKNumWGs");
    EXPECT_EQ(toString(CustomArgSemantic::RR_NumTilesM), "RR_NumTilesM");
    EXPECT_EQ(toString(CustomArgSemantic::SizeSumScaleA), "SizeSumScaleA");
}
