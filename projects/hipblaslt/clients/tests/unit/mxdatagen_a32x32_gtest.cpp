// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only unit tests of generateMXInputA32x32 (mxDataGen.cpp), the A generator of the 32x32 E8M0
// scale mode: the scale buffer layout (K blocks interleaved by MFMA K step within every 8-byte
// group), the block scale being the maximum of the scales of the existing rows of each 32-row
// group, and the returned reference being exactly the dequantized bytes. See README.md in this
// directory for the HostUnit/smoke_ naming.

#if HIPBLASLT_ENABLE_MXDATAGENERATOR

#include "mxDataGen.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// OCP E4M3: bias 7, 3 mantissa bits, no infinities, S.1111.111 is NaN.
static double decodeE4M3(uint8_t code)
{
    const int32_t exponent = (code >> 3) & 0xF;
    const int32_t mantissa = code & 0x7;
    const double  value    = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                                           : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
    return (code & 0x80) ? -value : value;
}

namespace
{
    struct Generated
    {
        std::vector<uint8_t> data;
        std::vector<uint8_t> scale;
        std::vector<float>   ref;
    };
}

static int64_t paddedKBlocks(int64_t k)
{
    return ((k + 31) / 32 + 7) / 8 * 8;
}

static int64_t rowGroups(int64_t m)
{
    return (m + 31) / 32;
}

// Byte of K block (kb % 8) within its 8-byte group: [S0,S4,S1,S5,S2,S6,S3,S7].
static constexpr int64_t kBlockByte[8] = {0, 2, 4, 6, 1, 3, 5, 7};

// The scale of row group r and K block kb in the interleaved device layout.
static uint8_t scaleAt(Generated const& g, int64_t k, int64_t r, int64_t kb)
{
    return g.scale[r * paddedKBlocks(k) + kb / 8 * 8 + kBlockByte[kb % 8]];
}

static Generated generate32x32(int64_t k, int64_t m, std::string const& init, uint32_t seedIndex)
{
    Generated g;
    g.data.assign(k * m, 0xAB);
    g.scale.assign(rowGroups(m) * paddedKBlocks(k), 0xAB);
    g.ref = generateMXInputA32x32(HIP_R_8F_E4M3,
                                  g.data.data(),
                                  g.scale.data(),
                                  static_cast<uint64_t>(k),
                                  static_cast<uint64_t>(m),
                                  init,
                                  seedIndex);
    return g;
}

// The scales and elements generateMXInput emits for the same seed, one scale per 32 K of a row.
static Generated
    generateOriginal(int64_t k, int64_t m, std::string const& init, uint32_t seedIndex)
{
    Generated g;
    g.data.assign(k * m, 0);
    g.scale.assign(m * ((k + 31) / 32), 0);
    g.ref = generateMXInput(HIP_R_8F_E4M3,
                            HIP_R_8F_UE8M0,
                            g.data.data(),
                            g.scale.data(),
                            static_cast<uint64_t>(k),
                            static_cast<uint64_t>(m),
                            static_cast<uint64_t>(k),
                            /*isTranspose=*/true,
                            32,
                            1,
                            /*isMatrixA=*/true,
                            MXScaleLayout::None,
                            init,
                            -1.0f,
                            1.0f,
                            "",
                            seedIndex);
    return g;
}

static void expectScaleLayout(Generated const& g, int64_t k, int64_t m)
{
    int64_t const kBlocks = (k + 31) / 32;
    int64_t const pitch   = paddedKBlocks(k);
    ASSERT_EQ(static_cast<int64_t>(g.scale.size()), rowGroups(m) * pitch);
    for(int64_t r = 0; r < rowGroups(m); r++)
        for(int64_t kb = kBlocks; kb < pitch; kb++)
            EXPECT_EQ(scaleAt(g, k, r, kb), 0x00) << "pad r=" << r << " kb=" << kb;
}

static void
    expectBlockScaleIsMax(Generated const& g, Generated const& original, int64_t k, int64_t m)
{
    int64_t const kBlocks = (k + 31) / 32;
    for(int64_t r = 0; r < rowGroups(m); r++)
        for(int64_t kb = 0; kb < kBlocks; kb++)
        {
            uint8_t expected = 0;
            for(int64_t row = r * 32; row < std::min(m, (r + 1) * 32); row++)
                expected = std::max(expected, original.scale[row * kBlocks + kb]);
            EXPECT_EQ(scaleAt(g, k, r, kb), expected) << "r=" << r << " kb=" << kb;
        }
}

static void expectReferenceIsDequantizedBytes(Generated const& g, int64_t k, int64_t m)
{
    ASSERT_EQ(static_cast<int64_t>(g.ref.size()), k * m);
    for(int64_t row = 0; row < m; row++)
        for(int64_t col = 0; col < k; col++)
        {
            int32_t const scale = scaleAt(g, k, row / 32, col / 32);
            float const   expected = static_cast<float>(
                decodeE4M3(g.data[col + row * k]) * std::ldexp(1.0, scale - 127));
            ASSERT_EQ(g.ref[col + row * k], expected) << "row=" << row << " col=" << col;
        }
}

// The requantized value is the original rounded to E4M3 at the larger scale: within half an
// E4M3 step (2^-4 relative) of the original, or within half the smallest step (2^-10 of the
// new scale) once the original falls below the subnormal range.
static void
    expectCloseToOriginal(Generated const& g, Generated const& original, int64_t k, int64_t m)
{
    for(int64_t row = 0; row < m; row++)
        for(int64_t col = 0; col < k; col++)
        {
            double const  want = original.ref[col + row * k];
            double const  got  = g.ref[col + row * k];
            int32_t const scale = scaleAt(g, k, row / 32, col / 32);
            double const  tol  = std::max(std::fabs(want) * std::ldexp(1.0, -4),
                                         std::ldexp(1.0, scale - 127 - 10));
            ASSERT_LE(std::fabs(got - want), tol) << "row=" << row << " col=" << col;
        }
}

static void checkGenerator(int64_t k, int64_t m, std::string const& init)
{
    SCOPED_TRACE(init + " k=" + std::to_string(k) + " m=" + std::to_string(m));
    Generated const g        = generate32x32(k, m, init, 0);
    Generated const original = generateOriginal(k, m, init, 0);
    expectScaleLayout(g, k, m);
    expectBlockScaleIsMax(g, original, k, m);
    expectReferenceIsDequantizedBytes(g, k, m);
    expectCloseToOriginal(g, original, k, m);
}

TEST(HostUnitMXA32x32, smoke_SwizzledKbFollowsTheMFMAKStepOrder)
{
    for(int64_t kb = 0; kb < 64; kb++)
        EXPECT_EQ(mxScale32x32SwizzledKb(kb), kb / 8 * 8 + kBlockByte[kb % 8]) << "kb=" << kb;
}

// The golden tables of scripts/compare_mx_a32x32.py (GOLDEN_SWIZZLED_KB, GOLDEN_PACKED_BYTES),
// which pin the Python swizzle to this code: change both together. They were printed by a
// host-only snippet that calls mxScale32x32SwizzledKb (clients/common/include/mxScaleSwizzle.hpp)
// and repeats the packing loop of generateMXInputA32x32, for M=33 and K=416: 2 row groups (the
// last one partial), 13 K blocks padded to 16 with zero bytes, and the scale of row group rg and
// K block kb equal to 1 + rg * 13 + kb. The TensileLite kernel model is pinned to the same table
// by test_MXScale2DSubtile.py.
TEST(HostUnitMXA32x32, smoke_GoldenSwizzleMatchesThePythonScript)
{
    constexpr int64_t goldenKb[24]
        = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15, 16, 18, 20, 22, 17, 19, 21, 23};
    for(int64_t kb = 0; kb < 24; kb++)
        EXPECT_EQ(mxScale32x32SwizzledKb(kb), goldenKb[kb]) << "kb=" << kb;

    constexpr int64_t m = 33, k = 416, kBlocks = 13, paddedKBlocks = 16;
    constexpr uint8_t goldenBytes[32]
        = {1,  5,  2,  6,  3,  7,  4,  8,  9,  13, 10, 0, 11, 0, 12, 0,
           14, 18, 15, 19, 16, 20, 17, 21, 22, 26, 23, 0, 24, 0, 25, 0};
    std::vector<uint8_t> packed(rowGroups(m) * paddedKBlocks, 0);
    for(int64_t r = 0; r < rowGroups(m); r++)
        for(int64_t kb = 0; kb < kBlocks; kb++)
            packed[r * paddedKBlocks + mxScale32x32SwizzledKb(kb)] = 1 + r * kBlocks + kb;
    ASSERT_EQ(static_cast<int64_t>(packed.size()), 32);
    for(int64_t i = 0; i < 32; i++)
        EXPECT_EQ(packed[i], goldenBytes[i]) << "byte " << i;

    // The generator writes the same positions: its scale buffer has the same size, holds nonzero
    // bytes exactly at the golden positions of the existing K blocks, and zero in the pad.
    Generated const g = generate32x32(k, m, "maf2_0", 0);
    ASSERT_EQ(static_cast<int64_t>(g.scale.size()), 32);
    for(int64_t i = 0; i < 32; i++)
        EXPECT_EQ(g.scale[i] != 0, goldenBytes[i] != 0) << "byte " << i;
}

TEST(HostUnitMXA32x32, smoke_GeneratesTheInterleavedBlockScaleLayout)
{
    for(std::string const& init : {"Bounded", "maf2_0", "trig_float"})
        checkGenerator(288, 64, init);
}

// Guards the checks above against passing only because every row has the same scale.
TEST(HostUnitMXA32x32, smoke_RowScalesDifferSoElementsAreRequantized)
{
    Generated const g        = generate32x32(288, 64, "maf2_0", 0);
    Generated const original = generateOriginal(288, 64, "maf2_0", 0);
    EXPECT_NE(g.data, original.data);
    EXPECT_GT(static_cast<int64_t>(
                  std::set<uint8_t>(original.scale.begin(), original.scale.end()).size()),
              1);
}

TEST(HostUnitMXA32x32, smoke_OneBlockOfEachDimension)
{
    checkGenerator(32, 32, "maf2_0");
    checkGenerator(4128, 96, "maf2_0");
}

TEST(HostUnitMXA32x32, smoke_PartialLastKBlockKeepsPaddingZero)
{
    checkGenerator(300, 64, "maf2_0");
}

TEST(HostUnitMXA32x32, smoke_PartialLastRowGroup)
{
    for(int64_t m : {1, 16, 33, 100, 1000})
        for(int64_t k : {64, 288})
            checkGenerator(k, m, "maf2_0");
}

// The last group's scale covers only its existing rows, so it can be below the maximum over a
// full 32-row group; guards expectBlockScaleIsMax against an over-wide window.
TEST(HostUnitMXA32x32, smoke_PartialLastGroupScaleIgnoresMissingRows)
{
    // The rows of the last group of m = 33 are the single row 32.
    Generated const g        = generate32x32(288, 33, "maf2_0", 0);
    Generated const original = generateOriginal(288, 33, "maf2_0", 0);
    int64_t const   kBlocks  = 9;
    for(int64_t kb = 0; kb < kBlocks; kb++)
        EXPECT_EQ(scaleAt(g, 288, 1, kb), original.scale[32 * kBlocks + kb]) << "kb=" << kb;
}

// The scale of every row group and K block, without the pad bytes.
static std::set<uint8_t> distinctScales(Generated const& g, int64_t k, int64_t m)
{
    std::set<uint8_t> distinct;
    for(int64_t r = 0; r < rowGroups(m); r++)
        for(int64_t kb = 0; kb < (k + 31) / 32; kb++)
            distinct.insert(scaleAt(g, k, r, kb));
    return distinct;
}

// The initializations the matmul_mxfp8_a32x32_* YAML entries draw scales from, and so the ones
// for which a requantization bug can show. trig_float is not among them: it emits one scale
// for every block, so it only checks the scale layout.
TEST(HostUnitMXA32x32, smoke_YamlInitializationsEmitDifferentBlockScales)
{
    for(std::string const& init : {"maf2_0", "hpl"})
    {
        SCOPED_TRACE(init);
        Generated const g = generate32x32(1056, 288, init, 0);
        EXPECT_GT(static_cast<int64_t>(distinctScales(g, 1056, 288).size()), 1);
    }
}

// A wrong K-block interleave or row-group assignment only changes D if the scales differ along
// the dimension that is mixed up, so every size of the matmul_mxfp8_a32x32_* YAML entries must
// vary the scale along each of its dimensions that has more than one block.
TEST(HostUnitMXA32x32, smoke_YamlSizesVaryTheScaleAlongEveryBlockDimension)
{
    const std::vector<std::pair<int64_t, int64_t>> sizes{{96, 96},
                                                         {96, 288},
                                                         {96, 512},
                                                         {96, 2048},
                                                         {160, 160},
                                                         {288, 1056},
                                                         {256, 256},
                                                         {544, 1056},
                                                         {544, 4128},
                                                         {1, 256},
                                                         {33, 256},
                                                         {100, 512},
                                                         {1000, 1024},
                                                         {1024, 1024},
                                                         {4095, 2048}};
    for(std::string const& init : {"maf2_0", "hpl"})
        for(const auto& [m, k] : sizes)
        {
            SCOPED_TRACE(init + " m=" + std::to_string(m) + " k=" + std::to_string(k));
            Generated const g            = generate32x32(k, m, init, 0);
            int64_t const   kBlocks      = (k + 31) / 32;
            bool            variesAlongM = rowGroups(m) == 1;
            bool            variesAlongK = kBlocks == 1;
            for(int64_t r = 0; r < rowGroups(m); r++)
                for(int64_t kb = 0; kb < kBlocks; kb++)
                {
                    variesAlongM |= scaleAt(g, k, r, kb) != scaleAt(g, k, 0, kb);
                    variesAlongK |= scaleAt(g, k, r, kb) != scaleAt(g, k, r, 0);
                }
            EXPECT_TRUE(variesAlongM) << "every row group has the same scales";
            EXPECT_TRUE(variesAlongK) << "every K block has the same scale";
        }
}

TEST(HostUnitMXA32x32, smoke_TrigFloatEmitsOneScaleForEveryBlock)
{
    Generated const g = generate32x32(1056, 288, "trig_float", 0);
    EXPECT_EQ(static_cast<int64_t>(distinctScales(g, 1056, 288).size()), 1);
}

TEST(HostUnitMXA32x32, smoke_RejectsUnsupportedShapesAndTypes)
{
    std::vector<uint8_t> data(48 * 64), scale(64);
    EXPECT_THROW(generateMXInputA32x32(
                     HIP_R_8F_E4M3, data.data(), scale.data(), 64, 0, "maf2_0", 0),
                 std::invalid_argument);
    EXPECT_THROW(generateMXInputA32x32(
                     HIP_R_8F_E5M2, data.data(), scale.data(), 64, 32, "maf2_0", 0),
                 std::invalid_argument);
    // Null buffers are refused before anything is written.
    EXPECT_THROW(generateMXInputA32x32(
                     HIP_R_8F_E4M3, nullptr, scale.data(), 64, 32, "maf2_0", 0),
                 std::invalid_argument);
    EXPECT_THROW(generateMXInputA32x32(
                     HIP_R_8F_E4M3, data.data(), nullptr, 64, 32, "maf2_0", 0),
                 std::invalid_argument);
}

// The generator fills every element and scale itself, so the NaN guards can only be reached
// through an initialization that emits NaNs. The E8M0 NaN scale (0xFF) guard cannot: no
// initialization the generator accepts yields that scale.
TEST(HostUnitMXA32x32, smoke_NaNElementsAreRejected)
{
    std::vector<uint8_t> data(64 * 32), scale(8);
    EXPECT_THROW(generateMXInputA32x32(
                     HIP_R_8F_E4M3, data.data(), scale.data(), 64, 32, "NaNs", 0),
                 std::runtime_error);
}

#endif
