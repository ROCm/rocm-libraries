// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only check that the rocRoller tile reject matches the MX FP6/BF6 tiles
// that return a wrong D on gfx950. No GPU and no kernel generator.

#include "../../../library/src/amd_detail/rocblaslt/src/rocroller/include/mx_f6_incorrect_tile.hpp"

#include <gtest/gtest.h>

namespace
{
    struct TileCase
    {
        hipDataType a;
        hipDataType b;
        bool        transA;
        bool        transB;
        int         m;
        int         n;
        int         k;
        bool        wrong;
    };

    const hipDataType kFp6 = HIP_R_6F_E2M3;
    const hipDataType kBf6 = HIP_R_6F_E3M2;
    const hipDataType kFp8 = HIP_R_8F_E4M3;
    const hipDataType kBf8 = HIP_R_8F_E5M2;
    const hipDataType kFp4 = HIP_R_4F_E2M1;

    bool rejected(const TileCase& c)
    {
        return rocRollerMxF6TileIsWrong(c.a, c.b, c.transA, c.transB, c.m, c.n, c.k);
    }
}

TEST(MxF6IncorrectTile, rejectsTheMeasuredTiles)
{
    const TileCase cases[] = {
        // NT, 8-bit B.
        {kFp6, kFp8, false, true, 16, 16, 128, true},
        {kBf6, kBf8, false, true, 32, 32, 64, true},
        {kFp6, kFp8, false, true, 16, 64, 256, true},
        {kFp6, kBf8, false, true, 64, 64, 128, true},
        {kBf6, kFp8, false, true, 128, 64, 128, true},
        {kFp6, kFp8, false, true, 128, 128, 128, true},
        {kBf6, kBf8, false, true, 256, 256, 128, true},
        // NT, 4-bit B.
        {kFp6, kFp4, false, true, 128, 128, 128, true},
        {kBf6, kFp4, false, true, 256, 256, 128, true},
        // TT. 16x64x256 is not in this set.
        {kFp6, kFp8, true, true, 16, 16, 128, true},
        {kBf6, kFp8, true, true, 128, 128, 128, true},
        {kFp6, kFp4, true, true, 128, 128, 128, true},
        {kBf6, kFp4, true, true, 256, 256, 128, true},
        // TN.
        {kFp6, kFp8, true, false, 256, 128, 128, true},
        {kBf6, kBf8, true, false, 256, 128, 128, true},
        {kFp4, kFp6, true, false, 128, 128, 128, true},
        {kFp4, kBf6, true, false, 128, 128, 128, true},
        // FNUZ spelling of an 8-bit B, in case the caller did not fold it.
        {kFp6, HIP_R_8F_E4M3_FNUZ, false, true, 16, 16, 128, true},
    };

    for(const auto& c : cases)
        EXPECT_EQ(rejected(c), c.wrong) << c.m << "x" << c.n << "x" << c.k;
}

TEST(MxF6IncorrectTile, keepsTilesThatPass)
{
    const TileCase cases[] = {
        // Same NT problem, a tile that matched the reference.
        {kFp6, kFp8, false, true, 32, 32, 128, false},
        {kFp6, kFp8, false, true, 16, 32, 128, false},
        // 16x64x256 fails in NT and passes in TT.
        {kFp6, kFp8, true, true, 16, 64, 256, false},
        // NN is not in the failing set.
        {kFp6, kFp8, false, false, 16, 16, 128, false},
        {kFp6, kFp8, false, false, 256, 128, 128, false},
        // TN only fails at its own tiles.
        {kFp6, kFp8, true, false, 16, 16, 128, false},
        {kFp6, kFp8, true, false, 128, 128, 128, false},
        // FP4 on A is a TN failure, not an NT one.
        {kFp4, kFp6, false, true, 128, 128, 128, false},
        // 8-bit A is a different kernel.
        {kFp8, kFp8, false, true, 16, 16, 128, false},
        {kFp4, kFp4, true, false, 128, 128, 128, false},
    };

    for(const auto& c : cases)
        EXPECT_FALSE(rejected(c)) << c.m << "x" << c.n << "x" << c.k;
}
