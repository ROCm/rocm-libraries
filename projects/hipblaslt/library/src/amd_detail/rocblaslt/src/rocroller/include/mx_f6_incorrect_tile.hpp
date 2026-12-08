// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipblaslt/hipblaslt.h>

// gfx950 rocRoller kernels for these MX tiles write a wrong D. NT and TT with
// an FP6 or BF6 A and an FP4, FP8, or BF8 B fail at the tiles below; most of
// those results also change from run to run. TN fails for FP6/BF6 x FP8/BF8
// at 256x128x128 and for FP4 x FP6/BF6 at 128x128x128. Workgroup-mapping and
// LDS-sync builds of the same tile fail the same way, so the check is the
// tile, not the suffix. Tile K is the workgroup K after unroll. Other tiles
// of these types stay eligible.
//
// typeA and typeB are the operand types after normalizeOperandType. The FNUZ
// spellings are accepted too, so a caller that skips that fold still rejects
// the tile.

inline bool rocRollerMxF6TileIsWrong(hipDataType typeA,
                                     hipDataType typeB,
                                     bool        transA,
                                     bool        transB,
                                     int         tileM,
                                     int         tileN,
                                     int         tileK)
{
    const auto sixBit = [](hipDataType type) {
        return type == HIP_R_6F_E2M3 || type == HIP_R_6F_E3M2;
    };
    const auto eightBit = [](hipDataType type) {
        return type == HIP_R_8F_E4M3 || type == HIP_R_8F_E4M3_FNUZ || type == HIP_R_8F_E5M2
               || type == HIP_R_8F_E5M2_FNUZ;
    };
    const auto fourBit = [](hipDataType type) { return type == HIP_R_4F_E2M1; };
    const auto tile    = [&](int m, int n, int k) {
        return tileM == m && tileN == n && tileK == k;
    };

    // TN. The FP4 case has the 4-bit operand on A, unlike NT and TT.
    if(transA && !transB)
    {
        if(sixBit(typeA) && eightBit(typeB) && tile(256, 128, 128))
            return true;
        if(fourBit(typeA) && sixBit(typeB) && tile(128, 128, 128))
            return true;
        return false;
    }

    if(!sixBit(typeA))
        return false;

    const bool fp4B = fourBit(typeB) && (tile(128, 128, 128) || tile(256, 256, 128));
    // 16x64x256 fails in NT only.
    const bool fp8B
        = eightBit(typeB)
          && (tile(16, 16, 128) || tile(32, 32, 64) || tile(64, 64, 128) || tile(128, 64, 128)
              || tile(128, 128, 128) || tile(256, 256, 128)
              || (!transA && transB && tile(16, 64, 256)));

    if((!transA && transB) || (transA && transB))
        return fp4B || fp8B;
    return false;
}
