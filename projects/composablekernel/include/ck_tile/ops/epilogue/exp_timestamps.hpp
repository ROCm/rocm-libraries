// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// SCRATCH diagnostic (CK_TILE_EXP_TIMESTAMPS): per-workgroup s_memrealtime stamps, thread 0 only.
#pragma once

#if defined(CK_TILE_EXP_TIMESTAMPS)
#include "ck_tile/core.hpp"
namespace ck_tile {
inline constexpr int kExpTsSlots  = 16;
inline constexpr int kExpTsBlocks = 4096;
__device__ inline unsigned long long ck_exp_ts[kExpTsBlocks * kExpTsSlots];
CK_TILE_DEVICE void ck_exp_stamp(int slot)
{
    if(threadIdx.x == 0)
    {
        const unsigned b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
        if(b < kExpTsBlocks)
            ck_exp_ts[b * kExpTsSlots + slot] = __builtin_readsteadycounter();
    }
}
} // namespace ck_tile
#define CK_EXP_STAMP(i) ck_tile::ck_exp_stamp(i)
#else
#define CK_EXP_STAMP(i)
#endif
