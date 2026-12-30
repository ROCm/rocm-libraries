// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

struct BlockFmhaPipelineQRKSVSGfx115SchedPolicy
{
    static constexpr bool QLoadOnce = false;
    static constexpr bool AsyncCopy = false;

    // Occupancy owned by the policy so generated occupancy contracts can fail on
    // a tile-table mismatch. D=256 uses occupancy 4: on gfx1150/1152/1153 the
    // 1024-VGPR/SIMD file gives a 256-VGPR/wave budget (enough for the ~224
    // VGPRs this kernel needs); gfx1151's larger VGPR file is capped at the
    // 256 architectural maximum. D=512 is VGPR-bound at one workgroup per WGP.
    static constexpr index_t kBlockPerCuD256 = 4;
    static constexpr index_t kBlockPerCuD512 = 1;

    static constexpr index_t kKStrideD512 = 136; // 128 + 8 pad (272 B/row, 0% bank conflicts)
    static constexpr index_t kVStrideD512 = 40;  // 32 + 8 pad (80 B/row, 0% bank conflicts)

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSizeK()
    {
        constexpr index_t kN0 = Problem::BlockFmhaShape::kN0;
        constexpr index_t kD  = Problem::BlockFmhaShape::kQKHeaddim;
        static_assert(kN0 == 64 && (kD == 256 || kD == 512));
        if constexpr(kD == 256)
        {
            // XOR-swizzled K tile for 4M x 2D: 64 rows x 16 uint32x4_t = 16,384 B (16 KiB).
            return kN0 * 16 * static_cast<index_t>(sizeof(uint32x4_t));
        }
        else
        {
            // Double-buffered padded K tile for 8M x 2D: 2 x 64 x 136 x 2 B = 34,816 B.
            return 2 * kN0 * kKStrideD512 *
                   static_cast<index_t>(sizeof(typename Problem::KDataType));
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSizeV()
    {
        constexpr index_t kD = Problem::BlockFmhaShape::kN1;
        static_assert(kD == 256 || kD == 512);
        if constexpr(kD == 256)
        {
            // XOR-swizzled transposed V tile (BK_V=32): 256 x 4 uint32x4_t = 16,384 B (16 KiB).
            return kD * 4 * static_cast<index_t>(sizeof(uint32x4_t));
        }
        else
        {
            // Padded transposed V tile (BK_V=32): 512 x 40 x 2 B = 40,960 B.
            return kD * kVStrideD512 * static_cast<index_t>(sizeof(typename Problem::VDataType));
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSizeSPart()
    {
        constexpr index_t kD = Problem::BlockFmhaShape::kQKHeaddim;
        if constexpr(kD == 256)
        {
            // Two-round partial QK reduction arena for 4M x 2D: 2 x 4 x 4 x 32 x 16 B = 16,384 B.
            return 2 * 4 * 4 * 32 * static_cast<index_t>(sizeof(fp32x4_t));
        }
        else
        {
            // Single-round partial QK arena for 8M x 2D: 2 x 8 x 8 x 32 x 16 B = 65,536 B.
            return 2 * 8 * 8 * 32 * static_cast<index_t>(sizeof(fp32x4_t));
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        // Time-multiplexed LDS union:
        //   D=256 (BM=64,  4M x 2D, 256t): 16,384 B per workgroup.
        //   D=512 (BM=128, 8M x 2D, 512t): 65,536 B, the per-workgroup limit.
        // A WGP has 128 KiB of LDS; vector registers bound the D=512 workgroup count.
        return max(max(GetSmemSizeK<Problem>(), GetSmemSizeV<Problem>()),
                   GetSmemSizeSPart<Problem>());
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAlignmentQ()
    {
        return 8;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAlignmentK()
    {
        return 8;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAlignmentV()
    {
        return 8;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAlignmentO()
    {
        return 8;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAlignmentBias()
    {
        return 1;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetAlignmentRandVal()
    {
        return 1;
    }

    // Unified M x D output distribution for 2-way D-split warps (4M x 2D for D=256,
    // 8M x 2D for D=512) after PermuteWmmaCToContiguousF32:
    //   P0 (warp_id = wm * 2 + wd) -> (wm in 0..kMWarps-1 -> M major, wd in 0..1 -> N half-D)
    //   P1 (lane_id, 0..31)        -> (half = lane >> 4 -> N_half, l16 = lane & 15 -> M_minor)
    //   Y0 (0..kDTiles-1), Y1 (0..7) -> kDTiles x 8 contiguous elements per warp
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeOaccTileDistribution()
    {
        constexpr index_t kM0     = Problem::BlockFmhaShape::kM0;
        constexpr index_t kN1     = Problem::BlockFmhaShape::kN1;
        constexpr index_t kMWarps = kM0 / 16;
        constexpr index_t kDTiles = (kN1 / 2) / 16;
        static_assert((kM0 == 64 && kN1 == 256) || (kM0 == 128 && kN1 == 512));

        return make_static_tile_distribution(
            tile_distribution_encoding<sequence<>,
                                       tuple<sequence<kMWarps, 16>, sequence<2, kDTiles, 2, 8>>,
                                       tuple<sequence<1, 2>, sequence<2, 1>>,
                                       tuple<sequence<0, 0>, sequence<2, 1>>,
                                       sequence<2, 2>,
                                       sequence<1, 3>>{});
    }
};

} // namespace ck_tile
