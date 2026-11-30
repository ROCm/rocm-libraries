// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_pipeline_ag_bg_cr_comp_tdm_scheduled_policy.hpp"

namespace ck_tile {

/// Why an MX GEMM instance (compile time) or problem (run time) does not run on comp_tdm_ring.
enum class MxTdmRingReason : int
{
    Ok = 0,
    DataType,
    OutType,
    Tile,
    WaveGroup,
    Mma,
    Traits,
    Scheduler,
    LdsCapacity,
    ShapePositive,
    MTile,
    NTile,
    KPeriod,
    ClusterGrid,
    WideA,
    WideB,
    WideD,
};

/// A short code of a reason, as Tile Engine's Python rules name it.
CK_TILE_HOST_DEVICE constexpr const char* mx_tdm_ring_reason_code(MxTdmRingReason r)
{
    switch(r)
    {
    case MxTdmRingReason::Ok: return "ok";
    case MxTdmRingReason::DataType: return "dtype";
    case MxTdmRingReason::OutType: return "out_dtype";
    case MxTdmRingReason::Tile: return "tile";
    case MxTdmRingReason::WaveGroup: return "wave_group";
    case MxTdmRingReason::Mma: return "mma";
    case MxTdmRingReason::Traits: return "traits";
    case MxTdmRingReason::Scheduler: return "scheduler";
    case MxTdmRingReason::LdsCapacity: return "lds_capacity";
    case MxTdmRingReason::ShapePositive: return "shape";
    case MxTdmRingReason::MTile: return "m_tile";
    case MxTdmRingReason::NTile: return "n_tile";
    case MxTdmRingReason::KPeriod: return "k_period";
    case MxTdmRingReason::ClusterGrid: return "cluster_grid";
    case MxTdmRingReason::WideA: return "wide_a";
    case MxTdmRingReason::WideB: return "wide_b";
    case MxTdmRingReason::WideD: return "wide_d";
    }
    return "unknown";
}

/// What a reason says to the caller.
CK_TILE_HOST_DEVICE constexpr const char* mx_tdm_ring_reason_message(MxTdmRingReason r)
{
    switch(r)
    {
    case MxTdmRingReason::Ok: return nullptr;
    case MxTdmRingReason::DataType: return "comp_tdm_ring runs FP6 A and B (pk_fp6x16_t)";
    case MxTdmRingReason::OutType: return "E must be fp8, fp16 or bf16";
    case MxTdmRingReason::Tile: return "comp_tdm_ring needs the 256x256x256 tile";
    case MxTdmRingReason::WaveGroup: return "comp_tdm_ring needs a 2x2x1 wave group";
    case MxTdmRingReason::Mma: return "comp_tdm_ring needs the 16x16x128 WMMA";
    case MxTdmRingReason::Traits:
        return "comp_tdm_ring has no edge, 64-bit offset or K tail paths (all traits off)";
    case MxTdmRingReason::Scheduler: return "comp_tdm_ring is an intrawave loop";
    case MxTdmRingReason::LdsCapacity: return "the ring's LDS exceeds the workgroup's";
    case MxTdmRingReason::ShapePositive: return "M, N and K must be positive";
    case MxTdmRingReason::MTile: return "M must be a multiple of 256 (the ring's tile_m)";
    case MxTdmRingReason::NTile: return "N must be a multiple of 256 (the ring's tile_n)";
    case MxTdmRingReason::KPeriod:
        return "K must be a multiple of 2048 (the loop runs whole periods of the ring)";
    case MxTdmRingReason::ClusterGrid: return "the cluster must divide the grid of M and N tiles";
    case MxTdmRingReason::WideA: return "A must be under 2 GiB";
    case MxTdmRingReason::WideB: return "B must be under 2 GiB";
    case MxTdmRingReason::WideD: return "E must be under 2 GiB";
    }
    return "unknown reason";
}

/**
 * @brief The policy of MxGemmPipelineAgBgCrCompTDMRing: the ring's LDS layout and its K walk.
 *
 * A and B stay row-major (K-contiguous). The 256x256 tile's four 128-row parts (A rows 0..127 and
 * 128..255, then B likewise; part p is one TDM component, loaded by one wave) each keep two
 * 256-byte line slots per row: line L of a row's K bytes (bytes 256 L .. 256 L + 255) lands in
 * slot L % 2, so byte x of a row sits at x % 512 of the row's 512 bytes, and every TDM load is a
 * whole, aligned 256-byte line. 16 bytes follow every 8 rows: a lane group's 16 lanes read rows 8
 * apart, and each pad moves the next 8 rows to the next 16-byte bank group. A K step reads 96
 * bytes of each row, so the slot offsets repeat every kPeriod (16) K steps, 2048 K values or six
 * lines: the K loop runs whole periods, each K step's offsets compile-time constants. Line L + 2
 * goes into slot L % 2 in the K step that last reads line L, once the cluster has read it.
 *
 * Scales: per part a ring of kScaleSlots (2) tiles of kScaleSteps (8) K steps, 512 bytes a step
 * with 16 bytes of pad after every 256; tile t + 2 goes into tile t's slot in the K step that last
 * reads tile t. The LDS holds the four scale rings, then the four data parts.
 *
 * A lane reads its 8 rows of a part (its M or N repeats) from one 8-row group, 512 bytes apart,
 * as three 16-byte reads of its lane group's 48 contiguous bytes of the K step. That puts K values
 * 64 g .. 64 g + 63 in lane group g, where the WMMA takes 32 g .. 32 g + 31 and 64 + 32 g ..: the
 * same permutation of K on A and B, so only the scales' 32-value groups 1 and 2 swap
 * (GetScaleSwapSelector).
 *
 * Gl2PrefetchDistance: lines (one scale tile) ahead of each refill that go to GL2 with it.
 */
template <index_t Gl2PrefetchDistance = 4>
struct MxGemmPipelineAgBgCrCompTDMRingPolicy
{
    /// The tile pipeline's policy: the ring shares its block GEMM (the WMMAs and the
    /// accumulators), its C distribution and its cluster multicast masks.
    using TilePolicy = MxGemmPipelineAgBgCrCompTDMScheduledPolicy<>;

    static constexpr index_t kGl2PrefetchDistance = Gl2PrefetchDistance;
    static constexpr index_t kAtomK               = TilePolicy::kAtomK;
    static constexpr index_t kWaveSize            = TilePolicy::kWaveSize;
    static constexpr index_t kLdsCapacityBytes    = TilePolicy::kLdsCapacityBytes;
    static constexpr index_t kGl2LineBytes        = TilePolicy::kGl2LineBytes;

    static constexpr index_t kTileM = 256;
    static constexpr index_t kTileN = 256;
    static constexpr index_t kTileK = 256;

    // The line slots of a part.
    static constexpr index_t kLine      = kGl2LineBytes;
    static constexpr index_t kSlots     = 2;
    static constexpr index_t kPitch     = kSlots * kLine;
    static constexpr index_t kGroupRows = 8;
    static constexpr index_t kRowPad    = 16;
    static constexpr index_t kPartRows  = 128;
    static constexpr index_t kParts     = 4;
    /// Bytes of a 128-wide K step of an FP6 row.
    static constexpr index_t kStepBytes   = kAtomK * 6 / 8;
    static constexpr index_t kPeriod      = kPitch / gcd(kStepBytes, kPitch);
    static constexpr index_t kPeriodLines = kPeriod * kStepBytes / kLine;
    static constexpr index_t kPeriodK     = kPeriod * kAtomK;
    static constexpr index_t kGroupBytes  = kGroupRows * kPitch + kRowPad;
    static constexpr index_t kPartBytes   = kPartRows / kGroupRows * kGroupBytes;

    // The scale rings.
    static constexpr index_t kScaleSteps      = 8;
    static constexpr index_t kScaleSlots      = 2;
    static constexpr index_t kScaleBlockBytes = 256;
    static constexpr index_t kScalePadBytes   = 16;
    static constexpr index_t kScaleStepBytes =
        kPartRows * 4 + kPartRows * 4 / kScaleBlockBytes * kScalePadBytes;
    static constexpr index_t kScaleTileBytes = kScaleSteps * kScaleStepBytes;
    static constexpr index_t kScaleRingBytes = kScaleSlots * kScaleTileBytes;
    // Protects the scale ring's walk: a period reads whole scale tiles, so each K step of a period
    // reads the same scale slot in every period.
    static_assert(kPeriod % (kScaleSteps * kScaleSlots) == 0,
                  "comp_tdm_ring: a period holds whole scale rings");

    static constexpr index_t kLdsBytes = kParts * (kScaleRingBytes + kPartBytes);

    // A lane's reads: its lane group's contiguous bytes of a K step in 16-byte reads.
    static constexpr index_t kLaneGroups       = 2;
    static constexpr index_t kLaneGroupBytes   = kStepBytes / kLaneGroups;
    static constexpr index_t kReadBytes        = 16;
    static constexpr index_t kReadsPerFragment = kLaneGroupBytes / kReadBytes;
    /// A lane's scale words of one K step and operand (its 8 repeats) in 16-byte reads.
    static constexpr index_t kScaleReads = 2;
    static_assert(kLaneGroupBytes % kReadBytes == 0 && kPitch % kReadBytes == 0,
                  "comp_tdm_ring: a lane group's bytes are whole 16-byte reads that never cross "
                  "a row's 512 bytes");

    /// The v_perm_b32 selector that swaps bytes 1 and 2 of a scale word (see the class comment).
    static constexpr uint32_t GetScaleSwapSelector() { return 0x03010200u; }

    /// Part of A's (IsA) or B's component c, and where its scale ring and its data start.
    CK_TILE_HOST_DEVICE static constexpr index_t GetPart(bool is_a, index_t component)
    {
        return (is_a ? 0 : 2) + component;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetScaleBase(index_t part)
    {
        return part * kScaleRingBytes;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetDataBase(index_t part)
    {
        return kParts * kScaleRingBytes + part * kPartBytes;
    }

    // ------------------------------------------------------------------ the K stream
    // Steps count from the first K step of the problem; lines from the first line of a row.

    /// Where K step q's first byte of a row sits in the row's 512 bytes.
    CK_TILE_HOST_DEVICE static constexpr index_t GetStepOffset(index_t q)
    {
        return q * kStepBytes % kPitch;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetFirstLine(index_t q)
    {
        return q * kStepBytes / kLine;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLastLine(index_t q)
    {
        return (q * kStepBytes + kStepBytes - 1) / kLine;
    }
    /// The first and the last K step that read line L.
    CK_TILE_HOST_DEVICE static constexpr index_t GetLineFirstStep(index_t line)
    {
        return line * kLine / kStepBytes;
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetLineLastStep(index_t line)
    {
        return ((line + 1) * kLine - 1) / kStepBytes;
    }
    /// The line K step q refills (line L + 2 for the line L whose last K step it is), or -1.
    CK_TILE_HOST_DEVICE static constexpr index_t GetRefillLine(index_t q)
    {
        const index_t line = GetFirstLine(q);
        return GetLineLastStep(line) == q ? line + kSlots : -1;
    }
    /// The scale tile K step q refills (tile t + 2 for the tile t whose last K step it is), or -1.
    CK_TILE_HOST_DEVICE static constexpr index_t GetRefillScales(index_t q)
    {
        return (q + 1) % kScaleSteps == 0 ? q / kScaleSteps + kScaleSlots : -1;
    }
    CK_TILE_HOST_DEVICE static constexpr bool HasRefill(index_t q)
    {
        return GetRefillLine(q) >= 0 || GetRefillScales(q) >= 0;
    }
    /// Whether K step q signals the cluster, once the reads of K step q + 1 are issued: K step
    /// q + 1 refills a slot those reads are the last of.
    CK_TILE_HOST_DEVICE static constexpr bool HasSignal(index_t q) { return HasRefill(q + 1); }

    /// The s_wait_tensorcnt counts of the walk: `prologue` before K step 0's reads, and step[q] in
    /// K step q of a period, before the reads of K step q + 1 (-1: nothing new to wait for). Each
    /// wave issues the same loads for its part, so the counts hold for every wave.
    struct TdmWaits
    {
        index_t prologue = -1;
        index_t step[kPeriod]{};
    };
    CK_TILE_HOST_DEVICE static constexpr TdmWaits GetTdmWaits()
    {
        // A load: a line (kind 0) or a scale tile (kind 1), as issued.
        struct Load
        {
            index_t kind  = 0;
            index_t index = 0;
        };
        constexpr index_t kMaxLoads = kSlots + kScaleSlots + 3 * 2 * kPeriod;
        Load issued[kMaxLoads]{};
        index_t n = 0;
        // The prologue in the order the K steps first read the loads, a line before scales.
        const auto first_use = [](Load l) {
            return l.kind == 0 ? GetLineFirstStep(l.index) : l.index * kScaleSteps;
        };
        for(index_t i = 0; i < kSlots; ++i)
            issued[n++] = Load{0, i};
        for(index_t i = 0; i < kScaleSlots; ++i)
            issued[n++] = Load{1, i};
        for(index_t i = 1; i < n; ++i)
            for(index_t j = i; j > 0; --j)
            {
                const Load a = issued[j - 1], b = issued[j];
                if(first_use(b) < first_use(a) || (first_use(b) == first_use(a) && b.kind < a.kind))
                {
                    issued[j - 1] = b;
                    issued[j]     = a;
                }
            }
        const auto find = [&](Load l) {
            for(index_t i = 0; i < n; ++i)
                if(issued[i].kind == l.kind && issued[i].index == l.index)
                    return i;
            return index_t{-1};
        };
        // The wait before the reads of K step q: the loads it reads first have landed.
        const auto count = [&](index_t q) {
            index_t last       = -1;
            const index_t line = GetLastLine(q);
            if(GetLineFirstStep(line) == q)
                last = max(last, find(Load{0, line}));
            if(q % kScaleSteps == 0)
                last = max(last, find(Load{1, q / kScaleSteps}));
            return last < 0 ? index_t{-1} : n - 1 - last;
        };
        TdmWaits w{};
        w.prologue = count(0);
        for(index_t q = 0; q < 3 * kPeriod; ++q)
        {
            w.step[q % kPeriod] = count(q + 1);
            if(GetRefillLine(q) >= 0)
                issued[n++] = Load{0, GetRefillLine(q)};
            if(GetRefillScales(q) >= 0)
                issued[n++] = Load{1, GetRefillScales(q)};
        }
        return w;
    }

    /// A lane's 16-byte read j of a fragment at K step q: from its base, or from its split base
    /// (lane group 1's base less 512 bytes) where only lane group 1's bytes wrap past the row's
    /// 512, and the read's offset from that base (the repeat adds 512 per repeat). A read never
    /// crosses the 512 bytes of a row.
    struct LaneRead
    {
        bool split     = false;
        index_t offset = 0;
    };
    CK_TILE_HOST_DEVICE static constexpr LaneRead GetLaneRead(index_t q, index_t j)
    {
        const index_t position = GetStepOffset(q) + j * kReadBytes;
        if(position >= kPitch)
            return {false, position - kPitch};
        return {position + kLaneGroupBytes >= kPitch, position};
    }
    /// The offset of K step q's scales in a part's scale ring.
    CK_TILE_HOST_DEVICE static constexpr index_t GetScaleStepOffset(index_t q)
    {
        return q / kScaleSteps % kScaleSlots * kScaleTileBytes + q % kScaleSteps * kScaleStepBytes;
    }
    /// The offset of the scales of part row `row` in a scale step.
    CK_TILE_HOST_DEVICE static constexpr index_t GetScaleRowOffset(index_t row)
    {
        return row * 4 + row * 4 / kScaleBlockBytes * kScalePadBytes;
    }

    // ------------------------------------------------------------------ rules

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr MxTdmRingReason GetReason()
    {
        using Shape    = typename Problem::BlockGemmShape;
        using Traits   = typename Problem::Traits;
        using Warps    = typename Shape::BlockWarps;
        using WarpTile = typename Shape::WarpTile;
        if(!std::is_same_v<remove_cvref_t<typename Problem::ADataType>, pk_fp6x16_t> ||
           !std::is_same_v<remove_cvref_t<typename Problem::BDataType>, pk_fp6x16_t>)
            return MxTdmRingReason::DataType;
        if(!TilePolicy::template IsOutDataType<remove_cvref_t<typename Problem::ODataType>>())
            return MxTdmRingReason::OutType;
        if(Shape::kM != kTileM || Shape::kN != kTileN || Shape::kK != kTileK)
            return MxTdmRingReason::Tile;
        if(Warps::at(number<0>{}) != 2 || Warps::at(number<1>{}) != 2 ||
           Warps::at(number<2>{}) != 1)
            return MxTdmRingReason::WaveGroup;
        if(WarpTile::at(number<0>{}) != 16 || WarpTile::at(number<1>{}) != 16 ||
           WarpTile::at(number<2>{}) != kAtomK)
            return MxTdmRingReason::Mma;
        if(Traits::kEdgeM || Traits::kEdgeN || Traits::kWideA || Traits::kWideB || Traits::kWideD ||
           Traits::kHasTail)
            return MxTdmRingReason::Traits;
        if(Problem::Scheduler != GemmPipelineScheduler::Intrawave)
            return MxTdmRingReason::Scheduler;
        if(kLdsBytes > kLdsCapacityBytes)
            return MxTdmRingReason::LdsCapacity;
        return MxTdmRingReason::Ok;
    }

    /// The tuning part of a kernel name: the cluster, then pf<N> for a GL2 prefetch distance
    /// other than 4.
    template <typename Problem>
    CK_TILE_HOST static std::string GetTuningName()
    {
        using Shape = typename Problem::BlockGemmShape;
        std::string name =
            "_c" + std::to_string(Shape::kclusterN) + "x" + std::to_string(Shape::kclusterM);
        if(kGl2PrefetchDistance != 4)
            name += "_pf" + std::to_string(kGl2PrefetchDistance);
        return name;
    }
};

} // namespace ck_tile
