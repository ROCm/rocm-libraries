// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/megakernel/megakernel_xgpu.hpp"
#include "ck_tile/ops/megakernel/moe/moe_expert_phases.hpp"

namespace ck_tile {

/// @file
/// Epilogue sinks of the tensor-parallel MoE expert phases that send a result to every rank as it
/// is computed (xgpu_fanout), in place of the store into this rank's buffer that an all-gather
/// stage would read back and send later:
///   MoeGateUpPhase<..., moe_z_fanout<kMaxWorld>>  z and its e8m0 scales, one exchange
///   MoeDownPhase<..., moe_y_fanout<kMaxWorld>>    y
/// The consumer of each is an XgpuFanoutTakePhase stage (after_all on the expert phase) with the
/// sink's codec and exchange, which fills this rank's full-width z / z_scale or y: the down and
/// combine phases then read them as they do behind an all-gather. Give the take phase
/// moe_route_table::topk_ids as row_ids, so routes to no expert are skipped.

/// z of MoeGateUpPhase: an epilogue thread's 8 fp8 bytes with the e8m0 scale of their 32-block
/// as the packet's tag. Take phase: XgpuFanoutTakePhase<xgpu_ll_tag_codec, ..., 32>, rows =
/// routes, shard_bytes = N / world, out = z, tag_out = z_scale.
template <index_t kMaxWorld, index_t kBuffers = 2>
struct moe_z_fanout
{
    static constexpr bool kLocal = false;
    using Codec                  = xgpu_ll_tag_codec;
    using Fan                    = xgpu_fanout<Codec, kMaxWorld, kBuffers>;

    struct Args
    {
        xgpu_exchange<kMaxWorld> x;
        index_t shard_bytes; ///< z bytes of a route this rank produces: N / world
    };

    /// @param row   route
    /// @param c     byte of the rank's shard of the row, a multiple of 8
    /// @param scale e8m0 scale of the 32-block that holds the bytes
    CK_TILE_DEVICE static void Store(const Args& s,
                                     const megakernel_context& ctx,
                                     index_t row,
                                     index_t c,
                                     uint32x2_t data,
                                     uint32_t scale)
    {
        Fan::Push(s.x, ctx.epoch, s.shard_bytes, row, c, xgpu_vec{{data[0], data[1], scale, 0u}});
    }
};

/// y of MoeDownPhase: an epilogue thread's 8 bf16 values (-0 arrives as +0, as behind a bf16
/// all-gather). Take phase: XgpuFanoutTakePhase<xgpu_sentinel_codec<bf16_t>, ...>, rows =
/// routes, shard_bytes = 2 * N / world, out = y.
template <index_t kMaxWorld, index_t kBuffers = 2>
struct moe_y_fanout
{
    static constexpr bool kLocal = false;
    using Codec                  = xgpu_sentinel_codec<bf16_t>;
    using Fan                    = xgpu_fanout<Codec, kMaxWorld, kBuffers>;

    struct Args
    {
        xgpu_exchange<kMaxWorld> x;
        index_t shard_bytes; ///< y bytes of a route this rank produces: 2 * N / world
    };

    /// @param row route
    /// @param c   byte of the rank's shard of the row, a multiple of 16
    CK_TILE_DEVICE static void
    Store(const Args& s, const megakernel_context& ctx, index_t row, index_t c, int32x4_t data)
    {
        Fan::Push(s.x, ctx.epoch, s.shard_bytes, row, c, bit_cast<xgpu_vec>(data));
    }
};

} // namespace ck_tile
