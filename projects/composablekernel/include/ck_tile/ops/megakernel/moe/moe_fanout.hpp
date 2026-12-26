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

// ---------------------------------------------------------------------------------------------
// The all-gather of y that also forms the post-expert norm's scale of every route

/// XgpuAllGatherPhase of y (bf16 sentinel codec) for rows of one tile, kN = 8 * kLanes * world:
/// the workgroup that gathers a route's row holds all of it, lane t the elements
/// 8 * (t + kLanes * q) of rank q, which are the elements thread t of
/// MoeCombinePhase<..., kN, ..., kLanes> holds as its chunk q. So the item also forms the route's
/// scale of the post-expert InputScaledRMSNorm,
///   scale[route] = rsqrt(mean(bf16(y * (1 + w_norm))^2) + eps),
/// in MoeCombinePhase's order of the sum (a thread's chunks in order, the wave, the waves in
/// order), and MoeCombineTilesPhase needs no pass over the whole row.
template <index_t kN_, index_t kNumWarps_, index_t kMaxWorld_ = 8, index_t kBuffers_ = 2>
struct MoeGatherYScalePhase
    : XgpuAllGatherPhase<xgpu_sentinel_codec<bf16_t>, kNumWarps_, kMaxWorld_, kBuffers_>
{
    using Gather =
        XgpuAllGatherPhase<xgpu_sentinel_codec<bf16_t>, kNumWarps_, kMaxWorld_, kBuffers_>;
    using Gather::kLanes;
    using Gather::kTileBytes;
    static constexpr index_t kN = kN_;

    struct Args : Gather::Args
    {
        const bf16_t* norm_w; ///< [kN] post_expert_norm weight
        float* scale;         ///< [rows]
        float eps;            ///< post_norm_eps (1e-8)
    };

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return kNumWarps_ * sizeof(float);
    }

    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        return Gather::IsSupportedArgument(a) && a.shard_bytes == kTileBytes &&
               static_cast<long_index_t>(a.x.world) * a.shard_bytes == 2 * kN &&
               a.out_rank_stride == a.shard_bytes && a.norm_w != nullptr && a.scale != nullptr;
    }

    template <typename Token>
    CK_TILE_DEVICE static void
    Run(const Args& a, index_t work, void* smem, const Token& token, const megakernel_context& ctx)
    {
        ignore             = token;
        const uint32_t seq = a.x.seq(ctx.epoch);
        const device_mem m{a.x};
        const index_t row  = work; // one tile per row
        const index_t lane = get_thread_id();
        const index_t c    = lane * Gather::kData;
        float ss           = 0;
        xgpu_sys::wait_stores();
        if(lane < kLanes)
        {
            Gather::PushPacket(a, m, seq, row, c);
            char* out = static_cast<char*>(a.out);
            const bool ok =
                Gather::GatherPacket(a, m, seq, row, c, [&](index_t q, const xgpu_vec& d) {
                    *c_style_pointer_cast<int32x4_t*>(out + Gather::OutOffset(a, q, row, c)) =
                        bit_cast<int32x4_t>(d);
                    const bf16x8_t wn =
                        *c_style_pointer_cast<const bf16x8_t*>(a.norm_w + 8 * (lane + q * kLanes));
                    const bf16x8_t y = bit_cast<bf16x8_t>(d);
                    static_for<0, 8, 1>{}([&](auto i) {
                        const float w1 = type_convert<float>(wn[i.value]) + 1.0f;
                        const float x  = moe_mx::bf16_round(type_convert<float>(y[i.value]) * w1);
                        ss += x * x;
                    });
                });
            if(!ok)
                xgpu_sys::timeout();
        }
        for(index_t o = 16; o > 0; o /= 2)
            ss += __shfl_xor(ss, o);
        float* red = static_cast<float*>(smem);
        if(lane % 32 == 0 && lane < kLanes)
            red[lane / 32] = ss;
        __syncthreads();
        if(lane == 0)
        {
            float t = 0;
            static_for<0, kNumWarps_, 1>{}([&](auto wv) { t += red[wv.value]; });
            a.scale[row] = rsqrtf(t / kN + a.eps);
        }
        // The next item's smem writes wait at the megakernel's per-item barrier.
    }

    private:
    struct device_mem : xgpu_device_mem<kMaxWorld_>
    {
        template <typename V>
        CK_TILE_DEVICE static V load_input(const char* p)
        {
            return bit_cast<V>(*c_style_pointer_cast<const int32x4_t*>(p));
        }
    };
};

} // namespace ck_tile
