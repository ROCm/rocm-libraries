// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"

#include <type_traits>

namespace ck_tile {

// Host-packed GQA folds the R Q heads of a K head into the rows of one head: the row of Q head
// k * R + j, row s is j * S + s. The sink is one logit per Q head, so each row reads the logit
// of its own head. The kernel passes this to the pipelines in place of the scalar sink logit
// (see is_fmha_row_sink_v).
struct FmhaPackedGqaSink
{
    const float* sink_ptr; // sink of the first Q head of this K head, nullptr: no sink
    index_t seqlen_q;      // S, the seqlen_q of one Q head; 0: the rows are not packed
    index_t num_heads;     // R, the Q heads per K head
    float scale_s;

    // The sink logit in the units the pipelines take (sink / scale_s); -inf without a sink.
    CK_TILE_HOST_DEVICE float operator()(index_t i_row) const
    {
        if(sink_ptr == nullptr)
            return -numeric<float>::infinity();
        // Rows past the last head pad the Q tile and are never stored.
        const index_t i_head = seqlen_q > 0 ? min(i_row / seqlen_q, num_heads - 1) : 0;
        return sink_ptr[i_head] / scale_s;
    }
};

// A pipeline takes the sink logit either as a float or as a callable from a Q row to its logit.
template <typename SinkValue>
inline constexpr bool is_fmha_row_sink_v = std::is_invocable_v<SinkValue, index_t>;

// The sink logit of row idx0 of the row tile `tile` (m, l, or the LSE of a Q tile that starts at
// q_row0).
template <typename SinkRow, typename RowTile, typename Idx>
CK_TILE_DEVICE float
FmhaRowSink(const SinkRow& sink_row, const RowTile& tile, index_t q_row0, Idx idx0)
{
    const auto i_row =
        get_x_indices_from_distributed_indices(tile.get_tile_distribution(), make_tuple(idx0));
    return sink_row(q_row0 + i_row.at(number<0>{}));
}

// Initial row max m and row sum l of a Q tile: a finite sink pre-seeds them,
// no sink leaves -inf and 0. kScaledMax: m holds scale_s * log2(e) * s (bias, softcap, fp8 P),
// else s * log2(e) with scale_s applied by the exponent. kDeferSink: the sink is merged after the
// loop instead (scalar sink logit only). get_q_row0() returns the first row of the Q tile; only a
// per-row sink calls it, so the other instances do not compute it.
template <bool kScaledMax, bool kDeferSink, typename RowTile, typename SinkValue, typename GetQRow0>
CK_TILE_DEVICE void FmhaSeedRowMaxSum(
    RowTile& m, RowTile& l, SinkValue sink_v, float scale_s, const GetQRow0& get_q_row0)
{
    using ComputeT = typename RowTile::DataType;
    if constexpr(is_fmha_row_sink_v<SinkValue>)
    {
        // Host-packed GQA: each row seeds m/l with the sink of its own Q head.
        static_assert(!kDeferSink, "a deferred sink is merged with a scalar sink logit");
        const index_t q_row0 = get_q_row0();
        sweep_tile_span(RowTile::get_distributed_spans()[number<0>{}], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            const float sink     = FmhaRowSink(sink_v, m, q_row0, idx0);
#if CK_TILE_FMHA_FWD_FAST_EXP2
            if constexpr(kScaledMax)
                m(i_idx) = sink * scale_s * C_LOG2E;
            else
                m(i_idx) = sink * C_LOG2E;
#else
            ignore   = scale_s;
            m(i_idx) = sink;
#endif
            l(i_idx) = __builtin_isinf_sign(sink) >= 0 ? ComputeT{1.0f} : ComputeT{0.0f};
        });
    }
    // The scalar branch stays a runtime if: kDeferSink is a compile-time constant, false for a
    // non-deferred sink, so the condition reduces to the -inf test and one else branch serves both.
    else if(!kDeferSink && __builtin_isinf_sign(sink_v) >= 0)
    {
#if CK_TILE_FMHA_FWD_FAST_EXP2
        if constexpr(kScaledMax)
            set_tile(m, sink_v * scale_s * C_LOG2E);
        else
            set_tile(m, sink_v * C_LOG2E);
#else
        ignore = scale_s;
        set_tile(m, sink_v);
#endif
        set_tile(l, ComputeT{1.0f});
    }
    else
    {
        set_tile(m, -numeric<ComputeT>::infinity());
        clear_tile(l);
    }
}

// LSE (natural log, ComputeT) of a Q tile with no K tile to visit: the sink alone, or -inf.
// get_q_row0() is called by a per-row sink only, as in FmhaSeedRowMaxSum.
template <typename ComputeT, typename LseTile, typename SinkValue, typename GetQRow0>
CK_TILE_DEVICE void
FmhaFillEmptyRowLse(LseTile& lse_acc, SinkValue sink_v, float scale_s, const GetQRow0& get_q_row0)
{
    if constexpr(is_fmha_row_sink_v<SinkValue>)
    {
        const index_t q_row0 = get_q_row0();
        sweep_tile_span(lse_acc.get_distributed_spans()[number<0>{}], [&](auto idx0) {
            const float sink          = FmhaRowSink(sink_v, lse_acc, q_row0, idx0);
            lse_acc(make_tuple(idx0)) = __builtin_isinf_sign(sink) >= 0
                                            ? ComputeT{sink * scale_s}
                                            : -numeric<ComputeT>::infinity();
        });
    }
    else if(__builtin_isinf_sign(sink_v) >= 0)
        set_tile(lse_acc, ComputeT{sink_v * scale_s});
    else
        set_tile(lse_acc, -numeric<ComputeT>::infinity());
}

} // namespace ck_tile
