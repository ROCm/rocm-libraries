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

} // namespace ck_tile
