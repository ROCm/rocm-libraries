// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

// What the qr_tdm family of pipelines (qr_tdm, qr_tdm_pingpong, qr_tdm_decode_pagedkv) share.

namespace ck_tile {

namespace detail {

// The number of distributed indices sweep_tile_span visits in a span, and an index's position
// among them (in sweep order).
template <index_t... Ls>
CK_TILE_HOST_DEVICE constexpr index_t tile_span_size(tile_distributed_span<Ls...>)
{
    return (Ls * ... * index_t{1});
}

template <index_t... Ls, index_t... Is>
CK_TILE_HOST_DEVICE constexpr index_t tile_span_position(tile_distributed_span<Ls...>,
                                                         tile_distributed_index<Is...>)
{
    index_t position = 0;
    ((position = position * Ls + Is), ...);
    return position;
}

} // namespace detail

} // namespace ck_tile
