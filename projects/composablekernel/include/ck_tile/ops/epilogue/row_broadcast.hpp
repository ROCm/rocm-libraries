// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile::detail {

// Reduce the accumulator distribution over M. Each lane reads only the columns it owns,
// once per column, regardless of the number of rows in its accumulator fragment.
template <index_t NPerBlock, typename DWindow, typename AccDstr>
CK_TILE_DEVICE auto load_row_broadcast_d(const DWindow& d_window, const AccDstr&)
{
    constexpr auto n_dstr = make_static_tile_distribution(
        make_reduce_tile_distribution_encoding(typename AccDstr::DstrEncode{}, sequence<0>{}));

    // Freeze row zero while preserving the kernel's padding on the N dimension.
    const auto& d_view = d_window.get_bottom_tensor_view();
    const auto n_view  = transform_tensor_view(
        d_view,
        make_tuple(
            make_freeze_transform(number<0>{}),
            make_pass_through_transform(d_view.get_tensor_descriptor().get_length(number<1>{}))),
        make_tuple(sequence<0>{}, sequence<1>{}),
        make_tuple(sequence<>{}, sequence<0>{}));
    return load_tile(make_tile_window(
        n_view, make_tuple(number<NPerBlock>{}), {d_window.get_window_origin()[1]}, n_dstr));
}

} // namespace ck_tile::detail
