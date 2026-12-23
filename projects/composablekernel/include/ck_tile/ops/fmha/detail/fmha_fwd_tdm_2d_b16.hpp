// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/core/arch/amd_tdm_descriptor.hpp"

#include <cstdint>

namespace ck_tile {
namespace detail {

// Build a 2D 16-bit (BF16/FP16) gfx125 TDM descriptor through the shared TDM_GROUP0 / TDM_GROUP1
// owner (core/arch/amd_tdm_descriptor.hpp) with explicit pad_enable (false for unpadded O stores,
// true for bank-conflict-free padded Q/K/V loads).
CK_TILE_DEVICE TDMGroups make_qr_tdm_2d_b16_groups(std::uint32_t lds_addr,
                                                   std::uint64_t global_addr,
                                                   std::uint32_t tensor_dim0,
                                                   std::uint32_t tensor_dim1,
                                                   std::uint16_t tile_dim0,
                                                   std::uint16_t tile_dim1,
                                                   std::uint64_t row_stride_elems,
                                                   std::uint16_t wg_mask,
                                                   bool pad_enable,
                                                   std::uint32_t pad_interval = 0u,
                                                   std::uint32_t pad_amount   = 0u)
{
    TDMGroups groups{};
    groups.g0 =
        TDM_GROUP0(static_cast<uintptr_t>(lds_addr), static_cast<uintptr_t>(global_addr), 0u, 0u);
    groups.g1.workgroup_mask = wg_mask;
    groups.g1.data_size      = 1u; // 16-bit elements (BF16 / FP16)
    groups.g1.pad_enable     = pad_enable ? 1u : 0u;
    if(pad_enable)
    {
        groups.g1.pad_interval = pad_interval & 7u;
        groups.g1.pad_amount   = pad_amount & 0x7Fu;
    }
    groups.g1.tensorDim0(tensor_dim0);
    groups.g1.tensorDim1(tensor_dim1);
    groups.g1.tile_dim0 = tile_dim0;
    groups.g1.tile_dim1 = tile_dim1;
    groups.g1.tensorDim0Stride(row_stride_elems);
    return groups;
}

CK_TILE_DEVICE void write_qr_tdm_2d_b16(std::uint32_t* dst,
                                        std::uint32_t lds_addr,
                                        std::uint64_t global_addr,
                                        std::uint32_t tensor_dim0,
                                        std::uint32_t tensor_dim1,
                                        std::uint16_t tile_dim0,
                                        std::uint16_t tile_dim1,
                                        std::uint64_t row_stride_elems,
                                        std::uint16_t wg_mask,
                                        bool pad_enable,
                                        std::uint32_t pad_interval = 0u,
                                        std::uint32_t pad_amount   = 0u)
{
    const auto groups = make_qr_tdm_2d_b16_groups(lds_addr,
                                                  global_addr,
                                                  tensor_dim0,
                                                  tensor_dim1,
                                                  tile_dim0,
                                                  tile_dim1,
                                                  row_stride_elems,
                                                  wg_mask,
                                                  pad_enable,
                                                  pad_interval,
                                                  pad_amount);
    const auto g0     = bit_cast<uint32x4_t>(groups.g0.bitfield);
    const auto g1     = bit_cast<uint32x8_t>(groups.g1.bitfield);
    for(int i = 0; i < 4; ++i)
        dst[i] = g0[i];
    for(int i = 0; i < 8; ++i)
        dst[4 + i] = g1[i];
}

template <amd_buffer_coherence_enum coherence = amd_buffer_coherence_enum::coherence_default>
CK_TILE_DEVICE void fire_qr_tdm_2d_b16_load(std::uint32_t lds_addr,
                                            std::uint64_t global_addr,
                                            std::uint32_t tensor_dim0,
                                            std::uint32_t tensor_dim1,
                                            std::uint16_t tile_dim0,
                                            std::uint16_t tile_dim1,
                                            std::uint64_t row_stride_elems,
                                            std::uint16_t wg_mask,
                                            bool pad_enable,
                                            std::uint32_t pad_interval = 0u,
                                            std::uint32_t pad_amount   = 0u)
{
    const auto groups = make_qr_tdm_2d_b16_groups(lds_addr,
                                                  global_addr,
                                                  tensor_dim0,
                                                  tensor_dim1,
                                                  tile_dim0,
                                                  tile_dim1,
                                                  row_stride_elems,
                                                  wg_mask,
                                                  pad_enable,
                                                  pad_interval,
                                                  pad_amount);
    amd_tdm_load<coherence>(groups.g0, groups.g1, groups.g2);
}

} // namespace detail
} // namespace ck_tile
