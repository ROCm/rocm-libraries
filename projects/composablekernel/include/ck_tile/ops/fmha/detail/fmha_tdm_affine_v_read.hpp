// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/fmha/detail/fmha_tdm_prepared_v_read.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_vectorized_v_read.hpp"

namespace ck_tile {

struct FmhaTdmAffineVRead
{
    template <index_t IAccess, index_t VPhysicalStride = 144, index_t NumAccess = 16>
    CK_TILE_HOST_DEVICE static constexpr index_t ByteDelta()
    {
        static_assert(NumAccess == 8 || NumAccess == 16);
        static_assert(IAccess >= 0 && IAccess < NumAccess);
        return (IAccess % 2) * 16 * VPhysicalStride * 2 + (IAccess / 2) * 32;
    }

    template <index_t IAccess, typename TileWindow>
    CK_TILE_HOST_DEVICE static constexpr index_t WindowByteDelta()
    {
        using Base         = typename TileWindow::Base;
        using SFCYs        = typename Base::Traits::SFC_Ys;
        using Distribution = typename Base::TileDstr;
        using View = remove_cvref_t<decltype(std::declval<TileWindow>().get_bottom_tensor_view())>;
        using Descriptor = remove_cvref_t<typename View::TensorDesc>;
        static_assert(TileWindow::NumAccessPerCoord == 8 || TileWindow::NumAccessPerCoord == 16);
        static_assert(IAccess >= 0 && IAccess < TileWindow::NumAccessPerCoord);
        static_assert(Distribution::NDimP == 2 && Distribution::NDimX == 2);
        static_assert(Descriptor::is_static());
        constexpr auto distribution = Distribution{};
        constexpr auto descriptor   = Descriptor{};
        constexpr auto zero_index   = SFCYs::get_index(number<0>{});
        constexpr auto input_index  = SFCYs::get_index(number<IAccess>{});
        const array<index_t, 2> partition{0, 0};
        const auto zero = make_tensor_adaptor_coordinate(
            distribution.get_ps_ys_to_xs_adaptor(),
            container_concat(partition, to_array<index_t, zero_index.size()>(zero_index)));
        const auto next = make_tensor_adaptor_coordinate(
            distribution.get_ps_ys_to_xs_adaptor(),
            container_concat(partition, to_array<index_t, input_index.size()>(input_index)));
        return (descriptor.calculate_offset(next.get_bottom_index()) -
                descriptor.calculate_offset(zero.get_bottom_index())) *
               static_cast<index_t>(sizeof(typename Base::DataType));
    }

    template <index_t IAccess,
              typename TileWindow,
              index_t VPhysicalStride = 144,
              index_t WarpBegin       = 0,
              index_t WarpEnd         = 4>
    CK_TILE_HOST_DEVICE static constexpr bool ValidateOriginZeroDelta()
    {
        using Base         = typename TileWindow::Base;
        using SFCYs        = typename Base::Traits::SFC_Ys;
        using Distribution = typename Base::TileDstr;
        using View = remove_cvref_t<decltype(std::declval<TileWindow>().get_bottom_tensor_view())>;
        using Descriptor = typename View::TensorDesc;
        static_assert(TileWindow::NumAccessPerCoord == 8 || TileWindow::NumAccessPerCoord == 16);
        static_assert(Distribution::NDimP == 2 && Distribution::NDimX == 2);
        static_assert(Descriptor::is_static());
        constexpr auto distribution = Distribution{};
        constexpr auto descriptor   = Descriptor{};
        constexpr index_t kNumWarps =
            distribution.get_ps_ys_to_xs_adaptor().get_top_dimension_length(number<0>{});
        static_assert(kNumWarps == 4 || kNumWarps == 8);
        static_assert(WarpBegin >= 0 && WarpBegin < WarpEnd && WarpEnd <= kNumWarps);
        constexpr index_t kExpectedDelta = WindowByteDelta<IAccess, TileWindow>();
        if(descriptor.calculate_offset(make_multi_index(1, 0)) != VPhysicalStride)
            return false;
        constexpr auto zero_index  = SFCYs::get_index(number<0>{});
        constexpr auto input_index = SFCYs::get_index(number<IAccess>{});
        constexpr auto zero_arr    = to_array<index_t, zero_index.size()>(zero_index);
        constexpr auto input_arr   = to_array<index_t, input_index.size()>(input_index);
        for(index_t warp = WarpBegin; warp < WarpEnd; ++warp)
        {
            for(index_t lane = 0; lane < 32; ++lane)
            {
                const array<index_t, 2> partition{warp, lane};
                const auto zero = make_tensor_adaptor_coordinate(
                    distribution.get_ps_ys_to_xs_adaptor(), container_concat(partition, zero_arr));
                const auto next = make_tensor_adaptor_coordinate(
                    distribution.get_ps_ys_to_xs_adaptor(), container_concat(partition, input_arr));
                for(index_t stage_row : {index_t{0}, index_t{32}, index_t{64}})
                {
                    if(stage_row + 32 > descriptor.get_lengths()[number<0>{}])
                        continue;
                    const auto origin = make_multi_index(stage_row, 0);
                    const auto zero_offset =
                        descriptor.calculate_offset(zero.get_bottom_index() + origin);
                    const auto next_offset =
                        descriptor.calculate_offset(next.get_bottom_index() + origin);
                    if((next_offset - zero_offset) *
                           static_cast<index_t>(sizeof(typename Base::DataType)) !=
                       kExpectedDelta)
                        return false;
                }
            }
        }
        return true;
    }

    template <index_t IAccess,
              index_t VPhysicalStride = 144,
              typename DistributedTensor,
              typename TileWindow>
    CK_TILE_DEVICE static void Load(DistributedTensor& dst,
                                    const TileWindow& window,
                                    const FmhaTdmPreparedKRead::Address& base)
    {
        // Token-contiguous (vectorized KV) V tile: the access offset follows that layout.
        if constexpr(detail::fmha_tdm_is_token_contiguous_lds<TileWindow>())
        {
            auto address = FmhaTdmPreparedKRead::Prepare<IAccess>(window);
            address.byte_address =
                base.byte_address + FmhaTdmVecVRead::ByteDelta<IAccess, TileWindow>();
            FmhaTdmPreparedVRead::Load<IAccess>(dst, window, address);
        }
        else
            LoadRowMajor<IAccess, VPhysicalStride>(dst, window, base);
    }

    private:
    template <index_t IAccess,
              index_t VPhysicalStride = 144,
              typename DistributedTensor,
              typename TileWindow>
    CK_TILE_DEVICE static void LoadRowMajor(DistributedTensor& dst,
                                            const TileWindow& window,
                                            const FmhaTdmPreparedKRead::Address& base)
    {
        using Distribution = typename TileWindow::Base::TileDstr;
        constexpr index_t kNumWarps =
            Distribution{}.get_ps_ys_to_xs_adaptor().get_top_dimension_length(number<0>{});
        static_assert(ValidateOriginZeroDelta<IAccess, TileWindow, VPhysicalStride, 0, 4>());
        if constexpr(kNumWarps > 4)
        {
            static_assert(
                ValidateOriginZeroDelta<IAccess, TileWindow, VPhysicalStride, 4, kNumWarps>());
        }
        auto address         = FmhaTdmPreparedKRead::Prepare<IAccess>(window);
        address.byte_address = base.byte_address + WindowByteDelta<IAccess, TileWindow>();
        FmhaTdmPreparedVRead::Load<IAccess>(dst, window, address);
    }
};

} // namespace ck_tile
