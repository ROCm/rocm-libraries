// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core/config.hpp"
#include "ck_tile/core/container/multi_index.hpp"
#include "ck_tile/core/container/container_helper.hpp"
#include "ck_tile/core/container/statically_indexed_array.hpp"
#include "ck_tile/core/utility/functional.hpp"
#include "ck_tile/core/utility/type_traits.hpp"

namespace ck_tile {

template <typename TensorLengths,
          typename DimAccessOrder,
          typename ScalarsPerAccess,
          bool SnakeCurved = true> // # of scalars per access in each dimension
struct space_filling_curve
{
    static constexpr index_t TensorSize =
        reduce_on_sequence(TensorLengths{}, multiplies<>{}, number<1>{});
    static_assert(0 < TensorSize,
                  "space_filling_curve should be used to access a non-empty tensor");

    static constexpr index_t nDim = TensorLengths::size();

    using Index = multi_index<nDim>;

    static constexpr index_t ScalarPerVector =
        reduce_on_sequence(ScalarsPerAccess{}, multiplies<>{}, number<1>{});

    static constexpr auto access_lengths   = TensorLengths{} / ScalarsPerAccess{};
    static constexpr auto dim_access_order = DimAccessOrder{};
    static constexpr auto ordered_access_lengths =
        container_reorder_given_new2old(access_lengths, dim_access_order);

    static constexpr auto I0 = number<0>{};
    static constexpr auto I1 = number<1>{};

    CK_TILE_HOST_DEVICE static constexpr index_t get_num_of_access()
    {
        static_assert(TensorLengths::size() == ScalarsPerAccess::size());
        static_assert(TensorLengths{} % ScalarsPerAccess{} ==
                      typename uniform_sequence_gen<TensorLengths::size(), 0>::type{});

        return reduce_on_sequence(TensorLengths{}, multiplies<>{}, number<1>{}) / ScalarPerVector;
    }

    template <index_t AccessIdx1dHead, index_t AccessIdx1dTail>
    static CK_TILE_HOST_DEVICE constexpr auto get_step_between(number<AccessIdx1dHead>,
                                                               number<AccessIdx1dTail>)
    {
        static_assert(AccessIdx1dHead >= 0 && AccessIdx1dHead < get_num_of_access(),
                      "1D index out of range");
        static_assert(AccessIdx1dTail >= 0 && AccessIdx1dTail < get_num_of_access(),
                      "1D index out of range");

        constexpr auto idx_head = get_index(number<AccessIdx1dHead>{});
        constexpr auto idx_tail = get_index(number<AccessIdx1dTail>{});
        return idx_tail - idx_head;
    }

    template <index_t AccessIdx1d>
    static CK_TILE_HOST_DEVICE constexpr auto get_forward_step(number<AccessIdx1d>)
    {
        static_assert(AccessIdx1d < get_num_of_access(), "1D index should be larger than 0");
        return get_step_between(number<AccessIdx1d>{}, number<AccessIdx1d + 1>{});
    }

    template <index_t AccessIdx1d>
    static CK_TILE_HOST_DEVICE constexpr auto get_backward_step(number<AccessIdx1d>)
    {
        static_assert(AccessIdx1d > 0, "1D index should be larger than 0");

        return get_step_between(number<AccessIdx1d>{}, number<AccessIdx1d - 1>{});
    }

    static CK_TILE_HOST_DEVICE constexpr Index _get_index_val(index_t idx_1d)
    {
        index_t ord_len[nDim]    = {};
        index_t order[nDim]      = {};
        index_t spv[nDim]        = {};
        for(index_t d = 0; d < nDim; ++d)
        {
            ord_len[d] = ordered_access_lengths[d];
            order[d]   = dim_access_order[d];
            spv[d]     = ScalarsPerAccess::at(d);
        }

        index_t strides[nDim] = {};
        strides[nDim - 1]     = 1;
        for(index_t d = nDim - 2; d >= 0; --d)
        {
            strides[d] = strides[d + 1] * ord_len[d + 1];
        }

        index_t ord_idx[nDim] = {};
        index_t rem           = idx_1d;
        for(index_t d = 0; d < nDim; ++d)
        {
            ord_idx[d] = rem / strides[d];
            rem -= ord_idx[d] * strides[d];
        }

        index_t snaked[nDim] = {};
        snaked[0]            = ord_idx[0];
        for(index_t d = 1; d < nDim; ++d)
        {
            if constexpr(SnakeCurved)
            {
                index_t tmp = ord_idx[0];
                for(index_t j = 1; j < d; ++j)
                {
                    tmp = tmp * ord_len[j] + ord_idx[j];
                }
                snaked[d] = (tmp % 2 == 0) ? ord_idx[d] : (ord_len[d] - 1 - ord_idx[d]);
            }
            else
            {
                snaked[d] = ord_idx[d];
            }
        }

        Index idx_md{};
        for(index_t d = 0; d < nDim; ++d)
        {
            idx_md[order[d]] = snaked[d] * spv[order[d]];
        }
        return idx_md;
    }

    template <index_t AccessIdx1d>
    static CK_TILE_HOST_DEVICE constexpr Index _get_index(number<AccessIdx1d>)
    {
        return _get_index_val(AccessIdx1d);
    }

    template <index_t AccessIdx1d, std::size_t... Is>
    static CK_TILE_HOST_DEVICE constexpr auto
    _get_index_tuple_impl(std::index_sequence<Is...>)
    {
        constexpr auto idx = _get_index_val(AccessIdx1d);
        return make_tuple(number<idx[Is]>{}...);
    }

    // FIXME: return tuple of number<>, which is compile time only variable
    template <index_t AccessIdx1d>
    static CK_TILE_HOST_DEVICE constexpr auto get_index(number<AccessIdx1d>)
    {
        return _get_index_tuple_impl<AccessIdx1d>(std::make_index_sequence<nDim>{});
    }
};

} // namespace ck_tile
