// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>

namespace hipdnn_test_sdk::detail
{

/// Writes @p source into @p target reflected along every spatial axis (all axes after the first
/// two, which are kept): element (k, c, t, r, s) lands at (k, c, T-1-t, R-1-r, S-1-s). The two may
/// have different strides but must have the same dims. True convolution is cross-correlation with
/// the filter reflected this way, and the reflection is its own inverse.
template <typename T>
void reflectSpatialInto(const hipdnn_data_sdk::utilities::TensorBase<T>& source,
                        hipdnn_data_sdk::utilities::TensorBase<T>& target)
{
    const auto& dims = source.dims();
    for(const auto extent : dims)
    {
        if(extent < 1)
        {
            return;
        }
    }
    std::vector<int64_t> index(dims.size(), 0);
    std::vector<int64_t> mirror(dims.size(), 0);
    while(true)
    {
        for(size_t axis = 0; axis < dims.size(); ++axis)
        {
            mirror[axis] = axis < 2 ? index[axis] : dims[axis] - 1 - index[axis];
        }
        target.setHostValue(source.getHostValue(index), mirror);
        size_t axis = dims.size();
        while(axis > 0)
        {
            --axis;
            if(++index[axis] < dims[axis])
            {
                break;
            }
            index[axis] = 0;
            if(axis == 0)
            {
                return;
            }
        }
    }
}

/// @p filter reflected along every spatial axis, as a new tensor of the same dims and strides.
template <typename T>
hipdnn_data_sdk::utilities::Tensor<T>
    reflectedFilter(const hipdnn_data_sdk::utilities::TensorBase<T>& filter)
{
    hipdnn_data_sdk::utilities::Tensor<T> reflected(filter.dims(), filter.strides());
    reflectSpatialInto(filter, reflected);
    return reflected;
}

} // namespace hipdnn_test_sdk::detail
