// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

namespace hipdnn_test_sdk::utilities::pointwise
{

template <typename OutputType>
struct BinarySelect
{
    template <typename T>
    static bool toBool(T value)
    {
        if constexpr(std::is_same_v<T, bool>)
        {
            return value;
        }
        else if constexpr(std::is_convertible_v<T, bool>)
        {
            return static_cast<bool>(value);
        }
        else if constexpr(std::is_integral_v<T>)
        {
            return value != 0;
        }
        else
        {
            return static_cast<double>(value) != 0.0;
        }
    }

    template <typename Input0Type, typename Input1Type, typename MaskType>
    OutputType
        operator()(const Input0Type& input0, const Input1Type& input1, const MaskType& mask) const
    {
        return toBool(mask) ? static_cast<OutputType>(input0) : static_cast<OutputType>(input1);
    }
};

} // namespace hipdnn_test_sdk::utilities::pointwise
