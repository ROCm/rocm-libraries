// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <type_traits>

namespace roc::hostnumerics::detail {
template <typename T>
T wrappingAdd(T left, T right) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        using Unsigned = std::make_unsigned_t<T>;
        const Unsigned result = static_cast<Unsigned>(left) + static_cast<Unsigned>(right);
        return std::bit_cast<T>(result);
    } else {
        return left + right;
    }
}

template <typename T>
T wrappingMultiply(T left, T right) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        using Unsigned = std::make_unsigned_t<T>;
        const Unsigned result = static_cast<Unsigned>(left) * static_cast<Unsigned>(right);
        return std::bit_cast<T>(result);
    } else {
        return left * right;
    }
}

template <typename T>
T wrappingSubtract(T left, T right) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        using Unsigned = std::make_unsigned_t<T>;
        const Unsigned result = static_cast<Unsigned>(left) - static_cast<Unsigned>(right);
        return std::bit_cast<T>(result);
    } else {
        return left - right;
    }
}

template <typename T>
T wrappingNegate(T value) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        using Unsigned = std::make_unsigned_t<T>;
        return std::bit_cast<T>(Unsigned{0} - static_cast<Unsigned>(value));
    } else {
        return -value;
    }
}
}  // namespace roc::hostnumerics::detail
