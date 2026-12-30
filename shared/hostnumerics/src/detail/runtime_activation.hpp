// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <roc/hostnumerics/activation.hpp>

namespace roc::hostnumerics::detail {
// Integer computation requires integral parameters, including when a scale
// is supplied as a rank-zero floating-point tensor.
template <typename T>
T checkedRuntimeScalar(double value, const char* name) {
    if constexpr (std::is_integral_v<T>) {
        static_assert(std::is_same_v<T, int32_t>);
        if (std::trunc(value) != value || value < std::numeric_limits<T>::lowest() ||
            value > std::numeric_limits<T>::max())
            throw std::runtime_error(std::string("Integer reference accumulator has invalid ") +
                                     name + ".");
    }
    return static_cast<T>(value);
}

// Bind and check parameters once, before writing any tensor elements.
template <typename T>
std::function<T(T)> bindActivation(const ActivationFunction& function, bool gradient = false);
}  // namespace roc::hostnumerics::detail
