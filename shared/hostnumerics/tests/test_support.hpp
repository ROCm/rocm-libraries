// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <roc/hostnumerics/scalar_storage.hpp>

namespace roc::hostnumerics::test {
// Element conversions in tests truncate and wrap, as a C++ cast does. Most tests
// read and write exactly representable values, where the policy has no effect.
inline constexpr ScalarConversionOptions truncateAndWrap{IntegerRounding::TowardZero,
                                                         IntegerOverflow::ModuloWrap};

inline void require(bool condition, std::string_view message,
                    std::source_location location = std::source_location::current()) {
    if (!condition) {
        ADD_FAILURE_AT(location.file_name(), static_cast<int>(location.line())) << message;
        throw std::runtime_error(std::string(message));
    }
}

template <typename Exception, typename Function>
void requireThrows(Function&& function, std::string_view message) {
    try {
        std::forward<Function>(function)();
    } catch (const Exception&) {
        return;
    }
    require(false, message);
}

template <typename Function>
void requireError(Function&& function, std::string_view message) {
    requireThrows<std::runtime_error>(std::forward<Function>(function), message);
}
}  // namespace roc::hostnumerics::test
