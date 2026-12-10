// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace roc::hostnumerics::detail {
// Returns value * factor if it fits ptrdiff_t. Plain multiplication would
// convert factor to size_t and wrap silently, and a signed product can
// overflow. Instead, compare unsigned magnitudes against the limit before
// multiplying. The magnitude of a negative factor is computed as
// -(factor + 1) + 1 because -PTRDIFF_MIN does not fit ptrdiff_t.
inline std::optional<ptrdiff_t> getOffsetMultiply(size_t value, ptrdiff_t factor) noexcept {
    if (value == 0 || factor == 0) return 0;
    const bool negative = factor < 0;
    const uintmax_t magnitude =
        negative ? static_cast<uintmax_t>(-(factor + 1)) + 1 : static_cast<uintmax_t>(factor);
    // A negative product can reach PTRDIFF_MIN, one past -PTRDIFF_MAX.
    const uintmax_t limit = static_cast<uintmax_t>(std::numeric_limits<ptrdiff_t>::max()) +
                            static_cast<uintmax_t>(negative);
    if (static_cast<uintmax_t>(value) > limit / magnitude) return std::nullopt;
    const uintmax_t product = static_cast<uintmax_t>(value) * magnitude;
    if (!negative) return static_cast<ptrdiff_t>(product);
    if (product == limit) return std::numeric_limits<ptrdiff_t>::min();
    return -static_cast<ptrdiff_t>(product);
}

// Returns left + right if it fits ptrdiff_t.
inline std::optional<ptrdiff_t> getOffsetAdd(ptrdiff_t left, ptrdiff_t right) noexcept {
    if ((right > 0 && left > std::numeric_limits<ptrdiff_t>::max() - right) ||
        (right < 0 && left < std::numeric_limits<ptrdiff_t>::min() - right))
        return std::nullopt;
    return left + right;
}
}  // namespace roc::hostnumerics::detail
