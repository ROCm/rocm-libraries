// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>

#include <roc/hostnumerics/expected.hpp>

namespace roc::hostnumerics::detail {
enum class LayoutError {
    ExtentOutOfRange,
    ContiguousStrideOverflow,
    OffsetMultiplyOverflow,
    OffsetAddOverflow,
    OrderRankMismatch,
    CoordinateRankMismatch,
    CoordinateOutOfRange,
};

// Rank failures carry the supplied and expected ranks without an axis. Coordinate
// and extent failures also identify the axis. Arithmetic overflows carry only an axis.
struct LayoutFailure {
    LayoutError error;
    std::optional<size_t> dimension;
    std::optional<size_t> value;
    std::optional<size_t> limit;

    std::string message() const {
        switch (error) {
            case LayoutError::OrderRankMismatch:
                return "Tensor layout order rank " + std::to_string(*value) +
                       " does not match shape rank " + std::to_string(*limit) + ".";
            case LayoutError::ExtentOutOfRange:
                return "Tensor extent " + std::to_string(*value) + " in dimension " +
                       std::to_string(*dimension) + " exceeds ptrdiff_t.";
            case LayoutError::ContiguousStrideOverflow:
                return "Tensor contiguous stride overflow in dimension " +
                       std::to_string(*dimension) + ".";
            case LayoutError::OffsetMultiplyOverflow:
                return "Tensor layout offset multiplication overflow in dimension " +
                       std::to_string(*dimension) + ".";
            case LayoutError::OffsetAddOverflow:
                return "Tensor layout offset addition overflow in dimension " +
                       std::to_string(*dimension) + ".";
            case LayoutError::CoordinateRankMismatch:
                return "Tensor coordinate rank " + std::to_string(*value) +
                       " does not match shape rank " + std::to_string(*limit) + ".";
            case LayoutError::CoordinateOutOfRange:
                return "Tensor coordinate " + std::to_string(*value) + " in dimension " +
                       std::to_string(*dimension) + " is outside [0, " + std::to_string(*limit) +
                       ").";
        }
        return "Unknown LayoutError failure.";
    }
};

class LayoutOffset {
   public:
    // Returns value * factor if it fits ptrdiff_t. Plain multiplication would
    // convert factor to size_t and wrap silently, and a signed product can
    // overflow. Instead, compare unsigned magnitudes against the limit before
    // multiplying. The magnitude of a negative factor is computed as
    // -(factor + 1) + 1 because -PTRDIFF_MIN does not fit ptrdiff_t.
    static std::optional<ptrdiff_t> getOffsetMultiply(size_t value, ptrdiff_t factor) noexcept {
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

    static std::optional<ptrdiff_t> getOffsetAdd(ptrdiff_t left, ptrdiff_t right) noexcept {
        if ((right > 0 && left > std::numeric_limits<ptrdiff_t>::max() - right) ||
            (right < 0 && left < std::numeric_limits<ptrdiff_t>::min() - right))
            return std::nullopt;
        return left + right;
    }
    // Layout construction establishes matching extent and stride ranks. Coordinate
    // validation and arithmetic return failures without owning metadata or messages.
    static Expected<ptrdiff_t, LayoutFailure> getElementOffset(
        std::span<const size_t> dimensions, std::span<const ptrdiff_t> strides, ptrdiff_t offset,
        std::span<const size_t> indices) noexcept {
        assert(dimensions.size() == strides.size() && "Extent and stride ranks must match.");
        if (indices.size() != dimensions.size())
            return Unexpected(LayoutFailure{LayoutError::CoordinateRankMismatch, std::nullopt,
                                            indices.size(), dimensions.size()});

        for (size_t dimension = 0; dimension < indices.size(); ++dimension) {
            if (indices[dimension] >= dimensions[dimension])
                return Unexpected(LayoutFailure{LayoutError::CoordinateOutOfRange, dimension,
                                                indices[dimension], dimensions[dimension]});
        }
        ptrdiff_t result = offset;
        for (size_t dimension = 0; dimension < indices.size(); ++dimension) {
            const auto delta = getOffsetMultiply(indices[dimension], strides[dimension]);
            if (!delta)
                return Unexpected(LayoutFailure{LayoutError::OffsetMultiplyOverflow, dimension,
                                                std::nullopt, std::nullopt});
            const auto sum = getOffsetAdd(result, *delta);
            if (!sum)
                return Unexpected(LayoutFailure{LayoutError::OffsetAddOverflow, dimension,
                                                std::nullopt, std::nullopt});
            result = *sum;
        }
        return result;
    }

   private:
    LayoutOffset() = delete;
};
}  // namespace roc::hostnumerics::detail
