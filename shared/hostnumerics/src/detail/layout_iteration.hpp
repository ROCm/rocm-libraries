// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <type_traits>

#include <roc/hostnumerics/layout.hpp>
#include <roc/hostnumerics/permutation.hpp>

namespace roc::hostnumerics::detail {
inline bool hasContiguousStrides(const Layout& layout,
                                 const std::ranges::input_range auto& fastestFirst) {
    uint64_t expectedStride = 1;
    for (const size_t dimension : fastestFirst) {
        const size_t extent = layout.shape().dimensions()[dimension];
        if (extent > 1 && (layout.strides()[dimension] < 0 ||
                           static_cast<uint64_t>(layout.strides()[dimension]) != expectedStride))
            return false;
        if (extent != 0 && expectedStride > std::numeric_limits<uint64_t>::max() / extent)
            return false;
        expectedStride *= extent;
    }
    return true;
}

inline bool isContiguousFirstDimensionFastest(const Layout& layout) {
    return hasContiguousStrides(layout, std::views::iota(size_t{0}, layout.shape().rank()));
}

inline bool isContiguousLastDimensionFastest(const Layout& layout) {
    return hasContiguousStrides(
        layout, std::views::reverse(std::views::iota(size_t{0}, layout.shape().rank())));
}

template <typename Function>
void forEachLayoutOffsetPairRunRange(const Layout& firstLayout, const Layout& secondLayout,
                                     const Permutation& indexOrder, size_t first, size_t pastLast,
                                     Function&& function) {
    const Shape& shape = firstLayout.shape();
    assert(shape == secondLayout.shape() && indexOrder.size() == shape.rank());
    assert(first <= pastLast && pastLast <= shape.elementCount());
    if (first == pastLast) return;
    if (shape.rank() == 0) {
        function(0, firstLayout.offset(), ptrdiff_t{0}, secondLayout.offset(), ptrdiff_t{0},
                 size_t{1});
        return;
    }

    const size_t innerDimension = indexOrder[indexOrder.size() - 1];
    const size_t innerSize = shape.dimensions()[innerDimension];

    while (first < pastLast) {
        const size_t outerIndex = first / innerSize;
        const size_t firstInner = first % innerSize;
        size_t remaining = outerIndex;
        using Unsigned = std::make_unsigned_t<ptrdiff_t>;
        Unsigned firstBase = static_cast<Unsigned>(firstLayout.offset());
        Unsigned secondBase = static_cast<Unsigned>(secondLayout.offset());

        for (size_t position = indexOrder.size() - 1; position > 0; --position) {
            const size_t dimension = indexOrder[position - 1];
            const size_t coordinate = remaining % shape.dimensions()[dimension];
            remaining /= shape.dimensions()[dimension];
            firstBase += static_cast<Unsigned>(coordinate) *
                         static_cast<Unsigned>(firstLayout.strides()[dimension]);
            secondBase += static_cast<Unsigned>(coordinate) *
                          static_cast<Unsigned>(secondLayout.strides()[dimension]);
        }

        const size_t count = std::min(innerSize - firstInner, pastLast - first);
        function(
            first,
            static_cast<ptrdiff_t>(
                firstBase + static_cast<Unsigned>(firstInner) *
                                static_cast<Unsigned>(firstLayout.strides()[innerDimension])),
            firstLayout.strides()[innerDimension],
            static_cast<ptrdiff_t>(
                secondBase + static_cast<Unsigned>(firstInner) *
                                 static_cast<Unsigned>(secondLayout.strides()[innerDimension])),
            secondLayout.strides()[innerDimension], count);
        first += count;
    }
}
}  // namespace roc::hostnumerics::detail
