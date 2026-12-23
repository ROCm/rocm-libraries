// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/layout.hpp>

#include "index_iteration.hpp"

namespace roc::hostnumerics::detail {
// The axes are a permutation of the layout dimensions, from slowest to fastest.
inline bool hasContiguousStrides(const Layout& layout,
                                 const std::ranges::bidirectional_range auto& axes) {
    uint64_t expectedStride = 1;
    for (const size_t dimension : std::views::reverse(axes)) {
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

inline bool isContiguous(const Layout& layout, std::span<const size_t> order) {
    return hasContiguousStrides(layout, validatedIndexOrder(layout.shape().rank(), order));
}

inline bool isContiguousLastDimensionFastest(const Layout& layout) {
    return hasContiguousStrides(layout, std::views::iota(size_t{0}, layout.shape().rank()));
}

struct OffsetPairRun {
    size_t firstIndex;
    StridedOffsets first;
    StridedOffsets second;
    size_t count;
    size_t indexStride = 1;

    template <typename Function>
    void forEach(Function&& function) const {
        for (size_t i = 0; i < count; ++i)
            function(firstIndex + i * indexStride, first[i], second[i]);
    }
};

template <typename Function>
void forEachOffsetPairRun(const Layout& firstLayout, const Layout& secondLayout,
                          const Permutation& indexOrder, const IndexRange& range,
                          Function&& function) {
    if (firstLayout.shape() != secondLayout.shape())
        throw std::runtime_error("Tensor offset traversal shape mismatch.");
    const Shape& shape = firstLayout.shape();
    validateCoordinateSelection(range, indexOrder, shape.rank(), shape.elementCount());
    const size_t total = range.count();
    if (total == 0) return;
    const auto axes = indexOrder.entries();
    const size_t step = range.stride();
    const auto selectedOffsets = [step](StridedOffsets offsets, size_t start, size_t count) {
        const ptrdiff_t base = offsets[start];
        // The two selected addresses are representable even for huge zero-stride axes.
        const ptrdiff_t stride =
            count > 1 && step != 1 ? offsets[start + step] - base : offsets.stride;
        return StridedOffsets{base, stride};
    };
    if (hasContiguousStrides(firstLayout, axes) && hasContiguousStrides(secondLayout, axes)) {
        function(OffsetPairRun{
            range.start(), selectedOffsets({firstLayout.offset(), 1}, range.start(), total),
            selectedOffsets({secondLayout.offset(), 1}, range.start(), total), total, step});
        return;
    }

    const size_t innerDimension = axes.back();
    const size_t innerSize = shape.dimensions()[innerDimension];

    size_t visited = 0;
    while (visited < total) {
        const size_t first = range.start() + visited * step;
        const size_t outerIndex = first / innerSize;
        const size_t firstInner = first % innerSize;
        size_t remaining = outerIndex;
        using Unsigned = std::make_unsigned_t<ptrdiff_t>;
        Unsigned firstBase = static_cast<Unsigned>(firstLayout.offset());
        Unsigned secondBase = static_cast<Unsigned>(secondLayout.offset());

        for (size_t position = axes.size() - 1; position > 0; --position) {
            const size_t dimension = axes[position - 1];
            const size_t coordinate = remaining % shape.dimensions()[dimension];
            remaining /= shape.dimensions()[dimension];
            firstBase += static_cast<Unsigned>(coordinate) *
                         static_cast<Unsigned>(firstLayout.strides()[dimension]);
            secondBase += static_cast<Unsigned>(coordinate) *
                          static_cast<Unsigned>(secondLayout.strides()[dimension]);
        }

        const size_t inRow = 1 + (innerSize - 1 - firstInner) / step;
        const size_t count = std::min(inRow, total - visited);
        const StridedOffsets a{static_cast<ptrdiff_t>(firstBase),
                               firstLayout.strides()[innerDimension]};
        const StridedOffsets b{static_cast<ptrdiff_t>(secondBase),
                               secondLayout.strides()[innerDimension]};
        function(OffsetPairRun{first, selectedOffsets(a, firstInner, count),
                               selectedOffsets(b, firstInner, count), count, step});
        visited += count;
    }
}

}  // namespace roc::hostnumerics::detail
