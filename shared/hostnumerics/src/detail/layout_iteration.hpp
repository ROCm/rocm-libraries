// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>

#include <roc/hostnumerics/detail/layout_offset.hpp>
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

template <size_t N>
struct OffsetRun {
    std::array<StridedOffsets, N> offsets;
    size_t firstIndex;
    size_t count;
    size_t indexStride;

    template <typename Function>
    void forEach(Function&& function) const {
        [&]<size_t... I>(std::index_sequence<I...>) {
            for (size_t i = 0; i < count; ++i)
                function(firstIndex + i * indexStride, offsets[I][i]...);
        }(std::make_index_sequence<N>{});
    }
};

template <size_t N>
const Shape& traversalShape(const std::array<const Layout*, N>& layouts) {
    static_assert(N > 0);
    const Shape& shape = layouts.front()->shape();
    for (size_t i = 1; i < N; ++i)
        if (layouts[i]->shape() != shape)
            throw std::runtime_error("Tensor offset traversal shape mismatch.");
    return shape;
}

// Compute the origins together, with coordinates outside the given axes set to zero.
template <size_t N>
std::array<StridedOffsets, N> runOrigins(const std::array<const Layout*, N>& layouts,
                                         std::span<const size_t> axes, size_t index) {
    std::array<StridedOffsets, N> offsets{};
    for (size_t i = 0; i < N; ++i) offsets[i].base = layouts[i]->offset();
    const auto dimensions = layouts.front()->shape().dimensions();
    for (size_t position = axes.size(); position > 0 && index != 0; --position) {
        const size_t axis = axes[position - 1];
        size_t coordinate = index;
        if (position > 1) {
            coordinate %= dimensions[axis];
            index /= dimensions[axis];
        }
        for (size_t i = 0; i < N; ++i)
            offsets[i].base =
                StridedOffsets{offsets[i].base, layouts[i]->strides()[axis]}[coordinate];
    }
    return offsets;
}

template <size_t N>
struct InnerRun {
    size_t outerRank;
    size_t count;
    std::array<ptrdiff_t, N> strides;
};

// The layouts have the same nonempty shape. Fold the fastest selected axes
// while every layout walks them with a constant stride, including zero or negative.
template <size_t N>
InnerRun<N> innerRun(const std::array<const Layout*, N>& layouts, std::span<const size_t> axes) {
    const auto dimensions = layouts.front()->shape().dimensions();
    size_t outerRank = axes.size();
    size_t count = 1;
    std::array<ptrdiff_t, N> strides{};
    for (; outerRank > 0; --outerRank) {
        const size_t axis = axes[outerRank - 1];
        if (dimensions[axis] == 1) continue;
        if (count == 1) {
            for (size_t i = 0; i < N; ++i) strides[i] = layouts[i]->strides()[axis];
        } else {
            size_t i = 0;
            while (i < N && getOffsetMultiply(count, strides[i]) == layouts[i]->strides()[axis])
                ++i;
            if (i != N) break;
        }
        count *= dimensions[axis];
    }
    return {outerRank, count, strides};
}

template <size_t N, typename Function>
void forEachOffsetRun(const std::array<const Layout*, N>& layouts, const Permutation& order,
                      const IndexRange& range, Function&& function) {
    const Shape& shape = traversalShape(layouts);
    validateCoordinateSelection(range, order, shape.rank(), shape.elementCount());
    const size_t total = range.count();
    if (total == 0) return;

    const auto [outerRank, innerSize, strides] = innerRun(layouts, order.entries());
    const size_t step = range.stride();
    size_t visited = 0;
    while (visited < total) {
        const size_t first = range.start() + visited * step;
        const size_t inner = first % innerSize;
        const size_t count = std::min(total - visited, 1 + (innerSize - 1 - inner) / step);
        auto offsets = runOrigins(layouts, order.entries().first(outerRank), first / innerSize);
        for (size_t i = 0; i < N; ++i) {
            const StridedOffsets row{offsets[i].base, strides[i]};
            const ptrdiff_t base = row[inner];
            // A large step may exceed PTRDIFF_MAX even when both offsets are zero.
            const ptrdiff_t stride = count > 1 && step != 1 ? row[inner + step] - base : row.stride;
            offsets[i] = {base, stride};
        }
        function(OffsetRun<N>{offsets, first, count, step});
        visited += count;
    }
}

}  // namespace roc::hostnumerics::detail
