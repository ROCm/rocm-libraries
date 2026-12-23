// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <functional>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include <roc/hostnumerics/shape.hpp>

#include "layout_iteration.hpp"

namespace roc::hostnumerics::detail {
// A validated logical selection and the order in which its flat indices are interpreted.
// Keep ranges compact. Only irregular sets need a table for parallel random access.
class IndexSelection {
   public:
    IndexSelection(const Shape& shape, IndexRange range, Permutation order)
        : m_order(std::move(order)), m_indices(range) {
        validateCoordinateSelection(range, m_order, shape.rank(), shape.elementCount());
    }

    IndexSelection(const Shape& shape, const std::set<size_t>& indices, Permutation order)
        : m_order(std::move(order)), m_indices(IndexRange::all(0)) {
        validateShapeOrder(m_order, shape.rank());
        if (indices.empty()) return;
        const size_t first = *indices.begin();
        const size_t last = *indices.rbegin();
        if (last >= shape.elementCount())
            throw std::runtime_error("Explicit index exceeds logical element count.");
        if (last - first == indices.size() - 1)
            m_indices = IndexRange(first, last + 1, 1);
        else
            m_indices.emplace<std::vector<size_t>>(indices.begin(), indices.end());
    }

    template <typename Indices>
    IndexSelection(const Shape& shape, const Indices& indices, LastDimensionFastest)
        : IndexSelection(shape, indices, Permutation::identity(shape.rank())) {}

    static IndexSelection all(const Shape& shape) {
        return {shape, IndexRange::all(shape.elementCount()), LastDimensionFastest{}};
    }

    const Permutation& order() const noexcept {
        return m_order;
    }

    size_t size() const {
        if (const auto* range = asRange()) return range->count();
        return std::get<std::vector<size_t>>(m_indices).size();
    }

    size_t operator[](size_t ordinal) const {
        assert(ordinal < size());
        if (const auto* range = asRange()) return range->start() + ordinal * range->stride();
        return std::get<std::vector<size_t>>(m_indices)[ordinal];
    }

    const IndexRange* asRange() const noexcept {
        return std::get_if<IndexRange>(&m_indices);
    }

    template <CoordinateVisitor Function>
    void forEachCoordinate(const Shape& shape, Function&& function) const {
        std::visit(
            [&](const auto& indices) { shape.forEachCoordinate(indices, m_order, function); },
            m_indices);
    }

    template <size_t N, typename Function>
    void forEachRun(const std::array<const Layout*, N>& layouts, Function&& function) const {
        // Share the traversal across codecs. The callback is synchronous and borrowed per run.
        visitRuns<N>(layouts, std::ref(function));
    }

   private:
    template <size_t N>
    void visitRuns(const std::array<const Layout*, N>& layouts,
                   const std::function<void(const OffsetRun<N>&)>& function) const {
        if (const auto* range = asRange())
            return forEachOffsetRun(layouts, m_order, *range, function);
        const Shape& shape = traversalShape(layouts);
        forEachCoordinate(shape, [&](size_t index, std::span<const size_t> coordinates) {
            OffsetRun<N> run{{}, index, 1, 1};
            for (size_t i = 0; i < N; ++i)
                run.offsets[i] = {preparedElementOffset(*layouts[i], coordinates), 0};
            function(run);
        });
    }

    Permutation m_order;
    std::variant<IndexRange, std::vector<size_t>> m_indices;
};
}  // namespace roc::hostnumerics::detail
