// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/tensor.hpp>

#include "index_selection.hpp"
#include "layout_iteration.hpp"

namespace roc::hostnumerics::detail {
// Project the input onto the axes that survive, one slice origin per output.
// Empty slices have no valid input addresses, so give them all offset zero.
inline Layout reductionOrigins(const Layout& input, auto isReduced) {
    const Shape& shape = input.shape();
    const bool empty = shape.elementCount() == 0;
    std::vector<size_t> dimensions;
    std::vector<ptrdiff_t> strides;
    for (size_t i = 0; i < shape.rank(); ++i) {
        if (isReduced(i)) continue;
        dimensions.push_back(shape[i]);
        strides.push_back(empty ? 0 : input.strides()[i]);
    }
    return Layout(Shape(std::move(dimensions)), std::move(strides), empty ? 0 : input.offset());
}

// A slice fixes the unreduced coordinates. Its terms follow the selected axes
// in the caller's order, varying the last one fastest.
class ReductionPlan {
   public:
    ReductionPlan(Tensor source, std::vector<size_t> axes)
        : input(std::move(source)), m_axes(std::move(axes)) {
        const Shape& shape = input.shape();
        std::vector<bool> reduced(shape.rank());
        for (size_t axis : m_axes) {
            if (axis >= shape.rank())
                throw std::runtime_error("Reduction axis exceeds input rank.");
            if (reduced[axis]) throw std::runtime_error("Reduction axes must be unique.");
            reduced[axis] = true;
        }
        m_origins = reductionOrigins(input.layout(), [&](size_t axis) { return reduced[axis]; });
        if (input.elementCount() == 0) return;

        m_inner = innerRun(std::array{&input.layout()}, m_axes);
        m_runCount = input.elementCount() / outputShape().elementCount() / m_inner.count;
    }

    const Shape& outputShape() const {
        return m_origins.shape();
    }

    template <typename Function>
    void forEachSlice(const Layout& output, Function function) const {
        IndexSelection::all(outputShape())
            .forEachRun(std::array{&m_origins, &output}, [&](OffsetRun<2> run) {
                run.forEach([&](size_t, ptrdiff_t base, ptrdiff_t destination) {
                    function(base, destination);
                });
            });
    }

    template <typename Function>
    void forEachRun(ptrdiff_t base, Function function) const {
        const Layout& layout = input.layout();
        const auto outerAxes = std::span(m_axes).first(m_inner.outerRank);
        for (size_t i = 0; i < m_runCount; ++i) {
            // Translate the offset on the reduced axes to this slice's origin.
            const auto offset = runOrigins(std::array{&layout}, outerAxes, i)[0].base;
            const auto first = base + (offset - layout.offset());
            function(StridedOffsets{first, m_inner.strides[0]}, m_inner.count);
        }
    }

    const Tensor input;

   private:
    Layout m_origins;
    std::vector<size_t> m_axes;
    size_t m_runCount = 0;
    InnerRun<1> m_inner{};
};
}  // namespace roc::hostnumerics::detail
