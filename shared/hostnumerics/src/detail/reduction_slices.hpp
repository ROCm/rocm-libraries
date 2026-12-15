// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/shape.hpp>

namespace roc::hostnumerics::detail {
// A slice fixes the unreduced coordinates. Visit the selected axes in the
// caller's order, varying the last one fastest, including for strided inputs.
class ReductionPlan {
   public:
    ReductionPlan(const Shape& input, std::span<const size_t> axes)
        : m_input(input), m_axes(axes.begin(), axes.end()) {
        std::vector<bool> reduced(input.rank());
        for (size_t axis : axes) {
            if (axis >= input.rank())
                throw std::runtime_error("Reduction axis exceeds input rank.");
            if (reduced[axis]) throw std::runtime_error("Reduction axes must be unique.");
            reduced[axis] = true;
            m_empty |= input[axis] == 0;
        }
        std::vector<size_t> dimensions;
        for (size_t i = 0; i < input.rank(); ++i) {
            if (reduced[i]) continue;
            m_kept.push_back(i);
            dimensions.push_back(input[i]);
        }
        outputShape = Shape(std::move(dimensions));
    }

    template <typename Function>
    void forEachSlice(Function function) const {
        std::vector<size_t> index(m_input.rank());
        outputShape.forEachCoordinateLastDimensionFastest([&](auto output) {
            for (size_t i = 0; i < m_kept.size(); ++i) index[m_kept[i]] = output[i];
            function(output, [&](auto consume) {
                if (m_empty) return;
                for (;;) {
                    consume(std::span<const size_t>(index));
                    size_t i = m_axes.size();
                    for (;;) {
                        if (i == 0) return;
                        const size_t axis = m_axes[--i];
                        if (++index[axis] < m_input[axis]) break;
                        index[axis] = 0;
                    }
                }
            });
        });
    }

    Shape outputShape;

   private:
    Shape m_input;
    std::vector<size_t> m_axes;
    std::vector<size_t> m_kept;
    bool m_empty = false;
};
}  // namespace roc::hostnumerics::detail
