// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <span>

#include <roc/hostnumerics/softmax.hpp>

#include "detail/axis_operations.hpp"
#include "detail/index_iteration.hpp"
#include "detail/reference_validation.hpp"

namespace roc::hostnumerics {
namespace {
template <typename Accumulator>
void softmax(const Tensor& source, const Tensor& destination, size_t axis) {
    const auto normalize = [](std::span<Accumulator> values, auto) {
        const auto maximum = std::ranges::max(values);
        for (auto& value : values) value = std::exp(value - maximum);
        const auto sum = detail::compensatedSum(values);
        for (auto& value : values) value /= sum;
    };
    const Shape sliceShape = detail::projectWithoutAxis(source.shape(), axis);
    detail::transformAxisSlices<Accumulator>(source, destination, axis, sliceShape, normalize);
}

void runSoftmax(const Tensor& input, const Tensor& output, size_t axis,
                ScalarType accumulatorType) {
    if (accumulatorType == ScalarType::Float32) return softmax<float>(input, output, axis);
    return softmax<double>(input, output, axis);
}
}  // namespace

void referenceSoftmaxInto(Tensor input, Tensor output, size_t axis, ScalarType accumulatorType) {
    detail::validateNormalization(input, axis, output.type(), accumulatorType, "Reference softmax");
    detail::validateNormalizationOutput(input, output, "Reference softmax");
    runSoftmax(input, output, axis, accumulatorType);
}

Tensor referenceSoftmax(Tensor input, size_t axis, ScalarType outputType,
                        ScalarType accumulatorType) {
    detail::validateNormalization(input, axis, outputType, accumulatorType, "Reference softmax");
    Tensor output(outputType, input.shape());
    runSoftmax(input, output, axis, accumulatorType);
    return output;
}
}  // namespace roc::hostnumerics
