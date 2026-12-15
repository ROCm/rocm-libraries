// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

#include <roc/hostnumerics/softmax.hpp>

#include "detail/index_iteration.hpp"
#include "detail/reference_validation.hpp"
#include "detail/tensor_access.hpp"

namespace roc::hostnumerics {
namespace {
template <typename Accumulator>
void softmax(const Tensor& source, const Tensor& destination, size_t axis) {
    if (source.elementCount() == 0) return;
    const detail::RuntimeTensorReader<Accumulator> input(source);
    const detail::RuntimeTensorWriter<Accumulator> output(destination);
    const size_t axisElements = source.shape()[axis];
    const Shape sliceShape = detail::projectWithoutAxis(source.shape(), axis);
    std::vector<Accumulator> exponentials(axisElements);

    detail::forEachAxisSlice(sliceShape, axis, [&](std::span<const size_t> origin, auto) {
        const auto load = input.alongAxis(origin, axis);
        const auto store = output.alongAxis(origin, axis);
        Accumulator maximum = load(0);
        for (size_t index = 1; index < axisElements; ++index)
            maximum = std::max(maximum, load(index));

        Accumulator sum = Accumulator(0);
        for (size_t index = 0; index < axisElements; ++index) {
            const Accumulator value = std::exp(load(index) - maximum);
            exponentials[index] = value;
            sum += value;
        }
        for (size_t index = 0; index < axisElements; ++index)
            store(index, exponentials[index] / sum);
    });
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
