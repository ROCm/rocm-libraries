// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/reference_validation.hpp"

#include <stdexcept>
#include <string>

#include "detail/layout_analysis.hpp"
#include "detail/tensor_storage.hpp"

namespace roc::hostnumerics::detail {
void validateNormalization(const Tensor& input, size_t axis, ScalarType outputType,
                           ScalarType accumulatorType, std::string_view operation) {
    if (!isConcreteScalarType(outputType))
        throw std::runtime_error(std::string(operation) + " output type is invalid.");
    if (axis >= input.shape().rank())
        throw std::runtime_error(std::string(operation) + " axis exceeds input rank.");
    if (input.shape()[axis] == 0)
        throw std::runtime_error(std::string(operation) + " axis must be nonempty.");
    if (accumulatorType != ScalarType::Float32 && accumulatorType != ScalarType::Float64)
        throw std::runtime_error(std::string(operation) +
                                 " requires a Float32 or Float64 accumulator.");
}

void validateNormalizationOutput(const Tensor& input, const Tensor& output,
                                 std::string_view operation) {
    if (output.shape() != input.shape())
        throw std::runtime_error(std::string(operation) + " input/output shapes differ.");
    requireProvablyDistinctDestinationElementOffsets(output, operation, "output");
    const auto in = input.rawEncodedBackingStorage();
    const auto out = output.rawEncodedBackingStorage();
    if (in.data() == out.data() && in.size() == out.size() && input.type() == output.type() &&
        input.layout() == output.layout())
        return;
    rejectOverlappingTensorStorage(
        output, input, "Normalization output overlaps input with a different storage mapping.");
}

void validateRuntimeVector(const Tensor& view, size_t expected, std::string_view operation,
                           const char* name) {
    if (view.shape().rank() != 1)
        throw std::runtime_error(std::string(operation) + " " + name + " must have rank 1.");
    if (view.shape()[0] != expected)
        throw std::runtime_error(std::string(operation) + " " + name + " length mismatch.");
}

void requireProvablyDistinctDestinationElementOffsets(const Tensor& destination,
                                                      std::string_view operation,
                                                      const char* destinationName) {
    if (!hasProvablyDistinctElementOffsets(destination.layout()))
        throw std::runtime_error(std::string(operation) + " " + destinationName +
                                 " must have distinct logical element offsets.");
}

void rejectOverlappingTensorStorage(const Tensor& destination, const Tensor& input,
                                    const char* message) {
    if (byteRangesOverlap(destination.rawEncodedBackingStorage(), input.rawEncodedBackingStorage()))
        throw std::runtime_error(message);
}
}  // namespace roc::hostnumerics::detail
