// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string_view>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics::detail {
void validateNormalization(const Tensor& input, size_t axis, ScalarType outputType,
                           ScalarType accumulatorType, std::string_view operation);
void validateNormalizationOutput(const Tensor& input, const Tensor& output,
                                 std::string_view operation);
void validateRuntimeVector(const Tensor& view, size_t expected, std::string_view operation,
                           const char* name);
void requireProvablyDistinctDestinationElementOffsets(const Tensor& destination,
                                                      std::string_view operation,
                                                      const char* destinationName);
void rejectOverlappingTensorStorage(const Tensor& destination, const Tensor& input,
                                    const char* message);
}  // namespace roc::hostnumerics::detail
