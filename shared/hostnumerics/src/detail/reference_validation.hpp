// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string_view>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics::detail {
void requireProvablyDistinctDestinationElementOffsets(const Tensor& destination,
                                                      std::string_view operation,
                                                      const char* destinationName);
void rejectOverlappingTensorStorage(const Tensor& destination, const Tensor& input,
                                    const char* message);
}  // namespace roc::hostnumerics::detail
