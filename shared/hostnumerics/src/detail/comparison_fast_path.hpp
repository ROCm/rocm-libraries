// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>

#include <roc/hostnumerics/comparison.hpp>

namespace roc::hostnumerics::detail {
struct ComparisonInvocation;

std::optional<ComparisonReport> exactEncodedComparisonReport(const Tensor& observed,
                                                             const Tensor& expected,
                                                             const ComparisonInvocation& options);

enum class MismatchCount { All, Any };

size_t countAllCloseMismatches(const Tensor& observed, const Tensor& expected,
                               const ComparisonInvocation& options, MismatchCount mode);
}  // namespace roc::hostnumerics::detail
