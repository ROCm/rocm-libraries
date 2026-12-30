// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <functional>
#include <span>

#include <roc/hostnumerics/generation.hpp>

namespace roc::hostnumerics::detail {
// Prepared once for a shape and destination encoding. Samplers borrow the
// recipe and accept the original coordinates and the zero-based sampling index.
using PreparedNumericalGenerator = std::function<double(std::span<const size_t>, size_t)>;
using PreparedRawGenerator = std::function<uint64_t(std::span<const size_t>, size_t)>;

PreparedNumericalGenerator prepareNumericalGenerator(const GenerationRecipe& recipe,
                                                     ScalarType destinationType,
                                                     const Shape& shape);
PreparedRawGenerator prepareRawGenerator(const GenerationRecipe& recipe, ScalarType destinationType,
                                         const Shape& shape);
}  // namespace roc::hostnumerics::detail
