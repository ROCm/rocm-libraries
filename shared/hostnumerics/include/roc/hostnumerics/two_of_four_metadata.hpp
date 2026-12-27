// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Each consecutive pair of UInt8 indices on axis names the two retained positions
// in a group of four. Require 0 <= first < second < 4. Pack first + 4 * second
// into the low nibble, then the next pair into the high nibble. An unpaired
// final group leaves the high nibble zero.
//
// The contiguous UInt8 result replaces the even axis extent n with ceil(n / 4).
// For example, [0, 2, 1, 3, 0, 1] produces [0xd8, 0x04].
Tensor encodeTwoOfFourMetadata(Tensor retainedIndices, size_t axis);

// Write the same bytes to a UInt8 tensor with the result shape. The layout must
// have provably distinct offsets and its backing storage must be disjoint from
// the input. Invalid arguments throw std::runtime_error before the first write.
void encodeTwoOfFourMetadataInto(Tensor retainedIndices, Tensor metadata, size_t axis);
}  // namespace roc::hostnumerics
