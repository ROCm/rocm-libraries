// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include <roc/hostnumerics/tensor.hpp>

#include "test_support.hpp"

namespace roc::hostnumerics::test {
// Inspect the low bits of one scalar code independently of the production decoder.
inline uint32_t tensorRaw(const Tensor& tensor) {
    const auto storage = tensor.rawEncodedBackingStorage();
    const auto bits = scalarTypeInfo(tensor.type()).storageBits;
    require(bits <= 32 && storage.size() <= sizeof(uint32_t), "Scalar code exceeds 32 bits.");
    uint32_t raw = 0;
    for (size_t index = 0; index < storage.size(); ++index)
        raw |= std::to_integer<uint32_t>(storage[index]) << (index * 8);
    return bits == 32 ? raw : raw & ((1U << bits) - 1U);
}
}  // namespace roc::hostnumerics::test
