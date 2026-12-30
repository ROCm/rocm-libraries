// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace roc::hostnumerics::detail {
// The caller has checked that 0 <= first < second < 4.
constexpr uint8_t twoOfFourMetadataNibble(uint8_t first, uint8_t second) noexcept {
    return static_cast<uint8_t>(first | (second << 2));
}
}  // namespace roc::hostnumerics::detail
