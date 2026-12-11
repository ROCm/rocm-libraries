// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <stdexcept>

#include <roc/hostnumerics/detail/counter_random.hpp>

namespace roc::hostnumerics::detail {
template <bool Checked = true>
inline int indexedUniformInteger(uint64_t seed, uint64_t domain, uint64_t index, int lower,
                                 int upper) {
    if (Checked && lower > upper)
        throw std::runtime_error("indexedUniformInteger lower bound exceeds upper bound.");
    const uint64_t range =
        static_cast<uint64_t>(static_cast<int64_t>(upper) - static_cast<int64_t>(lower) + 1);
    return static_cast<int>(static_cast<int64_t>(lower) +
                            static_cast<int64_t>(counterRandom(seed, domain, index) % range));
}
}  // namespace roc::hostnumerics::detail
