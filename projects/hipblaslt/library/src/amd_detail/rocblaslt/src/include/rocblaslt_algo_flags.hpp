// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// The flag bits in rocblaslt_matmul_algo::data[4]. rocblaslt_algo_fields.hpp
// (SolutionUID) and rocblaslt_adaptive_sm_count.hpp (adaptive-SM tag) both set
// and test bits in this byte, so both use these constants. This header has no
// other dependencies, so the HIP-free adaptive-SM code can include it.

#include <cstddef>
#include <cstdint>

namespace rocblaslt::algo
{
    // Byte of data[] that holds the flag bits.
    constexpr size_t c_flagsByte = 4;

    // Eligible for launch-time adaptive-SM re-selection (tagAlgo / algoTag).
    constexpr uint8_t c_adaptiveSmTagged = 1u << 0;

    // Bytes 8-15 hold a valid SolutionUID.
    constexpr uint8_t c_uidPresent = 1u << 1;

    static_assert((c_adaptiveSmTagged & c_uidPresent) == 0, "flag bits overlap");
} // namespace rocblaslt::algo
