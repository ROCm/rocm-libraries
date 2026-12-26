// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>

namespace hipdnn_test_sdk::utilities
{

// Keep masks of Philox4x32-10 dropout at probability 0.25, computed once with an independent
// pure-Python implementation (arbitrary-precision integers, checked against the three Random123
// known answers) of the SEM-015 recipe, for seeds and offsets the unit tests could otherwise only
// compare with the C++ generator itself: a seed and offset in [2^31, 2^32), above 2^32, and
// negative as INT64 (they wrap modulo 2^64).
//
// A mask is [1, heads, 4, 4]; row (h * 4 + i) holds keep bits in its low four bits, bit j
// being key j. A [1, 4, 4, 4] mask begins with the [1, 2, 4, 4] one of the same seed and offset.
struct PhiloxKnownMask
{
    const char* name;
    int64_t seed;
    int64_t offset;
    std::array<uint8_t, 16> rows; // heads = 4; the first eight rows are the heads = 2 mask
};

inline constexpr std::array<PhiloxKnownMask, 3> PHILOX_KNOWN_MASKS = {{
    {"SeedAndOffsetAbove2Pow31",
     0x80000007LL,
     0x80000003LL,
     {10, 13, 3, 9, 14, 11, 4, 9, 8, 14, 13, 14, 15, 13, 11, 7}},
    {"SeedAndOffsetAbove2Pow32",
     0x123456789LL,
     0x100000005LL,
     {5, 15, 13, 11, 7, 14, 15, 7, 14, 14, 15, 14, 9, 15, 7, 15}},
    {"NegativeSeedAndOffset",
     -1LL,
     -3LL,
     {3, 7, 11, 11, 3, 7, 4, 14, 15, 15, 11, 15, 13, 14, 14, 11}},
}};

// Whether element (head, row, key) of a [1, heads, 4, 4] mask is kept.
inline bool
    philoxKnownMaskKeeps(const PhiloxKnownMask& mask, int64_t head, int64_t row, int64_t key)
{
    return ((mask.rows[static_cast<size_t>(head * 4 + row)] >> key) & 1U) != 0U;
}

} // namespace hipdnn_test_sdk::utilities
