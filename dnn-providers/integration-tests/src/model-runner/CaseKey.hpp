// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hipdnn_integration_tests::model_runner
{

inline constexpr std::uint64_t FNV1A64_OFFSET_BASIS = 0xcbf29ce484222325ULL;

// 64-bit FNV-1a over `bytes`, continued from `hash`.
std::uint64_t fnv1a64(std::string_view bytes, std::uint64_t hash = FNV1A64_OFFSET_BASIS);

// The case key: FNV-1a over "axis=value\n" for each pair, pairs sorted by axis id.
std::uint64_t caseKey(std::vector<std::pair<std::string, std::string>> axisValues);

// 16 lowercase hex digits.
std::string toHex16(std::uint64_t value);

} // namespace hipdnn_integration_tests::model_runner
