// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/CaseKey.hpp"

#include <algorithm>

namespace hipdnn_integration_tests::model_runner
{

std::uint64_t fnv1a64(std::string_view bytes, std::uint64_t hash)
{
    constexpr std::uint64_t PRIME = 0x100000001b3ULL;
    for(const char c : bytes)
    {
        hash ^= static_cast<std::uint8_t>(c);
        hash *= PRIME;
    }
    return hash;
}

std::uint64_t caseKey(std::vector<std::pair<std::string, std::string>> axisValues,
                      const std::map<std::string, std::string>& fills)
{
    std::stable_sort(axisValues.begin(), axisValues.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    std::uint64_t hash = FNV1A64_OFFSET_BASIS;
    for(const auto& [axis, value] : axisValues)
    {
        hash = fnv1a64(axis, hash);
        hash = fnv1a64("=", hash);
        hash = fnv1a64(value, hash);
        hash = fnv1a64("\n", hash);
    }
    for(const auto& [tensor, recipe] : fills)
    {
        hash = fnv1a64("#fill ", hash);
        hash = fnv1a64(tensor, hash);
        hash = fnv1a64("=", hash);
        hash = fnv1a64(recipe, hash);
        hash = fnv1a64("\n", hash);
    }
    return hash;
}

std::string toHex16(std::uint64_t value)
{
    static constexpr char DIGITS[] = "0123456789abcdef";
    std::string out(16, '0');
    for(int i = 15; i >= 0; --i)
    {
        out[static_cast<std::size_t>(i)] = DIGITS[value & 0xfU];
        value >>= 4U;
    }
    return out;
}

} // namespace hipdnn_integration_tests::model_runner
