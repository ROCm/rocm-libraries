// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace roc::hostnumerics::detail {
inline constexpr uint32_t counterRandomAlgorithmVersion = 1;

namespace counter_random_version_1 {
inline constexpr uint64_t domainOffset = 0x9e3779b97f4a7c15ULL;
inline constexpr uint64_t indexMultiplier = 0xbf58476d1ce4e5b9ULL;
inline constexpr uint64_t stateIncrement = 0x9e3779b97f4a7c15ULL;
inline constexpr uint64_t firstMixMultiplier = 0xbf58476d1ce4e5b9ULL;
inline constexpr uint64_t secondMixMultiplier = 0x94d049bb133111ebULL;
inline constexpr unsigned firstMixShift = 30;
inline constexpr unsigned secondMixShift = 27;
inline constexpr unsigned finalMixShift = 31;
}  // namespace counter_random_version_1

// Real values use one random sequence. Cartesian complex generation uses a
// different sequence for imaginary values so the two parts are not identical.
namespace generation_random_domain_version_1 {
inline constexpr uint64_t realComponent = 0;
inline constexpr uint64_t imaginaryComponent = 0x243f6a8885a308d3ULL;
}  // namespace generation_random_domain_version_1

inline constexpr uint64_t counterRandom(uint64_t seed, uint64_t domain, uint64_t index) {
    using namespace counter_random_version_1;
    uint64_t value = seed ^ (domain + domainOffset) ^ (index * indexMultiplier);
    value += stateIncrement;
    value = (value ^ (value >> firstMixShift)) * firstMixMultiplier;
    value = (value ^ (value >> secondMixShift)) * secondMixMultiplier;
    return value ^ (value >> finalMixShift);
}

inline constexpr double uniformUnitFromMantissa(uint64_t mantissa) {
    constexpr double inverseTwoTo53 = 1.0 / 9007199254740992.0;
    return (static_cast<double>(mantissa) + 0.5) * inverseTwoTo53;
}

inline constexpr double indexedUniformUnit(uint64_t seed, uint64_t domain, uint64_t index) {
    const uint64_t mantissa = counterRandom(seed, domain, index) >> 11;
    return uniformUnitFromMantissa(mantissa);
}
inline constexpr double uniformRealFromMantissa(uint64_t mantissa, double lower, double upper) {
    return lower + uniformUnitFromMantissa(mantissa) * (upper - lower);
}
}  // namespace roc::hostnumerics::detail
