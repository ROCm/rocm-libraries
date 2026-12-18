// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Whether this translation unit is built with a sanitizer that reserves a large shadow address space
// (AddressSanitizer, MemorySanitizer, ThreadSanitizer), and the memory caps that follows from. Such a
// sanitizer maps terabytes of shadow memory at start, which an address-space cap (RLIMIT_AS) counts: a cap
// set before the shadow is mapped stops the process from starting, one set after makes every later mapping
// fail. So a sanitizer build sets no memory cap (the worker's and the CLI's); deadlines still apply.
// Detected from the compiler (__has_feature for Clang, __SANITIZE_ADDRESS__ / __SANITIZE_THREAD__ for GCC)
// and from the ADDRESS_SANITIZER definition dnn-providers/cmake/Sanitizers.cmake adds.
#pragma once

#include <cstdint>

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(memory_sanitizer) \
    || __has_feature(thread_sanitizer)
#define JITKC_SANITIZER_BUILD 1
#endif
#endif
#if !defined(JITKC_SANITIZER_BUILD)                                   \
    && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) \
        || defined(ADDRESS_SANITIZER))
#define JITKC_SANITIZER_BUILD 1
#endif

namespace jitkc
{

#if defined(JITKC_SANITIZER_BUILD)
inline constexpr bool SANITIZER_BUILD = true;
#else
inline constexpr bool SANITIZER_BUILD = false;
#endif

// The memory cap to apply for a requested one: 0 (none) in a sanitizer build, else the request. `sanitized`
// is for tests.
constexpr uint64_t effectiveMemoryCap(uint64_t requestedBytes, bool sanitized = SANITIZER_BUILD)
{
    return sanitized ? 0 : requestedBytes;
}

} // namespace jitkc
