// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace hipdnn_backend::test_utilities
{

#if defined(__GLIBC__)
/// True when a sanitizer replaces the allocator, so heapBytesInUse does not measure it.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool K_SANITIZED_ALLOCATOR = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) \
    || __has_feature(memory_sanitizer)
constexpr bool K_SANITIZED_ALLOCATOR = true;
#else
constexpr bool K_SANITIZED_ALLOCATOR = false;
#endif
#else
constexpr bool K_SANITIZED_ALLOCATOR = false;
#endif

/// Bytes the allocator currently hands out, summed over every arena.
inline size_t heapBytesInUse()
{
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33)
    return mallinfo2().uordblks;
#else
    return static_cast<size_t>(static_cast<unsigned int>(mallinfo().uordblks));
#endif
}
#endif

} // namespace hipdnn_backend::test_utilities
