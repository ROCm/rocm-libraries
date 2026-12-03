// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/comparison_iteration.hpp"

#include <limits>
#include <stdexcept>

namespace roc::hostnumerics::detail {
void validateSentinelRange(ScalarType type, std::span<const std::byte> storage, size_t firstElement,
                           size_t elementCount) {
    const size_t storageBits = scalarTypeInfo(type).storageBits;
    if (storageBits == 0) throw std::runtime_error("Sentinel scalar type has no storage.");
    if (firstElement > std::numeric_limits<size_t>::max() - elementCount)
        throw std::runtime_error("Sentinel element range overflows.");

    const size_t endElement = firstElement + elementCount;
    if (endElement != 0 &&
        endElement - 1 > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
        throw std::runtime_error("Sentinel element range exceeds supported element offsets.");
    if (endElement != 0 && storageBits > std::numeric_limits<size_t>::max() / endElement)
        throw std::runtime_error("Sentinel element range overflows.");

    const size_t requiredBits = endElement * storageBits;
    const size_t requiredBytes = requiredBits / 8 + static_cast<size_t>(requiredBits % 8 != 0);
    if (requiredBytes > storage.size())
        throw std::runtime_error("Sentinel storage is too small for the requested element range.");
}
}  // namespace roc::hostnumerics::detail
