// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include <roc/hostnumerics/scalar_storage.hpp>

namespace roc::hostnumerics::detail {
// Copies one complete scalar encoding, including a packed element spanning two bytes.
inline void preparedCopyBitRange(std::span<const std::byte> source, uint64_t sourceBitOffset,
                                 std::span<std::byte> destination, uint64_t destinationBitOffset,
                                 uint16_t bitCount) {
    if (bitCount % 8 == 0) {
        assert(sourceBitOffset % 8 == 0 && destinationBitOffset % 8 == 0);
        std::memmove(destination.data() + destinationBitOffset / 8,
                     source.data() + sourceBitOffset / 8, bitCount / 8);
        return;
    }
    assert(bitCount < 8);
    writePackedCode(destination, destinationBitOffset, bitCount,
                    readPackedCode(source, sourceBitOffset, bitCount));
}

inline uint64_t preparedBitOffset(ScalarType type, ptrdiff_t offset) noexcept {
    return static_cast<uint64_t>(offset) * scalarTypeInfo(type).storageBits;
}

template <typename Tag>
ScalarCode<Tag> preparedReadCode(std::span<const std::byte> storage, ptrdiff_t offset) {
    if constexpr (std::is_void_v<typename Tag::Storage>) {
        return readPackedCode(storage, preparedBitOffset(Tag::type, offset), Tag::storageBits);
    } else {
        ScalarCode<Tag> code;
        std::memcpy(&code, storage.data() + static_cast<size_t>(offset) * sizeof(code),
                    sizeof(code));
        return code;
    }
}

template <typename Tag>
void preparedWriteCode(std::span<std::byte> storage, ptrdiff_t offset, ScalarCode<Tag> code) {
    if constexpr (std::is_void_v<typename Tag::Storage>)
        writePackedCode(storage, preparedBitOffset(Tag::type, offset), Tag::storageBits, code);
    else
        std::memcpy(storage.data() + static_cast<size_t>(offset) * sizeof(code), &code,
                    sizeof(code));
}
}  // namespace roc::hostnumerics::detail
