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
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics::detail {
// Internal codecs for offsets in validated storage. The decode target must be
// able to represent every value of the encoded type.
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

template <typename Tag, typename Target>
Target preparedDecodeScalarKnown(std::span<const std::byte> storage, ptrdiff_t offset,
                                 const ScalarConversionOptions& options) {
    const uint64_t bits = static_cast<uint64_t>(offset) * Tag::storageBits;
    ScalarCode<Tag> code;
    if constexpr (std::is_void_v<typename Tag::Storage>)
        code = readPackedCode(storage, bits, Tag::storageBits);
    else
        std::memcpy(&code, storage.data() + static_cast<size_t>(bits / 8), sizeof(code));
    return decodeScalarCode<Tag, Target>(code, options);
}

inline constexpr ScalarConversionOptions operationLoadOptions() {
    return {IntegerRounding::TowardZero,     IntegerOverflow::ModuloWrap,
            FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
            FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
}

inline constexpr ScalarConversionOptions operationStoreOptions(ScalarType destination) {
    const IntegerOverflow overflow =
        destination == ScalarType::Int4 || destination == ScalarType::UInt4
            ? IntegerOverflow::Saturate
            : IntegerOverflow::ModuloWrap;
    return {IntegerRounding::TowardZero,     overflow,
            FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
            FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
}

template <typename Tag, typename Target>
Target preparedDecodeScalarKnown(std::span<const std::byte> storage, ptrdiff_t offset) {
    return preparedDecodeScalarKnown<Tag, Target>(storage, offset, operationLoadOptions());
}

template <typename Tag, typename Source>
void preparedEncodeScalarKnown(std::span<std::byte> storage, ptrdiff_t offset, Source value) {
    const uint64_t bits = static_cast<uint64_t>(offset) * Tag::storageBits;
    const ScalarCode<Tag> code =
        encodeTensorScalarCode<Tag>(value, operationStoreOptions(Tag::type));
    if constexpr (std::is_void_v<typename Tag::Storage>)
        writePackedCode(storage, bits, Tag::storageBits, code);
    else
        std::memcpy(storage.data() + static_cast<size_t>(bits / 8), &code, sizeof(code));
}
}  // namespace roc::hostnumerics::detail
