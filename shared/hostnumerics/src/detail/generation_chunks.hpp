// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include <roc/hostnumerics/scalar_storage.hpp>

#include "checked_arithmetic.hpp"
#include "threading.hpp"

namespace roc::hostnumerics::detail {
inline constexpr size_t generationChunkSize = 1024;

template <typename Function>
void forEachGenerationChunk(size_t count, const Function& generate) {
    const size_t chunks = ceilDivide(count, generationChunkSize);
    forEachParallelIndex(chunks, count, true, 4096, [&](size_t chunk) {
        const size_t first = chunk * generationChunkSize;
        generate(first, std::min(generationChunkSize, count - first));
    });
}

// Each complete group owns whole bytes, e.g. four FP6 codes occupy three
// bytes. The last partial group must preserve the destination's unused bits.
template <ScalarType Type, typename CodeAt>
void packGenerationChunk(std::span<std::byte> storage, size_t first, size_t count,
                         const CodeAt& codeAt) {
    constexpr auto bits = scalarTypeInfo(Type).storageBits;
    static_assert(bits > 0 && bits < 8 && generationChunkSize % 8 == 0);
    constexpr size_t groupSize = scalarElementGroupSize(Type);
    constexpr size_t groupBytes = groupSize * bits / 8;
    constexpr uint64_t mask = (uint64_t{1} << bits) - 1;
    storage = storage.subspan(first / 8 * bits);
    const size_t groups = count / groupSize;
    for (size_t group = 0; group < groups; ++group) {
        uint64_t word = 0;
        for (size_t i = 0; i < groupSize; ++i)
            word |= (static_cast<uint64_t>(codeAt(group * groupSize + i)) & mask) << (i * bits);
        for (size_t i = 0; i < groupBytes; ++i)
            storage[group * groupBytes + i] = static_cast<std::byte>((word >> (8 * i)) & 0xffU);
    }
    for (size_t i = groups * groupSize; i < count; ++i)
        writePackedCode(storage, i * bits, bits, static_cast<uint8_t>(codeAt(i)));
}

template <ScalarType Type, typename CodeAt>
void packCodes(std::span<std::byte> storage, size_t count, const CodeAt& codeAt) {
    forEachGenerationChunk(count, [&](size_t first, size_t length) {
        packGenerationChunk<Type>(storage, first, length,
                                  [&](size_t i) { return codeAt(first + i); });
    });
}
}  // namespace roc::hostnumerics::detail
