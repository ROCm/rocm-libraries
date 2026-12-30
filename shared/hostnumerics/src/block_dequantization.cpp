// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/block_dequantization.hpp>
#include <roc/hostnumerics/scalar_storage.hpp>

#include "detail/operation_conversion.hpp"
#include "detail/runtime_tensor_io.hpp"
#include "detail/scale_blocking.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics {
namespace {
using StoreOutput = void (*)(std::span<std::byte>, uint64_t, float) noexcept;

template <ScalarType Type>
void storeOutput(std::span<std::byte> storage, uint64_t offset, float value) noexcept {
    using Tag = detail::ScalarTag<Type>;
    const auto code = detail::encodeScalarCode<Tag>(
        value, {IntegerRounding::TowardZero, IntegerOverflow::ModuloWrap});
    detail::writeScalarCode<Tag>(storage, offset * Tag::storageBits, code);
}

StoreOutput selectOutputStore(ScalarType type) {
    switch (type) {
        case ScalarType::Float16:
            return storeOutput<ScalarType::Float16>;
        case ScalarType::BFloat16:
            return storeOutput<ScalarType::BFloat16>;
        case ScalarType::Float32:
            return storeOutput<ScalarType::Float32>;
        default:
            throw std::runtime_error(
                "Block dequantization requires Float16, BFloat16 or Float32 output.");
    }
}
}  // namespace

Tensor dequantizeBlocks(const Tensor& data, const Tensor& scales, size_t blockAxis,
                        size_t blockSize, ScalarType outputType,
                        const std::optional<Tensor>& zeroPoints) {
    if (data.shape().rank() != 2 || blockAxis > 1 || blockSize == 0)
        throw std::runtime_error(
            "Block dequantization requires a matrix and a valid block axis and size.");
    const auto& dataInfo = scalarTypeInfo(data.type());
    if (dataInfo.storageBits > 8 || dataInfo.category == ScalarCategory::Boolean)
        throw std::runtime_error(
            "Block dequantization requires integer or floating-point codes of at most eight bits.");
    const detail::ScaleBlocking blocking(data.shape(), blockAxis, blockSize);
    const auto& scaleInfo = scalarTypeInfo(scales.type());
    if (scales.shape() != blocking.scaleShape() ||
        scaleInfo.category != ScalarCategory::FloatingPoint || scaleInfo.storageBits > 32)
        throw std::runtime_error(
            "Block scales must be a floating-point matrix matching the blocks, at most 32 bits per "
            "scale.");
    const auto store = selectOutputStore(outputType);

    std::optional<detail::RuntimeMatrixReader<float>> readZero;
    if (zeroPoints) {
        if (zeroPoints->type() != data.type())
            throw std::runtime_error(
                "Block zero points must have the same type as the encoded data.");
        readZero.emplace(zeroPoints->broadcastTo(scales.shape()));
    }

    Tensor decoded = Tensor::allocateUninitialized(
        outputType, Layout::contiguousFirstDimensionFastest(data.shape()));
    if (blocking.scaleCount == 0) return decoded;

    const auto packed = data.rawEncodedBackingStorage();
    const auto bits = dataInfo.storageBits;
    std::array<float, 256> values{};
    for (unsigned code = 0; code < (1u << bits); ++code) {
        const auto encoded = static_cast<std::byte>(code);
        values[code] = decodeScalar<float>(data.type(), std::span{&encoded, 1}, 0,
                                           detail::operationLoadOptions());
    }

    const detail::RuntimeMatrixReader<float> readScale(scales);
    const auto destination = decoded.rawEncodedBackingStorage();
    const size_t rows = decoded.shape()[0];
    const auto& layout = data.layout();
    const size_t chunks =
        std::min(blocking.scaleCount,
                 static_cast<size_t>(detail::operationThreadCount(data.elementCount(), 4096)));
    detail::forEachParallelIndex(chunks, data.elementCount(), true, 4096, [&](size_t chunk) {
        const auto [begin, end] =
            detail::evenlyPartitionedRange(blocking.scaleCount, chunks, chunk);
        for (size_t i = begin; i < end; ++i) {
            const auto [block, free] = blocking.blockAndFreeCoordinate(i);
            const auto [scaleRow, scaleCol] = blocking.coordinates(block, free);
            const float scale = readScale(scaleRow, scaleCol);
            const float zero = readZero ? (*readZero)(scaleRow, scaleCol) : 0.0f;
            const size_t elements = blocking.blockElementCount(block);
            for (size_t j = 0; j < elements; ++j) {
                const auto [row, col] = blocking.dataCoordinates(block, free, j);
                const auto offset = layout.offset() +
                                    static_cast<ptrdiff_t>(row) * layout.stride(0) +
                                    static_cast<ptrdiff_t>(col) * layout.stride(1);
                const auto code =
                    detail::readPackedCode(packed, static_cast<uint64_t>(offset) * bits, bits);
                store(destination, row + col * rows, (values[code] - zero) * scale);
            }
        }
    });
    return decoded;
}
}  // namespace roc::hostnumerics
