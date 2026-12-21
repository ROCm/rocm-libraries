// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/block_dequantization.hpp>

#include "detail/runtime_tensor_io.hpp"
#include "detail/scale_blocking.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics {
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
    if (outputType != ScalarType::Float16 && outputType != ScalarType::BFloat16 &&
        outputType != ScalarType::Float32)
        throw std::runtime_error(
            "Block dequantization requires Float16, BFloat16 or Float32 output.");

    std::optional<detail::RuntimeMatrixReader<float>> readZero;
    if (zeroPoints) {
        if (zeroPoints->type() != data.type())
            throw std::runtime_error(
                "Block zero points must have the same type as the encoded data.");
        readZero.emplace(zeroPoints->broadcastTo(scales.shape()));
    }

    const auto packed = data.rawEncodedBackingStorage();
    const auto bits = dataInfo.storageBits;
    std::array<float, 256> values{};
    for (unsigned code = 0; code < (1u << bits); ++code) {
        const auto encoded = static_cast<std::byte>(code);
        values[code] = decodeScalar<float>(data.type(), std::span{&encoded, 1}, 0,
                                           detail::operationLoadOptions());
    }

    Tensor decoded = Tensor::allocateUninitialized(
        outputType, Layout::contiguousFirstDimensionFastest(data.shape()));
    const detail::RuntimeMatrixReader<float> readScale(scales);
    const detail::RuntimeMatrixWriter<float> write(decoded);
    const auto& layout = data.layout();
    detail::forEachParallelIndex(
        blocking.scaleCount, data.elementCount(), true, 4096, [&](size_t i) {
            const auto [block, free] = blocking.blockAndFreeCoordinate(i);
            const auto [scaleRow, scaleCol] = blocking.coordinates(block, free);
            const float scale = readScale(scaleRow, scaleCol);
            const float zero = readZero ? (*readZero)(scaleRow, scaleCol) : 0.0f;
            for (size_t j = 0; j < blocking.blockElementCount(block); ++j) {
                const auto [row, col] = blocking.dataCoordinates(block, free, j);
                const auto offset = layout.offset() +
                                    static_cast<ptrdiff_t>(row) * layout.stride(0) +
                                    static_cast<ptrdiff_t>(col) * layout.stride(1);
                const auto code =
                    detail::readPackedCode(packed, static_cast<uint64_t>(offset) * bits, bits);
                write.store(row, col, (values[code] - zero) * scale);
            }
        });
    return decoded;
}
}  // namespace roc::hostnumerics
