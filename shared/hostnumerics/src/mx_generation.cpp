// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/block_dequantization.hpp>
#include <roc/hostnumerics/mx.hpp>

#include "detail/checked_arithmetic.hpp"
#include "detail/generation_chunks.hpp"
#include "detail/generation_primitives.hpp"
#include "detail/generation_recipe_access.hpp"
#include "detail/generation_values.hpp"
#include "detail/operation_conversion.hpp"
#include "detail/scale_blocking.hpp"
#include "detail/small_float_dispatch.hpp"
#include "detail/tensor_conversion.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics {
namespace {
constexpr uint64_t boundedScaleRandomDomain = 0xa24baed4963ee407ULL;
constexpr uint64_t unboundedScaleRandomDomain = 0x94d049bb133111ebULL;

using detail::ScaleBlocking;

struct MxStorage {
    Layout dataLayout;
    size_t physicalElements;
    ScaleBlocking blocking;

    Tensor allocateData(ScalarType type) const {
        Tensor backing(type, Shape{physicalElements});
        return backing.shareStorageWithLayout(dataLayout);
    }
};

bool isSupportedDataType(ScalarType type) {
    switch (type) {
        case ScalarType::Float4E2M1:
        case ScalarType::Float6E2M3:
        case ScalarType::Float6E3M2:
        case ScalarType::Float8E4M3:
        case ScalarType::Float8E5M2:
            return true;
        default:
            return false;
    }
}

bool isSupportedTypePair(ScalarType dataType, ScalarType scaleType) {
    if (dataType == ScalarType::Float4E2M1)
        return scaleType == ScalarType::E8M0 || scaleType == ScalarType::E8M0Zero ||
               scaleType == ScalarType::E5M3 || scaleType == ScalarType::E4M3;
    return isSupportedDataType(dataType) &&
           (scaleType == ScalarType::E8M0 || scaleType == ScalarType::E8M0Zero);
}

uint8_t dataRawForValue(ScalarType type, double value) {
    return static_cast<uint8_t>(detail::encodeSmallFloatCode(type, static_cast<float>(value)));
}

uint8_t scaleRawForValue(ScalarType type, double value) {
    if (type == ScalarType::E8M0) return detail::encodeE8M0(static_cast<float>(value), false);
    if (type == ScalarType::E8M0Zero) return detail::encodeE8M0Zero(static_cast<float>(value));
    return static_cast<uint8_t>(detail::encodeSmallFloatCode(type, static_cast<float>(value)));
}

double scaleValueForRaw(ScalarType type, uint8_t raw) {
    if (type == ScalarType::E8M0) return detail::decodeE8M0(raw);
    if (type == ScalarType::E8M0Zero) return detail::decodeE8M0Zero(raw);
    return detail::decodeSmallFloatCode(type, raw);
}

uint8_t maximumScaleRaw(ScalarType type) {
    if (type == ScalarType::E8M0 || type == ScalarType::E8M0Zero) return 0xfeU;
    return static_cast<uint8_t>(detail::smallFloatFormatOf(type).maximumFiniteMagnitude);
}

struct ScaleCandidate {
    uint8_t raw;
    double value;
};

std::vector<ScaleCandidate> finiteNonzeroScaleCandidates(ScalarType type) {
    std::vector<ScaleCandidate> candidates;
    for (uint32_t raw = 0; raw <= maximumScaleRaw(type); ++raw) {
        const double value = scaleValueForRaw(type, static_cast<uint8_t>(raw));
        if (std::isfinite(value) && value > 0.0)
            candidates.push_back({static_cast<uint8_t>(raw), value});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const ScaleCandidate& first, const ScaleCandidate& second) {
                  return first.value < second.value;
              });
    if (candidates.empty()) throw std::runtime_error("MX scale type has no finite nonzero values.");
    return candidates;
}

uint8_t scaleAtLeast(double requested, const std::vector<ScaleCandidate>& candidates,
                     bool allowLargerCandidate, uint64_t seed, size_t scaleIndex) {
    auto candidate = std::lower_bound(
        candidates.begin(), candidates.end(), requested,
        [](const ScaleCandidate& available, double value) { return available.value < value; });
    if (candidate == candidates.end()) return candidates.back().raw;
    if (allowLargerCandidate && candidate + 1 != candidates.end() &&
        (detail::counterRandom(seed, boundedScaleRandomDomain, scaleIndex) & 1U) != 0)
        ++candidate;
    return candidate->raw;
}

Tensor makeScales(const MxGenerationOptions& options, const Shape& shape, uint64_t seed) {
    Tensor scales(options.scaleType, shape);
    if (const auto* supplied = std::get_if<Tensor>(&options.scale)) {
        const auto conversion = detail::operationStoreOptions(options.scaleType);
        if (supplied->shape().rank() == 0) {
            // Every supported scale occupies one byte. Encode a scalar once.
            Tensor scalar(options.scaleType, Shape{});
            detail::TensorConversion(*supplied, scalar, conversion).copyAll();
            std::ranges::fill(scales.rawEncodedBackingStorage(),
                              scalar.rawEncodedBackingStorage().front());
        } else {
            detail::TensorConversion(supplied->broadcastTo(shape), scales, conversion).copyAll();
        }
        return scales;
    }

    switch (std::get<MxScaleGenerationMode>(options.scale)) {
        case MxScaleGenerationMode::Derived:
            return scales;
        case MxScaleGenerationMode::RandomFinite: {
            const auto candidates = finiteNonzeroScaleCandidates(options.scaleType);
            const auto storage = scales.rawEncodedBackingStorage();
            detail::forEachParallelIndex(
                storage.size(), storage.size(), true, 4096, [&](size_t index) {
                    const auto random =
                        detail::counterRandom(seed, unboundedScaleRandomDomain, index);
                    storage[index] =
                        static_cast<std::byte>(candidates[random % candidates.size()].raw);
                });
            return scales;
        }
    }
    throw std::runtime_error("Invalid MX scale generation mode.");
}

// Calls function(first, pastLast) on contiguous ranges of scale indices, using
// up to `threadCount` threads.
template <typename Function>
void forEachScaleRange(size_t scaleCount, int threadCount, Function&& function) {
    const size_t partitionCount = std::min(scaleCount, static_cast<size_t>(threadCount));
    detail::forEachParallelIndex(partitionCount, partitionCount, true, 1, [&](size_t partition) {
        const auto [first, pastLast] =
            detail::evenlyPartitionedRange(scaleCount, partitionCount, partition);
        function(first, pastLast);
    });
}

std::vector<double> decodedDataValues(ScalarType dataType) {
    const uint16_t bits = scalarTypeInfo(dataType).storageBits;
    const uint32_t count = 1U << bits;
    std::vector<double> values(count);
    for (uint32_t raw = 0; raw < count; ++raw)
        values[raw] = detail::decodeSmallFloatCode(dataType, raw);
    return values;
}

uint8_t constrainDataRawToInterval(ScalarType dataType, uint8_t raw, double scale, double minimum,
                                   double maximum, const std::vector<double>& dataValues) {
    const detail::SmallFloatFormat format = detail::smallFloatFormatOf(dataType);
    const uint8_t signMask = static_cast<uint8_t>(format.signMask);
    uint8_t sign = raw & signMask;
    uint8_t magnitude = raw & static_cast<uint8_t>(signMask - 1U);

    for (uint32_t attempt = 0; attempt <= format.maximumFiniteMagnitude; ++attempt) {
        const double represented = dataValues[sign | magnitude] * scale;
        if (represented >= minimum && represented <= maximum) return sign | magnitude;

        const bool negative = sign != 0;
        const bool increaseMagnitude = represented < minimum ? !negative : negative;
        if (increaseMagnitude) {
            if (magnitude == format.maximumFiniteMagnitude) break;
            ++magnitude;
        } else {
            if (magnitude == 0) break;
            --magnitude;
        }
    }
    throw std::runtime_error(
        "MX bounded interval contains no representable value at the selected block scale.");
}

void generateQuantized(const MxStorage& storage, const GenerationRecipe& recipe,
                       const Permutation& order, const MxGenerationOptions& options, Tensor& scales,
                       std::span<std::byte> codes) {
    const auto& shape = storage.dataLayout.shape();
    const auto& blocking = storage.blocking;
    const size_t leadingDimension = static_cast<size_t>(storage.dataLayout.stride(1));
    const auto generator = detail::prepareNumericalGenerator(recipe, options.dataType, shape);
    const bool rowFastest = order[0] == 1;
    const auto sample = [&](size_t row, size_t column) {
        const size_t index = rowFastest ? row + column * shape[0] : column + row * shape[1];
        return generator(std::array{row, column}, index);
    };

    const bool derive = options.usesDerivedScales();
    const auto& range = options.representedValueRange;
    const auto scaleCandidates =
        derive ? finiteNonzeroScaleCandidates(options.scaleType) : std::vector<ScaleCandidate>{};
    const auto dataValues = range ? decodedDataValues(options.dataType) : std::vector<double>{};
    const double maximumDataValue = detail::typeMaximum(options.dataType).asDouble();
    const auto scaleRawValues = scales.rawEncodedBackingStorage();

    auto generateRange = [&](size_t firstScaleIndex, size_t endScaleIndex) {
        std::vector<double> blockValues(
            derive ? std::min(blocking.blockSize, blocking.blockedExtent) : 0);
        for (size_t scaleIndex = firstScaleIndex; scaleIndex < endScaleIndex; ++scaleIndex) {
            const auto [block, freeCoordinate] = blocking.blockAndFreeCoordinate(scaleIndex);
            const size_t blockElementCount = blocking.blockElementCount(block);
            if (derive) {
                uint8_t scaleRaw;
                bool hasNaN = false;
                double maximumMagnitude = 0.0;
                for (size_t offset = 0; offset < blockElementCount; ++offset) {
                    const auto [row, column] =
                        blocking.dataCoordinates(block, freeCoordinate, offset);
                    const double value = sample(row, column);
                    blockValues[offset] = value;
                    hasNaN = hasNaN || std::isnan(value);
                    if (std::isfinite(value))
                        maximumMagnitude = std::max(maximumMagnitude, std::abs(value));
                }
                if (hasNaN) {
                    scaleRaw = scaleRawForValue(options.scaleType,
                                                std::numeric_limits<double>::quiet_NaN());
                } else if (maximumMagnitude == 0.0) {
                    scaleRaw = scaleRawForValue(options.scaleType, 1.0);
                } else {
                    scaleRaw = scaleAtLeast(maximumMagnitude / maximumDataValue, scaleCandidates,
                                            range.has_value(), recipe.seed(), scaleIndex);
                }
                scaleRawValues[scaleIndex] = static_cast<std::byte>(scaleRaw);
            }

            const double scaleValue = scaleValueForRaw(
                options.scaleType, std::to_integer<uint8_t>(scaleRawValues[scaleIndex]));
            for (size_t offset = 0; offset < blockElementCount; ++offset) {
                const auto [row, column] = blocking.dataCoordinates(block, freeCoordinate, offset);
                const size_t physicalIndex = row + column * leadingDimension;
                const double sourceValue = derive ? blockValues[offset] : sample(row, column);
                const double scaledValue =
                    sourceValue == 0.0 ? sourceValue : sourceValue / scaleValue;
                uint8_t dataRaw = dataRawForValue(options.dataType, scaledValue);
                if (range)
                    dataRaw = constrainDataRawToInterval(options.dataType, dataRaw, scaleValue,
                                                         range->lower, range->upper, dataValues);
                codes[physicalIndex] = static_cast<std::byte>(dataRaw);
            }
        }
    };

    const int threadCount = detail::operationThreadCount(codes.size(), 4096);
    forEachScaleRange(blocking.scaleCount, threadCount, generateRange);
}

MxStorage describeStorage(const Shape& shape, ScalarType dataType, ScalarType scaleType,
                          std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                          size_t blockSize) {
    if (shape.rank() != 2) throw std::runtime_error("MX storage requires a rank-two tensor.");
    if (blockAxis > 1) throw std::runtime_error("MX block axis exceeds the tensor rank.");
    if (blockSize == 0) throw std::runtime_error("MX block size must be nonzero.");
    if (!std::in_range<ptrdiff_t>(shape[0]))
        throw std::runtime_error("MX first tensor dimension exceeds ptrdiff_t.");
    const auto ld = leadingDimension.value_or(static_cast<ptrdiff_t>(shape[0]));
    if (ld < static_cast<ptrdiff_t>(shape[0]))
        throw std::runtime_error("MX leading dimension is less than the row count.");
    if (!isSupportedTypePair(dataType, scaleType))
        throw std::runtime_error("Unsupported MX data/scale scalar type combination.");
    return {Layout(shape, {1, ld}, 0),
            detail::checkedMultiply(static_cast<size_t>(ld), shape[1],
                                    "MX physical element count overflow."),
            ScaleBlocking(shape, blockAxis, blockSize)};
}
}  // namespace

MxTensor MxTensor::allocate(Shape shape, ScalarType dataType, ScalarType scaleType,
                            std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                            size_t blockSize) {
    auto storage =
        describeStorage(shape, dataType, scaleType, leadingDimension, blockAxis, blockSize);
    return {storage.allocateData(dataType), Tensor(scaleType, storage.blocking.mxScaleShape()),
            blockAxis, blockSize};
}

MxTensor generateMx(const Shape& shape, const GenerationRecipe& recipe, const Permutation& order,
                    const MxGenerationOptions& options) {
    auto storage = describeStorage(shape, options.dataType, options.scaleType,
                                   options.leadingDimension, options.blockAxis, options.blockSize);
    detail::validateShapeOrder(order, shape.rank());
    if (const auto& range = options.representedValueRange) {
        if (recipe.isRaw())
            throw std::runtime_error("A raw MX recipe cannot constrain represented values.");
        if (!std::isfinite(range->lower) || !std::isfinite(range->upper) ||
            range->lower >= range->upper)
            throw std::runtime_error(
                "Range-preserving MX generation requires finite lower < upper.");
    }
    if (recipe.isRaw() && options.usesDerivedScales())
        throw std::runtime_error("Cannot derive MX scales from raw storage codes.");

    Tensor scales = makeScales(options, storage.blocking.mxScaleShape(), recipe.seed());
    Tensor data = storage.allocateData(options.dataType);
    if (recipe.isRaw()) {
        generate(data, recipe, order);
    } else {
        const auto output = data.rawEncodedBackingStorage();
        detail::visitSmallFloatType(options.dataType, [&]<ScalarType Type>() {
            if constexpr (scalarElementGroupSize(Type) == 1) {
                generateQuantized(storage, recipe, order, options, scales, output);
            } else {
                // Blocks can share a packed byte. Generate one byte per element in
                // parallel, then pack complete groups.
                std::vector<std::byte> codes(storage.physicalElements);
                generateQuantized(storage, recipe, order, options, scales, codes);
                detail::packCodes<Type>(output, codes.size(), [&](size_t i) { return codes[i]; });
            }
        });
    }
    return {std::move(data), std::move(scales), options.blockAxis, options.blockSize};
}

Tensor MxTensor::dequantize() const {
    if (data.shape().rank() != 2 || blockAxis > 1 || blockSize == 0)
        throw std::runtime_error(
            "MX decoding requires a rank-two operand and a valid block axis and size.");
    if (scales.shape().rank() != 2 || !isSupportedTypePair(data.type(), scales.type()))
        throw std::runtime_error(
            "MX scales must match the operand's block shape and scalar format.");

    // MX stores the scale axes in (column, row) order for both block directions.
    const auto operandScales = scales.permute(Permutation{1, 0});
    return dequantizeBlocks(data, operandScales, blockAxis, blockSize, ScalarType::Float32);
}
}  // namespace roc::hostnumerics
