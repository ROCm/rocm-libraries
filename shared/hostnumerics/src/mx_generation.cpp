// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <roc/hostnumerics/mx.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

#include "detail/checked_arithmetic.hpp"
#include "detail/generation_primitives.hpp"
#include "detail/generation_recipe_access.hpp"
#include "detail/generation_values.hpp"
#include "detail/index_iteration.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/mx_packing.hpp"
#include "detail/runtime_tensor_io.hpp"
#include "detail/small_float_dispatch.hpp"
#include "detail/tensor_storage.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics {
namespace {
constexpr uint64_t boundedScaleRandomDomain = 0xa24baed4963ee407ULL;
constexpr uint64_t unboundedScaleRandomDomain = 0x94d049bb133111ebULL;
}  // namespace

namespace {
struct MxGenerationInvocation : MxGenerationOptions {
    MxGenerationInvocation(Shape inputShape, MxDataGeneration dataGeneration,
                           const MxGenerationOptions& options)
        : MxGenerationOptions(options),
          shape(std::move(inputShape)),
          data(std::move(dataGeneration)) {}

    // Valid after validateInvocation.
    size_t physicalLeadingDimension() const {
        return leadingDimension ? static_cast<size_t>(*leadingDimension) : shape.dimensions()[0];
    }

    Shape shape;
    MxDataGeneration data;
};

struct ScaleBlocking {
    size_t blockAxis;
    size_t blockSize;
    size_t blockedExtent;
    size_t freeExtent;
    size_t blockCount;
    size_t scaleCount;

    explicit ScaleBlocking(const MxGenerationInvocation& problem)
        : blockAxis(problem.blockAxis),
          blockSize(problem.blockSize),
          blockedExtent(problem.shape[problem.blockAxis]),
          freeExtent(problem.shape[1 - problem.blockAxis]),
          blockCount(detail::ceilDivide(blockedExtent, blockSize)),
          scaleCount(detail::checkedMultiply(blockCount, freeExtent, "MX scale count overflow.")) {}

    std::pair<size_t, size_t> blockAndFreeCoordinate(size_t scaleIndexValue) const {
        if (blockAxis == 0) return {scaleIndexValue % blockCount, scaleIndexValue / blockCount};
        return {scaleIndexValue / freeExtent, scaleIndexValue % freeExtent};
    }

    std::pair<size_t, size_t> dataCoordinates(size_t block, size_t freeCoordinate,
                                              size_t offsetInBlock) const {
        if (blockAxis == 0) return {block * blockSize + offsetInBlock, freeCoordinate};
        return {freeCoordinate, block * blockSize + offsetInBlock};
    }

    size_t blockElementCount(size_t block) const {
        return std::min(blockSize, blockedExtent - block * blockSize);
    }

    Shape naturalScaleShape() const {
        return blockAxis == 0 ? Shape{freeExtent, blockCount} : Shape{blockCount, freeExtent};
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

bool isSupportedScaleType(ScalarType type) {
    return type == ScalarType::E8M0 || type == ScalarType::E8M0Zero || type == ScalarType::E5M3 ||
           type == ScalarType::E4M3;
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

double dataValueForRaw(ScalarType type, uint8_t raw) {
    return detail::decodeSmallFloatCode(type, raw);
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

std::optional<uint8_t> explicitScaleRaw(const MxGenerationInvocation& problem) {
    switch (problem.scale) {
        case MxScaleGenerationMode::Derived:
        case MxScaleGenerationMode::RandomFinite:
            return std::nullopt;
        case MxScaleGenerationMode::Minimum:
            return scaleRawForValue(problem.scaleType, 0.0);
        case MxScaleGenerationMode::One:
            return scaleRawForValue(problem.scaleType, 1.0);
        case MxScaleGenerationMode::Two:
            return scaleRawForValue(problem.scaleType, 2.0);
        case MxScaleGenerationMode::Maximum:
            return maximumScaleRaw(problem.scaleType);
        case MxScaleGenerationMode::NaN:
            return scaleRawForValue(problem.scaleType, std::numeric_limits<double>::quiet_NaN());
    }
    throw std::runtime_error("Invalid MX scale generation mode.");
}

double generatedValue(const detail::PreparedNumericalGenerator& generator, const Shape& shape,
                      size_t row, size_t column, size_t logicalIndex) {
    const std::array<size_t, 2> indices{row, column};
    return generator(indices, shape, logicalIndex);
}

// Maps a coordinate to the logical index of the recipe's index order.
class RecipeIndexing {
   public:
    explicit RecipeIndexing(const MxGenerationInvocation& problem)
        : m_rows(problem.shape.dimensions()[0]),
          m_columns(problem.shape.dimensions()[1]),
          m_rowFastest(problem.data.recipe().indexOrder(2).entries()[0] == 1) {}

    size_t operator()(size_t row, size_t column) const noexcept {
        return m_rowFastest ? row + column * m_rows : column + row * m_columns;
    }

   private:
    size_t m_rows;
    size_t m_columns;
    bool m_rowFastest;
};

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
        values[raw] = dataValueForRaw(dataType, static_cast<uint8_t>(raw));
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

void generateUnbounded(const MxGenerationInvocation& problem, const ScaleBlocking& blocking,
                       std::vector<uint8_t>& dataRawValues, std::vector<uint8_t>& scaleRawValues,
                       std::vector<uint32_t>& scaleIndexValues, std::vector<float>& referenceValues,
                       int threadCount) {
    const std::vector<double> dataValues = decodedDataValues(problem.dataType);
    const std::optional<uint8_t> fixedScale = explicitScaleRaw(problem);
    const std::vector<ScaleCandidate> scaleCandidates =
        fixedScale ? std::vector<ScaleCandidate>{}
                   : finiteNonzeroScaleCandidates(problem.scaleType);
    const size_t rows = problem.shape.dimensions()[0];
    const size_t leadingDimension = problem.physicalLeadingDimension();
    const detail::PreparedRawGenerator generator =
        detail::prepareRawGenerator(problem.data.recipe(), problem.dataType, problem.shape);
    const RecipeIndexing recipeIndexing(problem);
    const uint16_t dataBits = scalarTypeInfo(problem.dataType).storageBits;
    const uint8_t dataMask = static_cast<uint8_t>((uint16_t{1} << dataBits) - 1U);

    forEachScaleRange(blocking.scaleCount, threadCount, [&](size_t first, size_t pastLast) {
        for (size_t scaleIndex = first; scaleIndex < pastLast; ++scaleIndex) {
            const auto [block, freeCoordinate] = blocking.blockAndFreeCoordinate(scaleIndex);
            const uint8_t scaleRaw =
                fixedScale ? *fixedScale
                           : scaleCandidates[detail::counterRandom(problem.data.recipe().seed(),
                                                                   unboundedScaleRandomDomain,
                                                                   scaleIndex) %
                                             scaleCandidates.size()]
                                 .raw;
            scaleRawValues[scaleIndex] = scaleRaw;
            const double scaleValue = scaleValueForRaw(problem.scaleType, scaleRaw);

            for (size_t offset = 0; offset < blocking.blockElementCount(block); ++offset) {
                const auto [row, column] = blocking.dataCoordinates(block, freeCoordinate, offset);
                const std::array<size_t, 2> indices{row, column};
                const size_t recipeIndex = recipeIndexing(row, column);
                const size_t logicalIndex = row + column * rows;
                const size_t physicalIndex = row + column * leadingDimension;
                const uint8_t dataRaw =
                    static_cast<uint8_t>(generator(indices, problem.shape, recipeIndex)) & dataMask;
                dataRawValues[physicalIndex] = dataRaw;
                scaleIndexValues[logicalIndex] = static_cast<uint32_t>(scaleIndex);
                referenceValues[logicalIndex] =
                    static_cast<float>(dataValues[dataRaw] * scaleValue);
            }
        }
    });
}

void generateQuantized(const MxGenerationInvocation& problem, const ScaleBlocking& blocking,
                       std::vector<uint8_t>& dataRawValues, std::vector<uint8_t>& scaleRawValues,
                       std::vector<uint32_t>& scaleIndexValues, std::vector<float>& referenceValues,
                       int threadCount) {
    const size_t rows = problem.shape.dimensions()[0];
    const size_t leadingDimension = problem.physicalLeadingDimension();

    const std::optional<uint8_t> fixedScale = explicitScaleRaw(problem);
    const std::vector<ScaleCandidate> scaleCandidates =
        fixedScale ? std::vector<ScaleCandidate>{}
                   : finiteNonzeroScaleCandidates(problem.scaleType);
    const std::vector<double> dataValues = decodedDataValues(problem.dataType);
    const double maximumDataValue = detail::typeMaximum(problem.dataType);
    const detail::PreparedNumericalGenerator generator =
        detail::prepareNumericalGenerator(problem.data.recipe(), problem.dataType, problem.shape);
    const RecipeIndexing recipeIndexing(problem);

    auto generateRange = [&](size_t firstScaleIndex, size_t endScaleIndex) {
        std::vector<double> blockValues(
            fixedScale ? 0 : std::min(blocking.blockSize, blocking.blockedExtent));
        for (size_t scaleIndex = firstScaleIndex; scaleIndex < endScaleIndex; ++scaleIndex) {
            const auto [block, freeCoordinate] = blocking.blockAndFreeCoordinate(scaleIndex);
            const size_t blockElementCount = blocking.blockElementCount(block);
            uint8_t scaleRaw = fixedScale.value_or(0);

            if (!fixedScale && problem.scale == MxScaleGenerationMode::Derived) {
                bool hasNaN = false;
                double maximumMagnitude = 0.0;
                for (size_t offset = 0; offset < blockElementCount; ++offset) {
                    const auto [row, column] =
                        blocking.dataCoordinates(block, freeCoordinate, offset);
                    const size_t recipeIndex = recipeIndexing(row, column);
                    const double value =
                        generatedValue(generator, problem.shape, row, column, recipeIndex);
                    blockValues[offset] = value;
                    hasNaN = hasNaN || std::isnan(value);
                    if (std::isfinite(value))
                        maximumMagnitude = std::max(maximumMagnitude, std::abs(value));
                }
                if (hasNaN) {
                    scaleRaw = scaleRawForValue(problem.scaleType,
                                                std::numeric_limits<double>::quiet_NaN());
                } else if (maximumMagnitude == 0.0) {
                    scaleRaw = scaleRawForValue(problem.scaleType, 1.0);
                } else {
                    const bool allowLargerCandidate =
                        problem.data.quantization() == MxDataQuantization::PreserveRange;
                    scaleRaw = scaleAtLeast(maximumMagnitude / maximumDataValue, scaleCandidates,
                                            allowLargerCandidate, problem.data.recipe().seed(),
                                            scaleIndex);
                }
            } else if (!fixedScale) {
                scaleRaw =
                    scaleCandidates[detail::counterRandom(problem.data.recipe().seed(),
                                                          unboundedScaleRandomDomain, scaleIndex) %
                                    scaleCandidates.size()]
                        .raw;
            }

            scaleRawValues[scaleIndex] = scaleRaw;
            const double scaleValue = scaleValueForRaw(problem.scaleType, scaleRaw);
            for (size_t offset = 0; offset < blockElementCount; ++offset) {
                const auto [row, column] = blocking.dataCoordinates(block, freeCoordinate, offset);
                const size_t logicalIndex = row + column * rows;
                const size_t physicalIndex = row + column * leadingDimension;
                double sourceValue;
                if (fixedScale || problem.scale == MxScaleGenerationMode::RandomFinite) {
                    const size_t recipeIndex = recipeIndexing(row, column);
                    sourceValue =
                        generatedValue(generator, problem.shape, row, column, recipeIndex);
                } else {
                    sourceValue = blockValues[offset];
                }
                const double scaledValue =
                    sourceValue == 0.0 ? sourceValue : sourceValue / scaleValue;
                uint8_t dataRaw = dataRawForValue(problem.dataType, scaledValue);
                if (problem.data.quantization() == MxDataQuantization::PreserveRange)
                    dataRaw = constrainDataRawToInterval(
                        problem.dataType, dataRaw, scaleValue,
                        problem.data.representedValueRange()->lower,
                        problem.data.representedValueRange()->upper, dataValues);
                dataRawValues[physicalIndex] = dataRaw;
                scaleIndexValues[logicalIndex] = static_cast<uint32_t>(scaleIndex);
                referenceValues[logicalIndex] =
                    static_cast<float>(dataValues[dataRaw] * scaleValue);
            }
        }
    };

    forEachScaleRange(blocking.scaleCount, threadCount, generateRange);
}

void validateInvocation(const MxGenerationInvocation& problem) {
    if (problem.shape.rank() != 2)
        throw std::runtime_error("MX generation requires a rank-two tensor.");
    if (problem.blockAxis > 1) throw std::runtime_error("MX block axis exceeds the tensor rank.");
    if (problem.blockSize == 0) throw std::runtime_error("MX block size must be nonzero.");
    if (problem.shape.dimensions()[0] > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
        throw std::runtime_error("MX first tensor dimension exceeds ptrdiff_t.");
    const ptrdiff_t leadingDimension =
        problem.leadingDimension.value_or(static_cast<ptrdiff_t>(problem.shape.dimensions()[0]));
    if (leadingDimension < static_cast<ptrdiff_t>(problem.shape.dimensions()[0]))
        throw std::runtime_error(
            "MX leading dimension is smaller than the first tensor dimension.");
    if (static_cast<uintmax_t>(leadingDimension) >
        static_cast<uintmax_t>(std::numeric_limits<size_t>::max()))
        throw std::runtime_error("MX leading dimension exceeds size_t.");
    if (!isSupportedDataType(problem.dataType))
        throw std::runtime_error("Unsupported MX data scalar type.");
    if (!isSupportedScaleType(problem.scaleType))
        throw std::runtime_error("Unsupported MX scale scalar type.");
    if (!isSupportedTypePair(problem.dataType, problem.scaleType))
        throw std::runtime_error("Unsupported MX data/scale scalar type combination.");
}
}  // namespace

MxTensor generateMx(Shape shape, MxDataGeneration generation, const MxGenerationOptions& options) {
    const MxGenerationInvocation problem(std::move(shape), std::move(generation), options);
    validateInvocation(problem);
    (void)detail::validatedIndexOrder(
        problem.shape.rank(),
        detail::axesOf(problem.data.recipe().indexOrder(problem.shape.rank())));
    const size_t rows = problem.shape.dimensions()[0];
    const size_t columns = problem.shape.dimensions()[1];
    const size_t leadingDimension = problem.physicalLeadingDimension();
    const size_t physicalElementCount =
        detail::checkedMultiply(leadingDimension, columns, "MX physical element count overflow.");
    const size_t logicalElementCount =
        detail::checkedMultiply(rows, columns, "MX logical element count overflow.");
    if (leadingDimension > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
        throw std::runtime_error("MX leading dimension exceeds ptrdiff_t.");

    const ScaleBlocking blocking(problem);
    if (blocking.scaleCount > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("MX scale count exceeds UInt32 scale-index storage.");
    std::vector<uint8_t> dataRawValues(physicalElementCount, 0);
    std::vector<uint8_t> scaleRawValues(blocking.scaleCount, 0);
    std::vector<uint32_t> scaleIndexValues(logicalElementCount, 0);
    std::vector<float> referenceValues(logicalElementCount, 0.0f);
    const int threadCount =
        detail::operationThreadCount(std::max(logicalElementCount, physicalElementCount), 4096);

    if (problem.data.quantization() == MxDataQuantization::PreserveGeneratedEncoding)
        generateUnbounded(problem, blocking, dataRawValues, scaleRawValues, scaleIndexValues,
                          referenceValues, threadCount);
    else
        generateQuantized(problem, blocking, dataRawValues, scaleRawValues, scaleIndexValues,
                          referenceValues, threadCount);

    std::vector<std::byte> dataStorage = detail::packRawValues(
        dataRawValues, scalarTypeInfo(problem.dataType).storageBits, threadCount);
    Tensor data = Tensor::takeOwnershipOfEncodedBackingStorage(
        problem.dataType, Layout(problem.shape, {1, static_cast<ptrdiff_t>(leadingDimension)}, 0),
        std::move(dataStorage));
    std::vector<std::byte> scaleStorage(scaleRawValues.size());
    if (!scaleRawValues.empty())
        std::memcpy(scaleStorage.data(), scaleRawValues.data(), scaleRawValues.size());
    Tensor scales = Tensor::takeOwnershipOfEncodedBackingStorage(
        problem.scaleType, Layout::contiguousLastDimensionFastest(blocking.naturalScaleShape()),
        std::move(scaleStorage));
    Tensor scaleIndices =
        Tensor::copyNativeStorage(Layout(problem.shape, {1, static_cast<ptrdiff_t>(rows)}, 0),
                                  std::span<const uint32_t>(scaleIndexValues));
    Tensor reference =
        Tensor::copyNativeStorage(Layout(problem.shape, {1, static_cast<ptrdiff_t>(rows)}, 0),
                                  std::span<const float>(referenceValues));
    return {std::move(data), std::move(scales), std::move(scaleIndices), std::move(reference)};
}
void MxTensor::refreshReference() const {
    if (data.shape() != scaleIndices.shape() || data.shape() != reference.shape() ||
        scales.shape().rank() != 2 || scaleIndices.type() != ScalarType::UInt32 ||
        reference.type() != ScalarType::Float32)
        throw std::runtime_error(
            "MX reference requires matching data/index/output shapes and rank-two scales.");
    if (!detail::hasProvablyDistinctElementOffsets(reference.layout()))
        throw std::runtime_error("MX reference output must have distinct element offsets.");
    for (const auto* source : {&data, &scales, &scaleIndices})
        if (detail::byteRangesOverlap(source->rawEncodedBackingStorage(),
                                      reference.rawEncodedBackingStorage()))
            throw std::runtime_error("MX reference output overlaps an input.");
    const detail::RuntimeTensorReader<uint32_t> indexReader(scaleIndices);
    const detail::RuntimeTensorReader<float> dataReader(data);
    const detail::RuntimeMatrixReader<float> scaleReader(scales);
    const detail::RuntimeTensorWriter<float> writer(reference);
    const size_t scaleCount = scales.elementCount();
    const size_t fast = scales.shape().dimensions()[1];
    data.shape().forEachCoordinateLastDimensionFastest(
        IndexRange::all(data.shape().elementCount()), [&](size_t, std::span<const size_t> index) {
            if (indexReader(index) >= scaleCount)
                throw std::runtime_error("MX scale index exceeds scale count.");
        });
    data.shape().forEachCoordinateLastDimensionFastest(
        IndexRange::all(data.shape().elementCount()), [&](size_t, std::span<const size_t> index) {
            const size_t scale = indexReader(index);
            writer.store(index, dataReader(index) * scaleReader(scale / fast, scale % fast));
        });
}
}  // namespace roc::hostnumerics
