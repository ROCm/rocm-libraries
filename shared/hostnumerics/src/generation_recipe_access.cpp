// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/generation_recipe_access.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/generation.hpp>

#include "detail/generation_primitives.hpp"
#include "detail/generation_values.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/operation_conversion.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics::detail {
namespace {
using WriteConstant = std::function<void(std::span<std::byte>, ptrdiff_t)>;

bool fillContiguous(const Tensor& destination, std::span<const size_t> order,
                    const WriteConstant& write) {
    const size_t groupSize = scalarElementGroupSize(destination.type());
    const ptrdiff_t start = destination.layout().offset();
    if ((groupSize > 1 && start != 0) || !hasContiguousStrides(destination.layout(), order))
        return false;

    // Repeat a byte-aligned group. Write any partial packed group element
    // by element to preserve padding.
    const auto storage = destination.rawEncodedBackingStorage();
    const size_t count = destination.elementCount();
    const size_t groups = count / groupSize;
    if (groups != 0) {
        for (size_t i = 0; i < groupSize; ++i) write(storage, start + static_cast<ptrdiff_t>(i));
        const size_t bits = scalarTypeInfo(destination.type()).storageBits;
        const size_t groupBytes = groupSize * bits / 8;
        auto* first = storage.data() + static_cast<size_t>(start) * (bits / 8);
        const size_t size = groups * groupBytes;
        const std::byte byte = *first;
        if (std::all_of(first + 1, first + groupBytes, [byte](auto b) { return b == byte; })) {
            std::fill_n(first, size, byte);
        } else {
            for (size_t filled = groupBytes; filled < size;) {
                const size_t next = std::min(filled, size - filled);
                std::memcpy(first + filled, first, next);
                filled += next;
            }
        }
    }
    for (size_t i = groups * groupSize; i < count; ++i)
        write(storage, start + static_cast<ptrdiff_t>(i));
    return true;
}

struct GenerationRun {
    size_t firstIndex;
    size_t indexStride;
    StridedOffsets offsets;
    size_t count;
    std::span<size_t> coordinates;
    size_t axis;
};

// A parallel boundary must own whole bytes. In a padded layout with distinct
// offsets, the largest stride separates disjoint slices. Taking a whole group
// of slices also aligns the next slice to a byte, even for an odd stride.
size_t partitionGranularity(const Tensor& destination, std::span<const size_t> order,
                            bool contiguous) {
    const size_t group = scalarElementGroupSize(destination.type());
    if (group == 1) return 1;
    const auto& layout = destination.layout();
    const size_t count = destination.elementCount();
    if (static_cast<size_t>(layout.offset()) % group != 0) return count;
    if (contiguous) return std::min(group, count);
    const size_t outer = order.front();
    const auto [smallest, largest] = std::ranges::minmax(layout.strides());
    if (smallest < 0 || layout.stride(outer) != largest || layout.shape()[outer] < group)
        return count;
    return group * (count / layout.shape()[outer]);
}

// Overlapping views need last-dimension-fastest writes, independently of the
// permutation that numbers their samples.
void forEachGenerationRun(const Tensor& destination, std::span<const size_t> logicalOrder,
                          bool usesCoordinates,
                          const std::function<void(const GenerationRun&)>& generate) {
    const auto& shape = destination.shape();
    const auto& layout = destination.layout();
    const size_t count = shape.elementCount();
    if (count == 1) {
        std::vector<size_t> origin(shape.rank());
        generate({0, 1, {layout.offset(), 1}, 1, origin, 0});
        return;
    }

    const bool contiguous = hasContiguousStrides(layout, logicalOrder);
    const bool independent = contiguous || hasProvablyDistinctElementOffsets(layout);
    const size_t group =
        independent ? partitionGranularity(destination, logicalOrder, contiguous) : count;
    const auto fixedOrder = independent ? std::vector<size_t>{} : ascendingIndexOrder(shape.rank());
    const auto order = independent ? logicalOrder : std::span<const size_t>(fixedOrder);
    const bool sameOrder = independent || std::ranges::equal(order, logicalOrder);
    const bool linear = sameOrder && !usesCoordinates && contiguous;
    const IndexIteration traversal(shape, order);
    std::optional<IndexIteration> logical;
    if (!sameOrder) logical.emplace(shape, logicalOrder);

    // Skip trailing singleton axes. The sample stride is the product of
    // extents faster than this axis in the recipe's indexing order.
    size_t inner = 0;
    for (size_t axis : order)
        if (shape[axis] > 1) inner = axis;
    size_t indexStride = 1;
    for (size_t axis : std::views::reverse(logicalOrder)) {
        if (axis == inner) break;
        indexStride *= shape[axis];
    }

    const size_t partitions =
        std::min(count / group, static_cast<size_t>(operationThreadCount(count, 4096)));

    forEachParallelIndex(partitions, count, true, 4096, [&](size_t partition) {
        const auto [firstGroup, endGroup] =
            evenlyPartitionedRange(count / group, partitions, partition);
        size_t first = firstGroup * group;
        const size_t end = partition + 1 == partitions ? count : endGroup * group;
        if (linear) {
            const ptrdiff_t base = layout.offset() + static_cast<ptrdiff_t>(first);
            generate({first, 1, {base, 1}, end - first, {}, 0});
            return;
        }
        std::vector<size_t> indices(shape.rank());
        const auto coordinates = usesCoordinates ? std::span(indices) : std::span<size_t>{};
        while (first < end) {
            traversal.coordinates(first, indices);
            const size_t length = std::min(end - first, shape[inner] - indices[inner]);
            const size_t sample = logical ? logical->linearIndex(indices) : first;
            const StridedOffsets offsets{preparedElementOffset(layout, indices),
                                         layout.strides()[inner]};
            generate({sample, indexStride, offsets, length, coordinates, inner});
            first += length;
        }
    });
}

template <typename Function>
void forEachGenerationElement(const Tensor& destination, std::span<const size_t> order,
                              bool usesCoordinates, Function&& function) {
    forEachGenerationRun(destination, order, usesCoordinates, [&](const GenerationRun& run) {
        for (size_t i = 0; i < run.count; ++i) {
            function(std::span<const size_t>(run.coordinates), run.firstIndex + i * run.indexStride,
                     run.offsets[i]);
            if (!run.coordinates.empty()) ++run.coordinates[run.axis];
        }
    });
}
}  // namespace

struct GenerationRecipeAccess {
    using Component = GenerationRecipe::Component;
    using Value = GenerationRecipe::Value;
    using Coordinates = std::span<const size_t>;
    using Transforms = std::span<const Component::Transform>;
    static constexpr uint64_t realDomain = generation_random_domain_version_1::realComponent;
    static constexpr uint64_t imaginaryDomain =
        generation_random_domain_version_1::imaginaryComponent;

    static double asDouble(const Value& value) {
        return value.asDouble();
    }

    static double asDouble(auto value) {
        return static_cast<double>(value);
    }

    static bool negates(const AlternatingSignGenerationParameters& sign, Coordinates indices) {
        size_t parity = 0;
        for (size_t axis : sign.dimensions) parity ^= indices[axis];
        return ((parity & 1U) != 0) == sign.negativeWhenOdd;
    }

    static double transform(double value, Transforms steps, Coordinates indices) {
        for (const auto& step : steps) {
            if (const auto* unary = std::get_if<Component::Unary>(&step)) {
                value = (*unary)(value);
            } else if (const auto* affine = std::get_if<GenerationAffineValueParameters>(&step)) {
                value = value * affine->scale + affine->offset;
            } else if (const auto* sign = std::get_if<AlternatingSignGenerationParameters>(&step)) {
                if (negates(*sign, indices)) value = -value;
            } else {
                const auto& diagonal = std::get<Component::Diagonal>(step);
                if (indices[diagonal.firstAxis] != indices[diagonal.secondAxis]) value = 0.0;
            }
        }
        return value;
    }

    // A mask alone keeps the source's integer width. Arithmetic transforms
    // compute in double from the first arithmetic operation onwards.
    static Value mapped(Value value, Transforms steps, Coordinates indices) {
        while (!steps.empty()) {
            const auto* diagonal = std::get_if<Component::Diagonal>(&steps.front());
            if (!diagonal) return transform(value.asDouble(), steps, indices);
            if (indices[diagonal->firstAxis] != indices[diagonal->secondAxis]) value = 0.0;
            steps = steps.subspan(1);
        }
        return value;
    }

    static bool usesCoordinates(Transforms transforms) {
        return std::ranges::any_of(transforms, [](const auto& step) {
            return std::holds_alternative<AlternatingSignGenerationParameters>(step) ||
                   std::holds_alternative<Component::Diagonal>(step);
        });
    }

    static bool usesCoordinates(const Component& component) {
        return std::holds_alternative<Component::SerialDimension>(component.source_) ||
               std::holds_alternative<AffineIndexRemainderGenerationParameters>(
                   component.source_) ||
               usesCoordinates(component.transforms_);
    }

    static bool isConstant(const Component& component) {
        return (std::holds_alternative<Value>(component.source_) ||
                std::holds_alternative<Component::TypeConstant>(component.source_)) &&
               !usesCoordinates(component.transforms_);
    }

    template <bool Checked>
    static int64_t affineIndexRemainder(const AffineIndexRemainderGenerationParameters& parameters,
                                        std::span<const size_t> indices) {
        int64_t value = parameters.offset;
        if constexpr (!Checked) {
            for (size_t dimension = 0; dimension < indices.size(); ++dimension)
                value += parameters.dimensionCoefficients[dimension] *
                         static_cast<int64_t>(indices[dimension]);
        } else {
            for (size_t dimension = 0; dimension < indices.size(); ++dimension) {
                const int64_t coefficient = parameters.dimensionCoefficients[dimension];
                if (indices[dimension] > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
                    throw std::runtime_error("Affine-index coordinate exceeds Int64.");
                const int64_t index = static_cast<int64_t>(indices[dimension]);
                if ((coefficient > 0 &&
                     index > std::numeric_limits<int64_t>::max() / coefficient) ||
                    (coefficient < 0 && index > 0 &&
                     coefficient < std::numeric_limits<int64_t>::min() / index))
                    throw std::runtime_error("Affine-index multiplication overflow.");
                const int64_t term = coefficient * index;

                if ((term > 0 && value > std::numeric_limits<int64_t>::max() - term) ||
                    (term < 0 && value < std::numeric_limits<int64_t>::min() - term))
                    throw std::runtime_error("Affine-index addition overflow.");
                value += term;
            }
        }
        return value % parameters.positiveDivisor;
    }

    static void validateComponent(const Component& component, const Shape& shape) {
        const auto checkAxis = [&](size_t axis) {
            if (axis >= shape.rank())
                throw std::runtime_error("Generation dimension exceeds tensor rank.");
        };
        if (const auto* serial = std::get_if<Component::SerialDimension>(&component.source_))
            checkAxis(serial->dimension);
        if (const auto* raw = std::get_if<Component::RawSource>(&component.source_)) {
            if (const auto* serial = std::get_if<Component::SerialDimension>(raw))
                checkAxis(serial->dimension);
        }
        for (const auto& step : component.transforms_) {
            if (const auto* diagonal = std::get_if<Component::Diagonal>(&step)) {
                checkAxis(diagonal->firstAxis);
                checkAxis(diagonal->secondAxis);
            }
            if (const auto* sign = std::get_if<AlternatingSignGenerationParameters>(&step))
                for (size_t axis : sign->dimensions) checkAxis(axis);
        }
        if (const auto* affine =
                std::get_if<AffineIndexRemainderGenerationParameters>(&component.source_)) {
            if (affine->dimensionCoefficients.size() != shape.rank())
                throw std::runtime_error(
                    "Affine-index coefficient count must match the tensor rank.");
            // The corners selected by the coefficient signs bound every partial
            // sum, so the hot loop can use unchecked arithmetic.
            std::vector<size_t> corner(shape.rank());
            for (bool positive : {false, true}) {
                for (size_t axis = 0; axis < shape.rank(); ++axis) {
                    corner[axis] =
                        (affine->dimensionCoefficients[axis] > 0) == positive ? shape[axis] - 1 : 0;
                }
                (void)affineIndexRemainder<true>(*affine, corner);
            }
        }
    }

    static void validateComponents(const GenerationRecipe& recipe, const Shape& shape) {
        if (shape.elementCount() == 0) return;
        if (recipe.indexOffset_ > std::numeric_limits<size_t>::max() - (shape.elementCount() - 1))
            throw std::runtime_error("Generation sample index offset overflows size_t.");
        validateComponent(recipe.real_, shape);
        if (const auto* imaginary = std::get_if<Component>(&recipe.imaginary_))
            validateComponent(*imaginary, shape);
    }

    // Resolve the source once per invocation. Contiguous generation can inline
    // sampling in the chunk loop. Point queries and MX use the same samplers.
    template <typename Consumer>
    static void withNumericalSource(const Component& component, ScalarType type, uint64_t seed,
                                    uint64_t domain, Consumer&& consume) {
        std::visit(
            [&](const auto& source) {
                using Source = std::remove_cvref_t<decltype(source)>;
                if constexpr (std::is_same_v<Source, Value>) {
                    consume([source](Coordinates, size_t) { return source; });
                } else if constexpr (std::is_same_v<Source, std::vector<Value>>) {
                    consume([seed, domain, &source](Coordinates, size_t index) {
                        return source[counterRandom(seed, domain, index) % source.size()];
                    });
                } else if constexpr (std::is_same_v<Source, UniformIntegerGenerationParameters>) {
                    consume([seed, domain, source](Coordinates, size_t index) {
                        return indexedUniformInteger<false>(seed, domain, index, source.lower,
                                                            source.upper);
                    });
                } else if constexpr (std::is_same_v<Source, UniformRealGenerationParameters>) {
                    consume([seed, domain, source](Coordinates, size_t index) {
                        return uniformRealValue(source, counterRandom(seed, domain, index) >> 11);
                    });
                } else if constexpr (std::is_same_v<Source, Component::BinomialHalf>) {
                    const auto mask =
                        source.trials == 64 ? ~uint64_t{0} : (uint64_t{1} << source.trials) - 1U;
                    consume([seed, domain, mask](Coordinates, size_t index) {
                        return static_cast<double>(
                            std::popcount(counterRandom(seed, domain, index) & mask));
                    });
                } else if constexpr (std::is_same_v<Source, NormalGenerationParameters>) {
                    consume([seed, domain, source](Coordinates, size_t index) {
                        constexpr double twoPi = 6.28318530717958647692528676655900576;
                        const double first = indexedUniformUnit(seed, domain, 2 * index);
                        const double second = indexedUniformUnit(seed, domain, 2 * index + 1);
                        const double normal =
                            std::sqrt(-2.0 * std::log(first)) * std::cos(twoPi * second);
                        return source.mean + source.standardDeviation * normal;
                    });
                } else if constexpr (std::is_same_v<Source, Component::SerialIndex>) {
                    consume([](Coordinates, size_t index) { return index; });
                } else if constexpr (std::is_same_v<Source, Component::SerialDimension>) {
                    consume([source](Coordinates indices, size_t) {
                        return indices[source.dimension];
                    });
                } else if constexpr (std::is_same_v<Source,
                                                    AffineIndexRemainderGenerationParameters>) {
                    consume([&source](Coordinates indices, size_t) {
                        return affineIndexRemainder<false>(source, indices);
                    });
                } else if constexpr (std::is_same_v<Source, Component::TypeConstant>) {
                    consume([value = source(type)](Coordinates, size_t) { return value; });
                } else if constexpr (std::is_same_v<Source, Component::UniformTypeRange>) {
                    consume([seed, domain, maximum = typeMaximum(type).asDouble()](Coordinates,
                                                                                   size_t index) {
                        return maximum * (2.0 * indexedUniformUnit(seed, domain, index) - 1.0);
                    });
                } else if constexpr (std::is_same_v<Source,
                                                    RandomEncodedExponentGenerationParameters>) {
                    consume([seed, domain, exponent = prepareEncodedExponent(source, type)](
                                Coordinates, size_t index) {
                        return exponent(counterRandom(seed, domain, index));
                    });
                } else {
                    throw std::runtime_error("Raw generation requires encoded storage output.");
                }
            },
            component.source_);
    }

    static PreparedNumericalGenerator prepareNumericalComponent(const Component& component,
                                                                const GenerationRecipe& recipe,
                                                                ScalarType type, uint64_t domain) {
        PreparedNumericalGenerator generator;
        withNumericalSource(component, type, recipe.seed_, domain, [&](auto sample) {
            generator = [sample, steps = Transforms(component.transforms_),
                         offset = recipe.indexOffset_](Coordinates indices, size_t index) {
                const auto value = sample(indices, index + offset);
                return transform(asDouble(value), steps, indices);
            };
        });
        return generator;
    }

    template <typename Consumer>
    static void withRawSource(const GenerationRecipe& recipe, ScalarType type, Consumer&& consume) {
        const auto* raw = std::get_if<Component::RawSource>(&recipe.real_.source_);
        if (!raw)
            throw std::runtime_error("Numerical generation recipe does not produce raw bits.");
        const uint64_t seed = recipe.seed_;
        std::visit(
            [&](const auto& source) {
                using Source = std::remove_cvref_t<decltype(source)>;
                if constexpr (std::is_same_v<Source, uint64_t>) {
                    consume([source](Coordinates, size_t) { return source; });
                } else if constexpr (std::is_same_v<Source, UniformIntegerGenerationParameters>) {
                    consume([seed, source](Coordinates, size_t index) {
                        return static_cast<uint64_t>(indexedUniformInteger<false>(
                            seed, realDomain, index, source.lower, source.upper));
                    });
                } else if constexpr (std::is_same_v<Source, Component::UniformFiniteEncodedValue>) {
                    consume([seed, values = finiteEncodedValues(type)](Coordinates, size_t index) {
                        return values[counterRandom(seed, realDomain, index) % values.size()];
                    });
                } else if constexpr (std::is_same_v<Source, Component::RandomRawBits>) {
                    consume([seed](Coordinates, size_t index) {
                        return counterRandom(seed, realDomain, index);
                    });
                } else {
                    consume([source](Coordinates indices, size_t) {
                        return indices[source.dimension];
                    });
                }
            },
            *raw);
    }

    // Raw codes depend only on the storage width. Use an unsigned word for
    // byte-addressable data and the existing packed codecs for four and six bits.
    template <typename Visitor>
    static auto visitRawStorage(ScalarType type, Visitor&& visit) {
        switch (scalarTypeInfo(type).storageBits) {
            case 4:
                return visit(ScalarTag<ScalarType::UInt4>{});
            case 6:
                return visit(ScalarTag<ScalarType::Float6E2M3>{});
            case 8:
                return visit(ScalarTag<ScalarType::UInt8>{});
            case 16:
                return visit(ScalarTag<ScalarType::UInt16>{});
            case 32:
                return visit(ScalarTag<ScalarType::UInt32>{});
            case 64:
                return visit(ScalarTag<ScalarType::UInt64>{});
            default:
                throw std::runtime_error("Unsupported width for raw generation.");
        }
    }

    using RawWriter = void (*)(std::span<std::byte>, ptrdiff_t, uint64_t);

    static RawWriter rawWriter(ScalarType type) {
        return visitRawStorage(type, []<typename Tag>(Tag) -> RawWriter {
            return [](std::span<std::byte> storage, ptrdiff_t offset, uint64_t value) {
                preparedWriteCode<Tag>(storage, offset, static_cast<ScalarCode<Tag>>(value));
            };
        });
    }

    static constexpr bool isIntegerCategory(ScalarCategory category) {
        return category == ScalarCategory::Boolean || category == ScalarCategory::SignedInteger ||
               category == ScalarCategory::UnsignedInteger;
    }

    template <typename EncodedValue>
    static bool generateContiguousPacked(const Tensor& destination, EncodedValue&& encodedValue) {
        const uint16_t bits = scalarTypeInfo(destination.type()).storageBits;
        if (destination.layout().offset() != 0) return false;

        const size_t elementsPerGroup = scalarElementGroupSize(destination.type());
        const size_t bytesPerGroup = elementsPerGroup * bits / 8;
        const size_t elementCount = destination.elementCount();
        const size_t fullGroupCount = elementCount / elementsPerGroup;
        const uint32_t valueMask = (uint32_t{1} << bits) - 1U;
        const auto storage = destination.rawEncodedBackingStorage();

        forEachParallelIndex(fullGroupCount, elementCount, true, 4096, [&](size_t groupIndex) {
            uint32_t packed = 0;
            const size_t firstElement = groupIndex * elementsPerGroup;
            for (size_t element = 0; element < elementsPerGroup; ++element)
                packed |= (static_cast<uint32_t>(encodedValue(firstElement + element)) & valueMask)
                          << (element * bits);
            for (size_t byte = 0; byte < bytesPerGroup; ++byte)
                storage[groupIndex * bytesPerGroup + byte] =
                    static_cast<std::byte>((packed >> (byte * 8)) & 0xffU);
        });

        for (size_t logicalIndex = fullGroupCount * elementsPerGroup; logicalIndex < elementCount;
             ++logicalIndex)
            preparedWritePackedBits(storage, logicalIndex * bits, bits,
                                    static_cast<uint32_t>(encodedValue(logicalIndex)));
        return true;
    }

    template <typename Tag, typename EncodedValue>
    static bool generateContiguousEncodedValues(const Tensor& destination,
                                                EncodedValue&& encodedValue) {
        using Storage = typename Tag::Storage;
        if constexpr (std::is_void_v<Storage>) {
            return generateContiguousPacked(destination, std::forward<EncodedValue>(encodedValue));
        } else {
            const auto storage = destination.rawEncodedBackingStorage();
            const size_t byteOffset =
                static_cast<size_t>(destination.layout().offset()) * sizeof(Storage);
            if (reinterpret_cast<uintptr_t>(storage.data() + byteOffset) % alignof(Storage) != 0)
                return false;
            auto* output = reinterpret_cast<Storage*>(storage.data() + byteOffset);
            forEachParallelIndex(
                destination.elementCount(), destination.elementCount(), true, 4096,
                [&](size_t logicalIndex) { output[logicalIndex] = encodedValue(logicalIndex); });
            return true;
        }
    }

    static constexpr size_t maximumDiscreteLookupSize = 256;
    static constexpr size_t uniformRealLookupBits = 12;
    static constexpr size_t uniformRealLookupSize = size_t{1} << uniformRealLookupBits;
    static constexpr size_t uniformRandomMantissaBits = 53;
    static constexpr size_t uniformRealLookupShift =
        uniformRandomMantissaBits - uniformRealLookupBits;
    static constexpr uint16_t ambiguousUniformRealLookupValue = 0x100U;

    template <typename Tag>
    static ScalarCode<Tag> encodeValue(const Value& value, const ScalarConversionOptions& options) {
        return std::visit([&](auto number) { return encodeTensorScalarCode<Tag>(number, options); },
                          value.number);
    }

    // Cache conversion of small finite candidate sets. The original counter
    // still selects the candidate, including repeats and the sign of zero.
    static bool generateDiscrete(const Tensor& destination, const GenerationRecipe& recipe,
                                 Coordinates order, const ScalarConversionOptions& options) {
        const auto& component = recipe.real_;
        const auto* choices = std::get_if<std::vector<Value>>(&component.source_);
        const auto* bounds = std::get_if<UniformIntegerGenerationParameters>(&component.source_);
        if (!choices && !bounds) return false;
        const size_t count =
            choices ? choices->size()
                    : static_cast<size_t>(static_cast<int64_t>(bounds->upper) - bounds->lower + 1);
        if (count > maximumDiscreteLookupSize) return false;

        Transforms steps = component.transforms_;
        const auto* sign = steps.empty()
                               ? nullptr
                               : std::get_if<AlternatingSignGenerationParameters>(&steps.back());
        if (sign) steps = steps.first(steps.size() - 1);
        if (usesCoordinates(steps)) return false;

        const bool contiguous = hasContiguousStrides(destination.layout(), order);

        std::vector<Value> candidates;
        candidates.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto value =
                choices ? (*choices)[i]
                        : Value(static_cast<int64_t>(bounds->lower) + static_cast<int64_t>(i));
            const auto candidate = mapped(value, steps, {});
            candidates.push_back(sign ? Value(candidate.asDouble()) : candidate);
        }

        return visitScalarType(destination.type(), [&]<typename Tag>() {
            if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex) {
                return false;
            } else {
                std::array<ScalarCode<Tag>, maximumDiscreteLookupSize> encoded;
                std::array<ScalarCode<Tag>, maximumDiscreteLookupSize> negative;
                try {
                    for (size_t i = 0; i < count; ++i) {
                        encoded[i] = encodeValue<Tag>(candidates[i], options);
                        if (sign) negative[i] = encodeValue<Tag>(-asDouble(candidates[i]), options);
                    }
                } catch (const std::runtime_error&) {
                    // Some candidates may never be selected. Check conversions
                    // at the sampled indices in the ordinary path instead.
                    return false;
                }
                const auto select = [seed = recipe.seed_, offset = recipe.indexOffset_,
                                     count](size_t index) {
                    return counterRandom(seed, realDomain, index + offset) % count;
                };
                if (!contiguous || sign) {
                    const auto storage = destination.rawEncodedBackingStorage();
                    forEachGenerationElement(
                        destination, order, sign != nullptr,
                        [&](Coordinates indices, size_t index, ptrdiff_t offset) {
                            const size_t selected = select(index);
                            const auto code = sign && negates(*sign, indices) ? negative[selected]
                                                                              : encoded[selected];
                            preparedWriteCode<Tag>(storage, offset, code);
                        });
                    return true;
                }
                return generateContiguousEncodedValues<Tag>(
                    destination, [&](size_t index) { return encoded[select(index)]; });
            }
        });
    }

    static double uniformRealValue(const UniformRealGenerationParameters& bounds,
                                   uint64_t randomMantissa) {
        // Preserve the counter stream's arithmetic unless the interval width
        // overflows. Opposite finite endpoints can still be interpolated.
        if (!std::isfinite(bounds.upper - bounds.lower) && std::isfinite(bounds.lower) &&
            std::isfinite(bounds.upper))
            return std::lerp(bounds.lower, bounds.upper, uniformUnitFromMantissa(randomMantissa));
        return uniformRealFromMantissa(randomMantissa, bounds.lower, bounds.upper);
    }

    template <typename Tag>
    static auto prepareEncodedUniformRealLookup(const UniformRealGenerationParameters& pattern) {
        // Uniform generation is monotonic in the 53 random mantissa bits. If both ends of a
        // bucket encode identically, every value in that bucket does too. Only buckets crossing
        // an encoding boundary need the full floating-point calculation at generation time.
        std::array<uint16_t, uniformRealLookupSize> values{};
        for (size_t bucket = 0; bucket < uniformRealLookupSize; ++bucket) {
            const uint64_t firstMantissa = static_cast<uint64_t>(bucket) << uniformRealLookupShift;
            const uint64_t lastMantissa =
                (static_cast<uint64_t>(bucket + 1) << uniformRealLookupShift) - 1U;
            const uint32_t first = static_cast<uint32_t>(encodeTensorScalarCode<Tag>(
                uniformRealValue(pattern, firstMantissa), operationStoreOptions(Tag::type)));
            const uint32_t last = static_cast<uint32_t>(encodeTensorScalarCode<Tag>(
                uniformRealValue(pattern, lastMantissa), operationStoreOptions(Tag::type)));
            values[bucket] =
                first == last ? static_cast<uint16_t>(first) : ambiguousUniformRealLookupValue;
        }
        return values;
    }

    static bool generateContiguousUniformReal(const Tensor& destination,
                                              const GenerationRecipe& recipe,
                                              const UniformRealGenerationParameters& bounds) {
        const auto mantissaAt = [seed = recipe.seed_, offset = recipe.indexOffset_](size_t index) {
            return counterRandom(seed, realDomain, index + offset) >> 11;
        };
        if (destination.type() == ScalarType::Float32) {
            // The sample is monotone in the mantissa. Check the actual rounded
            // endpoints once, then write directly without a temporary chunk.
            constexpr auto maximum = std::numeric_limits<float>::max();
            constexpr auto lastMantissa = (uint64_t{1} << uniformRandomMantissaBits) - 1;
            if (!(std::abs(uniformRealValue(bounds, 0)) <= maximum &&
                  std::abs(uniformRealValue(bounds, lastMantissa)) <= maximum))
                return false;
            return generateContiguousEncodedValues<ScalarTag<ScalarType::Float32>>(
                destination, [&](size_t index) {
                    return static_cast<float>(uniformRealValue(bounds, mantissaAt(index)));
                });
        }
        constexpr size_t minimumLookupElementCount = 16384;
        if (destination.elementCount() < minimumLookupElementCount ||
            !std::isfinite(bounds.lower) || !std::isfinite(bounds.upper - bounds.lower))
            return false;
        return visitScalarType(destination.type(), [&]<typename Tag>() {
            constexpr auto& info = scalarTypeInfo(Tag::type);
            if constexpr (info.category == ScalarCategory::FloatingPoint && info.isSigned &&
                          info.storageBits <= 8) {
                const auto encodedValues = prepareEncodedUniformRealLookup<Tag>(bounds);
                return generateContiguousEncodedValues<Tag>(destination, [&](size_t index) {
                    const uint64_t mantissa = mantissaAt(index);
                    const uint16_t encoded = encodedValues[mantissa >> uniformRealLookupShift];
                    return encoded == ambiguousUniformRealLookupValue
                               ? encodeTensorScalarCode<Tag>(uniformRealValue(bounds, mantissa),
                                                             operationStoreOptions(Tag::type))
                               : encoded;
                });
            } else {
                return false;
            }
        });
    }

    template <typename Element>
    using ChunkEncoder = void (*)(std::span<std::byte>, size_t, std::span<const Element>);

    static constexpr size_t generationChunkSize = 1024;

    // Encodes `values` as elements [firstElement, firstElement + values.size()) of storage
    // that starts at element zero. A chunk starts at a multiple of generationChunkSize, so only
    // the final chunk can end inside a packed group.
    template <typename Tag, typename Element>
    static void encodeChunk(std::span<std::byte> elements, size_t firstElement,
                            std::span<const Element> values) {
        using Storage = typename Tag::Storage;
        const auto options = operationStoreOptions(Tag::type);
        if constexpr (std::is_void_v<Storage>) {
            constexpr uint16_t bits = scalarTypeInfo(Tag::type).storageBits;
            constexpr size_t elementsPerGroup = scalarElementGroupSize(Tag::type);
            constexpr size_t bytesPerGroup = elementsPerGroup * bits / 8;
            constexpr uint32_t valueMask = (uint32_t{1} << bits) - 1U;
            static_assert(generationChunkSize % elementsPerGroup == 0);
            const size_t fullGroupCount = values.size() / elementsPerGroup;
            for (size_t group = 0; group < fullGroupCount; ++group) {
                uint32_t packed = 0;
                for (size_t element = 0; element < elementsPerGroup; ++element)
                    packed |= (static_cast<uint32_t>(encodeTensorScalarCode<Tag>(
                                   values[group * elementsPerGroup + element], options)) &
                               valueMask)
                              << (element * bits);
                const size_t firstByte = (firstElement / elementsPerGroup + group) * bytesPerGroup;
                for (size_t byte = 0; byte < bytesPerGroup; ++byte)
                    elements[firstByte + byte] =
                        static_cast<std::byte>((packed >> (byte * 8)) & 0xffU);
            }
            for (size_t index = fullGroupCount * elementsPerGroup; index < values.size(); ++index)
                preparedWritePackedBits(
                    elements, (firstElement + index) * bits, bits,
                    static_cast<uint32_t>(encodeTensorScalarCode<Tag>(values[index], options)));
        } else {
            auto* output = reinterpret_cast<Storage*>(elements.data()) + firstElement;
            for (size_t index = 0; index < values.size(); ++index)
                output[index] = encodeTensorScalarCode<Tag>(values[index], options);
        }
    }

    template <typename Element>
    static ChunkEncoder<Element> chunkEncoder(ScalarType type) {
        return visitScalarType(type, []<typename Tag>() -> ChunkEncoder<Element> {
            constexpr ScalarCategory category = scalarTypeInfo(Tag::type).category;
            if constexpr (category == ScalarCategory::Complex ||
                          (std::is_same_v<Element, int> && !isIntegerCategory(category)))
                throw std::logic_error("No contiguous generation encoder for this type.");
            else
                return &encodeChunk<Tag, Element>;
        });
    }

    // Returns the storage starting at the tensor's first element, or nothing when the typed
    // writers cannot address it: packed elements must start at bit zero, and wider elements
    // must be aligned for their storage type.
    static std::optional<std::span<std::byte>> contiguousElementStorage(const Tensor& destination) {
        const auto storage = destination.rawEncodedBackingStorage();
        return visitScalarType(
            destination.type(), [&]<typename Tag>() -> std::optional<std::span<std::byte>> {
                using Storage = typename Tag::Storage;
                if constexpr (std::is_void_v<Storage>) {
                    if (destination.layout().offset() != 0) return std::nullopt;
                    return storage;
                } else {
                    const size_t byteOffset =
                        static_cast<size_t>(destination.layout().offset()) * sizeof(Storage);
                    if (reinterpret_cast<uintptr_t>(storage.data() + byteOffset) %
                            alignof(Storage) !=
                        0)
                        return std::nullopt;
                    return storage.subspan(byteOffset);
                }
            });
    }

    // Computes each chunk's values for the pattern, then encodes the chunk for the destination
    // type, so the loops are instantiated once per pattern and once per type.
    template <typename Element, typename ValueAt>
    static bool generateContiguousChunks(const Tensor& destination, ValueAt&& valueAt) {
        const auto elements = contiguousElementStorage(destination);
        if (!elements) return false;
        const ChunkEncoder<Element> encode = chunkEncoder<Element>(destination.type());
        const size_t elementCount = destination.elementCount();
        const size_t chunkCount = (elementCount + generationChunkSize - 1) / generationChunkSize;
        forEachParallelIndex(chunkCount, elementCount, true, 4096, [&](size_t chunk) {
            std::array<Element, generationChunkSize> values;
            const size_t firstElement = chunk * generationChunkSize;
            const size_t count = std::min(generationChunkSize, elementCount - firstElement);
            for (size_t index = 0; index < count; ++index)
                values[index] = valueAt(firstElement + index);
            encode(*elements, firstElement, std::span<const Element>(values.data(), count));
        });
        return true;
    }

    template <typename Sampler>
    static bool generateContiguousRaw(const Tensor& destination, const Sampler& sample,
                                      size_t sampleOffset) {
        return visitRawStorage(destination.type(), [&]<typename Tag>(Tag) {
            return generateContiguousEncodedValues<Tag>(destination, [&](size_t index) {
                return static_cast<ScalarCode<Tag>>(sample({}, index + sampleOffset));
            });
        });
    }

    static void generateRaw(const Tensor& destination, const GenerationRecipe& recipe,
                            Coordinates order) {
        const auto& raw = std::get<Component::RawSource>(recipe.real_.source_);
        const auto write = rawWriter(destination.type());
        if (const auto* bits = std::get_if<uint64_t>(&raw)) {
            if (fillContiguous(destination, order, [&](auto storage, ptrdiff_t offset) {
                    write(storage, offset, *bits);
                }))
                return;
        }
        const bool coordinates = std::holds_alternative<Component::SerialDimension>(raw);
        const bool contiguous = !coordinates && hasContiguousStrides(destination.layout(), order);
        const auto storage = destination.rawEncodedBackingStorage();
        withRawSource(recipe, destination.type(), [&](auto sample) {
            if (contiguous && generateContiguousRaw(destination, sample, recipe.indexOffset_))
                return;
            forEachGenerationElement(destination, order, coordinates,
                                     [&](Coordinates indices, size_t index, ptrdiff_t offset) {
                                         write(storage, offset,
                                               sample(indices, index + recipe.indexOffset_));
                                     });
        });
    }

    template <typename Number>
    using NumericalWriter = void (*)(std::span<std::byte>, ptrdiff_t, Number,
                                     const ScalarConversionOptions&);

    template <typename Number>
    static NumericalWriter<Number> numericalWriter(ScalarType type) {
        return visitScalarType(type, []<typename Tag>() -> NumericalWriter<Number> {
            if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex) {
                throw std::logic_error("Expected a real destination.");
            } else {
                return [](std::span<std::byte> storage, ptrdiff_t offset, Number value,
                          const ScalarConversionOptions& options) {
                    if constexpr (std::is_same_v<Number, Value>)
                        preparedWriteCode<Tag>(storage, offset, encodeValue<Tag>(value, options));
                    else
                        preparedWriteCode<Tag>(storage, offset,
                                               encodeTensorScalarCode<Tag>(value, options));
                };
            }
        });
    }

    static void fillValue(const Tensor& destination, Coordinates order, const Value& value,
                          const ScalarConversionOptions& options) {
        visitScalarType(destination.type(), [&]<typename Tag>() {
            if constexpr (scalarTypeInfo(Tag::type).category != ScalarCategory::Complex) {
                const auto encoded = encodeValue<Tag>(value, options);
                if (fillContiguous(destination, order, [&](auto bytes, ptrdiff_t offset) {
                        preparedWriteCode<Tag>(bytes, offset, encoded);
                    }))
                    return;
                const auto storage = destination.rawEncodedBackingStorage();
                forEachGenerationElement(destination, order, false,
                                         [&](Coordinates, size_t, ptrdiff_t offset) {
                                             preparedWriteCode<Tag>(storage, offset, encoded);
                                         });
            }
        });
    }

    template <typename Sampler>
    static void generateValues(const Tensor& destination, Coordinates order, bool coordinates,
                               bool fastChunks, const ScalarConversionOptions& options,
                               const Sampler& sample) {
        using Result = decltype(sample({}, size_t{}));
        if (fastChunks) {
            const auto valueAt = [&](size_t index) { return sample({}, index); };
            if constexpr (std::is_same_v<Result, size_t> || std::is_same_v<Result, double>) {
                if (generateContiguousChunks<Result>(destination, valueAt)) return;
            } else if constexpr (std::is_same_v<Result, int>) {
                if (isIntegerCategory(scalarTypeInfo(destination.type()).category)) {
                    if (generateContiguousChunks<int>(destination, valueAt)) return;
                } else if (generateContiguousChunks<double>(destination, valueAt)) {
                    return;
                }
            }
        }
        const auto storage = destination.rawEncodedBackingStorage();
        const auto write = numericalWriter<Result>(destination.type());
        forEachGenerationElement(destination, order, coordinates,
                                 [&](Coordinates indices, size_t index, ptrdiff_t offset) {
                                     write(storage, offset, sample(indices, index), options);
                                 });
    }

    static void generateReal(const Tensor& destination, const GenerationRecipe& recipe,
                             Coordinates order, std::optional<ScalarConversionOptions> selected) {
        const auto& component = recipe.real_;
        const auto type = destination.type();
        const auto options = selected.value_or(operationStoreOptions(type));
        if (generateDiscrete(destination, recipe, order, options)) return;
        const bool coordinates = usesCoordinates(component);
        const bool fastChunks =
            !coordinates && !selected && hasContiguousStrides(destination.layout(), order);
        const Transforms steps = component.transforms_;
        if (fastChunks && steps.empty()) {
            const auto* bounds = std::get_if<UniformRealGenerationParameters>(&component.source_);
            if (bounds && generateContiguousUniformReal(destination, recipe, *bounds)) return;
        }

        withNumericalSource(component, type, recipe.seed_, realDomain, [&](auto sample) {
            const auto source = [sample, offset = recipe.indexOffset_](Coordinates indices,
                                                                       size_t index) {
                return sample(indices, index + offset);
            };
            if (isConstant(component)) {
                fillValue(destination, order, mapped(source({}, 0), steps, {}), options);
            } else if (steps.empty()) {
                generateValues(destination, order, coordinates, fastChunks, options, source);
            } else if (std::ranges::all_of(steps, [](const auto& step) {
                           return std::holds_alternative<Component::Diagonal>(step);
                       })) {
                generateValues(destination, order, true, false, options,
                               [&](Coordinates indices, size_t index) {
                                   return mapped(source(indices, index), steps, indices);
                               });
            } else {
                generateValues(destination, order, coordinates, fastChunks, options,
                               [&](Coordinates indices, size_t index) {
                                   return transform(asDouble(source(indices, index)), steps,
                                                    indices);
                               });
            }
        });
    }

    static auto complexGenerator(const GenerationRecipe& recipe, ScalarType type) {
        auto real = prepareNumericalComponent(recipe.real_, recipe, type, realDomain);
        PreparedNumericalGenerator imaginary;
        if (const auto* component = std::get_if<Component>(&recipe.imaginary_))
            imaginary = prepareNumericalComponent(*component, recipe, type, imaginaryDomain);
        const bool replicate =
            std::holds_alternative<GenerationRecipe::ReplicateReal>(recipe.imaginary_);
        return [real = std::move(real), imaginary = std::move(imaginary), replicate](
                   Coordinates indices, size_t index) -> std::complex<double> {
            const double value = real(indices, index);
            if (imaginary) return {value, imaginary(indices, index)};
            return {value, replicate ? value : 0.0};
        };
    }

    static void generateComplex(const Tensor& destination, const GenerationRecipe& recipe,
                                Coordinates order, const ScalarConversionOptions& options) {
        const auto generator = complexGenerator(recipe, destination.type());
        const auto* imaginary = std::get_if<Component>(&recipe.imaginary_);
        const bool coordinates =
            usesCoordinates(recipe.real_) || (imaginary && usesCoordinates(*imaginary));
        const bool constant = isConstant(recipe.real_) && (!imaginary || isConstant(*imaginary));
        const auto storage = destination.rawEncodedBackingStorage();
        visitScalarType(destination.type(), [&]<typename Tag>() {
            if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex) {
                const auto encode = [&](Coordinates indices, size_t index) {
                    return encodeTensorScalarCode<Tag>(generator(indices, index), options);
                };
                if (constant) {
                    const auto code = encode({}, 0);
                    if (fillContiguous(destination, order, [&](auto bytes, ptrdiff_t offset) {
                            preparedWriteCode<Tag>(bytes, offset, code);
                        }))
                        return;
                }
                if (!coordinates && hasContiguousStrides(destination.layout(), order) &&
                    generateContiguousEncodedValues<Tag>(
                        destination, [&](size_t index) { return encode({}, index); }))
                    return;
                forEachGenerationElement(destination, order, coordinates,
                                         [&](Coordinates indices, size_t index, ptrdiff_t offset) {
                                             preparedWriteCode<Tag>(storage, offset,
                                                                    encode(indices, index));
                                         });
            }
        });
    }

    static void generateElement(const Tensor& destination, size_t logicalIndex,
                                const GenerationRecipe& recipe, const Permutation& order,
                                std::optional<ScalarConversionOptions> selected) {
        const auto indices = destination.shape().coordinates(logicalIndex, order);
        validateComponents(recipe, destination.shape());
        const auto type = destination.type();
        const auto options = selected.value_or(operationStoreOptions(type));
        if (scalarTypeInfo(type).category == ScalarCategory::Complex) {
            destination.storeFrom(indices, complexGenerator(recipe, type)(indices, logicalIndex),
                                  options);
        } else if (recipe.isRaw()) {
            const auto write = rawWriter(type);
            const auto offset = preparedElementOffset(destination.layout(), indices);
            withRawSource(recipe, type, [&](auto sample) {
                write(destination.rawEncodedBackingStorage(), offset,
                      sample(indices, logicalIndex + recipe.indexOffset_));
            });
        } else {
            const auto& component = recipe.real_;
            withNumericalSource(component, type, recipe.seed_, realDomain, [&](auto sample) {
                const auto value = mapped(sample(indices, logicalIndex + recipe.indexOffset_),
                                          component.transforms_, indices);
                std::visit([&](auto number) { destination.storeFrom(indices, number, options); },
                           value.number);
            });
        }
    }

    static void generateTensor(const Tensor& destination, const GenerationRecipe& recipe,
                               const Permutation& indexOrder,
                               std::optional<ScalarConversionOptions> selected) {
        validateShapeOrder(indexOrder, destination.shape().rank());
        validateComponents(recipe, destination.shape());
        if (destination.elementCount() == 0) return;
        const auto order = indexOrder.entries();
        if (scalarTypeInfo(destination.type()).category == ScalarCategory::Complex)
            generateComplex(destination, recipe, order,
                            selected.value_or(operationStoreOptions(destination.type())));
        else if (recipe.isRaw())
            generateRaw(destination, recipe, order);
        else
            generateReal(destination, recipe, order, selected);
    }

    static PreparedNumericalGenerator prepareNumerical(const GenerationRecipe& recipe,
                                                       ScalarType type) {
        return prepareNumericalComponent(recipe.real_, recipe, type, realDomain);
    }
};

PreparedNumericalGenerator prepareNumericalGenerator(const GenerationRecipe& recipe,
                                                     ScalarType destinationType,
                                                     const Shape& shape) {
    GenerationRecipeAccess::validateComponents(recipe, shape);
    return GenerationRecipeAccess::prepareNumerical(recipe, destinationType);
}

}  // namespace roc::hostnumerics::detail

namespace roc::hostnumerics {
void generate(Tensor destination, const GenerationRecipe& recipe, const Permutation& order,
              std::optional<ScalarConversionOptions> options) {
    detail::GenerationRecipeAccess::generateTensor(destination, recipe, order, options);
}

void generateAt(Tensor destination, size_t logicalIndex, const GenerationRecipe& recipe,
                const Permutation& order, std::optional<ScalarConversionOptions> options) {
    detail::GenerationRecipeAccess::generateElement(destination, logicalIndex, recipe, order,
                                                    options);
}
}  // namespace roc::hostnumerics
