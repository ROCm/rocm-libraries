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
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/generation.hpp>

#include "detail/generation_primitives.hpp"
#include "detail/generation_values.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics::detail {
struct GenerationRecipeAccess {
    using Component = GenerationRecipe::Component;

    template <typename Pattern>
    static constexpr bool isRawPattern =
        std::is_same_v<Pattern, Component::RawConstantPattern> ||
        std::is_same_v<Pattern, Component::UniformRawIntegerPattern> ||
        std::is_same_v<Pattern, Component::UniformFiniteEncodedValuePattern> ||
        std::is_same_v<Pattern, Component::RandomRawBitsPattern> ||
        std::is_same_v<Pattern, Component::RawSerialDimensionPattern>;

    static bool isRawComponent(const Component& component) {
        return std::visit(
            [](const auto& pattern) {
                return isRawPattern<std::remove_cvref_t<decltype(pattern)>>;
            },
            component.pattern_);
    }

    template <bool Checked = true, typename Pattern>
    static uint64_t rawGenerationValueKnown(const Pattern& pattern, uint64_t seed, uint64_t domain,
                                            std::span<const size_t> indices, const Shape& shape,
                                            size_t logicalIndex, ScalarType destinationType,
                                            const PreparedGenerationValues* prepared = nullptr) {
        if constexpr (std::is_same_v<Pattern, Component::RawConstantPattern>) {
            return pattern.parameters.bits;
        } else if constexpr (std::is_same_v<Pattern, Component::UniformRawIntegerPattern>) {
            return static_cast<uint64_t>(static_cast<int64_t>(indexedUniformInteger<Checked>(
                seed, domain, logicalIndex, pattern.parameters.lower, pattern.parameters.upper)));
        } else if constexpr (std::is_same_v<Pattern, Component::UniformFiniteEncodedValuePattern>) {
            if constexpr (Checked)
                return uniformFiniteEncodedValue(destinationType, seed, domain, logicalIndex);
            else
                return prepared->finiteEncodings[counterRandom(seed, domain, logicalIndex) %
                                                 prepared->finiteEncodings.size()];
        } else if constexpr (std::is_same_v<Pattern, Component::RandomRawBitsPattern>) {
            return counterRandom(seed, domain, logicalIndex);
        } else if constexpr (std::is_same_v<Pattern, Component::RawSerialDimensionPattern>) {
            if (Checked && pattern.parameters.dimension >= shape.rank())
                throw std::runtime_error("Generation dimension exceeds tensor rank.");
            return static_cast<uint64_t>(indices[pattern.parameters.dimension]);
        } else {
            throw std::runtime_error("Requested generation pattern does not produce raw storage.");
        }
    }

    static uint64_t rawGenerationValue(const Component& component, uint64_t seed, uint64_t domain,
                                       std::span<const size_t> indices, const Shape& shape,
                                       size_t logicalIndex, ScalarType destinationType) {
        return std::visit(
            [&](const auto& pattern) -> uint64_t {
                return rawGenerationValueKnown(pattern, seed, domain, indices, shape, logicalIndex,
                                               destinationType);
            },
            component.pattern_);
    }

    static double uniformRealValue(const Component::UniformRealPattern& pattern,
                                   uint64_t randomMantissa) {
        return uniformRealFromMantissa(randomMantissa, pattern.parameters.lower,
                                       pattern.parameters.upper);
    }

    template <bool Checked>
    static int64_t affineIndexRemainder(const AffineIndexRemainderGenerationParameters& parameters,
                                        std::span<const size_t> indices) {
        if (Checked && parameters.dimensionCoefficients.size() != indices.size())
            throw std::runtime_error("Affine-index coefficient count must match the tensor rank.");
        if (Checked && parameters.positiveDivisor <= 0)
            throw std::runtime_error("Affine-index remainder divisor must be positive.");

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

    template <bool Checked = true, typename Pattern>
    static double baseGenerationValueKnown(const Pattern& pattern, uint64_t seed, uint64_t domain,
                                           std::span<const size_t> indices, const Shape& shape,
                                           size_t logicalIndex, ScalarType destinationType,
                                           const PreparedGenerationValues* prepared = nullptr) {
        if constexpr (std::is_same_v<Pattern, Component::ZeroPattern>) {
            return 0.0;
        } else if constexpr (std::is_same_v<Pattern, Component::ConstantPattern>) {
            return pattern.parameters.value;
        } else if constexpr (std::is_same_v<Pattern, Component::ChoicePattern>) {
            if (Checked && pattern.parameters.values.empty())
                throw std::runtime_error("Choice generation requires values.");
            return pattern.parameters.values[counterRandom(seed, domain, logicalIndex) %
                                             pattern.parameters.values.size()];
        } else if constexpr (std::is_same_v<Pattern, Component::UniformIntegerPattern>) {
            return static_cast<double>(indexedUniformInteger<Checked>(
                seed, domain, logicalIndex, pattern.parameters.lower, pattern.parameters.upper));
        } else if constexpr (std::is_same_v<Pattern, Component::AbsoluteUniformIntegerPattern>) {
            return std::abs(static_cast<double>(indexedUniformInteger<Checked>(
                seed, domain, logicalIndex, pattern.parameters.lower, pattern.parameters.upper)));
        } else if constexpr (std::is_same_v<Pattern, Component::UniformRealPattern>) {
            if (Checked && pattern.parameters.lower > pattern.parameters.upper)
                throw std::runtime_error("Uniform-real lower bound exceeds upper bound.");
            return uniformRealValue(pattern, counterRandom(seed, domain, logicalIndex) >> 11);
        } else if constexpr (std::is_same_v<Pattern, Component::BinomialHalfPattern>) {
            const uint32_t trials = pattern.parameters.trials;
            const uint64_t mask = trials == 64 ? ~uint64_t{0} : (uint64_t{1} << trials) - 1U;
            return static_cast<double>(
                std::popcount(counterRandom(seed, domain, logicalIndex) & mask));
        } else if constexpr (std::is_same_v<Pattern, Component::NormalPattern>) {
            constexpr double twoPi = 6.28318530717958647692528676655900576;
            const double first = indexedUniformUnit(seed, domain, 2 * logicalIndex);
            const double second = indexedUniformUnit(seed, domain, 2 * logicalIndex + 1);
            const double standardNormal =
                std::sqrt(-2.0 * std::log(first)) * std::cos(twoPi * second);
            return pattern.parameters.mean + pattern.parameters.standardDeviation * standardNormal;
        } else if constexpr (std::is_same_v<Pattern, Component::SinePattern>) {
            return std::sin(static_cast<double>(logicalIndex));
        } else if constexpr (std::is_same_v<Pattern, Component::CosinePattern>) {
            return std::cos(static_cast<double>(logicalIndex));
        } else if constexpr (std::is_same_v<Pattern, Component::AbsoluteSinePattern>) {
            return std::abs(std::sin(static_cast<double>(logicalIndex)));
        } else if constexpr (std::is_same_v<Pattern, Component::AbsoluteCosinePattern>) {
            return std::abs(std::cos(static_cast<double>(logicalIndex)));
        } else if constexpr (std::is_same_v<Pattern, Component::SerialIndexPattern>) {
            return static_cast<double>(logicalIndex);
        } else if constexpr (std::is_same_v<Pattern, Component::SerialDimensionPattern>) {
            if (Checked && pattern.parameters.dimension >= shape.rank())
                throw std::runtime_error("Generation dimension exceeds tensor rank.");
            return static_cast<double>(indices[pattern.parameters.dimension]);
        } else if constexpr (std::is_same_v<Pattern, Component::AffineIndexRemainderPattern>) {
            return static_cast<double>(affineIndexRemainder<Checked>(pattern.parameters, indices));
        } else if constexpr (std::is_same_v<Pattern, Component::IdentityPattern>) {
            if (Checked && shape.rank() < 2)
                throw std::runtime_error("Identity generation requires rank at least two.");
            return indices[0] == indices[1] ? 1.0 : 0.0;
        } else if constexpr (std::is_same_v<Pattern,
                                            Component::CheckerboardUniformIntegerPattern>) {
            double value = static_cast<double>(indexedUniformInteger<Checked>(
                seed, domain, logicalIndex, pattern.parameters.lower, pattern.parameters.upper));
            size_t parity = 0;
            for (const size_t index : indices) parity ^= index;
            return (parity & 1U) == 0 ? -value : value;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeMaximumPattern>) {
            if constexpr (Checked)
                return typeMaximum(destinationType);
            else
                return prepared->constant;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeLowestPattern>) {
            if constexpr (Checked)
                return typeLowest(destinationType);
            else
                return prepared->constant;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeDenormalMinimumPattern>) {
            if constexpr (Checked)
                return typeDenormalMinimum(destinationType);
            else
                return prepared->constant;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeDenormalMaximumPattern>) {
            if constexpr (Checked)
                return typeDenormalMaximum(destinationType);
            else
                return prepared->constant;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeNaNPattern>) {
            if constexpr (Checked)
                return typeNaN(destinationType);
            else
                return prepared->constant;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeInfinityPattern>) {
            if constexpr (Checked)
                return typeInfinity(destinationType, false);
            else
                return prepared->constant;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeNegativeInfinityPattern>) {
            if constexpr (Checked)
                return typeInfinity(destinationType, true);
            else
                return prepared->constant;
        } else if constexpr (std::is_same_v<Pattern, Component::TypeNegativeZeroPattern>) {
            return -0.0;
        } else if constexpr (std::is_same_v<Pattern, Component::UniformTypeRangePattern>) {
            const double maximum = Checked ? typeMaximum(destinationType) : prepared->maximum;
            const double unit = indexedUniformUnit(seed, domain, logicalIndex);
            return maximum * (2.0 * unit - 1.0);
        } else if constexpr (std::is_same_v<Pattern, Component::RandomEncodedExponentPattern>) {
            if constexpr (Checked)
                return randomEncodedExponentValue(pattern.parameters, seed, domain, logicalIndex,
                                                  destinationType);
            else
                return prepared->exponent(counterRandom(seed, domain, logicalIndex));
        } else {
            throw std::runtime_error("Raw generation requires encoded storage output.");
        }
    }

    template <bool Checked = true, typename Pattern>
    static double generationValueKnown(const Component& component, const Pattern& pattern,
                                       uint64_t seed, uint64_t domain,
                                       std::span<const size_t> indices, const Shape& shape,
                                       size_t logicalIndex, ScalarType destinationType,
                                       const PreparedGenerationValues* prepared = nullptr) {
        if (component.zeroOutsideMainDiagonal_) {
            if (Checked && shape.rank() < 2)
                throw std::runtime_error("Main-diagonal generation requires rank at least two.");
            if (indices[0] != indices[1]) return 0.0;
        }
        double value = baseGenerationValueKnown<Checked>(pattern, seed, domain, indices, shape,
                                                         logicalIndex, destinationType, prepared);
        switch (component.unaryTransform_) {
            case Component::UnaryTransform::None:
                break;
            case Component::UnaryTransform::Absolute:
                value = std::abs(value);
                break;
            case Component::UnaryTransform::Sine:
                value = std::sin(value);
                break;
            case Component::UnaryTransform::Cosine:
                value = std::cos(value);
                break;
            case Component::UnaryTransform::Exp2:
                value = std::exp2(value);
                break;
            default:
                throw std::runtime_error("Invalid generation transform.");
        }
        if (component.affineValue_)
            value = value * component.affineValue_->scale + component.affineValue_->offset;

        if (component.alternatingSign_.has_value()) {
            size_t parity = 0;
            for (const size_t dimension : component.alternatingSign_->dimensions) {
                if (Checked && dimension >= shape.rank())
                    throw std::runtime_error(
                        "Alternating-sign generation dimension exceeds tensor rank.");
                parity ^= indices[dimension];
            }
            if (((parity & 1U) != 0) == component.alternatingSign_->negativeWhenOdd) value = -value;
        }
        return value;
    }

    static double generationValue(const Component& component, uint64_t seed, uint64_t domain,
                                  std::span<const size_t> indices, const Shape& shape,
                                  size_t logicalIndex, ScalarType destinationType) {
        return std::visit(
            [&](const auto& pattern) {
                return generationValueKnown(component, pattern, seed, domain, indices, shape,
                                            logicalIndex, destinationType);
            },
            component.pattern_);
    }

    static const GenerationRecipe::BoundComponent& realComponent(const GenerationRecipe& recipe) {
        return std::visit(
            [](const auto& policy) -> const GenerationRecipe::BoundComponent& {
                using Policy = std::remove_cvref_t<decltype(policy)>;
                if constexpr (std::is_same_v<Policy, GenerationRecipe::ReplicatedPolicy>)
                    return policy.value;
                else
                    return policy.real;
            },
            recipe.complexPolicy_);
    }

    static uint64_t randomDomain(const GenerationRecipe::BoundComponent& component) {
        return component.randomDomain;
    }

    static void generateElement(Tensor destination, const GenerationRecipe& recipe,
                                std::span<const size_t> indices, size_t logicalIndex,
                                const ScalarConversionOptions* selectedOptions = nullptr) {
        validateRecipe(recipe, destination.shape(), destination.type());
        const auto options =
            selectedOptions ? *selectedOptions : operationStoreOptions(destination.type());
        if (scalarTypeInfo(destination.type()).category == ScalarCategory::Complex) {
            const auto generator = prepareComplexGenerator(recipe, destination.type());
            destination.storeFrom(indices, generator(indices, destination.shape(), logicalIndex),
                                  options);
            return;
        }

        const auto& bound = realComponent(recipe);
        const size_t sampleIndex = logicalIndex + recipe.indexOffset();
        if (bound.component.isRaw()) {
            const uint64_t bits =
                rawGenerationValue(bound.component, recipe.seed(), bound.randomDomain, indices,
                                   destination.shape(), sampleIndex, destination.type());
            rawWriter(destination.type())(
                destination.rawEncodedBackingStorage(),
                detail::preparedElementOffset(destination.layout(), indices), bits);
            return;
        }
        if (withIntegralIndexGenerator(
                bound.component, recipe.indexOffset(), [&](bool, const auto& generator) {
                    destination.storeFrom(
                        indices, generator(indices, destination.shape(), logicalIndex), options);
                }))
            return;
        destination.storeFrom(
            indices,
            generationValue(bound.component, recipe.seed(), bound.randomDomain, indices,
                            destination.shape(), sampleIndex, destination.type()),
            options);
    }

    using NumericalWriter = void (*)(std::span<std::byte>, ptrdiff_t, double);
    using RawWriter = void (*)(std::span<std::byte>, ptrdiff_t, uint64_t);

    static NumericalWriter numericalWriter(ScalarType type) {
        return visitScalarType(type, []<typename Tag>() -> NumericalWriter {
            return [](std::span<std::byte> storage, ptrdiff_t offset, double value) {
                preparedEncodeScalarKnown<Tag>(storage, offset, value);
            };
        });
    }

    static RawWriter rawWriter(ScalarType type) {
        return visitScalarType(type, []<typename Tag>() -> RawWriter {
            constexpr uint16_t bits = scalarTypeInfo(Tag::type).storageBits;
            if constexpr (bits > 64) {
                throw std::runtime_error("Raw generation supports scalar encodings up to 64 bits.");
            } else {
                return [](std::span<std::byte> storage, ptrdiff_t offset, uint64_t value) {
                    constexpr uint16_t bits = scalarTypeInfo(Tag::type).storageBits;
                    if constexpr (bits <= 32)
                        preparedWritePackedBits(storage, preparedBitOffset(Tag::type, offset), bits,
                                                static_cast<uint32_t>(value));
                    else
                        std::memcpy(storage.data() + static_cast<size_t>(
                                                         preparedBitOffset(Tag::type, offset) / 8),
                                    &value, sizeof(value));
                };
            }
        });
    }

    template <typename Pattern>
    static constexpr bool patternUsesCoordinates =
        std::is_same_v<Pattern, Component::SerialDimensionPattern> ||
        std::is_same_v<Pattern, Component::AffineIndexRemainderPattern> ||
        std::is_same_v<Pattern, Component::IdentityPattern> ||
        std::is_same_v<Pattern, Component::CheckerboardUniformIntegerPattern> ||
        std::is_same_v<Pattern, Component::RawSerialDimensionPattern>;

    template <typename Pattern>
    static bool usesCoordinates(const Component& component) {
        return patternUsesCoordinates<Pattern> || component.zeroOutsideMainDiagonal_ ||
               component.alternatingSign_.has_value();
    }

    template <typename Pattern>
    static constexpr bool isConstantPattern =
        std::is_same_v<Pattern, Component::ZeroPattern> ||
        std::is_same_v<Pattern, Component::ConstantPattern> ||
        std::is_same_v<Pattern, Component::TypeMaximumPattern> ||
        std::is_same_v<Pattern, Component::TypeLowestPattern> ||
        std::is_same_v<Pattern, Component::TypeDenormalMinimumPattern> ||
        std::is_same_v<Pattern, Component::TypeDenormalMaximumPattern> ||
        std::is_same_v<Pattern, Component::TypeNaNPattern> ||
        std::is_same_v<Pattern, Component::TypeInfinityPattern> ||
        std::is_same_v<Pattern, Component::TypeNegativeInfinityPattern> ||
        std::is_same_v<Pattern, Component::TypeNegativeZeroPattern>;

    static bool hasValueMapping(const Component& component) {
        return component.unaryTransform_ != Component::UnaryTransform::None ||
               component.affineValue_.has_value();
    }

    template <typename Pattern>
    static bool isUnmodifiedComponent(const Component& component) {
        return !usesCoordinates<Pattern>(component) && !hasValueMapping(component);
    }

    // These indices can exceed the exact range of double before destination conversion.
    // Keep each pattern's fixed traversal properties visible to scalar dispatch so it can omit
    // unused constant-fill and coordinate-free loops.
    template <typename Consumer>
    static bool withIntegralIndexGenerator(const Component& component, size_t sampleOffset,
                                           Consumer&& consume) {
        if (hasValueMapping(component) || component.alternatingSign_ ||
            component.zeroOutsideMainDiagonal_)
            return false;
        if (std::holds_alternative<Component::SerialIndexPattern>(component.pattern_)) {
            consume(std::false_type{},
                    [sampleOffset](std::span<const size_t>, const Shape&, size_t index) {
                        return index + sampleOffset;
                    });
        } else if (const auto* serial =
                       std::get_if<Component::SerialDimensionPattern>(&component.pattern_)) {
            consume(std::true_type{}, [axis = serial->parameters.dimension](
                                          std::span<const size_t> indices, const Shape&, size_t) {
                return indices[axis];
            });
        } else if (const auto* affine =
                       std::get_if<Component::AffineIndexRemainderPattern>(&component.pattern_)) {
            consume(std::true_type{}, [&](std::span<const size_t> indices, const Shape&, size_t) {
                return affineIndexRemainder<false>(affine->parameters, indices);
            });
        } else {
            return false;
        }
        return true;
    }

    template <typename Pattern>
    static PreparedGenerationValues prepareValues(const Pattern& pattern, ScalarType type) {
        PreparedGenerationValues result;
        if constexpr (isConstantPattern<Pattern>)
            result.constant = baseGenerationValueKnown(pattern, 0, 0, {}, Shape{}, 0, type);
        else if constexpr (std::is_same_v<Pattern, Component::UniformTypeRangePattern>)
            result.maximum = typeMaximum(type);
        else if constexpr (std::is_same_v<Pattern, Component::RandomEncodedExponentPattern>)
            result.exponent = prepareEncodedExponent(pattern.parameters, type);
        else if constexpr (std::is_same_v<Pattern, Component::UniformFiniteEncodedValuePattern>)
            result.finiteEncodings = finiteEncodedValues(type);
        return result;
    }

    template <typename Pattern>
    static double preparedBaseValue(const Component&, const void* erasedPattern, uint64_t seed,
                                    uint64_t domain, std::span<const size_t> indices,
                                    const Shape& shape, size_t logicalIndex,
                                    ScalarType destinationType,
                                    const PreparedGenerationValues& values) {
        return baseGenerationValueKnown<false>(*static_cast<const Pattern*>(erasedPattern), seed,
                                               domain, indices, shape, logicalIndex,
                                               destinationType, &values);
    }

    template <typename Pattern>
    static double preparedModifiedValue(const Component& component, const void* erasedPattern,
                                        uint64_t seed, uint64_t domain,
                                        std::span<const size_t> indices, const Shape& shape,
                                        size_t logicalIndex, ScalarType destinationType,
                                        const PreparedGenerationValues& values) {
        return generationValueKnown<false>(component, *static_cast<const Pattern*>(erasedPattern),
                                           seed, domain, indices, shape, logicalIndex,
                                           destinationType, &values);
    }

    template <typename Pattern>
    static uint64_t preparedRawValue(const void* erasedPattern, uint64_t seed, uint64_t domain,
                                     std::span<const size_t> indices, const Shape& shape,
                                     size_t logicalIndex, ScalarType destinationType,
                                     const PreparedGenerationValues& values) {
        return rawGenerationValueKnown<false>(*static_cast<const Pattern*>(erasedPattern), seed,
                                              domain, indices, shape, logicalIndex, destinationType,
                                              &values);
    }

    static PreparedNumericalGenerator prepareNumericalComponent(
        const GenerationRecipe::BoundComponent& bound, const GenerationRecipe& recipe,
        ScalarType destinationType) {
        if (bound.component.isRaw())
            throw std::runtime_error("Raw generation does not support complex output.");
        return std::visit(
            [&](const auto& pattern) {
                using Pattern = std::remove_cvref_t<decltype(pattern)>;
                return PreparedNumericalGenerator{
                    .component = &bound.component,
                    .pattern = &pattern,
                    .seed = recipe.seed(),
                    .domain = randomDomain(bound),
                    .destinationType = destinationType,
                    .value = isUnmodifiedComponent<Pattern>(bound.component)
                                 ? preparedBaseValue<Pattern>
                                 : preparedModifiedValue<Pattern>,
                    .values = prepareValues(pattern, destinationType),
                    .usesCoordinates = usesCoordinates<Pattern>(bound.component),
                    .isConstant =
                        isConstantPattern<Pattern> && !usesCoordinates<Pattern>(bound.component),
                    .indexOffset = recipe.indexOffset(),
                };
            },
            bound.component.pattern_);
    }

    static PreparedRawGenerator prepareRawComponent(const GenerationRecipe::BoundComponent& bound,
                                                    const GenerationRecipe& recipe,
                                                    ScalarType destinationType) {
        if (!bound.component.isRaw())
            throw std::runtime_error("Numerical generation recipe does not produce raw bits.");
        return std::visit(
            [&](const auto& pattern) {
                using Pattern = std::remove_cvref_t<decltype(pattern)>;
                return PreparedRawGenerator{
                    .pattern = &pattern,
                    .seed = recipe.seed(),
                    .domain = randomDomain(bound),
                    .destinationType = destinationType,
                    .value = preparedRawValue<Pattern>,
                    .values = prepareValues(pattern, destinationType),
                    .usesCoordinates = usesCoordinates<Pattern>(bound.component),
                    .indexOffset = recipe.indexOffset(),
                };
            },
            bound.component.pattern_);
    }

    template <typename WriteFirst>
    static bool fillContiguous(Tensor destination, std::span<const size_t> order,
                               WriteFirst&& writeFirst) {
        const uint16_t storageBits = scalarTypeInfo(destination.type()).storageBits;
        if (!detail::isContiguous(destination.layout(), order)) return false;

        const size_t elementCount = destination.elementCount();
        if (elementCount == 0) return true;
        const auto storage = destination.rawEncodedBackingStorage();
        if (storageBits % 8 != 0) {
            if (destination.layout().offset() != 0) return false;
            const size_t elementsPerGroup = scalarElementGroupSize(destination.type());
            const size_t bytesPerGroup = elementsPerGroup * storageBits / 8;
            const size_t fullGroupCount = elementCount / elementsPerGroup;
            if (fullGroupCount == 0) {
                for (size_t logicalIndex = 0; logicalIndex < elementCount; ++logicalIndex)
                    writeFirst(storage, static_cast<ptrdiff_t>(logicalIndex));
                return true;
            }

            for (size_t logicalIndex = 0; logicalIndex < elementsPerGroup; ++logicalIndex)
                writeFirst(storage, static_cast<ptrdiff_t>(logicalIndex));
            const size_t fullGroupBytes = fullGroupCount * bytesPerGroup;
            size_t initializedBytes = bytesPerGroup;
            while (initializedBytes < fullGroupBytes) {
                const size_t copyBytes =
                    std::min(initializedBytes, fullGroupBytes - initializedBytes);
                std::memcpy(storage.data() + initializedBytes, storage.data(), copyBytes);
                initializedBytes += copyBytes;
            }
            for (size_t logicalIndex = fullGroupCount * elementsPerGroup;
                 logicalIndex < elementCount; ++logicalIndex)
                writeFirst(storage, static_cast<ptrdiff_t>(logicalIndex));
            return true;
        }

        const size_t elementBytes = storageBits / 8;
        const size_t byteOffset = static_cast<size_t>(destination.layout().offset()) * elementBytes;
        const size_t byteCount = elementCount * elementBytes;
        writeFirst(storage, destination.layout().offset());

        size_t initializedBytes = elementBytes;
        while (initializedBytes < byteCount) {
            const size_t copyBytes = std::min(initializedBytes, byteCount - initializedBytes);
            std::memcpy(storage.data() + byteOffset + initializedBytes, storage.data() + byteOffset,
                        copyBytes);
            initializedBytes += copyBytes;
        }
        return true;
    }

    template <typename Function>
    static void forEachGenerationElement(Tensor destination, std::span<const size_t> logicalOrder,
                                         bool valueUsesCoordinates, Function&& function) {
        const detail::IndexIteration logicalPlan(destination.shape(), logicalOrder);
        const size_t elementCount = logicalPlan.count();
        const bool independent = hasProvablyIndependentElements(destination);
        const auto fixedTraversalOrder = ascendingIndexOrder(destination.shape().rank());
        const std::span<const size_t> traversalOrder =
            independent ? logicalOrder : std::span<const size_t>(fixedTraversalOrder);
        const detail::IndexIteration traversalPlan(destination.shape(), traversalOrder);
        const bool sameOrder = std::ranges::equal(traversalPlan.axes(), logicalPlan.axes());
        const bool contiguous = detail::isContiguous(destination.layout(), traversalOrder);
        const bool trackCoordinates = valueUsesCoordinates || !contiguous || !sameOrder;
        const int threadCount = independent ? operationThreadCount(elementCount, 4096) : 1;

        const auto runRange = [&](size_t first, size_t end) {
            if (first == end) return;
            std::vector<size_t> indices;
            if (trackCoordinates) {
                indices.resize(destination.shape().rank());
                traversalPlan.coordinates(first, indices);
            }
            for (size_t traversalIndex = first; traversalIndex < end; ++traversalIndex) {
                const size_t logicalIndex =
                    sameOrder ? traversalIndex : logicalPlan.linearIndex(indices);
                const ptrdiff_t offset =
                    contiguous
                        ? destination.layout().offset() + static_cast<ptrdiff_t>(traversalIndex)
                        : detail::preparedElementOffset(destination.layout(), indices);
                function(std::span<const size_t>(indices), logicalIndex, offset);
                if (trackCoordinates) traversalPlan.advance(indices);
            }
        };

        const size_t partitionCount = static_cast<size_t>(threadCount);
        forEachParallelIndex(partitionCount, elementCount, true, 4096, [&](size_t partition) {
            const auto [first, pastLast] =
                evenlyPartitionedRange(elementCount, partitionCount, partition);
            runRange(first, pastLast);
        });
    }

    static constexpr bool isIntegerCategory(ScalarCategory category) {
        return category == ScalarCategory::Boolean || category == ScalarCategory::SignedInteger ||
               category == ScalarCategory::UnsignedInteger;
    }

    template <typename Tag>
    static auto rawStorageValue(uint64_t value) {
        using Storage = typename Tag::Storage;
        if constexpr (std::is_void_v<Storage>)
            return static_cast<uint32_t>(value);
        else
            return static_cast<Storage>(value);
    }

    template <typename EncodedValue>
    static bool generateContiguousPacked(Tensor destination, std::span<const size_t> order,
                                         bool valueUsesCoordinates, EncodedValue&& encodedValue) {
        const uint16_t bits = scalarTypeInfo(destination.type()).storageBits;
        if (bits >= 8 || valueUsesCoordinates || destination.layout().offset() != 0 ||
            !detail::isContiguous(destination.layout(), order))
            return false;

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
    static bool generateContiguousEncodedValues(Tensor destination, std::span<const size_t> order,
                                                EncodedValue&& encodedValue) {
        using Storage = typename Tag::Storage;
        if constexpr (std::is_void_v<Storage>) {
            return generateContiguousPacked(destination, order, false,
                                            std::forward<EncodedValue>(encodedValue));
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

    template <typename Encoded>
    struct EncodedDiscreteLookup {
        std::array<Encoded, maximumDiscreteLookupSize> values{};
        size_t size = 0;
    };

    struct AlternatingDimension {
        size_t stride;
        size_t oddExtent;
    };

    struct PreparedAlternatingSign {
        std::vector<AlternatingDimension> dimensions;
        std::vector<uint8_t> repeatingNegation;
        size_t repeatMask = 0;
        bool negativeWhenOdd;

        bool negatesFromDimensions(size_t logicalIndex) const {
            size_t parity = 0;
            for (const auto [stride, oddExtent] : dimensions) {
                size_t coordinate = stride == 1 ? logicalIndex : logicalIndex / stride;
                if (oddExtent != 0) coordinate %= oddExtent;
                parity ^= coordinate;
            }
            return ((parity & 1U) != 0) == negativeWhenOdd;
        }

        bool negates(size_t logicalIndex) const {
            if (repeatingNegation.empty()) return negatesFromDimensions(logicalIndex);
            const size_t index = repeatMask == 0 ? logicalIndex % repeatingNegation.size()
                                                 : logicalIndex & repeatMask;
            return repeatingNegation[index] != 0;
        }
    };

    static PreparedAlternatingSign prepareAlternatingSign(const Component& component,
                                                          const Shape& shape,
                                                          std::span<const size_t> order) {
        const auto& parameters = *component.alternatingSign_;
        std::vector<size_t> strides(shape.rank(), 1);
        size_t stride = 1;
        for (auto axis = order.rbegin(); axis != order.rend(); ++axis) {
            strides[*axis] = stride;
            stride *= shape.dimensions()[*axis];
        }

        PreparedAlternatingSign result{
            .dimensions = {},
            .repeatingNegation = {},
            .repeatMask = 0,
            .negativeWhenOdd = parameters.negativeWhenOdd,
        };
        result.dimensions.reserve(parameters.dimensions.size());
        constexpr size_t maximumRepeatSize = 65536;
        size_t repeatSize = shape.elementCount() == 0 ? 0 : 1;
        for (const size_t dimension : parameters.dimensions) {
            if (dimension >= shape.rank())
                throw std::runtime_error(
                    "Alternating-sign generation dimension exceeds tensor rank.");
            const size_t extent = shape[dimension];
            result.dimensions.push_back(
                {.stride = strides[dimension], .oddExtent = extent % 2 == 0 ? 0 : extent});
            if (extent <= 1 || repeatSize == 0) continue;
            const size_t coordinatePeriodFactor = extent % 2 == 0 ? 2 : extent;
            if (strides[dimension] > maximumRepeatSize / coordinatePeriodFactor) {
                repeatSize = 0;
                continue;
            }
            const size_t dimensionPeriod = strides[dimension] * coordinatePeriodFactor;
            const size_t commonDivisor = std::gcd(repeatSize, dimensionPeriod);
            if (repeatSize / commonDivisor > maximumRepeatSize / dimensionPeriod)
                repeatSize = 0;
            else
                repeatSize = repeatSize / commonDivisor * dimensionPeriod;
        }
        if (repeatSize != 0) {
            result.repeatingNegation.resize(repeatSize);
            for (size_t index = 0; index < repeatSize; ++index)
                result.repeatingNegation[index] = result.negatesFromDimensions(index);
            if (std::has_single_bit(repeatSize)) result.repeatMask = repeatSize - 1;
        }
        return result;
    }

    template <typename Tag, typename Pattern>
    static auto prepareEncodedDiscreteValues(const Pattern& pattern, bool negate) {
        // The random counter still selects one source candidate per logical element. Caching only
        // removes repeated conversion of that finite candidate set, so both the distribution and
        // the seed-to-output mapping remain unchanged.
        using Encoded =
            decltype(encodeCheckedScalarCode<Tag>(0.0, operationStoreOptions(Tag::type)));
        EncodedDiscreteLookup<Encoded> lookup;
        if constexpr (std::is_same_v<Pattern, Component::ChoicePattern>) {
            if (pattern.parameters.values.size() > maximumDiscreteLookupSize) return lookup;
            for (const double value : pattern.parameters.values)
                lookup.values[lookup.size++] = encodeCheckedScalarCode<Tag>(
                    negate ? -value : value, operationStoreOptions(Tag::type));
        } else {
            const int64_t lower = pattern.parameters.lower;
            const int64_t upper = pattern.parameters.upper;
            const uint64_t count = static_cast<uint64_t>(upper - lower + 1);
            if (count > maximumDiscreteLookupSize) return lookup;
            for (int64_t value = lower; value <= upper; ++value) {
                const double generated =
                    std::is_same_v<Pattern, Component::AbsoluteUniformIntegerPattern>
                        ? std::abs(static_cast<double>(value))
                        : static_cast<double>(value);
                lookup.values[lookup.size++] = encodeCheckedScalarCode<Tag>(
                    negate ? -generated : generated, operationStoreOptions(Tag::type));
            }
        }
        return lookup;
    }

    // The lookup loops depend on the destination type only, so discrete patterns share them.
    template <typename Tag, typename Encoded>
    static bool generateContiguousLookupValues(
        Tensor destination, std::span<const size_t> indexOrder, uint64_t seed, uint64_t domain,
        const EncodedDiscreteLookup<Encoded>& encodedValues) {
        return generateContiguousEncodedValues<Tag>(
            destination, indexOrder, [&](size_t logicalIndex) {
                return encodedValues
                    .values[counterRandom(seed, domain, logicalIndex) % encodedValues.size];
            });
    }

    template <typename Tag, typename Encoded>
    static bool generateContiguousAlternatingLookupValues(
        Tensor destination, std::span<const size_t> indexOrder, uint64_t seed, uint64_t domain,
        const EncodedDiscreteLookup<Encoded>& encodedValues,
        const EncodedDiscreteLookup<Encoded>& negativeEncodedValues,
        const PreparedAlternatingSign& alternating) {
        return generateContiguousEncodedValues<Tag>(
            destination, indexOrder, [&](size_t logicalIndex) {
                const size_t selected =
                    counterRandom(seed, domain, logicalIndex) % encodedValues.size;
                return alternating.negates(logicalIndex) ? negativeEncodedValues.values[selected]
                                                         : encodedValues.values[selected];
            });
    }

    template <typename Tag>
    static auto prepareEncodedUniformRealLookup(const Component::UniformRealPattern& pattern) {
        // Uniform generation is monotonic in the 53 random mantissa bits. If both ends of a
        // bucket encode identically, every value in that bucket does too. Only buckets crossing
        // an encoding boundary need the full floating-point calculation at generation time.
        std::array<uint16_t, uniformRealLookupSize> values{};
        for (size_t bucket = 0; bucket < uniformRealLookupSize; ++bucket) {
            const uint64_t firstMantissa = static_cast<uint64_t>(bucket) << uniformRealLookupShift;
            const uint64_t lastMantissa =
                (static_cast<uint64_t>(bucket + 1) << uniformRealLookupShift) - 1U;
            const uint32_t first = static_cast<uint32_t>(encodeCheckedScalarCode<Tag>(
                uniformRealValue(pattern, firstMantissa), operationStoreOptions(Tag::type)));
            const uint32_t last = static_cast<uint32_t>(encodeCheckedScalarCode<Tag>(
                uniformRealValue(pattern, lastMantissa), operationStoreOptions(Tag::type)));
            values[bucket] =
                first == last ? static_cast<uint16_t>(first) : ambiguousUniformRealLookupValue;
        }
        return values;
    }

    // Returns the result of a lookup-table path, or nothing when the generic contiguous path
    // applies. A modified component that no lookup supports returns false.
    template <typename Tag, typename Pattern>
    static std::optional<bool> generateContiguousLookupType(
        Tensor destination, const GenerationRecipe& recipe,
        const GenerationRecipe::BoundComponent& bound, const Pattern& pattern,
        std::span<const size_t> indexOrder) {
        constexpr auto& info = scalarTypeInfo(Tag::type);
        constexpr bool signedFloatingPoint =
            info.category == ScalarCategory::FloatingPoint && info.isSigned;
        constexpr bool signedNumerical =
            signedFloatingPoint || info.category == ScalarCategory::SignedInteger;
        constexpr bool lowPrecisionFloatingPoint = signedFloatingPoint && info.storageBits <= 16;
        constexpr bool discretePattern =
            std::is_same_v<Pattern, Component::ChoicePattern> ||
            std::is_same_v<Pattern, Component::UniformIntegerPattern> ||
            std::is_same_v<Pattern, Component::AbsoluteUniformIntegerPattern>;
        const bool onlyAlternatingSign = bound.component.alternatingSign_.has_value() &&
                                         !bound.component.zeroOutsideMainDiagonal_ &&
                                         !hasValueMapping(bound.component);
        if (!isUnmodifiedComponent<Pattern>(bound.component) &&
            !(signedNumerical && discretePattern && onlyAlternatingSign))
            return false;

        if constexpr (signedNumerical && discretePattern) {
            if (lowPrecisionFloatingPoint || Tag::type == ScalarType::Int4 || onlyAlternatingSign) {
                const auto encodedValues = prepareEncodedDiscreteValues<Tag>(pattern, false);
                if (encodedValues.size != 0) {
                    const uint64_t seed = recipe.seed_;
                    const uint64_t domain = randomDomain(bound);
                    if (onlyAlternatingSign) {
                        const auto negativeEncodedValues =
                            prepareEncodedDiscreteValues<Tag>(pattern, true);
                        const PreparedAlternatingSign alternating = prepareAlternatingSign(
                            bound.component, destination.shape(), indexOrder);
                        return generateContiguousAlternatingLookupValues<Tag>(
                            destination, indexOrder, seed, domain, encodedValues,
                            negativeEncodedValues, alternating);
                    }
                    return generateContiguousLookupValues<Tag>(destination, indexOrder, seed,
                                                               domain, encodedValues);
                }
                if (onlyAlternatingSign) return false;
            }
        }

        constexpr bool subByteOrByteFloatingPoint = signedFloatingPoint && info.storageBits <= 8;
        if constexpr (subByteOrByteFloatingPoint &&
                      std::is_same_v<Pattern, Component::UniformRealPattern>) {
            constexpr size_t minimumLookupElementCount = 16384;
            if (destination.elementCount() >= minimumLookupElementCount &&
                std::isfinite(pattern.parameters.lower) &&
                std::isfinite(pattern.parameters.upper - pattern.parameters.lower)) {
                const auto encodedValues = prepareEncodedUniformRealLookup<Tag>(pattern);
                const uint64_t seed = recipe.seed_;
                const uint64_t domain = randomDomain(bound);
                return generateContiguousEncodedValues<Tag>(
                    destination, indexOrder, [&](size_t logicalIndex) {
                        const uint64_t mantissa = counterRandom(seed, domain, logicalIndex) >> 11;
                        const uint16_t encoded = encodedValues[mantissa >> uniformRealLookupShift];
                        return encoded == ambiguousUniformRealLookupValue
                                   ? encodeCheckedScalarCode<Tag>(
                                         uniformRealValue(pattern, mantissa),
                                         operationStoreOptions(Tag::type))
                                   : encoded;
                    });
            }
        }
        return std::nullopt;
    }

    template <typename Value>
    using ChunkEncoder = void (*)(std::span<std::byte>, size_t, std::span<const Value>);

    static constexpr size_t generationChunkSize = 1024;

    // Encodes `values` as elements [firstElement, firstElement + values.size()) of storage
    // that starts at element zero. A chunk starts at a multiple of generationChunkSize, so only
    // the final chunk can end inside a packed group.
    template <typename Tag, typename Value>
    static void encodeChunk(std::span<std::byte> elements, size_t firstElement,
                            std::span<const Value> values) {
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
                    packed |= (static_cast<uint32_t>(encodeCheckedScalarCode<Tag>(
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
                    static_cast<uint32_t>(encodeCheckedScalarCode<Tag>(values[index], options)));
        } else {
            auto* output = reinterpret_cast<Storage*>(elements.data()) + firstElement;
            for (size_t index = 0; index < values.size(); ++index)
                output[index] = encodeCheckedScalarCode<Tag>(values[index], options);
        }
    }

    template <typename Value>
    static ChunkEncoder<Value> chunkEncoder(ScalarType type) {
        return visitScalarType(type, []<typename Tag>() -> ChunkEncoder<Value> {
            constexpr ScalarCategory category = scalarTypeInfo(Tag::type).category;
            if constexpr (category == ScalarCategory::Complex ||
                          (std::is_same_v<Value, int> && !isIntegerCategory(category)))
                throw std::logic_error("No contiguous generation encoder for this type.");
            else
                return &encodeChunk<Tag, Value>;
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
    template <typename Value, typename ValueAt>
    static bool generateContiguousChunks(Tensor destination, ValueAt&& valueAt) {
        const auto elements = contiguousElementStorage(destination);
        if (!elements) return false;
        const ChunkEncoder<Value> encode = chunkEncoder<Value>(destination.type());
        const size_t elementCount = destination.elementCount();
        const size_t chunkCount = (elementCount + generationChunkSize - 1) / generationChunkSize;
        forEachParallelIndex(chunkCount, elementCount, true, 4096, [&](size_t chunk) {
            std::array<Value, generationChunkSize> values;
            const size_t firstElement = chunk * generationChunkSize;
            const size_t count = std::min(generationChunkSize, elementCount - firstElement);
            for (size_t index = 0; index < count; ++index)
                values[index] = valueAt(firstElement + index);
            encode(*elements, firstElement, std::span<const Value>(values.data(), count));
        });
        return true;
    }

    // Serial indices and uniform integers for integer destinations keep their exact integer
    // values. Every other pattern converts from double, as element-wise generation does.
    template <typename Pattern>
    static bool generateContiguousGenericValues(Tensor destination, const GenerationRecipe& recipe,
                                                const GenerationRecipe::BoundComponent& bound,
                                                const Pattern& pattern) {
        const ScalarType type = destination.type();
        if constexpr (std::is_same_v<Pattern, Component::SerialIndexPattern>) {
            return generateContiguousChunks<size_t>(
                destination, [](size_t logicalIndex) { return logicalIndex; });
        } else {
            const uint64_t seed = recipe.seed_;
            const uint64_t domain = randomDomain(bound);
            if constexpr (std::is_same_v<Pattern, Component::UniformIntegerPattern>) {
                if (isIntegerCategory(scalarTypeInfo(type).category))
                    return generateContiguousChunks<int>(destination, [&](size_t logicalIndex) {
                        return indexedUniformInteger<false>(seed, domain, logicalIndex,
                                                            pattern.parameters.lower,
                                                            pattern.parameters.upper);
                    });
            }
            const auto values = prepareValues(pattern, type);
            const Shape& shape = destination.shape();
            return generateContiguousChunks<double>(destination, [&](size_t logicalIndex) {
                return baseGenerationValueKnown<false>(pattern, seed, domain, {}, shape,
                                                       logicalIndex, type, &values);
            });
        }
    }

    template <typename Pattern>
    static bool generateCommonNumericalType(Tensor destination, const GenerationRecipe& recipe,
                                            const GenerationRecipe::BoundComponent& bound,
                                            const Pattern& pattern,
                                            std::span<const size_t> indexOrder) {
        if (scalarTypeInfo(destination.type()).category == ScalarCategory::Complex ||
            !detail::isContiguous(destination.layout(), indexOrder))
            return false;
        constexpr bool lookupPattern =
            std::is_same_v<Pattern, Component::ChoicePattern> ||
            std::is_same_v<Pattern, Component::UniformIntegerPattern> ||
            std::is_same_v<Pattern, Component::AbsoluteUniformIntegerPattern> ||
            std::is_same_v<Pattern, Component::UniformRealPattern>;
        if constexpr (lookupPattern) {
            const std::optional<bool> generated =
                visitScalarType(destination.type(), [&]<typename Tag>() -> std::optional<bool> {
                    if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex)
                        return false;
                    else
                        return generateContiguousLookupType<Tag>(destination, recipe, bound,
                                                                 pattern, indexOrder);
                });
            if (generated) return *generated;
        } else if (!isUnmodifiedComponent<Pattern>(bound.component)) {
            return false;
        }
        return generateContiguousGenericValues(destination, recipe, bound, pattern);
    }

    template <typename Pattern>
    static bool generateCommonRawType(Tensor destination, const GenerationRecipe& recipe,
                                      const GenerationRecipe::BoundComponent& bound,
                                      const Pattern& pattern, std::span<const size_t> indexOrder) {
        const auto& info = scalarTypeInfo(destination.type());
        if (usesCoordinates<Pattern>(bound.component) || info.category == ScalarCategory::Complex ||
            !detail::isContiguous(destination.layout(), indexOrder))
            return false;

        const ScalarType type = destination.type();
        const uint64_t seed = recipe.seed_;
        const uint64_t domain = randomDomain(bound);
        const auto values = prepareValues(pattern, type);
        // Raw values are storage bits, so the unsigned type of the same storage width can write
        // them for every destination type.
        const auto generate = [&]<ScalarType StorageWidthType>() {
            using Tag = ScalarTag<StorageWidthType>;
            return generateContiguousEncodedValues<Tag>(
                destination, indexOrder, [&](size_t logicalIndex) {
                    return rawStorageValue<Tag>(rawGenerationValueKnown<false>(
                        pattern, seed, domain, {}, destination.shape(), logicalIndex, type,
                        &values));
                });
        };
        switch (info.storageBits) {
            case 8:
                return generate.template operator()<ScalarType::UInt8>();
            case 16:
                return generate.template operator()<ScalarType::UInt16>();
            case 32:
                return generate.template operator()<ScalarType::UInt32>();
            case 64:
                return generate.template operator()<ScalarType::UInt64>();
            default:
                return info.storageBits < 8 && generate.template operator()<ScalarType::Int4>();
        }
    }

    static void generateNonComplex(Tensor destination, const GenerationRecipe& recipe,
                                   const GenerationRecipe::BoundComponent& bound,
                                   std::span<const size_t> indexOrder) {
        const auto storage = destination.rawEncodedBackingStorage();
        std::visit(
            [&](const auto& pattern) {
                using Pattern = std::remove_cvref_t<decltype(pattern)>;
                const auto values = prepareValues(pattern, destination.type());
                if constexpr (isRawPattern<Pattern>) {
                    const RawWriter write = rawWriter(destination.type());
                    if constexpr (std::is_same_v<Pattern, Component::RawConstantPattern>) {
                        if (fillContiguous(
                                destination, indexOrder,
                                [&](std::span<std::byte> destinationStorage, ptrdiff_t offset) {
                                    write(destinationStorage, offset, pattern.parameters.bits);
                                }))
                            return;
                    }
                    if constexpr (!patternUsesCoordinates<Pattern>) {
                        if (generateCommonRawType(destination, recipe, bound, pattern, indexOrder))
                            return;
                    }
                    forEachGenerationElement(
                        destination, indexOrder, usesCoordinates<Pattern>(bound.component),
                        [&](std::span<const size_t> indices, size_t logicalIndex,
                            ptrdiff_t offset) {
                            write(storage, offset,
                                  rawGenerationValueKnown<false>(pattern, recipe.seed_,
                                                                 randomDomain(bound), indices,
                                                                 destination.shape(), logicalIndex,
                                                                 destination.type(), &values));
                        });
                } else {
                    const NumericalWriter write = numericalWriter(destination.type());
                    if constexpr (isConstantPattern<Pattern>) {
                        if (!usesCoordinates<Pattern>(bound.component) &&
                            fillContiguous(
                                destination, indexOrder,
                                [&](std::span<std::byte> destinationStorage, ptrdiff_t offset) {
                                    write(destinationStorage, offset,
                                          generationValueKnown<false>(
                                              bound.component, pattern, recipe.seed_,
                                              randomDomain(bound), {}, destination.shape(), 0,
                                              destination.type(), &values));
                                }))
                            return;
                    }
                    // Contiguous typed generation accepts only coordinate-free values. For
                    // constants, the fill above covers every layout that path would accept.
                    if constexpr (!isConstantPattern<Pattern> && !patternUsesCoordinates<Pattern>) {
                        if (generateCommonNumericalType(destination, recipe, bound, pattern,
                                                        indexOrder))
                            return;
                    }
                    if constexpr (std::is_same_v<Pattern, Component::SerialIndexPattern> ||
                                  std::is_same_v<Pattern, Component::SerialDimensionPattern> ||
                                  std::is_same_v<Pattern, Component::AffineIndexRemainderPattern>) {
                        if (generateIntegralIndices(destination, indexOrder, bound.component, 0,
                                                    operationStoreOptions(destination.type())))
                            return;
                    }
                    forEachGenerationElement(
                        destination, indexOrder, usesCoordinates<Pattern>(bound.component),
                        [&](std::span<const size_t> indices, size_t logicalIndex,
                            ptrdiff_t offset) {
                            write(storage, offset,
                                  generationValueKnown<false>(
                                      bound.component, pattern, recipe.seed_, randomDomain(bound),
                                      indices, destination.shape(), logicalIndex,
                                      destination.type(), &values));
                        });
                }
            },
            bound.component.pattern_);
    }

    struct PreparedComplexGenerator {
        PreparedNumericalGenerator real;
        std::optional<PreparedNumericalGenerator> imaginary;
        bool replicated;

        std::complex<double> operator()(std::span<const size_t> indices, const Shape& shape,
                                        size_t logicalIndex) const {
            const double value = real(indices, shape, logicalIndex);
            if (imaginary) return {value, (*imaginary)(indices, shape, logicalIndex)};
            return {value, replicated ? value : 0.0};
        }
    };

    static PreparedComplexGenerator prepareComplexGenerator(const GenerationRecipe& recipe,
                                                            ScalarType type) {
        PreparedComplexGenerator result{
            .real = prepareNumericalComponent(realComponent(recipe), recipe, type),
            .imaginary = {},
            .replicated =
                std::holds_alternative<GenerationRecipe::ReplicatedPolicy>(recipe.complexPolicy_),
        };
        if (const auto* cartesian =
                std::get_if<GenerationRecipe::CartesianPolicy>(&recipe.complexPolicy_))
            result.imaginary = prepareNumericalComponent(cartesian->imaginary, recipe, type);
        return result;
    }

    template <typename Generator>
    static void generateConvertedValues(Tensor destination, std::span<const size_t> order,
                                        const ScalarConversionOptions& options,
                                        auto usesCoordinates, auto isConstant,
                                        const Generator& generator) {
        const auto storage = destination.rawEncodedBackingStorage();
        const Shape& shape = destination.shape();
        using Value = decltype(generator({}, shape, 0));
        visitScalarType(destination.type(), [&]<typename Tag>() {
            if constexpr (isComplexScalar<Value> ==
                          (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex)) {
                if (isConstant && fillContiguous(destination, order,
                                                 [&](std::span<std::byte> bytes, ptrdiff_t offset) {
                                                     preparedEncodeScalarKnown<Tag>(
                                                         bytes, offset, generator({}, shape, 0),
                                                         options);
                                                 }))
                    return;
                if (!usesCoordinates && detail::isContiguous(destination.layout(), order) &&
                    generateContiguousEncodedValues<Tag>(destination, order, [&](size_t index) {
                        return encodeCheckedScalarCode<Tag>(generator({}, shape, index), options);
                    }))
                    return;
                forEachGenerationElement(
                    destination, order, usesCoordinates,
                    [&](std::span<const size_t> indices, size_t index, ptrdiff_t offset) {
                        preparedEncodeScalarKnown<Tag>(storage, offset,
                                                       generator(indices, shape, index), options);
                    });
            }
        });
    }

    static bool generateIntegralIndices(Tensor destination, std::span<const size_t> order,
                                        const Component& component, size_t sampleOffset,
                                        const ScalarConversionOptions& options) {
        return withIntegralIndexGenerator(
            component, sampleOffset, [&](auto usesCoordinates, const auto& generator) {
                generateConvertedValues(destination, order, options, usesCoordinates,
                                        std::false_type{}, generator);
            });
    }

    static void validateComponent(const Component& component, const Shape& shape, ScalarType type) {
        std::vector<size_t> coordinates(shape.rank(), 0);
        if (component.isRaw()) {
            (void)rawGenerationValue(component, 0, 0, coordinates, shape, 0, type);
            return;
        }
        (void)generationValue(component, 0, 0, coordinates, shape, 0, type);
        std::visit(
            [&](const auto& pattern) {
                using Pattern = std::remove_cvref_t<decltype(pattern)>;
                if constexpr (std::is_same_v<Pattern, Component::AffineIndexRemainderPattern>) {
                    for (bool positive : {false, true}) {
                        for (size_t axis = 0; axis < shape.rank(); ++axis) {
                            if (shape.dimensions()[axis] - 1 >
                                static_cast<size_t>(std::numeric_limits<int64_t>::max()))
                                throw std::runtime_error("Affine-index coordinate exceeds Int64.");
                            coordinates[axis] =
                                (pattern.parameters.dimensionCoefficients[axis] > 0) == positive
                                    ? shape.dimensions()[axis] - 1
                                    : 0;
                        }
                        (void)baseGenerationValueKnown(pattern, 0, 0, coordinates, shape, 0, type);
                    }
                }
            },
            component.pattern_);
    }

    static Permutation validateRecipe(const GenerationRecipe& recipe, const Shape& shape,
                                      ScalarType type) {
        auto order = recipe.indexOrder(shape.rank());
        if (shape.elementCount() == 0) return order;
        if (recipe.indexOffset_ > std::numeric_limits<size_t>::max() - (shape.elementCount() - 1))
            throw std::runtime_error("Generation sample index offset overflows size_t.");
        std::visit(
            [&](const auto& policy) {
                using Policy = std::remove_cvref_t<decltype(policy)>;
                if constexpr (std::is_same_v<Policy, GenerationRecipe::ReplicatedPolicy>)
                    validateComponent(policy.value.component, shape, type);
                else {
                    validateComponent(policy.real.component, shape, type);
                    if constexpr (std::is_same_v<Policy, GenerationRecipe::CartesianPolicy>)
                        validateComponent(policy.imaginary.component, shape, type);
                }
            },
            recipe.complexPolicy_);
        return order;
    }

    static void generateTensor(Tensor destination, const GenerationRecipe& recipe,
                               const ScalarConversionOptions* selectedOptions = nullptr) {
        const auto indexOrder = validateRecipe(recipe, destination.shape(), destination.type());
        if (destination.elementCount() == 0) return;
        const auto order = indexOrder.entries();
        const auto& bound = realComponent(recipe);
        const auto options =
            selectedOptions ? *selectedOptions : operationStoreOptions(destination.type());
        if (scalarTypeInfo(destination.type()).category == ScalarCategory::Complex) {
            const auto generator = prepareComplexGenerator(recipe, destination.type());
            generateConvertedValues(
                destination, order, options,
                generator.real.usesCoordinates ||
                    (generator.imaginary && generator.imaginary->usesCoordinates),
                generator.real.isConstant &&
                    (!generator.imaginary || generator.imaginary->isConstant),
                generator);
            return;
        }
        if (!selectedOptions && recipe.indexOffset() == 0) {
            generateNonComplex(destination, recipe, bound, order);
            return;
        }
        if (generateIntegralIndices(destination, order, bound.component, recipe.indexOffset(),
                                    options))
            return;
        if (bound.component.isRaw()) {
            const auto generator = prepareRawComponent(bound, recipe, destination.type());
            const auto writer = rawWriter(destination.type());
            forEachGenerationElement(
                destination, order, generator.usesCoordinates,
                [&](std::span<const size_t> indices, size_t index, ptrdiff_t offset) {
                    writer(destination.rawEncodedBackingStorage(), offset,
                           generator(indices, destination.shape(), index));
                });
        } else {
            const auto generator = prepareNumericalComponent(bound, recipe, destination.type());
            generateConvertedValues(destination, order, options, generator.usesCoordinates,
                                    generator.isConstant, generator);
        }
    }
};

bool isRawGenerationComponent(const GenerationRecipe::Component& component) {
    return GenerationRecipeAccess::isRawComponent(component);
}

PreparedNumericalGenerator prepareNumericalGenerator(const GenerationRecipe& recipe,
                                                     ScalarType destinationType,
                                                     const Shape& shape) {
    GenerationRecipeAccess::validateRecipe(recipe, shape, destinationType);
    return GenerationRecipeAccess::prepareNumericalComponent(
        GenerationRecipeAccess::realComponent(recipe), recipe, destinationType);
}

PreparedRawGenerator prepareRawGenerator(const GenerationRecipe& recipe, ScalarType destinationType,
                                         const Shape& shape) {
    GenerationRecipeAccess::validateRecipe(recipe, shape, destinationType);
    return GenerationRecipeAccess::prepareRawComponent(
        GenerationRecipeAccess::realComponent(recipe), recipe, destinationType);
}

void generateElement(Tensor destination, const GenerationRecipe& recipe,
                     std::span<const size_t> indices, size_t logicalIndex) {
    GenerationRecipeAccess::generateElement(destination, recipe, indices, logicalIndex);
}

void generateTensor(Tensor destination, const GenerationRecipe& recipe) {
    GenerationRecipeAccess::generateTensor(std::move(destination), recipe);
}
void generateTensor(Tensor destination, const GenerationRecipe& recipe,
                    const ScalarConversionOptions& options) {
    GenerationRecipeAccess::generateTensor(std::move(destination), recipe, &options);
}
void generateElement(Tensor destination, const GenerationRecipe& recipe,
                     std::span<const size_t> indices, size_t logicalIndex,
                     const ScalarConversionOptions& options) {
    GenerationRecipeAccess::generateElement(destination, recipe, indices, logicalIndex, &options);
}
}  // namespace roc::hostnumerics::detail
