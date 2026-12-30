// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
namespace detail {
struct GenerationRecipeAccess;
}  // namespace detail

struct UniformIntegerGenerationParameters {
    // Inclusive int bounds.
    int lower;
    int upper;
};

struct UniformRealGenerationParameters {
    // Bounds in generated numerical units. Rounding in double can produce
    // an endpoint, for example when the bounds are consecutive doubles.
    double lower;
    double upper;
};

struct NormalGenerationParameters {
    // Mean and standard deviation are in generated numerical units. Sampling
    // uses one Box-Muller output per logical index.
    double mean;
    double standardDeviation;
};

struct AffineIndexRemainderGenerationParameters {
    // Computes
    // (offset + sum(dimensionCoefficients[d] * index[d])) % positiveDivisor
    // with signed Int64 arithmetic. One coefficient is required per tensor
    // dimension. The C++ remainder sign follows the dividend.
    std::vector<int64_t> dimensionCoefficients;
    int64_t offset = 0;
    int64_t positiveDivisor;
};

struct RandomEncodedExponentGenerationParameters {
    // Bounds are unbiased binary exponents and are inclusive.
    int lowerUnbiasedExponent;
    int upperUnbiasedExponent;

    // No value selects the destination's real component encoding.
    std::optional<ScalarType> sourceType;
};

struct GenerationAffineValueParameters {
    // When requested, the generated numerical value becomes value * scale + offset.
    double scale = 1.0;
    double offset = 0.0;
};

struct AlternatingSignGenerationParameters {
    // Coordinate parity is the XOR of these dimensions. Repeated dimensions
    // cancel in pairs. false negates even parity; true negates odd parity.
    std::vector<size_t> dimensions;
    bool negativeWhenOdd;
};

// A component starts with a scalar source and applies transforms in call order.
// Each transform returns a new component. Sampling and conversion to the
// destination type happen only when generating a tensor or one of its elements.
//
// For six elements, before destination scalar conversion:
//   logical index i: [0, 1, 2, 3, 4, 5]
//   remainder of (2 * i + 1) divided by 5: [1, 3, 0, 2, 4, 1]
//   absolute value of (i - 2): [2, 1, 0, 1, 2, 3]
// See GenerationRecipe.ValueSemanticsAndExamples for the C++ recipes.
class GenerationRecipe {
   public:
    // Keep integer literals exact, including mixed lists of signed, unsigned
    // and floating-point candidates. Arithmetic transforms compute in double.
    struct Value {
        Value(std::signed_integral auto value) : number(static_cast<int64_t>(value)) {}
        Value(std::unsigned_integral auto value) : number(static_cast<uint64_t>(value)) {}
        Value(double value) : number(value) {}

        [[nodiscard]] double asDouble() const {
            return std::visit([](auto value) { return static_cast<double>(value); }, number);
        }

        std::variant<int64_t, uint64_t, double> number;
    };

    class Component {
       public:
        // Angles are in radians.
        [[nodiscard]] Component abs() const;
        [[nodiscard]] Component sin() const;
        [[nodiscard]] Component cos() const;
        [[nodiscard]] Component exp2() const;
        [[nodiscard]] Component affine(GenerationAffineValueParameters parameters) const;
        [[nodiscard]] Component withAlternatingSign(
            AlternatingSignGenerationParameters parameters) const;

        // Keep the value where the two coordinates agree and use zero elsewhere.
        // For example, masking a constant 1 along axes 0 and 1 gives an identity
        // matrix on every slice of the other axes.
        [[nodiscard]] Component onDiagonal(size_t firstAxis, size_t secondAxis) const;

       private:
        struct SerialIndex {};
        struct SerialDimension {
            size_t dimension;
        };
        struct BinomialHalf {
            uint32_t trials;
        };
        using TypeConstant = Value (*)(ScalarType);
        struct UniformTypeRange {};
        struct UniformFiniteEncodedValue {};
        struct RandomRawBits {};
        using RawSource = std::variant<uint64_t, UniformIntegerGenerationParameters,
                                       UniformFiniteEncodedValue, RandomRawBits, SerialDimension>;
        using Source =
            std::variant<Value, std::vector<Value>, UniformIntegerGenerationParameters,
                         UniformRealGenerationParameters, NormalGenerationParameters, BinomialHalf,
                         SerialIndex, SerialDimension, AffineIndexRemainderGenerationParameters,
                         TypeConstant, UniformTypeRange, RandomEncodedExponentGenerationParameters,
                         RawSource>;

        using Unary = double (*)(double);
        struct Diagonal {
            size_t firstAxis;
            size_t secondAxis;
        };
        using Transform = std::variant<Unary, GenerationAffineValueParameters,
                                       AlternatingSignGenerationParameters, Diagonal>;

        explicit Component(Source source);
        [[nodiscard]] Component append(Transform transform) const;
        [[nodiscard]] bool isRaw() const noexcept;

        Source source_;
        std::vector<Transform> transforms_;

        friend class GenerationRecipe;
        friend struct detail::GenerationRecipeAccess;
    };

    [[nodiscard]] static Component constant(Value value);
    // Each sampling index selects a candidate using the seed and a counter.
    // Repeated entries give that value more weight. Supply at least one value.
    [[nodiscard]] static Component choice(std::vector<Value> values);
    [[nodiscard]] static Component uniformInteger(UniformIntegerGenerationParameters parameters);
    [[nodiscard]] static Component uniformReal(UniformRealGenerationParameters parameters);
    [[nodiscard]] static Component normal(NormalGenerationParameters parameters);
    // Count successes in up to 64 independent fair trials.
    [[nodiscard]] static Component binomialHalf(uint32_t trials);

    // serialIndex returns the sampling index. serialDimension returns one coordinate.
    // Both and the signed affine remainder retain their full integer width.
    [[nodiscard]] static Component serialIndex();
    [[nodiscard]] static Component serialDimension(size_t dimension);
    [[nodiscard]] static Component affineIndexRemainder(
        AffineIndexRemainderGenerationParameters parameters);

    // Type-derived factories use the destination's real component type.
    // Generation rejects requests for unsupported special values or denormals.
    [[nodiscard]] static Component typeMaximum();
    [[nodiscard]] static Component typeLowest();
    [[nodiscard]] static Component typeDenormalMinimum();
    [[nodiscard]] static Component typeDenormalMaximum();
    [[nodiscard]] static Component typeNaN();
    [[nodiscard]] static Component typeInfinity();
    [[nodiscard]] static Component typeNegativeInfinity();
    [[nodiscard]] static Component uniformTypeRange();
    [[nodiscard]] static Component randomEncodedExponent(
        RandomEncodedExponentGenerationParameters parameters);

    // Raw factories write encoded storage bits and support only real
    // destinations with at most 64 storage bits.
    [[nodiscard]] static Component rawConstant(uint64_t bits);
    [[nodiscard]] static Component uniformRawInteger(UniformIntegerGenerationParameters parameters);
    [[nodiscard]] static Component uniformFiniteEncodedValue();
    [[nodiscard]] static Component randomRawBits();
    [[nodiscard]] static Component rawSerialDimension(size_t dimension);

    // For a complex destination, realOnly writes zero to the imaginary
    // component. For a non-complex destination, it evaluates component.
    [[nodiscard]] static GenerationRecipe realOnly(Component component, uint64_t seed);

    // For a complex destination, replicated evaluates one component once and
    // writes the same value to both components. Raw components are rejected.
    [[nodiscard]] static GenerationRecipe replicated(Component component, uint64_t seed);

    // For a complex destination, cartesian evaluates real and imaginary in
    // distinct random domains. For a non-complex destination, it evaluates
    // only real. Raw components are rejected.
    [[nodiscard]] static GenerationRecipe cartesian(Component real, Component imaginary,
                                                    uint64_t seed);

    // Raw recipes write storage codes directly without numerical conversion.
    [[nodiscard]] bool isRaw() const noexcept;
    [[nodiscard]] uint64_t seed() const noexcept;
    // Added to the sampling index without changing coordinates or storage
    // offsets; zero unless set by withIndexOffset.
    [[nodiscard]] size_t indexOffset() const noexcept;
    [[nodiscard]] GenerationRecipe withIndexOffset(size_t offset) const;

    [[nodiscard]] GenerationRecipe withSeed(uint64_t seed) const;

   private:
    struct ZeroImaginary {};
    struct ReplicateReal {};
    using Imaginary = std::variant<ZeroImaginary, ReplicateReal, Component>;

    GenerationRecipe(Component real, Imaginary imaginary, uint64_t seed);

    Component real_;
    Imaginary imaginary_;
    uint64_t seed_;
    size_t indexOffset_ = 0;

    friend struct detail::GenerationRecipeAccess;
};

// C++20 constrained callable overload. Generator may accept
// (std::span<const size_t> indices) or
// (std::span<const size_t> indices, size_t linearIndex). If both signatures
// are available, the two-argument signature is used. linearIndex traverses
// with the last tensor dimension fastest. The return value is stored with
// Tensor::storeFrom and options.
template <typename Generator>
    requires(std::is_invocable_v<Generator&, std::span<const size_t>, size_t> ||
             std::is_invocable_v<Generator&, std::span<const size_t>>)
void generate(Tensor destination, Generator&& generator, const ScalarConversionOptions& options) {
    destination.shape().forEachCoordinateLastDimensionFastest(
        IndexRange::all(destination.shape().elementCount()),
        [&](size_t linearIndex, std::span<const size_t> indices) {
            if constexpr (std::is_invocable_v<Generator&, std::span<const size_t>, size_t>)
                destination.storeFrom(indices, generator(indices, linearIndex), options);
            else
                destination.storeFrom(indices, generator(indices), options);
        });
}

// The order numbers coordinates for sampling and for generateAt. It must
// cover the full rank, even for empty tensors. Overlapping destinations are
// always written with the last dimension fastest.
void generate(Tensor destination, const GenerationRecipe& recipe, const Permutation& order,
              std::optional<ScalarConversionOptions> options = std::nullopt);
Tensor generate(ScalarType type, Layout layout, const GenerationRecipe& recipe,
                const Permutation& order,
                std::optional<ScalarConversionOptions> options = std::nullopt);
Tensor generate(ScalarType type, Shape shape, const GenerationRecipe& recipe,
                const Permutation& order,
                std::optional<ScalarConversionOptions> options = std::nullopt);
void generateAt(Tensor destination, size_t logicalIndex, const GenerationRecipe& recipe,
                const Permutation& order,
                std::optional<ScalarConversionOptions> options = std::nullopt);
}  // namespace roc::hostnumerics
