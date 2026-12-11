// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <roc/hostnumerics/generation.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace {
using namespace roc::hostnumerics;
using roc::hostnumerics::test::require;
using roc::hostnumerics::test::requireThrows;

bool hasEqualStorage(const Tensor& first, const Tensor& second) {
    return first.type() == second.type() && first.layout() == second.layout() &&
           first.rawEncodedBackingStorage().size() == second.rawEncodedBackingStorage().size() &&
           std::equal(first.rawEncodedBackingStorage().begin(),
                      first.rawEncodedBackingStorage().end(),
                      second.rawEncodedBackingStorage().begin());
}

void requireEqualStorage(const Tensor& first, const Tensor& second, const std::string& message) {
    require(hasEqualStorage(first, second), message);
}

void testValueSemanticsAndExamples() {
    static_assert(std::is_copy_constructible_v<GenerationRecipe>);
    static_assert(std::is_copy_assignable_v<GenerationRecipe>);
    static_assert(std::is_move_constructible_v<GenerationRecipe>);
    static_assert(std::is_move_assignable_v<GenerationRecipe>);
    static_assert(std::is_copy_constructible_v<GenerationRecipe::Component>);
    static_assert(std::is_copy_assignable_v<GenerationRecipe::Component>);

    const GenerationRecipe::Component constant = GenerationRecipe::constant({.value = 2.0});
    const GenerationRecipe::Component mapped =
        constant.withAffineValueMapping({.scale = 3.0, .offset = 1.0});
    const Tensor constantValues =
        generate(ScalarType::Float64, Shape{6},
                 GenerationRecipe::realOnly(constant, 0, LastDimensionFastest{}));
    const Tensor mappedValues =
        generate(ScalarType::Float64, Shape{6},
                 GenerationRecipe::realOnly(mapped, 0, LastDimensionFastest{}));
    for (size_t index = 0; index < 6; ++index) {
        require(constantValues.loadAs<double>({index}, truncateAndWrap) == 2.0,
                "A component modifier changed the source component.");
        require(mappedValues.loadAs<double>({index}, truncateAndWrap) == 7.0,
                "Affine value mapping produced an incorrect value.");
    }

    const Tensor serial = generate(
        ScalarType::Int32, Shape{6},
        GenerationRecipe::realOnly(GenerationRecipe::serialIndex(), 0, LastDimensionFastest{}));
    for (size_t index = 0; index < 6; ++index)
        require(serial.loadAs<int32_t>({index}, truncateAndWrap) == static_cast<int32_t>(index),
                "Serial-index generation did not produce [0, 1, 2, 3, 4, 5].");

    const Tensor affine =
        generate(ScalarType::Int32, Shape{6},
                 GenerationRecipe::realOnly(
                     GenerationRecipe::affineIndexRemainder(
                         {.dimensionCoefficients = {2}, .offset = 1, .positiveDivisor = 5}),
                     0, LastDimensionFastest{}));
    constexpr std::array<int32_t, 6> expected{1, 3, 0, 2, 4, 1};
    for (size_t index = 0; index < expected.size(); ++index)
        require(affine.loadAs<int32_t>({index}, truncateAndWrap) == expected[index],
                "Affine-index remainder generation produced an incorrect six-element sample.");

    const Tensor diagonal = generate(
        ScalarType::Int32, Shape{2, 3},
        GenerationRecipe::realOnly(GenerationRecipe::serialDimension({.dimension = 0})
                                       .withAffineValueMapping({.scale = 1.0, .offset = 1.0})
                                       .withZeroOutsideMainDiagonal(),
                                   0, LastDimensionFastest{}));
    constexpr std::array<int32_t, 6> expectedDiagonal{1, 0, 0, 0, 2, 0};
    for (size_t index = 0; index < expectedDiagonal.size(); ++index)
        require(diagonal.loadAs<int32_t>({index / 3, index % 3}, truncateAndWrap) ==
                    expectedDiagonal[index],
                "Main-diagonal generation modifier produced an incorrect value.");

    constexpr uint64_t rawBits = 0xfedcba9876543210ULL;
    const Tensor rawTyped =
        generate(ScalarType::UInt64, Shape{2},
                 GenerationRecipe::realOnly(GenerationRecipe::rawConstant({.bits = rawBits}), 0,
                                            LastDimensionFastest{}));
    for (size_t index = 0; index < 2; ++index)
        require(rawTyped.loadAs<uint64_t>({index}, truncateAndWrap) == rawBits,
                "Typed raw-constant generation changed the requested bits.");

    const GenerationRecipe finiteEncodedRecipe = GenerationRecipe::realOnly(
        GenerationRecipe::uniformFiniteEncodedValue(), 91, LastDimensionFastest{});
    const Tensor finiteEncoded = generate(ScalarType::Float8E5M2, Shape{1024}, finiteEncodedRecipe);
    const Tensor finiteEncodedRepeat =
        generate(ScalarType::Float8E5M2, Shape{1024}, finiteEncodedRecipe);
    Tensor finiteEncodedElementwise(ScalarType::Float8E5M2, Shape{1024});
    for (size_t index = 0; index < finiteEncodedElementwise.elementCount(); ++index)
        generateAt(finiteEncodedElementwise, index, finiteEncodedRecipe);
    requireEqualStorage(finiteEncoded, finiteEncodedRepeat,
                        "Uniform finite encoded generation was not deterministic.");
    requireEqualStorage(finiteEncoded, finiteEncodedElementwise,
                        "Bulk uniform finite encoded generation changed the encoded sequence.");
    for (size_t index = 0; index < finiteEncoded.elementCount(); ++index)
        require(std::isfinite(finiteEncoded.loadAs<double>({index}, truncateAndWrap)),
                "Uniform finite encoded generation produced a non-finite value.");

    const Tensor e8ZeroExponents = generate(
        ScalarType::E8M0Zero, Shape{64},
        GenerationRecipe::realOnly(GenerationRecipe::randomEncodedExponent(
                                       {.lowerUnbiasedExponent = -3, .upperUnbiasedExponent = 3}),
                                   19, LastDimensionFastest{}));
    for (size_t index = 0; index < e8ZeroExponents.elementCount(); ++index) {
        const float value = e8ZeroExponents.loadAs<float>({index}, truncateAndWrap);
        require(std::isfinite(value) && value >= 0.125f && value <= 8.0f,
                "E8M0Zero random-exponent generation produced an invalid scale.");
    }
}

void testUnsignedFloatingPointRecipes() {
    const std::array recipes{
        GenerationRecipe::realOnly(GenerationRecipe::choice({.values = {1.0, 2.0, 4.0}}), 19,
                                   LastDimensionFastest{}),
        GenerationRecipe::realOnly(GenerationRecipe::uniformInteger({.lower = 1, .upper = 4}), 19,
                                   LastDimensionFastest{}),
        GenerationRecipe::realOnly(GenerationRecipe::uniformReal({.lower = 1.0, .upper = 4.0}), 19,
                                   LastDimensionFastest{}),
    };
    for (ScalarType type :
         {ScalarType::E4M3, ScalarType::E5M3, ScalarType::E8M0, ScalarType::E8M0Zero}) {
        for (const auto& recipe : recipes) {
            const Tensor bulk = generate(type, Shape{16'384}, recipe);
            Tensor elementwise(type, bulk.shape());
            for (size_t index = 0; index < bulk.elementCount(); ++index) {
                generateAt(elementwise, index, recipe);
                const double value = bulk.loadAs<double>({index}, truncateAndWrap);
                require(value >= 1.0 && value <= 4.0,
                        "Unsigned floating-point generation left the requested range.");
            }
            requireEqualStorage(bulk, elementwise,
                                "Unsigned floating-point bulk and elementwise generation differ.");
        }
    }

    const auto alternating = GenerationRecipe::realOnly(
        GenerationRecipe::uniformInteger({.lower = 2, .upper = 2})
            .withAlternatingSign({.dimensions = {0}, .negativeWhenOdd = true}),
        0, LastDimensionFastest{});
    for (ScalarType type : {ScalarType::E4M3, ScalarType::E5M3, ScalarType::E8M0}) {
        requireThrows<std::runtime_error>([&] { (void)generate(type, Shape{2}, alternating); },
                                          "Unsigned floating-point generation accepted negatives.");
    }
    // E8M0Zero preserves its exponent-extraction conversion, which discards the input sign.
    const Tensor exponentOnly = generate(ScalarType::E8M0Zero, Shape{2}, alternating);
    require(exponentOnly.loadAs<double>({0}, truncateAndWrap) == 2.0 &&
                exponentOnly.loadAs<double>({1}, truncateAndWrap) == 2.0,
            "E8M0Zero generation changed its exponent-extraction conversion.");
}

void testSeedAndComplexPolicies() {
    constexpr uint64_t seed = 37;
    constexpr UniformIntegerGenerationParameters parameters{.lower = -100, .upper = 100};
    const GenerationRecipe::Component component = GenerationRecipe::uniformInteger(parameters);

    const GenerationRecipe realOnly =
        GenerationRecipe::realOnly(component, seed, LastDimensionFastest{});
    const GenerationRecipe replicated =
        GenerationRecipe::replicated(component, seed, LastDimensionFastest{});
    const GenerationRecipe cartesian =
        GenerationRecipe::cartesian(component, component, seed, LastDimensionFastest{});

    const Tensor realOnlyValues = generate(ScalarType::ComplexFloat64, Shape{16}, realOnly);
    const Tensor replicatedValues = generate(ScalarType::ComplexFloat64, Shape{16}, replicated);
    const Tensor cartesianValues = generate(ScalarType::ComplexFloat64, Shape{16}, cartesian);
    const Tensor cartesianRepeat = generate(ScalarType::ComplexFloat64, Shape{16}, cartesian);
    requireEqualStorage(cartesianValues, cartesianRepeat,
                        "Equal typed recipes and seeds produced different storage.");

    constexpr std::array<int, 16> expectedReal{63, -65, 68,  30, 88, -25, 23, 61,
                                               31, -99, -88, 35, 61, -78, 52, -100};
    constexpr std::array<int, 16> expectedImaginary{75,  23, -79, -13, 8,   99,  -9,  44,
                                                    -15, -1, -10, 64,  -42, -37, -96, -24};

    bool cartesianComponentsDiffer = false;
    for (size_t index = 0; index < 16; ++index) {
        const std::complex<double> realOnlyValue =
            realOnlyValues.loadAs<std::complex<double>>({index}, truncateAndWrap);
        const std::complex<double> replicatedValue =
            replicatedValues.loadAs<std::complex<double>>({index}, truncateAndWrap);
        const std::complex<double> cartesianValue =
            cartesianValues.loadAs<std::complex<double>>({index}, truncateAndWrap);

        require(realOnlyValue == std::complex<double>(expectedReal[index], 0.0),
                "Real-only generation did not zero the imaginary component.");
        require(replicatedValue == std::complex<double>(expectedReal[index], expectedReal[index]),
                "Replicated generation did not use one value for both components.");
        require(
            cartesianValue == std::complex<double>(expectedReal[index], expectedImaginary[index]),
            "Cartesian generation did not use the versioned component domains.");
        cartesianComponentsDiffer |= cartesianValue.real() != cartesianValue.imag();
    }
    require(cartesianComponentsDiffer,
            "Cartesian component domains produced identical values for the complete sample.");

    const GenerationRecipe differentSeed = realOnly.withSeed(seed + 1);
    const Tensor differentSeedValues = generate(ScalarType::Int32, Shape{16}, differentSeed);
    require(!hasEqualStorage(realOnlyValues, differentSeedValues),
            "Different caller-provided seeds produced identical storage.");
    require(differentSeed.seed() == seed + 1 && realOnly.seed() == seed,
            "Generation recipe seed modifier changed the source recipe.");

    const Tensor realDestination = generate(ScalarType::Int32, Shape{16}, cartesian);
    for (size_t index = 0; index < 16; ++index) {
        require(realDestination.loadAs<int32_t>({index}, truncateAndWrap) == expectedReal[index],
                "Cartesian generation used the imaginary recipe for a real destination.");
    }
}

void testValidationFailures() {
    requireThrows<std::runtime_error>([] { (void)GenerationRecipe::choice({}); },
                                      "An empty candidate set was accepted.");
    requireThrows<std::runtime_error>(
        [] { (void)GenerationRecipe::uniformInteger({.lower = 2, .upper = 1}); },
        "A reversed integer interval was accepted.");
    requireThrows<std::runtime_error>(
        [] { (void)GenerationRecipe::uniformReal({.lower = 2.0, .upper = 1.0}); },
        "A reversed real interval was accepted.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::uniformReal(
                {.lower = std::numeric_limits<double>::quiet_NaN(), .upper = 1.0});
        },
        "A NaN real interval bound was accepted.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::normal(
                {.mean = 0.0, .standardDeviation = std::numeric_limits<double>::quiet_NaN()});
        },
        "A NaN normal standard deviation was accepted.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::normal(
                {.mean = std::numeric_limits<double>::infinity(), .standardDeviation = 1.0});
        },
        "A non-finite normal mean was accepted.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::affineIndexRemainder(
                {.dimensionCoefficients = {1}, .positiveDivisor = 0});
        },
        "A nonpositive affine-index divisor was accepted.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::randomEncodedExponent({.lowerUnbiasedExponent = -2,
                                                           .upperUnbiasedExponent = 2,
                                                           .sourceType = ScalarType::Int32});
        },
        "An encoded-exponent source without an exponent field was accepted.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::replicated(GenerationRecipe::rawConstant({.bits = 1}), 0,
                                               LastDimensionFastest{});
        },
        "A raw replicated component was accepted.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::rawConstant({.bits = 1}).withAffineValueMapping({.scale = 2.0});
        },
        "A numerical modifier was accepted for a raw component.");
    requireThrows<std::runtime_error>(
        [] {
            (void)GenerationRecipe::constant({.value = 1.0})
                .withAlternatingSign({.negativeWhenOdd = false});
        },
        "An empty alternating-sign dimension list was accepted.");

    const GenerationRecipe invalidDimension = GenerationRecipe::realOnly(
        GenerationRecipe::serialDimension({.dimension = 1}), 0, LastDimensionFastest{});
    requireThrows<std::runtime_error>(
        [&] {
            Tensor destination(ScalarType::Float32, Shape{4});
            generate(destination, invalidDimension);
        },
        "A generation dimension outside the tensor rank was accepted.");

    const GenerationRecipe invalidCoefficientCount =
        GenerationRecipe::realOnly(GenerationRecipe::affineIndexRemainder(
                                       {.dimensionCoefficients = {1}, .positiveDivisor = 3}),
                                   0, LastDimensionFastest{});
    requireThrows<std::runtime_error>(
        [&] {
            Tensor destination(ScalarType::Float32, Shape{2, 2});
            generate(destination, invalidCoefficientCount);
        },
        "An affine coefficient count different from the tensor rank was accepted.");

    requireThrows<std::runtime_error>(
        [] {
            Tensor destination(ScalarType::Float32, Shape{4});
            generateAt(
                destination, 4,
                GenerationRecipe::realOnly(GenerationRecipe::zero(), 0, LastDimensionFastest{}));
        },
        "generateAt accepted a logical index equal to the element count.");

    requireThrows<std::runtime_error>(
        [] {
            Tensor destination(ScalarType::ComplexFloat32, Shape{1});
            generate(destination,
                     GenerationRecipe::realOnly(GenerationRecipe::rawConstant({.bits = 1}), 0,
                                                LastDimensionFastest{}));
        },
        "Raw generation accepted a complex destination.");
    requireThrows<std::runtime_error>(
        [] {
            Tensor destination(ScalarType::Float32, Shape{1});
            generate(destination,
                     GenerationRecipe::realOnly(GenerationRecipe::uniformFiniteEncodedValue(), 0,
                                                LastDimensionFastest{}));
        },
        "Uniform finite encoded generation accepted a format wider than eight bits.");
    requireThrows<std::runtime_error>(
        [] {
            Tensor destination(ScalarType::Float32, Shape{1});
            generate(destination,
                     GenerationRecipe::realOnly(
                         GenerationRecipe::constant({.value = 1.0}).withZeroOutsideMainDiagonal(),
                         0, LastDimensionFastest{}));
        },
        "Main-diagonal generation accepted a rank-one destination.");
}

struct BothCallableSignatures {
    int operator()(std::span<const size_t>) const {
        return -1;
    }

    int operator()(std::span<const size_t>, size_t linearIndex) const {
        return static_cast<int>(linearIndex);
    }
};

void testCallableOverload() {
    Tensor destination(ScalarType::Int32, Shape{2, 3});
    generate(destination, BothCallableSignatures{}, truncateAndWrap);
    for (size_t first = 0; first < 2; ++first) {
        for (size_t second = 0; second < 3; ++second) {
            const int expected = static_cast<int>(first * 3 + second);
            require(destination.loadAs<int32_t>({first, second}, truncateAndWrap) == expected,
                    "The C++20 callable overload did not select the two-argument signature.");
        }
    }
}
}  // namespace

TEST(GenerationRecipe, ValueSemanticsAndExamples) {
    testValueSemanticsAndExamples();
}

TEST(GenerationRecipe, UnsignedFloatingPointRecipes) {
    testUnsignedFloatingPointRecipes();
}

TEST(GenerationRecipe, SeedAndComplexPolicies) {
    testSeedAndComplexPolicies();
}

TEST(GenerationRecipe, PointwiseCartesianSampleUsesTheRecipeOffsetAndViewStrides) {
    using namespace roc::hostnumerics;
    Tensor storage(ScalarType::ComplexFloat64, Shape{5});
    const auto view = storage.shareStorageWithLayout(Layout(Shape{2, 2}, {-3, 1}, 3));
    const auto recipe =
        GenerationRecipe::cartesian(GenerationRecipe::sine(), GenerationRecipe::cosine(), 0,
                                    LastDimensionFastest{})
            .withIndexOffset(3);
    generateAt(view, 2, recipe);

    EXPECT_EQ(storage.loadAs<std::complex<double>>({0}, truncateAndWrap),
              std::complex<double>(std::sin(5.0), std::cos(5.0)));
    for (size_t i = 1; i < storage.elementCount(); ++i)
        EXPECT_EQ(storage.loadAs<std::complex<double>>({i}, truncateAndWrap),
                  std::complex<double>{});
}

TEST(GenerationRecipe, PointwiseRawUInt64PreservesAllBitsAndAdjacentStorage) {
    using namespace roc::hostnumerics;
    Tensor storage(ScalarType::UInt64, Shape{3});
    const auto view = storage.shareStorageWithLayout(Layout(Shape{2}, {-2}, 2));
    constexpr uint64_t bits = 0xfedcba9876543210ULL;
    generateAt(view, 0,
               GenerationRecipe::realOnly(GenerationRecipe::rawConstant({.bits = bits}), 0,
                                          LastDimensionFastest{}));

    EXPECT_EQ(storage.loadAs<uint64_t>({0}, truncateAndWrap), 0u);
    EXPECT_EQ(storage.loadAs<uint64_t>({1}, truncateAndWrap), 0u);
    EXPECT_EQ(storage.loadAs<uint64_t>({2}, truncateAndWrap), bits);
}

TEST(GenerationRecipe, PreservesSignedZeroAcrossComponentsAndViews) {
    using namespace roc::hostnumerics;
    const auto negative = GenerationRecipe::typeNegativeZero();
    const auto constant = GenerationRecipe::constant({.value = -0.0});
    const Permutation order{1, 0};
    struct Example {
        GenerationRecipe recipe;
        std::complex<double> expected;
    };
    for (const auto& [recipe, expected] : {
             Example{GenerationRecipe::realOnly(negative, 0, order), {-0.0, 0.0}},
             Example{GenerationRecipe::replicated(constant, 0, order), {-0.0, -0.0}},
             Example{
                 GenerationRecipe::cartesian(negative.withAbsoluteTransform(), constant, 0, order),
                 {0.0, -0.0}},
             Example{GenerationRecipe::cartesian(negative.withAffineValueMapping({}),
                                                 constant.withAffineValueMapping({.offset = -0.0}),
                                                 0, order),
                     {0.0, -0.0}},
         }) {
        for (const auto type :
             {ScalarType::Float4E2M1, ScalarType::Float6E2M3, ScalarType::Float8E4M3Fnuz,
              ScalarType::Float16, ScalarType::Float32, ScalarType::ComplexFloat32,
              ScalarType::ComplexFloat64}) {
            for (const auto& layout : {Layout::contiguousFirstDimensionFastest(Shape{2, 2}),
                                       Layout(Shape{2, 2}, {-3, 1}, 3)}) {
                Tensor reference(type, layout);
                std::ranges::fill(reference.rawEncodedBackingStorage(), std::byte{0x5a});
                auto bulk = reference.deepCopy();
                auto pointwise = reference.deepCopy();
                auto bulkWithOptions = reference.deepCopy();
                auto pointwiseWithOptions = reference.deepCopy();
                generate(bulk, recipe);
                generate(bulkWithOptions, recipe, truncateAndWrap);
                for (size_t i = 0; i < 4; ++i) {
                    generateAt(pointwise, i, recipe);
                    generateAt(pointwiseWithOptions, i, recipe, truncateAndWrap);
                    if (scalarTypeInfo(type).category == ScalarCategory::Complex)
                        reference.storeFrom({i % 2, i / 2}, expected, truncateAndWrap);
                    else
                        reference.storeFrom({i % 2, i / 2}, expected.real(), truncateAndWrap);
                }
                EXPECT_TRUE(hasEqualStorage(reference, bulk));
                EXPECT_TRUE(hasEqualStorage(reference, pointwise));
                EXPECT_TRUE(hasEqualStorage(reference, bulkWithOptions));
                EXPECT_TRUE(hasEqualStorage(reference, pointwiseWithOptions));
            }
        }
    }
}

TEST(GenerationRecipe, SerialIndexPreservesWideSamplingOffsetsAndPadding) {
    using namespace roc::hostnumerics;
    if constexpr (std::numeric_limits<size_t>::digits <= 53) GTEST_SKIP();
    const auto serial =
        GenerationRecipe::realOnly(GenerationRecipe::serialIndex(), 0, Permutation{1, 0});
    const size_t maximum = std::numeric_limits<size_t>::max();
    for (const size_t first : {static_cast<size_t>((uint64_t{1} << 53) + 1), maximum - 3}) {
        const auto recipe = serial.withIndexOffset(first);
        for (const auto& layout : {Layout::contiguousFirstDimensionFastest(Shape{2, 2}),
                                   Layout(Shape{2, 2}, {-1, 3}, 2)}) {
            Tensor reference(ScalarType::UInt64, layout);
            std::ranges::fill(reference.rawEncodedBackingStorage(), std::byte{0xa5});
            auto bulk = reference.deepCopy();
            auto bulkWithOptions = reference.deepCopy();
            auto pointwise = reference.deepCopy();
            auto pointwiseWithOptions = reference.deepCopy();
            generate(bulk, recipe);
            generate(bulkWithOptions, recipe, truncateAndWrap);
            for (size_t i = 0; i < 4; ++i) {
                reference.storeFrom({i % 2, i / 2}, static_cast<uint64_t>(first + i),
                                    truncateAndWrap);
                generateAt(pointwise, i, recipe);
                generateAt(pointwiseWithOptions, i, recipe, truncateAndWrap);
            }
            EXPECT_TRUE(hasEqualStorage(reference, bulk));
            EXPECT_TRUE(hasEqualStorage(reference, bulkWithOptions));
            EXPECT_TRUE(hasEqualStorage(reference, pointwise));
            EXPECT_TRUE(hasEqualStorage(reference, pointwiseWithOptions));
            EXPECT_THROW(generate(bulk, serial.withIndexOffset(maximum - 2)), std::runtime_error);
            EXPECT_THROW(generateAt(pointwise, 0, serial.withIndexOffset(maximum - 2)),
                         std::runtime_error);
            EXPECT_TRUE(hasEqualStorage(reference, bulk));
            EXPECT_TRUE(hasEqualStorage(reference, pointwise));
        }
    }
}

TEST(GenerationRecipe, PackedIntegerGenerationHonorsTheConversionPolicy) {
    using namespace roc::hostnumerics;
    const auto serial =
        GenerationRecipe::realOnly(GenerationRecipe::serialIndex(), 0, LastDimensionFastest{});
    const auto ordinary = generate(ScalarType::Int4, Shape{10}, serial);
    EXPECT_EQ(ordinary.rawEncodedBackingStorage()[4], std::byte{0x77});
    const auto unsignedValues = generate(ScalarType::UInt4, Shape{18}, serial);
    EXPECT_EQ(unsignedValues.rawEncodedBackingStorage()[7], std::byte{0xfe});
    EXPECT_EQ(unsignedValues.rawEncodedBackingStorage()[8], std::byte{0xff});
    const auto uniform = generate(
        ScalarType::Int4, Shape{2},
        GenerationRecipe::realOnly(GenerationRecipe::uniformInteger({.lower = 10, .upper = 10}), 0,
                                   LastDimensionFastest{}));
    EXPECT_EQ(uniform.rawEncodedBackingStorage()[0], std::byte{0x77});

    const auto nearMaximum = serial.withIndexOffset(std::numeric_limits<size_t>::max() - 1);
    const ScalarConversionOptions saturate{IntegerRounding::NearestEven, IntegerOverflow::Saturate};
    for (const auto& [options, expected] :
         {std::pair{saturate, std::byte{0x77}}, std::pair{truncateAndWrap, std::byte{0xfe}}}) {
        const auto bulk = generate(ScalarType::Int4, Shape{2}, nearMaximum, options);
        Tensor pointwise(ScalarType::Int4, Shape{2});
        generateAt(pointwise, 0, nearMaximum, options);
        generateAt(pointwise, 1, nearMaximum, options);
        EXPECT_EQ(bulk.rawEncodedBackingStorage()[0], expected);
        EXPECT_EQ(pointwise.rawEncodedBackingStorage()[0], expected);
    }
    const auto mapped = GenerationRecipe::realOnly(
                            GenerationRecipe::serialIndex()
                                .withAffineValueMapping({.scale = 0.5, .offset = 0.25})
                                .withAlternatingSign({.dimensions = {0}, .negativeWhenOdd = true}),
                            0, Permutation{1, 0})
                            .withIndexOffset(5);
    Tensor reference(ScalarType::Int4, Layout(Shape{2, 2}, {-3, 1}, 3));
    std::ranges::fill(reference.rawEncodedBackingStorage(), std::byte{0x5a});
    auto bulk = reference.deepCopy();
    auto pointwise = reference.deepCopy();
    generate(bulk, mapped, saturate);
    constexpr std::array<int, 4> expected{3, -3, 4, -4};
    for (size_t i = 0; i < expected.size(); ++i) {
        reference.storeFrom({i % 2, i / 2}, expected[i], saturate);
        generateAt(pointwise, i, mapped, saturate);
    }
    EXPECT_TRUE(hasEqualStorage(reference, bulk));
    EXPECT_TRUE(hasEqualStorage(reference, pointwise));
}

TEST(GenerationRecipe, CoordinateIndicesAndAffineRemaindersKeepTheirIntegerPrecision) {
    using namespace roc::hostnumerics;
    if constexpr (std::numeric_limits<size_t>::digits <= 53) GTEST_SKIP();
    constexpr int64_t wide = (int64_t{1} << 53) + 1;
    const auto coordinate =
        GenerationRecipe::realOnly(GenerationRecipe::serialDimension({.dimension = 0}), 0,
                                   LastDimensionFastest{})
            .withIndexOffset(17);
    Tensor broadcast(ScalarType::UInt64, Layout(Shape{static_cast<size_t>(wide) + 1}, {0}, 0));
    generateAt(broadcast, wide, coordinate);
    EXPECT_EQ(broadcast.loadAs<uint64_t>({0}, truncateAndWrap), static_cast<uint64_t>(wide));

    for (const int64_t sign : {-1, 1}) {
        const auto recipe = GenerationRecipe::realOnly(
                                GenerationRecipe::affineIndexRemainder(
                                    {.dimensionCoefficients = {2 * sign, -sign},
                                     .offset = wide * sign,
                                     .positiveDivisor = std::numeric_limits<int64_t>::max()}),
                                0, Permutation{1, 0})
                                .withIndexOffset(13);
        for (const auto type : {ScalarType::Int64, ScalarType::Int8, ScalarType::UInt8}) {
            Tensor reference(type, Layout(Shape{2, 3}, {1, -3}, 7));
            std::ranges::fill(reference.rawEncodedBackingStorage(), std::byte{0x5a});
            auto bulk = reference.deepCopy();
            auto pointwise = reference.deepCopy();
            const ScalarConversionOptions saturate{IntegerRounding::TowardZero,
                                                   IntegerOverflow::Saturate};
            generate(bulk, recipe, saturate);
            for (size_t i = 0; i < 6; ++i) {
                const auto row = i % 2, column = i / 2;
                const int64_t expected =
                    sign * (wide + 2 * static_cast<int64_t>(row) - static_cast<int64_t>(column));
                reference.storeFrom({row, column}, expected, saturate);
                generateAt(pointwise, i, recipe, saturate);
            }
            EXPECT_TRUE(hasEqualStorage(reference, bulk));
            EXPECT_TRUE(hasEqualStorage(reference, pointwise));
        }
    }
}

TEST(GenerationRecipe, ValidationFailures) {
    testValidationFailures();
}

TEST(GenerationRecipe, CallableOverload) {
    testCallableOverload();
}

TEST(GenerationRecipe, FairBinomialAndSampleOffset) {
    using namespace roc::hostnumerics;
    EXPECT_THROW((void)GenerationRecipe::binomialHalf({.trials = 65}), std::runtime_error);
    for (uint32_t trials : {0U, 64U}) {
        const auto boundary =
            generate(ScalarType::Float64, Shape{1},
                     GenerationRecipe::realOnly(GenerationRecipe::binomialHalf({.trials = trials}),
                                                19, LastDimensionFastest{}));
        const double value = boundary.loadAs<double>({0}, truncateAndWrap);
        EXPECT_GE(value, 0.0);
        EXPECT_LE(value, trials);
        if (trials != 0) EXPECT_GT(value, 0.0);
    }
    const auto recipe = GenerationRecipe::realOnly(GenerationRecipe::binomialHalf({.trials = 21})
                                                       .withExp2Transform()
                                                       .withAffineValueMapping({.scale = 0x1p-11}),
                                                   19, LastDimensionFastest{});
    const auto whole = generate(ScalarType::Float64, Shape{32}, recipe);
    const auto slice = generate(ScalarType::Float64, Shape{7}, recipe.withIndexOffset(9));
    for (size_t i = 0; i < 7; ++i)
        EXPECT_EQ(slice.loadAs<double>({i}, truncateAndWrap),
                  whole.loadAs<double>({i + 9}, truncateAndWrap));
    EXPECT_THROW(generate(ScalarType::Float64, Shape{2},
                          recipe.withIndexOffset(std::numeric_limits<size_t>::max())),
                 std::runtime_error);
    const auto trig =
        generate(ScalarType::Float64, Shape{3},
                 GenerationRecipe::realOnly(GenerationRecipe::sine(), 0, LastDimensionFastest{})
                     .withIndexOffset(12));
    EXPECT_EQ(trig.loadAs<double>({1}, truncateAndWrap), std::sin(13.0));
}
