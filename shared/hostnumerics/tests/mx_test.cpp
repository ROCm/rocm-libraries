// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/mx.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

using namespace roc::hostnumerics;

namespace {
using roc::hostnumerics::test::require;

// Starts from MXFP4 data with E8M0 scales in 32-element blocks along axis 0,
// contiguous columns and derived scales; cases override fields as needed.
struct MxCase : MxGenerationOptions {
    MxCase(Shape inputShape, MxDataGeneration generation)
        : MxGenerationOptions{.dataType = ScalarType::Float4E2M1,
                              .scaleType = ScalarType::E8M0,
                              .leadingDimension = std::nullopt,
                              .blockAxis = 0,
                              .blockSize = 32,
                              .scale = MxScaleGenerationMode::Derived},
          shape(std::move(inputShape)),
          data(std::move(generation)) {}

    Shape shape;
    MxDataGeneration data;
};

MxTensor generateMx(const MxCase& testCase) {
    return roc::hostnumerics::generateMx(testCase.shape, testCase.data, testCase);
}

bool sameStorage(const Tensor& first, const Tensor& second) {
    return first.type() == second.type() && first.layout() == second.layout() &&
           first.rawEncodedBackingStorage().size() == second.rawEncodedBackingStorage().size() &&
           std::equal(first.rawEncodedBackingStorage().begin(),
                      first.rawEncodedBackingStorage().end(),
                      second.rawEncodedBackingStorage().begin());
}

bool sameResult(const MxTensor& first, const MxTensor& second) {
    return sameStorage(first.data, second.data) && sameStorage(first.scales, second.scales) &&
           first.blockAxis == second.blockAxis && first.blockSize == second.blockSize &&
           sameStorage(first.dequantize(), second.dequantize());
}

size_t expectedScaleCount(const MxCase& problem) {
    const size_t blockedExtent = problem.shape[problem.blockAxis];
    const size_t freeExtent = problem.shape[1 - problem.blockAxis];
    return ((blockedExtent + problem.blockSize - 1) / problem.blockSize) * freeExtent;
}

size_t expectedScaleIndex(const MxCase& problem, size_t row, size_t column) {
    if (problem.blockAxis == 0) {
        const size_t blocks = (problem.shape[0] + problem.blockSize - 1) / problem.blockSize;
        return row / problem.blockSize + column * blocks;
    }
    return row + (column / problem.blockSize) * problem.shape[0];
}

void checkReference(const MxCase& problem, const MxTensor& result) {
    const Tensor data = result.data;
    const Tensor scales = result.scales;
    const Tensor reference = result.dequantize();
    const size_t rows = problem.shape[0];
    const size_t columns = problem.shape[1];
    const size_t scaleCount = expectedScaleCount(problem);
    const Shape expectedScaleShape =
        problem.blockAxis == 0
            ? Shape{problem.shape[1],
                    (problem.shape[0] + problem.blockSize - 1) / problem.blockSize}
            : Shape{(problem.shape[1] + problem.blockSize - 1) / problem.blockSize,
                    problem.shape[0]};
    require(scales.shape() == expectedScaleShape, "MX scale shape mismatch.");
    const Tensor flatScales = scales.reshapeSharingStorage(Shape{scaleCount});
    require(result.blockAxis == problem.blockAxis && result.blockSize == problem.blockSize,
            "MX block geometry mismatch.");
    require(reference.shape() == problem.shape, "MX reference shape mismatch.");

    for (size_t column = 0; column < columns; ++column) {
        for (size_t row = 0; row < rows; ++row) {
            const size_t scaleIndex = expectedScaleIndex(problem, row, column);
            const float expected = data.loadAs<float>({row, column}, truncateAndWrap) *
                                   flatScales.loadAs<float>({scaleIndex}, truncateAndWrap);
            const float observed = reference.loadAs<float>({row, column}, truncateAndWrap);
            if (std::isnan(expected))
                require(std::isnan(observed), "MX NaN reference mismatch.");
            else
                require(expected == observed, "MX reference value mismatch.");
        }
    }
}

GenerationRecipe mxRecipe(GenerationRecipe::Component component, uint64_t seed) {
    return GenerationRecipe::realOnly(std::move(component), seed, Permutation{1, 0});
}

MxDataGeneration defaultMxDataGeneration() {
    return MxDataGeneration::preserveRange(
        mxRecipe(GenerationRecipe::uniformReal({.lower = -1.0, .upper = 1.0}), 0),
        {.lower = -1.0, .upper = 1.0});
}

MxCase defaultMxCase(Shape shape) {
    return MxCase(std::move(shape), defaultMxDataGeneration());
}

MxCase stochasticCase(GenerationRecipe::Component component, MxDataQuantization quantization,
                      std::optional<MxRepresentedValueRange> representedValueRange,
                      MxScaleGenerationMode scale) {
    GenerationRecipe recipe = mxRecipe(std::move(component), 12345);
    MxDataGeneration data = [&] {
        if (quantization == MxDataQuantization::PreserveRange)
            return MxDataGeneration::preserveRange(std::move(recipe), *representedValueRange);
        if (quantization == MxDataQuantization::PreserveGeneratedEncoding)
            return MxDataGeneration::preserveGeneratedEncoding(std::move(recipe));
        return MxDataGeneration::quantize(std::move(recipe));
    }();
    MxCase problem(Shape{257, 67}, std::move(data));
    problem.dataType = ScalarType::Float4E2M1;
    problem.scaleType = ScalarType::E8M0;
    problem.leadingDimension = 263;
    problem.blockAxis = 0;
    problem.blockSize = 16;
    problem.scale = scale;
    return problem;
}

MxCase boundedCase(double lower, double upper) {
    return stochasticCase(GenerationRecipe::uniformReal({.lower = lower, .upper = upper}),
                          MxDataQuantization::PreserveRange,
                          MxRepresentedValueRange{.lower = lower, .upper = upper},
                          MxScaleGenerationMode::Derived);
}

MxCase unboundedCase() {
    return stochasticCase(GenerationRecipe::uniformFiniteEncodedValue(),
                          MxDataQuantization::PreserveGeneratedEncoding, std::nullopt,
                          MxScaleGenerationMode::RandomFinite);
}

void testGenerationRecipeIndexOrder() {
    auto makeProblem = [](std::vector<size_t> order) {
        MxDataGeneration data = MxDataGeneration::quantize(GenerationRecipe::realOnly(
            GenerationRecipe::uniformInteger({.lower = -4, .upper = 4}), 123, Permutation(order)));
        MxCase problem(Shape{3, 5}, std::move(data));
        problem.dataType = ScalarType::Float8E4M3;
        problem.scaleType = ScalarType::E8M0;
        problem.leadingDimension = 3;
        problem.blockAxis = 0;
        problem.blockSize = 3;
        problem.scale = MxScaleGenerationMode::One;
        return problem;
    };

    const MxCase firstDimensionFastest = makeProblem(std::vector<size_t>{1, 0});
    const MxCase lastDimensionFastest = makeProblem(std::vector<size_t>{0, 1});
    const MxTensor first = generateMx(firstDimensionFastest);
    const MxTensor last = generateMx(lastDimensionFastest);
    require(!sameStorage(first.data, last.data),
            "MX generation ignored the recipe's logical index order.");

    const Layout dataLayout(Shape{3, 5}, {1, 3}, 0);
    require(sameStorage(first.data, generate(ScalarType::Float8E4M3, dataLayout,
                                             firstDimensionFastest.data.recipe())),
            "MX generation changed a first-dimension-fastest recipe stream.");
    require(sameStorage(last.data, generate(ScalarType::Float8E4M3, dataLayout,
                                            lastDimensionFastest.data.recipe())),
            "MX generation changed a last-dimension-fastest recipe stream.");
}

void testPreservedRawGenerationMasksToDataWidth() {
    MxCase problem(Shape{17, 3},
                   MxDataGeneration::preserveGeneratedEncoding(GenerationRecipe::realOnly(
                       GenerationRecipe::randomRawBits(), 73, LastDimensionFastest{})));
    problem.dataType = ScalarType::Float4E2M1;
    problem.scaleType = ScalarType::E8M0;
    problem.blockAxis = 0;
    problem.blockSize = 4;
    problem.scale = MxScaleGenerationMode::One;

    const MxTensor result = generateMx(problem);
    checkReference(problem, result);
    for (size_t index = 0; index < result.data.elementCount(); ++index) {
        const size_t row = index % problem.shape[0];
        const size_t column = index / problem.shape[0];
        const float value = result.data.loadAs<float>({row, column}, truncateAndWrap);
        require(std::isfinite(value), "Preserved raw MX generation produced a non-finite value.");
    }
}
}  // namespace

TEST(MxGeneration, Behavior) {
    bool rejectedInvalidConstruction = false;
    try {
        (void)generateMx(MxCase(Shape{1}, defaultMxDataGeneration()));
    } catch (const std::runtime_error&) {
        rejectedInvalidConstruction = true;
    }
    require(rejectedInvalidConstruction,
            "MX problem construction accepted a shape that was not rank two.");

    testGenerationRecipeIndexOrder();
    testPreservedRawGenerationMasksToDataWidth();
    const std::array typePairs{
        std::pair{ScalarType::Float8E5M2, ScalarType::E8M0},
        std::pair{ScalarType::Float8E4M3, ScalarType::E8M0},
        std::pair{ScalarType::Float6E2M3, ScalarType::E8M0},
        std::pair{ScalarType::Float6E3M2, ScalarType::E8M0},
        std::pair{ScalarType::Float4E2M1, ScalarType::E8M0},
        std::pair{ScalarType::Float8E4M3, ScalarType::E8M0Zero},
        std::pair{ScalarType::Float4E2M1, ScalarType::E8M0Zero},
        std::pair{ScalarType::Float4E2M1, ScalarType::E4M3},
        std::pair{ScalarType::Float4E2M1, ScalarType::E5M3},
    };
    for (const auto& [dataType, scaleType] : typePairs) {
        for (const size_t blockSize : {size_t{16}, size_t{32}}) {
            MxCase problem = defaultMxCase(Shape{67, 5});
            problem.dataType = dataType;
            problem.scaleType = scaleType;
            problem.leadingDimension = 73;
            problem.blockAxis = 0;
            problem.blockSize = blockSize;
            const MxTensor result = generateMx(problem);
            checkReference(problem, result);
            const size_t expectedBytes =
                (static_cast<size_t>(*problem.leadingDimension) * problem.shape[1] *
                     scalarTypeInfo(dataType).storageBits +
                 7) /
                8;
            require(result.data.rawEncodedBackingStorage().size() == expectedBytes,
                    "MX padded data-storage size mismatch.");
        }
    }

    MxCase blockAxisOne = defaultMxCase(Shape{5, 37});
    blockAxisOne.dataType = ScalarType::Float6E2M3;
    blockAxisOne.scaleType = ScalarType::E8M0;
    blockAxisOne.leadingDimension = 8;
    blockAxisOne.blockAxis = 1;
    blockAxisOne.blockSize = 16;
    checkReference(blockAxisOne, generateMx(blockAxisOne));

    MxCase paddedRegression = defaultMxCase(Shape{64, 2});
    paddedRegression.dataType = ScalarType::Float4E2M1;
    paddedRegression.scaleType = ScalarType::E8M0;
    paddedRegression.leadingDimension = 80;
    paddedRegression.blockAxis = 0;
    paddedRegression.blockSize = 32;
    checkReference(paddedRegression, generateMx(paddedRegression));

    MxCase formerLargeTailRegression = defaultMxCase(Shape{2048, 514});
    formerLargeTailRegression.dataType = ScalarType::Float4E2M1;
    formerLargeTailRegression.scaleType = ScalarType::E8M0;
    formerLargeTailRegression.leadingDimension = 2048;
    formerLargeTailRegression.blockAxis = 0;
    formerLargeTailRegression.blockSize = 32;
    const MxTensor largeTail = generateMx(formerLargeTailRegression);
    require(largeTail.data.rawEncodedBackingStorage().size() == 2048 * 514 / 2,
            "Large MX tail regression produced the wrong packed data size.");
    require(largeTail.scales.shape() == Shape{514, 64},
            "Large MX tail regression produced the wrong scale shape.");

    for (const ptrdiff_t leadingDimension : {ptrdiff_t{5}, ptrdiff_t{6}, ptrdiff_t{7}}) {
        MxCase fp6PackingTail = defaultMxCase(Shape{5, 1});
        fp6PackingTail.dataType = ScalarType::Float6E3M2;
        fp6PackingTail.scaleType = ScalarType::E8M0;
        fp6PackingTail.leadingDimension = leadingDimension;
        fp6PackingTail.blockAxis = 0;
        fp6PackingTail.blockSize = 4;
        const MxTensor result = generateMx(fp6PackingTail);
        checkReference(fp6PackingTail, result);
        const size_t physicalElements = static_cast<size_t>(leadingDimension);
        require(result.data.rawEncodedBackingStorage().size() == (physicalElements * 6 + 7) / 8,
                "FP6 packing-tail storage size mismatch.");
    }

    for (const auto& [shape, blockAxis] : std::array<std::pair<Shape, size_t>, 3>{
             {{Shape{0, 5}, 0}, {Shape{5, 0}, 1}, {Shape{0, 0}, 0}}}) {
        MxCase empty = defaultMxCase(shape);
        empty.dataType = ScalarType::Float4E2M1;
        empty.scaleType = ScalarType::E8M0;
        empty.blockAxis = blockAxis;
        empty.blockSize = 4;
        const MxTensor result = generateMx(empty);
        checkReference(empty, result);
        require(result.data.elementCount() == 0 && result.scales.elementCount() == 0 &&
                    result.dequantize().elementCount() == 0,
                "MX generation did not preserve a zero extent as empty work.");
    }

    const std::array<GenerationRecipe::Component, 15> deterministicRecipes{
        GenerationRecipe::identity(),
        GenerationRecipe::constant({.value = 1.0}),
        GenerationRecipe::zero(),
        GenerationRecipe::affineIndexRemainder(
            {.dimensionCoefficients = {67, 1}, .positiveDivisor = 256}),
        GenerationRecipe::affineIndexRemainder(
            {.dimensionCoefficients = {1, 0}, .positiveDivisor = 256}),
        GenerationRecipe::affineIndexRemainder(
            {.dimensionCoefficients = {0, 1}, .positiveDivisor = 256}),
        GenerationRecipe::affineIndexRemainder(
            {.dimensionCoefficients = {1, 1}, .positiveDivisor = 2})
            .withAffineValueMapping({.scale = -1.0, .offset = 1.0}),
        GenerationRecipe::serialDimension({.dimension = 0})
            .withAffineValueMapping({.scale = 1.0, .offset = 1.0})
            .withZeroOutsideMainDiagonal(),
        GenerationRecipe::constant({.value = 2.0}),
        GenerationRecipe::constant({.value = -1.0}),
        GenerationRecipe::typeMaximum(),
        GenerationRecipe::typeDenormalMinimum(),
        GenerationRecipe::typeDenormalMaximum(),
        GenerationRecipe::constant({.value = std::numeric_limits<double>::quiet_NaN()}),
        GenerationRecipe::uniformInteger({.lower = -4, .upper = 4}),
    };
    for (size_t recipeIndex = 0; recipeIndex < deterministicRecipes.size(); ++recipeIndex) {
        MxCase problem =
            stochasticCase(deterministicRecipes[recipeIndex], MxDataQuantization::Nearest,
                           std::nullopt, MxScaleGenerationMode::Derived);
        const MxTensor result = generateMx(problem);
        checkReference(problem, result);
        if (recipeIndex == 13) {
            const auto decoded = result.dequantize();
            for (size_t column = 0; column < problem.shape[1]; ++column)
                for (size_t row = 0; row < problem.shape[0]; ++row)
                    require(std::isnan(decoded.loadAs<float>({row, column}, truncateAndWrap)),
                            "MX NaN mode produced a finite reference value.");
        }
    }

    MxCase infinity(Shape{16, 3},
                    MxDataGeneration::quantize(mxRecipe(GenerationRecipe::typeInfinity(), 0)));
    infinity.dataType = ScalarType::Float8E5M2;
    infinity.scaleType = ScalarType::E8M0;
    infinity.blockSize = 16;
    checkReference(infinity, generateMx(infinity));

    MxCase explicitScale = boundedCase(-1.0, 1.0);
    explicitScale.scale = MxScaleGenerationMode::One;
    const MxTensor explicitlyScaled = generateMx(explicitScale);
    const Tensor explicitlyScaledFlat = explicitlyScaled.scales.reshapeSharingStorage(
        Shape{explicitlyScaled.scales.elementCount()});
    for (size_t scaleIndex = 0; scaleIndex < explicitlyScaledFlat.elementCount(); ++scaleIndex)
        require(explicitlyScaledFlat.loadAs<float>({scaleIndex}, truncateAndWrap) == 1.0f,
                "MX explicit unity-scale generation mismatch.");
    checkReference(explicitScale, explicitlyScaled);

    MxCase zeroScale(Shape{8, 2}, MxDataGeneration::quantize(GenerationRecipe::realOnly(
                                      GenerationRecipe::zero(), 0, LastDimensionFastest{})));
    zeroScale.dataType = ScalarType::Float4E2M1;
    zeroScale.scaleType = ScalarType::E8M0Zero;
    zeroScale.blockAxis = 0;
    zeroScale.blockSize = 4;
    zeroScale.scale = MxScaleGenerationMode::Minimum;
    const MxTensor zeroScaled = generateMx(zeroScale);
    require(std::ranges::all_of(zeroScaled.scales.rawEncodedBackingStorage(),
                                [](std::byte value) { return value == std::byte{0}; }),
            "E8M0Zero minimum scale did not use its zero encoding.");
    const auto decodedZero = zeroScaled.dequantize();
    for (size_t index = 0; index < decodedZero.elementCount(); ++index)
        require(decodedZero.loadAs<float>({index % 8, index / 8}, truncateAndWrap) == 0.0f,
                "E8M0Zero minimum scale did not produce a zero reference.");

    const std::array constantScaleModes{
        std::pair{MxScaleGenerationMode::Minimum, uint8_t{0}},
        std::pair{MxScaleGenerationMode::One, uint8_t{127}},
        std::pair{MxScaleGenerationMode::Two, uint8_t{128}},
    };
    for (const auto& [mode, expectedRaw] : constantScaleModes) {
        MxCase constantScale = stochasticCase(
            GenerationRecipe::affineIndexRemainder(
                {.dimensionCoefficients = {67, 1}, .positiveDivisor = 256}),
            MxDataQuantization::Nearest, std::nullopt, MxScaleGenerationMode::Derived);
        constantScale.scale = mode;
        const MxTensor result = generateMx(constantScale);
        for (size_t scaleIndex = 0; scaleIndex < result.scales.elementCount(); ++scaleIndex)
            require(std::to_integer<uint8_t>(
                        result.scales.rawEncodedBackingStorage()[scaleIndex]) == expectedRaw,
                    "MX explicit constant-scale generation mismatch.");
        checkReference(constantScale, result);
    }

    MxCase maximumScale =
        stochasticCase(GenerationRecipe::affineIndexRemainder(
                           {.dimensionCoefficients = {67, 1}, .positiveDivisor = 256}),
                       MxDataQuantization::Nearest, std::nullopt, MxScaleGenerationMode::Derived);
    maximumScale.scale = MxScaleGenerationMode::Maximum;
    const MxTensor maximumScaled = generateMx(maximumScale);
    for (size_t scaleIndex = 0; scaleIndex < maximumScaled.scales.elementCount(); ++scaleIndex)
        require(std::to_integer<uint8_t>(
                    maximumScaled.scales.rawEncodedBackingStorage()[scaleIndex]) == 0xfeU,
                "MX explicit maximum-scale generation mismatch.");
    checkReference(maximumScale, maximumScaled);

    MxCase nanScale =
        stochasticCase(GenerationRecipe::affineIndexRemainder(
                           {.dimensionCoefficients = {67, 1}, .positiveDivisor = 256}),
                       MxDataQuantization::Nearest, std::nullopt, MxScaleGenerationMode::Derived);
    nanScale.scale = MxScaleGenerationMode::NaN;
    const MxTensor nanScaled = generateMx(nanScale);
    for (size_t scaleIndex = 0; scaleIndex < nanScaled.scales.elementCount(); ++scaleIndex)
        require(std::to_integer<uint8_t>(nanScaled.scales.rawEncodedBackingStorage()[scaleIndex]) ==
                    0xffU,
                "MX explicit NaN-scale generation mismatch.");
    checkReference(nanScale, nanScaled);

    MxCase impossibleInterval = explicitScale;
    impossibleInterval.shape = Shape{8192, 1};
    impossibleInterval.leadingDimension = 8192;
    impossibleInterval.data = MxDataGeneration::preserveRange(
        mxRecipe(GenerationRecipe::uniformReal({.lower = 0.1, .upper = 0.2}), 12345),
        {.lower = 0.1, .upper = 0.2});
    bool rejectedImpossibleInterval = false;
    try {
        (void)generateMx(impossibleInterval);
    } catch (const std::runtime_error&) {
        rejectedImpossibleInterval = true;
    }
    require(rejectedImpossibleInterval,
            "MX parallel generation did not reject an unrepresentable bounded interval.");

    std::vector<MxCase> stochasticCases;
    stochasticCases.push_back(boundedCase(-1.0, 1.0));
    stochasticCases.push_back(stochasticCase(
        GenerationRecipe::uniformReal({.lower = 0.0, .upper = 1.0})
            .withAlternatingSign({.dimensions = {0, 1}, .negativeWhenOdd = true}),
        MxDataQuantization::PreserveRange, MxRepresentedValueRange{.lower = -1.0, .upper = 1.0},
        MxScaleGenerationMode::Derived));
    stochasticCases.push_back(unboundedCase());
    stochasticCases.push_back(
        stochasticCase(GenerationRecipe::uniformReal(
                           {.lower = 0.0, .upper = 6.28318530717958647692528676655900576})
                           .withCosineTransform(),
                       MxDataQuantization::Nearest, std::nullopt, MxScaleGenerationMode::Derived));
    stochasticCases.push_back(
        stochasticCase(GenerationRecipe::normal({.mean = 0.0, .standardDeviation = 1.25}),
                       MxDataQuantization::Nearest, std::nullopt, MxScaleGenerationMode::Derived));
    stochasticCases.push_back(
        stochasticCase(GenerationRecipe::uniformInteger({.lower = -4, .upper = 4}),
                       MxDataQuantization::Nearest, std::nullopt, MxScaleGenerationMode::Derived));
    for (MxCase problem : stochasticCases) {
        omp_set_dynamic(0);
        omp_set_num_threads(1);
        const MxTensor oneThread = generateMx(problem);
        omp_set_num_threads(4);
        const MxTensor fourThreads = generateMx(problem);
        require(sameResult(oneThread, fourThreads),
                "MX generation changed with OpenMP thread count.");
        checkReference(problem, oneThread);

        problem.data = problem.data.withSeed(problem.data.recipe().seed() + 1);
        const MxTensor differentSeed = generateMx(problem);
        require(!sameStorage(oneThread.data, differentSeed.data) ||
                    !sameStorage(oneThread.scales, differentSeed.scales),
                "MX stochastic generation ignored the seed.");
    }

    auto refreshed = generateMx(stochasticCases.front());
    const Tensor original = refreshed.dequantize();
    const Tensor snapshot = original.deepCopy();
    generate(refreshed.scales,
             GenerationRecipe::realOnly(GenerationRecipe::constant({.value = 2.0}), 0,
                                        LastDimensionFastest{}));
    const auto decoded = refreshed.dequantize();
    refreshed.data.shape().forEachCoordinateLastDimensionFastest(
        IndexRange::all(refreshed.data.shape().elementCount()),
        [&](size_t, std::span<const size_t> index) {
            require(decoded.loadAs<float>(index, truncateAndWrap) ==
                        2.0f * refreshed.data.loadAs<float>(index, truncateAndWrap),
                    "MX decoding used stale scales.");
        });
    EXPECT_TRUE(sameStorage(original, snapshot));
    refreshed.blockSize = 0;
    EXPECT_THROW((void)refreshed.dequantize(), std::runtime_error);
    refreshed.blockSize = 1;
    EXPECT_THROW((void)refreshed.dequantize(), std::runtime_error);
}

// Tutorial: fill packed codes and natural scales independently, then decode them.
TEST(MxTutorial, DequantizesSuppliedValuesAndScales) {
    auto mx = MxTensor::allocate(Shape{3, 2}, ScalarType::Float4E2M1, ScalarType::E8M0, 5, 0, 2);
    // Two columns of five nibbles, including the padding at the end of the second.
    ASSERT_EQ(mx.data.rawEncodedBackingStorage().size(), 5u);
    ASSERT_EQ(mx.scales.shape(), (Shape{2, 2}));
    EXPECT_TRUE(std::ranges::all_of(mx.data.rawEncodedBackingStorage(),
                                    [](std::byte value) { return value == std::byte{}; }));
    EXPECT_TRUE(std::ranges::all_of(mx.scales.rawEncodedBackingStorage(),
                                    [](std::byte value) { return value == std::byte{}; }));
    mx.data.storeFrom({2, 1}, 3.0f, truncateAndWrap);
    mx.scales.storeFrom({1, 1}, 0.5f, truncateAndWrap);
    auto decoded = mx.dequantize();
    EXPECT_EQ(decoded.loadAs<float>({2, 1}, truncateAndWrap), 1.5f);
    EXPECT_EQ(decoded.rawEncodedBackingStorage().size(), 6 * sizeof(float));
}

TEST(MxGeneration, LeadingDimensionDefaultsToContiguousColumns) {
    MxCase contiguous = defaultMxCase(Shape{5, 3});
    contiguous.blockSize = 4;
    EXPECT_FALSE(contiguous.leadingDimension.has_value());
    EXPECT_EQ(generateMx(contiguous).data.layout(), Layout(Shape{5, 3}, {1, 5}, 0));

    MxCase padded = contiguous;
    padded.leadingDimension = 7;
    EXPECT_EQ(generateMx(padded).data.layout(), Layout(Shape{5, 3}, {1, 7}, 0));

    // An explicit leading dimension is never replaced by the default.
    MxCase tooShort = contiguous;
    tooShort.leadingDimension = 0;
    EXPECT_THROW(generateMx(tooShort), std::runtime_error);
}
