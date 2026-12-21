// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/backends/blas.hpp>
#include <roc/hostnumerics/comparison.hpp>

#include "gemm_test_adapter.hpp"
#include "test_support.hpp"

namespace {
using roc::hostnumerics::test::require;

template <typename T>
void testTransformingBlockScaleFallsBack(roc::hostnumerics::ScalarType accumulatorType) {
    using namespace roc::hostnumerics;

    const std::array<T, 8> a{1, 1, 1, 1, 1, 1, 1, 1};
    const std::array<T, 8> b{1, 1, 1, 1, 1, 1, 1, 1};
    const std::array<uint8_t, 4> scaleA{128, 129, 130, 131};
    const std::array<uint8_t, 4> scaleB{127, 128, 129, 130};
    const Layout layoutA(Shape{2, 4}, {1, 2}, 0);
    const Layout layoutB(Shape{4, 2}, {1, 4}, 0);
    const Layout layoutD(Shape{2, 2}, {1, 2}, 0);
    const Layout scaleLayout = Layout::contiguousLastDimensionFastest(Shape{2, 2});
    Tensor blockedD(nativeScalarType<T>, layoutD);
    Tensor transformingD(nativeScalarType<T>, layoutD);

    auto makeProblem = [&](Tensor output) {
        GemmTestCase problem(Tensor::copyNativeStorage<T>(layoutA, std::span<const T>(a)),
                             Tensor::copyNativeStorage<T>(layoutB, std::span<const T>(b)),
                             std::move(output), accumulatorType);
        problem.blockScaleA =
            MatmulBlockScale{Tensor::copyEncodedBackingStorage(ScalarType::E8M0, scaleLayout,
                                                               std::as_bytes(std::span(scaleA))),
                             2};
        problem.blockScaleB =
            MatmulBlockScale{Tensor::copyEncodedBackingStorage(ScalarType::E8M0, scaleLayout,
                                                               std::as_bytes(std::span(scaleB))),
                             2};
        return problem;
    };

    GemmTestCase blockedProblem = makeProblem(blockedD);
    referenceGemm(blockedProblem, GemmBackend::Automatic);

    GemmTestCase transformingProblem = makeProblem(transformingD);
    const GemmSupportInfo support =
        queryGemmSupportWithBlasBackend(transformingProblem, GemmBackend::Blas);
    require(!support.supported &&
                support.reason ==
                    "Transforming BLAS backend cannot preserve block-scale reduction boundaries.",
            "Transforming BLAS did not reject block scaling with a precise reason.");
    const GemmTestRunInfo runInfo =
        referenceGemmWithBlasBackend(transformingProblem, GemmBackend::Automatic);
    require(runInfo.backendUsed == GemmBackend::Blocked && runInfo.fallbackReason.has_value(),
            "Transforming BLAS block scaling did not fall back to Blocked.");

    const std::array<T, 4> expected{20, 80, 80, 320};
    const Tensor expectedTensor =
        Tensor::copyNativeStorage<T>(layoutD, std::span<const T>(expected));
    require(compare(blockedD, expectedTensor, {}).passed(),
            "Blocked block-scale reference mismatch.");
    require(compare(transformingD, blockedD, {}).passed(),
            "Transforming BLAS block-scale fallback differs from the built-in reference.");
}

void testPartialIndices() {
    using namespace roc::hostnumerics;

    const std::array<float, 6> a{1, 4, 2, 5, 3, 6};
    const std::array<float, 6> b{7, 9, 11, 8, 10, 12};
    constexpr std::array<float, 4> untouched{-99, -99, -99, -99};
    Tensor d = Tensor::copyNativeStorage<float>(Layout(Shape{2, 2}, {1, 2}, 0),
                                                std::span<const float>(untouched));
    GemmTestCase problem(
        Tensor::copyNativeStorage<float>(Layout(Shape{2, 3}, {1, 2}, 0), std::span<const float>(a)),
        Tensor::copyNativeStorage<float>(Layout(Shape{3, 2}, {1, 3}, 0), std::span<const float>(b)),
        d, ScalarType::Float32);
    roc::hostnumerics::detail::bindIndices(problem, problem.d.shape(), std::set<size_t>({0, 3}),
                                           LastDimensionFastest{});

    const GemmSupportInfo support = queryGemmSupportWithBlasBackend(problem, GemmBackend::Blas);
    require(!support.supported &&
                support.reason == "Transforming BLAS backend requires complete output selection.",
            "BLAS backend support query accepted partial output selection.");

    bool rejectedRequiredBackend = false;
    try {
        referenceGemmWithBlasBackend(problem, GemmBackend::Blas);
    } catch (const std::runtime_error& error) {
        rejectedRequiredBackend = support.reason == error.what();
    }
    require(rejectedRequiredBackend, "Required BLAS execution accepted partial output selection.");
    require(
        compare(d, Tensor::copyNativeStorage<float>(d.layout(), std::span<const float>(untouched)),
                {})
            .passed(),
        "Rejected BLAS execution modified output.");

    const GemmTestRunInfo fallback = referenceGemmWithBlasBackend(problem, GemmBackend::Automatic);
    require(fallback.backendUsed == GemmBackend::Blocked &&
                fallback.fallbackReason == support.reason && fallback.outputElementsWritten == 2 &&
                fallback.outputElementsCovered == 4,
            "Partial-output BLAS request did not report Blocked fallback.");
    require(d.loadAs<float>({0, 0}, test::truncateAndWrap) == 58 &&
                d.loadAs<float>({1, 0}, test::truncateAndWrap) == -99 &&
                d.loadAs<float>({0, 1}, test::truncateAndWrap) == -99 &&
                d.loadAs<float>({1, 1}, test::truncateAndWrap) == 154,
            "Blocked BLAS fallback did not preserve unselected outputs.");
}

void testTransformingAutomaticCostPolicy() {
    using namespace roc::hostnumerics;

    auto makeProblem = [](ScalarType inputType, size_t rows, size_t columns, size_t reductions) {
        return GemmTestCase(Tensor(inputType, Shape{rows, reductions}),
                            Tensor(inputType, Shape{reductions, columns}),
                            Tensor(ScalarType::Float32, Shape{rows, columns}), ScalarType::Float32);
    };

    const GemmSupportInfo dense = queryGemmSupportWithBlasBackend(
        makeProblem(ScalarType::Float16, 128, 128, 128), GemmBackend::Blas);
    require(dense.supported && dense.preferredForAutomaticExecution,
            "Automatic GEMM did not prefer BLAS for a compute-dense transformed request.");

    const GemmSupportInfo skinny = queryGemmSupportWithBlasBackend(
        makeProblem(ScalarType::Float16, 1, 128, 8192), GemmBackend::Blas);
    require(skinny.supported && !skinny.preferredForAutomaticExecution,
            "Automatic GEMM preferred transformed BLAS for a staging-dominated skinny request.");

    const GemmSupportInfo reusableSkinny = queryGemmSupportWithBlasBackend(
        makeProblem(ScalarType::Float32, 1, 128, 8192), GemmBackend::Blas);
    require(reusableSkinny.supported && reusableSkinny.preferredForAutomaticExecution,
            "Automatic GEMM ignored reusable BLAS inputs for a skinny request.");
}

void testZeroExtentsDoNotInvokeBlas() {
    using namespace roc::hostnumerics;

    for (const auto& [rows, columns, reductions] :
         std::array<std::array<size_t, 3>, 2>{{{0, 3, 2}, {2, 0, 3}}}) {
        GemmTestCase problem(Tensor(ScalarType::Float32, Shape{rows, reductions}),
                             Tensor(ScalarType::Float32, Shape{reductions, columns}),
                             Tensor(ScalarType::Float32, Shape{rows, columns}),
                             ScalarType::Float32);
        const GemmTestRunInfo runInfo = referenceGemmWithBlasBackend(problem, GemmBackend::Blas);
        require(runInfo.backendUsed == GemmBackend::Blas && runInfo.outputElementsWritten == 0,
                "BLAS strategy did not treat an empty output as a no-op.");
    }

    Tensor output = Tensor::copyNativeValues<float>(Shape{1, 1}, std::array<float, 1>{2.0f});
    GemmTestCase zeroReduction(Tensor(ScalarType::Float32, Shape{1, 0}),
                               Tensor(ScalarType::Float32, Shape{0, 1}), output,
                               ScalarType::Float32);
    const GemmTestRunInfo runInfo = referenceGemmWithBlasBackend(zeroReduction, GemmBackend::Blas);
    require(runInfo.backendUsed == GemmBackend::Blas,
            "BLAS strategy did not accept an empty reduction.");
    require(output.loadAs<float>({0, 0}, test::truncateAndWrap) == 0.0f,
            "BLAS strategy did not write zero for an empty reduction.");

    const Tensor owned = matmulWithBlasBackend(
        Tensor(ScalarType::Float32, Shape{2, 0}), Tensor(ScalarType::Float32, Shape{0, 3}),
        ScalarType::Float32, MatmulOptions{ScalarType::Float32}, std::nullopt);
    require(owned.shape() == Shape({2, 3}) &&
                compare(owned, Tensor(ScalarType::Float32, Shape{2, 3}), {}).passed(),
            "Owning BLAS GEMM did not initialize an empty reduction to zero.");
}

void testModeratelyLargeExactGemm() {
    using namespace roc::hostnumerics;

    constexpr size_t dimension = 256;
    const Layout layout(Shape{dimension, dimension}, {1, static_cast<ptrdiff_t>(dimension)}, 0);
    const std::vector<float> ones(dimension * dimension, 1.0f);
    Tensor output(ScalarType::Float32, layout);

    GemmTestCase problem(Tensor::copyNativeStorage<float>(layout, std::span<const float>(ones)),
                         Tensor::copyNativeStorage<float>(layout, std::span<const float>(ones)),
                         output, ScalarType::Float32);
    referenceGemmWithBlasBackend(problem, GemmBackend::Blas);

    for (size_t row = 0; row < dimension; ++row)
        for (size_t column = 0; column < dimension; ++column)
            require(output.loadAs<float>({row, column}, test::truncateAndWrap) ==
                        static_cast<float>(dimension),
                    "Moderately large BLAS GEMM result mismatch.");
}

void testPlainLowPrecisionMaterialization() {
    using namespace roc::hostnumerics;

    constexpr std::array<float, 6> aValues{1, 4, 2, 5, 3, 6};
    constexpr std::array<float, 6> bValues{7, 9, 11, 8, 10, 12};

    for (const bool rowMajor : {false, true}) {
        const Layout aLayout =
            rowMajor ? Layout(Shape{2, 3}, {4, 1}, 1) : Layout(Shape{2, 3}, {1, 3}, 1);
        const Layout bLayout =
            rowMajor ? Layout(Shape{3, 2}, {3, 1}, 1) : Layout(Shape{3, 2}, {1, -4}, 4);
        for (const ScalarType inputType :
             {ScalarType::Float16, ScalarType::BFloat16, ScalarType::Float8E4M3,
              ScalarType::Float8E5M2, ScalarType::Float8E4M3Fnuz, ScalarType::Float8E5M2Fnuz}) {
            Tensor a(inputType, aLayout);
            Tensor b(inputType, bLayout);
            for (size_t column = 0; column < a.shape()[1]; ++column)
                for (size_t row = 0; row < a.shape()[0]; ++row)
                    a.storeFrom({row, column}, aValues[column * a.shape()[0] + row],
                                test::truncateAndWrap);
            for (size_t column = 0; column < b.shape()[1]; ++column)
                for (size_t row = 0; row < b.shape()[0]; ++row)
                    b.storeFrom({row, column}, bValues[column * b.shape()[0] + row],
                                test::truncateAndWrap);

            const auto checkOutput = [&](ScalarType outputType, const Layout& outputLayout,
                                         ScalarType computeType) {
                Tensor output(outputType, outputLayout);
                GemmTestOptions options(ScalarType::Float32);
                options.computeTypeA = computeType;
                options.computeTypeB = computeType;
                GemmTestCase problem(a, b, output, options);
                referenceGemmWithBlasBackend(problem, GemmBackend::Blas);
                Tensor blockedOutput(outputType, outputLayout);
                GemmTestCase blockedProblem(a, b, blockedOutput, options);
                referenceGemm(blockedProblem, GemmBackend::Blocked);
                require(compare(output, blockedOutput, {}).passed(),
                        "Identity compute-type handling differs between BLAS and Blocked.");
                for (size_t row = 0; row < output.shape()[0]; ++row) {
                    for (size_t column = 0; column < output.shape()[1]; ++column) {
                        float expected = 0.0f;
                        for (size_t reduction = 0; reduction < a.shape()[1]; ++reduction)
                            expected += a.loadAs<float>({row, reduction}, test::truncateAndWrap) *
                                        b.loadAs<float>({reduction, column}, test::truncateAndWrap);
                        require(
                            output.loadAs<float>({row, column}, test::truncateAndWrap) == expected,
                            "Plain low-precision BLAS materialization mismatch.");
                    }
                }
            };
            for (const ScalarType computeType : {ScalarType::Float32, inputType}) {
                checkOutput(ScalarType::Float32, Layout(Shape{2, 2}, {1, 3}, 1), computeType);
                checkOutput(ScalarType::Float32, Layout(Shape{2, 2}, {3, 1}, 1), computeType);
                if (inputType == ScalarType::Float16 || inputType == ScalarType::BFloat16)
                    checkOutput(inputType, Layout(Shape{2, 2}, {-1, 3}, 1), computeType);
            }
        }
    }
}
}  // namespace

TEST(BlasBackend, ScaledOperandsRoundAgainToTheirStorageType) {
    using namespace roc::hostnumerics;
    // Cross a materialization block in each column of A.
    constexpr size_t rows = 4097;
    std::vector<float> values(2 * rows);
    for (size_t row = 0; row < rows; ++row) {
        values[2 * row] = row % 2 == 0 ? 1.0f : 2.0f;
        values[2 * row + 1] = row % 3 == 0 ? 4.0f : 8.0f;
    }
    const std::array<float, 4> bValues{0, 1, 2, 0};
    const Tensor a = Tensor::copyValuesWithConversion(
        ScalarType::Float16, Shape{rows, 2}, std::span<const float>(values), test::truncateAndWrap);
    const Tensor b = Tensor::copyValuesWithConversion(
        ScalarType::Float16, Shape{2, 2}, std::span<const float>(bValues), test::truncateAndWrap);
    MatmulOptions options(ScalarType::Float32);
    options.computeTypeA = options.computeTypeB = ScalarType::Float16;
    // Scaling a power of two by 1 + 2^-11 rounds back to that power of two in Float16.
    options.preQuantizationScalesA = {Tensor(1.0f + 0x1p-11f)};
    options.preQuantizationScalesB = options.preQuantizationScalesA;
    for (auto backend : {GemmBackend::Blas, GemmBackend::Blocked}) {
        Tensor output(ScalarType::Float32, Shape{rows, 2});
        const auto run = referenceGemmWithBlasBackend(GemmTestCase(a, b, output, options), backend);
        ASSERT_EQ(run.backendUsed, backend);
        for (size_t row = 0; row < rows; ++row) {
            ASSERT_EQ(output.loadAs<float>({row, 0}, test::truncateAndWrap),
                      2 * values[2 * row + 1]);
            ASSERT_EQ(output.loadAs<float>({row, 1}, test::truncateAndWrap), values[2 * row]);
        }
    }
}

// Complex FP16 and BF16 operands are decoded for BLAS, and its complex FP32 result is rounded
// once into the output type, as Blocked does.
TEST(BlasBackend, ComplexLowPrecisionOperandsAndOutput) {
    using namespace roc::hostnumerics;
    using Complex = std::complex<float>;
    // Every product and sum below is a multiple of 1/4 smaller than 16 in magnitude, which
    // FP16 and BF16 represent exactly.
    const std::array<Complex, 6> aValues{Complex{1, 2},    Complex{-3, 1}, Complex{0.5f, -1},
                                         Complex{2, 0.5f}, Complex{1, 0},  Complex{-2, -2}};
    const std::array<Complex, 6> bValues{Complex{2, -1},   Complex{-1, 2}, Complex{0.5f, 1},
                                         Complex{1, 0.5f}, Complex{3, -1}, Complex{-2, 0}};
    for (const ScalarType inputType : {ScalarType::ComplexFloat16, ScalarType::ComplexBFloat16}) {
        SCOPED_TRACE(scalarTypeName(inputType));
        Tensor a(inputType, Shape{2, 3});
        Tensor b(inputType, Shape{3, 2});
        for (size_t index = 0; index < aValues.size(); ++index) {
            a.storeFrom({index / 3, index % 3}, aValues[index], test::truncateAndWrap);
            b.storeFrom({index / 2, index % 2}, bValues[index], test::truncateAndWrap);
        }
        for (const ScalarType outputType : {inputType, ScalarType::ComplexFloat32}) {
            SCOPED_TRACE(scalarTypeName(outputType));
            MatmulOptions options(ScalarType::ComplexFloat32);
            options.conjugateA = true;
            Tensor blas(outputType, Shape{2, 2});
            GemmTestCase problem(a, b, blas, options);
            EXPECT_EQ(referenceGemmWithBlasBackend(problem, GemmBackend::Blas).backendUsed,
                      GemmBackend::Blas);
            Tensor blocked(outputType, Shape{2, 2});
            GemmTestCase blockedProblem(a, b, blocked, options);
            referenceGemm(blockedProblem, GemmBackend::Blocked);
            EXPECT_TRUE(compare(blas, blocked, {}).passed());
            for (size_t row = 0; row < 2; ++row) {
                for (size_t column = 0; column < 2; ++column) {
                    Complex expected = 0;
                    for (size_t reduction = 0; reduction < 3; ++reduction)
                        expected += std::conj(aValues[row * 3 + reduction]) *
                                    bValues[reduction * 2 + column];
                    EXPECT_EQ(blas.loadAs<Complex>({row, column}, test::truncateAndWrap), expected)
                        << "row " << row << ", column " << column;
                }
            }
        }
    }
}

TEST(BlasBackend, Behavior) {
    using namespace roc::hostnumerics;

    const std::array<float, 6> a{1, 4, 2, 5, 3, 6};
    const std::array<float, 6> b{7, 9, 11, 8, 10, 12};
    Tensor d = Tensor::copyNativeStorage<float>(
        Layout(Shape{2, 2}, {1, 2}, 0), std::span<const float>(std::array<float, 4>{1, 1, 1, 1}));
    GemmTestCase problem(
        Tensor::copyNativeStorage<float>(Layout(Shape{2, 3}, {1, 2}, 0), std::span<const float>(a)),
        Tensor::copyNativeStorage<float>(Layout(Shape{3, 2}, {1, 3}, 0), std::span<const float>(b)),
        d, ScalarType::Float32);
    require(queryGemmSupportWithBlasBackend(problem, GemmBackend::Blas).supported,
            "BLAS backend unexpectedly rejected F32 GEMM.");
    const GemmTestRunInfo runInfo = referenceGemmWithBlasBackend(problem, GemmBackend::Blas);
    require(runInfo.backendUsed == GemmBackend::Blas, "BLAS backend run information mismatch.");
    require(d.loadAs<float>({0, 0}, test::truncateAndWrap) == 58 &&
                d.loadAs<float>({1, 0}, test::truncateAndWrap) == 139 &&
                d.loadAs<float>({0, 1}, test::truncateAndWrap) == 64 &&
                d.loadAs<float>({1, 1}, test::truncateAndWrap) == 154,
            "BLAS backend F32 result mismatch.");

    const Tensor ones = Tensor::copyNativeStorage<float>(
        d.layout(), std::span<const float>(std::array<float, 4>{1, 1, 1, 1}));
    d.copyLogicalElementsFrom(ones);
    problem.computeTypeA = ScalarType::Float32;
    problem.computeTypeB = ScalarType::Float32;
    const GemmTestRunInfo explicitIdentity =
        referenceGemmWithBlasBackend(problem, GemmBackend::Automatic);
    require(explicitIdentity.backendUsed == GemmBackend::Blas &&
                d.loadAs<float>({0, 0}, test::truncateAndWrap) == 58 &&
                d.loadAs<float>({1, 0}, test::truncateAndWrap) == 139 &&
                d.loadAs<float>({0, 1}, test::truncateAndWrap) == 64 &&
                d.loadAs<float>({1, 1}, test::truncateAndWrap) == 154,
            "Automatic GEMM did not reuse explicit identity compute types.");

    d.copyLogicalElementsFrom(ones);
    problem.computeTypeA.reset();
    problem.computeTypeB.reset();
    const GemmTestRunInfo automatic = referenceGemmWithBlasBackend(problem, GemmBackend::Automatic);
    require(automatic.backendUsed == GemmBackend::Blas &&
                d.loadAs<float>({0, 0}, test::truncateAndWrap) == 58 &&
                d.loadAs<float>({1, 0}, test::truncateAndWrap) == 139 &&
                d.loadAs<float>({0, 1}, test::truncateAndWrap) == 64 &&
                d.loadAs<float>({1, 1}, test::truncateAndWrap) == 154,
            "Automatic runtime backend selection mismatch.");

    testPartialIndices();
    testTransformingAutomaticCostPolicy();
    testZeroExtentsDoNotInvokeBlas();
    const size_t huge = std::numeric_limits<size_t>::max();
    const Tensor emptyA(ScalarType::Float32, Layout(Shape{0, 1}, {0, 0}, 0));
    const Tensor broadcastB(ScalarType::Float32, Layout(Shape{1, huge}, {0, 0}, 0));
    const Layout emptyOutputLayout(Shape{0, huge}, {0, 0}, 0);
    const Tensor emptyProduct =
        matmulWithBlasBackend(emptyA, broadcastB, ScalarType::Float32,
                              MatmulOptions{ScalarType::Float32}, emptyOutputLayout);
    require(emptyProduct.layout() == emptyOutputLayout &&
                emptyProduct.rawEncodedBackingStorage().empty(),
            "BLAS matmul failed to use the supplied empty output layout.");
    testModeratelyLargeExactGemm();
    testPlainLowPrecisionMaterialization();

    const std::array<std::complex<float>, 1> complexA{std::complex<float>(1, 2)};
    const std::array<std::complex<float>, 1> complexB{std::complex<float>(3, 4)};
    Tensor complexD(ScalarType::ComplexFloat32, Shape{1, 1});
    Tensor operandA = Tensor::copyNativeStorage<std::complex<float>>(
        Layout(Shape{1, 1}, {2, 1}, 0), std::span<const std::complex<float>>(complexA));
    GemmTestCase complexProblem(std::move(operandA),
                                Tensor::copyNativeStorage<std::complex<float>>(
                                    Layout::contiguousLastDimensionFastest(Shape{1, 1}),
                                    std::span<const std::complex<float>>(complexB)),
                                complexD, ScalarType::ComplexFloat32);
    complexProblem.conjugateA = true;
    referenceGemmWithBlasBackend(complexProblem, GemmBackend::Blas);
    require(complexD.loadAs<std::complex<float>>({0, 0}, test::truncateAndWrap) ==
                std::complex<float>(11, -2),
            "BLAS backend complex result mismatch.");

    const std::array<float, 1> transformedA{0.3f};
    const std::array<float, 1> transformedB{1.0f};
    const std::array<float, 1> transformedScaleA{0.7f};
    const std::array<float, 1> transformedAlphaVector{0.6f};
    Tensor transformedD(ScalarType::Float32, Shape{1, 1});
    Tensor transformedOperandA = Tensor::copyNativeStorage<float>(
        Layout::contiguousLastDimensionFastest(Shape{1, 1}), std::span<const float>(transformedA));
    GemmTestCase transformedProblem(
        std::move(transformedOperandA),
        Tensor::copyNativeStorage<float>(Layout::contiguousLastDimensionFastest(Shape{1, 1}),
                                         std::span<const float>(transformedB)),
        transformedD, ScalarType::Float32);
    transformedProblem.computeTypeA = ScalarType::Float8E4M3;
    transformedProblem.preQuantizationScalesA.push_back(
        Tensor::copyNativeStorage<float>(Layout::contiguousLastDimensionFastest(Shape{1}),
                                         std::span<const float>(transformedScaleA)));
    transformedProblem.preQuantizationScalesA.push_back(
        Tensor::copyNativeStorage<float>(Layout::contiguousLastDimensionFastest(Shape{1}),
                                         std::span<const float>(transformedAlphaVector)));
    referenceGemmWithBlasBackend(transformedProblem, GemmBackend::Blas);
    const float transformedBlasResult = transformedD.loadAs<float>({0, 0}, test::truncateAndWrap);
    transformedD.storeFrom({0, 0}, 0.0f, test::truncateAndWrap);
    referenceGemm(transformedProblem, GemmBackend::Blocked);
    require(transformedD.loadAs<float>({0, 0}, test::truncateAndWrap) == transformedBlasResult,
            "Transforming BLAS scalar A/B scales differ from Blocked.");
    transformedD.storeFrom({0, 0}, 0.0f, test::truncateAndWrap);
    const GemmTestRunInfo smallAutomatic =
        referenceGemmWithBlasBackend(transformedProblem, GemmBackend::Automatic);
    require(smallAutomatic.backendUsed == GemmBackend::Blocked &&
                transformedD.loadAs<float>({0, 0}, test::truncateAndWrap) == transformedBlasResult,
            "Automatic GEMM did not avoid staging a tiny transformed request.");

    testTransformingBlockScaleFallsBack<float>(ScalarType::Float32);
    testTransformingBlockScaleFallsBack<double>(ScalarType::Float64);
}
