// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// This executable is both a tutorial and a CTest contract test. Keep the
// numbered examples in a readable order and prefer small, inspectable values.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>

#include <roc/hostnumerics/arithmetic.hpp>
#include <roc/hostnumerics/axis_reduction.hpp>
#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/gemm.hpp>
#include <roc/hostnumerics/generation.hpp>
#include <roc/hostnumerics/mx.hpp>
#include <roc/hostnumerics/reduction.hpp>
#include <roc/hostnumerics/structured_sparsity.hpp>
#include <roc/hostnumerics/tensor_operations.hpp>

namespace {
using namespace roc::hostnumerics;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Reading or writing an element that may need rounding takes explicit conversion
// choices. Integer destinations truncate toward zero and wrap on overflow, as a C++
// cast does; narrow floating formats round to nearest even.
constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                             IntegerOverflow::ModuloWrap};

// Step 1: create tensors from ordinary values. ScalarType records the encoded
// storage format, while Shape and Layout describe logical indexing.
void tensorBasics() {
    const Tensor values =
        Tensor::copyNativeValues<float>(Shape{2, 2}, std::array<float, 4>{1.0f, 2.0f, 3.0f, 4.0f});
    check(values.type() == ScalarType::Float32 && values.shape() == Shape{2, 2},
          "Float32 tensor metadata mismatch.");

    const Tensor scalar = Tensor::scalar(ScalarType::Float16, 1.5f, conversion);
    check(scalar.shape() == Shape{} && scalar.item<float>(conversion) == 1.5f,
          "Rank-zero tensor conversion mismatch.");

    const std::array<float, 4> fp4Values{0.0f, 0.5f, 1.0f, 6.0f};
    const Tensor fp4 = Tensor::copyValuesWithConversion(
        ScalarType::Float4E2M1, Shape{4}, std::span<const float>(fp4Values), conversion);
    check(fp4.rawEncodedBackingStorage().size() == 2 && fp4.loadAs<float>({3}, conversion) == 6.0f,
          "Packed FP4 tensor mismatch.");
}

// Step 2: generate reproducible real, integer, and complex tensors. A caller
// supplies one seed per logical operand; replaying a seed reproduces its bytes.
void deterministicGeneration() {
    const GenerationRecipe realRecipe = GenerationRecipe::realOnly(
        GenerationRecipe::uniformReal({.lower = -1.0, .upper = 1.0}), 17);
    const auto vectorOrder = Permutation::identity(1);
    const Tensor real = generate(ScalarType::Float32, Shape{8}, realRecipe, vectorOrder);
    const Tensor replay = generate(ScalarType::Float32, Shape{8}, realRecipe, vectorOrder);
    check(std::equal(real.rawEncodedBackingStorage().begin(), real.rawEncodedBackingStorage().end(),
                     replay.rawEncodedBackingStorage().begin(),
                     replay.rawEncodedBackingStorage().end()),
          "Equal generation seeds produced different storage.");

    const Tensor integers = generate(
        ScalarType::Int32, Shape{8},
        GenerationRecipe::realOnly(GenerationRecipe::uniformInteger({.lower = 1, .upper = 4}), 27),
        vectorOrder);
    bool anyNonzero = false;
    for (size_t index = 0; index < integers.elementCount(); ++index)
        anyNonzero |= integers.loadAs<int32_t>({index}, conversion) != 0;
    check(anyNonzero, "Integer generation unexpectedly produced only zeros.");

    const Tensor complex =
        generate(ScalarType::ComplexFloat32, Shape{8},
                 GenerationRecipe::cartesian(
                     GenerationRecipe::uniformInteger({.lower = 1, .upper = 4}),
                     GenerationRecipe::uniformInteger({.lower = -4, .upper = -1}), 37),
                 vectorOrder);
    check(complex.loadAs<std::complex<float>>({0}, conversion).imag() != 0.0f,
          "Complex generation omitted its imaginary component.");
}

// Step 3: compose broadcast elementwise operations. Operators are shorthand
// for the same-type defaults; named calls expose compute/output policy.
void tensorArithmetic() {
    const Tensor column =
        Tensor::copyNativeValues<float>(Shape{2, 1}, std::array<float, 2>{1.0f, 2.0f});
    const Tensor row =
        Tensor::copyNativeValues<float>(Shape{1, 3}, std::array<float, 3>{10.0f, 20.0f, 30.0f});
    const Tensor result = 2.0f * column - 0.5f * row;
    check(result.shape() == Shape{2, 3} && result.loadAs<float>({0, 0}, conversion) == -3.0f &&
              result.loadAs<float>({1, 2}, conversion) == -11.0f,
          "Broadcast tensor arithmetic mismatch.");
    check(relu(clip(result, -20.0, 20.0)).loadAs<float>({1, 2}, conversion) == 0.0f,
          "Named activation mismatch.");
}

// Step 4: matrix multiplication keeps storage and arithmetic types explicit.
void matrixMultiplication() {
    const Tensor a =
        Tensor::copyNativeValues<float>(Shape{2, 3}, std::array<float, 6>{1, 2, -1, 3, 0, 4});
    const Tensor b =
        Tensor::copyNativeValues<float>(Shape{3, 2}, std::array<float, 6>{2, -3, 0, 5, 1, 2});
    const MatmulOptions options(ScalarType::Float32);
    const Tensor product = matmul(a, b, ScalarType::Float32, options, GemmBackend::Blocked);

    // Each column starts four floats after the previous one. Only two are logical values.
    std::array<float, 8> initial;
    initial.fill(-99);
    Tensor padded =
        Tensor::copyNativeStorage<float>(Layout(Shape{2, 2}, {1, 4}, 0), std::span<float>(initial));
    matmulInto(a, b, padded, options, GemmBackend::Blocked);
    const std::array<float, 8> expected{1, 10, -99, -99, 5, -1, -99, -99};
    check(std::ranges::equal(padded.rawEncodedBackingStorage(), std::as_bytes(std::span(expected))),
          "Matrix product or padding mismatch.");
    check(compare(padded, product, {}).passed(), "Padded and compact products differ.");

    // The same logical coordinate has different offsets in the two layouts.
    padded.storeFrom({0, 1}, 6.0f, conversion);
    const auto report = compare(padded, product, {});
    check(!report.passed() && report.mismatches == 1 && report.reportedMismatches.size() == 1,
          "Expected one damaged element.");
    const auto& mismatch = report.reportedMismatches.front();
    check(std::ranges::equal(mismatch.coordinates, std::array<size_t, 2>{0, 1}) &&
              mismatch.observedOffset == 4 && mismatch.expectedOffset == 1 &&
              mismatch.observed == 6 && mismatch.expected == 5,
          "Matrix mismatch location or value is incorrect.");

    MatmulOptions integerOptions(ScalarType::Int32);
    const Tensor integerProduct =
        matmul(Tensor::copyNativeValues<int8_t>(Shape{1, 2}, std::array<int8_t, 2>{2, 3}),
               Tensor::copyNativeValues<int8_t>(Shape{2, 1}, std::array<int8_t, 2>{4, 5}),
               ScalarType::Int32, integerOptions, GemmBackend::Automatic);
    check(integerProduct.loadAs<int32_t>({0, 0}, conversion) == 23,
          "Int8-to-Int32 matmul mismatch.");

    MatmulOptions complexOptions(ScalarType::ComplexFloat32);
    complexOptions.conjugateA = true;
    const Tensor complexProduct =
        matmul(Tensor::copyNativeValues<std::complex<float>>(
                   Shape{1, 2}, std::array{std::complex<float>{1, 1}, std::complex<float>{2, -1}}),
               Tensor::copyNativeValues<std::complex<float>>(
                   Shape{2, 1}, std::array{std::complex<float>{3, 0}, std::complex<float>{1, 2}}),
               ScalarType::ComplexFloat32, complexOptions, GemmBackend::Automatic);
    check(
        complexProduct.loadAs<std::complex<float>>({0, 0}, conversion) == std::complex<float>(3, 2),
        "Conjugated complex matmul mismatch.");

    const Tensor emptyProduct =
        matmul(Tensor(ScalarType::Float32, Shape{2, 0}), Tensor(ScalarType::Float32, Shape{0, 3}),
               ScalarType::Float32, options, GemmBackend::Automatic);
    check(emptyProduct.shape() == Shape{2, 3} &&
              emptyProduct.loadAs<float>({1, 2}, conversion) == 0.0f,
          "Zero-reduction matmul is not the additive identity.");
}

// Step 5: Generate packed data and natural block scales. Decode them when a
// floating-point reference is needed.
void blockScaledMxGeneration() {
    const GenerationRecipe recipe = GenerationRecipe::realOnly(
        GenerationRecipe::uniformReal({.lower = -1.0, .upper = 1.0}), 47);
    const MxDataGeneration data =
        MxDataGeneration::preserveRange(recipe, {.lower = -1.0, .upper = 1.0});
    MxGenerationOptions options{
        .dataType = ScalarType::Float4E2M1,
        .scaleType = ScalarType::E8M0,
        .leadingDimension = 32,
        .blockAxis = 0,
        .blockSize = 32,
        .scale = MxScaleGenerationMode::Derived,
    };
    const MxTensor mx = generateMx(Shape{32, 2}, data, Permutation::identity(2), options);
    check(mx.data.type() == ScalarType::Float4E2M1 && mx.scales.shape() == Shape{2, 1} &&
              mx.dequantize().shape() == mx.data.shape(),
          "MXFP4 generation result mismatch.");
}

// Step 6: higher-level references compose the same Tensor model.
void higherLevelOperations() {
    const Tensor input =
        Tensor::copyNativeValues<float>(Shape{2, 2}, std::array<float, 4>{1.0f, 2.0f, 3.0f, 4.0f});
    const Tensor sums = sum(input, 1);
    check(sums.shape() == Shape{2} && sums.loadAs<float>({0}, conversion) == 3.0f &&
              sums.loadAs<float>({1}, conversion) == 7.0f,
          "Reduction mismatch.");

    const Tensor weights = exp(input - maximum(input, 1, true));
    const Tensor probabilities = weights / sum(weights, 1, true);
    check(std::abs(probabilities.loadAs<float>({0, 0}, conversion) +
                   probabilities.loadAs<float>({0, 1}, conversion) - 1.0f) < 1e-6f,
          "Softmax row does not sum to one.");

    // A row's mean can lie between adjacent Float32 values. Widen before centering.
    const Tensor x = input.copyConvertedTo(ScalarType::Float64, conversion);
    const Tensor centered = x - mean(x, 1, true);
    const Tensor normalized = centered / sqrt(mean(centered * centered, 1, true) + 1e-5);
    const double expected = -0.5 / std::sqrt(0.25 + 1e-5);
    check(std::abs(normalized.loadAs<double>({0, 0}, conversion) - expected) < 1e-14,
          "LayerNorm first value mismatch.");

    StructuredSparsityPattern pattern{
        .axis = 1,
        .groupSize = 4,
        .retainedElements = 2,
        .selection = FixedStructuredSparsitySelection{{0, 2}},
    };
    const StructuredSparseTensor sparse = applyStructuredSparsity(
        Tensor::copyNativeValues<float>(Shape{1, 4}, std::array<float, 4>{1, 2, 3, 4}), pattern,
        Permutation::identity(2), {.retainedIndices = true, .twoOfFourMetadata = true});
    check(sparse.pruned.loadAs<float>({0, 1}, conversion) == 0.0f && sparse.retainedIndices &&
              sparse.twoOfFourMetadata,
          "Structured sparsity outputs mismatch.");
}

// Step 7: comparison returns structured evidence and a reusable diagnostic.
void comparisonDiagnostics() {
    const Tensor expected =
        Tensor::copyNativeValues<float>(Shape{3}, std::array<float, 3>{1, 2, 3});
    const Tensor observed =
        Tensor::copyNativeValues<float>(Shape{3}, std::array<float, 3>{1, 9, 3});
    const ComparisonReport report = compare(observed, expected, {});
    const std::string message = formatComparisonReport(report);
    check(!report.passed() &&
              message.starts_with("comparison failed: 1 of 3 compared elements mismatched") &&
              message.find("index 1 [1]") != std::string::npos,
          "Comparison failure diagnostic mismatch.");
}
}  // namespace

int main() {
    try {
        tensorBasics();
        deterministicGeneration();
        tensorArithmetic();
        matrixMultiplication();
        blockScaledMxGeneration();
        higherLevelOperations();
        comparisonDiagnostics();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "HostNumerics tutorial failed: " << error.what() << '\n';
        return 1;
    }
}
