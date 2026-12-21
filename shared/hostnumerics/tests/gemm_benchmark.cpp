// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/gemm.hpp>
#include <roc/hostnumerics/sampling.hpp>

#include "gemm_test_adapter.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using roc::hostnumerics::GemmBackend;
using roc::hostnumerics::GemmTestCase;
using roc::hostnumerics::GemmTestRunInfo;
using roc::hostnumerics::IndexRange;

using roc::hostnumerics::LastDimensionFastest;
using roc::hostnumerics::Layout;
using roc::hostnumerics::primeIndexRange;
using roc::hostnumerics::ScalarType;
using roc::hostnumerics::Shape;
using roc::hostnumerics::Tensor;

// Every benchmark profile uses floating-point storage and nearest-even conversion.
constexpr roc::hostnumerics::ScalarConversionOptions floatingConversion{
    roc::hostnumerics::IntegerRounding::TowardZero, roc::hostnumerics::IntegerOverflow::ModuloWrap};

struct Options {
    GemmBackend backend = GemmBackend::Blocked;
    std::string profile = "f32";
    size_t rows = 512;
    size_t columns = 512;
    size_t reductions = 512;
    std::optional<size_t> selectedOutputs;  // Without a value, every output is selected.
    size_t warmups = 1;
    size_t iterations = 5;
};

struct NumericProfile {
    ScalarType inputType;
    ScalarType outputType;
    ScalarType accumulatorType;
    bool blockScaled = false;
    bool affineLayouts = false;
};

NumericProfile numericProfile(std::string_view name) {
    if (name == "f32") return {ScalarType::Float32, ScalarType::Float32, ScalarType::Float32};
    if (name == "f64") return {ScalarType::Float64, ScalarType::Float64, ScalarType::Float64};
    if (name == "f16") return {ScalarType::Float16, ScalarType::Float16, ScalarType::Float32};
    if (name == "bf16") return {ScalarType::BFloat16, ScalarType::BFloat16, ScalarType::Float32};
    if (name == "f8") return {ScalarType::Float8E4M3, ScalarType::Float32, ScalarType::Float32};
    if (name == "bf8") return {ScalarType::Float8E5M2, ScalarType::Float32, ScalarType::Float32};
    if (name == "f32-affine")
        return {ScalarType::Float32, ScalarType::Float32, ScalarType::Float32, false, true};
    if (name == "f4mx")
        return {ScalarType::Float4E2M1, ScalarType::Float32, ScalarType::Float32, true};
    if (name == "f6mx")
        return {ScalarType::Float6E2M3, ScalarType::Float32, ScalarType::Float32, true};
    if (name == "bf6mx")
        return {ScalarType::Float6E3M2, ScalarType::Float32, ScalarType::Float32, true};
    throw std::runtime_error(
        "Profile must be f32, f64, f16, bf16, f8, bf8, f32-affine, f4mx, f6mx, "
        "or bf6mx.");
}

double comparisonTolerance(ScalarType type) {
    switch (type) {
        case ScalarType::Float16:
            return 0.01;
        case ScalarType::BFloat16:
            return 0.1;
        case ScalarType::Float32:
            return 0.0002;
        case ScalarType::Float64:
            return 1e-12;
        default:
            return 0.0;
    }
}

size_t parseSize(const char* text, const char* name) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0')
        throw std::runtime_error(std::string("Invalid ") + name + ": " + text);
    return static_cast<size_t>(value);
}

Options parseOptions(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "Usage: hostnumerics-gemm-benchmark "
                     "<automatic|blocked> <M> <N> <K> <selected-count|all> "
                     "<warmups> <iterations> [profile]\n";
        std::exit(0);
    }
    if (argc != 8 && argc != 9) throw std::runtime_error("Use --help for benchmark arguments.");

    Options options;
    const std::string_view backend(argv[1]);
    if (backend == "automatic")
        options.backend = GemmBackend::Automatic;
    else if (backend == "blocked")
        options.backend = GemmBackend::Blocked;
    else
        throw std::runtime_error("Backend must be automatic or blocked.");

    options.rows = parseSize(argv[2], "M");
    options.columns = parseSize(argv[3], "N");
    options.reductions = parseSize(argv[4], "K");
    if (std::string_view(argv[5]) != "all")
        options.selectedOutputs = parseSize(argv[5], "selected output count");
    options.warmups = parseSize(argv[6], "warmup count");
    options.iterations = parseSize(argv[7], "iteration count");
    if (argc == 9) options.profile = argv[8];
    if (options.iterations == 0) throw std::runtime_error("Iterations must be nonzero.");
    return options;
}

Tensor makeMatrix(ScalarType type, const Layout& layout, size_t stream, bool zero) {
    Tensor tensor(type, layout);
    for (size_t row = 0; row < layout.shape()[0]; ++row) {
        for (size_t column = 0; column < layout.shape()[1]; ++column) {
            const size_t index = row * layout.shape()[1] + column;
            const int encoded = static_cast<int>((index * 17 + stream * 13) % 15) - 7;
            tensor.storeFrom({row, column}, zero ? 0.0f : static_cast<float>(encoded) * 0.0625f,
                             floatingConversion);
        }
    }
    return tensor;
}

Tensor makeBlockScales(size_t freeElements, size_t reductionBlocks, size_t stream) {
    Tensor scales(ScalarType::E8M0, Shape{freeElements, reductionBlocks});
    for (size_t free = 0; free < freeElements; ++free) {
        for (size_t block = 0; block < reductionBlocks; ++block) {
            const int exponent = static_cast<int>((free + block + stream) % 3) - 1;
            scales.storeFrom({free, block}, std::ldexp(1.0f, exponent), floatingConversion);
        }
    }
    return scales;
}

template <typename Accumulator>
void runScalarOracle(const GemmTestCase& problem, const Tensor& destination) {
    using namespace roc::hostnumerics;

    if (problem.computeTypeA || problem.computeTypeB || !problem.preQuantizationScalesA.empty() ||
        !problem.preQuantizationScalesB.empty() || problem.mathMode != MathMode::Default ||
        problem.conjugateA || problem.conjugateB)
        throw std::runtime_error("Benchmark scalar oracle does not support this profile.");

    const size_t rows = problem.a.shape()[0];
    const size_t reductions = problem.a.shape()[1];
    const size_t columns = problem.b.shape()[1];
    const Shape outputShape{rows, columns};
    const auto& indexOrder = problem.indicesOrder;
    for (size_t ordinal = 0; ordinal < problem.indicesCount; ++ordinal) {
        const size_t logicalIndex = problem.indexAt(ordinal);
        const auto coordinates =
            problem.d.shape().coordinates(logicalIndex, Permutation(indexOrder));
        const size_t row = coordinates[0];
        const size_t column = coordinates[1];
        Accumulator accumulation = Accumulator(0);

        for (size_t blockBase = 0; blockBase < reductions;) {
            const size_t remainingA =
                problem.blockScaleA
                    ? problem.blockScaleA->blockSize - blockBase % problem.blockScaleA->blockSize
                    : reductions - blockBase;
            const size_t remainingB =
                problem.blockScaleB
                    ? problem.blockScaleB->blockSize - blockBase % problem.blockScaleB->blockSize
                    : reductions - blockBase;
            const size_t blockEnd =
                blockBase + std::min({reductions - blockBase, remainingA, remainingB});
            Accumulator partial = Accumulator(0);
            for (size_t reduction = blockBase; reduction < blockEnd; ++reduction)
                partial += problem.a.loadAs<Accumulator>({row, reduction}, floatingConversion) *
                           problem.b.loadAs<Accumulator>({reduction, column}, floatingConversion);
            if (problem.blockScaleA)
                partial *= problem.blockScaleA->scales.loadAs<Accumulator>(
                    {row / problem.blockScaleA->freeBlockSize,
                     blockBase / problem.blockScaleA->blockSize},
                    floatingConversion);
            if (problem.blockScaleB)
                partial *= problem.blockScaleB->scales.loadAs<Accumulator>(
                    {column / problem.blockScaleB->freeBlockSize,
                     blockBase / problem.blockScaleB->blockSize},
                    floatingConversion);
            accumulation += partial;
            blockBase = blockEnd;
        }

        destination.storeFrom({row, column}, accumulation, floatingConversion);
    }
}

void runScalarOracle(const GemmTestCase& problem, const Tensor& destination) {
    using roc::hostnumerics::ScalarType;

    switch (problem.accumulatorType) {
        case ScalarType::Float32:
            runScalarOracle<float>(problem, destination);
            return;
        case ScalarType::Float64:
            runScalarOracle<double>(problem, destination);
            return;
        default:
            throw std::runtime_error("Benchmark scalar oracle requires F32 or F64 accumulation.");
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 != 0) return values[middle];
    return (values[middle - 1] + values[middle]) * 0.5;
}

const char* backendName(GemmBackend backend) {
    switch (backend) {
        case GemmBackend::Automatic:
            return "automatic";
        case GemmBackend::Blocked:
            return "blocked";
        default:
            return "unexpected";
    }
}
}  // namespace

int main(int argc, char** argv) {
    using namespace roc::hostnumerics;

    try {
        const Options options = parseOptions(argc, argv);
        const NumericProfile profile = numericProfile(options.profile);
        const size_t outputElements = options.rows * options.columns;
        const IndexRange selection =
            options.selectedOutputs
                ? primeIndexRange({.logicalElements = outputElements,
                                   .requestedElements = *options.selectedOutputs})
                : IndexRange::all(outputElements);

        const ptrdiff_t aLeadingDimension =
            static_cast<ptrdiff_t>(options.rows + (profile.affineLayouts ? 3 : 0));
        const ptrdiff_t bLeadingDimension =
            static_cast<ptrdiff_t>(options.reductions + (profile.affineLayouts ? 5 : 0));
        const ptrdiff_t outputLeadingDimension =
            static_cast<ptrdiff_t>(options.rows + (profile.affineLayouts ? 7 : 0));
        const ptrdiff_t inputOffset = profile.affineLayouts ? 2 : 0;
        const ptrdiff_t outputOffset = profile.affineLayouts ? 3 : 0;
        const Layout aLayout(Shape{options.rows, options.reductions}, {1, aLeadingDimension},
                             inputOffset);
        const Layout bLayout(Shape{options.reductions, options.columns}, {1, bLeadingDimension},
                             inputOffset);
        const Layout outputLayout(Shape{options.rows, options.columns}, {1, outputLeadingDimension},
                                  outputOffset);
        const Tensor a = makeMatrix(profile.inputType, aLayout, 1, false);
        const Tensor b = makeMatrix(profile.inputType, bLayout, 2, false);
        const Tensor output(profile.outputType, outputLayout);
        GemmTestOptions requestOptions(profile.accumulatorType);

        if (profile.blockScaled) {
            constexpr size_t blockSize = 32;
            if (options.reductions % blockSize != 0)
                throw std::runtime_error("MX profiles require K divisible by 32.");
            const size_t reductionBlocks = options.reductions / blockSize;
            requestOptions.blockScaleA =
                MatmulBlockScale{makeBlockScales(options.rows, reductionBlocks, 3), blockSize};
            requestOptions.blockScaleB =
                MatmulBlockScale{makeBlockScales(options.columns, reductionBlocks, 4), blockSize};
        }
        GemmTestCase request(a, b, output, requestOptions);
        roc::hostnumerics::detail::bindIndices(request, output.shape(), selection,
                                               LastDimensionFastest{});

        const GemmBackend backend = options.backend;
        GemmTestRunInfo runInfo;
        for (size_t iteration = 0; iteration < options.warmups; ++iteration)
            runInfo = referenceGemm(request, backend);

        std::vector<double> milliseconds;
        milliseconds.reserve(options.iterations);
        for (size_t iteration = 0; iteration < options.iterations; ++iteration) {
            const auto start = Clock::now();
            runInfo = referenceGemm(request, backend);
            const auto end = Clock::now();
            milliseconds.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }

        const IndexRange validationSelection =
            selection.count() == outputElements && outputElements > 128
                ? primeIndexRange({.logicalElements = outputElements, .requestedElements = 128})
                : selection;
        const Tensor expected(profile.outputType, outputLayout);
        GemmTestOptions expectedOptions = requestOptions;

        GemmTestCase expectedRequest(a, b, expected, expectedOptions);
        roc::hostnumerics::detail::bindIndices(expectedRequest, expected.shape(),
                                               validationSelection, LastDimensionFastest{});
        runScalarOracle(expectedRequest, expected);

        const std::vector<size_t> validationIndices = validationSelection.indices();
        const double tolerance = comparisonTolerance(profile.outputType);
        ComparisonOptions comparisonOptions =
            allCloseComparisonOptions(tolerance, 2.0 * tolerance, false);

        if (!compare(output, expected, comparisonOptions, validationSelection,
                     LastDimensionFastest{})
                 .passed())
            throw std::runtime_error("Benchmark result differs from the scalar oracle.");
        double checksum = 0.0;
        for (const size_t index : validationIndices) {
            const double observed = output.loadAs<double>(
                {index / options.columns, index % options.columns}, floatingConversion);
            checksum += observed;
        }

        const double minimumMs = *std::min_element(milliseconds.begin(), milliseconds.end());
        const double medianMs = median(milliseconds);
        const double meanMs = std::accumulate(milliseconds.begin(), milliseconds.end(), 0.0) /
                              static_cast<double>(milliseconds.size());
        const double operations = 2.0 * static_cast<double>(runInfo.outputElementsCovered) *
                                  static_cast<double>(options.reductions);

        std::cout << std::setprecision(10) << "backend=" << backendName(runInfo.backendUsed)
                  << ",profile=" << options.profile << ",m=" << options.rows
                  << ",n=" << options.columns << ",k=" << options.reductions
                  << ",selected=" << runInfo.outputElementsWritten
                  << ",covered=" << runInfo.outputElementsCovered << ",warmups=" << options.warmups
                  << ",iterations=" << options.iterations << ",min_ms=" << minimumMs
                  << ",median_ms=" << medianMs << ",mean_ms=" << meanMs
                  << ",effective_gflops=" << operations / (medianMs * 1.0e6)
                  << ",checksum=" << checksum << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "hostnumerics-gemm-benchmark: " << error.what() << '\n';
        return 1;
    }
}
