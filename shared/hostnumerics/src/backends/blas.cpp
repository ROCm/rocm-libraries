// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cblas.h>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <roc/hostnumerics/backends/blas.hpp>
#include <roc/hostnumerics/expected.hpp>

#include "detail/checked_arithmetic.hpp"
#include "detail/gemm_invocation.hpp"
#include "detail/gemm_operand.hpp"
#include "detail/operation_conversion.hpp"
#include "detail/tensor_conversion.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics {
namespace {
struct BlasLayout {
    CBLAS_TRANSPOSE transpose;
    int leadingDimension;
};

// A missing layout means this matrix needs a compact accumulator-typed buffer.
struct BlasPlan {
    bool rowMajor;
    std::optional<BlasLayout> a;
    std::optional<BlasLayout> b;
    std::optional<int> outputStride;
    void (*run)(const GemmInvocation&, const BlasPlan&);

    bool preferred(const GemmInvocation& problem) const {
        if (problem.d.elementCount() == 0 || problem.a.shape()[1] == 0) return false;
        if (a && b && outputStride) return true;

        // Keep the short-reduction crossover even when BLAS can write D in place.
        // Packing operands can cost more than the blocked product at small K.
        const size_t work =
            detail::saturatedProduct(problem.d.elementCount(), problem.a.shape()[1]);
        constexpr size_t minimumMultiplyAdds = 1'000'000;
        constexpr size_t minimumArithmeticIntensity = 8;
        // Each extent fits a 32-bit int, so four matrix sizes fit in uint64_t.
        const uint64_t packedA = a ? 0 : problem.a.elementCount();
        const uint64_t packedB = b ? 0 : problem.b.elementCount();
        const uint64_t outputCost = 2ULL * problem.d.elementCount();
        return work >= minimumMultiplyAdds &&
               work / minimumArithmeticIntensity >= packedA + packedB + outputCost;
    }
};

template <typename T>
std::optional<int> leadingDimension(const Tensor& matrix, bool rowMajor) {
    if (matrix.type() != nativeScalarType<T>) return std::nullopt;
    if (reinterpret_cast<uintptr_t>(matrix.rawEncodedBackingStorage().data()) % alignof(T) != 0)
        return std::nullopt;
    const size_t inner = rowMajor ? 1 : 0;
    const ptrdiff_t stride = matrix.layout().strides()[1 - inner];
    if (matrix.layout().strides()[inner] != 1 ||
        stride < static_cast<ptrdiff_t>(matrix.shape()[inner]) ||
        stride > std::numeric_limits<int>::max())
        return std::nullopt;
    return static_cast<int>(stride);
}

template <typename T>
T* matrixData(const Tensor& matrix) {
    // Tensor construction checks the addressed bytes, including the offset of a subview.
    static_assert(sizeof(T) * 8 == scalarTypeInfo(nativeScalarType<T>).storageBits);
    const auto offset = static_cast<size_t>(matrix.layout().offset()) * sizeof(T);
    return reinterpret_cast<T*>(matrix.rawEncodedBackingStorage().data() + offset);
}

void convertMatrix(const Tensor& source, const Tensor& destination) {
    const detail::TensorConversion conversion(source, destination,
                                              detail::operationStoreOptions(destination.type()));
    detail::forEachParallelIndex(conversion.blockCount(), conversion.elementCount(),
                                 conversion.canParallelize(), 500'000,
                                 [&](size_t block) { conversion.copyBlock(block); });
}

template <typename Accumulator>
Tensor materializeOperand(const Tensor& operand, const std::optional<ScalarType>& computeType,
                          std::span<const Tensor> preQuantizationScales, bool conjugate,
                          MathMode mathMode) {
    using namespace detail;
    Tensor output = Tensor::allocateUninitialized(
        nativeScalarType<Accumulator>, Layout::contiguousFirstDimensionFastest(operand.shape()));
    if (!conjugate &&
        !requiresGemmOperandTransform(operand.type(), computeType, nativeScalarType<Accumulator>,
                                      preQuantizationScales, mathMode)) {
        convertMatrix(operand, output);
        return output;
    }
    const GemmOperandReader<Accumulator> input(operand, computeType, preQuantizationScales,
                                               conjugate, mathMode);
    const auto values = std::span(matrixData<Accumulator>(output), output.elementCount());
    const size_t rows = operand.shape()[0];
    const size_t columns = operand.shape()[1];
    // Each block writes a contiguous part of one BLAS column. Tall columns can use several workers.
    constexpr size_t rowsPerBlock = 4096;
    const size_t rowBlocks = detail::ceilDivide(rows, rowsPerBlock);
    forEachParallelIndex(rowBlocks * columns, values.size(), true, 500'000, [&](size_t block) {
        const size_t column = block / rowBlocks;
        const size_t row = (block % rowBlocks) * rowsPerBlock;
        const size_t count = std::min(rowsPerBlock, rows - row);
        input.loadBlock(row, column, count, 1, values.subspan(column * rows + row, count),
                        std::multiplies<>{});
    });
    return output;
}

template <typename T>
void runBlas(const GemmInvocation& problem, const BlasPlan& plan) {
    if (problem.d.elementCount() == 0) return;
    const int m = static_cast<int>(problem.a.shape()[0]);
    const int n = static_cast<int>(problem.b.shape()[1]);
    const int k = static_cast<int>(problem.a.shape()[1]);
    if (k == 0) {
        convertMatrix(Tensor(T{0}).broadcastTo(problem.d.shape()), problem.d);
        return;
    }

    const Tensor a = plan.a ? problem.a
                            : materializeOperand<T>(problem.a, problem.computeTypeA,
                                                    problem.preQuantizationScalesA,
                                                    problem.conjugateA, problem.mathMode);
    const Tensor b = plan.b ? problem.b
                            : materializeOperand<T>(problem.b, problem.computeTypeB,
                                                    problem.preQuantizationScalesB,
                                                    problem.conjugateB, problem.mathMode);
    const Tensor d =
        plan.outputStride
            ? problem.d
            : Tensor::allocateUninitialized(
                  nativeScalarType<T>, Layout::contiguousFirstDimensionFastest(problem.d.shape()));

    // Packed operands are column-major regardless of D's order.
    const auto order = plan.rowMajor ? CblasRowMajor : CblasColMajor;
    const auto packed = plan.rowMajor ? CblasTrans : CblasNoTrans;
    const auto left = plan.a.value_or(BlasLayout{packed, m});
    const auto right = plan.b.value_or(BlasLayout{packed, k});
    const int ldc = plan.outputStride.value_or(m);
    const auto call = [&](auto gemm, auto alpha, auto beta) {
        gemm(order, left.transpose, right.transpose, m, n, k, alpha, matrixData<T>(a),
             left.leadingDimension, matrixData<T>(b), right.leadingDimension, beta,
             matrixData<T>(d), ldc);
    };
    const T one{1};
    const T zero{0};
    if constexpr (std::is_same_v<T, float>)
        call(cblas_sgemm, one, zero);
    else if constexpr (std::is_same_v<T, double>)
        call(cblas_dgemm, one, zero);
    else if constexpr (std::is_same_v<T, std::complex<float>>)
        call(cblas_cgemm, &one, &zero);
    else
        call(cblas_zgemm, &one, &zero);

    if (!plan.outputStride) convertMatrix(d, problem.d);
}

template <typename T>
BlasPlan planFor(const GemmInvocation& problem) {
    auto outputStride = leadingDimension<T>(problem.d, false);
    bool rowMajor = false;
    if (!outputStride) {
        outputStride = leadingDimension<T>(problem.d, true);
        rowMajor = outputStride.has_value();
    }
    const auto inputLayout = [&](const Tensor& input, std::optional<ScalarType> computeType,
                                 std::span<const Tensor> scales,
                                 bool conjugate) -> std::optional<BlasLayout> {
        if (detail::requiresGemmOperandTransform(input.type(), computeType, problem.accumulatorType,
                                                 scales, problem.mathMode))
            return std::nullopt;
        if (!conjugate) {
            if (auto stride = leadingDimension<T>(input, rowMajor))
                return BlasLayout{CblasNoTrans, *stride};
        }
        if (auto stride = leadingDimension<T>(input, !rowMajor))
            return BlasLayout{conjugate ? CblasConjTrans : CblasTrans, *stride};
        return std::nullopt;
    };
    return {
        .rowMajor = rowMajor,
        .a = inputLayout(problem.a, problem.computeTypeA, problem.preQuantizationScalesA,
                         problem.conjugateA),
        .b = inputLayout(problem.b, problem.computeTypeB, problem.preQuantizationScalesB,
                         problem.conjugateB),
        .outputStride = outputStride,
        .run = runBlas<T>,
    };
}

detail::Expected<BlasPlan, const char*> planBlas(const GemmInvocation& problem) {
    if (problem.blockScaleA || problem.blockScaleB)
        return detail::Unexpected(
            "Transforming BLAS backend cannot preserve block-scale reduction boundaries.");
    if (problem.selection.size() != problem.d.elementCount())
        return detail::Unexpected("Transforming BLAS backend requires complete output selection.");
    constexpr size_t maximum = std::numeric_limits<int>::max();
    if (problem.a.shape()[0] > maximum || problem.a.shape()[1] > maximum ||
        problem.b.shape()[1] > maximum)
        return detail::Unexpected("Transforming BLAS backend dimensions exceed int.");
    switch (problem.accumulatorType) {
        case ScalarType::Float32:
            return planFor<float>(problem);
        case ScalarType::Float64:
            return planFor<double>(problem);
        case ScalarType::ComplexFloat32:
            return planFor<std::complex<float>>(problem);
        case ScalarType::ComplexFloat64:
            return planFor<std::complex<double>>(problem);
        default:
            return detail::Unexpected(
                "Transforming BLAS backend supports F32, F64, C64, and C128 accumulation.");
    }
}
}  // namespace

void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options) {
    const auto all = IndexRange::all(output.elementCount());
    const auto order = Permutation::identity(output.shape().rank());
    matmulIntoWithBlasBackend(a, b, std::move(output), options, all, order);
}

void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options, const IndexRange& indices,
                               const Permutation& order) {
    (void)detail::executeBlasGemm(GemmInvocation(a, b, std::move(output), options, indices, order),
                                  GemmBackend::Automatic);
}
void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options, const std::set<size_t>& indices,
                               const Permutation& order) {
    (void)detail::executeBlasGemm(GemmInvocation(a, b, std::move(output), options, indices, order),
                                  GemmBackend::Automatic);
}

Tensor matmulWithBlasBackend(const Tensor& a, const Tensor& b, ScalarType outputType,
                             const MatmulOptions& options, std::optional<Layout> outputLayout) {
    Tensor output = detail::allocateMatmulOutput(a, b, outputType, outputLayout);
    matmulIntoWithBlasBackend(a, b, output, options);
    return output;
}

detail::GemmSupportInfo detail::queryBlasGemmSupport(const GemmInvocation& problem,
                                                     GemmBackend backend) {
    if (backend != GemmBackend::Blas) return queryGemmSupport(problem, backend);
    if (auto result = checkRuntimeGemm(problem); !result) return result;
    const auto plan = planBlas(problem);
    if (!plan) return {.reason = plan.error()};
    return {.supported = true,
            .reason = {},
            .preferredForAutomaticExecution = plan->preferred(problem)};
}

GemmExecutionInfo detail::executeBlasGemm(const GemmInvocation& problem, GemmBackend backend) {
    if (backend != GemmBackend::Blas && backend != GemmBackend::Automatic)
        return executeGemm(problem, backend);
    if (auto result = checkRuntimeGemm(problem); !result) throw std::runtime_error(result.reason);
    const auto plan = planBlas(problem);
    if (!plan && backend == GemmBackend::Blas) throw std::runtime_error(plan.error());
    if (plan && (backend == GemmBackend::Blas || plan->preferred(problem))) {
        plan->run(problem, *plan);
        return {.backendUsed = GemmBackend::Blas,
                .fallbackReason = std::nullopt,
                .outputElementsWritten = problem.d.elementCount(),
                .outputElementsCovered = problem.d.elementCount()};
    }
    std::optional<std::string> fallbackReason;
    if (!plan) fallbackReason = plan.error();
    auto result = executeValidatedBlockedGemm(problem);
    result.fallbackReason = std::move(fallbackReason);
    return result;
}
}  // namespace roc::hostnumerics
