// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <set>
#include <vector>

#include <roc/hostnumerics/operation_types.hpp>
#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Selects the host implementation strategy. Blocked adapts between direct
// selected-output work and operand-block reuse, but writes only the selected D
// coordinates. Blas delegates to a supplied BLAS implementation.
enum class GemmBackend {
    Automatic,  // Selects between available BLAS and built-in Blocked execution.
    Blocked,    // Uses built-in density-aware blocked or selected-output execution.
    Blas,       // Uses the optional BLAS component's transforming implementation.
};

// Selects when low-precision accumulator types are rounded.
enum class AccumulationRounding {
    TypeDefault,         // Stepwise rounding for F16/BF16 accumulators; full precision otherwise.
    FullPrecision,       // Keeps the host register type through the complete dot product.
    AfterProductAndSum,  // Quantizes every product and accumulated sum.
};

// One real scale per rectangular tile of an operand. At (free, k) the scale is
// scales[free / freeBlockSize, k / blockSize], where free is a row of A or a column of B.
// Both tile sizes must be nonzero. The last tile on either axis can be partial.
// The scale tensor must have exactly the required free-axis extent and may have extra K columns.
struct MatmulBlockScale {
    Tensor scales;
    size_t blockSize;
    size_t freeBlockSize = 1;

    // Operand, tile and result extents are all in [free, K] order. For example, [5, 7]
    // elements in [2, 4] tiles need [3, 2] scales. A zero tile size throws std::runtime_error.
    static std::array<size_t, 2> tileCounts(std::array<size_t, 2> operandExtents,
                                            std::array<size_t, 2> tileExtents);
};

// Numerical and execution policy intrinsic to one matrix multiplication.
struct MatmulOptions {
    explicit MatmulOptions(ScalarType accumulator) : accumulatorType(accumulator) {}

    ScalarType accumulatorType;  // Dot-product arithmetic type.
    AccumulationRounding accumulationRounding = AccumulationRounding::TypeDefault;
    MathMode mathMode = MathMode::Default;  // Operand transform after compute-type quantization.

    // Conjugate each operand and apply its factors in order before converting to
    // its compute type. A complex operand or factor requires a complex accumulator
    // and, when specified, a complex compute type for that operand.
    std::optional<ScalarType> computeTypeA;
    std::optional<ScalarType> computeTypeB;
    std::vector<Tensor> preQuantizationScalesA;  // Ordered factors broadcast to A.
    std::vector<Tensor> preQuantizationScalesB;  // Ordered factors broadcast to B.
    std::optional<MatmulBlockScale> blockScaleA;
    std::optional<MatmulBlockScale> blockScaleB;
    bool conjugateA = false;
    bool conjugateB = false;
};

// Multiply [M, K] by [K, N]. The owning form returns a compact [M, N]
// tensor with the last dimension fastest unless a layout is supplied.
Tensor matmul(const Tensor& a, const Tensor& b, ScalarType outputType, const MatmulOptions& options,
              GemmBackend backend);
Tensor matmul(const Tensor& a, const Tensor& b, ScalarType outputType, const MatmulOptions& options,
              std::optional<Layout> outputLayout, GemmBackend backend);

// Write the complete product into the supplied layout, preserving padding.
// The output must have distinct element offsets and share no storage with inputs or scales.
// With an explicit selection and order, write only the selected coordinates.
void matmulInto(const Tensor& a, const Tensor& b, Tensor output, const MatmulOptions& options,
                GemmBackend backend);
void matmulInto(const Tensor& a, const Tensor& b, Tensor output, const MatmulOptions& options,
                const IndexRange& range, const Permutation& order, GemmBackend backend);
void matmulInto(const Tensor& a, const Tensor& b, Tensor output, const MatmulOptions& options,
                const std::set<size_t>& indices, const Permutation& order, GemmBackend backend);

template <typename Indices>
void matmulInto(const Tensor& a, const Tensor& b, Tensor output, const MatmulOptions& options,
                const Indices& indices, LastDimensionFastest, GemmBackend backend) {
    matmulInto(a, b, output, options, indices, Permutation::identity(output.shape().rank()),
               backend);
}

}  // namespace roc::hostnumerics
