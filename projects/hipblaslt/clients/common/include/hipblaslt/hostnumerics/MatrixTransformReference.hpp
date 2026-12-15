// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Product-private hipBLASLt adapter.

#include <complex>
#include <hipblaslt/hostnumerics/Types.hpp>
#include <optional>
#include <ostream>
#include <roc/hostnumerics/arithmetic.hpp>
#include <roc/hostnumerics/comparison.hpp>
#include <stdexcept>

namespace hipblaslt::hostnumerics
{
    using ::roc::hostnumerics::ComparisonOptions;
    using ::roc::hostnumerics::ComparisonReport;
    using ::roc::hostnumerics::Shape;

    inline void reportMatrixTransformMismatches(std::ostream&           output,
                                                const ComparisonReport& comparison)
    {
        output << "MatrixTransform " << formatComparisonReport(comparison);
    }

    inline Layout matrixTransformLayout(size_t    rows,
                                        size_t    columns,
                                        size_t    batchCount,
                                        ptrdiff_t leadingDimension,
                                        ptrdiff_t batchStride,
                                        bool      rowMajor,
                                        bool      transpose)
    {
        const ptrdiff_t physicalRowStride    = rowMajor ? leadingDimension : 1;
        const ptrdiff_t physicalColumnStride = rowMajor ? 1 : leadingDimension;
        return Layout(Shape{rows, columns, batchCount},
                      {transpose ? physicalColumnStride : physicalRowStride,
                       transpose ? physicalRowStride : physicalColumnStride,
                       batchStride},
                      0);
    }

    inline ComparisonReport referenceMatrixTransform(const Tensor&                observed,
                                                     const std::optional<Tensor>& a,
                                                     const std::optional<Tensor>& b,
                                                     std::complex<double>         alpha,
                                                     std::complex<double>         beta,
                                                     const ComparisonOptions&     comparisonOptions)
    {
        if(scalarTypeInfo(observed.type()).isPacked())
            throw std::runtime_error(
                "MatrixTransform reference does not support packed scalar storage.");

        if(!a && !b)
            throw std::runtime_error("MatrixTransform reference requires A or B.");

        const Tensor& first = a ? *a : *b;
        const Shape   shape = a && b ? broadcastShapes(a->shape(), b->shape()) : first.shape();
        if(shape != observed.shape())
            throw std::runtime_error("MatrixTransform input/output shapes differ.");

        const auto scaled = [](const Tensor& input, std::complex<double> coefficient) {
            if(scalarTypeInfo(input.type()).category == roc::hostnumerics::ScalarCategory::Complex)
                throw std::runtime_error("MatrixTransform requires real inputs.");

            // Widen before scaling, without copying the gaps between rows or batches.
            const Tensor x
                = input.type() == ScalarType::Float32
                      ? input
                      : input.copyConvertedTo(ScalarType::Float32,
                                              Layout::contiguousLastDimensionFastest(input.shape()),
                                              castConversion);
            return coefficient == 1.0 ? x : x * coefficient;
        };

        Tensor expected = scaled(first, a ? alpha : beta);
        if(a && b)
            expected = expected + scaled(*b, beta);
        return compare(observed, expected, comparisonOptions);
    }
} // namespace hipblaslt::hostnumerics
