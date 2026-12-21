// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipblaslt/hostnumerics/MatmulValidation.hpp>
#include <roc/hostnumerics/epilogue.hpp>
#include <roc/hostnumerics/gemm.hpp>

#include <gtest/gtest.h>

#include <span>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};
} // namespace

// The FP64 CPU reference must compute in double: a float accumulator gives about 1e-8 relative
// error with non-integer data and alpha, which FP64 results checked at double tolerances fail.
// This follows the reference's composition for alpha != 1: the product in the accumulator type,
// then an epilogue that scales it by alpha. K = 1 and beta = 0, so D = alpha * a * b up to double
// rounding.
TEST(HostUnitMatmulReference, smoke_Fp64GemmKeepsDoublePrecision)
{
    using namespace roc::hostnumerics;

    const ScalarType accumulator = hipblaslt::hostnumerics::referenceAccumulatorType(HIP_R_64F);
    ASSERT_EQ(accumulator, ScalarType::Float64);

    constexpr size_t    m = 4, n = 3, k = 1;
    std::vector<double> aValues(m * k), bValues(k * n);
    for(size_t i = 0; i < m; i++)
        aValues[i] = 0.1 + 1e-3 * double(i);
    for(size_t j = 0; j < n; j++)
        bValues[j] = 0.3 - 1e-3 * double(j);
    const double alphaValue = 0.1;

    const Tensor a = Tensor::copyNativeStorage(Layout::contiguousFirstDimensionFastest(Shape{m, k}),
                                               std::span<const double>(aValues));
    const Tensor b = Tensor::copyNativeStorage(Layout::contiguousFirstDimensionFastest(Shape{k, n}),
                                               std::span<const double>(bValues));

    for(GemmBackend backend : {GemmBackend::Blocked, GemmBackend::Automatic})
    {
        SCOPED_TRACE(static_cast<int>(backend));
        const Layout layout = Layout::contiguousFirstDimensionFastest(Shape{m, n});
        Tensor       product(accumulator, layout);
        matmulInto(a,
                   b,
                   product,
                   MatmulOptions(accumulator),
                   IndexRange::all(product.elementCount()),
                   LastDimensionFastest{},
                   backend);
        EpilogueOptions conversion(accumulator);
        conversion.inputScale = Tensor::scalar(accumulator, alphaValue, truncateAndWrap);
        Tensor d(ScalarType::Float64, layout);
        referenceEpilogueInto(product, {.output = d}, conversion);

        for(size_t j = 0; j < n; j++)
            for(size_t i = 0; i < m; i++)
                EXPECT_DOUBLE_EQ(d.loadAs<double>({i, j}, truncateAndWrap),
                                 alphaValue * aValues[i] * bValues[j])
                    << "i=" << i << " j=" << j;
    }
}

TEST(HostUnitMatmulReference, smoke_WorkspaceFollowsTheReferenceProduct)
{
    using namespace hipblaslt::hostnumerics;

    constexpr size_t m = 5, n = 7, k = 3;
    const auto       final = referenceProduct(k, 1, 0, true, ScalarType::Float32);
    ASSERT_EQ(final, ReferenceProduct::Final);
    const size_t blasElements = m * k + k * n + m * n;
    EXPECT_EQ(referenceWorkspaceBytes(final, m, n, k, ScalarType::Float32),
              blasElements * sizeof(float));
    for(const auto product : {referenceProduct(k, 2, 0, true, ScalarType::Float32),
                              referenceProduct(k, 1, {0, 1}, true, ScalarType::ComplexFloat32),
                              referenceProduct(k, 1, 0, false, ScalarType::Float32),
                              referenceProduct(k, 1, 0, true, ScalarType::Int8)})
    {
        ASSERT_EQ(product, ReferenceProduct::NeedsEpilogue);
        EXPECT_EQ(referenceWorkspaceBytes(product, m, n, k, referenceAccumulatorType(HIP_R_32I)),
                  (blasElements + m * n) * sizeof(double));
    }
    for(const auto product : {referenceProduct(k, 0, 1, true, ScalarType::Float32),
                              referenceProduct(0, 1, 1, true, ScalarType::Float32)})
    {
        ASSERT_EQ(product, ReferenceProduct::Zero);
        EXPECT_EQ(referenceWorkspaceBytes(product, m, n, k, ScalarType::Float32),
                  m * n * sizeof(float));
    }
    EXPECT_EQ(referenceWorkspaceBytes(final, 0, n, k, ScalarType::Float32), 0u);
    EXPECT_EQ(referenceWorkspaceBytes(final, m, 0, k, ScalarType::Float32), 0u);
}
