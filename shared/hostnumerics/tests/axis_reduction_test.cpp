// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>

#include <roc/hostnumerics/axis_reduction.hpp>

namespace roc::hostnumerics {
namespace {
constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                             IntegerOverflow::Identity};

// Tutorial: reduce rows, retaining the column axis for broadcasting.
TEST(AxisReduction, RowStatistics) {
    const Tensor x =
        Tensor::copyNativeValues<double>(Shape{2, 3}, std::array{-3., -4., -2., 1., 2., 4.});
    const Tensor peak = maximum(x, 1, true);
    EXPECT_EQ(peak.shape(), (Shape{2, 1}));
    EXPECT_EQ(peak.broadcastTo(x.shape()).loadAs<double>({0, 2}, conversion), -2.);
    EXPECT_EQ(sum(x, 1).loadAs<double>({1}, conversion), 7.);
    EXPECT_DOUBLE_EQ(mean(x, 1).loadAs<double>({1}, conversion), 7. / 3.);
}

TEST(AxisReduction, EmptySlicesDifferFromEmptyOutput) {
    // No input address is valid, even though each row has an output.
    const Tensor x(ScalarType::Float32, Layout(Shape{2, 0}, {-1, 1}, -1));
    EXPECT_EQ(sum(x, 1).loadAs<float>({0}, conversion), 0.f);
    EXPECT_EQ(maximum(x, 0).elementCount(), 0u);
    EXPECT_THROW((void)maximum(x, 1), std::runtime_error);
    EXPECT_THROW((void)mean(x, 1), std::runtime_error);
    EXPECT_THROW((void)sum(x, 2), std::runtime_error);
}
}  // namespace
}  // namespace roc::hostnumerics
