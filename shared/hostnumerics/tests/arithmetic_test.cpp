// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>

#include <roc/hostnumerics/arithmetic.hpp>

namespace roc::hostnumerics {
namespace {
constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                             IntegerOverflow::Identity};

// Tutorial: a length-two row broadcasts across both rows of the matrix.
TEST(Arithmetic, BroadcastAcrossRows) {
    const Tensor x = Tensor::copyNativeValues<double>(Shape{2, 2}, std::array{1., 4., 9., 16.});
    const Tensor scale = Tensor::copyNativeValues<double>(Shape{2}, std::array{2., 4.});
    const Tensor y = 1.0 / (sqrt(x) * scale + 1.0);
    EXPECT_DOUBLE_EQ(y.loadAs<double>({0, 0}, conversion), 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(y.loadAs<double>({1, 1}, conversion), 1.0 / 17.0);
    EXPECT_DOUBLE_EQ(exp(x - x).loadAs<double>({0, 1}, conversion), 1.0);
}

TEST(Arithmetic, SignedArithmeticWrapsButIntegerDivisionIsNotImplicit) {
    const Tensor x(std::numeric_limits<int32_t>::max());
    EXPECT_EQ((x + 1).item<int32_t>(conversion), std::numeric_limits<int32_t>::min());
    EXPECT_THROW((void)(x / 2), std::runtime_error);
}
}  // namespace
}  // namespace roc::hostnumerics
