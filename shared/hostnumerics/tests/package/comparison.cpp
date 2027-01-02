// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <span>

#include <roc/hostnumerics/comparison.hpp>

TEST(Package, Comparison) {
    using namespace roc::hostnumerics;

    const std::array<float, 3> observed{1.0f, 2.0f, 3.0f};
    const std::array<float, 3> expected{1.0f, 2.0f, 4.0f};
    const auto actual = Tensor::copyNativeStorage(std::span<const float>(observed));
    const auto reference = Tensor::copyNativeStorage(std::span<const float>(expected));
    const auto options = nearComparisonOptions(0.25);
    const ComparisonReport result = compare(actual, reference, options);
    EXPECT_FALSE(result.passed());
    EXPECT_EQ(result.mismatches, 1);

    const auto tolerance =
        findAllCloseTolerance(actual, reference, std::array{0.25, 1.0}, std::array{0.0}, options);
    ASSERT_TRUE(tolerance);
    EXPECT_EQ(tolerance->absolute, 1.0);
    EXPECT_EQ(tolerance->relative, 0.0);
}
