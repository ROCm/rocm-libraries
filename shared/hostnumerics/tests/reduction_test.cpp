// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/reduction.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::require;
using roc::hostnumerics::test::truncateAndWrap;

TEST(Operations, ReferenceReduction) {
    using namespace roc::hostnumerics;

    std::array<float, 30> storage;
    storage.fill(-1);
    Tensor input = Tensor::copyNativeStorage<float>(Layout(Shape{2, 3, 4}, {15, 5, 1}, 0),
                                                    std::span<float>(storage));
    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t row = 0; row < 3; ++row) {
            for (size_t column = 0; column < 4; ++column)
                input.storeFrom({batch, row, column}, 100 * batch + 10 * row + column,
                                truncateAndWrap);
        }
    }

    Tensor output(ScalarType::Float32, Layout(Shape{3}, {2}, 0));
    referenceSumInto(input, output, {0, 2}, ScalarType::Float32);
    require(
        compare(output,
                Tensor::copyNativeValues<float>(Shape{3}, std::array<float, 3>{412, 492, 572}), {})
            .passed(),
        "Reference reduction result mismatch.");

    const std::array<int32_t, 2> wrappingInputValues{std::numeric_limits<int32_t>::max(), 1};
    const Tensor wrappingSum =
        referenceSum(Tensor::copyNativeStorage<int32_t>(
                         Layout::contiguousLastDimensionFastest(Shape{2}), wrappingInputValues),
                     {0}, ScalarType::Int32, ScalarType::Int32);
    require(wrappingSum.loadAs<int32_t>({}, truncateAndWrap) == std::numeric_limits<int32_t>::min(),
            "Int32 reference reduction did not use defined wrapping arithmetic.");

    Tensor maximumAbsolute(ScalarType::Float32, Shape{});
    referenceMaximumAbsoluteInto(input, maximumAbsolute, ScalarType::Float32);
    require(maximumAbsolute.loadAs<float>({}, truncateAndWrap) == 123.0f,
            "Reference maximum-absolute result mismatch.");

    const Tensor owned = referenceSum(input, {0, 2}, ScalarType::Float32, ScalarType::Float32);
    require(
        owned.layout() == Layout::contiguousLastDimensionFastest(Shape{3}) &&
            owned.type() == ScalarType::Float32 &&
            compare(owned,
                    Tensor::copyNativeValues<float>(Shape{3}, std::array<float, 3>{412, 492, 572}),
                    {})
                .passed(),
        "Owning reference sum result contract mismatch.");

    EXPECT_THROW((void)referenceSum(input, {0, 0}, ScalarType::Float32, ScalarType::Float32),
                 std::runtime_error);

    // The slice origin and the selected axes both contribute to the offset.
    const Tensor reversed = input.shareStorageWithLayout(Layout(input.shape(), {-15, 5, -1}, 18));
    const Tensor reversedOutput(ScalarType::Float32, Layout(Shape{3}, {-2}, 4));
    referenceSumInto(reversed, reversedOutput, {0, 2}, ScalarType::Float32);
    EXPECT_TRUE(compare(reversedOutput, owned, {}).passed());

    // FP32 loses the unit in row order. In column order the large terms cancel first.
    const auto fp32 = ScalarType::Float32;
    const Tensor terms = Tensor::copyNativeValues<float>(
        Shape{2, 2}, std::array<float, 4>{0x1p24f, 1.0f, -0x1p24f, 0.0f});
    EXPECT_EQ(referenceSum(terms, {0, 1}, fp32, fp32).item<float>(truncateAndWrap), 0.0f);
    EXPECT_EQ(referenceSum(terms, {1, 0}, fp32, fp32).item<float>(truncateAndWrap), 1.0f);
    EXPECT_EQ(referenceSum(terms, {0, 1}, fp32, ScalarType::Float64).item<float>(truncateAndWrap),
              1.0f);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Tensor peaks =
        Tensor::copyNativeValues<float>(Shape{2, 2}, std::array<float, 4>{nan, -3.0f, nan, nan});
    const auto maxima =
        referenceReduce(peaks, {1}, ReductionOperation::MaximumAbsolute, fp32, fp32);
    EXPECT_EQ(maxima.loadAs<float>({0}, truncateAndWrap), 3.0f);
    EXPECT_EQ(maxima.loadAs<float>({1}, truncateAndWrap), 0.0f);
    const Tensor empty(fp32, Shape{2, 0});
    referenceSumInto(empty, maxima, {1}, fp32);
    EXPECT_EQ(maxima.loadAs<float>({0}, truncateAndWrap), 0.0f);

    const Tensor ownedMaximum =
        referenceMaximumAbsolute(input, ScalarType::Float32, ScalarType::Float32);
    require(ownedMaximum.shape() == Shape{} &&
                ownedMaximum.layout() == Layout::contiguousLastDimensionFastest(Shape{}) &&
                ownedMaximum.loadAs<float>({}, truncateAndWrap) == 123.0f,
            "Owning reference maximum-absolute result contract mismatch.");
}
