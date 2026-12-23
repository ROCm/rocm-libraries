// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/layout.hpp>
#include <roc/hostnumerics/scalar_type.hpp>
#include <roc/hostnumerics/shape.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
namespace {
TEST(Comparison, WideIntegerSentinelsRejectAnAdjacentStoredValue) {
    const auto check = []<typename T>(T sentinel, T overwritten) {
        const std::array values{sentinel, overwritten};
        const auto bytes = std::as_bytes(std::span(values));
        const auto range =
            checkUnwrittenSentinel(nativeScalarType<T>, bytes, 0, 2, SentinelRegion::Before, 0);
        EXPECT_EQ(range.mismatches, 1u);
        const auto tensor =
            Tensor::copyNativeStorage(Layout(Shape{1}, {1}, 0), std::span<const T>(values));
        const auto holes = checkUnusedTensorStorage(tensor, 2, SentinelRegion::Inside, 0);
        EXPECT_EQ(holes.mismatches, 1u);
    };
    constexpr auto low = std::numeric_limits<int64_t>::lowest();
    constexpr auto high = std::numeric_limits<uint64_t>::max();
    check(low, low + 1);
    check(high, high - 1);
}

TEST(Comparison, PackedIntegerGuardsUseTheirFourBitExtrema) {
    // The low nibble is the signed minimum or unsigned maximum. The high nibble is adjacent.
    for (const auto& [type, code] : {std::pair{ScalarType::Int4, std::byte{0x98}},
                                     std::pair{ScalarType::UInt4, std::byte{0xef}}}) {
        const std::array bytes{code};
        const auto report = checkUnwrittenSentinel(type, bytes, 0, 2, SentinelRegion::Before, 1);
        EXPECT_EQ(report.checked, 2u);
        ASSERT_EQ(report.mismatches, 1u);
        ASSERT_EQ(report.reportedMismatches.size(), 1u);
        EXPECT_EQ(report.reportedMismatches[0].index, 1u);
    }
}

TEST(Comparison, BooleanStorageHasNoDefaultUnwrittenSentinel) {
    const std::array bytes{std::byte{0}, std::byte{1}};
    const auto report =
        checkUnwrittenSentinel(ScalarType::Boolean, bytes, 0, 2, SentinelRegion::Before, 0);
    EXPECT_EQ(report.checked, 2u);
    EXPECT_EQ(report.mismatches, 2u);
}

TEST(Comparison, ComplexSentinelsRequireBothComponentsToBeInfinite) {
    const auto inf = std::numeric_limits<float>::infinity();
    const std::array<std::complex<float>, 3> values{{{inf, -inf}, {inf, 0}, {0, -inf}}};
    const auto report =
        checkUnwrittenSentinel(ScalarType::ComplexFloat32, std::as_bytes(std::span(values)), 0,
                               values.size(), SentinelRegion::After, 2);
    EXPECT_EQ(report.checked, 3u);
    EXPECT_EQ(report.mismatches, 2u);
    ASSERT_EQ(report.reportedMismatches.size(), 2u);
    EXPECT_EQ(report.reportedMismatches[0].index, 1u);
    EXPECT_EQ(report.reportedMismatches[1].index, 2u);
    EXPECT_EQ(report.reportedMismatches[1].region, SentinelRegion::After);
    EXPECT_TRUE(report.reportedMismatches[1].observed.complex);
    EXPECT_EQ(report.reportedMismatches[1].observed.imaginary, -inf);
}

TEST(Comparison, UnusedStorageRequiresDistinctInRangeOffsetsForCompleteCoverage) {
    const std::array<float, 4> storage{};
    const auto tensor = [&](Layout layout) {
        return Tensor::copyNativeStorage(std::move(layout), std::span<const float>(storage));
    };
    constexpr auto region = SentinelRegion::Inside;
    const auto reversed = tensor(Layout(Shape{2, 2}, {1, -2}, 2));
    EXPECT_EQ(checkUnusedTensorStorage(reversed, 4, region, 2).checked, 0u);
    EXPECT_THROW(checkUnusedTensorStorage(reversed, 4, region, 2, std::span<const std::byte>{}),
                 std::runtime_error);

    const auto broadcast = tensor(Layout(Shape{2, 2}, {1, 0}, 0));
    const auto holes = checkUnusedTensorStorage(broadcast, 4, region, 2);
    EXPECT_EQ(holes.checked, 2u);
    ASSERT_EQ(holes.reportedMismatches.size(), 2u);
    EXPECT_EQ(holes.reportedMismatches[0].index, 2u);
    EXPECT_EQ(holes.reportedMismatches[1].index, 3u);

    // Visiting each of the 2^49 logical coordinates would not finish.
    const auto wide = tensor(Layout(Shape{2, size_t{1} << 48}, {1, 0}, 0));
    const auto wideHoles = checkUnusedTensorStorage(wide, 4, region, 2);
    EXPECT_EQ(wideHoles.checked, 2u);
    ASSERT_EQ(wideHoles.reportedMismatches.size(), 2u);
    EXPECT_EQ(wideHoles.reportedMismatches[0].index, 2u);
    EXPECT_EQ(wideHoles.reportedMismatches[1].index, 3u);

    const auto middle = tensor(Layout(Shape{2}, {1}, 1));
    EXPECT_THROW(checkUnusedTensorStorage(middle, 2, region, 2), std::runtime_error);
    const auto ends = checkUnusedTensorStorage(middle, 4, region, 2);
    ASSERT_EQ(ends.reportedMismatches.size(), 2u);
    EXPECT_EQ(ends.reportedMismatches[0].index, 0u);
    EXPECT_EQ(ends.reportedMismatches[1].index, 3u);
}

// Tutorial. Check guarded storage using both the type default and an exact byte.
TEST(SentinelTutorial, DistinguishesNanEncodingsInRangesAndTensorHoles) {
    constexpr std::byte positiveNan{0x7f}, negativeNan{0xff};
    const std::array bytes{negativeNan, negativeNan, positiveNan, positiveNan};
    const std::array expected{positiveNan};
    const auto view =
        Tensor::copyEncodedBackingStorage(ScalarType::Float8E4M3, Layout(Shape{2}, {2}, 0), bytes);
    EXPECT_TRUE(
        checkUnwrittenSentinel(view.type(), bytes, 0, 4, SentinelRegion::Before, 0).passed());
    EXPECT_TRUE(checkUnusedTensorStorage(view, 4, SentinelRegion::Inside, 0).passed());

    const auto range =
        checkUnwrittenSentinel(view.type(), bytes, 0, 4, SentinelRegion::Before, 1, expected);
    EXPECT_EQ(range.checked, 4u);
    EXPECT_EQ(range.mismatches, 2u);
    ASSERT_EQ(range.reportedMismatches.size(), 1u);
    EXPECT_EQ(range.reportedMismatches[0].index, 0u);
    const auto holes = checkUnusedTensorStorage(view, 4, SentinelRegion::Inside, 1, expected);
    EXPECT_EQ(holes.checked, 2u);
    EXPECT_EQ(holes.mismatches, 1u);
    ASSERT_EQ(holes.reportedMismatches.size(), 1u);
    EXPECT_EQ(holes.reportedMismatches[0].index, 1u);
    const std::span<const std::byte> empty;
    EXPECT_THROW(checkUnwrittenSentinel(view.type(), bytes, 0, 0, SentinelRegion::Before, 0, empty),
                 std::runtime_error);
    EXPECT_THROW(checkUnusedTensorStorage(view, 4, SentinelRegion::Inside, 0, empty),
                 std::runtime_error);
    EXPECT_THROW(checkUnwrittenSentinel(view.type(), bytes, 0, 0, SentinelRegion::Before, 0, bytes),
                 std::runtime_error);
}

TEST(Comparison, ExactSentinelsSupportPackedAndMultibyteEncodings) {
    // Four six-bit codes 5, 6, 5, 6. The unused high bits of the supplied code are ignored.
    const std::array packed{std::byte{0x85}, std::byte{0x51}, std::byte{0x18}};
    const std::array code{std::byte{0xc5}};
    const auto defaults =
        checkUnwrittenSentinel(ScalarType::Float6E2M3, packed, 1, 3, SentinelRegion::After, 0);
    EXPECT_EQ(defaults.mismatches, 3u);
    const auto codes = checkUnwrittenSentinel(ScalarType::Float6E2M3, packed, 1, 3,
                                              SentinelRegion::After, 0, code);
    EXPECT_EQ(codes.checked, 3u);
    EXPECT_EQ(codes.mismatches, 2u);
    EXPECT_TRUE(codes.reportedMismatches.empty());

    const std::array<float, 2> zeros{-0.0f, 0.0f};
    const auto bytes = std::as_bytes(std::span(zeros));
    const auto signedZero = checkUnwrittenSentinel(
        ScalarType::Float32, bytes, 0, 2, SentinelRegion::Before, 1, bytes.first(sizeof(float)));
    EXPECT_EQ(signedZero.mismatches, 1u);
    ASSERT_EQ(signedZero.reportedMismatches.size(), 1u);
    EXPECT_EQ(signedZero.reportedMismatches[0].index, 1u);
}

TEST(Comparison, RejectsInvalidTypesAndRangesBeforeReadingStorage) {
    const std::array bytes{std::byte{0}};
    const auto check = [&](ScalarType type, size_t first, size_t count) {
        return checkUnwrittenSentinel(type, bytes, first, count, SentinelRegion::After, 0);
    };
    EXPECT_THROW((void)check(ScalarType::Count, 0, 1), std::runtime_error);
    EXPECT_THROW((void)check(ScalarType::Int4, std::numeric_limits<size_t>::max(), 1),
                 std::runtime_error);
    EXPECT_THROW((void)check(ScalarType::Int4, 1, 2), std::runtime_error);
}
}  // namespace
}  // namespace roc::hostnumerics
