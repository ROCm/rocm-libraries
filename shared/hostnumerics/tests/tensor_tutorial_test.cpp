// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <roc/hostnumerics/tensor.hpp>

// Tensor tutorials. Run these examples with --gtest_filter=TensorTutorial.*.

TEST(TensorTutorial, ViewsShareExternalStorage) {
    using namespace roc::hostnumerics;
    // Element access converts with explicit options. These values are exact,
    // so the choices do not affect the results.
    const ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                             IntegerOverflow::ModuloWrap};

    // The caller owns eight floats. The anchor keeps them alive for as long as
    // any Tensor shares them; the Tensor copies nothing.
    auto buffer = std::make_shared<std::vector<float>>(
        std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});
    const std::span<std::byte> bytes = std::as_writable_bytes(std::span(*buffer));

    // A 2x3 matrix starting at element 1 with a row stride of 4, so element 4
    // is padding between the rows:
    //   matrix = [[1, 2, 3],
    //             [5, 6, 7]]
    const Tensor matrix = Tensor::shareExternalMutableBackingStorage(
        ScalarType::Float32, Layout(Shape{2, 3}, {4, 1}, 1), buffer, bytes);
    EXPECT_EQ(matrix.loadAs<float>({1, 0}, conversion), 5.0f);

    // A view with reversed columns starts at the last column of row 0:
    //   reversed = [[3, 2, 1],
    //               [7, 6, 5]]
    const Tensor reversed = matrix.shareStorageWithLayout(Layout(Shape{2, 3}, {4, -1}, 3));
    EXPECT_EQ(reversed.loadAs<float>({0, 0}, conversion), 3.0f);

    // Transpose the matrix and select its first row, [3, 7]. Neither
    // operation copies values, even with the gaps and negative stride.
    const Tensor transposed = reversed.permute(Permutation{1, 0});
    const Tensor row = transposed.select(0, 0);
    EXPECT_EQ(row.layout(), Layout(Shape{2}, {4}, 3));
    EXPECT_EQ(row.loadAs<float>({0}, conversion), 3.0f);

    // Writes through any view reach the shared storage.
    row.storeFrom({1}, 70.0f, conversion);
    EXPECT_EQ(reversed.loadAs<float>({1, 0}, conversion), 70.0f);
    EXPECT_EQ((*buffer)[7], 70.0f);
    EXPECT_EQ(matrix.loadAs<float>({1, 2}, conversion), 70.0f);

    // deepCopy duplicates the backing storage, including the padding element.
    const Tensor copy = matrix.deepCopy();
    copy.storeFrom({0, 0}, -1.0f, conversion);
    EXPECT_EQ((*buffer)[1], 1.0f);

    // Releasing the caller's handle leaves the storage alive through the Tensors.
    buffer.reset();
    EXPECT_EQ(reversed.loadAs<float>({0, 2}, conversion), 1.0f);
}

TEST(TensorTutorial, ConvertWithExplicitOptions) {
    using namespace roc::hostnumerics;
    const Tensor source = Tensor::copyNativeValues<float>(
        Shape{2, 2}, std::array<float, 4>{1.0625f, 1000.0f, -2.5f, 300.0f});

    // Integer rounding and overflow are required. Floating destinations use the
    // defaulted choices: round to nearest even, and E4M3 clamps to 448 because
    // it has no infinity.
    const ScalarConversionOptions saturate{IntegerRounding::NearestEven, IntegerOverflow::Saturate};

    // The destination layout stores the first dimension fastest, so the bytes
    // hold (0, 0), (1, 0), (0, 1), (1, 1). 1.0625 is halfway between 1 (0x38)
    // and 1.125 and rounds to the even code; 300 rounds to 288 (0x79).
    const Tensor fp8 = source.copyConvertedTo(
        ScalarType::Float8E4M3, Layout::contiguousFirstDimensionFastest(Shape{2, 2}), saturate);
    const std::array<uint8_t, 4> fp8Bytes{0x38, 0xc2, 0x7e, 0x79};
    EXPECT_TRUE(
        std::ranges::equal(fp8.rawEncodedBackingStorage(), std::as_bytes(std::span(fp8Bytes))));

    // The integer options decide out-of-range values: saturation clamps 1000 to
    // 127, while wrapping keeps it modulo 256, giving 1000 - 1024 = -24.
    // Nearest-even rounding takes -2.5 to -2.
    const Tensor saturated = source.copyConvertedTo(ScalarType::Int8, saturate);
    EXPECT_EQ(saturated.loadAs<int>({0, 1}, saturate), 127);
    EXPECT_EQ(saturated.loadAs<int>({1, 0}, saturate), -2);

    const ScalarConversionOptions wrap{IntegerRounding::TowardZero, IntegerOverflow::ModuloWrap};
    const Tensor wrapped = source.copyConvertedTo(ScalarType::Int8, wrap);
    EXPECT_EQ(wrapped.loadAs<int>({0, 1}, wrap), -24);
    EXPECT_EQ(wrapped.loadAs<int>({1, 1}, wrap), 44);
}

TEST(TensorTutorial, BroadcastTwoInputsToACommonShape) {
    using namespace roc::hostnumerics;
    const ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                             IntegerOverflow::ModuloWrap};

    // An elementwise operation on a column of row offsets and a row of column
    // values. Trailing axes are aligned, so the row's single axis pairs with
    // the column's second axis, and each extent of one stretches to match.
    const Tensor column =
        Tensor::copyNativeValues<float>(Shape{2, 1}, std::array<float, 2>{10.0f, 20.0f});
    const Tensor row =
        Tensor::copyNativeValues<float>(Shape{3}, std::array<float, 3>{1.0f, 2.0f, 3.0f});
    const Shape common = broadcastShapes(column.shape(), row.shape());
    EXPECT_EQ(common, (Shape{2, 3}));

    // broadcastTo returns views with stride zero on the stretched axes, so
    // both inputs can be read at every output coordinate without copying.
    const Tensor columnView = column.broadcastTo(common);
    const Tensor rowView = row.broadcastTo(common);
    Tensor sum(ScalarType::Float32, common);
    common.forEachCoordinateLastDimensionFastest([&](std::span<const size_t> coordinates) {
        sum.storeFrom(coordinates,
                      columnView.loadAs<float>(coordinates, conversion) +
                          rowView.loadAs<float>(coordinates, conversion),
                      conversion);
    });

    //   sum = [[11, 12, 13],
    //          [21, 22, 23]]
    EXPECT_EQ(sum.loadAs<float>({0, 2}, conversion), 13.0f);
    EXPECT_EQ(sum.loadAs<float>({1, 0}, conversion), 21.0f);

    // Each axis pair must be equal or contain a one. A (2, 1) column and a
    // length-4 row are compatible, but a length-3 row and a (2, 2) matrix are
    // not.
    EXPECT_EQ(broadcastShapes(column.shape(), Shape{4}), (Shape{2, 4}));
    EXPECT_THROW((void)broadcastShapes(Shape{3}, Shape{2, 2}), std::runtime_error);
}
