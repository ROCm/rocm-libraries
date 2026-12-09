// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <roc/hostnumerics/periodic_initialization.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace {
using namespace roc::hostnumerics;

std::vector<std::vector<int>> rows(const Tensor& matrix) {
    std::vector<std::vector<int>> result(matrix.shape()[0]);
    for (size_t i = 0; i < result.size(); ++i)
        for (size_t j = 0; j < matrix.shape()[1]; ++j)
            result[i].push_back(matrix.loadAs<int>({i, j}, truncateAndWrap));
    return result;
}

// Tutorial. The 2-D examples documented in periodic_initialization.hpp.
TEST(PeriodicInitialization, TilesTwoDimensionalSeed) {
    const std::array<int32_t, 4> seedValues{1, 2, 3, 4};
    const Tensor seed = Tensor::copyNativeValues(Shape{2, 2}, std::span<const int32_t>(seedValues));
    const PeriodicInitialization init(seed, Shape{4, 5});

    // Fill the whole logical tensor. The last tile in each row is partial.
    Tensor whole(ScalarType::Int32, Shape{4, 5});
    init.fillInto(whole);
    EXPECT_EQ(rows(whole), (std::vector<std::vector<int>>{
                               {1, 2, 1, 2, 1},
                               {3, 4, 3, 4, 3},
                               {1, 2, 1, 2, 1},
                               {3, 4, 3, 4, 3},
                           }));

    // A region can start anywhere inside a tile.
    Tensor square(ScalarType::Int32, Shape{2, 2});
    init.fillInto(square, std::array<size_t, 2>{1, 1});
    EXPECT_EQ(rows(square), (std::vector<std::vector<int>>{{4, 3}, {2, 1}}));

    Tensor row(ScalarType::Int32, Shape{1, 4});
    init.fillInto(row, std::array<size_t, 2>{3, 1});
    EXPECT_EQ(rows(row), (std::vector<std::vector<int>>{{4, 3, 4, 3}}));

    Tensor column(ScalarType::Int32, Shape{3, 1});
    init.fillInto(column, std::array<size_t, 2>{1, 4});
    EXPECT_EQ(rows(column), (std::vector<std::vector<int>>{{3}, {1}, {3}}));

    // The region must fit inside the logical shape {4, 5}.
    EXPECT_THROW(init.fillInto(square, std::array<size_t, 2>{3, 0}), std::runtime_error);
}

// Tutorial. Assemble the same values in one tensor or in independent chunks.
TEST(PeriodicInitialization, MultidimensionalChunksAndSnapshot) {
    // Snapshot the logical elements of a seed with gaps and a reversed axis.
    Tensor seed(ScalarType::Int32, Layout(Shape{2, 3, 2}, {19, 5, -1}, 1));
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 3; ++j)
            for (size_t k = 0; k < 2; ++k)
                seed.storeFrom({i, j, k}, int(100 * i + 10 * j + k), truncateAndWrap);
    PeriodicInitialization init(seed, Shape{5, 7, 3});
    // Both the original seed and the returned copy can be edited independently.
    seed.storeFrom({1, 2, 1}, -123, truncateAndWrap);
    Tensor exposedCopy = init.copySeedTile();
    exposedCopy.storeFrom({1, 2, 1}, -456, truncateAndWrap);
    PeriodicInitialization copied = init;
    EXPECT_EQ(copied.seedStorageBytes(), 12 * sizeof(int32_t));

    Tensor whole(ScalarType::Int32, Shape{5, 7, 3});
    init.fillInto(whole);
    // Deliberately visit chunks backwards, with boundaries through the periods.
    for (size_t i : {size_t(3), size_t(0)}) {
        const size_t rows = i == 3 ? 2 : 3;
        Tensor chunk(ScalarType::Int32, Layout(Shape{rows, 7, 3}, {1, 4, 31}, 2));
        std::fill(chunk.rawEncodedBackingStorage().begin(), chunk.rawEncodedBackingStorage().end(),
                  std::byte{0xa5});
        copied.fillInto(chunk, std::array<size_t, 3>{i, 0, 0});
        EXPECT_EQ(chunk.rawEncodedBackingStorage()[0], std::byte{0xa5});
        for (size_t x = 0; x < rows; ++x)
            for (size_t y = 0; y < 7; ++y)
                for (size_t z = 0; z < 3; ++z) {
                    const int expected = int(100 * ((i + x) % 2) + 10 * (y % 3) + z % 2);
                    EXPECT_EQ(chunk.loadAs<int>({x, y, z}, truncateAndWrap), expected);
                    EXPECT_EQ(whole.loadAs<int>({i + x, y, z}, truncateAndWrap), expected);
                }
    }
}

TEST(PeriodicInitialization, PreservesEveryScalarEncodingAndPadding) {
    for (int t = 0; t < static_cast<int>(ScalarType::Count); ++t) {
        const auto type = static_cast<ScalarType>(t);
        const auto bits = scalarTypeInfo(type).storageBits;
        SCOPED_TRACE(t);
        Tensor seed(type, Shape{2});
        auto storage = seed.rawEncodedBackingStorage();
        for (size_t i = 0; i < storage.size(); ++i) storage[i] = std::byte((i * 73 + 0xab) & 0xff);
        const std::vector<std::byte> original(storage.begin(), storage.end());
        PeriodicInitialization init(seed, Shape{7});
        // Odd element offset and stride exercise packed values sharing bytes.
        Tensor output(type, Layout(Shape{5}, {2}, 1));
        std::fill(output.rawEncodedBackingStorage().begin(),
                  output.rawEncodedBackingStorage().end(), std::byte{0xa5});
        init.fillInto(output, std::array<size_t, 1>{1});
        const auto actual = output.rawEncodedBackingStorage();
        for (size_t b = 0; b < actual.size() * 8; ++b) {
            const size_t element = b / bits;
            const bool written = element >= 1 && element <= 9 && element % 2 == 1;
            const size_t sourceBit = (((element - 1) / 2 + 1) % 2) * bits + b % bits;
            const unsigned expected =
                written
                    ? (std::to_integer<unsigned>(original[sourceBit / 8]) >> (sourceBit % 8)) & 1
                    : (0xa5U >> (b % 8)) & 1;
            EXPECT_EQ((std::to_integer<unsigned>(actual[b / 8]) >> (b % 8)) & 1, expected);
        }
    }
}

TEST(PeriodicInitialization, ScalarEmptyAndOversizedPeriods) {
    const PeriodicInitialization scalar(Tensor(3.25), Shape{});
    Tensor scalarResult(ScalarType::Float64, Shape{});
    scalar.fillInto(scalarResult);
    EXPECT_EQ(scalarResult.item<double>(truncateAndWrap), 3.25);

    const PeriodicInitialization empty(Tensor(ScalarType::Int4, Shape{0, 2}), Shape{0, 9});
    Tensor emptyResult(ScalarType::Int4, Shape{0, 3});
    EXPECT_NO_THROW(empty.fillInto(emptyResult, std::array<size_t, 2>{0, 6}));

    Tensor seed(ScalarType::Int32, Shape{5});
    seed.storeFrom({1}, 17, truncateAndWrap);
    PeriodicInitialization largePeriod(seed, Shape{2});
    Tensor result(ScalarType::Int32, Shape{1});
    largePeriod.fillInto(result, std::array<size_t, 1>{1});
    EXPECT_EQ(result.loadAs<int>({0}, truncateAndWrap), 17);
}

TEST(PeriodicInitialization, RejectsInvalidRegionsBeforeWriting) {
    EXPECT_THROW((PeriodicInitialization(Tensor(1), Shape{1})), std::runtime_error);
    EXPECT_THROW((PeriodicInitialization(Tensor(ScalarType::Int32, Shape{0}), Shape{2})),
                 std::runtime_error);
    const std::array<int32_t, 4> seedValues{11, 12, 13, 14};
    const Tensor seed = Tensor::copyNativeValues(Shape{2, 2}, std::span<const int32_t>(seedValues));
    PeriodicInitialization init(seed, Shape{7, 9});

    const auto fillSentinel = [](const Tensor& tensor) {
        const auto storage = tensor.rawEncodedBackingStorage();
        std::fill(storage.begin(), storage.end(), std::byte{0xa5});
        return std::vector<std::byte>(storage.begin(), storage.end());
    };
    const auto bytesOf = [](const Tensor& tensor) {
        const auto storage = tensor.rawEncodedBackingStorage();
        return std::vector<std::byte>(storage.begin(), storage.end());
    };

    Tensor output(ScalarType::Int32, Shape{3, 3});
    const auto expectedOutput = fillSentinel(output);
    EXPECT_THROW(init.fillInto(output, std::array<size_t, 2>{5, 0}), std::runtime_error);
    EXPECT_EQ(bytesOf(output), expectedOutput);
    EXPECT_THROW(
        init.fillInto(output, std::array<size_t, 2>{0, std::numeric_limits<size_t>::max()}),
        std::runtime_error);
    EXPECT_EQ(bytesOf(output), expectedOutput);
    EXPECT_THROW(init.fillInto(output, std::array<size_t, 1>{0}), std::runtime_error);
    EXPECT_EQ(bytesOf(output), expectedOutput);

    Tensor wrongType(ScalarType::Float32, Shape{3, 3});
    const auto expectedWrongType = fillSentinel(wrongType);
    EXPECT_THROW(init.fillInto(wrongType), std::runtime_error);
    EXPECT_EQ(bytesOf(wrongType), expectedWrongType);

    Tensor aliased(ScalarType::Int32, Layout(Shape{3, 3}, {1, 1}, 0));
    const auto expectedAliased = fillSentinel(aliased);
    EXPECT_THROW(init.fillInto(aliased), std::runtime_error);
    EXPECT_EQ(bytesOf(aliased), expectedAliased);
}
}  // namespace
