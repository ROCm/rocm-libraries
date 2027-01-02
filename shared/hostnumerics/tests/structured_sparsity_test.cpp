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
#include <utility>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/structured_sparsity.hpp>
#include <roc/hostnumerics/two_of_four_metadata.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::require;
using roc::hostnumerics::test::requireError;
using roc::hostnumerics::test::truncateAndWrap;

TEST(StructuredSparsity, SliceOrderIsBoundBeforeWritingOutputs) {
    using namespace roc::hostnumerics;

    const StructuredSparsityPattern pattern{
        .axis = 2,
        .groupSize = 4,
        .retainedElements = 2,
        .selection = FixedStructuredSparsitySelection{{0, 2}},
    };
    std::array<float, 24> values;
    values.fill(1.0f);
    const auto input = Tensor::copyNativeValues<float>(Shape{2, 3, 4}, values);
    const StructuredSparseTensor outputs{.pruned = input,
                                         .compressed = Tensor(ScalarType::Float32, Shape{2, 3, 2})};
    const StructuredSparsitySliceRange secondLine{.firstSlice = 1, .sliceCount = 1};

    EXPECT_THROW(
        applyStructuredSparsityInto(input, outputs, pattern, Permutation{0, 1}, secondLine),
        std::runtime_error);
    EXPECT_EQ(input.loadAs<float>({0, 1, 1}, truncateAndWrap), 1.0f);
    EXPECT_EQ(input.loadAs<float>({1, 0, 1}, truncateAndWrap), 1.0f);

    applyStructuredSparsityInto(input, outputs, pattern, Permutation::identity(3), secondLine);
    EXPECT_EQ(input.loadAs<float>({0, 1, 1}, truncateAndWrap), 0.0f);
    EXPECT_EQ(input.loadAs<float>({1, 0, 1}, truncateAndWrap), 1.0f);

    applyStructuredSparsityInto(input, outputs, pattern, Permutation{1, 2, 0}, secondLine);
    EXPECT_EQ(input.loadAs<float>({1, 0, 1}, truncateAndWrap), 0.0f);
}

TEST(Operations, StructuredSparsity) {
    using namespace roc::hostnumerics;

    for (ScalarType type :
         {ScalarType::E4M3, ScalarType::E5M3, ScalarType::E8M0, ScalarType::E8M0Zero}) {
        StructuredSparsityPattern pattern{
            .axis = 0,
            .groupSize = 4,
            .retainedElements = 2,
            .selection = FixedStructuredSparsitySelection{{0, 2}},
        };
        for (size_t elements : {size_t{0}, size_t{4}}) {
            requireError(
                [&] {
                    (void)applyStructuredSparsity(Tensor(type, Shape{elements}), pattern,
                                                  Permutation::identity(1), {});
                },
                "Structured sparsity accepted an unsupported unsigned floating-point input.");
        }
    }

    std::array<float, 20> inputStorage;
    inputStorage.fill(-99);
    Tensor input =
        Tensor::copyEncodedBackingStorage(ScalarType::Float32, Layout(Shape{2, 8}, {10, 1}, 0),
                                          std::as_writable_bytes(std::span<float>(inputStorage)));
    for (size_t row = 0; row < 2; ++row)
        for (size_t column = 0; column < 8; ++column)
            input.storeFrom({row, column}, static_cast<float>(1 + row * 8 + column),
                            truncateAndWrap);

    std::array<float, 20> prunedStorage;
    prunedStorage.fill(-7);
    Tensor pruned =
        Tensor::copyEncodedBackingStorage(ScalarType::Float32, Layout(Shape{2, 8}, {10, 1}, 0),
                                          std::as_writable_bytes(std::span<float>(prunedStorage)));
    std::array<float, 8> compressedStorage{};
    Tensor compressed = Tensor::copyNativeStorage<float>(
        Layout::contiguousLastDimensionFastest(Shape{2, 4}), std::span<float>(compressedStorage));
    std::array<uint8_t, 8> indexStorage{};
    Tensor retainedIndices = Tensor::copyNativeStorage<uint8_t>(
        Layout::contiguousLastDimensionFastest(Shape{2, 4}), std::span<uint8_t>(indexStorage));

    const auto matrixOrder = Permutation::identity(input.shape().rank());
    StructuredSparsityPattern pattern{
        .axis = 1,
        .groupSize = 4,
        .retainedElements = 2,
        .selection = FixedStructuredSparsitySelection{{1, 3}},
    };
    applyStructuredSparsityInto(
        input, {.pruned = pruned, .compressed = compressed, .retainedIndices = retainedIndices},
        pattern, matrixOrder, {});

    for (size_t row = 0; row < 2; ++row) {
        for (size_t group = 0; group < 2; ++group) {
            const size_t inputBase = group * 4;
            const size_t compressedBase = group * 2;
            require(pruned.loadAs<float>({row, inputBase}, truncateAndWrap) == 0 &&
                        pruned.loadAs<float>({row, inputBase + 1}, truncateAndWrap) ==
                            input.loadAs<float>({row, inputBase + 1}, truncateAndWrap) &&
                        pruned.loadAs<float>({row, inputBase + 2}, truncateAndWrap) == 0 &&
                        pruned.loadAs<float>({row, inputBase + 3}, truncateAndWrap) ==
                            input.loadAs<float>({row, inputBase + 3}, truncateAndWrap),
                    "Structured sparsity pruned output mismatch.");
            require(compressed.loadAs<float>({row, compressedBase}, truncateAndWrap) ==
                            input.loadAs<float>({row, inputBase + 1}, truncateAndWrap) &&
                        compressed.loadAs<float>({row, compressedBase + 1}, truncateAndWrap) ==
                            input.loadAs<float>({row, inputBase + 3}, truncateAndWrap),
                    "Structured sparsity compressed output mismatch.");
            require(retainedIndices.loadAs<uint8_t>({row, compressedBase}, truncateAndWrap) == 1 &&
                        retainedIndices.loadAs<uint8_t>({row, compressedBase + 1},
                                                        truncateAndWrap) == 3,
                    "Structured sparsity retained-index output mismatch.");
        }
    }

    Tensor metadata(ScalarType::UInt8, Shape{2, 1});
    encodeTwoOfFourMetadataInto(retainedIndices, metadata, 1);
    require(metadata.loadAs<uint8_t>({0, 0}, truncateAndWrap) == 0xdd &&
                metadata.loadAs<uint8_t>({1, 0}, truncateAndWrap) == 0xdd,
            "Two-of-four metadata encoding mismatch.");

    Tensor fusedPruned(ScalarType::Float32, Shape{2, 8});
    Tensor fusedCompressed(ScalarType::Float32, Shape{2, 4});
    Tensor fusedMetadata(ScalarType::UInt8, Shape{2, 1});
    const StructuredSparseTensor fusedOutputs{
        .pruned = fusedPruned,
        .compressed = fusedCompressed,
        .twoOfFourMetadata = fusedMetadata,
    };
    applyStructuredSparsityInto(input, fusedOutputs, pattern, matrixOrder,
                                {.firstSlice = 0, .sliceCount = 1});
    applyStructuredSparsityInto(input, fusedOutputs, pattern, matrixOrder,
                                {.firstSlice = 1, .sliceCount = 1});
    require(compare(fusedMetadata, metadata, {}).passed(),
            "Fused structured sparsity metadata mismatch.");

    // Without a slice count, a range extends through the last slice.
    for (const StructuredSparsitySliceRange& range :
         {StructuredSparsitySliceRange{}, StructuredSparsitySliceRange{.sliceCount = 2}}) {
        Tensor rangeMetadata(ScalarType::UInt8, Shape{2, 1});
        applyStructuredSparsityInto(input,
                                    {.pruned = Tensor(ScalarType::Float32, Shape{2, 8}),
                                     .compressed = Tensor(ScalarType::Float32, Shape{2, 4}),
                                     .twoOfFourMetadata = rangeMetadata},
                                    pattern, matrixOrder, range);
        require(compare(rangeMetadata, metadata, {}).passed(),
                "Structured sparsity full slice range mismatch.");
    }
    requireError(
        [&] {
            applyStructuredSparsityInto(input, fusedOutputs, pattern, matrixOrder,
                                        {.firstSlice = 1, .sliceCount = 2});
        },
        "Structured sparsity accepted a slice range beyond the last slice.");

    Tensor inPlace =
        Tensor::copyNativeValues<float>(Shape{8}, std::array<float, 8>{1, 2, 3, 4, 5, 6, 7, 8});
    Tensor inPlaceCompressed(ScalarType::Float32, Shape{4});
    Tensor inPlaceIndices(ScalarType::UInt8, Shape{4});
    pattern.axis = 0;
    pattern.selection = FixedStructuredSparsitySelection{{0, 2}};
    applyStructuredSparsityInto(
        inPlace,
        {.pruned = inPlace, .compressed = inPlaceCompressed, .retainedIndices = inPlaceIndices},
        pattern, Permutation::identity(1), {});
    require(inPlace.loadAs<float>({0}, truncateAndWrap) == 1 &&
                inPlace.loadAs<float>({1}, truncateAndWrap) == 0 &&
                inPlace.loadAs<float>({2}, truncateAndWrap) == 3 &&
                inPlace.loadAs<float>({3}, truncateAndWrap) == 0,
            "In-place structured sparsity mismatch.");

    const std::array<float, 12> ownedValues{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    StructuredSparsityPattern ownedPattern{
        .axis = 0,
        .groupSize = 4,
        .retainedElements = 2,
        .selection = FixedStructuredSparsitySelection{{0, 2}},
    };
    const Tensor ownedInput =
        Tensor::copyNativeValues<float>(Shape{12}, std::span<const float>(ownedValues));
    const StructuredSparseTensor owned =
        applyStructuredSparsity(ownedInput, ownedPattern, Permutation::identity(1),
                                {.retainedIndices = true, .twoOfFourMetadata = true});
    require(
        owned.pruned.layout() == Layout::contiguousLastDimensionFastest(Shape{12}) &&
            owned.compressed.layout() == Layout::contiguousLastDimensionFastest(Shape{6}) &&
            owned.retainedIndices &&
            owned.retainedIndices->layout() == Layout::contiguousLastDimensionFastest(Shape{6}) &&
            owned.twoOfFourMetadata &&
            owned.twoOfFourMetadata->layout() == Layout::contiguousLastDimensionFastest(Shape{2}),
        "Owning structured-sparsity result contract mismatch.");
    require(owned.twoOfFourMetadata->loadAs<uint8_t>({0}, truncateAndWrap) == 0x88 &&
                owned.twoOfFourMetadata->loadAs<uint8_t>({1}, truncateAndWrap) == 0x08,
            "Owning structured-sparsity metadata retained unexpected bits.");

    StructuredSparsityPattern invalidMetadataPattern = ownedPattern;
    invalidMetadataPattern.retainedElements = 1;
    invalidMetadataPattern.selection = FixedStructuredSparsitySelection{{0}};
    bool rejectedBeforeAllocation = false;
    try {
        (void)applyStructuredSparsity(ownedInput, invalidMetadataPattern, Permutation::identity(1),
                                      {.retainedIndices = false, .twoOfFourMetadata = true});
    } catch (const std::runtime_error&) {
        rejectedBeforeAllocation = true;
    }
    require(rejectedBeforeAllocation,
            "Owning structured sparsity accepted an invalid metadata policy.");

    const Tensor ownedMetadata = encodeTwoOfFourMetadata(*owned.retainedIndices, 0);
    require(ownedMetadata.shape() == Shape{2} &&
                ownedMetadata.loadAs<uint8_t>({0}, truncateAndWrap) == 0x88 &&
                ownedMetadata.loadAs<uint8_t>({1}, truncateAndWrap) == 0x08,
            "Owning two-of-four metadata result contract mismatch.");

    for (const auto& [shape, axis] :
         std::array<std::pair<Shape, size_t>, 2>{{{Shape{0, 8}, 0}, {Shape{2, 0}, 1}}}) {
        StructuredSparsityPattern emptyPattern{
            .axis = axis,
            .groupSize = 4,
            .retainedElements = 2,
            .selection = FixedStructuredSparsitySelection{{0, 1}},
        };
        const StructuredSparseTensor empty = applyStructuredSparsity(
            Tensor(ScalarType::Float32, shape), emptyPattern, Permutation::identity(shape.rank()),
            {.retainedIndices = true, .twoOfFourMetadata = true});
        require(empty.pruned.shape() == shape && empty.pruned.elementCount() == 0 &&
                    empty.compressed.elementCount() == 0 && empty.retainedIndices &&
                    empty.retainedIndices->elementCount() == 0 && empty.twoOfFourMetadata &&
                    empty.twoOfFourMetadata->elementCount() == 0,
                "Structured sparsity did not preserve a zero extent as empty work.");
    }

    for (const Shape shape : {Shape{std::numeric_limits<size_t>::max(), 2, 0},
                              Shape{0, std::numeric_limits<size_t>::max(), 2}}) {
        const size_t axis = shape[0] == 0 ? 0 : 2;
        const Layout layout(shape, {0, 0, 0}, 0);
        const Tensor emptyInput(ScalarType::Float32, layout);
        const StructuredSparseTensor outputs{
            .pruned = Tensor(ScalarType::Float32, layout),
            .compressed = Tensor(ScalarType::Float32, layout),
            .retainedIndices = Tensor(ScalarType::UInt8, layout),
            .twoOfFourMetadata = Tensor(ScalarType::UInt8, layout),
        };
        StructuredSparsityPattern emptyPattern{
            .axis = axis,
            .groupSize = 4,
            .retainedElements = 2,
            .selection = FixedStructuredSparsitySelection{{0, 1}},
        };
        applyStructuredSparsityInto(emptyInput, outputs, emptyPattern,
                                    Permutation::identity(shape.rank()), {});
        encodeTwoOfFourMetadataInto(*outputs.retainedIndices, *outputs.twoOfFourMetadata, axis);
        require(outputs.pruned.elementCount() == 0 &&
                    outputs.twoOfFourMetadata->rawEncodedBackingStorage().empty(),
                "Oversized empty structured sparsity must not access storage.");
        requireError(
            [&] {
                applyStructuredSparsityInto(emptyInput, outputs, emptyPattern,
                                            Permutation::identity(shape.rank()),
                                            {.firstSlice = 0, .sliceCount = 1});
            },
            "Oversized empty structured sparsity accepted a nonempty slice range.");
        emptyPattern.selection = FixedStructuredSparsitySelection{{0, 4}};
        requireError(
            [&] {
                applyStructuredSparsityInto(emptyInput, outputs, emptyPattern,
                                            Permutation::identity(shape.rank()), {});
            },
            "Oversized empty structured sparsity skipped pattern validation.");
    }

    const std::array<uint8_t, 2> invalidRetainedValues{2, 1};
    const Tensor invalidRetained = Tensor::copyNativeValues<uint8_t>(
        Shape{2}, std::span<const uint8_t>(invalidRetainedValues));
    rejectedBeforeAllocation = false;
    try {
        (void)encodeTwoOfFourMetadata(invalidRetained, 0);
    } catch (const std::runtime_error&) {
        rejectedBeforeAllocation = true;
    }
    require(rejectedBeforeAllocation,
            "Owning two-of-four metadata accepted invalid retained positions.");

    StructuredSparsityPattern widePattern{
        .axis = 0,
        .groupSize = 257,
        .retainedElements = 1,
        .selection = FixedStructuredSparsitySelection{{0}},
    };
    const StructuredSparseTensor wide = applyStructuredSparsity(
        Tensor(ScalarType::Float32, Shape{257}), widePattern, Permutation::identity(1), {});
    require(wide.compressed.shape() == Shape{1} && !wide.retainedIndices,
            "Structured sparsity imposed the UInt8 index limit without an index output.");

    Tensor overlappingPrunedA(ScalarType::Float32, Layout(Shape{2, 8}, {1, 1}, 0));
    Tensor overlappingPrunedB(ScalarType::Float32, Layout(Shape{2, 8}, {1, 1}, 0));
    Tensor independentCompressedA(ScalarType::Float32, Shape{2, 4});
    Tensor independentCompressedB(ScalarType::Float32, Shape{2, 4});
    StructuredSparsityPattern overlappingPattern{
        .axis = 1,
        .groupSize = 4,
        .retainedElements = 2,
        .selection = FixedStructuredSparsitySelection{{1, 3}},
    };
    applyStructuredSparsityInto(
        input, {.pruned = overlappingPrunedA, .compressed = independentCompressedA},
        overlappingPattern, matrixOrder, {});
    applyStructuredSparsityInto(
        input, {.pruned = overlappingPrunedB, .compressed = independentCompressedB},
        overlappingPattern, matrixOrder, {});
    require(std::ranges::equal(overlappingPrunedA.rawEncodedBackingStorage(),
                               overlappingPrunedB.rawEncodedBackingStorage()) &&
                compare(independentCompressedA, independentCompressedB, {}).passed(),
            "Structured sparsity was nondeterministic for overlapping nonzero strides.");
}
