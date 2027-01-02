// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include <roc/hostnumerics/epilogue.hpp>
#include <roc/hostnumerics/reduction.hpp>
#include <roc/hostnumerics/tensor_operations.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::require;
using roc::hostnumerics::test::requireError;
using roc::hostnumerics::test::truncateAndWrap;

namespace {
std::vector<std::byte> copyRawEncodedBackingStorage(const roc::hostnumerics::Tensor& tensor) {
    const std::span<const std::byte> storage = tensor.rawEncodedBackingStorage();
    return {storage.begin(), storage.end()};
}

void requireRawEncodedBackingStorageEquals(const roc::hostnumerics::Tensor& tensor,
                                           std::span<const std::byte> expected,
                                           const char* message) {
    const std::span<const std::byte> actual = tensor.rawEncodedBackingStorage();
    require(actual.size() == expected.size() &&
                std::equal(actual.begin(), actual.end(), expected.begin()),
            message);
}
}  // namespace

TEST(Operations, ReferenceOperationAliasing) {
    using namespace roc::hostnumerics;

    Tensor arithmeticInPlace =
        Tensor::copyNativeValues<float>(Shape{2}, std::array<float, 2>{1.0f, 2.0f});
    const Tensor arithmeticY =
        Tensor::copyNativeValues<float>(Shape{2}, std::array<float, 2>{3.0f, 4.0f});
    multiplyInto(arithmeticInPlace, Tensor(2.0f), arithmeticInPlace, ScalarType::Float32,
                 IndexRange::all(arithmeticInPlace.elementCount()), Permutation::identity(1));
    addInto(arithmeticInPlace, arithmeticY, arithmeticInPlace, ScalarType::Float32,
            IndexRange::all(arithmeticInPlace.elementCount()), Permutation::identity(1));
    require(arithmeticInPlace.loadAs<float>({0}, truncateAndWrap) == 5.0f &&
                arithmeticInPlace.loadAs<float>({1}, truncateAndWrap) == 8.0f,
            "Tensor arithmetic rejected or corrupted an exact in-place mapping.");

    Tensor arithmeticOverlap =
        Tensor::copyNativeValues<float>(Shape{2}, std::array<float, 2>{11.0f, 22.0f});
    Tensor arithmeticReversedOutput =
        arithmeticOverlap.shareStorageWithLayout(Layout(Shape{2}, {-1}, 1));
    const std::vector<std::byte> arithmeticOverlapBefore =
        copyRawEncodedBackingStorage(arithmeticOverlap);
    requireError(
        [&] {
            multiplyInto(
                arithmeticOverlap, Tensor(1.0f), arithmeticReversedOutput, ScalarType::Float32,
                IndexRange::all(arithmeticReversedOutput.elementCount()), Permutation::identity(1));
        },
        "Tensor multiplication accepted differently mapped overlapping storage.");
    requireRawEncodedBackingStorageEquals(
        arithmeticOverlap, arithmeticOverlapBefore,
        "Tensor multiplication modified destination storage before rejecting overlap.");

    const Tensor distinctLinearCombinationInput =
        Tensor::copyNativeValues<float>(Shape{2}, std::array<float, 2>{1.0f, 2.0f});
    Tensor selfCollidingLinearCombinationOutput(ScalarType::Float32, Layout(Shape{2}, {0}, 0));
    selfCollidingLinearCombinationOutput.storeFrom({0}, 17.0f, truncateAndWrap);
    const std::vector<std::byte> selfCollidingLinearCombinationOutputBefore =
        copyRawEncodedBackingStorage(selfCollidingLinearCombinationOutput);
    requireError(
        [&] {
            multiplyInto(distinctLinearCombinationInput, Tensor(1.0f),
                         selfCollidingLinearCombinationOutput, ScalarType::Float32,
                         IndexRange::all(selfCollidingLinearCombinationOutput.elementCount()),
                         Permutation::identity(1));
        },
        "Tensor multiplication accepted a self-colliding destination.");
    requireRawEncodedBackingStorageEquals(
        selfCollidingLinearCombinationOutput, selfCollidingLinearCombinationOutputBefore,
        "Tensor multiplication modified a self-colliding destination before rejecting it.");

    // Owning expressions finish reading their operands before the caller copies back.
    Tensor input = Tensor::copyNativeValues<float>(Shape{2}, std::array<float, 2>{1.0f, 2.0f});
    const Tensor weights = exp(input - maximum(input, 0));
    input.copyLogicalElementsFrom(weights / sum(weights, 0));
    require(
        std::abs(sum(input, 0).item<float>(truncateAndWrap) - 1.0f) < 1e-6f &&
            input.loadAs<float>({0}, truncateAndWrap) < input.loadAs<float>({1}, truncateAndWrap),
        "Copying probabilities back corrupted the input.");

    Tensor reductionInPlace =
        Tensor::copyNativeValues<float>(Shape{2}, std::array<float, 2>{5.0f, 7.0f});
    referenceSumInto(reductionInPlace, reductionInPlace, {}, ScalarType::Float32);
    require(reductionInPlace.loadAs<float>({0}, truncateAndWrap) == 5.0f &&
                reductionInPlace.loadAs<float>({1}, truncateAndWrap) == 7.0f,
            "Reference reduction rejected or corrupted an exact element mapping.");

    Tensor reductionOverlap =
        Tensor::copyNativeValues<float>(Shape{2}, std::array<float, 2>{5.0f, 7.0f});
    Tensor reductionReversedOutput =
        reductionOverlap.shareStorageWithLayout(Layout(Shape{2}, {-1}, 1));
    const std::vector<std::byte> reductionOverlapBefore =
        copyRawEncodedBackingStorage(reductionOverlap);
    requireError(
        [&] {
            referenceSumInto(reductionOverlap, reductionReversedOutput, {}, ScalarType::Float32);
        },
        "Reference reduction accepted differently mapped overlapping storage.");
    requireRawEncodedBackingStorageEquals(
        reductionOverlap, reductionOverlapBefore,
        "Reference reduction modified destination storage before rejecting overlap.");

    Tensor epilogueInPlace =
        Tensor::copyNativeValues<float>(Shape{1, 2}, std::array<float, 2>{1.0f, -2.0f});
    EpilogueOptions epilogueInPlaceOptions(ScalarType::Float32);
    epilogueInPlaceOptions.outputScale = Tensor(2.0);
    referenceEpilogueInto(epilogueInPlace, {.output = epilogueInPlace}, epilogueInPlaceOptions);
    require(epilogueInPlace.loadAs<float>({0, 0}, truncateAndWrap) == 2.0f &&
                epilogueInPlace.loadAs<float>({0, 1}, truncateAndWrap) == -4.0f,
            "Reference epilogue rejected or corrupted an exact in-place mapping.");

    Tensor epilogueOverlap =
        Tensor::copyNativeValues<float>(Shape{1, 2}, std::array<float, 2>{1.0f, -2.0f});
    Tensor epilogueReversedOutput =
        epilogueOverlap.shareStorageWithLayout(Layout(Shape{1, 2}, {2, -1}, 1));
    const std::vector<std::byte> epilogueOverlapBefore =
        copyRawEncodedBackingStorage(epilogueOverlap);
    requireError(
        [&] {
            referenceEpilogueInto(epilogueOverlap, {.output = epilogueReversedOutput},
                                  EpilogueOptions{ScalarType::Float32});
        },
        "Reference epilogue accepted differently mapped overlapping storage.");
    requireRawEncodedBackingStorageEquals(
        epilogueOverlap, epilogueOverlapBefore,
        "Reference epilogue modified destination storage before rejecting overlap.");

    const Tensor epilogueInput =
        Tensor::copyNativeValues<float>(Shape{1, 2}, std::array<float, 2>{3.0f, 4.0f});
    Tensor overlappingEpilogueOutputs =
        Tensor::copyNativeValues<float>(Shape{1, 2}, std::array<float, 2>{19.0f, 23.0f});
    const std::vector<std::byte> overlappingEpilogueOutputsBefore =
        copyRawEncodedBackingStorage(overlappingEpilogueOutputs);
    requireError(
        [&] {
            referenceEpilogueInto(
                epilogueInput,
                {.output = overlappingEpilogueOutputs, .rawOutput = overlappingEpilogueOutputs},
                EpilogueOptions{ScalarType::Float32});
        },
        "Reference epilogue accepted overlapping result tensors.");
    requireRawEncodedBackingStorageEquals(
        overlappingEpilogueOutputs, overlappingEpilogueOutputsBefore,
        "Reference epilogue modified result storage before rejecting overlapping outputs.");
}
