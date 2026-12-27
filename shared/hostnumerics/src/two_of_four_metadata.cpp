// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/two_of_four_metadata.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/two_of_four_metadata.hpp>

#include "detail/index_iteration.hpp"
#include "detail/reference_validation.hpp"

namespace roc::hostnumerics {
namespace {
Shape metadataShape(const Tensor& indices, size_t axis) {
    if (indices.type() != ScalarType::UInt8)
        throw std::runtime_error("Two-of-four metadata input type must be UInt8.");
    if (axis >= indices.shape().rank())
        throw std::runtime_error("Two-of-four metadata axis exceeds tensor rank.");
    if (indices.shape()[axis] % 2 != 0)
        throw std::runtime_error(
            "Two-of-four retained-index axis must contain two indices per sparsity group.");

    const auto dimensions = indices.shape().dimensions();
    std::vector<size_t> result(dimensions.begin(), dimensions.end());
    result[axis] = (result[axis] / 2 + 1) / 2;
    return Shape(std::move(result));
}

template <typename Function>
void forEachLine(const Tensor& indices, size_t axis, Function&& visit) {
    if (indices.elementCount() == 0) return;
    const auto bytes = indices.rawEncodedBackingStorage();
    detail::forEachAxisSlice(
        detail::projectWithoutAxis(indices.shape(), axis), axis,
        [&](std::span<const size_t> origin, auto) {
            const auto offsets = detail::offsetsAlongAxis(indices.layout(), origin, axis);
            visit(origin, [&](size_t i) {
                return std::to_integer<uint8_t>(bytes[static_cast<size_t>(offsets[i])]);
            });
        });
}

// A bad pair anywhere in the input must leave a caller's destination untouched.
void validatePairs(const Tensor& indices, size_t axis) {
    forEachLine(indices, axis, [&](auto, auto load) {
        for (size_t i = 0; i < indices.shape()[axis]; i += 2) {
            const auto first = load(i);
            const auto second = load(i + 1);
            if (first >= second || second >= 4)
                throw std::runtime_error(
                    "Two-of-four retained positions must be increasing values in [0, 3].");
        }
    });
}

void packPairs(const Tensor& indices, const Tensor& metadata, size_t axis) {
    const auto bytes = metadata.rawEncodedBackingStorage();
    const size_t groups = indices.shape()[axis] / 2;
    forEachLine(indices, axis, [&](auto origin, auto load) {
        const auto offsets = detail::offsetsAlongAxis(metadata.layout(), origin, axis);
        const auto nibble = [&](size_t group) {
            return detail::twoOfFourMetadataNibble(load(2 * group), load(2 * group + 1));
        };
        for (size_t group = 0; group < groups; group += 2) {
            const auto high = group + 1 < groups ? nibble(group + 1) : 0;
            bytes[static_cast<size_t>(offsets[group / 2])] =
                static_cast<std::byte>(nibble(group) | (high << 4));
        }
    });
}
}  // namespace

void encodeTwoOfFourMetadataInto(Tensor retainedIndices, Tensor metadata, size_t axis) {
    const Shape shape = metadataShape(retainedIndices, axis);
    if (metadata.type() != ScalarType::UInt8)
        throw std::runtime_error("Two-of-four metadata output type must be UInt8.");
    if (metadata.shape() != shape)
        throw std::runtime_error("Two-of-four metadata output shape mismatch.");
    detail::requireProvablyDistinctDestinationElementOffsets(metadata, "Two-of-four metadata",
                                                             "output");
    detail::rejectOverlappingTensorStorage(
        metadata, retainedIndices,
        "Two-of-four metadata output overlaps the retained-index storage.");
    validatePairs(retainedIndices, axis);
    packPairs(retainedIndices, metadata, axis);
}

Tensor encodeTwoOfFourMetadata(Tensor retainedIndices, size_t axis) {
    const Shape shape = metadataShape(retainedIndices, axis);
    validatePairs(retainedIndices, axis);
    Tensor metadata(ScalarType::UInt8, shape);
    packPairs(retainedIndices, metadata, axis);
    return metadata;
}
}  // namespace roc::hostnumerics
