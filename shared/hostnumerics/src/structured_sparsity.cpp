// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include <roc/hostnumerics/scalar_storage.hpp>
#include <roc/hostnumerics/structured_sparsity.hpp>

#include "detail/generation_primitives.hpp"
#include "detail/index_iteration.hpp"
#include "detail/structured_sparsity_plan.hpp"
#include "detail/threading.hpp"
#include "detail/two_of_four_metadata.hpp"

namespace roc::hostnumerics {
namespace {
using detail::StructuredSparsityPlan;

struct TensorLine {
    TensorLine(const Tensor& tensor, std::span<const size_t> origin, size_t axis, size_t start)
        : storage(tensor.rawEncodedBackingStorage()),
          offsets(detail::offsetsAlongAxis(tensor.layout(), origin, axis)) {
        offsets.base = offsets[start];
    }

    std::byte* element(size_t index, size_t bytes) const {
        return storage.data() + static_cast<size_t>(offsets[index]) * bytes;
    }

    std::span<std::byte> storage;
    detail::StridedOffsets offsets;
};

struct SparsityLine {
    TensorLine input;
    TensorLine pruned;
    TensorLine compressed;
    std::optional<TensorLine> indices;
    std::optional<TensorLine> metadata;

    void storeIndices(size_t start, std::span<const size_t> positions) const {
        if (!indices) return;
        for (size_t i = 0; i < positions.size(); ++i)
            *indices->element(start + i, 1) = static_cast<std::byte>(positions[i]);
    }

    void storeMetadata(size_t group, uint8_t nibble) const {
        if (!metadata) return;
        std::byte& byte = *metadata->element(group / 2, 1);
        if (group % 2 == 0)
            byte = static_cast<std::byte>(nibble);
        else
            byte |= static_cast<std::byte>(nibble << 4);
    }
};

struct TwoOfFourPositions {
    constexpr TwoOfFourPositions(size_t first, size_t second)
        : retained{first, second},
          nibble(detail::twoOfFourMetadataNibble(static_cast<uint8_t>(first),
                                                 static_cast<uint8_t>(second))) {
        size_t index = 0;
        for (size_t i = 0; i < 4; ++i)
            if (i != first && i != second) dropped[index++] = i;
    }

    std::array<size_t, 2> retained;
    std::array<size_t, 2> dropped{};
    uint8_t nibble;
};

// Group numbers must select the same pair as the general N:M ordering.
constexpr TwoOfFourPositions pairs[] = {{0, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}, {2, 3}};

void storeFixedMetadata(const TensorLine& metadata, size_t groups, uint8_t nibble) {
    const auto pair = static_cast<uint8_t>(nibble | (nibble << 4));
    if (metadata.offsets.stride == 1)
        std::memset(metadata.element(0, 1), pair, groups / 2);
    else
        for (size_t i = 0; i < groups / 2; ++i)
            *metadata.element(i, 1) = static_cast<std::byte>(pair);
    if (groups % 2 != 0) *metadata.element(groups / 2, 1) = static_cast<std::byte>(nibble);
}

const TwoOfFourPositions& randomPair(uint64_t seed, size_t group) {
    return pairs[detail::indexedUniformInteger<false>(seed, 0, group, 0, std::size(pairs) - 1)];
}

template <size_t Bytes, bool Contiguous>
void applyTwoOfFour(const SparsityLine& line, size_t firstGroup, size_t groupCount,
                    const StructuredSparsitySelection& selection) {
    const auto element = [](const TensorLine& tensor, size_t index) {
        if constexpr (Contiguous) return tensor.element(0, Bytes) + index * Bytes;
        return tensor.element(index, Bytes);
    };
    const bool inPlace = line.input.storage.data() == line.pruned.storage.data();
    if (Contiguous && !inPlace)
        std::memcpy(element(line.pruned, 0), element(line.input, 0), groupCount * 4 * Bytes);
    const auto storeGroup = [&](size_t group, const TwoOfFourPositions& pair) {
        for (size_t i = 0; i < 2; ++i) {
            const size_t position = 4 * group + pair.retained[i];
            const size_t dest = 2 * group + i;
            const auto* source = element(line.input, position);
            std::memcpy(element(line.compressed, dest), source, Bytes);
            if (!Contiguous && !inPlace) std::memcpy(element(line.pruned, position), source, Bytes);
        }
        for (const auto drop : pair.dropped) {
            const size_t position = 4 * group + drop;
            std::memset(element(line.pruned, position), 0, Bytes);
        }
        line.storeIndices(2 * group, pair.retained);
    };
    if (const auto* fixed = std::get_if<FixedStructuredSparsitySelection>(&selection)) {
        const TwoOfFourPositions pair(fixed->positions[0], fixed->positions[1]);
        if (line.metadata) storeFixedMetadata(*line.metadata, groupCount, pair.nibble);
        for (size_t group = 0; group < groupCount; ++group) storeGroup(group, pair);
    } else {
        const auto seed = std::get<RandomStructuredSparsitySelection>(selection).seed;
        for (size_t group = 0; group < groupCount; ++group) {
            const auto& pair = randomPair(seed, firstGroup + group);
            storeGroup(group, pair);
            line.storeMetadata(group, pair.nibble);
        }
    }
}

bool runTwoOfFourByteAlignedIfSupported(const SparsityLine& line,
                                        const StructuredSparsityPlan& plan, size_t firstGroup,
                                        size_t count, uint32_t bits) {
    if (!plan.isTwoOfFour()) return false;
    const bool contiguous = line.input.offsets.stride == 1 && line.pruned.offsets.stride == 1 &&
                            line.compressed.offsets.stride == 1;
    const auto apply = [&]<size_t Bytes>() {
        if (contiguous)
            applyTwoOfFour<Bytes, true>(line, firstGroup, count, plan.pattern.selection);
        else
            applyTwoOfFour<Bytes, false>(line, firstGroup, count, plan.pattern.selection);
    };
    switch (bits) {
        case 8:
            apply.template operator()<1>();
            break;
        case 16:
            apply.template operator()<2>();
            break;
        case 32:
            apply.template operator()<4>();
            break;
        case 64:
            apply.template operator()<8>();
            break;
        case 128:
            apply.template operator()<16>();
            break;
        default:
            return false;
    }
    return true;
}

void applyGroups(const SparsityLine& line, const StructuredSparsityPlan& plan, size_t firstGroup,
                 size_t groupCount, uint32_t bits, std::vector<size_t>& randomPositions) {
    const auto& pattern = plan.pattern;
    const auto* fixed = std::get_if<FixedStructuredSparsitySelection>(&pattern.selection);
    const auto* random = std::get_if<RandomStructuredSparsitySelection>(&pattern.selection);
    const bool randomTwoOfFour = random && plan.isTwoOfFour();
    if (random && !randomTwoOfFour) randomPositions.resize(pattern.retainedElements);
    std::span<const size_t> positions = fixed ? fixed->positions : randomPositions;
    const bool inPlace = line.input.storage.data() == line.pruned.storage.data();
    const auto copy = [&](size_t index, const TensorLine& output, size_t destination) {
        if (bits >= 8) {
            std::memcpy(output.element(destination, bits / 8), line.input.element(index, bits / 8),
                        bits / 8);
        } else {
            const auto code = detail::readPackedCode(
                line.input.storage, static_cast<uint64_t>(line.input.offsets[index]) * bits, bits);
            detail::writePackedCode(output.storage,
                                    static_cast<uint64_t>(output.offsets[destination]) * bits, bits,
                                    code);
        }
    };
    const auto zero = [&](size_t index) {
        if (bits >= 8)
            std::memset(line.pruned.element(index, bits / 8), 0, bits / 8);
        else
            detail::writePackedCode(line.pruned.storage,
                                    static_cast<uint64_t>(line.pruned.offsets[index]) * bits, bits,
                                    0);
    };
    for (size_t group = 0; group < groupCount; ++group) {
        if (randomTwoOfFour) {
            positions = randomPair(random->seed, firstGroup + group).retained;
        } else if (random) {
            const int rank = detail::indexedUniformInteger<false>(
                random->seed, 0, firstGroup + group, 0, plan.positionSetCount - 1);
            detail::selectRandomPositions(pattern.groupSize, plan.positionSetCount,
                                          static_cast<size_t>(rank), randomPositions);
        }
        const size_t start = group * pattern.groupSize;
        const size_t compressedStart = group * pattern.retainedElements;
        for (size_t i = 0; i < positions.size(); ++i)
            copy(start + positions[i], line.compressed, compressedStart + i);
        line.storeIndices(compressedStart, positions);
        if (line.metadata)
            line.storeMetadata(group,
                               detail::twoOfFourMetadataNibble(static_cast<uint8_t>(positions[0]),
                                                               static_cast<uint8_t>(positions[1])));

        // Read the whole compressed group before pruning an aliased input.
        size_t next = 0;
        for (size_t i = 0; i < pattern.groupSize; ++i) {
            if (next < positions.size() && i == positions[next]) {
                if (!inPlace) copy(start + i, line.pruned, start + i);
                ++next;
            } else {
                zero(start + i);
            }
        }
    }
}

void applySlices(const StructuredSparsityPlan& plan, const StructuredSparseTensor& outputs,
                 size_t first, size_t end, size_t groupsPerTile) {
    const size_t axis = plan.pattern.axis;
    const auto bits = scalarTypeInfo(plan.input.type()).storageBits;
    const auto dimensions = plan.input.shape().dimensions();
    std::vector<size_t> origin(dimensions.size());
    std::vector<size_t> randomPositions;
    for (size_t base = 0; base < plan.groupsPerLine;) {
        const size_t groups = std::min(groupsPerTile, plan.groupsPerLine - base);
        for (size_t slice = first; slice < end; ++slice) {
            size_t index = slice;
            for (size_t dim : std::views::reverse(plan.indexOrder.entries())) {
                if (dim == axis) continue;
                origin[dim] = index % dimensions[dim];
                index /= dimensions[dim];
            }
            SparsityLine line{
                .input = {plan.input, origin, axis, plan.pattern.groupSize * base},
                .pruned = {outputs.pruned, origin, axis, plan.pattern.groupSize * base},
                .compressed = {outputs.compressed, origin, axis,
                               plan.pattern.retainedElements * base},
            };
            if (outputs.retainedIndices)
                line.indices.emplace(*outputs.retainedIndices, origin, axis,
                                     plan.pattern.retainedElements * base);
            if (outputs.twoOfFourMetadata)
                line.metadata.emplace(*outputs.twoOfFourMetadata, origin, axis, base / 2);
            const size_t firstGroup = slice * plan.groupsPerLine + base;
            if (!runTwoOfFourByteAlignedIfSupported(line, plan, firstGroup, groups, bits))
                applyGroups(line, plan, firstGroup, groups, bits, randomPositions);
        }
        base += groups;
    }
}

void execute(const StructuredSparsityPlan& plan, const StructuredSparseTensor& outputs,
             StructuredSparsitySliceRange range) {
    const auto [first, end] = plan.sliceBounds(range);
    if (first == end) return;
    const auto independent = [](const auto& output) {
        return !output || detail::hasProvablyIndependentElements(*output);
    };
    const size_t work = plan.input.elementCount();
    const size_t chunks =
        std::min(plan.lineCount, static_cast<size_t>(detail::operationThreadCount(work, 500'000)));
    // Aim for 64 bytes of input per slice before visiting neighboring lines.
    // Keep pairs of groups together because each pair shares one metadata byte.
    constexpr size_t cacheLineBits = size_t{64} * 8;
    const size_t bits = scalarTypeInfo(plan.input.type()).storageBits;
    const size_t tileGroups = 2 * std::max(size_t{1}, cacheLineBits / (8 * bits));
    const bool strided =
        plan.isTwoOfFour() &&
        detail::strideMagnitude(plan.input.layout().strides()[plan.pattern.axis]) > 1 &&
        plan.groupsPerLine > tileGroups && end - first > 1;
    const bool canReorder =
        (strided || chunks > 1) && detail::hasProvablyIndependentElements(outputs.pruned) &&
        detail::hasProvablyIndependentElements(outputs.compressed) &&
        independent(outputs.retainedIndices) && independent(outputs.twoOfFourMetadata);
    const size_t groupsPerTile = strided && canReorder ? tileGroups : plan.groupsPerLine;
    if (chunks == 1 || first != 0 || end != plan.lineCount || !canReorder) {
        applySlices(plan, outputs, first, end, groupsPerTile);
        return;
    }
    detail::forEachParallelIndex(chunks, work, true, 1, [&](size_t chunk) {
        const auto [beginSlice, endSlice] =
            detail::evenlyPartitionedRange(plan.lineCount, chunks, chunk);
        applySlices(plan, outputs, beginSlice, endSlice, groupsPerTile);
    });
}
}  // namespace

void applyStructuredSparsityInto(Tensor input, StructuredSparseTensor outputs,
                                 StructuredSparsityPattern pattern, Permutation order,
                                 StructuredSparsitySliceRange sliceRange) {
    const detail::StructuredSparsityPlan plan(
        std::move(input), std::move(pattern), std::move(order),
        {.retainedIndices = outputs.retainedIndices.has_value(),
         .twoOfFourMetadata = outputs.twoOfFourMetadata.has_value()});
    plan.validateDestinations(outputs);
    execute(plan, outputs, sliceRange);
}

StructuredSparseTensor applyStructuredSparsity(Tensor input, StructuredSparsityPattern pattern,
                                               Permutation order,
                                               StructuredSparsityOutputOptions outputOptions) {
    const detail::StructuredSparsityPlan plan(std::move(input), std::move(pattern),
                                              std::move(order), outputOptions);
    StructuredSparseTensor outputs{
        .pruned = Tensor(plan.input.type(), plan.input.shape()),
        .compressed = Tensor(plan.input.type(), plan.compressedShape),
    };
    if (outputOptions.retainedIndices)
        outputs.retainedIndices.emplace(ScalarType::UInt8, plan.compressedShape);
    if (plan.metadataShape)
        outputs.twoOfFourMetadata.emplace(ScalarType::UInt8, *plan.metadataShape);
    execute(plan, outputs, {});
    return outputs;
}

}  // namespace roc::hostnumerics
