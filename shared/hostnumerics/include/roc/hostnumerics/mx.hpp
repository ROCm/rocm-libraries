// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <roc/hostnumerics/generation.hpp>

namespace roc::hostnumerics {
enum class MxDataQuantization {
    Nearest,
    PreserveRange,
    PreserveGeneratedEncoding,
};

struct MxRepresentedValueRange {
    double lower;
    double upper;
};

// Couples a general source-value recipe to the MX-specific quantization
// contract used after per-block scale selection.
class MxDataGeneration {
   public:
    [[nodiscard]] static MxDataGeneration quantize(GenerationRecipe recipe);
    [[nodiscard]] static MxDataGeneration preserveRange(
        GenerationRecipe recipe, MxRepresentedValueRange representedValueRange);
    [[nodiscard]] static MxDataGeneration preserveGeneratedEncoding(GenerationRecipe recipe);

    [[nodiscard]] const GenerationRecipe& recipe() const noexcept;
    [[nodiscard]] MxDataQuantization quantization() const noexcept;
    [[nodiscard]] const std::optional<MxRepresentedValueRange>& representedValueRange()
        const noexcept;
    [[nodiscard]] MxDataGeneration withSeed(uint64_t seed) const;

   private:
    MxDataGeneration(GenerationRecipe recipe, MxDataQuantization quantization,
                     std::optional<MxRepresentedValueRange> representedValueRange);

    GenerationRecipe recipe_;
    MxDataQuantization quantization_;
    std::optional<MxRepresentedValueRange> representedValueRange_;
};

// Selects how block scales are produced, independently of the data recipe.
// Derived chooses a scale from each block's generated source values. Every
// other mode writes one scale-specific constant to all blocks and does not
// change the generated data values.
enum class MxScaleGenerationMode {
    Derived,
    RandomFinite,
    // Smallest encoded finite scale: numerical zero where the scale format has
    // one, otherwise its minimum positive value (for example E8M0 raw zero).
    Minimum,
    One,
    Two,
    Maximum,
    NaN,
};

// Storage and scale policy for a rank-two, block-scaled MX tensor. Data
// generation is supplied separately so scale selection cannot alter its stream.
// Every field is required.
struct MxGenerationOptions {
    // Packed data encoding and per-block scale encoding.
    ScalarType dataType;
    ScalarType scaleType;

    // Data uses strides {1, leadingDimension}, which must be at least shape[0].
    // Without a value, columns are contiguous: leadingDimension is shape[0].
    std::optional<ptrdiff_t> leadingDimension;

    // Scales group blockSize consecutive elements along blockAxis. The other
    // axis is the free coordinate identifying independent block sequences.
    size_t blockAxis;
    size_t blockSize;

    // Scale-selection policy. Derived computes scales from data; constant modes
    // use the same encoded scale for every block.
    MxScaleGenerationMode scale;
};

struct MxTensor {
    // Packed values and their natural block scales. For a data coordinate
    // (row, column), the scale coordinate is (column, row / blockSize) when
    // blockAxis is 0, or (column / blockSize, row) when blockAxis is 1.
    Tensor data;
    Tensor scales;
    size_t blockAxis;
    size_t blockSize;

    // Allocate both tensors for independently supplied values and scales. Data has
    // strides {1, leadingDimension} and includes padding through its final column.
    // Both buffers start with zero bits (E8M0 code zero is its smallest scale).
    static MxTensor allocate(Shape shape, ScalarType dataType, ScalarType scaleType,
                             std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                             size_t blockSize);

    // Decode the current data and scales into an independent Float32 tensor
    // with compact columns. Padding in the packed operand is skipped.
    [[nodiscard]] Tensor dequantize() const;
};

MxTensor generateMx(Shape shape, MxDataGeneration generation, const MxGenerationOptions& options);
}  // namespace roc::hostnumerics
