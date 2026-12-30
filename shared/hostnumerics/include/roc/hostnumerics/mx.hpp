// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>
#include <variant>

#include <roc/hostnumerics/generation.hpp>

namespace roc::hostnumerics {
struct MxRepresentedValueRange {
    double lower;
    double upper;
};

// Derived uses the finite magnitudes of a block's source values. RandomFinite
// samples a positive finite encoding independently of the data stream.
enum class MxScaleGenerationMode {
    Derived,
    RandomFinite,
};

using MxScaleGeneration = std::variant<MxScaleGenerationMode, Tensor>;

// Storage and quantization policy for a rank-two, block-scaled MX tensor.
// Scale selection is independent of the source recipe's sample stream.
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

    // A tensor broadcasts to the natural scale shape below and is converted
    // to scaleType before quantization. A scalar supplies the same scale to
    // every block. For example, source 2 with scale 2 stores 1 and decodes to 2.
    // Preserving raw data codes requires supplied scales or RandomFinite.
    MxScaleGeneration scale;

    // Optionally constrain each decoded value to this closed interval.
    // Bounds must be finite with lower < upper. For derived scales the next
    // larger scale is also sampled to vary precision within the interval.
    // Throws if the chosen scale admits no same-sign code in the interval.
    std::optional<MxRepresentedValueRange> representedValueRange = std::nullopt;

    [[nodiscard]] bool usesDerivedScales() const noexcept {
        const auto* mode = std::get_if<MxScaleGenerationMode>(&scale);
        return mode && *mode == MxScaleGenerationMode::Derived;
    }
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
    // A missing leading dimension uses the row count.
    // Both buffers start with zero bits. Data and E4M3, E5M3 and E8M0Zero scales
    // decode them as zero; E8M0 decodes them as 2^-127, its smallest scale.
    // A partial final block has its own scale. For example, shape [3, 2] with
    // leading dimension 5, block axis 0 and block size 2 has five bytes of
    // Float4E2M1 data and scale shape [2, 2]. MxTutorial in mx_storage_test.cpp
    // fills such an operand.
    //
    // Data types Float4E2M1, Float6E2M3, Float6E3M2, Float8E4M3 and Float8E5M2
    // accept E8M0 or E8M0Zero scales; Float4E2M1 also accepts E4M3 or E5M3.
    // Throws std::runtime_error if the shape is not rank two, blockAxis exceeds
    // 1, blockSize is zero, the leading dimension is less than the row count,
    // the type pair is unsupported, or the storage size overflows.
    static MxTensor allocate(Shape shape, ScalarType dataType, ScalarType scaleType,
                             std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                             size_t blockSize);

    // Decode the current data and scales into an independent Float32 tensor
    // with compact columns. Padding in the packed operand is skipped.
    [[nodiscard]] Tensor dequantize() const;
};

// The order numbers the source samples independently of the packed data layout.
// Numerical recipes are divided by the encoded block scales and rounded
// to the data type. A raw recipe writes the data bits directly and requires
// independent scales and no represented value range.
MxTensor generateMx(const Shape& shape, const GenerationRecipe& recipe, const Permutation& order,
                    const MxGenerationOptions& options);
}  // namespace roc::hostnumerics
