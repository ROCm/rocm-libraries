// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "w4a16_datagen.hpp"

#include <hipblaslt/hostnumerics/Types.hpp>
#include <roc/hostnumerics/block_dequantization.hpp>

#include <memory>
#include <optional>
#include <random>
#include <stdexcept>

namespace
{
    void writeNibble(uint8_t* bytes, size_t index, int value)
    {
        auto& byte = bytes[index / 2];
        if(index % 2)
            byte = static_cast<uint8_t>((byte & 0x0f) | (value << 4));
        else
            byte = static_cast<uint8_t>((byte & 0xf0) | value);
    }
}

void generateW4A16Input(void*       packedA,
                        void*       scalesAndZeros,
                        hipDataType scaleType,
                        int64_t     m,
                        int64_t     k,
                        int64_t     lda,
                        int         groupSize,
                        bool        zeroPoint,
                        uint32_t    seed)
{
    const int64_t                         groups  = k / groupSize + (k % groupSize != 0);
    auto*                                 weights = static_cast<uint8_t*>(packedA);
    auto*                                 zeros   = zeroPoint
                                                        ? static_cast<uint8_t*>(scalesAndZeros) + w4a16::zeroPointOffset(m, groups)
                                                        : nullptr;
    std::mt19937                          rng(seed);
    std::uniform_int_distribution<int>    nibble(0, 15);
    std::uniform_real_distribution<float> scale(0.02f, 0.08f);
    for(int64_t row = 0; row < m; ++row)
        for(int64_t group = 0; group < groups; ++group)
        {
            w4a16::storeAs(
                scalesAndZeros, static_cast<size_t>(row) * groups + group, scale(rng), scaleType);
            if(zeroPoint)
            {
                const size_t word = static_cast<size_t>(row / 8) * groups + group;
                writeNibble(zeros, word * 8 + row % 8, nibble(rng));
            }
        }

    for(int64_t row = 0; row < m; ++row)
        for(int64_t col = 0; col < k; ++col)
            writeNibble(weights, static_cast<size_t>(row) * lda + col, nibble(rng));
}

namespace w4a16
{
    using namespace roc::hostnumerics;

    ScalarType weightType(int32_t encoding)
    {
        switch(encoding)
        {
        case HIPBLASLT_INT4_ENCODING_SIGNED_EXT:
            return ScalarType::Int4;
        case HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT:
            return ScalarType::UInt4;
        default:
            throw std::invalid_argument("Unknown W4A16 weight encoding.");
        }
    }

    Tensor dequantize(const Tensor& weights,
                      const Tensor& scales,
                      size_t        groupSize,
                      bool          hasZeroPoints)
    {
        if((weights.type() != ScalarType::Int4 && weights.type() != ScalarType::UInt4)
           || (scales.type() != ScalarType::Float16 && scales.type() != ScalarType::BFloat16)
           || scales.shape().rank() != 2
           || scales.layout() != Layout::contiguousFirstDimensionFastest(scales.shape()))
            throw std::invalid_argument("Invalid W4A16 weights or scale storage.");

        std::optional<Tensor> zeros;
        if(hasZeroPoints)
        {
            const size_t groups   = scales.shape()[0];
            const size_t rows     = scales.shape()[1];
            const size_t rowWords = rows / 8 + (rows % 8 != 0);
            const size_t offset   = zeroPointOffset(rows, groups);
            const auto   bytes    = scales.rawEncodedBackingStorage();
            if(offset > bytes.size())
                throw std::invalid_argument(
                    "W4A16 scale storage is missing the zero-point region.");

            // Each (row word, K-group) contains eight row nibbles. Put the row word
            // and its lanes next to each other, then drop the unused lanes in the last word.
            const auto words = Tensor::shareExternalMutableBackingStorage(
                weights.type(),
                Layout::contiguousLastDimensionFastest({rowWords, groups, 8}),
                std::make_shared<Tensor>(scales),
                bytes.subspan(offset));
            const auto byGroup = words.copyWithPermutedDimensions(Permutation{1, 0, 2});
            zeros              = byGroup.shareStorageWithLayout(
                Layout(scales.shape(), {static_cast<ptrdiff_t>(8 * rowWords), 1}, 0));
        }
        else if(weights.type() == ScalarType::UInt4)
            zeros = Tensor::scalar(ScalarType::UInt4, 8, hipblaslt::hostnumerics::castConversion);

        return dequantizeBlocks(weights, scales, 0, groupSize, scales.type(), zeros);
    }
}
