// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// TensileLite client-private adapter.

// TensileLite adapter over hostnumerics-owned MX generation.

#include "DataInitialization.hpp"
#include <TensileLite/Client/hostnumerics/HostNumericsBridge.hpp>
#include <TensileLite/Client/hostnumerics/MafInitialization.hpp>
#include <TensileLite/Client/hostnumerics/MxOperand.hpp>
#include <TensileLite/Client/hostnumerics/MxScaleStorageLayout.hpp>
#include <roc/hostnumerics/mx.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace TensileLite
{
    namespace Client
    {
        namespace hostnumerics::detail
        {
            inline bool isMaf(InitMode mode)
            {
                return mode == InitMode::Maf2_0 || mode == InitMode::Maf2_0UnitScale
                       || mode == InitMode::Maf1_0;
            }
            inline hipblaslt::hostnumerics::maf::Mode mafMode(InitMode mode)
            {
                using hipblaslt::hostnumerics::maf::Mode;
                return mode == InitMode::Maf1_0            ? Mode::Maf1
                       : mode == InitMode::Maf2_0UnitScale ? Mode::Maf2UnitScale
                                                           : Mode::Maf2;
            }
            inline hipblaslt::hostnumerics::MxScaleStorageLayout
                mxScaleStorageLayoutForArchName(std::string_view archName)
            {
                using hipblaslt::hostnumerics::MxScaleStorageLayout;
                const auto processor = archName.substr(0, archName.find(':'));
                if(processor == "gfx950")
                    return MxScaleStorageLayout::Tile32x8;
                if(processor == "gfx1250" || processor == "gfx1250-strict")
                    return MxScaleStorageLayout::FastDimensionTiles;
                return MxScaleStorageLayout::Natural;
            }

            inline roc::hostnumerics::MxScaleGenerationMode mxScaleGenerationMode(InitMode mode)
            {
                using roc::hostnumerics::MxScaleGenerationMode;
                switch(mode)
                {
                case InitMode::Zero:
                    return MxScaleGenerationMode::Minimum;
                case InitMode::Two:
                    return MxScaleGenerationMode::Two;
                case InitMode::Max:
                    return MxScaleGenerationMode::Maximum;
                case InitMode::NaN:
                case InitMode::BadInput:
                    return MxScaleGenerationMode::NaN;
                case InitMode::One:
                case InitMode::NegOne:
                case InitMode::DenormMin:
                case InitMode::DenormMax:
                case InitMode::Inf:
                case InitMode::BadOutput:
                case InitMode::Identity:
                case InitMode::SerialIdx:
                case InitMode::SerialDim0:
                case InitMode::SerialDim1:
                case InitMode::Random:
                    return MxScaleGenerationMode::One;
                case InitMode::TrigSin:
                case InitMode::TrigCos:
                case InitMode::TrigAbsSin:
                case InitMode::TrigAbsCos:
                case InitMode::RandomNarrow:
                case InitMode::RandomNegPosLimited:
                case InitMode::TrigIndSin:
                case InitMode::TrigIndCos:
                case InitMode::TrigIndAbsSin:
                case InitMode::TrigIndAbsCos:
                case InitMode::UniformLowPrecision:
                    return MxScaleGenerationMode::Derived;
                case InitMode::Maf2_0:
                case InitMode::Maf2_0UnitScale:
                case InitMode::Maf1_0:
                case InitMode::Free:
                case InitMode::Count:
                    break;
                }
                throw std::runtime_error("Unsupported TensileLite MX scale initialization.");
            }

            inline roc::hostnumerics::MxDataGeneration
                mxDataGeneration(InitMode                        mode,
                                 roc::hostnumerics::ScalarType   dataType,
                                 roc::hostnumerics::Shape const& shape,
                                 uint64_t                        seed)
            {
                using roc::hostnumerics::GenerationRecipe;
                using roc::hostnumerics::MxDataGeneration;
                using roc::hostnumerics::ScalarType;
                auto recipe = [&](GenerationRecipe::Component component) {
                    return GenerationRecipe::realOnly(std::move(component), seed);
                };

                switch(mode)
                {
                case InitMode::Zero:
                    return MxDataGeneration::quantize(recipe(GenerationRecipe::zero()));
                case InitMode::One:
                    return MxDataGeneration::quantize(
                        recipe(GenerationRecipe::constant({.value = 1.0})));
                case InitMode::Two:
                    return MxDataGeneration::quantize(
                        recipe(GenerationRecipe::constant({.value = 2.0})));
                case InitMode::NegOne:
                    return MxDataGeneration::quantize(
                        recipe(GenerationRecipe::constant({.value = -1.0})));
                case InitMode::Max:
                    return MxDataGeneration::quantize(recipe(GenerationRecipe::typeMaximum()));
                case InitMode::DenormMin:
                    return MxDataGeneration::quantize(
                        recipe(GenerationRecipe::typeDenormalMinimum()));
                case InitMode::DenormMax:
                    return MxDataGeneration::quantize(
                        recipe(GenerationRecipe::typeDenormalMaximum()));
                case InitMode::NaN:
                case InitMode::BadInput:
                    return MxDataGeneration::quantize(recipe(GenerationRecipe::constant(
                        {.value = std::numeric_limits<double>::quiet_NaN()})));
                case InitMode::Inf:
                case InitMode::BadOutput:
                    return MxDataGeneration::quantize(recipe(GenerationRecipe::typeInfinity()));
                case InitMode::Identity:
                    return MxDataGeneration::quantize(recipe(GenerationRecipe::identity()));
                case InitMode::SerialIdx:
                case InitMode::SerialDim0:
                case InitMode::SerialDim1:
                    return MxDataGeneration::quantize(recipe(GenerationRecipe::affineIndexRemainder(
                        {.dimensionCoefficients = {static_cast<int64_t>(shape[1] % 256U), 1},
                         .positiveDivisor       = 256})));
                case InitMode::TrigSin:
                case InitMode::TrigCos:
                case InitMode::TrigAbsSin:
                case InitMode::TrigAbsCos:
                case InitMode::TrigIndSin:
                case InitMode::TrigIndCos:
                case InitMode::TrigIndAbsSin:
                case InitMode::TrigIndAbsCos:
                    return MxDataGeneration::quantize(
                        recipe(GenerationRecipe::uniformReal(
                                   {.lower = 0.0, .upper = 6.28318530717958647692528676655900576})
                                   .withCosineTransform()));
                case InitMode::Random:
                {
                    std::pair<int, int> range{1, 10};
                    if(dataType == ScalarType::Float4E2M1)
                        range = {-4, 4};
                    else if(dataType == ScalarType::Float6E2M3)
                        range = {-7, 7};
                    else if(dataType == ScalarType::Float6E3M2)
                        range = {-28, 28};
                    return MxDataGeneration::quantize(recipe(GenerationRecipe::uniformInteger(
                        {.lower = range.first, .upper = range.second})));
                }
                case InitMode::RandomNarrow:
                case InitMode::RandomNegPosLimited:
                    return MxDataGeneration::preserveRange(
                        recipe(GenerationRecipe::uniformReal({.lower = -1.0, .upper = 1.0})),
                        {.lower = -1.0, .upper = 1.0});
                case InitMode::UniformLowPrecision:
                    return MxDataGeneration::preserveRange(
                        recipe(GenerationRecipe::uniformReal({.lower = -6.0, .upper = 6.0})),
                        {.lower = -6.0, .upper = 6.0});
                case InitMode::Maf2_0:
                case InitMode::Maf2_0UnitScale:
                case InitMode::Maf1_0:
                case InitMode::Free:
                case InitMode::Count:
                    break;
                }
                throw std::runtime_error("Unsupported TensileLite MX data initialization.");
            }

            void initializeMxDataIndependently(rocisa::DataType dataType,
                                               rocisa::DataType scaleType,
                                               InitMode         dataInitialization,
                                               InitMode         scaleInitialization,
                                               uint64_t         seed,
                                               const roc::hostnumerics::MxTensor& generated);

            void initializeKFastTrigonometricMxFp8(
                const roc::hostnumerics::MxTensor&         generated,
                const roc::hostnumerics::GenerationRecipe& recipe);

            inline roc::hostnumerics::MxTensor generateMxData(rocisa::DataType         dataType,
                                                              rocisa::DataType         scaleType,
                                                              roc::hostnumerics::Shape shape,
                                                              size_t   leadingDimension,
                                                              size_t   blockAxis,
                                                              size_t   blockSize,
                                                              InitMode dataInitialization,
                                                              InitMode scaleInitialization,
                                                              uint64_t seed,
                                                              bool     independentData,
                                                              size_t   operand    = 0,
                                                              size_t   batchIndex = 0)
            {
                using roc::hostnumerics::generateMx;
                using roc::hostnumerics::ScalarType;
                const ScalarType hostDataType = toHostNumericsScalarType(dataType);
                if(leadingDimension > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
                    throw std::runtime_error("TensileLite MX leading dimension exceeds ptrdiff_t.");
                if(shape.rank() != 2 || leadingDimension < shape[0])
                    throw std::runtime_error(
                        "Invalid TensileLite MX matrix shape or leading dimension.");
                if(blockAxis == 1 && !independentData && dataInitialization != InitMode::Maf1_0)
                {
                    auto canonical = generateMxData(dataType,
                                                    scaleType,
                                                    {shape[1], shape[0]},
                                                    shape[1],
                                                    0,
                                                    blockSize,
                                                    dataInitialization,
                                                    scaleInitialization,
                                                    seed,
                                                    false,
                                                    operand,
                                                    batchIndex);
                    return hipblaslt::hostnumerics::storeMxWithKAlongColumns(
                        canonical, static_cast<ptrdiff_t>(leadingDimension));
                }
                const bool maf           = isMaf(dataInitialization);
                const auto hostScaleType = maf
                                                   && (scaleType == rocisa::DataType::None
                                                       || scaleType == rocisa::DataType::E8)
                                               ? ScalarType::E8M0
                                               : toHostNumericsMxScaleType(scaleType);
                if(independentData)
                {
                    // The client initializes each buffer separately. A valid scale descriptor
                    // can use a type outside the coordinated MX generator's format pairs.
                    using namespace roc::hostnumerics;
                    if(blockAxis > 1 || blockSize == 0)
                        throw std::invalid_argument("Invalid TensileLite MX block axis or size.");
                    const size_t blocks
                        = shape[blockAxis] / blockSize + (shape[blockAxis] % blockSize != 0);
                    const Shape scaleShape
                        = blockAxis == 0 ? Shape{shape[1], blocks} : Shape{blocks, shape[0]};
                    MxTensor generated{
                        Tensor(hostDataType,
                               Layout(shape, {1, static_cast<ptrdiff_t>(leadingDimension)}, 0)),
                        Tensor(hostScaleType, scaleShape),
                        blockAxis,
                        blockSize};
                    initializeMxDataIndependently(dataType,
                                                  scaleType,
                                                  dataInitialization,
                                                  scaleInitialization,
                                                  seed,
                                                  generated);
                    return generated;
                }
                if(maf)
                {
                    auto generated = roc::hostnumerics::MxTensor::allocate(
                        std::move(shape),
                        hostDataType,
                        hostScaleType,
                        static_cast<ptrdiff_t>(leadingDimension),
                        blockAxis,
                        blockSize);
                    hipblaslt::hostnumerics::maf::fill(
                        generated, mafMode(dataInitialization), operand, batchIndex);
                    return generated;
                }
                auto generation = mxDataGeneration(dataInitialization, hostDataType, shape, seed);
                const auto scaleMode  = mxScaleGenerationMode(scaleInitialization);
                if(hostDataType == ScalarType::Float8E4M3 && hostScaleType == ScalarType::E8M0Zero
                   && scaleMode == roc::hostnumerics::MxScaleGenerationMode::Derived)
                {
                    switch(dataInitialization)
                    {
                    case InitMode::TrigSin:
                    case InitMode::TrigCos:
                    case InitMode::TrigAbsSin:
                    case InitMode::TrigAbsCos:
                    case InitMode::TrigIndSin:
                    case InitMode::TrigIndCos:
                    case InitMode::TrigIndAbsSin:
                    case InitMode::TrigIndAbsCos:
                    {
                        auto generated = roc::hostnumerics::MxTensor::allocate(
                            std::move(shape),
                            hostDataType,
                            hostScaleType,
                            static_cast<ptrdiff_t>(leadingDimension),
                            blockAxis,
                            blockSize);
                        initializeKFastTrigonometricMxFp8(generated, generation.recipe());
                        return generated;
                    }
                    default:
                        break;
                    }
                }
                return generateMx(std::move(shape),
                                  std::move(generation),
                                  roc::hostnumerics::Permutation{1, 0},
                                  {.dataType         = hostDataType,
                                   .scaleType        = hostScaleType,
                                   .leadingDimension = static_cast<ptrdiff_t>(leadingDimension),
                                   .blockAxis        = blockAxis,
                                   .blockSize        = blockSize,
                                   .scale            = scaleMode});
            }

            // E8M0 scale bytes order their values, with 0xFF (NaN) above every finite scale.
            inline bool isUnsignedExponentScale(roc::hostnumerics::ScalarType type)
            {
                return type == roc::hostnumerics::ScalarType::E8M0
                       || type == roc::hostnumerics::ScalarType::E8M0Zero;
            }

            // A 2D MX scaling tile shares one scale across freeBlock consecutive free-dimension
            // elements, while generation emits one scale per free element. Keeps one scale per
            // tile of the rank-two `scales`, whose free dimension is `freeAxis`. E8M0 tiles keep
            // their largest scale: the data was quantized against the dropped scales, so a
            // larger scale can only shrink a product, never overflow it. MAF draws and other encodings keep
            // the tile's first scale. Kernel and reference read the same tiled scales.
            inline roc::hostnumerics::Tensor
                tileMxScalesAlongFreeDimension(const roc::hostnumerics::Tensor& scales,
                                               size_t                           freeAxis,
                                               size_t                           freeBlock,
                                               InitMode dataInit = InitMode::Random)
            {
                const auto& shape = scales.shape();
                if(shape.rank() != 2 || freeAxis > 1 || freeBlock == 0)
                    throw std::invalid_argument(
                        "MX scale tiling requires a rank-two tensor, a valid free axis and a "
                        "nonzero tile extent.");
                const size_t free  = shape[freeAxis];
                const size_t tiles = free / freeBlock + static_cast<size_t>(free % freeBlock != 0);
                std::vector<size_t> tiledExtents{shape[0], shape[1]};
                tiledExtents[freeAxis] = tiles;
                const roc::hostnumerics::Shape tiledShape(tiledExtents);

                const roc::hostnumerics::Permutation order{0, 1};
                std::vector<size_t>                  all(scales.elementCount());
                std::iota(all.begin(), all.end(), size_t{0});
                const auto flat       = scales.copySelectedElements(all, order);
                const auto bytes      = flat.rawEncodedBackingStorage();
                const bool useMaximum = !isMaf(dataInit) && isUnsignedExponentScale(scales.type())
                                        && bytes.size() == all.size();

                std::vector<size_t> selected;
                selected.reserve(tiledShape[0] * tiledShape[1]);
                for(size_t row = 0; row < tiledShape[0]; ++row)
                    for(size_t column = 0; column < tiledShape[1]; ++column)
                    {
                        const size_t tile   = freeAxis == 0 ? row : column;
                        const size_t end    = std::min(free, (tile + 1) * freeBlock);
                        auto         linear = [&](size_t freeIndex) {
                            return freeAxis == 0 ? freeIndex * shape[1] + column
                                                         : row * shape[1] + freeIndex;
                        };
                        size_t best = linear(tile * freeBlock);
                        for(size_t f = tile * freeBlock + 1; useMaximum && f < end; ++f)
                            if(bytes[linear(f)] > bytes[best])
                                best = linear(f);
                        selected.push_back(best);
                    }
                return scales.copySelectedElements(selected, order)
                    .reshapeSharingStorage(tiledShape);
            }

            // Random-like data with a matching scale initialization quantizes every block
            // against the same exponent, so all tiled E8M0 scales are equal and a kernel that
            // reads the wrong scale row would still validate. Offsets each tiled scale by an
            // exponent of -2..2 that differs between neighbouring tiles and K blocks; kernel
            // and reference read the same scales, so products only move by powers of two.
            // Zero (0x00) and NaN (0xFF) scales are kept, and results stay within 0x01..0xFE.
            inline roc::hostnumerics::Tensor
                varyMxScaleTiles(const roc::hostnumerics::Tensor& scales, size_t freeAxis)
            {
                const auto& shape = scales.shape();
                if(shape.rank() != 2 || freeAxis > 1 || !isUnsignedExponentScale(scales.type()))
                    throw std::invalid_argument(
                        "MX scale variation requires rank-two E8M0 scales and a valid free axis.");
                const roc::hostnumerics::Permutation order{0, 1};
                std::vector<size_t>                  all(scales.elementCount());
                std::iota(all.begin(), all.end(), size_t{0});
                auto       varied = scales.copySelectedElements(all, order);
                const auto bytes  = varied.rawEncodedBackingStorage();
                for(size_t row = 0; row < shape[0]; ++row)
                    for(size_t column = 0; column < shape[1]; ++column)
                    {
                        auto&     byte  = bytes[row * shape[1] + column];
                        const int value = std::to_integer<int>(byte);
                        if(value == 0x00 || value == 0xFF)
                            continue;
                        const size_t tile  = freeAxis == 0 ? row : column;
                        const size_t block = freeAxis == 0 ? column : row;
                        const int    delta = static_cast<int>((tile + 2 * block) % 5) - 2;
                        byte = static_cast<std::byte>(std::clamp(value + delta, 1, 254));
                    }
                return varied.reshapeSharingStorage(shape);
            }
        } // namespace hostnumerics::detail
    } // namespace Client
} // namespace TensileLite
