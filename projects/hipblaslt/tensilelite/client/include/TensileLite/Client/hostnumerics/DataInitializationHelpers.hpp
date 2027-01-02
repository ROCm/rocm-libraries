// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// TensileLite initialization modes and scale layouts for MX operands.

#include "DataInitialization.hpp"
#include <TensileLite/Client/hostnumerics/MxScaleStorageLayout.hpp>
#include <roc/hostnumerics/mx.hpp>

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace TensileLite::Client::hostnumerics::detail
{
    inline bool isMaf(InitMode mode)
    {
        return mode == InitMode::Maf2_0 || mode == InitMode::Maf2_0UnitScale
               || mode == InitMode::Maf1_0;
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

    inline bool isUnsignedExponentScale(roc::hostnumerics::ScalarType type)
    {
        return type == roc::hostnumerics::ScalarType::E8M0
               || type == roc::hostnumerics::ScalarType::E8M0Zero;
    }

    roc::hostnumerics::MxTensor generateMxData(rocisa::DataType         dataType,
                                               rocisa::DataType         scaleType,
                                               roc::hostnumerics::Shape shape,
                                               size_t                   leadingDimension,
                                               size_t                   blockAxis,
                                               size_t                   blockSize,
                                               InitMode                 dataInitialization,
                                               InitMode                 scaleInitialization,
                                               uint64_t                 seed,
                                               bool                     independentData,
                                               size_t                   operand    = 0,
                                               size_t                   batchIndex = 0);

    // Keep the maximum E8M0 code per free-dimension tile, or the first
    // code for MAF initialization and other scale formats.
    roc::hostnumerics::Tensor
        tileMxScalesAlongFreeDimension(const roc::hostnumerics::Tensor& scales,
                                       size_t                           freeAxis,
                                       size_t                           freeBlock,
                                       InitMode dataInit = InitMode::Random);

    // Vary finite E8M0 exponents across adjacent tiles and K blocks.
    roc::hostnumerics::Tensor varyMxScaleTiles(const roc::hostnumerics::Tensor& scales,
                                               size_t                           freeAxis);
} // namespace TensileLite::Client::hostnumerics::detail
