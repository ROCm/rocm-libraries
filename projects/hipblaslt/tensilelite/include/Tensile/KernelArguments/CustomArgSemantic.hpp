// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>

#include <Tensile/DataTypes.hpp>
#include <Tensile/EnumStrings.hpp>
#include <tensilelitehost/export.h>

namespace TensileLite
{
    using GeneratorName = std::string_view;
    namespace GeneratorNames
    {
        inline constexpr GeneratorName Shared    = "Shared";
        inline constexpr GeneratorName Tensile   = "Tensile";
        inline constexpr GeneratorName RocRoller = "RocRoller";
    }

    // Every custom argument semantic and its owner. The enum value is its position
    // in the list; logic files and msgpack store the name. Keep the existing order.
    #define CustomArgSemantic_MACRO \
        /* Core GEMM problem args */ \
        X_MACRO(SizeFree0, Shared) \
        X_MACRO(SizeFree1, Shared) \
        X_MACRO(SizeFree2, Shared) \
        X_MACRO(SizeFree3, Shared) \
        X_MACRO(SizeSum, Shared) \
        X_MACRO(SizeSumDiv2, Shared) \
        X_MACRO(SizeSum1, Shared) \
        X_MACRO(SizeSum2, Shared) \
        X_MACRO(StrideA0, Shared) \
        X_MACRO(StrideA1, Shared) \
        X_MACRO(StrideA2, Shared) \
        X_MACRO(StrideB0, Shared) \
        X_MACRO(StrideB1, Shared) \
        X_MACRO(StrideB2, Shared) \
        X_MACRO(StrideC0, Shared) \
        X_MACRO(StrideC1, Shared) \
        X_MACRO(StrideC2, Shared) \
        X_MACRO(StrideD0, Shared) \
        X_MACRO(StrideD1, Shared) \
        X_MACRO(StrideD2, Shared) \
        X_MACRO(StrideE0, Shared) \
        X_MACRO(StrideE1, Shared) \
        X_MACRO(StrideScaleA0, Shared) \
        X_MACRO(StrideScaleA1, Shared) \
        X_MACRO(StrideScaleB0, Shared) \
        X_MACRO(StrideScaleB1, Shared) \
        X_MACRO(StrideA0Bytes, Shared) \
        X_MACRO(StrideB0Bytes, Shared) \
        X_MACRO(StrideC0Bytes, Shared) \
        X_MACRO(StrideD0Bytes, Shared) \
        X_MACRO(StrideMetadata0, Shared) \
        X_MACRO(StrideMetadata1, Shared) \
        X_MACRO(StrideCK, Shared) \
        X_MACRO(Alpha, Shared) \
        X_MACRO(Beta, Shared) \
        X_MACRO(ComputeUnits, Shared) \
        X_MACRO(SplitK, Shared) \
        X_MACRO(OutputBF16, Shared) \
        X_MACRO(Padding, Shared) \
        X_MACRO(ConstantZero, Shared) \
        X_MACRO(ConstantOne, Shared) \
        X_MACRO(DebugPattern, Tensile) \
        /* Pointer args */ \
        X_MACRO(AddressA, Shared) \
        X_MACRO(AddressB, Shared) \
        X_MACRO(AddressC, Shared) \
        X_MACRO(AddressD, Shared) \
        X_MACRO(AddressE, Shared) \
        X_MACRO(AddressMetadata, Shared) \
        X_MACRO(AddressWorkspace, Shared) \
        X_MACRO(AddressFlags, Shared) \
        X_MACRO(AddressSynchronizer, Shared) \
        X_MACRO(AddressTD, Shared) \
        X_MACRO(AddressScaleA, Shared) \
        X_MACRO(AddressScaleB, Shared) \
        X_MACRO(AddressScaleC, Shared) \
        X_MACRO(AddressScaleD, Shared) \
        X_MACRO(AddressMXScaleA, Shared) \
        X_MACRO(AddressMXScaleB, Shared) \
        X_MACRO(AddressScaleAlphaVec, Shared) \
        X_MACRO(AddressBias, Tensile) \
        X_MACRO(AddressAmaxOut, Tensile) \
        X_MACRO(AmaxWS, Tensile) \
        X_MACRO(AmaxSync, Tensile) \
        X_MACRO(Synchronizer, Shared) \
        X_MACRO(DebugBuffer, Tensile) \
        /* Kernel metadata args */ \
        X_MACRO(GemmInfo, Tensile) \
        X_MACRO(GemmCount, Tensile) \
        X_MACRO(InternalArgs, Tensile) \
        X_MACRO(InternalArgs1, Tensile) \
        X_MACRO(TensileInternalArg0, Tensile) \
        X_MACRO(TensileInternalArg1, Tensile) \
        X_MACRO(NumWorkGroups, Tensile) \
        /* Persistent and legacy scheduling args */ \
        X_MACRO(ItersPerTile, Tensile) \
        /* Static StreamK */ \
        X_MACRO(MagicNumberItersPerTile, Tensile) \
        X_MACRO(MagicShiftItersPerTile, Tensile) \
        X_MACRO(TotalIters, Tensile) \
        X_MACRO(SKItersPerWG, Tensile) \
        X_MACRO(SKGrid, Tensile) \
        X_MACRO(SKTilesAndSplit, Tensile) \
        X_MACRO(MagicNumberSizeAlg1, Tensile) \
        X_MACRO(MagicShiftSizeAlg1, Tensile) \
        X_MACRO(MagicNumberSizeAlg2, Tensile) \
        X_MACRO(MagicShiftSizeAlg2, Tensile) \
        /* Epilogue control args */ \
        X_MACRO(BiasType, Tensile) \
        X_MACRO(StrideBias, Tensile) \
        X_MACRO(FactorDim, Tensile) \
        X_MACRO(ActivationTypeArg, Tensile) \
        X_MACRO(ActivationArg, Tensile) \
        X_MACRO(GSUSync, Tensile) \
        /* Random seed args */ \
        X_MACRO(RNDSeed, Tensile) \
        /* The whole fixed-size fused GEMM-A2A kernarg segment */ \
        X_MACRO(FusedA2ASegment, Tensile) \
        /* Appended to preserve existing CustomArgSemantic values. */ \
        X_MACRO(PersistentGrid, Tensile) \
        X_MACRO(BatchOffsetD, Shared) \
        X_MACRO(BatchOffsetC, Shared) \
        X_MACRO(BatchOffsetA, Shared) \
        X_MACRO(BatchOffsetB, Shared) \
        X_MACRO(AddressGateResidual, Tensile) \
        X_MACRO(GateResidualType, Tensile) \
        X_MACRO(StrideGate0, Tensile) \
        X_MACRO(StrideGate1, Tensile) \
        X_MACRO(StrideGate2, Tensile) \
        X_MACRO(StrideE2, Shared) \
        X_MACRO(StrideScaleA2, Shared) \
        X_MACRO(StrideScaleB2, Shared) \
        X_MACRO(StrideMetadata2, Shared) \
        /* rocRoller libdivide workgroup-mapping kernargs. The RR_ prefix keeps \
           them distinct from another generator's WorkgroupMapping. */ \
        X_MACRO(RR_WorkgroupMapping, RocRoller) \
        X_MACRO(RR_MagicMultipleWgm, RocRoller) \
        X_MACRO(RR_MagicShiftAndSignWgm, RocRoller) \
        X_MACRO(RR_MagicMultipleNumTilesN, RocRoller) \
        X_MACRO(RR_MagicShiftAndSignNumTilesN, RocRoller) \
        X_MACRO(RR_QuotientTilesMByWgm, RocRoller) \
        X_MACRO(RR_MagicMultipleWgmTail, RocRoller) \
        X_MACRO(RR_MagicShiftAndSignWgmTail, RocRoller) \
        X_MACRO(RR_QuotientTilesByBlock, RocRoller) \
        X_MACRO(RR_MagicMultipleWgmMainBlock, RocRoller) \
        X_MACRO(RR_MagicShiftAndSignWgmMainBlock, RocRoller) \
        X_MACRO(AddressScaleZeroA, Shared) \
        X_MACRO(ScaleBlockSizeA, Shared) \
        X_MACRO(ESMRuntimeSupported, Tensile) \
        X_MACRO(DeltaPeerD, Tensile) \
        /* Dynamic StreamK */ \
        X_MACRO(TotalItems, Tensile) \
        X_MACRO(SKTiles, Tensile) \
        X_MACRO(SKSplit, Tensile) \
        X_MACRO(SKItersPerWI, Tensile) \
        /* Hybrid StreamK */ \
        X_MACRO(HybridMagicNumberItersPerTileOrTotalItems, Tensile) \
        X_MACRO(HybridMagicShiftItersPerTileOrSKTiles, Tensile) \
        X_MACRO(HybridSKItersPerWGOrSKSplit, Tensile) \
        X_MACRO(HybridSKGridOrSKItersPerWI, Tensile) \
        X_MACRO(HybridSKTilesAndSplitOrSKGrid, Tensile) \
        /* rocRoller Stream-K kernargs, appended after DeltaPeerD. The partial
           tile scratch is AddressWorkspace and the flag region is
           AddressSynchronizer. See RocRollerStreamKKernargs.hpp. */ \
        X_MACRO(RR_SKNumTilesN, RocRoller) \
        X_MACRO(RR_SKNumWGs, RocRoller) \
        X_MACRO(RR_SKNumSKTiles, RocRoller) \
        X_MACRO(RR_SKNumSKTilesPerWG, RocRoller) \
        X_MACRO(RR_SKNumDPTiles, RocRoller) \
        X_MACRO(RR_SKNumDPTilesPerWG, RocRoller) \
        X_MACRO(RR_SKMagicMultipleIters, RocRoller) \
        X_MACRO(RR_SKMagicShiftsIters, RocRoller) \
        X_MACRO(RR_SKMagicMultipleNumTilesN, RocRoller) \
        X_MACRO(RR_SKMagicShiftsNumTilesN, RocRoller) \
        /* int64 ceil(size/tile) for a non-power-of-two macrotile. Other RR_* kernargs are 32-bit. */ \
        X_MACRO(RR_NumTilesM, RocRoller) \
        X_MACRO(RR_NumTilesN, RocRoller) \
        /* K / mxBlockA, truncated: the K extent of A's MX scale tensor. */ \
        X_MACRO(SizeSumScaleA, Shared)

    enum class CustomArgSemantic
    {
        #define X_MACRO(name, owner) name,
        CustomArgSemantic_MACRO
        #undef X_MACRO
        COUNT,
    };

    template <>
    struct EnumStringTraits<CustomArgSemantic>
    {
        static constexpr std::string_view typeName = "CustomArgSemantic";
        static constexpr auto entries = std::to_array<EnumStringEntry<CustomArgSemantic>>(
            {
#define X_MACRO(name, owner) {CustomArgSemantic::name, #name},
                CustomArgSemantic_MACRO
#undef X_MACRO
            });
    };

    static_assert(EnumStrings<CustomArgSemantic>::size()
                  == static_cast<std::size_t>(CustomArgSemantic::COUNT));

    inline constexpr auto customArgOwners = std::to_array<GeneratorName>({
#define X_MACRO(name, owner) GeneratorNames::owner,
        CustomArgSemantic_MACRO
#undef X_MACRO
    });

    constexpr GeneratorName generatorOf(CustomArgSemantic semantic)
    {
        return customArgOwners.at(static_cast<size_t>(semantic));
    }

    enum CustomGridSize
    {
        One,
        TilesX,
        TilesY,
        Batch,
        TilesXY,
        TilesXYBatch,
        StreamKWithBatch,
        StreamKNoBatch,
        TilesXYBatchGSU,
        PersistentGrid,
        PersistentWithBatch,
        PersistentNoBatch,
        TilesYGSU,
        ComputeUnits,
        // Unscoped, so this cannot also be named RocRollerStreamK: that
        // enumerator belongs to CustomWorkspaceType. Logic files still
        // serialize it as "RocRollerStreamK".
        RocRollerStreamKGrid,
        CustomGridSize_Count,
    };

    template <>
    struct EnumStringTraits<CustomGridSize>
    {
        static constexpr std::string_view typeName = "CustomGridSize";
        static constexpr auto entries = std::to_array<EnumStringEntry<CustomGridSize>>(
            {
                {CustomGridSize::One, "One"},
                {CustomGridSize::TilesX, "TilesX"},
                {CustomGridSize::TilesY, "TilesY"},
                {CustomGridSize::Batch, "Batch"},
                {CustomGridSize::TilesXY, "TilesXY"},
                {CustomGridSize::TilesXYBatch, "TilesXYBatch"},
                {CustomGridSize::StreamKWithBatch, "StreamKWithBatch"},
                {CustomGridSize::StreamKNoBatch, "StreamKNoBatch"},
                {CustomGridSize::TilesXYBatchGSU, "TilesXYBatchGSU"},
                {CustomGridSize::PersistentGrid, "PersistentGrid"},
                {CustomGridSize::PersistentWithBatch, "PersistentWithBatch"},
                {CustomGridSize::PersistentNoBatch, "PersistentNoBatch"},
                {CustomGridSize::TilesYGSU, "TilesYGSU"},
                {CustomGridSize::ComputeUnits, "ComputeUnits"},
                {CustomGridSize::RocRollerStreamKGrid, "RocRollerStreamK"},
            });
    };

    static_assert(EnumStrings<CustomGridSize>::size()
                  == static_cast<std::size_t>(CustomGridSize_Count));

    constexpr GeneratorName generatorOf(CustomGridSize grid)
    {
        switch(grid)
        {
        case CustomGridSize::StreamKWithBatch:
        case CustomGridSize::StreamKNoBatch:
        case CustomGridSize::TilesXYBatchGSU:
        case CustomGridSize::PersistentGrid:
        case CustomGridSize::PersistentWithBatch:
        case CustomGridSize::PersistentNoBatch:
        case CustomGridSize::TilesYGSU: return GeneratorNames::Tensile;
        case CustomGridSize::RocRollerStreamKGrid: return GeneratorNames::RocRoller;
        default: return GeneratorNames::Shared;
        }
    }

    enum CustomWorkspaceType
    {
        None,
        SplitK,
        StreamK,
        StreamKWithReduction,
        // rocRoller partials: one tile per workgroup, including an even split.
        RocRollerStreamK,
        CustomWorkspaceType_Count,
    };

    template <>
    struct EnumStringTraits<CustomWorkspaceType>
    {
        static constexpr std::string_view typeName = "CustomWorkspaceType";
        static constexpr auto entries = std::to_array<EnumStringEntry<CustomWorkspaceType>>(
            {
                {CustomWorkspaceType::None, "None"},
                {CustomWorkspaceType::SplitK, "SplitK"},
                {CustomWorkspaceType::StreamK, "StreamK"},
                {CustomWorkspaceType::StreamKWithReduction, "StreamKWithReduction"},
                {CustomWorkspaceType::RocRollerStreamK, "RocRollerStreamK"},
            });
    };

    static_assert(EnumStrings<CustomWorkspaceType>::size()
                  == static_cast<std::size_t>(CustomWorkspaceType_Count));

    constexpr GeneratorName generatorOf(CustomWorkspaceType workspace)
    {
        switch(workspace)
        {
        case CustomWorkspaceType::SplitK:
        case CustomWorkspaceType::StreamK:
        case CustomWorkspaceType::StreamKWithReduction: return GeneratorNames::Tensile;
        case CustomWorkspaceType::RocRollerStreamK: return GeneratorNames::RocRoller;
        default: return GeneratorNames::Shared;
        }
    }

    struct CustomArgDefinition
    {
        CustomArgType type;
        CustomArgSemantic semantic;
        size_t padding = 0;
        size_t index   = 0;
    };

    inline std::string toString(CustomArgDefinition arg)
    {
        auto s = toString(arg.type) + " " + toString(arg.semantic);
        if(arg.padding > 0)
            s += " padding:" + std::to_string(arg.padding);
        return s;
    }

    inline std::ostream& operator<<(std::ostream& stream, const CustomArgDefinition& arg)
    {
        return stream << toString(arg);
    }

    inline std::istream& operator>>(std::istream& stream, CustomArgDefinition& arg)
    {
        std::string strType;
        std::string strSemantic;
        stream >> strType >> strSemantic;
        arg.type     = enumFromString<CustomArgType>(strType);
        arg.semantic = enumFromString<CustomArgSemantic>(strSemantic);
        return stream;
    }
} // namespace TensileLite
