// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include <Tensile/KernelArguments.hpp>
#include <Tensile/KernelArguments/CustomArgSemantic.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKKernargs.hpp>

namespace TensileLite
{
    class ContractionProblemGemm;
    class Hardware;
    struct CustomKernel;

    namespace RocRoller
    {
        struct StreamKArgs
        {
            static constexpr bool isStreamKArg(CustomArgSemantic semantic)
            {
                switch(semantic)
                {
                case CustomArgSemantic::RR_SKNumTilesN:
                case CustomArgSemantic::RR_SKNumWGs:
                case CustomArgSemantic::RR_SKNumSKTiles:
                case CustomArgSemantic::RR_SKNumSKTilesPerWG:
                case CustomArgSemantic::RR_SKNumDPTiles:
                case CustomArgSemantic::RR_SKNumDPTilesPerWG:
                case CustomArgSemantic::RR_SKMagicMultipleIters:
                case CustomArgSemantic::RR_SKMagicShiftsIters:
                case CustomArgSemantic::RR_SKMagicMultipleNumTilesN:
                case CustomArgSemantic::RR_SKMagicShiftsNumTilesN:
                    return true;
                default:
                    return false;
                }
            }

            // Geometry, argument packing and workspace use the same grid rule,
            // including the analytical model and its CU-count fallback.
            static uint32_t streamKGrid(CustomKernel const&           descriptor,
                                        size_t                        workspaceSizePerElemC,
                                        ContractionProblemGemm const& problem,
                                        Hardware const&               hardware);
            static uint32_t validateStreamKGridConditions(CustomKernel const&           descriptor,
                                                          size_t                        workspaceSizePerElemC,
                                                          ContractionProblemGemm const& problem,
                                                          Hardware const&               hardware);
            static bool hasDataParallelTiles(CustomKernel const&           descriptor,
                                             ContractionProblemGemm const& problem,
                                             uint32_t                      grid);

            template <CustomArgSemantic Semantic>
            static void appendOne(StreamKKernargs const&     sk,
                                  KernelArguments&           args,
                                  CustomArgDefinition const& arg)
            {
                auto const name = EnumStrings<CustomArgSemantic>::name(Semantic);
                if constexpr(Semantic == CustomArgSemantic::RR_SKNumTilesN)
                    args.appendCustomType(name, sk.numTilesN, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKNumWGs)
                    args.appendCustomType(name, sk.numWGs, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKNumSKTiles)
                    args.appendCustomType(name, sk.numSKTiles, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKNumSKTilesPerWG)
                    args.appendCustomType(name, sk.numSKTilesPerWG, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKNumDPTiles)
                    args.appendCustomType(name, sk.numDPTiles, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKNumDPTilesPerWG)
                    args.appendCustomType(name, sk.numDPTilesPerWG, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKMagicMultipleIters)
                    args.appendCustomType(name, sk.magicMultipleIters, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKMagicShiftsIters)
                    args.appendCustomType(name, sk.magicShiftsIters, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKMagicMultipleNumTilesN)
                    args.appendCustomType(name, sk.magicMultipleNumTilesN, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_SKMagicShiftsNumTilesN)
                    args.appendCustomType(name, sk.magicShiftsNumTilesN, arg.type);
                else
                    static_assert(sizeof(Semantic) == 0,
                                  "Missing rocRoller Stream-K argument writer");
            }
        };
    }
}
