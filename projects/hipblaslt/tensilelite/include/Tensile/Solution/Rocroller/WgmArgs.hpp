// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <stdexcept>
#include <string>

#include <Tensile/KernelArguments.hpp>
#include <Tensile/KernelArguments/CustomArgSemantic.hpp>
#include <Tensile/Solution/Rocroller/ArgState.hpp>

namespace TensileLite
{
    namespace RocRoller
    {
        struct WgmArgs
        {
            template <CustomArgSemantic Semantic>
            static void appendOne(ArgState&                  context,
                                  KernelArguments&           args,
                                  CustomArgDefinition const& arg)
            {
                auto const name = EnumStrings<CustomArgSemantic>::name(Semantic);
                // Tile counts must keep their full width in the kernel argument buffer.
                if constexpr(Semantic == CustomArgSemantic::RR_NumTilesM
                             || Semantic == CustomArgSemantic::RR_NumTilesN)
                {
                    if(arg.type != CustomArgType::int64)
                        throw std::runtime_error(std::string(name)
                                                 + " needs an int64 kernel argument");
                }

                auto const& wgm = context.rocRollerWgm();
                if constexpr(Semantic == CustomArgSemantic::RR_WorkgroupMapping)
                    args.appendCustomType(name, wgm.workgroupMapping, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicMultipleWgm)
                    args.appendCustomType(name, wgm.magicMultipleWgm, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicShiftAndSignWgm)
                    args.appendCustomType(name, wgm.magicShiftAndSignWgm, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicMultipleNumTilesN)
                    args.appendCustomType(name, wgm.magicMultipleNumTilesN, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicShiftAndSignNumTilesN)
                    args.appendCustomType(name, wgm.magicShiftAndSignNumTilesN, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_QuotientTilesMByWgm)
                    args.appendCustomType(name, wgm.quotientTilesMByWgm, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicMultipleWgmTail)
                    args.appendCustomType(name, wgm.magicMultipleWgmTail, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicShiftAndSignWgmTail)
                    args.appendCustomType(name, wgm.magicShiftAndSignWgmTail, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_QuotientTilesByBlock)
                    args.appendCustomType(name, wgm.quotientTilesByBlock, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicMultipleWgmMainBlock)
                    args.appendCustomType(name, wgm.magicMultipleWgmMainBlock, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_MagicShiftAndSignWgmMainBlock)
                    args.appendCustomType(name, wgm.magicShiftAndSignWgmMainBlock, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_NumTilesM)
                    args.appendCustomType(name, wgm.numTilesM, arg.type);
                else if constexpr(Semantic == CustomArgSemantic::RR_NumTilesN)
                    args.appendCustomType(name, wgm.numTilesN, arg.type);
                else
                    static_assert(false, "Missing rocRoller WGM argument writer");
            }
        };
    }
}
