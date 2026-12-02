// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>

#include <Tensile/EnumStrings.hpp>
#include <Tensile/StreamK.hpp>

#include <origami/types.hpp>

namespace TensileLite
{
    // None selects ordinary GEMM; DataParallel and StreamK use persistent workgroups.
    enum class TileProcessingStrategy
    {
        None,
        DataParallel,
        StreamK,
        Count,
    };

    template <>
    struct EnumStringTraits<TileProcessingStrategy>
    {
        static constexpr std::string_view typeName = "TileProcessingStrategy";
        static constexpr auto entries = std::to_array<EnumStringEntry<TileProcessingStrategy>>(
            {
                {TileProcessingStrategy::None, "None"},
                {TileProcessingStrategy::DataParallel, "DataParallel"},
                {TileProcessingStrategy::StreamK, "StreamK"},
            });
    };

    static_assert(EnumStrings<TileProcessingStrategy>::size()
                  == static_cast<std::size_t>(TileProcessingStrategy::Count));

    struct PersistentLaunchSettings
    {
        TileProcessingStrategy tileProcessingStrategy = TileProcessingStrategy::None;
        StreamK::WorkAssignment workAssignment = StreamK::WorkAssignment::StaticGrid;
        StreamK::WorkAssignment effectiveWorkAssignment = StreamK::WorkAssignment::StaticGrid;
        size_t selectedGrid = 0;
        size_t totalTiles = 0;
        size_t workspaceBytes = 0;
        StreamK::ClusterSchedule clusterSchedule;
        bool clusterGridClamp = false;
        int argsVersion = 0;
        origami::reduction_t reduction = origami::reduction_t::none;
        size_t               grid      = 0;
        // The dynamic decomposition the launch runs, set on the dynamic-queue path.
        std::optional<StreamK::Dynamic::KernelArguments> dynamicSplit;
        // StreamK=5 tri-state (0=OFF default/SK3, 1=ON/SK4, 2=AUTO); see
        // hipblasLtStreamKTileSchedulingMode_t. Ignored when streamK != 5.
        int                  smCountTarget = 0; // 0 = use all device CUs; >0 engages origami heuristic when mode is OFF
    };

    // Source compatibility for consumers using the former launch type.
    using StreamKSettings = PersistentLaunchSettings;
}
