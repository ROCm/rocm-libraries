// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include <Tensile/PersistentLaunchSettings.hpp>
#include <Tensile/geom.hpp>

namespace TensileLite
{
    // Whether C and D go through the workspace and use its packed strides.
    struct WorkspaceRouting
    {
        bool useWsC      = false;
        bool useWsD      = false;
        bool useWsStride = false;
    };

    // Geometry and argument values resolved once per custom launch.
    struct CustomKernelLaunchAttributes
    {
        PersistentLaunchSettings launch;
        int                      computeUnits = 1;
        dim3                     tiles{0, 0, 0};
        uint32_t                 gsu          = 0;
        uint32_t                 autoGsu      = 0;
        size_t                   accumulation = 0;
        WorkspaceRouting         routing;
        dim3                     workGroupSize{1, 1, 1};
        dim3                     numWorkGroups{1, 1, 1};
        dim3                     numWorkItems{1, 1, 1};
        dim3                     clusterDim{1, 1, 1};
    };
} // namespace TensileLite
