#pragma once

#include "grid_limit_values.h"
#include "launch_params.h"

#include <algorithm>
#include <cstdint>

namespace hipconv::cdna5
{

// A grid extent computed in 64 bits, saturated so that a count past 32 bits fails grid_fits.
inline unsigned grid_extent(int64_t blocks)
{
    return static_cast<unsigned>(std::min<int64_t>(blocks, UINT32_MAX));
}

// Whether HIP accepts a launch: grid y and z within max_grid_yz, and at most max_grid_x_items
// work items in x.
inline bool grid_fits(const LaunchParams& launch)
{
    return launch.grid.y <= max_grid_yz && launch.grid.z <= max_grid_yz &&
           uint64_t(launch.grid.x) * launch.block_size.x <= max_grid_x_items;
}

} // namespace hipconv::cdna5
