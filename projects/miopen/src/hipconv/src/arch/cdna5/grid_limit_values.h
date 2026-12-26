#pragma once

#include <cstdint>

// The launch limits of grid_limits.h, without the HIP runtime it pulls in, so that host-only
// sources such as kernel configurations and their selectors can test them.
namespace hipconv::cdna5
{

// HIP's advertised limit on grid y and z (hipDeviceProp_t::maxGridSize).
//
// A launch with grid z of 98,304 failed on gfx1250; see docs/gpu-reference.md.
constexpr unsigned max_grid_yz = 65535;

// The work items a launch holds in grid x: the dispatch packet's grid size is 32 bits.
constexpr uint64_t max_grid_x_items = UINT32_MAX;

} // namespace hipconv::cdna5
