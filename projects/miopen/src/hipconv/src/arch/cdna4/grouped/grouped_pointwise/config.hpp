#pragma once

#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::grouped_pointwise
{

struct Config
{
    // Channels and filters per group: 2, 4 or 8.
    int group_size;
    Direction direction = Direction::Fprop;
    // Pixels a lane computes, which reuse the filters it loads.
    int pixels_per_lane = 1;
};

} // namespace hipconv::cdna4::grouped_pointwise
