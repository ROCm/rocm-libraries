#pragma once

namespace hipconv::cdna4::grouped_pointwise_wgrad
{

struct Config
{
    // Channels and filters per group: 2, 4 or 8.
    int group_size;
    // Workgroups per CU at most, each summing every gridDim-th block of pixels.
    int wgs_per_cu = 1;
    // Pixels a lane has in flight while it accumulates the previous ones.
    int unroll = 4;
};

} // namespace hipconv::cdna4::grouped_pointwise_wgrad
