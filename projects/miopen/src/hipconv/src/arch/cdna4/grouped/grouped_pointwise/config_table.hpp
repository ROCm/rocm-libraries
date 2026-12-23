#pragma once

#include "config.hpp"

#include <iterator>

// Intentionally free of device code: the autoshard generator includes this header on the host.

namespace hipconv::cdna4::grouped_pointwise
{

// A lane reloads its G filters, 16 * G bytes, for each pixels_per_lane pixels it computes. Over
// n64 128-channel 1x1s, 8c ran 0.95 ms at one pixel and 0.355 at eight; 4c gained 7% from two
// pixels and 2c lost 2%.
constexpr Config configs[] = {
    {.group_size = 2, .direction = Direction::Fprop, .pixels_per_lane = 1},
    {.group_size = 2, .direction = Direction::Dgrad, .pixels_per_lane = 1},
    {.group_size = 4, .direction = Direction::Fprop, .pixels_per_lane = 2},
    {.group_size = 4, .direction = Direction::Dgrad, .pixels_per_lane = 2},
    {.group_size = 8, .direction = Direction::Fprop, .pixels_per_lane = 8},
    {.group_size = 8, .direction = Direction::Dgrad, .pixels_per_lane = 8},
};

constexpr int num_configs = static_cast<int>(std::size(configs));

} // namespace hipconv::cdna4::grouped_pointwise
