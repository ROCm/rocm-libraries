#pragma once

#include "config.hpp"

#include <iterator>

// Intentionally free of device code: the autoshard generator includes this header on the host.

namespace hipconv::cdna4::grouped_pointwise_wgrad
{

constexpr Config configs[] = {
    {.group_size = 2},
    {.group_size = 4},
    {.group_size = 8},
};

constexpr int num_configs = static_cast<int>(std::size(configs));

} // namespace hipconv::cdna4::grouped_pointwise_wgrad
