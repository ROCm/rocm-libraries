#pragma once

#include "config.h"

#include <array>

namespace hipconv::cdna4::lowk_wgrad
{

// One config per filter count; docs/algorithms/direct/lowk-wgrad-cdna4.md, "Config table".
constexpr std::array<Config, 4> configs = {{
    {.kh = 3, .k = 8, .nb = 3},
    {.kh = 3, .k = 16, .nb = 3},
    {.kh = 3, .k = 24, .nb = 3},
    {.kh = 3, .k = 32, .nb = 2},
}};

constexpr int num_configs = static_cast<int>(configs.size());

template <class F>
constexpr void for_each_config(F&& f)
{
    for(const Config& cfg : configs)
        f(cfg);
}

// A dy pixel is whole 16-byte chunks, and no two configs share a filter count.
constexpr bool table_is_well_formed()
{
    for(int i = 0; i < num_configs; ++i)
    {
        if(configs[i].k % 8 != 0)
            return false;
        for(int j = 0; j < i; ++j)
            if(configs[j].kh == configs[i].kh && configs[j].k == configs[i].k)
                return false;
    }
    return true;
}

static_assert(table_is_well_formed(), "a lowk_wgrad config repeats a filter count");

} // namespace hipconv::cdna4::lowk_wgrad
