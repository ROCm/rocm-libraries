#pragma once

#include "config.h"

#include <array>

namespace hipconv::cdna4::lowk_fprop
{

// docs/algorithms/direct/lowk-fprop-cdna4.md, "Config table".
constexpr std::array<Config, 18> configs = {{
    {.kh = 3, .sh = 2, .pack = false, .qt = 16, .ni = 16, .nw = 8, .nks = 5, .dg = 3, .nslot = 8},
    {.kh = 3, .sh = 2, .pack = true, .qt = 16, .ni = 16, .nw = 8, .nks = 5, .dg = 3, .nslot = 8},
    {.kh = 5, .sh = 2, .pack = false, .qt = 16, .ni = 9, .nw = 4, .nks = 6, .dg = 2, .nslot = 6},
    {.kh = 5, .sh = 2, .pack = true, .qt = 16, .ni = 9, .nw = 4, .nks = 6, .dg = 2, .nslot = 6},
    {.kh = 3, .sh = 1, .pack = false, .qt = 32, .ni = 4, .nw = 1, .nks = 4, .dg = 4, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = true, .qt = 32, .ni = 4, .nw = 1, .nks = 4, .dg = 4, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = false, .qt = 32, .ni = 8, .nw = 2, .nks = 4, .dg = 4, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = true, .qt = 32, .ni = 8, .nw = 2, .nks = 4, .dg = 4, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = false, .qt = 32, .ni = 8, .nw = 2, .nks = 6, .dg = 4, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = true, .qt = 32, .ni = 8, .nw = 2, .nks = 6, .dg = 4, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = false, .qt = 16, .ni = 12, .nw = 4, .nks = 8, .dg = 3, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = true, .qt = 16, .ni = 12, .nw = 4, .nks = 8, .dg = 3, .nslot = 5},
    {.kh = 3, .sh = 1, .pack = false, .qt = 16, .ni = 16, .nw = 8, .nks = 5, .dg = 3, .nslot = 8},
    {.kh = 3, .sh = 1, .pack = true, .qt = 16, .ni = 16, .nw = 8, .nks = 5, .dg = 3, .nslot = 8},
    {.kh = 5, .sh = 1, .pack = false, .qt = 32, .ni = 8, .nw = 2, .nks = 6, .dg = 4, .nslot = 5},
    {.kh = 5, .sh = 1, .pack = true, .qt = 32, .ni = 8, .nw = 2, .nks = 6, .dg = 4, .nslot = 5},
    {.kh = 5, .sh = 1, .pack = false, .qt = 16, .ni = 9, .nw = 4, .nks = 6, .dg = 2, .nslot = 6},
    {.kh = 5, .sh = 1, .pack = true, .qt = 16, .ni = 9, .nw = 4, .nks = 6, .dg = 2, .nslot = 6},
}};

constexpr int num_configs = static_cast<int>(configs.size());

template <class F>
constexpr void for_each_config(F&& f)
{
    for(const Config& cfg : configs)
        f(cfg);
}

// Each config fits LDS, keeps its waits within vmcnt and its prefetch within its slots.
constexpr bool table_is_well_formed()
{
    for(const Config& cfg : configs)
    {
        if(cfg.lds_bytes() > 160 * 1024 || cfg.qt % 16 != 0)
            return false;
        if(cfg.dg * cfg.sh * cfg.loads(0) > 63 || cfg.nslot < (cfg.dg + 1) * cfg.sh)
            return false;
    }
    return true;
}

static_assert(table_is_well_formed(), "a lowk_fprop config does not fit");

} // namespace hipconv::cdna4::lowk_fprop
