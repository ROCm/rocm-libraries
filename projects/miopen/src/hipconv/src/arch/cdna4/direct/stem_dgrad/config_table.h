#pragma once

#include "config.h"

#include <array>

// The compiled set of stem_dgrad configs.
//
// Free of device code so a unit test can name a config without compiling the kernel.

namespace hipconv::cdna4::stem_dgrad
{

constexpr bool fits(const Config& cfg)
{
    return cfg.ne() % cfg.r == 0 && cfg.ne() % cfg.g() == 0 && cfg.dg >= 2 &&
           cfg.lds_bytes() <= LDS_BYTES && cfg.max_vmcnt() <= MAX_VMCNT && cfg.waves() <= 8;
}

// Per filter and channel block, a few filter slices kl(), each at the fastest kbw, wk, r and dg of
// a sweep on 68 stem layers (docs/algorithms/direct/stem-dgrad-cdna4.md, "Config table").
// Channel blocks of more than 4 channels take one or two slices that fit their
// registers, at the rows per barrier and ring depth of the 4-channel configs.
struct Entry
{
    int kh, stride, kbw, wk, mb, r, dg;
};
constexpr Entry entries[] = {
    // 3 x 3, stride 1
    {3, 1, 1, 1, 1, 2, 3},
    {3, 1, 3, 1, 1, 2, 2},
    {3, 1, 6, 1, 1, 1, 3},
    {3, 1, 8, 1, 1, 2, 3},
    {3, 1, 3, 1, 2, 2, 2},
    {3, 1, 2, 1, 3, 2, 2},
    {3, 1, 2, 1, 4, 2, 2},
    // 3 x 3, stride 2
    {3, 2, 1, 2, 1, 1, 3},
    {3, 2, 2, 2, 1, 1, 2},
    {3, 2, 6, 2, 1, 1, 2},
    {3, 2, 2, 2, 2, 1, 2},
    {3, 2, 8, 2, 2, 2, 2},
    {3, 2, 2, 1, 3, 1, 2},
    {3, 2, 2, 2, 3, 1, 2},
    {3, 2, 2, 1, 4, 1, 2},
    // 5 x 5, stride 2
    {5, 2, 1, 1, 1, 1, 2},
    {5, 2, 3, 1, 1, 1, 2},
    {5, 2, 3, 2, 1, 1, 3},
    {5, 2, 3, 1, 2, 1, 2},
    {5, 2, 3, 1, 3, 1, 2},
    {5, 2, 2, 1, 4, 1, 2},
    // 7 x 7, stride 2
    {7, 2, 1, 1, 1, 2, 2},
    {7, 2, 2, 1, 1, 2, 2},
    {7, 2, 3, 1, 1, 2, 2},
    {7, 2, 4, 1, 1, 1, 3},
    {7, 2, 6, 1, 1, 2, 2},
    {7, 2, 4, 2, 1, 1, 3},
    {7, 2, 3, 1, 2, 2, 2},
    {7, 2, 2, 1, 3, 2, 2},
    {7, 2, 2, 1, 4, 2, 2},
};

constexpr Config to_config(const Entry& e)
{
    return {
        .kh = e.kh, .stride = e.stride, .kbw = e.kbw, .wk = e.wk, .mb = e.mb, .r = e.r, .dg = e.dg};
}

template <class F>
constexpr void for_each_config(F&& f)
{
    for(const Entry& e : entries)
        f(to_config(e));
}

constexpr int num_configs = [] {
    int n = 0;
    for_each_config([&](const Config&) { ++n; });
    return n;
}();

constexpr std::array<Config, num_configs> configs = [] {
    std::array<Config, num_configs> table{};
    int n = 0;
    for_each_config([&](const Config& cfg) { table[n++] = cfg; });
    return table;
}();

// Every entry fits, and no two of a filter and channel block share a filter slice.
constexpr bool table_is_well_formed()
{
    for(int i = 0; i < num_configs; ++i)
    {
        if(!fits(configs[i]))
            return false;
        for(int j = 0; j < i; ++j)
            if(configs[j].kh == configs[i].kh && configs[j].stride == configs[i].stride &&
               configs[j].mb == configs[i].mb && configs[j].kl() == configs[i].kl())
                return false;
    }
    return true;
}

static_assert(table_is_well_formed(), "a stem_dgrad config does not fit or repeats a slice");

} // namespace hipconv::cdna4::stem_dgrad
