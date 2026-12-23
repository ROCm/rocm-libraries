#pragma once

#include "config.h"

#include <array>

// The compiled set of stem wgrad configs.
//
// Free of device code so a unit test can name a config without compiling the kernel.

namespace hipconv::cdna4::stem_wgrad
{

// The column a filter of kh rows takes in xs, in halves, at c halves a pixel.
//
// A transposed read drops the address bits below 8 bytes, so stride columns must span whole
// 8-byte units. A half-wave reads eight pixels, 4 * stride columns apart: with an odd number of
// units per output pixel they fall on distinct LDS banks, with twice an odd number they collide
// in pairs, and otherwise in fours or eights. A wider column adds MFMA N blocks; the weights
// pick the faster column of the two pairs timed, 5 x 5 over 3 channels and 7 x 7 over 4
// (docs/algorithms/details/direct/stem-wgrad-cdna4.md).
constexpr int column_halves(int kh, int kw, int c, int stride)
{
    int best = 0, best_cost = 0;
    for(int cs = kh * c; cs < kh * c + 8; ++cs)
    {
        if(stride * cs % 4 != 0)
            continue;
        const int units = stride * cs / 4;
        const int bank  = units % 2 == 1 ? 100 : units % 4 == 2 ? 105 : 130;
        const int cost  = round_up(kw * cs, 16) / 16 * bank;
        if(best == 0 || cost < best_cost)
        {
            best      = cs;
            best_cost = cost;
        }
    }
    return best;
}

// The VGPRs a wave's accumulators may take beside its operands and the offsets of its loads.
constexpr int accumulator_vgprs(int kt)
{
    return kt == 8 ? 100 : kt == 5 ? 140 : 160;
}

constexpr bool fits(const Config& cfg)
{
    // Within the budget, yet they compile with scratch.
    if(cfg.kh == 7 && cfg.stride == 1 && cfg.kt == 3 && cfg.c == 4)
        return false;
    if(cfg.kh == 5 && cfg.stride == 2 && cfg.kt == 3 && cfg.c == 15 && cfg.ts == 2)
        return false;
    return cfg.lds_bytes() <= LDS_BYTES && cfg.kt * cfg.tbw() * 4 <= accumulator_vgprs(cfg.kt);
}

// Whether the kernel compiles the passes for K off a multiple of 8. With them these three
// compile with scratch; such a layer has its other configs.
constexpr bool any_k(const Config& cfg)
{
    if(cfg.c == 1 && cfg.kh == 3 && cfg.stride == 1 && cfg.kt == 4)
        return false;
    if(cfg.c == 1 && cfg.kh == 5 && cfg.stride == 2 && cfg.kt == 2)
        return false;
    if(cfg.c == 6 && cfg.kh == 7 && cfg.stride == 1 && cfg.kt == 2)
        return false;
    return true;
}

// Calls f with each config: per channel count and filter, the filter slices that fit, widest
// first, each at the widest tile that fits. Where two tiles of filters do not fit a wave, the
// waves also split the N blocks.
template <typename F>
constexpr void for_each_config(F&& f)
{
    constexpr int filters[][2] = {{3, 1}, {3, 2}, {5, 2}, {7, 2}, {5, 1}, {7, 1}, {2, 1}};
    // kt, tw, ts
    constexpr int slices[][3] = {{8, 32, 1},
                                 {4, 64, 1},
                                 {3, 64, 1},
                                 {2, 64, 1},
                                 {1, 64, 1},
                                 {3, 64, 2},
                                 {5, 64, 4},
                                 {4, 32, 1},
                                 {2, 32, 1},
                                 {3, 32, 2},
                                 {5, 32, 4},
                                 {1, 32, 1},
                                 {3, 64, 4},
                                 {3, 32, 4}};
    for(int c = 1; c < 16; ++c)
        for(const auto& [k, stride] : filters)
        {
            // The common channel counts get every slice width.
            const int limit = c <= 4 ? 5 : 3;
            int taken[8]    = {};
            int n           = 0;
            bool two        = false;
            for(const auto& [kt, tw, ts] : slices)
            {
                const Config cfg{k,
                                 k,
                                 stride,
                                 kt,
                                 c,
                                 tw,
                                 column_halves(k, k, pixel_halves(c, stride), stride),
                                 ts};
                bool seen = false;
                for(int i = 0; i < n; ++i)
                    seen |= taken[i] == cfg.kch();
                if(n == limit || seen || (ts > 1 && (two || (n > 0 && cfg.kch() < 64))) ||
                   !fits(cfg))
                    continue;
                two |= kt >= 2 && ts == 1 && tw == 64;
                taken[n++] = cfg.kch();
                f(cfg);
            }
        }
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

} // namespace hipconv::cdna4::stem_wgrad
