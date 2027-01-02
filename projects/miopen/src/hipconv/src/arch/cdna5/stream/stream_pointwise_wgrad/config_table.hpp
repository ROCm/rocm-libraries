#pragma once

#include "bunnies_mi400_info.hpp"

#include <algorithm>
#include <array>

// Intentionally free of device code: the autoshard generator includes this header on the host.

namespace hipconv::cdna5::stream_pointwise_wgrad
{

constexpr int WAVES     = 8;
constexpr int WAVE_SIZE = bunnies::mi400_info::wave_size;

// A workgroup accumulates a C(c_tile) × K(k_tile) block of dW over its pixels; waves_c × waves_k
// waves split the block and waves_x() split each ring slot's pixels.
struct Config
{
    int c_tile         = 256;
    int k_tile         = 256;
    int waves_c        = 2;
    int waves_k        = 4;
    int x_tile         = 64;
    int prefetch_depth = 3;
    // A grouped layer at 2, 4, 8 or 16 channels and filters per group: c_tile = k_tile channels
    // of whole groups, and each wave computes only the K(16) × C(16) tiles on dW's diagonal.
    bool diag = false;
    // Whole groups per block, pack > 1 at 32 to 128 channels per group: wave column wc takes
    // group wc of the block, and waves_k waves split its filters.
    int pack = 1;

    constexpr int waves_x() const { return WAVES / (waves_c * waves_k); }
    constexpr int c_wave() const { return c_tile / waves_c; }
    constexpr int k_wave() const { return k_tile / (pack * waves_k); }
    constexpr int x_wave() const { return x_tile / waves_x(); }
    // Rows an odd multiple of 32 bytes apart keep the eight rows of a ds_load_tr16_b128 phase in
    // distinct banks.
    static constexpr int pitch(int n) { return (n + 16) / 16 % 2 == 1 ? n + 16 : n + 32; }
    constexpr int x_pitch() const { return pitch(c_tile); }
    constexpr int dy_pitch() const { return pitch(k_tile); }
    constexpr int x_bytes() const { return x_tile * x_pitch() * 2; }
    constexpr int slot_bytes() const { return x_bytes() + x_tile * dy_pitch() * 2; }
    constexpr int ring_bytes() const { return prefetch_depth * slot_bytes(); }
    // Each wave stages its partial in LDS for one TDM store: K(k_wave) rows of C(c_wave) fp32, or
    // a diagonal wave's c_wave / 16 K(16) × C(16) tiles as c_wave rows of C(16). A pitch 4 floats
    // past a multiple of 8 spreads a ds_store_b128 phase over all 16 bank groups.
    constexpr int part_pitch() const { return diag ? 20 : c_wave() + 4; }
    constexpr int part_rows() const { return diag ? c_wave() : k_wave(); }
    constexpr int part_bytes() const { return part_rows() * part_pitch() * 4; }
    constexpr int shared_bytes() const { return std::max(ring_bytes(), WAVES * part_bytes()); }
    constexpr int block_size() const { return WAVES * WAVE_SIZE; }
};

constexpr int SLOT_BUDGET = 72 * 1024;

// The wave split and ring slot of a c_tile × k_tile block: each wave holds at most 128 × 64 fp32
// accumulators (256 VGPRs), and a slot takes at most SLOT_BUDGET bytes.
constexpr Config make_config(int c_tile, int k_tile, int prefetch_depth = 3)
{
    Config cfg{.c_tile = c_tile, .k_tile = k_tile, .prefetch_depth = prefetch_depth};
    cfg.waves_c  = c_tile > 128 ? c_tile / 128 : 1;
    const int cw = c_tile / cfg.waves_c;
    cfg.waves_k  = 1;
    while(k_tile / cfg.waves_k * cw > 128 * 64 && cfg.waves_c * cfg.waves_k < WAVES)
        cfg.waves_k *= 2;
    const int px_bytes = (Config::pitch(c_tile) + Config::pitch(k_tile)) * 2;
    // Fewer waves along X shrink the smallest slot, X(32) per wave, into the budget.
    while(32 * cfg.waves_x() * px_bytes > SLOT_BUDGET && cfg.waves_c * cfg.waves_k < WAVES)
    {
        if(k_tile / cfg.waves_k >= 32)
            cfg.waves_k *= 2;
        else
            cfg.waves_c *= 2;
    }
    const int unit = 32 * cfg.waves_x();
    cfg.x_tile     = std::max(unit, SLOT_BUDGET / px_bytes / unit * unit);
    return cfg;
}

// A diagonal config: each wave takes c_tile / 8 channels, at least one K(16) × C(16) tile, and
// waves_x() waves split the pixels where fewer suffice.
constexpr Config make_diag_config(int tile, int prefetch_depth = 3)
{
    Config cfg{.c_tile = tile, .k_tile = tile, .prefetch_depth = prefetch_depth, .diag = true};
    cfg.waves_c        = std::min(WAVES, tile / 16);
    cfg.waves_k        = 1;
    const int px_bytes = 2 * Config::pitch(tile) * 2;
    const int unit     = 32 * cfg.waves_x();
    cfg.x_tile         = std::max(unit, SLOT_BUDGET / px_bytes / unit * unit);
    return cfg;
}

// A packed config of cg channels and kg filters per group: 256 / max(cg, kg) groups per block, each
// wave at most 128 × 64 accumulators.
constexpr Config make_packed_config(int cg, int kg, int prefetch_depth = 3)
{
    const int pack = 256 / std::max(cg, kg);
    Config cfg{.c_tile         = pack * cg,
               .k_tile         = pack * kg,
               .waves_c        = pack,
               .waves_k        = 1,
               .prefetch_depth = prefetch_depth,
               .pack           = pack};
    while(cg * (kg / cfg.waves_k) > 128 * 64)
        cfg.waves_k *= 2;
    const int px_bytes = (Config::pitch(cfg.c_tile) + Config::pitch(cfg.k_tile)) * 2;
    const int unit     = 32 * cfg.waves_x();
    cfg.x_tile         = std::max(unit, SLOT_BUDGET / px_bytes / unit * unit);
    return cfg;
}

constexpr int TILES[]  = {32, 64, 128, 256};
constexpr int GROUPS[] = {32, 64, 128};

// Packed configs first: on a layer that both take, the stable ranking keeps them ahead of the
// per-group ones.
constexpr auto configs = [] {
    std::array<Config,
               std::size(GROUPS) * std::size(GROUPS) + std::size(TILES) * std::size(TILES) +
                   std::size(TILES)>
        out{};
    int i = 0;
    for(int cg : GROUPS)
        for(int kg : GROUPS)
            out[i++] = make_packed_config(cg, kg);
    for(int ct : TILES)
        for(int kt : TILES)
            out[i++] = make_config(ct, kt);
    for(int t : TILES)
        out[i++] = make_diag_config(t);
    return out;
}();

constexpr int num_configs = static_cast<int>(configs.size());

} // namespace hipconv::cdna5::stream_pointwise_wgrad
