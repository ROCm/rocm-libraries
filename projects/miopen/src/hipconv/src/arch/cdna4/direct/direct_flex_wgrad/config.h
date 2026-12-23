#pragma once

// The parameters one direct_flex_wgrad kernel is compiled for.
// docs/algorithms/direct/direct-flex-wgrad-cdna4.md is the algorithm.

#include "../direct_wgrad/config.h"

#include <bit>

namespace hipconv::cdna4::direct_flex_wgrad
{
static constexpr int WAVE_SIZE = 64;
static constexpr int WAVES     = 8;

// Two wave groups of four waves, each C(2) × K(2), compute the workgroup tile.
//
// The tile is Config::rows × Config::taps taps × C(tile_c) × K(tile_k). The groups hold its C
// halves, or its K halves when a C half would be narrower than C(32); see Config::split_k.
static constexpr int GROUP_WAVES_K   = 2;
static constexpr int WAVES_PER_GROUP = WAVES / 2;

// Positions of the reduction axis one main-loop step consumes.
// Equals the depth of one direct_wgrad operand tile, which run_step loads once per step.
static constexpr int STEP = 32;
static_assert(STEP == direct_wgrad::MFMA_K);

struct Config
{
    // T, the taps of one filter row in a cell.
    //
    // A row of Kw taps divides into chunks; see
    // docs/algorithms/details/direct/direct-flex-wgrad-chunks.md.
    int taps;

    // LDS stages of the multi-buffered global-to-LDS ring; the loads run stages - 1 steps ahead.
    int stages = 3;

    // Whether each workgroup stores its tile of dW directly, with no split of the reduction axis.
    bool no_splits = true;

    // Whether a wave moves its input and dY bases every rebase_steps steps, for tensors past 2 GiB.
    // See StepLoader.
    bool rebase = false;

    // Whether the layer is a conv3d.
    // Positions carry a depth digit, and cells run over filter depth and row.
    bool depth = false;

    // Tap windows per wave group in an LDS stage; 0 means taps.
    //
    // A chunk shorter than cfg.taps keeps cfg's window layout, so tap s has the same LDS address in
    // every tap-count loop.
    int windows = 0;

    // Filter rows in a cell: 1, or 3 for a cell that holds all of a 3 × 3 filter.
    int rows = 1;

    // The workgroup's C and K tile.
    int tile_c = 128;
    int tile_k = 128;

    constexpr int prefetch() const { return stages - 1; }
    constexpr int row_windows() const { return windows > 0 ? windows : taps; }
    // Tap windows per wave group in an LDS stage, and taps per cell.
    constexpr int stage_windows() const { return rows * row_windows(); }
    constexpr int cell_taps() const { return rows * taps; }
    // Whether the wave groups split K in place of C.
    //
    // A C half narrower than C(32) gives LDS rows that direct_wgrad::TransposeSwizzle cannot keep
    // free of bank conflicts.
    constexpr bool split_k() const { return tile_c < 64; }
    // Sets of input windows per LDS stage: one per wave group, or one when the groups split K.
    constexpr int in_groups() const { return split_k() ? 1 : 2; }
    constexpr int group_c() const { return split_k() ? tile_c : tile_c / 2; }
    constexpr int group_k() const { return split_k() ? tile_k / 2 : tile_k; }
    // Whether the eight waves share all of a step's loads.
    //
    // They do in a three-row cell, and in a one-row cell whose wave group's C is under C(64), whose
    // tap window has fewer parts than a wave group has waves.
    constexpr bool shared_loads() const { return rows > 1 || group_c() < 64; }
    constexpr int wave_c() const { return group_c() / 2; }
    constexpr int wave_k() const { return group_k() / GROUP_WAVES_K; }
    // Whether the waves run mfma_f32_32x32x16.
    //
    // They do with C(32) and at least K(32) per wave, in a config that stores dW directly. K past
    // the last whole K(32) runs on mfma_f32_16x16x32.
    constexpr bool mfma32() const { return no_splits && wave_c() == 32 && wave_k() >= 32; }
    // Channels of dY's LDS row: tile_k rounded up to a power of two.
    // Those are the widths direct_wgrad::TransposeSwizzle accepts.
    constexpr int delta_cols() const
    {
        return static_cast<int>(std::bit_ceil(static_cast<unsigned>(tile_k)));
    }
    constexpr int threads() const { return WAVE_SIZE * WAVES; }

    constexpr bool operator==(const Config&) const = default;
};

// cfg with `taps` taps, for a chunk that holds fewer than cfg.taps.
constexpr Config with_taps(const Config& cfg, int taps)
{
    Config sub  = cfg;
    sub.taps    = taps;
    sub.windows = cfg.row_windows();
    return sub;
}

// A direct_wgrad Config with this kernel's wave tile.
//
// direct_wgrad's operand loaders and register tile types read only kw (T here) and the wave tile;
// the other fields name one valid arrangement of eight waves.
constexpr direct_wgrad::Config wave_tile(const Config& cfg)
{
    return direct_wgrad::Config{.kh       = 1,
                                .kw       = cfg.cell_taps(),
                                .wave_c16 = cfg.wave_c() / 16,
                                .wave_k16 = cfg.wave_k() / 16,
                                .waves_c  = 4,
                                .waves_k  = 2};
}

} // namespace hipconv::cdna4::direct_flex_wgrad
