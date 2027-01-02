#pragma once

#include "config.h"

#include <array>

// The compiled set of direct_flex_wgrad configs.
//
// Free of device code: the autoshard generator includes this header on the host to count the
// configs it must instantiate.

namespace hipconv::cdna4::direct_flex_wgrad
{

// The direct_flex_wgrad configs.
//
// A config stores dW directly or splits the reduction axis and stores partials. It addresses a
// tensor under 2 GiB from its start, or a larger one from buffer bases that move every few steps.
// A conv3d takes a depth config, which addresses from the tensors' start. A 3 × 3 layer also takes
// the configs whose cell holds the whole filter at C(64) × K(64) or C(32) × K(128). The
// tile_k = 160 configs divide K = 320, 640 and 1280 into whole tiles.
constexpr auto configs = std::array<Config, 20>{
    Config{.taps = 3},
    Config{.taps = 3, .no_splits = false},
    Config{.taps = 3, .rebase = true},
    Config{.taps = 3, .no_splits = false, .rebase = true},
    Config{.taps = 3, .depth = true},
    Config{.taps = 3, .no_splits = false, .depth = true},
    Config{.taps = 3, .rows = 3, .tile_c = 64, .tile_k = 64},
    Config{.taps = 3, .no_splits = false, .rows = 3, .tile_c = 64, .tile_k = 64},
    Config{.taps = 3, .depth = true, .rows = 3, .tile_c = 64, .tile_k = 64},
    Config{.taps = 3, .no_splits = false, .depth = true, .rows = 3, .tile_c = 64, .tile_k = 64},
    Config{.taps = 3, .rows = 3, .tile_c = 32, .tile_k = 128},
    Config{.taps = 3, .no_splits = false, .rows = 3, .tile_c = 32, .tile_k = 128},
    Config{.taps = 3, .depth = true, .rows = 3, .tile_c = 32, .tile_k = 128},
    Config{.taps = 3, .no_splits = false, .depth = true, .rows = 3, .tile_c = 32, .tile_k = 128},
    Config{.taps = 3, .tile_k = 160},
    Config{.taps = 3, .no_splits = false, .tile_k = 160},
    Config{.taps = 5, .tile_c = 64},
    Config{.taps = 5, .no_splits = false, .tile_c = 64},
    Config{.taps = 5, .depth = true, .tile_c = 64},
    Config{.taps = 5, .no_splits = false, .depth = true, .tile_c = 64},
};

constexpr int num_configs = static_cast<int>(configs.size());

} // namespace hipconv::cdna4::direct_flex_wgrad
