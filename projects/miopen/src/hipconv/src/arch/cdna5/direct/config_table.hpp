#pragma once

#include "config.hpp"
#include "hipconv/conv_params.hpp"

#include <array>
#include <cstdint>

namespace hipconv::cdna5::direct
{

constexpr auto tile_configs = std::array{
    Config{.tile_size_h = 16, .tile_size_n = 1, .tile_size_w = 16},
    Config{.tile_size_h = 8, .tile_size_n = 4, .tile_size_w = 8},
    Config{.tile_size_h = 16, .tile_size_n = 1, .tile_size_w = 16, .tile_size_k = 128},
    // 512-pixel tile: its ring holds less than two channel tiles next to the weights, so part of
    // the next tile's rows go out while the current one is computed (see tile_size_h_ring).
    Config{.tile_size_h = 16, .tile_size_n = 1, .tile_size_w = 32, .tile_size_k = 128},
    // TF32 stores 4-byte elements, so the 2-byte tiles above do not carry over:
    //   * tile_size_c 128 -> 64: the interleaved weights double buffer makes the fprop TDM row pad
    //     num_buf * tile_size_c dwords, which at 4 bytes is 132 > the 128 dword field maximum.
    //   * tile_size_k 256 -> 128: same limit on the dgrad weight pad, which follows
    //     tile_size_k / tiles_k. It also halves the accumulator, paying for the (big, small)
    //     bf16 pair that doubles every A/B operand register.
    // Both together land the LDS footprint below the 2-byte tiles'.
    Config{.tile_size_h = 16,
           .tile_size_n = 1,
           .tile_size_w = 16,
           .tile_size_k = 128,
           .tile_size_c = 64,
           .elem_bytes  = 4},
    // The batch-folded tile carries over unchanged: only the halved c and k are forced by the pad
    // field.
    Config{.tile_size_h = 8,
           .tile_size_n = 4,
           .tile_size_w = 8,
           .tile_size_k = 128,
           .tile_size_c = 64,
           .elem_bytes  = 4},

    Config{.tile_size_h = 16,
           .tile_size_n = 1,
           .tile_size_w = 16,
           .tile_size_k = 128,
           .tile_size_c = 64,
           .wmma_size_c = 8,
           .reg_tiles_c = 2,
           .elem_bytes  = 4},
    Config{.tile_size_h = 8,
           .tile_size_n = 4,
           .tile_size_w = 8,
           .tile_size_k = 128,
           .tile_size_c = 64,
           .wmma_size_c = 8,
           .reg_tiles_c = 2,
           .elem_bytes  = 4},
};
constexpr auto directions   = std::array{hipconv::Direction::Fprop, hipconv::Direction::Dgrad};
constexpr auto filter_sizes = std::array{
    std::array{1, 1},
    std::array{2, 2},
    std::array{3, 3},
    std::array{4, 4},
    std::array{5, 5},
    std::array{3, 1},
    std::array{1, 3},
    std::array{5, 1},
    std::array{1, 5},
    std::array{1, 7},
    std::array{7, 1},
};
constexpr auto make_configs()
{
    constexpr auto serves = [](const Config& tc, const std::array<int, 2>& f) -> bool {
        return tc.tile_size_n != 4 || f[1] < 4;
    };
    constexpr std::size_t valid_tc_filter_pairs = [&serves] {
        std::size_t n = 0;
        for(auto& tc : tile_configs)
            for(auto& f : filter_sizes)
                if(serves(tc, f))
                    ++n;
        return n;
    }();
    // One strided config per tile and direction, and a single-box dgrad config per tile: the
    // filter and the stride are kernel arguments (see "Boxes" in direct-stride.md).
    constexpr std::size_t strided_tiles = tile_configs.size();
    constexpr std::size_t num_configs =
        (valid_tc_filter_pairs + strided_tiles) * directions.size() + strided_tiles;

    std::array<Config, num_configs> configs;
    std::size_t cfg = 0;
    for(auto& tc : tile_configs)
    {
        for(auto& dir : directions)
        {
            for(auto& f : filter_sizes)
            {
                if(!serves(tc, f))
                    continue;
                auto& c     = configs[cfg++];
                c           = tc;
                c.direction = dir;
                c.kh        = f[0];
                c.kw        = f[1];
                // Need to limit max padding due to LDS shortage
                if(tc.tile_size_n == 4)
                    c.max_px = 4;
            }
        }
    }
    for(auto& tc : tile_configs)
    {
        for(auto& dir : directions)
        {
            auto& c     = configs[cfg++];
            c           = tc;
            c.direction = dir;
            c.strided   = 1;
            if(tc.tile_size_n == 4)
                c.max_px = 4;
        }
        auto& c     = configs[cfg++];
        c           = tc;
        c.direction = hipconv::Direction::Dgrad;
        c.strided   = 2;
        if(tc.tile_size_n == 4)
            c.max_px = 4;
    }
    return configs;
}

// Needed for autoshard
constexpr auto configs    = make_configs();
constexpr int num_configs = configs.size();

} // namespace hipconv::cdna5::direct
