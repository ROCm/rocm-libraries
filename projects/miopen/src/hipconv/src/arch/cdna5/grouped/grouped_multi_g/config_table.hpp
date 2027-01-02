#pragma once

#include "config.hpp"
#include <array>

namespace hipconv::cdna5::grouped_multi_g
{

// One stride/dilation/direction family, stamped out for each group size so a
// single kernel TU serves G in {4,8,16,32} (G<=16 via the GPW-packing kernel,
// G=32 via the full-K / two-M-tile kernel; launch_impl dispatches on
// group_size).
//   * Fprop stride=1 dil=1 / Dgrad stride=1 dil=1: prefetch_depth=3 (2 TDM
//     row-loads in flight) is the measured sweet spot.
//   * Fprop stride=2 dil=1 / Dgrad dil=2: the stride-2/dilation-2 pair; dgrad
//     dil=2 uses prefetch_depth=2 since only every other virtual row loads.
// Each group size takes that depth. Two stride-1 dgrad shapes take a measured
// exception: n64_h162_w92_c512_k512_kh3_kw3_g32 runs PF=2, and
// n64_h182_w322_c128_k128_kh3_kw3_g16 runs PF=4. The kernel and its LDS ring
// read cfg.prefetch_depth, so the descriptor names the depth that runs.
//
// Stride-1 fprop and dgrad carry every legal (h_split, waves_per_simd) pair. Splits
// 3 and 6 use 3 waves/SIMD; 2 uses 2, 3, or 4; 4 and 8 use 2 or 4; 1 uses
// 2, 3, or 4; 12 uses 3 and 16 uses 4. Each Split's third field is
// waves_per_wg. Splits 1, 2, and 4 keep a 4-wave workgroup, and split 1 also
// has 8-wave workgroups at 2 or 4 waves/SIMD. Split 3 is 3 waves: 3 per SIMD
// leaves no room for a 4th. Splits 6, 8, 12, and 16 have as many waves per
// workgroup as the split. The other variants have (1, 4) with 4 or 8 waves
// per workgroup. G=32 uses the same pairs, one group per wave.
constexpr auto make_configs()
{
    struct Variant
    {
        int stride;
        int dilation;
        int prefetch_depth;
        hipconv::Direction direction;
    };
    struct Split
    {
        int h_split;
        int waves_per_simd;
        int waves_per_wg;
    };
    struct LoopVariant
    {
        int tiles;
        bool pertile;
    };

    constexpr auto group_sizes   = std::array{4, 8, 16, 32};
    constexpr auto stride1_fprop = std::array<Split, 16>{{
        {1, 4, 4},
        {1, 4, 8},
        {1, 2, 8},
        {1, 3, 4},
        {1, 2, 4},
        {2, 4, 4},
        {2, 3, 4},
        {2, 2, 4},
        {3, 3, 3},
        {4, 4, 4},
        {4, 2, 4},
        {6, 3, 6},
        {8, 4, 8},
        {8, 2, 8},
        {12, 3, 12},
        {16, 4, 16},
    }};
    constexpr auto plain         = std::array<Split, 2>{{{1, 4, 4}, {1, 4, 8}}};
    constexpr auto variants      = std::array<Variant, 4>{{
        {1, 1, 3, hipconv::Direction::Fprop}, // stride-1 fprop
        {1, 1, 3, hipconv::Direction::Dgrad}, // stride-1 dgrad
        {2, 1, 3, hipconv::Direction::Fprop}, // stride-2 fprop
        {1, 2, 2, hipconv::Direction::Dgrad}, // dilation-2 dgrad
    }};

    // The two measured dgrad exceptions, appended after the variant stamp.
    constexpr int n_dgrad_pf_overrides = 2;
    // Stride-1 fprop and dgrad, splits 1..4, at the wave counts those splits
    // allow, for prefetch 2 and 4 (3 is the variant above). Split 1 also gets
    // 1 wave/SIMD at prefetch 2, 3, and 4. Two of those cells are the dgrad
    // overrides, so they are not stamped again.
    // Stride-1 fprop is stamped once per loop variant. G<=16 covers one tile and the two- and
    // four-tile per-tile orders; their all-tile order is never faster, and auto-config does
    // not name it. G=32 supports one and two tiles; its row body is always all-tile. Other
    // layers stay on the one-tile order.
    constexpr int n_sweep_pairs = 9;
    constexpr auto le16_modes   = std::array<LoopVariant, 3>{{{1, false}, {2, true}, {4, true}}};
    constexpr auto g32_modes    = std::array<LoopVariant, 2>{{{1, false}, {2, false}}};
    constexpr int n_fprop_modes =
        static_cast<int>(le16_modes.size()) * 3 + static_cast<int>(g32_modes.size()); // 11
    constexpr auto sweep_splits = std::array<Split, n_sweep_pairs>{{
        {1, 4, 4},
        {1, 3, 4},
        {1, 2, 4},
        {2, 4, 4},
        {2, 3, 4},
        {2, 2, 4},
        {3, 3, 3},
        {4, 4, 4},
        {4, 2, 4},
    }};
    // The sweep cells (prefetch 2 and 4, and the split-1 single-wave cells) are stamped for the
    // one-tile order only, plus the one multi-tile cell the auto-config can name at those
    // depths: G<=16 per-tile two tiles at split 4 and prefetch 4 (it ties or wins there on fp16
    // and bf16). Every other multi-tile cell lives at the stamp above, prefetch 3 over the 16
    // splits. A multi-tile sweep cell no layer selects is a kernel that compiles and never runs.
    constexpr auto keeps_multi_tile_sweep_cell =
        [](const LoopVariant& mode, const Split& s, int pf) {
        return mode.tiles == 2 && mode.pertile && pf == 4 && s.h_split == 4;
    };
    constexpr int n_multi_tile_sweep = [&] {
        int n = 0;
        for(int g : group_sizes)
            for(int pf : {2, 4})
                for(const auto& s : sweep_splits)
                    for(const auto& m : le16_modes)
                        if(g <= 16 && keeps_multi_tile_sweep_cell(m, s, pf))
                            ++n;
        for(int pf : {2, 4})
            for(const auto& s : sweep_splits)
                for(const auto& m : g32_modes)
                    if(keeps_multi_tile_sweep_cell(m, s, pf))
                        ++n;
        return n;
    }();
    // Fprop and dgrad, one-tile, at both sweep depths over the nine pairs (the two dgrad
    // overrides are not stamped again), the split-1 single-wave cells at three depths, and the
    // multi-tile cells above.
    constexpr int n_sweep = group_sizes.size() * 2 * 2 * n_sweep_pairs - n_dgrad_pf_overrides +
                            group_sizes.size() * 2 * 3 + n_multi_tile_sweep;
    constexpr int n_s1        = static_cast<int>(stride1_fprop.size());
    constexpr auto sweep_dirs = std::array{hipconv::Direction::Fprop, hipconv::Direction::Dgrad};
    constexpr auto g64_splits = std::array<Split, 2>{{{1, 2, 4}, {2, 2, 4}}};
    struct DepthStore
    {
        int prefetch_depth;
        bool lds_store;
    };
    constexpr auto g64_pair_cells = std::array<DepthStore, 3>{{{3, false}, {4, false}, {4, true}}};
    constexpr int n_g64 =
        static_cast<int>(sweep_dirs.size() * g64_splits.size() * (2 + g64_pair_cells.size()));
    // The 8-wave split-1 workgroups are stamped for one tile only: auto-config never names a
    // multi-tile wave at split 1 with 8 waves.
    constexpr auto one_tile_only = [](const Split& s) {
        return s.h_split == 1 && s.waves_per_wg == 8;
    };
    constexpr int n_one_tile_only = [&] {
        int n = 0;
        for(const auto& s : stride1_fprop)
            if(one_tile_only(s))
                ++n;
        return n;
    }();
    // One-tile stride-1 fprop and dgrad also come with the LDS-staged store, over the 16 splits
    // at prefetch 3. Multi-tile cells always stage in LDS; every other cell stores directly.
    constexpr int n_lds_t1  = group_sizes.size() * 2 * n_s1;
    constexpr int n_configs = n_lds_t1 + n_fprop_modes * n_s1 -
                              n_one_tile_only * (n_fprop_modes - group_sizes.size()) +
                              group_sizes.size() * n_s1 +
                              group_sizes.size() * static_cast<int>(variants.size() - 2) *
                                  static_cast<int>(plain.size()) +
                              n_dgrad_pf_overrides + n_sweep + n_g64;
    std::array<Config, n_configs> configs{};
    std::size_t cfg = 0;
    for(int g : group_sizes)
        for(const auto& v : variants)
        {
            const bool stride1  = v.stride == 1 && v.dilation == 1;
            const Split* splits = stride1 ? stride1_fprop.data() : plain.data();
            const int split_count =
                stride1 ? static_cast<int>(stride1_fprop.size()) : static_cast<int>(plain.size());
            const bool widen = stride1 && v.direction == hipconv::Direction::Fprop;
            const int n_mode = !widen ? 1 : (g == 32 ? g32_modes.size() : le16_modes.size());
            for(int i = 0; i < split_count; ++i)
            {
                const Split& s = splits[i];
                for(int m = 0; m < n_mode; ++m)
                {
                    const LoopVariant mode =
                        widen ? (g == 32 ? g32_modes[m] : le16_modes[m]) : LoopVariant{1, false};
                    if(mode.tiles > 1 && one_tile_only(s))
                        continue;
                    const int n_store = stride1 && mode.tiles == 1 ? 2 : 1;
                    for(int st = 0; st < n_store; ++st)
                        configs[cfg++] = Config{.waves_per_wg   = s.waves_per_wg,
                                                .group_size     = g,
                                                .stride         = v.stride,
                                                .dilation       = v.dilation,
                                                .prefetch_depth = v.prefetch_depth,
                                                .direction      = v.direction,
                                                .h_split        = s.h_split,
                                                .waves_per_simd = s.waves_per_simd,
                                                .tiles          = mode.tiles,
                                                .pertile        = mode.pertile,
                                                .lds_store      = mode.tiles > 1 || st == 1};
                }
            }
        }
    // h162 g32 dgrad, group size 16, split 1-4. The sweep's best depth is 2.
    configs[cfg++] = Config{.waves_per_wg   = 4,
                            .group_size     = 16,
                            .prefetch_depth = 2,
                            .direction      = hipconv::Direction::Dgrad,
                            .h_split        = 1,
                            .waves_per_simd = 4};
    // w322 g16 dgrad, group size 8, split 1-3. The sweep's best depth is 4.
    configs[cfg++] = Config{.waves_per_wg   = 4,
                            .group_size     = 8,
                            .prefetch_depth = 4,
                            .direction      = hipconv::Direction::Dgrad,
                            .h_split        = 1,
                            .waves_per_simd = 3};
    // Extra prefetch and the split-1 single-wave cells used by the tf32 sweep.
    for(int g : group_sizes)
        for(auto dir : sweep_dirs)
            for(int pf : {2, 4})
                for(const auto& s : sweep_splits)
                {
                    const bool override_pf2 = dir == hipconv::Direction::Dgrad && g == 16 &&
                                              s.h_split == 1 && s.waves_per_simd == 4 && pf == 2;
                    const bool override_pf4 = dir == hipconv::Direction::Dgrad && g == 8 &&
                                              s.h_split == 1 && s.waves_per_simd == 3 && pf == 4;
                    if(override_pf2 || override_pf4)
                        continue;
                    const int n_mode = dir != hipconv::Direction::Fprop
                                           ? 1
                                           : (g == 32 ? g32_modes.size() : le16_modes.size());
                    for(int m = 0; m < n_mode; ++m)
                    {
                        const LoopVariant mode = dir != hipconv::Direction::Fprop
                                                     ? LoopVariant{1, false}
                                                     : (g == 32 ? g32_modes[m] : le16_modes[m]);
                        if(mode.tiles > 1 && !keeps_multi_tile_sweep_cell(mode, s, pf))
                            continue;
                        configs[cfg++] = Config{.waves_per_wg   = s.waves_per_wg,
                                                .group_size     = g,
                                                .stride         = 1,
                                                .dilation       = 1,
                                                .prefetch_depth = pf,
                                                .direction      = dir,
                                                .h_split        = s.h_split,
                                                .waves_per_simd = s.waves_per_simd,
                                                .tiles          = mode.tiles,
                                                .pertile        = mode.pertile,
                                                .lds_store      = mode.tiles > 1};
                    }
                }
    for(int g : group_sizes)
        for(auto dir : sweep_dirs)
            for(int pf : {2, 3, 4})
                configs[cfg++] = Config{.waves_per_wg   = 4,
                                        .group_size     = g,
                                        .stride         = 1,
                                        .dilation       = 1,
                                        .prefetch_depth = pf,
                                        .direction      = dir,
                                        .h_split        = 1,
                                        .waves_per_simd = 1};
    // Group size 64 is the G=32 two-tile kernel over the group's 2x2 grid of 32-channel blocks.
    // A wave takes one output block and its two input blocks as its two tiles. Two tiles at 3 or
    // 4 waves/SIMD spill, so these run at 2 waves/SIMD. Splits 4 and 8 trail split 1 or 2 by
    // 10-35% on all nine workload layers, so only splits 1 and 2 are stamped, each with the
    // direct store and the LDS-staged one.
    for(auto dir : sweep_dirs)
        for(const auto& s : g64_splits)
            for(int st = 0; st < 2; ++st)
                configs[cfg++] = Config{.waves_per_wg   = s.waves_per_wg,
                                        .group_size     = 64,
                                        .stride         = 1,
                                        .dilation       = 1,
                                        .prefetch_depth = 3,
                                        .direction      = dir,
                                        .h_split        = s.h_split,
                                        .waves_per_simd = s.waves_per_simd,
                                        .tiles          = 2,
                                        .pertile        = false,
                                        .lds_store      = st == 1};
    // One tile at group size 64 pairs two waves on one output block, an input block each, and
    // sums the even wave's partials into the odd wave's through LDS at every stored row. This is
    // the tf32 cell: tf32 two tiles spill at 2 waves/SIMD, and at 1 they trail the pair by
    // 1.11-1.25x on the nine workload layers and n128 h48 w32 c384 g6. Prefetch 3 with the staged
    // store spills at split 1 in tf32, so it is not stamped.
    for(auto dir : sweep_dirs)
        for(const auto& s : g64_splits)
            for(const auto& c : g64_pair_cells)
                configs[cfg++] = Config{.waves_per_wg   = s.waves_per_wg,
                                        .group_size     = 64,
                                        .stride         = 1,
                                        .dilation       = 1,
                                        .prefetch_depth = c.prefetch_depth,
                                        .direction      = dir,
                                        .h_split        = s.h_split,
                                        .waves_per_simd = s.waves_per_simd,
                                        .tiles          = 1,
                                        .pertile        = false,
                                        .lds_store      = c.lds_store};
    if(cfg != configs.size())
        throw "grouped config table did not fill every slot";
    return configs;
}

constexpr auto configs    = make_configs();
constexpr int num_configs = configs.size();

} // namespace hipconv::cdna5::grouped_multi_g
