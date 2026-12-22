#pragma once

#include "config.hpp"
#include "hipconv/conv_params.hpp"

#include <array>
#include <cstdint>

namespace hipconv::cdna5::direct_wgrad
{

// clang-format off
constexpr auto storage_configs = std::array{
    Config{.kh = 2, .kw = 2, .tile_size_c = 128, .tile_size_k = 128},
    Config{.kh = 3, .kw = 3, .tile_size_c = 64, .tile_size_k = 128},
    Config{.kh = 4, .kw = 4, .tile_size_c = 32, .tile_size_k = 128},
    Config{.kh = 5, .kw = 5, .tile_size_c = 32, .tile_size_k = 64},
    Config{.kh = 3, .kw = 1, .tile_size_c = 128, .tile_size_k = 128},
    Config{.kh = 1, .kw = 3, .tile_size_c = 128, .tile_size_k = 128},
    Config{.kh = 5, .kw = 1, .tile_size_c = 64, .tile_size_k = 128},
    Config{.kh = 1, .kw = 5, .tile_size_c = 64, .tile_size_k = 128},
    Config{.kh = 3, .kw = 5, .tile_size_c = 32, .tile_size_k = 128},
    Config{.kh = 5, .kw = 3, .tile_size_c = 32, .tile_size_k = 128},
    Config{.kh = 1, .kw = 7, .tile_size_c = 64, .tile_size_k = 128},
    // A 6-row halo takes chunks of 6 rows, and the 24-row rings fit LDS with 64 x 64 tiles.
    Config{.kh = 7, .kw = 1, .tile_size_c = 64, .tile_size_k = 64, .tiles_c = 4, .tiles_k = 2, .ring_size_p = 24, .chunk_size_p = 6},
    // A whole 7 x 7 filter needs 49 accumulator fragments, more VGPRs than a wave has.
    Config{.kh = 7, .kw = 7, .tile_size_c = 64, .tile_size_k = 128, .tile_size_r = 1},
};
// Additional TF32 choices are available to measured tuning and to the performance model.
// Keep the original entries first to retain a stable tie order.
constexpr auto tuning_configs = std::array{
    // defaults: tiles_c = 2, tiles_k = 4, tiles_p = 1, ring_size_p = 16 and chunk_size_p = 4.
    Config{.kh = 2, .kw = 2, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 3, .kw = 3, .tile_size_c =  64, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 3, .kw = 3, .tile_size_c =  32, .tile_size_k = 128,                                           .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 4, .kw = 4, .tile_size_c =  32, .tile_size_k = 128,                                           .ring_size_p = 12, .chunk_size_p = 3},
    Config{.kh = 1, .kw = 3, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 5, .kw = 1, .tile_size_c =  64, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2},
    Config{.kh = 1, .kw = 5, .tile_size_c =  64, .tile_size_k =  64},

    // Measured alternative tiles: C(32) × K(32) tiles, whose two ranks take alternate P rows, and
    // wider channel tiles.
    Config{.kh = 2, .kw = 2, .tile_size_c = 128, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 3, .kw = 3, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 3, .kw = 3, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p = 16, .chunk_size_p = 4},
    Config{.kh = 3, .kw = 3, .tile_size_c = 128, .tile_size_k =  64, .tiles_c = 8, .tiles_k = 1,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 4, .kw = 4, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p = 16, .chunk_size_p = 4},
    Config{.kh = 3, .kw = 1, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p = 16, .chunk_size_p = 4},
    Config{.kh = 3, .kw = 1, .tile_size_c =  64, .tile_size_k = 128, .tiles_c = 2, .tiles_k = 4,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 1, .kw = 3, .tile_size_c = 128, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 5, .kw = 1, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p = 16, .chunk_size_p = 4},
    Config{.kh = 1, .kw = 5, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p = 16, .chunk_size_p = 4},
    Config{.kh = 1, .kw = 5, .tile_size_c = 128, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2,               .ring_size_p =  8, .chunk_size_p = 2},
};

// fp32 tiles (elem_bytes = 4, wmma_size_q = 16). Each filter keeps the tiles that ran fastest
// when every TF32 tuning and storage tile ran in fp32 on 582 layers of specs/ (MI455 A0,
// gfx1250-strict). 5x5 has only its storage tile.
constexpr auto fp32_configs = std::array{
    Config{.kh = 2, .kw = 2, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 3, .kw = 3, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 3, .kw = 3, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2},
    Config{.kh = 3, .kw = 3, .tile_size_c =  64, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 3, .kw = 3, .tile_size_c = 128, .tile_size_k =  64, .tiles_c = 8, .tiles_k = 1,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 4, .kw = 4, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2},
    Config{.kh = 4, .kw = 4, .tile_size_c =  32, .tile_size_k = 128},
    Config{.kh = 5, .kw = 5, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 3, .kw = 1, .tile_size_c =  64, .tile_size_k =  64},
    Config{.kh = 3, .kw = 1, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2},
    Config{.kh = 3, .kw = 1, .tile_size_c =  64, .tile_size_k = 128,                                           .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 3, .kw = 1, .tile_size_c = 128, .tile_size_k = 128},
    Config{.kh = 1, .kw = 3, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 1, .kw = 3, .tile_size_c = 128, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2,               .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 1, .kw = 3, .tile_size_c = 128, .tile_size_k = 128},
    Config{.kh = 5, .kw = 1, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 5, .kw = 1, .tile_size_c =  64, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2},
    Config{.kh = 1, .kw = 5, .tile_size_c =  32, .tile_size_k =  64},
    Config{.kh = 1, .kw = 5, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2},
    Config{.kh = 1, .kw = 5, .tile_size_c =  64, .tile_size_k = 128},
};
// clang-format on

// 16-bit 3x3 tiles narrower than C(64) x K(128), for layers whose C and K fill little of it and
// whose grid then has few workgroups: the 32 x 32 tile, whose two P ranks take alternate rows, and
// 64 x 64. They end the base list, so the base entries keep their order; the one-row and strided
// entries after it move up.
// clang-format off
constexpr auto narrow_tile_configs = std::array{
    Config{.kh = 3, .kw = 3, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p =  8, .chunk_size_p = 2},
    Config{.kh = 3, .kw = 3, .tile_size_c =  32, .tile_size_k =  32, .tiles_c = 2, .tiles_k = 2, .tiles_p = 2, .ring_size_p = 16, .chunk_size_p = 4},
    Config{.kh = 3, .kw = 3, .tile_size_c =  64, .tile_size_k =  64, .tiles_c = 4, .tiles_k = 2,               .ring_size_p =  8, .chunk_size_p = 2},
};
// clang-format on

// The array of the configurations generate(emit) passes to emit, in that order. The generator
// runs twice, once to size the array and once to fill it, so each list below is written once and
// its count cannot drift from its contents.
template <auto generate>
constexpr std::size_t count_configs()
{
    std::size_t n = 0;
    generate([&](const Config&) { ++n; });
    return n;
}

// The return type is spelled out: Clang does not elide the copy of a named result from a function
// template with a deduced return type, which -Wnrvo turns into an error.
template <auto generate>
constexpr std::array<Config, count_configs<generate>()> collect_configs()
{
    std::array<Config, count_configs<generate>()> result{};
    std::size_t i = 0;
    generate([&](const Config& cfg) { result[i++] = cfg; });
    return result;
}

// The halved 2x2 tile (64x64) never measured fastest: the 32x64 and 128x64 tuning tiles cover it.
// The 24-row rings of the 7x1 configuration do not fit LDS at four bytes.
constexpr bool has_tf32_variant(const Config& cfg)
{
    return (cfg.kh != 2 || cfg.kw != 2) && cfg.ring_size_p <= 16;
}

// Keep the existing 16-bit entries unchanged. A four-byte operand doubles the LDS
// traffic and the transient register footprint, so its channel tiles are narrower.
// The fp32 entries follow the 16-bit and TF32 ones.
constexpr auto generate_base_configs = [](auto&& emit) {
    for(const auto& cfg : storage_configs)
        emit(cfg);
    for(const auto& cfg : storage_configs)
        if(has_tf32_variant(cfg))
        {
            auto tf32        = cfg;
            tf32.elem_bytes  = 4;
            tf32.tile_size_c = tf32.tile_size_c / 2 < 32 ? 32 : tf32.tile_size_c / 2;
            tf32.tile_size_k = tf32.tile_size_k / 2 < 64 ? 64 : tf32.tile_size_k / 2;
            emit(tf32);
        }
    for(const auto& cfg : tuning_configs)
    {
        auto tf32       = cfg;
        tf32.elem_bytes = 4;
        emit(tf32);
    }
    // fp32 reads a Q window of 16 (Config::elem_bytes).
    for(const auto& cfg : fp32_configs)
    {
        auto fp32        = cfg;
        fp32.elem_bytes  = 4;
        fp32.wmma_size_q = 16;
        emit(fp32);
    }
    for(const auto& cfg : narrow_tile_configs)
        emit(cfg);
};
constexpr auto base_configs = collect_configs<generate_base_configs>();

// One-row variants: each workgroup covers a single filter row, multiplying the grid by kh.
constexpr bool has_row_variant(const Config& cfg)
{
    return cfg.kh > 1 && cfg.tile_size_r == cfg.kh;
}
constexpr auto generate_with_row_variants = [](auto&& emit) {
    for(const auto& cfg : base_configs)
        emit(cfg);
    for(const auto& cfg : base_configs)
        if(has_row_variant(cfg))
        {
            auto one_row        = cfg;
            one_row.tile_size_r = 1;
            emit(one_row);
        }
};

// Strided and dilated configurations, after subsampling by gcd(stride, dilation) (subsample.hpp);
// a one-tap axis runs at stride 1. 16-bit, whole filter rows except the 7 x 7.
// clang-format off
constexpr auto strided_configs = std::array{
    // Stride 2.
    Config{.kh = 2, .kw = 2, .tile_size_c = 128, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2, .stride_h = 2, .stride_w = 2, .ring_size_h = 12},
    Config{.kh = 3, .kw = 3, .tile_size_c =  64, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2, .stride_h = 2, .stride_w = 2, .ring_size_h = 16},
    Config{.kh = 4, .kw = 4, .tile_size_c =  32, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2, .stride_h = 2, .stride_w = 2, .ring_size_h = 16},
    Config{.kh = 5, .kw = 5, .tile_size_c =  32, .tile_size_k =  64, .ring_size_p = 8, .chunk_size_p = 2, .stride_h = 2, .stride_w = 2, .ring_size_h = 16},
    Config{.kh = 3, .kw = 1, .tile_size_c = 128, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2, .stride_h = 2,                .ring_size_h = 16},
    Config{.kh = 1, .kw = 3, .tile_size_c = 128, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2,                .stride_w = 2},
    Config{.kh = 5, .kw = 1, .tile_size_c =  64, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2, .stride_h = 2,                .ring_size_h = 16},
    Config{.kh = 1, .kw = 5, .tile_size_c =  64, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2,                .stride_w = 2},
    // One row, like the stride-1 7 x 7; its input ring takes one input row per output row.
    Config{.kh = 7, .kw = 7, .tile_size_c =  64, .tile_size_k = 128, .ring_size_p = 8, .chunk_size_p = 2, .tile_size_r = 1, .stride_h = 2, .stride_w = 2},
    // Dilation 2.
    Config{.kh = 2, .kw = 2, .tile_size_c = 128, .tile_size_k = 128, .dilation_h = 2, .dilation_w = 2},
    Config{.kh = 3, .kw = 3, .tile_size_c =  64, .tile_size_k = 128, .dilation_h = 2, .dilation_w = 2},
    Config{.kh = 3, .kw = 1, .tile_size_c = 128, .tile_size_k = 128, .dilation_h = 2},
    Config{.kh = 1, .kw = 3, .tile_size_c = 128, .tile_size_k = 128,                  .dilation_w = 2},
};
// clang-format on

// One-row variants at stride 2 in H read one input row per output row, so the input ring takes
// the P(8) dY ring's size (ring_size_h = 0).
constexpr auto generate_all = [](auto&& emit) {
    generate_with_row_variants(emit);
    for(const auto& cfg : strided_configs)
        emit(cfg);
    for(const auto& cfg : strided_configs)
        if(has_row_variant(cfg) && cfg.stride_h == 2)
        {
            auto one_row        = cfg;
            one_row.tile_size_r = 1;
            one_row.ring_size_h = 0;
            emit(one_row);
        }
};
constexpr auto configs    = collect_configs<generate_all>();
constexpr int num_configs = configs.size();
static_assert([] {
    for(const auto& cfg : configs)
        if(cfg.tile_size_r <= 0 || cfg.kh % cfg.tile_size_r != 0)
            return false;
    return true;
}(), "every configuration must cover a positive divisor of kh filter rows");
// At four bytes wmma_size_q names the type (Config::is_fp32), and launch_impl instantiates every
// four-byte configuration that is not fp32 as tf32.
static_assert([] {
    for(const auto& cfg : configs)
        if(cfg.elem_bytes == 4 && cfg.wmma_size_q != 16 && cfg.wmma_size_q != 32)
            return false;
    return true;
}(), "a four-byte configuration is tf32 (wmma_size_q = 32) or fp32 (wmma_size_q = 16)");

} // namespace hipconv::cdna5::direct_wgrad
