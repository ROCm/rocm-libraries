#pragma once

namespace hipconv::cdna4::grouped_32c_wgrad_tf32
{

constexpr int WAVE_SIZE       = 64;
constexpr int WAVES_PER_GROUP = 4;
constexpr int GROUP_SIZE      = 32;

struct Config
{
    int groups_per_wg;
    int wave_q32 = 1;
    int wave_n   = 1;
    int kh       = 3;
    int kw       = 3;

    // Stride 2 runs as stride 1 over delta upsampled 2x (zeros between samples).
    int stride = 1;

    constexpr int waves_per_wg() const { return WAVES_PER_GROUP * groups_per_wg; }
    constexpr int block_c() const { return GROUP_SIZE * groups_per_wg; }
    constexpr int block_q() const { return wave_q32 * 32; }
    constexpr int block_size() const { return waves_per_wg() * WAVE_SIZE; }

    // Waves per SIMD the register allocator must leave room for, the kernel's
    // __launch_bounds__ minimum. A 1x1 wave tile all but fits in 128 VGPRs, so it keeps four
    // waves per SIMD. The wider tiles spill up to ~2 KB per lane at 128; a minimum of 1 lifts the
    // cap to what the block size allows (256 VGPRs for an 8-wave block), and they no longer spill.
    constexpr int min_waves_per_simd() const { return wave_q32 * wave_n == 1 ? 4 : 1; }
};

} // namespace hipconv::cdna4::grouped_32c_wgrad_tf32
