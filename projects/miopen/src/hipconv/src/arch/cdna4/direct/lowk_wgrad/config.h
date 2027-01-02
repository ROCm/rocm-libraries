#pragma once

#include "mathutil.h"

// The parameters one lowk_wgrad kernel is compiled for.
//
// The family runs conv2d wgrad from few filters, 32 or fewer, over many input channels: dW is
// small and the layer is bound by reading x once.

namespace hipconv::cdna4::lowk_wgrad
{
constexpr int WAVE_SIZE = 64;
// x pixels of a segment, the reduction length of one MFMA.
constexpr int SEG_PX = 32;

struct Config
{
    int kh;      // square filter, stride 1
    int k;       // filters, exactly
    int nb;      // 16-channel N blocks per wave
    int nw  = 2; // waves of a group, which share its rows in LDS
    int np  = 2; // groups of a workgroup, each on its own channels and rows
    int xdg = 3; // rows in a group's LDS ring, xdg - 1 of them in flight

    // M blocks: per filter row ky, the (kx, k) pairs in blocks of 16.
    constexpr int mbk() const { return ceil_div(kh * k, 16); }
    constexpr int mb() const { return kh * mbk(); }
    // Channels of a wave and of a group.
    constexpr int wcw() const { return 16 * nb; }
    constexpr int cw() const { return 16 * nb * nw; }
    constexpr int waves() const { return nw * np; }
    constexpr int threads() const { return WAVE_SIZE * waves(); }
    constexpr int group_threads() const { return WAVE_SIZE * nw; }
    // dy pixels a segment's x pixels meet.
    constexpr int dpx() const { return SEG_PX + kh - 1; }
    // 16-byte chunks per pixel in LDS. The transposed operand reads of eight consecutive pixels
    // share a phase: x pixel px's chunks rotate by x_rot(px) so that they fall on distinct banks,
    // and a dy pixel at K(32) takes two chunks of padding. At K(24) every A read keeps two extra
    // cycles, its M blocks crossing from one kx to the next; the kernel is bound by its x loads.
    constexpr int x_pitch() const { return cw() / 8; }
    constexpr int x_rot(int px) const
    {
        const int period = 8 / gcd(2 * nb, 8);
        return 2 * (px / period % (8 / period)) % x_pitch();
    }
    constexpr int dy_pitch() const { return k / 8 + (k == 32 ? 2 : 0); }
    constexpr int x_chunks() const { return SEG_PX * x_pitch(); }
    constexpr int dy_chunks() const { return dpx() * dy_pitch(); }
    // Async loads per thread of a row.
    constexpr int lx() const { return ceil_div(x_chunks(), group_threads()); }
    constexpr int ld() const { return ceil_div(dy_chunks(), group_threads()); }
    constexpr int x_row_bytes() const { return lx() * group_threads() * 16; }
    constexpr int dy_row_bytes() const { return ld() * group_threads() * 16; }
    constexpr int lds_bytes() const
    {
        return np * xdg * (x_row_bytes() + dy_row_bytes()) + np * nw * 4;
    }
};

} // namespace hipconv::cdna4::lowk_wgrad
