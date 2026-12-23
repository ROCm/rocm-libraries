#pragma once

// The parameters one stem wgrad kernel is compiled for.
//
// The family serves conv2d wgrad over fewer than 16 input channels, the first layer of an image
// network.

#include "../stem/config.h"

namespace hipconv::cdna4::stem_wgrad
{
// The workgroup of stem's kernels: two groups of four waves, three staging buffers per group,
// 160 KiB of LDS and int buffer offsets.
using stem::GROUP_THREADS;
using stem::LDS_BYTES;
using stem::MAX_X_BYTES;
using stem::NST;
using stem::round_up;
using stem::THREADS;
using stem::WAVE_SIZE;

// The halves a pixel takes in xs. An odd channel count from 5 takes one more, so that the repack
// moves it in 4- or 8-byte units; the pad half is a filter index no one stores. 5 channels at
// stride 1 stay 5: there the sixth half's MFMAs cost more than the repack saves.
constexpr int pixel_halves(int c, int stride)
{
    return c >= 5 && c % 2 == 1 && !(c == 5 && stride == 1) ? c + 1 : c;
}

struct Config
{
    int kh;
    int kw;
    int stride;  // both axes
    int kt;      // 16-filter MFMA tiles per wave
    int c  = 3;  // input channels
    int tw = 64; // output pixels per tile, one MFMA reduction step per 32
    // xs holds one output row's input as columns of cs halves, xs[w][ky * cp() + ch], so that a
    // pixel's window is one run: filter index t = kx * cs + ky * cp() + ch. At least kh * cp(),
    // with stride * cs a multiple of four; see column_halves().
    int cs;
    // Waves that share 16 * kt filters, each over 1 / ts of the N blocks: a workgroup covers
    // 64 * kt / ts filters.
    int ts = 1;

    constexpr int cp() const { return pixel_halves(c, stride); }

    // 16-wide MFMA N blocks over t; the indices past kw * cs read the columns that follow, into
    // sums no one stores.
    constexpr int tb() const { return round_up(kw * cs, 16) / 16; }
    // N blocks per wave.
    constexpr int tbw() const { return (tb() + ts - 1) / ts; }
    // Input columns a tile spans.
    constexpr int win() const { return (tw - 1) * stride + kw; }
    constexpr int kch() const { return 4 / ts * kt * 16; }
    // 16-byte chunks per staged row: the row from its start rounded down to 16 bytes.
    constexpr int cpr() const { return (15 + win() * c * 2 + 15) / 16; }
    // Slots a row takes in the stage: a power of two where that costs no load, so that a
    // thread's chunk and row are a mask and a shift of its slot.
    constexpr int cprp() const
    {
        const int pow2 = cpr() <= 64 ? 64 : cpr() <= 128 ? 128 : 256;
        return stage_loads(pow2) == stage_loads(cpr()) ? pow2 : cpr();
    }
    constexpr int stage_loads(int slots) const
    {
        return (kh * slots + GROUP_THREADS - 1) / GROUP_THREADS;
    }
    constexpr int dtl_per_wave() const { return stage_loads(cprp()); }
    constexpr int stage_chunk_halves() const { return 4 * dtl_per_wave() * 64 * 8; }
    constexpr int lds_bytes_padded(int pad) const
    {
        return 2 * 2 * (xs_halves() + NST * (stage_chunk_halves() + pad) + 2 * ds_halves());
    }
    // The chunks, and the unit a shifted repack reads past a row's last pixel: 64 bytes where
    // LDS has them, which keep the second group's stage on the alignment its loads run
    // fastest at, and 16 otherwise.
    constexpr int stage_halves() const
    {
        return stage_chunk_halves() + (lds_bytes_padded(32) <= LDS_BYTES ? 32 : 8);
    }
    // 16-byte dY chunks each thread loads per tile.
    constexpr int loads() const { return (tw * kch() / 8 + GROUP_THREADS - 1) / GROUP_THREADS; }
    // Pixels each thread repacks per tile.
    constexpr int repacks() const { return (kh * win() + GROUP_THREADS - 1) / GROUP_THREADS; }
    // The repacked columns, what the last N block reads past them, and a pixel's slot that idle
    // repack lanes write.
    constexpr int xs_halves() const
    {
        return win() * cs + ts * tbw() * 16 - kw * cs + round_up(cp(), 8);
    }
    // A tile's dY, up to the chunks that idle load lanes write.
    constexpr int ds_halves() const { return loads() * GROUP_THREADS * 8; }

    constexpr int lds_bytes() const
    {
        return lds_bytes_padded(stage_halves() - stage_chunk_halves());
    }
};

} // namespace hipconv::cdna4::stem_wgrad
