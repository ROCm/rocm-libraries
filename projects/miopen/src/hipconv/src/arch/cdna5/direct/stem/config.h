#pragma once

// The parameters one stem kernel is compiled for on CDNA 5.
//
// The family runs conv2d fprop over fewer than 16 input channels, the first layer of an image
// network, and dgrad over fewer than 16 filters as the fprop over dy. The fields and the GEMM they
// shape are those of the CDNA 4 kernel (arch/cdna4/direct/stem/config.h); what moves data differs.

#include "arch/cdna5/bunnies_mi400_info.hpp"

namespace hipconv::cdna5::stem
{
constexpr int WAVE_SIZE = bunnies::mi400_info::wave_size;
// Two groups, each with one wave on every SIMD, alternate a compute phase and a memory phase.
constexpr int GROUP_WAVES   = bunnies::mi400_info::simds_per_wgp;
constexpr int GROUP_THREADS = GROUP_WAVES * WAVE_SIZE;
constexpr int THREADS       = 2 * GROUP_THREADS;
// Staging slots per group: the memory phase of step i repacks tile i + 1 and stages tile i + 3.
constexpr int NST       = 3;
constexpr int LDS_BYTES = static_cast<int>(bunnies::mi400_info::lds_bytes);
// The widest filter a dgrad phase reads from: a 7 × 7 layer's.
constexpr int MAX_TAPS = 49;

constexpr int round_up(int a, int b)
{
    return (a + b - 1) / b * b;
}

struct Config
{
    int kh;
    int kw;
    int stride;  // both axes
    int kt;      // 16-filter WMMA tiles per wave; a workgroup covers kch() filters
    int th;      // output rows per tile
    int c  = 3;  // input channels
    int tw = 64; // output pixels per tile row, one WMMA N block per 16
    // 0: xs holds rows, xs[h][w][cp]. Otherwise columns of cs halves, xs[w][r * c + ch], and
    // the reduction runs s outermost, so a whole window is one contiguous run; th must be 1.
    int cs = 0;
    // CDNA 4 walks the edge tiles apart, their stores bounded. The TDM store clips at the tensor's
    // edge, so here the field only names the config.
    bool split_edges = false;
    // Waves that share 16 * kt filters, each over 1 / ws of a tile's pixels: for a k under 64,
    // which would leave waves with no filter.
    int ws = 1;

    // A pixel takes cp() slots in LDS and in the reduction, those past c always zero.
    constexpr int cp() const { return round_up(c, 4); }
    // Reduction r = ky * kwcp() + kx * cp() + c, padded per filter row to whole 16-byte reads.
    constexpr int kwcp() const { return round_up(kw * cp(), 8); }
    constexpr int redp() const { return round_up(cs ? kw * cs : kh * kwcp(), 32); }
    constexpr int steps() const { return redp() / 32; }
    // Filter rows the last WMMA K step reaches, past kh when the padding spills.
    constexpr int khp() const { return (redp() + kwcp() - 1) / kwcp(); }
    // Input pixels and LDS halves one tile row spans.
    constexpr int win() const { return (tw - 1) * stride + (cs ? kw : kwcp() / cp()); }
    // Rows of whole 8-channel blocks split into planes by block and pixel phase, so adjacent
    // pixels' B reads are 16 bytes apart (docs/algorithms/details/direct/cdna5/stem.md,
    // "Planar input rows").
    constexpr bool planar() const { return !cs && cp() % 8 == 0; }
    // A pixel's B reads stay whole 16-byte reads when a pixel step is a multiple of 8 halves, as
    // in every planar row; otherwise each splits into 8-byte quads (QuadOrder in kernel.h).
    constexpr bool b128() const { return stride * (cs ? cs : cp()) % 8 == 0; }
    // A plane: the pixels of one phase, 8 halves each. At stride 2 a repack write's 16 lanes
    // alternate phases, so the planes start 128 bytes apart modulo 256 to keep the halves apart.
    constexpr int plane() const
    {
        const int p = (win() + stride - 1) / stride * 8;
        return stride == 1 ? p : p + (64 - p % 128 + 128) % 128;
    }
    constexpr int row() const
    {
        return planar() ? cp() / 8 * stride * plane() : round_up(win() * cp(), 8);
    }
    // The halves a pixel's channels span in a row: an idle repack lane writes them past xs.
    constexpr int pixel_span() const
    {
        return planar() ? (cp() / 8 - 1) * stride * plane() + 8 : round_up(cp(), 8);
    }
    // Input rows a tile loads, and the rows its last K step reads, which stay zero past rh().
    constexpr int rh() const { return (th - 1) * stride + kh; }
    constexpr int xr() const { return (th - 1) * stride + khp(); }
    constexpr int kch() const { return GROUP_WAVES / ws * kt * 16; }

    // A staged row in halves, the TDM tile_dim0. For an odd c it holds one more half, which the
    // load's start may move back to reach a 4-byte boundary, and rounds up to an even count: a
    // 2-byte aligned start or tile_dim0 slows the load several-fold on MI455X B0.
    constexpr int stage_pitch() const
    {
        return c % 2 == 0 ? win() * c : round_up(win() * c + 1, 2);
    }
    // A staging slot: the tile's rh() input rows of win() pixels as they lie in X, one TDM tile,
    // rounded to 16 bytes.
    constexpr int stage_halves() const { return round_up(rh() * stage_pitch(), 8); }
    // Pixels each thread repacks per tile.
    constexpr int repacks() const { return (rh() * win() + GROUP_THREADS - 1) / GROUP_THREADS; }

    // The repacked rows or columns, the zeros the last K step reads past them, and a pixel's
    // slot that idle repack lanes write.
    constexpr int xs_halves() const
    {
        return round_up((cs ? win() * cs + redp() - kw * cs : xr() * row()) + pixel_span(), 8);
    }
    // ys holds a tile's outputs, [th][tw][ys_pitch()], which a TDM store writes to Y. The pitch
    // is 16 bytes past kch(), so the 16 pixels of a drain's 16-byte writes fall on distinct banks;
    // the store's tensor_dim0 stops at kch(), dropping the pad.
    constexpr int ys_pitch() const { return kch() + 8; }
    constexpr int ys_halves() const { return th * tw * ys_pitch(); }
    // The filters the workgroup's A operands read, staged once in LDS over the ring:
    // fprop's [kch][kh][kw][c] or dgrad's [c][fkh][fkw][kch], the layer's filter up to 7 × 7. A
    // stride-2 phase view of t taps reaches up to 2 t - 1 taps of the layer's filter.
    constexpr int f_halves() const
    {
        const int taps = (2 * kh - 1) * (2 * kw - 1);
        return round_up(kch() * c * (taps < MAX_TAPS ? taps : MAX_TAPS), 8);
    }

    // Per group: the staging ring and ys, double-buffered when it fits, so that the TDM store
    // of tile i reads one while tile i + 1 drains into the other.
    constexpr int ring_halves(int ybufs) const
    {
        return NST * stage_halves() + ybufs * ys_halves();
    }
    constexpr int lds_bytes_with(int ybufs) const
    {
        const int ring = 2 * ring_halves(ybufs), f = f_halves();
        return 2 * (2 * xs_halves() + (ring > f ? ring : f));
    }
    constexpr int ybufs() const { return lds_bytes_with(2) <= LDS_BYTES ? 2 : 1; }
    constexpr int lds_bytes() const { return lds_bytes_with(ybufs()); }
};

} // namespace hipconv::cdna5::stem
