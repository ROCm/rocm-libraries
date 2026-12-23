#pragma once

// The parameters one stem kernel is compiled for.
//
// The family serves conv2d fprop over fewer than 16 input channels, the first layer of an image
// network.

namespace hipconv::cdna4::stem
{
constexpr int WAVE_SIZE = 64;
// Two groups of four waves alternate a compute phase and a memory phase.
constexpr int GROUP_THREADS = 256;
constexpr int THREADS       = 2 * GROUP_THREADS;
// Staging buffers per group: the memory phase of step i repacks tile i + 1 and stages tile i + 3.
constexpr int NST         = 3;
constexpr int LDS_BYTES   = 160 * 1024;
constexpr int MAX_X_BYTES = 0x7fffff00; // buffer offsets and the out-of-range sentinel are int

constexpr int round_up(int a, int b)
{
    return (a + b - 1) / b * b;
}

struct Config
{
    int kh;
    int kw;
    int stride;  // both axes
    int kt;      // 16-filter MFMA tiles per wave; a workgroup covers 64 * kt filters
    int th;      // output rows per tile
    int c  = 3;  // input channels
    int tw = 64; // output pixels per tile row, one MFMA N block per 16
    // 0: xs holds rows, xs[h][w][cp]. Otherwise columns of cs halves, xs[w][r * c + ch], and
    // the reduction runs s outermost, so a whole window is one contiguous run; th must be 1.
    int cs = 0;
    // Walk the interior tiles apart from the edge tiles, whose stores take bounds.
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
    // Filter rows the last MFMA K step reaches, past kh when the padding spills.
    constexpr int khp() const { return (redp() + kwcp() - 1) / kwcp(); }
    // Input pixels and LDS halves one tile row spans.
    constexpr int win() const { return (tw - 1) * stride + (cs ? kw : kwcp() / cp()); }
    constexpr int row() const { return round_up(win() * cp(), 8); }
    // Input rows a tile loads, and the rows its last K step reads, which stay zero past rh().
    constexpr int rh() const { return (th - 1) * stride + kh; }
    constexpr int xr() const { return (th - 1) * stride + khp(); }
    constexpr int kch() const { return 4 / ws * kt * 16; }
    // 16-byte chunks per staged row: the row from its start rounded down to 16 bytes.
    constexpr int cpr() const { return (15 + win() * c * 2 + 15) / 16; }
    constexpr int dtl_per_wave() const { return ((rh() * cpr() + 63) / 64 + 3) / 4; }
    constexpr int stage_halves() const { return 4 * dtl_per_wave() * 64 * 8; }
    // 16-byte Y chunks each thread stores per tile.
    constexpr int stores() const
    {
        return (th * tw * kch() / 8 + GROUP_THREADS - 1) / GROUP_THREADS;
    }
    // Pixels each thread repacks per tile.
    constexpr int repacks() const { return (rh() * win() + GROUP_THREADS - 1) / GROUP_THREADS; }

    // The repacked rows or columns, the zeros the last K step reads past them, and a pixel's
    // slot that idle repack lanes write.
    constexpr int xs_halves() const
    {
        return (cs ? win() * cs + redp() - kw * cs : xr() * row()) + round_up(cp(), 8);
    }

    constexpr int lds_bytes() const
    {
        const int xs = xs_halves();
        const int ys = th * tw * kch();
        return 2 * 2 * (xs + NST * stage_halves() + ys);
    }
};

} // namespace hipconv::cdna4::stem
