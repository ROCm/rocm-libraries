#pragma once

#include "mathutil.h"

// The parameters one lowk_fprop kernel is compiled for.
//
// The family runs conv2d fprop to few filters, 16 or fewer, from many input channels at stride 1
// or 2: y is small and the layer is bound by reading x once.

namespace hipconv::cdna4::lowk_fprop
{
constexpr int WAVE_SIZE = 64;

struct Config
{
    int kh;    // square filter
    int sh;    // stride, the same both ways: 1 or 2
    bool pack; // the live output rows' filters share the MFMA's 16 columns
    int qt;    // output pixels of a strip, whole 16-row M blocks
    int ni;    // 1 KB async loads of a strip's row, its LDS slot in KB
    int nw;    // waves, which split the k-steps of a filter row
    int nks;   // k-steps a wave holds weights for
    int dg;    // groups of sh rows in flight
    int nslot; // row slots in LDS

    constexpr int mb() const { return qt / 16; }
    constexpr int live() const { return ceil_div(kh, sh); }
    // With pack, the columns of a live output row: up to that many filters.
    constexpr int block() const { return 16 / live(); }
    constexpr int ks_max() const { return nks * nw; }
    constexpr int threads() const { return WAVE_SIZE * nw; }
    constexpr int slot_bytes() const { return ni * 1024; }
    // Row slots, then a double-buffered fp32 accumulator per wave for the cross-wave sum.
    constexpr int red_offset() const { return nslot * slot_bytes(); }
    constexpr int lds_bytes() const { return red_offset() + 2 * nw * mb() * 1024; }
    // Async loads of a row by wave wv, which takes loads wv, wv + nw, ...
    constexpr int loads(int wv) const { return (ni - wv + nw - 1) / nw; }
};

} // namespace hipconv::cdna4::lowk_fprop
