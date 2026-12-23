#pragma once

#include "bunnies_cdna4_info.hpp"
#include "mathutil.h"

// The parameters one stem_dgrad kernel is compiled for.
//
// The family runs conv2d dgrad onto fewer than 16 channels, the first layer of an image network,
// where dy has many more channels than dx.

namespace hipconv::cdna4::stem_dgrad
{
constexpr int WAVE_SIZE = bunnies::cdna4_info::wave_size;
// dx rows and columns a GEMM row covers, each a stride phase of the filter taps.
constexpr int F = 2;
// dx phase columns a unit of work covers, one MFMA N block.
constexpr int UNIT_COLS = 16;
// Dwords between rows of a wave's partial in LDS: 4 mod 8 keeps the MFMA results' writes free of
// bank conflicts.
constexpr int PART_STRIDE = UNIT_COLS + 4;
constexpr int LDS_BYTES   = bunnies::cdna4_info::lds_bytes;
constexpr int MAX_VMCNT   = bunnies::cdna4_info::max_vmcnt;

struct Config
{
    int kh;      // square filter
    int stride;  // both axes, 1 or 2
    int kbw;     // 32-filter K blocks per wave
    int wk  = 1; // waves that split a workgroup's filters
    int mb  = 1; // 16-row M blocks: channels up to 4 * mb, over the F x F phases
    int r   = 2; // dy rows per barrier
    int dg  = 2; // groups of r rows in the LDS ring, dg - 1 of them in flight
    int occ = 1; // waves per SIMD the register allocation leaves room for

    constexpr int max_c() const { return 4 * mb; }
    // dy pixels per dx phase column, and dy rows (or columns) that reach one dx phase row.
    constexpr int g() const { return F / stride; }
    constexpr int ne() const { return (F + kh - 1 + stride - 1) / stride; }
    // The dy offset of the first of those, relative to g() times the phase row.
    constexpr int emin() const { return ceil_div(1 - kh, stride); }
    constexpr int waves() const { return ne() * wk; }
    constexpr int threads() const { return WAVE_SIZE * waves(); }
    // Filters a workgroup covers, the slice of K one grid row runs.
    constexpr int kl() const { return 32 * kbw * wk; }
    // 16-byte chunks per dy pixel in LDS, past the slice's by a pad that keeps the B operands'
    // ds_read_b128 free of bank conflicts: 1 where a lane's pixels are 2 apart, 2 where adjacent.
    constexpr int kc() const { return kl() / 8; }
    constexpr int kp() const { return kc() + 3 - g(); }
    constexpr int npx() const { return g() * UNIT_COLS + ne() - 1; }
    constexpr int chunks() const { return npx() * kp(); }
    constexpr int loads() const { return (chunks() + threads() - 1) / threads(); }
    constexpr int row_bytes() const { return loads() * threads() * 16; }
    // Each wave's fp32 partial of a dx phase row.
    constexpr int part_bytes() const { return 2 * r * waves() * 16 * mb * PART_STRIDE * 4; }
    constexpr int lds_bytes() const { return dg * r * row_bytes() + part_bytes(); }
    // dx elements each thread stores per phase row, at the most channels.
    constexpr int oe() const { return (F * UNIT_COLS * F * max_c() + threads() - 1) / threads(); }
    // Memory operations outstanding past the group of loads a step waits on: the later groups'
    // loads and the r x oe() stores of each of the dg - 1 steps since.
    constexpr int max_vmcnt() const { return (dg - 2) * loads() * r + (dg - 1) * r * oe(); }
};

} // namespace hipconv::cdna4::stem_dgrad
