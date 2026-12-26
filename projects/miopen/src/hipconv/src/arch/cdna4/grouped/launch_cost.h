#pragma once

#include "conv_kernel.h"
#include "depth_taps.h"
#include "direction_view.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "row_band.h"
#include "../mfma_flops.h"
#include "../narrow_dw.h"
#include "../resident_waves.h"
#include "hipconv/conv_params.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>

namespace hipconv::cdna4
{

// The parameters of a grouped fprop or dgrad workgroup that differ among the kernels.
struct GroupedKernelWork
{
    MfmaShape mfma;
    // MFMA instructions of one wave per input row and live depth tap, one per product.
    int wave_row_mfmas;
    // Whether the MFMAs also run on the zero rows of an upsampled dY.
    bool mfma_on_zero_rows;
    int waves;
    // Column blocks start block_q columns apart and each reads a window of block_q + kw - 1
    // columns, both counted at upsampled positions.
    int block_q;
    int group_size;
    // Columns a row load reads, starting at the first multiple of ups at or after the window's
    // start; 0 for a loader that reads only the window's columns that are multiples of ups.
    int load_cols;
};

// The launch cost of a grouped fprop or dgrad kernel: one workgroup per (column block, channel
// block, output plane, row band), walking its band's input rows through every live depth tap.
//
// Rows of depth taps that miss the input, zero rows of an upsampled dY and columns outside the
// input read nothing: the loaders give them an out-of-range offset.
template <class Config>
LaunchCost grouped_launch_cost(const ConvParams& par,
                               const LaunchParams& lp,
                               const Config& cfg,
                               const GroupedKernelWork& w,
                               const KernelResources* resources,
                               int cu_count)
{
    const DirectionView v = direction_view(par);
    const int ups         = cfg.dilation;
    const DepthParams dp  = DepthParams::of(par);
    const int d_out       = cfg.kd == 1 ? 1 : dp.d_out;
    const int64_t planes  = static_cast<int64_t>(par.n) * d_out;
    const double taps =
        cfg.kd > 1 ? static_cast<double>(live_depth_taps(dp)) * par.n : static_cast<double>(planes);

    // The kernel splits each plane into h_split row bands when planes are fewer than n_fold.
    const int h_split = planes < cfg.n_fold ? cfg.n_fold / static_cast<int>(planes) : 1;
    double rows       = 0;
    double real_rows  = 0;
    int bands         = 0;
    for(int b = 0; b < h_split; ++b)
    {
        const RowBand band = row_band(b, h_split, v.h, v.p, v.pad_h, cfg.kh, cfg.stride, ups);
        if(band.p_lo >= band.p_hi)
            continue;
        ++bands;
        if(band.hi_eff <= 0)
            continue;
        rows += band.hi_eff;
        real_rows += (band.hi_eff - 1) / ups + 1;
    }

    // In-bounds input columns summed over the column blocks.
    const int window     = w.block_q + cfg.kw - 1;
    const int col_blocks = static_cast<int>(lp.grid.x) / cfg.n_fold;
    double cols          = 0;
    for(int b = 0; b < col_blocks; ++b)
    {
        const int start = b * w.block_q - v.pad_w;
        cols += w.load_cols > 0 ? overlap(ceil_div(start, ups), w.load_cols, v.w)
                                : multiples_in(start, start + window - 1, ups, v.w);
    }
    const double tiles = static_cast<double>(col_blocks) * lp.grid.y;
    const double row_mfmas =
        mfmas_per_product(par.input_type == DataType::tf32) * w.waves * w.wave_row_mfmas;
    const double mfmas = tiles * taps * (w.mfma_on_zero_rows ? rows : real_rows) * row_mfmas;
    const double elem  = static_cast<double>(sizeof_data_type(par.input_type));
    const double tap_weight_bytes = elem * cfg.block_c() * w.group_size * cfg.kh * cfg.kw;

    PassCost conv      = conv_pass(lp, resources, cu_count);
    conv.matrix_flops  = mfmas * w.mfma.flops;
    conv.matrix_cycles = mfmas * w.mfma.cycles;
    conv.bytes_read    = taps * real_rows * lp.grid.y * cols * (elem * cfg.block_c()) +
                      tiles * static_cast<double>(planes) * bands * cfg.kd * tap_weight_bytes;
    conv.bytes_written = result_bytes(par);
    LaunchCost cost;
    cost.add(conv);
    return cost;
}

// The parameters of a grouped wgrad workgroup that differ among the kernels.
struct GroupedWgradKernelWork
{
    MfmaShape mfma;
    int waves;
    // MFMAs one accumulator chains per input row: mfmas_per_row().
    int row_mfmas;
    // Planes a workgroup takes at once; z indexes blocks of them.
    int wave_n = 1;
    int group_size;
};

// The launch cost of a grouped wgrad kernel, whose workgroups walk every input row of one
// (dY plane, depth tap) block and add their dW tiles into an fp32 sum atomically.
//
// A workgroup whose wgrad_depth_block is live walks every input row and the dY rows pad_h - kh + 1
// to pad_h + H - 1 of the upsampled dY, then adds a C(block_c) × K(group_size) × kh × kw tile into
// dW. Loads read nothing, through an out-of-range offset, in three cases: dY's upsample zero rows
// and columns, rows and columns outside X and dY, and a wave_n block's planes past the batch.
template <class Config>
LaunchCost grouped_wgrad_launch_cost(const ConvParams& par,
                                     const LaunchParams& lp,
                                     const Config& cfg,
                                     const GroupedWgradKernelWork& w,
                                     const KernelResources* resources,
                                     int cu_count)
{
    // wgrad_depth_block(z × wave_n).live has period kd × d_out in z × wave_n: count one period.
    const DepthParams dp  = DepthParams::of(par);
    const unsigned planes = static_cast<unsigned>(dp.kd * dp.d_out);
    const unsigned period =
        std::max(1u, std::min(lp.grid.z, planes / std::gcd(planes, unsigned(w.wave_n))));
    const auto count_live = [&](unsigned blocks) {
        double n = 0;
        for(unsigned z = 0; z < blocks; ++z)
            n += wgrad_depth_block(static_cast<int>(z) * w.wave_n, dp).live;
        return n;
    };
    const double live_z = lp.grid.z / period * count_live(period) + count_live(lp.grid.z % period);
    const double live   = static_cast<double>(lp.grid.x) * lp.grid.y * live_z;
    const double elem   = static_cast<double>(sizeof_data_type(par.input_type));
    const double rows   = par.h;

    const double delta_rows =
        multiples_in(par.pad_h - par.kh + 1, par.pad_h + par.h - 1, par.stride_h, par.p);
    double input_cols = 0;
    double delta_cols = 0;
    for(unsigned b = 0; b < lp.grid.y; ++b)
    {
        const int q0 = static_cast<int>(b) * cfg.block_q();
        input_cols += overlap(q0 - par.pad_w, cfg.block_q() + cfg.kw - 1, par.w);
        delta_cols += multiples_in(q0, q0 + cfg.block_q() - 1, par.stride_w, par.q);
    }
    const double row_mfmas = mfmas_per_product(par.input_type == DataType::tf32) * w.waves *
                             cfg.kw * w.row_mfmas * cfg.kh;
    const double mfmas = live * rows * row_mfmas;
    // Planes of a wave_n block past the batch read nothing.
    const double read_planes =
        std::min(live_z * w.wave_n, static_cast<double>(par.n) * dp.d_out * dp.kd);

    PassCost conv      = conv_pass(lp, resources, cu_count);
    conv.matrix_flops  = mfmas * w.mfma.flops;
    conv.matrix_cycles = mfmas * w.mfma.cycles;
    conv.bytes_read    = lp.grid.x * read_planes * elem * cfg.block_c() *
                      (rows * input_cols + delta_rows * delta_cols);
    conv.atomic_bytes = live * cfg.block_c() * w.group_size * par.kh * par.kw * sizeof(float);
    return fp32_sum_wgrad_cost(par, conv);
}

} // namespace hipconv::cdna4
