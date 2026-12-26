#pragma once

// The direct_flex_wgrad device kernel and its host side.
//
// docs/algorithms/direct/direct-flex-wgrad-cdna4.md is the algorithm. The LDS layout, the operand
// reads and the ping-pong schedule are direct_wgrad's, with a row holding one step's positions of
// the reduction axis.

#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "../direct_wgrad/grid.h"
#include "../direct_wgrad/lds_layout.h"
#include "../direct_wgrad/main_loop.h"
#include "../direct_wgrad/operand_loader.h"
#include "../direct_wgrad/partials.h"
#include "../direct_wgrad/row_loader.h"
#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "conv_kernel.h"
#include "direct_conv_kernel.h"
#include "hip_util.h"
#include "launch_params.h"
#include "layer_work.h"
#include "magic_division.h"
#include "mathutil.h"
#include "mfma_flops.h"
#include "persistent_grid.h"
#include "input_type_dispatch.h"
#include "resident_waves.h"
#include "tolerance.h"
#include "types.h"
#include "hipconv/conv_params.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <type_traits>

namespace hipconv::cdna4::direct_flex_wgrad
{
using arch = bunnies::arch_cdna4;

// Filter rows, and filter depths, a launch can order, one 4-bit entry each.
static constexpr int MAX_KH = 16;

// Minimum steps per piece of the reduction axis.
static constexpr int MIN_PIECE_STEPS = 16;

// How the reduction axis Y = N × E × P × Q divides into parts() pieces.
//
// px equal partitions, one per XCD where px is 8, and within a partition pw pieces, each taking
// every pw-th step. See docs/algorithms/details/direct/direct-flex-wgrad-split.md.
struct Split
{
    int px = 1;
    int pw = 1;

    constexpr int parts() const { return px * pw; }
};

// The largest pw of a split: one piece per workgroup of an XCD.
//
// The split and the grid assume 256 persistent workgroups, 32 per XCD of MI355X in SPX mode. In a
// DPX, QPX or CPX compute partition the workgroups queue on fewer CUs and run slower. Each item, a
// cell and a piece, still runs once: plan_cell_walk assigns items from blockIdx.x and gridDim.x
// alone, and no workgroup waits on another.
static constexpr int MAX_PW = persistent::PERSISTENT_GRID_SIZE / persistent::NUM_XCD;

// The most steps any config's loads run ahead of its last step.
static constexpr int MAX_PREFETCH = [] {
    int m = 0;
    for(const Config& cfg : configs)
        m = std::max(m, cfg.prefetch());
    return m;
}();

// The cells of a layer: chunks × filter depths × row groups × C tiles × K tiles.
inline int64_t cell_count(const ConvParams& par, const Config& cfg)
{
    return int64_t{divup(par.kw, cfg.taps)} * par.kd * (par.kh / cfg.rows) *
           divup(par.c, cfg.tile_c) * divup(par.k, cfg.tile_k);
}

// The split for a layer: pieces to fill the grid, at most one per MIN_PIECE_STEPS steps.
//
// A multiple of 8 pieces runs one partition per XCD; any other count runs one piece per partition.
// With HIPCONV_TEST_HOOKS, HIPCONV_FLEX_WGRAD_SPLIT=px,pw pins the split when
// px ≤ PERSISTENT_GRID_SIZE, pw ≤ MAX_PW and cells × pieces fits an int. See
// docs/algorithms/details/direct/direct-flex-wgrad-split.md.
inline Split choose_split(const ConvParams& par, const Config& cfg)
{
    const int64_t cells = cell_count(par, cfg);
#ifdef HIPCONV_TEST_HOOKS
    static const Split pinned = [] {
        Split split{0, 0};
        if(const char* v = std::getenv("HIPCONV_FLEX_WGRAD_SPLIT"))
            if(std::sscanf(v, "%d,%d", &split.px, &split.pw) != 2)
                split = {0, 0};
        return split;
    }();
    // The kernel counts cells × pieces items in an int.
    if(pinned.px > 0 && pinned.px <= persistent::PERSISTENT_GRID_SIZE && pinned.pw > 0 &&
       pinned.pw <= MAX_PW && cells * pinned.parts() <= 0x7fffffff)
        return pinned;
#endif

    // A three-row config has no cells on a layer with Kh < 3, which it does not run.
    if(cells == 0)
        return {};
    // A three-row cell's step does three rows' work, so its pieces may be three times shorter.
    const int64_t steps = (int64_t{par.n} * par.e * par.p * par.q + STEP - 1) / STEP;
    const int pieces =
        static_cast<int>(std::min(std::max(int64_t{1}, persistent::PERSISTENT_GRID_SIZE / cells),
                                  std::max(int64_t{1}, steps * cfg.rows / MIN_PIECE_STEPS)));
    if(pieces % persistent::NUM_XCD == 0)
        return {persistent::NUM_XCD, pieces / persistent::NUM_XCD};
    return {pieces, 1};
}

// The split a config runs: one piece for a no_splits config.
inline Split config_split(const ConvParams& par, const Config& cfg)
{
    return cfg.no_splits ? Split{} : choose_split(par, cfg);
}

// The layer as the kernel reads it.
//
// Shape, geometry, and the divisors that decode a position of the reduction axis Y = N × E × P × Q
// into (n, e, p, q). A conv2d has D = E = Kd = 1. A cell is one workgroup tile of dW: one chunk of
// up to Config::taps taps of Config::rows filter rows of one filter depth, one C tile and one K
// tile.
struct LayerArgs
{
    int n, h, w, c, k, p, q, kh, kw;
    int stride_h, stride_w, dilation_h, dilation_w, pad_h, pad_w;
    int npq; // N × E × P × Q
    MagicDiv pq_div;
    MagicDiv q_div;
    int chunks, c_tiles, k_tiles, cells;

    // The taps of each chunk: chunk j holds chunk_q + 1 taps when j < chunk_rem, else chunk_q.
    // chunk_q = ⌊Kw / chunks⌋ and chunk_rem = Kw − chunk_q × chunks.
    int chunk_q, chunk_rem;

    // Kd × Kh × Kw, the filter positions of dW.
    int positions;

    // The split, and the steps of one partition.
    int px, pw, steps, part_steps;

    // Per-step increments and carry corrections of a lane's position; see StepLoader::advance.
    //
    // A workgroup's step advances pw × STEP positions, which decompose as
    // dn × E × P × Q + de × P × Q + dp × Q + dq with de < E, dp < P and dq < Q, so each digit
    // carries at most once per step.
    int dn, dp, dq;
    uint32_t w_step, w_carry_q;
    uint32_t h_step, h_carry_q, h_carry_p;

    // Byte offsets wrap modulo 2^32.
    //
    // A load uses an offset only for a position inside the tensor, whose true offset from the
    // buffer's base is below 2^31, so the wrapped value equals it.
    uint32_t off_step, off_carry_q, off_carry_p;
    uint32_t delta_step; // bytes of dY per step

    // The rebase interval and the reach of its loads; see rebase_plan.
    //
    // For a rebasing config: the steps between rebases, input elements in a row (W × C), and the
    // input and dY elements the loads of those steps reach above their bases.
    int rebase_steps;
    int64_t row_elems;
    int in_span, delta_span;

    // Bits 4i to 4i + 3 hold the filter row of grid position i; see filter_row_order.
    uint64_t row_order;

    // The conv3d fields: the depth z steps like the row h, and carries from p into e.
    int d, e, kd, stride_d, dilation_d, pad_d;
    MagicDiv epq_div;
    int de;
    uint32_t z_step, z_carry_p, z_carry_e, off_carry_e;
    uint64_t depth_order;
};

// How far the input loads of `positions` consecutive positions reach above their base.
//
// The base is the input row of the first position of N × P × Q, and the reach is in elements.
// The positions span at most ⌈(positions − 1) / Q⌉ output rows past the first, or, when they
// cross into the next image, the rest of the first image and as many rows of the next. With
// P × Q < positions they span several images. A filter row adds up to (Kh − 1) × dilation_h
// rows, and the last row's W × C elements one more row. See
// docs/algorithms/details/direct/direct-flex-wgrad-addressing.md.
inline int64_t input_span(const ConvParams& par, int64_t positions)
{
    const int64_t pq    = int64_t{par.p} * par.q;
    const int64_t rows  = (positions - 1 + par.q - 1) / par.q;
    const int64_t taps  = int64_t{par.kh - 1} * par.dilation_h;
    const int64_t tail  = std::max(int64_t{0}, int64_t{par.h} - int64_t{par.p - 1} * par.stride_h);
    const int64_t reach = pq >= positions ? tail + 2 * rows * par.stride_h + taps + 1
                                          : (positions - 1 + pq - 1) / pq * par.h +
                                                int64_t{par.p} * par.stride_h + taps + 1;
    return reach * par.w * par.c;
}

// The most steps between rebases whose loads stay within 2 GiB of the bases.
//
// The bases are set at the first step's first position, and a workgroup's step advances pw × STEP
// positions, pw being the split's pieces per partition. At least 1 when the layer is applicable.
// With HIPCONV_TEST_HOOKS, HIPCONV_FLEX_WGRAD_REBASE_STEPS=r caps it at r.
inline int rebase_plan(const ConvParams& par, int pw)
{
#ifdef HIPCONV_TEST_HOOKS
    static const int64_t cap = [] {
        const char* v = std::getenv("HIPCONV_FLEX_WGRAD_REBASE_STEPS");
        return v != nullptr && std::atoi(v) > 0 ? int64_t{std::atoi(v)} : int64_t{0x7fffffff};
    }();
#else
    constexpr int64_t cap = 0x7fffffff;
#endif
    constexpr int64_t int32_max = 0x7fffffff;
    const int64_t elem          = static_cast<int64_t>(sizeof_data_type(par.input_type));
    const int64_t steps         = (int64_t{par.n} * par.p * par.q + STEP - 1) / STEP;
    const auto fits             = [&](int64_t r) {
        const int64_t positions = (r - 1) * pw * STEP + STEP;
        return input_span(par, positions) * elem <= int32_max &&
               positions * par.k * elem <= int32_max;
    };
    int64_t lo = 1;
    int64_t hi = std::max(int64_t{1}, steps);
    while(lo < hi)
    {
        const int64_t mid = (lo + hi + 1) / 2;
        if(fits(mid))
            lo = mid;
        else
            hi = mid - 1;
    }
    return static_cast<int>(std::min(lo, cap));
}

// Whether the input or dY passes 2 GiB, so that its loads need buffer bases that move.
// With HIPCONV_TEST_HOOKS, HIPCONV_FLEX_WGRAD_REBASE=1 rebases every layer.
inline bool needs_rebase(const ConvParams& par)
{
#ifdef HIPCONV_TEST_HOOKS
    static const bool forced = [] {
        const char* v = std::getenv("HIPCONV_FLEX_WGRAD_REBASE");
        return v != nullptr && std::atoi(v) == 1;
    }();
    if(forced)
        return true;
#endif
    constexpr int64_t int32_max = 0x7fffffff;
    const int64_t elem          = static_cast<int64_t>(sizeof_data_type(par.input_type));
    return int64_t{par.n} * par.d * par.h * par.w * par.c * elem > int32_max ||
           int64_t{par.n} * par.e * par.p * par.q * par.k * elem > int32_max;
}

// Whether the rebasing configs address the layer.
//
// rebase() holds the wave's first input row in an int, and one step's input and dY loads must
// reach within 2 GiB of a base.
//
// The dY bound also keeps K at most 2^25, far below divup(K, tile_k)'s int overflow.
inline bool rebase_fits(const ConvParams& par)
{
    constexpr int64_t int32_max = 0x7fffffff;
    const int64_t elem          = static_cast<int64_t>(sizeof_data_type(par.input_type));
    return input_span(par, STEP) * elem <= int32_max && int64_t{STEP} * par.k * elem <= int32_max &&
           int64_t{par.p} * par.stride_h + int64_t{par.kh} * par.dilation_h <= int32_max;
}

// The filter rows in tap-phase order: rows whose taps read the same input rows are consecutive.
//
// Rows r and r' share a phase when r ≡ r' mod stride_h / gcd(stride_h, dilation_h); see the section
// "Filter row order in the grid" of the algorithm document.
inline uint64_t filter_row_order(int kh, int stride_h, int dilation_h)
{
    const int period = stride_h / std::gcd(stride_h, dilation_h);
    uint64_t order   = 0;
    int i            = 0;
    for(int phase = 0; phase < minimum(period, kh); ++phase)
        for(int64_t r = phase; r < kh; r += period)
            order |= static_cast<uint64_t>(r) << (4 * i++);
    return order;
}

inline LayerArgs layer_args(const ConvParams& par, const Split& split, const Config& cfg)
{
    const int taps = cfg.taps;
    LayerArgs a{};
    a.n           = par.n;
    a.d           = par.d;
    a.h           = par.h;
    a.w           = par.w;
    a.c           = par.c;
    a.k           = par.k;
    a.e           = par.e;
    a.p           = par.p;
    a.q           = par.q;
    a.kd          = par.kd;
    a.kh          = par.kh;
    a.kw          = par.kw;
    a.stride_d    = par.stride_d;
    a.stride_h    = par.stride_h;
    a.stride_w    = par.stride_w;
    a.dilation_d  = par.dilation_d;
    a.dilation_h  = par.dilation_h;
    a.dilation_w  = par.dilation_w;
    a.pad_d       = par.pad_d;
    a.pad_h       = par.pad_h;
    a.pad_w       = par.pad_w;
    a.npq         = static_cast<int>(int64_t{par.n} * par.e * par.p * par.q);
    a.epq_div     = MagicDiv(static_cast<uint32_t>(par.e * par.p * par.q));
    a.pq_div      = MagicDiv(static_cast<uint32_t>(par.p * par.q));
    a.q_div       = MagicDiv(static_cast<uint32_t>(par.q));
    a.chunks      = divup(par.kw, taps);
    a.chunk_q     = par.kw / a.chunks;
    a.chunk_rem   = par.kw - a.chunk_q * a.chunks;
    a.c_tiles     = divup(par.c, cfg.tile_c);
    a.k_tiles     = divup(par.k, cfg.tile_k);
    a.cells       = static_cast<int>(cell_count(par, cfg));
    a.positions   = static_cast<int>(int64_t{par.kd} * par.kh * par.kw);
    a.row_order   = filter_row_order(par.kh, par.stride_h, par.dilation_h);
    a.depth_order = filter_row_order(par.kd, par.stride_d, par.dilation_d);

    a.px         = split.px;
    a.pw         = split.pw;
    a.steps      = divup(a.npq, STEP);
    a.part_steps = divup(a.steps, split.px);

    // A conv2d carries from p into n; a conv3d from p into e and from e into n.
    const int pq        = par.p * par.q;
    const int epq       = par.e * pq;
    const int stride    = split.pw * STEP;
    a.dn                = stride / epq;
    a.de                = stride % epq / pq;
    a.dp                = stride % pq / par.q;
    a.dq                = stride % par.q;
    const int64_t elem  = static_cast<int64_t>(sizeof_data_type(par.input_type));
    const int64_t col   = int64_t{par.stride_w} * par.c * elem;
    const int64_t row   = int64_t{par.stride_h} * par.w * par.c * elem;
    const int64_t plane = int64_t{par.h} * par.w * par.c * elem;
    const int64_t slice = int64_t{par.stride_d} * plane;
    const int64_t image = int64_t{par.d} * plane;
    a.w_step            = static_cast<uint32_t>(int64_t{a.dq} * par.stride_w);
    a.w_carry_q         = static_cast<uint32_t>(-int64_t{par.q} * par.stride_w);
    a.h_step            = static_cast<uint32_t>(int64_t{a.dp} * par.stride_h);
    a.h_carry_q         = static_cast<uint32_t>(par.stride_h);
    a.h_carry_p         = static_cast<uint32_t>(-int64_t{par.p} * par.stride_h);
    a.z_step            = static_cast<uint32_t>(int64_t{a.de} * par.stride_d);
    a.z_carry_p         = static_cast<uint32_t>(par.stride_d);
    a.z_carry_e         = static_cast<uint32_t>(-int64_t{par.e} * par.stride_d);
    a.off_step    = static_cast<uint32_t>(a.dq * col + a.dp * row + a.de * slice + a.dn * image);
    a.off_carry_q = static_cast<uint32_t>(row - par.q * col);
    a.off_carry_p = static_cast<uint32_t>((par.dims == 3 ? slice : image) - par.p * row);
    a.off_carry_e = static_cast<uint32_t>(image - par.e * slice);
    a.delta_step  = static_cast<uint32_t>(int64_t{stride} * par.k * elem);
    if(cfg.rebase)
    {
        a.row_elems         = int64_t{par.w} * par.c;
        a.rebase_steps      = rebase_plan(par, split.pw);
        const int64_t reach = (int64_t{a.rebase_steps} - 1) * split.pw * STEP + STEP;
        a.in_span = static_cast<int>(std::min(input_span(par, reach), int64_t{0x7fffffff} / elem));
        a.delta_span = static_cast<int>(std::min(reach * par.k, int64_t{0x7fffffff} / elem));
    }
    return a;
}

// The LDS layouts of a tap's input window and a step's dY, both read transposed.
//
// The window is Y(32) × C(group_c) and dY is Y(32) × K(delta_cols), in direct_wgrad's row layout;
// dY's channels past tile_k hold zeros. See
// docs/algorithms/details/direct/direct-flex-wgrad-lds.md.
template <Config cfg>
using InLayout = direct_wgrad::RowLayout<STEP, cfg.group_c()>;
template <Config cfg>
using DeltaLayout = direct_wgrad::RowLayout<STEP, cfg.delta_cols()>;

template <Config cfg>
constexpr int WINDOW_ELEMS = InLayout<cfg>::size_elems;

template <Config cfg>
constexpr int in_stage_elems = cfg.in_groups() * cfg.stage_windows() * WINDOW_ELEMS<cfg>;
template <Config cfg>
constexpr int delta_stage_elems = DeltaLayout<cfg>::size_elems;

// A load of 16 bytes per lane fills 1 KiB.
// A tap window takes group_c / 16 of them, dY delta_cols / 16.
static constexpr int LANE_BYTES = 16;
template <Config cfg>
constexpr int in_window_waves = cfg.group_c() / 16;
template <Config cfg>
constexpr int delta_waves = cfg.delta_cols() / 16;

// How the waves divide a step's loads.
//
// Without Config::shared_loads, each of a wave group's four waves loads one part of each of its
// group's tap windows, and each of the eight waves one part of dY. With it, the waves share the
// loads of all windows of both wave groups and of dY; see
// docs/algorithms/details/direct/direct-flex-wgrad-whole-filter.md.
template <Config cfg>
constexpr bunnies::buffer_load_to_lds_config IN_LOAD{STEP,
                                                     cfg.group_c(),
                                                     LANE_BYTES,
                                                     in_window_waves<cfg>};
template <Config cfg>
constexpr bunnies::buffer_load_to_lds_config DELTA_LOAD{STEP,
                                                        cfg.delta_cols(),
                                                        LANE_BYTES,
                                                        delta_waves<cfg>};

// RowLoader::decode maps an LDS element to its source (column, channel), inverting the swizzle.
template <Config cfg, DataType DT>
using InDecode =
    direct_wgrad::RowLoader<InLayout<cfg>, direct_wgrad::LdsType<DT>, in_window_waves<cfg>>;
template <Config cfg, DataType DT>
using DeltaDecode =
    direct_wgrad::RowLoader<DeltaLayout<cfg>, direct_wgrad::LdsType<DT>, delta_waves<cfg>>;

template <typename Decode>
__device__ std::array<int, 2> swizzle_inverse(int elem)
{
    const auto src = Decode::decode(elem);
    return {src.col, src.chan};
}

// dY loads one wave issues per step without shared loads.
template <Config cfg>
constexpr int delta_units = !cfg.shared_loads() ? delta_waves<cfg> / WAVES : 1;

// Buffer loads one wave issues per step.
//
// Without shared loads, one per tap and delta_units for dY; with them, an equal share of all
// windows' and dY's loads.
template <Config cfg>
constexpr int loads_per_step =
    !cfg.shared_loads()
        ? cfg.taps + delta_units<cfg>
        : divup(cfg.in_groups() * cfg.cell_taps() * in_window_waves<cfg> + delta_waves<cfg>, WAVES);

// For each wave, the lane that holds the wave's first position in a step.
//
// That lane's element has the smallest decoded position (`.col`) among the step's STEP
// positions.
template <typename Decode, int Waves>
constexpr std::array<int, Waves> first_column_lanes(int lane_elems)
{
    std::array<int, Waves> lanes{};
    for(int wave = 0; wave < Waves; ++wave)
    {
        int best = 0;
        for(int lane = 1; lane < WAVE_SIZE; ++lane)
            if(Decode::decode((wave * WAVE_SIZE + lane) * lane_elems).col <
               Decode::decode((wave * WAVE_SIZE + best) * lane_elems).col)
                best = lane;
        lanes[wave] = best;
    }
    return lanes;
}

// Issues the global-to-LDS loads of one step for one wave, and advances to the next step.
//
// A lane decodes (n, e, p, q) once per cell, then advances it pw × STEP positions each step using
// Bresenham integer DDA; see docs/algorithms/details/direct/direct-flex-wgrad-addressing.md.
//
// With cfg.rebase, every rebase_steps steps the wave moves the input buffer's base to the
// input row of its first position, and the dY buffer's base to that position. It reads the
// position from the lane that holds it. The lanes' offsets are then from the new bases, so
// 32-bit offsets reach a tensor of any size.
template <Config cfg, DataType DT>
struct StepLoader
{
    using T = direct_wgrad::LdsType<DT>;

    static constexpr int LANE_ELEMS = LANE_BYTES / static_cast<int>(sizeof(T));
    static constexpr auto IN_FIRST =
        first_column_lanes<InDecode<cfg, DT>, WAVES_PER_GROUP>(LANE_ELEMS);
    static constexpr auto DELTA_FIRST = first_column_lanes<DeltaDecode<cfg, DT>, WAVES>(LANE_ELEMS);

    // UNITS is the loads one wave issues per step.
    // With shared loads, IN_UNITS is the step's input loads over all eight waves.
    static constexpr int UNITS    = loads_per_step<cfg>;
    static constexpr int IN_UNITS = cfg.in_groups() * cfg.cell_taps() * in_window_waves<cfg>;
    static constexpr int LOADS    = IN_UNITS + delta_waves<cfg>;
    static_assert(!cfg.shared_loads() || UNITS * WAVES - LOADS < WAVES,
                  "a wave issues at most one load that moves no data");
    static constexpr int DELTA_UNITS = delta_units<cfg>;
    static_assert(!cfg.shared_loads() ? DELTA_UNITS * WAVES == delta_waves<cfg>
                                      : cfg.delta_cols() == cfg.tile_k,
                  "without shared loads every wave loads the same number of dY parts; with "
                  "shared loads the dY row has no padding");
    static_assert(!cfg.rebase || DELTA_UNITS == 1, "rebase() moves one dY part per wave");

    const LayerArgs* a;
    const T* in;
    const T* delta;
    int wave_group;
    int in_group; // the wave's index within its group
    int wave;
    uint32_t tap_bytes; // bytes between adjacent taps

    // The lane's position (n, e, p, q); e only with cfg.depth.
    int n, e, p, q;

    // The lane's input depth, row and column at the chunk's first tap.
    //
    // They wrap modulo 2^32 like the byte offsets: a padding depth, row or column wraps above the
    // bound and fails the unsigned test. z only with cfg.depth.
    uint32_t z, h, w;

    // The lane's dY position, for each of the wave's dY parts.
    int delta_y[DELTA_UNITS];

    // Whether the lane's dY channel lies inside the tile, for each dY part.
    //
    // A lane past tile_k loads at delta_oob, past the end of the dY buffer, which moves no data and
    // writes zeros.
    bool delta_live[DELTA_UNITS];

    // The lane's byte offsets into the input and dY buffers, modulo 2^32; see LayerArgs.
    uint32_t in_off, delta_off[DELTA_UNITS];

    // The buffers and their sizes in bytes.
    arch::buffer_t in_rsrc, delta_rsrc;
    int in_oob, delta_oob;

    // With shared loads, the wave-uniform offsets of each of the wave's loads.
    //
    // The input row and column of its window relative to h and w, the byte offset relative to
    // in_off, and the window's LDS offset.
    struct Units
    {
        uint32_t h[UNITS], w[UNITS], off[UNITS];
        int lds[UNITS];
    };
    struct NoUnits
    {
    };
    [[no_unique_address]] std::conditional_t<cfg.shared_loads(), Units, NoUnits> units;

    // With cfg.rebase: the bases, and the steps left before the next rebase.
    //
    // The bases are byte offsets from the tensors' start, modulo 2^32.
    // The bases are wave-uniform but held in VGPRs: the main loop is short of SGPRs, and only the
    // rebase reads them.
    uint32_t in_base, delta_base;
    int until_rebase;

    // The part of a tap window, and of dY, that this wave's lanes load.
    __device__ int in_part() const
    {
        return !cfg.shared_loads() ? in_group : wave % in_window_waves<cfg>;
    }
    __device__ int delta_part(int u) const
    {
        return !cfg.shared_loads() ? wave + u * WAVES : (wave - IN_UNITS % WAVES + WAVES) % WAVES;
    }

    // Decodes the lane's first position and offsets for a cell.
    //
    // in_chan0: the wave group's first channel, or with shared loads the cell's first channel;
    // delta_chan0: the cell's first filter; depth0: t × dilation_d − pad_d, the input depth of
    // e = 0 at the cell's filter depth t; row0: r × dilation_h − pad_h, the input row of p = 0 at
    // a one-row cell's filter row, or −pad_h for a three-row cell; col0: s0 × dilation_w − pad_w,
    // the input column of q = 0 at the chunk's first tap s0.
    __device__ void
    start(int first_step, int in_chan0, int delta_chan0, int depth0, int row0, int64_t col0)
    {
        constexpr int elem        = static_cast<int>(sizeof(T));
        constexpr int round_elems = WAVE_SIZE * LANE_ELEMS;
        const int lane            = bunnies::lane_id();

        const auto in_src = InDecode<cfg, DT>::decode(in_part() * round_elems + lane * LANE_ELEMS);
        const int y       = first_step * STEP + in_src.col;
        int pq_rem;
        int64_t image;
        if constexpr(cfg.depth)
        {
            n      = static_cast<int>(a->epq_div.div(static_cast<uint32_t>(y)));
            pq_rem = y - n * (a->e * a->p * a->q);
            e      = static_cast<int>(a->pq_div.div(static_cast<uint32_t>(pq_rem)));
            pq_rem -= e * (a->p * a->q);
            const int64_t depth = int64_t{e} * a->stride_d + depth0;
            z                   = static_cast<uint32_t>(depth);
            image               = int64_t{n} * a->d + depth;
        }
        else
        {
            n      = static_cast<int>(a->pq_div.div(static_cast<uint32_t>(y)));
            pq_rem = y - n * (a->p * a->q);
            image  = n;
        }
        p                   = static_cast<int>(a->q_div.div(static_cast<uint32_t>(pq_rem)));
        q                   = pq_rem - p * a->q;
        const int64_t row   = int64_t{p} * a->stride_h + row0;
        const int64_t col   = int64_t{q} * a->stride_w + col0;
        h                   = static_cast<uint32_t>(row);
        w                   = static_cast<uint32_t>(col);
        const int64_t pixel = (image * a->h + row) * a->w + col;
        in_off              = static_cast<uint32_t>((pixel * a->c + in_chan0 + in_src.chan) * elem);

        int delta_chan[DELTA_UNITS];
        for(int u = 0; u < DELTA_UNITS; ++u)
        {
            const auto delta_src =
                DeltaDecode<cfg, DT>::decode(delta_part(u) * round_elems + lane * LANE_ELEMS);
            delta_y[u]    = first_step * STEP + delta_src.col;
            delta_chan[u] = delta_src.chan;
            delta_live[u] = delta_src.chan < cfg.tile_k;
        }
        if constexpr(cfg.rebase)
        {
            in_base      = 0;
            delta_base   = 0;
            in_base      = bunnies::pin_vgpr(in_base);
            delta_base   = bunnies::pin_vgpr(delta_base);
            until_rebase = 0;
            in_oob       = a->in_span * elem;
            delta_oob    = a->delta_span * elem;
        }
        else
        {
            const int64_t in_elems    = int64_t{a->n} * (cfg.depth ? a->d : 1) * a->h * a->w * a->c;
            const int64_t delta_elems = int64_t{a->npq} * a->k;
            in_rsrc                   = arch::make_buffer(in, in_elems);
            delta_rsrc                = arch::make_buffer(delta, delta_elems);
            in_oob                    = static_cast<int>(in_elems * elem);
            delta_oob                 = static_cast<int>(delta_elems * elem);
        }
        for(int u = 0; u < DELTA_UNITS; ++u)
            delta_off[u] = static_cast<uint32_t>(
                (int64_t{delta_y[u]} * a->k + delta_chan0 + delta_chan[u]) * elem);

        // Load j of this wave is load wave + j × WAVES of the step.
        //
        // The step's loads are numbered over the windows (group, row, tap) with in_window_waves
        // parts each, then over dY's parts.
        if constexpr(cfg.shared_loads())
            bunnies::static_unroll<UNITS>([&](auto jj) {
                constexpr int j  = decltype(jj)::value;
                const int u      = wave + j * WAVES;
                const int load   = minimum(u, IN_UNITS - 1) / in_window_waves<cfg>;
                const int group  = load / cfg.cell_taps();
                const int i      = load % cfg.cell_taps() / cfg.taps;
                const int s      = load % cfg.taps;
                const int window = (group * cfg.rows + i) * cfg.row_windows() + s;
                const int r = cfg.rows == 1 ? 0 : static_cast<int>((a->row_order >> (4 * i)) & 0xf);
                const int64_t dr = int64_t{r} * a->dilation_h;
                const int64_t ds = int64_t{s} * a->dilation_w;
                units.h[j]       = static_cast<uint32_t>(dr);
                units.w[j]       = static_cast<uint32_t>(ds);
                units.off[j] =
                    static_cast<uint32_t>(((dr * a->w + ds) * a->c + group * cfg.group_c()) * elem);
                units.lds[j] = window * WINDOW_ELEMS<cfg>;
            });
    }

    // Moves the buffers to the wave's first input row and dY position.
    //
    // The lanes' offsets move to the new bases. The base row is clamped into its image, so that a
    // pixel of a later image lies above it. Each base is clamped into its tensor, up to one past
    // its end, so that no buffer starts outside the allocation.
    __device__ void rebase()
    {
        constexpr int64_t elem = static_cast<int64_t>(sizeof(T));
        static_assert(!cfg.shared_loads(),
                      "rebase() reads the lanes of a wave group's window parts");
        int in_lane    = IN_FIRST[0];
        int delta_lane = DELTA_FIRST[0];
        bunnies::static_unroll<WAVES>([&](auto i) {
            constexpr int v = decltype(i)::value;
            if constexpr(v < WAVES_PER_GROUP)
                if(in_group == v)
                    in_lane = IN_FIRST[v];
            if(wave == v)
                delta_lane = DELTA_FIRST[v];
        });

        const int n_first      = __builtin_amdgcn_readlane(n, in_lane);
        const int h_first      = __builtin_amdgcn_readlane(static_cast<int>(h), in_lane);
        const int64_t in_elems = int64_t{a->n} * a->h * a->row_elems;
        const int64_t base     = std::min(
            in_elems, (int64_t{n_first} * a->h + std::clamp(h_first, 0, a->h)) * a->row_elems);
        const auto new_in_base = static_cast<uint32_t>(base * elem);
        // A buffer ends at the end of its tensor, and is empty when its base is that end.
        //
        // A lane past C or K reads the next pixel's channels, which past the last pixel lie outside
        // the allocation; the loads issued past a piece's last step can rebase to the end.
        in_rsrc = arch::make_buffer(in + base, std::min(int64_t{a->in_span}, in_elems - base));
        in_off += in_base - new_in_base;
        in_base = new_in_base;

        const int y_first         = __builtin_amdgcn_readlane(delta_y[0], delta_lane);
        const int64_t delta_elems = int64_t{a->npq} * a->k;
        const int64_t delta_first = std::min(delta_elems, int64_t{y_first} * a->k);
        const auto new_delta_base = static_cast<uint32_t>(delta_first * elem);
        delta_rsrc                = arch::make_buffer(delta + delta_first,
                                       std::min(int64_t{a->delta_span}, delta_elems - delta_first));
        delta_off[0] += delta_base - new_delta_base;
        delta_base = new_delta_base;
        in_base    = bunnies::pin_vgpr(in_base);
        delta_base = bunnies::pin_vgpr(delta_base);
    }

    // Whether advance() computes its carries from sign masks in place of compares and selects.
    //
    // The masks take VGPRs where the compares' lane masks took SGPRs. They move spills into the
    // split K(160) kernel's main loop.
    static constexpr bool MASK_CARRIES = cfg.no_splits || cfg.tile_k != 160;

    __device__ void advance()
    {
        if constexpr(MASK_CARRIES)
            carry_masks();
        else
            carry_selects();

        for(int u = 0; u < DELTA_UNITS; ++u)
        {
            delta_y[u] += a->pw * STEP;
            delta_off[u] += a->delta_step;
        }
    }

    __device__ void carry_selects()
    {
        q += a->dq;
        w += a->w_step;
        p += a->dp;
        h += a->h_step;
        n += a->dn;
        in_off += a->off_step;

        const bool carry_q = q >= a->q;
        q                  = carry_q ? q - a->q : q;
        w                  = carry_q ? w + a->w_carry_q : w;
        p                  = carry_q ? p + 1 : p;
        h                  = carry_q ? h + a->h_carry_q : h;
        in_off             = carry_q ? in_off + a->off_carry_q : in_off;

        const bool carry_p = p >= a->p;
        p                  = carry_p ? p - a->p : p;
        h                  = carry_p ? h + a->h_carry_p : h;
        if constexpr(!cfg.depth)
            n = carry_p ? n + 1 : n;
        in_off = carry_p ? in_off + a->off_carry_p : in_off;
        if constexpr(cfg.depth)
        {
            e += a->de;
            z += a->z_step;
            e = carry_p ? e + 1 : e;
            z = carry_p ? z + a->z_carry_p : z;

            const bool carry_e = e >= a->e;
            e                  = carry_e ? e - a->e : e;
            z                  = carry_e ? z + a->z_carry_e : z;
            n                  = carry_e ? n + 1 : n;
            in_off             = carry_e ? in_off + a->off_carry_e : in_off;
        }
    }

    __device__ void carry_masks()
    {
        // m is 0 on a carry and all ones otherwise: d is in [−bound, bound).
        const auto wrap = [](int& digit, int d, int bound) {
            const int m = d >> 31;
            digit       = d + (m & bound);
            return m;
        };
        const auto add = [](uint32_t& x, uint32_t step, int m, uint32_t correction) {
            x = x + step + (~static_cast<uint32_t>(m) & correction);
        };

        const int mq = wrap(q, q + a->dq - a->q, a->q);
        add(w, a->w_step, mq, a->w_carry_q);
        add(h, a->h_step, mq, a->h_carry_q);
        add(in_off, a->off_step, mq, a->off_carry_q);

        const int mp = wrap(p, p + a->dp + mq + 1 - a->p, a->p);
        add(h, 0, mp, a->h_carry_p);
        add(in_off, 0, mp, a->off_carry_p);
        if constexpr(!cfg.depth)
            n = n + a->dn + mp + 1;
        else
        {
            add(z, a->z_step, mp, a->z_carry_p);
            const int me = wrap(e, e + a->de + mp + 1 - a->e, a->e);
            add(z, 0, me, a->z_carry_e);
            add(in_off, 0, me, a->off_carry_e);
            n = n + a->dn + me + 1;
        }
    }

    // Rebases when the next load needs it.
    //
    // A step calls this before its LDS reads: a branch between the reads and load() would keep the
    // scheduler from issuing the loads first.
    __device__ void prepare()
    {
        if constexpr(cfg.rebase)
        {
            if(until_rebase == 0)
            {
                rebase();
                until_rebase = a->rebase_steps;
            }
            --until_rebase;
        }
    }

    // prepare() must precede each call.
    __device__ void load(T* in_slot, T* delta_slot)
    {
        if constexpr(cfg.shared_loads())
        {
            load_cell(in_slot, delta_slot);
            return;
        }
        bool row = n < a->n && h < static_cast<uint32_t>(a->h);
        if constexpr(cfg.depth)
            row = row && z < static_cast<uint32_t>(a->d);
        bunnies::static_unroll<cfg.taps>([&](auto tap) {
            constexpr int s = decltype(tap)::value;
            const bool in_image =
                row && w + static_cast<uint32_t>(s * a->dilation_w) < static_cast<uint32_t>(a->w);
            const int voff = in_image ? static_cast<int>(in_off + s * tap_bytes) : in_oob;
            bunnies::buffer_load_to_lds<arch, IN_LOAD<cfg>>(
                in_group,
                in_rsrc,
                [=](int, int) -> std::array<int, 2> { return {voff, 0}; },
                swizzle_inverse<InDecode<cfg, DT>>,
                in_slot,
                (wave_group * cfg.stage_windows() + s) * WINDOW_ELEMS<cfg>);
        });

        load_delta(delta_slot);
        advance();
    }

    __device__ void load_delta(T* delta_slot)
    {
        bunnies::static_unroll<DELTA_UNITS>([&](auto uu) {
            constexpr int u = decltype(uu)::value;
            bool live       = delta_y[u] < a->npq;
            if constexpr(cfg.delta_cols() != cfg.tile_k)
                live = live && delta_live[u];
            const int voff = live ? static_cast<int>(delta_off[u]) : delta_oob;
            bunnies::buffer_load_to_lds<arch, DELTA_LOAD<cfg>>(
                delta_part(u), delta_rsrc, [=](int, int) -> std::array<int, 2> {
                return {voff, 0};
            }, swizzle_inverse<DeltaDecode<cfg, DT>>, delta_slot, 0);
        });
    }

    // With shared loads, issues the wave's UNITS loads of a step.
    //
    // They are parts of tap windows of either wave group, and on some waves a part of dY.
    // Each wave group reads windows the other group's waves load. run_step's vmcnt wait before
    // each barrier completes a slot's loads before either group reads it; see
    // docs/algorithms/details/direct/direct-flex-wgrad-whole-filter.md.
    __device__ void load_cell(T* in_slot, T* delta_slot)
    {
        // Combine the bounds tests with &: && compiles to an exec-masked branch per load.
        bool row = n < a->n;
        if constexpr(cfg.depth)
            row = row & (z < static_cast<uint32_t>(a->d));
        bunnies::static_unroll<UNITS>([&](auto jj) {
            constexpr int j = decltype(jj)::value;
            const int u     = wave + j * WAVES;
            // Which waves' load j is input and which dY.
            //
            // Load j is input on every wave, input on some waves and dY on the rest, dY on every
            // wave, or dY on some waves and a load that moves no data on the rest.
            //
            // A load that is input on some waves and dY on the rest takes its buffer, offset and
            // LDS address from selects: a branch per load costs more scalar instructions.
            constexpr bool all_in    = (j + 1) * WAVES <= IN_UNITS;
            constexpr bool any_in    = j * WAVES < IN_UNITS;
            constexpr bool all_loads = (j + 1) * WAVES <= LOADS;
            static_assert(all_in || !any_in || all_loads,
                          "a load that is an input load on some wave is a load on every wave");
            const auto in_voff = [&] {
                const bool in_image = row & (h + units.h[j] < static_cast<uint32_t>(a->h)) &
                                      (w + units.w[j] < static_cast<uint32_t>(a->w));
                return in_image ? static_cast<int>(in_off + units.off[j]) : in_oob;
            };
            if constexpr(all_in)
            {
                const int voff = in_voff();
                bunnies::buffer_load_to_lds<arch, IN_LOAD<cfg>>(
                    in_part(), in_rsrc, [=](int, int) -> std::array<int, 2> {
                    return {voff, 0};
                }, swizzle_inverse<InDecode<cfg, DT>>, in_slot, units.lds[j]);
            }
            else if constexpr(any_in)
            {
                static_assert(DELTA_UNITS == 1 && cfg.delta_cols() == cfg.tile_k);
                const bool is_in = u < IN_UNITS;
                const int delta_voff =
                    delta_y[0] < a->npq ? static_cast<int>(delta_off[0]) : delta_oob;
                // voff is selected last.
                // Selected before block and round, it compiles to a branch on the wave index.
                T* const block  = is_in ? in_slot + units.lds[j] : delta_slot;
                const int round = is_in ? in_part() : delta_part(0);
                const int voff  = is_in ? in_voff() : delta_voff;
                bunnies::buffer_load_to_lds_round<arch, LANE_BYTES>(
                    is_in ? in_rsrc : delta_rsrc, block, round, voff);
            }
            else if constexpr(all_loads)
                load_delta(delta_slot);
            else if(u < LOADS)
                load_delta(delta_slot);
            else
                // Every wave issues UNITS loads, so one vmcnt count holds.
                arch::buffer_load_lds_nothing(in_rsrc);
        });
        advance();
    }
};

// The mfma_f32_32x32x16 operands and accumulator of a Config::mfma32 wave.
// S is C(32) × Y(16) blocks and dY Y(16) × K(32) blocks, a step's Y(32) in two of each.
template <DataType DT>
using mat_s32 = arch::matrix<direct_wgrad::operand_fmt<DT>, 32, 16, bunnies::use::A>;
template <DataType DT>
using mat_delta32 = arch::matrix<direct_wgrad::operand_fmt<DT>, 16, 32, bunnies::use::B>;
using mat_wgrad32 = arch::matrix<bunnies::fpfmt::e8m23, 32, 32, bunnies::use::Acc>;

// The K(32) and K(16) tiles of a Config::mfma32 wave.
//
// K32 counts the whole K(32) tiles, which run on mfma_f32_32x32x16. K16 is 1 when a K(16) remains,
// as in a K(80) wave, and that block runs on mfma_f32_16x16x32.
template <Config cfg>
constexpr int K32 = cfg.wave_k() / 32;
template <Config cfg>
constexpr int K16 = cfg.wave_k() % 32 / 16;

template <Config cfg, DataType DT>
struct DeltaTile32
{
    bunnies::reg_tile<mat_delta32<DT>, STEP / 16, K32<cfg>> wide;
    bunnies::reg_tile<direct_wgrad::mat_delta<DT>, 1, K16<cfg>> narrow;
};
template <Config cfg>
struct Tile32
{
    bunnies::reg_tile<mat_wgrad32, 1, K32<cfg>> wide;
    bunnies::reg_tile<direct_wgrad::mat_wgrad, 2, K16<cfg>> narrow;
};

template <Config cfg, DataType DT>
using STile = std::conditional_t<cfg.mfma32(),
                                 bunnies::reg_tile<mat_s32<DT>, 1, STEP / 16>,
                                 direct_wgrad::rt_s<wave_tile(cfg), DT>>;
template <Config cfg, DataType DT>
using DeltaTile = std::
    conditional_t<cfg.mfma32(), DeltaTile32<cfg, DT>, direct_wgrad::rt_delta<wave_tile(cfg), DT>>;
template <Config cfg>
using Tile = std::conditional_t<cfg.mfma32(), Tile32<cfg>, direct_wgrad::rt_wgrad<wave_tile(cfg)>>;

template <Config cfg>
__device__ void zero_tile(Tile<cfg>& acc)
{
    if constexpr(cfg.mfma32())
    {
        bunnies::zero_tile(acc.wide);
        if constexpr(K16<cfg> > 0)
            bunnies::zero_tile(acc.narrow);
    }
    else
    {
        bunnies::zero_tile(acc);
    }
}

// One step of the ping-pong, at position U of the unrolled block.
//
// The schedule is direct_wgrad's run_iteration, with one step of the reduction axis in place of a
// row. Wave group 0 (ping) drains its loads before the barrier that opens its memory phase, and
// wave group 1 (pong) before the barrier that closes its own; the section "Ping-pong Schedule" of
// docs/algorithms/direct/direct-wgrad.md gives the placement.
template <Config cfg, DataType DT, int U, typename InRing, typename DeltaRing>
__device__ void run_step(int wave_group,
                         int c_in_group,
                         int k_base,
                         StepLoader<cfg, DT>& loader,
                         const InRing& in_ring,
                         const DeltaRing& delta_ring,
                         Tile<cfg> (&acc)[cfg.cell_taps()])
{
    constexpr direct_wgrad::Config wt = wave_tile(cfg);
    constexpr int read_slot           = U % cfg.stages;
    constexpr int issue_slot          = (U + cfg.prefetch()) % cfg.stages;
    constexpr int keep                = (cfg.prefetch() - 1) * loads_per_step<cfg>;
    static_assert(keep <= arch::max_vmcnt);

    loader.prepare();

    if(wave_group == 0)
    {
        arch::s_wait_vmcnt<keep>();
        arch::s_wait_lgkmcnt<0>();
    }
    direct_wgrad::phase_barrier();
    __builtin_amdgcn_s_setprio(0);

    // ---- memory phase ----
    auto* const in_slot = in_ring.template get<read_slot>() + (cfg.split_k() ? 0 : wave_group) *
                                                                  cfg.stage_windows() *
                                                                  WINDOW_ELEMS<cfg>;
    if constexpr(cfg.mfma32())
    {
        static_assert(bunnies::num_planes<mat_s32<DT>> == 1);
        static_assert(InLayout<cfg>::Swizzle::template read_conflict_free<mat_s32<DT>>());
        static_assert(DeltaLayout<cfg>::Swizzle::template read_conflict_free<mat_delta32<DT>>());
    }
    STile<cfg, DT> s_tile[cfg.cell_taps()];
    bunnies::static_unroll<cfg.cell_taps()>([&](auto tap) {
        constexpr int x      = decltype(tap)::value;
        constexpr int window = x / cfg.taps * cfg.row_windows() + x % cfg.taps;
        direct_wgrad::load_s<wt, DT, InLayout<cfg>>(
            s_tile[x], in_slot + window * WINDOW_ELEMS<cfg>, 0, c_in_group);
    });
    DeltaTile<cfg, DT> d_tile;
    if constexpr(cfg.mfma32())
    {
        direct_wgrad::load_delta<wt, DT, DeltaLayout<cfg>>(
            d_tile.wide, delta_ring.template get<read_slot>(), k_base);
        if constexpr(K16<cfg> > 0)
            direct_wgrad::load_delta<wt, DT, DeltaLayout<cfg>>(
                d_tile.narrow, delta_ring.template get<read_slot>(), k_base + 32 * K32<cfg>);
    }
    else
    {
        direct_wgrad::load_delta<wt, DT, DeltaLayout<cfg>>(
            d_tile, delta_ring.template get<read_slot>(), k_base);
    }

    loader.load(in_ring.template get<issue_slot>(), delta_ring.template get<issue_slot>());

    if(wave_group != 0)
    {
        arch::s_wait_vmcnt<keep>();
        arch::s_wait_lgkmcnt<0>();
    }
    direct_wgrad::phase_barrier();
    __builtin_amdgcn_s_setprio(1);

    // ---- compute phase ----
    bunnies::static_unroll<cfg.cell_taps()>([&](auto tap) {
        constexpr int s = decltype(tap)::value;
        if constexpr(cfg.mfma32())
        {
            bunnies::mma(acc[s].wide, s_tile[s], d_tile.wide, acc[s].wide);
            if constexpr(K16<cfg> > 0)
            {
                // See "K(80) waves" in docs/algorithms/details/direct/direct-flex-wgrad-mfma32.md.
                bunnies::reg_tile<direct_wgrad::mat_s<DT>, 2, 1> s16;
                arch::matrix_cast(s16, s_tile[s]);
                bunnies::mma(acc[s].narrow, s16, d_tile.narrow, acc[s].narrow);
            }
        }
        else
        {
            bunnies::mma(acc[s], s_tile[s], d_tile, acc[s]);
        }
    });
}

// Store one wave's cfg.rows × cfg.taps × C(wave_c) × K(wave_k) of dW.
//
// dW is K × Kd × Kh × Kw × C, and the cell's row i covers filter positions row_pos[i] to
// row_pos[i] + cfg.taps − 1.
//
// A lane of an fp32 accumulator holds runs of four consecutive channels of one filter, so each
// lane stores a run as one vector.
//
// A channel or filter past the layer takes an offset past the buffer's end and is dropped.
//
// The store's buffer starts at the wave's first filter and channel and spans the wave's filters.
// A dW past 2 GiB is addressable when that span is under 2 GiB (dw_span_fits).
template <Config cfg, DataType DT, typename dw_t>
__device__ void store_dw(Tile<cfg> (&acc)[cfg.cell_taps()],
                         dw_t* wgrad,
                         const LayerArgs& a,
                         const int (&row_pos)[cfg.rows],
                         int c0,
                         int k0)
{
    const int64_t dw_elems = int64_t{a.k} * a.positions * a.c;
    const int64_t first    = std::min(dw_elems, int64_t{k0} * a.positions * a.c + c0);
    const int64_t span     = std::min(dw_elems - first, int64_t{cfg.wave_k()} * a.positions * a.c);
    const arch::buffer_t rsrc = arch::make_buffer(wgrad + first, span);
    const int oob             = static_cast<int>(span * int64_t{sizeof(dw_t)});

    bunnies::static_unroll<cfg.cell_taps()>([&](auto tap) {
        constexpr int s = decltype(tap)::value;
        const int pos   = row_pos[s / cfg.taps] + s % cfg.taps;
        // Store one accumulator tile whose first filter is k_off past the wave's first filter.
        const auto store = [&](auto& tile, int k_off) {
            using tile_t       = std::remove_reference_t<decltype(tile)>;
            using mat          = typename tile_t::matrix;
            const auto voffset = [&](int mb, int nb, int m, int n) {
                const int c = mb * mat::rows + m;
                const int k = k_off + nb * mat::cols + n;
                const int e = (k * a.positions + pos) * a.c + c;
                return c0 + c < a.c && k0 + k < a.k ? e * static_cast<int>(sizeof(dw_t)) : oob;
            };
            if constexpr(std::is_same_v<dw_t, float> && cfg.mfma32() && mat::rows == 16)
                // 16-byte stores of this K(16) tile make the fp32-dW K(160) kernels spill.
                bunnies::buffer_store<8>(rsrc, tile, voffset);
            else if constexpr(std::is_same_v<dw_t, float>)
                bunnies::buffer_store<16>(rsrc, tile, voffset);
            else if constexpr(mat::rows == 32)
            {
                // 64 contiguous bytes of each of 16 filters per store.
                // See docs/algorithms/details/direct/direct-flex-wgrad-mfma32.md.
                using narrow = arch::acc32_row_runs<direct_wgrad::operand_fmt<DT>>;
                bunnies::reg_tile<narrow, tile_t::row_blocks, tile_t::col_blocks> out;
                bunnies::tile_cast(out, tile);
                bunnies::buffer_store<16>(rsrc, out, voffset);
            }
            else
            {
                using narrow = arch::
                    matrix<direct_wgrad::operand_fmt<DT>, mat::rows, mat::cols, bunnies::use::Acc>;
                bunnies::reg_tile<narrow, tile_t::row_blocks, tile_t::col_blocks> out;
                bunnies::tile_cast(out, tile);
                bunnies::buffer_store<8>(rsrc, out, voffset);
            }
        };
        if constexpr(cfg.mfma32())
        {
            store(acc[s].wide, 0);
            if constexpr(K16<cfg> > 0)
                store(acc[s].narrow, 32 * K32<cfg>);
        }
        else
        {
            store(acc[s], 0);
        }
    });
}

// The workspace's direct_wgrad::PartialLayout, one partial dW per piece.
// direct_wgrad's reduction kernel sums the partials.
constexpr direct_wgrad::PartialLayout partial_layout(const LayerArgs& a, const Config& cfg)
{
    return {1, a.k_tiles * cfg.tile_k / 16, a.positions, a.c_tiles * cfg.tile_c / 16};
}

// Store one wave's cfg.rows × cfg.taps × C(wave_c) × K(wave_k) to partial `part`.
// The partial holds it in accumulator order.
template <Config cfg>
__device__ void store_partials(Tile<cfg> (&acc)[cfg.cell_taps()],
                               float* partials,
                               const direct_wgrad::PartialLayout& layout,
                               int part,
                               const int (&row_pos)[cfg.rows],
                               int c16,
                               int k16)
{
    static_assert(!cfg.mfma32(), "a split config's waves run mfma_f32_16x16x32");
    constexpr int block_floats = WAVE_SIZE * 4;
    bunnies::static_unroll<cfg.cell_taps()>([&](auto tap) {
        constexpr int s   = decltype(tap)::value;
        const int pos     = row_pos[s / cfg.taps] + s % cfg.taps;
        float* const base = partials + layout.tile_vec4(part, 0, k16, pos, c16) * 4;
        bunnies::store_tile<arch::global_store_b128>(
            acc[s], base, [&](int mb, int nb, int m, int n) {
            return (nb * layout.positions * layout.c16s + mb) * block_floats + 16 * m + 4 * n;
        });
    });
}

template <Config cfg, DataType DT, typename dw_t>
__device__ void conv2d_direct_flex_wgrad_impl(const ToType<DT>* __restrict__ in,
                                              const ToType<DT>* __restrict__ delta,
                                              dw_t* __restrict__ wgrad,
                                              const LayerArgs& a)
{
    using T = direct_wgrad::LdsType<DT>;
    static_assert(!(cfg.depth && cfg.rebase), "StepLoader::rebase addresses conv2d rows");
    static_assert(IN_LOAD<cfg>.template max_loads_per_wave<arch, T>() == 1 &&
                      IN_LOAD<cfg>.template min_loads_per_wave<arch, T>() == 1 &&
                      DELTA_LOAD<cfg>.template max_loads_per_wave<arch, T>() == 1 &&
                      DELTA_LOAD<cfg>.template min_loads_per_wave<arch, T>() == 1,
                  "loads_per_step counts one load per wave per tap window and one for dY, and "
                  "StepLoader::start decodes the lane's element of that one round");

    const int wave       = bunnies::wave_id();
    const int wave_group = wave / WAVES_PER_GROUP;
    const int in_group   = wave % WAVES_PER_GROUP;

    const int c_in_group = in_group / GROUP_WAVES_K * cfg.wave_c();
    const int k_base =
        (cfg.split_k() ? wave_group * cfg.group_k() : 0) + in_group % GROUP_WAVES_K * cfg.wave_k();
    const int c_base = (cfg.split_k() ? 0 : wave_group * cfg.group_c()) + c_in_group;

    // An item is a cell and a piece of the reduction axis, pieces outermost.
    // Each XCD's block of items is then one partition when px is 8.
    const int items                   = a.cells * a.px * a.pw;
    const direct_wgrad::CellWalk walk = direct_wgrad::plan_cell_walk(
        items, static_cast<int>(gridDim.x), static_cast<int>(blockIdx.x));

    direct_wgrad::with_rows<T, in_stage_elems<cfg>, cfg.stages>([&](auto*... in_slots) {
        const direct_wgrad::RowRing<T, cfg.stages> in_ring{{in_slots...}};
        direct_wgrad::with_rows<T, delta_stage_elems<cfg>, cfg.stages>([&](auto*... delta_slots) {
            const direct_wgrad::RowRing<T, cfg.stages> delta_ring{{delta_slots...}};

            // One item loop per tap count; a tap count no chunk has skips its walk.
            //
            // See docs/algorithms/details/direct/direct-flex-wgrad-chunks.md. A three-row cell
            // holds a 3 × 3 filter, so its only count is cfg.taps.
            bunnies::static_unroll<cfg.rows == 1 ? cfg.taps : 1>([&](auto i) {
                constexpr Config sub = with_taps(cfg, cfg.taps - decltype(i)::value);
                if(sub.taps != a.chunk_q && (a.chunk_rem == 0 || sub.taps != a.chunk_q + 1))
                    return;
                for(int item = walk.begin; item < walk.end; item += walk.stride)
                {
                    // The no_splits config runs one piece, so its items are cells.
                    const int cell  = cfg.no_splits ? item : item % a.cells;
                    const int piece = cfg.no_splits ? 0 : item / a.cells;
                    const int px    = cfg.no_splits ? 0 : piece / a.pw;
                    const int pw    = cfg.no_splits ? 0 : piece % a.pw;

                    // Steps [begin, begin + len) of partition px.
                    // This workgroup takes every a.pw-th, starting at offset pw.
                    const int begin = px * a.part_steps;
                    const int len   = maximum(0, minimum(a.steps, begin + a.part_steps) - begin);
                    const int count = len > pw ? divup(len - pw, a.pw) : 0;

                    const int chunk      = a.chunks == 1 ? 0 : cell % a.chunks;
                    const int rest       = a.chunks == 1 ? cell : cell / a.chunks;
                    const int row_groups = a.kh / cfg.rows;
                    const int pos        = rest % row_groups;
                    int tile             = rest / row_groups;
                    int t                = 0;
                    if constexpr(cfg.depth)
                    {
                        const int depth_pos = tile % a.kd;
                        tile                = tile / a.kd;
                        t = static_cast<int>((a.depth_order >> (4 * depth_pos)) & 0xf);
                    }
                    const int c_tile = tile % a.c_tiles;
                    const int k_tile = tile / a.c_tiles;
                    const int r      = static_cast<int>((a.row_order >> (4 * pos)) & 0xf);
                    const int c0     = c_tile * cfg.tile_c;
                    const int k0     = k_tile * cfg.tile_k;

                    // Chunk sizes differ by at most one tap, so cells do similar work.
                    const int s0   = chunk * a.chunk_q + minimum(chunk, a.chunk_rem);
                    const int taps = a.chunk_q + (chunk < a.chunk_rem ? 1 : 0);

                    // The filter position of each of the cell's rows at its first tap.
                    // A cell of three rows holds the whole filter, in tap-phase order.
                    int row_pos[cfg.rows];
                    if constexpr(cfg.rows == 1)
                        row_pos[0] = (t * a.kh + r) * a.kw + s0;
                    else
                        for(int i = 0; i < cfg.rows; ++i)
                            row_pos[i] =
                                (t * a.kh + static_cast<int>((a.row_order >> (4 * i)) & 0xf)) *
                                    a.kw +
                                s0;

                    if(taps != sub.taps)
                        continue;

                    {
                        StepLoader<sub, DT> loader{.a          = &a,
                                                   .in         = reinterpret_cast<const T*>(in),
                                                   .delta      = reinterpret_cast<const T*>(delta),
                                                   .wave_group = wave_group,
                                                   .in_group   = in_group,
                                                   .wave       = wave,
                                                   .tap_bytes  = static_cast<uint32_t>(
                                                       int64_t{a.dilation_w} * a.c * sizeof(T))};
                        loader.start(begin + pw,
                                     c0 + (!cfg.shared_loads() ? wave_group * cfg.group_c() : 0),
                                     k0,
                                     t * a.dilation_d - a.pad_d,
                                     (cfg.rows == 1 ? r * a.dilation_h : 0) - a.pad_h,
                                     int64_t{s0} * a.dilation_w - a.pad_w);

                        Tile<sub> acc[sub.cell_taps()];
                        for(int s = 0; s < sub.cell_taps(); ++s)
                            zero_tile<sub>(acc[s]);

                        // A piece with no steps stores zeros.
                        if(count > 0)
                        {
                            bunnies::static_unroll<sub.prefetch()>([&](auto i) {
                                constexpr int step = decltype(i)::value;
                                loader.prepare();
                                loader.load(in_ring.template get<step>(),
                                            delta_ring.template get<step>());
                            });
                            arch::s_wait_vmcnt<(sub.prefetch() - 1) * loads_per_step<sub>>();
                            direct_wgrad::phase_barrier();

                            // Pong takes one extra barrier, which puts it half a step behind ping.
                            if(wave_group != 0)
                                direct_wgrad::phase_barrier();

                            constexpr int unroll = sub.stages;
                            const int whole      = count / unroll * unroll;
                            auto run_at          = [&](auto uu) {
                                run_step<sub, DT, decltype(uu)::value>(wave_group,
                                                                       c_in_group,
                                                                       k_base,
                                                                       loader,
                                                                       in_ring,
                                                                       delta_ring,
                                                                       acc);
                            };
                            for(int base = 0; base < whole; base += unroll)
                                bunnies::static_unroll<unroll>(run_at);
                            if(count > whole)
                                direct_wgrad::run_positions<0, unroll, false>(whole, count, run_at);

                            // Ping takes pong's entry barrier, so both groups leave with one count.
                            //
                            // Ping's LDS reads retire before the next cell's prologue refills the
                            // ring.
                            if(wave_group == 0)
                            {
                                arch::s_wait_lgkmcnt<0>();
                                direct_wgrad::phase_barrier();
                            }
                            __builtin_amdgcn_s_setprio(0);
                        }

                        // Retire the never-read loads issued past the piece's last step.
                        // The next cell's prologue issues into the same slots.
                        arch::s_wait_vmcnt<0>();

                        if constexpr(sub.no_splits)
                            store_dw<sub, DT>(acc, wgrad, a, row_pos, c0 + c_base, k0 + k_base);
                        else
                            store_partials<sub>(acc,
                                                wgrad,
                                                partial_layout(a, cfg),
                                                piece,
                                                row_pos,
                                                (c0 + c_base) / 16,
                                                (k0 + k_base) / 16);
                    }
                }

                // Order the waves' loads of one tap count before those of the next.
                // With shared loads, which wave loads a part of a stage depends on the tap count.
                if constexpr(cfg.shared_loads() && cfg.rows == 1)
                    direct_wgrad::phase_barrier();
            });
        });
    });
}

template <Config cfg, DataType DT, typename dw_t>
__global__
__launch_bounds__(cfg.threads(),
                  1) void conv2d_direct_flex_wgrad_cdna4(const ToType<DT>* __restrict__ in,
                                                         const ToType<DT>* __restrict__ delta,
                                                         dw_t* __restrict__ wgrad,
                                                         LayerArgs a)
{
    conv2d_direct_flex_wgrad_impl<cfg, DT, dw_t>(in, delta, wgrad, a);
}

inline LaunchParams get_launch_params(const Config& cfg)
{
    LaunchParams launch;
    launch.grid                 = dim3(persistent::PERSISTENT_GRID_SIZE, 1, 1);
    launch.block_size           = dim3(cfg.threads(), 1, 1);
    launch.dynamic_shared_bytes = 0;
    return launch;
}

// Whether the conv kernel writes fp32: partials, or a dW of type fp32.
inline bool writes_fp32_dw(const Config& cfg, const ConvParams& par)
{
    return !cfg.no_splits || par.weight_grad_type == DataType::fp32;
}

// Unsplit, the kernel writes dW; split, it writes partials to the workspace.
// direct_wgrad's reduction kernel then sums the partials into dW.
template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device&,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    const Split split = config_split(par, cfg);
    const LayerArgs a = layer_args(par, split, cfg);
    auto typed        = [&]<DataType DT>() {
        using dtype = ToType<DT>;
        auto conv   = [&](auto* dst) {
            using dw_t = std::remove_pointer_t<decltype(dst)>;
            conv2d_direct_flex_wgrad_cdna4<cfg, DT, dw_t>
                <<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                    static_cast<const dtype*>(in), static_cast<const dtype*>(wei), dst, a);
        };
        if constexpr(cfg.no_splits)
        {
            if(writes_fp32_dw(cfg, par))
                conv(static_cast<float*>(out));
            else
                conv(static_cast<dtype*>(out));
            return;
        }

        if(workspace == nullptr)
            throw HipError(hipErrorInvalidValue,
                           "direct_flex_wgrad's split partials need a workspace");
        auto* partials = static_cast<float*>(workspace);
        conv(partials);

        auto reduce = [&](auto* dst) {
            direct_wgrad::launch_reduce_partials(
                partials, dst, partial_layout(a, cfg), split.parts(), par.k, par.c, stream);
        };
        if(par.weight_grad_type == DataType::fp32)
            reduce(static_cast<float*>(out));
        else
            reduce(static_cast<dtype*>(out));
    };
    dispatch_half_type(par.input_type, typed);
}

// The conv kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        if constexpr(cfg.no_splits)
        {
            handles.main = writes_fp32_dw(cfg, par)
                               ? kernel_handle(conv2d_direct_flex_wgrad_cdna4<cfg, DT, float>)
                               : kernel_handle(conv2d_direct_flex_wgrad_cdna4<cfg, DT, ToType<DT>>);
        }
        else
            handles.main = kernel_handle(conv2d_direct_flex_wgrad_cdna4<cfg, DT, float>);
    });
    return handles;
}

// Floats of one piece's partial dW: K and C padded to whole tiles, at every filter position.
inline int64_t partial_floats(const ConvParams& par, const Config& cfg)
{
    return int64_t{divup(par.k, cfg.tile_k)} * cfg.tile_k * par.kd * par.kh * par.kw *
           divup(par.c, cfg.tile_c) * cfg.tile_c;
}

// Whether a wave's wave_k filters, at every filter position, fit store_dw's 32-bit offsets.
inline bool dw_span_fits(const ConvParams& par, const Config& cfg)
{
    return int64_t{cfg.wave_k()} * par.kd * par.kh * par.kw * par.c *
               sizeof_data_type(par.weight_grad_type) <=
           0x7fffffff;
}

// The passes launch_impl runs on `par` and the work of each: the conv kernel, then for a split
// config direct_wgrad's reduce_partials_cdna4.
//
// Each item, a cell and a piece (docs/algorithms/details/direct/direct-flex-wgrad-split.md), runs
// its piece's steps over the cell's taps, C(tile_c) and K(tile_k), padding included. A step
// loads tile_c channels of each tap's input at 32 positions and tile_k channels of dY. A load at
// a position past the layer, or whose input row or column lies in the padding, reads nothing. A
// load of a channel past C or K reads the next pixel's channels. Each item also loads
// cfg.prefetch() steps past its piece's last step, and those inside the layer read the next
// piece's positions. The input reads of these loads count at the layer's average per position.
// `resources` are the conv kernel's compiled registers and LDS.
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              const KernelResources* resources,
                              int cu_count)
{
    const Split split      = config_split(par, cfg);
    const LayerArgs a      = layer_args(par, split, cfg);
    const int64_t cells    = cell_count(par, cfg);
    const int64_t npq      = a.npq;
    const int64_t steps    = a.steps;
    const int64_t per_part = a.part_steps;
    const int64_t tiles    = int64_t{a.c_tiles} * a.k_tiles;
    const double elem      = static_cast<double>(sizeof_data_type(par.input_type));

    // Counts the positions in the layer that prefetch loads read past each split part's last step.
    //
    // Prefetch m of a part with len steps loads min(len, pw) steps from begin + max(len, pw) +
    // m × pw. Each step before the last holds STEP positions; the last step holds the rest.
    const int64_t last  = steps - 1;
    const int64_t rest  = npq - last * STEP;
    int64_t extra_count = 0;
    for(int i = 0; i < split.px; ++i)
    {
        const int64_t begin = i * per_part;
        const int64_t len   = std::max<int64_t>(0, std::min(steps, begin + per_part) - begin);
        const int64_t width = std::min<int64_t>(len, split.pw);
        for(int m = 0; width > 0 && m < cfg.prefetch(); ++m)
        {
            const int64_t first = begin + std::max<int64_t>(len, split.pw) + int64_t{m} * split.pw;
            const int64_t end   = first + width;
            extra_count += std::max<int64_t>(0, std::min(end, last) - first) * STEP +
                           (first <= last && last < end ? rest : 0);
        }
    }
    const double extra = static_cast<double>(extra_count);

    // Every tap runs every step once per C and K tile.
    const double flops = static_cast<double>(steps) * par.kd * (par.kh / cfg.rows * cfg.rows) *
                         par.kw * tiles * 2.0 * cfg.tile_c * cfg.tile_k * STEP;
    // An mfma32 wave runs its whole K(32) tiles on mfma_f32_32x32x16 and a K(16) remainder on
    // mfma_f32_16x16x32.
    const double wide   = cfg.mfma32() ? 32.0 * (cfg.wave_k() / 32) / cfg.wave_k() : 0.0;
    const double pairs  = live_pair_count(par);
    const double loaded = (npq + extra) / static_cast<double>(npq);

    PassCost conv     = conv_pass(get_launch_params(cfg), resources, cu_count);
    conv.tasks        = static_cast<std::uint64_t>(cells) * split.parts();
    conv.matrix_flops = flops;
    conv.matrix_cycles =
        mfma_cycles(flops * wide, MFMA_32X32X16) + mfma_cycles(flops * (1 - wide), MFMA_16X16X32);
    conv.bytes_read = elem * (pairs * tiles * cfg.tile_c * loaded +
                              static_cast<double>(cells) * (npq + extra) * cfg.tile_k);

    const double dw_elems = static_cast<double>(par.k) * par.kd * par.kh * par.kw * par.c;
    const double dw_bytes = dw_elems * sizeof_data_type(par.weight_grad_type);
    LaunchCost cost;
    if(cfg.no_splits)
    {
        conv.bytes_written = dw_bytes;
        cost.add(conv);
        return cost;
    }
    const direct_wgrad::PartialLayout layout = partial_layout(a, cfg);
    conv.bytes_written = split.parts() * static_cast<double>(direct_wgrad::partial_bytes(layout));
    cost.add(conv);
    cost.add(direct_wgrad::reduce_partials_cost(layout, split.parts(), dw_bytes));
    return cost;
}

class DirectFlexWgrad_ConvKernel : public DirectConvKernel
{
public:
    constexpr DirectFlexWgrad_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "direct_flex_wgrad";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }

    // Does not chain to DirectConvKernel::is_applicable, which rejects Wgrad.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        if(par.direction != Direction::Wgrad)
            return false;
        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        if(par.weight_type != par.input_type || par.output_grad_type() != par.input_type)
            return false;
        if(par.weight_grad_type != DataType::fp32 && par.weight_grad_type != par.input_type)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.groups != 1)
            return false;
        // A 16-byte load must stay inside one pixel's channels.
        if(par.c % 8 != 0 || par.k % 8 != 0)
            return false;
        if(par.kh > MAX_KH || par.kd > MAX_KH)
            return false;
        // Loads take 32-bit offsets.
        //
        // The offsets count from each tensor's start or, for a tensor past 2 GiB, from buffer
        // bases that move every rebase_steps steps (needs_rebase).
        constexpr int64_t int32_max = 0x7fffffff;
        const int64_t elem          = static_cast<int64_t>(sizeof_data_type(par.input_type));
        // How far a lane's int position counters run past the reduction axis.
        //
        // STEP past its end, plus MAX_PREFETCH + 1 steps of up to MAX_PW × STEP positions: the
        // loads issued after a piece's last step and the advance after the last load.
        constexpr int64_t overrun = (1 + int64_t{MAX_PREFETCH + 1} * MAX_PW) * STEP;
        if(int64_t{par.n} * par.e * par.p * par.q > int32_max - overrun)
            return false;
        // The depth configs address from the tensors' start.
        if(par.dims == 3)
            return int64_t{par.n} * par.d * par.h * par.w * par.c * elem <= int32_max &&
                   int64_t{par.n} * par.e * par.p * par.q * par.k * elem <= int32_max;
        return !needs_rebase(par) || rebase_fits(par);
    }

    // Every config that computes the layer.
    //
    // A three-row config needs a 3 × 3 filter; a conv2d config that does not rebase needs a tensor
    // under 2 GiB. A no_splits config needs dw_span_fits. A split config needs two or more pieces,
    // since the no_splits config with its tile stores dW directly, and a piece within
    // store_partials' int offsets, which only a pinned split can exceed.
    bool is_valid_config(const Device& /*dev*/, const ConvParams& par) const override
    {
        const bool depth = par.dims == 3;
        if(cfg_.depth != depth || (cfg_.rows == 3 && (par.kh != 3 || par.kw != 3)))
            return false;
        if(cfg_.no_splits && !dw_span_fits(par, cfg_))
            return false;
        if(!cfg_.no_splits &&
           (choose_split(par, cfg_).parts() == 1 || partial_floats(par, cfg_) > 0x7fffffff))
            return false;
        return cfg_.rebase ? rebase_fits(par) : depth || !needs_rebase(par);
    }

    size_t get_workspace_size(const Device& /*dev*/, const ConvParams& par) const override
    {
        if(cfg_.no_splits)
            return 0;
        const Split split = choose_split(par, cfg_);
        return direct_wgrad::partial_bytes(partial_layout(layer_args(par, split, cfg_), cfg_)) *
               split.parts();
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams&) const override
    {
        return direct_flex_wgrad::get_launch_params(cfg_);
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return direct_flex_wgrad::launch_cost(
            cfg_, par, resources_of(launched_kernels(dev, par).main), dev.cu_count);
    }

    // The error bound's MFMA chain per accumulator and the partial sums added after it.
    //
    // See docs/algorithms/details/direct/direct-flex-wgrad-split.md, "Partials".
    ReductionShape get_reduction_shape(const Device& /*dev*/, const ConvParams& par) const override
    {
        const Split split  = config_split(par, cfg_);
        const LayerArgs a  = layer_args(par, split, cfg_);
        const size_t steps = static_cast<size_t>(divup(a.part_steps, a.pw));
        return {.instruction_k = cfg_.mfma32() ? STEP / 2 : STEP,
                .chain         = cfg_.mfma32() ? 2 * steps : steps,
                .partials      = static_cast<size_t>(split.parts() - 1)};
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::direct_flex_wgrad
