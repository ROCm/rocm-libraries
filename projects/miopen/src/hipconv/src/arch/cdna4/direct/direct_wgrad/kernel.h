#pragma once

// The direct_wgrad device kernel and its host-side validity, launch and cost.
//
// docs/algorithms/direct/direct-wgrad.md is the algorithm.

#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "epilogue.h"
#include "grid.h"
#include "lds_layout.h"
#include "main_loop.h"
#include "operand_loader.h"
#include "partials.h"
#include "packing.h"
#include "mfma_flops.h"
#include "input_type_dispatch.h"
#include "resident_waves.h"
#include "prologue.h"
#include "row_loader.h"
#include "row_schedule.h"
#include "workgroup_tiles.h"
#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "conv_kernel.h"
#include "direct_conv_kernel.h"
#include "hip_util.h"
#include "launch_params.h"
#include "layer_work.h"
#include "persistent_grid.h"
#include "types.h"
#include "hipconv/conv_params.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdlib>

namespace hipconv::cdna4::direct_wgrad
{
// The tensor shape, in a form the compiler cannot hoist out of the loop that reads it.
__device__ inline RowTensorPars volatile_pars(const RowTensorPars& pars)
{
    return {bunnies::pin_sgpr(pars.images),
            bunnies::pin_sgpr(pars.rows),
            bunnies::pin_sgpr(pars.cols),
            bunnies::pin_sgpr(pars.chans)};
}

// A copy of the grid whose decode cannot be hoisted out of the cell loop.
__device__ inline FlatGrid volatile_grid(const FlatGrid& g)
{
    FlatGrid out    = g;
    out.groups      = bunnies::pin_sgpr(g.groups);
    out.c_per_group = bunnies::pin_sgpr(g.c_per_group);
    out.k_per_group = bunnies::pin_sgpr(g.k_per_group);
    out.images      = bunnies::pin_sgpr(g.images);
    out.out_cols    = bunnies::pin_sgpr(g.out_cols);
    if(g.depth_taps != 1)
        out.depth_taps = bunnies::pin_sgpr(g.depth_taps);
    if(g.row_split)
    {
        out.rows          = bunnies::pin_sgpr(g.rows);
        out.row_seg_count = bunnies::pin_sgpr(g.row_seg_count);
    }
    return out;
}

// The four knobs the sweep steers the dispatch with, zero meaning unpinned.
//
// Each knob filters the candidates, so the four compose
// (scripts/cdna4/direct/direct_wgrad/README.md).
//
// One instance for the process, read on first use: is_valid_config asks for the knobs once per
// table entry, so reading the environment on each would put four getenv calls on the dispatch of
// every entry of every layer, to answer a question a launched process cannot change the answer to.
class Pins
{
public:
    static Pins& instance()
    {
        static Pins pins;
        return pins;
    }

    Pins(const Pins&)            = delete;
    Pins& operator=(const Pins&) = delete;

    int unfold_n() const { return unfold_n_; }

    // Whether this entry carries the channel block and group count pinned.
    bool match(const Config& cfg) const
    {
        return (block_c_ == 0 || cfg.block_c() == block_c_) &&
               (block_k_ == 0 || cfg.block_k() == block_k_) &&
               (waves_g_ == 0 || cfg.waves_g == waves_g_);
    }

    // Read the environment again, for a test that moves it under a running process.
    //
    // Not safe to race against a dispatch on another thread, which is why nothing outside a test
    // calls it.
    void reload() { read(); }

private:
    Pins() { read(); }

    void read()
    {
        block_c_  = knob("HIPCONV_WGRAD_BLOCK_C");
        block_k_  = knob("HIPCONV_WGRAD_BLOCK_K");
        waves_g_  = knob("HIPCONV_WGRAD_WAVES_G");
        unfold_n_ = knob("HIPCONV_WGRAD_UNFOLD_N");
    }

    // An integer pinned in the environment, or 0 for absent and unparseable alike.
    // Zero is never a valid setting for any of the knobs, so it doubles as "no override".
    static int knob(const char* name)
    {
        const char* value = std::getenv(name);
        return value ? std::atoi(value) : 0;
    }

    int block_c_  = 0;
    int block_k_  = 0;
    int waves_g_  = 0;
    int unfold_n_ = 0;
};

// Bytes one loader's window spans, per operand, at the given row count.
//
// A row count of zero asks for the whole image, which is what an untiled config addresses from
// one base.
struct WindowBytes
{
    int64_t s;
    int64_t delta;
};

// The window at `images` packed images.
//
// lead_rows: the kh - 1 halo rows that a row-segmented config's delta base sits above the image;
// see RowLoader.
//
// Counts all unfold_n image slots, past N included: RowLoader forms a slot's offset in a 32-bit
// int, and a slot past N reads zero only if that offset does not wrap into the window.
inline WindowBytes
window_bytes_at(const ConvParams& par, int64_t images, int s_rows, int delta_rows, int lead_rows)
{
    // The operands' own width, which is 4 for tf32: what has to fit 32 bits is the buffer
    // descriptor's window, and that is measured on the fp32 the loader fetches.
    const int64_t elem_bytes = static_cast<int64_t>(sizeof_data_type(par.input_type));
    const int64_t s_row      = int64_t{par.w} * par.groups * par.channels_per_group() * elem_bytes;
    const int64_t d_row      = int64_t{par.q} * par.groups * par.filters_per_group() * elem_bytes;
    const int64_t s_count    = s_rows > 0 ? s_rows : images * par.h;
    const int64_t d_count    = delta_rows > 0 ? delta_rows : images * par.p + lead_rows;
    return {s_count * s_row, d_count * d_row};
}

// How many images this layer should pack into a column block.
//
// Of the packings an entry may take, the one that runs the fewest padded output pixels, ties to
// the smaller.
//
// divup(n, u) * u images run where n exist, which outweighs the column padding on a small
// batch.
//
// HIPCONV_WGRAD_UNFOLD_N pins the answer when it names a packing the entry may take, and is
// ignored otherwise. Over the packings rather than the table: every untiled spread carries all of
// `packings`, every spread that takes_exchange carries all of exchanged_packings in its
// exchange_hw entries, and the column block's width follows the packing alone, so the table has
// nothing to add. An exchanged entry may take a multi-image packing from exchanged_packings only
// where its window fits 32 bits, counting the kh - 1 halo rows a row-segmented config adds,
// because exchanged entries have no tiled fallback.
inline int preferred_unfold_n(const ConvParams& par, bool exchanged = false)
{
    if(par.dims == 3)
        return 1;
    const auto fits = [&](int unfold_n) {
        if(!exchanged || unfold_n == 1)
            return true;
        constexpr int64_t int32_max = 0x7fffffff;
        const WindowBytes w         = window_bytes_at(par, unfold_n, 0, 0, par.kh - 1);
        return w.s <= int32_max && w.delta <= int32_max;
    };
    const auto choose = [&](const auto& candidates) {
        const int pinned = Pins::instance().unfold_n();
        for(const int unfold_n : candidates)
            if(unfold_n == pinned && fits(unfold_n))
                return pinned;

        int chosen     = 0;
        int64_t fewest = 0;
        for(const int unfold_n : candidates)
        {
            if(!fits(unfold_n))
                continue;
            // Strictly fewer, so a tie leaves the smaller packing in place.
            // The table lists the packings in increasing order.
            //
            // Rows are the same factor under every packing, so they cancel.
            const int64_t pixels = (int64_t{par.n} + unfold_n - 1) / unfold_n * unfold_n *
                                   packed_columns(par, unfold_n);
            if(chosen == 0 || pixels < fewest)
            {
                fewest = pixels;
                chosen = unfold_n;
            }
        }
        return chosen;
    };
    return exchanged ? choose(exchanged_packings) : choose(packings);
}

// Whether this entry may run this layer at all.
//
// Every entry with waves_g == 1 may: a block wider than the tensor pads, and the epilogue's bounds
// drop what the padding computed. A grouped entry reads waves_g whole groups as one contiguous
// run, so it admits no padding on either channel axis, and the group count has to divide or a
// short last block leaves waves writing past dW. The same tests keep it off a dense layer, where
// it would compute the block diagonal of a tile with no block structure.
inline bool serves(const ConvParams& par, const Config& cfg)
{
    if(cfg.waves_g == 1)
        return true;
    return par.groups % cfg.waves_g == 0 && par.channels_per_group() == cfg.group_c() &&
           par.filters_per_group() == cfg.group_k();
}

// Whether an exchange_hw entry runs this layer over its H/W-exchanged view: a 1×N filter.
inline bool exchanges(const ConvParams& par)
{
    return par.dims == 2 && par.kh == 1 && par.kw > 1;
}

// The N×1 layer over a 1×N layer's H/W-exchanged view.
//
// See docs/algorithms/details/direct/direct-wgrad-exchange-hw.md.
inline ConvParams exchanged(const ConvParams& par)
{
    ConvParams view = par;
    std::swap(view.h, view.w);
    std::swap(view.p, view.q);
    std::swap(view.kh, view.kw);
    std::swap(view.pad_h, view.pad_w);
    std::swap(view.stride_h, view.stride_w);
    std::swap(view.dilation_h, view.dilation_w);
    return view;
}

// Whether an N×1 layer one column wide, in and out, also runs on the exchange_hw entries.
//
// It is the exchanged view of its 1×N equivalent, so those entries run it as given. See
// docs/algorithms/details/direct/direct-wgrad-exchange-hw.md.
inline bool is_one_column(const ConvParams& par)
{
    return par.dims == 2 && par.kh > 1 && par.kw == 1 && par.w == 1 && par.q == 1;
}

// Whether the exchange_hw entries run this layer, in place of the N×1 entries.
//
// On a one-column N×1 layer they do only where they pack more images than the N×1 entries can,
// and where items_fit admits that packing. At a packing both take, the two kinds of entry compute
// the same gradient from the same addresses.
inline bool takes_exchanged_entries(const ConvParams& par)
{
    if(exchanges(par))
        return true;
    if(!is_one_column(par))
        return false;
    const int unfold_n = preferred_unfold_n(par, /*exchanged=*/true);
    return unfold_n > packings.back() && int64_t{par.n} + unfold_n - 1 <= INT32_MAX;
}

// The layer an entry computes, which is the exchanged view only for exchange_hw on a 1×N layer.
inline ConvParams layer_view(const ConvParams& par, const Config& cfg)
{
    return cfg.exchange_hw && exchanges(par) ? exchanged(par) : par;
}

// The fields of a config that must equal the layer's, and the dispatch key they hash to.
struct Key
{
    // The two tables are partitioned on the operand's type, since sizeof is 4 for fp32 as well
    // as tf32.
    bool tf32;
    bool exchange_hw;
    bool conv3d;
    // The filter of layer_view.
    int kh;
    int kw;
    int unfold_n;

    constexpr bool operator==(const Key&) const = default;
};

constexpr Key key_of(const Config& cfg)
{
    return {cfg.is_tf32(), cfg.exchange_hw, cfg.conv3d, cfg.kh, cfg.kw, cfg.unfold_n};
}

inline Key key_for(const ConvParams& par)
{
    const bool ex         = takes_exchanged_entries(par);
    const ConvParams view = exchanges(par) ? exchanged(par) : par;
    return {par.input_type == DataType::tf32,
            ex,
            par.dims == 3,
            view.kh,
            view.kw,
            preferred_unfold_n(view, ex)};
}

// What is_valid_config derives from the layer alone, shared by the configs of one ranking.
//
// A config of the layer's key has the key's exchange_hw, so layer_view gives every such config
// `view`, and preferred_unfold_n gives it the key's packing.
struct Layer
{
    explicit Layer(const ConvParams& p)
        : par(p)
        , key(key_for(p))
        , view(exchanges(p) ? exchanged(p) : p)
        , unexchanged_unfold_n(key.exchange_hw ? preferred_unfold_n(view) : key.unfold_n)
    {
    }

    const ConvParams& par;
    const Key key;
    const ConvParams view;
    // preferred_unfold_n(view), which a tiled config's addressing reads.
    const int unexchanged_unfold_n;
};

// Whether this entry's data type, filter, packing and group shape fit the layer, whose key is
// `key`, before the pins narrow the candidates.
inline bool fits_the_layer(const ConvParams& par, const Config& cfg, const Key& key)
{
    return key_of(cfg) == key && serves(layer_view(par, cfg), cfg);
}

// Whether the pins name a candidate of this layer at all.
//
// When they name none, every caller below ignores them and proceeds as if none were set, so a
// mistyped knob does not look like a missing kernel.
inline bool the_pins_name_a_candidate(const ConvParams& par, const Key& key)
{
    for(const Config& c : configs)
        if(fits_the_layer(par, c, key) && Pins::instance().match(c))
            return true;
    return false;
}

// Whether the images one loader spans at packing `unfold_n` fit in 32 bits.
inline bool window_fits_at(const ConvParams& par, int unfold_n, int lead_rows)
{
    constexpr int64_t int32_max = 0x7fffffff;
    const WindowBytes w         = window_bytes_at(par, unfold_n, 0, 0, lead_rows);
    return w.s <= int32_max && w.delta <= int32_max;
}

// Whether the images one loader spans fit in 32 bits, which is what an untiled config needs.
inline bool window_fits_a_buffer(const ConvParams& par, int lead_rows = 0, bool exchanged = false)
{
    return window_fits_at(par, preferred_unfold_n(par, exchanged), lead_rows);
}

// Whether one tile fits instead, for a shape whose whole image does not; `unfold_n` is
// preferred_unfold_n(par).
//
// Rejects every shape window_fits_a_buffer accepts, and every shape whose preferred_unfold_n is
// above 1, so a shape whose window at that packing exceeds 2 GiB fits neither. A tiled config runs
// at unfold_n 1, which is what keeps the packed-image term, and the int it would overflow, out of
// the address; see RowLoader.
inline bool tile_fits_a_buffer(const ConvParams& par, const Config& cfg, int unfold_n)
{
    constexpr int64_t int32_max = 0x7fffffff;
    if(window_fits_at(par, unfold_n, 0))
        return false;
    if(unfold_n != 1)
        return false;
    const WindowBytes w = window_bytes_at(par,
                                          unfold_n,
                                          cfg.rows_per_tile + cfg.prefetch_rows,
                                          cfg.rows_per_tile + par.pad_h + cfg.prefetch_rows,
                                          0);
    return w.s <= int32_max && w.delta <= int32_max;
}

// Whether this entry, of the layer's key, can address the layer at all, tiled or not.
inline bool addressing_fits(const Layer& layer, const Config& cfg)
{
    if(cfg.rows_per_tile > 0)
        return tile_fits_a_buffer(layer.view, cfg, layer.unexchanged_unfold_n);
    return window_fits_at(layer.view, layer.key.unfold_n, cfg.row_segments ? cfg.kh - 1 : 0);
}

// One workgroup per CU, so the grid shape does not encode the problem dimensions.
inline LaunchParams get_launch_params(const Config& cfg)
{
    LaunchParams launch;
    launch.grid                 = dim3(persistent::PERSISTENT_GRID_SIZE, 1, 1);
    launch.block_size           = dim3(cfg.threads(), 1, 1);
    launch.dynamic_shared_bytes = 0;
    return launch;
}

// Builds on the host the FlatGrid that the kernel builds at launch.
//
// The width comes from get_launch_params, so a change to the launch width reaches
// writes_fit_the_split and the tolerance too.
inline FlatGrid flat_grid(const ConvParams& par, const Config& cfg)
{
    return flat_grid(par, cfg, static_cast<int>(get_launch_params(cfg).grid.x));
}

// Whether this entry's write suits the layer's partition.
//
// A no_splits entry stores, which is correct only where each dW element has one writer. Its
// split twin, which stores partials for a reduction, is correct everywhere, and is turned away
// where nothing splits because the direct store is faster. So a layer ranks one twin of each pair.
// Like `serves`, a rule rather than a preference, and kernel_test applies it too.
inline bool writes_fit_the_split(const FlatGrid& grid, const Config& cfg)
{
    return cfg.no_splits == !grid.reduces();
}

inline bool writes_fit_the_split(const ConvParams& par, const Config& cfg)
{
    return writes_fit_the_split(flat_grid(par, cfg), cfg);
}

// Whether this entry's rows suit the layer's partition.
//
// A row-segmented config runs the layers whose column blocks leave waves_q partitions without an
// item, and its unsegmented config runs the rest. Like writes_fit_the_split, a hard constraint, so
// only one config of each pair reaches a layer's ranking.
//
// The row-segmented config's delta window also spans the kh - 1 halo rows above the image, so a
// layer whose window fits 32 bits only without them keeps the unsegmented config.
inline bool rows_fit_the_split(const Layer& layer, const FlatGrid& grid, const Config& cfg)
{
    if(!cfg.row_segments && !has_row_segmented_config(cfg))
        return true;
    const int segs       = grid.row_split ? grid.row_seg_count : grid.wanted_row_segs();
    const bool segmented = segs > 1 && window_fits_at(layer.view, layer.key.unfold_n, cfg.kh - 1);
    return cfg.row_segments == segmented;
}

// Workspace bytes: a split entry's partial gradients, which reduce_partials_cdna4 sums into dW.
//
// Sized at the persistent grid's width, which bounds the partials of any narrower launch.
inline size_t get_workspace_size(const ConvParams& par, const Config& cfg)
{
    if(cfg.no_splits)
        return 0;
    const FlatGrid grid = flat_grid(par, cfg);
    return partial_bytes(partial_layout(grid, cfg.kh, cfg.kw)) * partial_count(grid);
}

// The passes launch_impl runs on `par`, the layer view, and the work of each.
//
// `resources` are the conv kernel's compiled registers and LDS.
inline LaunchCost launch_cost(const ConvParams& par,
                              const Config& cfg,
                              const KernelResources* resources,
                              int cu_count)
{
    const LaunchParams lp = get_launch_params(cfg);
    const FlatGrid grid   = flat_grid(par, cfg, static_cast<int>(lp.grid.x));

    const double groups = static_cast<double>(grid.group_blocks()) * grid.groups_per_block;
    // A conv3d runs Kd conv2d slices over the N × E planes of dY; see
    // docs/algorithms/details/direct/direct-wgrad-conv3d.md.
    const DepthPars depth = depth_pars(par);
    const double taps     = depth.taps;
    const double planes   = static_cast<double>(par.n) * depth.out_depth;
    const double live_slices =
        live_pairs(par.d, par.e, par.kd, par.pad_d, par.stride_d, par.dilation_d);
    const double dw_elems =
        taps * par.kh * par.kw * par.groups * par.channels_per_group() * par.filters_per_group();
    const double dw_bytes = dw_elems * (cfg.is_tf32() ? 4 : sizeof_data_type(par.weight_grad_type));


    PassCost conv = conv_pass(lp, resources, cu_count);
    conv.tasks    = static_cast<std::uint64_t>(grid.cells());
    // The main loop runs one iteration per input row of each row segment
    // (RowSchedule::iterations), including iterations whose delta rows are padding.
    const double images =
        static_cast<double>(divup(par.n * depth.out_depth, cfg.unfold_n)) * cfg.unfold_n;
    const double run_rows = static_cast<double>(grid.row_segs()) * grid.seg_rows();
    conv.matrix_flops = mfmas_per_product(cfg.is_tf32()) * 2.0 * taps * par.kh * par.kw * images *
                        run_rows * packed_columns(par, cfg) * groups *
                        (grid.c_blocks() * grid.block_c) * (grid.k_blocks() * grid.block_k);
    // S and dY pixels the loads read.
    //
    // Loads of rows and columns off the image, padding slots and images past N get an
    // out-of-range offset and read nothing. Each S row loads once over the row segments, and each
    // segment loads its dY rows plus the kh - 1 dY rows above them. Stride and dilation are 1.
    const double s_cols = tiled_window_inputs(par.q, cfg.w_unfold(), par.kw, par.pad_w, par.w);
    double delta_rows   = 0;
    const int seg       = grid.seg_rows();
    for(int y0 = 0; y0 < grid.rows; y0 += seg)
    {
        const int lo = y0 + par.pad_h - (par.kh - 1);
        delta_rows += overlap(lo, std::min(grid.rows, y0 + seg) + par.pad_h - lo, par.p);
    }
    // A slice whose S plane is depth padding loads nothing from S.
    const double s_pixels     = static_cast<double>(par.n) * live_slices * par.h * s_cols;
    const double delta_pixels = planes * taps * delta_rows * par.q;

    // Bytes read per pixel of S and of dY.
    //
    // Every K block reads its C slice of S, and every C block its K slice of dY. A grouped tile
    // loads block_c (block_k) channels and uses only those of its waves_g groups.
    const auto loaded = [](const ChannelRun& r) {
        return r.window < r.total ? static_cast<double>(r.window) / r.kept : 1.0;
    };
    const ChannelRun s_run  = s_channel_run(par, cfg);
    const ChannelRun dy_run = dy_channel_run(par, cfg);
    double s_per_pixel      = cfg.elem_bytes * static_cast<double>(grid.k_blocks()) * s_run.total;
    double dy_per_pixel     = cfg.elem_bytes * static_cast<double>(grid.c_blocks()) * dy_run.total;
    if(par.groups > 1)
    {
        s_per_pixel *= loaded(s_run);
        dy_per_pixel *= loaded(dy_run);
    }
    conv.matrix_cycles = mfma_cycles(conv.matrix_flops, MFMA_16X16X32);
    conv.bytes_read    = s_per_pixel * s_pixels + dy_per_pixel * delta_pixels;

    LaunchCost cost;
    if(cfg.no_splits)
    {
        conv.bytes_written = dw_bytes;
        cost.add(conv);
        return cost;
    }

    const PartialLayout layout = partial_layout(grid, cfg.kh, cfg.kw);
    const int parts            = partial_count(grid);
    conv.bytes_written         = parts * static_cast<double>(partial_bytes(layout));
    cost.add(conv);
    cost.add(reduce_partials_cost(layout, parts, dw_bytes));
    return cost;
}

// Whether FlatGrid's int counts fit.
//
// The images are the N × E planes of delta. divup(images, unfold_n) adds up to unfold_n - 1 to
// them, and live_splits' divup by items_per_split adds up to items - 1 to the item count.
// tiles(), channel_tiles() × Kd, bounds cells(), which plan_cell_walk rounds up to a multiple of
// NUM_XCD. A row-segmented entry of 128 or more tiles takes up to waves_q segments, and FlatGrid
// multiplies tiles() by the segment count.
inline bool items_fit(const ConvParams& par, const Config& cfg)
{
    const int64_t images       = int64_t{par.n} * depth_pars(par).out_depth;
    const int64_t image_groups = (images + cfg.unfold_n - 1) / cfg.unfold_n;
    const int64_t col_blocks   = divup(par.q, cfg.w_unfold());
    const int64_t tiles        = (int64_t{par.groups} + cfg.waves_g - 1) / cfg.waves_g *
                          divup(par.channels_per_group(), cfg.group_c()) *
                          divup(par.filters_per_group(), cfg.group_k()) * depth_pars(par).taps;
    return images + cfg.unfold_n - 1 <= INT32_MAX && image_groups * col_blocks <= INT32_MAX / 2 &&
           tiles * (cfg.row_segments ? cfg.waves_q : 1) <= INT32_MAX / 2;
}

// Whether reduce_partials_cdna4's launch stays below the 2^32 work items HIP allows in grid x.
inline bool reduction_fits(const FlatGrid& grid, const Config& cfg)
{
    if(cfg.no_splits)
        return true;
    if(!grid.reduces())
        return true;
    const PartialLayout layout = partial_layout(grid, cfg.kh, cfg.kw);
    const int64_t blocks =
        int64_t{layout.groups} * layout.k16s * layout.positions * divup(layout.c16s, REDUCE_WAVES);
    const int groups = partial_count(grid) >= REDUCE_GROUPS_FROM_PARTS ? REDUCE_GROUPS : 1;
    return blocks * REDUCE_WAVES * groups * WAVE_SIZE <= int64_t{UINT32_MAX};
}

// Whether this entry may run this layer, which several entries of a layer may.
//
// Which of them the dispatcher prefers is the ranking's answer, not this one. A launch reaches
// this through ConvLaunch::make, which admits any entry the ranking offered.
inline bool is_valid_config(const Layer& layer, const Config& cfg)
{
    if(key_of(cfg) != layer.key || !serves(layer.view, cfg))
        return false;
    if(!addressing_fits(layer, cfg))
        return false;
    if(!items_fit(layer.view, cfg))
        return false;
    // After items_fit, which keeps the grid's counts within int.
    const FlatGrid grid = flat_grid(layer.view, cfg);
    if(!writes_fit_the_split(grid, cfg))
        return false;
    if(!rows_fit_the_split(layer, grid, cfg))
        return false;
    if(!reduction_fits(grid, cfg))
        return false;
    return Pins::instance().match(cfg) || !the_pins_name_a_candidate(layer.par, layer.key);
}

inline bool is_valid_config(const ConvParams& par, const Config& cfg)
{
    return is_valid_config(Layer(par), cfg);
}

// Each accumulator chains one mma per item of its split per row iteration; see
// docs/algorithms/details/direct/direct-wgrad-tolerance.md.
inline ReductionShape reduction_shape(const ConvParams& par, const Config& cfg)
{
    const FlatGrid grid = flat_grid(par, cfg);
    const RowSchedule sched{.kh            = cfg.kh,
                            .prefetch_rows = cfg.prefetch_rows,
                            .pad_h         = par.pad_h,
                            .s_rows        = grid.seg_rows(),
                            .row_buffers   = cfg.row_buffers()};
    return {.instruction_k = MFMA_K,
            .chain         = grid.chain(sched.iterations()),
            .partials      = grid.partials(cfg.waves_q)};
}

// Partials has each cell store its tile of its segment's partial gradient for
// reduce_partials_cdna4 to sum; wgrad then points at the partials.
template <Config cfg, DataType DT, typename dw_t, bool Partials = false>
__device__ void conv2d_direct_wgrad_impl(const ToType<DT>* __restrict__ in,
                                         const ToType<DT>* __restrict__ delta,
                                         dw_t* __restrict__ wgrad,
                                         int N,
                                         int groups,
                                         int c_per_group,
                                         int k_per_group,
                                         int hi,
                                         int wi,
                                         int ho,
                                         int wo,
                                         int py,
                                         int px,
                                         int row_segs,
                                         PackedDepth depth)
{
    const int thread = static_cast<int>(threadIdx.x);
    const int wave   = __builtin_amdgcn_readfirstlane(thread / WAVE_SIZE);
    const int lane   = thread % WAVE_SIZE;

    // Where this wave sits in the workgroup tile.
    //
    // slot.item and slot.load_wave already derive from the readfirstlane'd `wave`, and
    // readfirstlaning them again lands a v_readfirstlane the scheduler cannot move off the chain
    // the loads issue from.
    const WaveSlot slot = wave_slot(cfg, wave);
    const int c_base    = __builtin_amdgcn_readfirstlane(slot.c_base);
    const int k_base    = __builtin_amdgcn_readfirstlane(slot.k_base);

    // Subtracted from the uniform c_base rather than read out of the slot.
    // It inherits that uniformity instead of costing a second readfirstlane.
    const int c_local    = c_base - slot.group * cfg.group_c();
    const int wave_group = __builtin_amdgcn_readfirstlane(thread / ((cfg.waves() / 2) * WAVE_SIZE));

    // Both source tensors carry every group's channels.
    // dW's contiguous extent is one group's, so only the epilogue takes c_per_group.
    const int chans   = groups * c_per_group;
    const int filters = groups * k_per_group;

    // delta has an image per (n, e) plane and S one per (n, d) plane, and the spatial axis
    // iterates over delta's. See docs/algorithms/details/direct/direct-wgrad-conv3d.md.
    const int images = N * depth.out_depth();
    const RowTensorPars s_pars{
        .images = N * depth.in_depth(), .rows = hi, .cols = wi, .chans = chans};
    const RowTensorPars delta_pars{.images = images, .rows = ho, .cols = wo, .chans = filters};

    // The launch's own width rather than the persistent constant.
    // A launch narrower than the cell space still covers it, one cell per stride.
    const int workgroups = static_cast<int>(gridDim.x);
    FlatGrid grid =
        grid_shape(cfg, groups, c_per_group, k_per_group, images, hi, wo, workgroups, depth.taps());
    grid.row_seg_count = row_segs;

    // seg_rows() divides on the VALU; readfirstlane keeps the uniform result in an SGPR.
    int seg_rows = hi;
    if constexpr(cfg.row_segments)
        seg_rows = __builtin_amdgcn_readfirstlane(grid.seg_rows());

    const RowSchedule sched{.kh            = cfg.kh,
                            .prefetch_rows = cfg.prefetch_rows,
                            .pad_h         = py,
                            .s_rows        = seg_rows,
                            .row_buffers   = cfg.row_buffers(),
                            .rows_per_tile = cfg.rows_per_tile};

    const int col_blocks = grid.col_blocks();

    // The XCD grouping lives here and nowhere else.
    const CellWalk walk = plan_cell_walk(grid.cells(), workgroups, static_cast<int>(blockIdx.x));

    with_lds_rings<cfg, DT>([&](const SRing<cfg, DT>& s_ring,
                                const DeltaRing<cfg, DT>& delta_ring,
                                const DeltaScratch<cfg, DT>& scratch) {
        for(int cell = walk.begin; cell < walk.end; cell += walk.stride)
        {
            const FlatGrid cell_grid = volatile_grid(grid);

            // A short spatial axis leaves the last segments empty.
            // Skipping is workgroup-uniform, so no wave arrives at a barrier its partners skipped.
            const ItemRange seg = cell_grid.segment(cell);
            if(seg.empty())
                continue;

            const ChannelTile tile = cell_grid.tile(cell);
            const int s_chan0      = tile.group * c_per_group + tile.c_origin;

            // Decoded before the accumulators are live: each is a chain of VALU divisions.
            int seg_origin = 0;
            int part       = 0;
            if constexpr(cfg.row_segments)
            {
                seg_origin = __builtin_amdgcn_readfirstlane(cell_grid.row_seg(cell) * seg_rows);
                part       = __builtin_amdgcn_readfirstlane(cell_grid.partial_index(cell));
            }

            // The wave writes no further than the end of its own group; see WgradTensorPars.
            // The channel axis needs no such bound, both origins being measured inside the group.
            //
            // A conv2d config's positions are compile-time constants.
            constexpr int slice_positions = cfg.kh * cfg.kw;
            const int position0           = cfg.conv3d ? tile.tap_d * slice_positions : 0;
            const WgradTensorPars wgrad_pars{
                .filter_end = (tile.group + slot.group + 1) * k_per_group,
                .chans      = c_per_group,
                .positions  = cfg.conv3d ? cell_grid.depth_taps * slice_positions : slice_positions,
                .position0  = position0};

            DeltaRegRing<cfg, DT> delta_regs;

            // The rows in flight, on the tf32 path: fetched one iteration, split and written
            // the next. Empty on the 16-bit path, whose DMA writes LDS itself.
            RowStage<cfg, DT> stage;

            // Zeroed rather than folded into a three-operand mma.
            //
            // Folding needs the segment's first entry peeled, which instantiates the row loop
            // twice: 432 MFMA in the cell body against 216, and 160 bytes of scratch against 24.
            // See docs/algorithms/details/direct/direct-wgrad-main-loop-blocks.md.
            Accumulators<cfg> acc;
            for(int r = 0; r < cfg.kh; ++r)
                for(int s = 0; s < cfg.kw; ++s)
                    bunnies::zero_tile(acc.tile[r][s]);

            // Each wave walks its own entry of the round by incrementing.
            // That keeps the division out of the loop holding the accumulators.
            SpatialItem item = grid.item(seg.begin + slot.item);

            auto run_item = [&](bool valid) {
                // A delta plane whose S plane is depth padding runs on zeros, like an idle item.
                //
                // The loader steps packed images by the S image stride, which is correct for a
                // conv2d only, and preferred_unfold_n returns 1 for a conv3d. See
                // docs/algorithms/details/direct/direct-wgrad-conv3d.md.
                bool s_valid = valid;
                int s_image  = item.image;
                if constexpr(cfg.conv3d)
                {
                    // Unpacked per item from pinned words, so that no depth field stays live
                    // across the cell loop.
                    const PackedDepth dp{bunnies::pin_sgpr(depth.planes),
                                         bunnies::pin_sgpr(depth.steps)};
                    const int n     = __builtin_amdgcn_readfirstlane(item.image / dp.out_depth());
                    const int plane = __builtin_amdgcn_readfirstlane(
                        (item.image - n * dp.out_depth()) * dp.stride() +
                        tile.tap_d * dp.dilation() - dp.pad());
                    s_valid = valid && 0 <= plane && plane < dp.in_depth();
                    // An idle item's n can reach N, and N × D + plane can pass INT32_MAX.
                    s_image = s_valid ? n * dp.in_depth() + plane : 0;
                }

                // The S window starts pad_w columns left of the output tile.
                //
                // That lines the read at filter shift x up with source column q + x - pad_w. One
                // column origin serves every packed image.
                const SRowLoader<cfg, DT> s_loader(volatile_pars(s_pars),
                                                   in,
                                                   slot.item,
                                                   s_valid,
                                                   s_image,
                                                   item.col_block * cfg.w_unfold() - px,
                                                   s_chan0,
                                                   sched.tile_origin(0),
                                                   sched.s_tile_rows(),
                                                   seg_origin);
                const DeltaRowLoader<cfg, DT> delta_loader(volatile_pars(delta_pars),
                                                           delta,
                                                           slot.item,
                                                           valid,
                                                           item.image,
                                                           item.col_block * cfg.w_unfold(),
                                                           tile.k_origin,
                                                           sched.tile_origin(0),
                                                           sched.delta_tile_rows(),
                                                           seg_origin);
                // Built only for a row-segmented config: the compiler cannot drop volatile_pars's
                // volatile loads, so an unsegmented config would keep them unused.
                const auto halo_loader = [&] {
                    if constexpr(cfg.row_segments)
                        return DeltaRowLoader<cfg, DT>(volatile_pars(delta_pars),
                                                       delta,
                                                       slot.item,
                                                       valid,
                                                       item.image,
                                                       item.col_block * cfg.w_unfold(),
                                                       tile.k_origin,
                                                       sched.tile_origin(0),
                                                       sched.delta_tile_rows(),
                                                       seg_origin,
                                                       cfg.kh - 1);
                    else
                        return 0;
                }();

                run_prologue<cfg, DT>(wave_group,
                                      slot.load_wave,
                                      slot.item,
                                      sched,
                                      s_loader,
                                      delta_loader,
                                      halo_loader,
                                      s_ring,
                                      delta_ring,
                                      scratch,
                                      k_base,
                                      stage,
                                      delta_regs);

                run_main_loop<cfg, DT, /*FirstTouch=*/false>(wave_group,
                                                             slot.load_wave,
                                                             slot.item,
                                                             sched,
                                                             s_loader,
                                                             delta_loader,
                                                             s_ring,
                                                             delta_ring,
                                                             c_base,
                                                             k_base,
                                                             delta_regs,
                                                             stage,
                                                             acc);

                // On to this wave's entry of the next round.
                //
                // The step is waves_q, so the walk crosses at most that many column blocks and
                // the carry unrolls rather than dividing.
                item.col_block += cfg.waves_q;
                bunnies::static_unroll<cfg.waves_q>([&](auto) {
                    if(item.col_block >= col_blocks)
                    {
                        item.col_block -= col_blocks;
                        item.image += cfg.unfold_n;
                    }
                });
            };

            // A round is waves_q entries, one per wave of each channel slice.
            //
            // The waves a short last round leaves over run it with an idle loader: they issue
            // every load, hit every barrier, and add zeros, so the vmcnt waits and the barrier
            // counts stay uniform across the workgroup.
            for(int x = seg.begin; x < seg.end; x += cfg.waves_q)
                run_item(x + slot.item < seg.end);

            if constexpr(Partials)
            {
                // run_partial_epilogue takes K within the wave's group. It is derived from
                // k_origin, which the delta loads keep live, so tile.group need not stay live
                // through the loop.
                const int tile_group = tile.k_origin / k_per_group;
                const int k_in_group =
                    tile.k_origin % k_per_group + k_base - slot.group * cfg.group_k();
                run_partial_epilogue<cfg>(wave,
                                          slot.item,
                                          cfg.row_segments ? part : cell / cell_grid.tiles(),
                                          tile_group + slot.group,
                                          k_in_group / MFMA_N,
                                          (tile.c_origin + c_local) / MFMA_M,
                                          position0,
                                          partial_layout(cell_grid, cfg.kh, cfg.kw),
                                          wgrad,
                                          acc);
            }
            else
            {
                run_epilogue<cfg, dw_t>(wave,
                                        slot.item,
                                        lane,
                                        c_local,
                                        k_base,
                                        wgrad,
                                        wgrad_pars,
                                        tile.c_origin,
                                        tile.k_origin,
                                        acc);
            }
        }
    });
}

// The kernel's depth: its argument for a conv3d config, CONV2D_DEPTH otherwise.
//
// A conv2d kernel has an empty Depth pack and no depth parameter. An unused parameter would shift
// the hidden kernel arguments and change the conv2d kernels' code.
template <Config cfg, typename... Depth>
__device__ constexpr PackedDepth kernel_depth(Depth... depth)
{
    static_assert(sizeof...(Depth) == (cfg.conv3d ? 1 : 0));
    if constexpr(cfg.conv3d)
        return (depth, ...);
    else
        return CONV2D_DEPTH;
}

template <Config cfg, DataType DT, typename... Depth>
__global__ __launch_bounds__(cfg.threads(),
                             1) void conv2d_direct_wgrad_cdna4(const ToType<DT>* __restrict__ in,
                                                               const ToType<DT>* __restrict__ delta,
                                                               float* __restrict__ wgrad,
                                                               int N,
                                                               int groups,
                                                               int c_per_group,
                                                               int k_per_group,
                                                               int hi,
                                                               int wi,
                                                               int ho,
                                                               int wo,
                                                               int py,
                                                               int px,
                                                               int row_segs,
                                                               Depth... depth)
{
    conv2d_direct_wgrad_impl<cfg, DT, float>(in,
                                             delta,
                                             wgrad,
                                             N,
                                             groups,
                                             c_per_group,
                                             k_per_group,
                                             hi,
                                             wi,
                                             ho,
                                             wo,
                                             py,
                                             px,
                                             row_segs,
                                             kernel_depth<cfg>(depth...));
}

// A split entry's kernel: it stores per-segment partials, which reduce_partials_cdna4 sums into
// dW.
template <Config cfg, DataType DT, typename... Depth>
__global__
__launch_bounds__(cfg.threads(),
                  1) void conv2d_direct_wgrad_partials_cdna4(const ToType<DT>* __restrict__ in,
                                                             const ToType<DT>* __restrict__ delta,
                                                             float* __restrict__ partials,
                                                             int N,
                                                             int groups,
                                                             int c_per_group,
                                                             int k_per_group,
                                                             int hi,
                                                             int wi,
                                                             int ho,
                                                             int wo,
                                                             int py,
                                                             int px,
                                                             int row_segs,
                                                             Depth... depth)
{
    conv2d_direct_wgrad_impl<cfg, DT, float, /*Partials=*/true>(in,
                                                                delta,
                                                                partials,
                                                                N,
                                                                groups,
                                                                c_per_group,
                                                                k_per_group,
                                                                hi,
                                                                wi,
                                                                ho,
                                                                wo,
                                                                py,
                                                                px,
                                                                row_segs,
                                                                kernel_depth<cfg>(depth...));
}

// A no_splits entry's twin that stores dW in the operand type.
//
// Its own entry point rather than a parameter of the fp32 one, which keeps every fp32 kernel's
// symbol and code as they were.
template <Config cfg, DataType DT, typename... Depth>
__global__
__launch_bounds__(cfg.threads(),
                  1) void conv2d_direct_wgrad_narrow_dw_cdna4(const ToType<DT>* __restrict__ in,
                                                              const ToType<DT>* __restrict__ delta,
                                                              ToType<DT>* __restrict__ wgrad,
                                                              int N,
                                                              int groups,
                                                              int c_per_group,
                                                              int k_per_group,
                                                              int hi,
                                                              int wi,
                                                              int ho,
                                                              int wo,
                                                              int py,
                                                              int px,
                                                              int row_segs,
                                                              Depth... depth)
{
    conv2d_direct_wgrad_impl<cfg, DT, ToType<DT>>(in,
                                                  delta,
                                                  wgrad,
                                                  N,
                                                  groups,
                                                  c_per_group,
                                                  k_per_group,
                                                  hi,
                                                  wi,
                                                  ho,
                                                  wo,
                                                  py,
                                                  px,
                                                  row_segs,
                                                  kernel_depth<cfg>(depth...));
}

// Calls `f(kernel, dst, depth...)` on the kernel launch_impl<cfg> launches on `par` at `DT`.
//
// `depth` is the PackedDepth of a conv3d config and empty for a conv2d config. launch_impl and
// kernel_handles both choose through it, so the handle kernel_handles returns names the launched
// kernel.
template <Config cfg, DataType DT, class F, class... Depth>
void dispatch_main_kernel_with(const ConvParams& par, void* out, F&& f, Depth... depth)
{
    using dtype = ToType<DT>;
    if constexpr(!cfg.no_splits)
        f(conv2d_direct_wgrad_partials_cdna4<cfg, DT, Depth...>,
          static_cast<float*>(out),
          depth...);
    else if constexpr(!cfg.is_tf32())
    {
        if(par.weight_grad_type != DataType::fp32)
            f(conv2d_direct_wgrad_narrow_dw_cdna4<cfg, DT, Depth...>,
              static_cast<dtype*>(out),
              depth...);
        else
            f(conv2d_direct_wgrad_cdna4<cfg, DT, Depth...>, static_cast<float*>(out), depth...);
    }
    else
        f(conv2d_direct_wgrad_cdna4<cfg, DT, Depth...>, static_cast<float*>(out), depth...);
}

template <Config cfg, DataType DT, class F>
void dispatch_main_kernel(const ConvParams& par, void* out, F&& f)
{
    if constexpr(cfg.conv3d)
        dispatch_main_kernel_with<cfg, DT>(par, out, f, pack(depth_pars(par)));
    else
        dispatch_main_kernel_with<cfg, DT>(par, out, f);
}

// The launch's operands are not the tensors the LaunchFn signature names.
//
// `wei` carries the output gradient Delta (dY) and `out` the weight gradient dW, fp32 or the
// operand type. A no_splits entry stores every element of dW. A split entry stores per-segment
// partials in the workspace, and a reduction kernel sums them into dW.
template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device&,
                 const ConvParams& layer,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    const ConvParams par = layer_view(layer, cfg);

    // The kernel builds its grid at the launch's width, so this one must too.
    const FlatGrid grid = flat_grid(par, cfg, static_cast<int>(lp.grid.x));
    const int row_segs  = grid.row_segs();

    auto typed_launch = [&]<DataType DT>() {
        using dtype = ToType<DT>;

        auto conv = [&](auto kernel, auto* dst, auto... depth) {
            kernel<<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                static_cast<const dtype*>(in),
                static_cast<const dtype*>(wei),
                dst,
                par.n,
                par.groups,
                par.channels_per_group(),
                par.filters_per_group(),
                par.h,
                par.w,
                par.p,
                par.q,
                par.pad_h,
                par.pad_w,
                row_segs,
                depth...);
        };


        if constexpr(cfg.no_splits)
        {
            dispatch_main_kernel<cfg, DT>(par, out, conv);
        }
        else
        {
            if(workspace == nullptr)
                throw HipError(hipErrorInvalidValue,
                               "direct_wgrad's split partials need a workspace");

            const PartialLayout layout = partial_layout(grid, cfg.kh, cfg.kw);
            auto* partials             = static_cast<float*>(workspace);
            dispatch_main_kernel<cfg, DT>(par, partials, conv);

            auto reduce = [&]<typename dw_t>(dw_t* dst) {
                launch_reduce_partials(partials,
                                       dst,
                                       layout,
                                       partial_count(grid),
                                       par.filters_per_group(),
                                       par.channels_per_group(),
                                       stream);
            };
            if constexpr(!cfg.is_tf32())
            {
                if(par.weight_grad_type != DataType::fp32)
                {
                    reduce(static_cast<dtype*>(out));
                    return;
                }
            }
            reduce(static_cast<float*>(out));
        }
    };
    if constexpr(cfg.is_tf32())
        typed_launch.template operator()<DataType::tf32>();
    else
        dispatch_half_type(par.input_type, typed_launch);
}

// The conv kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, [[maybe_unused]] const ConvParams& par)
{
    KernelHandles handles;
    auto select = [&]<DataType DT>() {
        dispatch_main_kernel<cfg, DT>(par, nullptr, [&](auto kernel, auto*, auto...) {
            handles.main = kernel_handle(kernel);
        });
    };
    if constexpr(cfg.is_tf32())
        select.template operator()<DataType::tf32>();
    else
        dispatch_half_type(par.input_type, select);
    return handles;
}

class DirectWgrad_ConvKernel : public DirectConvKernel
{
public:
    constexpr DirectWgrad_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "direct_wgrad";

    std::string_view name() const override { return FAMILY; }

    // A conv3d runs as Kd conv2d slices; see docs/algorithms/details/direct/direct-wgrad-conv3d.md.
    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // Does not chain to DirectConvKernel::is_applicable.
    // That base serves the fprop/dgrad families and rejects Wgrad outright.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        const bool ok_16bit =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.weight_type == par.input_type && par.output_grad_type() == par.input_type;
        const bool ok_tf32 = par.input_type == DataType::tf32 &&
                             par.weight_type == DataType::tf32 &&
                             par.output_grad_type() == DataType::fp32;
        if(!ok_16bit && !ok_tf32)
            return false;
        if(par.weight_grad_type != DataType::fp32 &&
           !(ok_16bit && par.weight_grad_type == par.input_type))
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.direction != Direction::Wgrad)
            return false;
        // The global reader requires a 4-byte multiple on the last dimension.
        // At 16 bits per element that makes both channel counts even; a 4-byte element meets it
        // whatever the count.
        if(sizeof_data_type(par.input_type) == 2 &&
           (par.channels_per_group() % 2 != 0 || par.filters_per_group() % 2 != 0))
            return false;
        if(par.stride_h != 1 || par.stride_w != 1)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        // The kernel takes N × D and N × E planes as int image counts.
        const DepthPars depth = depth_pars(par);
        if(!packs(depth) || int64_t{par.n} * maximum(depth.in_depth, depth.out_depth) > INT32_MAX)
            return false;
        // The epilogue computes the dW stride between filters, Kd × Kh × Kw × C/g, as an int.
        if(int64_t{depth.taps} * par.kh * par.kw * par.channels_per_group() > INT32_MAX)
            return false;
        // Whether the layer can be addressed is per-entry, like the filter shape: a baseline
        // entry spans the image from one base and a tiled one spans a tile. See
        // addressing_fits.
        return true;
    }

    bool is_valid_config(const Device& /*dev*/, const ConvParams& par) const override
    {
        return direct_wgrad::is_valid_config(par, cfg_);
    }

    void append_valid_configs(const Device& /*dev*/,
                              const ConvParams& par,
                              std::span<ConvKernel* const> candidates,
                              std::vector<ScoredKernel>& valid) const override
    {
        const Layer layer(par);
        for(ConvKernel* kernel : candidates)
            if(direct_wgrad::is_valid_config(
                   layer, static_cast<const DirectWgrad_ConvKernel&>(*kernel).cfg_))
                valid.push_back({kernel, PREDICTED_TIME_UNAVAILABLE});
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return direct_wgrad::launch_cost(layer_view(par, cfg_),
                                         cfg_,
                                         resources_of(launched_kernels(dev, par).main),
                                         dev.cu_count);
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams&) const override
    {
        return direct_wgrad::get_launch_params(cfg_);
    }

    size_t get_workspace_size(const Device& /*dev*/, const ConvParams& par) const override
    {
        return direct_wgrad::get_workspace_size(layer_view(par, cfg_), cfg_);
    }

    ReductionShape get_reduction_shape(const Device& /*dev*/, const ConvParams& par) const override
    {
        return direct_wgrad::reduction_shape(layer_view(par, cfg_), cfg_);
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::direct_wgrad
