#pragma once

// direct_l1: a CDNA4 direct conv2d kernel that stages weights through L1 cache.
//
// The double-buffered input tile alone (~153 KiB) nearly fills the 160 KiB LDS,
// so weights load from L1 into registers rather than LDS; repeated loads across
// waves hit L1 (the "l1"), a second staging tier beyond what LDS holds. A separate
// launch formats the weights into MFMA tile order.
//
// The device kernel and its host helpers live here, included by the autoshard,
// so the configs[] table builds in parallel. Everything is template/inline.

#include "balanced_l2_grid.h"
#include "bunnies_cdna4.hpp"
#include "round_invariant_context.h"
#include "split_partials.h"
#include "split_plan.h"
#include "config.h"
#include "config_table.h"
#include "config_desc.h"
#include "input_loader.h"
#include "input_loader_lds.h"
#include "output_writer.h"
#include "weights_loader.h"
#include "wave_compute_index.h"
#include "magic_division.h"
#include "transpose_weights.h"
#include "matrix_layout.h"
#include "persistent_grid.h"
#include "swizzle.h"
#include "detail.h"
#include "types.h"
#include "grouped/mfma_dispatch.h"
#include "mathutil.h"
#include "launch_params.h"
#include "mfma_flops.h"
#include "input_type_dispatch.h"
#include "resident_waves.h"
#include "conv_kernel.h"
#include "direct_conv_kernel.h"
#include "direction_view.h"
#include "layer_work.h"
#include "transpose_lds_layout.h"
#include "memory.h"
#include "packed_ops.h"
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>


namespace hipconv::cdna4::direct_l1
{

// LDS_BYTES_PER_CU in config.h repeats arch_cdna4::lds_bytes: host-only code includes config.h and
// cannot include bunnies_cdna4.hpp.
static_assert(LDS_BYTES_PER_CU == bunnies::arch_cdna4::lds_bytes);
// Maximum filter height, width, and depth supported.
constexpr int MAX_KH = 5;
constexpr int MAX_KW = 5;
constexpr int MAX_KD = 3;

// Whether a * b fits an int, which the folded batch counts are written to.
inline bool product_fits_int(int a, int b)
{
    const int64_t product = static_cast<int64_t>(a) * b;
    return product <= static_cast<int64_t>(INT32_MAX);
}

// Output width at or below which a batch-unfold tile packs the columns.
constexpr int max_unfold_width = 8;

// Bytes of zero padding the formatted weights may add; padding smaller than the weights passes at
// any size.
constexpr int64_t max_padding_bytes = int64_t{16} << 30;

// Whether a 16-bit conv2d filter has a batch-unfold tile: every square one 2x2..5x5.
inline bool filter_has_unfold(const Config& cfg)
{
    return cfg.kd == 1 && cfg.kw == cfg.kh && cfg.kh >= 2 && cfg.kh <= 5;
}

inline bool split_active(const Config& cfg, const ConvParams& par);
inline int64_t grid_items(const Config& cfg, const ConvParams& par);
inline DepthGeometry depth_geometry(const Config& cfg, const ConvParams& par);
inline bool is_valid_config(const ConvParams& par, const Config& cfg);
inline bool fits_the_view(const ConvParams& par, const Config& cfg);
inline size_t custom_weights_tensor_size(const Config& cfg, const ConvParams& par);

// Whether a 1×kw layer folds into a kw×1 layer over an N·H × W × 1 × C input.
//
// With kh = 1, pad_h = 0 and stride_h = 1, output row p reads input row p alone, so NHWC
// [N, H, W, C] is the same memory as [N·H, W, 1, C]. See
// docs/algorithms/details/direct/direct-l1-fold.md.
//
// get_block_counts computes divup(N·H, unfold_n) in int arithmetic, so N·H plus the largest
// unfold_n has to fit an int too.
inline bool folds(const ConvParams& par)
{
    // is_valid_config calls this once per table entry, so the table is scanned at compile time.
    constexpr int max_unfold_n = [] {
        int m = 1;
        for(const Config& c : configs)
            m = std::max(m, c.unfold_n);
        return m;
    }();
    return par.dims == 2 && par.kh == 1 && par.kw > 1 && par.pad_h == 0 && par.stride_h == 1 &&
           static_cast<int64_t>(par.n) * par.h + max_unfold_n <= static_cast<int64_t>(INT32_MAX);
}

// The kw×1 layer over an N·H × W × 1 × C input equivalent to a folding 1×kw layer.
inline ConvParams folded(const ConvParams& par)
{
    ConvParams view = par;
    view.n          = par.n * par.h;
    view.h          = par.w;
    view.w          = 1;
    view.kh         = par.kw;
    view.kw         = 1;
    view.pad_h      = par.pad_w;
    view.pad_w      = 0;
    view.stride_h   = par.stride_w;
    view.stride_w   = 1;
    view.dilation_h = par.dilation_w;
    view.dilation_w = 1;
    view.compute_output_size();
    return view;
}

// Whether cfg is a width-1 tile, which runs folded layers.
constexpr bool runs_folded(const Config& cfg)
{
    return cfg.unfold_n > 1 && !cfg.unfold_chunks && cfg.w_unfold() == 1;
}

// The layer cfg computes: the fold of a folding 1×kw layer on a width-1 tile, the layer otherwise.
inline ConvParams layer_view(const ConvParams& par, const Config& cfg)
{
    return folds(par) && runs_folded(cfg) ? folded(par) : par;
}

// The fields of a config that must equal the layer's, and the dispatch key they hash to.
struct Key
{
    Direction direction;
    int kh;
    int kw;
    // A config's tile is sized for one element width, so the widths must agree. This alone
    // partitions the tf32 configs from the 16-bit ones.
    int elem_bytes;
    int kd;
    // A folding layer gets only width-1 tiles, checked on its fold; any other layer gets none.
    bool folded;

    constexpr bool operator==(const Key&) const = default;
};

constexpr Key key_of(const Config& cfg)
{
    return {cfg.direction, cfg.kh, cfg.kw, cfg.elem_bytes, cfg.kd, runs_folded(cfg)};
}

// The key of `view`, the layer a config computes; `folded` is whether that config runs folded.
inline Key view_key(const ConvParams& view, bool folded)
{
    return {view.direction,
            view.kh,
            view.kw,
            static_cast<int>(sizeof_data_type(view.input_type)),
            view.kd,
            folded};
}

// The layer the configs of key_for(par) compute (the fold, for a folding layer), and that key.
struct KeyedView
{
    ConvParams view;
    Key key;
};

inline KeyedView keyed_view(const ConvParams& par)
{
    const bool f          = folds(par);
    const ConvParams view = f ? folded(par) : par;
    return {view, view_key(view, f)};
}

inline Key key_for(const ConvParams& par)
{
    return keyed_view(par).key;
}

// Whether cfg supports this problem.
//
// Applies the hard constraints -- dimensionality, filter, depth geometry, channel
// counts, K-partition topology, buffer window and split plan.
inline bool is_valid_config(const ConvParams& par, const Config& cfg)
{
    const KeyedView kv = keyed_view(par);
    return key_of(cfg) == kv.key && fits_the_view(kv.view, cfg);
}

// is_valid_config's checks other than the key, on the layer cfg computes (the fold, for a width-1
// tile). Callers compare the key first.
inline bool fits_the_view(const ConvParams& par, const Config& cfg)
{
    const bool is_tf32 = (cfg.elem_bytes == 4);

    // Dimensionality, not just the filter depth.
    //
    // A conv3d can reach here with kd == 1: the batch fold also needs pad_d == 0,
    // unit depth stride and unit depth dilation (conv_params.cpp), so a layer like
    // n1_h8_w8_d4_c64_k64_kh3_kw3_kd1 (pad_d defaults to 1) comes back from
    // unfolded() as dims == 3. Matching on kd alone would hand it to a 2D tile,
    // which would ignore depth and write the wrong output extent.
    if(par.dims != (cfg.kd > 1 ? 3 : 2))
    {
        return false;
    }

    if(cfg.kd > 1)
    {
        // The geometry the kernel runs: dgrad's is the transposed problem over dy.
        const DepthGeometry g = depth_geometry(cfg, par);

        // Dgrad's padding is (kd - 1) * dilation_d - pad_d, which a forward padding past
        // the filter's reach makes negative.
        if(g.pad_d < 0)
        {
            return false;
        }

        // Every output plane must have at least one in-bounds depth tap.
        //
        // The tap loop runs the in-bounds range [tap_lo, tap_hi) and has no empty
        // case. Two conditions together make that range non-empty for every plane:
        // the taps must straddle the image, and they must be spaced closely enough
        // to land in it. A dilation wider than the whole input depth can step over
        // the image entirely -- kd 5, d 2, pad_d 8, dilation_d 3 puts plane 2's
        // taps at -4, -1, 2, 5, 8, none of them inside [0, 2). See
        // docs/algorithms/direct/direct-3d.md.
        if(g.pad_d > g.dilation_d * (par.kd - 1))
        {
            return false;
        }
        if(g.dilation_d > g.D)
        {
            return false;
        }

        // Depth folds into the batch axis, and both folded counts are ints.
        if(!product_fits_int(par.n, g.D) || !product_fits_int(par.n, g.E))
        {
            return false;
        }
    }

    // An unfold tile packs unfold_n images along its columns and cannot address
    // an image wider than one of those slots.
    const bool is_dgrad_dir = (cfg.direction == Direction::Dgrad);
    const int out_w         = is_dgrad_dir ? par.w : par.q;
    if(cfg.unfold_n > 1 && !cfg.unfold_chunks && out_w > cfg.w_unfold())
    {
        return false;
    }

    // slot_chunk needs two or more chunks per row.
    if(cfg.unfold_chunks && out_w <= cfg.w_unfold())
    {
        return false;
    }

    // A small reduction (<= 64) at out_w <= 8 is intentionally unsupported.
    //
    // Only single_c tiles take it, and no square filter has a single_c unfold tile, so the
    // standard one would compute 32 columns for each 8; no measurement places it against another
    // family, so such shapes get no config (a clean dispatch failure).
    if(cfg.elem_bytes == 2 && cfg.single_c && filter_has_unfold(cfg) && out_w <= max_unfold_width)
    {
        return false;
    }

    // Per-group reduction/output channel counts (direction-mapped).
    //
    // Each group is an independent conv whose counts drive the peel structure,
    // k-divisibility, and the blocks_k bound.
    const bool is_dgrad      = (cfg.direction == Direction::Dgrad);
    const int reduction_chan = is_dgrad ? par.filters_per_group() : par.channels_per_group();
    const int output_chan    = is_dgrad ? par.channels_per_group() : par.filters_per_group();

    // Reduction channels must be even at 2 bytes.
    //
    // The per-pixel base is 2*count bytes and CDNA4 dwordx4 loads are Dword-aligned.
    // (A non-multiple of 8 over-reads harmlessly into zero-filled weights.) tf32's
    // 4-byte element is Dword-aligned at every count.
    if(!is_tf32 && (reduction_chan % 2 != 0))
    {
        return false;
    }

    // The weights formatter does not support an odd number of input channels at 2 bytes.
    //
    // It loads over the conv C axis at dword (2-fp16) granularity, so an odd C puts the
    // last channel in a dword straddling the buffer's num_records, which the bounds
    // check drops whole (zeroing it). A tf32 dword is one channel, so nothing straddles.
    // Fprop's C is the reduction (even above); dgrad reduces over K, leaving C
    // otherwise unchecked.
    if(!is_tf32 && (par.channels_per_group() % 2 != 0))
    {
        return false;
    }

    // Reduction iteration count must match the config's peel structure.
    //
    // single_c needs exactly one C(64) iteration, otherwise at least two so the
    // first/middle/last peel has room to run.
    if(cfg.single_c)
    {
        if(divup(reduction_chan, 64) != 1)
        {
            return false;
        }
    }
    else
    {
        if(divup(reduction_chan, 64) < 2)
        {
            return false;
        }
    }

    // A k_divisible tile writes without a per-channel guard, so it needs an exact
    // multiple of block_k.
    if(cfg.k_divisible && output_chan % cfg.block_k() != 0)
    {
        return false;
    }

    // The K-partition must fit the topology, not the raw block count.
    //
    // per_xcd_blocks is the innermost decode axis (<= 32 CUs) and slices span kparts
    // XCDs (<= 8); plan_k_partition folds larger blocks_k across the grid. Mirrors
    // get_k_partition.
    const int blocks_k  = divup(output_chan, cfg.block_k());
    const KPartition kp = plan_k_partition(blocks_k,
                                           persistent::NUM_XCD,
                                           /*target_per_xcd=*/maximum(1, 512 / cfg.block_k()),
                                           /*pad_threshold=*/cfg.k_divisible ? blocks_k : 7);
    if(kp.per_xcd_blocks > persistent::NUM_CU_PER_XCD || kp.kparts > persistent::NUM_XCD)
    {
        return false;
    }

    // Offsets into one group's formatted weights are ints counting 2-byte units
    // (transpose_weights_kernel, WeightsLoader).
    const int64_t formatted_weights_per_group =
        static_cast<int64_t>(kp.kparts) * kp.per_xcd_blocks * cfg.block_k() *
        direct_transpose_weights::make_divisible(reduction_chan,
                                                 direct_transpose_weights::C_divisor) *
        cfg.kd * par.kh * par.kw * (cfg.elem_bytes / 2);
    if(formatted_weights_per_group > INT32_MAX)
    {
        return false;
    }

    // Each group pads to the tile's K and C(64): few channels per group multiply the weights' size.
    const int64_t weight_bytes = static_cast<int64_t>(par.groups) * output_chan * reduction_chan *
                                 cfg.kd * par.kh * par.kw * cfg.elem_bytes;
    const int64_t padding_bytes =
        static_cast<int64_t>(custom_weights_tensor_size(cfg, par)) - weight_bytes;
    if(padding_bytes > max_padding_bytes && padding_bytes > weight_bytes)
    {
        return false;
    }

    // Buffer-window size gate: partitions large-tensor from baseline configs.
    //
    // Buffer offsets and NUM_RECORDS are 32-bit. A baseline config folds only the
    // tile's image origin into the 64-bit base, so its 32-bit window is one whole
    // image (unfold_n images) and it supports only shapes whose per-image span fits
    // int32. A large_tensor config additionally folds the tile's row origin, shrinking
    // the window to the tile's rows, so it supports shapes whose per-image span does NOT
    // fit but whose per-row span does. The two predicates are complementary, so exactly
    // one family claims each shape (a shape too large for even the row window gets
    // neither, a clean dispatch failure).
    //
    // Both tensors are bounded against the same limit, so which is read vs written
    // (swapped for dgrad) does not matter: (h, w, c) is one tensor, (p, q, k) the
    // other. The row window uses block_size_h rows (block_p + kh - 1) for both; the
    // writer only spans block_p, so bounding it at block_size_h too is conservative by
    // kh-1 rows, which lets the check stay direction-agnostic.
    constexpr size_t max_span = INT32_MAX;
    const size_t in_elem      = sizeof_data_type(par.input_type);
    const size_t out_elem     = sizeof_data_type(par.output_type);
    const size_t hwc_row      = static_cast<size_t>(par.w) * par.c * in_elem;
    const size_t pqk_row      = static_cast<size_t>(par.q) * par.k * out_elem;

    // A chunk group spans at most two images.
    const size_t imgs = cfg.unfold_chunks ? 2 : cfg.unfold_n;
    const size_t rows = static_cast<size_t>(cfg.block_p() + cfg.kh - 1);

    const bool img_fits =
        (imgs * par.h * hwc_row <= max_span) && (imgs * par.p * pqk_row <= max_span);
    if(cfg.large_tensor)
    {
        // Accept only what baseline cannot (per-image overflow), and only if the row
        // window fits so the row-fold addressing is valid.
        if(img_fits)
        {
            return false;
        }
        if(rows * hwc_row > max_span || rows * pqk_row > max_span)
        {
            return false;
        }
    }
    else if(!img_fits)
    {
        return false;
    }

    // get_block_counts rounds N × chunks / unfold_n up in int, adding unfold_n - 1.
    const int64_t chunks = cfg.unfold_chunks ? divup(out_w, cfg.w_unfold()) : 1;
    if(par.n * chunks + cfg.unfold_n - 1 > INT32_MAX)
    {
        return false;
    }

    // A split of one is the unsplit tile plus a round trip through fp32 partials of the
    // whole output.
    if(cfg.split_k && !split_active(cfg, par))
    {
        return false;
    }

    // The grid decode's ceiling divisions and last round exceed the item count by less than one
    // item per CU.
    if(grid_items(cfg, par) > INT32_MAX - persistent::NUM_XCD * persistent::NUM_CU_PER_XCD)
    {
        return false;
    }

    return true;
}

// Bytes needed to hold the transposed weights in DirectL1 layout.
//
// K_padded x C_padded x Kd x Kh x Kw per group (K rounded to block_k, C to 64),
// packed contiguously across groups. Computed at runtime since Kwg is not
// compile-time here.
inline size_t custom_weights_tensor_size(const Config& cfg, const ConvParams& par)
{
    // Bytes per logical weight: one 2-byte element, or tf32's two bf16 planes.
    const int elem_size = cfg.elem_bytes;
    // Per-group, direction-mapped counts (dgrad swaps output/reduction).
    const bool is_dgrad      = (cfg.direction == hipconv::Direction::Dgrad);
    const int output_chan    = is_dgrad ? par.channels_per_group() : par.filters_per_group();
    const int reduction_chan = is_dgrad ? par.filters_per_group() : par.channels_per_group();
    // K rounds to the PADDED block count: K-partition padding adds pure-pad blocks
    // whose zero weights must exist in the buffer for the loader to read in-bounds.
    const int blocks_k  = divup(output_chan, cfg.block_k());
    const KPartition kp = plan_k_partition(blocks_k,
                                           persistent::NUM_XCD,
                                           /*target_per_xcd=*/maximum(1, 512 / cfg.block_k()),
                                           /*pad_threshold=*/cfg.k_divisible ? blocks_k : 7);
    const int K_padded  = kp.kparts * kp.per_xcd_blocks * cfg.block_k();
    const int C_padded  = direct_transpose_weights::make_divisible(
        reduction_chan, direct_transpose_weights::C_divisor);
    return static_cast<size_t>(par.groups) * K_padded * C_padded * cfg.kd * par.kh * par.kw *
           elem_size;
}

// Byte offset of a split-K launch's fp32 partials: past the formatted weights, 256-B aligned.
inline size_t split_partials_offset(const Config& cfg, const ConvParams& par)
{
    return make_divisible(custom_weights_tensor_size(cfg, par), size_t{256});
}

struct BlockCounts
{
    int k_per_g;
    int p;
    int q;
    int n;
    int g;
    // Output depth planes; one per tile, so the count is the extent. 1 at kd == 1.
    int e;
};

// Output-tile block counts along each axis (direction-mapped).
inline BlockCounts get_block_counts(const Config& cfg, const ConvParams& par)
{
    const bool is_dgrad    = (cfg.direction == Direction::Dgrad);
    const int output_per_g = is_dgrad ? par.channels_per_group() : par.filters_per_group();
    const int out_p        = is_dgrad ? par.h : par.p;
    const int out_q        = is_dgrad ? par.w : par.q;
    const int out_e        = cfg.kd == 1 ? 1 : (is_dgrad ? par.d : par.e);
    // Batch-unfold packs unfold_n images along the columns.
    //
    // n divides down and the Q count collapses to 1. unfold_n == 1 leaves originals.
    // unfold_chunks: n counts slot groups over N x chunks.
    const int q_blocks = cfg.unfold_n == 1 ? divup(out_q, cfg.block_q()) : 1;
    const int chunks   = cfg.unfold_chunks ? divup(out_q, cfg.w_unfold()) : 1;
    return {
        .k_per_g = divup(output_per_g, cfg.block_k()),
        .p       = divup(out_p, cfg.block_p()),
        .q       = q_blocks,
        .n       = divup(par.n * chunks, cfg.unfold_n),
        .g       = par.groups,
        .e       = out_e,
    };
}

// The K-block partition of the persistent grid for this config + problem.
//
// Padding the block count (to give a prime-ish count a power-of-two factor for even
// XCD division) adds pure-pad K-blocks. Those blocks' zero weights must physically
// exist in the formatted workspace, so both the workspace size and the transpose K
// extent key on kparts*per_xcd_blocks, not the raw block_k count. Padding is enabled
// only for k_divisible=false configs (their writer already guards pad blocks); a
// k_divisible=true config gets padded == raw, so its buffer is unchanged.
inline KPartition get_k_partition(const Config& cfg, const ConvParams& par)
{
    const int blocks_k = get_block_counts(cfg, par).k_per_g;
    return plan_k_partition(blocks_k,
                            persistent::NUM_XCD,
                            /*target_per_xcd=*/maximum(1, 512 / cfg.block_k()),
                            /*pad_threshold=*/cfg.k_divisible ? blocks_k : 7);
}

// Padded output-channel count the formatted weights must span (per group).
//
// kparts*per_xcd_blocks blocks of block_k channels each; equals the plain block_k
// rounding when no padding applies.
inline int padded_output_channels(const Config& cfg, const ConvParams& par)
{
    const KPartition kp = get_k_partition(cfg, par);
    return kp.kparts * kp.per_xcd_blocks * cfg.block_k();
}

// Output tiles of the launch, counting every padded K-block.
//
// The index space SplitPartials::tile_index spans.
inline size_t tile_count(const Config& cfg, const ConvParams& par)
{
    const BlockCounts bc = get_block_counts(cfg, par);
    const KPartition kp  = get_k_partition(cfg, par);
    return static_cast<size_t>(bc.g) * bc.n * bc.q * bc.p * bc.e * kp.kparts * kp.per_xcd_blocks;
}

// Workgroups of reduce_splits: one per wave of each conv tile.
inline size_t reduce_blocks(const Config& cfg, const ConvParams& par)
{
    return tile_count(cfg, par) * cfg.num_waves();
}

// Whether a config launches the conv2d entry point; a split-K conv2d config takes the conv3d one.
constexpr bool uses_conv2d_entry(const Config& cfg)
{
    return cfg.kd == 1 && !cfg.split_k;
}

// The depth geometry the kernel for cfg sees: dgrad's is the transposed problem over dy.
inline DepthGeometry depth_geometry(const Config& cfg, const ConvParams& par)
{
    // Conv2d: one output plane and Kd = 1, so a split-K plan divides C/64 alone.
    if(cfg.kd == 1)
        return {1, 1, 1, 0, 1};
    if(cfg.direction == Direction::Dgrad)
    {
        const auto view = SizeView<Direction::Dgrad>(par);
        return {view.d(), view.e(), view.stride_d(), view.pad_d(), view.dilation_d()};
    }
    const auto view = SizeView<Direction::Fprop>(par);
    return {view.d(), view.e(), view.stride_d(), view.pad_d(), view.dilation_d()};
}

inline SplitPlan split_plan(const Config& cfg, const ConvParams& par);

// Whether a launch of cfg decodes its grid with RaggedL2Grid instead of BalancedL2Grid.
//
// The chunked tiles' launches need the CUs BalancedL2Grid leaves idle at per_xcd = 5 or 15
// (K1280, C1920 dgrad). See docs/algorithms/direct/direct-l1-chunked-unfold.md.
constexpr bool ragged_grid(const Config& cfg)
{
    return cfg.unfold_chunks;
}

// Uniform bound on the rounds of cfg's grid over the given X axis.
inline int grid_num_rounds(const Config& cfg,
                           int per_xcd,
                           int blocks_p,
                           int blocks_q,
                           int n_blocks,
                           int groups,
                           int xgroups)
{
    return ragged_grid(cfg)
               ? RaggedL2Grid::num_rounds(per_xcd, blocks_p, blocks_q, n_blocks, groups, xgroups)
               : BalancedL2Grid::num_rounds(per_xcd, blocks_p, blocks_q, n_blocks, groups, xgroups);
}

// Rounds of the persistent grid a launch of cfg takes on par.
//
// A split-K launch carries the plane in the group axis instead of P (decode_item).
inline int grid_rounds(const Config& cfg, const ConvParams& par)
{
    const BlockCounts bc = get_block_counts(cfg, par);
    const KPartition kp  = get_k_partition(cfg, par);
    const int blocks_p   = cfg.split_k ? bc.p : bc.p * bc.e;
    const int items      = cfg.split_k ? split_plan(cfg, par).T : 1;
    return grid_num_rounds(cfg, kp.per_xcd_blocks, blocks_p, bc.q, bc.n, bc.g * items, kp.xgroups);
}

// The split-K plan of a launch; one item per plane (T == E) when no split applies.
//
// Each plane splits its own live steps, so the items' lengths, not their counts per
// tile, are what the plan equalizes: it picks an item length, and a plane with fewer
// live taps takes fewer items. Among the lengths whose ranges are valid at every live
// tap count and whose items all run in one round, take the shortest items, and the
// fewest items among those, which writes the fewest partials.
inline SplitPlan split_plan(const Config& cfg, const ConvParams& par)
{
    const DepthGeometry g = depth_geometry(cfg, par);
    const int reduction =
        cfg.direction == Direction::Dgrad ? par.filters_per_group() : par.channels_per_group();
    const int C64  = divup(reduction, 64);
    const int full = cfg.kd * C64;
    SplitPlan best = make_split_plan(g, cfg.kd, C64, full);
    if(!cfg.split_k || cfg.kd > SPLIT_PLAN_MAX_KD ||
       best.e_lo + (g.E - best.e_hi) > SPLIT_PLAN_MAX_EDGE_PLANES)
        return best;

    uint32_t counts = 0;
    for(int e = 0; e < g.E; ++e)
        counts |= 1u << live_taps(g, cfg.kd, e);

    const BlockCounts bc = get_block_counts(cfg, par);
    const KPartition kp  = get_k_partition(cfg, par);
    int best_len         = full;

    // Lengths downward, one per distinct plan.
    //
    // T rises as the length falls, so the first multi-round plan ends the walk; <= keeps
    // the shortest length on a tie.
    for(int len = full - 1, next; len >= 2; len = next)
    {
        const SplitPlan p = make_split_plan(g, cfg.kd, C64, len);
        next              = 0;
        for(int nt = 1; nt <= cfg.kd; ++nt)
            next = maximum(next, divup(nt * C64, p.S_nt[nt]) - 1);

        if(grid_num_rounds(cfg, kp.per_xcd_blocks, bc.p, bc.q, bc.n, bc.g * p.T, kp.xgroups) != 1)
            break;
        bool valid   = true;
        int item_len = 0;
        for(int nt = 1; nt <= cfg.kd; ++nt)
        {
            if(!(counts & (1u << nt)))
                continue;
            valid    = valid && split_ranges_valid(p.S_nt[nt], nt * C64, C64);
            item_len = maximum(item_len, divup(nt * C64, p.S_nt[nt]));
        }
        if(!valid)
            continue;
        if(item_len < best_len || (item_len == best_len && p.T <= best.T))
        {
            best     = p;
            best_len = item_len;
        }
    }
    return best;
}

// Whether a split-K launch of cfg splits any plane.
inline bool split_active(const Config& cfg, const ConvParams& par)
{
    return cfg.split_k && split_plan(cfg, par).T > depth_geometry(cfg, par).E;
}

// The int item count of cfg's grid decode: BalancedL2Grid::x_total, or RaggedL2Grid::pair_total.
inline int64_t grid_items(const Config& cfg, const ConvParams& par)
{
    // Mirrors get_block_counts, whose batch block count is an int.
    const bool is_dgrad    = cfg.direction == Direction::Dgrad;
    const int out_p        = is_dgrad ? par.h : par.p;
    const int out_q        = is_dgrad ? par.w : par.q;
    const int64_t chunks   = cfg.unfold_chunks ? divup(out_q, cfg.w_unfold()) : 1;
    const int64_t n_blocks = (par.n * chunks + cfg.unfold_n - 1) / cfg.unfold_n;
    const int64_t q_blocks = cfg.unfold_n == 1 ? divup(out_q, cfg.block_q()) : 1;
    const int out_e        = cfg.kd == 1 ? 1 : (is_dgrad ? par.d : par.e);
    const int64_t planes   = cfg.split_k ? split_plan(cfg, par).T : out_e;
    const int64_t items =
        int64_t(par.groups) * planes * divup(out_p, cfg.block_p()) * q_blocks * n_blocks;
    return ragged_grid(cfg) ? items * get_k_partition(cfg, par).per_xcd_blocks : items;
}

// Partial slots of a split-K launch: one per (item, K-block).
inline size_t split_slot_count(const Config& cfg, const ConvParams& par)
{
    const BlockCounts bc = get_block_counts(cfg, par);
    const KPartition kp  = get_k_partition(cfg, par);
    return static_cast<size_t>(bc.g) * split_plan(cfg, par).T * bc.n * bc.q * bc.p * kp.kparts *
           kp.per_xcd_blocks;
}

// Reduction channels per group of a direct_l1 problem: K for dgrad, C otherwise.
inline int reduction_channels(Direction direction, const ConvParams& par)
{
    return direction == Direction::Dgrad ? par.filters_per_group() : par.channels_per_group();
}

// Workspace bytes: the formatted weights at offset 0, then a split-K launch's partials.
//
// Self-formatting makes the transpose cost part of the timed launch; hipMalloc's
// >= 256-B alignment covers the dwordx4 loads.
inline size_t get_workspace_size(const Config& cfg, const ConvParams& par)
{
    if(!cfg.split_k)
        return custom_weights_tensor_size(cfg, par);
    return split_partials_offset(cfg, par) + split_partials_bytes(cfg, split_slot_count(cfg, par));
}

// Launch geometry for the persistent grid.
//
// One workgroup per CU, each iterating its assigned
// BalancedL2Grid work, so the grid shape does not encode the
// problem dimensions.
inline LaunchParams get_launch_params(const Config& cfg)
{
    LaunchParams launch;
    launch.grid                 = dim3(persistent::PERSISTENT_GRID_SIZE, 1, 1);
    launch.block_size           = dim3(cfg.num_threads(), 1, 1);
    launch.dynamic_shared_bytes = 0;
    return launch;
}

template <int Priority>
__device__ void schedule_barrier()
{
    __builtin_amdgcn_s_setprio(Priority);
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_sched_barrier(0);
}

// Depth geometry of a conv3d launch; read only under cfg.kd > 1.
//
// Carried in a struct rather than seven more scalars so the 2D entry point can
// default-construct it and let the constant folder delete every use, leaving that
// kernel's kernarg segment (and hence its preload SGPR allocation) untouched.
struct DepthPars
{
    // Input and output depth extents. blocks_e == E: one output plane per tile.
    int D = 1;
    int E = 1;

    int stride_d   = 1;
    int pad_d      = 0;
    int dilation_d = 1;

    // Splits the grid's inflated P axis into (p, e) with e innermost.
    MagicDiv magic_e;

    // Split-K: the plan, the divmods splitting the grid's group axis into (group,
    // item) and an interior plane's items into (plane, split), and the fp32 partials.
    SplitPlan plan;
    MagicDiv magic_items;
    MagicDiv magic_full;
    fp32x4_t* partials = nullptr;
};


// One tile's P-block and output depth plane, decoded from the inflated P axis.
struct PlaneIndex
{
    int p;
    int e;
};

// Split the grid's P axis into its P-block and depth plane, e innermost.
//
// A split-K launch keeps P spatial and carries the plane in the group axis instead
// (decode_item).
//
// readfirstlane because the halves feed the tap bounds, which bound a loop
// containing s_barrier: a VGPR bound would put that barrier in control flow the
// compiler must treat as divergent.
template <int Kd>
__device__ PlaneIndex split_depth(int p_and_e, const DepthPars& dpars)
{
    if constexpr(Kd == 1)
    {
        return {p_and_e, 0};
    }
    else
    {
        uint32_t p = 0, e = 0;
        dpars.magic_e.divmod(static_cast<uint32_t>(p_and_e), static_cast<uint32_t>(dpars.E), p, e);
        return {__builtin_amdgcn_readfirstlane(static_cast<int>(p)),
                __builtin_amdgcn_readfirstlane(static_cast<int>(e))};
    }
}

// A work item: its P-block, depth plane and group, and under split-K split s of S.
struct WorkItem
{
    int p;
    int e;
    int g;
    int s;
    int S;
};

// Decode the grid's P and group axes into a work item.
//
// Split-K numbers a column's items plane-major in the inner half of the group axis
// (SplitPlan).
template <Config cfg>
__device__ WorkItem decode_item(int p_idx, int g_idx, const DepthPars& dpars)
{
    if constexpr(!cfg.split_k)
    {
        const PlaneIndex pe = split_depth<cfg.kd>(p_idx, dpars);
        return {pe.p, pe.e, g_idx, 0, 1};
    }
    else
    {
        uint32_t g = 0, j = 0;
        dpars.magic_items.divmod(
            static_cast<uint32_t>(g_idx), static_cast<uint32_t>(dpars.plan.T), g, j);
        const PlaneItem it = plane_item(dpars.plan, dpars, cfg.kd, static_cast<int>(j), [&](int x) {
            return static_cast<int>(dpars.magic_full.div(static_cast<uint32_t>(x)));
        });
        return {p_idx, it.e, static_cast<int>(g), it.s, it.S};
    }
}

template <int Kd>
__device__ TapRange tap_range(int d0, const DepthPars& dpars)
{
    if constexpr(Kd == 1)
    {
        return {0, 1};
    }
    else
    {
        const TapRange r = tap_range_for(d0, dpars.D, dpars.dilation_d, Kd);
        return {__builtin_amdgcn_readfirstlane(r.lo), __builtin_amdgcn_readfirstlane(r.hi)};
    }
}

template <Config cfg, DataType DT>
__device__ void
conv_direct_l1_impl(const ToType<DT>* __restrict__ in,
                    const direct_transpose_weights::ToSplitType<DT>* __restrict__ wei,
                    double alpha,
                    double beta,
                    ToType<DT>* __restrict__ out,
                    int N,
                    int groups,
                    int c_per_group,
                    int k_per_group,
                    int hi,
                    int wi,
                    int ho,
                    int wo,
                    int fy,
                    int fx,
                    int sy,
                    int sx,
                    int dy,
                    int dx,
                    int py,
                    int px,
                    int per_xcd,
                    int kparts,
                    int xgroups,
                    int blocks_p,
                    int blocks_q,
                    int n_blocks,
                    MagicDiv magic_per_xcd,
                    MagicDiv magic_p,
                    MagicDiv magic_q,
                    MagicDiv magic_n,
                    DepthPars dpars)
{
    // Waves tiling one K-partition's P x Q plane; the K axis splits across waves_k.
    constexpr int waves_per_kpart = cfg.waves_p * cfg.waves_q;

    // The depth fold reuses the loaders' image axis, which the unfold also claims.
    static_assert(cfg.kd == 1 || cfg.unfold_n == 1,
                  "batch-unfold packs consecutive images along the columns; under the "
                  "depth fold those are depth planes needing different tap offsets");
    // large_tensor composes with the depth fold but is not exercised; no 3D
    // large_tensor config exists, so refuse one rather than ship it untested.
    static_assert(cfg.kd == 1 || !cfg.large_tensor, "no 3D large_tensor config exists");

    // Split-K takes its plan and partials from DepthPars, which only the conv3d entry
    // point carries; launch_impl sends a conv2d split-K config there too.

    // LDS and the formatted weights are bf16 even for tf32; only `in` and `out` are fp32.
    using LdsType        = direct_transpose_weights::ToSplitType<DT>;
    using InLoaderGlobal = InputLoader<cfg, LdsType>;
    using InLoaderLds    = InputLoaderLds<cfg, LdsType>;
    using WgtsLoader     = WeightsLoader<cfg, LdsType>;
    // One MFMA operand tile row: a plain x8 vector, or the bf16 pair for tf32.
    using datatypex8_t = typename InLoaderLds::datatypex8_t;

    static_assert(std::is_same_v<datatypex8_t, typename WgtsLoader::datatypex8_t>,
                  "the input and weights loaders must agree on the mma operand type");

    // Fires when block_p is too large for this filter; reduce wave_p.
    //
    // True even without the round-overlap pad (see input_lds_layout.h overlap_safe).
    // tf32 counts double here: its buffer carries both bf16 planes.
    static_assert(InLoaderGlobal::lds_size * static_cast<int>(sizeof(LdsType)) <= LDS_BYTES_PER_CU,
                  "direct_l1 input LDS tile exceeds the 160 KiB per-CU budget "
                  "even without the round-overlap pad. Reduce wave_p (block_p) "
                  "for this filter size.");

    // Two wavegroups of four waves, which is what the ping-pong is for.
    //
    // The halves run out of phase so one computes while the other moves memory, and
    // a CU has four SIMDs, so a compute phase needs four waves to fill it. wave_group
    // splits the workgroup in half whatever its size, so a smaller workgroup still
    // runs and still verifies -- it just computes on half the SIMDs.
    static_assert(cfg.num_waves() == 8,
                  "direct_l1 is an 8-wave ping-pong: two wavegroups of four, one per "
                  "SIMD. Set waves_p * waves_q * waves_k == 8.");

    static_assert(!cfg.c64_step || cfg.elem_bytes == 2, "c64_step is built for 16-bit tiles only");

    // The workgroup must have a wave for every W-strip of the input tile.
    //
    // Waves beyond num_w_waves are legal and just compute; waves short of it are
    // not, and fail silently: the strips nobody owns are never loaded and the
    // kernel convolves whatever the LDS held. Implied by the wave count above, and
    // kept because it names the failure that made it necessary.
    static_assert(cfg.num_waves() >= InLoaderGlobal::num_w_waves,
                  "direct_l1 workgroup has fewer waves than the input tile has "
                  "W-strips, so some strip would never be loaded. Raise waves_p, "
                  "waves_q or waves_k, or narrow block_q.");
    __shared__ LdsType input_lds[InLoaderGlobal::lds_size];

    // Full per-pixel channel count; in_base selects the group's interior slice.
    const int C = groups * c_per_group;

    // Depth folds into the batch axis: [N][D][H][W][C] is [N*D][H][W][C] because the
    // tensors are channels-last, so N and D are adjacent. The loaders and the writer
    // then need no depth awareness at all -- a depth plane IS an image to them.
    InputPars input_pars{cfg.kd == 1 ? N : N * dpars.D,
                         hi,
                         wi,
                         C,
                         cfg.unfold_chunks ? divup(wo, cfg.w_unfold()) : 1};

    auto thread = threadIdx.x;

    // readfirstlane pins these wave-uniform indices to SGPRs.
    //
    // Else their live ranges spill under K128's operand pressure.

    // Wave within this K-partition's P x Q plane.
    auto wave = __builtin_amdgcn_readfirstlane((thread / WAVE_SIZE) % waves_per_kpart);

    // K-partition (0 .. waves_k-1): this wave's output-channel slice.
    //
    // Drives the weights sub-tensor and output K base. Equals wave_group except at
    // waves_k==4.
    auto wave_k_idx = __builtin_amdgcn_readfirstlane(thread / (waves_per_kpart * WAVE_SIZE));

    // Ping-pong half (0/1): the two halves run out of phase (one compute, one memory).
    //
    // Only the prologue/loop-exit stagger keys on it.
    auto wave_group = __builtin_amdgcn_readfirstlane(thread / ((cfg.num_waves() / 2) * WAVE_SIZE));

    // Only waves 0..num_w_waves-1 own a W-strip and load input.
    //
    // The rest just compute and load weights. Wave-uniform, so the drain branch is
    // scalar.
    const int global_wave  = wave_k_idx * waves_per_kpart + wave;
    const bool loads_input = global_wave < InLoaderGlobal::num_w_waves;

    // Weights sub-tensor geometry and wave LDS bases are round-invariant.
    //
    // Kq spans the padded K-block count (per_xcd * kparts), which the host also uses
    // to size and zero-fill the formatted weights. When padding grows it past the
    // real K, k_idx reaches pure-pad blocks whose zero weights are dropped by the
    // guarded writer (padding only occurs on k_divisible=false configs).
    constexpr int Kwg_total = cfg.block_k();
    const int Kq            = per_xcd * kparts;
    const int K_share       = Kq * cfg.wave_k();
    const int C_padded      = divup(c_per_group, 64) * 64;
    const int C64           = divup(c_per_group, 64);

    // This workgroup's XCD and XCD-local id.
    //
    // readfirstlane for the same spill hazard as above. See persistent_grid.h for
    // why the mapping covers the work once.
    const persistent::WorkgroupIndex wgi = persistent::workgroup_index();
    const unsigned xcc_id                = __builtin_amdgcn_readfirstlane(wgi.xcc_id);
    const int wg_id                      = __builtin_amdgcn_readfirstlane(wgi.workgroup_id);
    // XCD's cell in the kparts x xgroups grid: K-slice and input segment.
    //
    // kslice picks the contiguous K-block range; xgroup the contiguous X segment.
    const int kslice = __builtin_amdgcn_readfirstlane(static_cast<int>(xcc_id) % kparts);
    const int xgroup = __builtin_amdgcn_readfirstlane(static_cast<int>(xcc_id) / kparts);
    // A split-K launch carries its items as the inner half of the grid's group axis.
    const int grid_groups = cfg.split_k ? groups * dpars.plan.T : groups;

    using Grid = std::conditional_t<ragged_grid(cfg), RaggedL2Grid, BalancedL2Grid>;

    // Every round is valid, so no in-loop valid()/break; tail workgroups get zero.
    const int rounds = Grid::num_rounds_for_workgroup(
        per_xcd, blocks_p, blocks_q, n_blocks, grid_groups, xgroups, xgroup, wg_id);

    // Round-invariant decode inputs, parked in LDS.
    //
    // Held live across the compute phase they would spill K128. See
    // round_invariant_context.h.
    __shared__ int round_ctx_lds[RoundInvariantContext::NUM_SLOTS];
    {
        RoundInvariantContext ctx;
        if constexpr(ragged_grid(cfg))
        {
            ctx.seg_begin = RaggedL2Grid::pair_begin(
                per_xcd, blocks_p, blocks_q, n_blocks, grid_groups, xgroups, xgroup);
            ctx.seg_count = RaggedL2Grid::pair_count(
                per_xcd, blocks_p, blocks_q, n_blocks, grid_groups, xgroups, xgroup);
        }
        else
        {
            ctx.seg_begin =
                BalancedL2Grid::x_begin(blocks_p, blocks_q, n_blocks, grid_groups, xgroups, xgroup);
            ctx.seg_count =
                BalancedL2Grid::x_count(blocks_p, blocks_q, n_blocks, grid_groups, xgroups, xgroup);
        }
        ctx.round_count =
            Grid::round_count(per_xcd, blocks_p, blocks_q, n_blocks, grid_groups, xgroups, xgroup);
        ctx.wg_id    = wg_id;
        ctx.per_xcd  = per_xcd;
        ctx.kslice   = kslice;
        ctx.blocks_p = blocks_p;
        ctx.blocks_q = blocks_q;
        ctx.n_blocks = n_blocks;
        ctx.magic_n  = magic_n;
        ctx.store(round_ctx_lds);
    }

    // Compile-time bool tags: let the lambda take value args, not template args.
    constexpr std::true_type On{};
    constexpr std::false_type Off{};

    // tic/toc carry across rounds.
    //
    // Round r's last iteration prefetches round r+1's first tile into tic, which the
    // end-of-iteration swap turns into the toc that r+1 reads first. Wave-uniform;
    // readfirstlane keeps them scalar.
    int tic = 0;
    int toc = 1;

    for(int round = 0; round < rounds; ++round)
    {
        // Reload the round-invariant context parked in LDS.
        //
        // readfirstlane in load() keeps the decode scalar.
        const RoundInvariantContext ctx = RoundInvariantContext::load(round_ctx_lds);
        Grid sched(ctx.per_xcd,
                   ctx.kslice,
                   ctx.blocks_p,
                   ctx.blocks_q,
                   ctx.n_blocks,
                   ctx.seg_begin,
                   ctx.seg_count,
                   ctx.round_count,
                   magic_per_xcd,
                   magic_p,
                   magic_q,
                   ctx.magic_n,
                   ctx.wg_id,
                   round);

        const int block_n = sched.n_idx();
        // The grid's P axis carries the depth sub-axis, e innermost (see the host's
        // blocks_p inflation), except under split-K. Splitting it here costs one divmod,
        // and only in 3D.
        const WorkItem item = decode_item<cfg>(sched.p_idx(), sched.g_idx(), dpars);
        const int block_e   = item.e;
        const int block_p   = item.p * cfg.block_p();
        const int block_q   = sched.q_idx() * cfg.block_q();
        const int k_idx     = sched.k_idx();
        const int g_idx     = item.g; // outermost X dimension

        const int block_h = block_p - py;
        const int block_w = block_q - px;
        const int block_c = 0;

        // Input depth of tap 0 for this output plane; tap t reads d0 + t*dilation_d.
        const int d0 = cfg.kd == 1 ? 0 : block_e * dpars.stride_d - dpars.pad_d;


        // The in-bounds tap range, monotonic in t so it is a contiguous interval.
        //
        // Running only this range is a correctness requirement, not a saving: an
        // out-of-image depth plane does NOT null the way an out-of-image row or
        // column does. At d == -1 the folded image index n*D - 1 addresses the
        // previous batch item's last plane and at d == D the next item's first --
        // real data in both cases, and the buffer bounds check sees nothing wrong.
        // is_valid_config's pad_d gate is what makes the range non-empty.
        //
        // A split-K item runs its share of those taps' (tap, C(64)) steps: taps
        // [taps.lo, taps.hi), starting at C(64) block c_first in the first and ending
        // after block c_last_end in the last.
        TapRange taps   = tap_range<cfg.kd>(d0, dpars);
        int c_first     = 0;
        int c_last_end  = C64;
        int split_first = 0;
        if constexpr(cfg.split_k)
        {
            const StepRange r = split_live_range(item.s, item.S, taps, C64);
            split_first       = __builtin_amdgcn_readfirstlane(r.lo);
            taps              = {__builtin_amdgcn_readfirstlane(r.lo / C64),
                                 __builtin_amdgcn_readfirstlane((r.hi - 1) / C64 + 1)};
            c_first           = __builtin_amdgcn_readfirstlane(r.lo % C64);
            c_last_end        = __builtin_amdgcn_readfirstlane(r.hi - (taps.hi - 1) * C64);
        }

        const int group_c_base                        = g_idx * c_per_group;
        const typename InLoaderGlobal::src_t* in_base = in + static_cast<size_t>(group_c_base);

        // Folded image index of this tile's first tap.
        const int tile_image =
            cfg.kd == 1 ? block_n : block_n * dpars.D + d0 + taps.lo * dpars.dilation_d;

        // The first tap starts at C(64) block c_first: a channel offset into the pixel,
        // applied to the base the way a group's is. Later taps start at block 0.
        const int first_c_base = group_c_base + c_first * 64;
        InLoaderGlobal input_loader_global(input_pars,
                                           tile_image,
                                           block_h,
                                           block_w,
                                           block_c,
                                           input_lds,
                                           in + static_cast<size_t>(first_c_base),
                                           first_c_base);

        InLoaderLds input_load_lds(input_lds);

        // One loader, internally selecting the wave_k_idx partition.
        //
        // Each group's formatted weights are contiguous, so the group offset is a
        // base shift.
        // Scaled by the loader's plane count: tf32 stores two bf16 tiles per operand.
        const size_t wei_group_stride = static_cast<size_t>(WgtsLoader::planes) * Kq * Kwg_total *
                                        C_padded * cfg.kd * cfg.kh * cfg.kw;
        const LdsType* wei_base = wei + static_cast<size_t>(g_idx) * wei_group_stride;
        WgtsLoader weights_loader(K_share, C_padded, k_idx, wei_base, wave_k_idx);

        // Aim at the first live tap; the rest roll over as the cursor advances,
        // because Kd sits directly inside kq in the formatted layout.
        if constexpr(cfg.split_k)
        {
            weights_loader.seek_step(split_first, C_padded);
        }
        else if constexpr(cfg.kd > 1)
        {
            weights_loader.seek_tap(taps.lo, C_padded);
        }

        constexpr int wave_input_reg_h = cfg.wave_p + cfg.kh - 1;
        datatypex8_t input_reg[cfg.c32_per_step()][wave_input_reg_h][cfg.wave_q16];

        datatypex8_t weights_reg[cfg.c32_per_step()][cfg.kh][cfg.wave_k() / 16];

        // Per-wave accumulators, one fp32x4 per (P, Q16, K16) mfma tile.
        //
        // Lane L of acc[p][q16][k16] holds K = k16*16 + (L/16)*4 + a, Q = q16*16 + L%16.
        fp32x4_t acc[cfg.wave_p][cfg.wave_q16][cfg.wave_k16];

        // Carried across rounds; readfirstlane keeps the parity scalar.
        tic = __builtin_amdgcn_readfirstlane(tic);
        toc = __builtin_amdgcn_readfirstlane(toc);

        // Recomputed per round rather than held live across the boundary (K128 spill).
        WaveComputeIndex<cfg> wave_compute_idx(wave);
        const auto wave_h_base = wave_compute_idx.p();            // LDS row
        const auto wave_w_base = wave_compute_idx.lds_col_base(); // LDS col

        // Register staging for the tf32 split; empty on the 16-bit DMA path.
        //
        // Step S fetches into stage[S & 1] and splits stage[(S-1) & 1], so a step's
        // loads get a whole mma phase to land. Fully drained at every iteration tail,
        // so nothing stays live into the writer.
        typename InLoaderGlobal::Stage stage[2];

        // Split and store step S's staged fetch into LDS buffer buf (no-op unless tf32).
        // Idle waves fetched nothing and own no columns, so they sit out.
        auto split_step = [&]<int S>(int buf) {
            if constexpr(InLoaderGlobal::is_tf32)
                if(loads_input)
                    input_loader_global.template convert_and_store<S>(buf, stage[S & 1]);
        };

        // Cold-start the first tile into toc.
        //
        // Rounds > 0 inherit toc from the prior round's cross-round prefetch and
        // skip this, avoiding the ~2500-cyc prologue vmcnt(0) stall. Loads toc (not
        // tic) since the pre-loop swap is gated to round 0; for rounds > 0 the step-0
        // prefetch and writer staging use disjoint tic bytes, so no barrier is needed.
        if(round == 0)
        {
            static_for<InLoaderGlobal::num_load_steps>([&]<int S>() {
                input_loader_global.template load<S>(toc, stage[S & 1]);
                // Split one step behind, so the drain below leaves S in flight.
                //
                // tf32-only: the DMA path has nothing to split, and the drain would
                // then serialize its prefetch issue for no one's benefit.
                if constexpr(S > 0 && InLoaderGlobal::is_tf32)
                {
                    if(loads_input)
                        wait_vmcnt<InLoaderGlobal::template loads_for_step<S>()>();
                    split_step.template operator()<S - 1>(toc);
                }
            });
            wait_vmcnt_all();
            split_step.template operator()<InLoaderGlobal::num_load_steps - 1>(toc);
            // __syncthreads drains lgkmcnt, so the splits land before the first read.
            __syncthreads();
        }
        else if constexpr(!InLoaderGlobal::LdsLayout::overlap_safe)
        {
            // Serialize writer staging and step-0 prefetch (they share tic bytes).
            //
            // Round-overlap is unaffordable here (pad overflows LDS). The hazard is a
            // pure LDS WAR, so wait_lgkmcnt_all + s_barrier suffices; __syncthreads
            // would force vmcnt(0) and drain the in-flight cross-round prefetch.
            wait_lgkmcnt_all();
            __builtin_amdgcn_s_barrier();
        }

        // Update the accumulators for one step: one filter column, C(32) or C(64).
        //
        // Operand order weights=srcA, input=srcB makes each lane's output 4
        // contiguous K, which the OutputWriter's wide path coalesces (see
        // output_writer.h). Numerically identical to the swapped order, free on
        // the load side.
        //
        // ZeroAcc: the step's first mfma on each accumulator passes SrcC=0.
        auto mma_step = [&](auto ZeroAcc) {
            constexpr fp32x4_t zero = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for(int c = 0; c < cfg.c32_per_step(); ++c)
#pragma unroll
                for(int kh = 0; kh < cfg.kh; ++kh)
#pragma unroll
                    for(int k16 = 0; k16 < cfg.wave_k16; ++k16)
#pragma unroll
                        for(int p = 0; p < cfg.wave_p; ++p)
#pragma unroll
                            for(int q16 = 0; q16 < cfg.wave_q16; ++q16)
                            {
                                const bool first = decltype(ZeroAcc)::value && c == 0 && kh == 0;
                                acc[p][q16][k16] = mfma_16x16x32(weights_reg[c][kh][k16],
                                                                 input_reg[c][p + kh][q16],
                                                                 first ? zero : acc[p][q16][k16]);
                            }
        };

        // No pre-loop swap.
        //
        // The invariant is that toc holds this round's first tile and tic is the dead
        // half; a swap would break the carried parity.

        // Prologue stagger: wavegroup 1 absorbs an extra s_barrier.
        //
        // The two wavegroups then run one step out of phase (one compute, one memory).
        if(wave_group == 1)
            __builtin_amdgcn_s_barrier();

        // next_valid gates the cross-round prefetch (false on the last round).
        bool next_valid = false;

        // Run one step's memory + compute phase.
        //
        // Issues weights, optionally prefetches, reads this step's LDS tile,
        // drains, runs one mma. Compile-time specialized on its index, (Kw, C32Half)
        // coordinates, and these flags so no branch survives in the steady body:
        //   Prefetch     : prefetch this iteration's next-channel tile into tic.
        //   NextPrefetch : (last iteration) prefetch the next round's first tile.
        //   ZeroAcc      : step 0 zero-inits the accumulators.
        // C32Half is the step's first C(32) half; with c64_step the step covers both halves.
        auto step =
            [&]<int Step, int Kw, int C32Half, bool Prefetch, bool ZeroAcc, bool NextPrefetch>() {
            static_for<cfg.c32_per_step()>(
                [&]<int C>() { weights_loader.load_step(weights_reg[C]); });
            // Prefetch and NextPrefetch share the loader; only one is ever set.
            if constexpr(Prefetch)
                input_loader_global.template load<Step>(tic, stage[Step & 1]);
            if constexpr(NextPrefetch)
                if(next_valid)
                    input_loader_global.template load<Step>(tic, stage[Step & 1]);
            static_for<cfg.c32_per_step()>([&]<int C>() {
                input_load_lds.load_step(
                    toc, wave_h_base, wave_w_base, Kw, C32Half + C, input_reg[C]);
            });
            // Partial drain leaves this step's prefetch in flight to overlap compute.
            //
            // NextPrefetch included, else the last iteration exposes its full latency.
            // Idle waves have nothing in flight, so drain fully.
            //
            // On the tf32 path the count is only a scheduling hint (the compiler waits
            // on the register dependencies itself); it stays load-bearing for the DMA
            // path, whose LDS destination it cannot see.
            if constexpr(Prefetch || NextPrefetch)
            {
                if(loads_input)
                    wait_vmcnt<InLoaderGlobal::template loads_for_step<Step>()>();
                else
                    wait_vmcnt_all();
            }
            else
            {
                wait_vmcnt_all();
            }
            wait_lgkmcnt_all();
            // tf32: split the PREVIOUS step's staged fetch into the two LDS planes.
            //
            // After the operand drain, so these ds_writes do not lengthen the wait the
            // mma is already taking; one step behind the fetch, so the vmcnt drain above
            // has already retired it.
            if constexpr((Prefetch || NextPrefetch) && Step > 0)
                if(Prefetch || next_valid)
                    split_step.template operator()<Step - 1>(tic);
            schedule_barrier<1>();
            mma_step(std::bool_constant<ZeroAcc>{});
        };

        // Run one channel-iteration: every step plus the trailing barrier.
        //
        // LoopExit selects the trailing barrier and is NOT implied by !Prefetch: a
        // depth-tap boundary has the same (Prefetch=Off, NextPrefetch=On) signature
        // as the round's last iteration, but the writer does not run there and the
        // prologue stagger must survive to the next tap. 3D therefore passes
        // LoopExit=Off everywhere and de-staggers once, after the tap loop.
        auto run_iteration = [&](auto ZeroAcc, auto Prefetch, auto NextPrefetch, auto LoopExit) {
            if constexpr(Prefetch)
                input_loader_global.step_channels();

            // Emit step S, prefixed by an inter-step barrier for S > 0.
            //
            // num_load_steps = Kw * 2 steps of one filter column and one C(32) half, or
            // Kw steps of one filter column and C(64) under c64_step. Barriering before
            // every step but the first gives num_load_steps-1 inter-step barriers.
            constexpr int num_steps = InLoaderGlobal::num_load_steps;
            auto emit_step          = [&]<int S>() {
                if constexpr(S > 0)
                    schedule_barrier<0>();
                step.template operator()<S,
                                                  /*Kw=*/S * cfg.c32_per_step() / 2,
                                                  /*C32Half=*/S * cfg.c32_per_step() % 2,
                                                  decltype(Prefetch)::value,
                                                  /*ZeroAcc=*/(S == 0) && decltype(ZeroAcc)::value,
                                                  decltype(NextPrefetch)::value>();
            };
            static_for<num_steps>(emit_step);

            // Pin the drain at the end of the compute phase.
            //
            // Without this fence the scheduler hoists wait_vmcnt_all() up to the first
            // mfma, collapsing the last step's prefetch into an iteration-boundary bubble.
            __builtin_amdgcn_sched_barrier(0);
            wait_vmcnt_all();

            // tf32: the last step's staged fetch has no following step to ride on, so
            // split it here. Its rows are the ragged remainder, so the exposed latency
            // is cheaper than the staging registers a compressed schedule would need.
            if constexpr((decltype(Prefetch)::value || decltype(NextPrefetch)::value) &&
                         InLoaderGlobal::is_tf32)
            {
                if(decltype(Prefetch)::value || next_valid)
                    split_step.template operator()<num_steps - 1>(tic);

                // Land the splits before the buffer swap: s_barrier does not drain LDS,
                // and these are the only LDS writes outliving the per-step wait.
                wait_lgkmcnt_all();
            }

            if constexpr(!LoopExit)
            {
                schedule_barrier<0>(); // inter-iteration phase-swap barrier
            }
            else
            {
                // Loop exit: WG1 skips its final barrier.
                //
                // That cancels both the count and phase lag of the prologue stagger, so
                // both halves enter the writer balanced and WG1's last mma overlaps
                // WG0's writing.
                __builtin_amdgcn_s_setprio(0);
                if(wave_group == 0)
                    __builtin_amdgcn_s_barrier();
                __builtin_amdgcn_sched_barrier(0);
            }

            tic ^= 1;
            toc ^= 1;
        };

        next_valid = round < rounds - 1;

        // Aim the dead per-round loader at the next round's first tile.
        //
        // Feeds the last iteration's cross-round prefetch. round+1 is a legal index
        // to decode even on the last round (just not loaded), so no clamp.
        auto retarget_next_round = [&]() {
            // Reload fresh, not the round-top ctx.
            //
            // Reusing it recreates the cross-loop live range the LDS park removes.
            const RoundInvariantContext rctx = RoundInvariantContext::load(round_ctx_lds);
            Grid next_sched(rctx.per_xcd,
                            rctx.kslice,
                            rctx.blocks_p,
                            rctx.blocks_q,
                            rctx.n_blocks,
                            rctx.seg_begin,
                            rctx.seg_count,
                            rctx.round_count,
                            magic_per_xcd,
                            magic_p,
                            magic_q,
                            rctx.magic_n,
                            rctx.wg_id,
                            round + 1);
            // The next item, and for split-K its first step on its plane's taps.
            const WorkItem next  = decode_item<cfg>(next_sched.p_idx(), next_sched.g_idx(), dpars);
            int next_split_first = 0;
            if constexpr(cfg.split_k)
            {
                const TapRange live =
                    tap_range<cfg.kd>(next.e * dpars.stride_d - dpars.pad_d, dpars);
                next_split_first = split_live_range(next.s, next.S, live, C64).lo;
            }

            // Aim at the next round's group input slice, from its first C(64) block.
            //
            // The round-top in_base offset applies only to the round-top loader.
            const int next_group_c_base =
                next.g * c_per_group + (cfg.split_k ? next_split_first % C64 * 64 : 0);
            const ToType<DT>* next_in_base = in + static_cast<size_t>(next_group_c_base);
            if constexpr(cfg.kd == 1)
            {
                input_loader_global.retarget(input_pars,
                                             next_in_base,
                                             next_sched.n_idx(),
                                             next_sched.p_idx() * cfg.block_p() - py,
                                             next_sched.q_idx() * cfg.block_q() - px,
                                             next_group_c_base);
            }
            else
            {
                // The next round's P-block, depth plane, and first live tap.
                const int next_d0 = next.e * dpars.stride_d - dpars.pad_d;
                const int next_tap =
                    cfg.split_k ? next_split_first / C64 : tap_range<cfg.kd>(next_d0, dpars).lo;
                const int next_image =
                    next_sched.n_idx() * dpars.D + next_d0 + next_tap * dpars.dilation_d;
                input_loader_global.retarget(input_pars,
                                             next_in_base,
                                             next_image,
                                             next.p * cfg.block_p() - py,
                                             next_sched.q_idx() * cfg.block_q() - px,
                                             next_group_c_base);
            }
        };

        if constexpr(cfg.kd == 1)
        {
            if constexpr(cfg.single_c)
            {
                // C64 == 1: the lone iteration is both first and last.
                //
                // ZeroAcc + NextPrefetch, no own-prefetch, so retarget before it runs.
                // Small C over-computes to C_padded=64 against zero weights; for
                // completeness, not speed.
                retarget_next_round();
                run_iteration(/*ZeroAcc=*/On,
                              /*Prefetch=*/Off,
                              /*NextPrefetch=*/On,
                              /*LoopExit=*/On);
            }
            else
            {
                // C64 >= 2: peel first (ZeroAcc) and last (NextPrefetch).
                //
                // The steady middle prefetches its own next-channel tile. Retarget only
                // after the first + middle, which use the loader for their own loads.
                // A split-K item runs its range [c_first, c_last_end) of C/64, at least two
                // (split_ranges_valid).
                const int c_count = cfg.split_k ? c_last_end - c_first : C64;
                run_iteration(/*ZeroAcc=*/On,
                              /*Prefetch=*/On,
                              /*NextPrefetch=*/Off,
                              /*LoopExit=*/Off);
                for(int c64 = 1; c64 < c_count - 1; ++c64)
                    run_iteration(/*ZeroAcc=*/Off,
                                  /*Prefetch=*/On,
                                  /*NextPrefetch=*/Off,
                                  /*LoopExit=*/Off);

                retarget_next_round();

                run_iteration(/*ZeroAcc=*/Off,
                              /*Prefetch=*/Off,
                              /*NextPrefetch=*/On,
                              /*LoopExit=*/On);
            }
        }
        else
        {
            // Aim the dead per-round loader at this tile's tap `tap`.
            //
            // Same P/Q/group as the round; only the depth plane moves, which under
            // the fold is only the image index.
            auto retarget_tap = [&](int tap) {
                input_loader_global.retarget(input_pars,
                                             in_base,
                                             block_n * dpars.D + d0 + tap * dpars.dilation_d,
                                             block_h,
                                             block_w,
                                             group_c_base);
            };

            // Run c_count C blocks of one depth tap.
            //
            // Mirrors the 2D peel above, with retarget aimed at whatever comes next:
            // the following tap, or the next round's first tap. Every iteration takes
            // the phase-swap barrier (LoopExit=Off), so the prologue stagger survives
            // the tap boundaries; the de-stagger fires once, after the loop. c_count is
            // C64 except at a split-K item's first and last taps, and is never 1 there
            // (split_step_range): a one-iteration branch here spills K128.
            auto run_tap = [&](auto ZeroAcc, int tap, int c_count) {
                const bool last_tap = (tap + 1 >= taps.hi);
                next_valid          = last_tap ? (round < rounds - 1) : true;
                auto retarget       = [&]() {
                    if(last_tap)
                        retarget_next_round();
                    else
                        retarget_tap(tap + 1);
                };

                if constexpr(cfg.single_c)
                {
                    retarget();
                    run_iteration(ZeroAcc,
                                  /*Prefetch=*/Off,
                                  /*NextPrefetch=*/On,
                                  /*LoopExit=*/Off);
                }
                else
                {
                    run_iteration(ZeroAcc,
                                  /*Prefetch=*/On,
                                  /*NextPrefetch=*/Off,
                                  /*LoopExit=*/Off);
                    for(int c64 = 1; c64 < c_count - 1; ++c64)
                        run_iteration(/*ZeroAcc=*/Off,
                                      /*Prefetch=*/On,
                                      /*NextPrefetch=*/Off,
                                      /*LoopExit=*/Off);

                    retarget();

                    run_iteration(/*ZeroAcc=*/Off,
                                  /*Prefetch=*/Off,
                                  /*NextPrefetch=*/On,
                                  /*LoopExit=*/Off);
                }
            };

            // Tap taps.lo zeroes the accumulators, the rest add into them. The weights
            // cursor rolls from tap to tap on its own.
            if constexpr(cfg.split_k)
            {
                run_tap(
                    /*ZeroAcc=*/On, taps.lo, (taps.lo + 1 == taps.hi ? c_last_end : C64) - c_first);
                for(int tap = taps.lo + 1; tap < taps.hi; ++tap)
                    run_tap(/*ZeroAcc=*/Off, tap, tap + 1 == taps.hi ? c_last_end : C64);
            }
            else
            {
                run_tap(/*ZeroAcc=*/On, taps.lo, C64);
                for(int tap = taps.lo + 1; tap < taps.hi; ++tap)
                    run_tap(/*ZeroAcc=*/Off, tap, C64);
            }

            // De-stagger once, cancelling the prologue's extra WG1 barrier so both
            // halves enter the writer balanced (what LoopExit does for the 2D path).
            __builtin_amdgcn_s_setprio(0);
            if(wave_group == 0)
                __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_sched_barrier(0);
        }

        // A split-K item stores its raw accumulators; reduce_splits sums them.
        if constexpr(cfg.split_k)
        {
            using Partials    = SplitPartials<cfg>;
            const size_t slot = Partials::slot_index(sched.g_idx(),
                                                     block_n,
                                                     sched.q_idx(),
                                                     sched.p_idx(),
                                                     k_idx,
                                                     n_blocks,
                                                     blocks_q,
                                                     blocks_p,
                                                     Kq);
            const int lane    = static_cast<int>(
                __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)));
            fp32x4_t* dst = dpars.partials + Partials::offset_vec4(slot, global_wave) + lane;
#pragma unroll
            for(int p = 0; p < cfg.wave_p; ++p)
#pragma unroll
                for(int q16 = 0; q16 < cfg.wave_q16; ++q16)
#pragma unroll
                    for(int k16 = 0; k16 < cfg.wave_k16; ++k16)
                        dst[((p * cfg.wave_q16 + q16) * cfg.wave_k16 + k16) * WAVE_SIZE] =
                            acc[p][q16][k16];
            continue;
        }

        // Write this round's accumulators.
        //
        // OutputWriter dispatches on the config: the wide path and unfold tiles stage
        // each P-row through the dead LDS half for coalesced stores; the K64/K96
        // fallbacks store from registers. The waves_k partitions write disjoint K
        // ranges, so they store concurrently.
        using OutWriter = OutputWriter<cfg, ToType<DT>>;

        // Output depth folds into the batch axis the same way the input's does:
        // [N][E][Ho][Wo][K] is [N*E][Ho][Wo][K], so the writer stays 2D.
        OutputPars output_pars{cfg.kd == 1 ? N : N * dpars.E, ho, wo, groups, k_per_group};
        const int out_image = cfg.kd == 1 ? block_n : block_n * dpars.E + block_e;
        // Staging reuses the top of the dead (tic) LDS half.
        //
        // The next round's step-0 prefetch (bottom rows) then overlaps the writer
        // drain with no barrier; tic_pad keeps them disjoint. A config that does not
        // stage reserves no bytes, so it gets nullptr rather than a pointer one past
        // the tile end.
        constexpr int lds_half       = InLoaderGlobal::lds_size / 2;
        constexpr int stage_lds_fp16 = OutWriter::stage_lds_fp16;
        static_assert(stage_lds_fp16 <= lds_half,
                      "output staging buffer exceeds one input LDS half-tile");
        // This config's stage must fit the MAX-size pad the layout reserves.
        //
        // Smaller stages use the top sub-region; both sides are zero when the writer
        // takes the narrow register store (every tf32 config).
        static_assert(InLoaderGlobal::LdsLayout::writer_stage_uint4 * 8 >= stage_lds_fp16,
                      "InputLdsLayout::writer_stage_uint4 smaller than "
                      "OutputWriter::stage_lds_fp16 (staging would overflow the pad)");
        OutWriter writer(output_pars,
                         out,
                         OutWriter::stages_output
                             ? reinterpret_cast<ToType<DT>*>(input_lds + tic * lds_half +
                                                             (lds_half - stage_lds_fp16))
                             : nullptr,
                         out_image,
                         block_p,
                         block_q,
                         k_idx,
                         g_idx,
                         wave,
                         wave_k_idx);

        writer.write(acc);

        // No de-stagger barrier.
        //
        // WG1's skipped final loop barrier already realigned phase and count, so both
        // wavegroups reach the next round's top __syncthreads balanced and the
        // prologue stagger re-applies the offset.
    }
}

template <Config cfg, DataType DT>
__global__ __launch_bounds__(cfg.num_threads(), 1) void conv2d_direct_l1_cdna4(
    const ToType<DT>* __restrict__ in,
    const direct_transpose_weights::ToSplitType<DT>* __restrict__ wei,
    double alpha,
    double beta,
    ToType<DT>* __restrict__ out,
    int N,
    int groups,
    int c_per_group,
    int k_per_group,
    int hi,
    int wi,
    int ho,
    int wo,
    int fy,
    int fx,
    int sy,
    int sx,
    int dy,
    int dx,
    int py,
    int px,
    int per_xcd,
    int kparts,
    int xgroups,
    int blocks_p,
    int blocks_q,
    int n_blocks,
    MagicDiv magic_per_xcd,
    MagicDiv magic_p,
    MagicDiv magic_q,
    MagicDiv magic_n)
{
    conv_direct_l1_impl<cfg, DT>(in,
                                 wei,
                                 alpha,
                                 beta,
                                 out,
                                 N,
                                 groups,
                                 c_per_group,
                                 k_per_group,
                                 hi,
                                 wi,
                                 ho,
                                 wo,
                                 fy,
                                 fx,
                                 sy,
                                 sx,
                                 dy,
                                 dx,
                                 py,
                                 px,
                                 per_xcd,
                                 kparts,
                                 xgroups,
                                 blocks_p,
                                 blocks_q,
                                 n_blocks,
                                 magic_per_xcd,
                                 magic_p,
                                 magic_q,
                                 magic_n,
                                 DepthPars{});
}

// Conv3d entry point: the 2D kernargs plus the depth geometry.
//
// A separate entry point rather than seven more arguments on the 2D one. The
// kernarg segment sets the kernarg-preload SGPR allocation and hence the register
// allocator's starting state, so widening the shared signature would perturb the
// generated code of every tuned 2D config even though every use would be dead.
template <Config cfg, DataType DT>
__global__ __launch_bounds__(cfg.num_threads(), 1) void conv3d_direct_l1_cdna4(
    const ToType<DT>* __restrict__ in,
    const direct_transpose_weights::ToSplitType<DT>* __restrict__ wei,
    double alpha,
    double beta,
    ToType<DT>* __restrict__ out,
    int N,
    int groups,
    int c_per_group,
    int k_per_group,
    int hi,
    int wi,
    int ho,
    int wo,
    int fy,
    int fx,
    int sy,
    int sx,
    int dy,
    int dx,
    int py,
    int px,
    int per_xcd,
    int kparts,
    int xgroups,
    int blocks_p,
    int blocks_q,
    int n_blocks,
    MagicDiv magic_per_xcd,
    MagicDiv magic_p,
    MagicDiv magic_q,
    MagicDiv magic_n,
    DepthPars dpars)
{
    conv_direct_l1_impl<cfg, DT>(in,
                                 wei,
                                 alpha,
                                 beta,
                                 out,
                                 N,
                                 groups,
                                 c_per_group,
                                 k_per_group,
                                 hi,
                                 wi,
                                 ho,
                                 wo,
                                 fy,
                                 fx,
                                 sy,
                                 sx,
                                 dy,
                                 dx,
                                 py,
                                 px,
                                 per_xcd,
                                 kparts,
                                 xgroups,
                                 blocks_p,
                                 blocks_q,
                                 n_blocks,
                                 magic_per_xcd,
                                 magic_p,
                                 magic_q,
                                 magic_n,
                                 dpars);
}

// Fragment loads each wave of reduce_splits keeps in flight.
constexpr int REDUCE_SPLIT_LOADS = 32;

// HIPCONV_L1_REDUCE_HELPERS=<1|4> pins reduce_splits' helper waves; an unfold tile always uses 1.
inline int reduce_helpers_pin()
{
    static const int pin = [] {
        const char* v = std::getenv("HIPCONV_L1_REDUCE_HELPERS");
        return v ? std::atoi(v) : 0;
    }();
    return pin;
}

// Helper waves for a launch of a tile without unfold whose largest split count is `splits`.
//
// Three or fewer splits leave too few memory round trips to hide.
// See docs/algorithms/details/direct/direct-l1-split-reduce.md.
inline int reduce_helpers(int splits)
{
    if(reduce_helpers_pin() > 0)
        return reduce_helpers_pin();
    return splits <= 3 ? 1 : 4;
}

// Call `f.template operator()<HELPERS>()` with the helper waves that reduce_splits uses for `cfg`
// on `par`.
//
// launch_impl, kernel_handles and launch_cost call it so that they agree.
template <class F>
void with_reduce_helpers(const Config& cfg, const ConvParams& par, F&& f)
{
    if(cfg.unfold_n > 1 || reduce_helpers(split_plan(cfg, par).S_nt[cfg.kd]) == 1)
        f.template operator()<1>();
    else
        f.template operator()<4>();
}

// Sum a split-K launch's partials and write the output, one workgroup per (tile, wave).
//
// Each lane rebuilds the accumulators the conv kernel's matching (wave, lane) held,
// so the output goes through the same OutputWriter as an unsplit tile. A workgroup per
// (tile, wave) spreads the tiles' waves over the machine; at n1 a tile per workgroup
// would occupy 48 CUs.
//
// The workgroup's HELPERS waves share the fragments of its (tile, wave). Each keeps
// REDUCE_SPLIT_LOADS fragment loads in flight, REDUCE_SPLIT_LOADS / share splits of its share,
// and hands its sums to wave 0 through LDS. One wave walking every fragment waits a memory
// round trip per split. Each fragment still sums its splits in order, so the output is the
// same for any HELPERS. See
// docs/algorithms/details/direct/direct-l1-split-reduce.md.
template <Config cfg, DataType DT, int HELPERS>
__global__ __launch_bounds__(HELPERS* WAVE_SIZE) void reduce_splits(DepthPars dpars,
                                                                    ToType<DT>* __restrict__ out,
                                                                    int N,
                                                                    int groups,
                                                                    int k_per_group,
                                                                    int ho,
                                                                    int wo,
                                                                    int Kq,
                                                                    int blocks_p,
                                                                    int blocks_q,
                                                                    int n_blocks)
{
    static_assert(cfg.split_k);
    using Partials                = SplitPartials<cfg>;
    using OutWriter               = OutputWriter<cfg, ToType<DT>>;
    constexpr int waves_per_kpart = cfg.waves_p * cfg.waves_q;
    constexpr int FRAGS           = Partials::frags;
    constexpr int SHARE           = divup(FRAGS, HELPERS);
    constexpr int U               = maximum(1, REDUCE_SPLIT_LOADS / SHARE);
    const int E                   = dpars.E;
    const int lane                = bunnies::lane_id();
    const int helper              = bunnies::wave_id();

    const int global_wave = blockIdx.x % cfg.num_waves();
    const size_t tile     = blockIdx.x / cfg.num_waves();
    const int wave        = global_wave % waves_per_kpart;
    const int wave_k_idx  = global_wave / waves_per_kpart;

    // Tiles run P (with depth inside it) fastest, then Q, N, G, and the K-block minor.
    const int k_idx   = static_cast<int>(tile % Kq);
    size_t x          = tile / Kq;
    const int p_and_e = static_cast<int>(x % (blocks_p * E));
    x /= blocks_p * E;
    const int q_idx = static_cast<int>(x % blocks_q);
    x /= blocks_q;
    const int n_idx = static_cast<int>(x % n_blocks);
    const int g_idx = static_cast<int>(x / n_blocks);

    // The plane's items are consecutive in the group axis, so their slots are a fixed
    // stride apart.
    const int e           = p_and_e % E;
    const int j0          = plane_first_item(dpars.plan, dpars, cfg.kd, e);
    const int S           = dpars.plan.S_nt[live_taps(dpars, cfg.kd, e)];
    const size_t slot0    = Partials::slot_index(g_idx * dpars.plan.T + j0,
                                              n_idx,
                                              q_idx,
                                              p_and_e / E,
                                              k_idx,
                                              n_blocks,
                                              blocks_q,
                                              blocks_p,
                                              Kq);
    const size_t s_stride = static_cast<size_t>(n_blocks) * blocks_q * blocks_p * Kq *
                            cfg.num_waves() * Partials::wave_vec4;
    const fp32x4_t* src = dpars.partials + Partials::offset_vec4(slot0, global_wave) + lane;

    const int block_p     = p_and_e / E * cfg.block_p();
    const int wave_p_base = block_p + WaveComputeIndex<cfg>(wave).p();
    const int wave_q_base = q_idx * cfg.block_q() + WaveComputeIndex<cfg>(wave).q();
    const int wave_k_base = k_idx * cfg.block_k() + wave_k_idx * cfg.wave_k();

    // Whether fragment f holds an output the writer stores; its loads are skipped otherwise.
    auto live = [&](int f) {
        if(f >= FRAGS)
            return false;
        if constexpr(!cfg.k_divisible)
            if(wave_k_base >= k_per_group)
                return false;
        if constexpr(cfg.unfold_n == 1)
        {
            const int p   = f / (cfg.wave_q16 * cfg.wave_k16);
            const int q16 = f / cfg.wave_k16 % cfg.wave_q16;
            return wave_p_base + p < ho && wave_q_base + q16 * 16 < wo;
        }
        return true;
    };

    // The hand-off and the writer's staging, which addresses every wave's slot, share one buffer.
    // Wave 0 reads the hand-off before it stages, and the other waves have exited.
    constexpr int STAGE_BYTES = OutWriter::stages_output
                                    ? OutWriter::stage_lds_fp16 * static_cast<int>(sizeof(uint16_t))
                                    : 0;
    constexpr int HANDOFF_BYTES =
        HELPERS > 1 ? FRAGS * WAVE_SIZE * static_cast<int>(sizeof(fp32x4_t)) : 0;
    __shared__ alignas(16) unsigned char lds[maximum(maximum(STAGE_BYTES, HANDOFF_BYTES), 16)];

    fp32x4_t acc[cfg.wave_p][cfg.wave_q16][cfg.wave_k16];
    auto for_each_fragment = [&](auto fn) {
#pragma unroll
        for(int p = 0; p < cfg.wave_p; ++p)
#pragma unroll
            for(int q16 = 0; q16 < cfg.wave_q16; ++q16)
#pragma unroll
                for(int k16 = 0; k16 < cfg.wave_k16; ++k16)
                    fn(acc[p][q16][k16], (p * cfg.wave_q16 + q16) * cfg.wave_k16 + k16);
    };
    if constexpr(HELPERS == 1)
    {
        for_each_fragment([&](fp32x4_t& a, int f) { a = src[f * WAVE_SIZE]; });
        for(int s = 1; s < S; ++s)
        {
            const fp32x4_t* part = src + s * s_stride;
            for_each_fragment([&](fp32x4_t& a, int f) { a += part[f * WAVE_SIZE]; });
        }
    }
    else
    {
        // This wave's share: fragments helper * SHARE + j.
        fp32x4_t sum[SHARE];
#pragma unroll
        for(int j = 0; j < SHARE; ++j)
            sum[j] = fp32x4_t{0.f, 0.f, 0.f, 0.f};
        // Liveness is the same for every split, so a wave tests its share once.
        // A wave whose whole share is live loads without a test; a branch per load costs more.
        bool all_live  = true;
        bool none_live = true;
#pragma unroll
        for(int j = 0; j < SHARE; ++j)
        {
            const bool l = live(helper * SHARE + j);
            all_live     = all_live && l;
            none_live    = none_live && !l;
        }
        auto add_splits = [&]<bool CHECK>(int s0, int n) __attribute__((always_inline))
        {
            fp32x4_t v[U][SHARE];
#pragma unroll
            for(int u = 0; u < U; ++u)
#pragma unroll
                for(int j = 0; j < SHARE; ++j)
                {
                    v[u][j]     = fp32x4_t{0.f, 0.f, 0.f, 0.f};
                    const int f = helper * SHARE + j;
                    if(u < n && (!CHECK || live(f)))
                        v[u][j] = src[(s0 + u) * s_stride + f * WAVE_SIZE];
                }
#pragma unroll
            for(int u = 0; u < U; ++u)
#pragma unroll
                for(int j = 0; j < SHARE; ++j)
                    if(u < n)
                        sum[j] += v[u][j];
        };
        auto add_all = [&]<bool CHECK>() __attribute__((always_inline))
        {
            int s = 0;
            for(; s + U <= S; s += U)
                add_splits.template operator()<CHECK>(s, U);
            if(s < S)
                add_splits.template operator()<CHECK>(s, S - s);
        };
        if(all_live)
            add_all.template operator()<false>();
        else if(!none_live)
            add_all.template operator()<true>();


        auto* const handoff = reinterpret_cast<fp32x4_t(*)[WAVE_SIZE]>(lds);
#pragma unroll
        for(int j = 0; j < SHARE; ++j)
            if(helper * SHARE + j < FRAGS)
                handoff[helper * SHARE + j][lane] = sum[j];
        __syncthreads();
        if(helper != 0)
            return;
        for_each_fragment([&](fp32x4_t& a, int f) { a = handoff[f][lane]; });
        // Every lane's hand-off read precedes the writer's staging stores to the same bytes.
        __syncwarp();
    }

    const OutputPars output_pars{N * E, ho, wo, groups, k_per_group};
    OutWriter writer(output_pars,
                     out,
                     OutWriter::stages_output ? reinterpret_cast<ToType<DT>*>(lds) : nullptr,
                     n_idx * E + p_and_e % E,
                     block_p,
                     q_idx * cfg.block_q(),
                     k_idx,
                     g_idx,
                     wave,
                     wave_k_idx);
    writer.write(acc);
}

// Per-config launch.
//
// Self-formats the raw NHWC weights into the workspace, then runs the conv
// reading from that region. The caller passes raw weights like every other
// ConvKernel.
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

    // Format the weights and launch the kernel for one element type.
    auto typed_launch = [&]<DataType DT>() {
        using dtype = ToType<DT>;
        // The workspace holds the formatted weights, which are bf16 for tf32.
        using wtype = direct_transpose_weights::ToSplitType<DT>;
        auto view   = SizeView<cfg.direction>(par);

        const auto bc = get_block_counts(cfg, par);

        // The depth axis rides inside the grid's P axis, e innermost.
        //
        // P is already the fastest X axis, so this puts depth innermost without a
        // fifth divmod in BalancedL2Grid -- which would land on every 2D config's
        // per-round decode. Consecutive rounds on a CU then walk depth, so the input
        // planes they read stay within a narrow depth window in L2 (neighbouring
        // output planes share kd-1 of them at unit depth stride and dilation).
        // bc.e is 1 at cfg.kd == 1, leaving the axis exactly what it was.
        //
        // A split-K launch carries the plane in the group axis instead (decode_item).
        const int blocks_p = cfg.split_k ? bc.p : bc.p * bc.e;
        const int blocks_q = bc.q;
        // bc.n (not par.n) already divides the batch by unfold_n.
        //
        // Passing raw par.n would spawn unfold_n x too many tiles. Equal at unfold_n == 1.
        const int n_blocks = bc.n;

        // K-block partition across XCDs.
        //
        // Splits the K-blocks into kparts contiguous slices so each XCD holds only
        // 1/kparts of the weights. Padding the block count (for a prime-ish count like
        // K2376's 19) adds pure-pad blocks the guarded writer drops, so it is enabled
        // only for k_divisible=false configs; the fast writer never sees a pad block.
        const KPartition kp = get_k_partition(cfg, par);
        const int per_xcd   = kp.per_xcd_blocks;
        const int kparts    = kp.kparts;
        const int xgroups   = kp.xgroups;
        // Padded output-channel count (per group) the formatted weights span.
        const int padded_out_chan = kparts * per_xcd * cfg.block_k();

        // magic_n (4th divmod) splits the group from the batch index.
        //
        // Parked in LDS rather than carried live so it does not push K128 over its
        // SGPR budget.
        const MagicDiv magic_per_xcd(per_xcd);
        const MagicDiv magic_p(blocks_p);
        const MagicDiv magic_q(blocks_q);
        const MagicDiv magic_n(n_blocks);

        // Format raw weights into the workspace on the same stream.
        //
        // The transpose finishes before the conv reads them. All groups format via a
        // blockIdx.y axis.
        auto* formatted       = reinterpret_cast<wtype*>(workspace);
        constexpr int Kwg     = cfg.wave_k();
        constexpr int waves_k = cfg.waves_k;
        if constexpr(cfg.direction == Direction::Dgrad)
            direct_transpose_weights::
                launch_transpose_weights_dgrad<cfg.kh, cfg.kw, Kwg, DT, waves_k, cfg.kd>(
                    static_cast<const dtype*>(wei),
                    formatted,
                    par.filters_per_group(),
                    par.channels_per_group(),
                    par.groups,
                    stream,
                    padded_out_chan);
        else
            direct_transpose_weights::
                launch_transpose_weights<cfg.kh, cfg.kw, Kwg, DT, waves_k, cfg.kd>(
                    static_cast<const dtype*>(wei),
                    formatted,
                    par.filters_per_group(),
                    par.channels_per_group(),
                    par.groups,
                    stream,
                    padded_out_chan);
        const wtype* conv_wei = formatted;

        // c_per_group is the MFMA reduction count, k_per_group the output count.
        //
        // dgrad swaps them; spatial dims and padding are direction-mapped by view.
        constexpr bool is_dgrad    = (cfg.direction == Direction::Dgrad);
        const int kern_c_per_group = is_dgrad ? par.filters_per_group() : par.channels_per_group();
        const int kern_k_per_group = is_dgrad ? par.channels_per_group() : par.filters_per_group();

        // The two entry points take the same arguments bar the trailing DepthPars.
        //
        // Spelled out twice because <<<>>> needs a literal __global__ callee. Keeping
        // them separate leaves the 2D kernarg segment (and so its kernarg-preload
        // SGPR allocation) exactly what it was. A conv2d split-K config takes the conv3d
        // entry point for its DepthPars, with Kd = 1.
        if constexpr(uses_conv2d_entry(cfg))
        {
            conv2d_direct_l1_cdna4<cfg, DT>
                <<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                    static_cast<const dtype*>(in),
                    conv_wei,
                    1.0,
                    0.0,
                    static_cast<dtype*>(out),
                    par.n,
                    par.groups,
                    kern_c_per_group,
                    kern_k_per_group,
                    view.h(),
                    view.w(),
                    view.p(),
                    view.q(),
                    par.kh,
                    par.kw,
                    par.stride_h,
                    par.stride_w,
                    par.dilation_h,
                    par.dilation_w,
                    view.pad_h(),
                    view.pad_w(),
                    per_xcd,
                    kparts,
                    xgroups,
                    blocks_p,
                    blocks_q,
                    n_blocks,
                    magic_per_xcd,
                    magic_p,
                    magic_q,
                    magic_n);
        }
        else
        {
            // Split-K: a column's items as the inner half of the grid's group axis.
            const SplitPlan plan = split_plan(cfg, par);
            fp32x4_t* const partials =
                cfg.split_k ? reinterpret_cast<fp32x4_t*>(static_cast<char*>(workspace) +
                                                          split_partials_offset(cfg, par))
                            : nullptr;
            const DepthGeometry g = depth_geometry(cfg, par);
            const DepthPars dpars{g.D,
                                  g.E,
                                  g.stride_d,
                                  g.pad_d,
                                  g.dilation_d,
                                  MagicDiv(bc.e),
                                  plan,
                                  MagicDiv(plan.T),
                                  MagicDiv(plan.S_nt[cfg.kd]),
                                  partials};
            conv3d_direct_l1_cdna4<cfg, DT>
                <<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                    static_cast<const dtype*>(in),
                    conv_wei,
                    1.0,
                    0.0,
                    static_cast<dtype*>(out),
                    par.n,
                    par.groups,
                    kern_c_per_group,
                    kern_k_per_group,
                    view.h(),
                    view.w(),
                    view.p(),
                    view.q(),
                    par.kh,
                    par.kw,
                    par.stride_h,
                    par.stride_w,
                    par.dilation_h,
                    par.dilation_w,
                    view.pad_h(),
                    view.pad_w(),
                    per_xcd,
                    kparts,
                    xgroups,
                    blocks_p,
                    blocks_q,
                    n_blocks,
                    magic_per_xcd,
                    magic_p,
                    magic_q,
                    magic_n,
                    dpars);

            if constexpr(cfg.split_k)
            {
                with_reduce_helpers(cfg, par, [&]<int HELPERS>() {
                    reduce_splits<cfg, DT, HELPERS>
                        <<<dim3(static_cast<unsigned>(reduce_blocks(cfg, par))),
                           dim3(HELPERS * WAVE_SIZE),
                           0,
                           stream>>>(dpars,
                                     static_cast<dtype*>(out),
                                     par.n,
                                     par.groups,
                                     kern_k_per_group,
                                     view.p(),
                                     view.q(),
                                     kparts * per_xcd,
                                     blocks_p,
                                     blocks_q,
                                     n_blocks);
                });
            }
        }
    };
    // A config is sized for one element width, so the 4-byte one instantiates once.
    if constexpr(cfg.elem_bytes == 4)
        typed_launch.template operator()<DataType::tf32>();
    else
        dispatch_half_type(par.input_type, typed_launch);
}

// The conv kernel and the split-K reduction that launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    auto select = [&]<DataType DT>() {
        if constexpr(uses_conv2d_entry(cfg))
            handles.main = kernel_handle(conv2d_direct_l1_cdna4<cfg, DT>);
        else
            handles.main = kernel_handle(conv3d_direct_l1_cdna4<cfg, DT>);
        if constexpr(cfg.split_k)
            with_reduce_helpers(cfg, par, [&]<int HELPERS>() {
                handles.reduce = kernel_handle(reduce_splits<cfg, DT, HELPERS>);
            });
    };
    if constexpr(cfg.elem_bytes == 4)
        select.template operator()<DataType::tf32>();
    else
        dispatch_half_type(par.input_type, select);
    return handles;
}

// The passes launch_impl runs on `par`, the layer view, and the work of each.
//
// Every tile, pad K-blocks included, reads its input window and its K-block of the formatted
// weights over the padded reduction channels once per live depth tap. The loader gives a row or
// column off the image, and a batch-unfold slot at or past N, an out-of-range offset that reads
// nothing.
//
// `conv_resources` and `reduce_resources` are the conv and reduce kernels' compiled registers and
// LDS.
inline LaunchCost launch_cost(const ConvParams& par,
                              const Config& cfg,
                              const KernelResources* conv_resources,
                              const KernelResources* reduce_resources,
                              int cu_count)
{
    const int reduction = reduction_channels(par.direction, par);
    const int c_padded  = make_divisible(reduction, direct_transpose_weights::C_divisor);
    const ConvSize size(par);

    LaunchCost cost;

    const dim3 tr = direct_transpose_weights::transpose_grid(padded_output_channels(cfg, par),
                                                             c_padded,
                                                             cfg.kh,
                                                             cfg.kw,
                                                             cfg.kd,
                                                             par.groups,
                                                             cfg.waves_k,
                                                             cfg.wave_k());
    const std::uint32_t tr_grid = tr.x * tr.y * tr.z;
    cost.add({.kind  = "transpose",
              .grid  = tr_grid,
              .block = static_cast<std::uint32_t>(
                  cfg.direction == Direction::Dgrad
                      ? direct_transpose_weights::BLOCK_SIZE
                      : direct_transpose_weights::fprop_transpose_block(cfg.wave_k())),
              .tasks         = tr_grid,
              .bytes_read    = static_cast<double>(size.weight_bytes()),
              .bytes_written = static_cast<double>(custom_weights_tensor_size(cfg, par))});

    // Sum of live depth taps over the output planes; 1 for conv2d.
    const DepthGeometry g = depth_geometry(cfg, par);
    double taps           = 0;
    for(int e = 0; e < g.E; ++e)
        taps += cfg.kd == 1 ? 1 : live_taps(g, cfg.kd, e);

    // rows_in sums the in-bounds input rows over the P blocks; cols_in sums one image's in-bounds
    // input columns over its column windows: Q blocks, batch-unfold images or row chunks. An
    // unfold config without chunks has one window, since is_valid_config bounds the row by it.
    // is_applicable allows only stride 1 and dilation 1, so a window is the block plus kh - 1
    // (kw - 1).
    const DirectionView v = direction_view(par);
    const double rows_in  = tiled_window_inputs(v.p, cfg.block_p(), par.kh, v.pad_h, v.h);
    const double cols_in  = tiled_window_inputs(
        v.q, cfg.unfold_n == 1 ? cfg.block_q() : cfg.w_unfold(), par.kw, v.pad_w, v.w);

    const BlockCounts bc = get_block_counts(cfg, par);
    const KPartition kp  = get_k_partition(cfg, par);
    // Tiles in one output plane; taps sums the live depth taps over the planes.
    const double plane_tiles =
        static_cast<double>(bc.g) * bc.n * bc.q * bc.p * kp.kparts * kp.per_xcd_blocks;
    const double tile_outputs = static_cast<double>(cfg.block_p()) * cfg.block_q() * cfg.block_k();

    const size_t tiles = tile_count(cfg, par);
    const size_t slots = cfg.split_k ? split_slot_count(cfg, par) : tiles;
    PassCost conv      = conv_pass(get_launch_params(cfg), conv_resources, cu_count);
    conv.tasks         = slots;
    conv.matrix_flops  = mfmas_per_product(cfg.elem_bytes == 4) * 2.0 * tile_outputs * c_padded *
                        par.kh * par.kw * plane_tiles * taps;
    conv.matrix_cycles    = mfma_cycles(conv.matrix_flops, MFMA_16X16X32);
    const double k_blocks = static_cast<double>(kp.kparts) * kp.per_xcd_blocks;
    conv.bytes_read       = taps * c_padded * cfg.elem_bytes *
                      (k_blocks * bc.g * par.n * rows_in * cols_in +
                       plane_tiles * static_cast<double>(cfg.block_k()) * par.kh * par.kw);
    const double out_bytes = result_bytes(par);
    if(!cfg.split_k)
    {
        conv.bytes_written = out_bytes;
        cost.add(conv);
        return cost;
    }

    const double partials_bytes = static_cast<double>(split_partials_bytes(cfg, slots));
    conv.bytes_written          = partials_bytes;
    cost.add(conv);

    const std::uint32_t reduce_grid = static_cast<std::uint32_t>(reduce_blocks(cfg, par));
    std::uint32_t reduce_block      = 0;
    with_reduce_helpers(cfg, par, [&]<int HELPERS>() { reduce_block = HELPERS * WAVE_SIZE; });
    cost.add({.kind  = "reduce",
              .grid  = reduce_grid,
              .block = reduce_block,
              .tasks = reduce_grid,
              .waves_per_simd =
                  resident_waves_per_simd(compiled_waves_per_simd(reduce_resources, reduce_block),
                                          reduce_grid,
                                          reduce_block,
                                          cu_count),
              .other_flops   = static_cast<double>(slots - tiles) * tile_outputs,
              .bytes_read    = partials_bytes,
              .bytes_written = out_bytes});
    return cost;
}

// Leaf kernel, one instance per Config.
class DirectL1_ConvKernel : public DirectConvKernel
{
public:
    constexpr DirectL1_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "direct_l1";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // Family dimensionality gate.
    //
    // Reads dims alone, never cfg_: the dispatcher asks the first kernel in the
    // span and takes the answer for all of them. Which config supports a given
    // dimensionality is is_valid_config's par.dims / par.kd match.
    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }

    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        // tf32 takes tf32 operands and an fp32 result; the 16-bit families are same-type.
        const bool ok_16bit =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.weight_type == par.input_type && par.output_type == par.input_type;
        const bool ok_tf32 = par.input_type == DataType::tf32 &&
                             par.weight_type == DataType::tf32 && par.output_type == DataType::fp32;
        if(!ok_16bit && !ok_tf32)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.direction != Direction::Fprop && par.direction != Direction::Dgrad)
            return false;
        if(par.kh > MAX_KH || par.kw > MAX_KW)
            return false;
        if(par.stride_h != 1 || par.stride_w != 1)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        // Depth predicates. The base class has none, so the leaf carries them.
        //
        // A depth tap is a whole plane, so fprop's stride_d and dilation_d cost nothing
        // and are left unconstrained -- unlike stride_h/stride_w, which would perturb
        // the loader. Dgrad runs the transposed problem, which is a convolution over dy
        // only at unit depth stride; SizeView also swaps stride and dilation, which holds
        // only while both are 1.
        if(par.dims == 3)
        {
            if(par.kd > MAX_KD)
                return false;
            if(par.direction == Direction::Dgrad && (par.stride_d != 1 || par.dilation_d != 1))
                return false;
        }
        return true;
    }

    bool is_valid_config(const Device& /*dev*/, const ConvParams& par) const override
    {
        return direct_l1::is_valid_config(par, cfg_);
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        const KernelHandles kernels = launched_kernels(dev, par);
        return direct_l1::launch_cost(layer_view(par, cfg_),
                                      cfg_,
                                      resources_of(kernels.main),
                                      resources_of(kernels.reduce),
                                      dev.cu_count);
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams&) const override
    {
        return direct_l1::get_launch_params(cfg_);
    }

    size_t get_workspace_size(const Device& /*dev*/, const ConvParams& par) const override
    {
        return direct_l1::get_workspace_size(cfg_, layer_view(par, cfg_));
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::direct_l1
