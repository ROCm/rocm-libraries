#pragma once

#include "axis_phase.hpp"
#include "block_fold.hpp"
#include "config.hpp"
#include "config_matcher.hpp"
#include "j_to_hnw.hpp"
#include "unit_axis_fold.hpp"
#include "launch_cost.h"
#include "layer_work.h"
#include "wmma_flops.h"
#include "bunnies.hpp"
#include "bunnies_mi400.hpp"
#include "grid_limits.h"
#include "conv_kernel.h"
#include "direct_conv_kernel.h"
#include "mathutil.h"
#include "launch_params.h"
#include "types.h"
#include "hip_util.h"
#include "hipconv/conv_params.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace hipconv::cdna5::direct
{
using arch = bunnies::arch_mi400;

// out[n][p][q][g][k]
//      = sum_{c=0}^{C-1} sum_{r=0}^{R-1} sum_{s=0}^{S-1}
//          dy[g][k][r][s][c] * input[n][p*sh + r*dh - pad_h][q*sw + s*dw - pad_w][g][c]
//
// Summation bounds for sh=sw=dh=dw=1:
//
// out[n][p][q][g][k]
//      = sum_{c=0}^{C-1} sum_{r=0}^{R-1} sum_{s=0}^{S-1}
//          dy[g][k][r][s][c] * input[n][p + r - pad_h][q + s - pad_w][g][c]
//
// Out-of-bounds accesses are defined to be zero and do not contribute to the sum:
//
// p+r-pad_h >= 0 and p >= 0, therefore p >= max(0, pad_h-(kh-1))
// p+r-pad_h < H  and p < P,  therefore p < min(H+pad_h, P)
//
// Therefore if p < max(0, pad_h-(kh-1)) or p >= min(H+pad_h, P) we can skip the
// computation and write zeros. Likewise for q.

// Global modes
BUNNIES_DEFINE_MODE(N, int64_t)
BUNNIES_DEFINE_MODE(H, int64_t)
BUNNIES_DEFINE_MODE(W, int64_t)
BUNNIES_DEFINE_MODE(G, int64_t)
BUNNIES_DEFINE_MODE(C, int64_t)
BUNNIES_DEFINE_MODE(K, int64_t)
BUNNIES_DEFINE_MODE(R, int64_t)
BUNNIES_DEFINE_MODE(S, int64_t)
BUNNIES_DEFINE_MODE(P, int64_t)
BUNNIES_DEFINE_MODE(Q, int64_t)
// LDS modes
BUNNIES_DEFINE_MODE(Buf, int)
BUNNIES_DEFINE_MODE(Kpart, int)
BUNNIES_DEFINE_MODE(Kblock, int)
BUNNIES_DEFINE_MODE(Cpad, int)
BUNNIES_DEFINE_MODE(Nblock, int)
BUNNIES_DEFINE_MODE(Hring, int)
BUNNIES_DEFINE_MODE(Wpad, int)
// LDS out modes
BUNNIES_DEFINE_MODE(Nout, int)
BUNNIES_DEFINE_MODE(Hout, int)
BUNNIES_DEFINE_MODE(Wout, int)
BUNNIES_DEFINE_MODE(Kout, int)

// Workgroups per cluster; the grid is 1-D, so cluster i holds workgroups
// [i * cluster_size, (i + 1) * cluster_size).
inline constexpr int cluster_size = 16;
// Most workgroups a single TDM load is multicast to.
inline constexpr int max_multicast_members = 4;
// Neighbouring workgroups that compute the same (n, h, w) tile for consecutive k tiles; see
// fold_block_index().
inline constexpr int block_fold_k = 4;
// Shortest reduction (channels per group times filter taps) over which a launch with fewer k
// tiles than a fold, and at least one workgroup per compute unit, still gains from clusters; see
// launch_clustered().
inline constexpr long long min_cluster_reduction = 2048;

// How the weight tile of a later filter tap is prefetched in the main loop.
enum class WeightPrefetch
{
    none,    // no prefetch
    local,   // every workgroup prefetches the whole tile
    cluster, // the workgroups of the weight multicast mask share the prefetch rounds of the tile
};
// Experiment switch; prefetch is off by default as local prefetch decreased performance.
inline constexpr WeightPrefetch weight_prefetch = WeightPrefetch::none;
// Waves per workgroup that issue the cluster prefetch, out of the 4 waves of wave rank 0.
inline constexpr int weight_prefetch_waves = 4;
static_assert(1 <= weight_prefetch_waves && weight_prefetch_waves <= 4);

// Position of this thread block in the problem: the element offsets of the block's output tile.
// tile_h and tile_w are in the coordinates of the output phases ph and pw (see "Dilation").
struct TileOrigin
{
    int tile_n, tile_g, tile_h, tile_w, tile_k;
    AxisPiece ph, pw;
};

// The part of the input that the block's output tile reads. h0/w0 are the (clamped) input
// coordinates of its first input pixel; h0_adj/w0_adj are the number of leading ring rows / padded
// columns that lie in the zero padding.
struct InputWindow
{
    int h0, w0;
    int h0_adj, w0_adj;
    // Does the window contribute nonzeros?
    bool is_nonzero = true;
    // Is the window tile part of the output tensor?
    bool is_in_bounds = true;
    // Workgroup masks for multicast
    uint16_t in_wg_mask = 0, wei_wg_mask = 0;
    // Position of this workgroup among the members of wei_wg_mask, and their number; a workgroup
    // without weight multicast is its only member. Used to split the weight prefetch.
    int wei_pf_rank = 0, wei_pf_members = 1;
};

// Implementation of the direct NHWC convolution for CDNA5. The kernel is split into three phases
// that the caller runs in order:
//
//   prologue()  - zero the LDS columns that TDM will not write, set up the TDM descriptors and
//                 issue the pre-load of the first channel tile.
//   main_loop() - loop over channel tiles and filter taps, overlapping TDM loads, LDS reads and
//                 WMMA. Accumulates into c_acc.
//   epilogue()  - convert the accumulators, stage them through LDS and store them to global
//                 memory.
template <Config cfg, hipconv::DataType DT>
class Conv2dDirectNhwc
{
public:
    using T = ToType<DT>;

    static constexpr auto tiles = cfg.tiles();

    static constexpr auto jcfg         = JConfig{.th          = cfg.tile_size_h,
                                                 .tn          = cfg.tile_size_n,
                                                 .tw          = cfg.tile_size_w,
                                                 .wmma_size_j = cfg.wmma_size_j,
                                                 .tiles_j     = cfg.tiles_j};
    using j_to_hnw                     = JToHNW<jcfg>;
    static constexpr auto reg_stride_j = jcfg.reg_stride_j();
    static_assert(reg_stride_j * cfg.wmma_size_j * cfg.tiles_j ==
                  cfg.tile_size_n * cfg.tile_size_h * cfg.tile_size_w);

    static constexpr auto reg_stride_k    = cfg.wmma_size_k * cfg.tiles_k;
    static constexpr auto reg_tiles_j     = reg_stride_j;
    static constexpr auto reg_tiles_k     = cfg.tile_size_k / reg_stride_k;
    static constexpr auto c_parts         = cfg.tile_size_c / (cfg.reg_tiles_c * cfg.wmma_size_c);
    static constexpr auto tile_size_w_pad = cfg.tile_size_w + (cfg.kw - 1);
    // TF32 is stored as fp32 and split into a (big, small) bf16 pair on the way into the MMA.
    static constexpr bool is_tf32 = DT == hipconv::DataType::tf32;
    static constexpr bool is_fp32 = DT == hipconv::DataType::fp32;
    static constexpr auto data_fmt =
        is_fp32 ? bunnies::fpfmt::e8m23
                : (is_tf32 ? bunnies::fpfmt::e8m10
                           : (DT == hipconv::DataType::bf16 ? bunnies::fpfmt::e8m7
                                                            : bunnies::fpfmt::e5m10));
    static constexpr auto compute_fmt = is_tf32 ? bunnies::fpfmt::e8m10_e8m7x2split : data_fmt;
    static constexpr bool is_dgrad    = cfg.direction == hipconv::Direction::Dgrad;
    // Unrolling the s-loop over the kw taps pays for 16-bit types. A tf32 tap issues three times
    // as many WMMAs (big/small split), so unrolling it bloats the loop body ~3x and spills.
    static constexpr int s_unroll = is_tf32 ? 1 : cfg.kw;
    using in_ds_load_inst         = arch::ds_load_b128;
    // Dgrad keeps the weights k-major in LDS, so the transpose happens on the register read.
    // ds_load_tr16_b128 shuffles 16-bit lanes and has no 32-bit sibling, so tf32 and fp32 gather
    // the operand one element per round with ds_load_b32 instead. Fprop is c-major either way: a
    // round covers a contiguous 16B channel run with ds_load_b128 for every data type.
    using wei_ds_load_inst = std::conditional_t<
        is_dgrad,
        std::conditional_t<is_tf32 || is_fp32, arch::ds_load_b32, arch::ds_load_tr16_b128>,
        in_ds_load_inst>;

    static_assert(c_parts * cfg.reg_tiles_c * cfg.wmma_size_c == cfg.tile_size_c,
                  "tile_size_c must be divisible by the product of reg_tiles_c and wmma_size_c");
    // The tile sizes are chosen per element width (see config_table.hpp), so a config may only
    // be instantiated with the width it was sized for.
    static_assert(cfg.elem_bytes == sizeof(T),
                  "config elem_bytes must match the element width it is instantiated with");

    using mat_a = arch::matrix<data_fmt, cfg.wmma_size_k, cfg.wmma_size_c, bunnies::use::A>;
    using mat_b = arch::matrix<data_fmt, cfg.wmma_size_c, cfg.wmma_size_j, bunnies::use::B>;
    using mat_a_compute =
        arch::matrix<compute_fmt, cfg.wmma_size_k, cfg.wmma_size_c, bunnies::use::A>;
    using mat_b_compute =
        arch::matrix<compute_fmt, cfg.wmma_size_c, cfg.wmma_size_j, bunnies::use::B>;
    using mat_c_acc =
        arch::matrix<bunnies::fpfmt::e8m23, cfg.wmma_size_k, cfg.wmma_size_j, bunnies::use::Acc>;
    using mat_c = arch::matrix<data_fmt, cfg.wmma_size_k, cfg.wmma_size_j, bunnies::use::Acc>;
    using rt_a  = bunnies::reg_tile<mat_a, reg_tiles_k, cfg.reg_tiles_c>;
    using rt_a_compute = bunnies::reg_tile<mat_a_compute, reg_tiles_k, cfg.reg_tiles_c>;
    using rt_b         = bunnies::reg_tile<mat_b, cfg.reg_tiles_c, reg_tiles_j>;
    using rt_b_compute = bunnies::reg_tile<mat_b_compute, cfg.reg_tiles_c, reg_tiles_j>;
    using rt_c_acc     = bunnies::reg_tile<mat_c_acc, reg_tiles_k, reg_tiles_j>;

    // No good reason to choose different padding values, so assert.
    static_assert(cfg.tile_size_c_pad_amount == 4);
    static_assert(cfg.tiles_k * cfg.tile_size_k_pad_amount == 8);

    static constexpr int num_buf           = 2;
    static constexpr int c_pad_amount_item = cfg.tile_size_c_pad_amount * 4 / sizeof(T);
    static constexpr int k_pad_amount_item = cfg.tile_size_k_pad_amount * 4 / sizeof(T);

    // Fprop
    // =====
    // The weights tensor is stored in LDS as
    // tiles_k x tile_size_k / tiles_k x num_buf x tile_size_c
    // tensor in row-major format. Double-buffering is employed to hide latency. The buffers are
    // interleaved and padded, meaning the following order:
    //             0...tile_size_c-1                  : Channels of buffer 0, k=0
    //   tile_size_c...2*tile_size_c-1                : Channels of buffer 1, k=0
    // 2*tile_size_c...2*tile_size_c+c_pad_amount_item: Padding
    // Continue with channels of buffer 0 with k=1.
    // ...
    // Padding is added to avoid LDS bank conflicts.
    //
    // Moreover, note that for tile_size_k = 256 and tile_size_c = 128, the buffer interleaving
    // spreads out values across two vertical banks. That is, to store one buffer we need
    // 256*128*2 = 64k bytes, so the whole buffer lies in a single vertical bank.
    // With interleaving, we need 128k bytes and one half of a buffer gets pushed to another
    // vertical bank. Therefore we can read the halves without vertical bank conflict.
    //
    // Dgrad
    // =====
    // We keep the same logical tensor shape, but choose the strides such that modes are ordered as
    // following (from slowest varying to fastest varying):
    //
    // tile_size_c, tiles_k, num_buf, tile_size_k / tiles_k
    //
    // The weird layout is chosen, because the number of bits in the TDM pad_amount field is quite
    // limited. We therefore have to split tile_size_k to be able to directly write the layout via
    // TDM. Padding is added after num_buf * (tile_size_k / tiles_k) items, so with tiles_k = 2 we
    // add the padding twice, giving 8 dwords of padding between rows, the optimal value for
    // ds_read_tr16_b128.
    static constexpr auto wei_lds_shape = Kpart(cfg.tiles_k) +
                                          Kblock(cfg.tile_size_k / cfg.tiles_k) + Buf(num_buf) +
                                          Cpad(cfg.tile_size_c);
    static constexpr auto wei_lds_stride = [] {
        if constexpr(is_dgrad)
        {
            constexpr auto buf_stride  = Kblock(wei_lds_shape).get();
            constexpr auto part_stride = num_buf * buf_stride + k_pad_amount_item;
            constexpr auto c_stride    = part_stride * Kpart(wei_lds_shape).get();
            return Kpart(part_stride) + Kblock(1) + Buf(buf_stride) + Cpad(c_stride);
        }

        constexpr auto buf_stride  = Cpad(wei_lds_shape).get();
        constexpr auto k_stride    = Buf(wei_lds_shape).get() * buf_stride + c_pad_amount_item;
        constexpr auto part_stride = Kblock(wei_lds_shape).get() * k_stride;
        return Kpart(part_stride) + Kblock(k_stride) + Buf(buf_stride) + Cpad(1);
    }();
    static constexpr int wei_lds_size =
        is_dgrad ? Cpad(wei_lds_shape).get() * Cpad(wei_lds_stride).get()
                 : Kpart(wei_lds_shape).get() * Kpart(wei_lds_stride).get();

    // The input rows form one stream across the channel tiles, held in a ring of tile_size_h_ring
    // slots: row t of the stream (channel tile t / rows_per_c_tile) lives in slot
    // t % tile_size_h_ring. Tap r frees the rows before it, so the ring runs ahead into the next
    // channel tile. If the ring holds two whole tiles (stream_whole_tiles), the next tile is loaded
    // in one op while the current one is computed. Otherwise the rows go out at the top of a tile:
    // the exposed rows (waited on), the halo (waited on after tap 0) and the ring ahead; only the
    // slots for the next tile's first tap are refilled early (stream_early_tap).
    static constexpr int in_loader_j = 0;
    // Without stream_whole_tiles: the second input wave. A wave's TDM ops issued back to back can
    // wait on each other, so the general ring's ops alternate between in_loader_j and in_ahead_j.
    // Both waves keep the same stream position and issue every other op (see issue_input_op).
    static constexpr int in_ahead_j      = 1;
    static constexpr int rows_per_c_tile = cfg.tile_size_h + cfg.kh - 1;

    // The input tensor is stored in LDS as
    // tile_size_h_ring x tile_size_n x tile_size_w_pad x tile_size_c
    // tensor in row-major format, with c_pad_amount_item items of padding after the channels of
    // every pixel to avoid LDS bank conflicts.
    //
    // The strides do not depend on the ring size, which is derived from the h stride, so they are
    // laid out from the shape of one ring row and the ring is added after.
    static constexpr auto in_lds_row_shape =
        Nblock(cfg.tile_size_n) + Wpad(tile_size_w_pad) + Cpad(cfg.tile_size_c);
    static constexpr auto in_lds_stride = [] {
        constexpr int w_stride = Cpad(in_lds_row_shape).get() + c_pad_amount_item;
        constexpr int n_stride = w_stride * Wpad(in_lds_row_shape).get();
        constexpr int h_stride = n_stride * Nblock(in_lds_row_shape).get();
        return Hring(h_stride) + Nblock(n_stride) + Wpad(w_stride) + Cpad(1);
    }();
    // LDS left for the input next to the weights, and the extra columns an op that writes whole
    // rows from column w0_adj on may write past its last row.
    static constexpr int in_lds_avail =
        static_cast<int>(arch::lds_bytes / sizeof(T)) - wei_lds_size;
    static constexpr int in_spill_size =
        std::min(cfg.max_px, tile_size_w_pad) * Wpad(in_lds_stride).get();
    // With several images per tile the spill is always reserved behind the ring. An op writes the
    // images of its rows back to back, so a row written without the spill (tile_dim1 cut by
    // w0_adj) would no longer land at the image stride.
    static constexpr int in_lds_avail_ring =
        in_lds_avail - (cfg.tile_size_n > 1 ? in_spill_size : 0);
    // The ring holds two whole channel tiles. Then it is a double buffer stacked along h, and
    // every channel tile is loaded by one op with a fixed descriptor (see issue_input_tile). If the
    // spill fits behind the ring as well (stream_tile_spill), that op never has to be split.
    static constexpr bool stream_whole_tiles =
        2 * rows_per_c_tile * Hring(in_lds_stride).get() <= in_lds_avail_ring;
    static constexpr bool stream_tile_spill =
        stream_whole_tiles &&
        2 * rows_per_c_tile * Hring(in_lds_stride).get() + in_spill_size <= in_lds_avail;
    // The spill is reserved behind the ring, so no op has to be split.
    static constexpr bool stream_ring_spill = cfg.tile_size_n > 1 || stream_tile_spill;
    static constexpr int tile_size_h_ring =
        std::min(2 * rows_per_c_tile, in_lds_avail_ring / Hring(in_lds_stride).get());
    static_assert(tile_size_h_ring >= rows_per_c_tile,
                  "the whole channel tile must be resident from tap 1 on");
    // The rows of a channel tile's first tap the ring cannot load ahead at the top of the tile
    // before, and the tap of that tile from which their slots are free (0 if none).
    static constexpr int stream_exposed_rows =
        std::max(0, rows_per_c_tile + cfg.tile_size_h - tile_size_h_ring);
    static constexpr int stream_early_tap = std::min(stream_exposed_rows, cfg.kh - 1);
    static constexpr auto in_lds_shape    = Hring(tile_size_h_ring) + in_lds_row_shape;
    // An op spills only into the next ring slot, or past the last one into the spill if it is
    // reserved (see issue_input_op and issue_input_tile).
    static constexpr int in_lds_size = Hring(in_lds_shape).get() * Hring(in_lds_stride).get() +
                                       (stream_ring_spill ? in_spill_size : 0);

    static constexpr int tile_size_k_out =
        cfg.tile_size_k + cfg.tile_size_k_pad_out * 4 / sizeof(T);
    static constexpr int out_lds_size =
        cfg.tile_size_n * cfg.tile_size_h * cfg.tile_size_w * tile_size_k_out;

    // Number of elements of shared memory the caller must provide. The weights, the input and the
    // output staging buffer share the same storage; the latter is only used after the main loop.
    static constexpr int lds_size = std::max(wei_lds_size + in_lds_size, out_lds_size);
    static_assert(lds_size * sizeof(T) <= arch::lds_bytes, "tile config exceeds the LDS");

private:
    // Global input (n, h, w, g, c) and weights (g, k, r, s, c) views. Dgrad transposes k and c of
    // the weights.
    using in_view_t      = bunnies::named_view<std::tuple<N, H, W, G, C>, const T*>;
    using wei_view_t     = bunnies::named_view<std::tuple<G, K, R, S, C>, const T*>;
    using in_mode_order  = bunnies::mode_order<C, G, W, H, N>;
    using wei_mode_order = std::conditional_t<is_dgrad,
                                              bunnies::mode_order<K, S, R, C, G>,
                                              bunnies::mode_order<C, S, R, K, G>>;
    using in_lds_view_t =
        decltype(bunnies::named_view(std::declval<T*>(), in_lds_shape, in_lds_stride));
    using wei_lds_view_t =
        decltype(bunnies::named_view(std::declval<T*>(), wei_lds_shape, wei_lds_stride));
    using wei_lds_view_part_t = decltype(std::declval<wei_lds_view_t>().moved_by(Kpart(0)));

    // Map the filter tap (r, s) in iteration order to the tap that is read from memory. Dgrad
    // convolves with the flipped filter.
    static constexpr auto flip_rs(int r, int s) -> std::array<int, 2>
    {
        if constexpr(is_dgrad)
        {
            r = cfg.kh - 1 - r;
            s = cfg.kw - 1 - s;
        }
        return {r, s};
    }

    // Input LDS layout for bunnies::lds_load. Output row h at tap r reads the ring slot
    // (h + r + ring_off) % tile_size_h_ring, where ring_off is the ring slot of the channel tile's
    // first row.
    __device__ __forceinline__ auto in_lds_layout(int r, int s, int part_c, int ring_off) const
    {
        return [this, ring_off, r, s, part_c](int cb, int jb, int c, int j) {
            c += (cfg.reg_tiles_c * part_c + cb) * cfg.wmma_size_c;
            auto const [h, n, w] = j_to_hnw::convert(wave_id_j, jb, j);
            // h + r < rows_per_c_tile and ring_off < tile_size_h_ring, so conditional subtracts
            // suffice for the modulo; a % would be a magic division, redone every channel tile
            // as ring_off moves. They act on the offset, not on the slot: the
            // scalar offset then enters the address through a v_lshl_add_u32, whereas a slot
            // lets the compiler fold the stride multiply into a v_mad_u32 per load (about 2%
            // on 3x3).
            constexpr unsigned ring_size = tile_size_h_ring * Hring(in_lds_stride).get();
            constexpr int subtracts = (rows_per_c_tile + tile_size_h_ring - 1) / tile_size_h_ring;
            unsigned hoffset        = (h + r + ring_off) * Hring(in_lds_stride).get();
#pragma unroll
            for(int i = 0; i < subtracts; ++i)
                hoffset = hoffset >= ring_size ? hoffset - ring_size : hoffset;
            return static_cast<int>(hoffset) + in_lds_view.delta(Nblock(n) + Wpad(w + s) + Cpad(c));
        };
    }

    // Weights LDS layout for bunnies::load_tile: the lane-dependent part (k, c within a block,
    // plus the buffer) and the block-dependent part (kb, cb of part_c), added.
    __device__ __forceinline__ auto wei_lds_layout(int buf, int part_c) const
    {
        const int buf_off = wei_lds_view_part.delta(Buf(buf));
        return [this, buf_off, part_c](int kb, int cb, int k, int c) {
            return wei_lds_view_part.delta(Kblock(k) + Cpad(c)) + buf_off +
                   wei_lds_view_part.delta(Kblock(cfg.wmma_size_k * kb) +
                                           Cpad((cfg.reg_tiles_c * part_c + cb) * cfg.wmma_size_c));
        };
    }

    // Prefetch the weight tile of filter tap (r, s) and channel tile c, according to
    // weight_prefetch. Must only be called from the 4 waves of wave rank 0: wave group 0 is ahead
    // of wave group 1 by one stage.
    __device__ __forceinline__ void prefetch_weights_block(int r, int s, int c) const
    {
        // wei_view is already anchored at tile_k (see set_block).
        auto base = wei_view(R(r) + S(s) + C(c));
        // Prefetch into the SE-level cache. A cluster is guaranteed to be scheduled on a single SE,
        // so a slice prefetched by one member of the cluster serves all members.
        using pf_inst =
            arch::prefetch_gvs<arch::make_prefetch_flags<arch::scope::SE, arch::th::RT, true>()>;
        const auto& wei_stride = wei_view.stride();

        constexpr int rows   = is_dgrad ? cfg.tile_size_c : cfg.tile_size_k;
        constexpr int cols   = is_dgrad ? cfg.tile_size_k : cfg.tile_size_c;
        const int64_t stride = is_dgrad ? C(wei_stride).get() : K(wei_stride).get();
        constexpr auto pf_cfg =
            bunnies::prefetch_config{.rows = rows, .cols = cols, .num_waves = 4};

        if constexpr(weight_prefetch == WeightPrefetch::local)
        {
            bunnies::prefetch_matrix<pf_inst, pf_cfg>(wave_id, base, stride);
        }
        else if constexpr(weight_prefetch == WeightPrefetch::cluster)
        {
            // The members of the weight multicast mask load the same tile, so they share the
            // prefetch rounds, together with weight_prefetch_waves waves each. The rank varies
            // fastest, so that every member gets the same share of the rounds.
            if(wave_id < weight_prefetch_waves)
                bunnies::prefetch_matrix_distributed<pf_inst, pf_cfg>(
                    wave_id * win.wei_pf_members + win.wei_pf_rank,
                    win.wei_pf_members * weight_prefetch_waves,
                    base,
                    stride);
        }
    }

    // The number of rows an op writes and the number of them in the image. One image
    // per tile makes the rows dimension 2 of the op; several make it dimension 3, after the
    // images (see init_tdm).
    __device__ __forceinline__ void set_in_rows(int rows)
    {
        if constexpr(cfg.tile_size_n > 1)
            d2.tile_dim3 = rows;
        else
            d1.tile_dim2 = rows;
    }
    __device__ __forceinline__ void set_in_valid_rows(int rows)
    {
        if constexpr(cfg.tile_size_n > 1)
            d2.set_tensor_dim3(rows);
        else
            d2.set_tensor_dim2(rows);
    }

    // Issue one TDM op for the input stream rows from in_next_row up to last_row; returns whether
    // this wave issued it. Both input waves call this for every op to keep their stream positions
    // in sync and issue every other op. An op covers consecutive rows while they share a channel
    // tile, do not wrap around the ring and are all in or all out of the top zero padding.
    //
    // The w0_adj OOB columns at the end of a row spill into the next slot's leading columns, which
    // are zero (see prologue()). The last slot has no successor: without stream_ring_spill its row
    // is written on its own, without the spill.
    __device__ __forceinline__ bool issue_input_op(int last_row)
    {
        last_row = std::min(last_row, in_last_row);
        if(in_next_row > last_row)
            return false;
        const int v    = in_next_v;
        const int slot = in_next_slot;
        const int h    = v - win.h0_adj;
        const int c    = in_next_c;
        int rows =
            std::min({last_row - in_next_row + 1, rows_per_c_tile - v, tile_size_h_ring - slot});
        if(h < 0)
            rows = std::min(rows, -h);
        // Without the spill behind the ring, a row in its last slot is written on its own.
        const bool last_slot_alone =
            !stream_ring_spill && win.w0_adj > 0 && slot + rows == tile_size_h_ring;
        if(last_slot_alone && rows > 1)
            --rows;
        const bool emit = (in_next_op & 1) == (wave_id_j == in_ahead_j);
        ++in_next_op;
        if(emit)
        {
            if constexpr(!stream_ring_spill)
                d1.tile_dim1 =
                    last_slot_alone && rows == 1 ? tile_size_w_pad - win.w0_adj : tile_size_w_pad;
            const int valid = h < 0 ? 0 : std::clamp(hi - win.h0 - h, 0, rows);
            if(valid > 0)
            {
                d0.set_global_addr(in_view(H(h) + C(c)));
                d1.set_tensor_dim0(c_per_group - c);
                set_in_valid_rows(valid);
            }
            else
            {
                d1.set_tensor_dim0(0);
            }
            set_in_rows(rows);
            d0.set_lds_addr(in_lds_view(Hring(slot) + Wpad(win.w0_adj)));
            arch::tensor_load_to_lds(d0, d1, d2, d3, d4);
        }
        // An op ends at the latest at the end of its channel tile and of the ring.
        in_next_row += rows;
        in_next_v += rows;
        if(in_next_v == rows_per_c_tile)
        {
            in_next_v = 0;
            in_next_c += cfg.tile_size_c;
        }
        in_next_slot += rows;
        if(in_next_slot == tile_size_h_ring)
            in_next_slot = 0;
        return emit;
    }

    // Issue ops until every row up to last_row is issued; returns how many of them
    // this wave issued.
    __device__ __forceinline__ int issue_input_rows(int last_row)
    {
        last_row = std::min(last_row, in_last_row);
        int ops  = 0;
#pragma nounroll
        while(in_next_row <= last_row)
            ops += issue_input_op(last_row);
        return ops;
    }

    // stream_whole_tiles: load the channel tile at channel offset c into the ring half at slot
    // base. Its rows below h0_adj are in the zero padding and were zeroed in prologue(); the op
    // loads the others, the valid-row count cutting off those past the image, and spills as in
    // issue_input_op. The descriptor is set up in init_tdm().
    //
    // Without stream_tile_spill the upper half ends at the end of the ring, with nothing behind
    // it to spill into: there, if w0_adj > 0, the last row is split off and written on its own
    // without the spill, as in issue_input_op. That takes left padding, which the filters that
    // lack the room (kw == 1) do not have in practice.
    __device__ __forceinline__ void issue_input_tile(int c, int base)
    {
        const int h0_adj = win.h0_adj;
        const int w0_adj = win.w0_adj;
        d0.set_global_addr(in_view(C(c)));
        d1.set_tensor_dim0(c_per_group - c);
        d0.set_lds_addr(in_lds_view(Hring(base + h0_adj) + Wpad(w0_adj)));
        if constexpr(!stream_tile_spill)
        {
            if(w0_adj > 0 && base > 0)
            {
                const int rows  = rows_per_c_tile - h0_adj;
                const int valid = std::min(hi - win.h0, rows);
                if(rows > 1)
                {
                    set_in_rows(rows - 1);
                    set_in_valid_rows(std::min(valid, rows - 1));
                    arch::tensor_load_to_lds(d0, d1, d2, d3, d4);
                }
                // The last row, in the image if valid covers it.
                d0.set_global_addr(in_view(H(rows - 1) + C(c)));
                d1.set_tensor_dim0(valid == rows ? c_per_group - c : 0);
                d0.set_lds_addr(in_lds_view(Hring(base + h0_adj + rows - 1) + Wpad(w0_adj)));
                d1.tile_dim1 = tile_size_w_pad - w0_adj;
                set_in_rows(1);
                set_in_valid_rows(1);
                arch::tensor_load_to_lds(d0, d1, d2, d3, d4);
                d1.tile_dim1 = tile_size_w_pad;
                set_in_rows(rows);
                set_in_valid_rows(valid);
                return;
            }
        }
        arch::tensor_load_to_lds(d0, d1, d2, d3, d4);
    }

    // Program the TDM descriptors d0, d1 and d2 of this wave: CU0 loads the input tensor and CU1
    // the weights tensor; all other waves do not issue TDM loads.
    __device__ __forceinline__ void init_tdm()
    {
        const int h0_adj      = win.h0_adj;
        const int w0_adj      = win.w0_adj;
        const int in_wg_mask  = win.in_wg_mask;
        const int wei_wg_mask = win.wei_wg_mask;
        const int tile_k      = blk.tile_k;

        d1.data_size = bunnies::ilog2(sizeof(T));
        // The input waves (in_loader_j, and in_ahead_j for the general ring) load every input row
        // with whole-row ops.
        if(wave_id_k == 0 &&
           (wave_id_j == in_loader_j || (!stream_whole_tiles && wave_id_j == in_ahead_j)))
        {
            // CU 0 loads the input tensor
            //
            // The initial offset tile_w-px may be negative. In the following we let tile_w=0 and
            // px=1: We would need to start reading at w=-1 but cannot as TDM does not have
            // negative OOB checks. Instead, we start reading at w=0 but start writing to LDS at
            // w0_adj=1. We have tile_dim_1 = tile_size_w_pad, hence the write slightly "leaks" into
            // the next row of the image. That is, w0_adj rows are written to h+1. That behaviour is
            // intended, as with setting tensor_dim1 = tile_size_w_pad - w0_adj we ensure that the
            // first w0 rows of h+1 are correctly initialized with zeros. The leading w0_adj columns
            // of every ring slot are set to zero in the prologue of the kernel, and the spill of
            // the ring's last slot goes behind the ring or is avoided (see issue_input_op).
            d1.tile_dim0 = cfg.tile_size_c;
            arch::configure_padding<sizeof(T), Cpad(in_lds_shape).get(), Wpad(in_lds_stride).get()>(
                d1);

            d1.set_tensor_dim0(c_per_group);

            d0.set_global_addr(in_view.offset());
#ifndef __gfx1250_strict__
            d1.workgroup_mask = in_wg_mask;
#endif

            const auto& in_shape  = in_view.shape();
            const auto& in_stride = in_view.stride();
            // w0_adj < tile_size_w_pad if win.is_nonzero
            d1.set_tensor_dim1(
                std::min(W(in_shape).get(), static_cast<int64_t>(tile_size_w_pad - w0_adj)));
            d1.set_tensor_stride1(W(in_stride).get());
            d1.tile_dim1 = Wpad(in_lds_shape).get();

            // Ops cover whole rows: (c, w, h) or, with several images, (c, w, n, h). The row
            // counts are set per op (set_in_rows).
            if constexpr(cfg.tile_size_n > 1)
            {
                d2.set_tensor_dim2(N(in_shape).get());
                d1.set_tensor_stride2(N(in_stride).get());
                d1.tile_dim2 = Nblock(in_lds_shape).get();
                d2.set_tensor_stride3(H(in_stride).get());
            }
            else
            {
                d1.set_tensor_stride2(H(in_stride).get());
            }
            if constexpr(stream_whole_tiles)
            {
                // One op per channel tile: its rows from h0_adj on, written with the spill (the
                // full tile_dim1). is_nonzero leaves at least one of them in the image.
                set_in_rows(rows_per_c_tile - h0_adj);
                set_in_valid_rows(std::min(hi - win.h0, rows_per_c_tile - h0_adj));
            }
            d0.set_lds_addr(in_lds_view(Wpad(w0_adj)));
        }
        else if(wave_id_k == 1 && wave_id_j == 0)
        {
            const auto& wei_shape  = wei_view.shape();
            const auto& wei_stride = wei_view.stride();
            // CU 1 loads the weights tensor
            const int k0        = tile_k;
            auto const [r1, s1] = flip_rs(0, 0);
            d0.set_global_addr(wei_view(R(r1) + S(s1)));
#ifndef __gfx1250_strict__
            d1.workgroup_mask = wei_wg_mask;
#endif
            if constexpr(is_dgrad)
            {
                d1.tile_dim0 = cfg.tile_size_k;
                d1.tile_dim1 = cfg.tile_size_c;
                // Add padding every tile_size_k / tiles_k
                arch::configure_padding<sizeof(T),
                                        Kblock(wei_lds_shape).get(),
                                        Kpart(wei_lds_stride).get()>(d1);
                d1.set_tensor_dim0(K(wei_shape).get());
                d1.set_tensor_dim1(C(wei_shape).get());
                d1.set_tensor_stride1(C(wei_stride).get());
            }
            else
            {
                d1.tile_dim0 = cfg.tile_size_c;
                d1.tile_dim1 = cfg.tile_size_k;
                arch::configure_padding<sizeof(T),
                                        Cpad(wei_lds_shape).get(),
                                        Kblock(wei_lds_stride).get()>(d1);
                d1.set_tensor_dim0(C(wei_shape).get());
                d1.set_tensor_dim1(K(wei_shape).get());
                d1.set_tensor_stride1(K(wei_stride).get());
            }
            d0.set_lds_addr(wei_lds_view.offset());
        }
        else
        {
            d0.count = 0;
        }
    }

public:
    // The tile this thread block works on is not set yet: call set_block() before prologue().
    // filter_h x filter_w is the filter of the weights tensor, which is larger than cfg.kh x cfg.kw
    // in a tap class of a strided convolution (see set_block).
    __device__ __forceinline__ Conv2dDirectNhwc(T* lds,
                                                const T* in,
                                                const T* wei,
                                                T* out,
                                                int batch_size,
                                                int groups,
                                                int c_per_group,
                                                int k_per_group,
                                                int hi,
                                                int wi,
                                                int ho,
                                                int wo,
                                                int filter_h = cfg.kh,
                                                int filter_w = cfg.kw)
        : lds(lds)
        , out(out)
        , batch_size(batch_size)
        , groups(groups)
        , c_per_group(c_per_group)
        , k_per_group(k_per_group)
        , hi(hi)
        , ho(ho)
        , wo(wo)
        , wave_id(bunnies::wave_id())
        , wave_id_k(__builtin_amdgcn_readfirstlane(wave_id % cfg.tiles_k))
        , wave_id_j(__builtin_amdgcn_readfirstlane(wave_id / cfg.tiles_k))
        , wave_rank(__builtin_amdgcn_readfirstlane(wave_id / bunnies::mi400_info::simds_per_wgp))
        , blk{}
        , win{}
        , in_base(
              bunnies::make_named_memref(in,
                                         N(batch_size) + H(hi) + W(wi) + G(groups) + C(c_per_group),
                                         in_mode_order{}))
        , wei_base(bunnies::make_named_memref(wei,
                                              G(groups) + K(k_per_group) + R(filter_h) +
                                                  S(filter_w) + C(c_per_group),
                                              wei_mode_order{}))
        , in_view(in_base)
        , wei_view(wei_base)
        , in_lds_view(bunnies::named_view(lds + wei_lds_size, in_lds_shape, in_lds_stride))
        , wei_lds_view(bunnies::named_view(lds, wei_lds_shape, wei_lds_stride))
        , wei_lds_view_part(wei_lds_view.moved_by(Kpart(wave_id_k)))
    {
    }

    // Does the input window of the tile at origin contribute nonzeros? In the coordinates of its
    // phases, with their padding (see "Dilation"). A phase whose input subgrid is empty (fewer
    // inputs than the dilation) reads nothing.
    __device__ __forceinline__ bool window_is_nonzero(const TileOrigin& origin) const
    {
        return tile_window_nonzero(origin.ph, cfg.tile_size_h, origin.tile_h) &&
               tile_window_nonzero(origin.pw, cfg.tile_size_w, origin.tile_w);
    }

    // Is the tile at origin part of the output tensor?
    __device__ __forceinline__ bool tile_is_in_bounds(const TileOrigin& origin) const
    {
        return origin.tile_n < batch_size && origin.tile_g < groups &&
               origin.tile_h < origin.ph.out.size && origin.tile_w < origin.pw.out.size &&
               origin.tile_k < k_per_group;
    }

    // The view v of a tensor whose h and w modes are HM and WM, restricted to the subgrids h and w
    // of those axes.
    template <typename HM, typename WM, typename View>
    __device__ __forceinline__ static View subgrid_view(const View& v, Subgrid h, Subgrid w)
    {
        return v.subgrid(HM(h.offset), h.step, h.size).subgrid(WM(w.offset), w.step, w.size);
    }

    // Restrict the input to the subgrids h and w, before set_block: a fprop along an axis of a
    // common factor of its stride and dilation is the convolution of that subgrid (see "Stride
    // dividing the dilation").
    __device__ __forceinline__ void decimate_input(Subgrid h, Subgrid w)
    {
        in_base = subgrid_view<H, W>(in_base, h, w);
    }

    // Restrict the output to the subgrids h and w, before set_block: the dgrad of such an axis
    // writes that subgrid of dx, and the rest of dx is zero. The output subgrids of the tile's
    // phases lie within it (compose).
    __device__ __forceinline__ void decimate_output(Subgrid h, Subgrid w)
    {
        out_dec_h = h;
        out_dec_w = w;
    }

    // Replace the tile this thread block works on, and derive the input window it reads from the
    // padding of its pieces (see "Dilation", "Stride" and "Strided dgrad"). The input, output and
    // weights views are the subgrids of the origin's pieces, and are anchored at the tile and the
    // window, so they are rebuilt as well. masks are the TDM multicast masks of this thread block,
    // as computed by make_multicast_masks(). Must be called before prologue(), which programs the
    // TDM descriptors from them.
    __device__ __forceinline__ void set_block(const TileOrigin& origin, const MulticastMasks& masks)
    {
        blk          = origin;
        hi           = origin.ph.in.size;
        dil_h        = origin.ph.out.step;
        dil_w        = origin.pw.out.step;
        const int py = origin.ph.pad;
        const int px = origin.pw.pad;

        // When h0 is negative we add -h0 to start at h=0. Same for w0.
        win.h0     = blk.tile_h - py;
        win.w0     = blk.tile_w - px;
        win.h0_adj = std::max(0, -win.h0);
        win.w0_adj = std::max(0, -win.w0);
        win.h0 += win.h0_adj;
        win.w0 += win.w0_adj;
        win.is_nonzero = window_is_nonzero(origin);
        // When is_nonzero = true, then
        // w0 = tile_w - pad_w
        //    >= max(0, pad_w-(kw-1)) - (tile_size_w - 1) - pad_w
        // Let 0 <= pad_w <= kw-1, then
        //      w0 >= -(tile_size_w - 1) - (kw-1)
        // Let pad_w > kw-1, then
        //      w0 >= pad_w-(kw-1) - (cfg.tile_size_w - 1) - pad_w
        //         =  -(kw-1) - (tile_size_w - 1)
        // Hence,
        // w0 >=  -(kw-1) - (tile_size_w - 1)
        // and thus
        // 0 <= w0_adj <= (tile_size_w - 1) + (kw-1) < tile_size_w_pad
        // Likewise, it follows
        // 0 <= h0_adj <= (tile_size_h - 1) + (kh-1)

        win.is_in_bounds = tile_is_in_bounds(origin);

        in_view = subgrid_view<H, W>(in_base, origin.ph.in, origin.pw.in)
                      .moved_by(N(blk.tile_n) + H(win.h0) + W(win.w0) + G(blk.tile_g));
        wei_view = subgrid_view<R, S>(wei_base, origin.ph.taps, origin.pw.taps)
                       .moved_by(G(blk.tile_g) + K(blk.tile_k));

        win.in_wg_mask  = masks.in;
        win.wei_wg_mask = masks.wei;

        // Same cluster id convention as make_multicast_masks: cluster i holds workgroups
        // [i * cluster_size, (i + 1) * cluster_size) of the 1-D grid.
        const unsigned cluster_id = blockIdx.x % cluster_size;
        const unsigned wei_mask   = masks.wei;
        win.wei_pf_rank           = wei_mask ? popcount(wei_mask & ((1u << cluster_id) - 1)) : 0;
        win.wei_pf_members        = wei_mask ? popcount(wei_mask) : 1;
    }

public:
    // Zero the LDS columns TDM does not write, program the TDM descriptors and start loading the
    // first channel tile.
    __device__ __forceinline__ void prologue()
    {
        if(!win.is_nonzero || !win.is_in_bounds)
            return;
        const int lane   = bunnies::lane_id();
        const int w0_adj = win.w0_adj;

        init_tdm();

        // The weights loader pre-loads the first weights, the input waves the first channel tile.
        if(wave_id_k == 1 && wave_id_j == 0)
            arch::tensor_load_to_lds(d0, d1, d2, d3, d4);
        if constexpr(stream_whole_tiles)
        {
            if(wave_id_k == 0 && wave_id_j == in_loader_j)
            {
                // The zero padding rows of both ring halves are never loaded: zero them once, by
                // ops with every access OOB.
                if(win.h0_adj > 0)
                {
                    set_in_rows(win.h0_adj);
                    d1.set_tensor_dim0(0);
                    for(int base = 0; base < tile_size_h_ring; base += rows_per_c_tile)
                    {
                        d0.set_lds_addr(in_lds_view(Hring(base) + Wpad(win.w0_adj)));
                        arch::tensor_load_to_lds(d0, d1, d2, d3, d4);
                    }
                    set_in_rows(rows_per_c_tile - win.h0_adj);
                }
                issue_input_tile(0, 0);
            }
        }
        else
        {
            if(wave_id_k == 0 && (wave_id_j == in_loader_j || wave_id_j == in_ahead_j))
            {
                in_last_row = divup(c_per_group, cfg.tile_size_c) * rows_per_c_tile - 1;
                issue_input_rows(rows_per_c_tile - 1);
            }
        }

        // The streamed rows are written from column w0_adj on, so the leading w0_adj columns
        // of every ring slot stay zero once they are zeroed here: the only other writes to
        // them are the zeros an op spills past the end of its rows (see issue_input_op), so
        // the ops above may land before or after these stores.
        constexpr int line_size = cfg.tile_size_c;
        static_assert(line_size % arch::wave_size == 0);
        constexpr int BytesPerLane =
            std::min(16, static_cast<int>(line_size / arch::wave_size * sizeof(T)));
        constexpr int ItemsPerLane = BytesPerLane / sizeof(T);
        __attribute__((ext_vector_type(BytesPerLane / sizeof(uint32_t)))) uint32_t zero = 0;
        const int lines = tile_size_h_ring * cfg.tile_size_n * w0_adj;
        for(int l = wave_id; l < lines; l += tiles)
        {
            // Slots are n-major within h, so l / w0_adj enumerates (h, n) at stride n_stride.
            auto* in_ptr = in_lds_view.offset() + l / w0_adj * Nblock(in_lds_stride).get() +
                           l % w0_adj * Wpad(in_lds_stride).get() + lane * ItemsPerLane;
#pragma unroll
            for(int c = 0; c < line_size; c += arch::wave_size * ItemsPerLane)
                arch::ds_store<BytesPerLane>::store(in_ptr + c, &zero);
        }

        // The main loop waits for the input at the end of a channel tile, not at its top.
        __builtin_amdgcn_s_wait_tensorcnt(0);
        __syncthreads();
    }

    // Loop over channel tiles and filter taps, accumulating into c_acc.
    __device__ __forceinline__ void main_loop(rt_c_acc& c_acc)
    {
        if(!win.is_nonzero || !win.is_in_bounds)
            return;

        rt_a a;
        rt_a_compute a_compute;
        rt_b b;
        rt_b_compute b_compute;

        // We specialize for CU0 (wave_id_k == 0) and CU1 (wave_id_k == 1)
        auto const inner_conv = [&]<bool IsKTile1>() {
            // Split barrier for 8-wave schedule
            if(wave_rank == 1)
            {
                __builtin_amdgcn_s_barrier();
            }
            __builtin_amdgcn_sched_barrier(0);

            int buf_wei = 0;
            // Stream row of the channel tile's first row, and its ring slot.
            [[maybe_unused]] int stream_row0 = 0;
            [[maybe_unused]] int ring_off    = 0;
            // Ops this wave issued at the top of the tile for its halo rows and ahead into the
            // next tile.
            [[maybe_unused]] int halo_ops  = 0;
            [[maybe_unused]] int ahead_ops = 0;
#pragma nounroll
            for(int c = 0; c < c_per_group; c += cfg.tile_size_c)
            {
                if constexpr(!IsKTile1)
                {
                    // Whatever the previous tile did not carry over of the first tap's rows is
                    // loaded now and waited on: the exposed part of the input load. The halo rows
                    // follow without a wait; they are first read on tap 1. Then, as every row
                    // before this tile is dead, the ring is filled ahead into the next tile.
                    // A ring of two tiles leaves only the last step: the whole tile arrived ahead.
                    // Otherwise both input waves take the steps, issuing every other op.
                    if constexpr(stream_whole_tiles)
                    {
                        const int cnext = c + cfg.tile_size_c;
                        if(wave_id_j == in_loader_j && cnext < c_per_group)
                            issue_input_tile(cnext, rows_per_c_tile - ring_off);
                    }
                    else if(wave_id_j == in_loader_j || wave_id_j == in_ahead_j)
                    {
                        if(issue_input_rows(stream_row0 + cfg.tile_size_h - 1) > 0)
                            __builtin_amdgcn_s_wait_tensorcnt(0);
                        halo_ops  = issue_input_rows(stream_row0 + rows_per_c_tile - 1);
                        ahead_ops = issue_input_rows(stream_row0 + tile_size_h_ring - 1);
                    }
                }
                // Everything loaded ahead was waited on at the end of the previous tile, before
                // its last barrier. Only the exposed rows, just waited on, need one more barrier
                // before tap 0 reads them.
                if constexpr(!stream_whole_tiles && stream_exposed_rows > 0)
                    __builtin_amdgcn_s_barrier();

#pragma nounroll
                for(int r = 0; r < cfg.kh; ++r)
                {
                    const bool is_last_r = r == cfg.kh - 1;
                    if constexpr(!IsKTile1 && stream_early_tap > 0)
                    {
                        // The next tile's first-tap rows the ring could not take at the top of
                        // this tile: row stream_row0 + tile_size_h_ring + i takes the slot of
                        // row stream_row0 + i, which is dead from tap i + 1 on (the rank 1
                        // waves finished their reads of tap i behind the barrier), so they go
                        // out as one op a whole tile before they are read. Rows past tap kh - 1
                        // stay exposed at the top of the next tile.
                        if((wave_id_j == in_loader_j || wave_id_j == in_ahead_j) &&
                           r == stream_early_tap)
                            issue_input_rows(
                                std::min(stream_row0 + rows_per_c_tile + cfg.tile_size_h - 1,
                                         stream_row0 + stream_early_tap + tile_size_h_ring - 1));
                    }
#pragma unroll s_unroll
                    for(int s = 0; s < cfg.kw; ++s)
                    {
                        if constexpr(IsKTile1)
                        {
                            if(wave_id_j == 0)
                            {
                                // Load weights tensor for next (r,s) pair.
                                // If (r,s) == (kh,kw) we load the next c-trip.
                                const int snext = (s + 1);
                                const int rnext = r + snext / cfg.kw;
                                const int c1    = c + (rnext / cfg.kh) * cfg.tile_size_c;
                                const int rem_c = c_per_group - c1;
                                if(rem_c > 0)
                                {
                                    const auto [r1, s1] = flip_rs(rnext % cfg.kh, snext % cfg.kw);
                                    d0.set_global_addr(wei_view(R(r1) + S(s1) + C(c1)));
                                    if constexpr(is_dgrad)
                                    {
                                        d1.set_tensor_dim1(rem_c);
                                    }
                                    else
                                    {
                                        d1.set_tensor_dim0(rem_c);
                                    }
                                    d0.set_lds_addr(wei_lds_view(Buf(buf_wei ^ 1)));
                                    arch::tensor_load_to_lds(d0, d1, d2, d3, d4);
                                }
                            }
                        }

#pragma unroll
                        for(int part_c = 0; part_c < c_parts; ++part_c)
                        {
                            // In order to prevent vertical bank conflicts as much as possible,
                            // we alternate the order in which in and weights are loaded for CU0
                            // and CU1, and we reverse the order in which c parts are
                            // accumulated.
                            if constexpr(IsKTile1)
                            {
                                const int part_c_reversed = c_parts - 1 - part_c;
                                load_tile<in_ds_load_inst>(
                                    b,
                                    in_lds_view.offset(),
                                    in_lds_layout(r, s, part_c_reversed, ring_off));
                                load_tile<wei_ds_load_inst>(
                                    a,
                                    wei_lds_view_part.offset(),
                                    wei_lds_layout(buf_wei, part_c_reversed));
                            }
                            else
                            {
                                load_tile<wei_ds_load_inst>(
                                    a, wei_lds_view_part.offset(), wei_lds_layout(buf_wei, part_c));
                                load_tile<in_ds_load_inst>(
                                    b, in_lds_view.offset(), in_lds_layout(r, s, part_c, ring_off));
                            }

                            if constexpr(weight_prefetch != WeightPrefetch::none)
                            {
                                if(part_c == c_parts / 2 && wave_rank == 0)
                                {
                                    // Prefetch the weights matrix two taps ahead, approximately
                                    // in the middle between two calls to TDM.
                                    const int snext     = (s + 2);
                                    const int rnext     = r + snext / cfg.kw;
                                    const int c1        = c + (rnext / cfg.kh) * cfg.tile_size_c;
                                    const auto [r1, s1] = flip_rs(rnext % cfg.kh, snext % cfg.kw);
                                    prefetch_weights_block(r1, s1, c1);
                                }
                            }
                            if constexpr(is_dgrad)
                            {
                                // Need to drain dscnt, because wave rank 1 runs one barrier
                                // behind wave rank 0, so dscnt must not leak into the next
                                // stage or otherwise LDS might already be overwritten by TDM
                                if(part_c == c_parts - 1)
                                    llvm_amdgcn_s_wait_dscnt(0);
                                __builtin_amdgcn_s_barrier();
                                __builtin_amdgcn_sched_barrier(0);
                                // move after sched_barrier to let VALU and mma overlap
                                tile_cast(a_compute, a);
                                tile_cast(b_compute, b);
                            }
                            else
                            {
                                tile_cast(a_compute, a);
                                tile_cast(b_compute, b);
                                // Need to drain dscnt, cf. comment in "if" branch
                                if(part_c == c_parts - 1)
                                    llvm_amdgcn_s_wait_dscnt(0);
                                __builtin_amdgcn_s_barrier();
                                __builtin_amdgcn_sched_barrier(0);
                            }

                            auto const sync_action = [&] {
                                __builtin_amdgcn_sched_barrier(0);
                                if(part_c == c_parts - 1)
                                {
                                    if(IsKTile1)
                                    {
                                        __builtin_amdgcn_s_wait_tensorcnt(0);
                                    }
                                    else if(s == cfg.kw - 1)
                                    {
                                        // After the last r everyone waits for what was loaded
                                        // ahead into the next channel tile. After tap 0 the
                                        // input waves wait for the halo rows tap 1 reads; they
                                        // were issued at the top of the tile, before the ops
                                        // sent ahead into the next tile, which stay in flight:
                                        // a wave's TDM ops complete in issue order.
                                        if(is_last_r)
                                            __builtin_amdgcn_s_wait_tensorcnt(0);
                                        else if(r == 0 && halo_ops > 0)
                                            arch::s_wait_tensorcnt_at_most<3>(ahead_ops);
                                    }
                                }
                                __builtin_amdgcn_s_barrier_signal(-1);
                                __builtin_amdgcn_sched_barrier(0);
                            };
                            __builtin_amdgcn_s_setprio(1);
                            mma<bunnies::walk_order::gray, bunnies::reuse_priority::c, -1>(
                                c_acc, a_compute, b_compute, c_acc, sync_action);
                            __builtin_amdgcn_s_setprio(0);
                            __builtin_amdgcn_s_barrier_wait(-1);
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        buf_wei ^= 1;
                    }
                }
                stream_row0 += rows_per_c_tile;
                // ring_off < tile_size_h_ring and rows_per_c_tile <= tile_size_h_ring
                ring_off += rows_per_c_tile;
                if(ring_off >= tile_size_h_ring)
                    ring_off -= tile_size_h_ring;
            }
            if(wave_rank == 0)
            {
                __builtin_amdgcn_s_barrier();
            }
            __builtin_amdgcn_sched_barrier(0);
        };

        // Dispatch specialized code paths for CU0 and CU1
        if(wave_id_k == 1)
        {
            inner_conv.template operator()<true>();
        }
        else
        {
            inner_conv.template operator()<false>();
        }

        __builtin_amdgcn_s_wait_tensorcnt(0);
    }

    // Write the accumulated tile to global memory, staged through LDS.
    __device__ __forceinline__ void epilogue(rt_c_acc& c_acc)
    {
        if(!win.is_in_bounds)
            return;

        const int tile_n = blk.tile_n;
        const int tile_g = blk.tile_g;
        const int tile_h = blk.tile_h;
        const int tile_w = blk.tile_w;
        const int tile_k = blk.tile_k;

        __syncthreads();

        auto out_lds_view =
            bunnies::make_named_memref(lds,
                                       Nout(cfg.tile_size_n) + Hout(cfg.tile_size_h) +
                                           Wout(cfg.tile_size_w) + Kout(tile_size_k_out),
                                       bunnies::mode_order<Kout, Wout, Hout, Nout>{});

        const auto k0 = cfg.tile_size_k / cfg.tiles_k * wave_id_k;
        // sub() hands out a pointer into c_acc, so the block indices must be constants: with
        // runtime ones the accumulator's address escapes and all 1024 bytes of it land in
        // scratch.
        bunnies::static_unroll<reg_tiles_j>([&](auto jb) {
            bunnies::static_unroll<reg_tiles_k>([&](auto kb) {
                auto const out_lds_layout = [&](int, int, int k, int j) {
                    auto const [h, n, w] = j_to_hnw::convert(wave_id_j, jb, j);
                    k += k0 + cfg.wmma_size_k * kb;
                    return out_lds_view.delta(Nout(n) + Hout(h) + Wout(w) + Kout(k));
                };

                bunnies::reg_tile<mat_c, 1, 1> c;
                tile_cast(c, c_acc.template sub<1, 1>(kb, jb));
                store_tile<arch::ds_store_b128>(c, out_lds_view.offset(), out_lds_layout);
            });
        });

        __syncthreads();

        if(wave_id == 0)
        {
            arch::tdm_group0 o0 = {};
            arch::tdm_group1 o1 = {};
            arch::tdm_group2 o2 = {};
            arch::tdm_group3 o3 = {};
            arch::tdm_group4 o4 = {};

            // The output subgrid of the tile's phases, within the decimated output; a stride change
            // of the store with dilation.
            auto out_view =
                subgrid_view<P, Q>(bunnies::make_named_memref(out,
                                                              N(batch_size) + P(ho) + Q(wo) +
                                                                  G(groups) + K(k_per_group),
                                                              bunnies::mode_order<K, G, Q, P, N>{}),
                                   compose(out_dec_h, blk.ph.out),
                                   compose(out_dec_w, blk.pw.out))
                    .moved_by(N(tile_n) + P(tile_h) + Q(tile_w) + G(tile_g) + K(tile_k));
            o0.set_global_addr(out_view.offset());
            o0.set_lds_addr(out_lds_view.offset());

            const auto lds_shape = out_lds_view.shape();
            o1.data_size         = bunnies::ilog2(sizeof(T));
            o1.tile_dim0         = Kout(lds_shape).get();
            o1.tile_dim1         = Wout(lds_shape).get();
            o1.tile_dim2         = Hout(lds_shape).get();
            o2.tile_dim3         = Nout(lds_shape).get();

            const auto shape  = out_view.shape();
            const auto stride = out_view.stride();
            // tile_dim0 spans the padded LDS row (tile_size_k_out); capping tensor_dim0 at
            // tile_size_k keeps the padding columns out of global memory.
            o1.set_tensor_dim0(std::min(static_cast<int64_t>(cfg.tile_size_k), K(shape).get()));
            o1.set_tensor_dim1(Q(shape).get());
            o2.set_tensor_dim2(P(shape).get());
            o2.set_tensor_dim3(N(shape).get());
            o1.set_tensor_stride1(Q(stride).get());
            o1.set_tensor_stride2(P(stride).get());
            o2.set_tensor_stride3(N(stride).get());

            arch::tensor_store_from_lds(o0, o1, o2, o3, o4);
            // The store reads LDS after issue; wave 0 keeps the workgroup's LDS alive until then.
            __builtin_amdgcn_s_wait_tensorcnt(0);
        }
    }

private:
    T* lds;
    T* out;
    int batch_size;
    int groups;
    int c_per_group;
    int k_per_group;
    // Input rows of the tile's input subgrid (see set_block), and the whole output's extent.
    int hi;
    int ho;
    int wo;
    // Dilation, the subgrid stride of the tile's phases, and the decimation of the output (see
    // decimate_output).
    int dil_h = 1;
    int dil_w = 1;
    // The decimated output; an identity decimation reads no size.
    Subgrid out_dec_h = {1, 0, 0};
    Subgrid out_dec_w = {1, 0, 0};

    int wave_id;
    int wave_id_k;
    int wave_id_j;
    int wave_rank;

    TileOrigin blk;
    InputWindow win;
    // Next input stream row the input waves load, its row within its channel tile,
    // its channel offset and its ring slot; the index of the next op in the stream; and the last
    // row of the stream.
    int in_next_op   = 0;
    int in_next_row  = 0;
    int in_next_v    = 0;
    int in_next_c    = 0;
    int in_next_slot = 0;
    int in_last_row  = 0;

    // The views at the origin of the problem; set_block() moves them to the tile.
    in_view_t in_base;
    wei_view_t wei_base;
    in_view_t in_view;
    wei_view_t wei_view;
    in_lds_view_t in_lds_view;
    wei_lds_view_t wei_lds_view;
    wei_lds_view_part_t wei_lds_view_part;

    // TDM descriptors, set up in prologue() and updated by main_loop().
    arch::tdm_group0 d0 = {};
    arch::tdm_group1 d1 = {};
    arch::tdm_group2 d2 = {};
    arch::tdm_group3 d3 = {};
    arch::tdm_group4 d4 = {};
};
// Does every tile of tile_size outputs of the phase ph, with k taps, read a nonzero window? The
// condition is monotone in the tile start, so it suffices to check the first and the last tile.
constexpr bool piece_windows_nonzero(const AxisPiece& ph, int tile_size)
{
    if(ph.out.size == 0)
        return true;
    const int last = (ph.out.size - 1) / tile_size * tile_size;
    return tile_window_nonzero(ph, tile_size, 0) && tile_window_nonzero(ph, tile_size, last);
}

// Is the input window of every output tile of the launch nonzero, so that every in-bounds thread
// block issues its loads (see Conv2dDirectNhwc::window_is_nonzero)? The condition is monotone in
// the tile start, so it suffices to check the first and the last tile of each dimension. Worked
// out on the host, so that the kernel need not check the windows of the other members of a
// cluster to build its multicast masks. With dilation (dh, dw), every phase of each axis must be
// covered (see "Dilation"); a phase without outputs has no tiles. all_phases_satisfy checks one
// phase per run of equal phases, not all d of them.
template <Config cfg>
constexpr bool all_windows_nonzero(int hi, int wi, int ho, int wo, int py, int px, int dh, int dw)
{
    return all_phases_satisfy(dh, {hi, ho, py, cfg.kh}, [](const AxisPiece& ph) {
        return piece_windows_nonzero(ph, cfg.tile_size_h);
    }) && all_phases_satisfy(dw, {wi, wo, px, cfg.kw}, [](const AxisPiece& ph) {
        return piece_windows_nonzero(ph, cfg.tile_size_w);
    });
}

template <Config cfg, hipconv::DataType DT>
__device__ void conv2d_direct_cdna5_nhwc_impl(const ToType<DT>* __restrict__ in,
                                              const ToType<DT>* __restrict__ wei,
                                              double alpha,
                                              double beta,
                                              ToType<DT>* __restrict__ out,
                                              int batch_size,
                                              int groups,
                                              int c_per_group,
                                              int k_per_group,
                                              int hi,
                                              int wi,
                                              int ho,
                                              int wo,
                                              int sy,
                                              int sx,
                                              int dy,
                                              int dx,
                                              int py,
                                              int px,
                                              int oy,
                                              int ox,
                                              bool uniform_active,
                                              bool multicast_in,
                                              bool multicast_wei)
{
    using kernel_t = Conv2dDirectNhwc<cfg, DT>;

    __shared__ ToType<DT> lds[kernel_t::lds_size];

    typename kernel_t::rt_c_acc c_acc = {};

    kernel_t kernel(
        lds, in, wei, out, batch_size, groups, c_per_group, k_per_group, hi, wi, ho, wo);

    // The h and w blocks run over the tiles of all phases (see "Dilation"), so every block is in
    // bounds in h and w, as without dilation. axis_blocks and decode_axis_tile return early on an
    // undilated axis, so an undilated launch skips the phase arithmetic.
    //
    // Along an axis of a common factor g = sy of its stride and dilation, the convolution runs on
    // the input (fprop) or the output (dgrad) decimated by g from oy, which has the stride 1 and
    // the dilation dy of the arguments (see "Stride dividing the dilation"); hi x wi and ho x wo
    // are the extents of the tensors, and the phases are of the decimated extents.
    constexpr bool is_dgrad = cfg.direction == hipconv::Direction::Dgrad;
    const Subgrid dec_h     = subgrid(sy, oy, is_dgrad ? ho : hi);
    const Subgrid dec_w     = subgrid(sx, ox, is_dgrad ? wo : wi);
    const int hi_v          = is_dgrad ? hi : dec_h.size;
    const int wi_v          = is_dgrad ? wi : dec_w.size;
    const int ho_v          = is_dgrad ? dec_h.size : ho;
    const int wo_v          = is_dgrad ? dec_w.size : wo;
    if(sy > 1 || sx > 1)
    {
        if constexpr(is_dgrad)
            kernel.decimate_output(dec_h, dec_w);
        else
            kernel.decimate_input(dec_h, dec_w);
    }
    constexpr int fold_k = block_fold_k;
    const int blocks_n   = divup(batch_size, cfg.tile_size_n);
    const int blocks_h   = axis_blocks(dy, ho_v, cfg.tile_size_h);
    const int blocks_w   = axis_blocks(dx, wo_v, cfg.tile_size_w);
    const int blocks_k   = divup(k_per_group, cfg.tile_size_k);
    const int blocks_nhw = blocks_n * blocks_h * blocks_w;

    const auto to_origin = [&](const FoldedBlock& b) {
        const auto [block_n, block_h, block_w] =
            linear_index_to_coord(b.block_nhw, std::array<int, 3>{blocks_n, blocks_h, blocks_w});
        const AxisTile th =
            decode_axis_tile(block_h, dy, {hi_v, ho_v, py, cfg.kh}, cfg.tile_size_h);
        const AxisTile tw =
            decode_axis_tile(block_w, dx, {wi_v, wo_v, px, cfg.kw}, cfg.tile_size_w);
        TileOrigin origin;
        origin.tile_n = block_n * cfg.tile_size_n;
        origin.tile_g = b.tile_g;
        origin.tile_h = th.tile;
        origin.tile_w = tw.tile;
        origin.tile_k = b.block_k * cfg.tile_size_k;
        origin.ph     = th.phase;
        origin.pw     = tw.phase;
        return origin;
    };

    // multicast_in / multicast_wei are uniform over the launch, so all members of a cluster agree
    // on which masks are in effect (see multicast_rows_aligned). Building the masks decodes the
    // tile of every workgroup in the cluster, which costs problems with little work per workgroup
    // up to 10%, so launches that multicast neither tensor skip it.
    const int idx        = blockIdx.x;
    MulticastMasks masks = {0, 0};
    if(multicast_in || multicast_wei)
    {
        // uniform_active: every in-bounds window is nonzero (see all_windows_nonzero), so the
        // clusters that lie within one fold build their masks without looking at the other
        // members' tiles.
        masks = make_multicast_masks<cluster_size, max_multicast_members>(
            idx, blocks_nhw, blocks_k, fold_k, [&](const FoldedBlock& b) {
            const TileOrigin origin = to_origin(b);
            return kernel.tile_is_in_bounds(origin) &&
                   (uniform_active || kernel.window_is_nonzero(origin));
        }, uniform_active);
        masks.in  = multicast_in ? masks.in : 0;
        masks.wei = multicast_wei ? masks.wei : 0;
    }

    kernel.set_block(to_origin(fold_block_index(idx, blocks_nhw, blocks_k, fold_k)), masks);
    kernel.prologue();
    kernel.main_loop(c_acc);
    kernel.epilogue(c_acc);
}

// Strided convolutions, with the filter and the stride as kernel arguments. Along each axis, the
// tap classes of a fprop (see "Stride") and those of a dgrad (see "Strided dgrad") are run in boxes
// of at most cfg.box_taps consecutive taps (see "Boxes" in direct-stride.md), so the main loops are
// those of the kernels of 1 to box_taps taps along each axis, whatever the filter.
//
// The boxes of a launch are worked out on the host (strided_fprop_box, strided_dgrad_box) and
// passed as a table: a thread block reads them, where computing them divides by the stride in every
// box of every thread block.

inline constexpr int max_tap_classes = 4; // tap classes of an axis, the subgrids of a dgrad
inline constexpr int max_boxes       = 4; // boxes of a tap class
// The subgrids per axis of a single-box dgrad config (strided = 2), whose decode of a thread
// block's subgrid is unrolled over them: over max_tap_classes it costs 160 scalar instructions per
// thread block, 4% to 10% on layers of little work per block.
inline constexpr int max_single_tap_classes = 3;

struct BoxDesc
{
    int tap;      // the first filter tap (see strided_fprop_box, strided_dgrad_box)
    int taps;     // number of taps
    int in_off;   // the input view of the box
    int in_size;  //
    int pad;      // padding of the box
    int out_off;  // the outputs of the box: the subgrid gamma of a dgrad, 0 for a fprop
    int out_size; //
    int unused;   // pads a box to 32 bytes, which a thread block loads in one scalar load
};

// Pads a table header to a whole scalar cache line of 16 ints; an empty base takes no space.
template <int N>
struct HeaderPad
{
    int unused[N];
};
template <>
struct HeaderPad<0>
{
};

// The boxes of an axis, for at most TapClasses tap classes of Boxes boxes. Fprop lists those of all
// tap classes one after the other, total in all; dgrad lists those of the subgrid gamma from
// box[gamma * Boxes], boxes[gamma] of them.
template <int TapClasses, int Boxes>
struct AxisBoxes : HeaderPad<(16 - (3 + 3 * TapClasses) % 16) % 16>
{
    static constexpr int tap_classes         = TapClasses;
    static constexpr int boxes_per_tap_class = Boxes;

    int stride;
    int count;                // tap classes (fprop) or subgrids (dgrad)
    int total;                // fprop: boxes of all tap classes
    int boxes[TapClasses];    // boxes of each tap class or subgrid
    int tiles[TapClasses];    // dgrad: tiles of each subgrid
    int out_size[TapClasses]; // dgrad: outputs of each subgrid
    BoxDesc box[TapClasses * Boxes];
};

// The table of a strided config, a kernel argument: HIP has limited all of them to 4 KiB, and the
// header of an axis is a whole scalar cache line.
template <int TapClasses, int Boxes>
struct StridedGeometry
{
    static constexpr int tap_classes         = TapClasses;
    static constexpr int boxes_per_tap_class = Boxes;

    AxisBoxes<TapClasses, Boxes> h, w;
};
static_assert(sizeof(BoxDesc) == 32);
static_assert(sizeof(AxisBoxes<max_tap_classes, max_boxes>) ==
              64 + sizeof(BoxDesc) * max_tap_classes * max_boxes);
static_assert(sizeof(AxisBoxes<max_single_tap_classes, 1>) ==
              64 + sizeof(BoxDesc) * max_single_tap_classes);
static_assert(sizeof(StridedGeometry<max_tap_classes, max_boxes>) <= 2048);

// A config that is not strided has no table, so that its kernel does not carry one as an argument.
struct NoGeometry
{
};

// The table of the config cfg: a single-box dgrad config (strided = 2) has at most
// max_single_tap_classes subgrids of one box; the others have the full table.
template <Config cfg>
using GeometryFor =
    std::conditional_t<cfg.strided == 0,
                       NoGeometry,
                       std::conditional_t<cfg.strided == 2,
                                          StridedGeometry<max_single_tap_classes, 1>,
                                          StridedGeometry<max_tap_classes, max_boxes>>>;

// The dilation of an axis of k taps: an axis of one tap reads the same input for every dilation, so
// it is undilated.
constexpr int tap_dilation(int dilation, int k)
{
    return k > 1 ? dilation : 1;
}

// Do the tap classes (fprop) or subgrids (dgrad) of an axis of a filter of k taps at stride s fit
// in the table of AxisBoxes, with boxes of at most max_taps taps? A fprop has min(s, k) tap
// classes, a dgrad s subgrids, those of a filter smaller than the stride without taps. The first
// tap class has the most taps. An axis of dilation d that divides the stride is decimated by d
// first and passed at stride s/d.
constexpr bool boxes_fit(int s, int k, int max_taps, bool is_dgrad)
{
    const int count = is_dgrad ? s : std::min(s, k);
    return count <= max_tap_classes && box_count(subgrid(s, 0, k).size, max_taps) <= max_boxes;
}

// Is every subgrid of a strided dgrad along an axis of a filter of k taps at stride s one box of at
// most max_taps taps, and none empty? The first tap class has the most taps. A filter smaller than
// the stride has empty subgrids.
constexpr bool single_box(int s, int k, int max_taps)
{
    return k >= s && subgrid(s, 0, k).size <= max_taps;
}

// The boxes of the tap classes of an axis of a strided fprop: min(s, k) tap classes
// (strided_fprop_box). An axis of dilation d that divides the stride is passed decimated by d, at
// stride s/d.
template <int TapClasses, int Boxes>
constexpr AxisBoxes<TapClasses, Boxes>
fprop_axis_boxes(int s, int k, int in_size, int out_size, int pad, int tile_size, int max_taps)
{
    AxisBoxes<TapClasses, Boxes> ax{};
    ax.stride = s;
    ax.count  = std::min(s, k);
    int n     = 0;
    for(int theta = 0; theta < std::min(ax.count, TapClasses); ++theta)
    {
        ax.boxes[theta] = box_count(subgrid(s, theta, k).size, max_taps);
        ax.tiles[theta] = divup<DivupPolicy::no_overflow_uniform>(out_size, tile_size);
        for(int j = 0; j < ax.boxes[theta] && n < TapClasses * Boxes; ++j)
        {
            const AxisPiece bx =
                strided_fprop_box(theta, s, {in_size, out_size, pad, k}, j, max_taps);
            ax.box[n++] = {
                bx.taps.offset, bx.taps.size, bx.in.offset, bx.in.size, bx.pad, 0, out_size, 0};
        }
    }
    ax.total = n;
    return ax;
}

// The boxes of the subgrids of an axis of a strided dgrad: the s subgrids of dx, those of an empty
// tap class without boxes. An axis of dilation d that divides the stride is passed at stride s/d,
// with the dx decimated by d.
template <int TapClasses, int Boxes>
constexpr AxisBoxes<TapClasses, Boxes>
dgrad_axis_boxes(int s, int k, int dy_size, int dx_size, int pad, int tile_size, int max_taps)
{
    AxisBoxes<TapClasses, Boxes> ax{};
    ax.stride = s;
    ax.count  = s;
    for(int gamma = 0; gamma < std::min(s, TapClasses); ++gamma)
    {
        const AxisPiece sg = strided_dgrad_piece(gamma, s, k, dy_size, dx_size, pad);
        ax.boxes[gamma]    = box_count(sg.taps.size, max_taps);
        // A subgrid of an empty tap class (k < s) has no boxes and its outputs are zero, but is
        // still tiled.
        const int out_size = sg.out.size;
        for(int j = 0; j < std::min(ax.boxes[gamma], Boxes); ++j)
        {
            const AxisPiece dp = strided_dgrad_box(gamma, s, k, dy_size, dx_size, pad, j, max_taps);
            ax.box[gamma * Boxes + j] = {
                dp.taps.offset, dp.taps.size, dp.in.offset, dp.in.size, dp.pad, gamma, out_size, 0};
        }
        ax.tiles[gamma]    = divup<DivupPolicy::no_overflow_uniform>(out_size, tile_size);
        ax.out_size[gamma] = out_size;
    }
    return ax;
}

// The AxisPiece of a box of an axis of stride s: the input subgrid of a fprop box steps s and its
// outputs step 1, and the other way round for a dgrad.
constexpr AxisPiece box_piece(const BoxDesc& p, int s, bool is_dgrad)
{
    return {{is_dgrad ? s : 1, p.out_off, p.out_size},
            {is_dgrad ? 1 : s, p.in_off, p.in_size},
            {s, p.tap, p.taps},
            p.pad};
}

// Does every tile of tile_size outputs read a nonzero window in every box of the tap classes
// (fprop) or subgrids (dgrad) of an axis? (all_windows_nonzero for a strided config.)
template <int TapClasses, int Boxes>
constexpr bool
boxes_nonzero_axis(const AxisBoxes<TapClasses, Boxes>& ax, int tile_size, bool is_dgrad)
{
    if(!is_dgrad)
    {
        for(int i = 0; i < ax.total; ++i)
            if(!piece_windows_nonzero(box_piece(ax.box[i], ax.stride, false), tile_size))
                return false;
        return true;
    }
    for(int gamma = 0; gamma < ax.count; ++gamma)
        for(int j = 0; j < ax.boxes[gamma]; ++j)
        {
            const BoxDesc& p = ax.box[gamma * Boxes + j];
            if(!piece_windows_nonzero(box_piece(p, ax.stride, true), tile_size))
                return false;
        }
    return true;
}

// As boxes_nonzero_axis for the tile of tile_size outputs from tile: for a fprop the tile of the
// outputs of the axis, for a dgrad that of the subgrid gamma.
template <int TapClasses, int Boxes>
constexpr bool tile_boxes_nonzero_axis(const AxisBoxes<TapClasses, Boxes>& ax,
                                       int gamma,
                                       int tile_size,
                                       int tile,
                                       bool is_dgrad)
{
    if(!is_dgrad)
    {
        for(int i = 0; i < ax.total; ++i)
            if(!tile_window_nonzero(box_piece(ax.box[i], ax.stride, false), tile_size, tile))
                return false;
        return true;
    }
    for(int j = 0; j < ax.boxes[gamma]; ++j)
    {
        const BoxDesc& p = ax.box[gamma * Boxes + j];
        if(!tile_window_nonzero(box_piece(p, ax.stride, true), tile_size, tile))
            return false;
    }
    return true;
}

// The work of an axis of a strided launch, summed over its tiles and the boxes each runs.
//
// live_tiles counts the taps of the boxes whose window reads some input, and inputs the inputs
// those windows read. Fprop runs every box of every tap class (see "Stride") on each tile of the
// axis; dgrad runs the boxes of the subgrid gamma on the tiles of that subgrid.
template <int TapClasses, int Boxes>
constexpr AxisWork
strided_axis_work(const AxisBoxes<TapClasses, Boxes>& ax, int tile_size, bool is_dgrad)
{
    AxisWork work;
    // 64-bit: t + tile_size and the window's end pass INT_MAX for an extent near it.
    const auto add = [&](const BoxDesc& p, int64_t tile) {
        const int64_t n =
            overlap<int64_t>(tile - p.pad, int64_t{tile_size} + p.taps - 1, p.in_size);
        work.inputs += n;
        work.live_tiles += n > 0 ? p.taps : 0;
    };
    if(!is_dgrad)
    {
        for(int64_t t = 0; ax.total > 0 && t < ax.box[0].out_size; t += tile_size)
            for(int i = 0; i < ax.total; ++i)
                add(ax.box[i], t);
        return work;
    }
    for(int gamma = 0; gamma < ax.count; ++gamma)
        for(int64_t t = 0; t < ax.out_size[gamma]; t += tile_size)
            for(int j = 0; j < ax.boxes[gamma]; ++j)
                add(ax.box[gamma * Boxes + j], t);
    return work;
}

// The kernel of a box with KH x KW taps of the strided config cfg: an undilated stride-1
// convolution (see "Stride" and "Boxes").
template <Config cfg, int KH, int KW>
constexpr Config box_config()
{
    Config c  = cfg;
    c.kh      = KH;
    c.kw      = KW;
    c.strided = 0;
    return c;
}
template <Config cfg, hipconv::DataType DT, int KH, int KW>
using box_kernel_t = Conv2dDirectNhwc<box_config<cfg, KH, KW>(), DT>;

// The LDS size of the kernels of all box shapes.
template <Config cfg, hipconv::DataType DT, std::size_t... I>
constexpr int box_lds_size(std::index_sequence<I...>)
{
    return std::max({box_kernel_t<cfg,
                                  DT,
                                  1 + static_cast<int>(I) / cfg.box_taps,
                                  1 + static_cast<int>(I) % cfg.box_taps>::lds_size...});
}

// Calls f.template operator()<KH, KW>() for the shape of 1 to T taps along each axis.
template <int T, typename F>
__device__ __forceinline__ void with_box_taps(int taps_h, int taps_w, F&& f)
{
    static_assert(1 <= T && T <= 3, "with_box_taps instantiates 1 to 3 taps per axis");
    const auto with_w = [&]<int KH>() {
        if constexpr(T >= 3)
            if(taps_w == 3)
                return f.template operator()<KH, 3>();
        if constexpr(T >= 2)
            if(taps_w == 2)
                return f.template operator()<KH, 2>();
        return f.template operator()<KH, 1>();
    };
    if constexpr(T >= 3)
        if(taps_h == 3)
            return with_w.template operator()<3>();
    if constexpr(T >= 2)
        if(taps_h == 2)
            return with_w.template operator()<2>();
    return with_w.template operator()<1>();
}

// A strided convolution: the boxes of the tap classes (see "Stride") of a tile accumulate into the
// same registers, one after the other, and one epilogue stores the tile. The box shapes are the
// instantiations of the kernel; the filter (kh, kw) is an argument, and geo holds the stride and
// the boxes.
template <Config cfg, hipconv::DataType DT>
__device__ void conv2d_direct_cdna5_nhwc_strided_impl(const ToType<DT>* __restrict__ in,
                                                      const ToType<DT>* __restrict__ wei,
                                                      ToType<DT>* __restrict__ out,
                                                      int batch_size,
                                                      int groups,
                                                      int c_per_group,
                                                      int k_per_group,
                                                      int hi,
                                                      int wi,
                                                      int ho,
                                                      int wo,
                                                      int kh,
                                                      int kw,
                                                      int dy,
                                                      int dx,
                                                      int oy,
                                                      int ox,
                                                      const GeometryFor<cfg>& geo,
                                                      bool uniform_active,
                                                      bool multicast_in,
                                                      bool multicast_wei)
{
    constexpr int T = cfg.box_taps;
    using kmax      = box_kernel_t<cfg, DT, T, T>;
    static_assert(
        std::is_same_v<typename kmax::rt_c_acc, typename box_kernel_t<cfg, DT, 1, 1>::rt_c_acc>);
    constexpr int lds_size = box_lds_size<cfg, DT>(std::make_index_sequence<T * T>{});

    __shared__ ToType<DT> lds[lds_size];

    typename kmax::rt_c_acc c_acc = {};

    const int sh = geo.h.stride;
    const int sw = geo.w.stride;
    // The input of an axis of dilation d that divides the stride is decimated by d (dy, dx) from
    // (oy, ox), and the table holds the boxes of the subgrid, at stride s/d (see "Dilation dividing
    // the stride").
    const Subgrid dec_h  = subgrid(dy, oy, hi);
    const Subgrid dec_w  = subgrid(dx, ox, wi);
    constexpr int fold_k = block_fold_k;
    const int blocks_n   = divup(batch_size, cfg.tile_size_n);
    const int blocks_h   = divup<DivupPolicy::no_overflow_uniform>(ho, cfg.tile_size_h);
    const int blocks_w   = divup<DivupPolicy::no_overflow_uniform>(wo, cfg.tile_size_w);
    const int blocks_k   = divup(k_per_group, cfg.tile_size_k);
    const int blocks_nhw = blocks_n * blocks_h * blocks_w;

    const auto to_origin = [&](const FoldedBlock& b) {
        const auto [block_n, block_h, block_w] =
            linear_index_to_coord(b.block_nhw, std::array<int, 3>{blocks_n, blocks_h, blocks_w});
        TileOrigin origin;
        origin.tile_n = block_n * cfg.tile_size_n;
        origin.tile_g = b.tile_g;
        origin.tile_h = block_h * cfg.tile_size_h;
        origin.tile_w = block_w * cfg.tile_size_w;
        origin.tile_k = b.block_k * cfg.tile_size_k;
        origin.ph     = {{1, 0, ho}, {1, 0, 0}, {sh, 0, T}, 0};
        origin.pw     = {{1, 0, wo}, {1, 0, 0}, {sw, 0, T}, 0};
        return origin;
    };

    // A workgroup takes part in the multicast if its window is nonzero in every box of every
    // tap class, so that all members issue the loads of every box.
    const auto is_active = [&](const FoldedBlock& b) {
        const TileOrigin o = to_origin(b);
        if(o.tile_n >= batch_size || o.tile_g >= groups || o.tile_h >= ho || o.tile_w >= wo ||
           o.tile_k >= k_per_group)
            return false;
        if(uniform_active)
            return true;
        return tile_boxes_nonzero_axis(geo.h, 0, cfg.tile_size_h, o.tile_h, false) &&
               tile_boxes_nonzero_axis(geo.w, 0, cfg.tile_size_w, o.tile_w, false);
    };
    const int idx          = blockIdx.x;
    const FoldedBlock self = fold_block_index(idx, blocks_nhw, blocks_k, fold_k);
    MulticastMasks masks   = {0, 0};
    if(multicast_in || multicast_wei)
    {
        masks = make_multicast_masks<cluster_size, max_multicast_members>(
            idx, blocks_nhw, blocks_k, fold_k, is_active, uniform_active);
        // The masks of an inactive workgroup are unspecified, yet it loads in the boxes where its
        // window is nonzero. It loads them alone, as no active workgroup's mask names it.
        if(!uniform_active && !is_active(self))
            masks = {0, 0};
        masks.in  = multicast_in ? masks.in : 0;
        masks.wei = multicast_wei ? masks.wei : 0;
    }

    const TileOrigin tile = to_origin(self);

    // The descriptor of the next box is loaded before the current box runs, so that its scalar
    // loads do not wait between boxes.
    const int n_boxes_h = geo.h.total;
    const int n_boxes_w = geo.w.total;
    BoxDesc next_h      = geo.h.box[0];
#pragma nounroll
    for(int i_h = 0; i_h < n_boxes_h; ++i_h)
    {
        const BoxDesc ph = next_h;
        next_h           = geo.h.box[i_h + 1 < n_boxes_h ? i_h + 1 : i_h];
        BoxDesc next_w   = geo.w.box[0];
#pragma nounroll
        for(int i_w = 0; i_w < n_boxes_w; ++i_w)
        {
            const BoxDesc pw  = next_w;
            next_w            = geo.w.box[i_w + 1 < n_boxes_w ? i_w + 1 : 0];
            TileOrigin origin = tile;
            origin.ph         = box_piece(ph, sh, false);
            origin.pw         = box_piece(pw, sw, false);
            with_box_taps<T>(ph.taps, pw.taps, [&]<int KH, int KW>() {
                using kernel_t = box_kernel_t<cfg, DT, KH, KW>;
                kernel_t kernel(lds,
                                in,
                                wei,
                                out,
                                batch_size,
                                groups,
                                c_per_group,
                                k_per_group,
                                hi,
                                wi,
                                ho,
                                wo,
                                kh,
                                kw);
                if(dy > 1 || dx > 1)
                    kernel.decimate_input(dec_h, dec_w);
                kernel.set_block(origin, masks);
                kernel.prologue();
                kernel.main_loop(c_acc);
                // The next box's prologue writes the LDS that this box reads.
                __syncthreads();
            });
        }
    }

    kmax kernel(
        lds, in, wei, out, batch_size, groups, c_per_group, k_per_group, hi, wi, ho, wo, kh, kw);
    kernel.set_block(tile, masks);
    kernel.epilogue(c_acc);
}

// The dgrad of a strided convolution: a thread block computes one tile of one subgrid of dx (see
// "Strided dgrad"), the blocks ordered by subgrid, and sums the boxes of the taps of its tap class.
// hi x wi is dy and ho x wo is dx.
//
// The subgrids read different taps, so the weights are not multicast: the workgroups that share a
// weight tile would have to be of the same subgrid.
template <Config cfg, hipconv::DataType DT>
__device__ void conv2d_direct_cdna5_nhwc_strided_dgrad_impl(const ToType<DT>* __restrict__ in,
                                                            const ToType<DT>* __restrict__ wei,
                                                            ToType<DT>* __restrict__ out,
                                                            int batch_size,
                                                            int groups,
                                                            int c_per_group,
                                                            int k_per_group,
                                                            int hi,
                                                            int wi,
                                                            int ho,
                                                            int wo,
                                                            int kh,
                                                            int kw,
                                                            int dy,
                                                            int dx,
                                                            int oy,
                                                            int ox,
                                                            const GeometryFor<cfg>& geo,
                                                            bool uniform_active,
                                                            bool multicast_in)
{
    constexpr int T = cfg.box_taps;
    using kmax      = box_kernel_t<cfg, DT, T, T>;
    static_assert(
        std::is_same_v<typename kmax::rt_c_acc, typename box_kernel_t<cfg, DT, 1, 1>::rt_c_acc>);
    constexpr int lds_size = box_lds_size<cfg, DT>(std::make_index_sequence<T * T>{});

    __shared__ ToType<DT> lds[lds_size];

    typename kmax::rt_c_acc c_acc = {};

    const int sh           = geo.h.stride;
    const int sw           = geo.w.stride;
    constexpr int subgrids = GeometryFor<cfg>::tap_classes;
    constexpr int fold_k   = block_fold_k;
    const int blocks_n     = divup(batch_size, cfg.tile_size_n);
    const int blocks_k     = divup(k_per_group, cfg.tile_size_k);
    // The tiles and the outputs of the subgrids, in registers: every decode of a block reads them.
    int tiles_h[subgrids], tiles_w[subgrids], out_h[subgrids], out_w[subgrids];
#pragma unroll
    for(int gamma = 0; gamma < subgrids; ++gamma)
    {
        tiles_h[gamma] = geo.h.tiles[gamma]; // 0 past the strides, which no subgrid reads
        tiles_w[gamma] = geo.w.tiles[gamma];
        out_h[gamma]   = geo.h.out_size[gamma];
        out_w[gamma]   = geo.w.out_size[gamma];
    }
    int sum_h = 0;
    int sum_w = 0;
#pragma unroll
    for(int gamma = 0; gamma < subgrids; ++gamma)
    {
        sum_h += tiles_h[gamma];
        sum_w += tiles_w[gamma];
    }
    const int blocks_nhw = blocks_n * sum_h * sum_w;

    struct Block
    {
        TileOrigin origin; // the subgrid of box 0
        int gamma_h, gamma_w;
    };
    const auto to_block = [&](const FoldedBlock& b) {
        // The blocks are ordered by subgrid, so that the workgroups of a cluster, which run
        // together and finish together, take the same number of taps.
        const SubgridBlock sb = decode_subgrid_block_n<subgrids>(
            b.block_nhw, blocks_n, sh, tiles_h, cfg.tile_size_h, sw, tiles_w, cfg.tile_size_w);
        Block blk;
        blk.gamma_h       = sb.gamma_h;
        blk.gamma_w       = sb.gamma_w;
        blk.origin.tile_n = sb.block_n * cfg.tile_size_n;
        blk.origin.tile_g = b.tile_g;
        blk.origin.tile_h = sb.tile_h;
        blk.origin.tile_w = sb.tile_w;
        blk.origin.tile_k = b.block_k * cfg.tile_size_k;
        // The outputs of the subgrid; the boxes set the input views.
        blk.origin.ph = {{sh, sb.gamma_h, out_h[sb.gamma_h]}, {1, 0, 0}, {1, 0, 0}, 0};
        blk.origin.pw = {{sw, sb.gamma_w, out_w[sb.gamma_w]}, {1, 0, 0}, {1, 0, 0}, 0};
        return blk;
    };

    // The input tile is shared by the workgroups of the same block_nhw, which are of the same
    // subgrid and run the same boxes.
    const int idx        = blockIdx.x;
    MulticastMasks masks = {0, 0};
    if(multicast_in)
    {
        masks = make_multicast_masks<cluster_size, max_multicast_members>(
            idx, blocks_nhw, blocks_k, fold_k, [&](const FoldedBlock& b) {
            const Block blk = to_block(b);
            const auto& o   = blk.origin;
            if(o.tile_n >= batch_size || o.tile_g >= groups || o.tile_h >= o.ph.out.size ||
               o.tile_w >= o.pw.out.size || o.tile_k >= k_per_group)
                return false;
            return uniform_active ||
                   (tile_boxes_nonzero_axis(geo.h, blk.gamma_h, cfg.tile_size_h, o.tile_h, true) &&
                    tile_boxes_nonzero_axis(geo.w, blk.gamma_w, cfg.tile_size_w, o.tile_w, true));
        }, uniform_active);
        masks.wei = 0;
    }

    const Block blk = to_block(fold_block_index(idx, blocks_nhw, blocks_k, fold_k));

    // The descriptors are read when a box starts: holding the next one in registers through the
    // main loop costs 16 SGPRs, which spill.
    const int n_boxes_h    = geo.h.boxes[blk.gamma_h];
    const int n_boxes_w    = geo.w.boxes[blk.gamma_w];
    const BoxDesc* boxes_h = &geo.h.box[blk.gamma_h * GeometryFor<cfg>::boxes_per_tap_class];
    const BoxDesc* boxes_w = &geo.w.box[blk.gamma_w * GeometryFor<cfg>::boxes_per_tap_class];
    // Forced inline: in fp32 it exceeds the inliner's threshold, and the call keeps the
    // accumulators in scratch.
    const auto run_box = [&](const BoxDesc& dph, const BoxDesc& dpw) __attribute__((always_inline))
    {
        TileOrigin origin = blk.origin;
        origin.ph         = box_piece(dph, sh, true);
        origin.pw         = box_piece(dpw, sw, true);
        with_box_taps<T>(dph.taps, dpw.taps, [&]<int KH, int KW>() {
            using kernel_t = box_kernel_t<cfg, DT, KH, KW>;
            kernel_t kernel(lds,
                            in,
                            wei,
                            out,
                            batch_size,
                            groups,
                            c_per_group,
                            k_per_group,
                            hi,
                            wi,
                            ho,
                            wo,
                            kh,
                            kw);
            kernel.set_block(origin, masks);
            kernel.prologue();
            kernel.main_loop(c_acc);
            // The next box's prologue writes the LDS that this box reads.
            __syncthreads();
        });
    };
    // A single-box config has no loop: the accumulators and the box state that the loops keep
    // live through the main loops cost SGPR spills and a copy of the accumulators.
    if constexpr(cfg.strided == 2)
    {
        run_box(boxes_h[0], boxes_w[0]);
    }
    else
    {
#pragma nounroll
        for(int j_h = 0; j_h < n_boxes_h; ++j_h)
        {
            const BoxDesc dph = boxes_h[j_h];
#pragma nounroll
            for(int j_w = 0; j_w < n_boxes_w; ++j_w)
                run_box(dph, boxes_w[j_w]);
        }
    }

    // The outputs of the subgrid, read again so that they are not live through the boxes.
    TileOrigin tile = blk.origin;
    tile.ph         = {{sh, blk.gamma_h, geo.h.out_size[blk.gamma_h]}, {1, 0, 0}, {sh, 0, T}, 0};
    tile.pw         = {{sw, blk.gamma_w, geo.w.out_size[blk.gamma_w]}, {1, 0, 0}, {sw, 0, T}, 0};
    kmax kernel(
        lds, in, wei, out, batch_size, groups, c_per_group, k_per_group, hi, wi, ho, wo, kh, kw);
    // The output of an axis of dilation d that divides the stride is the dx decimated by d from
    // (oy, ox), and the subgrids are at stride s/d within it (see "Dilation dividing the stride").
    if(dy > 1 || dx > 1)
        kernel.decimate_output(subgrid(dy, oy, ho), subgrid(dx, ox, wo));
    kernel.set_block(tile, masks);
    kernel.epilogue(c_acc);
}

template <Config cfg, hipconv::DataType DT>
__launch_bounds__(cfg.tiles() * arch::wave_size, 2) __global__
    void conv2d_direct_nhwc_cdna5(const ToType<DT>* __restrict__ in,
                                  const ToType<DT>* __restrict__ wei,
                                  double alpha,
                                  double beta,
                                  ToType<DT>* __restrict__ out,
                                  int batch_size,
                                  int groups,
                                  int c_per_group,
                                  int k_per_group,
                                  int hi,
                                  int wi,
                                  int ho,
                                  int wo,
                                  int sy,
                                  int sx,
                                  int dy,
                                  int dx,
                                  int kh,
                                  int kw,
                                  int py,
                                  int px,
                                  int oy,
                                  int ox,
                                  bool uniform_active,
                                  bool multicast_in,
                                  bool multicast_wei,
                                  GeometryFor<cfg> geo) // last: its table would put the scalar
                                                        // arguments in a cache line of their own
{
    if constexpr(cfg.strided && cfg.direction == hipconv::Direction::Dgrad)
    {
        conv2d_direct_cdna5_nhwc_strided_dgrad_impl<cfg, DT>(in,
                                                             wei,
                                                             out,
                                                             batch_size,
                                                             groups,
                                                             c_per_group,
                                                             k_per_group,
                                                             hi,
                                                             wi,
                                                             ho,
                                                             wo,
                                                             kh,
                                                             kw,
                                                             dy,
                                                             dx,
                                                             oy,
                                                             ox,
                                                             geo,
                                                             uniform_active,
                                                             multicast_in);
    }
    else if constexpr(cfg.strided)
    {
        conv2d_direct_cdna5_nhwc_strided_impl<cfg, DT>(in,
                                                       wei,
                                                       out,
                                                       batch_size,
                                                       groups,
                                                       c_per_group,
                                                       k_per_group,
                                                       hi,
                                                       wi,
                                                       ho,
                                                       wo,
                                                       kh,
                                                       kw,
                                                       dy,
                                                       dx,
                                                       oy,
                                                       ox,
                                                       geo,
                                                       uniform_active,
                                                       multicast_in,
                                                       multicast_wei);
    }
    else
        conv2d_direct_cdna5_nhwc_impl<cfg, DT>(in,
                                               wei,
                                               alpha,
                                               beta,
                                               out,
                                               batch_size,
                                               groups,
                                               c_per_group,
                                               k_per_group,
                                               hi,
                                               wi,
                                               ho,
                                               wo,
                                               sy,
                                               sx,
                                               dy,
                                               dx,
                                               py,
                                               px,
                                               oy,
                                               ox,
                                               uniform_active,
                                               multicast_in,
                                               multicast_wei);
}

// Whether the channel rows of the input and of the weights are 128 B multiples, so that their
// multicast pays off (see multicast_rows_aligned). The input row holds the channels per group the
// kernel reduces over: c for fprop, k for dgrad. The weights are (g, k, r, s, c) in memory in both
// directions, so their row holds c channels per group.
struct MulticastRows
{
    bool in;
    bool wei;
};

inline MulticastRows multicast_rows(const Config& cfg, const hipconv::ConvParams& par)
{
    const bool is_dgrad   = par.direction == hipconv::Direction::Dgrad;
    const long long in_c  = is_dgrad ? par.filters_per_group() : par.channels_per_group();
    const long long wei_c = par.channels_per_group();
    // A strided dgrad does not multicast its weights: neighbouring blocks can be in different
    // subgrids, which read different taps (see "Strided dgrad" in direct-stride.md).
    const bool strided_dgrad = is_dgrad && cfg.strided != 0;
    return {multicast_rows_aligned(in_c * cfg.elem_bytes),
            !strided_dgrad && multicast_rows_aligned(wei_c * cfg.elem_bytes)};
}

// Whether a launch of `blocks` workgroups runs in clusters of cluster_size and multicasts. The
// clusters only serve the multicast, so a launch that would multicast neither tensor runs as a
// plain grid. In a build against HIP headers before 7.14, every launch is a plain grid. With fewer
// k tiles than a fold, no cluster lies within one fold and the masks take the slow path that
// decodes every member's tile; that fixed cost per workgroup only pays for itself over a long
// reduction (gc * kh * kw) on a grid of at least one workgroup per compute unit. See
// docs/algorithms/details/direct/cdna5/direct-multicast.md for the measurements.
inline bool launch_clustered(const Config& cfg,
                             const hipconv::Device& dev,
                             const hipconv::ConvParams& par,
                             int64_t blocks)
{
    const MulticastRows rows = multicast_rows(cfg, par);
    if(!hip_has_cluster_launch || (!rows.in && !rows.wei))
        return false;
    const bool is_dgrad = par.direction == hipconv::Direction::Dgrad;
    const int gc        = is_dgrad ? par.filters_per_group() : par.channels_per_group();
    const int gk        = is_dgrad ? par.channels_per_group() : par.filters_per_group();
    return divup(gk, cfg.tile_size_k) >= block_fold_k ||
           (static_cast<long long>(gc) * par.kh * par.kw >= min_cluster_reduction &&
            blocks >= dev.cu_count);
}

// The convolution the kernel runs: channels in (gc) and out (gk) per group, and the extents of the
// input (h, w) and output (p, q) tensor. Dgrad convolves dy with the flipped filter.
//
// Along an axis with a common factor g of its stride and dilation, the convolution runs on the
// input (fprop) or the output (dgrad) decimated by g (see "Stride dividing the dilation" and
// "Dilation dividing the stride"), the subgrid of step g from off, which leaves the stride s/g and
// the dilation d/g. The unstrided configs run the axis at stride 1 and the dilation dil, g being
// the stride; the strided configs at stride s/g undilated, g being the dilation. An axis with one
// tap reads the same input for every dilation, so the unstrided configs run it as one phase that
// reads the subgrid of step s, and the strided configs undilated. (h_c, w_c) and (p_c, q_c) are the
// extents of the input and output of the convolution after the decimation, and pad is its padding.
// The padding is 64-bit, since the dgrad's (k - 1) * dil - pad leaves int for a large dilation;
// is_valid_config rejects a padding outside int, so the launch and the phase helpers take it as
// int.
struct KernelShape
{
    int gc, gk, h, w, p, q;
    int h_c, w_c, p_c, q_c;
    int64_t pad_h, pad_w;
    int dil_h, dil_w;
    int g_h, g_w;
    int off_h, off_w;

    bool padding_fits_int() const
    {
        const auto fits = [](int64_t v) {
            return v >= std::numeric_limits<int>::min() && v <= std::numeric_limits<int>::max();
        };
        return fits(pad_h) && fits(pad_w);
    }
};

inline KernelShape kernel_shape(const hipconv::ConvParams& par, bool strided_cfg)
{
    const bool is_dgrad = par.direction == hipconv::Direction::Dgrad;
    KernelShape s{};
    s.gc = is_dgrad ? par.filters_per_group() : par.channels_per_group();
    s.gk = is_dgrad ? par.channels_per_group() : par.filters_per_group();
    s.h  = is_dgrad ? par.p : par.h;
    s.w  = is_dgrad ? par.q : par.w;
    s.p  = is_dgrad ? par.h : par.p;
    s.q  = is_dgrad ? par.w : par.q;
    // The axis of the forward convolution's input x, of extent x_size: x is decimated for both
    // directions, which read it (fprop) or write it (dgrad).
    const auto axis = [&](int stride,
                          int dilation,
                          int k,
                          int pad,
                          int x_size,
                          int& g,
                          int& off,
                          int& x_dec,
                          int64_t& conv_pad,
                          int& dil) {
        g                       = strided_cfg ? tap_dilation(dilation, k) : stride;
        dil                     = strided_cfg || k == 1 ? 1 : dilation / stride;
        const DecimatedAxis dec = decimate_axis(g, x_size, pad);
        off                     = dec.grid.offset;
        x_dec                   = dec.grid.size;
        // The dgrad of an unstrided config is the dgrad of the decimated stride-1 convolution; a
        // strided config keeps the forward padding, from which its subgrids derive theirs (see
        // "Strided dgrad").
        conv_pad = is_dgrad && !strided_cfg ? (k - 1) * int64_t{dil} - dec.pad : dec.pad;
    };
    int x_dec_h, x_dec_w;
    axis(par.stride_h,
         par.dilation_h,
         par.kh,
         par.pad_h,
         par.h,
         s.g_h,
         s.off_h,
         x_dec_h,
         s.pad_h,
         s.dil_h);
    axis(par.stride_w,
         par.dilation_w,
         par.kw,
         par.pad_w,
         par.w,
         s.g_w,
         s.off_w,
         x_dec_w,
         s.pad_w,
         s.dil_w);
    s.h_c = is_dgrad ? s.h : x_dec_h;
    s.w_c = is_dgrad ? s.w : x_dec_w;
    s.p_c = is_dgrad ? x_dec_h : s.p;
    s.q_c = is_dgrad ? x_dec_w : s.q;
    return s;
}

// The boxes of a launch of the strided config cfg, in a table of TapClasses tap classes of Boxes
// boxes: along each axis the stride s/g of the decimated axis, the extents of the decimated tensors
// and the padding of kernel_shape. A strided dgrad's kernel_shape has dy as (h, w) and dx as (p,
// q).
template <int TapClasses, int Boxes>
StridedGeometry<TapClasses, Boxes>
strided_geometry(const Config& cfg, const hipconv::ConvParams& par, const KernelShape& s)
{
    const int pad_h = static_cast<int>(s.pad_h);
    const int pad_w = static_cast<int>(s.pad_w);
    const int sh    = par.stride_h / s.g_h;
    const int sw    = par.stride_w / s.g_w;
    if(par.direction == hipconv::Direction::Dgrad)
        return {dgrad_axis_boxes<TapClasses, Boxes>(
                    sh, par.kh, s.h, s.p_c, pad_h, cfg.tile_size_h, cfg.box_taps),
                dgrad_axis_boxes<TapClasses, Boxes>(
                    sw, par.kw, s.w, s.q_c, pad_w, cfg.tile_size_w, cfg.box_taps)};
    return {fprop_axis_boxes<TapClasses, Boxes>(
                sh, par.kh, s.h_c, s.p, pad_h, cfg.tile_size_h, cfg.box_taps),
            fprop_axis_boxes<TapClasses, Boxes>(
                sw, par.kw, s.w_c, s.q, pad_w, cfg.tile_size_w, cfg.box_taps)};
}

// The table of a launch of cfg, the kernel argument (empty for a config that is not strided).
template <Config cfg>
GeometryFor<cfg> strided_geometry(const hipconv::ConvParams& par, const KernelShape& s)
{
    if constexpr(!cfg.strided)
        return {};
    else
        return strided_geometry<GeometryFor<cfg>::tap_classes,
                                GeometryFor<cfg>::boxes_per_tap_class>(cfg, par, s);
}

// all_windows_nonzero for a strided config: every box of each axis must cover the outputs with
// its taps.
template <Config cfg>
constexpr bool all_boxes_nonzero(const GeometryFor<cfg>& geo, bool is_dgrad)
{
    if constexpr(!cfg.strided)
    {
        return true;
    }
    else
    {
        return boxes_nonzero_axis(geo.h, cfg.tile_size_h, is_dgrad) &&
               boxes_nonzero_axis(geo.w, cfg.tile_size_w, is_dgrad);
    }
}

// Calls f.template operator()<DT>() with the data type DT that cfg runs on par.
//
// A config is sized for one element width, and at 4 bytes wmma_size_c tells tf32 (32) from fp32
// (8), so a 4-byte config has a single instantiation.
template <Config cfg, class F>
decltype(auto) dispatch_type(const hipconv::ConvParams& par, F&& f)
{
    if constexpr(cfg.elem_bytes == 4)
    {
        if constexpr(cfg.wmma_size_c == 8)
            return f.template operator()<hipconv::DataType::fp32>();
        else
            return f.template operator()<hipconv::DataType::tf32>();
    }
    else if(par.input_type == hipconv::DataType::bf16)
        return f.template operator()<hipconv::DataType::bf16>();
    else
        return f.template operator()<hipconv::DataType::fp16>();
}

template <Config cfg>
KernelHandles kernel_handles(const hipconv::Device&, const hipconv::ConvParams& par)
{
    return dispatch_type<cfg>(par, []<hipconv::DataType DT>() {
        return KernelHandles{.main = kernel_handle(conv2d_direct_nhwc_cdna5<cfg, DT>)};
    });
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const hipconv::Device& /*dev*/,
                 const hipconv::ConvParams& layer,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* /*workspace*/,
                 hipStream_t stream)
{
    const hipconv::ConvParams par = fold_unit_axis(layer);
    const KernelShape s           = kernel_shape(par, cfg.strided != 0);
    auto typed_launch             = [&]<hipconv::DataType DT>() {
        using dtype = ToType<DT>;
        // get_launch_params decided whether the launch runs in clusters (see launch_clustered);
        // within one, each tensor multicasts if its rows allow it.
        const bool is_dgrad        = par.direction == hipconv::Direction::Dgrad;
        const bool clustered       = lp.cluster_size.x > 1;
        const MulticastRows rows   = multicast_rows(cfg, par);
        const bool multicast_in    = clustered && rows.in;
        const bool multicast_wei   = clustered && rows.wei;
        const int pad_h            = static_cast<int>(s.pad_h); // is_valid_config checked the range
        const int pad_w            = static_cast<int>(s.pad_w);
        const GeometryFor<cfg> geo = strided_geometry<cfg>(par, s);
        // The dgrad of an axis decimated by g > 1 writes only the subgrid of step g of dx and
        // leaves the other residues, which no piece writes, to the zeros of this memset (see
        // "Stride dividing the dilation" in direct-dilation.md).
        if(is_dgrad && (s.g_h > 1 || s.g_w > 1))
            HIP_CHECK(hipMemsetAsync(out, 0, ConvSize(par).input_grad_bytes(), stream));
        HIP_CHECK(hip_cluster_launch(
            &conv2d_direct_nhwc_cdna5<cfg, DT>,
            lp.grid,
            lp.cluster_size,
            lp.block_size,
            lp.dynamic_shared_bytes,
            stream,
            static_cast<const dtype*>(in),
            static_cast<const dtype*>(wei),
            1.0,
            0.0,
            static_cast<dtype*>(out),
            par.n,
            par.groups,
            s.gc,
            s.gk,
            s.h,
            s.w,
            s.p,
            s.q,
            // The unstrided configs take the decimation and the dilation of the decimated axis, the
            // strided configs the decimation as dy, dx (see conv2d_direct_cdna5_nhwc_impl).
            cfg.strided ? par.stride_h : s.g_h,
            cfg.strided ? par.stride_w : s.g_w,
            cfg.strided ? s.g_h : s.dil_h,
            cfg.strided ? s.g_w : s.dil_w,
            par.kh,
            par.kw,
            pad_h,
            pad_w,
            s.off_h,
            s.off_w,
            cfg.strided ? all_boxes_nonzero<cfg>(geo, is_dgrad)
                                    : all_windows_nonzero<cfg>(
                              s.h_c, s.w_c, s.p_c, s.q_c, pad_h, pad_w, s.dil_h, s.dil_w),
            multicast_in,
            multicast_wei,
            geo));
    };
    dispatch_type<cfg>(par, typed_launch);
}

// A dilated layer whose stride equals its dilation along each axis of more than one tap, with a
// filter the unstrided configs have. Decimated, it is a stride-1 convolution, which the unstrided
// configs run faster than the strided configs run its boxes (see "Stride equal to the dilation"
// in direct-stride.md).
inline bool unit_stride_after_decimation(const hipconv::ConvParams& par)
{
    const auto axis = [](int stride, int dilation, int k) { return k == 1 || stride == dilation; };
    const bool dilated = (par.kh > 1 && par.dilation_h > 1) || (par.kw > 1 && par.dilation_w > 1);
    return dilated && axis(par.stride_h, par.dilation_h, par.kh) &&
           axis(par.stride_w, par.dilation_w, par.kw) && has_filter(par.kh, par.kw);
}

// The layers that the strided configs serve: with a stride along at least one axis (the unstrided
// configs serve the rest) and a table of boxes that fits (boxes_fit), undilated, or with a
// dilation that divides the stride along each dilated axis (see "Dilation dividing the stride" in
// direct-stride.md), except those of unit_stride_after_decimation. An axis of one tap reads the
// same input for every dilation. A dilation that does not divide the stride is not supported.
inline bool strided_layer_supported(const hipconv::ConvParams& par)
{
    const auto axis = [](int stride, int dilation, int k) {
        return k == 1 || dilation == 1 || (dilation > 0 && stride % dilation == 0);
    };
    return (par.stride_h > 1 || par.stride_w > 1) && axis(par.stride_h, par.dilation_h, par.kh) &&
           axis(par.stride_w, par.dilation_w, par.kw) && !unit_stride_after_decimation(par);
}

// The layers that the unstrided configs serve: along each axis of more than one tap, a stride that
// divides the dilation (stride 1 included), where a strided layer is one that
// strided_layer_supported does not serve (see "Stride dividing the dilation" in
// direct-dilation.md). An axis of one tap reads the same input for every dilation.
inline bool phased_layer_supported(const hipconv::ConvParams& par)
{
    const auto axis = [](int stride, int dilation, int k) {
        return k == 1 || (stride > 0 && dilation % stride == 0);
    };
    return !strided_layer_supported(par) && axis(par.stride_h, par.dilation_h, par.kh) &&
           axis(par.stride_w, par.dilation_w, par.kw);
}

class Direct_F16_ConvKernel : public DirectConvKernel
{
public:
    constexpr Direct_F16_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // The base predicate verbatim, plus the tf32 and fp32 operand types. TF32 is stored as
    // fp32, so its operands are tf32 and its result fp32; fp32 is fp32 throughout. The base
    // only knows the fp16/bf16 same-type form.
    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        using namespace hipconv;

        const bool ok_fp16bf16 =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.weight_type == par.input_type && par.output_type == par.input_type;
        const bool ok_tf32 = par.input_type == DataType::tf32 &&
                             par.weight_type == DataType::tf32 && par.output_type == DataType::fp32;
        const bool ok_fp32 = par.input_type == DataType::fp32 &&
                             par.weight_type == DataType::fp32 && par.output_type == DataType::fp32;
        if(!ok_fp16bf16 && !ok_tf32 && !ok_fp32)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.direction == Direction::Wgrad)
            return false;
        // reject depthwise
        if(par.k == par.c && par.channels_per_group() == 1)
            return false;
        return true;
    }

    bool is_valid_config(const hipconv::Device& dev,
                         const hipconv::ConvParams& layer) const override
    {
        // The config is matched against the layer the kernel runs.
        const hipconv::ConvParams par = fold_unit_axis(layer);
        if(par.direction != cfg_.direction)
            return false;
        // is_applicable already pinned the type set; this pins the width, since the tile sizes
        // (and hence the LDS layout) are chosen per width, and at 4 bytes it also separates
        // tf32 from fp32 by wmma_size_c.
        if(!cfg_.supports_dtype(par.input_type))
            return false;
        if(cfg_.strided)
        {
            if(!strided_layer_supported(par))
                return false;
            const bool is_dgrad = par.direction == hipconv::Direction::Dgrad;
            // The stride of the axis once its dilation has decimated it.
            const int sh = par.stride_h / tap_dilation(par.dilation_h, par.kh);
            const int sw = par.stride_w / tap_dilation(par.dilation_w, par.kw);
            if(!boxes_fit(sh, par.kh, cfg_.box_taps, is_dgrad) ||
               !boxes_fit(sw, par.kw, cfg_.box_taps, is_dgrad))
                return false;
            // A dgrad of one box per subgrid, none empty, of stride at most max_single_tap_classes
            // runs in the config without loops, and the others in the config with them.
            if(par.direction == hipconv::Direction::Dgrad)
            {
                const bool one_box = single_box(sh, par.kh, cfg_.box_taps) &&
                                     single_box(sw, par.kw, cfg_.box_taps) &&
                                     sh <= max_single_tap_classes && sw <= max_single_tap_classes;
                if(one_box != (cfg_.strided == 2))
                    return false;
            }
            else if(cfg_.strided == 2)
                return false;
            // The batch-folded tile serves only below 4 taps across, like the stride-1 filters.
            if(cfg_.tile_size_n == 4 && par.kw >= 4)
                return false;
        }
        else
        {
            if(par.kh != cfg_.kh)
                return false;
            if(par.kw != cfg_.kw)
                return false;
            if(!phased_layer_supported(par))
                return false;
        }
        // max_px bounds a tile's leading zero columns, which are the padding of its phase or
        // subgrid (see "Dilation" and "Strided dgrad"). A dilated dgrad with padding greater than
        // (kh - 1) * dh or (kw - 1) * dw has phases with negative padding, a crop of the input.
        {
            const KernelShape s = kernel_shape(par, cfg_.strided != 0);
            if(!s.padding_fits_int())
                return false;
            // A dgrad whose decimated subgrid of dx is empty has no blocks to launch; every tap
            // of such a layer reads padding.
            if(par.direction == hipconv::Direction::Dgrad && (s.p_c == 0 || s.q_c == 0))
                return false;
            if(max_phase_pad_w(par, s) > cfg_.max_px)
                return false;
        }

        auto gc = par.channels_per_group();
        auto gk = par.filters_per_group();
        if(par.direction == hipconv::Direction::Dgrad)
        {
            std::swap(gc, gk);
        }
        // Due to GVS addressing the lane-variable part of the offset must fit in a 32 bit
        // integer
        const int64_t prefetch_max_offset = static_cast<int64_t>(gc) * (arch::wave_size - 1) *
                                            par.kh * par.kw *
                                            static_cast<int64_t>(sizeof_data_type(par.weight_type));
        if(prefetch_max_offset != static_cast<int64_t>(static_cast<int32_t>(prefetch_max_offset)))
            return false;
        // The grid as launched, rounded up to whole clusters if the launch is clustered.
        return grid_fits(get_launch_params(dev, par));
    }

    // One pass of the grid; docs/algorithms/details/direct/cdna5/direct-launch-cost.md.
    LaunchCost get_launch_cost(const hipconv::Device& dev,
                               const hipconv::ConvParams& layer) const override
    {
        const hipconv::ConvParams par = fold_unit_axis(layer);
        const KernelShape s           = kernel_shape(par, cfg_.strided != 0);
        // Per axis: live_tiles sums the taps each tile runs, inputs the inputs the tiles read.
        AxisWork rows, cols;
        if(cfg_.strided)
        {
            const bool is_dgrad = par.direction == hipconv::Direction::Dgrad;
            // The full table holds the boxes of every strided config, single-box dgrad included.
            const auto geo = strided_geometry<max_tap_classes, max_boxes>(cfg_, par, s);
            rows           = strided_axis_work(geo.h, cfg_.tile_size_h, is_dgrad);
            cols           = strided_axis_work(geo.w, cfg_.tile_size_w, is_dgrad);
        }
        else
        {
            rows = axis_work(
                s.dil_h, {s.h_c, s.p_c, static_cast<int>(s.pad_h), par.kh}, cfg_.tile_size_h);
            cols = axis_work(
                s.dil_w, {s.w_c, s.q_c, static_cast<int>(s.pad_w), par.kw}, cfg_.tile_size_w);
            rows.live_tiles *= par.kh;
            cols.live_tiles *= par.kw;
        }
        const double blocks_n  = divup(par.n, cfg_.tile_size_n);
        const double blocks_k  = divup(s.gk, cfg_.tile_size_k);
        const double elem      = cfg_.elem_bytes;
        const double tile_taps = blocks_n * par.groups * blocks_k *
                                 static_cast<double>(rows.live_tiles) *
                                 static_cast<double>(cols.live_tiles);
        const double flops = 2.0 * tile_taps * cfg_.tile_size_n * cfg_.tile_size_h *
                             cfg_.tile_size_w * cfg_.tile_size_k * divup(s.gc, cfg_.tile_size_c) *
                             cfg_.tile_size_c;
        const double input_reads = blocks_k * par.groups * par.n *
                                   static_cast<double>(rows.inputs) *
                                   static_cast<double>(cols.inputs) * s.gc * elem;
        const double weight_reads = blocks_n * static_cast<double>(rows.live_tiles) *
                                    static_cast<double>(cols.live_tiles) * par.groups * s.gk *
                                    s.gc * elem;

        const bool fp32 = cfg_.elem_bytes == 4 && cfg_.wmma_size_c == 8;
        const bool tf32 = cfg_.elem_bytes == 4 && !fp32;
        PassCost conv =
            conv_pass(get_launch_params(dev, par), launched_kernels(dev, layer).main, dev.cu_count);
        conv.matrix_flops = wmmas_per_product(tf32) * flops;
        conv.matrix_cycles =
            wmma_cycles(conv.matrix_flops, fp32 ? WMMA_16X16X4_F32 : WMMA_16X16X32);
        conv.bytes_read = input_reads + weight_reads;
        // A dgrad decimated by g > 1 writes only the decimated subgrid of dx.
        conv.bytes_written = result_bytes(par);
        if(par.direction == hipconv::Direction::Dgrad)
            conv.bytes_written *=
                static_cast<double>(s.p_c) * s.q_c / (static_cast<double>(par.h) * par.w);
        LaunchCost cost;
        // The dgrad of an axis decimated by g > 1 clears dx first (see launch_impl).
        if(par.direction == hipconv::Direction::Dgrad && (s.g_h > 1 || s.g_w > 1))
            cost.add({.kind          = "memset",
                      .bytes_written = static_cast<double>(ConvSize(par).input_grad_bytes())});
        cost.add(conv);
        return cost;
    }

    LaunchParams get_launch_params(const hipconv::Device& dev,
                                   const hipconv::ConvParams& layer) const override
    {
        const hipconv::ConvParams par = fold_unit_axis(layer);
        const int64_t blocks          = num_blocks(par);
        LaunchParams launch;
        launch.block_size = dim3(block_size(), 1, 1);
        // Clustered, the grid is padded to whole clusters: fold_block_index decodes the padding
        // to out-of-bounds tiles.
        const int cluster   = launch_clustered(cfg_, dev, par, blocks) ? cluster_size : 1;
        launch.cluster_size = dim3(cluster, 1, 1);
        launch.grid =
            dim3(grid_extent(make_divisible(blocks, static_cast<int64_t>(cluster))), 1, 1);
        return launch;
    }

private:
    auto num_blocks(const hipconv::ConvParams& par) const -> int64_t
    {
        const KernelShape s = kernel_shape(par, cfg_.strided != 0);

        const int64_t blocks_n = divup(par.n, cfg_.tile_size_n);
        const int64_t blocks_h = axis_blocks(out_phases_h(par, s), s.p_c, cfg_.tile_size_h);
        const int64_t blocks_w = axis_blocks(out_phases_w(par, s), s.q_c, cfg_.tile_size_w);
        const int64_t blocks_k = divup(s.gk, cfg_.tile_size_k);
        return blocks_n * par.groups * blocks_h * blocks_w * blocks_k;
    }
    auto block_size() const -> int { return cfg_.tiles() * arch::wave_size; }

    // Output phases of an axis: the dilation of the decimated axis (see "Dilation" and "Stride
    // dividing the dilation"), or the subgrids of a strided dgrad, which number its stride (see
    // "Strided dgrad"). A strided fprop has a single output phase.
    auto out_phases_h(const hipconv::ConvParams& par, const KernelShape& s) const -> int
    {
        if(cfg_.strided)
            return par.direction == hipconv::Direction::Dgrad ? par.stride_h / s.g_h : 1;
        return s.dil_h;
    }
    auto out_phases_w(const hipconv::ConvParams& par, const KernelShape& s) const -> int
    {
        if(cfg_.strided)
            return par.direction == hipconv::Direction::Dgrad ? par.stride_w / s.g_w : 1;
        return s.dil_w;
    }
    // The largest padding along w of the convolutions the kernel runs: of the dilation phases, the
    // stride tap classes or the strided dgrad subgrids. It bounds the leading zero columns of a
    // tile.
    auto max_phase_pad_w(const hipconv::ConvParams& par, const KernelShape& s) const -> int
    {
        const int pad_w = static_cast<int>(s.pad_w);
        if(cfg_.strided && par.direction == hipconv::Direction::Dgrad)
        {
            const int sw = par.stride_w / s.g_w;
            int m        = 0;
            for(int gamma = 0; gamma < sw; ++gamma)
                m = std::max(m, strided_dgrad_piece(gamma, sw, par.kw, s.w, s.q_c, pad_w).pad);
            return m;
        }
        if(cfg_.strided)
            return axis_max_pad(par.stride_w / s.g_w, pad_w);
        return axis_max_pad(s.dil_w, pad_w);
    }

    const Config& cfg_;
};

} // namespace hipconv::cdna5::direct
