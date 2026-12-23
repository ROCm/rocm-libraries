#pragma once

#include "config.hpp"
#include "config_matcher.hpp"
#include "lds_layout.hpp"
#include "subsample.hpp"
#include "launch_cost.h"
#include "layer_work.h"
#include "tile_origin.hpp"
#include "wmma_flops.h"
#include "bunnies.hpp"
#include "bunnies_mi400.hpp"
#include "tdm_named_desc.hpp"
#include "tensor_view.hpp"
#include "conv_kernel.h"
#include "direct_conv_kernel.h"
#include "explicit_gemm/patch_embed/patch_embed.hpp"
#include "mathutil.h"
#include "grid_limits.h"
#include "launch_params.h"
#include "packed_ops.h"
#include "types.h"
#include "hipconv/conv_params.hpp"
#include "hip_util.h"
#include <tuple>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace hipconv::cdna5::direct_wgrad
{

using arch   = bunnies::arch_mi400;
namespace bn = bunnies;

// dw[g][k][r][s][c]
//      = sum_{n,p,q} dy[n][p][q][g][k]
//                    * input[n][p*sh + r*dh - pad_h][q*sw + s*dw - pad_w][g][c]
//
// Arithmetic intensity
// 2*G*K*R*S*C*N*P*Q / (2*N*P*Q*G*K + 2*N*(P+R)*(Q+S)*G*C + 4*G*K*R*S*C)
//      = K*R*S*C*N*P*Q / (N*P*Q*K + N*(P+R)*(Q+S)*C + 2*K*R*S*C)
//      = K*R*S*C / (K + (1+R/P)*(1+S/Q)*C + 2*K*R*S*C/(N*P*Q))
// P >> R, Q >> S
//      = K*R*S*C / (K + C + 2*K*R*S*C/(N*P*Q))
// => max R,S; balance K and C
//
// Blocking, along C and K in 16 x 16 WMMA tiles:
// per-wave: R(tile_size_r) + S(kw) + C(reg_tiles_c) + K(reg_tiles_k), with tile_size_r = kh or 1
// per-wg:   eight waves as C(tiles_c) x K(tiles_k) x P(tiles_p): 2x4, 4x2 or 8x1 waves over the
//           C x K tile, or 2x2x2 with the two ranks taking alternate P rows
//
// Summation bounds:
//
// dw[g][k][r][s][c]
//     = sum_{n=0}^{N-1} sum_{p=0}^{P-1} sum_{q=0}^{Q-1}
//           dy[n][p][q][g][k] * input[n][p + r - pad_h][q + s - pad_w][g][c]
//
// Out-of-bounds accesses are defined to be zero and do not contribute to the sum:
//
// p+r-pad_h >= 0 and p >= 0, therefore p >= max(0, pad_h-(kh-1))
// p+r-pad_h < H  and p < P,  therefore p < min(H+pad_h, P)
//
// dw[g][k][r][s][c]
//     = sum_{p=max(0, pad_h-(kh-1))}^{min(H+pad_h-1,P-1)}
//       sum_{q=max(0, pad_w-(kw-1))}^{min(W+pad_w-1,Q-1)}
//       sum_{n=0}^{N-1} dy[n][p][q][g][k] * input[n][p + r - pad_h][q + s - pad_w][g][c]
//
// A workgroup of the filter rows r0 <= r < r0 + tile_size_r narrows the P range to
// max(0, pad_h-r0-(tile_size_r-1)) <= p < min(H+pad_h-r0, P). tap_range in subsample.hpp computes
// these ranges, with stride and dilation too.
//

// Global modes
BUNNIES_DEFINE_MODE(N, int64_t)
BUNNIES_DEFINE_MODE(G, int64_t)
BUNNIES_DEFINE_MODE(C, int64_t)
BUNNIES_DEFINE_MODE(K, int64_t)
BUNNIES_DEFINE_MODE(R, int64_t)
BUNNIES_DEFINE_MODE(S, int64_t)
BUNNIES_DEFINE_MODE(H, int64_t)
BUNNIES_DEFINE_MODE(W, int64_t)
BUNNIES_DEFINE_MODE(P, int64_t)
BUNNIES_DEFINE_MODE(Q, int64_t)

enum class WaveRole
{
    in_tdm,
    dy_tdm,
    regular
};

// One wave issues each TDM stream; the other waves only compute.
constexpr int in_tdm_wave = 0;
constexpr int dy_tdm_wave = 1;

inline __device__ auto wave_role(int wave_id) -> WaveRole
{
    if(wave_id == in_tdm_wave)
        return WaveRole::in_tdm;
    if(wave_id == dy_tdm_wave)
        return WaveRole::dy_tdm;
    return WaveRole::regular;
}

// How a workgroup writes its tile of dW.
enum class DwWrite
{
    atomic,   // Adds into an fp32 dW that the launch clears; the batch splits add to each element.
    store,    // Stores dW in the operand type, rounded once; the launch has one slice.
    partials, // Stores its slice's fp32 partial to the workspace for reduce_partials_cdna5.
};

template <hipconv::DataType DT, DwWrite Write>
using DwType = std::conditional_t<Write == DwWrite::store, ToType<DT>, float>;

// The output positions the block reduces over: pcount rows from pbegin and qcount columns from
// qbegin (tap_range).
struct OutputRange
{
    int pbegin, pcount;
    int qbegin, qcount;
};

// The part of the input that the block's first Q window reads. hbegin is the (clamped) input row of
// the first output row; w0 is the input column the first Q window reads from (0 unless a column
// split starts inside the image); h0_adj/w0_adj are the number of leading ring rows / padded
// columns that lie in the zero padding.
struct InputWindow
{
    int hbegin;
    int w0;
    int h0_adj, w0_adj;
};

// Implementation of the direct NHWC wgrad for CDNA5. The kernel is split into three phases that the
// caller runs in order, after set_block():
//
//   prologue()  - anchor the views and the TDM descriptors at the block and zero the input ring.
//                 Ends with the wave's TDM requests retired.
//   main_loop() - load the first item's rows and synchronise the workgroup, then loop over the
//                 items (Q windows and images) and their P chunks, overlapping TDM loads, LDS
//                 reads and WMMA. Accumulates into c_acc. Ends with the wave's TDM requests
//                 retired. TF32 has its own loop; the 16-bit types and fp32, which the WMMA reads
//                 as staged, share the other.
//   epilogue()  - synchronise the workgroup, stage the accumulators through LDS, fold the P
//                 ranks' copies and write the block's tile of dW the way Write says.
//
// The differences from direct::Conv2dDirectNhwc are in
// docs/algorithms/details/direct/cdna5/direct-wgrad-kernel-class.md.
template <Config cfg, hipconv::DataType DT, DwWrite Write = DwWrite::atomic>
class Conv2dDirectWgradNhwc
{
public:
    using T = ToType<DT>;

    static constexpr int simds_per_wgp    = arch_info::simds_per_wgp;
    static constexpr int threads_per_rank = simds_per_wgp * arch::wave_size;
    static constexpr auto reg_stride_c    = cfg.reg_stride_c();
    static constexpr auto reg_stride_k    = cfg.reg_stride_k();
    static constexpr auto reg_tiles_c     = cfg.reg_tiles_c();
    static constexpr auto reg_tiles_k     = cfg.reg_tiles_k();
    static constexpr auto block_size_q    = cfg.wmma_size_q;
    static constexpr auto fp_fmt          = bn::fpfmt_of<DT>;
    static constexpr bool is_tf32         = DT == DataType::tf32;
    static constexpr bool is_fp32         = DT == DataType::fp32;
    static constexpr int block_rows       = cfg.tile_size_r;
    static constexpr int stride_h         = cfg.stride_h;
    static constexpr int stride_w         = cfg.stride_w;
    static constexpr int dilation_h       = cfg.dilation_h;
    static constexpr int dilation_w       = cfg.dilation_w;
    // A one-row block at stride 2 reads one input subgrid, tap class 0 of
    // direct::strided_fprop_piece (docs/algorithms/details/direct/cdna5/direct-wgrad-stride.md).
    static constexpr bool round_h = block_rows == 1 && stride_h > 1;
    // The input ring counts input rows, the dY ring output rows.
    static constexpr int ring_stride_h = cfg.ring_stride_h();
    static constexpr int chunk_h       = cfg.chunk_rows_h();
    static constexpr int ring_h        = cfg.in_ring_rows();
    static constexpr int halo_h        = cfg.halo_rows();
    // A chunk's last iteration splits the next chunk's first rows, which only another wave's
    // TDM wait before a barrier can vouch for. TF32 therefore keeps two chunks in flight even
    // when a one-row block would need one. The chunks in flight cover the last input row a
    // chunk reads.
    static constexpr auto prefill_factor = cfg.prefill_chunks();
    static_assert(is_tf32 == (cfg.elem_bytes == 4 && !cfg.is_fp32()));
    static_assert((stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) ||
                      sizeof(T) == 2,
                  "stride and dilation run in 16 bits");

    static_assert(cfg.elem_bytes == sizeof(T), "config must match operand storage width");
    static_assert(cfg.is_fp32() == is_fp32, "wmma_size_q tells an fp32 config from a TF32 one");
    static_assert(block_rows > 0 && cfg.kh % block_rows == 0);
    static_assert(cfg.waves_per_simd() == 2 && cfg.tiles() == 2 * simds_per_wgp,
                  "the ping-pong schedule puts one wave of each of its two ranks on every SIMD");
    // With tiles_p == 2 the ranks are the P ranks: both cover the whole C x K tile, rank r taking
    // the rows p0 = r, r + 2, ... of every chunk, and the epilogue sums their partial dW.
    static_assert(cfg.tiles_p == 1 || cfg.tiles_p == 2, "P ranks are the two ping-pong ranks");
    static_assert(cfg.chunk_size_p % cfg.tiles_p == 0, "P ranks take the same number of rows");
    static_assert(reg_stride_k % cfg.tiles_p == 0, "P ranks split the epilogue's filters");
    static_assert((in_tdm_wave ^ dy_tdm_wave) & 1,
                  "the two TDM engines are reachable from waves of opposite parity");
    // Their tensor waits land in the same phase, so one barrier publishes both streams.
    static_assert(in_tdm_wave < simds_per_wgp && dy_tdm_wave < simds_per_wgp,
                  "both TDM producers belong to rank 0");
    static_assert(cfg.tile_size_c % (cfg.tiles_c * cfg.wmma_size_c) == 0);
    static_assert(cfg.tile_size_k % (cfg.tiles_k * cfg.wmma_size_k) == 0);

    static_assert(cfg.ring_size_p % cfg.chunk_size_p == 0,
                  "ring_size_p must be divisible by chunk_size_p");
    static_assert(ring_h % chunk_h == 0, "the input ring must hold whole chunks");
    // A chunk's requests land prefill_factor chunks ahead of it. With a ring of exactly one chunk
    // more they would wrap onto the row before the chunk, which rank 1 may still be loading.
    static_assert((1 + prefill_factor) * cfg.chunk_size_p < cfg.ring_size_p,
                  "a chunk's requests must not reach the row before it");
    static_assert((1 + prefill_factor) * chunk_h < ring_h,
                  "a chunk's input requests must not reach the row before it");
    static_assert(chunk_h >= halo_h, "Chunk size must cover the filter-row block halo");
    // The last chunk also prefills the next image/window. Its two windows must remain disjoint
    // until both wave groups have consumed the current tail. The prefill's last rows wrap onto the
    // chunk before the tail, and the next item's first lookahead request onto the tail itself,
    // each the halo rank 1 loaded in the phase just before: main_loop has rank 1 wait for those
    // loads before the barrier, since a barrier alone does not retire them.
    static_assert(2 * prefill_factor * cfg.chunk_size_p <= cfg.ring_size_p,
                  "current tail and next-item prefill must not overlap");
    static_assert(2 * prefill_factor * chunk_h <= ring_h,
                  "current input tail and next-item prefill must not overlap");

    // TF32 rows are split in LDS into bf16 big/small planes (split_row), so TF32 reads its
    // fragments with the 16-bit transpose load and runs the three-WMMA split product.
    static constexpr auto operand_fmt = is_tf32 ? bn::fpfmt::e8m10_e8m7x2split : fp_fmt;
    static constexpr int a_frags      = cfg.a_frags();
    // Config::plane_passes: A's big and small planes take turns when the split tiles would not
    // fit in the VGPRs. The selector's residency estimate charges the same Config::a_planes.
    static constexpr bool plane_passes = cfg.plane_passes();
    static_assert(cfg.planes() == (is_tf32 ? 2 : 1), "only TF32 splits operands into two planes");
    static constexpr int num_passes = cfg.a_passes();

    // The Q extent of one WMMA: the whole Q window for the 16-bit types and TF32. The fp32 WMMA
    // is 16x16x4, so an fp32 Q window takes q_blocks WMMAs that chain onto one accumulator.
    static constexpr int wmma_q   = cfg.wmma_q();
    static constexpr int q_blocks = cfg.q_blocks();
    static_assert(cfg.wmma_size_q % wmma_q == 0, "a Q window is a whole number of WMMAs");

    using mat_a   = arch::matrix<operand_fmt, cfg.wmma_size_c, wmma_q, bn::use::A>;
    using plane_a = bn::plane_t<0, mat_a>;
    using mat_b   = arch::matrix<operand_fmt, wmma_q, cfg.wmma_size_k, bn::use::B>;
    using mat_c   = arch::matrix<bn::fpfmt::e8m23, cfg.wmma_size_c, cfg.wmma_size_k, bn::use::Acc>;
    using rt_a = bn::reg_tile<std::conditional_t<plane_passes, plane_a, mat_a>, a_frags, q_blocks>;
    using rt_b = bn::reg_tile<mat_b, q_blocks, reg_tiles_k>;
    using rt_c_acc = bn::reg_tile<mat_c, a_frags, reg_tiles_k>;

    // fp32 has no 32-bit ds_load_tr16_b128, so a lane gathers one element per ds_load_b32. Merged
    // pairs of neighbouring columns would not match the interleaved Q blocks' pairs.
    using operand_ds_load_inst =
        std::conditional_t<is_fp32, arch::ds_load_b32_unpaired, arch::ds_load_tr16_b128>;

    static constexpr auto dy_lds_shape  = cfg.dy_lds_shape();
    static constexpr auto dy_lds_stride = cfg.dy_lds_stride();
    static constexpr int dy_lds_size    = cfg.dy_lds_size();
    static constexpr auto in_lds_shape  = cfg.in_lds_shape();
    static constexpr auto in_lds_stride = cfg.in_lds_stride();
    static constexpr auto dw_lds_shape  = cfg.dw_lds_shape();
    static constexpr auto dw_lds_stride = cfg.dw_lds_stride();

    static_assert(cfg.lds_bytes() <= arch::lds_bytes,
                  "operand rings and gradient staging must fit in LDS");
    // An input request spills up to (kw - 1) × dilation_w pixels onto the next ring row
    // (prefill_in).
    static_assert(Hring(in_lds_stride).get() ==
                      Wpad(in_lds_shape).get() * Wpad(in_lds_stride).get(),
                  "a request lays its rows Wpad pixels apart, so the ring rows must be dense");
    static_assert(cfg.in_lds_size() >= Hring(in_lds_shape).get() * Hring(in_lds_stride).get() +
                                           (cfg.kw - 1) * dilation_w * Wpad(in_lds_stride).get(),
                  "the spare row must hold the last ring row's spill");

    // Number of elements of shared memory the caller must provide. The dY and input rings and the
    // dW staging buffer share the same storage; the latter is only used after the main loop.
    static constexpr int lds_size = cfg.lds_elems();

private:
    // The dY ring starts LDS, and the input ring follows it.
    static constexpr auto dy_ring_layout = bn::named_view(0, dy_lds_shape, dy_lds_stride);
    static constexpr auto in_ring_layout = bn::named_view(dy_lds_size, in_lds_shape, in_lds_stride);

    // What the operand loads read: the rings as staged, or a split TF32 row (split_row). That one
    // keeps each split_run-element run of its contiguous mode in the run's own bytes as
    // [big x split_run][small x split_run] bf16, so its big plane is a bf16 view with every outer
    // stride doubled where element x of the run sits at spread(x); the small plane is split_run
    // operands further. Doubling the strides rather than the coordinates keeps the per-fragment
    // constants in the load offsets.
    // A split element takes the bytes of one fp32 as two bf16.
    static constexpr int split_ratio = is_tf32 ? sizeof(T) / sizeof(bf16_t) : 1;
    // A run is one WMMA tile's extent along the contiguous mode (M = C for the input, N = K for
    // dY), so a fragment never straddles two runs. spread needs it to be a power of two.
    static constexpr int split_run = cfg.wmma_size_c;
    static_assert(!is_tf32 || (cfg.wmma_size_k == split_run && bn::is_power_of_two(split_run)));

    // Global input (n, h, w, g, c) and output gradient (n, p, q, g, k) views.
    using in_view_t = bn::named_view<std::tuple<N, H, W, G, C>, const T*>;
    using dy_view_t = bn::named_view<std::tuple<N, P, Q, G, K>, const T*>;
    // The rings in LDS, and the operand views the loads read them through, anchored where this
    // wave's fragments start.
    using in_lds_view_t                = bn::static_named_view<in_ring_layout, T*>;
    using dy_lds_view_t                = bn::static_named_view<dy_ring_layout, T*>;
    using operand_t                    = std::conditional_t<is_tf32, bf16_t, T>;
    static constexpr int operand_bytes = sizeof(operand_t);
    static_assert(sizeof(T) == split_ratio * operand_bytes);
    // The layout of a ring as the operand loads read it: in bytes from the start of LDS, with the
    // coordinate of the mode Unit counting operands rather than elements (a split TF32 element
    // holds two). In bytes, an offset carries the operand size from where it is computed, outside
    // the loops, and a load adds it to its row address as it is; counted in operands, the scaling
    // is part of each load's address and can stay in the loop with it.
    template <typename Unit, typename Layout>
    static constexpr auto operand_layout(Layout const& ring)
    {
        auto stride            = ring.stride() * int{sizeof(T)};
        std::get<Unit>(stride) = std::get<Unit>(ring.stride()) * operand_bytes;
        return bn::named_view(ring.offset() * int{sizeof(T)}, ring.shape(), stride);
    }
    static constexpr auto in_operand_layout = operand_layout<Cblock>(in_ring_layout);
    static constexpr auto dy_operand_layout = operand_layout<Kblock>(dy_ring_layout);
    using in_operand_view_t                 = bn::static_named_view<in_operand_layout, std::byte*>;
    using dy_operand_view_t                 = bn::static_named_view<dy_operand_layout, std::byte*>;
    // How far a split tile's small plane sits past its big one.
    static constexpr int plane_stride = split_run * operand_bytes;
    // The descriptors of the two TDM streams that fill the rings.
    using in_tdm_t = bn::tdm_desc<bn::tdm_dir::load,
                                  true,
                                  T,
                                  bn::mode_order<C, W, H>,
                                  in_ring_layout,
                                  bn::mode_order<Cblock, Wpad, Hring>>;
    using dy_tdm_t = bn::tdm_desc<bn::tdm_dir::load,
                                  true,
                                  T,
                                  bn::mode_order<K, Q, P>,
                                  dy_ring_layout,
                                  bn::mode_order<Kblock, Qblock, Pblock>>;

    static constexpr int spread(int x) { return is_tf32 ? x + (x & ~(split_run - 1)) : x; }

    // An operand load addresses its ring row by pointer and the operand in the row by offset. The
    // row is all that changes from one step to the next, and it is uniform: its address is scalar
    // arithmetic, to which a load adds its lane's loop-invariant offset. With the row in the
    // offset as well, the compiler may add the row's multiple to a per-lane term first, which
    // costs the loop a per-lane multiply-add (v_mad_u32) per row, and a WMMA does not co-execute
    // with one; whether it does depends on how the loop is spread over functions and lambdas.
    __device__ __forceinline__ auto in_row(int p) const -> std::byte*
    {
        return in_operand_view(Hring(p));
    }
    __device__ __forceinline__ auto dy_row(int p) const -> std::byte*
    {
        return dy_operand_view(Pblock(p));
    }
    // The window column of Q block qb's column q. fp32 interleaves its four Q blocks, block qb
    // taking columns qb, qb + 4, qb + 8 and qb + 12, a lane's pair (q, q + 8): one filter tap
    // further along Q then reads the next block's pair, so the taps of a row share their pairs.
    static constexpr int window_q(int qb, int q)
    {
        if constexpr(is_fp32)
            return 8 * (q & 1) + 4 * (q >> 1) + qb;
        return q + qb * wmma_q;
    }
    // Layout of one filter row's fragments in an input ring row for bn::load_tile
    static __device__ __forceinline__ auto in_row_layout()
    {
        return [](int s_cb, int qb, int c, int q) {
            const int cb = s_cb % reg_tiles_c;
            const int s  = s_cb / reg_tiles_c;
            c += cb * cfg.wmma_size_c;
            q = window_q(qb, q);
            return in_operand_layout.delta(Wpad(q * stride_w + s * dilation_w) + Cblock(spread(c)));
        };
    }
    // Layout of the dY fragments in a dY ring row for bn::load_tile
    static __device__ __forceinline__ auto dy_row_layout()
    {
        return [](int qb, int kb, int q, int k) {
            k += kb * cfg.wmma_size_k;
            q = window_q(qb, q);
            return dy_operand_layout.delta(Qblock(q) + Kblock(spread(k)));
        };
    }

    // A's fragments of one filter row, which read the same input ring row.
    static constexpr int row_frags = cfg.kw * reg_tiles_c;
    static_assert(a_frags == block_rows * row_frags);
    // An fp32 row's fragments: filter tap s reads Q block qb + s of the row's pairs (window_q).
    // The barriers of ds_load_b32_unpaired also keep LLVM from merging the taps' loads of a
    // pair, so a row loads each pair once itself.
    static constexpr int row_pairs = q_blocks + cfg.kw - 1;
    using rt_row_pairs             = bn::reg_tile<mat_a, reg_tiles_c, row_pairs>;
    // Load the input operand of the output row whose first filter row reads the ring row p: filter
    // row r's fragments from the ring row p + r, which goes around the ring only if may_wrap.
    // Plane by plane and then row by row, the order in which bn::load_tile loads a whole tile
    // from a single base; Pass selects the plane that a plane pass loads.
    template <int Pass = 0>
    __device__ __forceinline__ void load_in(rt_a& a, int p, bool may_wrap) const
    {
        if constexpr(is_fp32)
        {
            bn::static_unroll<block_rows>([&](auto r) {
                int p_r = p + r * dilation_h;
                if(may_wrap)
                    p_r %= ring_h;
                rt_row_pairs pairs;
                load_tile<operand_ds_load_inst>(pairs, in_row(p_r), in_row_layout());
                bn::static_unroll<cfg.kw>([&](auto s) {
                    bn::static_unroll<reg_tiles_c>([&](auto cb) {
                        bn::static_unroll<q_blocks>([&](auto qb) {
                            a.block(r * row_frags + s * reg_tiles_c + cb, qb) =
                                pairs.block(cb, qb + s);
                        });
                    });
                });
            });
        }
        else
        {
            bn::static_unroll<bn::num_planes<rt_a>>([&](auto plane) {
                bn::static_unroll<block_rows>([&](auto r) {
                    int p_r = p + r * dilation_h;
                    if(may_wrap)
                        p_r %= ring_h;
                    auto a_row = a.template sub<row_frags, q_blocks>(r * row_frags, 0);
                    load_tile<operand_ds_load_inst>(bn::plane<plane>(a_row),
                                                    in_row(p_r) + plane_stride * Pass,
                                                    in_row_layout(),
                                                    plane_stride);
                });
            });
        }
    }

    // The first input column of the Q window from output column q_abs, clamped to the image, and
    // the number of the window's leading columns that lie in the left padding.
    __device__ __forceinline__ auto q_window(int q_abs) const -> std::pair<int, int>
    {
        int w0           = q_abs * stride_w - px;
        const int w0_adj = std::max(0, -w0);
        w0 += w0_adj;
        return {w0, w0_adj};
    }

    // dW at the block's tile: the slice's partial in the workspace, or dW itself.
    __device__ __forceinline__ auto dw_tile_view() const
    {
        auto* dw_out = dw;
        if constexpr(Write == DwWrite::partials)
            dw_out += int64_t{blk.batch_split} *
                      partial_stride(int64_t{groups} * k_per_group * cfg.kh * cfg.kw * c_per_group);
        return bn::make_named_memref(dw_out,
                                     G(groups) + K(k_per_group) + R(cfg.kh) + S(cfg.kw) +
                                         C(c_per_group),
                                     bn::mode_order<C, S, R, K, G>{})
            .moved_by(G(blk.tile_g) + K(blk.tile_k) + R(blk.tile_r) + C(blk.tile_c));
    }

    // Store zeros to the block's tile of dW, its threads sharing the elements.
    __device__ __forceinline__ void zero_dw_tile() const
    {
        const auto dw_view    = dw_tile_view();
        const auto& dw_shape  = dw_view.shape();
        const int tile_k_size = std::min<int>(cfg.tile_size_k, K(dw_shape).get());
        const int tile_c_size = std::min<int>(cfg.tile_size_c, C(dw_shape).get());
        const int tile_elems  = tile_k_size * block_rows * cfg.kw * tile_c_size;
        for(int i = threadIdx.x; i < tile_elems; i += cfg.block_size())
        {
            const int c                         = i % tile_c_size;
            const int s                         = i / tile_c_size % cfg.kw;
            const int r                         = i / (tile_c_size * cfg.kw) % block_rows;
            const int k                         = i / (tile_c_size * cfg.kw * block_rows);
            *dw_view(K(k) + R(r) + S(s) + C(c)) = 0;
        }
    }

    // With round_h, the block's filter row r = tile_r reads input row
    // stride_h × p + r × dilation_h − py for output row p: tap class 0 of a stride_h
    // convolution with padding py − r × dilation_h (direct::strided_fprop_piece). That class is a
    // stride-1 axis with one tap over the input rows in_off, in_off + stride_h, ...: output row p
    // reads its row p − pad.
    __device__ __forceinline__ direct::AxisPiece round_axis() const
    {
        return direct::strided_fprop_piece(0, stride_h, {hi, ho, py - blk.tile_r * dilation_h, 1});
    }
    __device__ __forceinline__ Axis axis_h() const
    {
        if constexpr(round_h)
        {
            const direct::AxisPiece pc = round_axis();
            return Axis{.in_size = pc.in.size, .pad = pc.pad};
        }
        else
            return Axis{.stride = stride_h, .dilation = dilation_h, .in_size = hi, .pad = py};
    }
    __device__ __forceinline__ Axis axis_w() const
    {
        return Axis{.stride = stride_w, .dilation = dilation_w, .in_size = wi, .pad = px};
    }

    // Derive the input window of the block's first Q window from its P and Q ranges, and anchor
    // the input and dY views at the block.
    __device__ __forceinline__ void set_window()
    {
        const int qbegin = range.qbegin;
        const int pbegin = range.pbegin;

        // w0 = qbegin × stride_w - px is the input column read by output column qbegin's first
        // tap.
        //
        // With span = (kw - 1) × dilation_w and lead = px - span, tap_range gives
        // qbegin = max(0, ⌈lead / stride_w⌉).
        // lead <= 0:
        //     qbegin = 0, so w0_adj = -w0 = px <= span
        // lead > 0:
        //     lead <= qbegin × stride_w <= lead + stride_w - 1
        //     => span - (stride_w - 1) <= w0_adj <= span
        //
        // => 0 <= w0_adj <= span, given stride_w - 1 <= span (asserted below).
        static_assert(stride_w - 1 <= (cfg.kw - 1) * dilation_w,
                      "w0_adj must not go negative: a one-tap axis runs at stride 1");
        // A column split can start past the left padding; q_window gives that window's input
        // column and leading padded columns.
        std::tie(win.w0, win.w0_adj) = q_window(qbegin);

        // Rebase the input window for this filter-row block.
        // 0 <= h0_adj <= halo_h, so a one-row block has none.
        win.h0_adj =
            block_rows == 1 ? 0 : std::max(0, py - blk.tile_r * dilation_h - pbegin * stride_h);
        win.hbegin = round_h ? std::max(0, pbegin - round_axis().pad)
                             : std::max(0, pbegin * stride_h + blk.tile_r * dilation_h - py);

        dy_view =
            dy_base.moved_by(N(blk.tile_n) + G(blk.tile_g) + K(blk.tile_k) + P(pbegin) + Q(qbegin));
        if(blk.row_splits > 1)
        {
            // The unrolled tail of the segment's last chunk reads dY rows past the segment, which
            // the next row split sums. Clip the view's extent to the segment so the TDM zero-fills
            // them; the input rows they would multiply are real.
            auto shape         = dy_view.shape();
            std::get<P>(shape) = P(range.pcount);
            dy_view            = dy_view_t(dy_view.offset(), shape, dy_view.stride());
        }
        if constexpr(round_h)
        {
            const direct::Subgrid rows = round_axis().in;
            in_view                    = in_base.subgrid(H(rows.offset), rows.step, rows.size);
        }
        else
            in_view = in_base;
        in_view = in_view.moved_by(N(blk.tile_n) + H(win.hbegin) + G(blk.tile_g) + C(blk.tile_c));
    }

    // Anchor the two TDM descriptors at the block: point them at its views and at the start of
    // their rings, and take the tensor extents from the views. The constructor filled in what does
    // not depend on the block. An input request loads chunk_h ring rows, except where prologue()
    // zeroes the input ring and prefill_in fits it around the h0_adj rows above the input; a dY
    // request loads chunk_size_p.
    __device__ __forceinline__ void init_tdm()
    {
        in_tdm.template rebase<C, W, H>(in_view, in_lds_view.offset());
        dy_tdm.template rebase<K, Q, P>(dy_view, dy_lds_view.offset());
        dy_tdm.template set_tile<Pblock>(cfg.chunk_size_p);
    }

    // Load the first prefill_factor chunks of an item's input rows into the ring from in_ring0;
    // view is the item's input window and w0_adj its leading padded columns.
    __device__ __forceinline__ void prefill_in(in_view_t const& view, int in_ring0, int w0_adj)
    {
        const int h0_adj = win.h0_adj;
        if(h0_adj > 0)
        {
            // Zero the h0_adj rows above the input.
            in_tdm.rebase(view, in_lds_view(Hring(in_ring0 % ring_h)));
            in_tdm.template set_tile<Hring>(h0_adj);
            in_tdm.template set_extent<W>(0);
            in_tdm.template set_extent<H>(1);
            in_tdm.issue();
        }

        // Every input request, here and in main_loop, writes a box Wpad pixels wide from pixel
        // w0_adj of a ring row, and the TDM lays its rows out densely, so each row spills its
        // last w0_adj pixels onto the first w0_adj pixels of the next ring row; the last ring
        // row spills into the spare row of in_lds_size. The tensor width below leaves the
        // spilled pixels out of bounds, so the TDM writes zeros, and they land on left padding
        // that holds zero: w0_adj never grows from one item to the next, so no older item has
        // data there, and a newer item's request for that row comes later from this wave.
        // Another wave may load such a pixel in the same barrier phase, unordered with the
        // spill; zero is zero in either format, so the order does not matter.
        const int64_t max_tensor_dim1 = Wpad(in_lds_shape).get() - w0_adj;
        in_tdm.template set_extent<W>(std::min(W(view.shape()).get(), max_tensor_dim1));

        if(halo_h < chunk_h || chunk_h > h0_adj)
        {
            in_tdm.template rebase<H>(
                view, in_lds_view(Hring((in_ring0 + h0_adj) % ring_h) + Wpad(w0_adj)));
            in_tdm.template set_tile<Hring>(chunk_h - h0_adj);
            in_tdm.issue();
        }
#pragma unroll
        for(int f = 1; f < prefill_factor; ++f)
        {
            auto const p0 = f * chunk_h;
            in_tdm.template rebase<H>(view.moved_by(H(p0 - h0_adj)),
                                      in_lds_view(Hring((in_ring0 + p0) % ring_h) + Wpad(w0_adj)));
            in_tdm.template set_tile<Hring>(chunk_h);
            in_tdm.issue();
        }
    }
    // Load the first prefill_factor chunks of an item's dY rows into the ring from dy_ring0; view
    // is the item's dY window.
    __device__ __forceinline__ void prefill_dy(dy_view_t const& view, int dy_ring0)
    {
        dy_tdm.template set_extents<Q>(view);
#pragma unroll
        for(int f = 0; f < prefill_factor; ++f)
        {
            auto const p0 = f * cfg.chunk_size_p;
            dy_tdm.template rebase<P>(view.moved_by(P(p0)),
                                      dy_lds_view(Pblock((dy_ring0 + p0) % cfg.ring_size_p)));
            dy_tdm.issue();
        }
    }

    // Splits one TF32 ring row in place into the planes the layouts above address. A run is one
    // lane's whole job, so no lane reads bytes another lane rewrites.
    static_assert(!is_tf32 || split_run == 16,
                  "split_row_impl reads a run as four fp32x4 and splits it as two halves of 8");
    template <int segs, int seg_runs, int seg_stride, int Workers>
    static __device__ __forceinline__ void split_row_impl(T* const row_lds_ptr, int worker)
    {
#pragma unroll
        for(int i = 0; i < divup(segs * seg_runs, Workers); ++i)
        {
            const int run = i * Workers + worker;
            if((segs * seg_runs) % Workers == 0 || run < segs * seg_runs)
            {
                T* const run_lds_ptr =
                    row_lds_ptr + run / seg_runs * seg_stride + run % seg_runs * split_run;
                const auto* v     = reinterpret_cast<const fp32x4_t*>(run_lds_ptr);
                const fp32x4_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
                const auto lo =
                    fp32xN_to_bf16_pair<8>(__builtin_shufflevector(v0, v1, 0, 1, 2, 3, 4, 5, 6, 7));
                const auto hi =
                    fp32xN_to_bf16_pair<8>(__builtin_shufflevector(v2, v3, 0, 1, 2, 3, 4, 5, 6, 7));
                auto* planes = reinterpret_cast<bf16x8_t*>(run_lds_ptr);
                planes[0]    = lo.big;
                planes[1]    = hi.big;
                planes[2]    = lo.small;
                planes[3]    = hi.small;
            }
        }
    }
    template <bool Input, int Workers>
    __device__ __forceinline__ void split_row(int ring_row, int worker) const
    {
        if constexpr(Input)
        {
            constexpr int segs       = Wpad(in_lds_shape).get();
            constexpr int seg_runs   = Cblock(in_lds_shape).get() / split_run;
            constexpr int seg_stride = Wpad(in_lds_stride).get();
            split_row_impl<segs, seg_runs, seg_stride, Workers>(in_lds_view(Hring(ring_row)),
                                                                worker);
        }
        else
        {
            constexpr int segs       = Qblock(dy_lds_shape).get();
            constexpr int seg_runs   = Kblock(dy_lds_shape).get() / split_run;
            constexpr int seg_stride = Qblock(dy_lds_stride).get();
            split_row_impl<segs, seg_runs, seg_stride, Workers>(dy_lds_view(Pblock(ring_row)),
                                                                worker);
        }
    }
    // The rows an item's first iteration reads: block_rows input rows and one dY row. One row at a
    // time, so the split stays a few registers next to a full operand tile.
    template <int Workers>
    __device__ __forceinline__ void split_head(int in_ring0, int dy_ring0, int worker) const
    {
#pragma unroll
        for(int r = 0; r < block_rows; ++r)
        {
            split_row<true, Workers>((in_ring0 + r) % ring_h, worker);
            __builtin_amdgcn_sched_barrier(0);
        }
        split_row<false, Workers>(dy_ring0, worker);
    }

    // The ring rows an item takes: its chunks, and no less than a prefill. The unrolled tail reads
    // a full chunk, including rows beyond pcount, so the input ring reserves that chunk's entire
    // halo before the next item's prefill is placed in the ring.
    static constexpr int in_item_rows(int pcount)
    {
        return std::max(prefill_factor,
                        divup((make_divisible(pcount, cfg.chunk_size_p) - 1) * ring_stride_h +
                                  halo_h + 1,
                              chunk_h)) *
               chunk_h;
    }
    static constexpr int dy_item_rows(int pcount)
    {
        return std::max(prefill_factor, divup(pcount, cfg.chunk_size_p)) * cfg.chunk_size_p;
    }

    // The first item: its producer prefills the rings from in_ring0 and dy_ring0 and, once the
    // requests have landed, the workgroup synchronises. Each wave type's instance of a main loop
    // starts with this rather than prologue(): ahead of the dispatch, both producers' descriptors
    // would reach every instance merged with the state of the waves that issue nothing, and the
    // merged descriptor words crowd the scalar registers of all the loops.
    template <WaveRole Role>
    __device__ __forceinline__ void load_first_item(int in_ring0, int dy_ring0)
    {
        if constexpr(Role == WaveRole::in_tdm)
            prefill_in(in_view.moved_by(W(win.w0)), in_ring0, win.w0_adj);
        if constexpr(Role == WaveRole::dy_tdm)
            prefill_dy(dy_view, dy_ring0);
        __builtin_amdgcn_s_wait_tensorcnt(0);
        __syncthreads();
    }

    // The main loop's bounds. The loops read them into locals once rather than through `this`,
    // where a read can fold into the loop conditions in another order and cost a chunk a few
    // scalar instructions, and hand them to load_ahead.
    struct LoopBounds
    {
        int tile_size_n, h0_adj, qbegin, qcount, pcount, in_prange, dy_prange;
    };
    __device__ __forceinline__ LoopBounds read_loop_bounds() const
    {
        return {blk.tile_size_n,
                win.h0_adj,
                range.qbegin,
                range.qcount,
                range.pcount,
                in_item_rows(range.pcount),
                dy_item_rows(range.pcount)};
    }

    // The TDM loads a producer wave issues at the top of a chunk: the rows prefill_factor chunks
    // ahead and, in an item's last chunk, the next item's prefill. The item is image n of the Q
    // window from qchunk, with its rows from in_ring0 and dy_ring0 in the rings; w0_adj is the
    // window's leading padded columns, in_view_q_n and dy_view_q_n are the item's windows and
    // dy_view_q the Q window's over all images. The other waves issue none.
    template <WaveRole Role>
    __device__ __forceinline__ void load_ahead(int qchunk,
                                               int n,
                                               int pchunk,
                                               int in_ring0,
                                               int dy_ring0,
                                               int w0_adj,
                                               in_view_t const& in_view_q_n,
                                               dy_view_t const& dy_view_q_n,
                                               dy_view_t const& dy_view_q,
                                               LoopBounds const& bounds)
    {
        const auto [tile_size_n, h0_adj, qbegin, qcount, pcount, in_prange, dy_prange] = bounds;
        if constexpr(Role == WaveRole::in_tdm)
        {
            const int pnext = pchunk * ring_stride_h + prefill_factor * chunk_h - h0_adj;
            // Stop at this item's allocated rows. A bound in output coordinates
            // can issue an extra tail load over the next item's prefill.
            const int pmax = in_prange - h0_adj;
            if(pnext < pmax)
            {
                auto const p0 = (h0_adj + in_ring0 + pnext) % ring_h;
                // Spills onto the next ring row like prefill_in's requests. Past
                // the last input row, the request writes zeros.
                in_tdm.template rebase<H>(in_view_q_n.moved_by(H(pnext)),
                                          in_lds_view(Hring(p0) + Wpad(w0_adj)));
                in_tdm.template set_tile<Hring>(chunk_h);
                in_tdm.issue();
            }
            // Start pre-fill in last iteration
            if(pchunk + cfg.chunk_size_p >= pcount)
            {
                const auto in_ring0_next = (in_ring0 + in_prange) % ring_h;
                if(n + 1 < tile_size_n)
                {
                    const auto next_view = in_view_q_n.moved_by(N(1));
                    prefill_in(next_view, in_ring0_next, w0_adj);
                }
                else if(qchunk + block_size_q < qcount)
                {
                    const auto [next_w0, next_w0_adj] = q_window(qbegin + qchunk + block_size_q);
                    const auto next_view              = in_view.moved_by(W(next_w0));
                    prefill_in(next_view, in_ring0_next, next_w0_adj);
                }
            }
        }
        else if constexpr(Role == WaveRole::dy_tdm)
        {
            const int pnext = pchunk + prefill_factor * cfg.chunk_size_p;
            if(pnext < pcount)
            {
                dy_tdm.template rebase<P>(
                    dy_view_q_n.moved_by(P(pnext)),
                    dy_lds_view(Pblock((dy_ring0 + pnext) % cfg.ring_size_p)));
                dy_tdm.issue();
            }
            // Start pre-fill in last iteration
            if(pchunk + cfg.chunk_size_p >= pcount)
            {
                const auto dy_ring0_next = (dy_ring0 + dy_prange) % cfg.ring_size_p;
                if(n + 1 < tile_size_n)
                {
                    prefill_dy(dy_view_q_n.moved_by(N(1)), dy_ring0_next);
                }
                else if(qchunk + block_size_q < qcount)
                {
                    const auto next_view = dy_view_q.moved_by(Q(block_size_q));
                    prefill_dy(next_view, dy_ring0_next);
                }
            }
        }
    }

    // One TF32 load phase's operands: the dY row dy_p and the input rows from in_p. A single pass
    // loads everything: a split tile loads its small plane plane_stride past its big one. With
    // plane passes, pass 0 loads B's split and A's big plane, and pass 1 A's small plane into the
    // same registers.
    template <int Pass>
    __device__ __forceinline__ void
    load_operands_tf32(rt_a& a, rt_b& b, int dy_p, int in_p, bool may_wrap) const
    {
        if constexpr(Pass == 0)
            load_tile<arch::ds_load_tr16_b128>(b, dy_row(dy_p), dy_row_layout(), plane_stride);
        load_in<plane_passes ? Pass : 0>(a, in_p, may_wrap);
    }
    // One TF32 MMA phase. Plane passes cover the split product's three terms as A.big against both
    // B planes, then A.small against B.big.
    template <int Pass>
    static __device__ __forceinline__ void mma_pass_tf32(rt_c_acc& c_acc, rt_a& a, rt_b& b)
    {
        if constexpr(Pass == 0)
            mma<bn::walk_order::gray, bn::reuse_priority::a>(c_acc, a, b, c_acc);
        else
        {
            static_assert(Pass < num_passes, "only plane passes run a second pass");
            auto b_big = bn::plane<0>(b);
            mma<bn::walk_order::gray, bn::reuse_priority::a>(c_acc, a, b_big, c_acc);
        }
    }

public:
    // The tile this thread block works on is not set yet: call set_block() before prologue().
    __device__ __forceinline__ Conv2dDirectWgradNhwc(T* lds,
                                                     const T* in,
                                                     const T* dy,
                                                     DwType<DT, Write>* dw,
                                                     int batch_size,
                                                     int groups,
                                                     int c_per_group,
                                                     int k_per_group,
                                                     int hi,
                                                     int wi,
                                                     int64_t in_stride_n,
                                                     int64_t in_stride_h,
                                                     int64_t in_stride_w,
                                                     int ho,
                                                     int wo,
                                                     int py,
                                                     int px)
        : lds(lds)
        , dw(dw)
        , batch_size(batch_size)
        , groups(groups)
        , c_per_group(c_per_group)
        , k_per_group(k_per_group)
        , hi(hi)
        , wi(wi)
        , ho(ho)
        , wo(wo)
        , py(py)
        , px(px)
        , wave_id(bn::wave_id())
        , wave_id_c(__builtin_amdgcn_readfirstlane(wave_id % cfg.tiles_c))
        , wave_id_k(__builtin_amdgcn_readfirstlane(wave_id / cfg.tiles_c % cfg.tiles_k))
        , wave_id_p(__builtin_amdgcn_readfirstlane(wave_id / (cfg.tiles_c * cfg.tiles_k)))
        , wave_rank(__builtin_amdgcn_readfirstlane(wave_id / simds_per_wgp))
        , blk{}
        , range{}
        , win{}
        , in_base(bn::named_view(in,
                                 N(batch_size) + H(hi) + W(wi) + G(groups) + C(c_per_group),
                                 N(in_stride_n) + H(in_stride_h) + W(in_stride_w) + G(c_per_group) +
                                     C(1)))
        , dy_base(bn::make_named_memref(dy,
                                        N(batch_size) + P(ho) + Q(wo) + G(groups) + K(k_per_group),
                                        bn::mode_order<K, G, Q, P, N>{}))
        , in_view(in_base)
        , dy_view(dy_base)
        , dy_lds_view(bn::make_static_view<dy_ring_layout>(lds))
        , in_lds_view(bn::make_static_view<in_ring_layout>(lds))
        , in_operand_view(
              reinterpret_cast<std::byte*>(in_lds_view(Cblock(wave_id_c * reg_stride_c))))
        , dy_operand_view(
              reinterpret_cast<std::byte*>(dy_lds_view(Kblock(wave_id_k * reg_stride_k))))
        // init_tdm takes no strides from the block's view, so a one-row block's descriptor takes
        // the H stride of the input subgrid it reads here.
        , in_tdm(bn::tdm_load(
              round_h ? in_base.subgrid(H(0), stride_h, direct::subgrid(stride_h, 0, hi).size)
                      : in_base,
              bn::mode_order<C, W, H>{},
              in_lds_view,
              bn::mode_order<Cblock, Wpad, Hring>{},
              bn::tdm_pad))
        , dy_tdm(bn::tdm_load(dy_base,
                              bn::mode_order<K, Q, P>{},
                              dy_lds_view,
                              bn::mode_order<Kblock, Qblock, Pblock>{},
                              bn::tdm_pad))
    {
    }

    // Replace the tile this thread block works on and derive the P and Q ranges it reduces over.
    // Returns false if the block's filter rows read no input: it then has no work left, and has
    // stored the zeros it owes dW. That is block-uniform, so the caller may return before any
    // barrier. Must be called before prologue(). Assigns no member past the early return
    // (docs/algorithms/details/direct/cdna5/direct-wgrad-kernel-class.md).
    __device__ __forceinline__ bool set_block(const TileOrigin& origin)
    {
        blk = origin;

        const TapRange q_range = tap_range(axis_w(), wo, 0, cfg.kw - 1);
        // A column split reduces whole Q windows of the block's columns.
        const RowSegment cols  = origin.col_splits == 1 ? RowSegment{0, q_range.size()}
                                                        : row_segment(std::max(0, q_range.size()),
                                                                     cfg.wmma_size_q,
                                                                     origin.col_splits,
                                                                     origin.col_split);
        range.qbegin           = q_range.begin + cols.begin;
        range.qcount           = cols.count;
        const int tap_r        = round_h ? 0 : blk.tile_r;
        const TapRange p_range = tap_range(axis_h(), ho, tap_r, tap_r + block_rows - 1);
        // A row split reduces its segment of the block's rows; the window set_window derives from
        // pbegin follows. The segment is empty only past the last row.
        const RowSegment rows = origin.row_splits == 1 ? RowSegment{0, p_range.size()}
                                                       : row_segment(std::max(0, p_range.size()),
                                                                     cfg.chunk_size_p,
                                                                     origin.row_splits,
                                                                     origin.row_split);
        range.pbegin          = p_range.begin + rows.begin;
        range.pcount          = rows.count;

        // A short input can leave an entire filter-row block outside the valid domain, and a row
        // split can start past the block's last row or column. Its dW is zero: an atomic launch
        // clears dW, and the other writes store the zeros.
        if(block_rows < cfg.kh || origin.row_splits > 1 || origin.col_splits > 1)
            if(range.pcount <= 0 || range.qcount <= 0)
            {
                if constexpr(Write != DwWrite::atomic)
                    zero_dw_tile();
                return false;
            }
        return true;
    }

    // Anchor the views and the TDM descriptors at the block and zero the input ring. Ends with the
    // wave's TDM requests retired; main_loop() loads the first item.
    __device__ __forceinline__ void prologue()
    {
        set_window();
        init_tdm();

        if(wave_role(wave_id) == WaveRole::in_tdm)
        {
            // Zero the input ring: a request without columns writes only zeros.
            in_tdm.template set_extent<W>(0);
            in_tdm.issue();
        }
        __builtin_amdgcn_s_wait_tensorcnt(0);
    }

    // Load the first item's rows into the rings from row 0 and, for TF32, split them; then loop
    // over the block's items -- Q windows, and the images of each -- and their P chunks,
    // accumulating into c_acc: the main loop of the operand format, specialised for the wave's TDM
    // stream and P rank. Ends with the wave's TDM requests retired.
    __device__ __forceinline__ void main_loop(rt_c_acc& c_acc)
    {
        if constexpr(is_tf32)
            main_loop_tf32(c_acc);
        else
            main_loop_native(c_acc);

        __builtin_amdgcn_s_wait_tensorcnt(0);
    }

    // Synchronise the workgroup, which ends its use of the rings, and stage the accumulated dW
    // through LDS in their place. With two P ranks, fold rank 1's copy into rank 0's accumulators.
    // Write the block's tile of dW: added atomically from the staging copy, or stored by one TDM
    // op, rounded to the operand type or as the batch split's fp32 partial.
    __device__ __forceinline__ void epilogue(rt_c_acc& c_acc)
    {
        const int lane = bn::lane_id();

        __syncthreads();

        float* dw_lds_ptr      = reinterpret_cast<float*>(lds);
        const auto dw_lds_view = bn::named_view(dw_lds_ptr, dw_lds_shape, dw_lds_stride);
        const auto dw_lds_view_part =
            dw_lds_view.moved_by(Pblock(wave_id_p) + Kblock(wave_id_k * reg_stride_k) +
                                 Cblock(wave_id_c * reg_stride_c));
        auto const dw_lds_layout = [&](int r_s_cb, int kb, int c, int k) {
            int cb = r_s_cb % reg_tiles_c;
            int s  = r_s_cb / reg_tiles_c % cfg.kw;
            int r  = r_s_cb / (reg_tiles_c * cfg.kw);
            k += kb * cfg.wmma_size_k;
            c += cb * cfg.wmma_size_c;
            return dw_lds_view_part.delta(Kblock(k) + Rblock(r) + Sblock(s) + Cblock(c));
        };
        // The staged gradient, which P rank 0's copy holds summed over the P ranks.
        auto const staged = [&](int k, int r, int s, int c) {
            return *dw_lds_view(Pblock(0) + Kblock(k) + Rblock(r) + Sblock(s) + Cblock(c));
        };

        // The waves along K split the filters, and the P ranks split each wave's share.
        auto const atomic_add = [&](const auto& dw_view) {
            const auto& dw_shape  = dw_view.shape();
            constexpr int k_share = reg_stride_k / cfg.tiles_p;
            const int k0          = wave_id_k * reg_stride_k + wave_id_p * k_share;
            const int k1          = std::min(k0 + k_share, static_cast<int>(K(dw_shape).get()));

            const auto [c0, c1, rs0, num_rs, rs_remainder] = [&]() -> std::array<int, 5> {
                const int c_max = std::min(cfg.tile_size_c, static_cast<int>(C(dw_shape).get()));
                constexpr int total_num_rs = block_rows * cfg.kw;

                // Distribute rs iterations to c tiles if tile_size_c is too small for distribution.
                if constexpr(cfg.tile_size_c == arch::wave_size)
                {
                    constexpr int rs_chunk_size = total_num_rs / cfg.tiles_c;
                    constexpr int rem           = total_num_rs - rs_chunk_size * cfg.tiles_c;
                    return {0,
                            c_max,
                            wave_id_c * rs_chunk_size + (wave_id_c < rem ? wave_id_c : rem),
                            rs_chunk_size,
                            wave_id_c < rem ? 1 : 0};
                }
                const int c0 = wave_id_c * reg_stride_c;
                const int c1 = std::min(c0 + reg_stride_c, c_max);
                return {c0, c1, 0, total_num_rs};
            }();

            for(int k = k0; k < k1; ++k)
            {
                for(int c = c0 + lane; c < c1; c += arch::wave_size)
                {
#pragma unroll
                    for(int rs = 0; rs < num_rs; ++rs)
                    {
                        const int r = (rs0 + rs) / cfg.kw;
                        const int s = (rs0 + rs) % cfg.kw;
                        bn::cascade_atomic_add_f32(dw_view(K(k) + R(r) + S(s) + C(c)),
                                                   staged(k, r, s, c));
                    }
                    if(rs_remainder)
                    {
                        const int r = (rs0 + num_rs) / cfg.kw;
                        const int s = (rs0 + num_rs) % cfg.kw;
                        bn::cascade_atomic_add_f32(dw_view(K(k) + R(r) + S(s) + C(c)),
                                                   staged(k, r, s, c));
                    }
                }
            }
        };

        // P rank 0 holds the whole tile. With two P ranks, rank 1 stages its fp32 sums in its
        // copy and rank 0 adds them, fragment by fragment, to keep its registers in budget.
        if constexpr(cfg.tiles_p > 1)
        {
            static_assert(cfg.tiles_p == 2, "rank 0 adds the copy of one other P rank");
            if(wave_id_p != 0)
                store_tile<arch::ds_store_b128>(c_acc, dw_lds_view_part.offset(), dw_lds_layout);
            __syncthreads();
            if(wave_id_p == 0)
            {
                float* rank1 = dw_lds_view_part.moved_by(Pblock(1)).offset();
                static_for<a_frags>([&]<int rb>() {
                    static_for<reg_tiles_k>([&]<int kb>() {
                        bn::reg_tile<mat_c, 1, 1> other;
                        load_tile<arch::ds_load_b128>(other, rank1, [&](int, int, int c, int k) {
                            return dw_lds_layout(rb, kb, c, k);
                        });
                        c_acc.block(rb, kb).data += other.block(0, 0).data;
                    });
                });
            }
        }

        if constexpr(Write == DwWrite::atomic)
        {
            if(cfg.tiles_p == 1 || wave_id_p == 0)
                store_tile<arch::ds_store_b128>(c_acc, dw_lds_view_part.offset(), dw_lds_layout);
            __syncthreads();
            atomic_add(dw_tile_view());
        }
        else
        {
            using DwT = DwType<DT, Write>;
            // The tile TDM stores: dW's block in LDS as R × S × K × C, rows padded like the fp32
            // staging. An fp32 partial is P rank 0's staging copy itself; a 16-bit dW goes to its
            // own copy at the start of LDS, which ends before rank 1's copy.
            constexpr int dw_row = cfg.tile_size_c + Config::dw_lds_pad_dwords * 4 / sizeof(DwT);
            constexpr auto out_lds_shape = Kblock(cfg.tile_size_k) + Rblock(block_rows) +
                                           Sblock(cfg.kw) + Cblock(cfg.tile_size_c);
            constexpr auto out_lds_stride = Kblock(dw_row) +
                                            Rblock(cfg.kw * cfg.tile_size_k * dw_row) +
                                            Sblock(cfg.tile_size_k * dw_row) + Cblock(1);
            static_assert(cfg.tile_size_k * block_rows * cfg.kw * dw_row * sizeof(DwT) <=
                              Pblock(dw_lds_stride).get() * sizeof(float),
                          "the tile TDM stores must fit in P rank 0's staging copy");
            // docs/algorithms/details/direct/cdna5/direct-wgrad-dw-staging.md, "Bank conflicts".
            static_assert(Kblock(dw_lds_stride).get() * sizeof(float) / 16 % 2 == 1,
                          "the fp32 filter stride must be an odd number of 16-byte units");
            static_assert(dw_row * sizeof(DwT) / 16 % 2 == 1,
                          "the 16-bit filter stride must be an odd number of 16-byte units");
            static constexpr auto out_lds_layout = bn::named_view(0, out_lds_shape, out_lds_stride);
            const auto out_lds_view =
                bn::make_static_view<out_lds_layout>(reinterpret_cast<DwT*>(lds));

            // Waves 1 and up flush their parts of the tile; wave 0's TDM store flushes its own.
            if(wave_id_p == 0)
            {
                if constexpr(Write == DwWrite::store)
                {
                    using mat_dw =
                        arch::matrix<fp_fmt, cfg.wmma_size_c, cfg.wmma_size_k, bn::use::Acc>;
                    const auto out_lds_view_part = out_lds_view.dynamic().moved_by(
                        Kblock(wave_id_k * reg_stride_k) + Cblock(wave_id_c * reg_stride_c));
                    static_for<a_frags>([&]<int rb>() {
                        static_for<reg_tiles_k>([&]<int kb>() {
                            constexpr int cb = rb % reg_tiles_c;
                            constexpr int s  = rb / reg_tiles_c % cfg.kw;
                            constexpr int r  = rb / (reg_tiles_c * cfg.kw);
                            bn::reg_tile<mat_dw, 1, 1> rounded;
                            tile_cast(rounded, c_acc.template sub<1, 1>(rb, kb));
                            store_tile<arch::ds_store_b128>(
                                rounded, out_lds_view_part.offset(), [&](int, int, int c, int k) {
                                return out_lds_view_part.delta(Kblock(k + kb * cfg.wmma_size_k) +
                                                               Rblock(r) + Sblock(s) +
                                                               Cblock(c + cb * cfg.wmma_size_c));
                            });
                        });
                    });
                    if(wave_id != 0)
                        arch::publish_lds_to_tdm(static_cast<unsigned>(
                            reinterpret_cast<uintptr_t>(out_lds_view_part.offset())));
                }
                else
                {
                    store_tile<arch::ds_store_b128>(
                        c_acc, dw_lds_view_part.offset(), dw_lds_layout);
                    if(wave_id != 0)
                        arch::publish_lds_to_tdm(static_cast<unsigned>(
                            reinterpret_cast<uintptr_t>(dw_lds_view_part.offset())));
                }
            }
            __syncthreads();

            // One TDM op stores the tile; it clips the tile at the edges of dW.
            if(wave_id == 0)
            {
                bn::tdm_store(dw_tile_view(),
                              bn::mode_order<C, K, S, R>{},
                              out_lds_view,
                              bn::mode_order<Cblock, Kblock, Sblock, Rblock>{},
                              bn::tdm_pad)
                    .issue();
                // The store reads LDS after issue; wave 0 keeps the workgroup's LDS alive until
                // then.
                __builtin_amdgcn_s_wait_tensorcnt(0);
            }
        }
    }

private:
    // The main loops. Each runs the block's items and their P chunks; the producer waves top up the
    // rings at the start of a chunk (load_ahead), and every wave then runs the chunk's steps, which
    // alternate an operand load phase and an MMA phase between barriers. Rank 1 runs one phase
    // behind rank 0, so one rank's loads overlap the other's MMAs on every SIMD.
    //
    // A loop is a generic lambda over the wave's TDM stream and P rank, so each role runs its own
    // instance. PRank is the wave's P rank when tiles_p == 2, and 0 otherwise. Rank r runs the rows
    // p0 = step * tiles_p + r of each chunk, so p0 stays a compile-time constant per step.

    // Run the instance of loop for this wave's TDM stream and P rank.
    template <typename Loop>
    __device__ __forceinline__ void for_wave_role(Loop const& loop)
    {
        switch(wave_role(wave_id))
        {
        case WaveRole::in_tdm:
            loop.template operator()<WaveRole::in_tdm, 0>();
            break;
        case WaveRole::dy_tdm:
            loop.template operator()<WaveRole::dy_tdm, 0>();
            break;
        default:
            if constexpr(cfg.tiles_p == 2)
                if(wave_id_p == 1)
                {
                    loop.template operator()<WaveRole::regular, 1>();
                    break;
                }
            loop.template operator()<WaveRole::regular, 0>();
            break;
        }
    }

    // fp16, bf16 and fp32, which the WMMA reads as staged.
    __device__ __forceinline__ void main_loop_native(rt_c_acc& c_acc)
    {
        static_assert(!is_tf32 && num_passes == 1);
        // The loop reads its bounds from locals (LoopBounds).
        const LoopBounds bounds = read_loop_bounds();
        const auto [tile_size_n, h0_adj, qbegin, qcount, pcount, in_prange, dy_prange] = bounds;

        rt_a a;
        rt_b b;

        // Where the current item's rows start in the two rings.
        int in_ring0 = 0;
        int dy_ring0 = 0;

        for_wave_role([&]<WaveRole Role, int PRank>() {
            load_first_item<Role>(in_ring0, dy_ring0);

            // Offset the two ranks by one barrier phase to overlap operand loads and MMA.
            if(wave_rank == 1)
            {
                __builtin_amdgcn_s_barrier();
            }
            __builtin_amdgcn_sched_barrier(0);

#pragma nounroll
            for(int qchunk = 0; qchunk < qcount; qchunk += block_size_q)
            {
                const auto [w0, w0_adj] = q_window(qbegin + qchunk);
                auto in_view_q          = in_view.moved_by(W(w0));
                auto dy_view_q          = dy_view.moved_by(Q(qchunk));
#pragma nounroll
                for(int n = 0; n < tile_size_n; ++n)
                {
                    auto in_view_q_n = in_view_q.moved_by(N(n));
                    auto dy_view_q_n = dy_view_q.moved_by(N(n));

#pragma nounroll
                    for(int pchunk = 0; pchunk < pcount; pchunk += cfg.chunk_size_p)
                    {
                        load_ahead<Role>(qchunk,
                                         n,
                                         pchunk,
                                         in_ring0,
                                         dy_ring0,
                                         w0_adj,
                                         in_view_q_n,
                                         dy_view_q_n,
                                         dy_view_q,
                                         bounds);

                        const auto in_ring_offset = (in_ring0 + pchunk * ring_stride_h) % ring_h;
                        const auto dy_ring_offset = (dy_ring0 + pchunk) % cfg.ring_size_p;
                        // With another item to come, the top of the next chunk issues requests that
                        // wrap onto this chunk's last rows, the halo of its last step: the item's
                        // last chunk issues the next item's prefill, and the next item's first
                        // chunk its first lookahead request. With one filter row per block there is
                        // no halo: the item reserves no halo chunk and the requests miss those rows
                        // by a chunk.
                        const bool next_wraps =
                            block_rows > 1 && pchunk + 2 * cfg.chunk_size_p >= pcount &&
                            (n + 1 < tile_size_n || qchunk + block_size_q < qcount);

                        // The TDM producers' last step of the chunk. Their wait there, before a
                        // barrier, vouches for the lookahead the other rank reads next.
                        constexpr int chunk_steps = cfg.chunk_size_p / cfg.tiles_p;
#pragma unroll
                        for(int step = 0; step < chunk_steps; ++step)
                        {
                            const int p0 = step * cfg.tiles_p + PRank;
                            load_tile<operand_ds_load_inst>(
                                b, dy_row(dy_ring_offset + p0), dy_row_layout());
                            load_in(a,
                                    in_ring_offset + p0 * ring_stride_h,
                                    p0 * ring_stride_h + halo_h >= chunk_h);
                            if(wave_rank == 1 && step == chunk_steps - 1 && next_wraps)
                            {
                                // A barrier does not retire LDS loads; rank 1 retires them before
                                // its WMMAs, in the phase where the producers issue those requests
                                // over this step's halo rows. Rank 0 retires its loads a phase
                                // before the producers issue.
                                llvm_amdgcn_s_wait_dscnt(0);
                            }
                            __builtin_amdgcn_s_barrier();
                            __builtin_amdgcn_sched_barrier(0);

                            __builtin_amdgcn_s_setprio(1);
                            mma<bn::walk_order::gray, bn::reuse_priority::a>(c_acc, a, b, c_acc);
                            __builtin_amdgcn_s_setprio(0);
                            if(step == chunk_steps - 1)
                                __builtin_amdgcn_s_wait_tensorcnt(0);
                            __builtin_amdgcn_s_barrier();
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                    in_ring0 = (in_ring0 + in_prange) % ring_h;
                    dy_ring0 = (dy_ring0 + dy_prange) % cfg.ring_size_p;
                }
            }
            if(wave_rank == 0)
            {
                __builtin_amdgcn_s_barrier();
            }
            __builtin_amdgcn_sched_barrier(0);
        });
    }

    // TF32, whose rows the waves split in LDS into bf16 planes (split_row) one step ahead of the
    // operand loads. With plane passes, a step takes two load and MMA phase pairs.
    __device__ __forceinline__ void main_loop_tf32(rt_c_acc& c_acc)
    {
        static_assert(is_tf32);
        const int lane = bn::lane_id();
        // The loop reads its bounds from locals (LoopBounds).
        const LoopBounds bounds = read_loop_bounds();
        const auto [tile_size_n, h0_adj, qbegin, qcount, pcount, in_prange, dy_prange] = bounds;

        rt_a a;
        rt_b b;

        // Where the current item's rows start in the two rings.
        int in_ring0 = 0;
        int dy_ring0 = 0;

        for_wave_role([&]<WaveRole Role, int PRank>() {
            load_first_item<Role>(in_ring0, dy_ring0);
            // Rank 1 splits each later item's head at the end of the item before it.
            split_head<cfg.block_size()>(in_ring0, dy_ring0, wave_id * arch::wave_size + lane);
            __syncthreads();

            // Offset the two ranks by one barrier phase to overlap operand loads and MMA.
            if(wave_rank == 1)
            {
                __builtin_amdgcn_s_barrier();
            }
            __builtin_amdgcn_sched_barrier(0);

#pragma nounroll
            for(int qchunk = 0; qchunk < qcount; qchunk += block_size_q)
            {
                const auto [w0, w0_adj] = q_window(qbegin + qchunk);
                auto in_view_q          = in_view.moved_by(W(w0));
                auto dy_view_q          = dy_view.moved_by(Q(qchunk));
#pragma nounroll
                for(int n = 0; n < tile_size_n; ++n)
                {
                    auto in_view_q_n = in_view_q.moved_by(N(n));
                    auto dy_view_q_n = dy_view_q.moved_by(N(n));

#pragma nounroll
                    for(int pchunk = 0; pchunk < pcount; pchunk += cfg.chunk_size_p)
                    {
                        load_ahead<Role>(qchunk,
                                         n,
                                         pchunk,
                                         in_ring0,
                                         dy_ring0,
                                         w0_adj,
                                         in_view_q_n,
                                         dy_view_q_n,
                                         dy_view_q,
                                         bounds);

                        const auto in_ring_offset = (in_ring0 + pchunk * ring_stride_h) % ring_h;
                        const auto dy_ring_offset = (dy_ring0 + pchunk) % cfg.ring_size_p;
                        const bool last_chunk     = pchunk + cfg.chunk_size_p >= pcount;

                        // Split the rows the next iteration adds while it loads: the dY row p0 + 1
                        // and the input row p0 + block_rows. With tiles_p == 1 both ranks run every
                        // row, so rank 0 splits the dY row and rank 1 the input row; P ranks run
                        // alternate rows, so each splits both. After an item's last iteration, rank
                        // 1 splits the next item's head instead.
                        auto const split_ahead = [&](int p0) {
                            const int rank_lane = wave_id % simds_per_wgp * arch::wave_size + lane;
                            auto const split_dy = [&] {
                                split_row<false, threads_per_rank>(
                                    (dy_ring_offset + p0 + 1) % cfg.ring_size_p, rank_lane);
                            };
                            auto const split_in = [&] {
                                split_row<true, threads_per_rank>(
                                    (in_ring_offset + p0 + block_rows) % ring_h, rank_lane);
                            };
                            if(!(last_chunk && p0 == cfg.chunk_size_p - 1))
                            {
                                if constexpr(cfg.tiles_p == 2)
                                {
                                    split_dy();
                                    __builtin_amdgcn_sched_barrier(0);
                                    split_in();
                                }
                                else if(wave_rank == 0)
                                    split_dy();
                                else
                                    split_in();
                            }
                            else if(wave_rank == 1 &&
                                    (n + 1 < tile_size_n || qchunk + block_size_q < qcount))
                            {
                                split_head<threads_per_rank>((in_ring0 + in_prange) % ring_h,
                                                             (dy_ring0 + dy_prange) %
                                                                 cfg.ring_size_p,
                                                             rank_lane);
                            }
                        };

                        // The TDM producers' last step of the chunk. Their wait there, before a
                        // barrier, vouches for the lookahead the other rank reads or splits next.
                        constexpr int chunk_steps = cfg.chunk_size_p / cfg.tiles_p;
#pragma unroll
                        for(int step = 0; step < chunk_steps; ++step)
                        {
                            const int p0 = step * cfg.tiles_p + PRank;
                            bn::static_unroll<num_passes>([&](auto pass) {
                                load_operands_tf32<pass>(a,
                                                         b,
                                                         dy_ring_offset + p0,
                                                         in_ring_offset + p0 * ring_stride_h,
                                                         p0 * ring_stride_h + halo_h >= chunk_h);
                                if constexpr(pass == 0)
                                    split_ahead(p0);
                                // The barrier publishes this phase's splits. Rank 1 splits the next
                                // chunk's halo row in its coming phase, so the TDM lookahead has to
                                // land before this one ends, not after the MMA phase.
                                llvm_amdgcn_s_wait_dscnt(0);
                                if(pass == 0 && step == chunk_steps - 1)
                                    __builtin_amdgcn_s_wait_tensorcnt(0);
                                __builtin_amdgcn_s_barrier();
                                __builtin_amdgcn_sched_barrier(0);

                                __builtin_amdgcn_s_setprio(1);
                                mma_pass_tf32<pass>(c_acc, a, b);
                                __builtin_amdgcn_s_setprio(0);
                                __builtin_amdgcn_s_barrier();
                                __builtin_amdgcn_sched_barrier(0);
                            });
                        }
                    }
                    in_ring0 = (in_ring0 + in_prange) % ring_h;
                    dy_ring0 = (dy_ring0 + dy_prange) % cfg.ring_size_p;
                }
            }
            if(wave_rank == 0)
            {
                __builtin_amdgcn_s_barrier();
            }
            __builtin_amdgcn_sched_barrier(0);
        });
    }

    T* lds;
    DwType<DT, Write>* dw;
    int batch_size;
    int groups;
    int c_per_group;
    int k_per_group;
    int hi;
    int wi;
    int ho;
    int wo;
    int py;
    int px;

    int wave_id;
    int wave_id_c;
    int wave_id_k;
    int wave_id_p;
    int wave_rank;

    // Where the block works: set_block() takes the origin and derives the output range from it,
    // prologue() derives the input window.
    TileOrigin blk;
    OutputRange range;
    InputWindow win;

    // The views at the origin of the problem; prologue() moves them to the block.
    in_view_t in_base;
    dy_view_t dy_base;
    in_view_t in_view;
    dy_view_t dy_view;
    dy_lds_view_t dy_lds_view;
    in_lds_view_t in_lds_view;
    in_operand_view_t in_operand_view;
    dy_operand_view_t dy_operand_view;

    // The in_tdm and dy_tdm waves stream the operands into their rings, a request at a time. Their
    // descriptors are anchored at the block in prologue() and updated by prefill_in(),
    // prefill_dy() and main_loop().
    in_tdm_t in_tdm;
    dy_tdm_t dy_tdm;
};

template <Config cfg, hipconv::DataType DT, DwWrite Write = DwWrite::atomic>
__device__ void conv2d_direct_wgrad_cdna5_nhwc_impl(const ToType<DT>* __restrict__ in,
                                                    const ToType<DT>* __restrict__ dy,
                                                    DwType<DT, Write>* __restrict__ dw,
                                                    int batch_size,
                                                    int groups,
                                                    int c_per_group,
                                                    int k_per_group,
                                                    int hi,
                                                    int wi,
                                                    int64_t in_stride_n,
                                                    int64_t in_stride_h,
                                                    int64_t in_stride_w,
                                                    int ho,
                                                    int wo,
                                                    int py,
                                                    int px,
                                                    int row_splits,
                                                    int col_splits)
{
    using kernel_t = Conv2dDirectWgradNhwc<cfg, DT, Write>;

    __shared__ ToType<DT> lds[kernel_t::lds_size];

    const TileOrigin origin = decode_tile(cfg,
                                          blockIdx.x,
                                          blockIdx.y,
                                          blockIdx.z,
                                          gridDim.z,
                                          batch_size,
                                          k_per_group,
                                          row_splits,
                                          col_splits);
    // A launch can have more batch splits than slices with images; return before
    // building the kernel's descriptors and views.
    if(origin.tile_size_n == 0)
        return;

    kernel_t kernel(lds,
                    in,
                    dy,
                    dw,
                    batch_size,
                    groups,
                    c_per_group,
                    k_per_group,
                    hi,
                    wi,
                    in_stride_n,
                    in_stride_h,
                    in_stride_w,
                    ho,
                    wo,
                    py,
                    px);

    if(!kernel.set_block(origin))
        return;

    typename kernel_t::rt_c_acc c_acc = {};
    kernel.prologue();
    kernel.main_loop(c_acc);
    kernel.epilogue(c_acc);
}

// The kernel's entry point. Write selects how a workgroup writes dW (DwWrite): a 16-bit dW of a
// launch with one slice is stored, the slices of a launch that writes partials store fp32
// partials to the workspace, and the batch splits of any other fp32 dW add into it atomically.
template <Config cfg, hipconv::DataType DT, DwWrite Write>
__launch_bounds__(cfg.block_size(), cfg.waves_per_simd()) __global__
    void conv2d_direct_wgrad_nhwc_cdna5(const ToType<DT>* __restrict__ in,
                                        const ToType<DT>* __restrict__ dy,
                                        DwType<DT, Write>* __restrict__ dw,
                                        int batch_size,
                                        int groups,
                                        int c_per_group,
                                        int k_per_group,
                                        int hi,
                                        int wi,
                                        int64_t in_stride_n,
                                        int64_t in_stride_h,
                                        int64_t in_stride_w,
                                        int ho,
                                        int wo,
                                        int py,
                                        int px,
                                        int row_splits,
                                        int col_splits)
{
    conv2d_direct_wgrad_cdna5_nhwc_impl<cfg, DT, Write>(in,
                                                        dy,
                                                        dw,
                                                        batch_size,
                                                        groups,
                                                        c_per_group,
                                                        k_per_group,
                                                        hi,
                                                        wi,
                                                        in_stride_n,
                                                        in_stride_h,
                                                        in_stride_w,
                                                        ho,
                                                        wo,
                                                        py,
                                                        px,
                                                        row_splits,
                                                        col_splits);
}

constexpr int reduce_threads = 256;

// Sums the fp32 partials of the launch's slices into dW, rounding the sum to a 16-bit dW's type.
//
// Ways groups of threads share a block's elements, reduce_vec_elems per thread: group w sums the
// splits w, w + Ways, ..., and group 0 adds the other groups' sums in order through LDS, so the
// result does not depend on timing. Ways > 1 keeps a small dW of many splits from chaining every
// split's load in one thread. The last thread with elements takes the dw_elems % reduce_vec_elems
// that do not fill a vector and discards the padding partial_stride reads past them.
template <typename T, int Ways>
__launch_bounds__(reduce_threads) __global__
    void reduce_partials_cdna5(T* __restrict__ dw,
                               const float* __restrict__ partials,
                               int64_t dw_elems,
                               int splits)
{
    using vec_t          = packed_vec_t<float, reduce_vec_elems>;
    constexpr int cols   = reduce_threads / Ways;
    const int way        = threadIdx.x / cols;
    const int col        = threadIdx.x % cols;
    const int64_t stride = partial_stride(dw_elems);
    const int64_t i      = (int64_t{blockIdx.x} * cols + col) * reduce_vec_elems;

    vec_t sum = {};
    if(i < dw_elems)
#pragma unroll 8
        for(int z = way; z < splits; z += Ways)
            sum += *reinterpret_cast<const vec_t*>(partials + z * stride + i);
    if constexpr(Ways > 1)
    {
        __shared__ vec_t sums[reduce_threads];
        sums[threadIdx.x] = sum;
        __syncthreads();
        if(way != 0)
            return;
#pragma unroll
        for(int w = 1; w < Ways; ++w)
            sum += sums[w * cols + col];
    }
    if(i >= dw_elems)
        return;

    if(i + reduce_vec_elems <= dw_elems)
        *reinterpret_cast<packed_vec_t<T, reduce_vec_elems>*>(dw + i) = packed_convert<T>(sum);
    else
        for(int j = 0; j < dw_elems - i; ++j)
            dw[i + j] = static_cast<T>(sum[j]);
}

// Calls f.template operator()<Ways>() with the thread groups reduce_partials_cdna5 uses for
// `splits` splits: 16 from 128 splits, else the largest of 8, 4 and 2 that does not exceed
// `splits`, and 2 below that. 16 ways take 256 to 768 splits from 32-96 to 16-48 chained loads per
// thread.
template <class F>
decltype(auto) dispatch_ways(int splits, F&& f)
{
    if(splits >= 128)
        return f.template operator()<16>();
    if(splits >= 8)
        return f.template operator()<8>();
    if(splits >= 4)
        return f.template operator()<4>();
    return f.template operator()<2>();
}

// Workgroups of reduce_partials_cdna5<T, Ways> for dw_elems elements.
template <int Ways>
unsigned reduce_blocks(int64_t dw_elems)
{
    constexpr int64_t elems_per_block = reduce_threads / Ways * reduce_vec_elems;
    return static_cast<unsigned>(divup(dw_elems, elems_per_block));
}

template <typename T>
void reduce_partials(T* dw, const float* partials, int64_t dw_elems, int splits, hipStream_t stream)
{
    dispatch_ways(splits, [&]<int Ways>() {
        reduce_partials_cdna5<T, Ways>
            <<<reduce_blocks<Ways>(dw_elems), reduce_threads, 0, stream>>>(
                dw, partials, dw_elems, splits);
    });
}

// The convolution the kernel runs: the layer's input subsampled by gcd(stride, dilation) along
// each axis (reduce_axes), which it reads from the first input of the subgrids (in_shift elements
// into the input) with the strides of the subgrids, like the direct kernel's kernel_shape. dY is
// the layer's.
struct KernelShape
{
    Axis h, w;
    int64_t in_shift;
    int64_t in_stride_n, in_stride_h, in_stride_w;
};

inline KernelShape kernel_shape(const hipconv::ConvParams& par)
{
    const auto [ah, aw] = reduce_axes(par);
    const int64_t pixel = int64_t(par.groups) * par.channels_per_group();
    const int64_t row   = int64_t(par.w) * pixel;
    return {.h           = ah,
            .w           = aw,
            .in_shift    = ah.in_off * row + aw.in_off * pixel,
            .in_stride_n = int64_t(par.h) * row,
            .in_stride_h = ah.factor * row,
            .in_stride_w = aw.factor * pixel};
}

// Workspace bytes: the fp32 partials of the active slices, one per batch split with images and
// row and column split, when the launch writes partials (Config::writes_partials).
inline size_t
workspace_bytes(const hipconv::ConvParams& par, int batch_splits, int slice_splits, bool partials)
{
    if(!partials)
        return 0;
    return static_cast<size_t>(active_splits(par.n, batch_splits)) * slice_splits *
           partial_stride(dw_elems(par)) * sizeof(float);
}

// How a launch of cfg writes dW: a launch that writes partials (Config::writes_partials) stores
// each slice's fp32 partial to the workspace, and reduce_partials_cdna5 sums them into dW.
// Otherwise a 16-bit dW, of one slice, is stored by the kernel, and an fp32 dW is cleared and every
// batch split adds into it atomically.
inline DwWrite dw_write(const Config& cfg, const hipconv::ConvParams& par, int cu_count)
{
    if(cfg.writes_partials(par, cu_count))
        return DwWrite::partials;
    return par.weight_grad_type == hipconv::DataType::fp32 ? DwWrite::atomic : DwWrite::store;
}

// The slices that get images and write partials: the batch splits with images times the row and
// column splits.
inline int active_slices(const Config& cfg, const hipconv::ConvParams& par, int cu_count)
{
    const auto plan = cfg.split_plan(par, cu_count);
    return active_splits(par.n, cfg.batch_splits(par, cu_count)) * plan.rows * plan.cols;
}

// Calls f.template operator()<DT>() with the data type DT that cfg runs on par. A 4-byte config
// runs one type, which wmma_size_q names (supports_dtype).
template <Config cfg, class F>
decltype(auto) dispatch_type(const hipconv::ConvParams& par, F&& f)
{
    if constexpr(cfg.is_fp32())
        return f.template operator()<hipconv::DataType::fp32>();
    else if constexpr(cfg.elem_bytes == 4)
        return f.template operator()<hipconv::DataType::tf32>();
    else if(par.input_type == hipconv::DataType::bf16)
        return f.template operator()<hipconv::DataType::bf16>();
    else
        return f.template operator()<hipconv::DataType::fp16>();
}

template <Config cfg>
KernelHandles kernel_handles(const hipconv::Device& dev, const hipconv::ConvParams& par)
{
    return dispatch_type<cfg>(par, [&]<hipconv::DataType DT>() {
        KernelHandles handles;
        switch(dw_write(cfg, par, dev.cu_count))
        {
        case DwWrite::atomic:
            handles.main = kernel_handle(conv2d_direct_wgrad_nhwc_cdna5<cfg, DT, DwWrite::atomic>);
            break;
        case DwWrite::store:
            if constexpr(cfg.elem_bytes == 2)
                handles.main =
                    kernel_handle(conv2d_direct_wgrad_nhwc_cdna5<cfg, DT, DwWrite::store>);
            break;
        case DwWrite::partials:
            handles.main =
                kernel_handle(conv2d_direct_wgrad_nhwc_cdna5<cfg, DT, DwWrite::partials>);
            handles.reduce = dispatch_ways(active_slices(cfg, par, dev.cu_count), [&]<int Ways>() {
                return par.weight_grad_type == hipconv::DataType::fp32
                           ? kernel_handle(reduce_partials_cdna5<float, Ways>)
                           : kernel_handle(reduce_partials_cdna5<ToType<DT>, Ways>);
            });
            break;
        }
        return handles;
    });
}

// `wei` carries dY and `out` dW, fp32 or the operand type, written as dw_write describes.
template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const hipconv::Device& dev,
                 const hipconv::ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    const int splits        = static_cast<int>(lp.grid.z);
    const auto plan         = cfg.split_plan(par, dev.cu_count);
    const int slice_splits  = plan.rows * plan.cols;
    const KernelShape shape = kernel_shape(par);

    auto typed_launch = [&]<hipconv::DataType DT>() {
        using dtype = ToType<DT>;
        auto conv   = [&]<DwWrite Write>(DwType<DT, Write>* dw) {
            conv2d_direct_wgrad_nhwc_cdna5<cfg, DT, Write>
                <<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                    static_cast<const dtype*>(in) + shape.in_shift,
                    static_cast<const dtype*>(wei),
                    dw,
                    par.n,
                    par.groups,
                    par.channels_per_group(),
                    par.filters_per_group(),
                    shape.h.in_size,
                    shape.w.in_size,
                    shape.in_stride_n,
                    shape.in_stride_h,
                    shape.in_stride_w,
                    par.p,
                    par.q,
                    shape.h.pad,
                    shape.w.pad,
                    plan.rows,
                    plan.cols);
        };

        auto write_partials = [&]<typename T>(T* dw) {
            if(workspace == nullptr)
                throw HipError(hipErrorInvalidValue, "direct_wgrad's partials need a workspace");
            auto* partials = static_cast<float*>(workspace);
            conv.template operator()<DwWrite::partials>(partials);
            reduce_partials(dw,
                            partials,
                            dw_elems(par),
                            active_splits(par.n, splits / slice_splits) * slice_splits,
                            stream);
        };
        switch(dw_write(cfg, par, dev.cu_count))
        {
        case DwWrite::store:
            if constexpr(cfg.elem_bytes == 2)
                conv.template operator()<DwWrite::store>(static_cast<dtype*>(out));
            return;
        case DwWrite::partials:
            if(par.weight_grad_type == hipconv::DataType::fp32)
                write_partials(static_cast<float*>(out));
            else if constexpr(cfg.elem_bytes == 2)
                write_partials(static_cast<dtype*>(out));
            return;
        case DwWrite::atomic:
            break;
        }
        HIP_CHECK(hipMemsetAsync(out, 0, ConvSize(par).weight_grad_bytes(), stream));
        conv.template operator()<DwWrite::atomic>(static_cast<float*>(out));
    };
    dispatch_type<cfg>(par, typed_launch);
}

// The passes of a launch of `lp` (see launch_impl): a clear of an fp32 dW that takes atomic adds,
// the conv, and the reduction of the slices' partials;
// docs/algorithms/details/direct/cdna5/direct-launch-cost.md.
inline LaunchCost launch_cost(const Config& cfg,
                              const LaunchParams& lp,
                              const hipconv::ConvParams& par,
                              const KernelHandles& kernels,
                              int cu_count)
{
    const auto plan       = cfg.split_plan(par, cu_count);
    const int active      = active_slices(cfg, par, cu_count);
    const auto [ah, aw]   = reduce_axes(par);
    const int block_rows  = cfg.tile_size_r;
    const bool phase_h    = block_rows == 1 && cfg.stride_h > 1;
    const int halo_h      = cfg.halo_rows();
    const int prefill     = cfg.prefill_chunks();
    const double elem     = cfg.elem_bytes;
    const double blocks_c = static_cast<double>(cfg.blocks_c(par));
    const double blocks_k = divup(par.filters_per_group(), cfg.tile_size_k);
    const DwWrite write   = dw_write(cfg, par, cu_count);

    // Summed over the filter-row blocks: output rows computed, dY rows read and X rows read; and
    // the number of blocks that have rows to compute.
    double rows = 0, dy_rows = 0, in_rows = 0, live_blocks = 0;
    for(int tile_r = 0; tile_r < cfg.kh; tile_r += block_rows)
    {
        const int phase_row = tile_r * cfg.dilation_h - ah.pad;
        const int phase     = phase_h ? phase_row & (cfg.stride_h - 1) : 0;
        const int phase_pad = phase_h ? (phase - phase_row) / cfg.stride_h : 0;
        const Axis axis_h =
            phase_h ? Axis{.in_size =
                               ah.in_size > phase ? (ah.in_size - phase - 1) / cfg.stride_h + 1 : 0,
                           .pad = phase_pad}
                    : Axis{.stride   = cfg.stride_h,
                           .dilation = cfg.dilation_h,
                           .in_size  = ah.in_size,
                           .pad      = ah.pad};
        const int tap_r        = phase_h ? 0 : tile_r;
        const TapRange p_range = tap_range(axis_h, par.p, tap_r, tap_r + block_rows - 1);
        if(p_range.size() <= 0)
            continue;
        // Each row split stages its own segment, prefill and halo included.
        for(int split = 0; split < plan.rows; ++split)
        {
            const RowSegment seg = row_segment(p_range.size(), cfg.chunk_size_p, plan.rows, split);
            if(seg.count <= 0)
                continue;
            const int pbegin = p_range.begin + seg.begin;
            const int padded = make_divisible(seg.count, cfg.chunk_size_p);
            const int h0_adj =
                block_rows == 1
                    ? 0
                    : std::max(0, ah.pad - tile_r * cfg.dilation_h - pbegin * cfg.stride_h);
            const int hbegin =
                phase_h ? std::max(0, pbegin - phase_pad)
                        : std::max(0, pbegin * cfg.stride_h + tile_r * cfg.dilation_h - ah.pad);
            // The rows of the kernel's in_prange and dy_prange: whole chunks, at least
            // prefill_chunks() of each. A row split clips dY to its segment.
            const int in_staged = std::max(prefill,
                                           divup((padded - 1) * cfg.ring_stride_h() + halo_h + 1,
                                                 cfg.chunk_rows_h())) *
                                  cfg.chunk_rows_h();
            const int dy_staged = std::max(prefill * cfg.chunk_size_p, padded);
            rows += padded;
            dy_rows += std::min(dy_staged, plan.rows > 1 ? seg.count : par.p - pbegin);
            in_rows += std::max(0, std::min(in_staged - h0_adj, axis_h.in_size - hbegin));
        }
        live_blocks += 1;
    }

    // Columns of dY and X that the Q windows read, and the windows.
    const TapRange q_range = tap_range(aw, par.q, 0, cfg.kw - 1);
    double windows = 0, dy_cols = 0, in_cols = 0;
    for(int q = q_range.begin; q < q_range.end; q += cfg.wmma_size_q)
    {
        const int w0     = q * cfg.stride_w - aw.pad;
        const int w0_adj = std::max(0, -w0);
        windows += 1;
        dy_cols += std::min(cfg.wmma_size_q, par.q - q);
        in_cols += std::max(0, std::min(cfg.input_w() - w0_adj, aw.in_size - std::max(0, w0)));
    }
    if(q_range.size() <= 0)
        rows = live_blocks = 0;

    // Every image runs once per (C tile, K tile, filter-row block) of each group.
    const double images = static_cast<double>(par.n) * par.groups;
    const double flops  = 2.0 * images * blocks_c * blocks_k * rows * windows * cfg.wmma_size_q *
                         cfg.tile_size_c * cfg.tile_size_k * block_rows * cfg.kw;
    const double dw_elems_f32 = static_cast<double>(dw_elems(par)) * sizeof(float);
    // Bytes each batch split adds atomically to an fp32 dW, per filter-row block with rows.
    const double block_dw_bytes =
        static_cast<double>(par.k) * par.channels_per_group() * block_rows * cfg.kw * sizeof(float);

    LaunchCost cost;
    if(write == DwWrite::atomic)
        cost.add({.kind = "memset", .bytes_written = dw_elems_f32});
    PassCost conv     = conv_pass(lp, kernels.main, cu_count);
    conv.matrix_flops = wmmas_per_product(cfg.elem_bytes == 4 && !cfg.is_fp32()) * flops;
    conv.matrix_cycles =
        wmma_cycles(conv.matrix_flops, cfg.is_fp32() ? WMMA_16X16X4_F32 : WMMA_16X16X32);
    conv.bytes_read = elem * images *
                      (par.filters_per_group() * blocks_c * dy_rows * dy_cols +
                       par.channels_per_group() * blocks_k * in_rows * in_cols);
    switch(write)
    {
    case DwWrite::atomic:
        conv.atomic_bytes = active * live_blocks * block_dw_bytes;
        break;
    case DwWrite::store:
        conv.bytes_written = result_bytes(par);
        break;
    case DwWrite::partials:
        conv.bytes_written = active * dw_elems_f32;
        break;
    }
    cost.add(conv);
    if(write == DwWrite::partials)
    {
        const auto blocks =
            dispatch_ways(active, [&]<int Ways>() { return reduce_blocks<Ways>(dw_elems(par)); });
        // reduce_partials_cdna5 reads whole four-float vectors, each split's padding included.
        const double partials_read =
            active * static_cast<double>(partial_stride(dw_elems(par))) * sizeof(float);
        cost.add(
            {.kind           = "reduce",
             .grid           = blocks,
             .block          = reduce_threads,
             .tasks          = blocks,
             .waves_per_simd = resident_waves(kernels.reduce, blocks, reduce_threads, 0, cu_count),
             .other_flops    = (active - 1) * static_cast<double>(dw_elems(par)),
             .bytes_read     = partials_read,
             .bytes_written  = result_bytes(par)});
    }
    return cost;
}

// Whether the configuration's operands are of type dt. At four bytes, wmma_size_q tells TF32 from
// fp32 (Config::elem_bytes).
inline bool supports_dtype(const Config& cfg, hipconv::DataType dt)
{
    if(cfg.elem_bytes == 2)
        return sizeof_data_type(dt) == 2;
    if(cfg.elem_bytes == 4)
        return cfg.is_fp32() ? dt == hipconv::DataType::fp32
                             : cfg.wmma_size_q == 32 && dt == hipconv::DataType::tf32;
    return false;
}

// Whether the layer's stride and dilation, after subsampling, are the configuration's.
inline bool fits_stride(const Config& cfg, const ConvParams& par)
{
    const auto [ah, aw] = reduce_axes(par);
    return ah.stride == cfg.stride_h && aw.stride == cfg.stride_w &&
           ah.dilation == cfg.dilation_h && aw.dilation == cfg.dilation_w;
}

// Whether the configuration runs the layer: operand type, filter, stride and dilation.
//
// fits_counters precedes fits_stride, whose arithmetic it bounds. The host-only autoshard tools
// compile Config, so the direct kernels keep their layer checks out of it.
inline bool accepts(const Config& cfg, const ConvParams& par)
{
    return supports_dtype(cfg, par.input_type) && par.kh == cfg.kh && par.kw == cfg.kw &&
           cfg.fits_launch(par) && cfg.fits_counters(par) && fits_stride(cfg, par);
}

class Direct_WgradConvKernel : public DirectConvKernel
{
public:
    constexpr Direct_WgradConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "direct_wgrad";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        const bool ok_16bit =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.weight_type == par.input_type && par.output_grad_type() == par.input_type;
        const bool ok_tf32 = par.input_type == DataType::tf32 &&
                             par.weight_type == DataType::tf32 &&
                             par.output_grad_type() == DataType::fp32;
        const bool ok_fp32 = par.input_type == DataType::fp32 &&
                             par.weight_type == DataType::fp32 &&
                             par.output_grad_type() == DataType::fp32;
        if(!ok_16bit && !ok_tf32 && !ok_fp32)
            return false;
        // dW is fp32, or for 16-bit operands their own type.
        if(par.weight_grad_type != DataType::fp32 &&
           !(ok_16bit && par.weight_grad_type == par.input_type))
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.direction != Direction::Wgrad)
            return false;
        // Patch-embedding wgrad goes to patch_embed: each input pixel feeds one tap, so the TDM
        // input loads limit direct_wgrad. Padded patches stay here; patch_embed is untimed on them.
        if(explicit_gemm::is_patch_embedding(par) && par.pad_h == 0 && par.pad_w == 0)
            return false;
        // reject depthwise
        if(par.k == par.c && par.channels_per_group() == 1)
            return false;
        return true;
    }

    // Config::fits_launch stands in for the direct kernel's grid_fits(get_launch_params()) test.
    bool is_valid_config(const hipconv::Device& /*dev*/,
                         const hipconv::ConvParams& par) const override
    {
        return accepts(cfg_, par);
    }

    // Each accumulator chains one WMMA per output row, Q block and image of its batch slice. A Q
    // block is the Q columns of one WMMA: the Q window for the 16-bit types and TF32, every fourth
    // column of it for fp32 (window_q). With tiles_p == 2 the P ranks take alternate rows into
    // separate accumulators. WMMAs over padding multiply zeros, which cannot round, so the chain
    // counts only the rows and Q blocks whose input the tap reads.
    ReductionShape get_reduction_shape(const hipconv::Device& dev,
                                       const hipconv::ConvParams& par) const override
    {
        // Filter row r reads input row p × stride_h + r × dilation_h - pad_h for output row p.
        const auto [ah, aw] = reduce_axes(par);
        int rows            = 0;
        for(int r = 0; r < cfg_.kh; ++r)
            rows = std::max(rows, tap_range(ah, par.p, r, r).size());
        // Filter column s does the same along Q, in the kernel's Q windows from qbegin: n of a
        // window's columns touch min(n, q_blocks) of its Q blocks, so every window between the
        // first and the last touches all q_blocks.
        const int qbegin = tap_range(aw, par.q, 0, cfg_.kw - 1).begin;
        const int window = cfg_.wmma_size_q;
        const int qb     = cfg_.q_blocks();
        int q_blocks     = 0;
        for(int s = 0; s < cfg_.kw; ++s)
        {
            const TapRange cols = tap_range(aw, par.q, s, s);
            if(cols.size() <= 0)
                continue;
            const int q0     = cols.begin - qbegin;
            const int q1     = cols.end - qbegin;
            const int first  = q0 / window;
            const int last   = (q1 - 1) / window;
            const int blocks = first == last
                                   ? std::min(q1 - q0, qb)
                                   : std::min((first + 1) * window - q0, qb) +
                                         (last - first - 1) * qb + std::min(q1 - last * window, qb);
            q_blocks         = std::max(q_blocks, blocks);
        }
        const int splits = cfg_.batch_splits(par, dev.cu_count);
        const auto plan  = cfg_.split_plan(par, dev.cu_count);
        const int images = divup(par.n, splits);
        const int active = active_splits(par.n, splits) * plan.rows * plan.cols;
        // A segment's share of the taps' union bounds a tap's rows in it; columns likewise.
        const int union_chunks =
            divup(std::max(0, tap_range(ah, par.p, 0, cfg_.kh - 1).size()), cfg_.chunk_size_p);
        const int seg_rows = std::min(rows, divup(union_chunks, plan.rows) * cfg_.chunk_size_p);
        const int union_windows =
            divup(std::max(0, tap_range(aw, par.q, 0, cfg_.kw - 1).size()), cfg_.wmma_size_q);
        const int seg_q_blocks = std::min(q_blocks, divup(union_windows, plan.cols) * qb);
        const size_t chain =
            static_cast<size_t>(seg_q_blocks) * images * divup(seg_rows, cfg_.tiles_p);
        return {.instruction_k = cfg_.wmma_q(),
                .chain         = chain,
                .partials      = static_cast<size_t>(cfg_.tiles_p - 1 + active - 1)};
    }

    // A 16-bit dW is stored once, and partials are summed in a fixed order. An fp32 dW without
    // partials takes every batch split's atomic add.
    bool is_deterministic(const hipconv::Device& dev, const hipconv::ConvParams& par) const override
    {
        return par.weight_grad_type != DataType::fp32 || cfg_.writes_partials(par, dev.cu_count);
    }

    size_t get_workspace_size(const hipconv::Device& dev,
                              const hipconv::ConvParams& par) const override
    {
        const auto plan = cfg_.split_plan(par, dev.cu_count);
        return workspace_bytes(par,
                               cfg_.batch_splits(par, dev.cu_count),
                               plan.rows * plan.cols,
                               cfg_.writes_partials(par, dev.cu_count));
    }

    LaunchCost get_launch_cost(const hipconv::Device& dev,
                               const hipconv::ConvParams& par) const override
    {
        return launch_cost(
            cfg_, get_launch_params(dev, par), par, launched_kernels(dev, par), dev.cu_count);
    }

    LaunchParams get_launch_params(const hipconv::Device& dev,
                                   const hipconv::ConvParams& par) const override
    {
        LaunchParams launch;
        launch.grid       = dim3(grid_extent(cfg_.blocks_c(par)),
                           grid_extent(cfg_.grid_y(par)),
                           cfg_.grid_z(par, dev.cu_count));
        launch.block_size = dim3(cfg_.block_size(), 1, 1);
        return launch;
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna5::direct_wgrad
