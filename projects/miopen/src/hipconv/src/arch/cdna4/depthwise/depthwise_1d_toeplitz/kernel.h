#pragma once
// CDNA4 depthwise convolution -- 1D column-Toeplitz + row-streaming kernel.
//
// Kernel body and per-config launch_impl<cfg> live here; the host-safe Config type and
// configs[] table live in config_table.h, which hipconv_autoshard reads to generate the
// launch_impl<> instantiations and kernel-span export across depthwise_1d_toeplitz_shard*.cpp.
//
// Depthwise specialization of grouped_8c: that kernel runs an F(2,3) horizontal Toeplitz
// on a dense 16x16x32 MFMA with an 8x8 channel-mixing block g[k][c]. Depthwise uses a
// DIAGONAL g (g[k][c] = w[k] iff c==k), so one MFMA still yields 8 channels x 32 columns
// and the off-diagonal work is discarded for free (depthwise is memory-bound). Only the
// weight prologue differs (a one-hot diagonal tap); the rest is inherited.
//
// Scope: fp16/bf16 and tf32 (stored fp32, split into a bf16 pair for the MFMA); kh x kw in
// filter_buckets.h (odd squares 3..11, 1 x kw up to 127, kh x 1 up to 31, where faster run as
// its 1 x kh transpose, runs_transposed); kh is the vertical loop bound. Fprop stride 1/2;
// Dgrad = rot180 correlation of dY (stride 2 runs it over dY upsampled 2x via cfg.dilation).
// 5x5 is also served by depthwise_2d_toeplitz; this path wins large-spatial.
//
// conv3d (odd square plane filters, kd <= 7): output depth folds into the batch, and each input row
// is streamed once per depth tap into the same accumulator ring before the row flushes.

#include "conv_kernel.h"
#include "config_desc.h"
#include "config_table.h"
#include "depthwise_conv_kernel.h"
#include "direction_view.h"
#include "../../bunnies_cdna4.hpp"
#include "../../grouped/grouped_8c_transforms.h"
#include "../../grouped/depth_taps.h"
#include "../../mfma_flops.h"
#include "../../input_type_dispatch.h"
#include "../../resident_waves.h"
#include "matrix_layout.h"
#include "swizzle.h"
#include "detail.h"
#include "hip_util.h"
#include "layer_work.h"
#include "types.h"
#include "mathutil.h"
#include "launch_params.h"
#include "packed_ops.h"
#include "memory.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace hipconv::cdna4
{
namespace depthwise_1d_toeplitz
{

using namespace hipconv;

using arch = bunnies::arch_cdna4;

// Scatter one element per lane into a lane-chosen register slot.
//
// Builds the one-hot diagonal weight operand: each lane passing `pred` issues one coalesced
// load routed to `slot(mb,nb,lane)`, and the rest keep their pre-zeroed contents -- which
// avoids load_sparse's per-slot scan over an operand whose live slot is known in closed form.
//
// BRANCHLESS loads every lane from a clamped address and zeroes the failing ones instead: under
// a runtime `pred` a branched load waits for itself before the next one issues.
template <bool BRANCHLESS,
          typename LoadInst,
          bunnies::reg_tile_concept RegTile,
          typename MemT,
          typename SlotMap,
          typename OffsetMap,
          typename Pred>
__device__ void load_scatter(RegTile& rt, MemT* base, SlotMap&& slot, OffsetMap&& off, Pred&& pred)
{
    using elem_t   = typename RegTile::matrix::base_storage_t;
    const int lane = bunnies::lane_id();
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
    {
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
        {
            if constexpr(BRANCHLESS)
            {
                const bool live = pred(mb, nb, lane);
                elem_t v;
                LoadInst::load(base + (live ? off(mb, nb, lane) : 0), &v);
                rt.block(mb, nb).data[slot(mb, nb, lane)] = live ? v : elem_t(0);
            }
            else if(pred(mb, nb, lane))
            {
                elem_t v;
                LoadInst::load(base + off(mb, nb, lane), &v);
                rt.block(mb, nb).data[slot(mb, nb, lane)] = v;
            }
        }
    }
}

// The kernel's LDS layout, as one interface over two element widths:
//
//   offset_uint4(x, cblk)   uint4 (16 B) offset of a column's c-block -- the DTL slot unit
//   offset_c4blk(x, c4)     offset of a 4-channel block, in units of 4 elements
//   x(off) / cblk(off)      inverses of offset_uint4, used to aim the DTL v-offsets
//
// The two widths disagree on what a uint4 holds -- 8 channels at 2 B per element, 4 at 4 B --
// so offset_uint4's second argument is an 8-channel block for 16-bit and a 4-channel block
// for tf32, and only offset_c4blk means the same thing to both. Naming them alike is what
// lets the kernel body stay width-agnostic.

// 16-bit: the shared SwizzleT, renamed into the interface above.
template <int C_>
struct DwSwizzle16
{
    using S = SwizzleT<C_>;
    static constexpr int offset_uint4(int x_, int c8_) { return S::offset_uint4(x_, c8_); }
    static constexpr int offset_c4blk(int x_, int c4_) { return S::offset_uint2(x_, c4_); }
    static constexpr int x(int off) { return S::x(off); }
    static constexpr int cblk(int off) { return S::c8(off); }
};

// tf32: xor the packed (column, 4-channel-block) address with the column bits just above it.
// An involution, so one expression is both the layout and its inverse, and a uint4 already
// *is* the 4-channel block, so offset_c4blk is offset_uint4.
//
// Not in swizzle.h because it is not a general scheme -- it is fitted to this kernel's two
// lane maps, and both were checked against the gfx950 phase tables (ds_read_b128 is 4
// phases of 16 scrambled lanes, ds_write_b128 is 8 of 8 consecutive ones).
//
// SwizzleT_fp32 does not fit them. Its 4*x skew was searched for the grouped-4c read, where
// x spans 4 columns while c4 spans the group. Both accesses here are the transpose: c4 is
// constant across an instruction and x sweeps 16 columns, so a term in 4*x repeats every 4
// columns in the bank index and a phase's 16 lanes collapse onto 4 banks. Measured 27.6
// conflict cycles per B-fragment read and 55.1 per staging store at block_c 32, against 0.00
// and 0.01 for this.
//
// What the lane maps want instead is a rotation by x >> (4 - log2 C4) -- the same adaptive
// rotation SwizzleT runs for 16-bit, and conflict-free here because (x >> t) mod 16 is a
// complete residue system in every read phase. Folding it into the packed address collapses
// it to one xor and, because the xor no longer has to stay inside a single axis, extends it
// to C4 = 24 (block_c 96), whose odd factor 3 has no cheap per-axis form. This is CuTe's
// Swizzle<B = log2 C4, M = 0, S = 4>; M + B <= S is what makes it an involution.
template <int C_>
struct DwSwizzleTf32
{
    static constexpr int C  = C_;
    static constexpr int C4 = C / 4; // uint4 per column, and the 4-channel block count

    static_assert(C > 0, "DwSwizzleTf32 requires positive C");
    static_assert(C % 4 == 0, "DwSwizzleTf32 requires C divisible by 4 (uint4 = 4 channels)");
    // A power-of-two C4 masks with C4 - 1, which from 32 up reaches bit 4 and overlaps the
    // `a >> 4` it is xored against, so B > S and fold is no longer an involution.
    static_assert((C4 & (C4 - 1)) != 0 || C4 <= 16,
                  "DwSwizzleTf32 needs a power-of-two C4 <= 16 (block_c 64) or a new swizzle");

    // Unsigned internals for the same reason SwizzleT uses them: / C4 and % C4 lower to a
    // shift and a mask on the power-of-two widths. Callers pass non-negative coordinates.
    static constexpr int offset_uint4(int x_, int c4_)
    {
        return fold(static_cast<unsigned>(x_) * C4 + static_cast<unsigned>(c4_));
    }
    static constexpr int offset_c4blk(int x_, int c4_) { return offset_uint4(x_, c4_); }

    static constexpr int x(int off) { return static_cast<unsigned>(fold(off)) / C4; }
    static constexpr int cblk(int off) { return static_cast<unsigned>(fold(off)) % C4; }

private:
    // Bits below log2 C4 carry c4, bits from 4 up carry the column, and the mask keeps the
    // two apart -- which is both why this is a bijection and why it is its own inverse.
    static constexpr int fold(int packed)
    {
        constexpr unsigned MASK = ((C4 & (C4 - 1)) == 0) ? unsigned(C4 - 1) : 7u;
        const unsigned a        = packed;
        return static_cast<int>(a ^ ((a >> 4) & MASK));
    }

    // Same guard SwizzleT_fp32 carries: a future edit cannot desync the LDS write side from
    // the v-offsets the DTL loads are aimed with. The fold is periodic in x with period 16,
    // so 16 rows cover every case.
    static constexpr bool inverses_round_trip()
    {
        for(int x_ = 0; x_ < 16; ++x_)
            for(int c4_ = 0; c4_ < C4; ++c4_)
            {
                const int off = offset_uint4(x_, c4_);
                if(x(off) != x_ || cblk(off) != c4_)
                    return false;
            }
        return true;
    }
    static_assert(inverses_round_trip(),
                  "DwSwizzleTf32::offset_uint4 and x()/cblk() are not mutual inverses");
};

// Input plane that output plane b of the folded batch reads through depth tap t; -1 in the
// depth padding.
__device__ __forceinline__ int depth_tap_plane(int b, int t, const DepthParams& dp)
{
    int u;
    return depth_tap_input(b % dp.d_out, t, dp, u) ? b / dp.d_out * dp.d_in + u : -1;
}

// The kernel's STAGE_W: whether cfg stages a 1-D filter's weights in LDS, through a buffer
// resource over all C × kh × kw weights whose size field is 32 bits.
constexpr bool stages_weights(const Config& cfg)
{
    return (cfg.kh == 1 || cfg.kw == 1) && cfg.kd == 1 && !cfg.narrow_c &&
           cfg.kw >= (cfg.elem_bytes == 4 ? 39 : 15);
}

// The input rows that chunk h of num_h_chunks streams, of `rows` rows whose first
// n_full_blocks × kh form whole blocks of kh rows.
//
// Each chunk owns n_full_blocks / num_h_chunks blocks, and the last chunk also owns the rest.
struct RowChunk
{
    bool last;
    int own_y_lo;    // First owned row.
    int stream_y_lo; // First streamed row, one warm-up block before own_y_lo.
    int main_y_hi;   // End of the owned whole blocks.
    int end_y;       // End of the streamed rows.
};

constexpr RowChunk row_chunk(int h, int num_h_chunks, int n_full_blocks, int rows, int kh)
{
    const bool last        = h == num_h_chunks - 1;
    const int chunk_blocks = n_full_blocks / num_h_chunks;
    const int own_blk_lo   = h * chunk_blocks;
    const int own_blk_hi   = last ? n_full_blocks : (own_blk_lo + chunk_blocks);
    const int own_y_lo     = own_blk_lo * kh;
    const int stream_y_lo  = (own_blk_lo > 0) ? (own_blk_lo - 1) * kh : 0;
    const int main_y_hi    = own_blk_hi * kh;
    return {last, own_y_lo, stream_y_lo, main_y_hi, last ? rows : main_y_hi};
}

template <Config cfg, DataType DT>
__device__ __forceinline__ void
conv2d_depthwise_1d_toeplitz_nhwc_impl(const ToType<DT>* __restrict__ in,
                                       const ToType<DT>* __restrict__ wei,
                                       ToType<DT>* __restrict__ out,
                                       int N,
                                       int C,
                                       int hi,
                                       int wi,
                                       int ho,
                                       int wo,
                                       int fy,
                                       int fx,
                                       int py,
                                       int px,
                                       DepthParams dp,
                                       bool transposed)
{
    using namespace grouped_8c_transforms;
    // 1-D families are compiled per size bucket: cfg.kh/kw bound the layer's filter, whose
    // taps past (fh, fw) load as zero. Square families and a bucket's unit axis are exact.
    constexpr bool BUCKETED = (cfg.kh == 1 || cfg.kw == 1);
    const int fh            = (BUCKETED && cfg.kh != 1) ? fy : cfg.kh;
    const int fw            = (BUCKETED && cfg.kw != 1) ? fx : cfg.kw;
    using element_t         = ToType<DT>;

    constexpr bool is_tf32 = (DT == DataType::tf32);

    // A conv3d streams each input row once per depth tap: N counts output planes, and plane
    // b reads its image's input planes through KD taps, dead ones (depth padding) as zeros.
    constexpr int KD = cfg.kd;

    using Sw =
        std::conditional_t<is_tf32, DwSwizzleTf32<cfg.block_c()>, DwSwizzle16<cfg.block_c()>>;

    // One 16x16x32 MFMA per horizontal tap (three, for a tf32 pair).
    //
    // A = one-hot diagonal weights (16x32), B = streamed input (32x16), Acc = fp32 ring
    // (16x16); layouts match the raw fp16x8/fp32x4 vectors, so these wrappers are zero-cost.
    constexpr auto data_fmt    = bunnies::fpfmt_of<DT>;
    constexpr auto compute_fmt = is_tf32 ? bunnies::fpfmt::e8m10_e8m7x2split : data_fmt;
    using mat_a_data           = arch::matrix<data_fmt, 16, 32, bunnies::use::A>;
    using mat_a                = arch::matrix<compute_fmt, 16, 32, bunnies::use::A>;
    using mat_b_data           = arch::matrix<data_fmt, 32, 16, bunnies::use::B>;
    using mat_b                = arch::matrix<compute_fmt, 32, 16, bunnies::use::B>;
    using mat_acc              = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, bunnies::use::Acc>;
    // acc narrowed to element_t for the LDS staging store (a no-op for tf32, whose storage is
    // already fp32 -- it just widens the store from a b64 to a b128).
    using mat_out        = arch::matrix<data_fmt, 16, 16, bunnies::use::Acc>;
    using out_store_inst = std::conditional_t<is_tf32, arch::ds_store_b128, arch::ds_store_b64>;

    using ResultLayout = MatrixLayout<16, 16, 1, float>;

    // Channels per uint4, and how many of them a wave's channel group spans (1 at 2 B per
    // element, 2 at 4 B).
    constexpr int CH_PER_UINT4 = 16 / (int)sizeof(element_t);
    constexpr int GROUP_UINT4  = cfg.group_size / CH_PER_UINT4;

    constexpr int BLOCK_W = BLOCK_Q + (cfg.kw - 1);
    // Dense horizontal passes: one MFMA contracts 4 input positions (K==32); a tile
    // spans kw+1 positions, so ceil((kw+1)/4) passes (kw=3 -> 1, kw=5/7 -> 2).
    constexpr int KWP = cfg.dense_passes();

    // Structured-sparse (smfmac) path: the one-hot diagonal fits 2:4 sparsity trivially.
    //
    // One tap per 4-wide K group. An smfmac contracts 8 positions (K==64), halving the
    // pass count (KSP == ceil(KWP/2)). Enabled only where it wins (KWP>=2); kw=3 stays dense
    // (a K==64 pass would waste half its contraction). tf32 keeps the sparse path: the split
    // just feeds the bf16 smfmac three times, same structure.
    constexpr bool USE_SPARSE = cfg.sparse();
    // Sparse passes: each smfmac spans 8 input positions (== 2 dense passes).
    constexpr int KSP = cfg.sparse_passes();
    // Weights are staged 1:4 (one tap per group of 4) and cast to the 2:4 form smfmac
    // consumes -- for tf32 that cast also splits, so the fp32 2:4 operand never takes
    // registers; see bunnies_cdna4.hpp.
    using smat_a_1of4 =
        arch::sparse_matrix<data_fmt, 16, 64, bunnies::use::A, bunnies::sparsity::n1of4>;
    using smat_a_2of4 =
        arch::sparse_matrix<compute_fmt, 16, 64, bunnies::use::A, bunnies::sparsity::n2of4>;
    using smat_b_data = arch::matrix<data_fmt, 64, 16, bunnies::use::B>;
    using smat_b      = arch::matrix<compute_fmt, 64, 16, bunnies::use::B>;

    constexpr int BLOCK_C_UINT4  = cfg.block_c() / CH_PER_UINT4;
    constexpr int BLOCK_GROUPS   = cfg.waves_per_wg;
    constexpr int OUTPUT_BLOCK_Q = BLOCK_Q / cfg.stride;
    constexpr int STORE_VECS     = OUTPUT_BLOCK_Q * BLOCK_C_UINT4;

    // Batch-folded W tiling: the 32-wide output tile splits into F sub-images.
    //
    // Each sub-image is W_SUB = BLOCK_Q/F columns from a different (strided) batch image
    // with its own SEG_W-wide swizzled LDS segment + halo, so the Toeplitz never crosses
    // an image boundary. F == 1 is the original single-segment path.
    constexpr int F         = cfg.w_fold;
    constexpr int W_SUB     = cfg.w_sub();           // outputs per sub-image (BLOCK_Q / F)
    constexpr int SUBTILES  = cfg.subtiles();        // MFMA tile-columns per sub-image (16 / F)
    constexpr int SEG_W     = W_SUB + (cfg.kw - 1);  // input columns per segment
    constexpr int SEG_UINT4 = BLOCK_C_UINT4 * SEG_W; // uint4 per segment (== per image)

    // Input ring depth (cfg.lds_buffers): prefetch PREFETCH_AHEAD rows into distinct
    // LDS buffers so compute hides each row's load latency.
    //
    // Triple (3) keeps 2 rows in flight; double (2) keeps 1, trading latency hiding for
    // 33% less input LDS (higher occupancy). Tuned per shape.
    constexpr int NUM_INPUT_LDS_BUFFERS   = cfg.lds_buffers;
    constexpr int PREFETCH_AHEAD          = NUM_INPUT_LDS_BUFFERS - 1; // rows in flight
    constexpr int INPUT_LDS_BUFFER_UINT4  = F * SEG_UINT4; // == BLOCK_C_UINT4 * BLOCK_W for F==1
    constexpr int OUTPUT_LDS_BUFFER_UINT4 = BLOCK_C_UINT4 * OUTPUT_BLOCK_Q;
    // Load passes per segment (one buffer resource / image each).
    constexpr int LOAD_PASSES = (SEG_UINT4 + cfg.block_size() - 1) / cfg.block_size();
    // Narrow path streams one channel per lane, walking BLOCK_W * group_size elements.
    constexpr int NARROW_LOAD_ELEMS = BLOCK_W * cfg.group_size;
    constexpr int NARROW_LOAD_PASSES =
        (NARROW_LOAD_ELEMS + cfg.block_size() - 1) / cfg.block_size();
    constexpr int IO_LDS_SIZE =
        NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_UINT4 + OUTPUT_LDS_BUFFER_UINT4;
    // Config::shared_bytes() is the host-side model of this, which the table uses to drop a
    // rung whose ring will not fit; these two assert that the model and the geometry agree
    // and that what it let through is actually within the bound.
    static_assert(IO_LDS_SIZE * sizeof(uint4) == (size_t)cfg.shared_bytes(),
                  "Config::shared_bytes() must model the kernel's static allocation exactly");
    static_assert(cfg.shared_bytes() <= kMaxSharedBytes,
                  "input ring + output staging must fit the static shared limit");

    __shared__ uint4 lds_buf[IO_LDS_SIZE];
    uint4* input_lds  = lds_buf;
    uint4* output_lds = lds_buf + NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_UINT4;

    const int tid  = threadIdx.x;
    const int wave = bunnies::wave_id();
    const int lane = bunnies::lane_id();

    const int block_q_n_idx = blockIdx.x;
    // n_fold packs eff_n_fold n-groups into blockIdx.x beside the w-tiles, capped at
    // n_groups so a small folded batch leaves no empty x-slots. Matches get_launch_params.
    const int n_groups        = (N + F - 1) / F;
    const int eff_n_fold      = (cfg.n_fold < n_groups) ? cfg.n_fold : n_groups;
    const int block_n_mod_idx = block_q_n_idx % eff_n_fold;
    const int block_q_idx     = block_q_n_idx / eff_n_fold;
    const int block_group_idx = blockIdx.y;
    // gridDim.z packs (n-group-fold-div, h-chunk).
    //
    // The batch is enumerated in n_groups slots of F images each; a workgroup owns one
    // group and packs its F images (strided by n_groups). F == 1 reduces to one image
    // per workgroup.
    const int block_z_idx     = blockIdx.z;
    const int blocks_n_fold   = (n_groups + eff_n_fold - 1) / eff_n_fold;
    const int block_g_div_idx = block_z_idx % blocks_n_fold;
    const int h_chunk_idx     = block_z_idx / blocks_n_fold;
    const int block_g_idx     = block_g_div_idx * eff_n_fold + block_n_mod_idx;
    if(block_g_idx >= n_groups)
        return;

    // Sub-image s (s in [0,F)) of this tile is batch image block_g_idx + s*n_groups.
    const int block_n       = block_g_idx; // sub-image 0 (== the whole image for F==1)
    const int block_q       = block_q_idx * W_SUB;
    const int block_group   = block_group_idx * BLOCK_GROUPS;
    const int block_k       = block_group * cfg.group_size;
    const int block_c_uint4 = block_group * GROUP_UINT4;

    const int C_UINT4 = C / CH_PER_UINT4;
    // Transposed, a kernel row steps one pixel of the layer and a kernel column one layer row.
    const int in_col_uint4  = transposed ? hi * C_UINT4 : C_UINT4;
    const int out_col_uint4 = transposed ? ho * C_UINT4 : C_UINT4;

    // Input-upsample factor (Dgrad stride-2 => 2, else 1): a dense stride-1 conv over a
    // virtual grid whose real (dY) samples sit at multiples of UPS, the rest zero.
    constexpr int UPS = cfg.dilation;
    const int hi_eff  = (UPS > 1) ? ((hi - 1) * UPS + 1) : hi;
    // A transposed tile's descriptor starts at its first column, so 32-bit offsets span the tile.
    const int col0 = transposed ? (block_q > px ? block_q - px : 0) / UPS : 0;

    // H-tiling: split the serial vertical stream into num_h_chunks spans of kh-row
    // blocks (one workgroup each, packed into gridDim.z) so parallelism scales with H.
    //
    // Chunk>0 re-streams the preceding kh-block as warm-up to seed the acc ring, with
    // flushes gated to owned rows (each output written once); the last chunk also runs
    // the remainder and tail flush. num_h_chunks == 1 is the original whole-image stream.
    const int n_full_blocks  = hi_eff / cfg.kh;
    const int num_h_chunks   = gridDim.z / blocks_n_fold;
    const bool is_last_chunk = (h_chunk_idx == num_h_chunks - 1);
    // Floor sizing, last chunk absorbs the leftover blocks; every chunk is non-empty
    // (num_h_chunks <= n_full_blocks), so exactly one chunk owns the remainder + tail.
    const int chunk_blocks = n_full_blocks / num_h_chunks;
    const int own_blk_lo   = h_chunk_idx * chunk_blocks;
    const int own_blk_hi   = is_last_chunk ? n_full_blocks : (own_blk_lo + chunk_blocks);
    const int own_y_lo     = own_blk_lo * cfg.kh; // first owned input row
    const int stream_y_lo  = (own_blk_lo > 0) ? (own_blk_lo - 1) * cfg.kh : 0; // + warm-up
    const int main_y_hi    = own_blk_hi * cfg.kh; // main-loop end (exclusive)
    // Highest input row this chunk will touch (for prefetch bounds).
    const int end_y = is_last_chunk ? hi_eff : main_y_hi;

    const size_t wo_stride = transposed ? (size_t)C_UINT4 : (size_t)wo * C_UINT4;

    const int wave_group = wave;

    // Weight prologue -- depthwise diagonal.
    //
    // Each lane's 8-wide operand is one-hot, carrying its single tap w[global_ch][r][s_val]
    // at c==k_val, so the g-block is diagonal. For KWP>1, pass ph covers input positions
    // [4*ph, 4*ph+4) at tap column s_val = 4*ph + gg - q (out-of-range taps stay zero).
    // Issued up front so the weight loads overlap the input-load setup + first DMA below.
    // Held in compute form: the weights outlive every input row, so a tf32 split here is paid
    // once for the whole stream.
    //
    // Row block rd holds filter row rd % kh of depth tap rd / kh, which reads weight plane
    // depth_w(rd / kh): Dgrad flips the filter in depth as well.
    using dense_w_t  = bunnies::reg_tile<mat_a, KWP, cfg.kh * KD>;
    using sparse_w_t = bunnies::reg_tile<smat_a_2of4, KSP, cfg.kh * KD>;
    dense_w_t weights_reg{};   // dense: off-diagonal stays 0
    sparse_w_t sweights_reg{}; // sparse: compressed diagonal + idx
    const int kd_w     = KD == 1 ? 1 : dp.kd;
    const auto depth_w = [&](int t) {
        return cfg.direction == Direction::Dgrad ? kd_w - 1 - t : t;
    };
    // A 1-D filter's taps for the workgroup's channels are one contiguous slab. It is
    // staged into the last input ring slot, which the ring prime leaves free, with a few
    // wide loads, so each lane reads its scattered taps from LDS instead of global memory.
    // Narrower filters load few enough taps that the extra barrier costs more than it saves.
    constexpr bool STAGE_W = stages_weights(cfg);
    static_assert(!STAGE_W || USE_SPARSE);
    constexpr int MAX_W_UINT4   = cfg.block_c() * cfg.kh * cfg.kw * (int)sizeof(element_t) / 16;
    constexpr int W_LOAD_PASSES = (MAX_W_UINT4 + cfg.block_size() - 1) / cfg.block_size();
    static_assert(!STAGE_W || cfg.block_c() * cfg.kh * cfg.kw * (int)sizeof(element_t) % 16 == 0);
    static_assert(!STAGE_W || MAX_W_UINT4 <= INPUT_LDS_BUFFER_UINT4);
    uint4* const w_lds_uint4     = input_lds + (NUM_INPUT_LDS_BUFFERS - 1) * INPUT_LDS_BUFFER_UINT4;
    const element_t* const w_lds = reinterpret_cast<const element_t*>(w_lds_uint4);
    const auto stage_weights     = [&] {
        const int slab_bytes = cfg.block_c() * fh * fw * (int)sizeof(element_t);
        const auto w_rsrc    = arch::make_buffer(wei, static_cast<int64_t>(C) * fh * fw);
        const int slab_off   = block_k * fh * fw * (int)sizeof(element_t);
        static_for<W_LOAD_PASSES>([&]<int p>() {
            const int u = p * cfg.block_size() + tid;
            if(u < MAX_W_UINT4)
                arch::buffer_load_lds<16>::load(w_rsrc,
                                                w_lds_uint4 + p * cfg.block_size() + wave * 64,
                                                u * 16 < slab_bytes ? slab_off + u * 16 : INT32_MAX,
                                                0);
        });
    };
    // An exact-size layer keeps the tap bounds compile-time, so the masks fold away.
    const auto load_weights = [&]<bool EXACT>() {
        const int tfh = EXACT ? cfg.kh : fh;
        const int tfw = EXACT ? cfg.kw : fw;
        if constexpr(!USE_SPARSE)
        {
            // Each lane owns channel k_val = GT::k(row) at input position gg; for pass ph its
            // live tap column is s_val = 4*ph + gg - q_val (out-of-range or past-C lanes stay
            // zero). One coalesced load per (ph, r) routed into the lane's diagonal slot k_val
            // -- load_scatter avoids load_sparse's per-slot scan over the one-hot operand.
            const int row   = lane % 16;
            const int gg    = lane / 16; // input position within the pass (0..3)
            const int k_val = GT::k(row);
            const int q_val = GT::q(row);
            const int gch   = block_k + wave_group * cfg.group_size + k_val;
            // Scattered into the data form (one element per lane), then cast: the split has no
            // element-wise slot to load into.
            bunnies::reg_tile<mat_a_data, KWP, cfg.kh * KD> weights_data{};
            load_scatter<!EXACT, arch::global_load<sizeof(element_t)>>(
                weights_data,
                const_cast<element_t*>(wei),
                [&](int, int, int) { return k_val; }, // one-hot slot: the lane's own channel
                [&](int ph, int rd, int) -> size_t {
                const int r     = rd % cfg.kh;
                const int s_val = (4 * ph + gg) - q_val;
                // Dgrad correlates dY with the rot180 filter: flip the taps
                // (SizeView already swaps spatial dims and remaps pad to (k-1)-pad).
                const int r_w = (cfg.direction == Direction::Dgrad) ? (tfh - 1 - r) : r;
                const int s_w = (cfg.direction == Direction::Dgrad) ? (tfw - 1 - s_val) : s_val;
                return (((size_t)gch * kd_w + depth_w(rd / cfg.kh)) * tfh + r_w) * tfw + s_w;
            },
                [&](int ph, int rd, int) {
                const int r     = rd % cfg.kh;
                const int s_val = (4 * ph + gg) - q_val;
                if(r >= tfh || rd / cfg.kh >= kd_w || s_val < 0 || s_val >= tfw)
                    return false;
                // Narrow path: this lane's diagonal channel may run past C in the last
                // (partial) 8-channel group; leave it zero so its output is 0.
                if constexpr(cfg.narrow_c)
                    return gch < C;
                return true;
            });
            bunnies::tile_cast(weights_reg, weights_data);
        }
        else
        {
            // Sparse diagonal tap placement.
            //
            // Row m carries channel k = m%8 at output column q = m/8, so its live position
            // within a group of 4 is m%4 and only the groups whose logical K names channel k
            // hold a tap. Logical K is 8*t + k for input position t of the pass, so pass sp
            // spans positions [8*sp,8*sp+8) and the filter column is s = 8*sp + t - q.
            using elem_t = typename smat_a_1of4::base_storage_t;
            static_for<KSP>([&]<int sp>() {
                static_for<cfg.kh * KD>([&]<int rd>() {
                    constexpr int r = rd % cfg.kh;
                    smat_a_1of4 w1of4;
                    w1of4.fill([](int row, int) { return row % 4; },
                               [&](int row, int kk) -> elem_t {
                        const int k         = row % 8;
                        const int s_val     = (8 * sp + kk / 8) - row / 8;
                        const int global_ch = block_k + wave_group * cfg.group_size + k;
                        bool live = kk % 8 == k && r < tfh && rd / cfg.kh < kd_w && s_val >= 0 &&
                                    s_val < tfw;
                        if constexpr(cfg.narrow_c)
                            live = live && global_ch < C;
                        // Branchless off the exact size, as in load_scatter.
                        if(EXACT && !live)
                            return elem_t(0);
                        const int r_w = (cfg.direction == Direction::Dgrad) ? (tfh - 1 - r) : r;
                        const int s_w =
                            (cfg.direction == Direction::Dgrad) ? (tfw - 1 - s_val) : s_val;
                        if constexpr(STAGE_W)
                        {
                            const int lidx =
                                ((wave_group * cfg.group_size + k) * tfh + r_w) * tfw + s_w;
                            const elem_t v = elem_t(w_lds[live ? lidx : 0]);
                            return live ? v : elem_t(0);
                        }
                        const size_t idx =
                            (((size_t)global_ch * kd_w + depth_w(rd / cfg.kh)) * tfh + r_w) * tfw +
                            s_w;
                        const elem_t v = elem_t(wei[live ? idx : 0]);
                        return live ? v : elem_t(0);
                    });
                    arch::matrix_cast(sweights_reg.block(sp, rd), w1of4);
                });
            });
        }
    };
    const auto load_weights_any = [&] {
        if(fh == cfg.kh && fw == cfg.kw)
            load_weights.template operator()<true>();
        else
            load_weights.template operator()<false>();
    };
    if constexpr(STAGE_W)
        stage_weights();
    else
        load_weights_any();

    // Each row's descriptor is rebased at that row, so the 32-bit offset spans only one row
    // (wi*C) and the image offset lives in the 64-bit base; a pad / upsample-zero row gets
    // NUM_RECORDS 0. Folded tiles, whose short rows cannot hide F descriptors per row, keep
    // a per-image descriptor when the image fits 32 bits and add the row to the v-offset.
    //
    // COL_OOB stays out of range in both: past any image that fits, even plus its size.
    // Folded tiles carry one image base per sub-image (block_g_idx + s*n_groups).
    constexpr uint32_t COL_OOB = 0x80000000u;
    const size_t row_elems     = transposed ? static_cast<size_t>(C) : static_cast<size_t>(wi) * C;
    const uint32_t row_bytes   = static_cast<uint32_t>(row_elems * sizeof(element_t));
    const size_t image_elems =
        static_cast<size_t>(hi) * (transposed ? static_cast<size_t>(wi) * C : row_elems);
    const bool image_fits      = image_elems * sizeof(element_t) <= INT32_MAX;
    const uint32_t image_bytes = static_cast<uint32_t>(image_elems * sizeof(element_t));
    const ToType<DT>* image_base[F];
    using rsrc_t = decltype(arch::make_buffer(in, static_cast<int64_t>(0)));
    rsrc_t image_rsrc[F];
    static_for<F>([&]<int s>() {
        const int n_s = block_g_idx + s * n_groups;
        image_base[s] = in + (size_t)n_s * image_elems;
        image_rsrc[s] = arch::make_buffer(image_base[s], static_cast<int64_t>(image_elems));
    });
    // A conv3d sub-image is an output plane, reading input plane tap_plane[s][T] through depth
    // tap T. One descriptor spans the whole input when it fits, a row offset picks the plane.
    int tap_plane[F][KD];
    static_for<F>([&]<int s>() {
        static_for<KD>(
            [&]<int T>() { tap_plane[s][T] = depth_tap_plane(block_g_idx + s * n_groups, T, dp); });
    });
    const size_t tensor_elems   = (size_t)(N / dp.d_out) * dp.d_in * image_elems;
    const bool tensor_fits      = tensor_elems * sizeof(element_t) <= INT32_MAX;
    const uint32_t tensor_bytes = static_cast<uint32_t>(tensor_elems * sizeof(element_t));
    const auto tensor_rsrc      = arch::make_buffer(in, static_cast<int64_t>(tensor_elems));
    // Transposed, valid offsets stay below 2^31 bytes and the rest take COL_OOB, so the span
    // need not end at the image.
    const size_t tile_off = (size_t)col0 * hi * C;
    auto row_rsrc         = [&](const ToType<DT>* image, int dY_row, bool live) {
        const size_t span = transposed ? INT32_MAX / sizeof(element_t) : row_elems;
        return arch::make_buffer(image + (live ? tile_off + (size_t)dY_row * row_elems : 0),
                                 live ? static_cast<int64_t>(span) : 0);
    };

    // Per-pass input-load plan: active lanes, LDS destination, and buffer v-offset of
    // their dY column.
    //
    // Pad / upsample-zero columns get the OOB sentinel so the load writes 0. The v-offset
    // is row-local, identical across rows and the F segments; only the LDS destination
    // (segment base) and buffer resource differ.
    struct InputLoadPlan
    {
        bool active[LOAD_PASSES];
        uint4* lds[F][LOAD_PASSES];
        uint32_t voffset[LOAD_PASSES];
    };
    const auto in_load = [&] {
        InputLoadPlan pl{};
        static_for<LOAD_PASSES>([&]<int p>() {
            const int loc = tid + p * cfg.block_size(); // slot within one segment
            pl.active[p]  = (loc < SEG_UINT4);
            static_for<F>([&]<int s>() { pl.lds[s][p] = &input_lds[s * SEG_UINT4 + loc]; });

            const int col        = Sw::x(loc);
            const int c_uint4_p  = Sw::cblk(loc);
            const int global_col = (block_q - px) + col; // virtual-grid column
            const bool zero_col  = (UPS > 1) && ((global_col % UPS) != 0);
            const int dY_col     = (UPS > 1) ? (global_col / UPS) : global_col;
            if(pl.active[p] && global_col >= 0 && !zero_col && dY_col < wi)
                pl.voffset[p] = sizeof(uint4) * ((size_t)(dY_col - col0) * in_col_uint4 +
                                                 block_c_uint4 + c_uint4_p);
            else
                pl.voffset[p] = COL_OOB;
        });
        return pl;
    }();

    // Issue an async input load for virtual-grid row y_local, as seen through depth tap TAP,
    // into ring buffer TIC_PHASE. The ring holds (row, depth tap) steps; a conv2d has one tap.
    //
    // Dgrad stride-2 interstitial rows (y_local % UPS != 0) are forced OOB so they read 0.
    // TIC_PHASE is a template arg so the ring base is a compile-time constant the backend
    // can disambiguate from the current-row ds_read (a runtime phase would drain vmcnt to
    // 0 before the LDS read).
    auto issue_input_load = [&]<int TIC_PHASE, int TAP>(int y_local) {
        const bool row_oob  = (y_local < 0 || y_local >= hi_eff);
        const bool zero_row = !row_oob && (UPS > 1) && ((y_local % UPS) != 0);
        const int dY_row    = (UPS > 1) ? (y_local / UPS) : y_local;
        if constexpr(cfg.narrow_c)
        {
            // Narrow path is synchronous, so OOB rows just skip (no in-flight vmcnt to
            // balance); their ring slot is never computed.
            if(row_oob)
                return;
            // A column's 8-channel uint4 group isn't contiguous in global memory, so
            // stream one channel at a time.
            //
            // Lane owns LDS element e (slot e/8, channel e%8): load into a register (OOB
            // reads 0) then write to LDS. Register-staged because a b16 DMA's fixed fan-out
            // doesn't match this one-channel-per-lane swizzled layout.
            const ToType<DT>* image = image_base[0];
            bool live               = !zero_row;
            if constexpr(KD > 1)
            {
                const int plane = tap_plane[0][TAP];
                image           = in + (size_t)(plane < 0 ? 0 : plane) * image_elems;
                live            = live && plane >= 0;
            }
            const auto rsrc = row_rsrc(image, dY_row, live);
            auto* lds_e     = reinterpret_cast<element_t*>(input_lds) +
                          TIC_PHASE * INPUT_LDS_BUFFER_UINT4 * CH_PER_UINT4;
            element_t regs[NARROW_LOAD_PASSES];
            static_for<NARROW_LOAD_PASSES>([&]<int p>() {
                const int e = tid + p * cfg.block_size();
                if(e >= NARROW_LOAD_ELEMS)
                    return;
                const int slot       = e / CH_PER_UINT4;
                const int ch         = e % CH_PER_UINT4;
                const int col        = Sw::x(slot);
                const int c_uint4_p  = Sw::cblk(slot);
                const int global_col = (block_q - px) + col;
                const bool zero_col  = (UPS > 1) && ((global_col % UPS) != 0);
                const int dY_col     = (UPS > 1) ? (global_col / UPS) : global_col;
                const bool col_ok    = (global_col >= 0 && !zero_col && dY_col < wi);
                const int gch        = (block_c_uint4 + c_uint4_p) * CH_PER_UINT4 + ch;
                const bool ok        = col_ok && !zero_row && gch < C;
                const int v_offset =
                    ok ? (int)(sizeof(element_t) *
                               ((size_t)(dY_col - col0) * (transposed ? hi * C : C) + gch))
                       : (transposed ? (int)COL_OOB : (int)row_bytes);
                arch::buffer_load<sizeof(element_t)>::load(rsrc, &regs[p], v_offset, 0);
            });
            arch::s_wait_vmcnt<0>();
            static_for<NARROW_LOAD_PASSES>([&]<int p>() {
                const int e = tid + p * cfg.block_size();
                if(e >= NARROW_LOAD_ELEMS)
                    return;
                lds_e[e] = regs[p];
            });
            arch::s_wait_lgkmcnt<0>();
            return;
        }
        // Wide path: one buffer_load_lds per active lane every call, even for OOB rows
        // (they read 0).
        //
        // A constant per-step issue count lets s_wait_vmcnt<PREFETCH_AHEAD-1> mean exactly
        // "current step landed, next PREFETCH_AHEAD-1 in flight" everywhere.
        const bool row_live = !row_oob && !zero_row;
        if constexpr(KD > 1)
        {
            if(tensor_fits)
            {
                uint32_t row_off[F];
                static_for<F>([&]<int s>() {
                    const int plane = tap_plane[s][TAP];
                    row_off[s]      = (row_live && plane >= 0)
                                          ? ((uint32_t)plane * hi + dY_row) * row_bytes
                                          : tensor_bytes;
                });
                static_for<LOAD_PASSES>([&]<int p>() {
                    if(in_load.active[p])
                    {
                        static_for<F>([&]<int s>() {
                            arch::buffer_load_lds<16>::load(tensor_rsrc,
                                                            in_load.lds[s][p] +
                                                                TIC_PHASE * INPUT_LDS_BUFFER_UINT4,
                                                            in_load.voffset[p] + row_off[s],
                                                            0);
                        });
                    }
                });
                return;
            }
        }
        if(KD == 1 && F > 1 && image_fits)
        {
            const uint32_t row_off = row_live ? (uint32_t)dY_row * row_bytes : image_bytes;
            static_for<LOAD_PASSES>([&]<int p>() {
                if(in_load.active[p])
                {
                    static_for<F>([&]<int s>() {
                        arch::buffer_load_lds<16>::load(image_rsrc[s],
                                                        in_load.lds[s][p] +
                                                            TIC_PHASE * INPUT_LDS_BUFFER_UINT4,
                                                        in_load.voffset[p] + row_off,
                                                        0);
                    });
                }
            });
            return;
        }
        // Descriptors first, then pass-major loads, so one exec region spans every sub-image.
        rsrc_t rsrc[F];
        static_for<F>([&]<int s>() {
            if constexpr(KD == 1)
                rsrc[s] = row_rsrc(image_base[s], dY_row, row_live);
            else
            {
                const int plane = tap_plane[s][TAP];
                rsrc[s]         = row_rsrc(in + (size_t)(plane < 0 ? 0 : plane) * image_elems,
                                   dY_row,
                                   row_live && plane >= 0);
            }
        });
        static_for<LOAD_PASSES>([&]<int p>() {
            if(in_load.active[p])
            {
                static_for<F>([&]<int s>() {
                    arch::buffer_load_lds<16>::load(rsrc[s],
                                                    in_load.lds[s][p] +
                                                        TIC_PHASE * INPUT_LDS_BUFFER_UINT4,
                                                    in_load.voffset[p],
                                                    0);
                });
            }
        });
    };

    // Prime the ring: issue the first PREFETCH_AHEAD (row, depth tap) steps so the steady-state
    // loop always has PREFETCH_AHEAD-1 later steps in flight while computing the current one.
    static_for<PREFETCH_AHEAD>(
        [&]<int j>() { issue_input_load.template operator()<j, j % KD>(stream_y_lo + j / KD); });
    // The first input sync's barrier keeps the ring from refilling the slot until all read it.
    if constexpr(STAGE_W)
    {
        arch::s_wait_vmcnt<0>();
        __syncthreads();
        load_weights_any();
    }

    // Folded tiles: the 16 tile-columns (lane % 16) split into F sub-images of SUBTILES.
    //
    // A lane's B fragment comes from its sub-image segment (seg_off) at local column
    // input_x. F == 1 => the original single-segment mapping.
    const int seg_lane = (lane % 16) / SUBTILES; // sub-image index of this lane
    const int n_local  = (lane % 16) % SUBTILES; // tile-column within the sub-image
    const int seg_off  = seg_lane * SEG_UINT4;   // this lane's segment base in LDS
    // Fold reads back into the segment: a sparse pass spans 8 input positions where the tile
    // needs kw+1, so the trailing columns run past SEG_W. They are always zero-weight taps,
    // and folding keeps B finite (else the spill hits uninitialized LDS -> 0*NaN).
    //
    // Any in-range column is equally correct, and which one is chosen decides whether the
    // read stays bank-free. Subtracting a whole 16 keeps the lane's bank under
    // DwSwizzleTf32 -- 16 columns move the row term by a multiple of 16 and the rotation
    // term by a multiple of C4 -- so the phase keeps the complete residue system the swizzle
    // relies on. Pinning to SEG_W - 1 loses it and costs conflicts at kw 5/9/11, the widths
    // whose last pass overhangs. One subtraction always suffices, and never goes negative:
    // the overhang peaks at 5 columns (kw 9), and c >= SEG_W >= 16 on entry.
    //
    // 16-bit keeps the old clamp. The same argument holds for SwizzleT and it would gain
    // there too, but one shipped rung (block_c 32, w_fold 2, kw 11) comes out slightly worse,
    // so that is a separate change to measure rather than a rider on this one.
    constexpr bool FOLD_CLAMP = is_tf32 && SEG_W >= 16;
    const auto seg_col        = [](int c) {
        if constexpr(FOLD_CLAMP)
            return c < SEG_W ? c : c - 16;
        else
            return c < SEG_W ? c : (SEG_W - 1);
    };
    // B fragment LDS uint4 offsets, precomputed once (recomputing in the load hot
    // loop regresses sparse badly). Dense reads one uint4/pass; sparse two, because
    // the B map splits a lane's K into a low and a high 32-deep half, 4 input
    // columns apart.
    //
    // A b128 is the widest LDS read, so it covers a lane's whole channel group only at 2 B
    // per element; tf32's group is two uint4s and takes a round each. The two sit at the same
    // column but adjacent c-blocks, which the swizzle's per-row rotation does not keep
    // adjacent in LDS, so each needs its own offset. CH_ROUNDS is that second axis.
    constexpr int CH_ROUNDS = GROUP_UINT4;
    int input_lds_offset_pass[KWP][CH_ROUNDS];
    int sinput_lds_offset[KSP][2][CH_ROUNDS];
    if constexpr(USE_SPARSE)
    {
        const int sinput_x = 2 * n_local + (lane / 16);
        static_for<KSP>([&]<int sp>() {
            static_for<CH_ROUNDS>([&]<int cr>() {
                const int c_blk = wave_group * GROUP_UINT4 + cr;
                sinput_lds_offset[sp][0][cr] =
                    seg_off + Sw::offset_uint4(seg_col(sinput_x + 8 * sp), c_blk);
                sinput_lds_offset[sp][1][cr] =
                    seg_off + Sw::offset_uint4(seg_col(sinput_x + 8 * sp + 4), c_blk);
            });
        });
    }
    else
    {
        const int input_x = 2 * n_local + lane / 16;
        for(int ph = 0; ph < KWP; ph++)
            static_for<CH_ROUNDS>([&]<int cr>() {
                input_lds_offset_pass[ph][cr] =
                    seg_off +
                    Sw::offset_uint4(seg_col(input_x + 4 * ph), wave_group * GROUP_UINT4 + cr);
            });
    }
    // Map-driven loads over the precomputed offsets: map_fun drives the round layout, and the
    // round's representative K selects the offset. K is 8*t + c for input position t and
    // channel c, so K/32 is the sparse column half and (K%8)/4 the channel round.
    const auto ch_round = [](int k) { return CH_ROUNDS == 1 ? 0 : (k % 8) / 4; };
    // Loaded in the data form and cast: LDS carries fp32 for tf32, and holding B split means
    // the conversion is once per row rather than once per MFMA.
    auto load_dinput = [&](int base, int ph) {
        bunnies::reg_tile<mat_b_data, 1, 1> tile;
        bunnies::load_tile<arch::ds_load_b128>(tile, input_lds + base, [&](int, int, int k, int) {
            return input_lds_offset_pass[ph][ch_round(k)];
        });
        bunnies::reg_tile<mat_b, 1, 1> compute;
        bunnies::tile_cast(compute, tile);
        return compute.block(0, 0);
    };
    auto load_sinput = [&](int base, int sp) {
        bunnies::reg_tile<smat_b_data, 1, 1> tile;
        bunnies::load_tile<arch::ds_load_b128>(tile, input_lds + base, [&](int, int, int k, int) {
            return sinput_lds_offset[sp][k / 32][ch_round(k)];
        });
        bunnies::reg_tile<smat_b, 1, 1> compute;
        bunnies::tile_cast(compute, tile);
        return compute.block(0, 0);
    };

    // Output store plan (LDS staging -> global, one uint2 per lane): global destination
    // (null if off-image), the LDS slot it drains, liveness, and where it stages.
    struct OutStore
    {
        const uint4* load_lds;
        uint4* store_global;
        bool lane_active;
        element_t* store_lds; // this lane's uint2 slot in the output staging buffer
        // Narrow path: the wide uint4 store is replaced by per-channel b16 writes.
        bool store_active; // this lane drains a live output column (q_out < wo)
        int q_out;         // output column
        int ch_base;       // first global channel of this lane's 8-channel group
    };
    const auto ostore = [&] {
        OutStore o{nullptr, nullptr, true, nullptr, false, 0, 0};
        if(tid < STORE_VECS)
        {
            // Folded tiles: the OUTPUT_BLOCK_Q staged columns split into F sub-images of
            // OUT_W_SUB each.
            //
            // col belongs to sub-image s_out (image block_g_idx + s_out*n_groups) at local
            // output q_out. F == 1 => the original mapping.
            constexpr int OUT_W_SUB = W_SUB / cfg.stride;
            const int c_uint4       = tid % BLOCK_C_UINT4;
            const int col           = tid / BLOCK_C_UINT4;
            const int s_out         = col / OUT_W_SUB;
            const int q_local       = col % OUT_W_SUB;
            const int q_out = (cfg.stride == 2) ? (block_q / 2) + q_local : block_q + q_local;
            const int n_out = block_g_idx + s_out * n_groups;
            // One uint4 either way -- 8 channels at 2 B per element, 4 at 4 B -- and
            // STORE_VECS grows to match, so the drain still covers the tile.
            o.load_lds     = &output_lds[Sw::offset_uint4(col, c_uint4)];
            o.q_out        = q_out;
            o.ch_base      = (block_c_uint4 + c_uint4) * CH_PER_UINT4;
            o.store_active = (q_out < wo);
            if constexpr(!cfg.narrow_c)
            {
                if(q_out < wo)
                {
                    const int K_UINT4 = C / CH_PER_UINT4;
                    o.store_global    = reinterpret_cast<uint4*>(out) +
                                     (size_t)n_out * ho * wo * K_UINT4 +
                                     (size_t)q_out * out_col_uint4 + block_c_uint4 + c_uint4;
                }
            }
        }

        const int result_n        = ResultLayout::outer(lane);
        const int result_row      = ResultLayout::inner(lane, 0);
        const int c4_within_group = result_row / 4 % 2;
        int output_col;
        if constexpr(cfg.stride == 2)
        {
            o.lane_active = (GT::q(result_row) == 0);
            output_col    = result_n;
        }
        else
        {
            o.lane_active = true;
            output_col    = 2 * result_n + GT::q(result_row);
        }
        // A lane holds 4 of the group's channels, so the staging unit is a 4-channel block --
        // a uint2 at 2 B per element, a uint4 at 4 B, four elements wide either way. The
        // group spans cfg.group_size/4 such blocks whichever width it is.
        o.store_lds =
            reinterpret_cast<element_t*>(output_lds) +
            Sw::offset_c4blk(output_col, wave_group * (cfg.group_size / 4) + c4_within_group) * 4;
        return o;
    }();

    bunnies::reg_tile<mat_acc, cfg.kh, 1> acc{}; // kh-deep ring, one slot per in-flight row

    // Ring slot of the row being computed; the row prefetched this iteration lands in
    // comp_phase + PREFETCH_AHEAD. Carried across stream + remainder for consistency.
    int comp_phase = 0;

    // When kh * KD is a multiple of the ring size, comp_phase is 0 at every y_base entry, so
    // step (Y_LOCAL, T)'s slot is the constant (Y_LOCAL * KD + T) % NBUF.
    constexpr bool CT_PHASE = (cfg.kh * KD % NUM_INPUT_LDS_BUFFERS == 0);

    // Input-strip sync without collapsing the prefetch pipeline.
    auto sync_input = [] {
        __builtin_amdgcn_s_waitcnt(arch::makecnt(PREFETCH_AHEAD - 1, /*lgkmcnt=*/0));
        __builtin_amdgcn_s_barrier();
    };
    // Output-strip sync: keep the input prefetch (vmcnt) alive, drain only the
    // output_lds ds writes (lgkmcnt) before the barrier.
    auto sync_output = [] {
        arch::s_wait_lgkmcnt<0>();
        __builtin_amdgcn_s_barrier();
    };

    auto flush_p = [&](bunnies::reg_tile_concept auto const& slot, int p_out) {
        if constexpr(cfg.stride == 2)
        {
            if(!(p_out >= 0 && (p_out % 2) == 0 && (p_out / 2) < ho))
                return;
        }
        else
        {
            if(!(p_out >= 0 && p_out < ho))
                return;
        }

        bunnies::reg_tile<mat_out, 1, 1> out_tile;
        out_tile.block(0, 0).data = packed_convert<element_t>(slot.block(0, 0).data);

        // The swizzle already resolved the destination, so the map ignores the coords.
        auto stage_out = [&] {
            bunnies::store_tile<out_store_inst>(
                out_tile, ostore.store_lds, [](int, int, int, int) { return 0; });
        };
        if constexpr(cfg.stride == 2)
        {
            if(ostore.lane_active) // only q-phase-0 lanes hold a live column
                stage_out();
        }
        else
        {
            stage_out();
        }

        sync_output();

        if constexpr(cfg.narrow_c)
        {
            // Per-channel drain: write only this group's channels < C (last group is
            // partial), one element at a time.
            if(ostore.store_active)
            {
                const int wo_row = (cfg.stride == 2) ? (p_out / 2) : p_out;
                const auto* src  = reinterpret_cast<const element_t*>(ostore.load_lds);
                const size_t base =
                    (transposed
                         ? (size_t)block_n * ho * wo * C + ((size_t)ostore.q_out * ho + wo_row) * C
                         : ((size_t)block_n * ho * wo + (size_t)wo_row * wo + ostore.q_out) * C) +
                    ostore.ch_base;
                for(int ch = 0; ch < CH_PER_UINT4; ch++)
                    if(ostore.ch_base + ch < C)
                        out[base + ch] = src[ch];
            }
        }
        else if(ostore.store_global)
        {
            const int wo_row                        = (cfg.stride == 2) ? (p_out / 2) : p_out;
            ostore.store_global[wo_row * wo_stride] = *ostore.load_lds;
        }
    };

    // Per-row compute, shared by the chunk loop and the last-chunk remainder.
    //
    // For each depth tap: prefetch ahead, run the row's horizontal MFMA passes into the
    // kh-deep acc ring and advance the phase; then flush the completed row. Callers differ only
    // in the row index, prefetch clamp, and flush gate (do_flush drops warm-up rows). CT_PHASE
    // uses a compile-time ring base when kh * KD % NBUF == 0, else the runtime comp_phase.
    auto compute_row = [&]<int Y_LOCAL>(int y, int prefetch_end, bool do_flush) {
        static_for<KD>([&]<int T>() {
            // The stream position PREFETCH_AHEAD past (y, T); rows past prefetch_end load OOB.
            constexpr int AY     = (T + PREFETCH_AHEAD) / KD;
            constexpr int AT     = (T + PREFETCH_AHEAD) % KD;
            const int prefetch_y = (y + AY < prefetch_end) ? (y + AY) : hi_eff;
            sync_input();
            if constexpr(CT_PHASE)
            {
                constexpr int CP = (Y_LOCAL * KD + T) % NUM_INPUT_LDS_BUFFERS;
                constexpr int LP = (CP + PREFETCH_AHEAD) % NUM_INPUT_LDS_BUFFERS;
                issue_input_load.template operator()<LP, AT>(prefetch_y);
                if constexpr(USE_SPARSE)
                {
                    static_for<KSP>([&]<int SP>() {
                        smat_b sinput = load_sinput(CP * INPUT_LDS_BUFFER_UINT4, SP);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                            arch::smma::wmma(acc.block(p_idx, 0),
                                             sweights_reg.block(SP, T * cfg.kh + R),
                                             sinput,
                                             acc.block(p_idx, 0));
                        });
                    });
                }
                else
                {
                    static_for<KWP>([&]<int PH>() {
                        mat_b input_reg = load_dinput(CP * INPUT_LDS_BUFFER_UINT4, PH);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                            arch::mma<>::wmma(acc.block(p_idx, 0),
                                              weights_reg.block(PH, T * cfg.kh + R),
                                              input_reg,
                                              acc.block(p_idx, 0));
                        });
                    });
                }
            }
            else
            {
                dispatch<NUM_INPUT_LDS_BUFFERS>(
                    (comp_phase + PREFETCH_AHEAD) % NUM_INPUT_LDS_BUFFERS,
                    [&]<int LP>() { issue_input_load.template operator()<LP, AT>(prefetch_y); });
                if constexpr(USE_SPARSE)
                {
                    static_for<KSP>([&]<int SP>() {
                        smat_b sinput = load_sinput(comp_phase * INPUT_LDS_BUFFER_UINT4, SP);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                            arch::smma::wmma(acc.block(p_idx, 0),
                                             sweights_reg.block(SP, T * cfg.kh + R),
                                             sinput,
                                             acc.block(p_idx, 0));
                        });
                    });
                }
                else
                {
                    static_for<KWP>([&]<int PH>() {
                        mat_b input_reg = load_dinput(comp_phase * INPUT_LDS_BUFFER_UINT4, PH);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int p_idx = (Y_LOCAL - R + cfg.kh) % cfg.kh;
                            arch::mma<>::wmma(acc.block(p_idx, 0),
                                              weights_reg.block(PH, T * cfg.kh + R),
                                              input_reg,
                                              acc.block(p_idx, 0));
                        });
                    });
                }
            }

            comp_phase = (comp_phase + 1) % NUM_INPUT_LDS_BUFFERS;
        });

        constexpr int P_FLUSH = (Y_LOCAL + 1) % cfg.kh;
        const int p_out       = y + py - (cfg.kh - 1);
        if(do_flush)
            flush_p(acc.template sub<1, 1>(P_FLUSH, 0), p_out);
        acc.block(P_FLUSH, 0) = mat_acc{};
    };

    for(int y_base = stream_y_lo; y_base + cfg.kh <= main_y_hi; y_base += cfg.kh)
    {
        static_for<cfg.kh>([&]<int Y_LOCAL>() {
            const int y = y_base + Y_LOCAL;
            // Rows past this chunk's span become phantom OOB loads (hi_eff reads 0) to
            // hold the in-flight count constant.
            //
            // Warm-up rows (y < own_y_lo) seed the ring, so their flush is suppressed.
            compute_row.template operator()<Y_LOCAL>(y, end_y, y >= own_y_lo);
        });
    }

    if(is_last_chunk)
    {
        const int y_rem_base = (hi_eff / cfg.kh) * cfg.kh;
        static_for<cfg.kh>([&]<int Y_LOCAL>() {
            if(Y_LOCAL >= hi_eff % cfg.kh)
                return;
            const int y = y_rem_base + Y_LOCAL;
            compute_row.template operator()<Y_LOCAL>(y, hi_eff, true);
        });
    }

    if(is_last_chunk)
    {
        // Stride-1 output rows (fh, not the bucket's cfg.kh, sets how many).
        const int ho_stride1  = hi_eff + 2 * py - (fh - 1);
        const int tail_end    = (cfg.stride == 2) ? ho_stride1 : ho;
        const int tail_lo     = hi_eff - cfg.kh + 1 + py;
        const auto flush_tail = [&](bunnies::reg_tile_concept auto const& slot, int p_out) {
            if(p_out >= tail_end)
                return;
            if constexpr(cfg.stride == 2)
            {
                if(p_out % 2 != 0 || p_out / 2 >= ho)
                    return;
            }
            __syncthreads();
            flush_p(slot, p_out);
        };
        if constexpr(cfg.kh > 23)
        {
            // Past kh 23 the compiler lowers a runtime-indexed ring to scratch, so walk the
            // slots statically: slot P holds row tail_lo + j.
            const int slot_lo = (hi_eff + 1) % cfg.kh;
            static_for<cfg.kh>([&]<int P>() {
                bunnies::reg_tile<mat_acc, 1, 1> slot;
                slot.block(0, 0) = acc.block(P, 0);
                acc.block(P, 0)  = mat_acc{};
                flush_tail(slot, tail_lo + (P - slot_lo + cfg.kh) % cfg.kh);
            });
        }
        else
        {
            for(int p_out = tail_lo; p_out < tail_end; p_out++)
            {
                const int p_idx = (p_out - py + cfg.kh) % cfg.kh;
                bunnies::reg_tile<mat_acc, 1, 1> slot;
                dispatch<cfg.kh>(p_idx, [&]<int P>() {
                    slot.block(0, 0) = acc.block(P, 0);
                    acc.block(P, 0)  = mat_acc{};
                });
                flush_tail(slot, p_out);
            }
        }
    }
}

template <Config cfg, DataType DT, bool TRANSPOSED = false>
__global__
__launch_bounds__(cfg.block_size(), cfg.min_waves_per_simd()) void conv2d_depthwise_1d_toeplitz_nhwc_cdna4(
    const ToType<DT>* __restrict__ in,
    const ToType<DT>* __restrict__ wei,
    double /*alpha*/,
    double /*beta*/,
    ToType<DT>* __restrict__ out,
    int N,
    int C,
    int /*c_per_group*/,
    int /*k_per_group*/,
    int hi,
    int wi,
    int ho,
    int wo,
    int fy,
    int fx,
    int /*sy*/,
    int /*sx*/,
    int /*dy*/,
    int /*dx*/,
    int py,
    int px,
    DepthParams dp)
{
    conv2d_depthwise_1d_toeplitz_nhwc_impl<cfg, DT>(
        in, wei, out, N, C, hi, wi, ho, wo, fy, fx, py, px, dp, TRANSPOSED);
}

// Weight elements one wave loads for its 8 channels, the first live_ch of which lie inside C.
//
// A filter of the config's kh × kw loads only its nonzero taps. A smaller 1-D filter run on a
// larger config loads every element of the weight operands, zero taps included.
inline int wave_weight_loads(const Config& cfg, int fh, int fw, int kd_w, int live_ch)
{
    const bool sparse = cfg.sparse();
    const int passes  = cfg.passes();
    const int rds     = cfg.kh * cfg.kd;
    if(fh != cfg.kh || fw != cfg.kw)
        return passes * rds * (sparse ? 256 : 64);
    int live = 0;
    for(int rd = 0; rd < rds; ++rd)
    {
        if(rd / cfg.kh >= kd_w)
            continue;
        for(int p = 0; p < passes; ++p)
        {
            if(sparse)
            {
                // Row m holds channel m % 8 at output column m / 8; group g, position kk.
                for(int m = 0; m < 16; ++m)
                    for(int g = 0; g < 16; ++g)
                    {
                        const int kk = 4 * g + m % 4;
                        const int s  = 8 * p + kk / 8 - m / 8;
                        live += kk % 8 == m % 8 && m % 8 < live_ch && s >= 0 && s < fw;
                    }
            }
            else
            {
                for(int lane = 0; lane < 64; ++lane)
                {
                    const int row = lane % 16;
                    const int s   = 4 * p + lane / 16 - grouped_8c_transforms::GT::q(row);
                    live += grouped_8c_transforms::GT::k(row) < live_ch && s >= 0 && s < fw;
                }
            }
        }
    }
    return live;
}

// HIPCONV_DW1D_TRANSPOSE=0 or 1 pins runs_transposed where both paths have configs, -1 if unset.
inline int transpose_pin()
{
    static const int pin = [] {
        const char* v = std::getenv("HIPCONV_DW1D_TRANSPOSE");
        return v ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return pin;
}

// Whether a kh × 1 layer runs on the 1 × kw configs with H and W exchanged; no data moves.
//
// tf32 past kh 25 has only the transposed configs. Elsewhere the layer transposes where a fit
// of the two paths' measured times predicts it more than 1.5× faster
// (docs/algorithms/details/toeplitz/depthwise-1d-toeplitz-transpose.md).
inline bool runs_transposed(const ConvParams& par)
{
    if(par.dims != 2 || par.kw != 1 || par.kh < 2)
        return false;
    if(sizeof_data_type(par.input_type) == 4 &&
       compiled_filter(par.kh, 1).kh > depthwise_filters::tf32_max_col_kh)
        return true;
    if(par.stride_h != 1 && par.stride_h != 2)
        return false;
    if(transpose_pin() >= 0)
        return transpose_pin() == 1;
    const DirectionView v = direction_view(par);
    if(v.p <= 0 || v.q <= 0)
        return false;
    const int tile  = par.direction == Direction::Fprop ? BLOCK_Q / par.stride_h : BLOCK_Q;
    const auto fill = [tile](int n) { return double(n) / (tile * divup(n, tile)); };
    // Workgroups of a path, past MI355X's 256 CUs adding no parallelism to the estimate.
    const int64_t groups = int64_t(par.n) * divup(par.c, 8);
    const auto wgs = [&](int n) { return double(std::min<int64_t>(groups * divup(n, tile), 256)); };
    const double log_kh      = std::log(par.kh);
    const double narrow      = par.c % 8 != 0 ? 1.0 : 0.0;
    const double log_speedup = -0.8379 + 0.5188 * std::log(fill(v.p) / fill(v.q)) +
                               0.6266 * log_kh - 0.0920 * std::log(par.w) +
                               narrow * (0.9251 - 0.3287 * log_kh) + 0.0602 * std::log(par.c) -
                               0.0031 * std::log(par.n) + 0.1697 * std::log(wgs(v.p) / wgs(v.q));
    return log_speedup > std::log(1.5);
}

// The layer the kernel runs: `par`, or for a kh × 1 layer its 1 × kh transpose.
inline ConvParams run_params(const ConvParams& par)
{
    if(!runs_transposed(par))
        return par;
    ConvParams t = par;
    std::swap(t.h, t.w);
    std::swap(t.kh, t.kw);
    std::swap(t.pad_h, t.pad_w);
    std::swap(t.stride_h, t.stride_w);
    std::swap(t.dilation_h, t.dilation_w);
    std::swap(t.p, t.q);
    return t;
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device&,
                 const ConvParams& layer,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* /*workspace*/,
                 hipStream_t stream)
{
    const ConvParams par = run_params(layer);
    auto typed_launch    = [&]<DataType DT>() {
        using dtype = ToType<DT>;
        auto view   = SizeView<cfg.direction>(par);
        auto kernel = conv2d_depthwise_1d_toeplitz_nhwc_cdna4<cfg, DT>;
        if constexpr(cfg.kh == 1 && cfg.kw > 1)
            if(runs_transposed(layer))
                kernel = conv2d_depthwise_1d_toeplitz_nhwc_cdna4<cfg, DT, true>;
        const auto dp = DepthParams::of(par);
        kernel<<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
            static_cast<const dtype*>(in),
            static_cast<const dtype*>(wei),
            1.0,
            0.0,
            static_cast<dtype*>(out),
            par.n * dp.d_out,
            par.c,
            par.channels_per_group(),
            par.filters_per_group(),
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
            dp);
    };
    if constexpr(cfg.elem_bytes == 4)
    {
        typed_launch.template operator()<DataType::tf32>();
    }
    else
        dispatch_half_type(par.input_type, typed_launch);
}

// The kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    auto handle = [&]<DataType DT>() {
        handles.main = kernel_handle(conv2d_depthwise_1d_toeplitz_nhwc_cdna4<cfg, DT>);
        if constexpr(cfg.kh == 1 && cfg.kw > 1)
            if(runs_transposed(par))
                handles.main =
                    kernel_handle(conv2d_depthwise_1d_toeplitz_nhwc_cdna4<cfg, DT, true>);
    };
    if constexpr(cfg.elem_bytes == 4)
        handle.template operator()<DataType::tf32>();
    else
        dispatch_half_type(par.input_type, handle);
    return handles;
}

// The fields of a config that must equal the layer's, and the dispatch key they hash to.
struct Key
{
    Direction direction;
    int elem_bytes;
    int kd;
    int kh;
    int kw;
    // Dgrad maps the forward stride to the upsample factor (cfg.dilation) and forward dilation to
    // cfg.stride, mirroring SizeView<Dgrad>.
    int stride;
    int dilation;
    // Route by channel alignment: narrow owns C % 8 != 0, wide owns C % 8 == 0.
    bool narrow_c;
    // The batch fold preferred_wfold picks, so one fold family is valid per shape.
    //
    // On a small map the F=1 configs drop out and the folded configs run. Auto-pad rounds compute
    // up to a full tile (blocks_w = divup(out_w, w_sub)); padded columns read 0 and are masked on
    // store, so unfoldable widths (e.g. 7) fold for free.
    int w_fold;

    constexpr bool operator==(const Key&) const = default;
};

constexpr Key key_of(const Config& cfg)
{
    return {cfg.direction,
            cfg.elem_bytes,
            cfg.kd,
            cfg.kh,
            cfg.kw,
            cfg.stride,
            cfg.dilation,
            cfg.narrow_c,
            cfg.w_fold};
}

// Every forward config has dilation 1, so a forward layer with dilation != 1 has no matching key.
static_assert([] {
    for(const Config& c : configs)
        if(c.direction != Direction::Dgrad && c.dilation != 1)
            return false;
    return true;
}());

// A wide config's block_c is a multiple of 8, so it tiles only layers with C % 8 == 0, as
// narrow_c encodes.
static_assert([] {
    for(const Config& c : configs)
        if(!c.narrow_c && c.block_c() % 8 != 0)
            return false;
    return true;
}());

// A conv3d folds output depth into the batch, so its tiles see this many images.
inline int planes(const ConvParams& par)
{
    return par.n * DepthParams::of(par).d_out;
}

// Auto-pick heuristic: the batch-fold factor for `par` (1 = none).
//
// Single source of truth for auto-selection. The tile stride is the fprop output
// subsample; dgrad runs a stride-1 tile carrying the forward stride as input
// upsampling, so its geometry is stride-independent. A single-image tile makes
// tile_out = BLOCK_Q/kstride outputs; we auto-fold only small maps (out_w <=
// tile_out/2, tile <= 50% full), where folding is a proven win -- larger maps keep
// F=1 (halo re-read outweighs the tail reclaim). Prefer the smallest F (widest
// sub-tile) that fills the tile with a majority-real tail, since wider sub-tiles
// re-read less halo (F=2 beat F=4 at W=16).
inline int preferred_wfold(const ConvParams& par)
{
    // A direct is_valid_config call reaches this through key_for without is_applicable.
    //
    // is_applicable admits only strides 1 and 2, and a larger stride would divide by zero
    // below.
    if(par.stride_h != 1 && par.stride_h != 2)
        return 1;
    const bool is_dgrad = par.direction == Direction::Dgrad;
    if(par.dilation_h != 1 || par.dilation_w != 1)
        return 1; // forward dilation only
    if(is_one_d(compiled_filter(par.kh, par.kw)))
        return 1;
    if((par.c % 8) != 0)
        return 1; // wide path only
    // Tile stride: fprop subsamples the output; dgrad runs a stride-1 tile (the
    // forward stride becomes input upsampling), so its geometry is stride-1.
    const int kstride  = is_dgrad ? 1 : par.stride_h;
    const int out_w    = direction_view(par).q;
    const int tile_out = BLOCK_Q / kstride; // outputs per single-image tile
    if(out_w <= 0 || (out_w % tile_out) == 0)
        return 1; // tile-aligned: no tail
    if(2 * out_w > tile_out)
        return 1; // >50% full: keep F=1
    const auto fills = [&](int F) {
        const int out_sub = (BLOCK_Q / F) / kstride; // outputs per sub-image
        const int rem     = out_w % out_sub;         // padded tail must be majority-real
        return (planes(par) % F) == 0 && (rem == 0 || rem * 2 > out_sub);
    };
    if(fills(2))
        return 2;
    if(fills(4))
        return 4;
    return 1;
}

inline Key key_for(const ConvParams& layer)
{
    const ConvParams par     = run_params(layer);
    const bool dgrad         = par.direction == Direction::Dgrad;
    const FilterShape filter = compiled_filter(par.kh, par.kw);
    return {par.direction,
            static_cast<int>(sizeof_data_type(par.input_type)),
            depth_tap_capacity(par),
            filter.kh,
            filter.kw,
            dgrad ? par.dilation_h : par.stride_h,
            dgrad ? par.stride_h : par.dilation_h,
            par.c % 8 != 0,
            preferred_wfold(par)};
}

class Depthwise_1D_Toeplitz_ConvKernel : public DepthwiseConvKernel
{
public:
    constexpr Depthwise_1D_Toeplitz_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DepthwiseConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "depthwise_1d_toeplitz";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return config_fields(cfg_); }

    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }

    bool is_applicable(const Device& dev, const ConvParams& par) const override
    {
        if(!DepthwiseConvKernel::is_applicable(dev, par))
            return false;
        // Dgrad (backward-data) is the rot180 correlation of dY; stride 1 runs it
        // directly, stride 2 runs it over a 2x-upsampled dY (zeros between samples).
        if(par.direction != Direction::Fprop && par.direction != Direction::Dgrad)
            return false;
        // Both C % 8 == 0 (wide uint4) and C % 8 != 0 (narrow b16) are handled, so no
        // channel-count reject here -- is_valid_config routes each C to its path.
        // Shipped filters (compiled_filter); 1-D ones run on a bucket, taps masked. 5x5
        // is also served by depthwise_2d_toeplitz; this 1D path wins large-spatial.
        if(compiled_filter(par.kh, par.kw).kh == 0)
            return false;
        if(par.stride_h != par.stride_w)
            return false;
        if(par.stride_h != 1 && par.stride_h != 2)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        if(par.pad_h > par.kh - 1 || par.pad_w > par.kw - 1)
            return false;
        // The buffer is rebased per input row, so only one row must fit a 32-bit offset;
        // the image and the batch may push the tensors past 2GB. Dgrad's input row is dY's (q).
        // A transposed layer's kernel rows are its columns, H pixels long.
        const int64_t elem = sizeof_data_type(par.input_type);
        if(int64_t(direction_view(run_params(par)).w) * par.c * elem > INT32_MAX)
            return false;
        // A transposed tile's input columns, at most 62, are rows of the layer under one
        // 32-bit offset.
        const DirectionView v = direction_view(par);
        if(runs_transposed(par) && std::min<int64_t>(v.h, 64) * v.w * par.c * elem > INT32_MAX)
            return false;
        // Output planes fold into the batch, and both plane counts are int on host and device.
        const DepthParams dp = DepthParams::of(par);
        if((int64_t)par.n * std::max(dp.d_in, dp.d_out) > INT32_MAX)
            return false;
        return true;
    }

    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        // key_for reads the H stride and dilation.
        if(par.stride_w != par.stride_h || par.dilation_w != par.dilation_h)
            return false;
        if(key_of(cfg_) != key_for(par))
            return false;
        // The wide path needs block_c to tile C exactly.
        if(!cfg_.narrow_c && par.c % cfg_.block_c() != 0)
            return false;
        if(stages_weights(cfg_) && ConvSize(par).weight_bytes() > INT32_MAX)
            return false;
        if(!grid_fits(get_launch_params(dev, par)))
            return false;
        return true;
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        return launch_params(tile_plan(dev, run_params(par)));
    }

    // One conv kernel, whose workgroups each stream one row chunk of an n-group.
    //
    // A workgroup whose n-group lies inside the batch runs every row of its chunk, warm-up rows
    // included, through kd depth taps; the others exit at once. Each (row, tap) step issues kh
    // MFMA passes per wave and loads one input row into an LDS row buffer.
    //
    // Loads of upsample zero rows, rows past the input, depth taps that miss the input and
    // columns outside the input read nothing: they get an out-of-range offset or are skipped.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& layer) const override
    {
        const ConvParams par    = run_params(layer);
        const TilePlan t        = tile_plan(dev, par);
        const DirectionView v   = view(par);
        const int hi_eff        = cfg_.streamed_rows(v.h);
        const int n_full_blocks = hi_eff / cfg_.kh;
        const int ups           = cfg_.dilation;

        // (row, tap) steps of one workgroup of each chunk, and each chunk's real input rows (the
        // multiples of ups), summed over chunks.
        double steps     = 0;
        double real_rows = 0;
        for(int h = 0; h < t.num_h_chunks; ++h)
        {
            const RowChunk c = row_chunk(h, t.num_h_chunks, n_full_blocks, hi_eff, cfg_.kh);
            steps += (c.end_y - c.stream_y_lo) * cfg_.kd;
            real_rows += multiples_in(c.stream_y_lo, c.end_y - 1, ups, v.h);
        }

        // Depth taps that hit the input, summed over the output planes of the batch.
        const DepthParams dp = DepthParams::of(par);
        const double taps    = static_cast<double>(live_depth_taps(dp)) * par.n;

        // Input columns that load, summed over the column blocks. A block spans w_sub + kw - 1
        // columns of the upsampled row; the multiples of ups inside the input load.
        double cols = 0;
        for(int b = 0; b < t.blocks_w; ++b)
        {
            const int start = b * cfg_.w_sub() - v.pad_w;
            cols += multiples_in(start, start + cfg_.w_sub() + cfg_.kw - 2, ups, v.w);
        }

        const MfmaShape inst = cfg_.sparse() ? SMFMAC_16X16X64 : MFMA_16X16X32;
        const double step_instrs =
            mfmas_per_product(cfg_.elem_bytes == 4) * cfg_.waves_per_wg * cfg_.kh * cfg_.passes();
        const int elem = cfg_.elem_bytes;
        // Every channel block lies inside C: without narrow_c, C % block_c == 0 is required; with
        // narrow_c, only channels below C load.
        const double input_reads = real_rows * taps * cols * static_cast<double>(par.c) * elem;

        // Each workgroup whose n-group lies inside the batch loads its channel block's weights.
        const int fh        = cfg_.filter_h(par.kh);
        const int fw        = cfg_.filter_w(par.kw);
        const int kd_w      = cfg_.kd == 1 ? 1 : dp.kd;
        double weight_elems = 0;
        if(stages_weights(cfg_))
            weight_elems = static_cast<double>(t.blocks_c) * cfg_.block_c() * cfg_.kh * cfg_.kw;
        else if(!cfg_.narrow_c)
            weight_elems = static_cast<double>(t.blocks_c) * cfg_.waves_per_wg *
                           wave_weight_loads(cfg_, fh, fw, kd_w, cfg_.group_size);
        else
            for(int b = 0; b < t.blocks_c; ++b)
                weight_elems += wave_weight_loads(
                    cfg_, fh, fw, kd_w, min(cfg_.group_size, par.c - b * cfg_.group_size));

        const double wgs = static_cast<double>(t.blocks_w) * t.blocks_c * t.n_groups;
        PassCost conv    = conv_pass(
            launch_params(t), resources_of(launched_kernels(dev, layer).main), dev.cu_count);
        conv.matrix_flops  = wgs * steps * (step_instrs * inst.flops);
        conv.matrix_cycles = wgs * steps * (step_instrs * inst.cycles);
        conv.bytes_read    = input_reads + static_cast<double>(t.blocks_w) * t.n_groups *
                                            t.num_h_chunks * weight_elems * elem;
        conv.bytes_written = result_bytes(par);
        LaunchCost cost;
        cost.add(conv);
        return cost;
    }

private:
    // The fprop-shaped problem cfg_'s kernel runs.
    DirectionView view(const ConvParams& par) const
    {
        return cfg_.direction == Direction::Dgrad ? direction_view<Direction::Dgrad>(par)
                                                  : direction_view<Direction::Fprop>(par);
    }

    // The launch's tiling: w-tiles × n-group folds in x, channel blocks in y, and n-group fold
    // blocks × row chunks in z.
    struct TilePlan
    {
        int blocks_w;
        int blocks_c;
        int n_groups;
        int eff_n_fold;
        int blocks_n_fold;
        int num_h_chunks;
    };

    LaunchParams launch_params(const TilePlan& t) const
    {
        LaunchParams launch;
        launch.grid = dim3(t.blocks_w * t.eff_n_fold, t.blocks_c, t.blocks_n_fold * t.num_h_chunks);
        launch.block_size = dim3(cfg_.block_size(), 1, 1);
        return launch;
    }

    TilePlan tile_plan(const Device& dev, const ConvParams& par) const
    {
        // Folded W tiling: the w-tile is w_sub()-wide and the batch is enumerated in
        // n_groups slots of w_fold images.
        const int output_block_q = cfg_.w_sub() / cfg_.stride;
        const int blocks_w       = divup(view(par).q, output_block_q);
        const int blocks_c       = divup(par.c, cfg_.block_c());
        const int n_groups       = divup(planes(par), cfg_.w_fold);
        // Cap n_fold at n_groups so a small folded batch spawns no empty x-slots.
        // Must match the device decode.
        const int eff_n_fold    = min(cfg_.n_fold, n_groups);
        const int blocks_w_n    = blocks_w * eff_n_fold;
        const int blocks_n_fold = divup(n_groups, eff_n_fold);

        // H-tiling: the serial row loop means waves don't grow with H, under-subscribing
        // the GPU.
        //
        // Split into num_h_chunks workgroups (gridDim.z) chosen to just fill it, capped so
        // chunks stay large enough to bound the warm-up halo re-read.
        const int n_full_blocks = cfg_.streamed_rows(view(par).h) / cfg_.kh;

        int num_h_chunks = 1;
        if(n_full_blocks > 1)
        {
            const int64_t base_wgs = static_cast<int64_t>(blocks_w_n) * blocks_c * blocks_n_fold;
            // Target ~4 workgroups per CU; only tile when the base grid falls short.
            const int target_wgs = 4 * dev.cu_count;
            // Each chunk re-reads one warm-up kh-block, so cap chunks at n_full_blocks/2
            // (halo <= 50%).
            //
            // Floor of 2 (not 1) lets very short maps (n_full_blocks in {2,3}, e.g. 7x7)
            // still split in two instead of a single serial stream; identical to n/2 for
            // n_full_blocks >= 4.
            const int max_chunks_by_halo = max(2, n_full_blocks / 2);
            if(base_wgs < target_wgs)
            {
                num_h_chunks = divup(target_wgs, static_cast<int>(base_wgs));
                num_h_chunks = min(num_h_chunks, max_chunks_by_halo);
                num_h_chunks = min(num_h_chunks, n_full_blocks);
                num_h_chunks = max(num_h_chunks, 1);
            }
        }
        return {blocks_w, blocks_c, n_groups, eff_n_fold, blocks_n_fold, num_h_chunks};
    }

    const Config& cfg_;
};

} // namespace depthwise_1d_toeplitz
} // namespace hipconv::cdna4
