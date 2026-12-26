#pragma once

// Fused patch-embedding convolution: a permuting load feeding one MFMA GEMM.
//
// See docs/algorithms/direct/patch-embed-cdna4.md.

#include "config.h"
#include "bunnies_cdna4.hpp"
#include "config_desc.h"
#include "config_table.h"
#include "direct_conv_kernel.h"
#include "direction_field.h"
#include "grouped/mfma_dispatch.h"
#include "mfma_flops.h"
#include "input_type_dispatch.h"
#include "resident_waves.h"
#include "detail.h"
#include "lds_layout.h"
#include "narrow_dw.h"

#include <algorithm>
#include <cmath>
#include "hip_util.h"
#include "launch_params.h"
#include "magic_division.h"
#include "memory.h"
#include "packed_ops.h"
#include "persistent_grid.h"
#include "types.h"
#include "hipconv/conv_params.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <type_traits>

namespace hipconv::cdna4::patch_embed
{

// The bunnies format tag the MFMA computes in: a 16-bit operand type as it is, tf32 as the bf16
// big/small split it computes as.
template <DataType DT>
constexpr bunnies::fpfmt operand_fmt = DT == DataType::tf32   ? bunnies::fpfmt::e8m10_e8m7x2split
                                       : DT == DataType::bf16 ? bunnies::fpfmt::e8m7
                                                              : bunnies::fpfmt::e5m10;


// The layer geometry the kernel indexes with, flattened to what the loops need.
struct LayerPars
{
    int h, w, c;
    int kh, kw;
    int sh, sw; // stride, at least the filter: the patches never overlap
    int p, q;
    int k;               // output channels
    int kgemm;           // kh * kw * c, the GEMM's reduction depth
    int rows;            // n * p * q, the GEMM's M
    int patch_row;       // kw * c, the K span of one filter row
    int kpad_row;        // patch_row rounded up to a granule, when the config pads rows
    int64_t input_elems; // n * h * w * c
    int split_rows;      // wgrad: the reduction rows one split walks, a whole chunk pair
    MagicDiv q_div;      // wgrad decodes a row per staged piece, so its divides go magic
    MagicDiv p_div;
    int tiles_n; // fprop/dgrad: N tiles per M tile in the flattened grid
    int pad_h, pad_w;
};

// Whether a staged granule of the A matrix stays inside one filter row.
//
// Not an alignment test: filter rows are w*c apart, so a piece may not straddle two.
inline bool addressing_fits(const Config& cfg, const ConvParams& par)
{
    // The padding config pulls a row's last granule back to end on the row's last element, so
    // it fits any row; one shorter than a granule starts before it, see SHORT_ROW.
    return cfg.row_pad || (par.kw * par.c) % GRANULE == 0;
}

// Wgrad reduces over the spatial rows and leaves only the small dW to tile, which cannot
// fill the machine; the rows split across blockIdx.z instead, and each split adds its share
// into dW. A split is a whole number of chunk pairs, so the walk needs no tail.
//
// A padding config lays each filter row out at a whole number of granules, so wgrad's M axis
// -- the filter, not a reduction here -- is kh rows of that padded width.
inline int wgrad_filter_axis(const Config& cfg, const ConvParams& par)
{
    return par.kh * cfg.padded_row(par.kw * par.c);
}

// Workgroups a CU holds at once: LDS or the accumulator's registers bound it, and past three
// the extra splits' atomics cost more than the occupancy returns.
inline int wgrad_slots(const Config& cfg)
{
    const int lds  = static_cast<int>(bunnies::arch_cdna4::lds_bytes) / cfg.lds_bytes();
    const int regs = 512 / (cfg.acc_vgprs() + 96) / std::max(1, cfg.waves() / 4);
    return std::clamp(std::min(lds, regs), 1, 3);
}

// The most rows one workgroup's range may cover. Its descriptors rebase on the first image and
// row it touches, so only that range -- the images it reaches in X, the rows it reaches in Y or
// dY -- has to fit the 32-bit offsets; a range starting mid-image reaches into one more.
inline int64_t span_rows(const ConvParams& par)
{
    const int64_t limit = INT32_MAX / static_cast<int64_t>(sizeof_data_type(par.input_type));
    // The padded image, so a patch corner in the padding still fits the offsets. Padding near the
    // int range overflows the product, which would otherwise wrap to a small image.
    int64_t image = 0;
    if(__builtin_mul_overflow(int64_t{par.h} + 2 * int64_t{par.pad_h},
                              int64_t{par.w} + 2 * int64_t{par.pad_w},
                              &image) ||
       __builtin_mul_overflow(image, int64_t{par.c}, &image) || image > limit)
        return 0;
    const int64_t by_x = (limit / image - 2) * par.p * par.q;
    const int64_t by_r = limit / std::max(par.k, par.kh * par.kw * par.c);
    return std::min(by_x, by_r);
}

inline int wgrad_split_rows(const Config& cfg, const ConvParams& par, int cu_count)
{
    const int64_t pair = 2 * cfg.k_chunk;
    const int64_t rows = static_cast<int64_t>(par.n) * par.p * par.q;
    const int axis     = wgrad_filter_axis(cfg, par);
    const int64_t tiles =
        ((axis + cfg.m_tile() - 1) / cfg.m_tile()) * ((par.k + cfg.n_tile() - 1) / cfg.n_tile());
    const int64_t pairs = (rows + pair - 1) / pair;
    // Rounded down, so every split is resident at once: one left over waits a whole walk.
    // Never so few that a split's rows outgrow what one rebased descriptor reaches.
    const int64_t most = std::max<int64_t>(1, span_rows(par) / pair);
    const int64_t splits =
        std::clamp<int64_t>(cu_count * wgrad_slots(cfg) / tiles, (pairs + most - 1) / most, pairs);
    return static_cast<int>((pairs + splits - 1) / splits * pair);
}

inline int wgrad_splits(const Config& cfg, const ConvParams& par, int cu_count)
{
    const int64_t rows = static_cast<int64_t>(par.n) * par.p * par.q;
    const int64_t per  = wgrad_split_rows(cfg, par, cu_count);
    return static_cast<int>((rows + per - 1) / per);
}

inline LayerPars layer_pars(const Config& cfg, const ConvParams& par, int cu_count)
{
    return LayerPars{
        par.h,
        par.w,
        par.c,
        par.kh,
        par.kw,
        par.stride_h,
        par.stride_w,
        par.p,
        par.q,
        par.k,
        par.kh * par.kw * par.c,
        par.n * par.p * par.q,
        par.kw * par.c,
        cfg.padded_row(par.kw * par.c),
        static_cast<int64_t>(par.n) * par.h * par.w * par.c,
        par.direction == Direction::Wgrad ? wgrad_split_rows(cfg, par, cu_count) : 0,
        MagicDiv(static_cast<uint32_t>(par.q)),
        MagicDiv(static_cast<uint32_t>(par.p)),
        ((par.direction == Direction::Dgrad ? par.kh * par.kw * par.c : par.k) + cfg.n_tile() - 1) /
            cfg.n_tile(),
        par.pad_h,
        par.pad_w};
}

// How a kernel treats padding: none; padding whose image edges fall on granule boundaries, so a
// granule lies wholly inside or outside X; or edges that cut granules, whose elements each test.
// See docs/algorithms/details/direct/patch-embed-padding.md.
enum PadMode : int
{
    NO_PAD,
    PAD_WHOLE,
    PAD_EDGE,
};

namespace detail
{

// The slot a row stores granule g at, XOR-swizzled so a 16-lane MFMA read spreads over
// every granule of the tile instead of hitting one bank column; see GranuleTile.
template <Config cfg>
__device__ inline int swizzled(int row, int g)
{
    return GranuleTile<cfg.granules()>::slot(row, g);
}

// The element offset of a (row, granule) piece in either LDS tile.
template <Config cfg>
__device__ inline int lds_offset(int row, int g)
{
    return row * cfg.k_chunk + swizzled<cfg>(row, g) * GRANULE;
}

// Where a patch starts in X: its row, and its element of that row. Padding puts either before
// the image.
struct Corner
{
    int y, xc;
};

__device__ inline Corner patch_corner(const LayerPars& pars, int p_i, int q_i)
{
    return {p_i * pars.sh - pars.pad_h, (q_i * pars.sw - pars.pad_w) * pars.c};
}

// Whether element s of filter row r, in the patch starting at `at`, lies inside X.
__device__ inline bool in_image(const LayerPars& pars, Corner at, int r, int s)
{
    return static_cast<uint32_t>(at.y + r) < static_cast<uint32_t>(pars.h) &&
           static_cast<uint32_t>(at.xc + s) < static_cast<uint32_t>(pars.w * pars.c);
}

// The elements [lo, hi) of the granule at element s of filter row r that lie inside X; empty
// when lo == hi. Padding that is no whole number of granules puts an image edge inside one.
struct Span
{
    int lo, hi;
};

__device__ inline Span in_image_span(const LayerPars& pars, Corner at, int r, int s)
{
    if(static_cast<uint32_t>(at.y + r) >= static_cast<uint32_t>(pars.h))
        return {0, 0};
    const int x  = at.xc + s;
    const int lo = std::max(0, -x);
    return {lo, std::max(lo, std::min(GRANULE, pars.w * pars.c - x))};
}

// The input element offset an A row reads from: the (n_i, p_i, q_i) it decodes to. With PAD the
// offset can fall before the row's image, and `at` takes the patch's corner.
//
// A row past the problem gets an offset past the buffer, which the descriptor zero-fills.
// img0 is the image the caller's descriptor starts on.
template <bool PAD = false>
__device__ inline int
row_origin(const LayerPars& pars, int m, int oob, int img0, Corner* at = nullptr)
{
    if(m >= pars.rows)
        return oob;
    const int q_i  = m % pars.q;
    const int rest = m / pars.q;
    const int p_i  = rest % pars.p;
    const int n_i  = rest / pars.p - img0;
    if constexpr(PAD)
    {
        *at = patch_corner(pars, p_i, q_i);
        return (n_i * pars.h + at->y) * pars.w * pars.c + at->xc;
    }
    return ((n_i * pars.h + p_i * pars.sh) * pars.w + q_i * pars.sw) * pars.c;
}

// row_origin for a row known to be in range, with the two divides magic.
template <bool PAD = false>
__device__ inline int row_origin_magic(const LayerPars& pars, int m, int img0, Corner* at = nullptr)
{
    const int mq  = static_cast<int>(pars.q_div.div(static_cast<uint32_t>(m)));
    const int q_i = m - mq * pars.q;
    const int n_i = static_cast<int>(pars.p_div.div(static_cast<uint32_t>(mq)));
    const int p_i = mq - n_i * pars.p;
    if constexpr(PAD)
    {
        *at = patch_corner(pars, p_i, q_i);
        return ((n_i - img0) * pars.h + at->y) * pars.w * pars.c + at->xc;
    }
    return (((n_i - img0) * pars.h + p_i * pars.sh) * pars.w + q_i * pars.sw) * pars.c;
}

// The logical granule a staging slot fetches, since a DTL load's LDS slot is lane order and not
// the loader's to pick -- so the swizzle has to move to the global address. The register split
// fills each plane at the slot the copy would have, so tf32 shares it.
template <Config cfg>
__device__ inline int granule_for_slot(int row, int slot_g)
{
    return GranuleTile<cfg.granules()>::slot(row, slot_g);
}

template <Config cfg>
using TransposeB = TransposeTile<cfg.n_tile()>;

// The dX element that dgrad's result for (row m, filter element j) belongs to.
//
// The inverse of row_origin's gather, and a permutation because the patches do not overlap.
// A whole filter row is contiguous here, which is what lets an aligned row store eight wide.
//
// Written as the row's patch origin plus the filter row's step across the image plus j, rather
// than by decoding (n_i, p_i, q_i, r, s, ch): the two forms agree, and this one divides three
// times where that one divides five, on an axis the epilogue walks per element. What is left
// depends on m alone, so it hoists out of the column loop.
__device__ inline int patch_offset(const LayerPars& pars, int m, int j)
{
    return row_origin(pars, m, 0, 0) + (j / pars.patch_row) * (pars.w - pars.kw) * pars.c + j;
}

} // namespace detail

// Fprop computes Y = A(X) * W; dgrad computes dA = dY * W and scatters dA over dX; wgrad
// computes one split of dW = dY^T * A(X) and adds it into the fp32 dW.
//
// Both walk the same staged GEMM, so the pipeline and the MFMA loop are shared. They differ
// in which side permutes -- fprop on the way in, dgrad on the way out -- and in the
// reduction axis, which is kh*kw*c for fprop, the output channels for dgrad, and the spatial
// rows for wgrad -- whose tiles are the filter axis (M) and the output channels (N).
//
// NARROW_K names a k the granule does not divide. It is a template parameter rather than a branch
// so the kernel that serves every other k compiles exactly as if it were not there: as a runtime
// test it cost the 16x16 stem's dgrad 13%.
//
// SHORT names a filter row shorter than a granule, on the same terms: compiled into every padded
// kernel, its walk cost the 8x8 and 14x14 stems 2-5%. PAD names a padded layer, whose gather
// zero-fills the elements outside X and whose scatter drops them.
template <Config cfg, DataType DT, Direction DIR, bool NARROW_K, bool SHORT, int PAD>
__device__ void patch_embed_impl(LayerPars pars,
                                 const ToType<DT>* __restrict__ in_all,
                                 const ToType<DT>* __restrict__ wei_all,
                                 void* __restrict__ out_raw)
{
    using dtype = ToType<DT>;
    using vec_t = std::conditional_t<DT == DataType::bf16, bf16x8_t, fp16x8_t>;

    constexpr bool is_dgrad = DIR == Direction::Dgrad;
    constexpr bool is_wgrad = DIR == Direction::Wgrad;
    constexpr bool is_tf32  = DT == DataType::tf32;
    static_assert(is_tf32 == cfg.is_tf32(), "a config is compiled for one element width");

    using arch = bunnies::arch_cdna4;
    using dtl  = arch::buffer_load_lds<16>;

    // Filters take the A role and spatial rows the B role: the accumulator hands a lane
    // four contiguous values of A's axis, which is what the epilogue's wide store needs.
    using mat_filt = arch::matrix<operand_fmt<DT>, MFMA_N, MFMA_K, bunnies::use::A>;
    using mat_spat = arch::matrix<operand_fmt<DT>, MFMA_K, MFMA_M, bunnies::use::B>;
    using mat_acc  = arch::matrix<bunnies::fpfmt::e8m23, MFMA_N, MFMA_M, bunnies::use::Acc>;
    using rt_filt  = bunnies::reg_tile<mat_filt, cfg.wave_n16(), 1>;
    using rt_spat  = bunnies::reg_tile<mat_spat, 1, cfg.wave_m16()>;
    using rt_acc   = bunnies::reg_tile<mat_acc, cfg.wave_n16(), cfg.wave_m16()>;
    using mat_out  = arch::matrix<operand_fmt<DT>, MFMA_N, MFMA_M, bunnies::use::Acc>;
    using rt_out   = bunnies::reg_tile<mat_out, cfg.wave_n16(), cfg.wave_m16()>;

    constexpr int granules   = cfg.granules();
    constexpr int elem_bytes = sizeof(dtype);

    // What a tile holds: one plane's element, the planes back to back.
    using lds_t          = typename bunnies::plane_t<0, mat_filt>::base_storage_t;
    constexpr int PLANES = bunnies::num_planes<mat_filt>;
    static_assert(std::is_same_v<lds_t, typename bunnies::plane_t<0, mat_spat>::base_storage_t> &&
                      PLANES == bunnies::num_planes<mat_spat>,
                  "A and B stage the same planes");
    // The staging writes what the reads take: split_one tf32's bf16 pair, 16-bit the operand.
    static_assert(PLANES == (is_tf32 ? 2 : 1), "tf32 stages two planes, 16-bit one");
    // One LDS tile's elements, and so the distance between its planes.
    constexpr int A_TILE = cfg.m_tile() * cfg.k_chunk;
    constexpr int B_TILE = cfg.n_tile() * cfg.k_chunk;

    // Four declarations, not two arrays of two: a partial vmcnt needs the waitcnt pass to
    // tell a read's object from the in-flight DMA's, and one indexed array is one object.
    __shared__ lds_t a_lds0[PLANES * A_TILE];
    __shared__ lds_t a_lds1[PLANES * A_TILE];
    __shared__ lds_t b_lds0[PLANES * B_TILE];
    __shared__ lds_t b_lds1[PLANES * B_TILE];

    auto a_buf = [&]<int B>() -> lds_t* { return B ? a_lds1 : a_lds0; };
    auto b_buf = [&]<int B>() -> lds_t* { return B ? b_lds1 : b_lds0; };

    // Fprop and dgrad walk the grid with N fastest, so the N tiles of one M tile run together
    // and the M-side operand they share -- X, or dY -- leaves HBM once instead of once per N
    // tile. With M outermost, each re-read came back from DRAM once that operand outgrew MALL.
    //
    // Consecutive workgroups go round-robin to the XCDs, each with its own L2, so the tile
    // order is also regrouped to give every XCD a contiguous run: the N tiles of an M tile then
    // share one L2 instead of reading the same A rows into several.
    int m_idx = static_cast<int>(blockIdx.x);
    int n_idx = static_cast<int>(blockIdx.y);
    if constexpr(!is_wgrad)
    {
        constexpr int XCDS = persistent::NUM_XCD;
        const int block    = static_cast<int>(blockIdx.x);
        const int blocks   = static_cast<int>(gridDim.x);
        const int xcd      = block % XCDS;
        const int local    = block / XCDS;
        const int per      = blocks / XCDS;
        const int extra    = blocks % XCDS; // the first `extra` XCDs take one more
        const int tile =
            xcd < extra ? xcd * (per + 1) + local : extra * (per + 1) + (xcd - extra) * per + local;
        m_idx = tile / pars.tiles_n;
        n_idx = tile - m_idx * pars.tiles_n;
    }
    const int m0  = m_idx * cfg.m_tile();
    const int n0  = n_idx * cfg.n_tile();
    const int tid = threadIdx.x;
    // The first reduction row this workgroup's split walks.
    const int kbase = is_wgrad ? static_cast<int>(blockIdx.z) * pars.split_rows : 0;

    // Every tensor the rows index is rebased on the first image and row this workgroup touches,
    // so offsets span its own range rather than the batch: X and dX by image, Y and dY by row.
    const int row0        = is_wgrad ? kbase : m0;
    const int img0        = row0 / (pars.p * pars.q);
    const int64_t x_base  = static_cast<int64_t>(img0) * pars.h * pars.w * pars.c;
    const int64_t r_base  = static_cast<int64_t>(row0) * pars.k;
    const int64_t r_total = static_cast<int64_t>(pars.rows) * pars.k;
    auto span             = [](int64_t n) {
        return static_cast<int>(std::min<int64_t>(n, INT32_MAX / elem_bytes));
    };
    const dtype* const in  = in_all + (is_dgrad ? r_base : x_base);
    const dtype* const wei = wei_all + (is_wgrad ? r_base : 0);
    // Wgrad writes the fp32 dW through out_raw; the other two write their own dtype here.
    dtype* const out = static_cast<dtype*>(out_raw) + (is_dgrad ? x_base : r_base);

    // Buffer descriptors give the staging loads hardware range checking, so an out-of-range
    // row nulls through its offset instead of a branch.
    const int a_elems = span(is_dgrad ? r_total - r_base : pars.input_elems - x_base);
    const int b_elems = is_wgrad ? span(r_total - r_base) : pars.k * pars.kgemm;
    const auto a_rsrc = arch::make_buffer(in, a_elems);
    const auto b_rsrc = arch::make_buffer(wei, b_elems);
    const int a_oob   = a_elems;
    const int b_oob   = b_elems;

    // A thread keeps one slot column and walks rows a workgroup apart. rows_per_pass is a
    // whole number of swizzle periods, so a slot's row moves but the granule it fetches does not.
    constexpr int rows_per_pass = cfg.threads() / granules;
    static_assert(rows_per_pass % detail::GranuleTile<granules>::period == 0,
                  "a staging slot would change granule columns between passes");
    const int stage_slot_g = tid % granules;
    const int stage_row0   = tid / granules;
    const int stage_g      = detail::granule_for_slot<cfg>(stage_row0, stage_slot_g);
    const int wave_slot0   = tid - (tid % WAVE_SIZE);

    // Dgrad's A side is dY, which is already row-major over its reduction, so its row base
    // is the plain stride; fprop's is where the row's patch starts in X.
    //
    // Wgrad's rows are its reduction and move with the chunk, so fetch_one decodes them; what
    // stays put is a slot's filter column, whose share of the address is kept here instead,
    // -1 past the filter. On a padding config a row's last granule is pulled back to end on
    // the row's last element, as fprop's is; the epilogue drops the columns that repeats.
    // A short row's pulled-back origin is negative, so the past-the-filter mark cannot be -1.
    constexpr int NO_COL = INT32_MIN;
    int a_origin[cfg.a_rounds()];
    // PAD: fprop's patch corner per row; wgrad's filter row and row element per slot.
    detail::Corner a_at[cfg.a_rounds()]{};
    if constexpr(is_wgrad)
    {
        using TT              = detail::TransposeTile<cfg.m_tile()>;
        constexpr int per_row = cfg.m_tile() / GRANULE;
#pragma unroll
        for(int i = 0; i < cfg.a_rounds(); ++i)
        {
            const int slot = tid + i * cfg.threads();
            const int col  = m0 + TT::group_at(slot / per_row, (slot % per_row) * 2) * 4;
            const int r    = col / pars.kpad_row;
            int s          = col - r * pars.kpad_row;
            if constexpr(cfg.row_pad)
                s = std::min(s, pars.patch_row - GRANULE);
            a_origin[i] = r < pars.kh ? r * pars.w * pars.c + s : NO_COL;
            a_at[i]     = {r, s};
        }
    }
    else
    {
#pragma unroll
        for(int i = 0; i < cfg.a_rounds(); ++i)
        {
            const int m = m0 + stage_row0 + i * rows_per_pass;
            if constexpr(is_dgrad)
                a_origin[i] = m < pars.rows ? (m - m0) * pars.k : a_oob;
            else
                a_origin[i] = detail::row_origin<PAD != NO_PAD>(pars, m, a_oob, img0, &a_at[i]);
        }
    }

    int b_origin[cfg.b_rounds()];
    if constexpr(!is_dgrad && !is_wgrad)
    {
#pragma unroll
        for(int i = 0; i < cfg.b_rounds(); ++i)
        {
            const int n = n0 + stage_row0 + i * rows_per_pass;
            b_origin[i] = n < pars.k ? n * pars.kgemm : b_oob;
        }
    }

    // Wave tile.
    const int wave    = tid / WAVE_SIZE;
    const int lane    = tid % WAVE_SIZE;
    const int lane16  = lane % MFMA_M;
    const int lane_hi = lane / MFMA_M; // the lane's eight-element K slice
    const int wave_m  = (wave / cfg.waves_n) * cfg.wave_m16() * MFMA_M;
    const int wave_n  = (wave % cfg.waves_n) * cfg.wave_n16() * MFMA_N;

    rt_acc acc;

    constexpr int W_TAIL  = 1;
    constexpr int DY_TAIL = 2;
    // A filter row shorter than a granule pulls its granule back past the row's start, and for
    // the first patches past the start of X or W, where the descriptor nulls the whole load.
    // 16-bit refills such a granule in LDS; tf32 loads it element by element instead.
    constexpr int SHORT_ROW = 4;

    // tf32's granules in flight: eight fp32 each, from the load that issues with the refill to the
    // split into its planes that follows the compute. A dead slot for a single plane, which
    // compiles away.
    constexpr int STAGED = PLANES > 1 ? cfg.a_rounds() + cfg.b_rounds() : 1;
    bunnies::uint32x4 staged[STAGED][2];

    // Convert an element offset to the byte offset of a buffer load.
    //
    // Unsigned, since the hardware treats buffer offsets as unsigned and a tensor of up to 2^32
    // elements reaches past 2^31 bytes. A negative `elems`, or one past the buffer's end, becomes a
    // large offset past the buffer, for which the load returns zero.
    auto byte_off = [](int elems) { return static_cast<uint32_t>(elems) * elem_bytes; };

    // A granule from global element `off`: a DTL copy to the wave's slots, or tf32's two loads
    // into registers, which the buffer range check nulls per element past its end.
    //
    // With PAD only the elements [lo, hi) lie in X. tf32 loads a granule cut by an image edge
    // element by element; 16-bit loads it as zeros, and fix_edges refills it.
    //
    // __device__ keeps the host compile from mangling copy_in: the Microsoft C++ ABI has no
    // encoding for buffer_t.
    auto copy_in =
        [&] __device__<int I>(
            const arch::buffer_t& rsrc, void* wave_slots, int off, int lo = 0, int hi = GRANULE) {
        const bool cut = PAD == PAD_EDGE && (lo != 0 || hi != GRANULE);
        if constexpr(is_tf32)
        {
            if constexpr(PAD == PAD_EDGE)
                if(cut)
                {
                    const int oob = I < cfg.a_rounds() ? a_oob : b_oob;
#pragma unroll
                    for(int e = 0; e < GRANULE; ++e)
                    {
                        uint32_t v;
                        const int at = e >= lo && e < hi ? off + e : oob;
                        arch::buffer_load<4>::load(rsrc, &v, byte_off(at), 0);
                        staged[I][e / 4][e % 4] = v;
                    }
                    return;
                }
            // The range check nulls a load that starts before the tensor whole, so a short row's
            // granule there loads element by element; the elements before the start meet a zeroed
            // B element or a dropped wgrad column. Those take the out-of-range offset rather than
            // their own, since loads a constant offset apart merge back into the whole load.
            if constexpr(SHORT)
                if(off < 0)
                {
                    const int oob = I < cfg.a_rounds() ? a_oob : b_oob;
#pragma unroll
                    for(int e = 0; e < GRANULE; ++e)
                    {
                        uint32_t v;
                        const int at = off + e >= 0 ? off + e : oob;
                        arch::buffer_load<4>::load(rsrc, &v, byte_off(at), 0);
                        staged[I][e / 4][e % 4] = v;
                    }
                    return;
                }
            arch::buffer_load<16>::load(rsrc, &staged[I][0], byte_off(off), 0);
            arch::buffer_load<16>::load(rsrc, &staged[I][1], byte_off(off) + 4 * elem_bytes, 0);
        }
        else
            dtl::load(
                rsrc, wave_slots, byte_off(cut ? (I < cfg.a_rounds() ? a_oob : b_oob) : off), 0);
    };

    // Whether a dY granule starting at channel c can go straight to LDS: it has to end inside
    // its row, and an odd k leaves rows off the four-byte alignment the copy needs.
    auto dy_whole = [&](int c) { return pars.k % 2 == 0 && c + GRANULE <= pars.k; };

    // Stage a dY granule through registers, zero past k or on a row past the problem (row < 0).
    auto stage_dy = [&](dtype* dst, const dtype* dy, int row, int c) {
        vec_t value{};
        if(row >= 0)
            for(int e = 0; e < GRANULE; ++e)
                value[e] = c + e < pars.k ? dy[row + c + e] : dtype(0);
        *reinterpret_cast<vec_t*>(dst) = value;
    };

    // One staged piece, global straight to LDS. Fprop's A permutes on the way in: element k
    // of row m is at x[n_i][p_i*sh + r][q_i*sw + s][ch] for r = k / (kw*c).
    //
    // TAIL is a mask of the staging forms a walk needs. W_TAIL names dgrad's last filter tile,
    // which reaches past W: see the staging below. DY_TAIL is NARROW_K on the dY side, where a
    // granule would read into the next row -- or, on the last row, lose the four-byte unit
    // holding its last live element -- so it stages through registers instead.
    auto fetch_one = [&]<int BUF, int I, int TAIL>(int k0) {
        constexpr bool is_a = I < cfg.a_rounds();
        constexpr int i     = is_a ? I : I - cfg.a_rounds();

        if constexpr(is_wgrad)
        {
            // Both tiles sit reduction-major, as the transposed read wants them: A is the patch
            // gather of X along the filter axis, B is dY along the output channels. Each keeps a
            // granule inside one tensor row, so both stay plain DTL copies; the slot's rotation
            // moves the global address, as dgrad's B side does.
            constexpr int width   = is_a ? cfg.m_tile() : cfg.n_tile();
            using TT              = detail::TransposeTile<width>;
            constexpr int per_row = width / GRANULE;
            const int slot        = tid + i * cfg.threads();
            const int r_local     = slot / per_row;
            const int m           = kbase + k0 + r_local;
            const int slot0       = __builtin_amdgcn_readfirstlane(wave_slot0 + i * cfg.threads());

            if constexpr(is_a)
            {
                int a_off = a_oob;
                detail::Span in{0, GRANULE};
                if constexpr(PAD == PAD_WHOLE)
                {
                    if(m < pars.rows && a_origin[i] != NO_COL)
                    {
                        detail::Corner at;
                        const int origin = detail::row_origin_magic<true>(pars, m, img0, &at);
                        if(detail::in_image(pars, at, a_at[i].y, a_at[i].xc))
                            a_off = origin + a_origin[i];
                    }
                }
                else if constexpr(PAD == PAD_EDGE)
                {
                    if(m < pars.rows && a_origin[i] != NO_COL)
                    {
                        detail::Corner at;
                        const int origin = detail::row_origin_magic<true>(pars, m, img0, &at);
                        in               = detail::in_image_span(pars, at, a_at[i].y, a_at[i].xc);
                        if(in.lo < in.hi)
                            a_off = origin + a_origin[i];
                        else
                            in = {0, GRANULE};
                    }
                }
                else
                {
                    a_off = m < pars.rows && a_origin[i] != NO_COL
                                ? detail::row_origin_magic(pars, m, img0) + a_origin[i]
                                : a_oob;
                }
                copy_in.template operator()<I>(a_rsrc,
                                               &a_buf.template operator()<BUF>()[slot0 * GRANULE],
                                               a_off,
                                               in.lo,
                                               in.hi);
            }
            else
            {
                // A tf32 granule past k reads the next row's channels, which land in the
                // accumulator rows the epilogue drops: an element is its own four-byte unit, so
                // nothing live is lost and no form of its own is needed.
                const int kk = n0 + TT::group_at(r_local, (slot % per_row) * 2) * 4;
                if(is_tf32 || !(TAIL & DY_TAIL) || dy_whole(kk))
                {
                    const int b_off =
                        m < pars.rows && kk < pars.k ? (m - kbase) * pars.k + kk : b_oob;
                    copy_in.template operator()<I>(
                        b_rsrc, &b_buf.template operator()<BUF>()[slot0 * GRANULE], b_off);
                }
                else if constexpr(!is_tf32)
                {
                    // The tile is channel-contiguous, so this is a plain write, not a transpose.
                    stage_dy(&b_buf.template operator()<BUF>()[slot * GRANULE],
                             wei,
                             m < pars.rows ? (m - kbase) * pars.k : -1,
                             kk);
                }
            }
        }
        else if constexpr(is_dgrad && !is_a)
        {
            // W is staged in its own layout -- reduction-major, filter axis contiguous -- so this
            // side is a plain DTL copy and ds_read_b64_tr_b16 does the transpose on the way out.
            // A slot's rotation is what the read expects to find there, so it moves the global
            // address exactly as the A side's swizzle does.
            using TB              = detail::TransposeB<cfg>;
            constexpr int per_row = cfg.n_tile() / GRANULE;
            const int slot        = tid + i * cfg.threads();
            const int n_local     = slot / per_row;
            const int group       = TB::group_at(n_local, (slot % per_row) * 2);
            const int n           = k0 + n_local;
            const int j0          = n0 + group * 4;
            lds_t* b              = b_buf.template operator()<BUF>();

            // tf32 never takes the tail form: its range check nulls per element, so a load
            // running past W loses nothing live.
            static_assert(!(is_tf32 && (TAIL & W_TAIL)), "tf32 stages W's last tile as any other");
            if constexpr(!(TAIL & W_TAIL))
            {
                // Columns past the filter read the next row and land in accumulator entries the
                // epilogue drops; only the rounded-up reduction has to null, and so it does.
                const int slot0  = __builtin_amdgcn_readfirstlane(wave_slot0 + i * cfg.threads());
                const int b_step = n < pars.k ? n * pars.kgemm + j0 : b_oob;
                copy_in.template operator()<I>(b_rsrc, &b[slot0 * GRANULE], b_step);
            }
            else if constexpr(!is_tf32)
            {
                // A partly out-of-range DTL load drops the four-byte unit holding its last live
                // element, which every odd kh*kw*c ends on, so this tile stages through registers.
                // The tile is filter-contiguous, so the write is plain and wide, not a transpose.
                //
                // Running past the filter is not what forces that: those columns reach the next row
                // of W and land in accumulator entries the epilogue drops. Only running past W
                // itself has to go element-wise, which is the last reduction row and no other.
                const int base = n * pars.kgemm + j0;
                vec_t value{};
                if(n < pars.k && base + GRANULE <= b_elems)
                    value = *reinterpret_cast<const vec_t*>(&wei[base]);
                else if(n < pars.k)
                    for(int e = 0; e < GRANULE; ++e)
                        value[e] = base + e < b_elems ? wei[base + e] : dtype(0);
                *reinterpret_cast<vec_t*>(&b[slot * GRANULE]) = value;
            }
        }
        else
        {
            const int row   = stage_row0 + i * rows_per_pass;
            const int g     = detail::granule_for_slot<cfg>(row, stage_slot_g);
            const int slot0 = __builtin_amdgcn_readfirstlane(wave_slot0 + i * cfg.threads());
            const int k     = k0 + g * GRANULE;

            if constexpr(is_dgrad)
            {
                // dY is row-major over the reduction, so this side is a plain copy; the
                // chunks the reduction was rounded up to null through the descriptor. tf32
                // copies a granule past k whole and zeroes its tail at the split.
                if(is_tf32 || !(TAIL & DY_TAIL) || dy_whole(k))
                {
                    const int a_step = k < pars.k ? k : a_oob;
                    copy_in.template operator()<I>(
                        a_rsrc,
                        &a_buf.template operator()<BUF>()[slot0 * GRANULE],
                        a_origin[i] + a_step);
                }
                else if constexpr(!is_tf32)
                {
                    stage_dy(&a_buf.template operator()<BUF>()[(tid + i * cfg.threads()) * GRANULE],
                             in,
                             a_origin[i] != a_oob ? a_origin[i] : -1,
                             k);
                }
            }
            else
            {
                const int r = k / pars.kpad_row;
                // Past the last filter row the granule is pure padding, and an out-of-range
                // DTL load is what zeroes it.
                const bool live = !cfg.row_pad || r < pars.kh;
                int rest        = k - r * pars.kpad_row;
                // A row's last granule ends on its last real element rather than starting on
                // a granule boundary, so the final patch never runs off the tensor -- where a
                // partly out-of-range load drops an odd trailing element. The repeat that
                // creates is what zero_b_pad takes back out of B.
                if constexpr(cfg.row_pad)
                    rest = rest < pars.patch_row - GRANULE ? rest : pars.patch_row - GRANULE;
                if constexpr(is_a)
                {
                    // A padded origin can be negative, so a padding granule takes a_oob whole.
                    int a_off;
                    detail::Span in{0, GRANULE};
                    if constexpr(PAD == PAD_WHOLE)
                        a_off = live && detail::in_image(pars, a_at[i], r, rest)
                                    ? a_origin[i] + r * pars.w * pars.c + rest
                                    : a_oob;
                    else if constexpr(PAD == PAD_EDGE)
                    {
                        if(live && a_origin[i] != a_oob)
                            in = detail::in_image_span(pars, a_at[i], r, rest);
                        a_off = in.lo < in.hi && a_origin[i] != a_oob && live
                                    ? a_origin[i] + r * pars.w * pars.c + rest
                                    : a_oob;
                        if(a_off == a_oob)
                            in = {0, GRANULE};
                    }
                    else
                        a_off = a_origin[i] + (live ? r * pars.w * pars.c + rest : a_oob);
                    copy_in.template operator()<I>(
                        a_rsrc,
                        &a_buf.template operator()<BUF>()[slot0 * GRANULE],
                        a_off,
                        in.lo,
                        in.hi);
                }
                else
                {
                    // B needs no permutation: KRSC is row-major over exactly this K order.
                    const int b_step = live ? r * pars.patch_row + rest : b_oob;
                    copy_in.template operator()<I>(
                        b_rsrc,
                        &b_buf.template operator()<BUF>()[slot0 * GRANULE],
                        b_origin[i] + b_step);
                }
            }
        }
    };

    // tf32's second half: a granule's eight fp32 split into the bf16 pair, each half stored to
    // its plane at the slot a DTL copy would have filled, so every layout and read above serves
    // the planes unchanged. What the DTL forms fix in LDS is fixed here instead, in registers: a
    // dY granule past k zeroes its tail, and a pulled-back W granule the repeat zero_b_pad would
    // take out.
    auto split_one = [&]<int BUF, int I, int TAIL>(int k0) {
        constexpr bool is_a = I < cfg.a_rounds();
        constexpr int i     = is_a ? I : I - cfg.a_rounds();
        fp32x8_t v          = __builtin_shufflevector(__builtin_bit_cast(fp32x4_t, staged[I][0]),
                                             __builtin_bit_cast(fp32x4_t, staged[I][1]),
                                             0,
                                             1,
                                             2,
                                             3,
                                             4,
                                             5,
                                             6,
                                             7);
        if constexpr(is_dgrad && is_a && (TAIL & DY_TAIL))
        {
            const int row = stage_row0 + i * rows_per_pass;
            const int k   = k0 + detail::granule_for_slot<cfg>(row, stage_slot_g) * GRANULE;
#pragma unroll
            for(int e = 0; e < GRANULE; ++e)
                v[e] = k + e < pars.k ? v[e] : 0.f;
        }
        if constexpr(!is_dgrad && !is_wgrad && !is_a && cfg.row_pad)
        {
            const int k   = k0 + stage_g * GRANULE;
            const int r   = k / pars.kpad_row;
            const int raw = k - r * pars.kpad_row;
            const int dup = r < pars.kh ? raw - std::min(raw, pars.patch_row - GRANULE) : 0;
#pragma unroll
            for(int e = 0; e < GRANULE; ++e)
                v[e] = e < dup ? 0.f : v[e];
        }
        const auto pair = fp32xN_to_bf16_pair<GRANULE>(v);
        lds_t* tile = is_a ? a_buf.template operator()<BUF>() : b_buf.template operator()<BUF>();
        constexpr int PLANE                             = is_a ? A_TILE : B_TILE;
        const int at                                    = (tid + i * cfg.threads()) * GRANULE;
        *reinterpret_cast<bf16x8_t*>(&tile[at])         = pair.big;
        *reinterpret_cast<bf16x8_t*>(&tile[PLANE + at]) = pair.small;
    };

    // One MFMA K step over a named buffer. Templated on the parity so the LDS objects it
    // reads are the ones the waitcnt pass can tell apart from the fetch in flight.
    auto compute_step = [&]<int BUF, int STEP, bool ZeroAcc>() {
        // Not const: ds_read_b64_tr_b16 takes a mutable LDS pointer where ds_load_b128 does not.
        lds_t* a_src = a_buf.template operator()<BUF>();
        lds_t* b_src = b_buf.template operator()<BUF>();

        // These functors only say where a (row, col) of the tile lives in LDS; load_tile
        // drives the lane and round mapping off each operand's own layout, and reads tf32's
        // planes, a tile apart, through the same map, each as the bf16 matrix it is.
        rt_filt filt;
        if constexpr(is_dgrad || is_wgrad)
        {
            // row is the lane's filter element, 4-aligned so the group divide is exact; col is
            // the reduction index, which the transposed tile carries as its LDS row.
            using TB = detail::TransposeB<cfg>;
            bunnies::load_tile<arch::ds_read_b64_tr_b16>(
                filt, b_src, [&](int nb, int, int row, int col) {
                return TB::elem(STEP * MFMA_K + col, (wave_n + nb * MFMA_N + row) / 4);
            }, B_TILE);
        }
        else
        {
            bunnies::load_tile<arch::ds_load_b128>(filt, b_src, [&](int nb, int, int row, int col) {
                return detail::lds_offset<cfg>(wave_n + nb * MFMA_N + row,
                                               (STEP * MFMA_K + col) / GRANULE);
            }, B_TILE);
        }

        rt_spat spat;
        if constexpr(is_wgrad)
        {
            // row is the reduction index; col is the lane's filter element, 4-aligned.
            using TA = detail::TransposeTile<cfg.m_tile()>;
            bunnies::load_tile<arch::ds_read_b64_tr_b16>(
                spat, a_src, [&](int, int mb, int row, int col) {
                return TA::elem(STEP * MFMA_K + row, (wave_m + mb * MFMA_M + col) / 4);
            }, A_TILE);
        }
        else
        {
            bunnies::load_tile<arch::ds_load_b128>(spat, a_src, [&](int, int mb, int row, int col) {
                return detail::lds_offset<cfg>(wave_m + mb * MFMA_M + col,
                                               (STEP * MFMA_K + row) / GRANULE);
            }, A_TILE);
        }

        // The three-argument form feeds srcC an inline zero, so the opening step never
        // materialises a zeroed accumulator to live across the prologue. Worth 4.3%.
        if constexpr(ZeroAcc)
            bunnies::mma(acc, filt, spat);
        else
            bunnies::mma(acc, filt, spat, acc);
    };

    // Two stages, and the loop unrolled by that period so a phase's stage index is a
    // constant -- which is what lets the waitcnt pass tell its LDS objects from the fetch.
    constexpr int BUFS = 2;
    constexpr int PAIR = BUFS * cfg.k_chunk;
    // Dgrad rounds its reduction up to a chunk pair the way a padding config does, so every
    // output-channel count is served and the tail stages zeros.
    const int kwalk = [&] {
        if constexpr(is_wgrad)
            return pars.split_rows;
        else if constexpr(is_dgrad)
            return (pars.k + PAIR - 1) / PAIR * PAIR;
        else if constexpr(cfg.row_pad)
            return (pars.kh * pars.kpad_row + PAIR - 1) / PAIR * PAIR;
        else
            return pars.kgemm;
    }();
    const int chunks = kwalk / cfg.k_chunk;

    // The overlap a pulled-back B granule repeats, zeroed so it is not counted twice. tf32 zeroes
    // it at the split instead.
    //
    // A thread zeroes only granules it filled, so its own vmcnt is the whole ordering.
    auto zero_b_pad = [&]<int BUF>(int k0) {
        if constexpr(!is_dgrad && !is_wgrad && cfg.row_pad && !is_tf32)
        {
            const int k   = k0 + stage_g * GRANULE;
            const int r   = k / pars.kpad_row;
            const int raw = k - r * pars.kpad_row;
            const int dup = raw - (raw < pars.patch_row - GRANULE ? raw : pars.patch_row - GRANULE);
            if(r < pars.kh && dup > 0)
            {
                dtype* b = b_buf.template operator()<BUF>();
#pragma unroll
                for(int i = 0; i < cfg.b_rounds(); ++i)
                {
                    const int base = (tid + i * cfg.threads()) * GRANULE;
                    for(int e = 0; e < dup; ++e)
                        b[base + e] = dtype(0);
                }
            }
        }
    };

    // Refill from registers a SHORT_ROW granule the descriptor nulled for starting before its
    // tensor. Like zero_b_pad, a thread touches only slots it filled, so its vmcnt orders it.
    auto fix_short_rows = [&]<int BUF>(int k0) {
        // `first` is the index of src[0] in its tensor: elements before the tensor read zero,
        // and meet a zeroed B element or a dropped wgrad column.
        auto refill = [&](dtype* dst, const dtype* src, int64_t first, int off) {
            vec_t value{};
            for(int e = 0; e < GRANULE; ++e)
                value[e] = first + off + e >= 0 ? src[off + e] : dtype(0);
            *reinterpret_cast<vec_t*>(dst) = value;
        };
        dtype* a = a_buf.template operator()<BUF>();
        // With PAD, fix_edges refills A: an element before X is padding there, not a neighbour.
        if constexpr(is_wgrad)
        {
            if constexpr(PAD)
                return;
            constexpr int per_row = cfg.m_tile() / GRANULE;
#pragma unroll
            for(int i = 0; i < cfg.a_rounds(); ++i)
            {
                const int slot = tid + i * cfg.threads();
                const int m    = kbase + k0 + slot / per_row;
                if(m < pars.rows && a_origin[i] != NO_COL)
                {
                    const int off = detail::row_origin_magic(pars, m, img0) + a_origin[i];
                    if(off < 0)
                        refill(&a[slot * GRANULE], in, x_base, off);
                }
            }
        }
        else if constexpr(!is_dgrad)
        {
            const int k = k0 + stage_g * GRANULE;
            const int r = k / pars.kpad_row;
            if(r < pars.kh)
            {
                const int rest = pars.patch_row - GRANULE;
                dtype* b       = b_buf.template operator()<BUF>();
#pragma unroll
                for(int i = 0; i < cfg.a_rounds() && !PAD; ++i)
                {
                    // A row past the problem never reaches Y, and its sentinel is no address.
                    const int off = a_origin[i] + r * pars.w * pars.c + rest;
                    if(a_origin[i] != a_oob && off < 0)
                        refill(&a[(tid + i * cfg.threads()) * GRANULE], in, x_base, off);
                }
#pragma unroll
                for(int i = 0; i < cfg.b_rounds(); ++i)
                {
                    const int off = b_origin[i] + r * pars.patch_row + rest;
                    if(b_origin[i] != b_oob && off < 0)
                        refill(&b[(tid + i * cfg.threads()) * GRANULE], wei, 0, off);
                }
            }
        }
    };

    // Refill from registers each 16-bit A granule an image edge cuts, which copy_in loaded as
    // zeros. Like fix_short_rows, a thread touches only slots it filled.
    auto fix_edges = [&]<int BUF>(int k0) {
        auto refill = [&](dtype* dst, int off, detail::Span sp) {
            if(sp.lo < sp.hi && (sp.lo != 0 || sp.hi != GRANULE))
            {
                vec_t value{};
                for(int e = sp.lo; e < sp.hi; ++e)
                    value[e] = in[off + e];
                *reinterpret_cast<vec_t*>(dst) = value;
            }
        };
        dtype* a = a_buf.template operator()<BUF>();
        if constexpr(is_wgrad)
        {
            constexpr int per_row = cfg.m_tile() / GRANULE;
#pragma unroll
            for(int i = 0; i < cfg.a_rounds(); ++i)
            {
                const int slot = tid + i * cfg.threads();
                const int m    = kbase + k0 + slot / per_row;
                if(m < pars.rows && a_origin[i] != NO_COL)
                {
                    detail::Corner at;
                    const int origin = detail::row_origin_magic<true>(pars, m, img0, &at);
                    refill(&a[slot * GRANULE],
                           origin + a_origin[i],
                           detail::in_image_span(pars, at, a_at[i].y, a_at[i].xc));
                }
            }
        }
        else if constexpr(!is_dgrad)
        {
            const int k = k0 + stage_g * GRANULE;
            const int r = k / pars.kpad_row;
            if(r < pars.kh)
            {
                int rest = k - r * pars.kpad_row;
                if constexpr(cfg.row_pad)
                    rest = std::min(rest, pars.patch_row - GRANULE);
#pragma unroll
                for(int i = 0; i < cfg.a_rounds(); ++i)
                    if(a_origin[i] != a_oob)
                        refill(&a[(tid + i * cfg.threads()) * GRANULE],
                               a_origin[i] + r * pars.w * pars.c + rest,
                               detail::in_image_span(pars, a_at[i], r, rest));
            }
        }
    };

    // One phase: retire this stage's chunk, refill the stage its predecessor freed, compute.
    // The barrier is what makes the last wave's read of that stage happen-before the refill.
    //
    // tf32 refills in two halves around the compute: its loads go out with the refill, as a DTL
    // copy would, and their split lands after the compute has issued, when the loads have had the
    // whole of it to arrive. The next phase's barrier publishes the stores.
    auto phase = [&]<int J, bool Refill, bool ZeroAcc, int TAIL>(int base) {
        if constexpr(!is_tf32)
            wait_vmcnt_all();
        if constexpr(!is_tf32 && (TAIL & SHORT_ROW))
            fix_short_rows.template operator()<J>((base + J) * cfg.k_chunk);
        if constexpr(!is_tf32 && PAD == PAD_EDGE)
            fix_edges.template operator()<J>((base + J) * cfg.k_chunk);
        zero_b_pad.template operator()<J>((base + J) * cfg.k_chunk);
        __syncthreads();

        // The refill is written across the K steps but the scheduler is left to place it:
        // every interleave forced on it, sched_group_barrier included, measured worse.
        constexpr int LOADS = cfg.a_rounds() + cfg.b_rounds();
        constexpr int STEPS = cfg.k_steps();
        const int k0_next   = (base + J + BUFS - 1) * cfg.k_chunk;

        if constexpr(Refill)
            static_for<LOADS>([&]<int I>() {
                fetch_one.template operator()<(J + BUFS - 1) % BUFS, I, TAIL>(k0_next);
            });
        __builtin_amdgcn_sched_barrier(0);
        static_for<STEPS>(
            [&]<int S>() { compute_step.template operator()<J, S, ZeroAcc && S == 0>(); });
        if constexpr(PLANES > 1 && Refill)
        {
            __builtin_amdgcn_sched_barrier(0);
            static_for<LOADS>([&]<int I>() {
                split_one.template operator()<(J + BUFS - 1) % BUFS, I, TAIL>(k0_next);
            });
        }
    };

    // The whole K walk, with the staging form fixed.
    //
    // TAIL is block-uniform, so it could be a branch inside the staging -- but then the path not
    // taken still holds registers, and the widest tile spilled 32 of them for it. Named here, each
    // form allocates on its own. The shared tiles stay declared once, so the two do not double the
    // LDS the way two instantiations of this function would.
    auto walk = [&]<int TAIL>() {
        // Prime BUFS-1 stages so a phase always has BUFS-2 chunks still in flight under it.
        static_for<BUFS - 1>([&]<int J>() {
            static_for<cfg.a_rounds() + cfg.b_rounds()>(
                [&]<int I>() { fetch_one.template operator()<J, I, TAIL>(J * cfg.k_chunk); });
            if constexpr(PLANES > 1)
                static_for<cfg.a_rounds() + cfg.b_rounds()>(
                    [&]<int I>() { split_one.template operator()<J, I, TAIL>(J * cfg.k_chunk); });
        });

        // The opening pair is peeled to name the zeroing form and the last to drop the refill;
        // a runtime branch there would split the block the fetch and compute overlap in.
        static_for<BUFS>([&]<int J>() { phase.template operator()<J, true, J == 0, TAIL>(0); });

        for(int base = BUFS; base + BUFS < chunks; base += BUFS)
            static_for<BUFS>(
                [&]<int J>() { phase.template operator()<J, true, false, TAIL>(base); });

        const int last = chunks - BUFS;
        if(last > 0)
        {
            static_for<BUFS - 1>(
                [&]<int J>() { phase.template operator()<J, true, false, TAIL>(last); });
            phase.template operator()<BUFS - 1, false, false, TAIL>(last);
        }
    };

    // tf32 needs neither of wgrad's dY form nor dgrad's W one: with an element per four-byte
    // unit, a load past either tensor's live range loses nothing, and wgrad's dY tail lands in
    // channels the epilogue drops. Only dgrad's dY tail is a reduction, which must read zero.
    constexpr int DY = NARROW_K && (is_dgrad || (is_wgrad && !is_tf32)) ? DY_TAIL : 0;
    if constexpr(is_dgrad && !is_tf32)
    {
        if(n0 + cfg.n_tile() > pars.kgemm)
            walk.template operator()<W_TAIL | DY>();
        else
            walk.template operator()<DY>();
    }
    else
    {
        walk.template operator()<(SHORT ? SHORT_ROW : 0) | DY>();
    }

    // Wgrad adds its split into dW, which the launch zeroed. The accumulator's columns are the
    // filter axis, so each group of sixteen lanes lands one atomic on sixteen contiguous floats.
    if constexpr(is_wgrad)
    {
        float* const dw = static_cast<float*>(out_raw);
#pragma unroll
        for(int nb = 0; nb < cfg.wave_n16(); ++nb)
#pragma unroll
            for(int mb = 0; mb < cfg.wave_m16(); ++mb)
#pragma unroll
                for(int item = 0; item < mat_acc::num_items; ++item)
                {
                    const auto coord = mat_acc::map({lane, item});
                    const int kk     = n0 + wave_n + nb * MFMA_N + coord[0];
                    const int col    = m0 + wave_m + mb * MFMA_M + coord[1];
                    const int r      = col / pars.kpad_row;
                    const int s      = col - r * pars.kpad_row;
                    // A pulled-back granule holds its row's last eight elements, so its column
                    // e is element start + e, and the ones the previous granule has are skipped.
                    const int g0    = s - s % GRANULE;
                    const int start = cfg.row_pad ? std::min(g0, pars.patch_row - GRANULE) : g0;
                    const int elem  = start + s % GRANULE;
                    if(kk < pars.k && r < pars.kh && elem >= g0 && elem < pars.patch_row)
                        unsafeAtomicAdd(&dw[kk * pars.kgemm + r * pars.patch_row + elem],
                                        acc.block(nb, mb).data[item]);
                }
        return;
    }

    // The result leaves through LDS: a lane holds four channels of one row, too narrow to
    // store well, and re-reading the tile in output order widens it. The stage is free.
    constexpr int OUT_ROW = cfg.out_row();
    constexpr int DRAINS  = cfg.drains();
    constexpr int MB_PER  = cfg.wave_m16() / DRAINS; // row blocks a wave drains per part
    constexpr int ROWS    = cfg.m_tile() / DRAINS;   // tile rows a part carries
    constexpr int RUN     = 16 / elem_bytes;         // elements in a lane's 16-byte store

    dtype* out_lds;
    if constexpr(cfg.n_tile() > cfg.m_tile())
        out_lds = reinterpret_cast<dtype*>(b_lds0);
    else
        out_lds = reinterpret_cast<dtype*>(a_lds0);

    // Where output (row, col) sits in the stage: a 16-bit row padded off the banks, an fp32 one
    // swizzled; see OutStage.
    auto out_at = [](int r, int c) {
        if constexpr(is_tf32)
            return detail::OutStage<OUT_ROW>::elem(r, c);
        else
            return r * OUT_ROW + c;
    };

    // The 16-bit types narrow before the stage; tf32's result is the fp32 accumulator itself.
    using rt_staged = std::conditional_t<is_tf32, rt_acc, rt_out>;
    rt_out narrowed;
    if constexpr(!is_tf32)
        bunnies::tile_cast(narrowed, acc);
    rt_staged& result = [&]() -> rt_staged& {
        if constexpr(is_tf32)
            return acc;
        else
            return narrowed;
    }();

    const auto out_rsrc =
        arch::make_buffer(out, span(is_dgrad ? pars.input_elems - x_base : r_total - r_base));
    const int wave_mi = bunnies::wave_id() / cfg.waves_n;

    // Dgrad's scatter address separates: patch_offset is a term in the tile row plus a term in
    // the tile column, and each costs a divide by a runtime extent. The store walks both per
    // element, so they are tabulated once here -- m_tile + n_tile entries against the
    // m_tile * n_tile the drains would otherwise divide for.
    //
    // PAD adds each row's patch corner and each column's filter row and row element, which the
    // store tests against X.
    //
    // Column entry ci sits at ci + ci / 32: the whole-run store reads entries 32 apart in one
    // cycle, which would put all of them on one bank.
    constexpr int COLS  = cfg.n_tile() + cfg.n_tile() / 32;
    auto col_at         = [](int ci) { return ci + ci / 32; };
    constexpr int TABLE = is_dgrad ? (PAD ? 3 : 1) * (cfg.m_tile() + COLS) : 1;
    __shared__ int scatter_base[TABLE];
    int* const row_base = scatter_base;
    int* const col_base = scatter_base + (is_dgrad ? cfg.m_tile() : 0);
    int* const row_y    = scatter_base + (PAD ? cfg.m_tile() + COLS : 0);
    int* const row_xc   = row_y + (PAD ? cfg.m_tile() : 0);
    int* const col_r    = row_xc + (PAD ? cfg.m_tile() : 0);
    int* const col_s    = col_r + (PAD ? COLS : 0);
    // Whether dX element (tile row mi, column entry ci) lies inside X.
    auto scatter_in_image = [&](int mi, int ci) {
        if constexpr(PAD)
            return detail::in_image(
                pars, {row_y[mi], row_xc[mi]}, col_r[col_at(ci)], col_s[col_at(ci)]);
        else
            return true;
    };

    // A lane's run stays inside one row of dX, and wholly inside or outside X, only when the
    // filter row, the stride, the padding and the image row are whole runs.
    const bool runs_whole =
        pars.patch_row % RUN == 0 &&
        (!PAD || ((pars.sw * pars.c) % RUN == 0 && (pars.pad_w * pars.c) % RUN == 0 &&
                  (pars.w * pars.c) % RUN == 0));

    if constexpr(is_dgrad)
    {
        // The walk's last phase still had this stage live.
        __syncthreads();
        const int gap = (pars.w - pars.kw) * pars.c;
        for(int i = tid; i < cfg.m_tile(); i += cfg.threads())
        {
            if constexpr(PAD)
            {
                detail::Corner at{};
                row_base[i] = detail::row_origin<true>(pars, m0 + i, 0, img0, &at);
                row_y[i]    = at.y;
                row_xc[i]   = at.xc;
            }
            else
                row_base[i] = detail::row_origin(pars, m0 + i, 0, img0);
        }
        // tf32's whole runs read one column entry a lane run, so only runs are tabulated and they
        // are read densely: an entry a run apart would put a phase's 32 lanes on 32 / RUN banks.
        // 16-bit keeps an entry a column: its dense read would add scratch to M256xN256, already
        // at 256 VGPRs, and run slower.
        const bool dense  = is_tf32 && runs_whole;
        const int entries = dense ? cfg.n_tile() / RUN : cfg.n_tile();
        for(int i = tid; i < entries; i += cfg.threads())
        {
            const int j         = n0 + (dense ? i * RUN : i);
            const int r         = j / pars.patch_row;
            col_base[col_at(i)] = r * gap + j;
            if constexpr(PAD)
            {
                col_r[col_at(i)] = r;
                col_s[col_at(i)] = j - r * pars.patch_row;
            }
        }
        // The drain loop opens on a barrier, which is what publishes these.
    }

    static_for<DRAINS>([&]<int D>() {
        __syncthreads();

        // A part takes MB_PER row blocks from every wave, so its waves are strided in the
        // tile and packed in LDS; the store below undoes that.
        using store_inst = std::conditional_t<is_tf32, arch::ds_store_b128, arch::ds_store_b64>;
        auto part        = result.template sub<cfg.wave_n16(), MB_PER>(0, D * MB_PER);
        bunnies::store_tile<store_inst>(part, out_lds, [&](int nb, int mb, int chan, int row) {
            const int lds_row = (wave_mi * MB_PER + mb) * MFMA_M + row;
            return out_at(lds_row, wave_n + nb * MFMA_N + chan);
        });

        __syncthreads();

        if constexpr(is_dgrad)
        {
            if(runs_whole)
            {
                bunnies::buffer_store_from_lds<arch,
                                               {.rows           = ROWS,
                                                .cols           = cfg.n_tile(),
                                                .bytes_per_lane = 16,
                                                .num_waves      = cfg.waves()}>(
                    bunnies::wave_id(), out_rsrc, [&](int r, int c) -> std::array<int, 2> {
                    const int wv  = r / (MB_PER * MFMA_M);
                    const int rem = r % (MB_PER * MFMA_M);
                    const int mi  = wv * cfg.wave_m16() * MFMA_M + D * MB_PER * MFMA_M + rem;
                    const int ci  = is_tf32 ? c / RUN : c;
                    const int voffset =
                        (m0 + mi < pars.rows && n0 + c + RUN <= pars.kgemm &&
                         scatter_in_image(mi, ci))
                            ? static_cast<int>((row_base[mi] + col_base[col_at(ci)]) *
                                               sizeof(dtype))
                            : -1;
                    return {voffset, 0};
                }, out_lds, out_at);
            }
            else
            {
                for(int idx = tid; idx < ROWS * cfg.n_tile(); idx += cfg.threads())
                {
                    const int r   = idx / cfg.n_tile();
                    const int c   = idx % cfg.n_tile();
                    const int wv  = r / (MB_PER * MFMA_M);
                    const int rem = r % (MB_PER * MFMA_M);
                    const int mi  = wv * cfg.wave_m16() * MFMA_M + D * MB_PER * MFMA_M + rem;
                    if(m0 + mi < pars.rows && n0 + c < pars.kgemm && scatter_in_image(mi, c))
                        out[row_base[mi] + col_base[col_at(c)]] = out_lds[out_at(r, c)];
                }
            }
        }
        else if constexpr(NARROW_K)
        {
            // A whole run would cross into the next row of Y, so this goes element-wise.
            for(int idx = tid; idx < ROWS * cfg.n_tile(); idx += cfg.threads())
            {
                const int r   = idx / cfg.n_tile();
                const int c   = idx % cfg.n_tile();
                const int wv  = r / (MB_PER * MFMA_M);
                const int rem = r % (MB_PER * MFMA_M);
                const int m   = m0 + wv * cfg.wave_m16() * MFMA_M + D * MB_PER * MFMA_M + rem;
                if(m < pars.rows && n0 + c < pars.k)
                    out[(m - m0) * pars.k + n0 + c] = out_lds[out_at(r, c)];
            }
        }
        else
        {
            bunnies::buffer_store_from_lds<arch,
                                           {.rows           = ROWS,
                                            .cols           = cfg.n_tile(),
                                            .bytes_per_lane = 16,
                                            .num_waves      = cfg.waves()}>(
                bunnies::wave_id(), out_rsrc, [&](int r, int c) -> std::array<int, 2> {
                const int wv  = r / (MB_PER * MFMA_M);
                const int rem = r % (MB_PER * MFMA_M);
                const int m   = m0 + wv * cfg.wave_m16() * MFMA_M + D * MB_PER * MFMA_M + rem;
                const int n   = n0 + c;
                // buffer addressing nulls the row past the problem; the column cannot straddle
                // because both tile origins, k and the lane run are multiples of the run.
                const int voffset = (m < pars.rows && n < pars.k)
                                        ? static_cast<int>(((m - m0) * pars.k + n) * sizeof(dtype))
                                        : -1;
                return {voffset, 0};
            }, out_lds, out_at);
        }
    });
}

// One entry point per direction: fprop reads (X, W) into Y, dgrad reads (dY, W) into dX, and
// wgrad reads (X, dY) into the fp32 dW.
//
// The registry compiles this header for every target it serves, so gate on the builtins:
// that leaves a well-formed empty kernel off gfx950 rather than a build error.
template <Config cfg, DataType DT, Direction DIR, bool NARROW_K, bool SHORT, int PAD>
__global__
__launch_bounds__(cfg.threads()) void patch_embed_cdna4(LayerPars pars,
                                                        const ToType<DT>* __restrict__ in,
                                                        const ToType<DT>* __restrict__ w,
                                                        void* __restrict__ out)
{
    // A tile the transposed read cannot be laid out on serves fprop alone, and is_valid_config
    // never pairs it with a direction that reads transposed.
    constexpr bool served = DIR == Direction::Fprop   ? true
                            : DIR == Direction::Dgrad ? cfg.serves_dgrad()
                                                      : cfg.serves_wgrad();
    if constexpr(served)
    {
        patch_embed_impl<cfg, DT, DIR, NARROW_K, SHORT, PAD>(pars, in, w, out);
    }
}

// Wgrad's M axis is the filter, not the spatial rows it reduces over.
inline int m_tiles(const Config& cfg, const ConvParams& par)
{
    const int64_t m = par.direction == Direction::Wgrad
                          ? wgrad_filter_axis(cfg, par)
                          : static_cast<int64_t>(par.n) * par.p * par.q;
    return static_cast<int>((m + cfg.m_tile() - 1) / cfg.m_tile());
}

inline int n_tiles(const Config& cfg, const ConvParams& par)
{
    const int n = par.direction == Direction::Dgrad ? par.kh * par.kw * par.c : par.k;
    return (n + cfg.n_tile() - 1) / cfg.n_tile();
}

// Whether HIP accepts get_launch_params' grid and the kernel's int row indices hold the layer.
//
// The N × P × Q rows, rounded up to whole M tiles (in wgrad, whole splits), must fit an int. HIP
// rejects 2^32 or more work items in x.
inline bool launch_fits(const Config& cfg, const ConvParams& par, int cu_count)
{
    const bool wgrad     = par.direction == Direction::Wgrad;
    const int64_t walked = wgrad ? static_cast<int64_t>(wgrad_splits(cfg, par, cu_count)) *
                                       wgrad_split_rows(cfg, par, cu_count)
                                 : static_cast<int64_t>(m_tiles(cfg, par)) * cfg.m_tile();
    const int64_t blocks_x =
        wgrad ? m_tiles(cfg, par) : static_cast<int64_t>(m_tiles(cfg, par)) * n_tiles(cfg, par);
    return walked <= INT32_MAX && blocks_x * cfg.threads() <= UINT32_MAX;
}

// Whether dgrad's patches leave gaps in dX, which the launch zeroes first.
inline bool dgrad_zeroes_dx(const ConvParams& par)
{
    const bool rows =
        (par.stride_h == par.kh || par.p == 1) && int64_t{par.p} * par.kh - par.pad_h >= par.h;
    const bool cols =
        (par.stride_w == par.kw || par.q == 1) && int64_t{par.q} * par.kw - par.pad_w >= par.w;
    return !rows || !cols;
}

inline LaunchParams get_launch_params(const Config& cfg, const ConvParams& par, int cu_count)
{
    LaunchParams launch;
    const int splits  = par.direction == Direction::Wgrad ? wgrad_splits(cfg, par, cu_count) : 1;
    launch.grid       = par.direction == Direction::Wgrad
                            ? dim3(m_tiles(cfg, par), n_tiles(cfg, par), splits)
                            : dim3(m_tiles(cfg, par) * n_tiles(cfg, par), 1, 1);
    launch.block_size = dim3(cfg.threads(), 1, 1);
    launch.dynamic_shared_bytes = 0;
    return launch;
}

constexpr Config HUGE_TILE = configs[3]; // M(256) × N(256) × K(64)

// The K the loop walks: the real depth, or a padding config's rows rounded to a chunk pair.
inline int walked_k(const Config& cfg, int kh, int patch_row)
{
    const int pad  = 2 * cfg.k_chunk;
    const int axis = cfg.row_pad ? kh * cfg.padded_row(patch_row) : kh * patch_row;
    return cfg.row_pad ? (axis + pad - 1) / pad * pad : axis;
}

// The same for dgrad, whose reduction is the output channels and always rounds to a pair.
inline int walked_k_dgrad(const Config& cfg, const ConvParams& par)
{
    const int pad = 2 * cfg.k_chunk;
    return (par.k + pad - 1) / pad * pad;
}

// The workgroups of a launch and the reduction rows each walks.
struct GemmWalk
{
    int splits;  // wgrad's row splits; 1 otherwise
    int64_t wgs; // M tiles × N tiles × splits
    int kwalk;
};

inline GemmWalk gemm_walk(const Config& cfg, const ConvParams& par, int cu_count)
{
    const bool wgrad = par.direction == Direction::Wgrad;
    const int splits = wgrad ? wgrad_splits(cfg, par, cu_count) : 1;
    return {splits,
            static_cast<int64_t>(m_tiles(cfg, par)) * n_tiles(cfg, par) * splits,
            wgrad                               ? wgrad_split_rows(cfg, par, cu_count)
            : par.direction == Direction::Dgrad ? walked_k_dgrad(cfg, par)
                                                : walked_k(cfg, par.kh, par.kw * par.c)};
}

// Whether an entry can run the problem at all: the K loop deals whole chunks, and a tail
// would need a masked staging pass the kernel does not have.
inline bool chunks_evenly(const Config& cfg, const ConvParams& par)
{
    // A padding config rounds its own axis up to a pair of chunks, so any K suits it.
    if(cfg.row_pad)
        return true;
    const int kgemm = par.kh * par.kw * par.c;
    if(kgemm % cfg.k_chunk != 0)
        return false;
    // The K loop is unrolled by the buffer period, so the chunks have to fill it.
    return (kgemm / cfg.k_chunk) % 2 == 0;
}

// Whether any aligned tile of width `elem_bytes` can chunk this K.
//
// The ladders are per width because their chunks are: tf32 halves the 16-bit ones, so a K
// the 16-bit aligned ladder misses can still pair up on tf32's.
inline bool aligned_ladder_serves(int elem_bytes, const ConvParams& par)
{
    for(const Config& tile : configs)
        if(tile.elem_bytes == elem_bytes && !tile.row_pad && addressing_fits(tile, par) &&
           chunks_evenly(tile, par))
            return true;
    return false;
}

// Sweep hatch: HIPCONV_PE_SWEEP=<index> pins the run to configs[index].
//
// The variable is read on the first call and cached, so a later setenv has no effect.
inline std::optional<int> sweep_pin()
{
    static const std::optional<int> pin = []() -> std::optional<int> {
        if(const char* s = getenv("HIPCONV_PE_SWEEP"))
            return atoi(s);
        return std::nullopt;
    }();
    return pin;
}

// What is_valid_config derives from the layer alone, shared by the configs of one ranking.
class Layer
{
public:
    explicit Layer(const ConvParams& p) : par(p) {}

    // Only fprop asks, and only for a config of the layer's element width.
    bool aligned_ladder_serves()
    {
        if(aligned_ < 0)
            aligned_ = patch_embed::aligned_ladder_serves(
                static_cast<int>(sizeof_data_type(par.input_type)), par);
        return aligned_ != 0;
    }

    const ConvParams& par;

private:
    int aligned_ = -1;
};

// Whether cfg is one of the tiles this problem may be served by.
//
// Admits a whole ladder: the aligned one, or the padded one where no aligned tile can chunk K.
inline bool is_valid_config(Layer& layer, const Config& cfg)
{
    const ConvParams& par = layer.par;
    // A config is compiled for one element width, which alone partitions tf32's from the
    // 16-bit ones.
    if(static_cast<int>(sizeof_data_type(par.input_type)) != cfg.elem_bytes)
        return false;
    const bool dgrad = par.direction == Direction::Dgrad;
    const bool wgrad = par.direction == Direction::Wgrad;
    if(const std::optional<int> idx = sweep_pin())
    {
        // A pin still has to be a tile that can run the problem, or it measures garbage.
        const bool runs = dgrad   ? cfg.serves_dgrad()
                          : wgrad ? cfg.serves_wgrad() && addressing_fits(cfg, par)
                                  : chunks_evenly(cfg, par) && addressing_fits(cfg, par);
        return *idx >= 0 && *idx < num_configs && cfg == configs[*idx] && runs;
    }
    // Wgrad reduces over the rows, which a split pads to a chunk pair, so only the filter axis
    // constrains it: its granules must stay inside one filter row. The two ladders split on that
    // as fprop's do, the padded one taking the rows the granule does not divide.
    // M256xN256 holds one workgroup per CU and never won a wgrad shape against M128xN256.
    if(wgrad)
        return cfg.serves_wgrad() && addressing_fits(cfg, par) && !(cfg == HUGE_TILE) &&
               cfg.row_pad != ((par.kw * par.c) % GRANULE == 0);
    // Dgrad rounds its own reduction up to a chunk pair, so no tile is ruled out by the K axis
    // and the whole table is one ladder. row_pad applies to fprop's staging only,
    // so the two ladders collapse onto the tiles they share.
    if(dgrad)
        return cfg.serves_dgrad();
    if(!chunks_evenly(cfg, par) || !addressing_fits(cfg, par))
        return false;
    // The padding ladder is the family's floor, not a fallback: explicit-GEMM is off in a
    // default build, so a shape neither ladder takes has no kernel at all.
    return cfg.row_pad != layer.aligned_ladder_serves();
}

// The share of the patch matrix inside X; the padding outside is neither read nor written.
inline double x_share(const ConvParams& par)
{
    // Taps of `count` patches `stride` apart, shifted back by `pad`, that land in [0, extent).
    // The patches do not overlap, so below any point lie whole patches and at most one part.
    auto inside = [](int extent, int filter, int stride, int pad, int count) {
        auto below = [&](int64_t x) {
            const int64_t u = x + pad;
            const int64_t whole =
                u < filter ? 0 : std::min<int64_t>((u - filter) / stride + 1, count);
            const int64_t part =
                whole < count ? std::clamp<int64_t>(u - whole * stride, 0, filter) : 0;
            return whole * filter + part;
        };
        return static_cast<double>(below(extent) - below(0)) /
               (static_cast<double>(count) * filter);
    };
    if(par.pad_h == 0 && par.pad_w == 0)
        return 1.0;
    return inside(par.h, par.kh, par.stride_h, par.pad_h, par.p) *
           inside(par.w, par.kw, par.stride_w, par.pad_w, par.q);
}

// The launch cost of launch_impl on `par`: its memsets, its conv kernel and wgrad's rounding.
//
// Each workgroup reads an M tile and an N tile per reduction step of its GEMM tile. Rows past M,
// columns past N and the reduction's padding get an out-of-range buffer offset and read nothing.
// Each N tile therefore reads the whole unpadded M × K operand, and each M tile the N × K one.
//
// `resources` are the conv kernel's compiled registers and LDS.
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              int cu_count,
                              const KernelResources* resources)
{
    const bool wgrad                = par.direction == Direction::Wgrad;
    const bool dgrad                = par.direction == Direction::Dgrad;
    const auto [splits, wgs, kwalk] = gemm_walk(cfg, par, cu_count);
    const double walked             = static_cast<double>(wgs) * kwalk;
    const double flops =
        mfmas_per_product(cfg.is_tf32()) * 2.0 * walked * cfg.m_tile() * cfg.n_tile();

    // The unpadded GEMM extents.
    const double pixels = static_cast<double>(par.n) * par.p * par.q;
    const double patch  = static_cast<double>(par.kh) * par.kw * par.c;
    const double gemm_m = wgrad ? patch : pixels;
    const double gemm_n = dgrad ? patch : par.k;
    const double gemm_k = wgrad ? pixels : dgrad ? par.k : patch;
    const double in_x   = dgrad ? 1.0 : x_share(par);
    const double reads  = static_cast<double>(n_tiles(cfg, par)) * gemm_m * gemm_k * in_x +
                         static_cast<double>(m_tiles(cfg, par)) * gemm_n * gemm_k;

    // The grid has one workgroup per entry of wgs.
    PassCost conv      = conv_pass(get_launch_params(cfg, par, cu_count), resources, cu_count);
    conv.matrix_flops  = flops;
    conv.matrix_cycles = mfma_cycles(flops, MFMA_16X16X32);
    conv.bytes_read    = reads * cfg.elem_bytes;
    if(wgrad)
    {
        conv.atomic_bytes = static_cast<double>(splits) * dw_elems(par) * sizeof(float);
        return fp32_sum_wgrad_cost(par, conv);
    }

    // Dgrad scatters each output pixel's patch.
    conv.bytes_written = pixels * (dgrad ? patch * x_share(par) : par.k) * cfg.elem_bytes;
    LaunchCost cost;
    if(dgrad && dgrad_zeroes_dx(par))
        cost.add({.kind          = "memset",
                  .bytes_written = static_cast<double>(ConvSize(par).input_grad_bytes())});
    cost.add(conv);
    return cost;
}

// Call `go.template operator()<NARROW_K, SHORT, PAD>()` for the variant of the `DIR` kernel that
// `par` needs.
//
// launch_impl and kernel_handles both choose through it, so that the handle is of the kernel that
// launches.
template <Config cfg, Direction DIR, class F>
void dispatch_variant(const ConvParams& par, F&& go)
{
    // A k the granule does not divide narrows fprop's store and dgrad's dY staging; tf32's
    // wgrad has no narrow form, so it is not built twice.
    auto narrow = [&]<bool SHORT, int PAD>() {
        if constexpr(cfg.is_tf32() && DIR == Direction::Wgrad)
            go.template operator()<false, SHORT, PAD>();
        else if(par.k % GRANULE != 0)
            go.template operator()<true, SHORT, PAD>();
        else
            go.template operator()<false, SHORT, PAD>();
    };
    // Padding whose image edges fall on granule boundaries keeps the whole-granule test. A patch
    // corner is at (q_i*stride_w - pad_w)*c, so the stride has to be whole granules as well.
    auto padded = [&]<bool SHORT>() {
        const bool whole = (par.kw * par.c) % GRANULE == 0 &&
                           (par.stride_w * par.c) % GRANULE == 0 &&
                           (par.pad_w * par.c) % GRANULE == 0 && (par.w * par.c) % GRANULE == 0;
        if(par.pad_h == 0 && par.pad_w == 0)
            narrow.template operator()<SHORT, NO_PAD>();
        else if(whole)
            narrow.template operator()<SHORT, PAD_WHOLE>();
        else
            narrow.template operator()<SHORT, PAD_EDGE>();
    };
    // Only a padded fprop or wgrad stages a short row; dgrad's reduction is k.
    if constexpr(cfg.row_pad && DIR != Direction::Dgrad)
        if(par.kw * par.c < GRANULE)
            return padded.template operator()<true>();
    padded.template operator()<false>();
}

// Calls `go.template operator()<DIR>()` for the Direction `par` needs.
//
// launch_impl and kernel_handles both choose through it, so the handle is of the kernel that
// launches.
template <class F>
void dispatch_direction(const ConvParams& par, F&& go)
{
    if(par.direction == Direction::Wgrad)
        go.template operator()<Direction::Wgrad>();
    else if(par.direction == Direction::Dgrad)
        go.template operator()<Direction::Dgrad>();
    else
        go.template operator()<Direction::Fprop>();
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device& dev,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    auto typed_launch = [&]<DataType DT>() {
        using dtype   = ToType<DT>;
        auto dispatch = [&]<Direction DIR>(void* dst) {
            auto go = [&]<bool NARROW_K, bool SHORT, int PAD>() {
                patch_embed_cdna4<cfg, DT, DIR, NARROW_K, SHORT, PAD>
                    <<<lp.grid, lp.block_size, lp.dynamic_shared_bytes, stream>>>(
                        layer_pars(cfg, par, dev.cu_count),
                        static_cast<const dtype*>(in),
                        static_cast<const dtype*>(wei),
                        dst);
            };
            dispatch_variant<cfg, DIR>(par, go);
        };
        dispatch_direction(par, [&]<Direction DIR>() {
            if constexpr(DIR == Direction::Wgrad)
            {
                // `wei` carries dY. Every split adds into an fp32 dW, the workspace when dW is
                // 16-bit.
                run_fp32_sum_wgrad(par, out, workspace, stream, [&](float* sum) {
                    dispatch.template operator()<Direction::Wgrad>(sum);
                });
            }
            else if constexpr(DIR == Direction::Dgrad)
            {
                // The scatter writes only pixels a patch covers; the strips and gaps it skips are
                // zero.
                if(dgrad_zeroes_dx(par))
                    HIP_CHECK(hipMemsetAsync(out, 0, ConvSize(par).input_grad_bytes(), stream));
                dispatch.template operator()<Direction::Dgrad>(out);
            }
            else
                dispatch.template operator()<Direction::Fprop>(out);
        });
    };
    // A config is built for one element width; is_valid_config never pairs it with another.
    if constexpr(cfg.is_tf32())
        typed_launch.template operator()<DataType::tf32>();
    else
        dispatch_half_type(par.input_type, typed_launch);
}

// The kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    auto select = [&]<DataType DT>() {
        dispatch_direction(par, [&]<Direction DIR>() {
            dispatch_variant<cfg, DIR>(par, [&]<bool NARROW_K, bool SHORT, int PAD>() {
                handles.main = kernel_handle(patch_embed_cdna4<cfg, DT, DIR, NARROW_K, SHORT, PAD>);
            });
        });
    };
    if constexpr(cfg.is_tf32())
        select.template operator()<DataType::tf32>();
    else
        dispatch_half_type(par.input_type, select);
    return handles;
}

class PatchEmbed_ConvKernel : public DirectConvKernel
{
public:
    constexpr PatchEmbed_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "patch_embed";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // Does not chain to DirectConvKernel::is_applicable, which rejects any stride but one.
    // A patch embedding is exactly the case where the stride equals the filter; a stride past
    // it only skips pixels, and a 1x1 is the one-pixel patch.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        // The 16-bit types are same-type; tf32 takes tf32 operands and an fp32 result.
        const bool ok_16bit =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.input_type == par.weight_type && par.input_type == par.output_type;
        const bool ok_tf32 = par.input_type == DataType::tf32 &&
                             par.weight_type == DataType::tf32 && par.output_type == DataType::fp32;
        if(!ok_16bit && !ok_tf32)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        // Wgrad sums its splits in fp32; a 16-bit dW takes the sum rounded to the operand type.
        if(par.direction == Direction::Wgrad && par.weight_grad_type != DataType::fp32 &&
           !(ok_16bit && par.weight_grad_type == par.input_type))
            return false;
        if(par.groups != 1)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        // The patch geometry: filters that tile the image without overlap.
        if(par.kh > par.stride_h || par.kw > par.stride_w)
            return false;
        // A padded 1x1 is no patch embedding, and is left to the families timed on it.
        if((par.pad_h != 0 || par.pad_w != 0) && par.kh == 1 && par.kw == 1)
            return false;
        // Offsets are 32-bit, but every descriptor over the batch rebases per workgroup, so what
        // has to fit is one workgroup's range -- the widest M tile, or a wgrad chunk pair -- and W.
        const ConvSize sz(par);
        const size_t w_bytes =
            par.direction == Direction::Wgrad ? sz.weight_grad_bytes() : sz.weight_bytes();
        if(w_bytes > INT32_MAX || static_cast<int64_t>(par.n) * par.p * par.q > INT32_MAX)
            return false;
        return span_rows(par) >= 256;
    }

    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        Layer layer(par);
        return patch_embed::is_valid_config(layer, cfg_) && launch_fits(cfg_, par, dev.cu_count);
    }

    void append_valid_configs(const Device& dev,
                              const ConvParams& par,
                              std::span<ConvKernel* const> candidates,
                              std::vector<ScoredKernel>& valid) const override
    {
        Layer layer(par);
        for(ConvKernel* kernel : candidates)
        {
            const Config& cfg = static_cast<const PatchEmbed_ConvKernel&>(*kernel).cfg_;
            if(patch_embed::is_valid_config(layer, cfg) && launch_fits(cfg, par, dev.cu_count))
                valid.push_back({kernel, PREDICTED_TIME_UNAVAILABLE});
        }
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        return patch_embed::get_launch_params(cfg_, par, dev.cu_count);
    }

    size_t get_workspace_size(const Device& /*dev*/, const ConvParams& par) const override
    {
        return par.direction == Direction::Wgrad ? narrow_dw_workspace(par) : 0;
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return patch_embed::launch_cost(
            cfg_, par, dev.cu_count, resources_of(launched_kernels(dev, par).main));
    }

    // Wgrad with more than one row split adds into dW atomically.
    bool is_deterministic(const Device& dev, const ConvParams& par) const override
    {
        return par.direction != Direction::Wgrad || wgrad_splits(cfg_, par, dev.cu_count) == 1;
    }

    ReductionShape get_reduction_shape(const Device& dev, const ConvParams& par) const override
    {
        // Non-overlapping patches give each dX element par.k products; charging one rounding per
        // product bounds any order.
        if(par.direction == Direction::Dgrad)
            return {.instruction_k = 1, .chain = static_cast<size_t>(par.k), .partials = 0};
        // A split's MFMAs chain into one accumulator, which adds into dW beside every other
        // split's.
        if(par.direction == Direction::Wgrad)
            return {.instruction_k = MFMA_K,
                    .chain =
                        static_cast<size_t>(wgrad_split_rows(cfg_, par, dev.cu_count)) / MFMA_K,
                    .partials = static_cast<size_t>(wgrad_splits(cfg_, par, dev.cu_count))};
        return DirectConvKernel::get_reduction_shape(dev, par);
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::patch_embed
