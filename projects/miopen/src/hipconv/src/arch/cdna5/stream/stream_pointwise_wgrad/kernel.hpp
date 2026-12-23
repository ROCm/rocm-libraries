#pragma once
// CDNA 5 (gfx1250) 1×1 weight gradient on the stream_pointwise design: dW accumulates in
// registers while X and dY stream through a TDM ring in LDS
// (docs/algorithms/stream/stream-pointwise.md); blocks, LDS ring and partials are in
// docs/algorithms/details/stream/stream-pointwise-wgrad.md.

#include "config_matcher.hpp"
#include "config_table.hpp"
#include "conv_kernel.h"
#include "grid_limits.h"
#include "hip_util.h"
#include "hipconv/conv_params.hpp"
#include "launch_cost.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "stream_conv_kernel.h"
#include "types.h"
#include "wmma_flops.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "bunnies.hpp"
#include "bunnies_mi400.hpp"
#include "tdm_desc.h"

#include <algorithm>
#include <cstdint>

namespace hipconv::cdna5::stream_pointwise_wgrad
{

using bunnies::lds_barrier;
using bunnies::TdmDesc;

// The layer's channels and dW blocks.
//
// A group's dW is c_blocks × k_blocks blocks of c_tile × k_tile, and a partial holds each group's
// padded K(k_pad) × C(c_pad). A diagonal config takes c_tile channels of whole groups per block,
// and a partial holds K(16) × C(16) tiles in channel order.
struct Layer
{
    int64_t pixels;
    int num_tiles;
    int c;
    int k;
    int cg;
    int kg;
    int c_blocks;
    int k_blocks;
    int n_blocks;
    int64_t part_stride;
    int c_pad;
    int k_pad;
};

// X tiles split, split + splits, ... of a layer's num_tiles, counted in 64 bits: num_tiles reaches
// INT32_MAX.
__host__ __device__ constexpr int split_tiles(int num_tiles, int split, int splits)
{
    return static_cast<int>((int64_t(num_tiles) - split + splits - 1) / splits);
}
static_assert(split_tiles(INT32_MAX, 0, 256) == 8388608 &&
              split_tiles(INT32_MAX, 255, 256) == 8388607);

// Workgroup (block, split) sums the split's X tiles of its dW block. Wave (wc, wk, wx) holds the
// C(c_wave) × K(k_wave) accumulators of its part of the block over its x_wave pixels of each
// tile, and stores them as partial split × waves_x + wx of the workspace.
//
// dW^T = X^T dY: the A operand is X^T, C(16) × X(32), and the B operand dY, X(32) × K(16). Both
// are stored with the channels contiguous, so both load transposed from LDS.
template <Config cfg, DataType DT>
__global__ __launch_bounds__(cfg.block_size(), 2) void conv2d_stream_pointwise_wgrad_nhwc_cdna5(
    const ::ToType<DT>* __restrict__ x,
    const ::ToType<DT>* __restrict__ dy,
    float* part,
    Layer l)
{
    using ElemT  = ::ToType<DT>;
    namespace bn = bunnies;
    using arch   = bn::arch_mi400;

    constexpr bn::fpfmt fmt = bn::fpfmt_of<DT>;
    using MatA              = arch::matrix<fmt, 16, 32, bn::use::A>;
    using MatB              = arch::matrix<fmt, 32, 16, bn::use::B>;
    using MatAcc            = arch::matrix<bn::fpfmt::e8m23, 16, 16, bn::use::Acc>;

    constexpr int PF = cfg.prefetch_depth;
    constexpr int XP = cfg.x_pitch();
    constexpr int DP = cfg.dy_pitch();
    constexpr int CT = cfg.c_wave() / 16;
    constexpr int KT = cfg.k_wave() / 16;
    constexpr int XS = cfg.x_wave() / 32;
    static_assert(cfg.waves_x() * cfg.waves_c * cfg.waves_k == WAVES, "the waves tile the block");
    static_assert(cfg.c_wave() % 16 == 0 && cfg.k_wave() % 16 == 0, "whole WMMA tiles per wave");
    static_assert(cfg.x_wave() % 32 == 0, "whole X(32) WMMA steps per wave");
    static_assert(PF >= 2, "the ring needs at least double buffering");
    static_assert(cfg.shared_bytes() <= arch::lds_bytes,
                  "the ring and the staged partials fit the LDS");

    const int wave = bn::wave_id();
    const int wx   = wave % cfg.waves_x();
    const int wc   = wave / cfg.waves_x() % cfg.waves_c;
    const int wk   = wave / cfg.waves_x() / cfg.waves_c;

    const int block   = (int)blockIdx.x % l.n_blocks;
    const int split   = (int)blockIdx.x / l.n_blocks;
    const int splits  = (int)gridDim.x / l.n_blocks;
    const int n_tiles = split_tiles(l.num_tiles, split, splits);
    // The block's group, its blocks within the group, its first channel and filter in the layer,
    // and the channels and filters of the block inside the group.
    const int per_group = l.c_blocks * l.k_blocks;
    const int g         = cfg.diag ? 0 : cfg.pack > 1 ? block * cfg.pack : block / per_group;
    const int cb        = cfg.diag ? block : block % per_group % l.c_blocks;
    const int kb        = cfg.diag ? block : block % per_group / l.c_blocks;
    const int c0        = g * l.cg + cb * cfg.c_tile;
    const int k0        = g * l.kg + kb * cfg.k_tile;
    // A packed block holds whole groups.
    const int c_valid =
        cfg.pack > 1 ? cfg.c_tile : std::min(cfg.c_tile, (cfg.diag ? l.c : l.cg) - cb * cfg.c_tile);
    const int k_valid =
        cfg.pack > 1 ? cfg.k_tile : std::min(cfg.k_tile, (cfg.diag ? l.k : l.kg) - kb * cfg.k_tile);

    // Wave 0 loads the X tiles and wave 1 the dY tiles, on the TDM engines of different SIMD pairs.
    const bool x_issuer  = wave == 0;
    const bool dy_issuer = wave == 1;

    extern __shared__ __align__(16) unsigned char smem[];
    auto slot_off = [](int i) -> unsigned { return (unsigned)((i % PF) * cfg.slot_bytes()); };

    // tile_dim0 spans the row pitch and tensor_dim0 stops at the block's last channel, so the
    // TDM zero-fills the pad and the channels past the group's or the layer's.
    TdmDesc tdm;
    if(x_issuer)
        tdm.init((unsigned)sizeof(ElemT), (unsigned)c_valid, (unsigned)XP, (unsigned long long)l.c);
    else if(dy_issuer)
        tdm.init((unsigned)sizeof(ElemT), (unsigned)k_valid, (unsigned)DP, (unsigned long long)l.k);
    // A tile past the tensor loads a zero extent at a legal address, so every slot takes one
    // load and the issuer's count of outstanding loads is static.
    auto issue_load = [&](int i) {
        const int64_t start = ((int64_t)i * splits + split) * cfg.x_tile;
        const int64_t rem   = l.pixels - start;
        const unsigned rows = rem <= 0 ? 0u : (unsigned)std::min<int64_t>(rem, cfg.x_tile);
        tdm.set_dim1(rows, (unsigned)cfg.x_tile);
        const ElemT* src = x_issuer ? x + (rows > 0 ? start * l.c + c0 : 0)
                                    : dy + (rows > 0 ? start * l.k + k0 : 0);
        tdm.load(reinterpret_cast<uintptr_t>(src),
                 slot_off(i) + (x_issuer ? 0u : (unsigned)cfg.x_bytes()));
    };

    const bool issuer = x_issuer || dy_issuer;
    if(issuer)
    {
        for(int i = 0; i < PF - 1 && i < n_tiles; ++i)
            issue_load(i);
    }

    // A packed wave's filters start at its group's.
    const int cw0 = wc * cfg.c_wave();
    const int kw0 = (cfg.pack > 1 ? wc * (cfg.k_tile / cfg.pack) : 0) + wk * cfg.k_wave();
    // A diagonal wave keeps only tile t × t of its K(k_wave) × C(c_wave) block.
    bn::reg_tile<MatAcc, CT, cfg.diag ? 1 : KT> acc{};
    for(int i = 0; i < n_tiles; ++i)
    {
        if(issuer)
            arch::s_wait_tensorcnt_at_most<PF - 2>(n_tiles - 1 - i);
        // Publish slot i % PF, and retire the reads of slot (i - 1) % PF, which load i + PF - 1
        // overwrites.
        lds_barrier();
        if(issuer && i < n_tiles - (PF - 1))
            issue_load(i + PF - 1);

        auto* xs  = reinterpret_cast<ElemT*>(smem + slot_off(i));
        auto* dys = reinterpret_cast<ElemT*>(smem + slot_off(i) + cfg.x_bytes());
#pragma unroll
        for(int s = 0; s < XS; ++s)
        {
            const int px = wx * cfg.x_wave() + s * 32;
            bn::reg_tile<MatA, CT, 1> a;
            bn::load_tile<arch::ds_load_tr16_b128>(a, xs, [&](int mb, int, int row, int col) {
                return (px + col) * XP + cw0 + mb * 16 + row;
            });
            // A diagonal wave's filters are its channels.
            bn::reg_tile<MatB, 1, cfg.diag ? CT : KT> b;
            bn::load_tile<arch::ds_load_tr16_b128>(b, dys, [&](int, int nb, int row, int col) {
                return (px + row) * DP + (cfg.diag ? cw0 : kw0) + nb * 16 + col;
            });
            if constexpr(cfg.diag)
#pragma unroll
                for(int t = 0; t < CT; ++t)
                    arch::template mma<>::wmma(
                        acc.block(t, 0), a.block(t, 0), b.block(0, t), acc.block(t, 0));
            else
                bn::mma(acc, a, b, acc);
        }
    }

    float* const dst = part + (int64_t)(split * cfg.waves_x() + wx) * l.part_stride;
    // Every wave is past its last ring read before any partial overwrites the ring.
    lds_barrier();
    const unsigned stage = (unsigned)(wave * cfg.part_bytes());
    auto* sp             = reinterpret_cast<float*>(smem + stage);
    TdmDesc out;
    float* gdst;
    if constexpr(cfg.diag)
    {
        // Tile t × t of channel window c goes to K(16) × C(16) tile c / 16 of the partial.
        bn::store_tile<arch::ds_store<16>>(acc, sp, [](int mb, int, int row, int col) {
            return (mb * 16 + col) * cfg.part_pitch() + row;
        });
        out.init(4u, 16u, (unsigned)cfg.part_pitch(), 16ull);
        gdst = dst + (int64_t)(c0 + cw0) * 16;
    }
    else
    {
        // Accumulator (c, k) goes to element (k, c) of the group's padded block; a packed wave's
        // group is the block's wc-th.
        const int gw  = cfg.pack > 1 ? g + wc : g;
        const int kin = cfg.pack > 1 ? wk * cfg.k_wave() : kb * cfg.k_tile + kw0;
        const int cin = cfg.pack > 1 ? 0 : cb * cfg.c_tile + cw0;
        bn::store_tile<arch::ds_store<16>>(acc, sp, [&](int mb, int nb, int row, int col) {
            return (nb * 16 + col) * cfg.part_pitch() + mb * 16 + row;
        });
        out.init(
            4u, (unsigned)cfg.c_wave(), (unsigned)cfg.part_pitch(), (unsigned long long)l.c_pad);
        gdst = dst + ((int64_t)gw * l.k_pad + kin) * l.c_pad + cin;
    }
    out.set_dim1((unsigned)cfg.part_rows(), (unsigned)cfg.part_rows());
    out.store<arch::make_cache_flags<arch::scope::WGP, arch::th::NT>()>(
        reinterpret_cast<uintptr_t>(gdst), stage);
    // The workgroup's LDS must outlive the TDM's reads of the stage.
    arch::s_wait_tensorcnt_at_most<0>(0);
}

// A reduce workgroup sums one R_ROWS × R_COLS tile of the partial layout over every partial: each
// TDM load brings the tile of R_BATCH partials into a ring slot, and wave w sums the slot's
// partials w, w + 8, ... for its lane's 4 consecutive elements.
constexpr int R_ROWS   = 4;
constexpr int R_COLS   = 32;
constexpr int R_TILE   = R_ROWS * R_COLS;
constexpr int R_BATCH  = 64;
constexpr int R_PF     = 4;
constexpr int R_WAVES  = 8;
constexpr int R_SLOT   = R_BATCH * R_TILE * 4;
constexpr int R_SHARED = R_PF * R_SLOT + R_WAVES * R_TILE * 4;
static_assert(R_TILE == WAVE_SIZE * 4, "a wave's lanes cover the tile with 4 elements each");

// dW = the sum of the partials, each wave's in order and then the waves', rounded once to dW's
// type. A per-group tile is a rectangle of dW, which one TDM store writes; a diagonal tile is
// not, and its lanes store their own elements.
template <bool Diag, typename DwT>
__global__ __launch_bounds__(R_WAVES* WAVE_SIZE) void stream_pointwise_wgrad_reduce_cdna5(
    DwT* __restrict__ dw,
    const float* __restrict__ part,
    int parts,
    Layer l)
{
    namespace bn = bunnies;
    using arch   = bn::arch_mi400;
    extern __shared__ __align__(16) unsigned char smem[];
    const int lane = bn::lane_id();
    const int wave = bn::wave_id();

    // Tile origin in the partial layout: row r0 of the C(c_pad) rows, column c0; the diagonal
    // layout is rows of R_COLS.
    const int pitch   = Diag ? R_COLS : l.c_pad;
    const int tpr     = pitch / R_COLS;
    const int64_t r0  = (int64_t)blockIdx.x / tpr * R_ROWS;
    const int c0      = (int)(blockIdx.x % tpr) * R_COLS;
    const int batches = (parts + R_BATCH - 1) / R_BATCH;

    TdmDesc tdm;
    const bool issuer = wave == 0;
    if(issuer)
    {
        tdm.init(4u, (unsigned)R_COLS, (unsigned)R_COLS, (unsigned long long)pitch);
        tdm.set_dim1((unsigned)R_ROWS, (unsigned)R_ROWS);
        tdm.set_tile_dim2((unsigned)R_BATCH);
        tdm.set_stride2((unsigned long long)l.part_stride);
    }
    // The TDM loads the partials past the last as zeros, which leave the sums exact.
    auto issue_load = [&](int i) {
        tdm.set_dim2((unsigned)(parts - i * R_BATCH));
        tdm.load(reinterpret_cast<uintptr_t>(part + (int64_t)i * R_BATCH * l.part_stride +
                                             r0 * pitch + c0),
                 (unsigned)((i % R_PF) * R_SLOT));
    };
    if(issuer)
    {
        for(int i = 0; i < R_PF - 1 && i < batches; ++i)
            issue_load(i);
    }

    bn::floatx4 acc{};
    for(int i = 0; i < batches; ++i)
    {
        if(issuer)
            arch::s_wait_tensorcnt_at_most<R_PF - 2>(batches - 1 - i);
        lds_barrier();
        if(issuer && i + R_PF - 1 < batches)
            issue_load(i + R_PF - 1);
        const auto* slot = reinterpret_cast<const bn::floatx4*>(smem + (i % R_PF) * R_SLOT);
#pragma unroll
        for(int p = wave; p < R_BATCH; p += R_WAVES)
            acc += slot[p * WAVE_SIZE + lane];
    }

    auto* sums                    = reinterpret_cast<bn::floatx4*>(smem + R_PF * R_SLOT);
    sums[wave * WAVE_SIZE + lane] = acc;
    lds_barrier();
    if(wave != 0)
        return;
    bn::floatx4 sum = sums[lane];
#pragma unroll
    for(int w = 1; w < R_WAVES; ++w)
        sum += sums[w * WAVE_SIZE + lane];

    // Lane l holds row l / 8, columns 4 (l % 8) to 4 (l % 8) + 3 of the tile.
    const int row = lane / (R_COLS / 4);
    const int col = lane % (R_COLS / 4) * 4;
    if constexpr(Diag)
    {
#pragma unroll
        for(int u = 0; u < 4; ++u)
        {
            // Element (f % 16, c % 16) of the K(16) × C(16) tile c / 16.
            const int64_t q = (r0 + row) * R_COLS + col + u;
            const int64_t f = q / 256 * 16 + q % 256 / 16;
            const int64_t c = q / 256 * 16 + q % 16;
            if(f < l.k && c < l.c && f / l.cg == c / l.cg)
                dw[f * l.cg + c % l.cg] = static_cast<DwT>(sum[u]);
        }
    }
    else
    {
        const int g   = (int)(r0 / l.k_pad);
        const int kk0 = (int)(r0 % l.k_pad);
        if(kk0 >= l.kg || c0 >= l.cg)
            return;
        auto* stage  = reinterpret_cast<DwT*>(smem);
        const auto v = packed_convert<DwT>(sum);
#pragma unroll
        for(int u = 0; u < 4; ++u)
            stage[row * R_COLS + col + u] = v[u];
        TdmDesc out;
        out.init((unsigned)sizeof(DwT),
                 (unsigned)std::min(R_COLS, l.cg - c0),
                 (unsigned)R_COLS,
                 (unsigned long long)l.cg);
        out.set_dim1((unsigned)std::min(R_ROWS, l.kg - kk0), (unsigned)R_ROWS);
        out.store<arch::make_cache_flags<arch::scope::WGP, arch::th::NT>()>(
            reinterpret_cast<uintptr_t>(dw + ((int64_t)g * l.kg + kk0) * l.cg + c0), 0u);
        arch::s_wait_tensorcnt_at_most<0>(0);
    }
}

// Blocks of a group's channels, or in a diagonal config of the layer's.
inline int c_blocks(const Config& cfg, const ConvParams& par)
{
    const int chans = cfg.diag ? par.c : par.channels_per_group();
    return static_cast<int>(divup(int64_t(chans), int64_t(cfg.c_tile)));
}

inline int k_blocks(const Config& cfg, const ConvParams& par)
{
    return cfg.diag
               ? 1
               : static_cast<int>(divup(int64_t(par.filters_per_group()), int64_t(cfg.k_tile)));
}

inline int64_t num_blocks(const Config& cfg, const ConvParams& par)
{
    if(cfg.pack > 1)
        return par.groups / cfg.pack;
    return int64_t(cfg.diag ? 1 : par.groups) * c_blocks(cfg, par) * k_blocks(cfg, par);
}

inline int64_t num_tiles(const Config& cfg, const ConvParams& par)
{
    return divup(int64_t(par.n) * par.h * par.w, int64_t(cfg.x_tile));
}

// Workgroups per dW block: one workgroup per CU in all, each with at least MIN_TILES tiles, so that
// a partial's store stays small against the tiles it sums.
constexpr int64_t MIN_TILES = 8;

inline int64_t splits(const Config& cfg, const ConvParams& par, int cu_count)
{
    const int64_t by_cus = std::max<int64_t>(1, cu_count / num_blocks(cfg, par));
    return std::max<int64_t>(1, std::min(by_cus, divup(num_tiles(cfg, par), MIN_TILES)));
}

inline int64_t part_stride(const Config& cfg, const ConvParams& par)
{
    if(cfg.pack > 1)
        return int64_t(par.k) * par.channels_per_group();
    if(cfg.diag)
        return int64_t(c_blocks(cfg, par)) * cfg.c_tile * 16;
    return int64_t(par.groups) * c_blocks(cfg, par) * cfg.c_tile * k_blocks(cfg, par) * cfg.k_tile;
}

// One reduction workgroup per R_TILE elements of the partial layout: K(k_pad) × C(c_pad) per
// group, or the diagonal tiles in rows of R_COLS.
inline LaunchParams reduce_launch_params(int64_t part_stride)
{
    LaunchParams launch;
    launch.block_size           = dim3(R_WAVES * WAVE_SIZE, 1, 1);
    launch.grid                 = dim3(grid_extent(part_stride / R_TILE));
    launch.cluster_size         = dim3(1, 1, 1);
    launch.dynamic_shared_bytes = R_SHARED;
    return launch;
}

template <Config cfg, typename DwT>
constexpr auto* reduce_kernel()
{
    return &stream_pointwise_wgrad_reduce_cdna5<cfg.diag, DwT>;
}

template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    handles.main =
        par.input_type == DataType::bf16
            ? kernel_handle(&conv2d_stream_pointwise_wgrad_nhwc_cdna5<cfg, DataType::bf16>)
            : kernel_handle(&conv2d_stream_pointwise_wgrad_nhwc_cdna5<cfg, DataType::fp16>);
    handles.reduce =
        par.weight_grad_type == DataType::fp32   ? kernel_handle(reduce_kernel<cfg, float>())
        : par.weight_grad_type == DataType::bf16 ? kernel_handle(reduce_kernel<cfg, bf16_t>())
                                                 : kernel_handle(reduce_kernel<cfg, fp16_t>());
    return handles;
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device& /*dev*/,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    // `in` is X and `wei` carries dY; the partials go to the workspace.
    if(workspace == nullptr)
        throw HipError(hipErrorInvalidValue, "stream_pointwise_wgrad needs a workspace");
    const int cb = c_blocks(cfg, par);
    const int kb = k_blocks(cfg, par);
    const Layer l{.pixels      = int64_t(par.n) * par.h * par.w,
                  .num_tiles   = static_cast<int>(num_tiles(cfg, par)),
                  .c           = par.c,
                  .k           = par.k,
                  .cg          = par.channels_per_group(),
                  .kg          = par.filters_per_group(),
                  .c_blocks    = cb,
                  .k_blocks    = kb,
                  .n_blocks    = static_cast<int>(num_blocks(cfg, par)),
                  .part_stride = part_stride(cfg, par),
                  .c_pad       = cfg.pack > 1 ? par.channels_per_group() : cb * cfg.c_tile,
                  .k_pad       = cfg.pack > 1 ? par.filters_per_group() : kb * cfg.k_tile};
    float* const part = static_cast<float*>(workspace);
    const int parts   = static_cast<int>(lp.grid.x / l.n_blocks) * cfg.waves_x();
    auto typed        = [&]<DataType DT>() {
        using T = ToType<DT>;
        HIP_CHECK(hip_cluster_launch(&conv2d_stream_pointwise_wgrad_nhwc_cdna5<cfg, DT>,
                                     lp.grid,
                                     lp.cluster_size,
                                     lp.block_size,
                                     lp.dynamic_shared_bytes,
                                     stream,
                                     static_cast<const T*>(in),
                                     static_cast<const T*>(wei),
                                     part,
                                     l));
    };
    if(par.input_type == DataType::bf16)
        typed.template operator()<DataType::bf16>();
    else
        typed.template operator()<DataType::fp16>();

    const LaunchParams rl = reduce_launch_params(l.part_stride);
    auto reduce           = [&]<typename D>() {
        reduce_kernel<cfg, D>()<<<rl.grid, rl.block_size, rl.dynamic_shared_bytes, stream>>>(
            static_cast<D*>(out), part, parts, l);
    };
    if(par.weight_grad_type == DataType::fp32)
        reduce.template operator()<float>();
    else if(par.weight_grad_type == DataType::bf16)
        reduce.template operator()<bf16_t>();
    else
        reduce.template operator()<fp16_t>();
}

class Stream_Pointwise_Wgrad_ConvKernel : public StreamConvKernel
{
public:
    constexpr Stream_Pointwise_Wgrad_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : StreamConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "stream_pointwise_wgrad";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // dW is fp32, or the operand type, which the reduction rounds to once.
    bool is_applicable(const Device& dev, const ConvParams& par) const override
    {
        if(!StreamConvKernel::is_applicable(dev, par))
            return false;
        if(par.direction != Direction::Wgrad)
            return false;
        if(par.weight_grad_type != DataType::fp32 && par.weight_grad_type != par.input_type)
            return false;
        if(par.kh != 1 || par.kw != 1)
            return false;
        if(par.stride_h != 1 || par.stride_w != 1 || par.pad_h != 0 || par.pad_w != 0)
            return false;
        // TDM rows start at a group's first channel: whole 16-byte runs, or whole groups of
        // a diagonal config.
        return diagonal(par) ||
               (par.channels_per_group() % 8 == 0 && par.filters_per_group() % 8 == 0);
    }

    // The smallest tile that holds the group's channels, or 256 and blocks of it; a diagonal
    // layer takes the smallest that holds the layer's channels, or 256.
    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        auto fits = [](int tile, int chans) {
            const int need = std::min(chans, 256);
            return tile >= need && (tile == 32 || tile / 2 < need);
        };
        if(cfg_.diag != diagonal(par))
            return false;
        const bool layout = cfg_.pack > 1
                                ? par.groups % cfg_.pack == 0 &&
                                      par.channels_per_group() * cfg_.pack == cfg_.c_tile &&
                                      par.filters_per_group() * cfg_.pack == cfg_.k_tile
                            : cfg_.diag ? fits(cfg_.c_tile, par.c)
                                        : fits(cfg_.c_tile, par.channels_per_group()) &&
                                              fits(cfg_.k_tile, par.filters_per_group());
        return layout && num_tiles(cfg_, par) <= INT32_MAX &&
               grid_fits(get_launch_params(dev, par)) &&
               grid_fits(reduce_launch_params(part_stride(cfg_, par)));
    }

    // 2, 4, 8 or 16 channels and as many filters per group, in a C of whole 16-byte runs.
    static bool diagonal(const ConvParams& par)
    {
        const int cg = par.channels_per_group();
        return par.groups > 1 && par.filters_per_group() == cg && 16 % cg == 0 && cg > 1 &&
               par.c % 8 == 0;
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        LaunchParams launch;
        launch.block_size = dim3(cfg_.block_size(), 1, 1);
        launch.grid = dim3(grid_extent(num_blocks(cfg_, par) * splits(cfg_, par, dev.cu_count)));
        launch.cluster_size         = dim3(1, 1, 1);
        launch.dynamic_shared_bytes = cfg_.shared_bytes();
        return launch;
    }

    size_t get_workspace_size(const Device& dev, const ConvParams& par) const override
    {
        return static_cast<size_t>(splits(cfg_, par, dev.cu_count) * cfg_.waves_x() *
                                   part_stride(cfg_, par)) *
               sizeof(float);
    }

    // The conv pass, which writes one fp32 partial per wave along X of each split, and the reduce
    // that sums them into dW; docs/algorithms/details/stream/stream-pointwise-wgrad.md.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        const LaunchParams lp      = get_launch_params(dev, par);
        const KernelHandles kernel = launched_kernels(dev, par);
        const double blocks        = static_cast<double>(num_blocks(cfg_, par));
        const double tiles         = static_cast<double>(num_tiles(cfg_, par));
        const double pixels        = static_cast<double>(par.n) * par.h * par.w;
        const double block_macs    = cfg_.diag       ? double(cfg_.c_tile) * 16
                                     : cfg_.pack > 1 ? double(cfg_.c_tile) * cfg_.k_tile / cfg_.pack
                                                     : double(cfg_.c_tile) * cfg_.k_tile;
        // A per-group block reads its group's channel slice of X and of dY over every pixel.
        const double x_chans =
            cfg_.diag || cfg_.pack > 1 ? par.c : double(par.c) * k_blocks(cfg_, par);
        const double dy_chans =
            cfg_.diag || cfg_.pack > 1 ? par.k : double(par.k) * c_blocks(cfg_, par);
        const double part_bytes = static_cast<double>(get_workspace_size(dev, par));
        const double parts      = static_cast<double>(lp.grid.x) /
                             static_cast<double>(num_blocks(cfg_, par)) * cfg_.waves_x();

        PassCost conv      = conv_pass(lp, kernel.main, dev.cu_count);
        conv.tasks         = static_cast<std::uint64_t>(tiles * blocks);
        conv.matrix_flops  = 2.0 * blocks * tiles * cfg_.x_tile * block_macs;
        conv.matrix_cycles = wmma_cycles(conv.matrix_flops, WMMA_16X16X32);
        conv.bytes_read    = pixels * (x_chans + dy_chans) * sizeof_data_type(par.input_type);
        conv.bytes_written = part_bytes;

        const LaunchParams rl = reduce_launch_params(part_stride(cfg_, par));
        PassCost reduce       = conv_pass(rl, kernel.reduce, dev.cu_count);
        reduce.kind           = "reduce";
        reduce.other_flops    = (parts - 1.0) * static_cast<double>(part_stride(cfg_, par));
        reduce.bytes_read     = part_bytes;
        reduce.bytes_written  = result_bytes(par);

        LaunchCost cost;
        cost.add(conv);
        cost.add(reduce);
        return cost;
    }

    // A wave chains one WMMA per X(32) step over its split's tiles; the partials then add in the
    // reduction.
    ReductionShape get_reduction_shape(const Device& dev, const ConvParams& par) const override
    {
        const int64_t s = splits(cfg_, par, dev.cu_count);
        return {.instruction_k = 32,
                .chain = static_cast<size_t>(divup(num_tiles(cfg_, par), s) * cfg_.x_wave() / 32),
                .partials = static_cast<size_t>(s * cfg_.waves_x())};
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna5::stream_pointwise_wgrad
