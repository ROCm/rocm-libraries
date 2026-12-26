#pragma once

// Cook-Toom F(1 × 4, Kh × 3) convolution on CDNA 5: fprop, fp16, NHWC, stride 1. A filter of Kw
// columns runs as pieces of F(4, 3), or of F(3, 4) when Kw > 1 and Kw mod 3 = 1 (fast::f43_pieces),
// or, with Config::nest, as the nested scheme (fast/cook_toom_f43_nested.h).
// Algorithm: docs/algorithms/fast/cook-toom-1d-cdna5.md. Layouts and schedule:
// docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md and
// docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md.

#include "arch/cdna5/fast/cook_toom_f43/config_matcher.hpp"
#include "arch/cdna5/fast/cook_toom_f43/config_table.hpp"
#include "arch/cdna5/fast/cook_toom_f43/multiply.hpp"
#include "arch/cdna5/fast/cook_toom_f43/output.hpp"
#include "arch/cdna5/fast/cook_toom_f43/transform.hpp"
#include "conv_kernel.h"
#include "fast/cook_toom_f43_nested.h"
#include "fast/cook_toom_f43_weights.h"
#include "hip_util.h"
#include "launch_cost.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "tolerance.h"
#include "wmma_flops.h"
#include "hipconv/conv_params.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace hipconv::cdna5::cook_toom_f43
{

inline constexpr int cluster_size  = 16;
inline constexpr int num_transform = 4;
inline constexpr int num_multiply  = 12;
inline constexpr int chunk_bufs    = 3;
// A transform workgroup's input and output groups; see
// docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Transform workgroups".
inline constexpr int in_waves  = 4;
inline constexpr int out_waves = num_waves - in_waves;
// Output units of one output wave of one transform workgroup, per cluster tile.
inline constexpr int wave_units = output_units / (num_transform * out_waves);

// LDS layout of a transform workgroup, in bytes:
// docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md, "LDS of a transform workgroup".
inline constexpr int raw_set       = 96 * 1024;
inline constexpr int products_base = 2 * raw_set;
inline constexpr int stage_base    = products_base + out_waves * 2 * out_products * 4;
static_assert(stage_base + out_waves * out_stage * 2 <= int(arch::lds_bytes));
// Rows of a chunk that do not fit in one raw set load at set 0 and end below the output waves'
// product buffers.
static_assert(transform_lds <= products_base);

// MI455 B0 only: the two multiply workgroups of a pair multicast their input loads. A nonzero TDM
// workgroup mask is undefined on A0; see
// docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Multicast".
#ifdef HIPCONV_F43_MULTICAST
inline constexpr bool multicast = true;
#else
inline constexpr bool multicast = false;
#endif

struct Shape
{
    // Reduction channels, piece-major or product-major (fast::f43_reduction_c), and the channels
    // of one piece or product.
    int64_t cp;
    int64_t piece_c;
    int q_tiles;
    int bands;
    int vblocks;
    int kblocks;
    // Chunks per cluster tile; in the nested scheme, f43_nested_products times the chunks of one
    // product.
    int chunks;

    explicit Shape(const ConvParams& par, bool nested = false)
        : cp(fast::f43_reduction_c(par.c, par.kw, nested))
        , piece_c(fast::f43_piece_c(par.c, par.kw, nested))
        , q_tiles(nested ? int(fast::f43_nested_column_tiles(par.q, par.kw))
                         : (par.q + fast::f43_tile_outputs(par.kw) - 1) /
                               fast::f43_tile_outputs(par.kw))
        , bands((par.p + band_p - 1) / band_p)
        , vblocks(int((int64_t{par.n} * q_tiles + 15) / 16))
        , kblocks((par.k + 511) / 512)
        , chunks(nested ? fast::f43_nested_products * int((piece_c + chunk_c - 1) / chunk_c)
                        : int((cp + chunk_c - 1) / chunk_c))
    {
    }

    int64_t tiles() const { return int64_t{kblocks} * bands * vblocks; }
};

// Byte offsets of the workspace's regions, and its total size.
//
// The regions: transformed weights, then each cluster's chunk buffers and product buffers.
struct Workspace
{
    size_t weights_offset;
    size_t chunks_offset;
    size_t products_offset;
    size_t total_bytes;

    Workspace(const ConvParams& par, int clusters, bool nested = false)
    {
        const auto round = [](size_t x) { return (x + 255) / 256 * 256; };
        weights_offset   = 0;
        chunks_offset =
            round(size_t(fast::f43_weight_elements(par.k, par.kh, par.kw, par.c, nested)) * 2);
        products_offset =
            chunks_offset + size_t(clusters) * chunk_bufs * size_t(chunk_elements(par.kh)) * 2;
        total_bytes = products_offset + size_t(clusters) *
                                            (nested ? nested_product_bufs : product_bufs) * 2 *
                                            half_product_floats * 4;
    }
};

struct Args
{
    const fp16_t* x;
    const fp16_t* wei;
    fp16_t* y;
    fp16_t* chunks;
    float* products;
    int n, h, w, c, k, kh, p, q, pad_h, pad_w;
    int64_t cp;
    int64_t piece_c;
    int q_tiles, bands, vblocks, kblocks, chunks_per_tile;
    int64_t tiles;
    int clusters;
    int kw;
};

// The cluster user barrier. Each phase orders execution only; a release fence before the signal
// and an acquire after the wait order memory.
__device__ __forceinline__ void cluster_signal()
{
    __builtin_amdgcn_s_barrier_signal(-3);
}
__device__ __forceinline__ void cluster_wait()
{
    __builtin_amdgcn_s_barrier_wait(-3);
}
// The compiler waits for global_inv before a later global access but not before a TDM load.
__device__ __forceinline__ void acquire_cluster()
{
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "cluster");
    llvm_amdgcn_s_wait_loadcnt(0);
}

// The workgroup barrier as a separate signal and wait, so that a wave can work between them.
__device__ __forceinline__ void workgroup_signal()
{
    __builtin_amdgcn_s_barrier_signal(-1);
}
__device__ __forceinline__ void workgroup_wait()
{
    __builtin_amdgcn_s_barrier_wait(-1);
}

// Out is the number of output columns of a column tile: 4 for F(4, 3), 3 for F(3, 4).
//
// In the nested scheme a cluster tile runs as three sub-tiles, of products 0, 1 and 2 in that
// order. The counts per tile of docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md apply
// per sub-tile: cps = cpt / 3 chunks.
template <Config cfg, bool General, int Out>
__launch_bounds__(num_waves* arch::wave_size, 1) __global__ void cook_toom_f43_cdna5(Args a)
{
    constexpr bool Nested = cfg.nest != 0;
    constexpr int passes  = Nested ? fast::f43_nested_products : 1;
    constexpr int nbufs   = Nested ? nested_product_bufs : product_bufs;
    const int cluster     = int(blockIdx.x) / cluster_size;
    const int role        = int(__builtin_amdgcn_cluster_workgroup_id_x());
    const int kh          = General ? a.kh : fast::f43_taps;
    fp16_t* chunks        = a.chunks + int64_t{cluster} * chunk_bufs * chunk_elements(kh);
    float* products       = a.products + int64_t{cluster} * nbufs * 2 * half_product_floats;
    // Sub-tile u's products.
    auto product_buf = [&](int u) {
        return products + int64_t{u % nbufs} * 2 * half_product_floats;
    };

    // Every workgroup runs phases [0, G) of the cluster barrier: S + 2 phases for the chunks, then
    // cps phases for the output slices of the last sub-tile. See
    // docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Cluster barrier".
    const int ntiles = int((a.tiles - cluster + a.clusters - 1) / a.clusters);
    const int cpt    = a.chunks_per_tile;
    const int cps    = cpt / passes;
    const int S      = ntiles * cpt;
    const int G      = S + 2 + cps;


    if(role >= num_transform)
    {
        const int ci = role - num_transform;
        const int i  = ci / 2;
        const MultiplyRun cr{a.wei,
                             a.cp,
                             chunks,
                             chunk_bufs,
                             products,
                             i,
                             ci % 2,
                             a.k,
                             a.kh,
                             a.h,
                             a.pad_h,
                             cluster,
                             a.clusters,
                             ntiles,
                             a.vblocks,
                             a.bands,
                             multicast ? 3u << (num_transform + 2 * i) : 0u};
        // At odd Kw the weights of product 2's ∞ component are zero.
        const bool idle_last = Nested && a.kw % 2 == 1 && i == f43_components - 1;
        // multiply.hpp: B = 2 would signal a phase before waiting on the one before it.
        static_assert(cfg.bufs == 3);
        multiply<cfg.bufs, General, Nested>(cr, [](int g) {
            F43_TRACE(11, g, 0);
            cluster_signal();
        }, [](int g) {
            cluster_wait();
            // Wave 1 loads the chunks.
            if(bunnies::wave_id() == 1)
                acquire_cluster();
            F43_TRACE(12, g, 0);
        }, idle_last);
        for(int g = S + 2; g < G; ++g)
        {
            __syncthreads();
            if(bunnies::wave_id() == 0)
                cluster_signal();
            cluster_wait();
        }
        return;
    }

    const int wave = bunnies::wave_id();
    if(wave >= in_waves)
    {
        const int ow = wave - in_waves;
        // Output slice x of the cluster's sub-tiles: slice x mod cps of sub-tile u = ⌊x / cps⌋,
        // 1 / cps of each output wave's units. In the nested scheme, sub-tiles of product 0 have no
        // slice. A sub-tile of product 1 stores the even output columns from the product buffers of
        // sub-tiles u − 1 and u; a sub-tile of product 2 stores the odd columns from its own.
        auto output_slice = [&](int x) {
            const int u  = x / cps;
            const int j  = x % cps;
            const int tt = u / passes;
            if(x < 0 || tt >= ntiles || (Nested && u % passes == 0))
                return;
            const int i_begin = (wave_units * j + cps - 1) / cps;
            const int i_end   = (wave_units * (j + 1) + cps - 1) / cps;
            if(i_begin >= i_end)
                return;
            acquire_cluster();
            F43_TRACE(4, tt, j);
            const int64_t t = cluster + int64_t{tt} * a.clusters;
            const bool even = Nested && u % passes == 1;
            const OutputTile ot{product_buf(even ? u - 1 : u),
                                a.y,
                                a.n,
                                a.p,
                                a.q,
                                a.k,
                                a.q_tiles,
                                int(t / a.vblocks % a.bands) * band_p,
                                int(t % a.vblocks),
                                int(t / a.vblocks / a.bands),
                                role * output_units / num_transform,
                                (role + 1) * output_units / num_transform,
                                stage_base,
                                products_base,
                                i_begin,
                                i_end,
                                ow,
                                out_waves};
            if constexpr(Nested)
            {
                const int parity = even ? 0 : 1;
                const NestedOut no{product_buf(u), parity, (a.q + 1 - parity) / 2};
                if(even)
                    transform_output<Out, true, true>(ot, false, no);
                else
                    transform_output<Out, true, false>(ot, false, no);
            }
            else
                transform_output<Out>(ot, false);
            F43_TRACE(5, tt, j);
        };
        // Iteration g: signal the workgroup barrier, which gates wave 0's signal of phase g; run
        // output slice g − cps − 2; wait on the workgroup barrier, then on phase g.
#pragma nounroll
        for(int g = 0; g < G; ++g)
        {
            workgroup_signal();
            output_slice(g - cps - 2);
            workgroup_wait();
            cluster_wait();
        }
        __builtin_amdgcn_s_wait_tensorcnt(0);
        return;
    }

    // Input group: the rows of the cluster's chunk s, chunk s mod cpt of its tile ⌊s / cpt⌋, in two
    // LDS sets of raw_set bytes each.
    __shared__ __amdgpu_named_workgroup_barrier_t in_bar;
    __builtin_amdgcn_s_barrier_join(&in_bar);
    auto in_barrier = [&] {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_s_barrier_signal_var(&in_bar, in_waves);
        __builtin_amdgcn_s_barrier_wait(1);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    };
    // The transform workgroups divide the band's brows input rows; the first brows mod 4 take one
    // row more.
    const int brows       = band_rows(kh);
    const int r_begin     = role * (brows / num_transform) + min(role, brows % num_transform);
    const int r_end       = r_begin + brows / num_transform + (role < brows % num_transform);
    const int raw_base[2] = {0, raw_set / 2};
    // Chunk fields that depend only on the cluster tile, computed once per tile; chunk_of sets the
    // chunk buffer and the channel range.
    struct InTile
    {
        TransformChunk pc;
        ChunkGeom g;
        TileLanes lanes;
        bool fits;
    };
    auto in_tile = [&](int tt) {
        const int64_t t = cluster + int64_t{tt} * a.clusters;
        TransformChunk pc{a.x,
                          chunks,
                          a.n,
                          a.h,
                          a.w,
                          a.c,
                          a.pad_w,
                          a.q_tiles,
                          int(t / a.vblocks % a.bands) * band_p - a.pad_h,
                          int(t % a.vblocks),
                          0,
                          0,
                          r_begin,
                          r_end,
                          brows};
        pc.outs = Out;
        const ChunkGeom g(pc);
        return InTile{pc, g, tile_lanes(pc, g), g.rows * g.row_buf * 2 <= raw_set};
    };
    // Chunk j of a tile in chunk buffer cbuf. Chunks of filter piece p read input columns from
    // offset 3p.
    auto chunk_of = [&](const InTile& it, int j, int cbuf) {
        TransformChunk pc = it.pc;
        const int piece   = int(int64_t{j} * chunk_c / a.piece_c);
        pc.chunk          = chunks + int64_t{cbuf} * chunk_elements(kh);
        pc.c0             = int(j * chunk_c - piece * a.piece_c);
        pc.pad_w          = a.pad_w - fast::f43_taps * piece;
        pc.c32s           = int(min(int64_t{chunk_steps}, (a.piece_c - pc.c0) / 32));
        return pc;
    };
    // Chunk j of a tile of the nested scheme: chunk j mod cps of product ⌊j / cps⌋, whose input
    // sequence takes every second column from column f43_nested_input_offset − pad_w.
    auto nested_chunk_of = [&](const InTile& it, int j, int cbuf) {
        TransformChunk pc = it.pc;
        const int prod    = j / cps;
        pc.chunk          = chunks + int64_t{cbuf} * chunk_elements(kh);
        pc.c0             = (j - prod * cps) * chunk_c;
        pc.pad_w          = a.pad_w - fast::f43_nested_input_offset(prod);
        pc.c32s           = int(min(int64_t{chunk_steps}, (a.piece_c - pc.c0) / 32));
        return pc;
    };
    // The next chunk to transform: chunk j of tile tt, in chunk buffer cbuf; cur is tile tt and nxt
    // tile tt + 1 (unused for the last tile).
    int tt = 0, j = 0, cbuf = 0;
    InTile cur  = in_tile(0);
    InTile nxt  = in_tile(min(1, ntiles - 1));
    int buf     = 0;
    bool loaded = false;
    auto input  = [&](int s) {
        const TransformChunk pc = chunk_of(cur, j, cbuf);
        F43_TRACE(6, tt, j);
        // No prefetch loaded this chunk's rows. The barrier orders the load after the input
        // group's reads of either raw set.
        // Rows that do not fit in one raw set run into the next, so the load starts at set 0.
        if(!loaded)
        {
            in_barrier();
            buf = 0;
            load_chunk_rows(pc, cur.g, raw_base[buf], wave, in_waves);
        }
        __builtin_amdgcn_s_wait_tensorcnt(0);
        llvm_amdgcn_s_wait_dscnt(0);
        in_barrier();
        F43_TRACE(7, tt, j);
        // The next chunk's rows load while this one is transformed, when both fit.
        const bool last_of_tile = j + 1 == cpt;
        const InTile& next_tile = last_of_tile ? nxt : cur;
        loaded                  = false;
        if(s + 1 < S && cur.fits && next_tile.fits)
        {
            const TransformChunk next = chunk_of(
                next_tile, last_of_tile ? 0 : j + 1, cbuf == chunk_bufs - 1 ? 0 : cbuf + 1);
            load_chunk_rows(next, next_tile.g, raw_base[buf ^ 1], wave, in_waves);
            loaded = true;
        }
        transform_chunk_rows(pc, cur.g, cur.lanes, raw_base[buf], wave, in_waves);
        F43_TRACE(8, tt, j);
        if(loaded)
            buf ^= 1;
        cbuf = cbuf == chunk_bufs - 1 ? 0 : cbuf + 1;
        if(!last_of_tile)
            ++j;
        else
        {
            j = 0;
            ++tt;
            cur = nxt;
            if(tt + 1 < ntiles)
                nxt = in_tile(tt + 1);
        }
    };
    // The input of the nested scheme.
    //
    // Chunks of products 0 and 2 subtract one set of rows from another; the two sets fill both raw
    // sets, so these chunks load without prefetch. When the two sets of a transform workgroup's
    // rows exceed the LDS below the output waves' product buffers, the transform workgroup loads
    // and transforms its rows in parts. During a chunk of product 1, the transform workgroup
    // prefetches the next chunk of product 1.
    auto input_nested = [&](int s) {
        const TransformChunk pc = nested_chunk_of(cur, j, cbuf);
        const int prod          = j / cps;
        F43_TRACE(6, tt, j);
        if(prod != 1)
        {
            // At odd Kw, product 2's ∞ component has zero weights, and its multiply workgroups read
            // nothing.
            const int comps = prod == 2 && a.kw % 2 == 1 ? f43_components - 1 : f43_components;
            const int part  = max(1, products_base / (4 * cur.g.row_buf));
            for(int r = pc.r_begin; r < pc.r_end; r += part)
            {
                TransformChunk pp = pc;
                pp.r_begin        = r;
                pp.r_end          = min(r + part, pc.r_end);
                const ChunkGeom g(pp);
                const int sub     = g.rows * g.row_buf;
                TransformChunk sp = pp;
                sp.pad_w -= 1;
                // Orders the loads after the input group's reads of the raw rows.
                in_barrier();
                load_chunk_rows<2>(pp, g, 0, wave, in_waves);
                load_chunk_rows<2>(sp, g, sub, wave, in_waves);
                __builtin_amdgcn_s_wait_tensorcnt(0);
                llvm_amdgcn_s_wait_dscnt(0);
                in_barrier();
                transform_chunk_rows<true>(
                    pp, g, cur.lanes, 0, wave, in_waves, DiffRows{sub, comps});
            }
            loaded = false;
        }
        else
        {
            if(!loaded)
            {
                in_barrier();
                buf = 0;
                load_chunk_rows<2>(pc, cur.g, raw_base[buf], wave, in_waves);
            }
            __builtin_amdgcn_s_wait_tensorcnt(0);
            llvm_amdgcn_s_wait_dscnt(0);
            in_barrier();
            loaded = false;
            if(j + 1 < 2 * cps && cur.fits)
            {
                const TransformChunk next =
                    nested_chunk_of(cur, j + 1, cbuf == chunk_bufs - 1 ? 0 : cbuf + 1);
                load_chunk_rows<2>(next, cur.g, raw_base[buf ^ 1], wave, in_waves);
                loaded = true;
            }
            transform_chunk_rows(pc, cur.g, cur.lanes, raw_base[buf], wave, in_waves);
            if(loaded)
                buf ^= 1;
        }
        F43_TRACE(8, tt, j);
        cbuf = cbuf == chunk_bufs - 1 ? 0 : cbuf + 1;
        if(j + 1 < cpt)
            ++j;
        else
        {
            j = 0;
            ++tt;
            cur = nxt;
            if(tt + 1 < ntiles)
                nxt = in_tile(tt + 1);
        }
    };

    // Iteration g: transform chunk g + 1 (chunks 0 and 1 for g = 0), signal phase g, wait on it.
    // The workgroup barrier holds the signal until every output wave has passed its wait on phase
    // g − 1, after output slice g − cps − 3.
#pragma nounroll
    for(int g = 0; g < G; ++g)
    {
        if constexpr(Nested)
        {
            if(g == 0 && S > 0)
                input_nested(0);
            if(g + 1 < S)
                input_nested(g + 1);
        }
        else
        {
            if(g == 0 && S > 0)
                input(0);
            if(g + 1 < S)
                input(g + 1);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "cluster");
        workgroup_signal();
        workgroup_wait();
        if(wave == 0)
            cluster_signal();
        F43_TRACE(1, g, 0);
        cluster_wait();
        F43_TRACE(2, g, 0);
    }
}

// The transform workgroups double-buffer raw input rows in all of LDS; see the transform workgroup
// loop.
inline constexpr int lds_bytes(int /*bufs*/)
{
    return int(arch::lds_bytes);
}

inline int clusters_for(const Device& dev, const ConvParams& par, bool nested = false)
{
    return int(std::min<int64_t>(dev.cu_count / cluster_size, Shape(par, nested).tiles()));
}

// Work items of the weight transform kernel.
inline int64_t weight_threads(const ConvParams& par, bool nested = false)
{
    return fast::f43_padded_k(par.k) * par.kh * fast::f43_reduction_c(par.c, par.kw, nested);
}
inline constexpr int weight_block = 256;

// The cluster kernel's instantiation for par. Kh(3) takes the instantiation with General false;
// see multiply.
template <Config cfg>
auto cluster_kernel(const ConvParams& par)
{
    constexpr bool nested = cfg.nest != 0;
    const bool f34        = nested ? fast::f43_nested_uses_f34(par.kw) : fast::f43_uses_f34(par.kw);
    const bool general    = par.kh != fast::f43_taps;
    return general ? (f34 ? cook_toom_f43_cdna5<cfg, true, fast::f34_outputs>
                          : cook_toom_f43_cdna5<cfg, true, fast::f43_outputs>)
                   : (f34 ? cook_toom_f43_cdna5<cfg, false, fast::f34_outputs>
                          : cook_toom_f43_cdna5<cfg, false, fast::f43_outputs>);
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
    constexpr bool nested = cfg.nest != 0;
    const Shape sh(par, nested);
    const int clusters = int(lp.grid.x) / cluster_size;
    const Workspace ws(par, clusters, nested);
    auto* base  = static_cast<unsigned char*>(workspace);
    auto* wei_t = reinterpret_cast<fp16_t*>(base + ws.weights_offset);

    const int64_t blocks = (weight_threads(par, nested) + weight_block - 1) / weight_block;
    fast::f43_transform_weights<><<<unsigned(blocks), weight_block, 0, stream>>>(
        static_cast<const fp16_t*>(wei), wei_t, par.k, par.kh, par.kw, par.c, nested);
    HIP_CHECK(hipGetLastError());

    const Args args{static_cast<const fp16_t*>(in),
                    wei_t,
                    static_cast<fp16_t*>(out),
                    reinterpret_cast<fp16_t*>(base + ws.chunks_offset),
                    reinterpret_cast<float*>(base + ws.products_offset),
                    par.n,
                    par.h,
                    par.w,
                    par.c,
                    par.k,
                    par.kh,
                    par.p,
                    par.q,
                    par.pad_h,
                    par.pad_w,
                    sh.cp,
                    sh.piece_c,
                    sh.q_tiles,
                    sh.bands,
                    sh.vblocks,
                    sh.kblocks,
                    sh.chunks,
                    sh.tiles(),
                    clusters,
                    par.kw};
    HIP_CHECK(hip_cluster_launch(cluster_kernel<cfg>(par),
                                 lp.grid,
                                 lp.cluster_size,
                                 lp.block_size,
                                 lp.dynamic_shared_bytes,
                                 stream,
                                 args));
}

template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    return {.main = kernel_handle(cluster_kernel<cfg>(par)),
            .tail = kernel_handle(fast::f43_transform_weights<>)};
}

// Input rows inside X that the transform workgroups load for the bands of one image.
inline double raw_rows(const ConvParams& par, int bands)
{
    double rows = 0;
    for(int b = 0; b < bands; ++b)
        rows += overlap(b * band_p - par.pad_h, band_rows(par.kh), par.h);
    return rows;
}

// Input columns inside X that the transform workgroups load for one input row, summed over the
// filter pieces or the nested scheme's products.
inline double raw_columns(const ConvParams& par, int q_tiles, bool nested)
{
    if(!nested)
    {
        const int out_cols = fast::f43_tile_outputs(par.kw);
        const int taps     = fast::f43_components - out_cols + 1;
        double cols        = 0;
        for(int p = 0; p < fast::f43_pieces(par.kw); ++p)
            cols += overlap(taps * p - par.pad_w, q_tiles * out_cols + taps - 1, par.w);
        return cols;
    }
    // Element l of product p's input sequence reads column 2l − pad_w + f43_nested_input_offset(p)
    // and, for products 0 and 2, the column after it.
    const int out_cols = fast::f43_nested_tile_outputs(par.kw);
    const int taps     = fast::f43_components - out_cols + 1;
    const int length   = q_tiles * out_cols + taps - 1;
    double cols        = 0;
    for(int p = 0; p < fast::f43_nested_products; ++p)
        for(int l = 0; l < length; ++l)
        {
            const int o = 2 * l - par.pad_w + fast::f43_nested_input_offset(p);
            cols += overlap(o, p == 1 ? 1 : 2, par.w);
        }
    return cols;
}

// The weight transform, then the cluster kernel's persistent grid over all cluster tiles.
//
// See docs/algorithms/details/fast/cook-toom-1d-cdna5-launch-cost.md.
inline LaunchCost launch_cost(const Config& cfg,
                              const LaunchParams& lp,
                              const ConvParams& par,
                              const KernelHandles& kernels,
                              int cu_count)
{
    const bool nested = cfg.nest != 0;
    const Shape sh(par, nested);
    const int out_cols =
        nested ? fast::f43_nested_tile_outputs(par.kw) : fast::f43_tile_outputs(par.kw);
    const int taps        = fast::f43_components - out_cols + 1;
    const double elem     = sizeof(fp16_t);
    const double cp       = static_cast<double>(sh.cp);
    const double rows     = band_rows(par.kh);
    const double halves   = static_cast<double>((par.k + multiply_k - 1) / multiply_k);
    const double cells    = static_cast<double>(sh.bands) * sh.vblocks;
    const double tiles    = static_cast<double>(sh.tiles());
    const double subtiles = nested ? fast::f43_nested_products : 1;

    LaunchCost cost;
    const int64_t wthreads = weight_threads(par, nested);
    const auto wblocks = static_cast<std::uint32_t>((wthreads + weight_block - 1) / weight_block);
    cost.add(
        {.kind           = "transform",
         .grid           = wblocks,
         .block          = weight_block,
         .tasks          = wblocks,
         .waves_per_simd = resident_waves(kernels.tail, wblocks, weight_block, 0, cu_count),
         .other_flops    = 2.0 * fast::f43_components * taps * wthreads,
         .bytes_read     = elem * par.k * par.kh * par.kw * par.c,
         .bytes_written  = elem * fast::f43_weight_elements(par.k, par.kh, par.kw, par.c, nested)});

    PassCost conv = conv_pass(lp, kernels.main, cu_count);
    conv.tasks    = static_cast<std::uint64_t>(sh.tiles()) * cluster_size;
    // A multiply workgroup whose K(256) half overlaps K reduces one component over Kh × the
    // reduction channels, for P × V(16) × K(256).
    double products = fast::f43_components * cells * halves;
    // At odd Kw the nested scheme's last component has zero weights in its third product.
    if(nested && par.kw % 2 == 1)
        products -= cells * halves / fast::f43_nested_products;
    conv.matrix_flops  = 2.0 * products * band_p * 16 * multiply_k * par.kh * cp;
    conv.matrix_cycles = wmma_cycles(conv.matrix_flops, WMMA_16X16X32);
    // Counts Bᵀ on every transformed input element and Aᵀ on every product element, as FMAs.
    conv.other_flops =
        2.0 * tiles * rows * 16 * cp * fast::f43_components * fast::f43_components +
        2.0 * cells * halves * band_p * 16 * multiply_k * out_cols * fast::f43_components;
    const double weights    = cells * halves * fast::f43_components * par.kh * cp * multiply_k;
    const double components = tiles * fast::f43_components * rows * 16 * cp;
    // Each multiply workgroup loads its component's input; with multicast the two workgroups of a
    // pair load it once.
    const double component_loads =
        cells * halves * fast::f43_components * rows * 16 * cp * (multicast ? 0.5 : 1.0);
    const double raw = static_cast<double>(sh.kblocks) * par.n * par.c * raw_rows(par, sh.bands) *
                       raw_columns(par, sh.q_tiles, nested);
    const double product_out = cells * halves * subtiles * half_product_floats * sizeof(float);
    conv.bytes_read          = elem * (weights + component_loads + raw) + product_out;
    conv.bytes_written       = elem * components + product_out + result_bytes(par);
    cost.add(conv);
    return cost;
}

class CookToomF43ConvKernel : public ConvKernel
{
public:
    constexpr CookToomF43ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : ConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "cook_toom_f43";

    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::Fast; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // Applicability limits on C, K, Kh and Kw, and the cluster-launch requirement.
    //
    // Below C(512), the output transform's traffic exceeds the L2 bandwidth of an SE on gfx1250
    // (docs/algorithms/fast/cook-toom-1d-cdna5.md). Below K(192) the kernel is slower than the
    // direct kernel, whose time falls with K while the input transform's cost does not. Below Kh(3)
    // the input transform's cost per filter row rises: at Kh(1) the kernel is slower than the
    // direct kernel. Kh(2) is unmeasured. Kw below 3 is rejected unmeasured. The kernel
    // synchronizes across a cluster, so it requires hip_has_cluster_launch.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        using hipconv::DataType;
        return hip_has_cluster_launch && par.direction == Direction::Fprop && par.dims == 2 &&
               par.input_type == DataType::fp16 && par.weight_type == DataType::fp16 &&
               par.output_type == DataType::fp16 && par.order == TensorOrder::NHWC &&
               par.groups == 1 && par.kh >= 3 && par.kh <= max_kh && par.kw >= 3 &&
               par.kw <= max_kw && par.stride_h == 1 && par.stride_w == 1 && par.dilation_h == 1 &&
               par.dilation_w == 1 && par.pad_h <= par.kh - 1 && par.pad_w <= par.kw - 1 &&
               par.c >= 512 && par.k >= 192;
    }

    // A cluster takes one SE of 16 WGPs; on gfx1250, cu_count counts WGPs.
    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        const bool nested = cfg_.nest != 0;
        // The nested scheme takes Kw(5) to Kw(8), the F(4, 3) and F(3, 4) pieces Kw(3) to Kw(7).
        if(nested ? par.kw < 5 : par.kw > 7)
            return false;
        const Shape sh(par, nested);
        // Product-buffer reuse in the nested scheme requires at least 3 chunks per product
        // (docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Nested scheme").
        if(nested && sh.chunks / fast::f43_nested_products < 3)
            return false;
        if(dev.cu_count < cluster_size || sh.tiles() > std::numeric_limits<int>::max() ||
           int64_t{sh.chunks} * sh.tiles() > std::numeric_limits<int>::max())
            return false;
        // A cluster's C(32) steps and its cluster-barrier phases fit in int.
        const int64_t clusters = clusters_for(dev, par, nested);
        const int64_t tiles    = (sh.tiles() + clusters - 1) / clusters;
        if(tiles * (sh.cp / 32) * row_groups(par.kh) > std::numeric_limits<int>::max() ||
           (tiles + 1) * sh.chunks + 2 > std::numeric_limits<int>::max())
            return false;
        // A launch takes at most 2^32 − 1 work items along x.
        const int64_t blocks = (weight_threads(par, nested) + weight_block - 1) / weight_block;
        return blocks <= std::numeric_limits<uint32_t>::max() / weight_block;
    }

    // The bound against conv_ref_f43, which rounds the components as the kernel does:
    // docs/algorithms/details/fast/cook-toom-1d-cdna5-tolerance.md.
    //
    // Verification uses this bound. get_tolerance does not publish it, because it omits the
    // rounding of the components against exact convolution; that error is bounded in
    // docs/algorithms/details/fast/cook-toom-1d-cdna5-exact-error.md.
    //
    // In the nested scheme the waves of a multiply workgroup accumulate products 1 and 2, whose sum
    // gives the odd output columns, in one register tile: a chain of 2 × Kh × C / 32 WMMAs.
    hipconv::ReductionShape get_reduction_shape(const Device& /*dev*/,
                                                const ConvParams& par) const override
    {
        if(cfg_.nest != 0)
            return {.instruction_k = 32,
                    .chain    = size_t(2 * par.kh * fast::f43_piece_c(par.c, par.kw, true) / 32),
                    .partials = 5};
        return {.instruction_k = 32,
                .chain         = size_t(par.kh * fast::f43_reduction_c(par.c, par.kw, false) / 32),
                .partials      = 5};
    }

    bool publishes_tolerance() const override { return false; }

    size_t get_workspace_size(const Device& dev, const ConvParams& par) const override
    {
        const bool nested = cfg_.nest != 0;
        return Workspace(par, clusters_for(dev, par, nested), nested).total_bytes;
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return launch_cost(
            cfg_, get_launch_params(dev, par), par, launched_kernels(dev, par), dev.cu_count);
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        LaunchParams launch;
        launch.grid = dim3(unsigned(clusters_for(dev, par, cfg_.nest != 0) * cluster_size), 1, 1);
        launch.cluster_size         = dim3(cluster_size, 1, 1);
        launch.block_size           = dim3(num_waves * arch::wave_size, 1, 1);
        launch.dynamic_shared_bytes = lds_bytes(cfg_.bufs);
        return launch;
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna5::cook_toom_f43
