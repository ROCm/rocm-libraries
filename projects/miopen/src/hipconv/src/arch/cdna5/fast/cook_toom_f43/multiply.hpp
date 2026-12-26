#pragma once

// The multiply workgroup of Cook-Toom F(1 × 4, Kh × 3) on CDNA 5: the products of one component
// over one cluster K half, P(16) × V(16) × K(256), from the input components in the cluster
// workspace and the transformed weights.
// Layouts: docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md. Schedule:
// docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Multiply workgroups".

#include "bunnies.hpp"
#include "bunnies_mi400.hpp"
#include "arch/cdna5/fast/cook_toom_f43/trace.hpp"
#include "fast/cook_toom_f43.h"
#include "fast/cook_toom_f43_nested.h"
#include "fast/cook_toom_f43_weights.h"
#include "tdm_desc.h"
#include "types.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipconv::cdna5::cook_toom_f43
{
using arch = bunnies::arch_mi400;
using fast::f43_components;
using fast::f43_taps;
using fast::f43_tile;

inline constexpr int band_p = 16;
// A step of a multiply workgroup covers a row group, up to 3 consecutive filter rows, and reads at
// most band_p + 2 input rows.
inline constexpr int step_rows   = band_p + f43_taps - 1;
inline constexpr int max_kh      = 13;
inline constexpr int max_kw      = 8;
inline constexpr int chunk_c     = 128;
inline constexpr int chunk_steps = chunk_c / fast::f43_c_block;
inline constexpr int multiply_k  = 256;
inline constexpr int group_k     = 128;
inline constexpr int group_k16   = group_k / 16;
inline constexpr int wave_p      = 8;
inline constexpr int wave_k      = 64;
inline constexpr int num_waves   = 8;
// Product buffers: the multiply workgroups store tile t's products while the transform workgroups
// transform tile t - 1's.
inline constexpr int product_bufs = 2;
// The nested scheme stores sub-tile u in buffer u mod 3, so the buffers hold M₀, M₁ and M₁ + M₂
// (fast/cook_toom_f43_nested.h).
inline constexpr int nested_product_bufs = 3;

__host__ __device__ inline int band_rows(int kh)
{
    return band_p + kh - 1;
}
__host__ __device__ inline int row_groups(int kh)
{
    return (kh + f43_taps - 1) / f43_taps;
}
// Elements of one chunk buffer of the workspace: 6 components × C(128) × (P(16) + Kh − 1) input
// rows × V(16).
__host__ __device__ inline int64_t chunk_elements(int kh)
{
    return int64_t{f43_components} * chunk_steps * band_rows(kh) * f43_tile;
}
// Floats of the products of one cluster K half: 6 components × P(16) × K(256) × V(16).
inline constexpr int64_t half_product_floats = int64_t{f43_components} * band_p * multiply_k * 16;

// LDS of a multiply workgroup with B buffers: B input buffers, then B weights buffers per wave
// group. Offsets are in fp16 elements; `size` is in bytes.
template <int B>
struct MultiplyLds
{
    static constexpr int in_buf  = step_rows * f43_tile;
    static constexpr int wei_buf = f43_taps * group_k16 * f43_tile;
    static constexpr int wei     = B * in_buf;
    static constexpr int size    = (B * in_buf + 2 * B * wei_buf) * 2;
    static_assert(size <= int(arch::lds_bytes));
};

// The cluster tiles of one multiply workgroup.
struct MultiplyRun
{
    // The transformed weights of the layer, and its reduction channels (fast::f43_reduction_c).
    const fp16_t* wei;
    int64_t cp;
    // The ring of chunk buffers: the multiply workgroup's chunk s is in buffer s mod num_bufs.
    const fp16_t* chunks;
    int num_bufs;
    // product_bufs buffers of fp32 products, each of both cluster K halves of a cluster tile.
    float* products;
    // Component and cluster K half.
    int i;
    int h;
    // Layer K, filter height, image height and top padding.
    int k;
    int kh;
    int h_img;
    int pad_h;
    // Tiles tile0 + tt × tile_stride for tt in [0, ntiles); tile t is column-tile block
    // t mod vblocks of band ⌊t / vblocks⌋ mod bands in K(512) block ⌊t / (vblocks × bands)⌋.
    int64_t tile0;
    int64_t tile_stride;
    int ntiles;
    int vblocks;
    int bands;
    // Bitmask of the cluster workgroups that receive the input loads of the two multiply workgroups
    // of one component; 0 disables multicast.
    unsigned pair_mask = 0;
};

using mat_a   = arch::matrix<bunnies::fpfmt::e5m10, 16, 32, bunnies::use::A>;
using mat_b   = arch::matrix<bunnies::fpfmt::e5m10, 32, 16, bunnies::use::B>;
using mat_acc = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, bunnies::use::Acc>;
// A wave's accumulators for P(8) × V(16) × K(64): K(16) blocks × output rows.
using rt_acc = bunnies::reg_tile<mat_acc, wave_k / 16, wave_p>;

// Computes and stores the products of every tile of a multiply workgroup in one loop over their
// steps.
//
// All 8 waves call it. Wave 1 calls signal(g) and every wave calls wait(g) for the cluster phases g
// in [0, S + 1], S the multiply workgroup's chunk count, as
// docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Cluster barrier", gives. A tile
// whose K half lies past K takes the same steps without loads, WMMAs or stores. With General false,
// Kh is 3 and cr.kh is ignored.
//
// With Nested, each cluster tile runs as sub-tiles of products 0, 1 and 2 of the nested scheme
// (fast/cook_toom_f43_nested.h), and the multiply workgroup stores M₀, M₁, then M₁ + M₂. With
// idle_last, the weights of this multiply workgroup's component are zero in product 2, and the
// multiply workgroup issues no load or WMMA in that product.
template <int B, bool General, bool Nested = false, typename Signal, typename Wait>
__device__ void
multiply(const MultiplyRun& cr, Signal&& signal, Wait&& wait, bool idle_last = false)
{
    using L = MultiplyLds<B>;
    // Only B = 3 puts a step between the wait on phase k and the signal of phase k + 1.
    //
    // With B = 2 the signal comes first, so B = 2 runs only outside a cluster, as in the unit
    // tests.
    static_assert(B == 2 || B == 3);
    extern __shared__ __align__(16) unsigned char smem[];
    fp16_t* lds = reinterpret_cast<fp16_t*>(smem);

    const int wave = bunnies::wave_id();
    const int rank = __builtin_amdgcn_readfirstlane(wave / 4);
    const int quad = wave % 4;
    const int p0   = quad % 2 * wave_p;
    const int kg16 = quad / 2 * (wave_k / 16); // first K(16) block within the group
    // A tile's steps run over (C(32) block, row group), the row group minor.
    const int kh              = General ? cr.kh : f43_taps;
    const int ng              = row_groups(kh);
    const int brows           = band_rows(kh);
    const int64_t chunk_elems = chunk_elements(kh);
    // Counts per sub-tile, which without Nested is the whole cluster tile.
    constexpr int passes = Nested ? fast::f43_nested_products : 1;
    constexpr int nbufs  = Nested ? nested_product_bufs : product_bufs;
    const int c32s_all   = int(cr.cp / fast::f43_c_block);
    const int c32s       = c32s_all / passes;
    const int cpt        = (c32s + chunk_steps - 1) / chunk_steps;
    const int spt        = c32s * ng;
    const int nsub       = cr.ntiles * passes;
    const int total      = nsub * spt;
    const int S          = nsub * cpt;
    auto group_taps      = [&](int g) { return min(f43_taps, kh - f43_taps * g); };

    const bool in_loader  = wave == 1;
    const bool wei_loader = quad == 0;

    struct TileState
    {
        int kb;
        // Image row of the band's first input row.
        int row0;
        bool active;
        unsigned mask;
    };
    // Sub-tile tt is product tt mod passes of cluster tile ⌊tt / passes⌋.
    auto tile_state = [&](int tt) {
        const int64_t t = cr.tile0 + int64_t{tt / passes} * cr.tile_stride;
        const int band  = int(t / cr.vblocks % cr.bands);
        const int kb    = int(t / cr.vblocks / cr.bands);
        // A pair whose second K half lies past K loads alone.
        const bool pair = kb * 512 + multiply_k < cr.k;
        return TileState{kb,
                         band * band_p - cr.pad_h,
                         kb * 512 + cr.h * multiply_k < cr.k,
                         pair ? cr.pair_mask : 0u};
    };
    // A sub-tile without loads or WMMAs, which stores the previous sub-tile's accumulators.
    auto idle = [&](int tt) { return Nested && idle_last && tt % passes == passes - 1; };

    bunnies::TdmDesc tdm;
    if(in_loader)
        tdm.init(2, f43_tile, f43_tile, f43_tile);
    else if(wei_loader)
    {
        tdm.init(2, group_k16 * f43_tile, group_k16 * f43_tile, int64_t{512 / 16} * f43_tile);
        tdm.set_dim1(group_taps(0), group_taps(0));
    }

    // Position of a step: sub-tile tt, step sl in it, its C(32) block c32 in it and row
    // group g, chunk c, chunk buffer cbuf, LDS buffer buf. Advancing it one step at a time avoids
    // dividing the step index by spt, ng, B and num_bufs.
    struct Pos
    {
        int tt, sl, c32, g, c, cbuf, buf;
    };
    auto advance = [&](Pos& p) {
        p.buf = p.buf == B - 1 ? 0 : p.buf + 1;
        ++p.sl;
        if(++p.g < ng)
            return;
        p.g = 0;
        if(++p.c32 == c32s)
        {
            p.c32 = 0;
            p.sl  = 0;
            ++p.tt;
        }
        if(p.c32 % chunk_steps == 0)
        {
            ++p.c;
            p.cbuf = p.cbuf == cr.num_bufs - 1 ? 0 : p.cbuf + 1;
        }
    };

    // Row group g of t = group_taps(g) filter rows reads band rows 3g to 3g + band_p + t − 2. The
    // TDM load skips the h0 of them above the image and zero-fills those past it.
    int h0          = 0;
    auto group_rows = [&](int row0_band, int g) {
        const int rows  = band_p + group_taps(g) - 1;
        const int row0  = row0_band + f43_taps * g;
        h0              = max(0, -row0);
        const int valid = max(0, min(rows, cr.h_img - row0) - h0);
        tdm.set_dim1(valid, rows - h0);
    };

    // The tile of the step that issue() last loaded, and whether that call loaded anything.
    int iss_tt     = -1;
    TileState iss  = {};
    int64_t wei_tt = 0; // weights tile of iss_tt's step 0
    bool issued    = false;
    auto issue     = [&](const Pos& p) {
        if(p.tt != iss_tt)
        {
            iss_tt = p.tt;
            iss    = tile_state(p.tt);
            // A product's weights follow those of the earlier products within each
            // (K(512) block, component).
            wei_tt = ((int64_t{iss.kb} * f43_components + cr.i) * c32s_all + p.tt % passes * c32s) *
                         kh * (512 / 16) +
                     cr.h * (multiply_k / 16) + rank * group_k16;
            if(in_loader)
            {
                tdm.d1.workgroup_mask = iss.mask;
                if constexpr(!General)
                    group_rows(iss.row0, 0);
            }
        }
        issued = iss.active && !idle(p.tt) && (in_loader || wei_loader);
        if(!iss.active || idle(p.tt))
            return;
        if(in_loader)
        {
            if constexpr(General)
                group_rows(iss.row0, p.g);
            // With one row group, h0 is the same at every step of a tile, so zeroing the rows above
            // the image in each buffer at the tile's first steps suffices.
            if(h0 > 0 && (General || p.sl < B))
            {
                auto* dst = reinterpret_cast<bunnies::int32x4*>(lds + p.buf * L::in_buf);
                for(int e = bunnies::lane_id(); e < h0 * f43_tile / 8; e += arch::wave_size)
                    dst[e] = bunnies::int32x4{};
                llvm_amdgcn_s_wait_dscnt(0);
            }
            const auto* src =
                cr.chunks + int64_t{p.cbuf} * chunk_elems +
                ((cr.i * chunk_steps + p.c32 % chunk_steps) * brows + f43_taps * p.g + h0) *
                    f43_tile;
            tdm.load(reinterpret_cast<uintptr_t>(src),
                     unsigned((p.buf * L::in_buf + h0 * f43_tile) * 2));
        }
        if(wei_loader)
        {
            if constexpr(General)
                tdm.set_dim1(group_taps(p.g), group_taps(p.g));
            const int64_t tile = wei_tt + (p.c32 * kh + f43_taps * p.g) * (512 / 16);
            tdm.load(reinterpret_cast<uintptr_t>(cr.wei + tile * f43_tile),
                     unsigned((L::wei + (rank * B + p.buf) * L::wei_buf) * 2));
        }
    };

    // Phase 0: chunks 0 and 1 are in their buffers.
    if(in_loader)
        signal(0);
    wait(0);
    // nxt is step s + B - 1 of the loop below.
    Pos cur{0, 0, 0, 0, 0, 0, 0};
    Pos nxt = cur;
    for(int s = 0; s < B - 1; ++s)
    {
        if(s < total)
            issue(nxt);
        advance(nxt);
    }
    __builtin_amdgcn_s_wait_tensorcnt(0);
    llvm_amdgcn_s_wait_dscnt(0);
    __syncthreads();

    // The two wave groups run one barrier apart, so one computes while the other loads operands.
    if(rank == 1)
        __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_sched_barrier(0);

    rt_acc acc;
    using rt_a = bunnies::reg_tile<mat_a, wave_k / 16, f43_taps>;
    using rt_b = bunnies::reg_tile<mat_b, 1, wave_p + f43_taps - 1>;
    rt_a a;
    rt_b b;

    // Store each K(16) × V(16) accumulator tile as its first 4 VGPRs of all lanes, then its last 4.
    //
    // Each buffer_store_b128 writes 512 contiguous bytes. Lane l holds column tile l mod 16 and
    // K(8) block ⌊l / 16⌋ of the K(16) block. Each store's offset is a constant: with a per-lane
    // offset per store, the compiler keeps an address per store live across the step loop and
    // spills them.
    //
    // The stores use NT_WB and the output waves read the products back with LU (last use), so L2
    // discards the dirty lines on that read without writing them back to memory.
    float* const dst0 = cr.products +
                        int64_t{cr.h * f43_components + cr.i} * band_p * multiply_k * 16 +
                        (p0 * (multiply_k / 16) + rank * group_k16 + kg16) * 256;
    const uint32_t lane_bytes = bunnies::lane_id() * 16;
    // Clauses of 2 stores: 1.03× faster than one clause of all 64 on MI455 B0 at C(1024) × K(1024).
    auto store = [&](int tt) {
        float* dst = dst0 + int64_t{tt % nbufs} * 2 * half_product_floats;
        bunnies::buffer_store<16, arch::make_cache_flags<arch::scope::WGP, arch::th::NT_WB>(), 2>(
            arch::make_buffer(dst, half_product_floats), acc, [&](int, int, int k, int) {
            return lane_bytes + k % 8 / 4 * 512;
        }, [](int k16, int p) { return (p * (multiply_k / 16) + k16) * 1024; });
    };

    int cur_tt     = -1;
    bool cur_live  = false;
    bool prev_live = false;
    bool cur_idle  = false;
    // The step whose WMMAs take a zero accumulator input: 0, or −1 (no step) in product 2, whose
    // WMMAs add to product 1's accumulators.
    int zero_sl = 0;
#pragma nounroll
    for(int s = 0; s < total; ++s)
    {
        const int tt   = cur.tt;
        const int sl   = cur.sl;
        const int taps = group_taps(cur.g);
        if(tt != cur_tt)
        {
            cur_tt    = tt;
            prev_live = cur_live;
            cur_live  = tile_state(tt).active;
            cur_idle  = idle(tt);
            zero_sl   = Nested && tt % passes == passes - 1 ? -1 : 0;
        }
        F43_TRACE(20, s, 0);

        // The operand loads come first; the step's bookkeeping runs while they are in flight.
        //
        // The buffer offsets stay in SGPRs. Added to load_tile's per-lane offsets, they cost a
        // v_mad_u32, which does not issue while the other wave group's WMMAs run (thread trace on
        // gfx1250).
        if(cur_live && !cur_idle)
        {
            fp16_t* wei_lds = lds + L::wei + bunnies::pin_sgpr((rank * B + cur.buf) * L::wei_buf);
            fp16_t* in_lds  = lds + bunnies::pin_sgpr(cur.buf * L::in_buf);
            bunnies::load_tile<arch::ds_load_b128>(a, wei_lds, [&](int k16, int kh, int k, int c) {
                return (kh * group_k16 + kg16 + k16) * f43_tile + fast::f43_tile_offset(k, c);
            });
            bunnies::load_tile<arch::ds_load_b128>(b, in_lds, [&](int, int r, int c, int v) {
                return (p0 + r) * f43_tile + fast::f43_tile_offset(v, c);
            });
        }

        // Signal phase k + 1 at the top of chunk k's last step, once the loads of chunk k have
        // completed.
        if(in_loader && cur.g == ng - 1 &&
           (cur.c32 % chunk_steps == chunk_steps - 1 || cur.c32 == c32s - 1))
            signal(cur.c + 1);
        // Wait on phase k − 1 before the first load of chunk k ≥ 2; at the end of the steps, k = S.
        if(s + B - 1 <= total && nxt.g == 0 && nxt.c32 % chunk_steps == 0 && nxt.c >= 2)
            wait(nxt.c - 1);
        // Store sub-tile tt − 1's products at step 0 of sub-tile tt, and release them at step 1,
        // before the signal that ends sub-tile tt's first chunk.
        if(sl == 0 && prev_live)
            store(tt - 1);
        if(sl == 1 && prev_live)
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "cluster");
        // issue(s + B - 1) overwrites buffer (s - 1) mod B. The other wave group's reads of it in
        // step s - 1 ended at the barrier that opens step s.
        if(s + B - 1 < total)
            issue(nxt);
        else
            issued = false;
        advance(cur);
        advance(nxt);

        // Step s + 1's operands land before the barrier that ends this step's WMMAs.
        //
        // That barrier precedes the other wave group's memory phase. Later loads stay in flight. A
        // wave that issued no TDM load has none outstanding.
        if(issued && B > 2)
            __builtin_amdgcn_s_wait_tensorcnt(B - 2);
        else
            __builtin_amdgcn_s_wait_tensorcnt(0);
        F43_TRACE(25, s, 0);
        // Unconditional: under cur_live, the compiler assumes the loads are outstanding at the next
        // step and inserts a wait before each of that step's loads.
        llvm_amdgcn_s_wait_dscnt(0);
        F43_TRACE(24, s, 0);

        // The compute phase holds only WMMAs; see
        // docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Multiply workgroups".
        if(cur_live && !cur_idle)
        {
            // The WMMA chain over the Taps filter rows of the row group.
            auto chain = [&]<int Taps>() {
                // Block (kh, p) is input row p + kh: a view of b with row stride 1.
                bunnies::reg_tile_base<mat_b, Taps, wave_p, 1> window{&b.block(0, 0)};
                auto wa = a.template sub<wave_k / 16, Taps>(0, 0);
                // A sub-tile's first step passes zero as C, except in product 2.
                //
                // Only the Nested instantiations use zero_sl: a lambda that captures it adds 5
                // s_set_vgpr_msb to the WMMA chains of the other General instantiations.
                bool first = sl == 0;
                if constexpr(Nested)
                    first = sl == zero_sl;
                if(first) [[unlikely]]
                {
                    __builtin_amdgcn_s_setprio(1);
                    __builtin_amdgcn_s_barrier();
                    __builtin_amdgcn_sched_barrier(0);
                    F43_TRACE(21, s, 0);
                    bunnies::mma<bunnies::walk_order::linear, bunnies::reuse_priority::c>(
                        acc, wa, window);
                    __builtin_amdgcn_sched_barrier(0);
                    __builtin_amdgcn_s_barrier_signal(-1);
                }
                else
                {
                    __builtin_amdgcn_s_setprio(1);
                    __builtin_amdgcn_s_barrier();
                    __builtin_amdgcn_sched_barrier(0);
                    F43_TRACE(21, s, 0);
                    bunnies::mma<bunnies::walk_order::gray, bunnies::reuse_priority::c>(
                        acc, wa, window, acc);
                    __builtin_amdgcn_sched_barrier(0);
                    __builtin_amdgcn_s_barrier_signal(-1);
                }
            };
            if(!General || taps == f43_taps)
                chain.template operator()<f43_taps>();
            else if(taps == 2)
                chain.template operator()<2>();
            else
                chain.template operator()<1>();
            __builtin_amdgcn_s_setprio(0);
        }
        else
        {
            __builtin_amdgcn_s_barrier();
            __builtin_amdgcn_s_barrier_signal(-1);
        }
        F43_TRACE(22, s, 0);
        __builtin_amdgcn_s_barrier_wait(-1);
        __builtin_amdgcn_sched_barrier(0);
        F43_TRACE(23, s, 0);
    }
    if(rank == 0)
        __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_sched_barrier(0);

    // The last sub-tile's products precede the signal of phase S + 1.
    if(cur_live)
    {
        store(nsub - 1);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "cluster");
    }
    __syncthreads();
    wait(S);
    __syncthreads();
    if(in_loader)
        signal(S + 1);
    wait(S + 1);
}

} // namespace hipconv::cdna5::cook_toom_f43
