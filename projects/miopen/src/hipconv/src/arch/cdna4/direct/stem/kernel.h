#pragma once

// Conv2d fprop over fewer than 16 input channels (the stem of an image network) on CDNA 4.
//
// An implicit GEMM: M is the filters, held in VGPRs for the whole kernel; N is the output
// pixels, read from LDS; K is the filter window over the channels, each pixel padded to a
// multiple of four.
// A persistent workgroup walks tiles of th output rows by tw pixels as two groups of four waves
// half a step apart, so that one group's MFMAs run while the other stores Y and loads X.

#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "tile.h"
#include "direct_conv_kernel.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "mfma_flops.h"
#include "input_type_dispatch.h"
#include "resident_waves.h"
#include "stem_phase.h"
#include "types.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>

namespace hipconv::cdna4::stem
{
using namespace hipconv;
using namespace hipconv::stem;

// Whether cfg runs par. The family gate (is_applicable) has already taken the types and layout.
inline bool is_valid_config(const ConvParams& par, const Config& cfg)
{
    if(par.c != cfg.c || par.kh != cfg.kh || par.kw != cfg.kw)
        return false;
    if(par.stride_h != cfg.stride || par.stride_w != cfg.stride)
        return false;
    // grid.y = ceil(K / kch()) must stay within 65,535, which also keeps the int Y offsets below
    // 2^31.
    if(par.k > 65535 * cfg.kch())
        return false;
    // Split waves pay off where k fits their one slice.
    if(cfg.ws > 1 && par.k > cfg.kch())
        return false;
    // X and Y offsets are ints, and the masked-store sentinel must lie past every Y descriptor.
    // A tile's X offsets reach past its image by its padding, window and overhang, and a step
    // advances by up to one image before it wraps.
    // The bounds divide rather than multiply, so no product of the int fields can overflow.
    const int64_t img_rows = par.h + 2 * static_cast<int64_t>(par.pad_h);
    const int64_t xrow_bytes =
        (par.w + 2 * static_cast<int64_t>(par.pad_w) + cfg.stride * cfg.tw + cfg.kw) * cfg.c * 2;
    const int64_t rows = MAX_X_BYTES / xrow_bytes - cfg.stride * cfg.th - cfg.kh;
    if(rows < img_rows || (static_cast<int64_t>(par.n) + 1) > rows / img_rows)
        return false;
    const int64_t fbytes = static_cast<int64_t>(par.k) * par.kh * par.kw * par.c * 2;
    return static_cast<int64_t>(par.q) * par.k <= MAX_X_BYTES / (2 * cfg.th) &&
           fbytes <= MAX_X_BYTES;
}

inline int tile_count(const Config& cfg, const ConvParams& par)
{
    const TileGrid t = tile_grid(cfg, par);
    return static_cast<int>(par.n * t.pt * t.qt);
}

inline LaunchParams get_launch_params(const Config& cfg, const Device& dev, const ConvParams& par)
{
    LaunchParams lp;
    // Each workgroup walks two tiles a step, one per group.
    const int blocks = std::max(1, std::min((tile_count(cfg, par) + 1) / 2, dev.cu_count));
    lp.grid          = dim3(blocks, (par.k + cfg.kch() - 1) / cfg.kch());
    lp.block_size    = dim3(THREADS);
    return lp;
}

// The launch's single pass. Each workgroup loads its A operand of filters once. Each tile then
// stages rh() input rows of cpr() 16-byte chunks, runs 4 / ws × kt × steps() MFMAs per 16 output
// pixels and stores its outputs.
//
// The loads go through one descriptor over all of X, so a tile row above or below its image
// reads the neighbouring image; only rows before the first image or past the last read nothing.
// An A operand element past kh, kw, C or K loads filter element 0. `resources` are the
// kernel's compiled registers and LDS, from the kernel resource table (docs/kernel-resources.md).
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              int cu_count,
                              const KernelResources* resources)
{
    const LaunchParams lp       = get_launch_params(cfg, Device{nullptr, cu_count}, par);
    const auto [qt, pt, qf, pf] = tile_grid(cfg, par);

    // The kernel's run() makes one pass() over all tiles, or with split_edges one over the
    // interior tiles and one over each partial edge.
    double executed = 0;
    if(cfg.split_edges)
    {
        executed = executed_tiles(par.n * qf * pf, lp.grid.x);
        if(par.q % cfg.tw)
            executed += executed_tiles(par.n * pt, lp.grid.x);
        if(par.p % cfg.th)
            executed += executed_tiles(par.n * qf, lp.grid.x);
    }
    else
        executed = executed_tiles(par.n * qt * pt, lp.grid.x);

    // Tile row oy of image n stages rows n × H + oy × th × stride − pad_h + r of X, for r in
    // [0, rh()); count those inside X.
    const int64_t x_rows = static_cast<int64_t>(par.n) * par.h;
    double rows          = 0;
    for(int64_t oy = 0; oy < pt; ++oy)
    {
        const int64_t top = oy * cfg.th * cfg.stride - par.pad_h;
        const auto live = [&](int64_t first) { return overlap<int64_t>(first, cfg.rh(), x_rows); };
        rows += par.n == 1 ? live(top)
                           : live(top) + live(x_rows - par.h + top) +
                                 static_cast<double>(par.n - 2) * cfg.rh();
    }

    const double mfmas =
        executed * lp.grid.y * 4 / cfg.ws * cfg.kt * cfg.steps() * cfg.th * cfg.tw / 16;
    PassCost conv      = conv_pass(lp, resources, cu_count);
    conv.tasks         = static_cast<std::uint64_t>(tile_count(cfg, par)) * lp.grid.y;
    conv.matrix_flops  = mfmas * MFMA_16X16X32.flops;
    conv.matrix_cycles = mfmas * MFMA_16X16X32.cycles;
    conv.bytes_read =
        lp.grid.y * (rows * qt * cfg.cpr() * 16.0 + 2.0 * lp.grid.x * cfg.kch() * cfg.redp());
    conv.bytes_written = result_bytes(par);
    LaunchCost cost;
    cost.add(conv);
    return cost;
}

template <int NE, int NU, typename UT>
struct Px
{
    UT v[NE][NU];
    bool ok[NE];
};

// RAG: k is off a multiple of 8, its own kernel so that the stores it adds leave the rest's code
// alone. DGRAD: a dgrad's stride phase, likewise its own.
template <Config cfg, typename T, bool RAG, bool DGRAD>
// flatten: a long reduction's weight load_tile would otherwise stay a call, spilling to scratch.
__global__ __launch_bounds__(THREADS) __attribute__((flatten)) void conv2d_stem_cdna4(
    const T* x,
    const T* __restrict__ w,
    T* __restrict__ y,
    std::conditional_t<DGRAD, StemDgradPars, StemPars> s)
{
    using arch = bunnies::arch_cdna4;
    using bunnies::use;
    constexpr bunnies::fpfmt FMT =
        std::is_same_v<T, bf16_t> ? bunnies::fpfmt::e8m7 : bunnies::fpfmt::e5m10;
    using mat_a      = arch::matrix<FMT, 16, 32, use::A>;
    using mat_b      = arch::matrix<FMT, 32, 16, use::B>;
    using mat_c      = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, use::Acc>;
    using mat_y      = arch::matrix<FMT, 16, 16, use::Acc>;
    using t8         = typename mat_a::storage_t;
    using t4         = typename mat_y::storage_t;
    constexpr int SH = cfg.stride, TH = cfg.th, KT = cfg.kt, KCH = cfg.kch(), STEPS = cfg.steps();
    constexpr int KWCP = cfg.kwcp(), WIN = cfg.win(), ROW = cfg.row(), RH = cfg.rh();
    constexpr int CPR = cfg.cpr(), DPW = cfg.dtl_per_wave(), NS = cfg.stores(), NE = cfg.repacks();
    constexpr int C = cfg.c, CP = cfg.cp(), TW = cfg.tw, XSH = cfg.xs_halves();
    constexpr int OOB = 0x7fffffff;
    // A pixel's 16-byte B reads stay whole when a pixel step is a multiple of eight halves.
    constexpr int CS = cfg.cs, IDLE = XSH - round_up(CP, 8);
    constexpr bool B128 = SH * (CS ? CS : CP) % 8 == 0;
    constexpr int BG    = STEPS <= 8 ? STEPS : 7;

    // readfirstlane: the group is wave-uniform. Without it the tile coordinates and buffer
    // descriptors look divergent and every buffer op is wrapped in a waterfall loop.
    const int grp = __builtin_amdgcn_readfirstlane(threadIdx.x / GROUP_THREADS);
    const int tid = threadIdx.x % GROUP_THREADS, lane = bunnies::lane_id();
    // The ys swizzle spans a pixel's 4-filter units: all 16 under KCH 64 or more.
    constexpr int SWZ = std::min(16, cfg.kch() / 4) - 1;
    const int wave    = bunnies::wave_id() % (GROUP_THREADS / WAVE_SIZE);

    __shared__ __attribute__((aligned(16))) T xs_all[2][XSH];
    // Distinct arrays, so every access names one: the staging ring of raw input rows.
    __shared__ __attribute__((aligned(16))) T stg_0[2][cfg.stage_halves()];
    __shared__ __attribute__((aligned(16))) T stg_1[2][cfg.stage_halves()];
    __shared__ __attribute__((aligned(16))) T stg_2[2][cfg.stage_halves()];
    __shared__ __attribute__((aligned(16))) T ys_all[2][TH * TW * KCH];
    T* const xs = xs_all[grp];
    T* const ys = ys_all[grp];

    // The filters, [k][kh][kw][c] in memory, straight into the A operands: tile (kt, st) holds
    // filters k_base + 16 kt + row at reduction index r = 32 st + col = ky * kwcp + kx * CP + c,
    // and the slots past kh, kw, C or k stay zero.
    constexpr int WS = cfg.ws;
    const int k_base = blockIdx.y * KCH + wave / WS * KT * 16;
    bunnies::reg_tile<mat_a, KT, STEPS> a{};
    auto tap = [](int st, int col) {
        const int r = st * 32 + col;
        if constexpr(CS)
            return std::array<int, 3>{r % CS / C, r / CS, r % CS % C};
        return std::array<int, 3>{r / KWCP, r % KWCP / CP, r % KWCP % CP};
    };
    // Every slot loads, a missing tap's from offset 0, and is zeroed after: a load under a branch
    // per slot would serialize their latencies. Element by element, not load_tile: its 2-byte
    // stores into the middle of a block keep the tile out of registers, in scratch.
#pragma unroll
    for(int kt = 0; kt < KT; ++kt)
#pragma unroll
        for(int st = 0; st < STEPS; ++st)
#pragma unroll
            for(int e = 0; e < mat_a::num_items; ++e)
            {
                const auto rc          = mat_a::map({lane, e});
                const auto [ky, kx, c] = tap(st, rc[1]);
                const int k            = k_base + kt * 16 + rc[0];
                if constexpr(DGRAD)
                {
                    const bool live = k < s.k && c < C && ky < s.nky && kx < s.nkx;
                    const T v =
                        w[live ? ((c * s.fkh + s.ky0 + s.kys * ky) * s.fkw + s.kx0 + s.kxs * kx) *
                                         s.k +
                                     k
                               : 0];
                    a.block(kt, st).data[e] = live ? v : T(0);
                }
                else
                {
                    const bool live = k < s.k && ky < cfg.kh && kx < cfg.kw && c < C;
                    const T v = w[live ? k * cfg.kh * cfg.kw * C + (ky * cfg.kw + kx) * C + c : 0];
                    a.block(kt, st).data[e] = live ? v : T(0);
                }
            }

    const int img_bytes = s.h * s.w * C * 2;
    // Staging load m of a tile is issued by every wave and fills chunks (wave + 4m) * 64 + lane.
    int roff[DPW], coff[DPW];
    bool slive[DPW];
#pragma unroll
    for(int m = 0; m < DPW; ++m)
    {
        const int e = (wave + 4 * m) * 64 + lane;
        slive[m]    = e < RH * CPR;
        roff[m]     = slive[m] ? (e / CPR) * s.w * C * 2 : 0;
        coff[m]     = slive[m] ? (e % CPR) * 16 : 0;
    }
    // One descriptor for all of x, its base rounded down to 16 bytes as a load to LDS needs.
    // Rows that cross into a neighbouring image are zeroed by the repack.
    const int rem0    = static_cast<int>(reinterpret_cast<uintptr_t>(x) & 15);
    const uint64_t xa = reinterpret_cast<uint64_t>(x) - rem0;
    const arch::buffer_t xr =
        arch::make_buffer(reinterpret_cast<const char*>(xa),
                          (rem0 + static_cast<int64_t>(s.n) * img_bytes + 15) & ~15);
    struct Org
    {
        int iy0, ix0, base;
        bool valid;
    };
    auto origin = [&](const TC& c) __attribute__((always_inline))
    {
        const bool valid = c.n < s.n;
        return Org{c.iy0, c.ix0, valid ? c.xb : 0, valid};
    };
    // An asynchronous load to LDS is outside the waitcnt pass, which would otherwise hold every
    // LDS access it cannot prove apart behind it; s_wait_asyncmark and the barrier order the load.
    auto fetch = [&](const T* stg, const TC& c) __attribute__((always_inline))
    {
        const Org o = origin(c);
#pragma unroll
        for(int m = 0; m < DPW; ++m)
            arch::buffer_load_async_lds<16>::load(
                xr,
                const_cast<T*>(stg) + (wave + 4 * m) * WAVE_SIZE * 8,
                (o.valid & slive[m]) ? ((o.base + roff[m]) & ~15) + coff[m] : OOB,
                0);
    };

    // Repack: pixel (r, xx) of the staged rows to xs[r][xx][CP]; a pixel outside the image is 0.
    // A staged row starts at its offset in x rounded down to 16 bytes, so pixel (r, xx) sits at
    // si0 + ((r's offset + tile base) & 15) / 2 halves into the stage; x offsets are even.
    int pr[NE], pc[NE], loff[NE], si0[NE], rh[NE];
#pragma unroll
    for(int u = 0; u < NE; ++u)
    {
        const int e     = tid + u * GROUP_THREADS;
        const bool live = e < RH * WIN;
        pr[u]           = live ? e / WIN : -(1 << 30); // iy stays negative for an idle lane
        pc[u]           = e % WIN;
        loff[u]         = !live ? IDLE
                          : CS  ? (e % WIN) * CS + (e / WIN) * C
                                : (e / WIN) * ROW + (e % WIN) * CP;
        const int r     = live ? e / WIN : 0;
        si0[u]          = r * CPR * 8 + pc[u] * C;
        rh[u]           = (r * s.w * C * 2 & 15) >> 1;
    }
    // Units of U halves stay aligned in the stage when x's base is aligned to 2U bytes, since
    // a pixel spans C halves, a multiple of U.
    auto repack_read = [&]<int U>(const T* stg, const TC& c) __attribute__((always_inline))
    {
        using UT     = unit_t<U>;
        const Org o  = origin(c);
        const UT* sp = reinterpret_cast<const UT*>(stg);
        const int bh = (o.base & 15) >> 1;
        Px<NE, C / U, UT> px;
#pragma unroll
        for(int u = 0; u < NE; ++u)
        {
            const int si = (si0[u] + ((rh[u] + bh) & 7)) / U;
            const int iy = o.iy0 + pr[u], ix = o.ix0 + pc[u];
            px.ok[u] = o.valid & (static_cast<unsigned>(iy) < static_cast<unsigned>(s.h)) &
                       (static_cast<unsigned>(ix) < static_cast<unsigned>(s.w));
#pragma unroll
            for(int e = 0; e < C / U; ++e)
                px.v[u][e] = sp[si + e];
        }
        return px;
    };

    // Store lanes stride over KCH / 8 chunks per pixel even when k is short of KCH: with fewer,
    // one ds_read_b128 phase spans two pixels that the ys swizzle maps to the same banks.
    const int kb = blockIdx.y * KCH, kn = std::min(KCH, s.k - kb), chunks = KCH / 8;
    int soff[NS], sl[NS], spj[NS];
#pragma unroll
    for(int u = 0; u < NS; ++u)
    {
        const int i = tid + u * GROUP_THREADS, pa = i / chunks, kc = (i % chunks) * 8;
        const int j = pa / TW, px = pa % TW;
        const bool ok = i < TH * TW * chunks && kc < kn;
        soff[u] =
            ok ? (DGRAD ? j * y_row(s) + px * y_px(s) + kc : (j * s.q + px) * s.k + kc) * 2 : OOB;
        sl[u]  = (ok ? pa : 0) * KCH + (kc ^ ((px & SWZ & 14) * 4)) + (px & 1 ? 0x40000000 : 0);
        spj[u] = ok ? px | j << 16 : 0x7fff7fff;
    }
    struct Yt
    {
        arch::buffer_t yr;
        int npx, nrows;
    };
    // An invalid tile gets an empty descriptor, which drops its stores.
    auto ytile = [&]<bool FULL>(const TC& c) __attribute__((always_inline))
    {
        const bool valid = c.n < s.n;
        const int npx    = FULL ? TW : std::min(TW, s.q - c.qt * TW);
        const int nrows  = FULL ? TH : std::min(TH, s.p - c.oy * TH);
        return Yt{arch::make_buffer(y + (valid ? c.yb : 0) + kb,
                                    valid ? nrows * (DGRAD ? y_row(s) : s.q * s.k) : 0),
                  npx,
                  nrows};
    };
    // RAG: a pixel's last chunk stores its filters in 8, 4 and 2 bytes, short of the next pixel.
    auto store1 = [&]<bool FULL>(const Yt& t, int u) __attribute__((always_inline))
    {
        t8 v8 = *reinterpret_cast<const t8*>(&ys[sl[u] & 0x3fffffff]);
        if(sl[u] & 0x40000000)
            v8 = __builtin_shufflevector(v8, v8, 4, 5, 6, 7, 0, 1, 2, 3);
        int off = soff[u];
        if constexpr(!FULL)
            off = (spj[u] & 0xffff) < t.npx && (spj[u] >> 16) < t.nrows ? off : OOB;
        if constexpr(RAG)
        {
            const int nv = kn - ((tid + u * GROUP_THREADS) % chunks) * 8;
            if(nv > 0 && nv < 8)
            {
                const auto w = __builtin_bit_cast(std::array<uint32_t, 4>, v8);
                // Unsigned: past OOB the offset stays out of range, without signed overflow.
                const uint32_t uoff = off;
                if(nv & 4)
                {
                    uint32_t lo[2] = {w[0], w[1]};
                    arch::buffer_store<8, 2>::store(t.yr, lo, off, 0);
                }
                if(nv & 2)
                {
                    uint32_t mid = nv & 4 ? w[2] : w[0];
                    arch::buffer_store<4, 2>::store(
                        t.yr, &mid, static_cast<int>(uoff + (nv & 4) * 2), 0);
                }
                if(nv & 1)
                {
                    // Filter nv - 1, the low half of word (nv - 1) / 2.
                    const uint32_t hw = nv == 1 ? w[0] : nv == 3 ? w[1] : nv == 5 ? w[2] : w[3];
                    uint16_t h        = static_cast<uint16_t>(hw);
                    arch::buffer_store<2, 2>::store(
                        t.yr, &h, static_cast<int>(uoff + (nv - 1) * 2), 0);
                }
                return;
            }
        }
        // Nontemporal: Y is not read back.
        arch::buffer_store<16, 2>::store(t.yr, &v8, off, 0);
    };

    // The converts and ys writes of block jg go between block jg + 1's MFMAs: right after their own
    // chain they would wait out the MFMA latency in s_nops.
    auto compute = [&]() __attribute__((always_inline))
    {
        mat_c accp[KT];
        int ysp    = 0;
        auto drain = [&](int yo) __attribute__((always_inline))
        {
#pragma unroll
            for(int kt = 0; kt < KT; ++kt)
            {
                const int kl = wave / WS * KT * 16 + kt * 16 + (lane / 16) * 4;
                // 8-byte unit u of pixel px lives at u ^ (px & 15): one write phase's 16 pixels hit
                // distinct banks.
                mat_y out;
                arch::matrix_cast(out, accp[kt]);
                *reinterpret_cast<t4*>(&ys[yo + (((kl / 4) ^ (lane % 16 & SWZ)) * 4)]) = out.data;
            }
        };
#pragma unroll
        for(int jw = 0; jw < TH * TW / 16 / WS; ++jw)
        {
            const int jg = jw * WS + wave % WS;
            const int j = jg / (TW / 16), lx = (jg % (TW / 16)) * 16 + lane % 16;
            mat_b bb[STEPS];
            auto load_b = [&](int st) __attribute__((always_inline))
            {
                // Output row j reads input rows j * SH + ky.
                const int r = st * 32 + (lane / 16) * 8;
                const T* p  = CS ? &xs[lx * SH * CS + r]
                                 : &xs[(j * SH + r / KWCP) * ROW + lx * SH * CP + r % KWCP];
                if constexpr(B128)
                    bb[st].data = *reinterpret_cast<const t8*>(p);
                else
                {
                    const t4 l4 = *reinterpret_cast<const t4*>(p),
                             h4 = *reinterpret_cast<const t4*>(p + 4);
                    bb[st].data = t8{l4[0], l4[1], l4[2], l4[3], h4[0], h4[1], h4[2], h4[3]};
                }
            };
            mat_c acc[KT];
#pragma unroll
            for(int kt = 0; kt < KT; ++kt)
                acc[kt].data = {};
#pragma unroll
            for(int st = 0; st < BG; ++st)
                load_b(st);
            // A long reduction runs in chunks of BG steps, each loading the next one's B, which
            // bounds the B registers to two chunks.
            bunnies::static_unroll<(STEPS + BG - 1) / BG>([&](
                auto g) __attribute__((always_inline)) {
                constexpr int s0 = g * BG, s1 = std::min(s0 + BG, STEPS);
#pragma unroll
                for(int st = s1; st < std::min(s1 + BG, STEPS); ++st)
                    load_b(st);
#pragma unroll
                for(int kt = 0; kt < KT; ++kt)
#pragma unroll
                    for(int st = s0; st < s1; ++st)
                        arch::mma<>::wmma(acc[kt], a.block(kt, st), bb[st], acc[kt]);
                if(s0 == 0 && jw > 0)
                {
                    drain(ysp);
#pragma unroll
                    for(int m = 0; m < KT * (s1 - s0); ++m)
                    {
                        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // an MFMA
                        if(m < 2 * KT)
                            __builtin_amdgcn_sched_group_barrier(0x002, 1, 0); // a convert
                        if(m < KT)
                            __builtin_amdgcn_sched_group_barrier(0x200, 1, 0); // a ys write
                    }
                }
                if constexpr(BG < STEPS)
                    __builtin_amdgcn_sched_barrier(0);
            });
#pragma unroll
            for(int kt = 0; kt < KT; ++kt)
                accp[kt] = acc[kt];
            ysp = (j * TW + lx) * KCH;
        }
        drain(ysp);
    };

    for(int i = tid; i < XSH / 2; i += GROUP_THREADS)
        reinterpret_cast<uint32_t*>(xs)[i] = 0;

    const int V = 2 * static_cast<int>(gridDim.x), v0 = 2 * static_cast<int>(blockIdx.x);

    // One pass over tiles qt0 + [0, nq) by oy0 + [0, np) of every image; group grp of block b
    // walks tiles 2b + grp, stepping by twice the grid. FULL: no tile reaches past the output, so
    // the stores take no bounds.
    auto pass = [&]<bool FULL, int U>(int qt0, int nq, int oy0, int np)
        __attribute__((always_inline))
    {
        using UT         = unit_t<U>;
        constexpr int NU = C / U;
        UT* const xd     = reinterpret_cast<UT*>(xs);
        const int tiles  = s.n * np * nq;
        if(tiles == 0)
            return;
        // Unit moves: one tile right, one tile row down, one image on.
        const TC Q{1, 0, 0, 0, TW * SH, TW * SH * C * 2, DGRAD ? TW * y_px(s) : TW * s.k};
        const TC O{0,
                   1,
                   0,
                   TH * SH,
                   0,
                   TH * SH * s.w * C * 2,
                   DGRAD ? static_cast<int64_t>(TH) * y_row(s)
                         : static_cast<int64_t>(TH) * s.q * s.k};
        const TC N{
            0, 0, 1, 0, 0, img_bytes, DGRAD ? y_img(s) : static_cast<int64_t>(s.p) * s.q * s.k};
        const int qe = qt0 + nq, pe = oy0 + np;
        const TC dv = Q * (V % nq) + O * (V / nq % np) + N * (V / nq / np);
        const TC wq = O + Q * -nq, wo = N + O * -np;
        auto adv = [&](TC c) __attribute__((always_inline))
        {
            c = c + dv;
            if(c.qt >= qe)
                c = c + wq;
            if(c.oy >= pe)
                c = c + wo;
            return c;
        };

        // Both groups run group 0's step count so that their barriers pair up.
        const int nit = v0 < tiles ? (tiles - v0 + V - 1) / V : 0;
        const int vg  = v0 + grp;
        const TC base{0, 0, 0, -s.pad_h, -s.pad_w, rem0 - (s.pad_h * s.w + s.pad_w) * C * 2, 0};
        TC cc = base + Q * (qt0 + vg % nq) + O * (oy0 + vg / nq % np) + N * (vg / nq / np);
        if(vg >= tiles)
            cc.n = s.n; // past the end: loads read zeros and stores are dropped
        TC cn = adv(cc), cf = adv(cn);

        // Prologue: tile 0 into xs, and tiles 1 and 2 staged.
        fetch(stg_0[grp], cc);
        fetch(stg_1[grp], cn);
        arch::s_wait_vmcnt<0>();
        phase_barrier();
        {
            const auto px = repack_read.template operator()<U>(stg_0[grp], cc);
#pragma unroll
            for(int u = 0; u < NE; ++u)
#pragma unroll
                for(int e = 0; e < NU; ++e)
                    xd[loff[u] / U + e] = px.ok[u] ? px.v[u][e] : UT(0);
        }
        if(2 < nit)
            fetch(stg_2[grp], cf);
        arch::async_mark();
        phase_barrier(); // xs holds tile 0 before group 0's first compute()
        if(grp == 1)
            phase_barrier(); // group 1 runs half a step behind

        // Step i: the compute phase runs the MFMAs of tile i. The memory phase repacks tile i + 1
        // from stage (i + 1) % 3, stages tile i + 3 into stage i % 3 and stores tile i, the
        // repack's VALU and LDS writes spread between the stores. Tile i + 3 takes tile i's slot.
        // The ring index is a constant in each of the three unrolled steps, so the ring lives in
        // registers and nothing rotates.
        TC ring[3]               = {cc, cn, cf};
        const T* const stages[3] = {stg_0[grp], stg_1[grp], stg_2[grp]};
        // live: tile i + 3 is in the pass, so step i stages it.
        auto step = [&]<int I>(std::integral_constant<int, I>, bool live)
            __attribute__((always_inline))
        {
            if(grp == 0)
                __builtin_amdgcn_s_setprio(1);
            compute();
            __builtin_amdgcn_s_setprio(0);
            phase_barrier();
            const TC nf = adv(ring[(I + 2) % 3]);
            const Yt t  = ytile.template operator()<FULL>(ring[I]);
            const auto px =
                repack_read.template operator()<U>(stages[(I + 1) % 3], ring[(I + 1) % 3]);
            if(live)
                fetch(stages[I], nf);
            constexpr int NW = NE * NU, PER = (NW + NS - 1) / NS;
#pragma unroll
            for(int u = 0; u < NS; ++u)
            {
                store1.template operator()<FULL>(t, u);
#pragma unroll
                for(int w = u * PER; w < (u + 1) * PER && w < NW; ++w)
                    xd[loff[w / NU] / U + w % NU] = px.ok[w / NU] ? px.v[w / NU][w % NU] : UT(0);
                __builtin_amdgcn_sched_group_barrier(0x040, 1, 0);   // a store
                __builtin_amdgcn_sched_group_barrier(0x002, 4, 0);   // VALU
                __builtin_amdgcn_sched_group_barrier(0x200, PER, 0); // its share of the repack
            }
            // This wave's staging loads of tile i + 2 are in; the barrier publishes the group's.
            // The compiler derives the vmcnt: clang may issue a staging load after a store.
            arch::async_mark();
            arch::s_wait_asyncmark<1>();
            ring[I] = nf;
            phase_barrier();
        };
        // Every step of this loop stages a tile in the pass, so its fetch needs no test.
        int it = 0;
#pragma unroll 1
        for(; it + 6 <= nit; it += 3)
            bunnies::static_unroll<3>([&](auto i) { step(i, true); });
        bunnies::static_unroll<5>([&](auto i) {
            if(it + i < nit)
                step(std::integral_constant<int, i % 3>{}, it + i + 3 < nit);
        });
        if(grp == 0)
            phase_barrier();
    };
    auto run = [&]<int U>() __attribute__((always_inline))
    {
        const int qf = s.q / TW, pf = s.p / TH;
        if constexpr(cfg.split_edges)
        {
            // Interior tiles, then the right column and the bottom row that the tiles overhang.
            pass.template operator()<true, U>(0, qf, 0, pf);
            if(s.q % TW)
                pass.template operator()<false, U>(qf, 1, 0, (s.p + TH - 1) / TH);
            if(s.p % TH)
                pass.template operator()<false, U>(0, qf, pf, 1);
        }
        else if(s.q % TW == 0 && s.p % TH == 0)
            pass.template operator()<true, U>(0, qf, 0, pf);
        else
            pass.template operator()<false, U>(0, (s.q + TW - 1) / TW, 0, (s.p + TH - 1) / TH);
    };
    // The widest unit that divides C, when x's base is aligned to it.
    constexpr int UW = C % 4 == 0 && CS % 4 == 0 ? 4 : C % 2 == 0 && CS % 2 == 0 ? 2 : 1;
    if constexpr(UW > 1)
        if(rem0 % (2 * UW) == 0)
            return run.template operator()<UW>();
    run.template operator()<1>();
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device& dev,
                 const ConvParams& layer,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* /*workspace*/,
                 hipStream_t stream)
{
    const bool rag    = phase_view(layer).k % 8 != 0;
    const bool dgrad  = layer.direction == Direction::Dgrad;
    auto typed_launch = [&]<DataType DT>() {
        using T  = ToType<DT>;
        auto run = [&]<bool DGRAD>() {
            using Pars        = std::conditional_t<DGRAD, StemDgradPars, StemPars>;
            const auto kernel = rag ? conv2d_stem_cdna4<cfg, T, true, DGRAD>
                                    : conv2d_stem_cdna4<cfg, T, false, DGRAD>;
            // A dgrad's stride phases, each into its interleaved rows and columns of dx.
            const int sy = DGRAD ? layer.stride_h : 1, sx = DGRAD ? layer.stride_w : 1;
            for(int ry = 0; ry < sy; ++ry)
                for(int rx = 0; rx < sx; ++rx)
                {
                    const Pars s = stem_pars(layer, ry, rx);
                    if(s.p <= 0 || s.q <= 0)
                        continue;
                    const dim3 grid =
                        sy * sx == 1 ? lp.grid
                                     : get_launch_params(cfg, dev, phase_view(layer, ry, rx)).grid;
                    T* const y = static_cast<T*>(out) + (DGRAD ? (ry * layer.w + rx) * layer.c : 0);
                    kernel<<<grid, lp.block_size, 0, stream>>>(
                        static_cast<const T*>(in), static_cast<const T*>(wei), y, s);
                }
        };
        if(dgrad)
            run.template operator()<true>();
        else
            run.template operator()<false>();
    };
    dispatch_half_type(layer.input_type, typed_launch);
}

// The kernel launch_impl<cfg> launches on `layer`, once per stride phase of a dgrad.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& layer)
{
    KernelHandles handles;
    const bool rag   = phase_view(layer).k % 8 != 0;
    const bool dgrad = layer.direction == Direction::Dgrad;
    dispatch_half_type(layer.input_type, [&]<DataType DT>() {
        using T      = ToType<DT>;
        handles.main = dgrad ? rag ? kernel_handle(conv2d_stem_cdna4<cfg, T, true, true>)
                                   : kernel_handle(conv2d_stem_cdna4<cfg, T, false, true>)
                       : rag ? kernel_handle(conv2d_stem_cdna4<cfg, T, true, false>)
                             : kernel_handle(conv2d_stem_cdna4<cfg, T, false, false>);
    });
    return handles;
}

// Leaf kernel, one instance per Config.
class Stem_ConvKernel : public DirectConvKernel
{
public:
    constexpr Stem_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "stem";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    bool is_applicable(const Device& /*dev*/, const ConvParams& layer) const override
    {
        return hipconv::stem::is_applicable(layer);
    }

    // Every phase's view fits, and the interleaved dx rows keep the Y offsets in range.
    bool is_valid_config(const Device& /*dev*/, const ConvParams& layer) const override
    {
        if(layer.direction != Direction::Dgrad)
            return cfg_.kh != 2 && stem::is_valid_config(layer, cfg_);
        if(static_cast<int64_t>(layer.stride_h) * layer.w * layer.c > MAX_X_BYTES / (2 * cfg_.th))
            return false;
        // The A operands index the layer's filter, not the view's, in int.
        if(static_cast<int64_t>(layer.k) * layer.kh * layer.kw * layer.c * 2 > MAX_X_BYTES)
            return false;
        for(int ry = 0; ry < layer.stride_h; ++ry)
            for(int rx = 0; rx < layer.stride_w; ++rx)
                if(!stem::is_valid_config(phase_view(layer, ry, rx), cfg_))
                    return false;
        return true;
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& layer) const override
    {
        return stem::get_launch_params(cfg_, dev, phase_view(layer));
    }

    // A dgrad's stride phases are a pass each, over its view.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& layer) const override
    {
        const KernelResources* res = resources_of(launched_kernels(dev, layer).main);
        if(layer.direction != Direction::Dgrad)
            return stem::launch_cost(cfg_, layer, dev.cu_count, res);
        LaunchCost cost;
        for(int ry = 0; ry < layer.stride_h; ++ry)
            for(int rx = 0; rx < layer.stride_w; ++rx)
            {
                const ConvParams v = phase_view(layer, ry, rx);
                if(v.p > 0 && v.q > 0)
                    cost.add(stem::launch_cost(cfg_, v, dev.cu_count, res).pass[0]);
            }
        return cost;
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::stem
