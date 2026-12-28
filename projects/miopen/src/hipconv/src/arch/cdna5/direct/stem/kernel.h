#pragma once

// Conv2d fprop over fewer than 16 input channels (the stem of an image network) on CDNA 5, and
// dgrad over fewer than 16 filters as the fprop over dy.
//
// The GEMM is CDNA 4's (arch/cdna4/direct/stem/kernel.h): M is the filters, held in VGPRs for the
// whole kernel; N is the output pixels, read from LDS; K is the filter window over the channels,
// each pixel padded to a multiple of four. A persistent workgroup walks tiles of th output rows
// by tw pixels as two groups of four waves half a step apart, so that one group's WMMAs run while
// the other moves its data.
//
// On CDNA 5 the tensor data mover moves the data. In each group, wave 0 loads a tile's input rows
// with one TDM load into a ring of three slots, which the group repacks into the B layout; wave 1
// stores the tile's outputs from LDS with one TDM store, which clips at Y's edges. The filters come
// into LDS once, by one TDM load, and from there into the A operands.

#include "bunnies.hpp"
#include "bunnies_mi400.hpp"
#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "direct_conv_kernel.h"
#include "grid_limits.h"
#include "launch_cost.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "stem_phase.h"
#include "tdm_desc.h"
#include "tile.h"
#include "types.h"
#include "wmma_flops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <type_traits>

namespace hipconv::cdna5::stem
{
using namespace hipconv;
using namespace hipconv::stem;

// Whether cfg runs par, a fprop or a dgrad phase's view. The family gate (is_applicable) has
// already taken the types and layout.
inline bool is_valid_config(const ConvParams& par, const Config& cfg)
{
    if(par.c != cfg.c || par.kh != cfg.kh || par.kw != cfg.kw)
        return false;
    if(par.stride_h != cfg.stride || par.stride_w != cfg.stride)
        return false;
    // Split waves pay off where k fits their one slice.
    if(cfg.ws > 1 && par.k > cfg.kch())
        return false;
    // A row of Y is an int stride, and a row of X a 32-bit TDM extent.
    if(static_cast<int64_t>(par.q) * par.k > INT_MAX ||
       static_cast<int64_t>(par.w) * par.c > INT_MAX)
        return false;
    // The tile walk counts in int: the tiles, and past them a step of twice the grid, which
    // get_launch_params bounds by the workgroups the CUs hold, far below 2^20.
    if(par.q > INT_MAX - cfg.tw || par.p > INT_MAX - cfg.th)
        return false;
    // An idle repack lane's input row -2^30 stays negative while every tile's first input row is
    // below 2^30, which h ≤ 2^30 ensures.
    if(par.h > (1 << 30))
        return false;
    const int64_t tiles = static_cast<int64_t>(par.n) *
                          divup(static_cast<int64_t>(par.p), static_cast<int64_t>(cfg.th)) *
                          divup(static_cast<int64_t>(par.q), static_cast<int64_t>(cfg.tw));
    return tiles <= INT_MAX - (int64_t{1} << 21);
}

inline int tile_count(const Config& cfg, const ConvParams& par)
{
    const TileGrid t = tile_grid(cfg, par);
    return static_cast<int>(par.n * t.pt * t.qt);
}

// Workgroups a CU holds of the kernel whose handle is `handle`, by its compiled registers and LDS;
// 1 for a kernel absent from the kernel resource table.
inline int groups_per_cu(const void* handle)
{
    const std::uint32_t waves = compiled_waves_per_simd(OCCUPANCY, resources_of(handle), THREADS);
    return std::max(
        1, static_cast<int>(waves * OCCUPANCY.simds_per_cu / (THREADS / OCCUPANCY.wave_size)));
}

// `handle` is the launched kernel. Each workgroup walks two tiles a step, one per group; where the
// k-blocks fill fewer workgroups than a CU holds, the grid widens so that every slot walks tiles
// (docs/algorithms/details/direct/cdna5/stem.md, "Grid").
inline LaunchParams
get_launch_params(const Config& cfg, const Device& dev, const ConvParams& par, const void* handle)
{
    LaunchParams lp;
    const int64_t kblocks = divup(static_cast<int64_t>(par.k), static_cast<int64_t>(cfg.kch()));
    const int64_t per_cu  = std::max<int64_t>(1, groups_per_cu(handle) / kblocks);
    const int64_t blocks  = std::max<int64_t>(
        1, std::min<int64_t>((tile_count(cfg, par) + 1) / 2, dev.cu_count * per_cu));
    lp.grid       = dim3(static_cast<unsigned>(blocks), grid_extent(kblocks));
    lp.block_size = dim3(THREADS);
    return lp;
}

// The reduction order of a config whose B reads are 8 bytes (ds_load_2addr_b64): which reduction
// quad (4 rows) each WMMA K quad takes, pairing the quads two half-waves read in one 32-lane phase
// at offsets 128 bytes apart modulo 256 where it can (docs/algorithms/details/direct/cdna5/stem.md,
// "Reduction order of 8-byte B reads").
template <Config cfg>
struct QuadOrder
{
    static constexpr int NQ = cfg.redp() / 4;
    // Quads per filter row, and the rows: a column layout's reduction is one row.
    static constexpr int KWQ = cfg.cs ? NQ : cfg.kwcp() / 4, NR = (NQ + KWQ - 1) / KWQ;
    // LDS halves from a pixel's B base to reduction quad q, in a pixel-major row or a column: a
    // planar row's B reads are 16 bytes and never reorder.
    static constexpr int off(int q) { return cfg.cs ? 4 * q : q / KWQ * cfg.row() + 4 * (q % KWQ); }
    static constexpr bool good(int a, int b) { return ((off(b) - off(a)) % 128 + 128) % 128 == 64; }

    short q[NQ > 0 ? NQ : 1]{};
    bool reordered = false;

    constexpr QuadOrder()
    {
        for(int i = 0; i < NQ; ++i)
            q[i] = static_cast<short>(i);
        if(cfg.b128())
            return; // 16-byte B reads: a half-wave's phase is its own
        // Candidate steps between paired quads, (rows, quads), most pairs first.
        constexpr int ND = NR * (2 * KWQ - 1);
        int dk[ND]{}, dx[ND]{}, cnt[ND]{}, nd = 0;
        for(int k = 0; k < NR; ++k)
            for(int x = 1 - KWQ; x < KWQ; ++x)
            {
                if(k == 0 && x <= 0)
                    continue;
                int n = 0;
                for(int a = 0; a < NQ; ++a)
                {
                    const int ax = a % KWQ + x, b = a + k * KWQ + x;
                    if(ax >= 0 && ax < KWQ && b < NQ && good(a, b))
                        ++n;
                }
                if(n > 0)
                {
                    dk[nd] = k, dx[nd] = x, cnt[nd] = n;
                    ++nd;
                }
            }
        for(int i = 1; i < nd; ++i)
            for(int j = i; j > 0 && cnt[j] > cnt[j - 1]; --j)
            {
                std::swap(dk[j], dk[j - 1]), std::swap(dx[j], dx[j - 1]);
                std::swap(cnt[j], cnt[j - 1]);
            }
        int part[NQ]{};
        for(int i = 0; i < NQ; ++i)
            part[i] = -1;
        for(int i = 0; i < nd; ++i)
            for(int a = 0; a < NQ; ++a)
            {
                const int ax = a % KWQ + dx[i], b = a + dk[i] * KWQ + dx[i];
                if(part[a] < 0 && ax >= 0 && ax < KWQ && b < NQ && part[b] < 0)
                    part[a] = b, part[b] = a;
            }
        // The rest pair in order.
        for(int a = 0, p = -1; a < NQ; ++a)
            if(part[a] < 0)
            {
                if(p < 0)
                    p = a;
                else
                    part[p] = a, part[a] = p, p = -1;
            }
        int ngood = 0, nhead = 0;
        for(int a = 0; a < NQ; ++a)
        {
            ngood += part[a] > a && good(a, part[a]);
            nhead += a % 8 % 4 < 2 && good(a, a + 2);
        }
        if(ngood <= nhead)
            return;
        // Pair i to step i / 4: the lower half-wave's K quads are 0, 1, 4, 5 of a step, the
        // upper's those 2 past.
        for(int a = 0, i = 0; a < NQ; ++a)
            if(part[a] > a)
            {
                const int k = i / 4 * 8 + i % 4 / 2 * 4 + i % 2;
                q[k] = static_cast<short>(a), q[k + 2] = static_cast<short>(part[a]);
                ++i;
            }
        reordered = true;
    }

    constexpr bool permutation() const
    {
        bool seen[NQ > 0 ? NQ : 1]{};
        for(int i = 0; i < NQ; ++i)
        {
            if(q[i] < 0 || q[i] >= NQ || seen[q[i]])
                return false;
            seen[q[i]] = true;
        }
        return true;
    }
};

// DGRAD: a dgrad's stride phase, its own kernel so that the filter indexing it adds leaves
// fprop's code alone.
template <Config cfg, typename T, bool DGRAD>
// flatten: the A operand fill would otherwise stay a call, spilling to scratch.
__global__ __launch_bounds__(THREADS) __attribute__((flatten)) void conv2d_stem_cdna5(
    const T* x,
    const T* __restrict__ w,
    T* __restrict__ y,
    std::conditional_t<DGRAD, StemDgradPars, StemPars> s)
{
    using arch = bunnies::arch_mi400;
    using bunnies::use;
    constexpr bunnies::fpfmt FMT =
        std::is_same_v<T, bf16_t> ? bunnies::fpfmt::e8m7 : bunnies::fpfmt::e5m10;
    using mat_a = arch::matrix<FMT, 16, 32, use::A>;
    using mat_b = arch::matrix<FMT, 32, 16, use::B>;
    using mat_c = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, use::Acc>;
    using mat_y = arch::matrix<FMT, 16, 16, use::Acc>;
    using h_t   = bunnies::base_storage_type_t<FMT>;
    // Eight halves, 16 bytes: a lane's run of B, and its outputs of one WMMA.
    using t8 = typename mat_y::storage_t;
    using t4 = h_t __attribute__((ext_vector_type(4)));
    static_assert(sizeof(t8) == 16 && sizeof(T) == 2);

    constexpr int SH = cfg.stride, TH = cfg.th, KT = cfg.kt, KCH = cfg.kch(), STEPS = cfg.steps();
    constexpr int KWCP = cfg.kwcp(), WIN = cfg.win(), ROW = cfg.row(), RH = cfg.rh();
    constexpr int NE = cfg.repacks(), C = cfg.c, CP = cfg.cp(), TW = cfg.tw;
    constexpr int XSH = cfg.xs_halves(), STG = cfg.stage_halves(), YP = cfg.ys_pitch();
    // A staged row's pitch, and whether an odd start moves back one half to a 4-byte boundary.
    constexpr int T0      = cfg.stage_pitch();
    constexpr bool XSHIFT = C % 2 == 1;
    constexpr int YSH = cfg.ys_halves(), NYB = cfg.ybufs(), WS = cfg.ws;
    constexpr int CS = cfg.cs, IDLE = XSH - cfg.pixel_span();
    constexpr bool B128 = cfg.b128();
    // The reduction order of 8-byte B reads (QuadOrder).
    static constexpr QuadOrder<cfg> KO{};
    // Planar rows: halves from one 8-channel block to the next, and from one pixel phase to the
    // next.
    constexpr bool PLANAR = cfg.planar();
    constexpr int PLANE = cfg.plane(), CBLK = SH * PLANE;
    static_assert(KO.permutation());
    // read4 and QuadOrder::off address pixel-major rows or columns.
    static_assert(!(PLANAR && KO.reordered));
    // B is loaded a chunk of BG steps ahead. Wave32 holds twice wave64's registers per lane for
    // A and B, so where A takes 24 WMMA tiles or more (up to 26, 208 VGPRs) the chunks shrink to
    // keep B within 64.
    constexpr int BG        = STEPS <= 8 ? STEPS : KT * STEPS >= 24 ? 4 : 7;
    constexpr int YNTPOLICY = arch::make_cache_flags<arch::scope::WGP, arch::th::NT>();
    constexpr int YRTPOLICY = arch::make_cache_flags<arch::scope::WGP, arch::th::RT>();
    // A 2D store writes whole lines but at its ends, where the policy made no difference.
    constexpr int Y2DPOLICY = arch::make_cache_flags<arch::scope::WGP, arch::th::RT>();

    // LDS, in halves: both groups' xs, then per group the staging ring and ys. The filters
    // alias the rings and ys, which they precede.
    constexpr int RING0 = 2 * XSH, RINGH = cfg.ring_halves(NYB);
    static_assert(cfg.lds_bytes() <= arch::lds_bytes, "a stem config does not fit LDS");
    __shared__ __attribute__((aligned(16))) T lds[cfg.lds_bytes() / 2];

    // readfirstlane: the group and the wave are wave-uniform, which keeps their branches and the
    // tile coordinates scalar.
    const int grp  = __builtin_amdgcn_readfirstlane(threadIdx.x / GROUP_THREADS);
    const int wave = __builtin_amdgcn_readfirstlane(bunnies::wave_id() % GROUP_WAVES);
    const int tid = threadIdx.x % GROUP_THREADS, lane = bunnies::lane_id();
    T* const xs   = lds + grp * XSH;
    T* const ring = lds + RING0 + grp * RINGH;
    auto lds_byte = [](const T* p) __attribute__((always_inline))
    {
        return static_cast<unsigned>(reinterpret_cast<uintptr_t>(p));
    };
    const int kb = blockIdx.y * KCH;
    // Cache policy of the 3D store of Y: docs/algorithms/details/direct/cdna5/stem.md.
    const bool ynt = KCH >= 64 && __builtin_amdgcn_readfirstlane(s.k >= 32);
    // One k-block of whole 16-byte runs, its pixels adjacent in Y: ys packs the pixels at pitch
    // k and one 2D store writes each tile row in one run (a TDM store does not drop LDS padding).
    // Runs of 32, 64 and multiples of 128 bytes already store at full rate per pixel, and packed
    // at those pitches the drain's writes would share banks. The kt 3 configs keep the 3D store
    // (docs/algorithms/details/direct/cdna5/stem.md).
    const bool y2d =
        KT < 3 && __builtin_amdgcn_readfirstlane(s.k <= KCH && s.k % 8 == 0 && s.k % 64 != 0 &&
                                                 s.k != 16 && s.k != 32 && y_px(s) == s.k);
    const int yp = y2d ? s.k : YP;
    // Packed, the filters past k write to a dump past the tile's outputs, which starts past the
    // waves' flush dwords (own) at a 16-byte boundary.
    const int klim = y2d ? s.k : KCH, ydump = TH * TW * s.k + 16 + lane % 16 * 8;
    // A dword of ys that only this wave writes: filter kw0 of the wave's first pixel, or packed,
    // one past the tile's outputs. The LDS flushes before a TDM copy (docs/hardware/lds-flush.md)
    // OR 0 into it.
    const int kw0 = wave / WS * KT * 16;
    const int own = y2d ? TH * TW * s.k + 2 * wave
                        : ((wave % WS) / (TW / 16) * TW + (wave % WS) % (TW / 16) * 16) * YP + kw0;

    // The filters: one TDM load by wave 1 of group 0, of fprop's [kch][kh][kw][c] or of dgrad's
    // [c][fkh][fkw][kch] slice, k zero-filled past s.k. The flush before it drains the writes of
    // the workgroup that held this LDS before; the one after it orders the filters before the
    // X loads and Y stores over the same bytes.
    if(grp == 0 && wave == 1)
    {
        arch::publish_lds_to_tdm(lds_byte(lds + RING0));
        bunnies::TdmDesc fd;
        if constexpr(DGRAD)
        {
            const int rows = C * s.fkh * s.fkw;
            fd.init(sizeof(T), std::max(0, s.k - kb), KCH, s.k);
            fd.set_dim1(rows, rows);
            fd.load(reinterpret_cast<uintptr_t>(w + kb), lds_byte(lds + RING0));
        }
        else
        {
            constexpr int TAPS = cfg.kh * cfg.kw * C;
            fd.init(sizeof(T), TAPS, TAPS, TAPS);
            fd.set_dim1(std::max(0, s.k - kb), KCH);
            fd.load(reinterpret_cast<uintptr_t>(w + static_cast<int64_t>(kb) * TAPS),
                    lds_byte(lds + RING0));
        }
        __builtin_amdgcn_s_wait_tensorcnt(0);
        arch::publish_lds_to_tdm(lds_byte(lds + RING0));
    }
    // xs past what a repack writes stays zero, for the last K step's reads.
    for(int i = tid; i < XSH / 2; i += GROUP_THREADS)
        reinterpret_cast<uint32_t*>(xs)[i] = 0;
    phase_barrier();

    // The filters into the A operands: tile (kt, st) holds filters kb + kw0 + 16 kt + row at
    // reduction index r = 32 st + col = ky * kwcp + kx * CP + c, or, reordered (QuadOrder), at
    // r = 4 KO.q[8 st + col / 4] + col % 4; the slots past kh, kw or C stay zero. Element by
    // element, as CDNA 4's fill from global memory. xs is zeroed and past the barrier, and no
    // repack writes it before the next one.
    bunnies::reg_tile<mat_a, KT, STEPS> a{};
    static constexpr auto split = [](int r) {
        if constexpr(CS)
            return std::array<int, 3>{r % CS / C, r / CS, r % CS % C};
        return std::array<int, 3>{r / KWCP, r % KWCP / CP, r % KWCP % CP};
    };
    // Reordered (QuadOrder), the reduction row of element e of step st for lane l, a constant per
    // half-wave: each half-wave's tap is split at compile time and the halves select, where a
    // split of the selected row would divide per lane.
    static constexpr auto rrow = [](int st, int e, int l) {
        const int k = mat_a::map({l, e})[1];
        return 4 * KO.q[st * 8 + k / 4] + k % 4;
    };
    auto tap = [&](int st, int e, int col) {
        if constexpr(KO.reordered)
        {
            const auto t0 = split(rrow(st, e, 0)), t1 = split(rrow(st, e, 16));
            return lane < 16 ? t0 : t1;
        }
        return split(st * 32 + col);
    };
    // Where element e of step st holds a filter value in half-wave h, the value's offset in fprop's
    // [kh][kw][c]; -1 where it holds none.
    static constexpr auto offsets = [] {
        std::array<std::array<std::array<int, 2>, mat_a::num_items>, STEPS> o{};
        for(int st = 0; st < STEPS; ++st)
            for(int e = 0; e < mat_a::num_items; ++e)
                for(int h = 0; h < 2; ++h)
                {
                    const int l = 16 * h;
                    const auto [ky, kx, c] =
                        split(KO.reordered ? rrow(st, e, l) : st * 32 + mat_a::map({l, e})[1]);
                    const bool held = c < C && (DGRAD || (ky < cfg.kh && kx < cfg.kw));
                    o[st][e][h]     = held ? (ky * cfg.kw + kx) * C + c : -1;
                }
        return o;
    }();
    // Bit e of padded[st]: element e of step st holds no filter value in either half-wave.
    static constexpr auto padded = [] {
        std::array<unsigned, STEPS> bits{};
        for(int st = 0; st < STEPS; ++st)
            for(int e = 0; e < mat_a::num_items; ++e)
                bits[st] |= unsigned{offsets[st][e][0] < 0 && offsets[st][e][1] < 0} << e;
        return bits;
    }();
    {
        const T* const f = lds + RING0;
#pragma unroll
        for(int kt = 0; kt < KT; ++kt)
#pragma unroll
            for(int st = 0; st < STEPS; ++st)
            {
#pragma unroll
                for(int e = 0; e < mat_a::num_items; ++e)
                {
                    // Leave a{}'s zero: the compiler deletes some live 16-bit loads of xs here.
                    //
                    // The address of such a load is uniform over the wave
                    // (docs/algorithms/details/direct/cdna5/stem.md, "Data movement").
                    if(padded[st] >> e & 1)
                        continue;
                    const auto rc = mat_a::map({lane, e});
                    const int kl  = kw0 + kt * 16 + rc[0];
                    bool live;
                    int at;
                    if constexpr(DGRAD)
                    {
                        const auto [ky, kx, c] = tap(st, e, rc[1]);
                        live                   = c < C && ky < s.nky && kx < s.nkx;
                        at = ((c * s.fkh + s.ky0 + s.kys * ky) * s.fkw + s.kx0 + s.kxs * kx) * KCH +
                             kl;
                    }
                    else
                    {
                        // One base for each distinct o1 - o0, so that the compiler merges the loads
                        // of adjacent values.
                        const int o0 = offsets[st][e][0], o1 = offsets[st][e][1];
                        live = lane < 16 ? o0 >= 0 : o1 >= 0;
                        at   = kl * cfg.kh * cfg.kw * C +
                             (o0 < 0 || o1 < 0 ? std::max(o0, o1) : o0 + lane / 16 * (o1 - o0));
                    }
                    // Any other missing tap reads xs, all zeros here, so no select waits on the
                    // load: one would keep each element's lane mask, an SGPR, live across all the
                    // loads, and spill them.
                    a.block(kt, st).data[e] = *(live ? f + at : xs);
                }
                // One block at a time: hoisted, every element's tap test and address would be
                // live at once.
                __builtin_amdgcn_sched_barrier(0);
            }
    }
    // Every wave's reads of the filters are in before the rings over them fill.
    phase_barrier();

    // X: wave 0 of each group loads a tile's rh() input rows of win() pixels, from the tile's
    // origin clamped into the image, since a TDM extent runs only forward. The extents stop the
    // load at the image's right and bottom edges, zero-filling the rest; the repack reads past
    // the clamp and zeroes every pixel outside the image.
    //
    // One descriptor per wave, for its role: wave 0's X load or wave 1's Y store. Two would hold
    // some 50 SGPRs more, which spill.
    bunnies::TdmDesc td;
    if(wave == 0)
    {
        td.init(sizeof(T), 0, T0, static_cast<unsigned long long>(s.w) * C);
        td.set_dim1(0, RH);
    }
    // The pixel a tile's load starts at. An empty load still carries an address inside X.
    auto origin = [&](const TC& c) __attribute__((always_inline))
    {
        const int iy = std::max(c.iy0, 0), ix = std::max(c.ix0, 0);
        return (static_cast<int64_t>(c.n < s.n ? c.n : 0) * s.h + std::min(iy, s.h - 1)) * s.w +
               std::min(ix, s.w - 1);
    };
    // The halves a load starts before its origin pixel: 1 where XSHIFT and the origin's offset
    // is odd, which then is at least 1. An odd row stride (odd w) leaves every other row 2-byte
    // aligned whatever the start, so those loads keep it.
    auto shift = [&](const TC& c) __attribute__((always_inline))
    {
        if constexpr(XSHIFT)
            return s.w % 2 == 0 ? static_cast<int>(origin(c) & 1) : 0;
        return 0;
    };
    auto fetch = [&](int slot, const TC& c) __attribute__((always_inline))
    {
        if(wave != 0)
            return;
        const bool valid = c.n < s.n;
        const int iy = std::max(c.iy0, 0), ix = std::max(c.ix0, 0);
        const int sh = shift(c);
        td.set_dim0(valid ? std::max(0, s.w - ix) * C + sh : 0);
        td.d1.set_tensor_dim1(std::max(0, s.h - iy));
        // No flush here: the slot's previous load landed by an earlier step's wait, and the flush
        // that ends this step's compute() follows it. In the prologue the filter load's flush and
        // a barrier cover the slot.
        td.load(reinterpret_cast<uintptr_t>(x + origin(c) * C - sh), lds_byte(ring + slot * STG));
    };

    // Repack: pixel (r, xx) of the staged rows to xs[r][xx][CP], or planar to channel block ch / 8,
    // phase xx % SH, slot xx / SH of row r; a pixel outside the image is 0.
    // The slot holds the rows from the clamped origin, so pixel (r, xx) of the tile sits at
    // (r - top, xx - left) of it, top and left the rows and pixels the clamp cut.
    int pr[NE], pc[NE], loff[NE];
#pragma unroll
    for(int u = 0; u < NE; ++u)
    {
        const int e     = tid + u * GROUP_THREADS;
        const bool live = e < RH * WIN;
        pr[u]           = live ? e / WIN : -(1 << 30); // iy stays negative for an idle lane
        pc[u]           = e % WIN;
        loff[u]         = !live    ? IDLE
                          : CS     ? (e % WIN) * CS + (e / WIN) * C
                          : PLANAR ? (e / WIN) * ROW + e % WIN % SH * PLANE + e % WIN / SH * 8
                                   : (e / WIN) * ROW + (e % WIN) * CP;
    }
    // Channel ch's offset from its pixel's first.
    auto choff  = [](int ch) { return PLANAR ? ch / 8 * CBLK + ch % 8 : ch; };
    auto repack = [&]<int U>(const T* stg, const TC& c) __attribute__((always_inline))
    {
        // A pixel's channels move in units of U halves.
        using UT         = bunnies::packed_type<2 * U>;
        constexpr int NU = C / U;
        const UT* sp     = reinterpret_cast<const UT*>(stg);
        UT* const xd_    = reinterpret_cast<UT*>(xs);
        const bool valid = c.n < s.n;
        const int top = std::max(0, -c.iy0), left = std::max(0, -c.ix0);
        const int sh = shift(c);
        UT v[NE][NU];
        bool ok[NE];
#pragma unroll
        for(int u = 0; u < NE; ++u)
        {
            const int iy = c.iy0 + pr[u], ix = c.ix0 + pc[u];
            ok[u] = valid & (static_cast<unsigned>(iy) < static_cast<unsigned>(s.h)) &
                    (static_cast<unsigned>(ix) < static_cast<unsigned>(s.w));
            // T0 and sh in units: U is 1 where either is odd.
            const int si = ok[u] ? (pr[u] - top) * (T0 / U) + (pc[u] - left) * NU + sh : 0;
#pragma unroll
            for(int e = 0; e < NU; ++e)
                v[u][e] = sp[si + e];
        }
        if constexpr(!CS && U < 4)
        {
            // Channels in halves or pairs: the writes take all cp channels, the zeros past c
            // included, as whole 16- or 8-byte units: channel by channel, a pixel would take up
            // to c 2-byte writes, whose lanes share a bank unit with those 128 bytes on.
            constexpr int ND = CP / 2;
#pragma unroll
            for(int u = 0; u < NE; ++u)
            {
                uint32_t d[ND];
#pragma unroll
                for(int k = 0; k < ND; ++k)
                {
                    if constexpr(U == 2)
                        d[k] = k < NU ? v[u][k] : 0u;
                    else
                        d[k] = (2 * k < C ? uint32_t{v[u][2 * k]} : 0u) |
                               (2 * k + 1 < C ? uint32_t{v[u][2 * k + 1]} << 16 : 0u);
                    d[k] = ok[u] ? d[k] : 0u;
                }
                if constexpr(CP % 8 == 0)
                {
#pragma unroll
                    for(int g = 0; g < CP / 8; ++g)
                        *reinterpret_cast<bunnies::packed_type<16>*>(&xs[loff[u] + choff(8 * g)]) =
                            bunnies::packed_type<16>{
                                d[4 * g], d[4 * g + 1], d[4 * g + 2], d[4 * g + 3]};
                }
                else
                {
#pragma unroll
                    for(int g = 0; g < CP / 4; ++g)
                        *reinterpret_cast<bunnies::packed_type<8>*>(&xs[loff[u] + 4 * g]) =
                            bunnies::packed_type<8>{d[2 * g], d[2 * g + 1]};
                }
            }
        }
        else
        {
            // A planar row gets here only with 8 channels, one unit in one plane.
            static_assert(!PLANAR || NU == 1);
#pragma unroll
            for(int u = 0; u < NE; ++u)
#pragma unroll
                for(int e = 0; e < NU; ++e)
                    xd_[loff[u] / U + e] = ok[u] ? v[u][e] : UT(0);
        }
    };

    // Y: wave 1 of each group stores a tile's outputs from ys with one TDM store, 3D over the
    // filters, the tile's pixels and its rows; the extents clip it at k, q and p, and the pitch's
    // pad stays out of Y because tensor_dim0 stops at kch. Packed (y2d), the store is 2D over the
    // tile's rows, each tw * k long, clipped at (q - q0) * k and p.
    if(wave == 1)
    {
        if(y2d)
        {
            // 2D: a tile row of tw pixels is one run of tw * k.
            td.init(sizeof(T), 0, TW * s.k, y_row(s));
            td.set_dim1(0, TH);
        }
        else
        {
            td.init(sizeof(T), std::min(KCH, s.k - kb), YP, y_px(s));
            td.set_tile_dim2(TH);
            td.set_stride2(y_row(s));
        }
    }
    auto store_y = [&](int buf, const TC& c) __attribute__((always_inline))
    {
        if(wave != 1)
            return;
        const bool valid = c.n < s.n;
        if(y2d)
        {
            td.set_dim0(std::max(0, s.q - c.qt * TW) * s.k);
            td.set_dim1(valid ? std::max(0, s.p - c.oy * TH) : 0, TH);
        }
        else
        {
            td.set_dim1(std::max(0, s.q - c.qt * TW), TW);
            td.set_dim2(valid ? std::max(0, s.p - c.oy * TH) : 0);
        }
        const uintptr_t ga = reinterpret_cast<uintptr_t>(y + (valid ? c.yb : 0) + kb);
        const unsigned la  = lds_byte(ring + NST * STG + buf * YSH);
        if(y2d)
            td.template store<Y2DPOLICY>(ga, la);
        else if(ynt)
            td.template store<YNTPOLICY>(ga, la);
        else
            td.template store<YRTPOLICY>(ga, la);
    };

    // The converts and ys writes of block jg go between block jg + 1's WMMAs: right after their own
    // chain they would wait out the WMMA latency.
    auto compute = [&](T * ys) __attribute__((always_inline))
    {
        mat_c accp[KT];
        int ysp    = 0;
        auto drain = [&](int yo) __attribute__((always_inline))
        {
#pragma unroll
            for(int kt = 0; kt < KT; ++kt)
            {
                // A lane holds 8 consecutive filters of pixel lane % 16.
                const int kl = kw0 + kt * 16 + (lane / 16) * 8;
                mat_y out;
                arch::matrix_cast(out, accp[kt]);
                *reinterpret_cast<t8*>(&ys[kl < klim ? yo + kl : ydump]) = out.data;
            }
        };
#pragma unroll
        for(int jw = 0; jw < TH * TW / 16 / WS; ++jw)
        {
            const int jg = jw * WS + wave % WS;
            const int j = jg / (TW / 16), lx = (jg % (TW / 16)) * 16 + lane % 16;
            mat_b bb[STEPS];
            // A lane's B is reduction rows r0 + [0, 8) and r0 + 16 + [0, 8); reordered, quads
            // KO.q[8 st + {0, 1, 4, 5}], lanes 16-31 those 2 on (read4). Not load_tile: its
            // per-round reads leave the two 8-byte halves of a run unpaired, where here they
            // merge into ds_load_2addr_b64; with 5 × 5 filters over 1 channel the main loop's LDS
            // reads grow from 219 to 363.
            // Lanes 0-15 read reduction rows rc + [0, 8), lanes 16-31 rc + 8 + [0, 8); r is the
            // lane's rc.
            auto read8 = [&](int rc, int r) __attribute__((always_inline))
            {
                const T* p;
                if constexpr(PLANAR)
                {
                    // Pixel lx * SH + kx sits at slot lx + kx / SH of phase kx % SH. The upper
                    // half-wave's offset is d from the lower's, d one of a few constants, so each
                    // d takes one base VGPR and the rest folds into the read's immediate offset.
                    auto off = [](int r) {
                        const int ky = r / KWCP, kx = r % KWCP / CP, ch = r % KWCP % CP;
                        return ky * ROW + ch / 8 * CBLK + kx % SH * PLANE + kx / SH * 8;
                    };
                    const int d = off(rc + 8) - off(rc);
                    p           = &xs[j * SH * ROW + lx * 8 + (lane / 16) * d + off(rc)];
                }
                else
                {
                    // Output row j reads input rows j * SH + ky.
                    p = CS ? &xs[lx * SH * CS + r]
                           : &xs[(j * SH + r / KWCP) * ROW + lx * SH * CP + r % KWCP];
                }
                if constexpr(B128)
                    return *reinterpret_cast<const t8*>(p);
                else
                {
                    const t4 l4 = *reinterpret_cast<const t4*>(p),
                             h4 = *reinterpret_cast<const t4*>(p + 4);
                    return t8{l4[0], l4[1], l4[2], l4[3], h4[0], h4[1], h4[2], h4[3]};
                }
            };
            // Reordered (QuadOrder): lanes 0-15 read reduction quad KO.q[kq], lanes 16-31
            // KO.q[kq + 2], d halves apart, so each d takes one base VGPR.
            auto read4 = [&](int kq) __attribute__((always_inline))
            {
                const int a = KO.q[kq], d = KO.off(KO.q[kq + 2]) - KO.off(a);
                const int base = CS ? lx * SH * CS : j * SH * ROW + lx * SH * CP;
                return *reinterpret_cast<const t4*>(&xs[base + (lane / 16) * d + KO.off(a)]);
            };
            auto load_b = [&](int st) __attribute__((always_inline))
            {
                if constexpr(KO.reordered)
                {
                    const t4 q0 = read4(st * 8), q1 = read4(st * 8 + 1), q2 = read4(st * 8 + 4),
                             q3 = read4(st * 8 + 5);
                    const t8 lo = __builtin_shufflevector(q0, q1, 0, 1, 2, 3, 4, 5, 6, 7),
                             hi = __builtin_shufflevector(q2, q3, 0, 1, 2, 3, 4, 5, 6, 7);
                    bb[st].data = __builtin_shufflevector(
                        lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                    return;
                }
                const int r0 = st * 32 + (lane / 16) * 8;
                const t8 lo = read8(st * 32, r0), hi = read8(st * 32 + 16, r0 + 16);
                bb[st].data = __builtin_shufflevector(
                    lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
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
                        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // a WMMA
                        if(m < 4 * KT)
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
            ysp = (j * TW + lx) * yp;
        }
        drain(ysp);
        // Every wave's ys writes land before wave 1's TDM store reads them: s_wait_dscnt alone
        // may retire ahead of the writes (docs/hardware/lds-flush.md). For wave 0 it also orders
        // the landed load of the slot this step's fetch() refills.
        arch::publish_lds_to_tdm(lds_byte(ys + own));
    };

    const int V = 2 * static_cast<int>(gridDim.x), v0 = 2 * static_cast<int>(blockIdx.x);

    // One pass over every tile of every image; group grp of block b walks tiles 2b + grp, stepping
    // by twice the grid.
    auto pass = [&]<int U>() __attribute__((always_inline))
    {
        const int nq = (s.q + TW - 1) / TW, np = (s.p + TH - 1) / TH;
        const int tiles = s.n * np * nq;
        if(tiles == 0)
        {
            // The end's flush, for the xs zeroing (docs/hardware/lds-flush.md).
            arch::publish_lds_to_tdm(lds_byte(xs + 2 * wave));
            return;
        }
        // Unit moves: one tile right, one tile row down, one image on.
        const TC Q{1, 0, 0, 0, TW * SH, static_cast<int64_t>(TW) * y_px(s)};
        const TC O{0, 1, 0, TH * SH, 0, static_cast<int64_t>(TH) * y_row(s)};
        const TC N{0, 0, 1, 0, 0, y_img(s)};
        const TC dv = Q * (V % nq) + O * (V / nq % np) + N * (V / nq / np);
        const TC wq = O + Q * -nq, wo = N + O * -np;
        auto adv = [&](TC c) __attribute__((always_inline))
        {
            c = c + dv;
            if(c.qt >= nq)
                c = c + wq;
            if(c.oy >= np)
                c = c + wo;
            return c;
        };

        // Both groups run group 0's step count so that their barriers pair up.
        const int nit = v0 < tiles ? (tiles - v0 + V - 1) / V : 0;
        const int vg  = v0 + grp;
        const TC base{0, 0, 0, -s.pad_h, -s.pad_w, 0};
        TC cc = base + Q * (vg % nq) + O * (vg / nq % np) + N * (vg / nq / np);
        if(vg >= tiles)
            cc.n = s.n; // past the end: loads read zeros and stores are dropped
        TC cn = adv(cc), cf = adv(cn);

        // Prologue: tile 0 into xs, and tiles 1 and 2 staged.
        fetch(0, cc);
        fetch(1, cn);
        if(wave == 0)
            __builtin_amdgcn_s_wait_tensorcnt(0);
        phase_barrier();
        repack.template operator()<U>(ring, cc);
        if(2 < nit)
            fetch(2, cf);
        phase_barrier(); // xs holds tile 0 before group 0's first compute()
        if(grp == 1)
            phase_barrier(); // group 1 runs half a step behind

        // Step i: the compute phase runs the WMMAs of tile i into ys. The memory phase stores
        // tile i from ys, repacks tile i + 1 from slot (i + 1) % 3 and stages tile i + 3 into slot
        // i % 3, which held tile i. The ring index is a constant in each of the three unrolled
        // steps, so the ring lives in registers and nothing rotates.
        TC rc[3] = {cc, cn, cf};
        int yb   = 0;
        // live: tile i + 3 is in the pass, so step i stages it.
        auto step = [&]<int I>(std::integral_constant<int, I>, bool live)
            __attribute__((always_inline))
        {
            T* const ys = ring + NST * STG + yb * YSH;
            if(grp == 0)
                __builtin_amdgcn_s_setprio(1);
            compute(ys);
            __builtin_amdgcn_s_setprio(0);
            phase_barrier();
            const TC nf = adv(rc[(I + 2) % 3]);
            store_y(yb, rc[I]);
            if(live)
                fetch(I, nf);
            repack.template operator()<U>(ring + (I + 1) % 3 * STG, rc[(I + 1) % 3]);
            // Wave 0: tile i + 2, which step i + 1 repacks, has landed; a wave's TDM transfers
            // complete in order. Wave 1: the store from the ys the next step drains into is done.
            if(wave == 0)
                arch::s_wait_tensorcnt_at_most<1>(live ? 1 : 0);
            if(wave == 1)
                __builtin_amdgcn_s_wait_tensorcnt(NYB - 1);
            rc[I] = nf;
            if constexpr(NYB > 1)
                yb ^= 1;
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
        // The store reads LDS after issue: the workgroup's LDS stays alive until it is done.
        if(wave == 1)
            __builtin_amdgcn_s_wait_tensorcnt(0);
        // The next workgroup in this LDS may start with a TDM copy: every wave flushes its
        // repack writes and, for wave 0, its last loads. The dword is one of its group's xs,
        // whose writes all precede the group's last barrier, so the flush races no store; ys may
        // still be under wave 1's last store.
        arch::publish_lds_to_tdm(lds_byte(xs + 2 * wave));
    };
    // The widest unit that divides C and the column step.
    // 8 channels move as one 16-byte unit: as two, their reads and writes pair into
    // ds_load_2addr_b64 and ds_store_2addr_b64, each a 32-lane phase over 512 bytes.
    constexpr int UW = C % 8 == 0 && CS % 8 == 0   ? 8
                       : C % 4 == 0 && CS % 4 == 0 ? 4
                       : C % 2 == 0 && CS % 2 == 0 ? 2
                                                   : 1;
    pass.template operator()<UW>();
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
    const bool dgrad  = layer.direction == Direction::Dgrad;
    auto typed_launch = [&]<DataType DT>() {
        using T  = ToType<DT>;
        auto run = [&]<bool DGRAD>() {
            using Pars        = std::conditional_t<DGRAD, StemDgradPars, StemPars>;
            const auto kernel = conv2d_stem_cdna5<cfg, T, DGRAD>;
            // A dgrad's stride phases, each into its interleaved rows and columns of dx.
            const int sy = DGRAD ? layer.stride_h : 1, sx = DGRAD ? layer.stride_w : 1;
            for(int ry = 0; ry < sy; ++ry)
                for(int rx = 0; rx < sx; ++rx)
                {
                    const Pars s = stem_pars(layer, ry, rx);
                    if(s.p <= 0 || s.q <= 0)
                        continue;
                    const dim3 grid =
                        sy * sx == 1
                            ? lp.grid
                            : get_launch_params(
                                  cfg, dev, phase_view(layer, ry, rx), kernel_handle(kernel))
                                  .grid;
                    T* const y = static_cast<T*>(out) + (DGRAD ? (ry * layer.w + rx) * layer.c : 0);
                    kernel<<<grid, lp.block_size, 0, stream>>>(
                        static_cast<const T*>(in), static_cast<const T*>(wei), y, s);
                }
        };
        // A config compiles only the directions is_valid_config gives it: a dgrad phase's view
        // has stride 1, and fprop takes no 2 × 2 filter.
        if(dgrad)
        {
            if constexpr(cfg.stride == 1)
                run.template operator()<true>();
        }
        else if constexpr(cfg.kh != 2)
            run.template operator()<false>();
    };
    if(layer.input_type == DataType::bf16)
        typed_launch.template operator()<DataType::bf16>();
    else
        typed_launch.template operator()<DataType::fp16>();
}

// The kernel launch_impl<cfg> launches on `layer`, once per stride phase of a dgrad.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& layer)
{
    KernelHandles handles;
    const bool dgrad = layer.direction == Direction::Dgrad;
    auto handle      = [&]<DataType DT>() {
        using T = ToType<DT>;
        if(dgrad)
        {
            if constexpr(cfg.stride == 1)
                handles.main = kernel_handle(conv2d_stem_cdna5<cfg, T, true>);
        }
        else if constexpr(cfg.kh != 2)
            handles.main = kernel_handle(conv2d_stem_cdna5<cfg, T, false>);
    };
    if(layer.input_type == DataType::bf16)
        handle.template operator()<DataType::bf16>();
    else
        handle.template operator()<DataType::fp16>();
    return handles;
}

// The tiles whose WMMAs run when a pass covers `tiles` tiles on `blocks` workgroups, tiles past
// the end included: each workgroup's two groups take a tile each per step, and group 1 runs group
// 0's step count, so it also runs a tile numbered `tiles` or above, on zeros.
inline double executed_tiles(int64_t tiles, int64_t blocks)
{
    double run = 0;
    for(int64_t v0 = 0; v0 < tiles && v0 < 2 * blocks; v0 += 2)
        run += 2.0 * ((tiles - v0 + 2 * blocks - 1) / (2 * blocks));
    return run;
}

// The launch's single pass over `par`, a layer or a dgrad phase's view. Each workgroup loads its
// filters once, `taps` per input and output channel: the layer's kh × kw, which a dgrad phase loads
// whole. Each tile then loads its input window as fetch() does, runs kch() / 16 × steps() WMMAs
// per 16 output pixels, and stores its outputs. `handle` is the launched kernel, whose compiled
// registers and LDS set the occupancy (docs/kernel-resources.md).
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              int taps,
                              const Device& dev,
                              const void* handle)
{
    const LaunchParams lp = get_launch_params(cfg, dev, par, handle);
    const TileGrid t      = tile_grid(cfg, par);
    const double executed = executed_tiles(par.n * t.qt * t.pt, lp.grid.x);

    // Tile row oy of an image loads rh() input rows from row oy × th × stride − pad_h, clamped to
    // 0, and tile column qt a staged row of stage_pitch() halves from pixel qt × tw × stride −
    // pad_w, clamped to 0, with the half before it when shift() moves the start back; the TDM
    // extents stop both at the image's bottom and right edges (fetch()).
    double rows = 0, halves = 0;
    for(int64_t oy = 0; oy < t.pt; ++oy)
    {
        const int64_t iy = std::max<int64_t>(oy * cfg.th * cfg.stride - par.pad_h, 0);
        rows += std::clamp<int64_t>(par.h - iy, 0, cfg.rh());
    }
    for(int64_t qt = 0; qt < t.qt; ++qt)
    {
        const int64_t ix = std::max<int64_t>(qt * cfg.tw * cfg.stride - par.pad_w, 0);
        const int64_t sh = cfg.c % 2 == 1 && par.w % 2 == 0 ? ix % 2 : 0;
        halves +=
            std::min<int64_t>(cfg.stage_pitch(), std::max<int64_t>(par.w - ix, 0) * cfg.c + sh);
    }

    const double wmmas =
        executed * lp.grid.y * (cfg.kch() / 16) * cfg.steps() * cfg.th * cfg.tw / 16;
    PassCost conv      = conv_pass(lp, handle, dev.cu_count);
    conv.tasks         = static_cast<std::uint64_t>(tile_count(cfg, par)) * lp.grid.y;
    conv.matrix_flops  = wmmas * WMMA_16X16X32.flops;
    conv.matrix_cycles = wmma_cycles(conv.matrix_flops, WMMA_16X16X32);
    // Every k-block's workgroups load the tiles' inputs; each workgroup loads its k-block's
    // filters, k in all across the k-blocks.
    conv.bytes_read    = 2.0 * (lp.grid.y * par.n * rows * halves +
                             static_cast<double>(lp.grid.x) * par.k * taps * par.c);
    conv.bytes_written = result_bytes(par);
    LaunchCost cost;
    cost.add(conv);
    return cost;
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

    // Every phase's view fits, the interleaved dx rows keep the Y strides in int, and every
    // phase's grid launches.
    bool is_valid_config(const Device& dev, const ConvParams& layer) const override
    {
        const void* handle = launched_kernels(dev, layer).main;
        if(layer.direction != Direction::Dgrad)
            return cfg_.kh != 2 && stem::is_valid_config(layer, cfg_) &&
                   grid_fits(stem::get_launch_params(cfg_, dev, layer, handle));
        if(static_cast<int64_t>(layer.stride_h) * layer.w * layer.c > INT_MAX)
            return false;
        for(int ry = 0; ry < layer.stride_h; ++ry)
            for(int rx = 0; rx < layer.stride_w; ++rx)
            {
                const ConvParams v = phase_view(layer, ry, rx);
                if(!stem::is_valid_config(v, cfg_) ||
                   !grid_fits(stem::get_launch_params(cfg_, dev, v, handle)))
                    return false;
            }
        return true;
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& layer) const override
    {
        return stem::get_launch_params(
            cfg_, dev, phase_view(layer), launched_kernels(dev, layer).main);
    }

    // A dgrad's stride phases are a pass each, over its view.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& layer) const override
    {
        const void* handle = launched_kernels(dev, layer).main;
        const int taps     = layer.kh * layer.kw;
        if(layer.direction != Direction::Dgrad)
            return stem::launch_cost(cfg_, layer, taps, dev, handle);
        LaunchCost cost;
        for(int ry = 0; ry < layer.stride_h; ++ry)
            for(int rx = 0; rx < layer.stride_w; ++rx)
            {
                const ConvParams v = phase_view(layer, ry, rx);
                if(v.p > 0 && v.q > 0)
                    cost.add(stem::launch_cost(cfg_, v, taps, dev, handle).pass[0]);
            }
        return cost;
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna5::stem
