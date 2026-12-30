// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/fmha/detail/fmha_cr_memory.hpp"

namespace ck_tile::detail::fmha_cr {

struct Arguments
{
    using RowStride                 = index_t;
    static constexpr bool kPrepared = false;
    const void *q, *k, *v;
    void* o;
    float* lse;
    int batch, heads, sq, sk;
    float scale;
};

struct CausalArguments : Arguments
{
    int kv_heads;
    int layout;
};

struct DenseGqaArguments : Arguments
{
    int kv_heads;
};

// Head-local tensor views and logical lengths prepared by FmhaFwdKernel.
// Compact Arguments retain their launch ABI for the BSHD specializations.
struct StridedArguments : Arguments
{
    static constexpr bool kPrepared = true;
    int query_tile;
    int stride_q, stride_k, stride_v, stride_o;
    int mask_type, left, right;
};

using F8 = float __attribute__((ext_vector_type(8)));
using F2 = float __attribute__((ext_vector_type(2)));

CK_TILE_DEVICE F8 mma(V16<__bf16> a, V16<__bf16> b, F8 c)
{
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <int Width = 128, class T>
CK_TILE_DEVICE V16<T> read_k32(const T* p, int pitch, int row, int k)
{
    const int half = (threadIdx.x % 32) / 16;
    k              = LdsLayout<Width, 16>::Column(k);
    V16<T> r{};
    V8<T> a, b;
    __builtin_memcpy(&a, __builtin_assume_aligned(p + row * pitch + k + half * 8, 16), sizeof(a));
    __builtin_memcpy(
        &b, __builtin_assume_aligned(p + row * pitch + k + 16 + half * 8, 16), sizeof(b));
#pragma unroll
    for(int i = 0; i < 8; ++i)
    {
        r[i]     = a[i];
        r[8 + i] = b[i];
    }
    return r;
}

// Optional cooperative TDM: each issuing wave owns disjoint rows of the tile.
// All issuing waves drain their own TENSORcnt before the workgroup barrier.
template <int Rows,
          int Waves,
          bool Distributed,
          int PadBytes = 16,
          int Width    = 128,
          class T,
          class Stride>
CK_TILE_DEVICE void
load_tile(T* lds, const T* global, int remaining, Stride stride, int valid_width = Width)
{
    if constexpr(Distributed)
    {
        static_assert(Rows % Waves == 0);
        constexpr int Part = Rows / Waves;
        const int offset   = (threadIdx.x / 32) * Part;
        load_strided<Part, 0, PadBytes, Width>(lds + offset * LdsLayout<Width, PadBytes>::kPitch,
                                               global + int64_t(offset) * stride,
                                               max(0, remaining - offset),
                                               stride,
                                               valid_width);
    }
    else
    {
        load_strided<Rows, 0, PadBytes, Width>(lds, global, remaining, stride, valid_width);
    }
}

// Swap the two 16-lane halves through VALU, without entering the LDS queue.
CK_TILE_DEVICE float swap16(float x)
{
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_permlanex16(
            0, __builtin_bit_cast(int, x), 0x76543210, 0xfedcba98, false, true));
}

template <bool Causal,
          bool Pad,
          bool FullQ,
          bool FirstScore,
          int GridGroup,
          int RegPad,
          int StaticS,
          int LoopUnroll,
          bool PeelCausal,
          int QKPriority,
          int PVPriority,
          bool SetPVPriority,
          int Tile       = 128,
          typename Args  = Arguments,
          int QueryTiles = 0,
          int KeyTiles   = 0,
          int KeyTile    = Tile>
CK_TILE_DEVICE void run(Args a)
{
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    using T          = __bf16;
    constexpr int DQ = 128, DV = 128, PrefixUnroll = LoopUnroll;
    constexpr bool WideCausal = std::is_same_v<Args, CausalArguments>;
    constexpr bool DenseGqa   = std::is_same_v<Args, DenseGqaArguments> || WideCausal;
    constexpr bool Generic    = !std::is_same_v<Args, Arguments> && !DenseGqa;
    constexpr int D = DQ, Waves = Tile == 256 ? 8 : 4, QM = Tile / (16 * Waves), BM = Tile,
                  BN           = KeyTile;
    constexpr bool UnrollTiles = !Generic && (!Causal || WideCausal) && !Pad &&
                                 (BM == 128 || BM == 256) && BN == 128 && StaticS == 0 &&
                                 QueryTiles == 0 && GridGroup == 0 && LoopUnroll == 1;
    constexpr bool DeepPrefetch = UnrollTiles && BM == 256;
    // The -infinity seed makes overflow correction initialize the first maximum.
    constexpr bool InitializeWithGuard = DeepPrefetch;
    constexpr int Stages               = DeepPrefetch ? 4 : 2;
    constexpr bool SoftmaxV            = WideCausal;
    constexpr int Pitch = LdsLayout<DQ, 16>::kPitch, VP = LdsLayout<DV, 32>::kPitch;
    constexpr int QKFragments = DQ / 16, VFragments = DV / 16;
    constexpr int query_width = DQ, value_width = DV;
    static_assert(LoopUnroll > 0 && PrefixUnroll > 0);
    static_assert(!Args::kPrepared || GridGroup == 0,
                  "Prepared tensor views use the shared kernel's grid mapping");
    static_assert(QKPriority >= 0 && QKPriority <= 3 && PVPriority >= 0 && PVPriority <= 3);
    static_assert(SetPVPriority || PVPriority == 0);
    static_assert(!PeelCausal ||
                  (!Generic && Causal && !Pad && BM == BN && (!StaticS || StaticS % BN == 0)));
    // The host dispatch checks this fixed B32/H8 square shape before launch.
    // Runtime scale and tensor pointers are preserved.
    if constexpr(StaticS)
    {
        a.sq    = StaticS;
        a.sk    = StaticS;
        a.heads = 8;
        a.batch = 32;
    }
    if constexpr(QueryTiles)
    {
        static_assert(!StaticS && !Generic);
        static_assert(FullQ && !Pad && KeyTiles > 0);
        a.sq    = QueryTiles * BM;
        a.sk    = KeyTiles * BN;
        a.heads = 8;
    }
    const unsigned grid_x = StaticS ? (StaticS + BM - 1) / BM : QueryTiles ? QueryTiles : gridDim.x;
    const unsigned grid_y = StaticS ? 256 : QueryTiles ? a.batch * 8 : gridDim.y;

    // A rectangular query tile temporarily spans both K buffers. Q is held
    // in registers before either K buffer is filled; O reuses them after PV.
    __shared__ __align__(16) union
    {
        T blocks[Stages][BN * Pitch];
        T rows[BM * Pitch];
    } k_storage;
    auto& ks = k_storage.blocks;
    __shared__ __align__(16) T vs[Stages][BN * VP];
    const int heads = a.heads;
    auto tile_div   = [&](unsigned x) { return x / grid_x; };
    const int lane = threadIdx.x % 32, tiles = grid_x;
    const int wave =
        DeepPrefetch ? __builtin_amdgcn_readfirstlane(threadIdx.x / 32) : threadIdx.x / 32;

    int linear = blockIdx.x + tiles * blockIdx.y, bh, tile;
    if constexpr(Args::kPrepared)
    {
        bh   = 0;
        tile = a.query_tile;
    }
    else
    {
        if constexpr(Causal)
        {
            const int per_batch = tiles * heads, within = linear % per_batch;
            bh   = linear / per_batch * heads + within % heads;
            tile = tiles - 1 - within / heads;
        }
        else if constexpr(DeepPrefetch)
        {
            bh   = blockIdx.y;
            tile = blockIdx.x;
        }
        else
        {
            const int total = tiles * grid_y, xcd = linear % 8;
            linear = xcd * (total / 8) + min(xcd, total % 8) + linear / 8;
            {
                bh   = linear / tiles;
                tile = linear % tiles;
            }
        }
    }
    if constexpr(GridGroup > 0)
    {
        // Whole batch/head rows per XCD, Q tiles traversed in bounded row groups.
        // This is a bijection when each XCD owns a multiple of GridGroup rows.
        if(grid_y % (8 * GridGroup) == 0)
        {
            const unsigned physical = blockIdx.x + tiles * blockIdx.y;
            const unsigned slot = physical / 8, depth = slot / GridGroup;
            const unsigned chunk = tile_div(depth);
            bh   = (physical % 8) * (grid_y / 8) + chunk * GridGroup + slot % GridGroup;
            tile = Causal ? tiles - 1 - (depth - chunk * tiles) : depth - chunk * tiles;
        }
    }
    bh              = __builtin_amdgcn_readfirstlane(bh);
    tile            = __builtin_amdgcn_readfirstlane(tile);
    const int row0  = tile * BM + wave * 16 + lane % 16;
    const int batch = bh / heads, head = bh % heads;
    typename Args::RowStride qstride = heads * D, kstride = qstride, vstride = qstride;
    index_t row_stride = heads * D;
    int64_t qbase      = int64_t(batch) * a.sq * qstride + head * D;
    int64_t kbase      = int64_t(batch) * a.sk * kstride + head * D;
    int64_t vbase = kbase, obase = qbase;
    if constexpr(DenseGqa)
    {
        static_assert((!Causal || WideCausal) && !Pad && FullQ && BM == 256 && BN == 128);
        kstride = vstride = a.kv_heads * D;
        kbase = vbase = int64_t(batch) * a.sk * kstride + head / (heads / a.kv_heads) * D;
    }
    if constexpr(WideCausal)
    {
        if(a.layout == 1)
        {
            qstride = kstride = vstride = row_stride = D;
            qbase = obase = int64_t(bh) * a.sq * D;
            kbase = vbase = (int64_t(batch) * a.kv_heads + head / (heads / a.kv_heads)) * a.sk * D;
        }
    }
    if constexpr(Args::kPrepared)
    {
        qstride    = a.stride_q;
        kstride    = a.stride_k;
        vstride    = a.stride_v;
        row_stride = a.stride_o;
        qbase = kbase = vbase = obase = 0;
    }
    const auto* q = static_cast<const T*>(a.q) + qbase;
    const auto* k = static_cast<const T*>(a.k) + kbase;
    const auto* v = static_cast<const T*>(a.v) + vbase;
    auto* o       = static_cast<T*>(a.o) + obase;
    auto mask     = [&]() {
        if constexpr(Generic)
            return make_generic_attention_mask_from_lr_window<
                    SimplifiedGenericAttentionMask<Causal>>(
                a.left, a.right, a.sq, a.sk, a.mask_type == 1);
        else
            return SimplifiedGenericAttentionMask<Causal>{a.sq, a.sk};
    }();
    int begin = 0, end = Causal ? min(a.sk, (tile + 1) * BM) : a.sk;
    if constexpr(Generic)
    {
        if constexpr(Causal)
        {
            auto range = mask.GetTileRangeAlongX(tile * BM, number<BM>{}, number<BN>{});
            begin      = min(a.sk, max(0, range.at(number<0>{})));
            end        = min(a.sk, max(0, range.at(number<1>{})));
        }
        else
            end = a.sk;
        if(begin >= end)
        {
            {
                for(int i = threadIdx.x; i < BM * (DV / 8); i += 128)
                {
                    const int row = tile * BM + i / (DV / 8);
                    if(row < a.sq)
                    {
                        V8<T> zero{};

                        auto* destination = o + int64_t(row) * row_stride + (i % (DV / 8)) * 8;
                        __builtin_memcpy(
                            __builtin_assume_aligned(destination, 16), &zero, sizeof(zero));
                    }
                }
            }
            return;
        }
    }
    auto next_tile = [&](int start) { return start + BN; };
    if constexpr(BM > BN)
    {
        load_tile<BM, Waves, true, 16, DQ>(k_storage.rows,
                                           q + int64_t(tile * BM) * qstride,
                                           a.sq - tile * BM,
                                           qstride,
                                           query_width);
    }
    else
    {
        {
            load_tile<BN, Waves, true, 16, DQ>(
                ks[0], k + int64_t(begin) * kstride, a.sk - begin, kstride, query_width);
            load_tile<BN, Waves, true, 32, DV>(
                vs[0], v + int64_t(begin) * vstride, a.sk - begin, vstride, value_width);
            load_tile<BM, Waves, true, 16, DQ>(
                ks[1], q + int64_t(tile * BM) * qstride, a.sq - tile * BM, qstride, query_width);
        }
    }

    wait();

    __syncthreads();

    V16<T> qr[QM][DQ / 32];
    F8 out[QM][VFragments] = {};
    float maxima[QM], sums[QM] = {};
#pragma unroll
    for(int qm = 0; qm < QM; ++qm)
    {
        maxima[qm] = -INFINITY;
#pragma unroll
        for(int t = 0; t < DQ / 32; ++t)
        {
            qr[qm][t] = read_k32<DQ>(BM > BN ? k_storage.rows : ks[1],
                                     Pitch,
                                     wave * 16 + lane % 16 + qm * 16 * Waves,
                                     t * 32);
        }
    }

    if constexpr(BM > BN)
    {
        __syncthreads();
        load_tile<BN, Waves, true, 16, DQ>(
            ks[0], k + int64_t(begin) * kstride, a.sk - begin, kstride, query_width);
        load_tile<BN, Waves, true, 32, DV>(
            vs[0], v + int64_t(begin) * vstride, a.sk - begin, vstride, value_width);
        if constexpr(DeepPrefetch)
        {
            if(begin + BN < end)
            {
                load_tile<BN, Waves, true, 16, DQ>(ks[1],
                                                   k + int64_t(begin + BN) * kstride,
                                                   a.sk - begin - BN,
                                                   kstride,
                                                   query_width);
                load_tile<BN, Waves, true, 32, DV>(vs[1],
                                                   v + int64_t(begin + BN) * vstride,
                                                   a.sk - begin - BN,
                                                   vstride,
                                                   value_width);
            }
        }
        wait();
        __syncthreads();
    }

    const float scale2 = a.scale * 1.4426950408889634f;
    F2 packed_scale;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr(DeepPrefetch)
    {
        packed_scale = F2{scale2, scale2};
        // Keep the packed scale in VGPRs across softmax iterations.
        asm volatile("" : "+v"(packed_scale));
    }
#endif
    constexpr bool InitialScore  = FirstScore;
    const bool use_initial_score = [&] {
        if constexpr(Generic)
            return begin == 0 && (!Causal || a.left < 0);
        else
            return true;
    }();
    // Traverse all key columns before returning to an accumulator, increasing
    // the distance between dependent QK instructions.
    constexpr bool DenseRectangle = !Generic && !Causal && QueryTiles == 16 && KeyTiles == 8;
    constexpr bool DepthFirst     = DenseRectangle;
    static_assert(!DepthFirst || (DQ == 128 && BN == 128));
    // Keep the expensive rescale path out of the common instruction sequence.
    // The expectation must stay at the branch site to preserve its code placement.
    constexpr bool HintRescale =
        DeepPrefetch || (!Generic && !Causal &&
                         (DenseRectangle || (QueryTiles == 2 && KeyTiles == 2) ||
                          (QueryTiles == 5 && KeyTiles == 5)));
    using Operand = V16<T>;
    // Keep casts at their use sites to preserve LLVM's loop operand ordering.
    Operand kc[QKFragments];
    auto keep_operand = [](Operand x) {
#if defined(__HIP_DEVICE_COMPILE__)
        const I8 words = bit_cast<I8>(x);
#pragma unroll
        for(int word = 0; word < 8; ++word)
            asm volatile("" : : "v"(words[word]));
#else
        (void)x;
#endif
    };

    auto read_slice = [&](int buffer, int slice, int i) {
        return read_k32<DQ>(ks[buffer],
                            Pitch,
                            (DepthFirst ? i * 16 : slice * 32 + (i % 2) * 16) + lane % 16,
                            DepthFirst ? slice * 32 : (i / 2) * 32);
    };
    constexpr bool HoistInitialK = InitializeWithGuard;
    if constexpr(HoistInitialK)
    {
        // Initial K is already complete. Keep its read and the Q-buffer reuse
        // barrier outside the unrolled loop; later slices arrive during PV.
#pragma unroll
        for(int i = 0; i < QKFragments; ++i)
        {
            kc[i] = bit_cast<Operand>(read_slice(0, 0, i));
        }
        __syncthreads();
    }
    int stage = 0;
    // The fixed-shape path can favor QK over PV to improve overlap between waves.
    // Softmax runs at priority zero; generic configurations keep both matrices at one.
    __builtin_amdgcn_s_setprio(QKPriority);
    // Each wave executes one barrier per tile: HI after QK, LO before the last PV slice.
    // Four stages keep HI's previous V tile live until it reaches the next barrier.
    auto phase_barrier = [&](auto high) {
        __builtin_amdgcn_sched_barrier(0);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr(decltype(high)::value)
            asm volatile("s_cmp_ge_u32 %0, 4\n"
                         "s_cbranch_scc0 1f\n"
                         "s_wait_dscnt 0\n"
                         "s_barrier_signal -1\n"
                         "s_barrier_wait -1\n"
                         "1:\n"
                         :
                         : "s"(wave)
                         : "scc", "memory");
        else
            asm volatile("s_cmp_lt_u32 %0, 4\n"
                         "s_cbranch_scc0 1f\n"
                         "s_wait_dscnt 0\n"
                         "s_barrier_signal -1\n"
                         "s_barrier_wait -1\n"
                         "1:\n"
                         :
                         : "s"(wave)
                         : "scc", "memory");
#endif
        __builtin_amdgcn_sched_barrier(0);
    };
    auto iteration_body = [&](auto mask_last, auto last_iteration, int start, auto known_prefetch)
        __attribute__((always_inline))
    {
        if constexpr(!HoistInitialK)
        {
            if(start == begin)
            {
                if(wave == 0)
                    wait();
                __syncthreads();
            }
        }
        const int prefetch_start = DeepPrefetch ? start + 2 * BN : 0;
        const int write_stage    = DeepPrefetch ? (stage + 2) & 3 : 0;
        if((wave == 0) && !decltype(last_iteration)::value &&
           (decltype(known_prefetch)::value ||
            ((DeepPrefetch ? prefetch_start : next_tile(start)) < end)))
        {
            const int remaining = DeepPrefetch ? a.sk - prefetch_start : a.sk - start - BN;
            load_tile<BN, Waves, false, 16, DQ>(
                ks[DeepPrefetch ? write_stage : stage ^ 1],
                k + int64_t(DeepPrefetch ? prefetch_start : next_tile(start)) * kstride,
                remaining,
                kstride,
                query_width);
            load_tile<BN, Waves, false, 32, DV>(
                vs[DeepPrefetch ? write_stage : stage ^ 1],
                v + int64_t(DeepPrefetch ? prefetch_start : next_tile(start)) * vstride,
                remaining,
                vstride,
                value_width);
        }

        Operand vr0[VFragments];
        // Keep a small register range live across QK to tune clang's allocation.
        // Empty asm emits no arithmetic; the reserved values never enter attention.
        using Padding = float __attribute__((ext_vector_type(RegPad ? RegPad : 1)));
        Padding reg_padding;

#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr(RegPad)
            asm volatile("" : "=v"(reg_padding));
#endif
        F8 s[QM][BN / 16] = {};

        // Keep the next K slice live while the current slice executes.
#pragma unroll
        for(int i = 0; i < QKFragments; ++i)
        {
            if constexpr(!HoistInitialK)
            {
                if(start == begin)
                {
                    kc[i] = bit_cast<Operand>(read_slice(stage, 0, i));
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int ns = 0; ns < BN / 32; ++ns)
        {

            Operand kn[QKFragments];
            if(ns + 1 < BN / 32)
            {
#pragma unroll
                for(int i = 0; i < QKFragments; ++i)
                {
                    kn[i] = bit_cast<Operand>(read_slice(stage, ns + 1, i));
                }
            }
            else if constexpr(!SoftmaxV)
            {

#pragma unroll
                for(int d = 0; d < VFragments; ++d)
                {
                    vr0[d] = bit_cast<Operand>(read_v32<VP, DV>(vs[stage], d * 16, 0));
                }
            }

            auto accumulate = [&](int qm, int i) {
                const int column = DepthFirst ? i : ns * 2 + i % 2;
                const int depth  = DepthFirst ? ns : i / 2;
                {
                    s[qm][column] = mma(bit_cast<V16<T>>(kc[i]), qr[qm][depth], s[qm][column]);
                }
            };

#pragma unroll
            for(int i = 0; i < QKFragments; ++i)
            {

#pragma unroll
                for(int qm = 0; qm < QM; ++qm)
                    accumulate(qm, i);
            }

            constexpr int chunk = 16;
#pragma unroll
            for(int j = 0; j < 16 / chunk; ++j)
            {
                __builtin_amdgcn_sched_group_barrier(0x100, chunk, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, chunk / 2 * QM, 0);
            }

            __builtin_amdgcn_sched_barrier(0);

            if(ns + 1 < BN / 32)
            {
#pragma unroll
                for(int i = 0; i < QKFragments; ++i)
                    kc[i] = kn[i];
            }
        }

#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr(RegPad)
            asm volatile("" : : "v"(reg_padding));
#endif
        if constexpr(DeepPrefetch)
            phase_barrier(true_type{});
        __builtin_amdgcn_s_setprio(0);

        V16<T> p[QM][BN / 32];
#pragma unroll
        for(int qm = 0; qm < QM; ++qm)
        {
            const int row = row0 + qm * 16 * Waves;
            if constexpr(Generic && Causal)
            {
                if constexpr(decltype(mask_last)::value)
                    if(mask.IsEdgeTile(tile * BM, start, number<BM>{}, number<BN>{}))
                    {
                        // Reuse each row's bounds across its score columns.
                        {
                            const auto range = mask.GetRowRangeUnsigned(row);
                            uint32_t width   = range.at(number<1>{});
                            uint32_t offset =
                                uint32_t(start + lane / 16 * 8) - uint32_t(range.at(number<0>{}));
                            // Keep the empty-row select out of each element's predicate.
                            asm volatile("" : "+v"(width), "+v"(offset));
#pragma unroll
                            for(int n = 0; n < BN / 16; ++n)
#pragma unroll
                                for(int i = 0; i < 8; ++i)
                                    if(offset + uint32_t(n * 16 + i) >= width)
                                        s[qm][n][i] = -INFINITY;
                        }
                    }
            }
            else if constexpr((Causal && decltype(mask_last)::value) || Pad)
            {
                if((Pad && start + BN > a.sk) || (Causal && start + BN > tile * BM))
                {
                    // Combine padding and causal bounds once for this score row.
                    const int last_key = Causal ? (Pad ? min(a.sk - 1, row) : row) : a.sk - 1;
#pragma unroll
                    for(int n = 0; n < BN / 16; ++n)
                    {

#pragma unroll
                        for(int i = 0; i < 8; ++i)
                        {
                            const int col = start + n * 16 + lane / 16 * 8 + i;
                            if(col > last_key)
                                s[qm][n][i] = -INFINITY;
                        }
                    }
                }
            }

            auto local_max = [&](const auto& logits) {
                float local[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
                for(int n = 0; n < BN / 16; ++n)
                {
#pragma unroll
                    for(int i = 0; i < 8; ++i)
                        local[n % 4] = fmaxf(local[n % 4], logits[n][i]);
                }
                const float lm = fmaxf(fmaxf(local[0], local[1]), fmaxf(local[2], local[3]));
                return fmaxf(lm, swap16(lm)) * scale2;
            };
            auto exponentiate = [&](const auto& logits, float base) {
                constexpr int Parts = 2;
                F2 partial[Parts]   = {};
#pragma unroll
                for(int n = 0; n < BN / 16; ++n)
                {
#pragma unroll
                    for(int i = 0; i < 8; i += 2)
                    {
                        const F2 x = __builtin_elementwise_fma(
                            F2{logits[n][i], logits[n][i + 1]},
                            DeepPrefetch ? packed_scale : F2{scale2, scale2},
                            F2{-(Generic && -base == INFINITY ? 0.f : base),
                               -(Generic && -base == INFINITY ? 0.f : base)});
                        const float e0                    = __builtin_amdgcn_exp2f(x[0]);
                        const F2 e                        = {e0, __builtin_amdgcn_exp2f(x[1])};
                        p[qm][n / 2][(n % 2) * 8 + i]     = T(e[0]);
                        p[qm][n / 2][(n % 2) * 8 + i + 1] = T(e[1]);

                        if(n < Parts && i == 0)
                            partial[n % Parts] = e;
                        else
                            partial[n % Parts] += e;
                    }
                }

                F2 total = partial[0];
                total += partial[1];
                return total[0] + total[1];
            };
            float base = maxima[qm];
            if(!InitializeWithGuard && ((start == begin) || (Generic && -base == INFINITY)))
            {
                if constexpr(InitialScore)
                {
                    if(use_initial_score)
                    {
                        // Column zero exists for every valid row, including top-left causal.
                        // Both half-waves choose its score and share the same initial base.
                        const float first       = s[qm][0][0];
                        const float other       = swap16(first);
                        const float valid_first = lane < 16 ? first : other;
                        // The known finite score keeps at least one weight at 2^-8.
                        // A larger score is handled by the guard before multiplying V.
                        base = valid_first * scale2 + 8.f;
                    }
                    else
                        base = local_max(s[qm]);
                }
                else
                    base = local_max(s[qm]);

                maxima[qm] = base;
            }

            float sum     = exponentiate(s[qm], base);
            float row_sum = sum;

            // A nonnegative partial sum <= 2^8 proves each of its exp values <= 2^8.
            // Only the slow path needs the logit maximum. Overflow also enters it.
            {
                if((InitializeWithGuard || (InitialScore && use_initial_score) ||
                    (start != begin)) &&
                   (HintRescale ? __builtin_expect(bool(__any(!(row_sum <= 256.f))), false)
                                : __any(!(row_sum <= 256.f))))
                {
                    auto correct = [&](const auto& logits) {
                        const float candidate = fmaxf(base, local_max(logits));
                        const bool update     = candidate > base + 8.f;
                        if(HintRescale ? __builtin_expect(bool(__any(update)), false)
                                       : __any(update))
                        {
                            const float next = update ? candidate : base;
                            // Another row can enter this wave-wide branch while this
                            // row is fully masked. Preserve it instead of evaluating -inf - -inf.
                            const float alpha =
                                Generic && !update ? 1.f : __builtin_amdgcn_exp2f(base - next);
#pragma unroll
                            for(int d = 0; d < VFragments; ++d)
                                out[qm][d] *= alpha;
                            sums[qm] *= alpha;
                            maxima[qm] = next;
                            sum        = exponentiate(logits, next);
                            row_sum    = sum;
                        }
                    };
                    {
                        correct(s[qm]);
                    }
                }
            }
            // Consume the reduction before PV so its partial sums can die here.

            sums[qm] += row_sum;
            if constexpr(SoftmaxV)
            {
                // Reuse the first query fragment's dead score registers for V.
                if(qm == 0)
                {

#pragma unroll
                    for(int d = 0; d < VFragments; ++d)
                    {
                        vr0[d] = bit_cast<Operand>(read_v32<VP, DV>(vs[stage], d * 16, 0));
                    }
                }
            }
        }

        if constexpr(SetPVPriority)
            __builtin_amdgcn_s_setprio(PVPriority);
        {
            Operand vc[VFragments];
#pragma unroll
            for(int d = 0; d < VFragments; ++d)
            {
                vc[d] = vr0[d];
            }

            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for(int t = 0; t < BN / 32; ++t)
            {
                Operand vn[VFragments];
                if(t + 1 < BN / 32)
                {
#pragma unroll
                    for(int d = 0; d < VFragments; ++d)
                    {
                        vn[d] =
                            bit_cast<Operand>(read_v32<VP, DV>(vs[stage], d * 16, (t + 1) * 32));
                    }
                }
                else if constexpr(!decltype(last_iteration)::value)
                {
                    // All reads of the old V tile finish before its buffer is reused.
                    // Next K is ready here; its first slice overlaps this final PV stage.
                    {
                        if(wave == 0)
                        {
                            if constexpr(DeepPrefetch)
                            {
                                if(decltype(known_prefetch)::value || prefetch_start < end)
                                    __builtin_amdgcn_s_wait_tensorcnt(2);
                                else
                                    wait();
                            }
                            else
                                wait();
                        }
                    }

                    if constexpr(DeepPrefetch)
                        phase_barrier(false_type{});
                    else
                        __syncthreads();
#pragma unroll
                    for(int i = 0; i < QKFragments; ++i)
                    {
                        kc[i] = bit_cast<Operand>(
                            read_slice(DeepPrefetch ? (stage + 1) & 3 : stage ^ 1, 0, i));
                    }
                }

                // Keep each query fragment's PV instructions in one scheduling
                // region. The same P operand feeds all eight output fragments.
                // This is a compiler scheduling boundary, not a workgroup sync.
#pragma unroll
                for(int qm = 0; qm < QM; ++qm)
                {
#pragma unroll
                    for(int d = 0; d < VFragments; ++d)
                    {

                        out[qm][d] = mma(bit_cast<V16<T>>(vc[d]), p[qm][t], out[qm][d]);
                    }

                    __builtin_amdgcn_sched_barrier(0);
                }

                {

                    constexpr int chunk = 16;
#pragma unroll
                    for(int j = 0; j < 16 / chunk; ++j)
                    {
                        __builtin_amdgcn_sched_group_barrier(0x100, chunk, 1);
                        __builtin_amdgcn_sched_group_barrier(0x008, chunk / 2 * QM, 1);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);

                if constexpr(DeepPrefetch && !decltype(last_iteration)::value)
                {
                    if(t + 1 == BN / 32)
                    {
#pragma unroll
                        // Keep half the PV operands live to limit reuse at the next K prefetch.
                        for(int d = 0; d < VFragments / 2; ++d)
                            keep_operand(vc[d]);
                    }
                }
                if(t + 1 < BN / 32)
                {
#pragma unroll
                    for(int d = 0; d < VFragments; ++d)
                        vc[d] = vn[d];
                }
            }
        }

        if constexpr(QKPriority != PVPriority)
            __builtin_amdgcn_s_setprio(QKPriority);
    };
    auto iteration = [&](auto mask_last, auto last_iteration, int start) {
        iteration_body(mask_last, last_iteration, start, std::false_type{});
    };
    if constexpr(Causal && std::is_same_v<Args, StridedArguments>)
    {
        int start          = begin;
        const int full_end = a.left < 0 && a.right == 0
                                 ? min(a.sk, tile * BM + (a.mask_type == 1 ? 0 : a.sk - a.sq) + 1)
                                 : begin;
#pragma unroll PrefixUnroll
        for(; start + BN <= full_end; start += BN, stage ^= 1)
            iteration(std::false_type{}, std::false_type{}, start);
#pragma unroll LoopUnroll
        for(; start < end; start = next_tile(start), stage ^= 1)
            iteration(std::true_type{}, std::false_type{}, start);
    }
    else if constexpr(PeelCausal)
    {
        // For aligned M=N block tiles, only the final K tile can meet the diagonal.
        // Keep its mask outside the unrolled prefix to shorten register lifetimes.
        int start = begin;
#pragma unroll LoopUnroll
        for(; next_tile(start) < end; start += BN, stage ^= 1)
            iteration(std::false_type{}, std::false_type{}, start);
        if(start < end)
            iteration(std::true_type{}, std::false_type{}, start);
    }
    else if constexpr(WideCausal)
    {
        int start          = begin;
        const int full_end = tile * BM;
#pragma unroll 1
        for(; start <= full_end - 4 * BN; start += 4 * BN)
        {
            iteration_body(std::false_type{}, std::false_type{}, start, std::true_type{});
            stage = (stage + 1) & 3;
            iteration_body(std::false_type{}, std::false_type{}, start + BN, std::true_type{});
            stage = (stage + 1) & 3;
            iteration(std::false_type{}, std::false_type{}, start + 2 * BN);
            stage = (stage + 1) & 3;
            iteration(std::false_type{}, std::false_type{}, start + 3 * BN);
            stage = (stage + 1) & 3;
        }
#pragma unroll 1
        for(; start < full_end; start += BN, stage = (stage + 1) & 3)
            iteration(std::false_type{}, std::false_type{}, start);
#pragma unroll 1
        for(; start < end; start += BN, stage = (stage + 1) & 3)
            iteration(std::true_type{}, std::false_type{}, start);
    }
    else if constexpr(UnrollTiles)
    {
        int start = begin;
        // Keep stage indices constant within each four-tile group.
#pragma unroll 1
        for(; start <= end - 4 * BN; start += 4 * BN)
        {
            using KnownPrefetch = std::bool_constant<DeepPrefetch>;
            iteration_body(std::true_type{}, std::false_type{}, start, KnownPrefetch{});
            stage = DeepPrefetch ? (stage + 1) & 3 : stage ^ 1;
            iteration_body(std::true_type{}, std::false_type{}, start + BN, KnownPrefetch{});
            stage = DeepPrefetch ? (stage + 1) & 3 : stage ^ 1;
            iteration(std::true_type{}, std::false_type{}, start + 2 * BN);
            stage = DeepPrefetch ? (stage + 1) & 3 : stage ^ 1;
            iteration(std::true_type{}, std::false_type{}, start + 3 * BN);
            stage = DeepPrefetch ? (stage + 1) & 3 : stage ^ 1;
        }
#pragma unroll 1
        for(; start < end; start += BN, stage = DeepPrefetch ? (stage + 1) & 3 : stage ^ 1)
            iteration(std::true_type{}, std::false_type{}, start);
    }
    else
    {
#pragma unroll LoopUnroll
        for(int start = begin; start < end; start = next_tile(start), stage ^= 1)
            iteration(std::true_type{}, std::false_type{}, start);
    }

    __builtin_amdgcn_s_setprio(0);

    {
        static_assert(BM <= 2 * BN);
        constexpr int OPitch = Pitch;
        T* output_lds        = k_storage.rows;
        // Reuse the now-dead K0 storage after all waves finish their LDS accesses.
        wait();
        __syncthreads();
#pragma unroll
        for(int qm = 0; qm < QM; ++qm)
        {
            sums[qm] += swap16(sums[qm]);
            // These compact BF16 tiles have nonempty rows. Native reciprocal
            // avoids the general division sequence in their output epilogue.
            constexpr bool NativeReciprocal =
                (!Causal && !Generic &&
                 ((QueryTiles == 4 && KeyTiles == 4) || (QueryTiles == 5 && KeyTiles == 5)));
            // Compact rows are nonempty. Correct the reciprocal with one Newton
            // step without the general division sequence's exceptional-value fixup.
            auto refined_reciprocal = [](float sum) {
                float r = ck_tile::rcp(sum);
                r       = __builtin_fmaf(r, __builtin_fmaf(-sum, r, 1.f), r);
                return r;
            };
            const float inv     = NativeReciprocal             ? ck_tile::rcp(sums[qm])
                                  : !Generic                   ? refined_reciprocal(sums[qm])
                                  : Generic && sums[qm] == 0.f ? 0.f
                                                               : 1.f / sums[qm];
            const int local_row = wave * 16 + lane % 16 + qm * 16 * Waves;
#pragma unroll
            for(int d = 0; d < VFragments; ++d)
            {
                V8<T> result{};
#pragma unroll
                for(int i = 0; i < 8; ++i)
                    result[i] = T(out[qm][d][i] * inv);
                __builtin_memcpy(__builtin_assume_aligned(
                                     output_lds + local_row * OPitch + d * 16 + lane / 16 * 8, 16),
                                 &result,
                                 sizeof(result));
            }
        }

        // Each wave stores only its own 16-row fragments, including a partial tail.
#pragma unroll
        for(int qm = 0; qm < QM; ++qm)
        {
            const int local_row = get_warp_id() * 16 + qm * 16 * Waves;
            const int row       = tile * BM + local_row;
            if(FullQ || row < a.sq)
                store_strided<16, DV, OPitch>(output_lds + local_row * OPitch,
                                              o + int64_t(row) * row_stride,
                                              FullQ ? 16 : a.sq - row,
                                              uint32_t(row_stride));
        }
    }

    wait();
#else
    (void)a;
#endif
}

} // namespace ck_tile::detail::fmha_cr
