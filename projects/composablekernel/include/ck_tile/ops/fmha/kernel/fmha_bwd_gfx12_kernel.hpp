// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_wmma_impl.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_wmma_impl_16bit_traits.hpp"

#include <string>
#include <type_traits>

// Backward for hdim_q = hdim_v = 32, 64 or 128 on gfx12 (RDNA4, wave32 WMMA 16x16x16).
//
// Each wave owns 16 query rows (dQ) or 16 keys (dK/dV) over the whole head dimension and keeps its
// accumulators in registers for the whole loop. Two kernels run, in this order, and replace the
// dot(dO, O) kernel as well:
//   DQKernel   : 16 query rows per wave. It first computes D = rowsum(dO * O) for its rows, writes
//                it for DKDVKernel and adds the rows' share of the sink gradient. Per step, the
//                work-group stages kQN keys of K and V (row-major) and of K^T in LDS, then each
//                wave computes S^T = K Q^T and dP^T = V dO^T for its rows and accumulates
//                dQ^T += K^T dS^T.
//   DKDVKernel : 16 keys per wave. Per step, the work-group stages kM query rows of Q and dO
//                (row-major) and of Q^T and dO^T in LDS, then each wave computes S = Q K^T and
//                dP = dO V^T for its keys and accumulates dV^T += dO^T P and dK^T += Q^T dS.
// The products are formed transposed so that every accumulator lane holds one output row: the
// Q/dO (DQKernel) or K/V (DKDVKernel) fragments stay in registers as WMMA B operands, and the
// results are stored as 16-byte rows. Neither kernel uses the dQ accumulation workspace, so no
// convert_dq kernel runs either.
//
// The transposed LDS copies are written with a two-lane DPP exchange, so each lane stores one
// dword for two adjacent rows. P and dS are rounded to the 16-bit type with round to nearest even.
//
// Operands are read with plain 16-byte vector loads, so rows of Q, K, V, O, dO, dQ, dK and dV must
// be 16-byte aligned (unpadded head dimension, strides a multiple of 8 elements), like the unpadded
// generic instances. dK and dV are written per query head; GQA/MQA reduction is left to the caller
// as for the generic kernels.
namespace ck_tile {

struct FmhaBwdGfx12Kargs
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* o_ptr;
    const void* do_ptr;
    const void* lse_ptr;
    void* d_ptr;          // D = rowsum(dO * O): written by DQKernel, read by DKDVKernel
    const void* sink_ptr; // sink scores [nhead] (natural log); nullptr disables the sink
    void* d_sink_ptr;     // sink gradient [nhead], accumulated atomically; nullptr skips it
    void* dq_ptr;
    void* dk_ptr;
    void* dv_ptr;

    index_t seqlen_q;
    index_t seqlen_k;
    index_t nhead_ratio_qk;
    float scale;

    index_t stride_q;
    index_t stride_k;
    index_t stride_v;
    index_t stride_o;
    index_t stride_do;
    index_t stride_dq;
    index_t stride_dk;
    index_t stride_dv;

    index_t nhead_stride_q;
    index_t nhead_stride_k;
    index_t nhead_stride_v;
    index_t nhead_stride_o;
    index_t nhead_stride_do;
    index_t nhead_stride_lsed;
    index_t nhead_stride_dq;
    index_t nhead_stride_dk;
    index_t nhead_stride_dv;

    index_t batch_stride_q;
    index_t batch_stride_k;
    index_t batch_stride_v;
    index_t batch_stride_o;
    index_t batch_stride_do;
    index_t batch_stride_lsed;
    index_t batch_stride_dq;
    index_t batch_stride_dk;
    index_t batch_stride_dv;

    index_t window_size_left;
    index_t window_size_right;
    index_t mask_type;

    // Grid order of the launch: 0 = blockIdx.x walks the sequence tiles, 1 = blockIdx.x walks the
    // heads. Set per kernel by the launch plan.
    index_t head_major;
};

template <typename DataType_, typename FmhaMask_, index_t kHeadDim_>
struct FmhaBwdGfx12
{
    using DataType = remove_cvref_t<DataType_>;
    using FmhaMask = remove_cvref_t<FmhaMask_>;
    using Kargs    = FmhaBwdGfx12Kargs;

    static_assert(std::is_same_v<DataType, bf16_t> || std::is_same_v<DataType, fp16_t>);
    static_assert(sizeof(DataType) == 2);

    static constexpr bool kHasMask       = FmhaMask::IsMasking;
    static constexpr index_t kHeadDim    = kHeadDim_;
    static constexpr index_t kBlockPerCu = 1;
    static_assert(kHeadDim == 32 || kHeadDim == 64 || kHeadDim == 128);

    // 16-column chunks of the head dimension: the K steps of S/dP and the output tiles of a wave.
    static constexpr index_t kNumChunk = kHeadDim / 16;
    // LDS row of a row-major staged tile, padded by 16 bytes against bank conflicts.
    static constexpr index_t kRowBytes = kHeadDim * 2 + 16;

    static constexpr const char* DataTypeName()
    {
        return std::is_same_v<DataType, bf16_t> ? "bf16" : "fp16";
    }

    // The instance family; the launched dQ and dK/dV kernels are chosen per call (see MakePlan).
    CK_TILE_HOST static std::string GetName()
    {
        return std::string("fmha_bwd_gfx12_d") + std::to_string(kHeadDim) + "_" + DataTypeName() +
               "_" + FmhaMask::name;
    }

    template <typename Args>
    CK_TILE_HOST static constexpr Kargs MakeKargs(const Args& a)
    {
        return Kargs{a.q_ptr,
                     a.k_ptr,
                     a.v_ptr,
                     a.o_ptr,
                     a.do_ptr,
                     a.lse_ptr,
                     a.d_ptr,
                     a.sink_ptr,
                     a.d_sink_ptr,
                     a.dq_ptr,
                     a.dk_ptr,
                     a.dv_ptr,
                     a.seqlen_q,
                     a.seqlen_k,
                     a.nhead_q / a.nhead_k,
                     a.scale,
                     a.stride_q,
                     a.stride_k,
                     a.stride_v,
                     a.stride_o,
                     a.stride_do,
                     a.stride_dq,
                     a.stride_dk,
                     a.stride_dv,
                     a.nhead_stride_q,
                     a.nhead_stride_k,
                     a.nhead_stride_v,
                     a.nhead_stride_o,
                     a.nhead_stride_do,
                     a.nhead_stride_lsed,
                     a.nhead_stride_dq,
                     a.nhead_stride_dk,
                     a.nhead_stride_dv,
                     a.batch_stride_q,
                     a.batch_stride_k,
                     a.batch_stride_v,
                     a.batch_stride_o,
                     a.batch_stride_do,
                     a.batch_stride_lsed,
                     a.batch_stride_dq,
                     a.batch_stride_dk,
                     a.batch_stride_dv,
                     a.window_size_left,
                     a.window_size_right,
                     a.mask_type,
                     0};
    }

    // dim3(seq_tiles, nhead, batch), or dim3(nhead, seq_tiles, batch) for head-major order.
    CK_TILE_HOST static constexpr dim3
    MakeGrid(index_t batch, index_t nhead_q, index_t seq_tiles, bool head_major)
    {
        return head_major ? dim3(nhead_q, seq_tiles, batch) : dim3(seq_tiles, nhead_q, batch);
    }

#if defined(__gfx120__)
    // 16-bit elements are handled as raw bits; only the WMMA sees them as bf16/fp16.
    using RawVec = ext_vector_t<uint16_t, 8>;
    using U32x4  = ext_vector_t<uint32_t, 4>;
    using Wmma =
        WarpGemmAttributeWmmaImpl<WmmaTraits<gfx120_t, DataType, DataType, float, 16, 16, 16>>;
    using AVec = typename Wmma::AVecType;
    using BVec = typename Wmma::BVecType;
    using CVec = typename Wmma::CVecType;
    static_assert(sizeof(AVec) == sizeof(RawVec) && sizeof(BVec) == sizeof(RawVec));
    static_assert(sizeof(CVec) == 8 * sizeof(float));

    struct Coord
    {
        index_t i_seq_tile;
        index_t i_nhead;
        index_t i_batch;
    };

    CK_TILE_DEVICE static Coord GetCoord(const Kargs& a)
    {
        if(a.head_major)
            return Coord{static_cast<index_t>(blockIdx.y),
                         static_cast<index_t>(blockIdx.x),
                         static_cast<index_t>(blockIdx.z)};
        return Coord{static_cast<index_t>(blockIdx.x),
                     static_cast<index_t>(blockIdx.y),
                     static_cast<index_t>(blockIdx.z)};
    }

    CK_TILE_DEVICE static index_t GetNumSeqTiles(const Kargs& a)
    {
        return static_cast<index_t>(a.head_major ? gridDim.y : gridDim.x);
    }

    template <typename T>
    CK_TILE_DEVICE static T*
    Offset(T* p, index_t i_b, index_t b_stride, index_t i_h, index_t h_stride)
    {
        return p + static_cast<long_index_t>(i_b) * b_stride +
               static_cast<long_index_t>(i_h) * h_stride;
    }

    CK_TILE_DEVICE static FmhaMask MakeMask(const Kargs& a)
    {
        if constexpr(kHasMask)
            return make_generic_attention_mask_from_lr_window<FmhaMask>(
                a.window_size_left,
                a.window_size_right,
                a.seqlen_q,
                a.seqlen_k,
                a.mask_type == static_cast<index_t>(GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT));
        else
            return FmhaMask{a.seqlen_q, a.seqlen_k};
    }

    CK_TILE_DEVICE static RawVec LoadVec(const uint16_t* p)
    {
        return *reinterpret_cast<const RawVec*>(p);
    }

    CK_TILE_DEVICE static void StoreVec(uint16_t* p, const RawVec& v)
    {
        *reinterpret_cast<RawVec*>(p) = v;
    }

    CK_TILE_DEVICE static RawVec LdsLoad(const char* base, index_t offset)
    {
        return *reinterpret_cast<const RawVec*>(base + offset);
    }

    CK_TILE_DEVICE static void LdsStore(char* base, index_t offset, const RawVec& v)
    {
        *reinterpret_cast<RawVec*>(base + offset) = v;
    }

    CK_TILE_DEVICE static void Mma(CVec& c, const RawVec& a, const RawVec& b)
    {
        Wmma{}(c, bit_cast<AVec>(a), bit_cast<BVec>(b));
    }

    // 8 FP32 values -> 8 16-bit values, round to nearest even. For bf16 each pair is rounded in
    // the integer domain and packed with one v_perm_b32 (no NaN canonicalization: the values are
    // P, dS and finite gradients).
    CK_TILE_DEVICE static RawVec Pack(const CVec& x)
    {
        if constexpr(std::is_same_v<DataType, bf16_t>)
        {
            U32x4 r;
            static_for<0, 4, 1>{}([&](auto i) {
                uint32_t u0 = bit_cast<uint32_t>(x[2 * i.value]);
                uint32_t u1 = bit_cast<uint32_t>(x[2 * i.value + 1]);
                u0 += 0x7fffu + ((u0 >> 16) & 1u);
                u1 += 0x7fffu + ((u1 >> 16) & 1u);
                r[i.value] = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
            });
            return bit_cast<RawVec>(r);
        }
        else
        {
            RawVec r;
            static_for<0, 8, 1>{}([&](auto i) {
                r[i.value] = bit_cast<uint16_t>(static_cast<_Float16>(x[i.value]));
            });
            return r;
        }
    }

    CK_TILE_DEVICE static float ToFloat(uint16_t x)
    {
        if constexpr(std::is_same_v<DataType, bf16_t>)
            return bit_cast<float>(static_cast<uint32_t>(x) << 16);
        else
            return static_cast<float>(bit_cast<_Float16>(x));
    }

    CK_TILE_DEVICE static CVec Scale(CVec x, float s)
    {
        static_for<0, 8, 1>{}([&](auto i) { x[i.value] *= s; });
        return x;
    }

    // Natural-log LSE to log2 domain; fully masked rows (-inf) give P = 0 through the mask.
    CK_TILE_DEVICE static float LseLog2(float l)
    {
        if constexpr(kHasMask)
            return l == -numeric<float>::infinity() ? 0.f : l * log2e_v<float>;
        else
            return l * log2e_v<float>;
    }

    // Transposing store of one 8-element row piece: element p of the lane's vector goes to LDS row
    // p (row_stride bytes apart), at the 2-byte column of the lane's source row. Lanes 2k and 2k+1
    // hold adjacent source rows; they exchange halves through DPP so that each lane writes one
    // dword covering both source rows, for rows 2p + odd.
    CK_TILE_DEVICE static void
    TransposeStore8(char* base, index_t row_stride, const RawVec& v, index_t odd)
    {
        const U32x4 vp = bit_cast<U32x4>(v);
        static_for<0, 4, 1>{}([&](auto p) {
            const uint32_t lo   = vp[p.value] & 0xffffu;
            const uint32_t hi   = vp[p.value] >> 16;
            const uint32_t send = odd ? lo : hi;
            const uint32_t recv = static_cast<uint32_t>(
                __builtin_amdgcn_update_dpp(0, static_cast<int>(send), 0xB1, 0xF, 0xF, true));
            const uint32_t w0                                                     = odd ? recv : lo;
            const uint32_t w1                                                     = odd ? hi : recv;
            *reinterpret_cast<uint32_t*>(base + (2 * p.value + odd) * row_stride) = w0 | (w1 << 16);
        });
    }

    // acc = sum over the head dimension of A (16 rows staged in LDS, kStride bytes per 16-column
    // chunk) times B (the lane's register fragments). The next A chunk is loaded before the
    // current WMMA issues.
    template <index_t kStride>
    CK_TILE_DEVICE static CVec Chain(const char* a_lds, const RawVec (&b)[kNumChunk])
    {
        CVec acc{0.f};
        RawVec cur = LdsLoad(a_lds, 0);
        static_for<0, kNumChunk, 1>{}([&](auto t) {
            RawVec nxt = cur;
            if constexpr(t.value + 1 < kNumChunk)
                nxt = LdsLoad(a_lds, kStride * (t.value + 1));
            Mma(acc, cur, b[t.value]);
            cur = nxt;
        });
        return acc;
    }

    // acc[u] += A_u B for the kNumChunk 16-row output tiles: A_u is staged in LDS kStride bytes
    // apart, B is shared. kDepth A tiles are kept in flight.
    template <index_t kStride, index_t kDepth>
    CK_TILE_DEVICE static void Fan(const char* a_lds, const RawVec& b, CVec (&acc)[kNumChunk])
    {
        static_assert(kDepth >= 1 && kDepth <= kNumChunk);
        RawVec f[kDepth];
        static_for<0, kDepth, 1>{}([&](auto i) { f[i.value] = LdsLoad(a_lds, kStride * i.value); });
        static_for<0, kNumChunk, 1>{}([&](auto u) {
            const RawVec cur = f[u.value % kDepth];
            if constexpr(u.value + kDepth < kNumChunk)
                f[u.value % kDepth] = LdsLoad(a_lds, kStride * (u.value + kDepth));
            Mma(acc[u.value], cur, b);
        });
    }
#endif // __gfx120__

    // ------------------------------------------------------------------------------------- dQ
    template <index_t kNumWave_, bool kTail_>
    struct DQKernel
    {
        using Kargs                          = FmhaBwdGfx12Kargs;
        static constexpr index_t kNumWave    = kNumWave_;
        static constexpr bool kTail          = kTail_;
        static constexpr index_t kBlockSize  = kNumWave * 32;
        static constexpr index_t kBlockPerCu = FmhaBwdGfx12::kBlockPerCu;
        static constexpr index_t kM0         = 16 * kNumWave; // query rows per work-group
        // Keys staged per step: at least 32, and enough that every thread loads whole vectors.
        static constexpr index_t kQN      = max(index_t{32}, 256 * kNumWave / kHeadDim);
        static constexpr index_t kQVec    = kHeadDim * kQN / 8 / kBlockSize; // vectors per thread
        static constexpr index_t kKTRow   = kQN * 2 + 16; // LDS row of K^T (one head-dim column)
        static constexpr index_t kKBytes  = kQN * kRowBytes;
        static constexpr index_t kKTBytes = kHeadDim * kKTRow;
        static_assert(kNumWave == 4 || kNumWave == 8);
        static_assert(kQVec >= 1 && kHeadDim * kQN == 8 * kQVec * kBlockSize);

        CK_TILE_HOST static std::string GetName()
        {
            return std::string("fmha_bwd_gfx12_d") + std::to_string(kHeadDim) + "_dq_" +
                   DataTypeName() + "_" + FmhaMask::name + "_w" + std::to_string(kNumWave) +
                   (kTail ? "_tail" : "");
        }

        CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

        CK_TILE_HOST static constexpr dim3
        GridSize(index_t batch, index_t nhead_q, index_t seqlen_q, bool head_major)
        {
            return MakeGrid(batch, nhead_q, integer_divide_ceil(seqlen_q, kM0), head_major);
        }

        CK_TILE_DEVICE void operator()(Kargs a) const
        {
#if defined(__gfx120__)
            __shared__ __attribute__((aligned(16))) char smem[2 * kKBytes + kKTBytes];
            char* k_rm = smem;
            char* v_rm = smem + kKBytes;
            char* k_t  = smem + 2 * kKBytes;

            const index_t tid     = get_thread_id();
            const index_t wave    = tid / 32;
            const index_t lane    = tid % 32;
            const index_t col     = lane % 16;
            const index_t lane_hi = lane / 16;

            const Coord c = GetCoord(a);
            // Masked rows near the end of Q see the most keys: start them first.
            const index_t i_tile  = kHasMask ? GetNumSeqTiles(a) - 1 - c.i_seq_tile : c.i_seq_tile;
            const index_t q0      = i_tile * kM0;
            const index_t wave_q0 = q0 + 16 * wave;
            const index_t Sq      = a.seqlen_q;
            const index_t Sk      = a.seqlen_k;
            const index_t row     = wave_q0 + col;
            const index_t row_ld  = kTail ? min(row, Sq - 1) : row;
            const index_t i_nhead_k = c.i_nhead / a.nhead_ratio_qk;
            const FmhaMask mask     = MakeMask(a);

            const uint16_t* q_base  = Offset(static_cast<const uint16_t*>(a.q_ptr),
                                            c.i_batch,
                                            a.batch_stride_q,
                                            c.i_nhead,
                                            a.nhead_stride_q);
            const uint16_t* do_base = Offset(static_cast<const uint16_t*>(a.do_ptr),
                                             c.i_batch,
                                             a.batch_stride_do,
                                             c.i_nhead,
                                             a.nhead_stride_do);
            const uint16_t* k_base  = Offset(static_cast<const uint16_t*>(a.k_ptr),
                                            c.i_batch,
                                            a.batch_stride_k,
                                            i_nhead_k,
                                            a.nhead_stride_k);
            const uint16_t* v_base  = Offset(static_cast<const uint16_t*>(a.v_ptr),
                                            c.i_batch,
                                            a.batch_stride_v,
                                            i_nhead_k,
                                            a.nhead_stride_v);
            const float* lse        = Offset(static_cast<const float*>(a.lse_ptr),
                                      c.i_batch,
                                      a.batch_stride_lsed,
                                      c.i_nhead,
                                      a.nhead_stride_lsed);
            const uint16_t* o_base  = Offset(static_cast<const uint16_t*>(a.o_ptr),
                                            c.i_batch,
                                            a.batch_stride_o,
                                            c.i_nhead,
                                            a.nhead_stride_o);

            // This lane's row of Q and dO as WMMA B fragments (n = row, k = head dim).
            RawVec qf[kNumChunk], dof[kNumChunk];
            {
                const uint16_t* qr =
                    q_base + static_cast<long_index_t>(row_ld) * a.stride_q + 8 * lane_hi;
                const uint16_t* dr =
                    do_base + static_cast<long_index_t>(row_ld) * a.stride_do + 8 * lane_hi;
                static_for<0, kNumChunk, 1>{}([&](auto t) {
                    qf[t.value]  = LoadVec(qr + 16 * t.value);
                    dof[t.value] = LoadVec(dr + 16 * t.value);
                });
            }
            const float lse_row    = lse[row_ld];
            const float lse2       = LseLog2(lse_row);
            const float scale_log2 = a.scale * log2e_v<float>;

            // D = rowsum(dO * O). The lane holds half of its row (lane_hi selects the 8-column
            // halves of each chunk), so the two halves meet across lanes l and l ^ 16.
            float dval = 0.f;
            {
                const uint16_t* orow =
                    o_base + static_cast<long_index_t>(row_ld) * a.stride_o + 8 * lane_hi;
                static_for<0, kNumChunk, 1>{}([&](auto t) {
                    const RawVec ov = LoadVec(orow + 16 * t.value);
                    static_for<0, 8, 1>{}([&](auto i) {
                        dval += ToFloat(ov[i.value]) * ToFloat(dof[t.value][i.value]);
                    });
                });
                dval += warp_shuffle(dval, static_cast<uint32_t>(lane ^ 16));
            }
            const bool row_valid = !kTail || row < Sq;
            if(lane_hi == 0 && row_valid)
            {
                Offset(static_cast<float*>(a.d_ptr),
                       c.i_batch,
                       a.batch_stride_lsed,
                       c.i_nhead,
                       a.nhead_stride_lsed)[row] = dval;
            }
            // Sink gradient: d_sink -= sum over rows of exp(sink - lse) * D, as in the dot kernel.
            // Rows with lse = -inf (fully masked, no sink in the forward) contribute nothing.
            if(a.sink_ptr != nullptr && a.d_sink_ptr != nullptr)
            {
                const float sink = static_cast<const float*>(a.sink_ptr)[c.i_nhead];
                float part       = 0.f;
                if(lane_hi == 0 && row_valid && sink != -numeric<float>::infinity() &&
                   lse_row != -numeric<float>::infinity())
                    part = -exp2f((sink - lse_row) * log2e_v<float>) * dval;
                static_for<0, 4, 1>{}([&](auto i) {
                    part += warp_shuffle(part, static_cast<uint32_t>(lane ^ (8 >> i.value)));
                });
                if(lane == 0)
                    atomicAdd(static_cast<float*>(a.d_sink_ptr) + c.i_nhead, part);
            }

            CVec dqt[kNumChunk];
            static_for<0, kNumChunk, 1>{}([&](auto u) { dqt[u.value] = CVec{0.f}; });

            index_t n_begin = 0;
            index_t n_stop  = Sk;
            if constexpr(kHasMask)
            {
                const auto [nb, ne] = mask.GetTileRangeAlongX(q0, number<kM0>{}, number<kQN>{});
                n_begin             = nb;
                n_stop              = min(ne, Sk);
            }

            if(n_begin < n_stop)
            {
                // Staging map: thread -> key row wr, head-dim columns [8 kQVec wcc, +8 kQVec).
                const index_t wr  = tid % kQN;
                const index_t wcc = tid / kQN;
                const index_t odd = wr & 1;
                RawVec kv[kQVec], vv[kQVec];
                auto load_keys = [&](index_t j0) {
                    const index_t r = kTail ? min(j0 + wr, Sk - 1) : j0 + wr;
                    const uint16_t* kg =
                        k_base + static_cast<long_index_t>(r) * a.stride_k + 8 * kQVec * wcc;
                    const uint16_t* vg =
                        v_base + static_cast<long_index_t>(r) * a.stride_v + 8 * kQVec * wcc;
                    static_for<0, kQVec, 1>{}([&](auto i) {
                        kv[i.value] = LoadVec(kg + 8 * i.value);
                        vv[i.value] = LoadVec(vg + 8 * i.value);
                    });
                };
                const char* a_k  = k_rm + col * kRowBytes + 16 * lane_hi;
                const char* a_v  = v_rm + col * kRowBytes + 16 * lane_hi;
                const char* a_kt = k_t + col * kKTRow + 16 * lane_hi;

                load_keys(n_begin);
                for(index_t j0 = n_begin; j0 < n_stop; j0 += kQN)
                {
                    block_sync_lds();
                    static_for<0, kQVec, 1>{}([&](auto i) {
                        LdsStore(k_rm, wr * kRowBytes + 16 * (kQVec * wcc + i.value), kv[i.value]);
                        LdsStore(v_rm, wr * kRowBytes + 16 * (kQVec * wcc + i.value), vv[i.value]);
                    });
                    {
                        char* kt = k_t + (8 * kQVec * wcc) * kKTRow + 2 * (wr & ~index_t{1});
                        static_for<0, kQVec, 1>{}([&](auto i) {
                            TransposeStore8(kt + 8 * i.value * kKTRow, kKTRow, kv[i.value], odd);
                        });
                    }
                    block_sync_lds();
                    if(j0 + kQN < n_stop)
                        load_keys(j0 + kQN);

                    static_for<0, kQN / 16, 1>{}([&](auto sub) {
                        const index_t js = j0 + 16 * sub.value;
                        if((kHasMask || kTail) && sub.value > 0 && js >= n_stop)
                            return;
                        const CVec st  = Chain<32>(a_k + 16 * sub.value * kRowBytes, qf);
                        const CVec dpt = Chain<32>(a_v + 16 * sub.value * kRowBytes, dof);
                        CVec ds;
                        static_for<0, 8, 1>{}([&](auto i) {
                            ds[i.value] =
                                exp2f(st[i.value] * scale_log2 - lse2) * (dpt[i.value] - dval);
                        });
                        if constexpr(kHasMask)
                        {
                            if(mask.IsEdgeTile(wave_q0, js, number<16>{}, number<16>{}))
                            {
                                static_for<0, 8, 1>{}([&](auto i) {
                                    if(mask.IsOutOfBound(row, js + 8 * lane_hi + i.value))
                                        ds[i.value] = 0.f;
                                });
                            }
                        }
                        if constexpr(kTail)
                        {
                            if(js + 16 > Sk)
                            {
                                static_for<0, 8, 1>{}([&](auto i) {
                                    if(js + 8 * lane_hi + i.value >= Sk)
                                        ds[i.value] = 0.f;
                                });
                            }
                        }
                        Fan<16 * kKTRow, kNumChunk>(a_kt + 32 * sub.value, Pack(ds), dqt);
                    });
                }
            }

            if(kTail && row >= Sq)
                return;
            uint16_t* dq = Offset(static_cast<uint16_t*>(a.dq_ptr),
                                  c.i_batch,
                                  a.batch_stride_dq,
                                  c.i_nhead,
                                  a.nhead_stride_dq) +
                           static_cast<long_index_t>(row) * a.stride_dq + 8 * lane_hi;
            static_for<0, kNumChunk, 1>{}(
                [&](auto u) { StoreVec(dq + 16 * u.value, Pack(Scale(dqt[u.value], a.scale))); });
#else
            ignore = a;
#endif
        }
    };

    // ----------------------------------------------------------------------------------- dK, dV
    template <index_t kNumWave_, bool kTail_>
    struct DKDVKernel
    {
        using Kargs                          = FmhaBwdGfx12Kargs;
        static constexpr index_t kNumWave    = kNumWave_;
        static constexpr bool kTail          = kTail_;
        static constexpr index_t kBlockSize  = kNumWave * 32;
        static constexpr index_t kBlockPerCu = FmhaBwdGfx12::kBlockPerCu;
        static constexpr index_t kN0         = 16 * kNumWave; // keys per work-group
        // Query rows staged per step: at least 16, and enough that every thread loads whole
        // vectors.
        static constexpr index_t kM      = max(index_t{16}, 256 * kNumWave / kHeadDim);
        static constexpr index_t kRVec   = kHeadDim * kM / 8 / kBlockSize; // vectors per thread
        static constexpr index_t kQBytes = kM * kRowBytes;                 // row-major Q or dO
        // LDS row of Q^T or dO^T (one head-dim column): 16 rows of 32 bytes are contiguous
        // across the lanes of a WMMA load; longer rows are padded by 16 bytes.
        static constexpr index_t kTRow     = kM == 16 ? 32 : kM * 2 + 16;
        static constexpr index_t kTBytes   = kHeadDim * kTRow;       // Q^T or dO^T
        static constexpr index_t kLsBytes  = kTail ? 2 * kM * 4 : 0; // LSE and D of the step
        static constexpr index_t kBufBytes = 2 * kQBytes + 2 * kTBytes + kLsBytes;
        // Double-buffered staging: one barrier per step. Used where the extra LDS does not limit
        // occupancy and the loop is long or irregular enough to profit.
        static constexpr bool kDoubleBuffer = kNumWave == 8 && (kHasMask || kTail);
        static constexpr index_t kFanDepth =
            min(kNumWave == 8 ? index_t{2} : index_t{1}, kNumChunk);
        static_assert(kNumWave == 4 || kNumWave == 8);
        static_assert(kRVec >= 1 && kHeadDim * kM == 8 * kRVec * kBlockSize);
        static_assert(2 * kM <= kBlockSize);

        CK_TILE_HOST static std::string GetName()
        {
            return std::string("fmha_bwd_gfx12_d") + std::to_string(kHeadDim) + "_dkdv_" +
                   DataTypeName() + "_" + FmhaMask::name + "_w" + std::to_string(kNumWave) +
                   (kTail ? "_tail" : "");
        }

        CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

        CK_TILE_HOST static constexpr dim3
        GridSize(index_t batch, index_t nhead_q, index_t seqlen_k, bool head_major)
        {
            return MakeGrid(batch, nhead_q, integer_divide_ceil(seqlen_k, kN0), head_major);
        }

        CK_TILE_DEVICE void operator()(Kargs a) const
        {
#if defined(__gfx120__)
            __shared__ __attribute__((aligned(32))) char smem[(kDoubleBuffer ? 2 : 1) * kBufBytes];
            char* q_rm    = smem;
            char* do_rm   = smem + kQBytes;
            char* q_t     = smem + 2 * kQBytes;
            char* do_t    = q_t + kTBytes;
            float* ls_lds = reinterpret_cast<float*>(do_t + kTBytes);

            const index_t tid     = get_thread_id();
            const index_t wave    = tid / 32;
            const index_t lane    = tid % 32;
            const index_t col     = lane % 16;
            const index_t lane_hi = lane / 16;

            const Coord c           = GetCoord(a);
            const index_t k0        = c.i_seq_tile * kN0;
            const index_t wave_k0   = k0 + 16 * wave;
            const index_t key       = wave_k0 + col;
            const index_t Sq        = a.seqlen_q;
            const index_t Sk        = a.seqlen_k;
            const index_t last_q    = Sq - 1;
            const index_t i_nhead_k = c.i_nhead / a.nhead_ratio_qk;
            const FmhaMask mask     = MakeMask(a);

            const uint16_t* q_base  = Offset(static_cast<const uint16_t*>(a.q_ptr),
                                            c.i_batch,
                                            a.batch_stride_q,
                                            c.i_nhead,
                                            a.nhead_stride_q);
            const uint16_t* do_base = Offset(static_cast<const uint16_t*>(a.do_ptr),
                                             c.i_batch,
                                             a.batch_stride_do,
                                             c.i_nhead,
                                             a.nhead_stride_do);
            const float* lse        = Offset(static_cast<const float*>(a.lse_ptr),
                                      c.i_batch,
                                      a.batch_stride_lsed,
                                      c.i_nhead,
                                      a.nhead_stride_lsed);
            const float* dsum       = Offset(static_cast<const float*>(a.d_ptr),
                                       c.i_batch,
                                       a.batch_stride_lsed,
                                       c.i_nhead,
                                       a.nhead_stride_lsed);

            CVec dkt[kNumChunk], dvt[kNumChunk];
            static_for<0, kNumChunk, 1>{}([&](auto u) {
                dkt[u.value] = CVec{0.f};
                dvt[u.value] = CVec{0.f};
            });

            index_t m_begin = 0;
            index_t m_stop  = Sq;
            if constexpr(kHasMask)
            {
                const auto [mb, me] = mask.GetTileRangeAlongY(k0, number<kM>{}, number<kN0>{});
                m_begin             = mb;
                m_stop              = min(me, Sq);
            }

            if(m_begin < m_stop)
            {
                // This lane's key of K and V as WMMA B fragments (n = key, k = head dim).
                RawVec kf[kNumChunk], vf[kNumChunk];
                {
                    const index_t key_ld = kTail ? min(key, Sk - 1) : key;
                    const uint16_t* kr   = Offset(static_cast<const uint16_t*>(a.k_ptr),
                                                c.i_batch,
                                                a.batch_stride_k,
                                                i_nhead_k,
                                                a.nhead_stride_k) +
                                         static_cast<long_index_t>(key_ld) * a.stride_k +
                                         8 * lane_hi;
                    const uint16_t* vr = Offset(static_cast<const uint16_t*>(a.v_ptr),
                                                c.i_batch,
                                                a.batch_stride_v,
                                                i_nhead_k,
                                                a.nhead_stride_v) +
                                         static_cast<long_index_t>(key_ld) * a.stride_v +
                                         8 * lane_hi;
                    static_for<0, kNumChunk, 1>{}([&](auto t) {
                        kf[t.value] = LoadVec(kr + 16 * t.value);
                        vf[t.value] = LoadVec(vr + 16 * t.value);
                    });
                }

                // Staging map: thread -> query row wr, head-dim columns [8 kRVec wcc, +8 kRVec).
                const index_t wr       = tid % kM;
                const index_t wcc      = tid / kM;
                const index_t odd      = wr & 1;
                const char* a_rm_q     = q_rm + col * kRowBytes + 16 * lane_hi;
                const char* a_rm_do    = do_rm + col * kRowBytes + 16 * lane_hi;
                const char* a_t_q      = q_t + col * kTRow + 16 * lane_hi;
                const char* a_t_do     = do_t + col * kTRow + 16 * lane_hi;
                const float scale_log2 = a.scale * log2e_v<float>;

                RawVec qv[kRVec], dov[kRVec];
                auto load_rows = [&](index_t m0) {
                    const index_t r = kTail ? min(m0 + wr, last_q) : m0 + wr;
                    const uint16_t* qg =
                        q_base + static_cast<long_index_t>(r) * a.stride_q + 8 * kRVec * wcc;
                    const uint16_t* dg =
                        do_base + static_cast<long_index_t>(r) * a.stride_do + 8 * kRVec * wcc;
                    static_for<0, kRVec, 1>{}([&](auto i) {
                        qv[i.value]  = LoadVec(qg + 8 * i.value);
                        dov[i.value] = LoadVec(dg + 8 * i.value);
                    });
                };
                // kTail: the step's LSE (threads 0..kM-1) and D (kM..2kM-1) go through LDS, so
                // that unaligned or clamped rows need no per-lane global loads.
                const float* ls_src  = tid < kM ? lse : dsum;
                const index_t ls_row = tid % kM;
                auto load_ls         = [&](index_t m0) {
                    return tid < 2 * kM ? ls_src[min(m0 + ls_row, last_q)] : 0.f;
                };
                auto write_lds = [&](index_t off, float ls_val) {
                    static_for<0, kRVec, 1>{}([&](auto i) {
                        LdsStore(
                            q_rm + off, wr * kRowBytes + 16 * (kRVec * wcc + i.value), qv[i.value]);
                        LdsStore(do_rm + off,
                                 wr * kRowBytes + 16 * (kRVec * wcc + i.value),
                                 dov[i.value]);
                    });
                    char* qt  = q_t + off + (8 * kRVec * wcc) * kTRow + 2 * (wr & ~index_t{1});
                    char* dot = do_t + off + (8 * kRVec * wcc) * kTRow + 2 * (wr & ~index_t{1});
                    static_for<0, kRVec, 1>{}([&](auto i) {
                        TransposeStore8(qt + 8 * i.value * kTRow, kTRow, qv[i.value], odd);
                        TransposeStore8(dot + 8 * i.value * kTRow, kTRow, dov[i.value], odd);
                    });
                    if constexpr(kTail)
                    {
                        if(tid < 2 * kM)
                            reinterpret_cast<float*>(reinterpret_cast<char*>(ls_lds) + off)[tid] =
                                ls_val;
                    }
                };

                // One kM-row step on the staged buffer at byte offset `off`.
                auto compute = [&](index_t m0, index_t off) {
                    const float* ls_cur =
                        reinterpret_cast<const float*>(reinterpret_cast<const char*>(ls_lds) + off);
                    static_for<0, kM / 16, 1>{}([&](auto sub) {
                        const index_t ms = m0 + 16 * sub.value;
                        if((kHasMask || kTail) && sub.value > 0 && ms >= m_stop)
                            return;
                        CVec lse_v, d_v;
                        if constexpr(kTail)
                        {
                            lse_v = *reinterpret_cast<const CVec*>(ls_cur + 16 * sub.value +
                                                                   8 * lane_hi);
                            d_v   = *reinterpret_cast<const CVec*>(ls_cur + kM + 16 * sub.value +
                                                                 8 * lane_hi);
                        }
                        else
                        {
                            lse_v = *reinterpret_cast<const CVec*>(lse + ms + 8 * lane_hi);
                            d_v   = *reinterpret_cast<const CVec*>(dsum + ms + 8 * lane_hi);
                        }
                        const CVec s = Chain<32>(a_rm_q + off + 16 * sub.value * kRowBytes, kf);
                        CVec p;
                        static_for<0, 8, 1>{}([&](auto i) {
                            p[i.value] = exp2f(s[i.value] * scale_log2 - LseLog2(lse_v[i.value]));
                        });
                        if constexpr(kHasMask)
                        {
                            if(mask.IsEdgeTile(ms, wave_k0, number<16>{}, number<16>{}))
                            {
                                static_for<0, 8, 1>{}([&](auto i) {
                                    if(mask.IsOutOfBound(ms + 8 * lane_hi + i.value, key))
                                        p[i.value] = 0.f;
                                });
                            }
                        }
                        if constexpr(kTail)
                        {
                            if(ms + 16 > Sq)
                            {
                                static_for<0, 8, 1>{}([&](auto i) {
                                    if(ms + 8 * lane_hi + i.value > last_q)
                                        p[i.value] = 0.f;
                                });
                            }
                        }
                        Fan<16 * kTRow, kFanDepth>(a_t_do + off + 32 * sub.value, Pack(p), dvt);
                        const CVec dp = Chain<32>(a_rm_do + off + 16 * sub.value * kRowBytes, vf);
                        CVec ds;
                        static_for<0, 8, 1>{}([&](auto i) {
                            ds[i.value] = p[i.value] * (dp[i.value] - d_v[i.value]);
                        });
                        Fan<16 * kTRow, kFanDepth>(a_t_q + off + 32 * sub.value, Pack(ds), dkt);
                    });
                };

                float ls = 0.f;
                load_rows(m_begin);
                if constexpr(kTail)
                    ls = load_ls(m_begin);

                if constexpr(kDoubleBuffer)
                {
                    index_t off = 0;
                    write_lds(0, ls);
                    block_sync_lds();
                    if(m_begin + kM < m_stop)
                    {
                        load_rows(m_begin + kM);
                        if constexpr(kTail)
                            ls = load_ls(m_begin + kM);
                    }
                    for(index_t m0 = m_begin; m0 < m_stop; m0 += kM)
                    {
                        compute(m0, off);
                        if(m0 + kM < m_stop)
                        {
                            off ^= kBufBytes;
                            write_lds(off, ls);
                            block_sync_lds();
                            if(m0 + 2 * kM < m_stop)
                            {
                                load_rows(m0 + 2 * kM);
                                if constexpr(kTail)
                                    ls = load_ls(m0 + 2 * kM);
                            }
                        }
                    }
                }
                else
                {
                    for(index_t m0 = m_begin; m0 < m_stop; m0 += kM)
                    {
                        block_sync_lds();
                        write_lds(0, ls);
                        block_sync_lds();
                        if(m0 + kM < m_stop)
                        {
                            load_rows(m0 + kM);
                            if constexpr(kTail)
                                ls = load_ls(m0 + kM);
                        }
                        compute(m0, 0);
                    }
                }
            }

            if(kTail && key >= Sk)
                return;
            uint16_t* dk = Offset(static_cast<uint16_t*>(a.dk_ptr),
                                  c.i_batch,
                                  a.batch_stride_dk,
                                  c.i_nhead,
                                  a.nhead_stride_dk) +
                           static_cast<long_index_t>(key) * a.stride_dk + 8 * lane_hi;
            uint16_t* dvp = Offset(static_cast<uint16_t*>(a.dv_ptr),
                                   c.i_batch,
                                   a.batch_stride_dv,
                                   c.i_nhead,
                                   a.nhead_stride_dv) +
                            static_cast<long_index_t>(key) * a.stride_dv + 8 * lane_hi;
            static_for<0, kNumChunk, 1>{}([&](auto u) {
                StoreVec(dk + 16 * u.value, Pack(Scale(dkt[u.value], a.scale)));
                StoreVec(dvp + 16 * u.value, Pack(dvt[u.value]));
            });
#else
            ignore = a;
#endif
        }
    };

    // ------------------------------------------------------------------------------ launch plan
    struct Plan
    {
        index_t dq_waves;
        bool dq_tail;
        bool dq_head_major;
        index_t dkdv_waves;
        bool dkdv_tail;
        bool dkdv_head_major;
    };

    // 8 waves per work-group where the grid still fills the device and the length is a multiple
    // of 128 (or not a multiple of 64, where the tail instance runs anyway); otherwise 4.
    CK_TILE_HOST static index_t
    PickWaves(index_t seqlen, index_t batch, index_t nhead, index_t num_cus)
    {
        const index_t tiles8     = batch * nhead * integer_divide_ceil(seqlen, 128);
        const index_t min_blocks = kHasMask ? 4 * num_cus : num_cus;
        if(tiles8 < min_blocks)
            return 4;
        return (seqlen % 128 == 0 || seqlen % 64 != 0) ? 8 : 4;
    }

    CK_TILE_HOST static Plan MakePlan(const Kargs& a, index_t batch, index_t nhead, index_t num_cus)
    {
        const index_t Sq = a.seqlen_q;
        const index_t Sk = a.seqlen_k;
        Plan p{};
        p.dq_waves      = PickWaves(Sq, batch, nhead, num_cus);
        p.dq_head_major = Sk <= 1024;
        p.dq_tail       = Sq % (16 * p.dq_waves) != 0 ||
                    Sk % (p.dq_waves == 8 ? DQKernel<8, false>::kQN : DQKernel<4, false>::kQN) != 0;
        // hdim 32 with a mask: the dK/dV step is short, and 4-wave work-groups (twice as many)
        // balance the uneven per-key work better (about 5% faster at causal 2K-4K).
        p.dkdv_waves      = kHeadDim == 32 && kHasMask ? 4 : PickWaves(Sk, batch, nhead, num_cus);
        p.dkdv_head_major = Sk >= 2048;
        const index_t km  = p.dkdv_waves == 8 ? DKDVKernel<8, false>::kM : DKDVKernel<4, false>::kM;
        // The untailed instance reads 8 consecutive LSE/D values per lane as one 32-byte load.
        const bool lse_aligned = a.nhead_stride_lsed % 8 == 0 && a.batch_stride_lsed % 8 == 0 &&
                                 reinterpret_cast<uintptr_t>(a.lse_ptr) % 32 == 0 &&
                                 reinterpret_cast<uintptr_t>(a.d_ptr) % 32 == 0;
        p.dkdv_tail = Sk % (16 * p.dkdv_waves) != 0 || Sq % km != 0 || !lse_aligned;
        return p;
    }

    // Calls f(DQKernel<...>{}, DKDVKernel<...>{}) with the instances the plan selects.
    template <typename F>
    CK_TILE_HOST static decltype(auto) Dispatch(const Plan& p, F&& f)
    {
        auto with_dkdv = [&](auto dq) -> decltype(auto) {
            if(p.dkdv_waves == 8)
                return p.dkdv_tail ? f(dq, DKDVKernel<8, true>{}) : f(dq, DKDVKernel<8, false>{});
            return p.dkdv_tail ? f(dq, DKDVKernel<4, true>{}) : f(dq, DKDVKernel<4, false>{});
        };
        if(p.dq_waves == 8)
            return p.dq_tail ? with_dkdv(DQKernel<8, true>{}) : with_dkdv(DQKernel<8, false>{});
        return p.dq_tail ? with_dkdv(DQKernel<4, true>{}) : with_dkdv(DQKernel<4, false>{});
    }
};

} // namespace ck_tile
