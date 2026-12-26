// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_wmma_impl.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_wmma_impl_16bit_traits.hpp"

#include <string>
#include <type_traits>

// Head-dimension-split backward for hdim_q = hdim_v = 256 on gfx12 (RDNA4, wave32 WMMA).
//
// The generic gfx12 D256 backward keeps a whole 256-wide row slice per wave and spills. Here a
// work-group of 4 waves splits the head dimension instead: each wave owns 64 columns of Q, K, V,
// dO and of the gradients it produces. The partial QK^T and dO V^T products of the 4 waves are
// summed in LDS in FP32, so every wave sees the full S and dP tile.
//
// Two kernels run after the regular dot(dO, O) kernel, which fills D:
//   DQKernel   : 32 query rows per work-group, loops over 16-key tiles, writes dQ directly.
//   DKDVKernel : 16 keys per work-group, loops over 32-row query tiles, writes dK and dV.
// Neither uses the dQ accumulation workspace, so no convert_dq kernel runs either.
//
// Operands are read with plain 16-byte vector loads, so rows of Q, K, V and dO must be 16-byte
// aligned (hdim 256 without padding, strides a multiple of 8 elements), like the unpadded generic
// instances. dK and dV are written per query head; GQA/MQA reduction is left to the caller as for
// the generic kernels.
namespace ck_tile {

struct FmhaBwdD256Gfx12Kargs
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* do_ptr;
    const void* lse_ptr;
    const void* d_ptr;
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
    index_t stride_do;
    index_t stride_dq;
    index_t stride_dk;
    index_t stride_dv;

    index_t nhead_stride_q;
    index_t nhead_stride_k;
    index_t nhead_stride_v;
    index_t nhead_stride_do;
    index_t nhead_stride_lsed;
    index_t nhead_stride_dq;
    index_t nhead_stride_dk;
    index_t nhead_stride_dv;

    index_t batch_stride_q;
    index_t batch_stride_k;
    index_t batch_stride_v;
    index_t batch_stride_do;
    index_t batch_stride_lsed;
    index_t batch_stride_dq;
    index_t batch_stride_dk;
    index_t batch_stride_dv;

    index_t window_size_left;
    index_t window_size_right;
    index_t mask_type;
};

template <typename DataType_, typename FmhaMask_>
struct FmhaBwdD256Gfx12
{
    using DataType = remove_cvref_t<DataType_>;
    using FmhaMask = remove_cvref_t<FmhaMask_>;
    using Kargs    = FmhaBwdD256Gfx12Kargs;

    static_assert(std::is_same_v<DataType, bf16_t> || std::is_same_v<DataType, fp16_t>);
    static_assert(sizeof(DataType) == 2);

    static constexpr bool kHasMask       = FmhaMask::IsMasking;
    static constexpr index_t kHeadDim    = 256;
    static constexpr index_t kNumWave    = 4;
    static constexpr index_t kWaveDim    = kHeadDim / kNumWave; // head-dim columns owned by a wave
    static constexpr index_t kBlockSize  = kNumWave * 32;
    static constexpr index_t kBlockPerCu = 1;

    static constexpr index_t kQM0 = 32; // DQKernel: query rows per work-group
    static constexpr index_t kQN0 = 16; // DQKernel: keys per loop step
    static constexpr index_t kKM0 = 32; // DKDVKernel: query rows per loop step
    static constexpr index_t kKN0 = 16; // DKDVKernel: keys per work-group

    static constexpr const char* DataTypeName()
    {
        return std::is_same_v<DataType, bf16_t> ? "bf16" : "fp16";
    }

    static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

    template <typename Args>
    CK_TILE_HOST static constexpr Kargs MakeKargs(const Args& a)
    {
        return Kargs{a.q_ptr,
                     a.k_ptr,
                     a.v_ptr,
                     a.do_ptr,
                     a.lse_ptr,
                     a.d_ptr,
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
                     a.stride_do,
                     a.stride_dq,
                     a.stride_dk,
                     a.stride_dv,
                     a.nhead_stride_q,
                     a.nhead_stride_k,
                     a.nhead_stride_v,
                     a.nhead_stride_do,
                     a.nhead_stride_lsed,
                     a.nhead_stride_dq,
                     a.nhead_stride_dk,
                     a.nhead_stride_dv,
                     a.batch_stride_q,
                     a.batch_stride_k,
                     a.batch_stride_v,
                     a.batch_stride_do,
                     a.batch_stride_lsed,
                     a.batch_stride_dq,
                     a.batch_stride_dk,
                     a.batch_stride_dv,
                     a.window_size_left,
                     a.window_size_right,
                     a.mask_type};
    }

#if defined(__gfx120__)
    // 16-bit elements are handled as raw bits; only the WMMA sees them as bf16/fp16.
    using RawVec = ext_vector_t<uint16_t, 8>;
    using F4     = ext_vector_t<float, 4>;
    using Wmma =
        WarpGemmAttributeWmmaImpl<WmmaTraits<gfx120_t, DataType, DataType, float, 16, 16, 16>>;
    using AVec = typename Wmma::AVecType;
    using BVec = typename Wmma::BVecType;
    using CVec = typename Wmma::CVecType;
    static_assert(sizeof(AVec) == sizeof(RawVec) && sizeof(BVec) == sizeof(RawVec));

    struct Ptrs
    {
        const uint16_t* q;
        const uint16_t* k;
        const uint16_t* v;
        const uint16_t* dout;
        const float* lse;
        const float* d;
    };

    CK_TILE_DEVICE static Ptrs GetPtrs(const Kargs& a, index_t i_nhead, index_t i_batch)
    {
        const index_t i_nhead_k = i_nhead / a.nhead_ratio_qk;
        const auto off          = [](index_t i_b, index_t b_stride, index_t i_h, index_t h_stride) {
            return static_cast<long_index_t>(i_b) * b_stride +
                   static_cast<long_index_t>(i_h) * h_stride;
        };
        return Ptrs{static_cast<const uint16_t*>(a.q_ptr) +
                        off(i_batch, a.batch_stride_q, i_nhead, a.nhead_stride_q),
                    static_cast<const uint16_t*>(a.k_ptr) +
                        off(i_batch, a.batch_stride_k, i_nhead_k, a.nhead_stride_k),
                    static_cast<const uint16_t*>(a.v_ptr) +
                        off(i_batch, a.batch_stride_v, i_nhead_k, a.nhead_stride_v),
                    static_cast<const uint16_t*>(a.do_ptr) +
                        off(i_batch, a.batch_stride_do, i_nhead, a.nhead_stride_do),
                    static_cast<const float*>(a.lse_ptr) +
                        off(i_batch, a.batch_stride_lsed, i_nhead, a.nhead_stride_lsed),
                    static_cast<const float*>(a.d_ptr) +
                        off(i_batch, a.batch_stride_lsed, i_nhead, a.nhead_stride_lsed)};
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

    // Row `row` of a row-major [nrow x 256] operand, 8 elements from column `col`; zero past nrow.
    CK_TILE_DEVICE static RawVec
    LoadRow8(const uint16_t* base, index_t stride, index_t row, index_t nrow, index_t col)
    {
        if(row >= nrow)
            return RawVec{0, 0, 0, 0, 0, 0, 0, 0};
        return *reinterpret_cast<const RawVec*>(base + static_cast<long_index_t>(row) * stride +
                                                col);
    }

    // WMMA B operand of K^T for the 16 keys from row0 and head-dim columns col0..col0+15: one
    // transposing 16-byte load per lane. Rows past nrow are clamped; the matching dS is zero.
    CK_TILE_DEVICE static RawVec LoadKT(const uint16_t* base,
                                        index_t stride,
                                        index_t row0,
                                        index_t nrow,
                                        index_t col0,
                                        index_t lane)
    {
        using f16x8_llvm  = __fp16 __attribute__((ext_vector_type(8)));
        const index_t g   = lane / 8;
        const index_t i   = lane % 8;
        const index_t row = min(row0 + i + 8 * (g / 2), nrow - 1);
        const uint16_t* p = base + static_cast<long_index_t>(row) * stride + col0 + 8 * (g % 2);
        auto* gp          = reinterpret_cast<__attribute__((address_space(1))) f16x8_llvm*>(
            reinterpret_cast<uintptr_t>(p));
        return bit_cast<RawVec>(__builtin_amdgcn_global_load_tr_b128_v8f16(gp));
    }

    CK_TILE_DEVICE static void Mma(CVec& c, const RawVec& a, const RawVec& b)
    {
        Wmma{}(c, bit_cast<AVec>(a), bit_cast<BVec>(b));
    }

    // FP32 -> 16-bit bits, round to nearest even (NaN canonicalization is not needed for the
    // finite P and dS values this is used on).
    CK_TILE_DEVICE static uint16_t ToRaw(float f)
    {
        if constexpr(std::is_same_v<DataType, bf16_t>)
        {
            const uint32_t u = bit_cast<uint32_t>(f);
            return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        else
        {
            return bit_cast<uint16_t>(static_cast<_Float16>(f));
        }
    }

    // Natural-log LSE to log2 domain; fully masked rows (-inf) give P = 0 through the mask.
    CK_TILE_DEVICE static float LseLog2(float l)
    {
        return l == -numeric<float>::infinity() ? 0.f : l * log2e_v<float>;
    }

    // Stores rows r (even lane) and r+1 (odd lane) of two adjacent columns as one dword per lane:
    // each lane swaps one value with its row-pair neighbour through DPP.
    CK_TILE_DEVICE static void StorePair(uint16_t* rowp, float f0, float f1, index_t odd)
    {
        const uint32_t v0   = ToRaw(f0);
        const uint32_t v1   = ToRaw(f1);
        const uint32_t send = odd ? v0 : v1;
        const uint32_t recv = static_cast<uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(send), 0xB1, 0xF, 0xF, true));
        const uint32_t lo                  = odd ? recv : v0;
        const uint32_t hi                  = odd ? v1 : recv;
        *reinterpret_cast<uint32_t*>(rowp) = lo | (hi << 16);
    }
#endif // __gfx120__

    struct DQKernel
    {
        using Kargs                          = FmhaBwdD256Gfx12Kargs;
        static constexpr index_t kBlockSize  = FmhaBwdD256Gfx12::kBlockSize;
        static constexpr index_t kBlockPerCu = FmhaBwdD256Gfx12::kBlockPerCu;

        CK_TILE_HOST static std::string GetName()
        {
            return std::string("fmha_bwd_d256_gfx12_dq_") + DataTypeName() + "_" + FmhaMask::name;
        }

        CK_TILE_HOST static constexpr dim3 BlockSize() { return FmhaBwdD256Gfx12::BlockSize(); }

        // Work-group order. Head-major (heads on x) spreads the work-groups running together
        // over all heads instead of one head's rows, which share an [S, H, D] row stride. That is
        // faster for masked and long problems; short unmasked ones keep the sequence-major order.
        CK_TILE_HOST_DEVICE static constexpr bool IsHeadMajor(index_t seqlen_q)
        {
            return kHasMask || seqlen_q >= 2048;
        }

        CK_TILE_HOST static constexpr dim3
        GridSize(index_t batch, index_t nhead_q, index_t seqlen_q)
        {
            const index_t tiles = integer_divide_ceil(seqlen_q, kQM0);
            return IsHeadMajor(seqlen_q) ? dim3(nhead_q, tiles, batch)
                                         : dim3(tiles, nhead_q, batch);
        }

        CK_TILE_DEVICE void operator()(Kargs a) const
        {
#if defined(__gfx120__)
            __shared__ __attribute__((aligned(16))) float s_part[kNumWave][2][kQM0][kQN0];
            __shared__ __attribute__((aligned(16))) uint16_t s_ds[kQM0][kQN0 + 8];

            const index_t tid     = get_thread_id();
            const index_t w       = tid / 32;
            const index_t lane    = tid % 32;
            const bool head_major = IsHeadMajor(a.seqlen_q);
            const index_t i_tile  = static_cast<index_t>(head_major ? blockIdx.y : blockIdx.x);
            const index_t n_tiles = static_cast<index_t>(head_major ? gridDim.y : gridDim.x);
            // Masked rows near the end of Q see the most keys: start them first.
            const index_t i_tile_m = kHasMask ? n_tiles - 1 - i_tile : i_tile;
            const index_t q0       = i_tile_m * kQM0;
            const index_t i_nhead  = static_cast<index_t>(head_major ? blockIdx.x : blockIdx.y);
            const index_t i_batch  = blockIdx.z;
            const index_t Sq       = a.seqlen_q;
            const index_t Sk       = a.seqlen_k;
            const Ptrs p           = GetPtrs(a, i_nhead, i_batch);
            const FmhaMask mask    = MakeMask(a);
            const index_t dcol0    = w * kWaveDim;
            const index_t lr       = lane % 16;
            const index_t lk       = 8 * (lane / 16);
            const float scale_log2 = a.scale * log2e_v<float>;

            RawVec qa[2][4], oa[2][4];
            static_for<0, 2, 1>{}([&](auto mb) {
                static_for<0, 4, 1>{}([&](auto c) {
                    qa[mb][c] =
                        LoadRow8(p.q, a.stride_q, q0 + 16 * mb + lr, Sq, dcol0 + 16 * c + lk);
                    oa[mb][c] =
                        LoadRow8(p.dout, a.stride_do, q0 + 16 * mb + lr, Sq, dcol0 + 16 * c + lk);
                });
            });
            CVec acc[2][4];
            static_for<0, 2, 1>{}(
                [&](auto mb) { static_for<0, 4, 1>{}([&](auto c) { acc[mb][c] = CVec{0.f}; }); });

            const auto [n_begin, n_end] =
                mask.GetTileRangeAlongX(q0, number<kQM0>{}, number<kQN0>{});
            const index_t n_stop = min(n_end, Sk);

            for(index_t n0 = n_begin; n0 < n_stop; n0 += kQN0)
            {
                RawVec kb[4], vb[4];
                static_for<0, 4, 1>{}([&](auto c) {
                    kb[c] = LoadRow8(p.k, a.stride_k, n0 + lr, Sk, dcol0 + 16 * c + lk);
                    vb[c] = LoadRow8(p.v, a.stride_v, n0 + lr, Sk, dcol0 + 16 * c + lk);
                });
                // This wave's 64-column share of S = Q K^T and dP = dO V^T.
                static_for<0, 2, 1>{}([&](auto mb) {
                    CVec sp{0.f}, dpp{0.f};
                    static_for<0, 4, 1>{}([&](auto c) {
                        Mma(sp, qa[mb][c], kb[c]);
                        Mma(dpp, oa[mb][c], vb[c]);
                    });
                    static_for<0, 8, 1>{}([&](auto j) {
                        s_part[w][0][16 * mb + lk + j][lr] = sp[j.value];
                        s_part[w][1][16 * mb + lk + j][lr] = dpp[j.value];
                    });
                });
                block_sync_lds();
                {
                    // Each lane finishes 4 elements of the 32x16 tile: sum the 4 wave partials,
                    // apply the mask and form dS = P * (dP - D).
                    const index_t r  = 8 * w + lane / 4;
                    const index_t c0 = 4 * (lane % 4);
                    const index_t qi = q0 + r;
                    float l2 = 0.f, dval = 0.f;
                    if(qi < Sq)
                    {
                        l2   = LseLog2(p.lse[qi]);
                        dval = p.d[qi];
                    }
                    // The 4 columns of a lane are contiguous: read each wave's partials as one
                    // 16-byte LDS load and add them in wave order.
                    F4 s4{0.f, 0.f, 0.f, 0.f}, dp4{0.f, 0.f, 0.f, 0.f};
                    static_for<0, kNumWave, 1>{}([&](auto ww) {
                        s4 += *reinterpret_cast<const F4*>(&s_part[ww][0][r][c0]);
                        dp4 += *reinterpret_cast<const F4*>(&s_part[ww][1][r][c0]);
                    });
                    static_for<0, 4, 1>{}([&](auto j) {
                        const index_t kj = n0 + c0 + j;
                        const float s    = s4[j.value];
                        const float dp   = dp4[j.value];
                        const bool vis   = qi < Sq && !mask.IsOutOfBound(qi, kj);
                        const float pv   = vis ? exp2f(s * scale_log2 - l2) : 0.f;
                        s_ds[r][c0 + j]  = ToRaw(pv * (dp - dval));
                    });
                }
                block_sync_lds();
                RawVec dsa[2];
                static_for<0, 2, 1>{}([&](auto mb) {
                    dsa[mb] = *reinterpret_cast<const RawVec*>(&s_ds[16 * mb + lr][lk]);
                });
                // dQ += dS K for this wave's columns; K^T comes straight from global memory.
                static_for<0, 4, 1>{}([&](auto c) {
                    const RawVec kt = LoadKT(p.k, a.stride_k, n0, Sk, dcol0 + 16 * c, lane);
                    static_for<0, 2, 1>{}([&](auto mb) { Mma(acc[mb][c], dsa[mb], kt); });
                });
            }

            uint16_t* dq = static_cast<uint16_t*>(a.dq_ptr) +
                           static_cast<long_index_t>(i_batch) * a.batch_stride_dq +
                           static_cast<long_index_t>(i_nhead) * a.nhead_stride_dq;
            if(q0 + kQM0 <= Sq && reinterpret_cast<uintptr_t>(dq) % 4 == 0 &&
               (a.stride_dq & 1) == 0)
            {
                const index_t odd  = lane & 1;
                const index_t col2 = dcol0 + (lr & 14);
                static_for<0, 2, 1>{}([&](auto mb) {
                    static_for<0, 4, 1>{}([&](auto pi) {
                        uint16_t* rowp =
                            dq +
                            static_cast<long_index_t>(q0 + 16 * mb + lk + 2 * pi + odd) *
                                a.stride_dq +
                            col2;
                        static_for<0, 4, 1>{}([&](auto c) {
                            StorePair(rowp + 16 * c,
                                      acc[mb][c][2 * pi.value] * a.scale,
                                      acc[mb][c][2 * pi.value + 1] * a.scale,
                                      odd);
                        });
                    });
                });
            }
            else
            {
                static_for<0, 2, 1>{}([&](auto mb) {
                    static_for<0, 4, 1>{}([&](auto c) {
                        static_for<0, 8, 1>{}([&](auto j) {
                            const index_t qi = q0 + 16 * mb + lk + j;
                            if(qi < Sq)
                                dq[static_cast<long_index_t>(qi) * a.stride_dq + dcol0 + 16 * c +
                                   lr] = ToRaw(acc[mb][c][j.value] * a.scale);
                        });
                    });
                });
            }
#else
            ignore = a;
#endif
        }
    };

    struct DKDVKernel
    {
        using Kargs                          = FmhaBwdD256Gfx12Kargs;
        static constexpr index_t kBlockSize  = FmhaBwdD256Gfx12::kBlockSize;
        static constexpr index_t kBlockPerCu = FmhaBwdD256Gfx12::kBlockPerCu;

        CK_TILE_HOST static std::string GetName()
        {
            return std::string("fmha_bwd_d256_gfx12_dkdv_") + DataTypeName() + "_" + FmhaMask::name;
        }

        CK_TILE_HOST static constexpr dim3 BlockSize() { return FmhaBwdD256Gfx12::BlockSize(); }

        CK_TILE_HOST static constexpr dim3
        GridSize(index_t batch, index_t nhead_q, index_t seqlen_k)
        {
            // Always head-major (heads on x); see DQKernel::IsHeadMajor.
            return dim3(nhead_q, integer_divide_ceil(seqlen_k, kKN0), batch);
        }

        CK_TILE_DEVICE void operator()(Kargs a) const
        {
#if defined(__gfx120__)
            // The FP32 S/dP partials (16 KiB) and the per-wave transposed dO / Q tile (16 KiB)
            // are never live together, so they share one buffer: 18,944 B of LDS in total.
            __shared__ __attribute__((
                aligned(16))) unsigned char s_big[kNumWave * kWaveDim * kKM0 * sizeof(uint16_t)];
            __shared__ __attribute__((aligned(16))) uint16_t s_pt[kKN0][kKM0 + 8];
            __shared__ __attribute__((aligned(16))) uint16_t s_dst[kKN0][kKM0 + 8];
            static_assert(sizeof(s_big) == kNumWave * 2 * kKM0 * kKN0 * sizeof(float));
            auto s_part = reinterpret_cast<float(*)[2][kKM0][kKN0]>(s_big);
            auto s_tmp  = reinterpret_cast<uint16_t(*)[kWaveDim][kKM0]>(s_big);
            // XOR the 16-byte chunk index with (d >> 2) & 3 so the 16-lane reads of a transposed
            // column hit distinct banks.
            const auto swz = [](index_t d, index_t m) {
                return (((m >> 3) ^ ((d >> 2) & 3)) << 3) | (m & 7);
            };

            const index_t tid      = get_thread_id();
            const index_t w        = tid / 32;
            const index_t lane     = tid % 32;
            const index_t n0       = blockIdx.y * kKN0;
            const index_t i_nhead  = blockIdx.x;
            const index_t i_batch  = blockIdx.z;
            const index_t Sq       = a.seqlen_q;
            const index_t Sk       = a.seqlen_k;
            const Ptrs p           = GetPtrs(a, i_nhead, i_batch);
            const FmhaMask mask    = MakeMask(a);
            const index_t dcol0    = w * kWaveDim;
            const index_t lr       = lane % 16;
            const index_t lk       = 8 * (lane / 16);
            const float scale_log2 = a.scale * log2e_v<float>;

            RawVec kb[4], vb[4];
            static_for<0, 4, 1>{}([&](auto c) {
                kb[c] = LoadRow8(p.k, a.stride_k, n0 + lr, Sk, dcol0 + 16 * c + lk);
                vb[c] = LoadRow8(p.v, a.stride_v, n0 + lr, Sk, dcol0 + 16 * c + lk);
            });
            CVec dk[4], dv[4];
            static_for<0, 4, 1>{}([&](auto c) {
                dk[c] = CVec{0.f};
                dv[c] = CVec{0.f};
            });

            const auto [m_begin, m_end] =
                mask.GetTileRangeAlongY(n0, number<kKM0>{}, number<kKN0>{});
            const index_t m_stop = min(m_end, Sq);

            for(index_t m0 = m_begin; m0 < m_stop; m0 += kKM0)
            {
                RawVec qa[2][4], oa[2][4];
                static_for<0, 2, 1>{}([&](auto mb) {
                    static_for<0, 4, 1>{}([&](auto c) {
                        qa[mb][c] =
                            LoadRow8(p.q, a.stride_q, m0 + 16 * mb + lr, Sq, dcol0 + 16 * c + lk);
                        oa[mb][c] = LoadRow8(
                            p.dout, a.stride_do, m0 + 16 * mb + lr, Sq, dcol0 + 16 * c + lk);
                    });
                });
                static_for<0, 2, 1>{}([&](auto mb) {
                    CVec sp{0.f}, dpp{0.f};
                    static_for<0, 4, 1>{}([&](auto c) {
                        Mma(sp, qa[mb][c], kb[c]);
                        Mma(dpp, oa[mb][c], vb[c]);
                    });
                    static_for<0, 8, 1>{}([&](auto j) {
                        s_part[w][0][16 * mb + lk + j][lr] = sp[j.value];
                        s_part[w][1][16 * mb + lk + j][lr] = dpp[j.value];
                    });
                });
                block_sync_lds();
                {
                    const index_t r  = 8 * w + lane / 4;
                    const index_t c0 = 4 * (lane % 4);
                    const index_t qi = m0 + r;
                    float l2 = 0.f, dval = 0.f;
                    if(qi < Sq)
                    {
                        l2   = LseLog2(p.lse[qi]);
                        dval = p.d[qi];
                    }
                    // The 4 columns of a lane are contiguous: read each wave's partials as one
                    // 16-byte LDS load and add them in wave order.
                    F4 s4{0.f, 0.f, 0.f, 0.f}, dp4{0.f, 0.f, 0.f, 0.f};
                    static_for<0, kNumWave, 1>{}([&](auto ww) {
                        s4 += *reinterpret_cast<const F4*>(&s_part[ww][0][r][c0]);
                        dp4 += *reinterpret_cast<const F4*>(&s_part[ww][1][r][c0]);
                    });
                    static_for<0, 4, 1>{}([&](auto j) {
                        const index_t kj = n0 + c0 + j;
                        const float s    = s4[j.value];
                        const float dp   = dp4[j.value];
                        const bool vis   = qi < Sq && !mask.IsOutOfBound(qi, kj);
                        const float pv   = vis ? exp2f(s * scale_log2 - l2) : 0.f;
                        s_pt[c0 + j][r]  = ToRaw(pv);
                        s_dst[c0 + j][r] = ToRaw(pv * (dp - dval));
                    });
                }
                block_sync_lds();
                // The partials are consumed; s_tmp[w] is private to wave w, so dO^T and then Q^T
                // can go through it without further barriers.
                static_for<0, 2, 1>{}([&](auto mb) {
                    static_for<0, 4, 1>{}([&](auto c) {
                        static_for<0, 8, 1>{}([&](auto j) {
                            const index_t d        = 16 * c + lk + j;
                            const index_t m        = 16 * mb + lr;
                            s_tmp[w][d][swz(d, m)] = oa[mb][c][j.value];
                        });
                    });
                });
                static_for<0, 2, 1>{}([&](auto kc) {
                    const RawVec pa = *reinterpret_cast<const RawVec*>(&s_pt[lr][16 * kc + lk]);
                    static_for<0, 4, 1>{}([&](auto c) {
                        const index_t d = 16 * c + lr;
                        const index_t m = 16 * kc + lk;
                        Mma(dv[c], pa, *reinterpret_cast<const RawVec*>(&s_tmp[w][d][swz(d, m)]));
                    });
                });
                static_for<0, 2, 1>{}([&](auto mb) {
                    static_for<0, 4, 1>{}([&](auto c) {
                        static_for<0, 8, 1>{}([&](auto j) {
                            const index_t d        = 16 * c + lk + j;
                            const index_t m        = 16 * mb + lr;
                            s_tmp[w][d][swz(d, m)] = qa[mb][c][j.value];
                        });
                    });
                });
                static_for<0, 2, 1>{}([&](auto kc) {
                    const RawVec dsa = *reinterpret_cast<const RawVec*>(&s_dst[lr][16 * kc + lk]);
                    static_for<0, 4, 1>{}([&](auto c) {
                        const index_t d = 16 * c + lr;
                        const index_t m = 16 * kc + lk;
                        Mma(dk[c], dsa, *reinterpret_cast<const RawVec*>(&s_tmp[w][d][swz(d, m)]));
                    });
                });
            }

            uint16_t* dkp = static_cast<uint16_t*>(a.dk_ptr) +
                            static_cast<long_index_t>(i_batch) * a.batch_stride_dk +
                            static_cast<long_index_t>(i_nhead) * a.nhead_stride_dk;
            uint16_t* dvp = static_cast<uint16_t*>(a.dv_ptr) +
                            static_cast<long_index_t>(i_batch) * a.batch_stride_dv +
                            static_cast<long_index_t>(i_nhead) * a.nhead_stride_dv;
            if(n0 + kKN0 <= Sk && reinterpret_cast<uintptr_t>(dkp) % 4 == 0 &&
               reinterpret_cast<uintptr_t>(dvp) % 4 == 0 && (a.stride_dk & 1) == 0 &&
               (a.stride_dv & 1) == 0)
            {
                const index_t odd  = lane & 1;
                const index_t col2 = dcol0 + (lr & 14);
                static_for<0, 4, 1>{}([&](auto pi) {
                    const long_index_t row = n0 + lk + 2 * pi + odd;
                    uint16_t* dk_row       = dkp + row * a.stride_dk + col2;
                    uint16_t* dv_row       = dvp + row * a.stride_dv + col2;
                    static_for<0, 4, 1>{}([&](auto c) {
                        StorePair(dk_row + 16 * c,
                                  dk[c][2 * pi.value] * a.scale,
                                  dk[c][2 * pi.value + 1] * a.scale,
                                  odd);
                        StorePair(
                            dv_row + 16 * c, dv[c][2 * pi.value], dv[c][2 * pi.value + 1], odd);
                    });
                });
            }
            else
            {
                static_for<0, 4, 1>{}([&](auto c) {
                    static_for<0, 8, 1>{}([&](auto j) {
                        const index_t kj = n0 + lk + j;
                        if(kj < Sk)
                        {
                            const index_t col = dcol0 + 16 * c + lr;
                            dkp[static_cast<long_index_t>(kj) * a.stride_dk + col] =
                                ToRaw(dk[c][j.value] * a.scale);
                            dvp[static_cast<long_index_t>(kj) * a.stride_dv + col] =
                                ToRaw(dv[c][j.value]);
                        }
                    });
                });
            }
#else
            ignore = a;
#endif
        }
    };
};

} // namespace ck_tile
