// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ck_tile {

namespace detail {

struct FmhaGfx115SchedPrimitives
{
    static constexpr int kSchedMfma   = 0x008;
    static constexpr int kSchedDsRead = 0x100;

    static constexpr float kLog2e    = 1.44269504088896340736f;
    static constexpr float kInvLog2e = 0.69314718055994530942f;

    CK_TILE_DEVICE static float Exp2Fast(float x)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_exp2f(x);
#else
        return exp2f(x);
#endif
    }

    CK_TILE_DEVICE static float SwapHalfF32(float v)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        const uint32_t u = bit_cast<uint32_t>(v);
        const uint32_t w = __builtin_amdgcn_permlanex16(0, u, 0x76543210, 0xfedcba98, false, true);
        return bit_cast<float>(w);
#else
        return v;
#endif
    }

    CK_TILE_DEVICE static uint32_t BytePerm(uint32_t hi, uint32_t lo, uint32_t sel)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        return __builtin_amdgcn_perm(hi, lo, sel);
#else
        (void)hi;
        (void)lo;
        (void)sel;
        return 0u;
#endif
    }

    template <typename DataType>
    CK_TILE_DEVICE static uint32_t PackF32x2To16x2(float a, float b)
    {
        if constexpr(std::is_same_v<DataType, bf16_t>)
        {
            // Round-to-nearest-even for finite non-negative softmax probabilities in [0, 1].
            uint32_t ua = bit_cast<uint32_t>(a);
            ua += 0x7fffu + ((ua >> 16) & 1u);
            uint32_t ub = bit_cast<uint32_t>(b);
            ub += 0x7fffu + ((ub >> 16) & 1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
            return BytePerm(ub, ua, 0x07060302u);
#else
            return (ua >> 16) | (ub & 0xffff0000u);
#endif
        }
        else
        {
            static_assert(std::is_same_v<DataType, half_t>,
                          "qr_gfx115_sched supports half_t and bf16_t only");
            // Round-to-nearest-even to match the BF16 path and stock qr's FP16 path
            // (CK_TILE_USE_PK_FP16_TILE_CAST is 0 by default).
            const half_t ha = type_convert<half_t>(a);
            const half_t hb = type_convert<half_t>(b);
            return static_cast<uint32_t>(bit_cast<uint16_t>(ha)) |
                   (static_cast<uint32_t>(bit_cast<uint16_t>(hb)) << 16);
        }
    }

    CK_TILE_DEVICE static int16x16_t PermuteU32x4ToWmmaB(const uint32_t v_in[4], int lane)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        const uint32_t sel0 = (lane < 16) ? 0x05040100u : 0x01000504u;
        const uint32_t sel1 = (lane < 16) ? 0x07060302u : 0x03020706u;

        uint32_t out_u32[8];
#pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            const uint32_t v = v_in[i];
            const uint32_t w =
                __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false, true);
            out_u32[2 * i + 0] = __builtin_amdgcn_perm(w, v, sel0);
            out_u32[2 * i + 1] = __builtin_amdgcn_perm(w, v, sel1);
        }
        int16x16_t res;
        __builtin_memcpy(&res, out_u32, sizeof(res));
        return res;
#else
        (void)v_in;
        (void)lane;
        return int16x16_t{};
#endif
    }

    template <typename DataType>
    CK_TILE_DEVICE static uint32x4_t LoadGlobalU32x4(const DataType* ptr)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using GlobalU32x4Ptr = const uint32x4_t __attribute__((address_space(1)))*;
        const auto* gptr     = reinterpret_cast<GlobalU32x4Ptr>(reinterpret_cast<uintptr_t>(ptr));
        return *gptr;
#else
        uint32x4_t v;
        __builtin_memcpy(&v, __builtin_assume_aligned(ptr, 16), sizeof(v));
        return v;
#endif
    }

    template <typename DataType>
    CK_TILE_DEVICE static int16x16_t LoadGlobalInt16x16(const DataType* ptr)
    {
        const uint32x4_t a    = LoadGlobalU32x4(ptr);
        const uint32x4_t b    = LoadGlobalU32x4(ptr + 8);
        const uint32_t tmp[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        int16x16_t res;
        __builtin_memcpy(&res, tmp, sizeof(res));
        return res;
    }

    template <typename DataType>
    CK_TILE_DEVICE static uint32x4_t LoadLdsU32x4(const DataType* ptr)
    {
        uint32x4_t v;
        __builtin_memcpy(&v, __builtin_assume_aligned(ptr, 16), sizeof(v));
        return v;
    }

    template <typename DataType>
    CK_TILE_DEVICE static void StoreLdsU32x4(DataType* ptr, const uint32x4_t& v)
    {
        __builtin_memcpy(__builtin_assume_aligned(ptr, 16), &v, sizeof(v));
    }

    template <typename DataType>
    CK_TILE_DEVICE static void StoreLdsU32x2(DataType* ptr, const uint32x2_t& v)
    {
        __builtin_memcpy(__builtin_assume_aligned(ptr, 8), &v, sizeof(v));
    }

    template <typename DataType>
    CK_TILE_DEVICE static int16x16_t LoadLdsInt16x16(const DataType* ptr)
    {
        const uint32x4_t a    = LoadLdsU32x4(ptr);
        const uint32x4_t b    = LoadLdsU32x4(ptr + 8);
        const uint32_t tmp[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        int16x16_t res;
        __builtin_memcpy(&res, tmp, sizeof(res));
        return res;
    }

    template <typename DataType>
    CK_TILE_DEVICE static fp32x8_t
    Wmma16x16x16F32(const int16x16_t& a, const int16x16_t& b, const fp32x8_t& c)
    {
        static_assert(std::is_same_v<DataType, half_t> || std::is_same_v<DataType, bf16_t>,
                      "qr_gfx115_sched supports half_t and bf16_t only");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        using CompilerTarget = decltype(core::arch::get_compiler_target());
        using MmaOp          = core::arch::mma::amdgcn_mma<DataType,
                                                           DataType,
                                                           fp32_t,
                                                           16u,
                                                           16u,
                                                           16u,
                                                           CompilerTarget,
                                                           core::arch::mma::MmaOpFamily::DENSE>;
        static_assert(!std::is_same_v<typename MmaOp::OpType, core::arch::mma::Unsupported>);
        return MmaOp::exec(
            bit_cast<typename MmaOp::AVecType>(a), bit_cast<typename MmaOp::BVecType>(b), c);
#else
        (void)a;
        (void)b;
        return c;
#endif
    }

    CK_TILE_DEVICE static int16x16_t PackU4PairToInt16x16(const uint32x4_t& a, const uint32x4_t& b)
    {
        const uint32_t tmp[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        int16x16_t res;
        __builtin_memcpy(&res, tmp, sizeof(res));
        return res;
    }

    CK_TILE_HOST_DEVICE static constexpr int VSwizzleIdx4(int d)
    {
        return ((d >> 1) ^ (d >> 3)) & 3;
    }

    template <typename DataType>
    CK_TILE_DEVICE static void Qk4WmmaSwz16Pipelined(
        fp32x8_t s_acc[4], const int16x16_t& qa, const uint32x4_t* k_lds, int l16, int c0, int c1)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        int16x16_t kb0 =
            PackU4PairToInt16x16(k_lds[(0 * 16 + l16) * 16 + c0], k_lds[(0 * 16 + l16) * 16 + c1]);
        int16x16_t kb1 =
            PackU4PairToInt16x16(k_lds[(1 * 16 + l16) * 16 + c0], k_lds[(1 * 16 + l16) * 16 + c1]);
        s_acc[0] = Wmma16x16x16F32<DataType>(kb0, qa, s_acc[0]);
        kb0 =
            PackU4PairToInt16x16(k_lds[(2 * 16 + l16) * 16 + c0], k_lds[(2 * 16 + l16) * 16 + c1]);
        s_acc[1] = Wmma16x16x16F32<DataType>(kb1, qa, s_acc[1]);
        kb1 =
            PackU4PairToInt16x16(k_lds[(3 * 16 + l16) * 16 + c0], k_lds[(3 * 16 + l16) * 16 + c1]);
        s_acc[2] = Wmma16x16x16F32<DataType>(kb0, qa, s_acc[2]);
        s_acc[3] = Wmma16x16x16F32<DataType>(kb1, qa, s_acc[3]);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 4, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 1, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 2, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 1, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 2, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 2, 0);
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    template <typename DataType>
    CK_TILE_DEVICE static void Pv8WmmaSwz4Pipelined(fp32x8_t o_acc[8],
                                                    const int16x16_t& pb,
                                                    const uint32x4_t* v_lds,
                                                    int d_base,
                                                    int l16,
                                                    int kt)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        auto load_va = [&](int dt) -> int16x16_t {
            const int d   = d_base + dt * 16 + l16;
            const int swz = VSwizzleIdx4(d);
            return PackU4PairToInt16x16(v_lds[d * 4 + ((2 * kt) ^ swz)],
                                        v_lds[d * 4 + ((2 * kt + 1) ^ swz)]);
        };
        int16x16_t va0 = load_va(0);
        int16x16_t va1 = load_va(1);
#pragma unroll
        for(int dt = 0; dt < 8; ++dt)
        {
            if(dt + 2 < 8)
            {
                if((dt & 1) == 0)
                {
                    o_acc[dt] = Wmma16x16x16F32<DataType>(va0, pb, o_acc[dt]);
                    va0       = load_va(dt + 2);
                }
                else
                {
                    o_acc[dt] = Wmma16x16x16F32<DataType>(va1, pb, o_acc[dt]);
                    va1       = load_va(dt + 2);
                }
            }
            else
            {
                o_acc[dt] = Wmma16x16x16F32<DataType>(((dt & 1) == 0) ? va0 : va1, pb, o_acc[dt]);
            }
        }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 4, 0);
#pragma unroll
        for(int dt = 0; dt < 6; ++dt)
        {
            __builtin_amdgcn_sched_group_barrier(kSchedMfma, 1, 0);
            __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 2, 0);
        }
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 2, 0);
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    // 4-tile QK WMMA (16x64x16 per warp) reading padded K rows from LDS, with
    // explicit DS_READ / MFMA interleaving via sched_group_barrier.
    template <typename DataType>
    CK_TILE_DEVICE static void Qk4WmmaPipelined(fp32x8_t s_acc[4],
                                                const int16x16_t& qa,
                                                const DataType* k_row0,
                                                const DataType* k_row1,
                                                const DataType* k_row2,
                                                const DataType* k_row3)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        int16x16_t kb0 = LoadLdsInt16x16(k_row0);
        int16x16_t kb1 = LoadLdsInt16x16(k_row1);
        s_acc[0]       = Wmma16x16x16F32<DataType>(kb0, qa, s_acc[0]);
        kb0            = LoadLdsInt16x16(k_row2);
        s_acc[1]       = Wmma16x16x16F32<DataType>(kb1, qa, s_acc[1]);
        kb1            = LoadLdsInt16x16(k_row3);
        s_acc[2]       = Wmma16x16x16F32<DataType>(kb0, qa, s_acc[2]);
        s_acc[3]       = Wmma16x16x16F32<DataType>(kb1, qa, s_acc[3]);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 4, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 1, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 2, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 1, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 2, 0);
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 2, 0);
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    // 16-tile PV WMMA (16x256x16 per warp) reading transposed padded V from LDS,
    // double-buffering LDS reads ahead of WMMA via sched_group_barrier.
    template <typename DataType, int kVStride>
    CK_TILE_DEVICE static void Pv16WmmaPipelined(fp32x8_t o_acc[16],
                                                 const int16x16_t& pb,
                                                 const DataType* v_lds,
                                                 int d_base,
                                                 int l16,
                                                 int k_off)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        int16x16_t va0 = LoadLdsInt16x16(v_lds + (d_base + 0 * 16 + l16) * kVStride + k_off);
        int16x16_t va1 = LoadLdsInt16x16(v_lds + (d_base + 1 * 16 + l16) * kVStride + k_off);
#pragma unroll
        for(int dt = 0; dt < 16; ++dt)
        {
            if(dt + 2 < 16)
            {
                if((dt & 1) == 0)
                {
                    o_acc[dt] = Wmma16x16x16F32<DataType>(va0, pb, o_acc[dt]);
                    va0 =
                        LoadLdsInt16x16(v_lds + (d_base + (dt + 2) * 16 + l16) * kVStride + k_off);
                }
                else
                {
                    o_acc[dt] = Wmma16x16x16F32<DataType>(va1, pb, o_acc[dt]);
                    va1 =
                        LoadLdsInt16x16(v_lds + (d_base + (dt + 2) * 16 + l16) * kVStride + k_off);
                }
            }
            else
            {
                o_acc[dt] = Wmma16x16x16F32<DataType>(((dt & 1) == 0) ? va0 : va1, pb, o_acc[dt]);
            }
        }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
        __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 4, 0);
#pragma unroll
        for(int dt = 0; dt < 14; ++dt)
        {
            __builtin_amdgcn_sched_group_barrier(kSchedMfma, 1, 0);
            __builtin_amdgcn_sched_group_barrier(kSchedDsRead, 2, 0);
        }
        __builtin_amdgcn_sched_group_barrier(kSchedMfma, 2, 0);
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    // Reorder one 16-column WMMA C fragment from interleaved even/odd lanes
    // (half=0: {0,2,4,6,8,10,12,14}, half=1: {1,3,5,7,9,11,13,15}) into contiguous
    // 8-element runs (half=0: {0..7}, half=1: {8..15}) so Default2DEpilogue issues
    // coalesced 128-bit stores.
    CK_TILE_DEVICE static void
    PermuteWmmaCToContiguousF32(const fp32x8_t& acc, float inv_l, int half, float out[8])
    {
        float scaled[8];
#pragma unroll
        for(int r = 0; r < 8; ++r)
        {
            scaled[r] = acc[r] * inv_l;
        }
#pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            const float send = (half == 0) ? scaled[4 + i] : scaled[i];
            const float recv = SwapHalfF32(send);
            out[2 * i + 0]   = (half == 0) ? scaled[i] : recv;
            out[2 * i + 1]   = (half == 0) ? recv : scaled[4 + i];
        }
    }
};

} // namespace detail

} // namespace ck_tile
