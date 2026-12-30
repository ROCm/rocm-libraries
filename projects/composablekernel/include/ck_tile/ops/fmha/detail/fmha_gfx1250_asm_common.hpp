// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core/config.hpp"

#include <cstdint>

namespace ck_tile {
namespace detail {
namespace gfx1250_asm {

// Shared ABI sentinels embedded in gfx1250 inline-ASM mainloops and cold VGPR reservation
// blocks so build-time disassembly gates (check_qr_tdm_sched_resources.cmake) can locate
// entry, exit, and cold-path boundaries reliably across LLVM tail-merging / scheduling passes.
inline constexpr std::uint32_t kAsmEntrySentinel    = 0x76543210u;
inline constexpr std::uint32_t kAsmExitSentinel     = 0x7654321fu;
inline constexpr std::uint32_t kColdReserveSentinel = 0x7654322eu;
inline constexpr std::uint32_t kColdReserveFlag     = 0xFFFFFFFFu;

using f32x4_t   = float __attribute__((ext_vector_type(4)));
using f32x8_t   = float __attribute__((ext_vector_type(8)));
using bf16x16_t = __bf16 __attribute__((ext_vector_type(16)));

// Cold pure-C++ block placed after the hot s_endpgm path to force ELF .vgpr_count in [508, 512]
// (occ=2, Banks 0..1 required for manual s_set_vgpr_msb inside 512-VGPR gfx1250 ASM mainloops).
//
// Compiler-safety invariants verified across ROCm 10.1 / 10.2 / 10.3 BKC:
//   - Keep `"+v"(tid)` on the 0x7654322e sentinel asm so LLVM does not hoist cold-block
//     high-VGPR address prep before the sentinel.
//   - Keep NV=125 plus r_extra0..2 (503 live VGPRs) so ROCm 10.1 clang stays >= 508 VGPRs
//     while ROCm 10.1..10.3 stay <= 512 with zero scratch spills.
//   - Allocate the sentinel SGPR via "=s" so kernels with smaller SGPR footprints do not
//     inflate .sgpr_count.
template <typename Vec4Ptr, typename FloatPtr>
CK_TILE_DEVICE void
reserve_512_vgprs_cold_impl(FloatPtr sink_ptr, std::uint32_t tid, std::uint32_t cold_flag)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    if(__builtin_expect(cold_flag == kColdReserveFlag, 0))
    {
        std::uint32_t cold_marker = 0u;
        asm volatile("s_mov_b32 %0, %[cold_sentinel]"
                     : "=s"(cold_marker), "+v"(tid)
                     : [cold_sentinel] "i"(kColdReserveSentinel)
                     : "memory");
        (void)cold_marker;
        constexpr int NV = 125;
        const Vec4Ptr p4 = reinterpret_cast<Vec4Ptr>(sink_ptr + tid * 4u);
        f32x4_t r[NV];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {
            r[i] = p4[i * 128];
        }
        const float r_extra0 = sink_ptr[tid + NV * 512u];
        const float r_extra1 = sink_ptr[tid + NV * 512u + 128u];
        const float r_extra2 = sink_ptr[tid + NV * 512u + 256u];
        f32x4_t acc          = r[0];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {
            acc += r[i] * r[NV - 1 - i];
        }
        sink_ptr[tid] = acc[0] + acc[1] + acc[2] + acc[3] + r_extra0 * r_extra1 + r_extra2;
    }
#else
    (void)sink_ptr;
    (void)tid;
    (void)cold_flag;
#endif
}

CK_TILE_DEVICE void
reserve_512_vgprs_cold(float* sink_ptr, std::uint32_t tid, std::uint32_t cold_flag)
{
    reserve_512_vgprs_cold_impl<const f32x4_t*>(sink_ptr, tid, cold_flag);
}

CK_TILE_DEVICE void
reserve_512_vgprs_cold(std::uintptr_t sink_addr, std::uint32_t tid, std::uint32_t cold_flag)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    auto* const sink_ptr = reinterpret_cast<float __attribute__((address_space(1)))*>(sink_addr);
    reserve_512_vgprs_cold_impl<const f32x4_t __attribute__((address_space(1)))*>(
        sink_ptr, tid, cold_flag);
#else
    (void)sink_addr;
    (void)tid;
    (void)cold_flag;
#endif
}

// Compact cold pure-C++ block (~2.1 KiB vs ~8.5 KiB scalar/vec4) placed after the hot
// s_endpgm path to force ELF .vgpr_count in [1020, 1024] (occ=1, Banks 0..3 required for
// manual s_set_vgpr_msb inside 1024-VGPR gfx1250 ASM mainloops) while keeping code size compact.
CK_TILE_DEVICE void
reserve_1024_vgprs_cold(float* sink_ptr, std::uint32_t tid, std::uint32_t cold_flag)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    if(__builtin_expect(cold_flag == kColdReserveFlag, 0))
    {
        std::uint32_t cold_marker = 0u;
        asm volatile("s_mov_b32 %0, %[cold_sentinel]"
                     : "=s"(cold_marker), "+v"(tid)
                     : [cold_sentinel] "i"(kColdReserveSentinel)
                     : "memory");
        (void)cold_marker;
        constexpr int NV   = 126;
        const f32x8_t* p8  = reinterpret_cast<const f32x8_t*>(sink_ptr + tid * 8u);
        const bf16x16_t sa = __builtin_bit_cast(bf16x16_t, p8[0]);
        const f32x4_t* p4  = reinterpret_cast<const f32x4_t*>(sink_ptr + tid * 4u + 1024u);
        const f32x4_t ex   = p4[0];
        f32x8_t r[NV];
        f32x8_t cur = p8[1];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {
            cur  = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, sa, 0, sa, 0, cur, false, false);
            r[i] = cur;
        }
        __syncthreads();
        f32x8_t acc = r[NV - 1];
#pragma unroll
        for(int i = 0; i + 1 < NV; i += 2)
        {
            const bf16x16_t a = __builtin_bit_cast(bf16x16_t, r[i]);
            const bf16x16_t b = __builtin_bit_cast(bf16x16_t, r[i + 1]);
            acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, acc, false, false);
        }
        sink_ptr[tid] = acc[0] + acc[1] + ex[0] + ex[1] + ex[2] + ex[3];
    }
#else
    (void)sink_ptr;
    (void)tid;
    (void)cold_flag;
#endif
}

} // namespace gfx1250_asm
} // namespace detail
} // namespace ck_tile
