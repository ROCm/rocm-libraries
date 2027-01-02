// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {
namespace detail {

// Zero-instruction physical VGPR tuple pins on gfx125 for aligning WMMA B operands (Q, P) and
// accumulators (O, S) to opposite mod-8 bank parities: ((B >> 2) & 1) != ((dst >> 2) & 1).
// Only low-256 (Bank 0) tuples are pinned; Bank-1 tuples allocate at 0/2 mod 8 (bit 2 == 0).
template <index_t Reg, typename T>
CK_TILE_DEVICE void pin_vgpr8_at(T& v)
{
    static_assert(sizeof(T) == 32, "pin_vgpr8_at expects an 8-VGPR (32-byte) value");
    static_assert(Reg % 4 == 0 && Reg >= 4 && Reg <= 244);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
#define CK_TILE_PIN8_CASE(R, E) \
    if constexpr(Reg == R)      \
    asm volatile("" : "+{v[" #R ":" #E "]}"(v))
    CK_TILE_PIN8_CASE(4, 11);
    CK_TILE_PIN8_CASE(8, 15);
    CK_TILE_PIN8_CASE(12, 19);
    CK_TILE_PIN8_CASE(16, 23);
    CK_TILE_PIN8_CASE(20, 27);
    CK_TILE_PIN8_CASE(24, 31);
    CK_TILE_PIN8_CASE(28, 35);
    CK_TILE_PIN8_CASE(32, 39);
    CK_TILE_PIN8_CASE(36, 43);
    CK_TILE_PIN8_CASE(40, 47);
    CK_TILE_PIN8_CASE(44, 51);
    CK_TILE_PIN8_CASE(48, 55);
    CK_TILE_PIN8_CASE(52, 59);
    CK_TILE_PIN8_CASE(56, 63);
    CK_TILE_PIN8_CASE(60, 67);
    CK_TILE_PIN8_CASE(64, 71);
    CK_TILE_PIN8_CASE(68, 75);
    CK_TILE_PIN8_CASE(72, 79);
    CK_TILE_PIN8_CASE(76, 83);
    CK_TILE_PIN8_CASE(80, 87);
    CK_TILE_PIN8_CASE(84, 91);
    CK_TILE_PIN8_CASE(88, 95);
    CK_TILE_PIN8_CASE(92, 99);
    CK_TILE_PIN8_CASE(96, 103);
    CK_TILE_PIN8_CASE(100, 107);
    CK_TILE_PIN8_CASE(104, 111);
    CK_TILE_PIN8_CASE(108, 115);
    CK_TILE_PIN8_CASE(112, 119);
    CK_TILE_PIN8_CASE(116, 123);
    CK_TILE_PIN8_CASE(120, 127);
    CK_TILE_PIN8_CASE(124, 131);
    CK_TILE_PIN8_CASE(128, 135);
    CK_TILE_PIN8_CASE(132, 139);
    CK_TILE_PIN8_CASE(136, 143);
    CK_TILE_PIN8_CASE(140, 147);
    CK_TILE_PIN8_CASE(144, 151);
    CK_TILE_PIN8_CASE(148, 155);
    CK_TILE_PIN8_CASE(152, 159);
    CK_TILE_PIN8_CASE(156, 163);
    CK_TILE_PIN8_CASE(160, 167);
    CK_TILE_PIN8_CASE(164, 171);
    CK_TILE_PIN8_CASE(168, 175);
    CK_TILE_PIN8_CASE(172, 179);
    CK_TILE_PIN8_CASE(176, 183);
    CK_TILE_PIN8_CASE(180, 187);
    CK_TILE_PIN8_CASE(184, 191);
    CK_TILE_PIN8_CASE(188, 195);
    CK_TILE_PIN8_CASE(192, 199);
    CK_TILE_PIN8_CASE(196, 203);
    CK_TILE_PIN8_CASE(200, 207);
    CK_TILE_PIN8_CASE(204, 211);
    CK_TILE_PIN8_CASE(208, 215);
    CK_TILE_PIN8_CASE(212, 219);
    CK_TILE_PIN8_CASE(216, 223);
    CK_TILE_PIN8_CASE(220, 227);
    CK_TILE_PIN8_CASE(224, 231);
    CK_TILE_PIN8_CASE(228, 235);
    CK_TILE_PIN8_CASE(232, 239);
    CK_TILE_PIN8_CASE(236, 243);
    CK_TILE_PIN8_CASE(240, 247);
    CK_TILE_PIN8_CASE(244, 251);
#undef CK_TILE_PIN8_CASE
#else
    ignore = v;
#endif
}

// Pin up to MaxTuples contiguous 8-VGPR tuples of a static_distributed_tensor starting at BaseReg
// (works for fp16, bf16, fp8, and fp32 thread buffers via 32-byte vector access).
template <index_t BaseReg, index_t MaxTuples, typename DistTile>
CK_TILE_DEVICE void pin_dist_tile_vgpr8(DistTile& tile)
{
    using ThreadBuf             = remove_cvref_t<decltype(tile.get_thread_buffer())>;
    using ElemType              = typename ThreadBuf::value_type;
    constexpr index_t kElemSize = static_cast<index_t>(sizeof(ElemType));
    constexpr index_t kBytes    = static_cast<index_t>(ThreadBuf::size()) * kElemSize;
    constexpr index_t kNumTotal = kBytes / 32;
    constexpr index_t kCount    = (kNumTotal < MaxTuples) ? kNumTotal : MaxTuples;
    if constexpr(kBytes == kNumTotal * 32 && kCount > 0)
    {
        using RawArr = array<ext_vector_t<int32_t, 8>, kNumTotal>;
        auto raw     = bit_cast<RawArr>(tile.get_thread_buffer());
        static_for<0, kCount, 1>{}([&](auto i) {
            constexpr index_t kReg = BaseReg + decltype(i)::value * 8;
            if constexpr(kReg <= 244)
                pin_vgpr8_at<kReg>(raw(i));
        });
        tile.get_thread_buffer() = bit_cast<ThreadBuf>(raw);
    }
}

} // namespace detail
} // namespace ck_tile
