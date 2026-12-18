// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Host-side element types for the tests, with no HIP dependency: f16 / bf16 bits <-> f32 (round to nearest
// even, as the kernels' f32 -> f16 / bf16 casts do), and prologueRef, the value a fused prologue hands the kernel.
#pragma once

#include "core/portable_math.h" // f16 <-> f32 without _Float16 (MSVC has none); src/core, part of jitkc::test_support

#include <cstdint>
#include <cstring>
#include <string>

namespace jitkc_test
{

inline uint16_t toBits(float f, const std::string& dt)
{
    if(dt == "f16")
    {
        return jitkc::floatToHalfBits(f);
    }
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
inline float fromBits(uint16_t b, const std::string& dt)
{
    if(dt == "f16")
    {
        return jitkc::halfBitsToFloat(b);
    }
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// f as a kernel holds it in dt: f16 / bf16 round to nearest even (toBits); f32 is unchanged.
inline float roundTo(float f, const std::string& dt)
{
    return dt == "f32" ? f : fromBits(toBits(f, dt), dt);
}

/// The value a fused prologue hands the kernel, for a CPU reference. The hook widens its input to the hook's
/// compute type (`compute`, the descriptor's "compute", f32 by default), runs the chain there (`chain`: f32 in,
/// f32 out; write a multiply feeding an add as one std::fma, as the hook contracts it), and the result goes back
/// to the type of the value the kernel passed to the hook (`operand`): the operand dtype (f16 / bf16, one
/// rounding to nearest even) when the kernel hands the hook its loaded 16-bit values, as the WMMA convs do;
/// f32 (no rounding) when the kernel widens them first, as the direct and depthwise convs do.
template <class Chain>
float prologueRef(float x,
                  const std::string& operand,
                  Chain chain,
                  const std::string& compute = "f32")
{
    return roundTo(roundTo(chain(roundTo(x, compute)), compute), operand);
}

} // namespace jitkc_test
