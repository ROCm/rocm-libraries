// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core/config.hpp"

namespace ck_tile {

// Optimization barriers for device code. The value passes through an empty inline asm that
// names it as an in/out register operand: what comes out is, to the optimizer, unrelated to
// what went in, so nothing computed from it is folded, hoisted or re-derived across the
// barrier, and it sits in one register of the named class there. The value is unchanged:
// results do not depend on a barrier, only the shape of the generated code does.

// v through a vector register (a value per lane)
template <typename T>
CK_TILE_DEVICE void optimization_barrier_vgpr(T& v)
{
    asm volatile("" : "+v"(v));
}

// v through a scalar register (a wave-uniform value)
template <typename T>
CK_TILE_DEVICE void optimization_barrier_sgpr(T& v)
{
    asm volatile("" : "+s"(v));
}

// An empty use of v in a vector register: v stays live, in a register, up to here.
template <typename T>
CK_TILE_DEVICE void keep_alive_vgpr(const T& v)
{
    asm volatile("" : : "v"(v));
}

} // namespace ck_tile
