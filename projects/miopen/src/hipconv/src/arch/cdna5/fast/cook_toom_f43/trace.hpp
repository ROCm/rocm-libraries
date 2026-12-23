#pragma once

// Timing records of the Cook-Toom F(1 × 4, 3 × 3) kernel.
// F43_TRACE expands to ((void)0) unless HIPCONV_F43_TRACE is defined.

#include "bunnies.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipconv::cdna5::cook_toom_f43
{

#ifdef HIPCONV_F43_TRACE
// One lane of waves 0, 1 and 4 of each workgroup appends (time, event) records.
__device__ inline unsigned long long* f43_trace;
__device__ inline unsigned* f43_trace_count;
inline constexpr int f43_trace_cap = 2048;
__device__ __forceinline__ void f43_trace_event(int code, int tile, int j)
{
    const int w = bunnies::wave_id();
    if(bunnies::lane_id() != 0 || (w > 1 && w != 4) || f43_trace == nullptr)
        return;
    const int slot   = int(blockIdx.x) * 3 + (w == 4 ? 2 : w);
    const unsigned i = f43_trace_count[slot];
    if(i < f43_trace_cap)
    {
        unsigned long long* e = f43_trace + (int64_t{slot} * f43_trace_cap + i) * 2;
        e[0]                  = __builtin_readsteadycounter();
        e[1]                  = (unsigned long long)(unsigned)__builtin_readcyclecounter() << 32 |
               unsigned(code) << 24 | unsigned(tile) << 8 | unsigned(j);
        f43_trace_count[slot] = i + 1;
    }
}
#define F43_TRACE(code, tile, j) f43_trace_event(code, tile, j)
#else
#define F43_TRACE(code, tile, j) ((void)0)
#endif

} // namespace hipconv::cdna5::cook_toom_f43
