#pragma once

// What stem's kernels share: the barrier between a group's phases, a tile's coordinates, the tiles
// a persistent walk runs and the unit a repack moves.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace hipconv::cdna4::stem
{

// Phase barrier: this wave's LDS traffic is done; its global loads and stores stay in flight.
__device__ inline void phase_barrier()
{
    // The sched_barriers keep the scheduler from moving one phase's work into the other.
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// A tile: its column and row tile, image, input origin and offsets into X and into Y or dY. A step
// adds a combination of the unit moves, so no address is recomputed.
struct TC
{
    int qt, oy, n, iy0, ix0, xb;
    int64_t yb;
    __device__ TC operator+(const TC& d) const
    {
        return {
            qt + d.qt, oy + d.oy, n + d.n, iy0 + d.iy0, ix0 + d.ix0, wrap(xb, d.xb, 1), yb + d.yb};
    }
    __device__ TC operator*(int m) const
    {
        return {qt * m, oy * m, n * m, iy0 * m, ix0 * m, wrap(0, xb, m), yb * m};
    }
    // In unsigned: a tile past the end of an edge pass steps xb beyond int range.
    __device__ static int wrap(int a, int b, int m)
    {
        return static_cast<int>(static_cast<unsigned>(a) +
                                static_cast<unsigned>(b) * static_cast<unsigned>(m));
    }
};

// The number of tiles whose MFMAs run when a kernel's pass() covers `tiles` tiles on `blocks`
// workgroups, tiles past the end included.
//
// Each workgroup's two wave groups take a tile each per step, and group 1 runs group 0's step
// count, so group 1 also runs a tile numbered `tiles` or above, on zeros.
inline double executed_tiles(int64_t tiles, int64_t blocks)
{
    double run = 0;
    for(int64_t v0 = 0; v0 < tiles && v0 < 2 * blocks; v0 += 2)
        run += 2.0 * ((tiles - v0 + 2 * blocks - 1) / (2 * blocks));
    return run;
}

// A repack moves a pixel's channels in units of U halves.
template <int U>
using unit_t = std::conditional_t<U == 4, uint64_t, std::conditional_t<U == 2, uint32_t, uint16_t>>;

} // namespace hipconv::cdna4::stem
