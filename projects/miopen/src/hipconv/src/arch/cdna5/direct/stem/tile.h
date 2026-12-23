#pragma once

// What the CDNA 5 stem kernel shares with its walk: the barrier between a group's phases and a
// tile's coordinates.

#include "bunnies.hpp"
#include "bunnies_mi400.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipconv::cdna5::stem
{

// Phase barrier: this wave's LDS traffic is done; its TDM transfers stay in flight.
//
// A barrier does not retire LDS reads, and past it the group's next repack rewrites the xs this
// wave read and its wave 0 loads into the slot it read, so dscnt drains first.
__device__ inline void phase_barrier()
{
    // The sched_barriers keep the scheduler from moving one phase's work into the other.
    __builtin_amdgcn_sched_barrier(0);
    llvm_amdgcn_s_wait_dscnt(0);
    bunnies::lds_barrier();
    __builtin_amdgcn_sched_barrier(0);
}

// A tile: its column and row tile, image, input origin and offset into Y or dX in elements. A step
// adds a combination of the unit moves, so no address is recomputed.
struct TC
{
    int qt, oy, n, iy0, ix0;
    int64_t yb;
    __device__ TC operator+(const TC& d) const
    {
        return {qt + d.qt, oy + d.oy, n + d.n, iy0 + d.iy0, ix0 + d.ix0, yb + d.yb};
    }
    __device__ TC operator*(int m) const
    {
        return {qt * m, oy * m, n * m, iy0 * m, ix0 * m, yb * m};
    }
};

} // namespace hipconv::cdna5::stem
