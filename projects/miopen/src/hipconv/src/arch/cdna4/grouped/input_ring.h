#pragma once

// The LDS input ring of the CDNA 4 grouped fprop and dgrad kernels (grouped_4c, grouped_8c,
// grouped_16c, grouped_32c): the loads of one ring step and the wait before a step's MFMAs.

#include "detail.h"
#include "../bunnies_cdna4.hpp"

#include <cstdint>

namespace hipconv::cdna4
{

// Issues the LOAD_PASSES loads of one ring step's input row into the LDS buffer `slot`.
//
// A load whose row is not `real` reads from the out-of-bounds offset `oob`, which returns 0. A pass
// with `load_nothing` set issues a load with EXEC = 0, so that every wave with an LDS destination
// in pass 0 issues LOAD_PASSES loads per step and one vmcnt wait count fits them. A wave with no
// LDS destination in pass 0 issues fewer loads but writes no LDS, so its wait count does not
// matter.
template <int LOAD_PASSES>
__device__ __forceinline__ void issue_ring_row(__amdgpu_buffer_rsrc_t rsrc,
                                               uint4* slot,
                                               bool real,
                                               uint32_t row_offset,
                                               uint32_t oob,
                                               const bool (&load_active)[LOAD_PASSES],
                                               const bool (&load_nothing)[LOAD_PASSES],
                                               const int (&lds_offset)[LOAD_PASSES],
                                               const uint32_t (&voffset)[LOAD_PASSES])
{
    for(int p = 0; p < LOAD_PASSES; p++)
    {
        if(load_nothing[p])
            bunnies::arch_cdna4::buffer_load_lds_nothing(rsrc);
        else if(load_active[p])
            bunnies::arch_cdna4::buffer_load_async_lds<16>::load(
                rsrc, slot + lds_offset[p], real ? voffset[p] + row_offset : oob, 0);
    }
}

// Waits at the start of a ring step for its input row, with PREFETCH steps of loads in flight.
//
// The compiler does not track async loads, so only an explicit s_waitcnt waits for them. vmcnt
// counts loads and output stores in issue order. With COUNT_STORES, the count includes the output
// stores the wave issued after the step's row; it is chosen at run time from store_history.
// Without COUNT_STORES, the count includes only loads, so the wait also waits for those stores.
template <int PREFETCH, int LOAD_PASSES, bool COUNT_STORES>
struct InputRingWait
{
    // PREFETCH == 0 would make the count negative.
    static_assert(PREFETCH >= 1);
    static_assert(PREFETCH < 32);
    // bunnies::arch_cdna4::makecnt keeps the low 6 bits of the count.
    static_assert((PREFETCH - 1) * LOAD_PASSES + (COUNT_STORES ? PREFETCH : 0) <=
                  bunnies::arch_cdna4::max_vmcnt);

    // Whether any lane of the wave stores output; only such a wave's stores increment its vmcnt.
    bool wave_stores;
    // At the start of step K, bit i is set if this wave stored output at the end of step K - 1 - i.
    uint32_t store_history = 0;

    __device__ explicit InputRingWait(bool lane_stores)
        : wave_stores(__builtin_amdgcn_ballot_w64(lane_stores) != 0)
    {
    }

    // Records the output store a flush issued.
    __device__ void stored()
    {
        if constexpr(COUNT_STORES)
            if(wave_stores)
                store_history |= 1;
    }

    // Waits for the step's input row, then synchronizes the workgroup.
    __device__ void wait_and_barrier()
    {
        if constexpr(COUNT_STORES)
        {
            const int younger_stores = __builtin_popcount(store_history & ((1u << PREFETCH) - 1));
            store_history <<= 1;
            dispatch<PREFETCH + 1>(younger_stores, [&]<int STORES>() {
                __builtin_amdgcn_s_waitcnt(bunnies::arch_cdna4::makecnt(
                    (PREFETCH - 1) * LOAD_PASSES + STORES, /*lgkmcnt=*/0));
            });
        }
        else
        {
            __builtin_amdgcn_s_waitcnt(
                bunnies::arch_cdna4::makecnt((PREFETCH - 1) * LOAD_PASSES, /*lgkmcnt=*/0));
        }
        // __syncthreads would wait vmcnt(0) and drain the ring.
        __builtin_amdgcn_s_barrier();
    }
};

} // namespace hipconv::cdna4
