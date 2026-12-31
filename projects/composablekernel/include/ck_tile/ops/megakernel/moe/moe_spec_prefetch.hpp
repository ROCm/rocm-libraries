// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/core/arch/amd_global_prefetch.hpp"
#include "ck_tile/ops/megakernel/moe/route_table.hpp"

namespace ck_tile {

/// @brief Speculative expert prefetch as one megakernel phase: L2 prefetches of the MoE weights
/// of the experts the previous launch routed to, issued while the stages before the router run.
///
/// The expert weights are most of the bytes a layer streams, but which experts a step needs is
/// only known once its router has run. Consecutive decode steps route alike, and when a launch
/// starts the route table still holds the previous launch's active list (the router rewrites it
/// later in the launch). This phase reads that list and asks L2 for the weights of its first
/// max_experts experts: one global_prefetch_b8 per 128-byte line, which allocates in L2 and waits
/// for nothing. The expert phases walk the active list in the same order, so the prefetched
/// experts are the first ones they stream. A wrong guess costs memory bandwidth and L2 space and
/// nothing else: the phase writes no memory.
///
/// Stage placement: no dependency, before the router's stage, on workgroups that would otherwise
/// wait there (Megakernel::SetWorkgroups). The table is read without a wait, so it can be the
/// previous launch's, half rewritten or never written (first launch, a poisoned buffer): every
/// value read from it is range-checked before it becomes an address.
///
/// Work item = (position in the previous active list, chunk of kItemBytes of every array); a
/// thread prefetches kLinesPerThread lines of each array per item.
///
/// NOT YET RUN ON A GPU (written 2026-12-15).
template <index_t kBlockSize_ = 256, index_t kMaxArrays_ = 3>
struct MoeSpecPrefetchPhase
{
    static constexpr index_t kThreads        = kBlockSize_; // threads on the device (wave32)
    static constexpr index_t kWaves          = kThreads / 32;
    static constexpr index_t kBlockSize      = kWaves * get_warp_size();
    static constexpr index_t kMaxArrays      = kMaxArrays_;
    static constexpr index_t kLineBytes      = 128;
    static constexpr index_t kLinesPerThread = 16;
    static constexpr index_t kItemBytes      = kThreads * kLinesPerThread * kLineBytes;
    static constexpr index_t kSlotRows       = 1;
    using barrier_pipeline                   = void;

    /// One weight array: this rank's bytes of expert e are
    /// [base + e * expert_stride + offset, + bytes).
    struct Array
    {
        const uint8_t* base;
        long_index_t expert_stride;
        long_index_t offset;
        index_t bytes;
    };

    struct Args
    {
        moe_route_table route; ///< the table the router of this stage list rewrites
        Array w[kMaxArrays];
        index_t num_arrays;   ///< 1..kMaxArrays
        index_t max_experts;  ///< experts to prefetch at most: the L2 budget
        index_t expert_begin; ///< only experts in [expert_begin, expert_end)
        index_t expert_end;
    };

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_HOST_DEVICE static index_t ItemsPerExpert(const Args& a)
    {
        index_t bytes = 0;
        for(index_t i = 0; i < kMaxArrays; ++i)
            bytes = i < a.num_arrays ? max(bytes, a.w[i].bytes) : bytes;
        return integer_divide_ceil(bytes, kItemBytes);
    }
    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a)
    {
        return a.max_experts * ItemsPerExpert(a);
    }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args&) { return 1; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args& a, index_t) { return NumWork(a); }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t) { return 0; }
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args&, index_t)
    {
        return make_tuple(index_t{0}, index_t{1});
    }

    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        bool ok = a.num_arrays >= 1 && a.num_arrays <= kMaxArrays && a.max_experts >= 1 &&
                  a.max_experts <= a.route.num_experts && a.expert_begin >= 0 &&
                  a.expert_begin <= a.expert_end && a.expert_end <= a.route.num_experts &&
                  a.route.active != nullptr && a.route.num_active != nullptr;
        for(index_t i = 0; i < a.num_arrays && ok; ++i)
            ok = a.w[i].base != nullptr && a.w[i].bytes > 0 && a.w[i].offset >= 0 &&
                 a.w[i].offset + a.w[i].bytes <= a.w[i].expert_stride;
        return ok;
    }

    CK_TILE_DEVICE static auto InitBarriers() { return 0; }

    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args& a, index_t work, void*, const Token&)
    {
        const index_t per   = amd_wave_read_first_lane(ItemsPerExpert(a));
        const index_t pos   = amd_wave_read_first_lane(work / per);
        const index_t chunk = work - pos * per;
        // Whatever the table holds now (see the phase comment): check all of it.
        const index_t n_prev = amd_wave_read_first_lane(a.route.num_active[0]);
        if(n_prev <= 0 || pos >= n_prev || pos >= a.route.num_experts)
            return;
        const index_t e = amd_wave_read_first_lane(a.route.active[pos]);
        if(e < a.expert_begin || e >= a.expert_end)
            return;

        const long_index_t first = static_cast<long_index_t>(chunk) * kItemBytes;
        const index_t tid        = static_cast<index_t>(threadIdx.x);
        static_for<0, kMaxArrays, 1>{}([&](auto i) {
            if(i.value < a.num_arrays)
            {
                const Array& w = a.w[i.value];
                const uint8_t* p =
                    w.base + static_cast<long_index_t>(e) * w.expert_stride + w.offset + first;
                static_for<0, kLinesPerThread, 1>{}([&](auto l) {
                    const long_index_t o =
                        static_cast<long_index_t>(tid + l.value * kThreads) * kLineBytes;
                    if(first + o < w.bytes)
                        amd_global_prefetch(p + o);
                });
            }
        });
    }
};

} // namespace ck_tile
