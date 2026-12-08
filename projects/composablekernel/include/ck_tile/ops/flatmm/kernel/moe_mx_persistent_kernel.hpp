// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/flatmm/kernel/moe_flatmm_kernel.hpp"

namespace ck_tile {

// A whole MX MoE layer in one persistent launch, gfx1250, scheduled as tasks:
//
//   gate_up task (row tile m, gate_up column tile g): GateUpKernel
//       (MoeFlatmmKind::kFFN_gemm1_gate_up_mx_quant) writes its 32 x (N_Tile / 2) part of the
//       MXFP4 intermediate, then publishes it by incrementing ready[m][s] of each K slice s of
//       the down projection whose reach (below) contains it.
//   down task (row tile m, K slice s, output column tile n): waits until ready[m][s] counts every
//       gate_up tile of the reach of slice s, then runs DownKernel over that slice of K:
//       kFFN_gemm2 adds the
//       routing-weighted partial sum into Y with fp32 atomics; kFFN_gemm2_per_slot (plain store
//       per (token, slot), combined afterwards) needs a single slice.
//
// Splitting K lets a down task start once the gate_up tiles of its slice are done, rather than
// all of the row tile's, shortens the longest dependent chain (one gate_up tile, then one slice of
// the down projection) and gives decode-size batches more tasks. Each slice adds a pass of fp32
// atomics into Y, though, which costs more than it gains once the down tasks fill the grid. So
// the kernel picks the slice count on the device, where the number of row tiles is known: the
// most slices (up to max_slices, each a multiple of 256 columns) that keep row tiles x output
// column tiles x slices within the grid (on gfx1250, as fast as half the grid with 256 CUs and up
// to 1.1x faster with 96 CUs, where half the grid leaves too few slices).
//
// The reach of a slice is its columns rounded out to kReachCols: caches fill 256 bytes (512 fp4
// values) at a time on gfx1250, so reading a slice can bring a neighbouring slice's bytes of the
// same slot row into a cache; waiting for those too means no cache ever holds a stale copy.
//
// The task list holds every gate_up task, row tile by row tile, then every down task in the same
// order. Workgroup w runs tasks w, w + grid, w + 2 grid, ...: all its gate_up tasks before any
// down task. Taking row tiles in order lets the first row tiles' down tasks run while the last
// gate_up tasks are still running.
//
// No residency requirement (claim and help): the device may run fewer workgroups at once than
// the grid (a shared GPU, a CU mask, other kernels), so a waiting down task may depend on a
// gate_up task whose workgroup is not dispatched yet, while every dispatched workgroup waits.
// So each gate_up task is claimed before it runs, with one atomic on its own flag, and a down
// task that has waited for a while claims and runs any unclaimed gate_up task it waits for. A
// claimed task belongs to a running workgroup and gate_up tasks never wait, so it finishes; an
// unclaimed one the waiter runs itself: the launch always finishes. Claims store the launch
// number (atomic max), so they need no clearing; the last workgroup to leave advances it.
// (A shared task counter instead costs 6-38% at decode and prefill sizes: one hot address.)
//
// Synchronization cost decides whether one launch beats two, so it is kept to a store wait, a
// barrier and a relaxed atomic increment per gate_up task (the gate_up epilogue writes the
// intermediate with device-scope stores, visible device-wide once complete, so no cache writeback
// is needed), and a compare-exchange poll per down task. On gfx1250 a shared task counter, a
// device-scope release (cache writeback) or acquire (cache invalidate) per task, or counters
// sharing a cache line each cost more than the tasks' work at decode sizes.
//
// Workspace (int32, zero when first allocated; consecutive launches on a stream need no clearing):
// ready[max row tiles][slices] and waiters[max row tiles][slices], kCounterStride words apart (the
// last down task of a (row tile, slice) to pass its wait resets its two counters); then the launch
// number, the count of groups whose workgroups all left and kLeftGroups counts of workgroups
// that left, kCounterStride words apart; then
// claims[max row tiles][gate_up column tiles], one word each.
template <typename GateUpKernel_, typename DownKernel_>
struct MoeMxPersistentKernel
{
    using GateUpKernel    = remove_cvref_t<GateUpKernel_>;
    using DownKernel      = remove_cvref_t<DownKernel_>;
    using TilePartitioner = typename GateUpKernel::TilePartitioner;

    static_assert(GateUpKernel::Kind == MoeFlatmmKind::kFFN_gemm1_gate_up_mx_quant &&
                      (DownKernel::Kind == MoeFlatmmKind::kFFN_gemm2 ||
                       DownKernel::Kind == MoeFlatmmKind::kFFN_gemm2_per_slot),
                  "gate_up quantizes to MXFP4; down is gemm2 or gemm2_per_slot");
    static_assert(GateUpKernel::kBlockSize == DownKernel::kBlockSize &&
                      TilePartitioner::MPerBlock == DownKernel::TilePartitioner::MPerBlock,
                  "both task kinds must use the same block and row tile");

    static constexpr index_t kBlockSize      = GateUpKernel::kBlockSize;
    static constexpr index_t MPerBlock       = TilePartitioner::MPerBlock;
    static constexpr index_t GateUpNPerBlock = TilePartitioner::NPerBlock;
    // Intermediate columns one gate_up tile produces (gate and up interleaved in its N tile).
    static constexpr index_t InterPerGateUpTile = GateUpNPerBlock / 2;
    static constexpr index_t DownNPerBlock      = DownKernel::TilePartitioner::NPerBlock;
    static constexpr index_t DownKPerBlock      = DownKernel::TilePartitioner::KPerBlock;
    // int32 words between counters: each in its own 256 bytes, so polls of different counters go
    // to different L2 channels instead of queueing on one line.
    static constexpr index_t kCounterStride = 64;
    // Intermediate columns per 256-byte block of a slot row (see the reach above).
    static constexpr index_t kReachCols = 512;
    // Extra compare-exchange polls of a down task, per round, before it helps with an unclaimed
    // gate_up task (every round polls at least once). Helping is for workgroups that are not
    // running; a help round tries every tile of the reach, one returning atomic each, and can miss
    // a ready count meanwhile: with 64 polls it slowed wide shapes at decode by up to 1.25x.
    static constexpr index_t kPollsBeforeHelp = 1024;
    // Launch bound (make_kernel's MinBlockPerCu): workgroups per CU the compiler must fit. The
    // standalone GEMMs fit 4 per CU on gfx1250 (<= 256 VGPRs); unbounded, this kernel takes 267
    // VGPRs and fits 3. Measured: 4 makes the code 2-5% slower at the same grid and the 4th
    // workgroup gains only on mid-size B points (up to 12%), so 1 (unbounded) stays.
    // TUNE: CK_TILE_MOE_PERSISTENT_BLOCK_PER_CU.
#ifndef CK_TILE_MOE_PERSISTENT_BLOCK_PER_CU
#define CK_TILE_MOE_PERSISTENT_BLOCK_PER_CU 1
#endif
    static constexpr int kBlockPerCu = CK_TILE_MOE_PERSISTENT_BLOCK_PER_CU;
    // Groups of the two-level count of workgroups that left (see the end of operator()).
    // TUNE: CK_TILE_MOE_PERSISTENT_LEFT_GROUPS.
#ifndef CK_TILE_MOE_PERSISTENT_LEFT_GROUPS
#define CK_TILE_MOE_PERSISTENT_LEFT_GROUPS 64
#endif
    static constexpr index_t kLeftGroups = CK_TILE_MOE_PERSISTENT_LEFT_GROUPS;

    template <typename GateUpKargs, typename DownKargs>
    struct Kargs
    {
        GateUpKargs gate_up;
        DownKargs down;
        int32_t* workspace;
        index_t max_row_tiles; // row tiles the workspace has counters for
        index_t max_slices;    // most K slices of the down projection (1: no split)
        // TUNE (experimental, timing only; 1 to 3 give wrong results): 0 normal, 1 gate_up
        // tasks only, 2 down tasks only without waiting, 3 both without waiting, 4 no tasks, 5 no
        // tasks and no exit count, 6 gate_up only without claims, 7 as 6 without publishing. Host:
        // env MOE_PERSISTENT_DEBUG.
        index_t debug = 0;
        // TUNE (experimental): per-task trace, steady-counter ticks, written by thread 0 when set:
        // trace[w] = start of workgroup w (gridDim.x words), then 6 words per task (gate_up tasks,
        // then down tasks): arrival (the workgroup reached the task), GEMM start, GEMM end,
        // 1 + the workgroup that ran the GEMM, and core cycles at GEMM start and end. Host: env
        // MOE_PERSISTENT_TRACE (the example).
        unsigned long long* trace = nullptr;
        // TUNE (experimental): pause between polls, poll_sleep x s_sleep 1 (about 64 cycles each),
        // or -poll_sleep x s_sleep 127 when negative; env MOE_PERSISTENT_POLL_SLEEP. Polling down
        // workgroups slow the gate_up GEMMs they wait for.
        index_t poll_sleep = 1;
        // TUNE (experimental): 1 polls with a device-scope atomic load instead of a
        // compare-exchange; env MOE_PERSISTENT_POLL_LOAD.
        index_t poll_load = 0;
        // TUNE (experimental): K slices fill grid / slice_div workgroups (1: the whole grid; 2,
        // half the grid, is as fast with 256 CUs, slower with 96); 0: max_slices regardless of the
        // grid. Env MOE_PERSISTENT_SLICE_DIV.
        index_t slice_div = 1;
    };

    // int32 words of workspace for up to max_row_tiles row tiles of up to max_slices K slices, with
    // gate_up_tiles gate_up column tiles (gate_up N / GateUpNPerBlock).
    CK_TILE_HOST static constexpr std::size_t
    WorkspaceWords(index_t max_row_tiles, index_t max_slices, index_t gate_up_tiles)
    {
        return (2 * std::size_t(max_row_tiles) * max_slices + 2 + kLeftGroups) * kCounterStride +
               std::size_t(max_row_tiles) * gate_up_tiles;
    }

    // Most K slices worth allowing for a down projection of k columns: one per 256 columns.
    CK_TILE_HOST_DEVICE static constexpr index_t MaxUsefulSlices(index_t k) { return k / 256; }

    template <typename GateUpHostArgs, typename DownHostArgs>
    CK_TILE_HOST static auto MakeKargs(const GateUpHostArgs& gate_up,
                                       const DownHostArgs& down,
                                       void* workspace,
                                       index_t max_slices = 1)
    {
        auto g = GateUpKernel::MakeKernelArgs(gate_up);
        auto d = DownKernel::MakeKernelArgs(down);
        return Kargs<decltype(g), decltype(d)>{
            g,
            d,
            static_cast<int32_t*>(workspace),
            integer_divide_ceil(gate_up.M, MPerBlock),
            max_slices,
            [] {
                const char* env = std::getenv("MOE_PERSISTENT_DEBUG");
                return env ? std::atoi(env) : 0;
            }(),
            nullptr,
            [] {
                const char* env = std::getenv("MOE_PERSISTENT_POLL_SLEEP");
                return env ? std::atoi(env) : 1;
            }(),
            [] {
                const char* env = std::getenv("MOE_PERSISTENT_POLL_LOAD");
                return env ? std::atoi(env) : 0;
            }(),
            [] {
                const char* env = std::getenv("MOE_PERSISTENT_SLICE_DIV");
                return env ? std::atoi(env) : 1;
            }()};
    }

    template <typename K>
    CK_TILE_HOST static bool IsSupportedArgument(const K& kargs)
    {
        // The down tasks have no device-scope acquire, so no cache may hold part of a row
        // tile's intermediate before that row tile is complete. Caches fill 256 bytes at a time
        // on gfx1250, so every slot row (stride / 2 bytes) and every row tile's scale block
        // (K bytes) must be whole 256-byte blocks: neighbouring slot rows belong to other row
        // tiles, and with a row stride that is not a multiple of 256 bytes the down projection
        // reads wrong values. Within a slot row, slices that share a 256-byte block wait for each
        // other (the reach); within a scale block a slice is slice bytes, whole blocks as K
        // slices are multiples of 256.
        if(kargs.workspace == nullptr || kargs.gate_up.N != 2 * kargs.down.K ||
           kargs.down.K % 256 != 0 || kargs.gate_up.stride_C != kargs.down.stride_A ||
           kargs.down.stride_A % 512 != 0 || kargs.gate_up.M != kargs.down.M ||
           kargs.gate_up.N % GateUpNPerBlock != 0 || kargs.down.N % DownNPerBlock != 0)
        {
            std::cerr << "MoeMxPersistentKernel: needs a workspace, N of gate_up = 2 x the down "
                         "projection's K (a multiple of 256), the intermediate's row stride "
                         "(stride_C of gate_up = stride_A of down) a multiple of 512, and the "
                         "same sorted rows for both"
                      << std::endl;
            return false;
        }
        static_assert(256 % DownKPerBlock == 0 && 256 % InterPerGateUpTile == 0,
                      "a 256-column slice must be whole down K tiles and gate_up tiles");
        if(kargs.max_slices <= 0 ||
           (DownKernel::Kind == MoeFlatmmKind::kFFN_gemm2_per_slot && kargs.max_slices != 1))
        {
            std::cerr << "MoeMxPersistentKernel: max_slices must be positive, and 1 for "
                         "gemm2_per_slot"
                      << std::endl;
            return false;
        }
        return GateUpKernel::IsSupportedArgument(kargs.gate_up) &&
               DownKernel::IsSupportedArgument(kargs.down);
    }

    CK_TILE_HOST static auto BlockSize() { return GateUpKernel::BlockSize(); }

    // Workgroups of this kernel (with kernel arguments K) that fit on the device at once.
    template <typename K>
    CK_TILE_HOST static index_t MaxResidentWorkgroups()
    {
        hipDeviceProp_t prop;
        int device = 0;
        HIP_CHECK_ERROR(hipGetDevice(&device));
        HIP_CHECK_ERROR(hipGetDeviceProperties(&prop, device));
        int per_cu = 0;
        HIP_CHECK_ERROR(hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_cu,
            reinterpret_cast<const void*>(kentry<kBlockPerCu, MoeMxPersistentKernel, K>),
            BlockSize().x,
            0));
        // TUNE (experimental): MOE_PERSISTENT_BLOCKS_PER_CU caps the workgroups per CU.
        if(const char* cap = std::getenv("MOE_PERSISTENT_BLOCKS_PER_CU"))
            per_cu = min(per_cu, std::atoi(cap));
        return prop.multiProcessorCount * max(per_cu, 1);
    }

    // Workgroups that fit on the device at once (more would only queue behind them), and no
    // more than there are tasks (row tiles bounded by the sorted rows). A speed choice only: the
    // launch finishes with any number of them running at once (see above).
    template <typename K>
    CK_TILE_HOST static auto GridSize(const K& kargs)
    {
        // No more workgroups than tasks: idle ones would only take launch slots.
        const index_t row_tiles = integer_divide_ceil(kargs.gate_up.M, MPerBlock);
        const index_t tasks     = row_tiles * (kargs.gate_up.N / GateUpNPerBlock +
                                           kargs.max_slices * (kargs.down.N / DownNPerBlock));
        // TUNE (experimental): env MOE_PERSISTENT_GRID=1 launches no more workgroups than
        // gate_up tasks, so none starts on a down task and polls while the gate_up GEMMs run
        // (the polls slow them); down tasks then go to workgroups as their gate_up ends.
        if(const char* env = std::getenv("MOE_PERSISTENT_GRID"); env && std::atoi(env) == 1)
            return dim3(min(MaxResidentWorkgroups<K>(),
                            max(row_tiles * (kargs.gate_up.N / GateUpNPerBlock), 1)));
        return dim3(min(MaxResidentWorkgroups<K>(), max(tasks, 1)));
    }

    [[nodiscard]] CK_TILE_HOST static std::string GetName()
    {
        return "moe_mx_persistent_" + GateUpKernel::GetName();
    }

    template <typename K>
    CK_TILE_DEVICE void operator()(K kargs) const
    {
        const index_t row_tiles = integer_divide_ceil(kargs.gate_up.p_max_token_id[0], MPerBlock);
        const index_t gate_up_n = kargs.gate_up.N / GateUpNPerBlock;
        const index_t down_n    = kargs.down.N / DownNPerBlock;
        const index_t inter     = kargs.down.K;

        // Slice count (see above): inter / slices a multiple of 256 (1 always qualifies).
        const index_t want = kargs.slice_div <= 0 ? kargs.max_slices
                                                  : min(kargs.max_slices,
                                                        max(index_t(gridDim.x) / kargs.slice_div /
                                                                max(row_tiles * down_n, index_t(1)),
                                                            index_t(1)));
        index_t slices     = 1;
        for(index_t sl = want; sl > 1; --sl)
            if(inter % (sl * 256) == 0)
            {
                slices = sl;
                break;
            }
        const index_t slice = inter / slices;

        int32_t* ready   = kargs.workspace;
        int32_t* waiters = ready + kargs.max_row_tiles * kargs.max_slices * kCounterStride;
        int32_t* launch  = waiters + kargs.max_row_tiles * kargs.max_slices * kCounterStride;
        int32_t* left    = launch + kCounterStride;
        int32_t* claims  = left + (1 + kLeftGroups) * kCounterStride;
        // This launch's number: claims below it are from earlier launches. The previous launch
        // advanced it after all its workgroups left, so every workgroup reads the same value.
        // A plain load: the launch writes it only after every workgroup has read it (the last one
        // to leave), and the previous launch's write is visible after its end. A device-scope
        // load of this one word by every workgroup costs more than the layer at decode sizes.
        const int32_t mine              = __builtin_amdgcn_readfirstlane(*launch) + 1;
        unsigned long long* const ttask = kargs.trace ? kargs.trace + gridDim.x : nullptr;
        if(kargs.trace && threadIdx.x == 0)
            kargs.trace[blockIdx.x] = __builtin_readsteadycounter();
        auto trace_gemm = [&](index_t idx,
                              unsigned long long arrive,
                              unsigned long long t0,
                              unsigned long long c0) {
            if(ttask && threadIdx.x == 0)
            {
                ttask[6 * idx + 0] = arrive;
                ttask[6 * idx + 1] = t0;
                ttask[6 * idx + 2] = __builtin_readsteadycounter();
                ttask[6 * idx + 3] = blockIdx.x + 1;
                ttask[6 * idx + 4] = c0;
                ttask[6 * idx + 5] = __builtin_readcyclecounter();
            }
        };
        index_t traced_task           = -1;
        unsigned long long arrived_at = 0;

        // Columns [reach_begin(s), reach_end(s)) of slice s's reach.
        auto reach_begin = [&](index_t sl) { return sl * slice / kReachCols * kReachCols; };
        auto reach_end   = [&](index_t sl) {
            return min(integer_least_multiple((sl + 1) * slice, kReachCols), inter);
        };
        const index_t gate_up_tasks = row_tiles * gate_up_n;
        const index_t tasks         = gate_up_tasks + row_tiles * slices * down_n;

        // Thread 0: claim gate_up task (m, g) for this workgroup; false if already claimed.
        auto claim = [&](index_t m, index_t g) {
            return __scoped_atomic_fetch_max(
                       &claims[m * gate_up_n + g], mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   mine;
        };
        // Whole workgroup: run a claimed gate_up task and publish it.
        auto run_gate_up = [&](index_t m, index_t g) {
            GateUpKernel{}(kargs.gate_up, m, g);
            // All its device-scope stores complete, then one count for each slice whose reach
            // contains this tile's columns: those overlapping the tile's 256-byte block.
            if(kargs.debug == 7)
                return;
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
            __builtin_amdgcn_s_barrier();
            if(threadIdx.x == 0)
            {
                const index_t block = g * InterPerGateUpTile / kReachCols * kReachCols;
                const index_t s_end = min(slices, (block + kReachCols - 1) / slice + 1);
                for(index_t sl = block / slice; sl < s_end; ++sl)
                    __scoped_atomic_fetch_add(&ready[(m * slices + sl) * kCounterStride],
                                              1,
                                              __ATOMIC_RELAXED,
                                              __MEMORY_SCOPE_DEVICE);
            }
        };

        __shared__ index_t s_flag; // thread 0's decision, for the whole workgroup
        const index_t first = kargs.debug == 2 ? gate_up_tasks : 0;
        const index_t last =
            (kargs.debug == 1 || kargs.debug >= 6) ? gate_up_tasks : (kargs.debug >= 4 ? 0 : tasks);
        // One call site per GEMM (a gate_up task, the gate_up task a waiting down task helps
        // with, and a down task with or without K slices all go through the same call): each
        // call site is a whole inlined GEMM: two instead of four halve the code (7k instructions
        // instead of 12k) and cut SGPR spills (about 80 instead of 105). Layer time unchanged on
        // gfx1250 (the code size was not why tasks run slower here than in the standalone GEMMs).
        for(index_t task = first + blockIdx.x; task < last;)
        {
            block_sync_lds(); // the previous GEMM's LDS reads before this one's LDS writes
            if(ttask && task != traced_task)
            {
                traced_task = task;
                arrived_at  = __builtin_readsteadycounter();
            }
            index_t gu_m = -1, gu_g = 0; // the gate_up task to run in this round, if any
            bool done = true;            // this task is finished after this round
            if(task < gate_up_tasks)
            {
                const index_t m = task / gate_up_n;
                const index_t g = task % gate_up_n;
                if(threadIdx.x == 0)
                    s_flag = (kargs.debug >= 6 || claim(m, g)) ? 1 : 0;
                block_sync_lds();
                if(s_flag) // else a waiting down task ran it already
                {
                    gu_m = m;
                    gu_g = g;
                }
            }
            else
            {
                const index_t t      = task - gate_up_tasks;
                const index_t ms     = t / down_n; // m * slices + s
                const index_t m      = ms / slices;
                const index_t s      = ms % slices;
                const int32_t needed = (reach_end(s) - reach_begin(s)) / InterPerGateUpTile;
                index_t flag         = -1;
                if(kargs.debug == 8 || kargs.debug == 9)
                {
                    // Probe: a down workgroup that only stays resident (8: wave 0 sleeps, the
                    // others wait at a barrier; 9: every wave sleeps), then skips its GEMM.
                    if(kargs.debug == 9 || threadIdx.x < get_warp_size())
                        for(index_t z = 0; z < 10; ++z)
                            __builtin_amdgcn_s_sleep(127);
                    block_sync_lds();
                    task += gridDim.x;
                    continue;
                }
                if(kargs.debug < 2)
                {
                    if(threadIdx.x == 0)
                    {
                        s_flag = -2; // keep waiting
                        // Poll with a compare-exchange that never changes the count: a real
                        // atomic, done at the L2. (An idempotent fetch_add(0) is folded into a
                        // plain load, which on gfx1250 can keep returning a stale count.)
                        // At least one poll per round, so a ready count is always seen.
                        for(index_t poll = 0;; ++poll)
                        {
                            int32_t seen = needed;
                            if(kargs.poll_load
                                   ? __scoped_atomic_load_n(&ready[ms * kCounterStride],
                                                            __ATOMIC_RELAXED,
                                                            __MEMORY_SCOPE_DEVICE) == needed
                                   : __scoped_atomic_compare_exchange_n(&ready[ms * kCounterStride],
                                                                        &seen,
                                                                        needed,
                                                                        false,
                                                                        __ATOMIC_RELAXED,
                                                                        __ATOMIC_RELAXED,
                                                                        __MEMORY_SCOPE_DEVICE))
                            {
                                s_flag = -1; // ready
                                break;
                            }
                            if(poll >= kPollsBeforeHelp)
                                break;
                            // poll_sleep > 0: that many s_sleep 1; < 0: -poll_sleep s_sleep 127.
                            for(index_t z = 0; z < kargs.poll_sleep; ++z)
                                __builtin_amdgcn_s_sleep(1);
                            for(index_t z = 0; z < -kargs.poll_sleep; ++z)
                                __builtin_amdgcn_s_sleep(127);
                        }
                        // Still waiting: help with a gate_up task of the reach that nobody has
                        // claimed (its workgroup may not be running).
                        for(index_t g = reach_begin(s) / InterPerGateUpTile;
                            s_flag == -2 && g < reach_end(s) / InterPerGateUpTile;
                            ++g)
                            if(claim(m, g))
                                s_flag = g;
                        // The last waiter of this (row tile, slice) resets its counters for the
                        // next launch.
                        if(s_flag == -1 &&
                           __scoped_atomic_fetch_add(&waiters[ms * kCounterStride],
                                                     1,
                                                     __ATOMIC_RELAXED,
                                                     __MEMORY_SCOPE_DEVICE) == down_n - 1)
                        {
                            __scoped_atomic_store_n(&waiters[ms * kCounterStride],
                                                    0,
                                                    __ATOMIC_RELAXED,
                                                    __MEMORY_SCOPE_DEVICE);
                            __scoped_atomic_store_n(&ready[ms * kCounterStride],
                                                    0,
                                                    __ATOMIC_RELAXED,
                                                    __MEMORY_SCOPE_DEVICE);
                        }
                    }
                    block_sync_lds();
                    flag = s_flag;
                    block_sync_lds(); // everyone read s_flag before thread 0 writes it again
                }
                if(flag == -1)
                {
                    // Workgroup acquire: keeps the compiler from moving the intermediate's loads
                    // above the wait. No device-scope acquire is needed (an agent-scope cache
                    // invalidate costs more than the down task at decode sizes): no workgroup
                    // reads any 256-byte block of row tile m's intermediate before that block is
                    // complete (see the layout checks in IsSupportedArgument; padded sorted rows
                    // are masked without a memory access), so no cache holds a stale copy, and
                    // the launch drops lines left by earlier launches.
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
                    const unsigned long long t0 = ttask ? __builtin_readsteadycounter() : 0;
                    const unsigned long long c0 = ttask ? __builtin_readcyclecounter() : 0;
                    DownKernel{}(kargs.down, m, t % down_n, s * slice, slices == 1 ? -1 : slice);
                    trace_gemm(task, arrived_at, t0, c0);
                }
                else
                {
                    done = false; // wait again (after helping, if flag names a gate_up task)
                    if(flag >= 0)
                    {
                        gu_m = m;
                        gu_g = flag;
                    }
                }
            }
            if(gu_m >= 0)
            {
                const unsigned long long t0 = ttask ? __builtin_readsteadycounter() : 0;
                const unsigned long long c0 = ttask ? __builtin_readcyclecounter() : 0;
                run_gate_up(gu_m, gu_g);
                trace_gemm(gu_m * gate_up_n + gu_g, task < gate_up_tasks ? arrived_at : t0, t0, c0);
            }
            if(done)
                task += gridDim.x;
        }
        // The last workgroup to leave advances the launch number: every claim of this launch is
        // made by then, and the next launch's workgroups read it after this one ends.
        // Counted in two levels: one counter per group of workgroups (blockIdx.x % groups), then
        // one count per group. On one counter the grid's atomics queue on one address: with 768
        // workgroups on gfx1250 an empty launch takes 2.6x as long (when all leave at once).
        if(kargs.debug != 5 && threadIdx.x == 0)
        {
            const index_t grid    = gridDim.x;
            const index_t groups  = min(grid, kLeftGroups);
            const index_t g       = blockIdx.x % groups;
            const index_t members = grid / groups + (g < grid % groups ? 1 : 0);
            int32_t* mine_group   = left + (1 + g) * kCounterStride;
            if(__scoped_atomic_fetch_add(mine_group, 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) ==
               members - 1)
            {
                __scoped_atomic_store_n(mine_group, 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                if(__scoped_atomic_fetch_add(left, 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) ==
                   groups - 1)
                {
                    __scoped_atomic_store_n(left, 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __scoped_atomic_store_n(launch, mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
        }
    }
};

} // namespace ck_tile
