/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */
#pragma once

#include <array>
#include <climits>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace stinkytofu {
// Error codes for StinkyIRConverter operations
enum class StinkyErrorCode : int {
    SUCCESS = 0,
    PASSCTX_EMPTY = 1,
    PARSE_ERROR = 2,
};

/// GEMM-specific tile configuration
/// This configuration is specific to GEMM kernels and their tiling strategy
/// Note: WavefrontSize is NOT included here as it's derived from architecture,
///       not a user-configurable parameter. Use getWaveFrontSize(arch) to query
///       it.
struct GemmTileConfig {
    // Every member carries a default initializer. Only `arch` used to, so a
    // default-initialized GemmTileConfig left the rest holding whatever was on
    // the stack. Passes read these (NumWaves in RemoveDscntPass and in the CDNA5
    // ds issue-cost model), so scheduling could depend on leftover memory --
    // quiet, and different between runs. Sanitizers flag it as a read of an
    // uninitialized value.
    //
    // NumWaves defaults to 1 rather than 0 because 1 is a real occupancy: a
    // reader gets single-wave behaviour, not a sentinel it has to special-case.
    // The tile sizes default to 0, which is NOT a valid tile, so 0 there means
    // "nobody configured this" and is worth complaining about.
    std::array<int, 3> arch{0, 0, 0};  ///< GPU architecture [gfx, major, minor]
    std::string archName;              ///< Stepping, e.g. "gfx1250v0"; empty = resolve by arch only
    uint32_t TileA0 = 0;               ///< Tile size for A dimension 0; 0 = unset
    uint32_t TileB0 = 0;               ///< Tile size for B dimension 0; 0 = unset
    uint32_t TileM0 = 0;               ///< Tile size for M dimension 0; 0 = unset
    uint32_t NumGRA = 0;               ///< Number of global read A
    uint32_t NumGRB = 0;               ///< Number of global read B
    uint32_t NumGRM = 0;               ///< Number of global read M
    uint32_t NumWaves = 1;             ///< Number of waves; 1 = single wave
};

/// Pass-specific feature configuration
/// Categorizes optimization behaviors into semantics, properties, and features
struct PassFeatureConfig {
    /// Loop structure and unrolling properties
    /// These are code structure PROPERTIES (not optional features)
    struct LoopConfig {
        bool unrollGemm = false;  ///< Whether GEMM loops are unrolled
    };

    /// DAG scheduler switches.
    /// DS read reorder strategy for WMMA operand scheduling.
    enum class DsReadOrder {
        ProgramOrder,    ///< No reorder (AABB)
        Ascending,       ///< Pair by WMMA affinity: A0 B0 A1 B1
        AscendingCache,  ///< Zigzag for cache reuse: A0 B0 B1 A1
    };

    enum class WmmaRefillMode : int {
        Fixed = 0,    ///< A refill issues wmmaBatchSize WMMAs
        Dynamic = 1,  ///< A refill issues WMMAs until the queued cover reaches wmmaRefillToCycles
    };

    struct DagFeatures {
        bool distributeGlobalRead = false;                 ///< Enable global read distribution
        DsReadOrder dsReadOrder = DsReadOrder::Ascending;  ///< DS read reorder strategy
        /// Max in-flight tensor_load_to_lds credits (HW queue depth, to connect to
        /// sw math cycles). 0 disables the throttle (current behavior).
        int globalReadQueueDepth = 0;
        /// Modeled cycles until one tensor_load_to_lds credit frees. Fed from the
        /// cost/cycle model; varies with layout and problem size.
        int globalReadDrainLatency = 0;
        int dsReadQueueDepth = 0;
        int dsReadDrainLatency = 0;
        int tensorLoadWmmaSpace = 0;
        /// Cycles of queued WMMA work that must remain before a non-WMMA pick (ds_load,
        /// filler, tensor_load) may issue; below it, and with room in the queue, the next
        /// ready WMMA goes first so the pipe never runs dry. Picks the scheduler is forced
        /// to make (a promoted barrier) are not held. < 0 = automatic: one WMMA short of a full
        /// queue, (queue depth - 1) x the next WMMA's latency. The queue depth comes from
        /// each matrix opcode's hardware descriptor. 0 = the queue model is off (the
        /// single-window model: a WMMA waits for the previous one to finish).
        int wmmaQueueCoverCycles = 0;
        /// Cap the work scheduled between two WMMAs: at most wmmaGapMaxInsts non-WMMA
        /// instructions and at most wmmaGapMaxMsbSwitches VGPR MSB switches (s_set_vgpr_msb). The switch into the next WMMA is not
        /// counted. A pick that would break the cap issues the next ready WMMA instead; with no
        /// WMMA ready, or for a promoted pick, the cap is relaxed. Waits inserted after
        /// scheduling are not counted. false = no cap.
        bool wmmaGapMsbBudget = false;
        /// Mirrors ModuleOptions::WmmaGapMaxInsts. The non-WMMA instruction cap of
        /// wmmaGapMsbBudget; only read when that is on. Negative (-1) = no instruction cap.
        int wmmaGapMaxInsts = 6;
        /// Mirrors ModuleOptions::WmmaGapMaxMsbSwitches. The MSB-switch cap of
        /// wmmaGapMsbBudget; only read when that is on. 0 = no switch inside a gap;
        /// negative (-1) = no switch cap.
        int wmmaGapMaxMsbSwitches = 3;
        /// How many WMMAs one refill issues once the queue drops below the refill line
        /// (wmmaQueueCoverCycles). Fixed: wmmaBatchSize of them. Dynamic: as many as it takes
        /// for the queued cover to reach wmmaRefillToCycles, counted from the live timeline.
        WmmaRefillMode wmmaRefillMode = WmmaRefillMode::Fixed;
        /// Fixed mode: WMMAs per refill. <= 0 is treated as 1.
        int wmmaBatchSize = 1;
        /// Dynamic mode: queued cover (cycles) a refill fills up to. 0 = a full queue
        /// (queue depth * the WMMA latency).
        int wmmaRefillToCycles = 0;
        /// Extra modeled cycles required between a queue-fill-held ds_load's return and its first
        /// matrix consumer. The production backend supplies the resolved scheduling-policy value;
        /// direct pass users may leave it at 0 for no additional safety margin.
        int queueFillSafetyMarginCycles = 0;
        /// Spread ds_loads over the region's WMMA batches: each batch takes the region's even share
        /// (see DsSpreadPacer), and a load issues only while the ds queue has a free credit. Off =
        /// ds_loads issue as soon as they are ready and a credit is free.
        bool dsSpread = true;
        /// Cycles the LDS needs to return one ds_load (its return rate, the old throttle latency /
        /// queue depth). The windows the ds_loads in front of a barrier need are at least
        /// loads * cycles / WMMA window. 0 = off (the even-spread density only).
        int dsReadCyclesPerLoad = 0;
        /// Lifetime of one in-flight ds_read whose destination payload is 64 bits.
        /// 0 keeps every load on the shared readCreditLifetime (the behavior before
        /// per-width lifetimes). A positive value is that b64 lifetime; gfx1250's
        /// experimental measurement is HWModel::lds.readCreditLifetimeB64 (64).
        int dsReadCreditLifetimeB64 = 0;
        /// A ds_read whose destination payload is 32 bits (ds_load_b32, including the MX
        /// scale loads) takes the dsReadCreditLifetimeB64 lifetime too. No effect while
        /// dsReadCreditLifetimeB64 is 0. false = only 64-bit destinations take it.
        bool dsReadCreditLifetimeB32AsB64 = false;
        /// Number of WMMA windows to shift an exclusive ds_read-drain barrier
        /// and its following tensor-side barrier. Both ends move together so
        /// their WMMA spacing is preserved; 0 keeps the estimator's placement.
        int dsReadBarrierDelayWmmas = 0;
        /// Number of WMMA windows to move only an exclusive ds_read-drain barrier
        /// later, taken from its window to the following tensor-side barrier, which
        /// stays put. At least one WMMA is left in that window; 0 = off.
        int dsReadBarrierBorrowWmmas = 0;
        /// Number of WMMA windows to move only a tensor-side barrier pair earlier, so the last
        /// WMMAs of the window from the preceding exclusive ds_read-drain barrier go behind it;
        /// that barrier stays put. At least one WMMA is left in the window; 0 = off.
        int tensorBarrierPullWmmas = 0;
        /// The ds spread plan treats a tensor-side barrier that tensorBarrierPullWmmas moved
        /// earlier as if it had not moved: the stage it opens starts at the unpulled window and
        /// none of its loads issues before it, so the pulled WMMAs do not stretch that stage. The
        /// barrier itself still issues at the pulled window. Mirrors
        /// ModuleOptions::DsPlanIgnoresTensorBarrierPull. false = the plan follows the pull.
        bool dsPlanIgnoresTensorBarrierPull = false;
        /// ds_loads a WMMA batch (dsBatchWmmas WMMAs) may take above the region's even share when
        /// the batch began behind the even line (a dependency delayed its loads), so the region
        /// closes the gap gradually. 0 = no catching up.
        int dsCatchUpPace = 2;
        /// A ds_load skips the N WMMA gaps after a gap that issued a ds_load when either of them
        /// is in a batch that began behind the even line, so catching up leaves at least N + 1
        /// WMMAs between ds_load gaps. With no WMMA ready the load issues. 0 = off.
        int dsCatchUpSkipWmma = 0;
        /// A ds_load whose stage is past its end (what is left of it is late, not paced) counts as
        /// catching up for dsCatchUpSkipWmma, and a due load obeys the skip too. Mirrors
        /// ModuleOptions::DsCatchUpSkipPastEnd. false = the skip ends with the stage.
        bool dsCatchUpSkipPastEnd = false;
        /// The WMMAs dsReadBarrierBorrowWmmas moved a ds_read-drain barrier later no longer count
        /// toward the pacing of the stage that barrier closes: its batches and per-batch quotas
        /// are those of the unborrowed stage. They become a grace span ending at the borrowed
        /// barrier, the latest the stage's last ds_load is due. Loads left past the unborrowed
        /// end keep the dsCatchUpSkipWmma skip until that deadline, and obey no skip from it on,
        /// whatever dsCatchUpSkipPastEnd says. Mirrors ModuleOptions::DsBorrowAsDeadline.
        bool dsBorrowAsDeadline = false;
        /// The most ds_loads that issue between two WMMAs (one WMMA gap). Past it a ds_load waits
        /// for the next WMMA; with no WMMA queued it still issues. Mirrors
        /// ModuleOptions::DsMaxLoadsPerGap. -1 (or any value <= 0) = no limit.
        int dsMaxLoadsPerGap = -1;
        /// The mode2 WAR gate (warGateWmmas) is lifted for a ds_load whose stage is behind its
        /// even line. With this on, the first ds_load of a WMMA gap is not lifted that way, so it
        /// waits until warGateWmmas matrix ops have issued since the WMMA that read its dest; the
        /// ds_loads after it in the same gap keep the relief. The region's last WMMA still lifts it.
        /// Mirrors ModuleOptions::WarGateStrictFirst. Needs enableESM2TrackValuVsrc.
        bool warGateStrictFirst = false;
        /// WMMAs per ds_load pacing batch (independent of the queue refill batch wmmaBatchSize).
        int dsBatchWmmas = 4;
        /// The ds_loads of a stage opened by a tensor-side barrier (the barrier whose dest LDS
        /// token the ds_loads behind it read, where s_wait_tensorcnt lands) keep the defaults of
        /// dsBatchWmmas and dsCatchUpSkipWmma, whatever those are set to. Other stages and the
        /// barrier-threshold prediction still use the configured values. false = off.
        bool dsTensorSideBarrierDefaultPacing = false;
        /// WMMAs per ds_load pacing batch of a stage opened by a tensor-side barrier, which runs
        /// from that barrier to the next barrier that closes it or to the region end. It replaces
        /// the default batch of dsTensorSideBarrierDefaultPacing (and the per-batch cap that goes
        /// with it); alone, it changes only the batch width and leaves dsCatchUpSkipWmma as
        /// configured. Other stages and the barrier-threshold prediction keep dsBatchWmmas.
        /// Mirrors ModuleOptions::DsTensorSideBatchWmmas. 0 = off.
        int dsTensorSideBatchWmmas = 0;
        /// A stage whose WMMA span is not a multiple of the batch width ends in a short batch.
        /// dsSpreadProportional gives every batch a share of the stage's ds_loads in proportion
        /// to its WMMA width (the short batch takes a short share). dsSpreadMergeTailBatch folds
        /// the short batch into the one before it (floor(span / batch) batches). The two exclude
        /// each other; both false = every batch takes the same share.
        bool dsSpreadProportional = false;
        bool dsSpreadMergeTailBatch = false;
        /// Extra cycles kept between an after-barrier and the before-side
        /// ds_loads when exclusive overlap uses gap placement. Converted to
        /// WMMA windows by the region's matrix latency. 0 disables the extra
        /// gap. Mirrors ModuleOptions::TensorLoadDsLoadGapCycles.
        int tensorLoadDsLoadGapCycles = 64;
        /// Unused by StinkyMergeBarrierPass. Adjacent groups merge only when no
        /// matrix instruction is issued between them. Kept so existing callers
        /// and --merge-barrier-threshold= still parse. Internal knob only —
        /// deliberately not surfaced as a module option, so TensileLite cannot
        /// set it.
        int mergeBarrierThreshold = 0;
        /// Mirrors ModuleOptions::ClusterBarrier: InsertClusterBarrierPass will run
        /// after the scheduler and plant SCC-clobbering handshakes around workgroup
        /// barriers. Enables the scheduler's cluster-barrier SCC rule and the
        /// CDNA5ReadyQueue paths that enforce it (see
        /// ReadyQueue::clusterBarrierEnabled).
        bool clusterBarrier = false;
        /// Mirrors ModuleOptions::LockDsReadOrder. Defaults on: ds_loads that
        /// share a PSEUDO memory token are chained into dsReadPriority order.
        /// Loads on different tokens are not ordered against each other. Set
        /// false to leave a ready lower-priority ds_load free to issue first.
        bool lockDsReadOrder = true;
        /// Mirrors moduleOptions.EnableESM2 && EnableESM2TrackValuVsrc. The mode2 WAR
        /// gate only recovers waits va_vsrc tracking creates, so it is inert when false.
        bool enableESM2TrackValuVsrc = false;
        /// Spread SALU/VALU fillers evenly across WMMA windows: each window is
        /// owed ceil(fillers / WMMAs) of its region and closes once that quota
        /// is met, instead of being padded to its full co-issue length. ds_load
        /// selection and coexec hazard padding are unaffected. See
        /// CDNA5ReadyQueue::fillQuotaPerWindow_ for the full mechanism.
        bool evenSpreadFillers = false;
        /// Mirrors ModuleOptions::WaitAluHoldStrictCount. A VALU/other filler that
        /// InsertWaitAlu would put an s_wait_alu of count <= this before (WaitAluTracker
        /// query) is held until just before the next s_barrier_wait; < 0 = off.
        int waitAluHoldStrictCount = -1;
        /// The wait-alu hold above is anchored to the first s_barrier_wait after the filler
        /// became ready. A filler that would take one of the windows before that wait (two, or six
        /// with waitAluHoldWideWindows), and that the wait does not depend on, is held until the
        /// wait has issued and then goes after it. A filler the wait depends on stays in those
        /// windows. Once that wait is passed the filler is not held for a later one.
        /// false = held again for every later wait.
        bool waitAluHoldFirstWaitOnly = false;
        /// Mirrors ModuleOptions::WaitAluHoldWideWindows. false = a held strict filler is
        /// released two WMMA windows before the s_barrier_wait it is held for; true = six.
        bool waitAluHoldWideWindows = false;
        /// Mirrors ModuleOptions::WaitAluHoldWindows: how many WMMA windows before the
        /// s_barrier_wait a held strict filler is released. > 0 wins over
        /// waitAluHoldWideWindows; 0 = unset (waitAluHoldWideWindows ? 6 : 2).
        int waitAluHoldWindows = 0;
        /// Mirrors ModuleOptions::DsOneWaitAluPerWindow. One WMMA window issues at most
        /// one ds_load that InsertWaitAlu would put an s_wait_alu before. A later ds_load
        /// that would also need one waits for the next WMMA. false = off.
        bool dsOneWaitAluPerWindow = false;
        /// Mirrors ModuleOptions::EnableESM2: InsertWaitAlu runs, so the queue keeps its
        /// scoreboard (WaitAluTracker) and asks it where fillers and unplaced memory ops go.
        bool waitAluScoreboard = false;
        /// Mirrors ModuleOptions::PrefetchLeadWmmas. A global prefetch is held until
        /// this many WMMA windows before the tensor_load it precedes, staggered over its
        /// group; below 8 marks a single-stage loop (whole group at the load's window,
        /// ahead of the stage barrier); 0 = off.
        int prefetchLeadWmmas = 0;
        /// Mirrors ModuleOptions::PrefetchLeadMinStageWmmas. A basic block whose stages
        /// (WMMAs / tensor_load groups) are shorter than this runs with no multi-stage
        /// prefetch lead (8 or more); a single-stage lead (below 8) is kept.
        int prefetchLeadMinStageWmmas = 64;
        /// Mirrors ModuleOptions::PrefetchLeadSpacingWmmas. WMMAs between consecutive
        /// prefetches of a lead group (the k-th at lead - k * N before its load);
        /// 0 = spread over the lead (lead / n).
        int prefetchLeadSpacingWmmas = 0;
        /// Mirrors ModuleOptions::WarGateWmmas. WMMAs a ds_load waits before
        /// overwriting a vgpr a WMMA read (WmmaVgprSrcToDsWrite); <= 0 = derived.
        int warGateWmmas = 0;
    };

    LoopConfig loopConfig;
    DagFeatures dagFeatures;
};

/// VGPR MSB encoding mode supported by the toolchain.
enum class VgprMsbMode : uint8_t {
    None,   ///< Toolchain does not support `s_set_vgpr_msb`
    Msb8,   ///< 8-bit form only (`s_set_vgpr_msb 0`)
    Msb16,  ///< 16-bit form (`s_set_vgpr_msb 0x0101`) — packs prev + curr MSB
};

/// Capabilities forwarded from rocisa (asmCaps and archCaps) by the conversion
/// layer, or discovered by ToolchainCaps::probe() for the standalone path.
struct AsmCapsConfig {
    VgprMsbMode vgprMsbMode = VgprMsbMode::None;

    /// rocisa archCaps `RequiresXCntForVolatileVMEM`. False on the standalone
    /// path, which has no rocisa to ask.
    /// When set alone (without `enableXnackReplay`), Gfx1250XnackHazardPass only
    /// inserts atomic drains (Rule 4a). See Gfx1250XnackHazardPass for the full
    /// rule set (Rules 1–4).
    bool requiresXCntForVolatileVMEM = false;

    /// Enable full XNACK replay protection in Gfx1250XnackHazardPass:
    ///   - Source-clobber checks: SMEM Rule 3, FLAT Rule 2
    ///   - Boundary drains: ForeverSleep, ScalarPrefetch, VgprMsb
    ///   - Atomic drains: Rule 4a (implies `requiresXCntForVolatileVMEM`)
    /// When false, all of the above are skipped; only Rule 4a remains
    /// active if `requiresXCntForVolatileVMEM` is set independently.
    /// See Gfx1250XnackHazardPass for the complete rule definitions.
    ///
    /// The relative SW instruction-prefetch passes read the same flag for the
    /// drain before a prefetch that would follow an open SMEM group, so a caller
    /// gets replay protection from both passes or from neither. There is
    /// deliberately no third "unspecified" state: a caller that leaves this false
    /// gets no gfx1250 replay protection anywhere, which is what
    /// Gfx1250XnackHazardPass has always done with it. Every in-tree entry point
    /// sets it -- `Backend::configurePassManager` from `ModuleOptions`, and
    /// `stinkytofu-opt` from its `--arch` target ID.
    bool enableXnackReplay = false;
};
}  // namespace stinkytofu
