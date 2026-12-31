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

    /// How a ds_load batch catches up after falling behind its even line.
    /// 0 Manual, 1 Auto.
    enum class DsCatchUpMode : int {
        Manual = 0,  ///< Add dsCatchUpPace, then raise toward the per-batch cap if needed
        Auto = 1,    ///< all the stage is behind, so the batch ends back on the even line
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
        /// Manual (default): a batch behind the even line adds dsCatchUpPace loads (0 = no
        /// fixed step), then at least what it needs to finish, capped by the LDS batch rate.
        /// Auto: the quota plus all the stage is behind, so the batch ends back on the even line;
        /// what the LDS credits or the dependencies hold back is owed by the next batch. No pace,
        /// no cap. Auto also frees a ds_read credit every 3 cycles instead of after the hardware
        /// lifetime, in a region planned at one ds_load per 3 cycles and in the drain kept for a
        /// barrier with no planned drain.
        DsCatchUpMode dsCatchUpMode = DsCatchUpMode::Manual;
        /// Manual mode only. ds_loads a WMMA batch (dsBatchWmmas WMMAs) may take above the
        /// region's even share when the batch began behind the even line (a dependency delayed
        /// its loads), so the region closes the gap gradually. 0 = no catching up.
        int dsCatchUpPace = 2;
        /// WMMAs per ds_load pacing batch (independent of the queue refill batch wmmaBatchSize).
        int dsBatchWmmas = 4;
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
        /// The GIR frame pipeline owns synchronization and materializes its fences after
        /// scheduling. Keep the DAG unconstrained, but let candidate selection avoid orders that
        /// the final InsertWaitAluPass would have to repair.
        bool girFramePipeline = false;
        /// Mirrors ModuleOptions::LockDsReadOrder. Defaults on: ds_loads that
        /// share a PSEUDO memory token are chained into dsReadPriority order.
        /// Loads on different tokens are not ordered against each other, except
        /// the next-trip prefetches (loop ds_loads whose matrix consumers are all
        /// reached across a back edge), which also form one chain across tokens.
        /// Set false to leave a ready lower-priority ds_load free to issue first.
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
        /// Mirrors ModuleOptions::WmmaParentValuLeadWindows. A VALU feeding a WMMA issues no
        /// earlier than the WMMA this many windows before its first consumer, and the ds pacer
        /// moves a ds_load that feeds a WMMA through such a VALU earlier by the same amount.
        int wmmaParentValuLeadWindows = 2;
        /// Mirrors ModuleOptions::WmmaParentValuFirst. Inside a WMMA window, a ready, RAW-free
        /// VALU feeding a WMMA is picked before ds_loads and other fillers, past the window fill
        /// quota, whenever a VALU co-issue slot is free. A barrier, last ds_load or prefetch that
        /// is due goes first, and so does a tensor_load or prefetch that is the next pickable
        /// non-WMMA; a prefetch that is not due does not stop the VALU when a ds_load is next.
        /// The option also turns on the promotion of the last ds_load before a barrier
        /// (promoteDueLastDs) in every region of the kernel where dsSpread is on. Such a load can
        /// then go ahead of a WMMA even when no VALU competes. Without the option only the loop
        /// queue-fill policy turns that on.
        bool wmmaParentValuFirst = false;
        /// Mirrors ModuleOptions::DsLoadForRegionValuFirst. Among the ds_loads with no WMMA
        /// consumer in the region, those read by a VALU of the region are ordered first.
        bool dsLoadForRegionValuFirst = false;
        /// Mirrors ModuleOptions::WaitAluHoldStrictCount. A VALU/other filler that
        /// InsertWaitAlu would put an s_wait_alu of count <= this before (WaitAluTracker
        /// query) is held until just before the next s_barrier_wait; < 0 = off.
        int waitAluHoldStrictCount = -1;
        /// Mirrors ModuleOptions::EnableESM2: InsertWaitAlu runs, so the queue keeps its
        /// scoreboard (WaitAluTracker) and asks it where fillers and unplaced memory ops go.
        bool waitAluScoreboard = false;
        /// Mirrors ModuleOptions::PrefetchLeadWmmas. A global prefetch is held until
        /// this many WMMA windows before the tensor_load it precedes, staggered over its
        /// group; below 8 marks a single-stage loop (whole group at the load's window,
        /// ahead of the stage barrier); 0 = off.
        int prefetchLeadWmmas = 0;
        /// Mirrors ModuleOptions::PrefetchLeadCycles. When > 0 it replaces
        /// prefetchLeadWmmas in blocks with WMMAs: the lead in windows is
        /// ceil(cycles / the first WMMA's latency) - 2, at least 8 (StageWmmaCounter).
        int prefetchLeadCycles = 0;
        /// Mirrors ModuleOptions::PrefetchLeadMinStageWmmas. A basic block whose stages
        /// (WMMAs / tensor_load groups) are shorter than this runs with no multi-stage
        /// prefetch lead (8 or more); a single-stage lead (below 8) is kept.
        int prefetchLeadMinStageWmmas = 64;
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

    /// Treat the VGPR bank slots an instruction does not use as don't-care
    /// (VgprMsbPolicy::UnusedSlotsDontCare): a setter is needed only when a slot
    /// it uses holds another bank, and a setter nothing has read since takes the
    /// banks a later instruction needs. InsertVgprMsbPass emits by it, the
    /// scheduler's bank tiebreak and the RA's switch prediction follow it.
    /// Set from module option `VgprMsbUnusedSlotsDontCare`. On by default, like the option.
    bool vgprMsbUnusedSlotsDontCare = true;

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

    /// rocisa archCaps `RequiresVNopAfterTensorOp`: a 32-bit v_nop must be the next
    /// instruction after every tensor op (InsertTensorOpVNopPass). The DAG scheduler, which
    /// runs before that pass, costs the v_nop as part of the tensor op (trailingVNops()). False on
    /// the standalone path, which has no rocisa to ask. Every in-tree entry point sets it --
    /// `Backend::configurePassManager` from `ModuleOptions`, and `stinkytofu-opt` from its
    /// `--arch` target ID and `--no-tensor-op-vnop`.
    bool requiresVNopAfterTensorOp = false;

    /// gfx1250 logical-IR migration (W1): MFMA/WMMA-family capability bits,
    /// forwarded from rocisa's asmCaps (Tensile AsmCaps.py) via ModuleOptions so
    /// ToStinkyAsmPass can re-derive the MFMA mnemonic / scale-operand / matrix-fmt
    /// decisions in lowering -- the same verdicts the rocisa->logical converter used
    /// to bake in -- instead of parsing them back out of rocisa's printed text.
    /// Default false (no MFMA/WMMA), matching a bare context or a non-matrix arch.
    bool hasMFMA = false;
    bool hasWMMA_V1 = false;
    bool hasWMMA_V3 = false;
    bool hasWMMA_f8f6f4 = false;

    /// gfx1250-strict per-build workaround (rocIsa::getForceScaledWMMA): low-precision
    /// WMMA must use the v_wmma_scale_* encoding. NOT an isaVersion fact -- it is a
    /// stepping toggle, so it is derived in capsFromOptions from the build arch name
    /// (ArchName == "gfx1250-strict"), mirroring KernelWriter's
    /// ti.setForceScaledWMMA(_stArchName == "gfx1250-strict").
    bool forceScaledWMMA = false;
};
}  // namespace stinkytofu
