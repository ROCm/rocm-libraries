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
/// @file Gfx1250Backend.cpp
/// @brief Registers the gfx1250 (RDNA4, arch 12.5.0) optimization pipeline with
/// BackendRegistry.
///
/// When this translation unit is linked, the gfx1250 pipeline builder is
/// registered globally so that Backend(module).runOptimization() automatically
/// picks it up for modules with arch {12, 5, 0}.

#include <algorithm>
#include <utility>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/asm/AsmVerifierPass.hpp"
#include "stinkytofu/analysis/asm/HazardVerifierPass.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/pipeline/BackendRegistry.hpp"
#include "stinkytofu/pipeline/ModuleAdaptors.hpp"
#include "stinkytofu/pipeline/OptimizationPasses.hpp"
#include "stinkytofu/pipeline/RegisterAllocationPipeline.hpp"
#include "stinkytofu/pipeline/ScopeAdaptor.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/AccumulateInstructionSizePass.hpp"
#include "stinkytofu/transforms/asm/AsmMovePropagationPass.hpp"
#include "stinkytofu/transforms/asm/CFGBuilderPass.hpp"
#include "stinkytofu/transforms/asm/EpilogueStoreSinkPass.hpp"
#include "stinkytofu/transforms/asm/EstimateAsmCyclesPass.hpp"
#include "stinkytofu/transforms/asm/FlattenCalleesPass.hpp"
#include "stinkytofu/transforms/asm/Gfx1250XnackHazardPass.hpp"
#include "stinkytofu/transforms/asm/GirFencePlacementPass.hpp"
#include "stinkytofu/transforms/asm/GirFrameContractImportPass.hpp"
#include "stinkytofu/transforms/asm/InsertClusterBarrierPass.hpp"
#include "stinkytofu/transforms/asm/InsertCoexecHazardPass.hpp"
#include "stinkytofu/transforms/asm/InsertDelayAluPass.hpp"
#include "stinkytofu/transforms/asm/InsertInitialUnclausedVmemPass.hpp"
#include "stinkytofu/transforms/asm/InsertTensorOpVNopPass.hpp"
#include "stinkytofu/transforms/asm/InsertVgprMsbPass.hpp"
#include "stinkytofu/transforms/asm/InsertWaitAluPass.hpp"
#include "stinkytofu/transforms/asm/LoopRegionRemarkPass.hpp"
#include "stinkytofu/transforms/asm/MemTokenConsistencyCheckPass.hpp"
#include "stinkytofu/transforms/asm/PrefetchBridgeSubstitutionPass.hpp"
#include "stinkytofu/transforms/asm/RegionClonePass.hpp"
#include "stinkytofu/transforms/asm/RemoveDelayAluPass.hpp"
#include "stinkytofu/transforms/asm/RemoveInstructionPass.hpp"
#include "stinkytofu/transforms/asm/RemoveWaitAluPass.hpp"
#include "stinkytofu/transforms/asm/SetMatrixReusePass.hpp"
#include "stinkytofu/transforms/asm/StinkyBuildImplicitDependencyPass.hpp"
#include "stinkytofu/transforms/asm/StinkyDAGSchedulerPass.hpp"
#include "stinkytofu/transforms/asm/StinkyMergeBarrierPass.hpp"
#include "stinkytofu/transforms/asm/StinkyRemoveNopPass.hpp"
#include "stinkytofu/transforms/asm/StinkyRemoveWaitCntPass.hpp"
#include "stinkytofu/transforms/asm/StinkyWaitCntInsertionPass.hpp"
#include "stinkytofu/transforms/asm/SwInstructionPrefetchAbsDynamicPass.hpp"
#include "stinkytofu/transforms/asm/SwInstructionPrefetchAbsStaticPass.hpp"
#include "stinkytofu/transforms/asm/SwInstructionPrefetchRelDynamicPass.hpp"
#include "stinkytofu/transforms/asm/SwInstructionPrefetchRelStaticPass.hpp"
#include "stinkytofu/transforms/asm/TDMLoadWaveSyncPass.hpp"
#include "stinkytofu/transforms/asm/VRegPlacementPass.hpp"
#include "stinkytofu/transforms/asm/WmmaInPlaceAccumulationCheckPass.hpp"
#include "stinkytofu/transforms/asm/dag/SchedulingKnobHeuristics.hpp"

namespace stinkytofu {
namespace {
// Deliberately a literal triple rather than getArchTriple(GfxArchID::Gfx1250):
// this file is compiled into every build, including a Gfx1250v0-only one where
// that enumerator does not exist. Keying on {12,5,0} is also what gives v0 v1's
// pipeline, which is correct -- the two steppings differ in instruction timing,
// not in which passes should run.
constexpr std::array<int, 3> GFX1250_ARCH{12, 5, 0};
constexpr std::array<int, 3> GFX1251_ARCH{12, 5, 1};

bool shouldInsertGirFrameWaits(const StinkyAsmModule& module, bool enableWaitCnt) {
    const auto& options = module.getModuleOptions();
    return enableWaitCnt && options.EnableGirFramePipeline &&
           options.EnableGirFrameWaitCntInsertion;
}

/// Build the gfx1250 per-region optimization passes into a PassManager.
/// TODO: enableWaitCnt is a per-pass toggle for the
/// bring-up phase. Once the pipeline stabilizes, pass selection should
/// be controlled by OptLevel.
void addGfx1250RegionPasses(PassManager& pm, const StinkyAsmModule& module, OptLevel optLevel,
                            bool enableWaitCnt, bool runScheduler, bool disableWaitCntRemoval,
                            std::vector<CloneSpec> earlyPhaseClones = {}, int hiPrecParitySgpr = -1,
                            int hiPrecHoistXors = 0) {
    // Verify IR integrity before running any passes
    // This catches IR corruption early before it propagates through optimization
    pm.addPass(createStinkyIRVerifierPass());

    pm.addPass(createCFGBuilderPass());
    if (runScheduler && !earlyPhaseClones.empty()) {
        // Run WmmaHiPrecPhase before DAG scheduling so coin=0 and coin=1 loop
        // bodies are each scheduled with their actual (post-deletion) v_xor set.
        pm.addPass(
            createRegionClonePass(std::move(earlyPhaseClones), hiPrecParitySgpr, hiPrecHoistXors));
    }
    if (module.getModuleOptions().EnableGirFramePipeline)
        pm.addPass(createGirFrameContractImportPass(module));
    // Removal and insertion are separable: keeping the incoming waits lets a producer that already
    // derived them hand them over, and insertion CREDITS them (`observedWaitDrains`) rather than
    // duplicating.  Insertion still covers every edge the producer did not name.
    if (enableWaitCnt && !disableWaitCntRemoval) {
        // Only O3 has the hazard pass that re-places xcnt. kmcnt and tensor keep
        // the defaults; RemoveWaitCntOptions documents why each is exempt.
        RemoveWaitCntOptions removeOptions;
        removeOptions.removeXcnt = (optLevel == OptLevel::O3);
        pm.addPass(createStinkyRemoveWaitCntPass(removeOptions));
        pm.addPass(createStinkyRemoveNopPass());
    }

    // addPeepholeOptPasses(pm, optLevel);

    // Materialize GIR fences before dependency construction. The implicit-dependency pass derives
    // each fence's LDS tokens from the frame graph, making the fence a movable scheduler node
    // constrained by the producer -> fence -> consumer token chain. Counter waits are deliberately
    // deferred until after scheduling, where insertGirFrameWaits verifies every exact hazard
    // path is still fenced, recomputes the FIFO ranks, and materializes the waits.
    if (shouldInsertGirFrameWaits(module, enableWaitCnt)) pm.addPass(createGirFencePlacementPass());

    pm.addPass(createStinkyBuildImplicitDependencyPass());
    if (runScheduler) {
        pm.addPass(createStinkyDAGSchedulerPass());
        pm.addPass(createStinkyMergeBarrierPass());
    }
}

/// A fresh entry-scoped PassManager with analyses + standard instrumentation.
PassManager makeEntryPM(const StinkyAsmModule& module,
                        const std::shared_ptr<DebugOutputStreams>& debugStreams) {
    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    configureStandardInstrumentations(pm, module.getModuleOptions(), "module", debugStreams,
                                      &module);
    return pm;
}

/// Build the full gfx1250 pipeline into \p mpm.
///
/// Passes are grouped into adaptors added to the module pass manager in order.
/// Each adaptor wraps a single pass or a bucket (PassManager) and differs only
/// in scope:
///   - createFunctionToModuleAdaptor: runs on entry + every callable function
///   - createMainOnlyAdaptor:         runs on the entry only
bool buildGfx1250Pipeline(ModulePassManager& mpm, StinkyAsmModule& module, const PassBuilder& PB) {
    const auto& moduleOptions = module.getModuleOptions();
    const OptLevel optLevel = static_cast<OptLevel>(
        std::max(0, std::min(moduleOptions.OptLevel, static_cast<int>(OptLevel::O3))));
    const bool runScheduler = optLevel != OptLevel::O0;
    auto debugStreams = createDebugOutputStreams(moduleOptions);

    configureModuleInstrumentations(mpm, moduleOptions, "module", debugStreams, &module);

    // First, so that the passes below see the virtual registers of a VRegTable replaced by
    // physical ones (entry only: the producer attaches the VRegTable to the entry function). A
    // function without a VRegTable is left unchanged. A virtual operand in a callable function
    // of a module whose entry function has a VRegTable is refused.
    mpm.addPass(createVRegOutsideEntryCheck(createMainOnlyAdaptor(createVRegPlacementPass())));

    if (runScheduler || moduleOptions.EnableESM2) {
        // strip delay_alu before scheduling (whole-kernel: entry + callable
        // functions, so stale delay_alu does not survive into the emitted stream)
        mpm.addPass(createFunctionToModuleAdaptor(createRemoveDelayAluPass()));
        // strip s_wait_alu before scheduling (whole-kernel)
        mpm.addPass(createFunctionToModuleAdaptor(createRemoveWaitAluPass()));
    }

    // Region scheduling + kernel setup (entry only).
    {
        PassManager pm = makeEntryPM(module, debugStreams);
        pm.addPass(createStinkyRemoveNopPass(/*vNopOnly=*/true));
        PB.applyExtensionPoint(PipelineExtensionPoint::BeforeRegionPasses, pm, module);

        // -- region: loopWithPrefetch + noLoadLoopBody --
        // Both the DAG scheduler (O3) and waitcnt insertion need the region-scoped
        // CFG, so they share one region adaptor. Either gate is enough to enter
        // this block.
        // Resolve unset scheduling knobs from main-loop IR stats (or static
        // defaults when the main loop is missing/degenerate). User-set options
        // always win per knob. Shared by the DAG scheduler and cluster-barrier.
        const SchedulingFeatures schedulingFeatures = schedulingFeaturesFromModule(module);
        const HeuristicSchedulingKnobPolicy schedulingKnobPolicy;
        const ResolvedSchedulingKnobs resolvedKnobs = resolveSchedulingKnobs(
            schedulingFeatures, schedulingKnobOverridesFromModuleOptions(moduleOptions),
            schedulingKnobPolicy);
        // PASS_DEBUG gated: StinkyTofuDebugPass: "SchedulingKnobHeuristics"
        logResolvedSchedulingKnobsIfDebug(module.getName(), schedulingFeatures, resolvedKnobs);

        // A wave split of both coins would leave the non-wave-0 loops with labels that
        // InsertClusterBarrierPass cannot pair, so their handshakes could land in different
        // segments. Keep the phase clone late then: it refuses a wave-split loop.
        const bool splitsWaveLoop =
            moduleOptions.ClusterBarrier && moduleOptions.ClusterBarrierSplitWaveLoop;
        // Only the wait insertion after the move guards a moved XOR against its ds_load.
        const int hiPrecHoistXors =
            moduleOptions.EnableWaitCntInsertion ? resolvedKnobs.wmmaHiPrecPhaseHoistXors : 0;
        std::vector<CloneSpec> earlyPhaseClones;
        std::vector<CloneSpec> lateClones;
        for (const CloneSpec& spec : moduleOptions.CloneList) {
            if (runScheduler && !splitsWaveLoop && spec.name == "WmmaHiPrecPhase") {
                earlyPhaseClones.push_back(spec);
            } else {
                lateClones.push_back(spec);
            }
        }
        int hiPrecParitySgpr = -1;
        if (!earlyPhaseClones.empty()) {
            for (const auto& fn : module.getFunctions()) {
                if (fn != nullptr) {
                    hiPrecParitySgpr = findHiPrecParitySgpr(*fn);
                    if (hiPrecParitySgpr >= 0) break;
                }
            }
        }

        if (runScheduler || moduleOptions.EnableWaitCntInsertion) {
            PassFeatureConfig passFeatureConfig;
            // GIR RAW fence placement also consumes the WMMA queue shape in true-SIA0 mode,
            // where the DAG scheduler is disabled but wait/fence insertion still runs.
            passFeatureConfig.dagFeatures.wmmaQueueCoverCycles = moduleOptions.WmmaQueueCoverCycles;
            if (runScheduler) {
                passFeatureConfig.loopConfig.unrollGemm = true;
                passFeatureConfig.dagFeatures.distributeGlobalRead = true;
                passFeatureConfig.dagFeatures.dsReadQueueDepth = moduleOptions.DsReadQueueDepth;
                passFeatureConfig.dagFeatures.dsReadDrainLatency = moduleOptions.DsReadDrainLatency;
                passFeatureConfig.dagFeatures.tensorLoadWmmaSpace =
                    resolvedKnobs.tensorLoadWmmaSpace;
                passFeatureConfig.dagFeatures.tensorLoadDsLoadGapCycles =
                    resolvedKnobs.tensorLoadDsLoadGapCycles;
                passFeatureConfig.dagFeatures.wmmaRefillMode =
                    static_cast<PassFeatureConfig::WmmaRefillMode>(moduleOptions.WmmaRefillMode);
                passFeatureConfig.dagFeatures.wmmaBatchSize =
                    std::max(1, moduleOptions.WmmaBatchSize);
                passFeatureConfig.dagFeatures.wmmaRefillToCycles = moduleOptions.WmmaRefillToCycles;
                passFeatureConfig.dagFeatures.queueFillSafetyMarginCycles =
                    resolvedKnobs.queueFillSafetyMarginCycles;
                passFeatureConfig.dagFeatures.globalReadQueueDepth =
                    moduleOptions.GlobalReadQueueDepth;
                passFeatureConfig.dagFeatures.globalReadDrainLatency =
                    moduleOptions.GlobalReadDrainLatency;
                // Same option as InsertClusterBarrierPass below (see
                // cluster-barrier.md).
                passFeatureConfig.dagFeatures.clusterBarrier = moduleOptions.ClusterBarrier;
                passFeatureConfig.dagFeatures.girFramePipeline =
                    moduleOptions.EnableGirFramePipeline;
                passFeatureConfig.dagFeatures.lockDsReadOrder = moduleOptions.LockDsReadOrder;
                passFeatureConfig.dagFeatures.evenSpreadFillers = moduleOptions.EvenSpreadFillers;
                passFeatureConfig.dagFeatures.wmmaParentValuLeadWindows =
                    moduleOptions.WmmaParentValuLeadWindows;
                passFeatureConfig.dagFeatures.wmmaParentValuFirst =
                    moduleOptions.WmmaParentValuFirst;
                passFeatureConfig.dagFeatures.dsLoadForRegionValuFirst =
                    resolvedKnobs.dsLoadForRegionValuFirst;
                passFeatureConfig.dagFeatures.dsSpread = resolvedKnobs.dsSpread;
                passFeatureConfig.dagFeatures.dsCatchUpMode =
                    static_cast<PassFeatureConfig::DsCatchUpMode>(moduleOptions.DsCatchUpMode);
                passFeatureConfig.dagFeatures.dsCatchUpPace = moduleOptions.DsCatchUpPace;
                passFeatureConfig.dagFeatures.dsBatchWmmas = moduleOptions.DsBatchWmmas;
                passFeatureConfig.dagFeatures.dsReadCyclesPerLoad =
                    moduleOptions.DsReadCyclesPerLoad;
                // The hold mirrors InsertWaitAlu, which only runs with ESM2.
                passFeatureConfig.dagFeatures.waitAluHoldStrictCount =
                    moduleOptions.EnableESM2 ? moduleOptions.WaitAluHoldStrictCount : -1;
                passFeatureConfig.dagFeatures.waitAluScoreboard = moduleOptions.EnableESM2;
                passFeatureConfig.dagFeatures.prefetchLeadWmmas = moduleOptions.PrefetchLeadWmmas;
                passFeatureConfig.dagFeatures.prefetchLeadCycles = moduleOptions.PrefetchLeadCycles;
                passFeatureConfig.dagFeatures.prefetchLeadMinStageWmmas =
                    moduleOptions.PrefetchLeadMinStageWmmas;
                passFeatureConfig.dagFeatures.warGateWmmas = moduleOptions.WarGateWmmas;
                if (moduleOptions.DsReadOrder >= 0)
                    passFeatureConfig.dagFeatures.dsReadOrder =
                        static_cast<PassFeatureConfig::DsReadOrder>(moduleOptions.DsReadOrder);
                passFeatureConfig.dagFeatures.enableESM2TrackValuVsrc =
                    moduleOptions.EnableESM2 && moduleOptions.EnableESM2TrackValuVsrc;
            }

            PassManager innerPM;
            registerAllAnalyses(innerPM.getAnalysisManager());
            innerPM.setPassFeatureConfig(passFeatureConfig);
            configureStandardInstrumentations(innerPM, moduleOptions,
                                              "loopWithPrefetch+noLoadLoopBody", debugStreams);
            PB.applyExtensionPoint(PipelineExtensionPoint::InnerRegionBegin, innerPM, module);
            const bool useGirFrameWaits =
                shouldInsertGirFrameWaits(module, moduleOptions.EnableWaitCntInsertion);
            addGfx1250RegionPasses(innerPM, module, optLevel, moduleOptions.EnableWaitCntInsertion,
                                   runScheduler, moduleOptions.DisableWaitCntRemoval,
                                   std::move(earlyPhaseClones), hiPrecParitySgpr, hiPrecHoistXors);
            PB.applyExtensionPoint(PipelineExtensionPoint::InnerRegionEnd, innerPM, module);
            if (moduleOptions.EnableWaitCntInsertion) {
                WaitCntInsertionOptions waitCntOptions;
                waitCntOptions.enableLoopCarriedTokenDeps =
                    moduleOptions.EnableLoopCarriedTokenDeps;
                // A deep WMMA queue issues WMMAs back-to-back: one wait before the first.
                waitCntOptions.mergeWaitsInWmmaRuns = moduleOptions.WmmaQueueCoverCycles != 0;
                waitCntOptions.disableTensorcntInsertion = moduleOptions.DisableTensorcntInsertion;
                waitCntOptions.girFrameWaits = useGirFrameWaits;
                waitCntOptions.pruneDscnt = runScheduler && !moduleOptions.EnableGirFramePipeline;
                innerPM.addPass(createStinkyWaitCntInsertionPass(waitCntOptions));
            }

            pm.addPass(createKernelToRegionsPassAdaptor(
                module, {"loopWithPrefetch", "noLoadLoopBody"}, std::move(innerPM)));
        }

        if (moduleOptions.EnableESM2) {
            PassManager epiloguePM;
            registerAllAnalyses(epiloguePM.getAnalysisManager());
            configureStandardInstrumentations(epiloguePM, moduleOptions, "globalWriteEpilogue",
                                              debugStreams);
            epiloguePM.addPass(createEpilogueStoreSinkPass());
            pm.addPass(createKernelToRegionPassAdaptor(module, "globalWriteEpilogue",
                                                       std::move(epiloguePM)));
        }

        PB.applyExtensionPoint(PipelineExtensionPoint::AfterRegionPasses, pm, module);

        // Cluster-barrier insertion (kernel scope) — runs at every OptLevel when
        // the module opts in. Must precede InsertVgprMsbPass so the new
        // branches/labels are present when MSB configuration is materialized.
        // KernelWriter keeps these apart. A caller that sets both module options
        // directly would still split the loop and then clone only part of it.
        if (moduleOptions.ClusterBarrier && moduleOptions.ClusterBarrierSplitWaveLoop) {
            for (const CloneSpec& spec : moduleOptions.CloneList) {
                if (spec.name == "InitCIterWmma") {
                    STINKY_UNREACHABLE(
                        "ClusterBarrierSplitWaveLoop and an InitCIterWmma CloneList "
                        "cannot both be set");
                }
            }
        }

        if (moduleOptions.ClusterBarrier) {
            pm.addPass(createInsertClusterBarrierPass(
                /*streamKMulticast=*/moduleOptions.StreamKMulticast,
                /*pgrValue=*/moduleOptions.PrefetchGlobalRead,
                /*rule3SignalLeadCycles=*/
                resolvedKnobs.clusterBarrierRule3SignalLeadCycles,
                /*splitWaveLoop=*/moduleOptions.ClusterBarrierSplitWaveLoop,
                /*reduceClusterBarrierPerLoop=*/resolvedKnobs.reduceClusterBarrierPerLoop,
                /*girFramePipeline=*/moduleOptions.EnableGirFramePipeline));
        }

        // Build the CFG after the flat region splice-backs so RegionClonePass can
        // match its start BB by label. InsertVgprMsb runs after RegionClonePass so
        // the cloned BB gets its MSB computed for its actual operands (chain-head
        // src C is zeroed, so it must not inherit the loop's src C MSB).
        pm.addPass(createCFGBuilderPass());

        // TDM load wave-sync barrier insertion (kernel scope). Must run after
        // tensorcnt insertion (StinkyWaitCntInsertionPass, in the region adaptor
        // above), so the s_wait_tensorcnt structure it keys on exists, and after
        // this CFGBuilderPass, so predecessors are populated for the backward scan.
        // Before RegionClone so cloned regions carry the barrier too. Inserts a
        // workgroup barrier between an urgent and a deferrable tensor_load group.
        // Off by default.
        if (moduleOptions.TDMLoadWaveSync) {
            pm.addPass(createTDMLoadWaveSyncPass());
        }

        pm.addPass(createRegionClonePass(std::move(lateClones)));

        // Register allocation (lift to SSA, colour, report, rewrite if Apply mode).
        addRegisterAllocationPasses(pm, module);

        mpm.addPass(createMainOnlyAdaptor(std::move(pm)));
    }

    mpm.addPass(createFunctionToModuleAdaptor(createAsmMovePropagationPass()));

    // MSB is materialized for the entry function and every callable function
    // (each function owns its VGPR MSB hardware state).
    mpm.addPass(createFunctionToModuleAdaptor(createInsertVgprMsbPass()));

    // Build the CFG of every function that is still flat. CFGBuilderPass leaves a function that is
    // already split into blocks alone, so passes that add blocks must keep the edges correct.
    mpm.addPass(createFunctionToModuleAdaptor(createCFGBuilderPass()));

    // A v_nop after every tensor op, per function, once scheduling and VGPR MSB placement are
    // done. Every pass below sees it as a real instruction; SW prefetch keeps each pair together.
    mpm.addPass(createFunctionToModuleAdaptor(createInsertTensorOpVNopPass()));

    // Whole-kernel expert SCHED_MODE=2: wait-alu insertion + mode2 enable.
    if (moduleOptions.EnableESM2) {
        mpm.addPass(createFunctionToModuleAdaptor(createPrefetchBridgeSubstitutionPass()));
        mpm.addPass(createInsertWaitAluModulePass(
            gfx1250InsertWaitAluOptions(moduleOptions.EnableESM2TrackValuVsrc)));
    }

    mpm.addPass(createFunctionToModuleAdaptor(
        createInsertCoexecHazardPass(moduleOptions.WmmaDToValuMinSlots)));

    if (runScheduler) {
        mpm.addPass(createFunctionToModuleAdaptor(createInsertDelayAluPass(/*minWavesPerSimd=*/2)));
    }
    // Diagnostic only: reports WMMA in-place accumulation violations on the final WMMA order.
    constexpr bool kCheckInPlaceAccumulation = false;
    if constexpr (kCheckInPlaceAccumulation) {
        mpm.addPass(createFunctionToModuleAdaptor(createWmmaInPlaceAccumulationCheckPass()));
    }

    {
        PassManager pm = makeEntryPM(module, debugStreams);
        pm.addPass(createMemTokenConsistencyCheckPass());

        if (runScheduler) {
            pm.addPass(createLoopRegionRemarkPass());
        }
        pm.addPass(createEstimateAsmCyclesPass());
        mpm.addPass(createMainOnlyAdaptor(std::move(pm)));
    }

    // Whole-kernel reuse on final instruction order (O0 and O1+; after scheduler
    // + VGPR MSB). Per function, each in isolation (reuse never chains across a
    // call site or a function boundary).
    mpm.addPass(createFunctionToModuleAdaptor(createSetMatrixReusePass()));

    // Run after the final CFG build but before flatten/SW-prefetch: this pass
    // covers final per-function code, while SW-prefetch owns its hints' XCnt
    // waits.
    constexpr bool kEnableXcntDrainProfile = false;
    mpm.addPass(createGfx1250XnackHazardModulePass(kEnableXcntDrainProfile));

    // Flatten callees + byte-layout tail (entry only, single linear stream).
    {
        PassManager pm = makeEntryPM(module, debugStreams);
        // Re-merge callable functions into the entry at their ASM placement markers
        // so SwInstructionPrefetchRelStaticPass sees a single linear stream /
        // legacy emission order. After the multi-function passes above; no-op with
        // no callable functions.
        //
        // WARNING: temporary workaround; see FlattenCalleesPass. Remove once
        // SwInstructionPrefetchRelStaticPass handles multiple functions directly.
        pm.addPass(createFlattenCalleesPass(module.getFunctions()));
        // Hardware-entrypoint prologue: `s_mov_b64` of an SGPR pair + `v_nop` +
        // `global_prefetch_b8 v0, [pair] scope:SCOPE_SE th:TH_LOAD_RT`, which
        // ignores EXEC and so leaves the first VMEM instruction non-clause-bound.
        // v_nop is a safe first VALU instruction and covers the write-to-use delay
        // before the prefetch reads the pair.
        //
        // Without RA the pair is s[64:65], which the hardware never initializes, so
        // zeroing it is free. After SGPR compact those indexes may hold values, so
        // the pass takes the top pair inside the kernel's own range instead — also
        // free, since nothing has run at entry and no SGPR above the dispatch-filled
        // line holds a value yet.
        //
        // Runs after flatten, so the entry's first instruction really is the
        // kernel's, and before SW prefetch, so that pass lays out its bytes over the
        // final entry and its CP-boundary coverage stays gap-free.
        pm.addPass(createInsertInitialUnclausedVmemPass(moduleOptions.sgprsCompacted()));

        // SW instruction prefetch — abs and PC-rel are mutually exclusive.
        // Priority: abs (EnableSwInstructionPrefetchAbs) > PC-rel
        // (EnableSwInstructionPrefetchRelStatic).
        if (moduleOptions.EnableSwInstructionPrefetchAbs) {
            // One knob enables both abs passes, which split by kernel size:
            //   - static : entry-burst grid, emits for (32640, 65536].
            //   - dynamic: run-time-targeted (post-CP) policy. Dumps its read-only
            //     analysis for total > P(0)=32640 and emits the predicated ladder
            //     (after label_MultiGemmEnd) for total > 65536, to
            //     <outputDir>/<kernel>/sw_prefetch_abs_dynamic_pass.txt.
            //
            // Dynamic runs FIRST so that dump reflects the PRISTINE layout, before
            // the static pass's entry burst shifts offsets. Only one of the two ever
            // emits, so they neither co-mutate nor contend for baseSgpr.
            //
            // After SGPR compact the Tensile-reserved triple means nothing and each
            // burst picks its own block: an entry burst reuses one inside the
            // kernel's range, the mid-kernel ladder takes one above every register
            // named (see absPrefetchEntrySgprBase).
            pm.addPass(createSwInstructionPrefetchAbsDynamicPass(module));
            pm.addPass(createSwInstructionPrefetchAbsStaticPass(module));
        } else if (moduleOptions.EnableSwInstructionPrefetchRelStatic) {
            // PC-rel dynamic pass (CFG-gated; replaces static PC-rel when enabled).
            // pm.addPass(createSwInstructionPrefetchRelStaticPass(module));
            pm.addPass(createSwInstructionPrefetchRelDynamicPass(module));
        }

        // When StinkyTofuCostOutputDir is set, dump pass debug (per-instruction +
        // summary) to
        // <outputDir>/<kernel>/accumulate_instruction_size_pass_debug.txt (same
        // layout as Backend).
        pm.addPass(createAccumulateInstructionSizePass(module));

        // After every pass that inserts instructions, so it checks the stream the kernel ships
        // with; before RemoveInstructionPass, a debug knob that may remove required instructions
        // on purpose. A violation fails this kernel.
        pm.addPass(createHazardVerifierPass());

        // Pass the whole-kernel function list so removal applies kernel-wide
        // (entry + callable functions).
        if (auto pass = createRemoveInstructionPass(moduleOptions.RemoveInstructions,
                                                    module.getFunctions())) {
            pm.addPass(std::move(pass));
        }

        // Whole-kernel scope, after every backend pass. Plugin passes registered
        // here (e.g. the memtoken-IR structure dump) observe the final stream,
        // including TDMLoadWaveSync barriers and SW-prefetch insertion.
        //
        // Inside this block, and before `pm` is moved into the adaptor below: the upstream
        // patch placed it after the move, which is a use-after-move (the extension point's
        // passes would be added to an emptied PassManager and never run).
        PB.applyExtensionPoint(PipelineExtensionPoint::EndOfPipeline, pm, module);

        mpm.addPass(createMainOnlyAdaptor(std::move(pm)));
    }
    return true;
}

/// Build the OptimizationPipeline "fmha-minimal" pipeline (Module.hpp) into \p mpm: the
/// passes of buildGfx1250Pipeline a producer of finished code still needs, in the same
/// order and scopes. StinkyAsmModule::pipelineRefusal has ruled out every option a
/// dropped pass would honour, and a callable function and an extension-point pass.
/// InsertInitialUnclausedVmemPass is dropped too: whether the kernel starts with its
/// entry prologue is the producer's choice.
bool buildGfx1250FmhaMinimalPipeline(ModulePassManager& mpm, StinkyAsmModule& module) {
    const auto& moduleOptions = module.getModuleOptions();
    auto debugStreams = createDebugOutputStreams(moduleOptions);
    configureModuleInstrumentations(mpm, moduleOptions, "module", debugStreams, &module);
    mpm.addPass(createMainOnlyAdaptor(createVRegPlacementPass()));
    mpm.addPass(createFunctionToModuleAdaptor(createInsertVgprMsbPass()));
    return true;
}

/// The registered gfx1250 and gfx1251 builder: the pipeline OptimizationPipeline names
/// (pipelineRefusal refuses fmha-minimal on gfx1251). A module that pipeline refuses is
/// misconfigured, like an unset tile config, so it stops the build here for every
/// caller of a gfx1250 or gfx1251 module; runOptimizationPipeline of the stinkytofu Python
/// module raises the same message as ValueError before reaching this point.
bool buildSelectedGfx1250Pipeline(ModulePassManager& mpm, StinkyAsmModule& module,
                                  const PassBuilder& PB) {
    // PB is the module's own PassBuilder (Backend::runOptimization), whose callbacks
    // pipelineRefusal checks.
    if (const std::string refusal = module.pipelineRefusal(); !refusal.empty())
        report_fatal_error(refusal);
    if (*module.getModuleOptions().pipeline() ==
        StinkyAsmModule::ModuleOptions::PipelineKind::FmhaMinimal)
        return buildGfx1250FmhaMinimalPipeline(mpm, module);
    return buildGfx1250Pipeline(mpm, module, PB);
}

struct Gfx1250Registrar {
    Gfx1250Registrar() {
        BackendRegistry::setArchPipeline(
            GFX1250_ARCH, {buildSelectedGfx1250Pipeline,
                           {"loopWithPrefetch", "noLoadLoopBody", "globalWriteEpilogue"}});
    }
};
static Gfx1250Registrar s_gfx1250Registrar;

struct Gfx1251Registrar {
    Gfx1251Registrar() {
        BackendRegistry::setArchPipeline(
            GFX1251_ARCH, {buildSelectedGfx1250Pipeline,
                           {"loopWithPrefetch", "noLoadLoopBody", "globalWriteEpilogue"}});
    }
};
static Gfx1251Registrar s_gfx1251Registrar;
}  // namespace

void anchorGfx1250Backend() {}  // NOLINT(misc-use-internal-linkage)
void anchorGfx1251Backend() {}  // NOLINT(misc-use-internal-linkage)

}  // namespace stinkytofu
