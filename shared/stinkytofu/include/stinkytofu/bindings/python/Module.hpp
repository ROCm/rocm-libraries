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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/IRBase.hpp"
#include "stinkytofu/pipeline/CloneSpec.hpp"
#include "stinkytofu/pipeline/PassBuilder.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

/*
 * @brief Define the options for the ModuleOptions struct
 * @note This macro is used to define the options for the ModuleOptions struct
 * @note EnableSwInstructionPrefetchRelStatic: Tensile `SwInstructionPrefetch`
 * YAML → Gfx1250 SwInstructionPrefetchRelStaticPass (`s_prefetch_inst_pc_rel 0,
 * null, 31`; no scratch SGPR). Mutually exclusive with
 * EnableSwInstructionPrefetchAbs.
 * @note EnableSwInstructionPrefetchAbs: Tensile `SwInstructionPrefetch` YAML
 * bitmask resolving to Absolute (value 2, or Auto(-1) on gfx1250 non-Stream-K)
 * → Gfx1250 SwInstructionPrefetchAbsStaticPass /
 * SwInstructionPrefetchAbsDynamicPass
 *        (`s_prefetch_inst`; requires SwInstructionPrefetchAbsBaseSgpr >= 0).
 *        Mutually exclusive with EnableSwInstructionPrefetchRelStatic.
 * @note SwInstructionPrefetchAbsBaseSgpr: low index of the reserved 3-SGPR
 * abs-prefetch base (even-aligned pair s[base:base+1] + scratch s[base+2]),
 * auto-allocated in Tensile `_initKernel`. -1 = not reserved / pass no-ops
 * (also -1 for Stream-K). After SGPR compact this reservation no longer
 * describes the kernel, so the passes ignore the index and pick their own
 * block: one emitted at kernel entry reuses registers from inside the kernel's
 * range, one emitted mid-kernel takes registers above every index the kernel
 * names.
 * @note RegisterAllocation: the mode of Tensile `StinkyTofuRegisterAllocation`,
 * 0 off, 1 shadow, 2 apply, 3 force. RegisterAllocationConfig is the rest of
 * that parameter, in its canonical spelling (RegisterAllocationConfig.hpp);
 * empty means every default at this mode.
 * @note RegisterAllocationDump: Tensile `StinkyTofuRegisterAllocationDump`.
 * Writes what allocation saw and did -- the IR before the lift, the SSA form,
 * its live ranges, and each attempt's placement table -- to
 * <outputDir>/<kernel>/ra/, or ./<kernel>/ra/ without an output directory.
 * @note TimePasses: print a per-pass wall-time report to stderr after the
 * pipeline runs (Tensile `StinkyTofuTimePasses`, stinkytofu-opt
 * `--time-passes`).
 * @note VgprMsbUnusedSlotsDontCare: treat the VGPR bank slots an instruction
 * does not use as don't-care, so an s_set_vgpr_msb is needed only when a slot
 * it uses holds another bank, and a setter nothing has read since takes the
 * banks a later instruction needs (AsmCapsConfig::vgprMsbUnusedSlotsDontCare).
 * On by default. Turn it off, so every instruction is given its whole word,
 * from TensileLite through `StinkyTofuModuleOptions` or `StinkyTofuParameters`,
 * or with stinkytofu-opt `--no-vgpr-msb-unused-slots-dont-care`.
 *
 * @note OptimizationPipeline: the gfx1250 pipeline Backend runs
 * (ModuleOptions::pipeline; stinkytofu-opt `--optimization-pipeline=<name>`).
 *   "" (default):   the full pipeline.
 *   "fmha-minimal": two passes for a producer that hands over finished code, as
 *          the FMHA kernels of rocisa-attn: VRegPlacementPass and
 *          InsertVgprMsbPass, nothing else. StinkyRemoveNopPass (which removes
 *          only v_nop at OptLevel 0 unless EnableWaitCntInsertion is set),
 *          AsmMovePropagationPass and SetMatrixReusePass do not run, so the
 *          producer's v_nop, moves and matrix-reuse hints stay as written.
 *          The producer owns every hazard the
 *          full pipeline would fix; InsertCoexecHazardPass does not run, so no
 *          v_nop is added between a WMMA and a VALU reading its result.
 *          InsertTensorOpVNopPass does not run, so the v_nop after a tensor op
 *          is the producer's.
 *          InsertInitialUnclausedVmemPass does not run, so StinkyTofu adds no
 *          entry prologue (s_mov_b64 s[64:65], 0; v_nop; global_prefetch_b8
 *          through s[64:65]) and the Python getRequiredSgprCount
 *          (requiredSgprCount in C++) counts s[64:65] only when the producer's
 *          code uses it: whether the kernel starts with such a prologue is the
 *          producer's choice. No CFGBuilderPass runs, so InsertVgprMsbPass
 *          works on whatever blocks the producer built (possibly one) and
 *          builds none itself: an s_set_vgpr_msb next to a branch can stand
 *          elsewhere and carry another word than under the full pipeline.
 *          AccumulateInstructionSizePass does not run, so
 *          getTotalInstructionBytes() stays -1 and no
 *          accumulate_instruction_size_pass_debug.txt is written to the output
 *          directory. A module that would need a pass this pipeline drops is
 *          refused, with every reason in one message
 *          (StinkyAsmModule::pipelineRefusal): OptLevel other than 0,
 *          EnableESM2, RegisterAllocation other than 0, EnableWaitCntInsertion,
 *          RegisterAllocationConfig, CloneList, ClusterBarrier,
 *          TDMLoadWaveSync, SW instruction prefetch, RemoveInstructions,
 *          RequiresXCntForVolatileVMEM, EnableXnackReplay or
 *          RequiresVNopAfterTensorOp, WmmaDToValuMinSlots above 0, VerifyEach,
 *          a callable function, a pass registered at an extension point, or an
 *          architecture other than gfx1250. A new option that a dropped pass
 *          would honour (one that adds a pass, or changes what a dropped pass
 *          emits, as WmmaDToValuMinSlots does) has to be refused in
 *          pipelineRefusal too.
 * Any other value is an error, and a refused module is one too.
 * runOptimizationPipeline of the stinkytofu Python module raises ValueError
 * for both, and the builder of the gfx1250 and gfx1251 pipelines stops any
 * other caller, the rocisa converter's Python binding included, with a fatal
 * error.
 * Backend has no pipeline for any other architecture and runs nothing there,
 * so a C++ caller on one gets no check.
 */
#define MODULE_OPTIONS_LIST(X)                    \
    X(DebugLevel, int)                            \
    X(OptLevel, int)                              \
    X(TileA0, int)                                \
    X(TileB0, int)                                \
    X(TileM0, int)                                \
    X(NumGRA, uint32_t)                           \
    X(NumGRB, uint32_t)                           \
    X(NumGRM, uint32_t)                           \
    X(wavefrontSize, int)                         \
    X(SubGroup0, int)                             \
    X(SubGroup1, int)                             \
    X(WaveGroup0, int)                            \
    X(WaveGroup1, int)                            \
    X(LocalSplitU, int)                           \
    X(VectorWidthA, int)                          \
    X(VectorWidthB, int)                          \
    X(GlobalReadVectorWidthA, int)                \
    X(GlobalReadVectorWidthB, int)                \
    X(DirectToLdsA, bool)                         \
    X(DirectToLdsB, bool)                         \
    X(UseSgprForGRO, int)                         \
    X(PrintBeforePass, std::string)               \
    X(PrintAfterPass, std::string)                \
    X(DebugPass, std::string)                     \
    X(PassOrderSnapshotJson, std::string)         \
    X(VerifyEach, bool)                           \
    X(TimePasses, bool)                           \
    X(EnableRemarks, bool)                        \
    X(EnableWaitCntInsertion, bool)               \
    X(DisableWaitCntRemoval, bool)                \
    X(DisableTensorcntInsertion, bool)            \
    X(EnableLoopCarriedTokenDeps, bool)           \
    X(EnableGirFramePipeline, bool)               \
    X(EnableGirFrameWaitCntInsertion, bool)       \
    X(EnableESM2, bool)                           \
    X(EnableESM2TrackValuVsrc, bool)              \
    X(VgprMsbMode, int)                           \
    X(RequiresXCntForVolatileVMEM, bool)          \
    X(EnableXnackReplay, bool)                    \
    X(RequiresVNopAfterTensorOp, bool)            \
    X(EnableSwInstructionPrefetchRelStatic, bool) \
    X(EnableSwInstructionPrefetchAbs, bool)       \
    X(SwInstructionPrefetchAbsBaseSgpr, int)      \
    X(ClusterBarrier, bool)                       \
    X(ClusterBarrierSplitWaveLoop, bool)          \
    X(StreamKMulticast, bool)                     \
    X(TDMLoadWaveSync, bool)                      \
    X(PrefetchGlobalRead, int)                    \
    X(PrefetchLocalRead, int)                     \
    X(UnrollLoopCopies, int)                      \
    X(RegisterAllocation, int)                    \
    X(RegisterAllocationConfig, std::string)      \
    X(RegisterAllocationDump, bool)               \
    X(RemoveInstructions, std::string)            \
    X(OptimizationPipeline, std::string)          \
    X(CloneList, std::vector<CloneSpec>)          \
    X(DsReadQueueDepth, int)                      \
    X(DsReadDrainLatency, int)                    \
    X(WmmaRefillMode, int)                        \
    X(WmmaBatchSize, int)                         \
    X(WmmaRefillToCycles, int)                    \
    X(GlobalReadQueueDepth, int)                  \
    X(GlobalReadDrainLatency, int)                \
    X(DsReadOrder, int)                           \
    X(ArchName, std::string)                      \
    X(HasMFMA, int)                               \
    X(HasWMMA_V1, int)                            \
    X(HasWMMA_V3, int)                            \
    X(HasWMMA_f8f6f4, int)                        \
    X(LowerViaLogicalIR, bool)                    \
    X(MxScaleInterleavePlan, std::string)

// Scheduling knobs below default to -1 (= unset), except LockDsReadOrder, EvenSpreadFillers,
// WaitAluHoldStrictCount, PrefetchLeadWmmas, PrefetchLeadCycles and PrefetchLeadMinStageWmmas,
// which have fixed defaults and
// are not resolved by the heuristics. Gfx1250Backend resolves unset
// knobs via SchedulingKnobHeuristics before DAG scheduling / cluster-barrier insertion (user value
// wins; degenerate main-loop IR falls back to the static default). See
// SchedulingKnobHeuristics.hpp.
// ReduceClusterBarrierPerLoop: <0 unset, 0 = a Rule 3 handshake on every loop
// trigger, >0 = one handshake per enclosing loop. propose() currently leaves it off.
// VgprMsbUnusedSlotsDontCare is not a scheduling knob; it is listed here for its
// default, which is on.
#define MODULE_OPTIONS_WITH_DEFAULTS_LIST(X)                                                       \
    X(LockDsReadOrder, bool, true)                                                                 \
    X(EvenSpreadFillers, bool, true)                                                               \
    X(DsLoadForRegionValuFirst, int, -1)  /* <0 unset; 0 off; >0 next-stage ds_loads for VALU */   \
    X(WmmaParentValuLeadWindows, int, 2)  /* VALU feeding a WMMA: earliest window before it */     \
    X(WmmaParentValuFirst, bool, false)   /* VALU feeding a WMMA outranks ds_loads and fillers */  \
    X(WmmaHiPrecPhaseHoistXors, int, -1)  /* <0 unset; 0 off; >0 coin 1 XORs moved up per block */ \
    X(WaitAluHoldStrictCount, int, 2)     /* hold s_wait_alu count <= N to next barrier wait */    \
    X(WarGateWmmas, int, -1)              /* WMMA src -> ds_load overwrite gap; -1 = derived */    \
    X(PrefetchLeadWmmas, int, 25)         /* 0 = prefetch issues when ready */                     \
    X(PrefetchLeadCycles, int, 0)         /* > 0: lead in cycles, replaces PrefetchLeadWmmas */    \
    X(PrefetchLeadMinStageWmmas, int, 64) /* shorter stages run with no lead */                    \
    X(WmmaDToValuMinSlots, int, 0)        /* > 0: slots from a WMMA to a VALU on its D */          \
    X(DsSpread, int, -1)                  /* <0 unset; 0 off; >0 even ds_load spread over WMMAs */ \
    X(DsBatchWmmas, int, 4)               /* WMMAs per ds_load pacing batch */                     \
    X(DsCatchUpMode, int, 0)              /* 0 Manual, 1 Auto */                                   \
    X(DsCatchUpPace, int, 2)              /* extra ds_loads per batch when behind the even line */ \
    X(WmmaQueueCoverCycles, int, -1)      /* queued WMMA cover kept; < 0 = automatic, 0 = off */   \
    X(DsReadCyclesPerLoad, int, 6)        /* LDS return rate (cycles per ds_load); 0 = off */      \
    X(ClusterBarrierRule3SignalLeadCycles, int, -1)                                                \
    X(ReduceClusterBarrierPerLoop, int, -1)                                                        \
    X(TensorLoadWmmaSpace, int, -1) /* <0 unset; 0 = off; >0 = WMMA windows of exclusive space */  \
    X(TensorLoadDsLoadGapCycles, int, -1) /* <0 unset; 0 = off; >0 = extra gap cycles */           \
    X(SwInstructionPrefetchEntryWindowBytes, int, 0)                                               \
    X(VgprMsbUnusedSlotsDontCare, bool, true)                                                      \
    /* Enable SGPR dedup in logical lowering. Direct conversion uses rocISA's pass. */             \
    X(RemoveDupAssign, bool, true)

namespace stinkytofu {
/// Module option `DsCatchUpMode`: 0 / Manual, 1 / Auto. A yaml string and `--ds-catch-up-mode`
/// share this parser.
inline std::optional<int> parseDsCatchUpModeToken(std::string_view token) {
    if (token == "Manual" || token == "manual" || token == "0") return 0;
    if (token == "Auto" || token == "auto" || token == "1") return 1;
    return std::nullopt;
}

/**
 * @brief Assembly IR Module container
 *
 * StinkyAsmModule holds low-level, architecture-specific assembly instructions
 * (stinkytofu::IRBase*) that can be emitted as assembly text.
 *
 * This class provides a container for assembly instructions generated by
 * lowering passes or directly created through the StinkyTofu IR builders.
 *
 * Note: This class is planned for deprecation in favor of using
 * Function/BasicBlock directly, but is currently needed for compatibility with
 * existing Python bindings and rocisa conversion utilities.
 *
 * Architecture:
 *   LogicalModule (high-level IR) -> Lowering Passes -> StinkyAsmModule
 * (assembly IR)
 *
 * Example usage:
 * @code
 *   auto module = std::make_shared<StinkyAsmModule>("myKernel");
 *
 *   // Add assembly instructions
 *   std::vector<IRBase*> insts = {...};
 *   module->add(insts);
 *
 *   // Generate assembly string
 *   std::string asm = module->emitAssembly();
 * @endcode
 */
class STINKYTOFU_EXPORT StinkyAsmModule {
   public:
    /**
     * @brief Options for the StinkyAsmModule
     * @note This struct is used to store the information for the StinkyAsmModule
     */
    struct ModuleOptions {
#define GEN_MEMBER_OPTION(name, type) type name{};
        MODULE_OPTIONS_LIST(GEN_MEMBER_OPTION)
#undef GEN_MEMBER_OPTION
#define GEN_MEMBER_OPTION_WITH_DEFAULT(name, type, value) type name = value;
        MODULE_OPTIONS_WITH_DEFAULTS_LIST(GEN_MEMBER_OPTION_WITH_DEFAULT)
#undef GEN_MEMBER_OPTION_WITH_DEFAULT

        /// True when register allocation renumbers the kernel's SGPRs: the
        /// mode applies and the configuration allocates scalars. A pass after
        /// allocation that found SGPRs by the producer's numbering asks this.
        bool sgprsCompacted() const;

        /// Waves in the workgroup, the value GemmTileConfig::NumWaves takes:
        /// WaveGroup0 * WaveGroup1 * LocalSplitU. Each LocalSplitU slice is its
        /// own set of MIWaveGroup waves, and they all share the LDS. A LocalSplitU
        /// that is unset (0) counts as 1. The result is 0 when the wave group is
        /// unset; it is passed through as 0, not defaulted to 1 (see Backend.cpp).
        uint32_t numWaves() const;

        /// The pipelines OptimizationPipeline names.
        enum class PipelineKind { Full, FmhaMinimal };

        /// OptimizationPipeline parsed by the rule in its note above; "" is Full.
        /// The error names the unknown value.
        /// Exported by itself: on Windows the export of StinkyAsmModule does not cover the members
        /// of this nested struct, and stinkytofu-opt, which links the shared library, calls it.
        STINKYTOFU_EXPORT Expected<PipelineKind> pipeline() const;
    };

    /**
     * @brief Construct a new StinkyAsmModule
     * @param name Module/kernel name
     * @param arch Target GPU architecture [major, minor, stepping]
     * @param moduleOptions Module options
     */
    StinkyAsmModule(const std::string& name, const std::array<int, 3>& arch,
                    const ModuleOptions& moduleOptions);

    /**
     * @brief Destructor - cleans up owned instructions
     */
    ~StinkyAsmModule();

    // Disable copy (we manage instruction ownership)
    StinkyAsmModule(const StinkyAsmModule&) = delete;
    StinkyAsmModule& operator=(const StinkyAsmModule&) = delete;

    // Enable move
    StinkyAsmModule(StinkyAsmModule&&) noexcept;
    StinkyAsmModule& operator=(StinkyAsmModule&&) noexcept;

    /**
     * @brief Get the module name
     * @return Module name string
     */
    std::string getName() const;

    /**
     * @brief Set the name used for output files (e.g.
     * aggregated_instruction_cost.txt). When set, Backend writes
     * <outputName>_aggregated_instruction_cost.txt so it matches the full kernel
     * name (e.g. .o basename). When empty, getName() is used.
     * @param name Full kernel name for output file basename
     */
    void setOutputName(const std::string& name);

    /**
     * @brief Get the output file basename (cost file, etc.). Empty means use
     * getName().
     * @return Output name string, or empty to use module name
     */
    std::string getOutputName() const;

    /**
     * @brief Set the directory for output files (e.g. cost file).
     * When set, Backend writes to
     * <outputDir>/<kernel_full_name>/aggregated_instruction_cost.txt (e.g.
     * comparison_output/1024_vgpr_gfx1250/<full_name>/). When empty, files go to
     * cwd.
     * @param dir Path such as "comparison_output/1024_vgpr_gfx1250"
     */
    void setOutputDir(const std::string& dir);

    /**
     * @brief Get the output directory. Empty means use current working directory.
     */
    std::string getOutputDir() const;

    /**
     * @brief Get the target architecture
     * @return Architecture array [major, minor, stepping]
     */
    std::array<int, 3> getArch() const;

    /**
     * @brief Emit assembly code for all instructions
     * @return Assembly code as string
     */
    std::string emitAssembly() const;

    /**
     * @brief Run optimization pipeline on the module
     */
    void runOptimizationPipeline();

    /**
     * @brief Why the pipeline OptimizationPipeline names may not run on this module
     * @return "" when it may; otherwise one message with every reason (the note on
     * OptimizationPipeline lists them). The default pipeline is never refused; an
     * unknown value returns its parse error.
     */
    std::string pipelineRefusal() const;

    /**
     * @brief Read uint64 metadata from the underlying Function by key.
     * @param key Metadata key
     * @return Metadata value if key exists
     */
    std::optional<uint64_t> getMetaDataU64(const std::string& key) const;

    /**
     * @brief Write uint64 metadata on the underlying Function.
     *
     * Occupancy-aware passes (InsertDelayAluPass) read
     * kSigTotalVgprsMetaKey from here. toStinkyTofuModule stamps it; the
     * logical-IR binding stamps the same key through this setter.
     * @param key Metadata key
     * @param value Metadata value
     */
    void setMetaDataU64(const std::string& key, uint64_t value);

    /**
     * @brief Get the underlying Function
     *
     * This provides access to the internal Function representation.
     * The Function is owned by the StinkyAsmModule.
     *
     * @return Reference to the Function
     */
    Function& getFunction();

    const Function& getFunction() const;

    /**
     * @brief Create a named callable Function.
     *
     * Function names must be unique within the module. The returned Function has
     * an entry BasicBlock already created.
     */
    Function& createFunction(std::string_view name, bool isCallable = true);

    /**
     * @brief Look up a Function by name. Empty name returns the entry Function.
     */
    Function* getFunction(std::string_view name);
    const Function* getFunction(std::string_view name) const;

    /**
     * @brief Return all Functions in emission order: entry first, then callable
     * functions.
     */
    std::vector<Function*> getFunctions();
    std::vector<const Function*> getFunctions() const;

    /**
     * @brief Number of Functions (entry + callable functions).
     */
    size_t numFunctions() const;

    /**
     * @brief Add a group name to the module
     * @param name Group name
     */
    void addGroup(const std::string& name);

    /**
     * @brief Check if the module has the given group name
     * @param name Group name
     * @return True if the module has the given group name, false otherwise
     */
    bool hasGroup(const std::string& name) const;

    /**
     * @brief Find the range of instructions in the given group
     * @param groupName Group name
     * @return Optional range of instructions (begin, end) for the given group
     */
    std::optional<std::pair<IntrusiveListIterator<IRBase>, IntrusiveListIterator<IRBase>>>
    findGroupRange(const std::string& groupName) const;

    /**
     * @brief Clear every group whose boundary instruction lives in \p blocks
     *
     * Bounds are raw nodes, so this must run before the delete, not after:
     * reading a freed node to ask whether it is still listed is undefined. A
     * group that loses a boundary is cleared, so findGroupRange() reports
     * nothing rather than a dead range.
     *
     * @param blocks Blocks the caller is about to delete
     * @return Names of the groups cleared, sorted, for the caller to report
     */
    std::vector<std::string> invalidateGroupsInBlocks(const std::vector<BasicBlock*>& blocks);

    /**
     * @brief Update the group ranges
     * @param groups Group names if exists to update
     * @param instsCountBefore Number of instructions before updating
     */
    void updateInstructionGroups(const std::vector<const std::string*>& groups,
                                 size_t instsCountBefore);

    /**
     * @brief Set the stored range for a group
     * @param groupName Group name
     * @param first First instruction in the range
     * @param last Last instruction in the range
     */
    void setGroupRange(const std::string& groupName, IntrusiveListIterator<IRBase> first,
                       IntrusiveListIterator<IRBase> last);

    /**
     * @brief Move a group endpoint off a node that is about to be deleted.
     *
     * ScopeAdaptor erases TEXTBLOCK comments while extracting a region. Another
     * group's stored first/last may be that comment (an epilogue anchor can sit
     * inside an earlier noLoadLoopBody span). Point the endpoint at a neighbor
     * that stays alive: \p ifFirst when this node is the group's first, \p ifLast
     * when it is the group's last. A null replacement leaves that side unchanged.
     */
    void retargetGroupEndpoint(IRBase* from, IRBase* ifFirst, IRBase* ifLast);

    /**
     * @brief Is \p node stored as some group's first or last?
     *
     * An endpoint must outlive every pass that runs over the range it bounds, so a
     * region extractor keeps it rather than retargeting onto a neighbor the inner
     * pipeline is free to erase or reorder.
     */
    bool isGroupEndpoint(const IRBase* node) const;

   private:
    /// (Re)bind the Function erase observer that keeps group endpoints off freed nodes.
    void installEraseObserver();

   public:
    /**
     * @brief Get the ModuleOptions
     * @return ModuleOptions
     */
    const ModuleOptions& getModuleOptions() const;

    /**
     * @brief Set the ModuleOptions
     * @param moduleOptions ModuleOptions
     */
    void setModuleOptions(const ModuleOptions& moduleOptions);

    /**
     * @brief Set total instruction size in bytes (encoding size) for the module.
     * Used to emit .amdhsa_inst_pref_size (totalBytes/128). Typically set by the
     * backend after running the optimization pipeline.
     */
    void setTotalInstructionBytes(int64_t totalBytes);

    /**
     * @brief Get total instruction size in bytes, or -1 if not set.
     */
    int64_t getTotalInstructionBytes() const;

    // ---- Plugin data (opaque key-value store for pass plugins) ----

    void setPluginDataI64(const std::string& key, int64_t value);
    int64_t getPluginDataI64(const std::string& key, int64_t defaultVal = 0) const;

    /// The GIR frame contract as the object Python already built -- no text, so no pair of
    /// hand-written parsers to keep in step.
    void setGirFrameContract(std::shared_ptr<const GirFrameContract> contract);
    std::shared_ptr<const GirFrameContract> getGirFrameContract() const;

    void setPluginDataStr(const std::string& key, const std::string& value);
    std::string getPluginDataStr(const std::string& key, const std::string& defaultVal = "") const;

    // ---- Pass plugin support ----

    PassBuilder& getPassBuilder();
    const PassBuilder& getPassBuilder() const;

   private:
    struct Impl;
    std::unique_ptr<Impl> pImpl;
    ModuleOptions moduleOptions;
};

}  // namespace stinkytofu
