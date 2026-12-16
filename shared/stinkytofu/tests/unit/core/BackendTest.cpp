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
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/ModulePassManager.hpp"
#include "stinkytofu/core/Types.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/pipeline/Backend.hpp"
#include "stinkytofu/pipeline/BackendRegistry.hpp"
#include "stinkytofu/pipeline/PassBuilder.hpp"
#include "stinkytofu/support/Casting.hpp"

using namespace stinkytofu;

namespace {

constexpr std::array<int, 3> kArch{12, 5, 0};

// Dummy but VALID tile options. The backend entry rejects a zeroed tile config
// (see configurePassManager), so a test that only cares about something else
// still has to look like a configured kernel. The values are arbitrary; only
// "not zero" is load-bearing.
std::unique_ptr<StinkyAsmModule> makeModule(const std::array<int, 3>& arch = kArch) {
    StinkyAsmModule::ModuleOptions opts{};
    opts.OptLevel = 0;
    opts.TileA0 = 128;
    opts.TileB0 = 128;
    opts.TileM0 = 32;
    opts.WaveGroup0 = 2;
    opts.WaveGroup1 = 2;
    return std::make_unique<StinkyAsmModule>("test", arch, opts);
}

// A module whose tile options were never filled in, i.e. what a caller that
// forgot to configure the backend actually produces.
std::unique_ptr<StinkyAsmModule> makeUnconfiguredModule(int optLevel = 3) {
    StinkyAsmModule::ModuleOptions opts{};
    opts.OptLevel = optLevel;
    return std::make_unique<StinkyAsmModule>("test", kArch, opts);
}

StinkyAsmModule::ModuleOptions keepAuthoredOptions(const std::string& list) {
    StinkyAsmModule::ModuleOptions opts{};
    opts.KeepAuthored = list;
    return opts;
}

}  // namespace

TEST(BackendTest, GetArchMatchesModuleArch) {
    auto module = makeModule();
    Backend backend(*module);
    EXPECT_EQ(backend.getArch(), kArch);
}

TEST(BackendTest, GetArchDifferentStepping) {
    std::array<int, 3> arch{9, 0, 10};
    auto module = makeModule(arch);
    Backend backend(*module);
    EXPECT_EQ(backend.getArch(), arch);
}

// runOptimization with no registered pipeline builder returns true (no-op success).
TEST(BackendTest, RunOptimizationWithNoPipelineSucceeds) {
    // Use an arch that has no registered PipelineBuilder so the early-exit
    // branch (BackendRegistry returns nullptr) is exercised.
    std::array<int, 3> arch{0, 0, 0};
    auto module = makeModule(arch);
    Backend backend(*module);
    EXPECT_TRUE(backend.runOptimization());
}

// ---------------------------------------------------------------------------
// Tile-config validation at the backend entry.
//
// A kernel reaching the GEMM backend without a tile configuration is
// misconfigured: 0 is not a valid tile size, and 0 waves is not an occupancy
// anything runs at. Both used to sail through and leave every downstream pass
// scheduling for a kernel shape that does not exist, so both now abort.
//
// The check is scoped to OptLevel > 0, which is where the config is actually
// read (Gfx1250Backend gates the scheduler on `optLevel != O0`). These tests
// therefore run at O3; the O0 exemption has its own test below.
// ---------------------------------------------------------------------------

TEST(BackendTileConfigDeathTest, UnsetTileSizeAborts) {
    EXPECT_DEATH(
        {
            auto module = makeUnconfiguredModule();
            Backend backend(*module);
            backend.runOptimization();
        },
        "TileA0 is 0");
}

TEST(BackendTileConfigDeathTest, UnsetSecondTileDimensionAborts) {
    // A config carrying TileA0 but nothing else must not slip through: it would
    // schedule for a zero-width tile, which is the silent default the check
    // exists to stop.
    EXPECT_DEATH(
        {
            StinkyAsmModule::ModuleOptions opts{};
            opts.OptLevel = 3;
            opts.TileA0 = 128;  // set
            opts.WaveGroup0 = 2;
            opts.WaveGroup1 = 2;
            StinkyAsmModule module("test", kArch, opts);
            Backend backend(module);
            backend.runOptimization();
        },
        "TileB0 is 0");
}

TEST(BackendTileConfigDeathTest, UnsetThirdTileDimensionAborts) {
    EXPECT_DEATH(
        {
            StinkyAsmModule::ModuleOptions opts{};
            opts.OptLevel = 3;
            opts.TileA0 = 128;
            opts.TileB0 = 128;
            opts.WaveGroup0 = 2;
            opts.WaveGroup1 = 2;
            StinkyAsmModule module("test", kArch, opts);
            Backend backend(module);
            backend.runOptimization();
        },
        "TileM0 is 0");
}

// NumWaves is deliberately neither gated nor defaulted. TensileLite's
// production kernel generation does not set WaveGroup0/1, so the product is 0
// for every real hipblaslt kernel even though its tile dimensions are all set
// -- aborting on it took down the whole library build (KernelWriter.kernelBody,
// Math CI precheckin). Substituting 1 instead is not a safe "fix" either:
// StinkyWaitCntInsertionPass drains the tensor counter on `numWaves == 1`, so
// it would start emitting s_wait_tensorcnt across all of hipblaslt. The 0 is
// passed through unchanged, which is what develop does.
//
// This asserts only that the entry does not abort -- the resolved NumWaves is
// not observable from here, since runOptimization builds its own pass manager.
// The pass-through itself is pinned by HWModelDsIssue and the waitcnt tests.
TEST(BackendTest, UnsetWaveGroupsDoNotAbort) {
    StinkyAsmModule::ModuleOptions opts{};
    opts.OptLevel = 3;
    opts.TileA0 = 128;
    opts.TileB0 = 128;
    opts.TileM0 = 32;
    // WaveGroup0/1 left at 0, exactly as production TensileLite leaves them.
    StinkyAsmModule module("test", kArch, opts);
    Backend backend(module);
    EXPECT_TRUE(backend.runOptimization());
}

TEST(BackendTest, UnconfiguredModuleIsAllowedAtO0) {
    auto module = makeUnconfiguredModule(/*optLevel=*/0);
    Backend backend(*module);
    EXPECT_TRUE(backend.runOptimization());
}

TEST(BackendTest, ConfiguredModuleRunsOptimization) {
    auto module = makeModule();
    Backend backend(*module);
    EXPECT_TRUE(backend.runOptimization());
}

namespace {

/// The s_set_vgpr_msb the pipeline leaves before `v_mov v257, v258` and
/// `v_fma v259, v260, v261, v262`, every operand in bank 1. Given whole words
/// the two need a setter each; with the slots v_mov does not use don't-care,
/// its setter takes v_fma's banks too.
size_t settersAfterPipeline(const StinkyAsmModule::ModuleOptions& opts) {
    StinkyAsmModule module("test", kArch, opts);
    Function& func = module.getFunction();
    AsmIRBuilder builder(*func.getEntryBlock(), GfxArchID::Gfx1250);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, GfxArchID::Gfx1250));
    mov->addDestReg(StinkyRegister("v", 257, 1));
    mov->addSrcReg(StinkyRegister("v", 258, 1));
    StinkyInstruction* fma = builder.create(getMCIDByUOp(GFX::v_fma_f32, GfxArchID::Gfx1250));
    fma->addDestReg(StinkyRegister("v", 259, 1));
    for (int src = 260; src <= 262; ++src) fma->addSrcReg(StinkyRegister("v", src, 1));

    Backend backend(module);
    EXPECT_TRUE(backend.runOptimization());
    size_t setters = 0;
    for (const BasicBlock& bb : func) {
        for (const IRBase& ir : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst != nullptr && inst->getUnifiedOpcode() == GFX::s_set_vgpr_msb) ++setters;
        }
    }
    return setters;
}

}  // namespace

TEST(BackendTest, UnusedBankSlotsAreDontCareByDefault) {
    // The capabilities a caller builds without module options agree with them.
    EXPECT_EQ(AsmCapsConfig{}.vgprMsbUnusedSlotsDontCare,
              StinkyAsmModule::ModuleOptions{}.VgprMsbUnusedSlotsDontCare);

    StinkyAsmModule::ModuleOptions opts{};
    opts.OptLevel = 0;
    // Pinned, so the host's comgr does not decide whether there are setters.
    opts.VgprMsbMode = static_cast<int>(VgprMsbMode::Msb8);
    EXPECT_TRUE(opts.VgprMsbUnusedSlotsDontCare);
    EXPECT_EQ(settersAfterPipeline(opts), 1u);

    opts.VgprMsbUnusedSlotsDontCare = false;
    EXPECT_EQ(settersAfterPipeline(opts), 2u);
}

// ---------------------------------------------------------------------------
// KeepAuthored (Module.hpp): the parts of the producer's code the gfx1250
// pipeline leaves as written. AsmBuilder and stinkytofu-opt report a bad token
// before the pipeline is built. The pipeline itself stops on one, for example
// on a token set through lower_logical_module's options.
// ---------------------------------------------------------------------------

TEST(KeepAuthoredTest, EmptyListKeepsNothing) {
    for (const char* list : {"", " ", ",", " ,\t,"}) {
        const auto parts = keepAuthoredOptions(list).keepAuthored();
        ASSERT_TRUE(parts.hasValue()) << "'" << list << "': " << parts.getError();
        EXPECT_FALSE(parts->nop || parts->mov || parts->reuse) << "'" << list << "'";
    }
}

TEST(KeepAuthoredTest, ParsesTokensIgnoringSpacesAndRepeats) {
    const auto some = keepAuthoredOptions(" nop ,\treuse,").keepAuthored();
    ASSERT_TRUE(some.hasValue()) << some.getError();
    EXPECT_TRUE(some->nop);
    EXPECT_FALSE(some->mov);
    EXPECT_TRUE(some->reuse);

    const auto all = keepAuthoredOptions("mov,nop,reuse,mov").keepAuthored();
    ASSERT_TRUE(all.hasValue()) << all.getError();
    EXPECT_TRUE(all->nop && all->mov && all->reuse);
}

TEST(KeepAuthoredTest, RejectsUnknownTokens) {
    // Matched exactly: another case or a misspelling is an error rather than a no-op.
    for (const char* token : {"NOP", "Mov", "nops", "nop mov"}) {
        const auto parts = keepAuthoredOptions(std::string("reuse,") + token).keepAuthored();
        ASSERT_TRUE(parts.hasError()) << token;
        EXPECT_EQ(parts.getError(), std::string("KeepAuthored: unknown token '") + token +
                                        "' (known tokens: nop, mov, reuse)");
    }
}

TEST(KeepAuthoredDeathTest, UnknownTokenStopsThePipeline) {
    EXPECT_DEATH(
        {
            auto module = makeModule();
            StinkyAsmModule::ModuleOptions opts = module->getModuleOptions();
            opts.KeepAuthored = "nop,MOV";
            module->setModuleOptions(opts);
            Backend backend(*module);
            backend.runOptimization();
        },
        "KeepAuthored: unknown token 'MOV'");
}

TEST(BackendTest, KeepAuthoredModuleRunsOptimization) {
    auto module = makeModule();
    StinkyAsmModule::ModuleOptions opts = module->getModuleOptions();
    opts.KeepAuthored = "nop,mov,reuse";
    module->setModuleOptions(opts);
    Backend backend(*module);
    EXPECT_TRUE(backend.runOptimization());
}

// ---------------------------------------------------------------------------
// OptimizationPipeline (Module.hpp): "" builds the full gfx1250 pipeline,
// "fmha-minimal" two of its passes. A module that would need a pass
// fmha-minimal drops is refused with every reason in one message
// (StinkyAsmModule::pipelineRefusal), and the backend stops on it.
// ---------------------------------------------------------------------------

namespace {

/// Exposes the module passes a pipeline builder added; nothing is run.
class PassListMPM : public ModulePassManager {
   public:
    std::vector<std::string> passNames() const {
        std::vector<std::string> names;
        for (const auto& pass : passes) names.emplace_back(pass->getName());
        return names;
    }
};

std::vector<std::string> builtPassNames(StinkyAsmModule& module) {
    const auto* pipeline = BackendRegistry::getArchPipeline(kArch);
    if (pipeline == nullptr || !pipeline->builder) return {"no gfx1250 pipeline registered"};
    PassListMPM mpm;
    EXPECT_TRUE(pipeline->builder(mpm, module, module.getPassBuilder()));
    return mpm.passNames();
}

/// The options fmha-minimal takes: OptLevel 0 and every authored part kept.
StinkyAsmModule::ModuleOptions minimalOptions(const std::string& pipeline = "fmha-minimal") {
    StinkyAsmModule::ModuleOptions opts{};
    opts.OptLevel = 0;
    opts.KeepAuthored = "nop,mov,reuse";
    opts.OptimizationPipeline = pipeline;
    return opts;
}

std::string refusedFor(const std::string& reasons, bool onGfx1250 = true) {
    return "OptimizationPipeline 'fmha-minimal' refused: " + reasons +
           (onGfx1250 ? ". Unset OptimizationPipeline to run the full gfx1250 pipeline." : ".");
}

void addCallableFunction(StinkyAsmModule& module) {
    module.createFunction("callee");
}

void addExtensionCallback(StinkyAsmModule& module) {
    module.getPassBuilder().registerAtExtensionPoint(PipelineExtensionPoint::EndOfPipeline,
                                                     [](PassManager&, StinkyAsmModule&) {});
}

/// One refusal rule of the note on OptimizationPipeline: what to change in a
/// module fmha-minimal takes, and the reason the refusal then gives.
struct RefusalCase {
    const char* name;
    std::string reason;
    std::function<void(StinkyAsmModule::ModuleOptions&)> setOptions =
        [](StinkyAsmModule::ModuleOptions&) {};
    std::function<void(StinkyAsmModule&)> setModule = [](StinkyAsmModule&) {};
    std::array<int, 3> arch = kArch;
};

std::vector<RefusalCase> refusalCases() {
    using Options = StinkyAsmModule::ModuleOptions;
    return {
        {.name = "OptLevel",
         .reason = "OptLevel is 1, must be 0",
         .setOptions = [](Options& o) { o.OptLevel = 1; }},
        {.name = "EnableESM2",
         .reason = "EnableESM2 is set",
         .setOptions = [](Options& o) { o.EnableESM2 = true; }},
        {.name = "RegisterAllocation",
         .reason = "RegisterAllocation is 2, must be 0",
         .setOptions = [](Options& o) { o.RegisterAllocation = 2; }},
        {.name = "EnableWaitCntInsertion",
         .reason = "EnableWaitCntInsertion is set",
         .setOptions = [](Options& o) { o.EnableWaitCntInsertion = true; }},
        {.name = "KeepAuthored without nop",
         .reason = "KeepAuthored is 'mov,reuse', must name nop, mov and reuse",
         .setOptions = [](Options& o) { o.KeepAuthored = "mov,reuse"; }},
        {.name = "KeepAuthored without mov",
         .reason = "KeepAuthored is 'nop,reuse', must name nop, mov and reuse",
         .setOptions = [](Options& o) { o.KeepAuthored = "nop,reuse"; }},
        {.name = "KeepAuthored without reuse",
         .reason = "KeepAuthored is 'nop,mov', must name nop, mov and reuse",
         .setOptions = [](Options& o) { o.KeepAuthored = "nop,mov"; }},
        {.name = "KeepAuthored that does not parse",
         .reason = "KeepAuthored: unknown token 'MOV' (known tokens: nop, mov, reuse)",
         .setOptions = [](Options& o) { o.KeepAuthored = "nop,MOV,reuse"; }},
        {.name = "RegisterAllocationConfig",
         .reason = "RegisterAllocationConfig is 'classes=v', must be empty",
         .setOptions = [](Options& o) { o.RegisterAllocationConfig = "classes=v"; }},
        {.name = "CloneList",
         .reason = "CloneList is not empty",
         .setOptions = [](Options& o) { o.CloneList = {CloneSpec{"InitCIterWmma", "label_x"}}; }},
        {.name = "ClusterBarrier",
         .reason = "ClusterBarrier is set",
         .setOptions = [](Options& o) { o.ClusterBarrier = true; }},
        {.name = "TDMLoadWaveSync",
         .reason = "TDMLoadWaveSync is set",
         .setOptions = [](Options& o) { o.TDMLoadWaveSync = true; }},
        {.name = "EnableSwInstructionPrefetchAbs",
         .reason = "EnableSwInstructionPrefetchAbs is set",
         .setOptions = [](Options& o) { o.EnableSwInstructionPrefetchAbs = true; }},
        {.name = "EnableSwInstructionPrefetchRelStatic",
         .reason = "EnableSwInstructionPrefetchRelStatic is set",
         .setOptions = [](Options& o) { o.EnableSwInstructionPrefetchRelStatic = true; }},
        {.name = "RemoveInstructions",
         .reason = "RemoveInstructions is 's_nop', must be empty",
         .setOptions = [](Options& o) { o.RemoveInstructions = "s_nop"; }},
        {.name = "RequiresXCntForVolatileVMEM",
         .reason = "RequiresXCntForVolatileVMEM is set",
         .setOptions = [](Options& o) { o.RequiresXCntForVolatileVMEM = true; }},
        {.name = "EnableXnackReplay",
         .reason = "EnableXnackReplay is set",
         .setOptions = [](Options& o) { o.EnableXnackReplay = true; }},
        {.name = "VerifyEach",
         .reason = "VerifyEach is set",
         .setOptions = [](Options& o) { o.VerifyEach = true; }},
        {.name = "callable function",
         .reason = "the module has 1 callable function(s) (FlattenCalleesPass does not run)",
         .setModule = addCallableFunction},
        {.name = "extension callback",
         .reason = "a pass is registered at an extension point (this pipeline has none)",
         .setModule = addExtensionCallback},
        {.name = "architecture",
         .reason = "the architecture is gfx950, not gfx1250",
         .arch = {9, 5, 0}},
    };
}

std::unique_ptr<StinkyAsmModule> moduleFor(const RefusalCase& refusal,
                                           const std::string& pipeline = "fmha-minimal") {
    StinkyAsmModule::ModuleOptions opts = minimalOptions(pipeline);
    refusal.setOptions(opts);
    auto module = std::make_unique<StinkyAsmModule>("test", refusal.arch, opts);
    refusal.setModule(*module);
    return module;
}

}  // namespace

TEST(OptimizationPipelineOptionTest, ParsesTheTwoValuesAndRejectsAnyOther) {
    EXPECT_EQ(*minimalOptions("").pipeline(), StinkyAsmModule::ModuleOptions::PipelineKind::Full);
    EXPECT_EQ(*minimalOptions().pipeline(),
              StinkyAsmModule::ModuleOptions::PipelineKind::FmhaMinimal);
    for (const char* value : {"minimal", "FMHA-minimal", " fmha-minimal", "full"}) {
        const auto kind = minimalOptions(value).pipeline();
        ASSERT_TRUE(kind.hasError()) << value;
        const std::string error = std::string("OptimizationPipeline: unknown value '") + value +
                                  "' (known: '', 'fmha-minimal')";
        EXPECT_EQ(kind.getError(), error);
        // An unknown value is refused under every other setting, with its parse error alone.
        EXPECT_EQ(StinkyAsmModule("test", kArch, minimalOptions(value)).pipelineRefusal(), error);
    }
}

TEST(OptimizationPipelineOptionTest, FmhaMinimalBuildsExactlyTwoPasses) {
    // Names only: a one-pass adaptor reports the name of the pass it wraps, so the
    // scopes (entry only, every function) are not pinned here.
    StinkyAsmModule module("test", kArch, minimalOptions());
    EXPECT_EQ(builtPassNames(module),
              (std::vector<std::string>{"VRegPlacementPass", "Insert VGPR MSB"}));
}

TEST(OptimizationPipelineOptionTest, DefaultBuildsTheFullPipelinesModuleLevelPasses) {
    // Module level only: the MainOnlyAdaptor entries each wrap a PassManager, whose
    // passes this does not pin.
    StinkyAsmModule module("test", kArch, minimalOptions(""));
    EXPECT_EQ(builtPassNames(module),
              (std::vector<std::string>{"VRegPlacementPass", "MainOnlyAdaptor", "Insert VGPR MSB",
                                        "CFG Builder", "InsertCoexecHazardPass", "MainOnlyAdaptor",
                                        "Gfx1250XnackHazardModulePass", "MainOnlyAdaptor"}));
}

TEST(OptimizationPipelineOptionTest, FmhaMinimalAcceptsTheModuleItRunsOn) {
    StinkyAsmModule module("test", kArch, minimalOptions());
    EXPECT_EQ(module.pipelineRefusal(), "");
}

TEST(OptimizationPipelineOptionTest, EachRuleRefusesFmhaMinimalButNeverTheDefault) {
    for (const RefusalCase& refusal : refusalCases()) {
        EXPECT_EQ(moduleFor(refusal)->pipelineRefusal(),
                  refusedFor(refusal.reason, refusal.arch == kArch))
            << refusal.name;
        EXPECT_EQ(moduleFor(refusal, "")->pipelineRefusal(), "") << refusal.name;
    }
}

TEST(OptimizationPipelineOptionTest, FmhaMinimalAcceptsOptionsThatAreInertAtO0) {
    StinkyAsmModule::ModuleOptions opts = minimalOptions();
    opts.TileA0 = 128;
    opts.TileB0 = 128;
    opts.TileM0 = 32;
    opts.NumGRA = 2;
    opts.NumGRB = 2;
    opts.NumGRM = 1;
    opts.WaveGroup0 = 2;
    opts.WaveGroup1 = 2;
    opts.DsReadQueueDepth = 4;
    opts.WmmaRefillMode = 1;
    opts.LockDsReadOrder = false;
    opts.PrefetchLeadWmmas = 0;
    opts.EnableGirFramePipeline = true;
    opts.EnableGirFrameWaitCntInsertion = true;
    opts.DisableWaitCntRemoval = true;
    opts.DisableTensorcntInsertion = true;
    opts.EnableLoopCarriedTokenDeps = true;
    opts.EnableESM2TrackValuVsrc = true;
    opts.WaitAluHoldStrictCount = 0;
    opts.PassOrderSnapshotJson = "order.json";
    opts.VgprMsbMode = static_cast<int>(VgprMsbMode::Msb16);
    opts.VgprMsbUnusedSlotsDontCare = false;
    opts.EnableRemarks = true;
    opts.TimePasses = true;
    StinkyAsmModule module("test", kArch, opts);
    EXPECT_EQ(module.pipelineRefusal(), "");
}

TEST(OptimizationPipelineOptionTest, OneMessageGivesEveryReasonInRuleOrder) {
    StinkyAsmModule::ModuleOptions opts = minimalOptions();
    opts.OptLevel = 3;
    opts.EnableESM2 = true;
    opts.VerifyEach = true;
    StinkyAsmModule module("test", kArch, opts);
    addCallableFunction(module);
    addExtensionCallback(module);
    EXPECT_EQ(module.pipelineRefusal(),
              refusedFor("OptLevel is 3, must be 0; EnableESM2 is set; VerifyEach is set; the "
                         "module has 1 callable function(s) (FlattenCalleesPass does not run); a "
                         "pass is registered at an extension point (this pipeline has none)"));
}

TEST(OptimizationPipelineOptionTest, DefaultIsNeverRefused) {
    // Every rule broken at once, at O3: the default pipeline checks none of them.
    StinkyAsmModule::ModuleOptions opts = minimalOptions("");
    for (const RefusalCase& refusal : refusalCases()) refusal.setOptions(opts);
    opts.OptLevel = 3;
    StinkyAsmModule module("test", std::array<int, 3>{9, 5, 0}, opts);
    addCallableFunction(module);
    addExtensionCallback(module);
    EXPECT_EQ(module.pipelineRefusal(), "");
}

TEST(OptimizationPipelineOptionDeathTest, RefusedModuleStopsTheBackend) {
    EXPECT_DEATH(
        {
            StinkyAsmModule::ModuleOptions opts = minimalOptions();
            opts.OptLevel = 1;
            StinkyAsmModule module("test", kArch, opts);
            Backend backend(module);
            backend.runOptimization();
        },
        "FATAL ERROR: OptimizationPipeline 'fmha-minimal' refused: OptLevel is 1, must be 0");
}

TEST(OptimizationPipelineOptionDeathTest, UnknownValueStopsTheBackend) {
    EXPECT_DEATH(
        {
            StinkyAsmModule module("test", kArch, minimalOptions("bogus"));
            Backend backend(module);
            backend.runOptimization();
        },
        "FATAL ERROR: OptimizationPipeline: unknown value 'bogus'");
}

TEST(OptimizationPipelineOptionDeathTest, OptionsSetAfterConstructionStopTheBackend) {
    // Only C++ can switch a module's options after construction; the backend entry is
    // then the only check.
    EXPECT_DEATH(
        {
            auto module = makeModule();
            StinkyAsmModule::ModuleOptions opts = module->getModuleOptions();
            opts.OptimizationPipeline = "fmha-minimal";
            opts.KeepAuthored = "nop,mov,reuse";
            opts.EnableESM2 = true;
            module->setModuleOptions(opts);
            Backend backend(*module);
            backend.runOptimization();
        },
        "FATAL ERROR: OptimizationPipeline 'fmha-minimal' refused: EnableESM2 is set");
}

TEST(OptimizationPipelineOptionTest, MsbSettersAreTheSameUnderBothPipelines) {
    for (const char* pipeline : {"", "fmha-minimal"}) {
        StinkyAsmModule::ModuleOptions opts = minimalOptions(pipeline);
        // Pinned, so the host's comgr does not decide whether there are setters.
        opts.VgprMsbMode = static_cast<int>(VgprMsbMode::Msb8);
        EXPECT_EQ(settersAfterPipeline(opts), 1u) << "'" << pipeline << "'";
        opts.VgprMsbUnusedSlotsDontCare = false;
        EXPECT_EQ(settersAfterPipeline(opts), 2u) << "'" << pipeline << "'";
    }
}
