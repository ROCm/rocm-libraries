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
#include <string>

#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/Types.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/pipeline/Backend.hpp"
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
