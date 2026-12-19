// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Unit tests for SwInstructionPrefetchRelDynamicPass (Phase 1 + Phase 2).

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "TestHelpers.hpp"
#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HwReg.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"
#include "stinkytofu/transforms/asm/SwInstructionPrefetchRelDynamicPass.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"

using namespace stinkytofu;
using stinkytofu::test::createVAddInBlock;
using stinkytofu::test::setFunctionArch;

namespace {
void appendAlignDirective(BasicBlock* bb, int64_t alignBytes) {
    AsmDirective* d = IRBase::createIR<AsmDirective>();
    d->kind = AsmDirectiveKind::ALIGN;
    d->name = ".align";
    d->symbol = std::to_string(alignBytes);
    d->intValue = alignBytes;
    bb->appendIR(d);
}

StinkyInstruction* createVWmmaBf16InBlock(BasicBlock* bb, GfxArchID arch) {
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::v_wmma_f32_16x16x32_bf16, arch));
    inst->addDestReg(StinkyRegister("a", 0, 8));
    inst->addSrcReg(StinkyRegister("v", 8, 8));
    inst->addSrcReg(StinkyRegister("v", 16, 8));
    inst->addSrcReg(StinkyRegister("a", 0, 8));
    return inst;
}

/// Mirror sw_instruction_prefetch_rel_static.stir @at_p0_k0_wmma layout: P(0) inside 8 B WMMA.
/// Pre-insert total is exactly P(0)=32640 (pass no-op threshold).
void buildAtP0WmmaExactEndKernel(BasicBlock* bb, GfxArchID arch) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 32632);
    createVWmmaBf16InBlock(bb, arch);
}

/// Same anchor as @at_p0_k0_wmma but totalLayoutBytes > P(0) so Phase 2 runs.
void buildAboveP0WmmaKernel(BasicBlock* bb, GfxArchID arch) {
    buildAtP0WmmaExactEndKernel(bb, arch);
    createVAddInBlock(bb, arch, 3, 4, 5);
}

StinkyInstruction* createSLoadB32InBlock(BasicBlock* bb, GfxArchID arch, int dstReg, int addrReg) {
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_load_b32, arch));
    inst->addDestReg(StinkyRegister("s", dstReg, 1));
    inst->addSrcReg(StinkyRegister("s", addrReg, 2));
    return inst;
}

/// Same layout as buildAboveP0WmmaKernel, but with s_load_b32 as the first instruction, so an SMEM
/// replay group is still open at the insertion site, and as the 8 B P(0) anchor.
void buildAboveP0OpenSmemGroupKernel(BasicBlock* bb, GfxArchID arch) {
    createSLoadB32InBlock(bb, arch, 4, 0);
    appendAlignDirective(bb, 32632);
    createSLoadB32InBlock(bb, arch, 5, 2);
    createVAddInBlock(bb, arch, 3, 4, 5);
}

int parsePlanInsertCount(const std::string& text) {
    const std::string key = "PLAN_INSERT=";
    const auto pos = text.find(key);
    if (pos == std::string::npos) return -1;
    return std::atoi(text.c_str() + pos + key.size());
}

int countPrefetchInstPcRel(const BasicBlock& bb) {
    int c = 0;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m && std::strcmp(m, "s_prefetch_inst_pc_rel") == 0) ++c;
    }
    return c;
}

int countSWaitXcnt(const BasicBlock& bb) {
    int c = 0;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m && std::strcmp(m, "s_wait_xcnt") == 0) ++c;
    }
    return c;
}
}  // namespace

class SwInstructionPrefetchRelDynamicPassTest : public ::testing::Test {
   protected:
    void SetUp() override {
        arch = getGfxArchID(12, 5, 0);
        func = std::make_unique<Function>("sw_prefetch_dynamic_test");
        bb = func->createBasicBlock("entry");
        setFunctionArch(*func, arch);

        gemmConfig.arch = {12, 5, 0};
        gemmConfig.NumWaves = 1;
        gemmConfig.TileA0 = 16;
        gemmConfig.TileB0 = 16;
        gemmConfig.TileM0 = 16;
        gemmConfig.NumGRA = 1;
        gemmConfig.NumGRB = 1;
        gemmConfig.NumGRM = 1;
    }

    GfxArchID arch{};
    std::unique_ptr<Function> func;
    BasicBlock* bb{};
    GemmTileConfig gemmConfig{};
};

TEST_F(SwInstructionPrefetchRelDynamicPassTest, SmallBlock_BelowThreshold_NoPrefetchInserted) {
    for (int i = 0; i < 8; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, DebugFile_ContainsBelowThresholdMessage) {
    createVAddInBlock(bb, arch, 0, 1, 2);

    std::random_device rd;
    const std::filesystem::path outPath =
        std::filesystem::path(::testing::TempDir()) /
        ("st_sw_prefetch_dynamic_debug_" + std::to_string(rd()) + ".txt");

    {
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(gemmConfig);
        pm.addPass(createSwInstructionPrefetchRelDynamicPass(outPath.string()));
        pm.run(*func);
    }

    std::ifstream in(outPath);
    ASSERT_TRUE(in) << "expected debug file at " << outPath;
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();
    std::error_code ec;
    std::filesystem::remove(outPath, ec);

    EXPECT_NE(text.find("[SwInstructionPrefetchRelDynamicPass]"), std::string::npos);
    EXPECT_NE(text.find("planned insert sites"), std::string::npos);
    EXPECT_NE(text.find("Phase 1 accumulate"), std::string::npos);
    EXPECT_NE(text.find("layoutGlobal="), std::string::npos);
    EXPECT_NE(text.find("blockLocalBytesPostCp="), std::string::npos);
    EXPECT_NE(text.find("accumExit="), std::string::npos);
    EXPECT_NE(text.find("accumBeforeGlobal="), std::string::npos);
    EXPECT_NE(text.find("accumAfterGlobal="), std::string::npos);
    EXPECT_NE(text.find("gateBefore="), std::string::npos);
    EXPECT_NE(text.find("no-op"), std::string::npos);
    EXPECT_NE(text.find("32640"), std::string::npos);
    EXPECT_NE(text.find("P(0)"), std::string::npos);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, Phase1Accum_LayoutGlobalPerInstruction) {
    for (int i = 0; i < 4; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    SwPrefetchRelPhase1Accum phase1;
    // No .set directives in this kernel; nullptr avoids linking collectAsmSetSymbolValues.
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    EXPECT_EQ(phase1.layoutStart[bb], 0);
    EXPECT_EQ(phase1.layoutGlobal.size(), 4u);
    EXPECT_EQ(phase1.accumByte[bb], 0);
    EXPECT_EQ(phase1.accumExit[bb], phase1.blockLocalBytesPostCp[bb]);
    EXPECT_EQ(phase1.blockLocalBytesPostCp[bb], 0);
    EXPECT_LT(phase1.totalLayoutBytes, kSwPrefetchFirstGlobalByte);

    int64_t expectedOffset = 0;
    for (auto it = bb->begin(); it != bb->end(); ++it) {
        if (it.getNodePtr()->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(it.getNodePtr());
        if (inst.getUnifiedOpcode() == GFX::PHI || inst.getUnifiedOpcode() == GFX::LABEL) continue;
        auto found = phase1.layoutGlobal.find(const_cast<StinkyInstruction*>(&inst));
        ASSERT_NE(found, phase1.layoutGlobal.end());
        EXPECT_EQ(found->second, expectedOffset);
        expectedOffset += getEffectiveBaseSizeInBytes(inst);
    }

    SwPrefetchRelPhase1Accum phase1NoMap;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1NoMap, nullptr,
                                    "SwInstructionPrefetchRelDynamicPass", false,
                                    /*recordLayoutGlobal=*/false);
    EXPECT_TRUE(phase1NoMap.layoutGlobal.empty());
    EXPECT_EQ(phase1NoMap.totalLayoutBytes, phase1.totalLayoutBytes);
    EXPECT_EQ(phase1NoMap.layoutStart[bb], phase1.layoutStart[bb]);
    EXPECT_EQ(phase1NoMap.blockLocalBytes[bb], phase1.blockLocalBytes[bb]);
    EXPECT_EQ(phase1NoMap.blockLocalBytesPostCp[bb], phase1.blockLocalBytesPostCp[bb]);
    EXPECT_EQ(phase1NoMap.firstPostCpLayoutByte[bb], phase1.firstPostCpLayoutByte[bb]);
    EXPECT_EQ(phase1NoMap.accumByte[bb], phase1.accumByte[bb]);
    EXPECT_EQ(phase1NoMap.accumExit[bb], phase1.accumExit[bb]);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, ExactP0End_NoPrefetchInserted) {
    buildAtP0WmmaExactEndKernel(bb, arch);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);
    EXPECT_EQ(phase1.totalLayoutBytes, kSwPrefetchFirstGlobalByte);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, AboveP0Wmma_InsertsOnePrefetch) {
    buildAboveP0WmmaKernel(bb, arch);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
}

// The drain follows AsmCapsConfig::enableXnackReplay. These two go through the
// PassManager rather than calling the insert helper directly, so the capability
// is read the way a real run reads it. The kernel leaves an SMEM replay group
// open at the insertion site, so the relative prefetch there needs the drain.
TEST_F(SwInstructionPrefetchRelDynamicPassTest, XnackReplayOn_OpenSmemGroup_EmitsTheDrain) {
    buildAboveP0OpenSmemGroupKernel(bb, arch);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    AsmCapsConfig caps;
    caps.enableXnackReplay = true;
    pm.setAsmCapsConfig(caps);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
    EXPECT_EQ(countSWaitXcnt(*bb), 1);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       XnackReplayOff_OpenSmemGroup_KeepsThePrefetchAndDropsTheDrain) {
    buildAboveP0OpenSmemGroupKernel(bb, arch);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    AsmCapsConfig caps;
    caps.enableXnackReplay = false;
    pm.setAsmCapsConfig(caps);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    // Only the wait goes: dropping it must not cost the prefetch it guarded.
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
    EXPECT_EQ(countSWaitXcnt(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, AboveP0Wmma_PlanInsertMatchesIrCount) {
    buildAboveP0WmmaKernel(bb, arch);

    std::random_device rd;
    const std::filesystem::path outPath =
        std::filesystem::path(::testing::TempDir()) /
        ("st_sw_prefetch_dynamic_plan_" + std::to_string(rd()) + ".txt");

    {
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(gemmConfig);
        pm.addPass(createSwInstructionPrefetchRelDynamicPass(outPath.string()));
        pm.run(*func);
    }

    std::ifstream in(outPath);
    ASSERT_TRUE(in) << "expected debug file at " << outPath;
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();
    std::error_code ec;
    std::filesystem::remove(outPath, ec);

    const int planInsert = parsePlanInsertCount(text);
    ASSERT_GE(planInsert, 0) << "missing PLAN_INSERT= in debug output";
    EXPECT_EQ(countPrefetchInstPcRel(*bb), planInsert);
    EXPECT_EQ(planInsert, 1);
    EXPECT_NE(text.find("Phase 2 complete"), std::string::npos);
    EXPECT_NE(text.find("totalPrefetchInserted=1"), std::string::npos);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       InsertSwPrefetchLabelsDynamic_BelowThreshold_ReturnsZero) {
    for (int i = 0; i < 8; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    const int inserted = insertSwPrefetchLabelsDynamic(
        *bb, phase1.layoutStart.at(bb), phase1.accumByte.at(bb), 0, arch, nullptr, nullptr,
        /*emitXnackWait=*/true, /*allowSwPrefetchInsertion=*/true);
    EXPECT_EQ(inserted, 0);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

// A small post-CP block reached via a large alignment gap: the only post-CP byte is at layout
// 50000. The layoutStart-based anchor estimate returns P(0)=32640 (assumes contiguous fill), so its
// 4 KiB grid lands at ...,49024,53120 and misses [50000,50004). Phase 1 must record the *actual*
// first post-CP byte (50000) so the per-BB anchor grid still inserts here.
TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       PerBbAnchor_SmallPostCpBlockViaAlignmentGap_Inserts) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 50000);
    createVAddInBlock(bb, arch, 3, 4, 5);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
}

// A long fully-post-CP block (reached via alignment, so bbEntryAccum=0 diverges from the layout
// offset 35616) must get interior prefetches every 4 KiB (anchor, anchor+4096, ...), not one at the
// block start and one coalesced to the block end. This pins the layout-coordinate gating fix: the
// per-BB grid steps exactly 4096 B inside the block.
TEST_F(SwInstructionPrefetchRelDynamicPassTest, InteriorPerBbGridSteps4KiB) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 35616);
    for (int i = 0; i < 1400; ++i) createVAddInBlock(bb, arch, 0, 1, 2);  // 4 B each => ~5600 B

    const std::filesystem::path outPath =
        std::filesystem::temp_directory_path() / "st_perbb_interior_step.txt";
    {
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(gemmConfig);
        pm.addPass(createSwInstructionPrefetchRelDynamicPass(outPath.string()));
        pm.run(*func);
    }
    std::ifstream in(outPath);
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();

    // Anchor at the first post-CP byte (35616) and an interior point exactly +4096, both inserted
    // before a real instruction (never coalesced to the block end).
    EXPECT_NE(text.find("localK=0 P=35616"), std::string::npos);
    EXPECT_NE(text.find("localK=1 P=39712"), std::string::npos);
    EXPECT_EQ(text.find("bb_end_append action=PLAN_INSERT"), std::string::npos)
        << "interior grid point was wrongly coalesced to the block tail";
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 2);
}

// Phase 1 records the real first post-CP layout byte (honoring the alignment gap), not the
// contiguous layoutStart estimate of 32640.
TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       Phase1Accum_FirstPostCpLayoutByteHonorsAlignmentGap) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 50000);
    createVAddInBlock(bb, arch, 3, 4, 5);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);
    EXPECT_EQ(phase1.firstPostCpLayoutByte.at(bb), 50000);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       InsertSwPrefetchLabelsDynamicPerBbAnchor_InvalidAnchor_ReturnsZero) {
    for (int i = 0; i < 8; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    const int inserted = insertSwPrefetchLabelsDynamicPerBbAnchor(
        *bb, phase1.layoutStart.at(bb), phase1.accumByte.at(bb), kSwPrefetchNoPerBbGridAnchor, 0,
        arch, nullptr, nullptr, /*emitXnackWait=*/true, /*allowSwPrefetchInsertion=*/true);
    EXPECT_EQ(inserted, 0);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       InsertSwPrefetchLabelsDynamicPerBbAnchor_AboveP0Wmma_InsertsPrefetch) {
    buildAboveP0WmmaKernel(bb, arch);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    const int64_t anchor = phase1.firstPostCpLayoutByte.at(bb);
    ASSERT_NE(anchor, kSwPrefetchNoPerBbGridAnchor);

    const int inserted = insertSwPrefetchLabelsDynamicPerBbAnchor(
        *bb, phase1.layoutStart.at(bb), phase1.accumByte.at(bb), anchor, 0, arch, nullptr, nullptr,
        /*emitXnackWait=*/true,
        /*allowSwPrefetchInsertion=*/true);
    EXPECT_GE(inserted, 1);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), inserted);
}

namespace {
std::vector<std::pair<std::string, int>> realInsts(const BasicBlock& bb) {
    std::vector<std::pair<std::string, int>> out;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        if (inst.getUnifiedOpcode() == GFX::LABEL) continue;
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m == nullptr) continue;
        int lit = 0;
        if (std::strcmp(m, "s_prefetch_inst_pc_rel") == 0) lit = inst.getSrcReg(0).literalInt;
        out.emplace_back(m, lit);
    }
    return out;
}

std::vector<int> prefetchKlengths(const BasicBlock& bb) {
    std::vector<int> out;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m != nullptr && std::strcmp(m, "s_prefetch_inst_pc_rel") == 0)
            out.push_back(inst.getSrcReg(2).literalInt);
    }
    return out;
}

int runRelDynamic(Function& func, const GemmTileConfig& cfg, int entryWindow) {
    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(cfg);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}, true, entryWindow));
    pm.run(func);
    int c = 0;
    for (BasicBlock& b : func) c += countPrefetchInstPcRel(b);
    return c;
}
}  // namespace

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_LargeKernel_Covers255Lines) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 40000);

    runRelDynamic(*func, gemmConfig, 32640);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 8u);
    for (int k = 0; k < 8; ++k) {
        EXPECT_EQ(insts[k].first, "s_prefetch_inst_pc_rel");
        EXPECT_EQ(insts[k].second, 4096 * k - 8 * (k + 1)) << "hint " << k;
    }
    const auto kl = prefetchKlengths(*bb);
    ASSERT_GE(kl.size(), 8u);
    for (int k = 0; k < 7; ++k) EXPECT_EQ(kl[k], 31) << "hint " << k;
    EXPECT_EQ(kl[7], 30);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_GoesBeforeFirstInstruction) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 2u);
    EXPECT_EQ(insts[0].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[0].second, -8);
    EXPECT_EQ(insts[1].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[1].second, 4096 - 16);
    EXPECT_EQ(prefetchKlengths(*bb), (std::vector<int>{31, 31}));
}

namespace {
void createSetregInBlock(BasicBlock* bb, GfxArchID arch, uint16_t id, uint16_t offset,
                         uint16_t size, int value) {
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* setreg = builder.create(getMCIDByUOp(GFX::s_setreg_IMM32_b32, arch));
    setreg->addDestReg(StinkyRegister::Hwreg(id, offset, size));
    setreg->addSrcReg(StinkyRegister(value));
}

std::vector<int> prefetchLiterals(const BasicBlock& bb) {
    std::vector<int> out;
    for (const auto& [mnemonic, lit] : realInsts(bb))
        if (mnemonic == "s_prefetch_inst_pc_rel") out.push_back(lit);
    return out;
}
}  // namespace

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_SkipsLeadingScalarPrefetchEnable) {
    const HwReg::SubField en = HwReg::modeScalarPrefetchEn(arch);
    createSetregInBlock(bb, arch, HwReg::ID_MODE, en.offset, en.size, 1);
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 4u);
    EXPECT_EQ(insts[0].first, "s_setreg_IMM32_b32");
    EXPECT_EQ(insts[1].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[2].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[3].first, "v_add_f32");
    EXPECT_LT(insts[1].second, -8);
    EXPECT_EQ(insts[2].second - insts[1].second, 4096 - 8);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_DoesNotSkipOtherSetreg) {
    createSetregInBlock(bb, arch, HwReg::ID_MODE, 25, 1, 1);
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 3u);
    EXPECT_EQ(insts[0].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[1].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[2].first, "s_setreg_IMM32_b32");
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       EntryWindow_ScalarPrefetchEnable_RunningTwiceInsertsOneSet) {
    const HwReg::SubField en = HwReg::modeScalarPrefetchEn(arch);
    createSetregInBlock(bb, arch, HwReg::ID_MODE, en.offset, en.size, 1);
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(prefetchLiterals(*bb).size(), 2u);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       EntryWindow_EmptyEntryBlock_FollowsEnableSetregInBodyBlock) {
    const HwReg::SubField en = HwReg::modeScalarPrefetchEn(arch);
    BasicBlock* body = func->createBasicBlock("body");
    createVAddInBlock(body, arch, 0, 1, 2);
    createSetregInBlock(body, arch, HwReg::ID_SCHED_MODE_GFX12, 0, 2, 2);
    createSetregInBlock(body, arch, HwReg::ID_MODE, en.offset, en.size, 1);
    createVAddInBlock(body, arch, 3, 4, 5);
    appendAlignDirective(body, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
    const auto insts = realInsts(*body);
    ASSERT_GE(insts.size(), 6u);
    EXPECT_EQ(insts[0].first, "v_add_f32");
    EXPECT_EQ(insts[1].first, "s_setreg_IMM32_b32");
    EXPECT_EQ(insts[2].first, "s_setreg_IMM32_b32");
    EXPECT_EQ(insts[3].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[4].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[5].first, "v_add_f32");
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       EntryWindow_PrefixAlignInEarlierBlock_ComputesExactHintPcs) {
    const HwReg::SubField en = HwReg::modeScalarPrefetchEn(arch);
    // Entry block has a leading .align directive (no real insts); body block has leading insts
    // plus MODE.scalarPrefetchEn so hints are placed mid-body with non-zero prior-block offset.
    appendAlignDirective(bb, 64);
    BasicBlock* body = func->createBasicBlock("body");
    createVAddInBlock(body, arch, 0, 1, 2);
    createSetregInBlock(body, arch, HwReg::ID_MODE, en.offset, en.size, 1);
    createVAddInBlock(body, arch, 3, 4, 5);
    appendAlignDirective(body, 12000);

    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);

    SwPrefetchRelPhase1Accum fullLayout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, fullLayout);
    int hintIdx = 0;
    for (auto it = body->begin(); it != body->end(); ++it) {
        if (it.getNodePtr()->getType() != IRBase::IRType::StinkyTofu) continue;
        StinkyInstruction& inst = *cast<StinkyInstruction>(it.getNodePtr());
        if (inst.getUnifiedOpcode() != GFX::s_prefetch_inst_pc_rel) continue;
        const int64_t expectedPc = fullLayout.layoutGlobal.at(&inst);
        const int64_t expectedOffset = int64_t(hintIdx) * kSwPrefetchSpacingBytes -
                                       (expectedPc + getEffectiveBaseSizeInBytes(inst));
        EXPECT_EQ(inst.getSrcReg(0).literalInt, expectedOffset) << "hint " << hintIdx;
        ++hintIdx;
    }
    EXPECT_EQ(hintIdx, 2);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_SmallKernel_IsClampedToTheKernel) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 1000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 32640), 1);
    EXPECT_EQ(prefetchKlengths(*bb), std::vector<int>{6});
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_KernelSmallerThanOneLine_HasNoHints) {
    for (int i = 0; i < 10; ++i) createVAddInBlock(bb, arch, 0, 1, 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 32640), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_RunningTwiceInsertsOneSet) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_ZeroIsOff) {
    for (int i = 0; i < 10; ++i) createVAddInBlock(bb, arch, 0, 1, 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 0), 0);
}

TEST(SwInstructionPrefetchRelDynamicDefaults, ModuleOptionsDefaultToOff) {
    const StinkyAsmModule::ModuleOptions opts{};
    EXPECT_EQ(opts.SwInstructionPrefetchEntryWindowBytes, 0);
}
