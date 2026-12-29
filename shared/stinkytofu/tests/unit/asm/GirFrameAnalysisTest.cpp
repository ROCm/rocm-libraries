/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

#include "TestHelpers.hpp"
#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/analysis/asm/ScalarBranchFacts.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmPrinter.hpp"
#include "stinkytofu/transforms/asm/GirFencePlacementPass.hpp"
#include "stinkytofu/transforms/asm/GirFrameContractImportPass.hpp"
#include "stinkytofu/transforms/asm/GirFrameDumpPass.hpp"
#include "stinkytofu/transforms/asm/GirFrameEdgeCheckPass.hpp"
#include "stinkytofu/transforms/asm/StinkyBuildImplicitDependencyPass.hpp"
#include "stinkytofu/transforms/asm/StinkyDAGSchedulerPass.hpp"
#include "stinkytofu/transforms/asm/StinkyWaitCntInsertionPass.hpp"
#include "stinkytofu/transforms/asm/waitcnt/GirFrameCounterFlow.hpp"
#include "transforms/asm/dag/RegionDAG.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {
constexpr const char* kRingTwoContract =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=1 src=1 gen=0 value=1 relative=1\n";

constexpr const char* kDiamondContract = "gir-frame-contract\n";

constexpr const char* kWarContract = "gir-frame-contract\n";

constexpr const char* kFenceContract = "gir-frame-contract\n";

constexpr const char* kPromotionContract = "gir-frame-contract\n";

constexpr const char* kEntrancePhiContract =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=2 src=0 gen=0 value=1\n";

constexpr const char* kRingWrapEntranceContract =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=2 src=0 gen=0 value=1\n";

constexpr const char* kForwardingExitContract =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=0 src=0 gen=0 value=1 relative=1\n"
    "incoming  dst=1 src=0 gen=0 value=0 relative=1\n";

constexpr const char* kCanonicalSourceAnchorContract =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=2 src=0 gen=0 value=1\n";

constexpr const char* kAgentRelativeRegionsContract =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=2 src=0 gen=0 value=1\n";

void setFunctionNumWaves(Function& function, uint32_t numWaves) {
    GemmTileConfig config = function.getGemmTileConfig();
    config.NumWaves = numWaves;
    function.setGemmTileConfig(config);
}

}  // namespace

TEST(GirFrameAnalysisTest, ReconstructsRingOnStCfgAndFindsSameTripRaw) {
    Function function("frame");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);

    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, false}}});
    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    ASSERT_EQ(frames.frames(loop).size(), 2u);
    EXPECT_TRUE(frames.isBackEdge(loop, loop));
    ASSERT_EQ(frames.occurrences.size(), 4u);
    for (size_t i = 0; i < frames.occurrences.size(); ++i)
        EXPECT_EQ(frames.occurrences[i].occurrenceOrder, i);

    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    EXPECT_TRUE(
        std::is_sorted(hazards.hazards.begin(), hazards.hazards.end(), GirFrameHazardLess{}));
    auto raw = std::find_if(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::RAW && hazard.producer == copy &&
                   hazard.consumer == read && hazard.gap == 0;
        });
    EXPECT_NE(raw, hazards.hazards.end());
}

TEST(GirFrameAnalysisTest, HazardSetsIgnoreAllocationAddress) {
    GirFrameHazard first;
    GirFrameHazard second;
    GirFrameHazard* lower = std::less<GirFrameHazard*>{}(&first, &second) ? &first : &second;
    GirFrameHazard* higher = lower == &first ? &second : &first;
    higher->producerAction = 1;
    higher->producerOrder = 1;
    lower->producerAction = 2;
    lower->producerOrder = 2;

    GirFrameHazards hazards{lower, higher};
    ASSERT_EQ(hazards.size(), 2u);
    EXPECT_EQ(*hazards.begin(), higher);
}

TEST(GirFrameAnalysisTest, FrameDerivedRawPlacementUsesCrossAgentHazard) {
    Function function("frame_raw_placement");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);

    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    const GirRawPlacementPlan placements = computeGirRawPlacementPlan(function, frames, hazards);

    EXPECT_TRUE(placements.markers.contains(read));
    EXPECT_TRUE(placements.tensorMarkers.contains(read))
        << "the shared scheduler/fence query must derive tensor RAW identity from FrameMap";
}

TEST(GirFrameAnalysisTest, TensorRawMarkerMovesBeforeOneWmmaQueue) {
    Function function("raw_before_wmma");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
    // The lead is the hardware queue depth, so the case needs one more WMMA than that: the
    // marker then lands on wmmas[1], a whole queue ahead of the read and not at the top.
    const int lead =
        getMCIDByUOp(GFX::v_wmma_f32_16x16x16_bf16, GfxArchID::Gfx1250)->wmmaQueueDepth;
    ASSERT_GT(lead, 1);
    std::vector<StinkyInstruction*> wmmas;
    for (int i = 0; i < lead + 1; ++i) {
        StinkyInstruction* wmma =
            builder.create(getMCIDByUOp(GFX::v_wmma_f32_16x16x16_bf16, GfxArchID::Gfx1250));
        wmma->addDestReg(StinkyRegister("v", 40 + i * 24, 8));
        wmma->addSrcReg(StinkyRegister("v", 48 + i * 24, 8));
        wmma->addSrcReg(StinkyRegister("v", 56 + i * 24, 8));
        wmma->addSrcReg(StinkyRegister("v", 40 + i * 24, 8));
        wmmas.push_back(wmma);
    }
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    PassFeatureConfig config;
    context.setPassFeatureConfig(config);
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    const GirRawPlacementPlan placements =
        computeGirRawPlacementPlan(function, frames, hazards, lead);
    EXPECT_TRUE(placements.markers.contains(wmmas[1]));
    EXPECT_FALSE(placements.markers.contains(read));

    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);
    std::vector<StinkyInstruction*> instructions;
    for (IRBase& node : *block)
        if (auto* inst = dyn_cast<StinkyInstruction>(&node)) instructions.push_back(inst);
    const auto position = [&](StinkyInstruction* inst) -> size_t {
        return static_cast<size_t>(std::find(instructions.begin(), instructions.end(), inst) -
                                   instructions.begin());
    };
    auto tensorWait =
        std::find_if(instructions.begin(), instructions.end(), [](const StinkyInstruction* inst) {
            return inst->getModifier<SWaitTensorCntData>() != nullptr;
        });
    auto barrierWait = std::find_if(instructions.begin(), instructions.end(),
                                    [](const auto* inst) { return isBarrierWait(*inst); });
    ASSERT_NE(tensorWait, instructions.end());
    ASSERT_NE(barrierWait, instructions.end());
    const size_t tensorWaitPos = static_cast<size_t>(tensorWait - instructions.begin());
    EXPECT_LT(position(wmmas[0]), tensorWaitPos);
    EXPECT_LT(tensorWaitPos, position(*barrierWait));
    EXPECT_LT(position(*barrierWait), position(wmmas[1]));
    EXPECT_LT(position(wmmas[1]), position(wmmas.back()));
    EXPECT_LT(position(wmmas.back()), position(read));
}

TEST(GirFrameAnalysisTest, ForwardingPhiDistinguishesLatchBackEdgeFromDrainExit) {
    Function function("forwarding_exit");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* loop = function.createBasicBlock("loop");
    BasicBlock* drain = function.createBasicBlock("drain");
    function.addEdge(loop, loop);
    function.addEdge(loop, drain);

    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, false}}});
    StinkyInstruction* read = createDsReadB128InBlock(drain, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kForwardingExitContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);

    bool sawBackEdgeAdvance = false;
    bool sawUnadvancedExit = false;
    for (const auto& [node, successors] : frames.edges) {
        if (node.block != loop || node.frame.phaseOf(0) != 0) continue;
        for (const GirFrameNode& successor : successors) {
            if (successor.block == loop && successor.frame.phaseOf(0) == 1)
                sawBackEdgeAdvance = true;
            if (successor.block == drain && successor.frame.phaseOf(0) == 0)
                sawUnadvancedExit = true;
        }
    }
    EXPECT_TRUE(sawBackEdgeAdvance);
    EXPECT_TRUE(sawUnadvancedExit);
}

TEST(GirFrameAnalysisTest, LogicalAnchorsSurviveBlockSplittingAndFoldedFirstAction) {
    Function function("split_source_anchor");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* first = function.createBasicBlock("first");
    BasicBlock* second = function.createBasicBlock("second");
    BasicBlock* drain = function.createBasicBlock("drain");
    function.addEdge(first, second);
    function.addEdge(second, drain);

    AsmIRBuilder firstBuilder(*first, GfxArchID::Gfx1250);
    StinkyInstruction* firstAction =
        firstBuilder.create(getMCIDByUOp(GFX::s_nop, GfxArchID::Gfx1250));
    firstAction->addModifier<GirActionData>(GirActionData{0, 0, GirActionKind::Other, {}});
    AsmIRBuilder secondBuilder(*second, GfxArchID::Gfx1250);
    StinkyInstruction* secondAction =
        secondBuilder.create(getMCIDByUOp(GFX::s_nop, GfxArchID::Gfx1250));
    secondAction->addModifier<GirActionData>(GirActionData{1, 0, GirActionKind::Other, {}});
    StinkyInstruction* read = createDsReadB128InBlock(drain, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{3, 2, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kCanonicalSourceAnchorContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    ASSERT_EQ(frames.frames(drain).size(), 1u);
    EXPECT_EQ(frames.frames(drain).front().phaseOf(0), 1);
}

TEST(GirFrameAnalysisTest, AgentRelativeReadWaitsForEveryPhysicalRegionProducer) {
    Function function("agent_relative_regions");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* drain = function.createBasicBlock("drain");
    function.addEdge(entry, drain);

    StinkyInstruction* first = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    first->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 2, -1, 0, 0, true}}});
    StinkyInstruction* second = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 16, 24);
    second->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 2, 2, -1, 0, 0, true}}});
    AsmIRBuilder builder(*drain, GfxArchID::Gfx1250);
    StinkyInstruction* fence = builder.createFence();
    fence->addModifier<GirActionData>(GirActionData{2, 2, GirActionKind::Other, {}});
    StinkyInstruction* read = createDsReadB128InBlock(drain, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(GirActionData{3,
                                                   2,
                                                   GirActionKind::Ds,
                                                   {GirAccessData{false, 1, 2, 0, -1, -1, true},
                                                    GirAccessData{false, 2, 2, 0, -1, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey, kAgentRelativeRegionsContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    StinkyInstruction* beforeFence = nullptr;
    for (IRBase& node : *drain) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == fence) break;
        beforeFence = inst;
    }
    ASSERT_NE(beforeFence, nullptr);
    const auto* wait = beforeFence->getModifier<SWaitTensorCntData>();
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->tlcnt, 0);
}

// A graded wait for the first RAW leaves the newer producer in flight. Its later-block RAW needs
// another late barrier and wait; treating the first barrier as publishing every future RAW drops
// the second one.
TEST(GirFrameAnalysisTest, LateRawFenceRanksSuccessorRegionAtEndpoint) {
    Function function("late_fence_region");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* drain = function.createBasicBlock("drain");
    function.addEdge(entry, drain);

    StinkyInstruction* first = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    first->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* second = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 16, 24);
    second->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});

    StinkyInstruction* firstRead = createDsReadB128InBlock(entry, GfxArchID::Gfx1250, 0, 20);
    firstRead->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* secondRead = createDsReadB128InBlock(drain, GfxArchID::Gfx1250, 4, 24);
    secondRead->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kDiamondContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);

    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    auto successorRaw = std::find_if(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::RAW && hazard.producer == second &&
                   hazard.consumer == secondRead && hazard.gap == 1 && hazard.crossAgent;
        });
    ASSERT_NE(successorRaw, hazards.hazards.end());

    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    const auto waitsIn = [](BasicBlock* block) {
        std::vector<int> waits;
        for (IRBase& node : *block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;
            if (const auto* wait = inst->getModifier<SWaitTensorCntData>())
                waits.push_back(wait->tlcnt);
        }
        return waits;
    };
    EXPECT_EQ(waitsIn(entry), (std::vector<int>{1}));
    EXPECT_EQ(waitsIn(drain), (std::vector<int>{0}));
}

TEST(GirFrameAnalysisTest, UnwaitedTensorRawFenceIsRemoved) {
    Function function("late_raw_fences");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* first = function.createBasicBlock("first");
    BasicBlock* merge = function.createBasicBlock("merge");
    function.addEdge(entry, first);
    function.addEdge(first, merge);

    StinkyInstruction* producerA = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    producerA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* producerB = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 16, 24);
    producerB->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* filler = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 32, 40);
    filler->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Tensor, {GirAccessData{true, 2, 1, -1, 0, 0, true}}});
    StinkyInstruction* firstRead = createDsReadB128InBlock(first, GfxArchID::Gfx1250, 4, 24);
    firstRead->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* mergeRead = createDsReadB128InBlock(merge, GfxArchID::Gfx1250, 0, 20);
    mergeRead->addModifier<GirActionData>(
        GirActionData{4, 4, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    EXPECT_TRUE(std::any_of(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::RAW && hazard.producer == producerB &&
                   hazard.consumer == firstRead && hazard.crossAgent;
        }));
    EXPECT_TRUE(std::any_of(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::RAW && hazard.producer == producerA &&
                   hazard.consumer == mergeRead && hazard.crossAgent;
        }));

    const auto counts = [](BasicBlock* block) {
        std::pair<int, int> result;
        for (IRBase& node : *block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;
            if (isBarrierSignal(*inst)) ++result.first;
            if (inst->getModifier<SWaitTensorCntData>()) ++result.second;
        }
        return result;
    };

    createGirFencePlacementPass()->run(function, context, analyses);
    EXPECT_EQ(counts(entry), (std::pair{0, 0}));
    EXPECT_EQ(counts(first), (std::pair{1, 0}));
    EXPECT_EQ(counts(merge), (std::pair{0, 0}));

    insertGirFrameWaits(function, context, analyses);
    EXPECT_EQ(counts(entry), (std::pair{0, 0}));
    EXPECT_EQ(counts(first), (std::pair{1, 1}));
    EXPECT_EQ(counts(merge), (std::pair{0, 0}));

    std::vector<int> firstWaits;
    for (IRBase& node : *first)
        if (auto* inst = dyn_cast<StinkyInstruction>(&node))
            if (const auto* wait = inst->getModifier<SWaitTensorCntData>())
                firstWaits.push_back(wait->tlcnt);
    EXPECT_EQ(firstWaits, (std::vector<int>{1}));
}

// The wait for the later store retires the earlier one as well, so the second read's own fence has
// no wait. The first fence takes that RAW over; were it only dropped, the cut would put the second
// fence back every round and the pass would refuse the kernel.
TEST(GirFrameAnalysisTest, AnLdsRawAnEarlierFenceWaitedForMovesToThatFence) {
    constexpr GfxArchID arch = GfxArchID::Gfx1250;
    Function function("lds_raw_handover");
    setFunctionArch(function, arch);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");
    const auto access = [](uint64_t id, bool isWrite, int operand) {
        return GirActionData{
            id, 0, GirActionKind::Ds, {GirAccessData{isWrite, operand, 1, -1, 0, 0, true}}};
    };
    createDSWriteInBlock(block, arch, 0, 4)->addModifier<GirActionData>(access(0, true, 1));
    createDSWriteInBlock(block, arch, 0, 8)->addModifier<GirActionData>(access(1, true, 0));
    StinkyInstruction* firstRead = createDsReadB128InBlock(block, arch, 12, 0);
    firstRead->addModifier<GirActionData>(access(2, false, 0));
    StinkyInstruction* secondRead = createDsReadB128InBlock(block, arch, 16, 0);
    secondRead->addModifier<GirActionData>(access(3, false, 1));
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    EXPECT_EQ(context.getKernelRejection(), "");
    insertGirFrameWaits(function, context, analyses);

    // One fence, ahead of the first read, whose dscnt covers both stores.
    std::vector<std::string> order;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (const auto* wait = inst->getModifier<SWaitCntData>(); wait && wait->dlcnt >= 0)
            order.push_back("dscnt " + std::to_string(wait->dlcnt));
        if (isBarrierSignal(*inst)) order.push_back("fence");
        if (inst == firstRead) order.push_back("first");
        if (inst == secondRead) order.push_back("second");
    }
    EXPECT_EQ(order, (std::vector<std::string>{"dscnt 0", "fence", "first", "second"}));
}

TEST(GirFrameAnalysisTest, UnwaitedRawOwnershipDropsFromWarFence) {
    Function function("raw_to_war_fence");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* firstReadA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    firstReadA->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* readB = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* secondReadA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 8, 28);
    secondReadA->addModifier<GirActionData>(
        GirActionData{3, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{4, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    std::vector<std::string> stamps;
    int tensorWaits = 0;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (isBarrierWait(*inst)) {
            const auto* comment = inst->getModifier<CommentData>();
            ASSERT_NE(comment, nullptr);
            stamps.push_back(comment->comment);
        }
        tensorWaits += inst->getModifier<SWaitTensorCntData>() != nullptr;
    }
    EXPECT_EQ(stamps, (std::vector<std::string>{"GIR fence (RAW)", "GIR fence (WAR)"}));
    EXPECT_EQ(tensorWaits, 1);
}

TEST(GirFrameAnalysisTest, EarlyRawFenceDoesNotStealSameTripWarDeadline) {
    Function function("early_raw_same_trip_war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* readB = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* readA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    createDsReadB128InBlock(block, GfxArchID::Gfx1250, 8, 28);
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{3, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    std::vector<StinkyInstruction*> instructions;
    for (IRBase& node : *block)
        if (auto* inst = dyn_cast<StinkyInstruction>(&node)) instructions.push_back(inst);

    std::vector<std::string> stamps;
    int warWait = -1;
    for (size_t i = 0; i < instructions.size(); ++i) {
        if (!isBarrierWait(*instructions[i])) continue;
        const auto* stamp = instructions[i]->getModifier<CommentData>();
        ASSERT_NE(stamp, nullptr);
        stamps.push_back(stamp->comment);
        if (stamp->comment != "GIR fence (WAR)") continue;
        for (size_t j = i; j-- > 0;) {
            if (const auto* wait = instructions[j]->getModifier<SWaitCntData>()) {
                warWait = wait->dlcnt;
                break;
            }
            if (!isBarrierSignal(*instructions[j])) break;
        }
    }
    EXPECT_EQ(stamps, (std::vector<std::string>{"GIR fence (RAW)", "GIR fence (WAR)"}));
    EXPECT_EQ(warWait, 2);
}

TEST(GirFrameAnalysisTest, RawFenceReusesWarWhenDscntIsUnchanged) {
    Function function("raw_reuses_free_war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* readB = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
    StinkyInstruction* existingWait =
        builder.create(getMCIDByUOp(GFX::s_wait_dscnt, GfxArchID::Gfx1250));
    existingWait->addSrcReg(StinkyRegister(0));
    SWaitCntData waitData;
    waitData.dlcnt = 0;
    existingWait->addModifier<SWaitCntData>(waitData);
    StinkyInstruction* readA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    std::vector<std::string> stamps;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst || !isBarrierWait(*inst)) continue;
        const auto* stamp = inst->getModifier<CommentData>();
        ASSERT_NE(stamp, nullptr);
        stamps.push_back(stamp->comment);
    }
    EXPECT_EQ(stamps, (std::vector<std::string>{"GIR fence (RAW,WAR)"}));
}

TEST(GirFrameAnalysisTest, EarlyRawFenceDoesNotOwnAnOlderWar) {
    Function function("early_raw_late_war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("loop");
    function.addEdge(block, block);

    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, true}}});
    StinkyInstruction* readA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Tensor, {GirAccessData{true, 1, 2, 0, 0, -1, true}}});
    StinkyInstruction* readB = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Ds, {GirAccessData{false, 1, 2, 0, 1, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    std::vector<std::string> stamps;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst || !isBarrierWait(*inst)) continue;
        const auto* comment = inst->getModifier<CommentData>();
        ASSERT_NE(comment, nullptr);
        stamps.push_back(comment->comment);
    }
    std::sort(stamps.begin(), stamps.end());
    // `readB` names the generation `copyB` does NOT write, so nothing ever reads copyB's slot and
    // its loop-carried WAW stands.  The point is the WAR: it keeps a fence of its own.  The RAW
    // and the WAW stand apart too now that no WMMA-distance merge folds nearby fences.
    EXPECT_EQ(stamps,
              (std::vector<std::string>{"GIR fence (RAW)", "GIR fence (WAR)", "GIR fence (WAW)"}));
}

TEST(GirFrameAnalysisTest, UnwaitedRawRemovalReclosesWarCut) {
    Function function("raw_marker_cuts_branch_war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* first = function.createBasicBlock("first");
    BasicBlock* merge = function.createBasicBlock("merge");
    BasicBlock* left = function.createBasicBlock("left");
    BasicBlock* right = function.createBasicBlock("right");
    BasicBlock* join = function.createBasicBlock("join");
    function.addEdge(entry, first);
    function.addEdge(first, merge);
    function.addEdge(merge, left);
    function.addEdge(merge, right);
    function.addEdge(left, join);
    function.addEdge(right, join);

    StinkyInstruction* copyA = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* filler = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 32, 40);
    filler->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Tensor, {GirAccessData{true, 2, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyY = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 48, 56);
    copyY->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Tensor, {GirAccessData{true, 3, 1, -1, 0, 0, true}}});

    StinkyInstruction* readB = createDsReadB128InBlock(first, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{4, 4, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* readX = createDsReadB128InBlock(merge, GfxArchID::Gfx1250, 8, 28);
    readX->addModifier<GirActionData>(
        GirActionData{5, 5, GirActionKind::Ds, {GirAccessData{false, 4, 1, -1, 0, 0, true}}});
    StinkyInstruction* readA = createDsReadB128InBlock(merge, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{6, 6, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* readY = createDsReadB128InBlock(right, GfxArchID::Gfx1250, 12, 32);
    readY->addModifier<GirActionData>(
        GirActionData{7, 7, GirActionKind::Ds, {GirAccessData{false, 3, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyX = createTensorLoadInBlock(join, GfxArchID::Gfx1250, 64, 72);
    copyX->addModifier<GirActionData>(
        GirActionData{8, 8, GirActionKind::Tensor, {GirAccessData{true, 4, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const size_t before = waitcnt::girPlannerWork().spanQueries;
    createGirFencePlacementPass()->run(function, context, analyses);
    // The waits settle the retired RAW in one round, and no candidate is left to rank by the issues
    // a span holds.
    EXPECT_EQ(waitcnt::girPlannerWork().spanQueries - before, 0u);
    insertGirFrameWaits(function, context, analyses);

    const auto stampsIn = [](BasicBlock* block) {
        std::vector<std::string> result;
        for (IRBase& node : *block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst || !isBarrierWait(*inst)) continue;
            const auto* comment = inst->getModifier<CommentData>();
            if (comment) result.push_back(comment->comment);
        }
        return result;
    };
    EXPECT_EQ(stampsIn(first), (std::vector<std::string>{"GIR fence (RAW)"}));
    EXPECT_TRUE(stampsIn(merge).empty());
    EXPECT_TRUE(stampsIn(left).empty());
    EXPECT_EQ(stampsIn(right), (std::vector<std::string>{"GIR fence (RAW)"}));
    EXPECT_EQ(stampsIn(join), (std::vector<std::string>{"GIR fence (WAR)"}));

    StinkyInstruction* beforeCopyX = nullptr;
    for (IRBase& node : *join) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == copyX) break;
        beforeCopyX = inst;
    }
    ASSERT_NE(beforeCopyX, nullptr);
    EXPECT_TRUE(isBarrierWait(*beforeCopyX));
}

/// The wait at the first read lands both fills, so the second read's fence owns no wait. A barrier
/// the code already had stands between the two, but nothing says that it waits, so it may not take
/// the second read's RAW over.
TEST(GirFrameAnalysisTest, ABarrierThatWasThereBeforeTakesNoRawOver) {
    Function function("barrier_between_the_reads");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* first = function.createBasicBlock("first");
    BasicBlock* second = function.createBasicBlock("second");
    function.addEdge(entry, first);
    function.addEdge(first, second);
    for (int fill = 0; fill < 2; ++fill) {
        StinkyInstruction* copy = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 16 * fill, 40);
        copy->addModifier<GirActionData>(
            GirActionData{static_cast<uint64_t>(fill),
                          static_cast<uint64_t>(fill),
                          GirActionKind::Tensor,
                          {GirAccessData{true, fill, 1, -1, 0, 0, true}}});
    }
    StinkyInstruction* readLast = createDsReadB128InBlock(first, GfxArchID::Gfx1250, 4, 24);
    readLast->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    AsmIRBuilder builder(*first, GfxArchID::Gfx1250);
    builder.create(getMCIDByUOp(GFX::s_barrier_signal, GfxArchID::Gfx1250))
        ->addSrcReg(StinkyRegister(-1));
    builder.create(getMCIDByUOp(GFX::s_barrier_wait, GfxArchID::Gfx1250))
        ->addSrcReg(StinkyRegister(-1));
    StinkyInstruction* readFirst = createDsReadB128InBlock(second, GfxArchID::Gfx1250, 0, 20);
    readFirst->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    EXPECT_EQ(context.getKernelRejection(), "");
}

TEST(GirFrameAnalysisTest, CoLocatedRawsShareOneFence) {
    Function function("colocated_raws");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* first = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    first->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* second = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    second->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(GirActionData{
        2,
        0,
        GirActionKind::Ds,
        {GirAccessData{false, 0, 1, -1, 0, 0, true}, GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    int signals = 0;
    int tensorWaits = 0;
    const CommentData* stamp = nullptr;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        signals += isBarrierSignal(*inst);
        tensorWaits += inst->getModifier<SWaitTensorCntData>() != nullptr;
        if (isBarrierWait(*inst)) stamp = inst->getModifier<CommentData>();
    }
    EXPECT_EQ(signals, 1);
    EXPECT_EQ(tensorWaits, 1);
    ASSERT_NE(stamp, nullptr);
    EXPECT_EQ(stamp->comment, "GIR fence (RAW)");
}

TEST(GirFrameAnalysisTest, DistinctHazardDeadlinesKeepSeparateFenceKinds) {
    Function function("stamped_fence");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* firstCopyC = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    firstCopyC->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 2, 1, -1, 0, 0, true}}});
    StinkyInstruction* readB = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* readA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{3, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 32, 40);
    copyB->addModifier<GirActionData>(
        GirActionData{4, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* secondCopyC = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 48, 56);
    secondCopyC->addModifier<GirActionData>(
        GirActionData{5, 0, GirActionKind::Tensor, {GirAccessData{true, 2, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    std::set<GirHazardKind> kinds;
    for (const GirFrameHazard& hazard : hazards.hazards)
        if (hazard.crossAgent) kinds.insert(hazard.kind);
    EXPECT_EQ(kinds, (std::set{GirHazardKind::RAW, GirHazardKind::WAR, GirHazardKind::WAW}));

    createGirFencePlacementPass()->run(function, context, analyses);

    std::vector<std::string> stamps;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (!isBarrierWait(*inst)) continue;
        const auto* stamp = inst->getModifier<CommentData>();
        ASSERT_NE(stamp, nullptr);
        stamps.push_back(stamp->comment);
    }
    EXPECT_EQ(stamps,
              (std::vector<std::string>{"GIR fence (RAW)", "GIR fence (WAR)", "GIR fence (WAW)"}));
}

TEST(GirFrameAnalysisTest, DistinctWarStorageKeepsSeparateBarriers) {
    Function function("merge_war_fences");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* readA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* readB = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{3, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);

    std::vector<std::string> stamps;
    std::vector<StinkyInstruction*> instructionsAfterWait;
    bool sawWait = false;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (isBarrierWait(*inst)) {
            const auto* stamp = inst->getModifier<CommentData>();
            ASSERT_NE(stamp, nullptr);
            stamps.push_back(stamp->comment);
            sawWait = true;
        } else if (sawWait) {
            instructionsAfterWait.push_back(inst);
            sawWait = false;
        }
    }
    EXPECT_EQ(stamps, (std::vector<std::string>{"GIR fence (WAR)", "GIR fence (WAR)"}));
    EXPECT_EQ(instructionsAfterWait, (std::vector<StinkyInstruction*>{copyA, copyB}));
}

TEST(GirFrameAnalysisTest, WarWaitRetainsYoungerReadsOfDifferentStorage) {
    Function function("war_storage_rank");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* readA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    for (int i = 0; i < 16; ++i) {
        StinkyInstruction* readB =
            createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4 + i * 4, 24);
        readB->addModifier<GirActionData>(
            GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    }
    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    std::vector<StinkyInstruction*> instructions;
    for (IRBase& node : *block)
        if (auto* inst = dyn_cast<StinkyInstruction>(&node)) instructions.push_back(inst);

    std::vector<int> warWaits;
    for (size_t i = 0; i < instructions.size(); ++i) {
        if (!isBarrierWait(*instructions[i])) continue;
        const auto* stamp = instructions[i]->getModifier<CommentData>();
        if (!stamp || stamp->comment != "GIR fence (WAR)") continue;
        int waitValue = -1;
        for (size_t j = i; j-- > 0;) {
            if (const auto* wait = instructions[j]->getModifier<SWaitCntData>()) {
                waitValue = wait->dlcnt;
                break;
            }
            if (!isBarrierSignal(*instructions[j])) break;
        }
        warWaits.push_back(waitValue);
    }
    EXPECT_EQ(warWaits, (std::vector<int>{16, 0}));
}

TEST(GirFrameAnalysisTest, TensorIssueKeepsWarBarriersSeparate) {
    Function function("split_war_fences");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* readA = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    readA->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyA = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copyA->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* readB = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    readB->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, true}}});
    StinkyInstruction* copyB = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    copyB->addModifier<GirActionData>(
        GirActionData{3, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFencePlacementPass()->run(function, context, analyses);

    int signals = 0;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst && isBarrierSignal(*inst)) ++signals;
    }
    EXPECT_EQ(signals, 2);
}

// Only wave 0 signals the cluster barrier, so a wave past it can still find another one reading: a
// fence has to stand between the read and the fill. An all-wave barrier already is that fence.
TEST(GirFrameAnalysisTest, AClusterBarrierDoesNotFenceTheWavesOfAWorkgroup) {
    for (const int id : {-3, -1}) {
        Function function("standing_barrier");
        setFunctionArch(function, GfxArchID::Gfx1250);
        setFunctionNumWaves(function, 2);
        BasicBlock* block = function.createBasicBlock("entry");
        createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20)
            ->addModifier<GirActionData>(GirActionData{
                0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
        AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
        builder.create(getMCIDByUOp(GFX::s_barrier_signal, GfxArchID::Gfx1250))
            ->addSrcReg(StinkyRegister(id));
        builder.create(getMCIDByUOp(GFX::s_barrier_wait, GfxArchID::Gfx1250))
            ->addSrcReg(StinkyRegister(id));
        createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8)
            ->addModifier<GirActionData>(GirActionData{
                1, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
        function.setStringMetaData(kGirFrameContractKey, kFenceContract);

        PassContext context;
        context.setGemmTileConfig(function.getGemmTileConfig());
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        createGirFencePlacementPass()->run(function, context, analyses);

        int workgroupWaits = 0;
        for (IRBase& node : *block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            workgroupWaits += inst && isBarrierWait(*inst) && isSplitBarrierAllWave(*inst);
        }
        EXPECT_EQ(workgroupWaits, 1) << "barrier id " << id;
    }
}

// The join holds no action, so both paths into it stand there in the frame of the block before: the
// frame moves on only in the fill's block. The fill overwrites what the entry read along the path
// through `turn` alone, and the wait plan must not look for that hazard on the other one.
TEST(GirFrameAnalysisTest, AFenceInAnActionlessJoinServesOnlyThePathOfItsHazard) {
    Function function("actionless_join");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* turn = function.createBasicBlock("turn");
    BasicBlock* join = function.createBasicBlock("join");
    BasicBlock* fill = function.createBasicBlock("fill");
    function.addEdge(entry, turn);
    function.addEdge(entry, join);
    function.addEdge(turn, turn);
    function.addEdge(turn, join);
    function.addEdge(join, fill);

    createDsReadB128InBlock(entry, GfxArchID::Gfx1250, 0, 20)
        ->addModifier<GirActionData>(
            GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 1, -1, true}}});
    AsmIRBuilder(*turn, GfxArchID::Gfx1250)
        .createFence()
        ->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Other, {}});
    AsmIRBuilder joinBuilder(*join, GfxArchID::Gfx1250);
    StinkyInstruction* signal =
        joinBuilder.create(getMCIDByUOp(GFX::s_barrier_signal, GfxArchID::Gfx1250));
    signal->addSrcReg(StinkyRegister(-1));
    joinBuilder.create(getMCIDByUOp(GFX::s_barrier_wait, GfxArchID::Gfx1250))
        ->addSrcReg(StinkyRegister(-1));
    createTensorLoadInBlock(fill, GfxArchID::Gfx1250, 0, 8)
        ->addModifier<GirActionData>(GirActionData{
            2, 2, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey,
                               "gir-frame-contract\n"
                               "gen 0  ring=2 entry=0\n"
                               "incoming  dst=1 src=0 gen=0 value=0 relative=1\n"
                               "incoming  dst=1 src=1 gen=0 value=1 relative=1\n"
                               "incoming  dst=2 src=0 gen=0 value=0 relative=1\n"
                               "incoming  dst=2 src=1 gen=0 value=1 relative=1\n");

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    ASSERT_EQ(analyses.getResult<GirFrameHazardAnalysis>(function).hazards.size(), 1u);
    insertGirFrameWaits(function, context, analyses);

    bool drained = false;
    for (IRBase& node : *join) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == signal) break;
        drained |= inst && inst->getModifier<SWaitCntData>() != nullptr;
    }
    EXPECT_TRUE(drained);
}

TEST(GirFrameAnalysisTest, HazardBecomesAnOrdinaryDagEdge) {
    Function function("dag");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");
    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);

    dag::RegionDAG graph = dag::buildRegisterDependencyDAG({copy, read});
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards.push_back(
        {GirHazardKind::RAW, copy, read, 0, 1, GirFrame{}, GirFrame{}, 0, false, 0, 1});
    dag::addGirFrameHazardEdges(graph, hazards, GirPlanFenceCoverage{},
                                GirFenceWindowConstraints{});

    ASSERT_TRUE(graph.graph[0].contains(1));
    EXPECT_EQ(graph.nodes[0].inDegree, 0u);
    EXPECT_EQ(graph.nodes[1].inDegree, 1u);
}

TEST(GirFrameAnalysisTest, PhysicalSplitFenceSignalAlwaysPrecedesWait) {
    Function function("physical_split_fence");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");
    AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
    StinkyInstruction* signal =
        builder.create(getMCIDByUOp(GFX::s_barrier_signal, GfxArchID::Gfx1250));
    signal->addSrcReg(StinkyRegister(-1));
    StinkyInstruction* filler = createVAddInBlock(block, GfxArchID::Gfx1250, 40, 41, 42);
    StinkyInstruction* wait = builder.create(getMCIDByUOp(GFX::s_barrier_wait, GfxArchID::Gfx1250));
    wait->addSrcReg(StinkyRegister(-1));

    dag::RegionDAG graph = dag::buildRegisterDependencyDAG({signal, filler, wait});
    dag::addGirFrameHazardEdges(graph, GirFrameHazardAnalysis::Result{}, GirPlanFenceCoverage{},
                                GirFenceWindowConstraints{});

    ASSERT_TRUE(graph.graph[0].contains(2));
    EXPECT_EQ(graph.nodes[2].inDegree, 1u);
}

TEST(GirFrameAnalysisTest, FrameSchedulingDoesNotMaterializeLegacyMemoryTokenRegisters) {
    Function function("frame_without_tokens");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");
    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    copy->addModifier<MemTokenData>(MemTokenData{std::vector<int>{7}});
    read->addModifier<MemTokenData>(MemTokenData{std::vector<int>{7}});

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createStinkyBuildImplicitDependencyPass(false)->run(function, context, analyses);

    auto hasLdsRegister = [](const auto& regs) {
        return std::any_of(regs.begin(), regs.end(), [](const StinkyRegister& reg) {
            return reg.isRegister() && reg.reg.type == RegType::LDS;
        });
    };
    EXPECT_FALSE(hasLdsRegister(copy->getSrcRegs()));
    EXPECT_FALSE(hasLdsRegister(copy->getDestRegs()));
    EXPECT_FALSE(hasLdsRegister(read->getSrcRegs()));
    EXPECT_FALSE(hasLdsRegister(read->getDestRegs()));
}

TEST(GirFrameAnalysisTest, OnlyAStatedSingleWaveDropsTheCrossAgentHazards) {
    // A kernel without a matrix instruction has no wave group, so its NumWaves is 0 although its
    // workgroup can hold several waves. Taking that for one wave would leave it without fences.
    const auto crossAgentHazards = [](uint32_t numWaves) {
        Function function("wave_count");
        setFunctionArch(function, GfxArchID::Gfx1250);
        setFunctionNumWaves(function, numWaves);
        BasicBlock* loop = function.createBasicBlock("loop");
        function.addEdge(loop, loop);
        StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
        read->addModifier<GirActionData>(
            GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
        StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
        copy->addModifier<GirActionData>(GirActionData{
            1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 1, -1, true}}});
        function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function).hazards;
        EXPECT_FALSE(hazards.empty());
        return std::count_if(hazards.begin(), hazards.end(),
                             [](const GirFrameHazard& hazard) { return hazard.crossAgent; });
    };
    EXPECT_GT(crossAgentHazards(2), 0);
    EXPECT_EQ(crossAgentHazards(0), crossAgentHazards(2));
    EXPECT_EQ(crossAgentHazards(1), 0);
}

TEST(GirFrameAnalysisTest, RedundantWaitsOfAnUnrolledLoopAreRelaxedTogether) {
    // Every read of the loop asks for the fill, and the wait at the first one answers them all.
    constexpr int kReads = 16;
    Function function("relax");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);
    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, false}}});
    std::vector<const StinkyInstruction*> reads;
    for (int i = 0; i < kReads; ++i) {
        StinkyInstruction* read =
            createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 4 * i, 4 * kReads);
        const uint64_t action = i + 1;
        read->addModifier<GirActionData>(GirActionData{
            action, action, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
        reads.push_back(read);
    }
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const size_t before = waitcnt::girPlannerWork().simulations;
    insertGirFrameWaits(function, context, analyses);
    // Two evaluations settle the waits and a third takes the redundant ones away, however many
    // reads there are.
    EXPECT_EQ(waitcnt::girPlannerWork().simulations - before, 3u);

    int tensorWaits = 0;
    const StinkyInstruction* previous = nullptr;
    for (IRBase& node : *loop) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (inst == reads.front()) {
            ASSERT_NE(previous, nullptr);
            EXPECT_TRUE(previous->is(InstFlag::IF_WaitTensorCnt));
        }
        tensorWaits += inst->is(InstFlag::IF_WaitTensorCnt);
        previous = inst;
    }
    EXPECT_EQ(tensorWaits, 1);
}

TEST(GirFrameAnalysisTest, FrameWaitPassInsertsTensorWaitAtTaggedConsumer) {
    Function function("wait");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);
    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, false}}});
    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const waitcnt::GirPlannerWork before = waitcnt::girPlannerWork();
    insertGirFrameWaits(function, context, analyses);
    // One evaluation finds the wait and one confirms it. Evaluating the settled decisions again
    // would only cost compile time.
    EXPECT_EQ(waitcnt::girPlannerWork().simulations - before.simulations, 2u);
    // Both walk the loop, which is read once: only the decisions differ between them.
    EXPECT_EQ(waitcnt::girPlannerWork().blockScans - before.blockScans, 1u);
    // Each asks the same four questions. No path answers one later than at the hazard's own
    // distance, so only the first evaluation looks past it.
    EXPECT_EQ(waitcnt::girPlannerWork().walks - before.walks, 8u);
    EXPECT_EQ(waitcnt::girPlannerWork().detourWalks - before.detourWalks, 4u);

    StinkyInstruction* beforeRead = nullptr;
    for (IRBase& node : *loop) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == read) break;
        beforeRead = inst;
    }
    ASSERT_NE(beforeRead, nullptr);
    const auto* wait = beforeRead->getModifier<SWaitTensorCntData>();
    ASSERT_NE(wait, nullptr);
    EXPECT_GE(wait->tlcnt, 0);
}

TEST(GirFrameAnalysisTest, JoinIgnoresAbsentPathWithoutInventingPromotion) {
    Function function("diamond");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* producing = function.createBasicBlock("producing");
    BasicBlock* empty = function.createBasicBlock("empty");
    BasicBlock* join = function.createBasicBlock("join");
    function.addEdge(entry, producing);
    function.addEdge(entry, empty);
    function.addEdge(producing, join);
    function.addEdge(empty, join);

    StinkyInstruction* copy = createTensorLoadInBlock(producing, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
    StinkyInstruction* read = createDsReadB128InBlock(join, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    function.setStringMetaData(kGirFrameContractKey, kDiamondContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    bool producingWait = false;
    for (IRBase& node : *producing) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        producingWait |= inst && inst->getModifier<SWaitTensorCntData>();
    }
    bool joinWait = false;
    for (IRBase& node : *join) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        joinWait |= inst && inst->getModifier<SWaitTensorCntData>();
    }
    EXPECT_FALSE(producingWait);
    EXPECT_TRUE(joinWait);
}

TEST(GirFrameAnalysisTest, FrameWarRetiresVacatingDsRead) {
    Function function("war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
    function.setStringMetaData(kGirFrameContractKey, kWarContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    StinkyInstruction* beforeCopy = nullptr;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == copy) break;
        beforeCopy = inst;
    }
    ASSERT_NE(beforeCopy, nullptr);
    const auto* wait = beforeCopy->getModifier<SWaitCntData>();
    ASSERT_NE(wait, nullptr);
    EXPECT_GE(wait->dlcnt, 0);
}

TEST(GirFrameAnalysisTest, FrameWaitReconcilesGenericDscntStream) {
    Function function("war_reconciles_generic_wait");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});

    // The frame WAR adds dscnt 0 before `copy`. Two later issues make the counter bound 2, so a
    // generic dscnt 63 cannot change hardware state. After two more issues, dscnt 1 still tightens
    // the bound and must remain.
    createDsReadB128InBlock(block, GfxArchID::Gfx1250, 32, 20);
    createDsReadB128InBlock(block, GfxArchID::Gfx1250, 36, 20);
    AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
    auto addWait = [&](int keep) {
        StinkyInstruction* wait =
            builder.create(getMCIDByUOp(GFX::s_wait_dscnt, GfxArchID::Gfx1250));
        wait->addSrcReg(StinkyRegister(keep));
        SWaitCntData data;
        data.dlcnt = keep;
        wait->addModifier<SWaitCntData>(data);
    };
    addWait(63);
    createDsReadB128InBlock(block, GfxArchID::Gfx1250, 40, 20);
    createDsReadB128InBlock(block, GfxArchID::Gfx1250, 44, 20);
    addWait(1);
    function.setStringMetaData(kGirFrameContractKey, kWarContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    std::vector<int> waits;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst || inst->getUnifiedOpcode() != GFX::s_wait_dscnt) continue;
        ASSERT_FALSE(inst->getSrcRegs().empty());
        waits.push_back(inst->getSrcRegs().front().getLiteralInt());
    }
    EXPECT_EQ(waits, (std::vector<int>{0, 1}));
}

namespace {
/// Every wait the region emits, in order, as (opcode, count).
std::vector<std::pair<unsigned, int>> warWaitStream(bool merged) {
    Function function(merged ? "war_merged_wait_pass" : "war_separate_wait_passes");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
    createDsReadB128InBlock(block, GfxArchID::Gfx1250, 32, 20);
    function.setStringMetaData(kGirFrameContractKey, kWarContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    WaitCntInsertionOptions options;
    options.disableTensorcntInsertion = true;
    options.girFrameWaits = merged;
    analyses.invalidate(
        function, createStinkyWaitCntInsertionPass(options)->run(function, context, analyses));
    if (!merged) insertGirFrameWaits(function, context, analyses);

    std::vector<std::pair<unsigned, int>> waits;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst || inst->getSrcRegs().empty()) continue;
        if (!isWaitCnt(*inst) && !inst->is(InstFlag::IF_WaitTensorCnt)) continue;
        waits.emplace_back(inst->getUnifiedOpcode(), inst->getSrcRegs().front().getLiteralInt());
    }
    return waits;
}
}  // namespace

TEST(GirFrameAnalysisTest, MergedWaitPassMatchesGenericThenFramePasses) {
    const auto merged = warWaitStream(/*merged=*/true);
    EXPECT_FALSE(merged.empty());
    EXPECT_EQ(merged, warWaitStream(/*merged=*/false));
}

TEST(GirFrameAnalysisTest, SameTripRingAliasWarDrainsBeforeOverwrite) {
    Function function("same_trip_ring_alias_war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 1);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);

    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 2, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);

    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    auto war = std::find_if(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::WAR && hazard.producer == read &&
                   hazard.consumer == copy && hazard.gap == 0 && !hazard.crossAgent;
        });
    ASSERT_NE(war, hazards.hazards.end());

    createGirFencePlacementPass()->run(function, context, analyses);
    EXPECT_TRUE(std::none_of(loop->begin(), loop->end(), [](IRBase& node) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        return inst && isBarrier(*inst);
    }));

    insertGirFrameWaits(function, context, analyses);
    StinkyInstruction* beforeCopy = nullptr;
    for (IRBase& node : *loop) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == copy) break;
        beforeCopy = inst;
    }
    ASSERT_NE(beforeCopy, nullptr);
    const auto* wait = beforeCopy->getModifier<SWaitCntData>();
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->dlcnt, 0);
}

TEST(GirFrameAnalysisTest, CrossAgentRingAliasWarDrainsBeforeBarrier) {
    Function function("multi_wave_ring_alias_war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);

    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
    createVAddInBlock(loop, GfxArchID::Gfx1250, 40, 41, 42);
    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 2, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    auto war = std::find_if(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::WAR && hazard.producer == read &&
                   hazard.consumer == copy && hazard.gap == 0 && hazard.crossAgent;
        });
    ASSERT_NE(war, hazards.hazards.end());

    createGirFencePlacementPass()->run(function, context, analyses);
    createStinkyBuildImplicitDependencyPass()->run(function, context, analyses);
    createStinkyDAGSchedulerPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);

    std::vector<StinkyInstruction*> instructions;
    for (IRBase& node : *loop)
        if (auto* inst = dyn_cast<StinkyInstruction>(&node)) instructions.push_back(inst);

    bool allWarSignalsDrained = true;
    bool allWarPairsTokenized = true;
    int warSignals = 0;
    size_t pendingSignal = instructions.size();
    for (size_t i = 0; i < instructions.size(); ++i) {
        if (isBarrierSignal(*instructions[i]) && isSplitBarrierAllWave(*instructions[i])) {
            pendingSignal = i;
            continue;
        }
        if (!isBarrierWait(*instructions[i]) || !isSplitBarrierAllWave(*instructions[i]) ||
            pendingSignal == instructions.size()) {
            if (isBarrier(*instructions[i])) pendingSignal = instructions.size();
            continue;
        }
        const size_t signalIndex = pendingSignal;
        pendingSignal = instructions.size();
        const auto* stamp = instructions[i]->getModifier<CommentData>();
        if (!stamp || stamp->comment.find("WAR") == std::string::npos) continue;
        const auto* signalTokens = instructions[signalIndex]->getModifier<MemTokenData>();
        const auto* waitTokens = instructions[i]->getModifier<MemTokenData>();
        allWarPairsTokenized &= signalTokens && waitTokens && !signalTokens->tokens.empty() &&
                                signalTokens->tokens == waitTokens->tokens;
        if (signalTokens && waitTokens) {
            const auto hasLdsToken = [](const std::vector<StinkyRegister>& registers, int token) {
                return std::any_of(registers.begin(), registers.end(), [&](const auto& reg) {
                    return reg.isRegister() && reg.reg.type == RegType::LDS &&
                           reg.reg.idx == static_cast<uint32_t>(token);
                });
            };
            for (int token : signalTokens->tokens) {
                allWarPairsTokenized &= hasLdsToken(instructions[signalIndex]->getSrcRegs(), token);
                allWarPairsTokenized &=
                    hasLdsToken(instructions[signalIndex]->getDestRegs(), token);
                allWarPairsTokenized &= hasLdsToken(instructions[i]->getSrcRegs(), token);
                allWarPairsTokenized &= hasLdsToken(instructions[i]->getDestRegs(), token);
            }
        }
        const auto* wait =
            signalIndex > 0 ? instructions[signalIndex - 1]->getModifier<SWaitCntData>() : nullptr;
        allWarSignalsDrained &= wait && wait->dlcnt == 0;
        ++warSignals;
    }
    EXPECT_GT(warSignals, 0);
    EXPECT_TRUE(allWarPairsTokenized);
    EXPECT_TRUE(allWarSignalsDrained);
}

// The read is late in one trip and the overwriting copy is at the next trip's head. The enclosing
// fence is at the predecessor tail, one frame edge before the consumer; reusing the consumer gap
// for its counter walk skips this occurrence and silently emits no DS drain.
TEST(GirFrameAnalysisTest, LoopCarriedWarDrainsAtPredecessorTailFence) {
    Function function("loop_carried_war_tail_fence");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);

    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 2, -1, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 1, -1, true}}});
    AsmIRBuilder builder(*loop, GfxArchID::Gfx1250);
    StinkyInstruction* fence = builder.createFence();
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    EXPECT_EQ(frames.occurrences.size(), 4u);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    auto war = std::find_if(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::WAR && hazard.producer == read &&
                   hazard.consumer == copy && hazard.crossAgent;
        });
    ASSERT_NE(war, hazards.hazards.end());
    EXPECT_EQ(war->gap, 1);

    insertGirFrameWaits(function, context, analyses);

    const SWaitCntData* dsWait = nullptr;
    for (IRBase& node : *loop) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == fence) break;
        if (inst) {
            if (const auto* wait = inst->getModifier<SWaitCntData>()) dsWait = wait;
        }
    }
    ASSERT_NE(dsWait, nullptr);
    EXPECT_EQ(dsWait->dlcnt, 0);
}

TEST(GirFrameAnalysisTest, EntryAndBackedgeWarUseDifferentFences) {
    Function function("entry_and_backedge_war");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(entry, loop);
    function.addEdge(loop, loop);

    StinkyInstruction* entryRead = createDsReadB128InBlock(entry, GfxArchID::Gfx1250, 0, 20);
    entryRead->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
    AsmIRBuilder entryBuilder(*entry, GfxArchID::Gfx1250);
    StinkyInstruction* entryFence = entryBuilder.createFence();

    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, true}}});
    StinkyInstruction* loopRead = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 4, 24);
    loopRead->addModifier<GirActionData>(
        GirActionData{2, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 1, -1, true}}});
    AsmIRBuilder loopBuilder(*loop, GfxArchID::Gfx1250);
    StinkyInstruction* tailFence = loopBuilder.createFence();
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);
    const auto drainBefore = [](BasicBlock* block, const StinkyInstruction* anchor) {
        const SWaitCntData* result = nullptr;
        for (IRBase& node : *block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == anchor) break;
            if (inst && inst->getModifier<SWaitCntData>())
                result = inst->getModifier<SWaitCntData>();
        }
        return result;
    };
    const SWaitCntData* entryDrain = drainBefore(entry, entryFence);
    const SWaitCntData* tailDrain = drainBefore(loop, tailFence);
    ASSERT_NE(entryDrain, nullptr);
    ASSERT_NE(tailDrain, nullptr);
    EXPECT_EQ(entryDrain->dlcnt, 0);
    EXPECT_EQ(tailDrain->dlcnt, 0);
}

TEST(GirFrameAnalysisTest, LoopWrapStillUsesUnreducedGenerationSpan) {
    Function function("loop_wrap_generation_span");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);

    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 2, -1, false}}});
    StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    auto raw = std::find_if(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::RAW && hazard.producer == copy &&
                   hazard.consumer == read && hazard.gap == 2;
        });
    EXPECT_NE(raw, hazards.hazards.end());
}

/// The test above at EVERY ring depth: the write that next refills the slab the read took is
/// `-span mod ring` nodes on -- a whole lap at ring 2, one node at ring 3, two at ring 4. The
/// depth is a number the contract states, so imposing the unreduced span assumes one.
TEST(GirFrameAnalysisTest, LoopWrapKeepsTheNodeDistanceAtEveryRingDepth) {
    for (int ring = 2; ring <= 6; ++ring) {
        const int span = 2;
        // The next refill of that slab, in nodes: a whole lap when the generations land together.
        const int expected = (ring - span % ring) % ring == 0 ? ring : (ring - span % ring) % ring;
        Function function("loop_wrap_ring_" + std::to_string(ring));
        setFunctionArch(function, GfxArchID::Gfx1250);
        BasicBlock* loop = function.createBasicBlock("loop");
        function.addEdge(loop, loop);

        StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
        read->addModifier<GirActionData>(GirActionData{
            0, 0, GirActionKind::Ds, {GirAccessData{false, 0, ring, 0, span, -1, false}}});
        StinkyInstruction* copy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8);
        copy->addModifier<GirActionData>(GirActionData{
            1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, ring, 0, 0, -1, false}}});
        function.setStringMetaData(
            kGirFrameContractKey, "gir-frame-contract\ngen 0  ring=" + std::to_string(ring) +
                                      " entry=0\nincoming  dst=1 src=1 gen=0 value=1 relative=1\n");

        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
        const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
        auto raw = std::find_if(hazards.hazards.begin(), hazards.hazards.end(),
                                [&](const GirFrameHazard& hazard) {
                                    return hazard.kind == GirHazardKind::RAW &&
                                           hazard.producer == copy && hazard.consumer == read;
                                });
        ASSERT_NE(raw, hazards.hazards.end()) << "ring " << ring;
        EXPECT_EQ(raw->gap, expected) << "ring " << ring;
        const GirPlanFenceCoverage plan = buildGirPlanFenceCoverage(frames, hazards);
        EXPECT_TRUE(plan.byHazard[raw - hazards.hazards.begin()].hasHazardPath) << "ring " << ring;
    }
}

TEST(GirFrameAnalysisTest, CrossAgentWaitAnchorsAtVirtualFence) {
    Function function("fence");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");
    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
    StinkyInstruction* fence = builder.createFence();
    fence->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Other, {}});
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    StinkyInstruction* beforeFence = nullptr;
    StinkyInstruction* beforeRead = nullptr;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == fence) beforeFence = beforeRead;
        if (inst == read) break;
        beforeRead = inst;
    }
    ASSERT_NE(beforeFence, nullptr);
    EXPECT_NE(beforeFence->getModifier<SWaitTensorCntData>(), nullptr);
    EXPECT_EQ(beforeRead, fence);
}

TEST(GirFrameAnalysisTest, SingleWaveUsesWaitWithoutWorkgroupBarrier) {
    Function function("single_wave");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 1);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* copy = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    ASSERT_FALSE(hazards.hazards.empty());
    EXPECT_TRUE(std::none_of(hazards.hazards.begin(), hazards.hazards.end(),
                             [](const GirFrameHazard& hazard) { return hazard.crossAgent; }));

    createGirFencePlacementPass()->run(function, context, analyses);
    EXPECT_TRUE(std::none_of(block->begin(), block->end(), [](IRBase& node) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        return inst && isBarrier(*inst);
    }));

    insertGirFrameWaits(function, context, analyses);
    StinkyInstruction* beforeRead = nullptr;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == read) break;
        beforeRead = inst;
    }
    ASSERT_NE(beforeRead, nullptr);
    const auto* wait = beforeRead->getModifier<SWaitTensorCntData>();
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->tlcnt, 0);
}

TEST(GirFrameAnalysisTest, ClonedFenceActionAnchorsWaitOnEachCfgPath) {
    Function function("cloned_fence");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* left = function.createBasicBlock("left");
    BasicBlock* right = function.createBasicBlock("right");
    function.addEdge(entry, left);
    function.addEdge(entry, right);

    StinkyInstruction* copy = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});

    AsmIRBuilder leftBuilder(*left, GfxArchID::Gfx1250);
    StinkyInstruction* leftFence = leftBuilder.createFence();
    leftFence->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Other, {}});
    StinkyInstruction* leftRead = createDsReadB128InBlock(left, GfxArchID::Gfx1250, 0, 20);
    leftRead->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});

    AsmIRBuilder rightBuilder(*right, GfxArchID::Gfx1250);
    StinkyInstruction* rightFence = rightBuilder.createFence();
    rightFence->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Other, {}});
    StinkyInstruction* rightRead = createDsReadB128InBlock(right, GfxArchID::Gfx1250, 0, 20);
    rightRead->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    auto waitImmediatelyBefore = [](BasicBlock* block, StinkyInstruction* anchor) {
        StinkyInstruction* prior = nullptr;
        for (IRBase& node : *block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == anchor) break;
            prior = inst;
        }
        return prior ? prior->getModifier<SWaitTensorCntData>() : nullptr;
    };
    EXPECT_NE(waitImmediatelyBefore(left, leftFence), nullptr);
    EXPECT_NE(waitImmediatelyBefore(right, rightFence), nullptr);
}

TEST(GirFrameAnalysisTest, EntrancePhiSurvivesUntaggedScaffoldBlocks) {
    Function function("entrance_phi");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* bypass = function.createBasicBlock("bypass");
    BasicBlock* loop = function.createBasicBlock("loop");
    BasicBlock* drain = function.createBasicBlock("drain");
    function.addEdge(entry, bypass);
    function.addEdge(entry, loop);
    function.addEdge(bypass, drain);
    function.addEdge(loop, loop);
    function.addEdge(loop, drain);

    StinkyInstruction* prologueCopy = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    prologueCopy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, false}}});
    AsmIRBuilder bypassBuilder(*bypass, GfxArchID::Gfx1250);
    bypassBuilder.create(getMCIDByUOp(GFX::s_nop, GfxArchID::Gfx1250));

    StinkyInstruction* loopCopy = createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 16, 24);
    loopCopy->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 1, -1, false}}});
    StinkyInstruction* drainRead = createDsReadB128InBlock(drain, GfxArchID::Gfx1250, 0, 20);
    drainRead->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, -1, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kEntrancePhiContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    ASSERT_EQ(frames.frames(drain).size(), 2u);
    EXPECT_TRUE(std::any_of(frames.frames(drain).begin(), frames.frames(drain).end(),
                            [](const GirFrame& frame) { return frame.phaseOf(0) == 1; }));
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    EXPECT_TRUE(std::any_of(
        hazards.hazards.begin(), hazards.hazards.end(), [&](const GirFrameHazard& hazard) {
            return hazard.kind == GirHazardKind::RAW && hazard.producer == prologueCopy &&
                   hazard.consumer == drainRead;
        }));

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    insertGirFrameWaits(function, context, analyses);
    StinkyInstruction* beforeRead = nullptr;
    for (IRBase& node : *drain) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == drainRead) break;
        beforeRead = inst;
    }
    ASSERT_NE(beforeRead, nullptr);
    EXPECT_NE(beforeRead->getModifier<SWaitTensorCntData>(), nullptr);
}

TEST(GirFrameAnalysisTest, EntranceIdentitySurvivesSamePhaseJoin) {
    Function function("same_phase_join");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* left = function.createBasicBlock("left");
    BasicBlock* right = function.createBasicBlock("right");
    BasicBlock* join = function.createBasicBlock("join");
    BasicBlock* destination = function.createBasicBlock("destination");
    function.addEdge(entry, left);
    function.addEdge(entry, right);
    function.addEdge(left, join);
    function.addEdge(right, join);
    function.addEdge(join, destination);

    AsmIRBuilder leftBuilder(*left, GfxArchID::Gfx1250);
    StinkyInstruction* leftAnchor =
        leftBuilder.create(getMCIDByUOp(GFX::s_nop, GfxArchID::Gfx1250));
    leftAnchor->addModifier<GirActionData>(GirActionData{0, 0, GirActionKind::Other, {}});
    AsmIRBuilder rightBuilder(*right, GfxArchID::Gfx1250);
    StinkyInstruction* rightAnchor =
        rightBuilder.create(getMCIDByUOp(GFX::s_nop, GfxArchID::Gfx1250));
    rightAnchor->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Other, {}});
    AsmIRBuilder joinBuilder(*join, GfxArchID::Gfx1250);
    joinBuilder.create(getMCIDByUOp(GFX::s_nop, GfxArchID::Gfx1250));
    StinkyInstruction* read = createDsReadB128InBlock(destination, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kRingWrapEntranceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    ASSERT_EQ(frames.frames(destination).size(), 2u);
    EXPECT_EQ(frames.frames(destination)[0].phaseOf(0), 0);
    EXPECT_EQ(frames.frames(destination)[1].phaseOf(0), 1);
}

TEST(GirFrameAnalysisTest, PredecessorPromotionRerunsDownstreamCounterflow) {
    Function function("promotion");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* shortPath = function.createBasicBlock("short");
    BasicBlock* fullPath = function.createBasicBlock("full");
    BasicBlock* join = function.createBasicBlock("join");
    function.addEdge(entry, shortPath);
    function.addEdge(entry, fullPath);
    function.addEdge(shortPath, join);
    function.addEdge(fullPath, join);

    StinkyInstruction* mx = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    mx->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 3, 1, -1, 0, 0, false}}});
    StinkyInstruction* a = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 16, 24);
    a->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
    createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 32, 40);
    createTensorLoadInBlock(fullPath, GfxArchID::Gfx1250, 48, 56);
    createTensorLoadInBlock(fullPath, GfxArchID::Gfx1250, 64, 72);
    createTensorLoadInBlock(fullPath, GfxArchID::Gfx1250, 80, 88);

    StinkyInstruction* mxRead = createDsReadB128InBlock(join, GfxArchID::Gfx1250, 0, 20);
    mxRead->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 3, 1, -1, 0, 0, false}}});
    StinkyInstruction* aRead = createDsReadB128InBlock(join, GfxArchID::Gfx1250, 4, 24);
    aRead->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    function.setStringMetaData(kGirFrameContractKey, kPromotionContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    const SWaitTensorCntData* shortWait = nullptr;
    for (IRBase& node : *shortPath) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst && inst->getModifier<SWaitTensorCntData>())
            shortWait = inst->getModifier<SWaitTensorCntData>();
    }
    ASSERT_NE(shortWait, nullptr);
    EXPECT_EQ(shortWait->tlcnt, 1);

    std::vector<int> joinWaits;
    for (IRBase& node : *join) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst && inst->getModifier<SWaitTensorCntData>())
            joinWaits.push_back(inst->getModifier<SWaitTensorCntData>()->tlcnt);
    }
    EXPECT_EQ(joinWaits, (std::vector<int>{5, 4}));
}

namespace {

constexpr const char* kRingThreeLoopContract =
    "gir-frame-contract\n"
    "gen 0  ring=3 entry=0\n"
    "incoming  dst=2 src=2 gen=0 value=1 relative=1\n";

struct TripleBufferLoop {
    BasicBlock* skip = nullptr;
    BasicBlock* entry = nullptr;
    BasicBlock* loop = nullptr;
    StinkyInstruction* read = nullptr;
    StinkyInstruction* topFence = nullptr;
    StinkyInstruction* midFence = nullptr;
};

/// `s_cmp_eq_u32 s<sgpr>, <value>` and `s_cbranch_scc1 <target>`, closing `block`.
void branchIfEqual(BasicBlock* block, int sgpr, int value, const char* target) {
    AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
    StinkyInstruction* compare =
        builder.create(getMCIDByUOp(GFX::s_cmp_eq_u32, GfxArchID::Gfx1250));
    compare->addSrcReg(StinkyRegister("s", sgpr, 1));
    compare->addSrcReg(StinkyRegister(value));
    compare->addDestReg(StinkyRegister::getSCCRegister());
    StinkyInstruction* branch =
        builder.create(getMCIDByUOp(GFX::s_cbranch_scc1, GfxArchID::Gfx1250));
    branch->addSrcReg(StinkyRegister(std::string(target)));
    branch->addModifier<LabelData>(LabelData{target});
}

/// A PrefetchGlobalRead=2 prologue filling two of three buffers, then a loop that reads each
/// buffer two trips after filling it. The prologue skips the second fill when the loop counter s9
/// is 1; its two paths meet in `entry`, which sends a one-trip kernel past the loop when
/// `entryTests` is 1. As in a kernel, an `entryTests` of s9 keeps the short trip out of the loop;
/// a register of its own leaves that path open. With `twoWaves`, the buffers are shared by two
/// waves and the loop has the legacy tdm3 shape: a fence, the first reads of the buffer, a fence,
/// the fill, the rest of the reads of the same buffer. `pads` guard anchors, each a GIR block of
/// its own, stand between the second fill and `entry`, lengthening only that path.
TripleBufferLoop buildTripleBufferLoop(Function& function, int entryTests, bool twoWaves = false,
                                       int pads = 0) {
    setFunctionArch(function, GfxArchID::Gfx1250);
    if (twoWaves) setFunctionNumWaves(function, 2);
    BasicBlock* prologue = function.createBasicBlock("prologue");
    BasicBlock* second = function.createBasicBlock("second");
    std::vector<BasicBlock*> padBlocks;
    for (int pad = 0; pad < pads; ++pad)
        padBlocks.push_back(function.createBasicBlock("pad" + std::to_string(pad)));
    BasicBlock* skip = function.createBasicBlock("skip");
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* loop = function.createBasicBlock("loop");
    BasicBlock* exit = function.createBasicBlock("exit");
    function.addEdge(prologue, second);
    function.addEdge(prologue, skip);
    BasicBlock* beforeEntry = second;
    for (BasicBlock* pad : padBlocks) {
        function.addEdge(beforeEntry, pad);
        beforeEntry = pad;
    }
    function.addEdge(beforeEntry, entry);
    function.addEdge(skip, entry);
    function.addEdge(entry, loop);
    function.addEdge(entry, exit);
    function.addEdge(loop, loop);
    function.addEdge(loop, exit);

    const auto slot = [twoWaves](bool isWrite, int gdelta) {
        return GirAccessData{isWrite, 0, 3, 0, gdelta, -1, twoWaves};
    };
    createTensorLoadInBlock(prologue, GfxArchID::Gfx1250, 0, 8)
        ->addModifier<GirActionData>(GirActionData{0, 0, GirActionKind::Tensor, {slot(true, 0)}});
    branchIfEqual(prologue, 9, 1, "skip");
    createTensorLoadInBlock(second, GfxArchID::Gfx1250, 16, 24)
        ->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Tensor, {slot(true, 1)}});
    for (size_t pad = 0; pad < padBlocks.size(); ++pad) {
        const uint64_t anchor = 10 + pad;
        AsmIRBuilder(*padBlocks[pad], GfxArchID::Gfx1250)
            .createFence()
            ->addModifier<GirActionData>(GirActionData{anchor, anchor, GirActionKind::Other, {}});
    }
    branchIfEqual(entry, entryTests, 1, "exit");
    AsmIRBuilder builder(*loop, GfxArchID::Gfx1250);
    StinkyInstruction* topFence = twoWaves ? builder.createFence() : nullptr;
    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(GirActionData{2, 2, GirActionKind::Ds, {slot(false, 0)}});
    StinkyInstruction* midFence = twoWaves ? builder.createFence() : nullptr;
    createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 32, 40)
        ->addModifier<GirActionData>(GirActionData{3, 2, GirActionKind::Tensor, {slot(true, 2)}});
    if (twoWaves)
        createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 4, 24)
            ->addModifier<GirActionData>(GirActionData{4, 2, GirActionKind::Ds, {slot(false, 0)}});
    function.setStringMetaData(kGirFrameContractKey, kRingThreeLoopContract);
    return {skip, entry, loop, read, topFence, midFence};
}

/// The s_wait_tensorcnt counts in `block`, up to `before`.
std::vector<int> tensorWaitsIn(BasicBlock* block, const StinkyInstruction* before = nullptr) {
    std::vector<int> waits;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (inst == before) break;
        if (const auto* wait = inst->getModifier<SWaitTensorCntData>())
            waits.push_back(wait->tlcnt);
    }
    return waits;
}

}  // namespace

/// The counter flow visits only the instructions `canTransfer` names, so it has to name every one
/// that changes any facts. Each instruction here meets facts of every kind.
TEST(GirFrameAnalysisTest, OnlyInstructionsNamedByCanTransferChangeBranchFacts) {
    constexpr GfxArchID arch = GfxArchID::Gfx1250;
    Function function("branch_facts");
    setFunctionArch(function, arch);
    BasicBlock* block = function.createBasicBlock("block");
    AsmIRBuilder builder(*block, arch);
    const auto add = [&](GFX opcode, std::vector<StinkyRegister> dsts) {
        StinkyInstruction* inst = builder.create(getMCIDByUOp(opcode, arch));
        for (const StinkyRegister& dst : dsts) inst->addDestReg(dst);
        return inst;
    };

    const auto facts = [] {
        ScalarBranchFacts all;
        all.comparisons[{9, 1}] = false;
        all.predicate = ScalarBranchFacts::Predicate{9, 1, true};
        all.scc = false;
        return all;
    };
    const auto changes = [&](const StinkyInstruction& inst) {
        ScalarBranchFacts after = facts();
        after.transfer(inst);
        return !(after == facts());
    };

    branchIfEqual(block, 9, 2, "exit");
    const std::vector<StinkyInstruction*> changing{
        dyn_cast<StinkyInstruction>(&*block->begin()),
        add(GFX::s_mov_b32, {StinkyRegister("s", 9, 1)}),
        add(GFX::s_mov_b64, {StinkyRegister("s", 8, 2)}),
        // Without its SCC operand, as before the implicit dependencies are built.
        add(GFX::s_sub_u32, {StinkyRegister("s", 20, 1)}),
        add(GFX::s_swappc_b64, {StinkyRegister("s", 30, 2)}),
    };
    for (const StinkyInstruction* inst : changing) {
        EXPECT_TRUE(changes(*inst)) << inst->getUnifiedOpcode();
        EXPECT_TRUE(ScalarBranchFacts::canTransfer(*inst)) << inst->getUnifiedOpcode();
    }

    const std::vector<StinkyInstruction*> inert{
        add(GFX::v_mov_b32, {StinkyRegister("v", 9, 1)}),
        createTensorLoadInBlock(block, arch, 0, 8),
        createDsReadB128InBlock(block, arch, 0, 20),
        builder.createFence(),
    };
    for (const StinkyInstruction* inst : inert) {
        EXPECT_FALSE(changes(*inst)) << inst->getUnifiedOpcode();
        EXPECT_FALSE(ScalarBranchFacts::canTransfer(*inst)) << inst->getUnifiedOpcode();
    }
}

/// A short trip skips the second fill, and the loop's guard repeats the test unchanged, so the
/// short trip never reaches the loop: every path into it has both fills in flight, and the header
/// waits only for the fill two trips back, as the back edge does.
TEST(GirFrameAnalysisTest, LoopHeaderWaitsForOneFillWhenTheShortTripSkipsTheLoop) {
    Function function("short_trip_skips_loop");
    const TripleBufferLoop kernel = buildTripleBufferLoop(function, /*entryTests=*/9);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    EXPECT_EQ(tensorWaitsIn(kernel.entry), std::vector<int>{});
    EXPECT_EQ(tensorWaitsIn(kernel.loop, kernel.read), (std::vector<int>{1}));
}

/// With two waves the reads wait at the fence before them, and the reads after the fill have a
/// fence of their own in the middle of the trip. The header's 1 already retired the fill both
/// halves read, so the middle fence keeps no tensor wait.
TEST(GirFrameAnalysisTest, LoopHeaderWaitCoversTheFenceLaterInTheTrip) {
    Function function("short_trip_skips_loop_two_fences");
    const TripleBufferLoop kernel = buildTripleBufferLoop(function, /*entryTests=*/9, true);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    EXPECT_EQ(tensorWaitsIn(kernel.entry), std::vector<int>{});
    EXPECT_EQ(tensorWaitsIn(kernel.loop, kernel.topFence), (std::vector<int>{1}));
    EXPECT_EQ(tensorWaitsIn(kernel.loop, kernel.midFence), (std::vector<int>{1}));
}

namespace {

/// The tensorcnt waits in the short trip's own arm and at the loop header of a prologue whose short
/// trip may enter the loop, `pads` GIR blocks after the second fill.
std::pair<std::vector<int>, std::vector<int>> shortTripWaits(int pads) {
    Function function("short_trip_may_enter_loop");
    const TripleBufferLoop kernel =
        buildTripleBufferLoop(function, /*entryTests=*/5, /*twoWaves=*/false, pads);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    EXPECT_EQ(tensorWaitsIn(kernel.entry), std::vector<int>{});
    return {tensorWaitsIn(kernel.skip), tensorWaitsIn(kernel.loop, kernel.read)};
}

}  // namespace

/// A guard on a register of its own proves nothing about the prologue's test, so the short trip
/// may enter the loop with the first fill alone in flight. It drains that fill in its own arm, and
/// the header leaves the newest fill of the other paths in flight.
TEST(GirFrameAnalysisTest, ShortTripDrainsInItsOwnArm) {
    const std::vector<int> drain{0}, keepOne{1};
    EXPECT_EQ(shortTripWaits(/*pads=*/0), std::pair(drain, keepOne));
    EXPECT_EQ(shortTripWaits(/*pads=*/3), std::pair(drain, keepOne));
}

/// The arm with the second fill reaches the header past the detour bound, so its need is unknown
/// and the header keeps the wait that is safe for every path.
TEST(GirFrameAnalysisTest, LoopHeaderDrainsWhenAnArmIsPastTheDetourBound) {
    EXPECT_EQ(shortTripWaits(/*pads=*/4), std::pair(std::vector<int>{}, std::vector<int>{0}));
}

/// One walk of the frame graph answers for the paths that arrive at the hazard's own distance and
/// for those a detour longer, whether every path answers within the detour bound or, past it, only
/// the nearest ones count.
TEST(GirFrameAnalysisTest, OneWalkCountsTheNearestAndTheLongerPaths) {
    for (const int pads : {0, 3, 4}) {
        Function function("short_trip_may_enter_loop");
        const TripleBufferLoop kernel =
            buildTripleBufferLoop(function, /*entryTests=*/5, /*twoWaves=*/false, pads);
        PassContext context;
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        const auto& frames = analyses.getResult<GirFrameAnalysis>(function);

        const GirFrameNode* producer = nullptr;
        for (const auto& [node, successors] : frames.edges)
            if (node.block == &*function.begin()) producer = &node;
        ASSERT_NE(producer, nullptr);
        const GirFrameNode* anchor = nullptr;
        int span = -1;
        for (const auto& [node, successors] : frames.edges) {
            const int distance =
                node.block == kernel.loop ? waitcnt::girFrameDistance(frames, *producer, node) : -1;
            if (distance < 0 || (span >= 0 && distance >= span)) continue;
            anchor = &node;
            span = distance;
        }
        ASSERT_NE(anchor, nullptr);

        const size_t before = waitcnt::girPlannerWork().walks;
        EXPECT_EQ(waitcnt::girFrameIssuesAcrossSpan(frames, waitcnt::CK_Tensor, *producer, 0, span,
                                                    *anchor, 0),
                  1);
        EXPECT_EQ(waitcnt::girPlannerWork().walks - before, 1u) << pads << " pads";
    }
}

/// A row of tests whose arms rejoin, as in the setup of the next tile's prefetch, leaves no fact a
/// later branch reads, so a walk passes each test once and not once for every way to come to it.
TEST(GirFrameAnalysisTest, AWalkForgetsTheBranchFactsNothingReadsAgain) {
    constexpr int kTests = 12;
    Function function("row_of_tests");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    StinkyInstruction* copy = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
    BasicBlock* at = entry;
    for (int test = 0; test < kTests; ++test) {
        const std::string label = "join" + std::to_string(test);
        BasicBlock* arm = function.createBasicBlock("arm" + std::to_string(test));
        BasicBlock* join = function.createBasicBlock(label);
        branchIfEqual(at, /*sgpr=*/20 + test, /*value=*/1, label.c_str());
        function.addEdge(at, arm);
        function.addEdge(at, join);
        function.addEdge(arm, join);
        at = join;
    }
    StinkyInstruction* read = createDsReadB128InBlock(at, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const waitcnt::GirPlannerWork before = waitcnt::girPlannerWork();
    insertGirFrameWaits(function, context, analyses);
    const waitcnt::GirPlannerWork& after = waitcnt::girPlannerWork();
    EXPECT_GT(after.walks, before.walks);
    EXPECT_LE(after.walkSteps - before.walkSteps, (after.walks - before.walks) * 6 * kTests);
}

/// A walk leaves a path that has branched away from the read it looks for: it cannot come back to
/// it, however much code follows.
TEST(GirFrameAnalysisTest, AWalkLeavesThePathsThatCannotArrive) {
    size_t steps[2];
    for (int tail : {0, 1}) {
        Function function("read_beside_a_tail");
        setFunctionArch(function, GfxArchID::Gfx1250);
        BasicBlock* entry = function.createBasicBlock("entry");
        StinkyInstruction* copy = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
        copy->addModifier<GirActionData>(GirActionData{
            0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
        BasicBlock* use = function.createBasicBlock("use");
        BasicBlock* at = function.createBasicBlock("skip");
        function.addEdge(entry, use);
        function.addEdge(entry, at);
        StinkyInstruction* read = createDsReadB128InBlock(use, GfxArchID::Gfx1250, 0, 20);
        read->addModifier<GirActionData>(
            GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
        for (int block = 0; block < 40 * tail; ++block) {
            BasicBlock* next = function.createBasicBlock("tail" + std::to_string(block));
            function.addEdge(at, next);
            at = next;
        }
        function.setStringMetaData(kGirFrameContractKey, kFenceContract);

        PassContext context;
        context.setGemmTileConfig(function.getGemmTileConfig());
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        const size_t before = waitcnt::girPlannerWork().walkSteps;
        insertGirFrameWaits(function, context, analyses);
        steps[tail] = waitcnt::girPlannerWork().walkSteps - before;
    }
    EXPECT_GT(steps[0], 0u);
    EXPECT_EQ(steps[1], steps[0]);
}

/// The distance to a target counts GIR blocks, takes the shortest way, and has no entry for a node
/// that cannot reach it.
TEST(GirFrameAnalysisTest, DistancesLeaveOutTheNodesThatCannotReachTheTarget) {
    Function function("short_trip_skips_loop");
    const TripleBufferLoop kernel =
        buildTripleBufferLoop(function, /*entryTests=*/9, /*twoWaves=*/false);
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    std::vector<GirFrameNode> nodes;
    for (const auto& [node, successors] : frames.edges) nodes.push_back(node);

    const GirFrameDistances distances(frames);
    size_t reached = 0, missed = 0;
    for (const GirFrameNode& target : nodes) {
        if (target.block != kernel.loop) continue;
        const GirFrameDistances::Steps steps = distances.to({target});
        for (const GirFrameNode& node : nodes) {
            const int expected = waitcnt::girFrameDistance(frames, node, target);
            auto found = steps.find(node);
            EXPECT_EQ(found == steps.end() ? -1 : found->second, expected);
            ++(expected < 0 ? missed : reached);
        }
    }
    EXPECT_GT(reached, 0u);
    EXPECT_GT(missed, 0u);
}

/// Three guard anchors after the second fill put the path that runs four GIR blocks past the
/// short trip's, the furthest the walk looks, so the header still waits for one fill only.
TEST(GirFrameAnalysisTest, LoopHeaderFindsTheSecondFillAtTheDetourBound) {
    Function function("short_trip_skips_loop_three_pads");
    const TripleBufferLoop kernel =
        buildTripleBufferLoop(function, /*entryTests=*/9, /*twoWaves=*/false, /*pads=*/3);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    EXPECT_EQ(tensorWaitsIn(kernel.loop, kernel.read), (std::vector<int>{1}));
}

/// One guard anchor more and no path that runs reaches the header within the bound: the walk
/// answers without the branch facts, which is never weaker, and the header drains.
TEST(GirFrameAnalysisTest, LoopHeaderDrainsPastTheDetourBound) {
    Function function("short_trip_skips_loop_four_pads");
    const TripleBufferLoop kernel =
        buildTripleBufferLoop(function, /*entryTests=*/9, /*twoWaves=*/false, /*pads=*/4);

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    insertGirFrameWaits(function, context, analyses);

    EXPECT_EQ(tensorWaitsIn(kernel.loop, kernel.read), (std::vector<int>{0}));
}

namespace {

/// The hazards between two instructions, as kinds.  A WAW survives only when no read orders the
/// write pair, so these four tests read the kind set directly rather than the fences it produces.
std::multiset<GirHazardKind> hazardKindsBetween(AnalysisManager& analyses, Function& function,
                                                const StinkyInstruction* producer,
                                                const StinkyInstruction* consumer) {
    std::multiset<GirHazardKind> kinds;
    const auto& result = analyses.getResult<GirFrameHazardAnalysis>(function);
    for (const GirFrameHazard& hazard : result.hazards)
        if (hazard.producer == producer && hazard.consumer == consumer) kinds.insert(hazard.kind);
    return kinds;
}

}  // namespace

// A read only discharges a WAW on the paths that run it.  The `skip` arm reaches the second write
// without the read, so the write pair keeps its own order there.
TEST(GirFrameAnalysisTest, WawSurvivesTheArmThatSkipsTheRead) {
    Function function("waw_skipped_read");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* consume = function.createBasicBlock("consume");
    BasicBlock* skip = function.createBasicBlock("skip");
    BasicBlock* join = function.createBasicBlock("join");
    function.addEdge(entry, consume);
    function.addEdge(entry, skip);
    function.addEdge(consume, join);
    function.addEdge(skip, join);

    StinkyInstruction* first = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    first->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(consume, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, -1, 0, 0, true}}});
    StinkyInstruction* second = createTensorLoadInBlock(join, GfxArchID::Gfx1250, 16, 24);
    second->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_EQ(hazardKindsBetween(analyses, function, first, second),
              (std::multiset{GirHazardKind::WAW}));
    EXPECT_EQ(hazardKindsBetween(analyses, function, first, read),
              (std::multiset{GirHazardKind::RAW}));
    EXPECT_EQ(hazardKindsBetween(analyses, function, read, second),
              (std::multiset{GirHazardKind::WAR}));
}

// With the read on every path, RAW then WAR already order the two writes.  Every read still keeps
// its own RAW: the first one does not stand in for the second.
TEST(GirFrameAnalysisTest, InterveningReadDropsTheWawAndKeepsEveryRaw) {
    Function function("waw_ordered_by_read");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* first = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    first->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    StinkyInstruction* early = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    early->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, -1, 0, 0, true}}});
    StinkyInstruction* late = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 24);
    late->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 2, -1, 0, 0, true}}});
    StinkyInstruction* second = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    second->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_TRUE(hazardKindsBetween(analyses, function, first, second).empty());
    EXPECT_EQ(hazardKindsBetween(analyses, function, first, early),
              (std::multiset{GirHazardKind::RAW}));
    EXPECT_EQ(hazardKindsBetween(analyses, function, first, late),
              (std::multiset{GirHazardKind::RAW}));
    EXPECT_EQ(hazardKindsBetween(analyses, function, early, second),
              (std::multiset{GirHazardKind::WAR}));
    EXPECT_EQ(hazardKindsBetween(analyses, function, late, second),
              (std::multiset{GirHazardKind::WAR}));
}

// The read names generation 1, the writes name generation 0.  Sharing an operand is not sharing a
// slot, so this read orders nothing.
TEST(GirFrameAnalysisTest, AReadOfAnotherGenerationDoesNotOrderTheWaw) {
    Function function("waw_other_generation");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* first = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    first->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, -1, 0, 1, true}}});
    StinkyInstruction* second = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    second->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_EQ(hazardKindsBetween(analyses, function, first, second),
              (std::multiset{GirHazardKind::WAW}));
    EXPECT_TRUE(hazardKindsBetween(analyses, function, first, read).empty());
}

// The claim is about rotating storage.  A ring of 1 has one slot and keeps its WAW.
TEST(GirFrameAnalysisTest, RingOneKeepsItsWawThroughTheRead) {
    Function function("waw_ring_one");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* first = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    first->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* second = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 16, 24);
    second->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_EQ(hazardKindsBetween(analyses, function, first, second),
              (std::multiset{GirHazardKind::WAW}));
}

// A wave writes its share of a buffer with several stores, each its own part of it.  The stores of
// one action keep their order, which is what holds the second one behind the reads the first waits
// for, but no other wave has to be fenced between them.  Two fills do.
TEST(GirFrameAnalysisTest, TheStoresOfOneFillAreOrderedWithoutAnotherWave) {
    for (const bool oneFill : {true, false}) {
        Function function("waw_one_fill");
        setFunctionArch(function, GfxArchID::Gfx1250);
        setFunctionNumWaves(function, 2);
        BasicBlock* block = function.createBasicBlock("entry");
        StinkyInstruction* first = createDSWriteInBlock(block, GfxArchID::Gfx1250, 0, 4);
        first->addModifier<GirActionData>(
            GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
        StinkyInstruction* second = createDSWriteInBlock(block, GfxArchID::Gfx1250, 0, 8);
        second->addModifier<GirActionData>(GirActionData{
            oneFill ? 0u : 1u, 0, GirActionKind::Ds, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
        function.setStringMetaData(kGirFrameContractKey, kFenceContract);

        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function).hazards;
        ASSERT_EQ(hazards.size(), 1u);
        EXPECT_EQ(hazards[0].kind, GirHazardKind::WAW);
        EXPECT_EQ(hazards[0].crossAgent, !oneFill);
    }
}

// A Ds action is realized by whichever DS op performs it. Recognising only ds_read dropped a
// ds_write's occurrences, and with them every hazard the later PRs place fences from.
TEST(GirFrameAnalysisTest, DsActionRealizedByADsWriteIsNotDropped) {
    Function function("ds_write_realizes");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* write = createDSWriteInBlock(block, GfxArchID::Gfx1250, 0, 4);
    write->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 8, 0);
    read->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    EXPECT_EQ(std::count_if(frames.occurrences.begin(), frames.occurrences.end(),
                            [&](const GirAccessOccurrence& o) { return o.inst == write; }),
              1);
    EXPECT_EQ(hazardKindsBetween(analyses, function, write, read),
              (std::multiset{GirHazardKind::RAW}));
}

// A Tensor action is a load into LDS or a store out of it. The store reads the buffer, so it waits
// for the writes ahead of it on their counter, and a write after it waits for the store on its own.
TEST(GirFrameAnalysisTest, ATensorStoreReadsTheBufferOnTheTensorCounter) {
    constexpr GfxArchID arch = GfxArchID::Gfx1250;
    Function function("tensor_store_reads");
    setFunctionArch(function, arch);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");
    const auto access = [](uint64_t id, GirActionKind kind, bool isWrite) {
        return GirActionData{id, 0, kind, {GirAccessData{isWrite, 0, 1, -1, 0, 0, true}}};
    };
    StinkyInstruction* stage = createDSWriteInBlock(block, arch, 0, 4);
    stage->addModifier<GirActionData>(access(0, GirActionKind::Ds, true));
    AsmIRBuilder builder(*block, arch);
    StinkyInstruction* store = builder.create(getMCIDByUOp(GFX::tensor_store_from_lds, arch));
    store->addSrcReg(StinkyRegister("s", 0, 4));
    store->addSrcReg(StinkyRegister("s", 8, 8));
    store->addModifier<GirActionData>(access(1, GirActionKind::Tensor, false));
    StinkyInstruction* reuse = createDSWriteInBlock(block, arch, 8, 12);
    reuse->addModifier<GirActionData>(access(2, GirActionKind::Ds, true));
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_EQ(hazardKindsBetween(analyses, function, stage, store),
              (std::multiset{GirHazardKind::RAW}));
    EXPECT_EQ(hazardKindsBetween(analyses, function, store, reuse),
              (std::multiset{GirHazardKind::WAR}));

    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    createGirFencePlacementPass()->run(function, context, analyses);
    insertGirFrameWaits(function, context, analyses);
    std::string order;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (inst->getModifier<SWaitTensorCntData>()) order += "tensorcnt ";
        if (inst->getModifier<SWaitCntData>()) order += "dscnt ";
        if (isBarrierWait(*inst)) order += "barrier ";
        if (inst == store) order += "store ";
        if (inst == reuse) order += "reuse";
    }
    EXPECT_EQ(order, "dscnt barrier store tensorcnt barrier reuse");
}

// A kind that matches none of its action's instructions used to drop the access without a word,
// which the fence placement in the later PRs cannot detect. It must be fatal instead.
TEST(GirFrameAnalysisDeathTest, AnActionNoInstructionRealizesIsFatal) {
    Function function("mislabelled_kind");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* block = function.createBasicBlock("entry");

    // A Tensor action tagged onto a ds_read: nothing here performs a tensor access.
    StinkyInstruction* read = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Tensor, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_DEATH((void)analyses.getResult<GirFrameAnalysis>(function),
                 "none of its instructions performs that access");
}

// The plan coverage answers, per hazard, which fences stand on its paths and whether any path is
// left open. A materialized fence between the two ends owns the hazard and closes every path;
// `alsoFences` is the hook placement uses to ask the same question about a proposed marker.
TEST(GirFrameAnalysisTest, PlanCoverageNamesTheFenceOwningACrossAgentHazard) {
    constexpr const char* kPlanCoverageContract =
        "gir-frame-contract\n"
        "gen 0  ring=2 entry=0\n"
        "incoming  dst=2 src=0 gen=0 value=1\n";

    Function function("plan_coverage");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* drain = function.createBasicBlock("drain");
    function.addEdge(entry, drain);

    StinkyInstruction* producer = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    producer->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 2, -1, 0, 0, true}}});
    AsmIRBuilder builder(*drain, GfxArchID::Gfx1250);
    StinkyInstruction* fence = builder.createFence();
    fence->addModifier<GirActionData>(GirActionData{2, 2, GirActionKind::Other, {}});
    StinkyInstruction* consumer = createDsReadB128InBlock(drain, GfxArchID::Gfx1250, 0, 20);
    consumer->addModifier<GirActionData>(
        GirActionData{3, 2, GirActionKind::Ds, {GirAccessData{false, 1, 2, 0, -1, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey, kPlanCoverageContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    ASSERT_EQ(hazards.hazards.size(), 1u);

    const GirPlanFenceCoverage plan = buildGirPlanFenceCoverage(frames, hazards);
    ASSERT_EQ(plan.byHazard.size(), 1u);
    const GirHazardFenceCover& cover = plan.byHazard.front();
    EXPECT_TRUE(cover.hasHazardPath);
    EXPECT_FALSE(cover.hasUnfencedPath);
    ASSERT_EQ(cover.owners.size(), 1u);
    EXPECT_EQ(cover.owners.front().anchor, fence);

    // Nominating the consumer is what placement does while searching: it already sits after the
    // fence, so the answer is unchanged rather than double-counted.
    const GirPlanFenceCoverage marked = buildGirPlanFenceCoverage(
        frames, hazards, [&](const StinkyInstruction& inst) { return &inst == consumer; });
    ASSERT_EQ(marked.byHazard.size(), 1u);
    EXPECT_FALSE(marked.byHazard.front().hasUnfencedPath);
}

TEST(GirFrameAnalysisTest, PlanCoverageDoesNotUseAnIncompleteSplitPair) {
    Function function("incomplete_split_pair");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* block = function.createBasicBlock("entry");

    StinkyInstruction* producer = createTensorLoadInBlock(block, GfxArchID::Gfx1250, 0, 8);
    producer->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
    StinkyInstruction* completedFence = builder.createFence();
    StinkyInstruction* signal =
        builder.create(getMCIDByUOp(GFX::s_barrier_signal, GfxArchID::Gfx1250));
    signal->addSrcReg(StinkyRegister(-1));
    signal->addSrcReg(StinkyRegister(RegType::LDS, 0, 1));
    signal->addDestReg(StinkyRegister(RegType::LDS, 0, 1));
    StinkyInstruction* consumer = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 0, 20);
    consumer->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* wait = builder.create(getMCIDByUOp(GFX::s_barrier_wait, GfxArchID::Gfx1250));
    wait->addSrcReg(StinkyRegister(-1));
    wait->addSrcReg(StinkyRegister(RegType::LDS, 0, 1));
    wait->addDestReg(StinkyRegister(RegType::LDS, 0, 1));
    StinkyInstruction* laterConsumer = createDsReadB128InBlock(block, GfxArchID::Gfx1250, 4, 20);
    laterConsumer->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    ASSERT_EQ(hazards.hazards.size(), 2u);

    const GirPlanFenceCoverage plan = buildGirPlanFenceCoverage(frames, hazards);
    ASSERT_EQ(plan.byHazard.size(), 2u);
    for (size_t h = 0; h < hazards.hazards.size(); ++h) {
        const GirHazardFenceCover& cover = plan.byHazard[h];
        ASSERT_EQ(cover.owners.size(), 1u);
        if (hazards.hazards[h].consumer == consumer)
            EXPECT_EQ(cover.owners.front().anchor, completedFence);
        else if (hazards.hazards[h].consumer == laterConsumer)
            EXPECT_EQ(cover.owners.front().anchor, signal);
        else
            FAIL() << "unexpected RAW consumer";
    }
}

// The import pass is what hands the module's contract to each function; without it the analysis
// above has nothing to read.
TEST(GirFrameAnalysisTest, ContractImportPassPutsTheModuleContractOnTheFunction) {
    StinkyAsmModule::ModuleOptions options{};
    options.OptLevel = 0;
    StinkyAsmModule module("import", {12, 5, 0}, options);
    auto contract = std::make_shared<GirFrameContract>();
    contract->loaded = true;
    contract->generations.emplace(0, GirGenerationSpec{0, 2, 0});
    module.setGirFrameContract(contract);
    module.setPluginDataI64("gir.action_tag_count", 1);

    Function function("imported");
    setFunctionArch(function, GfxArchID::Gfx1250);
    function.createBasicBlock("entry");
    ASSERT_EQ(function.getStructMetaData<GirFrameContract>(kGirFrameContractKey), nullptr);

    PassContext context;
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFrameContractImportPass(module)->run(function, context, analyses);

    const auto* imported = function.getStructMetaData<GirFrameContract>(kGirFrameContractKey);
    ASSERT_NE(imported, nullptr);
    EXPECT_TRUE(imported->loaded);
    EXPECT_EQ(imported->generations.at(0).ring, 2);
}

// Observe runs on kernels whose producer may not author a contract yet: a missing contract and a
// contract no instruction is tagged for are warnings, and only a handed-over contract is installed.
TEST(GirFrameAnalysisTest, ObserveImportWarnsInsteadOfAborting) {
    StinkyAsmModule::ModuleOptions options{};
    options.GirFrameMode = static_cast<int>(GirFrameMode::Observe);
    PassContext context;
    AnalysisManager analyses;
    registerAllAnalyses(analyses);

    StinkyAsmModule without("observe_without", {12, 5, 0}, options);
    Function bare("bare");
    setFunctionArch(bare, GfxArchID::Gfx1250);
    bare.createBasicBlock("entry");
    createGirFrameContractImportPass(without)->run(bare, context, analyses);
    EXPECT_FALSE(hasGirFrameContract(bare));

    StinkyAsmModule untagged("observe_untagged", {12, 5, 0}, options);
    untagged.setGirFrameContract(declareGirFrameContract(GirFrameContract{}));
    Function function("untagged");
    setFunctionArch(function, GfxArchID::Gfx1250);
    function.createBasicBlock("entry");
    createGirFrameContractImportPass(untagged)->run(function, context, analyses);
    EXPECT_TRUE(hasGirFrameContract(function));
}

TEST(GirFrameAnalysisTest, OwnImportWithoutAContractRefusesTheKernel) {
    StinkyAsmModule::ModuleOptions options{};
    options.GirFrameMode = static_cast<int>(GirFrameMode::Own);
    StinkyAsmModule module("own_without", {12, 5, 0}, options);
    Function function("bare");
    setFunctionArch(function, GfxArchID::Gfx1250);
    function.createBasicBlock("entry");
    PassContext context;
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFrameContractImportPass(module)->run(function, context, analyses);
    EXPECT_NE(context.getKernelRejection().find("carries no frame contract"), std::string::npos);
}

// What is wrong with a contract is its producer's mistake while no pass has edited the region: Own
// refuses the kernel, Observe warns, and neither leaves the contract for a later pass to abort on.
TEST(GirFrameAnalysisTest, ImportRefusesAContractItCannotAnalyse) {
    GirFrameContract contract;
    contract.incomings.push_back(GirFrameIncomingSpec{.genId = 7});
    for (GirFrameMode mode : {GirFrameMode::Own, GirFrameMode::Observe}) {
        StinkyAsmModule::ModuleOptions options{};
        options.GirFrameMode = static_cast<int>(mode);
        StinkyAsmModule module("malformed", {12, 5, 0}, options);
        module.setGirFrameContract(declareGirFrameContract(contract));
        module.setPluginDataI64("gir.action_tag_count", 1);
        Function function("malformed");
        setFunctionArch(function, GfxArchID::Gfx1250);
        function.createBasicBlock("entry");
        PassContext context;
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        createGirFrameContractImportPass(module)->run(function, context, analyses);
        EXPECT_FALSE(hasGirFrameContract(function));
        EXPECT_EQ(context.isKernelRejected(), mode == GirFrameMode::Own);
        if (mode == GirFrameMode::Own)
            EXPECT_NE(context.getKernelRejection().find("INCOMING names unknown generation"),
                      std::string::npos);
    }
}

TEST(GirFrameAnalysisDeathTest, AModeOutsideTheEnumIsFatal) {
    StinkyAsmModule::ModuleOptions options{};
    options.GirFrameMode = 3;
    EXPECT_DEATH((void)options.girFrameMode(), "GirFrameMode must be 0");
}

// A handed-over contract with no record at all is still a contract: accesses that are all absolute
// need no generation, and their hazards are found without one.
TEST(GirFrameAnalysisTest, AContractWithoutRecordsOrdersAbsoluteAccesses) {
    const auto declared = declareGirFrameContract(GirFrameContract{});
    EXPECT_TRUE(declared->loaded);

    Function function("absolute");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    StinkyInstruction* copy = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    copy->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});
    StinkyInstruction* read = createDsReadB128InBlock(entry, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    function.setStructMetaData<GirFrameContract>(kGirFrameContractKey, declared);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_FALSE(analyses.getResult<GirFrameAnalysis>(function).empty());
    const auto& hazards = analyses.getResult<GirFrameHazardAnalysis>(function);
    EXPECT_TRUE(std::any_of(hazards.hazards.begin(), hazards.hazards.end(),
                            [&](const GirFrameHazard& hazard) {
                                return hazard.kind == GirHazardKind::RAW &&
                                       hazard.producer == copy && hazard.consumer == read;
                            }));
}

// Observe removes the contract before anything that reads one runs: afterwards the function reads
// as one that never had a contract, whichever way it carried it.
TEST(GirFrameAnalysisTest, DropPassLeavesAFunctionWithoutAContract) {
    Function function("dropped");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(loop, loop);
    StinkyInstruction* read = createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kRingTwoContract);

    PassContext context;
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_FALSE(analyses.getResult<GirFrameAnalysis>(function).empty());

    function.setStructMetaData<GirFrameContract>(kGirFrameContractKey,
                                                 declareGirFrameContract(GirFrameContract{}));
    analyses.invalidate(function,
                        createGirFrameContractDropPass()->run(function, context, analyses));
    EXPECT_FALSE(hasGirFrameContract(function));
    EXPECT_TRUE(analyses.getResult<GirFrameAnalysis>(function).empty());
}

// The contract is machine-written, so anything it does not say exactly is an authoring mistake.
// Each of these used to parse into a contract that quietly said something else.
TEST(GirFrameAnalysisTest, ContractParserRejectsWhatItCannotMeanExactly) {
    const auto rejected = [](const char* body) {
        std::string error;
        return parseGirFrameContract(body, &error) == nullptr && !error.empty();
    };
    const auto accepted = [](const char* body) {
        return parseGirFrameContract(body, nullptr) != nullptr;
    };

    EXPECT_TRUE(accepted("gir-frame-contract\ngen 0  ring=2 entry=0\n"));
    // A trailing-garbage integer used to read as its numeric prefix.
    EXPECT_TRUE(rejected("gir-frame-contract\ngen 0  ring=2abc entry=0\n"));
    EXPECT_TRUE(rejected("gir-frame-contract\ngen 3x  ring=2 entry=0\n"));
    // A duplicate generation used to overwrite the first silently.
    EXPECT_TRUE(rejected("gir-frame-contract\ngen 0  ring=2 entry=0\ngen 0  ring=4 entry=1\n"));
    // A repeated key used to keep the first value.
    EXPECT_TRUE(rejected("gir-frame-contract\ngen 0  ring=2 ring=4 entry=0\n"));
    // A misspelled key used to be dropped, changing the frame phases with no diagnostic.
    EXPECT_TRUE(
        rejected("gir-frame-contract\ngen 0  ring=2 entry=0\n"
                 "incoming  dst=1 src=1 gen=0 value=1 relativ=1\n"));
    EXPECT_TRUE(
        rejected("gir-frame-contract\ngen 0  ring=2 entry=0\n"
                 "incoming  dst=1 src=1 gen=0 value=1 relative=abc\n"));
    // dst=12junk used to read as 12.
    EXPECT_TRUE(
        rejected("gir-frame-contract\ngen 0  ring=2 entry=0\n"
                 "incoming  dst=12junk src=1 gen=0 value=1\n"));
    // An empty values= used to parse as "constrains nothing".
    EXPECT_TRUE(
        rejected("gir-frame-contract\ngen 0  ring=2 entry=0\n"
                 "requires  dst=1 src=1 gen=0 values=\n"));
    // A key that lost its `=` used to be filed as a positional word and ignored.
    EXPECT_TRUE(
        rejected("gir-frame-contract\ngen 0  ring=2 entry=0\n"
                 "incoming  dst=1 src=1 gen=0 value=1 relative\n"));
    EXPECT_TRUE(rejected("gir-frame-contract\ngen 0 7  ring=2 entry=0\n"));

    // An edge states both anchors and whether it crosses a back edge, nothing else.
    EXPECT_TRUE(accepted("gir-frame-contract\nedge src=0 dst=1 back=0\nedge src=1 dst=1 back=1\n"));
    EXPECT_TRUE(rejected("gir-frame-contract\nedge src=0 dst=1\n"));
    EXPECT_TRUE(rejected("gir-frame-contract\nedge src=0 dst=1 back=2\n"));
    EXPECT_TRUE(rejected("gir-frame-contract\nedge src=0 dst=1 back=0 gen=0\n"));
    EXPECT_TRUE(rejected("gir-frame-contract\nedge 3 src=0 dst=1 back=0\n"));
}

namespace {
// entry (action 0) enters a ring-2 loop (anchor 1) that branches back to itself.
Function& buildEnteredLoop(Function& function, const char* contract) {
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(entry, loop);
    function.addEdge(loop, loop);
    createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8)
        ->addModifier<GirActionData>(GirActionData{
            0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, false}}});
    createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20)
        ->addModifier<GirActionData>(
            GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, contract);
    return function;
}

constexpr const char* kEnteredLoopFrames =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=1 src=0 gen=0 value=0\n"
    "incoming  dst=1 src=1 gen=0 value=1 relative=1\n";
}  // namespace

// The transitions are the physical CFG's anchor pairs; with every one declared, the check passes,
// and a contract that states no edge at all is not checked.
TEST(GirFrameAnalysisTest, EdgeCheckAcceptsDeclaredTransitions) {
    const std::string declared = std::string(kEnteredLoopFrames) +
                                 "edge src=0 dst=1 back=0\n"
                                 "edge src=1 dst=1 back=1\n";
    for (const std::string& contract : {declared, std::string(kEnteredLoopFrames)}) {
        Function function("entered_loop");
        buildEnteredLoop(function, contract.c_str());
        PassContext context;
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        const auto transitions =
            girAnchorTransitions(function, analyses.getResult<GirFrameAnalysis>(function));
        EXPECT_EQ(transitions, (std::set<GirAnchorTransition>{
                                   {girInternalActionId(0), girInternalActionId(1), false},
                                   {girInternalActionId(1), girInternalActionId(1), true}}));
        createGirFrameEdgeCheckPass()->run(function, context, analyses);
    }
}

// Observe drops the contract right after the check, so a transition it does not declare cannot
// reach the code: the check warns and goes on. The module's Own still aborts (below).
TEST(GirFrameAnalysisTest, ObserveWarnsOfAnUndeclaredAnchorTransition) {
    const std::string contract = std::string(kEnteredLoopFrames) + "edge src=0 dst=1 back=0\n";
    Function function("missing_back_edge");
    buildEnteredLoop(function, contract.c_str());
    StinkyAsmModule::ModuleOptions options{};
    options.GirFrameMode = static_cast<int>(GirFrameMode::Observe);
    StinkyAsmModule module("observe_undeclared", {12, 5, 0}, options);
    PassContext context;
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    EXPECT_TRUE(
        createGirFrameEdgeCheckPass(module)->run(function, context, analyses).areAllPreserved());
}

namespace {
// The entered loop shared by two waves, with a split barrier before the read and one after it,
// ahead of the next trip's fill. The contract is left to the module.
void buildBarrieredEnteredLoop(Function& function) {
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(entry, loop);
    function.addEdge(loop, loop);
    createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8)
        ->addModifier<GirActionData>(GirActionData{
            0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    AsmIRBuilder builder(*loop, GfxArchID::Gfx1250);
    const auto barrier = [&builder] {
        builder.create(getMCIDByUOp(GFX::s_barrier_signal, GfxArchID::Gfx1250))
            ->addSrcReg(StinkyRegister(-1));
        builder.create(getMCIDByUOp(GFX::s_barrier_wait, GfxArchID::Gfx1250))
            ->addSrcReg(StinkyRegister(-1));
    };
    barrier();
    createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20)
        ->addModifier<GirActionData>(
            GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
    barrier();
    createTensorLoadInBlock(loop, GfxArchID::Gfx1250, 0, 8)
        ->addModifier<GirActionData>(GirActionData{
            2, 1, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 1, -1, true}}});
}
}  // namespace

// Observe hands the region on as Off does: after the import, the dump, the edge check, the
// coverage dump and the drop, no later pass can tell the function from one that never had a
// contract. Left on, the contract already changes what the implicit-dependency pass makes of the
// barriers, so the comparison is not vacuous.
TEST(GirFrameAnalysisTest, ObserveHandsTheRegionOnAsOffDoes) {
    const std::string dumpPath = ::testing::TempDir() + "gir_frame_observe.gfd";
    std::remove(dumpPath.c_str());
    StinkyAsmModule::ModuleOptions options{};
    options.GirFrameMode = static_cast<int>(GirFrameMode::Observe);
    StinkyAsmModule module("observed", {12, 5, 0}, options);
    module.setGirFrameContract(parseGirFrameContract(kEnteredLoopFrames));
    module.setPluginDataI64("gir.action_tag_count", 3);
    const auto emit = [&](bool contract, bool drop) {
        Function function("observed");
        buildBarrieredEnteredLoop(function);
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(function.getGemmTileConfig());
        if (contract) {
            pm.addPass(createGirFrameContractImportPass(module));
            pm.addPass(createGirFrameDumpPass(dumpPath));
            pm.addPass(createGirFrameEdgeCheckPass());
            pm.addPass(createGirFrameCoverageDumpPass(dumpPath));
            if (drop) pm.addPass(createGirFrameContractDropPass());
        }
        pm.addPass(createStinkyBuildImplicitDependencyPass());
        pm.run(function);
        std::string text;
        for (BasicBlock& block : function)
            for (IRBase& node : block)
                if (const auto* inst = dyn_cast<StinkyInstruction>(&node))
                    text += toString(*inst) + "\n";
        return text;
    };
    const std::string off = emit(/*contract=*/false, /*drop=*/false);
    EXPECT_EQ(emit(/*contract=*/true, /*drop=*/true), off);
    EXPECT_NE(emit(/*contract=*/true, /*drop=*/false), off);
}

TEST(GirFrameAnalysisTest, AnUndeclaredAnchorTransitionRefusesTheKernel) {
    const std::string contract = std::string(kEnteredLoopFrames) + "edge src=0 dst=1 back=0\n";
    Function function("missing_back_edge");
    buildEnteredLoop(function, contract.c_str());
    PassContext context;
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFrameEdgeCheckPass()->run(function, context, analyses);
    EXPECT_NE(context.getKernelRejection().find("does not declare: 1->1 (back edge)"),
              std::string::npos);
    StinkyAsmModule::ModuleOptions options{};
    options.GirFrameMode = static_cast<int>(GirFrameMode::Own);
    StinkyAsmModule module("own_undeclared", {12, 5, 0}, options);
    PassContext owned;
    createGirFrameEdgeCheckPass(module)->run(function, owned, analyses);
    EXPECT_NE(owned.getKernelRejection().find("does not declare: 1->1 (back edge)"),
              std::string::npos);
}

// The coverage dump only reads the frame analysis: it writes an uncovered cross-agent hazard
// down, keeps every instruction, and records no fence coverage for a later pass to trust.
TEST(GirFrameAnalysisTest, CoverageDumpStatesAnUncoveredHazardAndChangesNothing) {
    Function function("coverage");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* loop = function.createBasicBlock("loop");
    function.addEdge(entry, loop);
    function.addEdge(loop, loop);
    createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8)
        ->addModifier<GirActionData>(GirActionData{
            0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, true}}});
    createDsReadB128InBlock(loop, GfxArchID::Gfx1250, 0, 20)
        ->addModifier<GirActionData>(
            GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey, kEnteredLoopFrames);
    const auto instructions = [&function] {
        size_t count = 0;
        for (BasicBlock& block : function) count += block.size();
        return count;
    };
    const size_t before = instructions();

    const std::string path = ::testing::TempDir() + "gir_frame_coverage_dump.gfd";
    std::remove(path.c_str());
    PassContext context;
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    createGirFrameCoverageDumpPass(path)->run(function, context, analyses);

    std::ifstream dump(path);
    const std::string text((std::istreambuf_iterator<char>(dump)),
                           std::istreambuf_iterator<char>());
    EXPECT_NE(text.find("coverage kind=RAW prod=0 cons=1 gap=1 storage=0 paths=1 unfenced=1 "
                        "fences=-"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("raw-fence at=loop:0 tensor=1 action=1"), std::string::npos) << text;
    EXPECT_EQ(instructions(), before);
    EXPECT_EQ(function.getStructMetaData<GirFenceCoverage>(kGirFenceCoverageKey), nullptr);
}

// Lowering may split ONE GIR block across several asm blocks -- a conditionally-issued movement
// branches over itself, as the sparse metadata load does under wave separation.  The frame
// contract never names that seam, so the distance between two touches must be counted in GIR
// blocks: crossing it is not a trip.  Counting asm blocks aged a single trip twice, and at ring 2
// that reads as a whole period, which retires a producer that is still in flight.
TEST(GirFrameAnalysisTest, ASeamInsideOneGirBlockIsNotDistance) {
    Function function("seam");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* pre = function.createBasicBlock("pre");
    BasicBlock* head = function.createBasicBlock("head");
    BasicBlock* guarded = function.createBasicBlock("guarded");
    BasicBlock* join = function.createBasicBlock("join");
    function.addEdge(pre, head);
    function.addEdge(head, guarded);
    function.addEdge(head, join);
    function.addEdge(guarded, join);
    function.addEdge(join, head);

    // Every action anchors on 0, so all three blocks lower from one GIR block.
    StinkyInstruction* write = createTensorLoadInBlock(head, GfxArchID::Gfx1250, 0, 8);
    write->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 0, -1, true}}});
    StinkyInstruction* guardedWrite = createTensorLoadInBlock(guarded, GfxArchID::Gfx1250, 16, 24);
    guardedWrite->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 1, 2, 0, 0, -1, true}}});
    StinkyInstruction* read = createDsReadB128InBlock(join, GfxArchID::Gfx1250, 0, 20);
    read->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 0, -1, true}}});
    function.setStringMetaData(kGirFrameContractKey,
                               "gir-frame-contract\n"
                               "gen 0  ring=2 entry=0\n"
                               "incoming  dst=0 src=0 gen=0 value=1 relative=1\n");
    setFunctionNumWaves(function, 2);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    EXPECT_TRUE(frames.insideOneGirBlock(head, guarded));
    EXPECT_TRUE(frames.insideOneGirBlock(head, join));
    EXPECT_TRUE(frames.insideOneGirBlock(guarded, join));
    // The back edge IS the rotation; freeing it stops the trip from counting at all.
    EXPECT_TRUE(frames.isBackEdge(join, head));
    EXPECT_FALSE(frames.insideOneGirBlock(join, head));
    // `pre` lowers from no GIR block, so nothing about it is inside one.
    EXPECT_FALSE(frames.insideOneGirBlock(pre, head));

    std::set<int> gaps;
    for (const GirFrameHazard& hazard :
         analyses.getResult<GirFrameHazardAnalysis>(function).hazards)
        if (hazard.kind == GirHazardKind::RAW && hazard.producer == write &&
            hazard.consumer == read)
            gaps.insert(hazard.gap);
    // The write and the read run on the same trip with two seams between them, so 0 and only 0 --
    // counting asm blocks reported 1 on the short arm and 2 on the guarded one.
    EXPECT_EQ(gaps, (std::set<int>{0}));
}

// A workgroup barrier is a rendezvous, so it cannot stand where only some agents arrive. Lowering
// branches a conditionally-issued movement over itself, and the solver picks a slot per ASM block,
// so a cut whose deadline is that movement used to land inside the seam -- half the waves then ran
// one more barrier per trip than the rest, and the workgroup drifted apart. The GIR block is the
// unit: the fence belongs ahead of the branch that does the skipping.
TEST(GirFrameAnalysisTest, AFenceNeverStandsInASeamOnlySomeAgentsEnter) {
    Function function("seam_fence");
    setFunctionArch(function, GfxArchID::Gfx1250);
    setFunctionNumWaves(function, 2);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* head = function.createBasicBlock("head");
    BasicBlock* guarded = function.createBasicBlock("guarded");
    BasicBlock* join = function.createBasicBlock("join");
    BasicBlock* exit = function.createBasicBlock("exit");
    function.addEdge(entry, head);
    function.addEdge(head, guarded);
    function.addEdge(head, join);
    function.addEdge(guarded, join);
    function.addEdge(join, exit);

    // head/guarded/join are one GIR block (anchor 1); the guard branch belongs to the action it
    // skips, exactly as the metadata lowering emits it.
    StinkyInstruction* producer = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    producer->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    AsmIRBuilder headBuilder(*head, GfxArchID::Gfx1250);
    StinkyInstruction* guardBranch =
        headBuilder.create(getMCIDByUOp(GFX::s_cbranch_scc1, GfxArchID::Gfx1250));
    guardBranch->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Tensor, {}});
    StinkyInstruction* seamRead = createDsReadB128InBlock(guarded, GfxArchID::Gfx1250, 0, 20);
    seamRead->addModifier<GirActionData>(
        GirActionData{2, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    StinkyInstruction* joinRead = createDsReadB128InBlock(join, GfxArchID::Gfx1250, 8, 28);
    joinRead->addModifier<GirActionData>(
        GirActionData{3, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, kFenceContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    // `head` branches around `guarded`; `join` is on every path, and `head` is where they enter.
    EXPECT_EQ(frames.girSkipSource(guarded), head);
    EXPECT_EQ(frames.girSkipSource(join), nullptr);
    EXPECT_EQ(frames.girSkipSource(head), nullptr);
    EXPECT_EQ(frames.girSkipSource(entry), nullptr);

    const auto barriers = [](BasicBlock* block) {
        int count = 0;
        for (IRBase& node : *block)
            if (auto* inst = dyn_cast<StinkyInstruction>(&node))
                if (isBarrierSignal(*inst)) ++count;
        return count;
    };
    PassContext context;
    context.setGemmTileConfig(function.getGemmTileConfig());
    createGirFencePlacementPass()->run(function, context, analyses);
    // The cross-agent RAW into the seam is real and must be cut -- but not where half the waves
    // would never arrive.
    EXPECT_EQ(barriers(guarded), 0) << "a rendezvous inside the seam desynchronizes the workgroup";
    EXPECT_EQ(barriers(head), 1);
}

// entry -> outer -> inner -> drain -> innerEnd -> outerEnd, where `outer` and `inner` can branch to
// their ends. `entry` stores into LDS and `drain` reads it.
struct DivergentBranches {
    Function function{"divergent_branches"};
    std::map<std::string, BasicBlock*> blocks;

    /// `inside` is the operand a fill at the head of `inner` writes, or one of these.
    static constexpr int kNothing = -1, kNoActionData = -2;

    explicit DivergentBranches(const char* contract, int inside = kNothing, int ring = 1) {
        setFunctionArch(function, GfxArchID::Gfx1250);
        setFunctionNumWaves(function, 2);
        const std::vector<std::string> names = {"entry", "outer",    "inner",
                                                "drain", "innerEnd", "outerEnd"};
        for (const std::string& name : names) blocks[name] = function.createBasicBlock(name);
        for (size_t i = 0; i + 1 < names.size(); ++i)
            function.addEdge(blocks[names[i]], blocks[names[i + 1]]);
        function.addEdge(blocks["outer"], blocks["outerEnd"]);
        function.addEdge(blocks["inner"], blocks["innerEnd"]);

        StinkyInstruction* fill =
            createTensorLoadInBlock(blocks["entry"], GfxArchID::Gfx1250, 0, 8);
        // With a ring of two the fill and the read go to the buffers generation 0 points at.
        const auto access = [&](bool isWrite) {
            return ring == 1 ? GirAccessData{isWrite, 0, 1, -1, 0, 0, true}
                             : GirAccessData{isWrite, 0, ring, 0, isWrite ? 1 : 0, -1, true};
        };
        fill->addModifier<GirActionData>(
            GirActionData{0, 0, GirActionKind::Tensor, {access(true)}});
        for (const char* name : {"outer", "inner"}) {
            AsmIRBuilder builder(*blocks[name], GfxArchID::Gfx1250);
            if (inside != kNothing && blocks[name] == blocks["inner"]) {
                StinkyInstruction* second =
                    createTensorLoadInBlock(blocks[name], GfxArchID::Gfx1250, 16, 24);
                if (inside != kNoActionData)
                    second->addModifier<GirActionData>(
                        GirActionData{2,
                                      2,
                                      GirActionKind::Tensor,
                                      {GirAccessData{true, inside, 1, -1, 0, 0, true}}});
            }
            builder.create(getMCIDByUOp(GFX::s_cbranch_scc1, GfxArchID::Gfx1250));
        }
        StinkyInstruction* read =
            createDsReadB128InBlock(blocks["drain"], GfxArchID::Gfx1250, 0, 20);
        read->addModifier<GirActionData>(GirActionData{1, 1, GirActionKind::Ds, {access(false)}});
        function.setStringMetaData(kGirFrameContractKey, contract);
    }

    /// The labels of the blocks that hold a workgroup barrier once the fences are placed, or the
    /// refusal.
    std::vector<std::string> fences() {
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        PassContext context;
        context.setGemmTileConfig(function.getGemmTileConfig());
        createGirFencePlacementPass()->run(function, context, analyses);
        if (context.isKernelRejected()) return {"refused"};
        std::vector<std::string> out;
        for (BasicBlock& block : function)
            for (IRBase& node : block)
                if (auto* inst = dyn_cast<StinkyInstruction>(&node))
                    if (isBarrierSignal(*inst)) out.push_back(block.getLabel());
        return out;
    }
};

// Each block here is its own GIR block, so no seam says that only some agents reach `drain`. The
// producer does: a fence there would keep the agents that did not branch waiting for the others.
TEST(GirFrameAnalysisTest, AFenceStandsAheadOfTheOutermostDivergentBranch) {
    using Labels = std::vector<std::string>;
    EXPECT_EQ(DivergentBranches("gir-frame-contract\n").fences(), Labels{"drain"});
    EXPECT_EQ(DivergentBranches("gir-frame-contract\ndivergent label=innerEnd\n").fences(),
              Labels{"inner"});
    EXPECT_EQ(DivergentBranches("gir-frame-contract\ndivergent label=innerEnd\n"
                                "divergent label=outerEnd\n")
                  .fences(),
              Labels{"outer"});
}

TEST(GirFrameAnalysisTest, AFenceDoesNotLeaveADivergentRegionPastMemoryItMoves) {
    // Operand 0 is what the fence keeps `drain` from reading early.
    for (int inside : {DivergentBranches::kNoActionData, 0})
        EXPECT_EQ(
            DivergentBranches("gir-frame-contract\ndivergent label=outerEnd\n", inside).fences(),
            std::vector<std::string>{"refused"});
}

// As with decoupled prefetch: some agents fill another operand on their arm, which the fence is not
// there for.
TEST(GirFrameAnalysisTest, AFenceLeavesADivergentRegionPastAFillItDoesNotCover) {
    EXPECT_EQ(DivergentBranches("gir-frame-contract\ndivergent label=outerEnd\n", 1).fences(),
              std::vector<std::string>{"outer"});
}

// The agents on the arm swap an LDS address in each trip of a loop, so the block the fence is
// hoisted to runs under other frames than the one the fence was placed in.
TEST(GirFrameAnalysisTest, AFenceLeavesADivergentRegionPastASwap) {
    DivergentBranches kernel(
        "gir-frame-contract\n"
        "gen 0  ring=2 entry=0\n"
        "incoming  dst=1 src=0 gen=0 value=1 relative=1\n"
        "divergent label=outerEnd\n",
        DivergentBranches::kNothing, 2);
    kernel.function.addEdge(kernel.blocks["outerEnd"], kernel.blocks["entry"]);
    kernel.function.addEdge(kernel.blocks["outerEnd"], kernel.function.createBasicBlock("exit"));
    const std::vector<std::string> fences = kernel.fences();
    EXPECT_NE(std::find(fences.begin(), fences.end(), "outer"), fences.end());
    for (const std::string& label : fences)
        EXPECT_TRUE(label == "entry" || label == "outer" || label == "outerEnd") << label;

    // The fence in `outer` still says what it covers under the frame it runs in: the fill ahead of
    // it ran under the same one.
    const auto* coverage =
        kernel.function.getStructMetaData<GirFenceCoverage>(kGirFenceCoverageKey);
    ASSERT_NE(coverage, nullptr);
    size_t filed = 0;
    for (const auto& [fence, byFrame] : coverage->fences) {
        if (fence->getParent() != kernel.blocks["outer"]) continue;
        for (const auto& [frame, covered] : byFrame) {
            ++filed;
            EXPECT_TRUE(std::any_of(covered.begin(), covered.end(), [&](const GirFrameHazard& h) {
                return h.kind == GirHazardKind::RAW && h.producerFrame == frame;
            }));
        }
    }
    EXPECT_EQ(filed, 2u);
}

// The two arms of an if/else are both divergent, and the block they join in is not.
TEST(GirFrameAnalysisTest, ADivergentRegionHoldsBothArmsUpToTheirJoin) {
    Function function("divergent_arms");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* head = function.createBasicBlock("head");
    BasicBlock* even = function.createBasicBlock("even");
    BasicBlock* odd = function.createBasicBlock("odd");
    BasicBlock* join = function.createBasicBlock("join");
    function.addEdge(head, even);
    function.addEdge(head, odd);
    function.addEdge(even, join);
    function.addEdge(odd, join);
    StinkyInstruction* fill = createTensorLoadInBlock(head, GfxArchID::Gfx1250, 0, 8);
    fill->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    function.setStringMetaData(kGirFrameContractKey, "gir-frame-contract\ndivergent label=odd\n");
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    ASSERT_EQ(frames.divergentRegions.size(), 1u);
    EXPECT_EQ(frames.divergentRegions[0].source, head);
    EXPECT_EQ(frames.divergentRegions[0].blocks,
              (std::unordered_set<const BasicBlock*>{even, odd}));
    EXPECT_EQ(frames.divergentRegionOf(join), nullptr);
}

// The latch of a loop that ends right ahead of the label falls through to it. Only the branch that
// jumps there parts the agents.
TEST(GirFrameAnalysisTest, ALoopLatchAheadOfADivergentLabelIsNoDivergentBranch) {
    Function function("divergent_past_loop");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* head = function.createBasicBlock("head");
    BasicBlock* row = function.createBasicBlock("row");
    BasicBlock* exit = function.createBasicBlock("exit");
    function.addEdge(head, row);
    function.addEdge(head, exit);
    function.addEdge(row, row);
    function.addEdge(row, exit);
    StinkyInstruction* fill = createTensorLoadInBlock(head, GfxArchID::Gfx1250, 0, 8);
    fill->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
    for (const auto& [block, target] : {std::pair{head, "exit"}, std::pair{row, "row"}}) {
        AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
        StinkyInstruction* branch =
            builder.create(getMCIDByUOp(GFX::s_cbranch_scc1, GfxArchID::Gfx1250));
        branch->addModifier<LabelData>(LabelData{target});
    }
    function.setStringMetaData(kGirFrameContractKey, "gir-frame-contract\ndivergent label=exit\n");
    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);
    ASSERT_EQ(frames.divergentRegions.size(), 1u);
    EXPECT_EQ(frames.divergentRegions[0].source, head);
    EXPECT_EQ(frames.divergentRegions[0].blocks, (std::unordered_set<const BasicBlock*>{row}));
}

// head -> body -> latch -> exit, a loop that agents leave from `head` on different trips. No block
// in it is on every agent's path, and neither is any place ahead of the branch.
TEST(GirFrameAnalysisTest, AFenceInALoopThatAgentsLeaveOnDifferentTripsIsRefused) {
    for (const bool fenceInside : {true, false}) {
        Function function("divergent_loop_exit");
        setFunctionArch(function, GfxArchID::Gfx1250);
        setFunctionNumWaves(function, 2);
        BasicBlock* entry = function.createBasicBlock("entry");
        BasicBlock* head = function.createBasicBlock("head");
        BasicBlock* body = function.createBasicBlock("body");
        BasicBlock* latch = function.createBasicBlock("latch");
        BasicBlock* exit = function.createBasicBlock("exit");
        function.addEdge(entry, head);
        function.addEdge(head, body);
        function.addEdge(head, exit);
        function.addEdge(body, latch);
        function.addEdge(latch, head);
        function.addEdge(latch, exit);
        for (const auto& [block, target] : {std::pair{head, "exit"}, std::pair{latch, "head"}}) {
            AsmIRBuilder builder(*block, GfxArchID::Gfx1250);
            StinkyInstruction* branch =
                builder.create(getMCIDByUOp(GFX::s_cbranch_scc1, GfxArchID::Gfx1250));
            branch->addModifier<LabelData>(LabelData{target});
        }
        StinkyInstruction* fill = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
        fill->addModifier<GirActionData>(GirActionData{
            0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, true}}});
        StinkyInstruction* read =
            createDsReadB128InBlock(fenceInside ? body : exit, GfxArchID::Gfx1250, 0, 20);
        read->addModifier<GirActionData>(
            GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, true}}});
        function.setStringMetaData(kGirFrameContractKey,
                                   "gir-frame-contract\ndivergent label=exit\n");
        AnalysisManager analyses;
        registerAllAnalyses(analyses);
        PassContext context;
        context.setGemmTileConfig(function.getGemmTileConfig());
        createGirFencePlacementPass()->run(function, context, analyses);
        EXPECT_EQ(context.isKernelRejected(), fenceInside);
    }
}

constexpr const char* kPrunedStateContract =
    "gir-frame-contract\n"
    "gen 0  ring=2 entry=0\n"
    "incoming  dst=2 src=0 gen=0 value=1\n"
    "requires  dst=2 src=0 gen=0 values=1\n";

// A state admitted into a block it can never leave is dropped by the prune below -- lowering
// spells one GIR edge as a chain of scaffold branches that carry no action for a `requires` to
// name, so an arm enters a branch it cannot take and is only refused further on.  The edge map is
// built afterwards and used to be built from the successor list alone, so it still NAMED the
// dropped state.  A walk handed that successor finds a node the graph does not hold, which reads
// as running off the end of the graph rather than as the dead end it is.
TEST(GirFrameAnalysisTest, APrunedStateIsNeverNamedAsASuccessor) {
    Function function("pruned_state");
    setFunctionArch(function, GfxArchID::Gfx1250);
    BasicBlock* entry = function.createBasicBlock("entry");
    BasicBlock* keep = function.createBasicBlock("keep");
    BasicBlock* scaffold = function.createBasicBlock("scaffold");
    BasicBlock* sink = function.createBasicBlock("sink");
    function.addEdge(entry, keep);
    function.addEdge(entry, scaffold);
    function.addEdge(keep, sink);
    function.addEdge(scaffold, sink);

    StinkyInstruction* produce = createTensorLoadInBlock(entry, GfxArchID::Gfx1250, 0, 8);
    produce->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 2, -1, 0, 0, false}}});
    StinkyInstruction* advance = createTensorLoadInBlock(keep, GfxArchID::Gfx1250, 16, 24);
    advance->addModifier<GirActionData>(
        GirActionData{3, 3, GirActionKind::Tensor, {GirAccessData{true, 0, 2, 0, 1, -1, false}}});
    // The scaffold arm carries NO GIR action, so nothing on it can satisfy the `requires`.
    AsmIRBuilder scaffoldBuilder(*scaffold, GfxArchID::Gfx1250);
    scaffoldBuilder.create(getMCIDByUOp(GFX::s_nop, GfxArchID::Gfx1250));
    StinkyInstruction* consume = createDsReadB128InBlock(sink, GfxArchID::Gfx1250, 0, 20);
    consume->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, -1, -1, false}}});
    function.setStringMetaData(kGirFrameContractKey, kPrunedStateContract);

    AnalysisManager analyses;
    registerAllAnalyses(analyses);
    const auto& frames = analyses.getResult<GirFrameAnalysis>(function);

    // The fixture must actually prune, or the invariant below is vacuous.
    ASSERT_TRUE(frames.frames(scaffold).empty())
        << "fixture no longer strands a state; it cannot cover the edge map";

    for (const auto& [node, successors] : frames.edges) {
        for (const GirFrameNode& successor : successors) {
            EXPECT_NE(frames.edges.find(successor), frames.edges.end())
                << "edge names a frame state the graph does not hold";
        }
    }
}
