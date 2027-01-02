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

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string_view>
#include <tuple>
#include <vector>

#include "TestHelpers.hpp"
#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/asm/Layer2BarrierOverlapAnalysis.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/HWModel.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/BuildDefUseChain.hpp"
#include "stinkytofu/transforms/asm/InsertClusterBarrierPass.hpp"
#include "stinkytofu/transforms/asm/InsertWaitAluPass.hpp"
#include "stinkytofu/transforms/asm/StinkyDAGSchedulerPass.hpp"
#include "stinkytofu/transforms/asm/StinkyMergeBarrierPass.hpp"
#include "stinkytofu/transforms/logical/ToStinkyAsmPass.hpp"
#include "transforms/asm/dag/RegionDAG.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

static int countStinkyInstructions(const BasicBlock& bb) {
    int count = 0;
    for (const IRBase& ir : bb) {
        if (ir.getType() == IRBase::IRType::StinkyTofu) count++;
    }
    return count;
}

// Adds a hard scheduling constraint edge directly into \p graph/\p inDegree,
// mirroring what StinkyDAGSchedulerPass.cpp does: reject edges that would form
// a cycle, otherwise merge into the same graph used for the register-dependency
// DAG.
static bool addHardConstraint(std::vector<std::unordered_set<unsigned>>& graph,
                              std::vector<unsigned>& inDegree, unsigned predecessor,
                              unsigned successor) {
    if (graph[predecessor].contains(successor)) return true;
    if (dag::hasPath(graph, successor, predecessor)) return false;
    graph[predecessor].insert(successor);
    ++inDegree[successor];
    return true;
}

TEST(HardSchedulingConstraintMergeTest, MergesConstraintsIntoBaseDagAndPreservesReadinessOrder) {
    // Base DAG descendants: barrierAfter -> tensorLoad and barrierBefore ->
    // dsLoad.
    std::vector<std::unordered_set<unsigned>> graph(4);
    graph[0].insert(1);
    graph[2].insert(3);
    std::vector<unsigned> inDegree{0, 1, 0, 1};

    ASSERT_TRUE(addHardConstraint(graph, inDegree, 0,
                                  2));                      // barrierAfter -> barrierBefore
    ASSERT_TRUE(addHardConstraint(graph, inDegree, 1, 2));  // tensorLoad -> barrierBefore
    ASSERT_TRUE(addHardConstraint(graph, inDegree, 1, 3));  // tensorLoad -> dsLoad

    EXPECT_EQ(inDegree[0], 0u);
    EXPECT_EQ(inDegree[1], 1u);
    EXPECT_EQ(inDegree[2], 2u);  // base 0->2 (none) + constraints 0->2, 1->2
    EXPECT_EQ(inDegree[3], 2u);  // base 2->3 + constraint 1->3

    // Simulate Kahn's algorithm and check the readiness order the constraints
    // impose.
    unsigned order[] = {0, 1, 2, 3};
    for (unsigned i = 0; i < 4; ++i) {
        EXPECT_EQ(inDegree[order[i]], 0u)
            << "node " << order[i] << " should be ready at step " << i;
        for (unsigned successor : graph[order[i]]) --inDegree[successor];
    }
}

TEST(HardSchedulingConstraintMergeTest, SkipsCycleAndPreservesScheduleCompleteness) {
    std::vector<std::unordered_set<unsigned>> graph(3);
    graph[0].insert(1);
    graph[1].insert(2);
    std::vector<unsigned> inDegree{0, 1, 1};

    EXPECT_FALSE(addHardConstraint(graph, inDegree, 2,
                                   0));                     // Would close 0 -> 1 -> 2 -> 0.
    EXPECT_EQ(inDegree, (std::vector<unsigned>{0, 1, 1}));  // Rejected edge left no trace.

    unsigned scheduled = 0;
    for (unsigned node = 0; node < 3; ++node) {
        ASSERT_EQ(inDegree[node], 0u);
        ++scheduled;
        for (unsigned successor : graph[node]) --inDegree[successor];
    }
    EXPECT_EQ(scheduled, 3u);
}

TEST(HardSchedulingConstraintMergeTest, WaitsForBaseDagAndHardConstraintReadiness) {
    // C requires both the base edge A -> C and the independent hard link B -> C.
    std::vector<std::unordered_set<unsigned>> graph(3);
    graph[0].insert(2);
    std::vector<unsigned> inDegree{0, 0, 1};
    ASSERT_TRUE(addHardConstraint(graph, inDegree, 1, 2));
    EXPECT_EQ(inDegree[2], 2u);

    --inDegree[2];  // A completes first.
    EXPECT_NE(inDegree[2], 0u);
    --inDegree[2];  // B completes.
    EXPECT_EQ(inDegree[2], 0u);
}

class DAGSchedulerPassTest : public ::testing::Test {
   protected:
    GfxArchID arch = GfxArchID::Gfx1250;
    GemmTileConfig config;
    std::unique_ptr<Function> func;
    BasicBlock* bb = nullptr;
    std::unique_ptr<Pass> pass;
    AnalysisManager am;

    void SetUp() override {
        // Reset both wholesale. Some tests call SetUp() again mid-test to get a
        // fresh block (DsIssueCostSharesThePipeBetweenWaves runs three
        // configurations that way), so anything not cleared here leaks from one
        // run into the next.
        //
        // am in particular: analyses are cached by BasicBlock*, and the old
        // Function is freed just below before the new one is allocated, so the
        // new "entry" block frequently lands on the address the previous one
        // had. Reusing the manager then serves that stale cache entry for a
        // block that only looks like the old one. Whether the address is
        // actually recycled depends on the allocation history of everything
        // that ran before, which is why it surfaced as an order-dependent
        // failure rather than a reliable one.
        config = GemmTileConfig{};
        config.arch[0] = 12;
        config.arch[1] = 5;
        config.arch[2] = 0;
        am = AnalysisManager{};
        func = std::make_unique<Function>("dag_sched_test");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("entry");
        pass = createStinkyDAGSchedulerPass();
        registerAllAnalyses(am);
    }

    void TearDown() override {
        pass.reset();
        func.reset();
        bb = nullptr;
    }

    void runPass() {
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        pass->run(*func, ctx, am);
    }

    void runPassWithUnrollGemm(bool dsSpread = true) {
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsSpread = dsSpread;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
    }

    // Queue model on: the depth is the WMMA's own hardware metadata, and it only applies
    // when the cover is positive.
    void runPassWithWmmaQueue(int coverCycles) {
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.wmmaQueueCoverCycles = coverCycles;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
    }

    // The WMMA issue queue's depth is hardware metadata (5 for v_wmma_scale*, 8 otherwise).
    int hardwareWmmaQueueDepth() const {
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr || !isMatrixInstruction(*inst)) continue;
            const int depth = inst->getHwInstDesc()->wmmaQueueDepth;
            if (depth > 0) return depth;
        }
        return 1;
    }

    struct LoopHeadBarriers {
        StinkyInstruction* headSignal = nullptr;
        StinkyInstruction* headWait = nullptr;
        StinkyInstruction* laterSignal = nullptr;
        StinkyInstruction* laterWait = nullptr;
    };

    // Independent WMMAs, a before-only all-wave pair, ds_loads consuming its LDS token, then
    // a later pair carrying that same token. This is the A -> ds_load -> B token chain.
    LoopHeadBarriers buildLoopHeadBarrierCase() {
        LoopHeadBarriers out;
        for (int i = 0; i < 12; ++i)
            createWmmaScaleF8(/*destStart=*/1000 + i * 16, /*src0Start=*/3000 + i * 16);
        std::tie(out.headSignal, out.headWait) = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
        for (int i = 0; i < 4; ++i)
            createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/800 + i, /*ldsToken=*/0);
        for (int i = 0; i < 4; ++i)
            createWmmaScaleF8(/*destStart=*/500 + i * 16, /*src0Start=*/100 + i * 8);
        std::tie(out.laterSignal, out.laterWait) =
            createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
        createMovableDsLoad(/*destReg=*/180, /*addrReg=*/820, /*ldsToken=*/1);
        createWmmaScaleF8(/*destStart=*/700, /*src0Start=*/180);
        return out;
    }

    // The first pair is after-only because its matching ds_load precedes it. The second pair is
    // before-only, but is in the middle of the loop region and must not use the loop-head rule.
    LoopHeadBarriers buildMidLoopBarrierCase() {
        LoopHeadBarriers out;
        for (int i = 0; i < 12; ++i)
            createWmmaScaleF8(/*destStart=*/1000 + i * 16, /*src0Start=*/3000 + i * 16);
        createMovableDsLoad(/*destReg=*/100, /*addrReg=*/800, /*ldsToken=*/9);
        createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);
        // More than one queue depth of them, so the estimator's own placement for the pair
        // below is distinguishable from the head threshold the pair must not take.
        for (int i = 0; i < 12; ++i)
            createWmmaScaleF8(/*destStart=*/500 + i * 16, /*src0Start=*/3400 + i * 16);
        std::tie(out.headSignal, out.headWait) = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
        for (int i = 0; i < 4; ++i)
            createMovableDsLoad(/*destReg=*/200 + i * 8, /*addrReg=*/820 + i, /*ldsToken=*/0);
        for (int i = 0; i < 4; ++i)
            createWmmaScaleF8(/*destStart=*/700 + i * 16, /*src0Start=*/200 + i * 8);
        return out;
    }

    // Make bb the header of a reachable single-BB loop. This is the shape the scheduler's
    // LoopAnalysis uses to attach a Loop* to the ready queue.
    void makeCurrentBlockLoopHeader() {
        bb->addSuccessor(bb);
    }

    static int wmmaCountBefore(const BasicBlock& block, const StinkyInstruction* target) {
        int count = 0;
        for (const IRBase& ir : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == target) return count;
            if (isMatrixInstruction(*inst)) ++count;
        }
        return -1;
    }

    // Run with the tensor_load_to_lds credit-pool throttle enabled.
    // distributeGlobalRead routes tensor loads into globalReadQueue;
    // depth/latency configure the in-flight credit pool.
    void runPassWithGlobalReadThrottle(int depth, int drainLatency) {
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.distributeGlobalRead = true;
        pfc.dagFeatures.globalReadQueueDepth = depth;
        pfc.dagFeatures.globalReadDrainLatency = drainLatency;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
    }

    // Run with the ds_read credit queue sized to queueDepth. drainLatency feeds the barrier
    // timing only.
    void runPassWithDsCredits(int queueDepth, int drainLatency = 64) {
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsReadQueueDepth = queueDepth;
        pfc.dagFeatures.dsReadDrainLatency = drainLatency;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
    }

    // Linearized mnemonic order of a block (skips PHIs and non-Stinky IR).
    static std::vector<std::string> mnemonicSequence(const BasicBlock& block) {
        std::vector<std::string> seq;
        for (const IRBase& ir : block) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* inst = cast<StinkyInstruction>(&ir);
            const HwInstDesc* hw = inst->getHwInstDesc();
            if (!hw || !hw->mnemonic) continue;
            seq.push_back(hw->mnemonic);
        }
        return seq;
    }

    // Largest run of consecutive tensor_load_to_lds in a mnemonic sequence.
    static int maxConsecutiveTensorLoads(const std::vector<std::string>& seq) {
        int run = 0, best = 0;
        for (const std::string& m : seq) {
            if (m == "tensor_load_to_lds") {
                run++;
                best = std::max(best, run);
            } else {
                run = 0;
            }
        }
        return best;
    }

    // Largest run of consecutive ds_load_b128 in a mnemonic sequence
    // (gfx1250's actual mnemonic for this op; see Gfx1250Instructions.def).
    static int maxConsecutiveDsReads(const std::vector<std::string>& seq) {
        int run = 0, best = 0;
        for (const std::string& m : seq) {
            if (m == "ds_load_b128") {
                run++;
                best = std::max(best, run);
            } else {
                run = 0;
            }
        }
        return best;
    }

    // Build a single-BB self-loop so the scheduler uses the loop-aware CDNA5
    // path. Returns the loop body BB with the branch already appended.
    BasicBlock* buildLoopBB(const char* label = "loop_body") {
        BasicBlock* body = func->createBasicBlock(label);
        body->addSuccessor(body);
        return body;
    }

    static StinkyInstruction* createSCbranchInBlock(BasicBlock* bb, GfxArchID arch) {
        AsmIRBuilder builder(*bb, arch);
        return builder.create(getMCIDByUOp(GFX::s_cbranch_scc0, arch));
    }

    StinkyInstruction* createWmmaF32_16x16x16_bf16_in(BasicBlock* targetBB, int destStart,
                                                      int src0Start) {
        AsmIRBuilder builder(*targetBB, arch);
        const HwInstDesc* desc = getMCIDByUOp(GFX::v_wmma_f32_16x16x16_bf16, arch);
        if (!desc) return nullptr;
        StinkyInstruction* inst = builder.create(desc);
        inst->addDestReg(StinkyRegister("v", destStart, 8));
        inst->addSrcReg(StinkyRegister("v", src0Start, 8));
        inst->addSrcReg(StinkyRegister("v", src0Start, 8));
        inst->addSrcReg(StinkyRegister("v", destStart, 8));
        return inst;
    }

    StinkyInstruction* createWmmaF32_16x16x16_bf16(int destStart, int src0Start) {
        return createWmmaF32_16x16x16_bf16_in(bb, destStart, src0Start);
    }

    // v_wmma_scale_f32_16x16x128_f8f6f4 with F8 (FP8) input matrix formats. Its
    // cost is {issue=1, latency=8}, so the co-issue latency window stays open
    // right after issue, which is what exercises the co-exec hazard gate.
    // src VGPRs: v[src0Start:src0Start+8) (src0/src1) and
    // v[destStart:destStart+8) (acc).
    StinkyInstruction* createWmmaScaleF8_in(BasicBlock* targetBB, int destStart, int src0Start) {
        AsmIRBuilder builder(*targetBB, arch);
        const HwInstDesc* desc = getMCIDByUOp(GFX::v_wmma_scale_f32_16x16x128_f8f6f4, arch);
        if (!desc) return nullptr;
        StinkyInstruction* inst = builder.create(desc);
        inst->addDestReg(StinkyRegister("v", destStart, 8));
        inst->addSrcReg(StinkyRegister("v", src0Start, 8));
        inst->addSrcReg(StinkyRegister("v", src0Start, 8));
        inst->addSrcReg(StinkyRegister("v", destStart, 8));
        MatrixFmtModifiers fmtMod;
        fmtMod.fmtA = MatrixFmt::FP8;
        fmtMod.fmtB = MatrixFmt::FP8;
        inst->addModifier(fmtMod);
        return inst;
    }

    StinkyInstruction* createWmmaScaleF8(int destStart, int src0Start) {
        return createWmmaScaleF8_in(bb, destStart, src0Start);
    }

    // Same opcode as createWmmaScaleF8, but FP4/FP4 operands: costOverride
    // (Gfx1250Instructions.def) drops its cost from {1,8} to {1,4}.
    StinkyInstruction* createWmmaScaleF4(int destStart, int src0Start) {
        AsmIRBuilder builder(*bb, arch);
        const HwInstDesc* desc = getMCIDByUOp(GFX::v_wmma_scale_f32_16x16x128_f8f6f4, arch);
        if (!desc) return nullptr;
        StinkyInstruction* inst = builder.create(desc);
        inst->addDestReg(StinkyRegister("v", destStart, 8));
        inst->addSrcReg(StinkyRegister("v", src0Start, 8));
        inst->addSrcReg(StinkyRegister("v", src0Start, 8));
        inst->addSrcReg(StinkyRegister("v", destStart, 8));
        MatrixFmtModifiers fmtMod;
        fmtMod.fmtA = MatrixFmt::FP4;
        fmtMod.fmtB = MatrixFmt::FP4;
        inst->addModifier(fmtMod);
        // builder.create() does not re-run this on a modifier added after the
        // fact (only updateHwInstDesc() does); without it latencyCycles stays
        // the base 8 and the FP4 override never takes effect.
        inst->resolveMatrixFmtOverrides();
        return inst;
    }

    StinkyInstruction* createMovableDsLoad(int destReg, int addrReg, int ldsToken) {
        StinkyInstruction* inst = createDsReadB128InBlock(bb, arch, destReg, addrReg);
        inst->addSrcReg(StinkyRegister(RegType::LDS, ldsToken, 1));
        return inst;
    }

    // ds_loads on tokens no barrier carries. They raise the region's ds_load count so the
    // even-spread density (wmmaTotal / dsTotal windows per ds_load) drops to about one window.
    void createUnrelatedDsLoads(int count) {
        for (int i = 0; i < count; ++i)
            createMovableDsLoad(/*destReg=*/2000 + i * 4, /*addrReg=*/900 + i, /*ldsToken=*/50 + i);
    }

    // A tensor_load_to_lds with an LDS pseudo dest-reg so the DAG scheduler
    // treats it as movable (without LDS pseudo-regs hasSideEffect() makes it a
    // region boundary and it never enters globalReadQueue). Mirrors
    // createMovableDsLoad.
    StinkyInstruction* createMovableTensorLoad(BasicBlock* targetBB, int src0Reg, int src1Reg,
                                               int ldsToken) {
        StinkyInstruction* inst = createTensorLoadInBlock(targetBB, arch, src0Reg, src1Reg);
        inst->addDestReg(StinkyRegister(RegType::LDS, ldsToken, 1));
        return inst;
    }

    // global_prefetch_b8 (gfx1250 gl2-prefetch): reads vaddr =
    // v[vaddrReg:vaddrReg+2) (64-bit vgpr) and saddr = s[saddrReg:saddrReg+2)
    // (64-bit sreg). No destination, not HasSideEffect, so the scheduler treats
    // it as a movable op. Used to exercise the ValuVgprToVmemAddr hazard rule
    // against a prefetch consumer.
    StinkyInstruction* createGlobalPrefetchB8(BasicBlock* targetBB, int vaddrReg, int saddrReg) {
        AsmIRBuilder builder(*targetBB, arch);
        const HwInstDesc* desc = getMCIDByUOp(GFX::global_prefetch_b8, arch);
        if (!desc) return nullptr;
        StinkyInstruction* inst = builder.create(desc);
        inst->addSrcReg(StinkyRegister("v", vaddrReg, 2));
        inst->addSrcReg(StinkyRegister("s", saddrReg, 2));
        return inst;
    }

    // Run with the cluster-barrier SCC rule on/off. distributeGlobalRead mirrors
    // the gfx1250 pipeline so tensor loads take their normal queue.
    // Run with the cluster-barrier SCC rule on/off. distributeGlobalRead mirrors
    // the gfx1250 pipeline so tensor loads take their normal queue.
    void runPassWithClusterBarrier(bool clusterBarrier) {
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.distributeGlobalRead = true;
        pfc.dagFeatures.clusterBarrier = clusterBarrier;
        // The SCC / barrier rule is under test, not the ds_load pace: the setup ds_loads burst.
        pfc.dagFeatures.dsSpread = false;
        ctx.setPassFeatureConfig(pfc);
        if (testDumpEnabled()) {
            std::cerr << "\n=== INPUT (clusterBarrier=" << (clusterBarrier ? "on" : "off")
                      << "):" << scheduleOrder(*bb) << "\n";
        }
        pass->run(*func, ctx, am);
        if (testDumpEnabled()) {
            std::cerr << "\n=== OUTPUT (clusterBarrier=" << (clusterBarrier ? "on" : "off")
                      << "):" << scheduleOrder(*bb) << "\n";
        }
    }

    static bool testDumpEnabled() {
        static const bool enabled = std::getenv("STINKY_TEST_DUMP") != nullptr;
        return enabled;
    }

    // An `s_barrier_signal -1` / `s_barrier_wait -1` pair carrying LDS
    // pseudo-regs, so the DAG scheduler treats it as movable instead of a region
    // boundary. Mirrors what StinkyBuildImplicitDependencyPass derives from
    // MemTokenData.
    std::pair<StinkyInstruction*, StinkyInstruction*> createMovableWorkgroupBarrier(
        BasicBlock* targetBB, int ldsToken) {
        AsmIRBuilder builder(*targetBB, arch);
        auto make = [&](GFX uop) {
            StinkyInstruction* inst = builder.create(getMCIDByUOp(uop, arch));
            inst->addSrcReg(StinkyRegister(-1));  // all-wave (workgroup) split barrier
            inst->addSrcReg(StinkyRegister(RegType::LDS, ldsToken, 1));
            inst->addDestReg(StinkyRegister(RegType::LDS, ldsToken, 1));
            return inst;
        };
        StinkyInstruction* signal = make(GFX::s_barrier_signal);
        StinkyInstruction* wait = make(GFX::s_barrier_wait);
        return {signal, wait};
    }

    GirFrameAnalysis::Result syntheticGirFrames() const {
        GirFrameAnalysis::Result frames;
        frames.contract.loaded = true;
        for (BasicBlock& block : *func) {
            size_t instructionIndex = 0;
            for (IRBase& ir : block) {
                auto* inst = dyn_cast<StinkyInstruction>(&ir);
                if (!inst) continue;
                const auto* action = inst->getModifier<GirActionData>();
                if (!action) {
                    ++instructionIndex;
                    continue;
                }
                frames.actionInstructions[action->actionId].push_back(inst);
                auto [actionSpec, fresh] = frames.contract.actions.try_emplace(
                    action->actionId,
                    GirActionSpec{action->actionId, action->anchorAction, action->kind, {}});
                if (fresh) {
                    for (const GirAccessData& access : action->accesses) {
                        const size_t accessIndex = frames.contract.accesses.size();
                        actionSpec->second.accesses.push_back(accessIndex);
                        frames.contract.accesses.push_back(GirAccessSpec{
                            action->actionId, access.isWrite, access.genId, access.ring,
                            access.gdelta, access.absolute, access.crossAgent, access.operand});
                        frames.occurrences.push_back(
                            {inst, instructionIndex, accessIndex, GirFrame{}, access.operand});
                    }
                }
                ++instructionIndex;
            }
        }
        return frames;
    }

    void addGirFrameEdges(dag::RegionDAG& regionDag, const GirFrameHazardAnalysis::Result& hazards,
                          const GirPlanFenceCoverage& coverage) const {
        const GirFrameAnalysis::Result frames = syntheticGirFrames();
        const GirFenceWindowConstraints constraints =
            buildGirFenceWindowConstraints(frames, hazards, coverage);
        dag::addGirFrameHazardEdges(regionDag, hazards, coverage, constraints);
    }

    // `s_cmp_eq_u32 s<srcSgpr>, 0` with its implicit SCC dest attached (the
    // scheduler test path does not run StinkyBuildImplicitDependencyPass).
    StinkyInstruction* createSCmpWritingScc(BasicBlock* targetBB, int srcSgpr) {
        AsmIRBuilder builder(*targetBB, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_cmp_eq_u32, arch));
        inst->addSrcReg(StinkyRegister("s", srcSgpr, 1));
        inst->addSrcReg(StinkyRegister(0));
        inst->addDestReg(StinkyRegister::getSCCRegister());
        return inst;
    }

    StinkyInstruction* createSCbranchReadingScc(BasicBlock* targetBB) {
        AsmIRBuilder builder(*targetBB, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_cbranch_scc0, arch));
        inst->addSrcReg(StinkyRegister::getSCCRegister());
        return inst;
    }

    // `s_sub_u32 s<sgpr>, s<sgpr>, 1` -- writes an SGPR *and* SCC (carry-out).
    // The loop counter decrement: its SGPR result is read across the back edge
    // while its SCC result is dead, killed by the compare that follows.
    StinkyInstruction* createSSubWritingSgprAndScc(BasicBlock* targetBB, int sgpr) {
        AsmIRBuilder builder(*targetBB, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_sub_u32, arch));
        inst->addDestReg(StinkyRegister("s", sgpr, 1));
        inst->addDestReg(StinkyRegister::getSCCRegister());
        inst->addSrcReg(StinkyRegister("s", sgpr, 1));
        inst->addSrcReg(StinkyRegister(1));
        return inst;
    }

    // `s_cselect_b32 s<dst>, s<src>, 0` -- an SCC reader that is ordinary SALU
    // work, so unlike a branch the scheduler is free to move it anywhere its deps
    // allow.
    StinkyInstruction* createSCselectReadingScc(BasicBlock* targetBB, int destSgpr, int srcSgpr) {
        AsmIRBuilder builder(*targetBB, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_cselect_b32, arch));
        inst->addDestReg(StinkyRegister("s", destSgpr, 1));
        inst->addSrcReg(StinkyRegister("s", srcSgpr, 1));
        inst->addSrcReg(StinkyRegister(0));
        inst->addSrcReg(StinkyRegister::getSCCRegister());
        return inst;
    }

    struct TwoSccChains {
        StinkyInstruction* pinnedDef = nullptr;
        StinkyInstruction* pinnedReader = nullptr;
        StinkyInstruction* secondDef = nullptr;
        StinkyInstruction* secondReader = nullptr;
    };

    // Two SCC chains back to back across a barrier. Chain 1's reader overwrites s40, which the
    // barrier's tensor_load reads, so it reaches the barrier by that anti-dependency and the
    // rule pins chain 1 after the wait. Chain 2 is the next SCC writer, so the SCC
    // anti-dependency on chain 1's reader carries it below the barrier as well.
    TwoSccChains buildPinPropagatingSccChains(BasicBlock* body) {
        TwoSccChains out;
        createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
        for (int i = 0; i < 6; i++)
            createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i, /*ldsToken=*/i + 10);

        createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
        createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

        out.pinnedDef = createSSubWritingSgprAndScc(body, /*sgpr=*/90);
        out.pinnedReader = createSCselectReadingScc(body, /*destSgpr=*/40, /*srcSgpr=*/92);
        out.secondDef = createSCmpWritingScc(body, /*srcSgpr=*/91);
        out.secondReader = createSCselectReadingScc(body, /*destSgpr=*/93, /*srcSgpr=*/90);
        return out;
    }

    // The invariant the cluster-barrier SCC rule enforces: no workgroup barrier
    // may sit between the first and last scheduled member of an SCC def-use
    // chain. Which side of the barrier the chain ends up on is deliberately not
    // constrained.
    static bool barrierSplitsChain(const BasicBlock& block,
                                   const std::vector<StinkyInstruction*>& chain) {
        int lo = -1, hi = -1, idx = 0;
        std::vector<int> barrierPositions;
        for (const IRBase& ir : block) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* inst = cast<StinkyInstruction>(&ir);
            if (isBarrier(*inst)) barrierPositions.push_back(idx);
            for (const StinkyInstruction* member : chain) {
                if (inst != member) continue;
                if (lo < 0) lo = idx;
                hi = idx;
            }
            idx++;
        }
        for (int pos : barrierPositions)
            if (pos > lo && pos < hi) return true;
        return false;
    }

    // Scheduled index of the first `s_barrier_signal`, or -1.
    static int firstBarrierSignalPosition(const BasicBlock& block) {
        int idx = 0;
        for (const IRBase& ir : block) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* inst = cast<StinkyInstruction>(&ir);
            if (isBarrier(*inst) && isBarrierSignal(*inst)) return idx;
            idx++;
        }
        return -1;
    }

    // Scheduled order as indexed IR lines, for assertion failure messages and
    // dumps.
    static std::string scheduleOrder(const BasicBlock& block) {
        std::ostringstream os;
        int idx = 0;
        for (const IRBase& ir : block) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            os << "\n  " << idx++ << ": ";
            cast<StinkyInstruction>(&ir)->dump(os);
        }
        return os.str();
    }

    // Scheduled index of \p target, or -1.
    static int positionOf(const BasicBlock& block, const StinkyInstruction* target) {
        int idx = 0;
        for (const IRBase& ir : block) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            if (cast<StinkyInstruction>(&ir) == target) return idx;
            idx++;
        }
        return -1;
    }

    // Estimated cycles the schedule spends between \p from and \p to, counting
    // neither end. Same scale the scheduler plans on (a WMMA costs the co-issue
    // window it opens, anything else its issue cycles), so a distance measured
    // here is comparable to the cycle leads the passes are written against. -1 if
    // the two are not in this order.
    static int cyclesBetween(const BasicBlock& block, const StinkyInstruction* from,
                             const StinkyInstruction* to) {
        int total = 0;
        bool started = false;
        for (const IRBase& ir : block) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* inst = cast<StinkyInstruction>(&ir);
            if (inst == to) return started ? total : -1;
            if (started)
                total += isMatrixInstruction(*inst) ? inst->latencyCycles : inst->issueCycles;
            if (inst == from) started = true;
        }
        return -1;
    }

    // Scheduled index of the last `s_barrier_wait`, or -1.
    static int lastBarrierWaitPosition(const BasicBlock& block) {
        int idx = 0, last = -1;
        for (const IRBase& ir : block) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* inst = cast<StinkyInstruction>(&ir);
            if (isBarrier(*inst) && isBarrierWait(*inst)) last = idx;
            idx++;
        }
        return last;
    }

    StinkyInstruction* createExecNarrow(int srcSgpr) {
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_mov_b32, arch));
        inst->addDestReg(StinkyRegister::getEXECRegister(32));
        inst->addSrcReg(StinkyRegister("s", srcSgpr, 1));
        return inst;
    }

    StinkyInstruction* createExecReset() {
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_mov_b32, arch));
        inst->addDestReg(StinkyRegister::getEXECRegister(32));
        inst->addSrcReg(StinkyRegister(-1));
        return inst;
    }
};

// Integration check: collapse + schedule + expand together, through the real
// pass. See ExecMaskGroupingTest.cpp for isolated collapse/expand tests, and
// the ExecMaskGroup_* tests below for whether the scheduler treats a group as
// atomic.
TEST_F(DAGSchedulerPassTest, ExecMaskedRegion_PreservesSpanAndOrder) {
    createVAddInBlock(bb, arch, 40, 41, 42);
    createExecNarrow(10);
    createVAddInBlock(bb, arch, 0, 1, 2);
    createVAddInBlock(bb, arch, 3, 4, 5);
    createVAddInBlock(bb, arch, 6, 7, 8);
    createExecReset();
    createVAddInBlock(bb, arch, 50, 51, 52);

    const int n = countStinkyInstructions(*bb);
    runPass();

    EXPECT_EQ(countStinkyInstructions(*bb), n);
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        EXPECT_NE(cast<StinkyInstruction>(&ir)->getUnifiedOpcode(), GFX::EXEC_GROUP);
    }

    std::vector<int> destSeq;
    std::vector<bool> isExecWriteSeq;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        if (inst->getUnifiedOpcode() != GFX::s_mov_b32 &&
            inst->getUnifiedOpcode() != GFX::v_add_f32)
            continue;
        ASSERT_FALSE(inst->getDestRegs().empty());
        destSeq.push_back(static_cast<int>(inst->getDestReg(0).reg.idx));
        isExecWriteSeq.push_back(inst->getDestReg(0).reg.type == RegType::EXEC_LO);
    }

    ASSERT_EQ(destSeq.size(), 7u);
    EXPECT_EQ(destSeq[0], 40);
    EXPECT_TRUE(isExecWriteSeq[1]);
    EXPECT_EQ(destSeq[2], 0);
    EXPECT_EQ(destSeq[3], 3);
    EXPECT_EQ(destSeq[4], 6);
    EXPECT_TRUE(isExecWriteSeq[5]);
    EXPECT_EQ(destSeq[6], 50);
}

// Layer 2: does the scheduler treat a hand-built ExecMaskGroup (bypassing
// collapseExecMaskedRegions() entirely) as a single atomic node?

// runPass() always runs collapseExecMaskedRegions()/expandExecMaskedGroups()
// around scheduling (see StinkyDAGSchedulerPass::run()'s scheduleBlock lambda),
// so any node with GFX::EXEC_GROUP -- hand-built or not -- gets unzipped via
// its ExecGroupData at the end. So a hand-built group under a real pass run
// needs a real (if minimal) ExecGroupData child to unzip into; that child's own
// registers are irrelevant here since ordering is driven by the group's own
// declared src/dest, set explicitly below.
TEST_F(DAGSchedulerPassTest, ExecMaskGroup_TreatedAsSingleAtomicNode) {
    createVAddInBlock(bb, arch, 20, 21, 22);
    StinkyInstruction* consumer = createVAddInBlock(bb, arch, 40, 30, 31);

    StinkyInstruction* child = createVAddInBlock(bb, arch, 60, 61, 62);
    bb->removeIR(child);

    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* group = builder.createExecMaskGroup(consumer);
    group->addSrcReg(StinkyRegister("v", 20, 1));
    group->addDestReg(StinkyRegister("v", 30, 1));
    group->issueCycles = 4;
    group->latencyCycles = 4;
    group->addModifier<ExecGroupData>(ExecGroupData{{child}});

    runPass();

    std::vector<int> destSeq;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        ASSERT_FALSE(inst->getDestRegs().empty());
        destSeq.push_back(static_cast<int>(inst->getDestReg(0).reg.idx));
    }
    ASSERT_EQ(destSeq.size(), 3u);
    EXPECT_EQ(destSeq[0], 20);  // producer
    EXPECT_EQ(destSeq[1], 60);  // group's child, unzipped in its place
    EXPECT_EQ(destSeq[2], 40);  // consumer
}

TEST_F(DAGSchedulerPassTest, ExecMaskGroup_NotMisclassified) {
    StinkyInstruction* anchor = createVAddInBlock(bb, arch, 0, 1, 2);

    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* group = builder.createExecMaskGroup(anchor);
    group->addModifier<ExecGroupData>(ExecGroupData{{}});

    EXPECT_TRUE(isExecMaskGroup(*group));
    EXPECT_FALSE(isMatrixInstruction(*group));
    EXPECT_FALSE(isDSRead(*group));
    EXPECT_FALSE(isDSWrite(*group));
    EXPECT_FALSE(isBarrier(*group));
    EXPECT_FALSE(isVectorALU(*group));
    EXPECT_FALSE(isTensorLoad(*group));
    EXPECT_FALSE(hasSideEffect(*group));

    runPassWithUnrollGemm();
    // The group has no children to unzip into, so it's simply dropped; only the
    // anchor v_add remains.
    EXPECT_EQ(countStinkyInstructions(*bb), 1);
}

TEST_F(DAGSchedulerPassTest, ExecMaskGroup_InheritsSideEffectFromChildren) {
    StinkyInstruction* sideEffecting = createDSWriteInBlock(bb, arch, 0, 1);  // no MemTokenData
    bb->removeIR(sideEffecting);

    StinkyInstruction* anchor = createVAddInBlock(bb, arch, 0, 1, 2);
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* group = builder.createExecMaskGroup(anchor);
    group->addModifier<ExecGroupData>(ExecGroupData{{sideEffecting}});

    EXPECT_TRUE(hasSideEffect(*group));

    sideEffecting->erase();
}

TEST_F(DAGSchedulerPassTest, ExecMaskGroup_TrailingIsSchedulerBarrier) {
    // A trailing group (no closing full-mask reset) must act as a scheduling barrier
    // even when no child has a side effect, to prevent preceding full-mask
    // instructions from sinking into the exec-masked region.
    StinkyInstruction* anchor = createVAddInBlock(bb, arch, 0, 1, 2);
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* group = builder.createExecMaskGroup(anchor);
    group->addModifier<ExecGroupData>(ExecGroupData{{}, /*trailing=*/true});

    EXPECT_TRUE(hasSideEffect(*group));
}

// ---------------------------------------------------------------------------
// HWModel::Lds::wavesPerDsIssuePipe (the ds issue pipe shared between waves)
// is TEMPORARILY DISABLED -- see HWModel.cpp -- after real hardware measured
// it costing f8_tn_medium/mxf4_tn_medium real throughput. With it disabled,
// NumWaves has no effect on ds issue cost end-to-end; the sharing math itself
// stays covered at the unit level, re-enabled on a local HWModel copy
// (HWModelDsIssue.FourWavesRunAsPairsSoTheCostDoubles and neighbors).
//
// The credit queue is deep enough never to bind, so what is measured is the window filling up.
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, DsIssueCostIsUnaffectedByWaveCountWhilePipeSharingIsDisabled) {
    auto dsInFirstWmmaWindow = [this](uint32_t numWaves) {
        SetUp();  // fresh block per run
        createWmmaF32_16x16x16_bf16(/*destStart=*/100, /*src0Start=*/200);
        createWmmaF32_16x16x16_bf16(/*destStart=*/120, /*src0Start=*/220);
        for (int i = 0; i < 12; ++i)
            createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i, /*ldsToken=*/i + 1);
        config.NumWaves = numWaves;
        runPassWithDsCredits(/*queueDepth=*/64);
        int count = 0;
        bool seenFirstWmma = false;
        for (const IRBase& ir : *bb) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* in = cast<StinkyInstruction>(&ir);
            if (isMatrixInstruction(*in)) {
                if (seenFirstWmma) break;  // second WMMA closes the first window
                seenFirstWmma = true;
                continue;
            }
            if (seenFirstWmma && isDSRead(*in)) ++count;
        }
        return count;
    };

    const int oneWave = dsInFirstWmmaWindow(1);
    const int twoWaves = dsInFirstWmmaWindow(2);
    const int fourWaves = dsInFirstWmmaWindow(4);

    EXPECT_EQ(oneWave, fourWaves)
        << "pipe sharing is disabled, so NumWaves must not change how many "
           "ds_loads fit in a WMMA's co-issue window (see HWModel.cpp)";
    EXPECT_EQ(twoWaves, fourWaves);
}

TEST_F(DAGSchedulerPassTest, Layer2DoesNotPublishWhenPerWmmaBudgetsSeparateWindows) {
    bb->addSuccessor(bb);

    // Layer 2 after claim is wmmaWindowsNeeded + latencyWmmaBudget, so
    // afterBegin = max(0, lastOverlap - wmmaWindowsNeeded). Seed enough
    // WMMAs that src-overlap the after-side ds_load dest to push afterBegin
    // past the exclusive-before window; Layer 2 must not reconcile.
    for (int i = 0; i < 8; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/100 + i * 16, /*src0Start=*/0);
    createMovableDsLoad(/*destReg=*/0, /*addrReg=*/200, /*ldsToken=*/0);
    auto [afterSignal, afterWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    auto [beforeSignal, beforeWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    createMovableDsLoad(/*destReg=*/0, /*addrReg=*/204, /*ldsToken=*/1);
    createUnrelatedDsLoads(6);  // 8 ds_loads over 8 WMMAs: one window per ds_load

    runPassWithUnrollGemm();

    const auto* overlaps = am.getCachedResult<Layer2BarrierOverlapAnalysis>();
    ASSERT_NE(overlaps, nullptr);
    EXPECT_FALSE(overlaps->contains(afterSignal, beforeSignal));
    EXPECT_FALSE(overlaps->contains(afterSignal, beforeWait));
    EXPECT_FALSE(overlaps->contains(afterWait, beforeSignal));
    EXPECT_FALSE(overlaps->contains(afterWait, beforeWait));
    EXPECT_FALSE(overlaps->contains(beforeSignal, afterSignal));

    // Without a published Layer 2 overlap, MergeBarrier must keep both pairs.
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.mergeBarrierThreshold = 100000;
    ctx.setPassFeatureConfig(pfc);
    createStinkyMergeBarrierPass()->run(*func, ctx, am);

    int signals = 0;
    int waits = 0;
    for (const IRBase& ir : *bb) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        signals += isBarrierSignal(*inst);
        waits += isBarrierWait(*inst);
    }
    EXPECT_EQ(signals, 2);
    EXPECT_EQ(waits, 2);
}

// A loop-carried A -> ds_load -> B token chain promotes A at wmmaQueueDepth.
TEST_F(DAGSchedulerPassTest, LoopCarriedWorkgroupBarrierUsesWmmaQueueDepth) {
    makeCurrentBlockLoopHeader();
    const LoopHeadBarriers ir = buildLoopHeadBarrierCase();
    const int kDepth = hardwareWmmaQueueDepth();
    ASSERT_GT(kDepth, 1);

    runPassWithWmmaQueue(/*coverCycles=*/32);

    EXPECT_EQ(wmmaCountBefore(*bb, ir.headSignal), kDepth) << scheduleOrder(*bb);
    EXPECT_EQ(positionOf(*bb, ir.headWait), positionOf(*bb, ir.headSignal) + 1)
        << scheduleOrder(*bb);
    EXPECT_GT(wmmaCountBefore(*bb, ir.laterSignal), kDepth) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, ir.headSignal), positionOf(*bb, ir.laterSignal))
        << scheduleOrder(*bb);
}

// Same token chain with the queue model off (cover 0 => depth 1) keeps its later estimator
// placement rather than using the queue-depth rule.
TEST_F(DAGSchedulerPassTest, LoopCarriedWorkgroupBarrierStaysWithEstimatorWithoutWmmaQueue) {
    makeCurrentBlockLoopHeader();
    const LoopHeadBarriers ir = buildLoopHeadBarrierCase();

    runPassWithUnrollGemm();

    EXPECT_GT(wmmaCountBefore(*bb, ir.headSignal), 4) << scheduleOrder(*bb);
    EXPECT_EQ(positionOf(*bb, ir.headWait), positionOf(*bb, ir.headSignal) + 1)
        << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, ir.headSignal), positionOf(*bb, ir.laterSignal))
        << scheduleOrder(*bb);
}

TEST_F(DAGSchedulerPassTest, BeforeOnlyBarrierWithoutLaterTokenPairDoesNotUseHeadThreshold) {
    makeCurrentBlockLoopHeader();
    const LoopHeadBarriers ir = buildMidLoopBarrierCase();
    const int kDepth = hardwareWmmaQueueDepth();
    ASSERT_GT(kDepth, 1);

    runPassWithWmmaQueue(/*coverCycles=*/32);

    EXPECT_GT(wmmaCountBefore(*bb, ir.headSignal), kDepth) << scheduleOrder(*bb);
    EXPECT_EQ(positionOf(*bb, ir.headWait), positionOf(*bb, ir.headSignal) + 1)
        << scheduleOrder(*bb);
}

// Non-overlapping after/before groups still keep the after token's next
// tensor_load between them when the after threshold is earlier. The load
// defines that token, so it is not a register user of the barrier. The before
// barrier starts ahead of the load, so only the hard edges can move it behind
// the load. Unrelated ds_loads shrink each claim window to one WMMA, so the
// pair is not a Layer 2 merge candidate.
TEST_F(DAGSchedulerPassTest, NonOverlappingBarrierPairKeepsTensorLoadBetweenGroups) {
    bb->addSuccessor(bb);

    createMovableDsLoad(/*destReg=*/0, /*addrReg=*/200, /*ldsToken=*/0);
    createWmmaF32_16x16x16_bf16(/*destStart=*/100, /*src0Start=*/0);
    for (int i = 0; i < 22; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/400 + i * 16, /*src0Start=*/64 + i * 16);
    auto [beforeSignal, beforeWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    auto [afterSignal, afterWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    StinkyInstruction* tensorLoad =
        createMovableTensorLoad(bb, /*src0Reg=*/220, /*src1Reg=*/224, /*ldsToken=*/0);
    createMovableDsLoad(/*destReg=*/500, /*addrReg=*/204, /*ldsToken=*/1);
    createWmmaF32_16x16x16_bf16(/*destStart=*/800, /*src0Start=*/500);
    // 24 ds_loads over 24 WMMAs: one window per ds_load, so the after claim
    // (window + drain) ends before the before group starts.
    createUnrelatedDsLoads(22);

    runPassWithUnrollGemm();

    auto wmmasBetween = [&](const StinkyInstruction* from, const StinkyInstruction* to) {
        int count = 0;
        bool started = false;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == to) return started ? count : -1;
            if (started && isMatrixInstruction(*inst)) ++count;
            if (inst == from) started = true;
        }
        return -1;
    };

    EXPECT_EQ(positionOf(*bb, afterWait), positionOf(*bb, afterSignal) + 1) << scheduleOrder(*bb);
    EXPECT_EQ(wmmasBetween(afterSignal, afterWait), 0) << scheduleOrder(*bb);
    EXPECT_EQ(positionOf(*bb, beforeWait), positionOf(*bb, beforeSignal) + 1) << scheduleOrder(*bb);
    EXPECT_EQ(wmmasBetween(beforeSignal, beforeWait), 0) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, afterWait), positionOf(*bb, tensorLoad)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, tensorLoad), positionOf(*bb, beforeSignal)) << scheduleOrder(*bb);

    const auto* overlaps = am.getCachedResult<Layer2BarrierOverlapAnalysis>();
    ASSERT_NE(overlaps, nullptr);
    EXPECT_FALSE(overlaps->contains(afterSignal, beforeSignal)) << scheduleOrder(*bb);
}

// The latest matching ds_load does not overlap any WMMA, so lastOverlap is 0.
// An earlier ds_load on the same token overwrites a VGPR read by WMMA 12, so
// that WMMA is its register-DAG parent. The parent index plus the Step 4 drain
// budget is larger than the overlap threshold, and the barrier
// stays behind the WMMAs that follow that parent. A second barrier whose ds_load
// has no WMMA parent keeps the smaller threshold and issues earlier.
TEST_F(DAGSchedulerPassTest, BarrierAfterUsesParentWmmaWhenItExceedsDrainThreshold) {
    bb->addSuccessor(bb);

    createMovableDsLoad(/*destReg=*/400, /*addrReg=*/800, /*ldsToken=*/7);
    auto [earlySignal, earlyWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/7);
    (void)earlyWait;

    for (int i = 0; i < 12; ++i) {
        const int src = (i == 11) ? 0 : 3000 + i * 16;
        createWmmaF32_16x16x16_bf16(/*destStart=*/1100 + i * 16, /*src0Start=*/src);
    }
    createMovableDsLoad(/*destReg=*/0, /*addrReg=*/810, /*ldsToken=*/3);
    StinkyInstruction* afterParentWmma =
        createWmmaF32_16x16x16_bf16(/*destStart=*/1400, /*src0Start=*/4000);
    for (int i = 0; i < 3; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/1420 + i * 16, /*src0Start=*/4020 + i * 16);
    createMovableDsLoad(/*destReg=*/64, /*addrReg=*/820, /*ldsToken=*/3);
    auto [lateSignal, lateWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/3);
    (void)lateWait;
    createUnrelatedDsLoads(20);

    runPassWithUnrollGemm(/*dsSpread=*/false);

    EXPECT_LT(positionOf(*bb, earlySignal), positionOf(*bb, afterParentWmma)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, afterParentWmma), positionOf(*bb, lateSignal)) << scheduleOrder(*bb);
}

// The matching ds_load's address is a v_add of WMMA 12's dest, so that WMMA is an
// ancestor and the ds_load's direct parent is the v_add. One matching ds_load among
// 22 ds_loads and 22 WMMAs needs one window, so the overlap after is 1 + 56/8 + 1
// = 9. The ancestor index plus that same budget is 12 + 8 = 20, and the barrier
// keeps 20. DsSpread is off, so the drain is the instruction latency. The trailing
// compare keeps the loop tail from being a WMMA.
TEST_F(DAGSchedulerPassTest, BarrierAfterUsesAncestorWmmaThroughValu) {
    bb->addSuccessor(bb);

    StinkyInstruction* producerWmma = nullptr;
    const int producerDest = 1100 + 11 * 16;
    for (int i = 0; i < 12; ++i) {
        StinkyInstruction* wmma = createWmmaF32_16x16x16_bf16(/*destStart=*/1100 + i * 16,
                                                              /*src0Start=*/3000 + i * 16);
        if (i == 11) producerWmma = wmma;
    }
    createVAddInBlock(bb, arch, /*destReg=*/200, /*src0Reg=*/producerDest,
                      /*src1Reg=*/producerDest);
    StinkyInstruction* preBarrierDs =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/200, /*ldsToken=*/3);
    for (int i = 0; i < 10; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/4000 + i * 16, /*src0Start=*/5000 + i * 16);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/3);
    (void)wait;
    createUnrelatedDsLoads(21);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    runPassWithUnrollGemm(/*dsSpread=*/false);

    int wmmasBeforeBarrier = 0;
    for (const IRBase& ir : *bb) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (inst == signal) break;
        if (isMatrixInstruction(*inst)) ++wmmasBeforeBarrier;
    }

    ASSERT_NE(producerWmma, nullptr);
    EXPECT_LT(positionOf(*bb, producerWmma), positionOf(*bb, preBarrierDs)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, preBarrierDs), positionOf(*bb, signal)) << scheduleOrder(*bb);
    EXPECT_EQ(wmmasBeforeBarrier, 20) << scheduleOrder(*bb);
}

// One stage barrier with ds_loads on both sides is in both threshold maps.
// The pre-barrier ds_load overwrites a VGPR read by WMMA 16, so the after
// threshold is that parent plus the single-load drain budget
// (16 + 56/8 + 1 = 24). The post-barrier ds_load pulls the before threshold
// below that (the issue window is subtracted from the region), and averaging
// the two promotes the barrier at 19. One of the twelve competing WMMAs
// issues before the ds_load, so a threshold of 24 leaves seven WMMAs between
// the load and the barrier (7 * 8 cycles covers the 56-cycle return). The
// average leaves two. DsSpread is off so the drain is the instruction
// latency. The trailing compare keeps the loop tail from being a WMMA, which
// would otherwise defer the first WMMA and hide the gap.
TEST_F(DAGSchedulerPassTest, BothSidedBarrierKeepsTheAfterThresholdAsAFloor) {
    bb->addSuccessor(bb);

    StinkyInstruction* parentWmma = nullptr;
    for (int i = 0; i < 16; ++i) {
        const int src = (i == 15) ? 0 : 3000 + i * 16;
        StinkyInstruction* wmma =
            createWmmaF32_16x16x16_bf16(/*destStart=*/1100 + i * 16, /*src0Start=*/src);
        if (i == 15) parentWmma = wmma;
    }
    StinkyInstruction* preBarrierDs =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/810, /*ldsToken=*/3);
    for (int i = 0; i < 12; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/2000 + i * 16, /*src0Start=*/4000 + i * 16);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/3);
    (void)wait;
    StinkyInstruction* postBarrierDs =
        createMovableDsLoad(/*destReg=*/500, /*addrReg=*/820, /*ldsToken=*/3);
    createWmmaF32_16x16x16_bf16(/*destStart=*/800, /*src0Start=*/500);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    runPassWithUnrollGemm(/*dsSpread=*/false);

    auto wmmasBetween = [&](const StinkyInstruction* from, const StinkyInstruction* to) {
        int count = 0;
        bool started = false;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == to) return started ? count : -1;
            if (started && isMatrixInstruction(*inst)) ++count;
            if (inst == from) started = true;
        }
        return -1;
    };

    ASSERT_NE(parentWmma, nullptr);
    EXPECT_LT(positionOf(*bb, parentWmma), positionOf(*bb, preBarrierDs)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, signal), positionOf(*bb, postBarrierDs)) << scheduleOrder(*bb);
    EXPECT_GE(wmmasBetween(preBarrierDs, signal), 7) << scheduleOrder(*bb);
}

// The overlap after can sit later than the parent-WMMA drain. WMMA 10 reads
// the VGPR the pre-barrier ds_load overwrites, so depThreshold is 10 + 56/8 + 1
// = 18. One matching ds_load over 35 WMMAs and 2 ds_loads needs 18 windows, so
// the overlap after is 18 + 8 = 26. The post-barrier ds_load's before threshold
// is 4, and (26 + 4) / 2 = 15, which is under the parent drain. The barrier
// keeps 18: later than the average, earlier than the overlap after. The
// trailing compare keeps head balance off. The WMMAs after the consumer are
// the work that would fill a later overlap placement.
TEST_F(DAGSchedulerPassTest, BothSidedBarrierStopsAtTheParentDependencyNotTheOverlapAfter) {
    bb->addSuccessor(bb);

    StinkyInstruction* parentWmma = nullptr;
    for (int i = 0; i < 10; ++i) {
        const int src = (i == 9) ? 0 : 3000 + i * 16;
        StinkyInstruction* wmma =
            createWmmaF32_16x16x16_bf16(/*destStart=*/1100 + i * 16, /*src0Start=*/src);
        if (i == 9) parentWmma = wmma;
    }
    StinkyInstruction* preBarrierDs =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/810, /*ldsToken=*/3);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/3);
    (void)wait;
    StinkyInstruction* postBarrierDs =
        createMovableDsLoad(/*destReg=*/500, /*addrReg=*/820, /*ldsToken=*/3);
    createWmmaF32_16x16x16_bf16(/*destStart=*/800, /*src0Start=*/500);
    for (int i = 0; i < 24; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/5000 + i * 16, /*src0Start=*/6000 + i * 16);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    runPassWithUnrollGemm(/*dsSpread=*/false);

    int wmmasBeforeBarrier = 0;
    for (const IRBase& ir : *bb) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (inst == signal) break;
        if (isMatrixInstruction(*inst)) ++wmmasBeforeBarrier;
    }

    ASSERT_NE(parentWmma, nullptr);
    EXPECT_LT(positionOf(*bb, parentWmma), positionOf(*bb, preBarrierDs)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, signal), positionOf(*bb, postBarrierDs)) << scheduleOrder(*bb);
    EXPECT_EQ(wmmasBeforeBarrier, 18) << scheduleOrder(*bb);
}

// Exclusive after/before windows overlap, so the full parent drain does not
// fit. Gap placement may pull the after threshold down to maxParentWmmaIdx + 1,
// and the 9-window separation (1 slack + ceil(64/8) tensor-load gap) that does
// not fit in front of that index is supplied by pushing before later.
//
// 33 WMMAs, 16 ds_loads, dsSpread off. The 16th WMMA reads the token-0 ds dest,
// so the overlap floor is 17. depThreshold would be 16 + 56/8 + 1 = 24, and one
// token-0 ds_load needs only 3 issue windows. Eight token-1 ds_loads put the
// before window across the after window, and demandFits selects gap. before is
// pushed to min(33, 17 + 9) = 26.
TEST_F(DAGSchedulerPassTest, OverlapGapStopsAfterAtParentWmmaAndPushesBefore) {
    bb->addSuccessor(bb);

    StinkyInstruction* parentWmma = nullptr;
    for (int i = 0; i < 16; ++i) {
        const int src = (i == 15) ? 0 : 3000 + i * 16;
        StinkyInstruction* wmma =
            createWmmaF32_16x16x16_bf16(/*destStart=*/1100 + i * 16, /*src0Start=*/src);
        if (i == 15) parentWmma = wmma;
    }
    StinkyInstruction* preBarrierDs =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/810, /*ldsToken=*/0);
    createUnrelatedDsLoads(7);
    auto [afterSignal, afterWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    auto [beforeSignal, beforeWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    (void)afterWait;
    (void)beforeWait;
    createMovableDsLoad(/*destReg=*/500, /*addrReg=*/820, /*ldsToken=*/1);
    for (int i = 1; i < 8; ++i)
        createMovableDsLoad(/*destReg=*/8000 + i * 4, /*addrReg=*/830 + i, /*ldsToken=*/1);
    createWmmaF32_16x16x16_bf16(/*destStart=*/800, /*src0Start=*/500);
    for (int i = 0; i < 16; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/4000 + i * 16, /*src0Start=*/5000 + i * 16);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    runPassWithUnrollGemm(/*dsSpread=*/false);

    auto wmmasBefore = [&](const StinkyInstruction* target) {
        int count = 0;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == target) break;
            if (isMatrixInstruction(*inst)) ++count;
        }
        return count;
    };

    ASSERT_NE(parentWmma, nullptr);
    EXPECT_LT(positionOf(*bb, parentWmma), positionOf(*bb, preBarrierDs)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, afterSignal), positionOf(*bb, beforeSignal)) << scheduleOrder(*bb);
    EXPECT_GE(wmmasBefore(afterSignal), 17) << scheduleOrder(*bb);
    EXPECT_LT(wmmasBefore(afterSignal), 24) << scheduleOrder(*bb);
    EXPECT_GE(wmmasBefore(beforeSignal), 26) << scheduleOrder(*bb);
    EXPECT_LT(wmmasBefore(beforeSignal), 33) << scheduleOrder(*bb);
}

// Two after groups share a window, so the front-overlap push carries the later one (token 2)
// past the before group's threshold (token 1). The windows that are claimed then overlap, and
// the pair has to reconcile: reading the estimator end instead of the threshold that places the
// group hides the push, leaves the pair unresolved, and the before barrier is scheduled behind
// the pushed after barrier with its own ds_loads crushed into what is left of the region.
TEST_F(DAGSchedulerPassTest, PushedAfterThresholdStillOverlapsBeforeGroup) {
    bb->addSuccessor(bb);

    for (int i = 0; i < 12; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/1000 + i * 16, /*src0Start=*/3000 + i * 16);
    for (int i = 0; i < 4; ++i)
        createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/800 + i, /*ldsToken=*/0);
    auto [afterSignalA, afterWaitA] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    (void)afterWaitA;
    for (int i = 0; i < 10; ++i)
        createMovableDsLoad(/*destReg=*/200 + i * 8, /*addrReg=*/840 + i, /*ldsToken=*/2);
    auto [afterSignalB, afterWaitB] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    (void)afterWaitB;
    auto [beforeSignal, beforeWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    (void)beforeWait;
    for (int i = 0; i < 6; ++i)
        createMovableDsLoad(/*destReg=*/300 + i * 8, /*addrReg=*/880 + i, /*ldsToken=*/1);
    for (int i = 0; i < 12; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/5000 + i * 16, /*src0Start=*/6000 + i * 16);
    createWmmaF32_16x16x16_bf16(/*destStart=*/700, /*src0Start=*/300);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    runPassWithUnrollGemm(/*dsSpread=*/false);

    auto wmmasBefore = [&](const StinkyInstruction* target) {
        int count = 0;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == target) break;
            if (isMatrixInstruction(*inst)) ++count;
        }
        return count;
    };

    // Both pairs reconcile, so both after groups are gap-placed in front of the before group.
    // On the estimator end the first pair reads overlap=0 and keeps its pushed threshold, which
    // is the before group's own: 17 for both, and the ds_loads behind the before barrier lose
    // the windows the threshold reserved for them.
    const auto* overlaps = am.getCachedResult<Layer2BarrierOverlapAnalysis>();
    ASSERT_NE(overlaps, nullptr);
    EXPECT_TRUE(overlaps->contains(afterSignalA, beforeSignal));
    EXPECT_LT(wmmasBefore(afterSignalA), wmmasBefore(beforeSignal)) << scheduleOrder(*bb);
    EXPECT_LT(wmmasBefore(afterSignalB), wmmasBefore(beforeSignal)) << scheduleOrder(*bb);
    EXPECT_EQ(wmmasBefore(beforeSignal), 17) << scheduleOrder(*bb);
}

// The overlap step separates two after groups' ds_load windows. A tensor_load is not in those
// windows but waits behind its barrier, so pushing that barrier carries the load with it. The
// group that gates one keeps its own threshold; the group that does not is still pushed.
TEST_F(DAGSchedulerPassTest, OverlapPushSkipsAnAfterGroupGatingATensorLoad) {
    bb->addSuccessor(bb);

    for (int i = 0; i < 30; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/1000 + i * 16, /*src0Start=*/3000 + i * 16);
    for (int i = 0; i < 4; ++i)
        createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/800 + i, /*ldsToken=*/0);
    auto [afterSignalA, afterWaitA] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    (void)afterWaitA;
    StinkyInstruction* tensorLoad =
        createMovableTensorLoad(bb, /*src0Reg=*/40, /*src1Reg=*/44, /*ldsToken=*/0);
    for (int i = 0; i < 10; ++i)
        createMovableDsLoad(/*destReg=*/200 + i * 8, /*addrReg=*/840 + i, /*ldsToken=*/2);
    auto [afterSignalB, afterWaitB] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    (void)afterWaitB;
    auto [beforeSignal, beforeWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    (void)beforeSignal;
    (void)beforeWait;
    for (int i = 0; i < 6; ++i)
        createMovableDsLoad(/*destReg=*/300 + i * 8, /*addrReg=*/880 + i, /*ldsToken=*/1);
    for (int i = 0; i < 30; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/5000 + i * 16, /*src0Start=*/6000 + i * 16);
    createWmmaF32_16x16x16_bf16(/*destStart=*/700, /*src0Start=*/300);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    runPassWithUnrollGemm(/*dsSpread=*/false);

    auto wmmasBefore = [&](const StinkyInstruction* target) {
        int count = 0;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == target) break;
            if (isMatrixInstruction(*inst)) ++count;
        }
        return count;
    };
    // Group A claims [8, 21) and group B [9, 40), so the step pushes A to 8 + 13 + 12 = 33.
    // A gates the tensor_load, so it keeps 21 and the load issues behind it there; B gates none
    // and is still pushed past A's end.
    EXPECT_EQ(wmmasBefore(afterSignalA), 21) << scheduleOrder(*bb);
    EXPECT_EQ(wmmasBefore(tensorLoad), 22) << scheduleOrder(*bb);
    EXPECT_GT(wmmasBefore(afterSignalB), wmmasBefore(afterSignalA)) << scheduleOrder(*bb);
}

// A lead walks a prefetch back from its OWN tensor_load. With one load per movement the loads sit
// at different windows, so a long enough lead carries the group onto another movement's load --
// two memory issues a window apart. The pin is pushed clear of the loads it does not belong to.
TEST_F(DAGSchedulerPassTest, PrefetchLeadKeepsClearOfAnotherMovementsTensorLoad) {
    bb->addSuccessor(bb);

    for (int i = 0; i < 30; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/1000 + i * 16, /*src0Start=*/3000 + i * 16);
    for (int i = 0; i < 4; ++i)
        createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/800 + i, /*ldsToken=*/0);
    auto [signalA, waitA] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    (void)signalA;
    (void)waitA;
    StinkyInstruction* loadA =
        createMovableTensorLoad(bb, /*src0Reg=*/40, /*src1Reg=*/44, /*ldsToken=*/0);
    // After loadA, so the group it joins is loadB's and the lead walks it back across loadA.
    StinkyInstruction* prefetch = createGlobalPrefetchB8(bb, /*vaddrReg=*/300, /*saddrReg=*/60);
    for (int i = 0; i < 10; ++i)
        createMovableDsLoad(/*destReg=*/200 + i * 8, /*addrReg=*/840 + i, /*ldsToken=*/2);
    auto [signalB, waitB] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    (void)signalB;
    (void)waitB;
    StinkyInstruction* loadB =
        createMovableTensorLoad(bb, /*src0Reg=*/48, /*src1Reg=*/52, /*ldsToken=*/2);
    for (int i = 0; i < 30; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/5000 + i * 16, /*src0Start=*/6000 + i * 16);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.distributeGlobalRead = true;
    pfc.dagFeatures.prefetchLeadWmmas = 20;
    pfc.dagFeatures.prefetchLeadMinStageWmmas = 0;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    auto wmmasBefore = [&](const StinkyInstruction* target) {
        int count = 0;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == target) break;
            if (isMatrixInstruction(*inst)) ++count;
        }
        return count;
    };
    const int pf = wmmasBefore(prefetch);
    const int a = wmmasBefore(loadA);
    const int b = wmmasBefore(loadB);
    // Its own load is loadB; loadA belongs to the other movement and the lead must not land on it.
    EXPECT_LT(pf, b) << scheduleOrder(*bb);
    EXPECT_LE(pf, a - 2) << "prefetch " << pf << " sits on tensor_load " << a << "\n"
                         << scheduleOrder(*bb);
}

// PrefetchLeadCycles: windows of the block's first WMMA (after its operand-format override),
// minus the 2-window placement offset, at least the single-stage threshold 8. Off (0) or a
// block without WMMAs keeps PrefetchLeadWmmas.
TEST_F(DAGSchedulerPassTest, PrefetchLeadCyclesUsesFirstWmmaLatency) {
    dag::StageWmmaCounter f8;
    f8.add(*createWmmaScaleF8(/*destStart=*/0, /*src0Start=*/100));
    f8.add(*createWmmaScaleF4(/*destStart=*/8, /*src0Start=*/100));
    dag::StageWmmaCounter f4;
    f4.add(*createWmmaScaleF4(/*destStart=*/16, /*src0Start=*/100));
    const dag::StageWmmaCounter none;

    EXPECT_EQ(f8.requestedLead(25, 0), 25);
    EXPECT_EQ(f8.requestedLead(25, 401), 49);  // ceil(401 / 8) - 2
    EXPECT_EQ(f4.requestedLead(25, 401), 99);  // ceil(401 / 4) - 2
    EXPECT_EQ(f8.requestedLead(25, 40), 8);    // ceil(40 / 8) - 2 = 3, kept multi-stage
    EXPECT_EQ(none.requestedLead(25, 401), 25);
}

// Same overlap as above, with DsSpread on. The after barrier lands on the parent WMMA, so the
// stage anchor must not put the dropped drain back. A restored drain would be the 24th WMMA.
TEST_F(DAGSchedulerPassTest, StageAnchorLeavesOverlapParentFloorInPlace) {
    bb->addSuccessor(bb);

    StinkyInstruction* parentWmma = nullptr;
    for (int i = 0; i < 16; ++i) {
        const int src = (i == 15) ? 0 : 3000 + i * 16;
        StinkyInstruction* wmma =
            createWmmaF32_16x16x16_bf16(/*destStart=*/1100 + i * 16, /*src0Start=*/src);
        if (i == 15) parentWmma = wmma;
    }
    StinkyInstruction* preBarrierDs =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/810, /*ldsToken=*/0);
    createUnrelatedDsLoads(7);
    auto [afterSignal, afterWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    auto [beforeSignal, beforeWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    (void)afterWait;
    (void)beforeWait;
    createMovableDsLoad(/*destReg=*/500, /*addrReg=*/820, /*ldsToken=*/1);
    for (int i = 1; i < 8; ++i)
        createMovableDsLoad(/*destReg=*/8000 + i * 4, /*addrReg=*/830 + i, /*ldsToken=*/1);
    createWmmaF32_16x16x16_bf16(/*destStart=*/800, /*src0Start=*/500);
    for (int i = 0; i < 16; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/4000 + i * 16, /*src0Start=*/5000 + i * 16);
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    runPassWithUnrollGemm(/*dsSpread=*/true);

    auto wmmasBefore = [&](const StinkyInstruction* target) {
        int count = 0;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (inst == target) break;
            if (isMatrixInstruction(*inst)) ++count;
        }
        return count;
    };

    ASSERT_NE(parentWmma, nullptr);
    EXPECT_LT(positionOf(*bb, parentWmma), positionOf(*bb, preBarrierDs)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, afterSignal), positionOf(*bb, beforeSignal)) << scheduleOrder(*bb);
    // The parent floor is the 16th WMMA. The full drain would push the after barrier to 24.
    EXPECT_GE(wmmasBefore(afterSignal), 16) << scheduleOrder(*bb);
    EXPECT_LT(wmmasBefore(afterSignal), 24) << scheduleOrder(*bb);
    EXPECT_LT(wmmasBefore(beforeSignal), 24) << scheduleOrder(*bb);
}

// Hardware WMMA queue depth 8, and one ds_load every 8 cycles so Step 4's window is the load
// rate, not the even spread of one load across the region. The ds_load overwrites WMMA 12's
// source, so Step 4b's base is 12 and the single-load drain makes 20. earliestAt also waits out
// the queue, 12 + 8, and the stage anchor keeps that drain: 20 + 8 = 28. The trailing compare
// keeps head balance off.
TEST_F(DAGSchedulerPassTest, StageAnchorAddsWmmaQueueDelayToTheDrain) {
    bb->addSuccessor(bb);

    StinkyInstruction* parentWmma = nullptr;
    for (int i = 0; i < 12; ++i) {
        const int src = (i == 11) ? 0 : 3000 + i * 16;
        StinkyInstruction* wmma =
            createWmmaF32_16x16x16_bf16(/*destStart=*/1100 + i * 16, /*src0Start=*/src);
        if (i == 11) parentWmma = wmma;
    }
    StinkyInstruction* preBarrierDs =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/810, /*ldsToken=*/3);
    for (int i = 0; i < 20; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/4000 + i * 16, /*src0Start=*/5000 + i * 16);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/3);
    (void)wait;
    createSCmpWritingScc(bb, /*srcSgpr=*/90);

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsSpread = true;
    pfc.dagFeatures.dsReadCyclesPerLoad = 8;
    // Cover must be non-zero or effectiveWmmaQueueDepth() stays 1 and the queue delay is 0.
    pfc.dagFeatures.wmmaQueueCoverCycles = 1;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    int wmmasBeforeBarrier = 0;
    for (const IRBase& ir : *bb) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (inst == signal) break;
        if (isMatrixInstruction(*inst)) ++wmmasBeforeBarrier;
    }

    ASSERT_NE(parentWmma, nullptr);
    EXPECT_LT(positionOf(*bb, parentWmma), positionOf(*bb, preBarrierDs)) << scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, preBarrierDs), positionOf(*bb, signal)) << scheduleOrder(*bb);
    EXPECT_EQ(wmmasBeforeBarrier, 28) << scheduleOrder(*bb);
}

TEST_F(DAGSchedulerPassTest, Layer2DoesNotPublishWithoutBeforeGroup) {
    bb->addSuccessor(bb);

    createWmmaF32_16x16x16_bf16(/*destStart=*/100, /*src0Start=*/0);
    createMovableDsLoad(/*destReg=*/0, /*addrReg=*/200, /*ldsToken=*/0);
    createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);

    runPassWithUnrollGemm();

    const auto* overlaps = am.getCachedResult<Layer2BarrierOverlapAnalysis>();
    ASSERT_NE(overlaps, nullptr);
    EXPECT_TRUE(overlaps->empty());
}

TEST_F(DAGSchedulerPassTest, Layer2RejectsPairWhenDescendantOrderingFormsCycle) {
    bb->addSuccessor(bb);

    createWmmaF32_16x16x16_bf16(/*destStart=*/100, /*src0Start=*/0);
    createMovableDsLoad(/*destReg=*/0, /*addrReg=*/200, /*ldsToken=*/0);
    auto [afterSignal, afterWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/0);
    auto [beforeSignal, beforeWait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    afterWait->addDestReg(StinkyRegister("s", 300, 1));
    beforeWait->addDestReg(StinkyRegister("s", 301, 1));

    // This tensor load is a descendant of the after group, so Layer 2 requests
    // tensorLoad -> beforeGroup. It also consumes the before group's LDS token,
    // creating the existing reverse DAG path beforeGroup -> tensorLoad. The
    // requested edge is therefore cycle-forming and final order cannot satisfy
    // it.
    StinkyInstruction* tensorLoad =
        createMovableTensorLoad(bb, /*src0Reg=*/220, /*src1Reg=*/224, /*ldsToken=*/2);
    tensorLoad->addSrcReg(StinkyRegister("s", 300, 1));
    tensorLoad->addSrcReg(StinkyRegister("s", 301, 1));
    createMovableDsLoad(/*destReg=*/0, /*addrReg=*/204, /*ldsToken=*/1);

    runPassWithUnrollGemm();

    const auto* overlaps = am.getCachedResult<Layer2BarrierOverlapAnalysis>();
    ASSERT_NE(overlaps, nullptr);
    EXPECT_FALSE(overlaps->contains(afterSignal, beforeSignal));
    EXPECT_FALSE(overlaps->contains(afterSignal, beforeWait));
    EXPECT_FALSE(overlaps->contains(afterWait, beforeSignal));
    EXPECT_FALSE(overlaps->contains(afterWait, beforeWait));
    EXPECT_LT(positionOf(*bb, beforeWait), positionOf(*bb, tensorLoad));

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.mergeBarrierThreshold = 100000;
    ctx.setPassFeatureConfig(pfc);
    createStinkyMergeBarrierPass()->run(*func, ctx, am);

    int signals = 0;
    int waits = 0;
    for (const IRBase& ir : *bb) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        signals += isBarrierSignal(*inst);
        waits += isBarrierWait(*inst);
    }
    EXPECT_EQ(signals, 2);
    EXPECT_EQ(waits, 2);
}

// LockDsReadOrder chains ds_loads that share a memory token into
// dsReadPriority order. Both loads here use LDS token 0. `high` feeds an
// earlier WMMA than `low`, but three WMMAs that already read its dest keep
// it unready while `low` is free. No barrier is involved. The stinkytofu
// default is on; this test turns it off explicitly for the second case,
// which lets `low` issue first.
TEST_F(DAGSchedulerPassTest, AllDsLoadsIssueInDsReadPriorityOrder) {
    auto schedule = [&](bool lockDsReadOrder) {
        am.clear();
        func = std::make_unique<Function>(lockDsReadOrder ? "lock_ds_order" : "free_ds_order");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("loop_body");
        bb->addSuccessor(bb);

        StinkyInstruction* low =
            createMovableDsLoad(/*destReg=*/8, /*addrReg=*/204, /*ldsToken=*/0);
        for (int i = 0; i < 3; ++i)
            createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/100 + i * 16, /*src0Start=*/220);
        StinkyInstruction* high =
            createMovableDsLoad(/*destReg=*/220, /*addrReg=*/200, /*ldsToken=*/0);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/300, /*src0Start=*/220);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/320, /*src0Start=*/8);

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.lockDsReadOrder = lockDsReadOrder;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        return std::pair{positionOf(*bb, high), positionOf(*bb, low)};
    };

    const auto [lockedHigh, lockedLow] = schedule(/*lockDsReadOrder=*/true);
    EXPECT_LT(lockedHigh, lockedLow)
        << "LockDsReadOrder must issue same-token ds_loads in dsReadPriority order";

    const auto [freeHigh, freeLow] = schedule(/*lockDsReadOrder=*/false);
    EXPECT_LT(freeLow, freeHigh)
        << "without LockDsReadOrder a ready lower-priority ds_load may issue first";
}

// DsReadOrder::ProgramOrder is "no reorder (AABB)": the ds_loads keep program
// order even though the deadline grouping (earliest WMMA consumer) would pair
// A0 with B0. Same LDS token, so LockDsReadOrder enforces the priorities.
TEST_F(DAGSchedulerPassTest, ProgramOrderKeepsDsLoadsInProgramOrder) {
    StinkyInstruction* a0 = createMovableDsLoad(/*destReg=*/200, /*addrReg=*/80, /*ldsToken=*/1);
    StinkyInstruction* a1 = createMovableDsLoad(/*destReg=*/208, /*addrReg=*/80, /*ldsToken=*/1);
    StinkyInstruction* b0 = createMovableDsLoad(/*destReg=*/216, /*addrReg=*/80, /*ldsToken=*/1);
    StinkyInstruction* b1 = createMovableDsLoad(/*destReg=*/224, /*addrReg=*/80, /*ldsToken=*/1);
    auto wmma = [&](int dest, int srcA, int srcB) {
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::v_wmma_f32_16x16x16_bf16, arch));
        inst->addDestReg(StinkyRegister("v", dest, 8));
        inst->addSrcReg(StinkyRegister("v", srcA, 8));
        inst->addSrcReg(StinkyRegister("v", srcB, 8));
        inst->addSrcReg(StinkyRegister("v", dest, 8));
    };
    wmma(/*dest=*/100, /*srcA=*/200, /*srcB=*/216);
    wmma(/*dest=*/116, /*srcA=*/208, /*srcB=*/224);

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadOrder = PassFeatureConfig::DsReadOrder::ProgramOrder;
    pfc.dagFeatures.lockDsReadOrder = true;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    EXPECT_LT(positionOf(*bb, a0), positionOf(*bb, a1));
    EXPECT_LT(positionOf(*bb, a1), positionOf(*bb, b0)) << "ProgramOrder must not pair A0 with B0";
    EXPECT_LT(positionOf(*bb, b0), positionOf(*bb, b1));
}

// Same readiness shape as AllDsLoadsIssueInDsReadPriorityOrder, but the two
// ds_loads carry different LDS tokens. Priority would still like `high` first.
// Per-token chaining must not hold the already-ready `low` behind `high`.
TEST_F(DAGSchedulerPassTest, LockDsReadOrderDoesNotCrossMemoryTokens) {
    am.clear();
    func = std::make_unique<Function>("lock_ds_order_per_token");
    setFunctionArch(*func, arch);
    bb = func->createBasicBlock("loop_body");
    bb->addSuccessor(bb);

    StinkyInstruction* low = createMovableDsLoad(/*destReg=*/8, /*addrReg=*/204, /*ldsToken=*/1);
    for (int i = 0; i < 3; ++i)
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/100 + i * 16, /*src0Start=*/220);
    StinkyInstruction* high = createMovableDsLoad(/*destReg=*/220, /*addrReg=*/200, /*ldsToken=*/0);
    createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/300, /*src0Start=*/220);
    createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/320, /*src0Start=*/8);

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.lockDsReadOrder = true;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    EXPECT_LT(positionOf(*bb, low), positionOf(*bb, high))
        << "ds_loads on different memory tokens must not be chained together";
}

// A loop ds_load prefetches for a later trip when def-use reaches each matrix op it feeds only
// through the loop header's PHI, across the back edge. A matrix op in this trip, however many
// VALUs away, rules it out, and so does feeding none at all.
TEST_F(DAGSchedulerPassTest, FindNextTripPrefetchesFollowsDefUseAcrossBackEdge) {
    func = std::make_unique<Function>("next_trip_prefetches");
    setFunctionArch(*func, arch);
    BasicBlock* preheader = func->createBasicBlock("preheader");
    bb = func->createBasicBlock("loop_body");
    func->addEdge(preheader, bb);
    func->addEdge(bb, bb);

    createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/100, /*src0Start=*/220);
    createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/116, /*src0Start=*/8);
    StinkyInstruction* prefetch =
        createMovableDsLoad(/*destReg=*/220, /*addrReg=*/204, /*ldsToken=*/0);
    StinkyInstruction* alsoThisTrip =
        createMovableDsLoad(/*destReg=*/8, /*addrReg=*/200, /*ldsToken=*/1);
    StinkyInstruction* thisTripViaValus =
        createMovableDsLoad(/*destReg=*/60, /*addrReg=*/202, /*ldsToken=*/2);
    StinkyInstruction* unused =
        createMovableDsLoad(/*destReg=*/70, /*addrReg=*/206, /*ldsToken=*/3);
    createVAddInBlock(bb, arch, /*dst=*/30, /*src0=*/8, /*src1=*/60);
    createVAddInBlock(bb, arch, /*dst=*/40, /*src0=*/30, /*src1=*/30);
    createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/132, /*src0Start=*/40);

    buildUseDefChain(*func, /*clearExisting=*/false);
    const auto prefetches = dag::findNextTripPrefetches(detectLoops(*func));

    EXPECT_TRUE(prefetches.contains(prefetch)) << "read only by next trip's WMMA via the PHI";
    EXPECT_FALSE(prefetches.contains(alsoThisTrip)) << "also read by this trip's WMMA";
    EXPECT_FALSE(prefetches.contains(thisTripViaValus))
        << "read by this trip's WMMA two VALUs away";
    EXPECT_FALSE(prefetches.contains(unused)) << "feeds no matrix op";
}

// Next-trip prefetches also chain across memory tokens. `high` (token 0) comes first in
// dsReadPriority, but three WMMAs that read its dest keep it unready while `low` (token 1) is
// free. Both next-trip: `low` waits for `high` across tokens. When `low` feeds no WMMA, or also
// feeds one in this trip through two VALUs, it is no prefetch and the per-token rule leaves it
// free to go first.
TEST_F(DAGSchedulerPassTest, LockDsReadOrderChainsNextTripPrefetchesAcrossTokens) {
    enum class LowFeeds { NextTrip, Nothing, ThisTripViaValus };
    auto schedule = [&](LowFeeds lowFeeds) {
        am.clear();
        func = std::make_unique<Function>("lock_ds_order_next_trip");
        setFunctionArch(*func, arch);
        BasicBlock* preheader = func->createBasicBlock("preheader");
        bb = func->createBasicBlock("loop_body");
        func->addEdge(preheader, bb);
        func->addEdge(bb, bb);

        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/100, /*src0Start=*/220);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/116,
                                       /*src0Start=*/lowFeeds == LowFeeds::Nothing ? 240 : 8);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/132, /*src0Start=*/220);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/148, /*src0Start=*/220);
        StinkyInstruction* high =
            createMovableDsLoad(/*destReg=*/220, /*addrReg=*/204, /*ldsToken=*/0);
        StinkyInstruction* low =
            createMovableDsLoad(/*destReg=*/8, /*addrReg=*/200, /*ldsToken=*/1);
        if (lowFeeds == LowFeeds::ThisTripViaValus) {
            createVAddInBlock(bb, arch, /*dst=*/30, /*src0=*/8, /*src1=*/9);
            createVAddInBlock(bb, arch, /*dst=*/40, /*src0=*/30, /*src1=*/30);
            createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/164, /*src0Start=*/40);
        }

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.lockDsReadOrder = true;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        return std::pair{positionOf(*bb, high), positionOf(*bb, low)};
    };

    const auto [nextTripHigh, nextTripLow] = schedule(LowFeeds::NextTrip);
    EXPECT_LT(nextTripHigh, nextTripLow)
        << "next-trip prefetches must issue in dsReadPriority order across memory tokens";

    const auto [unusedHigh, unusedLow] = schedule(LowFeeds::Nothing);
    EXPECT_LT(unusedLow, unusedHigh) << "a ds_load feeding no WMMA must not join the chain";

    const auto [thisTripHigh, thisTripLow] = schedule(LowFeeds::ThisTripViaValus);
    EXPECT_LT(thisTripLow, thisTripHigh)
        << "a ds_load this trip's WMMA reads through VALUs must not join the chain";
}

// A ds_load's planned window follows dsReadPriority, not DAG id, so the address producer
// of the ds_load the queue issues first is ranked first. `addrB` has the larger DAG id, but
// its ds_load feeds the first WMMA and so comes first in dsReadPriority.
TEST_F(DAGSchedulerPassTest, DsAddressProducerFollowsDsReadPriority) {
    bb->addSuccessor(bb);
    StinkyInstruction* addrA = createVAddInBlock(bb, arch, /*dst=*/200, /*src0=*/60, /*src1=*/61);
    StinkyInstruction* addrB = createVAddInBlock(bb, arch, /*dst=*/204, /*src0=*/62, /*src1=*/63);
    createMovableDsLoad(/*destReg=*/8, /*addrReg=*/200, /*ldsToken=*/0);
    createMovableDsLoad(/*destReg=*/220, /*addrReg=*/204, /*ldsToken=*/1);
    createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/100, /*src0Start=*/220);
    createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/120, /*src0Start=*/8);

    runPassWithUnrollGemm();

    EXPECT_LT(positionOf(*bb, addrB), positionOf(*bb, addrA))
        << "the producer of the higher-priority ds_load must issue first";
}

// A ds_load's planned window follows the order the merged DAG lets it issue in. One token
// chains the ds_loads in dsReadPriority order. `loadA` overwrites `loadB`'s address register,
// so B -> A is a data edge. Priority A, B, C: the requested A -> B is dropped as a cycle and
// B -> C kept, so the order is B, A, C. Priority A, C, B: A -> C is kept and C -> B dropped,
// so the order is B, A, C again, not C first. Either way B's address producer is ranked first.
TEST_F(DAGSchedulerPassTest, DsAddressProducerFollowsMergedDsOrder) {
    auto schedule = [&](bool cBeforeB) {
        am.clear();
        func = std::make_unique<Function>("ds_order_dropped_request");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("loop_body");
        bb->addSuccessor(bb);
        StinkyInstruction* addrA =
            createVAddInBlock(bb, arch, /*dst=*/200, /*src0=*/60, /*src1=*/61);
        StinkyInstruction* addrB =
            createVAddInBlock(bb, arch, /*dst=*/204, /*src0=*/62, /*src1=*/63);
        StinkyInstruction* addrC =
            createVAddInBlock(bb, arch, /*dst=*/208, /*src0=*/64, /*src1=*/65);
        createMovableDsLoad(/*destReg=*/212, /*addrReg=*/204, /*ldsToken=*/0);
        createMovableDsLoad(/*destReg=*/204, /*addrReg=*/200, /*ldsToken=*/0);
        createMovableDsLoad(/*destReg=*/220, /*addrReg=*/208, /*ldsToken=*/0);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/100, /*src0Start=*/204);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/116, /*src0Start=*/cBeforeB ? 220 : 212);
        createWmmaF32_16x16x16_bf16_in(bb, /*destStart=*/132, /*src0Start=*/cBeforeB ? 212 : 220);
        runPassWithUnrollGemm();
        return std::tuple{positionOf(*bb, addrA), positionOf(*bb, addrB), positionOf(*bb, addrC)};
    };

    const auto [abcA, abcB, abcC] = schedule(/*cBeforeB=*/false);
    EXPECT_LT(abcB, abcA) << "B issues before A, so its address producer must too";
    EXPECT_LT(abcB, abcC);

    const auto [acbA, acbB, acbC] = schedule(/*cBeforeB=*/true);
    EXPECT_LT(acbB, acbA);
    EXPECT_LT(acbB, acbC) << "the kept A -> C puts C after A, so B's address producer leads";
}

// DS reads + WMMAs: scheduler must not issue WMMAs back-to-back when other
// instructions exist. With real ds_load latency, WMMAs are not latency-free
// until ds_reads are issued and latency elapses, so we get: 4 ds_load, then 2
// wmma. The rule "lastPickedWasWMMA => prefer other" ensures that when both
// WMMA and other are ready we interleave (no consecutive WMMAs).
TEST_F(DAGSchedulerPassTest, DSReadAndWMMA_NoConsecutiveWMMA) {
    const int addrReg = 24;
    createDsReadB128InBlock(bb, arch, 8, addrReg);                 // v[8:11]
    createDsReadB128InBlock(bb, arch, 12, addrReg);                // v[12:15]
    createDsReadB128InBlock(bb, arch, 16, addrReg);                // v[16:19]
    createDsReadB128InBlock(bb, arch, 20, addrReg);                // v[20:23]
    StinkyInstruction* wmma1 = createWmmaF32_16x16x16_bf16(0, 8);  // v[0:7] v[8:15] v[8:15] v[0:7]
    StinkyInstruction* wmma2 =
        createWmmaF32_16x16x16_bf16(0, 16);  // v[0:7] v[16:23] v[16:23] v[0:7]
    ASSERT_NE(wmma1, nullptr);
    ASSERT_NE(wmma2, nullptr);

    runPassWithUnrollGemm();

    // With real latency, all 4 ds_load are issued first, then 2 wmma. No two
    // WMMAs in a row.
    std::vector<std::pair<std::string, int>> sequence;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction* inst = cast<StinkyInstruction>(&ir);
        const char* mnem = inst->getHwInstDesc() ? inst->getHwInstDesc()->mnemonic : nullptr;
        if (!mnem) continue;
        if (std::string(mnem) == "ds_load_b128") {
            if (!inst->getDestRegs().empty() && inst->getDestRegs()[0].isRegister())
                sequence.push_back(
                    {"ds_load_b128", static_cast<int>(inst->getDestRegs()[0].reg.idx)});
        } else if (std::string(mnem) == "v_wmma_f32_16x16x16_bf16") {
            if (!inst->getSrcRegs().empty() && inst->getSrcRegs()[0].isRegister())
                sequence.push_back(
                    {"v_wmma_f32_16x16x16_bf16", static_cast<int>(inst->getSrcRegs()[0].reg.idx)});
        }
    }

    ASSERT_EQ(sequence.size(), 6u) << "Expected 6 instructions (4 ds_load + 2 wmma)";
    // All 4 ds_load first (real latency: WMMAs not ready until latency elapses)
    EXPECT_EQ(sequence[0].first, "ds_load_b128");
    EXPECT_EQ(sequence[0].second, 8);
    EXPECT_EQ(sequence[1].first, "ds_load_b128");
    EXPECT_EQ(sequence[1].second, 12);
    EXPECT_EQ(sequence[2].first, "ds_load_b128");
    EXPECT_EQ(sequence[2].second, 16);
    EXPECT_EQ(sequence[3].first, "ds_load_b128");
    EXPECT_EQ(sequence[3].second, 20);
    // Then 2 wmma; rule ensures we never issue two WMMAs in a row when other work
    // exists
    EXPECT_EQ(sequence[4].first, "v_wmma_f32_16x16x16_bf16");
    EXPECT_EQ(sequence[4].second, 8);
    EXPECT_EQ(sequence[5].first, "v_wmma_f32_16x16x16_bf16");
    EXPECT_EQ(sequence[5].second, 16);
    // When other instructions exist, scheduler prefers them after a WMMA (no
    // back-to-back WMMA). Here with real latency only WMMAs are left at the end
    // so they are issued consecutively.
}

// ---------------------------------------------------------------------------
// Property: when all independent, WMMA fires first (Phase B), then ds_loads
// and VALU fill the WMMA latency window.
// Within that window, ds_load has priority over VALU.
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, IndependentWMMAFirst_ThenDsThenVALU) {
    const int addrReg = 80;
    // 3 independent ds_loads (LDS pseudo-reg makes them movable in DAG)
    createMovableDsLoad(0, addrReg, 1);
    createMovableDsLoad(4, addrReg, 2);
    createMovableDsLoad(8, addrReg, 3);
    // 3 independent VALUs
    createVAddInBlock(bb, arch, 40, 41, 42);
    createVAddInBlock(bb, arch, 43, 44, 45);
    createVAddInBlock(bb, arch, 46, 47, 48);
    // 1 independent WMMA
    createWmmaF32_16x16x16_bf16(12, 50);

    runPassWithUnrollGemm();

    int firstWmmaPos = -1;
    int firstDsPos = -1;
    int firstValuPos = -1;
    int pos = 0;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        const HwInstDesc* hw = inst->getHwInstDesc();
        if (!hw || !hw->mnemonic) continue;
        std::string_view mnem(hw->mnemonic);
        if (mnem.find("wmma") != std::string_view::npos) {
            if (firstWmmaPos < 0) firstWmmaPos = pos;
        } else if (mnem.find("ds_load") != std::string_view::npos) {
            if (firstDsPos < 0) firstDsPos = pos;
        } else if (mnem.find("v_add") != std::string_view::npos) {
            if (firstValuPos < 0) firstValuPos = pos;
        }
        pos++;
    }

    ASSERT_GE(firstWmmaPos, 0) << "No WMMA found";
    ASSERT_GE(firstDsPos, 0) << "No ds_load found";
    ASSERT_GE(firstValuPos, 0) << "No VALU found";
    EXPECT_LT(firstWmmaPos, firstDsPos) << "WMMA should fire before ds_load (Phase B)";
    EXPECT_LT(firstDsPos, firstValuPos)
        << "DS loads should be prioritized before VALU during WMMA latency";
}

TEST_F(DAGSchedulerPassTest, GirModeledTensorLoadDoesNotCutSchedulingRegion) {
    StinkyInstruction* independentRead = createDsReadB128InBlock(bb, arch, 0, 80);
    independentRead->addModifier<GirActionData>(
        GirActionData{0, 0, GirActionKind::Ds, {GirAccessData{false, 1, 1, -1, 0, 0, false}}});

    StinkyInstruction* tensorLoad = createTensorLoadInBlock(bb, arch, 300, 308);
    ASSERT_TRUE(hasSideEffect(*tensorLoad));
    tensorLoad->addModifier<GirActionData>(
        GirActionData{1, 0, GirActionKind::Tensor, {GirAccessData{true, 0, 1, -1, 0, 0, false}}});

    StinkyInstruction* dependentRead = createDsReadB128InBlock(bb, arch, 4, 84);
    dependentRead->addModifier<GirActionData>(
        GirActionData{2, 0, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});

    StinkyInstruction* independentWmma = createWmmaF32_16x16x16_bf16(100, 200);
    ASSERT_NE(independentWmma, nullptr);
    func->setStringMetaData(kGirFrameContractKey, "gir-frame-contract\n");

    ASSERT_FALSE(hasSideEffect(*independentRead));
    ASSERT_FALSE(hasSideEffect(*tensorLoad));
    ASSERT_FALSE(hasSideEffect(*dependentRead));

    runPassWithUnrollGemm();

    const std::string order = scheduleOrder(*bb);
    EXPECT_LT(positionOf(*bb, independentWmma), positionOf(*bb, independentRead)) << order;
    EXPECT_LT(positionOf(*bb, tensorLoad), positionOf(*bb, dependentRead)) << order;
}

// ---------------------------------------------------------------------------
// Co-execution hazard (regression test for destOverlapsActiveWmmaSrc):
// a ds_load whose dest VGPRs overlap the in-flight WMMA's src VGPRs must NOT be
// issued inside that WMMA's latency window, because the load could clobber a
// source register the WMMA is still reading.
//
// Setup: WMMA #0 reads v[50:58); the ds_load writes v[52:56) (overlap). Four
// more independent WMMAs (disjoint registers) are available. While WMMA #0 is
// in flight the ds_load is held back by the hazard gate, so the scheduler
// issues the next independent WMMA (D#100) first and only then the ds_load,
// once a WMMA whose sources it does not touch is the active one:
//
//   wmma D#12  ->  wmma D#100  ->  ds_load D#52  ->  wmma D#108/116/124
//
// Without the hazard gate the ds_load would issue right after WMMA #0
// (wmma D#12 -> ds_load -> wmma D#100 -> ...), clobbering v[52:56) mid-read.
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, WmmaSrcOverlap_HazardDsLoadDeferredPastWindow) {
    const int addrReg = 80;
    // F8 MX WMMA fires first (Phase B). Its src VGPRs are v[50:58) (src0/src1)
    // and v[12:20) (acc); see createWmmaScaleF8. cost latency=8 keeps the
    // co-issue window open so the hazard gate is exercised.
    createWmmaScaleF8(/*destStart=*/12, /*src0Start=*/50);
    // ds_load dest v[52:56) overlaps the WMMA's src0 v[50:58): co-exec hazard.
    createMovableDsLoad(/*destReg=*/52, addrReg, /*ldsToken=*/1);
    // Independent WMMAs (registers disjoint from the hazard pair and from each
    // other) to fill the latency window ahead of the deferred ds_load.
    for (int i = 0; i < 4; i++)
        createWmmaScaleF8(/*destStart=*/100 + i * 8, /*src0Start=*/200 + i * 8);

    int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount)
        << "hazard deferral must not drop instructions";

    // Collect (mnemonic-kind, first-dest-vgpr) in scheduled order.
    std::vector<std::pair<std::string, int>> seq;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        const HwInstDesc* hw = inst->getHwInstDesc();
        if (!hw || !hw->mnemonic) continue;
        std::string_view mnem(hw->mnemonic);
        std::string kind = mnem.find("wmma") != std::string_view::npos      ? "wmma"
                           : mnem.find("ds_load") != std::string_view::npos ? "ds"
                                                                            : std::string(mnem);
        int dst = (!inst->getDestRegs().empty() && inst->getDestRegs()[0].isRegister())
                      ? static_cast<int>(inst->getDestRegs()[0].reg.idx)
                      : -1;
        seq.push_back({kind, dst});
    }

    const std::vector<std::pair<std::string, int>> expected = {
        {"wmma", 12}, {"wmma", 100}, {"ds", 52}, {"wmma", 108}, {"wmma", 116}, {"wmma", 124},
    };
    EXPECT_EQ(seq, expected)
        << "hazardous ds_load must be deferred until an independent WMMA (D#100) "
           "has "
           "issued; it must not co-issue inside WMMA D#12's latency window";
}

// GIR deliberately has no physical fence in the scheduler input. A ds_load whose address is still
// behind a VALU producer is therefore free to move, but issuing it immediately would make the final
// InsertWaitAluPass repair the choice with a strict va_vdst. The GIR path should prefer independent
// WMMAs until the wait either clears or becomes non-strict. Non-GIR scheduling keeps its
// established order, and the DS load remains the fallback when no independent work exists.
TEST_F(DAGSchedulerPassTest, GirFreeScheduleDefersDsThatWouldRequireWaitAlu) {
    auto schedule = [&](bool girFramePipeline) {
        am.clear();
        func = std::make_unique<Function>(girFramePipeline ? "gir_wait_aware" : "legacy_order");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("loop_body");

        // One address VALU feeds both the first WMMA and the DS load. Once the WMMA issues, the
        // load is legally ready but reading v400 immediately still needs va_vdst. Its destination
        // is disjoint from every WMMA, so the older active-source overlap gate is not involved.
        createVAddInBlock(bb, arch, /*destReg=*/400, /*src0Reg=*/401, /*src1Reg=*/402);
        createWmmaScaleF8(/*destStart=*/50, /*src0Start=*/400);
        StinkyInstruction* ds = createDsReadB128InBlock(bb, arch, /*destReg=*/600, /*addrReg=*/400);
        ds->addModifier<GirActionData>(
            GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
        // A GIR-modeled op leaves the region cuts only when a contract is loaded.
        func->setStringMetaData(kGirFrameContractKey, "gir-frame-contract\n");
        std::vector<StinkyInstruction*> independent;
        independent.reserve(4);
        for (int i = 0; i < 4; ++i)
            independent.push_back(
                createWmmaScaleF8(/*destStart=*/100 + i * 16, /*src0Start=*/300 + i * 16));

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.waitAluHoldStrictCount = 2;
        pfc.dagFeatures.girFramePipeline = girFramePipeline;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);

        WaitAluTracker tracker(ctx, gfx1250InsertWaitAluOptions(/*enableESM2TrackValuVsrc=*/false));
        WaitAluNeed dsNeed;
        for (IRBase& ir : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (!inst) continue;
            if (inst == ds) {
                dsNeed = tracker.query(*inst);
                break;
            }
            tracker.commit(*inst);
        }
        const int dsPos = positionOf(*bb, ds);
        int independentBeforeDs = 0;
        for (StinkyInstruction* wmma : independent)
            independentBeforeDs += positionOf(*bb, wmma) < dsPos;
        return std::tuple{dsPos, independentBeforeDs, countStinkyInstructions(*bb), dsNeed.vaVdst,
                          dsNeed.vmVsrc};
    };

    const auto [legacyDs, legacyWmmasBefore, legacyCount, legacyVa, legacyVm] =
        schedule(/*girFramePipeline=*/false);
    EXPECT_TRUE(legacyVa >= 0 || legacyVm >= 0)
        << "the control schedule must actually require the wait this GIR policy avoids";

    const auto [girDs, girWmmasBefore, girCount, girVa, girVm] =
        schedule(/*girFramePipeline=*/true);
    EXPECT_GT(girDs, legacyDs)
        << "the GIR policy should defer a DS load that would otherwise require s_wait_alu";
    EXPECT_GT(girWmmasBefore, legacyWmmasBefore)
        << "GIR should use ready independent WMMAs to advance the scoreboard; predicted va_vdst="
        << girVa << " vm_vsrc=" << girVm;
    EXPECT_TRUE((girVa < 0 || girVa > 2) && (girVm < 0 || girVm > 2))
        << "GIR may retain a weak wait to preserve refill overlap, but must age a strict wait "
           "before issuing; predicted va_vdst="
        << girVa << " vm_vsrc=" << girVm;
    EXPECT_EQ(girCount, legacyCount) << "wait-aware scheduling must not drop instructions";
}

// promoteDueLastDs (L2) must share the GIR wait-ALU eligibility gate with bestDsRead(). When a
// stage has reached its end (due) and promoteDueLastDs is active (wmmaParentValuFirst), a GIR
// ds_load whose address VALU would still require a strict s_wait_alu must not be force-promoted
// ahead of independent WMMAs that age the wait out.
TEST_F(DAGSchedulerPassTest, PromoteDueLastDsRespectsGirWaitAluGate) {
    am.clear();
    func = std::make_unique<Function>("gir_due_last_ds");
    setFunctionArch(*func, arch);
    bb = func->createBasicBlock("loop_body");
    bb->addSuccessor(bb);

    // Address VALU feeds the first WMMA and the DS load; the DS load feeds a barrier (LDS token 9)
    // so DsSpreadPacer gives its stage an end at window 0 and marks it due as soon as it is ready.
    createVAddInBlock(bb, arch, /*destReg=*/400, /*src0Reg=*/401, /*src1Reg=*/402);
    createWmmaScaleF8(/*destStart=*/50, /*src0Start=*/400);
    StinkyInstruction* ds = createMovableDsLoad(/*destReg=*/600, /*addrReg=*/400, /*ldsToken=*/9);
    ds->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    func->setStringMetaData(kGirFrameContractKey, "gir-frame-contract\n");

    createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);

    for (int i = 0; i < 6; ++i)
        createWmmaScaleF8(/*destStart=*/100 + i * 16, /*src0Start=*/300 + i * 16);

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsSpread = true;
    pfc.dagFeatures.wmmaParentValuFirst = true;
    pfc.dagFeatures.waitAluHoldStrictCount = 2;
    pfc.dagFeatures.girFramePipeline = true;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    WaitAluTracker tracker(ctx, gfx1250InsertWaitAluOptions(/*enableESM2TrackValuVsrc=*/false));
    WaitAluNeed dsNeed;
    for (IRBase& ir : *bb) {
        auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (!inst) continue;
        if (inst == ds) {
            dsNeed = tracker.query(*inst);
            break;
        }
        tracker.commit(*inst);
    }
    EXPECT_TRUE((dsNeed.vaVdst < 0 || dsNeed.vaVdst > 2) &&
                (dsNeed.vmVsrc < 0 || dsNeed.vmVsrc > 2))
        << "promoteDueLastDs must not bypass girDsWouldWaitAlu; predicted va_vdst=" << dsNeed.vaVdst
        << " vm_vsrc=" << dsNeed.vmVsrc << "\n"
        << scheduleOrder(*bb);
}

// A held GIR ds_load is a candidate-specific restriction, not a FIFO-wide one. GIR waitcnt
// insertion runs after scheduling and derives dscnt ranks from the resulting issue order, so an
// independent later ds_load remains free to fill the current WMMA window.
TEST_F(DAGSchedulerPassTest, GirWaitAwareSelectionSkipsHeldDsForIndependentDs) {
    createVAddInBlock(bb, arch, /*destReg=*/400, /*src0Reg=*/401, /*src1Reg=*/402);
    createWmmaScaleF8(/*destStart=*/50, /*src0Start=*/400);

    StinkyInstruction* held = createDsReadB128InBlock(bb, arch, /*destReg=*/600, /*addrReg=*/400);
    held->addModifier<GirActionData>(
        GirActionData{1, 1, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    StinkyInstruction* independent =
        createDsReadB128InBlock(bb, arch, /*destReg=*/620, /*addrReg=*/500);
    independent->addModifier<GirActionData>(
        GirActionData{2, 2, GirActionKind::Ds, {GirAccessData{false, 0, 1, -1, 0, 0, false}}});
    // A GIR-modeled op leaves the region cuts only when a contract is loaded.
    func->setStringMetaData(kGirFrameContractKey, "gir-frame-contract\n");

    for (int i = 0; i < 4; ++i)
        createWmmaScaleF8(/*destStart=*/100 + i * 16, /*src0Start=*/300 + i * 16);

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.waitAluHoldStrictCount = 2;
    pfc.dagFeatures.girFramePipeline = true;
    ctx.setPassFeatureConfig(pfc);

    const int beforeCount = countStinkyInstructions(*bb);
    pass->run(*func, ctx, am);

    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);
    EXPECT_LT(positionOf(*bb, independent), positionOf(*bb, held))
        << "a wait-free GIR ds_load must not be blocked behind a different candidate's "
           "wait_alu hold";
}

// A ds_load whose only matrix consumer is the header, reached through the latch backedge, has
// no consumer inside this region: the region DAG is linear, so that consumer is a predecessor
// here and never a successor. It therefore carries no deadline and issues after every load the
// region does wait on -- the ordering the backedge affinity correction exists to protect, now
// also guaranteed one level above it by the deadline bucket. Both arms must agree.
TEST_F(DAGSchedulerPassTest, GirBackedgeLoadCarriesNoRegionDeadline) {
    auto schedule = [&](bool girFramePipeline) {
        am.clear();
        func = std::make_unique<Function>(girFramePipeline ? "gir_backedge" : "flat_indices");
        setFunctionArch(*func, arch);
        BasicBlock* preheader = func->createBasicBlock("preheader");
        BasicBlock* header = func->createBasicBlock("header");
        BasicBlock* latch = func->createBasicBlock("latch");
        func->addEdge(preheader, header);
        func->addEdge(header, latch);
        func->addEdge(latch, header);

        auto contract = std::make_shared<GirFrameContract>();
        contract->loaded = true;
        contract->generations.emplace(0, GirGenerationSpec{0, 2, 0});
        func->setStructMetaData<GirFrameContract>(kGirFrameContractKey, contract);

        bb = preheader;
        createVAddInBlock(bb, arch, /*destReg=*/200, /*src0Reg=*/500, /*src1Reg=*/501);
        bb = header;
        createWmmaScaleF8(/*destStart=*/12, /*src0Start=*/200);

        bb = latch;
        StinkyInstruction* backedgeRead =
            createDsReadB128InBlock(bb, arch, /*destReg=*/200, /*addrReg=*/400);
        backedgeRead->addModifier<GirActionData>(GirActionData{
            10, 10, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 1, -1, false}}});
        StinkyInstruction* sameFrameRead =
            createDsReadB128InBlock(bb, arch, /*destReg=*/300, /*addrReg=*/401);
        sameFrameRead->addModifier<GirActionData>(GirActionData{
            20, 20, GirActionKind::Ds, {GirAccessData{false, 1, 2, 0, 0, -1, false}}});
        createWmmaScaleF8(/*destStart=*/40, /*src0Start=*/300);

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.girFramePipeline = girFramePipeline;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);

        return std::pair{positionOf(*latch, backedgeRead), positionOf(*latch, sameFrameRead)};
    };

    const auto [flatBackedge, flatSameFrame] = schedule(/*girFramePipeline=*/false);
    EXPECT_LT(flatSameFrame, flatBackedge)
        << "the load this region waits on must precede one no consumer here waits on";

    const auto [girBackedge, girSameFrame] = schedule(/*girFramePipeline=*/true);
    EXPECT_LT(girSameFrame, girBackedge)
        << "a header consumer reached through the latch backedge belongs to the next frame";
}

// The same rule where the deadline bucket cannot express it. Both loads feed the SAME latch
// WMMA, so both carry that deadline and the bucket cannot separate them; only affinity orders
// them. One of them is also read by the header across the backedge, whose low function index
// would otherwise win the comparison and drag it ahead of the peer this trip actually waits on.
TEST_F(DAGSchedulerPassTest, GirBackedgeAffinityDoesNotOutrankItsDeadlinePeer) {
    auto schedule = [&](bool girFramePipeline) {
        am.clear();
        func = std::make_unique<Function>(girFramePipeline ? "gir_peer" : "flat_peer");
        setFunctionArch(*func, arch);
        BasicBlock* preheader = func->createBasicBlock("preheader");
        BasicBlock* header = func->createBasicBlock("header");
        BasicBlock* latch = func->createBasicBlock("latch");
        func->addEdge(preheader, header);
        func->addEdge(header, latch);
        func->addEdge(latch, header);

        auto contract = std::make_shared<GirFrameContract>();
        contract->loaded = true;
        contract->generations.emplace(0, GirGenerationSpec{0, 2, 0});
        func->setStructMetaData<GirFrameContract>(kGirFrameContractKey, contract);

        bb = preheader;
        createVAddInBlock(bb, arch, /*destReg=*/200, /*src0Reg=*/500, /*src1Reg=*/501);
        bb = header;
        createWmmaScaleF8(/*destStart=*/12, /*src0Start=*/200);

        bb = latch;
        // Lower dag id, and the only consumer is this trip's WMMA.
        StinkyInstruction* peerRead =
            createDsReadB128InBlock(bb, arch, /*destReg=*/300, /*addrReg=*/400);
        peerRead->addModifier<GirActionData>(GirActionData{
            20, 20, GirActionKind::Ds, {GirAccessData{false, 1, 2, 0, 0, -1, false}}});
        // Feeds this trip's WMMA too, but its dest is also the header's source next trip.
        StinkyInstruction* dualRead =
            createDsReadB128InBlock(bb, arch, /*destReg=*/200, /*addrReg=*/401);
        dualRead->addModifier<GirActionData>(GirActionData{
            10, 10, GirActionKind::Ds, {GirAccessData{false, 0, 2, 0, 1, -1, false}}});
        StinkyInstruction* latchWmma = createWmmaScaleF8(/*destStart=*/40, /*src0Start=*/300);
        latchWmma->addSrcReg(StinkyRegister("v", 200, 1));

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.girFramePipeline = girFramePipeline;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);

        return std::pair{positionOf(*latch, peerRead), positionOf(*latch, dualRead)};
    };

    const auto [flatPeer, flatDual] = schedule(/*girFramePipeline=*/false);
    EXPECT_LT(flatDual, flatPeer)
        << "without the correction the header's function index drags the backedge load ahead";

    const auto [girPeer, girDual] = schedule(/*girFramePipeline=*/true);
    EXPECT_LT(girPeer, girDual)
        << "inside one deadline the backedge consumer must not outrank this trip's peer";
}

// ---------------------------------------------------------------------------
// Co-execution hazard, VALU variant (regression test for
// destOverlapsActiveWmmaSrc on the VALU path): a VALU whose dest VGPR overlaps
// the in-flight WMMA's src VGPRs must NOT be issued inside that WMMA's latency
// window, because it could clobber a source register the WMMA is still reading.
//
// Unlike the ds_load variant, a VALU only becomes co-issue pickable at the
// positions set in the WMMA's co-issue window (MXWMMA_SCALE = 0x00C0, i.e.
// positions 6/7). Right after issue the position is 1, where isValuPickable()
// is already false, so extra non-hazardous fillers are needed to advance the
// co-issue timeline into a pickable position while WMMA #0 is still in flight.
// That is exactly the moment the hazard gate must fire:
//   - 3 non-hazardous ds_loads (v[300:], v[320:], v[340:]) fill the per-WMMA DS
//   cap and
//     advance positions 1 -> 4.
//   - 3 independent scalar ops advance positions 4 -> 7; at position 6 the VALU
//   becomes
//     co-issue pickable while WMMA #0 (v[50:58)) is still the active window.
//
// With the gate the hazardous VALU (dst v52) is skipped at position 6 (inside
// WMMA #0's window) and deferred until that window closes; it then issues right
// after D#100 opens a non-overlapping window. Without the gate it would
// co-issue at position 6, clobbering v52.
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, WmmaSrcOverlap_HazardValuDeferredPastWindow) {
    const int addrReg = 400;
    auto createScalarOp = [&](int dst, int src0, int src1) {
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_add_u32, arch));
        inst->addDestReg(StinkyRegister("s", dst, 1));
        inst->addSrcReg(StinkyRegister("s", src0, 1));
        inst->addSrcReg(StinkyRegister("s", src1, 1));
        return inst;
    };
    // F8 MX WMMA fires first (Phase B). Its src VGPRs are v[50:58) (src0/src1)
    // and v[12:20) (acc); latency=8 keeps the co-issue window open so the gate is
    // exercised.
    createWmmaScaleF8(/*destStart=*/12, /*src0Start=*/50);
    // Hazardous VALU: dst v52 overlaps the WMMA's src0 v[50:58): co-exec hazard.
    createVAddInBlock(bb, arch, /*destReg=*/52, /*src0Reg=*/60, /*src1Reg=*/61);
    // Non-hazardous fillers to advance the co-issue timeline into a VALU-pickable
    // position (6) while WMMA #0 is still in flight.
    createMovableDsLoad(/*destReg=*/300, addrReg, /*ldsToken=*/1);
    createMovableDsLoad(/*destReg=*/320, addrReg, /*ldsToken=*/2);
    createMovableDsLoad(/*destReg=*/340, addrReg, /*ldsToken=*/3);
    createScalarOp(/*dst=*/10, 11, 12);
    createScalarOp(/*dst=*/13, 14, 15);
    createScalarOp(/*dst=*/16, 17, 18);
    // Independent WMMAs (registers disjoint from the hazard pair and each other)
    // to fill the latency windows ahead of the deferred VALU.
    for (int i = 0; i < 4; i++)
        createWmmaScaleF8(/*destStart=*/100 + i * 16, /*src0Start=*/200 + i * 16);

    int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm(/*dsSpread=*/false);
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount)
        << "hazard deferral must not drop instructions";

    // Collect (mnemonic-kind, first-dest-reg) in scheduled order.
    std::vector<std::pair<std::string, int>> seq;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        const HwInstDesc* hw = inst->getHwInstDesc();
        if (!hw || !hw->mnemonic) continue;
        std::string_view mnem(hw->mnemonic);
        std::string kind = mnem.find("wmma") != std::string_view::npos      ? "wmma"
                           : mnem.find("ds_load") != std::string_view::npos ? "ds"
                           : mnem.rfind("v_", 0) == 0                       ? "valu"
                           : mnem.rfind("s_", 0) == 0                       ? "s"
                                                                            : std::string(mnem);
        int dst = (!inst->getDestRegs().empty() && inst->getDestRegs()[0].isRegister())
                      ? static_cast<int>(inst->getDestRegs()[0].reg.idx)
                      : -1;
        seq.push_back({kind, dst});
    }

    // Hazardous VALU (dst v52) is deferred past WMMA D#12's window, then issues
    // right after the first independent WMMA (D#100), whose window no longer
    // overlaps v52.
    const std::vector<std::pair<std::string, int>> expected = {
        {"wmma", 12}, {"ds", 300},   {"ds", 320},  {"ds", 340},   {"s", 10},     {"s", 13},
        {"s", 16},    {"wmma", 100}, {"valu", 52}, {"wmma", 116}, {"wmma", 132}, {"wmma", 148},
    };
    EXPECT_EQ(seq, expected) << "hazardous VALU (dst v52) must not co-issue "
                                "inside WMMA D#12's latency window; "
                                "it must be deferred until that window closes, "
                                "then issue once a non-overlapping "
                                "WMMA window is open";
}

// ---------------------------------------------------------------------------
// Hidden-stall window fill (pickFreeBest allowHiddenStall path): a SALU that is
// only blocked by a src RAW hazard whose remaining wait fits under the active
// WMMA's latency shadow may be co-issued *inside* that window — the stall we
// pay waiting for its src is hidden by the in-flight WMMA, so it costs no extra
// cycles. It must therefore be preferred over starting the next independent
// WMMA.
//
// Setup (region, not a loop, so no loop-head deferral):
//   - WMMA #0 (v[12:20)) fires first (Phase B) and opens an 8-cycle window.
//   - A chain of inter-dependent SALUs a0 -> a1 -> a2 -> a3, each writing
//   s(100+i)
//     with latency=2 > issue=1 so issuing it stamps a 1-cycle data-ready
//     latency on its dest (the src RAW gate for the next link). a0 is free;
//     a1..a3 are each RAW-blocked for 1 cycle, which fits under WMMA #0's
//     remaining latency shadow, so every link is a valid hidden-stall fill. The
//     chain is strict, so only one link is ready at a time — their relative
//     order is forced by the DAG; the test is purely about whether each link
//     lands inside the window.
//   - WMMA #1 (v[200:208)) is independent and ready.
//
// Expected (new behavior):  wmma#0, a0, a1, a2, a3, wmma#1
//   Every chain link is co-issued inside wmma#0's window, ahead of wmma#1.
// Old behavior would issue wmma#1 as soon as a0's consumer was RAW-blocked
// (wmma#0, a0, wmma#1, a1, a2, a3), because a RAW-blocked SALU was never
// pickable inside the window.
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, HiddenStallSaluFillsWmmaWindowBeforeNextWmma) {
    auto createScalarAdd = [&](int dst, int src0, int src1) {
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_add_u32, arch));
        inst->addDestReg(StinkyRegister("s", dst, 1));
        inst->addSrcReg(StinkyRegister("s", src0, 1));
        inst->addSrcReg(StinkyRegister("s", src1, 1));
        return inst;
    };

    // WMMA #0 fires first (Phase B), latency=8 keeps its co-issue window open.
    createWmmaScaleF8(/*destStart=*/12, /*src0Start=*/50);
    // Chain a0 -> a1 -> a2 -> a3: a_i writes s(100+i), a_(i+1) reads it (RAW).
    // Each 1-cycle wait fits the shrinking window (positions 2,4,6,8), so all
    // four are hidden-stall filled inside WMMA #0's window.
    const int kChain = 4;
    for (int i = 0; i < kChain; i++) {
        const int src0 = (i == 0) ? 0 : (100 + i - 1);  // previous link's dest
        StinkyInstruction* a = createScalarAdd(/*dst=*/100 + i, src0, /*src1=*/1);
        a->issueCycles = 1;
        a->latencyCycles = 2;
    }
    // WMMA #1: independent (disjoint regs) and ready.
    createWmmaScaleF8(/*destStart=*/200, /*src0Start=*/220);

    int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount)
        << "hidden-stall fill must not drop instructions";

    std::vector<std::pair<std::string, int>> seq;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        const HwInstDesc* hw = inst->getHwInstDesc();
        if (!hw || !hw->mnemonic) continue;
        std::string_view mnem(hw->mnemonic);
        std::string kind = mnem.find("wmma") != std::string_view::npos ? "wmma"
                           : mnem.rfind("s_", 0) == 0                  ? "s"
                                                                       : std::string(mnem);
        int dst = (!inst->getDestRegs().empty() && inst->getDestRegs()[0].isRegister())
                      ? static_cast<int>(inst->getDestRegs()[0].reg.idx)
                      : -1;
        seq.push_back({kind, dst});
    }

    const std::vector<std::pair<std::string, int>> expected = {
        {"wmma", 12}, {"s", 100}, {"s", 101}, {"s", 102}, {"s", 103}, {"wmma", 200},
    };
    EXPECT_EQ(seq, expected) << "every link of the RAW-dependent SALU chain must "
                                "be co-issued inside WMMA #0's latency "
                                "window (each 1-cycle wait hidden by the "
                                "in-flight WMMA), ahead of the independent "
                                "WMMA #1";
}

// ---------------------------------------------------------------------------
// Property: evenSpreadFillers spreads SALU fillers one per WMMA window.
//
// Region: 4 independent WMMAs + 4 independent SALUs, so the quota is
// ceil(4 / 4) = 1 filler per window.
//   off: the first WMMA's window stays open for its full co-issue length, so
//        the scheduler packs several SALUs into it and starves later windows.
//   on:  each window closes after 1 SALU and the next WMMA issues, giving
//        wmma, s, wmma, s, ... with at most 1 SALU between WMMAs.
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, EvenSpreadFillersPlacesOneSaluPerWmmaWindow) {
    auto saluCountsBetweenWmmas = [&](bool evenSpread) {
        am.clear();
        func = std::make_unique<Function>("even_spread");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("loop_body");
        bb->addSuccessor(bb);

        for (int i = 0; i < 4; ++i)
            createWmmaScaleF8(/*destStart=*/12 + i * 16, /*src0Start=*/200 + i * 16);
        for (int i = 0; i < 4; ++i) {
            AsmIRBuilder builder(*bb, arch);
            StinkyInstruction* s = builder.create(getMCIDByUOp(GFX::s_add_u32, arch));
            s->addDestReg(StinkyRegister("s", 100 + i, 1));
            s->addSrcReg(StinkyRegister("s", 0, 1));
            s->addSrcReg(StinkyRegister("s", 1, 1));
        }
        const int before = countStinkyInstructions(*bb);

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.evenSpreadFillers = evenSpread;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        EXPECT_EQ(countStinkyInstructions(*bb), before) << "must not drop instructions";

        // counts[k] = SALUs issued after WMMA #k and before WMMA #k+1.
        std::vector<int> counts;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr || inst->getHwInstDesc() == nullptr) continue;
            if (isMatrixInstruction(*inst))
                counts.push_back(0);
            else if (!counts.empty() &&
                     std::string_view(inst->getHwInstDesc()->mnemonic).rfind("s_", 0) == 0)
                ++counts.back();
        }
        return counts;
    };

    const std::vector<int> off = saluCountsBetweenWmmas(/*evenSpread=*/false);
    EXPECT_GT(*std::max_element(off.begin(), off.end()), 1)
        << "baseline packs several SALUs into one window (else this test proves nothing)";

    const std::vector<int> on = saluCountsBetweenWmmas(/*evenSpread=*/true);
    EXPECT_EQ(on, (std::vector<int>{1, 1, 1, 1}))
        << "each WMMA window must get exactly its quota of 1 SALU";
}

// wmmaParentValuFirst is a WmmaQueue rule (dag/AGENTS.md): in a WMMA window the VALU that feeds a
// later WMMA goes ahead of ds_loads, but not ahead of a tensor_load.
TEST_F(DAGSchedulerPassTest, WmmaParentValuFirstOutranksDsLoadsButNotTensorLoads) {
    struct Order {
        int valu, tensorLoad, dsBeforeValu;
    };
    auto schedule = [&](bool parentValuFirst) {
        am.clear();
        func = std::make_unique<Function>("parent_valu_first");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("loop_body");
        bb->addSuccessor(bb);

        for (int i = 0; i < 4; ++i)
            createWmmaScaleF8(/*destStart=*/1000 + i * 16, /*src0Start=*/3000 + i * 16);
        StinkyInstruction* ds[3];
        for (int i = 0; i < 3; ++i)
            ds[i] =
                createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/800 + i, /*ldsToken=*/9);
        StinkyInstruction* tensorLoad =
            createMovableTensorLoad(bb, /*src0Reg=*/220, /*src1Reg=*/224, /*ldsToken=*/2);
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* valu = builder.create(getMCIDByUOp(GFX::v_xor_b32, arch));
        valu->addDestReg(StinkyRegister("v", 5000, 1));
        valu->addSrcReg(StinkyRegister("v", 5000, 1));
        valu->addSrcReg(StinkyRegister("v", 5100, 1));
        createWmmaScaleF8(/*destStart=*/2000, /*src0Start=*/5000);

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsSpread = false;
        pfc.dagFeatures.distributeGlobalRead = true;
        pfc.dagFeatures.wmmaParentValuLeadWindows = 48;
        pfc.dagFeatures.wmmaParentValuFirst = parentValuFirst;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);

        const int valuPos = positionOf(*bb, valu);
        const int dsBeforeValu = static_cast<int>(std::count_if(
            std::begin(ds), std::end(ds),
            [&](const StinkyInstruction* d) { return positionOf(*bb, d) < valuPos; }));
        return Order{valuPos, positionOf(*bb, tensorLoad), dsBeforeValu};
    };

    const Order off = schedule(false);
    EXPECT_EQ(off.dsBeforeValu, 3) << scheduleOrder(*bb);
    // One ds_load still goes first, in a cycle of the window without a VALU slot.
    const Order on = schedule(true);
    EXPECT_EQ(on.dsBeforeValu, 1) << scheduleOrder(*bb);
    EXPECT_LT(on.tensorLoad, on.valu) << scheduleOrder(*bb);
}

// Every rule above wmmaParentValuFirst in the priority chain (dag/AGENTS.md) still wins when a
// ready VALU that feeds a WMMA competes with it in the same WMMA window. The WMMAs of
// this test have a VALU slot in every cycle: with the real slots the rivals win the first cycles
// of a window by default, and a wrong order of the rules would not show.
TEST_F(DAGSchedulerPassTest, WmmaParentValuFirstYieldsToHigherLevels) {
    // `valus` VALUs become ready in each window, for the WMMA
    // `lead` windows later. createRival(i) runs after WMMA i and returns the rival once. A rival
    // that lost comes behind all VALUs of its window or, with 6 of them, behind the last VALU of
    // the loop.
    auto check = [&](const char* name, int wmmas, int lead, int valus, auto&& createRival,
                     auto&& configure, int rivalWindow = -1) {
        am.clear();
        func = std::make_unique<Function>("parent_valu_yields");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("loop_body");
        bb->addSuccessor(bb);
        std::unordered_set<const StinkyInstruction*> parents;
        const StinkyInstruction* rival = nullptr;
        for (int i = 0; i < wmmas; ++i) {
            for (int k = 0; k < valus && i >= lead; ++k) {
                AsmIRBuilder builder(*bb, arch);
                StinkyInstruction* valu = builder.create(getMCIDByUOp(GFX::v_xor_b32, arch));
                valu->addDestReg(StinkyRegister("v", 3000 + i * 16 + k, 1));
                valu->addSrcReg(StinkyRegister("v", 3000 + i * 16 + k, 1));
                valu->addSrcReg(StinkyRegister("v", 5900, 1));
                parents.insert(valu);
            }
            createWmmaScaleF8(/*destStart=*/1000 + i * 16, /*src0Start=*/3000 + i * 16)
                ->coIssueWindow = 0xff;
            if (const StinkyInstruction* r = createRival(i)) rival = r;
        }
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsSpread = false;
        pfc.dagFeatures.distributeGlobalRead = true;
        pfc.dagFeatures.wmmaParentValuLeadWindows = lead;
        pfc.dagFeatures.wmmaParentValuFirst = true;
        configure(pfc);
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);

        // VALUs in the window of the rival, before and after it.
        int before = 0, after = 0, window = 0;
        bool seen = false;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (isMatrixInstruction(*inst)) {
                if (seen) break;
                before = 0;
                ++window;
            }
            seen |= inst == rival;
            if (parents.count(inst) != 0) ++(seen ? after : before);
        }
        if (rivalWindow >= 0)
            EXPECT_EQ(window, rivalWindow) << name << scheduleOrder(*bb);
        else
            EXPECT_TRUE(valus < 6 ? before == 0 : after > 0) << name << scheduleOrder(*bb);
    };
    using Rival = const StinkyInstruction*;
    auto none = [](PassFeatureConfig&) {};
    check(
        "tensor_load", 32, 4, 6,
        [&](int i) -> Rival {
            return i == 1 ? createMovableTensorLoad(bb, 220, 224, /*ldsToken=*/2) : nullptr;
        },
        none);
    // No barrier and tensor_load follow this prefetch, so it has no planned window.
    check(
        "released prefetch", 32, 4, 6,
        [&](int i) -> Rival {
            return i == 1 ? createGlobalPrefetchB8(bb, /*vaddrReg=*/220, /*saddrReg=*/60) : nullptr;
        },
        [](PassFeatureConfig& pfc) {
            pfc.dagFeatures.prefetchLeadWmmas = 20;
            pfc.dagFeatures.prefetchLeadMinStageWmmas = 0;
        });
    // The prefetch is planned 20 WMMAs before the end of the loop, so after WMMA 12, and goes
    // behind the VALUs of that window. If the VALUs had priority, it would miss the window.
    check(
        "pinned prefetch", 32, 4, 8,
        [&](int i) -> Rival {
            if (i != 31) return nullptr;
            createMovableDsLoad(/*destReg=*/100, /*addrReg=*/800, /*ldsToken=*/9);
            Rival prefetch =
                createGlobalPrefetchB8(bb, /*vaddrReg=*/1000 + 14 * 16, /*saddrReg=*/60);
            createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);
            createMovableTensorLoad(bb, 40, 44, /*ldsToken=*/9);
            return prefetch;
        },
        [](PassFeatureConfig& pfc) {
            pfc.dagFeatures.prefetchLeadWmmas = 20;
            pfc.dagFeatures.prefetchLeadMinStageWmmas = 0;
        },
        /*rivalWindow=*/12);
    check(
        "barrier", 22, 2, 2,
        [&](int i) -> Rival {
            if (i == 11)
                createMovableDsLoad(/*destReg=*/100, /*addrReg=*/1000 + 11 * 16, /*ldsToken=*/9);
            if (i != 21) return nullptr;
            Rival signal = createMovableWorkgroupBarrier(bb, /*ldsToken=*/9).first;
            createUnrelatedDsLoads(21);
            return signal;
        },
        none);
    check(
        "last ds_load", 32, 4, 6,
        [&](int i) -> Rival {
            if (i != 12) return nullptr;
            Rival ds =
                createMovableDsLoad(/*destReg=*/100, /*addrReg=*/1000 + 12 * 16, /*ldsToken=*/9);
            createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);
            return ds;
        },
        [](PassFeatureConfig& pfc) { pfc.dagFeatures.dsSpread = true; });
}

// ---------------------------------------------------------------------------
// tensor_load_to_lds bounded in-flight credit pool
// (dagFeatures.globalReadQueueDepth / globalReadDrainLatency). The throttle is
// loop-only (uses the CDNA5 loop path), so all of these build a self-loop body
// with 4 movable tensor_loads + 10 VALU.
//
// Model: each issued tensor_load holds a credit for `drainLatency` cycles,
// decayed once per issued instruction (~1 cycle/pick here). With depth D, at
// most D credits may be in flight, so once D loads have issued the scheduler
// must interleave VALU until a credit drains before issuing the next load.
//
// NOTE on the chosen numbers: a credit must survive long enough to still be in
// flight when the next load wants to issue, so the throttle only engages when
// drainLatency > depth. At 1 issue/cycle a credit that drains in <= depth
// cycles frees before the cap is reached, so the hardware sustains D
// loads/cycle with no stall. We therefore use drainLatency comfortably above
// depth and assert the back-to-back run equals exactly depth (D loads, then
// forced interleave).
// ---------------------------------------------------------------------------

// Depth 2: exactly 2 tensor_loads issue back-to-back, then VALU must
// interleave.
TEST_F(DAGSchedulerPassTest, GlobalReadThrottle_Depth2_RespectsQueueDepth) {
    // Self-loop on the entry block so it is in RPO (scheduled) AND detected as a
    // loop (the cross-BB credit carry is loop-only). buildLoopBB makes an
    // unreachable second block, so reuse the entry block here.
    BasicBlock* body = bb;
    body->addSuccessor(body);
    for (int i = 0; i < 4; i++)
        createMovableTensorLoad(body, /*s0=*/i * 12, /*s1=*/i * 12 + 4,
                                /*ldsToken=*/i + 1);
    for (int i = 0; i < 30; i++) createVAddInBlock(body, arch, 40 + i, 80 + i, 100 + i);

    runPassWithGlobalReadThrottle(/*depth=*/2, /*drainLatency=*/8);

    std::vector<std::string> seq = mnemonicSequence(*body);
    EXPECT_EQ(maxConsecutiveTensorLoads(seq), 2)
        << "depth=2: at most 2 tensor_loads in flight before an interleave is "
           "forced";
}

// Depth 3: exactly 3 tensor_loads issue back-to-back, then VALU must
// interleave.
TEST_F(DAGSchedulerPassTest, GlobalReadThrottle_Depth3_RespectsQueueDepth) {
    // Self-loop on the entry block so it is in RPO (scheduled) AND detected as a
    // loop (the cross-BB credit carry is loop-only). buildLoopBB makes an
    // unreachable second block, so reuse the entry block here.
    BasicBlock* body = bb;
    body->addSuccessor(body);
    for (int i = 0; i < 4; i++)
        createMovableTensorLoad(body, /*s0=*/i * 12, /*s1=*/i * 12 + 4,
                                /*ldsToken=*/i + 1);
    for (int i = 0; i < 30; i++) createVAddInBlock(body, arch, 40 + i, 80 + i, 100 + i);

    runPassWithGlobalReadThrottle(/*depth=*/3, /*drainLatency=*/8);

    std::vector<std::string> seq = mnemonicSequence(*body);
    EXPECT_EQ(maxConsecutiveTensorLoads(seq), 3)
        << "depth=3: at most 3 tensor_loads in flight before an interleave is "
           "forced";
}

// Depth 1: degenerate cap — every tensor_load must be separated by other work.
TEST_F(DAGSchedulerPassTest, GlobalReadThrottle_Depth1_SeparatesEveryLoad) {
    // Self-loop on the entry block so it is in RPO (scheduled) AND detected as a
    // loop (the cross-BB credit carry is loop-only). buildLoopBB makes an
    // unreachable second block, so reuse the entry block here.
    BasicBlock* body = bb;
    body->addSuccessor(body);
    for (int i = 0; i < 4; i++)
        createMovableTensorLoad(body, /*s0=*/i * 12, /*s1=*/i * 12 + 4,
                                /*ldsToken=*/i + 1);
    for (int i = 0; i < 30; i++) createVAddInBlock(body, arch, 40 + i, 80 + i, 100 + i);

    runPassWithGlobalReadThrottle(/*depth=*/1, /*drainLatency=*/8);

    std::vector<std::string> seq = mnemonicSequence(*body);
    EXPECT_EQ(maxConsecutiveTensorLoads(seq), 1) << "depth=1: no two tensor_loads may be adjacent";
}

// All instructions are preserved regardless of throttle (count invariant).
TEST_F(DAGSchedulerPassTest, GlobalReadThrottle_PreservesInstructionCount) {
    // Self-loop on the entry block so it is in RPO (scheduled) AND detected as a
    // loop (the cross-BB credit carry is loop-only). buildLoopBB makes an
    // unreachable second block, so reuse the entry block here.
    BasicBlock* body = bb;
    body->addSuccessor(body);
    for (int i = 0; i < 4; i++)
        createMovableTensorLoad(body, /*s0=*/i * 12, /*s1=*/i * 12 + 4,
                                /*ldsToken=*/i + 1);
    for (int i = 0; i < 30; i++) createVAddInBlock(body, arch, 40 + i, 80 + i, 100 + i);

    int beforeCount = countStinkyInstructions(*body);
    runPassWithGlobalReadThrottle(/*depth=*/2, /*drainLatency=*/8);
    EXPECT_EQ(countStinkyInstructions(*body), beforeCount) << "throttle must not drop instructions";
}

// Throttle off (depth=0): feature is opt-in and does not perturb the default
// path.
TEST_F(DAGSchedulerPassTest, GlobalReadThrottle_Disabled_PreservesAll) {
    // Self-loop on the entry block so it is in RPO (scheduled) AND detected as a
    // loop (the cross-BB credit carry is loop-only). buildLoopBB makes an
    // unreachable second block, so reuse the entry block here.
    BasicBlock* body = bb;
    body->addSuccessor(body);
    for (int i = 0; i < 4; i++)
        createMovableTensorLoad(body, /*s0=*/i * 12, /*s1=*/i * 12 + 4,
                                /*ldsToken=*/i + 1);
    for (int i = 0; i < 30; i++) createVAddInBlock(body, arch, 40 + i, 80 + i, 100 + i);

    int beforeCount = countStinkyInstructions(*body);
    runPassWithGlobalReadThrottle(/*depth=*/0, /*drainLatency=*/0);
    EXPECT_EQ(countStinkyInstructions(*body), beforeCount);
}

// ---------------------------------------------------------------------------
// dsReadQueueDepth: the ds_load credit queue (analogous to the global-read credit pool).
// ---------------------------------------------------------------------------

// Regression (see image(2).png bug): with no WMMA to issue and a chain of
// ds_loads each consumed by a VALU (RAW), the scheduler must NOT interleave
// ds,ds,valu,ds,ds,valu — that pattern forces an s_wait_dscnt per pair and
// tanks the kernel. Loads have their own in-flight queue, so they should drain
// (up to queue depth) before the consumer VALUs run: the consumers RAW-depend
// on the loads and are hazard-deferred until the load latency clears. Assert
// the loads front-load ahead of every consumer VALU.
TEST_F(DAGSchedulerPassTest, DsCredits_NoWmma_LoadsDrainBeforeConsumerValu) {
    BasicBlock* body = bb;
    body->addSuccessor(body);
    // 6 ds_loads (movable via LDS token) on the same address register; each VALU
    // consumes the matching load's dest (RAW), mirroring the image's
    // ds_load_u8 -> v_lshl_or_b32 dependency chain. No WMMA in the region.
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/200, /*ldsToken=*/i + 1);
    for (int i = 0; i < 6; i++)
        createVAddInBlock(body, arch, /*dst=*/100 + i, /*src0=*/i * 4,
                          /*src1=*/i * 4 + 1);

    // Queue depth 6 so all loads can be in flight at once.
    runPassWithDsCredits(/*queueDepth=*/6);

    std::vector<std::string> seq = mnemonicSequence(*body);
    // Every ds_load must precede every v_add: find the last load and first valu.
    int lastLoad = -1, firstValu = -1;
    for (int i = 0; i < (int)seq.size(); i++) {
        if (seq[i] == "ds_load_b128") lastLoad = i;
        if (seq[i] == "v_add_f32" && firstValu < 0) firstValu = i;
    }
    ASSERT_GE(lastLoad, 0);
    ASSERT_GE(firstValu, 0);
    EXPECT_LT(lastLoad, firstValu) << "no-WMMA: all ds_loads must drain before "
                                      "consumer VALUs (no ds,valu,ds interleave)";
}

// Type-A WAR via elapse-time ordering (replaces the old
// dsAddrReadLatencyCounters): a VALU that overwrites the ds_load's address reg
// must be deferred behind other independent VALUs, because that reg was just
// touched (small elapse) — even though the overwrite is EARLIEST in program
// order (smallest DAG id, which plain pop()-by-id would pick first). This
// proves the read->write gap comes from elapse ordering, not a hard counter.
TEST_F(DAGSchedulerPassTest, WarOverwriteOfDsAddrDeferredByElapse) {
    BasicBlock* body = bb;
    body->addSuccessor(body);
    // ds_load reads address v200 (single ds_load so no load-drain effects
    // dominate).
    createMovableDsLoad(/*destReg=*/8, /*addrReg=*/200, /*ldsToken=*/1);
    // Overwrite of v200 — created FIRST after the load, so it has the smallest
    // DAG id among the VALUs. Independent VALUs (disjoint regs) created after it.
    StinkyInstruction* overwrite = createVAddInBlock(body, arch, /*dst=*/200, /*src0=*/101,
                                                     /*src1=*/102);
    for (int i = 0; i < 3; i++)
        createVAddInBlock(body, arch, /*dst=*/50 + i, /*src0=*/60 + i,
                          /*src1=*/70 + i);

    runPassWithUnrollGemm();

    // Find the scheduled position of the overwrite vs. the independent VALUs.
    int overwritePos = -1, firstIndependentPos = -1, idx = 0;
    for (const IRBase& ir : *body) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        if (inst == overwrite)
            overwritePos = idx;
        else if (inst->getUnifiedOpcode() == GFX::v_add_f32 && firstIndependentPos < 0)
            firstIndependentPos = idx;
        idx++;
    }
    ASSERT_GE(overwritePos, 0);
    ASSERT_GE(firstIndependentPos, 0);
    EXPECT_GT(overwritePos, firstIndependentPos)
        << "WAR overwrite of the ds_load address must be deferred behind "
           "independent VALUs "
           "by elapse-time ordering, despite having the smallest DAG id";
}

// MSB bank affinity: among equal-priority free VALU candidates, the same-bank
// one wins even with a larger DAG id, so no s_set_vgpr_msb switch is inserted.
// (Keys off VALU; a pure SALU has no VGPR MSB opinion.)
TEST_F(DAGSchedulerPassTest, MsbAffinity_SameBankPreferredAmongEqualPriority) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    // Anchor establishes word 0 on the MSB tracker; then a bank-1 op (smaller id)
    // and a bank-0 op (larger id). Plain id-order picks bank-1 next; affinity
    // pulls bank-0 ahead.
    createVAddInBlock(body, arch, /*dst=*/10, /*src0=*/11, /*src1=*/12);
    StinkyInstruction* bank1 = createVAddInBlock(body, arch, /*dst=*/260, /*src0=*/261,
                                                 /*src1=*/262);
    StinkyInstruction* bank0 = createVAddInBlock(body, arch, /*dst=*/20, /*src0=*/21,
                                                 /*src1=*/22);

    runPass();

    int bank0Pos = -1, bank1Pos = -1, idx = 0;
    for (const IRBase& ir : *body) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        if (inst == bank0) bank0Pos = idx;
        if (inst == bank1) bank1Pos = idx;
        idx++;
    }
    ASSERT_GE(bank0Pos, 0);
    ASSERT_GE(bank1Pos, 0);
    EXPECT_LT(bank0Pos, bank1Pos)
        << "same-bank VALU (served by the word in force) must be scheduled before the "
           "different-bank "
           "VALU despite its larger DAG id, so no s_set_vgpr_msb switch is "
           "inserted between them";
}

// With unused slots don't-care, the affinity follows the pass: a candidate is
// preferred when the word in force agrees on the slots it uses, whatever it
// holds in the others.
TEST_F(DAGSchedulerPassTest, MsbAffinity_UnusedSlotsDontCarePrefersACandidateTheWordServes) {
    // The anchor reads src2 from bank 1, so the word in force is src2 = 1. The
    // all-bank-0 add (larger id) needs 0 in src0, src1 and dst, which that word
    // holds; its exact word, 0 everywhere, does not match. The other add (smaller
    // id) writes bank 1, which no word in force serves, and the anchor read dst.
    const auto order = [&](bool unusedSlotsDontCare) {
        SetUp();
        BasicBlock* body = bb;
        body->addSuccessor(body);
        AsmIRBuilder builder(*body, arch);
        StinkyInstruction* anchor = builder.create(getMCIDByUOp(GFX::v_fma_f32, arch));
        anchor->addDestReg(StinkyRegister("v", 10, 1));
        anchor->addSrcReg(StinkyRegister("v", 11, 1));
        anchor->addSrcReg(StinkyRegister("v", 12, 1));
        anchor->addSrcReg(StinkyRegister("v", 300, 1));
        StinkyInstruction* other = createVAddInBlock(body, arch, /*dst=*/260, /*src0=*/21,
                                                     /*src1=*/22);
        StinkyInstruction* served = createVAddInBlock(body, arch, /*dst=*/20, /*src0=*/23,
                                                      /*src1=*/24);

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        AsmCapsConfig caps;
        caps.vgprMsbMode = VgprMsbMode::Msb16;
        caps.vgprMsbUnusedSlotsDontCare = unusedSlotsDontCare;
        ctx.setAsmCapsConfig(caps);
        pass->run(*func, ctx, am);

        int servedPos = -1, otherPos = -1, idx = 0;
        for (const IRBase& ir : *body) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* inst = cast<StinkyInstruction>(&ir);
            if (inst == served) servedPos = idx;
            if (inst == other) otherPos = idx;
            idx++;
        }
        return std::make_pair(servedPos, otherPos);
    };

    const auto [exactServed, exactOther] = order(/*unusedSlotsDontCare=*/false);
    ASSERT_GE(exactServed, 0);
    ASSERT_GE(exactOther, 0);
    EXPECT_LT(exactOther, exactServed) << "under the exact rule neither is served, so id order";

    const auto [dontCareServed, dontCareOther] = order(/*unusedSlotsDontCare=*/true);
    ASSERT_GE(dontCareServed, 0);
    ASSERT_GE(dontCareOther, 0);
    EXPECT_LT(dontCareServed, dontCareOther)
        << "the add whose used slots the word in force holds goes first";
}

// A candidate the word in force does not serve still needs no new setter when
// the last one can take its banks, and the affinity prefers it for that.
TEST_F(DAGSchedulerPassTest, MsbAffinity_UnusedSlotsDontCarePrefersACandidateTheSetterCanTake) {
    // The anchor takes src2 from an SGPR, so its setter holds 0 in src0, src1
    // and dst, and nothing has read src2. The later fma needs src2 in bank 1,
    // which that setter can take. The earlier one writes bank 1, and the anchor
    // read dst, so it needs a setter of its own. All three are fmas, so only the
    // bank tiebreak tells them apart.
    const auto order = [&](bool unusedSlotsDontCare) {
        SetUp();
        BasicBlock* body = bb;
        body->addSuccessor(body);
        AsmIRBuilder builder(*body, arch);
        const auto fma = [&](int dst, int src0, int src1, const StinkyRegister& src2) {
            StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::v_fma_f32, arch));
            inst->addDestReg(StinkyRegister("v", dst, 1));
            inst->addSrcReg(StinkyRegister("v", src0, 1));
            inst->addSrcReg(StinkyRegister("v", src1, 1));
            inst->addSrcReg(src2);
            return inst;
        };
        fma(/*dst=*/10, /*src0=*/11, /*src1=*/12, StinkyRegister("s", 5, 1));
        StinkyInstruction* other =
            fma(/*dst=*/260, /*src0=*/23, /*src1=*/24, StinkyRegister("v", 25, 1));
        StinkyInstruction* rewritable =
            fma(/*dst=*/20, /*src0=*/21, /*src1=*/22, StinkyRegister("v", 300, 1));

        PassContext ctx;
        ctx.setGemmTileConfig(config);
        AsmCapsConfig caps;
        caps.vgprMsbMode = VgprMsbMode::Msb16;
        caps.vgprMsbUnusedSlotsDontCare = unusedSlotsDontCare;
        ctx.setAsmCapsConfig(caps);
        pass->run(*func, ctx, am);

        int rewritablePos = -1, otherPos = -1, idx = 0;
        for (const IRBase& ir : *body) {
            if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
            const auto* inst = cast<StinkyInstruction>(&ir);
            if (inst == rewritable) rewritablePos = idx;
            if (inst == other) otherPos = idx;
            idx++;
        }
        return std::make_pair(rewritablePos, otherPos);
    };

    const auto [exactRewritable, exactOther] = order(/*unusedSlotsDontCare=*/false);
    ASSERT_GE(exactRewritable, 0);
    ASSERT_GE(exactOther, 0);
    EXPECT_LT(exactOther, exactRewritable) << "under the exact rule neither is served, so id order";

    const auto [dontCareRewritable, dontCareOther] = order(/*unusedSlotsDontCare=*/true);
    ASSERT_GE(dontCareRewritable, 0);
    ASSERT_GE(dontCareOther, 0);
    EXPECT_LT(dontCareRewritable, dontCareOther)
        << "the fma whose banks the anchor's setter can take goes first";
}

// --- Cluster-barrier SCC rule (see applyClusterBarrierSccRule) ---
//
// InsertClusterBarrierPass later plants an SCC-clobbering handshake at or
// before the workgroup barrier that guards a tensor_load. The SCC def consumed
// by the region terminator (here: the loop-close compare feeding
// s_cbranch_scc0) must therefore stay below the last workgroup barrier, where
// no handshake anchor can reach it.

// Each case builds the same shape: WMMA/ds fill, a workgroup barrier guarding a
// tensor_load, then the loop-close compare + branch. The compare reads an SGPR
// nothing in the region writes, so it is ready from the first pick and would
// otherwise drift far above the barrier.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_PinsLiveOutSccDefBelowLastBarrier) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);
    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/220, /*src0Start=*/228);

    auto [barrierSignal, barrierWait] = createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    (void)barrierSignal;
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    createSCbranchReadingScc(body);

    const int beforeCount = countStinkyInstructions(*body);
    runPassWithClusterBarrier(/*clusterBarrier=*/true);
    ASSERT_EQ(countStinkyInstructions(*body), beforeCount)
        << "the SCC rule must not drop instructions";

    const int barrierPos = lastBarrierWaitPosition(*body);
    const int sccDefPos = positionOf(*body, sccDef);
    ASSERT_GE(barrierPos, 0);
    ASSERT_GE(sccDefPos, 0);
    EXPECT_GT(sccDefPos, barrierPos)
        << "the live-out SCC def must be scheduled after the last workgroup "
           "barrier, so the "
           "cluster-barrier handshake cannot clobber SCC inside its live range";
}

// The pin above says how early the live-out compare may go, not how late, and
// on its own it puts the compare right behind the barrier: it is a one-cycle
// SALU the barrier frees, so the queue takes it at once. That is the whole
// schedule away from the branch whenever the barrier has work behind it, which
// is the ordinary shape of an unrolled body -- the barrier opens the next
// buffer and the loads and WMMA that read it follow.
//
// So the region below hangs a tail off the barrier: loads carrying the
// barrier's LDS token, and a WMMA per load reading what it brought in. None of
// it can be scheduled until the barrier issues, and all of it costs far more
// than the lead the rule allows.
//
// The lead these two are written against is applyClusterBarrierSccRule's
// kLiveOutSccDefLeadCycles.
constexpr int kSccDefLeadCycles = 50;

IF_RULE3_CROSS_LOOP(TEST_F(DAGSchedulerPassTest,
                           ClusterBarrierSccRule_LiveOutSccDefLandsNearItsBranch) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);

    for (int i = 0; i < 12; i++) {
        createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/320 + i,
                            /*ldsToken=*/1);
        createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/500 + i * 8,
                                       /*src0Start=*/100 + i * 8);
    }

    StinkyInstruction* branch = createSCbranchReadingScc(body);

    const int beforeCount = countStinkyInstructions(*body);
    runPassWithClusterBarrier(/*clusterBarrier=*/true);
    ASSERT_EQ(countStinkyInstructions(*body), beforeCount)
        << "the SCC rule must not drop instructions";

    const int barrierPos = lastBarrierWaitPosition(*body);
    const int sccDefPos = positionOf(*body, sccDef);
    ASSERT_GE(barrierPos, 0);
    ASSERT_GE(sccDefPos, 0);
    EXPECT_GT(sccDefPos, barrierPos)
        << "the live-out def must still be scheduled below the last workgroup "
           "barrier:"
        << scheduleOrder(*body);

    const int lead = cyclesBetween(*body, sccDef, branch);
    ASSERT_GE(lead, 0) << "the compare must be scheduled before the branch that reads it";
    EXPECT_LE(lead, kSccDefLeadCycles)
        << "the compare must also wait for the branch to come within " << kSccDefLeadCycles
        << " cycles instead of issuing the moment the barrier frees it:" << scheduleOrder(*body);
})

// With cluster barrier on and kRule3CrossLoop false, only the barrier pin
// applies.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_CrossLoopOffLeavesSccDefFarFromItsBranch) {
    if (cluster_barrier::kRule3CrossLoop) GTEST_SKIP() << "requires kRule3CrossLoop == false";

    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);

    for (int i = 0; i < 12; i++) {
        createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/320 + i,
                            /*ldsToken=*/1);
        createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/500 + i * 8,
                                       /*src0Start=*/100 + i * 8);
    }

    StinkyInstruction* branch = createSCbranchReadingScc(body);

    runPassWithClusterBarrier(/*clusterBarrier=*/true);

    const int lead = cyclesBetween(*body, sccDef, branch);
    ASSERT_GE(lead, 0);
    EXPECT_GT(lead, kSccDefLeadCycles)
        << "kRule3CrossLoop off keeps only the barrier pin:" << scheduleOrder(*body);
}

// The same region with the rule off, which is also what the pin alone used to
// give: the compare goes as early as it can and its value then spans the
// barrier's whole tail. That is the distance the ceiling above closes.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_DisabledLeavesSccDefFarFromItsBranch) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);

    for (int i = 0; i < 12; i++) {
        createMovableDsLoad(/*destReg=*/100 + i * 8, /*addrReg=*/320 + i,
                            /*ldsToken=*/1);
        createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/500 + i * 8,
                                       /*src0Start=*/100 + i * 8);
    }

    StinkyInstruction* branch = createSCbranchReadingScc(body);

    runPassWithClusterBarrier(/*clusterBarrier=*/false);

    const int lead = cyclesBetween(*body, sccDef, branch);
    ASSERT_GE(lead, 0);
    EXPECT_GT(lead, kSccDefLeadCycles)
        << "with the rule off nothing keeps the compare near its branch:" << scheduleOrder(*body);
}

// A live-out def written between two barriers. Following the barrier above it
// is not enough: its reader is the region terminator, so the range runs to the
// end of the region and the barrier below would fall inside it. The def has to
// be pushed under that one as well, which is an edge pointing back up the
// program order.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_PushesLiveOutSccDefBelowTheBarrierAfterIt) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/2);
    createSCbranchReadingScc(body);

    const int beforeCount = countStinkyInstructions(*body);
    runPassWithClusterBarrier(/*clusterBarrier=*/true);
    ASSERT_EQ(countStinkyInstructions(*body), beforeCount)
        << "the SCC rule must not drop instructions";

    const int lastWaitPos = lastBarrierWaitPosition(*body);
    const int sccDefPos = positionOf(*body, sccDef);
    ASSERT_GE(lastWaitPos, 0);
    ASSERT_GE(sccDefPos, 0);
    EXPECT_GT(sccDefPos, lastWaitPos)
        << "the live-out def must end up below every barrier in the region:"
        << scheduleOrder(*body);
}

// Same IR with the rule off: the compare is free to drift above the barrier.
// This is what makes the assertion above meaningful — it isolates the rule as
// the cause.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_DisabledLeavesSccDefFree) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);
    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/220, /*src0Start=*/228);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    createSCbranchReadingScc(body);

    runPassWithClusterBarrier(/*clusterBarrier=*/false);

    const int barrierPos = lastBarrierWaitPosition(*body);
    const int sccDefPos = positionOf(*body, sccDef);
    ASSERT_GE(barrierPos, 0);
    ASSERT_GE(sccDefPos, 0);
    EXPECT_LT(sccDefPos, barrierPos)
        << "without the rule the compare is an unconstrained SALU and drifts "
           "above the barrier";
}

// A def-use chain (one write, two ordinary SALU readers) ahead of a barrier
// that guards a tensor_load: the barrier may not be scheduled into it, so
// neither reader can be left between the signal and the wait nor pushed past
// the wait.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_GuardingBarrierNeverSplitsChain) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    StinkyInstruction* reader1 = createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);
    StinkyInstruction* reader2 = createSCselectReadingScc(body, /*destSgpr=*/93, /*srcSgpr=*/94);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    const int beforeCount = countStinkyInstructions(*body);
    // The 6 ds_loads above are setup, not subject: they give the scheduler
    // enough movable work to displace the SCC chain. Rule (4) now caps ds_load
    // issue across the whole region, which no longer lets that burst through,
    // so lift the ceiling here. Its interaction with the SCC rule is not what
    // these tests are about, and the matching control uses the same override.
    runPassWithClusterBarrier(/*clusterBarrier=*/true);
    ASSERT_EQ(countStinkyInstructions(*body), beforeCount);

    EXPECT_FALSE(barrierSplitsChain(*body, {sccDef, reader1, reader2}))
        << "the handshake anchors on the barrier, so it may not land inside the "
           "chain";
}

// Negative control for the test above: with the rule off the scheduler hoists
// the barrier signal into the middle of the chain, leaving the def above the
// signal and both readers below it. That ordering is what
// InsertClusterBarrierPass would later corrupt, since its handshake clobbers
// SCC at the barrier.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_DisabledLetsBarrierSplitChain) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    StinkyInstruction* reader1 = createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);
    StinkyInstruction* reader2 = createSCselectReadingScc(body, /*destSgpr=*/93, /*srcSgpr=*/94);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    // The 6 ds_loads above are setup, not subject: they give the scheduler
    // enough movable work to displace the SCC chain. Rule (4) now caps ds_load
    // issue across the whole region, which no longer lets that burst through,
    // so lift the ceiling here. Its interaction with the SCC rule is not what
    // these tests are about, and the matching control uses the same override.
    runPassWithClusterBarrier(/*clusterBarrier=*/false);

    const int signalPos = firstBarrierSignalPosition(*body);
    const int waitPos = lastBarrierWaitPosition(*body);
    ASSERT_GE(signalPos, 0);
    ASSERT_GE(waitPos, 0);
    EXPECT_LT(signalPos, waitPos);
    EXPECT_LT(positionOf(*body, sccDef), signalPos);
    EXPECT_GT(positionOf(*body, reader1), signalPos);
    EXPECT_GT(positionOf(*body, reader2), signalPos);
    EXPECT_TRUE(barrierSplitsChain(*body, {sccDef, reader1, reader2}))
        << "nothing keeps the chain together once the rule is disabled";
}

// The same chain starting behind the guarding barrier. The rule must not pin it
// there: the chain is still free to be hoisted, as long as it is hoisted whole.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_ChainBehindBarrierStaysWhole) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    StinkyInstruction* reader1 = createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);
    StinkyInstruction* reader2 = createSCselectReadingScc(body, /*destSgpr=*/93, /*srcSgpr=*/94);

    // The 6 ds_loads above are setup, not subject: they give the scheduler
    // enough movable work to displace the SCC chain. Rule (4) now caps ds_load
    // issue across the whole region, which no longer lets that burst through,
    // so lift the ceiling here. Its interaction with the SCC rule is not what
    // these tests are about, and the matching control uses the same override.
    runPassWithClusterBarrier(/*clusterBarrier=*/true);

    EXPECT_FALSE(barrierSplitsChain(*body, {sccDef, reader1, reader2}))
        << "hoisting the chain above the barrier is allowed, but only as a whole";
}

// A chain that starts entirely behind the guarding barrier, with the
// tensor_load trailing it. Both cases below build this program order:
//
//     s_barrier_signal -1 / s_barrier_wait -1 / s_cmp_eq_u32 / s_cselect_b32 /
//     tensor_load
//
// The compare reads an SGPR nothing in the region writes, so it is ready from
// the first pick and wants to hoist above the barrier; its reader cannot follow
// until the compare has issued. That is what pulls the chain apart when nothing
// holds it together.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_DisabledSplitsChainBehindBarrier) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    StinkyInstruction* sccReader = createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);
    StinkyInstruction* tensorLoad = createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48,
                                                            /*ldsToken=*/1);

    // The 6 ds_loads above are setup, not subject: they give the scheduler
    // enough movable work to displace the SCC chain. Rule (4) now caps ds_load
    // issue across the whole region, which no longer lets that burst through,
    // so lift the ceiling here. Its interaction with the SCC rule is not what
    // these tests are about, and the matching control uses the same override.
    runPassWithClusterBarrier(/*clusterBarrier=*/false);

    const std::string order = scheduleOrder(*body);
    // The compare hoists above the barrier and leaves its reader behind, so the
    // barrier is scheduled straight through the chain's live range.
    EXPECT_LT(positionOf(*body, sccDef), firstBarrierSignalPosition(*body)) << order;
    EXPECT_LT(firstBarrierSignalPosition(*body), positionOf(*body, sccReader)) << order;
    EXPECT_LT(positionOf(*body, sccReader), lastBarrierWaitPosition(*body)) << order;
    EXPECT_LT(lastBarrierWaitPosition(*body), positionOf(*body, tensorLoad)) << order;
    EXPECT_TRUE(barrierSplitsChain(*body, {sccDef, sccReader}))
        << "nothing keeps the chain together once the rule is disabled:" << order;
}

// Same IR with the rule on. The chain is still free to hoist above the barrier
// -- the rule does not pin it behind -- but it may only do so as a whole.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_ChainBehindBarrierHoistsWhole) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    StinkyInstruction* sccReader = createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);
    StinkyInstruction* tensorLoad = createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48,
                                                            /*ldsToken=*/1);

    const int beforeCount = countStinkyInstructions(*body);
    // The 6 ds_loads above are setup, not subject: they give the scheduler
    // enough movable work to displace the SCC chain. Rule (4) now caps ds_load
    // issue across the whole region, which no longer lets that burst through,
    // so lift the ceiling here. Its interaction with the SCC rule is not what
    // these tests are about, and the matching control uses the same override.
    runPassWithClusterBarrier(/*clusterBarrier=*/true);
    ASSERT_EQ(countStinkyInstructions(*body), beforeCount);

    const std::string order = scheduleOrder(*body);
    EXPECT_FALSE(barrierSplitsChain(*body, {sccDef, sccReader}))
        << "no guarding barrier may land between the SCC def and its reader:" << order;
    EXPECT_LT(lastBarrierWaitPosition(*body), positionOf(*body, tensorLoad))
        << "the barrier must still guard the tensor_load:" << order;
}

// Same chain, same barrier, but nothing behind the barrier to guard. The
// handshake anchor is picked by a cycle-lead climb and can come to rest on any
// workgroup barrier, so having nothing to guard buys this one no exemption: the
// chain must still be kept whole.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_BarrierWithNothingToGuardKeepsChainWhole) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    StinkyInstruction* reader1 = createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);
    StinkyInstruction* reader2 = createSCselectReadingScc(body, /*destSgpr=*/93, /*srcSgpr=*/94);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);

    const int beforeCount = countStinkyInstructions(*body);
    runPassWithClusterBarrier(/*clusterBarrier=*/true);
    ASSERT_EQ(countStinkyInstructions(*body), beforeCount);

    EXPECT_FALSE(barrierSplitsChain(*body, {sccDef, reader1, reader2}))
        << "a barrier with nothing to guard is still a place the handshake may "
           "land:"
        << scheduleOrder(*body);
}

// The loop counter decrement writes SCC as a carry-out that the compare right
// after it immediately kills, so its SCC is dead and the rule must leave it
// alone. Its *SGPR* result is read across the back edge, which must not be
// mistaken for a live SCC value
// -- doing so pins the decrement behind the barrier and blocks a hoist the
// scheduler would otherwise make.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_DeadSccCarryOutStaysFree) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

    StinkyInstruction* decrement = createSSubWritingSgprAndScc(body, /*sgpr=*/90);
    createSCmpWritingScc(body, /*srcSgpr=*/90);
    createSCbranchReadingScc(body);
    // Past the branch, so in a later region: this is the cross-back-edge SGPR
    // read that makes the decrement look live-out unless the check is narrowed to
    // SCC readers.
    {
        AsmIRBuilder builder(*body, arch);
        StinkyInstruction* carry = builder.create(getMCIDByUOp(GFX::s_mov_b32, arch));
        carry->addDestReg(StinkyRegister("s", 95, 1));
        carry->addSrcReg(StinkyRegister("s", 90, 1));
    }

    runPassWithClusterBarrier(/*clusterBarrier=*/true);

    const int signalPos = firstBarrierSignalPosition(*body);
    ASSERT_GE(signalPos, 0);
    EXPECT_LT(positionOf(*body, decrement), signalPos)
        << "the decrement's SCC is dead, so nothing stops it from being hoisted";
}

// Pinning chain 1 after the wait carries chain 2 past the barrier with it: chain 2's def is
// the next SCC writer, so the SCC anti-dependency on chain 1's reader keeps it below. Both
// chains end up whole and below the barrier.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_PinCarriesTheNextChainPastTheBarrier) {
    BasicBlock* body = bb;
    body->addSuccessor(body);
    const TwoSccChains ir = buildPinPropagatingSccChains(body);
    const int before = countStinkyInstructions(*body);

    runPassWithClusterBarrier(/*clusterBarrier=*/true);

    ASSERT_EQ(countStinkyInstructions(*body), before);
    const int waitPos = lastBarrierWaitPosition(*body);
    ASSERT_GE(waitPos, 0);
    EXPECT_GT(positionOf(*body, ir.pinnedDef), waitPos)
        << "chain 1's reader reaches the barrier through the tensor_load's operand, so the rule "
           "pins its def after the wait rather than locking the chain"
        << scheduleOrder(*body);
    EXPECT_GT(positionOf(*body, ir.secondDef), waitPos) << scheduleOrder(*body);
    EXPECT_FALSE(barrierSplitsChain(*body, {ir.pinnedDef, ir.pinnedReader}))
        << scheduleOrder(*body);
    EXPECT_FALSE(barrierSplitsChain(*body, {ir.secondDef, ir.secondReader}))
        << scheduleOrder(*body);
}

// Control for the test above, and the reason the pin is what holds chain 1 together: with the
// rule off the def is free to hoist, while its reader stays below the barrier either way --
// the reader overwrites the tensor_load's operand, so it cannot precede that load. The barrier
// then lands inside the chain.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_DisabledLetsBarrierSplitTheFirstChain) {
    BasicBlock* body = bb;
    body->addSuccessor(body);
    const TwoSccChains ir = buildPinPropagatingSccChains(body);

    runPassWithClusterBarrier(/*clusterBarrier=*/false);

    const int signalPos = firstBarrierSignalPosition(*body);
    ASSERT_GE(signalPos, 0);
    EXPECT_LT(positionOf(*body, ir.pinnedDef), signalPos) << scheduleOrder(*body);
    EXPECT_TRUE(barrierSplitsChain(*body, {ir.pinnedDef, ir.pinnedReader}))
        << "without the rule nothing keeps the handshake out of the chain" << scheduleOrder(*body);
}

// The same pin with no tensor_load in the region: the live-out def belongs
// below the barrier either way, since what it has to stay clear of is the
// handshake, not the load.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_PinsLiveOutSccDefBelowBarePlainBarrier) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);
    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/220, /*src0Start=*/228);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    createSCbranchReadingScc(body);

    runPassWithClusterBarrier(/*clusterBarrier=*/true);

    const int barrierPos = lastBarrierWaitPosition(*body);
    const int sccDefPos = positionOf(*body, sccDef);
    ASSERT_GE(barrierPos, 0);
    ASSERT_GE(sccDefPos, 0);
    EXPECT_GT(sccDefPos, barrierPos) << "the handshake can land on any workgroup "
                                        "barrier, so the live-out def has to "
                                        "follow this one too";
}

// An SCC chain that is born and dies inside the region, sitting ahead of the
// barrier that guards a tensor_load. Without protection the scheduler drops the
// barrier's signal between the def and its reader, which is where
// InsertClusterBarrierPass anchors its SCC-clobbering handshake.
TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_InRegionChainSurvivesGuardingBarrier) {
    BasicBlock* body = bb;
    body->addSuccessor(body);

    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 6; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i,
                            /*ldsToken=*/i + 10);

    StinkyInstruction* sccDef = createSCmpWritingScc(body, /*srcSgpr=*/90);
    StinkyInstruction* sccReader = createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);

    createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
    StinkyInstruction* tensorLoad = createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48,
                                                            /*ldsToken=*/1);

    const int beforeCount = countStinkyInstructions(*body);
    runPassWithClusterBarrier(/*clusterBarrier=*/true);
    ASSERT_EQ(countStinkyInstructions(*body), beforeCount);

    EXPECT_FALSE(barrierSplitsChain(*body, {sccDef, sccReader}))
        << "no guarding barrier may land between the SCC def and its reader:"
        << scheduleOrder(*body);
    EXPECT_LT(lastBarrierWaitPosition(*body), positionOf(*body, tensorLoad))
        << "the barrier must still guard the tensor_load:" << scheduleOrder(*body);
}

TEST_F(DAGSchedulerPassTest, ClusterBarrierSccRule_LiveInSccReaderWithoutDefAborts) {
    EXPECT_DEATH(
        {
            BasicBlock* body = bb;

            // Keep region in "normal schedulable" shape.
            createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200,
                                           /*src0Start=*/204);
            createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/10);

            // SCC live-in reader: no SCC writer in this region before this point.
            createSCselectReadingScc(body, /*destSgpr=*/91, /*srcSgpr=*/92);

            // Barrier comes after the SCC reader.
            createMovableWorkgroupBarrier(body, /*ldsToken=*/1);
            createMovableTensorLoad(body, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);

            runPassWithClusterBarrier(/*clusterBarrier=*/true);
        },
        "region has SCC reader\\(s\\) but no SCC writer");
}

// All instructions are preserved whatever the ds credit depth (count invariant).
TEST_F(DAGSchedulerPassTest, DsCredits_PreserveInstructionCount) {
    BasicBlock* body = bb;
    body->addSuccessor(body);
    createWmmaF32_16x16x16_bf16_in(body, /*destStart=*/200, /*src0Start=*/204);
    for (int i = 0; i < 4; i++)
        createMovableDsLoad(/*destReg=*/i * 4, /*addrReg=*/300 + i * 4,
                            /*ldsToken=*/i + 1);
    for (int i = 0; i < 30; i++) createVAddInBlock(body, arch, 40 + i, 80 + i, 100 + i);

    int beforeCount = countStinkyInstructions(*body);
    runPassWithDsCredits(/*queueDepth=*/2);
    EXPECT_EQ(countStinkyInstructions(*body), beforeCount) << "credits must not drop instructions";
}

// WMMA issue queue. Registers stay below v256 (one VGPR MSB bank).
namespace {
// "W" for a WMMA, "d" for a ds_load, "." for anything else.
std::string wdShape(const std::vector<std::string>& seq) {
    std::string s;
    for (const std::string& m : seq) {
        s += m.find("wmma") != std::string::npos ? 'W' : m.find("ds_load") == 0 ? 'd' : '.';
    }
    return s;
}
}  // namespace

// The queue model needs a cover other than 0. With cover 0 the schedule is the original
// single-window one: while ds_loads are ready each WMMA window is filled, so the first two WMMAs
// are not adjacent.
TEST_F(DAGSchedulerPassTest, WmmaQueue_OffIsTheOriginalSchedule) {
    for (int i = 0; i < 6; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
    for (int i = 0; i < 6; i++) createWmmaF32_16x16x16_bf16(8 * i, 100 + 8 * i);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 0;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    const std::string shape = wdShape(mnemonicSequence(*bb));
    EXPECT_NE(shape.substr(0, 2), "WW") << shape;
}

// A long queue run (more than 64 cycles of pipe window) keeps every instruction and
// issues all WMMAs: exercises the window compaction.
TEST_F(DAGSchedulerPassTest, WmmaQueue_LongRunKeepsEveryInstruction) {
    for (int i = 0; i < 24; i++) createWmmaF32_16x16x16_bf16(8 * (i % 12), 100 + 8 * i);
    for (int i = 0; i < 12; i++) createMovableDsLoad(400 + i * 4, 80, i + 1);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    const std::string shape = wdShape(mnemonicSequence(*bb));
    EXPECT_EQ(std::count(shape.begin(), shape.end(), 'W'), 24) << shape;
    EXPECT_EQ(std::count(shape.begin(), shape.end(), 'd'), 12) << shape;
}

// An automatic refill line (cover < 0) is one WMMA short of a full queue: the same schedule as
// asking for (depth - 1) x the next WMMA's latency by hand. The WMMAs are not scale pairs, so
// their instruction metadata supplies the regular queue depth.
TEST_F(DAGSchedulerPassTest, WmmaQueue_AutomaticCoverIsOneWmmaShortOfFull) {
    std::string shapes[2];
    for (int v = 0; v < 2; ++v) {
        SetUp();
        for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
        int latency = 0;
        int depth = 0;
        for (int i = 0; i < 8; i++) {
            StinkyInstruction* wmma = createWmmaF32_16x16x16_bf16(8 * i, 100 + 8 * i);
            latency = wmma->latencyCycles;
            depth = wmma->getHwInstDesc()->wmmaQueueDepth;
        }
        ASSERT_GT(depth, 0);
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsSpread = false;
        pfc.dagFeatures.dsReadQueueDepth = 2;
        pfc.dagFeatures.wmmaQueueCoverCycles = v == 0 ? -1 : (depth - 1) * latency;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        shapes[v] = wdShape(mnemonicSequence(*bb));
    }
    EXPECT_EQ(shapes[0], shapes[1]);
}

// Depth 4, cover 16: ds_loads go while at least 16 cycles of WMMA work are queued, and the
// next WMMA goes first once less is, so the queue never runs dry.
TEST_F(DAGSchedulerPassTest, WmmaQueue_KeepsTheQueueFed) {
    for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
    for (int i = 0; i < 8; i++) createWmmaF32_16x16x16_bf16(8 * i, 100 + 8 * i);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsSpread = false;      // queue / refill mechanics, not the spread
    pfc.dagFeatures.dsReadQueueDepth = 2;  // a credit wait for the refill to hide
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    EXPECT_EQ(wdShape(mnemonicSequence(*bb)), "WddWWWWWWWdddddd");
}

// A ready ds_load that carries no wait does not wait for the queue to refill: the first WMMA
// opens the window and the ds_loads follow it at once (free credits), where a refill-first rule
// would issue WMMAs until the queued cover is met.
TEST_F(DAGSchedulerPassTest, WmmaRefill_ReadyDsLoadWithoutAWaitIssuesBeforeTheQueueFills) {
    for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
    for (int i = 0; i < 8; i++) createWmmaF32_16x16x16_bf16(8 * i, 100 + 8 * i);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsSpread = false;  // queue / refill mechanics, not the spread
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    const std::string shape = wdShape(mnemonicSequence(*bb));
    EXPECT_EQ(shape.substr(0, 2), "Wd") << shape;
    EXPECT_EQ(shape, "WdddddddWdWWWWWW");
}

// The loop header's first WMMA region starts with an empty queue: the WMMAs go ahead of the
// ready ds_loads until the queue depth (8, not scale pairs) are outstanding. The first WMMA has
// ended as the 9th issues, so 9 go first.
TEST_F(DAGSchedulerPassTest, WmmaFillAfterReset_LoopHeaderFillsTheQueueFirst) {
    bb->addSuccessor(bb);
    for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
    for (int i = 0; i < 17; i++)
        createWmmaF32_16x16x16_bf16(/*destStart=*/8 * i,
                                    /*src0Start=*/1000 + 8 * i);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.queueFillSafetyMarginCycles = 32;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    const std::string shape = wdShape(mnemonicSequence(*bb));
    EXPECT_EQ(shape.substr(0, 10), "WWWWWWWWWd") << shape;
}

// A ds_load needed by an early WMMA leaves too little distance after the predicted queue-fill
// burst. Method 1 disables this reset's fill, so the ready ds_load issues after one WMMA.
TEST_F(DAGSchedulerPassTest, WmmaFillAfterReset_CloseDsConsumerUsesBaselineOrdering) {
    bb->addSuccessor(bb);
    createMovableDsLoad(/*destReg=*/200, /*addrReg=*/80, /*ldsToken=*/1);
    for (int i = 0; i < 12; ++i) {
        const int src = i == 4 ? 200 : 1000 + 16 * i;
        createWmmaF32_16x16x16_bf16(/*destStart=*/3000 + 16 * i, src);
    }
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.queueFillSafetyMarginCycles = 32;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    const std::string shape = wdShape(mnemonicSequence(*bb));
    EXPECT_EQ(shape, "WdWWWWWWWWWWW");
}

// A close consumer rejects the loop-header fill. The barrier reset reuses that loop policy even
// though its own DS is unrelated, so both segments retain baseline ordering. Explicit register
// edges keep the two WMMA groups on their barrier sides.
TEST_F(DAGSchedulerPassTest, WmmaFillAfterReset_BarrierResetReusesLoopHeadDecision) {
    bb->addSuccessor(bb);
    StinkyInstruction* firstDs =
        createMovableDsLoad(/*destReg=*/200, /*addrReg=*/80, /*ldsToken=*/1);
    std::vector<StinkyInstruction*> firstWmmas;
    for (int i = 0; i < 12; ++i) {
        const int src = i == 4 ? 200 : 1000 + 16 * i;
        firstWmmas.push_back(createWmmaF32_16x16x16_bf16(/*destStart=*/3000 + 16 * i, src));
    }

    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    for (int i = 0; i < 12; ++i)
        signal->addSrcReg(StinkyRegister("v", /*index=*/3000 + 16 * i, /*size=*/8));
    wait->addDestReg(StinkyRegister("s", /*index=*/300, /*size=*/1));

    StinkyInstruction* secondDs =
        createMovableDsLoad(/*destReg=*/800, /*addrReg=*/84, /*ldsToken=*/3);
    secondDs->addSrcReg(StinkyRegister("s", /*index=*/300, /*size=*/1));
    for (int i = 0; i < 17; ++i) {
        StinkyInstruction* wmma = createWmmaF32_16x16x16_bf16(
            /*destStart=*/4000 + 16 * i, /*src0Start=*/5000 + 16 * i);
        wmma->addSrcReg(StinkyRegister("s", /*index=*/300, /*size=*/1));
    }

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.queueFillSafetyMarginCycles = 32;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    int firstResetWmmas = 0;
    int secondResetWmmas = 0;
    bool afterWait = false;
    bool sawFirstDs = false;
    bool sawSecondDs = false;
    for (IRBase& ir : *bb) {
        auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (inst == wait) {
            afterWait = true;
            continue;
        }
        if (inst == firstDs) {
            sawFirstDs = true;
            EXPECT_EQ(firstResetWmmas, 1);
            continue;
        }
        if (inst == secondDs) {
            sawSecondDs = true;
            EXPECT_TRUE(afterWait);
            EXPECT_EQ(secondResetWmmas, 4);
            break;
        }
        if (!isMatrixInstruction(*inst)) continue;
        if (afterWait)
            ++secondResetWmmas;
        else
            ++firstResetWmmas;
    }
    EXPECT_TRUE(sawFirstDs);
    EXPECT_TRUE(sawSecondDs);
}

// The loop head has no DS consumer, so it admits queue fill. A later barrier reset has a close DS
// consumer and a deliberately unreachable safety margin, so a new gate calculation would reject
// it; instead, the reset reuses the admitted loop policy and keeps its filler behind the fill.
TEST_F(DAGSchedulerPassTest, WmmaFillAfterReset_BarrierResetReusesEnabledLoopHeadDecision) {
    bb->addSuccessor(bb);
    for (int i = 0; i < 17; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/3000 + 16 * i,
                                    /*src0Start=*/1000 + 16 * i);

    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    for (int i = 0; i < 17; ++i)
        signal->addSrcReg(StinkyRegister("v", /*index=*/3000 + 16 * i, /*size=*/8));
    wait->addDestReg(StinkyRegister("s", /*index=*/300, /*size=*/1));

    std::vector<StinkyInstruction*> secondDsLoads;
    for (int i = 0; i < 4; ++i) {
        StinkyInstruction* ds =
            createMovableDsLoad(/*destReg=*/800 + 4 * i, /*addrReg=*/84, /*ldsToken=*/3 + i);
        ds->addSrcReg(StinkyRegister("s", /*index=*/300, /*size=*/1));
        secondDsLoads.push_back(ds);
    }
    StinkyInstruction* filler =
        createVAddInBlock(bb, arch, /*destReg=*/900, /*src0Reg=*/904, /*src1Reg=*/908);
    filler->addSrcReg(StinkyRegister("s", /*index=*/300, /*size=*/1));
    for (int i = 0; i < 17; ++i) {
        const int src = i == 12 ? 800 : 5000 + 16 * i;
        StinkyInstruction* wmma = createWmmaF32_16x16x16_bf16(/*destStart=*/4000 + 16 * i, src);
        wmma->addSrcReg(StinkyRegister("s", /*index=*/300, /*size=*/1));
    }

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.queueFillSafetyMarginCycles = 1000;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    int secondResetWmmas = 0;
    int wmmasBeforeFiller = 0;
    bool afterWait = false;
    bool sawSecondStage = false;
    bool sawFiller = false;
    for (IRBase& ir : *bb) {
        auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (inst == wait) {
            afterWait = true;
            continue;
        }
        if (std::find(secondDsLoads.begin(), secondDsLoads.end(), inst) != secondDsLoads.end()) {
            if (!sawSecondStage) {
                sawSecondStage = true;
                EXPECT_TRUE(afterWait);
                EXPECT_EQ(secondResetWmmas, 1);
            }
            continue;
        }
        if (inst == filler) {
            sawFiller = true;
            EXPECT_EQ(wmmasBeforeFiller, 7);
            continue;
        }
        if (afterWait && isMatrixInstruction(*inst)) {
            ++secondResetWmmas;
            ++wmmasBeforeFiller;
        }
    }
    EXPECT_TRUE(sawSecondStage);
    EXPECT_TRUE(sawFiller);
}

// Tail size does not override an admitted loop-head policy: the queue fills before the unrelated
// DS even though only three WMMAs remain after the predicted nine-WMMA burst.
TEST_F(DAGSchedulerPassTest, WmmaFillAfterReset_AdmittedShortTailFillsTheQueue) {
    bb->addSuccessor(bb);
    createMovableDsLoad(/*destReg=*/200, /*addrReg=*/80, /*ldsToken=*/1);
    for (int i = 0; i < 12; ++i)
        createWmmaF32_16x16x16_bf16(/*destStart=*/3000 + 16 * i,
                                    /*src0Start=*/1000 + 16 * i);

    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.queueFillSafetyMarginCycles = 32;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);

    const std::string shape = wdShape(mnemonicSequence(*bb));
    EXPECT_EQ(shape, "WWWWWWWWWdWWW");
}

// A ready tensor_load is placed at the Prefetch level, above the queue fill: it is not held
// behind the fill's WMMAs.
TEST_F(DAGSchedulerPassTest, WmmaFillAfterReset_TensorLoadIsNotHeld) {
    bb->addSuccessor(bb);
    createMovableTensorLoad(bb, /*s0=*/0, /*s1=*/4, /*ldsToken=*/9);
    for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
    for (int i = 0; i < 17; i++)
        createWmmaF32_16x16x16_bf16(/*destStart=*/8 * i,
                                    /*src0Start=*/1000 + 8 * i);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.distributeGlobalRead = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    const std::vector<std::string> seq = mnemonicSequence(*bb);
    const std::string shape = wdShape(seq);
    const auto tensor = std::find(seq.begin(), seq.end(), "tensor_load_to_lds") - seq.begin();
    EXPECT_LT(static_cast<size_t>(tensor), shape.find('d')) << shape;
    EXPECT_EQ(std::count(shape.begin(), shape.begin() + shape.find('d'), 'W'), 9) << shape;
}

// Refill modes: a refill only hides a stall, so it runs while the next ds_load would wait (here
// for a credit: a ds queue of 2). Fixed issues wmmaBatchSize WMMAs per refill, Dynamic up to the
// refill target in cycles; a refill that finds the queue still low starts again.
TEST_F(DAGSchedulerPassTest, WmmaRefill_FixedBatchIssuesBatchSizeWmmasPerRefill) {
    for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
    for (int i = 0; i < 12; i++) createWmmaF32_16x16x16_bf16(8 * (i % 6), 100 + 8 * i);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsSpread = false;      // queue / refill mechanics, not the spread
    pfc.dagFeatures.dsReadQueueDepth = 2;  // a credit wait for the refill to hide
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.wmmaRefillMode = PassFeatureConfig::WmmaRefillMode::Fixed;
    pfc.dagFeatures.wmmaBatchSize = 4;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    // A credit wait is elapsed time and ages the credit queue, so the second load after it no
    // longer waits and needs no refill WMMA in front of it.
    EXPECT_EQ(wdShape(mnemonicSequence(*bb)), "WddWWWWWWWWWddWWdddd");
}

TEST_F(DAGSchedulerPassTest, WmmaRefill_DynamicFillsToTarget) {
    for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
    for (int i = 0; i < 12; i++) createWmmaF32_16x16x16_bf16(8 * (i % 6), 100 + 8 * i);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsSpread = false;      // queue / refill mechanics, not the spread
    pfc.dagFeatures.dsReadQueueDepth = 2;  // a credit wait for the refill to hide
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.wmmaRefillMode = PassFeatureConfig::WmmaRefillMode::Dynamic;
    pfc.dagFeatures.wmmaRefillToCycles = 32;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    // A credit wait is elapsed time and ages the credit queue, so the second load after it no
    // longer waits and needs no refill WMMA in front of it.
    EXPECT_EQ(wdShape(mnemonicSequence(*bb)), "WddWWWWWWWWWddWWdddd");
}

// Even ds_load spread: the ds_loads follow the WMMAs instead of bursting at the start.
TEST_F(DAGSchedulerPassTest, DsSpread_SpreadsLoadsOverTheWmmas) {
    std::string shapes[2];
    for (int v = 0; v < 2; ++v) {
        SetUp();
        // Destination registers outside what the WMMAs write (100 .. 476), so no WMMA has to wait
        // for a load and the WMMAs stay in program order whatever the loads do.
        for (int i = 0; i < 8; i++) createMovableDsLoad(600 + i * 4, 80, i + 1);
        for (int i = 0; i < 48; i++) createWmmaF32_16x16x16_bf16(8 * (i % 8), 100 + 8 * i);
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsReadQueueDepth = 16;
        pfc.dagFeatures.wmmaQueueCoverCycles = 16;
        pfc.dagFeatures.dsSpread = v == 1;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        shapes[v] = wdShape(mnemonicSequence(*bb));
    }
    auto longestRun = [](const std::string& s) {
        size_t best = 0, run = 0;
        for (char c : s) {
            run = c == 'd' ? run + 1 : 0;
            best = std::max(best, run);
        }
        return best;
    };
    // Greedy bursts the loads; the spread keeps them at most two to a window and, with no barrier
    // ahead of the loads, spreads them to the region's end (no drain there).
    EXPECT_GE(longestRun(shapes[0]), 5u) << shapes[0];
    EXPECT_LE(longestRun(shapes[1]), 2u) << shapes[1];
    EXPECT_EQ(std::count(shapes[1].begin(), shapes[1].end(), 'd'), 8);
    EXPECT_GE(shapes[1].find_last_of('d') + 10, shapes[1].size()) << shapes[1];
}

// NoDsSpreadData (TensileLite's noDsSpread group: the no-load loop runs once and feeds its own
// WMMAs): a region whose ds_loads all carry it is scheduled as with DsSpread off, the credit queue
// being the only pacing. One unmarked load keeps the region spread.
TEST_F(DAGSchedulerPassTest, DsSpread_SkipsARegionWhoseLoadsAreAllMarkedNoDsSpread) {
    enum Variant { Off, Spread, AllMarked, OneUnmarked };
    std::string shapes[4];
    for (int v = Off; v <= OneUnmarked; ++v) {
        SetUp();
        for (int i = 0; i < 8; i++) {
            StinkyInstruction* ds = createMovableDsLoad(600 + i * 4, 80, i + 1);
            if (v == AllMarked || (v == OneUnmarked && i != 3))
                ds->addModifier<NoDsSpreadData>(NoDsSpreadData{});
        }
        for (int i = 0; i < 48; i++) createWmmaF32_16x16x16_bf16(8 * (i % 8), 100 + 8 * i);
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsReadQueueDepth = 16;
        pfc.dagFeatures.wmmaQueueCoverCycles = 16;
        pfc.dagFeatures.dsSpread = v != Off;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        shapes[v] = wdShape(mnemonicSequence(*bb));
    }
    EXPECT_NE(shapes[Spread], shapes[Off]) << shapes[Spread];
    EXPECT_EQ(shapes[AllMarked], shapes[Off]) << shapes[AllMarked];
    EXPECT_EQ(shapes[OneUnmarked], shapes[Spread]) << shapes[OneUnmarked];
}

// Logical lowering: ToStinkyAsmPass marks a noDsSpread ds_load_b192 and then splits it (gfx1250
// has no b192 encoding) into a ds_load_b128 + ds_load_b64. Both halves must keep the mark;
// otherwise every unmarked half keeps DsSpread on for the whole region.
TEST_F(DAGSchedulerPassTest, DsSpread_SkipsARegionOfNoDsSpreadB192LoadsSplitByLogicalLowering) {
    enum Variant { Off, Spread, Marked };
    std::string shapes[3];
    for (int v = Off; v <= Marked; ++v) {
        SetUp();
        for (int i = 0; i < 8; i++) {
            LogicalInstruction* ds =
                DSLoadB192(StinkyRegister("v", 600 + i * 6, 6), StinkyRegister("v", 80, 1));
            ds->noDsSpread = v == Marked;
            bb->appendIR(static_cast<IRBase*>(ds));
        }
        for (int i = 0; i < 48; i++) createWmmaF32_16x16x16_bf16(8 * (i % 8), 100 + 8 * i);
        {
            PassManager pm;
            pm.setGemmTileConfig(config);
            pm.addPass(createToStinkyAsmPass());
            pm.run(*func);
        }
        int dsLoads = 0;
        for (IRBase& ir : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&ir);
            ASSERT_NE(inst, nullptr) << "logical instruction left after lowering";
            const std::string m = inst->getHwInstDesc()->mnemonic;
            if (m.rfind("ds_load", 0) != 0) continue;
            ASSERT_NE(m, "ds_load_b192");
            EXPECT_EQ(inst->getModifier<NoDsSpreadData>() != nullptr, v == Marked) << m;
            inst->addSrcReg(StinkyRegister(RegType::LDS, ++dsLoads, 1));
        }
        ASSERT_EQ(dsLoads, 16);
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsReadQueueDepth = 16;
        pfc.dagFeatures.wmmaQueueCoverCycles = 16;
        pfc.dagFeatures.dsSpread = v != Off;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        shapes[v] = wdShape(mnemonicSequence(*bb));
    }
    EXPECT_NE(shapes[Spread], shapes[Off]) << shapes[Spread];
    EXPECT_EQ(shapes[Marked], shapes[Off]) << shapes[Marked];
}

// The plan counts WMMA positions in program order, so the scheduler must issue the WMMAs in that
// order: a WMMA waiting for a load does not let a later, independent WMMA pass it (the ready queue
// is first come first serve, so without the DAG edge it could).
TEST_F(DAGSchedulerPassTest, DsSpread_KeepsTheWmmasInProgramOrder) {
    // A reads what the load writes (it waits for the load); B and C are independent of it.
    createMovableDsLoad(/*destReg=*/600, /*addrReg=*/80, /*ldsToken=*/1);
    createWmmaF32_16x16x16_bf16(/*destStart=*/100, /*src0Start=*/600);
    createWmmaF32_16x16x16_bf16(/*destStart=*/120, /*src0Start=*/0);
    createWmmaF32_16x16x16_bf16(/*destStart=*/140, /*src0Start=*/8);
    PassContext ctx;
    ctx.setGemmTileConfig(config);
    PassFeatureConfig pfc;
    pfc.loopConfig.unrollGemm = true;
    pfc.dagFeatures.dsReadQueueDepth = 16;
    pfc.dagFeatures.wmmaQueueCoverCycles = 16;
    pfc.dagFeatures.dsSpread = true;
    ctx.setPassFeatureConfig(pfc);
    pass->run(*func, ctx, am);
    std::vector<int> wmmaDests;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* in = cast<StinkyInstruction>(&ir);
        if (isMatrixInstruction(*in))
            wmmaDests.push_back(static_cast<int>(in->getDestRegs()[0].reg.idx));
    }
    EXPECT_EQ(wmmaDests, (std::vector<int>{100, 120, 140}));
}

// Fixed with batch size 1 is the one-WMMA-at-a-time refill the queue model always had.
TEST_F(DAGSchedulerPassTest, WmmaRefill_FixedBatchOfOneMatchesTheDefault) {
    std::string shapes[2];
    for (int v = 0; v < 2; ++v) {
        SetUp();
        for (int i = 0; i < 8; i++) createMovableDsLoad(200 + i * 4, 80, i + 1);
        for (int i = 0; i < 8; i++) createWmmaF32_16x16x16_bf16(8 * i, 100 + 8 * i);
        PassContext ctx;
        ctx.setGemmTileConfig(config);
        PassFeatureConfig pfc;
        pfc.loopConfig.unrollGemm = true;
        pfc.dagFeatures.dsSpread = false;      // queue / refill mechanics, not the spread
        pfc.dagFeatures.dsReadQueueDepth = 2;  // a credit wait for the refill to hide
        pfc.dagFeatures.wmmaQueueCoverCycles = 16;
        if (v == 1) pfc.dagFeatures.wmmaBatchSize = 1;
        ctx.setPassFeatureConfig(pfc);
        pass->run(*func, ctx, am);
        shapes[v] = wdShape(mnemonicSequence(*bb));
    }
    EXPECT_EQ(shapes[0], shapes[1]);
    EXPECT_EQ(shapes[0], "WddWWWWWWWdddddd");
}

// ---------------------------------------------------------------------------
// Parent VALUs (feedsWmma) go out one WMMA at a time: the parents of a WMMA,
// then that WMMA, then the next WMMA's parents. A DAG-only edge from the WMMA
// two before a parent's first consumer holds the parent back; without it every
// ready parent VALU issues before the first WMMA (perm0, perm1, wmma0, wmma1).
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, ParentValuIssuesOnlyForTargetWmma) {
    createVAddInBlock(bb, arch, /*destReg=*/10, /*src0Reg=*/11, /*src1Reg=*/13);
    StinkyInstruction* w0 = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(w0, nullptr);
    w0->addSrcReg(StinkyRegister("v", 10, 1));

    createVAddInBlock(bb, arch, /*destReg=*/20, /*src0Reg=*/21, /*src1Reg=*/22);
    StinkyInstruction* w1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(w1, nullptr);
    w1->addSrcReg(StinkyRegister("v", 20, 1));

    int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount)
        << "target-parent unlock must not drop instructions";

    std::vector<std::pair<std::string, int>> seq;
    for (const IRBase& ir : *bb) {
        if (ir.getType() != IRBase::IRType::StinkyTofu) continue;
        const auto* inst = cast<StinkyInstruction>(&ir);
        const HwInstDesc* hw = inst->getHwInstDesc();
        if (!hw || !hw->mnemonic) continue;
        std::string_view mnem(hw->mnemonic);
        std::string kind;
        if (mnem.find("wmma") != std::string_view::npos)
            kind = "wmma";
        else if (mnem.find("v_add") != std::string_view::npos)
            kind = "valu";
        else
            continue;
        int dst = (!inst->getDestRegs().empty() && inst->getDestRegs()[0].isRegister())
                      ? static_cast<int>(inst->getDestRegs()[0].reg.idx)
                      : -1;
        seq.push_back({kind, dst});
    }

    const std::vector<std::pair<std::string, int>> expected = {
        {"valu", 10},
        {"wmma", 32},
        {"valu", 20},
        {"wmma", 100},
    };
    EXPECT_EQ(seq, expected) << "parent VALU of WMMA #1 must not issue before WMMA #0";
}

// ---------------------------------------------------------------------------
// A parent VALU is an ordinary VALU candidate, so it co-issues in an in-flight
// WMMA's window like any other VALU. Here wmma2 is independently ready; perm20
// (which feeds wmma1) must ride wmma0's window instead of waiting until the
// ready WMMAs drain.
// ---------------------------------------------------------------------------
TEST_F(DAGSchedulerPassTest, ParentValuCoIssuesUnderInFlightWmmaInsteadOfWaitingForQueueDrain) {
    StinkyInstruction* wmma0 = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma0, nullptr);

    StinkyInstruction* perm20 =
        createVAddInBlock(bb, arch, /*destReg=*/20, /*src0Reg=*/21, /*src1Reg=*/22);
    StinkyInstruction* wmma1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmma1, nullptr);
    wmma1->addSrcReg(StinkyRegister("v", 20, 1));

    StinkyInstruction* wmma2 = createWmmaScaleF8(/*destStart=*/300, /*src0Start=*/400);
    ASSERT_NE(wmma2, nullptr);

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount)
        << "co-issued unlock must not drop instructions";

    EXPECT_LT(positionOf(*bb, wmma0), positionOf(*bb, perm20))
        << "the unlock should be co-issued under an in-flight WMMA, not hoisted before it";
    EXPECT_LT(positionOf(*bb, perm20), positionOf(*bb, wmma2))
        << "an already-ready WMMA must not starve the parent VALU of a blocked earlier WMMA";
    EXPECT_LT(positionOf(*bb, perm20), positionOf(*bb, wmma1))
        << "the unlocked WMMA still has to follow its parent";
}

// After the in-flight window, a later WMMA whose sources are ready must not
// overtake an earlier WMMA that still waits for its splat v_perm / matrix_b_reuse
// partner (the C+16 then C+32-before-C+24 pattern): the parent issues before the
// later ready WMMA. Filler ds_loads compete for the hide budget the way B_X2
// preloads do in the real kernel.
TEST_F(DAGSchedulerPassTest, ParentValuUnlocksEarlierBlockedWmmaBeforeLaterReadyWmma) {
    StinkyInstruction* wmma0 = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma0, nullptr);

    StinkyInstruction* perm20 =
        createVAddInBlock(bb, arch, /*destReg=*/20, /*src0Reg=*/21, /*src1Reg=*/22);
    StinkyInstruction* wmma1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmma1, nullptr);
    wmma1->addSrcReg(StinkyRegister("v", 20, 1));

    StinkyInstruction* wmma2 = createWmmaScaleF8(/*destStart=*/300, /*src0Start=*/400);
    ASSERT_NE(wmma2, nullptr);
    StinkyInstruction* wmma3 = createWmmaScaleF8(/*destStart=*/500, /*src0Start=*/600);
    ASSERT_NE(wmma3, nullptr);

    createMovableDsLoad(/*destReg=*/700, /*addrReg=*/80, /*ldsToken=*/1);
    createMovableDsLoad(/*destReg=*/704, /*addrReg=*/80, /*ldsToken=*/2);
    createMovableDsLoad(/*destReg=*/708, /*addrReg=*/80, /*ldsToken=*/3);

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, wmma0), positionOf(*bb, perm20));
    EXPECT_LT(positionOf(*bb, perm20), positionOf(*bb, wmma1));
    EXPECT_LT(positionOf(*bb, perm20), positionOf(*bb, wmma2))
        << "a later already-ready WMMA must not issue before the parent that "
           "unlocks an earlier blocked WMMA";
    EXPECT_LT(positionOf(*bb, perm20), positionOf(*bb, wmma3));
}

// MX128 splat v_perm per WMMA: each parent issues no earlier than the WMMA two
// before its consumer (wmmaParentValuLeadWindows): one window of lead still delays the
// consumer; two hide that without holding the splat VGPR longer.
TEST_F(DAGSchedulerPassTest, ParentValuWaitsForWmmaTwoBeforeConsumer) {
    StinkyInstruction* wmma0 = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma0, nullptr);

    StinkyInstruction* perm20 =
        createVAddInBlock(bb, arch, /*destReg=*/20, /*src0Reg=*/21, /*src1Reg=*/22);
    StinkyInstruction* wmma1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmma1, nullptr);
    wmma1->addSrcReg(StinkyRegister("v", 20, 1));

    StinkyInstruction* perm24 =
        createVAddInBlock(bb, arch, /*destReg=*/24, /*src0Reg=*/25, /*src1Reg=*/26);
    StinkyInstruction* wmma2 = createWmmaScaleF8(/*destStart=*/300, /*src0Start=*/400);
    ASSERT_NE(wmma2, nullptr);
    wmma2->addSrcReg(StinkyRegister("v", 24, 1));

    StinkyInstruction* perm28 =
        createVAddInBlock(bb, arch, /*destReg=*/28, /*src0Reg=*/29, /*src1Reg=*/30);
    StinkyInstruction* wmma3 = createWmmaScaleF8(/*destStart=*/500, /*src0Start=*/600);
    ASSERT_NE(wmma3, nullptr);
    wmma3->addSrcReg(StinkyRegister("v", 28, 1));

    createMovableDsLoad(/*destReg=*/700, /*addrReg=*/80, /*ldsToken=*/1);
    createMovableDsLoad(/*destReg=*/704, /*addrReg=*/80, /*ldsToken=*/2);

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, wmma0), positionOf(*bb, perm24))
        << "wmma2's parent must wait for wmma0, two WMMAs before its consumer";
    EXPECT_LT(positionOf(*bb, perm24), positionOf(*bb, wmma2));
    EXPECT_LT(positionOf(*bb, wmma1), positionOf(*bb, perm28))
        << "wmma3's parent must wait for wmma1, two WMMAs before its consumer";
    EXPECT_LT(positionOf(*bb, perm28), positionOf(*bb, wmma3));
    EXPECT_LT(positionOf(*bb, perm20), positionOf(*bb, wmma1));
    // A one-WMMA lead would hold perm24 behind wmma1 and perm28 behind wmma2.
    EXPECT_LT(positionOf(*bb, perm24), positionOf(*bb, wmma1))
        << "wmma2's parent rides wmma0's window, ahead of wmma1";
    EXPECT_LT(positionOf(*bb, perm28), positionOf(*bb, wmma2))
        << "wmma3's parent rides wmma1's window, ahead of wmma2";
}

// Next-iter / already-consumed ds_loads can get a better dsReadPriority than
// the load that still unlocks a later WMMA (loop-head affinity via PHI). If
// those preloads issue first they occupy the LDS queue and the later WMMA
// waits s_wait_dscnt 0. While any WMMA is still unissued, only loads that
// still feed a pending WMMA may be picked.
TEST_F(DAGSchedulerPassTest, PendingWmmaDsLoadBeatsNextIterPreload) {
    StinkyInstruction* wmma0 = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma0, nullptr);
    StinkyInstruction* preload = createMovableDsLoad(/*destReg=*/500, /*addrReg=*/80,
                                                     /*ldsToken=*/1);
    StinkyInstruction* needed = createMovableDsLoad(/*destReg=*/200, /*addrReg=*/80,
                                                    /*ldsToken=*/2);
    StinkyInstruction* wmma1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmma1, nullptr);

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, needed), positionOf(*bb, preload))
        << "the ds_load that unlocks a still-pending WMMA must issue before a "
           "preload that feeds no pending WMMA";
    EXPECT_LT(positionOf(*bb, needed), positionOf(*bb, wmma1));
}

// MX128 loop body under LockDsReadOrder. This trip's MXSA/MXSB loads feed one
// WMMA through splat VALUs; the next trip's MXSA preload overwrites a register
// an earlier WMMA still reads and waits on the LDS1 barrier. Ordering the
// parent tier MXSA-before-MXSB chained the current MXSB behind that preload,
// holding the WMMA back until after the barrier.
TEST_F(DAGSchedulerPassTest, ParentTierDsLoadOrderFollowsWmmaConsumerNotKind) {
    bb->addSuccessor(bb);

    StinkyInstruction* mxsaCur = createMovableDsLoad(/*destReg=*/600, /*addrReg=*/80,
                                                     /*ldsToken=*/0);
    StinkyInstruction* mxsbCur = createMovableDsLoad(/*destReg=*/620, /*addrReg=*/81,
                                                     /*ldsToken=*/0);

    StinkyInstruction* wmmaHead = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmmaHead, nullptr);
    wmmaHead->addSrcReg(StinkyRegister("v", 652, 1));  // MXSB
    wmmaHead->addSrcReg(StinkyRegister("v", 640, 1));  // MXSA, loop-carried preload

    createVAddInBlock(bb, arch, /*destReg=*/610, /*src0Reg=*/600, /*src1Reg=*/600);
    createVAddInBlock(bb, arch, /*destReg=*/611, /*src0Reg=*/620, /*src1Reg=*/620);
    StinkyInstruction* wmmaCur = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmmaCur, nullptr);
    wmmaCur->addSrcReg(StinkyRegister("v", 611, 1));  // MXSB
    wmmaCur->addSrcReg(StinkyRegister("v", 610, 1));  // MXSA

    StinkyInstruction* wait = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1).second;
    StinkyInstruction* mxsaNext = createMovableDsLoad(/*destReg=*/640, /*addrReg=*/80,
                                                      /*ldsToken=*/1);

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, mxsaCur), positionOf(*bb, mxsbCur));
    EXPECT_LT(positionOf(*bb, mxsbCur), positionOf(*bb, mxsaNext))
        << "the MXSB load of this trip's WMMA must not be chained behind the next "
           "trip's barrier-gated MXSA preload";
    EXPECT_LT(positionOf(*bb, wait), positionOf(*bb, mxsaNext));
}

// MX128 loop body: two WMMAs on the same accumulator read their own buffers
// (X1, X2). LDS returns in order, so the second WMMA's MXS load chained ahead
// of the first WMMA's A load would be waited out by the first WMMA. The parent
// tier leads only among loads with the same deadline.
TEST_F(DAGSchedulerPassTest, ParentTierDsLoadOrderFollowsDeadline_AccumulatorReuse) {
    bb->addSuccessor(bb);

    StinkyInstruction* wmmaHead = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmmaHead, nullptr);

    StinkyInstruction* mxsP1 = createMovableDsLoad(/*destReg=*/600, /*addrReg=*/80,
                                                   /*ldsToken=*/0);
    StinkyInstruction* mxsP2 = createMovableDsLoad(/*destReg=*/700, /*addrReg=*/81,
                                                   /*ldsToken=*/0);
    StinkyInstruction* aP1 = createMovableDsLoad(/*destReg=*/200, /*addrReg=*/82,
                                                 /*ldsToken=*/0);
    StinkyInstruction* aP2 = createMovableDsLoad(/*destReg=*/400, /*addrReg=*/83,
                                                 /*ldsToken=*/0);

    createVAddInBlock(bb, arch, /*destReg=*/610, /*src0Reg=*/600, /*src1Reg=*/600);
    StinkyInstruction* wmmaP1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmmaP1, nullptr);
    wmmaP1->addSrcReg(StinkyRegister("v", 610, 1));

    createVAddInBlock(bb, arch, /*destReg=*/710, /*src0Reg=*/700, /*src1Reg=*/700);
    // Reuse wmmaP1's accumulator destination.
    StinkyInstruction* wmmaP2 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/400);
    ASSERT_NE(wmmaP2, nullptr);
    wmmaP2->addSrcReg(StinkyRegister("v", 710, 1));

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, mxsP1), positionOf(*bb, aP1))
        << "the parent tier still leads within its deadline";
    EXPECT_LT(positionOf(*bb, aP1), positionOf(*bb, mxsP2))
        << "a later WMMA's MXS load must not issue ahead of an earlier WMMA's "
           "outstanding A/B load";
    EXPECT_LT(positionOf(*bb, mxsP2), positionOf(*bb, aP2));
    EXPECT_LT(positionOf(*bb, wmmaP1), positionOf(*bb, wmmaP2));
}

// Same loads, but the two WMMAs write disjoint accumulators, as the B tiles of
// one k-step do when each carries its own MXSB load (MT64x192, MT32x256). The
// second MXS load is still a parent-tier load, yet its deadline is the second
// WMMA, so it must not lead the first WMMA's A load.
TEST_F(DAGSchedulerPassTest, ParentTierDsLoadOrderFollowsDeadline_DisjointAccumulators) {
    bb->addSuccessor(bb);

    StinkyInstruction* wmmaHead = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmmaHead, nullptr);

    StinkyInstruction* mxsP1 = createMovableDsLoad(/*destReg=*/600, /*addrReg=*/80,
                                                   /*ldsToken=*/0);
    StinkyInstruction* mxsP2 = createMovableDsLoad(/*destReg=*/700, /*addrReg=*/81,
                                                   /*ldsToken=*/0);
    StinkyInstruction* aP1 = createMovableDsLoad(/*destReg=*/200, /*addrReg=*/82,
                                                 /*ldsToken=*/0);
    StinkyInstruction* aP2 = createMovableDsLoad(/*destReg=*/400, /*addrReg=*/83,
                                                 /*ldsToken=*/0);

    createVAddInBlock(bb, arch, /*destReg=*/610, /*src0Reg=*/600, /*src1Reg=*/600);
    StinkyInstruction* wmmaP1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmmaP1, nullptr);
    wmmaP1->addSrcReg(StinkyRegister("v", 610, 1));

    createVAddInBlock(bb, arch, /*destReg=*/710, /*src0Reg=*/700, /*src1Reg=*/700);
    StinkyInstruction* wmmaP2 = createWmmaScaleF8(/*destStart=*/300, /*src0Start=*/400);
    ASSERT_NE(wmmaP2, nullptr);
    wmmaP2->addSrcReg(StinkyRegister("v", 710, 1));

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, mxsP1), positionOf(*bb, aP1))
        << "the parent tier still leads within its deadline";
    EXPECT_LT(positionOf(*bb, aP1), positionOf(*bb, mxsP2))
        << "a parent-tier load for a later WMMA must wait for the earlier WMMA's "
           "A/B load even when the accumulators are disjoint";
    EXPECT_LT(positionOf(*bb, mxsP2), positionOf(*bb, aP2));
}

// Later-consumer loads that are also pending (B_X2+0/+4) must not issue ahead
// of an earlier consumer's load (B_X1+28): LDS returns in order, so the earlier
// WMMA would wait them out. Rank by earliest pending WMMA consumer. Outside a
// steady loop too, once the earlier WMMA has no ds_load left, leftover
// dsReadPerWmma slots go to the later consumer in DS order.
TEST_F(DAGSchedulerPassTest, EarliestPendingWmmaDsLoadBeatsLaterConsumerCapFill) {
    StinkyInstruction* wmma0 = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma0, nullptr);

    StinkyInstruction* dsLate0 = createMovableDsLoad(/*destReg=*/400, /*addrReg=*/80,
                                                     /*ldsToken=*/1);
    StinkyInstruction* dsLate1 = createMovableDsLoad(/*destReg=*/404, /*addrReg=*/80,
                                                     /*ldsToken=*/2);
    StinkyInstruction* dsEarly = createMovableDsLoad(/*destReg=*/200, /*addrReg=*/80,
                                                     /*ldsToken=*/3);
    StinkyInstruction* wmma1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmma1, nullptr);
    // Reuse wmma1's accumulator destination.
    StinkyInstruction* wmma2 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/400);
    ASSERT_NE(wmma2, nullptr);

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, dsEarly), positionOf(*bb, dsLate0))
        << "the load that unlocks the earlier WMMA must issue before later-consumer "
           "loads that only compete on leftover dsReadPerWmma slots";
    EXPECT_LT(positionOf(*bb, dsEarly), positionOf(*bb, dsLate1));
    EXPECT_LT(positionOf(*bb, dsEarly), positionOf(*bb, wmma1));
    EXPECT_LT(positionOf(*bb, dsLate0), positionOf(*bb, wmma1))
        << "once the earlier consumer's loads are issued, a later consumer's load "
           "should use the current WMMA window outside a steady loop as well";
    EXPECT_LT(positionOf(*bb, wmma1), positionOf(*bb, wmma2));
}

// The same look-ahead in a steady loop. Once the earlier WMMA has no ds_load
// left to issue, a load for a later, disjoint accumulator tile should use the
// current WMMA's latency window instead of landing immediately before its own
// consumer and producing s_wait_dscnt 0.
TEST_F(DAGSchedulerPassTest, SteadyLoopFutureWmmaDsLoadUsesCurrentWindow) {
    bb->addSuccessor(bb);
    StinkyInstruction* wmma0 = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma0, nullptr);
    StinkyInstruction* dsEarly = createMovableDsLoad(/*destReg=*/200, /*addrReg=*/80,
                                                     /*ldsToken=*/1);
    StinkyInstruction* dsFuture = createMovableDsLoad(/*destReg=*/400, /*addrReg=*/80,
                                                      /*ldsToken=*/2);
    StinkyInstruction* wmma1 = createWmmaScaleF8(/*destStart=*/100, /*src0Start=*/200);
    ASSERT_NE(wmma1, nullptr);
    StinkyInstruction* wmma2 = createWmmaScaleF8(/*destStart=*/300, /*src0Start=*/400);
    ASSERT_NE(wmma2, nullptr);

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, dsEarly), positionOf(*bb, dsFuture));
    EXPECT_LT(positionOf(*bb, dsFuture), positionOf(*bb, wmma1))
        << "once the earlier consumer's loads are issued, a later consumer's load "
           "should prefetch in the current WMMA window";
    EXPECT_LT(positionOf(*bb, wmma1), positionOf(*bb, wmma2));
}

// Before the region's first WMMA there is no co-issue window, but the WMMA
// itself stalls on its parent VALU. A RAW-stalled SALU that finishes issuing
// inside that stall is free, so it must go ahead of the WMMA instead of the WMMA
// being forced first. When the SALU would delay the WMMA, the WMMA keeps going
// first.
static std::vector<StinkyInstruction*> buildFirstWmmaStallCase(BasicBlock* bb, GfxArchID arch,
                                                               int parentLatency) {
    StinkyInstruction* parent =
        createVAddInBlock(bb, arch, /*destReg=*/10, /*src0Reg=*/11, /*src1Reg=*/12);
    parent->issueCycles = 1;
    parent->latencyCycles = parentLatency;

    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* producer = builder.create(getMCIDByUOp(GFX::s_add_u32, arch));
    producer->addDestReg(StinkyRegister("s", 100, 1));
    producer->addSrcReg(StinkyRegister("s", 0, 1));
    producer->addSrcReg(StinkyRegister("s", 1, 1));
    producer->issueCycles = 1;
    producer->latencyCycles = 2;

    StinkyInstruction* stalled = builder.create(getMCIDByUOp(GFX::s_add_u32, arch));
    stalled->addDestReg(StinkyRegister("s", 101, 1));
    stalled->addSrcReg(StinkyRegister("s", 100, 1));
    stalled->addSrcReg(StinkyRegister("s", 1, 1));
    stalled->issueCycles = 1;
    stalled->latencyCycles = 1;
    return {parent, producer, stalled};
}

TEST_F(DAGSchedulerPassTest, StalledSaluFillsFirstWmmaSourceStall) {
    const std::vector<StinkyInstruction*> nodes =
        buildFirstWmmaStallCase(bb, arch, /*parentLatency=*/5);
    StinkyInstruction* wmma = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma, nullptr);
    wmma->addSrcReg(StinkyRegister("v", 10, 1));

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, nodes[0]), positionOf(*bb, wmma));
    EXPECT_LT(positionOf(*bb, nodes[1]), positionOf(*bb, wmma));
    EXPECT_LT(positionOf(*bb, nodes[2]), positionOf(*bb, wmma))
        << "a SALU whose 1-cycle RAW wait ends inside the first WMMA's own source "
           "stall is free and must not be pushed behind a forced WMMA";
}

TEST_F(DAGSchedulerPassTest, StalledSaluDoesNotDelayFirstWmma) {
    const std::vector<StinkyInstruction*> nodes =
        buildFirstWmmaStallCase(bb, arch, /*parentLatency=*/2);
    StinkyInstruction* wmma = createWmmaScaleF8(/*destStart=*/32, /*src0Start=*/50);
    ASSERT_NE(wmma, nullptr);
    wmma->addSrcReg(StinkyRegister("v", 10, 1));

    const int beforeCount = countStinkyInstructions(*bb);
    runPassWithUnrollGemm();
    EXPECT_EQ(countStinkyInstructions(*bb), beforeCount);

    EXPECT_LT(positionOf(*bb, wmma), positionOf(*bb, nodes[2]))
        << "a stalled SALU that cannot finish before the first WMMA's sources are "
           "ready would delay it and must stay behind it";
}

// `owner.anchor` names the fence by its signal, and the token edges all land on the wait, so
// pinning the anchor alone gives the two halves different windows to drift in. This test calls
// only addGirFrameHazardEdges: both constraints must exist before scheduler planning.
TEST_F(DAGSchedulerPassTest, GirFenceWindowPinsBothHalvesOfTheBarrier) {
    StinkyInstruction* producer = createMovableTensorLoad(bb, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    StinkyInstruction* consumer =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/1);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazardAnalysis::Result hazards;
    GirFrameHazard hazard;
    hazard.kind = GirHazardKind::RAW;
    hazard.producer = producer;
    hazard.consumer = consumer;
    hazard.crossAgent = true;
    hazards.hazards.push_back(hazard);

    GirPlanFenceCoverage coverage;
    GirHazardFenceCover cover;
    cover.hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    cover.owners.push_back(owner);
    coverage.byHazard.push_back(cover);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);

    const auto ordered = [&](StinkyInstruction* before, StinkyInstruction* after) {
        auto from = regionDag.instToId.find(before);
        auto to = regionDag.instToId.find(after);
        return from != regionDag.instToId.end() && to != regionDag.instToId.end() &&
               regionDag.graph[from->second].contains(to->second);
    };
    EXPECT_TRUE(ordered(producer, signal));
    EXPECT_TRUE(ordered(producer, wait));
    EXPECT_TRUE(ordered(signal, consumer));
    EXPECT_TRUE(ordered(wait, consumer)) << "the wait needs the consumer pin too";
}

// Reduced from the ULM SIA4 byte-identity failure: the window-edge result must follow program
// order even when the allocator gives the two split-fence anchors the opposite address order.
TEST_F(DAGSchedulerPassTest, GirFenceWindowOrderIgnoresAnchorAddresses) {
    StinkyInstruction* read = createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/100);
    auto firstAllocated = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);
    auto secondAllocated = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    auto lower = std::less<StinkyInstruction*>{}(firstAllocated.first, secondAllocated.first)
                     ? firstAllocated
                     : secondAllocated;
    auto higher = lower == firstAllocated ? secondAllocated : firstAllocated;

    // The supplied order is higher-address pair first. A pointer-keyed map silently reversed it.
    std::vector<StinkyInstruction*> region{read, higher.first, higher.second, lower.first,
                                           lower.second};
    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    const unsigned readId = regionDag.instToId.at(read);
    const unsigned higherSignal = regionDag.instToId.at(higher.first);
    const unsigned higherWait = regionDag.instToId.at(higher.second);
    const unsigned lowerSignal = regionDag.instToId.at(lower.first);
    const unsigned lowerWait = regionDag.instToId.at(lower.second);
    dag::addEdgeById(&regionDag.nodes[higherSignal], &regionDag.nodes[lowerSignal],
                     regionDag.graph);
    dag::addEdgeById(&regionDag.nodes[higherWait], &regionDag.nodes[lowerWait], regionDag.graph);

    GirFenceWindowPath path;
    path.readsBeforeSignal.push_back(read);
    GirFenceWindowConstraints constraints;
    constraints.byAnchor[higher.first].push_back(path);
    constraints.byAnchor[lower.first].push_back(path);
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards.resize(1);
    hazards.hazards.front().crossAgent = true;
    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(1);

    dag::addGirFrameHazardEdges(regionDag, hazards, coverage, constraints);

    EXPECT_TRUE(regionDag.graph[readId].contains(higherSignal));
    EXPECT_TRUE(regionDag.graph[readId].contains(higherWait));
    EXPECT_FALSE(regionDag.graph[readId].contains(lowerSignal));
    EXPECT_FALSE(regionDag.graph[readId].contains(lowerWait));
    EXPECT_TRUE(dag::hasPath(regionDag.graph, readId, lowerSignal));
    EXPECT_TRUE(dag::hasPath(regionDag.graph, readId, lowerWait));
}

// A matching WAR relation owned by a neighboring path must not cross this split pair. Exact
// owner hazards keep their existing handling and unrelated scalar work remains free.
TEST_F(DAGSchedulerPassTest, GirFenceWindowPinsMissingWarPathAndLeavesScalarFree) {
    BasicBlock* other = func->createBasicBlock("other");
    StinkyInstruction* priorRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/1);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    StinkyInstruction* laterRead =
        createMovableDsLoad(/*destReg=*/4, /*addrReg=*/304, /*ldsToken=*/3);
    StinkyInstruction* scalar = createSCmpWritingScc(bb, /*srcSgpr=*/90);
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/1);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazardAnalysis::Result hazards;
    GirFrameHazard owningWar;
    owningWar.kind = GirHazardKind::WAR;
    owningWar.producer = priorRead;
    owningWar.consumer = overwrite;
    owningWar.crossAgent = true;
    owningWar.gap = 1;
    owningWar.storage = 3;
    hazards.hazards.push_back(owningWar);
    GirFrameHazard fartherWar = owningWar;
    fartherWar.producer = laterRead;
    hazards.hazards.push_back(fartherWar);

    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(2);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);

    const auto ordered = [&](StinkyInstruction* before, StinkyInstruction* after) {
        auto from = regionDag.instToId.find(before);
        auto to = regionDag.instToId.find(after);
        return from != regionDag.instToId.end() && to != regionDag.instToId.end() &&
               regionDag.graph[from->second].contains(to->second);
    };
    EXPECT_TRUE(ordered(priorRead, signal));
    EXPECT_TRUE(ordered(priorRead, wait));
    EXPECT_TRUE(ordered(signal, laterRead));
    EXPECT_TRUE(ordered(wait, laterRead));
    EXPECT_FALSE(ordered(signal, scalar));
    EXPECT_FALSE(ordered(wait, scalar));
}

TEST_F(DAGSchedulerPassTest, GirFenceWindowPinsRingAliasedWarRead) {
    BasicBlock* other = func->createBasicBlock("other");
    StinkyInstruction* priorRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/8);
    priorRead->addModifier<GirActionData>(
        GirActionData{20, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, -1, -1, false}}});
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);
    StinkyInstruction* ownerCopy =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/9);
    StinkyInstruction* ownerRead = createDsReadB128InBlock(other, arch, 8, 308);
    ownerRead->addSrcReg(StinkyRegister(RegType::LDS, 9, 1));
    StinkyInstruction* remoteRead = createDsReadB128InBlock(other, arch, 12, 312);
    remoteRead->addModifier<GirActionData>(
        GirActionData{30, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, 1, -1, false}}});
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/56, /*src1Reg=*/64, /*ldsToken=*/8);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazard ownerRaw;
    ownerRaw.kind = GirHazardKind::RAW;
    ownerRaw.producer = ownerCopy;
    ownerRaw.consumer = ownerRead;
    ownerRaw.crossAgent = true;
    ownerRaw.storage = 9;
    GirFrameHazard aliasedWar;
    aliasedWar.kind = GirHazardKind::WAR;
    aliasedWar.producer = remoteRead;
    aliasedWar.consumer = overwrite;
    aliasedWar.crossAgent = true;
    aliasedWar.gap = 1;
    aliasedWar.storage = 8;
    aliasedWar.producerAction = 1;
    aliasedWar.consumerAction = 2;
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards = {ownerRaw, aliasedWar};
    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(2);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);
    EXPECT_TRUE(
        regionDag.graph[regionDag.instToId.at(priorRead)].contains(regionDag.instToId.at(signal)));
    EXPECT_TRUE(
        regionDag.graph[regionDag.instToId.at(priorRead)].contains(regionDag.instToId.at(wait)));
}

TEST_F(DAGSchedulerPassTest, GirFenceWindowPinsFollowingForwardRingAlias) {
    BasicBlock* other = func->createBasicBlock("other");
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);
    StinkyInstruction* laterRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/8);
    laterRead->addModifier<GirActionData>(
        GirActionData{20, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, -1, -1, false}}});
    StinkyInstruction* ownerCopy =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/9);
    StinkyInstruction* ownerRead = createDsReadB128InBlock(other, arch, 8, 308);
    StinkyInstruction* remoteRead = createDsReadB128InBlock(other, arch, 12, 312);
    remoteRead->addModifier<GirActionData>(
        GirActionData{30, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, 1, -1, false}}});
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/56, /*src1Reg=*/64, /*ldsToken=*/8);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazard ownerRaw;
    ownerRaw.kind = GirHazardKind::RAW;
    ownerRaw.producer = ownerCopy;
    ownerRaw.consumer = ownerRead;
    ownerRaw.crossAgent = true;
    ownerRaw.storage = 9;
    GirFrameHazard aliasedWar;
    aliasedWar.kind = GirHazardKind::WAR;
    aliasedWar.producer = remoteRead;
    aliasedWar.consumer = overwrite;
    aliasedWar.crossAgent = true;
    aliasedWar.gap = 1;
    aliasedWar.storage = 8;
    aliasedWar.producerAction = 1;
    aliasedWar.consumerAction = 2;
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards = {ownerRaw, aliasedWar};
    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(2);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);
    EXPECT_TRUE(
        regionDag.graph[regionDag.instToId.at(signal)].contains(regionDag.instToId.at(laterRead)));
    EXPECT_TRUE(
        regionDag.graph[regionDag.instToId.at(wait)].contains(regionDag.instToId.at(laterRead)));
}

TEST_F(DAGSchedulerPassTest, GirFenceWindowDoesNotProjectLoopWrapRingAlias) {
    BasicBlock* other = func->createBasicBlock("other");
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);
    StinkyInstruction* laterRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/8);
    laterRead->addModifier<GirActionData>(
        GirActionData{20, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, -1, -1, false}}});
    StinkyInstruction* ownerCopy =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/9);
    StinkyInstruction* ownerRead = createDsReadB128InBlock(other, arch, 8, 308);
    StinkyInstruction* remoteRead = createDsReadB128InBlock(other, arch, 12, 312);
    remoteRead->addModifier<GirActionData>(
        GirActionData{30, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, 1, -1, false}}});
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/56, /*src1Reg=*/64, /*ldsToken=*/8);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazard ownerRaw;
    ownerRaw.kind = GirHazardKind::RAW;
    ownerRaw.producer = ownerCopy;
    ownerRaw.consumer = ownerRead;
    ownerRaw.crossAgent = true;
    ownerRaw.storage = 9;
    GirFrameHazard aliasedWar;
    aliasedWar.kind = GirHazardKind::WAR;
    aliasedWar.producer = remoteRead;
    aliasedWar.consumer = overwrite;
    aliasedWar.crossAgent = true;
    aliasedWar.gap = 1;
    aliasedWar.storage = 8;
    aliasedWar.producerAction = 2;
    aliasedWar.consumerAction = 1;
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards = {ownerRaw, aliasedWar};
    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(2);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);
    EXPECT_FALSE(
        regionDag.graph[regionDag.instToId.at(signal)].contains(regionDag.instToId.at(laterRead)));
    EXPECT_FALSE(
        regionDag.graph[regionDag.instToId.at(wait)].contains(regionDag.instToId.at(laterRead)));
}

TEST_F(DAGSchedulerPassTest, GirFenceWindowPinsNonNeighborButNotExactNeighborWarRead) {
    BasicBlock* other = func->createBasicBlock("other");
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/9);
    StinkyInstruction* fartherRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/7);
    fartherRead->addModifier<GirActionData>(
        GirActionData{20, 0, GirActionKind::Ds, {GirAccessData{false, 2, 2, 1, 1, -1, false}}});
    StinkyInstruction* neighborRead =
        createMovableDsLoad(/*destReg=*/4, /*addrReg=*/304, /*ldsToken=*/8);
    neighborRead->addModifier<GirActionData>(
        GirActionData{21, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, 1, -1, false}}});
    StinkyInstruction* ownerCopy =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/9);
    StinkyInstruction* ownerRead = createDsReadB128InBlock(other, arch, 8, 308);
    ownerRead->addSrcReg(StinkyRegister(RegType::LDS, 9, 1));
    StinkyInstruction* remoteFartherRead = createDsReadB128InBlock(other, arch, 12, 312);
    remoteFartherRead->addModifier<GirActionData>(
        GirActionData{30, 0, GirActionKind::Ds, {GirAccessData{false, 2, 2, 1, 1, -1, false}}});
    StinkyInstruction* remoteNeighborRead = createDsReadB128InBlock(other, arch, 16, 316);
    remoteNeighborRead->addModifier<GirActionData>(
        GirActionData{31, 0, GirActionKind::Ds, {GirAccessData{false, 3, 2, 2, 1, -1, false}}});
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/56, /*src1Reg=*/64, /*ldsToken=*/8);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazard ownerRaw;
    ownerRaw.kind = GirHazardKind::RAW;
    ownerRaw.producer = ownerCopy;
    ownerRaw.consumer = ownerRead;
    ownerRaw.crossAgent = true;
    ownerRaw.storage = 9;
    GirFrameHazard fartherWar;
    fartherWar.kind = GirHazardKind::WAR;
    fartherWar.producer = remoteFartherRead;
    fartherWar.consumer = overwrite;
    fartherWar.crossAgent = true;
    fartherWar.gap = 2;
    fartherWar.storage = 7;
    GirFrameHazard neighborWar = fartherWar;
    neighborWar.producer = remoteNeighborRead;
    neighborWar.gap = 1;
    neighborWar.storage = 8;
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards = {ownerRaw, fartherWar, neighborWar};
    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(3);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);
    const auto ordered = [&](StinkyInstruction* before, StinkyInstruction* after) {
        return regionDag.graph[regionDag.instToId.at(before)].contains(
            regionDag.instToId.at(after));
    };
    EXPECT_TRUE(ordered(signal, fartherRead));
    EXPECT_TRUE(ordered(wait, fartherRead));
    EXPECT_FALSE(ordered(signal, neighborRead));
    EXPECT_FALSE(ordered(wait, neighborRead));
}

TEST_F(DAGSchedulerPassTest, GirFenceWindowDoesNotProjectPrecedingExactWarPath) {
    BasicBlock* other = func->createBasicBlock("other");
    StinkyInstruction* beforeRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/1);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    StinkyInstruction* ownerRead = createDsReadB128InBlock(other, arch, 8, 308);
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/5);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazard ownerWar;
    ownerWar.kind = GirHazardKind::WAR;
    ownerWar.producer = ownerRead;
    ownerWar.consumer = overwrite;
    ownerWar.crossAgent = true;
    ownerWar.gap = 1;
    ownerWar.storage = 6;
    GirFrameHazard beforeWar = ownerWar;
    beforeWar.producer = beforeRead;
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards = {ownerWar, beforeWar};

    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(2);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);
    const auto ordered = [&](StinkyInstruction* before, StinkyInstruction* after) {
        return regionDag.graph[regionDag.instToId.at(before)].contains(
            regionDag.instToId.at(after));
    };
    EXPECT_FALSE(ordered(beforeRead, signal));
    EXPECT_FALSE(ordered(beforeRead, wait));
}

TEST_F(DAGSchedulerPassTest, GirFenceWindowDoesNotProjectMixedDirectionWarPaths) {
    BasicBlock* other = func->createBasicBlock("other");
    StinkyInstruction* beforeRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/1);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/2);
    StinkyInstruction* afterRead =
        createMovableDsLoad(/*destReg=*/4, /*addrReg=*/304, /*ldsToken=*/3);
    StinkyInstruction* ownerRead = createDsReadB128InBlock(other, arch, 8, 308);
    ownerRead->addSrcReg(StinkyRegister(RegType::LDS, 4, 1));
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/5);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazard ownerWar;
    ownerWar.kind = GirHazardKind::WAR;
    ownerWar.producer = ownerRead;
    ownerWar.consumer = overwrite;
    ownerWar.crossAgent = true;
    ownerWar.gap = 1;
    ownerWar.storage = 6;
    GirFrameHazard beforeWar = ownerWar;
    beforeWar.producer = beforeRead;
    GirFrameHazard afterWar = ownerWar;
    afterWar.producer = afterRead;
    GirFrameHazardAnalysis::Result hazards;
    hazards.hazards = {ownerWar, beforeWar, afterWar};

    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(3);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);
    const auto ordered = [&](StinkyInstruction* before, StinkyInstruction* after) {
        return regionDag.graph[regionDag.instToId.at(before)].contains(
            regionDag.instToId.at(after));
    };
    EXPECT_FALSE(ordered(beforeRead, signal));
    EXPECT_FALSE(ordered(beforeRead, wait));
    EXPECT_FALSE(ordered(signal, afterRead));
    EXPECT_FALSE(ordered(wait, afterRead));
}

// All-path closure is specific to the two physical halves of an all-wave fence. A regular frame
// fence keeps the exact hazard endpoints that elected it and must not absorb another path merely
// because that path has an endpoint in the same static block.
TEST_F(DAGSchedulerPassTest, NonSplitGirFenceKeepsExactOwnerEndpoints) {
    BasicBlock* other = func->createBasicBlock("other");
    StinkyInstruction* priorRead =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/1);
    StinkyInstruction* anchor = createSCmpWritingScc(bb, /*srcSgpr=*/90);
    StinkyInstruction* laterRead =
        createMovableDsLoad(/*destReg=*/4, /*addrReg=*/304, /*ldsToken=*/3);
    StinkyInstruction* overwrite =
        createMovableTensorLoad(other, /*src0Reg=*/40, /*src1Reg=*/48, /*ldsToken=*/1);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazardAnalysis::Result hazards;
    GirFrameHazard owningWar;
    owningWar.kind = GirHazardKind::WAR;
    owningWar.producer = priorRead;
    owningWar.consumer = overwrite;
    owningWar.crossAgent = true;
    owningWar.gap = 1;
    hazards.hazards.push_back(owningWar);

    GirFrameHazard fartherWar = owningWar;
    fartherWar.producer = laterRead;
    hazards.hazards.push_back(fartherWar);

    GirPlanFenceCoverage coverage;
    coverage.byHazard.resize(2);
    coverage.byHazard[0].hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = anchor;
    coverage.byHazard[0].owners.push_back(owner);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);

    const auto ordered = [&](StinkyInstruction* before, StinkyInstruction* after) {
        auto from = regionDag.instToId.find(before);
        auto to = regionDag.instToId.find(after);
        return from != regionDag.instToId.end() && to != regionDag.instToId.end() &&
               regionDag.graph[from->second].contains(to->second);
    };
    EXPECT_TRUE(ordered(priorRead, anchor));
    EXPECT_FALSE(ordered(anchor, laterRead));
}

// A loop-carried pair names this trip's producer and the NEXT trip's consumer, so the whole of
// this trip after the producer precedes that consumer. The in-trip order of the two is therefore
// free, and the window is held by the one forward edge the fence does get.
TEST_F(DAGSchedulerPassTest, LoopCarriedGirHazardPinsTheFenceWithoutASameTripEdge) {
    StinkyInstruction* consumer =
        createMovableDsLoad(/*destReg=*/0, /*addrReg=*/300, /*ldsToken=*/1);
    StinkyInstruction* producer = createMovableTensorLoad(bb, /*s0=*/40, /*s1=*/48, /*ldsToken=*/1);
    auto [signal, wait] = createMovableWorkgroupBarrier(bb, /*ldsToken=*/1);

    std::vector<StinkyInstruction*> region;
    for (IRBase& ir : *bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            region.push_back(cast<StinkyInstruction>(&ir));

    GirFrameHazardAnalysis::Result hazards;
    GirFrameHazard hazard;
    hazard.kind = GirHazardKind::RAW;
    hazard.producer = producer;
    hazard.consumer = consumer;
    hazard.crossAgent = true;
    hazard.gap = 1;
    hazards.hazards.push_back(hazard);

    GirPlanFenceCoverage coverage;
    GirHazardFenceCover cover;
    cover.hasHazardPath = true;
    GirHazardFenceOwner owner;
    owner.anchor = signal;
    cover.owners.push_back(owner);
    coverage.byHazard.push_back(cover);

    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(region);
    addGirFrameEdges(regionDag, hazards, coverage);

    const auto ordered = [&](StinkyInstruction* before, StinkyInstruction* after) {
        auto from = regionDag.instToId.find(before);
        auto to = regionDag.instToId.find(after);
        return from != regionDag.instToId.end() && to != regionDag.instToId.end() &&
               regionDag.graph[from->second].contains(to->second);
    };
    EXPECT_FALSE(ordered(producer, consumer))
        << "the consumer this producer feeds is a trip away, not the one in front of it";
    EXPECT_TRUE(ordered(producer, signal)) << "this trip's fence must follow this trip's producer";
    EXPECT_TRUE(ordered(producer, wait));
    EXPECT_FALSE(ordered(signal, consumer))
        << "that edge names THIS trip's consumer, which the fence does not owe anything to";
    EXPECT_FALSE(ordered(wait, consumer));
}
