// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/EpilogueStoreSinkPass.hpp"

#include <iostream>
#include <optional>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/HWModel.hpp"
#include "stinkytofu/ir/asm/RegisterKey.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/transforms/asm/ExecMaskGrouping.hpp"
#include "stinkytofu/transforms/asm/Gfx1250ReplayGroup.hpp"

#define DEBUG_TYPE "EpilogueStoreSinkPass"

namespace {
using namespace stinkytofu;

// VA_VDST producer — must match InsertWaitAluPass's classification.
static bool bumpsVaVdst(const StinkyInstruction& inst) {
    return isVectorALU(inst) || isTranscendental(inst) || isMatrixInstruction(inst);
}

// Returns true if `store` may legally cross the wait `cand` without perturbing it.
// A store only bumps its own counter; waits on other counters are safe to cross.
static bool isCrossableWait(const StinkyInstruction& store, const StinkyInstruction& cand,
                            bool crossLoadcnt, bool crossAsyncCnt) {
    const auto op = cand.getUnifiedOpcode();
    if (op == GFX::s_wait_loadcnt) return crossLoadcnt;
    if (isGlobalStoreAsyncFromLds(store)) {
        // asynccnt store: may cross storecnt wait when counters are independent.
        if (op == GFX::s_wait_storecnt) return crossAsyncCnt;
    } else {
        // storecnt store: may cross asynccnt wait when counters are independent.
        if (op == GFX::s_wait_asynccnt) return crossAsyncCnt;
    }
    return false;
}

// A memory instruction: one is always an msb-clean successor, and the guarded
// sink never crosses one.
static bool isMemoryInst(const StinkyInstruction& inst) {
    return gfx1250::getReplayGroupKind(inst, gfx1250::ReplayMode::SingleGroup) !=
           gfx1250::ReplayGroupKind::None;
}

// First instruction at or after `it` that emits code; nullptr at block end.
static const StinkyInstruction* nextRealInst(BasicBlock& bb, BasicBlock::iterator it) {
    for (; it != bb.end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst && !isPseudoInst(inst)) return inst;
    }
    return nullptr;
}

// Whether a store needing `storeMsb`, placed right before `next`, avoids the
// gfx1250 XNACK drain: Gfx1250XnackHazardPass drains XCNT when s_set_vgpr_msb
// directly follows a VMEM instruction and is not itself followed by memory.
// InsertVgprMsb puts no setter between the two when `next` is memory (the group
// continues), needs no bank word (SALU, s_wait_*), or is served, under `policy`,
// by the word in force right after the store. Only the store's slots of that
// word are known here, so `next` must use no other. Block end is not clean (the
// next block's head is unknown), nor is an s_set_vgpr_msb already in the stream.
//
// The prediction is conservative: it never calls a spot clean where InsertVgprMsb
// puts a setter, but it can call a spot unclean where none is put, because it
// does not model InsertVgprMsb rewriting the setter in front of the store or the
// slots earlier instructions set. It also reads VGPRs before later passes
// (register allocation when enabled, RegionClone, AsmMovePropagation), so a
// wrong guess costs a drain or a missed move, never correctness: the hazard
// pass runs on the final code.
static bool isMsbCleanSuccessor(const StinkyInstruction* next, const VgprMsbRequirement& storeMsb,
                                VgprMsbPolicy policy) {
    if (next == nullptr || next->getUnifiedOpcode() == GFX::s_set_vgpr_msb) return false;
    if (isMemoryInst(*next)) return true;
    const VgprMsbRequirement nextMsb = requiredVgprMsb(*next);
    if (!nextMsb.needed()) return true;
    VgprMsbTracker tracker(policy);
    tracker.step(storeMsb);
    return (nextMsb.mask & ~storeMsb.mask) == 0 && tracker.satisfies(nextMsb);
}

// Sink one store past following VALU ops; returns whether it moved.
//
// Without msbGuard the store sinks past up to targetValu VALU.
//
// With msbGuard it lands only where its successor is msb-clean, crossing bank
// switches to get there: the furthest clean landing within targetValu VALU, or,
// when its current spot would drain and none is that close, the nearest clean
// landing past targetValu. That escape is unbounded on purpose: delaying a
// store's issue is nearly free, while activation epilogues put 40+ VALU between
// stores, so a cap leaves their drains in place. It never crosses another
// memory instruction, nor an explicit s_set_vgpr_msb (that has a side effect).
// Bottom-up processing then
// turns an interleaved store/VALU sequence into store runs that need no drain.
static bool sinkOneStore(BasicBlock& bb, BasicBlock::iterator storeIt, unsigned targetValu,
                         bool crossLoadcnt, bool crossAsyncCnt,
                         std::optional<VgprMsbPolicy> msbGuard, const StinkyRegister& execReg) {
    if (targetValu == 0) return false;
    StinkyInstruction& store = getStinkyInst(storeIt);

    // Regs the store reads: it may not cross any later writer of them (WAR), which
    // also covers the SGPR SRD advance s_add_u32 sgprSrd*.
    RegKeySet readUnits;
    addSources(readUnits, store);

    const VgprMsbRequirement storeMsb = requiredVgprMsb(store);
    const bool escape =
        msbGuard && !isMsbCleanSuccessor(nextRealInst(bb, std::next(storeIt)), storeMsb, *msbGuard);

    BasicBlock::iterator it = std::next(storeIt);
    BasicBlock::iterator dest = storeIt;  // chosen landing: the store goes right after it
    unsigned valuPassed = 0;
    bool landed = false;  // guard on: a clean landing was found

    while (it != bb.end() && (valuPassed < targetValu || (escape && !landed))) {
        auto* instPtr = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (!instPtr) break;
        StinkyInstruction& cand = *instPtr;

        if (hasSideEffect(cand) && !isCrossableWait(store, cand, crossLoadcnt, crossAsyncCnt))
            break;

        // WAR/WAW: candidate writes a reg the store reads → cannot sink past it.
        if (hasDestSourceOverlap(cand, readUnits)) break;

        if (writesExecReg(cand, execReg)) break;

        if (msbGuard && isMemoryInst(cand)) break;

        // Legal to cross this instruction.
        if (bumpsVaVdst(cand)) ++valuPassed;
        ++it;

        if (!msbGuard) {
            if (valuPassed > 0) dest = std::prev(it);
        } else if (isMsbCleanSuccessor(nextRealInst(bb, it), storeMsb, *msbGuard)) {
            // Within targetValu only a landing past a VALU gains anything.
            const bool gain = valuPassed > 0 || escape;
            if (gain) dest = std::prev(it);
            landed = landed || gain;
            if (valuPassed > targetValu) break;
        }
    }

    if (dest == storeIt) return false;

    // Move the store to just after `dest`.
    BasicBlock::iterator insertPos = std::next(dest);
    bb.removeIR(&store);
    bb.insertIR(insertPos, &store);
    return true;
}

size_t sinkStoresInBlock(BasicBlock& bb, unsigned targetValu, bool crossLoadcnt, bool crossAsyncCnt,
                         std::optional<VgprMsbPolicy> msbGuard, const StinkyRegister& execReg) {
    size_t moved = 0;
    // Snapshot store iterators first: moving one store must not disturb the walk.
    std::vector<BasicBlock::iterator> stores;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst && isVmemTexStore(*inst)) stores.push_back(it);
    }
    // Bottom-up so each store sinks into the slot the one below vacated.
    for (size_t k = 0; k < stores.size(); ++k) {
        const size_t i = stores.size() - 1 - k;
        if (sinkOneStore(bb, stores[i], targetValu, crossLoadcnt, crossAsyncCnt, msbGuard, execReg))
            ++moved;
    }
    return moved;
}

// Pull `store` up to sit right after `anchor` if every inst between is hoppable.
// With msbGuard, not to a spot whose successor is not msb-clean: that trades the
// group for a drain.
static bool groupOneStore(BasicBlock& bb, BasicBlock::iterator anchorIt,
                          BasicBlock::iterator storeIt, bool crossLoadcnt, bool crossAsyncCnt,
                          std::optional<VgprMsbPolicy> msbGuard, const StinkyRegister& execReg) {
    StinkyInstruction& store = getStinkyInst(storeIt);
    RegKeySet readUnits;
    addSources(readUnits, store);

    // Verify the whole span (anchor, store) is hoppable before moving anything.
    for (BasicBlock::iterator it = std::next(anchorIt); it != storeIt; ++it) {
        auto* p = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (!p) return false;
        StinkyInstruction& cand = *p;
        if (hasSideEffect(cand) && !isCrossableWait(store, cand, crossLoadcnt, crossAsyncCnt))
            return false;
        if (hasDestSourceOverlap(cand, readUnits))
            return false;  // WAR: store reads a reg cand writes
        if (writesExecReg(cand, execReg)) return false;
    }

    // Move the store to just after the anchor (before anchor's current next).
    BasicBlock::iterator insertPos = std::next(anchorIt);
    if (insertPos == storeIt) return false;  // already adjacent
    if (msbGuard &&
        !isMsbCleanSuccessor(nextRealInst(bb, insertPos), requiredVgprMsb(store), *msbGuard))
        return false;
    bb.removeIR(&store);
    bb.insertIR(insertPos, &store);
    return true;
}

// Pack stores into groups of up to `maxStoreGroupSize` so one xcnt drain covers each group.
static size_t groupStoresInBlock(BasicBlock& bb, unsigned maxStoreGroupSize, bool crossLoadcnt,
                                 bool crossAsyncCnt, std::optional<VgprMsbPolicy> msbGuard,
                                 const StinkyRegister& execReg) {
    if (maxStoreGroupSize < 2) return 0;
    std::vector<BasicBlock::iterator> stores;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst && isVmemTexStore(*inst)) stores.push_back(it);
    }
    const size_t storeCount = stores.size();
    size_t moved = 0;
    size_t i = 0;
    while (i < storeCount) {
        // stores[i] anchors a group; pull the next (maxStoreGroupSize-1) up behind it.
        BasicBlock::iterator anchor = stores[i];
        size_t g = 1;
        for (; g < maxStoreGroupSize && (i + g) < storeCount; ++g) {
            if (!groupOneStore(bb, anchor, stores[i + g], crossLoadcnt, crossAsyncCnt, msbGuard,
                               execReg))
                break;
            anchor = stores[i + g];  // chain: next store packs behind the one just moved
            ++moved;
        }
        i += g;  // start a fresh group (fresh xcnt) after the packed run
    }
    return moved;
}

class EpilogueStoreSinkPass : public StinkyInstPass {
   public:
    static char ID;
    explicit EpilogueStoreSinkPass(EpilogueStoreSinkOptions options) : options_(options) {}

    const char* getName() const override {
        return "EpilogueStoreSinkPass";
    }

    PassID getPassID() const override {
        return &EpilogueStoreSinkPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        const HWModel& hw = passCtx.getHWModel();
        const bool crossLoadcnt = hw.counters.hasSplitLoadStoreCnt;
        const bool crossAsyncCnt = hw.counters.hasSplitStoreCntAsyncCnt;
        // Without replay protection no drain is emitted, so the guard buys nothing.
        // The guard predicts InsertVgprMsbPass's setters, so it follows its policy.
        std::optional<VgprMsbPolicy> msbGuard;
        if (options_.avoidMsbXcntDrain && passCtx.getAsmCapsConfig().enableXnackReplay)
            msbGuard = vgprMsbPolicyOf(passCtx.getAsmCapsConfig());
        const StinkyRegister execReg = StinkyRegister::getEXECRegister(passCtx.getWavefrontSize());
        for (BasicBlock& bb : func) {
            if (!passCtx.shouldProcessBasicBlock(bb)) continue;
            const size_t moved = sinkStoresInBlock(bb, options_.targetValu, crossLoadcnt,
                                                   crossAsyncCnt, msbGuard, execReg);
            const size_t grouped = groupStoresInBlock(bb, options_.maxStoreGroupSize, crossLoadcnt,
                                                      crossAsyncCnt, msbGuard, execReg);
            PASS_DEBUG(std::cerr << "[EpilogueStoreSinkPass] bb=\"" << bb.getLabel()
                                 << "\" sunk_stores=" << moved << " grouped=" << grouped
                                 << " target=" << options_.targetValu << " crossLoadcnt="
                                 << crossLoadcnt << " crossAsyncCnt=" << crossAsyncCnt
                                 << " msbGuard=" << msbGuard.has_value()
                                 << " maxStoreGroupSize=" << options_.maxStoreGroupSize << "\n");
        }
        return preserveCFGAnalyses();
    }

   private:
    EpilogueStoreSinkOptions options_;
};

char EpilogueStoreSinkPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createEpilogueStoreSinkPass(EpilogueStoreSinkOptions options) {
    return std::make_unique<EpilogueStoreSinkPass>(options);
}
}  // namespace stinkytofu
