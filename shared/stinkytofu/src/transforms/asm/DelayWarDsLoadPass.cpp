// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/DelayWarDsLoadPass.hpp"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

#define DEBUG_TYPE "DelayWarDsLoadPass"

namespace {
using namespace stinkytofu;

/// A load this many WMMAs (or more) behind the last reader of its destination needs no wait
/// that hurts. A WMMA is scaled or not; 4 is the ALU-wait window of the scaled ones.
constexpr long kNearWmmas = 4;

bool anyOverlap(const std::vector<StinkyRegister>& a, const std::vector<StinkyRegister>& b) {
    for (const auto& x : a) {
        if (!x.isRegister()) continue;
        for (const auto& y : b)
            if (y.isRegister() && x.isOverlap(y)) return true;
    }
    return false;
}

/// WMMA count at the last WMMA read of each VGPR, and the VGPRs read as scales.
class LastWmmaRead {
   public:
    void onInstruction(const StinkyInstruction& inst) {
        if (!isMatrixInstruction(inst)) return;
        ++count_;
        const auto& srcs = inst.getSrcRegs();
        for (size_t s = 0; s < srcs.size(); ++s) {
            const StinkyRegister& r = srcs[s];
            if (!r.isRegister() || r.reg.type != RegType::V) continue;
            for (unsigned i = 0; i < r.reg.num; ++i) {
                last_[r.reg.idx + i] = count_;
                // Operands: A, B, accumulator, then the scales.
                if (isMXWMMA(inst) && s >= 3) scales_.insert(r.reg.idx + i);
            }
        }
    }

    /// True if \p load writes a scale operand of a WMMA.
    bool isScale(const StinkyInstruction& load) const {
        for (const auto& r : load.getDestRegs())
            if (r.isRegister() && r.reg.type == RegType::V && scales_.count(r.reg.idx)) return true;
        return false;
    }

    /// WMMAs issued since the last one that reads \p inst's destination; kNearWmmas if none.
    long distance(const StinkyInstruction& inst) const {
        long d = kNearWmmas;
        for (const auto& r : inst.getDestRegs()) {
            if (!r.isRegister() || r.reg.type != RegType::V) continue;
            for (unsigned i = 0; i < r.reg.num; ++i)
                if (auto it = last_.find(r.reg.idx + i); it != last_.end())
                    d = std::min(d, count_ - it->second);
        }
        return d;
    }

   private:
    long count_ = 0;
    std::unordered_map<unsigned, long> last_;
    std::unordered_set<unsigned> scales_;
};

class DelayWarDsLoadPass : public StinkyInstPass {
   public:
    static char ID;

    explicit DelayWarDsLoadPass(int delayWmmas) : delay_(delayWmmas) {}

    const char* getName() const override {
        return "DelayWarDsLoadPass";
    }

    PassID getPassID() const override {
        return &DelayWarDsLoadPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        if (delay_ <= 0) return preserveCFGAnalyses();
        LastWmmaRead reads;
        // The first sweep only collects the reads, so the second one starts with the state at
        // the end of the loop: what the loop head sees on every trip but the first.
        for (BasicBlock& bb : func)
            if (passCtx.shouldProcessBasicBlock(bb)) forEachInst(bb, reads);

        int moved = 0;
        for (BasicBlock& bb : func) {
            if (!passCtx.shouldProcessBasicBlock(bb)) continue;
            // Pick the loads on the scheduled order, then move them: a moved load is not seen
            // again. The scale loads of both operands stay together: when one has to move, the
            // others of its window move too.
            std::vector<StinkyInstruction*> toMove, scales;
            bool scaleNear = false;
            const auto closeWindow = [&] {
                if (scaleNear) toMove.insert(toMove.end(), scales.begin(), scales.end());
                scales.clear();
                scaleNear = false;
            };
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr) continue;
                if (isDSRead(*inst)) {
                    const bool isNear = reads.distance(*inst) < kNearWmmas;
                    if (reads.isScale(*inst)) {
                        scales.push_back(inst);
                        scaleNear |= isNear;
                    } else if (isNear) {
                        toMove.push_back(inst);
                    }
                } else if (isMatrixInstruction(*inst)) {
                    closeWindow();
                }
                reads.onInstruction(*inst);
            }
            closeWindow();
            for (StinkyInstruction* load : toMove)
                if (StinkyInstruction* pos = findPlace(bb, *load)) {
                    bb.removeIR(load);
                    bb.insertIR(BasicBlock::iterator(pos), load);
                    ++moved;
                }
        }
        PASS_DEBUG(std::cerr << "[DelayWarDsLoadPass] " << moved << " ds_load(s) moved\n");
        return preserveCFGAnalyses();
    }

   private:
    static void forEachInst(BasicBlock& bb, LastWmmaRead& reads) {
        for (IRBase& node : bb)
            if (auto* inst = dyn_cast<StinkyInstruction>(&node)) reads.onInstruction(*inst);
    }

    /// The WMMA \p load moves in front of, nullptr when something on the way forbids the move.
    StinkyInstruction* findPlace(BasicBlock& bb, const StinkyInstruction& load) const {
        int wmmas = 0;
        for (auto it = std::next(BasicBlock::iterator(const_cast<StinkyInstruction*>(&load)));
             it != bb.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            if (isMatrixInstruction(*inst) && wmmas++ == delay_) return inst;
            if (isLabel(*inst) || isBranch(*inst) || isBarrier(*inst) || isTensorOp(*inst) ||
                isDSWrite(*inst) || isDSAtomic(*inst) || writesExec(*inst))
                return nullptr;
            // A wait already in place counts the loads in front of it. There is none here when
            // StinkyTofu inserts the waits: it does that after this pass.
            if (isWaitCnt(*inst) || inst->is(InstFlag::IF_WaitTensorCnt)) return nullptr;
            if (anyOverlap(inst->getSrcRegs(), load.getDestRegs()) ||
                anyOverlap(inst->getDestRegs(), load.getDestRegs()) ||
                anyOverlap(inst->getDestRegs(), load.getSrcRegs()))
                return nullptr;
        }
        return nullptr;
    }

    int delay_;
};

char DelayWarDsLoadPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createDelayWarDsLoadPass(int delayWmmas) {
    return std::make_unique<DelayWarDsLoadPass>(delayWmmas);
}
}  // namespace stinkytofu
