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
#include "stinkytofu/transforms/asm/InsertClusterBarrierPass.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/asm/ScalarBranchFacts.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/AsmTargetRegisters.hpp"
#include "stinkytofu/ir/asm/AsmSetSymbolMap.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/support/OptimizationRemark.hpp"
#include "stinkytofu/transforms/asm/EstimateAsmCyclesPass.hpp"
#include "stinkytofu/transforms/asm/InsertClusterBarrierPassTestSupport.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterBudget.hpp"

// Enable with StinkyTofuDebugPass: "InsertClusterBarrierPass" in YAML, or
// PassManagerDebugConfig::addDebugOnly("InsertClusterBarrierPass").
#define DEBUG_TYPE "InsertClusterBarrierPass"

namespace stinkytofu {
namespace {

constexpr int kClusterBarrierId = -3;
constexpr int kWorkgroupBarrierId = -1;
constexpr const char* kSkipLabelPrefix = "label_skipCBPreSignal_";
/// Appended to the original loop-head name. Wave 0's latch targets this, so
/// later trips do not re-run the entrance check. RegionClonePass recognizes
/// the same suffix when it decides where the loop ends.
constexpr const char* kWave0HeadSuffix = "_CBWave0";
constexpr const char* kWaveNzLabelInfix = "_CBWaveNz_";
constexpr const char* kSkipLabelPrefixLCL = "label_skipCBPreSignal_LCL_";
constexpr const char* kDrainBypassLabelSuffix = "_skipCBWait";
constexpr const char* kWaveIdxSymbol = "sgprWaveIdx";
constexpr const char* kLoopCounterLSymbol = "sgprLoopCounterL";
constexpr const char* kGSU1LabelName = "label_GSU_1";
constexpr const char* kOpenLoopLabelName = "label_openLoopL";
constexpr const char* kTailLoopMarker = "Tail Loop";

/// Ceiling on how far ahead of its wait the signal may end up after climbing
/// out of a live SCC range. The climb has to clear the whole range, so its cost
/// is the length of that range, not a constant; past this ceiling it buys
/// correctness at more overlap than it is worth. The anchor then drops below
/// the range instead, which lands it closer than the configured Rule 3 signal
/// lead rather than further away.
constexpr int kRule3SignalMaxLeadCycles = 900;
// ReduceClusterBarrierPerLoop coalesces the Rule 3 triggers of one loop into one handshake per
// this many estimated cycles of loop body (EstimateAsmCyclesPerInstructionAnalysis), and picks
// which triggers get one by signal lead and spacing; see selectReducedHandshakeTriggers.
constexpr uint32_t kReducedClusterBarrierIntervalCycles = 2000;

/// Segment edges one handshake may climb across when its own segment is too
/// short to hold the configured Rule 3 signal lead. One hop reaches the
/// previous segment of a pipelined loop body, which leaves exactly one signal
/// in flight and so costs one compensating pair around the loop; more hops
/// would need per-edge accounting for no extra overlap.
constexpr int kMaxSegmentHops = 1;

/// The number a label this pass named ends with, if any.
std::optional<uint32_t> labelNumberOf(std::string_view label) {
    if (!label.starts_with(kSkipLabelPrefix) &&
        label.find(kWaveNzLabelInfix) == std::string_view::npos)
        return std::nullopt;
    const std::string_view digits = label.substr(label.rfind('_') + 1);
    uint32_t number = 0;
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), number);
    if (ec != std::errc{} || end != digits.data() + digits.size()) return std::nullopt;
    return number;
}

/// Numbers the labels one run of the pass inserts, so the same input always
/// gets the same assembly text. Numbering starts past every number already in
/// the function, so a second run cannot reuse a name from the first. A name
/// only has to be unique within the function: each kernel is assembled on its
/// own, as the fixed names the generator emits (label_GSU_1) assume.
class LabelCounter {
   public:
    explicit LabelCounter(Function& func) {
        for (BasicBlock& bb : func) {
            note(bb.getLabel());
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr) continue;
                if (const auto* labelData = inst->getModifier<LabelData>()) note(labelData->label);
            }
        }
    }

    std::string next() {
        return std::to_string(next_++);
    }

   private:
    void note(std::string_view label) {
        if (const auto number = labelNumberOf(label))
            next_ = std::max(next_, uint64_t{*number} + 1);
    }

    uint64_t next_ = 0;
};

/// An SGPR identified only by its `.set` symbol. The index is a placeholder
/// that names a real register, so `resolveSymbolicOperands` at the end of `run`
/// replaces it before any consumer keys on it.
StinkyRegister makeSymbolicSgpr(const std::string& symbolicName) {
    StinkyRegister reg(RegType::S, /*regIdx=*/0u, /*regNum=*/1u);
    reg.setSymbolicName(symbolicName);
    return reg;
}

bool isBarrierWithLiteralId(const StinkyInstruction& inst, bool wantSignal, int id,
                            bool rejectMemToken) {
    if (wantSignal ? !isBarrierSignal(inst) : !isBarrierWait(inst)) return false;
    if (rejectMemToken && inst.getModifier<MemTokenData>() != nullptr) return false;
    const auto& srcs = inst.getSrcRegs();
    return !srcs.empty() && srcs[0].dataType == StinkyRegister::Type::LiteralInt &&
           srcs[0].getLiteralInt() == id;
}

bool isWorkgroupBarrierWait(const StinkyInstruction& inst) {
    return isBarrierWithLiteralId(inst, /*wantSignal=*/false, kWorkgroupBarrierId,
                                  /*rejectMemToken=*/false);
}

bool isWorkgroupBarrierSignal(const StinkyInstruction& inst) {
    return isBarrierWithLiteralId(inst, /*wantSignal=*/true, kWorkgroupBarrierId,
                                  /*rejectMemToken=*/false);
}

bool isClusterBarrierWait(const StinkyInstruction& inst) {
    // Memory tokens select LDS dependencies; the physical barrier ID still
    // identifies a cluster rendezvous. Explicit typed waits must remain hard
    // stops and count toward cluster-token balance and idempotency.
    return isBarrierWithLiteralId(inst, /*wantSignal=*/false, kClusterBarrierId,
                                  /*rejectMemToken=*/false);
}

bool isClusterBarrierSignal(const StinkyInstruction& inst) {
    return isBarrierWithLiteralId(inst, /*wantSignal=*/true, kClusterBarrierId,
                                  /*rejectMemToken=*/false);
}

bool isSegmentBoundary(const StinkyInstruction& inst) {
    return isLabel(inst) || isBranch(inst) || isCall(inst);
}

StinkyInstruction* findPrecedingWorkgroupBarrierSignalInSegment(BasicBlock::iterator segBegin,
                                                                StinkyInstruction* anchor) {
    auto it = BasicBlock::iterator(anchor);
    while (it != segBegin) {
        --it;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (isSegmentBoundary(*inst)) return nullptr;
        if (isWorkgroupBarrierSignal(*inst)) return inst;
    }
    return nullptr;
}

// SCC is written and read both through the descriptor flags and, once the DAG
// scheduler has made the dependency explicit, as an ordinary operand. Check for
// both.
bool writesScc(const StinkyInstruction& inst) {
    if (inst.is(InstFlag::IF_ImplicitWriteSCC)) return true;
    for (const auto& dst : inst.getDestRegs()) {
        if (dst.isRegister() && dst.reg.type == RegType::SCC) return true;
    }
    return false;
}

bool readsScc(const StinkyInstruction& inst) {
    if (inst.is(InstFlag::IF_ImplicitReadSCC)) return true;
    for (const auto& src : inst.getSrcRegs()) {
        if (src.isRegister() && src.reg.type == RegType::SCC) return true;
    }
    return false;
}

/// Is SCC live at the program point in front of \p at, i.e. does anything
/// reachable from there read it before something rewrites it? Forward walk,
/// backward question: the name says which point the answer is about, not which
/// way the walk goes.
///
/// No CFG exists yet, so the walk resolves branches against the labels in the
/// block and follows both edges. What it cannot see through -- an unresolvable
/// target, a call -- reads as live, since only a `false` here is permission to
/// clobber SCC. See docs/developer/cluster-barrier.md
/// ("SCC").
bool isSccLiveIn(StinkyInstruction* at) {
    BasicBlock* parent = at->getParent();
    if (parent == nullptr) return true;

    // Built on the first branch the walk meets rather than up front, so the
    // common case -- an SCC access within a few instructions -- pays nothing for
    // it.
    std::unordered_map<std::string, StinkyInstruction*> labels;
    bool labelsBuilt = false;
    auto branchTarget = [&](const StinkyInstruction& branch) -> StinkyInstruction* {
        const std::string target = getBranchTarget(branch);
        if (target.empty()) return nullptr;
        if (!labelsBuilt) {
            labelsBuilt = true;
            for (auto it = parent->begin(); it != parent->end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || !isLabel(*inst)) continue;
                if (const auto* data = inst->getModifier<LabelData>())
                    labels.emplace(data->label, inst);
            }
        }
        auto found = labels.find(target);
        return (found == labels.end()) ? nullptr : found->second;
    };

    std::vector<BasicBlock::iterator> paths{BasicBlock::iterator(at)};
    std::unordered_set<const IRBase*> walked;
    while (!paths.empty()) {
        auto it = paths.back();
        paths.pop_back();
        for (; it != parent->end(); ++it) {
            // A point already walked answers the same from here on, whichever path
            // arrived. This is also what ends the walk around a back edge.
            if (!walked.insert(it.getNodePtr()).second) break;
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            if (readsScc(*inst)) return true;
            if (writesScc(*inst)) break;
            if (isCall(*inst)) return true;
            if (isEndOfFunction(*inst)) break;
            if (!isBranch(*inst)) continue;
            StinkyInstruction* target = branchTarget(*inst);
            if (target == nullptr) return true;
            paths.push_back(BasicBlock::iterator(target));
            // Nothing falls through an unconditional branch, so the code below it is
            // not on this path at all.
            if (isUnconditionalBranch(*inst)) break;
        }
    }
    return false;
}

bool touchesSgpr(const StinkyRegister& reg, uint32_t index) {
    return reg.isRegister() && !reg.isVirtualReg() && reg.reg.type == RegType::S &&
           index >= reg.reg.idx && index < reg.reg.idx + std::max<uint16_t>(1, reg.reg.num);
}

/// Physical SGPR liveness at the insertion point. This mirrors the conservative SCC walk above:
/// an unresolved branch or call keeps the register live, and the first write kills the old value.
bool isSgprLiveIn(StinkyInstruction* at, uint32_t index) {
    BasicBlock* parent = at->getParent();
    if (parent == nullptr) return true;

    std::unordered_map<std::string, StinkyInstruction*> labels;
    bool labelsBuilt = false;
    auto branchTarget = [&](const StinkyInstruction& branch) -> StinkyInstruction* {
        const std::string target = getBranchTarget(branch);
        if (target.empty()) return nullptr;
        if (!labelsBuilt) {
            labelsBuilt = true;
            for (auto it = parent->begin(); it != parent->end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || !isLabel(*inst)) continue;
                if (const auto* data = inst->getModifier<LabelData>())
                    labels.emplace(data->label, inst);
            }
        }
        auto found = labels.find(target);
        return (found == labels.end()) ? nullptr : found->second;
    };
    auto reads = [&](const StinkyInstruction& inst) {
        return std::any_of(inst.getSrcRegs().begin(), inst.getSrcRegs().end(),
                           [&](const StinkyRegister& reg) { return touchesSgpr(reg, index); });
    };
    auto writes = [&](const StinkyInstruction& inst) {
        return std::any_of(inst.getDestRegs().begin(), inst.getDestRegs().end(),
                           [&](const StinkyRegister& reg) { return touchesSgpr(reg, index); });
    };

    std::vector<BasicBlock::iterator> paths{BasicBlock::iterator(at)};
    std::unordered_set<const IRBase*> walked;
    while (!paths.empty()) {
        auto it = paths.back();
        paths.pop_back();
        for (; it != parent->end(); ++it) {
            if (!walked.insert(it.getNodePtr()).second) break;
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            if (reads(*inst)) return true;
            if (writes(*inst)) break;
            if (isCall(*inst)) return true;
            if (isEndOfFunction(*inst)) break;
            if (!isBranch(*inst)) continue;
            StinkyInstruction* target = branchTarget(*inst);
            if (target == nullptr) return true;
            paths.push_back(BasicBlock::iterator(target));
            if (isUnconditionalBranch(*inst)) break;
        }
    }
    return false;
}

StinkyRegister allocateTemporarySgpr(StinkyInstruction* anchor) {
    BasicBlock* block = anchor == nullptr ? nullptr : anchor->getParent();
    Function* function = block == nullptr ? nullptr : block->getParent();
    if (function == nullptr)
        STINKY_UNREACHABLE("cluster barrier SCC spill has no containing function");

    AsmTargetRegisters target = AsmTargetRegisters::forFunction(*function);
    const uint32_t limit = target.indexCount(RegType::S);
    const uint32_t used = std::min(limit, highestRegisterCount(*function, RegType::S));
    std::unordered_map<std::string, int64_t> symbols;
    collectAsmSetSymbolValues(*function, symbols);
    std::unordered_set<uint32_t> reserved;
    for (const char* name : {kWaveIdxSymbol, kLoopCounterLSymbol}) {
        auto found = symbols.find(name);
        if (found != symbols.end() && found->second >= 0 &&
            static_cast<uint64_t>(found->second) < limit)
            reserved.insert(static_cast<uint32_t>(found->second));
    }

    // Prefer a hole inside the producer's declared range, so the common case changes no metadata.
    for (uint32_t index = 0; index < used; ++index)
        if (!reserved.count(index) && !isSgprLiveIn(anchor, index))
            return StinkyRegister("s", index, 1);
    // Pressure can require one additional SGPR. Signature refresh accounts for it at emission.
    for (uint32_t index = used; index < limit; ++index)
        if (!reserved.count(index) && !isSgprLiveIn(anchor, index))
            return StinkyRegister("s", index, 1);
    STINKY_UNREACHABLE("cluster barrier SCC spill has no temporary SGPR");
}

/// First spot below a live SCC range that the handshake may be planted at, or
/// null when the range leaves none. What comes back is an anchor -- the
/// instruction the handshake goes in *front* of -- which is the SCC clobber
/// only when the clobber directly follows the range's last reader.
///
/// The stops below are where the *signal* may not go, which is not where an SCC
/// range ends, so they are deliberately not the stops isSccLiveIn uses. The one
/// exception steps over the exit branch that holds a loop body's range open,
/// whose fall-through is the side the wait is on. See
/// docs/developer/cluster-barrier.md ("SCC").
StinkyInstruction* findSccDeadAnchorBelow(StinkyInstruction* from, const IRBase* limit) {
    BasicBlock* parent = from->getParent();
    if (parent == nullptr) return nullptr;
    for (auto it = BasicBlock::iterator(from); it != parent->end(); ++it) {
        if (it.getNodePtr() == limit) return nullptr;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (isSegmentBoundary(*inst)) {
            if (readsScc(*inst) && isConditionalBranch(*inst)) continue;
            return nullptr;
        }
        if (isClusterBarrierWait(*inst)) return nullptr;
        if (isWorkgroupBarrierSignal(*inst) || isWorkgroupBarrierWait(*inst)) continue;
        if (!isSccLiveIn(inst)) return inst;
    }
    return nullptr;
}

StinkyInstruction* findFirstTensorLoadBetween(BasicBlock::iterator start,
                                              BasicBlock::iterator endExclusive) {
    for (auto it = start; it != endExclusive; ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (isTensorLoad(*inst)) return inst;
    }
    return nullptr;
}

StinkyInstruction* findPrecedingWorkgroupBarrierWaitBetween(BasicBlock::iterator boundary,
                                                            StinkyInstruction* anchor) {
    auto it = BasicBlock::iterator(anchor);
    while (it != boundary) {
        --it;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (isWorkgroupBarrierWait(*inst)) return inst;
    }
    return nullptr;
}

StinkyInstruction* firstRealInstAfter(StinkyInstruction* anchor) {
    BasicBlock* parent = anchor->getParent();
    if (parent == nullptr) return nullptr;
    for (auto it = std::next(BasicBlock::iterator(anchor)); it != parent->end(); ++it) {
        auto* next = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (next == nullptr || isPseudoInst(next)) continue;
        return next;
    }
    return nullptr;
}

/// Lift a cluster-signal insertion point above the `s_wait_dscnt` run right in
/// front of \p anchor. StinkyWaitCntInsertionPass parked those drains for the
/// instruction at \p anchor, not for the signal, so the signal goes first and
/// the drain stays next to its consumer. Only `s_wait_dscnt` is stepped over:
/// it neither reads nor writes SCC, so the gate's `s_cmp` keeps the SCC state
/// the anchor was chosen for, and stopping at anything else (a label included)
/// keeps the signal on the same side of every branch target and barrier.
IRBase* hoistSignalAboveLeadingDsCntWaits(IRBase* anchor) {
    if (anchor == nullptr) return anchor;
    auto* anchorInst = dyn_cast<StinkyInstruction>(anchor);
    if (anchorInst == nullptr || anchorInst->getParent() == nullptr) return anchor;
    BasicBlock* parent = anchorInst->getParent();
    IRBase* hoisted = anchor;
    auto it = BasicBlock::iterator(anchorInst);
    while (it != parent->begin()) {
        --it;
        auto* prev = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (prev == nullptr || prev->getUnifiedOpcode() != GFX::s_wait_dscnt) break;
        hoisted = prev;
    }
    return hoisted;
}

void insertSccSaveBefore(IRBase* anchor, const StinkyRegister& spill, AsmIRBuilder& irBuilder,
                         GfxArchID archId) {
    const HwInstDesc* cselectDesc = getMCIDByUOp(GFX::s_cselect_b32, archId);
    assert(cselectDesc && "SCC-preservation opcode is not supported on this architecture");
    StinkyInstruction* save = irBuilder.create(cselectDesc, anchor);
    save->addDestReg(spill);
    save->addSrcReg(StinkyRegister(1));
    save->addSrcReg(StinkyRegister(0));
    save->addSrcReg(StinkyRegister::getSCCRegister());
    save->addModifier<CommentData>(CommentData{"preserve SCC across cluster signal"});
}

void insertSccRestoreBefore(IRBase* anchor, const StinkyRegister& spill, AsmIRBuilder& irBuilder,
                            GfxArchID archId) {
    const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
    assert(cmpDesc && "SCC-restoration opcode is not supported on this architecture");
    StinkyInstruction* restore = irBuilder.create(cmpDesc, anchor);
    restore->addDestReg(StinkyRegister::getSCCRegister());
    restore->addSrcReg(spill);
    restore->addSrcReg(StinkyRegister(1));
    restore->addModifier<CommentData>(CommentData{"restore SCC after cluster signal"});
}

/// The signal goes above the `s_wait_dscnt` run in front of \p anchor.
void insertClusterBarrierSignalOnlyBefore(IRBase* anchor, AsmIRBuilder& irBuilder, GfxArchID archId,
                                          LabelCounter& counter, bool preserveLiveScc = true) {
    anchor = hoistSignalAboveLeadingDsCntWaits(anchor);
    const std::string labelName = kSkipLabelPrefix + counter.next();
    auto* anchorInst = dyn_cast<StinkyInstruction>(anchor);
    const bool preserveScc = preserveLiveScc && anchorInst != nullptr && isSccLiveIn(anchorInst);

    const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
    const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_cbranch_scc0, archId);
    const HwInstDesc* signalDesc = getMCIDByUOp(GFX::s_barrier_signal, archId);
    assert(cmpDesc && brDesc && signalDesc &&
           "Cluster-barrier opcodes are not supported on this architecture");

    const StinkyRegister spill = preserveScc ? allocateTemporarySgpr(anchorInst) : StinkyRegister{};
    if (preserveScc) insertSccSaveBefore(anchor, spill, irBuilder, archId);

    StinkyInstruction* cmpInst = irBuilder.create(cmpDesc, anchor);
    // Implicit-operand legalisation has already run, so declare the SCC write
    // that the branch below depends on.
    cmpInst->addDestReg(StinkyRegister::getSCCRegister());
    cmpInst->addSrcReg(makeSymbolicSgpr(kWaveIdxSymbol));
    cmpInst->addSrcReg(StinkyRegister(0));
    cmpInst->addModifier<CommentData>(CommentData{"Check for waveID 0"});

    StinkyInstruction* brInst = irBuilder.create(brDesc, anchor);
    brInst->addSrcReg(StinkyRegister(labelName));
    brInst->addModifier<LabelData>(LabelData{labelName});
    brInst->addModifier<CommentData>(CommentData{"Execute cluster barrier signal for waveID 0"});

    StinkyInstruction* signalInst = irBuilder.create(signalDesc, anchor);
    signalInst->addSrcReg(StinkyRegister(kClusterBarrierId));
    signalInst->addModifier<CommentData>(CommentData{"cluster_barrier signal"});

    static const HwInstDesc labelMCID{
        GFX::LABEL, GFX::LABEL, 0, 0, 0, 0, "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
    StinkyInstruction* lblInst = irBuilder.create(&labelMCID, anchor);
    lblInst->addModifier<LabelData>(LabelData{labelName, /*alignment=*/1});

    if (preserveScc) insertSccRestoreBefore(anchor, spill, irBuilder, archId);
}

/// `s_barrier_signal -3` alone. Used when the wave-0 check already happened at
/// the loop entrance, so this site must not clobber SCC again. The signal goes
/// above the `s_wait_dscnt` run in front of \p anchor.
void insertBareClusterBarrierSignalBefore(IRBase* anchor, AsmIRBuilder& irBuilder,
                                          GfxArchID archId) {
    const HwInstDesc* signalDesc = getMCIDByUOp(GFX::s_barrier_signal, archId);
    assert(signalDesc && "Cluster-barrier signal opcode is not supported on this architecture");
    anchor = hoistSignalAboveLeadingDsCntWaits(anchor);
    StinkyInstruction* signalInst = irBuilder.create(signalDesc, anchor);
    signalInst->addSrcReg(StinkyRegister(kClusterBarrierId));
    signalInst->addModifier<CommentData>(CommentData{"cluster_barrier signal"});
}

std::pair<StinkyInstruction*, StinkyInstruction*> insertWorkgroupBarrierSyncBefore(
    IRBase* anchor, AsmIRBuilder& irBuilder, GfxArchID archId) {
    const HwInstDesc* signalDesc = getMCIDByUOp(GFX::s_barrier_signal, archId);
    const HwInstDesc* waitDesc = getMCIDByUOp(GFX::s_barrier_wait, archId);
    assert(signalDesc && waitDesc &&
           "Workgroup-barrier opcodes are not supported on this architecture");

    StinkyInstruction* signalInst = irBuilder.create(signalDesc, anchor);
    signalInst->addSrcReg(StinkyRegister(kWorkgroupBarrierId));

    StinkyInstruction* waitInst = irBuilder.create(waitDesc, anchor);
    waitInst->addSrcReg(StinkyRegister(kWorkgroupBarrierId));
    waitInst->addModifier<CommentData>(CommentData{"sync workgroup before cluster signal"});
    return {signalInst, waitInst};
}

void insertRule1ClusterBarrierSignalBefore(IRBase* anchor, AsmIRBuilder& irBuilder,
                                           GfxArchID archId, LabelCounter& counter) {
    const std::string lclLabelName = std::string(kSkipLabelPrefixLCL) + counter.next();
    auto* anchorInst = dyn_cast<StinkyInstruction>(anchor);
    const bool preserveScc = anchorInst != nullptr && isSccLiveIn(anchorInst);

    const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
    const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_cbranch_scc1, archId);
    assert(cmpDesc && brDesc && "LoopCounterL gate opcodes are not supported on this architecture");

    const StinkyRegister spill = preserveScc ? allocateTemporarySgpr(anchorInst) : StinkyRegister{};
    if (preserveScc) insertSccSaveBefore(anchor, spill, irBuilder, archId);

    StinkyInstruction* cmpInst = irBuilder.create(cmpDesc, anchor);
    // Implicit-operand legalisation has already run, so declare the SCC write
    // that the branch below depends on.
    cmpInst->addDestReg(StinkyRegister::getSCCRegister());
    cmpInst->addSrcReg(makeSymbolicSgpr(kLoopCounterLSymbol));
    cmpInst->addSrcReg(StinkyRegister(0));
    cmpInst->addModifier<CommentData>(CommentData{"gate: only signal when LoopCounterL != 0"});

    StinkyInstruction* brInst = irBuilder.create(brDesc, anchor);
    brInst->addSrcReg(StinkyRegister(lclLabelName));
    brInst->addModifier<LabelData>(LabelData{lclLabelName});
    brInst->addModifier<CommentData>(CommentData{"skip cluster barrier when LoopCounterL == 0"});

    insertWorkgroupBarrierSyncBefore(anchor, irBuilder, archId);
    // The outer Rule 1 gate already owns SCC preservation for the complete nested handshake.
    insertClusterBarrierSignalOnlyBefore(anchor, irBuilder, archId, counter,
                                         /*preserveLiveScc=*/false);

    static const HwInstDesc labelMCID{
        GFX::LABEL, GFX::LABEL, 0, 0, 0, 0, "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
    StinkyInstruction* lclLblInst = irBuilder.create(&labelMCID, anchor);
    lclLblInst->addModifier<LabelData>(LabelData{lclLabelName, /*alignment=*/1});
    if (preserveScc) insertSccRestoreBefore(anchor, spill, irBuilder, archId);
}

void insertClusterBarrierWaitBefore(IRBase* anchor, const char* comment, AsmIRBuilder& irBuilder,
                                    GfxArchID archId) {
    const HwInstDesc* waitDesc = getMCIDByUOp(GFX::s_barrier_wait, archId);
    assert(waitDesc && "Cluster-barrier wait opcode is not supported on this architecture");
    StinkyInstruction* waitInst = irBuilder.create(waitDesc, anchor);
    waitInst->addSrcReg(StinkyRegister(kClusterBarrierId));
    waitInst->addModifier<CommentData>(CommentData{comment});
}

/// WaveIdx-gated cluster signal at \p signalAnchor, then wait at \p waitAnchor
/// (the trigger).
void insertRule3HandshakeBefore(IRBase* signalAnchor, IRBase* waitAnchor, AsmIRBuilder& irBuilder,
                                GfxArchID archId, LabelCounter& counter) {
    insertClusterBarrierSignalOnlyBefore(signalAnchor, irBuilder, archId, counter);
    insertClusterBarrierWaitBefore(waitAnchor, "cluster barrier wait", irBuilder, archId);
}

/// `s_wait_tensorcnt 0`: every outstanding tensor load is retired. A second run
/// of this pass finds that wait sitting where it would insert another.
bool isFullTensorDrain(const StinkyInstruction& inst) {
    if (!inst.is(InstFlag::IF_WaitTensorCnt)) return false;
    const auto* data = inst.getModifier<SWaitTensorCntData>();
    return data != nullptr && data->tlcnt == 0;
}

/// Emit `s_wait_tensorcnt 0` immediately before \p anchor (the instruction
/// right after a cooperative `tensor_load_to_lds` group). Under PGR>=2 the
/// cooperative load is async and produced by a PEER wave, so the consumer's own
/// tensor counter cannot order it. Draining right after the load issues makes
/// the broadcast coherent before the back edge, so the publishing workgroup
/// barrier at the next loop head orders it for the consuming waves. Matches
/// PGR1's per-iteration drain.
void insertProducerTensorDrainBefore(IRBase* anchor, AsmIRBuilder& irBuilder, GfxArchID archId) {
    const HwInstDesc* waitDesc = getMCIDByUOp(GFX::s_wait_tensorcnt, archId);
    assert(waitDesc && "s_wait_tensorcnt opcode is not supported on this architecture");
    StinkyInstruction* w = irBuilder.create(waitDesc, anchor);
    w->addSrcReg(StinkyRegister(0));
    SWaitTensorCntData d;
    d.tlcnt = 0;
    w->addModifier<SWaitTensorCntData>(d);
    w->addModifier<CommentData>(
        CommentData{"retire cooperative tensor_load_to_lds before back-edge "
                    "(PGR>=2 coherence)"});
}

bool isLabelNamed(const StinkyInstruction& inst, const char* name) {
    if (!isLabel(inst)) return false;
    const auto* labelData = inst.getModifier<LabelData>();
    return labelData != nullptr && labelData->label == name;
}

bool isKernelLabelForPreLoopClimb(const StinkyInstruction& inst) {
    if (!isLabel(inst)) return false;
    const auto* labelData = inst.getModifier<LabelData>();
    if (labelData == nullptr) return true;
    return labelData->label.find("skipCB") == std::string::npos;
}

bool isTextblockContaining(IRBase* ir, const char* marker) {
    auto* directive = dyn_cast<AsmDirective>(ir);
    return directive != nullptr && directive->kind == AsmDirectiveKind::TEXTBLOCK &&
           directive->value.find(marker) != std::string::npos;
}

bool isFollowedByClusterBarrierHandshakeOrSignal(StinkyInstruction* anchor) {
    StinkyInstruction* next = firstRealInstAfter(anchor);
    if (next == nullptr) return false;
    if (isClusterBarrierWait(*next)) return true;
    if (next->getUnifiedOpcode() != GFX::s_cmp_eq_u32) return false;
    const auto& srcs = next->getSrcRegs();
    if (srcs.empty()) return false;
    const std::string& sym = srcs[0].getSymbolicName();
    return sym == kWaveIdxSymbol || sym == kLoopCounterLSymbol;
}

/// Scan only within the hard stop's segment and before the wait being led.
/// A later WG pair cannot anchor an earlier signal, and labels/branches/calls
/// end the straight-line proof even though labels are pseudo instructions.
IRBase* anchorAfterWorkgroupBarrierPair(StinkyInstruction* wgSignal, IRBase* defaultAnchor,
                                        const IRBase* limit) {
    BasicBlock* parent = wgSignal->getParent();
    if (parent == nullptr) return defaultAnchor;
    for (auto it = std::next(BasicBlock::iterator(wgSignal)); it != parent->end(); ++it) {
        if (it.getNodePtr() == limit) break;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst != nullptr && isSegmentBoundary(*inst)) break;
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (isWorkgroupBarrierSignal(*inst)) break;
        if (!isWorkgroupBarrierWait(*inst)) continue;
        for (auto after = std::next(it); after != parent->end(); ++after) {
            if (after.getNodePtr() == limit) break;
            auto* next = dyn_cast<StinkyInstruction>(after.getNodePtr());
            if (next != nullptr && isSegmentBoundary(*next)) break;
            if (next == nullptr || isPseudoInst(next)) continue;
            return next;
        }
        break;
    }
    return defaultAnchor;
}

/// Find a complete earlier WG pair after the previous cluster wait. Missing or
/// out-of-bounds pairs leave the signal co-located with its own wait.
IRBase* anchorAfterWorkgroupBarrierFollowing(StinkyInstruction* afterWait, IRBase* defaultAnchor,
                                             const IRBase* limit) {
    BasicBlock* parent = afterWait->getParent();
    if (parent == nullptr) return defaultAnchor;
    for (auto it = std::next(BasicBlock::iterator(afterWait)); it != parent->end(); ++it) {
        if (it.getNodePtr() == limit) break;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst != nullptr && isSegmentBoundary(*inst)) break;
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (!isWorkgroupBarrierSignal(*inst)) continue;
        return anchorAfterWorkgroupBarrierPair(inst, defaultAnchor, limit);
    }
    return defaultAnchor;
}

/// The two below bound the segment holding \p pos as a half-open range, the way
/// begin() and end() do: a boundary belongs to neither of the segments it
/// separates, so the first instruction of one is just past the boundary above
/// it, and the boundary below is one past the last.
///
/// First instruction of the segment holding \p pos.
BasicBlock::iterator segmentBegin(BasicBlock::iterator pos, BasicBlock::iterator bbBegin) {
    auto it = pos;
    while (it != bbBegin) {
        --it;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst != nullptr && isSegmentBoundary(*inst)) return std::next(it);
    }
    return bbBegin;
}

/// The boundary that closes the segment holding \p pos, i.e. one past its last
/// instruction. Used as the forward limit for SCC queries about an anchor that
/// climbed into an earlier segment, where the wait anchor sits above rather
/// than below.
const IRBase* segmentEnd(BasicBlock::iterator pos, BasicBlock::iterator bbEnd) {
    for (auto it = pos; it != bbEnd; ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst != nullptr && isSegmentBoundary(*inst)) return it.getNodePtr();
    }
    return nullptr;
}

/// The branch that closes a loop on \p labelInst: a branch back up to it from
/// below. A backward walk leaving a loop head has to follow this edge rather
/// than the textual one, because the textual predecessor is the preheader and
/// runs only on the first trip.
StinkyInstruction* findLatchBranchFor(StinkyInstruction* labelInst) {
    BasicBlock* parent = labelInst->getParent();
    const auto* labelData = labelInst->getModifier<LabelData>();
    if (parent == nullptr || labelData == nullptr) return nullptr;
    for (auto it = std::next(BasicBlock::iterator(labelInst)); it != parent->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr || !isBranch(*inst)) continue;
        if (getBranchTarget(*inst) == labelData->label) return inst;
    }
    return nullptr;
}

/// Innermost loop head enclosing \p inst: a label whose latch branch sits below
/// \p inst. Hoisting is confined to such a region, because the compensating
/// pair this pass emits only balances a signal that a loop carries from one
/// trip into the next.
StinkyInstruction* findEnclosingLoopHead(StinkyInstruction* inst) {
    BasicBlock* parent = inst->getParent();
    if (parent == nullptr) return nullptr;
    auto it = BasicBlock::iterator(inst);
    while (it != parent->begin()) {
        --it;
        auto* cand = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (cand == nullptr || !isLabel(*cand)) continue;
        StinkyInstruction* latch = findLatchBranchFor(cand);
        if (latch == nullptr) continue;
        for (auto fwd = BasicBlock::iterator(inst); fwd != parent->end(); ++fwd) {
            if (fwd.getNodePtr() == latch) return cand;
        }
    }
    return nullptr;
}

/// Whether \p inst is the compare that opens a loop's skip shortcut, i.e.
/// ``s_cmp_eq_u32 sgprLoopCounterL, <imm>``.
bool isLoopCounterEqCompare(const StinkyInstruction& inst) {
    if (inst.getUnifiedOpcode() != GFX::s_cmp_eq_u32) return false;
    const auto& srcs = inst.getSrcRegs();
    return !srcs.empty() && srcs[0].getSymbolicName() == kLoopCounterLSymbol;
}

/// Where the paths rejoin below a loop that is left by falling off its latch.
///
/// Such a loop has no escape branch to read a label off, and the label sitting
/// just under the latch is not the answer either: the run-up carries a shortcut
/// for the trip counts that never enter the loop at all, and it jumps clean
/// over that label. What every path does reach is the shortcut's own target.
///
/// The shortcut is the first ``s_cmp_eq_u32 sgprLoopCounterL`` below
/// ``label_openLoopL`` together with the branch that reads it. Its target
/// speaks for the whole loop only if two things hold, and both are checked
/// here: it lies below the latch, so it names a spot outside the loop rather
/// than one within it; and nothing between the latch and it hands control
/// elsewhere, so whatever falls off the latch arrives there as well.
std::string findLoopSkipShortcutLabel(StinkyInstruction* loopHead, StinkyInstruction* latch) {
    BasicBlock* parent = loopHead->getParent();
    if (parent == nullptr || latch == nullptr) return {};

    StinkyInstruction* openLabel = nullptr;
    auto up = BasicBlock::iterator(loopHead);
    while (up != parent->begin()) {
        --up;
        auto* inst = dyn_cast<StinkyInstruction>(up.getNodePtr());
        if (inst != nullptr && isLabelNamed(*inst, kOpenLoopLabelName)) {
            openLabel = inst;
            break;
        }
    }
    if (openLabel == nullptr) return {};

    std::string target;
    bool sawCompare = false;
    for (auto it = std::next(BasicBlock::iterator(openLabel));
         it != parent->end() && it.getNodePtr() != loopHead; ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (!sawCompare) {
            sawCompare = isLoopCounterEqCompare(*inst);
            continue;
        }
        // Whatever drinks what the compare wrote, and nothing past it: a shortcut
        // is that compare and its own branch, so anything else reading SCC first
        // means there is none.
        if (!readsScc(*inst)) continue;
        if (isBranch(*inst)) target = getBranchTarget(*inst);
        break;
    }
    if (target.empty()) return {};

    for (auto it = std::next(BasicBlock::iterator(latch)); it != parent->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (isLabelNamed(*inst, target.c_str())) return target;
        if (isUnconditionalBranch(*inst) || isCall(*inst)) break;
    }
    return {};
}

/// Label the loop's escape branches jump to, i.e. where control lands when the
/// body is abandoned. Read before this pass inserts anything, so the only
/// branches between the head and the latch are the loop's own exits.
///
/// A body that holds no such branch is not a loop without a way out; it is one
/// whose way out is spelled by nothing at all, and the skip shortcut above the
/// head is what names it.
std::string findLoopExitLabelName(StinkyInstruction* loopHead) {
    BasicBlock* parent = loopHead->getParent();
    StinkyInstruction* latch = findLatchBranchFor(loopHead);
    const auto* headData = loopHead->getModifier<LabelData>();
    if (parent == nullptr || latch == nullptr || headData == nullptr) return {};
    for (auto it = BasicBlock::iterator(loopHead); it != parent->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (isBranch(*inst) && inst != latch) {
            const std::string target = getBranchTarget(*inst);
            if (!target.empty() && target != headData->label) return target;
        }
        if (inst == latch) break;
    }
    return findLoopSkipShortcutLabel(loopHead, latch);
}

struct Rule3SignalAnchor {
    IRBase* anchor = nullptr;
    /// Segment edges crossed to reach `anchor`. Non-zero means the signal no
    /// longer shares a segment with its wait, so some edge out of the loop now
    /// carries a token.
    int hops = 0;
    /// True when one of those edges was the back edge. The signal then feeds the
    /// *next* trip's wait, which leaves the first trip with nobody to feed it.
    bool crossedLoopHead = false;
    /// Filled only for unit-test entry: a spot the climb nominated outside the
    /// wait's segment with no hop counted, as it stood before the SCC correction
    /// moved it.
    IRBase* outOfSegmentNomination = nullptr;
};

/// Whether \p anchor came to rest in the wait's own segment after all.
bool rule3AnchorInWaitSegment(IRBase* anchor, IRBase* defaultAnchor, BasicBlock::iterator segBegin,
                              StinkyInstruction* referenceAnchor) {
    if (anchor == defaultAnchor) return true;
    for (auto it = segBegin; it != BasicBlock::iterator(referenceAnchor); ++it) {
        if (it.getNodePtr() == anchor) return true;
    }
    return false;
}

Rule3SignalAnchor rule3ReportAnchor(IRBase* anchor, IRBase* defaultAnchor, int hops,
                                    bool crossedLoopHead, IRBase* outOfSegmentNomination,
                                    BasicBlock::iterator segBegin,
                                    StinkyInstruction* referenceAnchor) {
    Rule3SignalAnchor result;
    if (anchor == defaultAnchor) {
        result = {defaultAnchor, 0, false};
    } else if (rule3AnchorInWaitSegment(anchor, defaultAnchor, segBegin, referenceAnchor)) {
        result = {anchor, 0, false};
    } else if (hops <= 0) {
        // Leaving the wait's segment is what a hop is, so an anchor outside it with
        // none counted is the climb disagreeing with itself rather than a shape to
        // fall back from. Every crossing goes through the one boundary arm that
        // increments, so this says that arm is still the only way out.
        STINKY_UNREACHABLE("Rule 3 signal anchor: out of segment with no hop counted");
    } else {
        result = {anchor, hops, crossedLoopHead};
    }
    result.outOfSegmentNomination = outOfSegmentNomination;
    return result;
}

/// Whether \p loopHead 's preheader has a spot for a compensating signal.
/// Defined next to the climb that looks for that spot; the scan below needs the
/// answer before it crosses a back edge, which is the only thing that makes the
/// compensation necessary.
bool preheaderCanTakeCompensatingSignal(StinkyInstruction* loopHead);

/// Walk backward from the wait for cycle lead. \p maxHops 0 = in-segment only
/// (kRule3CrossLoop false); 1 = one segment hop allowed (kRule3CrossLoop true).
Rule3SignalAnchor findRule3SignalAnchorByCycleLead(
    StinkyInstruction* referenceAnchor, BasicBlock::iterator segBegin, IRBase* defaultAnchor,
    const std::unordered_map<const StinkyInstruction*, uint32_t>& cycleMap, int leadCycles,
    int maxLeadCycles, const std::unordered_set<StinkyInstruction*>& priorWaitAnchors, int maxHops,
    StinkyInstruction* loopHead, bool girFramePipeline) {
    if (leadCycles <= 0) return {defaultAnchor, 0};
    auto refIt = cycleMap.find(referenceAnchor);
    if (refIt == cycleMap.end()) return {defaultAnchor, 0};
    BasicBlock* parent = referenceAnchor->getParent();
    if (parent == nullptr) return {defaultAnchor, 0};
    const auto bbBegin = parent->begin();

    // The lead is accumulated from per-instruction costs rather than compared
    // against an absolute cycle position, because a hop across a back edge lands
    // in a segment that is textually below the wait and so carries larger
    // absolute cycles.
    int64_t accum = 0;
    int64_t prevCycle = static_cast<int64_t>(refIt->second);
    int hops = 0;
    bool crossedLoopHead = false;
    auto curSegBegin = segBegin;

    // The handshake opens with `s_cmp_eq_u32 sgprWaveIdx, 0` and is planted in
    // front of whatever this scan returns, so the anchor may only land where SCC
    // holds nothing live. `sccLive` is maintained backwards to describe the point
    // in front of the instruction being looked at, and once the cycle lead is met
    // the scan keeps climbing until that point is clear -- which, for a lead that
    // falls inside a def..reader range, means coming to rest in front of the def.
    // The boundary returns below still win: a cluster wait or a prior handshake's
    // barrier cannot be crossed just to find a better spot, and neither can a
    // segment edge once the hop budget is spent.
    //
    // `sccLive` is a running fold of the same recurrence over the one path the
    // climb walks, seeded from isSccLiveIn at the wait so the climb need not
    // rescan at every step. Being path-local is the point: it follows the latch
    // across the back edge. It is not the last word either -- every return goes
    // through clearScc, which asks isSccLiveIn again. A boundary stop is judged
    // on placement alone, and on purpose: see curSegBeginSccLive.
    bool sccLive = isSccLiveIn(referenceAnchor);
    bool targetMet = false;
    StinkyInstruction* leadPoint = nullptr;
    IRBase* outOfSegmentNomination = nullptr;

    // SCC queries about the anchor scan forward towards the wait, so the wait
    // bounds them -- an anchor may not be corrected past the very spot it is
    // leading. Only the back edge puts the anchor textually below its wait; the
    // segment's closing boundary takes over as the limit there, since the wait is
    // no longer ahead of the anchor to be found.
    auto sccLimit = [&](StinkyInstruction* anchorInst) -> const IRBase* {
        if (!crossedLoopHead) return referenceAnchor;
        return segmentEnd(BasicBlock::iterator(anchorInst), parent->end());
    };

    // Nothing below the range to correct to. Giving up the lead and co-locating
    // with the wait is still an answer -- that spot is where the handshake goes
    // anyway -- so the search only runs out of answers once SCC holds something
    // live there too.
    auto resolveSccDeadBelow = [&](StinkyInstruction* from, const IRBase* limit) -> IRBase* {
        StinkyInstruction* below = findSccDeadAnchorBelow(from, limit);
        if (below != nullptr) return static_cast<IRBase*>(below);
        if (!isSccLiveIn(referenceAnchor)) return defaultAnchor;
        // No placement-only answer exists (typically a live-in or loop-carried value). Retain the
        // cycle-selected/boundary-constrained anchor; signal emission preserves SCC there.
        return from;
    };

    // A climb that ends up further than maxLeadCycles from the wait has cleared a
    // range too long to be worth it. Fall the other way instead: down from the
    // lead point to the first spot below the range, which is nearer the wait than
    // the lead asked for. A boundary-forced anchor is a lower bound -- the scan
    // may not go above it -- so when it lands inside a live range the only legal
    // correction is to drop below the range. Failing that the whole segment from
    // the def down to the wait is live and there is no safe spot at all; the
    // caller's default (co-locating with the wait) is then no worse than anything
    // else this pass could pick.
    auto clearScc = [&](IRBase* anchor) -> IRBase* {
        if (anchor == defaultAnchor) return anchor;
        auto* anchorInst = dyn_cast<StinkyInstruction>(anchor);
        if (anchorInst == nullptr || !isSccLiveIn(anchorInst)) return anchor;
        return resolveSccDeadBelow(anchorInst, sccLimit(anchorInst));
    };

    // maxLeadCycles is a ceiling on the answer, not just on the climb, so every
    // way out of the scan comes through here: a spot that far ahead of the wait
    // has cleared a range too long to be worth it, however the scan came to pick
    // it. A boundary or a hard stop is a reason not to climb further, which is
    // not the same as a reason to accept whatever the climb is standing on.
    //
    // The way back is the same one an overlong upward climb takes: down from the
    // lead point, which is the last spot known to be within the ceiling, to the
    // first SCC-dead spot below it. That lands nearer the wait than the lead
    // asked for and, since the lead point is always below the stop that sent us
    // here, it cannot climb back over that stop.
    auto settle = [&](IRBase* climbed, int64_t totalAccum) -> IRBase* {
        if (leadPoint == nullptr || climbed == leadPoint) return climbed;
        if (totalAccum <= maxLeadCycles) return climbed;
        return resolveSccDeadBelow(leadPoint, sccLimit(leadPoint));
    };

    // Whether the anchor came to rest in the wait's own segment after all. Both
    // corrections above walk back down, and the boundary they step over on the
    // way is one the climb had already counted.
    auto inWaitSegment = [&](IRBase* anchor) -> bool {
        for (auto it = segBegin; it != BasicBlock::iterator(referenceAnchor); ++it) {
            if (it.getNodePtr() == anchor) return true;
        }
        return false;
    };

    // The nomination the assert in rule3ReportAnchor cannot see: it reads the
    // anchor that comes back, and clearScc may already have walked one that was
    // out of segment back into it. Recorded for the unit-test entry, so a climb
    // that nominates out of segment with no hop counted is caught even when the
    // correction hides it.
    auto clearSccNote = [&](IRBase* anchor) -> IRBase* {
        if (anchor != defaultAnchor && !inWaitSegment(anchor) && hops <= 0)
            outOfSegmentNomination = anchor;
        return clearScc(anchor);
    };

    // The hop count is what buys the loop its compensation, so it has to describe
    // the anchor that comes back rather than the climb that looked for it. A scan
    // that climbed over an edge and then dropped back below it crossed nothing in
    // the end and must not be billed for it -- neither when it gave up at the
    // caller's default, which is the wait's own spot, nor when it settled
    // anywhere else the wait can reach without a branch.
    auto report = [&](IRBase* anchor) -> Rule3SignalAnchor {
        return rule3ReportAnchor(anchor, defaultAnchor, hops, crossedLoopHead,
                                 outOfSegmentNomination, segBegin, referenceAnchor);
    };

    // Lead met but SCC still live on the climb path: scan down from the first
    // lead point toward the wait instead of crossing into the preheader.
    auto downwardFromLeadMet = [&]() -> Rule3SignalAnchor {
        if (leadPoint == nullptr) return report(clearSccNote(defaultAnchor));
        return report(clearSccNote(resolveSccDeadBelow(leadPoint, referenceAnchor)));
    };

    // The spot a boundary-forced anchor takes is the first instruction below that
    // boundary, i.e. the start of the segment the climb is standing in. Whether
    // that spot is legal is a question about the code below it, not about the
    // boundary just stepped over: a conditional exit reads SCC by construction,
    // so the carried flag is set at every one of them and would send every
    // settled climb back down for nothing.
    auto curSegBeginSccLive = [&]() -> bool {
        for (auto probe = curSegBegin; probe != parent->end(); ++probe) {
            auto* probeInst = dyn_cast<StinkyInstruction>(probe.getNodePtr());
            if (probeInst != nullptr) return isSccLiveIn(probeInst);
        }
        return false;
    };

    // Two program points end the climb outright, with no say for the lead or the
    // hop budget: a cluster barrier wait, which this signal may not be lifted
    // over because the pairing is what the wait is for, and a prior handshake's
    // trigger, whose own barrier has to stay above this signal. Neither is a
    // segment boundary, so they are asked about first and the spot they hand back
    // is the same either way -- below the workgroup barrier that follows them,
    // which is where the group is gathered again.
    auto hardStopAnchor = [&](StinkyInstruction* inst) -> IRBase* {
        if (isClusterBarrierWait(*inst))
            return anchorAfterWorkgroupBarrierFollowing(inst, defaultAnchor, sccLimit(inst));
        // A Rule 3 phase may not straddle a tensor-counter drain. The drain is the physical
        // publication point selected from FrameMap; settle after its workgroup fence so every
        // wave has crossed that RAW before wave 0 opens the cluster phase. FrameMap only exists
        // under the GIR frame pipeline, and without it this moves the legacy signal placement.
        if (girFramePipeline && inst->is(InstFlag::IF_WaitTensorCnt))
            return anchorAfterWorkgroupBarrierFollowing(inst, defaultAnchor, sccLimit(inst));
        if (isWorkgroupBarrierSignal(*inst) && priorWaitAnchors.count(inst) != 0)
            return anchorAfterWorkgroupBarrierPair(inst, defaultAnchor, sccLimit(inst));
        return nullptr;
    };

    auto it = BasicBlock::iterator(referenceAnchor);
    while (it != bbBegin) {
        --it;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;

        // live-before(inst) = reads(inst) | (live-after(inst) & !writes(inst)), for
        // every instruction the climb steps over -- boundaries included. What holds
        // a loop-exit predicate open is the branch that closes the segment, so a
        // climb that took the boundaries as read would walk straight into the range
        // it has to stay out of.
        sccLive = readsScc(*inst) || (sccLive && !writesScc(*inst));

        if (IRBase* stop = hardStopAnchor(inst)) return report(clearSccNote(settle(stop, accum)));
        if (isSegmentBoundary(*inst)) {
            // A climb holding its lead comes to rest below the boundary rather than
            // spending a hop on more of it: at the segment start, or -- when a live
            // range covers that spot -- back down from the lead point. The loop head
            // is such a stop even with hops to spare, since the only way past it is
            // the latch.
            const bool atLoopHead = (loopHead != nullptr && inst == loopHead);
            // Stops at a segment boundary once maxHops is exhausted (0 when
            // kRule3CrossLoop false); a call or an unconditional branch is never
            // crossed.
            const bool mustStop = hops >= maxHops || isCall(*inst) || isUnconditionalBranch(*inst);
            if (targetMet && (atLoopHead || mustStop)) {
                if (curSegBeginSccLive()) return downwardFromLeadMet();
                return report(clearSccNote(settle(curSegBegin.getNodePtr(), accum)));
            }
            if (mustStop) return report(clearSccNote(settle(curSegBegin.getNodePtr(), accum)));
            if (isLabel(*inst)) {
                // Leaving a loop head textually would land in the preheader, which runs
                // once; follow the latch so the signal lands on the path that repeats.
                StinkyInstruction* latch = findLatchBranchFor(inst);
                // Crossing is what hands the signal to the next trip, so it is only
                // payable while the preheader has somewhere to put the first trip's own
                // signal. A preheader that has not -- a live SCC range covering the
                // whole run-up, say -- makes the crossing unaffordable rather than
                // merely unhelpful, and the climb comes to rest below the head as if
                // the hops had run out.
                if (latch == nullptr || !preheaderCanTakeCompensatingSignal(loopHead))
                    return report(clearSccNote(settle(curSegBegin.getNodePtr(), accum)));
                it = BasicBlock::iterator(latch);
                // The latch is landed on rather than stepped over, so its own read of
                // the loop condition has to be folded in by hand. Carrying the flag
                // across the jump by hand is also what puts it on the path the loop
                // runs rather than the one the text reads, which is the whole of what
                // it knows that clearScc does not.
                sccLive = readsScc(*latch) || (sccLive && !writesScc(*latch));
                auto latchCycle = cycleMap.find(latch);
                if (latchCycle != cycleMap.end())
                    prevCycle = static_cast<int64_t>(latchCycle->second);
                crossedLoopHead = true;
            }
            ++hops;
            curSegBegin = segmentBegin(it, bbBegin);
            continue;
        }
        if (isWorkgroupBarrierSignal(*inst) || isWorkgroupBarrierWait(*inst)) continue;

        auto cycleIt = cycleMap.find(inst);
        if (cycleIt != cycleMap.end()) {
            const int64_t cyc = static_cast<int64_t>(cycleIt->second);
            if (cyc <= prevCycle) accum += prevCycle - cyc;
            prevCycle = cyc;
            if (accum >= leadCycles) {
                if (!targetMet) leadPoint = inst;
                targetMet = true;
            }
        }
        if (targetMet && sccLive && accum >= maxLeadCycles) return downwardFromLeadMet();
        // clearScc has the last word even here. `sccLive` is carried along the one
        // path the climb took, while clearScc reads the range off the code below
        // the anchor, so it also covers a reader the climb never walked past.
        if (targetMet && !sccLive) {
            if (inst != defaultAnchor && !inWaitSegment(inst) && hops <= 0)
                outOfSegmentNomination = inst;
            return report(clearSccNote(settle(inst, accum)));
        }
    }
    // Running out of block can leave the anchor inside a range that starts above
    // it.
    return report(clearSccNote(settle(curSegBegin.getNodePtr(), accum)));
}

StinkyInstruction* findFirstTensorLoadInFunc(Function& func) {
    for (BasicBlock& bb : func) {
        for (auto it = bb.begin(); it != bb.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            if (isTensorLoad(*inst)) return inst;
        }
    }
    return nullptr;
}

/// Any counter drain the wait-cnt pass may have parked ahead of an anchor.
/// `s_wait_tensorcnt` carries IF_WaitTensorCnt, disjoint from IF_WaitCnt, so
/// `isWaitCnt()` alone misses it -- and it is the drain that matters most here.
/// Same idiom as StinkyRemoveWaitCntPass.
bool isAnyCounterDrain(const StinkyInstruction& inst) {
    return isWaitCnt(inst) || inst.is(InstFlag::IF_WaitTensorCnt);
}

/// Hoist a cluster-wait insertion point above the run of wait-cnt instructions
/// immediately preceding \p anchor.
///
/// StinkyWaitCntInsertionPass runs before this pass and anchors its counter
/// drains on the very instructions this pass targets (barriers and
/// tensor_loads), so the slot right before the anchor is typically already
/// occupied by `s_wait_tensorcnt` / `s_wait_dscnt` / ... Inserting the cluster
/// wait there would emit
///
///     s_wait_tensorcnt N
///     s_barrier_wait -3
///
/// Both orders are correct. The inverted one measured materially slower, which
/// is the whole justification for this hoist -- the mechanism is NOT
/// established. Both instructions are blocking waits on independent conditions
/// (a per-wave local counter; peer arrival at the barrier), and two such waits
/// commute, so no timing argument offered so far survives scrutiny. Treat this
/// as measurement-driven until someone explains it.
///
/// Only a contiguous run of drains ending at \p anchor is skipped: anything
/// else between a drain and the anchor stops the walk and leaves the cluster
/// wait below that drain. A layout that separates the two would need a
/// different strategy than this one.
///
/// Wait-cnt instructions never write SCC, so hoisting past them cannot move a
/// cluster wait into or out of a live SCC range.
IRBase* hoistAboveLeadingWaitCnts(StinkyInstruction* anchor, bool sameSegmentOnly = false) {
    BasicBlock* parent = anchor->getParent();
    if (parent == nullptr) return anchor;
    IRBase* hoisted = anchor;
    auto it = BasicBlock::iterator(anchor);
    while (it != parent->begin()) {
        --it;
        auto* prev = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (prev == nullptr) continue;
        if (sameSegmentOnly && isSegmentBoundary(*prev)) break;
        if (isPseudoInst(prev)) continue;
        if (!isAnyCounterDrain(*prev)) break;
        hoisted = prev;
    }
    return hoisted;
}

/// Idempotency check for the cluster wait. Skips the same wait-cnt run that
/// hoistAboveLeadingWaitCnts walks over, so a re-run recognizes a handshake
/// this pass already planted above those waits and does not duplicate it.
bool isImmediatelyPrecededByClusterBarrierWait(StinkyInstruction* anchor) {
    BasicBlock* parent = anchor->getParent();
    if (parent == nullptr) return false;
    auto it = BasicBlock::iterator(anchor);
    while (it != parent->begin()) {
        --it;
        auto* prev = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (prev == nullptr) continue;
        if (isPseudoInst(prev)) continue;
        if (isAnyCounterDrain(*prev)) continue;
        return isClusterBarrierWait(*prev);
    }
    return false;
}

/// The run-up wait may already have a complete local rendezvous before its
/// first load. Recognize only the straight-line wait/drain/barrier sequence:
/// a wait on another CFG path, or a barrier inside a wave-election guard, does
/// not establish an all-wave handoff on the first-load path.
struct RunUpClusterWait {
    StinkyInstruction* wait = nullptr;
    bool hasWorkgroupJoin = false;
};

RunUpClusterWait findRunUpClusterWait(StinkyInstruction* firstLoad) {
    BasicBlock* parent = firstLoad->getParent();
    if (parent == nullptr) return {};
    bool pendingWorkgroupWait = false;
    bool sawWorkgroupJoin = false;
    bool incompleteWorkgroupJoin = false;
    auto it = BasicBlock::iterator(firstLoad);
    while (it != parent->begin()) {
        --it;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        // Labels are pseudo instructions too; test boundaries before skipping
        // pseudo instructions so a different predecessor cannot supply the join.
        if (isSegmentBoundary(*inst)) return {};
        if (isPseudoInst(inst) || isAnyCounterDrain(*inst)) continue;
        if (isClusterBarrierWait(*inst)) {
            if (pendingWorkgroupWait || incompleteWorkgroupJoin)
                STINKY_UNREACHABLE("Rule 2: incomplete workgroup rendezvous after cluster wait");
            return {inst, sawWorkgroupJoin};
        }
        // MemTokenData annotates memory dependencies, not participation in
        // the physical -1 rendezvous; token-annotated WG pairs count too.
        if (isWorkgroupBarrierWait(*inst)) {
            incompleteWorkgroupJoin |= pendingWorkgroupWait;
            pendingWorkgroupWait = true;
            continue;
        }
        if (isWorkgroupBarrierSignal(*inst)) {
            incompleteWorkgroupJoin |= !pendingWorkgroupWait;
            pendingWorkgroupWait = false;
            sawWorkgroupJoin = true;
            continue;
        }
        return {};
    }
    return {};
}

/// Can existing local joins order the next cluster phase without the new entry
/// pair? Follow feasible paths, cutting each at a complete local signal/wait
/// pair. Every local arrival in that cut is after the entry cluster wait, so
/// the local waits order all waves before the next cluster signal. Distinct
/// uniform paths may use different static pairs on the same physical barrier.
/// Calls, unresolved transfers, another cluster operation, or an uncovered
/// exit conservatively keep the pair. Only the pair just added by Rule 2 can go.
bool hasLaterWorkgroupHandoff(StinkyInstruction* entryLocalWait) {
    BasicBlock* parent = entryLocalWait->getParent();
    if (parent == nullptr) return false;

    std::vector<StinkyInstruction*> instructions;
    std::unordered_map<std::string, size_t> labels;
    size_t entry = 0;
    for (IRBase& ir : *parent) {
        auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (inst == entryLocalWait) entry = instructions.size();
        if (isLabel(*inst)) {
            if (const auto* label = inst->getModifier<LabelData>()) {
                if (!labels.emplace(label->label, instructions.size()).second) return false;
            }
        }
        instructions.push_back(inst);
    }

    // Seed facts from the preceding fall-through guard, without crossing a
    // label that could admit another predecessor. Nonpersistent prefetch uses
    // `if K == 0: skip` here, then re-tests that unchanged counter after shadow
    // initialization. A structural walk incorrectly treats both tests as free.
    size_t start = entry;
    bool crossedGuard = false;
    while (start > 0) {
        const auto& inst = *instructions[start - 1];
        if (isLabel(inst) || isCall(inst) || isUnconditionalBranch(inst)) break;
        if (isBranch(inst)) {
            const auto opcode = inst.getUnifiedOpcode();
            if (crossedGuard || (opcode != GFX::s_cbranch_scc0 && opcode != GFX::s_cbranch_scc1))
                break;
            crossedGuard = true;
        }
        --start;
    }
    ScalarBranchFacts entryFacts;
    for (size_t i = start; i <= entry; ++i) {
        const auto& inst = *instructions[i];
        entryFacts.transfer(inst);
        if (isBranch(inst) && !entryFacts.assumeScc(inst.getUnifiedOpcode() == GFX::s_cbranch_scc0))
            return false;
    }

    std::vector<std::optional<ScalarBranchFacts>> incoming(instructions.size());
    std::deque<size_t> paths;
    bool uncoveredExit = false;
    auto enqueue = [&](size_t index, const ScalarBranchFacts& facts) {
        if (index == instructions.size()) {
            uncoveredExit = true;
            return;
        }
        auto& old = incoming[index];
        if (!old) {
            old = facts;
            paths.push_back(index);
        } else if (old->merge(facts)) {
            paths.push_back(index);
        }
    };
    enqueue(entry + 1, entryFacts);
    bool foundJoin = false;
    while (!paths.empty()) {
        size_t index = paths.front();
        paths.pop_front();
        const auto& inst = *instructions[index];
        if (isClusterBarrierSignal(inst) || isClusterBarrierWait(inst) || isCall(inst) ||
            isEndOfFunction(inst))
            return false;

        if (isWorkgroupBarrierSignal(inst)) {
            // Token annotations describe LDS dependencies, not participation in
            // the physical -1 barrier. Accept complete pairs with drains only.
            size_t next = index + 1;
            for (; next < instructions.size(); ++next) {
                const auto& following = *instructions[next];
                if (isSegmentBoundary(following)) break;
                if (isPseudoInst(&following) || isAnyCounterDrain(following)) continue;
                break;
            }
            if (next < instructions.size() && isWorkgroupBarrierWait(*instructions[next])) {
                foundJoin = true;
                continue;
            }
        }

        ScalarBranchFacts facts = *incoming[index];
        facts.transfer(inst);
        if (!isBranch(inst)) {
            enqueue(index + 1, facts);
            continue;
        }
        const auto opcode = inst.getUnifiedOpcode();
        const bool sccBranch = opcode == GFX::s_cbranch_scc0 || opcode == GFX::s_cbranch_scc1;
        ScalarBranchFacts taken = facts;
        if (!sccBranch || taken.assumeScc(opcode == GFX::s_cbranch_scc1)) {
            const auto targets = getBranchTargets(inst);
            if (targets.empty()) return false;
            for (const std::string& target : targets) {
                auto found = labels.find(target);
                if (found == labels.end()) return false;
                enqueue(found->second, taken);
            }
        }
        if (!isUnconditionalBranch(inst) &&
            (!sccBranch || facts.assumeScc(opcode == GFX::s_cbranch_scc0)))
            enqueue(index + 1, facts);
    }
    return foundJoin && !uncoveredExit;
}

struct PreLoopSignalAnchor {
    IRBase* anchor = nullptr;
    /// True when the climb found no workgroup barrier to sit behind. Only wave 0
    /// issues the signal, so one has to be planted to hold the rest of the group
    /// until it does.
    bool needsWorkgroupBarrier = true;
};

/// First real instruction below \p behind, or \p limit when nothing but pseudo
/// instructions stands between the two. Places the signal as close behind \p
/// behind as it can get without dropping into the loop.
IRBase* anchorJustBelow(StinkyInstruction* behind, StinkyInstruction* limit) {
    BasicBlock* parent = behind->getParent();
    if (parent == nullptr) return limit;
    for (auto it = std::next(BasicBlock::iterator(behind)); it != parent->end(); ++it) {
        // Node by node rather than instruction by instruction: \p limit is a label,
        // and a scan that skipped over labels would never see it.
        if (it.getNodePtr() == limit) break;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr || isPseudoInst(inst)) continue;
        return inst;
    }
    return limit;
}

/// Where the compensating signal goes in the preheader (`kRule3CrossLoop`
/// only).
///
/// Climb from the loop head upward and stop below the first thing the signal
/// may not be lifted over: ``s_barrier_wait -1``, ``s_barrier_wait -3``,
/// ``label_*``, or
/// ``tensor_load_to_lds``. Everything the climb steps over ends up ahead of the
/// signal, which is why the nearest one wins -- sitting behind a further one
/// would announce this workgroup ready with the work in between still to do.
///
/// Only ``s_barrier_wait -1`` proves the group has gathered, so that is the one
/// stop the signal can take as it is. Behind anything else the pass brings a
/// workgroup barrier pair of its own, and the signal goes below the wait of
/// that pair, so either way the signal ends up below a ``s_barrier_wait -1``.
///
/// A ``s_barrier_wait -3`` matters for a second reason: it drinks a cluster
/// token, so a signal placed above one would be swallowed there instead of
/// surviving into the loop for the first trip's wait, which is the whole point
/// of the compensation.
///
/// A null anchor means the preheader has no spot at all, and is the scan's
/// reason not to cross the back edge in the first place rather than something
/// to recover from afterwards.
PreLoopSignalAnchor findPreLoopSignalAnchor(StinkyInstruction* loopHead) {
    BasicBlock* parent = (loopHead != nullptr) ? loopHead->getParent() : nullptr;
    if (parent == nullptr) return {};

    auto it = BasicBlock::iterator(loopHead);
    while (it != parent->begin()) {
        --it;
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;

        StinkyInstruction* behind = nullptr;
        bool needsWorkgroupBarrier = true;
        if (!isPseudoInst(inst) && isWorkgroupBarrierWait(*inst)) {
            behind = inst;
            needsWorkgroupBarrier = false;
        } else if (isKernelLabelForPreLoopClimb(*inst)) {
            behind = inst;
        } else if (!isPseudoInst(inst) && (isClusterBarrierWait(*inst) || isTensorLoad(*inst))) {
            behind = inst;
        } else {
            continue;
        }

        IRBase* anchor = anchorJustBelow(behind, loopHead);
        if (anchor == nullptr) anchor = loopHead;

        auto* anchorInst = dyn_cast<StinkyInstruction>(anchor);
        if (anchorInst == nullptr || !isSccLiveIn(anchorInst)) {
            return {anchor, needsWorkgroupBarrier};
        }
        StinkyInstruction* dead = findSccDeadAnchorBelow(anchorInst, loopHead);
        if (dead == nullptr) return {};
        return {dead, needsWorkgroupBarrier};
    }
    return {};
}

bool preheaderCanTakeCompensatingSignal(StinkyInstruction* loopHead) {
    return findPreLoopSignalAnchor(loopHead).anchor != nullptr;
}

/// Plant `s_branch <label>` in front of \p anchor.
void insertBranchBefore(IRBase* anchor, const std::string& label, AsmIRBuilder& irBuilder,
                        GfxArchID archId) {
    const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_branch, archId);
    assert(brDesc && "Unconditional branch opcode is not supported on this architecture");
    StinkyInstruction* brInst = irBuilder.create(brDesc, anchor);
    brInst->addSrcReg(StinkyRegister(label));
    brInst->addModifier<LabelData>(LabelData{label});
    brInst->addModifier<CommentData>(CommentData{"nothing in flight: skip the drain wait"});
}

/// Point \p branch at \p newLabel. The target is spelled twice -- as the
/// modifier the printer reads and as the literal operand -- so both have to
/// move.
void retargetBranch(StinkyInstruction& branch, const std::string& newLabel) {
    if (auto* labelData = branch.getModifier<LabelData>()) labelData->label = newLabel;
    const auto& srcs = branch.getSrcRegs();
    for (std::size_t i = 0; i < srcs.size(); ++i) {
        if (srcs[i].dataType != StinkyRegister::Type::LiteralString) continue;
        branch.setSrcReg(i, StinkyRegister(newLabel));
        break;
    }
}

/// kRule3CrossLoop true only. Balance tokens left outstanding by a hoisted loop
/// (see md).
///
/// A handshake that climbed out of its segment leaves its signal above some
/// edge, and every path that leaves the loop below that signal carries a token
/// out with it. Two things are then missing. When the climb crossed the back
/// edge the signal feeds the *next* trip, so the first trip needs one of its
/// own: that is \p pre, a spot found by climbing the preheader, and it is null
/// when nothing crossed the back edge. And whichever paths do carry a token out
/// need a wait to swallow it, which goes just below the loop's exit label where
/// they all land.
///
/// Which paths those are is not the same question as which paths exist. A loop
/// can be hoisted and still let some edges out empty-handed -- the zero-trip
/// guard never entered the body at all, and an exit that sits just below a wait
/// leaves with nothing outstanding. Sending those through the drain would block
/// them on a token nobody posted, so they are routed past it instead.
bool emitLoopCarriedCompensation(StinkyInstruction* loopHead, const std::string& exitLabelName,
                                 const PreLoopSignalAnchor& pre, BasicBlock& preLoopBlock,
                                 Function& func, GfxArchID archId, LabelCounter& counter) {
    if (exitLabelName.empty() || loopHead == nullptr) return false;

    // The exit label may be an instruction inside a block or the header of the
    // block that opens at it, depending on where the CFG was last cut; both spell
    // the same point.
    BasicBlock* exitBlock = nullptr;
    IRBase* waitAnchor = nullptr;
    StinkyInstruction* exitLabelInst = nullptr;
    for (BasicBlock& block : func) {
        for (auto it = block.begin(); it != block.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || !isLabel(*inst)) continue;
            const auto* labelData = inst->getModifier<LabelData>();
            if (labelData == nullptr || labelData->label != exitLabelName) continue;
            if (StinkyInstruction* after = firstRealInstAfter(inst)) {
                exitBlock = &block;
                waitAnchor = after;
                exitLabelInst = inst;
            }
            break;
        }
        if (waitAnchor != nullptr) break;
    }
    if (waitAnchor == nullptr) {
        for (BasicBlock& block : func) {
            if (block.getLabel() != exitLabelName) continue;
            for (auto it = block.begin(); it != block.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || isPseudoInst(inst)) continue;
                exitBlock = &block;
                waitAnchor = inst;
                break;
            }
            break;
        }
    }
    if (waitAnchor == nullptr) return false;

    // A branch to the exit label has to skip the drain wait exactly when no
    // cluster token is in flight where it stands -- when the last cluster
    // instruction on the way there was a wait rather than a signal. Signals and
    // waits strictly alternate, so that state is one bit and a single
    // top-to-bottom sweep settles every branch. The back edge needs no special
    // treatment: the latch is reached with a token in flight, which is also how
    // the preheader arrives at the loop head, so the sweep describes every trip.
    //
    // The sweep opens where the loop's own accounting does: at the preheader
    // signal, which is the first token this loop is answerable for, or at the
    // loop head when there is no such signal because nothing crossed the back
    // edge. Everything above that point leaves for the exit empty-handed. That is
    // not just an assumption about how far the counting has got -- an edge above
    // the preheader signal never entered the body, so there is nothing of this
    // loop's for it to be carrying. The trip-count gate around the Rule 1 signal
    // is why reading the state off the text alone would get this wrong: the guard
    // that jumps to the exit fires on the same condition that skips that signal,
    // so the token the text shows in flight was never posted on the path that
    // leaves.
    //
    // One edge into the exit is spelled by no instruction at all: the body simply
    // runs off its end into the label. It is counted here with the rest, because
    // whether it carries a token is exactly as answerable as for a branch and the
    // answer is just as binding.
    std::vector<StinkyInstruction*> bypassBranches;
    bool anyEdgeCarriesToken = false;
    bool fallsThroughToExit = false;
    bool fallThroughCarriesToken = false;
    {
        const IRBase* sweepBegin = (pre.anchor != nullptr) ? pre.anchor : loopHead;
        bool inFlight = false;
        bool countingStarted = false;
        StinkyInstruction* prevReal = nullptr;
        for (BasicBlock& block : func) {
            for (auto it = block.begin(); it != block.end(); ++it) {
                if (it.getNodePtr() == sweepBegin) {
                    countingStarted = true;
                    // The preheader signal is planted in front of its anchor and so is
                    // already outstanding here; arriving at the loop head instead means
                    // reaching it with nothing.
                    inFlight = (pre.anchor != nullptr);
                }
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr) continue;
                if (countingStarted) {
                    if (isClusterBarrierSignal(*inst))
                        inFlight = true;
                    else if (isClusterBarrierWait(*inst))
                        inFlight = false;
                }
                if (inst == exitLabelInst && prevReal != nullptr &&
                    !isUnconditionalBranch(*prevReal) && !isCall(*prevReal)) {
                    fallsThroughToExit = true;
                    fallThroughCarriesToken = inFlight;
                    if (inFlight) anyEdgeCarriesToken = true;
                }
                // A label is a place, not a step: what falls into the exit is the last
                // thing that actually ran before it.
                if (!isPseudoInst(inst)) prevReal = inst;
                if (!isBranch(*inst) || getBranchTarget(*inst) != exitLabelName) continue;
                if (inFlight)
                    anyEdgeCarriesToken = true;
                else
                    bypassBranches.push_back(inst);
            }
        }
    }

    // Hoisting inside the body does not by itself strand a token at the exit: a
    // signal that climbed over a plain boundary with no edge out below it leaves
    // every way out of the loop exactly as it found it. Nothing to drain then,
    // and so nothing to route around a drain either.
    if (!anyEdgeCarriesToken) return false;

    AsmIRBuilder exitBuilder(*exitBlock, archId);
    insertClusterBarrierWaitBefore(waitAnchor, "drain loop-carried cluster signal", exitBuilder,
                                   archId);
    const bool fallThroughNeedsBypass = fallsThroughToExit && !fallThroughCarriesToken;
    if (!bypassBranches.empty() || fallThroughNeedsBypass) {
        // Named after the exit it sits just below, so the two read as a pair. That
        // name carries the label prefix already.
        const std::string bypassLabel = exitLabelName + kDrainBypassLabelSuffix;
        static const HwInstDesc labelMCID{
            GFX::LABEL, GFX::LABEL, 0, 0, 0, 0, "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
        StinkyInstruction* bypassLbl = exitBuilder.create(&labelMCID, waitAnchor);
        bypassLbl->addModifier<LabelData>(LabelData{bypassLabel, /*alignment=*/1});
        for (StinkyInstruction* branch : bypassBranches) retargetBranch(*branch, bypassLabel);
        // A branch can be sent past the drain by rewriting where it already goes.
        // The fall-through goes nowhere -- it is the absence of a jump -- so the
        // only way to route it is to give it one.
        if (fallThroughNeedsBypass) {
            insertBranchBefore(exitLabelInst, bypassLabel, exitBuilder, archId);
        }
    }

    if (pre.anchor != nullptr) {
        AsmIRBuilder entryBuilder(preLoopBlock, archId);
        if (pre.needsWorkgroupBarrier) {
            insertWorkgroupBarrierSyncBefore(pre.anchor, entryBuilder, archId);
        }
        insertClusterBarrierSignalOnlyBefore(pre.anchor, entryBuilder, archId, counter);
    }
    return true;
}

enum class Rule3HandshakeKind { Full, SignalOnly, WaitOnly };

bool isSplitWaveLoopHeadName(const std::string& name) {
    if (name.ends_with(kWave0HeadSuffix)) return true;
    // Loop 1's head uses the same prefix as a wave gate, so the token checker
    // follows only the wave-0 fall-through. A signal's own skip label is not a
    // loop head: nothing branches back to it.
    return name.rfind(kSkipLabelPrefix, 0) == 0;
}

Rule3HandshakeKind handshakeKindFor(const StinkyInstruction* head) {
    if (head == nullptr) return Rule3HandshakeKind::Full;
    const auto* labelData = head->getModifier<LabelData>();
    if (labelData == nullptr) return Rule3HandshakeKind::Full;
    if (labelData->label.ends_with(kWave0HeadSuffix)) return Rule3HandshakeKind::SignalOnly;
    if (labelData->label.rfind(kSkipLabelPrefix, 0) == 0) return Rule3HandshakeKind::WaitOnly;
    return Rule3HandshakeKind::Full;
}

void rewriteMappedLabels(StinkyInstruction& inst,
                         const std::unordered_map<std::string, std::string>& labelMap) {
    if (auto* labelData = inst.getModifier<LabelData>()) {
        auto found = labelMap.find(labelData->label);
        if (found != labelMap.end()) labelData->label = found->second;
    }
    const auto& srcs = inst.getSrcRegs();
    for (std::size_t i = 0; i < srcs.size(); ++i) {
        if (srcs[i].dataType != StinkyRegister::Type::LiteralString) continue;
        auto found = labelMap.find(srcs[i].getLiteralString());
        if (found == labelMap.end()) continue;
        inst.setSrcReg(i, StinkyRegister(found->second));
    }
}

void deleteOrphanIR(IRBase* node) {
    IntrusiveListAllocTraits<IRBase>::deleteNode(node);
}

/// Label that a conditional latch falls into, when the very next instruction
/// is that label. Empty when the fall-through is some other instruction.
std::string fallThroughLabelAfter(StinkyInstruction* latch) {
    BasicBlock* parent = latch->getParent();
    if (parent == nullptr) return {};
    for (auto it = std::next(BasicBlock::iterator(latch)); it != parent->end(); ++it) {
        // Directives such as .align are not instructions, so one cast skips them.
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (!isLabel(*inst)) return {};
        const auto* labelData = inst->getModifier<LabelData>();
        return (labelData != nullptr) ? labelData->label : std::string{};
    }
    return {};
}

/// Outermost Rule 3 loops in \p bb. An inner head is dropped because copying
/// the outer body already copies it.
std::vector<StinkyInstruction*> collectOuterRule3LoopHeads(BasicBlock& bb) {
    std::vector<StinkyInstruction*> heads;
    std::unordered_set<StinkyInstruction*> seenTriggers;
    auto segBegin = bb.begin();
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (isSegmentBoundary(*inst)) {
            segBegin = std::next(it);
            continue;
        }
        if (!isTensorLoad(*inst)) continue;
        StinkyInstruction* trigger = findPrecedingWorkgroupBarrierSignalInSegment(segBegin, inst);
        if (trigger == nullptr || !seenTriggers.insert(trigger).second) continue;
        if (isImmediatelyPrecededByClusterBarrierWait(trigger)) continue;
        StinkyInstruction* head = findEnclosingLoopHead(trigger);
        if (head == nullptr) continue;
        const auto* labelData = head->getModifier<LabelData>();
        if (labelData == nullptr || isSplitWaveLoopHeadName(labelData->label)) continue;
        if (std::find(heads.begin(), heads.end(), head) == heads.end()) heads.push_back(head);
    }

    std::vector<StinkyInstruction*> outer;
    for (StinkyInstruction* head : heads) {
        bool inner = false;
        for (StinkyInstruction* other : heads) {
            if (other == head) continue;
            StinkyInstruction* otherLatch = findLatchBranchFor(other);
            if (otherLatch == nullptr) continue;
            bool sawHead = false;
            for (auto it = BasicBlock::iterator(other); it != bb.end(); ++it) {
                if (it.getNodePtr() == head) sawHead = true;
                if (it.getNodePtr() == otherLatch) {
                    inner = sawHead;
                    break;
                }
            }
            if (inner) break;
        }
        if (!inner) outer.push_back(head);
    }
    return outer;
}

/// Duplicate \p loopHead's body and select a copy from the wave id.
///
///     label_Loop:
///       s_cmp_eq_u32 s[sgprWaveIdx], 0
///       s_cbranch_scc0 label_skipCBPreSignal_<N>      // other waves -> loop 1
///     label_Loop_CBWave0:                             // wave 0, signal only
///       <original body, latch retargeted here>
///       s_branch <exit>
///     label_skipCBPreSignal_<N>:                     // loop 1, wait only
///       <copy, every internal label renamed>
///     <exit>
///
/// SCC live at the entrance keeps the original single loop: the compare would
/// clobber it. A head this function already produced is left alone.
///
/// \p copiedHeads receives the wave-0 label behind every label of the copy, so
/// that a choice made for a wave-0 loop can be repeated in its copy.
void splitLoopBodyByWave(
    StinkyInstruction* loopHead, BasicBlock& bb, GfxArchID archId, LabelCounter& counter,
    std::unordered_map<const StinkyInstruction*, StinkyInstruction*>& copiedHeads) {
    const auto* headData = loopHead->getModifier<LabelData>();
    if (headData == nullptr || isSplitWaveLoopHeadName(headData->label)) return;
    StinkyInstruction* latch = findLatchBranchFor(loopHead);
    if (latch == nullptr) return;

    std::vector<IRBase*> body;
    for (auto it = std::next(BasicBlock::iterator(loopHead)); it != bb.end(); ++it) {
        body.push_back(it.getNodePtr());
        if (it.getNodePtr() == latch) break;
    }
    if (body.empty() || body.back() != latch) return;

    StinkyInstruction* entryInst = nullptr;
    for (IRBase* node : body) {
        entryInst = dyn_cast<StinkyInstruction>(node);
        if (entryInst != nullptr) break;
    }
    if (entryInst == nullptr || isSccLiveIn(entryInst)) return;

    const std::string headName = headData->label;
    const std::string wave0Name = headName + kWave0HeadSuffix;
    const std::string waveNzName = std::string(kSkipLabelPrefix) + counter.next();
    const std::string tag = counter.next();

    std::unordered_map<std::string, std::string> labelMap;
    labelMap.emplace(headName, waveNzName);
    for (IRBase* node : body) {
        auto* inst = dyn_cast<StinkyInstruction>(node);
        if (inst == nullptr || !isLabel(*inst)) continue;
        const auto* labelData = inst->getModifier<LabelData>();
        if (labelData == nullptr || labelData->label.empty()) continue;
        if (labelMap.contains(labelData->label)) continue;
        labelMap.emplace(labelData->label, labelData->label + kWaveNzLabelInfix + tag);
    }

    std::vector<IRBase*> copies;
    copies.reserve(body.size());
    for (IRBase* node : body) {
        IRBase* copied = node->clone();
        if (copied == nullptr) {
            for (IRBase* orphan : copies) deleteOrphanIR(orphan);
            return;
        }
        if (auto* inst = dyn_cast<StinkyInstruction>(copied)) rewriteMappedLabels(*inst, labelMap);
        copies.push_back(copied);
    }

    bool emitJoin = false;
    std::string joinLabel = fallThroughLabelAfter(latch);
    if (joinLabel.empty() && !isUnconditionalBranch(*latch)) {
        joinLabel = headName + "_CBWaveJoin";
        emitJoin = true;
    }

    AsmIRBuilder irBuilder(bb, archId);
    static const HwInstDesc labelMCID{
        GFX::LABEL, GFX::LABEL, 0, 0, 0, 0, "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
    const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
    const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_cbranch_scc0, archId);
    const HwInstDesc* jumpDesc = getMCIDByUOp(GFX::s_branch, archId);
    assert(cmpDesc && brDesc && jumpDesc &&
           "Wave-split loop opcodes are not supported on this architecture");

    // Inserted before the same anchor, last call lands closest to it, so create
    // the label, then the branch, then the compare.
    StinkyInstruction* wave0Lbl = irBuilder.create(&labelMCID, body.front());
    wave0Lbl->addModifier<LabelData>(LabelData{wave0Name, /*alignment=*/1});

    StinkyInstruction* brInst = irBuilder.create(brDesc, wave0Lbl);
    brInst->addSrcReg(StinkyRegister(waveNzName));
    brInst->addModifier<LabelData>(LabelData{waveNzName});
    brInst->addModifier<CommentData>(CommentData{"Execute cluster barrier signal for waveID 0"});

    StinkyInstruction* cmpInst = irBuilder.create(cmpDesc, brInst);
    cmpInst->addDestReg(StinkyRegister::getSCCRegister());
    cmpInst->addSrcReg(makeSymbolicSgpr(kWaveIdxSymbol));
    cmpInst->addSrcReg(StinkyRegister(0));
    cmpInst->addModifier<CommentData>(CommentData{"Check for waveID 0"});

    for (IRBase* node : body) {
        auto* inst = dyn_cast<StinkyInstruction>(node);
        if (inst == nullptr || !isBranch(*inst)) continue;
        if (getBranchTarget(*inst) == headName) retargetBranch(*inst, wave0Name);
    }

    // Captured once. Later insertions land immediately in front of this node,
    // so `latch`'s new successor is not the original follower.
    auto follower = std::next(BasicBlock::iterator(latch));
    IRBase* succ = (follower == bb.end()) ? nullptr : follower.getNodePtr();
    auto insertBeforeSucc = [&](IRBase* node) {
        if (succ != nullptr)
            bb.insertIR(BasicBlock::iterator(succ), node);
        else
            bb.insertIR(bb.end(), node);
    };

    if (!isUnconditionalBranch(*latch)) {
        StinkyInstruction* skip =
            (succ != nullptr) ? irBuilder.create(jumpDesc, succ) : irBuilder.create(jumpDesc);
        skip->addSrcReg(StinkyRegister(joinLabel));
        skip->addModifier<LabelData>(LabelData{joinLabel});
        skip->addModifier<CommentData>(CommentData{"wave 0 falls out of the loop"});
    }

    StinkyInstruction* nzLbl =
        (succ != nullptr) ? irBuilder.create(&labelMCID, succ) : irBuilder.create(&labelMCID);
    nzLbl->addModifier<LabelData>(LabelData{waveNzName, /*alignment=*/1});
    copiedHeads.emplace(nzLbl, wave0Lbl);
    for (size_t i = 0; i < copies.size(); ++i) {
        auto* original = dyn_cast<StinkyInstruction>(body[i]);
        if (original != nullptr && isLabel(*original))
            copiedHeads.emplace(cast<StinkyInstruction>(copies[i]), original);
        insertBeforeSucc(copies[i]);
    }
    if (emitJoin) {
        StinkyInstruction* join =
            (succ != nullptr) ? irBuilder.create(&labelMCID, succ) : irBuilder.create(&labelMCID);
        join->addModifier<LabelData>(LabelData{joinLabel, /*alignment=*/1});
    }
}

using CycleMap = std::unordered_map<const StinkyInstruction*, uint32_t>;

/// One Rule 3 trigger that ReduceClusterBarrierPerLoop may or may not give a handshake to.
/// Which ones do is decided after the whole block has been scanned, not by arrival order.
struct ReduceCandidate {
    StinkyInstruction* trigger = nullptr;
    StinkyInstruction* head = nullptr;
    BasicBlock::iterator segBegin;
    /// Where the cluster wait would land, hoisted over the counter drains parked on the trigger.
    IRBase* waitAnchor = nullptr;
    StinkyInstruction* waitAnchorInst = nullptr;
    bool alreadyHasWait = false;
    std::optional<uint32_t> cycle;
    /// min(signal lead the climb reaches, the configured Rule 3 lead), in estimated cycles.
    int64_t lead = 0;
};

/// Estimated cycles of one trip through the loop that \p head opens, from the first timed
/// instruction after the head to the last one up to its latch branch.
std::optional<uint32_t> estimateLoopBodyCycles(StinkyInstruction* head, const CycleMap& cycleMap) {
    StinkyInstruction* latch = findLatchBranchFor(head);
    BasicBlock* parent = head->getParent();
    if (latch == nullptr || parent == nullptr) return std::nullopt;
    std::optional<uint32_t> first;
    std::optional<uint32_t> last;
    for (auto it = std::next(BasicBlock::iterator(head)); it != parent->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        const auto cycleIt = cycleMap.find(inst);
        if (cycleIt != cycleMap.end()) {
            if (!first) first = cycleIt->second;
            last = cycleIt->second;
        }
        if (inst == latch) break;
    }
    if (!first || !last || *last < *first) return std::nullopt;
    return *last - *first;
}

/// The label of the loop that \p label is a WmmaHiPrecPhase clone of, or \p label itself.
std::string canonicalLoopLabel(const std::string& label) {
    constexpr std::string_view kPrefix = "label_WmmaHiPrecPhase_";
    if (label.rfind(kPrefix, 0) != 0) return label;
    const size_t pos = label.find('_', kPrefix.size());
    return pos != std::string::npos ? label.substr(pos + 1) : label;
}

/// The cluster handshakes of one trip through a loop, by their place among its workgroup barriers.
struct LoopHandshakes {
    /// Workgroup waits in front of each cluster signal.
    std::vector<int> signals;
    /// Workgroup signals in front of each cluster wait.
    std::vector<int> waits;
    int workgroupBarriers = 0;
    /// Cluster waits that a signal from the trip before (or the preheader) serves.
    int carried = 0;

    LoopHandshakes(StinkyInstruction* head, StinkyInstruction* latch) {
        int workgroupWaits = 0;
        for (auto it = BasicBlock::iterator(head); it.getNodePtr() != latch; ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            if (isWorkgroupBarrierSignal(*inst)) ++workgroupBarriers;
            if (isWorkgroupBarrierWait(*inst)) ++workgroupWaits;
            if (isClusterBarrierSignal(*inst)) signals.push_back(workgroupWaits);
            if (isClusterBarrierWait(*inst)) {
                waits.push_back(workgroupBarriers);
                carried = std::max(carried, static_cast<int>(waits.size() - signals.size()));
            }
        }
    }

    /// The same places for handshake \p n, counted from the first trip on.
    int waitAt(int n) const {
        const int perTrip = static_cast<int>(waits.size());
        return waits[n % perTrip] + n / perTrip * workgroupBarriers;
    }
    int signalAt(int n) const {
        const int perTrip = static_cast<int>(signals.size());
        n -= carried;
        return signals[n % perTrip] + n / perTrip * workgroupBarriers;
    }
};

/// True when waves in loop \p a and waves in loop \p b of one workgroup can hand shake with each
/// other. Wave 0 sends the cluster signal, in whichever loop it runs. For every handshake n:
///  - the signal of one loop needs no workgroup barrier that the other loop reaches after its
///    wait n: each side would wait for the other;
///  - the signal n + 1 of one loop comes after a workgroup barrier that the other loop reaches
///    after its wait n: without it the cluster barrier could complete twice before a wave has
///    waited once.
/// So the waits do not have to be at the same workgroup barrier.
bool canHandshakeTogether(const LoopHandshakes& a, const LoopHandshakes& b) {
    const size_t perTrip = a.waits.size();
    if (a.signals.size() != perTrip || b.signals.size() != perTrip || b.waits.size() != perTrip ||
        a.workgroupBarriers != b.workgroupBarriers)
        return false;
    const int first = std::max(a.carried, b.carried);
    for (int n = first; n < first + 2 * static_cast<int>(perTrip); ++n) {
        for (const auto& [signaler, waiter] : {std::pair{&a, &b}, std::pair{&b, &a}}) {
            if (signaler->signalAt(n) > waiter->waitAt(n) ||
                signaler->signalAt(n + 1) <= waiter->waitAt(n))
                return false;
        }
    }
    return true;
}

/// Stops the build when a WmmaHiPrecPhase clone and its original loop cannot hand shake with each
/// other. Waves of one workgroup run the two loops at the same time and share every barrier, but
/// the loops are scheduled independently, and nothing in the DAG forbids a tensor_load to cross a
/// workgroup barrier in only one of them. Such a kernel would hang at run time.
void verifyPhaseCloneHandshakes(BasicBlock& bb) {
    std::vector<StinkyInstruction*> labels;
    std::unordered_set<std::string> cloned;
    for (IRBase& node : bb) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == nullptr || !isLabel(*inst)) continue;
        const auto* ld = inst->getModifier<LabelData>();
        if (ld == nullptr) continue;
        labels.push_back(inst);
        const std::string original = canonicalLoopLabel(ld->label);
        if (original != ld->label) cloned.insert(original);
    }
    std::unordered_map<std::string, LoopHandshakes> loops;
    for (StinkyInstruction* head : labels) {
        const std::string original = canonicalLoopLabel(head->getModifier<LabelData>()->label);
        if (cloned.count(original) == 0) continue;
        StinkyInstruction* latch = findLatchBranchFor(head);
        if (latch == nullptr) continue;
        const LoopHandshakes handshakes(head, latch);
        const auto [other, isFirst] = loops.try_emplace(original, handshakes);
        if (!isFirst && !canHandshakeTogether(other->second, handshakes))
            STINKY_UNREACHABLE(
                "Cluster barrier: phase clone and its original loop cannot hand shake with each "
                "other");
    }
}

/// How far ahead of its wait the Rule 3 signal for \p cand can go, capped at \p leadCycles.
/// This is the same climb the real placement runs, so a signal pinned near a loop head or in
/// front of a tensor-counter drain reports the short distance it would actually get. No other
/// handshake is assumed to exist: whichever ones get chosen are not known yet.
int64_t measureReducedHandshakeLead(const ReduceCandidate& cand, const CycleMap& cycleMap,
                                    int leadCycles, int maxHops, bool girFramePipeline) {
    if (leadCycles <= 0) return 0;
    static const std::unordered_set<StinkyInstruction*> kNoPriorWaits;
    // The drain stop is the real placement's, so the estimate has to be asked under the same
    // flag: measuring a lead the placement will not get is what makes the reduction overcount.
    const Rule3SignalAnchor found = findRule3SignalAnchorByCycleLead(
        cand.waitAnchorInst, cand.segBegin, cand.waitAnchor, cycleMap, leadCycles,
        kRule3SignalMaxLeadCycles, kNoPriorWaits, maxHops, cand.head, girFramePipeline);
    // A hop is only taken when the segment alone cannot hold the lead, and it lands
    // with the lead met.
    if (found.hops > 0) return leadCycles;
    if (found.anchor == cand.waitAnchor) return 0;
    auto* anchorInst = dyn_cast<StinkyInstruction>(found.anchor);
    const auto waitCycle = cycleMap.find(cand.waitAnchorInst);
    if (anchorInst == nullptr || waitCycle == cycleMap.end()) return 0;
    for (auto it = BasicBlock::iterator(anchorInst);
         it != BasicBlock::iterator(cand.waitAnchorInst); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        const auto cycleIt = cycleMap.find(inst);
        if (cycleIt == cycleMap.end()) continue;
        const int64_t lead =
            static_cast<int64_t>(waitCycle->second) - static_cast<int64_t>(cycleIt->second);
        return std::clamp<int64_t>(lead, 0, leadCycles);
    }
    return 0;
}

/// Chooses which of one loop's triggers take a cluster handshake, in the order chosen.
///
/// The count is max(1, ceil(period / interval)): one handshake per \p interval cycles of loop
/// body, wrap-around included. The first pick is the trigger with the largest lead, the
/// earliest one on a tie. Each later pick takes, among the largest lead still unpicked, the
/// trigger whose distance to the nearest earlier pick is closest to \p interval. The distance is
/// measured around the loop (the shorter way), since the body repeats.
std::vector<size_t> selectReducedHandshakeTriggers(
    const std::vector<int64_t>& leads, const std::vector<std::optional<uint32_t>>& cycles,
    std::optional<uint32_t> period, uint32_t interval) {
    const size_t count = leads.size();
    size_t target = 1;
    if (period && *period > 0) target = std::max<size_t>(1, (*period + interval - 1) / interval);
    target = std::min(target, count);

    std::vector<size_t> picked;
    std::vector<bool> taken(count, false);
    constexpr int64_t kUnknown = std::numeric_limits<int64_t>::max();
    while (picked.size() < target) {
        int64_t bestLead = std::numeric_limits<int64_t>::min();
        for (size_t i = 0; i < count; ++i)
            if (!taken[i]) bestLead = std::max(bestLead, leads[i]);

        size_t best = count;
        int64_t bestKey = kUnknown;
        for (size_t i = 0; i < count; ++i) {
            if (taken[i] || leads[i] != bestLead) continue;
            int64_t key = 0;  // the first pick has nothing to be spaced from: earliest wins
            if (!picked.empty()) {
                int64_t nearest = kUnknown;
                for (size_t p : picked) {
                    if (!cycles[i] || !cycles[p]) continue;
                    int64_t d = std::llabs(static_cast<int64_t>(*cycles[i]) -
                                           static_cast<int64_t>(*cycles[p]));
                    if (period && static_cast<int64_t>(*period) >= d)
                        d = std::min<int64_t>(d, static_cast<int64_t>(*period) - d);
                    nearest = std::min(nearest, d);
                }
                key = nearest == kUnknown ? kUnknown
                                          : std::llabs(nearest - static_cast<int64_t>(interval));
            }
            if (best == count || key < bestKey) {
                best = i;
                bestKey = key;
            }
        }
        taken[best] = true;
        picked.push_back(best);
    }
    return picked;
}

class InsertClusterBarrierPassImpl : public Pass {
   public:
    static char ID;

    InsertClusterBarrierPassImpl(bool streamKMulticast, int pgrValue, int rule3SignalLeadCycles,
                                 bool splitWaveLoop, bool reduceClusterBarrierPerLoop,
                                 bool girFramePipeline)
        : streamKMulticast_(streamKMulticast),
          pgrValue_(pgrValue),
          rule3SignalLeadCycles_(std::max(0, rule3SignalLeadCycles)),
          splitWaveLoop_(splitWaveLoop),
          reduceClusterBarrierPerLoop_(reduceClusterBarrierPerLoop),
          girFramePipeline_(girFramePipeline) {}

    const char* getName() const override {
        return "Insert Cluster Barrier";
    }

    Pass::ID getPassID() const override {
        return &InsertClusterBarrierPassImpl::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& AM) override {
        const auto& arch = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId = getGfxArchID(arch[0], arch[1], arch[2]);
        LabelCounter counter(func);

        static const std::unordered_map<const StinkyInstruction*, uint32_t> kEmptyCycleMap;
        const std::unordered_map<const StinkyInstruction*, uint32_t>& cycleMap =
            (rule3SignalLeadCycles_ > 0 || reduceClusterBarrierPerLoop_)
                ? AM.getResult<EstimateAsmCyclesPerInstructionAnalysis>(func)
                : kEmptyCycleMap;

        // The rules go in the order they are numbered. Each one decides where to
        // put things by reading what is already in the way -- which signal is
        // above, which wait stands between a barrier and its load -- so anything
        // planted out of turn is invisible to the rule that should have seen it,
        // and gets hoisted over or counted twice.
        for (BasicBlock& bb : func) {
            std::vector<IRBase*> gsu1Anchors;
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr) continue;
                if (!isLabelNamed(*inst, kGSU1LabelName)) continue;
                if (isFollowedByClusterBarrierHandshakeOrSignal(inst)) continue;
                auto nextIt = std::next(it);
                gsu1Anchors.push_back((nextIt != bb.end()) ? nextIt.getNodePtr() : nullptr);
            }
            if (gsu1Anchors.empty()) continue;
            AsmIRBuilder irBuilder(bb, archId);
            for (IRBase* anchor : gsu1Anchors) {
                insertRule1ClusterBarrierSignalBefore(anchor, irBuilder, archId, counter);
            }
        }

        // Rule 2: pair Rule 1's arrival with the run-up's first-load wait,
        // then gather all local waves before any may signal the next phase.
        // Rule 3 may hoist the first iteration's signal above its head WG join;
        // RegionClonePass subsequently copies that placement into the init-C
        // iteration. Establish the entry handoff here, before cloning, without
        // shortening the steady-state signal lead. No SCC value is clobbered.
        // Writer contract: every local wave executes the run-up's first tensor
        // load under uniform tile/K/alpha guards. A textually first load in
        // arbitrary divergent IR would not be a safe all-wave insertion point.
        std::pair<StinkyInstruction*, StinkyInstruction*> entryJoin{nullptr, nullptr};
        StinkyInstruction* firstTL = findFirstTensorLoadInFunc(func);
        if (firstTL != nullptr) {
            BasicBlock* parent = firstTL->getParent();
            AsmIRBuilder irBuilder(*parent, archId);
            const RunUpClusterWait existing = findRunUpClusterWait(firstTL);
            if (existing.wait == nullptr) {
                IRBase* anchor = hoistAboveLeadingWaitCnts(firstTL, /*sameSegmentOnly=*/true);
                insertClusterBarrierWaitBefore(anchor, "cluster_barrier wait", irBuilder, archId);
                entryJoin = insertWorkgroupBarrierSyncBefore(anchor, irBuilder, archId);
            } else if (!existing.hasWorkgroupJoin) {
                // Also repair the wait already emitted by the Python generator.
                // Insert directly after it, preserving leading counter drains.
                IRBase* anchor = std::next(BasicBlock::iterator(existing.wait)).getNodePtr();
                entryJoin = insertWorkgroupBarrierSyncBefore(anchor, irBuilder, archId);
            }
        }

        for (BasicBlock& bb : func) {
            // Duplicate first, so the scan below sees a wave-0 body and a copy.
            // Each copy then gets its own handshake: signal only, or wait only.
            std::unordered_map<const StinkyInstruction*, StinkyInstruction*> copiedHeads;
            if (splitWaveLoop_) {
                for (StinkyInstruction* head : collectOuterRule3LoopHeads(bb))
                    splitLoopBodyByWave(head, bb, archId, counter, copiedHeads);
            }

            // Collect every trigger in the block before any search runs. A scan that
            // climbs across a back edge walks into handshakes that come later in
            // program order, and it may only stop at their barriers if it already
            // knows they are there.
            struct TriggerSite {
                StinkyInstruction* trigger = nullptr;
                BasicBlock::iterator segBegin;
                // Where the cluster wait lands once hoisted over the drains the
                // wait-cnt pass parked on this trigger, and the same spot as an
                // instruction for the cycle-lead measurement.
                IRBase* waitAnchor = nullptr;
                StinkyInstruction* waitAnchorInst = nullptr;
            };
            std::vector<TriggerSite> triggers;
            std::unordered_set<StinkyInstruction*> seenTriggers;
            // reduceClusterBarrierPerLoop_: every trigger is only recorded during the scan.
            // Once the block has been read, each loop takes
            // ceil(loop cycles / kReducedClusterBarrierIntervalCycles) handshakes, on the
            // triggers with the longest signal lead, spaced about one interval apart
            // (selectReducedHandshakeTriggers). A loop that already holds a cluster wait is
            // left as it is, which keeps a second pass idempotent.
            std::vector<ReduceCandidate> reduceCandidates;
            // Anchors (instruction right after each cooperative tensor_load
            // group) for the producer-side drain; see
            // insertProducerTensorDrainBefore.
            std::vector<IRBase*> producerDrainAnchors;

            {
                auto segBegin = bb.begin();
                for (auto it = bb.begin(); it != bb.end(); ++it) {
                    auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                    if (inst == nullptr) continue;
                    if (isSegmentBoundary(*inst)) {
                        segBegin = std::next(it);
                        continue;
                    }
                    if (!isTensorLoad(*inst)) continue;

                    StinkyInstruction* trigger =
                        findPrecedingWorkgroupBarrierSignalInSegment(segBegin, inst);
                    if (trigger == nullptr) continue;
                    if (!seenTriggers.insert(trigger).second) continue;

                    // Rule 3 speaks for the loop body and nowhere else. Outside a loop
                    // there is no next trip to hand a token to and no exit to compensate
                    // at, and the run-up's own load is Rule 2's business.
                    StinkyInstruction* head = findEnclosingLoopHead(trigger);
                    if (head == nullptr) continue;

                    bool emitHandshake = false;
                    if (reduceClusterBarrierPerLoop_) {
                        ReduceCandidate cand;
                        cand.trigger = trigger;
                        cand.head = head;
                        cand.segBegin = segBegin;
                        cand.alreadyHasWait = isImmediatelyPrecededByClusterBarrierWait(trigger);
                        if (const auto cycleIt = cycleMap.find(trigger); cycleIt != cycleMap.end())
                            cand.cycle = cycleIt->second;
                        if (!cand.alreadyHasWait) {
                            cand.waitAnchor = hoistAboveLeadingWaitCnts(trigger);
                            auto* hoistedInst = dyn_cast<StinkyInstruction>(cand.waitAnchor);
                            cand.waitAnchorInst = hoistedInst != nullptr ? hoistedInst : trigger;
                        }
                        reduceCandidates.push_back(cand);
                    } else if (isImmediatelyPrecededByClusterBarrierWait(trigger)) {
                        // A re-run skips a trigger that already has its wait, and
                        // skips the drain recording below with it.
                        continue;
                    } else {
                        emitHandshake = true;
                    }

                    if (emitHandshake) {
                        // Emit the cluster wait above the drains the wait-cnt pass
                        // already anchored on this workgroup signal.
                        IRBase* waitAnchor = hoistAboveLeadingWaitCnts(trigger);
                        auto* hoistedInst = dyn_cast<StinkyInstruction>(waitAnchor);
                        triggers.push_back({trigger, segBegin, waitAnchor,
                                            (hoistedInst != nullptr) ? hoistedInst : trigger});
                    }

                    // Record the instruction right after this cooperative
                    // tensor_load group so a producer-side tensor drain can be
                    // planted there (retire the load before the back edge / next
                    // publishing barrier). Advance past any immediately-following
                    // tensor_load(s) so the drain covers the whole group (e.g. the
                    // A/B operand load plus its MX-scale load) rather than landing
                    // between them.
                    if (streamKMulticast_ && pgrValue_ >= 2) {
                        auto postIt = std::next(it);
                        while (postIt != bb.end()) {
                            auto* pinst = dyn_cast<StinkyInstruction>(postIt.getNodePtr());
                            if (pinst != nullptr && isTensorLoad(*pinst)) {
                                ++postIt;
                                continue;
                            }
                            break;
                        }
                        // The slot after the group is already s_wait_tensorcnt 0 when
                        // this pass has run before. Inserting again would stack
                        // a second drain in front of that one.
                        bool alreadyDrained = false;
                        if (postIt != bb.end()) {
                            if (auto* next = dyn_cast<StinkyInstruction>(postIt.getNodePtr()))
                                alreadyDrained = isFullTensorDrain(*next);
                        }
                        if (!alreadyDrained) {
                            producerDrainAnchors.push_back(
                                (postIt != bb.end()) ? postIt.getNodePtr() : nullptr);
                        }
                    }
                }
            }

            if (!reduceCandidates.empty()) {
                const int reduceMaxHops = cluster_barrier::kRule3CrossLoop ? kMaxSegmentHops : 0;
                std::vector<StinkyInstruction*> heads;
                std::unordered_map<StinkyInstruction*, std::vector<size_t>> byHead;
                for (size_t i = 0; i < reduceCandidates.size(); ++i) {
                    auto& group = byHead[reduceCandidates[i].head];
                    if (group.empty()) heads.push_back(reduceCandidates[i].head);
                    group.push_back(i);
                }

                // Wave-divergent phase clones (e.g. WmmaHiPrecPhase) execute concurrently
                // within the same cluster, so paired versions of a loop need the same number of
                // handshakes per trip. The original loop picks, its clones reuse. An equal count
                // is not enough: verifyPhaseCloneHandshakes checks the order at the end.
                std::unordered_map<std::string, std::optional<uint32_t>> sharedPeriod;
                for (StinkyInstruction* head : heads) {
                    const auto* ld = head->getModifier<LabelData>();
                    if (ld == nullptr) continue;
                    const std::optional<uint32_t> p = estimateLoopBodyCycles(head, cycleMap);
                    if (!p) continue;
                    auto& cur = sharedPeriod[canonicalLoopLabel(ld->label)];
                    cur = cur ? std::max(*cur, *p) : *p;
                }

                // A clone may precede its original in program order; visit originals first.
                std::stable_partition(heads.begin(), heads.end(), [&](StinkyInstruction* head) {
                    const auto* ld = head->getModifier<LabelData>();
                    return ld == nullptr || canonicalLoopLabel(ld->label) == ld->label;
                });
                struct SharedPicks {
                    size_t candidates = 0;
                    std::vector<size_t> picks;
                };
                std::unordered_map<std::string, SharedPicks> sharedPicks;

                std::vector<bool> chosen(reduceCandidates.size(), false);
                for (StinkyInstruction* head : heads) {
                    const std::vector<size_t>& group = byHead[head];
                    const bool hasExistingWait =
                        std::any_of(group.begin(), group.end(),
                                    [&](size_t i) { return reduceCandidates[i].alreadyHasWait; });
                    if (hasExistingWait) {
                        // A handshake already in the loop is authoritative: the estimate
                        // moves once it is in, so counting again would add more every pass.
                        PASS_DEBUG(std::cerr << "[InsertClusterBarrier] reduce head=" << head
                                             << " keeps its existing handshake\n");
                        continue;
                    }

                    // The waves of a split loop meet at every handshake, so the copy takes the
                    // triggers its wave-0 loop took. It cannot choose for itself: the cycle map
                    // was built before the copy existed, and a different choice leaves wave 0 at
                    // a workgroup barrier while the others wait for the signal it has yet to post.
                    // Wave 0's loop comes first in the block, so its picks are already in.
                    if (const auto copied = copiedHeads.find(head); copied != copiedHeads.end()) {
                        const std::vector<size_t>& original = byHead[copied->second];
                        if (original.size() != group.size())
                            STINKY_UNREACHABLE(
                                "Rule 3: a split loop and its copy hold different triggers");
                        for (size_t k = 0; k < group.size(); ++k)
                            chosen[group[k]] = chosen[original[k]];
                        continue;
                    }

                    std::vector<int64_t> leads;
                    std::vector<std::optional<uint32_t>> cycles;
                    for (size_t i : group) {
                        ReduceCandidate& cand = reduceCandidates[i];
                        cand.lead =
                            measureReducedHandshakeLead(cand, cycleMap, rule3SignalLeadCycles_,
                                                        reduceMaxHops, girFramePipeline_);
                        leads.push_back(cand.lead);
                        cycles.push_back(cand.cycle);
                    }
                    std::optional<uint32_t> period = estimateLoopBodyCycles(head, cycleMap);
                    if (const auto* ld = head->getModifier<LabelData>()) {
                        auto it = sharedPeriod.find(canonicalLoopLabel(ld->label));
                        if (it != sharedPeriod.end() && it->second) period = it->second;
                    }
                    std::vector<size_t> picks = selectReducedHandshakeTriggers(
                        leads, cycles, period, kReducedClusterBarrierIntervalCycles);
                    if (const auto* ld = head->getModifier<LabelData>()) {
                        const auto [shared, isFirst] = sharedPicks.try_emplace(
                            canonicalLoopLabel(ld->label), SharedPicks{group.size(), picks});
                        if (!isFirst) {
                            // Unpairable triggers would hang the cluster at run time.
                            if (shared->second.candidates != group.size())
                                STINKY_UNREACHABLE(
                                    "Cluster barrier: phase clone and its original loop have "
                                    "different handshake trigger counts");
                            picks = shared->second.picks;
                        }
                    }
                    PASS_DEBUG(std::cerr << "[InsertClusterBarrier] reduce head=" << head
                                         << " candidates=" << group.size() << " period="
                                         << (period ? std::to_string(*period) : "none")
                                         << " picks=" << picks.size() << "\n");
                    for (size_t k = 0; k < group.size(); ++k) {
                        PASS_DEBUG(std::cerr
                                   << "[InsertClusterBarrier]   trigger="
                                   << reduceCandidates[group[k]].trigger
                                   << " cycle=" << (cycles[k] ? std::to_string(*cycles[k]) : "none")
                                   << " lead=" << leads[k] << " picked="
                                   << (std::find(picks.begin(), picks.end(), k) != picks.end())
                                   << "\n");
                    }
                    for (size_t k : picks) chosen[group[k]] = true;
                }

                // Back in program order, as the inline decision used to leave them.
                for (size_t i = 0; i < reduceCandidates.size(); ++i) {
                    if (!chosen[i]) continue;
                    const ReduceCandidate& cand = reduceCandidates[i];
                    triggers.push_back(
                        {cand.trigger, cand.segBegin, cand.waitAnchor, cand.waitAnchorInst});
                }
            }

            std::unordered_set<StinkyInstruction*> priorWaitAnchors;
            for (const TriggerSite& site : triggers) {
                priorWaitAnchors.insert(site.trigger);
            }

            struct LoopCompensation {
                StinkyInstruction* head = nullptr;
                std::string exitLabel;
                PreLoopSignalAnchor preLoopSignal;
            };
            std::vector<std::tuple<StinkyInstruction*, IRBase*, IRBase*, Rule3HandshakeKind>>
                pending;
            std::vector<LoopCompensation> hoistedLoops;
            std::unordered_map<StinkyInstruction*, size_t> hoistedHeads;
            for (const TriggerSite& site : triggers) {
                StinkyInstruction* trigger = site.trigger;
                const BasicBlock::iterator tSegBegin = site.segBegin;
                // What a signal that leaves its segment costs is a wait on whichever
                // edges out of the loop end up carrying it, and that is settled edge by
                // edge below. So each handshake decides on its own whether the lead is
                // worth crossing for, and a loop whose segments disagree is no harder
                // to balance than one where they all hoist.
                StinkyInstruction* head = findEnclosingLoopHead(trigger);
                // kRule3CrossLoop false: maxHops=0, climb stays in-segment. true: one
                // hop.
                const int maxSegmentHops = cluster_barrier::kRule3CrossLoop ? kMaxSegmentHops : 0;
                // Measure the lead from where the wait actually lands, not from the
                // trigger, so the hoist does not eat into the guaranteed signal->wait
                // distance.
                Rule3SignalAnchor found = findRule3SignalAnchorByCycleLead(
                    site.waitAnchorInst, tSegBegin, /*defaultAnchor=*/site.waitAnchor, cycleMap,
                    rule3SignalLeadCycles_, kRule3SignalMaxLeadCycles, priorWaitAnchors,
                    maxSegmentHops, head, girFramePipeline_);
                // Read the exit label and climb the preheader now: once the handshakes
                // go in, the body is full of this pass's own skip branches and
                // barriers, and neither the loop's real exit nor an unspoken-for
                // stretch of preheader is easy to tell apart from them.
                if (found.hops > 0) {  // kRule3CrossLoop true only: cross-segment compensation
                    const auto [slot, isNew] = hoistedHeads.emplace(head, hoistedLoops.size());
                    if (isNew) hoistedLoops.push_back({head, findLoopExitLabelName(head), {}});
                    // Only a signal that crossed the back edge feeds the next trip
                    // instead of its own, so only that leaves the first trip with nothing
                    // to wait on and asks for a signal in the preheader.
                    LoopCompensation& comp = hoistedLoops[slot->second];
                    if (found.crossedLoopHead && comp.preLoopSignal.anchor == nullptr) {
                        comp.preLoopSignal = findPreLoopSignalAnchor(head);
                        // Crossing the back edge and posting a signal in the preheader are
                        // one decision, not two: the crossing is what hands this signal to
                        // the next trip, and the preheader signal is what the first trip
                        // waits on instead. Which is why the scan asks the same question
                        // before it crosses, and stays inside the loop when the preheader
                        // has no spot -- so a crossing that arrives here has one waiting
                        // for it.
                        if (comp.preLoopSignal.anchor == nullptr)
                            STINKY_UNREACHABLE(
                                "Rule 3 signal anchor: crossed the back edge "
                                "with no preheader "
                                "spot for the compensating signal");
                    }
                }
                pending.emplace_back(trigger, found.anchor, site.waitAnchor,
                                     handshakeKindFor(head));
            }

            StinkyInstruction* tailTL = nullptr;
            StinkyInstruction* tailWait = nullptr;
            BasicBlock::iterator tailWaitNextIt = bb.end();
            {
                BasicBlock::iterator markerIt = bb.end();
                for (auto it = bb.begin(); it != bb.end(); ++it) {
                    if (isTextblockContaining(it.getNodePtr(), kTailLoopMarker)) {
                        markerIt = it;
                        break;
                    }
                }
                if (markerIt != bb.end()) {
                    tailTL = findFirstTensorLoadBetween(std::next(markerIt), bb.end());
                    if (tailTL != nullptr) {
                        tailWait = findPrecedingWorkgroupBarrierWaitBetween(markerIt, tailTL);
                        if (tailWait != nullptr) {
                            tailWaitNextIt = std::next(BasicBlock::iterator(tailWait));
                        }
                    }
                }
            }
            if (tailTL != nullptr && isImmediatelyPrecededByClusterBarrierWait(tailTL)) {
                tailTL = nullptr;
            }
            if (tailWait != nullptr) {
                StinkyInstruction* tailPairedSignal =
                    findPrecedingWorkgroupBarrierSignalInSegment(bb.begin(), tailWait);
                bool conflictsWithRule3 = false;
                for (const auto& [trigger, _sig, _wait, _kind] : pending) {
                    if (tailPairedSignal != nullptr && trigger == tailPairedSignal) {
                        conflictsWithRule3 = true;
                        break;
                    }
                }
                if (conflictsWithRule3 || isFollowedByClusterBarrierHandshakeOrSignal(tailWait)) {
                    tailWait = nullptr;
                }
            }

            if (pending.empty() && tailTL == nullptr && tailWait == nullptr) continue;

            AsmIRBuilder irBuilder(bb, archId);
            for (const auto& [trigger, signalAnchor, waitAnchor, kind] : pending) {
                if (kind == Rule3HandshakeKind::SignalOnly) {
                    insertBareClusterBarrierSignalBefore(signalAnchor, irBuilder, archId);
                    insertClusterBarrierWaitBefore(waitAnchor, "cluster barrier wait", irBuilder,
                                                   archId);
                } else if (kind == Rule3HandshakeKind::WaitOnly) {
                    insertClusterBarrierWaitBefore(waitAnchor, "cluster barrier wait", irBuilder,
                                                   archId);
                } else {
                    insertRule3HandshakeBefore(signalAnchor, waitAnchor, irBuilder, archId,
                                               counter);
                }
                (void)trigger;
            }
            // kRule3CrossLoop true only: drain / skipCBWait for hoisted loops.
            for (const LoopCompensation& comp : hoistedLoops) {
                emitLoopCarriedCompensation(comp.head, comp.exitLabel, comp.preLoopSignal, bb, func,
                                            archId, counter);
            }
            // Producer-side drain right after each cooperative tensor_load
            // group (retire the async cooperative load before the back-edge so
            // the next loop-head barrier publishes it coherently).
            for (IRBase* postAnchor : producerDrainAnchors) {
                insertProducerTensorDrainBefore(postAnchor, irBuilder, archId);
            }
            if (tailWait != nullptr) {
                IRBase* anchor =
                    (tailWaitNextIt != bb.end()) ? tailWaitNextIt.getNodePtr() : nullptr;
                insertClusterBarrierSignalOnlyBefore(anchor, irBuilder, archId, counter);
            }
            if (tailTL != nullptr) {
                insertClusterBarrierWaitBefore(hoistAboveLeadingWaitCnts(tailTL),
                                               "cluster barrier wait", irBuilder, archId);
            }
        }

        // In a wave-split loop, a copy has only the signal or only the wait.
        if (!splitWaveLoop_)
            for (BasicBlock& bb : func) verifyPhaseCloneHandshakes(bb);

        // The gates above carry placeholder indices (see makeSymbolicSgpr).
        // Resolve them here: downstream, a register is its index alone.
        std::vector<SymbolicOperandFix> fixes;
        const size_t corrected = resolveSymbolicOperands(func, fixes);
        if (corrected != 0) {
            std::string message = "@" + func.getName() + ": resolved " + std::to_string(corrected) +
                                  " symbolic operand(s):";
            for (const SymbolicOperandFix& fix : fixes) {
                message += " " + fix.symbol + " " + std::to_string(fix.fromIdx) + "->" +
                           std::to_string(fix.toIdx);
            }
            emitRemark(passCtx, {OptimizationRemark::Kind::Analysis, getName(),
                                 "ResolvedSymbolicOperands", message});
        }

        // Rule 2 establishes a safe handoff before signal placement. Once all
        // signals are fixed, reuse any later all-path workgroup joins instead
        // of paying for a second rendezvous. In particular, O0 can retain the
        // Python prefetch-prologue barrier that O3's LDS-token rebuild removes.
        // Do not move an existing join or shorten the chosen loop signal lead.
        if (entryJoin.second != nullptr && hasLaterWorkgroupHandoff(entryJoin.second)) {
            BasicBlock* parent = entryJoin.first->getParent();
            parent->eraseIR(BasicBlock::iterator(entryJoin.first));
            parent->eraseIR(BasicBlock::iterator(entryJoin.second));
        }

        return PreservedAnalyses::none();
    }

   private:
    const bool streamKMulticast_ = false;
    const int pgrValue_ = 1;
    const int rule3SignalLeadCycles_ = 100;
    const bool splitWaveLoop_ = false;
    const bool reduceClusterBarrierPerLoop_ = false;
    const bool girFramePipeline_ = false;
};

char InsertClusterBarrierPassImpl::ID = 0;

}  // namespace

std::unique_ptr<Pass> createInsertClusterBarrierPass(bool streamKMulticast, int pgrValue,
                                                     int rule3SignalLeadCycles, bool splitWaveLoop,
                                                     bool reduceClusterBarrierPerLoop,
                                                     bool girFramePipeline) {
    return std::make_unique<InsertClusterBarrierPassImpl>(
        streamKMulticast, pgrValue, rule3SignalLeadCycles, splitWaveLoop,
        reduceClusterBarrierPerLoop, girFramePipeline);
}

namespace cluster_barrier {
namespace test {

Rule3SignalAnchorResult findRule3SignalAnchorByCycleLeadForUnitTest(
    StinkyInstruction* referenceAnchor, BasicBlock::iterator segBegin, IRBase* defaultAnchor,
    const std::unordered_map<const StinkyInstruction*, uint32_t>& cycleMap, int leadCycles,
    int maxLeadCycles, const std::unordered_set<StinkyInstruction*>& priorWaitAnchors, int maxHops,
    StinkyInstruction* loopHead, bool girFramePipeline) {
    const Rule3SignalAnchor found = findRule3SignalAnchorByCycleLead(
        referenceAnchor, segBegin, defaultAnchor, cycleMap, leadCycles, maxLeadCycles,
        priorWaitAnchors, maxHops, loopHead, girFramePipeline);
    return {found.anchor, found.hops, found.crossedLoopHead, found.outOfSegmentNomination};
}

}  // namespace test
}  // namespace cluster_barrier

}  // namespace stinkytofu
