// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/RegionClonePass.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/AsmSetSymbolMap.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

// Enable per-pass debug logging via PassManagerDebugConfig::addDebugOnly("RegionClonePass")
// or `StinkyTofuDebugPass: "RegionClonePass"` in YAML.
#define DEBUG_TYPE "RegionClonePass"

namespace {
using namespace stinkytofu;

// src2 (acc / src C) slot in WMMA/MFMA srcRegs. Update if MFMA layout changes.
constexpr size_t kAcc2SrcIdx = 2;

/// True for an MFMA whose src C (acc) is a real accumulator operand.
bool isMfmaWithAcc(const StinkyInstruction* inst) {
    return inst && inst->getModifier<MFMAModifiers>() && inst->getSrcRegs().size() > kAcc2SrcIdx;
}

/// True if bb's terminator branches to label (the loop back-edge to startLabel).
bool terminatorBranchesTo(BasicBlock* bb, const std::string& label) {
    auto* term = dyn_cast<StinkyInstruction>(bb->getTerminator());
    if (!term) return false;
    for (const auto& src : term->getSrcRegs()) {
        if (src.dataType == StinkyRegister::Type::LiteralString &&
            src.getLiteralString() == label) {
            return true;
        }
    }
    if (auto* ld = term->getModifier<LabelData>()) return ld->label == label;
    return false;
}

/// InsertClusterBarrierPass names wave 0's head `<start>_CBWave0` and points
/// the latch there. The dispatch label itself is no longer the back-edge target.
bool terminatorClosesLoop(BasicBlock* bb, const std::string& startLabel) {
    return terminatorBranchesTo(bb, startLabel) ||
           terminatorBranchesTo(bb, startLabel + "_CBWave0");
}

constexpr int kClusterBarrierId = -3;
constexpr const char* kWaveIdxSymbol = "sgprWaveIdx";
constexpr const char* kSkipLabelPrefix = "label_skipCBPreSignal_";
constexpr const char* kWave0HeadSuffix = "_CBWave0";

StinkyRegister makeSymbolicSgpr(const std::string& symbolicName) {
    StinkyRegister reg(RegType::S, /*regIdx=*/0u, /*regNum=*/1u);
    reg.setSymbolicName(symbolicName);
    return reg;
}

bool isClusterSignalInst(const StinkyInstruction& inst) {
    if (!isBarrierSignal(inst)) return false;
    const auto& srcs = inst.getSrcRegs();
    return !srcs.empty() && srcs[0].dataType == StinkyRegister::Type::LiteralInt &&
           srcs[0].getLiteralInt() == kClusterBarrierId;
}

/// The entrance block of a wave-split loop: compare, branch to the other copy,
/// and the next block is the wave-0 head. It must not be part of the init clone,
/// or a non-zero wave would leave the zero-acc prefix immediately.
bool isWaveDispatchBlock(BasicBlock* bb, BasicBlock* next) {
    if (bb == nullptr || next == nullptr) return false;
    if (next->getLabel() != bb->getLabel() + kWave0HeadSuffix) return false;
    auto* term = dyn_cast<StinkyInstruction>(bb->getTerminator());
    if (term == nullptr || !isBranch(*term)) return false;
    return getBranchTarget(*term).rfind(kSkipLabelPrefix, 0) == 0;
}

BasicBlock* findBlockByLabel(Function& func, const std::string& label) {
    for (BasicBlock& block : func) {
        if (block.getLabel() == label) return &block;
    }
    return nullptr;
}

/// Real instructions, skipping the bare cluster signal that only wave 0 has,
/// so a wave-0 prefix and its copy stay in step.
bool countsForWaveAlign(const StinkyInstruction& inst) {
    if (isPseudoInst(&inst)) return false;
    return !isClusterSignalInst(inst);
}

/// Index of \p marker in the counted stream, or of the next counted instruction
/// when \p marker itself is a wave-0-only signal.
int continuationAlignIndex(BasicBlock* start, const StinkyInstruction* marker) {
    bool seen = false;
    int index = 0;
    for (BasicBlock* bb = start; bb != nullptr; bb = bb->getNext()) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr) continue;
            if (inst == marker) seen = true;
            if (!countsForWaveAlign(*inst)) continue;
            if (seen) return index;
            ++index;
        }
    }
    return -1;
}

StinkyInstruction* alignInstAt(BasicBlock* start, int index) {
    int seen = 0;
    for (BasicBlock* bb = start; bb != nullptr; bb = bb->getNext()) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || !countsForWaveAlign(*inst)) continue;
            if (seen == index) return inst;
            ++seen;
        }
    }
    return nullptr;
}

/// Wrap each bare `s_barrier_signal -3` so the shared init clone, which every
/// wave executes, still lets only wave 0 post the signal.
bool gateBareClusterSignals(const std::vector<BasicBlock*>& blocks, GfxArchID archId,
                            int& gateSerial) {
    std::vector<StinkyInstruction*> bare;
    for (BasicBlock* bb : blocks) {
        StinkyInstruction* prevReal = nullptr;
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (isClusterSignalInst(*inst)) {
                const bool gated = prevReal != nullptr &&
                                   prevReal->getUnifiedOpcode() == GFX::s_cbranch_scc0 &&
                                   getBranchTarget(*prevReal).rfind(kSkipLabelPrefix, 0) == 0;
                if (!gated) bare.push_back(inst);
            }
            prevReal = inst;
        }
    }
    if (bare.empty()) return false;

    static const HwInstDesc labelMCID{
        GFX::LABEL, GFX::LABEL, 0, 0, 0, 0, "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
    const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
    const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_cbranch_scc0, archId);
    if (cmpDesc == nullptr || brDesc == nullptr) return false;

    for (StinkyInstruction* signal : bare) {
        BasicBlock* parent = signal->getParent();
        if (parent == nullptr) continue;
        const std::string skip =
            std::string(kSkipLabelPrefix) + "init" + std::to_string(gateSerial++);
        AsmIRBuilder builder(*parent, archId);
        auto nextIt = std::next(BasicBlock::iterator(signal));
        IRBase* after = (nextIt == parent->end()) ? nullptr : nextIt.getNodePtr();
        StinkyInstruction* skipLbl =
            (after != nullptr) ? builder.create(&labelMCID, after) : builder.create(&labelMCID);
        skipLbl->addModifier<LabelData>(LabelData{skip, /*alignment=*/1});

        StinkyInstruction* brInst = builder.create(brDesc, signal);
        brInst->addSrcReg(StinkyRegister(skip));
        brInst->addModifier<LabelData>(LabelData{skip});
        brInst->addModifier<CommentData>(
            CommentData{"Execute cluster barrier signal for waveID 0"});

        StinkyInstruction* cmpInst = builder.create(cmpDesc, brInst);
        cmpInst->addDestReg(StinkyRegister::getSCCRegister());
        cmpInst->addSrcReg(makeSymbolicSgpr(kWaveIdxSymbol));
        cmpInst->addSrcReg(StinkyRegister(0));
        cmpInst->addModifier<CommentData>(CommentData{"Check for waveID 0"});
    }
    return true;
}

//----------------------------------------------------------------------
// Region discovery: collect startBBs, then compute the region end in-pass.
//----------------------------------------------------------------------

struct RegionRange {
    BasicBlock* startBB;
    BasicBlock* markerBB;
    StinkyInstruction* endInst;
};

/// Find every region matching the spec: collect BBs named startLabel, then
/// compute the end boundary as the last chain head — the last MFMA whose src C
/// (acc) first appears. The scan is bounded to the unrolled-loop body: it stops
/// at the back-edge (the terminator branching back to startLabel).
std::vector<RegionRange> findRegions(Function& func, const std::string& startLabel) {
    std::vector<RegionRange> out;

    std::vector<BasicBlock*> startBBs;
    for (BasicBlock& bb : func) {
        if (bb.getLabel() == startLabel) startBBs.push_back(&bb);
    }

    for (BasicBlock* startBB : startBBs) {
        std::unordered_set<StinkyRegister> seenAccs;
        BasicBlock* boundaryBB = nullptr;
        StinkyInstruction* boundaryInst = nullptr;
        for (BasicBlock* bb = startBB; bb; bb = bb->getNext()) {
            // The entrance compare is not part of the cloned body.
            if (isWaveDispatchBlock(bb, bb->getNext())) {
                if (terminatorClosesLoop(bb, startLabel)) break;
                continue;
            }
            for (IRBase& node : *bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!isMfmaWithAcc(inst)) continue;
                if (!seenAccs.insert(inst->getSrcRegs()[kAcc2SrcIdx]).second) continue;
                boundaryBB = bb;
                boundaryInst = inst;
            }
            if (terminatorClosesLoop(bb, startLabel)) break;
        }
        if (boundaryInst) out.push_back({startBB, boundaryBB, boundaryInst});
    }
    return out;
}

/// Collect BBs from startBB through endBB (inclusive) in physical order.
std::vector<BasicBlock*> collectRegionBBs(BasicBlock* startBB, BasicBlock* endBB) {
    std::vector<BasicBlock*> region;
    for (BasicBlock* bb = startBB; bb; bb = bb->getNext()) {
        region.push_back(bb);
        if (bb == endBB) return region;
    }
    return {};  // endBB not reachable from startBB; caller skips.
}

//----------------------------------------------------------------------
// BB / label / branch helpers
//----------------------------------------------------------------------

/// Split bb at splitPoint into (prefix, suffix); suffix inherits the
/// successors, prefix falls through to suffix.
std::pair<BasicBlock*, BasicBlock*> splitBBAt(Function& func, BasicBlock* bb,
                                              BasicBlock::iterator splitPoint,
                                              const std::string& newLabel) {
    BasicBlock* bb2 = func.createBasicBlockAfter(bb, newLabel);

    auto it = splitPoint;
    while (it != bb->end()) {
        IRBase* node = it.getNodePtr();
        auto next = std::next(it);
        bb->removeIR(node);
        bb2->appendIR(node);
        it = next;
    }

    // Transfer bb's successors to bb2, then add bb -> bb2 fall-through.
    const std::vector<BasicBlock*> oldSuccessors = bb->getSuccessors();
    func.removeSuccessorEdges(*bb);
    for (BasicBlock* succ : oldSuccessors) func.addEdge(bb2, succ);
    func.addEdge(bb, bb2);

    return {bb, bb2};
}

/// Emit a LABEL inst at the start of bb so AsmEmitter prints `labelName:` first.
void insertLabelAtStart(BasicBlock& bb, const std::string& labelName, GfxArchID archId) {
    AsmIRBuilder builder(bb, archId);
    StinkyInstruction* labelInst = builder.createLabel(labelName, /*alignment=*/1);
    if (bb.size() > 1) {
        bb.removeIR(labelInst);
        bb.insertIR(bb.begin(), labelInst);
    }
}

/// Append `s_branch targetLabel` at end of bb and connect the CFG edge.
void appendBranchTo(Function& func, BasicBlock& bb, BasicBlock* targetBB,
                    const std::string& targetLabel, GfxArchID archId) {
    AsmIRBuilder builder(bb, archId);
    StinkyInstruction* br = builder.create(getMCIDByUOp(GFX::s_branch, archId));
    br->addSrcReg(StinkyRegister(targetLabel));
    func.addEdge(&bb, targetBB);
}

//----------------------------------------------------------------------
// Region cloning
//----------------------------------------------------------------------

struct CloneResult {
    std::vector<BasicBlock*> clonedBBs;
    std::map<std::string, std::string> labelMap;  // origLabel -> clonedLabel
};

/// Build the cloned label name for an origin label.
std::string makeClonedLabel(const std::string& specName, const std::string& origLabel,
                            size_t jobIdx) {
    return "label_" + specName + "_" + origLabel + "_" + std::to_string(jobIdx);
}

/// Clone the region into ONE flat BB before insertBeforeBB. A multi-BB origin
/// (e.g. ClusterBarrier handshake) is flattened — safe because the clone runs
/// once and is never re-scheduled, and it avoids intra-clone edge maintenance.
/// Returns labelMap (origLabel -> clonedLabel) for the branch rewrite.
CloneResult cloneRegion(Function& func, const std::vector<BasicBlock*>& origBBs,
                        const std::string& specName, size_t jobIdx, BasicBlock* insertBeforeBB,
                        GfxArchID archId) {
    CloneResult res;
    // startBB must be named (we found it by name in findRegions).
    assert(!origBBs.empty() && !origBBs.front()->getLabel().empty() &&
           "region start BB must have a name");

    const std::string headerLabel = makeClonedLabel(specName, origBBs.front()->getLabel(), jobIdx);
    res.labelMap[origBBs.front()->getLabel()] = headerLabel;
    BasicBlock* clonedBB = func.createBasicBlockBefore(insertBeforeBB, headerLabel);
    insertLabelAtStart(*clonedBB, headerLabel, archId);

    AsmIRBuilder builder(*clonedBB, archId);
    for (size_t i = 0; i < origBBs.size(); ++i) {
        // BB[0]'s label is the header; later BBs' labels become internal
        // (renamed) labels so intra-region branches resolve.
        if (i > 0 && !origBBs[i]->getLabel().empty()) {
            const std::string cl = makeClonedLabel(specName, origBBs[i]->getLabel(), jobIdx);
            res.labelMap[origBBs[i]->getLabel()] = cl;
            builder.createLabel(cl, /*alignment=*/1);
        }
        for (IRBase& node : *origBBs[i]) {
            // Labels are re-emitted via getLabel() above; skip pseudo insts
            // (LABEL/PHI/FENCE) when copying the body.
            if (auto* inst = dyn_cast<StinkyInstruction>(&node)) {
                if (isPseudoInst(inst)) continue;
            }
            IRBase* cloned = node.clone();
            if (cloned) clonedBB->appendIR(cloned);
        }
    }
    res.clonedBBs.push_back(clonedBB);
    return res;
}

/// Redirect intra-region branches in the flat clone to the cloned labels
/// (escaping branches keep their targets). Scans every inst, not just the
/// terminator, because the flat clone can hold mid-block branches.
void rewriteInternalBranches(const std::vector<BasicBlock*>& clonedBBs,
                             const std::map<std::string, std::string>& labelMap) {
    for (BasicBlock* bb : clonedBBs) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;
            // Branch label may sit at any srcReg (e.g. SCC takes srcReg[0]).
            for (size_t s = 0; s < inst->getSrcRegs().size(); ++s) {
                const auto& src = inst->getSrcRegs()[s];
                if (src.dataType != StinkyRegister::Type::LiteralString) continue;
                auto it = labelMap.find(src.getLiteralString());
                if (it != labelMap.end()) {
                    inst->setSrcReg(s, StinkyRegister(it->second));
                }
            }
            // Some rocisa branches carry the label in a LabelData modifier.
            if (auto* ld = inst->getModifier<LabelData>()) {
                auto it = labelMap.find(ld->label);
                if (it != labelMap.end()) ld->label = it->second;
            }
        }
    }
}

/// Rewrite the terminator's label operand oldLabel -> newLabel in `bb`.
void rewriteLabelRefsInBB(BasicBlock& bb, const std::string& oldLabel,
                          const std::string& newLabel) {
    IRBase* term = bb.getTerminator();
    if (!term) return;
    auto* inst = dyn_cast<StinkyInstruction>(term);
    if (!inst) return;
    for (size_t s = 0; s < inst->getSrcRegs().size(); ++s) {
        const auto& src = inst->getSrcRegs()[s];
        if (src.dataType == StinkyRegister::Type::LiteralString &&
            src.getLiteralString() == oldLabel) {
            inst->setSrcReg(s, StinkyRegister(newLabel));
        }
    }
    if (auto* ld = inst->getModifier<LabelData>()) {
        if (ld->label == oldLabel) ld->label = newLabel;
    }
}

/// Redirect every forward entry of the region, i.e. every edge into origStartBB from a block in
/// front of it, to firstClonedBB. The entry need not be the physical predecessor: the dispatch of a
/// WmmaHiPrecPhase copy branches over the copy, whose tail then precedes the region but does not
/// enter it. Back-edges (from origStartBB or later blocks) stay.
void rerouteEntryPredToClonedRegion(Function& func, BasicBlock* origStartBB,
                                    BasicBlock* firstClonedBB, BasicBlock* prevPhysicalPred,
                                    const std::string& origStartLabel,
                                    const std::string& firstClonedLabel) {
    for (BasicBlock* bb = prevPhysicalPred; bb; bb = bb->getPrev()) {
        rewriteLabelRefsInBB(*bb, origStartLabel, firstClonedLabel);
        const auto& succs = bb->getSuccessors();
        if (std::find(succs.begin(), succs.end(), origStartBB) == succs.end()) continue;
        bb->removeSuccessor(origStartBB);
        origStartBB->removePredecessor(bb);
        func.addEdge(bb, firstClonedBB);
    }
}

//----------------------------------------------------------------------
// Per-spec post-clone transforms
//----------------------------------------------------------------------

/// InitCIterWmma: zero src C on each chain head (first MFMA whose src C acc is
/// seen); later writes to the same acc keep accumulating.
void initCIterWmma_zeroChainHeads(const std::vector<BasicBlock*>& clonedBBs) {
    std::unordered_set<StinkyRegister> seenAccs;
    for (BasicBlock* bb : clonedBBs) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!isMfmaWithAcc(inst)) continue;
            if (!seenAccs.insert(inst->getSrcRegs()[kAcc2SrcIdx]).second) continue;
            inst->setSrcReg(kAcc2SrcIdx, StinkyRegister(0));
        }
    }
}

using PostCloneFn = void (*)(const std::vector<BasicBlock*>&);

/// spec.name -> per-kind post-clone transform. Adding a new kind = add one entry.
PostCloneFn postCloneFor(const std::string& specName) {
    static const std::unordered_map<std::string, PostCloneFn> kRecipes = {
        {"InitCIterWmma", &initCIterWmma_zeroChainHeads},
    };
    auto it = kRecipes.find(specName);
    return it == kRecipes.end() ? nullptr : it->second;
}

//----------------------------------------------------------------------
// Per-region driver
//----------------------------------------------------------------------

/// Clone one region into a stage placed before it, then reroute pre-region
/// entries through the clone. Returns false if skipped (logged inline).
bool cloneOneRegion(Function& func, const CloneSpec& spec, size_t jobIdx, const RegionRange& region,
                    GfxArchID archId, bool& insertedSymbolic, int& gateSerial) {
    // 1. Re-derive boundaryBB (an earlier job's split may have moved this inst).
    BasicBlock* boundaryBB = region.endInst->getParent();
    if (!boundaryBB) return false;

    const std::string targetLabel = "label_" + spec.name + "_target_" + std::to_string(jobIdx);

    // 2. Split after the boundary; the suffix (targetLabel) is where the clone
    //    tail branches to (step 8), so first entry skips the origin region.
    BasicBlock::iterator splitPoint(region.endInst);
    ++splitPoint;
    auto [_unused, bb2] = splitBBAt(func, boundaryBB, splitPoint, targetLabel);
    (void)_unused;  // == boundaryBB
    insertLabelAtStart(*bb2, targetLabel, archId);

    // 3. Collect region BBs (startBB..boundaryBB). A wave-split entrance is only
    // the compare/branch, so the clone starts at the wave-0 body. Leaving the
    // branch in the clone would send every non-zero wave out of the zero-acc
    // prefix.
    auto origRegion = collectRegionBBs(region.startBB, boundaryBB);
    BasicBlock* wave0BB = nullptr;
    BasicBlock* loop1BB = nullptr;
    if (origRegion.size() >= 2 && isWaveDispatchBlock(origRegion[0], origRegion[1])) {
        wave0BB = origRegion[1];
        if (auto* term = dyn_cast<StinkyInstruction>(origRegion[0]->getTerminator()))
            loop1BB = findBlockByLabel(func, getBranchTarget(*term));
        origRegion.erase(origRegion.begin());
    }
    if (origRegion.empty()) {
        PASS_DEBUG(std::cerr << "  job " << jobIdx << " (" << spec.name
                             << "): empty region; skip\n");
        return false;
    }

    // 4. Snapshot pre-region predecessor + start label before cloning shifts
    //    physical order (getPrev would change).
    BasicBlock* prevPhysicalPred = region.startBB->getPrev();
    const std::string origStartLabel = region.startBB->getLabel();

    // 5. Clone the region into a flat BB placed before startBB.
    CloneResult cr = cloneRegion(func, origRegion, spec.name, jobIdx, region.startBB, archId);
    if (cr.clonedBBs.empty()) return false;

    // 6. Inside the clone, redirect intra-region branches to cloned labels.
    rewriteInternalBranches(cr.clonedBBs, cr.labelMap);

    // 7. Per-kind post-clone transform (e.g. InitCIterWmma zeroes chain heads).
    if (PostCloneFn fn = postCloneFor(spec.name)) {
        fn(cr.clonedBBs);
    }

    // The shared init clone runs for every wave. A bare signal copied from the
    // wave-0 body has to grow its check back, and the tail has to send non-zero
    // waves into the other copy instead of back into wave 0.
    if (gateBareClusterSignals(cr.clonedBBs, archId, gateSerial)) insertedSymbolic = true;

    std::string waveNzTail;
    if (wave0BB != nullptr && loop1BB != nullptr) {
        StinkyInstruction* continuation = nullptr;
        for (IRBase& node : *bb2) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst != nullptr && !isPseudoInst(inst)) {
                continuation = inst;
                break;
            }
        }
        if (continuation == nullptr && bb2->getNext() != nullptr) {
            for (IRBase& node : *bb2->getNext()) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst != nullptr && !isPseudoInst(inst)) {
                    continuation = inst;
                    break;
                }
            }
        }
        const int index =
            (continuation != nullptr) ? continuationAlignIndex(wave0BB, continuation) : -1;
        StinkyInstruction* parallel = (index >= 0) ? alignInstAt(loop1BB, index) : nullptr;
        if (parallel != nullptr && parallel->getParent() != nullptr) {
            waveNzTail = targetLabel + "_waveNz";
            AsmIRBuilder nzBuilder(*parallel->getParent(), archId);
            static const HwInstDesc labelMCID{
                GFX::LABEL, GFX::LABEL, 0,       0,
                0,          0,          "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
            StinkyInstruction* nzLbl = nzBuilder.create(&labelMCID, parallel);
            nzLbl->addModifier<LabelData>(LabelData{waveNzTail, /*alignment=*/1});
            // The label sits mid-block until the next CFG build. Point the edge at
            // the block that contains it so the branch is not a dangling target.
            func.addEdge(cr.clonedBBs.back(), parallel->getParent());
        }
    }

    // 8. Branch the clone tail to targetLabel (skip origin on first entry).
    //    A wave-split loop sends wave 0 there and every other wave to the
    //    matching point in the copied body.
    BasicBlock& cloneTail = *cr.clonedBBs.back();
    if (!waveNzTail.empty()) {
        AsmIRBuilder tailBuilder(cloneTail, archId);
        const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
        const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_cbranch_scc0, archId);
        const HwInstDesc* jumpDesc = getMCIDByUOp(GFX::s_branch, archId);
        if (cmpDesc != nullptr && brDesc != nullptr && jumpDesc != nullptr) {
            StinkyInstruction* cmpInst = tailBuilder.create(cmpDesc);
            cmpInst->addDestReg(StinkyRegister::getSCCRegister());
            cmpInst->addSrcReg(makeSymbolicSgpr(kWaveIdxSymbol));
            cmpInst->addSrcReg(StinkyRegister(0));
            cmpInst->addModifier<CommentData>(CommentData{"Check for waveID 0"});

            StinkyInstruction* brInst = tailBuilder.create(brDesc);
            brInst->addSrcReg(StinkyRegister(waveNzTail));
            brInst->addModifier<LabelData>(LabelData{waveNzTail});
            brInst->addModifier<CommentData>(
                CommentData{"Execute cluster barrier signal for waveID 0"});

            StinkyInstruction* jump = tailBuilder.create(jumpDesc);
            jump->addSrcReg(StinkyRegister(targetLabel));
            jump->addModifier<LabelData>(LabelData{targetLabel});
            func.addEdge(&cloneTail, bb2);
            insertedSymbolic = true;
        } else {
            appendBranchTo(func, cloneTail, bb2, targetLabel, archId);
        }
    } else {
        appendBranchTo(func, cloneTail, bb2, targetLabel, archId);
    }

    // 9. Reroute pre-region forward entries to land in the clone.
    const std::string& firstClonedLabel = cr.labelMap.count(origStartLabel)
                                              ? cr.labelMap[origStartLabel]
                                              : cr.clonedBBs.front()->getLabel();
    rerouteEntryPredToClonedRegion(func, region.startBB, cr.clonedBBs.front(), prevPhysicalPred,
                                   origStartLabel, firstClonedLabel);

    PASS_DEBUG(std::cerr << "  job " << jobIdx << " (" << spec.name << "): cloned "
                         << origRegion.size() << " BB(s) (region from [" << origStartLabel
                         << "])\n");
    return true;
}

bool regCovers(const StinkyRegister& r, RegType type, int idx) {
    if (idx < 0 || !r.isRegister() || r.reg.type != type) return false;
    const int lo = static_cast<int>(r.reg.idx);
    return idx >= lo && idx < lo + std::max<int>(1, r.reg.num);
}

bool readsSgpr(const StinkyInstruction& inst, int idx) {
    for (const auto& s : inst.getSrcRegs())
        if (regCovers(s, RegType::S, idx)) return true;
    return false;
}

bool writesSgpr(const StinkyInstruction& inst, int idx) {
    for (const auto& d : inst.getDestRegs())
        if (regCovers(d, RegType::S, idx)) return true;
    return false;
}

bool hiPrecWritesScc(const StinkyInstruction& inst) {
    if (inst.is(InstFlag::IF_ImplicitWriteSCC)) return true;
    for (const auto& d : inst.getDestRegs())
        if (d.isRegister() && d.reg.type == RegType::SCC) return true;
    return false;
}

bool hiPrecReadsScc(const StinkyInstruction& inst) {
    if (inst.is(InstFlag::IF_ImplicitReadSCC)) return true;
    for (const auto& s : inst.getSrcRegs())
        if (s.isRegister() && s.reg.type == RegType::SCC) return true;
    return false;
}

/// True when any CFG path starting right after \p toggle reads SCC before another non-erased
/// instruction writes it. Erased toggles do not kill SCC because they are removed too. A path that
/// leaves \p func with SCC unwritten counts as a read: the code behind it is not visible here.
bool hiPrecSccLiveAfter(Function& func, StinkyInstruction* toggle,
                        const std::unordered_set<const StinkyInstruction*>& erasedToggles) {
    BasicBlock* startBB = toggle->getParent();
    if (startBB == nullptr) return true;

    std::unordered_set<const BasicBlock*> visited;
    std::vector<std::pair<BasicBlock*, BasicBlock::iterator>> work;
    work.emplace_back(startBB, std::next(BasicBlock::iterator(toggle)));

    while (!work.empty()) {
        auto [bb, it] = work.back();
        work.pop_back();
        bool killed = false;
        StinkyInstruction* lastInst = nullptr;
        for (; it != bb->end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(&*it);
            if (inst == nullptr || isPseudoInst(inst) || erasedToggles.count(inst)) continue;
            lastInst = inst;
            if (hiPrecReadsScc(*inst)) return true;
            if (hiPrecWritesScc(*inst) || isEndOfFunction(*inst)) {
                killed = true;
                break;
            }
            if (isBranch(*inst)) {
                const std::string target = getBranchTarget(*inst);
                BasicBlock* tb = target.empty() ? nullptr : findBlockByLabel(func, target);
                if (tb == nullptr) return true;
                if (visited.insert(tb).second) work.emplace_back(tb, tb->begin());
                if (!isConditionalBranch(*inst)) {
                    killed = true;
                    break;
                }
            }
        }
        if (killed) continue;
        for (BasicBlock* succ : bb->getSuccessors()) {
            if (visited.insert(succ).second) work.emplace_back(succ, succ->begin());
        }
        const bool fallsThrough =
            lastInst == nullptr || !((isBranch(*lastInst) && !isConditionalBranch(*lastInst)) ||
                                     isEndOfFunction(*lastInst));
        if (fallsThrough) {
            if (bb->getNext() == nullptr) return true;
            if (visited.insert(bb->getNext()).second)
                work.emplace_back(bb->getNext(), bb->getNext()->begin());
        }
    }
    return false;
}

// The value of an integer literal operand, given as an int or as a numeric string
// (rocisa passes hex literals such as "0x80808080" as strings).
std::optional<int32_t> hiPrecLiteral(const StinkyRegister& r) {
    if (r.dataType == StinkyRegister::Type::LiteralInt) return r.getLiteralInt();
    if (r.dataType != StinkyRegister::Type::LiteralString) return std::nullopt;
    const std::string text = r.getLiteralString();
    char* end = nullptr;
    const long long v = std::strtoll(text.c_str(), &end, 0);
    if (text.empty() || *end != '\0' || v < INT32_MIN || v > UINT32_MAX) return std::nullopt;
    return static_cast<int32_t>(static_cast<uint32_t>(v));
}

//----------------------------------------------------------------------
// WmmaHiPrecPhase: loop versioning for WmmaHiPrec FlipNegate
//----------------------------------------------------------------------
//
// FlipNegate seeds sgprHiPrecParity with the wave's coin (0 or the flip literal) and every K step
// XORs the flipped operand with it, then toggles it (s_xor parity, parity, <flip>). The phase is
// fixed for the whole loop, so the recipe gives the loop one copy per coin, each with the phase
// folded in:
//
//     dispatch: s_cmp_eq_u32 parity, 0 ; s_cbranch_scc1 loop     (coin 0 -> the original)
//     copy:     loop with parity == flip: XORs of the steps where the mask is 0 removed,
//               the others keep reading parity (it holds the flip value) ; s_branch exit
//     loop:     the original with parity == 0: XORs of the steps where the mask is 0 removed,
//               the others XOR with the flip literal
//
// In both versions the step toggles are removed: parity keeps the coin through the loop, which
// is the value the original has at every exit when each exit follows an even number of toggles
// (checked: every branch leaving the loop or the InitCIterWmma head, and every back-edge, must
// see an even count; otherwise the recipe changes nothing). The InitCIterWmma head right before
// the loop (its peeled first steps) is part of the region and is copied too.
//
// With the scheduler on, the backend runs this recipe before it, so each version is scheduled and
// gets its memory waits with its own XORs. InitCIterWmma then peels a head for both versions.
// Without the scheduler it runs with the other jobs. Both are before the ALU wait / hazard passes,
// so removing VALUs here is safe.

constexpr const char* kHiPrecPhaseName = "WmmaHiPrecPhase";
constexpr const char* kHiPrecParitySym = "sgprHiPrecParity";

/// The numeric SGPR bound to \p name by `.set`, -1 when missing or bound to different values.
int hiPrecSymIdx(Function& func, const char* name) {
    int idx = -1;
    for (BasicBlock& bb : func) {
        for (IRBase& node : bb) {
            auto* d = dyn_cast<AsmDirective>(&node);
            if (d == nullptr || d->kind != AsmDirectiveKind::SET || d->symbol != name) continue;
            const std::string& v = d->value;
            char* end = nullptr;
            const long n = std::strtol(v.c_str(), &end, 0);
            if (v.empty() || end == nullptr || *end != '\0') continue;  // UNDEF etc.
            if (idx >= 0 && idx != n) return -1;
            idx = static_cast<int>(n);
        }
    }
    return idx;
}

const std::string* labelOf(const StinkyInstruction& inst) {
    if (!isLabel(inst)) return nullptr;
    const auto* ld = inst.getModifier<LabelData>();
    return ld ? &ld->label : nullptr;
}

/// True when a path that leaves \p pred for a block other than \p target reads one of \p vgprs
/// before writing it, inside the loop or after it. An EXEC write on such a path counts as a read: a
/// later write may then cover only some of the flipped lanes. Code outside the function the pass
/// runs on (the scheduled region) is not seen: whoever enables the move has to rule that out.
bool readOnOtherPath(BasicBlock* pred, BasicBlock* target,
                     const std::unordered_set<uint32_t>& vgprs) {
    std::unordered_map<BasicBlock*, std::unordered_set<uint32_t>> seen;
    std::vector<std::pair<BasicBlock*, std::unordered_set<uint32_t>>> work;
    for (BasicBlock* succ : pred->getSuccessors())
        if (succ != target) work.emplace_back(succ, vgprs);
    while (!work.empty()) {
        auto [bb, live] = std::move(work.back());
        work.pop_back();
        auto& done = seen[bb];
        for (uint32_t v : done) live.erase(v);
        done.insert(live.begin(), live.end());
        for (IRBase& node : *bb) {
            if (live.empty()) break;
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            auto anyReg = [&](const StinkyRegister& r, auto&& fn) {
                if (!r.isRegister() || r.reg.type != RegType::V) return false;
                for (uint32_t k = 0; k < std::max<uint32_t>(1, r.reg.num); ++k)
                    if (fn(r.reg.idx + k)) return true;
                return false;
            };
            for (const StinkyRegister& r : inst->getSrcRegs())
                if (anyReg(r, [&](uint32_t v) { return live.count(v) != 0; })) return true;
            if (writesExec(*inst)) return true;
            for (const StinkyRegister& r : inst->getDestRegs())
                anyReg(r, [&](uint32_t v) {
                    live.erase(v);
                    return false;
                });
        }
        if (live.empty()) continue;
        for (BasicBlock* succ : bb->getSuccessors()) work.emplace_back(succ, live);
    }
    return false;
}

/// Move the operand-flip XORs a block starts with into the blocks that run before it.
///
/// The copy flips the FIRST K step of each stage, so its XORs sit between the stage start and the
/// stage's first WMMAs, and the DAG scheduler cannot move them out: it schedules one block at a
/// time. The stage before has already loaded the operand and has no XOR of its own, so the XORs
/// can co-issue with its WMMAs instead. At most \p maxPerBlock XORs leave each block, the ones in
/// front in program order, i.e. those the earliest WMMAs read.
///
/// An XOR `v ^= parity` leaves its block only when nothing in front of it in the block touches v or
/// writes EXEC (it would flip other lanes in the block before), and only when every predecessor is
/// in the copy. It is then executed once on every path into the block. It also runs when a
/// predecessor goes elsewhere: to another stage or out of the loop. So nothing is moved when such a
/// path reads an operand first (readOnOtherPath), e.g. a no-load loop. The XORs of the loop header
/// go both into the back-edge block and into \p entryBB, the new block in front of the copy.
size_t hoistFlipXors(const std::vector<BasicBlock*>& copyBBs, BasicBlock* entryBB, int parity,
                     int maxPerBlock) {
    const std::unordered_set<BasicBlock*> copySet(copyBBs.begin(), copyBBs.end());
    std::vector<std::pair<BasicBlock*, std::vector<StinkyInstruction*>>> plan;
    for (BasicBlock* bb : copyBBs) {
        const auto& preds = bb->getPredecessors();
        if (preds.empty() || !std::all_of(preds.begin(), preds.end(), [&](BasicBlock* p) {
                return p == entryBB || copySet.count(p) != 0;
            }))
            continue;
        std::unordered_set<uint32_t> touched;
        std::vector<StinkyInstruction*> xors;
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (static_cast<int>(xors.size()) >= maxPerBlock || writesExec(*inst)) break;
            const auto& dests = inst->getDestRegs();
            const bool flips =
                inst->getUnifiedOpcode() == GFX::v_xor_b32 && readsSgpr(*inst, parity) &&
                dests.size() == 1 && dests[0].isRegister() && dests[0].reg.type == RegType::V &&
                dests[0].reg.num == 1 &&
                std::any_of(inst->getSrcRegs().begin(), inst->getSrcRegs().end(),
                            [&](const StinkyRegister& r) {
                                return regCovers(r, RegType::V, static_cast<int>(dests[0].reg.idx));
                            });
            if (flips && touched.count(dests[0].reg.idx) == 0) xors.push_back(inst);
            auto touch = [&](const StinkyRegister& r) {
                if (!r.isRegister() || r.reg.type != RegType::V) return;
                for (uint32_t k = 0; k < std::max<uint32_t>(1, r.reg.num); ++k)
                    touched.insert(r.reg.idx + k);
            };
            for (const auto& r : inst->getSrcRegs()) touch(r);
            for (const auto& r : dests) touch(r);
        }
        if (!xors.empty()) plan.emplace_back(bb, std::move(xors));
    }

    for (const auto& [bb, xors] : plan) {
        std::unordered_set<uint32_t> operands;
        for (const StinkyInstruction* x : xors) operands.insert(x->getDestRegs()[0].reg.idx);
        for (BasicBlock* pred : bb->getPredecessors())
            if (readOnOtherPath(pred, bb, operands)) return 0;
    }

    // Planned on the untouched blocks, so an XOR is moved over one block boundary only.
    size_t moved = 0;
    for (auto& [bb, xors] : plan) {
        // A branch to the next block makes two edges from one predecessor: flip once, not twice.
        std::unordered_set<BasicBlock*> done;
        for (BasicBlock* pred : bb->getPredecessors()) {
            if (!done.insert(pred).second) continue;
            // In front of the branches that end the block.
            BasicBlock::iterator pos = pred->end();
            for (auto it = pred->begin(); it != pred->end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(&*it);
                if (inst != nullptr && isBranch(*inst)) {
                    if (pos == pred->end()) pos = it;
                } else {
                    pos = pred->end();
                }
            }
            for (StinkyInstruction* x : xors) pred->insertIR(pos, x->clone());
        }
        for (StinkyInstruction* x : xors) bb->eraseIR(BasicBlock::iterator(x));
        moved += xors.size();
    }
    return moved;
}

bool cloneHiPrecPhase(Function& func, const std::string& label, GfxArchID archId, size_t& jobIdx,
                      int preResolvedParity = -1, int hoistXors = 0) {
    auto fail = [&](const std::string& why) {
        PASS_DEBUG(std::cerr << "[RegionClonePass] " << kHiPrecPhaseName << " (" << label
                             << "): " << why << "; recipe off\n");
        return false;
    };
    const int parity =
        preResolvedParity >= 0 ? preResolvedParity : hiPrecSymIdx(func, kHiPrecParitySym);
    if (parity < 0) return fail("sgprHiPrecParity not found");
    BasicBlock* loopBB = findBlockByLabel(func, label);
    if (loopBB == nullptr) return fail("no loop label");
    if (isWaveDispatchBlock(loopBB, loopBB->getNext()))
        return fail("wave-split loop is not supported");
    BasicBlock* startBB = loopBB;
    if (BasicBlock* prev = loopBB->getPrev();
        prev != nullptr && prev->getLabel().rfind("label_InitCIterWmma_", 0) == 0)
        startBB = prev;

    std::vector<BasicBlock*> region;
    bool closed = false;
    for (BasicBlock* bb = startBB; bb != nullptr && !closed; bb = bb->getNext()) {
        region.push_back(bb);
        closed = bb != startBB || startBB == loopBB ? terminatorClosesLoop(bb, label) : false;
    }
    if (!closed) return fail("no back-edge");
    BasicBlock* exitBB = region.back()->getNext();
    if (exitBB == nullptr || exitBB->getLabel().empty()) return fail("no labelled loop exit");
    std::unordered_set<BasicBlock*> regionSet(region.begin(), region.end());

    // Walk the region in program order. rel = toggles seen since the segment start (mod 2);
    // the InitCIterWmma head and the loop each start at the coin value (rel 0).
    enum Action { None, XorRel0, XorRel1, Toggle };
    std::vector<StinkyInstruction*> seq;
    std::vector<Action> act;
    std::map<std::string, int> labelRel;
    std::vector<std::pair<std::string, int>> branches;
    std::optional<int32_t> flip;
    StinkyRegister parityReg;
    bool haveParityReg = false;
    bool sccKnown = false;
    int rel = 0;
    for (BasicBlock* bb : region) {
        if (bb == loopBB) rel = 0;
        if (!bb->getLabel().empty()) labelRel[bb->getLabel()] = rel;
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr) continue;
            if (const std::string* l = labelOf(*inst)) {
                labelRel[*l] = rel;
                continue;
            }
            if (isPseudoInst(inst)) continue;
            if (!sccKnown) {
                // The dispatch clobbers SCC before the region: it must be dead there.
                if (hiPrecReadsScc(*inst) || isBranch(*inst)) return fail("SCC live at the start");
            }
            Action a = None;
            if (writesSgpr(*inst, parity)) {
                const auto& srcs = inst->getSrcRegs();
                std::optional<int32_t> lit;
                for (const auto& r : srcs)
                    if (auto v = hiPrecLiteral(r); v && *v != 0) lit = v;
                if (inst->getUnifiedOpcode() != GFX::s_xor_b32 || !lit || srcs.size() != 2 ||
                    !readsSgpr(*inst, parity))
                    return fail("a parity write is not a literal toggle");
                if (flip && *flip != *lit) return fail("the step toggles use different literals");
                flip = lit;
                if (!haveParityReg) {
                    parityReg = inst->getDestRegs()[0];
                    haveParityReg = true;
                }
                a = Toggle;
                rel ^= 1;
            } else if (readsSgpr(*inst, parity)) {
                if (inst->getUnifiedOpcode() != GFX::v_xor_b32)
                    return fail("parity read by something other than v_xor_b32");
                // An XOR with mask 0 is erased below, so it must leave its register unchanged.
                const auto& d = inst->getDestRegs();
                const auto& s = inst->getSrcRegs();
                if (d.size() != 1 || std::find(s.begin(), s.end(), d[0]) == s.end())
                    return fail("a flip is not in place");
                a = rel ? XorRel1 : XorRel0;
            }
            if (!sccKnown && a != Toggle) sccKnown = hiPrecWritesScc(*inst);
            if (isBranch(*inst)) branches.emplace_back(getBranchTarget(*inst), rel);
            seq.push_back(inst);
            act.push_back(a);
        }
    }
    if (!flip || !haveParityReg) return fail("no step toggle in the loop");
    if (!sccKnown) return fail("SCC not rewritten in the region");
    std::unordered_set<const StinkyInstruction*> erasedToggles;
    std::vector<StinkyInstruction*> toggleList;
    for (size_t i = 0; i < seq.size(); ++i)
        if (act[i] == Toggle) {
            erasedToggles.insert(seq[i]);
            toggleList.push_back(seq[i]);
        }
    for (StinkyInstruction* toggle : toggleList)
        if (hiPrecSccLiveAfter(func, toggle, erasedToggles))
            return fail("SCC from a step toggle is live");
    for (const auto& [target, r] : branches) {
        auto it = labelRel.find(target);
        const int want = it == labelRel.end() ? 0 : it->second;  // leaving: even toggles
        if (r != want) return fail("odd toggles at a branch to " + target);
    }
    if (rel != 0) return fail("odd toggles at the loop end");
    // Only the region start may be entered from outside, and only by the last instruction of a
    // block: the dispatch below takes over no other branch.
    const std::string startLabel = startBB->getLabel();
    for (BasicBlock& bb : func) {
        if (regionSet.count(&bb)) continue;
        for (IRBase& node : bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || !isBranch(*inst)) continue;
            const std::string t = getBranchTarget(*inst);
            if (t != startLabel && labelRel.count(t))
                return fail("a branch enters the loop at " + t);
            if (t == startLabel && inst != bb.getTerminator())
                return fail("a branch inside a block enters the loop");
        }
    }

    // The blocks that enter the region from outside, before the copy changes the CFG.
    std::vector<BasicBlock*> entering;
    for (BasicBlock* p : startBB->getPredecessors())
        if (!regionSet.count(p)) entering.push_back(p);

    // A branch into the middle of a region BB has no CFG edge to add; refuse it.
    std::unordered_set<std::string> regionBBLabels;
    for (BasicBlock* bb : region)
        if (!bb->getLabel().empty()) regionBBLabels.insert(bb->getLabel());
    for (const auto& [target, r] : branches) {
        (void)r;
        if (labelRel.count(target) && !regionBBLabels.count(target))
            return fail("branch to a mid-block label " + target);
    }

    // Copy: one BB per region BB, placed before the region start, every label kept
    // (renamed). The copy gets the same CFG edges CFGBuilderPass would build (branch
    // targets and fall-through), so WaitDataflow sees the copy's own back-edge.
    const std::string tag = std::string(kHiPrecPhaseName) + "_" + std::to_string(jobIdx++);
    const std::string labelPrefix = "label_" + tag + "_";
    std::map<std::string, std::string> labelMap;
    for (const auto& [l, r] : labelRel) {
        (void)r;
        labelMap[l] = labelPrefix + l;
    }
    std::vector<BasicBlock*> copyBBs;
    for (size_t i = 0; i < region.size(); ++i) {
        const std::string name = region[i]->getLabel().empty()
                                     ? labelPrefix + "bb" + std::to_string(i)
                                     : labelMap[region[i]->getLabel()];
        BasicBlock* cb = func.createBasicBlockBefore(startBB, name);
        insertLabelAtStart(*cb, name, archId);
        copyBBs.push_back(cb);
    }
    std::unordered_set<BasicBlock*> copySet(copyBBs.begin(), copyBBs.end());
    std::vector<StinkyInstruction*> copySeq;
    for (size_t i = 0; i < region.size(); ++i) {
        BasicBlock* bb = region[i];
        BasicBlock* cb = copyBBs[i];
        AsmIRBuilder builder(*cb, archId);
        bool first = true;
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst != nullptr) {
                if (const std::string* l = labelOf(*inst)) {
                    // A block's own label is emitted by insertLabelAtStart.
                    if (!(first && *l == bb->getLabel()))
                        builder.createLabel(labelMap[*l], /*alignment=*/1);
                    first = false;
                    continue;
                }
                first = false;
                if (isPseudoInst(inst)) continue;
            }
            IRBase* cloned = node.clone();
            if (cloned == nullptr) continue;
            cb->appendIR(cloned);
            if (auto* ci = dyn_cast<StinkyInstruction>(cloned)) copySeq.push_back(ci);
        }
    }
    if (copySeq.size() != seq.size()) {
        // The copy is already in the function and cannot be undone, so do not go on.
        STINKY_UNREACHABLE("RegionClonePass: the WmmaHiPrec loop copy does not match its region");
    }
    rewriteInternalBranches(copyBBs, labelMap);
    nameCopiedDivergentLabels(func, labelMap);

    // CFG edges of the copy: branch targets, then fall-through to the next copy BB.
    for (size_t i = 0; i < copyBBs.size(); ++i) {
        BasicBlock* cb = copyBBs[i];
        StinkyInstruction* term = nullptr;
        for (IRBase& node : *cb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            term = inst;
            if (!isBranch(*inst)) continue;
            const std::string target = getBranchTarget(*inst);
            if (target.empty()) continue;
            if (BasicBlock* tb = findBlockByLabel(func, target)) func.addEdge(cb, tb);
        }
        const bool fallsThrough =
            term == nullptr ||
            !((isBranch(*term) && !isConditionalBranch(*term)) || isEndOfFunction(*term));
        if (fallsThrough && i + 1 < copyBBs.size()) func.addEdge(cb, copyBBs[i + 1]);
    }
    appendBranchTo(func, *copyBBs.back(), exitBB, exitBB->getLabel(), archId);

    // Fold the phase in: the original runs with parity 0, the copy with parity == flip.
    const StinkyRegister flipLit(static_cast<int>(*flip));
    size_t removed = 0;
    for (size_t i = 0; i < seq.size(); ++i) {
        for (int version = 0; version < 2; ++version) {
            StinkyInstruction* inst = version == 0 ? seq[i] : copySeq[i];
            const bool maskZero =
                (act[i] == XorRel0 && version == 0) || (act[i] == XorRel1 && version == 1);
            if (act[i] == Toggle || maskZero) {
                BasicBlock* bb = inst->getParent();
                bb->eraseIR(BasicBlock::iterator(inst));
                ++removed;
            } else if (version == 0 && act[i] == XorRel1) {
                for (size_t s = 0; s < inst->getSrcRegs().size(); ++s)
                    if (regCovers(inst->getSrcRegs()[s], RegType::S, parity))
                        inst->setSrcReg(s, flipLit);
            }
        }
    }

    // Dispatch before the copy: coin 0 skips it.
    const std::string dispLabel = "label_" + tag + "_dispatch";
    BasicBlock* disp = func.createBasicBlockBefore(copyBBs.front(), dispLabel);
    insertLabelAtStart(*disp, dispLabel, archId);
    {
        AsmIRBuilder builder(*disp, archId);
        StinkyInstruction* cmp = builder.create(getMCIDByUOp(GFX::s_cmp_eq_u32, archId));
        cmp->addDestReg(StinkyRegister::getSCCRegister());
        cmp->addSrcReg(parityReg);
        cmp->addSrcReg(StinkyRegister(0));
        cmp->addModifier<CommentData>(CommentData{"WmmaHiPrec: wave coin 0 ?"});
        StinkyInstruction* br = builder.create(getMCIDByUOp(GFX::s_cbranch_scc1, archId));
        br->addSrcReg(StinkyRegister(startLabel));
        br->addModifier<LabelData>(LabelData{startLabel});
        br->addModifier<CommentData>(CommentData{"WmmaHiPrec: coin 0 runs the original loop"});
    }
    for (BasicBlock& bb : func)
        if (&bb != disp && !copySet.count(&bb) && !regionSet.count(&bb))
            rewriteLabelRefsInBB(bb, startLabel, dispLabel);
    for (BasicBlock* bb : entering) {
        bb->removeSuccessor(startBB);
        startBB->removePredecessor(bb);
        func.addEdge(bb, disp);
    }
    func.addEdge(disp, startBB);
    size_t hoisted = 0;
    if (hoistXors > 0) {
        const std::string entryLabel = "label_" + tag + "_entry";
        BasicBlock* entry = func.createBasicBlockBefore(copyBBs.front(), entryLabel);
        insertLabelAtStart(*entry, entryLabel, archId);
        func.addEdge(disp, entry);
        func.addEdge(entry, copyBBs.front());
        hoisted = hoistFlipXors(copyBBs, entry, parity, hoistXors);
    } else {
        func.addEdge(disp, copyBBs.front());
    }
    PASS_DEBUG(std::cerr << "[RegionClonePass] " << kHiPrecPhaseName << " (" << label
                         << "): 2 versions, " << removed << " instruction(s) removed, " << hoisted
                         << " XOR(s) hoisted\n");
    return true;
}

//----------------------------------------------------------------------
// Pass driver
//----------------------------------------------------------------------

class RegionClonePass : public StinkyInstPass {
   public:
    static char ID;

    explicit RegionClonePass(std::vector<CloneSpec> cloneList, int hiPrecParitySgpr = -1,
                             int hiPrecHoistXors = 0)
        : cloneList_(std::move(cloneList)),
          hiPrecParitySgpr_(hiPrecParitySgpr),
          hiPrecHoistXors_(hiPrecHoistXors) {}

    const char* getName() const override {
        return "RegionClonePass";
    }

    PassID getPassID() const override {
        return &RegionClonePass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        if (cloneList_.empty()) return preserveCFGAnalyses();

        const auto& arch = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId = getGfxArchID(arch[0], arch[1], arch[2]);

        bool mutated = false;
        bool insertedSymbolic = false;
        // Per-run, not process-lifetime: a static serial survives into the next
        // kernel compiled in this process and makes otherwise identical emits differ.
        int gateSerial = 0;
        size_t jobIdx = 0;
        std::vector<std::string> phaseLoops;
        for (const CloneSpec& spec : cloneList_) {
            if (spec.name == kHiPrecPhaseName) {
                phaseLoops.push_back(spec.startLabel);
                continue;
            }
            // If WmmaHiPrecPhase already cloned this loop before scheduling, apply this
            // spec (e.g. InitCIterWmma) to both the original loop and its phase copy.
            std::vector<std::string> targets = {spec.startLabel};
            const std::string phasePrefix = std::string("label_") + kHiPrecPhaseName + "_";
            const std::string phaseSuffix = "_" + spec.startLabel;
            for (BasicBlock& bb : func) {
                const std::string& l = bb.getLabel();
                if (l.size() > phasePrefix.size() + phaseSuffix.size() &&
                    l.rfind(phasePrefix, 0) == 0 &&
                    l.compare(l.size() - phaseSuffix.size(), phaseSuffix.size(), phaseSuffix) ==
                        0) {
                    targets.push_back(l);
                }
            }
            for (const std::string& targetLabel : targets) {
                const auto regions = findRegions(func, targetLabel);
                if (regions.empty()) continue;

                PASS_DEBUG(std::cerr << "[RegionClonePass] spec '" << spec.name << "' (from "
                                     << targetLabel << "): " << regions.size() << " region(s)\n");

                CloneSpec targetSpec = spec;
                targetSpec.startLabel = targetLabel;
                for (const auto& region : regions) {
                    if (cloneOneRegion(func, targetSpec, jobIdx++, region, archId, insertedSymbolic,
                                       gateSerial)) {
                        mutated = true;
                    }
                }
            }
        }

        // After InitCIterWmma (when run late) or before scheduling (when run early).
        for (const std::string& l : phaseLoops)
            if (cloneHiPrecPhase(func, l, archId, jobIdx, hiPrecParitySgpr_, hiPrecHoistXors_))
                mutated = true;

        if (insertedSymbolic) {
            std::vector<SymbolicOperandFix> fixes;
            resolveSymbolicOperands(func, fixes);
        }

        return mutated ? PreservedAnalyses::none() : preserveCFGAnalyses();
    }

   private:
    std::vector<CloneSpec> cloneList_;
    int hiPrecParitySgpr_ = -1;
    int hiPrecHoistXors_ = 0;
};

char RegionClonePass::ID = 0;
}  // namespace

namespace stinkytofu {
int findHiPrecParitySgpr(Function& func) {
    return hiPrecSymIdx(func, kHiPrecParitySym);
}

std::unique_ptr<Pass> createRegionClonePass(std::vector<CloneSpec> cloneList, int hiPrecParitySgpr,
                                            int hiPrecHoistXors) {
    return std::make_unique<RegionClonePass>(std::move(cloneList), hiPrecParitySgpr,
                                             hiPrecHoistXors);
}
}  // namespace stinkytofu
