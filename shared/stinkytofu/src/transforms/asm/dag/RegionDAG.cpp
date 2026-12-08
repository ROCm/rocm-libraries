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

#include "RegionDAG.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <ostream>
#include <set>
#include <tuple>

#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace stinkytofu {
namespace dag {

namespace {

using namespace stinkytofu;

RegionDAG buildRegisterDependencyDAGImpl(const std::vector<StinkyInstruction*>& instructions) {
    RegionDAG result;
    const unsigned n = static_cast<unsigned>(instructions.size());
    if (n == 0) return result;

    result.nodes.reserve(n);
    result.graph.resize(n);
    result.instToId.reserve(n);

    for (unsigned i = 0; i < n; ++i) {
        result.nodes.emplace_back(instructions[i], i);
        result.instToId[instructions[i]] = i;
    }

    std::map<StinkyRegister, std::unordered_set<DAGNode*>> lastRead;
    std::map<StinkyRegister, DAGNode*> lastWrite;

    for (unsigned i = 0; i < n; ++i) {
        DAGNode& dagNode = result.nodes[i];
        StinkyInstruction& inst = *dagNode.inst;

        for (const StinkyRegister& srcReg : inst.getSrcRegs()) {
            if (!srcReg.isRegister()) continue;
            for (unsigned off = 0; off < srcReg.reg.num; ++off) {
                StinkyRegister reg(srcReg.reg.type, srcReg.reg.idx + off, 1);
                auto itLastWrite = lastWrite.find(reg);
                if (itLastWrite != lastWrite.end())
                    addEdgeById(itLastWrite->second, &dagNode, result.graph);
                lastRead[reg].insert(&dagNode);
            }
        }

        for (const StinkyRegister& dstReg : inst.getDestRegs()) {
            if (!dstReg.isRegister()) continue;
            for (unsigned off = 0; off < dstReg.reg.num; ++off) {
                StinkyRegister reg(dstReg.reg.type, dstReg.reg.idx + off, 1);
                auto itLastWrite = lastWrite.find(reg);
                if (itLastWrite != lastWrite.end())
                    addEdgeById(itLastWrite->second, &dagNode, result.graph);
                auto itLastRead = lastRead.find(reg);
                if (itLastRead != lastRead.end()) {
                    for (DAGNode* lastReader : itLastRead->second)
                        addEdgeById(lastReader, &dagNode, result.graph);
                    lastRead.erase(reg);
                }
                lastWrite[reg] = &dagNode;
            }
        }
    }

    return result;
}

}  // namespace

RegionDAG buildRegisterDependencyDAG(const std::vector<StinkyInstruction*>& instructions) {
    return buildRegisterDependencyDAGImpl(instructions);
}

RegionDAG buildRegisterDependencyDAG(IRList::iterator regionStart, IRList::iterator regionEnd) {
    std::vector<StinkyInstruction*> instructions;
    instructions.reserve(static_cast<size_t>(std::distance(regionStart, regionEnd)));
    for (IRList::iterator it = regionStart; it != regionEnd; ++it)
        instructions.push_back(&getStinkyInst(it));
    return buildRegisterDependencyDAGImpl(instructions);
}

/// Order two instructions when both are in this region; a pair split across regions is already
/// ordered by the region sequence.  A cycle is a frame-model integration error.
static void orderInRegion(RegionDAG& dag, StinkyInstruction* before, StinkyInstruction* after,
                          const char* what) {
    auto from = dag.instToId.find(before);
    auto to = dag.instToId.find(after);
    if (from == dag.instToId.end() || to == dag.instToId.end()) return;
    if (from->second == to->second || dag.graph[from->second].contains(to->second)) return;
    if (hasPath(dag.graph, to->second, from->second)) STINKY_UNREACHABLE(what);
    addEdgeById(&dag.nodes[from->second], &dag.nodes[to->second], dag.graph);
}

/// `orderInRegion` for a pair the incoming order may already hold the other way round. Ids are
/// assigned in program order, so a forward edge can never close a cycle, and a backward one asks
/// for a window this trip does not own.
static void orderForwardInRegion(RegionDAG& dag, StinkyInstruction* before,
                                 StinkyInstruction* after, const char* what) {
    auto from = dag.instToId.find(before);
    auto to = dag.instToId.find(after);
    if (from == dag.instToId.end() || to == dag.instToId.end()) return;
    if (from->second >= to->second) return;
    orderInRegion(dag, before, after, what);
}

/// signal/wait of each split all-wave barrier, keyed by both halves.
using SplitBarrierPairs =
    std::unordered_map<StinkyInstruction*, std::pair<StinkyInstruction*, StinkyInstruction*>>;

static SplitBarrierPairs splitBarrierPairs(const RegionDAG& dag) {
    SplitBarrierPairs pairs;
    StinkyInstruction* pendingSignal = nullptr;
    for (const DAGNode& node : dag.nodes) {
        StinkyInstruction& inst = *node.inst;
        if (isBarrierSignal(inst) && isSplitBarrierAllWave(inst)) {
            pendingSignal = &inst;
            continue;
        }
        if (isBarrierWait(inst) && isSplitBarrierAllWave(inst) && pendingSignal) {
            pairs[pendingSignal] = {pendingSignal, &inst};
            pairs[&inst] = {pendingSignal, &inst};
            pendingSignal = nullptr;
            continue;
        }
        if (isBarrier(inst)) pendingSignal = nullptr;
    }
    return pairs;
}

/// Pin the fence a cross-agent hazard is covered by between the two ends. Scheduling honours
/// register edges and memory tokens only; a loop-carried pair shares neither, because its ends
/// name two generations of one slot and therefore two different tokens. Without this the fence
/// leaves the window and the wait pass finds an unfenced path.
///
/// Both halves are pinned. `owner.anchor` names the fence by its signal, and the token edges all
/// land on the wait, so pinning the anchor alone gives the halves different windows to drift in.
static void pinGirFenceWindows(RegionDAG& dag, const GirFrameHazardAnalysis::Result& hazards,
                               const GirPlanFenceCoverage& fenceCoverage,
                               const GirFenceWindowConstraints& windowConstraints) {
    const size_t covered = std::min(hazards.hazards.size(), fenceCoverage.byHazard.size());
    if (covered == 0) return;
    const SplitBarrierPairs pairs = splitBarrierPairs(dag);

    for (size_t h = 0; h < covered; ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (!hazard.crossAgent) continue;
        for (const GirHazardFenceOwner& owner : fenceCoverage.byHazard[h].owners) {
            if (owner.anchor == nullptr) continue;
            auto pair = pairs.find(owner.anchor);
            StinkyInstruction* signal = pair == pairs.end() ? owner.anchor : pair->second.first;
            StinkyInstruction* wait = pair == pairs.end() ? owner.anchor : pair->second.second;
            const BasicBlock* anchorBlock = owner.anchor->getParent();
            if (anchorBlock == hazard.producer->getParent()) {
                orderForwardInRegion(dag, hazard.producer, signal,
                                     "GIR fence cannot be pinned after its hazard producer");
                orderForwardInRegion(dag, hazard.producer, wait,
                                     "GIR fence cannot be pinned after its hazard producer");
            }
            if (anchorBlock == hazard.consumer->getParent()) {
                orderForwardInRegion(dag, signal, hazard.consumer,
                                     "GIR fence cannot be pinned before its hazard consumer");
                orderForwardInRegion(dag, wait, hazard.consumer,
                                     "GIR fence cannot be pinned before its hazard consumer");
            }
        }
    }

    struct OrderedWindow {
        const std::vector<GirFenceWindowPath>* paths = nullptr;
        StinkyInstruction* signal = nullptr;
        StinkyInstruction* wait = nullptr;
        unsigned signalId = 0;
        unsigned waitId = 0;
    };
    std::vector<OrderedWindow> orderedWindows;
    for (const auto& [anchor, paths] : windowConstraints.byAnchor) {
        auto pair = pairs.find(anchor);
        if (pair == pairs.end()) continue;
        StinkyInstruction* signal = pair->second.first;
        StinkyInstruction* wait = pair->second.second;
        auto signalIt = dag.instToId.find(signal);
        auto waitIt = dag.instToId.find(wait);
        if (signalIt == dag.instToId.end() || waitIt == dag.instToId.end()) continue;

        orderedWindows.push_back({&paths, signal, wait, signalIt->second, waitIt->second});
    }
    std::sort(orderedWindows.begin(), orderedWindows.end(),
              [](const OrderedWindow& lhs, const OrderedWindow& rhs) {
                  return std::tie(lhs.signalId, lhs.waitId) < std::tie(rhs.signalId, rhs.waitId);
              });
    for (const OrderedWindow& window : orderedWindows) {
        for (const GirFenceWindowPath& path : *window.paths) {
            const bool hasPrecedingExact = std::any_of(
                path.precedingExactReads.begin(), path.precedingExactReads.end(),
                [&](StinkyInstruction* read) {
                    auto readIt = dag.instToId.find(read);
                    return readIt != dag.instToId.end() && readIt->second < window.signalId;
                });
            if (hasPrecedingExact) continue;

            std::vector<StinkyInstruction*> beforeSignal;
            for (StinkyInstruction* read : path.readsBeforeSignal) {
                auto readIt = dag.instToId.find(read);
                if (readIt == dag.instToId.end() || readIt->second >= window.signalId) continue;
                if (hasPath(dag.graph, readIt->second, window.signalId) &&
                    hasPath(dag.graph, readIt->second, window.waitId))
                    continue;
                beforeSignal.push_back(read);
            }
            std::vector<StinkyInstruction*> afterWait;
            for (StinkyInstruction* read : path.readsAfterWait) {
                auto readIt = dag.instToId.find(read);
                if (readIt == dag.instToId.end() || readIt->second <= window.waitId) continue;
                if (hasPath(dag.graph, window.signalId, readIt->second) &&
                    hasPath(dag.graph, window.waitId, readIt->second))
                    continue;
                afterWait.push_back(read);
            }
            if (!beforeSignal.empty() && !afterWait.empty()) continue;

            for (StinkyInstruction* read : beforeSignal) {
                orderForwardInRegion(dag, read, window.signal,
                                     "GIR WAR path cannot cross split fence signal");
                orderForwardInRegion(dag, read, window.wait,
                                     "GIR WAR path cannot cross split fence wait");
            }
            for (StinkyInstruction* read : afterWait) {
                orderForwardInRegion(dag, window.signal, read,
                                     "GIR split fence signal cannot cross WAR path");
                orderForwardInRegion(dag, window.wait, read,
                                     "GIR split fence wait cannot cross WAR path");
            }
        }
    }
}

/// Keep the pieces of one fence in their emitted order.  The two halves of the barrier share no
/// register, so nothing else stops the wait from being issued first.
static void chainGirFencePieces(RegionDAG& dag) {
    // Pre-schedule placement materializes a physical split barrier without a shared action
    // identity. Keep its signal before its wait explicitly, including the case where block-local
    // scheduling needs no memory token on either half.
    DAGNode* pendingSignal = nullptr;
    for (DAGNode& node : dag.nodes) {
        StinkyInstruction& inst = *node.inst;
        if (isBarrierSignal(inst) && isSplitBarrierAllWave(inst)) {
            pendingSignal = &node;
            continue;
        }
        if (isBarrierWait(inst) && isSplitBarrierAllWave(inst) && pendingSignal) {
            orderInRegion(dag, pendingSignal->inst, node.inst,
                          "physical GIR split barrier cannot be ordered");
            pendingSignal = nullptr;
            continue;
        }
        if (isBarrier(inst)) pendingSignal = nullptr;
    }
}

void addGirFrameHazardEdges(RegionDAG& dag, const GirFrameHazardAnalysis::Result& hazards,
                            const GirPlanFenceCoverage& fenceCoverage,
                            const GirFenceWindowConstraints& windowConstraints) {
    for (const GirFrameHazard& hazard : hazards.hazards) {
        if (hazard.gap != 0 || hazard.producer == hazard.consumer) continue;
        orderInRegion(dag, hazard.producer, hazard.consumer,
                      "GIR frame hazard introduces a scheduling DAG cycle");
    }
    pinGirFenceWindows(dag, hazards, fenceCoverage, windowConstraints);
    chainGirFencePieces(dag);
}

GirFenceWarReads girFenceWarReads(const GirFrameHazardAnalysis::Result& hazards,
                                  const GirPlanFenceCoverage& fenceCoverage) {
    GirFenceWarReads reads;
    const size_t covered = std::min(hazards.hazards.size(), fenceCoverage.byHazard.size());
    for (size_t h = 0; h < covered; ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (!hazard.crossAgent || hazard.kind != GirHazardKind::WAR || hazard.producer == nullptr ||
            !isDSRead(*hazard.producer))
            continue;
        for (const GirHazardFenceOwner& owner : fenceCoverage.byHazard[h].owners)
            if (owner.anchor != nullptr) reads[owner.anchor].insert(hazard.producer);
    }
    return reads;
}

void dumpDAGGraph(const RegionDAG& dag, std::ostream& os,
                  const std::set<std::pair<unsigned, unsigned>>& hardConstraintEdges) {
    os << "DAG nodes:\n";
    for (const DAGNode& node : dag.nodes) {
        os << node.id << ": ";
        node.inst->dump(os);
    }

    os << "DAG edges:\n";
    for (unsigned fromId = 0; fromId < dag.graph.size(); ++fromId) {
        std::vector<unsigned> successors(dag.graph[fromId].begin(), dag.graph[fromId].end());
        std::sort(successors.begin(), successors.end());
        for (unsigned toId : successors) {
            os << fromId << " -> " << toId;
            if (hardConstraintEdges.contains({fromId, toId})) os << "  (hard constraint)";
            os << '\n';
        }
    }
    os << '\n';
}

std::vector<std::pair<unsigned, unsigned>> mergeRequestedConstraints(
    std::vector<std::unordered_set<unsigned>>& graph,
    const std::unordered_map<StinkyInstruction*, unsigned>& instToId,
    const std::vector<HardSchedulingConstraint>& requests,
    std::vector<std::pair<unsigned, unsigned>>* cycleFormingDrops) {
    std::vector<std::pair<unsigned, unsigned>> added;
    for (const auto& [predecessor, successor] : requests) {
        auto predecessorIt = instToId.find(predecessor);
        auto successorIt = instToId.find(successor);
        if (predecessorIt == instToId.end() || successorIt == instToId.end()) continue;
        const unsigned predecessorId = predecessorIt->second;
        const unsigned successorId = successorIt->second;
        if (graph[predecessorId].contains(successorId)) continue;
        if (hasPath(graph, successorId, predecessorId)) {
            if (cycleFormingDrops != nullptr)
                cycleFormingDrops->emplace_back(predecessorId, successorId);
            continue;
        }
        graph[predecessorId].insert(successorId);
        added.emplace_back(predecessorId, successorId);
    }
    return added;
}

std::unordered_set<StinkyInstruction*> findNextTripPrefetches(const std::vector<Loop>& loops) {
    std::set<std::pair<const BasicBlock*, const BasicBlock*>> backEdges;
    std::vector<BasicBlock*> bodyBlocks;
    std::unordered_set<const BasicBlock*> seenBlocks;
    for (const Loop& loop : loops) {
        if (loop.latchBB != nullptr && loop.headerBB != nullptr)
            backEdges.emplace(loop.latchBB, loop.headerBB);
        for (BasicBlock* bb : loop.bodyBBs)
            if (seenBlocks.insert(bb).second) bodyBlocks.push_back(bb);
    }
    // A PHI operand j arrives from predecessor j. The value moves to the next trip only when
    // every edge it arrives on is a back edge; on any other edge it is also used in this trip.
    auto entersAcrossBackEdge = [&](const StinkyInstruction* def, const StinkyInstruction& phi) {
        const BasicBlock* block = phi.getParent();
        const std::vector<BasicBlock*>& preds = block->getPredecessors();
        const std::vector<StinkyInstruction*>& sources = phi.getSources();
        bool arrives = false;
        for (size_t j = 0; j < sources.size() && j < preds.size(); ++j) {
            if (sources[j] != def) continue;
            if (!backEdges.contains({preds[j], block})) return false;
            arrives = true;
        }
        return arrives;
    };

    std::unordered_set<StinkyInstruction*> prefetches;
    for (BasicBlock* bb : bodyBlocks) {
        for (IRBase& ir : *bb) {
            auto* ds = dyn_cast<StinkyInstruction>(&ir);
            if (ds == nullptr || !isDSRead(*ds)) continue;
            // (instruction, reached across a back edge) pairs still to visit.
            std::vector<std::pair<StinkyInstruction*, bool>> pending;
            std::set<std::pair<StinkyInstruction*, bool>> visited;
            auto followUsers = [&](StinkyInstruction* def, bool acrossBackEdge) {
                for (StinkyInstruction* user : def->getUsers()) {
                    const bool across = acrossBackEdge || (user->getUnifiedOpcode() == GFX::PHI &&
                                                           entersAcrossBackEdge(def, *user));
                    if (visited.emplace(user, across).second) pending.emplace_back(user, across);
                }
            };
            bool laterTripConsumer = false;
            bool thisTripConsumer = false;
            followUsers(ds, false);
            while (!pending.empty() && !thisTripConsumer) {
                const auto [inst, across] = pending.back();
                pending.pop_back();
                if (isMatrixInstruction(*inst)) {
                    if (across)
                        laterTripConsumer = true;
                    else
                        thisTripConsumer = true;
                    continue;
                }
                followUsers(inst, across);
            }
            if (laterTripConsumer && !thisTripConsumer) prefetches.insert(ds);
        }
    }
    return prefetches;
}

}  // namespace dag
}  // namespace stinkytofu
