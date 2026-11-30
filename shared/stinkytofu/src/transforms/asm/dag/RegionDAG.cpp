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
                               const GirPlanFenceCoverage& fenceCoverage) {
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
}

/// Fence ownership keeps one nearest dynamic path, but a split all-wave fence must remain on one
/// side of every equivalent loop-carried WAR read. Resolve all local realizations from one rule:
/// hold following exact endpoints after the pair, and otherwise project a non-neighbor or
/// ring-aliased GIR access onto the local block. Preceding exact and owner edges remain
/// authoritative.
static void pinGirWarPaths(RegionDAG& dag, const GirFrameHazardAnalysis::Result& hazards,
                           const GirPlanFenceCoverage& fenceCoverage) {
    const size_t covered = std::min(hazards.hazards.size(), fenceCoverage.byHazard.size());
    if (covered == 0) return;
    const SplitBarrierPairs pairs = splitBarrierPairs(dag);
    std::set<StinkyInstruction*> anchors;
    for (size_t h = 0; h < covered; ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (!hazard.crossAgent) continue;
        for (const GirHazardFenceOwner& owner : fenceCoverage.byHazard[h].owners) {
            if (!pairs.contains(owner.anchor)) continue;
            anchors.insert(owner.anchor);
        }
    }

    // Kind, storage/operand, ring, generation id, ring phase, absolute generation.
    using WarPathKey = std::tuple<int, int, int, int, int, int>;
    const auto storageKey = [](int storage) { return WarPathKey{0, storage, 0, 0, 0, 0}; };
    const auto accessKey = [](const GirAccessData& access) {
        int phase = access.gdelta % access.ring;
        if (phase < 0) phase += access.ring;
        return WarPathKey{1, access.operand, access.ring, access.genId, phase, access.absolute};
    };
    const auto modeledRead = [](const GirAccessData& access) {
        return !access.isWrite && access.operand >= 0 && access.ring > 0 && access.genId >= 0 &&
               access.absolute < 0;
    };
    std::map<StinkyInstruction*, std::set<WarPathKey>> ownedWarPaths;
    for (size_t h = 0; h < covered; ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (!hazard.crossAgent || hazard.kind != GirHazardKind::WAR || hazard.producer == nullptr)
            continue;
        const auto* action = hazard.producer->getModifier<GirActionData>();
        std::set<WarPathKey> keys;
        if (action && action->kind == GirActionKind::Ds)
            for (const GirAccessData& access : action->accesses)
                if (modeledRead(access)) keys.insert(accessKey(access));
        if (keys.empty() && hazard.storage >= 0) keys.insert(storageKey(hazard.storage));
        for (const GirHazardFenceOwner& owner : fenceCoverage.byHazard[h].owners) {
            if (!pairs.contains(owner.anchor)) continue;
            ownedWarPaths[owner.anchor].insert(keys.begin(), keys.end());
        }
    }

    for (StinkyInstruction* anchor : anchors) {
        const auto pair = pairs.find(anchor);
        StinkyInstruction* signal = pair->second.first;
        StinkyInstruction* wait = pair->second.second;
        auto signalIt = dag.instToId.find(signal);
        auto waitIt = dag.instToId.find(wait);
        if (signalIt == dag.instToId.end() || waitIt == dag.instToId.end()) continue;

        const unsigned signalId = signalIt->second;
        const unsigned waitId = waitIt->second;
        std::map<WarPathKey, std::set<StinkyInstruction*>> beforeSignal;
        std::map<WarPathKey, std::set<StinkyInstruction*>> afterWait;
        std::set<WarPathKey> directBeforeSignal;
        const auto record = [&](const WarPathKey& key, StinkyInstruction* read) {
            auto readIt = dag.instToId.find(read);
            if (readIt == dag.instToId.end()) return;
            if (readIt->second < signalId) {
                if (hasPath(dag.graph, readIt->second, signalId) &&
                    hasPath(dag.graph, readIt->second, waitId))
                    return;
                beforeSignal[key].insert(read);
            } else if (readIt->second > waitId) {
                if (hasPath(dag.graph, signalId, readIt->second) &&
                    hasPath(dag.graph, waitId, readIt->second))
                    return;
                afterWait[key].insert(read);
            }
        };
        const auto recordDirect = [&](const WarPathKey& key, StinkyInstruction* read) {
            auto readIt = dag.instToId.find(read);
            if (readIt == dag.instToId.end()) return;
            // A preceding exact producer belongs to the WAR fence that owns it; projecting it
            // onto this neighboring split pair only adds an unnecessary schedule constraint. Keep
            // its direction so an opposite following path is still rejected as ambiguous.
            if (readIt->second < signalId)
                directBeforeSignal.insert(key);
            else
                record(key, read);
        };

        for (size_t h = 0; h < covered; ++h) {
            const GirFrameHazard& hazard = hazards.hazards[h];
            if (!hazard.crossAgent || hazard.kind != GirHazardKind::WAR || hazard.gap <= 0 ||
                hazard.producer == nullptr)
                continue;
            const bool alreadyOwned = std::any_of(
                fenceCoverage.byHazard[h].owners.begin(), fenceCoverage.byHazard[h].owners.end(),
                [&](const GirHazardFenceOwner& owner) { return owner.anchor == anchor; });

            const auto* producerAction = hazard.producer->getModifier<GirActionData>();
            std::vector<const GirAccessData*> producerReads;
            if (producerAction && producerAction->kind == GirActionKind::Ds)
                for (const GirAccessData& access : producerAction->accesses)
                    if (modeledRead(access)) producerReads.push_back(&access);

            if (!alreadyOwned && dag.instToId.contains(hazard.producer)) {
                if (producerReads.empty()) {
                    const WarPathKey key = storageKey(hazard.storage);
                    if (ownedWarPaths[anchor].contains(key)) {
                        recordDirect(key, hazard.producer);
                    }
                } else {
                    for (const GirAccessData* access : producerReads) {
                        const WarPathKey key = accessKey(*access);
                        if (ownedWarPaths[anchor].contains(key)) {
                            recordDirect(key, hazard.producer);
                        }
                    }
                }
            }

            if (producerReads.empty()) continue;
            for (const DAGNode& node : dag.nodes) {
                if (alreadyOwned && node.inst == hazard.producer) continue;
                const auto* localAction = node.inst->getModifier<GirActionData>();
                if (!localAction || localAction->kind != GirActionKind::Ds) continue;
                for (const GirAccessData& local : localAction->accesses) {
                    if (!modeledRead(local)) continue;
                    for (const GirAccessData* source : producerReads) {
                        if (local.operand != source->operand || local.ring != source->ring ||
                            local.genId != source->genId || local.absolute != source->absolute)
                            continue;
                        const int delta = local.gdelta - source->gdelta;
                        const bool ringAlias = delta != 0 && delta % local.ring == 0;
                        const bool nonNeighbor = hazard.gap > 1 && delta == 0;
                        // A forward WAR projects symmetrically to either side of the pair. Static
                        // loop-wrap order is a different dynamic path and must not be projected.
                        if (ringAlias && hazard.producerAction >= hazard.consumerAction) continue;
                        if (ringAlias || nonNeighbor) {
                            record(accessKey(local), node.inst);
                        }
                    }
                }
            }
        }

        std::set<WarPathKey> pathKeys;
        for (const auto& [key, _] : beforeSignal) pathKeys.insert(key);
        for (const auto& [key, _] : afterWait) pathKeys.insert(key);
        for (const WarPathKey& key : pathKeys) {
            if (directBeforeSignal.contains(key)) continue;
            if (beforeSignal.contains(key) && afterWait.contains(key)) continue;
            for (StinkyInstruction* read : beforeSignal[key])
                orderForwardInRegion(dag, read, wait, "GIR WAR path cannot cross split fence wait");
            for (StinkyInstruction* read : afterWait[key])
                orderForwardInRegion(dag, wait, read, "GIR split fence wait cannot cross WAR path");
        }
    }
}

/// Keep the pieces of one fence in their emitted order.  The two halves of the barrier share no
/// register, so nothing else stops the wait from being issued first.
static void chainGirFencePieces(RegionDAG& dag) {
    // Pre-schedule GIR placement materializes a physical split barrier without a GirActionData
    // action. Keep its signal before its wait explicitly, including the case where block-local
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

void mirrorGirFenceWaitEdges(RegionDAG& dag) {
    const SplitBarrierPairs pairs = splitBarrierPairs(dag);
    std::vector<std::pair<unsigned, std::pair<StinkyInstruction*, StinkyInstruction*>>> ordered;
    for (const auto& [anchor, pair] : pairs)
        if (anchor == pair.first) ordered.emplace_back(dag.instToId.at(anchor), pair);
    std::sort(ordered.begin(), ordered.end());

    for (const auto& [_, pair] : ordered) {
        const unsigned signalId = dag.instToId.at(pair.first);
        const unsigned waitId = dag.instToId.at(pair.second);

        std::vector<unsigned> predecessors;
        for (unsigned id = 0; id < dag.graph.size(); ++id)
            if (id != signalId && dag.graph[id].contains(waitId)) predecessors.push_back(id);
        const std::vector<unsigned> successors(dag.graph[waitId].begin(), dag.graph[waitId].end());

        for (unsigned id : predecessors)
            orderInRegion(dag, dag.nodes[id].inst, pair.first,
                          "GIR wait predecessor cannot cross the signal");
        for (unsigned id : successors) {
            if (id == signalId || id == waitId) continue;
            orderInRegion(dag, pair.first, dag.nodes[id].inst,
                          "GIR wait successor cannot cross the signal");
        }
    }
}

void addGirFrameHazardEdges(RegionDAG& dag, const GirFrameHazardAnalysis::Result& hazards,
                            const GirPlanFenceCoverage& fenceCoverage) {
    for (const GirFrameHazard& hazard : hazards.hazards) {
        if (hazard.gap != 0 || hazard.producer == hazard.consumer) continue;
        orderInRegion(dag, hazard.producer, hazard.consumer,
                      "GIR frame hazard introduces a scheduling DAG cycle");
    }
    pinGirFenceWindows(dag, hazards, fenceCoverage);
    pinGirWarPaths(dag, hazards, fenceCoverage);
    chainGirFencePieces(dag);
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
