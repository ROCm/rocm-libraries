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
#include "stinkytofu/transforms/asm/StinkyDAGSchedulerPass.hpp"

#include <algorithm>
#include <climits>
#include <iterator>
#include <map>
#include <set>
#include <span>
#include <unordered_set>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/BBIndexAnalysis.hpp"
#include "stinkytofu/analysis/LoopAnalysis.hpp"
#include "stinkytofu/analysis/asm/Layer2BarrierOverlapAnalysis.hpp"
#include "stinkytofu/analysis/controlflow/DominanceAnalysis.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HWModel.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/support/CFGTraversal.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/BuildDefUseChain.hpp"
#include "stinkytofu/transforms/asm/ExecMaskGrouping.hpp"
#include "stinkytofu/transforms/asm/GirFencePlacementPass.hpp"
#include "stinkytofu/transforms/asm/InsertClusterBarrierPass.hpp"
#include "stinkytofu/transforms/asm/dag/SchedulingKnobHeuristics.hpp"

// Before dag/CDNA*.hpp so PASS_DEBUG inside those headers uses this pass name.
#define DEBUG_TYPE "StinkyDAGSchedulerPass"

#include "dag/CDNA5.hpp"
#include "dag/RegionDAG.hpp"

namespace {
using namespace stinkytofu;
using namespace stinkytofu::dag;

// collapseExecMaskedRegions()/expandExecMaskedGroups(): see ExecMaskGrouping.hpp and
// docs/developer/exec-mask-grouping.md.

// A workgroup-scope barrier: a legacy `s_barrier`, or an all-wave (-1) split barrier
// signal/wait. Split barriers with any other id are cluster/expert scope.
static bool isWorkgroupBarrier(const StinkyInstruction& inst) {
    if (!isBarrier(inst)) return false;
    if (isBarrierSignal(inst) || isBarrierWait(inst)) return isSplitBarrierAllWave(inst);
    return true;
}

// SCC is spelled two ways: as a descriptor flag, and as an ordinary operand once
// legalizeImplicitSpecialRegisters has materialized it. Ask about both, so the answer does
// not depend on where this pass sits relative to that one.
static bool writesScc(const StinkyInstruction& inst) {
    if (inst.is(InstFlag::IF_ImplicitWriteSCC)) return true;
    for (const StinkyRegister& reg : inst.getDestRegs())
        if (reg.isRegister() && reg.reg.type == RegType::SCC) return true;
    return false;
}

static bool readsScc(const StinkyInstruction& inst) {
    if (inst.is(InstFlag::IF_ImplicitReadSCC)) return true;
    for (const StinkyRegister& reg : inst.getSrcRegs())
        if (reg.isRegister() && reg.reg.type == RegType::SCC) return true;
    return false;
}

// A workgroup barrier, i.e. a place InsertClusterBarrierPass may expand an SCC-clobbering
// handshake. `signal` and `wait` are the same node for a legacy single-instruction
// s_barrier, and for a half pair whose other end lies in another region.
struct HandshakeBarrier {
    DAGNode* signal = nullptr;
    DAGNode* wait = nullptr;
};

// One SCC value: the def plus every reader of it inside the region, in program order.
// `def` is null when the value was defined in an earlier region (its readers can still
// be moved across a barrier, so it still needs pinning). `liveOut` marks a value with a
// reader outside the region -- the loop terminator, a later region, or a successor.
struct SccChain {
    DAGNode* def = nullptr;
    std::vector<DAGNode*> readers;
    bool liveOut = false;
};

// Every workgroup barrier in the region, paired up. Segment boundaries (labels, branches,
// calls) have side effects and so already end the region, which is why a scan of the
// region is the same scan InsertClusterBarrierPass makes of the segment.
static std::vector<HandshakeBarrier> collectHandshakeBarriers(DAGNodeList& dagNodes) {
    std::vector<HandshakeBarrier> barriers;
    DAGNode* pendingSignal = nullptr;

    for (DAGNode& node : dagNodes) {
        const StinkyInstruction& inst = *node.inst;
        if (!isWorkgroupBarrier(inst)) continue;
        if (isBarrierWait(inst) && pendingSignal != nullptr) {
            barriers.push_back({pendingSignal, &node});
            pendingSignal = nullptr;
            continue;
        }
        // Anything else closes whatever was open, and a signal left without its wait still
        // stands for itself: the pair closes in another region, and the spot a handshake
        // may be planted at is here either way.
        if (pendingSignal != nullptr) {
            barriers.push_back({pendingSignal, pendingSignal});
            pendingSignal = nullptr;
        }
        if (isBarrierSignal(inst))
            pendingSignal = &node;
        else
            barriers.push_back({&node, &node});
    }
    if (pendingSignal != nullptr) barriers.push_back({pendingSignal, pendingSignal});
    return barriers;
}

static std::vector<SccChain> collectSccChains(
    DAGNodeList& dagNodes, const std::unordered_map<StinkyInstruction*, unsigned>& instToId) {
    std::vector<SccChain> chains;
    for (DAGNode& node : dagNodes) {
        StinkyInstruction& inst = *node.inst;
        // Read before write: an instruction that does both (s_addc, s_subb) closes the
        // current value and opens the next one.
        if (readsScc(inst)) {
            if (chains.empty()) chains.push_back(SccChain{});
            chains.back().readers.push_back(&node);
        }
        if (!writesScc(inst)) continue;

        SccChain chain;
        chain.def = &node;
        chains.push_back(std::move(chain));
    }

    // Only the region's last SCC def can still be live when the region ends; every
    // earlier one is killed by the def that follows it. Note getUsers() is a flat, per
    // instruction list covering every destination -- `s_sub_u32 s0, s0, 1` writes both
    // an SGPR and SCC, and its SGPR users would otherwise make every such decrement look
    // live-out -- so it has to be narrowed to the users that actually read SCC.
    if (!chains.empty() && chains.back().def != nullptr) {
        SccChain& last = chains.back();
        for (StinkyInstruction* user : last.def->inst->getUsers()) {
            if (!readsScc(*user) || instToId.count(user) != 0) continue;
            last.liveOut = true;
            break;
        }
    }
    return chains;
}

// Nodes reachable from \p start by following DAG edges, i.e. everything that cannot be
// scheduled before it.
static std::vector<char> reachableFrom(unsigned start,
                                       const std::vector<std::unordered_set<unsigned>>& dagGraph) {
    std::vector<char> seen(dagGraph.size(), 0);
    std::vector<unsigned> stack{start};
    seen[start] = 1;
    while (!stack.empty()) {
        const unsigned cur = stack.back();
        stack.pop_back();
        for (unsigned succ : dagGraph[cur]) {
            if (seen[succ]) continue;
            seen[succ] = 1;
            stack.push_back(succ);
        }
    }
    return seen;
}

// Cluster-barrier SCC rule (ClusterBarrier kernels only). See cluster-barrier.md.
// Scheduler runs before InsertClusterBarrierPass; keeps chains off handshake barriers
// and pins live-out defs after waits. kRule3CrossLoop gates earliestClock on live-out defs.

// kRule3CrossLoop true only.
constexpr int kLiveOutSccDefLeadCycles = 50;

// The chain's last node, i.e. the far end of the range a barrier must not fall inside.
static DAGNode* chainLast(const SccChain& chain) {
    return chain.readers.empty() ? chain.def : chain.readers.back();
}

// Does any reader of the chain depend on this barrier? Then the chain cannot be kept off
// it, and the def has to follow it instead.
static bool readerDependsOnBarrier(const SccChain& chain, const std::vector<char>& reach) {
    for (const DAGNode* reader : chain.readers)
        if (reach[reader->id]) return true;
    return false;
}

// A barrier signal already sitting strictly inside the chain's range.
static bool chainSpansBarrier(const SccChain& chain,
                              const std::vector<HandshakeBarrier>& barriers) {
    const unsigned first = chain.def->id;
    const unsigned last = chainLast(chain)->id;
    for (const HandshakeBarrier& barrier : barriers)
        if (barrier.signal->id > first && barrier.signal->id < last) return true;
    return false;
}

// Pin one chain after the barriers it must follow. \p pinned records which barriers this
// chain has already been pinned after, so a repeated pass adds each edge at most once and
// the `true` return means genuinely new reachability.
static bool pinChainAfterBarriers(const SccChain& chain,
                                  const std::vector<HandshakeBarrier>& barriers,
                                  const std::vector<std::vector<char>>& reach,
                                  std::vector<char>& pinned,
                                  std::vector<std::unordered_set<unsigned>>& dagGraph,
                                  int regionCycles) {
    DAGNode* first = chain.def;
    bool added = false;

    // A live-out value is read past the end of the region (the loop terminator, a
    // later region, a successor), so there is no reader here for the queue to close
    // the chain on, and no freedom to preserve either -- that reader is fixed at the
    // region end. The range therefore reaches from the def to the end of the region,
    // and the only way for no barrier to fall inside it is for the def to follow every
    // barrier in the region -- including the ones it currently comes before.
    //
    // Those are edges that point back up the program order, so they are the one place
    // a cycle could be introduced. Skipping the barriers the def can reach is what
    // rules that out, and the skip costs little: a barrier takes no register operands,
    // so the only way to reach one is through an edge this rule itself added.
    if (chain.liveOut) {
        const std::vector<char> fromDef = reachableFrom(first->id, dagGraph);
        for (size_t i = 0; i < barriers.size(); ++i) {
            if (pinned[i] || fromDef[barriers[i].wait->id]) continue;
            addEdgeById(barriers[i].wait, first, dagGraph);
            pinned[i] = 1;
            added = true;
            PASS_DEBUG(std::cerr << "[DAG schedule] cluster-barrier SCC rule: pinned live-out"
                                 << " chain (dagId=" << first->id << ") after barrier wait"
                                 << " (dagId=" << barriers[i].wait->id << ")\n");
        }
        // kRule3CrossLoop true only: lead ceiling on live-out SCC def (see cluster-barrier.md).
        if (cluster_barrier::kRule3CrossLoop) {
            first->earliestClock = regionCycles - kLiveOutSccDefLeadCycles;
            PASS_DEBUG(std::cerr << "[DAG schedule] cluster-barrier SCC rule: live-out chain"
                                 << " (dagId=" << first->id
                                 << ") held back to clock >= " << first->earliestClock
                                 << " (region " << regionCycles << " cycles)\n");
        }
        return added;
    }

    for (size_t i = 0; i < barriers.size(); ++i) {
        // The def already depends on the barrier, so the whole chain follows it and
        // there is nothing to keep apart.
        if (pinned[i] || reach[i][first->id]) continue;
        if (!readerDependsOnBarrier(chain, reach[i])) continue;
        // Only a barrier the def already comes after can be pinned to; the other
        // direction is the live-out arm's backward edge, and is not wanted here.
        if (barriers[i].wait->id >= first->id) continue;
        addEdgeById(barriers[i].wait, first, dagGraph);
        pinned[i] = 1;
        added = true;
        PASS_DEBUG(
            std::cerr << "[DAG schedule] cluster-barrier SCC rule: chain [" << first->id << ".."
                      << chainLast(chain)->id << "] has a reader depending on barrier (dagId="
                      << barriers[i].signal->id << "); pinned after it instead of locking\n");
    }
    return added;
}

static void applyClusterBarrierSccRule(
    DAGNodeList& dagNodes, const std::unordered_map<StinkyInstruction*, unsigned>& instToId,
    std::vector<std::unordered_set<unsigned>>& dagGraph, int regionCycles) {
    const std::vector<HandshakeBarrier> barriers = collectHandshakeBarriers(dagNodes);
    if (barriers.empty()) return;

    for (const HandshakeBarrier& barrier : barriers) {
        barrier.signal->handshakeBarrier = true;
        barrier.wait->handshakeBarrier = true;
    }

    const std::vector<SccChain> chains = collectSccChains(dagNodes, instToId);

    std::vector<const SccChain*> live;
    for (const SccChain& chain : chains) {
        // Nothing reads the value inside the region and nothing outside does either:
        // it is dead here, so a clobber cannot hurt it.
        if (chain.readers.empty() && !chain.liveOut) continue;

        // ClusterBarrier: every SCC use in the region must follow a region SCC writer.
        // Live-in readers alone (def in an earlier region) are not supported.
        if (chain.def == nullptr) {
            STINKY_UNREACHABLE(
                "applyClusterBarrierSccRule: region has SCC reader(s) but no SCC writer");
        }

        if (!chain.liveOut && chainSpansBarrier(chain, barriers)) {
            // The incoming order already spans the barrier, so the scheduler is not what
            // broke it and no ordering it can pick will put it back together.
            PASS_DEBUG(std::cerr << "[DAG schedule] cluster-barrier SCC rule: chain ["
                                 << chain.def->id << ".." << chainLast(chain)->id
                                 << "] already spans a barrier; leaving it to the"
                                    " barrier pass\n");
            continue;
        }
        live.push_back(&chain);
    }
    if (live.empty()) return;

    // A pin is an edge, and an edge changes what depends on what: pinning one chain after a
    // barrier can make another chain's reader depend on that barrier too. Deciding locks
    // against the pre-pin picture is what let a lock and a barrier block each other -- the
    // queue holds the barrier back while the chain is open, and the chain cannot close
    // because its reader is waiting on that barrier. So pin to a fixpoint, then lock.
    std::vector<std::vector<char>> reach;
    std::vector<std::vector<char>> pinned(live.size(), std::vector<char>(barriers.size(), 0));
    for (bool changed = true; changed;) {
        changed = false;
        reach.clear();
        reach.reserve(barriers.size());
        for (const HandshakeBarrier& barrier : barriers)
            reach.push_back(reachableFrom(barrier.signal->id, dagGraph));
        for (size_t c = 0; c < live.size(); ++c)
            changed |=
                pinChainAfterBarriers(*live[c], barriers, reach, pinned[c], dagGraph, regionCycles);
    }

    // Every pin is in, so a barrier a chain still cannot be kept off is one the queue has
    // to close the chain on.
    unsigned nextChainId = 0;
    for (const SccChain* chainPtr : live) {
        const SccChain& chain = *chainPtr;
        if (chain.liveOut) continue;

        bool needsLock = false;
        for (size_t i = 0; i < barriers.size() && !needsLock; ++i)
            needsLock = !reach[i][chain.def->id] && !readerDependsOnBarrier(chain, reach[i]);
        if (!needsLock) continue;

        const unsigned chainId = ++nextChainId;
        chain.def->sccChainId = chainId;
        chain.def->sccChainDef = true;
        chain.def->sccChainReaders = static_cast<unsigned>(chain.readers.size());
        for (DAGNode* reader : chain.readers) reader->sccChainId = chainId;
        PASS_DEBUG(std::cerr << "[DAG schedule] cluster-barrier SCC rule: chain [" << chain.def->id
                             << ".." << chainLast(chain)->id << "] locked as chain " << chainId
                             << " (" << chain.readers.size() << " readers)\n");
    }
}

// VGPR indices of one WMMA input family (A, B, MXSA, or MXSB) so a parent VALU
// that touches any register of the family can boost every ds_load of that family.
static void addVgprIdxs(const StinkyRegister& r, std::unordered_set<uint32_t>& out) {
    if (!r.isRegister() || isPseudoReg(r)) return;
    if (r.reg.type != RegType::V && r.reg.type != RegType::A && r.reg.type != RegType::AGPR &&
        r.reg.type != RegType::ACC)
        return;
    for (unsigned off = 0; off < r.reg.num; ++off) out.insert(r.reg.idx + off);
}

static bool instVgprsOverlap(const StinkyInstruction& inst, bool useDest,
                             const std::unordered_set<uint32_t>& vgprs) {
    if (vgprs.empty()) return false;
    const auto& regs = useDest ? inst.getDestRegs() : inst.getSrcRegs();
    for (const StinkyRegister& r : regs) {
        if (!r.isRegister() || isPseudoReg(r)) continue;
        for (unsigned off = 0; off < r.reg.num; ++off) {
            if (vgprs.count(r.reg.idx + off)) return true;
        }
    }
    return false;
}

// WMMA input families used to boost ds_loads. Order is the base issue order
// A → MXSA → MXSB → B (not ISA src order), shared with Tensile global reads
// (MxScaleLayout.splatFirst).
enum DsInputKind : unsigned { kDsA = 0, kDsMxsa, kDsMxsb, kDsB, kDsNumKinds };

static int matrixInputKindOfVgprs(const StinkyInstruction& matrix,
                                  const std::unordered_set<uint32_t>& vgprs) {
    if (vgprs.empty()) return -1;
    const auto& srcs = matrix.getSrcRegs();
    auto overlaps = [&](const StinkyRegister& r) {
        if (!r.isRegister() || isPseudoReg(r)) return false;
        for (unsigned off = 0; off < r.reg.num; ++off)
            if (vgprs.count(r.reg.idx + off)) return true;
        return false;
    };
    // gfx1250 MX WMMA srcs: B, A, C, MXSB, MXSA. Non-MX WMMA: A, B, C.
    if (isMXWMMA(matrix)) {
        if (srcs.size() >= 5) {
            if (overlaps(srcs[4])) return static_cast<int>(kDsMxsa);
            if (overlaps(srcs[3])) return static_cast<int>(kDsMxsb);
        }
        if (srcs.size() >= 2) {
            if (overlaps(srcs[1])) return static_cast<int>(kDsA);
            if (overlaps(srcs[0])) return static_cast<int>(kDsB);
        }
    } else {
        if (!srcs.empty() && overlaps(srcs[0])) return static_cast<int>(kDsA);
        if (srcs.size() >= 2 && overlaps(srcs[1])) return static_cast<int>(kDsB);
    }
    return -1;
}

static int matrixInputKindOfValu(const StinkyInstruction& matrix, const StinkyInstruction& valu) {
    std::unordered_set<uint32_t> vgprs;
    for (const StinkyRegister& r : valu.getDestRegs()) addVgprIdxs(r, vgprs);
    for (const StinkyRegister& r : valu.getSrcRegs()) addVgprIdxs(r, vgprs);
    return matrixInputKindOfVgprs(matrix, vgprs);
}

// Keep the ready queue's WMMA order and its chosen fence/TDM order. Overlap a bounded
// prefix of the tail prefetch with the last WMMAs, then let waitcnt and cluster-barrier
// insertion rebuild their waits on the new schedule.
static void overlapMediumFp4TailPrefetch(const RegionDAG& dag, std::span<IRBase*> scheduled) {
    SchedulingIRStats stats;
    for (const DAGNode& node : dag.nodes) stats.record(*node.inst);
    // The main-loop group also includes the LDS preload region before the backedge.
    // This region contains only the second current-trip batch and the next-trip batch.
    if (!stats.isThreeBankMediumFp4Loop() ||
        stats.dsLoadCount != 2 * stats.threeBankNextTripReadCount)
        return;

    // Measured on the 64-WMMA three-bank loop. Moving more reads increased pressure
    // on the DS queue; moving them earlier would also compete with current-trip reads.
    constexpr int kWmmaOverlap = 11;
    constexpr int kEarlyReads = 9;
    int remainingWmmas = stats.wmmaCount;
    size_t anchor = 0;
    size_t tail = 0;
    for (size_t i = 0; i < scheduled.size(); ++i) {
        if (!isMatrixInstruction(*cast<StinkyInstruction>(scheduled[i]))) continue;
        if (remainingWmmas-- == kWmmaOverlap) anchor = i;
        tail = i + 1;
    }

    std::vector<bool> move(scheduled.size(), false);
    int reads = 0;
    int tensors = 0;
    int fences = 0;
    for (size_t i = anchor; i < scheduled.size() && reads < kEarlyReads; ++i) {
        auto& inst = *cast<StinkyInstruction>(scheduled[i]);
        const bool syncOrLds = isBarrier(inst) || isTensorOp(inst) || isDSAccess(inst);
        if (!syncOrLds) continue;
        // Don't cross other LDS traffic, a preexisting barrier, or a partial chain.
        if (i < tail) return;
        if (isBarrier(inst) && isWorkgroupBarrier(inst) && inst.getModifier<MemTokenData>()) {
            ++fences;
        } else {
            SchedulingIRStats prefetch;
            prefetch.record(inst);
            if (!prefetch.threeBankNextTripReadCount && !prefetch.threeBankTensorPrefetchCount)
                return;
            reads += prefetch.threeBankNextTripReadCount;
            tensors += prefetch.threeBankTensorPrefetchCount;
        }
        move[i] = true;
    }
    if (reads != kEarlyReads || tensors != 2 || fences != 8) return;

    std::vector<IRBase*> candidate;
    candidate.reserve(scheduled.size());
    candidate.insert(candidate.end(), scheduled.begin(), scheduled.begin() + anchor);
    for (size_t i = tail; i < scheduled.size(); ++i)
        if (move[i]) candidate.push_back(scheduled[i]);
    for (size_t i = anchor; i < scheduled.size(); ++i)
        if (!move[i]) candidate.push_back(scheduled[i]);

    // Includes register/descriptor hazards, GIR fence windows and policy constraints.
    // If any part of the prefix is not ready, leave the original schedule intact.
    std::vector<size_t> positions(dag.nodes.size());
    for (size_t i = 0; i < candidate.size(); ++i)
        positions[dag.instToId.at(cast<StinkyInstruction>(candidate[i]))] = i;
    for (size_t from = 0; from < dag.graph.size(); ++from)
        for (unsigned to : dag.graph[from])
            if (positions[from] >= positions[to]) {
                PASS_DEBUG(std::cerr << "[DAG schedule] tail prefetch blocked by DAG edge "
                                     << from << " -> " << to << '\n');
                return;
            }

    std::copy(candidate.begin(), candidate.end(), scheduled.begin());
    PASS_DEBUG(std::cerr << "[DAG schedule] overlapped " << reads << " LDS prefetches with "
                         << kWmmaOverlap << " tail WMMAs\n");
}

// --- Region scheduler ---
//
// Build a DAG within a region and perform a stable topological schedule.
// Adds RAW/WAR/WAW deps for physical regs and also respects explicitPreds
// (only when both endpoints are inside the region).
static void scheduleRegionWithMovableSideEffects(
    IRList::iterator regionStart, IRList::iterator regionEnd, IRList::iterator blockBegin,
    std::vector<IRBase*>& scheduled, ReadyQueue& readyQueue,
    const std::unordered_map<StinkyInstruction*, unsigned>& wmmaIndex,
    const std::unordered_set<StinkyInstruction*>& nextTripPrefetches,
    const GirFrameHazardAnalysis::Result& girHazards, const GirFrameAnalysis::Result& girFrames,
    const GirPlanFenceCoverage& girFenceCoverage,
    const GirFenceWindowConstraints& girFenceWindowConstraints, int& fillerCount,
    bool enableTailPrefetchOverlap) {
    if (regionStart == regionEnd) {
        return;  // Empty region, nothing to schedule.
    }

    PASS_DEBUG(std::cerr << "Scheduling region with movable side effects:\n");
    PASS_DEBUG(for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
        StinkyInstruction& inst = getStinkyInst(it);
        inst.dump(std::cerr);
    });
    PASS_DEBUG(std::cerr << "\n");

    // Map each instruction to an unique id [0..n-1] and build register deps.
    dag::RegionDAG regionDag = dag::buildRegisterDependencyDAG(regionStart, regionEnd);
    // Only GIR places the fences these edges order, so a region with no frames has none to order.
    if (!girFrames.empty())
        dag::addGirFrameHazardEdges(regionDag, girHazards, girFenceCoverage,
                                    girFenceWindowConstraints);
    dag::DAGNodeList& dagNodes = regionDag.nodes;
    std::vector<std::unordered_set<unsigned>>& dagGraph = regionDag.graph;
    std::unordered_map<StinkyInstruction*, unsigned>& instToId = regionDag.instToId;
    const unsigned regionSize = static_cast<unsigned>(dagNodes.size());

    std::string regionBbLabel;
    if (regionStart != regionEnd) {
        if (BasicBlock* pbb = getStinkyInst(regionStart).getParent())
            regionBbLabel = pbb->getLabel();
    }

    if (regionSize == 0) return;

    // The region's estimated length in original program order (WMMA -> latencyCycles, its full
    // co-issue window; otherwise issueCycles): where the terminator that follows it sits, which
    // DAGNode::earliestClock is built from.
    int regionCycles = 0;
    // Prefix sum of the same cost, for the rules that need the SPAN between two nodes rather
    // than the region total: cumCycles[k] is the cycles before node k, so the last element IS
    // regionCycles.
    std::vector<int> cumCycles(regionSize + 1, 0);
    for (unsigned k = 0; k < regionSize; ++k) {
        const StinkyInstruction* inst = dagNodes[k].inst;
        regionCycles += isMatrixInstruction(*inst) ? inst->latencyCycles : inst->issueCycles;
        cumCycles[k + 1] = regionCycles;
    }

    if (readyQueue.clusterBarrierEnabled())
        applyClusterBarrierSccRule(dagNodes, instToId, dagGraph, regionCycles);

    // Pre-scan: mark VALU/transcendental nodes that directly feed a matrix op.
    // CDNA5ReadyQueue holds each behind the WMMA two before its first consumer.
    // Must run before dsReadPriority: outside ProgramOrder, parent-VALU inputs are the
    // first DS tier.
    for (unsigned i = 0; i < regionSize; ++i) {
        if (!isVectorALU(*dagNodes[i].inst) && !isTranscendental(*dagNodes[i].inst)) continue;
        for (unsigned succId : dagGraph[i]) {
            if (isMatrixInstruction(*dagNodes[succId].inst)) {
                dagNodes[i].feedsWmma = true;
                break;
            }
        }
    }

    // Pre-scan: assign dsReadPriority. Lower = pick first.
    // DsReadOrder::ProgramOrder keeps every load in DAG id order. Otherwise a
    // ds_load read by a feedsWmma VALU is issued first
    // among loads with the same deadline so splat v_perm can start without
    // waiting dscnt 0; the parent tier ranks kinds A→MXSA→MXSB→B. Remaining
    // loads keep DsReadOrder: affinity, then program order, which Tensile
    // emits as A→MXSA→MXSB→B. So splat-fed kinds go first and the rest keep the
    // base order, as Tensile global reads do (MxScaleLayout.splatFirst).
    {
        using DsReadOrder = PassFeatureConfig::DsReadOrder;
        const auto dsOrder =
            readyQueue.getPassContext().getPassFeatureConfig().dagFeatures.dsReadOrder;

        std::unordered_set<uint32_t> kindVgprs[kDsNumKinds];
        for (unsigned i = 0; i < regionSize; ++i) {
            const StinkyInstruction& inst = *dagNodes[i].inst;
            if (!isMatrixInstruction(inst)) continue;
            const auto& srcs = inst.getSrcRegs();
            if (isMXWMMA(inst)) {
                if (srcs.size() >= 2) {
                    addVgprIdxs(srcs[0], kindVgprs[kDsB]);
                    addVgprIdxs(srcs[1], kindVgprs[kDsA]);
                }
                if (srcs.size() >= 5) {
                    addVgprIdxs(srcs[3], kindVgprs[kDsMxsb]);
                    addVgprIdxs(srcs[4], kindVgprs[kDsMxsa]);
                }
            } else {
                if (!srcs.empty()) addVgprIdxs(srcs[0], kindVgprs[kDsA]);
                if (srcs.size() >= 2) addVgprIdxs(srcs[1], kindVgprs[kDsB]);
            }
        }

        PASS_DEBUG({
            std::cerr << "[DAG schedule] kind sizes A/MXSA/MXSB/B=" << kindVgprs[kDsA].size() << "/"
                      << kindVgprs[kDsMxsa].size() << "/" << kindVgprs[kDsMxsb].size() << "/"
                      << kindVgprs[kDsB].size() << "\n";
            for (unsigned i = 0; i < regionSize; ++i) {
                if (!isMatrixInstruction(*dagNodes[i].inst)) continue;
                std::cerr << "  matrix dagId=" << i << " mx=" << isMXWMMA(*dagNodes[i].inst)
                          << " nsrc=" << dagNodes[i].inst->getSrcRegs().size() << " srcs=";
                for (const StinkyRegister& s : dagNodes[i].inst->getSrcRegs()) {
                    if (s.isRegister())
                        std::cerr << " t" << (int)s.reg.type << ":" << s.reg.idx << "+"
                                  << s.reg.num;
                    else
                        std::cerr << " imm";
                }
                std::cerr << "\n";
            }
        });

        struct DsInfo {
            unsigned idx, affinity, srcReg, kindRank, schedulingDeadline;
        };

        struct MatrixConsumers {
            // Existing DS scheduling deadline. This intentionally follows every DAG successor,
            // including ordering-only edges, to preserve the scheduler's baseline priorities.
            unsigned schedulingDeadline = UINT_MAX;
            // Exact register-data consumer used only by the queue-fill policy.
            unsigned dataConsumer = UINT_MAX;
            bool dataConsumerThroughValu = false;
        };

        // Analyze matrix consumers once, but keep the existing scheduling deadline separate from
        // the exact register-data relationship queried by the queue-fill policy.
        auto matrixConsumers = [&](unsigned i) {
            std::unordered_set<uint32_t> dsDestVgprs;
            for (const StinkyRegister& reg : dagNodes[i].inst->getDestRegs())
                addVgprIdxs(reg, dsDestVgprs);
            MatrixConsumers result;
            for (unsigned succId : dagGraph[i]) {
                const DAGNode& succ = dagNodes[succId];
                if (isMatrixInstruction(*succ.inst)) {
                    result.schedulingDeadline = std::min(result.schedulingDeadline, succId);
                    if (instVgprsOverlap(*succ.inst, /*useDest=*/false, dsDestVgprs) &&
                        succId < result.dataConsumer) {
                        result.dataConsumer = succId;
                        result.dataConsumerThroughValu = false;
                    }
                    continue;
                }
                if (!succ.feedsWmma) continue;
                const bool dsFeedsValu =
                    instVgprsOverlap(*succ.inst, /*useDest=*/false, dsDestVgprs);
                std::unordered_set<uint32_t> valuDestVgprs;
                for (const StinkyRegister& reg : succ.inst->getDestRegs())
                    addVgprIdxs(reg, valuDestVgprs);
                for (unsigned mId : dagGraph[succId]) {
                    if (!isMatrixInstruction(*dagNodes[mId].inst)) continue;
                    result.schedulingDeadline = std::min(result.schedulingDeadline, mId);
                    if (dsFeedsValu &&
                        instVgprsOverlap(*dagNodes[mId].inst, /*useDest=*/false, valuDestVgprs) &&
                        mId < result.dataConsumer) {
                        result.dataConsumer = mId;
                        result.dataConsumerThroughValu = true;
                    }
                }
            }
            return result;
        };

        auto dsKindOf = [&](const StinkyInstruction& inst) -> int {
            for (unsigned k = 0; k < kDsNumKinds; ++k)
                if (instVgprsOverlap(inst, /*useDest=*/true, kindVgprs[k]))
                    return static_cast<int>(k);
            return -1;
        };

        std::vector<DsInfo> parentFed;
        std::vector<DsInfo> rest;

        for (unsigned i = 0; i < regionSize; ++i) {
            if (!isDSRead(*dagNodes[i].inst)) continue;

            unsigned affinity = UINT_MAX;
            bool userIsParentValu = false;
            int inferredKind = -1;
            // BFS through users, skip PHIs, find earliest WMMA consumer.
            // Walk past waitcnt region splits: a ds_load may feed a v_perm that
            // lives in a later region (e.g. X1 MXS splat after s_wait_dscnt).
            std::vector<StinkyInstruction*> q(dagNodes[i].inst->getUsers().begin(),
                                              dagNodes[i].inst->getUsers().end());
            std::unordered_set<StinkyInstruction*> seen;
            while (!q.empty()) {
                StinkyInstruction* u = q.back();
                q.pop_back();
                if (!seen.insert(u).second) continue;
                if (u->getUnifiedOpcode() == GFX::PHI) {
                    for (auto* pu : u->getUsers()) q.push_back(pu);
                    continue;
                }
                auto it = wmmaIndex.find(u);
                if (it != wmmaIndex.end()) {
                    unsigned candidate = it->second;
                    BasicBlock* producerBlock = dagNodes[i].inst->getParent();
                    BasicBlock* consumerBlock = u->getParent();
                    if (readyQueue.getPassContext()
                            .getPassFeatureConfig()
                            .dagFeatures.girFramePipeline &&
                        producerBlock != nullptr && consumerBlock != nullptr &&
                        girFrames.isBackEdge(producerBlock, consumerBlock))
                        candidate += static_cast<unsigned>(wmmaIndex.size());
                    affinity = std::min(affinity, candidate);
                }
                auto uit = instToId.find(u);
                if (uit != instToId.end() && dagNodes[uit->second].feedsWmma &&
                    !isMatrixInstruction(*u))
                    userIsParentValu = true;
                if (isVectorALU(*u) || isTranscendental(*u)) {
                    if (isMatrixInstruction(*u)) continue;
                    for (StinkyInstruction* uu : u->getUsers()) {
                        if (uu->getUnifiedOpcode() == GFX::PHI) {
                            for (auto* pu : uu->getUsers()) q.push_back(pu);
                            continue;
                        }
                        if (!isMatrixInstruction(*uu)) continue;
                        userIsParentValu = true;
                        const int k = matrixInputKindOfValu(*uu, *u);
                        if (k >= 0 && (inferredKind < 0 || k < inferredKind)) inferredKind = k;
                    }
                }
            }

            unsigned srcReg = 0;
            for (const StinkyRegister& s : dagNodes[i].inst->getSrcRegs())
                if (s.isRegister()) {
                    srcReg = s.reg.idx;
                    break;
                }

            const int destKind = dsKindOf(*dagNodes[i].inst);
            const int kind = destKind >= 0 ? destKind : inferredKind;
            const unsigned kindRank = kind >= 0 ? static_cast<unsigned>(kind) : kDsNumKinds;
            const MatrixConsumers consumers = matrixConsumers(i);
            dagNodes[i].dsFirstMatrixConsumer = consumers.dataConsumer;
            dagNodes[i].dsConsumerThroughValu = consumers.dataConsumerThroughValu;
            dagNodes[i].dsNextTripPrefetch = nextTripPrefetches.contains(dagNodes[i].inst);
            DsInfo info{i, affinity, srcReg, kindRank, consumers.schedulingDeadline};
            if (userIsParentValu)
                parentFed.push_back(info);
            else
                rest.push_back(info);
        }

        // The look-ahead spans every non-parent load in the region, so the
        // direction does not depend on how the loads are later grouped.
        auto mixedGroupAscending = [&](const std::vector<DsInfo>& dsReads) {
            // For AscendingCache: find first single-operand affinity group,
            // then zigzag backward through mixed groups.
            // For Ascending: all groups use ascending order.
            std::map<unsigned, std::set<unsigned>> groupSrcRegs;
            for (const DsInfo& d : dsReads) groupSrcRegs[d.affinity].insert(d.srcReg);

            // Determine sort direction for mixed groups via look-ahead.
            // Both Ascending and AscendingCache use look-ahead to find the
            // first single-operand group and load the absent operand first.
            // Ascending: all mixed groups use the same direction.
            // AscendingCache: mixed groups zigzag.
            std::map<unsigned, bool> groupAsc;  // affinity → ascending?
            {
                std::vector<unsigned> mixedAffinities;
                for (auto& [aff, regs] : groupSrcRegs)
                    if (regs.size() > 1) mixedAffinities.push_back(aff);

                bool hasSingleOpGroup = (groupSrcRegs.size() > mixedAffinities.size());

                if (dsOrder == DsReadOrder::AscendingCache && !mixedAffinities.empty()) {
                    // AscendingCache: always zigzag for cache reuse.
                    // If single-op anchor exists, work backward from it.
                    // Otherwise, first group ascending, then alternate.
                    bool asc = false;  // last mixed group descending for cache reuse
                    for (int i = (int)mixedAffinities.size() - 1; i >= 0; --i) {
                        groupAsc[mixedAffinities[i]] = asc;
                        asc = !asc;
                    }
                } else if (hasSingleOpGroup && !mixedAffinities.empty()) {
                    // Ascending with single-op anchor: load absent operand first.
                    // All mixed groups use the same direction.
                    bool asc = false;
                    for (int i = (int)mixedAffinities.size() - 1; i >= 0; --i)
                        groupAsc[mixedAffinities[i]] = asc;
                }
                // Ascending without anchor: groupAsc empty → default ascending.
            }
            return groupAsc;
        };

        auto assignPriorities = [&](std::vector<DsInfo>& dsReads, unsigned& pri, bool parentTier,
                                    const std::map<unsigned, bool>& groupAsc) {
            if (dsReads.empty()) return;

            if (parentTier) {
                // Parent-VALU inputs: A → MXSA → MXSB → B, then affinity / program order.
                std::sort(dsReads.begin(), dsReads.end(), [](const DsInfo& a, const DsInfo& b) {
                    if (a.kindRank != b.kindRank) return a.kindRank < b.kindRank;
                    if (a.affinity != b.affinity) return a.affinity < b.affinity;
                    return a.idx < b.idx;
                });
                for (const auto& d : dsReads) dagNodes[d.idx].dsReadPriority = pri++;
                return;
            }

            // Sort by affinity, then by DAG id.
            std::sort(dsReads.begin(), dsReads.end(), [](const DsInfo& a, const DsInfo& b) {
                return a.affinity != b.affinity ? a.affinity < b.affinity : a.idx < b.idx;
            });

            // Assign priority. Within each group, sort by DAG id
            // (ascending or descending per groupAsc).
            unsigned prevAff = UINT_MAX;
            std::vector<DsInfo*> group;
            auto flushGroup = [&]() {
                if (group.empty()) return;
                const auto it = groupAsc.find(prevAff);
                const bool asc = it == groupAsc.end() || it->second;
                if (!asc) {
                    // Reverse operand type order but keep DAG id order within
                    // each type. Sort by (srcReg descending, idx ascending).
                    std::stable_sort(
                        group.begin(), group.end(),
                        [](const DsInfo* a, const DsInfo* b) { return a->srcReg > b->srcReg; });
                }
                for (const auto* d : group) dagNodes[d->idx].dsReadPriority = pri++;
                group.clear();
            };
            for (auto& d : dsReads) {
                if (d.affinity != prevAff) {
                    flushGroup();
                    prevAff = d.affinity;
                }
                group.push_back(&d);
            }
            flushGroup();
        };

        // DS ordering has one model regardless of whether reset-time queue fill is enabled.
        // The exact data consumer above is gate metadata only; ordering keeps the existing
        // scheduling deadline, including ordering-only DAG edges.
        const std::map<unsigned, bool> restGroupAsc = mixedGroupAscending(rest);
        unsigned pri = 0;
        // LDS returns in order, so issuing by deadline (earliest in-region
        // matrix consumer) keeps a later consumer's load from being waited
        // out by an earlier one. Loads with no in-region consumer (next-trip
        // preloads) have no deadline and go last. Within one deadline the
        // parent tier leads: those loads still need the splat VALU.
        std::map<unsigned, std::pair<std::vector<DsInfo>, std::vector<DsInfo>>> byDeadline;
        for (const DsInfo& d : parentFed) byDeadline[d.schedulingDeadline].first.push_back(d);
        for (const DsInfo& d : rest) byDeadline[d.schedulingDeadline].second.push_back(d);
        if (dsOrder == DsReadOrder::ProgramOrder) {
            // No reorder (AABB): DAG id order; deadline and parent-tier grouping are skipped.
            for (const DsInfo& d : parentFed) dagNodes[d.idx].dsReadPriority = d.idx;
            for (const DsInfo& d : rest) dagNodes[d.idx].dsReadPriority = d.idx;
        } else {
            for (auto& [deadline, tiers] : byDeadline) {
                assignPriorities(tiers.first, pri, /*parentTier=*/true, restGroupAsc);
                assignPriorities(tiers.second, pri, /*parentTier=*/false, restGroupAsc);
            }
        }

        PASS_DEBUG({
            std::cerr << "[DAG schedule] dsReadPriority parentFed=" << parentFed.size()
                      << " rest=" << rest.size() << "\n";
            for (unsigned i = 0; i < regionSize; ++i) {
                if (!isDSRead(*dagNodes[i].inst) && !dagNodes[i].feedsWmma) continue;
                std::cerr << "  dagId=" << i << " pri=" << dagNodes[i].dsReadPriority
                          << " feedsWmma=" << dagNodes[i].feedsWmma << "\n";
            }
        });
    }

    // MSB-affinity tiebreak input (see DAGNode::msbRequirement).
    for (unsigned i = 0; i < regionSize; ++i)
        dagNodes[i].msbRequirement = requiredVgprMsb(*dagNodes[i].inst);

    // Scheduler-policy ordering requests are merged straight into the register-dependency
    // DAG, same as any other edge. A candidate edge is dropped when it would form a cycle
    // (these orderings are heuristic, not derived from real data dependencies, so
    // contradictory requests across barrier groups are possible).
    std::vector<HardSchedulingConstraint> requestedConstraints;
    const dag::RegionDependencies regionDeps{
        .dag = regionDag,
        .requestedConstraints = requestedConstraints,
        .storageRing = girFrames.empty() ? nullptr : &girFrames.storageRing};
    readyQueue.onInitRegion(regionStart, regionEnd, blockBegin, regionDeps);
    // Provenance only (not consulted by scheduling): which merged dagGraph edges are
    // policy-injected rather than real register dependencies, so debug output can still
    // tell them apart now that both live in the same graph.
    std::set<std::pair<unsigned, unsigned>> mergedHardConstraintEdges;
    std::vector<std::pair<unsigned, unsigned>> cycleFormingDrops;
    for (const auto& [predecessorId, successorId] : dag::mergeRequestedConstraints(
             dagGraph, instToId, requestedConstraints, &cycleFormingDrops)) {
        ++dagNodes[successorId].inDegree;
        mergedHardConstraintEdges.emplace(predecessorId, successorId);
        PASS_DEBUG(std::cerr << "[DAG hard constraint] add link " << predecessorId << " -> "
                             << successorId << "\n");
    }
    for (const auto& [predecessorId, successorId] : cycleFormingDrops)
        PASS_DEBUG(std::cerr << "[DAG hard constraint] skip cycle-forming link " << predecessorId
                             << " -> " << successorId << "\n");

    PASS_DEBUG(dag::dumpDAGGraph(regionDag, std::cerr, mergedHardConstraintEdges));

    // Kahn's algorithm with stable pick (by original order)

    assert(readyQueue.empty() && "Ready queue must be empty before scheduling a region");

    for (unsigned i = 0; i < regionSize; ++i) {
        if (dagNodes[i].inDegree == 0) readyQueue.push(&dagNodes[i]);
    }

    // Process the ready queue until it's empty.
    const size_t scheduleStart = scheduled.size();
    unsigned orderInRegion = 0;
    while (!readyQueue.empty()) {
        // Pop the last instruction from the ready queue.
        DAGNode* currentNode = readyQueue.pickOne();
        ++orderInRegion;

        // Filler instructions the queue emits before this pick; detached so the reorder
        // loop places them in order. The queue owns any arch/opcode knowledge.
        for (StinkyInstruction* filler : readyQueue.takePendingFillerInsts()) {
            PASS_DEBUG(std::cerr << "[DAG drain] emitting filler inst before dagId="
                                 << currentNode->id << "\n");
            scheduled.push_back(filler);
            readyQueue.onScheduled(*filler);
            ++fillerCount;
        }

        if (isBarrier(*currentNode->inst)) {
            PASS_DEBUG(std::cerr << "[DAG schedule] bb=\"" << regionBbLabel << "\" orderInRegion="
                                 << orderInRegion << " dagId=" << currentNode->id
                                 << " movable barrier (position in region schedule)\n";
                       currentNode->inst->dump(std::cerr); std::cerr << "\n");
        }

        // Add the instruction to the scheduled list.
        scheduled.push_back(currentNode->inst);
        readyQueue.onScheduled(*currentNode->inst);

        // Process all successors of the current node.
        for (unsigned succId : dagGraph[currentNode->id]) {
            DAGNode& succNode = dagNodes[succId];
            succNode.inDegree--;

            // If the successor now has in-degree 0, add it to the ready queue.
            if (succNode.inDegree == 0) {
                readyQueue.push(&succNode);
            }
        }
    }
    assert(orderInRegion == regionSize &&
           "Hard scheduling constraints must not leave unscheduled DAG nodes");
    // Filler instructions emitted by the ready queue do not have DAG edges.
    if (enableTailPrefetchOverlap && scheduled.size() - scheduleStart == regionSize)
        overlapMediumFp4TailPrefetch(regionDag, std::span(scheduled).subspan(scheduleStart));
}

// Schedule the instructions in the given IRList.
// This will split the instructions into regions based on side-effect instructions
// and schedule each region in a DAG.
//
// In the end, the instructions will be reordered in the block
// to reflect the scheduling order.
static void scheduleInDAG(BasicBlock& bb, ReadyQueue& readyQueue,
                          const std::unordered_map<StinkyInstruction*, unsigned>& wmmaIndex,
                          const std::unordered_set<StinkyInstruction*>& nextTripPrefetches,
                          const GirFrameHazardAnalysis::Result& girHazards,
                          const GirFrameAnalysis::Result& girFrames,
                          const GirPlanFenceCoverage& girFenceCoverage,
                          const GirFenceWindowConstraints& girFenceWindowConstraints,
                          bool enableTailPrefetchOverlap) {
    PASS_DEBUG(std::cerr << "*** Scheduling Instructions in DAG: ***\n");

    if (bb.empty()) return;

    std::vector<IRBase*> scheduled;
    scheduled.reserve(bb.size());
    // Filler instructions the ready queue emits during this block (detached; attached by
    // the reorder loop). Grows both `scheduled` and the final block, so the size check
    // adds it to bb.size().
    int fillerCount = 0;

    BasicBlock::iterator beginIt = bb.begin();
    BasicBlock::iterator endIt = bb.end();

    readyQueue.onInit(beginIt, endIt);

    BasicBlock::iterator regionStart = beginIt;

    for (BasicBlock::iterator it = beginIt; it != endIt; ++it) {
        IRBase* irNode = it.getNodePtr();
        auto* instPtr = dyn_cast<StinkyInstruction>(irNode);

        if (!instPtr) {
            // Non-instruction IR (e.g. AsmDirective): treat as non-movable
            // side-effect boundary so its position is strictly preserved.
            scheduleRegionWithMovableSideEffects(
                regionStart, it, beginIt, scheduled, readyQueue, wmmaIndex, nextTripPrefetches,
                girHazards, girFrames, girFenceCoverage, girFenceWindowConstraints, fillerCount,
                enableTailPrefetchOverlap);
            scheduled.push_back(irNode);
            regionStart = std::next(it);
            continue;
        }

        StinkyInstruction& inst = *instPtr;
        if (hasSideEffect(inst)) {
            scheduleRegionWithMovableSideEffects(
                regionStart, it, beginIt, scheduled, readyQueue, wmmaIndex, nextTripPrefetches,
                girHazards, girFrames, girFenceCoverage, girFenceWindowConstraints, fillerCount,
                enableTailPrefetchOverlap);

            scheduled.push_back(&inst);
            readyQueue.onScheduled(inst);

            PASS_DEBUG(std::cerr << "Scheduling non-movable side-effect instruction:\n";
                       inst.dump(std::cerr); std::cerr << "\n");

            // Start a new region after the side-effect instruction.
            regionStart = std::next(it);
        }
    }
    // Flush the last region if it has not been flushed yet.
    scheduleRegionWithMovableSideEffects(regionStart, endIt, beginIt, scheduled, readyQueue,
                                         wmmaIndex, nextTripPrefetches, girHazards, girFrames,
                                         girFenceCoverage, girFenceWindowConstraints, fillerCount,
                                         enableTailPrefetchOverlap);

    assert(scheduled.size() == bb.size() + static_cast<size_t>(fillerCount) &&
           "Scheduled instructions size must match original plus filler insts");

    // Now we have a scheduled list of instructions.
    // Reorder the block to reflect the scheduling (move each to end in order). Original
    // instructions already live in bb (remove+append repositions them); filler
    // instructions are detached (no parent) and are only appended.
    for (IRBase* ir : scheduled) {
        if (ir->getParent()) bb.removeIR(ir);
        bb.appendIR(ir);
    }

    readyQueue.onFinishBB();
}

// Convert tentative Layer 2 overlap candidates into the published analysis only
// when every ordering needed for that candidate appears in the final schedule.
// This also covers cycle-rejected hard constraints: they authorize a merge only
// if the unconstrained final order happens to satisfy the same safety contract.
Layer2BarrierOverlapAnalysis::Result validateLayer2BarrierOverlaps(
    Function& func, const std::vector<Layer2BarrierOverlapCandidate>& candidates) {
    struct Position {
        const BasicBlock* bb;
        unsigned index;
    };
    std::unordered_map<const StinkyInstruction*, Position> positions;
    for (const BasicBlock& bb : func) {
        unsigned index = 0;
        for (const IRBase& ir : bb) {
            if (const auto* inst = dyn_cast<StinkyInstruction>(&ir))
                positions.emplace(inst, Position{&bb, index++});
        }
    }

    Layer2BarrierOverlapAnalysis::Result result;
    for (const Layer2BarrierOverlapCandidate& candidate : candidates) {
        bool valid = true;
        for (const auto& [predecessor, successor] : candidate.requiredConstraints) {
            auto predecessorIt = positions.find(predecessor);
            auto successorIt = positions.find(successor);
            if (predecessorIt == positions.end() || successorIt == positions.end() ||
                predecessorIt->second.bb != successorIt->second.bb ||
                predecessorIt->second.index >= successorIt->second.index) {
                valid = false;
                break;
            }
        }
        if (!valid) continue;

        for (StinkyInstruction* barrierAfter : candidate.barriersAfter)
            for (StinkyInstruction* barrierBefore : candidate.barriersBefore)
                result.record(barrierAfter, barrierBefore);
    }
    return result;
}

// Checked on both sides of scheduling: the INCOMING order is the topological witness that keeps
// the same-trip frame hazard edges acyclic, the SCHEDULED order is what the scheduler owes.
void validateGirFrameHazardOrder(const GirFrameHazardAnalysis::Result& hazards, const char* when) {
    std::unordered_map<const StinkyInstruction*, size_t> orderIndex;
    std::unordered_map<const StinkyInstruction*, const BasicBlock*> orderBlock;
    std::unordered_set<const BasicBlock*> visited;
    for (const GirFrameHazard& hazard : hazards.hazards) {
        for (BasicBlock* block : {hazard.producer->getParent(), hazard.consumer->getParent()}) {
            if (!block || !visited.insert(block).second) continue;
            size_t index = 0;
            for (IRBase& node : *block) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!inst) continue;
                orderIndex[inst] = index++;
                orderBlock[inst] = block;
            }
        }
    }
    for (const GirFrameHazard& hazard : hazards.hazards) {
        if (hazard.gap != 0 || hazard.producer == hazard.consumer) continue;
        auto producer = orderIndex.find(hazard.producer);
        auto consumer = orderIndex.find(hazard.consumer);
        if (producer == orderIndex.end() || consumer == orderIndex.end()) continue;
        if (orderBlock[hazard.producer] == orderBlock[hazard.consumer] &&
            producer->second >= consumer->second)
            STINKY_UNREACHABLE((std::string("GIR frame hazard: the ") + when +
                                " order inverts a required same-trip edge in " +
                                orderBlock[hazard.producer]->getLabel())
                                   .c_str());
    }
}

class StinkyDAGSchedulerPass : public StinkyInstPass {
   public:
    static char ID;

    const char* getName() const override {
        return "StinkyDAGSchedulerPass";
    }

    PassID getPassID() const override {
        return &StinkyDAGSchedulerPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& AM) override {
        std::vector<Layer2BarrierOverlapCandidate> layer2BarrierOverlapCandidates;

        // Build def-use chains so we can look up cross-BB WMMA consumers
        // of ds_reads for wmmaAffinity annotation.
        const auto& domInfo = AM.getResult<DominanceAnalysis>(func);
        buildUseDefChain(func, domInfo, true);

        const auto& rpo = AM.getResult<BBIndexAnalysis>(func).rpo;

        // Pre-assign a function-wide index to each WMMA/SWMMA so wmmaAffinity
        // values are comparable across scheduling regions.
        std::unordered_map<StinkyInstruction*, unsigned> wmmaIndex;
        {
            unsigned idx = 0;
            for (auto* bb : rpo) {
                for (auto it = bb->begin(); it != bb->end(); ++it) {
                    auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                    if (!inst) continue;
                    if (isMatrixInstruction(*inst)) wmmaIndex[inst] = idx++;
                }
            }
        }

        const auto& loops = AM.getResult<LoopAnalysis>(func);
        const std::unordered_set<StinkyInstruction*> nextTripPrefetches =
            dag::findNextTripPrefetches(loops);
        const GirFrameAnalysis::Result girFrames = AM.getResult<GirFrameAnalysis>(func);
        const GirFrameHazardAnalysis::Result girHazards =
            AM.getResult<GirFrameHazardAnalysis>(func);
        // Built once, on the incoming order: that is the order GirFencePlacementPass elected each
        // fence against, so it names the windows this schedule owes rather than the ones it makes.
        const GirPlanFenceCoverage girFenceCoverage =
            girHazards.empty() ? GirPlanFenceCoverage{}
                               : buildGirPlanFenceCoverage(girFrames, girHazards);
        const GirFenceWindowConstraints girFenceWindowConstraints =
            girHazards.empty()
                ? GirFenceWindowConstraints{}
                : buildGirFenceWindowConstraints(girFrames, girHazards, girFenceCoverage);
        validateGirFrameHazardOrder(girHazards, "incoming");

        PASS_DEBUG(for (const Loop& loop
                        : loops) {
            std::cerr << "[LoopDetection] Loop: header="
                      << (loop.headerBB ? loop.headerBB->getLabel() : "?")
                      << " latch=" << (loop.latchBB ? loop.latchBB->getLabel() : "?") << "\n";
            for (BasicBlock* bb : loop.bodyBBs) {
                std::cerr << "  body: " << bb->getLabel() << " ->";
                for (BasicBlock* succ : bb->getSuccessors()) std::cerr << " " << succ->getLabel();
                std::cerr << "\n";
            }
        });

        // Cross-BB scheduling state shared across all BBs.
        // Written by all BBs in onFinishBB, read only by loop body BBs in onInit.
        ScheduleAnalysisCache analysisCache;

        // Per-loop ReadyQueue: shared across loop body BBs for loop-specific
        // scheduling state (wmmaNodeCounters, evenly-split config).
        std::map<const Loop*, std::unique_ptr<ReadyQueue>> loopQueues;

        // Map only loop body BBs to their loop — shared queue for loop iterations.
        std::unordered_map<BasicBlock*, const Loop*> bbToLoop;
        for (const Loop& loop : loops) {
            for (BasicBlock* bb : loop.bodyBBs) bbToLoop[bb] = &loop;
        }

        const GfxArchID archId =
            getGfxArchID(passCtx.getGemmTileConfig().arch[0], passCtx.getGemmTileConfig().arch[1],
                         passCtx.getGemmTileConfig().arch[2]);
        const uint32_t wavefrontSize = passCtx.getWavefrontSize();

        auto scheduleBlock = [&](BasicBlock* bb, ReadyQueue& rq) {
            AsmIRBuilder builder(*bb, archId);
            collapseExecMaskedRegions(*bb, builder, wavefrontSize);
            scheduleInDAG(*bb, rq, wmmaIndex, nextTripPrefetches, girHazards, girFrames,
                          girFenceCoverage, girFenceWindowConstraints,
                          archId == GfxArchID::Gfx1250 && bbToLoop.contains(bb) &&
                              !girFenceCoverage.byHazard.empty());
            expandExecMaskedGroups(*bb);
            auto candidates = rq.takeLayer2BarrierOverlapCandidates();
            layer2BarrierOverlapCandidates.insert(layer2BarrierOverlapCandidates.end(),
                                                  std::make_move_iterator(candidates.begin()),
                                                  std::make_move_iterator(candidates.end()));
        };

        for (auto* bb : rpo) {
            if (!passCtx.shouldProcessBasicBlock(*bb)) continue;

            auto it = bbToLoop.find(bb);
            if (it != bbToLoop.end()) {
                const Loop* loop = it->second;
                auto& rq = loopQueues[loop];
                if (!rq) {
                    rq = chooseReadyQueue(passCtx);
                    rq->setLoopContext(loop);
                }
                rq->setAnalysisCache(&analysisCache);
                scheduleBlock(bb, *rq);
            } else {
                auto rq = chooseReadyQueue(passCtx);
                rq->setAnalysisCache(&analysisCache);
                scheduleBlock(bb, *rq);
            }
        }
        validateGirFrameHazardOrder(girHazards, "scheduled");
        if (!girHazards.empty()) {
            AM.invalidate(func, preserveCFGAnalyses());
            (void)AM.getResult<GirFrameHazardAnalysis>(func);
        }
        AM.getResult<Layer2BarrierOverlapAnalysis>(func) =
            validateLayer2BarrierOverlaps(func, layer2BarrierOverlapCandidates);
        auto preserved = preserveCFGAnalyses();
        preserved.preserve<Layer2BarrierOverlapAnalysis>();
        return preserved;
    }
};

char StinkyDAGSchedulerPass::ID = 0;
}  // namespace

namespace stinkytofu {
namespace dag {
std::unique_ptr<ReadyQueue> chooseReadyQueue(const PassContext& passCtx) {
    if (isGfx125(passCtx.getGemmTileConfig().arch[0], passCtx.getGemmTileConfig().arch[1])) {
        PASS_DEBUG(std::cerr << "Using CDNA5ReadyQueue for scheduling\n");
        return std::make_unique<CDNA5ReadyQueue>(passCtx);
    }
    // The SCC chain lock applyClusterBarrierSccRule sets up is carried in the node fields and
    // honoured only by CDNA5ReadyQueue's pick loop. ReadyQueueByDAGid pops by id and reads
    // none of them, so it would issue a handshake barrier straight through an open chain --
    // the clobber this rule exists to prevent, and silently.
    if (passCtx.getPassFeatureConfig().dagFeatures.clusterBarrier) {
        STINKY_UNREACHABLE("ClusterBarrier scheduling requires CDNA5ReadyQueue");
    }
    PASS_DEBUG(std::cerr << "Using Default ReadyQueue for scheduling\n");
    return std::make_unique<ReadyQueueByDAGid>(passCtx);
}
}  // namespace dag

std::unique_ptr<Pass> createStinkyDAGSchedulerPass() {
    return std::make_unique<StinkyDAGSchedulerPass>();
}
}  // namespace stinkytofu
