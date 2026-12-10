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
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <iostream>  // TODO: don't use iostream.
#include <map>
#include <memory>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/BuildDefUseChain.hpp"

namespace stinkytofu {
namespace dag {

// Defined in RegionDAG.hpp, which includes THIS header -- forward-declared to keep the
// dependency one-way. Region pre-scans in derived queues read the same graph the
// scheduler drains, rather than rebuilding their own view of it.
struct RegionDAG;

// WMMAs per TDM stage of a basic block: WMMAs / tensor_load groups (a group ends at a WMMA).
// A stage under minStageWmmas (PrefetchLeadMinStageWmmas) has no room for a multi-stage
// prefetch lead, so the block runs as if PrefetchLeadWmmas = 0. A single-stage lead only
// groups the prefetches in the tensor_load's window and needs no room, so a short stage keeps
// it. Blocks without WMMAs or tensor_loads keep any lead.
//
// A lead given in cycles (PrefetchLeadCycles) becomes windows of the block's first WMMA
// (its latency after the operand-format override), minus kLeadPlacementWindows, at least
// kSingleStageLeadBelow. A block without WMMAs keeps the lead in windows.
struct StageWmmaCounter {
    // A lead below this marks a single-stage loop body (tensilelite: no HalfPLR).
    static constexpr int kSingleStageLeadBelow = 8;
    // The first prefetch of a group lands about this many windows beyond its lead: the
    // tensor_load issues after the stage barrier whose planned window stands in for it.
    // NOTE: this is a correction for that mismatch between the lead the placement is given and
    // where the prefetch actually lands, not part of the lead model. The value is measured
    // (+2.0 to +2.8 windows on the gfx1250 MAF kernels). If the placement measures the lead from
    // the tensor_load's own window, this should become 0.
    static constexpr int kLeadPlacementWindows = 2;
    int wmmas = 0;
    int groups = 0;
    int wmmaCycles = 0;
    bool wmmaSinceTensorLoad = true;
    void add(const StinkyInstruction& inst) {
        if (inst.getHwInstDesc() == nullptr) return;
        if (isMatrixInstruction(inst)) {
            if (wmmas == 0) wmmaCycles = inst.latencyCycles;
            ++wmmas;
            wmmaSinceTensorLoad = true;
        } else if (isTensorLoad(inst)) {
            if (wmmaSinceTensorLoad) ++groups;
            wmmaSinceTensorLoad = false;
        }
    }
    int requestedLead(int leadWmmas, int leadCycles) const {
        if (leadCycles <= 0 || wmmaCycles <= 0) return leadWmmas;
        const int windows = (leadCycles + wmmaCycles - 1) / wmmaCycles - kLeadPlacementWindows;
        return std::max(windows, kSingleStageLeadBelow);
    }
    int effectiveLead(int lead, int minStageWmmas) const {
        const bool shortStage = groups > 0 && wmmas > 0 && wmmas < minStageWmmas * groups;
        return lead >= kSingleStageLeadBelow && shortStage ? 0 : lead;
    }
};

// REMOVED: Local buildUseDefChain() has been replaced by stinkytofu::buildUseDefChain()
// from BuildDefUseChain.hpp. All callers now use the shared implementation.

struct DAGNode {
    StinkyInstruction* inst;
    unsigned inDegree;
    unsigned id;
    // Pre-computed pick order for ds_reads. Lower = pick first.
    // Assigned by the pre-scan in scheduleRegionWithMovableSideEffects from
    // deadline (earliest in-region matrix consumer), parent-VALU inputs first,
    // then DsReadOrder + WMMA-affinity.
    unsigned dsReadPriority = UINT_MAX;
    // Earliest in-region matrix consumer of this ds_read, in DAG-node id order.
    // UINT_MAX means that the load feeds a later region/iteration. The pre-scan owns this
    // relationship so queue policies do not have to repeat its graph walk.
    unsigned dsFirstMatrixConsumer = UINT_MAX;
    // The consumer is reached through a parent VALU, so that VALU must be ready before the WMMA.
    bool dsConsumerThroughValu = false;
    // A ds_read whose matrix consumers are all in a later loop trip (dag::findNextTripPrefetches).
    bool dsNextTripPrefetch = false;
    // True when this VALU/transcendental has a direct matrix DAG successor.
    // CDNA5ReadyQueue holds these behind the WMMA two before their first consumer.
    // Set by the pre-scan in scheduleRegionWithMovableSideEffects.
    bool feedsWmma = false;
    // The s_set_vgpr_msb word this op needs (requiredVgprMsb); not needed() = no MSB
    // opinion. Filled by the pre-scan; drives the MSB-affinity tiebreak in pickFreeBest.
    VgprMsbRequirement msbRequirement;
    // --- Cluster-barrier SCC (ClusterBarrier kernels; see cluster-barrier.md) ---
    bool handshakeBarrier = false;
    unsigned sccChainId = 0;
    unsigned sccChainReaders = 0;  // def node only
    bool sccChainDef = false;
    // kRule3CrossLoop false: INT_MIN. true: live-out SCC def lead floor.
    int earliestClock = INT_MIN;

    DAGNode(StinkyInstruction* inst, unsigned id) : inst(inst), inDegree(0), id(id) {}
};

// A scheduler-only hard ordering constraint: first must issue before second.
// It is kept separate from the register-dependency DAG.
using HardSchedulingConstraint = std::pair<StinkyInstruction*, StinkyInstruction*>;

// The ds_reads each GIR fence waits for, keyed by the fence's signal.
using GirFenceWarReads =
    std::unordered_map<const StinkyInstruction*, std::unordered_set<const StinkyInstruction*>>;

// The ordering a region is scheduled under: the dependency edges that already exist,
// and the ones the queue would like added. Both members are edges of the same graph,
// which is what makes them one parameter rather than two -- it is not a bag for
// whatever a future hook happens to need.
struct RegionDependencies {
    // IN: register-dependency graph the scheduler is about to drain, handed over before
    // this region's policy edges are merged into it -- a pre-scan asking "which loads
    // does this WMMA wait on" wants the data dependencies, not the heuristic orderings.
    const RegionDAG& dag;

    // OUT: orderings the queue requests. The caller merges each into the DAG as an edge
    // and drops any that would close a cycle. Writable through a const RegionDependencies&:
    // the constness is the struct's, not the vector's.
    std::vector<HardSchedulingConstraint>& requestedConstraints;

    // IN: `GirFrameAnalysis::Result::storageRing` -- which ring (operand) each LDS memtoken is a
    // slot of, so a rule can ask whether two barriers name one buffer set. Null without GIR.
    const std::unordered_map<int, int>* storageRing = nullptr;

    // IN: the reads of the WAR hazards each GIR fence covers (girFenceWarReads()). A GIR fence
    // carries the memtokens of the slots its tensor_loads overwrite on the selected frame, which
    // need not be the ones its reads carry there, so the token match that plans a legacy barrier
    // can miss them. Null without GIR.
    const GirFenceWarReads* girFenceWarReads = nullptr;
};

// A Layer 2 overlap is only safe to publish after every ordering requested for
// the pair is observed in the final scheduled instruction order. Kept separate
// from Layer2BarrierOverlapAnalysis until that validation succeeds.
struct Layer2BarrierOverlapCandidate {
    std::vector<StinkyInstruction*> barriersAfter;
    std::vector<StinkyInstruction*> barriersBefore;
    std::vector<HardSchedulingConstraint> requiredConstraints;
};

// comparator: return true if a should come *after* b.
struct CompareByDAGid {
    bool operator()(const DAGNode* a, const DAGNode* b) const {
        return a->id < b->id;  // smaller id has higher priority
    }
};

// Cross-BB scheduling state: outstanding memory op latencies carried
// from one BB to the next via CFG predecessor lookup.
struct BBScheduleState {
    int gapCycles = 0;
    std::map<int, int> dsResiduals;
    // Cross-BB tensor_load_to_lds credit state (see CDNA5ReadyQueue). Carried to
    // successor BBs in a loop. Kept separate from dsResiduals.
    int globalReadInflightCount = 0;  // credits still in flight at BB end
    int globalReadResidual = 0;       // max remaining drain latency among them
    // Cross-BB ds_load (LDS return queue) credit state: each credit's own
    // remaining drain latency at BB end (InFlightQueue::residuals()), carried
    // to successor BBs in a loop so a fresh region doesn't model the LDS queue
    // as empty when hardware still has the prior iteration's tail draining.
    // Kept as the full per-entry list, not collapsed to a count/worst-case
    // pair, so seeding doesn't overstate how long every entry has left.
    std::vector<int> dsReadResiduals;
};

// Cache for cross-BB scheduling state. Lives in the scheduler's run() scope
// and is shared across all ReadyQueue instances via pointer.
// When an AnalysisManager is added, this class moves there — same interface.
class ScheduleAnalysisCache {
    std::map<BasicBlock*, BBScheduleState> bbStates_;

   public:
    void store(BasicBlock* bb, const BBScheduleState& state) {
        bbStates_[bb] = state;
    }

    const BBScheduleState* lookup(BasicBlock* bb) const {
        auto it = bbStates_.find(bb);
        return it != bbStates_.end() ? &it->second : nullptr;
    }

    void erase(BasicBlock* bb) {
        bbStates_.erase(bb);
    }
};

class ReadyQueue {
   public:
    explicit ReadyQueue(const PassContext& passCtx) : passCtx_(passCtx) {}

    const PassContext& getPassContext() const {
        return passCtx_;
    }

    // Mirrors ModuleOptions::ClusterBarrier (wired in Gfx1250Backend as
    // PassFeatureConfig::dagFeatures::clusterBarrier). When false, the DAG
    // scheduler follows the pre-cluster-barrier path.
    bool clusterBarrierEnabled() const {
        return passCtx_.getPassFeatureConfig().dagFeatures.clusterBarrier;
    }

    // Mirrors ModuleOptions::PlanGirFenceWarReads (wired in Gfx1250Backend as
    // PassFeatureConfig::dagFeatures::planGirFenceWarReads). When false, a GIR fence is planned
    // from its memtokens alone, as a legacy barrier is.
    bool planGirFenceWarReads() const {
        return passCtx_.getPassFeatureConfig().dagFeatures.planGirFenceWarReads;
    }

    virtual ~ReadyQueue() = default;

    // Pick one node from the ready queue based on some strategy.
    virtual DAGNode* pickOne() = 0;

    // Detached fillers to emit before the last picked node.
    virtual std::vector<StinkyInstruction*> takePendingFillerInsts() {
        return {};
    }

    virtual std::vector<Layer2BarrierOverlapCandidate> takeLayer2BarrierOverlapCandidates() {
        return {};
    }

    // Push a node into the ready queue which is ready to be scheduled
    // (i.e. all its deps are satisfied).
    virtual void push(DAGNode* node) = 0;

    virtual bool empty() const = 0;

    // Fixed-order issue timing, used by EstimateAsmCyclesPass to replay the final instruction
    // order. A queue that models timing overrides modelsIssueTiming() and replayIssue(). The
    // base has no model, so replayIssue does nothing and elapsedCycles stays 0.
    virtual void replayIssue(const StinkyInstruction& inst) {
        (void)inst;
    }

    virtual bool modelsIssueTiming() const {
        return false;
    }

    virtual int elapsedCycles() const {
        return 0;
    }

    // Hook for derived classes to do something when the first group of instructions are ready to
    // issue.
    virtual void onInit(IRList::iterator regionStart, IRList::iterator regionEnd) {}

    // Hook called before scheduling each region. \p blockBegin is the start of the basic block
    // (prefix [blockBegin, regionStart) is visible for cross-region / preloop state).
    // \p deps carries what the region depends on and what the queue may ask for; see
    // RegionDependencies.
    virtual void onInitRegion(IRList::iterator regionStart, IRList::iterator regionEnd,
                              IRList::iterator blockBegin, const RegionDependencies& deps) {
        (void)regionStart;
        (void)regionEnd;
        (void)blockBegin;
        (void)deps;
    }

    // Hook called for every instruction appended to the BB's final order, in order: picks,
    // filler instructions, and the side-effect instructions between regions.
    virtual void onScheduled(const StinkyInstruction& inst) {
        (void)inst;
    }

    // Hook called after a basic block has been fully scheduled. When the queue is
    // reused across BBs in a loop, this lets derived classes snapshot scheduling
    // state that a successor BB's onInit can restore.
    virtual void onFinishBB() {}

    // Set the cross-BB scheduling state cache. Derived classes use this to
    // read/write cross-BB latency info in onInit/onFinishBB.
    void setAnalysisCache(ScheduleAnalysisCache* cache) {
        analysisCache_ = cache;
    }

    ScheduleAnalysisCache* getAnalysisCache() const {
        return analysisCache_;
    }

    // Set the loop context for the current BB being scheduled.
    // Called before onInit. \p loop is null if the BB is not part of any loop.
    void setLoopContext(const Loop* loop) {
        loop_ = loop;
    }

    const Loop* getLoop() const {
        return loop_;
    }

   private:
    const PassContext& passCtx_;
    const Loop* loop_ = nullptr;
    ScheduleAnalysisCache* analysisCache_ = nullptr;
};

using DAGidPriorityQueue = std::priority_queue<DAGNode*, std::vector<DAGNode*>, CompareByDAGid>;

// Ordered set of DAGNode* sorted by DAG id (smallest first).
// Same asymptotic cost as DAGidPriorityQueue for top/pop/push, but also
// supports iterating in priority order and erasing any element in O(log N).
class ReadySetByDAGid {
    std::set<DAGNode*, CompareByDAGid> set;

   public:
    DAGNode* top() const {
        return *set.begin();
    }

    void pop() {
        set.erase(set.begin());
    }

    void push(DAGNode* node) {
        set.insert(node);
    }

    bool empty() const {
        return set.empty();
    }

    size_t size() const {
        return set.size();
    }

    void erase(DAGNode* node) {
        set.erase(node);
    }

    bool contains(DAGNode* node) const {
        return set.contains(node);
    }

    using iterator = std::set<DAGNode*, CompareByDAGid>::iterator;
    using const_iterator = std::set<DAGNode*, CompareByDAGid>::const_iterator;

    iterator begin() {
        return set.begin();
    }

    iterator end() {
        return set.end();
    }

    const_iterator begin() const {
        return set.begin();
    }

    const_iterator end() const {
        return set.end();
    }
};

class ReadyQueueByDAGid : public ReadyQueue {
    DAGidPriorityQueue queue;

   public:
    explicit ReadyQueueByDAGid(const PassContext& passCtx) : ReadyQueue(passCtx) {}

    DAGNode* pickOne() override;

    void push(DAGNode* node) override {
        queue.push(node);
    }

    bool empty() const override {
        return queue.empty();
    }
};

inline DAGNode* ReadyQueueByDAGid::pickOne() {
    assert(!queue.empty() && "Ready queue must not be empty");
    DAGNode* node = queue.top();
    queue.pop();
    return node;
}

// Arch switch shared by the scheduler and EstimateAsmCyclesPass. Defined in
// StinkyDAGSchedulerPass.cpp, the only TU that includes each CDNA*.hpp.
std::unique_ptr<ReadyQueue> chooseReadyQueue(const PassContext& passCtx);

struct MFMAIssueConfig {
    int latency = 0;                // original mfma latency
    int avgIssueInterval = 0;       // average issue interval for mfma
    int totalIssuedCycles = 0;      // total issued cycles in the region
    int totalMfmaIssuedCycles = 0;  // total mfma issued cycles in the region
    int issuedCount = 0;            // total mfma issued count in the region
};

struct WMMAIssueConfig {
    int latency = 0;      // WMMA latencyCycles (for barrier threshold math)
    int issueCycles = 1;  // single-WMMA issue cycles
    int issuedCount = 0;  // WMMA count in region (for barrier threshold math)
};
}  // namespace dag
}  // namespace stinkytofu
