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

#include <cassert>
#include <iosfwd>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ReadyQueue.hpp"
#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/LoopDetection.hpp"

namespace stinkytofu {
namespace dag {

using DAGNodeList = std::vector<DAGNode>;

struct RegionDAG {
    DAGNodeList nodes;
    std::vector<std::unordered_set<unsigned>> graph;
    std::unordered_map<StinkyInstruction*, unsigned> instToId;
};

/// True if \p to is reachable from \p from by following \p graph's edges.
/// Used to reject a hard scheduling constraint that would introduce a cycle
/// before it is merged into the region's DAG.
inline bool hasPath(const std::vector<std::unordered_set<unsigned>>& graph, unsigned from,
                    unsigned to) {
    if (from == to) return true;

    std::vector<unsigned> pending{from};
    std::vector<bool> visited(graph.size(), false);
    visited[from] = true;
    while (!pending.empty()) {
        const unsigned current = pending.back();
        pending.pop_back();
        for (unsigned successor : graph[current]) {
            if (successor == to) return true;
            if (!visited[successor]) {
                visited[successor] = true;
                pending.push_back(successor);
            }
        }
    }
    return false;
}

/// Merge scheduler-policy \p requests into \p graph in request order. A request with an end
/// outside the region, or already an edge, is skipped; one that would close a cycle is dropped
/// and appended to \p cycleFormingDrops. Returns the edges added. The scheduler merges a region's
/// requests this way, and a queue planning their order runs it on a copy of the graph.
std::vector<std::pair<unsigned, unsigned>> mergeRequestedConstraints(
    std::vector<std::unordered_set<unsigned>>& graph,
    const std::unordered_map<StinkyInstruction*, unsigned>& instToId,
    const std::vector<HardSchedulingConstraint>& requests,
    std::vector<std::pair<unsigned, unsigned>>* cycleFormingDrops = nullptr);

/// Add a non-duplicate DAG edge and update the destination in-degree.
inline void addEdgeById(DAGNode* from, DAGNode* to,
                        std::vector<std::unordered_set<unsigned>>& graph) {
    if (from->id == to->id || graph[from->id].contains(to->id)) return;
    graph[from->id].insert(to->id);
    ++to->inDegree;
}

/// Build RAW/WAR/WAW edges for physical and pseudo registers over \p instructions
/// in program order. Dense node ids match instruction indices.
RegionDAG buildRegisterDependencyDAG(const std::vector<StinkyInstruction*>& instructions);

/// Same as above for an IRList region iterator pair.
RegionDAG buildRegisterDependencyDAG(IRList::iterator regionStart, IRList::iterator regionEnd);

/// Merge required same-trip frame-hazard edges whose endpoints are both in this region, and pin
/// each GIR fence between the ends of the cross-agent hazards it owns. \p fenceCoverage names
/// that ownership, and is built once on the incoming order -- the order placement decided on.
/// A cycle is a frame-model integration error, not an optional scheduler constraint.
void addGirFrameHazardEdges(RegionDAG& dag, const GirFrameHazardAnalysis::Result& hazards,
                            const GirPlanFenceCoverage& fenceCoverage,
                            const GirFenceWindowConstraints& windowConstraints);

/// The ds_read of every cross-agent WAR hazard, under the signal of each fence \p fenceCoverage
/// names an owner of it: the reads that fence waits for.
GirFenceWarReads girFenceWarReads(const GirFrameHazardAnalysis::Result& hazards,
                                  const GirPlanFenceCoverage& fenceCoverage);

/// Print each DAG node and its successor IDs. \p hardConstraintEdges, if given, marks which
/// edges are scheduler-policy links (not real register dependencies) merged into \p dag by
/// the caller, so debug output can still tell the two apart even though they now share one
/// graph.
void dumpDAGGraph(const RegionDAG& dag, std::ostream& os,
                  const std::set<std::pair<unsigned, unsigned>>& hardConstraintEdges = {});

/// The ds_reads in \p loops that prefetch for a later trip: following def-use through any
/// non-matrix instruction, at least one matrix consumer is reached and every one is reached
/// across a loop back edge. Reads the def-use chains buildUseDefChain() built.
std::unordered_set<StinkyInstruction*> findNextTripPrefetches(const std::vector<Loop>& loops);

}  // namespace dag
}  // namespace stinkytofu
