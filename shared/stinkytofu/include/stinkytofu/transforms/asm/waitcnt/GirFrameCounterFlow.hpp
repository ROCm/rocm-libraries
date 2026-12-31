/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */
#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <utility>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/transforms/asm/waitcnt/WaitDataflow.hpp"
#include "stinkytofu/transforms/asm/waitcnt/WaitPlan.hpp"

namespace stinkytofu {
class Function;

namespace waitcnt {

/// Which hazard kinds required each planned wait. Beside the plan, not inside the shared
/// `WaitCountSpec`.
struct GirWaitKinds {
    std::map<std::pair<const StinkyInstruction*, CounterKind>, std::set<GirHazardKind>> anchors;
    std::map<std::pair<const BasicBlock*, CounterKind>, std::set<GirHazardKind>> tails;
};

/// Span walks remembered between wait solves. A walk asks only about the waits decided in the
/// blocks it enters, so its result stands until one of those changes. One object serves one
/// function and one frame analysis, and only while the IR is unchanged.
class GirFrameWaitCache {
   public:
    struct Impl;

    GirFrameWaitCache();
    ~GirFrameWaitCache();

    std::unique_ptr<Impl> impl;
};

/// Compute a finite-frame wait plan directly on `(ST basic block, GIR frame)` states.
/// `covers` must be the same predicate the caller emits with: a wait planned for a block that is
/// never written is not merely wasted, it demands a barrier nothing was asked to place.
/// \p coverage, when given, must be the fence coverage under exactly \p alsoFences; \p cache
/// carries span walks to later solves over the same function.
WaitInsertionPlan buildGirFrameWaitPlan(
    Function& function, const GirFrameAnalysis::Result& frames,
    const GirFrameHazardAnalysis::Result& hazards,
    const std::function<bool(const BasicBlock&)>& covers,
    const std::function<bool(const StinkyInstruction&)>& alsoFences = {},
    GirWaitKinds* kinds = nullptr, const GirPlanFenceCoverage* coverage = nullptr,
    GirFrameWaitCache* cache = nullptr);

/// Remove existing dscnt-only waits that cannot tighten the counter once `plan` is applied. The
/// plan is still virtual: this reconciles generic DS waits with GIR waits before the latter are
/// emitted, without weakening either producer's required drains.
void removeObservedDsWaitsRedundantWithPlan(Function& function, const WaitInsertionPlan& plan,
                                            const std::function<bool(const BasicBlock&)>& covers);

/// How often the planner has done its expensive steps on this thread. Its answers do not depend on
/// it: tests read it, because work done twice changes compile time and nothing else.
struct GirPlannerWork {
    size_t simulations = 0;  ///< Whole-function evaluations of a set of wait decisions.
    size_t spanQueries = 0;  ///< Calls of `girFrameIssuesAcrossSpan`.
    size_t blockScans = 0;   ///< Blocks read instruction by instruction for the span walks.
    size_t walks = 0;        ///< Walks of the frame graph from a producer to its anchor.
    size_t walkSteps = 0;    ///< The states those walks went through.
};
STINKYTOFU_EXPORT GirPlannerWork& girPlannerWork();

/// Same-counter issues standing at or after `producerIndex` once control reaches `anchorIndex` in
/// `anchorNode`, `span` frame-graph steps on; the producer itself counts as 1, so the wait that
/// retires it is `n - 1`.  -1 when no path arrives with it outstanding.
///
/// Exported so the pass that PLACES a fence measures its wait over the same frame span as the pass
/// that later fills it in; counting within one block instead makes the two disagree about a
/// loop-carried producer, whose issues live on the trips the block itself cannot see.
STINKYTOFU_EXPORT int girFrameIssuesAcrossSpan(const GirFrameAnalysis::Result& frames,
                                               CounterKind counter,
                                               const GirFrameNode& producerNode,
                                               size_t producerIndex, int span,
                                               const GirFrameNode& anchorNode, size_t anchorIndex);

/// Frame-graph steps from `from` to `to`, -1 when unreachable and 0 when they are the same node.
STINKYTOFU_EXPORT int girFrameDistance(const GirFrameAnalysis::Result& frames,
                                       const GirFrameNode& from, const GirFrameNode& to);

}  // namespace waitcnt
}  // namespace stinkytofu
