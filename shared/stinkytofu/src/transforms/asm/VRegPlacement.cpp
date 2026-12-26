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

#include "stinkytofu/transforms/asm/VRegPlacement.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "VRegStrategyRun.hpp"
#include "stinkytofu/transforms/asm/VRegVerifier.hpp"

namespace stinkytofu {

namespace {

/// The size of gfx1250's VGPR address segments.
constexpr uint32_t kVgprSegmentSize = 256;

/// The FMHA strategy keeps an entry whose endExclusive is a multiple of this within this many
/// registers below that end. A number of its own in daedalus (not the segment size of its
/// architecture), and applied to SGPR entries too.
constexpr uint32_t kFmhaWindow = 256;

constexpr std::string_view kFmhaAutomaticCandidate = "fmha-automatic-candidate";

/// The strategy names a table may use: daedalus' two (resolve_strategy in
/// allocation/strategies.py), the first of which an empty name selects here as daedalus' None
/// does, and the FMHA generator's (generators/attn/fmha_placement.py), which daedalus takes only
/// as a strategy object, never by this name.
constexpr std::array<std::string_view, 3> kStrategies{
    "widest-first-first-fit", "constraint-degree-first-first-fit", kFmhaAutomaticCandidate};

/// The bound of `budget` on registers of `type`. resolveVRegBudget keeps a budget within the
/// gfx1250 limits, so this is also daedalus' smaller of the two.
uint32_t boundOf(const VRegBudget& budget, RegType type) {
    return type == RegType::V ? budget.vgpr : budget.sgpr;
}

const char* typeLabel(RegType type) {
    return type == RegType::V ? "VGPR" : "SGPR";
}

/// Whether registers [start, start + size) of an entry with `constraint` stay in one VGPR
/// segment where the constraint requires it.
bool segmentAccepts(uint64_t start, uint32_t size, const VRegConstraint& constraint) {
    return !constraint.singleSegment ||
           start / kVgprSegmentSize == (start + size - 1) / kVgprSegmentSize;
}

/// Whether an entry of `type` and `size` with `constraint` may start at `start` by the rules that
/// do not depend on its end: the congruence and, for a VGPR entry, the segment rule.
bool startFits(RegType type, uint32_t size, const VRegConstraint& constraint, uint64_t start) {
    return start % constraint.alignment == constraint.residue &&
           (type == RegType::S || segmentAccepts(start, size, constraint));
}

/// Whether some start in [0, maxStart] fits (startFits). daedalus tries every start of the range;
/// only the starts the congruence accepts (residue, residue + alignment, ...) can pass, so only
/// those are tried.
bool someStartFits(RegType type, uint32_t size, const VRegConstraint& constraint,
                   uint64_t maxStart) {
    for (uint64_t start = constraint.residue; start <= maxStart; start += constraint.alignment)
        if (startFits(type, size, constraint, start)) return true;
    return false;
}

bool overlaps(uint64_t start, uint32_t count, uint64_t otherStart, uint32_t otherCount) {
    return start < otherStart + otherCount && otherStart < start + count;
}

VRegAllocationFailure failureOf(VRegAllocationFailureCategory category, std::string text) {
    VRegAllocationFailure failure;
    failure.category = category;
    failure.text = std::move(text);
    return failure;
}

VRegAllocationFailure entryFailure(VRegAllocationFailureCategory category, const VRegTable& table,
                                   uint32_t vreg, std::string text) {
    VRegAllocationFailure failure = failureOf(category, std::move(text));
    failure.type = table.entries[vreg].type;
    failure.vreg = vreg;
    return failure;
}

/// An entry whose registers from `start` reach beyond `end`, the smallest of its bounds.
VRegAllocationFailure beyondEnd(const VRegTable& table, uint32_t vreg, uint64_t start,
                                uint64_t end) {
    const VRegEntry& entry = table.entries[vreg];
    return entryFailure(VRegAllocationFailureCategory::EndExclusiveUnsatisfied, table, vreg,
                        "VReg " + entry.name + ": [" + std::to_string(start) + ", " +
                            std::to_string(start + entry.size) + ") exceeds " +
                            typeLabel(entry.type) + " effective end_exclusive " +
                            std::to_string(end));
}

/// The smallest of the bounds on the end of entry `vreg`: the budget and endExclusive.
uint64_t effectiveEnd(const VRegTable& table, const VRegBudget& budget,
                      const VRegConstraint& constraint, uint32_t vreg) {
    const uint32_t bound = boundOf(budget, table.entries[vreg].type);
    return constraint.endExclusive ? std::min(bound, *constraint.endExclusive) : bound;
}

/// The failure for constraints analyzeVRegConstraints could not combine or that a fixed start
/// does not meet. A malformed input fails as an unsupported register effect, as daedalus reports a
/// requirement's span outside its entry (it cannot express the other malformed inputs). For the
/// other failures daedalus decides by whether its message contains "end_exclusive": the message
/// names the bound that is not met, and the entry.
VRegAllocationFailure constraintFailure(const VRegTable& table,
                                        const VRegConstraintFailure& failure) {
    using Kind = VRegConstraintErrorKind;
    if (failure.kind == Kind::Malformed)
        return failureOf(VRegAllocationFailureCategory::UnsupportedDefUse, failure.text);
    const bool endNotMet =
        failure.kind == Kind::FixedStartNotBelowEnd || failure.kind == Kind::FixedRangeExceedsEnd ||
        table.entries[failure.vreg].name.find("end_exclusive") != std::string::npos;
    return failureOf(endNotMet ? VRegAllocationFailureCategory::EndExclusiveUnsatisfied
                               : VRegAllocationFailureCategory::AlignmentOrFrameFragmentation,
                     failure.text);
}

}  // namespace

std::string describeVRegAllocationFailure(const VRegAllocationFailure& failure) {
    const auto number = [](const std::optional<uint32_t>& value) {
        return value ? std::to_string(*value) : std::string("-");
    };
    std::string location = "-";
    if (failure.location)
        location = std::to_string(failure.location->position) + "/" +
                   std::to_string(failure.location->block) + "/" + number(failure.location->index);
    return std::string("allocation failure ") +
           vregAllocationFailureCategoryName(failure.category) +
           " (kind=" + (failure.type ? (*failure.type == RegType::V ? "v" : "s") : "-") +
           ", vreg=" + number(failure.vreg) + ", blocker=" + number(failure.blocker) +
           ", location=" + location + "): " + failure.text;
}

std::optional<std::string> planVRegPlacement(const VRegTable& table, VRegPlacementPlan& out) {
    out = VRegPlacementPlan{};
    const auto failWith = [&out](VRegAllocationFailure failure) -> std::optional<std::string> {
        out.failure = std::move(failure);
        return std::nullopt;
    };
    const size_t entryCount = table.entries.size();

    // 1. and 2.: the settings.
    if (table.mode != "auto" && table.mode != "manual")
        return "bad mode '" + table.mode + "'; expected 'auto' or 'manual'";
    VRegPlacementProblem problem;
    if (auto error = resolveVRegBudget(table, problem.budget)) return error;
    if (!table.strategy.empty() &&
        std::find(kStrategies.begin(), kStrategies.end(), table.strategy) == kStrategies.end())
        return "unknown placement strategy '" + table.strategy + "'";
    problem.strategy = table.strategy;
    if (table.mode == "manual") {
        std::string missing;
        for (const VRegEntry& entry : table.entries)
            if (!entry.constraint.fixedStart) missing += (missing.empty() ? "" : ", ") + entry.name;
        if (!missing.empty()) return "manual mode requires fixed_start for VReg(s): " + missing;
    }

    // 3.: the analyses. daedalus checks that operands name every entry before it builds the
    // control flow.
    std::vector<bool> named(entryCount, false);
    for (const VRegPoint& point : table.points) {
        if (!point.analyzed) continue;
        for (const VRegUse& operand : point.operandSpans)
            if (operand.span.vreg < entryCount) named[operand.span.vreg] = true;
    }
    std::string unnamed;
    for (size_t v = 0; v < entryCount; ++v)
        if (!named[v]) unnamed += (unnamed.empty() ? "" : ", ") + table.entries[v].name;
    if (!unnamed.empty())
        return failWith(failureOf(VRegAllocationFailureCategory::UnsupportedDefUse,
                                  "declared VReg(s) never referenced: " + unnamed));
    VRegControlFlow flow;
    if (auto error = buildVRegControlFlow(table, flow)) return error;
    VRegLiveness liveness;
    if (auto error = analyzeVRegLiveness(table, flow, liveness)) {
        VRegAllocationFailure failure =
            failureOf(VRegAllocationFailureCategory::UnsupportedDefUse, std::move(error->text));
        if (error->ordinal) {
            const VRegInstruction& instruction = flow.instructions[*error->ordinal];
            failure.location =
                VRegFailureLocation{*error->ordinal, instruction.block, instruction.index};
        }
        return failWith(std::move(failure));
    }
    VRegConstraints constraints;
    if (auto failure = analyzeVRegConstraints(table, constraints))
        return failWith(constraintFailure(table, *failure));
    VRegConflicts conflicts;
    if (auto error = analyzeVRegConflicts(table, flow, liveness, conflicts)) return error;
    const std::vector<VRegConstraint>& merged = constraints.merged;

    // 4.: the entries with a fixed start. Only an edge between two of them can keep one from its
    // start here. daedalus also checks the start against the entry's constraint again, which
    // analyzeVRegConstraints has done.
    std::vector<std::vector<const VRegConflictEdge*>> fixedEdges(entryCount);
    for (const VRegConflictEdge& edge : conflicts.edges)
        if (merged[edge.left.vreg].fixedStart && merged[edge.right.vreg].fixedStart) {
            fixedEdges[edge.left.vreg].push_back(&edge);
            fixedEdges[edge.right.vreg].push_back(&edge);
        }
    std::vector<std::optional<uint32_t>> placedAt(entryCount);
    for (uint32_t v = 0; v < entryCount; ++v) {
        const VRegConstraint& constraint = merged[v];
        if (!constraint.fixedStart) continue;
        const VRegEntry& entry = table.entries[v];
        const uint32_t start = *constraint.fixedStart;
        if (uint64_t{start} + entry.size > boundOf(problem.budget, entry.type))
            return failWith(
                beyondEnd(table, v, start, effectiveEnd(table, problem.budget, constraint, v)));
        if (entry.type == RegType::V && !segmentAccepts(start, entry.size, constraint))
            return failWith(entryFailure(
                VRegAllocationFailureCategory::AlignmentOrFrameFragmentation, table, v,
                "VReg " + entry.name + ": fixed range crosses a required single VGPR segment"));
        std::optional<uint32_t> blocker;
        for (const VRegConflictEdge* edge : fixedEdges[v]) {
            const bool ownIsLeft = edge->left.vreg == v;
            const VRegSpan& own = ownIsLeft ? edge->left : edge->right;
            const VRegSpan& other = ownIsLeft ? edge->right : edge->left;
            const std::optional<uint32_t>& otherStart = placedAt[other.vreg];
            if (otherStart &&
                overlaps(uint64_t{start} + own.offset, own.count,
                         uint64_t{*otherStart} + other.offset, other.count) &&
                (!blocker || other.vreg < *blocker))
                blocker = other.vreg;
        }
        if (blocker) {
            VRegAllocationFailure failure =
                entryFailure(VRegAllocationFailureCategory::PinnedConflict, table, v,
                             "fixed VRegs " + entry.name + " and " + table.entries[*blocker].name +
                                 " overlap in a required coexistence range");
            failure.blocker = blocker;
            return failWith(std::move(failure));
        }
        placedAt[v] = start;
        problem.fixed.push_back(VRegAssignment{v, start});
    }

    // 5.: every other entry has some start it may take, before conflicts are considered.
    std::vector<uint32_t> automatic;
    for (uint32_t v = 0; v < entryCount; ++v)
        if (!merged[v].fixedStart) automatic.push_back(v);
    std::stable_sort(automatic.begin(), automatic.end(), [&table](uint32_t a, uint32_t b) {
        return table.entries[a].size > table.entries[b].size;
    });
    for (uint32_t v : automatic) {
        const VRegEntry& entry = table.entries[v];
        const uint64_t end = effectiveEnd(table, problem.budget, merged[v], v);
        if (end < entry.size) return failWith(beyondEnd(table, v, 0, end));
        if (!someStartFits(entry.type, entry.size, merged[v], end - entry.size))
            return failWith(
                entryFailure(VRegAllocationFailureCategory::AlignmentOrFrameFragmentation, table, v,
                             "VReg " + entry.name +
                                 ": no start satisfies alignment/residue and frame constraints"));
    }

    // 6.: the pressure, found in step 3 but checked last.
    if (auto pressure = checkVRegPressure(table, conflicts, problem.budget)) {
        const VRegGroup& group = conflicts.groups[pressure->group];
        VRegAllocationFailure failure = failureOf(
            VRegAllocationFailureCategory::PressureLowerBoundExceedsBudget, pressure->text);
        failure.type = pressure->type;
        failure.location = VRegFailureLocation{group.position, group.block, group.index};
        return failWith(std::move(failure));
    }

    problem.constraints = merged;
    problem.conflicts = std::move(conflicts.edges);
    problem.vgprPressure = conflicts.vgprPressure.width;
    problem.sgprPressure = conflicts.sgprPressure.width;
    out.problem = std::move(problem);
    return std::nullopt;
}

namespace {

/// A conflict edge as one of its two entries sees it: the part of that entry and the other part.
struct EdgeEnd {
    const VRegSpan* own = nullptr;
    const VRegSpan* other = nullptr;
};

/// The lowest start of `domain` that fits (startFits) and at which none of `edges`, the edges of
/// the domain's entry, has its part overlap the other part where that part's entry is placed
/// (placedAt); nullopt when there is none. daedalus tests every edge at every start. Here each
/// edge to a placed entry marks the starts it forbids, which form one interval, in a difference
/// array, so that the edges are read once.
std::optional<uint32_t> lowestFreeStart(const VRegTable& table, const VRegConstraint& constraint,
                                        const VRegCandidateDomain& domain,
                                        const std::vector<EdgeEnd>& edges,
                                        const std::vector<std::optional<uint32_t>>& placedAt) {
    const VRegEntry& entry = table.entries[domain.vreg];
    if (uint64_t{domain.domainStart} + entry.size > domain.domainEnd) return std::nullopt;
    const int64_t first = domain.domainStart;
    const int64_t last = int64_t{domain.domainEnd} - entry.size;
    // change[s - first] is the number of edges that forbid start s and not s - 1, less the number
    // that forbid s - 1 and not s.
    std::vector<int64_t> change(static_cast<size_t>(last - first + 2), 0);
    for (const EdgeEnd& edge : edges) {
        const std::optional<uint32_t>& otherStart = placedAt[edge.other->vreg];
        if (!otherStart) continue;
        // The own part, at start + own.offset, overlaps the other part, at `at`, exactly for the
        // starts in [at - own.offset - own.count + 1, at + other.count - own.offset - 1].
        const int64_t at = int64_t{*otherStart} + edge.other->offset;
        const int64_t lo = std::max(first, at - edge.own->offset - edge.own->count + 1);
        const int64_t hi = std::min(last, at + edge.other->count - edge.own->offset - 1);
        if (lo > hi) continue;
        ++change[static_cast<size_t>(lo - first)];
        --change[static_cast<size_t>(hi - first + 1)];
    }
    int64_t forbidding = 0;
    for (int64_t start = first; start <= last; ++start) {
        forbidding += change[static_cast<size_t>(start - first)];
        if (forbidding == 0 && startFits(entry.type, entry.size, constraint, start))
            return static_cast<uint32_t>(start);
    }
    return std::nullopt;
}

}  // namespace

void placeFmhaAutomaticCandidate(const VRegTable& table, const VRegPlacementProblem& problem,
                                 VRegPlacement& out) {
    out = VRegPlacement{};
    const size_t entryCount = table.entries.size();
    const std::vector<VRegConstraint>& constraints = problem.constraints;
    std::vector<std::vector<EdgeEnd>> edgesOf(entryCount);
    for (const VRegConflictEdge& edge : problem.conflicts) {
        edgesOf[edge.left.vreg].push_back(EdgeEnd{&edge.left, &edge.right});
        edgesOf[edge.right.vreg].push_back(EdgeEnd{&edge.right, &edge.left});
    }

    // The order, by daedalus' key (kind, constrained, -degree, -count, id); an entry's degree is
    // its number of edges.
    std::vector<uint32_t> automatic;
    for (uint32_t v = 0; v < entryCount; ++v)
        if (!constraints[v].fixedStart) automatic.push_back(v);
    const auto key = [&](uint32_t v) {
        const VRegConstraint& constraint = constraints[v];
        const bool constrained = constraint.alignment > 1 || constraint.endExclusive.has_value();
        return std::make_tuple(table.entries[v].type != RegType::S, !constrained,
                               -static_cast<int64_t>(edgesOf[v].size()),
                               -static_cast<int64_t>(table.entries[v].size), v);
    };
    std::sort(automatic.begin(), automatic.end(),
              [&key](uint32_t a, uint32_t b) { return key(a) < key(b); });
    for (uint32_t v : automatic) {
        const std::optional<uint32_t>& end = constraints[v].endExclusive;
        const uint32_t domainStart =
            end && *end % kFmhaWindow == 0 && *end >= kFmhaWindow ? *end - kFmhaWindow : 0;
        const auto domainEnd =
            static_cast<uint32_t>(effectiveEnd(table, problem.budget, constraints[v], v));
        out.order.push_back(VRegCandidateDomain{v, domainStart, domainEnd});
    }

    std::vector<std::optional<uint32_t>> placedAt(entryCount);
    for (const VRegAssignment& assignment : problem.fixed)
        placedAt[assignment.vreg] = assignment.start;
    for (const VRegCandidateDomain& domain : out.order) {
        const std::optional<uint32_t> start = lowestFreeStart(
            table, constraints[domain.vreg], domain, edgesOf[domain.vreg], placedAt);
        if (!start) {
            out.failure = entryFailure(
                VRegAllocationFailureCategory::AllocatorStrategyFailed, table, domain.vreg,
                "VReg " + table.entries[domain.vreg].name +
                    ": deterministic FMHA first-fit found no legal candidate");
            return;
        }
        placedAt[domain.vreg] = start;
    }
    const auto placed = [](const std::optional<uint32_t>& start) { return start.has_value(); };
    if (!std::all_of(placedAt.begin(), placedAt.end(), placed)) return;
    for (const std::optional<uint32_t>& start : placedAt) out.starts.push_back(*start);
}

namespace {

/// What daedalus' own strategies return for a problem in which every entry has a fixed start:
/// those starts.
void keepFixedStarts(const VRegTable& table, const VRegPlacementProblem& problem,
                     VRegPlacement& out) {
    out = VRegPlacement{};
    out.starts.resize(table.entries.size());
    for (const VRegAssignment& assignment : problem.fixed)
        out.starts[assignment.vreg] = assignment.start;
}

}  // namespace

std::optional<VRegPlacementError> runVRegStrategy(const VRegTable& table,
                                                  const VRegPlacementProblem& problem,
                                                  VRegStrategy strategy, VRegPlacement& out) {
    out = VRegPlacement{};
    strategy(table, problem, out);
    const std::optional<VRegContractViolation> violation =
        verifyVRegStrategyResult(table, problem, out);
    if (!violation) return std::nullopt;
    out = VRegPlacement{};
    return VRegPlacementError{
        true, "internal error: placement strategy '" + problem.strategy +
                  "' returned an invalid result: " + describeVRegContractViolation(*violation)};
}

std::optional<VRegPlacementError> placeVRegs(const VRegTable& table, VRegPlacement& out) {
    out = VRegPlacement{};
    VRegPlacementPlan plan;
    if (auto error = planVRegPlacement(table, plan))
        return VRegPlacementError{false, std::move(*error)};
    if (plan.failure) {
        out.failure = std::move(plan.failure);
        return std::nullopt;
    }
    const std::string& strategy = plan.problem.strategy;
    if (strategy == kFmhaAutomaticCandidate)
        return runVRegStrategy(table, plan.problem, placeFmhaAutomaticCandidate, out);
    // daedalus' own strategies place only the entries without a fixed start; with none left, each
    // returns the fixed starts.
    if (plan.problem.fixed.size() == table.entries.size())
        return runVRegStrategy(table, plan.problem, keepFixedStarts, out);
    if (strategy.empty())
        return VRegPlacementError{false, "placement strategy '" + std::string(kStrategies[0]) +
                                             "' (the default) is not built in"};
    return VRegPlacementError{false, "placement strategy '" + strategy + "' is not built in"};
}

}  // namespace stinkytofu
