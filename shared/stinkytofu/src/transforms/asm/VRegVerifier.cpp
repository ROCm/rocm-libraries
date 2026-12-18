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

#include "stinkytofu/transforms/asm/VRegVerifier.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace stinkytofu {

namespace {

using Rule = VRegContractRule;

/// gfx1250's VGPR address segment size and VGPR allocation granule (daedalus'
/// ArchitectureRegisterLimits.gfx1250()).
constexpr uint64_t kVgprSegmentSize = 256;
constexpr uint64_t kVgprAllocationGranule = 16;

VRegContractViolation violation(Rule rule, std::vector<uint32_t> vregs, std::string text) {
    return VRegContractViolation{rule, std::move(vregs), std::move(text)};
}

/// "[a, b]", as Python prints a list.
std::string listText(const std::vector<uint32_t>& values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i)
        out += (i == 0 ? "" : ", ") + std::to_string(values[i]);
    return out + "]";
}

/// The first rule that entry `vreg` at `start` breaks by itself (step 1 of verifyVRegPlacement).
std::optional<VRegContractViolation> checkStart(const VRegTable& table,
                                                const VRegPlacementProblem& problem, uint32_t vreg,
                                                uint64_t start) {
    const VRegEntry& entry = table.entries[vreg];
    const VRegConstraint& constraint = problem.constraints[vreg];
    const uint64_t end = start + entry.size;
    const std::string label = "VReg " + entry.name;
    if (constraint.fixedStart && start != *constraint.fixedStart)
        return violation(Rule::FixedStart, {vreg},
                         label + ": start " + std::to_string(start) +
                             " does not equal fixed_start " +
                             std::to_string(*constraint.fixedStart));
    if (start % constraint.alignment != constraint.residue)
        return violation(Rule::Congruence, {vreg},
                         label + ": start " + std::to_string(start) +
                             " does not satisfy x == " + std::to_string(constraint.residue) +
                             " (mod " + std::to_string(constraint.alignment) + ")");
    if (constraint.endExclusive && end > *constraint.endExclusive)
        return violation(Rule::EndExclusive, {vreg},
                         label + ": [" + std::to_string(start) + ", " + std::to_string(end) +
                             ") exceeds end_exclusive " + std::to_string(*constraint.endExclusive));
    const bool vgpr = entry.type == RegType::V;
    const VRegBudget limits;
    if (end > (vgpr ? limits.vgpr : limits.sgpr))
        return violation(Rule::ArchitectureLimit, {vreg},
                         label + " exceeds architecture register limit");
    if (end > (vgpr ? problem.budget.vgpr : problem.budget.sgpr))
        return violation(Rule::Budget, {vreg}, label + " exceeds compilation budget");
    if (vgpr && constraint.singleSegment &&
        start / kVgprSegmentSize != (end - 1) / kVgprSegmentSize)
        return violation(Rule::Segment, {vreg}, label + " crosses a required single VGPR segment");
    return std::nullopt;
}

}  // namespace

const char* vregContractRuleName(VRegContractRule rule) {
    switch (rule) {
        case Rule::UnknownVReg:
            return "unknown_vreg";
        case Rule::FixedStart:
            return "fixed_start";
        case Rule::Congruence:
            return "congruence";
        case Rule::EndExclusive:
            return "end_exclusive";
        case Rule::ArchitectureLimit:
            return "architecture_limit";
        case Rule::Budget:
            return "budget";
        case Rule::Segment:
            return "segment";
        case Rule::MissingVReg:
            return "missing_vreg";
        case Rule::Conflict:
            return "conflict";
        case Rule::PressureAboveHighWater:
            return "pressure_above_high_water";
        case Rule::FailureWithPlacement:
            return "failure_with_placement";
        case Rule::FailureCategory:
            return "failure_category";
        case Rule::FailureText:
            return "failure_text";
        case Rule::FailureKind:
            return "failure_kind";
        case Rule::FailureVReg:
            return "failure_vreg";
        case Rule::FailureUnknownVReg:
            return "failure_unknown_vreg";
        case Rule::FailureIdentity:
            return "failure_identity";
        case Rule::FailureFixedVReg:
            return "failure_fixed_vreg";
        case Rule::FailureFields:
            return "failure_fields";
        case Rule::FailureFragmentation:
            return "failure_fragmentation";
    }
    return "unknown";
}

std::string describeVRegContractViolation(const VRegContractViolation& violation) {
    std::string vregs;
    for (uint32_t vreg : violation.vregs)
        vregs += (vregs.empty() ? "" : ",") + std::to_string(vreg);
    return std::string(vregContractRuleName(violation.rule)) +
           " (vregs=" + (vregs.empty() ? "-" : vregs) + "): " + violation.text;
}

std::optional<VRegContractViolation> verifyVRegPlacement(const VRegTable& table,
                                                         const VRegPlacementProblem& problem,
                                                         const std::vector<uint32_t>& starts,
                                                         VRegPlacementResult& out) {
    out = VRegPlacementResult{};
    const size_t entryCount = table.entries.size();

    // 1.: each start by itself.
    for (size_t v = 0; v < starts.size(); ++v) {
        const auto vreg = static_cast<uint32_t>(v);
        if (v >= entryCount)
            return violation(Rule::UnknownVReg, {vreg}, "unknown VReg ID " + std::to_string(v));
        if (auto broken = checkStart(table, problem, vreg, starts[v])) return broken;
    }

    // 2.: a start for every entry.
    std::vector<uint32_t> missing;
    for (size_t v = starts.size(); v < entryCount; ++v) missing.push_back(static_cast<uint32_t>(v));
    if (!missing.empty())
        return violation(Rule::MissingVReg, missing,
                         "missing assignment for VReg ID(s) " + listText(missing));

    // 3.: the conflicts, on the parts the edges name.
    for (const VRegConflictEdge& edge : problem.conflicts) {
        const uint64_t left = uint64_t{starts[edge.left.vreg]} + edge.left.offset;
        const uint64_t right = uint64_t{starts[edge.right.vreg]} + edge.right.offset;
        if (left < right + edge.right.count && right < left + edge.left.count)
            return violation(Rule::Conflict, {edge.left.vreg, edge.right.vreg},
                             "conflicting subranges overlap for VReg IDs " +
                                 std::to_string(edge.left.vreg) + " and " +
                                 std::to_string(edge.right.vreg));
    }

    // 4.: the result, as daedalus' AllocationResult.build derives and checks it.
    uint64_t vgprHighWater = 0;
    uint64_t sgprHighWater = 0;
    for (size_t v = 0; v < entryCount; ++v) {
        uint64_t& highWater = table.entries[v].type == RegType::V ? vgprHighWater : sgprHighWater;
        highWater = std::max(highWater, uint64_t{starts[v]} + table.entries[v].size);
    }
    if (problem.vgprPressure > vgprHighWater)
        return violation(Rule::PressureAboveHighWater, {},
                         "peak VGPR pressure cannot exceed a successful mapping high-water");
    if (problem.sgprPressure > sgprHighWater)
        return violation(Rule::PressureAboveHighWater, {},
                         "peak SGPR pressure cannot exceed a successful mapping high-water");
    out.budget = problem.budget;
    out.vgprHighWater = static_cast<uint32_t>(vgprHighWater);
    out.sgprHighWater = static_cast<uint32_t>(sgprHighWater);
    out.vgprResourceCount = static_cast<uint32_t>((vgprHighWater + kVgprAllocationGranule - 1) /
                                                  kVgprAllocationGranule * kVgprAllocationGranule);
    out.vgprPressure = problem.vgprPressure;
    out.sgprPressure = problem.sgprPressure;
    return std::nullopt;
}

std::optional<VRegContractViolation> verifyVRegStrategyFailure(
    const VRegTable& table, const VRegPlacementProblem& problem,
    const VRegAllocationFailure& failure) {
    using Category = VRegAllocationFailureCategory;
    if (failure.category != Category::AllocatorStrategyFailed &&
        failure.category != Category::AlignmentOrFrameFragmentation)
        return violation(Rule::FailureCategory, {},
                         std::string("strategy cannot report category ") +
                             vregAllocationFailureCategoryName(failure.category));
    if (failure.text.empty())
        return violation(Rule::FailureText, {}, "failure message must be a non-empty string");
    if (!failure.type || (*failure.type != RegType::V && *failure.type != RegType::S))
        return violation(Rule::FailureKind, {},
                         "unknown failure register kind " +
                             (failure.type ? std::to_string(static_cast<int>(*failure.type))
                                           : std::string("None")));
    if (!failure.vreg)
        return violation(Rule::FailureVReg, {},
                         "failure failed_vreg_id must be a non-negative int");
    const uint32_t vreg = *failure.vreg;
    if (vreg >= table.entries.size())
        return violation(Rule::FailureUnknownVReg, {vreg},
                         "failure references unknown VReg ID " + std::to_string(vreg));
    if (*failure.type != table.entries[vreg].type)
        return violation(Rule::FailureIdentity, {vreg},
                         "failure identity mismatch for VReg ID " + std::to_string(vreg));
    if (problem.constraints[vreg].fixedStart)
        return violation(Rule::FailureFixedVReg, {}, "strategy failure cannot target a fixed VReg");
    if (failure.blocker || failure.location)
        return violation(Rule::FailureFields, {},
                         "a strategy failure names no blocker and no location");
    if (failure.category == Category::AlignmentOrFrameFragmentation)
        return violation(Rule::FailureFragmentation, {},
                         "fragmentation failure requires a fixed blocking assignment");
    return std::nullopt;
}

std::optional<VRegContractViolation> verifyVRegStrategyResult(const VRegTable& table,
                                                              const VRegPlacementProblem& problem,
                                                              VRegPlacement& placement) {
    if (!placement.failure)
        return verifyVRegPlacement(table, problem, placement.starts, placement.result);
    if (!placement.starts.empty() || placement.result != VRegPlacementResult{})
        return violation(Rule::FailureWithPlacement, {},
                         "a strategy failure comes with no starts and no result");
    return verifyVRegStrategyFailure(table, problem, *placement.failure);
}

}  // namespace stinkytofu
