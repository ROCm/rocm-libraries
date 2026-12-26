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

// stinkytofu.VRegTable: how a Python producer that leaves register placement to StinkyTofu
// states its virtual registers (ir/asm/VRegTable.hpp) and attaches them to a module.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <vector>

#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"
#include "stinkytofu/transforms/asm/VRegPlacement.hpp"
#include "stinkytofu/transforms/asm/VRegPlacementPass.hpp"
#include "stinkytofu/transforms/asm/VRegVerifier.hpp"

namespace nb = nanobind;
using namespace stinkytofu;

namespace {

[[noreturn]] void fail(const std::string& method, const std::string& message) {
    throw nb::value_error(("VRegTable." + method + ": " + message).c_str());
}

VRegConstraint makeConstraint(const char* method, std::optional<int64_t> fixedStart, bool preloaded,
                              int64_t alignment, int64_t residue,
                              std::optional<int64_t> endExclusive, bool singleSegment,
                              bool nonspillable) {
    const int64_t limit = 1U << 20U;
    if (fixedStart && (*fixedStart < 0 || *fixedStart > limit))
        fail(method, "'fixed_start' is out of range");
    if (alignment < 1 || alignment > limit) fail(method, "'alignment' must be positive");
    if (residue < 0 || residue >= alignment) fail(method, "'residue' must be in [0, alignment)");
    if (endExclusive && (*endExclusive < 0 || *endExclusive > limit))
        fail(method, "'end_exclusive' is out of range");
    VRegConstraint constraint;
    if (fixedStart) constraint.fixedStart = static_cast<uint32_t>(*fixedStart);
    constraint.preloaded = preloaded;
    constraint.alignment = static_cast<uint32_t>(alignment);
    constraint.residue = static_cast<uint32_t>(residue);
    if (endExclusive) constraint.endExclusive = static_cast<uint32_t>(*endExclusive);
    constraint.singleSegment = singleSegment;
    constraint.nonspillable = nonspillable;
    return constraint;
}

nb::dict constraintDict(const VRegConstraint& constraint) {
    nb::dict out;
    out["fixed_start"] = constraint.fixedStart ? nb::object(nb::int_(*constraint.fixedStart))
                                               : nb::object(nb::none());
    out["preloaded"] = constraint.preloaded;
    out["alignment"] = constraint.alignment;
    out["residue"] = constraint.residue;
    out["end_exclusive"] = constraint.endExclusive ? nb::object(nb::int_(*constraint.endExclusive))
                                                   : nb::object(nb::none());
    out["single_segment"] = constraint.singleSegment;
    out["nonspillable"] = constraint.nonspillable;
    return out;
}

nb::tuple spanTuple(const VRegSpan& span) {
    return nb::make_tuple(span.vreg, span.offset, span.count);
}

nb::tuple useTuple(const VRegUse& use) {
    return nb::make_tuple(use.span.vreg, use.span.offset, use.span.count,
                          use.reads ? (use.writes ? "rw" : "r") : "w");
}

/// [(id, lo, hi)] in the set's order.
nb::list rangeList(const VRegRangeSet& registers) {
    nb::list out;
    for (const VRegInterval& interval : registers)
        out.append(nb::make_tuple(interval.vreg, interval.lo, interval.hi));
    return out;
}

/// Raises ValueError "VRegTable.METHOD: " followed by describeVRegAllocationFailure's text.
[[noreturn]] void failWith(const std::string& method, const VRegAllocationFailure& failure) {
    fail(method, describeVRegAllocationFailure(failure));
}

/// {"starts", "high_water": (vgpr, sgpr), "vgpr_resource_count", "pressure": (vgpr, sgpr),
/// "budget": (vgpr, sgpr)}.
nb::dict resultDict(const std::vector<uint32_t>& starts, const VRegPlacementResult& result) {
    nb::list startList;
    for (uint32_t start : starts) startList.append(start);
    nb::dict out;
    out["starts"] = startList;
    out["high_water"] = nb::make_tuple(result.vgprHighWater, result.sgprHighWater);
    out["vgpr_resource_count"] = result.vgprResourceCount;
    out["pressure"] = nb::make_tuple(result.vgprPressure, result.sgprPressure);
    out["budget"] = nb::make_tuple(result.budget.vgpr, result.budget.sgpr);
    return out;
}

// The exceptions StinkyAsmModule.runOptimizationPipeline raises for a VRegTable it cannot place,
// one per kind of VRegPlacementRefusal; created by init_vreg_table.
PyObject* gAllocationError = nullptr;
PyObject* gTableError = nullptr;
PyObject* gInternalError = nullptr;

nb::object noneOr(const std::optional<uint32_t>& value) {
    return value ? nb::object(nb::int_(*value)) : nb::object(nb::none());
}

/// Raises an exception of `type` with `message` and each of `attributes` set on it.
[[noreturn]] void raiseWith(PyObject* type, const std::string& message,
                            const nb::dict& attributes) {
    nb::object error = nb::steal(PyObject_CallFunction(type, "s", message.c_str()));
    if (!error.is_valid()) throw nb::python_error();
    for (auto [key, value] : attributes) nb::setattr(error, key, value);
    PyErr_SetObject(type, error.ptr());
    throw nb::python_error();
}

class PyVRegTable {
   public:
    int64_t declare(const std::string& kind, int64_t size, const std::string& name,
                    std::optional<int64_t> fixedStart, bool preloaded, int64_t alignment,
                    int64_t residue, std::optional<int64_t> endExclusive, bool singleSegment,
                    bool nonspillable) {
        if (kind != "v" && kind != "s") fail("declare", "'kind' must be 'v' or 's'");
        if (size < 1 || size > 0xffff) fail("declare", "'size' must be in [1, 65535]");
        VRegEntry entry;
        entry.type = kind == "v" ? RegType::V : RegType::S;
        for (const VRegEntry& other : table_.entries)
            if (other.type == entry.type) entry.base = other.base + other.size;
        entry.size = static_cast<uint32_t>(size);
        entry.name = name;
        entry.constraint = makeConstraint("declare", fixedStart, preloaded, alignment, residue,
                                          endExclusive, singleSegment, nonspillable);
        table_.entries.push_back(std::move(entry));
        return static_cast<int64_t>(table_.entries.size() - 1);
    }

    StinkyRegister reg(int64_t id, int64_t offset, int64_t count) const {
        const VRegSpan span = makeSpan("reg", id, offset, count);
        const VRegEntry& entry = table_.entries[span.vreg];
        return StinkyRegister::VirtualReg(entry.type, entry.base + span.offset,
                                          static_cast<uint16_t>(span.count));
    }

    void require(int64_t id, int64_t offset, int64_t count, std::optional<int64_t> fixedStart,
                 bool preloaded, int64_t alignment, int64_t residue,
                 std::optional<int64_t> endExclusive, bool singleSegment, bool nonspillable) {
        VRegRequirement requirement;
        requirement.span = makeSpan("require", id, offset, count);
        requirement.constraint = makeConstraint("require", fixedStart, preloaded, alignment,
                                                residue, endExclusive, singleSegment, nonspillable);
        table_.requirements.push_back(requirement);
    }

    int64_t block(const std::string& label, const nb::list& successors) {
        VRegBlock entry;
        entry.label = label;
        for (nb::handle item : successors) {
            int64_t successor = 0;
            try {
                successor = nb::cast<int64_t>(item);
            } catch (const std::bad_cast&) {
                fail("block", "a successor must be the index of a block");
            }
            if (successor < 0 || successor > UINT32_MAX)
                fail("block", "a successor must be the index of a block");
            entry.successors.push_back(static_cast<uint32_t>(successor));
        }
        table_.blocks.push_back(std::move(entry));
        return static_cast<int64_t>(table_.blocks.size() - 1);
    }

    nb::dict controlFlow() const {
        VRegControlFlow flow;
        if (const auto error = buildVRegControlFlow(table_, flow)) fail("control_flow", *error);
        nb::list blocks;
        for (const VRegBlockFlow& block : flow.blocks) {
            nb::list successors;
            for (uint32_t successor : block.successors) successors.append(successor);
            nb::dict row;
            row["successors"] = successors;
            row["reachable"] = block.reachable;
            row["first"] = block.first;
            row["count"] = block.count;
            blocks.append(row);
        }
        nb::list instructions;
        for (const VRegInstruction& inst : flow.instructions)
            instructions.append(nb::make_tuple(inst.block, inst.index, inst.point));
        nb::dict out;
        out["blocks"] = blocks;
        out["instructions"] = instructions;
        return out;
    }

    nb::dict liveness() const {
        VRegControlFlow flow;
        if (const auto error = buildVRegControlFlow(table_, flow)) fail("liveness", *error);
        VRegLiveness liveness;
        if (const auto error = analyzeVRegLiveness(table_, flow, liveness))
            fail("liveness", error->text);
        nb::list blocks;
        for (const VRegBlockLiveness& block : liveness.blocks) {
            nb::dict row;
            row["live_in"] = rangeList(block.liveIn);
            row["live_out"] = rangeList(block.liveOut);
            row["defined_in"] = rangeList(block.definedIn);
            row["defined_out"] = rangeList(block.definedOut);
            blocks.append(row);
        }
        nb::list instructions;
        for (const VRegInstructionLiveness& inst : liveness.instructions) {
            nb::dict row;
            row["ordinal"] = inst.ordinal;
            row["live_before"] = rangeList(inst.liveBefore);
            row["live_after"] = rangeList(inst.liveAfter);
            row["live_during"] = rangeList(inst.liveDuring);
            row["in_flight"] = rangeList(inst.inFlight);
            row["defined_before"] = rangeList(inst.definedBefore);
            row["defined_after"] = rangeList(inst.definedAfter);
            instructions.append(row);
        }
        nb::list coexistence;
        for (const VRegCoexistence& pair : liveness.coexistence)
            coexistence.append(nb::make_tuple(pair.block, pair.index, pair.ordinal, pair.left.vreg,
                                              pair.left.offset, pair.left.count, pair.right.vreg,
                                              pair.right.offset, pair.right.count));
        nb::dict out;
        out["blocks"] = blocks;
        out["instructions"] = instructions;
        out["coexistence"] = coexistence;
        return out;
    }

    nb::dict constraints() const {
        VRegConstraints constraints;
        if (const auto failure = analyzeVRegConstraints(table_, constraints))
            fail("constraints", failure->text);
        nb::list authoredAndWidth;
        for (const VRegConstraint& constraint : constraints.authoredAndWidth)
            authoredAndWidth.append(constraintDict(constraint));
        nb::list merged;
        for (const VRegConstraint& constraint : constraints.merged)
            merged.append(constraintDict(constraint));
        nb::dict out;
        out["authored_and_width"] = authoredAndWidth;
        out["merged"] = merged;
        return out;
    }

    nb::dict conflicts() const {
        VRegControlFlow flow;
        VRegLiveness liveness;
        VRegConflicts conflicts;
        analyzeConflicts("conflicts", flow, liveness, conflicts);
        nb::list groups;
        for (const VRegGroup& group : conflicts.groups) {
            const VRegRangeSet& registers = vregGroupRegisters(liveness, group);
            uint64_t vgprs = 0;
            uint64_t sgprs = 0;
            for (const VRegInterval& interval : registers)
                (table_.entries[interval.vreg].type == RegType::V ? vgprs : sgprs) +=
                    interval.hi - interval.lo;
            nb::dict row;
            row["source"] = vregGroupSourceName(group.source);
            row["position"] = group.position;
            row["block"] = group.block;
            row["index"] =
                group.index ? nb::object(nb::int_(*group.index)) : nb::object(nb::none());
            row["registers"] = rangeList(registers);
            row["widths"] = nb::make_tuple(vgprs, sgprs);
            groups.append(row);
        }
        const auto peakDict = [](const VRegPressurePeak& peak) {
            nb::list activeSpans;
            for (const VRegSpan& span : peak.activeSpans) activeSpans.append(spanTuple(span));
            nb::dict row;
            row["width"] = peak.width;
            row["group"] = peak.group ? nb::object(nb::int_(*peak.group)) : nb::object(nb::none());
            row["active_spans"] = activeSpans;
            return row;
        };
        nb::dict pressure;
        pressure["v"] = peakDict(conflicts.vgprPressure);
        pressure["s"] = peakDict(conflicts.sgprPressure);
        nb::list edges;
        for (const VRegConflictEdge& edge : conflicts.edges)
            edges.append(nb::make_tuple(edge.left.vreg, edge.left.offset, edge.left.count,
                                        edge.right.vreg, edge.right.offset, edge.right.count));
        nb::list edgeDegree;
        for (uint32_t degree : conflicts.edgeDegree) edgeDegree.append(degree);
        nb::list neighbourCount;
        for (uint32_t count : conflicts.neighbourCount) neighbourCount.append(count);
        nb::dict out;
        out["groups"] = groups;
        out["pressure"] = pressure;
        out["edges"] = edges;
        out["edges_from_groups"] = conflicts.edgesFromGroups;
        out["degree_edges"] = edgeDegree;
        out["degree_neighbours"] = neighbourCount;
        return out;
    }

    void checkPressure(std::optional<int64_t> vgprBudget, std::optional<int64_t> sgprBudget) const {
        for (const std::optional<int64_t>& value : {vgprBudget, sgprBudget})
            if (value && (*value < 0 || *value > UINT32_MAX))
                fail("check_pressure", "a budget must be in [0, 2**32 - 1]");
        // A bound not given is the table's; daedalus resolves its budget before the analyses.
        VRegBudget budget;
        if (!vgprBudget || !sgprBudget)
            if (const auto error = resolveVRegBudget(table_, budget))
                fail("check_pressure", *error);
        if (vgprBudget) budget.vgpr = static_cast<uint32_t>(*vgprBudget);
        if (sgprBudget) budget.sgpr = static_cast<uint32_t>(*sgprBudget);
        VRegControlFlow flow;
        VRegLiveness liveness;
        VRegConflicts conflicts;
        analyzeConflicts("check_pressure", flow, liveness, conflicts);
        if (const auto failure = checkVRegPressure(table_, conflicts, budget))
            fail("check_pressure", "pressure_lower_bound_exceeds_budget: " + failure->text);
    }

    nb::dict placementProblem() const {
        VRegPlacementPlan plan;
        if (const auto error = planVRegPlacement(table_, plan)) fail("placement_problem", *error);
        if (plan.failure) failWith("placement_problem", *plan.failure);
        const VRegPlacementProblem& problem = plan.problem;
        nb::list constraints;
        for (const VRegConstraint& constraint : problem.constraints)
            constraints.append(constraintDict(constraint));
        nb::list edges;
        for (const VRegConflictEdge& edge : problem.conflicts)
            edges.append(nb::make_tuple(edge.left.vreg, edge.left.offset, edge.left.count,
                                        edge.right.vreg, edge.right.offset, edge.right.count));
        nb::list fixed;
        for (const VRegAssignment& assignment : problem.fixed)
            fixed.append(nb::make_tuple(assignment.vreg, assignment.start));
        nb::dict out;
        out["budget"] = nb::make_tuple(problem.budget.vgpr, problem.budget.sgpr);
        out["strategy"] = problem.strategy;
        out["constraints"] = constraints;
        out["edges"] = edges;
        out["pressure"] = nb::make_tuple(problem.vgprPressure, problem.sgprPressure);
        out["fixed"] = fixed;
        return out;
    }

    nb::dict placement() const {
        VRegPlacement placement;
        if (const auto error = placeVRegs(table_, placement)) {
            // A bug of the strategy, not of the table: not a ValueError, so that a caller that
            // takes a ValueError for a table that does not fit cannot take it for one.
            if (error->internal) throw std::runtime_error("VRegTable.placement: " + error->text);
            fail("placement", error->text);
        }
        if (placement.failure) failWith("placement", *placement.failure);
        nb::dict out = resultDict(placement.starts, placement.result);
        nb::list order;
        for (const VRegCandidateDomain& domain : placement.order)
            order.append(nb::make_tuple(domain.vreg, domain.domainStart, domain.domainEnd));
        out["order"] = order;
        return out;
    }

    nb::dict verifyPlacement(const nb::list& startList) const {
        std::vector<uint32_t> starts;
        for (nb::handle item : startList) {
            int64_t start = -1;
            if (!nb::try_cast<int64_t>(item, start, false) || start < 0 || start > UINT32_MAX)
                fail("verify_placement", "a start must be an int in [0, 2**32 - 1]");
            starts.push_back(static_cast<uint32_t>(start));
        }
        const VRegPlacementProblem problem = planned("verify_placement");
        VRegPlacementResult result;
        if (const auto violation = verifyVRegPlacement(table_, problem, starts, result))
            fail("verify_placement", "invalid result " + describeVRegContractViolation(*violation));
        return resultDict(starts, result);
    }

    nb::dict verifyStrategyFailure(const std::string& category,
                                   const std::optional<std::string>& kind, nb::handle vreg,
                                   const std::string& text, nb::handle blocker,
                                   nb::handle location) const {
        const char* method = "verify_strategy_failure";
        // The categories in declaration order; UnsupportedDefUse is the last.
        std::optional<VRegAllocationFailureCategory> parsed;
        const auto last = static_cast<uint8_t>(VRegAllocationFailureCategory::UnsupportedDefUse);
        for (uint8_t value = 0; value <= last; ++value) {
            const auto candidate = static_cast<VRegAllocationFailureCategory>(value);
            if (category == vregAllocationFailureCategoryName(candidate)) parsed = candidate;
        }
        if (!parsed) fail(method, "unknown category '" + category + "'");
        VRegAllocationFailure failure;
        failure.category = *parsed;
        if (kind && *kind != "v" && *kind != "s") fail(method, "'kind' must be 'v', 's' or None");
        if (kind) failure.type = *kind == "v" ? RegType::V : RegType::S;
        // Read without conversion, as verify_placement reads a start: daedalus rejects a
        // failed_vreg_id that is not exactly an int, so a bool, a str or a float is refused here
        // rather than taken for an index.
        const auto index = [method](nb::handle value) -> std::optional<uint32_t> {
            if (value.is_none()) return std::nullopt;
            int64_t parsed = -1;
            if (!nb::try_cast<int64_t>(value, parsed, false) || parsed < 0 || parsed > UINT32_MAX)
                fail(method, "an index must be an int in [0, 2**32 - 1]");
            return static_cast<uint32_t>(parsed);
        };
        failure.vreg = index(vreg);
        failure.blocker = index(blocker);
        if (!location.is_none()) {
            const char* shape = "'location' must be (position, block, index or None)";
            if (!nb::isinstance<nb::tuple>(location) || nb::len(location) != 3) fail(method, shape);
            std::vector<std::optional<uint32_t>> parts;
            for (nb::handle item : nb::borrow<nb::tuple>(location)) parts.push_back(index(item));
            if (!parts[0] || !parts[1]) fail(method, shape);
            failure.location = VRegFailureLocation{*parts[0], *parts[1], parts[2]};
        }
        failure.text = text;
        const VRegPlacementProblem problem = planned(method);
        if (const auto violation = verifyVRegStrategyFailure(table_, problem, failure))
            fail(method, "invalid result " + describeVRegContractViolation(*violation));
        nb::dict out;
        out["category"] = category;
        out["kind"] = kind ? nb::object(nb::str(kind->c_str())) : nb::object(nb::none());
        out["vreg"] = failure.vreg ? nb::object(nb::int_(*failure.vreg)) : nb::object(nb::none());
        out["text"] = text;
        return out;
    }

    void inFlight(int64_t id, int64_t offset, int64_t count, const nb::list& ranges) {
        VRegInFlight entry;
        entry.span = makeSpan("in_flight", id, offset, count);
        for (nb::handle item : ranges) {
            std::pair<int64_t, int64_t> range;
            try {
                range = nb::cast<std::pair<int64_t, int64_t>>(item);
            } catch (const std::bad_cast&) {
                fail("in_flight", "a range must be (first, last)");
            }
            if (range.first < 0 || range.second < range.first || range.second > UINT32_MAX)
                fail("in_flight", "a range must be (first, last) with 0 <= first <= last");
            entry.ranges.emplace_back(static_cast<uint32_t>(range.first),
                                      static_cast<uint32_t>(range.second));
        }
        table_.inFlight.push_back(std::move(entry));
    }

    int64_t point(int64_t block, int64_t instructions, const nb::list& uses,
                  const nb::list& operandSpans) {
        VRegPoint entry = makePoint("point", block, instructions);
        entry.analyzed = true;
        for (nb::handle item : uses) entry.uses.push_back(makeUse(item));
        for (nb::handle item : operandSpans) entry.operandSpans.push_back(makeUse(item));
        table_.points.push_back(std::move(entry));
        int64_t ordinal = -1;
        for (const VRegPoint& point : table_.points) ordinal += point.analyzed ? 1 : 0;
        return ordinal;
    }

    void unanalyzed(int64_t block, int64_t instructions) {
        table_.points.push_back(makePoint("unanalyzed", block, instructions));
    }

    void configure(int64_t vgprBudget, int64_t sgprBudget, const std::string& mode,
                   const std::string& strategy) {
        if (vgprBudget < 0 || sgprBudget < 0 || vgprBudget > 0xffff || sgprBudget > 0xffff)
            fail("configure", "a budget must be in [0, 65535]");
        if (mode != "auto" && mode != "manual")
            fail("configure", "'mode' must be 'auto' or 'manual'");
        table_.vgprBudget = static_cast<uint32_t>(vgprBudget);
        table_.sgprBudget = static_cast<uint32_t>(sgprBudget);
        table_.mode = mode;
        table_.strategy = strategy;
    }

    void attach(StinkyAsmModule& module) const {
        module.getFunction().setStructMetaData<VRegTable>(
            kVRegTableKey, std::make_shared<const VRegTable>(table_));
    }

    static std::optional<PyVRegTable> of(const StinkyAsmModule& module) {
        const auto* table = module.getFunction().getStructMetaData<VRegTable>(kVRegTableKey);
        if (table == nullptr) return std::nullopt;
        PyVRegTable out;
        out.table_ = *table;
        return out;
    }

    nb::dict toDict() const {
        nb::dict out;
        nb::list entries;
        for (const VRegEntry& entry : table_.entries) {
            nb::dict row = constraintDict(entry.constraint);
            row["kind"] = entry.type == RegType::V ? "v" : "s";
            row["base"] = entry.base;
            row["size"] = entry.size;
            row["name"] = entry.name;
            entries.append(row);
        }
        out["entries"] = entries;
        nb::list blocks;
        for (const VRegBlock& block : table_.blocks) {
            nb::list successors;
            for (uint32_t successor : block.successors) successors.append(successor);
            nb::dict row;
            row["label"] = block.label;
            row["successors"] = successors;
            blocks.append(row);
        }
        out["blocks"] = blocks;
        nb::list requirements;
        for (const VRegRequirement& requirement : table_.requirements) {
            nb::dict row = constraintDict(requirement.constraint);
            row["span"] = spanTuple(requirement.span);
            requirements.append(row);
        }
        out["requirements"] = requirements;
        nb::list inFlight;
        for (const VRegInFlight& entry : table_.inFlight) {
            nb::list ranges;
            for (const auto& range : entry.ranges)
                ranges.append(nb::make_tuple(range.first, range.second));
            nb::dict row;
            row["span"] = spanTuple(entry.span);
            row["ranges"] = ranges;
            inFlight.append(row);
        }
        out["in_flight"] = inFlight;
        nb::list points;
        for (const VRegPoint& point : table_.points) {
            nb::list uses;
            for (const VRegUse& use : point.uses) uses.append(useTuple(use));
            nb::list operandSpans;
            for (const VRegUse& use : point.operandSpans) operandSpans.append(useTuple(use));
            nb::dict row;
            row["analyzed"] = point.analyzed;
            row["block"] = point.block;
            row["instructions"] = point.instructions;
            row["uses"] = uses;
            row["operand_spans"] = operandSpans;
            points.append(row);
        }
        out["points"] = points;
        out["vgpr_budget"] = table_.vgprBudget;
        out["sgpr_budget"] = table_.sgprBudget;
        out["mode"] = table_.mode;
        out["strategy"] = table_.strategy;
        return out;
    }

   private:
    /// planVRegPlacement's problem; raises ValueError for `method` as placementProblem() does.
    VRegPlacementProblem planned(const char* method) const {
        VRegPlacementPlan plan;
        if (const auto error = planVRegPlacement(table_, plan)) fail(method, *error);
        if (plan.failure) failWith(method, *plan.failure);
        return std::move(plan.problem);
    }

    /// The analyses up to analyzeVRegConflicts; raises ValueError for `method` when one fails.
    void analyzeConflicts(const std::string& method, VRegControlFlow& flow, VRegLiveness& liveness,
                          VRegConflicts& conflicts) const {
        if (const auto error = buildVRegControlFlow(table_, flow)) fail(method, *error);
        if (const auto error = analyzeVRegLiveness(table_, flow, liveness))
            fail(method, error->text);
        if (const auto error = analyzeVRegConflicts(table_, flow, liveness, conflicts))
            fail(method, *error);
    }

    VRegSpan makeSpan(const char* method, int64_t id, int64_t offset, int64_t count) const {
        if (id < 0 || static_cast<size_t>(id) >= table_.entries.size())
            fail(method, "no virtual register " + std::to_string(id) + " was declared");
        const VRegEntry& entry = table_.entries[static_cast<size_t>(id)];
        const int64_t size = entry.size;
        // Compared without forming offset + count, which can overflow; the end in the message
        // wraps around instead.
        if (offset < 0 || count < 1 || offset > size || count > size - offset) {
            const auto end =
                static_cast<int64_t>(static_cast<uint64_t>(offset) + static_cast<uint64_t>(count));
            fail(method, "[" + std::to_string(offset) + ", " + std::to_string(end) +
                             ") is not a range of '" + entry.name + "' (" +
                             std::to_string(entry.size) + " registers)");
        }
        return VRegSpan{static_cast<uint32_t>(id), static_cast<uint32_t>(offset),
                        static_cast<uint32_t>(count)};
    }

    /// One (id, offset, count, access) item of point()'s lists.
    VRegUse makeUse(nb::handle item) const {
        std::tuple<int64_t, int64_t, int64_t, std::string> use;
        try {
            use = nb::cast<std::tuple<int64_t, int64_t, int64_t, std::string>>(item);
        } catch (const std::bad_cast&) {
            fail("point",
                 "an item of 'uses' or 'operand_spans' must be (id, offset, count, access)");
        }
        const std::string& access = std::get<3>(use);
        if (access != "r" && access != "w" && access != "rw")
            fail("point", "an access must be 'r', 'w' or 'rw'");
        VRegUse out;
        out.span = makeSpan("point", std::get<0>(use), std::get<1>(use), std::get<2>(use));
        out.reads = access != "w";
        out.writes = access != "r";
        return out;
    }

    static VRegPoint makePoint(const char* method, int64_t block, int64_t instructions) {
        if (block < 0 || block > UINT32_MAX) fail(method, "'block' is out of range");
        if (instructions < 0 || instructions > UINT32_MAX)
            fail(method, "'instructions' is out of range");
        VRegPoint point;
        point.block = static_cast<uint32_t>(block);
        point.instructions = static_cast<uint32_t>(instructions);
        return point;
    }

    VRegTable table_;
};

}  // namespace

// Called from python_bindings.cpp, which declares it, so it cannot have internal linkage.
// NOLINTNEXTLINE(misc-use-internal-linkage)
void checkVRegPlacement(const StinkyAsmModule& module) {
    const Function& function = module.getFunction();
    const VRegTable* table = unplacedVRegTable(function);
    VRegPlacement placement;
    // In the pipeline's order: the check of the other functions comes before the placement.
    std::optional<VRegPlacementRefusal> refusal = virtualOperandOutsideEntry(module);
    if (!refusal)
        refusal = table == nullptr ? unplacedVirtualOperand(function)
                                   : placeFunctionVRegs(function, *table, placement);
    if (!refusal) return;
    const std::string message =
        "runOptimizationPipeline: " + describeVRegPlacementRefusal(*refusal);
    nb::dict attributes;
    // Only placeFunctionVRegs reports an allocation failure, and it runs only with a table, so
    // testing `table` as well changes nothing; it makes explicit that nameOf below has one.
    if (table != nullptr && refusal->failure) {
        const VRegAllocationFailure& failure = *refusal->failure;
        const auto nameOf = [table](const std::optional<uint32_t>& vreg) {
            return vreg && *vreg < table->entries.size()
                       ? nb::object(nb::str(table->entries[*vreg].name.c_str()))
                       : nb::object(nb::none());
        };
        attributes["category"] = vregAllocationFailureCategoryName(failure.category);
        attributes["kind"] = failure.type
                                 ? nb::object(nb::str(*failure.type == RegType::V ? "v" : "s"))
                                 : nb::object(nb::none());
        attributes["vreg"] = noneOr(failure.vreg);
        attributes["vreg_name"] = nameOf(failure.vreg);
        attributes["blocker"] = noneOr(failure.blocker);
        attributes["blocker_name"] = nameOf(failure.blocker);
        attributes["location"] =
            failure.location
                ? nb::object(nb::make_tuple(failure.location->position, failure.location->block,
                                            noneOr(failure.location->index)))
                : nb::object(nb::none());
        attributes["text"] = failure.text;
        raiseWith(gAllocationError, message, attributes);
    }
    attributes["text"] = refusal->error->text;
    raiseWith(refusal->error->internal ? gInternalError : gTableError, message, attributes);
}

// Called from python_bindings.cpp, which declares it, so it cannot have internal linkage.
// NOLINTNEXTLINE(misc-use-internal-linkage)
nb::object vregPlacementOf(const StinkyAsmModule& module) {
    const auto* record =
        module.getFunction().getStructMetaData<VRegPlacementRecord>(kVRegPlacementKey);
    if (record == nullptr) return nb::none();
    return resultDict(record->starts, record->result);
}

// Called from python_bindings.cpp, which declares it, so it cannot have internal linkage.
// NOLINTNEXTLINE(misc-use-internal-linkage)
void init_vreg_table(nb::module_& m) {
    // A refusal of the table or its settings is a ValueError, as the methods' other errors are; a
    // strategy that breaks its contract is StinkyTofu's bug, not the table's, so not a ValueError.
    gAllocationError = PyErr_NewExceptionWithDoc(
        "stinkytofu.VRegAllocationError",
        "No placement of a module's virtual registers exists, or the placement strategy found "
        "none. Attributes: category (daedalus' AllocationFailureCategory name), kind ('v', 's' "
        "or None), vreg and vreg_name, blocker and blocker_name (ids of the VRegTable and their "
        "names, or None), location ((position, block, index in block or None) or None), text.",
        PyExc_ValueError, nullptr);
    gTableError = PyErr_NewExceptionWithDoc(
        "stinkytofu.VRegTableError",
        "A module's VRegTable or its settings are wrong, or its instructions do not agree with "
        "it or name virtual registers without a VRegTable to place: also a virtual register in a "
        "callable function, as the table describes the entry function only, and a physical 'v' "
        "or 's' register that overlaps the registers placed for a virtual register without a "
        "fixed start and does not lie wholly in those of one with a fixed start. Attribute: text.",
        PyExc_ValueError, nullptr);
    gInternalError = PyErr_NewExceptionWithDoc(
        "stinkytofu.VRegInternalError",
        "The placement strategy returned a result its contract rejects: a bug in StinkyTofu. "
        "Attribute: text.",
        PyExc_RuntimeError, nullptr);
    if (gAllocationError == nullptr || gTableError == nullptr || gInternalError == nullptr)
        throw nb::python_error();
    m.attr("VRegAllocationError") = nb::handle(gAllocationError);
    m.attr("VRegTableError") = nb::handle(gTableError);
    m.attr("VRegInternalError") = nb::handle(gInternalError);

    nb::class_<PyVRegTable>(
        m, "VRegTable",
        R"doc(The virtual registers of a module whose producer leaves register placement to StinkyTofu.

The producer declares each virtual register (declare), uses reg() operands in the instructions
it builds, states what a placement has to respect (block, require, in_flight, point /
unanalyzed, configure) and attaches the table to the module before runOptimizationPipeline(). The pipeline
places the virtual registers and replaces every virtual operand of the entry function by a physical register
before any other pass runs; StinkyAsmModule.getVRegPlacement() reads the placement back afterwards. The table
describes the entry function only: a virtual operand in a callable function is refused. A physical 'v' or
's' register the entry function names directly has to be declared as a virtual register with fixed_start where
a virtual register without one could be placed on it; one that overlaps the registers placed for a virtual
register without a fixed start is refused, unless it lies wholly in the registers of one with a fixed start.
When the table cannot be placed, or is refused, StinkyAsmModule.runOptimizationPipeline() raises
VRegAllocationError, VRegTableError or VRegInternalError before any pass runs and leaves the module
unchanged. Other callers of the pipeline, C++ code and bindings outside this module, stop the process
instead.

A virtual register is `size` consecutive 'v' or 's' registers that are placed together. Methods
take it by the id declare() returned, and a part of it as (id, offset, count).

Every method raises ValueError for an argument outside its range and changes nothing then.
)doc")
        .def(nb::init<>())
        .def("declare", &PyVRegTable::declare, nb::arg("kind"), nb::arg("size"), nb::arg("name"),
             nb::kw_only(), nb::arg("fixed_start") = nb::none(), nb::arg("preloaded") = false,
             nb::arg("alignment") = 1, nb::arg("residue") = 0,
             nb::arg("end_exclusive") = nb::none(), nb::arg("single_segment") = false,
             nb::arg("nonspillable") = true,
             R"doc(Declare a virtual register and return its id.

Args:
    fixed_start: the first physical register, when the producer fixes it.
    preloaded: it holds a value when the function is entered.
    alignment, residue: start % alignment == residue.
    end_exclusive: start + size <= end_exclusive.
    single_segment: it may not cross a boundary of the target's VGPR address segments.
)doc")
        .def(
            "reg", &PyVRegTable::reg, nb::arg("id"), nb::arg("offset") = 0, nb::arg("count") = 1,
            "The Register operand for registers [offset, offset + count) of virtual register `id`.")
        .def("require", &PyVRegTable::require, nb::arg("id"), nb::arg("offset"), nb::arg("count"),
             nb::kw_only(), nb::arg("fixed_start") = nb::none(), nb::arg("preloaded") = false,
             nb::arg("alignment") = 1, nb::arg("residue") = 0,
             nb::arg("end_exclusive") = nb::none(), nb::arg("single_segment") = false,
             nb::arg("nonspillable") = true,
             "Add a constraint derived for a part of a virtual register, as declare() states one.")
        .def(
            "block", &PyVRegTable::block, nb::arg("label"), nb::arg("successors"),
            R"doc(State the next block of the producer's control flow and return its index: the label it
starts with in the module, and the indices of the blocks control may enter next. Block 0 is the
entry and may start without its label. runOptimizationPipeline() raises VRegTableError when a
block starts without its label or the label stands anywhere else. point() and unanalyzed() name a
block by this index.
)doc")
        .def(
            "control_flow", &PyVRegTable::controlFlow,
            R"doc(The blocks and analyzed instructions a register allocator derives from the table, for tests
and comparison with the producer: {"blocks": [{"successors", "reachable", "first", "count"}],
"instructions": [(block, index in block, index of the point)]}; a block's instructions are
instructions [first, first + count), and an instruction's position in the list is its ordinal.

Raises ValueError when the table lists no blocks, a point or successor names a block that does
not exist, the points are not in block order, or an analyzed point covers no instruction.
)doc")
        .def(
            "liveness", &PyVRegTable::liveness,
            R"doc(Which registers hold values, as a register allocator derives it from the table, for tests and
comparison with the producer: {"blocks": [{"live_in", "live_out", "defined_in", "defined_out"}],
"instructions": [{"ordinal", "live_before", "live_after", "live_during", "in_flight",
"defined_before", "defined_after"}], "coexistence": [(block, index in block, ordinal, id, offset,
count, id, offset, count)]}.

A register set is a list of (id, lo, hi), registers [lo, hi) of virtual register `id`, ordered by
id and lo, with touching ranges merged. A register is live where some path from there reads it
before writing it, and defined where every path from block 0 has written it or it is preloaded.
"blocks" has one row per block; the sets of a block control cannot reach are empty.
"instructions" lists the analyzed instructions of reachable blocks only, by ordinal; in_flight
holds the in_flight() parts whose ranges contain the ordinal, and live_during is live_before,
live_after, the operand_spans and in_flight together. "coexistence" pairs two distinct operand
spans of one instruction that belong to different virtual registers, the lesser
(id, offset, count) first, sorted.

Raises ValueError when control_flow() would, or when an analyzed instruction of a reachable
block reads a register that is not defined on every path from block 0 to it.
)doc")
        .def(
            "constraints", &PyVRegTable::constraints,
            R"doc(The constraint on the start of each virtual register that a placement has to satisfy, as a
register allocator derives it from the table, for tests and comparison with the producer:
{"authored_and_width": [constraint], "merged": [constraint]}, one per virtual register in id
order, each a dict with the constraint keys of to_dict()'s entries.

"authored_and_width" combines the declared constraint with the alignment the width of each of
the virtual register's operand_spans of every point() requires, unreachable blocks included: 2
or more registers at offset k require (start + k) % 2 == 0, 3 or more registers of an 's' virtual
register (start + k) % 4 == 0 instead. "merged" combines that with every require() constraint, in
require() order; such a constraint holds for the start of the whole virtual register whatever the
part it names. Combining keeps the fixed start, intersects the congruences, keeps the smaller
end_exclusive and keeps preloaded, single_segment and nonspillable when either side has them.
The control flow is not used.

Raises ValueError, naming the virtual register, at the first operand or require() constraint
(operands in point order first) that contradicts the constraint combined so far: a different
fixed start, a congruence no start satisfies together with it, a fixed start the combined
congruence rejects or that is not below end_exclusive, or a combined alignment above 2**32 - 1.
Otherwise raises ValueError for the first virtual register whose fixed start does not satisfy
its merged congruence or whose registers from it reach beyond end_exclusive.
)doc")
        .def(
            "conflicts", &PyVRegTable::conflicts,
            R"doc(Which parts of virtual registers may not share registers, as a register allocator derives it
from the table, for tests and comparison with the producer: {"groups": [{"source", "position",
"block", "index", "registers", "widths"}], "pressure": {"v": peak, "s": peak}, "edges": [(id,
offset, count, id, offset, count)], "edges_from_groups", "degree_edges", "degree_neighbours"}.

A group is a register set of liveness() (same form) whose registers hold values at one time:
the live_during set of each instruction of "instructions" (source "instruction live_during",
position = its ordinal, block and index in block), then for each block its live_in and its
live_out set (sources "block live_in" and "block live_out", index None, position = the number of
analyzed instructions of all blocks + 2 * block + 0 or 1). "widths" = (registers of 'v', of 's').
A peak is {"width", "group", "active_spans"}: the most registers of the kind that a group
holds, the index of the first group that holds that many (None when no group holds any), and
that group's ranges of the kind as (id, offset, count). An edge pairs two (id, offset, count)
parts of different virtual registers of one kind, the lesser first, that are both ranges of one
group or both operand_spans (as written) of one instruction ("coexistence" of liveness());
"edges" lists each once, sorted, and "edges_from_groups" is the number the groups alone give.
"degree_edges" and "degree_neighbours" give, per virtual register in id order, the number of
edges and of other virtual registers it shares an edge with.

Raises ValueError when liveness() would.
)doc")
        .def(
            "check_pressure", &PyVRegTable::checkPressure, nb::kw_only(),
            nb::arg("vgpr_budget") = nb::none(), nb::arg("sgpr_budget") = nb::none(),
            R"doc(Check the pressure peaks of conflicts() against exclusive bounds on the 'v' and 's' registers,
'v' first, as a register allocator does, for tests and comparison with the producer. A bound
that is None is the one configure() set; a table that set neither has the gfx1250 limits, 1024
and 106, in 'manual' mode. Raises ValueError "VRegTable.check_pressure:
pressure_lower_bound_exceeds_budget: ..." naming the kind, the peak, the bound, the first group
with the peak (position, block, label, index in block, source) and its ranges of the kind, when
a peak is above its bound. Raises ValueError before that when a bound is needed from the table
and the table sets neither in 'auto' mode, sets only one, or sets one above the gfx1250 limit;
and when conflicts() would raise.
)doc")
        .def(
            "placement_problem", &PyVRegTable::placementProblem,
            R"doc(What a register allocator hands its placement strategy, as it derives it from the table, for
tests and comparison with the producer: {"budget": (vgpr, sgpr), "strategy", "constraints":
[constraint] (those of constraints()["merged"]), "edges" (those of conflicts()), "pressure":
(vgpr, sgpr) (the peak widths of conflicts()), "fixed": [(id, start)]}, where "fixed" places
every virtual register whose merged constraint has a fixed start, in id order.

The checks run in daedalus' order (plan_allocation up to its strategy): the settings (mode,
budget as check_pressure() resolves it, strategy name), then in 'manual' mode a fixed start
declared for every virtual register, then the analyses (every virtual register named by some
operand span, control_flow(), liveness(), constraints(), conflicts()), then each virtual
register with a fixed start in id order (within the budget, within one 256-register VGPR
segment if single_segment, not overlapping an earlier one where an edge forbids it), then each
other one, widest first, has a start its congruence, bounds and segment rule allow, and last the
pressure. Raises ValueError "VRegTable.placement_problem: allocation failure CATEGORY (kind=K,
vreg=ID, blocker=ID, location=POSITION/BLOCK/INDEX): TEXT" at the first check that fails, with
daedalus' category name and "-" for a field daedalus leaves unset (the location's INDEX is "-" at a
block boundary); and ValueError "VRegTable.placement_problem: TEXT" without a category for
invalid settings, a 'manual' table without a fixed start for some virtual register, and a table
whose control flow or conflicts cannot be built.
)doc")
        .def(
            "placement", &PyVRegTable::placement,
            R"doc(Where a register allocator places every virtual register, for tests and comparison with the
producer: {"starts": [start] (one per virtual register, in id order), "order": [(id,
domain_start, domain_end)], and verify_placement()'s other keys}, where "order" lists the
virtual registers without a fixed start in the order the strategy places them, each with the
starts it tries, [domain_start, domain_end - size].

placement_problem()'s checks run first and raise as there. Only the strategy
"fmha-automatic-candidate" is built in. daedalus' two strategies, "widest-first-first-fit" (which an
empty name selects, as daedalus' default) and "constraint-degree-first-first-fit", keep every fixed
start and place the other virtual registers; when every virtual register has a fixed start (merged
as in constraints()), each of them, and an empty name, gives the fixed starts, checked as a
strategy's result, with an empty "order". Otherwise ValueError "VRegTable.placement: TEXT" names
the strategy that is not built in. When the
strategy finds no start for a virtual register, raises ValueError "VRegTable.placement:
allocation failure allocator_strategy_failed (kind=K, vreg=ID, blocker=-, location=-): TEXT" in
placement_problem()'s format. The strategy's result is checked as verify_placement() and
verify_strategy_failure() check one (and a failure must come without starts); a result the check
rejects is a bug in the strategy, not in the table, and raises RuntimeError, not ValueError:
"VRegTable.placement: internal error: placement strategy 'NAME' returned an invalid result: RULE
(vregs=IDS): TEXT".
)doc")
        .def(
            "verify_placement", &PyVRegTable::verifyPlacement, nb::arg("starts"),
            R"doc(Check a placement given by the caller, start[id] for each virtual register, as a register
allocator checks a placement strategy's result before using it (daedalus'
verify_placement_proposal, for a proposal in id order), for tests and comparison with the
producer. Returns {"starts", "high_water": (vgpr, sgpr), "vgpr_resource_count", "pressure":
(vgpr, sgpr), "budget": (vgpr, sgpr)}: one past the highest register of each kind the placement
uses (0 for a kind without virtual registers), the VGPR high water rounded up to a multiple of
16, and the pressure peaks and budget of placement_problem().

First, a start that is not an int in [0, 2**32 - 1] (a bool or a str is not read as one)
raises ValueError. Then placement_problem()'s checks run and raise as there, in this method's
name. Then the first rule the placement breaks raises ValueError "VRegTable.verify_placement:
invalid result RULE (vregs=IDS): TEXT", where IDS are the ids daedalus' message names,
comma-separated ("-" for none), and TEXT is daedalus' message. In order: for each start in id order, unknown_vreg (an id
beyond the last), fixed_start, congruence, end_exclusive, architecture_limit (1024 'v', 106 's'),
budget, segment (a 'v' virtual register with single_segment across a multiple of 256); then
missing_vreg (all ids without a start); then conflict, for each edge of conflicts() in order;
then pressure_above_high_water.
)doc")
        .def(
            "verify_strategy_failure", &PyVRegTable::verifyStrategyFailure, nb::arg("category"),
            nb::arg("kind").none(), nb::arg("vreg").none(), nb::arg("text"), nb::kw_only(),
            nb::arg("blocker").none() = nb::none(), nb::arg("location").none() = nb::none(),
            R"doc(Check a failure given by the caller as a register allocator checks a failure a placement
strategy reports (daedalus' verify_strategy_failure), for tests and comparison with the producer.
`category` is a category name of placement_problem()'s failures, `kind` 'v', 's' or None, `vreg`
an id or None, `location` (position, block, index or None). Returns {"category", "kind", "vreg",
"text"} for a failure daedalus would accept.

First, an unknown category, a kind other than 'v', 's' or None, a `vreg` or `blocker` that is
neither None nor an int in [0, 2**32 - 1] (a bool or a str is not read as one), and a `location`
that is not a tuple of two such ints and one such int or None raise ValueError. Then
placement_problem()'s checks run and raise as there, in this method's name. Then the first rule
the failure breaks raises ValueError "VRegTable.verify_strategy_failure: invalid result RULE
(vregs=IDS): TEXT" as verify_placement() does. In order: failure_category (only
allocator_strategy_failed and alignment_or_frame_fragmentation), failure_text (empty),
failure_kind (None), failure_vreg (None), failure_unknown_vreg, failure_identity (`kind` is not
the virtual register's), failure_fixed_vreg (it has a fixed start), failure_fields (a blocker or a
location is given; not a rule of daedalus, whose failures name a blocker by an assignment and
have no location), failure_fragmentation (alignment_or_frame_fragmentation, which needs a fixed
blocker).
)doc")
        .def(
            "in_flight", &PyVRegTable::inFlight, nb::arg("id"), nb::arg("offset"), nb::arg("count"),
            nb::arg("ranges"),
            R"doc(A load destination the hardware writes after the load issues: the part keeps its registers
while each analyzed instruction with an ordinal in one of `ranges` ((first, last), inclusive)
executes.
)doc")
        .def(
            "point", &PyVRegTable::point, nb::arg("block"), nb::arg("instructions"),
            nb::arg("uses"), nb::arg("operand_spans"),
            R"doc(State that the next `instructions` instructions built are one analyzed instruction of the
producer's block `block`, and return its ordinal.

Args:
    uses: [(id, offset, count, 'r' | 'w' | 'rw')], the register parts it reads and writes.
    operand_spans: [(id, offset, count, 'r' | 'w' | 'rw')], its register operands as written,
        in operand order, each with the access the instruction has to that operand. Each virtual
        operand of the instructions has to start in one of them; the pipeline refuses the table
        otherwise.
)doc")
        .def("unanalyzed", &PyVRegTable::unanalyzed, nb::arg("block"), nb::arg("instructions"),
             "State that the next `instructions` instructions built have no register effects.")
        .def(
            "configure", &PyVRegTable::configure, nb::kw_only(), nb::arg("vgpr_budget") = 0,
            nb::arg("sgpr_budget") = 0, nb::arg("mode") = "auto", nb::arg("strategy") = "",
            R"doc(Set the exclusive register bounds of a placement (0: none), the mode ('auto': place the
virtual registers without a fixed start; 'manual': every one has a fixed start) and the name of
the placement strategy.
)doc")
        .def("attach", &PyVRegTable::attach, nb::arg("module"),
             "Attach a copy of the table to the module's entry function, replacing an earlier one.")
        .def_static("of", &PyVRegTable::of, nb::arg("module"),
                    "A copy of the table attached to the module's entry function, or None.")
        .def("to_dict", &PyVRegTable::toDict,
             "The table as plain Python values: entries, blocks, requirements, in_flight, points, "
             "settings.");
}
