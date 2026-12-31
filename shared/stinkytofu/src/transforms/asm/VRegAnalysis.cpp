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

#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace stinkytofu {

namespace {

/// Appends `interval` to canonical `intervals`, merging it with the last interval when both
/// belong to one entry and overlap or touch. `interval` must not order before the last one by
/// (vreg, lo).
void appendInterval(std::vector<VRegInterval>& intervals, const VRegInterval& interval) {
    if (interval.lo >= interval.hi) return;
    if (!intervals.empty()) {
        VRegInterval& last = intervals.back();
        if (last.vreg == interval.vreg && interval.lo <= last.hi) {
            last.hi = std::max(last.hi, interval.hi);
            return;
        }
    }
    intervals.push_back(interval);
}

bool ordersBefore(const VRegInterval& a, const VRegInterval& b) {
    return std::tie(a.vreg, a.lo) < std::tie(b.vreg, b.lo);
}

bool ordersBefore(const VRegSpan& a, const VRegSpan& b) {
    return std::tie(a.vreg, a.offset, a.count) < std::tie(b.vreg, b.offset, b.count);
}

}  // namespace

VRegRangeSet::VRegRangeSet(const std::vector<VRegSpan>& spans) {
    std::vector<VRegInterval> sorted;
    sorted.reserve(spans.size());
    for (const VRegSpan& span : spans)
        sorted.push_back(VRegInterval{span.vreg, span.offset, span.offset + span.count});
    std::sort(sorted.begin(), sorted.end(),
              [](const VRegInterval& a, const VRegInterval& b) { return ordersBefore(a, b); });
    for (const VRegInterval& interval : sorted) appendInterval(intervals_, interval);
}

VRegRangeSet VRegRangeSet::unite(const VRegRangeSet& other) const {
    VRegRangeSet result;
    result.intervals_.reserve(intervals_.size() + other.intervals_.size());
    auto a = intervals_.begin();
    auto b = other.intervals_.begin();
    while (a != intervals_.end() || b != other.intervals_.end()) {
        if (b == other.intervals_.end() || (a != intervals_.end() && ordersBefore(*a, *b)))
            appendInterval(result.intervals_, *a++);
        else
            appendInterval(result.intervals_, *b++);
    }
    return result;
}

VRegRangeSet VRegRangeSet::intersect(const VRegRangeSet& other) const {
    VRegRangeSet result;
    auto a = intervals_.begin();
    auto b = other.intervals_.begin();
    while (a != intervals_.end() && b != other.intervals_.end()) {
        if (a->vreg != b->vreg) {
            if (a->vreg < b->vreg)
                ++a;
            else
                ++b;
            continue;
        }
        appendInterval(result.intervals_,
                       VRegInterval{a->vreg, std::max(a->lo, b->lo), std::min(a->hi, b->hi)});
        // The interval that ends first cannot meet a later interval of the other set.
        if (a->hi < b->hi)
            ++a;
        else
            ++b;
    }
    return result;
}

VRegRangeSet VRegRangeSet::subtract(const VRegRangeSet& other) const {
    VRegRangeSet result;
    auto cuts = other.intervals_.begin();
    for (const VRegInterval& interval : intervals_) {
        // Skip the cuts that end before this interval; they end before every later one too.
        while (cuts != other.intervals_.end() &&
               (cuts->vreg < interval.vreg ||
                (cuts->vreg == interval.vreg && cuts->hi <= interval.lo)))
            ++cuts;
        uint32_t lo = interval.lo;
        for (auto cut = cuts;
             cut != other.intervals_.end() && cut->vreg == interval.vreg && cut->lo < interval.hi;
             ++cut) {
            appendInterval(result.intervals_, VRegInterval{interval.vreg, lo, cut->lo});
            lo = std::max(lo, cut->hi);
        }
        appendInterval(result.intervals_, VRegInterval{interval.vreg, lo, interval.hi});
    }
    return result;
}

uint64_t VRegRangeSet::width() const {
    uint64_t width = 0;
    for (const VRegInterval& interval : intervals_) width += interval.hi - interval.lo;
    return width;
}

std::optional<std::string> buildVRegControlFlow(const VRegTable& table, VRegControlFlow& out) {
    out = VRegControlFlow{};
    if (table.blocks.empty()) return "the VRegTable lists no blocks";
    const size_t blockCount = table.blocks.size();
    out.blocks.resize(blockCount);
    for (size_t b = 0; b < blockCount; ++b) {
        for (uint32_t successor : table.blocks[b].successors)
            if (successor >= blockCount)
                return "block " + std::to_string(b) + " has the successor " +
                       std::to_string(successor) + ", which is not a block";
        out.blocks[b].successors = table.blocks[b].successors;
    }
    uint32_t current = 0;
    for (size_t p = 0; p < table.points.size(); ++p) {
        const VRegPoint& point = table.points[p];
        if (point.block >= blockCount)
            return "point " + std::to_string(p) + " is in block " + std::to_string(point.block) +
                   ", which is not a block";
        if (point.block < current)
            return "point " + std::to_string(p) + " of block " + std::to_string(point.block) +
                   " follows a point of block " + std::to_string(current);
        current = point.block;
        if (!point.analyzed) continue;
        if (point.instructions == 0)
            return "point " + std::to_string(p) + " is analyzed but covers no instruction";
        VRegBlockFlow& block = out.blocks[point.block];
        if (block.count == 0) block.first = static_cast<uint32_t>(out.instructions.size());
        out.instructions.push_back(
            VRegInstruction{point.block, block.count, static_cast<uint32_t>(p)});
        ++block.count;
    }
    // Blocks without an analyzed instruction start where the next block with one starts.
    uint32_t next = static_cast<uint32_t>(out.instructions.size());
    for (size_t b = blockCount; b-- > 0;) {
        if (out.blocks[b].count == 0) out.blocks[b].first = next;
        next = out.blocks[b].first;
    }
    std::vector<uint32_t> work{0};
    out.blocks[0].reachable = true;
    while (!work.empty()) {
        const uint32_t b = work.back();
        work.pop_back();
        for (uint32_t successor : out.blocks[b].successors) {
            if (out.blocks[successor].reachable) continue;
            out.blocks[successor].reachable = true;
            work.push_back(successor);
        }
    }
    return std::nullopt;
}

namespace {

/// The VRegTable's points that cover the instructions of a function (labels are not counted), in
/// the order of the instructions.
class PointCursor {
   public:
    explicit PointCursor(const VRegTable& table)
        : points_(table.points), left_(points_.empty() ? 0 : points_[0].instructions) {}

    /// Moves to the point that covers the next instruction; false when the points cover no more.
    bool next() {
        skipCovered();
        if (point_ >= points_.size()) return false;
        --left_;
        return true;
    }

    /// The points cover no instruction after those next() moved over.
    bool atEnd() {
        skipCovered();
        return point_ >= points_.size();
    }

    /// Index of the point next() moved to.
    size_t point() const {
        return point_;
    }

   private:
    void skipCovered() {
        while (point_ < points_.size() && left_ == 0) {
            ++point_;
            if (point_ < points_.size()) left_ = points_[point_].instructions;
        }
    }

    const std::vector<VRegPoint>& points_;
    size_t point_ = 0;
    uint32_t left_;
};

}  // namespace

std::optional<std::string> firstVRegControlFlowMismatch(const Function& function,
                                                        const VRegTable& table) {
    std::unordered_map<std::string, uint32_t> blockOfLabel;
    for (size_t b = 0; b < table.blocks.size(); ++b)
        if (!blockOfLabel.emplace(table.blocks[b].label, static_cast<uint32_t>(b)).second)
            return "two blocks have the label '" + table.blocks[b].label + "'";
    // A block whose points cover no instruction has no first instruction: its label may stand
    // only between the instructions of the blocks before and after it.
    std::vector<bool> covers(table.blocks.size(), false);
    for (const VRegPoint& point : table.points)
        if (point.block < covers.size() && point.instructions > 0) covers[point.block] = true;
    std::vector<uint32_t> labelled;  // blocks whose labels stand since the last instruction
    int64_t previous = -1;           // block of the last instruction
    size_t instruction = 0;
    // Checks the labels in `labelled`, which stand before instruction `instruction` of block
    // `block`, or after the last instruction when `block` is the number of blocks.
    const auto labelMismatch = [&](uint32_t block) -> std::optional<std::string> {
        const bool starts = block != previous;
        bool hasLabel = false;
        for (uint32_t b : labelled) {
            hasLabel |= b == block;
            if (b == block ? starts : (!covers[b] && b > previous && b < block)) continue;
            return "the label '" + table.blocks[b].label + "' of block " + std::to_string(b) +
                   " stands " + (b == block ? "inside the block, " : "") +
                   (block < table.blocks.size()
                        ? "before instruction " + std::to_string(instruction) +
                              ", which is in block " + std::to_string(block)
                        : "after the last instruction");
        }
        labelled.clear();
        // Block 0 starts with the function, with or without its label.
        if (block < table.blocks.size() && starts && !hasLabel && (block > 0 || instruction > 0))
            return "block " + std::to_string(block) + " starts at instruction " +
                   std::to_string(instruction) + " without its label '" +
                   table.blocks[block].label + "'";
        return std::nullopt;
    };
    PointCursor cursor(table);
    for (const BasicBlock& bb : function) {
        for (const IRBase& node : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr) continue;
            if (isLabel(*inst)) {
                // Labels that are not the label of a block are not checked.
                const auto* data = inst->getModifier<LabelData>();
                const auto found =
                    data == nullptr ? blockOfLabel.end() : blockOfLabel.find(data->label);
                if (found != blockOfLabel.end()) labelled.push_back(found->second);
                continue;
            }
            if (!cursor.next())
                return "the function has more instructions than the VRegTable's points cover";
            const uint32_t block = table.points[cursor.point()].block;
            if (block >= table.blocks.size())
                return "an instruction is in block " + std::to_string(block) +
                       ", which is not a block";
            if (auto mismatch = labelMismatch(block)) return mismatch;
            previous = block;
            ++instruction;
            for (const std::string& target : getBranchTargets(*inst)) {
                const auto found = blockOfLabel.find(target);
                if (found == blockOfLabel.end())
                    return "a branch of block " + std::to_string(block) + " goes to '" + target +
                           "', which is not the label of a block";
                bool listed = false;
                for (uint32_t successor : table.blocks[block].successors)
                    listed |= successor == found->second;
                if (!listed)
                    return "a branch of block " + std::to_string(block) + " goes to '" + target +
                           "' (block " + std::to_string(found->second) +
                           "), which the VRegTable does not list as a successor";
            }
        }
    }
    if (!cursor.atEnd())
        return "the VRegTable's points cover more instructions than the function has";
    return labelMismatch(static_cast<uint32_t>(table.blocks.size()));
}

std::optional<std::string> firstVRegOperandMismatch(const Function& function,
                                                    const VRegTable& table) {
    PointCursor cursor(table);
    size_t instruction = 0;
    for (const BasicBlock& bb : function) {
        for (const IRBase& node : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isLabel(*inst)) continue;
            if (!cursor.next())
                return "the function has more instructions than the VRegTable's points cover";
            const size_t point = cursor.point();
            const VRegPoint& covering = table.points[point];
            const std::vector<StinkyRegister>& dests = inst->getDestRegs();
            const std::vector<StinkyRegister>& srcs = inst->getSrcRegs();
            for (size_t i = 0; i < dests.size() + srcs.size(); ++i) {
                const StinkyRegister& reg = i < dests.size() ? dests[i] : srcs[i - dests.size()];
                if (!reg.isVirtualReg()) continue;
                const uint32_t unit = reg.reg.idx & ~StinkyRegister::kVirtualBit;
                const std::string operand =
                    "virtual operand " + std::to_string(unit) + " (" + std::to_string(reg.reg.num) +
                    " registers) of instruction " + std::to_string(instruction);
                const VRegEntry* entry = table.find(reg.reg.type, unit, reg.reg.num);
                if (entry == nullptr)
                    return operand + " is not a range of one declared virtual register";
                if (!covering.analyzed)
                    return operand + " is in point " + std::to_string(point) +
                           ", which is not analyzed";
                const auto vreg = static_cast<uint32_t>(entry - table.entries.data());
                const uint32_t first = unit - entry->base;
                const bool named =
                    std::any_of(covering.operandSpans.begin(), covering.operandSpans.end(),
                                [&](const VRegUse& use) {
                                    return use.span.vreg == vreg && first >= use.span.offset &&
                                           first - use.span.offset < use.span.count;
                                });
                if (!named)
                    return operand + " starts at register " + std::to_string(first) + " of '" +
                           entry->name + "', which no operand span of point " +
                           std::to_string(point) + " contains";
            }
            ++instruction;
        }
    }
    if (!cursor.atEnd())
        return "the VRegTable's points cover more instructions than the function has";
    return std::nullopt;
}

namespace {

/// The registers of the uses for which `selected` holds.
template <typename Selected>
VRegRangeSet registersOf(const std::vector<VRegUse>& uses, Selected selected) {
    std::vector<VRegSpan> spans;
    for (const VRegUse& use : uses)
        if (selected(use)) spans.push_back(use.span);
    return VRegRangeSet(spans);
}

bool insideItsEntry(const VRegTable& table, const VRegSpan& span) {
    return span.vreg < table.entries.size() && span.count > 0 &&
           uint64_t{span.offset} + span.count <= table.entries[span.vreg].size;
}

std::string describeSpan(const VRegSpan& span) {
    return "(" + std::to_string(span.vreg) + ", " + std::to_string(span.offset) + ", " +
           std::to_string(span.count) + ")";
}

std::optional<std::string> firstSpanOutsideItsEntry(const VRegTable& table) {
    for (size_t p = 0; p < table.points.size(); ++p)
        for (const std::vector<VRegUse>* uses :
             {&table.points[p].uses, &table.points[p].operandSpans})
            for (const VRegUse& use : *uses)
                if (!insideItsEntry(table, use.span))
                    return "the span " + describeSpan(use.span) + " of point " + std::to_string(p) +
                           " is not inside a virtual register";
    for (size_t i = 0; i < table.inFlight.size(); ++i)
        if (!insideItsEntry(table, table.inFlight[i].span))
            return "the span " + describeSpan(table.inFlight[i].span) + " of in-flight entry " +
                   std::to_string(i) + " is not inside a virtual register";
    return std::nullopt;
}

/// `registers` as "name[lo,hi), ..." with the names of the table's entries.
std::string describeRegisters(const VRegTable& table, const VRegRangeSet& registers) {
    std::string text;
    for (const VRegInterval& interval : registers) {
        if (!text.empty()) text += ", ";
        text += table.entries[interval.vreg].name + "[" + std::to_string(interval.lo) + "," +
                std::to_string(interval.hi) + ")";
    }
    return text;
}

/// Appends a VRegCoexistence for every pair of distinct operand spans of different entries.
void appendCoexistence(const std::vector<VRegUse>& operands, const VRegInstruction& instruction,
                       uint32_t ordinal, std::vector<VRegCoexistence>& out) {
    std::vector<VRegSpan> distinct;
    for (const VRegUse& operand : operands)
        if (std::find(distinct.begin(), distinct.end(), operand.span) == distinct.end())
            distinct.push_back(operand.span);
    for (size_t i = 0; i < distinct.size(); ++i)
        for (size_t j = i + 1; j < distinct.size(); ++j) {
            if (distinct[i].vreg == distinct[j].vreg) continue;
            const bool inOrder = ordersBefore(distinct[i], distinct[j]);
            out.push_back(VRegCoexistence{instruction.block, instruction.index, ordinal,
                                          inOrder ? distinct[i] : distinct[j],
                                          inOrder ? distinct[j] : distinct[i]});
        }
}

}  // namespace

std::optional<VRegLivenessError> analyzeVRegLiveness(const VRegTable& table,
                                                     const VRegControlFlow& flow,
                                                     VRegLiveness& out) {
    out = VRegLiveness{};
    if (auto error = firstSpanOutsideItsEntry(table))
        return VRegLivenessError{std::move(*error), std::nullopt};
    const size_t blockCount = flow.blocks.size();
    const size_t instructionCount = flow.instructions.size();

    std::vector<VRegRangeSet> reads(instructionCount);
    std::vector<VRegRangeSet> writes(instructionCount);
    for (size_t k = 0; k < instructionCount; ++k) {
        const VRegPoint& point = table.points[flow.instructions[k].point];
        reads[k] = registersOf(point.uses, [](const VRegUse& use) { return use.reads; });
        writes[k] = registersOf(point.uses, [](const VRegUse& use) { return use.writes; });
    }

    // What each block reads before it writes it, and what it writes.
    std::vector<VRegRangeSet> blockReads(blockCount);
    std::vector<VRegRangeSet> blockWrites(blockCount);
    for (size_t b = 0; b < blockCount; ++b) {
        const VRegBlockFlow& block = flow.blocks[b];
        for (uint32_t k = block.first; k < block.first + block.count; ++k) {
            blockReads[b] = blockReads[b].unite(reads[k].subtract(blockWrites[b]));
            blockWrites[b] = blockWrites[b].unite(writes[k]);
        }
    }

    // The reachable blocks control may enter each block from.
    std::vector<std::vector<uint32_t>> reachablePredecessors(blockCount);
    for (size_t b = 0; b < blockCount; ++b)
        if (flow.blocks[b].reachable)
            for (uint32_t successor : flow.blocks[b].successors)
                reachablePredecessors[successor].push_back(static_cast<uint32_t>(b));

    std::vector<VRegSpan> everySpan;
    std::vector<VRegSpan> preloadedSpans;
    for (size_t v = 0; v < table.entries.size(); ++v) {
        const VRegSpan span{static_cast<uint32_t>(v), 0, table.entries[v].size};
        everySpan.push_back(span);
        if (table.entries[v].constraint.preloaded) preloadedSpans.push_back(span);
    }
    const VRegRangeSet everyRegister(everySpan);
    const VRegRangeSet preloaded(preloadedSpans);

    // Definitely defined: forward, intersecting over the reachable predecessors. Starting the
    // reachable blocks from every register makes the fixed point the greatest solution.
    std::vector<VRegRangeSet> definedIn(blockCount);
    std::vector<VRegRangeSet> definedOut(blockCount);
    for (size_t b = 0; b < blockCount; ++b)
        if (flow.blocks[b].reachable) definedIn[b] = definedOut[b] = everyRegister;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t b = 0; b < blockCount; ++b) {
            if (!flow.blocks[b].reachable) continue;
            VRegRangeSet in;
            if (b == 0) {
                in = preloaded;
            } else if (!reachablePredecessors[b].empty()) {
                in = definedOut[reachablePredecessors[b][0]];
                for (size_t i = 1; i < reachablePredecessors[b].size(); ++i)
                    in = in.intersect(definedOut[reachablePredecessors[b][i]]);
            }
            VRegRangeSet outSet = in.unite(blockWrites[b]);
            if (in == definedIn[b] && outSet == definedOut[b]) continue;
            definedIn[b] = std::move(in);
            definedOut[b] = std::move(outSet);
            changed = true;
        }
    }

    // Live: backward, uniting over the successors. Starting from no register makes the fixed
    // point the least solution.
    std::vector<VRegRangeSet> liveIn(blockCount);
    std::vector<VRegRangeSet> liveOut(blockCount);
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t b = blockCount; b-- > 0;) {
            if (!flow.blocks[b].reachable) continue;
            VRegRangeSet outSet;
            for (uint32_t successor : flow.blocks[b].successors)
                outSet = outSet.unite(liveIn[successor]);
            VRegRangeSet in = blockReads[b].unite(outSet.subtract(blockWrites[b]));
            if (in == liveIn[b] && outSet == liveOut[b]) continue;
            liveIn[b] = std::move(in);
            liveOut[b] = std::move(outSet);
            changed = true;
        }
    }

    std::vector<std::vector<VRegSpan>> inFlightSpans(instructionCount);
    for (const VRegInFlight& entry : table.inFlight)
        for (const auto& [first, last] : entry.ranges)
            for (uint64_t k = first; k <= last && k < instructionCount; ++k)
                inFlightSpans[k].push_back(entry.span);

    VRegLiveness result;
    result.blocks.resize(blockCount);
    for (size_t b = 0; b < blockCount; ++b) {
        const VRegBlockFlow& block = flow.blocks[b];
        if (!block.reachable) continue;
        result.blocks[b] = VRegBlockLiveness{liveIn[b], liveOut[b], definedIn[b], definedOut[b]};
        const size_t firstRow = result.instructions.size();
        VRegRangeSet defined = definedIn[b];
        for (uint32_t k = block.first; k < block.first + block.count; ++k) {
            const VRegInstruction& instruction = flow.instructions[k];
            const VRegRangeSet missing = reads[k].subtract(defined);
            if (!missing.empty())
                return VRegLivenessError{
                    "instruction " + std::to_string(instruction.index) + " of block " +
                        std::to_string(b) + " '" + table.blocks[b].label + "' (ordinal " +
                        std::to_string(k) +
                        ") reads registers that are not defined on every path from block 0: " +
                        describeRegisters(table, missing),
                    k};
            VRegInstructionLiveness row;
            row.ordinal = k;
            row.definedBefore = defined;
            defined = defined.unite(writes[k]);
            row.definedAfter = defined;
            result.instructions.push_back(std::move(row));
            appendCoexistence(table.points[instruction.point].operandSpans, instruction, k,
                              result.coexistence);
        }
        VRegRangeSet live = liveOut[b];
        for (uint32_t i = block.count; i-- > 0;) {
            const uint32_t k = block.first + i;
            VRegInstructionLiveness& row = result.instructions[firstRow + i];
            row.liveAfter = live;
            live = reads[k].unite(live.subtract(writes[k]));
            row.liveBefore = live;
            row.inFlight = VRegRangeSet(inFlightSpans[k]);
            const VRegRangeSet operands =
                registersOf(table.points[flow.instructions[k].point].operandSpans,
                            [](const VRegUse&) { return true; });
            row.liveDuring =
                row.liveBefore.unite(row.liveAfter).unite(operands).unite(row.inFlight);
        }
    }

    const auto key = [](const VRegCoexistence& c) {
        return std::tie(c.block, c.index, c.ordinal, c.left.vreg, c.left.offset, c.left.count,
                        c.right.vreg, c.right.offset, c.right.count);
    };
    std::sort(
        result.coexistence.begin(), result.coexistence.end(),
        [&key](const VRegCoexistence& a, const VRegCoexistence& b) { return key(a) < key(b); });
    result.coexistence.erase(std::unique(result.coexistence.begin(), result.coexistence.end()),
                             result.coexistence.end());
    out = std::move(result);
    return std::nullopt;
}

namespace {

std::string describeCongruence(uint64_t alignment, uint64_t residue) {
    return "x == " + std::to_string(residue) + " (mod " + std::to_string(alignment) + ")";
}

/// What makes `constraint` malformed, or nullopt.
std::optional<std::string> malformation(const VRegConstraint& constraint) {
    if (constraint.alignment == 0) return "alignment 0";
    if (constraint.residue >= constraint.alignment)
        return "residue " + std::to_string(constraint.residue) + " is not below alignment " +
               std::to_string(constraint.alignment);
    return std::nullopt;
}

/// The inverse of `value` modulo `modulus`, in [0, modulus). `modulus` must be above 1 and
/// coprime to `value`.
uint64_t modularInverse(uint64_t value, uint64_t modulus) {
    // Extended Euclid; t * value == r (mod modulus) holds for both (r, t) pairs throughout, and
    // the last nonzero r is gcd(value, modulus) = 1.
    auto r0 = static_cast<int64_t>(modulus);
    auto r1 = static_cast<int64_t>(value % modulus);
    int64_t t0 = 0;
    int64_t t1 = 1;
    while (r1 != 0) {
        const int64_t quotient = r0 / r1;
        r0 = std::exchange(r1, r0 - quotient * r1);
        t0 = std::exchange(t1, t0 - quotient * t1);
    }
    return static_cast<uint64_t>(t0 < 0 ? t0 + static_cast<int64_t>(modulus) : t0);
}

/// Sets `alignment` and `residue` to the congruence that holds exactly when x % a == ra and
/// x % b == rb both hold (generalized Chinese remainder theorem), or returns why there is none.
/// `ra` must be below `a` and `rb` below `b`. The alignment, the least common multiple of `a` and
/// `b`, is at most (2^32 - 1)^2, so it and every intermediate value fit in 64 bits.
std::optional<VRegConstraintError> mergeCongruences(uint32_t a, uint32_t ra, uint32_t b,
                                                    uint32_t rb, uint64_t& alignment,
                                                    uint64_t& residue) {
    // mergeVRegConstraints rejects a zero alignment first, so every divisor below is at least 1.
    if (a == 0 || b == 0) STINKY_UNREACHABLE("mergeCongruences: alignment 0");
    const uint64_t common = std::gcd(a, b);
    const auto signedCommon = static_cast<int64_t>(common);
    const int64_t delta = int64_t{rb} - int64_t{ra};
    if (delta % signedCommon != 0)
        return VRegConstraintError{VRegConstraintErrorKind::IncompatibleCongruences,
                                   "incompatible start congruences: " + describeCongruence(a, ra) +
                                       " and " + describeCongruence(b, rb)};
    const uint64_t bReduced = b / common;
    const uint64_t lcm = uint64_t{a} * bReduced;
    // x = ra + a * m solves both when a * m == delta (mod b), that is when
    // (a / common) * m == delta / common (mod bReduced); m is taken in [0, bReduced), so
    // ra + a * m < a * bReduced = lcm.
    uint64_t multiplier = 0;
    if (bReduced > 1) {
        const auto modulus = static_cast<int64_t>(bReduced);
        const int64_t quotient = delta / signedCommon;  // exact
        const auto reduced = static_cast<uint64_t>((quotient % modulus + modulus) % modulus);
        multiplier = reduced * modularInverse(a / common, bReduced) % bReduced;
    }
    alignment = lcm;
    residue = (ra + a * multiplier) % lcm;
    return std::nullopt;
}

/// Combines `constraint`, which `source()` describes, into merged[span.vreg].
template <typename Source>
std::optional<VRegConstraintFailure> combine(const VRegTable& table,
                                             std::vector<VRegConstraint>& merged,
                                             const VRegSpan& span, const VRegConstraint& constraint,
                                             Source source) {
    const auto error = mergeVRegConstraints(merged[span.vreg], constraint, merged[span.vreg]);
    if (!error) return std::nullopt;
    return VRegConstraintFailure{span.vreg, error->kind,
                                 "VReg " + table.entries[span.vreg].name + ": constraint from " +
                                     source() + " conflicts: " + error->text};
}

}  // namespace

std::optional<VRegConstraintError> mergeVRegConstraints(const VRegConstraint& left,
                                                        const VRegConstraint& right,
                                                        VRegConstraint& out) {
    for (const VRegConstraint* constraint : {&left, &right})
        if (auto problem = malformation(*constraint))
            return VRegConstraintError{VRegConstraintErrorKind::Malformed, *problem};
    if (left.fixedStart && right.fixedStart && *left.fixedStart != *right.fixedStart)
        return VRegConstraintError{
            VRegConstraintErrorKind::ConflictingFixedStarts,
            "conflicting fixed_start values: [" +
                std::to_string(std::min(*left.fixedStart, *right.fixedStart)) + ", " +
                std::to_string(std::max(*left.fixedStart, *right.fixedStart)) + "]"};
    uint64_t alignment = 0;
    uint64_t residue = 0;
    if (auto error = mergeCongruences(left.alignment, left.residue, right.alignment, right.residue,
                                      alignment, residue))
        return error;
    VRegConstraint merged;
    merged.fixedStart = left.fixedStart ? left.fixedStart : right.fixedStart;
    merged.preloaded = left.preloaded || right.preloaded;
    if (left.endExclusive && right.endExclusive)
        merged.endExclusive = std::min(*left.endExclusive, *right.endExclusive);
    else
        merged.endExclusive = left.endExclusive ? left.endExclusive : right.endExclusive;
    merged.singleSegment = left.singleSegment || right.singleSegment;
    merged.nonspillable = left.nonspillable || right.nonspillable;
    if (merged.fixedStart) {
        const uint32_t start = *merged.fixedStart;
        if (start % alignment != residue)
            return VRegConstraintError{VRegConstraintErrorKind::FixedStartOffCongruence,
                                       "fixed_start " + std::to_string(start) +
                                           " violates merged congruence " +
                                           describeCongruence(alignment, residue)};
        if (merged.endExclusive && start >= *merged.endExclusive)
            return VRegConstraintError{VRegConstraintErrorKind::FixedStartNotBelowEnd,
                                       "fixed_start " + std::to_string(start) +
                                           " is not below end_exclusive " +
                                           std::to_string(*merged.endExclusive)};
    }
    if (alignment > UINT32_MAX)
        return VRegConstraintError{VRegConstraintErrorKind::AlignmentOverflow,
                                   "the merged alignment " + std::to_string(alignment) + " of " +
                                       describeCongruence(left.alignment, left.residue) + " and " +
                                       describeCongruence(right.alignment, right.residue) +
                                       " does not fit in 32 bits"};
    merged.alignment = static_cast<uint32_t>(alignment);
    merged.residue = static_cast<uint32_t>(residue);
    out = merged;
    return std::nullopt;
}

std::optional<VRegConstraintFailure> analyzeVRegConstraints(const VRegTable& table,
                                                            VRegConstraints& out) {
    out = VRegConstraints{};
    for (size_t v = 0; v < table.entries.size(); ++v) {
        const VRegEntry& entry = table.entries[v];
        std::optional<std::string> problem = malformation(entry.constraint);
        if (entry.size == 0) problem = "it has no registers";
        if (problem)
            return VRegConstraintFailure{static_cast<uint32_t>(v),
                                         VRegConstraintErrorKind::Malformed,
                                         "VReg " + entry.name + ": " + *problem};
    }
    for (size_t p = 0; p < table.points.size(); ++p) {
        if (!table.points[p].analyzed) continue;
        for (const VRegUse& operand : table.points[p].operandSpans)
            if (!insideItsEntry(table, operand.span))
                return VRegConstraintFailure{operand.span.vreg, VRegConstraintErrorKind::Malformed,
                                             "the span " + describeSpan(operand.span) +
                                                 " of point " + std::to_string(p) +
                                                 " is not inside a virtual register"};
    }

    std::vector<VRegConstraint> merged;
    merged.reserve(table.entries.size());
    for (const VRegEntry& entry : table.entries) merged.push_back(entry.constraint);

    for (size_t p = 0; p < table.points.size(); ++p) {
        if (!table.points[p].analyzed) continue;
        for (const VRegUse& operand : table.points[p].operandSpans) {
            const VRegSpan& span = operand.span;
            uint32_t alignment = span.count >= 2 ? 2 : 1;
            if (table.entries[span.vreg].type == RegType::S && span.count > 2) alignment = 4;
            if (alignment == 1) continue;
            VRegConstraint aligned;
            aligned.alignment = alignment;
            aligned.residue = (alignment - span.offset % alignment) % alignment;
            if (auto failure = combine(table, merged, span, aligned, [&] {
                    return "the " + std::to_string(span.count) + "-register operand " +
                           describeSpan(span) + " of point " + std::to_string(p);
                }))
                return failure;
        }
    }
    std::vector<VRegConstraint> authoredAndWidth = merged;

    for (size_t r = 0; r < table.requirements.size(); ++r) {
        const VRegRequirement& requirement = table.requirements[r];
        const auto source = [&] {
            return "requirement " + std::to_string(r) + " " + describeSpan(requirement.span);
        };
        if (!insideItsEntry(table, requirement.span))
            return VRegConstraintFailure{
                requirement.span.vreg, VRegConstraintErrorKind::Malformed,
                "the span of " + source() + " is not inside a virtual register"};
        if (auto failure = combine(table, merged, requirement.span, requirement.constraint, source))
            return failure;
    }

    // authoredAndWidth needs no check of its own: combining only narrows a constraint (a fixed
    // start stays, a congruence is refined, an end can only decrease), so a fixed start that
    // passes these checks against `merged` passes them against authoredAndWidth as well.
    for (size_t v = 0; v < table.entries.size(); ++v) {
        const VRegEntry& entry = table.entries[v];
        const VRegConstraint& constraint = merged[v];
        if (!constraint.fixedStart) continue;
        const uint32_t start = *constraint.fixedStart;
        if (start % constraint.alignment != constraint.residue)
            return VRegConstraintFailure{
                static_cast<uint32_t>(v), VRegConstraintErrorKind::FixedStartOffCongruence,
                "VReg " + entry.name + ": start " + std::to_string(start) + " does not satisfy " +
                    describeCongruence(constraint.alignment, constraint.residue)};
        const uint64_t end = uint64_t{start} + entry.size;
        if (constraint.endExclusive && end > *constraint.endExclusive)
            return VRegConstraintFailure{
                static_cast<uint32_t>(v), VRegConstraintErrorKind::FixedRangeExceedsEnd,
                "VReg " + entry.name + ": [" + std::to_string(start) + ", " + std::to_string(end) +
                    ") exceeds end_exclusive " + std::to_string(*constraint.endExclusive)};
    }
    out.authoredAndWidth = std::move(authoredAndWidth);
    out.merged = std::move(merged);
    return std::nullopt;
}

namespace {

/// The index of the type of entry `vreg`, which must be V or S, in per-type arrays: V first.
size_t typeSlot(const VRegTable& table, uint32_t vreg) {
    return table.entries[vreg].type == RegType::V ? 0 : 1;
}

VRegConflictEdge makeEdge(const VRegSpan& a, const VRegSpan& b) {
    return ordersBefore(a, b) ? VRegConflictEdge{a, b} : VRegConflictEdge{b, a};
}

void sortWithoutDuplicates(std::vector<VRegConflictEdge>& edges) {
    const auto key = [](const VRegConflictEdge& e) {
        return std::tie(e.left.vreg, e.left.offset, e.left.count, e.right.vreg, e.right.offset,
                        e.right.count);
    };
    std::sort(
        edges.begin(), edges.end(),
        [&key](const VRegConflictEdge& a, const VRegConflictEdge& b) { return key(a) < key(b); });
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
}

}  // namespace

const char* vregGroupSourceName(VRegGroupSource source) {
    switch (source) {
        case VRegGroupSource::LiveDuring:
            return "instruction live_during";
        case VRegGroupSource::LiveIn:
            return "block live_in";
        case VRegGroupSource::LiveOut:
            return "block live_out";
    }
    return "";
}

const VRegRangeSet& vregGroupRegisters(const VRegLiveness& liveness, const VRegGroup& group) {
    if (group.source == VRegGroupSource::LiveDuring)
        return liveness.instructions[group.row].liveDuring;
    const VRegBlockLiveness& block = liveness.blocks[group.block];
    return group.source == VRegGroupSource::LiveIn ? block.liveIn : block.liveOut;
}

std::optional<std::string> analyzeVRegConflicts(const VRegTable& table, const VRegControlFlow& flow,
                                                const VRegLiveness& liveness, VRegConflicts& out) {
    out = VRegConflicts{};
    for (const VRegEntry& entry : table.entries)
        if (entry.type != RegType::V && entry.type != RegType::S)
            return "VReg " + entry.name + " is neither a V nor an S register";

    VRegConflicts result;
    result.groups.reserve(liveness.instructions.size() + 2 * liveness.blocks.size());
    for (size_t r = 0; r < liveness.instructions.size(); ++r) {
        const uint32_t ordinal = liveness.instructions[r].ordinal;
        const VRegInstruction& instruction = flow.instructions[ordinal];
        result.groups.push_back(VRegGroup{VRegGroupSource::LiveDuring, ordinal, instruction.block,
                                          instruction.index, static_cast<uint32_t>(r)});
    }
    // Boundary positions follow every analyzed instruction's ordinal, reachable or not.
    const auto boundaries = static_cast<uint32_t>(flow.instructions.size());
    for (size_t b = 0; b < liveness.blocks.size(); ++b) {
        const auto block = static_cast<uint32_t>(b);
        result.groups.push_back(
            VRegGroup{VRegGroupSource::LiveIn, boundaries + 2 * block, block, std::nullopt});
        result.groups.push_back(
            VRegGroup{VRegGroupSource::LiveOut, boundaries + 2 * block + 1, block, std::nullopt});
    }

    // One pass over the groups, each split into its parts of V and of S entries, finds the
    // peaks and the edges. Pairing all parts of every group would redo most pairs, since
    // consecutive groups differ little; each group pairs only the parts that the previous group
    // lacks with all of its own. A pair of parts that the previous group has too was paired when
    // that group was (or, by the same argument, earlier), so every pair of every group is found,
    // in any group order, as long as `previous` holds exactly the last group's parts.
    const std::array<VRegPressurePeak*, 2> peaks{&result.vgprPressure, &result.sgprPressure};
    std::array<std::vector<VRegSpan>, 2> previous;
    std::array<std::vector<VRegSpan>, 2> current;
    std::vector<VRegSpan> added;
    std::vector<VRegConflictEdge> edges;
    // Groups whose parts keep changing pair the same parts again and again, and instructions
    // name the same pairs of operands again and again. Removing the duplicates whenever the list
    // has doubled since the last time keeps it within about twice the distinct edges, plus the
    // pairs of one group.
    size_t compacted = 0;
    const auto compact = [&edges, &compacted] {
        sortWithoutDuplicates(edges);
        compacted = edges.size();
    };
    for (size_t g = 0; g < result.groups.size(); ++g) {
        for (std::vector<VRegSpan>& parts : current) parts.clear();
        // In the set's order, which is (vreg, offset, count) order: the intervals of one entry
        // do not overlap.
        for (const VRegInterval& interval : vregGroupRegisters(liveness, result.groups[g]))
            current[typeSlot(table, interval.vreg)].push_back(
                VRegSpan{interval.vreg, interval.lo, interval.hi - interval.lo});
        for (size_t t = 0; t < 2; ++t) {
            uint64_t width = 0;
            for (const VRegSpan& part : current[t]) width += part.count;
            // Only a wider group replaces a peak, so the first group that reaches it is kept.
            if (width > peaks[t]->width)
                *peaks[t] = VRegPressurePeak{width, static_cast<uint32_t>(g), current[t]};
            added.clear();
            std::set_difference(
                current[t].begin(), current[t].end(), previous[t].begin(), previous[t].end(),
                std::back_inserter(added),
                [](const VRegSpan& a, const VRegSpan& b) { return ordersBefore(a, b); });
            for (const VRegSpan& part : added)
                for (const VRegSpan& other : current[t])
                    if (other.vreg != part.vreg) edges.push_back(makeEdge(part, other));
        }
        std::swap(previous, current);
        if (edges.size() >= 2 * compacted + 4096) compact();
    }
    compact();
    result.edgesFromGroups = edges.size();
    // Coexistence pairs are of different entries and already ordered.
    for (const VRegCoexistence& pair : liveness.coexistence) {
        if (typeSlot(table, pair.left.vreg) != typeSlot(table, pair.right.vreg)) continue;
        edges.push_back(VRegConflictEdge{pair.left, pair.right});
        if (edges.size() >= 2 * compacted + 4096) compact();
    }
    compact();

    result.edgeDegree.assign(table.entries.size(), 0);
    result.neighbourCount.assign(table.entries.size(), 0);
    std::vector<std::pair<uint32_t, uint32_t>> neighbours;
    neighbours.reserve(edges.size());
    for (const VRegConflictEdge& edge : edges) {
        ++result.edgeDegree[edge.left.vreg];
        ++result.edgeDegree[edge.right.vreg];
        neighbours.emplace_back(edge.left.vreg, edge.right.vreg);
    }
    std::sort(neighbours.begin(), neighbours.end());
    neighbours.erase(std::unique(neighbours.begin(), neighbours.end()), neighbours.end());
    for (const auto& [left, right] : neighbours) {
        ++result.neighbourCount[left];
        ++result.neighbourCount[right];
    }
    result.edges = std::move(edges);
    out = std::move(result);
    return std::nullopt;
}

std::optional<std::string> resolveVRegBudget(const VRegTable& table, VRegBudget& out) {
    const VRegBudget limits;
    if (table.vgprBudget == 0 && table.sgprBudget == 0) {
        if (table.mode == "auto") return "auto placement requires a budget";
        out = limits;
        return std::nullopt;
    }
    if (table.vgprBudget == 0 || table.sgprBudget == 0)
        return std::string("the budget sets the ") + (table.vgprBudget ? "VGPR" : "SGPR") +
               " bound but not the " + (table.vgprBudget ? "SGPR" : "VGPR") + " bound";
    if (table.vgprBudget > limits.vgpr)
        return "VGPR budget " + std::to_string(table.vgprBudget) + " exceeds the gfx1250 limit " +
               std::to_string(limits.vgpr);
    if (table.sgprBudget > limits.sgpr)
        return "SGPR budget " + std::to_string(table.sgprBudget) + " exceeds the gfx1250 limit " +
               std::to_string(limits.sgpr);
    out = VRegBudget{table.vgprBudget, table.sgprBudget};
    return std::nullopt;
}

const char* vregAllocationFailureCategoryName(VRegAllocationFailureCategory category) {
    switch (category) {
        case VRegAllocationFailureCategory::PressureLowerBoundExceedsBudget:
            return "pressure_lower_bound_exceeds_budget";
        case VRegAllocationFailureCategory::PinnedConflict:
            return "pinned_conflict";
        case VRegAllocationFailureCategory::AlignmentOrFrameFragmentation:
            return "alignment_or_frame_fragmentation";
        case VRegAllocationFailureCategory::EndExclusiveUnsatisfied:
            return "end_exclusive_unsatisfied";
        case VRegAllocationFailureCategory::AllocatorStrategyFailed:
            return "allocator_strategy_failed";
        case VRegAllocationFailureCategory::UnsupportedDefUse:
            return "unsupported_def_use";
    }
    return "";
}

std::optional<VRegPressureFailure> checkVRegPressure(const VRegTable& table,
                                                     const VRegConflicts& conflicts,
                                                     const VRegBudget& budget) {
    const std::array<std::tuple<RegType, const VRegPressurePeak*, uint32_t>, 2> types{
        {{RegType::V, &conflicts.vgprPressure, budget.vgpr},
         {RegType::S, &conflicts.sgprPressure, budget.sgpr}}};
    for (const auto& [type, peak, limit] : types) {
        // A peak above a bound is above 0, so some group reaches it.
        if (peak->width <= limit) continue;
        const uint32_t g = *peak->group;
        const VRegGroup& group = conflicts.groups[g];
        std::string text =
            std::string(type == RegType::V ? "VGPR" : "SGPR") + " pressure lower bound " +
            std::to_string(peak->width) + " exceeds compilation budget " + std::to_string(limit) +
            " at position " + std::to_string(group.position) + " (block " +
            std::to_string(group.block) + " '" + table.blocks[group.block].label + "'";
        if (group.index) text += ", instruction " + std::to_string(*group.index);
        text += "): " + std::string(vregGroupSourceName(group.source)) +
                " subrange union exceeds budget:";
        for (size_t i = 0; i < peak->activeSpans.size(); ++i) {
            const VRegSpan& span = peak->activeSpans[i];
            text += std::string(i == 0 ? " " : ", ") + table.entries[span.vreg].name + "[" +
                    std::to_string(span.offset) + "," + std::to_string(span.offset + span.count) +
                    ")";
        }
        return VRegPressureFailure{VRegAllocationFailureCategory::PressureLowerBoundExceedsBudget,
                                   type,
                                   peak->width,
                                   limit,
                                   g,
                                   peak->activeSpans,
                                   std::move(text)};
    }
    return std::nullopt;
}

}  // namespace stinkytofu
