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

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/ir/asm/StinkyRegister.hpp"

namespace stinkytofu {

// What a producer that leaves register placement to StinkyTofu hands over besides its
// instructions. The instructions name registers that have no place yet (virtual operands); this
// table says what those registers are and what a placement has to respect. It is carried as the
// entry function's structured metadata kVRegTableKey, from the producer to VRegPlacementPass, and
// describes the entry function only: no other function of the module may have a virtual operand.
// The instructions may also name physical registers. The placement does not see them: a physical
// V or S register that an entry without a fixed start could be placed on has to be declared as an
// entry with a fixed start (VRegConstraint::fixedStart); placeFunctionVRegs refuses a physical
// operand that overlaps the registers placed for an entry without one, unless the operand lies
// wholly in the registers of one entry with a fixed start.

/// Requirements on where a virtual register starts.
struct VRegConstraint {
    /// The first physical register, when the producer fixes it.
    std::optional<uint32_t> fixedStart;
    /// The register holds a value when the function is entered.
    bool preloaded = false;
    /// start % alignment == residue.
    uint32_t alignment = 1;
    uint32_t residue = 0;
    /// start + size <= endExclusive.
    std::optional<uint32_t> endExclusive;
    /// The registers may not cross a boundary of the target's VGPR address segments.
    bool singleSegment = false;
    bool nonspillable = true;

    bool operator==(const VRegConstraint&) const = default;
};

/// One virtual register: `size` consecutive registers of one class that are placed together, at
/// one start for the whole function.
struct VRegEntry {
    RegType type = RegType::UNKNOWN;  // V or S
    /// First of the entry's virtual units. An operand names registers [k, k + n) of the entry as
    /// StinkyRegister::VirtualReg(type, base + k, n); the units of two entries of a class never
    /// overlap, so operands of different entries never compare as overlapping.
    uint32_t base = 0;
    uint32_t size = 0;
    std::string name;
    VRegConstraint constraint;
};

/// Registers [offset, offset + count) of the entry with index `vreg`.
struct VRegSpan {
    uint32_t vreg = 0;
    uint32_t offset = 0;
    uint32_t count = 0;

    bool operator==(const VRegSpan&) const = default;
};

/// A constraint the producer derived for a part of a virtual register, stated for the start of
/// that part's register (as VRegEntry::constraint is).
struct VRegRequirement {
    VRegSpan span;
    VRegConstraint constraint;
};

/// A load destination the hardware writes some time after the load issues: `span` keeps its
/// registers while each analyzed instruction with an ordinal in one of the inclusive `ranges`
/// executes.
struct VRegInFlight {
    VRegSpan span;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
};

/// A part of a virtual register an instruction reads, writes, or both.
struct VRegUse {
    VRegSpan span;
    bool reads = false;
    bool writes = false;

    bool operator==(const VRegUse&) const = default;
};

/// The next `instructions` instructions of the entry function, in the order the producer built
/// them (labels and directives are not counted).
struct VRegPoint {
    /// The producer analyzed them as one instruction; its ordinal is this point's position among
    /// the analyzed points. Otherwise (a block terminator) they have no register effects.
    bool analyzed = false;
    /// Index of the producer's block.
    uint32_t block = 0;
    uint32_t instructions = 0;
    /// The register parts the instruction reads and writes, as the producer normalized them (a
    /// part two operands name appears once).
    std::vector<VRegUse> uses;
    /// The register operands as written, one per operand in operand order, each with the access
    /// the instruction has to that operand; for the registers that must coexist at the
    /// instruction.
    std::vector<VRegUse> operandSpans;
};

/// One block of the producer's control flow, in layout order; a VRegPoint's `block` indexes
/// VRegTable::blocks.
struct VRegBlock {
    /// The label the block starts with in the function.
    std::string label;
    /// The blocks control may enter next.
    std::vector<uint32_t> successors;
};

struct VRegTable {
    std::vector<VRegEntry> entries;  // in declaration order; a span's `vreg` indexes it
    /// Empty when the producer states no control flow; block 0 is the entry otherwise.
    std::vector<VRegBlock> blocks;
    std::vector<VRegRequirement> requirements;
    std::vector<VRegInFlight> inFlight;
    std::vector<VRegPoint> points;
    /// Exclusive bounds on the registers a placement may use; 0 when the producer set none.
    uint32_t vgprBudget = 0;
    uint32_t sgprBudget = 0;
    /// "auto": place the entries without a fixed start. "manual": every entry has one.
    std::string mode = "auto";
    /// Name of the placement strategy the producer asks for; empty for the default.
    std::string strategy;

    /// The entry whose units contain [unit, unit + count), or nullptr.
    const VRegEntry* find(RegType type, uint32_t unit, uint32_t count) const {
        for (const VRegEntry& entry : entries)
            if (entry.type == type && unit >= entry.base &&
                uint64_t{unit} + count <= uint64_t{entry.base} + entry.size)
                return &entry;
        return nullptr;
    }
};

inline constexpr const char* kVRegTableKey = "VRegTable";

}  // namespace stinkytofu
