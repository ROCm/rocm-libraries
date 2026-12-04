/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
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

// The colouring-policy seam.
//
// A policy decides which value to colour next and which candidate to take.
// It does not derive legality from operands, does not verify, and does not
// write srcRegs/destRegs. Those belong to AllocationConstraints,
// AllocationVerifier, and destroyAttachedSSA.

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/analysis/asm/ssa/SSALiveIntervals.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/hardware/AsmTargetRegisters.hpp"
#include "stinkytofu/ir/asm/ssa/AllocationResult.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationConstraints.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRules.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationScope.hpp"
#include "stinkytofu/transforms/asm/ra/BankCostModel.hpp"

namespace stinkytofu {

/// What a bank plan came to, for the report. Filled by an allocator that plans.
struct PlanOutcome {
    /// Blocks the plan gave a bank.
    uint32_t planned = 0;
    /// Of those, the blocks placed wholly inside it.
    uint32_t honoured = 0;
    /// Why placing by the plan was refused, when the colouring returned was
    /// made without it.
    std::string dropped;
};

/// What stopped a refused colouring, in the terms a split planner needs: the
/// block that found no base and, at every base it could take, which values
/// hold the registers it needs and where they meet it. Filled by an allocator
/// that refuses (docs/developer/register-allocation-live-range-splitting.md).
struct SplitAdvice {
    /// A value holding a register the failed block needs, at one base.
    struct Blocker {
        /// The failed block's value it meets.
        SSAValueID member = kInvalidSSAValueID;
        /// The value holding the register.
        SSAValueID value = kInvalidSSAValueID;
        uint32_t index = 0;
        /// Pinned or held, so no split moves it.
        bool pinned = false;
    };

    /// One base the failed block could take, and what holds it there.
    struct Base {
        uint32_t base = 0;
        std::vector<Blocker> blockers;
    };

    RegType regClass = RegType::UNKNOWN;
    /// The failed block's members, each at its offset from the block's base.
    std::vector<std::pair<SSAValueID, uint32_t>> members;
    uint32_t width = 0;
    /// The tightest index any member may occupy. A block with one is capped,
    /// whichever phase of an allocator refused it.
    std::optional<uint32_t> ceiling;
    /// Every base it could take that values only occupy, the closest first.
    /// Bases where a pinned value blocks a register come last; then fewest
    /// registers blocked, fewest values holding them, fewest points those
    /// values share with the block, and the lowest base. A base with a held
    /// register is not listed: no newcomer may take one.
    std::vector<Base> bases;

    bool empty() const {
        return members.empty();
    }
};

/// Everything an allocator may read. Const on purpose: no allocator mutates IR.
struct AllocationContext {
    const Function& function;
    const SSALiveIntervals& intervals;
    const AsmTargetRegisters& target;
    const AllocationConstraints& constraints;
    const std::vector<Loop>& loops;

    /// What this architecture forbids and prefers. A policy queries these and
    /// never learns which rule or which chip it is honouring, which is what
    /// keeps every present and future policy subject to whatever it runs on.
    const AllocationRules& rules;

    /// What this run may relocate: register classes and, optionally, a slot
    /// prefix of the function. Values outside the scope keep their lifted
    /// register; the verifier and destruction still need a total colouring.
    AllocationScope scope;

    /// Search the 256-register VGPR bank the producer used for a block before
    /// the rest of the file (RegisterAllocationOptions::Quadrant::Prefer). A
    /// preference, not a constraint: a policy that ignores it is still correct.
    bool preferProducerQuadrant = false;

    /// What a choice of VGPR banks costs (RegisterAllocationOptions::Quadrant::
    /// Plan), or null for no plan. A policy that plans picks a bank for each
    /// block before placing it; like the quadrant, a preference.
    const BankCostModel* bankCost = nullptr;

    /// With bankCost, when the colouring without a plan was tried already, as
    /// quadrant=auto tries it first. A policy that plans then answers for the
    /// plan alone: it refuses when the plan gives no block a bank, or when
    /// placing by it is refused, rather than colour as it would without one.
    bool planOnly = false;

    /// Where a policy that plans says what its plan came to. May be null.
    PlanOutcome* planOutcome = nullptr;

    /// Where a policy that refuses says what stopped it, for a split planner.
    /// May be null. Writing it is not editing IR.
    SplitAdvice* splitAdvice = nullptr;

    /// When non-empty, the file a policy may write its placement table to
    /// (RegisterAllocationOptions::blockDumpPrefix).
    std::string blockDumpPath;
};

/// What lowering must support for this allocator's output to be applicable.
struct AllocatorCapabilities {
    bool mayRecolourMerges = false;  // needs copy insertion on merge edges
    bool maySpill = false;           // needs scratch and waitcnt integration
    bool plansBanks = false;         // places by AllocationContext::bankCost when given one
};

class STINKYTOFU_EXPORT RegisterAllocator {
   public:
    virtual ~RegisterAllocator() = default;
    virtual const char* name() const = 0;
    virtual AllocatorCapabilities capabilities() const = 0;
    virtual Expected<AllocationResult> allocate(const AllocationContext& context) = 0;
};

/// \p refusal without the "@<function>: " every refusal of \p function starts
/// with, for quoting one refusal inside another.
inline std::string withoutFunctionName(const Function& function, const std::string& refusal) {
    const std::string prefix = "@" + function.getName() + ": ";
    return refusal.starts_with(prefix) ? refusal.substr(prefix.size()) : refusal;
}

}  // namespace stinkytofu
