// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// What to split when a colouring is refused, and where the copies go.
//
// An allocator that refuses says what stopped it (SplitAdvice). planSplit()
// reads that against the program and names the kind of split that would reach
// the refusal and, for a kind that is built, the copies. A split copy is an
// identity move in the producer's numbering, so it changes nothing until a
// fresh lift gives it a value of its own. See
// docs/developer/register-allocation-live-range-splitting.md.

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/analysis/asm/ssa/SSALiveIntervals.hpp"
#include "stinkytofu/analysis/controlflow/Dominance.hpp"
#include "stinkytofu/ir/asm/RegisterKey.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationConstraints.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRules.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterAllocator.hpp"

namespace stinkytofu {

class BasicBlock;
class Function;
class IRBase;

enum class SplitKind : uint8_t { Merge, Region, Local, Use };

/// How many kinds there are, for tables indexed by kind.
inline constexpr size_t kSplitKindCount = static_cast<size_t>(SplitKind::Use) + 1;

/// "merge", "region", "local" or "use".
STINKYTOFU_EXPORT const char* splitKindName(SplitKind kind);

/// "1 copy", "3 copies".
STINKYTOFU_EXPORT std::string copiesText(size_t copies);

/// Where split copies go, and what they copy.
struct SplitPoint {
    const BasicBlock* block = nullptr;
    /// The copies go before this; null for the end of the block. It can be a
    /// copy an earlier round inserted, which erasing the copies frees.
    const IRBase* before = nullptr;
    /// The registers copied here, one per DWORD unit, in register order.
    std::vector<uint32_t> indexes;
};

/// What the planner makes of one refusal.
///
/// Names registers in the producer's numbering, blocks and instructions, never
/// SSA values or slots, so it survives clearing the SSA it was made from.
struct SplitPlan {
    /// The kind of split that would reach the refusal; nullopt when none would.
    std::optional<SplitKind> kind;
    /// The failed block, for the report.
    std::string subject;
    /// Every register the plan copies, one per DWORD unit, in register order.
    RegType regClass = RegType::UNKNOWN;
    std::vector<uint32_t> indexes;
    /// Where the copies go, each point with its registers. Empty unless the
    /// kind is built and its copies could be placed.
    std::vector<SplitPoint> points;
    /// The block where a local split meets its blockers, which its copies go
    /// in; for a kind not built yet, the header of the loop a region split goes
    /// around, or the block of a use split's deepest read. Null for a merge
    /// split, whose one point names its block.
    const BasicBlock* where = nullptr;
    /// The copies the plan inserts or, for a kind not built yet, roughly would.
    size_t copies = 0;
    /// Units copied, times 10 for each loop around the copy.
    double cost = 0.0;
    /// Why no copies are planned: no kind reaches the refusal, the kind is not
    /// built yet, or a rule refused it. Empty when there are copies.
    std::string refusal;
    /// A merge split reaches the refusal but a rule refuses it. The plan then
    /// names another kind that reaches it, or that merge split when none does.
    bool mergeRefused = false;

    bool ready() const {
        return !points.empty() && refusal.empty();
    }
};

/// What planning reads: the program as lifted for this round, and the ranges
/// and constraints the refused colouring was made under.
struct SplitFacts {
    const Function& function;
    const SSALiveIntervals& intervals;
    const std::vector<Loop>& loops;
    const AllocationConstraints& constraints;
    const DominanceInfo& dominance;
    /// split=all: local splits may be made, and a merge split's copies may go
    /// in a loop body. Without it both are still planned in full, and say why
    /// they are not made.
    bool splitAll = false;
};

/// What to split for \p advice. The same program and advice give the same plan.
STINKYTOFU_EXPORT SplitPlan planSplit(const SplitFacts& facts, const SplitAdvice& advice);

/// One line for a report or remark: what \p plan would split, how, and why not.
STINKYTOFU_EXPORT std::string describeSplitPlan(const SplitPlan& plan);

/// The first plan \p plans has for each failed block, in order, or a later one
/// for that block when only the later one is ready: attempts that fail on one
/// block say the same thing about it, except that one may reach a split the
/// others cannot make.
STINKYTOFU_EXPORT std::vector<SplitPlan> onePlanPerBlock(std::vector<SplitPlan> plans);

/// True when \p a and \p b insert the same copies: the same kind and class,
/// and at each point the same block, registers and place, with the split
/// copies already at a place passed over. A plan that asks again for the copies
/// an earlier round made is the same split as that round's.
STINKYTOFU_EXPORT bool sameSplit(const SplitPlan& a, const SplitPlan& b);

/// Insert the copies of every ready plan in \p plans: for each unit, an
/// identity move in the producer's numbering, `v_mov_b32 vR, vR` or
/// `s_mov_b32 sR, sR`, marked with SplitCopyData for \p round and the plan's
/// index. \p function must carry no SSA; the next lift gives the copies values.
/// Returns how many it inserted.
STINKYTOFU_EXPORT size_t insertSplitCopies(Function& function, const std::vector<SplitPlan>& plans,
                                           uint32_t round);

/// Erase every split copy. While they are still identity moves, this puts back
/// the program the rounds started from. \p function must carry no SSA.
STINKYTOFU_EXPORT size_t eraseSplitCopies(Function& function);

/// Erase the split copies a colouring left as moves to themselves, which run
/// for nothing. Called after destruction; returns how many.
STINKYTOFU_EXPORT size_t eraseIdentitySplitCopies(Function& function);

/// Takes the split mark off every copy in \p function, so the copies a
/// colouring kept are ordinary moves to the passes that follow, a later
/// allocation included. Returns how many were marked.
STINKYTOFU_EXPORT size_t clearSplitCopyMarks(Function& function);

/// True when \p function holds a split copy.
STINKYTOFU_EXPORT bool hasSplitCopies(const Function& function);

/// The split copies \p function holds, counted by the round and plan that
/// inserted them.
STINKYTOFU_EXPORT std::map<std::pair<uint32_t, uint32_t>, size_t> splitCopiesByPlan(
    const Function& function);

/// The pairing rule that pulls each split copy's destination onto its source,
/// so a split the colouring did not need ends as a move to itself and is
/// erased. It names no architecture; RegisterAllocationPass adds it to the
/// table while the function holds split copies.
STINKYTOFU_EXPORT AllocationRule splitCopyCoalesceRule();

}  // namespace stinkytofu
