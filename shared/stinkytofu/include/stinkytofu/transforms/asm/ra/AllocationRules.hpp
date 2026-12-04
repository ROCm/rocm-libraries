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

// What one architecture requires of a register allocation.
//
// A rule is one row in a table: a name, a status, and exactly one function
// saying what it forbids or what it prefers. Which function you fill in decides
// what kind of rule it is, and that is the only decision to make:
//
//   forbidsBase    a value may not sit at some index         (hard)
//   clobbersEarly  an instruction writes before it reads     (hard)
//   limitsOverlap  some sources outlive the write, one may   (hard)
//                  be written over in place
//   addRelations   two values sit at a fixed offset          (hard)
//   pinToProducer  a value keeps the producer's register     (hard)
//   baseCost       an index is legal but worse               (soft)
//   addPreferences two values would rather share a register  (soft)
//
// A pairing rule fills in addPreferences and, as its companion, satisfiedBy:
// one collects the pairs and the other judges them, and a rule with only one of
// them is a table mistake. Everything else is still exactly one function.
//
// To add a rule, append a row. Nothing else changes: the queries below walk the
// table and skip rules that are not Active, so a rule never tests its own
// status, and a policy never sees a rule or an architecture at all.
// An unregistered triple yields an empty table.
// See docs/developer/register-allocation.md §14.

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/analysis/asm/ssa/SSALiveIntervals.hpp"
#include "stinkytofu/ir/asm/RegisterKey.hpp"
#include "stinkytofu/ir/asm/ssa/AllocationResult.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationConstraints.hpp"

namespace stinkytofu {

class Function;
struct StinkyInstruction;

/// The SSA values behind one register operand, by printed operand position.
/// Empty for an operand the lift did not cover.
using OperandValues = std::function<std::span<const SSAValueID>(size_t operand, bool isDest)>;

/// \p groups as a rule reads an instruction's operands. \p groups must outlive
/// the result.
inline OperandValues operandValuesOf(const OperandGroups& groups) {
    return [&groups](size_t operand, bool isDest) { return groups.at(operand, isDest); };
}

/// Deployment state, not strength.
///
/// A rule cannot go straight to Active. verifyAllocation runs on every
/// colouring including the producer's own, so a hard rule the input already
/// violates turns those kernels silently uncoloured. Audit answers "does the
/// input already break this" first, without enforcing anything.
///
/// Soft rules have no Audit step: there is no violation to report, only a
/// slower kernel, which the shadow report already measures.
enum class RuleStatus : uint8_t {
    Off,
    Audit,
    Active,
};

/// Derived from which function a rule filled in, so it can never disagree with
/// the rule's own behaviour.
enum class RuleKind : uint8_t {
    Empty,         ///< Nothing filled in; the rule does nothing.
    Placement,     ///< forbidsBase
    Interference,  ///< clobbersEarly
    Overlap,       ///< limitsOverlap
    Offset,        ///< addRelations
    Pin,           ///< pinToProducer
    Preference,    ///< baseCost
    Pairing,       ///< addPreferences, with satisfiedBy
};

/// Which way of placing matrix operands a rule implements, so a placement
/// policy (RegisterAllocationOptions::Matrix) can choose rules by what they
/// do rather than by an architecture's names for them. None for every rule
/// that is not about matrix operands.
enum class MatrixRole : uint8_t {
    None,
    Pin,             ///< Every matrix operand keeps the producer's register.
    Shape,           ///< Matrix operands keep the producer's grouping, not its registers.
    PinAccumulator,  ///< The accumulators keep the producer's registers; A and B do not.
};

/// How one instruction's destinations may share registers with its sources,
/// as an LLVM operand constraint string says it with `@earlyclobber` and a tie.
struct OperandOverlap {
    /// Sources the instruction may still read after it starts writing. None may
    /// share a register with any destination of the instruction.
    std::vector<SSAValueID> readLate;
    /// Destination units paired with the source unit each one writes over in
    /// place. The two must share a register.
    std::vector<std::pair<SSAValueID, SSAValueID>> inPlace;
};

/// One architecture rule.
///
/// Fill in exactly one of the seven functions. A rule that is both a veto and a
/// price would be invisible to diagnostics and to the lifecycle, so the table
/// rejects it.
struct AllocationRule {
    std::string_view name;
    std::string_view description;
    RuleStatus status = RuleStatus::Off;

    /// Set on the rules a matrix placement policy chooses between; the policy
    /// decides their status (see AllocationRules::forceRole).
    MatrixRole role = MatrixRole::None;

    /// May a \p width -wide block of \p regClass start at \p base? Return true
    /// to forbid it.
    ///
    /// No instruction is in scope, and that is structural rather than an
    /// omission: placement is decided per block of tied values, any one of
    /// which may have many uses, so there is no single instruction to pass. A
    /// rule here therefore constrains every block of that class and width --
    /// the same trade LLVM makes by putting SGPR pair alignment on the register
    /// class rather than on an operand.
    std::function<bool(RegType regClass, uint32_t base, uint32_t width)> forbidsBase;

    /// Does \p inst write its results before it has finished reading its
    /// sources? Its destinations then conflict with the sources dying there.
    std::function<bool(const StinkyInstruction& inst)> clobbersEarly;

    /// Say which sources of \p inst it still reads after it starts writing, and
    /// which destination units it writes over a source in place. \p values is
    /// the same helper pairing uses.
    ///
    /// clobbersEarly for chosen sources. That one makes every source dying at
    /// \p inst conflict with its destinations; this names the ones that do, so
    /// a source the instruction overwrites unit for unit, like an accumulator,
    /// can still share the destination's registers. Such a source is tied to
    /// them, since sharing only some of them is what the hardware forbids.
    std::function<void(const StinkyInstruction& inst, const OperandValues& values,
                       OperandOverlap& overlap)>
        limitsOverlap;

    /// Append the offset relations this architecture requires. These reach
    /// OffsetUnion and the verifier by exactly the path an IR-derived relation
    /// takes, so neither needs to know a rule produced them.
    std::function<void(const Function& function, std::vector<TupleRun>& tupleRuns,
                       std::vector<AffinitySet>& affinitySets)>
        addRelations;

    /// Relative penalty for starting a \p width -wide \p regClass block at
    /// \p base. Lower is better, and 0.0 means no opinion.
    ///
    /// Must never be negative. Placement stops searching once a base costs
    /// nothing, which is only correct while nothing can cost less than that.
    /// Express a want as a penalty on the bases you do not want, not as a
    /// bonus on the one you do.
    ///
    /// Only a cost that depends on `base % k` can change a colouring: ascending
    /// first-fit already returns the cheapest base for any cost that merely
    /// grows with the index. Alignment-shaped preferences are the useful space.
    std::function<double(RegType regClass, uint32_t base, uint32_t width)> baseCost;

    /// Append the soft pairings this architecture would like, for one
    /// instruction. \p values resolves a register operand to the SSA values
    /// behind it, by printed operand position.
    ///
    /// Resolved rather than left to the rule, because pairing an operand with
    /// its values is the step that is easy to get wrong and silently relates
    /// the wrong registers -- the same reason forEachVgprOperandField is one
    /// function. A rule that needs to pair across instructions has no hook yet.
    std::function<void(const StinkyInstruction& inst, const OperandValues& values,
                       std::vector<Preference>& preferences)>
        addPreferences;

    /// Is this pair of registers what the rule wanted? The companion to
    /// addPreferences, and meaningless without it.
    ///
    /// Asked once per candidate base per preference, so it must be cheap. A
    /// plain pointer rather than std::function to keep that obvious.
    bool (*satisfiedBy)(RegKey a, RegKey b) = nullptr;

    /// Append the values of \p inst that must keep the producer's register.
    /// \p values is the same helper pairing uses.
    ///
    /// Hard, so compact cannot trade that register for a lower index. The
    /// other hooks cannot name an exact producer register.
    std::function<void(const StinkyInstruction& inst, const OperandValues& values,
                       std::vector<SSAValueID>& pinned)>
        pinToProducer;

    RuleKind kind() const;
};

/// Forced statuses, ignoring whatever gate the architecture applied. A testing
/// hatch like noVerify: a standalone run has no rocisa capabilities, so a
/// filecheck test needs a way to switch a rule on by name.
struct RuleOverrides {
    bool disableAll = false;            ///< Behave as if the chip had no rules.
    bool auditAll = false;              ///< Every rule to Audit.
    bool activateAll = false;           ///< Every rule to Active.
    std::vector<std::string> activate;  ///< These rules, by name, to Active.
    std::vector<std::string> disable;   ///< These rules, by name, to Off.
};

/// The rules one architecture imposes, as a value. No rules is an empty table,
/// which is the right answer for a chip nobody has written rules for -- so
/// there is no null to check anywhere.
class AllocationRules {
   public:
    AllocationRules() = default;

    /// Rules in declaration order. A row filling in more than one function, or
    /// none, is dropped and named in `problems()`; a table is data, so a
    /// mistake in it is reported rather than asserted.
    explicit AllocationRules(std::vector<AllocationRule> rules);

    bool empty() const {
        return rules_.empty();
    }

    /// Every rule, whatever its status. Reporting an Off rule rather than
    /// hiding it is what separates "rule present, capability unset" from "no
    /// rule": identical colourings, completely different fixes.
    std::span<const AllocationRule> all() const {
        return rules_;
    }

    /// Rows rejected by the constructor, if any. Empty in a correct table.
    std::span<const std::string> problems() const {
        return problems_;
    }

    // ---- Queries. Each walks the table in declaration order and considers
    // only Active rules, so the answer to "should anything be done about this"
    // is decided in exactly one place. A returned rule is always Active, which
    // is why callers need no status check of their own.

    /// First Active rule forbidding a \p width -wide \p regClass block at
    /// \p base; nullptr when none does. Declaration order decides which rule a
    /// diagnostic names, which is stable across builds.
    const AllocationRule* forbidsBase(RegType regClass, uint32_t base, uint32_t width) const;

    /// First Active rule under which \p inst clobbers early; nullptr when none.
    const AllocationRule* clobbersEarly(const StinkyInstruction& inst) const;

    /// Append what every Active overlap rule says of \p inst.
    void limitsOverlap(const StinkyInstruction& inst, const OperandValues& values,
                       OperandOverlap& overlap) const;

    /// Append the relations every Active rule requires.
    void addRelations(const Function& function, std::vector<TupleRun>& tupleRuns,
                      std::vector<AffinitySet>& affinitySets) const;

    /// Summed penalty from every Active preference. 0.0 when there are none.
    double baseCost(RegType regClass, uint32_t base, uint32_t width) const;

    /// Append the pairings every Active rule would like for \p inst, tagging
    /// each with the rule that asked so satisfiedBy() can find it again.
    void addPreferences(const StinkyInstruction& inst, const OperandValues& values,
                        std::vector<Preference>& preferences) const;

    /// Does \p a paired with \p b satisfy what \p preference asked for?
    ///
    /// False for a preference naming a rule that is no longer Active, so a
    /// colouring collected under one table cannot be scored against another.
    bool satisfiedBy(const Preference& preference, RegKey a, RegKey b) const;

    /// True when any Active rule has a cost, so a policy can keep plain
    /// first-fit -- and today's colouring -- on a chip with no preference.
    bool prices() const {
        return prices_;
    }

    /// True when any Active rule pairs values, for the same reason as prices().
    bool pairs() const {
        return pairs_;
    }

    /// True when any Active rule pins values to the producer's registers, so
    /// AllocationConstraints::build() can skip the walk on a chip with none.
    bool pins() const {
        return pins_;
    }

    /// True when any Active rule limits how an instruction's destinations
    /// overlap its sources (limitsOverlap), so the walks that apply such rules
    /// can be skipped on a chip with none.
    bool limitsOverlaps() const {
        return limitsOverlaps_;
    }

    /// Names \p overrides asks to activate and to disable at once. Refused for
    /// the same reason a misspelling is: whichever wins, one half of what was
    /// asked for happens silently, and a run that does nothing still passes.
    ///
    /// Static because it reads only the overrides. A contradiction is wrong
    /// whatever the chip declares.
    static std::vector<std::string> contradictoryNames(const RuleOverrides& overrides);

    /// Names in \p overrides this table does not declare. Checked separately so
    /// a misspelling is an error rather than a silent no-op: a test that
    /// enables nothing still passes, which is the worst way to find out.
    std::vector<std::string> unknownNames(const RuleOverrides& overrides) const;

    /// Names in \p overrides that this table tags with a matrix role. A matrix
    /// placement policy sets those rules itself, so naming one as well would
    /// leave one of the two requests silently undone.
    std::vector<std::string> matrixRuleNames(const RuleOverrides& overrides) const;

    /// True when some rule, whatever its status, carries \p role.
    bool hasRole(MatrixRole role) const;

    /// Apply \p overrides. Precedence is disableAll, then activation, then
    /// auditAll. Just mutation -- being a value is what makes this a few lines
    /// instead of a forwarding wrapper.
    void force(const RuleOverrides& overrides);

    /// Give every rule that carries \p role the status \p status, which is how
    /// a matrix placement policy chooses among the rules for placing matrix
    /// operands.
    void forceRole(MatrixRole role, RuleStatus status);

    /// One row per rule: name, kind, status, description.
    std::string toString() const;

   private:
    void refresh();

    std::vector<AllocationRule> rules_;
    std::vector<std::string> problems_;
    bool prices_ = false;
    bool pairs_ = false;
    bool pins_ = false;
    bool limitsOverlaps_ = false;
};

/// "off", "audit" or "active".
STINKYTOFU_EXPORT const char* ruleStatusName(RuleStatus status);

/// "placement", "interference", "overlap", "offset", "pin", "preference",
/// "pairing" or "empty".
STINKYTOFU_EXPORT const char* ruleKindName(RuleKind kind);

/// \p base with every early-clobber destination made live from its
/// instruction's 'u' point, so it overlaps the sources dying there and
/// PhysRegMatrix refuses to share a register between them; and with every
/// source an overlap rule says is read late made live at its instruction's
/// 'd' point, so it overlaps that instruction's destinations the same way.
///
/// Returns \p base unchanged when no clobbersEarly or limitsOverlap rule is
/// Active. Build this beside the pure intervals rather than in place of them:
/// widening raises peak pressure, and the shadow report presents that as a
/// property of the program.
STINKYTOFU_EXPORT SSALiveIntervals applyRuleWidening(const Function& function,
                                                     const SSALiveIntervals& base,
                                                     const AllocationRules& rules);

/// The same, with the sources read late taken from \p constraints, which
/// AllocationConstraints::build() made under \p rules, rather than asked of
/// the rules a second time.
STINKYTOFU_EXPORT SSALiveIntervals applyRuleWidening(const Function& function,
                                                     const SSALiveIntervals& base,
                                                     const AllocationRules& rules,
                                                     const AllocationConstraints& constraints);

/// One message per place \p coloring already violates a rule of \p rules,
/// whatever that rule's status. Empty when nothing does.
///
/// The pre-flight check a hard rule needs before it can be promoted: run it
/// over the producer's own colouring, and if it fires, the finding is about the
/// input rather than the allocator.
STINKYTOFU_EXPORT std::vector<std::string> auditRules(const Function& function,
                                                      const AllocationResult& coloring,
                                                      const AllocationRules& rules);

}  // namespace stinkytofu
