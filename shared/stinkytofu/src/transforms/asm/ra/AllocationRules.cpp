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
#include "stinkytofu/transforms/asm/ra/AllocationRules.hpp"

#include <algorithm>
#include <sstream>
#include <utility>
#include <vector>

#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/hardware/GfxIsa.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/ssa/SSAOperandUnits.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/support/Casting.hpp"

namespace stinkytofu {
namespace {

std::string valueName(SSAValueID id) {
    return "%" + std::to_string(id);
}

std::string mnemonicOf(const StinkyInstruction& instruction) {
    const HwInstDesc* desc = instruction.getHwInstDesc();
    if (desc == nullptr || desc->mnemonic == nullptr) return "an instruction";
    return desc->mnemonic;
}

/// Every SSA result of \p instruction, skipping holes.
void forEachResult(const StinkyInstruction& instruction, auto&& fn) {
    for (size_t result = 0; result < instruction.getNumSSAResults(); ++result) {
        const StinkySSAValue* value = instruction.getSSAResult(result);
        if (value != nullptr) fn(value->valueId());
    }
}

/// Every SSA operand of \p instruction, skipping holes.
void forEachOperand(const StinkyInstruction& instruction, auto&& fn) {
    for (size_t operand = 0; operand < instruction.getNumSSAOperands(); ++operand) {
        const StinkySSAValue* value = instruction.getSSAOperandValue(operand);
        if (value != nullptr) fn(value->valueId());
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// AllocationRule
// ---------------------------------------------------------------------------

RuleKind AllocationRule::kind() const {
    // satisfiedBy is deliberately not counted. It judges what addPreferences
    // collected rather than collecting anything itself, so counting it would
    // make every pairing rule look like two rules at once.
    const int filled = static_cast<int>(static_cast<bool>(forbidsBase)) +
                       static_cast<int>(static_cast<bool>(clobbersEarly)) +
                       static_cast<int>(static_cast<bool>(limitsOverlap)) +
                       static_cast<int>(static_cast<bool>(addRelations)) +
                       static_cast<int>(static_cast<bool>(baseCost)) +
                       static_cast<int>(static_cast<bool>(addPreferences)) +
                       static_cast<int>(static_cast<bool>(pinToProducer));
    if (filled != 1) return RuleKind::Empty;
    if (forbidsBase) return RuleKind::Placement;
    if (clobbersEarly) return RuleKind::Interference;
    if (limitsOverlap) return RuleKind::Overlap;
    if (addRelations) return RuleKind::Offset;
    if (addPreferences) return RuleKind::Pairing;
    if (pinToProducer) return RuleKind::Pin;
    return RuleKind::Preference;
}

const char* ruleStatusName(RuleStatus status) {
    switch (status) {
        case RuleStatus::Off:
            return "off";
        case RuleStatus::Audit:
            return "audit";
        case RuleStatus::Active:
            return "active";
    }
    return "off";
}

const char* ruleKindName(RuleKind kind) {
    switch (kind) {
        case RuleKind::Empty:
            return "empty";
        case RuleKind::Placement:
            return "placement";
        case RuleKind::Interference:
            return "interference";
        case RuleKind::Overlap:
            return "overlap";
        case RuleKind::Offset:
            return "offset";
        case RuleKind::Pin:
            return "pin";
        case RuleKind::Preference:
            return "preference";
        case RuleKind::Pairing:
            return "pairing";
    }
    return "empty";
}

// ---------------------------------------------------------------------------
// AllocationRules
// ---------------------------------------------------------------------------

AllocationRules::AllocationRules(std::vector<AllocationRule> rules) : rules_(std::move(rules)) {
    // A row that fills in no function, or more than one, is a table mistake
    // rather than a hardware fact. Dropping and naming it beats asserting: the
    // rest of the chip's rules still work, and the report says what went wrong.
    std::vector<AllocationRule> kept;
    kept.reserve(rules_.size());
    for (AllocationRule& rule : rules_) {
        if (rule.kind() == RuleKind::Empty) {
            problems_.push_back(
                "rule " + std::string(rule.name) +
                " fills in none or several of forbidsBase, clobbersEarly, limitsOverlap, "
                "addRelations, baseCost, addPreferences, pinToProducer; exactly one is "
                "required" +
                // satisfiedBy is the easiest one to fill in alone, and it is
                // not on the list above, so the message would otherwise name
                // nothing the author actually wrote.
                (rule.satisfiedBy ? " (satisfiedBy is the companion to addPreferences, not a"
                                    " rule of its own)"
                                  : ""));
            continue;
        }
        // A pairing rule that cannot judge its own pairs would collect them and
        // then score nothing, which is the believed-enabled-and-inert failure
        // the rest of these checks exist to catch.
        if ((rule.kind() == RuleKind::Pairing) != static_cast<bool>(rule.satisfiedBy)) {
            problems_.push_back("rule " + std::string(rule.name) +
                                " must fill in satisfiedBy exactly when it fills in "
                                "addPreferences; one without the other does nothing");
            continue;
        }
        const bool soft = rule.kind() == RuleKind::Preference || rule.kind() == RuleKind::Pairing;
        if (soft && rule.status == RuleStatus::Audit) {
            // Audit asks "does the input already violate this", which presumes a
            // violation. A preference has none, so Audit here would be silently
            // inert -- how a rule ends up believed-enabled and doing nothing.
            problems_.push_back("rule " + std::string(rule.name) +
                                " is a soft rule, which has no Audit state");
            rule.status = RuleStatus::Off;
        }
        kept.push_back(std::move(rule));
    }
    rules_ = std::move(kept);
    refresh();
}

void AllocationRules::refresh() {
    prices_ = std::any_of(rules_.begin(), rules_.end(), [](const AllocationRule& rule) {
        return rule.status == RuleStatus::Active && static_cast<bool>(rule.baseCost);
    });
    pairs_ = std::any_of(rules_.begin(), rules_.end(), [](const AllocationRule& rule) {
        return rule.status == RuleStatus::Active && static_cast<bool>(rule.addPreferences);
    });
    pins_ = std::any_of(rules_.begin(), rules_.end(), [](const AllocationRule& rule) {
        return rule.status == RuleStatus::Active && static_cast<bool>(rule.pinToProducer);
    });
    limitsOverlaps_ = std::any_of(rules_.begin(), rules_.end(), [](const AllocationRule& rule) {
        return rule.status == RuleStatus::Active && static_cast<bool>(rule.limitsOverlap);
    });
}

void AllocationRules::addPreferences(const StinkyInstruction& inst, const OperandValues& values,
                                     std::vector<Preference>& preferences) const {
    for (size_t index = 0; index < rules_.size(); ++index) {
        const AllocationRule& rule = rules_[index];
        if (rule.status != RuleStatus::Active || !rule.addPreferences) continue;

        // Tagged here rather than by the rule, so a rule cannot name the wrong
        // row and have its pairs judged by somebody else's predicate.
        const size_t before = preferences.size();
        rule.addPreferences(inst, values, preferences);
        for (size_t i = before; i < preferences.size(); ++i) preferences[i].rule = index;
    }
}

bool AllocationRules::satisfiedBy(const Preference& preference, RegKey a, RegKey b) const {
    if (preference.rule >= rules_.size()) return false;
    const AllocationRule& rule = rules_[preference.rule];
    if (rule.status != RuleStatus::Active || !rule.satisfiedBy) return false;
    return rule.satisfiedBy(a, b);
}

const AllocationRule* AllocationRules::forbidsBase(RegType regClass, uint32_t base,
                                                   uint32_t width) const {
    for (const AllocationRule& rule : rules_) {
        if (rule.status != RuleStatus::Active || !rule.forbidsBase) continue;
        if (rule.forbidsBase(regClass, base, width)) return &rule;
    }
    return nullptr;
}

const AllocationRule* AllocationRules::clobbersEarly(const StinkyInstruction& inst) const {
    for (const AllocationRule& rule : rules_) {
        if (rule.status != RuleStatus::Active || !rule.clobbersEarly) continue;
        if (rule.clobbersEarly(inst)) return &rule;
    }
    return nullptr;
}

void AllocationRules::limitsOverlap(const StinkyInstruction& inst, const OperandValues& values,
                                    OperandOverlap& overlap) const {
    for (const AllocationRule& rule : rules_) {
        if (rule.status != RuleStatus::Active || !rule.limitsOverlap) continue;
        rule.limitsOverlap(inst, values, overlap);
    }
}

void AllocationRules::addRelations(const Function& function, std::vector<TupleRun>& tupleRuns,
                                   std::vector<AffinitySet>& affinitySets) const {
    for (const AllocationRule& rule : rules_) {
        if (rule.status != RuleStatus::Active || !rule.addRelations) continue;
        // Tagged here rather than by the rule, as pins and preferences are.
        const size_t before = affinitySets.size();
        rule.addRelations(function, tupleRuns, affinitySets);
        for (size_t i = before; i < affinitySets.size(); ++i) {
            affinitySets[i].origin = AffinitySet::Origin::Rule;
            affinitySets[i].rule = rule.name;
        }
    }
}

double AllocationRules::baseCost(RegType regClass, uint32_t base, uint32_t width) const {
    double total = 0.0;
    for (const AllocationRule& rule : rules_) {
        if (rule.status != RuleStatus::Active || !rule.baseCost) continue;
        total += rule.baseCost(regClass, base, width);
    }
    return total;
}

std::vector<std::string> AllocationRules::unknownNames(const RuleOverrides& overrides) const {
    std::vector<std::string> unknown;
    for (const std::vector<std::string>* named : {&overrides.activate, &overrides.disable}) {
        for (const std::string& wanted : *named) {
            const bool found =
                std::any_of(rules_.begin(), rules_.end(),
                            [&wanted](const AllocationRule& rule) { return rule.name == wanted; });
            if (!found) unknown.push_back(wanted);
        }
    }
    return unknown;
}

std::vector<std::string> AllocationRules::matrixRuleNames(const RuleOverrides& overrides) const {
    std::vector<std::string> named;
    for (const std::vector<std::string>* listed : {&overrides.activate, &overrides.disable}) {
        for (const std::string& wanted : *listed) {
            const bool tagged =
                std::any_of(rules_.begin(), rules_.end(), [&wanted](const AllocationRule& rule) {
                    return rule.name == wanted && rule.role != MatrixRole::None;
                });
            if (tagged) named.push_back(wanted);
        }
    }
    return named;
}

bool AllocationRules::hasRole(MatrixRole role) const {
    return std::any_of(rules_.begin(), rules_.end(),
                       [role](const AllocationRule& rule) { return rule.role == role; });
}

std::vector<std::string> AllocationRules::contradictoryNames(const RuleOverrides& overrides) {
    std::vector<std::string> both;
    for (const std::string& wanted : overrides.activate) {
        if (std::find(overrides.disable.begin(), overrides.disable.end(), wanted) !=
            overrides.disable.end())
            both.push_back(wanted);
    }
    return both;
}

void AllocationRules::force(const RuleOverrides& overrides) {
    if (overrides.disableAll) {
        rules_.clear();
        refresh();
        return;
    }
    for (AllocationRule& rule : rules_) {
        // Disable wins, so "everything on except this one" does what it says.
        // Naming a rule in both lists is a mistake rather than a shorthand;
        // contradictoryNames() is what refuses it, before anything gets here.
        if (std::find(overrides.disable.begin(), overrides.disable.end(), rule.name) !=
            overrides.disable.end()) {
            rule.status = RuleStatus::Off;
            continue;
        }
        const bool named = std::find(overrides.activate.begin(), overrides.activate.end(),
                                     rule.name) != overrides.activate.end();
        if (overrides.activateAll || named) {
            rule.status = RuleStatus::Active;
        } else if (overrides.auditAll && rule.kind() != RuleKind::Preference) {
            rule.status = RuleStatus::Audit;
        }
    }
    refresh();
}

void AllocationRules::forceRole(MatrixRole role, RuleStatus status) {
    for (AllocationRule& rule : rules_) {
        if (rule.role == role) rule.status = status;
    }
    refresh();
}

std::string AllocationRules::toString() const {
    std::ostringstream out;
    out << "rules=" << rules_.size() << '\n';
    for (const AllocationRule& rule : rules_) {
        out << rule.name << ' ' << ruleKindName(rule.kind()) << ' ' << ruleStatusName(rule.status)
            << ": " << rule.description << '\n';
    }
    for (const std::string& problem : problems_) out << "problem: " << problem << '\n';
    return out.str();
}

// ---------------------------------------------------------------------------
// Applying rules
// ---------------------------------------------------------------------------

namespace {

/// Calls \p callback with each instruction of \p function that carries attached
/// SSA, and the values behind its operands, in program order.
template <typename Callback>
void forEachInstructionWithValues(const Function& function, Callback&& callback) {
    const RegClassSet& lifted = function.ssaArena().liftedClasses();
    for (const BasicBlock& block : function) {
        for (const IRBase& ir : block) {
            const auto* instruction = dyn_cast<StinkyInstruction>(&ir);
            if (instruction == nullptr || !instruction->hasAttachedSSA()) continue;
            const OperandGroups groups = operandGroupsOf(*instruction, lifted);
            callback(*instruction, operandValuesOf(groups));
        }
    }
}

/// Each result of an instruction a clobbersEarly rule names, live from where
/// the instruction reads.
std::vector<std::pair<SSAValueID, SlotIndex>> earlyStarts(const Function& function,
                                                          const SSASlotIndexes& slots,
                                                          const AllocationRules& rules) {
    std::vector<std::pair<SSAValueID, SlotIndex>> earliest;
    for (const BasicBlock& block : function) {
        for (const IRBase& ir : block) {
            const auto* instruction = dyn_cast<StinkyInstruction>(&ir);
            if (instruction == nullptr || !instruction->hasAttachedSSA()) continue;
            if (rules.clobbersEarly(*instruction) == nullptr) continue;
            const SlotIndex use = slots.useSlot(instruction);
            if (use == SSASlotIndexes::kInvalidSlot) continue;
            forEachResult(*instruction, [&](SSAValueID id) { earliest.emplace_back(id, use); });
        }
    }
    return earliest;
}

}  // namespace

SSALiveIntervals applyRuleWidening(const Function& function, const SSALiveIntervals& base,
                                   const AllocationRules& rules) {
    if (!function.hasAttachedSSA() || rules.empty()) return base;

    // The other half of an overlap rule, its ties, is collected by
    // AllocationConstraints::build().
    const SSASlotIndexes& slots = base.slots();
    std::vector<std::pair<SSAValueID, SlotIndex>> readLate;
    if (rules.limitsOverlaps()) {
        forEachInstructionWithValues(
            function, [&](const StinkyInstruction& instruction, const OperandValues& values) {
                const SlotIndex def = slots.defSlot(&instruction);
                if (def == SSASlotIndexes::kInvalidSlot) return;
                OperandOverlap overlap;
                rules.limitsOverlap(instruction, values, overlap);
                for (const SSAValueID id : overlap.readLate) readLate.emplace_back(id, def);
            });
    }
    return SSALiveIntervals::widened(base, earlyStarts(function, slots, rules), readLate);
}

SSALiveIntervals applyRuleWidening(const Function& function, const SSALiveIntervals& base,
                                   const AllocationRules& rules,
                                   const AllocationConstraints& constraints) {
    if (!function.hasAttachedSSA() || rules.empty()) return base;

    const SSASlotIndexes& slots = base.slots();
    std::vector<std::pair<SSAValueID, SlotIndex>> readLate;
    for (const auto& [instruction, id] : constraints.readLate()) {
        const SlotIndex def = slots.defSlot(instruction);
        if (def != SSASlotIndexes::kInvalidSlot) readLate.emplace_back(id, def);
    }
    return SSALiveIntervals::widened(base, earlyStarts(function, slots, rules), readLate);
}

std::vector<std::string> auditRules(const Function& function, const AllocationResult& coloring,
                                    const AllocationRules& rules) {
    std::vector<std::string> findings;
    if (!function.hasAttachedSSA() || rules.empty()) return findings;

    const std::string prefix = "@" + function.getName() + ": rule ";
    auto report = [&](const AllocationRule& rule, const std::string& detail) {
        findings.push_back(prefix + std::string(rule.name) + ": " + detail + " (" +
                           std::string(rule.description) + ")");
    };

    // Audit ignores status on purpose: the question is whether the input already
    // breaks a rule, which is exactly what you want answered *before* turning
    // it on. Each rule is evaluated separately, so one Off rule cannot mask
    // another's finding.
    for (const AllocationRule& rule : rules.all()) {
        switch (rule.kind()) {
            case RuleKind::Placement: {
                // Per value, at its own width: the blocks a placement rule really
                // sees are built by the allocator, and a colouring alone cannot
                // show which values it would have tied together.
                for (StinkySSAValue* value : function.ssaArena().values()) {
                    if (value == nullptr) continue;
                    const SSAValueID id = value->valueId();
                    if (!coloring.isAssigned(id)) continue;
                    const RegKey physical = coloring.assignmentOf(id);
                    const uint32_t width =
                        value->type().dwordWidth == 0 ? 1 : value->type().dwordWidth;
                    if (rule.forbidsBase(physical.type, physical.idx, width)) {
                        report(rule, valueName(id) + " is " + regKeyToString(physical));
                    }
                }
                break;
            }
            case RuleKind::Offset: {
                std::vector<TupleRun> runs;
                std::vector<AffinitySet> sets;
                rule.addRelations(function, runs, sets);
                for (const TupleRun& run : runs) {
                    if (run.units.size() < 2 || !coloring.isAssigned(run.units.front())) continue;
                    const RegKey first = coloring.assignmentOf(run.units.front());
                    for (size_t unit = 1; unit < run.units.size(); ++unit) {
                        const SSAValueID id = run.units[unit];
                        if (!coloring.isAssigned(id)) continue;
                        const RegKey physical = coloring.assignmentOf(id);
                        if (physical.type == first.type && physical.idx == first.idx + unit)
                            continue;
                        report(rule, valueName(id) + " is " + regKeyToString(physical) +
                                         " but must sit " + std::to_string(unit) + " after " +
                                         regKeyToString(first));
                        break;
                    }
                }
                for (const AffinitySet& set : sets) {
                    if (set.members.size() < 2 || !coloring.isAssigned(set.members.front()))
                        continue;
                    const RegKey first = coloring.assignmentOf(set.members.front());
                    for (size_t i = 1; i < set.members.size(); ++i) {
                        const SSAValueID id = set.members[i];
                        if (!coloring.isAssigned(id)) continue;
                        if (coloring.assignmentOf(id) == first) continue;
                        report(rule, valueName(id) + " is " +
                                         regKeyToString(coloring.assignmentOf(id)) +
                                         " but must share " + regKeyToString(first));
                        break;
                    }
                }
                break;
            }
            case RuleKind::Interference: {
                for (const BasicBlock& block : function) {
                    for (const IRBase& ir : block) {
                        const auto* instruction = dyn_cast<StinkyInstruction>(&ir);
                        if (instruction == nullptr || !instruction->hasAttachedSSA()) continue;
                        if (!rule.clobbersEarly(*instruction)) continue;

                        forEachResult(*instruction, [&](SSAValueID dest) {
                            if (!coloring.isAssigned(dest)) return;
                            const RegKey destReg = coloring.assignmentOf(dest);
                            forEachOperand(*instruction, [&](SSAValueID src) {
                                if (src == dest || !coloring.isAssigned(src)) return;
                                if (coloring.assignmentOf(src) != destReg) return;
                                report(rule, valueName(dest) + " and " + valueName(src) +
                                                 " share " + regKeyToString(destReg) + " across " +
                                                 mnemonicOf(*instruction));
                            });
                        });
                    }
                }
                break;
            }
            case RuleKind::Overlap: {
                forEachInstructionWithValues(function, [&](const StinkyInstruction& instruction,
                                                           const OperandValues& values) {
                    OperandOverlap overlap;
                    rule.limitsOverlap(instruction, values, overlap);
                    for (const SSAValueID src : overlap.readLate) {
                        if (!coloring.isAssigned(src)) continue;
                        const RegKey srcReg = coloring.assignmentOf(src);
                        forEachResult(instruction, [&](SSAValueID dest) {
                            if (!coloring.isAssigned(dest)) return;
                            if (coloring.assignmentOf(dest) != srcReg) return;
                            report(rule, valueName(dest) + " and " + valueName(src) + " share " +
                                             regKeyToString(srcReg) + " across " +
                                             mnemonicOf(instruction) + ", which reads " +
                                             valueName(src) + " after it starts writing");
                        });
                    }
                    for (const auto& [dest, src] : overlap.inPlace) {
                        if (!coloring.isAssigned(dest) || !coloring.isAssigned(src)) continue;
                        if (coloring.assignmentOf(dest) == coloring.assignmentOf(src)) continue;
                        report(rule, valueName(dest) + " is " +
                                         regKeyToString(coloring.assignmentOf(dest)) + " but " +
                                         mnemonicOf(instruction) + " writes it over " +
                                         valueName(src) + " on " +
                                         regKeyToString(coloring.assignmentOf(src)));
                    }
                });
                break;
            }
            case RuleKind::Pin: {
                if (!rule.pinToProducer) break;
                forEachInstructionWithValues(function, [&](const StinkyInstruction& instruction,
                                                           const OperandValues& values) {
                    std::vector<SSAValueID> pinned;
                    rule.pinToProducer(instruction, values, pinned);
                    for (const SSAValueID id : pinned) {
                        if (id == kInvalidSSAValueID || !coloring.isAssigned(id)) continue;
                        const StinkySSAValue* value = function.ssaArena().get(id);
                        if (value == nullptr || !value->hasPhysicalBinding()) continue;
                        const StinkySSAValue::PhysicalBinding& binding = value->physical();
                        const RegKey producer{binding.type, binding.idx, RegHalf::NONE};
                        const RegKey physical = coloring.assignmentOf(id);
                        if (physical == producer) continue;
                        report(rule, valueName(id) + " is " + regKeyToString(physical) +
                                         " but the producer placed it at " +
                                         regKeyToString(producer));
                    }
                });
                break;
            }
            case RuleKind::Preference:
            case RuleKind::Pairing:
                // Nothing to report for either soft kind: an unpaid preference
                // produces a working kernel that is merely slower, which the
                // shadow report already measures end to end.
                break;
            case RuleKind::Empty:
                break;
        }
    }

    return findings;
}

}  // namespace stinkytofu
