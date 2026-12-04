// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/ra/RegisterAllocationPass.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/asm/ssa/SSALiveIntervals.hpp"
#include "stinkytofu/analysis/controlflow/Dominance.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/AsmTargetRegisters.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/support/OptimizationRemark.hpp"
#include "stinkytofu/support/PassArguments.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationConstraints.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRules.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRulesRegistry.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationScope.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationVerifier.hpp"
#include "stinkytofu/transforms/asm/ra/AllocatorRegistry.hpp"
#include "stinkytofu/transforms/asm/ra/LegacyColoring.hpp"
#include "stinkytofu/transforms/asm/ra/LiveRangeSplit.hpp"
#include "stinkytofu/transforms/asm/ra/LoopPressure.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterAllocationConfig.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterSymbolSync.hpp"
#include "stinkytofu/transforms/asm/ra/VgprMsbPrediction.hpp"
#include "stinkytofu/transforms/asm/ra/VgprMsbStreamModel.hpp"
#include "stinkytofu/transforms/asm/ssa/LiftAsmRegistersToSSAPass.hpp"
#include "stinkytofu/transforms/asm/ssa/SSADestruction.hpp"

#define DEBUG_TYPE "RegisterAllocationPass"

namespace stinkytofu {
namespace {

constexpr const char* kPassName = "RegisterAllocation";

/// The remark every "register allocation did not run" ends in, whoever decides it.
void missed(const PassContext& passCtx, const std::string& message) {
    emitRemark(passCtx, {OptimizationRemark::Kind::Missed, kPassName, "NotAllocated", message});
}

const BasicBlock* findExcludedBlock(const Function& func, const PassContext& passCtx) {
    for (const BasicBlock& bb : func) {
        if (!passCtx.shouldProcessBasicBlock(bb)) return &bb;
    }
    return nullptr;
}

const BasicBlock* findBlockByLabel(const Function& function, std::string label) {
    if (!label.empty() && label.front() == '^') label.erase(label.begin());
    for (const BasicBlock& bb : function) {
        if (bb.getLabel() == label) return &bb;
    }
    return nullptr;
}

/// Peak simultaneously live DWORDs in \p regClass over slots [0, \p cut).
uint32_t peakPressureUpTo(const SSALiveIntervals& intervals, RegType regClass, SlotIndex cut) {
    const std::vector<uint32_t> live = intervals.pressureProfile(regClass);
    const auto end = live.begin() + std::min<size_t>(cut, live.size());
    return end == live.begin() ? 0 : *std::max_element(live.begin(), end);
}

/// Highest index \p result hands out in \p regClass, or 0 when it uses none.
/// One past this is the count a resource descriptor would have to declare.
uint32_t highestIndex(const AllocationResult& result, RegType regClass) {
    uint32_t highest = 0;
    for (SSAValueID id = 1; id <= result.valueCount(); ++id) {
        if (!result.isAssigned(id)) continue;
        const RegKey physical = result.assignmentOf(id);
        if (physical.type == regClass) highest = std::max(highest, physical.idx);
    }
    return highest;
}

std::string wavesOf(GfxArchID arch, uint32_t vgprs) {
    const int waves = getWavesPerSimd(arch, static_cast<int>(vgprs));
    return waves == std::numeric_limits<int>::max() ? "n/a" : std::to_string(waves);
}

/// How many values carry an index ceiling, and the tightest one.
///
/// The Allocate counterpart of the held-range list: same constraint, but it
/// reaches the allocator as a limit per value rather than as frozen registers,
/// so there are no ranges to name and the report counts instead.
struct CappedValues {
    size_t count = 0;
    uint32_t ceiling = 0;
};

CappedValues cappedValuesOf(const Function& function, const AllocationConstraints& constraints) {
    constexpr uint32_t kNoLimit = std::numeric_limits<uint32_t>::max();
    CappedValues capped;
    const size_t valueCount = function.ssaArena().valueCount();
    for (size_t id = 1; id <= valueCount; ++id) {
        const uint32_t ceiling = constraints.maxIndexFor(static_cast<SSAValueID>(id));
        if (ceiling == kNoLimit) continue;
        if (capped.count == 0 || ceiling < capped.ceiling) capped.ceiling = ceiling;
        ++capped.count;
    }
    return capped;
}

/// Why a pairing rule did not get what it asked for.
///
/// A soft rule stays silent when it loses. A bare count therefore cannot say
/// whether the register was unavailable, or whether placement simply did not
/// take it. The two need different fixes -- shorter live ranges for the first,
/// better placement for the second -- and the final colouring tells them
/// apart.
///
/// The two counts differ in how sure they are. `blocked` is certain: a third
/// value sits on the register across this value's whole range, so no order of
/// placement could have paired them. `missed` is an upper bound: the register
/// was free for this one value, but a value moves together with the block it
/// is tied to, and this report does not see blocks. Read `missed` as how much
/// is worth investigating.
struct UnmetPreferences {
    size_t blocked = 0;  ///< A third value holds the partner's register.
    size_t missed = 0;   ///< It was free, and was not used.
};

/// Which values sit on each register. Built once, so the question above costs
/// a lookup instead of a scan over every value per preference.
///
/// One register per value, which is how the allocator binds them. The lift
/// makes one SSA value per DWORD, so a tuple is a run of values rather than
/// one wide value.
using RegOccupants = RegKeyMap<std::vector<SSAValueID>>;

RegOccupants occupantsOf(const AllocationResult& coloured) {
    RegOccupants occupants;
    for (SSAValueID id = 1; id <= coloured.valueCount(); ++id) {
        if (!coloured.isAssigned(id)) continue;
        occupants[coloured.assignmentOf(id)].push_back(id);
    }
    return occupants;
}

/// Could \p mover have taken \p reg, given where everything else ended up?
///
/// Asks what placement asks, in the same order: first whether the register is
/// off limits, then whether anything else is on it. \p partner is left out
/// because sharing with it is the whole point. Counting the partner as a
/// neighbour would report every pair as impossible.
bool couldHaveTaken(RegKey reg, SSAValueID mover, SSAValueID partner,
                    const SSALiveIntervals& intervals, const AllocationConstraints& constraints,
                    const AllocationScope& scope, const AsmTargetRegisters& target,
                    const AllocationRules& rules, const RegOccupants& occupants) {
    if (reg.idx > constraints.maxIndexFor(mover)) return false;
    if (!target.isAllocatable(reg.type, reg.idx)) return false;
    // A held register accepts only the value that was lifted from it, which is
    // the rule reachableAt applies during placement.
    if (scope.isPinnedRegister(reg.type, reg.idx)) {
        const std::optional<RegKey> hint = constraints.hintFor(mover);
        if (!hint.has_value() || *hint != reg) return false;
    }
    if (rules.forbidsBase(reg.type, reg.idx, /*width=*/1) != nullptr) return false;

    const auto found = occupants.find(reg);
    if (found == occupants.end()) return true;
    const LiveRange& range = intervals.rangeOf(mover);
    for (const SSAValueID resident : found->second) {
        if (resident == mover || resident == partner) continue;
        if (intervals.rangeOf(resident).overlaps(range)) return false;
    }
    return true;
}

/// How the colouring treated operands that cannot name a bank.
struct UnbankableChoice {
    /// The registers held, or empty when the operands were allocated.
    std::span<const AllocationScope::HeldRange> held;
    /// Auto chose the treatment by trying, rather than being told.
    bool automatic = false;
    /// Why holding them was refused, when Auto went on to allocate them.
    std::string holdRefusal;
};

/// What the report says about how matrix operands were placed. Empty at the
/// default, which places them by the pin without being asked to choose.
struct MatrixNote {
    /// "shape" or "accumulators", or under auto "auto shape" or "auto pin".
    std::string placement;
    /// Why placing by shape was refused, when auto went on to the pin.
    std::string shapeRefusal;
};

/// \p message, which may run over several lines, with its later lines indented
/// one step further, for quoting it inside a line that is itself indented.
std::string nested(const std::string& message) {
    std::string text;
    for (const char c : message) {
        text += c;
        if (c == '\n') text += "  ";
    }
    return text;
}

/// The architecture \p function is built for.
GfxArchID archOf(const Function& function) {
    const std::array<int, 3>& isa = function.getGemmTileConfig().arch;
    return getGfxArchID(static_cast<uint32_t>(isa[0]), static_cast<uint32_t>(isa[1]),
                        static_cast<uint32_t>(isa[2]));
}

/// The refusals of attempts named \p names, \p function's, as one: a single
/// refusal as it is, several under \p header, each on a line of its own after
/// its attempt's name, with its own lines indented one step further.
std::string refusedEach(const Function& function, const std::string& header,
                        const std::vector<std::string>& names,
                        const std::vector<std::string>& refusals) {
    if (refusals.size() == 1) return refusals.front();
    std::string message = "@" + function.getName() + ": " + header;
    for (size_t i = 0; i < refusals.size(); ++i)
        message += "\n  " + names[i] + ": " + nested(withoutFunctionName(function, refusals[i]));
    return message;
}

/// \p loops with those that share a header made one, whose body is all of
/// theirs, in the order the headers first appear. detectLoops finds a loop
/// per back edge, so a header with two latches heads two, and a report that
/// names loops by header would name it twice.
std::vector<Loop> loopsByHeader(const std::vector<Loop>& loops) {
    std::vector<Loop> merged;
    for (const Loop& loop : loops) {
        const auto same = std::find_if(merged.begin(), merged.end(), [&loop](const Loop& m) {
            return m.headerBB == loop.headerBB;
        });
        if (same == merged.end()) {
            merged.push_back(loop);
            continue;
        }
        for (BasicBlock* bb : loop.bodyBBs) {
            if (!same->contains(bb)) same->bodyBBs.push_back(bb);
        }
    }
    return merged;
}

/// "n/a" for a loop whose count could not be predicted, the count otherwise.
std::string switchCountText(const std::optional<uint32_t>& switches) {
    return switches.has_value() ? std::to_string(*switches) : "n/a";
}

/// A line per loop: what fills its VGPRs where it peaks, then the waves \p vgprs
/// registers run and how far that peak, or the kernel's outside the loop, is
/// from one wave more.
///
/// No colouring goes below a loop's peak, so the kinds say which values a lower
/// register count would have to lose; see
/// docs/developer/register-allocation.md section 12.1. They are measured on
/// the program's own \p intervals. The rules can widen ranges past that peak,
/// so how far it is from a wave more is measured on \p ruleIntervals, and the
/// line names the widened peak where it is higher.
std::string loopPressureLines(const Function& function, const SSALiveIntervals& intervals,
                              const SSALiveIntervals& ruleIntervals, const std::vector<Loop>& loops,
                              GfxArchID arch, uint32_t vgprs) {
    const int waves = getWavesPerSimd(arch, static_cast<int>(vgprs));
    const bool occupancy = waves != std::numeric_limits<int>::max();
    const std::optional<int> next =
        occupancy ? getMaxVgprsForWaves(arch, waves + 1) : std::optional<int>();
    const uint32_t kernelPeak = ruleIntervals.peakPressure(RegType::V);
    const std::vector<LoopPressure> program = measureLoopPressure(function, intervals, loops);
    const std::vector<LoopPressure> widened =
        &ruleIntervals == &intervals ? program
                                     : measureLoopPressure(function, ruleIntervals, loops);
    std::string text;
    for (size_t index = 0; index < program.size(); ++index) {
        const LoopPressure& loop = program[index];
        const uint32_t peak = std::max(loop.peak, widened[index].peak);
        // Named as msb[...] names a loop, without the caret, so the line cannot
        // pass for the block's label in a test that looks for one.
        text += "\n  pressure[" + loop.loop->headerBB->getLabel() + "]: peak " +
                std::to_string(loop.peak) + " (";
        for (size_t kind = 0; kind < kPressureKindCount; ++kind) {
            if (kind != 0) text += ", ";
            text += std::string(pressureKindName(static_cast<PressureKind>(kind))) + " " +
                    std::to_string(loop.byKind[kind]);
        }
        text += ")";
        if (peak > loop.peak) text += ", " + std::to_string(peak) + " as the rules widen it";
        if (!occupancy) continue;
        text += ", " + std::to_string(waves) + (waves == 1 ? " wave" : " waves");
        if (!next.has_value()) {
            text += ", at the wave limit";
            continue;
        }
        const uint32_t limit = static_cast<uint32_t>(*next);
        text +=
            ", " + std::to_string(waves + 1) + " waves at " + std::to_string(limit) + " VGPRs: ";
        // A peak above this loop's is outside it, and blocks the wave as well.
        if (peak > limit)
            text += std::to_string(peak - limit) + " over";
        else if (kernelPeak > limit)
            text +=
                "fits here, but the kernel peaks at " + std::to_string(kernelPeak) + " elsewhere";
        else
            text += "fits";
    }
    return text;
}

/// One line per kernel comparing a colouring against the producer's: what it
/// would cost, next to the pressure floor it could not go below.
std::string shadowReport(const Function& function, const AllocationResult& coloured,
                         const SSALiveIntervals& intervals, const SSALiveIntervals& ruleIntervals,
                         const AllocationConstraints& constraints, const AllocationScope& scope,
                         const AllocationRules& rules, const AsmTargetRegisters& target,
                         const UnbankableChoice& unbankable, const char* allocator,
                         const std::vector<Loop>& backEdgeLoops, const AsmCapsConfig& caps,
                         const MatrixNote& matrix, const PlanOutcome& plan) {
    // A line or entry per loop, named by its header.
    const std::vector<Loop> loops = loopsByHeader(backEdgeLoops);
    const AllocationResult producer = createLegacyColoring(function);
    const GfxArchID arch = archOf(function);

    std::string text = "@" + function.getName() + ": " + allocator +
                       " shadow: values=" + std::to_string(coloured.valueCount());
    for (const auto& [regClass, peak] : intervals.peakPressure()) {
        const uint32_t was = highestIndex(producer, regClass);
        const uint32_t now = highestIndex(coloured, regClass);
        text += " " + regTypeToString(regClass) + "[peak=" + std::to_string(peak) +
                " highest=" + std::to_string(was) + "->" + std::to_string(now);
        if (const std::optional<SlotIndex> cut = scope.regionCut()) {
            text += " regionPeak=" + std::to_string(peakPressureUpTo(intervals, regClass, *cut));
        }
        // Occupancy is a VGPR question on this target, and it moves in granule
        // steps, so a lower index need not buy a wave.
        if (regClass == RegType::V)
            text += " waves=" + wavesOf(arch, was + 1) + "->" + wavesOf(arch, now + 1);
        text += "]";
    }
    // What each loop will pay in s_set_vgpr_msb, producer first. Where the
    // allocator puts a value decides the bank word every instruction needs, so
    // this is a cost of the colouring like the high-water mark is -- one that
    // otherwise shows only in the final asm. Only on a target that selects banks
    // this way, so every other report stays byte-identical, and only loops that
    // pay something, since a straight-line block is counted once per kernel.
    // Counted by the pass's own policy, so ignoring unused slots shows here too.
    if (caps.vgprMsbMode != VgprMsbMode::None && !loops.empty()) {
        const uint32_t vgprs = target.indexCount(RegType::V);
        const VgprMsbPolicy policy = vgprMsbPolicyOf(caps);
        // The producer wrote no split copy, and destruction erases the ones
        // the colouring gives one register.
        const std::vector<LoopVgprMsbSwitches> before = predictLoopVgprMsbSwitches(
            function, producer, loops, vgprs, policy, SplitCopyCount::None);
        const std::vector<LoopVgprMsbSwitches> after = predictLoopVgprMsbSwitches(
            function, coloured, loops, vgprs, policy, SplitCopyCount::Kept);
        std::string entries;
        for (size_t index = 0; index < loops.size(); ++index) {
            const std::optional<uint32_t>& was = before[index].switches;
            const std::optional<uint32_t>& now = after[index].switches;
            if (was == 0u && now == 0u) continue;
            if (!entries.empty()) entries += ' ';
            entries +=
                after[index].header + "=" + switchCountText(was) + "->" + switchCountText(now);
        }
        if (!entries.empty()) text += " msb[" + entries + "]";
    }
    // How the matrix operands were placed, when the configuration chose, and
    // under auto which attempt this is; the refusal that sent auto on to the
    // pin follows on a line of its own. Silent at the default, which keeps
    // every existing report byte-identical.
    if (!matrix.placement.empty()) text += " matrix[" + matrix.placement + "]";
    // How many of the blocks a bank plan placed in a bank landed there, or that
    // the colouring was made without the plan because placing by it was
    // refused; the reason follows on a line of its own. Silent without a plan.
    if (!plan.dropped.empty())
        text += " plan[dropped]";
    else if (plan.planned > 0)
        text += " plan[" + std::to_string(plan.honoured) + "/" + std::to_string(plan.planned) + "]";
    // Which rules were in force, so a report can be read without knowing the
    // triple or how capabilities were configured. Silent when there are none,
    // which keeps every existing report byte-identical.
    for (const AllocationRule& rule : rules.all()) {
        text += " rule[" + std::string(rule.name) + "=" + ruleStatusName(rule.status) + "]";
    }
    // How much of what each pairing rule asked for it actually got. A hard
    // rule announces itself by refusing. A soft rule says nothing, so without
    // this line a rule that collects nothing reads exactly like a rule that is
    // satisfied everywhere. Prints nothing when the chip declares no pairing
    // rule.
    const RegOccupants occupants =
        constraints.preferences().empty() ? RegOccupants{} : occupantsOf(coloured);
    for (size_t index = 0; index < rules.all().size(); ++index) {
        const AllocationRule& rule = rules.all()[index];
        if (rule.kind() != RuleKind::Pairing) continue;
        size_t offered = 0;
        size_t satisfied = 0;
        UnmetPreferences unmet;
        for (const Preference& preference : constraints.preferences()) {
            if (preference.rule != index) continue;
            ++offered;
            if (!coloured.isAssigned(preference.a) || !coloured.isAssigned(preference.b)) continue;
            const RegKey a = coloured.assignmentOf(preference.a);
            const RegKey b = coloured.assignmentOf(preference.b);
            if (rules.satisfiedBy(preference, a, b)) {
                ++satisfied;
                continue;
            }
            // Moving either end onto the other would have paired them. So both
            // directions must be blocked by a third value before this pair can
            // be called impossible.
            const bool reachable = couldHaveTaken(b, preference.a, preference.b, intervals,
                                                  constraints, scope, target, rules, occupants) ||
                                   couldHaveTaken(a, preference.b, preference.a, intervals,
                                                  constraints, scope, target, rules, occupants);
            if (reachable)
                ++unmet.missed;
            else
                ++unmet.blocked;
        }
        text += " pref[" + std::string(rule.name) + "=" + ruleStatusName(rule.status) + " " +
                std::to_string(satisfied) + "/" + std::to_string(offered);
        if (unmet.blocked != 0 || unmet.missed != 0) {
            text += " unmet " + std::to_string(unmet.blocked) + " blocked " +
                    std::to_string(unmet.missed) + " missed";
        }
        text += "]";
    }
    // The live-ins left unpinned. Named because moving them rests on nothing
    // having defined them, which holds only while lifting saw every definition.
    // Silent when there are none, like the rules above.
    //
    // A count and a bounded sample, not the list. A kernel lifted mid-stream
    // names hundreds of vector registers it never defines, and a line naming
    // every one is long enough that nobody reads any of it. The sample is for
    // spot-checking that the hints look like what the producer used; the count
    // is the figure worth watching.
    const std::span<const SSAValueID> undefined = constraints.undefinedLiveIns();
    if (!undefined.empty()) {
        constexpr size_t kSampleSize = 8;
        const size_t sampled = std::min(kSampleSize, undefined.size());
        text += " undefinedLiveIn[" + std::to_string(undefined.size());
        for (size_t i = 0; i < sampled; ++i) {
            text += " %" + std::to_string(undefined[i]);
            if (const std::optional<RegKey> hint = constraints.hintFor(undefined[i]))
                text += "=" + regKeyToString(*hint);
        }
        if (sampled != undefined.size())
            text += " +" + std::to_string(undefined.size() - sampled) + " more";
        text += "]";
    }
    // Narrow writes nothing reads, usually a missing RW. Sampled like the line above.
    const std::span<const SSAValueID> unread = constraints.unreadPartialWrites();
    if (!unread.empty()) {
        constexpr size_t kSampleSize = 8;
        const size_t sampled = std::min(kSampleSize, unread.size());
        text += " unreadPartialWrite[" + std::to_string(unread.size());
        for (size_t i = 0; i < sampled; ++i) {
            text += " %" + std::to_string(unread[i]);
            if (const std::optional<RegKey> hint = constraints.hintFor(unread[i]))
                text += "=" + regKeyToString(*hint);
        }
        if (sampled != unread.size())
            text += " +" + std::to_string(unread.size() - sampled) + " more";
        text += "]";
    }
    // What was done about operands that cannot name a bank. Reported in both
    // modes, because under Hold these registers are why the high-water mark
    // cannot fall below them, and under Allocate the constraint is still in
    // force even though nothing is frozen -- a silent report there would read
    // as no constraint at all. "auto" marks a treatment found by trying; the
    // refusal that sent Auto on to allocating follows on a line of its own.
    // A run that colours no VGPR moves none of them, so it says nothing here.
    const std::string chosen = unbankable.automatic ? "auto " : "";
    if (scope.classes().contains(RegType::V)) {
        if (!unbankable.held.empty()) {
            text += " unbankable[" + chosen + "held";
            for (const AllocationScope::HeldRange& range : unbankable.held) {
                text += " " + regTypeToString(range.regClass) + std::to_string(range.start);
                if (range.end != range.start) text += ":" + std::to_string(range.end);
            }
            text += "]";
        } else if (const CappedValues capped = cappedValuesOf(function, constraints);
                   capped.count > 0) {
            text += " unbankable[" + chosen + "allocated " + std::to_string(capped.count) +
                    " value(s) max " + std::to_string(capped.ceiling) + "]";
        }
    }
    if (!matrix.shapeRefusal.empty()) {
        text += "\n  pinned the matrix operands because placing them by shape was refused: " +
                nested(matrix.shapeRefusal);
    }
    if (!unbankable.holdRefusal.empty())
        text +=
            "\n  allocated them because the hold attempt was refused: " + unbankable.holdRefusal;
    if (!plan.dropped.empty())
        text += "\n  coloured without the bank plan, which was refused: " + plan.dropped;
    // Last, so every line above reads as it did before.
    if (function.ssaArena().liftedClasses().contains(RegType::V))
        text += loopPressureLines(function, intervals, ruleIntervals, loops, arch,
                                  highestIndex(coloured, RegType::V) + 1);
    return text;
}

/// Whether \p options let splitting insert copies: split=merges or split=all.
bool splitMakesCopies(const RegisterAllocationOptions& options) {
    using Split = RegisterAllocationOptions::Split;
    return options.split == Split::Merges || options.split == Split::All;
}

/// The architecture's rules with any forced statuses applied, or a message
/// naming what was wrong with the request.
///
/// One place builds the table, so the pass and the driver cannot disagree about
/// which rules are in force. \p splitCopies says whether the program holds
/// split copies.
Expected<AllocationRules> resolveRules(const Function& function,
                                       const RegisterAllocationOptions& options, bool splitCopies) {
    AllocationRules rules =
        AllocationRulesRegistry::forArch(function.getGemmTileConfig().arch, options.caps);

    // A malformed row is a mistake in the architecture's table, not a property
    // of the chip, and it silently disables the rule -- so it is refused rather
    // than dropped quietly.
    if (!rules.problems().empty()) {
        std::string message = "@" + function.getName() + ": malformed allocation rule table:";
        for (const std::string& problem : rules.problems()) message += "\n  " + problem;
        return Expected<AllocationRules>::Error(message);
    }
    if (const std::vector<std::string> unknown = rules.unknownNames(options.rules);
        !unknown.empty()) {
        std::string names;
        for (const std::string& name : unknown) names += (names.empty() ? "" : ", ") + name;
        return Expected<AllocationRules>::Error("@" + function.getName() +
                                                ": no such allocation rule: " + names);
    }
    if (const std::vector<std::string> both = AllocationRules::contradictoryNames(options.rules);
        !both.empty()) {
        std::string names;
        for (const std::string& name : both) names += (names.empty() ? "" : ", ") + name;
        return Expected<AllocationRules>::Error(
            "@" + function.getName() +
            ": asked to activate and to disable the same allocation rule: " + names);
    }
    using Matrix = RegisterAllocationOptions::Matrix;
    const std::string placement = std::string("matrix=") + matrixPlacementName(options.matrix);
    if (options.matrix != Matrix::Pin) {
        if (const std::vector<std::string> named = rules.matrixRuleNames(options.rules);
            !named.empty()) {
            std::string names;
            for (const std::string& name : named) names += (names.empty() ? "" : ", ") + name;
            return Expected<AllocationRules>::Error(
                "@" + function.getName() + ": " + placement +
                " sets the matrix rules itself, so rules= and noRule= cannot name " + names);
        }
    }
    rules.force(options.rules);
    // After the overrides, which can leave nothing to place by: noRules empties
    // the table.
    const std::string missing =
        options.rules.disableAll ? "noRules removes every rule" : "this architecture has none";
    const bool wantsShape =
        options.matrix == Matrix::Shape || options.matrix == Matrix::Accumulators;
    if (wantsShape && !rules.hasRole(MatrixRole::Shape)) {
        return Expected<AllocationRules>::Error(
            "@" + function.getName() + ": " + placement +
            " needs a rule that keeps the producer's grouping of matrix operands, and " + missing);
    }
    if (options.matrix == Matrix::Accumulators && !rules.hasRole(MatrixRole::PinAccumulator)) {
        return Expected<AllocationRules>::Error(
            "@" + function.getName() + ": " + placement +
            " needs a rule that pins only the accumulators, and " + missing);
    }
    // Only while there are split copies to pull together, so a round that
    // inserted none reports the table it always had.
    if (splitMakesCopies(options) && splitCopies) {
        std::vector<AllocationRule> rows(rules.all().begin(), rules.all().end());
        rows.push_back(splitCopyCoalesceRule());
        rules = AllocationRules(std::move(rows));
    }
    return rules;
}

/// The matrix placements to try, in order. Auto is Shape and then Pin, or Pin
/// alone where nothing places by shape or no VGPR is coloured, since the
/// placements differ only in where VGPRs go; every other setting is itself.
std::vector<RegisterAllocationOptions::Matrix> matrixAttempts(
    RegisterAllocationOptions::Matrix asked, const AllocationRules& rules, bool vectors) {
    using Matrix = RegisterAllocationOptions::Matrix;
    if (asked != Matrix::Auto) return {asked};
    if (!vectors || !rules.hasRole(MatrixRole::Shape)) return {Matrix::Pin};
    return {Matrix::Shape, Matrix::Pin};
}

/// \p rules with the matrix rules set as \p placement asks. Pin is the table as
/// it stands, so the spelling that names the rules itself keeps working.
AllocationRules placedBy(AllocationRules rules, RegisterAllocationOptions::Matrix placement) {
    using Matrix = RegisterAllocationOptions::Matrix;
    if (placement != Matrix::Shape && placement != Matrix::Accumulators) return rules;
    rules.forceRole(MatrixRole::Pin, RuleStatus::Off);
    rules.forceRole(MatrixRole::Shape, RuleStatus::Active);
    rules.forceRole(MatrixRole::PinAccumulator,
                    placement == Matrix::Accumulators ? RuleStatus::Active : RuleStatus::Off);
    return rules;
}

/// Write \p allocated into the operands. Once that succeeds the function is
/// committed to this colouring, and no other can be tried. A message when
/// destruction refuses, nullopt otherwise. \p warnings receives what the symbol
/// sync found suspect. \p splitCopies says whether the program holds split
/// copies, the ones left as moves to themselves erased.
std::optional<std::string> applyColouring(Function& function, const AllocationResult& allocated,
                                          const RegisterAllocationOptions& options,
                                          bool splitCopies, std::string* warnings) {
    const SSADestructionResult destroyed = destroyAttachedSSA(function, allocated);
    if (!destroyed.ok()) return destroyed.toString();
    SymbolSyncOptions syncOptions;
    syncOptions.emitRegisterMap = options.emitRegisterMap;
    syncOptions.emitBreadcrumbs = options.emitSymbolBreadcrumbs;
    SymbolSyncReport syncReport;
    syncRegisterSymbols(function, destroyed.rewritten, syncOptions, &syncReport);
    // After the sync, which reads the instructions destruction rewrote.
    if (splitMakesCopies(options) && splitCopies) eraseIdentitySplitCopies(function);

    // An operand whose name never described where it sat is the shape of a
    // wrong-register bug: the emitter prints the name, the allocator reasoned
    // about the index, and nothing else reconciles them. Reported whatever
    // `report` asks for, because it is a correctness warning rather than a
    // statistic -- silence here is how a stale name reaches the assembler.
    if (!syncReport.suspectOperands.empty() && warnings != nullptr) {
        *warnings = "symbol sync: " + std::to_string(syncReport.suspectOperands.size()) +
                    " operand(s) whose symbolic name disagrees with their register";
        for (const std::string& suspect : syncReport.suspectOperands) {
            *warnings += "\n  " + suspect;
        }
    }
    return std::nullopt;
}

/// Why lowering cannot take \p allocator's colourings, or nullopt when it can.
std::optional<std::string> unsupportedCapability(const Function& function,
                                                 const RegisterAllocator& allocator) {
    const AllocatorCapabilities caps = allocator.capabilities();
    if (caps.maySpill) {
        return "@" + function.getName() + ": allocator '" + allocator.name() +
               "' requires spilling, which is not implemented";
    }
    if (caps.mayRecolourMerges) {
        return "@" + function.getName() + ": allocator '" + allocator.name() +
               "' may recolour merges, which needs copy insertion that is not implemented";
    }
    return std::nullopt;
}

/// The target's registers, after stamping the live-ins the dispatch does not
/// fill: AllocationConstraints::build() reads the stamp rather than work it
/// out, and destruction has no other way to learn it.
AsmTargetRegisters markedTarget(Function& function) {
    AsmTargetRegisters target = AsmTargetRegisters::forFunction(function);
    markUndefinedLiveIns(function, target);
    return target;
}

/// The classes and, with \p regionEnd, the slot prefix a run may relocate.
///
/// Scope reads the same ranges the allocator will, so "movable" cannot mean
/// something the allocator then finds it cannot place. Slot numbering is
/// untouched by early-clobber widening, so the cut means the same in either set.
AllocationScope regionScopeOf(const AllocationConstraints& constraints,
                              const SSALiveIntervals& intervals, RegClassSet classes,
                              const BasicBlock* regionEnd) {
    if (regionEnd == nullptr)
        return AllocationScope::wholeFunction(constraints, intervals, classes);
    return AllocationScope::upTo(constraints, intervals, classes,
                                 intervals.slots().blockEnd(regionEnd));
}

/// What a bank plan is made against: null unless the target selects VGPR banks
/// with s_set_vgpr_msb.
std::unique_ptr<const BankCostModel> bankCostFor(const Function& function,
                                                 const RegisterAllocationOptions& options,
                                                 const std::vector<Loop>& loops) {
    if (options.caps.vgprMsbMode == VgprMsbMode::None) return nullptr;
    return std::make_unique<VgprMsbStreamModel>(function, loops);
}

/// The bank choices to try, in order. Auto is Any, then Prefer and Plan where
/// the target selects VGPR banks with s_set_vgpr_msb and VGPRs are allocated,
/// Plan only when an allocator of \p chain plans banks; every other setting is
/// itself.
std::vector<RegisterAllocationOptions::Quadrant> quadrantAttempts(
    const RegisterAllocationOptions& options, std::span<RegisterAllocator* const> chain) {
    using Quadrant = RegisterAllocationOptions::Quadrant;
    if (options.quadrant != Quadrant::Auto) return {options.quadrant};
    if (options.caps.vgprMsbMode == VgprMsbMode::None || !options.allocate.contains(RegType::V))
        return {Quadrant::Any};
    if (std::none_of(chain.begin(), chain.end(), [](const RegisterAllocator* allocator) {
            return allocator->capabilities().plansBanks;
        }))
        return {Quadrant::Any, Quadrant::Prefer};
    return {Quadrant::Any, Quadrant::Prefer, Quadrant::Plan};
}

/// Everything colouring a function takes that no allocator and no rule
/// changes. Built once, so every table of rules, every allocator in a chain,
/// and every attempt each one makes, shares it.
struct ProgramFacts {
    ProgramFacts(Function& func, const RegisterAllocationOptions& opts, const BasicBlock* end,
                 bool copies)
        : function(func),
          options(opts),
          regionEnd(end),
          splitCopies(copies),
          intervals(computeSSALiveIntervals(func)),
          target(markedTarget(func)),
          loops(detectLoops(func)),
          unbankable(opts.unbankableOperands ==
                                 RegisterAllocationOptions::UnbankableOperands::Allocate ||
                             !opts.allocate.contains(RegType::V)
                         ? std::vector<AllocationScope::HeldRange>{}
                         : AllocationScope::unbankableOperandRegisters(func, target)) {}

    Function& function;
    const RegisterAllocationOptions& options;
    /// The block whose end bounds what may move, or null for the whole function.
    const BasicBlock* const regionEnd;
    /// Whether the program holds split copies, which a round puts in.
    const bool splitCopies;
    /// The program's own ranges, which the shadow report reads for its
    /// pressure floor.
    const SSALiveIntervals intervals;
    const AsmTargetRegisters target;
    const std::vector<Loop> loops;
    /// Registers named by operand fields that cannot select a bank. Empty
    /// under Allocate, which never holds them, and where no VGPR is coloured,
    /// since every such field is a VGPR's.
    const std::vector<AllocationScope::HeldRange> unbankable;

    /// Prices VGPR banks for a planned attempt. Built by the first one, since
    /// under quadrant=auto most functions colour before any plan is made; null
    /// where the target selects no banks.
    const BankCostModel* bankCost() const {
        if (!bankCostBuilt_) {
            bankCost_ = bankCostFor(function, options, loops);
            bankCostBuilt_ = true;
        }
        return bankCost_.get();
    }

    /// What the split planner asks whether a read comes first on every path.
    /// Built by the first plan, for the same reason.
    const DominanceInfo& dominance() const {
        if (!dominance_.has_value()) dominance_ = computeDominanceInfo(function);
        return *dominance_;
    }

   private:
    mutable std::unique_ptr<const BankCostModel> bankCost_;
    mutable bool bankCostBuilt_ = false;
    mutable std::optional<DominanceInfo> dominance_;
};

/// What colouring takes under one table of rules: the constraints they add to
/// the program, and the scope every attempt under them starts from.
struct RuleRun {
    RuleRun(const ProgramFacts& programFacts, AllocationRules resolved,
            RegisterAllocationOptions::Matrix matrix)
        : facts(programFacts),
          placement(matrix),
          rules(std::move(resolved)),
          constraints(AllocationConstraints::build(facts.function, facts.target, rules)),
          ruleIntervals(applyRuleWidening(facts.function, facts.intervals, rules, constraints)),
          regionScope(
              regionScopeOf(constraints, ruleIntervals, facts.options.allocate, facts.regionEnd)) {}

    const ProgramFacts& facts;
    /// How these rules place matrix operands.
    const RegisterAllocationOptions::Matrix placement;
    const AllocationRules rules;
    const AllocationConstraints constraints;
    /// The ranges with early-clobber and read-late widening, which the
    /// allocator and the verifier read. Identical to `facts.intervals` while no
    /// clobbersEarly or limitsOverlap rule is Active.
    const SSALiveIntervals ruleIntervals;
    /// The scope every attempt starts from: classes and region, nothing held.
    const AllocationScope regionScope;
};

/// A request found well-formed: the rules and region it names.
struct Request {
    AllocationRules rules;
    /// The block whose end bounds what may move, or null for the whole function.
    const BasicBlock* regionEnd = nullptr;
    /// Whether the program holds split copies, which a round puts in.
    bool splitCopies = false;
};

/// The checks that need no live ranges: why no allocator could colour
/// \p function as asked, whatever it is given, or the rules and region the
/// request names. \p splitCopies says whether the program holds split copies.
Expected<Request> checkRequest(Function& function, const RegisterAllocationOptions& options,
                               bool splitCopies) {
    using Result = Expected<Request>;
    if (!function.hasAttachedSSA())
        return Result::Error("@" + function.getName() + ": no attached SSA; nothing to colour");

    // Colouring a class the lift left physical would produce assignments for
    // values that do not exist, so the request is checked rather than quietly
    // reduced to whatever happens to be there.
    if (const std::optional<std::string> classError =
            AllocationScope::validateClasses(function, options.allocate))
        return Result::Error(*classError);

    // An unregistered triple is an empty table, so every query there answers
    // "no opinion".
    Expected<AllocationRules> rules = resolveRules(function, options, splitCopies);
    if (rules.hasError()) return Result::Error(rules.getError());

    const BasicBlock* regionEnd = nullptr;
    if (!options.regionEnd.empty()) {
        regionEnd = findBlockByLabel(function, options.regionEnd);
        if (regionEnd == nullptr) {
            return Result::Error("@" + function.getName() + ": region end block '" +
                                 options.regionEnd + "' was not found");
        }
    }

    // A backwards pair holds nothing, which reads as "holding made no
    // difference". Hold nothing by passing nothing instead.
    for (const AllocationScope::HeldRange& range : options.pinRegisters) {
        if (range.end < range.start) {
            return Result::Error(
                "@" + function.getName() + ": asked to hold " + regTypeToString(range.regClass) +
                std::to_string(range.start) + " through " + regTypeToString(range.regClass) +
                std::to_string(range.end) +
                ", which is empty because the bounds are inclusive and run backwards");
        }
    }
    return Request{std::move(*rules), regionEnd, splitCopies};
}

/// Why \p coloured keeps too many split copies in loop bodies, without the
/// function's name, or nullopt.
///
/// A copy whose two sides share a register is erased after destruction, so
/// only the others count; each runs on every trip of its loop.
std::optional<std::string> keptLoopCopiesOver(const Function& function,
                                              const std::vector<Loop>& loops,
                                              const AllocationResult& coloured, uint32_t limit) {
    size_t kept = 0;
    for (const BasicBlock& block : function) {
        if (std::none_of(loops.begin(), loops.end(),
                         [&block](const Loop& loop) { return loop.contains(&block); }))
            continue;
        for (const IRBase& ir : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr || inst->getModifier<SplitCopyData>() == nullptr) continue;
            if (inst->getNumSSAResults() == 0 || inst->getNumSSAOperands() == 0) continue;
            const StinkySSAValue* dest = inst->getSSAResult(0);
            const StinkySSAValue* src = inst->getSSAOperandValue(0);
            if (dest == nullptr || src == nullptr || !coloured.isAssigned(dest->valueId()) ||
                !coloured.isAssigned(src->valueId()))
                continue;
            if (coloured.assignmentOf(dest->valueId()) != coloured.assignmentOf(src->valueId()))
                ++kept;
        }
    }
    if (kept <= limit) return std::nullopt;
    return "the colouring would keep " + std::to_string(kept) +
           " split copies in loop bodies, more than splitLoopCopies=" + std::to_string(limit);
}

/// What a run reports besides its remarks: the per-kernel comparison, which
/// options.report asks for, and what the symbol sync found suspect, which is
/// reported whatever it asks.
struct Report {
    std::string comparison;
    std::string warnings;

    /// The comparison, then the warnings.
    std::string text() const {
        if (comparison.empty() || warnings.empty()) return comparison + warnings;
        return comparison + "\n" + warnings;
    }
};

/// What the refusals of one colouring tell splitting.
struct RefusalNotes {
    /// What each refused attempt said stopped it, with the rules it ran under.
    /// Planned only once every attempt has refused, since a colouring makes
    /// the plans moot.
    std::vector<std::pair<const RuleRun*, SplitAdvice>> advice;
    /// The split that would reach each refusal, one for each block that failed.
    std::vector<SplitPlan> plans;
    /// Why an attempt that coloured kept too many split copies in loop bodies,
    /// as keptLoopCopiesOver says it, the first such; empty when none did.
    std::string keptTooMany;
};

/// Colour with \p allocator under \p run's rules and the bank choice \p bank,
/// trying each treatment of the operands that cannot name a bank that the
/// options ask for. Under \p commit, report and apply the first colouring that
/// succeeds; nothing is written unless one does. Without it, only colour and
/// verify, so the caller can compare colourings before choosing one. \p matrix
/// is what the report says about how those rules place matrix operands. When
/// \p notes is set, each refused attempt that says what stopped it adds the
/// split that would reach it.
Expected<AllocationResult> colourWith(const RuleRun& run, RegisterAllocator& allocator,
                                      RegisterAllocationOptions::Quadrant bank,
                                      const MatrixNote& matrix, Report* report, RefusalNotes* notes,
                                      bool commit = true) {
    const ProgramFacts& facts = run.facts;
    Function& function = facts.function;
    const RegisterAllocationOptions& options = facts.options;
    if (std::optional<std::string> problem = unsupportedCapability(function, allocator))
        return Expected<AllocationResult>::Error(*problem);
    // quadrant=auto tried the colouring without a plan first, which is all an
    // allocator that plans no bank would make of one.
    using Quadrant = RegisterAllocationOptions::Quadrant;
    const bool planOnly = bank == Quadrant::Plan && options.quadrant == Quadrant::Auto;
    if (planOnly && !allocator.capabilities().plansBanks) {
        return Expected<AllocationResult>::Error("@" + function.getName() + ": " +
                                                 allocator.name() +
                                                 " plans no bank, so quadrant=any tried what "
                                                 "it colours");
    }

    // Which treatments to try, in order. Auto tries both, because each
    // refuses kernels the other colours, and Hold first: the schedule was made
    // for the producer's registers, and allocating the operands anew can add
    // write-after-read waits it never saw. Holding differs from allocating only
    // when such an operand exists and VGPRs are coloured, so otherwise Auto is
    // a single attempt. The ceiling is collected either way; Allocate places
    // under it and Hold leaves it nothing to move.
    using Unbankable = RegisterAllocationOptions::UnbankableOperands;
    const bool automatic = options.unbankableOperands == Unbankable::Auto;
    std::vector<Unbankable> attempts{options.unbankableOperands};
    if (automatic) {
        attempts = facts.unbankable.empty() || !options.allocate.contains(RegType::V)
                       ? std::vector<Unbankable>{Unbankable::Allocate}
                       : std::vector<Unbankable>{Unbankable::Hold, Unbankable::Allocate};
    }

    std::vector<std::string> refusals;
    for (const Unbankable attempt : attempts) {
        const std::span<const AllocationScope::HeldRange> held =
            attempt == Unbankable::Hold
                ? std::span<const AllocationScope::HeldRange>(facts.unbankable)
                : std::span<const AllocationScope::HeldRange>{};
        // Held before the requested registers, so a register in both reports
        // the constraint rather than the request.
        AllocationScope scope = run.regionScope;
        if (!held.empty()) scope.holdUnbankableOperands(run.constraints, held);
        if (!options.pinRegisters.empty())
            scope.pinRegisters(run.constraints, options.pinRegisters);

        AllocationContext context{function,    run.ruleIntervals, facts.target, run.constraints,
                                  facts.loops, run.rules,         scope};
        context.preferProducerQuadrant = bank == Quadrant::Prefer;
        PlanOutcome plan;
        context.bankCost = bank == Quadrant::Plan ? facts.bankCost() : nullptr;
        context.planOnly = planOnly;
        context.planOutcome = &plan;
        SplitAdvice advice;
        if (notes != nullptr) context.splitAdvice = &advice;
        // Named by what varies between the attempts, so none writes over
        // another's table.
        if (!options.blockDumpPrefix.empty()) {
            std::string path = options.blockDumpPrefix + allocator.name();
            if (options.quadrant == Quadrant::Auto) path += std::string(".") + quadrantName(bank);
            if (options.matrix == RegisterAllocationOptions::Matrix::Auto)
                path += std::string(".") + matrixPlacementName(run.placement);
            context.blockDumpPath = path + "." + unbankableOperandsName(attempt) + ".tsv";
        }

        Expected<AllocationResult> allocated = allocator.allocate(context);
        if (allocated.hasValue() && options.verify) {
            const AllocationVerificationResult checked =
                verifyAllocation(function, *allocated, context);
            if (!checked.ok()) allocated = Expected<AllocationResult>::Error(checked.toString());
        }
        if (allocated.hasValue() && splitMakesCopies(options) && facts.splitCopies) {
            if (std::optional<std::string> over = keptLoopCopiesOver(
                    function, facts.loops, *allocated, options.splitLoopCopies)) {
                if (notes != nullptr && notes->keptTooMany.empty()) notes->keptTooMany = *over;
                allocated =
                    Expected<AllocationResult>::Error("@" + function.getName() + ": " + *over);
            }
        }
        if (allocated.hasError()) {
            refusals.push_back(allocated.getError());
            if (notes != nullptr && !advice.empty()) notes->advice.emplace_back(&run, advice);
            continue;
        }
        if (!commit) return allocated;

        // Before destruction, which clears the attached SSA the report reads.
        if (options.report && report != nullptr) {
            UnbankableChoice choice{held, automatic, {}};
            if (!refusals.empty())
                choice.holdRefusal = withoutFunctionName(function, refusals.front());
            report->comparison =
                shadowReport(function, *allocated, facts.intervals, run.ruleIntervals,
                             run.constraints, scope, run.rules, facts.target, choice,
                             allocator.name(), facts.loops, options.caps, matrix, plan);
        }
        if (options.applyToOperands) {
            if (std::optional<std::string> problem =
                    applyColouring(function, *allocated, options, facts.splitCopies,
                                   report != nullptr ? &report->warnings : nullptr))
                return Expected<AllocationResult>::Error(*problem);
        }
        return allocated;
    }

    std::vector<std::string> names;
    for (const Unbankable attempt : attempts) names.push_back(unbankableOperandsName(attempt));
    return Expected<AllocationResult>::Error(refusedEach(
        function, "refused whether the operands that cannot name a bank are held or allocated",
        names, refusals));
}

/// The colouring that was applied, and who made it.
struct Colouring {
    AllocationResult result;
    const RegisterAllocator* winner = nullptr;
    /// Why each allocator before the winner refused, in chain order.
    std::vector<std::string> refusals;
    /// Under classes=auto, when this colours the SGPRs alone: why colouring
    /// every class was refused. Empty otherwise.
    std::string refusedTogether;
    /// Under quadrant=auto, when a bank choice after the first coloured: which,
    /// and which refused before it. Empty otherwise.
    std::string bankNote;
    /// Under occupancy=best, when a colouring that runs more waves replaced the
    /// first: how many, and what the first ran. Empty otherwise.
    std::string occupancyNote;
};

/// Why every allocator in \p chain refused: one refusal as it is, several named
/// together.
std::string chainRefusal(const Function& function, const RegisterAllocationOptions& options,
                         std::span<RegisterAllocator* const> chain,
                         const std::vector<std::string>& refusals) {
    std::vector<std::string> names;
    for (size_t i = 0; i < refusals.size(); ++i) names.push_back(chain[i]->name());
    return refusedEach(function, "every allocator in " + options.allocator + " refused", names,
                       refusals);
}

/// The waves \p coloured runs, and the most any colouring could, which the
/// VGPR peak of \p intervals sets: the largest int where occupancy is not
/// modelled.
std::pair<int, int> vgprWaves(const Function& function, const SSALiveIntervals& intervals,
                              const AllocationResult& coloured) {
    const GfxArchID arch = archOf(function);
    const auto waves = [arch](uint32_t vgprs) {
        return getWavesPerSimd(arch, static_cast<int>(vgprs));
    };
    return {waves(highestIndex(coloured, RegType::V) + 1),
            waves(std::max<uint32_t>(intervals.peakPressure(RegType::V), 1))};
}

/// The colouring occupancy=best keeps, who made it under which bank choice,
/// and, when that is not the first that coloured, why.
struct BestColouring {
    Expected<AllocationResult> result;
    RegisterAllocator* winner = nullptr;
    RegisterAllocationOptions::Quadrant bank = RegisterAllocationOptions::Quadrant::Any;
    std::string occupancyNote;
};

/// Under occupancy=best, once chain[\p first] coloured \p run as \p trial under
/// \p bank: the colouring to report and apply. One that runs fewer waves than
/// the rule ranges allow is a near miss, so the rest of the chain under \p
/// bank, and the whole chain under each later choice in \p banks, are tried,
/// and the one that runs the most waves is coloured again, the earlier of
/// equals. What refused before the near miss would refuse again, so it is not
/// tried. When applying the one kept is refused, the first is kept instead.
BestColouring colourForOccupancy(const RuleRun& run, std::span<RegisterAllocator* const> chain,
                                 size_t first,
                                 std::span<const RegisterAllocationOptions::Quadrant> banks,
                                 RegisterAllocationOptions::Quadrant bank, const MatrixNote& note,
                                 const AllocationResult& trial, Report* report) {
    using Quadrant = RegisterAllocationOptions::Quadrant;
    const Function& function = run.facts.function;
    RegisterAllocator* const allocator = chain[first];
    // The widened ranges are the floor no colouring under these rules goes
    // below.
    const SSALiveIntervals& floor = run.ruleIntervals;
    const auto [firstWaves, peakWaves] = vgprWaves(function, floor, trial);
    int bestWaves = firstWaves;
    RegisterAllocator* winner = allocator;
    Quadrant winnerBank = bank;
    const size_t current =
        static_cast<size_t>(std::find(banks.begin(), banks.end(), bank) - banks.begin());
    for (size_t b = current; b < banks.size() && bestWaves < peakWaves; ++b) {
        for (size_t a = b == current ? first + 1 : 0; a < chain.size() && bestWaves < peakWaves;
             ++a) {
            Expected<AllocationResult> other =
                colourWith(run, *chain[a], banks[b], note, nullptr, nullptr, false);
            if (other.hasError()) continue;
            const int waves = vgprWaves(function, floor, *other).first;
            if (waves <= bestWaves) continue;
            bestWaves = waves;
            winner = chain[a];
            winnerBank = banks[b];
        }
    }
    // The bank is named only when it is what changed.
    const auto under = [&](Quadrant choice) {
        return winnerBank != bank ? std::string(" under quadrant=") + quadrantName(choice)
                                  : std::string();
    };
    std::string occupancyNote;
    if (winner != allocator || winnerBank != bank) {
        occupancyNote = "for " + std::to_string(bestWaves) + " waves" + under(winnerBank) +
                        ", since " + allocator->name() + under(bank) + " ran " +
                        std::to_string(firstWaves);
    }
    // Shape was refused under this bank, which says nothing of another.
    MatrixNote winnerNote = note;
    if (winnerBank != bank) winnerNote.shapeRefusal.clear();
    Expected<AllocationResult> result =
        colourWith(run, *winner, winnerBank, winnerNote, report, nullptr);
    // The winner coloured as a trial, so only applying it can refuse here; the
    // first colouring is then kept instead, and the summary says what it gave
    // up.
    if (result.hasError() && (winner != allocator || winnerBank != bank)) {
        occupancyNote = "not the colouring for " + std::to_string(bestWaves) + " waves " +
                        winner->name() + under(winnerBank) +
                        " made, since applying it was refused: " +
                        nested(withoutFunctionName(function, result.getError()));
        winner = allocator;
        winnerBank = bank;
        result = colourWith(run, *allocator, bank, note, report, nullptr);
    }
    return {std::move(result), winner, winnerBank, std::move(occupancyNote)};
}

/// Colour \p function as it stands, as \p options ask: for each bank choice the
/// options try, and under it each matrix placement, every allocator in \p chain
/// in order, until one colours it. Only that colouring is reported and applied.
/// Under occupancy=best, one that runs fewer waves than the VGPR peak allows
/// gives way to the colouring of the rest of the chain and the later bank
/// choices that runs the most.
/// A refusal under one placement is returned as it is; under several, each
/// placement's is named, and under several bank choices each choice's.
///
/// When \p notes is set and every attempt refuses, it receives the split that
/// would reach each refusal, one for each block that failed (onePlanPerBlock).
/// \p request is what checkRequest found for the program as it stands.
Expected<Colouring> colourOnce(Function& function, const RegisterAllocationOptions& options,
                               std::span<RegisterAllocator* const> chain, Report* report,
                               RefusalNotes* notes, Request request) {
    using Matrix = RegisterAllocationOptions::Matrix;
    using Quadrant = RegisterAllocationOptions::Quadrant;

    // The live ranges, loops and bank model are built once, and each
    // placement's rules once, whichever bank choice is tried.
    const ProgramFacts facts(function, options, request.regionEnd, request.splitCopies);
    const std::vector<Matrix> placements =
        matrixAttempts(options.matrix, request.rules, options.allocate.contains(RegType::V));
    std::vector<std::unique_ptr<const RuleRun>> runs(placements.size());
    const std::vector<Quadrant> banks = quadrantAttempts(options, chain);
    // Under occupancy=best a colouring is only compared at first, and the one
    // kept is coloured again to be reported and applied.
    const bool compare = options.occupancy == RegisterAllocationOptions::Occupancy::Best &&
                         options.allocate.contains(RegType::V);
    std::vector<std::string> bankRefusals;
    for (const Quadrant bank : banks) {
        std::vector<std::string> placementRefusals;
        for (size_t index = 0; index < placements.size(); ++index) {
            const Matrix placement = placements[index];
            if (runs[index] == nullptr) {
                runs[index] = std::make_unique<const RuleRun>(
                    facts, placedBy(request.rules, placement), placement);
            }
            MatrixNote note;
            // A run that colours no VGPR places no matrix operand.
            if (options.matrix != Matrix::Pin && options.allocate.contains(RegType::V)) {
                note.placement = std::string(options.matrix == Matrix::Auto ? "auto " : "") +
                                 matrixPlacementName(placement);
                if (!placementRefusals.empty())
                    note.shapeRefusal = withoutFunctionName(function, placementRefusals.front());
            }

            std::vector<std::string> refusals;
            for (size_t first = 0; first < chain.size(); ++first) {
                RegisterAllocator* allocator = chain[first];
                Expected<AllocationResult> result =
                    colourWith(*runs[index], *allocator, bank, note, report, notes, !compare);
                if (result.hasError()) {
                    PASS_DEBUG(std::cerr << "RegisterAllocation: " << result.getError() << "\n");
                    refusals.push_back(result.getError());
                    continue;
                }
                RegisterAllocator* winner = allocator;
                Quadrant winnerBank = bank;
                std::string occupancyNote;
                if (compare) {
                    BestColouring best = colourForOccupancy(*runs[index], chain, first, banks, bank,
                                                            note, *result, report);
                    result = std::move(best.result);
                    winner = best.winner;
                    winnerBank = best.bank;
                    occupancyNote = std::move(best.occupancyNote);
                    // As under occupancy=first, a colouring that cannot be
                    // applied is its allocator's refusal.
                    if (result.hasError()) {
                        PASS_DEBUG(std::cerr << "RegisterAllocation: " << result.getError()
                                             << "\n");
                        refusals.push_back(result.getError());
                        continue;
                    }
                }
                // Taken, so the refusals before it plan nothing.
                if (notes != nullptr) notes->advice.clear();
                // The allocators before this one refused under this bank, so
                // that is said only of a colouring this one made under it.
                const bool firstColouring = winner == allocator && winnerBank == bank;
                Colouring colouring{
                    std::move(*result), winner,
                    firstColouring ? std::move(refusals) : std::vector<std::string>{}};
                colouring.occupancyNote = occupancyNote;
                if (!bankRefusals.empty()) {
                    colouring.bankNote = std::string("quadrant=") + quadrantName(bank) + ", since";
                    for (size_t tried = 0; tried < bankRefusals.size(); ++tried) {
                        colouring.bankNote += std::string(tried == 0 ? " " : " and ") +
                                              "quadrant=" + quadrantName(banks[tried]);
                    }
                    colouring.bankNote += " refused";
                }
                return colouring;
            }
            placementRefusals.push_back(chainRefusal(function, options, chain, refusals));
        }

        std::vector<std::string> names;
        for (const Matrix placement : placements) names.push_back(matrixPlacementName(placement));
        bankRefusals.push_back(refusedEach(
            function, "refused whether the matrix operands are placed by shape or pinned", names,
            placementRefusals));
    }

    // Every attempt refused, so the advice is planned, each under the rules it
    // was made under: the runs still hold those ranges and constraints.
    if (notes != nullptr) {
        for (const auto& [run, advice] : notes->advice) {
            notes->plans.push_back(
                planSplit(SplitFacts{function, run->ruleIntervals, facts.loops, run->constraints,
                                     facts.dominance(),
                                     options.split == RegisterAllocationOptions::Split::All},
                          advice));
        }
        notes->advice.clear();
        notes->plans = onePlanPerBlock(std::move(notes->plans));
    }

    std::vector<std::string> names;
    for (const Quadrant bank : banks)
        names.push_back(std::string("quadrant=") + quadrantName(bank));
    return Expected<Colouring>::Error(refusedEach(
        function, "refused under every bank choice quadrant=auto tries", names, bankRefusals));
}

/// colourOnce for a request not yet checked. \p splitCopies says whether the
/// program holds split copies.
Expected<Colouring> colourOnce(Function& function, const RegisterAllocationOptions& options,
                               std::span<RegisterAllocator* const> chain, Report* report,
                               RefusalNotes* notes, bool splitCopies) {
    Expected<Request> request = checkRequest(function, options, splitCopies);
    if (request.hasError()) {
        PASS_DEBUG(std::cerr << "RegisterAllocation: " << request.getError() << "\n");
        return Expected<Colouring>::Error(request.getError());
    }
    return colourOnce(function, options, chain, report, notes, std::move(*request));
}

/// The options \p function's SSA was lifted with, so that lifting it again
/// builds the same SSA. Read them before clearing the SSA, which forgets them.
LiftAsmRegistersToSSAOptions liftedAs(const Function& function) {
    const SSAArena& arena = function.ssaArena();
    LiftAsmRegistersToSSAOptions lift;
    lift.classes = arena.liftedClasses();
    lift.verify = arena.liftSettings().verify;
    lift.allowInferredLiveIns = arena.liftSettings().allowInferredLiveIns;
    return lift;
}

/// Clear \p function's SSA and lift it again with \p lift: empty, or what a
/// message adds when that lift fails.
std::string liftAgain(Function& function, const LiftAsmRegistersToSSAOptions& lift) {
    function.clearAttachedSSA();
    Expected<LiftAttachedSSAResult> lifted = liftAsmRegistersToAttachedSSA(function, lift);
    return lifted.hasError() ? "lifting it again failed: " + lifted.getError() : std::string();
}

/// What splitting did for one function, for the report and the remarks.
struct SplitRecord {
    /// One split whose copies went in.
    struct Applied {
        uint32_t round = 0;
        /// Its index among that round's plans, as SplitCopyData records it.
        uint32_t index = 0;
        SplitPlan plan;
        /// How many of its copies the colouring kept, once a round colours.
        size_t kept = 0;
    };

    /// A split a round planned and did not make, and why.
    struct Skipped {
        SplitPlan plan;
        /// Empty when the plan's own refusal says it.
        std::string why;
    };

    /// The splits the last refused round would take, for SplitAdvice remarks.
    std::vector<SplitPlan> plans;
    std::vector<Applied> applied;
    std::vector<Skipped> skipped;
    uint32_t rounds = 0;
    size_t copies = 0;
    /// Whether a colouring was tried with splitting on. A request refused
    /// before any is tried plans nothing, so there is nothing to advise.
    bool attempted = false;
    /// Whether splitting could edit this function at all: split=merges or
    /// split=all, an applied colouring and no region bound.
    bool edits = false;
    /// Whether the function held split copies at any point: as it was handed,
    /// or once a round put some in. Only then is there a mark to clear.
    bool hadCopies = false;

    /// The split an earlier plan made that \p plan would make again, or null.
    const Applied* made(const SplitPlan& plan) const {
        const auto found = std::find_if(applied.begin(), applied.end(), [&plan](const Applied& a) {
            return sameSplit(a.plan, plan);
        });
        return found == applied.end() ? nullptr : &*found;
    }

    /// Forget the instruction each plan's copies go before, once the rounds are
    /// over: it can be a copy an earlier round inserted, which erasing the
    /// copies frees. What the report reads of a plan is its blocks.
    void forgetAnchors() {
        const auto forget = [](SplitPlan& plan) {
            for (SplitPoint& point : plan.points) point.before = nullptr;
        };
        for (SplitPlan& plan : plans) forget(plan);
        for (Applied& entry : applied) forget(entry.plan);
        for (Skipped& entry : skipped) forget(entry.plan);
    }
};

/// Colour \p function as colourOnce does and, under split=merges or split=all
/// when nothing colours it, split and colour again for up to splitRounds rounds.
///
/// Each round inserts the copies of the plans the last refusal made, as long as
/// they fit what is left of splitCopies, and lifts the edited function again as
/// it was lifted, with the same classes and settings. A round that colours is
/// the answer; its colouring was applied, and colourWith erased the copies it
/// left as moves to themselves. When no round colours, the copies are erased
/// and, under \p relift, the function lifted again, which gives back the SSA
/// the pass was handed; without it the function is left with none, for a
/// caller that lifts it itself. The first refusal is returned with what
/// splitting tried.
/// \p split receives what splitting planned and did. \p checked is what
/// checkRequest found for the program as it was handed, and \p lift how that
/// program was lifted.
Expected<Colouring> colourAndSplit(Function& function, const RegisterAllocationOptions& options,
                                   std::span<RegisterAllocator* const> chain, Report* report,
                                   SplitRecord& split, Request checked,
                                   const LiftAsmRegistersToSSAOptions& lift, bool relift) {
    using Split = RegisterAllocationOptions::Split;
    bool copies = checked.splitCopies;
    if (options.split == Split::Off)
        return colourOnce(function, options, chain, report, nullptr, std::move(checked));

    split.attempted = true;
    RefusalNotes notes;
    Expected<Colouring> first =
        colourOnce(function, options, chain, report, &notes, std::move(checked));
    split.plans = std::move(notes.plans);
    // A shadow run must not edit the program, and a run held to a region
    // cannot move what the copies would split.
    split.edits = splitMakesCopies(options) && options.applyToOperands && options.regionEnd.empty();
    if (first.hasValue() || !split.edits) return first;

    const auto madeIn = [](uint32_t round) {
        return "round " + std::to_string(round) + " made the same split";
    };
    std::string stopped;
    bool roundsSpent = false;
    if (options.splitRounds == 0) {
        stopped = "splitRounds=0 allows no round";
        roundsSpent = true;
    }
    // A round whose colouring keeps too many copies in loops plans nothing
    // more, so that refusal, not the missing plan, is why the rounds stop.
    std::string keptTooMany;
    // The last round's refusal when it planned nothing and kept no copy too
    // many: nothing else says why that round was refused.
    std::string unplanned;
    for (uint32_t round = 1; round <= options.splitRounds; ++round) {
        std::vector<SplitPlan> taken;
        bool overBudget = false;
        bool repeated = false;
        for (const SplitPlan& plan : split.plans) {
            if (!plan.ready()) {
                split.skipped.push_back({plan, {}});
                continue;
            }
            // Its copies are in the program already, and the colouring that
            // refused had them; or another plan of this round makes them.
            if (const SplitRecord::Applied* made = split.made(plan)) {
                repeated = true;
                split.skipped.push_back(
                    {plan, made->round == round ? "another plan of this round makes the same split"
                                                : madeIn(made->round)});
                continue;
            }
            if (split.copies + plan.copies > options.splitCopies) {
                overBudget = true;
                split.skipped.push_back({plan, "its copies would take the total past " +
                                                   copiesText(options.splitCopies)});
                continue;
            }
            split.copies += plan.copies;
            split.applied.push_back({round, static_cast<uint32_t>(taken.size()), plan});
            taken.push_back(plan);
        }
        if (taken.empty()) {
            stopped = overBudget ? "the splits left would take more than " +
                                       copiesText(options.splitCopies)
                      : !keptTooMany.empty() ? keptTooMany
                      : repeated             ? "every split the refusals name was made already"
                                             : "no split the refusals name is built and allowed";
            break;
        }

        function.clearAttachedSSA();
        if (insertSplitCopies(function, taken, round) > 0) copies = true;
        split.hadCopies = split.hadCopies || copies;
        split.rounds = round;
        Expected<LiftAttachedSSAResult> lifted = liftAsmRegistersToAttachedSSA(function, lift);
        if (lifted.hasError()) {
            stopped = "the split program does not lift: " + lifted.getError();
            break;
        }
        // Placement tables of its own, so the round before keeps its.
        RegisterAllocationOptions inRound = options;
        if (!inRound.blockDumpPrefix.empty())
            inRound.blockDumpPrefix += "round" + std::to_string(round) + ".";
        RefusalNotes refused;
        Expected<Colouring> next = colourOnce(function, inRound, chain, report, &refused, copies);
        split.plans = std::move(refused.plans);
        if (next.hasValue()) {
            const std::map<std::pair<uint32_t, uint32_t>, size_t> kept =
                splitCopiesByPlan(function);
            size_t keptCopies = 0;
            size_t locals = 0;
            for (SplitRecord::Applied& applied : split.applied) {
                const auto found = kept.find({applied.round, applied.index});
                applied.kept = found == kept.end() ? 0 : found->second;
                keptCopies += applied.kept;
                if (applied.plan.kind == SplitKind::Local) ++locals;
            }
            if (options.report && report != nullptr) {
                std::string& text = report->comparison;
                text += "\nsplit[rounds=" + std::to_string(split.rounds) +
                        " copies=" + std::to_string(split.copies) +
                        " kept=" + std::to_string(keptCopies) +
                        " merge=" + std::to_string(split.applied.size() - locals);
                if (locals > 0) text += " local=" + std::to_string(locals);
                text += "]";
                for (const SplitRecord::Applied& applied : split.applied) {
                    text += "\n  round " + std::to_string(applied.round) + ": " +
                            describeSplitPlan(applied.plan) + "; kept " +
                            std::to_string(applied.kept);
                }
            }
            split.forgetAnchors();
            return next;
        }
        keptTooMany = std::move(refused.keptTooMany);
        unplanned = split.plans.empty() && keptTooMany.empty() ? next.getError() : std::string();
        if (round == options.splitRounds) {
            stopped = keptTooMany.empty() ? "no round coloured it"
                                          : "no round coloured it; in the last, " + keptTooMany;
            roundsSpent = true;
        }
    }
    // What the last refusal planned had no round left to make it, unless a
    // round made it already.
    if (roundsSpent) {
        for (const SplitPlan& plan : split.plans) {
            const SplitRecord::Applied* made = plan.ready() ? split.made(plan) : nullptr;
            split.skipped.push_back({plan, !plan.ready()     ? ""
                                           : made != nullptr ? madeIn(made->round)
                                                             : "no round is left to make it"});
        }
    }
    split.forgetAnchors();

    // No round inserted a copy, so the program is the one the pass was handed.
    if (split.rounds == 0)
        return Expected<Colouring>::Error(first.getError() + "\n  split: " + stopped);

    // Nothing coloured, so nothing was applied: every copy is still a move to
    // itself, and erasing them gives back the program the pass was handed.
    function.clearAttachedSSA();
    eraseSplitCopies(function);
    std::string note = "\n  split: tried " + std::to_string(split.rounds) + " round(s) and " +
                       copiesText(split.copies) + ", then " + stopped + "; the copies are removed";
    if (relift) {
        if (const std::string failed = liftAgain(function, lift); !failed.empty())
            note += "; " + failed;
    }
    if (!unplanned.empty()) {
        note += "\n  round " + std::to_string(split.rounds) + ": " +
                nested(withoutFunctionName(function, unplanned));
    }
    return Expected<Colouring>::Error(first.getError() + note);
}

/// Colour \p function as colourAndSplit does and, under classes=auto when that
/// is refused, colour its SGPRs alone, leaving every VGPR as the producer
/// numbered it. That colouring comes back with the refusal of every class; a
/// shadow run that made it gives the function back lifted as it was handed.
///
/// The one driver behind the pass and allocateRegisters, so the two cannot
/// disagree about what was tried or how a refusal reads.
Expected<Colouring> colourFunction(Function& function, const RegisterAllocationOptions& options,
                                   std::span<RegisterAllocator* const> chain, Report* report,
                                   SplitRecord& record) {
    // A round puts split copies in, and the driver keeps count from there, so
    // the program is walked for them once, for a function handed in with some.
    const bool copies = hasSplitCopies(function);
    record.hadCopies = copies;
    // A request no allocator can colour, whatever it is given, is refused as
    // it stands: no split round and no fallback would read it differently.
    Expected<Request> checked = checkRequest(function, options, copies);
    if (checked.hasError()) return Expected<Colouring>::Error(checked.getError());

    // When both classes are refused the SGPRs are lifted alone next, so
    // splitting that gives up need not lift both again first.
    const bool scalarsNext = options.scalarsAlone && options.allocate.contains(RegType::V) &&
                             options.allocate.contains(RegType::S);
    const LiftAsmRegistersToSSAOptions handed = liftedAs(function);
    Expected<Colouring> together = colourAndSplit(function, options, chain, report, record,
                                                  std::move(*checked), handed, !scalarsNext);
    if (together.hasValue() || !scalarsNext) return together;

    // Lifted alone, the SGPRs colour as classes=s colours them: every VGPR is
    // left physical, so nothing about one can refuse the run.
    LiftAsmRegistersToSSAOptions lift = handed;
    lift.classes = RegClassSet::only(RegType::S);
    function.clearAttachedSSA();
    Expected<LiftAttachedSSAResult> lifted = liftAsmRegistersToAttachedSSA(function, lift);
    RegisterAllocationOptions scalars = options;
    scalars.allocate = RegClassSet::only(RegType::S);
    scalars.split = RegisterAllocationOptions::Split::Off;
    if (!scalars.blockDumpPrefix.empty()) scalars.blockDumpPrefix += "sgprs.";
    Expected<Colouring> alone =
        lifted.hasError()
            ? Expected<Colouring>::Error("@" + function.getName() +
                                         ": the SGPRs do not lift alone: " + lifted.getError())
            : colourOnce(function, scalars, chain, report, nullptr, /*splitCopies=*/false);
    if (alone.hasError()) {
        // Give back the lift the pass was handed.
        std::string message = together.getError() + "\n  SGPRs alone: " +
                              nested(withoutFunctionName(function, alone.getError()));
        if (const std::string failed = liftAgain(function, handed); !failed.empty())
            message += "; " + failed;
        return Expected<Colouring>::Error(message);
    }
    alone->refusedTogether = together.getError();
    // A shadow colouring applied nothing, so the SGPR-only lift goes too.
    if (!options.applyToOperands) {
        if (const std::string failed = liftAgain(function, handed); !failed.empty()) {
            return Expected<Colouring>::Error(together.getError() +
                                              "\n  SGPRs alone: coloured, but " + failed);
        }
    }
    return alone;
}

}  // namespace

Expected<AllocationResult> allocateRegisters(Function& function, RegisterAllocator& allocator,
                                             const RegisterAllocationOptions& options,
                                             std::string* report) {
    RegisterAllocator* const chain[] = {&allocator};
    Report said;
    SplitRecord split;
    Expected<Colouring> colouring =
        colourFunction(function, options, chain, report != nullptr ? &said : nullptr, split);
    if (report != nullptr) *report = said.text();
    if (colouring.hasError()) return Expected<AllocationResult>::Error(colouring.getError());
    // As the pass does, so a later allocation does not take the copies this
    // one kept for split copies of its own to erase.
    if (split.hadCopies) clearSplitCopyMarks(function);
    return std::move(colouring->result);
}

class RegisterAllocationPassImpl : public Pass {
   public:
    static char ID;

    RegisterAllocationPassImpl(RegisterAllocationOptions options,
                               std::unique_ptr<RegisterAllocator> allocator)
        : options_(std::move(options)), allocator_(std::move(allocator)) {}

    const char* getName() const override {
        return "Register Allocation";
    }

    PassID getPassID() const override {
        return &RegisterAllocationPassImpl::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager&) override {
        if (const BasicBlock* excluded = findExcludedBlock(func, passCtx)) {
            missed(passCtx, "@" + func.getName() + ": basic-block filtering excludes ^" +
                                excluded->getLabel() +
                                "; register allocation needs the whole "
                                "function");
            return preserveCFGAnalyses();
        }

        if (!func.hasAttachedSSA()) {
            missed(passCtx, "@" + func.getName() + ": no attached SSA; nothing to colour");
            return preserveCFGAnalyses();
        }

        // The allocators to try, in order: the injected one, or every name in
        // the options. A chain is tried until one colours the function, and
        // only that one's colouring is applied.
        std::vector<std::unique_ptr<RegisterAllocator>> created;
        std::vector<RegisterAllocator*> chain;
        if (allocator_ != nullptr) {
            chain.push_back(allocator_.get());
        } else {
            for (const std::string& name : splitList(options_.allocator, '+')) {
                std::unique_ptr<RegisterAllocator> allocator =
                    AllocatorRegistry::createAllocator(name);
                if (allocator == nullptr) {
                    missed(passCtx,
                           "@" + func.getName() + ": allocator '" + name + "' is not registered");
                    return preserveCFGAnalyses();
                }
                chain.push_back(allocator.get());
                created.push_back(std::move(allocator));
            }
            if (chain.empty()) {
                missed(passCtx, "@" + func.getName() + ": no allocator named");
                return preserveCFGAnalyses();
            }
        }

        // The free driver takes only options, so capabilities reach the rules
        // through them. Only the pass has a PassContext to read them from.
        RegisterAllocationOptions options = options_;
        options.caps = passCtx.getAsmCapsConfig();

        emitRuleAudit(func, passCtx, options);

        Report report;
        SplitRecord split;
        Expected<Colouring> colouring = colourFunction(func, options, chain, &report, split);
        // Where splitting could edit, the rounds say what they did with each
        // plan; elsewhere the plans are only advice. A request refused before
        // any colouring was tried has neither.
        const auto emitRefusedSplits = [&]() {
            if (!split.attempted) return;
            if (split.edits)
                emitSplits(func, passCtx, split, /*coloured=*/false);
            else
                emitSplitAdvice(func, passCtx, split.plans);
        };
        if (colouring.hasError()) {
            missed(passCtx, colouring.getError());
            emitRefusedSplits();
            return preserveCFGAnalyses();
        }
        // Under classes=auto the SGPRs may have been coloured alone, once every
        // class together was refused. That refusal is still the reason the
        // VGPRs kept the producer's registers.
        const bool scalarsAlone = !colouring->refusedTogether.empty();
        if (scalarsAlone) {
            emitRemark(passCtx, {OptimizationRemark::Kind::Missed, kPassName, "ClassesRefused",
                                 colouring->refusedTogether});
            emitRefusedSplits();
        }
        if (const std::string text = report.text(); !text.empty()) {
            emitRemark(passCtx,
                       {OptimizationRemark::Kind::Analysis, kPassName, "ShadowReport", text});
        }
        if (!scalarsAlone) emitSplits(func, passCtx, split, /*coloured=*/true);

        std::string summary = "@" + func.getName() + ": coloured " +
                              std::to_string(colouring->result.valueCount()) + " value(s) with " +
                              colouring->winner->name();
        if (!colouring->refusals.empty()) {
            summary += " after";
            for (size_t i = 0; i < colouring->refusals.size(); ++i)
                summary += std::string(i == 0 ? " " : ", ") + chain[i]->name();
            summary += " refused";
        }
        if (!colouring->bankNote.empty()) summary += ", with " + colouring->bankNote;
        if (!colouring->occupancyNote.empty()) summary += ", " + colouring->occupancyNote;
        if (scalarsAlone)
            summary += ", SGPRs alone, since colouring both classes was refused";
        else if (split.rounds > 0)
            summary += ", after " + std::to_string(split.rounds) + " round(s) of splitting";
        if (options_.applyToOperands) {
            emitRemark(passCtx, {OptimizationRemark::Kind::Passed, kPassName, "AllocatedRegisters",
                                 summary});
        } else {
            emitRemark(passCtx, {OptimizationRemark::Kind::Analysis, kPassName, "ShadowColoring",
                                 summary + " (shadow, not applied)"});
        }
        // From here on the copies the colouring kept are moves like any other.
        if (split.hadCopies) clearSplitCopyMarks(func);
        return preserveCFGAnalyses();
    }

   private:
    /// After the rounds: a Split remark per split whose copies the colouring
    /// kept, and a SplitNotKept remark per split they planned and did not keep,
    /// saying why. \p coloured says whether a round's colouring was applied.
    static void emitSplits(const Function& func, const PassContext& passCtx,
                           const SplitRecord& split, bool coloured) {
        const std::string name = "@" + func.getName() + ": ";
        for (const SplitRecord::Applied& applied : split.applied) {
            const std::string what = "split in round " + std::to_string(applied.round) + ": " +
                                     describeSplitPlan(applied.plan);
            if (!coloured) {
                emitRemark(passCtx, {OptimizationRemark::Kind::Missed, kPassName, "SplitNotKept",
                                     name + what +
                                         "; undone, since no round coloured the "
                                         "function"});
            } else if (applied.kept == 0) {
                emitRemark(passCtx, {OptimizationRemark::Kind::Missed, kPassName, "SplitNotKept",
                                     name + what +
                                         "; the colouring needed none of its copies, "
                                         "so they were erased"});
            } else {
                emitRemark(passCtx, {OptimizationRemark::Kind::Passed, kPassName, "Split",
                                     name + what + "; kept " + std::to_string(applied.kept)});
            }
        }
        // A refusal that comes back in a later round plans the same split again.
        std::vector<std::string> said;
        for (const SplitRecord::Skipped& skipped : split.skipped) {
            std::string text = name + "did not split " + describeSplitPlan(skipped.plan);
            if (!skipped.why.empty()) text += "; " + skipped.why;
            if (std::find(said.begin(), said.end(), text) != said.end()) continue;
            said.push_back(text);
            emitRemark(passCtx,
                       {OptimizationRemark::Kind::Missed, kPassName, "SplitNotKept", text});
        }
    }

    /// A SplitAdvice remark per refusal saying which split would reach it, then
    /// one counting them by kind, so a corpus run can be added up.
    static void emitSplitAdvice(const Function& func, const PassContext& passCtx,
                                const std::vector<SplitPlan>& plans) {
        const std::string name = "@" + func.getName() + ": ";
        if (plans.empty()) {
            emitRemark(passCtx, {OptimizationRemark::Kind::Analysis, kPassName, "SplitAdvice",
                                 name + "split advice: no refusal named a block it could not "
                                        "place, so no split is planned"});
            return;
        }
        std::array<size_t, kSplitKindCount> byKind{};
        std::array<size_t, kSplitKindCount> ready{};
        size_t none = 0;
        size_t mergesRefused = 0;
        for (const SplitPlan& plan : plans) {
            emitRemark(passCtx, {OptimizationRemark::Kind::Analysis, kPassName, "SplitAdvice",
                                 name + "split advice for " + describeSplitPlan(plan)});
            if (plan.mergeRefused) ++mergesRefused;
            if (!plan.kind.has_value()) {
                ++none;
                continue;
            }
            ++byKind[static_cast<size_t>(*plan.kind)];
            if (plan.ready()) ++ready[static_cast<size_t>(*plan.kind)];
        }
        // Only the kinds that are built can be ready.
        std::string tally = name + "split advice:";
        for (const SplitKind kind :
             {SplitKind::Merge, SplitKind::Region, SplitKind::Local, SplitKind::Use}) {
            const size_t index = static_cast<size_t>(kind);
            tally += std::string(kind == SplitKind::Merge ? " " : ", ") + splitKindName(kind) +
                     " " + std::to_string(byKind[index]);
            if (kind == SplitKind::Merge || kind == SplitKind::Local)
                tally += " (" + std::to_string(ready[index]) + " ready)";
        }
        tally += ", none " + std::to_string(none);
        if (mergesRefused > 0)
            tally += "; " + std::to_string(mergesRefused) + " with a merge split a rule refuses";
        emitRemark(passCtx, {OptimizationRemark::Kind::Analysis, kPassName, "SplitAdvice", tally});
    }

    /// Report where the producer's own colouring already breaks a rule.
    ///
    /// Lives in the pass rather than in allocateRegisters because emitting a
    /// remark needs a PassContext, which the free driver does not have. Runs
    /// against the producer's registers, so a finding is about the *input*: if
    /// this fires on a corpus the rule is not ready to be made Active, since
    /// verifyAllocation would then refuse those kernels outright.
    static void emitRuleAudit(const Function& func, const PassContext& passCtx,
                              const RegisterAllocationOptions& options) {
        if (!passCtx.getRemarksEnabled()) return;

        // A bad request is reported by allocateRegisters a moment later, so this
        // stays quiet rather than duplicating the diagnostic.
        Expected<AllocationRules> resolved =
            resolveRules(func, options, splitMakesCopies(options) && hasSplitCopies(func));
        if (resolved.hasError() || resolved->empty()) return;

        for (const std::string& finding : auditRules(func, createLegacyColoring(func), *resolved)) {
            emitRemark(passCtx, {OptimizationRemark::Kind::Analysis, kPassName, "RuleAudit",
                                 finding + "; producer colouring already violates this rule"});
        }
    }

    RegisterAllocationOptions options_;
    std::unique_ptr<RegisterAllocator> allocator_;
};

char RegisterAllocationPassImpl::ID = 0;

class RegisterAllocationNotRunPassImpl : public Pass {
   public:
    static char ID;

    explicit RegisterAllocationNotRunPassImpl(std::string reason) : reason_(std::move(reason)) {}

    const char* getName() const override {
        return "Register Allocation Not Run";
    }

    PassID getPassID() const override {
        return &RegisterAllocationNotRunPassImpl::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager&) override {
        missed(passCtx, "@" + func.getName() + ": " + reason_);
        return PreservedAnalyses::all();
    }

   private:
    std::string reason_;
};

char RegisterAllocationNotRunPassImpl::ID = 0;

std::unique_ptr<Pass> createRegisterAllocationPass(RegisterAllocationOptions options,
                                                   std::unique_ptr<RegisterAllocator> allocator) {
    return std::make_unique<RegisterAllocationPassImpl>(std::move(options), std::move(allocator));
}

std::unique_ptr<Pass> createRegisterAllocationNotRunPass(std::string reason) {
    return std::make_unique<RegisterAllocationNotRunPassImpl>(std::move(reason));
}

}  // namespace stinkytofu
