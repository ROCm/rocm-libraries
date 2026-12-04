// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRulesRegistry.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterAllocationConfig.hpp"

using namespace stinkytofu;

namespace {

using Dialect = RegisterAllocationDialect;
using Mode = RegisterAllocationMode;
using Unbankable = RegisterAllocationOptions::UnbankableOperands;
using Quadrant = RegisterAllocationOptions::Quadrant;
using Matrix = RegisterAllocationOptions::Matrix;

RegisterAllocationConfig parsed(std::string_view text, Dialect dialect = Dialect::Kernel) {
    Expected<RegisterAllocationConfig> config = parseRegisterAllocationConfig(text, dialect);
    EXPECT_FALSE(config.hasError()) << text << ": " << config.getError();
    return config.hasError() ? RegisterAllocationConfig{} : *config;
}

std::string errorOf(std::string_view text, Dialect dialect = Dialect::Kernel) {
    Expected<RegisterAllocationConfig> config = parseRegisterAllocationConfig(text, dialect);
    EXPECT_TRUE(config.hasError()) << text << " should not parse";
    return config.hasError() ? config.getError() : std::string{};
}

std::string canonical(std::string_view text) {
    return canonicalRegisterAllocationConfig(parsed(text));
}

}  // namespace

TEST(RegisterAllocationConfigTest, AKernelDefaultsToOffAndToEveryWayOfRescuingARefusal) {
    // Allocating as many kernels as possible comes first: both classes, the
    // compacting chain, matrix operands by shape and then the pin, other banks,
    // and every split that is built.
    const RegisterAllocationConfig config = parsed("");
    EXPECT_EQ(config.mode, Mode::Off);
    EXPECT_EQ(config.options.allocate, RegClassSet::all());
    EXPECT_FALSE(config.options.scalarsAlone);
    EXPECT_EQ(config.options.allocator,
              "greedy-compact+greedy-compact-largest+greedy-compact-program");
    EXPECT_EQ(config.options.unbankableOperands, Unbankable::Auto);
    EXPECT_EQ(config.options.quadrant, Quadrant::Auto);
    EXPECT_EQ(config.options.matrix, Matrix::Auto);
    EXPECT_EQ(config.options.split, RegisterAllocationOptions::Split::All);
    EXPECT_EQ(config.options.occupancy, RegisterAllocationOptions::Occupancy::First);
    EXPECT_FALSE(config.options.applyToOperands);
    EXPECT_TRUE(config.options.verify);
    EXPECT_FALSE(config.options.report);
    // Every default is left out of the spelling.
    EXPECT_EQ(canonical("3,classes=vs,matrix=auto,quadrant=auto,split=all"), "3");
}

TEST(RegisterAllocationConfigTest, TheToolDefaultsToShadowingVgprsWithGreedy) {
    const RegisterAllocationConfig config = parsed("", Dialect::Tool);
    EXPECT_EQ(config.mode, Mode::Shadow);
    EXPECT_EQ(config.options.allocate, RegClassSet::only(RegType::V));
    EXPECT_EQ(config.options.allocator, "greedy");
    EXPECT_EQ(config.options.unbankableOperands, Unbankable::Auto);
    EXPECT_FALSE(config.options.applyToOperands);
    // The tool colours what it is told, and nothing else.
    EXPECT_FALSE(config.options.scalarsAlone);
    EXPECT_EQ(config.options.matrix, Matrix::Pin);
    EXPECT_EQ(config.options.quadrant, Quadrant::Any);
    EXPECT_EQ(config.options.split, RegisterAllocationOptions::Split::Off);
}

TEST(RegisterAllocationConfigTest, AModeIsAWordADigitOrTheModeKey) {
    for (const char* text : {"apply", "2", "mode=apply", "mode=2"}) {
        const RegisterAllocationConfig config = parsed(text);
        EXPECT_EQ(config.mode, Mode::Apply) << text;
        EXPECT_TRUE(config.options.applyToOperands) << text;
    }
    EXPECT_EQ(parsed("shadow").mode, Mode::Shadow);
    EXPECT_FALSE(parsed("shadow").options.applyToOperands);
    EXPECT_EQ(parsed("force").mode, Mode::Force);
    EXPECT_TRUE(parsed("force").options.applyToOperands);
    EXPECT_EQ(parsed("classes=vs,3").mode, Mode::Force);
}

TEST(RegisterAllocationConfigTest, TwoDifferentModesAreAnError) {
    EXPECT_NE(errorOf("apply,shadow").find("two modes"), std::string::npos);
    EXPECT_EQ(parsed("apply,2").mode, Mode::Apply);
}

TEST(RegisterAllocationConfigTest, EveryKeyReachesTheOptions) {
    const RegisterAllocationConfig config = parsed(
        "apply,classes=vs,allocator=greedy-compact-freedom+greedy,unbankable=hold,"
        "quadrant=prefer,rules=A+B,rules=C,noRule=D,ruleAudit,noRules,pinReg=s0:3+v5,"
        "pinReg=s9,regionEnd=^loop,noVerify");
    const RegisterAllocationOptions& options = config.options;
    EXPECT_EQ(options.allocate, RegClassSet::all());
    EXPECT_EQ(options.allocator, "greedy-compact-freedom+greedy");
    EXPECT_EQ(options.unbankableOperands, Unbankable::Hold);
    EXPECT_EQ(options.quadrant, Quadrant::Prefer);
    EXPECT_EQ(options.rules.activate, (std::vector<std::string>{"A", "B", "C"}));
    EXPECT_EQ(options.rules.disable, (std::vector<std::string>{"D"}));
    EXPECT_TRUE(options.rules.auditAll);
    EXPECT_TRUE(options.rules.disableAll);
    ASSERT_EQ(options.pinRegisters.size(), 3u);
    EXPECT_EQ(options.pinRegisters[0].regClass, RegType::S);
    EXPECT_EQ(options.pinRegisters[0].end, 3u);
    EXPECT_EQ(options.pinRegisters[1].regClass, RegType::V);
    EXPECT_EQ(options.pinRegisters[1].start, 5u);
    EXPECT_EQ(options.regionEnd, "loop");
    EXPECT_FALSE(options.verify);
    EXPECT_TRUE(parsed("rules=all").options.rules.activateAll);
}

TEST(RegisterAllocationConfigTest, TheQuadrantCanBePlanned) {
    EXPECT_EQ(parsed("quadrant=plan").options.quadrant, Quadrant::Plan);
    EXPECT_EQ(canonical("3,quadrant=plan"), "3,quadrant=plan");
    EXPECT_EQ(canonical("3,quadrant=prefer"), "3,quadrant=prefer");
}

TEST(RegisterAllocationConfigTest, OccupancyKeepsTheFirstColouringUnlessAskedForTheBest) {
    using Occupancy = RegisterAllocationOptions::Occupancy;
    EXPECT_EQ(parsed("").options.occupancy, Occupancy::First);
    EXPECT_EQ(parsed("occupancy=best").options.occupancy, Occupancy::Best);
    EXPECT_EQ(parsed("occupancy=best", Dialect::Tool).options.occupancy, Occupancy::Best);
    EXPECT_EQ(canonical("3,occupancy=first"), "3");
    // After quadrant=.
    EXPECT_EQ(canonical("occupancy=best,3,quadrant=prefer"), "3,quadrant=prefer,occupancy=best");
    EXPECT_NE(errorOf("occupancy=most").find("first or best"), std::string::npos);
}

TEST(RegisterAllocationConfigTest, SplitLoopCopiesBoundsTheCopiesKeptInLoops) {
    EXPECT_EQ(parsed("").options.splitLoopCopies, 256u);
    EXPECT_EQ(parsed("splitLoopCopies=0").options.splitLoopCopies, 0u);
    EXPECT_EQ(parsed("split=all,splitLoopCopies=8").options.splitLoopCopies, 8u);
    // After splitCopies=.
    EXPECT_EQ(canonical("2,splitLoopCopies=8,split=merges,splitCopies=8"),
              "2,split=merges,splitCopies=8,splitLoopCopies=8");
    EXPECT_EQ(canonical("2,split=all,splitLoopCopies=256"), "2");
    for (const char* bad : {"splitLoopCopies=", "splitLoopCopies=-1", "splitLoopCopies=many"}) {
        const std::string error = errorOf(bad);
        EXPECT_NE(error.find("a whole number from 0"), std::string::npos) << bad << ": " << error;
    }
}

TEST(RegisterAllocationConfigTest, TheQuadrantCanBeChosenAtARefusal) {
    EXPECT_EQ(parsed("").options.quadrant, Quadrant::Auto);
    EXPECT_EQ(parsed("quadrant=auto", Dialect::Tool).options.quadrant, Quadrant::Auto);
    EXPECT_EQ(canonical("quadrant=auto,3"), "3");
    EXPECT_EQ(canonical("3,quadrant=any"), "3,quadrant=any");
}

TEST(RegisterAllocationConfigTest, TheMatrixPlacementDefaultsToAutoInAKernelAndThePinInTheTool) {
    EXPECT_EQ(parsed("").options.matrix, Matrix::Auto);
    EXPECT_EQ(parsed("", Dialect::Tool).options.matrix, Matrix::Pin);
    EXPECT_EQ(parsed("matrix=pin").options.matrix, Matrix::Pin);
    EXPECT_EQ(parsed("matrix=accumulators").options.matrix, Matrix::Accumulators);
    EXPECT_EQ(parsed("matrix=shape").options.matrix, Matrix::Shape);
    EXPECT_EQ(parsed("matrix=auto", Dialect::Tool).options.matrix, Matrix::Auto);
}

TEST(RegisterAllocationConfigTest, TheMatrixPlacementIsSpelledOnlyWhenItIsNotTheDefault) {
    EXPECT_EQ(canonical("3,matrix=auto"), "3");
    EXPECT_EQ(canonical("3,matrix=pin"), "3,matrix=pin");
    EXPECT_EQ(canonical("3,matrix=shape"), "3,matrix=shape");
    EXPECT_EQ(canonical("3,matrix=accumulators"), "3,matrix=accumulators");
    // After unbankable= and before quadrant=, so it reads as the plan spells it.
    EXPECT_EQ(canonical("quadrant=plan,3,matrix=shape,unbankable=hold"),
              "3,unbankable=hold,matrix=shape,quadrant=plan");
    EXPECT_EQ(canonical(canonical("3,matrix=pin,quadrant=plan")), "3,matrix=pin,quadrant=plan");
}

TEST(RegisterAllocationConfigTest, NamingAMatrixRuleKeepsThePin) {
    // The spelling from before matrix= removes the pin by name. It works
    // under the pin, so a kernel that names a matrix rule keeps it, and the
    // spelling it is given is the shortest one.
    EXPECT_EQ(parsed("3,noRule=ProducerPinMatrix").options.matrix, Matrix::Pin);
    EXPECT_EQ(canonical("3,noRule=ProducerPinMatrix"), "3,noRule=ProducerPinMatrix");
    EXPECT_EQ(canonical("3,matrix=pin,noRule=ProducerPinMatrix"), "3,noRule=ProducerPinMatrix");
    // A rule outside the matrix roles leaves the default placement alone.
    EXPECT_EQ(parsed("3,noRule=WmmaAccumulatorReuse").options.matrix, Matrix::Auto);
}

TEST(RegisterAllocationConfigTest, SettingEveryRuleAtOnceKeepsThePin) {
    // rules=all, noRules and ruleAudit set the matrix rules with every other,
    // as naming one does, so a kernel that writes one keeps the pin.
    for (const char* word : {"rules=all", "noRules", "ruleAudit"}) {
        const std::string text = std::string("3,") + word;
        EXPECT_EQ(parsed(text).options.matrix, Matrix::Pin) << text;
        EXPECT_EQ(canonical(text), text) << text;
    }
    EXPECT_EQ(canonical("3,matrix=pin,rules=all"), "3,rules=all");
}

TEST(RegisterAllocationConfigTest, AMatrixPlacementOtherThanThePinCannotSetEveryRule) {
    const std::string error = errorOf("3,matrix=shape,noRules");
    EXPECT_NE(error.find("matrix=shape sets the matrix rules itself, so it cannot be combined "
                         "with noRules"),
              std::string::npos)
        << error;
    EXPECT_NE(errorOf("3,matrix=auto,rules=all").find("rules=all"), std::string::npos);
    const std::string tool = errorOf("apply,matrix=accumulators,ruleAudit", Dialect::Tool);
    EXPECT_NE(tool.find("ruleAudit"), std::string::npos) << tool;
}

TEST(RegisterAllocationConfigTest, ClassesAutoColoursBothClassesAndFallsBackToTheScalars) {
    EXPECT_FALSE(parsed("").options.scalarsAlone);
    EXPECT_FALSE(parsed("", Dialect::Tool).options.scalarsAlone);
    const RegisterAllocationConfig kernel = parsed("3,classes=auto");
    EXPECT_EQ(kernel.options.allocate, RegClassSet::all());
    EXPECT_TRUE(kernel.options.scalarsAlone);
    const RegisterAllocationConfig tool = parsed("apply,classes=auto", Dialect::Tool);
    EXPECT_EQ(tool.options.allocate, RegClassSet::all());
    EXPECT_TRUE(tool.options.scalarsAlone);
    // The last classes= wins, auto or not.
    EXPECT_FALSE(parsed("classes=auto,classes=vs").options.scalarsAlone);
    EXPECT_TRUE(parsed("classes=v,classes=auto").options.scalarsAlone);
    EXPECT_EQ(canonical("3,classes=auto"), "3,classes=auto");
    EXPECT_EQ(canonical("3,classes=vs"), "3");
    EXPECT_EQ(canonical(canonical("split=merges,2,classes=auto")), "2,classes=auto,split=merges");
}

TEST(RegisterAllocationConfigTest, SplittingIsMadeInAKernelAndOffInTheToolUntilAskedFor) {
    using Split = RegisterAllocationOptions::Split;
    EXPECT_EQ(parsed("").options.split, Split::All);
    EXPECT_EQ(parsed("", Dialect::Tool).options.split, Split::Off);
    EXPECT_EQ(parsed("split=off").options.split, Split::Off);
    EXPECT_EQ(parsed("split=report").options.split, Split::Report);
    EXPECT_EQ(parsed("split=merges").options.split, Split::Merges);
    EXPECT_EQ(parsed("split=all").options.split, Split::All);
    // The rounds run inside the allocation pass, so the tool takes it too.
    EXPECT_EQ(parsed("split=merges", Dialect::Tool).options.split, Split::Merges);
    EXPECT_EQ(parsed("split=all", Dialect::Tool).options.split, Split::All);
    EXPECT_EQ(canonical("2,split=off"), "2,split=off");
    EXPECT_EQ(canonical("split=all,2"), "2");
    // After occupancy= and before the rule lists.
    EXPECT_EQ(canonical("split=report,2,rules=A,occupancy=best"),
              "2,occupancy=best,split=report,rules=A");
    EXPECT_NE(errorOf("split=some").find("off, report, merges or all"), std::string::npos);
    // Designed, but not built: refused by name rather than read as another kind.
    const std::string loops = errorOf("split=loops");
    EXPECT_NE(loops.find("not built yet"), std::string::npos) << loops;
}

TEST(RegisterAllocationConfigTest, SplittingIsBoundedByRoundsAndCopies) {
    const RegisterAllocationOptions defaults = parsed("").options;
    EXPECT_EQ(defaults.splitRounds, 16u);
    EXPECT_EQ(defaults.splitCopies, 1024u);
    const RegisterAllocationOptions bounded =
        parsed("split=merges,splitRounds=1,splitCopies=8").options;
    EXPECT_EQ(bounded.splitRounds, 1u);
    EXPECT_EQ(bounded.splitCopies, 8u);
    // Only what differs, after split=.
    EXPECT_EQ(canonical("2,splitCopies=8,split=merges,splitRounds=16"),
              "2,split=merges,splitCopies=8");
    EXPECT_EQ(canonical("2,splitCopies=1024,split=all,splitRounds=3"), "2,splitRounds=3");
    for (const char* bad : {"splitRounds=0", "splitCopies=", "splitRounds=two", "splitCopies=-1"}) {
        const std::string error = errorOf(bad);
        EXPECT_NE(error.find("a whole number from 1"), std::string::npos) << bad << ": " << error;
    }
}

TEST(RegisterAllocationConfigTest, AMatrixPlacementOtherThanThePinCannotNameAMatrixRule) {
    // What TensileLite sees when it validates a YAML, before any kernel or
    // architecture: the names come from every registered table.
    ASSERT_FALSE(AllocationRulesRegistry::matrixRuleNames().empty());
    const std::string error = errorOf("3,matrix=shape,rules=ProducerShapeMatrix");
    EXPECT_NE(error.find("matrix=shape sets the matrix rules itself"), std::string::npos) << error;
    EXPECT_NE(error.find("ProducerShapeMatrix"), std::string::npos) << error;
    EXPECT_NE(errorOf("3,matrix=auto,noRule=ProducerPinMatrix").find("ProducerPinMatrix"),
              std::string::npos);

    // A rule outside the matrix roles is still the configuration's to force,
    // and the pin keeps the spelling that names the matrix rules itself.
    EXPECT_EQ(parsed("3,matrix=shape,noRule=WmmaAccumulatorReuse").options.matrix, Matrix::Shape);
    EXPECT_EQ(parsed("3,rules=ProducerShapeMatrix,noRule=ProducerPinMatrix").options.matrix,
              Matrix::Pin);
}

TEST(RegisterAllocationConfigTest, BlanksAndEmptyWordsAreIgnored) {
    const RegisterAllocationConfig config = parsed(" apply , classes = vs ,");
    EXPECT_EQ(config.mode, Mode::Apply);
    EXPECT_EQ(config.options.allocate, RegClassSet::all());
}

TEST(RegisterAllocationConfigTest, BlanksAroundTheWordsOfAListAreIgnored) {
    // The words joined with '+' are trimmed as the list's own are, so the
    // spelling with blanks canonicalizes to the one without, which parses back
    // to itself, and the matrix rule it names keeps the pin.
    const std::string spaced = canonical(
        "3, noRule = ProducerPinMatrix + WmmaAccumulatorReuse , allocator = greedy + "
        "greedy-compact, pinReg = s4 + s0:1 +");
    EXPECT_EQ(spaced, canonical("3,noRule=ProducerPinMatrix+WmmaAccumulatorReuse,"
                                "allocator=greedy+greedy-compact,pinReg=s4+s0:1"));
    EXPECT_EQ(spaced.find(' '), std::string::npos) << spaced;
    EXPECT_EQ(canonical(spaced), spaced);
    EXPECT_EQ(parsed("3,noRule= ProducerPinMatrix ").options.matrix, Matrix::Pin);
}

TEST(RegisterAllocationConfigTest, AnUnknownWordIsAnErrorThatNamesIt) {
    EXPECT_NE(errorOf("apply,clases=vs").find("'clases=vs'"), std::string::npos);
    EXPECT_NE(errorOf("hybrid").find("'hybrid'"), std::string::npos);
}

TEST(RegisterAllocationConfigTest, ABadValueSaysWhatTheKeyTakes) {
    EXPECT_NE(errorOf("unbankable=freeze").find("hold, allocate or auto"), std::string::npos);
    EXPECT_NE(errorOf("classes=x").find("s, v, vs or auto"), std::string::npos);
    EXPECT_NE(errorOf("quadrant=strict").find("any, prefer, plan or auto"), std::string::npos);
    EXPECT_NE(errorOf("matrix=free").find("pin, accumulators, shape or auto"), std::string::npos);
    EXPECT_NE(errorOf("mode=7").find("0..3"), std::string::npos);
    EXPECT_NE(errorOf("pinReg=x3").find("'x3'"), std::string::npos);
    // The range that is wrong, not the whole list.
    const std::string pinError = errorOf("pinReg=v0:3+x2");
    EXPECT_NE(pinError.find("not 'x2'"), std::string::npos) << pinError;
    EXPECT_EQ(pinError.find("v0:3"), std::string::npos) << pinError;
    EXPECT_NE(errorOf("regionEnd=").find("label"), std::string::npos);
}

TEST(RegisterAllocationConfigTest, AnUnregisteredAllocatorIsAnError) {
    const std::string error = errorOf("allocator=greedy+nope");
    EXPECT_NE(error.find("'nope'"), std::string::npos);
    EXPECT_NE(error.find("greedy-compact"), std::string::npos) << "lists what is registered";
}

TEST(RegisterAllocationConfigTest, DiagnosticFlagsBelongToTheToolOnly) {
    for (const char* flag : {"report", "emitRegisterMap", "emitSymbolBreadcrumbs"}) {
        EXPECT_NE(errorOf(std::string("apply,") + flag).find("stinkytofu-opt"), std::string::npos)
            << flag;
    }
    EXPECT_NE(errorOf("apply,dumpBlocks=out/blocks.").find("StinkyTofuRegisterAllocationDump"),
              std::string::npos);
    const RegisterAllocationConfig config = parsed(
        "apply,report,emitRegisterMap,emitSymbolBreadcrumbs,dumpBlocks=out/blocks.", Dialect::Tool);
    EXPECT_TRUE(config.options.report);
    EXPECT_TRUE(config.options.emitRegisterMap);
    EXPECT_TRUE(config.options.emitSymbolBreadcrumbs);
    EXPECT_EQ(config.options.blockDumpPrefix, "out/blocks.");
    EXPECT_NE(errorOf("dumpBlocks=", Dialect::Tool).find("a path prefix"), std::string::npos);
}

TEST(RegisterAllocationConfigTest, TheToolRefusesModeOff) {
    EXPECT_NE(errorOf("off", Dialect::Tool).find("leave the pass out"), std::string::npos);
}

TEST(RegisterAllocationConfigTest, CanonicalSpellingDropsDefaultsAndUsesTheDigit) {
    EXPECT_EQ(canonical("apply"), "2");
    EXPECT_EQ(canonical("2,classes=vs,allocator=greedy-compact+greedy-compact-largest+"
                        "greedy-compact-program"),
              "2");
    EXPECT_EQ(canonical("2,classes=s"), "2,classes=s");
    EXPECT_EQ(canonical("mode=apply,allocator=greedy-compact,unbankable=auto,quadrant=auto"),
              "2,allocator=greedy-compact");
    EXPECT_EQ(canonical("shadow"), "1");
    EXPECT_EQ(canonical("force"), "3");
}

TEST(RegisterAllocationConfigTest, CanonicalSpellingOfModeOffIsZeroWhateverElseIsSet) {
    EXPECT_EQ(canonical(""), "0");
    EXPECT_EQ(canonical("off,classes=vs,unbankable=hold"), "0");
}

TEST(RegisterAllocationConfigTest, CanonicalSpellingHasAFixedOrderAndSortedLists) {
    EXPECT_EQ(canonical("noVerify,quadrant=prefer,classes=s,3,rules=B+A,pinReg=v5+s0:3,"
                        "unbankable=hold,noRule=Z,regionEnd=end,rules=A"),
              "3,classes=s,unbankable=hold,quadrant=prefer,rules=A+B,noRule=Z,pinReg=s0:3+v5,"
              "regionEnd=end,noVerify");
    EXPECT_EQ(canonical("2,rules=B,rules=all"), "2,rules=all+B");
}

TEST(RegisterAllocationConfigTest, CanonicalSpellingKeepsTheAllocatorChainInOrder) {
    EXPECT_EQ(canonical("2,allocator=greedy+greedy-compact"), "2,allocator=greedy+greedy-compact");
}

TEST(RegisterAllocationConfigTest, CanonicalSpellingParsesBackToItself) {
    for (const char* text : {"apply", "shadow,classes=vs", "force,unbankable=allocate,noVerify",
                             "2,quadrant=prefer,pinReg=s4+s0:1,regionEnd=^loop",
                             "2,split=merges,splitRounds=2,splitCopies=16",
                             "1,allocator=greedy-compact-freedom+greedy,rules=all,ruleAudit"}) {
        const std::string once = canonical(text);
        EXPECT_EQ(canonical(once), once) << text;
    }
}

namespace {

/// Every setting a kernel's configuration can carry, with lists sorted and the
/// held registers as the set they hold, so two configurations that mean the
/// same compare equal.
std::string meaningOf(const RegisterAllocationConfig& config) {
    const RegisterAllocationOptions& options = config.options;
    std::vector<std::string> activate = options.rules.activate;
    std::vector<std::string> disable = options.rules.disable;
    std::sort(activate.begin(), activate.end());
    std::sort(disable.begin(), disable.end());
    std::set<std::pair<std::string, uint32_t>> held;
    for (const AllocationScope::HeldRange& range : options.pinRegisters) {
        for (uint32_t index = range.start; index <= range.end; ++index)
            held.emplace(regTypeToString(range.regClass), index);
    }
    std::ostringstream text;
    text << static_cast<int>(config.mode) << ' ' << options.allocate.contains(RegType::V)
         << options.allocate.contains(RegType::S) << options.scalarsAlone << ' '
         << options.allocator << ' ' << unbankableOperandsName(options.unbankableOperands) << ' '
         << matrixPlacementName(options.matrix) << ' ' << quadrantName(options.quadrant) << ' '
         << occupancyName(options.occupancy) << ' ' << splitName(options.split) << ' '
         << options.splitRounds << ' ' << options.splitCopies << ' ' << options.splitLoopCopies
         << ' ' << options.rules.activateAll << options.rules.disableAll << options.rules.auditAll;
    for (const std::string& name : activate) text << " +" << name;
    for (const std::string& name : disable) text << " -" << name;
    for (const auto& [regClass, index] : held) text << ' ' << regClass << index;
    text << " end=" << options.regionEnd << ' ' << options.verify;
    return text.str();
}

}  // namespace

TEST(RegisterAllocationConfigTest, CanonicalSpellingMeansWhatItWasWrittenFrom) {
    for (const char* text :
         {"apply", "shadow,classes=vs", "force,unbankable=allocate,noVerify",
          "2,quadrant=prefer,pinReg=s4+s0:1,regionEnd=^loop", "2,pinReg=s0:3+s2:5+s6+v1+v3",
          "2,split=merges,splitRounds=0002,splitCopies=16",
          "3,classes=s,occupancy=best,splitLoopCopies=0,matrix=shape",
          "1,allocator=greedy-compact-freedom+greedy,rules=all,ruleAudit",
          "2,rules=B+A,noRule=C,noRules", "3,classes=auto,matrix=auto,quadrant=auto,split=all"}) {
        const RegisterAllocationConfig written = parsed(text);
        const RegisterAllocationConfig back = parsed(canonicalRegisterAllocationConfig(written));
        EXPECT_EQ(meaningOf(back), meaningOf(written)) << text;
    }
}

TEST(RegisterAllocationConfigTest, CanonicalSpellingWritesHeldRangesThatTouchAsOne) {
    EXPECT_EQ(canonical("2,pinReg=s0:3+s2:5+s6+v1+v3"), "2,pinReg=s0:6+v1+v3");
    EXPECT_EQ(canonical("2,pinReg=v4:7+v0:3"), "2,pinReg=v0:7");
}

TEST(RegisterAllocationConfigTest, ARegionEndIsItsLabelWithOrWithoutTheCaret) {
    EXPECT_EQ(parsed("2,regionEnd=^loop").options.regionEnd, "loop");
    EXPECT_EQ(canonical("2,regionEnd=^loop"), "2,regionEnd=loop");
    EXPECT_EQ(canonical("2,regionEnd=loop"), "2,regionEnd=loop");
    EXPECT_NE(errorOf("2,regionEnd=^").find("takes a block label"), std::string::npos);
    // One caret is dropped, and the blanks around the label with it, so the
    // canonical spelling, read again, names the same block.
    EXPECT_EQ(canonical("2,regionEnd=^ loop"), "2,regionEnd=loop");
    EXPECT_EQ(canonical(canonical("2,regionEnd=^ loop")), "2,regionEnd=loop");
    EXPECT_NE(errorOf("2,regionEnd=^^loop").find("takes a block label"), std::string::npos);
    EXPECT_NE(errorOf("2,regionEnd=lo op").find("takes a block label"), std::string::npos);
}

TEST(RegisterAllocationConfigTest, LeadingZerosDoNotCountTowardsTheNineDigits) {
    EXPECT_EQ(parsed("3,splitRounds=0000000004").options.splitRounds, 4u);
    EXPECT_EQ(canonical("3,splitRounds=0000000004"), "3,splitRounds=4");
    EXPECT_EQ(parsed("3,splitLoopCopies=0000000000").options.splitLoopCopies, 0u);
    EXPECT_NE(errorOf("3,splitRounds=1000000000").find("a whole number from 1 to 999999999"),
              std::string::npos);
}

TEST(RegisterAllocationConfigTest, WhatThePassWouldRefuseIsRefusedWhereTheListIsRead) {
    // Accepted here, the pass would refuse the kernel's configuration and the
    // kernel would keep the producer's registers.
    EXPECT_NE(errorOf("3,noRule=all").find("noRules turns every rule off"), std::string::npos);
    EXPECT_NE(errorOf("3,rules=A+B,noRule=B").find("rules= and noRule= both name B"),
              std::string::npos);
    EXPECT_NE(errorOf("off,noRule=all", Dialect::Tool).find("noRules"), std::string::npos);
}

TEST(RegisterAllocationConfigTest, AKernelTakesItsModeFromTheNumber) {
    Expected<RegisterAllocationConfig> config =
        kernelRegisterAllocationConfig(2, "shadow,classes=vs");
    ASSERT_FALSE(config.hasError()) << config.getError();
    EXPECT_EQ(config->mode, Mode::Apply);
    EXPECT_TRUE(config->options.applyToOperands);
    EXPECT_EQ(config->options.allocate, RegClassSet::all());

    config = kernelRegisterAllocationConfig(0, "apply");
    ASSERT_FALSE(config.hasError());
    EXPECT_EQ(config->mode, Mode::Off);
    EXPECT_FALSE(config->options.applyToOperands);

    config = kernelRegisterAllocationConfig(2, "");
    ASSERT_FALSE(config.hasError());
    EXPECT_EQ(config->options.allocate, RegClassSet::all());
    EXPECT_EQ(config->options.allocator,
              "greedy-compact+greedy-compact-largest+greedy-compact-program");

    EXPECT_TRUE(kernelRegisterAllocationConfig(2, "bogus").hasError());
}

TEST(RegisterAllocationConfigTest, OnlyAnApplyingModeRewritesAnAllocatedClass) {
    EXPECT_TRUE(kernelRewritesRegisters(2, "", RegType::S));
    EXPECT_TRUE(kernelRewritesRegisters(3, "", RegType::S));
    EXPECT_TRUE(kernelRewritesRegisters(2, "", RegType::V));
    EXPECT_TRUE(kernelRewritesRegisters(2, "2,classes=vs", RegType::V));
    EXPECT_FALSE(kernelRewritesRegisters(2, "2,classes=v", RegType::S));
    EXPECT_FALSE(kernelRewritesRegisters(1, "1,classes=vs", RegType::S));
    EXPECT_FALSE(kernelRewritesRegisters(2, "bogus", RegType::S)) << "nothing runs";
}

TEST(RegisterAllocationConfigTest, AKernelsSgprsAreCompactedOnlyWhenScalarsAreAllocatedAndApplied) {
    StinkyAsmModule::ModuleOptions options;
    EXPECT_FALSE(options.sgprsCompacted());
    options.RegisterAllocation = 2;
    EXPECT_TRUE(options.sgprsCompacted()) << "a mode alone allocates scalars";
    options.RegisterAllocationConfig = "2,classes=v";
    EXPECT_FALSE(options.sgprsCompacted());
    options.RegisterAllocationConfig = "2,classes=vs";
    EXPECT_TRUE(options.sgprsCompacted());
    options.RegisterAllocation = 1;
    EXPECT_FALSE(options.sgprsCompacted()) << "shadow renumbers nothing";
}

TEST(RegisterAllocationConfigTest, ClassListsAndHeldRangesRefuseTypos) {
    EXPECT_EQ(parseRegClasses("vs"), RegClassSet::all());
    EXPECT_EQ(parseRegClasses("s"), RegClassSet::only(RegType::S));
    EXPECT_FALSE(parseRegClasses("").has_value());
    EXPECT_FALSE(parseRegClasses("vx").has_value());

    const std::optional<AllocationScope::HeldRange> one = parseHeldRange("s7");
    ASSERT_TRUE(one.has_value());
    EXPECT_EQ(one->start, 7u);
    EXPECT_EQ(one->end, 7u);
    const std::optional<AllocationScope::HeldRange> run = parseHeldRange("v3:9");
    ASSERT_TRUE(run.has_value());
    EXPECT_EQ(run->regClass, RegType::V);
    EXPECT_EQ(run->end, 9u);
    EXPECT_FALSE(parseHeldRange("s9:3").has_value());
    EXPECT_FALSE(parseHeldRange("x1").has_value());
    EXPECT_FALSE(parseHeldRange("s").has_value());
    // Too long to be a register, rather than wrapped to one.
    EXPECT_FALSE(parseHeldRange("v4294967296").has_value());
    EXPECT_FALSE(parseHeldRange("s0:4294967297").has_value());
}
