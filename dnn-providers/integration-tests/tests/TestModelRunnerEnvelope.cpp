// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "model-runner/Envelope.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/Verdict.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

using ::testing::HasSubstr;

namespace
{

const char* const GENERATORS[] = {"settings_stepwise_near_base", "plan", "random"};

// `extraDtype` adds one value to the dtype axis. `rules` replaces the rules section. `sizes` adds
// sections such as size_classes.
std::string unitModel(const std::string& extraDtype = "",
                      const std::string& rules = "",
                      const std::string& sizes = "")
{
    return std::string(R"MODEL(
operation: Unit
axes:
  - id: dtype
    base: bf16
    values: [{id: bf16, usage: common}, {id: fp16, usage: common}, {id: fp32, usage: rare})MODEL")
           + extraDtype + R"MODEL(]
  - id: layout
    base: bhsd
    values: [{id: bhsd, usage: common}, {id: bshd, usage: common}, {id: sbhd, usage: fringe}]
  - id: mask
    base: absent
    values: [{id: absent, usage: common}, {id: present, usage: common}]
  - id: mask_kind
    parent: {mask: present}
    base: causal
    values: [{id: causal, usage: common}, {id: band, usage: rare}]
  - id: heads
    base: many
    values: [{id: one, usage: common}, {id: many, usage: common}]
)MODEL" + sizes
           + "rules:\n"
           + (rules.empty() ? "  - id: R-FP32-LAYOUT\n    forbid: {dtype: fp32, layout: sbhd}\n"
                            : rules)
           + R"MODEL(bases:
  one_head: {heads: one}
data_types: {bf16: bfloat16, fp16: half, fp32: float, fp8: float}
variables:
  H: {by: heads, values: {one: "1", many: "4"}}
  perm: {by: layout, values: {bhsd: "1234", bshd: "1324", sbhd: "3124"}}
tensors:
  - {id: Q, uid: 0, dims: ["2", H, "8", "16"], strides: "strides(perm, 0, 1)", dtype: dtype}
tiers: {quick: 10, standard: 20, comprehensive: 30, full: 40}
generation: {seed: 7, generator_version: 4}
)MODEL";
}

const char* const ENVELOPE = R"YAML(
engine: "unit:Engine"
gpus: [gfx942, gfx950]
rules:
  - id: E-DTYPES
    only: {dtype: [bf16, fp16]}
  - id: E-CAUSAL-ONLY
    requires: {then: {mask_kind: causal}}
  - id: E-NO-SBHD
    forbid: {layout: sbhd}
  - id: E-GFX950-ONE-HEAD
    gpus: [gfx950]
    forbid: {heads: one}
)YAML";

const char* const SHAPES = R"MODEL(size_classes:
  base: small
  classes:
    - {id: small, usage: common, values: {S_many: "8"}}
    - {id: large, usage: fringe, values: {S_many: "64"}}
shape_tiers:
  - {id: S, values: {S_many: "8"}}
  - {id: H, values: {S_many: "9"}}
  - {id: M, values: {S_many: "16"}}
  - {id: L, values: {S_many: "32"}}
)MODEL";

const char* const PLATFORM_ENVELOPE = R"YAML(
engine: "unit:Engine"
gpus: [gfx942, gfx950]
platforms: [linux]
rules:
  - id: E-NO-SBHD
    forbid: {layout: sbhd}
  - id: E-HEADS
    limit: {expression: "H", max: 1}
)YAML";

const char* const SHAPE_ENVELOPE = R"YAML(
engine: "unit:Engine"
gpus: [gfx942]
rules:
  - id: E-S-BSHD
    forbid: {size_class: S, layout: bshd}
  - id: E-H-MASK
    forbid: {size_class: H, mask: present}
  - id: E-ML-ONE-HEAD
    forbid: {size_class: [M, L], heads: one}
)YAML";

// Sets the named axes of the plain base.
mr::Case caseWith(const mr::Model& model,
                  const std::vector<std::pair<std::string, std::string>>& values)
{
    mr::Case partial(model.axes.size(), mr::INACTIVE);
    for(const auto& [axisId, valueId] : values)
    {
        const int a = model.axisIndex(axisId);
        const mr::Axis& axis = model.axes[static_cast<std::size_t>(a)];
        for(std::size_t v = 0; v < axis.values.size(); ++v)
        {
            if(axis.values[v].id == valueId)
            {
                partial[static_cast<std::size_t>(a)] = static_cast<int>(v);
            }
        }
    }
    return mr::completeFromPlainBase(model, partial, "test case");
}

template <typename Load>
std::string errorOf(Load load)
{
    try
    {
        load();
    }
    catch(const std::runtime_error& e)
    {
        return e.what();
    }
    return "no error";
}

std::vector<mr::Case>
    generate(const mr::Model& model, const std::string& name, int n, const mr::Case& base)
{
    auto generator = mr::makeGenerator(name, model, base);
    std::vector<mr::Case> out;
    mr::Case c;
    for(int i = 0; i < n && generator->next(c); ++i)
    {
        out.push_back(c);
    }
    return out;
}

std::vector<mr::Case> allPocCases(const mr::Model& model)
{
    auto generator
        = mr::makeSettingsStepwiseNearBaseGenerator(model, model.baseCase(), 3, model.seed);
    std::vector<mr::Case> out;
    mr::Case c;
    while(generator->next(c))
    {
        out.push_back(c);
    }
    return out;
}

// The verdict context of `c` when the engine is held to `rules`, as the runner builds it.
mr::VerdictContext verdictContext(const std::optional<std::vector<mr::ForbidRule>>& rules,
                                  const mr::Case& c,
                                  bool pinRequiresEngine = false)
{
    mr::VerdictContext context;
    context.pinRequiresEngine = pinRequiresEngine;
    if(rules)
    {
        context.envelope = mr::insideEnvelope(*rules, c) ? mr::VerdictContext::Envelope::Inside
                                                         : mr::VerdictContext::Envelope::Outside;
    }
    return context;
}

mr::CaseOutcome declinedOutcome()
{
    mr::CaseOutcome outcome;
    outcome.graphBuilt = true;
    outcome.declineReason = "engine not in the ranked list";
    return outcome;
}

} // namespace

TEST(TestModelRunnerEnvelope, InsideMeansNoRuleOfTheGpuIsBroken)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, ENVELOPE, "envelope");
    EXPECT_EQ(envelope.engine, "unit:Engine");
    EXPECT_TRUE(envelope.covers("gfx942"));
    EXPECT_FALSE(envelope.covers("gfx90a"));
    const auto gfx942 = envelope.rulesFor("gfx942");
    EXPECT_TRUE(mr::insideEnvelope(gfx942, model.baseCase()));
    EXPECT_FALSE(
        mr::insideEnvelope(gfx942, caseWith(model, {{"layout", "sbhd"}, {"mask", "present"}})));
    EXPECT_FALSE(mr::insideEnvelope(gfx942, caseWith(model, {{"dtype", "fp32"}})));
}

TEST(TestModelRunnerEnvelope, PerGpuRuleAppliesOnlyOnItsGpu)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, ENVELOPE, "envelope");
    const mr::Case oneHead = caseWith(model, {{"heads", "one"}});
    EXPECT_TRUE(mr::insideEnvelope(envelope.rulesFor("gfx942"), oneHead));
    EXPECT_FALSE(mr::insideEnvelope(envelope.rulesFor("gfx950"), oneHead));
    EXPECT_EQ(envelope.rulesFor("gfx942").size() + 1, envelope.rulesFor("gfx950").size());
}

TEST(TestModelRunnerEnvelope, OnlyRefusesUnlistedValuesIncludingValuesAddedLater)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const auto rules = mr::parseEnvelope(model, ENVELOPE, "envelope").rulesFor("gfx942");
    EXPECT_TRUE(mr::insideEnvelope(rules, caseWith(model, {{"dtype", "fp16"}})));
    EXPECT_FALSE(mr::insideEnvelope(rules, caseWith(model, {{"dtype", "fp32"}})));

    const mr::Model grown = mr::parseModel(unitModel(", {id: fp8, usage: rare}"), "unit");
    const auto grownRules = mr::parseEnvelope(grown, ENVELOPE, "envelope").rulesFor("gfx942");
    EXPECT_TRUE(mr::insideEnvelope(grownRules, caseWith(grown, {{"dtype", "bf16"}})));
    EXPECT_FALSE(mr::insideEnvelope(grownRules, caseWith(grown, {{"dtype", "fp8"}})));
}

TEST(TestModelRunnerEnvelope, UnconditionalRequiresAppliesWhenTheAxisIsHeld)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const auto rules = mr::parseEnvelope(model, ENVELOPE, "envelope").rulesFor("gfx942");
    EXPECT_TRUE(mr::insideEnvelope(rules, caseWith(model, {{"mask", "absent"}})));
    EXPECT_TRUE(mr::insideEnvelope(rules, caseWith(model, {{"mask", "present"}})));
    EXPECT_FALSE(
        mr::insideEnvelope(rules, caseWith(model, {{"mask", "present"}, {"mask_kind", "band"}})));
}

TEST(TestModelRunnerEnvelope, EnvelopeFormsInAModelFileAreLoadErrors)
{
    EXPECT_THAT(errorOf([] {
                    mr::parseModel(unitModel("", "  - id: R-ONLY\n    only: {dtype: [bf16]}\n"),
                                   "unit");
                }),
                HasSubstr("accepted only in envelope files"));
    EXPECT_THAT(errorOf([] {
                    mr::parseModel(
                        unitModel("", "  - id: R-THEN\n    requires: {then: {mask: present}}\n"),
                        "unit");
                }),
                HasSubstr("accepted only in envelope files"));
    EXPECT_THAT(errorOf([] {
                    mr::parseModel(unitModel("",
                                             "  - id: R-GPU\n    gpus: [gfx942]\n"
                                             "    forbid: {layout: sbhd}\n"),
                                   "unit");
                }),
                HasSubstr("accepted only in envelope files"));
}

TEST(TestModelRunnerEnvelope, MalformedEnvelopesAreRefused)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    EXPECT_THAT(errorOf([&] {
                    mr::parseEnvelope(model,
                                      "engine: e\ngpus: [gfx942]\nrules:\n  - id: X\n"
                                      "    gpus: [gfx950]\n    forbid: {layout: sbhd}\n",
                                      "envelope");
                }),
                HasSubstr("is not in the envelope's gpus"));
    EXPECT_THAT(errorOf([&] {
                    mr::parseEnvelope(model,
                                      "engine: e\ngpus: [gfx942]\nplatforms: [linux]\nrules:\n"
                                      "  - id: X\n    gpus: [gfx950]\n    forbid: {layout: sbhd}\n",
                                      "envelope");
                }),
                HasSubstr("is not in the envelope's gpus"));
    EXPECT_THAT(errorOf([&] { mr::parseEnvelope(model, "engine: e\ngpus: []\nrules: []\n", "e"); }),
                HasSubstr("gpus must be a non-empty list"));
    EXPECT_THAT(errorOf([&] {
                    mr::parseEnvelope(model,
                                      "engine: e\ngpus: [gfx942]\nrules:\n  - id: X\n"
                                      "    only: {dtype: [bf16]}\n    forbid: {layout: sbhd}\n",
                                      "envelope");
                }),
                HasSubstr("give exactly one of forbid, requires and only"));
    EXPECT_THAT(errorOf([&] {
                    mr::parseEnvelope(model,
                                      "engine: e\ngpus: [gfx942]\nrules:\n  - id: X\n"
                                      "    only: {dtype: [int8]}\n",
                                      "envelope");
                }),
                HasSubstr("int8"));
}

TEST(TestModelRunnerEnvelope, EnvelopeFileIsNamedAfterTheEngine)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_envelope");
    const std::filesystem::path dir = scratch.path();
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    EXPECT_EQ(mr::envelopePath(dir, "unit:Engine"), dir / "envelopes" / "unit_Engine.yaml");
    EXPECT_FALSE(mr::loadEnvelope(model, dir, "unit:Engine").has_value());

    std::filesystem::create_directories(dir / "envelopes");
    {
        std::ofstream out(dir / "envelopes" / "unit_Engine.yaml", std::ios::binary);
        out << ENVELOPE;
    }
    const auto envelope = mr::loadEnvelope(model, dir, "unit:Engine");
    ASSERT_TRUE(envelope.has_value());
    EXPECT_EQ(envelope->rules.size(), 4U);
    {
        std::ofstream out(dir / "envelopes" / "other.yaml", std::ios::binary);
        out << ENVELOPE;
    }
    EXPECT_THAT(errorOf([&] { mr::loadEnvelope(model, dir, "other"); }),
                HasSubstr("engine is 'unit:Engine', not 'other'"));
}

TEST(TestModelRunnerEnvelope, NarrowingEmitsOnlyInsideCasesAndIsDeterministic)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const auto rules = mr::parseEnvelope(model, ENVELOPE, "envelope").rulesFor("gfx950");
    const mr::Model narrowed = mr::narrowModel(model, rules, model.baseCase());
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        const std::vector<mr::Case> cases = generate(narrowed, name, 20, model.baseCase());
        ASSERT_FALSE(cases.empty());
        for(const mr::Case& c : cases)
        {
            EXPECT_TRUE(mr::insideEnvelope(rules, c)) << mr::caseValues(narrowed, c);
            EXPECT_EQ(mr::firstViolatedRule(model, c), -1);
        }
        EXPECT_EQ(cases, generate(narrowed, name, 20, model.baseCase()));
    }
}

TEST(TestModelRunnerEnvelope, NarrowedPocShapeTierCasesStayInsideAndAreDeterministic)
{
    const mr::Model model = mr::parseModel(unitModel("", "", SHAPES), "unit");
    const auto rules = mr::parseEnvelope(model, SHAPE_ENVELOPE, "envelope").rulesFor("gfx942");
    const auto outside = [&](const std::vector<mr::Case>& cases) {
        return std::count_if(cases.begin(), cases.end(), [&](const mr::Case& c) {
            return !mr::insideEnvelope(rules, c);
        });
    };
    ASSERT_GT(outside(allPocCases(model)), 0);

    const mr::Model narrowed = mr::narrowModel(model, rules, model.baseCase());
    const std::vector<mr::Case> cases = allPocCases(narrowed);
    EXPECT_EQ(outside(cases), 0);
    std::set<int> shapes;
    for(const mr::Case& c : cases)
    {
        shapes.insert(c[static_cast<std::size_t>(narrowed.sizeClassAxis)]);
    }
    EXPECT_EQ(shapes.size(), 4U);
    EXPECT_EQ(cases, allPocCases(narrowed));
}

TEST(TestModelRunnerEnvelope, PlainGenerationWithAnEnvelopeStillEmitsOutsideCases)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const auto rules = mr::parseEnvelope(model, ENVELOPE, "envelope").rulesFor("gfx950");
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        std::size_t outside = 0;
        for(const mr::Case& c : generate(model, name, 20, model.baseCase()))
        {
            outside += mr::insideEnvelope(rules, c) ? 0 : 1;
        }
        EXPECT_GT(outside, 0U);
    }
}

TEST(TestModelRunnerEnvelope, NarrowingRefusesAConfiguredBaseOutsideTheEnvelope)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const auto rules = mr::parseEnvelope(model, ENVELOPE, "envelope").rulesFor("gfx950");
    EXPECT_THAT(errorOf([&] { mr::narrowModel(model, rules, model.baseCase("one_head")); }),
                HasSubstr("the base case breaks envelope rule E-GFX950-ONE-HEAD"));
    EXPECT_NO_THROW(mr::narrowModel(model, rules, model.baseCase()));
}

TEST(TestModelRunnerEnvelope, NarrowingFromANamedBaseInsideWithThePlainBaseOutside)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const auto rules = mr::parseEnvelope(model,
                                         "engine: e\ngpus: [gfx942]\nrules:\n  - id: E-ONE-HEAD\n"
                                         "    only: {heads: [one]}\n",
                                         "envelope")
                           .rulesFor("gfx942");
    const mr::Case base = model.baseCase("one_head");
    ASSERT_FALSE(mr::insideEnvelope(rules, model.baseCase()));
    const mr::Model narrowed = mr::narrowModel(model, rules, base);
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        const std::vector<mr::Case> cases = generate(narrowed, name, 20, base);
        ASSERT_FALSE(cases.empty());
        for(const mr::Case& c : cases)
        {
            EXPECT_TRUE(mr::insideEnvelope(rules, c)) << mr::caseValues(narrowed, c);
            EXPECT_EQ(mr::firstViolatedRule(model, c), -1);
        }
        EXPECT_EQ(cases, generate(narrowed, name, 20, base));
    }
}

// An envelope whose limit puts every case with more than `max` heads outside.
std::string limitEnvelope(const std::string& max, const std::string& expression = "H")
{
    return std::string(R"YAML(
engine: "unit:Engine"
gpus: [gfx942, gfx950]
rules:
  - id: E-NO-SBHD
    forbid: {layout: sbhd}
  - id: E-HEADS
    gpus: [gfx950]
    limit: {expression: ")YAML")
           + expression + "\", max: " + max + "}\n";
}

TEST(TestModelRunnerEnvelope, LimitRuleLoadsAndRejectsBadOnes)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, limitEnvelope("1"), "envelope");
    ASSERT_EQ(envelope.limits.size(), 1u);
    EXPECT_EQ(envelope.limits[0].limit.id, "E-HEADS");
    EXPECT_EQ(envelope.limits[0].limit.max, 1);
    EXPECT_EQ(envelope.limits[0].limit.expr.text(), "H");
    EXPECT_EQ(envelope.rules.size(), 1u);
    EXPECT_TRUE(envelope.limitsFor("gfx942").empty());
    EXPECT_EQ(envelope.limitsFor("gfx950").size(), 1u);
    EXPECT_EQ(mr::envelopeLimits(envelope, "gfx950", "linux").size(), 1u);
    EXPECT_TRUE(mr::envelopeLimits(envelope, "gfx90a", "linux").empty());
    EXPECT_TRUE(mr::envelopeLimits(std::nullopt, "gfx950", "linux").empty());

    const auto errorWith = [&](const std::string& text) {
        return errorOf([&] { mr::parseEnvelope(model, text, "e"); });
    };
    EXPECT_THAT(errorWith(limitEnvelope("1", "H * W")),
                HasSubstr("e: rules (E-HEADS).limit.expression reads unknown variable 'W'"));
    EXPECT_THAT(errorWith(limitEnvelope("-1")),
                HasSubstr("e: rules (E-HEADS).limit.max must be a whole number below 10^18"));
    EXPECT_THAT(errorWith(limitEnvelope("1.5")), HasSubstr("limit.max must be a whole number"));
    std::string both = limitEnvelope("1");
    both += "    forbid: {layout: bshd}\n";
    EXPECT_THAT(errorWith(both),
                HasSubstr("e: rules (E-HEADS): give limit or one of forbid, requires and only"));
    std::string unknownKey = limitEnvelope("1");
    unknownKey.replace(unknownKey.find(", max:"), 1, ", min: 0,");
    EXPECT_THAT(errorWith(unknownKey), HasSubstr("e: rules (E-HEADS).limit: unknown key 'min'"));
}

TEST(TestModelRunnerEnvelope, LimitPutsACaseAboveItsMaxOutside)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, limitEnvelope("1"), "envelope");
    const auto rules = envelope.rulesFor("gfx950");
    const auto limits = envelope.limitsFor("gfx950");
    const mr::Case one = model.baseCase("one_head");
    const mr::Case many = model.baseCase();
    EXPECT_TRUE(mr::insideEnvelope(rules, limits, model, one));
    EXPECT_FALSE(mr::insideEnvelope(rules, limits, model, many));
    EXPECT_TRUE(mr::insideEnvelope(rules, envelope.limitsFor("gfx942"), model, many));
    EXPECT_FALSE(mr::insideEnvelope(
        rules, limits, model, caseWith(model, {{"layout", "sbhd"}, {"heads", "one"}})));

    const auto atMax = mr::parseEnvelope(model, limitEnvelope("4"), "envelope").limitsFor("gfx950");
    EXPECT_TRUE(mr::insideEnvelope(rules, atMax, model, many));
    const auto belowMax
        = mr::parseEnvelope(model, limitEnvelope("3"), "envelope").limitsFor("gfx950");
    EXPECT_FALSE(mr::insideEnvelope(rules, belowMax, model, many));
}

TEST(TestModelRunnerEnvelope, NarrowingWithALimitKeepsEveryCaseUnderIt)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, limitEnvelope("1"), "envelope");
    const auto rules = envelope.rulesFor("gfx950");
    const auto limits = envelope.limitsFor("gfx950");
    const mr::Case base = model.baseCase("one_head");
    const mr::Model narrowed = mr::narrowModel(model, rules, base, limits);
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        const std::vector<mr::Case> plain = generate(model, name, 40, base);
        EXPECT_TRUE(std::any_of(plain.begin(), plain.end(), [&](const mr::Case& c) {
            return !mr::limitsHold(limits, model, c);
        }));
        const std::vector<mr::Case> cases = generate(narrowed, name, 40, base);
        ASSERT_FALSE(cases.empty());
        for(const mr::Case& c : cases)
        {
            EXPECT_TRUE(mr::insideEnvelope(rules, limits, model, c)) << mr::caseValues(narrowed, c);
        }
    }
    EXPECT_THAT(errorOf([&] { mr::narrowModel(model, rules, model.baseCase(), limits); }),
                HasSubstr("the base case breaks envelope limit E-HEADS"));
}

TEST(TestModelRunnerEnvelope, AnEnvelopeThatDoesNotListTheGpuGivesNoRules)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, ENVELOPE, "envelope");
    EXPECT_FALSE(mr::envelopeRules(std::nullopt, "gfx942", "linux").has_value());
    EXPECT_FALSE(mr::envelopeRules(envelope, "gfx90a", "linux").has_value());
    const auto gfx942 = mr::envelopeRules(envelope, "gfx942", "linux");
    ASSERT_TRUE(gfx942.has_value());
    EXPECT_EQ(gfx942->size(), envelope.rulesFor("gfx942").size());
}

TEST(TestModelRunnerEnvelope, UseKeyDefaultsToNarrowAndClaimAndRefusesOtherValues)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    EXPECT_EQ(mr::parseEnvelope(model, ENVELOPE, "envelope").use, mr::EnvelopeUse::NarrowAndClaim);
    EXPECT_EQ(
        mr::parseEnvelope(model, std::string("use: narrow_and_claim") + ENVELOPE, "envelope").use,
        mr::EnvelopeUse::NarrowAndClaim);
    EXPECT_EQ(mr::parseEnvelope(model, std::string("use: narrow_only") + ENVELOPE, "envelope").use,
              mr::EnvelopeUse::NarrowOnly);
    EXPECT_THAT(
        errorOf([&] { mr::parseEnvelope(model, std::string("use: claim") + ENVELOPE, "e"); }),
        HasSubstr("e: use must be narrow_and_claim or narrow_only, not 'claim'"));
    EXPECT_THAT(errorOf([&] {
                    mr::parseEnvelope(model, std::string("use: [narrow_only]") + ENVELOPE, "e");
                }),
                HasSubstr("e: use: expected a scalar"));
}

TEST(TestModelRunnerEnvelope, NarrowOnlyEnvelopeNarrowsGenerationButClaimsNoCase)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const std::optional<mr::Envelope> envelope
        = mr::parseEnvelope(model, std::string("use: narrow_only") + ENVELOPE, "envelope");
    const auto narrowRules = mr::envelopeRules(envelope, "gfx950", "linux");
    ASSERT_TRUE(narrowRules.has_value());
    const mr::Model narrowed = mr::narrowModel(model, *narrowRules, model.baseCase());
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        const std::vector<mr::Case> cases = generate(narrowed, name, 20, model.baseCase());
        ASSERT_FALSE(cases.empty());
        for(const mr::Case& c : cases)
        {
            EXPECT_TRUE(mr::insideEnvelope(*narrowRules, c)) << mr::caseValues(narrowed, c);
        }
    }

    const auto claimed = mr::claimRules(envelope, "gfx950", "linux");
    EXPECT_FALSE(claimed.has_value());
    const mr::Case inside = model.baseCase();
    ASSERT_TRUE(mr::insideEnvelope(*narrowRules, inside));
    const mr::VerdictResult decline
        = mr::verdictOf(declinedOutcome(), verdictContext(claimed, inside));
    EXPECT_EQ(decline.verdict, "PASS");
    EXPECT_EQ(decline.cause, "declined");
    const mr::VerdictResult pinDecline
        = mr::verdictOf(declinedOutcome(), verdictContext(claimed, inside, true));
    EXPECT_EQ(pinDecline.verdict, "FAIL");
    EXPECT_EQ(pinDecline.cause, "pin_declined");
    mr::VerdictContext ledgerContext = verdictContext(claimed, inside);
    ledgerContext.inLedger = true;
    const mr::VerdictResult ledgerDecline = mr::verdictOf(declinedOutcome(), ledgerContext);
    EXPECT_EQ(ledgerDecline.verdict, "FAIL");
    EXPECT_EQ(ledgerDecline.cause, "ledger_declined");
}

TEST(TestModelRunnerEnvelope, NarrowAndClaimEnvelopeHoldsTheVerdictToItsRules)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    for(const std::string& text :
        {std::string(ENVELOPE), std::string("use: narrow_and_claim") + ENVELOPE})
    {
        const std::optional<mr::Envelope> envelope = mr::parseEnvelope(model, text, "envelope");
        const auto claimed = mr::claimRules(envelope, "gfx950", "linux");
        ASSERT_TRUE(claimed.has_value());
        EXPECT_EQ(claimed->size(), envelope->rulesFor("gfx950").size());
        EXPECT_FALSE(mr::claimRules(envelope, "gfx90a", "linux").has_value());
        const mr::VerdictResult decline
            = mr::verdictOf(declinedOutcome(), verdictContext(claimed, model.baseCase()));
        EXPECT_EQ(decline.verdict, "FAIL");
        EXPECT_EQ(decline.cause, "envelope_declined");
    }
    EXPECT_FALSE(mr::claimRules(std::nullopt, "gfx942", "linux").has_value());
}

TEST(TestModelRunnerEnvelope, NoPlatformsKeyMeansEveryPlatformCoversByteIdentically)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, ENVELOPE, "envelope");
    EXPECT_TRUE(envelope.platforms.empty());
    EXPECT_TRUE(envelope.coversPlatform("linux"));
    EXPECT_TRUE(envelope.coversPlatform("windows"));
    const auto onLinux = mr::envelopeRules(envelope, "gfx942", "linux");
    const auto onWindows = mr::envelopeRules(envelope, "gfx942", "windows");
    ASSERT_TRUE(onLinux.has_value());
    ASSERT_TRUE(onWindows.has_value());
    EXPECT_EQ(onLinux->size(), onWindows->size());
    EXPECT_EQ(onLinux->size(), envelope.rulesFor("gfx942").size());
    const auto claimedOnLinux = mr::claimRules(envelope, "gfx950", "linux");
    const auto claimedOnWindows = mr::claimRules(envelope, "gfx950", "windows");
    ASSERT_TRUE(claimedOnLinux.has_value());
    ASSERT_TRUE(claimedOnWindows.has_value());
    EXPECT_EQ(claimedOnLinux->size(), claimedOnWindows->size());
}

TEST(TestModelRunnerEnvelope, PlatformsKeyRestrictsCoverageToListedPlatforms)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const mr::Envelope envelope = mr::parseEnvelope(model, PLATFORM_ENVELOPE, "envelope");
    EXPECT_THAT(envelope.platforms, ::testing::ElementsAre("linux"));
    EXPECT_TRUE(envelope.coversPlatform("linux"));
    EXPECT_FALSE(envelope.coversPlatform("windows"));
    // A platform name is never checked against an allow-list: an unrecognized entry parses, it
    // simply never matches at runtime, same as an unrecognized defect_skips platform.
    const mr::Envelope typo = mr::parseEnvelope(
        model, std::string("platforms: [not_a_real_platform]\n") + ENVELOPE, "envelope");
    EXPECT_FALSE(typo.coversPlatform("linux"));
    EXPECT_FALSE(typo.coversPlatform("windows"));
}

TEST(TestModelRunnerEnvelope, RuntimeCoverageRequiresBothTheGpuAndThePlatform)
{
    const mr::Model model = mr::parseModel(unitModel(), "unit");
    const std::optional<mr::Envelope> envelope
        = mr::parseEnvelope(model, PLATFORM_ENVELOPE, "envelope");
    EXPECT_TRUE(mr::envelopeRules(envelope, "gfx942", "linux").has_value());
    EXPECT_FALSE(mr::envelopeRules(envelope, "gfx942", "windows").has_value());
    EXPECT_FALSE(mr::envelopeRules(envelope, "gfx90a", "linux").has_value());
    EXPECT_EQ(mr::envelopeLimits(envelope, "gfx942", "linux").size(), 1u);
    EXPECT_TRUE(mr::envelopeLimits(envelope, "gfx942", "windows").empty());
    EXPECT_TRUE(mr::claimRules(envelope, "gfx942", "linux").has_value());
    EXPECT_FALSE(mr::claimRules(envelope, "gfx942", "windows").has_value());
}
