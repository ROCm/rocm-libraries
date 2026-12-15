// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <nlohmann/json.hpp>

#include "harness/input-init/InputFillRecipes.hpp"
#include "model-runner/CaseKey.hpp"
#include "model-runner/CaseScope.hpp"
#include "model-runner/Envelope.hpp"
#include "model-runner/Gaps.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/GraphTemplate.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/OpHooks.hpp"
#include "model-runner/Positions.hpp"
#include "model-runner/ShapeExpr.hpp"
#include "model-runner/Tiers.hpp"
#include "model-runner/detail/ShapesGenerator.hpp"
#include "model-runner/detail/ShapesView.hpp"
#include "model-runner/detail/Yaml.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

using ::testing::AllOf;
using ::testing::HasSubstr;

namespace
{

const char* const GENERATORS[] = {"settings_stepwise_near_base", "random"};

// Rules, a child axis, a group, size classes, a named base, variables, tensors and bindings.
std::string modelText(const std::string& tiers
                      = "{quick: 10, standard: 20, comprehensive: 30, full: 40}",
                      const std::string& afterSizeClasses = "")
{
    return std::string(R"MODEL(
operation: Unit
axes:
  - id: dtype
    base: bf16
    values: [{id: bf16, usage: common}, {id: fp16, usage: common}, {id: fp32, usage: rare}]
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
  - id: dtype_out
    base: bf16
    values: [{id: bf16, usage: common}, {id: fp32, usage: common}]
size_classes:
  base: small
  classes:
    - {id: small, usage: common, values: {S_many: "8"}}
    - {id: large, usage: fringe, values: {S_many: "64"}}
)MODEL") + afterSizeClasses
           + R"MODEL(
groups:
  - {id: dtypes, axes: [dtype, dtype_out]}
bases:
  masked: {mask: present}
rules:
  - id: R-FP32-LAYOUT
    forbid: {dtype: fp32, layout: sbhd}
  - id: R-BAND-HEADS
    forbid:
      - {mask_kind: band, heads: one}
  - id: R-SBHD-NEEDS-MASK
    requires: {when: {layout: sbhd}, then: {mask: present}}
data_types: {bf16: bfloat16, fp16: half, fp32: float}
variables:
  H: {by: heads, values: {one: "1", many: "4"}}
  S: S_many
  perm: {by: layout, values: {bhsd: "1234", bshd: "1324", sbhd: "3124"}}
tensors:
  - {id: Q, uid: 0, dims: ["2", H, S, "16"], strides: "strides(perm, 0, 1)", dtype: dtype}
  - {id: M, uid: 1, when: {mask: present}, dims: [S, S], strides: [S, "1"], dtype: {value: fp32}}
bindings:
  causal: {by: mask_kind, values: {causal: "true"}, default: "false"}
  rows: "S * H"
tiers: )MODEL"
           + tiers + R"MODEL(
generation: {seed: 7, generator_version: 6}
)MODEL";
}

std::vector<std::uint64_t> keys(const mr::Model& model, mr::CaseGenerator& generator, int n)
{
    std::vector<std::uint64_t> out;
    mr::Case c;
    for(int i = 0; i < n && generator.next(c); ++i)
    {
        out.push_back(mr::caseKeyOf(model, c));
    }
    return out;
}

std::vector<std::uint64_t> generate(const mr::Model& model, const std::string& name, int n)
{
    auto generator = mr::makeGenerator(name, model, model.baseCase());
    return keys(model, *generator, n);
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

std::string errorOf(const std::string& text)
{
    return errorOf([&] { mr::parseModel(text, "unit"); });
}

std::string readBytes(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

} // namespace

TEST(TestModelRunnerShapeExpr, EvaluatesPrecedenceAndFunctions)
{
    const auto lookup = [](const std::string& name) -> std::int64_t {
        if(name == "S")
        {
            return 10;
        }
        throw std::runtime_error("unknown " + name);
    };
    EXPECT_EQ(mr::ShapeExpr::parse("2 + 3 * S").evaluate(lookup), 32);
    EXPECT_EQ(mr::ShapeExpr::parse("(2 + 3) * S % 7").evaluate(lookup), 1);
    EXPECT_EQ(mr::ShapeExpr::parse("ceil_div(S, 4) - -1").evaluate(lookup), 4);
    EXPECT_EQ(mr::ShapeExpr::parse("max(1, S / 4, min(3, 9))").evaluate(lookup), 3);
    EXPECT_THROW(mr::ShapeExpr::parse("S / 0").evaluate(lookup), std::runtime_error);
    EXPECT_THROW(mr::ShapeExpr::parse("2 +"), std::runtime_error);
    EXPECT_THROW(mr::ShapeExpr::parse("pow(2, 3)"), std::runtime_error);
}

TEST(TestModelRunnerShapeExpr, StridesFollowPermutationPadAndView)
{
    const auto none = [](const std::string&) -> std::int64_t { return 0; };
    const std::vector<std::int64_t> dims = {2, 3, 4, 5};
    EXPECT_EQ(mr::ShapeExpr::parse("strides(1234, 0, 1)").evaluateStrides(dims, none),
              (std::vector<std::int64_t>{60, 20, 5, 1}));
    EXPECT_EQ(mr::ShapeExpr::parse("strides(1324, 0, 1)").evaluateStrides(dims, none),
              (std::vector<std::int64_t>{60, 5, 15, 1}));
    EXPECT_EQ(mr::ShapeExpr::parse("strides(1234, 3, 1)").evaluateStrides(dims, none),
              (std::vector<std::int64_t>{96, 32, 8, 1}));
    EXPECT_EQ(mr::ShapeExpr::parse("strides(1234, 0, 2)").evaluateStrides(dims, none),
              (std::vector<std::int64_t>{120, 20, 5, 1}));
    EXPECT_THROW(mr::ShapeExpr::parse("strides(1224, 0, 1)").evaluateStrides(dims, none),
                 std::runtime_error);
}

TEST(TestModelRunnerModel, LoadsRulesChildrenSizeClassesAndBases)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    ASSERT_GE(model.sizeClassAxis, 0);
    EXPECT_EQ(model.axes[static_cast<std::size_t>(model.sizeClassAxis)].id, "size_class");
    EXPECT_EQ(model.rules.size(), 3u);
    EXPECT_EQ(model.settingAxes.size(), model.axes.size() - 1);

    const mr::Case plain = model.baseCase();
    const int maskKind = model.axisIndex("mask_kind");
    EXPECT_EQ(plain[static_cast<std::size_t>(maskKind)], mr::INACTIVE);
    const mr::Case masked = model.baseCase("masked");
    EXPECT_EQ(masked[static_cast<std::size_t>(maskKind)], 0);
    EXPECT_THROW(model.baseCase("missing"), std::runtime_error);

    mr::Case c = plain;
    c[static_cast<std::size_t>(model.axisIndex("layout"))] = 2;
    EXPECT_GE(mr::firstViolatedRule(model, c), 0);

    const mr::CaseScope scope(model, masked);
    const auto q = scope.tensor(model.tensors[0]);
    ASSERT_TRUE(q.has_value());
    EXPECT_EQ(q->dims, (std::vector<std::int64_t>{2, 4, 8, 16}));
    EXPECT_EQ(q->dtype, "bfloat16");
    EXPECT_TRUE(scope.tensor(model.tensors[1]).has_value());
    EXPECT_FALSE(mr::CaseScope(model, plain).tensor(model.tensors[1]).has_value());
    EXPECT_EQ(scope.binding(model.bindings[0]), "true");
    EXPECT_EQ(scope.binding(model.bindings[1]), "32");
}

TEST(TestModelRunnerModel, RejectsUnknownNamesAndBadBases)
{
    std::string text = modelText();
    EXPECT_ANY_THROW(mr::parseModel(text + "\nextra: [\n", "unit"));
    std::string badVariable = text;
    badVariable.replace(badVariable.find("S: S_many"), 9, "S: T_many");
    EXPECT_THROW(mr::parseModel(badVariable, "unit"), std::runtime_error);
    std::string badBase = text;
    badBase.replace(badBase.find("masked: {mask: present}"), 23, "masked: {mask_kind: band}");
    EXPECT_THROW(mr::parseModel(badBase, "unit"), std::runtime_error);
}

TEST(TestModelRunnerModel, RejectsDuplicateKeysWithTheKeyAndLineNamed)
{
    const std::string text = modelText();
    const std::string topLevel = text + "operation: Again\n";
    const std::string topLine
        = "line " + std::to_string(std::count(topLevel.begin(), topLevel.end(), '\n'));
    EXPECT_THAT(errorOf(topLevel),
                AllOf(HasSubstr("duplicate key 'operation'"), HasSubstr(topLine)));

    std::string nestedBlock = text;
    const std::string bases = "bases:\n  masked: {mask: present}\n";
    nestedBlock.replace(
        nestedBlock.find(bases), bases.size(), bases + "  masked: {mask: absent}\n");
    EXPECT_THAT(errorOf(nestedBlock), HasSubstr("duplicate key 'masked'"));

    std::string nestedFlow = text;
    nestedFlow.replace(nestedFlow.find("{seed: 7,"), 9, "{seed: 7, seed: 8,");
    EXPECT_THAT(errorOf(nestedFlow), HasSubstr("duplicate key 'seed'"));
}

TEST(TestModelRunnerModel, ParseErrorNamesTheSourceAndLine)
{
    EXPECT_THAT(errorOf(modelText() + "\nextra: [\n"),
                AllOf(HasSubstr("unit: YAML error:"), HasSubstr("line ")));
}

TEST(TestModelRunnerModel, SelftestModelWithDuplicateKeyIsRefused)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_duplicate_key");
    const std::filesystem::path dir = scratch.path();
    std::string text = readBytes(mr::modelDirectory("_selftest") / "model.yaml");
    EXPECT_NO_THROW(mr::parseModel(text, "_selftest"));
    text += "operation: SelfTest\n";
    {
        std::ofstream out(dir / "model.yaml", std::ios::binary | std::ios::trunc);
        out << text;
    }
    EXPECT_THAT(errorOf([&] { mr::loadModel(dir); }), HasSubstr("duplicate key 'operation'"));
}

TEST(TestModelRunnerModel, SchemaExclusionReadsEachCategory)
{
    const mr::Model model = mr::parseModel(modelText() + R"MODEL(
exclusions:
  - {field: Mode.UNSET, category: not_applicable, reason: "not an operation"}
  - {field: Mode.DIV, category: reference_unsupported, reason: "r"}
  - {field: Tensor.alignment, category: blocked_by_framework, needs: "an offset", reason: "r"}
)MODEL",
                                           "unit");
    ASSERT_EQ(model.schemaExclusions.size(), 3U);
    EXPECT_EQ(model.schemaExclusions[0].category, mr::ExclusionCategory::NotApplicable);
    EXPECT_EQ(model.schemaExclusions[0].reason, "not an operation");
    EXPECT_EQ(model.schemaExclusions[1].category, mr::ExclusionCategory::ReferenceUnsupported);
    EXPECT_EQ(model.schemaExclusions[1].reason, "r");
    EXPECT_EQ(model.schemaExclusions[2].category, mr::ExclusionCategory::BlockedByFramework);
    EXPECT_EQ(model.schemaExclusions[2].needs, "an offset");
}

TEST(TestModelRunnerModel, SchemaExclusionRejectsAMissingOrUnknownCategoryOrDetail)
{
    const auto withEntry = [](const std::string& entry) {
        return modelText() + "\nexclusions:\n  - " + entry + "\n";
    };
    EXPECT_THAT(errorOf(withEntry(R"({field: Mode.UNSET, reason: "r"})")),
                AllOf(HasSubstr("Mode.UNSET"), HasSubstr("missing key 'category'")));
    EXPECT_THAT(errorOf(withEntry(R"({field: Mode.UNSET, category: unsupported, reason: "r"})")),
                HasSubstr("category must be not_applicable, reference_unsupported or "
                          "blocked_by_framework, got 'unsupported'"));
    EXPECT_THAT(
        errorOf(withEntry(
            R"({field: Mode.DIV, category: reference_unsupported, reference: [gpu], reason: "r"})")),
        HasSubstr("reference is not a key of an exclusion: reference_unsupported means the GPU "
                  "reference cannot check it"));
    EXPECT_THAT(errorOf(withEntry(
                    R"({field: Tensor.alignment, category: blocked_by_framework, reason: "r"})")),
                HasSubstr("missing key 'needs'"));
    EXPECT_THAT(
        errorOf(withEntry(
            R"({field: Tensor.alignment, category: blocked_by_framework, needs: "  ", reason: "r"})")),
        HasSubstr("needs must not be empty"));
}

TEST(TestModelRunnerModel, ExclusionsReadAllThreeForms)
{
    const mr::Model model = mr::parseModel(modelText() + R"MODEL(
exclusions:
  - {field: Mode.DIV, category: reference_unsupported, reason: "field reason"}
  - id: X-RULE
    forbid:
      - {dtype: fp16, dtype_out: fp32}
      - {dtype: bf16, layout: sbhd}
      - {heads: one, mask: present}
    category: reference_unsupported
    reason: "rule reason"
  - field: Mode.GELU
    id: X-HYBRID
    forbid:
      - {dtype: fp32}
      - {layout: sbhd}
    category: reference_unsupported
    reason: "hybrid reason"
)MODEL",
                                           "unit");
    ASSERT_EQ(model.schemaExclusions.size(), 2U);
    EXPECT_EQ(model.schemaExclusions[0].field, "Mode.DIV");
    EXPECT_EQ(model.schemaExclusions[1].field, "Mode.GELU");
    EXPECT_EQ(model.schemaExclusions[1].reason, "hybrid reason");
    ASSERT_EQ(model.rules.size(), 8U);
    const std::vector<std::pair<std::string, std::string>> expected
        = {{"X-RULE", "rule reason"},
           {"X-RULE", "rule reason"},
           {"X-RULE", "rule reason"},
           {"X-HYBRID", "hybrid reason"},
           {"X-HYBRID", "hybrid reason"}};
    for(std::size_t i = 0; i < expected.size(); ++i)
    {
        const mr::ForbidRule& rule = model.rules[3 + i];
        SCOPED_TRACE(i);
        EXPECT_EQ(rule.id, expected[i].first);
        ASSERT_TRUE(rule.gap.has_value());
        EXPECT_EQ(rule.gap->category, mr::ExclusionCategory::ReferenceUnsupported);
        EXPECT_EQ(rule.gap->reason, expected[i].second);
    }
    EXPECT_EQ(model.rules[3].terms.size(), 2U);
    EXPECT_EQ(model.rules[6].terms.size(), 1U);
    EXPECT_EQ(model.rules[7].terms.size(), 1U);
}

TEST(TestModelRunnerModel, PlainRulesHaveNoGap)
{
    const mr::Model plain = mr::parseModel(modelText(), "unit");
    ASSERT_EQ(plain.rules.size(), 3U);
    for(const mr::ForbidRule& rule : plain.rules)
    {
        EXPECT_FALSE(rule.gap.has_value()) << rule.id;
    }
    const mr::Model withEntry = mr::parseModel(modelText() + R"MODEL(
exclusions:
  - {id: X-RULE, forbid: {dtype: fp16, layout: bshd}, category: reference_unsupported, reason: "r"}
)MODEL",
                                               "unit");
    ASSERT_EQ(withEntry.rules.size(), 4U);
    for(std::size_t i = 0; i < 3; ++i)
    {
        EXPECT_FALSE(withEntry.rules[i].gap.has_value()) << withEntry.rules[i].id;
    }
    EXPECT_TRUE(withEntry.rules[3].gap.has_value());
}

TEST(TestModelRunnerModel, ExclusionEntryRejectsBadInput)
{
    const auto withEntry = [](const std::string& entry) {
        return modelText() + "\nexclusions:\n  - " + entry + "\n";
    };
    const std::vector<std::pair<std::string, std::string>> rows = {
        {R"({category: reference_unsupported, reason: "r"})", "give field, forbid, or both"},
        {R"({id: X, forbid: {dtype: fp16}, requires: {then: {mask: present}}, )"
         R"(category: reference_unsupported, reason: "r"})",
         "exclusion entries take forbid only"},
        {R"({id: X, forbid: {dtype: fp16}, only: {dtype: fp16}, )"
         R"(category: reference_unsupported, reason: "r"})",
         "exclusion entries take forbid only"},
        {R"({id: X, forbid: {dtype: fp16}, gpus: [gfx942], )"
         R"(category: reference_unsupported, reason: "r"})",
         "exclusion entries take forbid only"},
        {R"({id: X, forbid: {dtype: fp16}, category: not_applicable, reason: "r"})",
         "a combination that no graph can hold is a rule"},
        {R"({id: X, forbid: {dtype: fp16}, category: blocked_by_framework, needs: "n", reason: "r"})",
         "a rule-form entry must be reference_unsupported"},
        {R"({forbid: {dtype: fp16}, category: reference_unsupported, reason: "r"})",
         "missing key 'id'"},
        {R"({field: Mode.DIV, forbid: {dtype: fp16}, category: reference_unsupported, reason: "r"})",
         "missing key 'id'"},
        {R"({id: X, forbid: {dtype: fp16}, category: reference_unsupported})",
         "missing key 'reason'"},
        {R"({id: X, forbid: {dtype: fp16}, reason: "r"})", "missing key 'category'"},
        {R"({id: X, forbid: {dtype: fp16}, category: unsupported, reason: "r"})",
         "category must be not_applicable, reference_unsupported or blocked_by_framework"},
        {R"({field: Mode.DIV, id: X, forbid: {dtype: fp16, layout: sbhd}, )"
         R"(category: reference_unsupported, reason: "r"})",
         "the forbid of a hybrid entry must name exactly one axis in each map"},
        {R"({field: Mode.DIV, id: X, forbid: [{dtype: fp16}, {dtype: fp32, layout: sbhd}], )"
         R"(category: reference_unsupported, reason: "r"})",
         "the forbid of a hybrid entry must name exactly one axis in each map"},
        {R"({id: X, forbid: [], category: reference_unsupported, reason: "r"})",
         "forbid must not be empty"},
        {R"({field: Mode.DIV, id: X, forbid: [], category: reference_unsupported, reason: "r"})",
         "forbid must not be empty"},
        {R"({id: X, forbid: {dtype: fp16}, category: reference_unsupported, reason: ""})",
         "reason must not be empty"},
        {R"({id: "", forbid: {dtype: fp16}, category: reference_unsupported, reason: "r"})",
         "id must not be empty"},
        {R"({id: X, forbid: {dytpe: fp16}, category: reference_unsupported, reason: "r"})",
         "dytpe"},
        {R"({id: X, forbid: {dtype: f16}, category: reference_unsupported, reason: "r"})", "f16"},
    };
    for(const auto& [entry, message] : rows)
    {
        EXPECT_THAT(errorOf(withEntry(entry)), HasSubstr(message)) << entry;
    }

    const auto withRuleKey = [](const std::string& key) {
        std::string text = modelText();
        const std::string anchor = "  - id: R-BAND-HEADS\n";
        text.insert(text.find(anchor) + anchor.size(), "    " + key + "\n");
        return text;
    };
    for(const char* key : {"category: reference_unsupported", "reference: [gpu]", "needs: \"n\""})
    {
        EXPECT_THAT(errorOf(withRuleKey(key)), HasSubstr("are not keys of a rule")) << key;
    }
    EXPECT_EQ(errorOf(withRuleKey("reason: \"r\"")), "no error");

    const mr::Model model = mr::parseModel(modelText(), "unit");
    const auto envelopeWith = [&](const std::string& key) {
        return errorOf([&] {
            mr::parseEnvelope(model,
                              "engine: e\ngpus: [gfx942]\nrules:\n  - id: X\n"
                              "    forbid: {layout: sbhd}\n    "
                                  + key + "\n",
                              "envelope");
        });
    };
    for(const char* key : {"category: reference_unsupported", "reference: [gpu]", "needs: \"n\""})
    {
        EXPECT_THAT(envelopeWith(key), HasSubstr("are not keys of a rule")) << key;
    }
    EXPECT_EQ(envelopeWith("reason: \"r\""), "no error");

    const auto limitWith = [&](const std::string& key) {
        return errorOf([&] {
            mr::parseEnvelope(model,
                              "engine: e\ngpus: [gfx942]\nrules:\n  - id: L\n"
                              "    limit: {expression: \"H\", max: 1}\n    "
                                  + key + "\n",
                              "envelope");
        });
    };
    for(const char* key : {"category: reference_unsupported", "reference: [gpu]", "needs: \"n\""})
    {
        EXPECT_THAT(limitWith(key), HasSubstr("are not keys of a rule")) << key;
    }
    EXPECT_EQ(limitWith("reason: \"r\""), "no error");

    EXPECT_THAT(errorOf(modelText()
                        + "\nexclusions: {id: X, forbid: {dtype: fp16}, "
                          "category: reference_unsupported, reason: \"r\"}\n"),
                HasSubstr("must be a list of entries"));
}

TEST(TestModelRunnerModel, HybridEntryMayBeBlockedByFramework)
{
    const mr::Model model = mr::parseModel(modelText() + R"MODEL(
exclusions:
  - field: Mode.GELU
    id: X-HYBRID
    forbid: {dtype: fp32}
    category: blocked_by_framework
    needs: "a fill"
    reason: "r"
)MODEL",
                                           "unit");
    ASSERT_EQ(model.rules.size(), 4U);
    ASSERT_TRUE(model.rules[3].gap.has_value());
    EXPECT_EQ(model.rules[3].gap->category, mr::ExclusionCategory::BlockedByFramework);
    ASSERT_EQ(model.schemaExclusions.size(), 1U);
    EXPECT_EQ(model.schemaExclusions[0].needs, "a fill");
}

TEST(TestModelRunnerModel, ReferenceKeyIsRefused)
{
    const auto entries = [](const std::string& reference) {
        const std::string tail
            = R"(category: reference_unsupported, reason: "r")" + reference + "}";
        return std::vector<std::string>{"{field: Mode.DIV, " + tail,
                                        "{id: X, forbid: {dtype: fp16}, " + tail,
                                        "{field: Mode.DIV, id: X, forbid: {dtype: fp16}, " + tail};
    };
    for(const std::string& entry : entries(""))
    {
        EXPECT_EQ(errorOf(modelText() + "\nexclusions:\n  - " + entry + "\n"), "no error") << entry;
    }
    for(const char* reference :
        {", reference: [gpu]", ", reference: [cpu]", ", reference: [gpu, cpu]", ", reference: []"})
    {
        for(const std::string& entry : entries(reference))
        {
            EXPECT_THAT(errorOf(modelText() + "\nexclusions:\n  - " + entry + "\n"),
                        HasSubstr("means the GPU reference cannot check it"))
                << entry;
        }
    }
}

TEST(TestModelRunnerModel, OldExclusionsKeyIsRefused)
{
    EXPECT_THAT(errorOf(modelText()
                        + "\nschema_exclusions:\n"
                          "  - {field: Mode.DIV, category: not_applicable, reason: \"r\"}\n"),
                HasSubstr("schema_exclusions is not a key of a model: the key is exclusions"));
}

TEST(TestModelRunnerModel, GapEntriesJoinAfterTheLastRule)
{
    const mr::Model model = mr::parseModel(modelText() + R"MODEL(
exclusions:
  - id: X-FIRST
    forbid:
      - {dtype: fp16, layout: bshd}
      - {heads: one, dtype_out: fp32}
    category: reference_unsupported
    reason: "r"
  - field: Mode.GELU
    id: X-HYBRID
    forbid:
      - {dtype: fp32}
      - {layout: sbhd}
    category: reference_unsupported
    reason: "r"
  - {id: X-LAST, forbid: {mask: present, heads: one}, category: reference_unsupported, reason: "r"}
)MODEL",
                                           "unit");
    std::vector<std::string> ids;
    for(const mr::ForbidRule& rule : model.rules)
    {
        ids.push_back(rule.id);
    }
    EXPECT_EQ(ids,
              (std::vector<std::string>{"R-FP32-LAYOUT",
                                        "R-BAND-HEADS",
                                        "R-SBHD-NEEDS-MASK",
                                        "X-FIRST",
                                        "X-FIRST",
                                        "X-HYBRID",
                                        "X-HYBRID",
                                        "X-LAST"}));
}

TEST(TestModelRunnerModel, DimsByAxisValueAndFills)
{
    const char* const text = R"MODEL(
operation: Unit
axes:
  - id: rank
    base: r2
    values: [{id: r1, usage: common}, {id: r2, usage: common}]
  - id: kind
    base: plain
    values: [{id: plain, usage: common}, {id: positive, usage: common}]
data_types: {fp32: float}
tensors:
  - id: X
    uid: 1
    dims: {by: rank, values: {r1: ["6"], r2: ["2", "3"]}}
    strides: "strides(perm, 0, 1)"
    dtype: {value: fp32}
variables:
  perm: {by: rank, values: {r1: "1", r2: "21"}}
fill_profiles:
  kind:
    positive: {X: '{"kind": "free", "lo": 0.5, "hi": 1}'}
bindings:
  stride: {by: rank, values: {r1: ["2"], r2: ["1", "2 * 3"]}}
tiers: {quick: 1, standard: 1, comprehensive: 1, full: 4}
generation: {seed: 0, generator_version: 2}
)MODEL";
    const mr::Model model = mr::parseModel(text, "unit");
    mr::Case c = model.baseCase();
    const auto x2 = mr::CaseScope(model, c).tensor(model.tensors[0]);
    ASSERT_TRUE(x2.has_value());
    EXPECT_EQ(x2->dims, (std::vector<std::int64_t>{2, 3}));
    EXPECT_EQ(x2->strides, (std::vector<std::int64_t>{1, 2}));
    ASSERT_EQ(model.bindings.size(), 1u);
    EXPECT_EQ(mr::CaseScope(model, c).binding(model.bindings[0]), "[1, 6]");
    c[0] = 0;
    EXPECT_EQ(mr::CaseScope(model, c).binding(model.bindings[0]), "[2]");
    const auto x1 = mr::CaseScope(model, c).tensor(model.tensors[0]);
    ASSERT_TRUE(x1.has_value());
    EXPECT_EQ(x1->dims, (std::vector<std::int64_t>{6}));

    ASSERT_EQ(model.fillProfiles.size(), 1u);
    EXPECT_TRUE(mr::fillRecipesOf(model, c, {}).empty());
    c[1] = 1;
    const auto recipes = mr::fillRecipesOf(model, c, {});
    ASSERT_EQ(recipes.size(), 1u);
    EXPECT_EQ(nlohmann::json::parse(*recipes.at(1))["lo"], 0.5);

    std::string badFill = text;
    badFill.replace(badFill.find("{X: '"), 4, "{Y: ");
    EXPECT_THROW(mr::parseModel(badFill, "unit"), std::runtime_error);
    std::string notJson = text;
    notJson.replace(notJson.find("'{\"kind\""), 1, "'x");
    EXPECT_THROW(mr::parseModel(notJson, "unit"), std::runtime_error);
    std::string missingDims = text;
    missingDims.replace(missingDims.find("r1: [\"6\"], "), 11, "");
    EXPECT_THROW(mr::parseModel(missingDims, "unit"), std::runtime_error);
}

namespace
{

const char* const FILL_PROFILES = R"YAML(
fill_profiles:
  range:
    wide:
      Q: &wide '{"kind": "free", "lo": -3, "hi": 3}'
      K: *wide
    bias_neg: {Bias: '{"kind": "free", "lo": -4, "hi": 0}'}
  mode:
    v_pos: {V: '{"kind": "free", "lo": 0, "hi": 1}'}
)YAML";

const char* const WIDE_RECIPE = R"({"kind": "free", "lo": -3, "hi": 3})";
const char* const V_RECIPE = R"({"kind": "free", "lo": 0, "hi": 1})";
const char* const BIAS_RECIPE = R"({"kind": "free", "lo": -4, "hi": 0})";

// Tensors Q, K, V (uids 1 to 3) and Bias (uid 4, held with bias=present); axes bias, range and
// mode. `wide` is a value of range and of mode, `bias_neg` needs a bias. `fillSection` is
// placed after the tensors.
std::string fillModelText(const std::string& fillSection)
{
    return std::string(R"MODEL(
operation: Unit
axes:
  - id: bias
    base: absent
    values: [{id: absent, usage: common}, {id: present, usage: common}]
  - id: range
    base: unit
    values: [{id: unit, usage: common}, {id: wide, usage: rare}, {id: bias_neg, usage: rare}]
  - id: mode
    base: plain
    values: [{id: plain, usage: common}, {id: v_pos, usage: rare}, {id: wide, usage: rare}]
rules:
  - id: MR-FILL-BIAS-NEEDS-BIAS
    forbid: {range: bias_neg, bias: absent}
data_types: {fp32: float}
tensors:
  - {id: Q, uid: 1, dims: ["4"], strides: ["1"], dtype: {value: fp32}}
  - {id: K, uid: 2, dims: ["4"], strides: ["1"], dtype: {value: fp32}}
  - {id: V, uid: 3, dims: ["4"], strides: ["1"], dtype: {value: fp32}}
  - {id: Bias, uid: 4, when: {bias: present}, dims: ["4"], strides: ["1"], dtype: {value: fp32}}
)MODEL") + fillSection
           + R"MODEL(
tiers: {quick: 1, standard: 1, comprehensive: 1, full: 4}
generation: {seed: 0, generator_version: 6}
)MODEL";
}

int valueOf(const mr::Model& model, const std::string& axis, const std::string& value)
{
    const mr::Axis& a = model.axes[static_cast<std::size_t>(model.axisIndex(axis))];
    for(std::size_t v = 0; v < a.values.size(); ++v)
    {
        if(a.values[v].id == value)
        {
            return static_cast<int>(v);
        }
    }
    return -1;
}

mr::Case fillCase(const mr::Model& model,
                  const std::vector<std::pair<std::string, std::string>>& values)
{
    mr::Case c = model.baseCase();
    for(const auto& [axisId, valueId] : values)
    {
        c[static_cast<std::size_t>(model.axisIndex(axisId))] = valueOf(model, axisId, valueId);
    }
    return c;
}

std::map<std::int64_t, std::string>
    recipeTexts(const mr::Model& model, const mr::Case& c, const mr::FillRecipes& pinFill = {})
{
    std::map<std::int64_t, std::string> out;
    for(const auto& [uid, text] : mr::fillRecipesOf(model, c, pinFill))
    {
        out[uid] = *text;
    }
    return out;
}

using RecipeTexts = std::map<std::int64_t, std::string>;

} // namespace

TEST(TestModelRunnerModel, FillProfilesGiveTheRecipesOfTheCaseValue)
{
    const mr::Model model = mr::parseModel(fillModelText(FILL_PROFILES), "unit");
    EXPECT_EQ(recipeTexts(model, model.baseCase()), RecipeTexts{});

    EXPECT_EQ(recipeTexts(model, fillCase(model, {{"range", "wide"}})),
              (RecipeTexts{{1, WIDE_RECIPE}, {2, WIDE_RECIPE}}));
    EXPECT_EQ(recipeTexts(model, fillCase(model, {{"range", "wide"}, {"mode", "v_pos"}})),
              (RecipeTexts{{1, WIDE_RECIPE}, {2, WIDE_RECIPE}, {3, V_RECIPE}}));
    EXPECT_EQ(recipeTexts(model, fillCase(model, {{"mode", "plain"}})), RecipeTexts{});

    EXPECT_EQ(recipeTexts(model, fillCase(model, {{"range", "bias_neg"}, {"bias", "present"}})),
              (RecipeTexts{{4, BIAS_RECIPE}}));
    EXPECT_EQ(recipeTexts(model, fillCase(model, {{"range", "bias_neg"}})), RecipeTexts{})
        << "a tensor whose condition fails is skipped";
}

TEST(TestModelRunnerModel, FillProfilesRejectBadModels)
{
    const auto errorWith
        = [](const std::string& section) { return errorOf(fillModelText(section)); };
    EXPECT_THAT(errorWith("fill_profiles: [range]"), HasSubstr("fill_profiles: must be a map"));
    EXPECT_THAT(errorWith("fill_profiles: {range: wide}"), HasSubstr("range: must be a map"));
    EXPECT_THAT(errorWith("fill_profiles: {range: {wide: Q}}"), HasSubstr("wide: must be a map"));
    EXPECT_THAT(errorWith("fill_profiles: {range: {wide: {}}}"), HasSubstr("needs a tensor"));
    EXPECT_THAT(errorWith("fill_profiles: {nope: {wide: {Q: '{}'}}}"),
                HasSubstr("unknown axis 'nope'"));
    EXPECT_THAT(errorWith("fill_profiles: {range: {huge: {Q: '{}'}}}"),
                HasSubstr("axis range has no value 'huge'"));
    EXPECT_THAT(errorWith("fill_profiles: {range: {wide: {Z: '{}'}}}"),
                HasSubstr("no tensor with this id"));
    const std::vector<std::pair<std::string, std::string>> notObjects = {
        {"'[1, 2]'", "[1, 2]"}, {"'null'", "null"}, {"x", "x"}, {"'{\"kind\": '", "{\"kind\": "}};
    for(const auto& [yaml, text] : notObjects)
    {
        EXPECT_THAT(errorWith("fill_profiles: {range: {wide: {Q: " + yaml + "}}}"),
                    HasSubstr("'" + text + "' is not a JSON object"))
            << yaml;
    }
    EXPECT_THAT(
        errorWith(R"(fill_profiles: {range: {wide: {Q: '{"kind": "typo"}'}}})"),
        AllOf(HasSubstr("fill_profiles.range.wide.Q"), HasSubstr("unknown fill kind \"typo\"")));
    EXPECT_THAT(errorWith(R"(fill_profiles: {range: {wide: {Q: '{"kind": "free", "low": 1}'}}})"),
                HasSubstr("kind free has unknown key \"low\""));
    EXPECT_THAT(errorWith(R"(fill_profiles: {range: {wide: {Q: '{"kind": "values"}'}}})"),
                HasSubstr("kind values needs a non-empty \"values\" array"));
    EXPECT_THAT(errorWith("fill_profiles: {range: {wide: {Q: '{}'}}, mode: {v_pos: {Q: '{}'}}}"),
                HasSubstr("tensor Q is filled by axes range and mode"));
    EXPECT_NO_THROW(mr::parseModel(
        fillModelText("fill_profiles: {range: {wide: {Q: '{}'}, bias_neg: {Q: '{}'}}}"), "unit"));
    EXPECT_THAT(errorWith(std::string(FILL_PROFILES) + "fills: {Q: {by: range, values: {}}}\n"),
                HasSubstr("fills is not a key of a model: the key is fill_profiles"));
}

TEST(TestModelRunnerTiers, PinNamesAFillProfile)
{
    const mr::Model model = mr::parseModel(fillModelText(FILL_PROFILES), "unit");
    const auto load = [&](const std::string& pin) {
        return mr::parsePins(model, "pins: [{id: P, tier: quick, reason: r, " + pin + "}]", "unit");
    };
    const std::vector<mr::Pin> named = load("fill: wide");
    const std::vector<mr::Pin> valued = load("values: {range: wide}");
    ASSERT_EQ(named.size(), 1u);
    ASSERT_EQ(valued.size(), 1u);
    EXPECT_EQ(named[0].values, valued[0].values);
    EXPECT_EQ(named[0].values, fillCase(model, {{"range", "wide"}}));
    EXPECT_TRUE(named[0].fill.empty());
    EXPECT_EQ(mr::caseKeyOf(model, named[0].values, named[0].fill),
              mr::caseKeyOf(model, valued[0].values));

    const std::vector<mr::Pin> withBias = load("fill: bias_neg, values: {bias: present}");
    ASSERT_EQ(withBias.size(), 1u);
    EXPECT_EQ(withBias[0].values, fillCase(model, {{"range", "bias_neg"}, {"bias", "present"}}));

    EXPECT_THAT(errorOf([&] { load("fill: wide, values: {range: wide}"); }),
                HasSubstr("axis range is set twice"));
    EXPECT_THAT(errorOf([&] { load("fill: nope"); }), HasSubstr("unknown fill profile 'nope'"));
    EXPECT_THAT(errorOf([&] { load("fill: unit"); }), HasSubstr("unknown fill profile 'unit'"));
    EXPECT_THAT(errorOf([&] { load("fill: bias_neg"); }),
                HasSubstr("breaks rule MR-FILL-BIAS-NEEDS-BIAS"));

    std::string sharedProfiles = FILL_PROFILES;
    sharedProfiles.insert(sharedProfiles.find("  mode:\n") + 8, "    wide: {V: '{}'}\n");
    const mr::Model shared = mr::parseModel(fillModelText(sharedProfiles), "unit");
    EXPECT_EQ(errorOf([&] {
                  mr::parsePins(
                      shared, "pins: [{id: P, tier: quick, reason: r, fill: wide}]", "unit");
              }),
              "unit: pin P: 'wide' is a profile of axes range and mode; set the axis under "
              "values:");
}

TEST(TestModelRunnerTiers, PinGivesInlineFillRecipes)
{
    const mr::Model model = mr::parseModel(fillModelText(FILL_PROFILES), "unit");
    const auto load = [&](const std::string& pin) {
        return mr::parsePins(model, "pins: [{id: P, tier: quick, reason: r, " + pin + "}]", "unit");
    };
    const std::vector<mr::Pin> plain = load("values: {mode: v_pos}");
    const std::vector<mr::Pin> inlined
        = load(R"(values: {mode: v_pos}, fill: {Q: '{"kind": "free", "lo": -3, "hi": 3}', )"
               R"(K: '{"kind":"free","lo":-1,"hi":1}'})");
    ASSERT_EQ(inlined.size(), 1u);
    EXPECT_EQ(inlined[0].values, plain[0].values);
    EXPECT_EQ(inlined[0].fill,
              (mr::FillRecipes{{"K", R"({"hi":1,"kind":"free","lo":-1})"},
                               {"Q", R"({"hi":3,"kind":"free","lo":-3})"}}));
    EXPECT_EQ(recipeTexts(model, inlined[0].values, inlined[0].fill),
              (RecipeTexts{{1, R"({"hi":3,"kind":"free","lo":-3})"},
                           {2, R"({"hi":1,"kind":"free","lo":-1})"},
                           {3, V_RECIPE}}));

    const std::uint64_t withoutFill = mr::caseKeyOf(model, plain[0].values);
    const std::uint64_t withFill = mr::caseKeyOf(model, inlined[0].values, inlined[0].fill);
    EXPECT_NE(withFill, withoutFill);

    const std::vector<mr::Pin> reordered
        = load(R"(values: {mode: v_pos}, fill: {K: '{"hi": 1,   "kind": "free", "lo": -1}', )"
               R"(Q: '{"lo": -3, "hi": 3, "kind": "free"}'})");
    EXPECT_EQ(mr::caseKeyOf(model, reordered[0].values, reordered[0].fill), withFill);
    const std::vector<mr::Pin> other
        = load(R"(values: {mode: v_pos}, fill: {Q: '{"kind": "free", "lo": -3, "hi": 4}', )"
               R"(K: '{"kind":"free","lo":-1,"hi":1}'})");
    EXPECT_NE(mr::caseKeyOf(model, other[0].values, other[0].fill), withFill);

    const auto errorOfPin = [&](const std::string& fill, const std::string& values = "{}") {
        return errorOf([&] { load("values: " + values + ", fill: " + fill); });
    };
    for(const char* fill : {"[wide]", "{}"})
    {
        EXPECT_THAT(errorOfPin(fill), HasSubstr("fill must be a profile name or a map of recipes"))
            << fill;
    }
    EXPECT_THAT(errorOfPin("{Z: '{}'}"), HasSubstr("no tensor with this id"));
    EXPECT_THAT(errorOfPin("{Bias: '{}'}"), HasSubstr("tensor Bias is not in this case"));
    EXPECT_EQ(errorOfPin("{Bias: '{}'}", "{bias: present}"), "no error");
    EXPECT_THAT(errorOfPin("{Q: '{}'}", "{range: wide}"),
                HasSubstr("tensor Q is already filled by range=wide"));
    const std::vector<std::pair<std::string, std::string>> notObjects
        = {{"'[1]'", "[1]"}, {"'null'", "null"}, {"x", "x"}};
    for(const auto& [yaml, text] : notObjects)
    {
        EXPECT_THAT(errorOfPin("{Q: " + yaml + "}"),
                    HasSubstr("'" + text + "' is not a JSON object"))
            << yaml;
    }
    EXPECT_THAT(errorOfPin(R"({Q: '{"kind": "typo"}'})"),
                AllOf(HasSubstr("pin P.fill.Q"), HasSubstr("unknown fill kind \"typo\"")));
    EXPECT_THAT(errorOfPin(R"({Q: '{"kind": "free", "low": 1}'})"),
                HasSubstr("kind free has unknown key \"low\""));
    EXPECT_THAT(errorOf([&] { load("fill: wide, fill: {Q: '{}'}"); }),
                HasSubstr("duplicate key 'fill'"))
        << "a name and a map cannot both be given";
}

TEST(TestModelRunnerModel, AnAxisIdMayNotStartWithHash)
{
    const std::string text = fillModelText("");
    EXPECT_EQ(errorOf(text), "no error");
    std::string renamed = text;
    renamed.replace(renamed.find("id: bias\n"), 9, "id: \"#fill Q\"\n");
    renamed.replace(renamed.find("bias: absent"), 12, "\"#fill Q\": absent");
    renamed.replace(renamed.find("when: {bias: present}"), 21, "when: {\"#fill Q\": present}");
    EXPECT_THAT(errorOf(renamed), HasSubstr(".id must not start with '#': '#fill Q'"));
}

TEST(TestModelRunnerGenerators, TwoGenerationsGiveIdenticalListsOfValidCases)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        auto first = mr::makeGenerator(name, model, model.baseCase());
        mr::Case c;
        std::vector<std::uint64_t> listed;
        for(int i = 0; i < 60 && first->next(c); ++i)
        {
            EXPECT_LT(mr::firstViolatedRule(model, c), 0);
            listed.push_back(mr::caseKeyOf(model, c));
        }
        EXPECT_EQ(listed, generate(model, name, 60));
    }
}

TEST(TestModelRunnerGenerators, TiersArePrefixesAndCountChangesMoveOnlyCutPoints)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const mr::Model recounted = mr::parseModel(
        modelText("{quick: 5, standard: 25, comprehensive: 35, full: 45}"), "unit");
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        const std::vector<std::uint64_t> full = generate(model, name, 40);
        const std::vector<std::uint64_t> quick = generate(model, name, 10);
        ASSERT_LE(quick.size(), full.size());
        EXPECT_TRUE(std::equal(quick.begin(), quick.end(), full.begin()));
        EXPECT_EQ(generate(recounted, name, 40), full);
    }
    const mr::Selection all;
    const mr::RunSequence quick(model, "quick", false, all);
    const mr::RunSequence standard(model, "standard", true, all);
    EXPECT_EQ(quick.generated().begin, 0u);
    EXPECT_EQ(quick.generated().end, 10u);
    EXPECT_EQ(standard.generated().begin, 10u);
    EXPECT_EQ(standard.generated().end, 20u);
    const mr::RunSequence moved(recounted, "standard", true, all);
    EXPECT_EQ(moved.generated().begin, 5u);
    EXPECT_EQ(moved.generated().end, 25u);
    const mr::RunSequence early(model, "standard", true, all, 7);
    EXPECT_EQ(early.generated().begin, 7u);
    EXPECT_EQ(early.generated().end, 20u);
}

TEST(TestModelRunnerGenerators, StartAndCountSliceTheLongerList)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    mr::Selection slice;
    slice.start = 4;
    slice.count = 3;
    const mr::RunSequence sequence(model, "full", false, slice);
    const std::vector<std::uint64_t> full = generate(model, "random", 40);
    std::vector<std::uint64_t> picked;
    const mr::PositionRange range = sequence.generated();
    for(std::uint64_t j = 0; j < range.end - range.begin; ++j)
    {
        if(slice.selects(j))
        {
            picked.push_back(full[static_cast<std::size_t>(range.begin + j)]);
        }
    }
    EXPECT_EQ(picked, (std::vector<std::uint64_t>{full[4], full[5], full[6]}));

    mr::Selection past;
    past.start = 38;
    past.count = 5;
    const mr::RunSequence longer(model, "full", false, past);
    EXPECT_EQ(longer.generated().end, 43u);
}

TEST(TestModelRunnerGenerators, PositionsPickScatteredCasesOfTheListInOneRange)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const mr::Selection scattered = mr::selectionOfPositions("3,7-9,38");
    const mr::RunSequence sequence(model, "full", false, scattered);
    const std::vector<std::uint64_t> full = generate(model, "random", 40);
    ASSERT_EQ(full.size(), 40u);
    std::vector<std::uint64_t> picked;
    const mr::PositionRange range = sequence.generated();
    EXPECT_EQ(range.end, 40u);
    for(std::uint64_t j = 0; j < range.end - range.begin; ++j)
    {
        if(scattered.selects(j))
        {
            picked.push_back(full[static_cast<std::size_t>(range.begin + j)]);
        }
    }
    EXPECT_EQ(picked, (std::vector<std::uint64_t>{full[3], full[7], full[8], full[9], full[38]}));

    const mr::RunSequence longer(model, "full", false, mr::selectionOfPositions("38,41"));
    EXPECT_EQ(longer.generated().end, 42u);
}

TEST(TestModelRunnerGenerators, TheEndOfAListStopsAtItsLastReachablePosition)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    constexpr std::uint64_t MAX = std::numeric_limits<std::uint64_t>::max();
    const auto endOf = [&](const std::string& list) {
        const mr::RunSequence sequence(model, "standard", true, mr::selectionOfPositions(list));
        EXPECT_EQ(sequence.generated().begin, 10u);
        return sequence.generated().end;
    };
    EXPECT_EQ(endOf("1200,18446744073709551614"), 1211u);
    EXPECT_EQ(endOf("1200,18446744073709551605"), 1211u);
    EXPECT_EQ(endOf("1200,18446744073709551604"), MAX);
    EXPECT_EQ(endOf("1200,18446744073709551600-18446744073709551614"), MAX);
    EXPECT_EQ(endOf("18446744073709551614"), 20u);
}

TEST(TestModelRunnerGenerators, ASliceKeepsTheWrappedEndOfItsOwnArithmetic)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    mr::Selection slice;
    slice.start = 1200;
    slice.count = std::numeric_limits<std::uint64_t>::max() - 1100;
    const mr::RunSequence sequence(model, "standard", true, slice);
    EXPECT_EQ(sequence.generated().begin, 10u);
    EXPECT_EQ(sequence.generated().end, 109u);
}

TEST(TestModelRunnerGenerators, NamedBaseChangesTheListBase)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    for(const char* name : {"settings_stepwise_near_base"})
    {
        SCOPED_TRACE(name);
        auto plain = mr::makeGenerator(name, model, model.baseCase());
        auto masked = mr::makeGenerator(name, model, model.baseCase("masked"));
        EXPECT_NE(keys(model, *plain, 5), keys(model, *masked, 5));
        mr::Case c;
        ASSERT_TRUE(masked->next(c));
        EXPECT_LE(mr::settingChanges(model, c, model.baseCase("masked")), 3u);
    }
}

namespace
{

const char* const UNIT_TIERS = "{quick: 10, standard: 20, comprehensive: 30, full: 40}";

const char* const SHAPE_TIERS = R"MODEL(shape_tiers:
  - {id: S, values: {S_many: "8"}}
  - {id: H, values: {S_many: "9"}}
  - {id: M, values: {S_many: "16"}}
  - {id: L, values: {S_many: "32"}}
)MODEL";

struct PocItem
{
    std::uint64_t key;
    std::string phase;
    mr::Case values;
};

std::vector<PocItem> pocStream(const mr::Model& model, int maxChanges)
{
    auto generator = mr::makeSettingsStepwiseNearBaseGenerator(
        model, model.baseCase(), maxChanges, model.seed);
    std::vector<PocItem> out;
    mr::Case c;
    while(generator->next(c))
    {
        out.push_back({mr::caseKeyOf(model, c), generator->phase(), c});
    }
    EXPECT_FALSE(generator->next(c));
    return out;
}

// The tier of a phase name, or the tier count for the list after the full tier.
std::size_t tierOfPhase(const std::string& phase)
{
    for(std::size_t t = 0; t < mr::TIER_NAMES.size(); ++t)
    {
        if(phase.rfind(std::string(mr::TIER_NAMES[t]) + ".", 0) == 0)
        {
            return t;
        }
    }
    EXPECT_EQ(phase, "listing");
    return mr::TIER_NAMES.size();
}

std::size_t shapeOf(const mr::Model& model, const mr::Case& c)
{
    const int v = c[static_cast<std::size_t>(model.sizeClassAxis)];
    const auto it = std::find(model.shapeTiers.begin(), model.shapeTiers.end(), v);
    EXPECT_NE(it, model.shapeTiers.end());
    return static_cast<std::size_t>(it - model.shapeTiers.begin());
}

// Every combination of axis values; a child axis may also be INACTIVE.
void allCombinations(const mr::Model& model,
                     std::size_t axis,
                     mr::Case& c,
                     const std::function<void(const mr::Case&)>& visit)
{
    if(axis == model.axes.size())
    {
        visit(c);
        return;
    }
    if(model.axes[axis].parent >= 0)
    {
        c[axis] = mr::INACTIVE;
        allCombinations(model, axis + 1, c, visit);
    }
    for(std::size_t v = 0; v < model.axes[axis].values.size(); ++v)
    {
        c[axis] = static_cast<int>(v);
        allCombinations(model, axis + 1, c, visit);
    }
}

} // namespace

TEST(TestModelRunnerPoc, TiersArePrefixesThatHoldEveryStepOfTheirTier)
{
    for(const std::string& shapes : {std::string(), std::string(SHAPE_TIERS)})
    {
        SCOPED_TRACE(shapes.empty() ? "no shape tiers" : "shape tiers");
        const mr::Model model = mr::parseModel(modelText(UNIT_TIERS, shapes), "unit");
        const std::vector<PocItem> items = pocStream(model, 3);
        std::array<std::uint64_t, 4> ends{};
        std::size_t last = 0;
        for(const PocItem& item : items)
        {
            const std::size_t tier = tierOfPhase(item.phase);
            ASSERT_GE(tier, last) << item.phase;
            last = tier;
            for(std::size_t t = tier; t < ends.size(); ++t)
            {
                ++ends[t];
            }
        }
        ASSERT_GT(ends[0], 0u);
        EXPECT_EQ(items[0].phase, "quick.low_change");
        EXPECT_EQ(items.back().phase, "listing");
        const mr::Model counted = mr::parseModel(
            modelText("{quick: " + std::to_string(ends[0]) + ", standard: "
                          + std::to_string(ends[1]) + ", comprehensive: " + std::to_string(ends[2])
                          + ", full: " + std::to_string(ends[3]) + "}",
                      shapes),
            "unit");
        const mr::Selection all;
        for(std::size_t t = 0; t < ends.size(); ++t)
        {
            const mr::RunSequence sequence(counted, mr::TIER_NAMES[t], false, all);
            ASSERT_EQ(sequence.generated().end, ends[t]);
            for(std::uint64_t p = 0; p < items.size(); ++p)
            {
                EXPECT_EQ(tierOfPhase(items[static_cast<std::size_t>(p)].phase) <= t, p < ends[t]);
            }
        }
    }
}

TEST(TestModelRunnerPoc, ShapeTiersComeSmallFirstInsideEachTierIncrement)
{
    const mr::Model model = mr::parseModel(modelText(UNIT_TIERS, SHAPE_TIERS), "unit");
    const std::vector<PocItem> items = pocStream(model, 3);
    const std::array<std::size_t, 4> tierShapes = {1, 3, 4, 4};
    std::size_t tier = 0;
    std::size_t shape = 0;
    std::size_t listed = 0;
    for(const PocItem& item : items)
    {
        const std::size_t t = tierOfPhase(item.phase);
        const std::size_t s = shapeOf(model, item.values);
        if(t == mr::TIER_NAMES.size())
        {
            ASSERT_EQ(s, listed % 4);
            ++listed;
            continue;
        }
        if(t != tier)
        {
            tier = t;
            shape = 0;
        }
        ASSERT_GE(s, shape) << item.phase;
        ASSERT_LT(s, tierShapes[t]) << item.phase;
        shape = s;
        EXPECT_EQ(model.axes[static_cast<std::size_t>(model.sizeClassAxis)]
                      .values[static_cast<std::size_t>(
                          item.values[static_cast<std::size_t>(model.sizeClassAxis)])]
                      .id,
                  std::string(1, "SHML"[s]));
    }
    EXPECT_GT(listed, 0u);
    EXPECT_EQ(listed % 4, 0u);
}

TEST(TestModelRunnerPoc, NoCaseRepeats)
{
    for(const std::string& shapes : {std::string(), std::string(SHAPE_TIERS)})
    {
        const mr::Model model = mr::parseModel(modelText(UNIT_TIERS, shapes), "unit");
        for(const int maxChanges : {3, 4})
        {
            SCOPED_TRACE(std::to_string(maxChanges) + (shapes.empty() ? "" : " shape tiers"));
            std::set<std::uint64_t> keys;
            for(const PocItem& item : pocStream(model, maxChanges))
            {
                ASSERT_TRUE(keys.insert(item.key).second) << item.phase;
                ASSERT_LT(mr::firstViolatedRule(model, item.values), 0);
            }
        }
    }
}

TEST(TestModelRunnerPoc, ListingEndsAfterEveryRowOfOneToMaxChanges)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const mr::Case base = model.baseCase();
    for(const std::size_t maxChanges : {std::size_t{3}, std::size_t{4}})
    {
        SCOPED_TRACE(maxChanges);
        std::set<std::uint64_t> systematic;
        std::uint64_t listed = 0;
        for(const PocItem& item : pocStream(model, static_cast<int>(maxChanges)))
        {
            if(item.phase != "listing")
            {
                systematic.insert(item.key);
                continue;
            }
            const std::size_t changes = mr::settingChanges(model, item.values, base);
            EXPECT_GE(changes, 1u);
            EXPECT_LE(changes, maxChanges);
            ++listed;
        }
        // A listed row is valid, changes 1 to maxChanges settings, and holds the base value on
        // every axis that the base does not hold. The earlier steps did not make it.
        std::uint64_t expected = 0;
        mr::Case c(model.axes.size(), mr::INACTIVE);
        allCombinations(model, 0, c, [&](const mr::Case& candidate) {
            for(std::size_t a = 0; a < model.axes.size(); ++a)
            {
                const mr::Axis& axis = model.axes[a];
                const bool held
                    = axis.parent < 0
                      || (candidate[static_cast<std::size_t>(axis.parent)] != mr::INACTIVE
                          && axis.activatingParentValues[static_cast<std::size_t>(
                              candidate[static_cast<std::size_t>(axis.parent)])]);
                if(held != (candidate[a] != mr::INACTIVE)
                   || (base[a] == mr::INACTIVE && held && candidate[a] != axis.baseValue))
                {
                    return;
                }
            }
            const std::size_t changes = mr::settingChanges(model, candidate, base);
            if(mr::firstViolatedRule(model, candidate) < 0 && changes >= 1 && changes <= maxChanges
               && systematic.count(mr::caseKeyOf(model, candidate)) == 0)
            {
                ++expected;
            }
        });
        EXPECT_GT(listed, 0u);
        EXPECT_EQ(listed, expected);
    }
}

TEST(TestModelRunnerPoc, MaxThreeIsAPrefixOfMaxFourAndGenerationRepeats)
{
    for(const std::string& shapes : {std::string(), std::string(SHAPE_TIERS)})
    {
        SCOPED_TRACE(shapes.empty() ? "no shape tiers" : "shape tiers");
        const mr::Model model = mr::parseModel(modelText(UNIT_TIERS, shapes), "unit");
        const std::vector<PocItem> three = pocStream(model, 3);
        const std::vector<PocItem> four = pocStream(model, 4);
        const std::vector<PocItem> again = pocStream(model, 4);
        ASSERT_LT(three.size(), four.size());
        for(std::size_t p = 0; p < three.size(); ++p)
        {
            ASSERT_EQ(three[p].key, four[p].key) << p;
        }
        ASSERT_EQ(four.size(), again.size());
        for(std::size_t p = 0; p < four.size(); ++p)
        {
            ASSERT_EQ(four[p].key, again[p].key) << p;
            ASSERT_EQ(four[p].phase, again[p].phase) << p;
        }
    }
}

TEST(TestModelRunnerPoc, FirstRowStartsFromTheValueWithTheMostOpenPairs)
{
    // At the quick usage limit, size_class=small pairs with all 11 common values of the other
    // settings. mask_kind=causal has 10 partners: no case holds it with mask=absent. So the first
    // row starts from size_class=small and its first partner, the base data types. The row keeps
    // mask=absent, because a change of mask would change which axes are held.
    const mr::Model model = mr::parseModel(modelText(), "unit");
    auto generator
        = mr::makeSettingsStepwiseNearBaseGenerator(model, model.baseCase(), 3, model.seed);
    mr::Case c;
    ASSERT_TRUE(generator->next(c));
    const int mask = model.axisIndex("mask");
    const int maskKind = model.axisIndex("mask_kind");
    ASSERT_GE(mask, 0);
    ASSERT_GE(maskKind, 0);
    EXPECT_EQ(c[static_cast<std::size_t>(mask)], 0) << mr::caseValues(model, c);
    EXPECT_EQ(c[static_cast<std::size_t>(maskKind)], mr::INACTIVE) << mr::caseValues(model, c);
    EXPECT_EQ(c[static_cast<std::size_t>(model.sizeClassAxis)], 0) << mr::caseValues(model, c);
}

namespace
{

std::vector<mr::Case> settingsCases(const mr::Model& model,
                                    std::optional<std::uint64_t> seed,
                                    std::size_t limit = 100000)
{
    auto generator
        = mr::makeGenerator(mr::SETTINGS_STEPWISE_NEAR_BASE, model, model.baseCase(), 3, seed);
    std::vector<mr::Case> out;
    mr::Case c;
    while(out.size() < limit && generator->next(c))
    {
        out.push_back(c);
    }
    return out;
}

std::size_t coveredValuePairs(const std::vector<mr::Case>& cases)
{
    std::set<std::array<int, 4>> pairs;
    for(const mr::Case& c : cases)
    {
        for(std::size_t a = 0; a < c.size(); ++a)
        {
            for(std::size_t b = a + 1; b < c.size(); ++b)
            {
                if(c[a] != mr::INACTIVE && c[b] != mr::INACTIVE)
                {
                    pairs.insert({static_cast<int>(a), c[a], static_cast<int>(b), c[b]});
                }
            }
        }
    }
    return pairs.size();
}

// The cases of the tiers, without the list after the full tier.
std::vector<mr::Case> tierCases(const mr::Model& model, std::optional<std::uint64_t> seed)
{
    auto generator
        = mr::makeGenerator(mr::SETTINGS_STEPWISE_NEAR_BASE, model, model.baseCase(), 3, seed);
    std::vector<mr::Case> out;
    mr::Case c;
    while(generator->next(c) && std::string(generator->phase()) != "listing")
    {
        out.push_back(c);
    }
    return out;
}

} // namespace

TEST(TestModelRunnerPoc, TheSameSeedGivesTheSameListAndAnotherSeedChangesTheQuickTier)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_fwd"));
    const std::size_t quick = static_cast<std::size_t>(model.tierCounts[0]);
    const std::vector<mr::Case> one = settingsCases(model, 1U, quick);
    ASSERT_EQ(one.size(), quick);
    EXPECT_EQ(one, settingsCases(model, 1U, quick));
    const std::vector<mr::Case> two = settingsCases(model, 2U, quick);
    ASSERT_EQ(two.size(), quick);
    EXPECT_NE(one, two);
}

TEST(TestModelRunnerPoc, EverySeedCoversTheSamePairsAsSeedZero)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const std::vector<mr::Case> zero = tierCases(model, 0U);
    const std::size_t pairs = coveredValuePairs(zero);
    EXPECT_GT(pairs, 40u);
    bool anyDiffers = false;
    for(const std::uint64_t seed : {1U, 2U, 3U, 11U, 12345U})
    {
        SCOPED_TRACE(seed);
        const std::vector<mr::Case> cases = tierCases(model, seed);
        EXPECT_EQ(coveredValuePairs(cases), pairs);
        anyDiffers = anyDiffers || cases != zero;
    }
    EXPECT_TRUE(anyDiffers);
}

TEST(TestModelRunnerPoc, ATierRunHoldsThePositionsOfOneLongListForTheSameSeed)
{
    std::string text = modelText();
    const std::string group = "{id: dtypes, axes: [dtype, dtype_out]}";
    text.replace(
        text.find(group), group.size(), "{id: dtypes, tiers: [quick], axes: [dtype, dtype_out]}");
    const mr::Model model = mr::parseModel(text, "unit");
    ASSERT_NE(mr::modelForTier(model, 0).settingAxes, mr::modelForTier(model, 1).settingAxes);
    for(const std::uint64_t seed : {0U, 5U})
    {
        SCOPED_TRACE(seed);
        const std::vector<mr::Case> longList = settingsCases(model, seed);
        for(const std::size_t tier : {1U, 2U, 3U})
        {
            SCOPED_TRACE(mr::TIER_NAMES[tier]);
            auto counter = mr::makeGenerator(
                mr::SETTINGS_STEPWISE_NEAR_BASE, model, model.baseCase(), 3, seed);
            const std::uint64_t start = mr::tierStart(*counter, model.tierCounts, tier);
            ASSERT_GT(start, 0u);
            const auto generator = mr::makeGenerator(
                mr::SETTINGS_STEPWISE_NEAR_BASE, model, model.baseCase(), 3, seed);
            std::vector<mr::Case> run;
            std::ostringstream err;
            mr::forEachGenerated(*generator,
                                 "unit",
                                 model.tierCounts,
                                 tier,
                                 mr::tierRange(model.tierCounts, mr::TIER_NAMES[tier], true, start),
                                 {},
                                 err,
                                 [&](std::uint64_t, const mr::Case& c) {
                                     run.push_back(c);
                                     return true;
                                 });
            ASSERT_FALSE(run.empty());
            ASSERT_LE(start + run.size(), longList.size());
            for(std::size_t j = 0; j < run.size(); ++j)
            {
                EXPECT_EQ(run[j], longList[start + j]) << start << " " << j;
            }
        }
    }
}

TEST(TestModelRunnerPoc, TheDefaultSeedIsTheModelSeedAndAnExplicitSeedReplacesIt)
{
    const mr::Model seven = mr::parseModel(modelText(), "unit");
    ASSERT_EQ(seven.seed, 7u);
    std::string text = modelText();
    text.replace(text.find("{seed: 7,"), 9, "{seed: 8,");
    const mr::Model eight = mr::parseModel(text, "unit");
    ASSERT_EQ(eight.seed, 8u);
    EXPECT_EQ(tierCases(seven, std::nullopt), tierCases(seven, 7U));
    EXPECT_EQ(tierCases(seven, 8U), tierCases(eight, std::nullopt));
    EXPECT_NE(tierCases(seven, std::nullopt), tierCases(eight, std::nullopt));
}

namespace
{

std::string twoSettingModelText()
{
    return R"MODEL(
operation: Unit
axes:
  - id: a
    base: a1
    values: [{id: a1, usage: common}, {id: a2, usage: common}, {id: a3, usage: common}]
  - id: b
    base: b1
    values: [{id: b1, usage: common}, {id: b2, usage: common}, {id: b3, usage: common}]
tiers: {quick: 9, standard: 9, comprehensive: 9, full: 9}
generation: {seed: 0, generator_version: 6}
)MODEL";
}

std::vector<mr::Case> firstRowPerSeed(const mr::Model& model, std::uint64_t seeds)
{
    std::vector<mr::Case> rows;
    for(std::uint64_t seed = 0; seed < seeds; ++seed)
    {
        const std::vector<mr::Case> cases = settingsCases(model, seed, 1);
        EXPECT_EQ(cases.size(), 1u);
        rows.push_back(cases.front());
    }
    return rows;
}

std::string tieredModelText()
{
    std::string text = modelText();
    const std::string group = "{id: dtypes, axes: [dtype, dtype_out]}";
    text.replace(
        text.find(group), group.size(), "{id: dtypes, tiers: [quick], axes: [dtype, dtype_out]}");
    return text;
}

} // namespace

TEST(TestModelRunnerPoc, TheValueWithTheMostOpenPartnersIsChosenBySeedAmongEqualValues)
{
    const mr::Model model = mr::parseModel(twoSettingModelText(), "unit");
    std::set<int> firstSettingValues;
    for(const mr::Case& row : firstRowPerSeed(model, 40))
    {
        firstSettingValues.insert(row[0]);
    }
    EXPECT_GT(firstSettingValues.size(), 1u);
}

TEST(TestModelRunnerPoc, TheOpenPartnerOfTheChosenValueIsChosenBySeedAmongEqualPartners)
{
    const mr::Model model = mr::parseModel(twoSettingModelText(), "unit");
    bool bothAwayFromFirstFound = false;
    for(const mr::Case& row : firstRowPerSeed(model, 40))
    {
        bothAwayFromFirstFound = bothAwayFromFirstFound || (row[0] != 0 && row[1] != 0);
    }
    EXPECT_TRUE(bothAwayFromFirstFound);
}

TEST(TestModelRunnerPoc, LaterTiersOfATieredModelUseTheRunsSeed)
{
    const mr::Model model = mr::parseModel(tieredModelText(), "unit");
    ASSERT_NE(mr::modelForTier(model, 0).settingAxes, mr::modelForTier(model, 1).settingAxes);
    ASSERT_NE(model.seed, 5u);
    const std::uint64_t start = model.tierCounts[0];
    const std::vector<mr::Case> cases = settingsCases(model, 5U, start + 6);
    ASSERT_EQ(cases.size(), start + 6);
    const std::vector<mr::Case> expected = {
        {2, 0, 0, -1, 1, 0, 0},
        {0, 0, 1, 1, 1, 0, 0},
        {2, 1, 1, 1, 1, 0, 0},
        {2, 0, 0, -1, 0, 1, 0},
        {1, 0, 1, 1, 1, 1, 0},
        {2, 0, 1, 0, 1, 0, 0},
    };
    EXPECT_EQ(
        std::vector<mr::Case>(cases.begin() + static_cast<std::ptrdiff_t>(start), cases.end()),
        expected);
}

TEST(TestModelRunnerPoc, QuickOnlyGroupIsOneSettingInQuickAndSeparateSettingsLater)
{
    std::string text = modelText();
    const std::string group = "{id: dtypes, axes: [dtype, dtype_out]}";
    text.replace(
        text.find(group), group.size(), "{id: dtypes, tiers: [quick], axes: [dtype, dtype_out]}");
    const mr::Model model = mr::parseModel(text, "unit");
    const auto dtype = static_cast<std::size_t>(model.axisIndex("dtype"));
    const auto dtypeOut = static_cast<std::size_t>(model.axisIndex("dtype_out"));
    EXPECT_NE(model.settingOfAxis[dtype], model.settingOfAxis[dtypeOut]);
    for(std::size_t t = 0; t < mr::TIER_NAMES.size(); ++t)
    {
        const mr::Model tierModel = mr::modelForTier(model, t);
        EXPECT_EQ(tierModel.settingOfAxis[dtype] == tierModel.settingOfAxis[dtypeOut], t == 0)
            << mr::TIER_NAMES[t];
    }

    // As one setting, each common data-type pair meets each common value of every other setting
    // in the quick tier. As two settings, pairwise rows need not hold every such triple.
    const auto quickTriples = [](const mr::Model& m) {
        std::set<std::vector<int>> seen;
        for(const PocItem& item : pocStream(m, 3))
        {
            if(tierOfPhase(item.phase) != 0)
            {
                break;
            }
            for(std::size_t a = 0; a < m.axes.size(); ++a)
            {
                seen.insert({item.values[0], item.values[5], static_cast<int>(a), item.values[a]});
            }
        }
        return seen;
    };
    std::set<std::vector<int>> needed;
    mr::Case c(model.axes.size(), 0);
    allCombinations(model, 0, c, [&](const mr::Case& k) {
        for(std::size_t a = 0; a < model.axes.size(); ++a)
        {
            const mr::Axis& axis = model.axes[a];
            const bool held = axis.parent < 0
                              || (k[static_cast<std::size_t>(axis.parent)] != mr::INACTIVE
                                  && axis.activatingParentValues[static_cast<std::size_t>(
                                      k[static_cast<std::size_t>(axis.parent)])]);
            if(held != (k[a] != mr::INACTIVE)
               || (held && axis.values[static_cast<std::size_t>(k[a])].usage != mr::Usage::Common))
            {
                return;
            }
        }
        if(mr::firstViolatedRule(model, k) >= 0)
        {
            return;
        }
        for(std::size_t a = 0; a < model.axes.size(); ++a)
        {
            needed.insert({k[dtype], k[dtypeOut], static_cast<int>(a), k[a]});
        }
    });
    ASSERT_EQ(dtype, 0u);
    ASSERT_EQ(dtypeOut, 5u);
    const std::set<std::vector<int>> grouped = quickTriples(model);
    for(const std::vector<int>& triple : needed)
    {
        EXPECT_EQ(grouped.count(triple), 1u)
            << "dtype=" << triple[0] << " dtype_out=" << triple[1] << " axis "
            << model.axes[static_cast<std::size_t>(triple[2])].id << "=" << triple[3];
    }
    std::string separate = modelText();
    separate.replace(separate.find(group),
                     group.size(),
                     "{id: dtypes, tiers: [full], axes: [dtype, dtype_out]}");
    const std::set<std::vector<int>> paired = quickTriples(mr::parseModel(separate, "unit"));
    std::size_t missing = 0;
    for(const std::vector<int>& triple : needed)
    {
        missing += paired.count(triple) == 0 ? 1 : 0;
    }
    EXPECT_GT(missing, 0u);

    const std::vector<PocItem> first = pocStream(model, 3);
    const std::vector<PocItem> second = pocStream(model, 3);
    ASSERT_EQ(first.size(), second.size());
    std::set<std::uint64_t> unique;
    std::size_t last = 0;
    for(std::size_t i = 0; i < first.size(); ++i)
    {
        EXPECT_EQ(first[i].key, second[i].key);
        EXPECT_EQ(first[i].phase, second[i].phase);
        EXPECT_GE(tierOfPhase(first[i].phase), last) << first[i].phase;
        last = tierOfPhase(first[i].phase);
        EXPECT_TRUE(unique.insert(first[i].key).second) << i;
        EXPECT_LT(mr::firstViolatedRule(model, first[i].values), 0);
    }
    EXPECT_EQ(first.back().phase, "listing");
}

TEST(TestModelRunnerInstalledModels, TierCountsAreFixed)
{
    // Do not change these tier counts unless a timing analysis shows room in the tier time
    // budget.
    const std::vector<std::pair<const char*, mr::TierCounts>> expected = {
        {"_selftest", {10, 20, 35, 50}},
        {"pointwise", {300, 1500, 5000, 12000}},
        {"conv_fwd", {300, 1500, 5000, 12000}},
        {"sdpa_fwd", {300, 1500, 5000, 12000}},
        {"sdpa_bwd", {300, 1500, 5000, 12000}},
    };
    for(const auto& [op, counts] : expected)
    {
        SCOPED_TRACE(op);
        const mr::Model model = mr::loadModel(mr::modelDirectory(op));
        EXPECT_EQ(model.tierCounts, counts);
    }
}

TEST(TestModelRunnerTiers, PinsCompleteFromPlainBaseAndRunInTheirTierAndHigher)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const std::vector<mr::Pin> pins = mr::parsePins(model,
                                                    R"(
pins:
  - {id: P1, tier: standard, reason: r, values: {mask: present}}
  - {id: P2, tier: quick, reason: r, engines: [E1], values: {dtype: fp16}}
)",
                                                    "unit");
    ASSERT_EQ(pins.size(), 2u);
    mr::Case expected = model.baseCase();
    expected[static_cast<std::size_t>(model.axisIndex("mask"))] = 1;
    expected[static_cast<std::size_t>(model.axisIndex("mask_kind"))] = 0;
    EXPECT_EQ(pins[0].values, expected);
    ASSERT_EQ(pins[1].engines.size(), 1u);
    EXPECT_EQ(pins[1].engines[0].engine, "E1");
    EXPECT_TRUE(pins[1].engines[0].gpus.empty());
    EXPECT_TRUE(pins[1].engines[0].platforms.empty());

    auto pinIds = [&](std::string_view tier, bool increment) {
        std::vector<std::string> ids;
        for(const std::size_t p : mr::pinsOfTier(pins, tier, increment))
        {
            ids.push_back(pins[p].id);
        }
        return ids;
    };
    EXPECT_EQ(pinIds("quick", false), (std::vector<std::string>{"P2"}));
    EXPECT_EQ(pinIds("standard", false), (std::vector<std::string>{"P1", "P2"}));
    EXPECT_EQ(pinIds("full", false), (std::vector<std::string>{"P1", "P2"}));
    EXPECT_EQ(pinIds("standard", true), (std::vector<std::string>{"P1"}));
    EXPECT_EQ(pinIds("full", true), (std::vector<std::string>{}));
    EXPECT_THROW(mr::pinsOfTier(pins, "huge", false), std::runtime_error);
    EXPECT_THROW(mr::parsePins(model,
                               "pins: [{id: P, tier: quick, reason: r, values: {mask_kind: band}}]",
                               "unit"),
                 std::runtime_error);
}

TEST(TestModelRunnerTiers, APinThatBreaksAGapIsRefused)
{
    const mr::Model model = mr::parseModel(modelText() + R"MODEL(
exclusions:
  - id: X-GAP
    forbid: {heads: one, mask: present}
    category: reference_unsupported
    reason: "r"
)MODEL",
                                           "unit");
    const auto load = [&](const std::string& values) {
        return mr::parsePins(
            model, "pins: [{id: P, tier: quick, reason: r, values: " + values + "}]", "unit");
    };
    EXPECT_EQ(load("{heads: one}").size(), 1u);
    EXPECT_EQ(load("{mask: present}").size(), 1u);
    EXPECT_THAT(errorOf([&] { load("{heads: one, mask: present}"); }), HasSubstr("X-GAP"));
}

TEST(TestModelRunnerTiers, PinEnginesParsePlainListPerGpuAndPerGpuPlatformForms)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const std::vector<mr::Pin> pins = mr::parsePins(model,
                                                    R"(
pins:
  - {id: P1, tier: quick, reason: r, engines: [E1, E2]}
  - {id: P2, tier: quick, reason: r, engines: {E1: [gfx942, gfx950]}}
  - {id: P3, tier: quick, reason: r,
     engines: {E1: {gpus: [gfx942], platforms: [linux]}}}
  - {id: P4, tier: quick, reason: r, engines: {E1: {platforms: [windows]}}}
)",
                                                    "unit");
    ASSERT_EQ(pins.size(), 4u);

    ASSERT_EQ(pins[0].engines.size(), 2u);
    EXPECT_EQ(pins[0].engines[0].engine, "E1");
    EXPECT_TRUE(pins[0].engines[0].gpus.empty());
    EXPECT_TRUE(pins[0].engines[0].platforms.empty());
    EXPECT_EQ(pins[0].engines[1].engine, "E2");

    ASSERT_EQ(pins[1].engines.size(), 1u);
    EXPECT_EQ(pins[1].engines[0].engine, "E1");
    EXPECT_EQ(pins[1].engines[0].gpus, (std::vector<std::string>{"gfx942", "gfx950"}));
    EXPECT_TRUE(pins[1].engines[0].platforms.empty());

    ASSERT_EQ(pins[2].engines.size(), 1u);
    EXPECT_EQ(pins[2].engines[0].gpus, (std::vector<std::string>{"gfx942"}));
    EXPECT_EQ(pins[2].engines[0].platforms, (std::vector<std::string>{"linux"}));

    ASSERT_EQ(pins[3].engines.size(), 1u);
    EXPECT_TRUE(pins[3].engines[0].gpus.empty());
    EXPECT_EQ(pins[3].engines[0].platforms, (std::vector<std::string>{"windows"}));
}

TEST(TestModelRunnerTiers, PinEnginesRejectsUnrecognizedShapeOrKey)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    auto parse = [&](const std::string& engines) {
        return mr::parsePins(
            model, "pins: [{id: P, tier: quick, reason: r, engines: " + engines + "}]", "unit");
    };
    EXPECT_THROW(parse("5"), std::runtime_error);
    EXPECT_THROW(parse("{E1: 5}"), std::runtime_error);
    EXPECT_THROW(parse("{E1: {gpus: [gfx942], bogus: [linux]}}"), std::runtime_error);
}

TEST(TestModelRunnerTiers, RealModelPinsParseTheRealModelFlag)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const std::vector<mr::Pin> pins = mr::parsePins(model,
                                                    R"(
pins:
  - {id: PLAIN, tier: quick, reason: r}
  - {id: REAL, tier: quick, reason: r, real_model: true}
  - {id: OFF, tier: quick, reason: r, real_model: false}
)",
                                                    "unit");
    ASSERT_EQ(pins.size(), 3u);
    EXPECT_FALSE(pins[0].realModel);
    EXPECT_TRUE(pins[1].realModel);
    EXPECT_FALSE(pins[2].realModel);
    EXPECT_THROW(
        mr::parsePins(model, "pins: [{id: P, tier: quick, reason: r, real_model: maybe}]", "unit"),
        std::runtime_error);
}

TEST(TestModelRunnerTiers, PinNamesEngineGatesOnGpuAndPlatformIndependently)
{
    mr::Pin pin;
    pin.id = "P";
    pin.engines = {{"E1", {"gfx942"}, {}}, {"E2", {}, {"linux"}}};

    EXPECT_TRUE(mr::pinNamesEngine(pin, "E1", "gfx942", "linux"));
    EXPECT_TRUE(mr::pinNamesEngine(pin, "E1", "gfx942", "windows"));
    EXPECT_FALSE(mr::pinNamesEngine(pin, "E1", "gfx950", "linux"));

    EXPECT_TRUE(mr::pinNamesEngine(pin, "E2", "gfx942", "linux"));
    EXPECT_TRUE(mr::pinNamesEngine(pin, "E2", "gfx950", "linux"));
    EXPECT_FALSE(mr::pinNamesEngine(pin, "E2", "gfx942", "windows"));

    EXPECT_FALSE(mr::pinNamesEngine(pin, "E3", "gfx942", "linux"));
}

TEST(TestModelRunnerTiers, ModelByteChangeFailsUntilFingerprintIsUpdated)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_fingerprint");
    const std::filesystem::path dir = scratch.path();
    const std::string text = modelText();
    auto write = [&](const std::string& name, const std::string& bytes) {
        std::ofstream out(dir / name, std::ios::binary | std::ios::trunc);
        out << bytes;
    };
    write("model.yaml", text);
    auto currentFingerprint = [&]() {
        return mr::toHex16(mr::modelFingerprint(mr::fingerprintBytes(mr::loadModel(dir), dir)));
    };
    write("fingerprint.txt", currentFingerprint() + "\n");
    const mr::Model model = mr::loadModel(dir);
    EXPECT_NO_THROW(mr::checkFingerprint(model, dir));

    write("model.yaml", text + "# edited\n");
    EXPECT_THROW(mr::checkFingerprint(mr::loadModel(dir), dir), std::runtime_error);
    write("fingerprint.txt", currentFingerprint());
    EXPECT_NO_THROW(mr::checkFingerprint(mr::loadModel(dir), dir));
}

TEST(TestModelRunnerTiers, FingerprintCoversThePinsAndTheGraphTemplate)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_fp_files");
    const std::filesystem::path dir = scratch.path();
    auto write = [&](const std::string& name, const std::string& bytes) {
        std::ofstream out(dir / name, std::ios::binary | std::ios::trunc);
        out << bytes;
    };
    auto record = [&]() {
        write("fingerprint.txt",
              mr::toHex16(mr::modelFingerprint(mr::fingerprintBytes(mr::loadModel(dir), dir)))
                  + "\n");
    };
    write("model.yaml", modelText());
    record();
    EXPECT_NO_THROW(mr::checkFingerprint(mr::loadModel(dir), dir));

    write("pins.yaml", "pins: []\n");
    EXPECT_THROW(mr::checkFingerprint(mr::loadModel(dir), dir), std::runtime_error);
    record();
    EXPECT_NO_THROW(mr::checkFingerprint(mr::loadModel(dir), dir));
    write("pins.yaml", "pins: [ ]\n");
    EXPECT_THROW(mr::checkFingerprint(mr::loadModel(dir), dir), std::runtime_error);
    record();

    write("model.graph-template.json", "{\"a\": 1}\n");
    EXPECT_THROW(mr::checkFingerprint(mr::loadModel(dir), dir), std::runtime_error);
    record();
    EXPECT_NO_THROW(mr::checkFingerprint(mr::loadModel(dir), dir));
    write("model.graph-template.json", "{\"a\": 2}\n");
    EXPECT_THROW(mr::checkFingerprint(mr::loadModel(dir), dir), std::runtime_error);
}

TEST(TestModelRunnerTiers, FingerprintIgnoresCarriageReturns)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_fp_crlf");
    const std::filesystem::path root = scratch.path();
    const std::filesystem::path lf = root / "lf";
    const std::filesystem::path crlf = root / "crlf";
    std::filesystem::create_directories(lf);
    std::filesystem::create_directories(crlf);
    auto crlfOf = [](const std::string& text) {
        std::string out;
        for(const char c : text)
        {
            if(c == '\n')
            {
                out += '\r';
            }
            out += c;
        }
        return out;
    };
    const std::string yaml = modelText();
    const std::string pins = "pins: []\n# one\n# two\n";
    const std::string tmpl = "{\n\"a\": 1\n}\n";
    auto write = [](const std::filesystem::path& file, const std::string& bytes) {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out << bytes;
    };
    write(lf / "model.yaml", yaml);
    write(lf / "pins.yaml", pins);
    write(lf / "model.graph-template.json", tmpl);
    write(crlf / "model.yaml", crlfOf(yaml));
    write(crlf / "pins.yaml", crlfOf(pins));
    write(crlf / "model.graph-template.json", crlfOf(tmpl));
    ASSERT_NE(crlfOf(yaml), yaml);

    const std::string lfBytes = mr::fingerprintBytes(mr::loadModel(lf), lf);
    EXPECT_EQ(mr::fingerprintBytes(mr::loadModel(crlf), crlf), lfBytes);
    EXPECT_EQ(lfBytes.find('\r'), std::string::npos);

    write(crlf / "pins.yaml", crlfOf(pins) + "# edited\n");
    EXPECT_NE(mr::fingerprintBytes(mr::loadModel(crlf), crlf), lfBytes);
}

TEST(TestModelRunnerInstalledModels, QuickTierOfEveryModelHasValidCasesWithShapes)
{
    for(const char* op : {"_selftest", "sdpa_fwd", "pointwise", "conv_fwd", "sdpa_bwd"})
    {
        SCOPED_TRACE(op);
        const std::filesystem::path dir = mr::modelDirectory(op);
        const mr::Model model = mr::loadModel(dir);
        EXPECT_NO_THROW(mr::checkFingerprint(model, dir));
    }
    for(const char* op : {"sdpa_fwd", "pointwise", "conv_fwd", "sdpa_bwd"})
    {
        const mr::Model model = mr::loadModel(mr::modelDirectory(op));
        for(const char* name : GENERATORS)
        {
            SCOPED_TRACE(std::string(op) + " " + name);
            auto generator = mr::makeGenerator(name, model, model.baseCase());
            mr::Case c;
            for(std::uint64_t i = 0; i < model.tierCounts[0]; ++i)
            {
                ASSERT_TRUE(generator->next(c));
                ASSERT_LT(mr::firstViolatedRule(model, c), 0);
                const mr::CaseScope scope(model, c);
                for(const mr::TensorDef& t : model.tensors)
                {
                    ASSERT_NO_THROW(scope.tensor(t)) << t.id << " " << mr::caseValues(model, c);
                }
                for(const mr::Binding& b : model.bindings)
                {
                    ASSERT_NO_THROW(scope.binding(b)) << b.id;
                }
                ASSERT_NO_THROW(mr::fillRecipesOf(model, c, {})) << mr::caseValues(model, c);
            }
        }
    }
}

namespace
{

const char* const SHAPE_KEYS = R"MODEL(shape_axes: [dtype, dtype_out, heads, size_class]
shape_contexts: [dtype_out]
cost: {expression: "S * H", limits: {quick: 32, standard: 64, comprehensive: 512, full: 2048}}
)MODEL";

void replaceOnce(std::string& text, const std::string& from, const std::string& to)
{
    const std::size_t at = text.find(from);
    ASSERT_NE(at, std::string::npos) << from;
    text.replace(at, from.size(), to);
}

// The unit model with shapes-only values, a rule on a data-type pair and the given shape keys.
std::string shapeModelText(const std::string& shapeKeys = SHAPE_KEYS)
{
    std::string text = modelText(UNIT_TIERS, shapeKeys);
    replaceOnce(text,
                "{id: sbhd, usage: fringe}]",
                "{id: sbhd, usage: fringe}, {id: bsdh, usage: common, shapes_only: true}]");
    replaceOnce(text,
                "values: [{id: one, usage: common}, {id: many, usage: common}]",
                "values: [{id: one, usage: common}, {id: many, usage: common},"
                " {id: few, usage: common, shapes_only: true},"
                " {id: lots, usage: rare, shapes_only: true}]");
    replaceOnce(text,
                "    - {id: large, usage: fringe, values: {S_many: \"64\"}}\n",
                "    - {id: large, usage: fringe, values: {S_many: \"64\"}}\n"
                "    - {id: huge, usage: common, shapes_only: true, values: {S_many: \"128\"}}\n");
    replaceOnce(text,
                "rules:\n",
                "rules:\n  - id: R-FP16-FP32-OUT\n    forbid: {dtype: fp16, dtype_out: fp32}\n"
                "  - id: R-NO-LOTS\n    forbid: {heads: lots}\n");
    replaceOnce(
        text, "{one: \"1\", many: \"4\"}", "{one: \"1\", many: \"4\", few: \"2\", lots: \"16\"}");
    replaceOnce(text, "sbhd: \"3124\"}", "sbhd: \"3124\", bsdh: \"1342\"}");
    return text;
}

bool deadIn(const mr::Model& model, const std::string& axis, const std::string& value)
{
    return model.dead[static_cast<std::size_t>(model.axisIndex(axis))]
                     [static_cast<std::size_t>(valueOf(model, axis, value))];
}

} // namespace

TEST(TestModelRunnerInstalledModels, SdpaBwdJoinsItsDataTypesInEveryTier)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto dtypeIo = static_cast<std::size_t>(model.axisIndex("dtype_io"));
    const auto biasDtype = static_cast<std::size_t>(model.axisIndex("bias_dtype"));
    for(std::size_t t = 0; t < mr::TIER_NAMES.size(); ++t)
    {
        const mr::Model tierModel = mr::modelForTier(model, t);
        EXPECT_EQ(tierModel.settingOfAxis[dtypeIo], tierModel.settingOfAxis[biasDtype])
            << mr::TIER_NAMES[t];
    }
}

TEST(TestModelRunnerInstalledModels, SdpaBwdFillRangeRecipesReachTheHarnessFillTable)
{
    using hipdnn_integration_tests::FillRecipe;
    using hipdnn_integration_tests::InputFillRecipes;
    using Recipes = std::map<std::int64_t, FillRecipe>;

    constexpr std::int64_t K_UID = 0;
    constexpr std::int64_t Q_UID = 2;
    constexpr std::int64_t DO_UID = 7;
    constexpr std::int64_t BIAS_UID = 9;
    const std::map<std::string, Recipes> expected = {
        {"unit", {}},
        {"qk_wide3", {{Q_UID, FillRecipe::free(-3, 3)}, {K_UID, FillRecipe::free(-3, 3)}}},
        {"qk_wide4", {{Q_UID, FillRecipe::free(-4, 4)}, {K_UID, FillRecipe::free(-4, 4)}}},
        {"do_small", {{DO_UID, FillRecipe::free(-0.25F, 0.25F)}}},
        {"qk_wide3_do_small",
         {{Q_UID, FillRecipe::free(-3, 3)},
          {K_UID, FillRecipe::free(-3, 3)},
          {DO_UID, FillRecipe::free(-0.25F, 0.25F)}}},
        {"do_wide2", {{DO_UID, FillRecipe::free(-2, 2)}}},
        {"bias_neg", {{BIAS_UID, FillRecipe::free(-4, 0)}}},
    };

    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto fillRange = static_cast<std::size_t>(model.axisIndex("fill_range"));
    const auto bias = static_cast<std::size_t>(model.axisIndex("bias"));
    const mr::Axis& axis = model.axes[fillRange];
    ASSERT_EQ(axis.values.size(), expected.size());
    for(const mr::AxisValue& value : axis.values)
    {
        ASSERT_EQ(expected.count(value.id), 1u) << value.id;
    }

    for(std::size_t v = 0; v < axis.values.size(); ++v)
    {
        for(const char* biasValue : {"absent", "present"})
        {
            const std::string& id = axis.values[v].id;
            SCOPED_TRACE("fill_range=" + id + " bias=" + biasValue);
            const bool hasBias = std::string(biasValue) == "present";
            if(id == "bias_neg" && !hasBias)
            {
                continue;
            }
            mr::Case partial(model.axes.size(), mr::INACTIVE);
            partial[fillRange] = static_cast<int>(v);
            partial[bias] = valueOf(model, "bias", biasValue);
            const mr::Case c = mr::completeFromPlainBase(model, partial, "case");
            ASSERT_LT(mr::firstViolatedRule(model, c), 0);

            std::unordered_map<std::int64_t, nlohmann::json> inputs;
            for(const auto& [uid, text] : mr::fillRecipesOf(model, c, {}))
            {
                inputs[uid] = nlohmann::json::parse(*text);
            }
            InputFillRecipes table;
            ASSERT_NO_THROW(table.loadFromJson(inputs));

            Recipes want = expected.at(id);
            if(!hasBias)
            {
                want.erase(BIAS_UID);
            }
            const auto got = table.fills();
            EXPECT_EQ(got.size(), want.size());
            for(const auto& [uid, recipe] : want)
            {
                ASSERT_EQ(got.count(uid), 1u) << "tensor uid " << uid;
                EXPECT_EQ(table.fill(uid), recipe) << "tensor uid " << uid;
            }
        }
    }
}

TEST(TestModelRunnerInstalledModels, SdpaBwdBiasFillRangeNeedsABias)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto fillRange = static_cast<std::size_t>(model.axisIndex("fill_range"));
    const auto bias = static_cast<std::size_t>(model.axisIndex("bias"));
    const int biasNeg = valueOf(model, "fill_range", "bias_neg");
    const int biasPresent = valueOf(model, "bias", "present");
    ASSERT_GE(biasNeg, 0);

    mr::Case withoutBias = model.baseCase();
    withoutBias[fillRange] = biasNeg;
    const int broken = mr::firstViolatedRule(model, withoutBias);
    ASSERT_GE(broken, 0);
    EXPECT_EQ(mr::violatedRuleId(model, broken), "MR-FILL-BIAS-NEEDS-BIAS");

    mr::Case partial(model.axes.size(), mr::INACTIVE);
    partial[fillRange] = biasNeg;
    partial[bias] = biasPresent;
    const mr::Case withBias = mr::completeFromPlainBase(model, partial, "case");
    EXPECT_LT(mr::firstViolatedRule(model, withBias), 0);

    const std::vector<mr::Case> cases = settingsCases(model, std::nullopt, model.tierCounts[3]);
    ASSERT_EQ(cases.size(), model.tierCounts[3]);
    std::size_t biasNegCases = 0;
    for(const mr::Case& c : cases)
    {
        if(c[fillRange] == biasNeg)
        {
            ++biasNegCases;
            EXPECT_EQ(c[bias], biasPresent) << mr::caseValues(model, c);
        }
    }
    EXPECT_GT(biasNegCases, 0u);
}

TEST(TestModelRunnerInstalledModels, SdpaBwdFillRangeValuesAppearInTheTiersTheirUsageAllows)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto fillRange = static_cast<std::size_t>(model.axisIndex("fill_range"));
    const mr::Axis& axis = model.axes[fillRange];
    const std::vector<mr::Case> cases = settingsCases(model, std::nullopt, model.tierCounts[3]);
    ASSERT_EQ(cases.size(), model.tierCounts[3]);
    const auto valuesWithin = [&](std::uint64_t count) {
        std::set<std::string> ids;
        for(std::size_t i = 0; i < count; ++i)
        {
            ids.insert(axis.values[static_cast<std::size_t>(cases[i][fillRange])].id);
        }
        return ids;
    };
    EXPECT_EQ(valuesWithin(model.tierCounts[0]), (std::set<std::string>{"unit", "qk_wide3"}));
    EXPECT_EQ(valuesWithin(model.tierCounts[1]),
              (std::set<std::string>{
                  "unit", "qk_wide3", "qk_wide4", "do_small", "qk_wide3_do_small", "bias_neg"}));
    EXPECT_EQ(valuesWithin(model.tierCounts[3]),
              (std::set<std::string>{"unit",
                                     "qk_wide3",
                                     "qk_wide4",
                                     "do_small",
                                     "qk_wide3_do_small",
                                     "do_wide2",
                                     "bias_neg"}));
}

TEST(TestModelRunnerInstalledModels, SdpaBwdPinsCanNameOrGiveFillRanges)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto fillRange = static_cast<std::size_t>(model.axisIndex("fill_range"));
    const auto load = [&](const std::string& pin) {
        return mr::parsePins(model, "pins: [{id: P, tier: quick, reason: r, " + pin + "}]", "unit");
    };
    const std::string wide3 = R"({"kind": "free", "lo": -3, "hi": 3})";

    const std::vector<mr::Pin> named = load("fill: qk_wide3");
    const std::vector<mr::Pin> valued = load("values: {fill_range: qk_wide3}");
    ASSERT_EQ(named.size(), 1u);
    ASSERT_EQ(valued.size(), 1u);
    EXPECT_EQ(named[0].values, valued[0].values);
    EXPECT_EQ(named[0].values[fillRange], valueOf(model, "fill_range", "qk_wide3"));
    EXPECT_TRUE(named[0].fill.empty());
    EXPECT_EQ(mr::caseKeyOf(model, named[0].values, named[0].fill),
              mr::caseKeyOf(model, valued[0].values, valued[0].fill));
    std::map<std::int64_t, nlohmann::json> namedRecipes;
    for(const auto& [uid, text] : recipeTexts(model, named[0].values, named[0].fill))
    {
        namedRecipes[uid] = nlohmann::json::parse(text);
    }
    EXPECT_EQ(namedRecipes,
              (std::map<std::int64_t, nlohmann::json>{{0, nlohmann::json::parse(wide3)},
                                                      {2, nlohmann::json::parse(wide3)}}));

    const std::vector<mr::Pin> plain = load("values: {}");
    const std::vector<mr::Pin> inlined = load(R"(fill: {Q: '{"kind": "free", "lo": -3, "hi": 3}', )"
                                              R"(K: '{"kind": "free", "lo": -3, "hi": 3}', )"
                                              R"(dO: '{"kind": "free", "lo": -0.5, "hi": 0.5}'})");
    ASSERT_EQ(plain.size(), 1u);
    ASSERT_EQ(inlined.size(), 1u);
    EXPECT_EQ(inlined[0].values, plain[0].values);
    EXPECT_EQ(inlined[0].values[fillRange], valueOf(model, "fill_range", "unit"));
    EXPECT_NE(mr::caseKeyOf(model, inlined[0].values, inlined[0].fill),
              mr::caseKeyOf(model, plain[0].values, plain[0].fill));
    EXPECT_EQ(recipeTexts(model, inlined[0].values, inlined[0].fill),
              (RecipeTexts{{0, R"({"hi":3,"kind":"free","lo":-3})"},
                           {2, R"({"hi":3,"kind":"free","lo":-3})"},
                           {7, R"({"hi":0.5,"kind":"free","lo":-0.5})"}}));

    EXPECT_THAT(errorOf([&] { load("fill: bias_neg, values: {bias: absent}"); }),
                HasSubstr("breaks rule MR-FILL-BIAS-NEEDS-BIAS"));
    EXPECT_THAT(errorOf([&] {
                    load(R"(values: {bias: absent}, fill: {Bias: '{"kind": "free", "lo": -4, )"
                         R"("hi": 0}'})");
                }),
                HasSubstr("tensor Bias is not in this case"));
    EXPECT_THAT(errorOf([&] {
                    load(R"(values: {fill_range: qk_wide3}, fill: {Q: '{"kind": "free", )"
                         R"("lo": -1, "hi": 1}'})");
                }),
                HasSubstr("tensor Q is already filled by fill_range=qk_wide3"));
    EXPECT_THAT(errorOf([&] { load("fill: qk_wide3, fill: {Q: '{}'}"); }),
                HasSubstr("duplicate key 'fill'"));
}

TEST(TestModelRunnerInstalledModels, ShippedFillProfilesKeepTheirRecipes)
{
    using Profiles = std::map<std::string, std::map<std::string, mr::FillRecipes>>;
    const auto profilesOf = [](const char* op) {
        const mr::Model model = mr::loadModel(mr::modelDirectory(op));
        Profiles out;
        for(const mr::FillProfileSet& set : model.fillProfiles)
        {
            const mr::Axis& axis = model.axes[static_cast<std::size_t>(set.axis)];
            for(std::size_t v = 0; v < axis.values.size(); ++v)
            {
                if(set.byValue[v].has_value())
                {
                    out[axis.id][axis.values[v].id] = *set.byValue[v];
                }
            }
        }
        return out;
    };

    const std::string in0 = R"({"kind": "free", "lo": 0.25, "hi": 2.0})";
    const std::string mask
        = R"({"kind": "values", "repeat": true, "values": [1, 0, 0, 1, 1, 0, 1]})";
    const std::string v = R"({"kind": "free", "lo": 0, "hi": 1})";
    EXPECT_EQ(profilesOf("pointwise"),
              (Profiles{{"mode",
                         {{"log", {{"In0", in0}}},
                          {"sqrt", {{"In0", in0}}},
                          {"rsqrt", {{"In0", in0}}},
                          {"reciprocal", {{"In0", in0}}},
                          {"binary_select", {{"Mask", mask}}}}}}));
    EXPECT_EQ(profilesOf("sdpa_bwd").at("v_values"),
              (std::map<std::string, mr::FillRecipes>{{"positive", {{"V", v}}}}));
}

TEST(TestModelRunnerInstalledModels, SdpaBwdQuickGivesEveryDataTypeCombinationItsFeatures)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto axisOf
        = [&](const char* id) { return static_cast<std::size_t>(model.axisIndex(id)); };
    const std::size_t dtypeIo = axisOf("dtype_io");
    const std::size_t biasDtype = axisOf("bias_dtype");
    const std::size_t sinkDtype = axisOf("sink_dtype");
    const std::size_t attentionSinks = axisOf("attention_sinks");
    const std::size_t sizeClass = axisOf("size_class");
    const std::size_t bias = axisOf("bias");
    const int biasAbsent = valueOf(model, "bias", "absent");
    const int biasPresent = valueOf(model, "bias", "present");

    // The sink axes are not counted: a rule ties a 16-bit sink to the data type of Q, so the sink
    // data types cannot all occur beside a given data type.
    // The common values of the other axes that a case with, and a case without, a bias can hold.
    using AxisValueId = std::pair<std::size_t, int>;
    std::set<AxisValueId> withBias;
    std::set<AxisValueId> withoutBias;
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        if(a == dtypeIo || a == biasDtype || a == sinkDtype || a == attentionSinks
           || a == sizeClass)
        {
            continue;
        }
        const mr::Axis& axis = model.axes[a];
        for(std::size_t v = 0; v < axis.values.size(); ++v)
        {
            if(axis.values[v].usage != mr::Usage::Common || axis.values[v].shapesOnly)
            {
                continue;
            }
            const AxisValueId held{a, static_cast<int>(v)};
            const bool needsBias
                = axis.parent == static_cast<int>(bias) || held == AxisValueId{bias, biasPresent};
            if(held != AxisValueId{bias, biasAbsent})
            {
                withBias.insert(held);
            }
            if(!needsBias)
            {
                withoutBias.insert(held);
            }
        }
    }

    // A combination is its data type and its bias data type, INACTIVE without a bias.
    std::map<std::pair<int, int>, std::set<AxisValueId>> reach;
    for(const mr::Case& c : settingsCases(model, std::nullopt, model.tierCounts[0]))
    {
        std::set<AxisValueId>& held = reach[{c[dtypeIo], c[biasDtype]}];
        for(std::size_t a = 0; a < c.size(); ++a)
        {
            if(c[a] != mr::INACTIVE)
            {
                held.insert({a, c[a]});
            }
        }
    }

    for(const char* io : {"fp16", "bf16"})
    {
        for(const char* biasType : {"-", "fp32", "fp16", "bf16"})
        {
            SCOPED_TRACE(std::string(io) + " " + biasType);
            const bool hasBias = std::string(biasType) != "-";
            const auto found
                = reach.find({valueOf(model, "dtype_io", io),
                              hasBias ? valueOf(model, "bias_dtype", biasType) : mr::INACTIVE});
            ASSERT_NE(found, reach.end());
            const std::set<AxisValueId>& possible = hasBias ? withBias : withoutBias;
            std::size_t reached = 0;
            for(const AxisValueId& value : found->second)
            {
                reached += possible.count(value);
            }
            EXPECT_GE(reached * 100, possible.size() * 60) << reached << " of " << possible.size();
        }
    }
}

TEST(TestModelRunnerInstalledModels, SdpaBwdShapesListHasNoBiasAndAllDataTypes)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto dtypeIo = static_cast<std::size_t>(model.axisIndex("dtype_io"));
    const auto bias = static_cast<std::size_t>(model.axisIndex("bias"));
    const int biasAbsent = valueOf(model, "bias", "absent");
    auto generator = mr::makeGenerator(mr::SHAPES_AT_BASE, model, model.baseCase());
    std::set<int> dataTypes;
    mr::Case c;
    for(std::uint64_t i = 0; i < model.tierCounts[1]; ++i)
    {
        ASSERT_TRUE(generator->next(c));
        EXPECT_EQ(c[bias], biasAbsent) << mr::caseValues(model, c);
        dataTypes.insert(c[dtypeIo]);
    }
    EXPECT_EQ(dataTypes,
              (std::set<int>{valueOf(model, "dtype_io", "fp32"),
                             valueOf(model, "dtype_io", "fp16"),
                             valueOf(model, "dtype_io", "bf16")}));
}

TEST(TestModelRunnerShapes, ReadsShapeKeysAndRejectsBadOnes)
{
    const mr::Model model = mr::parseModel(shapeModelText(), "unit");
    std::vector<std::string> shapeAxes;
    for(const int a : model.shapeAxes)
    {
        shapeAxes.push_back(model.axes[static_cast<std::size_t>(a)].id);
    }
    EXPECT_EQ(shapeAxes, (std::vector<std::string>{"dtype", "dtype_out", "heads", "size_class"}));
    EXPECT_EQ(model.shapeContexts, (std::vector<int>{model.axisIndex("dtype_out")}));
    ASSERT_TRUE(model.cost.has_value());
    EXPECT_EQ(model.cost->text(), "S * H");
    EXPECT_EQ(model.costLimits, (std::array<std::uint64_t, 4>{32, 64, 512, 2048}));
    const mr::Axis& heads = model.axes[static_cast<std::size_t>(model.axisIndex("heads"))];
    EXPECT_FALSE(heads.values[0].shapesOnly);
    EXPECT_TRUE(heads.values[2].shapesOnly);

    const mr::Model plain = mr::parseModel(modelText(), "unit");
    EXPECT_TRUE(plain.shapeAxes.empty());
    EXPECT_TRUE(plain.shapeContexts.empty());
    EXPECT_FALSE(plain.cost.has_value());

    const auto withKeys = [](const std::string& keys) { return errorOf(shapeModelText(keys)); };
    const std::string cost = "cost: {expression: \"S * H\", limits: {quick: 32, standard: 64, "
                             "comprehensive: 512, full: 2048}}\n";
    const std::string axes = "shape_axes: [dtype, dtype_out, heads, size_class]\n";
    std::string badFlag = shapeModelText();
    replaceOnce(badFlag,
                "{id: few, usage: common, shapes_only: true}",
                "{id: few, usage: common, shapes_only: yes}");
    EXPECT_THAT(errorOf(badFlag), HasSubstr("shapes_only must be true or false"));
    std::string badClassFlag = shapeModelText();
    replaceOnce(
        badClassFlag, "shapes_only: true, values: {S_many", "shapes_only: 1, values: {S_many");
    EXPECT_THAT(errorOf(badClassFlag), HasSubstr("shapes_only must be true or false"));
    EXPECT_THAT(withKeys("shape_axes: [dtype, dtype_out, nope]\n"),
                HasSubstr("unknown axis 'nope'"));
    EXPECT_THAT(withKeys("shape_axes: [dtype, dtype_out, dtype]\n"),
                HasSubstr("shape_axes: duplicate axis 'dtype'"));
    EXPECT_THAT(withKeys("shape_axes: [dtype, heads]\n"),
                HasSubstr("group dtypes has axes inside and outside shape_axes"));
    EXPECT_THAT(withKeys(axes + "shape_contexts: [mask]\n"),
                HasSubstr("shape_contexts: axis mask is not in shape_axes"));
    EXPECT_THAT(withKeys("shape_contexts: [dtype]\n"),
                HasSubstr("shape_contexts: axis dtype is not in shape_axes"));
    EXPECT_THAT(
        withKeys(axes + "cost: {limits: {quick: 1, standard: 1, comprehensive: 1, full: 1}}\n"),
        HasSubstr("expression"));
    EXPECT_THAT(
        withKeys(axes + "cost: {expression: \"S\", limits: {quick: 1, standard: 1, full: 1}}\n"),
        HasSubstr("comprehensive"));
    std::string zero = cost;
    replaceOnce(zero, "quick: 32", "quick: 0");
    EXPECT_THAT(withKeys(axes + zero), HasSubstr("cost.limits.quick must be at least 1"));
    std::string falling = cost;
    replaceOnce(falling, "comprehensive: 512", "comprehensive: 63");
    EXPECT_THAT(withKeys(axes + falling),
                HasSubstr("cost limit of tier comprehensive is smaller than the tier below it"));
    std::string unknown = cost;
    replaceOnce(unknown, "S * H", "S * Q");
    EXPECT_THAT(withKeys(axes + unknown), HasSubstr("cost reads unknown variable 'Q'"));
    std::string strides = cost;
    replaceOnce(strides, "S * H", "strides(perm, 0, 1)");
    EXPECT_NE(withKeys(axes + strides), "no error");
}

TEST(TestModelRunnerShapes, ShapesOnlyValuesAreDeadInTheModelAndLiveInTheView)
{
    const mr::Model model = mr::parseModel(shapeModelText(), "unit");
    EXPECT_TRUE(deadIn(model, "heads", "few"));
    EXPECT_TRUE(deadIn(model, "heads", "lots"));
    EXPECT_TRUE(deadIn(model, "size_class", "huge"));
    EXPECT_TRUE(deadIn(model, "layout", "bsdh"));
    EXPECT_FALSE(deadIn(model, "heads", "one"));

    const mr::Model view = mr::detail::shapesView(model);
    EXPECT_FALSE(deadIn(view, "heads", "few"));
    EXPECT_TRUE(deadIn(view, "heads", "lots"));
    EXPECT_FALSE(deadIn(view, "size_class", "huge"));
    EXPECT_FALSE(deadIn(view, "size_class", "large"));
    EXPECT_FALSE(deadIn(view, "dtype", "fp32"));
    EXPECT_TRUE(deadIn(view, "layout", "bsdh"));
}

TEST(TestModelRunnerShapes, ViewKeepsNonShapeAxesAtTheBase)
{
    const mr::Model model = mr::parseModel(shapeModelText(), "unit");
    const auto live = [](const mr::Model& m, const std::string& axis) {
        std::vector<std::string> out;
        const auto a = static_cast<std::size_t>(m.axisIndex(axis));
        for(std::size_t v = 0; v < m.axes[a].values.size(); ++v)
        {
            if(!m.dead[a][v])
            {
                out.push_back(m.axes[a].values[v].id);
            }
        }
        return out;
    };
    using Ids = std::vector<std::string>;
    const mr::Model view = mr::detail::shapesView(model);
    EXPECT_EQ(live(view, "layout"), (Ids{"bhsd"}));
    EXPECT_EQ(live(view, "mask"), (Ids{"absent"}));
    EXPECT_EQ(live(view, "mask_kind"), (Ids{"causal"}));
    EXPECT_EQ(live(view, "heads"), (Ids{"one", "many", "few"}));
    EXPECT_EQ(live(view, "size_class"), (Ids{"small", "large", "huge"}));

    const mr::Case masked = model.baseCase("masked");
    const mr::Model maskedView = mr::detail::shapesView(model, masked);
    EXPECT_EQ(live(maskedView, "mask"), (Ids{"present"}));
    EXPECT_EQ(live(maskedView, "mask_kind"), (Ids{"causal"}));

    const mr::Case base = model.baseCase();
    const mr::detail::CaseBuilder builder(view, base);
    mr::Case c;
    ASSERT_TRUE(builder.buildWithRetries(
        {{model.axisIndex("heads"), valueOf(model, "heads", "few")},
         {model.axisIndex("size_class"), valueOf(model, "size_class", "huge")}},
        mr::detail::BuildLimits{},
        4,
        c));
    for(const char* axis : {"layout", "mask", "mask_kind"})
    {
        const auto a = static_cast<std::size_t>(model.axisIndex(axis));
        EXPECT_EQ(c[a], base[a]) << axis;
    }
}

TEST(TestModelRunnerShapes, OtherGeneratorsNeverEmitAShapesOnlyValue)
{
    const mr::Model model = mr::parseModel(shapeModelText(), "unit");
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        auto generator = mr::makeGenerator(name, model, model.baseCase());
        mr::Case c;
        int cases = 0;
        for(; cases < 400 && generator->next(c); ++cases)
        {
            for(std::size_t a = 0; a < model.axes.size(); ++a)
            {
                if(c[a] != mr::INACTIVE)
                {
                    EXPECT_FALSE(model.axes[a].values[static_cast<std::size_t>(c[a])].shapesOnly)
                        << mr::caseValues(model, c);
                }
            }
        }
        EXPECT_GT(cases, 10);
    }
}

TEST(TestModelRunnerShapes, CostEvaluatesFromVariables)
{
    const mr::Model model = mr::parseModel(shapeModelText(), "unit");
    mr::Case c = model.baseCase();
    EXPECT_EQ(mr::caseCost(model, c), 8 * 4);
    c[static_cast<std::size_t>(model.axisIndex("heads"))] = valueOf(model, "heads", "one");
    EXPECT_EQ(mr::caseCost(model, c), 8 * 1);
    c[static_cast<std::size_t>(model.axisIndex("heads"))] = valueOf(model, "heads", "few");
    c[static_cast<std::size_t>(model.axisIndex("size_class"))]
        = valueOf(model, "size_class", "huge");
    EXPECT_EQ(mr::caseCost(model, c), 128 * 2);
    const mr::Model plain = mr::parseModel(modelText(), "unit");
    EXPECT_THROW(mr::caseCost(plain, plain.baseCase()), std::runtime_error);
}

TEST(TestModelRunnerShapes, GroupIsOneSettingAndOneContextOfItsValidCombinations)
{
    const mr::Model model = mr::parseModel(shapeModelText(), "unit");
    const mr::Model view = mr::detail::shapesView(model);
    const int dtype = model.axisIndex("dtype");
    const int dtypeOut = model.axisIndex("dtype_out");
    const int setting = view.settingOfAxis[static_cast<std::size_t>(dtype)];
    ASSERT_EQ(setting, view.settingOfAxis[static_cast<std::size_t>(dtypeOut)]);

    std::set<std::pair<std::string, std::string>> combinations;
    for(const auto& value : mr::detail::settingValues(view, model.baseCase(), setting))
    {
        ASSERT_EQ(value.size(), 2u);
        ASSERT_EQ(value[0].first, dtype);
        ASSERT_EQ(value[1].first, dtypeOut);
        const auto& dtypes = model.axes[static_cast<std::size_t>(dtype)].values;
        const auto& outs = model.axes[static_cast<std::size_t>(dtypeOut)].values;
        EXPECT_TRUE(combinations
                        .emplace(dtypes[static_cast<std::size_t>(value[0].second)].id,
                                 outs[static_cast<std::size_t>(value[1].second)].id)
                        .second);
    }
    using Pairs = std::set<std::pair<std::string, std::string>>;
    EXPECT_EQ(combinations,
              (Pairs{{"bf16", "bf16"},
                     {"bf16", "fp32"},
                     {"fp16", "bf16"},
                     {"fp32", "bf16"},
                     {"fp32", "fp32"}}));

    EXPECT_EQ(mr::detail::contextSettings(view), (std::vector<int>{setting}));
    std::string both = SHAPE_KEYS;
    replaceOnce(both, "shape_contexts: [dtype_out]", "shape_contexts: [dtype_out, heads, dtype]");
    const mr::Model bothModel = mr::parseModel(shapeModelText(both), "unit");
    const mr::Model bothView = mr::detail::shapesView(bothModel);
    EXPECT_EQ(mr::detail::contextSettings(bothView),
              (std::vector<int>{
                  setting,
                  bothView.settingOfAxis[static_cast<std::size_t>(bothModel.axisIndex("heads"))]}));

    std::string quickOnly = shapeModelText();
    replaceOnce(quickOnly,
                "{id: dtypes, axes: [dtype, dtype_out]}",
                "{id: dtypes, tiers: [quick], axes: [dtype, dtype_out]}");
    const mr::Model tiered = mr::parseModel(quickOnly, "unit");
    const mr::Model quickView = mr::detail::shapesView(mr::modelForTier(tiered, 0));
    const mr::Model standardView = mr::detail::shapesView(mr::modelForTier(tiered, 1));
    EXPECT_EQ(mr::detail::contextSettings(quickView),
              (std::vector<int>{quickView.settingOfAxis[static_cast<std::size_t>(dtype)]}));
    EXPECT_EQ(mr::detail::contextSettings(standardView),
              (std::vector<int>{standardView.settingOfAxis[static_cast<std::size_t>(dtypeOut)]}));
    EXPECT_NE(standardView.settingOfAxis[static_cast<std::size_t>(dtype)],
              standardView.settingOfAxis[static_cast<std::size_t>(dtypeOut)]);
}

namespace
{

const char* const SHAPES_TIERS = "{quick: 8, standard: 16, comprehensive: 24, full: 400}";

std::string shapesModel(const std::string& keys = SHAPE_KEYS,
                        const std::string& tiers = SHAPES_TIERS)
{
    std::string text = shapeModelText(keys);
    replaceOnce(text, std::string("tiers: ") + UNIT_TIERS, "tiers: " + tiers);
    return text;
}

struct ShapesRun
{
    std::vector<mr::Case> cases;
    std::vector<std::string> phases;
    // The run-time tier of each case.
    std::vector<std::size_t> tiers;
    // The case count at each early tier end.
    std::vector<std::size_t> tierEnds;
    std::vector<std::string> neverFit;
    std::string err;
};

ShapesRun runShapes(const mr::Model& model,
                    const mr::Case& base,
                    std::optional<std::uint64_t> seed = std::nullopt,
                    mr::ShapesMode shapes = mr::ShapesMode::All)
{
    ShapesRun run;
    ::testing::internal::CaptureStderr();
    const auto generator = mr::makeGenerator(mr::SHAPES_AT_BASE, model, base, 3, seed, shapes);
    mr::TierCursor cursor(model.tierCounts);
    mr::Case c;
    while(run.cases.size() < 1000)
    {
        if(generator->next(c))
        {
            run.cases.push_back(c);
            run.phases.emplace_back(generator->phase());
            run.tiers.push_back(cursor.tier());
            cursor.advance();
            continue;
        }
        if(!generator->tierEnded() || !cursor.endTier())
        {
            break;
        }
        run.tierEnds.push_back(run.cases.size());
    }
    run.neverFit = generator->neverFit();
    run.err = ::testing::internal::GetCapturedStderr();
    return run;
}

// The run-time tier of the case at `position`, or 4 past the last case.
std::size_t tierAt(const ShapesRun& run, std::size_t position)
{
    return position < run.tiers.size() ? run.tiers[position] : 4;
}

// The cases that a run of one tier visits, their indices in the run, and the runner's stderr.
struct ListedRun
{
    std::vector<mr::Case> cases;
    std::vector<std::uint64_t> indices;
    std::string err;
};

ListedRun listTier(mr::CaseGenerator& generator,
                   const mr::Model& model,
                   std::size_t tier,
                   bool increment,
                   std::uint64_t start,
                   const std::filesystem::path& reportDir = {})
{
    ListedRun run;
    std::ostringstream err;
    mr::forEachGenerated(generator,
                         "unit",
                         model.tierCounts,
                         tier,
                         mr::tierRange(model.tierCounts, mr::TIER_NAMES[tier], increment, start),
                         reportDir,
                         err,
                         [&](std::uint64_t j, const mr::Case& c) {
                             run.indices.push_back(j);
                             run.cases.push_back(c);
                             return true;
                         });
    run.err = err.str();
    return run;
}

std::string valueAt(const mr::Model& model, const mr::Case& c, const std::string& axis)
{
    const auto a = static_cast<std::size_t>(model.axisIndex(axis));
    return c[a] == mr::INACTIVE ? "-" : model.axes[a].values[static_cast<std::size_t>(c[a])].id;
}

// The first position whose case holds the value, or the case count.
std::size_t firstWith(const mr::Model& model,
                      const ShapesRun& run,
                      const std::string& axis,
                      const std::string& value)
{
    std::size_t p = 0;
    while(p < run.cases.size() && valueAt(model, run.cases[p], axis) != value)
    {
        ++p;
    }
    return p;
}

mr::ForbidRule forbidRule(const mr::Model& model,
                          const std::vector<std::pair<std::string, std::string>>& terms)
{
    mr::ForbidRule rule{"ENV-TEST", {}};
    for(const auto& [axis, value] : terms)
    {
        const auto a = static_cast<std::size_t>(model.axisIndex(axis));
        std::vector<bool> marked(model.axes[a].values.size(), false);
        marked[static_cast<std::size_t>(valueOf(model, axis, value))] = true;
        rule.terms.emplace_back(model.axisIndex(axis), marked);
    }
    return rule;
}

std::size_t occurrences(const std::string& text, const std::string& part)
{
    std::size_t n = 0;
    for(std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1))
    {
        ++n;
    }
    return n;
}

} // namespace

TEST(TestModelRunnerShapesGenerator, KeepsNonShapeAxesAtTheBaseWithinTheCeilingWithoutRepeats)
{
    const mr::Model model = mr::parseModel(shapesModel(), "unit");
    for(const char* baseName : {"", "masked"})
    {
        SCOPED_TRACE(baseName);
        const mr::Case base = model.baseCase(baseName);
        const ShapesRun run = runShapes(model, base);
        ASSERT_GT(run.cases.size(), 24u);
        EXPECT_LT(run.cases.size(), 400u);
        std::set<std::uint64_t> seen;
        for(std::size_t p = 0; p < run.cases.size(); ++p)
        {
            const mr::Case& c = run.cases[p];
            EXPECT_EQ(mr::firstViolatedRule(model, c), -1) << mr::caseValues(model, c);
            for(const char* axis : {"layout", "mask", "mask_kind"})
            {
                const auto a = static_cast<std::size_t>(model.axisIndex(axis));
                EXPECT_EQ(c[a], base[a]) << axis;
            }
            EXPECT_LE(static_cast<std::uint64_t>(mr::caseCost(model, c)),
                      model.costLimits[tierAt(run, p)])
                << p;
            EXPECT_TRUE(seen.insert(mr::caseKeyOf(model, c)).second) << p;
        }
    }
    const mr::Model plain = mr::parseModel(modelText(), "unit");
    EXPECT_THROW(mr::makeGenerator(mr::SHAPES_AT_BASE, plain, plain.baseCase()),
                 std::invalid_argument);
}

TEST(TestModelRunnerShapesGenerator, EachValueComesFirstInTheTierWhoseCeilingAdmitsIt)
{
    const mr::Model model = mr::parseModel(shapesModel(), "unit");
    const ShapesRun run = runShapes(model, model.baseCase());
    EXPECT_EQ(tierAt(run, firstWith(model, run, "heads", "few")), 0u);
    EXPECT_EQ(tierAt(run, firstWith(model, run, "heads", "one")), 0u);
    EXPECT_EQ(tierAt(run, firstWith(model, run, "size_class", "large")), 1u);
    EXPECT_EQ(tierAt(run, firstWith(model, run, "size_class", "huge")), 2u);
    EXPECT_EQ(firstWith(model, run, "heads", "lots"), run.cases.size());
    ASSERT_GT(run.cases.size(), 28u);
    for(std::size_t p = 0; p < 28; ++p)
    {
        EXPECT_EQ(run.phases[p], "values") << p;
    }
    EXPECT_EQ(run.phases[28], "pairs");
    EXPECT_THAT(run.err,
                AllOf(HasSubstr("shape values: context dtype+dtype_out=bf16+bf16 cases 4\n"),
                      HasSubstr("shape values: context dtype+dtype_out=fp32+fp32 cases 5\n"),
                      HasSubstr("shape values: total 24 (quick 8: overflows by 16)\n"),
                      HasSubstr("shape pairs: quick covered "),
                      HasSubstr("shape pairs: full covered ")));
}

TEST(TestModelRunnerShapesGenerator, ContextPassesRunInOrderBeforeThePairStep)
{
    std::string keys = SHAPE_KEYS;
    replaceOnce(keys, "shape_contexts: [dtype_out]", "shape_contexts: [heads]");
    const mr::Model model = mr::parseModel(
        shapesModel(keys, "{quick: 100, standard: 200, comprehensive: 300, full: 400}"), "unit");
    const ShapesRun run = runShapes(model, model.baseCase());
    std::vector<std::string> contexts;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        if(run.phases[p] == "values" && run.tiers[p] == 0)
        {
            EXPECT_EQ(contexts.size(), p);
            contexts.push_back(valueAt(model, run.cases[p], "heads"));
        }
    }
    std::vector<std::string> expected(4, "many");
    expected.insert(expected.end(), 5, "one");
    expected.insert(expected.end(), 5, "few");
    EXPECT_EQ(contexts, expected);
    EXPECT_GT(run.cases.size(), contexts.size());
    EXPECT_THAT(run.err,
                AllOf(HasSubstr("shape values: context heads=many cases 4\n"
                                "shape values: context heads=one cases 5\n"
                                "shape values: context heads=few cases 5\n"
                                "shape values: total 14 (quick 100: fits)\n")));
    EXPECT_EQ(occurrences(run.err, "context heads=lots"), 0u);
}

TEST(TestModelRunnerShapesGenerator, TwoContextSettingsRunTheirPassesInOrderWithTheOtherAtTheBase)
{
    for(const bool headsFirst : {false, true})
    {
        SCOPED_TRACE(headsFirst ? "heads first" : "dtype_out first");
        std::string keys = SHAPE_KEYS;
        replaceOnce(keys,
                    "shape_contexts: [dtype_out]",
                    headsFirst ? "shape_contexts: [heads, dtype_out]"
                               : "shape_contexts: [dtype_out, heads]");
        replaceOnce(keys,
                    "limits: {quick: 32, standard: 64, comprehensive: 512, full: 2048}",
                    "limits: {quick: 4096, standard: 4096, comprehensive: 4096, full: 4096}");
        const mr::Model model = mr::parseModel(
            shapesModel(keys, "{quick: 100, standard: 200, comprehensive: 300, full: 400}"),
            "unit");
        const ShapesRun run = runShapes(model, model.baseCase());

        std::set<std::string> dtypes;
        std::set<std::string> heads;
        std::size_t lastDtypeCase = 0;
        std::size_t lastHeadsCase = 0;
        std::size_t firstDtypeCase = run.cases.size();
        std::size_t firstHeadsCase = run.cases.size();
        for(std::size_t p = 0; p < run.cases.size() && run.phases[p] == "values"; ++p)
        {
            const mr::Case& c = run.cases[p];
            EXPECT_EQ(run.tiers[p], 0u) << p;
            const std::string dtype
                = valueAt(model, c, "dtype") + "+" + valueAt(model, c, "dtype_out");
            const std::string head = valueAt(model, c, "heads");
            EXPECT_TRUE(dtype == "bf16+bf16" || head == "many") << p << " " << dtype << " " << head;
            if(dtype != "bf16+bf16")
            {
                dtypes.insert(dtype);
                firstDtypeCase = std::min(firstDtypeCase, p);
                lastDtypeCase = p;
            }
            if(head != "many")
            {
                heads.insert(head);
                firstHeadsCase = std::min(firstHeadsCase, p);
                lastHeadsCase = p;
            }
        }
        EXPECT_EQ(dtypes,
                  (std::set<std::string>{"bf16+fp32", "fp16+bf16", "fp32+bf16", "fp32+fp32"}));
        EXPECT_EQ(heads, (std::set<std::string>{"one", "few"}));
        if(headsFirst)
        {
            EXPECT_LT(lastHeadsCase, firstDtypeCase);
        }
        else
        {
            EXPECT_LT(lastDtypeCase, firstHeadsCase);
        }

        const std::size_t dtypeLine = run.err.find("shape values: context dtype+dtype_out=");
        const std::size_t headsLine = run.err.find("shape values: context heads=");
        ASSERT_NE(dtypeLine, std::string::npos);
        ASSERT_NE(headsLine, std::string::npos);
        EXPECT_EQ(headsFirst, headsLine < dtypeLine);
        EXPECT_EQ(occurrences(run.err, "shape values: context heads="), 3u);
        EXPECT_EQ(occurrences(run.err, "shape values: context dtype+dtype_out="), 5u);
    }
}

TEST(TestModelRunnerShapesGenerator, GroupContextTakesWholeValidCombinations)
{
    const mr::Model model = mr::parseModel(shapesModel(), "unit");
    const ShapesRun run = runShapes(model, model.baseCase());
    std::vector<std::string> quick;
    std::set<std::string> all;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        const std::string combination = valueAt(model, run.cases[p], "dtype") + "+"
                                        + valueAt(model, run.cases[p], "dtype_out");
        all.insert(combination);
        if(p < 8)
        {
            quick.push_back(combination);
        }
    }
    using Ids = std::vector<std::string>;
    EXPECT_EQ(quick,
              (Ids{"bf16+bf16",
                   "bf16+bf16",
                   "bf16+fp32",
                   "bf16+fp32",
                   "bf16+fp32",
                   "fp16+bf16",
                   "fp16+bf16",
                   "fp16+bf16"}));
    EXPECT_EQ(
        all,
        (std::set<std::string>{"bf16+bf16", "bf16+fp32", "fp16+bf16", "fp32+bf16", "fp32+fp32"}));
}

TEST(TestModelRunnerShapesGenerator, CoversEveryValidPairAndRepeatsWithAChildShapeAxis)
{
    std::string childKeys = SHAPE_KEYS;
    replaceOnce(childKeys,
                "shape_axes: [dtype, dtype_out, heads, size_class]",
                "shape_axes: [dtype, dtype_out, heads, size_class, mask, mask_kind]");
    for(const std::string& keys : {std::string(SHAPE_KEYS), childKeys})
    {
        SCOPED_TRACE(keys);
        const mr::Model model = mr::parseModel(shapesModel(keys), "unit");
        const mr::Case base = model.baseCase();
        const ShapesRun run = runShapes(model, base);
        const ShapesRun again = runShapes(model, base);
        ASSERT_EQ(run.cases, again.cases);
        EXPECT_EQ(run.err, again.err);

        const auto kind = static_cast<std::size_t>(model.axisIndex("mask_kind"));
        for(const mr::Case& c : run.cases)
        {
            EXPECT_EQ(c[kind] != mr::INACTIVE, valueAt(model, c, "mask") == "present");
            EXPECT_EQ(mr::firstViolatedRule(model, c), -1) << mr::caseValues(model, c);
        }
        const mr::Model view = mr::detail::shapesView(model, base);
        const mr::detail::CaseBuilder builder(view, base);
        std::vector<std::vector<std::vector<mr::detail::Assignment>>> values;
        for(std::size_t s = 0; s < view.settingAxes.size(); ++s)
        {
            const int axis = view.settingAxes[s][0];
            if(std::count(view.shapeAxes.begin(), view.shapeAxes.end(), axis) > 0)
            {
                values.push_back(mr::detail::settingValues(view, base, static_cast<int>(s)));
            }
        }
        const auto holdsAll
            = [](const mr::Case& c, const std::vector<mr::detail::Assignment>& assigns) {
                  return std::all_of(assigns.begin(), assigns.end(), [&](const auto& a) {
                      return c[static_cast<std::size_t>(a.first)] == a.second;
                  });
              };
        std::size_t validPairs = 0;
        for(std::size_t a = 0; a < values.size(); ++a)
        {
            for(std::size_t b = a + 1; b < values.size(); ++b)
            {
                for(const auto& x : values[a])
                {
                    for(const auto& y : values[b])
                    {
                        std::vector<mr::detail::Assignment> fixed = x;
                        fixed.insert(fixed.end(), y.begin(), y.end());
                        mr::Case probe;
                        if(!builder.buildWithRetries(fixed, mr::detail::BuildLimits{}, 4, probe))
                        {
                            continue;
                        }
                        ++validPairs;
                        EXPECT_TRUE(std::any_of(
                            run.cases.begin(),
                            run.cases.end(),
                            [&](const mr::Case& c) { return holdsAll(c, x) && holdsAll(c, y); }))
                            << a << " " << b;
                    }
                }
            }
        }
        EXPECT_GT(validPairs, 30u);
        if(keys == childKeys)
        {
            EXPECT_NE(firstWith(model, run, "mask_kind", "band"), run.cases.size());
        }
    }
}

TEST(TestModelRunnerShapesGenerator, ValueThatNeverFitsIsReportedAndWritten)
{
    std::string keys = SHAPE_KEYS;
    replaceOnce(keys,
                "limits: {quick: 32, standard: 64, comprehensive: 512, full: 2048}",
                "limits: {quick: 32, standard: 64, comprehensive: 64, full: 100}");
    const mr::Model model = mr::parseModel(shapesModel(keys), "unit");
    const ShapesRun run = runShapes(model, model.baseCase());
    EXPECT_EQ(firstWith(model, run, "size_class", "huge"), run.cases.size());
    EXPECT_NE(firstWith(model, run, "size_class", "large"), run.cases.size());
    EXPECT_EQ(run.neverFit, (std::vector<std::string>{"size_class huge 128 100"}));
    EXPECT_EQ(occurrences(run.err, "shape value never fits: "), 1u);
    EXPECT_THAT(run.err,
                HasSubstr("shape value never fits: size_class huge smallest cost 128 full "
                          "ceiling 100\n"));

    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_never_fit");
    const std::filesystem::path dir = scratch.path() / "report";
    ASSERT_TRUE(mr::detail::writeNeverFitReport(dir, {}));
    EXPECT_FALSE(std::filesystem::exists(dir / "shapes-never-fit.txt"));
    ASSERT_TRUE(mr::detail::writeNeverFitReport(dir, run.neverFit));
    EXPECT_EQ(readBytes(dir / "shapes-never-fit.txt"), "size_class huge 128 100\n");

    const std::filesystem::path runDir = scratch.path() / "run";
    const auto generator = mr::makeGenerator(mr::SHAPES_AT_BASE, model, model.baseCase());
    ::testing::internal::CaptureStderr();
    const ListedRun listed = listTier(*generator, model, 3, false, 0, runDir);
    ::testing::internal::GetCapturedStderr();
    EXPECT_EQ(listed.cases, run.cases);
    EXPECT_EQ(readBytes(runDir / "shapes-never-fit.txt"), "size_class huge 128 100\n");
}

TEST(TestModelRunnerShapesGenerator, LastNeverFitLineOfAValueMatchesTheFile)
{
    std::string keys = SHAPE_KEYS;
    replaceOnce(keys, "shape_contexts: [dtype_out]", "shape_contexts: [heads]");
    replaceOnce(keys,
                "limits: {quick: 32, standard: 64, comprehensive: 512, full: 2048}",
                "limits: {quick: 8, standard: 8, comprehensive: 8, full: 100}");
    const mr::Model model = mr::parseModel(shapesModel(keys), "unit");
    const ShapesRun run = runShapes(model, model.baseCase());
    EXPECT_EQ(run.neverFit,
              (std::vector<std::string>{"size_class huge 128 100", "size_class large 128 100"}));
    const std::string prefix = "shape value never fits: ";
    EXPECT_EQ(occurrences(run.err, prefix), 4u);
    std::map<std::string, std::string> last;
    std::istringstream lines(run.err);
    for(std::string line; std::getline(lines, line);)
    {
        if(line.rfind(prefix, 0) != 0)
        {
            continue;
        }
        std::istringstream words(line.substr(prefix.size()));
        std::string setting;
        std::string value;
        std::string skip;
        std::string cost;
        std::string limit;
        words >> setting >> value >> skip >> skip >> cost >> skip >> skip >> limit;
        last[setting + " " + value] = cost + " " + limit;
    }
    std::vector<std::string> fromErr;
    for(const auto& [name, rest] : last)
    {
        fromErr.push_back(name + " " + rest);
    }
    EXPECT_EQ(fromErr, run.neverFit);
}

TEST(TestModelRunnerShapesGenerator, NarrowRulesRemoveTheValuesTheyForbid)
{
    const mr::Model model = mr::parseModel(
        shapesModel(SHAPE_KEYS, "{quick: 8, standard: 12, comprehensive: 24, full: 400}"), "unit");
    const mr::Case base = model.baseCase();
    const mr::Model narrowed
        = mr::narrowModel(model,
                          {forbidRule(model, {{"size_class", "huge"}}),
                           forbidRule(model, {{"heads", "one"}, {"size_class", "large"}})},
                          base);
    const ShapesRun run = runShapes(narrowed, base);
    ASSERT_GT(run.cases.size(), 10u);
    EXPECT_EQ(firstWith(model, run, "size_class", "huge"), run.cases.size());
    EXPECT_NE(firstWith(model, run, "size_class", "large"), run.cases.size());
    for(const mr::Case& c : run.cases)
    {
        EXPECT_EQ(mr::firstViolatedRule(narrowed, c), -1) << mr::caseValues(model, c);
    }
}

TEST(TestModelRunnerShapesGenerator, TiersEndAtRunTimeAndEveryRunSharesThePrefix)
{
    const mr::Model model = mr::parseModel(
        shapesModel(SHAPE_KEYS, "{quick: 100, standard: 200, comprehensive: 300, full: 400}"),
        "unit");
    const mr::Case base = model.baseCase();
    const ShapesRun run = runShapes(model, base);
    ASSERT_EQ(run.tierEnds.size(), 3u);
    EXPECT_GT(run.tierEnds[0], 0u);
    EXPECT_LT(run.tierEnds[0], 100u);
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        EXPECT_LE(static_cast<std::uint64_t>(mr::caseCost(model, run.cases[p])),
                  model.costLimits[run.tiers[p]])
            << p;
    }
    EXPECT_EQ(tierAt(run, firstWith(model, run, "size_class", "large")), 1u);

    ::testing::internal::CaptureStderr();
    for(std::size_t t = 0; t < 4; ++t)
    {
        SCOPED_TRACE(t);
        const auto below = static_cast<std::size_t>(std::count_if(
            run.tiers.begin(), run.tiers.end(), [&](std::size_t u) { return u < t; }));
        const std::size_t upTo
            = below + static_cast<std::size_t>(std::count(run.tiers.begin(), run.tiers.end(), t));
        const auto generator = mr::makeGenerator(mr::SHAPES_AT_BASE, model, base);
        const ListedRun all = listTier(*generator, model, t, false, 0);
        const auto first = run.cases.begin();
        EXPECT_EQ(all.cases,
                  std::vector<mr::Case>(first, first + static_cast<std::ptrdiff_t>(upTo)));
        const auto counter = mr::makeGenerator(mr::SHAPES_AT_BASE, model, base);
        const std::uint64_t start = mr::tierStart(*counter, model.tierCounts, t);
        EXPECT_EQ(start, below);
        const auto again = mr::makeGenerator(mr::SHAPES_AT_BASE, model, base);
        const ListedRun increment = listTier(*again, model, t, true, start);
        EXPECT_EQ(increment.cases,
                  std::vector<mr::Case>(first + static_cast<std::ptrdiff_t>(t == 0 ? 0 : below),
                                        first + static_cast<std::ptrdiff_t>(upTo)));
        if(!increment.indices.empty())
        {
            EXPECT_EQ(increment.indices.front(), 0u);
        }
        if(t == 0)
        {
            const std::string at = std::to_string(run.tierEnds[0]);
            EXPECT_EQ(all.err,
                      "shortfall: generator unit ends tier quick at position " + at + " with " + at
                          + " of its 100 cases\n");
        }
    }
    ::testing::internal::GetCapturedStderr();
}

TEST(TestModelRunnerShapesGenerator, HigherTiersGrowValuesAndPairs)
{
    std::string keys = SHAPE_KEYS;
    replaceOnce(keys, "shape_contexts: [dtype_out]\n", "");
    const mr::Model model = mr::parseModel(
        shapesModel(keys, "{quick: 100, standard: 200, comprehensive: 300, full: 400}"), "unit");
    const ShapesRun run = runShapes(model, model.baseCase());
    const std::size_t large = firstWith(model, run, "size_class", "large");
    ASSERT_LT(large, run.cases.size());
    EXPECT_EQ(tierAt(run, large), 1u);
    EXPECT_EQ(valueAt(model, run.cases[large], "heads"), "one");

    std::size_t firstBig = run.cases.size();
    std::set<std::string> grownPairs;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        const mr::Case& c = run.cases[p];
        if(valueAt(model, c, "size_class") != "large" || valueAt(model, c, "heads") != "many")
        {
            continue;
        }
        firstBig = std::min(firstBig, p);
        EXPECT_EQ(run.tiers[p], 2u) << p;
        if(run.phases[p] == "pairs")
        {
            grownPairs.insert(valueAt(model, c, "dtype") + "+" + valueAt(model, c, "dtype_out"));
        }
    }
    ASSERT_LT(firstBig, run.cases.size());
    EXPECT_EQ(run.phases[firstBig], "values");
    EXPECT_EQ(grownPairs,
              (std::set<std::string>{"bf16+fp32", "fp16+bf16", "fp32+bf16", "fp32+fp32"}));
}

TEST(TestModelRunnerShapesGenerator, PairsThatACappedTierDidNotReachGrowInTheNextTier)
{
    std::string keys = SHAPE_KEYS;
    replaceOnce(keys, "shape_contexts: [dtype_out]\n", "");
    const mr::Model probe = mr::parseModel(
        shapesModel(keys, "{quick: 100, standard: 400, comprehensive: 400, full: 400}"), "unit");
    mr::Case base = probe.baseCase();
    base[static_cast<std::size_t>(probe.axisIndex("size_class"))]
        = valueOf(probe, "size_class", "large");
    const ShapesRun first = runShapes(probe, base);
    const auto quick = std::count(first.tiers.begin(), first.tiers.end(), std::size_t{0});
    const mr::Model model = mr::parseModel(
        shapesModel(keys,
                    "{quick: " + std::to_string(quick) + ", standard: " + std::to_string(quick + 1)
                        + ", comprehensive: 300, full: 400}"),
        "unit");
    const ShapesRun run = runShapes(model, base);
    EXPECT_EQ(std::count(run.tiers.begin(), run.tiers.end(), std::size_t{1}), 1);
    ASSERT_GE(run.tierEnds.size(), 1u);
    std::set<std::string> oneLarge;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        const mr::Case& c = run.cases[p];
        EXPECT_LE(static_cast<std::uint64_t>(mr::caseCost(model, c)),
                  model.costLimits[run.tiers[p]])
            << p;
        if(valueAt(model, c, "heads") == "one" && valueAt(model, c, "size_class") == "large")
        {
            oneLarge.insert(valueAt(model, c, "dtype") + "+" + valueAt(model, c, "dtype_out"));
        }
    }
    EXPECT_EQ(
        oneLarge,
        (std::set<std::string>{"bf16+bf16", "bf16+fp32", "fp16+bf16", "fp32+bf16", "fp32+fp32"}));
}

namespace
{

// The cases of a full-tier run of the shapes generator over positions [0, end), from position
// `start` on, with the generator's phase. `err` holds std::cerr and the runner's lines.
struct WalkRun
{
    std::map<std::uint64_t, mr::Case> cases;
    std::map<std::uint64_t, std::string> phases;
    std::string err;
};

WalkRun walkRun(const mr::Model& model,
                const mr::Case& base,
                std::uint64_t start,
                std::uint64_t end,
                std::uint64_t firstSelected,
                std::optional<std::uint64_t> seed = std::nullopt,
                std::uint64_t begin = 0)
{
    WalkRun run;
    std::ostringstream err;
    ::testing::internal::CaptureStderr();
    const auto generator = mr::makeGenerator(mr::SHAPES_AT_BASE, model, base, 3, seed);
    mr::Selection selection;
    selection.start = firstSelected;
    mr::forEachGenerated(
        *generator,
        "unit",
        model.tierCounts,
        3,
        mr::PositionRange{begin, end},
        {},
        err,
        [&](std::uint64_t j, const mr::Case& c) {
            if(j >= start)
            {
                run.cases[j] = c;
                run.phases[j] = generator->phase();
            }
            return true;
        },
        selection);
    run.err = ::testing::internal::GetCapturedStderr() + err.str();
    return run;
}

} // namespace

TEST(TestModelRunnerShapesGenerator, RangePastTheFullCountReachesTheWalkAtTheFullCount)
{
    const mr::Model model = mr::parseModel(shapesModel(), "unit");
    const mr::Case base = model.baseCase();
    const ShapesRun list = runShapes(model, base);
    const std::uint64_t full = model.tierCounts[3];
    ASSERT_LT(list.cases.size(), full);

    const WalkRun run = walkRun(model, base, 0, full + 20, 0);
    EXPECT_EQ(run.cases.size(), list.cases.size() + 20);
    for(std::size_t p = 0; p < list.cases.size(); ++p)
    {
        ASSERT_EQ(run.cases.count(p), 1u) << p;
        EXPECT_EQ(run.cases.at(p), list.cases[p]) << p;
        EXPECT_NE(run.phases.at(p), "walk") << p;
    }
    for(std::uint64_t k = 0; k < 20; ++k)
    {
        ASSERT_EQ(run.phases.count(full + k), 1u) << k;
        EXPECT_EQ(run.phases.at(full + k), "walk") << k;
    }
    const std::string end = std::to_string(list.cases.size());
    EXPECT_EQ(occurrences(run.err,
                          "shape walk: positions from 400 (robustness fuzzing, not production "
                          "coverage); the list ends before position "
                              + end + "\n"),
              1u);
    EXPECT_EQ(occurrences(run.err, "cases; the run needs"), 0u);

    const WalkRun tier = walkRun(model, base, 0, full, 0);
    EXPECT_EQ(tier.cases.size(), list.cases.size());
    EXPECT_EQ(occurrences(tier.err, "shape walk"), 0u);
    EXPECT_EQ(occurrences(tier.err, "cases; the run needs 400\n"), 1u);

    const auto fullStart = static_cast<std::uint64_t>(
        std::count_if(list.tiers.begin(), list.tiers.end(), [](std::size_t t) { return t < 3; }));
    ASSERT_GT(fullStart, 0u);
    const WalkRun increment = walkRun(model, base, 0, full + 20, 0, std::nullopt, fullStart);
    const std::uint64_t walkAt = full - fullStart;
    EXPECT_EQ(occurrences(increment.err,
                          "shape walk: positions from " + std::to_string(walkAt)
                              + " (robustness fuzzing, not production coverage); the list ends "
                                "before position "
                              + std::to_string(list.cases.size() - fullStart) + "\n"),
              1u);
    ASSERT_EQ(increment.phases.count(walkAt), 1u);
    EXPECT_EQ(increment.phases.at(walkAt), "walk");
    EXPECT_EQ(increment.cases.at(walkAt), run.cases.at(full));
}

TEST(TestModelRunnerShapesGenerator, EveryWalkCaseFitsTheFullCeilingAtTheBaseWithANewKey)
{
    std::string keys = SHAPE_KEYS;
    replaceOnce(keys, "comprehensive: 512, full: 2048", "comprehensive: 128, full: 256");
    const mr::Model model = mr::parseModel(shapesModel(keys), "unit");
    for(const char* baseName : {"", "masked"})
    {
        SCOPED_TRACE(baseName);
        const mr::Case base = model.baseCase(baseName);
        std::set<std::uint64_t> listed;
        for(const mr::Case& c : runShapes(model, base).cases)
        {
            listed.insert(mr::caseKeyOf(model, c));
        }
        const WalkRun run = walkRun(model, base, 400, 700, 0);
        ASSERT_EQ(run.cases.size(), 300u) << run.err;
        for(const auto& [p, c] : run.cases)
        {
            EXPECT_EQ(mr::firstViolatedRule(model, c), -1) << mr::caseValues(model, c);
            EXPECT_LE(mr::caseCost(model, c), 256) << p;
            for(const char* axis : {"layout", "mask", "mask_kind"})
            {
                const auto a = static_cast<std::size_t>(model.axisIndex(axis));
                EXPECT_EQ(c[a], base[a]) << axis;
            }
            EXPECT_EQ(listed.count(mr::caseKeyOf(model, c)), 0u) << p;
        }
    }
}

TEST(TestModelRunnerShapesGenerator, WalkCaseIsTheSameWhenTheRunSkipsTheEarlierOnes)
{
    const mr::Model model = mr::parseModel(shapesModel(), "unit");
    const mr::Case base = model.baseCase();
    const std::uint64_t full = model.tierCounts[3];
    const WalkRun all = walkRun(model, base, full, full + 10500, 0);
    ASSERT_EQ(all.cases.size(), 10500u);
    for(const std::uint64_t first : {full, full + 3, full + 10001, full + 10495})
    {
        SCOPED_TRACE(first);
        const WalkRun skipped = walkRun(model, base, first, first + 5, first);
        ASSERT_EQ(skipped.cases.size(), 5u);
        EXPECT_EQ(skipped.cases.begin()->first, first);
        for(const auto& [p, c] : skipped.cases)
        {
            EXPECT_EQ(c, all.cases.at(p)) << p;
        }
    }
}

TEST(TestModelRunnerShapesGenerator, TheSeedSelectsTheWalk)
{
    const mr::Model seven = mr::parseModel(shapesModel(), "unit");
    std::string text = shapesModel();
    replaceOnce(text, "{seed: 7,", "{seed: 8,");
    const mr::Model eight = mr::parseModel(text, "unit");
    const WalkRun first = walkRun(seven, seven.baseCase(), 400, 450, 0);
    const WalkRun again = walkRun(seven, seven.baseCase(), 400, 450, 0);
    const WalkRun other = walkRun(eight, eight.baseCase(), 400, 450, 0);
    ASSERT_EQ(first.cases.size(), 50u);
    EXPECT_EQ(first.cases, again.cases);
    EXPECT_NE(first.cases, other.cases);
}

TEST(TestModelRunnerShapesGenerator, WalkEndsWhenTheListHoldsEveryCase)
{
    const mr::Model model = mr::parseModel(
        shapesModel("shape_axes: [heads, size_class]\n"
                    "cost: {expression: \"S * H\", limits: {quick: 32, standard: 64, "
                    "comprehensive: 512, full: 2048}}\n"),
        "unit");
    const mr::Case base = model.baseCase();
    EXPECT_EQ(runShapes(model, base).cases.size(), 9u);
    const WalkRun run = walkRun(model, base, 400, 405, 0);
    EXPECT_TRUE(run.cases.empty());
    EXPECT_EQ(occurrences(run.err, "shape walk: no case at walk index 0 after 1000000 draws\n"),
              1u);
}

TEST(TestModelRunnerShapesGenerator, WalkLeavesOutAChildWhoseParentValueDoesNotActivateIt)
{
    std::string keys = SHAPE_KEYS;
    replaceOnce(keys,
                "shape_axes: [dtype, dtype_out, heads, size_class]",
                "shape_axes: [dtype, dtype_out, heads, size_class, mask, mask_kind]");
    const mr::Model model = mr::parseModel(shapesModel(keys), "unit");
    const mr::Case base = model.baseCase();
    const WalkRun run = walkRun(model, base, 400, 600, 0);
    ASSERT_EQ(run.cases.size(), 200u);
    const auto kind = static_cast<std::size_t>(model.axisIndex("mask_kind"));
    std::size_t absent = 0;
    for(const auto& [p, c] : run.cases)
    {
        const bool present = valueAt(model, c, "mask") == "present";
        EXPECT_EQ(c[kind] != mr::INACTIVE, present) << p;
        absent += present ? 0 : 1;
    }
    EXPECT_GT(absent, 0u);
    EXPECT_LT(absent, run.cases.size());
}

namespace
{

using SettingValue = std::vector<mr::detail::Assignment>;

// The values of each shape setting of the quick tier's shapes view, in the generator's order.
std::vector<std::vector<SettingValue>> shapeSettingValues(const mr::Model& model,
                                                          const mr::Case& base)
{
    const mr::Model view = mr::detail::shapesView(mr::modelForTier(model, 0), base);
    std::vector<std::vector<SettingValue>> out;
    for(std::size_t s = 0; s < view.settingAxes.size(); ++s)
    {
        if(std::count(view.shapeAxes.begin(), view.shapeAxes.end(), view.settingAxes[s][0]) > 0)
        {
            out.push_back(mr::detail::settingValues(view, base, static_cast<int>(s)));
        }
    }
    return out;
}

bool holdsValue(const mr::Case& c, const SettingValue& value)
{
    return std::all_of(value.begin(), value.end(), [&](const mr::detail::Assignment& a) {
        return c[static_cast<std::size_t>(a.first)] == a.second;
    });
}

// The index of the value of each setting that the case holds, or -1.
std::vector<int> heldValues(const std::vector<std::vector<SettingValue>>& values, const mr::Case& c)
{
    std::vector<int> out(values.size(), -1);
    for(std::size_t k = 0; k < values.size(); ++k)
    {
        for(std::size_t i = 0; i < values[k].size() && out[k] < 0; ++i)
        {
            out[k] = holdsValue(c, values[k][i]) ? static_cast<int>(i) : -1;
        }
    }
    return out;
}

// A pair of setting values as {setting a, setting b, value of a, value of b} with a < b. The
// order of the set is the order in which the generator takes pairs.
using SettingPair = std::array<int, 4>;

SettingPair settingPair(int a, int va, int b, int vb)
{
    return a < b ? SettingPair{a, b, va, vb} : SettingPair{b, a, vb, va};
}

std::set<SettingPair> pairsOf(const std::vector<int>& held)
{
    std::set<SettingPair> out;
    for(std::size_t a = 0; a < held.size(); ++a)
    {
        for(std::size_t b = a + 1; b < held.size(); ++b)
        {
            if(held[a] >= 0 && held[b] >= 0)
            {
                out.insert(settingPair(static_cast<int>(a), held[a], static_cast<int>(b), held[b]));
            }
        }
    }
    return out;
}

// The pairs of setting values that a case of the quick tier's shapes view can hold.
std::set<SettingPair> validPairs(const mr::Model& model,
                                 const mr::Case& base,
                                 const std::vector<std::vector<SettingValue>>& values)
{
    const mr::Model view = mr::detail::shapesView(mr::modelForTier(model, 0), base);
    const mr::detail::CaseBuilder builder(view, base);
    std::set<SettingPair> out;
    for(std::size_t a = 0; a < values.size(); ++a)
    {
        for(std::size_t b = a + 1; b < values.size(); ++b)
        {
            for(std::size_t x = 0; x < values[a].size(); ++x)
            {
                for(std::size_t y = 0; y < values[b].size(); ++y)
                {
                    SettingValue fixed = values[a][x];
                    fixed.insert(fixed.end(), values[b][y].begin(), values[b][y].end());
                    mr::Case probe;
                    if(builder.buildWithRetries(fixed, mr::detail::BuildLimits{}, 4, probe))
                    {
                        out.insert(settingPair(static_cast<int>(a),
                                               static_cast<int>(x),
                                               static_cast<int>(b),
                                               static_cast<int>(y)));
                    }
                }
            }
        }
    }
    return out;
}

// The unit shapes model with the mask axes as shape axes and ceilings that every case fits.
std::string wideShapesModel()
{
    return shapesModel("shape_axes: [dtype, dtype_out, heads, size_class, mask, mask_kind]\n"
                       "shape_contexts: [dtype_out]\n"
                       "cost: {expression: \"S * H\", limits: {quick: 1000000, standard: 2000000, "
                       "comprehensive: 3000000, full: 4000000}}\n");
}

std::vector<mr::Case> casesOfPhase(const ShapesRun& run, const std::string& phase)
{
    std::vector<mr::Case> out;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        if(run.phases[p] == phase)
        {
            out.push_back(run.cases[p]);
        }
    }
    return out;
}

} // namespace

TEST(TestModelRunnerShapesGenerator, TwoSeedsGiveDifferentPairCasesThatCoverEveryValidPair)
{
    const mr::Model model = mr::parseModel(wideShapesModel(), "unit");
    const mr::Case base = model.baseCase();
    const auto values = shapeSettingValues(model, base);
    const std::set<SettingPair> valid = validPairs(model, base, values);
    EXPECT_GT(valid.size(), 30u);
    std::map<std::uint64_t, std::vector<mr::Case>> pairCases;
    for(const std::uint64_t seed : {7U, 8U})
    {
        SCOPED_TRACE(seed);
        const ShapesRun run = runShapes(model, base, seed);
        std::set<SettingPair> covered;
        for(const mr::Case& c : run.cases)
        {
            const std::set<SettingPair> pairs = pairsOf(heldValues(values, c));
            covered.insert(pairs.begin(), pairs.end());
        }
        for(const SettingPair& pair : valid)
        {
            EXPECT_EQ(covered.count(pair), 1u) << pair[0] << " " << pair[1];
        }
        pairCases[seed] = casesOfPhase(run, "pairs");
        EXPECT_FALSE(pairCases[seed].empty());
    }
    EXPECT_NE(pairCases[7], pairCases[8]);
}

TEST(TestModelRunnerShapesGenerator, ValueStepIsTheSameForEverySeed)
{
    const mr::Model model = mr::parseModel(shapesModel(), "unit");
    const mr::Case base = model.baseCase();
    const auto valueStep = [&](std::uint64_t seed) {
        const ShapesRun run = runShapes(model, base, seed);
        const auto end = std::find(run.phases.begin(), run.phases.end(), "pairs");
        EXPECT_NE(end, run.phases.end());
        return std::vector<mr::Case>(run.cases.begin(),
                                     run.cases.begin() + (end - run.phases.begin()));
    };
    const std::vector<mr::Case> first = valueStep(0);
    EXPECT_GT(first.size(), 5u);
    for(const std::uint64_t seed : {7U, 8U, 12345U})
    {
        EXPECT_EQ(valueStep(seed), first) << seed;
    }
}

TEST(TestModelRunnerShapesGenerator, EachPairStepChoiceCoversTheMostOpenPairs)
{
    const mr::Model model = mr::parseModel(
        shapesModel("shape_axes: [dtype, dtype_out, heads, size_class]\n"
                    "cost: {expression: \"S * H\", limits: {quick: 1000000, standard: 2000000, "
                    "comprehensive: 3000000, full: 4000000}}\n"),
        "unit");
    const mr::Case base = model.baseCase();
    const auto values = shapeSettingValues(model, base);
    ASSERT_EQ(values.size(), 3u);
    const std::set<SettingPair> valid = validPairs(model, base, values);
    for(const std::uint64_t seed : {7U, 8U})
    {
        SCOPED_TRACE(seed);
        const ShapesRun run = runShapes(model, base, seed);
        std::set<SettingPair> covered;
        std::size_t checked = 0;
        for(std::size_t p = 0; p < run.cases.size(); ++p)
        {
            const mr::Case& c = run.cases[p];
            const std::vector<int> held = heldValues(values, c);
            if(run.phases[p] == "pairs")
            {
                // The pair step takes the first valid pair that no earlier case covers. With three
                // settings, it extends the one setting outside that pair.
                const auto first = std::find_if(valid.begin(), valid.end(), [&](const auto& q) {
                    return covered.count(q) == 0;
                });
                ASSERT_NE(first, valid.end()) << p;
                const SettingPair pair = *first;
                ASSERT_EQ(held[static_cast<std::size_t>(pair[0])], pair[2]) << p;
                ASSERT_EQ(held[static_cast<std::size_t>(pair[1])], pair[3]) << p;
                const int k = 3 - pair[0] - pair[1];
                const auto open = [&](int w) {
                    int n = 0;
                    for(int b = 0; b < 3; ++b)
                    {
                        const SettingPair q
                            = settingPair(k, w, b, held[static_cast<std::size_t>(b)]);
                        n += b != k && valid.count(q) == 1 && covered.count(q) == 0 ? 1 : 0;
                    }
                    return n;
                };
                const int taken = open(held[static_cast<std::size_t>(k)]);
                for(std::size_t w = 0; w < values[static_cast<std::size_t>(k)].size(); ++w)
                {
                    mr::Case other = c;
                    for(const auto& [axis, v] : values[static_cast<std::size_t>(k)][w])
                    {
                        other[static_cast<std::size_t>(axis)] = v;
                    }
                    if(mr::firstViolatedRule(model, other) == -1)
                    {
                        EXPECT_GE(taken, open(static_cast<int>(w))) << p << " value " << w;
                    }
                }
                ++checked;
            }
            const std::set<SettingPair> pairs = pairsOf(held);
            covered.insert(pairs.begin(), pairs.end());
        }
        EXPECT_GT(checked, 5u);
    }
}

TEST(TestModelRunnerShapesGenerator, ShrinkChangesTwoSettingsTogetherWhenARuleBlocksEachAlone)
{
    // The cheapest layout forbids one head. From there, each change of one setting costs more.
    std::string text
        = shapesModel("shape_axes: [dtype, dtype_out, heads, size_class, layout]\n"
                      "shape_contexts: [dtype_out]\n"
                      "cost: {expression: \"S * H * W\", limits: {quick: 200, standard: 400, "
                      "comprehensive: 800, full: 4000}}\n",
                      "{quick: 100, standard: 200, comprehensive: 300, full: 400}");
    replaceOnce(text,
                "  S: S_many\n",
                "  S: S_many\n  W: {by: layout, values: {bhsd: \"8\", bshd: \"2\", sbhd: \"8\", "
                "bsdh: \"3\"}}\n");
    replaceOnce(
        text, "rules:\n", "rules:\n  - id: R-BSHD-HEADS\n    forbid: {layout: bshd, heads: one}\n");
    const mr::Model model = mr::parseModel(text, "unit");
    const ShapesRun run = runShapes(model, model.baseCase());
    const auto sizeClass = static_cast<std::size_t>(model.axisIndex("size_class"));
    const int large = valueOf(model, "size_class", "large");
    std::size_t p = 0;
    while(p < run.cases.size() && (run.phases[p] != "values" || run.cases[p][sizeClass] != large))
    {
        ++p;
    }
    ASSERT_LT(p, run.cases.size());
    EXPECT_EQ(run.tiers[p], 0u);
    EXPECT_EQ(mr::caseCost(model, run.cases[p]), 64 * 1 * 3);
}

TEST(TestModelRunnerShapesGenerator, AnExplicitSeedReplacesTheModelSeed)
{
    const mr::Model wideSeven = mr::parseModel(wideShapesModel(), "unit");
    std::string wideText = wideShapesModel();
    replaceOnce(wideText, "{seed: 7,", "{seed: 8,");
    const mr::Model wideEight = mr::parseModel(wideText, "unit");
    const mr::Case wideBase = wideSeven.baseCase();
    const ShapesRun given = runShapes(wideSeven, wideBase, 8U);
    EXPECT_EQ(given.cases, runShapes(wideEight, wideBase).cases);
    EXPECT_NE(given.cases, runShapes(wideSeven, wideBase).cases);
    EXPECT_EQ(runShapes(wideSeven, wideBase, 7U).cases, runShapes(wideSeven, wideBase).cases);

    const mr::Model seven = mr::parseModel(shapesModel(), "unit");
    std::string text = shapesModel();
    replaceOnce(text, "{seed: 7,", "{seed: 8,");
    const mr::Model eight = mr::parseModel(text, "unit");
    const mr::Case base = seven.baseCase();
    const WalkRun walk = walkRun(seven, base, 400, 430, 0, 8U);
    ASSERT_EQ(walk.cases.size(), 30u);
    EXPECT_EQ(walk.cases, walkRun(eight, base, 400, 430, 0).cases);
    EXPECT_NE(walk.cases, walkRun(seven, base, 400, 430, 0).cases);
}

namespace
{

const char* const GROUP_KEYS = R"MODEL(shape_axes: [dtype, dtype_out, heads, size_class, layout]
shape_contexts: [dtype_out]
shape_groups:
  file: groups.yaml
  pair_with: {dtype: [bf16, fp32], size_class: [small, large]}
cost: {expression: "S * H", limits: {quick: 32, standard: 64, comprehensive: 512, full: 2048}}
)MODEL";

const char* const GROUPS = R"(# unit groups
- {id: g-many, values: {heads: many, layout: bshd}}
- {id: g-few, values: {heads: few, layout: bhsd}}
- {id: g-one, values: {heads: one, layout: bsdh}}
)";

mr::Model groupsModel(const std::string& text, const std::string& groups = GROUPS)
{
    return mr::parseModel(text, "unit", [groups](const std::string& name) {
        return name == "groups.yaml" ? std::optional<std::string>(groups) : std::nullopt;
    });
}

std::string groupsModelText(const std::string& keys = GROUP_KEYS)
{
    std::string text
        = shapesModel(keys, "{quick: 100, standard: 200, comprehensive: 300, full: 400}");
    replaceOnce(
        text, "rules:\n", "rules:\n  - id: R-FEW-FP32\n    forbid: {heads: few, dtype: fp32}\n");
    return text;
}

// The id of the group whose values the case holds, or "".
std::string groupOf(const mr::Model& model, const mr::Case& c)
{
    for(const mr::ShapeGroup& group : model.shapeGroups)
    {
        if(std::all_of(group.values.begin(), group.values.end(), [&](const auto& a) {
               return c[static_cast<std::size_t>(a.first)] == a.second;
           }))
        {
            return group.id;
        }
    }
    return "";
}

} // namespace

TEST(TestModelRunnerShapes, ShapeGroupsLoadAndRejectBadOnes)
{
    const mr::Model model = groupsModel(groupsModelText());
    EXPECT_EQ(model.shapeGroupsFile, "groups.yaml");
    ASSERT_EQ(model.shapeGroups.size(), 3u);
    EXPECT_EQ(model.shapeGroups[2].id, "g-one");
    EXPECT_EQ(model.shapeGroups[2].values,
              (std::vector<std::pair<int, int>>{
                  {model.axisIndex("heads"), valueOf(model, "heads", "one")},
                  {model.axisIndex("layout"), valueOf(model, "layout", "bsdh")}}));
    ASSERT_EQ(model.shapeGroupPairs.size(), 2u);
    EXPECT_EQ(model.shapeGroupPairs[1].first, model.axisIndex("size_class"));
    EXPECT_EQ(model.shapeGroupPairs[1].second,
              (std::vector<int>{valueOf(model, "size_class", "small"),
                                valueOf(model, "size_class", "large")}));

    const auto withGroups = [](const std::string& groups) {
        return errorOf([&] { groupsModel(groupsModelText(), groups); });
    };
    const auto withPairs = [](const std::string& pairs) {
        std::string keys = GROUP_KEYS;
        replaceOnce(keys, "{dtype: [bf16, fp32], size_class: [small, large]}", pairs);
        return errorOf([&] { groupsModel(groupsModelText(keys)); });
    };
    EXPECT_THAT(errorOf(groupsModelText()), HasSubstr("the file groups.yaml is missing"));
    EXPECT_THAT(withGroups("- {id: g, values: {nope: one}}\n"), HasSubstr("unknown axis 'nope'"));
    EXPECT_THAT(withGroups("- {id: g, values: {heads: nope}}\n"),
                HasSubstr("axis heads has no value 'nope'"));
    EXPECT_THAT(withGroups("- {id: g, values: {mask: present}}\n"),
                HasSubstr("group g: axis mask is not in shape_axes"));
    EXPECT_THAT(withGroups("- {id: g, values: {heads: one, size_class: small}}\n"),
                HasSubstr("group g: axis size_class is also in shape_groups.pair_with"));
    EXPECT_THAT(withGroups("- {id: a, values: {heads: one, layout: bshd}}\n"
                           "- {id: b, values: {layout: bshd, heads: one}}\n"),
                HasSubstr("group b: another group has the same values"));
    EXPECT_THAT(withPairs("{mask: [absent]}"), HasSubstr("axis mask is not in shape_axes"));
    EXPECT_THAT(withPairs("{dtype: [bf16, nope]}"), HasSubstr("axis dtype has no value 'nope'"));
    EXPECT_THAT(withGroups("- {id: g, values: {heads: one, layout: sbhd}}\n"),
                HasSubstr("group g has no valid case"));
}

TEST(TestModelRunnerShapes, ShapeAxisValueWithoutAVariableEntryIsRejected)
{
    std::string text = shapeModelText();
    replaceOnce(text, "few: \"2\", ", "");
    EXPECT_THAT(errorOf(text),
                HasSubstr("variables.H: shape axis heads value few has no entry and the variable "
                          "has no default"));
    replaceOnce(text, "lots: \"16\"}", "lots: \"16\"}, default: \"2\"");
    EXPECT_EQ(errorOf(text), "no error");
}

TEST(TestModelRunnerTiers, FingerprintCoversTheShapeGroupFile)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_group_print");
    const std::filesystem::path dir = scratch.path();
    const std::string text = groupsModelText();
    auto write = [&](const std::string& name, const std::string& bytes) {
        std::ofstream out(dir / name, std::ios::binary | std::ios::trunc);
        out << bytes;
    };
    write("model.yaml", text);
    write("groups.yaml", GROUPS);
    const mr::Model model = mr::loadModel(dir);
    write("fingerprint.txt",
          mr::toHex16(mr::modelFingerprint(mr::fingerprintBytes(model, dir))) + "\n");
    EXPECT_NE(mr::fingerprintBytes(model, dir).find(GROUPS), std::string::npos);
    EXPECT_NO_THROW(mr::checkFingerprint(model, dir));

    write("groups.yaml", std::string(GROUPS) + "# edited\n");
    EXPECT_THROW(mr::checkFingerprint(mr::loadModel(dir), dir), std::runtime_error);
}

TEST(TestModelRunnerShapesGenerator, GroupStepGivesEachGroupWithItsPairValuesAfterTheValueStep)
{
    const mr::Model model = groupsModel(groupsModelText());
    const mr::Case base = model.baseCase();
    const ShapesRun run = runShapes(model, base);
    EXPECT_EQ(runShapes(model, base).cases, run.cases);
    std::map<std::string, std::set<std::string>> items;
    const auto rank = [](const std::string& phase) {
        return phase == "values" ? 0 : (phase == "groups" ? 1 : 2);
    };
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        const mr::Case& c = run.cases[p];
        EXPECT_EQ(mr::firstViolatedRule(model, c), -1) << mr::caseValues(model, c);
        EXPECT_LE(static_cast<std::uint64_t>(mr::caseCost(model, c)),
                  model.costLimits[tierAt(run, p)])
            << p;
        if(p > 0 && run.tiers[p] == run.tiers[p - 1])
        {
            EXPECT_GE(rank(run.phases[p]), rank(run.phases[p - 1])) << p;
        }
        const std::string group = groupOf(model, c);
        if(run.phases[p] == "groups")
        {
            EXPECT_NE(group, "") << mr::caseValues(model, c);
        }
        items[group].insert("dtype=" + valueAt(model, c, "dtype"));
        items[group].insert("size_class=" + valueAt(model, c, "size_class"));
    }
    for(const char* group : {"g-many", "g-few", "g-one"})
    {
        for(const char* item : {"dtype=bf16", "size_class=small", "size_class=large"})
        {
            EXPECT_EQ(items[group].count(item), 1u) << group << " " << item;
        }
    }
    EXPECT_EQ(items["g-many"].count("dtype=fp32"), 1u);
    EXPECT_EQ(items["g-one"].count("dtype=fp32"), 1u);
    EXPECT_EQ(items["g-few"].count("dtype=fp32"), 0u);
    const auto groupCases = std::count(run.phases.begin(), run.phases.end(), "groups");
    EXPECT_GT(groupCases, 0);
    EXPECT_LE(groupCases, 6);
    EXPECT_THAT(run.err,
                HasSubstr("shape groups: 3 groups, items covered 11 of 11 (0 over the ceiling)\n"));
}

TEST(TestModelRunnerShapesGenerator, AllModeIsTheDefaultAndRealGivesOnlyGroupCases)
{
    const mr::Model model = groupsModel(groupsModelText());
    const mr::Case base = model.baseCase();
    const ShapesRun all = runShapes(model, base);
    EXPECT_EQ(runShapes(model, base, std::nullopt, mr::ShapesMode::All).cases, all.cases);
    EXPECT_EQ(runShapes(model, base, std::nullopt, mr::ShapesMode::All).phases, all.phases);

    const ShapesRun real = runShapes(model, base, std::nullopt, mr::ShapesMode::Real);
    ASSERT_FALSE(real.cases.empty());
    const std::set<mr::Case> inAll(all.cases.begin(), all.cases.end());
    for(std::size_t p = 0; p < real.cases.size(); ++p)
    {
        EXPECT_EQ(real.phases[p], "groups") << p;
        EXPECT_NE(groupOf(model, real.cases[p]), "") << mr::caseValues(model, real.cases[p]);
        EXPECT_EQ(inAll.count(real.cases[p]), 1u) << mr::caseValues(model, real.cases[p]);
    }

    const ShapesRun synthetic = runShapes(model, base, std::nullopt, mr::ShapesMode::Synthetic);
    ASSERT_FALSE(synthetic.cases.empty());
    for(std::size_t p = 0; p < synthetic.cases.size(); ++p)
    {
        EXPECT_NE(synthetic.phases[p], "groups") << p;
    }
}

namespace
{

std::string groupsWithMinTier(const std::string& group, const std::string& minTier)
{
    std::string groups = GROUPS;
    const std::string entry = "- {id: " + group + ",";
    const std::size_t at = groups.find(entry);
    EXPECT_NE(at, std::string::npos);
    const std::size_t end = groups.find("}}\n", at);
    groups.replace(end, 3, "}, min_tier: " + minTier + "}\n");
    return groups;
}

std::vector<std::size_t> tiersOfGroup(const mr::Model& model, const ShapesRun& run, const char* id)
{
    std::vector<std::size_t> tiers;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        if(groupOf(model, run.cases[p]) == id)
        {
            tiers.push_back(run.tiers[p]);
        }
    }
    return tiers;
}

} // namespace

TEST(TestModelRunnerShapesGenerator, MinTierKeepsAGroupOutOfTheLowerTiers)
{
    const mr::Model plain = groupsModel(groupsModelText());
    const mr::Case base = plain.baseCase();
    const ShapesRun before = runShapes(plain, base, std::nullopt, mr::ShapesMode::Real);
    const std::vector<std::size_t> plainTiers = tiersOfGroup(plain, before, "g-many");
    ASSERT_FALSE(plainTiers.empty());
    ASSERT_EQ(plainTiers.front(), 0u);

    const mr::Model gated = groupsModel(groupsModelText(), groupsWithMinTier("g-many", "standard"));
    ASSERT_EQ(gated.shapeGroups[0].minTier, 1u);
    EXPECT_EQ(gated.shapeGroups[1].minTier, 0u);
    const ShapesRun after = runShapes(gated, base, std::nullopt, mr::ShapesMode::Real);
    const std::vector<std::size_t> gatedTiers = tiersOfGroup(gated, after, "g-many");
    ASSERT_FALSE(gatedTiers.empty());
    EXPECT_GE(gatedTiers.front(), 1u);
    EXPECT_FALSE(tiersOfGroup(gated, after, "g-few").empty());
    EXPECT_EQ(after.cases.size(), before.cases.size());

    const mr::Model last = groupsModel(groupsModelText(), groupsWithMinTier("g-many", "full"));
    const ShapesRun full = runShapes(last, base, std::nullopt, mr::ShapesMode::Real);
    for(const std::size_t t : tiersOfGroup(last, full, "g-many"))
    {
        EXPECT_EQ(t, 3u);
    }
}

TEST(TestModelRunnerShapesGenerator, GroupsWithoutMinTierListWhatTheyDidBefore)
{
    const mr::Model plain = groupsModel(groupsModelText());
    const mr::Case base = plain.baseCase();
    const mr::Model quick
        = groupsModel(groupsModelText(),
                      "- {id: g-many, values: {heads: many, layout: bshd}, min_tier: quick}\n"
                      "- {id: g-few, values: {heads: few, layout: bhsd}, min_tier: quick}\n"
                      "- {id: g-one, values: {heads: one, layout: bsdh}, min_tier: quick}\n");
    for(const mr::ShapesMode mode :
        {mr::ShapesMode::All, mr::ShapesMode::Real, mr::ShapesMode::Synthetic})
    {
        const ShapesRun expected = runShapes(plain, base, std::nullopt, mode);
        const ShapesRun actual = runShapes(quick, base, std::nullopt, mode);
        EXPECT_EQ(actual.cases, expected.cases);
        EXPECT_EQ(actual.tiers, expected.tiers);
        EXPECT_EQ(actual.phases, expected.phases);
    }
}

TEST(TestModelRunnerShapes, UnknownMinTierIsRejected)
{
    const auto withTier = [](const std::string& tier) {
        return errorOf([&] {
            groupsModel(groupsModelText(),
                        "- {id: g, values: {heads: one, layout: bsdh}, min_tier: " + tier + "}\n");
        });
    };
    EXPECT_THAT(
        withTier("nightly"),
        HasSubstr("group g: min_tier nightly is not quick, standard, comprehensive or full"));
    EXPECT_EQ(withTier("comprehensive"), "no error");
}

TEST(TestModelRunnerShapesGenerator, RealListDoesNotDependOnTheSeed)
{
    const mr::Model model = groupsModel(groupsModelText());
    const mr::Case base = model.baseCase();
    const ShapesRun first = runShapes(model, base, 1U, mr::ShapesMode::Real);
    ASSERT_FALSE(first.cases.empty());
    for(const std::uint64_t seed : {2U, 99U, 123456789U})
    {
        const ShapesRun other = runShapes(model, base, seed, mr::ShapesMode::Real);
        EXPECT_EQ(other.cases, first.cases) << seed;
        EXPECT_EQ(other.tiers, first.tiers) << seed;
    }
}

TEST(TestModelRunnerShapesGenerator, RealModeGivesTheOtherGeneratorsNoCase)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const mr::Case base = model.baseCase();
    for(const char* name : {mr::SETTINGS_STEPWISE_NEAR_BASE, "random"})
    {
        auto real = mr::makeGenerator(name, model, base, 3, std::nullopt, mr::ShapesMode::Real);
        mr::Case c;
        EXPECT_FALSE(real->next(c)) << name;
        auto synthetic
            = mr::makeGenerator(name, model, base, 3, std::nullopt, mr::ShapesMode::Synthetic);
        auto plain = mr::makeGenerator(name, model, base);
        mr::Case d;
        for(int i = 0; i < 20; ++i)
        {
            ASSERT_TRUE(synthetic->next(c)) << name;
            ASSERT_TRUE(plain->next(d)) << name;
            EXPECT_EQ(c, d) << name << " " << i;
        }
    }
    EXPECT_THROW(mr::makeGenerator("nope", model, base, 3, std::nullopt, mr::ShapesMode::Real),
                 std::invalid_argument);
}

TEST(TestModelRunnerShapesGenerator, PlanIsNoLongerAGeneratorName)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const mr::Case base = model.baseCase();
    EXPECT_THROW(mr::makeGenerator("plan", model, base), std::invalid_argument);
    EXPECT_THROW(mr::makeGenerator("plan", model, base, 3, std::nullopt, mr::ShapesMode::Real),
                 std::invalid_argument);
}

TEST(TestModelRunnerShapesGenerator, ShrinkKeepsTheGroupAndItsPairValues)
{
    const mr::Model model = groupsModel(groupsModelText());
    const ShapesRun run = runShapes(model, model.baseCase());
    std::size_t manyLarge = 0;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        const mr::Case& c = run.cases[p];
        if(run.phases[p] == "groups")
        {
            EXPECT_NE(groupOf(model, c), "") << mr::caseValues(model, c);
        }
        if(run.phases[p] == "groups" && groupOf(model, c) == "g-many"
           && valueAt(model, c, "size_class") == "large")
        {
            ++manyLarge;
            EXPECT_EQ(valueAt(model, c, "dtype"), "fp32");
            EXPECT_EQ(mr::caseCost(model, c), 64 * 4);
        }
    }
    EXPECT_EQ(manyLarge, 1u);
}

TEST(TestModelRunnerShapesGenerator, GroupCaseWithOnePairValueKeepsAListedSizeClass)
{
    std::string fp32Small = groupsModelText();
    replaceOnce(fp32Small,
                "rules:\n",
                "rules:\n  - id: R-MANY-FP32-LARGE\n"
                "    forbid: {heads: many, dtype: fp32, size_class: large}\n");
    const mr::Model small = groupsModel(fp32Small);
    const ShapesRun smallRun = runShapes(small, small.baseCase());
    EXPECT_TRUE(std::any_of(smallRun.cases.begin(), smallRun.cases.end(), [&](const mr::Case& c) {
        return groupOf(small, c) == "g-many" && valueAt(small, c, "dtype") == "fp32"
               && valueAt(small, c, "size_class") == "small";
    }));
    EXPECT_THAT(smallRun.err,
                HasSubstr("shape groups: 3 groups, items covered 11 of 11 (0 over the ceiling)\n"));

    std::string fp32Huge = groupsModelText();
    replaceOnce(fp32Huge,
                "rules:\n",
                "rules:\n  - id: R-MANY-FP32-LISTED\n"
                "    forbid: {heads: many, dtype: fp32, size_class: [small, large]}\n");
    const mr::Model huge = groupsModel(fp32Huge);
    const ShapesRun hugeRun = runShapes(huge, huge.baseCase());
    for(std::size_t p = 0; p < hugeRun.cases.size(); ++p)
    {
        if(hugeRun.phases[p] == "groups")
        {
            EXPECT_NE(valueAt(huge, hugeRun.cases[p], "size_class"), "huge")
                << mr::caseValues(huge, hugeRun.cases[p]);
        }
    }
    EXPECT_THAT(hugeRun.err,
                HasSubstr("shape groups: 3 groups, items covered 10 of 11 (0 over the ceiling)\n"));
}

TEST(TestModelRunnerShapesGenerator, NarrowLimitKeepsEveryShapesCaseUnderIt)
{
    const mr::Model model = mr::parseModel(shapesModel(), "unit");
    const mr::Case base = model.baseCase();
    mr::NumericLimit limit;
    limit.id = "E-COST";
    limit.expr = mr::ShapeExpr::parse("S * H");
    limit.max = 32;
    const ShapesRun plain = runShapes(model, base);
    EXPECT_TRUE(std::any_of(plain.cases.begin(), plain.cases.end(), [&](const mr::Case& c) {
        return !mr::limitsHold({limit}, model, c);
    }));
    const mr::Model narrowed = mr::narrowModel(model, {}, base, {limit});
    const ShapesRun run = runShapes(narrowed, base);
    ASSERT_FALSE(run.cases.empty());
    for(const mr::Case& c : run.cases)
    {
        EXPECT_LE(mr::caseCost(model, c), 32) << mr::caseValues(model, c);
    }
}

TEST(TestModelRunnerShapesGenerator, InstalledSdpaBwdCostIsScoresTimesSummedHeadSizes)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    EXPECT_EQ(model.costLimits,
              (std::array<std::uint64_t, 4>{
                  1140711424ULL, 8585740800ULL, 41399264920ULL, 549755813888ULL}));
    mr::Case c = model.baseCase();
    const auto set = [&](const char* axis, const char* value) {
        const int v = valueOf(model, axis, value);
        ASSERT_GE(v, 0) << axis << "=" << value;
        c[static_cast<std::size_t>(model.axisIndex(axis))] = v;
    };
    set("batch_size", "b3");
    set("q_heads", "h7");
    set("seq_q", "many");
    set("seq_kv", "many");
    set("seq_q_vs_seq_kv", "shorter");
    set("size_class", "s1024");
    set("head_dim_qk", "d192");
    set("head_dim_v", "d64");
    EXPECT_EQ(mr::caseCost(model, c), std::int64_t{3} * 7 * 512 * 1024 * (192 + 64));
}

TEST(TestModelRunnerShapesGenerator, InstalledSdpaBwdQuickCasesFitTheQuickCostLimit)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const ShapesRun run = runShapes(model, model.baseCase());
    std::size_t quick = 0;
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        if(run.tiers[p] == 0)
        {
            ++quick;
            EXPECT_LE(static_cast<std::uint64_t>(mr::caseCost(model, run.cases[p])),
                      model.costLimits[0])
                << mr::caseValues(model, run.cases[p]);
        }
    }
    EXPECT_GT(quick, 0u);
}

TEST(TestModelRunnerShapesGenerator, SdpaBwdShapesListsKeepFillRangeAtBase)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    const auto fillRange = static_cast<std::size_t>(model.axisIndex("fill_range"));
    const int unit = valueOf(model, "fill_range", "unit");
    ASSERT_GE(unit, 0);
    auto generator = mr::makeGenerator(mr::SHAPES_AT_BASE, model, model.baseCase());
    mr::Case c;
    for(std::uint64_t i = 0; i < model.tierCounts[1]; ++i)
    {
        ASSERT_TRUE(generator->next(c));
        EXPECT_EQ(c[fillRange], unit) << mr::caseValues(model, c);
    }
}

TEST(TestModelRunnerShapesGenerator, NarrowRuleThatKillsAGroupValueSkipsTheGroup)
{
    const mr::Model model = groupsModel(groupsModelText());
    const mr::Case base = model.baseCase();
    const mr::Model narrowed
        = mr::narrowModel(model, {forbidRule(model, {{"layout", "bsdh"}})}, base);
    const ShapesRun run = runShapes(narrowed, base);
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        EXPECT_NE(valueAt(model, run.cases[p], "layout"), "bsdh");
        if(run.phases[p] == "groups")
        {
            EXPECT_NE(groupOf(model, run.cases[p]), "") << p;
        }
    }
    EXPECT_THAT(run.err,
                HasSubstr("shape groups: 2 groups, items covered 7 of 7 (0 over the ceiling)\n"));
}

namespace
{

// Gives position p as the case {p}. Ends the tiers in `ends` after the given count of their own
// cases, and ends the list after `total` cases.
class TierEndingGenerator final : public mr::CaseGenerator
{
public:
    TierEndingGenerator(const mr::TierCounts& counts,
                        std::map<std::size_t, std::uint64_t> ends,
                        std::uint64_t total,
                        std::vector<std::string> lines = {})
        : _cursor(counts)
        , _ends(std::move(ends))
        , _total(total)
        , _neverFit(std::move(lines))
    {
    }

    bool next(mr::Case& out) override
    {
        _tierEnded = false;
        const auto end = _ends.find(_cursor.tier());
        if(_emitted < _total && end != _ends.end() && _cursor.used() == end->second)
        {
            _tierEnded = _cursor.endTier();
            return false;
        }
        if(_emitted == _total)
        {
            return false;
        }
        out = {static_cast<int>(_emitted++)};
        _cursor.advance();
        return true;
    }

    bool tierEnded() const override
    {
        return _tierEnded;
    }

    std::vector<std::string> neverFit() const override
    {
        return _neverFit;
    }

private:
    mr::TierCursor _cursor;
    std::map<std::size_t, std::uint64_t> _ends;
    std::uint64_t _total;
    std::vector<std::string> _neverFit;
    std::uint64_t _emitted = 0;
    bool _tierEnded = false;
};

struct PositionRun
{
    std::vector<int> values;
    std::vector<std::uint64_t> indices;
    std::string err;
};

PositionRun runPositions(mr::CaseGenerator& generator,
                         const mr::TierCounts& counts,
                         std::size_t tier,
                         bool increment,
                         std::uint64_t start,
                         std::uint64_t extra = 0,
                         const std::filesystem::path& reportDir = {})
{
    PositionRun out;
    mr::PositionRange range = mr::tierRange(counts, mr::TIER_NAMES[tier], increment, start);
    range.end += extra;
    std::ostringstream err;
    mr::forEachGenerated(generator,
                         "unit",
                         counts,
                         tier,
                         range,
                         reportDir,
                         err,
                         [&](std::uint64_t j, const mr::Case& c) {
                             out.indices.push_back(j);
                             out.values.push_back(c[0]);
                             return true;
                         });
    out.err = err.str();
    return out;
}

std::vector<int> numbers(int first, int last)
{
    std::vector<int> out;
    for(int v = first; v < last; ++v)
    {
        out.push_back(v);
    }
    return out;
}

} // namespace

TEST(TestModelRunnerTierCursor, EachTierEndsAtItsCountOrWhenEnded)
{
    mr::TierCursor cursor({3, 5, 5, 9});
    std::vector<std::size_t> tiers;
    std::vector<bool> filled;
    for(int p = 0; p < 10; ++p)
    {
        tiers.push_back(cursor.tier());
        filled.push_back(cursor.advance());
    }
    EXPECT_EQ(tiers, (std::vector<std::size_t>{0, 0, 0, 1, 1, 3, 3, 3, 3, 3}));
    EXPECT_EQ(
        filled,
        (std::vector<bool>{false, false, true, false, true, false, false, false, true, false}));

    mr::TierCursor early({3, 5, 5, 9});
    early.advance();
    EXPECT_TRUE(early.endTier());
    EXPECT_EQ(early.tier(), 1u);
    EXPECT_EQ(early.used(), 0u);
    EXPECT_EQ(early.share(), 4u);
    early.advance();
    EXPECT_TRUE(early.endTier());
    EXPECT_EQ(early.tier(), 2u);
    EXPECT_EQ(early.share(), 3u);
    EXPECT_TRUE(early.endTier());
    EXPECT_EQ(early.tier(), 3u);
    EXPECT_EQ(early.share(), 7u);
    EXPECT_FALSE(early.endTier());
    EXPECT_EQ(early.tier(), 3u);

    mr::TierCursor fills({3, 5, 5, 9});
    fills.advance();
    EXPECT_TRUE(fills.endTier());
    std::vector<bool> standard;
    for(int p = 0; p < 4; ++p)
    {
        standard.push_back(fills.advance());
    }
    EXPECT_EQ(standard, (std::vector<bool>{false, false, false, true}));
    EXPECT_EQ(fills.tier(), 3u);
    EXPECT_EQ(fills.share(), 4u);
}

TEST(TestModelRunnerGeneratedRun, RunsFollowTheTierEndsOfTheGenerator)
{
    const mr::TierCounts counts = {3, 6, 10, 15};
    {
        SCOPED_TRACE("a generator that ends no tier");
        const auto run = [&](std::size_t tier, bool increment, std::uint64_t extra = 0) {
            TierEndingGenerator counter(counts, {}, 100);
            const std::uint64_t start = mr::tierStart(counter, counts, tier);
            TierEndingGenerator generator(counts, {}, 100);
            return runPositions(generator, counts, tier, increment, start, extra);
        };
        EXPECT_EQ(run(0, false).values, numbers(0, 3));
        EXPECT_EQ(run(1, false).values, numbers(0, 6));
        EXPECT_EQ(run(1, true).values, numbers(3, 6));
        EXPECT_EQ(run(1, true).indices, (std::vector<std::uint64_t>{0, 1, 2}));
        EXPECT_EQ(run(3, false).values, numbers(0, 15));
        EXPECT_EQ(run(0, false, 2).values, numbers(0, 5));
        EXPECT_EQ(run(2, true, 3).values, numbers(6, 13));
        EXPECT_EQ(run(1, false).err, "");
        TierEndingGenerator shortList(counts, {}, 4);
        const PositionRun cut = runPositions(shortList, counts, 1, false, 0);
        EXPECT_EQ(cut.values, numbers(0, 4));
        EXPECT_EQ(cut.err, "shortfall: generator unit gives 4 cases; the run needs 6\n");
        TierEndingGenerator shortStart(counts, {}, 4);
        EXPECT_EQ(mr::tierStart(shortStart, counts, 3), 10u);
    }
    {
        SCOPED_TRACE("a generator that ends quick after 2 cases");
        const auto run = [&](std::size_t tier, bool increment, std::uint64_t extra = 0) {
            TierEndingGenerator counter(counts, {{0, 2}}, 100);
            const std::uint64_t start = mr::tierStart(counter, counts, tier);
            TierEndingGenerator generator(counts, {{0, 2}}, 100);
            return runPositions(generator, counts, tier, increment, start, extra);
        };
        const std::string quickEnd
            = "shortfall: generator unit ends tier quick at position 2 with 2 of its 3 cases\n";
        EXPECT_EQ(run(0, false).values, numbers(0, 2));
        EXPECT_EQ(run(1, false).values, numbers(0, 6));
        EXPECT_EQ(run(1, false).err, quickEnd);
        EXPECT_EQ(run(1, true).values, numbers(2, 6));
        EXPECT_EQ(run(1, true).indices, (std::vector<std::uint64_t>{0, 1, 2, 3}));
        EXPECT_EQ(run(2, true).values, numbers(6, 10));
        EXPECT_EQ(run(3, false).values, numbers(0, 15));
    }
    {
        SCOPED_TRACE("a generator that ends quick after 2 cases and standard after 1");
        const auto run = [&](std::size_t tier, bool increment, std::uint64_t extra = 0) {
            TierEndingGenerator counter(counts, {{0, 2}, {1, 1}}, 100);
            const std::uint64_t start = mr::tierStart(counter, counts, tier);
            TierEndingGenerator generator(counts, {{0, 2}, {1, 1}}, 100);
            return runPositions(generator, counts, tier, increment, start, extra);
        };
        const std::string quickEnd
            = "shortfall: generator unit ends tier quick at position 2 with 2 of its 3 cases\n";
        const std::string standardEnd
            = "shortfall: generator unit ends tier standard at position 3 with 1 of its 4 cases\n";
        EXPECT_EQ(run(0, false).values, numbers(0, 2));
        EXPECT_EQ(run(0, false).err, quickEnd);
        EXPECT_EQ(run(1, false).values, numbers(0, 3));
        EXPECT_EQ(run(1, false).err, quickEnd + standardEnd);
        EXPECT_EQ(run(1, true).values, numbers(2, 3));
        EXPECT_EQ(run(1, true).indices, (std::vector<std::uint64_t>{0}));
        EXPECT_EQ(run(2, false).values, numbers(0, 10));
        EXPECT_EQ(run(2, true).values, numbers(3, 10));
        EXPECT_EQ(run(3, false).values, numbers(0, 15));
        EXPECT_EQ(run(3, true).values, numbers(10, 15));
        EXPECT_EQ(run(0, false, 2).values, numbers(0, 5));
        EXPECT_EQ(run(1, true, 2).values, numbers(2, 8));
    }
    {
        SCOPED_TRACE("never-fit lines go to the report directory");
        auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
            hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_generated");
        TierEndingGenerator withLines(counts, {}, 100, {"heads lots 7 9"});
        runPositions(withLines, counts, 0, false, 0, 0, scratch.path() / "lines");
        EXPECT_EQ(readBytes(scratch.path() / "lines" / "shapes-never-fit.txt"), "heads lots 7 9\n");
        TierEndingGenerator noLines(counts, {}, 100);
        runPositions(noLines, counts, 0, false, 0, 0, scratch.path() / "none");
        EXPECT_FALSE(std::filesystem::exists(scratch.path() / "none" / "shapes-never-fit.txt"));
    }
}

namespace
{

// Gives position p as the case {p} for `total` positions, then a walk: walk case k is {1000 + k}.
// `asked` holds the indices that walkCase was called with; the indices in `failing` have no case.
class WalkingGenerator final : public mr::CaseGenerator
{
public:
    explicit WalkingGenerator(std::uint64_t total, std::set<std::uint64_t> failing = {})
        : _total(total)
        , _failing(std::move(failing))
    {
    }

    bool next(mr::Case& out) override
    {
        if(_emitted == _total)
        {
            return false;
        }
        out = {static_cast<int>(_emitted++)};
        return true;
    }

    bool walks() const override
    {
        return true;
    }

    bool walkCase(std::uint64_t k, mr::Case& out) override
    {
        asked.push_back(k);
        if(_failing.count(k) != 0)
        {
            return false;
        }
        out = {static_cast<int>(1000 + k)};
        return true;
    }

    std::vector<std::uint64_t> asked;

private:
    std::uint64_t _total;
    std::set<std::uint64_t> _failing;
    std::uint64_t _emitted = 0;
};

// The run positions that the runner visits for `selection`: the range of RunSequence, then
// forEachGenerated with the visitor of the runner.
std::vector<std::uint64_t> runSelection(mr::CaseGenerator& generator,
                                        const mr::Model& model,
                                        std::size_t tier,
                                        bool increment,
                                        const mr::Selection& selection)
{
    const mr::RunSequence sequence(model, mr::TIER_NAMES[tier], increment, selection);
    std::vector<std::uint64_t> visited;
    std::ostringstream err;
    mr::forEachGenerated(
        generator,
        "unit",
        model.tierCounts,
        tier,
        sequence.generated(),
        {},
        err,
        [&](std::uint64_t j, const mr::Case&) {
            if(selection.pastEnd(j))
            {
                return false;
            }
            if(selection.selects(j))
            {
                visited.push_back(j);
            }
            return true;
        },
        selection);
    return visited;
}

using PositionList = std::vector<std::uint64_t>;

} // namespace

TEST(TestModelRunnerGeneratedRun, AListedPositionIsVisitedAsItsOwnRunIsAtTheEndOfAnEarlyTier)
{
    const mr::Model model
        = mr::parseModel(modelText("{quick: 3, standard: 6, comprehensive: 10, full: 15}"), "unit");
    const auto listed = [&](const std::string& list) {
        TierEndingGenerator generator(model.tierCounts, {{0, 2}}, 100);
        return runSelection(generator, model, 0, false, mr::selectionOfPositions(list));
    };
    EXPECT_EQ(listed("2"), PositionList{});
    EXPECT_EQ(listed("3"), (PositionList{3}));
    EXPECT_EQ(listed("2,3"), (PositionList{3}));
    EXPECT_EQ(listed("0,2-4"), (PositionList{0, 3, 4}));
    EXPECT_EQ(listed("0,1"), (PositionList{0, 1}));
    for(int a = 0; a < 8; ++a)
    {
        for(int b = a + 1; b < 8; ++b)
        {
            PositionList expected = listed(std::to_string(a));
            const PositionList second = listed(std::to_string(b));
            expected.insert(expected.end(), second.begin(), second.end());
            EXPECT_EQ(listed(std::to_string(a) + "," + std::to_string(b)), expected)
                << a << "," << b;
        }
    }
}

TEST(TestModelRunnerGeneratedRun, ALastPositionTooHighForTheEndOfTheRunDoesNotDropTheOthers)
{
    const mr::Model model
        = mr::parseModel(modelText("{quick: 3, standard: 6, comprehensive: 10, full: 15}"), "unit");
    TierEndingGenerator generator(model.tierCounts, {}, 100);
    EXPECT_EQ(runSelection(
                  generator, model, 1, true, mr::selectionOfPositions("20,18446744073709551614")),
              (PositionList{20}));
}

namespace
{

// Gives position p as the case {p} and ends the list after `limit` calls of next(), so that a run
// that would walk on without end stops with a count to compare.
class LimitedGenerator final : public mr::CaseGenerator
{
public:
    explicit LimitedGenerator(std::uint64_t limit)
        : _limit(limit)
    {
    }

    bool next(mr::Case& out) override
    {
        if(calls == _limit)
        {
            return false;
        }
        out = {static_cast<int>(calls++)};
        return true;
    }

    std::uint64_t calls = 0;

private:
    std::uint64_t _limit;
};

} // namespace

TEST(TestModelRunnerGeneratedRun, AListRunDoesNotWalkPastItsLastReachablePosition)
{
    const mr::Model model
        = mr::parseModel(modelText("{quick: 3, standard: 6, comprehensive: 10, full: 15}"), "unit");
    LimitedGenerator generator(1000);
    EXPECT_EQ(
        runSelection(generator, model, 1, true, mr::selectionOfPositions("0,18446744073709551614")),
        (PositionList{0}));
    EXPECT_LT(generator.calls, 100u);
}

TEST(TestModelRunnerGeneratedRun, TheWalkAsksOnlyForTheSelectedIndices)
{
    const mr::Model model
        = mr::parseModel(modelText("{quick: 3, standard: 6, comprehensive: 10, full: 15}"), "unit");
    {
        WalkingGenerator generator(15);
        EXPECT_EQ(
            runSelection(generator, model, 3, false, mr::selectionOfPositions("2,16,20-21,4000")),
            (PositionList{2, 16, 20, 21, 4000}));
        EXPECT_EQ(generator.asked, (PositionList{1, 5, 6, 3985}));
    }
    {
        mr::Selection shard = mr::selectionOfPositions("16-19");
        shard.shard = mr::ShardSpec{2, 0};
        WalkingGenerator generator(15);
        EXPECT_EQ(runSelection(generator, model, 3, false, shard), (PositionList{16, 18}));
        EXPECT_EQ(generator.asked, (PositionList{1, 3}));
    }
    {
        WalkingGenerator generator(15, {5});
        EXPECT_EQ(runSelection(generator, model, 3, false, mr::selectionOfPositions("16,20-21,40")),
                  (PositionList{16, 21, 40}));
        EXPECT_EQ(generator.asked, (PositionList{1, 5, 6, 25}));
    }
    {
        mr::Selection slice;
        slice.start = 16;
        slice.count = 10;
        WalkingGenerator generator(15, {5});
        EXPECT_EQ(runSelection(generator, model, 3, false, slice), (PositionList{16, 17, 18, 19}));
        EXPECT_EQ(generator.asked, (PositionList{1, 2, 3, 4, 5}));
    }
    {
        mr::Selection slice;
        slice.start = 16;
        slice.count = 10;
        slice.shard = mr::ShardSpec{2, 1};
        WalkingGenerator generator(15, {5});
        EXPECT_EQ(runSelection(generator, model, 3, false, slice), (PositionList{17, 19}));
        EXPECT_EQ(generator.asked, (PositionList{1, 2, 3, 4, 5}));
    }
}

namespace
{

const char* const COST_TIERS = "{quick: 10, standard: 20, comprehensive: 30, full: 400}";
const char* const FLAT_LIMITS = "{quick: 32, standard: 32, comprehensive: 32, full: 128}";

// The unit model with the cost S * H: size class small and one head cost 8, small and many heads
// 32, large and one head 64, large and many heads 256.
std::string costModelText(const std::string& tiers,
                          const std::string& limits,
                          const std::string& shapes = "")
{
    return modelText(tiers, shapes + "cost: {expression: \"S * H\", limits: " + limits + "}\n");
}

std::uint64_t costOf(const mr::Model& model, const mr::Case& c)
{
    return static_cast<std::uint64_t>(mr::caseCost(model, c));
}

bool hasValue(const mr::Model& model, const mr::Case& c, const std::string& axis, const char* value)
{
    return c[static_cast<std::size_t>(model.axisIndex(axis))] == valueOf(model, axis, value);
}

bool hasSizeClass(const mr::Model& model, const mr::Case& c, const char* value)
{
    return hasValue(model, c, model.axes[static_cast<std::size_t>(model.sizeClassAxis)].id, value);
}

void expectEachCaseFitsItsPosition(const mr::Model& model, const std::vector<PocItem>& items)
{
    mr::TierCursor cursor(model.tierCounts);
    for(const PocItem& item : items)
    {
        EXPECT_LE(costOf(model, item.values), model.costLimits[cursor.tier()])
            << item.phase << " " << mr::caseValues(model, item.values);
        cursor.advance();
    }
}

struct CostRun
{
    std::vector<mr::Case> cases;
    // The tier of each case's position.
    std::vector<std::size_t> tiers;
    // The case count at each early tier end.
    std::vector<std::size_t> tierEnds;
};

CostRun runWithTiers(const mr::Model& model, mr::CaseGenerator& generator, std::size_t maxCases)
{
    CostRun run;
    mr::TierCursor cursor(model.tierCounts);
    mr::Case c;
    while(run.cases.size() < maxCases)
    {
        if(generator.next(c))
        {
            run.cases.push_back(c);
            run.tiers.push_back(cursor.tier());
            cursor.advance();
            continue;
        }
        if(!generator.tierEnded() || !cursor.endTier())
        {
            break;
        }
        run.tierEnds.push_back(run.cases.size());
    }
    return run;
}

void expectEachRunCaseFitsItsTier(const mr::Model& model, const CostRun& run)
{
    for(std::size_t p = 0; p < run.cases.size(); ++p)
    {
        EXPECT_LE(costOf(model, run.cases[p]), model.costLimits[run.tiers[p]])
            << "position " << p << " " << mr::caseValues(model, run.cases[p]);
    }
}

// The pairs of axis values, not involving the size class, that the cases of the earlier steps
// than the listing hold together.
std::set<std::vector<int>> systematicPairs(const mr::Model& model,
                                           const std::vector<PocItem>& items)
{
    std::set<std::vector<int>> pairs;
    const auto sizeClass = static_cast<std::size_t>(model.sizeClassAxis);
    for(const PocItem& item : items)
    {
        if(item.phase == "listing")
        {
            continue;
        }
        for(std::size_t a = 0; a < model.axes.size(); ++a)
        {
            for(std::size_t b = a + 1; b < model.axes.size(); ++b)
            {
                if(a != sizeClass && b != sizeClass)
                {
                    pairs.insert(
                        {static_cast<int>(a), item.values[a], static_cast<int>(b), item.values[b]});
                }
            }
        }
    }
    return pairs;
}

} // namespace

TEST(TestModelRunnerCostLimit, SettingsCasesFitTheTierOfTheirPosition)
{
    std::string tiered = costModelText(COST_TIERS, FLAT_LIMITS);
    replaceOnce(tiered,
                "{id: dtypes, axes: [dtype, dtype_out]}",
                "{id: dtypes, tiers: [quick], axes: [dtype, dtype_out]}");
    for(const std::string& text : {costModelText(COST_TIERS, FLAT_LIMITS), tiered})
    {
        SCOPED_TRACE(text == tiered ? "tiered group" : "one part");
        const mr::Model model = mr::parseModel(text, "unit");
        const std::vector<PocItem> items = pocStream(model, 3);
        ASSERT_GT(items.size(), 40u);
        expectEachCaseFitsItsPosition(model, items);
    }
    const mr::Model plain = mr::parseModel(modelText(COST_TIERS), "unit");
    const std::vector<PocItem> items = pocStream(plain, 3);
    EXPECT_TRUE(std::any_of(items.begin(), items.end(), [&](const PocItem& item) {
        return hasSizeClass(plain, item.values, "large")
               && hasValue(plain, item.values, "heads", "many");
    })) << "without a cost the list holds a case that costs 256";
}

TEST(TestModelRunnerCostLimit, APairLeftOutInOneTierIsCoveredWhenTheRunnerMovesToTheNext)
{
    const mr::Model model
        = mr::parseModel(costModelText("{quick: 3, standard: 400, comprehensive: 800, full: 4000}",
                                       "{quick: 8, standard: 32, comprehensive: 32, full: 128}"),
                         "unit");
    const std::vector<PocItem> items = pocStream(model, 3);
    ASSERT_GT(items.size(), 3u);
    const auto holdsPair = [&](const PocItem& item) {
        return hasValue(model, item.values, "dtype", "fp16")
               && hasValue(model, item.values, "heads", "many");
    };
    for(std::size_t p = 0; p < 3; ++p)
    {
        EXPECT_FALSE(holdsPair(items[p])) << "position " << p;
        EXPECT_LE(costOf(model, items[p].values), 8u) << "position " << p;
    }
    bool coveredByTheQuickPart = false;
    for(std::size_t p = 3; p < items.size(); ++p)
    {
        coveredByTheQuickPart
            = coveredByTheQuickPart || (tierOfPhase(items[p].phase) == 0 && holdsPair(items[p]));
    }
    EXPECT_TRUE(coveredByTheQuickPart);
}

TEST(TestModelRunnerCostLimit, ARowOverTheCapIsKeptWithoutItsExtras)
{
    const char* const everyTier32 = "{quick: 32, standard: 32, comprehensive: 32, full: 32}";
    const mr::Model capped = mr::parseModel(costModelText(COST_TIERS, everyTier32), "unit");
    const mr::Model plain = mr::parseModel(modelText(COST_TIERS), "unit");
    const std::vector<PocItem> cappedItems = pocStream(capped, 3);
    for(const PocItem& item : cappedItems)
    {
        EXPECT_FALSE(hasSizeClass(capped, item.values, "large")) << item.phase;
    }
    const std::set<std::vector<int>> cappedPairs = systematicPairs(capped, cappedItems);
    for(const std::vector<int>& pair : systematicPairs(plain, pocStream(plain, 3)))
    {
        EXPECT_EQ(cappedPairs.count(pair), 1u)
            << capped.axes[static_cast<std::size_t>(pair[0])].id << "=" << pair[1] << " "
            << capped.axes[static_cast<std::size_t>(pair[2])].id << "=" << pair[3];
    }
}

TEST(TestModelRunnerCostLimit, APairThatNeverFitsStaysOpen)
{
    const mr::Model model = mr::parseModel(costModelText(COST_TIERS, FLAT_LIMITS), "unit");
    const std::vector<PocItem> items = pocStream(model, 3);
    ASSERT_GT(items.size(), 40u);
    for(const PocItem& item : items)
    {
        EXPECT_FALSE(hasSizeClass(model, item.values, "large")
                     && hasValue(model, item.values, "heads", "many"))
            << item.phase;
    }
}

TEST(TestModelRunnerCostLimit, ShapeTierCaseWaitsForATierThatAdmitsIt)
{
    const mr::Model model
        = mr::parseModel(costModelText("{quick: 20, standard: 40, comprehensive: 60, full: 4000}",
                                       "{quick: 32, standard: 40, comprehensive: 70, full: 130}",
                                       SHAPE_TIERS),
                         "unit");
    const std::vector<PocItem> items = pocStream(model, 3);
    ASSERT_GT(items.size(), 60u);
    expectEachCaseFitsItsPosition(model, items);
    const auto contains = [&](const mr::Case& wanted) {
        return std::any_of(
            items.begin(), items.end(), [&](const PocItem& item) { return item.values == wanted; });
    };
    for(const std::size_t shape : {std::size_t{2}, std::size_t{3}})
    {
        mr::Case first = items[0].values;
        first[static_cast<std::size_t>(model.sizeClassAxis)] = model.shapeTiers[shape];
        EXPECT_TRUE(contains(first)) << "shape " << "SHML"[shape] << " of the first row";
    }
    mr::TierCursor cursor(model.tierCounts);
    const auto sizeClass = static_cast<std::size_t>(model.sizeClassAxis);
    for(const PocItem& item : items)
    {
        const bool many = hasValue(model, item.values, "heads", "many");
        if(many && item.values[sizeClass] == model.shapeTiers[2])
        {
            EXPECT_GE(cursor.tier(), 2u) << "shape M costs 64, above the earlier tiers' limits";
        }
        if(many && item.values[sizeClass] == model.shapeTiers[3])
        {
            EXPECT_EQ(cursor.tier(), 3u) << "shape L costs 128, above the earlier tiers' limits";
        }
        cursor.advance();
    }
}

TEST(TestModelRunnerCostLimit, TheListDoesNotDependOnTheRequestedTier)
{
    const mr::Model model = mr::parseModel(costModelText(COST_TIERS, FLAT_LIMITS), "unit");
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        auto quickGenerator = mr::makeGenerator(name, model, model.baseCase());
        auto fullGenerator = mr::makeGenerator(name, model, model.baseCase());
        const ListedRun quick = listTier(*quickGenerator, model, 0, false, 0);
        const ListedRun full = listTier(*fullGenerator, model, 3, false, 0);
        ASSERT_EQ(quick.cases.size(), 10u);
        ASSERT_GE(full.cases.size(), quick.cases.size());
        EXPECT_TRUE(std::equal(quick.cases.begin(), quick.cases.end(), full.cases.begin()));
    }
}

TEST(TestModelRunnerCostLimit, RandomCasesFitTheTierOfTheirPositionAndRepeat)
{
    const mr::Model model = mr::parseModel(
        costModelText(COST_TIERS, "{quick: 8, standard: 32, comprehensive: 64, full: 128}"),
        "unit");
    auto first = mr::makeRandomGenerator(model, model.seed);
    auto second = mr::makeRandomGenerator(model, model.seed);
    const CostRun a = runWithTiers(model, *first, 400);
    const CostRun b = runWithTiers(model, *second, 400);
    ASSERT_EQ(a.cases.size(), 400u);
    EXPECT_TRUE(a.tierEnds.empty());
    expectEachRunCaseFitsItsTier(model, a);
    EXPECT_EQ(a.cases, b.cases);
}

TEST(TestModelRunnerCostLimit, RandomEndsATierEarlyWhenNoDrawFits)
{
    mr::Case c;
    {
        const mr::Model model = mr::parseModel(
            costModelText(COST_TIERS, "{quick: 1, standard: 32, comprehensive: 32, full: 128}"),
            "unit");
        auto generator = mr::makeRandomGenerator(model, model.seed);
        EXPECT_FALSE(generator->next(c));
        EXPECT_TRUE(generator->tierEnded());
        ASSERT_TRUE(generator->next(c));
        EXPECT_FALSE(generator->tierEnded());
        EXPECT_LE(costOf(model, c), 32u);
    }
    {
        const mr::Model model = mr::parseModel(
            costModelText(COST_TIERS, "{quick: 1, standard: 1, comprehensive: 1, full: 1}"),
            "unit");
        auto generator = mr::makeRandomGenerator(model, model.seed);
        for(std::size_t t = 0; t < 3; ++t)
        {
            EXPECT_FALSE(generator->next(c)) << "tier " << t;
            EXPECT_TRUE(generator->tierEnded()) << "tier " << t;
        }
        EXPECT_FALSE(generator->next(c));
        EXPECT_FALSE(generator->tierEnded());
    }
}

TEST(TestModelRunnerCostLimit, InstalledSdpaBwdGeneratorsFitTheTierOfTheirPosition)
{
    const mr::Model model = mr::loadModel(mr::modelDirectory("sdpa_bwd"));
    for(const char* name : GENERATORS)
    {
        SCOPED_TRACE(name);
        auto generator = mr::makeGenerator(name, model, model.baseCase());
        const CostRun run = runWithTiers(model, *generator, model.tierCounts.back());
        EXPECT_GT(run.cases.size(), model.tierCounts[0]);
        expectEachRunCaseFitsItsTier(model, run);
    }
}

TEST(TestModelRunnerModel, GapDoesNotChangeMatching)
{
    const std::string forbid = "\n    forbid:\n      - {dtype: fp16, layout: bshd}\n"
                               "      - {heads: one, dtype_out: fp32}\n";
    std::string plainText = modelText();
    plainText.insert(plainText.find("data_types:"), "  - id: X-GAP" + forbid);
    const mr::Model plain = mr::parseModel(plainText, "unit");
    const mr::Model gap = mr::parseModel(modelText() + "\nexclusions:\n  - id: X-GAP" + forbid
                                             + "    category: reference_unsupported\n"
                                               "    reason: \"r\"\n",
                                         "unit");
    ASSERT_EQ(plain.rules.size(), gap.rules.size());
    ASSERT_FALSE(plain.rules.back().gap.has_value());
    ASSERT_TRUE(gap.rules.back().gap.has_value());
    EXPECT_EQ(plain.rulesOfAxis, gap.rulesOfAxis);
    EXPECT_EQ(plain.dead, gap.dead);

    const auto at
        = [&](const char* axis) { return static_cast<std::size_t>(plain.axisIndex(axis)); };
    mr::Case c = plain.baseCase();
    int brokenByTheGapRecords = 0;
    for(int d = 0; d < 3; ++d)
    {
        for(int l = 0; l < 3; ++l)
        {
            for(int h = 0; h < 2; ++h)
            {
                for(int o = 0; o < 2; ++o)
                {
                    c[at("dtype")] = d;
                    c[at("layout")] = l;
                    c[at("heads")] = h;
                    c[at("dtype_out")] = o;
                    const int first = mr::firstViolatedRule(plain, c);
                    EXPECT_EQ(mr::firstViolatedRule(gap, c), first);
                    brokenByTheGapRecords += first == 3 || first == 4 ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(brokenByTheGapRecords, 0);
}

TEST(TestModelRunnerModel, GapSurvivesNarrowTierAndShapesCopies)
{
    const mr::Model model = mr::parseModel(shapeModelText() + R"MODEL(
exclusions:
  - id: X-GAP
    forbid: {layout: bshd, mask: present}
    category: reference_unsupported
    reason: "r"
)MODEL",
                                           "unit");
    const auto expectGapOnModelRecords = [](const mr::Model& copy) {
        std::size_t gaps = 0;
        for(const mr::ForbidRule& rule : copy.rules)
        {
            if(rule.id == "X-GAP")
            {
                ++gaps;
                ASSERT_TRUE(rule.gap.has_value());
                EXPECT_EQ(rule.gap->category, mr::ExclusionCategory::ReferenceUnsupported);
                EXPECT_EQ(rule.gap->reason, "r");
            }
            else if(rule.id != "ENV-RULE")
            {
                EXPECT_FALSE(rule.gap.has_value()) << rule.id;
            }
        }
        EXPECT_EQ(gaps, 1U);
    };
    expectGapOnModelRecords(model);
    expectGapOnModelRecords(mr::modelForTier(model, 0));
    expectGapOnModelRecords(mr::detail::shapesView(model));

    const auto envelopeRules = mr::parseEnvelope(model,
                                                 "engine: e\ngpus: [gfx942]\nrules:\n"
                                                 "  - id: ENV-RULE\n    forbid: {layout: sbhd}\n",
                                                 "envelope")
                                   .rulesFor("gfx942");
    const mr::Model narrowed = mr::narrowModel(model, envelopeRules, model.baseCase());
    expectGapOnModelRecords(narrowed);
    ASSERT_EQ(narrowed.rules.size(), model.rules.size() + 1);
    EXPECT_EQ(narrowed.rules.back().id, "ENV-RULE");
    EXPECT_FALSE(narrowed.rules.back().gap.has_value());
}

TEST(TestModelRunnerModel, InstalledModelsDeclareTheirReferenceGaps)
{
    struct InstalledGaps
    {
        const char* op;
        std::set<std::string> ids;
    };
    const std::vector<InstalledGaps> expected = {
        {"conv_fwd",
         {"C-TYPES",
          "MR-DTYPE-FP64",
          "MR-DTYPE-INT32",
          "MR-DTYPE-INT8",
          "MR-DTYPE-FP8-E4M3",
          "MR-DTYPE-FP8-E5M2",
          "MR-DTYPE-FP8-E4M3-FNUZ",
          "MR-DTYPE-FP8-E5M2-FNUZ"}},
        {"pointwise", {"P-BOOLEAN-OUT-ONLY-CMP", "P-CMP-BOOLEAN-OUT",
                       "P-UNARY-TYPES",          "P-BINARY-TYPES",
                       "P-SELECT-ONE-TYPE",      "P-NATIVE-COMPUTE",
                       "MR-DTYPE-FP64",          "MR-DTYPE-FP8-E4M3",
                       "MR-DTYPE-FP8-E5M2",      "MR-DTYPE-FP8-E4M3-FNUZ",
                       "MR-DTYPE-FP8-E5M2-FNUZ", "MR-MODE-DIV",
                       "MR-MODE-ADD-SQUARE",     "MR-MODE-CMP-EQ",
                       "MR-MODE-CMP-NEQ",        "MR-MODE-CMP-GE",
                       "MR-MODE-CMP-LT",         "MR-MODE-CMP-LE",
                       "MR-MODE-GELU-BWD",       "MR-MODE-GELU-APPROX-TANH-BWD"}},
        {"sdpa_fwd",
         {"MR-RAGGED-ONE-SIDE-NEEDS-LENGTHS",
          "MR-DESCALE-WITH-FP8",
          "MR-Q-O-FORMATS",
          "MR-ALIBI-TOP-LEFT-CAUSAL",
          "MR-DROPOUT-NOT-PAGED",
          "MR-DESCALE-PER-HEAD-NOT-PAGED"}},
        {"sdpa_bwd", {"MR-ALIBI-TOP-LEFT-CAUSAL"}},
    };
    for(const InstalledGaps& installed : expected)
    {
        SCOPED_TRACE(installed.op);
        const mr::Model model = mr::loadModel(mr::modelDirectory(installed.op));
        std::set<std::string> gapIds;
        bool gapSeen = false;
        for(const mr::ForbidRule& rule : model.rules)
        {
            EXPECT_NE(rule.id.rfind("MR-REF-", 0), 0U) << rule.id;
            if(rule.gap.has_value())
            {
                gapSeen = true;
                gapIds.insert(rule.id);
                EXPECT_EQ(rule.gap->category, mr::ExclusionCategory::ReferenceUnsupported)
                    << rule.id;
                EXPECT_FALSE(rule.gap->reason.empty()) << rule.id;
            }
            else
            {
                EXPECT_FALSE(gapSeen) << rule.id << " follows a gap record";
                EXPECT_EQ(installed.ids.count(rule.id), 0U) << rule.id;
            }
        }
        EXPECT_EQ(gapIds, installed.ids);
    }
}

namespace
{

struct GapValue
{
    std::string op;
    std::string id;
    std::string field;
    std::vector<std::pair<std::string, std::string>> axes;
    std::vector<std::pair<std::string, std::string>> rendered;
};

GapValue convType(const std::string& id,
                  const std::string& field,
                  const std::string& value,
                  const std::string& json,
                  bool outputOnly = false)
{
    if(outputOnly)
    {
        return {"conv_fwd", id, field, {{"dtype_out", value}}, {{"/tensors/0/data_type", json}}};
    }
    return {"conv_fwd",
            id,
            field,
            {{"dtype_in", value}, {"dtype_out", value}},
            {{"/io_data_type", json},
             {"/tensors/0/data_type", json},
             {"/tensors/1/data_type", json},
             {"/tensors/2/data_type", json}}};
}

GapValue pointwiseType(const std::string& id,
                       const std::string& field,
                       const std::string& value,
                       const std::string& json)
{
    return {"pointwise",
            id,
            field,
            {{"dtype_in0", value}, {"dtype_in1", value}, {"dtype_out", value}},
            {{"/io_data_type", json},
             {"/tensors/0/data_type", json},
             {"/tensors/1/data_type", json},
             {"/tensors/2/data_type", json}}};
}

GapValue pointwiseMode(const std::string& id, const std::string& field, const std::string& mode)
{
    return {"pointwise",
            id,
            field,
            {{"mode", mode}},
            {{"/nodes/0/inputs/operation", mode}, {"/tensors/2/data_type", "float"}}};
}

const std::vector<GapValue>& movedGapValues()
{
    static const std::vector<GapValue> values = {
        convType("MR-DTYPE-FP64", "DataType.DOUBLE", "fp64", "double"),
        convType("MR-DTYPE-INT32", "DataType.INT32", "int32", "int32", true),
        convType("MR-DTYPE-INT8", "DataType.INT8", "int8", "int8"),
        convType("MR-DTYPE-FP8-E4M3", "DataType.FP8_E4M3", "fp8_e4m3", "fp8_e4m3"),
        convType("MR-DTYPE-FP8-E5M2", "DataType.FP8_E5M2", "fp8_e5m2", "fp8_e5m2"),
        convType(
            "MR-DTYPE-FP8-E4M3-FNUZ", "DataType.FP8_E4M3_FNUZ", "fp8_e4m3_fnuz", "fp8_e4m3_fnuz"),
        convType(
            "MR-DTYPE-FP8-E5M2-FNUZ", "DataType.FP8_E5M2_FNUZ", "fp8_e5m2_fnuz", "fp8_e5m2_fnuz"),
        pointwiseType("MR-DTYPE-FP64", "DataType.DOUBLE", "fp64", "double"),
        pointwiseType("MR-DTYPE-FP8-E4M3", "DataType.FP8_E4M3", "fp8_e4m3", "fp8_e4m3"),
        pointwiseType("MR-DTYPE-FP8-E5M2", "DataType.FP8_E5M2", "fp8_e5m2", "fp8_e5m2"),
        pointwiseType(
            "MR-DTYPE-FP8-E4M3-FNUZ", "DataType.FP8_E4M3_FNUZ", "fp8_e4m3_fnuz", "fp8_e4m3_fnuz"),
        pointwiseType(
            "MR-DTYPE-FP8-E5M2-FNUZ", "DataType.FP8_E5M2_FNUZ", "fp8_e5m2_fnuz", "fp8_e5m2_fnuz"),
        pointwiseMode("MR-MODE-DIV", "PointwiseMode.DIV", "div"),
        pointwiseMode("MR-MODE-ADD-SQUARE", "PointwiseMode.ADD_SQUARE", "add_square"),
        pointwiseMode("MR-MODE-CMP-EQ", "PointwiseMode.CMP_EQ", "cmp_eq"),
        pointwiseMode("MR-MODE-CMP-NEQ", "PointwiseMode.CMP_NEQ", "cmp_neq"),
        pointwiseMode("MR-MODE-CMP-GE", "PointwiseMode.CMP_GE", "cmp_ge"),
        pointwiseMode("MR-MODE-CMP-LT", "PointwiseMode.CMP_LT", "cmp_lt"),
        pointwiseMode("MR-MODE-CMP-LE", "PointwiseMode.CMP_LE", "cmp_le"),
        pointwiseMode("MR-MODE-GELU-BWD", "PointwiseMode.GELU_BWD", "gelu_bwd"),
        pointwiseMode("MR-MODE-GELU-APPROX-TANH-BWD",
                      "PointwiseMode.GELU_APPROX_TANH_BWD",
                      "gelu_approx_tanh_bwd"),
    };
    return values;
}

const mr::Model& installedModelOf(const std::string& op)
{
    static std::map<std::string, mr::Model> models;
    auto it = models.find(op);
    if(it == models.end())
    {
        it = models.emplace(op, mr::loadModel(mr::modelDirectory(op))).first;
    }
    return it->second;
}

bool forbidsExactly(const mr::ForbidRule& rule, int axis, int value)
{
    if(rule.terms.size() != 1 || rule.terms[0].first != axis)
    {
        return false;
    }
    const std::vector<bool>& marks = rule.terms[0].second;
    return std::count(marks.begin(), marks.end(), true) == 1
           && marks[static_cast<std::size_t>(value)];
}

// The axis index, then the value index; -1 for an axis or value that the model does not have.
std::pair<int, int>
    indicesOf(const mr::Model& model, const std::string& axis, const std::string& value)
{
    const int a = model.axisIndex(axis);
    if(a < 0)
    {
        return {-1, -1};
    }
    const mr::Axis& found = model.axes[static_cast<std::size_t>(a)];
    for(std::size_t v = 0; v < found.values.size(); ++v)
    {
        if(found.values[v].id == value)
        {
            return {a, static_cast<int>(v)};
        }
    }
    return {a, -1};
}

std::vector<std::pair<std::string, std::string>> declaredForbid(const mr::detail::YamlNode& forbid)
{
    std::vector<const mr::detail::YamlNode*> maps;
    if(forbid.isSeq())
    {
        for(const mr::detail::YamlNode& item : forbid.seq)
        {
            maps.push_back(&item);
        }
    }
    else
    {
        maps.push_back(&forbid);
    }
    std::vector<std::pair<std::string, std::string>> pairs;
    for(const mr::detail::YamlNode* item : maps)
    {
        for(const auto& [key, node] : item->map)
        {
            if(node.isSeq())
            {
                for(const mr::detail::YamlNode& element : node.seq)
                {
                    pairs.emplace_back(key, element.scalar);
                }
            }
            else
            {
                pairs.emplace_back(key, node.scalar);
            }
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

} // namespace

TEST(TestModelRunnerInstalledModels, ReferenceGapValuesAreDeclaredByAOneTermRule)
{
    for(const GapValue& g : movedGapValues())
    {
        SCOPED_TRACE(g.op + " " + g.id);
        const mr::Model& model = installedModelOf(g.op);
        std::size_t records = 0;
        for(const mr::ForbidRule& rule : model.rules)
        {
            if(rule.id != g.id)
            {
                continue;
            }
            ++records;
            EXPECT_EQ(rule.terms.size(), 1u);
            ASSERT_TRUE(rule.gap.has_value());
            EXPECT_EQ(rule.gap->category, mr::ExclusionCategory::ReferenceUnsupported);
            EXPECT_FALSE(rule.gap->reason.empty());
        }
        EXPECT_EQ(records, g.axes.size());
        for(const auto& [axis, value] : g.axes)
        {
            const auto [a, v] = indicesOf(model, axis, value);
            ASSERT_GE(a, 0) << axis;
            ASSERT_GE(v, 0) << axis << "=" << value;
            std::vector<std::string> declaring;
            for(const mr::ForbidRule& rule : model.rules)
            {
                if(forbidsExactly(rule, a, v))
                {
                    declaring.push_back(rule.id);
                }
            }
            EXPECT_EQ(declaring, std::vector<std::string>{g.id}) << axis << "=" << value;
            EXPECT_TRUE(deadIn(model, axis, value)) << axis << "=" << value;
        }
        std::size_t entries = 0;
        for(const mr::SchemaExclusion& entry : model.schemaExclusions)
        {
            if(entry.field == g.field)
            {
                ++entries;
                EXPECT_EQ(entry.category, mr::ExclusionCategory::ReferenceUnsupported);
            }
        }
        EXPECT_EQ(entries, 1u) << g.field;

        const mr::detail::YamlNode document
            = mr::detail::loadYamlFile(mr::modelDirectory(g.op) / "model.yaml");
        const mr::detail::YamlNode* exclusions = document.find("exclusions");
        ASSERT_NE(exclusions, nullptr);
        const mr::detail::YamlNode* declaration = nullptr;
        std::size_t declarations = 0;
        for(const mr::detail::YamlNode& entry : exclusions->seq)
        {
            const mr::detail::YamlNode* field = entry.find("field");
            if(field != nullptr && field->scalar == g.field)
            {
                ++declarations;
                declaration = &entry;
            }
        }
        ASSERT_EQ(declarations, 1u) << g.field;
        const mr::detail::YamlNode* id = declaration->find("id");
        ASSERT_NE(id, nullptr) << g.field;
        EXPECT_EQ(id->scalar, g.id);
        const mr::detail::YamlNode* forbid = declaration->find("forbid");
        ASSERT_NE(forbid, nullptr) << g.field;
        std::vector<std::pair<std::string, std::string>> expectedForbid = g.axes;
        std::sort(expectedForbid.begin(), expectedForbid.end());
        EXPECT_EQ(declaredForbid(*forbid), expectedForbid) << g.field;
    }
}

TEST(TestModelRunnerInstalledModels, ReferenceGapValuesRenderTheirGraph)
{
    for(const GapValue& g : movedGapValues())
    {
        SCOPED_TRACE(g.op + " " + g.id);
        const mr::Model& model = installedModelOf(g.op);
        mr::Case c = model.baseCase();
        for(const auto& [axis, value] : g.axes)
        {
            const auto [a, v] = indicesOf(model, axis, value);
            ASSERT_GE(a, 0) << axis;
            ASSERT_GE(v, 0) << axis << "=" << value;
            c[static_cast<std::size_t>(a)] = v;
        }
        const mr::CaseScope scope(model, c);
        const mr::OpHooks* hooks = mr::findOpHooks(model.operation);
        const mr::CaseExtras extras = hooks != nullptr
                                          ? hooks->extras(model, scope, mr::caseKeyOf(model, c))
                                          : mr::CaseExtras{};
        const nlohmann::json graph
            = mr::GraphTemplate::load(mr::modelDirectory(g.op) / "model.graph-template.json")
                  .expand(model, scope, extras.bindings);
        for(const auto& [pointer, expected] : g.rendered)
        {
            EXPECT_EQ(graph.at(nlohmann::json::json_pointer(pointer)), nlohmann::json(expected))
                << pointer;
        }
    }
}

TEST(TestModelRunnerInstalledModels, ReferenceGapValuesAreNeverGenerated)
{
    std::map<std::string, std::vector<std::pair<int, int>>> moved;
    for(const GapValue& g : movedGapValues())
    {
        const mr::Model& model = installedModelOf(g.op);
        for(const auto& [axis, value] : g.axes)
        {
            const auto [a, v] = indicesOf(model, axis, value);
            ASSERT_GE(a, 0) << g.op << " " << axis;
            ASSERT_GE(v, 0) << g.op << " " << axis << "=" << value;
            moved[g.op].emplace_back(a, v);
        }
    }
    for(const auto& [op, values] : moved)
    {
        const mr::Model& model = installedModelOf(op);
        for(const char* name : GENERATORS)
        {
            SCOPED_TRACE(op + " " + name);
            auto generator = mr::makeGenerator(name, model, model.baseCase());
            mr::Case c;
            std::uint64_t emitted = 0;
            while(emitted < model.tierCounts[3] && generator->next(c))
            {
                ++emitted;
                for(const auto& [axis, value] : values)
                {
                    ASSERT_NE(c[static_cast<std::size_t>(axis)], value) << mr::caseValues(model, c);
                }
            }
            EXPECT_GT(emitted, 0u);
        }
    }
}

namespace
{

// Axes t0, t1, ... each hold the base value `base` and then counts[i] values v0, v1, .... The rule
// record GAP-REC is a reference_unsupported exclusion that marks every v value of every axis, in
// the order v0, v1, ... or, when `order` is not empty, in the order that order[i] lists for axis
// i. `legality` is the text of extra entries under `rules:`; `extraAxes` is the text of extra
// axes after t0, t1, ....
std::string gapModelText(const std::vector<int>& counts,
                         const std::string& legality = "",
                         const std::string& extraAxes = "",
                         const std::vector<std::vector<int>>& order = {})
{
    std::string axes;
    std::string forbid;
    for(std::size_t i = 0; i < counts.size(); ++i)
    {
        const std::string id = "t" + std::to_string(i);
        std::string marked;
        axes += "  - id: " + id + "\n    base: base\n    values: [{id: base, usage: common}";
        for(int v = 0; v < counts[i]; ++v)
        {
            axes += ", {id: v" + std::to_string(v) + ", usage: common}";
            const int listed = order.empty() ? v : order[i][static_cast<std::size_t>(v)];
            marked += (v == 0 ? "" : ", ") + ("v" + std::to_string(listed));
        }
        axes += "]\n";
        forbid += (i == 0 ? "" : ", ") + id + ": [" + marked + "]";
    }
    return "operation: Unit\naxes:\n" + axes + extraAxes
           + (legality.empty() ? "" : "rules:\n" + legality)
           + "exclusions:\n  - id: GAP-REC\n    forbid: {" + forbid
           + "}\n    category: reference_unsupported\n    reason: \"r\"\n"
             "tiers: {quick: 9, standard: 9, comprehensive: 9, full: 9}\n"
             "generation: {seed: 0, generator_version: 6}\n";
}

// One digit per axis: the position of the case's value among the marked values.
std::string positionsOf(const mr::GapCase& gapCase)
{
    std::string text;
    for(const int v : gapCase.values)
    {
        text += std::to_string(v - 1);
    }
    return text;
}

std::vector<std::string> positionsOf(const std::vector<mr::GapCase>& cases)
{
    std::vector<std::string> out;
    for(const mr::GapCase& gapCase : cases)
    {
        out.push_back(positionsOf(gapCase));
    }
    return out;
}

void expectEachBreaksOnlyTheRecord(const mr::Model& model, const std::vector<mr::GapCase>& cases)
{
    for(const mr::GapCase& gapCase : cases)
    {
        EXPECT_EQ(gapCase.gaps, std::vector<std::string>{"GAP-REC"}) << positionsOf(gapCase);
        for(const mr::ForbidRule& rule : model.rules)
        {
            if(!rule.gap)
            {
                EXPECT_FALSE(mr::ruleMatches(rule, gapCase.values))
                    << rule.id << " " << positionsOf(gapCase);
            }
        }
    }
}

} // namespace

TEST(TestModelRunnerGaps, OneTermRecordGivesOneCasePerMarkedValue)
{
    const mr::Model model = mr::parseModel(gapModelText({2}), "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    EXPECT_EQ(positionsOf(cases), (std::vector<std::string>{"0", "1"}));
    expectEachBreaksOnlyTheRecord(model, cases);
    EXPECT_TRUE(summary.empty());
}

TEST(TestModelRunnerGaps, ThreeTermRecordOrdersUncoveredPairsFirst)
{
    const mr::Model pairModel = mr::parseModel(gapModelText({3, 3}), "unit");
    std::vector<std::string> pairSummary;
    const std::vector<mr::GapCase> pairCases = mr::modelReferenceGapCases(pairModel, pairSummary);
    ASSERT_EQ(pairCases.size(), 9u);
    const std::vector<std::string> pairPositions = positionsOf(pairCases);
    EXPECT_EQ(std::vector<std::string>(pairPositions.begin(), pairPositions.begin() + 5),
              (std::vector<std::string>{"00", "10", "20", "01", "02"}));
    EXPECT_TRUE(pairSummary.empty());

    const mr::Model model = mr::parseModel(gapModelText({3, 3, 3}), "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    const std::vector<std::string> expected
        = {"000", "100", "200", "010", "020", "001", "002", "011", "012",
           "021", "022", "101", "102", "110", "120", "201", "202", "210",
           "220", "111", "112", "121", "122", "211", "212", "221", "222"};
    EXPECT_EQ(positionsOf(cases), expected);
    expectEachBreaksOnlyTheRecord(model, cases);
    EXPECT_TRUE(summary.empty());

    std::vector<std::string> again;
    EXPECT_EQ(positionsOf(mr::modelReferenceGapCases(model, again)), expected);
}

TEST(TestModelRunnerGaps, CapStopsARecordAtOneHundredCases)
{
    const mr::Model model = mr::parseModel(gapModelText({11, 11}), "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    EXPECT_EQ(cases.size(), mr::GAP_COMBINATION_CAP);
    expectEachBreaksOnlyTheRecord(model, cases);
    EXPECT_EQ(summary, std::vector<std::string>{"record GAP-REC: 100 of 121 combinations covered"});
}

TEST(TestModelRunnerGaps, IllegalExtraIsSkippedAndTakesNoCapSlot)
{
    const mr::Model model = mr::parseModel(
        gapModelText({11, 11}, "  - id: LEGAL\n    forbid: {t0: v1, t1: v2}\n"), "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    EXPECT_EQ(cases.size(), mr::GAP_COMBINATION_CAP);
    expectEachBreaksOnlyTheRecord(model, cases);
    EXPECT_EQ(
        summary,
        std::vector<std::string>{
            "record GAP-REC: 100 of 121 combinations covered; 1 skipped (break a legality rule)"});
}

TEST(TestModelRunnerGaps, UnbuildableBaseFailsByName)
{
    const mr::Model model = mr::parseModel(
        gapModelText({2, 2}, "  - id: LEGAL\n    forbid: {t0: v0, t1: v0}\n"), "unit");
    std::vector<std::string> summary;
    EXPECT_THAT(errorOf([&] { mr::modelReferenceGapCases(model, summary); }),
                AllOf(HasSubstr("GAP-REC"), HasSubstr("t0=v0,t1=v0")));
}

TEST(TestModelRunnerGaps, ValuesComeInTheOrderTheEntryListsThem)
{
    const mr::Model model
        = mr::parseModel(gapModelText({3, 3}, "", "", {{2, 0, 1}, {1, 0, 2}}), "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    EXPECT_EQ(positionsOf(cases),
              (std::vector<std::string>{"21", "01", "11", "20", "22", "00", "02", "10", "12"}));
    expectEachBreaksOnlyTheRecord(model, cases);
    EXPECT_TRUE(summary.empty());
}

TEST(TestModelRunnerGaps, ASearchFindsACaseThatOneRepairPathMisses)
{
    const std::string axis = "  - id: x\n    base: x0\n"
                             "    values: [{id: x0, usage: common}, {id: x1, usage: common}, "
                             "{id: x2, usage: common}]\n";
    const mr::Model model = mr::parseModel(gapModelText({1, 1},
                                                        "  - id: L1\n    forbid: {t0: v0, x: x0}\n"
                                                        "  - id: L2\n    forbid: {t1: v0, x: x1}\n",
                                                        axis),
                                           "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    ASSERT_EQ(cases.size(), 1u);
    EXPECT_EQ(positionsOf(cases[0]), "001");
    expectEachBreaksOnlyTheRecord(model, cases);
    EXPECT_TRUE(summary.empty());
}

TEST(TestModelRunnerGaps, MandatoryCasesOverTheCapAreKeptAndReported)
{
    const mr::Model model = mr::parseModel(gapModelText({101, 1}), "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    EXPECT_EQ(cases.size(), 101u);
    EXPECT_EQ(summary,
              std::vector<std::string>{"record GAP-REC: 101 of 101 combinations covered; the base "
                                       "and one-at-a-time cases alone are over the cap of 100"});
}

TEST(TestModelRunnerGaps, EveryUnbuildableRecordIsNamedInOneMessage)
{
    const auto axis = [](const std::string& id) {
        return "  - id: " + id
               + "\n    base: base\n"
                 "    values: [{id: base, usage: common}, {id: v0, usage: common}]\n";
    };
    const auto record = [](const std::string& id, const std::string& a, const std::string& b) {
        return "  - id: " + id + "\n    forbid: {" + a + ": v0, " + b
               + ": v0}\n    category: reference_unsupported\n    reason: \"r\"\n";
    };
    const mr::Model model = mr::parseModel(
        "operation: Unit\naxes:\n" + axis("t0") + axis("t1") + axis("t2") + axis("t3")
            + "rules:\n  - id: LEGAL-A\n    forbid: {t0: v0, t1: v0}\n"
              "  - id: LEGAL-B\n    forbid: {t2: v0, t3: v0}\n"
              "exclusions:\n"
            + record("REC-A", "t0", "t1") + record("REC-B", "t2", "t3")
            + "tiers: {quick: 9, standard: 9, comprehensive: 9, full: 9}\n"
              "generation: {seed: 0, generator_version: 6}\n",
        "unit");
    std::vector<std::string> summary;
    EXPECT_THAT(errorOf([&] { mr::modelReferenceGapCases(model, summary); }),
                AllOf(HasSubstr("REC-A: cannot build the case t0=v0,t1=v0"),
                      HasSubstr("REC-B: cannot build the case t2=v0,t3=v0")));
}

TEST(TestModelRunnerGaps, AParentOfAFixedAxisMayChangeWhileSeveralValuesHoldIt)
{
    const mr::Model model = mr::parseModel(
        R"MODEL(
operation: Unit
axes:
  - id: par
    base: A
    values: [{id: A, usage: common}, {id: B, usage: common}, {id: C, usage: common}]
  - id: child
    parent: {par: [A, B, C]}
    base: off
    values: [{id: off, usage: common}, {id: on, usage: common}]
rules:
  - id: L1
    forbid: {child: on, par: A}
  - id: L2
    forbid: {child: on, par: B}
exclusions:
  - id: GAP-REC
    forbid: {child: on}
    category: reference_unsupported
    reason: "r"
tiers: {quick: 9, standard: 9, comprehensive: 9, full: 9}
generation: {seed: 0, generator_version: 6}
)MODEL",
        "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    ASSERT_EQ(cases.size(), 1u);
    EXPECT_EQ(cases[0].values, (mr::Case{2, 1}));
}

TEST(TestModelRunnerGaps, ASearchMayChangeAnAxisAgainAndFindsAnOtherwiseHiddenParent)
{
    const mr::Model model = mr::parseModel(
        R"MODEL(
operation: Unit
axes:
  - id: g
    base: off
    values: [{id: off, usage: common}, {id: on, usage: common}]
  - id: p
    base: on
    values: [{id: on, usage: common}, {id: off, usage: common}]
  - id: x
    parent: {p: on}
    base: A
    values: [{id: A, usage: common}, {id: B, usage: common}, {id: C, usage: common}]
  - id: y
    parent: {x: [A, C]}
    base: sole
    values: [{id: sole, usage: common}]
  - id: z
    parent: {x: [A, B]}
    base: sole
    values: [{id: sole, usage: common}]
rules:
  - id: L1
    forbid: {g: on, x: C}
  - id: L2
    forbid: {g: on, y: sole}
  - id: L3
    forbid: {g: on, z: sole}
exclusions:
  - id: GAP-REC
    forbid: {g: on}
    category: reference_unsupported
    reason: "r"
tiers: {quick: 9, standard: 9, comprehensive: 9, full: 9}
generation: {seed: 0, generator_version: 6}
)MODEL",
        "unit");
    std::vector<std::string> summary;
    const std::vector<mr::GapCase> cases = mr::modelReferenceGapCases(model, summary);
    ASSERT_EQ(cases.size(), 1u);
    EXPECT_EQ(cases[0].values, (mr::Case{1, 1, mr::INACTIVE, mr::INACTIVE, mr::INACTIVE}));
}
