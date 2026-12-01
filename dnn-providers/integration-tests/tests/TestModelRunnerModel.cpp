// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <nlohmann/json.hpp>

#include "model-runner/CaseKey.hpp"
#include "model-runner/CaseScope.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/ShapeExpr.hpp"
#include "model-runner/Tiers.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

using ::testing::AllOf;
using ::testing::HasSubstr;

namespace
{

const char* const GENERATORS[] = {"plan", "poc", "random"};

// Rules, a child axis, a group, size classes, a named base, variables, tensors and bindings.
std::string modelText(const std::string& tiers
                      = "{quick: 10, standard: 20, comprehensive: 30, full: 40}")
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
tiers: )MODEL")
           + tiers + R"MODEL(
generation: {seed: 7, generator_version: 2}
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
fills:
  X: {by: kind, values: {positive: '{"kind": "free", "lo": 0.5, "hi": 1}'}}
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

    ASSERT_EQ(model.fills.size(), 1u);
    EXPECT_EQ(mr::CaseScope(model, c).binding(model.fills[0]), "null");
    c[1] = 1;
    EXPECT_EQ(nlohmann::json::parse(mr::CaseScope(model, c).binding(model.fills[0]))["lo"], 0.5);

    std::string badFill = text;
    badFill.replace(badFill.find("  X: {by: kind"), 4, "  Y:");
    EXPECT_THROW(mr::parseModel(badFill, "unit"), std::runtime_error);
    std::string notJson = text;
    notJson.replace(notJson.find("'{\"kind\""), 1, "'x");
    EXPECT_THROW(mr::parseModel(notJson, "unit"), std::runtime_error);
    std::string missingDims = text;
    missingDims.replace(missingDims.find("r1: [\"6\"], "), 11, "");
    EXPECT_THROW(mr::parseModel(missingDims, "unit"), std::runtime_error);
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
    const mr::RunSequence quick(model, {}, "quick", false, all);
    const mr::RunSequence standard(model, {}, "standard", true, all);
    EXPECT_EQ(quick.generated().begin, 0u);
    EXPECT_EQ(quick.generated().end, 10u);
    EXPECT_EQ(standard.generated().begin, 10u);
    EXPECT_EQ(standard.generated().end, 20u);
    const mr::RunSequence moved(recounted, {}, "standard", true, all);
    EXPECT_EQ(moved.generated().begin, 5u);
    EXPECT_EQ(moved.generated().end, 25u);
}

TEST(TestModelRunnerGenerators, StartAndCountSliceTheLongerList)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    mr::Selection slice;
    slice.start = 4;
    slice.count = 3;
    const mr::RunSequence sequence(model, {}, "full", false, slice);
    const std::vector<std::uint64_t> full = generate(model, "plan", 40);
    std::vector<std::uint64_t> picked;
    for(std::uint64_t j = 0; j < sequence.size(); ++j)
    {
        if(slice.selects(j))
        {
            picked.push_back(full[static_cast<std::size_t>(*sequence.generatedPosition(j))]);
        }
    }
    EXPECT_EQ(picked, (std::vector<std::uint64_t>{full[4], full[5], full[6]}));

    mr::Selection past;
    past.start = 38;
    past.count = 5;
    const mr::RunSequence longer(model, {}, "full", false, past);
    EXPECT_EQ(longer.generated().end, 43u);
    EXPECT_EQ(longer.size(), 43u);
}

TEST(TestModelRunnerGenerators, NamedBaseChangesTheListBase)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    for(const char* name : {"plan", "poc"})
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

TEST(TestModelRunnerTiers, PinsCompleteFromPlainBaseAndRunInTheirTierAndHigher)
{
    const mr::Model model = mr::parseModel(modelText(), "unit");
    const std::vector<mr::Pin> pins = mr::parsePins(model,
                                                    R"(
pins:
  - {id: P1, tier: standard, reason: r, ticket: T-1, values: {mask: present}}
  - {id: P2, tier: quick, reason: r, ticket: T-2, engines: [E1], values: {dtype: fp16}}
)",
                                                    "unit");
    ASSERT_EQ(pins.size(), 2u);
    mr::Case expected = model.baseCase();
    expected[static_cast<std::size_t>(model.axisIndex("mask"))] = 1;
    expected[static_cast<std::size_t>(model.axisIndex("mask_kind"))] = 0;
    EXPECT_EQ(pins[0].values, expected);
    EXPECT_EQ(pins[1].engines, (std::vector<std::string>{"E1"}));

    const mr::Selection all;
    auto pinIds = [&](const mr::RunSequence& s) {
        std::vector<std::string> ids;
        for(std::uint64_t j = 0; j < s.size(); ++j)
        {
            if(!s.generatedPosition(j))
            {
                ids.push_back(pins[s.pinIndex(j)].id);
            }
        }
        return ids;
    };
    EXPECT_EQ(pinIds(mr::RunSequence(model, pins, "quick", false, all)),
              (std::vector<std::string>{"P2"}));
    EXPECT_EQ(pinIds(mr::RunSequence(model, pins, "standard", false, all)),
              (std::vector<std::string>{"P1", "P2"}));
    EXPECT_EQ(pinIds(mr::RunSequence(model, pins, "full", false, all)),
              (std::vector<std::string>{"P1", "P2"}));
    EXPECT_EQ(pinIds(mr::RunSequence(model, pins, "standard", true, all)),
              (std::vector<std::string>{"P1"}));
    EXPECT_EQ(pinIds(mr::RunSequence(model, pins, "full", true, all)),
              (std::vector<std::string>{}));
    EXPECT_THROW(
        mr::parsePins(
            model,
            "pins: [{id: P, tier: quick, reason: r, ticket: t, values: {mask_kind: band}}]",
            "unit"),
        std::runtime_error);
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
    write("fingerprint.txt", mr::toHex16(mr::modelFingerprint(text)) + "\n");
    const mr::Model model = mr::loadModel(dir);
    EXPECT_NO_THROW(mr::checkFingerprint(model, dir));

    write("model.yaml", text + "# edited\n");
    EXPECT_THROW(mr::checkFingerprint(mr::loadModel(dir), dir), std::runtime_error);
    write("fingerprint.txt", mr::toHex16(mr::modelFingerprint(text + "# edited\n")));
    EXPECT_NO_THROW(mr::checkFingerprint(mr::loadModel(dir), dir));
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
                for(const mr::Binding& f : model.fills)
                {
                    ASSERT_NO_THROW(scope.binding(f)) << f.id;
                }
            }
        }
    }
}
