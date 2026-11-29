// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "harness/bundle/IntegrationTestBundle.hpp"
#include "model-runner/CaseScope.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/GraphTemplate.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/OpHooks.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

TEST(TestModelRunnerGraph, LiteralsBecomeJsonValues)
{
    EXPECT_EQ(mr::literalToJson("true"), nlohmann::json(true));
    EXPECT_EQ(mr::literalToJson("null"), nlohmann::json(nullptr));
    EXPECT_EQ(mr::literalToJson("0.5"), nlohmann::json(0.5));
    EXPECT_EQ(mr::literalToJson("bfloat16"), nlohmann::json("bfloat16"));
    EXPECT_EQ(mr::literalToJson("[1]"), nlohmann::json("[1]"));
}

TEST(TestModelRunnerGraph, AbsentTensorsArePrunedAndUidsResolve)
{
    const mr::Model model = mr::parseModel(R"MODEL(
operation: Unit
axes:
  - id: bias
    base: absent
    values: [{id: absent, usage: common}, {id: present, usage: common}]
data_types: {fp32: float}
tensors:
  - {id: X, uid: 3, dims: ["2"], strides: ["1"], dtype: {value: fp32}}
  - {id: B, uid: 4, when: {bias: present}, dims: ["2"], strides: ["1"], dtype: {value: fp32}}
bindings:
  flag: {by: bias, values: {present: "true"}, default: "false"}
tiers: {quick: 1, standard: 1, comprehensive: 1, full: 2}
generation: {seed: 0, generator_version: 2}
)MODEL",
                                           "unit");
    const mr::GraphTemplate tmpl(nlohmann::json::parse(R"JSON({
      "inputs": {"x": "${case.X.uid}", "b": "${case.B.uid}", "either": "${case.B.uid|X.uid}"},
      "flag": "${case.flag}",
      "extra": "${case.scale}",
      "tensors": [
        {"uid": "${case.X.uid}", "dims": "${case.X.dims}", "data_type": "${case.X.data_type}", "ref": "${case.B.ref}"},
        {"uid": "${case.B.uid}", "dims": "${case.B.dims}"}
      ]})JSON"));
    const std::map<std::string, std::string> extra = {{"scale", "0.25"}};

    const mr::Case plain = model.baseCase();
    const nlohmann::json absent = tmpl.expand(model, mr::CaseScope(model, plain), extra);
    EXPECT_EQ(absent["inputs"]["x"], 3);
    EXPECT_TRUE(absent["inputs"]["b"].is_null());
    EXPECT_EQ(absent["inputs"]["either"], 3);
    EXPECT_EQ(absent["flag"], false);
    EXPECT_EQ(absent["extra"], 0.25);
    ASSERT_EQ(absent["tensors"].size(), 1u);
    EXPECT_FALSE(absent["tensors"][0].contains("ref"));
    EXPECT_EQ(absent["tensors"][0]["data_type"], "float");

    mr::Case withBias = plain;
    withBias[0] = 1;
    const nlohmann::json present = tmpl.expand(model, mr::CaseScope(model, withBias), extra);
    EXPECT_EQ(present["inputs"]["either"], 4);
    EXPECT_EQ(present["tensors"].size(), 2u);
    EXPECT_EQ(present["tensors"][0]["ref"], 4);

    const mr::GraphTemplate unknown(nlohmann::json::parse(R"JSON({"a": "${case.nothing}"})JSON"));
    EXPECT_THROW(unknown.expand(model, mr::CaseScope(model, plain), extra), std::runtime_error);
}

TEST(TestModelRunnerGraph, QuickCasesOfEveryModelConvertToFlatbufferGraphs)
{
    for(const char* op : {"sdpa_fwd", "pointwise", "conv_fwd", "sdpa_bwd"})
    {
        const std::filesystem::path dir = mr::modelDirectory(op);
        const mr::Model model = mr::loadModel(dir);
        const mr::GraphTemplate tmpl = mr::GraphTemplate::load(dir / "graph.template.json");
        const mr::OpHooks* hooks = mr::findOpHooks(model.operation);
        for(const char* name : {"plan", "poc", "random"})
        {
            SCOPED_TRACE(std::string(op) + " " + name);
            auto generator = mr::makeGenerator(name, model, model.baseCase());
            mr::Case c;
            for(std::uint64_t i = 0; i < model.tierCounts[0]; ++i)
            {
                ASSERT_TRUE(generator->next(c));
                const mr::CaseScope scope(model, c);
                const mr::CaseExtras extras
                    = hooks != nullptr ? hooks->extras(model, scope, mr::caseKeyOf(model, c))
                                       : mr::CaseExtras{};
                const nlohmann::json graph = tmpl.expand(model, scope, extras.bindings);
                flatbuffers::DetachedBuffer buffer;
                ASSERT_TRUE(
                    hipdnn_integration_tests::bundle::detail::buildGraphBuffer(graph, buffer))
                    << mr::caseValues(model, c);
            }
        }
    }
}
