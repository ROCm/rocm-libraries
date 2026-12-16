// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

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
        const mr::GraphTemplate tmpl = mr::GraphTemplate::load(dir / "model.graph-template.json");
        const mr::OpHooks* hooks = mr::findOpHooks(model.operation);
        for(const char* name : {"settings_stepwise_near_base", "random"})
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

namespace
{

struct SdpaFwdGraph
{
    nlohmann::json graph;
    mr::CaseExtras extras;
};

SdpaFwdGraph sdpaFwdGraph(const std::map<std::string, std::string>& values,
                          const char* op = "sdpa_fwd")
{
    const std::filesystem::path dir = mr::modelDirectory(op);
    const mr::Model model = mr::loadModel(dir);
    mr::Case partial(model.axes.size(), mr::INACTIVE);
    for(const auto& [axisId, valueId] : values)
    {
        const int a = model.axisIndex(axisId);
        EXPECT_GE(a, 0) << axisId;
        const auto& axis = model.axes[static_cast<std::size_t>(a)];
        for(std::size_t v = 0; v < axis.values.size(); ++v)
        {
            if(axis.values[v].id == valueId)
            {
                partial[static_cast<std::size_t>(a)] = static_cast<int>(v);
            }
        }
        EXPECT_NE(partial[static_cast<std::size_t>(a)], mr::INACTIVE) << axisId << "=" << valueId;
    }
    const mr::Case c = mr::completeFromPlainBase(model, partial, "test case");
    const mr::CaseScope scope(model, c);
    SdpaFwdGraph out;
    out.extras = mr::findOpHooks(model.operation)->extras(model, scope, mr::caseKeyOf(model, c));
    out.graph = mr::GraphTemplate::load(dir / "model.graph-template.json")
                    .expand(model, scope, out.extras.bindings);
    return out;
}

const nlohmann::json& tensorWithUid(const nlohmann::json& graph, const nlohmann::json& uid)
{
    for(const nlohmann::json& t : graph["tensors"])
    {
        if(t["uid"] == uid)
        {
            return t;
        }
    }
    throw std::runtime_error("no tensor with uid " + uid.dump());
}

} // namespace

TEST(TestModelRunnerGraph, Fp8DeviceScalarDescalesAreOneElementDeviceTensors)
{
    const SdpaFwdGraph g = sdpaFwdGraph({{"dtype_q", "fp8_e4m3_fnuz"},
                                         {"dtype_o", "bf16"},
                                         {"descale_q", "device_scalar"},
                                         {"descale_k", "device_scalar"},
                                         {"descale_v", "device_scalar"}});
    const nlohmann::json& inputs = g.graph["nodes"][0]["inputs"];
    std::set<std::int64_t> uids;
    for(const char* field :
        {"descale_q_tensor_uid", "descale_k_tensor_uid", "descale_v_tensor_uid"})
    {
        SCOPED_TRACE(field);
        ASSERT_TRUE(inputs[field].is_number_integer());
        const nlohmann::json& descale = tensorWithUid(g.graph, inputs[field]);
        EXPECT_EQ(descale["dims"], nlohmann::json::array({1}));
        EXPECT_EQ(descale["data_type"], "float");
        EXPECT_FALSE(descale.contains("value"));
        EXPECT_EQ(descale["is_runtime_pass_by_value"], false);
        EXPECT_EQ(descale["virtual"], false);
        EXPECT_EQ(g.extras.inputs.count(inputs[field].get<std::int64_t>()), 1u);
        uids.insert(inputs[field].get<std::int64_t>());
    }
    EXPECT_EQ(uids.size(), 3u);
    flatbuffers::DetachedBuffer buffer;
    EXPECT_TRUE(hipdnn_integration_tests::bundle::detail::buildGraphBuffer(g.graph, buffer));
}

TEST(TestModelRunnerGraph, SharedRaggedOffsetsPairQWithOAndKWithV)
{
    const SdpaFwdGraph g = sdpaFwdGraph({{"batch_packing", "ragged_shared_offsets"},
                                         {"dim_order_q", "bshd"},
                                         {"dim_order_k", "bshd"},
                                         {"dim_order_v", "bshd"},
                                         {"dim_order_o", "bshd"}});
    const nlohmann::json& node = g.graph["nodes"][0];
    const nlohmann::json& q = tensorWithUid(g.graph, node["inputs"]["q_tensor_uid"]);
    const nlohmann::json& k = tensorWithUid(g.graph, node["inputs"]["k_tensor_uid"]);
    const nlohmann::json& v = tensorWithUid(g.graph, node["inputs"]["v_tensor_uid"]);
    const nlohmann::json& o = tensorWithUid(g.graph, node["outputs"]["o_tensor_uid"]);
    for(const nlohmann::json* t : {&q, &k, &v, &o})
    {
        ASSERT_TRUE(t->contains("ragged_offset_tensor_uid")) << (*t)["name"];
    }
    EXPECT_EQ(o["ragged_offset_tensor_uid"], q["ragged_offset_tensor_uid"]);
    EXPECT_EQ(v["ragged_offset_tensor_uid"], k["ragged_offset_tensor_uid"]);
    EXPECT_NE(q["ragged_offset_tensor_uid"], k["ragged_offset_tensor_uid"]);

    std::size_t offsetTables = 0;
    for(const nlohmann::json& t : g.graph["tensors"])
    {
        const std::string name = t["name"].get<std::string>();
        offsetTables += name.rfind("ragged_offset_", 0) == 0 ? 1 : 0;
    }
    EXPECT_EQ(offsetTables, 2u);

    // The table counts tokens; each tensor scales it by its sequence stride.
    for(const nlohmann::json* t : {&q, &k, &v, &o})
    {
        EXPECT_EQ((*t)["ragged_offset_multiplier"], (*t)["strides"][2]) << (*t)["name"];
    }
    const auto sq = q["dims"][2].get<std::int64_t>();
    const auto batch = q["dims"][0].get<std::int64_t>();
    std::vector<std::int64_t> expected;
    for(std::int64_t b = 0; b <= batch; ++b)
    {
        expected.push_back(b * sq);
    }
    const nlohmann::json& table
        = g.extras.inputs.at(q["ragged_offset_tensor_uid"].get<std::int64_t>());
    EXPECT_EQ(table["values"], nlohmann::json(expected));

    flatbuffers::DetachedBuffer buffer;
    EXPECT_TRUE(hipdnn_integration_tests::bundle::detail::buildGraphBuffer(g.graph, buffer));
}

TEST(TestModelRunnerGraph, PerTensorRaggedOffsetsKeepFourTables)
{
    const SdpaFwdGraph g = sdpaFwdGraph({{"batch_packing", "ragged"},
                                         {"dim_order_q", "bshd"},
                                         {"dim_order_k", "bshd"},
                                         {"dim_order_v", "bshd"},
                                         {"dim_order_o", "bshd"}});
    std::set<std::int64_t> tables;
    for(const nlohmann::json& t : g.graph["tensors"])
    {
        if(t.contains("ragged_offset_tensor_uid"))
        {
            EXPECT_EQ(t["ragged_offset_multiplier"], 1) << t["name"];
            tables.insert(t["ragged_offset_tensor_uid"].get<std::int64_t>());
        }
    }
    EXPECT_EQ(tables.size(), 4u);
}

TEST(TestModelRunnerGraph, SdpaBwdRaggedGraphHasNineOffsetTablesAndTheTotals)
{
    const auto raggedBwdGraph = [](const char* total) {
        return sdpaFwdGraph({{"batch_packing", "ragged"},
                             {"max_total_seq_len", total},
                             {"sequence_lengths", "variable"},
                             {"per_seq_len_q", "mixed"},
                             {"per_seq_len_kv", "mixed"},
                             {"seq_q_vs_seq_kv", "shorter"},
                             {"dim_order_q", "bshd"},
                             {"dim_order_k", "bshd"},
                             {"dim_order_v", "bshd"},
                             {"dim_order_o", "bshd"},
                             {"dim_order_do", "bshd"}},
                            "sdpa_bwd");
    };
    const SdpaFwdGraph g = raggedBwdGraph("exact");
    const nlohmann::json& node = g.graph["nodes"][0];
    const auto tensorOf = [&](const char* section, const char* field) -> const nlohmann::json& {
        return tensorWithUid(g.graph, node[section][field]);
    };
    const nlohmann::json& q = tensorOf("inputs", "q_tensor_uid");
    const nlohmann::json& k = tensorOf("inputs", "k_tensor_uid");

    std::set<std::int64_t> tables;
    std::size_t packed = 0;
    for(const nlohmann::json& t : g.graph["tensors"])
    {
        if(t.contains("ragged_offset_tensor_uid") && !t["ragged_offset_tensor_uid"].is_null())
        {
            ++packed;
            EXPECT_EQ(t["ragged_offset_multiplier"], 1) << t["name"];
            tables.insert(t["ragged_offset_tensor_uid"].get<std::int64_t>());
        }
    }
    EXPECT_EQ(packed, 9u);
    EXPECT_EQ(tables.size(), 9u);

    // The mixed lengths of batch i are max(1, S - i * S / B); query and key lengths differ.
    const auto batch = q["dims"][0].get<std::int64_t>();
    const auto sq = q["dims"][2].get<std::int64_t>();
    const auto skv = k["dims"][2].get<std::int64_t>();
    ASSERT_GE(batch, 2);
    ASSERT_NE(sq, skv);
    const auto lengthsOf = [&](std::int64_t s) {
        std::vector<std::int64_t> out;
        for(std::int64_t i = 0; i < batch; ++i)
        {
            out.push_back(std::max<std::int64_t>(1, s - (i * s) / batch));
        }
        return out;
    };
    const std::vector<std::int64_t> lenQ = lengthsOf(sq);
    const std::vector<std::int64_t> lenKv = lengthsOf(skv);
    const std::int64_t sumQ = std::accumulate(lenQ.begin(), lenQ.end(), std::int64_t{0});
    const std::int64_t sumKv = std::accumulate(lenKv.begin(), lenKv.end(), std::int64_t{0});
    ASSERT_NE(sumQ, sumKv);
    EXPECT_EQ(node["parameters"]["max_total_seq_len_q"], sumQ);
    EXPECT_EQ(node["parameters"]["max_total_seq_len_kv"], sumKv);

    // Each table holds the start of every batch in elements: the lengths of its side times the
    // sequence stride of the tensor itself.
    const auto expectTable = [&](const nlohmann::json& tensor,
                                 const std::vector<std::int64_t>& lengths) {
        std::vector<std::int64_t> expected = {0};
        for(const std::int64_t len : lengths)
        {
            expected.push_back(expected.back() + len * tensor["strides"][2].get<std::int64_t>());
        }
        EXPECT_EQ(
            g.extras.inputs.at(tensor["ragged_offset_tensor_uid"].get<std::int64_t>())["values"],
            nlohmann::json(expected))
            << tensor["name"];
    };
    expectTable(q, lenQ);
    expectTable(tensorOf("inputs", "do_tensor_uid"), lenQ);
    expectTable(tensorOf("outputs", "dq_tensor_uid"), lenQ);
    expectTable(tensorOf("inputs", "stats_tensor_uid"), lenQ);
    expectTable(k, lenKv);
    expectTable(tensorOf("inputs", "v_tensor_uid"), lenKv);
    expectTable(tensorOf("outputs", "dk_tensor_uid"), lenKv);
    expectTable(tensorOf("outputs", "dv_tensor_uid"), lenKv);

    const SdpaFwdGraph larger = raggedBwdGraph("larger");
    EXPECT_EQ(larger.graph["nodes"][0]["parameters"]["max_total_seq_len_q"], sumQ + 3);
    EXPECT_EQ(larger.graph["nodes"][0]["parameters"]["max_total_seq_len_kv"], sumKv + 3);
    const SdpaFwdGraph unset = raggedBwdGraph("unset");
    EXPECT_TRUE(unset.graph["nodes"][0]["parameters"]["max_total_seq_len_q"].is_null());
    EXPECT_TRUE(unset.graph["nodes"][0]["parameters"]["max_total_seq_len_kv"].is_null());

    flatbuffers::DetachedBuffer buffer;
    EXPECT_TRUE(hipdnn_integration_tests::bundle::detail::buildGraphBuffer(g.graph, buffer));
}

TEST(TestModelRunnerGraph, SdpaBwdSinkAndDSinkAreBoundOnlyWhenTheCaseCarriesThem)
{
    const auto nodeOf
        = [](const SdpaFwdGraph& g) -> const nlohmann::json& { return g.graph["nodes"][0]; };
    const SdpaFwdGraph absent = sdpaFwdGraph({{"attention_sinks", "absent"}}, "sdpa_bwd");
    EXPECT_TRUE(nodeOf(absent)["inputs"]["sink_token_tensor_uid"].is_null());
    EXPECT_TRUE(nodeOf(absent)["outputs"]["dsink_token_tensor_uid"].is_null());

    const SdpaFwdGraph present = sdpaFwdGraph({{"attention_sinks", "present"}}, "sdpa_bwd");
    EXPECT_EQ(nodeOf(present)["inputs"]["sink_token_tensor_uid"], 20);
    EXPECT_TRUE(nodeOf(present)["outputs"]["dsink_token_tensor_uid"].is_null());

    const SdpaFwdGraph withGradient
        = sdpaFwdGraph({{"attention_sinks", "present_with_gradient"}}, "sdpa_bwd");
    EXPECT_EQ(nodeOf(withGradient)["inputs"]["sink_token_tensor_uid"], 20);
    EXPECT_EQ(nodeOf(withGradient)["outputs"]["dsink_token_tensor_uid"], 21);
    EXPECT_EQ(tensorWithUid(withGradient.graph, 21)["dims"][1],
              tensorWithUid(withGradient.graph, 20)["dims"][1]);
    flatbuffers::DetachedBuffer buffer;
    EXPECT_TRUE(
        hipdnn_integration_tests::bundle::detail::buildGraphBuffer(withGradient.graph, buffer));
}

TEST(TestModelRunnerGraph, SdpaBwdDeterministicFlagFollowsTheAxis)
{
    const SdpaFwdGraph requested
        = sdpaFwdGraph({{"deterministic_algorithm", "requested"}}, "sdpa_bwd");
    EXPECT_EQ(requested.graph["nodes"][0]["parameters"]["is_deterministic_algorithm"], true);
    const SdpaFwdGraph notRequested
        = sdpaFwdGraph({{"deterministic_algorithm", "not_requested"}}, "sdpa_bwd");
    EXPECT_EQ(notRequested.graph["nodes"][0]["parameters"]["is_deterministic_algorithm"], false);
}

TEST(TestModelRunnerGraph, SdpaBwdSeededDropoutBindsSeedOffsetAndProbability)
{
    const SdpaFwdGraph seeded = sdpaFwdGraph({{"dropout", "philox4x32_10_no_dump"}}, "sdpa_bwd");
    const nlohmann::json& node = seeded.graph["nodes"][0];
    EXPECT_EQ(node["inputs"]["seed_tensor_uid"], 34);
    EXPECT_EQ(node["inputs"]["offset_tensor_uid"], 35);
    EXPECT_EQ(node["parameters"]["dropout_probability"], 0.1);
    EXPECT_EQ(tensorWithUid(seeded.graph, 34)["data_type"], "int64");
    EXPECT_EQ(tensorWithUid(seeded.graph, 35)["data_type"], "int64");
    EXPECT_EQ(seeded.extras.inputs.count(34), 1u);
    EXPECT_EQ(seeded.extras.inputs.count(35), 1u);

    const SdpaFwdGraph plain = sdpaFwdGraph({{"dropout", "absent"}}, "sdpa_bwd");
    const nlohmann::json& plainNode = plain.graph["nodes"][0];
    EXPECT_TRUE(plainNode["inputs"]["seed_tensor_uid"].is_null());
    EXPECT_TRUE(plainNode["inputs"]["offset_tensor_uid"].is_null());
    EXPECT_TRUE(plainNode["parameters"]["dropout_probability"].is_null());
}
