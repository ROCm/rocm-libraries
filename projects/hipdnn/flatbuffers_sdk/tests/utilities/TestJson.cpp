// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifndef HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

#include <flatbuffers/flatbuffer_builder.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/knob_value_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/Common.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/MoeGroupedMatmulAttributes.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/PointwiseAttributes.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/ReductionAttributes.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/SdpaAttributes.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/TensorAttributes.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace hipdnn_flatbuffers_sdk::data_objects;

namespace
{

void toJsonAndBackTestSuite(const hipdnn_flatbuffers_sdk::data_objects::Graph* graph,
                            const std::string& context)
{
    const nlohmann::json graphJson = *graph;

    flatbuffers::FlatBufferBuilder builder;
    const auto newGraphBuilder = hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson);
    builder.Finish(newGraphBuilder);
    auto newGraph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(builder.GetBufferPointer());

    const std::unique_ptr<GraphT> graphObject(graph->UnPack());
    const std::unique_ptr<GraphT> newGraphObject(newGraph->UnPack());
    ASSERT_NE(graphObject, nullptr) << context;
    ASSERT_NE(newGraphObject, nullptr) << context;
    EXPECT_EQ(*graphObject, *newGraphObject) << context;
}

} // namespace

TEST(TestJson, GraphUuidRoundTripsAsCanonicalString)
{
    const auto builder = hipdnn_test_sdk::utilities::createEmptyValidGraph();
    auto graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(builder.GetBufferPointer());
    const auto id
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("01234567-89AB-4DEF-8123-456789ABCDEF");
    const auto uuid = hipdnn_flatbuffers_sdk::utilities::toFlatbufferUuid(id);

    const auto graphT = std::unique_ptr<GraphT>(graph->UnPack());
    graphT->id = std::make_unique<Uuid>(uuid);
    flatbuffers::FlatBufferBuilder identifiedBuilder;
    identifiedBuilder.Finish(Graph::Pack(identifiedBuilder, graphT.get()));
    const auto* identifiedGraph = GetGraph(identifiedBuilder.GetBufferPointer());

    const nlohmann::json graphJson = *identifiedGraph;
    ASSERT_TRUE(graphJson.contains("id"));
    EXPECT_EQ(graphJson.at("id"), "01234567-89ab-4def-8123-456789abcdef");

    flatbuffers::FlatBufferBuilder roundTripBuilder;
    roundTripBuilder.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(roundTripBuilder, graphJson));
    const auto* roundTripped = GetGraph(roundTripBuilder.GetBufferPointer());
    ASSERT_NE(roundTripped->id(), nullptr);
    EXPECT_EQ(hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*roundTripped->id()), id);
}

TEST(TestJson, LegacyGraphOmitsUuidAndStillRoundTrips)
{
    const auto builder = hipdnn_test_sdk::utilities::createEmptyValidGraph();
    const auto* graph = GetGraph(builder.GetBufferPointer());
    const nlohmann::json graphJson = *graph;
    EXPECT_FALSE(graphJson.contains("id"));

    flatbuffers::FlatBufferBuilder roundTripBuilder;
    roundTripBuilder.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(roundTripBuilder, graphJson));
    EXPECT_EQ(GetGraph(roundTripBuilder.GetBufferPointer())->id(), nullptr);
}

TEST(TestJson, RejectsInvalidGraphUuid)
{
    const auto builder = hipdnn_test_sdk::utilities::createEmptyValidGraph();
    const auto* graph = GetGraph(builder.GetBufferPointer());
    auto graphJson = nlohmann::json(*graph);

    // A non-string id fails the type check; a malformed string fails parsing.
    graphJson["id"] = 42;
    flatbuffers::FlatBufferBuilder nonStringBuilder;
    EXPECT_THROW((void)hipdnn_flatbuffers_sdk::json::to<Graph>(nonStringBuilder, graphJson),
                 std::runtime_error);

    graphJson["id"] = "not-a-uuid";
    flatbuffers::FlatBufferBuilder malformedBuilder;
    EXPECT_THROW((void)hipdnn_flatbuffers_sdk::json::to<Graph>(malformedBuilder, graphJson),
                 std::invalid_argument);
}

TEST(TestJson, GraphToJsonAndBack)
{
    auto nodeAttributeValues = EnumValuesNodeAttributes();
    const auto maxEnumValue
        = static_cast<size_t>(hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MAX);
    for(size_t i = 0; i <= maxEnumValue; i++)
    {
        const auto enumValue = nodeAttributeValues[i];
        flatbuffers::FlatBufferBuilder graphBuilder;
        const hipdnn_flatbuffers_sdk::data_objects::Graph* graph = nullptr;
        std::string context;

        switch(enumValue)
        {
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::NONE:
            graphBuilder = hipdnn_test_sdk::utilities::createEmptyValidGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(empty valid graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid batchnorm inference graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::
            BatchnormInferenceAttributesVarianceExt:
            graphBuilder
                = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid batchnorm with variance inference graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormBackwardAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidBatchnormBwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid batchnorm backward graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidBatchnormFwdTrainingGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid batchnorm forward training graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createPointwiseGraph(
                hipdnn_test_sdk::utilities::PointwiseGraphSpec::fullyPopulated());
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid pointwise graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid convolution forward graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid convolution backward graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid convolution weight gradient graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MatmulAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidMatmulGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid matmul graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::SdpaAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidSdpaFwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid sdpa fprop graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::LayernormAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidLayernormFpropGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid layernorm graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::LayernormBackwardAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidLayernormBwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid layernorm backward graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid rmsnorm graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormBackwardAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid rmsnorm backward graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidBlockScaleDequantizeGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid block scale dequantize graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleQuantizeAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidBlockScaleQuantizeGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid block scale quantize graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::SdpaBackwardAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidSdpaBwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid sdpa backward graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::CustomOpAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidCustomOpGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid custom op graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ReductionAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createReductionGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid reduction graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ResampleFwdAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid resample fwd graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ResampleBwdAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(true);
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid resample bwd graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MoeGroupedMatmulAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidMoeGroupedMatmulGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid MoE grouped matmul graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MoeGroupedMatmulBwdAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidMoeGroupedMatmulBwdGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid MoE grouped matmul backward graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::GdnAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidGdnGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid GDN graph)";
            break;
        case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::KdaAttributes:
            graphBuilder = hipdnn_test_sdk::utilities::createValidKdaGraph();
            graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());
            context = "(valid KDA graph)";
            break;
        default:
            FAIL() << "Unhandled NodeAttributes enum value";
            break;
        }

        toJsonAndBackTestSuite(graph, context);
    }
}

// Each cumulative sequence length UID has its own writer and reader line, so each side is
// round-tripped alone: dropping one line must lose that side.
TEST(TestJson, SdpaCuSeqLenRoundTripsPerSide)
{
    using hipdnn_test_sdk::utilities::CuSeqLenSides;
    const std::vector<int64_t> dims = {2, 8, 16, 64};
    const std::vector<int64_t> strides = {8192, 1024, 64, 1};
    for(const auto sides : {CuSeqLenSides::Q, CuSeqLenSides::KV})
    {
        const bool qSide = sides == CuSeqLenSides::Q;
        SCOPED_TRACE(qSide ? "cu_seq_len_q" : "cu_seq_len_kv");
        const auto graphBuilder
            = hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(dims,
                                                                  strides,
                                                                  dims,
                                                                  strides,
                                                                  dims,
                                                                  strides,
                                                                  dims,
                                                                  strides,
                                                                  DataType::HALF,
                                                                  DataType::FLOAT,
                                                                  false,
                                                                  false,
                                                                  false,
                                                                  false,
                                                                  true,
                                                                  false,
                                                                  false,
                                                                  DataType::UNSET,
                                                                  sides);
        const auto* graph = GetGraph(graphBuilder.GetBufferPointer());
        const auto* sdpa = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();
        ASSERT_NE(sdpa, nullptr);
        ASSERT_EQ(sdpa->cu_seq_len_q_tensor_uid().has_value(), qSide);
        ASSERT_EQ(sdpa->cu_seq_len_kv_tensor_uid().has_value(), !qSide);

        toJsonAndBackTestSuite(graph, qSide ? "cu_seq_len_q" : "cu_seq_len_kv");
    }
}

// Graphs serialized before cu_seq_len existed omit both keys; the reader must treat them as absent.
TEST(TestJson, SdpaGraphWithoutCuSeqLenKeysStillLoads)
{
    const auto sourceBuilder = hipdnn_test_sdk::utilities::createValidSdpaFwdGraph();
    const auto* source = GetGraph(sourceBuilder.GetBufferPointer());
    nlohmann::json graphJson = *source;

    auto& inputs = graphJson.at("nodes").at(0).at("inputs");
    ASSERT_EQ(inputs.erase("cu_seq_len_q_tensor_uid"), 1U);
    ASSERT_EQ(inputs.erase("cu_seq_len_kv_tensor_uid"), 1U);

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson));
    const auto* loaded = GetGraph(builder.GetBufferPointer());

    const auto* sdpa = loaded->nodes()->Get(0)->attributes_as_SdpaAttributes();
    ASSERT_NE(sdpa, nullptr);
    EXPECT_FALSE(sdpa->cu_seq_len_q_tensor_uid().has_value());
    EXPECT_FALSE(sdpa->cu_seq_len_kv_tensor_uid().has_value());

    const auto* sourceSdpa = source->nodes()->Get(0)->attributes_as_SdpaAttributes();
    EXPECT_EQ(sdpa->q_tensor_uid(), sourceSdpa->q_tensor_uid());
    EXPECT_EQ(sdpa->o_tensor_uid(), sourceSdpa->o_tensor_uid());
}

TEST(TestJson, CustomOpDeclaredFlopsRoundTrips)
{
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidCustomOpGraph(int64_t{4096});
    const auto* graph = GetGraph(graphBuilder.GetBufferPointer());
    const nlohmann::json graphJson = *graph;
    EXPECT_EQ(graphJson.at("nodes").at(0).at("declared_flops"), 4096);

    toJsonAndBackTestSuite(graph, "(custom op with declared FLOPs)");
}

// Graphs serialized before declared_flops existed omit the key; the reader must treat it as
// absent, so the node's work stays unknown rather than failing to load.
TEST(TestJson, CustomOpGraphWithoutDeclaredFlopsKeyStillLoads)
{
    const auto sourceBuilder = hipdnn_test_sdk::utilities::createValidCustomOpGraph();
    nlohmann::json graphJson = *GetGraph(sourceBuilder.GetBufferPointer());
    ASSERT_EQ(graphJson.at("nodes").at(0).erase("declared_flops"), 1U);

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson));
    const auto* custom
        = GetGraph(builder.GetBufferPointer())->nodes()->Get(0)->attributes_as_CustomOpAttributes();
    ASSERT_NE(custom, nullptr);
    EXPECT_FALSE(custom->declared_flops().has_value());
    EXPECT_EQ(custom->custom_op_id()->str(), "my_plugin_op");
}

TEST(TestJson, GraphVersionSerializesToJson)
{
    flatbuffers::FlatBufferBuilder builder;
    const EngineApiVersion version(1, 2, 0);
    const auto graphOffset = CreateGraphDirect(builder,
                                               "graph",
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               nullptr,
                                               nullptr,
                                               flatbuffers::nullopt,
                                               false,
                                               &version);
    builder.Finish(graphOffset);

    const auto* graph = GetGraph(builder.GetBufferPointer());
    const nlohmann::json graphJson = *graph;

    ASSERT_TRUE(graphJson.contains("min_required_engine_api_version"));
    EXPECT_EQ(graphJson.at("min_required_engine_api_version"),
              nlohmann::json({{"major", 1}, {"minor", 2}, {"patch", 0}}));
}

TEST(TestJson, GraphVersionRoundTripsFromJson)
{
    const nlohmann::json graphJson
        = {{"name", "graph"},
           {"compute_data_type", DataType::FLOAT},
           {"io_data_type", DataType::FLOAT},
           {"intermediate_data_type", DataType::FLOAT},
           {"nodes", nlohmann::json::array()},
           {"tensors", nlohmann::json::array()},
           {"min_required_engine_api_version", {{"major", 1}, {"minor", 2}, {"patch", 0}}}};

    flatbuffers::FlatBufferBuilder builder;
    const auto graphOffset = hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson);
    builder.Finish(graphOffset);

    const auto* graph = GetGraph(builder.GetBufferPointer());
    const auto* version = graph->min_required_engine_api_version();
    ASSERT_NE(version, nullptr);
    EXPECT_EQ(version->major(), 1);
    EXPECT_EQ(version->minor(), 2);
    EXPECT_EQ(version->patch(), 0);

    const nlohmann::json roundTrippedJson = *graph;
    EXPECT_EQ(roundTrippedJson.at("min_required_engine_api_version"),
              graphJson.at("min_required_engine_api_version"));
}

TEST(TestJson, GraphWithoutVersionRoundTripsWithVersionAbsent)
{
    const nlohmann::json graphJson = {{"name", "graph"},
                                      {"compute_data_type", DataType::FLOAT},
                                      {"io_data_type", DataType::FLOAT},
                                      {"intermediate_data_type", DataType::FLOAT},
                                      {"nodes", nlohmann::json::array()},
                                      {"tensors", nlohmann::json::array()}};

    flatbuffers::FlatBufferBuilder builder;
    const auto graphOffset = hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson);
    builder.Finish(graphOffset);

    const auto* graph = GetGraph(builder.GetBufferPointer());
    EXPECT_EQ(graph->min_required_engine_api_version(), nullptr);

    const nlohmann::json roundTrippedJson = *graph;
    EXPECT_FALSE(roundTrippedJson.contains("min_required_engine_api_version"));
}
TEST(TestJson, MoeGroupedMatmulDefaultsRoundTrip)
{
    const auto graphBuilder
        = hipdnn_test_sdk::utilities::createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::NONE);
    const auto* graph = GetGraph(graphBuilder.GetBufferPointer());
    const nlohmann::json graphJson = *graph;
    const auto& nodeJson = graphJson.at("nodes").at(0);
    const auto& inputs = nodeJson.at("inputs");

    EXPECT_EQ(nodeJson.at("type").get<std::string>(), "MoeGroupedMatmulAttributes");
    EXPECT_EQ(nodeJson.at("mode").get<std::string>(), "none");
    EXPECT_EQ(nodeJson.at("top_k").get<int32_t>(), 0);
    EXPECT_FALSE(inputs.contains("token_index_tensor_uid"));
    EXPECT_FALSE(inputs.contains("token_ks_tensor_uid"));

    toJsonAndBackTestSuite(graph, "(MoE grouped matmul defaults)");
}

TEST(TestJson, MoeGroupedMatmulBwdRoundTrip)
{
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidMoeGroupedMatmulBwdGraph();
    const auto* graph = GetGraph(graphBuilder.GetBufferPointer());
    const nlohmann::json graphJson = *graph;
    const auto& nodeJson = graphJson.at("nodes").at(0);
    const auto& inputs = nodeJson.at("inputs");
    const auto& outputs = nodeJson.at("outputs");

    EXPECT_EQ(nodeJson.at("type").get<std::string>(), "MoeGroupedMatmulBwdAttributes");
    EXPECT_EQ(inputs.at("doutput_tensor_uid").get<int64_t>(), 1);
    EXPECT_EQ(inputs.at("token_tensor_uid").get<int64_t>(), 2);
    EXPECT_EQ(inputs.at("first_token_offset_tensor_uid").get<int64_t>(), 3);
    EXPECT_EQ(outputs.at("dweight_tensor_uid").get<int64_t>(), 4);

    toJsonAndBackTestSuite(graph, "(MoE grouped matmul backward)");
}

namespace
{

// The default backward graph with the six ALMIOPEN-3184 fields set, repacked.
flatbuffers::FlatBufferBuilder makeSdpaBwdGraphWithSinkRngDumpAndHints()
{
    const auto source = hipdnn_test_sdk::utilities::createValidSdpaBwdGraph();
    const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
    auto* attrs = graphT->nodes.at(0)->attributes.AsSdpaBackwardAttributes();
    attrs->sink_token_tensor_uid = 110;
    attrs->dsink_token_tensor_uid = 111;
    attrs->rng_dump_tensor_uid = 112;
    attrs->is_deterministic_algorithm = true;
    attrs->max_total_seq_len_q = 4096;
    attrs->max_total_seq_len_kv = 8192;

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graphT.get()));
    return builder;
}

} // namespace

TEST(TestJson, SdpaBackwardSinkRngDumpDeterministicAndSeqLenHintsRoundTrip)
{
    const auto graphBuilder = makeSdpaBwdGraphWithSinkRngDumpAndHints();
    const auto* graph = GetGraph(graphBuilder.GetBufferPointer());
    const nlohmann::json graphJson = *graph;
    const auto& nodeJson = graphJson.at("nodes").at(0);

    EXPECT_EQ(nodeJson.at("inputs").at("sink_token_tensor_uid").get<int64_t>(), 110);
    EXPECT_EQ(nodeJson.at("outputs").at("dsink_token_tensor_uid").get<int64_t>(), 111);
    EXPECT_EQ(nodeJson.at("outputs").at("rng_dump_tensor_uid").get<int64_t>(), 112);
    EXPECT_TRUE(nodeJson.at("parameters").at("is_deterministic_algorithm").get<bool>());
    EXPECT_EQ(nodeJson.at("parameters").at("max_total_seq_len_q").get<int64_t>(), 4096);
    EXPECT_EQ(nodeJson.at("parameters").at("max_total_seq_len_kv").get<int64_t>(), 8192);

    // toJsonAndBackTestSuite compares the unpacked graphs, so a dropped field fails it.
    toJsonAndBackTestSuite(graph, "(sdpa backward with sink, rng dump, deterministic, hints)");
}

TEST(TestJson, SdpaBackwardJsonWritesAllNewKeysEvenWhenUnset)
{
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidSdpaBwdGraph();
    const nlohmann::json graphJson = *GetGraph(graphBuilder.GetBufferPointer());
    const auto& nodeJson = graphJson.at("nodes").at(0);

    EXPECT_TRUE(nodeJson.at("inputs").at("sink_token_tensor_uid").is_null());
    EXPECT_TRUE(nodeJson.at("outputs").at("dsink_token_tensor_uid").is_null());
    EXPECT_TRUE(nodeJson.at("outputs").at("rng_dump_tensor_uid").is_null());
    EXPECT_FALSE(nodeJson.at("parameters").at("is_deterministic_algorithm").get<bool>());
    EXPECT_TRUE(nodeJson.at("parameters").at("max_total_seq_len_q").is_null());
    EXPECT_TRUE(nodeJson.at("parameters").at("max_total_seq_len_kv").is_null());
}

TEST(TestJson, SdpaBackwardJsonWithoutNewKeysReadsAsNullAndFalse)
{
    // A bundle JSON written before sink, rng dump, determinism and the sequence-length hints.
    const auto graphBuilder = makeSdpaBwdGraphWithSinkRngDumpAndHints();
    nlohmann::json graphJson = *GetGraph(graphBuilder.GetBufferPointer());
    auto& nodeJson = graphJson.at("nodes").at(0);
    nodeJson.at("inputs").erase("sink_token_tensor_uid");
    nodeJson.at("outputs").erase("dsink_token_tensor_uid");
    nodeJson.at("outputs").erase("rng_dump_tensor_uid");
    nodeJson.at("parameters").erase("is_deterministic_algorithm");
    nodeJson.at("parameters").erase("max_total_seq_len_q");
    nodeJson.at("parameters").erase("max_total_seq_len_kv");

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson));
    const auto* graph = GetGraph(builder.GetBufferPointer());
    const auto* attrs = graph->nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);

    EXPECT_FALSE(attrs->sink_token_tensor_uid().has_value());
    EXPECT_FALSE(attrs->dsink_token_tensor_uid().has_value());
    EXPECT_FALSE(attrs->rng_dump_tensor_uid().has_value());
    EXPECT_FALSE(attrs->is_deterministic_algorithm());
    EXPECT_FALSE(attrs->max_total_seq_len_q().has_value());
    EXPECT_FALSE(attrs->max_total_seq_len_kv().has_value());
}

TEST(TestJson, SdpaBackwardBufferWithNewFieldsUnsetReadsAsNullAndFalse)
{
    // A buffer built with none of the new fields set reads them back as null / false. This
    // checks the accessors' defaults only; it cannot detect a vtable slot shift against a buffer
    // written by an older schema.
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidSdpaBwdGraph();
    const auto* attrs = GetGraph(graphBuilder.GetBufferPointer())
                            ->nodes()
                            ->Get(0)
                            ->attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);

    EXPECT_FALSE(attrs->sink_token_tensor_uid().has_value());
    EXPECT_FALSE(attrs->dsink_token_tensor_uid().has_value());
    EXPECT_FALSE(attrs->rng_dump_tensor_uid().has_value());
    EXPECT_FALSE(attrs->is_deterministic_algorithm());
    EXPECT_FALSE(attrs->max_total_seq_len_q().has_value());
    EXPECT_FALSE(attrs->max_total_seq_len_kv().has_value());
}

// GraphToJsonAndBack covers one graph per node type; these cover the second
// GDN and KDA graphs, whose flag values differ from the first ones.
TEST(TestJson, GdnSafeGateRoundTrip)
{
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidGdnSafeGateGraph();
    toJsonAndBackTestSuite(GetGraph(graphBuilder.GetBufferPointer()), "(GDN safe-gate graph)");
}

TEST(TestJson, KdaStatePoolRoundTrip)
{
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidKdaStatePoolGraph();
    toJsonAndBackTestSuite(GetGraph(graphBuilder.GetBufferPointer()), "(KDA state-pool graph)");
}

TEST(TestJson, LinearAttentionRejectsUnknownGateDomain)
{
    const std::vector<std::pair<std::string, flatbuffers::FlatBufferBuilder>> graphs = [] {
        std::vector<std::pair<std::string, flatbuffers::FlatBufferBuilder>> result;
        result.emplace_back("GDN", hipdnn_test_sdk::utilities::createValidGdnGraph());
        result.emplace_back("KDA", hipdnn_test_sdk::utilities::createValidKdaGraph());
        return result;
    }();

    for(const auto& [op, graphBuilder] : graphs)
    {
        const nlohmann::json validJson = *GetGraph(graphBuilder.GetBufferPointer());
        for(const nlohmann::json& gateDomain : {nlohmann::json("lin"),
                                                nlohmann::json("log "),
                                                nlohmann::json("exp"),
                                                nlohmann::json(1)})
        {
            nlohmann::json graphJson = validJson;
            graphJson.at("nodes").at(0).at("attributes")["gate_domain"] = gateDomain;
            flatbuffers::FlatBufferBuilder builder;
            EXPECT_THROW((void)hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson),
                         std::runtime_error)
                << op << " gate_domain " << gateDomain.dump();
        }
    }
}

TEST(TestJson, LinearAttentionReadsGateDomainIgnoringAsciiCase)
{
    using namespace hipdnn_test_sdk::utilities;
    const auto readGateDomain
        = [](const flatbuffers::FlatBufferBuilder& graphBuilder, const char* token) {
              nlohmann::json graphJson = *GetGraph(graphBuilder.GetBufferPointer());
              graphJson.at("nodes").at(0).at("attributes")["gate_domain"] = token;
              flatbuffers::FlatBufferBuilder decoded;
              decoded.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(decoded, graphJson));
              const auto* node = GetGraph(decoded.GetBufferPointer())->nodes()->Get(0);
              if(const auto* gdn = node->attributes_as_GdnAttributes())
              {
                  return gdn->gate_domain();
              }
              return node->attributes_as_KdaAttributes()->gate_domain();
          };

    const auto gdnBuilder = createValidGdnGraph();
    const auto kdaBuilder = createValidKdaGraph();
    for(const auto& [token, expected] :
        {std::pair<const char*, GateDomain>{"LOG", GateDomain::LOG},
         std::pair<const char*, GateDomain>{"Linear", GateDomain::LINEAR}})
    {
        SCOPED_TRACE(token);
        EXPECT_EQ(readGateDomain(gdnBuilder, token), expected) << "GDN";
        EXPECT_EQ(readGateDomain(kdaBuilder, token), expected) << "KDA";
    }
}

namespace
{

void vectorTestSuite(const std::vector<int>& vec, const std::string& context)
{
    nlohmann::json vecJson = vec;
    ASSERT_EQ(vec.size(), vecJson.size()) << context;
    for(size_t i = 0; i < vec.size(); i++)
    {
        EXPECT_EQ(vec[i], vecJson[i].get<int>()) << context;
    }
    EXPECT_EQ(vec, vecJson.get<std::vector<int>>()) << context;
}

template <class T>
void enumTestSuite(T value, const std::string& stringRep, const std::string& context)
{
    const auto jsonStringRep = "\"" + stringRep + "\"";
    const nlohmann::json jsonValue = value;
    EXPECT_EQ(value, jsonValue.get<T>()) << context;
    EXPECT_EQ(jsonValue.dump(), std::string{jsonStringRep}) << context;
    EXPECT_EQ(nlohmann::json(stringRep).get<T>(), value) << context;
}

} // namespace

TEST(TestJson, FromVector)
{
    vectorTestSuite({0, 1, 2, 3, 4}, "(filled vector)");
    vectorTestSuite({}, "(empty vector)");
}

TEST(TestJson, Enum)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    enumTestSuite(DataType::FLOAT, "float", "(hipdnn_flatbuffers_sdk::data_objects::DataType)");
    enumTestSuite(NodeAttributes::BatchnormInferenceAttributes,
                  "BatchnormInferenceAttributes",
                  "(for hipdnn_flatbuffers_sdk::data_objects::NodeAttributes)");
}

TEST(TestJson, FlatbufferStringToJson)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto strOffset = builder.CreateString("hello_world");
    const auto svOffset = CreateStringValue(builder, strOffset);
    builder.Finish(svOffset);

    auto sv = flatbuffers::GetRoot<StringValue>(builder.GetBufferPointer());

    nlohmann::json j;
    flatbuffers::to_json(j, sv->value());
    EXPECT_TRUE(j.is_string());
    EXPECT_EQ(j.get<std::string>(), "hello_world");
}

TEST(TestJson, FlatbufferStringToJsonImplicit)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto strOffset = builder.CreateString("implicit_test");
    const auto svOffset = CreateStringValue(builder, strOffset);
    builder.Finish(svOffset);

    auto sv = flatbuffers::GetRoot<StringValue>(builder.GetBufferPointer());

    const nlohmann::json j = sv->value();
    EXPECT_TRUE(j.is_string());
    EXPECT_EQ(j.get<std::string>(), "implicit_test");
}

TEST(TestJson, FlatbufferNullStringToJson)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto svOffset = CreateStringValue(builder);
    builder.Finish(svOffset);

    auto sv = flatbuffers::GetRoot<StringValue>(builder.GetBufferPointer());

    nlohmann::json j = "should_be_replaced";
    flatbuffers::to_json(j, sv->value());
    EXPECT_TRUE(j.is_string()) << "null flatbuffer string should leave json unchanged";
    EXPECT_EQ(j.get<std::string>(), "should_be_replaced");
}

TEST(TestJson, FlatbufferEmptyStringToJson)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto strOffset = builder.CreateString("");
    const auto svOffset = CreateStringValue(builder, strOffset);
    builder.Finish(svOffset);

    auto sv = flatbuffers::GetRoot<StringValue>(builder.GetBufferPointer());

    nlohmann::json j;
    flatbuffers::to_json(j, sv->value());
    EXPECT_TRUE(j.is_string());
    EXPECT_EQ(j.get<std::string>(), "");
}

TEST(TestJson, FlatbufferStringVectorToJson)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<flatbuffers::String>> stringOffsets;
    stringOffsets.push_back(builder.CreateString("alpha"));
    stringOffsets.push_back(builder.CreateString("beta"));
    stringOffsets.push_back(builder.CreateString("gamma"));
    const auto vecOffset = builder.CreateVector(stringOffsets);

    const auto scOffset = CreateStringConstraint(builder, 100, vecOffset);
    builder.Finish(scOffset);

    auto sc = flatbuffers::GetRoot<StringConstraint>(builder.GetBufferPointer());

    nlohmann::json j;
    flatbuffers::to_json(j, sc->valid_values());
    ASSERT_TRUE(j.is_array());
    ASSERT_EQ(j.size(), 3u);
    EXPECT_EQ(j[0].get<std::string>(), "alpha");
    EXPECT_EQ(j[1].get<std::string>(), "beta");
    EXPECT_EQ(j[2].get<std::string>(), "gamma");
}

TEST(TestJson, FlatbufferEmptyStringVectorToJson)
{
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<flatbuffers::Offset<flatbuffers::String>> emptyOffsets;
    const auto vecOffset = builder.CreateVector(emptyOffsets);

    const auto scOffset = CreateStringConstraint(builder, 0, vecOffset);
    builder.Finish(scOffset);

    auto sc = flatbuffers::GetRoot<StringConstraint>(builder.GetBufferPointer());

    nlohmann::json j;
    flatbuffers::to_json(j, sc->valid_values());
    ASSERT_TRUE(j.is_array());
    EXPECT_EQ(j.size(), 0u);
}

TEST(TestJson, FlatbufferNullStringVectorToJson)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto scOffset = CreateStringConstraint(builder);
    builder.Finish(scOffset);

    auto sc = flatbuffers::GetRoot<StringConstraint>(builder.GetBufferPointer());

    nlohmann::json j;
    flatbuffers::to_json(j, sc->valid_values());
    ASSERT_TRUE(j.is_array());
    EXPECT_EQ(j.size(), 0u);
}

TEST(TestJson, TensorAttributesBoolValueRoundTrip)
{
    for(const bool boolVal : {true, false})
    {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> dims = {1};
        const std::vector<int64_t> strides = {1};
        const BoolValue value(boolVal);
        const auto valueOffset = builder.CreateStruct(value).Union();
        const auto attrOffset = CreateTensorAttributesDirect(builder,
                                                             /*uid*/ 7,
                                                             /*name*/ "boolean_attr",
                                                             DataType::BOOLEAN,
                                                             &strides,
                                                             &dims,
                                                             /*virtual*/ false,
                                                             TensorValue::BoolValue,
                                                             valueOffset);
        builder.Finish(attrOffset);

        auto* attr = flatbuffers::GetRoot<TensorAttributes>(builder.GetBufferPointer());

        const nlohmann::json attrJson = *attr;

        EXPECT_EQ(attrJson.at("value_type").get<TensorValue>(), TensorValue::BoolValue);
        EXPECT_EQ(attrJson.at("value").get<bool>(), boolVal);

        flatbuffers::FlatBufferBuilder roundTripBuilder;
        const auto newAttrOffset
            = hipdnn_flatbuffers_sdk::json::to<TensorAttributes>(roundTripBuilder, attrJson);
        roundTripBuilder.Finish(newAttrOffset);

        auto* newAttr = flatbuffers::GetRoot<TensorAttributes>(roundTripBuilder.GetBufferPointer());

        ASSERT_EQ(newAttr->value_type(), TensorValue::BoolValue);
        ASSERT_NE(newAttr->value_as_BoolValue(), nullptr);
        EXPECT_EQ(newAttr->value_as_BoolValue()->value(), boolVal);
    }
}

TEST(TestJson, TensorAttributesRaggedOffsetAndAlignmentRoundTrip)
{
    const int64_t uid = 5;
    const int64_t raggedOffsetUid = 42;
    const int64_t alignment = 128;
    const int64_t raggedOffsetMultiplier = 512;
    const std::vector<int64_t> dims = {4, 8, 1, 1};
    const std::vector<int64_t> strides = {8, 1, 1, 1};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset
        = CreateTensorAttributesDirect(builder,
                                       uid,
                                       "ragged_primary",
                                       DataType::FLOAT,
                                       &strides,
                                       &dims,
                                       /*virtual*/ false,
                                       TensorValue::NONE,
                                       /*value*/ 0,
                                       false,
                                       flatbuffers::Optional<int64_t>(raggedOffsetUid),
                                       alignment,
                                       raggedOffsetMultiplier);
    builder.Finish(attrOffset);

    auto* attr = flatbuffers::GetRoot<TensorAttributes>(builder.GetBufferPointer());

    // Verify fields before JSON round-trip
    ASSERT_TRUE(attr->ragged_offset_tensor_uid().has_value());
    EXPECT_EQ(attr->ragged_offset_tensor_uid().value(), raggedOffsetUid);
    EXPECT_EQ(attr->alignment(), alignment);
    EXPECT_EQ(attr->ragged_offset_multiplier(), raggedOffsetMultiplier);

    // JSON round-trip
    const nlohmann::json attrJson = *attr;
    EXPECT_EQ(attrJson.at("ragged_offset_tensor_uid").get<int64_t>(), raggedOffsetUid);
    EXPECT_EQ(attrJson.at("alignment").get<int64_t>(), alignment);
    EXPECT_EQ(attrJson.at("ragged_offset_multiplier").get<int64_t>(), raggedOffsetMultiplier);

    flatbuffers::FlatBufferBuilder roundTripBuilder;
    const auto newAttrOffset
        = hipdnn_flatbuffers_sdk::json::to<TensorAttributes>(roundTripBuilder, attrJson);
    roundTripBuilder.Finish(newAttrOffset);

    auto* newAttr = flatbuffers::GetRoot<TensorAttributes>(roundTripBuilder.GetBufferPointer());
    ASSERT_TRUE(newAttr->ragged_offset_tensor_uid().has_value());
    EXPECT_EQ(newAttr->ragged_offset_tensor_uid().value(), raggedOffsetUid);
    EXPECT_EQ(newAttr->alignment(), alignment);
    EXPECT_EQ(newAttr->ragged_offset_multiplier(), raggedOffsetMultiplier);
}

// A JSON entry omitting ragged_offset_multiplier deserializes to the schema default (1),
// keeping legacy graphs byte-identical.
TEST(TestJson, TensorAttributesOmittedRaggedOffsetMultiplierDefaultsToOne)
{
    const nlohmann::json attrJson = {{"uid", 7},
                                     {"name", "legacy"},
                                     {"data_type", DataType::FLOAT},
                                     {"dims", std::vector<int64_t>{4, 8, 1, 1}},
                                     {"strides", std::vector<int64_t>{8, 1, 1, 1}},
                                     {"virtual", false}};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = hipdnn_flatbuffers_sdk::json::to<TensorAttributes>(builder, attrJson);
    builder.Finish(attrOffset);

    auto* attr = flatbuffers::GetRoot<TensorAttributes>(builder.GetBufferPointer());
    EXPECT_EQ(attr->ragged_offset_multiplier(), 1);
}

TEST(TestJson, TensorAttributesDefaultAlignmentAndNoRaggedOffset)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const std::vector<int64_t> strides = {1, 1, 1, 1};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = CreateTensorAttributesDirect(
        builder, 1, "plain", DataType::FLOAT, &strides, &dims, false);
    builder.Finish(attrOffset);

    auto* attr = flatbuffers::GetRoot<TensorAttributes>(builder.GetBufferPointer());
    EXPECT_FALSE(attr->ragged_offset_tensor_uid().has_value());
    EXPECT_EQ(attr->alignment(), 16);

    const nlohmann::json attrJson = *attr;
    EXPECT_FALSE(attrJson.contains("ragged_offset_tensor_uid"));
    EXPECT_EQ(attrJson.at("alignment").get<int64_t>(), 16);
}

TEST(TestJson, TensorAttributesLegacyJsonMissingAlignmentDefaultsTo16)
{
    // Simulate legacy JSON that lacks the alignment and ragged_offset_tensor_uid fields
    const nlohmann::json legacyJson = {{"uid", 1},
                                       {"name", "legacy"},
                                       {"data_type", DataType::FLOAT},
                                       {"dims", std::vector<int64_t>{1, 1, 1, 1}},
                                       {"strides", std::vector<int64_t>{1, 1, 1, 1}},
                                       {"virtual", false}};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = hipdnn_flatbuffers_sdk::json::to<TensorAttributes>(builder, legacyJson);
    builder.Finish(attrOffset);

    auto* attr = flatbuffers::GetRoot<TensorAttributes>(builder.GetBufferPointer());
    EXPECT_FALSE(attr->ragged_offset_tensor_uid().has_value());
    EXPECT_EQ(attr->alignment(), 16);
}

TEST(TestJson, TensorAttributesRuntimePassByValueRoundTrips)
{
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<int64_t> dims = {1};
    const std::vector<int64_t> strides = {1};
    const auto attrOffset = CreateTensorAttributesDirect(builder,
                                                         /*uid*/ 7,
                                                         /*name*/ "runtime_scalar",
                                                         DataType::FLOAT,
                                                         &strides,
                                                         &dims,
                                                         /*virtual*/ false,
                                                         TensorValue::NONE,
                                                         0,
                                                         /*is_runtime_pass_by_value*/ true);
    builder.Finish(attrOffset);

    const auto* attr = flatbuffers::GetRoot<TensorAttributes>(builder.GetBufferPointer());
    const nlohmann::json attrJson = *attr;
    ASSERT_TRUE(attrJson.at("is_runtime_pass_by_value").get<bool>());

    flatbuffers::FlatBufferBuilder roundTripBuilder;
    const auto newAttrOffset
        = hipdnn_flatbuffers_sdk::json::to<TensorAttributes>(roundTripBuilder, attrJson);
    roundTripBuilder.Finish(newAttrOffset);

    const auto* newAttr
        = flatbuffers::GetRoot<TensorAttributes>(roundTripBuilder.GetBufferPointer());
    EXPECT_TRUE(newAttr->is_runtime_pass_by_value());
}

TEST(TestJson, TensorAttributesWithoutRuntimePassByValueDefaultsFalse)
{
    const nlohmann::json attrJson = {{"uid", 7},
                                     {"name", "legacy_tensor"},
                                     {"data_type", DataType::FLOAT},
                                     {"strides", {1}},
                                     {"dims", {1}},
                                     {"virtual", false}};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = hipdnn_flatbuffers_sdk::json::to<TensorAttributes>(builder, attrJson);
    builder.Finish(attrOffset);

    const auto* attr = flatbuffers::GetRoot<TensorAttributes>(builder.GetBufferPointer());
    EXPECT_FALSE(attr->is_runtime_pass_by_value());
}

namespace
{
void expectRequiredNodeGroups(const flatbuffers::FlatBufferBuilder& graphBuilder,
                              NodeAttributes nodeType,
                              std::initializer_list<const char*> requiredGroups)
{
    const nlohmann::json graph = *GetGraph(graphBuilder.GetBufferPointer());
    const auto& node = graph.at("nodes").at(0);
    SCOPED_TRACE(node.at("type").dump());

    flatbuffers::FlatBufferBuilder controlBuilder;
    controlBuilder.Finish(hipdnn_flatbuffers_sdk::json::to<Node>(controlBuilder, node));
    EXPECT_EQ(flatbuffers::GetRoot<Node>(controlBuilder.GetBufferPointer())->attributes_type(),
              nodeType);
    for(const auto* group : requiredGroups)
    {
        SCOPED_TRACE(group);
        auto missingGroup = node;
        ASSERT_EQ(missingGroup.erase(group), 1u);
        flatbuffers::FlatBufferBuilder builder;
        try
        {
            (void)hipdnn_flatbuffers_sdk::json::to<Node>(builder, missingGroup);
            ADD_FAILURE() << "Missing required group did not throw";
        }
        catch(const nlohmann::json::out_of_range& error)
        {
            EXPECT_EQ(error.id, 403);
            EXPECT_NE(std::string{error.what()}.find(group), std::string::npos);
        }
    }
}

template <class Enum>
void expectStrictEnum(Enum value, const char* token)
{
    SCOPED_TRACE(token);
    EXPECT_EQ(nlohmann::json(value), token);
    EXPECT_EQ(nlohmann::json(token).get<Enum>(), value);
    const std::array<nlohmann::json, 4> invalid = {"unknown", 0, false, nullptr};
    for(const auto& invalidValue : invalid)
    {
        SCOPED_TRACE(invalidValue.dump());
        EXPECT_THROW((void)invalidValue.get<Enum>(), std::invalid_argument);
    }
}
} // namespace

TEST(TestJson, ConvolutionReadersRequireInputsOutputsAndParameters)
{
    using namespace hipdnn_test_sdk::utilities;
    const std::initializer_list<const char*> groups = {"inputs", "outputs", "parameters"};
    expectRequiredNodeGroups(
        createValidConvFwdGraph(), NodeAttributes::ConvolutionFwdAttributes, groups);
    expectRequiredNodeGroups(
        createValidConvBwdGraph(), NodeAttributes::ConvolutionBwdAttributes, groups);
    expectRequiredNodeGroups(
        createValidConvWrwGraph(), NodeAttributes::ConvolutionWrwAttributes, groups);
}

TEST(TestJson, InferenceNormalizationAndBlockScaleReadersRequireInputsAndOutputs)
{
    using namespace hipdnn_test_sdk::utilities;
    const std::initializer_list<const char*> groups = {"inputs", "outputs"};
    expectRequiredNodeGroups(
        createValidBatchnormInferenceGraph(), NodeAttributes::BatchnormInferenceAttributes, groups);
    expectRequiredNodeGroups(createValidBatchnormWithVarianceInferenceGraph(),
                             NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                             groups);
    expectRequiredNodeGroups(createValidRMSNormGraph(), NodeAttributes::RMSNormAttributes, groups);
    expectRequiredNodeGroups(createValidBlockScaleDequantizeGraph(),
                             NodeAttributes::BlockScaleDequantizeAttributes,
                             groups);
    expectRequiredNodeGroups(
        createValidBlockScaleQuantizeGraph(), NodeAttributes::BlockScaleQuantizeAttributes, groups);
}

TEST(TestJson, GraphEnumsKeepWireTokensAndRejectUnmappedValues)
{
    expectStrictEnum(DataType::UNSET, "unset");
    expectStrictEnum(TensorValue::NONE, "NONE");
    expectStrictEnum(NodeAttributes::NONE, "");
    expectStrictEnum(ConvMode::UNSET, "UNSET");
    enumTestSuite(ConvMode::CONVOLUTION, "CONVOLUTION", "convolution");
    enumTestSuite(ConvMode::CROSS_CORRELATION, "CROSS_CORRELATION", "cross correlation");
    expectStrictEnum(ResampleMode::NOT_SET, "not_set");
    expectStrictEnum(PaddingMode::PADDING_NOT_SET, "padding_not_set");
    expectStrictEnum(GateDomain::LOG, "log");
    expectStrictEnum(PointwiseMode::MIN_OP, "min_op");
    enumTestSuite(PointwiseMode::MAX_OP, "max_op", "pointwise maximum");
    expectStrictEnum(ReductionMode::MIN_OP, "min");
    enumTestSuite(ReductionMode::MAX_OP, "max", "reduction maximum");
    expectStrictEnum(DiagonalAlignment::TOP_LEFT, "TOP_LEFT");
    expectStrictEnum(AttentionImplementation::AUTO, "AUTO");
    expectStrictEnum(MoeGroupedMatmulMode::NONE, "none");
}

TEST(TestJson, EnumReadersMatchNamesIgnoringAsciiCase)
{
    EXPECT_EQ(nlohmann::json("UNSET").get<DataType>(), DataType::UNSET);
    EXPECT_EQ(nlohmann::json("Unset").get<DataType>(), DataType::UNSET);
    EXPECT_EQ(nlohmann::json("HALF").get<DataType>(), DataType::HALF);
    EXPECT_EQ(nlohmann::json("unset").get<ConvMode>(), ConvMode::UNSET);
    EXPECT_EQ(nlohmann::json("top_left").get<DiagonalAlignment>(), DiagonalAlignment::TOP_LEFT);

    // The writer keeps the table spelling whatever spelling was read.
    const auto readUppercase = nlohmann::json("UNSET").get<DataType>();
    EXPECT_EQ(nlohmann::json(readUppercase), "unset");

    for(const char* nearMiss : {"unset ", "un_set", "\xC3\x9Anset"})
    {
        SCOPED_TRACE(nearMiss);
        EXPECT_THROW((void)nlohmann::json(nearMiss).get<DataType>(), std::invalid_argument);
    }
}

TEST(TestJson, EnumJsonNameTablesAreUniqueIgnoringAsciiCase)
{
    using hipdnn_flatbuffers_sdk::json::detail::namesUniqueIgnoringAsciiCase;
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(DataTypeJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(TensorValueJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(ResampleModeJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(PaddingModeJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(GateDomainJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(NodeAttributesJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(ConvModeJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(MoeGroupedMatmulModeJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(PointwiseModeJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(ReductionModeJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(DiagonalAlignmentJsonNames));
    EXPECT_TRUE(namesUniqueIgnoringAsciiCase(AttentionImplementationJsonNames));

    EXPECT_FALSE(namesUniqueIgnoringAsciiCase<DataType>(
        {{DataType::HALF, "half"}, {DataType::FLOAT, "HALF"}}));
}

// Published SDPA graphs spell mma_core_mode in upper case.
TEST(TestJson, SdpaGraphReadsUppercaseMmaCoreMode)
{
    const auto sourceBuilder = hipdnn_test_sdk::utilities::createValidSdpaFwdGraph();
    nlohmann::json graphJson = *GetGraph(sourceBuilder.GetBufferPointer());

    for(const auto& [token, expected] : {std::pair<const char*, DataType>{"UNSET", DataType::UNSET},
                                         std::pair<const char*, DataType>{"HALF", DataType::HALF}})
    {
        SCOPED_TRACE(token);
        graphJson.at("nodes").at(0).at("attributes")["mma_core_mode"] = token;

        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson));
        const auto* sdpa
            = GetGraph(builder.GetBufferPointer())->nodes()->Get(0)->attributes_as_SdpaAttributes();
        ASSERT_NE(sdpa, nullptr);
        EXPECT_EQ(sdpa->mma_core_mode(), expected);
    }
}

TEST(TestJson, NormalizationPhasesKeepWireEncodingAndRejectInvalidValues)
{
    using namespace hipdnn_test_sdk::utilities;
    const auto rmsBuilder = createValidRMSNormGraph();
    const nlohmann::json rmsGraph = *GetGraph(rmsBuilder.GetBufferPointer());
    auto rmsNode = rmsGraph.at("nodes").at(0);
    const auto layerBuilder = createValidLayernormFpropGraph();
    const nlohmann::json layerGraph = *GetGraph(layerBuilder.GetBufferPointer());
    auto layerNode = layerGraph.at("nodes").at(0);

    const auto decode = [](const nlohmann::json& node, flatbuffers::FlatBufferBuilder& builder) {
        builder.Finish(hipdnn_flatbuffers_sdk::json::to<Node>(builder, node));
        return flatbuffers::GetRoot<Node>(builder.GetBufferPointer());
    };

    for(const auto phase : EnumValuesNormFwdPhase())
    {
        SCOPED_TRACE(EnumNameNormFwdPhase(phase));
        rmsNode["forward_phase"] = EnumNameNormFwdPhase(phase);
        layerNode["forward_phase"] = static_cast<int>(phase);
        flatbuffers::FlatBufferBuilder rmsDecoded;
        flatbuffers::FlatBufferBuilder layerDecoded;
        const auto* rms = decode(rmsNode, rmsDecoded)->attributes_as_RMSNormAttributes();
        const auto* layer = decode(layerNode, layerDecoded)->attributes_as_LayernormAttributes();
        ASSERT_NE(rms, nullptr);
        ASSERT_NE(layer, nullptr);
        EXPECT_EQ(rms->forward_phase(), phase);
        EXPECT_EQ(layer->forward_phase(), phase);
        const nlohmann::json rmsJson = *rms;
        const nlohmann::json layerJson = *layer;
        if(phase == NormFwdPhase::NOT_SET)
        {
            EXPECT_FALSE(rmsJson.contains("forward_phase"));
        }
        else
        {
            EXPECT_EQ(rmsJson.at("forward_phase"), EnumNameNormFwdPhase(phase));
        }
        EXPECT_EQ(layerJson.at("forward_phase"), static_cast<int>(phase));
    }

    rmsNode.erase("forward_phase");
    layerNode.erase("forward_phase");
    flatbuffers::FlatBufferBuilder rmsDefault;
    flatbuffers::FlatBufferBuilder layerDefault;
    EXPECT_EQ(decode(rmsNode, rmsDefault)->attributes_as_RMSNormAttributes()->forward_phase(),
              NormFwdPhase::NOT_SET);
    EXPECT_EQ(decode(layerNode, layerDefault)->attributes_as_LayernormAttributes()->forward_phase(),
              NormFwdPhase::NOT_SET);

    const std::array<nlohmann::json, 4> invalidRms = {"unknown", 1, true, nullptr};
    for(const auto& phase : invalidRms)
    {
        SCOPED_TRACE(phase.dump());
        rmsNode["forward_phase"] = phase;
        flatbuffers::FlatBufferBuilder builder;
        EXPECT_THROW((void)decode(rmsNode, builder), std::invalid_argument);
    }
    const std::array<nlohmann::json, 7> invalidLayer
        = {"INFERENCE", -1, 3, 256, 1.0, false, nullptr};
    for(const auto& phase : invalidLayer)
    {
        SCOPED_TRACE(phase.dump());
        layerNode["forward_phase"] = phase;
        flatbuffers::FlatBufferBuilder builder;
        EXPECT_THROW((void)decode(layerNode, builder), std::invalid_argument);
    }
}

TEST(TestJson, RMSNormForwardPhaseReadsIgnoringAsciiCase)
{
    const auto rmsBuilder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const nlohmann::json rmsGraph = *GetGraph(rmsBuilder.GetBufferPointer());
    auto rmsNode = rmsGraph.at("nodes").at(0);

    const auto decodePhase = [&rmsNode](const std::string& token) {
        rmsNode["forward_phase"] = token;
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::json::to<Node>(builder, rmsNode));
        return flatbuffers::GetRoot<Node>(builder.GetBufferPointer())
            ->attributes_as_RMSNormAttributes()
            ->forward_phase();
    };

    for(const auto phase : EnumValuesNormFwdPhase())
    {
        if(phase == NormFwdPhase::NOT_SET)
        {
            continue;
        }
        const std::string upper = EnumNameNormFwdPhase(phase);
        std::string lower = upper;
        for(auto& c : lower)
        {
            c = hipdnn_flatbuffers_sdk::json::detail::toLowerAscii(c);
        }
        SCOPED_TRACE(upper);
        EXPECT_EQ(decodePhase(upper), phase);
        EXPECT_EQ(decodePhase(lower), phase);
        EXPECT_THROW((void)decodePhase(upper + " "), std::invalid_argument);
    }
}

TEST(TestJson, LayernormForwardPhaseReadsUnsignedIntegers)
{
    using Json = nlohmann::json;
    using namespace hipdnn_test_sdk::utilities;
    const auto layerBuilder = createValidLayernormFpropGraph();
    const Json layerGraph = *GetGraph(layerBuilder.GetBufferPointer());
    auto layerNode = layerGraph.at("nodes").at(0);

    const auto decode = [](const Json& node, flatbuffers::FlatBufferBuilder& builder) {
        builder.Finish(hipdnn_flatbuffers_sdk::json::to<Node>(builder, node));
        return flatbuffers::GetRoot<Node>(builder.GetBufferPointer())
            ->attributes_as_LayernormAttributes();
    };

    const std::array<std::pair<const char*, NormFwdPhase>, 3> validTexts
        = {{{"0", NormFwdPhase::NOT_SET},
            {"1", NormFwdPhase::INFERENCE},
            {"2", NormFwdPhase::TRAINING}}};
    for(const auto& [text, expected] : validTexts)
    {
        SCOPED_TRACE(text);
        const auto phase = Json::parse(text);
        ASSERT_TRUE(phase.is_number_unsigned());
        layerNode["forward_phase"] = phase;
        flatbuffers::FlatBufferBuilder builder;
        const auto* layer = decode(layerNode, builder);
        ASSERT_NE(layer, nullptr);
        EXPECT_EQ(layer->forward_phase(), expected);
    }

    for(const auto expected : EnumValuesNormFwdPhase())
    {
        SCOPED_TRACE(EnumNameNormFwdPhase(expected));
        const Json phase = static_cast<uint64_t>(expected);
        ASSERT_TRUE(phase.is_number_unsigned());
        layerNode["forward_phase"] = phase;
        flatbuffers::FlatBufferBuilder builder;
        const auto* layer = decode(layerNode, builder);
        ASSERT_NE(layer, nullptr);
        EXPECT_EQ(layer->forward_phase(), expected);
    }

    constexpr auto INT64_MAX_VALUE = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    constexpr auto UINT64_MAX_VALUE = std::numeric_limits<uint64_t>::max();
    const std::array<Json, 6> outOfRangeUnsigned = {Json(static_cast<uint64_t>(3)),
                                                    Json(static_cast<uint64_t>(256)),
                                                    Json(INT64_MAX_VALUE),
                                                    Json(INT64_MAX_VALUE + 1),
                                                    Json(UINT64_MAX_VALUE),
                                                    Json::parse("9223372036854775808")};
    for(const auto& phase : outOfRangeUnsigned)
    {
        SCOPED_TRACE(phase.dump());
        ASSERT_TRUE(phase.is_number_unsigned());
        layerNode["forward_phase"] = phase;
        flatbuffers::FlatBufferBuilder builder;
        EXPECT_THROW((void)decode(layerNode, builder), std::invalid_argument);
    }

    const auto beyondUint64 = Json::parse("18446744073709551616");
    ASSERT_FALSE(beyondUint64.is_number_integer());
    layerNode["forward_phase"] = beyondUint64;
    flatbuffers::FlatBufferBuilder beyondBuilder;
    EXPECT_THROW((void)decode(layerNode, beyondBuilder), std::invalid_argument);
}

TEST(TestJson, GraphVersionRequiresAllThreeUint32ComponentsAndNonzeroMajor)
{
    using Json = nlohmann::json;
    constexpr auto VERSION_KEY = "min_required_engine_api_version";
    constexpr auto MAX_COMPONENT = std::numeric_limits<uint32_t>::max();
    const auto source = hipdnn_test_sdk::utilities::createEmptyValidGraph();
    Json graphJson = *GetGraph(source.GetBufferPointer());
    const Json valid = {{"major", 1}, {"minor", 0}, {"patch", 0}};
    const auto decode = [&graphJson](const Json& stamp, flatbuffers::FlatBufferBuilder& builder) {
        graphJson[VERSION_KEY] = stamp;
        builder.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graphJson));
        return GetGraph(builder.GetBufferPointer())->min_required_engine_api_version();
    };

    const Json unsignedStamp
        = {{"major", MAX_COMPONENT}, {"minor", MAX_COMPONENT}, {"patch", MAX_COMPONENT}};
    flatbuffers::FlatBufferBuilder unsignedBuilder;
    const auto* version = decode(unsignedStamp, unsignedBuilder);
    ASSERT_NE(version, nullptr);
    EXPECT_EQ(version->major(), MAX_COMPONENT);
    EXPECT_EQ(version->minor(), MAX_COMPONENT);
    EXPECT_EQ(version->patch(), MAX_COMPONENT);

    for(const auto* key : {"major", "minor", "patch"})
    {
        SCOPED_TRACE(key);
        auto missing = valid;
        ASSERT_EQ(missing.erase(key), 1u);
        flatbuffers::FlatBufferBuilder missingBuilder;
        EXPECT_THROW((void)decode(missing, missingBuilder), Json::out_of_range);
        const std::array<Json, 6> malformed
            = {-1, 1.5, 1.0, false, "1", static_cast<uint64_t>(MAX_COMPONENT) + 1};
        for(const auto& value : malformed)
        {
            SCOPED_TRACE(value.dump());
            auto stamp = valid;
            stamp[key] = value;
            flatbuffers::FlatBufferBuilder builder;
            EXPECT_THROW((void)decode(stamp, builder), std::invalid_argument);
        }
    }
    auto zeroMajor = valid;
    zeroMajor["major"] = 0;
    flatbuffers::FlatBufferBuilder zeroBuilder;
    EXPECT_THROW((void)decode(zeroMajor, zeroBuilder), std::invalid_argument);
    for(const auto& nonObject : {Json{}, Json::array({1, 0, 0}), Json("1.0.0")})
    {
        SCOPED_TRACE(nonObject.dump());
        flatbuffers::FlatBufferBuilder builder;
        EXPECT_THROW((void)decode(nonObject, builder), Json::type_error);
    }
}

TEST(TestJson, GraphNamesAndCustomOpIdPreserveCountedBytes)
{
    using Json = nlohmann::json;
    const auto source = hipdnn_test_sdk::utilities::createValidCustomOpGraph();
    auto native = UnPackGraph(source.GetBufferPointer());
    const std::string graphName{"g\0raph\0", 7};
    const std::string nodeName{"n\0ode\0", 6};
    const std::string tensorName{"t\0ensor\0", 8};
    const std::string opId{"\0op.id\0", 7};
    native->name = graphName;
    native->nodes.at(0)->name = nodeName;
    native->nodes.at(0)->attributes.AsCustomOpAttributes()->custom_op_id = opId;
    native->tensors.at(0)->name = tensorName;
    native->tensors.at(1)->name = tensorName;
    native->tensors.at(1)->value.Set(Float32Value(0.25f));
    flatbuffers::FlatBufferBuilder binary;
    binary.Finish(Graph::Pack(binary, native.get()));
    const Json encoded = *GetGraph(binary.GetBufferPointer());
    EXPECT_EQ(encoded.at("name").dump(), R"("g\u0000raph\u0000")");
    EXPECT_EQ(encoded.at("nodes").at(0).at("name").dump(), R"("n\u0000ode\u0000")");
    EXPECT_EQ(encoded.at("tensors").at(0).at("name").dump(), R"("t\u0000ensor\u0000")");
    EXPECT_EQ(encoded.at("tensors").at(1).at("name").dump(), R"("t\u0000ensor\u0000")");
    EXPECT_EQ(encoded.at("nodes").at(0).at("custom_op_id").dump(), R"("\u0000op.id\u0000")");

    const auto input = Json::parse(encoded.dump());
    flatbuffers::FlatBufferBuilder decoded;
    decoded.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(decoded, input));
    const auto restored = UnPackGraph(decoded.GetBufferPointer());
    EXPECT_EQ(restored->name, graphName);
    EXPECT_EQ(restored->nodes.at(0)->name, nodeName);
    EXPECT_EQ(restored->nodes.at(0)->attributes.AsCustomOpAttributes()->custom_op_id, opId);
    EXPECT_EQ(restored->tensors.at(0)->name, tensorName);
    EXPECT_EQ(restored->tensors.at(1)->name, tensorName);
}

TEST(TestJson, AbsentGraphNodeAndTensorNamesEncodeAsEmptyStrings)
{
    const auto source = hipdnn_test_sdk::utilities::createValidCustomOpGraph();
    auto native = UnPackGraph(source.GetBufferPointer());
    native->name.clear();
    native->nodes.at(0)->name.clear();
    native->tensors.at(0)->name.clear();
    flatbuffers::FlatBufferBuilder binary;
    binary.Finish(Graph::Pack(binary, native.get()));
    const auto input = nlohmann::json(*GetGraph(binary.GetBufferPointer()));
    EXPECT_EQ(input.at("name"), "");
    EXPECT_EQ(input.at("nodes").at(0).at("name"), "");
    EXPECT_EQ(input.at("tensors").at(0).at("name"), "");

    flatbuffers::FlatBufferBuilder decoded;
    decoded.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(decoded, input));
    const auto restored = UnPackGraph(decoded.GetBufferPointer());
    EXPECT_TRUE(restored->name.empty());
    EXPECT_TRUE(restored->nodes.at(0)->name.empty());
    EXPECT_TRUE(restored->tensors.at(0)->name.empty());
}

TEST(TestJson, GraphNodeAndTensorNamesAreRequiredKeys)
{
    using Json = nlohmann::json;
    const auto source = hipdnn_test_sdk::utilities::createValidCustomOpGraph();
    const Json valid = *GetGraph(source.GetBufferPointer());
    {
        flatbuffers::FlatBufferBuilder control;
        EXPECT_NO_THROW(control.Finish(hipdnn_flatbuffers_sdk::json::to<Graph>(control, valid)));
    }

    for(const char* pointer : {"", "/nodes/0", "/tensors/0"})
    {
        SCOPED_TRACE(pointer);
        auto graph = valid;
        ASSERT_EQ(graph[Json::json_pointer(pointer)].erase("name"), 1u);
        flatbuffers::FlatBufferBuilder builder;
        EXPECT_THROW((void)hipdnn_flatbuffers_sdk::json::to<Graph>(builder, graph),
                     Json::out_of_range);
    }
}

TEST(TestJson, CustomOpIdMustBePresentAndNonempty)
{
    using Json = nlohmann::json;
    const auto source = hipdnn_test_sdk::utilities::createValidCustomOpGraph();
    const Json graph = *GetGraph(source.GetBufferPointer());
    auto node = graph.at("nodes").at(0);
    ASSERT_EQ(node.erase("custom_op_id"), 1u);
    flatbuffers::FlatBufferBuilder missing;
    EXPECT_THROW((void)hipdnn_flatbuffers_sdk::json::to<Node>(missing, node), Json::out_of_range);
    node["custom_op_id"] = "";
    flatbuffers::FlatBufferBuilder empty;
    EXPECT_THROW((void)hipdnn_flatbuffers_sdk::json::to<Node>(empty, node), std::invalid_argument);

    for(const char* id : {static_cast<const char*>(nullptr), ""})
    {
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(CreateCustomOpAttributesDirect(builder, id));
        const auto* attributes
            = flatbuffers::GetRoot<CustomOpAttributes>(builder.GetBufferPointer());
        EXPECT_THROW((void)Json(*attributes), std::invalid_argument);
    }
}

#endif // HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB
