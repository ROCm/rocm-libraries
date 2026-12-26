// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "../LastErrorTestUtils.hpp"
#include "FlatbufferTestUtils.hpp"
#include "FlatbufferUtilities.hpp"
#include "HipdnnException.hpp"
#include "ScopedBackendDescriptor.hpp"
#include "TestMacros.hpp"
#include "descriptors/GraphDescriptor.hpp"
#include "hipdnn_backend.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

using namespace hipdnn_backend;
using hipdnn_backend::test_utilities::ScopedBackendDescriptor;

class TestGraphDescriptor : public ::testing::Test
{
public:
    static flatbuffers::FlatBufferBuilder createValidGraph()
    {
        return test_utilities::createValidGraph();
    }

    static std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT>
        unpack(const GraphDescriptor& descriptor)
    {
        const auto serialized = descriptor.getSerializedGraph();
        return hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
            static_cast<const uint8_t*>(serialized.ptr));
    }

    static void setHandle(GraphDescriptor& descriptor)
    {
        auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
        descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                HIPDNN_TYPE_HANDLE,
                                1,
                                static_cast<const void*>(&handle));
    }

    static void verifyGraph(const hipdnn_flatbuffers_sdk::data_objects::GraphT& graph)
    {
        EXPECT_EQ(graph.name, "test");
        EXPECT_EQ(graph.compute_data_type, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
        EXPECT_EQ(graph.intermediate_data_type,
                  hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
        EXPECT_EQ(graph.io_data_type, hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16);
        EXPECT_EQ(graph.tensors.size(), 3);
        EXPECT_EQ(graph.nodes.size(), 1);
    }
};

TEST_F(TestGraphDescriptor, SerializeDeserializeGraph)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                            HIPDNN_TYPE_HANDLE,
                            1,
                            static_cast<const void*>(&handle));
    descriptor.finalize();

    const auto output = descriptor.getSerializedGraph();
    flatbuffers::Verifier verifier(static_cast<const uint8_t*>(output.ptr), output.size);
    ASSERT_TRUE(verifier.VerifyBuffer<hipdnn_flatbuffers_sdk::data_objects::Graph>());

    const auto graph = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
        static_cast<const uint8_t*>(output.ptr));
    ASSERT_NE(graph, nullptr);
    verifyGraph(*graph);
}

TEST_F(TestGraphDescriptor, DeserializeGraphExtractsAttributes)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    // Verify graph-level attributes were correctly extracted from the FlatBuffer
    hipdnnDataType_t computeType{};
    int64_t count = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_COMPUTE_DATA_TYPE_EXT,
                                            HIPDNN_TYPE_DATA_TYPE,
                                            1,
                                            &count,
                                            &computeType));
    EXPECT_EQ(computeType, HIPDNN_DATA_FLOAT);

    hipdnnDataType_t intermediateType{};
    count = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_INTERMEDIATE_DATA_TYPE_EXT,
                                            HIPDNN_TYPE_DATA_TYPE,
                                            1,
                                            &count,
                                            &intermediateType));
    EXPECT_EQ(intermediateType, HIPDNN_DATA_HALF);

    hipdnnDataType_t ioType{};
    count = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(
        HIPDNN_ATTR_OPERATIONGRAPH_IO_DATA_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &count, &ioType));
    EXPECT_EQ(ioType, HIPDNN_DATA_BFLOAT16);

    std::array<char, 64> name{};
    count = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_NAME_EXT,
                                            HIPDNN_TYPE_CHAR,
                                            static_cast<int64_t>(name.size()),
                                            &count,
                                            name.data()));
    EXPECT_STREQ(name.data(), "test");

    int64_t opsCount = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(
        HIPDNN_ATTR_OPERATIONGRAPH_OPS, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 0, &opsCount, nullptr));
    EXPECT_EQ(opsCount, 1);
}

TEST_F(TestGraphDescriptor, WillCorrectlySetGraph)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    ASSERT_NO_THROW(descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size()));

    // Finalize requires a handle
    ASSERT_THROW_HIPDNN_STATUS(descriptor.finalize(), HIPDNN_STATUS_BAD_PARAM);

    auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    ASSERT_NO_THROW(descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                            HIPDNN_TYPE_HANDLE,
                                            1,
                                            static_cast<const void*>(&handle)));

    ASSERT_NO_THROW(descriptor.finalize());
}

TEST_F(TestGraphDescriptor, SetOperationsRejectsNegativeCountAndKeepsOperations)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    ASSERT_NO_THROW(descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size()));

    std::array<hipdnnBackendDescriptor_t, 1> ops = {nullptr};
    ASSERT_THROW_HIPDNN_STATUS(descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_OPS,
                                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                       -1,
                                                       static_cast<const void*>(ops.data())),
                               HIPDNN_STATUS_BAD_PARAM);

    int64_t opsCount = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(
        HIPDNN_ATTR_OPERATIONGRAPH_OPS, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 0, &opsCount, nullptr));
    EXPECT_EQ(opsCount, 1);
}

TEST_F(TestGraphDescriptor, WillCorrectlySetGraphReverseOrder)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    ASSERT_NO_THROW(descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                            HIPDNN_TYPE_HANDLE,
                                            1,
                                            static_cast<const void*>(&handle)));

    ASSERT_THROW_HIPDNN_STATUS(descriptor.finalize(), HIPDNN_STATUS_BAD_PARAM);

    ASSERT_NO_THROW(descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size()));
    ASSERT_NO_THROW(descriptor.finalize());
}

TEST_F(TestGraphDescriptor, WillFailToSetInvalidGraph)
{
    GraphDescriptor descriptor;
    ASSERT_THROW_HIPDNN_STATUS(descriptor.deserializeGraph(nullptr, 0),
                               HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestGraphDescriptor, FinalizeFailInvalidGraph)
{
    GraphDescriptor descriptor;
    ASSERT_THROW_HIPDNN_STATUS(descriptor.finalize(), HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestGraphDescriptor, GetAttributeWorksOnDeserializedUnfinalizedGraph)
{
    auto builder = createValidGraph();
    const auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    // Querying OPS on a deserialized graph returns the number of unpacked nodes
    int64_t elementCount = -1;
    ASSERT_NO_THROW(descriptor.getAttribute(
        HIPDNN_ATTR_OPERATIONGRAPH_OPS, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 0, &elementCount, nullptr));
    EXPECT_EQ(elementCount, 1);

    // Query compute data type without finalization - should succeed
    int64_t computeCount = 0;
    hipdnnDataType_t computeDt = HIPDNN_DATA_HALF;
    ASSERT_NO_THROW(descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_COMPUTE_DATA_TYPE_EXT,
                                            HIPDNN_TYPE_DATA_TYPE,
                                            1,
                                            &computeCount,
                                            &computeDt));
    EXPECT_EQ(computeDt, HIPDNN_DATA_FLOAT);
}

TEST_F(TestGraphDescriptor, GetAttributeUnsupportedReturnsNotSupported)
{
    auto builder = createValidGraph();
    const auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    // getAttribute with an unsupported attribute name does not require finalization
    int64_t elementCount = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        descriptor.getAttribute(
            HIPDNN_ATTR_ENGINEHEUR_MODE, HIPDNN_TYPE_DATA_TYPE, 0, &elementCount, nullptr),
        HIPDNN_STATUS_NOT_SUPPORTED);
}

TEST_F(TestGraphDescriptor, SetAttributeReturnsNotSupported)
{
    GraphDescriptor descriptor;
    ASSERT_THROW_HIPDNN_STATUS(
        descriptor.setAttribute(HIPDNN_ATTR_ENGINEHEUR_MODE, HIPDNN_TYPE_DATA_TYPE, 0, nullptr),
        HIPDNN_STATUS_NOT_SUPPORTED);
}

TEST_F(TestGraphDescriptor, EmptyGraphDeserializesButFailsToFinalize)
{
    auto builder = test_utilities::createEmptyGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    ASSERT_NO_THROW(descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size()));

    auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    ASSERT_NO_THROW(descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                            HIPDNN_TYPE_HANDLE,
                                            1,
                                            static_cast<const void*>(&handle)));

    // Finalize fails because the empty graph has no operations
    ASSERT_THROW_HIPDNN_STATUS(descriptor.finalize(), HIPDNN_STATUS_BAD_PARAM);

    // Serialization still works (not gated by finalize)
    descriptor.buildSerializedGraph();
    const auto data = descriptor.getSerializedGraph();
    flatbuffers::Verifier verifier(static_cast<const uint8_t*>(data.ptr), data.size);
    ASSERT_TRUE(verifier.VerifyBuffer<hipdnn_flatbuffers_sdk::data_objects::Graph>());
}

TEST_F(TestGraphDescriptor, GetSerializedGraphWithoutPopulationThrows)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    // getSerializedGraph requires the buffer to be populated by finalize() or
    // buildSerializedGraph(). Without either call, the getter throws.
    ASSERT_THROW_HIPDNN_STATUS(descriptor.getSerializedGraph(), HIPDNN_STATUS_BAD_PARAM);
}

// API entry logging prints a descriptor with toString(), so it runs while another thread
// serializes the same graph. The race itself is visible only in a ThreadSanitizer build.
TEST_F(TestGraphDescriptor, ToStringDuringConcurrentSerialization)
{
    auto builder = createValidGraph();
    const auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    const std::string before = descriptor.toString();
    EXPECT_NE(before.find("serializedGraphSize=0}"), std::string::npos) << before;

    std::string during;
    std::thread printer([&]() { during = descriptor.toString(); });
    std::thread serializer([&]() { descriptor.buildSerializedGraph(); });
    printer.join();
    serializer.join();

    const std::string after = descriptor.toString();
    EXPECT_NE(after.find("serializedGraphSize="
                         + std::to_string(descriptor.getSerializedGraph().size) + "}"),
              std::string::npos)
        << after;
    EXPECT_TRUE(during == before || during == after) << during;
}

TEST_F(TestGraphDescriptor, GetSerializedGraphEmptyOperationsThrows)
{
    const GraphDescriptor descriptor;
    ASSERT_THROW_HIPDNN_STATUS(descriptor.getSerializedGraph(), HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestGraphDescriptor, JsonRoundTripViaDescriptorApi)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    // Deserialize from binary into first descriptor
    GraphDescriptor descriptor1;
    descriptor1.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    // Build the serialized buffer and get JSON
    descriptor1.buildSerializedGraph();
    const auto jsonStr = descriptor1.getSerializedJsonGraph();
    ASSERT_FALSE(jsonStr.empty());

    // Verify JSON is valid
    const auto parsed = nlohmann::json::parse(jsonStr);
    EXPECT_TRUE(parsed.contains("name"));
    EXPECT_TRUE(parsed.contains("compute_data_type"));
    EXPECT_TRUE(parsed.contains("nodes"));
    EXPECT_TRUE(parsed.contains("tensors"));

    // Round-trip: create a new descriptor from the JSON
    GraphDescriptor descriptor2;
    ASSERT_NO_THROW(
        GraphDescriptor::createFromJsonGraph(descriptor2, jsonStr.c_str(), jsonStr.size()));

    // Both descriptors should produce equivalent serialized graphs
    descriptor2.buildSerializedGraph();
    const auto binary1 = descriptor1.getSerializedGraph();
    const auto binary2 = descriptor2.getSerializedGraph();

    const auto graph1 = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
        static_cast<const uint8_t*>(binary1.ptr));
    const auto graph2 = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
        static_cast<const uint8_t*>(binary2.ptr));

    EXPECT_EQ(*graph1, *graph2);
}

TEST_F(TestGraphDescriptor, JsonRoundTripPreservesMinimumApiVersionAndRuntimePassByValue)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const auto builder = createValidGraph();
    const auto* graph = GetGraph(builder.GetBufferPointer());
    const auto graphT = std::unique_ptr<GraphT>(graph->UnPack());
    ASSERT_NE(graphT, nullptr);
    ASSERT_FALSE(graphT->tensors.empty());

    graphT->tensors.front()->is_runtime_pass_by_value = true;
    graphT->min_required_engine_api_version = std::make_unique<EngineApiVersion>(1, 2, 0);

    flatbuffers::FlatBufferBuilder versionedBuilder;
    versionedBuilder.Finish(Graph::Pack(versionedBuilder, graphT.get()));

    GraphDescriptor original;
    original.deserializeGraph(versionedBuilder.GetBufferPointer(), versionedBuilder.GetSize());
    original.buildSerializedGraph();

    const auto jsonStr = original.getSerializedJsonGraph();
    const auto parsed = nlohmann::json::parse(jsonStr);
    EXPECT_EQ(parsed.at("min_required_engine_api_version"),
              nlohmann::json({{"major", 1}, {"minor", 2}, {"patch", 0}}));

    GraphDescriptor roundTripped;
    ASSERT_NO_THROW(
        GraphDescriptor::createFromJsonGraph(roundTripped, jsonStr.c_str(), jsonStr.size()));
    roundTripped.buildSerializedGraph();

    const auto binary = roundTripped.getSerializedGraph();
    const auto restored = UnPackGraph(static_cast<const uint8_t*>(binary.ptr));
    ASSERT_NE(restored, nullptr);
    ASSERT_NE(restored->min_required_engine_api_version, nullptr);
    EXPECT_EQ(restored->min_required_engine_api_version->major(), 1);
    EXPECT_EQ(restored->min_required_engine_api_version->minor(), 2);
    EXPECT_EQ(restored->min_required_engine_api_version->patch(), 0);
    ASSERT_FALSE(restored->tensors.empty());
    EXPECT_TRUE(restored->tensors.front()->is_runtime_pass_by_value);
}

TEST_F(TestGraphDescriptor, JsonSerializationEmitsOverrideShapeTrue)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    bool overrideShapeEnabled = true;
    ASSERT_NO_THROW(
        descriptor.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                HIPDNN_TYPE_BOOLEAN,
                                1,
                                &overrideShapeEnabled));

    descriptor.buildSerializedGraph();
    const auto jsonStr = descriptor.getSerializedJsonGraph();
    const auto parsed = nlohmann::json::parse(jsonStr);

    ASSERT_TRUE(parsed.contains("is_override_shape_enabled"));
    EXPECT_TRUE(parsed.at("is_override_shape_enabled").get<bool>());
}

TEST_F(TestGraphDescriptor, JsonRoundTripPreservesOverrideShapeTrue)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor original;
    original.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    bool overrideShapeEnabled = true;
    ASSERT_NO_THROW(original.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                          HIPDNN_TYPE_BOOLEAN,
                                          1,
                                          &overrideShapeEnabled));

    original.buildSerializedGraph();
    const auto jsonStr = original.getSerializedJsonGraph();

    GraphDescriptor roundTripped;
    ASSERT_NO_THROW(
        GraphDescriptor::createFromJsonGraph(roundTripped, jsonStr.c_str(), jsonStr.size()));

    bool output = false;
    int64_t count = 0;
    ASSERT_NO_THROW(
        roundTripped.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                  HIPDNN_TYPE_BOOLEAN,
                                  1,
                                  &count,
                                  &output));
    EXPECT_EQ(count, 1);
    EXPECT_TRUE(output);
}

TEST_F(TestGraphDescriptor, JsonMissingOverrideShapeFieldDefaultsFalse)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    descriptor.buildSerializedGraph();

    auto parsed = nlohmann::json::parse(descriptor.getSerializedJsonGraph());
    parsed.erase("is_override_shape_enabled");
    const auto jsonStr = parsed.dump();

    GraphDescriptor fromJson;
    ASSERT_NO_THROW(
        GraphDescriptor::createFromJsonGraph(fromJson, jsonStr.c_str(), jsonStr.size()));

    bool output = true;
    int64_t count = 0;
    ASSERT_NO_THROW(fromJson.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                          HIPDNN_TYPE_BOOLEAN,
                                          1,
                                          &count,
                                          &output));
    EXPECT_EQ(count, 1);
    EXPECT_FALSE(output);
}

// ============================================================================
// JSON C API error-path tests
// ============================================================================

TEST_F(TestGraphDescriptor, JsonSerializeNullDescriptor)
{
    size_t size = 0;
    const auto status = hipdnnBackendGetSerializedJsonGraph_ext(nullptr, 0, &size, nullptr);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestGraphDescriptor, JsonSerializeNullSize)
{
    // Create a valid descriptor through the binary C API
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, serializedGraph.data(), serializedGraph.size());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);
    const ScopedBackendDescriptor desc(rawDesc);

    status = hipdnnBackendGetSerializedJsonGraph_ext(desc.get(), 0, nullptr, nullptr);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestGraphDescriptor, JsonSerializeInsufficientBuffer)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, serializedGraph.data(), serializedGraph.size());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);
    const ScopedBackendDescriptor desc(rawDesc);

    // Query the required size
    size_t requiredSize = 0;
    status = hipdnnBackendGetSerializedJsonGraph_ext(desc.get(), 0, &requiredSize, nullptr);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_GT(requiredSize, 0u);

    // Provide a buffer that is 1 byte too small
    std::vector<char> buffer(requiredSize - 1);
    size_t returnedSize = 0;
    status = hipdnnBackendGetSerializedJsonGraph_ext(
        desc.get(), buffer.size(), &returnedSize, buffer.data());
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT);
}

TEST_F(TestGraphDescriptor, JsonSerializeOversizedBuffer)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, serializedGraph.data(), serializedGraph.size());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);
    const ScopedBackendDescriptor desc(rawDesc);

    // Query the required size
    size_t requiredSize = 0;
    status = hipdnnBackendGetSerializedJsonGraph_ext(desc.get(), 0, &requiredSize, nullptr);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_GT(requiredSize, 0u);

    // Provide an oversized buffer (larger than required)
    std::vector<char> buffer(requiredSize + 64);
    size_t returnedSize = 0;
    status = hipdnnBackendGetSerializedJsonGraph_ext(
        desc.get(), buffer.size(), &returnedSize, buffer.data());
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(returnedSize, requiredSize);

    // Verify the JSON content is valid
    const auto parsed = nlohmann::json::parse(buffer.data());
    EXPECT_TRUE(parsed.contains("name"));
}

TEST_F(TestGraphDescriptor, JsonDeserializeNullInput)
{
    hipdnnBackendDescriptor_t desc = nullptr;
    const auto status = hipdnnBackendCreateAndDeserializeJsonGraph_ext(&desc, nullptr, 1);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestGraphDescriptor, JsonDeserializeNullDescriptor)
{
    const auto status = hipdnnBackendCreateAndDeserializeJsonGraph_ext(nullptr, "{}", 2);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestGraphDescriptor, JsonDeserializeEmptySize)
{
    hipdnnBackendDescriptor_t desc = nullptr;
    const auto status = hipdnnBackendCreateAndDeserializeJsonGraph_ext(&desc, "{}", 0);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestGraphDescriptor, JsonDeserializeNonGraphJson)
{
    hipdnnBackendDescriptor_t desc = nullptr;
    const std::string json = R"({"foo": "bar", "baz": 42})";
    const auto status
        = hipdnnBackendCreateAndDeserializeJsonGraph_ext(&desc, json.c_str(), json.size() + 1);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
    EXPECT_EQ(desc, nullptr);
}

TEST_F(TestGraphDescriptor, JsonRoundTripViaApi)
{
    // Create a valid graph descriptor via the binary C API
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc1 = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc1, serializedGraph.data(), serializedGraph.size());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc1, nullptr);
    const ScopedBackendDescriptor scopedDesc1(rawDesc1);

    // Serialize to JSON via C API: first query the size
    size_t jsonSize = 0;
    status = hipdnnBackendGetSerializedJsonGraph_ext(scopedDesc1.get(), 0, &jsonSize, nullptr);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_GT(jsonSize, 0u);

    // Then retrieve the JSON data
    std::vector<char> jsonBuffer(jsonSize);
    size_t returnedSize = 0;
    status = hipdnnBackendGetSerializedJsonGraph_ext(
        scopedDesc1.get(), jsonBuffer.size(), &returnedSize, jsonBuffer.data());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Deserialize from JSON via C API
    hipdnnBackendDescriptor_t rawDesc2 = nullptr;
    status = hipdnnBackendCreateAndDeserializeJsonGraph_ext(
        &rawDesc2, jsonBuffer.data(), std::strlen(jsonBuffer.data()));
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc2, nullptr);
    const ScopedBackendDescriptor scopedDesc2(rawDesc2);

    // Verify the round-tripped graph matches by extracting binary from both
    const auto graphDesc1 = scopedDesc1.get()->asDescriptor<GraphDescriptor>();
    const auto graphDesc2 = scopedDesc2.get()->asDescriptor<GraphDescriptor>();

    // desc1 buffer was populated by the GetSerializedJsonGraph call above.
    // desc2 needs explicit buildSerializedGraph() since it was only deserialized.
    graphDesc2->buildSerializedGraph();

    const auto binary1 = graphDesc1->getSerializedGraph();
    const auto binary2 = graphDesc2->getSerializedGraph();

    const auto graph1 = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
        static_cast<const uint8_t*>(binary1.ptr));
    const auto graph2 = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
        static_cast<const uint8_t*>(binary2.ptr));

    EXPECT_EQ(*graph1, *graph2);
}

TEST_F(TestGraphDescriptor, DeserializeInvalidatesSerializedBuffer)
{
    // Build graph A with name "graphA"
    flatbuffers::FlatBufferBuilder builderA;
    const std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        emptyTensorsA;
    const std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> emptyNodesA;
    const auto graphA = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builderA,
        "graphA",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &emptyTensorsA,
        &emptyNodesA);
    builderA.Finish(graphA);
    auto serializedA = builderA.Release();

    // Deserialize graph A
    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedA.data(), serializedA.size());

    // Verify graph A name via getAttribute
    std::array<char, 64> nameBuffer{};
    int64_t count = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_NAME_EXT,
                                            HIPDNN_TYPE_CHAR,
                                            static_cast<int64_t>(nameBuffer.size()),
                                            &count,
                                            nameBuffer.data()));
    EXPECT_EQ(std::string(nameBuffer.data()), "graphA");

    // Build graph B with name "graphB"
    flatbuffers::FlatBufferBuilder builderB;
    const std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        emptyTensorsB;
    const std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> emptyNodesB;
    const auto graphB = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builderB,
        "graphB",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &emptyTensorsB,
        &emptyNodesB);
    builderB.Finish(graphB);
    auto serializedB = builderB.Release();

    // Deserialize graph B (should replace graph A's data)
    descriptor.deserializeGraph(serializedB.data(), serializedB.size());

    // Verify the name reflects graph B, not stale graph A
    nameBuffer.fill(0);
    count = 0;
    ASSERT_NO_THROW(descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_NAME_EXT,
                                            HIPDNN_TYPE_CHAR,
                                            static_cast<int64_t>(nameBuffer.size()),
                                            &count,
                                            nameBuffer.data()));
    EXPECT_EQ(std::string(nameBuffer.data()), "graphB");
}

TEST_F(TestGraphDescriptor, DeserializeFailsAfterFinalizeAndPreservesIdentity)
{
    auto builder = createValidGraph();
    auto serialized = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serialized.data(), serialized.size());
    setHandle(descriptor);
    descriptor.finalize();
    const auto original = unpack(descriptor);
    ASSERT_NE(original->id, nullptr);
    const auto originalId = hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*original->id);

    ASSERT_THROW_HIPDNN_STATUS(descriptor.deserializeGraph(serialized.data(), serialized.size()),
                               HIPDNN_STATUS_NOT_INITIALIZED);
    EXPECT_TRUE(descriptor.isFinalized());
    const auto preserved = unpack(descriptor);
    ASSERT_NE(preserved->id, nullptr);
    EXPECT_EQ(hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*preserved->id), originalId);
}

// ============================================================================
// Binary/JSON serialization error-path tests
// ============================================================================

TEST_F(TestGraphDescriptor, BinarySerializeNullDescriptor)
{
    size_t size = 0;
    const auto status = hipdnnBackendGetSerializedBinaryGraph_ext(nullptr, 0, &size, nullptr);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestGraphDescriptor, BinarySerializeNullSize)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, serializedGraph.data(), serializedGraph.size());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);
    const ScopedBackendDescriptor desc(rawDesc);

    status = hipdnnBackendGetSerializedBinaryGraph_ext(desc.get(), 0, nullptr, nullptr);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestGraphDescriptor, BinarySerializeEmptyGraph)
{
    // Create a graph descriptor with no operations via the C API
    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateDescriptor(HIPDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &rawDesc);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);
    const ScopedBackendDescriptor desc(rawDesc);

    // Serializing a graph with no operations produces a valid (empty) FlatBuffer.
    // finalize() is the gate that enforces non-empty operations for execution.
    size_t size = 0;
    status = hipdnnBackendGetSerializedBinaryGraph_ext(desc.get(), 0, &size, nullptr);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);
    EXPECT_GT(size, 0u);
}

TEST_F(TestGraphDescriptor, JsonSerializeEmptyGraph)
{
    // Create a graph descriptor with no operations via the C API
    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateDescriptor(HIPDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &rawDesc);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);
    const ScopedBackendDescriptor desc(rawDesc);

    // Serializing a graph with no operations produces valid JSON
    size_t size = 0;
    status = hipdnnBackendGetSerializedJsonGraph_ext(desc.get(), 0, &size, nullptr);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);
    EXPECT_GT(size, 0u);
}

// ============================================================================
// Malformed JSON tests
// ============================================================================

TEST_F(TestGraphDescriptor, MalformedJsonReturnsBadParam)
{
    GraphDescriptor descriptor;
    const std::string badJson = "{ not valid json !!!";
    ASSERT_THROW_HIPDNN_STATUS(
        GraphDescriptor::createFromJsonGraph(descriptor, badJson.c_str(), badJson.size()),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestGraphDescriptor, MalformedJsonViaCApiReturnsBadParam)
{
    hipdnnBackendDescriptor_t desc = nullptr;
    const std::string badJson = "{ not valid json !!!";
    const auto status
        = hipdnnBackendCreateAndDeserializeJsonGraph_ext(&desc, badJson.c_str(), badJson.size());
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
}

namespace
{
constexpr auto VERSION_KEY = "min_required_engine_api_version";

void expectJsonImportStatus(const nlohmann::json& graph, hipdnnStatus_t expected)
{
    const auto text = graph.dump();
    hipdnnBackendDescriptor_t rawDesc = nullptr;
    const auto status
        = hipdnnBackendCreateAndDeserializeJsonGraph_ext(&rawDesc, text.data(), text.size());
    const ScopedBackendDescriptor descriptor(rawDesc);
    EXPECT_EQ(status, expected);
    if(expected == HIPDNN_STATUS_SUCCESS)
    {
        EXPECT_NE(descriptor.get(), nullptr);
    }
    else
    {
        EXPECT_EQ(descriptor.get(), nullptr);
    }
}

void expectBinaryImportStatus(const flatbuffers::FlatBufferBuilder& builder,
                              hipdnnStatus_t expected)
{
    hipdnnBackendDescriptor_t rawDesc = nullptr;
    const auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, builder.GetBufferPointer(), builder.GetSize());
    const ScopedBackendDescriptor descriptor(rawDesc);
    EXPECT_EQ(status, expected);
    EXPECT_EQ(descriptor != nullptr, expected == HIPDNN_STATUS_SUCCESS);
}

nlohmann::json jsonVersion(const hipdnn_flatbuffers_sdk::data_objects::EngineApiVersion& version)
{
    return {{"major", version.major()}, {"minor", version.minor()}, {"patch", version.patch()}};
}

flatbuffers::FlatBufferBuilder makeGraphWithScalarFields(std::optional<float> reluLowerClip,
                                                         std::optional<float> tensorValue)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_test_sdk::utilities::PointwiseGraphSpec;
    auto spec = PointwiseGraphSpec::unary();
    spec.inputDims = {1};
    spec.inputStrides = std::vector<int64_t>{1};
    spec.outputDims = {1};
    spec.outputStrides = std::vector<int64_t>{1};
    spec.reluLowerClip = reluLowerClip;
    const auto source = hipdnn_test_sdk::utilities::createPointwiseGraph(spec);
    auto graph = UnPackGraph(source.GetBufferPointer());
    if(tensorValue.has_value())
    {
        graph->tensors.at(0)->value.Set(Float32Value(*tensorValue));
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graph.get()));
    return builder;
}

void expectSameNonFinite(float actual, float expected)
{
    if(std::isnan(expected))
    {
        EXPECT_TRUE(std::isnan(actual));
    }
    else
    {
        EXPECT_TRUE(std::isinf(actual));
        EXPECT_EQ(std::signbit(actual), std::signbit(expected));
    }
}
} // namespace

TEST_F(TestGraphDescriptor, JsonImportRejectsInvalidEnumsWithoutPublishingDescriptor)
{
    using Json = nlohmann::json;
    using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
    const auto source = makeGraphWithScalarFields(std::nullopt, 0.25f);
    const Json valid = *GetGraph(source.GetBufferPointer());
    expectJsonImportStatus(valid, HIPDNN_STATUS_SUCCESS);

    const std::array<Json::json_pointer, 4> fields
        = {Json::json_pointer("/compute_data_type"),
           Json::json_pointer("/nodes/0/type"),
           Json::json_pointer("/nodes/0/inputs/operation"),
           Json::json_pointer("/tensors/0/value_type")};
    const std::array<Json, 2> invalidValues = {"unknown", 0};
    for(const auto& field : fields)
    {
        SCOPED_TRACE(field.to_string());
        for(const auto& value : invalidValues)
        {
            SCOPED_TRACE(value.dump());
            auto graph = valid;
            graph.at(field) = value;
            expectJsonImportStatus(graph, HIPDNN_STATUS_BAD_PARAM);
        }
    }

    const auto convSource = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    Json conv = *GetGraph(convSource.GetBufferPointer());
    expectJsonImportStatus(conv, HIPDNN_STATUS_SUCCESS);
    for(const auto& value : invalidValues)
    {
        SCOPED_TRACE(value.dump());
        conv.at("nodes").at(0).at("parameters").at("conv_mode") = value;
        expectJsonImportStatus(conv, HIPDNN_STATUS_BAD_PARAM);
    }
}

TEST_F(TestGraphDescriptor, JsonImportRejectsMissingGraphNodeAndTensorNames)
{
    using Json = nlohmann::json;
    using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
    const auto source = makeGraphWithScalarFields(std::nullopt, 0.25f);
    const Json valid = *GetGraph(source.GetBufferPointer());
    expectJsonImportStatus(valid, HIPDNN_STATUS_SUCCESS);

    for(const char* pointer : {"", "/nodes/0", "/tensors/0"})
    {
        SCOPED_TRACE(pointer);
        auto graph = valid;
        ASSERT_EQ(graph[Json::json_pointer(pointer)].erase("name"), 1u);
        expectJsonImportStatus(graph, HIPDNN_STATUS_BAD_PARAM);
    }
}

TEST_F(TestGraphDescriptor, JsonImportRejectsMissingRequiredNodeGroups)
{
    using Json = nlohmann::json;
    using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
    const auto source = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const Json valid = *GetGraph(source.GetBufferPointer());
    expectJsonImportStatus(valid, HIPDNN_STATUS_SUCCESS);

    for(const char* group : {"inputs", "outputs", "parameters"})
    {
        SCOPED_TRACE(group);
        auto graph = valid;
        ASSERT_EQ(graph.at("nodes").at(0).erase(group), 1u);
        expectJsonImportStatus(graph, HIPDNN_STATUS_BAD_PARAM);
    }
}

TEST_F(TestGraphDescriptor, JsonImportDistinguishesAbsentSupportedAndInvalidVersions)
{
    using Json = nlohmann::json;
    using hipdnn_data_sdk::utilities::Version;
    using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
    using hipdnn_plugin_sdk::toEngineApiVersion;
    const auto source = createValidGraph();
    Json graph = *GetGraph(source.GetBufferPointer());
    graph.erase(VERSION_KEY);
    graph["unknown_extra_key"] = 42;
    expectJsonImportStatus(graph, HIPDNN_STATUS_SUCCESS);
    const auto baseline = jsonVersion(toEngineApiVersion(Version{1, 0, 0}));
    graph[VERSION_KEY] = baseline;
    expectJsonImportStatus(graph, HIPDNN_STATUS_SUCCESS);

    const Version ceiling{hipdnn_plugin_sdk::K_MAX_SUPPORTED_API_VERSION};
    graph[VERSION_KEY] = jsonVersion(toEngineApiVersion(ceiling));
    expectJsonImportStatus(graph, HIPDNN_STATUS_SUCCESS);

    const std::array<Json, 8> invalidVersions
        = {Json{},
           Json::array({1, 0, 0}),
           Json{{"major", 1}, {"minor", 0}},
           Json{{"major", 0}, {"minor", 0}, {"patch", 0}},
           Json{{"major", -1}, {"minor", 0}, {"patch", 0}},
           Json{{"major", 1}, {"minor", 1.5}, {"patch", 0}},
           Json{{"major", 1}, {"minor", 0}, {"patch", "0"}},
           Json{{"major", 1},
                {"minor", 0},
                {"patch", static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1}}};
    for(const auto& stamp : invalidVersions)
    {
        SCOPED_TRACE(stamp.dump());
        graph[VERSION_KEY] = stamp;
        expectJsonImportStatus(graph, HIPDNN_STATUS_BAD_PARAM);
    }
}

TEST_F(TestGraphDescriptor, JsonAndBinaryImportRejectVersionsAboveHostCeiling)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_data_sdk::utilities::Version;
    using hipdnn_plugin_sdk::toEngineApiVersion;
    const Version ceiling{hipdnn_plugin_sdk::K_MAX_SUPPORTED_API_VERSION};
    const auto ceilingStamp = toEngineApiVersion(ceiling);
    const auto source = createValidGraph();
    const auto* sourceGraph = GetGraph(source.GetBufferPointer());
    nlohmann::json graphJson = *sourceGraph;
    auto graph = UnPackGraph(source.GetBufferPointer());
    graph->min_required_engine_api_version = std::make_unique<EngineApiVersion>(ceilingStamp);
    flatbuffers::FlatBufferBuilder ceilingBuilder;
    ceilingBuilder.Finish(Graph::Pack(ceilingBuilder, graph.get()));
    expectBinaryImportStatus(ceilingBuilder, HIPDNN_STATUS_SUCCESS);

    constexpr auto K_LARGE = std::numeric_limits<uint32_t>::max();
    const std::array<EngineApiVersion, 4> unsupported
        = {toEngineApiVersion(Version{ceiling.major, ceiling.minor, ceiling.patch + 1}),
           EngineApiVersion{K_LARGE, 0, 0},
           EngineApiVersion{ceilingStamp.major(), K_LARGE, 0},
           EngineApiVersion{ceilingStamp.major(), ceilingStamp.minor(), K_LARGE}};
    for(const auto& version : unsupported)
    {
        graphJson[VERSION_KEY] = jsonVersion(version);
        SCOPED_TRACE(graphJson.at(VERSION_KEY).dump());
        expectJsonImportStatus(graphJson, HIPDNN_STATUS_NOT_SUPPORTED);

        graph->min_required_engine_api_version = std::make_unique<EngineApiVersion>(version);
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        expectBinaryImportStatus(builder, HIPDNN_STATUS_NOT_SUPPORTED);
    }
}

TEST_F(TestGraphDescriptor, JsonSizeAndFillRefuseNonFiniteValuesWithoutWritingOutputs)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    constexpr auto K_INFINITY = std::numeric_limits<float>::infinity();
    for(const bool tensorScalar : {false, true})
    {
        const auto* fieldPath
            = tensorScalar ? "$.tensors[0].value" : "$.nodes[0].inputs.relu_lower_clip";
        SCOPED_TRACE(fieldPath);
        for(const auto value : {std::numeric_limits<float>::quiet_NaN(), K_INFINITY, -K_INFINITY})
        {
            SCOPED_TRACE(value);
            const auto graph = tensorScalar ? makeGraphWithScalarFields(std::nullopt, value)
                                            : makeGraphWithScalarFields(value, std::nullopt);
            hipdnnBackendDescriptor_t rawDesc = nullptr;
            ASSERT_EQ(hipdnnBackendCreateAndDeserializeGraph_ext(
                          &rawDesc, graph.GetBufferPointer(), graph.GetSize()),
                      HIPDNN_STATUS_SUCCESS);
            ASSERT_NE(rawDesc, nullptr);
            const ScopedBackendDescriptor descriptor(rawDesc);

            constexpr size_t K_SENTINEL_SIZE = 987;
            size_t size = K_SENTINEL_SIZE;
            EXPECT_EQ(hipdnnBackendGetSerializedJsonGraph_ext(descriptor.get(), 0, &size, nullptr),
                      HIPDNN_STATUS_NOT_SUPPORTED);
            EXPECT_EQ(size, K_SENTINEL_SIZE);
            EXPECT_NE(test_utilities::takeLastErrorString().find(fieldPath), std::string::npos);

            const std::vector<char> sentinelBuffer(4096, '#');
            auto buffer = sentinelBuffer;
            size = K_SENTINEL_SIZE;
            EXPECT_EQ(hipdnnBackendGetSerializedJsonGraph_ext(
                          descriptor.get(), buffer.size(), &size, buffer.data()),
                      HIPDNN_STATUS_NOT_SUPPORTED);
            EXPECT_EQ(size, K_SENTINEL_SIZE);
            EXPECT_EQ(buffer, sentinelBuffer);
            EXPECT_NE(test_utilities::takeLastErrorString().find(fieldPath), std::string::npos);

            size_t binarySize = 0;
            ASSERT_EQ(hipdnnBackendGetSerializedBinaryGraph_ext(
                          descriptor.get(), 0, &binarySize, nullptr),
                      HIPDNN_STATUS_SUCCESS);
            std::vector<uint8_t> binary(binarySize);
            ASSERT_EQ(hipdnnBackendGetSerializedBinaryGraph_ext(
                          descriptor.get(), binary.size(), &binarySize, binary.data()),
                      HIPDNN_STATUS_SUCCESS);
            ASSERT_EQ(binarySize, binary.size());
            flatbuffers::Verifier verifier(binary.data(), binary.size());
            ASSERT_TRUE(VerifyGraphBuffer(verifier));
            const auto* restored = GetGraph(binary.data());
            if(tensorScalar)
            {
                const auto* scalar = restored->tensors()->Get(0)->value_as_Float32Value();
                ASSERT_NE(scalar, nullptr);
                expectSameNonFinite(scalar->value(), value);
            }
            else
            {
                const auto* attributes
                    = restored->nodes()->Get(0)->attributes_as_PointwiseAttributes();
                ASSERT_NE(attributes, nullptr);
                const auto clip = attributes->relu_lower_clip();
                ASSERT_TRUE(clip.has_value());
                expectSameNonFinite(clip.value(), value);
            }
        }
    }
}

TEST_F(TestGraphDescriptor, JsonExportPreservesFiniteValuesAndUnsetOptionals)
{
    constexpr float K_FINITE_VALUE = 0.25f;
    for(const bool set : {true, false})
    {
        SCOPED_TRACE(set);
        const auto value = set ? std::optional<float>{K_FINITE_VALUE} : std::nullopt;
        const auto graph = makeGraphWithScalarFields(value, value);
        hipdnnBackendDescriptor_t rawDesc = nullptr;
        ASSERT_EQ(hipdnnBackendCreateAndDeserializeGraph_ext(
                      &rawDesc, graph.GetBufferPointer(), graph.GetSize()),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_NE(rawDesc, nullptr);
        const ScopedBackendDescriptor descriptor(rawDesc);
        size_t size = 0;
        ASSERT_EQ(hipdnnBackendGetSerializedJsonGraph_ext(descriptor.get(), 0, &size, nullptr),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_GT(size, 0u);
        std::vector<char> buffer(size);
        ASSERT_EQ(hipdnnBackendGetSerializedJsonGraph_ext(
                      descriptor.get(), buffer.size(), &size, buffer.data()),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(size, buffer.size());
        ASSERT_EQ(buffer.back(), '\0');
        const auto json = nlohmann::json::parse(buffer.begin(), buffer.end() - 1);
        const auto& clip = json.at("nodes").at(0).at("inputs").at("relu_lower_clip");
        const auto& tensor = json.at("tensors").at(0);
        if(set)
        {
            EXPECT_TRUE(clip.is_number_float());
            EXPECT_EQ(clip, K_FINITE_VALUE);
            EXPECT_EQ(tensor.at("value_type"), "Float32Value");
            EXPECT_TRUE(tensor.at("value").is_number_float());
            EXPECT_EQ(tensor.at("value"), K_FINITE_VALUE);
        }
        else
        {
            EXPECT_TRUE(clip.is_null());
            EXPECT_FALSE(tensor.contains("value_type"));
            EXPECT_FALSE(tensor.contains("value"));
        }
        expectJsonImportStatus(json, HIPDNN_STATUS_SUCCESS);
    }
}

TEST_F(TestGraphDescriptor, BinaryDeserializeCorruptedData)
{
    const std::vector<uint8_t> garbageData = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04};
    hipdnnBackendDescriptor_t rawDesc = nullptr;
    const auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, garbageData.data(), garbageData.size());
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
    EXPECT_EQ(rawDesc, nullptr);
}

TEST_F(TestGraphDescriptor, BinaryDeserializeRejectsConvBwdStrideInconsistentWithDims)
{
    // dy [4,4,4,4], w [4,4,1,1], dx [4,4,4,4], no padding: any width stride above 3
    // implies a dy width of 1, so dy width 4 is inconsistent.
    const auto base = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const auto graphT = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(base.GetBufferPointer());
    ASSERT_NE(graphT, nullptr);
    graphT->nodes.at(0)->attributes.AsConvolutionBwdAttributes()->stride[1] = 1048577;
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graphT.get()));

    hipdnnBackendDescriptor_t rawDesc = nullptr;
    const auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, builder.GetBufferPointer(), builder.GetSize());
    const ScopedBackendDescriptor desc(rawDesc);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
    EXPECT_EQ(rawDesc, nullptr);
}

// ============================================================================
// Binary C API error-path tests
// ============================================================================

TEST_F(TestGraphDescriptor, BinarySerializeInsufficientBuffer)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, serializedGraph.data(), serializedGraph.size());
    const ScopedBackendDescriptor desc(rawDesc);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);

    // Query the required size
    size_t requiredSize = 0;
    status = hipdnnBackendGetSerializedBinaryGraph_ext(desc.get(), 0, &requiredSize, nullptr);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_GT(requiredSize, 0u);

    // Provide a buffer that is 1 byte too small
    std::vector<uint8_t> buffer(requiredSize - 1);
    size_t returnedSize = 0;
    status = hipdnnBackendGetSerializedBinaryGraph_ext(
        desc.get(), buffer.size(), &returnedSize, buffer.data());
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT);
}

TEST_F(TestGraphDescriptor, BinarySerializeOversizedBuffer)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc, serializedGraph.data(), serializedGraph.size());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc, nullptr);
    const ScopedBackendDescriptor desc(rawDesc);

    // Query the required size
    size_t requiredSize = 0;
    status = hipdnnBackendGetSerializedBinaryGraph_ext(desc.get(), 0, &requiredSize, nullptr);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_GT(requiredSize, 0u);

    // Provide an oversized buffer
    std::vector<uint8_t> buffer(requiredSize + 64);
    size_t returnedSize = 0;
    status = hipdnnBackendGetSerializedBinaryGraph_ext(
        desc.get(), buffer.size(), &returnedSize, buffer.data());
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(returnedSize, requiredSize);

    // Verify the binary content is valid
    flatbuffers::Verifier verifier(buffer.data(), returnedSize);
    ASSERT_TRUE(verifier.VerifyBuffer<hipdnn_flatbuffers_sdk::data_objects::Graph>());
}

TEST_F(TestGraphDescriptor, BinaryRoundTripViaApi)
{
    // Create a valid graph descriptor via the binary C API
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    hipdnnBackendDescriptor_t rawDesc1 = nullptr;
    auto status = hipdnnBackendCreateAndDeserializeGraph_ext(
        &rawDesc1, serializedGraph.data(), serializedGraph.size());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc1, nullptr);
    const ScopedBackendDescriptor scopedDesc1(rawDesc1);

    // Serialize to binary via C API: first query the size
    size_t binarySize = 0;
    status = hipdnnBackendGetSerializedBinaryGraph_ext(scopedDesc1.get(), 0, &binarySize, nullptr);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_GT(binarySize, 0u);

    // Then retrieve the binary data
    std::vector<uint8_t> binaryBuffer(binarySize);
    size_t returnedSize = 0;
    status = hipdnnBackendGetSerializedBinaryGraph_ext(
        scopedDesc1.get(), binaryBuffer.size(), &returnedSize, binaryBuffer.data());
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Deserialize from binary via C API
    hipdnnBackendDescriptor_t rawDesc2 = nullptr;
    status
        = hipdnnBackendCreateAndDeserializeGraph_ext(&rawDesc2, binaryBuffer.data(), returnedSize);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawDesc2, nullptr);
    const ScopedBackendDescriptor scopedDesc2(rawDesc2);

    // Verify the round-tripped graph matches
    const auto graphDesc1 = scopedDesc1.get()->asDescriptor<GraphDescriptor>();
    const auto graphDesc2 = scopedDesc2.get()->asDescriptor<GraphDescriptor>();

    // desc1 buffer was populated by the GetSerializedBinaryGraph call above.
    // desc2 needs explicit buildSerializedGraph() since it was only deserialized.
    graphDesc2->buildSerializedGraph();

    const auto binary1 = graphDesc1->getSerializedGraph();
    const auto binary2 = graphDesc2->getSerializedGraph();

    const auto graph1 = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
        static_cast<const uint8_t*>(binary1.ptr));
    const auto graph2 = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(
        static_cast<const uint8_t*>(binary2.ptr));

    EXPECT_EQ(*graph1, *graph2);
}

TEST_F(TestGraphDescriptor, FinalizingLegacyGraphGeneratesValidStableUuid)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();
    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    descriptor.buildSerializedGraph();
    ASSERT_EQ(unpack(descriptor)->id, nullptr);

    setHandle(descriptor);
    descriptor.finalize();
    const auto first = unpack(descriptor);
    ASSERT_NE(first->id, nullptr);
    const auto firstId = hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*first->id);
    EXPECT_TRUE(hipdnn_flatbuffers_sdk::utilities::isUuidV4(firstId));

    const auto second = unpack(descriptor);
    ASSERT_NE(second->id, nullptr);
    EXPECT_EQ(firstId, hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*second->id));
}

TEST_F(TestGraphDescriptor, EquivalentGraphsReceiveDifferentUuids)
{
    auto firstBuilder = createValidGraph();
    auto firstSerialized = firstBuilder.Release();
    GraphDescriptor first;
    first.deserializeGraph(firstSerialized.data(), firstSerialized.size());
    setHandle(first);
    first.finalize();

    auto secondBuilder = createValidGraph();
    auto secondSerialized = secondBuilder.Release();
    GraphDescriptor second;
    second.deserializeGraph(secondSerialized.data(), secondSerialized.size());
    setHandle(second);
    second.finalize();

    const auto firstGraph = unpack(first);
    const auto secondGraph = unpack(second);
    ASSERT_NE(firstGraph->id, nullptr);
    ASSERT_NE(secondGraph->id, nullptr);
    EXPECT_NE(*firstGraph->id, *secondGraph->id);
}

TEST_F(TestGraphDescriptor, ExistingUuidSurvivesDeserializeHandleAndFinalize)
{
    auto legacyBuilder = createValidGraph();
    auto legacySerialized = legacyBuilder.Release();
    GraphDescriptor original;
    original.deserializeGraph(legacySerialized.data(), legacySerialized.size());
    setHandle(original);
    original.finalize();
    const auto originalGraph = unpack(original);
    ASSERT_NE(originalGraph->id, nullptr);
    const auto expectedId = hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*originalGraph->id);

    const auto originalData = original.getSerializedGraph();
    GraphDescriptor revived;
    revived.deserializeGraph(static_cast<const uint8_t*>(originalData.ptr), originalData.size);
    setHandle(revived);
    revived.finalize();
    const auto revivedGraph = unpack(revived);
    ASSERT_NE(revivedGraph->id, nullptr);
    EXPECT_EQ(hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*revivedGraph->id), expectedId);
}

TEST_F(TestGraphDescriptor, ContentMutationReplacesInheritedUuid)
{
    auto legacyBuilder = createValidGraph();
    auto legacySerialized = legacyBuilder.Release();
    GraphDescriptor original;
    original.deserializeGraph(legacySerialized.data(), legacySerialized.size());
    setHandle(original);
    original.finalize();
    const auto originalGraph = unpack(original);
    ASSERT_NE(originalGraph->id, nullptr);
    const auto originalId = hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*originalGraph->id);

    const auto originalData = original.getSerializedGraph();
    GraphDescriptor mutated;
    mutated.deserializeGraph(static_cast<const uint8_t*>(originalData.ptr), originalData.size);
    const std::array name{'m', 'u', 't', 'a', 't', 'e', 'd', '\0'};
    mutated.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_NAME_EXT,
                         HIPDNN_TYPE_CHAR,
                         static_cast<int64_t>(name.size()),
                         name.data());
    setHandle(mutated);
    mutated.finalize();
    const auto mutatedGraph = unpack(mutated);
    ASSERT_NE(mutatedGraph->id, nullptr);
    EXPECT_NE(hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*mutatedGraph->id), originalId);
}

TEST_F(TestGraphDescriptor, PreservesOpaqueSerializedGraphId)
{
    auto builder = createValidGraph();
    auto serialized = builder.Release();
    const auto graph = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(serialized.data());
    std::array<uint8_t, 16> opaqueId{};
    opaqueId[6] = 0x30;
    opaqueId[8] = 0x40;
    graph->id = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::Uuid>(
        flatbuffers::span<const uint8_t, 16>(opaqueId));

    flatbuffers::FlatBufferBuilder identifiedBuilder;
    identifiedBuilder.Finish(
        hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(identifiedBuilder, graph.get()));
    auto identified = identifiedBuilder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(identified.data(), identified.size());
    descriptor.buildSerializedGraph();
    const auto roundTripped = unpack(descriptor);
    ASSERT_NE(roundTripped->id, nullptr);
    EXPECT_EQ(hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*roundTripped->id), opaqueId);
}

TEST_F(TestGraphDescriptor, JsonRoundTripPreservesUuid)
{
    auto legacyBuilder = createValidGraph();
    auto legacySerialized = legacyBuilder.Release();
    GraphDescriptor original;
    original.deserializeGraph(legacySerialized.data(), legacySerialized.size());
    setHandle(original);
    original.finalize();
    const auto originalGraph = unpack(original);
    ASSERT_NE(originalGraph->id, nullptr);
    const auto expectedId = hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*originalGraph->id);

    const auto json = original.getSerializedJsonGraph();
    EXPECT_EQ(nlohmann::json::parse(json).at("id"),
              hipdnn_flatbuffers_sdk::utilities::formatUuid(expectedId));

    GraphDescriptor revived;
    GraphDescriptor::createFromJsonGraph(revived, json.c_str(), json.size());
    revived.buildSerializedGraph();
    const auto revivedGraph = unpack(revived);
    ASSERT_NE(revivedGraph->id, nullptr);
    EXPECT_EQ(hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*revivedGraph->id), expectedId);
}

TEST_F(TestGraphDescriptor, ToStringReportsGraphId)
{
    auto builder = createValidGraph();
    auto serialized = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serialized.data(), serialized.size());
    EXPECT_NE(descriptor.toString().find("id=(none)"), std::string::npos);

    setHandle(descriptor);
    descriptor.finalize();
    const auto id = hipdnn_flatbuffers_sdk::utilities::formatUuid(
        hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*unpack(descriptor)->id));
    EXPECT_NE(descriptor.toString().find("id=" + id), std::string::npos);
}

// ============================================================================
// HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT (RFC 0008)
// ============================================================================

TEST_F(TestGraphDescriptor, IsOverrideShapeEnabledDefaultsToFalseWhenUnset)
{
    // A freshly-created descriptor that never had IS_OVERRIDE_SHAPE_ENABLED set
    // should report false (the wire default for an absent optional bool).
    const GraphDescriptor descriptor;

    bool value = true;
    int64_t count = 0;
    ASSERT_NO_THROW(
        descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                HIPDNN_TYPE_BOOLEAN,
                                1,
                                &count,
                                &value));
    EXPECT_FALSE(value);
}

TEST_F(TestGraphDescriptor, IsOverrideShapeEnabledSetGetTrueRoundTrip)
{
    GraphDescriptor descriptor;

    bool input = true;
    ASSERT_NO_THROW(descriptor.setAttribute(
        HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT, HIPDNN_TYPE_BOOLEAN, 1, &input));

    bool output = false;
    int64_t count = 0;
    ASSERT_NO_THROW(
        descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                HIPDNN_TYPE_BOOLEAN,
                                1,
                                &count,
                                &output));
    EXPECT_TRUE(output);
}

TEST_F(TestGraphDescriptor, IsOverrideShapeEnabledTrueSurvivesSerializationRoundTrip)
{
    // Build a valid graph, set the opt-in flag, serialize, deserialize, verify
    // the flag is preserved as true through the flatbuffer round-trip.
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor original;
    original.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    bool input = true;
    ASSERT_NO_THROW(original.setAttribute(
        HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT, HIPDNN_TYPE_BOOLEAN, 1, &input));

    auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    ASSERT_NO_THROW(original.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                          HIPDNN_TYPE_HANDLE,
                                          1,
                                          static_cast<const void*>(&handle)));
    ASSERT_NO_THROW(original.finalize());

    const auto serialized = original.getSerializedGraph();

    GraphDescriptor revived;
    revived.deserializeGraph(static_cast<const uint8_t*>(serialized.ptr), serialized.size);

    bool output = false;
    int64_t count = 0;
    ASSERT_NO_THROW(revived.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                         HIPDNN_TYPE_BOOLEAN,
                                         1,
                                         &count,
                                         &output));
    EXPECT_TRUE(output);
}

TEST_F(TestGraphDescriptor, LegacyGraphWithoutOverrideShapeFieldRoundTripsToFalse)
{
    // createValidGraph() does NOT set is_override_shape_enabled — it produces a
    // wire image equivalent to a legacy graph that predates this field. Verify
    // deserialize+get reports the wire default (false) without throwing.
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    bool value = true;
    int64_t count = 0;
    ASSERT_NO_THROW(
        descriptor.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                HIPDNN_TYPE_BOOLEAN,
                                1,
                                &count,
                                &value));
    EXPECT_FALSE(value);
}

// ============================================================================
// GraphDescriptor::hasRaggedTensors() (RFC 0014)
// ============================================================================

TEST_F(TestGraphDescriptor, HasRaggedTensorsFalseForNonRaggedGraph)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    EXPECT_FALSE(descriptor.hasRaggedTensors());
}

TEST_F(TestGraphDescriptor, HasRaggedTensorsFalseForEmptyDescriptor)
{
    // No operations => no tensors => not ragged.
    const GraphDescriptor descriptor;
    EXPECT_FALSE(descriptor.hasRaggedTensors());
}

TEST_F(TestGraphDescriptor, HasRaggedTensorsTrueWhenTensorCarriesRaggedOffset)
{
    auto builder = test_utilities::createValidGraphWithRaggedTensor();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    EXPECT_TRUE(descriptor.hasRaggedTensors());
}

TEST_F(TestGraphDescriptor, HasRaggedTensorsSurvivesSerializationRoundTrip)
{
    auto builder = test_utilities::createValidGraphWithRaggedTensor();
    auto serializedGraph = builder.Release();

    GraphDescriptor original;
    original.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    auto handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    ASSERT_NO_THROW(original.setAttribute(HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                          HIPDNN_TYPE_HANDLE,
                                          1,
                                          static_cast<const void*>(&handle)));
    ASSERT_NO_THROW(original.finalize());

    const auto serialized = original.getSerializedGraph();

    GraphDescriptor revived;
    revived.deserializeGraph(static_cast<const uint8_t*>(serialized.ptr), serialized.size);

    EXPECT_TRUE(revived.hasRaggedTensors());
}

TEST_F(TestGraphDescriptor, HasRaggedTensorsSurvivesJsonRoundTrip)
{
    auto builder = test_utilities::createValidGraphWithRaggedTensor();
    auto serializedGraph = builder.Release();

    GraphDescriptor original;
    original.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    original.buildSerializedGraph();
    const auto jsonStr = original.getSerializedJsonGraph();

    GraphDescriptor fromJson;
    ASSERT_NO_THROW(
        GraphDescriptor::createFromJsonGraph(fromJson, jsonStr.c_str(), jsonStr.size()));

    EXPECT_TRUE(fromJson.hasRaggedTensors());
}

// ============================================================================
// GraphDescriptor::hasCuSeqLen() (SDPA cumulative sequence lengths)
// ============================================================================

namespace
{
flatbuffers::FlatBufferBuilder
    makeSdpaFwdGraph(hipdnn_test_sdk::utilities::CuSeqLenSides cuSeqLenSides)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_test_sdk::utilities::CuSeqLenSides;
    const std::vector<int64_t> dims = {2, 8, 16, 64};
    const std::vector<int64_t> strides = {8192, 1024, 64, 1};
    return hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(dims,
                                                               strides,
                                                               dims,
                                                               strides,
                                                               dims,
                                                               strides,
                                                               dims,
                                                               strides,
                                                               DataType::HALF,
                                                               DataType::FLOAT,
                                                               /*withAttnMask=*/false,
                                                               /*withScale=*/false,
                                                               /*withStats=*/false,
                                                               /*alibiMask=*/false,
                                                               /*paddingMask=*/cuSeqLenSides
                                                                   != CuSeqLenSides::NONE,
                                                               /*causalMask=*/false,
                                                               /*overrideShapeEnabled=*/false,
                                                               DataType::UNSET,
                                                               cuSeqLenSides);
}

hipdnn_data_sdk::utilities::Version stampedVersion(GraphDescriptor& descriptor)
{
    descriptor.buildSerializedGraph();
    const auto serialized = descriptor.getSerializedGraph();
    const auto* graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(
        static_cast<const uint8_t*>(serialized.ptr));
    return hipdnn_plugin_sdk::fromEngineApiVersion(graph->min_required_engine_api_version());
}
} // namespace

TEST_F(TestGraphDescriptor, HasCuSeqLenFalseForEmptyDescriptor)
{
    const GraphDescriptor descriptor;
    EXPECT_FALSE(descriptor.hasCuSeqLen());
}

TEST_F(TestGraphDescriptor, HasCuSeqLenFalseForSdpaGraphWithoutCuSeqLen)
{
    auto builder = makeSdpaFwdGraph(hipdnn_test_sdk::utilities::CuSeqLenSides::NONE);
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    EXPECT_FALSE(descriptor.hasCuSeqLen());
    EXPECT_LT(stampedVersion(descriptor),
              hipdnn_data_sdk::utilities::Version{hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION});
}

TEST_F(TestGraphDescriptor, HasCuSeqLenFalseForNonSdpaGraph)
{
    auto builder = createValidGraph();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    EXPECT_FALSE(descriptor.hasCuSeqLen());
}

TEST_F(TestGraphDescriptor, HasCuSeqLenTrueAndStampsCuSeqLenFloorForSdpaGraphWithCuSeqLen)
{
    auto builder = makeSdpaFwdGraph(hipdnn_test_sdk::utilities::CuSeqLenSides::BOTH);
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

    EXPECT_TRUE(descriptor.hasCuSeqLen());
    EXPECT_EQ(stampedVersion(descriptor),
              hipdnn_data_sdk::utilities::Version{hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION});
}

// The frontend accepts the mixed forms (cu_seq_len on one side, seq_len on the other), so
// either side alone must flag the graph and stamp the 1.6.0 floor; otherwise such a graph would
// reach plugins that know nothing about cu_seq_len.
TEST_F(TestGraphDescriptor, HasCuSeqLenTrueAndStampsFloorWhenOnlyOneSideIsCumulative)
{
    using hipdnn_test_sdk::utilities::CuSeqLenSides;
    for(const auto sides : {CuSeqLenSides::Q, CuSeqLenSides::KV})
    {
        SCOPED_TRACE(static_cast<int>(sides));
        auto builder = makeSdpaFwdGraph(sides);
        auto serializedGraph = builder.Release();

        GraphDescriptor descriptor;
        descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());

        EXPECT_TRUE(descriptor.hasCuSeqLen());
        EXPECT_EQ(
            stampedVersion(descriptor),
            hipdnn_data_sdk::utilities::Version{hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION});
    }
}

TEST_F(TestGraphDescriptor, HasCuSeqLenSurvivesSerializationRoundTrip)
{
    auto builder = makeSdpaFwdGraph(hipdnn_test_sdk::utilities::CuSeqLenSides::BOTH);
    auto serializedGraph = builder.Release();

    GraphDescriptor original;
    original.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    original.buildSerializedGraph();
    const auto serialized = original.getSerializedGraph();

    GraphDescriptor revived;
    revived.deserializeGraph(static_cast<const uint8_t*>(serialized.ptr), serialized.size);

    EXPECT_TRUE(revived.hasCuSeqLen());
}

TEST_F(TestGraphDescriptor, HasCuSeqLenSurvivesJsonRoundTrip)
{
    auto builder = makeSdpaFwdGraph(hipdnn_test_sdk::utilities::CuSeqLenSides::BOTH);
    auto serializedGraph = builder.Release();

    GraphDescriptor original;
    original.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    original.buildSerializedGraph();
    const auto jsonStr = original.getSerializedJsonGraph();

    GraphDescriptor fromJson;
    ASSERT_NO_THROW(
        GraphDescriptor::createFromJsonGraph(fromJson, jsonStr.c_str(), jsonStr.size()));

    EXPECT_TRUE(fromJson.hasCuSeqLen());
}

namespace
{
struct SdpaBwdFloorCase
{
    const char* name;
    uint32_t expectedMinor;
    bool withSink = false;
    bool withDsink = false;
    bool withRngDump = false;
    bool deterministic = false;
    bool withTotals = false;
};

class TestGraphDescriptorSdpaBwdFloor : public ::testing::TestWithParam<SdpaBwdFloorCase>
{
protected:
    static flatbuffers::FlatBufferBuilder makeGraph()
    {
        using namespace hipdnn_flatbuffers_sdk::data_objects;
        using hipdnn_test_sdk::utilities::createValidSdpaBwdGraph;
        using hipdnn_test_sdk::utilities::mutateGraph;

        const auto& testCase = GetParam();
        const std::vector<int64_t> dims{2, 8, 16, 64};
        const std::vector<int64_t> strides{8192, 64, 512, 1}; // Token-major.
        const flatbuffers::Optional<int64_t> total
            = testCase.withTotals ? flatbuffers::Optional<int64_t>{dims[0] * dims[2]}
                                  : flatbuffers::nullopt;
        auto builder = createValidSdpaBwdGraph(dims,
                                               strides,
                                               dims,
                                               strides,
                                               dims,
                                               strides,
                                               dims,
                                               strides,
                                               DataType::HALF,
                                               /*withScale=*/false,
                                               /*alibiMask=*/false,
                                               /*paddingMask=*/false,
                                               /*causalMask=*/false,
                                               /*overrideShapeEnabled=*/false,
                                               testCase.withSink,
                                               testCase.withDsink,
                                               testCase.withRngDump,
                                               testCase.deterministic,
                                               total,
                                               total);
        if(!testCase.withTotals)
        {
            return builder;
        }

        return mutateGraph(builder, [&dims](GraphT& graph) {
            // Q/K/V, O, and their gradients have the same packed token layout and can
            // share the same element offsets. Stats stays dense.
            auto offsets = std::make_unique<TensorAttributesT>();
            offsets->uid = graph.tensors.back()->uid + 1;
            offsets->name = "ragged_offsets";
            offsets->data_type = DataType::INT32;
            offsets->dims = {dims[0] + 1, 1, 1, 1};
            offsets->strides = {1, 1, 1, 1};
            for(auto& tensor : graph.tensors)
            {
                if(tensor->dims == dims)
                {
                    tensor->ragged_offset_tensor_uid = offsets->uid;
                }
            }
            graph.tensors.push_back(std::move(offsets));
        });
    }

    static void expectRebuiltStamp(GraphDescriptor& descriptor)
    {
        ASSERT_NO_THROW(descriptor.buildSerializedGraph());
        const auto serialized = descriptor.getSerializedGraph();
        const auto* graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(
            static_cast<const uint8_t*>(serialized.ptr));
        const auto* stamp = graph->min_required_engine_api_version();
        ASSERT_NE(stamp, nullptr);
        EXPECT_EQ(stamp->major(), 1u);
        EXPECT_EQ(stamp->minor(), GetParam().expectedMinor);
        EXPECT_EQ(stamp->patch(), 0u);
    }
};
} // namespace

TEST_P(TestGraphDescriptorSdpaBwdFloor, RecomputesStampFromUnstampedBinary)
{
    auto builder = makeGraph();
    const auto serialized = builder.Release();
    const auto* graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(serialized.data());
    ASSERT_EQ(graph->min_required_engine_api_version(), nullptr);

    GraphDescriptor descriptor;
    ASSERT_NO_THROW(descriptor.deserializeGraph(serialized.data(), serialized.size()));
    expectRebuiltStamp(descriptor);
}

TEST_P(TestGraphDescriptorSdpaBwdFloor, RecomputesStampFromUnstampedJson)
{
    const auto builder = makeGraph();
    const nlohmann::json json
        = *hipdnn_flatbuffers_sdk::data_objects::GetGraph(builder.GetBufferPointer());
    ASSERT_FALSE(json.contains("min_required_engine_api_version"));
    const auto input = json.dump();

    GraphDescriptor descriptor;
    ASSERT_NO_THROW(GraphDescriptor::createFromJsonGraph(descriptor, input.c_str(), input.size()));
    expectRebuiltStamp(descriptor);
}

INSTANTIATE_TEST_SUITE_P(
    SdpaBwdFeatures,
    TestGraphDescriptorSdpaBwdFloor,
    ::testing::Values(SdpaBwdFloorCase{"Default", 0},
                      SdpaBwdFloorCase{"SinkOnly", 0, true},
                      SdpaBwdFloorCase{"Dsink", 7, true, true},
                      SdpaBwdFloorCase{"RngDump", 7, false, false, true},
                      SdpaBwdFloorCase{"Deterministic", 7, false, false, false, true},
                      SdpaBwdFloorCase{"PackedTotals", 3, false, false, false, false, true}),
    [](const ::testing::TestParamInfo<SdpaBwdFloorCase>& info) { return info.param.name; });

// The ragged-offset aux must be re-emitted into the tensor list when the graph
// is rebuilt from its operations, carrying its dims/strides/dtype, with X still
// resolving to it.
TEST_F(TestGraphDescriptor, RaggedOffsetAuxEmittedIntoTensorsOnReserialize)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_tests::constants::K_FPROP_TENSOR_RAGGED_OFFSET_DIMS;
    using hipdnn_tests::constants::K_FPROP_TENSOR_RAGGED_OFFSET_STRIDES;
    using hipdnn_tests::constants::K_FPROP_TENSOR_RAGGED_OFFSET_UID;
    using hipdnn_tests::constants::K_FPROP_TENSOR_X_UID;

    auto builder = test_utilities::createValidGraphWithRaggedTensor();
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    descriptor.buildSerializedGraph();

    const auto serialized = descriptor.getSerializedGraph();
    const auto graph = UnPackGraph(static_cast<const uint8_t*>(serialized.ptr));
    ASSERT_NE(graph, nullptr);

    std::unordered_map<int64_t, const TensorAttributesT*> tensorMap;
    for(const auto& t : graph->tensors)
    {
        tensorMap[t->uid] = t.get();
    }

    ASSERT_NE(tensorMap.count(K_FPROP_TENSOR_RAGGED_OFFSET_UID), 0u)
        << "ragged-offset aux must be emitted into the re-serialized tensor list.";
    const auto* aux = tensorMap.at(K_FPROP_TENSOR_RAGGED_OFFSET_UID);
    EXPECT_EQ(aux->data_type, DataType::INT64);
    EXPECT_EQ(aux->dims, hipdnn_tests::toVec(K_FPROP_TENSOR_RAGGED_OFFSET_DIMS));
    EXPECT_EQ(aux->strides, hipdnn_tests::toVec(K_FPROP_TENSOR_RAGGED_OFFSET_STRIDES));

    ASSERT_NE(tensorMap.count(K_FPROP_TENSOR_X_UID), 0u);
    const auto* xTensor = tensorMap.at(K_FPROP_TENSOR_X_UID);
    ASSERT_TRUE(xTensor->ragged_offset_tensor_uid.has_value());
    EXPECT_EQ(xTensor->ragged_offset_tensor_uid.value(), K_FPROP_TENSOR_RAGGED_OFFSET_UID);
    EXPECT_NE(tensorMap.count(xTensor->ragged_offset_tensor_uid.value()), 0u)
        << "X's ragged_offset_tensor_uid must resolve within the tensor list.";
}

// The ragged-offset aux must survive a JSON round-trip: deserialize -> JSON ->
// createFromJsonGraph -> re-serialize must still emit the aux with its
// dims/strides/dtype and keep X resolving to it. Guards the JSON path (Path C),
// which HasRaggedTensorsSurvivesJsonRoundTrip cannot (it only checks the link).
TEST_F(TestGraphDescriptor, RaggedOffsetAuxEmittedIntoTensorsOnJsonRoundTrip)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_tests::constants::K_FPROP_TENSOR_RAGGED_OFFSET_DIMS;
    using hipdnn_tests::constants::K_FPROP_TENSOR_RAGGED_OFFSET_STRIDES;
    using hipdnn_tests::constants::K_FPROP_TENSOR_RAGGED_OFFSET_UID;
    using hipdnn_tests::constants::K_FPROP_TENSOR_X_UID;

    auto builder = test_utilities::createValidGraphWithRaggedTensor();
    auto serializedGraph = builder.Release();

    GraphDescriptor original;
    original.deserializeGraph(serializedGraph.data(), serializedGraph.size());
    original.buildSerializedGraph();
    const auto jsonStr = original.getSerializedJsonGraph();

    GraphDescriptor fromJson;
    ASSERT_NO_THROW(
        GraphDescriptor::createFromJsonGraph(fromJson, jsonStr.c_str(), jsonStr.size()));
    fromJson.buildSerializedGraph();

    const auto serialized = fromJson.getSerializedGraph();
    const auto graph = UnPackGraph(static_cast<const uint8_t*>(serialized.ptr));
    ASSERT_NE(graph, nullptr);

    std::unordered_map<int64_t, const TensorAttributesT*> tensorMap;
    for(const auto& t : graph->tensors)
    {
        tensorMap[t->uid] = t.get();
    }

    ASSERT_NE(tensorMap.count(K_FPROP_TENSOR_RAGGED_OFFSET_UID), 0u)
        << "ragged-offset aux must survive the JSON round-trip.";
    const auto* aux = tensorMap.at(K_FPROP_TENSOR_RAGGED_OFFSET_UID);
    EXPECT_EQ(aux->data_type, DataType::INT64);
    EXPECT_EQ(aux->dims, hipdnn_tests::toVec(K_FPROP_TENSOR_RAGGED_OFFSET_DIMS));
    EXPECT_EQ(aux->strides, hipdnn_tests::toVec(K_FPROP_TENSOR_RAGGED_OFFSET_STRIDES));

    ASSERT_NE(tensorMap.count(K_FPROP_TENSOR_X_UID), 0u);
    const auto* xTensor = tensorMap.at(K_FPROP_TENSOR_X_UID);
    ASSERT_TRUE(xTensor->ragged_offset_tensor_uid.has_value());
    EXPECT_EQ(xTensor->ragged_offset_tensor_uid.value(), K_FPROP_TENSOR_RAGGED_OFFSET_UID);
    EXPECT_NE(tensorMap.count(xTensor->ragged_offset_tensor_uid.value()), 0u)
        << "X's ragged_offset_tensor_uid must resolve within the tensor list.";
}

// A tensor whose ragged_offset_tensor_uid names an aux that is absent from the
// tensor list must be rejected on deserialize.
TEST_F(TestGraphDescriptor, DeserializeDanglingRaggedOffsetUidThrows)
{
    auto builder = test_utilities::createValidGraphWithRaggedTensor(/*includeAux=*/false);
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    ASSERT_THROW_HIPDNN_STATUS(
        descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size()),
        HIPDNN_STATUS_BAD_PARAM);
}

// A virtual ragged-offset aux has no backing storage and must be rejected.
TEST_F(TestGraphDescriptor, DeserializeVirtualRaggedAuxThrows)
{
    auto builder = test_utilities::createValidGraphWithRaggedTensor(/*includeAux=*/true,
                                                                    /*auxVirtual=*/true);
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    ASSERT_THROW_HIPDNN_STATUS(
        descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size()),
        HIPDNN_STATUS_BAD_PARAM);
}

// A ragged-offset aux may not itself carry a ragged offset; nesting is rejected.
TEST_F(TestGraphDescriptor, DeserializeNestedRaggedAuxThrows)
{
    auto builder = test_utilities::createValidGraphWithRaggedTensor(/*includeAux=*/true,
                                                                    /*auxVirtual=*/false,
                                                                    /*auxNested=*/true);
    auto serializedGraph = builder.Release();

    GraphDescriptor descriptor;
    ASSERT_THROW_HIPDNN_STATUS(
        descriptor.deserializeGraph(serializedGraph.data(), serializedGraph.size()),
        HIPDNN_STATUS_BAD_PARAM);
}
