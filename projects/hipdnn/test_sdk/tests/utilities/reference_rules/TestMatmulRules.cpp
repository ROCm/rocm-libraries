// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>

using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

namespace
{

const std::vector<DataType>& floatStorageTypes()
{
    static const std::vector<DataType> s_types = {DataType::FLOAT,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::FP8_E4M3,
                                                  DataType::FP8_E5M2,
                                                  DataType::FP8_E4M3_FNUZ,
                                                  DataType::FP8_E5M2_FNUZ};
    return s_types;
}

const std::vector<DataType>& computeTypes()
{
    static const std::vector<DataType> s_types
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16};
    return s_types;
}

// Types a routing role could plausibly be given: the accepted one, absent, and others.
const std::vector<DataType>& routingProbeTypes()
{
    static const std::vector<DataType> s_types
        = {DataType::UNSET, DataType::INT32, DataType::INT64, DataType::INT8, DataType::FLOAT};
    return s_types;
}

std::vector<DataType> allDataTypes()
{
    std::vector<DataType> types;
    for(const auto type : EnumValuesDataType())
    {
        types.push_back(type);
    }
    return types;
}

const std::vector<int64_t> TENSOR_DIMS = {2, 2};
const std::vector<int64_t> TENSOR_STRIDES = {2, 1};

// A node and its tensors, built by hand so each role takes any data type and optional roles
// can be left out.
struct HandBuiltGraph
{
    flatbuffers::FlatBufferBuilder builder;
    std::optional<GraphWrapper> wrapper;

    const Node& node() const
    {
        return wrapper->getNode(0);
    }

    const auto& tensorMap() const
    {
        return wrapper->getTensorMap();
    }
};

void tensor(HandBuiltGraph& graph,
            std::vector<flatbuffers::Offset<TensorAttributes>>& tensors,
            int64_t uid,
            DataType type)
{
    tensors.push_back(
        CreateTensorAttributesDirect(graph.builder, uid, "t", type, &TENSOR_STRIDES, &TENSOR_DIMS));
}

void finish(HandBuiltGraph& graph,
            std::vector<flatbuffers::Offset<TensorAttributes>>& tensors,
            DataType computeType,
            NodeAttributes attributesType,
            flatbuffers::Offset<void> attributes)
{
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(
        CreateNodeDirect(graph.builder, "node", computeType, attributesType, attributes));
    graph.builder.Finish(CreateGraphDirect(
        graph.builder, "rules", computeType, computeType, computeType, &tensors, &nodes));
    graph.wrapper.emplace(graph.builder.GetBufferPointer(), graph.builder.GetSize());
}

std::unique_ptr<HandBuiltGraph>
    matmulGraph(DataType a, DataType b, DataType c, DataType computeType)
{
    auto graph = std::make_unique<HandBuiltGraph>();
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensor(*graph, tensors, 1, a);
    tensor(*graph, tensors, 2, b);
    tensor(*graph, tensors, 3, c);
    const auto attributes = CreateMatmulAttributes(graph->builder, 1, 2, 3);
    finish(*graph, tensors, computeType, NodeAttributes::MatmulAttributes, attributes.Union());
    return graph;
}

// Tensor uids: token 1, weight 2, first_token_offset 3, token_index 4, token_ks 5, output 6.
std::unique_ptr<HandBuiltGraph> moeGraph(DataType token,
                                         DataType weight,
                                         DataType firstTokenOffset,
                                         DataType tokenIndex,
                                         DataType tokenKs,
                                         DataType output,
                                         DataType computeType)
{
    auto graph = std::make_unique<HandBuiltGraph>();
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensor(*graph, tensors, 1, token);
    tensor(*graph, tensors, 2, weight);
    tensor(*graph, tensors, 3, firstTokenOffset);
    const bool hasTokenIndex = tokenIndex != DataType::UNSET;
    const bool hasTokenKs = tokenKs != DataType::UNSET;
    if(hasTokenIndex)
    {
        tensor(*graph, tensors, 4, tokenIndex);
    }
    if(hasTokenKs)
    {
        tensor(*graph, tensors, 5, tokenKs);
    }
    tensor(*graph, tensors, 6, output);
    const auto attributes = CreateMoeGroupedMatmulAttributes(
        graph->builder,
        1,
        2,
        3,
        hasTokenIndex ? flatbuffers::Optional<int64_t>(4) : flatbuffers::nullopt,
        hasTokenKs ? flatbuffers::Optional<int64_t>(5) : flatbuffers::nullopt,
        6,
        MoeGroupedMatmulMode::NONE,
        0);
    finish(*graph,
           tensors,
           computeType,
           NodeAttributes::MoeGroupedMatmulAttributes,
           attributes.Union());
    return graph;
}

// Tensor uids: doutput 1, token 2, first_token_offset 3, dweight 4.
std::unique_ptr<HandBuiltGraph> moeBwdGraph(DataType doutput,
                                            DataType token,
                                            DataType firstTokenOffset,
                                            DataType dweight,
                                            DataType computeType)
{
    auto graph = std::make_unique<HandBuiltGraph>();
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensor(*graph, tensors, 1, doutput);
    tensor(*graph, tensors, 2, token);
    tensor(*graph, tensors, 3, firstTokenOffset);
    tensor(*graph, tensors, 4, dweight);
    const auto attributes = CreateMoeGroupedMatmulBwdAttributes(graph->builder, 1, 2, 3, 4);
    finish(*graph,
           tensors,
           computeType,
           NodeAttributes::MoeGroupedMatmulBwdAttributes,
           attributes.Union());
    return graph;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Matmul
// ---------------------------------------------------------------------------------------------

using MatmulTuple = std::tuple<DataType, DataType, DataType, DataType>;

// The set both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: a, b and c each any float storage type (FLOAT, HALF,
// BFLOAT16, the four fp8 types) with FLOAT, DOUBLE, HALF or BFLOAT16 compute.
TEST(TestMatmulRules, AcceptsExactlyTheReferenceSet)
{
    std::set<MatmulTuple> accepted;
    for(const auto a : allDataTypes())
    {
        for(const auto b : allDataTypes())
        {
            for(const auto c : allDataTypes())
            {
                for(const auto compute : allDataTypes())
                {
                    if(acceptsMatmul({a, b, c, compute}))
                    {
                        accepted.emplace(a, b, c, compute);
                    }
                }
            }
        }
    }

    std::set<MatmulTuple> expected;
    for(const auto a : floatStorageTypes())
    {
        for(const auto b : floatStorageTypes())
        {
            for(const auto c : floatStorageTypes())
            {
                for(const auto compute : computeTypes())
                {
                    expected.emplace(a, b, c, compute);
                }
            }
        }
    }

    EXPECT_EQ(accepted, expected);
}

// Everything the CPU and GPU matmul references accepted before the rule: FLOAT compute with the
// seven storage combinations their signature-key lists named.
TEST(TestMatmulRules, AcceptsEveryCombinationTheOldListsNamed)
{
    const std::vector<std::tuple<DataType, DataType, DataType>> previous
        = {{DataType::FLOAT, DataType::FLOAT, DataType::FLOAT},
           {DataType::HALF, DataType::HALF, DataType::HALF},
           {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16},
           {DataType::HALF, DataType::HALF, DataType::FLOAT},
           {DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT},
           {DataType::FLOAT, DataType::FLOAT, DataType::HALF},
           {DataType::FLOAT, DataType::FLOAT, DataType::BFLOAT16}};
    for(const auto& [a, b, c] : previous)
    {
        EXPECT_TRUE(acceptsMatmul({a, b, c, DataType::FLOAT})) << a << " " << b << " " << c;
    }
}

TEST(TestMatmulRules, MatmulDataTypesReadsEveryRole)
{
    const auto graph
        = matmulGraph(DataType::HALF, DataType::BFLOAT16, DataType::FP8_E4M3, DataType::DOUBLE);

    const auto types = matmulDataTypes(graph->node(), graph->tensorMap());
    EXPECT_EQ(types.a, DataType::HALF);
    EXPECT_EQ(types.b, DataType::BFLOAT16);
    EXPECT_EQ(types.c, DataType::FP8_E4M3);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    for(const int64_t uid : {1, 2, 3})
    {
        auto withoutTensor = graph->tensorMap();
        withoutTensor.erase(uid);
        EXPECT_THROW(matmulDataTypes(graph->node(), withoutTensor), std::invalid_argument)
            << "uid " << uid;
    }

    const auto otherNode = moeBwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::INT32, DataType::FLOAT, DataType::FLOAT);
    EXPECT_THROW(matmulDataTypes(otherNode->node(), otherNode->tensorMap()), std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------
// MoE grouped matmul, forward
// ---------------------------------------------------------------------------------------------

using MoeTuple = std::tuple<DataType, DataType, DataType, DataType>;

// token, weight and output each any float storage type, with FLOAT, DOUBLE, HALF or BFLOAT16
// compute; the routing roles are probed separately below.
TEST(TestMatmulRules, MoeGroupedMatmulAcceptsExactlyTheReferenceSet)
{
    std::set<MoeTuple> accepted;
    for(const auto token : allDataTypes())
    {
        for(const auto weight : allDataTypes())
        {
            for(const auto output : allDataTypes())
            {
                for(const auto compute : allDataTypes())
                {
                    if(acceptsMoeGroupedMatmul({token,
                                                weight,
                                                DataType::INT32,
                                                DataType::UNSET,
                                                DataType::UNSET,
                                                output,
                                                compute}))
                    {
                        accepted.emplace(token, weight, output, compute);
                    }
                }
            }
        }
    }

    std::set<MoeTuple> expected;
    for(const auto token : floatStorageTypes())
    {
        for(const auto weight : floatStorageTypes())
        {
            for(const auto output : floatStorageTypes())
            {
                for(const auto compute : computeTypes())
                {
                    expected.emplace(token, weight, output, compute);
                }
            }
        }
    }

    EXPECT_EQ(accepted, expected);
}

// The routing roles are not converted to the compute type: first_token_offset is INT32, and
// token_index and token_ks are INT32 or absent.
TEST(TestMatmulRules, MoeGroupedMatmulRoutingRolesTakeTheirOwnTypes)
{
    for(const auto firstTokenOffset : routingProbeTypes())
    {
        for(const auto tokenIndex : routingProbeTypes())
        {
            for(const auto tokenKs : routingProbeTypes())
            {
                const bool expected
                    = firstTokenOffset == DataType::INT32
                      && (tokenIndex == DataType::UNSET || tokenIndex == DataType::INT32)
                      && (tokenKs == DataType::UNSET || tokenKs == DataType::INT32);
                EXPECT_EQ(acceptsMoeGroupedMatmul({DataType::FLOAT,
                                                   DataType::FLOAT,
                                                   firstTokenOffset,
                                                   tokenIndex,
                                                   tokenKs,
                                                   DataType::FLOAT,
                                                   DataType::FLOAT}),
                          expected)
                    << firstTokenOffset << " " << tokenIndex << " " << tokenKs;
            }
        }
    }
}

// Everything the CPU MoE reference accepted before the rule: FLOAT compute with the seven
// storage combinations its signature-key list named.
TEST(TestMatmulRules, MoeGroupedMatmulAcceptsEveryCombinationTheOldListNamed)
{
    const std::vector<std::tuple<DataType, DataType, DataType>> previous
        = {{DataType::FLOAT, DataType::FLOAT, DataType::FLOAT},
           {DataType::HALF, DataType::HALF, DataType::HALF},
           {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16},
           {DataType::HALF, DataType::HALF, DataType::FLOAT},
           {DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT},
           {DataType::FLOAT, DataType::FLOAT, DataType::HALF},
           {DataType::FLOAT, DataType::FLOAT, DataType::BFLOAT16}};
    for(const auto& [token, weight, output] : previous)
    {
        EXPECT_TRUE(acceptsMoeGroupedMatmul({token,
                                             weight,
                                             DataType::INT32,
                                             DataType::INT32,
                                             DataType::INT32,
                                             output,
                                             DataType::FLOAT}))
            << token << " " << weight << " " << output;
    }
}

TEST(TestMatmulRules, MoeGroupedMatmulDataTypesReadsEveryRole)
{
    // A scatter-shaped node carries both optional routing tensors.
    const auto full = moeGraph(DataType::HALF,
                               DataType::BFLOAT16,
                               DataType::INT32,
                               DataType::INT32,
                               DataType::INT32,
                               DataType::FP8_E4M3,
                               DataType::DOUBLE);
    const auto types = moeGroupedMatmulDataTypes(full->node(), full->tensorMap());
    EXPECT_EQ(types.token, DataType::HALF);
    EXPECT_EQ(types.weight, DataType::BFLOAT16);
    EXPECT_EQ(types.firstTokenOffset, DataType::INT32);
    EXPECT_EQ(types.tokenIndex, DataType::INT32);
    EXPECT_EQ(types.tokenKs, DataType::INT32);
    EXPECT_EQ(types.output, DataType::FP8_E4M3);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    // A node without them reports UNSET for the absent roles.
    const auto none = moeGraph(DataType::FLOAT,
                               DataType::FLOAT,
                               DataType::INT32,
                               DataType::UNSET,
                               DataType::UNSET,
                               DataType::FLOAT,
                               DataType::FLOAT);
    const auto absent = moeGroupedMatmulDataTypes(none->node(), none->tensorMap());
    EXPECT_EQ(absent.tokenIndex, DataType::UNSET);
    EXPECT_EQ(absent.tokenKs, DataType::UNSET);

    // A tensor the node names must be in the map, required or optional.
    for(const int64_t uid : {1, 2, 3, 4, 5, 6})
    {
        auto withoutTensor = full->tensorMap();
        withoutTensor.erase(uid);
        EXPECT_THROW(moeGroupedMatmulDataTypes(full->node(), withoutTensor), std::invalid_argument)
            << "uid " << uid;
    }

    const auto otherNode
        = matmulGraph(DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT);
    EXPECT_THROW(moeGroupedMatmulDataTypes(otherNode->node(), otherNode->tensorMap()),
                 std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------
// MoE grouped matmul, backward
// ---------------------------------------------------------------------------------------------

TEST(TestMatmulRules, MoeGroupedMatmulBwdAcceptsExactlyTheReferenceSet)
{
    std::set<MoeTuple> accepted;
    for(const auto doutput : allDataTypes())
    {
        for(const auto token : allDataTypes())
        {
            for(const auto dweight : allDataTypes())
            {
                for(const auto compute : allDataTypes())
                {
                    if(acceptsMoeGroupedMatmulBwd(
                           {doutput, token, DataType::INT32, dweight, compute}))
                    {
                        accepted.emplace(doutput, token, dweight, compute);
                    }
                }
            }
        }
    }

    std::set<MoeTuple> expected;
    for(const auto doutput : floatStorageTypes())
    {
        for(const auto token : floatStorageTypes())
        {
            for(const auto dweight : floatStorageTypes())
            {
                for(const auto compute : computeTypes())
                {
                    expected.emplace(doutput, token, dweight, compute);
                }
            }
        }
    }

    EXPECT_EQ(accepted, expected);
}

TEST(TestMatmulRules, MoeGroupedMatmulBwdRoutingRoleIsOwnType)
{
    for(const auto firstTokenOffset : routingProbeTypes())
    {
        EXPECT_EQ(acceptsMoeGroupedMatmulBwd({DataType::FLOAT,
                                              DataType::FLOAT,
                                              firstTokenOffset,
                                              DataType::FLOAT,
                                              DataType::FLOAT}),
                  firstTokenOffset == DataType::INT32)
            << firstTokenOffset;
    }
}

TEST(TestMatmulRules, MoeGroupedMatmulBwdAcceptsEveryCombinationTheOldListNamed)
{
    const std::vector<std::tuple<DataType, DataType, DataType>> previous
        = {{DataType::FLOAT, DataType::FLOAT, DataType::FLOAT},
           {DataType::HALF, DataType::HALF, DataType::HALF},
           {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16},
           {DataType::HALF, DataType::HALF, DataType::FLOAT},
           {DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT},
           {DataType::FLOAT, DataType::FLOAT, DataType::HALF},
           {DataType::FLOAT, DataType::FLOAT, DataType::BFLOAT16}};
    for(const auto& [doutput, token, dweight] : previous)
    {
        EXPECT_TRUE(
            acceptsMoeGroupedMatmulBwd({doutput, token, DataType::INT32, dweight, DataType::FLOAT}))
            << doutput << " " << token << " " << dweight;
    }
}

TEST(TestMatmulRules, MoeGroupedMatmulBwdDataTypesReadsEveryRole)
{
    const auto graph = moeBwdGraph(
        DataType::HALF, DataType::BFLOAT16, DataType::INT32, DataType::FP8_E5M2, DataType::DOUBLE);

    const auto types = moeGroupedMatmulBwdDataTypes(graph->node(), graph->tensorMap());
    EXPECT_EQ(types.doutput, DataType::HALF);
    EXPECT_EQ(types.token, DataType::BFLOAT16);
    EXPECT_EQ(types.firstTokenOffset, DataType::INT32);
    EXPECT_EQ(types.dweight, DataType::FP8_E5M2);
    EXPECT_EQ(types.compute, DataType::DOUBLE);

    for(const int64_t uid : {1, 2, 3, 4})
    {
        auto withoutTensor = graph->tensorMap();
        withoutTensor.erase(uid);
        EXPECT_THROW(moeGroupedMatmulBwdDataTypes(graph->node(), withoutTensor),
                     std::invalid_argument)
            << "uid " << uid;
    }

    const auto otherNode
        = matmulGraph(DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT);
    EXPECT_THROW(moeGroupedMatmulBwdDataTypes(otherNode->node(), otherNode->tensorMap()),
                 std::invalid_argument);
}
