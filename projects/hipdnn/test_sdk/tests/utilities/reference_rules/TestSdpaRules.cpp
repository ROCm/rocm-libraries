// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/SdpaDataTypeTestGraphs.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

using namespace hipdnn_test_sdk::utilities::reference_rules;
namespace graphs = hipdnn_test_sdk::utilities::sdpa_type_test;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::EnumValuesDataType;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

namespace
{

// The sets the SDPA references compute, written out so a change to the rule shows up here as a
// change to a contract and not as a change to both sides of the comparison.
const std::vector<DataType> FLOAT_STORAGE = {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16};
const std::vector<DataType> FP8_STORAGE
    = {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP8_E4M3_FNUZ, DataType::FP8_E5M2_FNUZ};

bool contains(const std::vector<DataType>& set, DataType type)
{
    return std::find(set.begin(), set.end(), type) != set.end();
}

std::vector<DataType> referenceStorage()
{
    auto storage = FLOAT_STORAGE;
    storage.insert(storage.end(), FP8_STORAGE.begin(), FP8_STORAGE.end());
    return storage;
}

std::vector<DataType> allTypes()
{
    std::vector<DataType> types;
    for(const auto type : EnumValuesDataType())
    {
        types.push_back(type);
    }
    return types;
}

SdpaFwdDataTypes fwdTypes(DataType q, DataType o, DataType mask = DataType::UNSET)
{
    return {q, q, q, o, mask, DataType::FLOAT};
}

SdpaBwdDataTypes allFloatBwd()
{
    return {DataType::FLOAT,
            DataType::FLOAT,
            DataType::FLOAT,
            DataType::FLOAT,
            DataType::FLOAT,
            DataType::FLOAT,
            DataType::FLOAT,
            DataType::FLOAT,
            DataType::UNSET,
            DataType::UNSET,
            DataType::FLOAT};
}

GraphWrapper wrap(const flatbuffers::FlatBufferBuilder& builder)
{
    return GraphWrapper(builder.GetBufferPointer(), builder.GetSize());
}

} // namespace

// The dense forward set both references accept: Q = K = V one FLOAT, HALF, BFLOAT16 or fp8 type;
// O any of those; the additive mask absent or FLOAT, HALF or BFLOAT16.
TEST(TestSdpaRules, FwdAcceptsExactlyTheReferenceFamilies)
{
    const auto storage = referenceStorage();
    size_t accepted = 0;
    for(const auto q : allTypes())
    {
        for(const auto o : allTypes())
        {
            for(const auto mask : allTypes())
            {
                const bool expected = contains(storage, q) && contains(storage, o)
                                      && (mask == DataType::UNSET || contains(FLOAT_STORAGE, mask));
                EXPECT_EQ(acceptsSdpaFwd(fwdTypes(q, o, mask)), expected)
                    << "q=" << q << " o=" << o << " mask=" << mask;
                accepted += expected ? 1 : 0;
            }
        }
    }
    // 7 input types, 7 output types, no mask or one of 3 mask types.
    EXPECT_EQ(accepted, size_t{7} * 7 * 4);
}

TEST(TestSdpaRules, FwdRequiresOneTypeForQKV)
{
    for(const auto other : referenceStorage())
    {
        if(other == DataType::FLOAT)
        {
            continue;
        }
        EXPECT_FALSE(acceptsSdpaFwd({DataType::FLOAT,
                                     other,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::UNSET,
                                     DataType::FLOAT}))
            << "k=" << other;
        EXPECT_FALSE(acceptsSdpaFwd({DataType::FLOAT,
                                     DataType::FLOAT,
                                     other,
                                     DataType::FLOAT,
                                     DataType::UNSET,
                                     DataType::FLOAT}))
            << "v=" << other;
        EXPECT_FALSE(acceptsSdpaFwd({other,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::UNSET,
                                     DataType::FLOAT}))
            << "q=" << other;
    }
}

// Everything the CPU and GPU dense registries listed before the rule replaced them is accepted.
TEST(TestSdpaRules, FwdKeepsEveryTupleTheOldRegistriesAccepted)
{
    const std::vector<std::pair<DataType, DataType>> oldQOTuples
        = {{DataType::FLOAT, DataType::FLOAT},
           {DataType::HALF, DataType::HALF},
           {DataType::BFLOAT16, DataType::BFLOAT16},
           {DataType::HALF, DataType::FLOAT},
           {DataType::BFLOAT16, DataType::FLOAT},
           {DataType::FP8_E4M3, DataType::BFLOAT16},
           {DataType::FP8_E4M3_FNUZ, DataType::BFLOAT16},
           {DataType::FP8_E5M2, DataType::BFLOAT16},
           {DataType::FP8_E5M2, DataType::FP8_E5M2},
           {DataType::FP8_E5M2_FNUZ, DataType::BFLOAT16},
           {DataType::FP8_E5M2_FNUZ, DataType::FP8_E5M2_FNUZ},
           {DataType::FP8_E4M3, DataType::FP8_E4M3},
           {DataType::FP8_E4M3_FNUZ, DataType::FP8_E4M3_FNUZ}};
    for(const auto& [q, o] : oldQOTuples)
    {
        for(const auto mask :
            {DataType::UNSET, DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
        {
            EXPECT_TRUE(acceptsSdpaFwd(fwdTypes(q, o, mask)))
                << "q=" << q << " o=" << o << " mask=" << mask;
        }
    }
}

// The references compute in FLOAT whatever the node says (SdpaReferenceImplementations.md), so the
// node's compute type, even an unset one, does not change the verdict.
TEST(TestSdpaRules, FwdAndBwdIgnoreTheComputeType)
{
    for(const auto compute : allTypes())
    {
        auto fwd = fwdTypes(DataType::BFLOAT16, DataType::BFLOAT16);
        fwd.compute = compute;
        EXPECT_TRUE(acceptsSdpaFwd(fwd)) << "compute=" << compute;
        auto bwd = allFloatBwd();
        bwd.compute = compute;
        EXPECT_TRUE(acceptsSdpaBwd(bwd)) << "compute=" << compute;
    }
}

// The native ragged plans: all BFLOAT16, or fp8 E4M3 Q/K/V with BFLOAT16 output; every other
// ragged graph goes through the dense rewrite and the dense rule.
TEST(TestSdpaRules, RaggedFwdAcceptsExactlyTheNativeSet)
{
    size_t accepted = 0;
    for(const auto q : allTypes())
    {
        for(const auto o : allTypes())
        {
            const bool expected = (q == DataType::BFLOAT16 && o == DataType::BFLOAT16)
                                  || (q == DataType::FP8_E4M3 && o == DataType::BFLOAT16);
            EXPECT_EQ(acceptsSdpaRaggedFwd(fwdTypes(q, o)), expected) << "q=" << q << " o=" << o;
            accepted += expected ? 1 : 0;
        }
    }
    EXPECT_EQ(accepted, size_t{2});

    EXPECT_FALSE(acceptsSdpaRaggedFwd({DataType::BFLOAT16,
                                       DataType::HALF,
                                       DataType::BFLOAT16,
                                       DataType::BFLOAT16,
                                       DataType::UNSET,
                                       DataType::FLOAT}));
    // The mask is not a type matter for the native plans: the structural gate declines any mask.
    EXPECT_TRUE(
        acceptsSdpaRaggedFwd(fwdTypes(DataType::BFLOAT16, DataType::BFLOAT16, DataType::HALF)));
}

// Backward: Q, K, V, O, dO, dQ, dK and dV are each FLOAT, HALF or BFLOAT16, independently.
TEST(TestSdpaRules, BwdAcceptsExactlyTheReferenceFamiliesPerRole)
{
    using Member = DataType SdpaBwdDataTypes::*;
    const std::array<Member, 8> roles = {&SdpaBwdDataTypes::q,
                                         &SdpaBwdDataTypes::k,
                                         &SdpaBwdDataTypes::v,
                                         &SdpaBwdDataTypes::o,
                                         &SdpaBwdDataTypes::dO,
                                         &SdpaBwdDataTypes::dQ,
                                         &SdpaBwdDataTypes::dK,
                                         &SdpaBwdDataTypes::dV};
    size_t accepted = 0;
    for(const auto role : roles)
    {
        for(const auto type : allTypes())
        {
            auto types = allFloatBwd();
            types.*role = type;
            const bool expected = contains(FLOAT_STORAGE, type);
            EXPECT_EQ(acceptsSdpaBwd(types), expected) << types;
            accepted += expected ? 1 : 0;
        }
    }
    EXPECT_EQ(accepted, size_t{8} * 3);
}

TEST(TestSdpaRules, BwdAcceptsMixedPrecisionAndEveryOldAllSameTuple)
{
    for(const auto io : FLOAT_STORAGE)
    {
        for(const auto mask :
            {DataType::UNSET, DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
        {
            const SdpaBwdDataTypes types{
                io, io, io, io, io, io, io, io, mask, DataType::UNSET, DataType::FLOAT};
            EXPECT_TRUE(acceptsSdpaBwd(types)) << types;
        }
    }
    // bf16 inputs with FLOAT gradients.
    SdpaBwdDataTypes mixed = allFloatBwd();
    mixed.q = mixed.k = mixed.v = mixed.o = mixed.dO = DataType::BFLOAT16;
    EXPECT_TRUE(acceptsSdpaBwd(mixed)) << mixed;
}

TEST(TestSdpaRules, BwdDeclinesFp8AndOtherTypes)
{
    for(const auto type : FP8_STORAGE)
    {
        auto types = allFloatBwd();
        types.q = types.k = types.v = type;
        EXPECT_FALSE(acceptsSdpaBwd(types)) << types;
    }
    auto types = allFloatBwd();
    types.dQ = DataType::DOUBLE;
    EXPECT_FALSE(acceptsSdpaBwd(types)) << types;
}

TEST(TestSdpaRules, BwdMaskAndBiasGradientShareOneType)
{
    for(const auto mask : allTypes())
    {
        for(const auto dBias : allTypes())
        {
            auto types = allFloatBwd();
            types.mask = mask;
            types.dBias = dBias;
            const bool maskOk = mask == DataType::UNSET || contains(FLOAT_STORAGE, mask);
            const bool expected = maskOk && (dBias == DataType::UNSET || dBias == mask);
            EXPECT_EQ(acceptsSdpaBwd(types), expected) << types;
        }
    }
}

TEST(TestSdpaRules, FwdDataTypesReadsEveryRole)
{
    const SdpaFwdDataTypes written{DataType::FP8_E4M3,
                                   DataType::FP8_E4M3,
                                   DataType::FP8_E4M3,
                                   DataType::BFLOAT16,
                                   DataType::HALF,
                                   DataType::BFLOAT16};
    const auto graph = graphs::makeSdpaFwdTypeGraph(written);
    const auto wrapper = wrap(graph);

    const auto read = sdpaFwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(read.q, written.q);
    EXPECT_EQ(read.k, written.k);
    EXPECT_EQ(read.v, written.v);
    EXPECT_EQ(read.o, written.o);
    EXPECT_EQ(read.mask, written.mask);
    EXPECT_EQ(read.compute, written.compute);
}

TEST(TestSdpaRules, FwdDataTypesReadsAnAbsentMaskAsUnset)
{
    const auto graph = graphs::makeSdpaFwdTypeGraph(fwdTypes(DataType::FLOAT, DataType::FLOAT));
    const auto wrapper = wrap(graph);

    const auto read = sdpaFwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(read.mask, DataType::UNSET);
    EXPECT_EQ(read.compute, DataType::FLOAT);
}

TEST(TestSdpaRules, FwdDataTypesThrowsForMissingTensorsAndOtherNodes)
{
    const auto graph
        = graphs::makeSdpaFwdTypeGraph(fwdTypes(DataType::FLOAT, DataType::FLOAT, DataType::HALF));
    const auto wrapper = wrap(graph);
    const auto& node = wrapper.getNode(0);
    const auto* attributes = node.attributes_as_SdpaAttributes();
    ASSERT_NE(attributes, nullptr);

    EXPECT_TRUE(sdpaFwdTensorsPresent(*attributes, wrapper.getTensorMap()));
    for(const int64_t uid : {int64_t{graphs::Q},
                             int64_t{graphs::K},
                             int64_t{graphs::V},
                             int64_t{graphs::O},
                             int64_t{graphs::MASK}})
    {
        auto withoutTensor = wrapper.getTensorMap();
        ASSERT_EQ(withoutTensor.erase(uid), size_t{1});
        EXPECT_THROW(sdpaFwdDataTypes(node, withoutTensor), std::invalid_argument) << "uid " << uid;
        EXPECT_FALSE(sdpaFwdTensorsPresent(*attributes, withoutTensor)) << "uid " << uid;
    }

    const auto bwdGraph = graphs::makeSdpaBwdTypeGraph(allFloatBwd());
    const auto bwdWrapper = wrap(bwdGraph);
    EXPECT_THROW(sdpaFwdDataTypes(bwdWrapper.getNode(0), bwdWrapper.getTensorMap()),
                 std::invalid_argument);
}

TEST(TestSdpaRules, BwdDataTypesReadsEveryRole)
{
    const SdpaBwdDataTypes written{DataType::BFLOAT16,
                                   DataType::HALF,
                                   DataType::FLOAT,
                                   DataType::BFLOAT16,
                                   DataType::HALF,
                                   DataType::FLOAT,
                                   DataType::BFLOAT16,
                                   DataType::HALF,
                                   DataType::HALF,
                                   DataType::HALF,
                                   DataType::BFLOAT16};
    const auto graph = graphs::makeSdpaBwdTypeGraph(written);
    const auto wrapper = wrap(graph);

    const auto read = sdpaBwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(read.q, written.q);
    EXPECT_EQ(read.k, written.k);
    EXPECT_EQ(read.v, written.v);
    EXPECT_EQ(read.o, written.o);
    EXPECT_EQ(read.dO, written.dO);
    EXPECT_EQ(read.dQ, written.dQ);
    EXPECT_EQ(read.dK, written.dK);
    EXPECT_EQ(read.dV, written.dV);
    EXPECT_EQ(read.mask, written.mask);
    EXPECT_EQ(read.dBias, written.dBias);
    EXPECT_EQ(read.compute, written.compute);
}

TEST(TestSdpaRules, BwdDataTypesReadsAbsentMaskAndBiasGradientAsUnset)
{
    const auto graph = graphs::makeSdpaBwdTypeGraph(allFloatBwd());
    const auto wrapper = wrap(graph);

    const auto read = sdpaBwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(read.mask, DataType::UNSET);
    EXPECT_EQ(read.dBias, DataType::UNSET);
}

TEST(TestSdpaRules, BwdDataTypesThrowsForMissingTensorsAndOtherNodes)
{
    auto types = allFloatBwd();
    types.mask = DataType::FLOAT;
    types.dBias = DataType::FLOAT;
    const auto graph = graphs::makeSdpaBwdTypeGraph(types);
    const auto wrapper = wrap(graph);
    const auto& node = wrapper.getNode(0);
    const auto* attributes = node.attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(attributes, nullptr);

    EXPECT_TRUE(sdpaBwdTensorsPresent(*attributes, wrapper.getTensorMap()));
    for(const int64_t uid : {int64_t{graphs::Q},
                             int64_t{graphs::K},
                             int64_t{graphs::V},
                             int64_t{graphs::O},
                             int64_t{graphs::DO},
                             int64_t{graphs::DQ},
                             int64_t{graphs::DK},
                             int64_t{graphs::DV},
                             int64_t{graphs::MASK},
                             int64_t{graphs::DBIAS}})
    {
        auto withoutTensor = wrapper.getTensorMap();
        ASSERT_EQ(withoutTensor.erase(uid), size_t{1});
        EXPECT_THROW(sdpaBwdDataTypes(node, withoutTensor), std::invalid_argument) << "uid " << uid;
        EXPECT_FALSE(sdpaBwdTensorsPresent(*attributes, withoutTensor)) << "uid " << uid;
    }

    const auto fwdGraph = graphs::makeSdpaFwdTypeGraph(fwdTypes(DataType::FLOAT, DataType::FLOAT));
    const auto fwdWrapper = wrap(fwdGraph);
    EXPECT_THROW(sdpaBwdDataTypes(fwdWrapper.getNode(0), fwdWrapper.getTensorMap()),
                 std::invalid_argument);
}

namespace
{

SdpaFwdDataTypes fwdSinkTypes(DataType q, DataType sink)
{
    auto types = fwdTypes(q, q);
    types.sink = sink;
    return types;
}

SdpaBwdDataTypes bwdSinkTypes(DataType q, DataType sink, DataType dSink)
{
    auto types = allFloatBwd();
    types.q = types.k = types.v = types.o = types.dO = types.dQ = types.dK = types.dV = q;
    types.sink = sink;
    types.dSink = dSink;
    return types;
}

bool sinkTypeAccepted(DataType q, DataType sink)
{
    return sink == DataType::UNSET || sink == DataType::FLOAT
           || (sink == q && contains(FLOAT_STORAGE, q));
}

} // namespace

// The attention sink is absent, FLOAT (cuDNN's dtype) or Q's own FLOAT, HALF or BFLOAT16 type. An
// fp8 Q takes a FLOAT sink only.
TEST(TestSdpaRules, FwdSinkIsAbsentFloatOrTheQType)
{
    size_t accepted = 0;
    for(const auto q : referenceStorage())
    {
        for(const auto sink : allTypes())
        {
            const bool expected = sinkTypeAccepted(q, sink);
            EXPECT_EQ(acceptsSdpaFwd(fwdSinkTypes(q, sink)), expected)
                << "q=" << q << " sink=" << sink;
            accepted += expected ? 1 : 0;
        }
    }
    // FLOAT Q: absent, FLOAT; HALF and BFLOAT16 Q: absent, FLOAT, own type; four fp8 Q: absent,
    // FLOAT.
    EXPECT_EQ(accepted, size_t{2 + 3 + 3 + 4 * 2});
}

TEST(TestSdpaRules, FwdSinkDoesNotChangeTheOtherVerdicts)
{
    // A sink does not rescue a type the rule declines, and an absent one declines nothing new.
    EXPECT_FALSE(acceptsSdpaFwd(fwdSinkTypes(DataType::DOUBLE, DataType::FLOAT)));
    EXPECT_FALSE(acceptsSdpaFwd(fwdSinkTypes(DataType::DOUBLE, DataType::DOUBLE)));
    EXPECT_TRUE(acceptsSdpaFwd(fwdSinkTypes(DataType::BFLOAT16, DataType::UNSET)));
}

// Backward: the sink follows the forward rule; the sink gradient is absent or has the sink's type,
// and needs a sink.
TEST(TestSdpaRules, BwdSinkAndSinkGradientTypes)
{
    size_t accepted = 0;
    for(const auto q : FLOAT_STORAGE)
    {
        for(const auto sink : allTypes())
        {
            for(const auto dSink : allTypes())
            {
                const bool expected
                    = sinkTypeAccepted(q, sink)
                      && (dSink == DataType::UNSET || (sink != DataType::UNSET && dSink == sink));
                EXPECT_EQ(acceptsSdpaBwd(bwdSinkTypes(q, sink, dSink)), expected)
                    << bwdSinkTypes(q, sink, dSink);
                accepted += expected ? 1 : 0;
            }
        }
    }
    // Per Q type: no sink (no gradient); a FLOAT sink with or without a FLOAT gradient; for HALF
    // and BFLOAT16 also a sink of Q's own type, with or without the same gradient.
    EXPECT_EQ(accepted, size_t{(1 + 2) + (1 + 2 + 2) + (1 + 2 + 2)});
}

TEST(TestSdpaRules, BwdSinkGradientNeedsASinkOfTheSameType)
{
    EXPECT_FALSE(
        acceptsSdpaBwd(bwdSinkTypes(DataType::BFLOAT16, DataType::UNSET, DataType::BFLOAT16)));
    EXPECT_FALSE(
        acceptsSdpaBwd(bwdSinkTypes(DataType::BFLOAT16, DataType::UNSET, DataType::FLOAT)));
    EXPECT_FALSE(
        acceptsSdpaBwd(bwdSinkTypes(DataType::BFLOAT16, DataType::FLOAT, DataType::BFLOAT16)));
    EXPECT_FALSE(
        acceptsSdpaBwd(bwdSinkTypes(DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT)));
    EXPECT_TRUE(
        acceptsSdpaBwd(bwdSinkTypes(DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16)));
    EXPECT_TRUE(acceptsSdpaBwd(bwdSinkTypes(DataType::BFLOAT16, DataType::FLOAT, DataType::FLOAT)));
}

TEST(TestSdpaRules, SdpaDataTypesReadTheSinkAndItsGradient)
{
    const auto fwdGraph
        = graphs::makeSdpaFwdTypeGraph(fwdSinkTypes(DataType::BFLOAT16, DataType::BFLOAT16));
    const auto fwdWrapper = wrap(fwdGraph);
    EXPECT_EQ(sdpaFwdDataTypes(fwdWrapper.getNode(0), fwdWrapper.getTensorMap()).sink,
              DataType::BFLOAT16);

    const auto bwdGraph = graphs::makeSdpaBwdTypeGraph(
        bwdSinkTypes(DataType::HALF, DataType::FLOAT, DataType::FLOAT));
    const auto bwdWrapper = wrap(bwdGraph);
    const auto read = sdpaBwdDataTypes(bwdWrapper.getNode(0), bwdWrapper.getTensorMap());
    EXPECT_EQ(read.sink, DataType::FLOAT);
    EXPECT_EQ(read.dSink, DataType::FLOAT);

    // Absent sink tensors read as UNSET.
    const auto plainFwd = graphs::makeSdpaFwdTypeGraph(fwdTypes(DataType::FLOAT, DataType::FLOAT));
    const auto plainFwdWrapper = wrap(plainFwd);
    EXPECT_EQ(sdpaFwdDataTypes(plainFwdWrapper.getNode(0), plainFwdWrapper.getTensorMap()).sink,
              DataType::UNSET);
    const auto plainBwd = graphs::makeSdpaBwdTypeGraph(allFloatBwd());
    const auto plainBwdWrapper = wrap(plainBwd);
    const auto plainRead
        = sdpaBwdDataTypes(plainBwdWrapper.getNode(0), plainBwdWrapper.getTensorMap());
    EXPECT_EQ(plainRead.sink, DataType::UNSET);
    EXPECT_EQ(plainRead.dSink, DataType::UNSET);
}

TEST(TestSdpaRules, SdpaDataTypesThrowForAMissingSinkTensor)
{
    const auto fwdGraph
        = graphs::makeSdpaFwdTypeGraph(fwdSinkTypes(DataType::BFLOAT16, DataType::FLOAT));
    const auto fwdWrapper = wrap(fwdGraph);
    const auto* fwdAttributes = fwdWrapper.getNode(0).attributes_as_SdpaAttributes();
    ASSERT_NE(fwdAttributes, nullptr);
    EXPECT_TRUE(sdpaFwdTensorsPresent(*fwdAttributes, fwdWrapper.getTensorMap()));
    auto fwdWithoutSink = fwdWrapper.getTensorMap();
    ASSERT_EQ(fwdWithoutSink.erase(int64_t{graphs::SINK}), size_t{1});
    EXPECT_THROW(sdpaFwdDataTypes(fwdWrapper.getNode(0), fwdWithoutSink), std::invalid_argument);
    EXPECT_FALSE(sdpaFwdTensorsPresent(*fwdAttributes, fwdWithoutSink));

    const auto bwdGraph = graphs::makeSdpaBwdTypeGraph(
        bwdSinkTypes(DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16));
    const auto bwdWrapper = wrap(bwdGraph);
    const auto* bwdAttributes = bwdWrapper.getNode(0).attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(bwdAttributes, nullptr);
    EXPECT_TRUE(sdpaBwdTensorsPresent(*bwdAttributes, bwdWrapper.getTensorMap()));
    for(const int64_t uid : {int64_t{graphs::SINK}, int64_t{graphs::DSINK}})
    {
        auto withoutTensor = bwdWrapper.getTensorMap();
        ASSERT_EQ(withoutTensor.erase(uid), size_t{1});
        EXPECT_THROW(sdpaBwdDataTypes(bwdWrapper.getNode(0), withoutTensor), std::invalid_argument)
            << "uid " << uid;
        EXPECT_FALSE(sdpaBwdTensorsPresent(*bwdAttributes, withoutTensor)) << "uid " << uid;
    }
}
