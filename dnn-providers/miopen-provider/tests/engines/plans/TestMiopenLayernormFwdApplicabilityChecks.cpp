// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>

#include "engines/plans/MiopenLayernormFwdApplicabilityChecks.hpp"

namespace
{
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;
using data_objects::NormFwdPhase;
using hipdnn_test_sdk::utilities::createLayernormFwdGraph;
using hipdnn_test_sdk::utilities::LayernormFwdGraphSpec;
namespace applicability = miopen_plugin::layernorm_fwd_applicability;
using data_objects::EnumNameDataType;
using data_objects::EnumValuesDataType;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

void expectBadParam(const flatbuffers::FlatBufferBuilder& builder)
{
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(graph.isValid());
    try
    {
        applicability::checkSupported(graph);
        ADD_FAILURE();
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    }
}

void expectBadParam(const LayernormFwdGraphSpec& spec)
{
    expectBadParam(createLayernormFwdGraph(spec));
}

void expectSupported(const LayernormFwdGraphSpec& spec)
{
    const auto builder = createLayernormFwdGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(graph.isValid());
    EXPECT_NO_THROW(applicability::checkSupported(graph));
}

bool isSupported(const LayernormFwdGraphSpec& spec)
{
    const auto builder = createLayernormFwdGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    return applicability::isSupported(graph);
}

LayernormFwdGraphSpec withDataType(DataType dataType)
{
    LayernormFwdGraphSpec spec;
    spec.x.dataType = spec.scale.dataType = spec.bias.dataType = spec.y.dataType = dataType;
    return spec;
}

LayernormFwdGraphSpec withTrainingStats(LayernormFwdGraphSpec spec)
{
    using hipdnn_test_sdk::utilities::LayernormTensorSpec;
    spec.phase = NormFwdPhase::TRAINING;
    spec.mean = LayernormTensorSpec{6, spec.x.dataType, {}};
    spec.invVariance = LayernormTensorSpec{7, spec.x.dataType, {}};
    return spec;
}
} // namespace

TEST(TestMiopenLayernormFwdApplicabilityChecks, GraphEligibility)
{
    {
        SCOPED_TRACE("two nodes");
        LayernormFwdGraphSpec spec;
        spec.addSecondNode = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("backward");
        const auto builder = hipdnn_test_sdk::utilities::createValidLayernormBwdGraph();
        expectBadParam(builder);
    }
    {
        SCOPED_TRACE("override");
        LayernormFwdGraphSpec spec;
        spec.overrideShape = true;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, ComputeType)
{
    for(const auto type : EnumValuesDataType())
    {
        if(type != DataType::FLOAT)
        {
            SCOPED_TRACE(EnumNameDataType(type));
            LayernormFwdGraphSpec spec;
            spec.computeType = type;
            expectBadParam(spec);
        }
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, MissingUids)
{
    {
        SCOPED_TRACE("x");
        LayernormFwdGraphSpec spec;
        spec.x.inGraph = false;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("epsilon");
        LayernormFwdGraphSpec spec;
        spec.epsilon.inGraph = false;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("mean");
        auto spec = withTrainingStats({});
        spec.mean->inGraph = false;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, RequiredDeviceTensorsAreNotVirtual)
{
    for(const auto& [name, role] : {std::pair{"x", &LayernormFwdGraphSpec::x},
                                    std::pair{"scale", &LayernormFwdGraphSpec::scale},
                                    std::pair{"bias", &LayernormFwdGraphSpec::bias},
                                    std::pair{"y", &LayernormFwdGraphSpec::y}})
    {
        SCOPED_TRACE(name);
        LayernormFwdGraphSpec spec;
        (spec.*role).isVirtual = true;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, DeviceTensorFields)
{
    {
        SCOPED_TRACE("runtime x");
        LayernormFwdGraphSpec spec;
        spec.x.isRuntimePassByValue = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("baked scale");
        LayernormFwdGraphSpec spec;
        spec.scale.bakedValue = 1.0;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("runtime bias");
        LayernormFwdGraphSpec spec;
        spec.bias.isRuntimePassByValue = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("runtime mean");
        auto spec = withTrainingStats({});
        spec.mean->isRuntimePassByValue = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("ragged x");
        LayernormFwdGraphSpec spec;
        spec.x.raggedOffsetTensorUid = 8;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, InputDataTypes)
{
    for(const auto type : EnumValuesDataType())
    {
        SCOPED_TRACE(EnumNameDataType(type));
        const auto spec = withDataType(type);
        if(type == DataType::FLOAT || type == DataType::HALF || type == DataType::BFLOAT16)
        {
            expectSupported(spec);
        }
        else
        {
            expectBadParam(spec);
        }
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, MatchingDeviceDataTypes)
{
    auto spec = withTrainingStats(withDataType(DataType::HALF));
    for(const auto& [name, tensor] : {std::pair{"scale", &spec.scale},
                                      std::pair{"bias", &spec.bias},
                                      std::pair{"y", &spec.y},
                                      std::pair{"mean", &*spec.mean},
                                      std::pair{"inv_variance", &*spec.invVariance}})
    {
        SCOPED_TRACE(name);
        tensor->dataType = DataType::FLOAT;
        expectBadParam(spec);
        tensor->dataType = DataType::HALF;
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, StatisticsBindings)
{
    struct Row
    {
        NormFwdPhase phase;
        std::optional<int64_t> mean;
        std::optional<int64_t> invVariance;
        bool virtualStats;
    };
    for(const auto& [phase, mean, invVariance, virtualStats] :
        {Row{NormFwdPhase::TRAINING, {}, {}, false},
         Row{NormFwdPhase::INFERENCE, 6, 7, false},
         Row{NormFwdPhase::NOT_SET, 6, {}, false},
         Row{NormFwdPhase::TRAINING, {}, 7, false},
         Row{NormFwdPhase::TRAINING, {}, {}, true}})
    {
        SCOPED_TRACE(::testing::Message()
                     << data_objects::EnumNameNormFwdPhase(phase) << " mean=" << mean.value_or(0)
                     << " inv_variance=" << invVariance.value_or(0) << " virtual=" << virtualStats);
        const auto type = virtualStats ? DataType::HALF : DataType::FLOAT;
        auto spec = withTrainingStats(withDataType(type));
        spec.phase = phase;
        if(virtualStats)
        {
            spec.mean->isVirtual = spec.invVariance->isVirtual = true;
            spec.mean->dataType = spec.invVariance->dataType = DataType::FLOAT;
        }
        else
        {
            if(!mean)
            {
                spec.mean.reset();
            }
            if(!invVariance)
            {
                spec.invVariance.reset();
            }
        }
        expectSupported(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, WritableUidAliasing)
{
    {
        SCOPED_TRACE("y/x");
        LayernormFwdGraphSpec spec;
        spec.y.uid = 1;
        spec.y.inGraph = false;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("y/mean");
        auto spec = withTrainingStats({});
        spec.x.dims = {2, 1, 1, 1};
        spec.mean->uid = 5;
        spec.mean->inGraph = false;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("mean/inv_variance");
        auto spec = withTrainingStats({});
        spec.invVariance->uid = 6;
        spec.invVariance->inGraph = false;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, ReadOnlyUidSharing)
{
    LayernormFwdGraphSpec spec;
    spec.bias.uid = 2;
    spec.bias.inGraph = false;
    expectSupported(spec);
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, FloatingEpsilonOperands)
{
    for(const auto type : {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16})
    {
        SCOPED_TRACE(EnumNameDataType(type));
        for(const bool runtime : {false, true})
        {
            SCOPED_TRACE(runtime);
            LayernormFwdGraphSpec spec;
            spec.epsilon.dataType = type;
            spec.epsilon.bakedValue = 0.125;
            if(runtime)
            {
                spec.epsilon.bakedValue.reset();
                spec.epsilon.isRuntimePassByValue = true;
            }
            expectSupported(spec);
        }
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, UnsupportedRuntimeEpsilonTypes)
{
    for(const auto type : EnumValuesDataType())
    {
        if(type != DataType::FLOAT && type != DataType::DOUBLE && type != DataType::HALF
           && type != DataType::BFLOAT16)
        {
            SCOPED_TRACE(EnumNameDataType(type));
            LayernormFwdGraphSpec spec;
            spec.epsilon.dataType = type;
            spec.epsilon.bakedValue.reset();
            spec.epsilon.isRuntimePassByValue = true;
            expectBadParam(spec);
        }
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, EpsilonScalarValidation)
{
    {
        SCOPED_TRACE("device resident");
        LayernormFwdGraphSpec spec;
        spec.epsilon.bakedValue.reset();
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("absent dims");
        LayernormFwdGraphSpec spec;
        spec.epsilon.omitDims = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("non-unit extent");
        LayernormFwdGraphSpec spec;
        spec.epsilon.dims = {2};
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("negative extents");
        LayernormFwdGraphSpec spec;
        spec.epsilon.dims = {-1, -1};
        spec.epsilon.strides = {1, 1};
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("wrong baked union");
        LayernormFwdGraphSpec spec;
        spec.epsilon.bakedValueAsDouble = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("finite DOUBLE overflow");
        LayernormFwdGraphSpec spec;
        spec.epsilon.dataType = DataType::DOUBLE;
        spec.epsilon.bakedValue = 1e300;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, PresentEmptyEpsilonDimensions)
{
    LayernormFwdGraphSpec spec;
    spec.epsilon.dims.clear();
    expectSupported(spec);
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, DeviceVectorStructure)
{
    {
        SCOPED_TRACE("absent strides");
        LayernormFwdGraphSpec spec;
        spec.x.omitStrides = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("absent dims");
        LayernormFwdGraphSpec spec;
        spec.x.omitDims = true;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("stride-count mismatch");
        LayernormFwdGraphSpec spec;
        spec.y.dims = spec.x.dims;
        spec.x.strides = {16, 4, 1};
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, NormalizedDimensionCountBounds)
{
    for(const int64_t k : {0, 5})
    {
        SCOPED_TRACE(k);
        LayernormFwdGraphSpec spec;
        spec.normalizedDimCount = k;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, InputExtentAndSizeValidation)
{
    {
        SCOPED_TRACE("zero extent");
        LayernormFwdGraphSpec spec;
        spec.x.dims = {2, 0, 4, 4};
        spec.x.strides = spec.scale.strides = spec.bias.strides = {16, 16, 4, 1};
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("negative extent");
        LayernormFwdGraphSpec spec;
        spec.x.dims = {2, -1, 4, 4};
        spec.x.strides = spec.scale.strides = spec.bias.strides = {16, 16, 4, 1};
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("row product overflow");
        LayernormFwdGraphSpec spec;
        spec.x.dims = {1099511627776, 1099511627776, 8};
        spec.x.strides = {8796093022208, 8, 1};
        spec.normalizedDimCount = 1;
        expectBadParam(spec);
    }
    {
        // Under the row limit, so only the element-count product can reject it.
        SCOPED_TRACE("element product overflow");
        LayernormFwdGraphSpec spec;
        spec.x.dims = {2097152, 8796093022208};
        spec.x.strides = {8796093022208, 1};
        spec.normalizedDimCount = 1;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, NormalizedSplits)
{
    struct Row
    {
        std::vector<int64_t> dims;
        int64_t k;
    };
    for(const auto& [dims, k] : {Row{{8}, 1},
                                 Row{{4, 64}, 1},
                                 Row{{2, 3, 4, 4}, 3},
                                 Row{{2, 3, 4, 4}, 4},
                                 Row{{2, 2, 3, 2, 2}, 2}})
    {
        SCOPED_TRACE(::testing::Message() << ::testing::PrintToString(dims) << " k=" << k);
        LayernormFwdGraphSpec spec;
        spec.x.dims = dims;
        spec.normalizedDimCount = k;
        expectSupported(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, OutputAndAffineShapes)
{
    {
        SCOPED_TRACE("y shape");
        LayernormFwdGraphSpec spec;
        spec.y.dims = {2, 3, 4, 5};
        expectBadParam(spec);
    }
    struct Row
    {
        const char* label;
        std::vector<int64_t> dims;
    };
    for(const auto& [label, dims] : {Row{"scale suffix", {1, 3, 4, 5}},
                                     Row{"scale leading extent", {2, 3, 4, 4}},
                                     Row{"scale rank below k", {4, 4}},
                                     Row{"scale rank above x", {1, 1, 3, 4, 4}}})
    {
        SCOPED_TRACE(label);
        LayernormFwdGraphSpec spec;
        spec.scale.dims = spec.bias.dims = dims;
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("bias differs from scale");
        LayernormFwdGraphSpec spec;
        spec.bias.dims = {3, 4, 4};
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, StoredStatisticsShapes)
{
    struct Row
    {
        const char* label;
        bool mean;
        std::vector<int64_t> dims;
    };
    for(const auto& [label, mean, dims] : {Row{"mean trailing extent", true, {2, 3, 1, 1}},
                                           Row{"mean leading extent", true, {1, 2, 1, 1}},
                                           Row{"mean intermediate rank", true, {2, 1}},
                                           Row{"inv_variance leading extent", false, {1, 2, 1, 1}}})
    {
        SCOPED_TRACE(label);
        auto spec = withTrainingStats({});
        (mean ? spec.mean : spec.invVariance)->dims = dims;
        expectBadParam(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, ReducedRankAndWholeTensorStatistics)
{
    for(const int64_t k : {3, 4})
    {
        SCOPED_TRACE(k);
        auto spec = withTrainingStats({});
        spec.normalizedDimCount = k;
        if(k == 3)
        {
            spec.scale.dims = spec.bias.dims = {3, 4, 4};
            spec.mean->dims = spec.invVariance->dims = {2};
        }
        expectSupported(spec);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, DevicePackedLayouts)
{
    for(const auto& [label, role] : {std::pair{"x permutation", &LayernormFwdGraphSpec::x},
                                     std::pair{"y permutation", &LayernormFwdGraphSpec::y},
                                     std::pair{"scale permutation", &LayernormFwdGraphSpec::scale},
                                     std::pair{"bias permutation", &LayernormFwdGraphSpec::bias}})
    {
        SCOPED_TRACE(label);
        LayernormFwdGraphSpec spec;
        // Set y's shape explicitly so the fixture does not copy x's strides into y.
        spec.y.dims = spec.x.dims;
        (spec.*role).strides = {48, 1, 12, 3};
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("x padding");
        LayernormFwdGraphSpec spec;
        spec.y.dims = {2, 3, 4, 4};
        spec.x.strides = {64, 16, 4, 1};
        expectBadParam(spec);
    }
    {
        SCOPED_TRACE("x overlap");
        LayernormFwdGraphSpec spec;
        spec.x.dims = {2, 3};
        spec.y.dims = {2, 3};
        spec.x.strides = {1, 1};
        spec.normalizedDimCount = 1;
        expectBadParam(spec);
    }
    auto spec = withTrainingStats({});
    spec.normalizedDimCount = 2;
    for(const auto& [label, tensor] : {std::pair{"mean permutation", &*spec.mean},
                                       std::pair{"inv_variance permutation", &*spec.invVariance}})
    {
        SCOPED_TRACE(label);
        tensor->strides = {1, 2, 1, 1};
        expectBadParam(spec);
        tensor->strides.reset();
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, SingletonStrides)
{
    {
        SCOPED_TRACE("zero affine singleton stride");
        LayernormFwdGraphSpec spec;
        spec.scale.strides = spec.bias.strides = {0, 16, 4, 1};
        expectSupported(spec);
    }
    {
        SCOPED_TRACE("noncanonical x singleton strides");
        LayernormFwdGraphSpec spec;
        spec.x.dims = spec.y.dims = {2, 3, 1, 1};
        spec.x.strides = {3, 1, 3, 3};
        expectSupported(spec);
    }
}

// Workaround for ALMIOPEN-3570 (see Workarounds.hpp): exercise launch and indexing boundaries
// without device allocation.
TEST(TestMiopenLayernormFwdApplicabilityChecks, LaunchAndIndexingLimits)
{
    struct Row
    {
        int64_t outer;
        int64_t inner;
        bool supported;
    };
    for(const auto& [outer, inner, supported] : {Row{4194303, 8, true},
                                                 Row{4194304, 8, false},
                                                 Row{1, 4294959104, true},
                                                 Row{1, 4294959105, false},
                                                 // Each factor is within its own limit; only the
                                                 // element count exceeds the bound.
                                                 Row{4194303, 1025, false}})
    {
        SCOPED_TRACE(::testing::Message() << outer << " x " << inner);
        LayernormFwdGraphSpec spec;
        spec.x.dims = {outer, inner};
        spec.normalizedDimCount = 1;
        if(supported)
        {
            expectSupported(spec);
        }
        else
        {
            expectBadParam(spec);
        }
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, IsSupportedDecision)
{
    for(const bool overrideShape : {false, true})
    {
        SCOPED_TRACE(overrideShape);
        LayernormFwdGraphSpec spec;
        spec.overrideShape = overrideShape;
        EXPECT_EQ(isSupported(spec), !overrideShape);
    }
}

TEST(TestMiopenLayernormFwdApplicabilityChecks, NullLayernormPayload)
{
    flatbuffers::FlatBufferBuilder builder;
    constexpr auto TAG = data_objects::NodeAttributes::LayernormAttributes;
    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder, "layernorm", DataType::FLOAT, TAG, {})};
    builder.Finish(data_objects::CreateGraphDirect(
        builder, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, nullptr, &nodes));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    if(graph.isValid())
    {
        ASSERT_EQ(graph.nodeCount(), 1u);
        const auto& node = graph.getNode(0);
        ASSERT_EQ(node.compute_data_type(), DataType::FLOAT);
        ASSERT_EQ(node.attributes_type(), TAG);
        ASSERT_EQ(node.attributes_as_LayernormAttributes(), nullptr);
        EXPECT_FALSE(applicability::isSupported(graph));
        return;
    }

    // Some verifier versions reject a tagged union with an absent payload.
    const auto* raw = data_objects::GetGraph(builder.GetBufferPointer());
    ASSERT_EQ(raw->nodes()->size(), 1u);
    const auto& node = *raw->nodes()->Get(0);
    ASSERT_EQ(node.compute_data_type(), DataType::FLOAT);
    ASSERT_EQ(node.attributes_type(), TAG);
    ASSERT_EQ(node.attributes_as_LayernormAttributes(), nullptr);
    const ::testing::NiceMock<hipdnn_test_sdk::utilities::MockGraph> mock;
    EXPECT_CALL(mock, nodeCount()).WillRepeatedly(::testing::Return(1u));
    EXPECT_CALL(mock, getNode(0)).WillRepeatedly(::testing::ReturnRef(node));
    EXPECT_FALSE(applicability::isSupported(mock));
}
