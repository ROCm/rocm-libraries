// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "engines/plans/MiopenRMSNormFwdApplicabilityChecks.hpp"
#include <cstdint>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <optional>
#include <string>
#include <vector>

using namespace miopen_plugin;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType;
using hipdnn_flatbuffers_sdk::data_objects::EnumValuesDataType;
using hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
using hipdnn_test_sdk::utilities::createRMSNormFwdGraph;
using hipdnn_test_sdk::utilities::RMSNormFwdGraphSpec;
using hipdnn_test_sdk::utilities::RMSNormTensorSpec;
namespace checks = miopen_plugin::rmsnorm_fwd_applicability;

namespace
{
std::optional<std::string> declineReason(const IGraph& graph)
{
    try
    {
        checks::validate(graph);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << e.getMessage();
        return e.getMessage();
    }
    return std::nullopt;
}
::testing::AssertionResult isDeclinedWith(const IGraph& graph, const std::string& reason)
{
    const auto actual = declineReason(graph);
    if(!actual)
    {
        return ::testing::AssertionFailure() << "accepted; expected " << reason;
    }
    if(actual->find(reason) == std::string::npos)
    {
        return ::testing::AssertionFailure()
               << "declined with \"" << *actual << "\"; expected \"" << reason << "\"";
    }
    return ::testing::AssertionSuccess();
}
::testing::AssertionResult isDeclinedWith(const RMSNormFwdGraphSpec& spec,
                                          const std::string& reason)
{
    const auto builder = createRMSNormFwdGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    return isDeclinedWith(graph, reason);
}
::testing::AssertionResult isAccepted(const RMSNormFwdGraphSpec& spec)
{
    const auto builder = createRMSNormFwdGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto reason = declineReason(graph);
    if(reason)
    {
        return ::testing::AssertionFailure() << "declined with " << *reason;
    }
    return ::testing::AssertionSuccess();
}
void shape(RMSNormTensorSpec& tensor, std::vector<int64_t> dims)
{
    tensor.dims = std::move(dims);
    tensor.strides = hipdnn_data_sdk::utilities::generateStrides(tensor.dims);
}
RMSNormTensorSpec inv(std::vector<int64_t> dims = {2, 1, 1, 1})
{
    RMSNormTensorSpec t{5, DataType::FLOAT, {}};
    shape(t, std::move(dims));
    return t;
}
void setType(RMSNormFwdGraphSpec& s, DataType type)
{
    s.x.dataType = s.scale.dataType = s.y.dataType = type;
}
} // namespace

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesMultiNodeGraph)
{
    RMSNormFwdGraphSpec spec;
    spec.addSecondNode = true;
    EXPECT_TRUE(isDeclinedWith(spec, "single-node graph"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesOverrideShapeEnabled)
{
    RMSNormFwdGraphSpec spec;
    spec.overrideShape = true;
    EXPECT_TRUE(isDeclinedWith(spec, "does not support override shapes"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesBias)
{
    RMSNormFwdGraphSpec spec;
    spec.bias = RMSNormTensorSpec{6, DataType::FLOAT, {1, 3, 4, 4}};
    EXPECT_TRUE(isDeclinedWith(spec, "RMSNorm bias is not supported"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesUnresolvableUid)
{
    RMSNormFwdGraphSpec spec;
    spec.x.inGraph = false;
    EXPECT_TRUE(isDeclinedWith(spec, "tensor 1 is not in the graph"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesUnresolvableInvRmsUid)
{
    RMSNormFwdGraphSpec spec;
    spec.invRms = inv();
    spec.invRms->inGraph = false;
    EXPECT_TRUE(isDeclinedWith(spec, "tensor 5 is not in the graph"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesSharedUid)
{
    RMSNormFwdGraphSpec spec;
    spec.y.uid = spec.x.uid;
    EXPECT_TRUE(isDeclinedWith(spec, "must be distinct tensors"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesInvRmsSharingInputUid)
{
    RMSNormFwdGraphSpec spec;
    spec.invRms = inv();
    spec.invRms->uid = spec.x.uid;
    EXPECT_TRUE(isDeclinedWith(spec, "must be distinct tensors"));
}

struct OperandDeclineCase
{
    const char* name;
    void (*mutate)(RMSNormFwdGraphSpec&);
    const char* expectedReason;
};

class TestMiopenRMSNormFwdOperandDeclines : public ::testing::TestWithParam<OperandDeclineCase>
{
};

TEST_P(TestMiopenRMSNormFwdOperandDeclines, DeclinesInvalidOperand)
{
    const auto& testCase = GetParam();
    RMSNormFwdGraphSpec spec;
    testCase.mutate(spec);
    EXPECT_TRUE(isDeclinedWith(spec, testCase.expectedReason));
}

INSTANTIATE_TEST_SUITE_P(
    AllCases,
    TestMiopenRMSNormFwdOperandDeclines,
    ::testing::Values(
        OperandDeclineCase{"VirtualInput",
                           [](RMSNormFwdGraphSpec& s) { s.x.isVirtual = true; },
                           "x tensor must be non-virtual"},
        OperandDeclineCase{"VirtualScale",
                           [](RMSNormFwdGraphSpec& s) { s.scale.isVirtual = true; },
                           "scale tensor must be non-virtual"},
        OperandDeclineCase{"VirtualOutput",
                           [](RMSNormFwdGraphSpec& s) { s.y.isVirtual = true; },
                           "y tensor must be non-virtual"},
        OperandDeclineCase{"VirtualEpsilon",
                           [](RMSNormFwdGraphSpec& s) { s.epsilon.isVirtual = true; },
                           "epsilon tensor must be non-virtual"},
        OperandDeclineCase{"RuntimePassByValueInput",
                           [](RMSNormFwdGraphSpec& s) { s.x.isRuntimePassByValue = true; },
                           "x tensor must not be pass-by-value"},
        OperandDeclineCase{"RuntimePassByValueScale",
                           [](RMSNormFwdGraphSpec& s) { s.scale.isRuntimePassByValue = true; },
                           "scale tensor must not be pass-by-value"},
        OperandDeclineCase{"BakedValueScale",
                           [](RMSNormFwdGraphSpec& s) { s.scale.bakedValue = 1.0; },
                           "scale tensor must not be pass-by-value"},
        OperandDeclineCase{"RuntimePassByValueOutput",
                           [](RMSNormFwdGraphSpec& s) { s.y.isRuntimePassByValue = true; },
                           "y tensor must not be pass-by-value"},
        OperandDeclineCase{"BakedValueOutput",
                           [](RMSNormFwdGraphSpec& s) { s.y.bakedValue = 1.0; },
                           "y tensor must not be pass-by-value"},
        OperandDeclineCase{"RuntimePassByValueInvRms",
                           [](RMSNormFwdGraphSpec& s) {
                               s.invRms = inv();
                               s.invRms->isRuntimePassByValue = true;
                           },
                           "inv_rms tensor must not be pass-by-value"},
        OperandDeclineCase{"ChannelsLastInput",
                           [](RMSNormFwdGraphSpec& s) {
                               // Pin y row-major so createRMSNormFwdGraph does not inherit x's
                               // channels-last strides and mask an x-only layout check regression.
                               shape(s.y, {2, 3, 4, 4});
                               s.x.strides = std::vector<int64_t>{48, 1, 12, 3};
                           },
                           "x tensor (uid 1) must be packed row-major"},
        OperandDeclineCase{"ChannelsLastOutput",
                           [](RMSNormFwdGraphSpec& s) {
                               shape(s.y, {2, 3, 4, 4});
                               s.y.strides = std::vector<int64_t>{48, 1, 12, 3};
                           },
                           "y tensor (uid 4) must be packed row-major"},
        OperandDeclineCase{
            "ChannelsLastScale",
            [](RMSNormFwdGraphSpec& s) { s.scale.strides = std::vector<int64_t>{48, 1, 12, 3}; },
            "scale tensor (uid 2) must be packed row-major"}),
    [](const ::testing::TestParamInfo<OperandDeclineCase>& info) { return info.param.name; });

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesRaggedInput)
{
    RMSNormFwdGraphSpec spec;
    spec.x.raggedOffsetTensorUid = 7;
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor must not be ragged"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesOutputDataTypeDifferentFromInput)
{
    RMSNormFwdGraphSpec spec;
    setType(spec, DataType::HALF);
    spec.y.dataType = DataType::FLOAT;
    EXPECT_TRUE(isDeclinedWith(spec, "y must have x's data type"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesScaleDataTypeDifferentFromInput)
{
    RMSNormFwdGraphSpec spec;
    setType(spec, DataType::BFLOAT16);
    spec.scale.dataType = DataType::FLOAT;
    EXPECT_TRUE(isDeclinedWith(spec, "scale must have x's data type"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesInvRmsDataTypeDifferentFromOutput)
{
    RMSNormFwdGraphSpec spec;
    setType(spec, DataType::HALF);
    spec.phase = NormFwdPhase::TRAINING;
    spec.invRms = inv();
    EXPECT_TRUE(isDeclinedWith(spec, "inv_rms must have y's data type"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesDeviceResidentEpsilon)
{
    RMSNormFwdGraphSpec spec;
    spec.epsilon.bakedValue.reset();
    EXPECT_TRUE(isDeclinedWith(spec, "epsilon must be a pass-by-value scalar"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesEpsilonWithMoreThanOneElement)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.epsilon, {2});
    EXPECT_TRUE(isDeclinedWith(spec, "epsilon must be a single-element tensor"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesEpsilonWithoutDims)
{
    RMSNormFwdGraphSpec spec;
    spec.epsilon.omitDims = true;
    EXPECT_TRUE(isDeclinedWith(spec, "epsilon must be a single-element tensor"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesEpsilonWithValueOfAnotherDataType)
{
    RMSNormFwdGraphSpec spec;
    spec.epsilon.bakedValueAsDouble = true;
    EXPECT_TRUE(isDeclinedWith(spec, "epsilon is not a usable pass-by-value scalar"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesBakedEpsilonOutsideFloatRange)
{
    for(const double value : {1e300, -1e300})
    {
        SCOPED_TRACE(value);
        RMSNormFwdGraphSpec spec;
        spec.epsilon.dataType = DataType::DOUBLE;
        spec.epsilon.bakedValue = value;
        EXPECT_TRUE(isDeclinedWith(spec, "epsilon is outside float range"));
    }
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesNullStrides)
{
    RMSNormFwdGraphSpec spec;
    spec.x.strides.reset();
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor dims or strides are null"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesStrideCountDifferentFromRank)
{
    RMSNormFwdGraphSpec spec;
    spec.x.strides = std::vector<int64_t>{1, 1, 1};
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor dims and strides size mismatch"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesRankZeroInput)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {});
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor has rank 0"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesZeroDim)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 0, 4, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor has a non-positive dimension"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesNegativeDim)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.scale, {1, -1, 4, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "scale tensor has a non-positive dimension"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesNonPositiveInvRmsDim)
{
    RMSNormFwdGraphSpec spec;
    spec.invRms = inv({0, 1, 1, 1});
    EXPECT_TRUE(isDeclinedWith(spec, "inv_rms tensor has a non-positive dimension"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesElementCountThatOverflowsInt64)
{
    RMSNormFwdGraphSpec spec;
    spec.x.dims = {1099511627776LL, 1099511627776LL, 4};
    spec.x.strides = std::vector<int64_t>{1, 1, 1};
    shape(spec.scale, {1, 1, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor element count overflows int64"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesByteSizeThatOverflowsInt64)
{
    RMSNormFwdGraphSpec spec;
    spec.x.dims = {1, 4611686018427387904LL};
    spec.x.strides = std::vector<int64_t>{4611686018427387904LL, 1};
    spec.scale.dims = spec.x.dims;
    spec.scale.strides = spec.x.strides;
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor byte size overflows int64"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesScaleWithFirstDimNotOne)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.scale, {2, 3, 4, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "scale dimension 0 must be 1"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesScaleNotMatchingTrailingInputDims)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.scale, {1, 3, 4, 5});
    EXPECT_TRUE(isDeclinedWith(spec, "scale has no trailing dims matching x"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesScaleWithGapInLeadingDims)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.scale, {1, 3, 1, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "scale dimension 1 must be 1"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesScaleRankDifferentFromInput)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.scale, {1, 4, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "scale must have x's rank"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesRankOneInput)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {8});
    shape(spec.scale, {8});
    EXPECT_TRUE(isDeclinedWith(spec, "scale dimension 0 must be 1"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesOutputShapeDifferentFromInput)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.y, {2, 3, 4, 5});
    EXPECT_TRUE(isDeclinedWith(spec, "y must have x's dimensions"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesInvRmsWithNormalizedDimsNotOne)
{
    RMSNormFwdGraphSpec spec;
    spec.invRms = inv({2, 3, 1, 1});
    EXPECT_TRUE(isDeclinedWith(spec, "inv_rms dimensions must be x's"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesInvRmsWithSameCountWrongDims)
{
    RMSNormFwdGraphSpec spec;
    spec.invRms = inv({1, 2, 1, 1});
    EXPECT_TRUE(isDeclinedWith(spec, "inv_rms dimensions must be x's"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesInvRmsWithDifferentRank)
{
    RMSNormFwdGraphSpec spec;
    spec.invRms = inv({2, 1});
    EXPECT_TRUE(isDeclinedWith(spec, "inv_rms dimensions must be x's"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesPaddedInput)
{
    RMSNormFwdGraphSpec spec;
    spec.x.strides = std::vector<int64_t>{64, 16, 4, 1};
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor (uid 1) must be packed row-major"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesOverlappingInput)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 3});
    spec.x.strides = std::vector<int64_t>{1, 1};
    shape(spec.scale, {1, 3});
    EXPECT_TRUE(isDeclinedWith(spec, "x tensor (uid 1) must be packed row-major"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesNonRowMajorInvRms)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.scale, {1, 1, 4, 4});
    spec.invRms = inv({2, 3, 1, 1});
    spec.invRms->strides = std::vector<int64_t>{1, 2, 1, 1};
    EXPECT_TRUE(isDeclinedWith(spec, "inv_rms tensor (uid 5) must be packed row-major"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsHalf)
{
    RMSNormFwdGraphSpec spec;
    setType(spec, DataType::HALF);
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsBfloat16)
{
    RMSNormFwdGraphSpec spec;
    setType(spec, DataType::BFLOAT16);
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsInvRmsWithOutputDataType)
{
    RMSNormFwdGraphSpec spec;
    setType(spec, DataType::HALF);
    spec.phase = NormFwdPhase::TRAINING;
    spec.invRms = inv();
    spec.invRms->dataType = DataType::HALF;
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsRankSix)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 1, 1, 1, 1, 4});
    shape(spec.scale, {1, 1, 1, 1, 1, 4});
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsZeroStrideOnSizeOneDims)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {4, 8, 256});
    shape(spec.scale, {1, 1, 256});
    spec.scale.strides = std::vector<int64_t>{0, 0, 1};
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsAnyStrideOnSizeOneDims)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 3, 1, 1});
    spec.x.strides = std::vector<int64_t>{3, 1, 3, 3};
    shape(spec.scale, {1, 3, 1, 1});
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesNonRMSNormNode)
{
    const auto builder = hipdnn_test_sdk::utilities::createReductionGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(isDeclinedWith(graph, "graph contains unsupported node attributes"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesEveryComputeTypeButFloat)
{
    for(const auto type : EnumValuesDataType())
    {
        if(type == DataType::FLOAT)
        {
            continue;
        }
        RMSNormFwdGraphSpec spec;
        spec.computeType = type;
        EXPECT_TRUE(isDeclinedWith(spec, "only supports nodes with an fp32 compute_data_type"))
            << static_cast<int>(type);
    }
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesEveryDataTypeButFloatHalfAndBfloat16)
{
    for(const auto type : EnumValuesDataType())
    {
        if(type == DataType::FLOAT || type == DataType::HALF || type == DataType::BFLOAT16)
        {
            continue;
        }
        RMSNormFwdGraphSpec spec;
        setType(spec, type);
        EXPECT_TRUE(isDeclinedWith(spec,
                                   std::string("data type ") + EnumNameDataType(type)
                                       + " is not supported (FLOAT, HALF, BFLOAT16)"))
            << static_cast<int>(type);
    }
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsEveryFloatingEpsilonDataType)
{
    for(const auto type : {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16})
    {
        for(const bool runtime : {false, true})
        {
            RMSNormFwdGraphSpec spec;
            spec.epsilon.dataType = type;
            if(runtime)
            {
                spec.epsilon.bakedValue.reset();
                spec.epsilon.isRuntimePassByValue = true;
            }
            EXPECT_TRUE(isAccepted(spec)) << static_cast<int>(type) << " runtime=" << runtime;
        }
    }
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesEveryOtherEpsilonDataType)
{
    for(const auto type : EnumValuesDataType())
    {
        if(type == DataType::FLOAT || type == DataType::DOUBLE || type == DataType::HALF
           || type == DataType::BFLOAT16)
        {
            continue;
        }
        RMSNormFwdGraphSpec spec;
        spec.epsilon.dataType = type;
        spec.epsilon.bakedValue.reset();
        spec.epsilon.isRuntimePassByValue = true;
        EXPECT_TRUE(isDeclinedWith(
            spec, std::string("epsilon data type ") + EnumNameDataType(type) + " is not supported"))
            << static_cast<int>(type);
    }
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsVirtualInvRms)
{
    RMSNormFwdGraphSpec spec;
    spec.phase = NormFwdPhase::TRAINING;
    spec.invRms = inv();
    spec.invRms->isVirtual = true;
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsTrailingThreeDimsOfRankFive)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 3, 4, 2, 2});
    shape(spec.scale, {1, 1, 4, 2, 2});
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsLastDimScale)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 3, 4, 4});
    shape(spec.scale, {1, 1, 1, 4});
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsAllOnesScale)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 1, 1, 1});
    shape(spec.scale, {1, 1, 1, 1});
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsRankTwo)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {2, 4});
    shape(spec.scale, {1, 4});
    EXPECT_TRUE(isAccepted(spec));
}

// Workaround for ALMIOPEN-3569 (see Workarounds.hpp): MIOpen's T5 forward grid overflows at
// 2^24 rows.
TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsRowCountJustBelowLimit)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {16777215, 4});
    shape(spec.scale, {1, 4});
    EXPECT_TRUE(isAccepted(spec));
}

// Workaround for ALMIOPEN-3569 (see Workarounds.hpp): MIOpen's T5 forward grid overflows at
// 2^24 rows.
TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesRowCountAtLimit)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {16777216, 4});
    shape(spec.scale, {1, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "at most 16777215 rows are supported"));
}

// Workaround for ALMIOPEN-3569 (see Workarounds.hpp): verify multi-axis (k > 1) outer products
// accumulate across all leading dimensions rather than checking only xDims[0].
TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsMultiAxisRowCountJustBelowLimit)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {4096, 4095, 4});
    shape(spec.scale, {1, 1, 4});
    EXPECT_TRUE(isAccepted(spec));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, DeclinesMultiAxisRowCountAtLimit)
{
    RMSNormFwdGraphSpec spec;
    shape(spec.x, {4096, 4096, 4});
    shape(spec.scale, {1, 1, 4});
    EXPECT_TRUE(isDeclinedWith(spec, "at most 16777215 rows are supported"));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, IsSupportedReturnsFalseForDeclinedGraph)
{
    RMSNormFwdGraphSpec spec;
    spec.bias = RMSNormTensorSpec{6, DataType::FLOAT, {1, 3, 4, 4}};
    const auto builder = createRMSNormFwdGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_FALSE(checks::isSupported(graph));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, IsSupportedReturnsTrueForServedGraph)
{
    const RMSNormFwdGraphSpec spec;
    const auto builder = createRMSNormFwdGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(checks::isSupported(graph));
}

TEST(TestMiopenRMSNormFwdApplicabilityChecks, AcceptsEveryForwardPhase)
{
    for(const auto phase : {NormFwdPhase::NOT_SET, NormFwdPhase::INFERENCE, NormFwdPhase::TRAINING})
    {
        RMSNormFwdGraphSpec spec;
        spec.phase = phase;
        EXPECT_TRUE(isAccepted(spec)) << static_cast<int>(phase);
    }
}
