// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "harness/TestSettings.hpp"
#include "harness/input-init/FillRecipe.hpp"
#include "harness/tolerance/ConvDynamicTolerance.hpp"
#include "harness/tolerance/DynamicToleranceCommon.hpp"
#include "harness/tolerance/DynamicToleranceDispatcher.hpp"

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

using namespace hipdnn_flatbuffers_sdk::data_objects;
namespace fb = hipdnn_flatbuffers_sdk::flatbuffer_utilities;
namespace tol = hipdnn_integration_tests::tolerance;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_integration_tests::FillRecipe;
using hipdnn_integration_tests::TestSettings;
using hipdnn_test_sdk::utilities::claimScratchDirectory;

namespace
{

template <typename T>
std::shared_ptr<Tensor<T>> makeFilledTensor(const std::vector<int64_t>& dims,
                                            const std::vector<float>& pattern)
{
    auto tensor = std::make_shared<Tensor<T>>(dims);
    auto* data = static_cast<T*>(tensor->rawHostData());
    const size_t count = tensor->elementCount();
    for(size_t i = 0; i < count; ++i)
    {
        const float value = pattern[i % pattern.size()];
        if constexpr(std::is_same_v<T, float>)
        {
            data[i] = value;
        }
        else
        {
            data[i] = static_cast<T>(value);
        }
    }
    return tensor;
}

} // namespace

TEST(TestDynamicToleranceCommon, RecipeMomentsComputesUniformMeanVarianceMinMax)
{
    const auto zeroToTwo = tol::recipeMoments(FillRecipe::free(0.0f, 2.0f));
    EXPECT_DOUBLE_EQ(zeroToTwo.mean, 1.0);
    EXPECT_DOUBLE_EQ(zeroToTwo.variance, 4.0 / 12.0);
    EXPECT_DOUBLE_EQ(zeroToTwo.meanSquare, 4.0 / 3.0);
    EXPECT_DOUBLE_EQ(zeroToTwo.minVal, 0.0);
    EXPECT_DOUBLE_EQ(zeroToTwo.maxVal, 2.0);
    EXPECT_DOUBLE_EQ(zeroToTwo.maxAbs, 2.0);
    EXPECT_FALSE(zeroToTwo.constant);

    const auto negOneToThree = tol::recipeMoments(FillRecipe::free(-1.0f, 3.0f));
    EXPECT_DOUBLE_EQ(negOneToThree.mean, 1.0);
    EXPECT_DOUBLE_EQ(negOneToThree.variance, 16.0 / 12.0);
    EXPECT_DOUBLE_EQ(negOneToThree.meanSquare, 7.0 / 3.0);
    EXPECT_DOUBLE_EQ(negOneToThree.minVal, -1.0);
    EXPECT_DOUBLE_EQ(negOneToThree.maxVal, 3.0);
    EXPECT_DOUBLE_EQ(negOneToThree.maxAbs, 3.0);
    EXPECT_FALSE(negOneToThree.constant);
}

TEST(TestDynamicToleranceCommon, RecipeMomentsComputesFixedAndValueListMoments)
{
    const auto fixed = tol::recipeMoments(FillRecipe::fixed(-2.5f));
    EXPECT_DOUBLE_EQ(fixed.mean, -2.5);
    EXPECT_DOUBLE_EQ(fixed.variance, 0.0);
    EXPECT_DOUBLE_EQ(fixed.meanSquare, 6.25);
    EXPECT_DOUBLE_EQ(fixed.minVal, -2.5);
    EXPECT_DOUBLE_EQ(fixed.maxVal, -2.5);
    EXPECT_DOUBLE_EQ(fixed.maxAbs, 2.5);
    EXPECT_TRUE(fixed.constant);

    const auto intList = tol::recipeMoments(FillRecipe::values(std::vector<int64_t>{3, -4}));
    EXPECT_DOUBLE_EQ(intList.mean, -0.5);
    EXPECT_DOUBLE_EQ(intList.variance, 12.25);
    EXPECT_DOUBLE_EQ(intList.meanSquare, 12.5);
    EXPECT_DOUBLE_EQ(intList.minVal, -4.0);
    EXPECT_DOUBLE_EQ(intList.maxVal, 3.0);
    EXPECT_DOUBLE_EQ(intList.maxAbs, 4.0);
    EXPECT_FALSE(intList.constant);

    const auto doubleList
        = tol::recipeMoments(FillRecipe::values(std::vector<double>{0.5, -1.5, 2.5}));
    EXPECT_DOUBLE_EQ(doubleList.mean, 0.5);
    EXPECT_DOUBLE_EQ(doubleList.variance, 8.0 / 3.0);
    EXPECT_DOUBLE_EQ(doubleList.meanSquare, 8.75 / 3.0);
    EXPECT_DOUBLE_EQ(doubleList.minVal, -1.5);
    EXPECT_DOUBLE_EQ(doubleList.maxVal, 2.5);
    EXPECT_DOUBLE_EQ(doubleList.maxAbs, 2.5);
    EXPECT_FALSE(doubleList.constant);
}

TEST(TestDynamicToleranceCommon, BakedMomentsComputesFiniteAndRejectsNonFinite)
{
    const std::vector<int64_t> ones = {1};

    flatbuffers::FlatBufferBuilder finiteBuilder;
    const auto finiteTensor
        = CreateTensorAttributesDirect(finiteBuilder,
                                       0,
                                       "scale",
                                       DataType::FLOAT,
                                       &ones,
                                       &ones,
                                       false,
                                       TensorValue::Float32Value,
                                       finiteBuilder.CreateStruct(Float32Value(-3.5f)).Union());
    finiteBuilder.Finish(finiteTensor);
    const auto* finiteAttrs
        = flatbuffers::GetRoot<TensorAttributes>(finiteBuilder.GetBufferPointer());
    const auto finite = tol::bakedMoments(*finiteAttrs);
    ASSERT_TRUE(finite.has_value());
    EXPECT_DOUBLE_EQ(finite->mean, -3.5);
    EXPECT_DOUBLE_EQ(finite->variance, 0.0);
    EXPECT_DOUBLE_EQ(finite->meanSquare, 12.25);
    EXPECT_DOUBLE_EQ(finite->minVal, -3.5);
    EXPECT_DOUBLE_EQ(finite->maxVal, -3.5);
    EXPECT_DOUBLE_EQ(finite->maxAbs, 3.5);
    EXPECT_TRUE(finite->constant);

    for(const float bad :
        {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        flatbuffers::FlatBufferBuilder badBuilder;
        const auto badTensor
            = CreateTensorAttributesDirect(badBuilder,
                                           0,
                                           "bad",
                                           DataType::FLOAT,
                                           &ones,
                                           &ones,
                                           false,
                                           TensorValue::Float32Value,
                                           badBuilder.CreateStruct(Float32Value(bad)).Union());
        badBuilder.Finish(badTensor);
        const auto* badAttrs
            = flatbuffers::GetRoot<TensorAttributes>(badBuilder.GetBufferPointer());
        EXPECT_FALSE(tol::bakedMoments(*badAttrs).has_value());
    }

    flatbuffers::FlatBufferBuilder unbakedBuilder;
    const auto unbakedTensor
        = CreateTensorAttributesDirect(unbakedBuilder, 0, "plain", DataType::FLOAT, &ones, &ones);
    unbakedBuilder.Finish(unbakedTensor);
    const auto* unbakedAttrs
        = flatbuffers::GetRoot<TensorAttributes>(unbakedBuilder.GetBufferPointer());
    EXPECT_FALSE(tol::bakedMoments(*unbakedAttrs).has_value());
}

TEST(TestDynamicToleranceCommon, HostMomentsComputesWelfordStatsAcrossPackedAndStridedTensors)
{
    const std::vector<float> ramp = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<std::pair<std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>, DataType>>
        packed = {
            {makeFilledTensor<half>({8}, ramp), DataType::HALF},
            {makeFilledTensor<bfloat16>({8}, ramp), DataType::BFLOAT16},
            {makeFilledTensor<float>({8}, ramp), DataType::FLOAT},
            {makeFilledTensor<double>({8}, ramp), DataType::DOUBLE},
        };
    for(const auto& [tensor, dataType] : packed)
    {
        const auto moments = tol::hostMoments(*tensor, dataType);
        ASSERT_TRUE(moments.has_value()) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(moments->mean, 2.5) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(moments->variance, 1.25) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(moments->meanSquare, 7.5) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(moments->minVal, 1.0) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(moments->maxVal, 4.0) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(moments->maxAbs, 4.0) << EnumNameDataType(dataType);
        EXPECT_FALSE(moments->constant);
    }

    // Non-packed strided tensor: logical elements {1, 2, 3, 4}, gaps filled with sentinel 99.
    Tensor<half> strided({2, 2}, {4, 1});
    strided.fillWithValue(static_cast<half>(99.0f));
    float val = 1.0f;
    for(auto it = strided.begin(); it != strided.end(); ++it)
    {
        *static_cast<half*>(*it) = static_cast<half>(val);
        val += 1.0f;
    }
    const auto stridedMoments = tol::hostMoments(strided, DataType::HALF);
    ASSERT_TRUE(stridedMoments.has_value());
    EXPECT_DOUBLE_EQ(stridedMoments->mean, 2.5);
    EXPECT_DOUBLE_EQ(stridedMoments->variance, 1.25);
    EXPECT_DOUBLE_EQ(stridedMoments->meanSquare, 7.5);
    EXPECT_DOUBLE_EQ(stridedMoments->minVal, 1.0);
    EXPECT_DOUBLE_EQ(stridedMoments->maxVal, 4.0);
    EXPECT_DOUBLE_EQ(stridedMoments->maxAbs, 4.0);
    EXPECT_FALSE(stridedMoments->constant);

    for(const float bad : {std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity()})
    {
        const auto badTensor = makeFilledTensor<float>({4}, {1.0f, bad, 3.0f, 4.0f});
        EXPECT_FALSE(tol::hostMoments(*badTensor, DataType::FLOAT).has_value());
    }
}

TEST(TestDynamicToleranceCommon, EpilogueWalkerBackwardActivationSkipsForwardInputQuery)
{
    constexpr int64_t DY_UID = 0;
    constexpr int64_t W_UID = 1;
    constexpr int64_t DX_UID = 2;
    constexpr int64_t ACT_X_UID = 3;
    constexpr int64_t OUT_UID = 4;

    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {1, 4, 4, 4};
    const std::vector<int64_t> wDims = {4, 4, 3, 3};
    const std::vector<int64_t> ones = {1, 1, 1, 1};
    const std::vector<int64_t> zeros = {0, 0};
    const std::vector<int64_t> strideDilation = {1, 1};

    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, DY_UID, "dy", DataType::HALF, &ones, &dims, false),
        CreateTensorAttributesDirect(b, W_UID, "w", DataType::HALF, &ones, &wDims, false),
        CreateTensorAttributesDirect(b, DX_UID, "dx", DataType::FLOAT, &ones, &dims, true),
        CreateTensorAttributesDirect(b, ACT_X_UID, "act_x", DataType::FLOAT, &ones, &dims, false),
        CreateTensorAttributesDirect(b, OUT_UID, "out", DataType::HALF, &ones, &dims, false),
    };

    const auto dgrad = CreateConvolutionBwdAttributesDirect(b,
                                                            DY_UID,
                                                            W_UID,
                                                            DX_UID,
                                                            &zeros,
                                                            &zeros,
                                                            &strideDilation,
                                                            &strideDilation,
                                                            ConvMode::CROSS_CORRELATION);
    const auto reluBwd = CreatePointwiseAttributes(b,
                                                   PointwiseMode::RELU_BWD,
                                                   flatbuffers::nullopt,
                                                   flatbuffers::nullopt,
                                                   flatbuffers::nullopt,
                                                   flatbuffers::nullopt,
                                                   DX_UID,
                                                   ACT_X_UID,
                                                   flatbuffers::nullopt,
                                                   OUT_UID);
    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(
            b, "dgrad", DataType::FLOAT, NodeAttributes::ConvolutionBwdAttributes, dgrad.Union()),
        CreateNodeDirect(
            b, "relu_bwd", DataType::HALF, NodeAttributes::PointwiseAttributes, reluBwd.Union()),
    };
    const auto graph = CreateGraphDirect(
        b, "corr27", DataType::FLOAT, DataType::HALF, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);
    const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());

    bool queriedActX = false;
    const tol::InputMomentsLookup lookup = [&](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == ACT_X_UID)
        {
            queriedActX = true;
            return std::nullopt;
        }
        return tol::InputMoments{1.0, 1.0};
    };

    tol::EpilogueWalkConfig config;
    config.primaryNodeIndex = 0;
    config.primaryOutputUid = DX_UID;
    config.primaryInputUids = {DY_UID, W_UID};
    config.primarySigma = 18.0;
    config.gradedOutputUid = OUT_UID;
    config.allowBackwardActivations = true;

    const auto walk = tol::FusedPointwiseEpilogueWalker::walk(wrapper, lookup, config);
    EXPECT_FALSE(queriedActX);
    ASSERT_TRUE(walk.has_value());
    EXPECT_DOUBLE_EQ(walk->outputScale, 1.0);
    ASSERT_EQ(walk->roundingPoints.size(), 1u);
    EXPECT_DOUBLE_EQ(walk->roundingPoints[0].epsilon, std::ldexp(1.0, -10));
    EXPECT_DOUBLE_EQ(walk->roundingPoints[0].magnitude, 18.0);
    EXPECT_DOUBLE_EQ(walk->roundingPoints[0].slope, 1.0);
}

TEST(TestDynamicToleranceCommon, EpilogueWalkerSumsCoherentPathOutputScales)
{
    constexpr int64_t A_UID = 0;
    constexpr int64_t B_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t MUL_OUT_UID = 4;
    constexpr int64_t OUT_UID = 5;

    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {4, 4};
    const std::vector<int64_t> scalarDims = {1, 1};
    const std::vector<int64_t> ones = {1, 1};

    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, A_UID, "a", DataType::HALF, &ones, &dims, false),
        CreateTensorAttributesDirect(b, B_UID, "b", DataType::HALF, &ones, &dims, false),
        CreateTensorAttributesDirect(b, Y_UID, "y", DataType::FLOAT, &ones, &dims, true),
        CreateTensorAttributesDirect(b,
                                     SCALE_UID,
                                     "scale",
                                     DataType::FLOAT,
                                     &ones,
                                     &scalarDims,
                                     false,
                                     TensorValue::Float32Value,
                                     b.CreateStruct(Float32Value(0.5f)).Union()),
        CreateTensorAttributesDirect(
            b, MUL_OUT_UID, "mul_out", DataType::FLOAT, &ones, &dims, true),
        CreateTensorAttributesDirect(b, OUT_UID, "out", DataType::HALF, &ones, &dims, false),
    };

    const auto matmul = CreateMatmulAttributes(b, A_UID, B_UID, Y_UID);
    const auto mul = CreatePointwiseAttributes(b,
                                               PointwiseMode::MUL,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               Y_UID,
                                               SCALE_UID,
                                               flatbuffers::nullopt,
                                               MUL_OUT_UID);
    const auto add = CreatePointwiseAttributes(b,
                                               PointwiseMode::ADD,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               MUL_OUT_UID,
                                               Y_UID,
                                               flatbuffers::nullopt,
                                               OUT_UID);
    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(
            b, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmul.Union()),
        CreateNodeDirect(
            b, "mul", DataType::FLOAT, NodeAttributes::PointwiseAttributes, mul.Union()),
        CreateNodeDirect(
            b, "add", DataType::FLOAT, NodeAttributes::PointwiseAttributes, add.Union()),
    };
    const auto graph = CreateGraphDirect(
        b, "coherent", DataType::FLOAT, DataType::HALF, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);
    const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return tol::InputMoments{1.0, 1.0}; };

    tol::EpilogueWalkConfig config;
    config.primaryNodeIndex = 0;
    config.primaryOutputUid = Y_UID;
    config.primaryInputUids = {A_UID, B_UID};
    config.primarySigma = 4.0;
    config.gradedOutputUid = OUT_UID;

    const auto walk = tol::FusedPointwiseEpilogueWalker::walk(wrapper, lookup, config);
    ASSERT_TRUE(walk.has_value());
    EXPECT_DOUBLE_EQ(walk->outputScale, 1.5);
    EXPECT_TRUE(walk->roundingPoints.empty());
}

TEST(TestDynamicToleranceCommon, DispatcherRoutesConvAndAppliesSettingsOverrides)
{
    constexpr int64_t X_UID = 0;
    constexpr int64_t W_UID = 1;
    constexpr int64_t Y_UID = 2;

    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> xDims = {2, 16, 8, 8};
    const std::vector<int64_t> wDims = {32, 16, 3, 3};
    const std::vector<int64_t> yDims = {2, 32, 6, 6};
    const std::vector<int64_t> ones = {1, 1, 1, 1};
    const std::vector<int64_t> zeros = {0, 0};
    const std::vector<int64_t> strideDilation = {1, 1};

    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, X_UID, "x", DataType::FLOAT, &ones, &xDims, false),
        CreateTensorAttributesDirect(b, W_UID, "w", DataType::FLOAT, &ones, &wDims, false),
        CreateTensorAttributesDirect(b, Y_UID, "y", DataType::FLOAT, &ones, &yDims, false),
    };
    const auto conv = CreateConvolutionFwdAttributesDirect(b,
                                                           X_UID,
                                                           W_UID,
                                                           Y_UID,
                                                           &zeros,
                                                           &zeros,
                                                           &strideDilation,
                                                           &strideDilation,
                                                           ConvMode::CROSS_CORRELATION);
    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(
            b, "conv", DataType::FLOAT, NodeAttributes::ConvolutionFwdAttributes, conv.Union()),
    };
    const auto graph = CreateGraphDirect(
        b, "conv_fwd", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);
    const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());

    int queryCount = 0;
    const tol::InputMomentsLookup lookup = [&](int64_t) -> std::optional<tol::InputMoments> {
        ++queryCount;
        return tol::recipeMoments(FillRecipe::free(-1.0f, 1.0f));
    };

    tol::DynamicToleranceDispatcher defaultDispatcher(wrapper, lookup, nullptr, "");
    const auto defaultTol = defaultDispatcher.toleranceFor(Y_UID, DataType::FLOAT);
    ASSERT_TRUE(defaultTol.has_value());
    EXPECT_EQ(queryCount, 2);

    // Calling again for the same UID uses the cached ConvErrorScale without re-querying inputs.
    const auto cachedTol = defaultDispatcher.toleranceFor(Y_UID, DataType::FLOAT);
    ASSERT_TRUE(cachedTol.has_value());
    EXPECT_EQ(queryCount, 2);
    EXPECT_DOUBLE_EQ(cachedTol->atol, defaultTol->atol);
    EXPECT_DOUBLE_EQ(cachedTol->rtol, defaultTol->rtol);

    const auto dir = claimScratchDirectory("dynamic_tolerance_common");
    const auto settingsPath = dir.path() / "settings.toml";
    {
        std::ofstream ofs(settingsPath);
        ofs << R"(
[meta]
version = 1

[conv_fwd_tolerance.float]
summation_order = 12.0

[conv_fwd_tolerance.float.gfx90a]
summation_order = 20.0
)";
    }
    const TestSettings settings(settingsPath);

    tol::DynamicToleranceDispatcher genericDispatcher(
        wrapper, lookup, &settings, "gfx942:sramecc+:xnack-");
    const auto genericTol = genericDispatcher.toleranceFor(Y_UID, DataType::FLOAT);
    ASSERT_TRUE(genericTol.has_value());
    EXPECT_GT(genericTol->atol, defaultTol->atol);
    EXPECT_GT(genericTol->rtol, defaultTol->rtol);

    tol::DynamicToleranceDispatcher archDispatcher(
        wrapper, lookup, &settings, "gfx90a:sramecc+:xnack-");
    const auto archTol = archDispatcher.toleranceFor(Y_UID, DataType::FLOAT);
    ASSERT_TRUE(archTol.has_value());
    EXPECT_GT(archTol->atol, genericTol->atol);
    EXPECT_GT(archTol->rtol, genericTol->rtol);
}

TEST(TestDynamicToleranceCommon, DispatcherReturnsNulloptForUnmodeledOperations)
{
    constexpr int64_t IN0_UID = 0;
    constexpr int64_t IN1_UID = 1;
    constexpr int64_t OUT_UID = 2;

    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {4, 4};
    const std::vector<int64_t> ones = {1, 1};
    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, IN0_UID, "in0", DataType::HALF, &ones, &dims, false),
        CreateTensorAttributesDirect(b, IN1_UID, "in1", DataType::HALF, &ones, &dims, false),
        CreateTensorAttributesDirect(b, OUT_UID, "out", DataType::HALF, &ones, &dims, false),
    };
    const std::vector<int64_t> inputUids = {IN0_UID, IN1_UID};
    const std::vector<int64_t> outputUids = {OUT_UID};
    const auto customOp
        = CreateCustomOpAttributesDirect(b, "example.unmodeled", &inputUids, &outputUids);
    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(
            b, "custom_op", DataType::FLOAT, NodeAttributes::CustomOpAttributes, customOp.Union()),
    };
    const auto graph = CreateGraphDirect(
        b, "custom_op", DataType::FLOAT, DataType::HALF, DataType::HALF, &tensors, &nodes);
    b.Finish(graph);
    const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return tol::InputMoments{1.0, 1.0}; };
    tol::DynamicToleranceDispatcher dispatcher(wrapper, lookup, nullptr, "");
    EXPECT_FALSE(dispatcher.toleranceFor(OUT_UID, DataType::HALF).has_value());
    EXPECT_FALSE(dispatcher.toleranceFor(OUT_UID, DataType::DOUBLE).has_value());
}

// NOLINTEND(readability-identifier-naming)
