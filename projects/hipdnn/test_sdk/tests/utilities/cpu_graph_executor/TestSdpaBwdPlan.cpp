// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "SdpaGraphUtils.hpp"
#include "SdpaTensorBundles.hpp"
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/PhiloxDropoutMask.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaBwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

namespace
{

// Builds a minimal single-node SDPA-backward flatbuffer graph directly, for the mask cases the
// frontend cannot express (a mask tensor of dtype UNSET, or an attn_mask_tensor_uid with no
// tensor behind it). All tensors are packed float [1, 2, 4, 8] (stats is FLOAT [1, 2, 4, 1]);
// the q/k/v/o/dO/stats/dq/dk/dv uids are filled into `attrs` here.
// Fixed UIDs: Q=1, K=2, V=3, O=4, dO=5, Stats=6, dQ=7, dK=8, dV=9, Mask=10.
//
// When `maskDataType` is engaged (any dtype, including DataType::UNSET), a [1, 1, 4, 4] mask
// tensor of that dtype is added under uid 10 and attrs.attn_mask_tensor_uid is set to 10. When
// disengaged the mask is left as `attrs` has it, so a caller-set attn_mask_tensor_uid dangles.
struct RawDbiasSpec
{
    DataType dataType;
    std::vector<int64_t> dims;
};

// An extra tensor the caller wires into `attrs` itself (dropout mask / scales).
struct RawBwdExtraTensor
{
    int64_t uid;
    DataType dataType;
    std::vector<int64_t> dims;
};

// When `dBias` is engaged, a dBias output tensor with that dtype and dims is added under uid 11
// and attrs.dbias_tensor_uid is set to 11. `extras` are added as given. `ioDataType` is the dtype
// of q/k/v/o/dO/dQ/dK/dV.
flatbuffers::FlatBufferBuilder
    makeRawSdpaBwdGraph(SdpaBackwardAttributesT attrs,
                        std::optional<DataType> maskDataType = std::nullopt,
                        const std::optional<RawDbiasSpec>& dBias = std::nullopt,
                        const std::vector<int64_t>& statsDims = {1, 2, 4, 1},
                        DataType statsDataType = DataType::FLOAT,
                        const std::vector<RawBwdExtraTensor>& extras = {},
                        DataType ioDataType = DataType::FLOAT)
{
    constexpr int64_t DBIAS_UID = 11;
    constexpr int64_t Q_UID = 1;
    constexpr int64_t K_UID = 2;
    constexpr int64_t V_UID = 3;
    constexpr int64_t O_UID = 4;
    constexpr int64_t DO_UID = 5;
    constexpr int64_t STATS_UID = 6;
    constexpr int64_t DQ_UID = 7;
    constexpr int64_t DK_UID = 8;
    constexpr int64_t DV_UID = 9;
    constexpr int64_t MASK_UID = 10;
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    const auto statsStrides = hipdnn_data_sdk::utilities::generateStrides(statsDims);
    const std::vector<int64_t> maskDims = {1, 1, 4, 4};
    const auto maskStrides = hipdnn_data_sdk::utilities::generateStrides(maskDims);

    attrs.q_tensor_uid = Q_UID;
    attrs.k_tensor_uid = K_UID;
    attrs.v_tensor_uid = V_UID;
    attrs.o_tensor_uid = O_UID;
    attrs.do_tensor_uid = DO_UID;
    attrs.stats_tensor_uid = STATS_UID;
    attrs.dq_tensor_uid = DQ_UID;
    attrs.dk_tensor_uid = DK_UID;
    attrs.dv_tensor_uid = DV_UID;
    if(maskDataType.has_value())
    {
        attrs.attn_mask_tensor_uid = MASK_UID;
    }

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    const auto addTensor = [&](int64_t uid,
                               const char* name,
                               DataType dataType,
                               const std::vector<int64_t>& tensorStrides,
                               const std::vector<int64_t>& tensorDims) {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, uid, name, dataType, &tensorStrides, &tensorDims));
    };
    addTensor(Q_UID, "Q", ioDataType, strides, dims);
    addTensor(K_UID, "K", ioDataType, strides, dims);
    addTensor(V_UID, "V", ioDataType, strides, dims);
    addTensor(O_UID, "O", ioDataType, strides, dims);
    addTensor(DO_UID, "dO", ioDataType, strides, dims);
    addTensor(STATS_UID, "Stats", statsDataType, statsStrides, statsDims);
    addTensor(DQ_UID, "dQ", ioDataType, strides, dims);
    addTensor(DK_UID, "dK", ioDataType, strides, dims);
    addTensor(DV_UID, "dV", ioDataType, strides, dims);
    if(maskDataType.has_value())
    {
        addTensor(MASK_UID, "Mask", maskDataType.value(), maskStrides, maskDims);
    }
    std::vector<int64_t> dBiasStrides;
    if(dBias.has_value())
    {
        attrs.dbias_tensor_uid = DBIAS_UID;
        dBiasStrides = hipdnn_data_sdk::utilities::generateStrides(dBias->dims);
        addTensor(DBIAS_UID, "dBias", dBias->dataType, dBiasStrides, dBias->dims);
    }
    std::vector<std::vector<int64_t>> extraStrides;
    extraStrides.reserve(extras.size());
    for(const auto& extra : extras)
    {
        extraStrides.push_back(hipdnn_data_sdk::utilities::generateStrides(extra.dims));
        addTensor(extra.uid, "extra", extra.dataType, extraStrides.back(), extra.dims);
    }

    const auto sdpaAttrs = CreateSdpaBackwardAttributes(builder, &attrs);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_bwd_node",
                                     DataType::FLOAT,
                                     NodeAttributes::SdpaBackwardAttributes,
                                     sdpaAttrs.Union()));
    const auto graph = CreateGraphDirect(builder,
                                         "SdpaBwdRawGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);
    return builder;
}

} // namespace

TEST(TestSdpaBwdPlan, ExecutePlan)
{
    // [B=1, H=2, Sq=4, Skv=4, D=8] — standard MHA (numHeads == numKvHeads)
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    const unsigned int seed = getGlobalTestSeed();
    SdpaBwdTensorBundle<float> planTensorBundle(qDims, kDims, vDims, seed);
    SdpaBwdTensorBundle<float> directTensorBundle(qDims, kDims, vDims, seed);

    // O and Stats (LSE) must be the actual forward-pass output for Q/K/V:
    // the backward math uses O for the correction term D = sum(dO * O), and
    // SdpaBwdPlan always forwards Stats to backward() as the LSE tensor.
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        planTensorBundle.qTensor,
        planTensorBundle.kTensor,
        planTensorBundle.vTensor,
        planTensorBundle.oTensor,
        SdpaFwdOptions<float>{}.setMask(noMask).setLse(&planTensorBundle.statsTensor));
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        directTensorBundle.qTensor,
        directTensorBundle.kTensor,
        directTensorBundle.vTensor,
        directTensorBundle.oTensor,
        SdpaFwdOptions<float>{}.setMask(noMask).setLse(&directTensorBundle.statsTensor));

    auto graphTuple = buildSdpaBwdGraph(planTensorBundle, DataType::FLOAT);
    const auto& graph = std::get<0>(graphTuple);
    const auto& variantPack = std::get<1>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const SdpaBwdPlanBuilder builder;
    const auto builtPlan = builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));
    builtPlan->execute(variantPack);

    CpuFpReferenceSdpa::backward<float, float, float, float, float, float, float, float>(
        directTensorBundle.qTensor,
        directTensorBundle.kTensor,
        directTensorBundle.vTensor,
        directTensorBundle.oTensor,
        directTensorBundle.doTensor,
        directTensorBundle.dqTensor,
        directTensorBundle.dkTensor,
        directTensorBundle.dvTensor,
        SdpaBwdOptions<float>{}.setLse(&directTensorBundle.statsTensor));

    const float tolerance = 1e-4f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dqTensor, planTensorBundle.dqTensor));
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dkTensor, planTensorBundle.dkTensor));
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dvTensor, planTensorBundle.dvTensor));
}

TEST(TestSdpaBwdPlan, ExecutePlanWithRuntimeScaleFromPack)
{
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    const unsigned int seed = getGlobalTestSeed();
    SdpaBwdTensorBundle<float> planTensorBundle(qDims, kDims, vDims, seed);
    SdpaBwdTensorBundle<float> directTensorBundle(qDims, kDims, vDims, seed);

    // Pure runtime pass-by-value scale delivered through the variant pack.
    // O and Stats (LSE) must be the actual forward-pass output computed with
    // the same scale, since SdpaBwdPlan always forwards Stats as the LSE tensor.
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    float scaleHostValue = 0.25f;
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        planTensorBundle.qTensor,
        planTensorBundle.kTensor,
        planTensorBundle.vTensor,
        planTensorBundle.oTensor,
        SdpaFwdOptions<float>{}
            .setScale(scaleHostValue)
            .setMask(noMask)
            .setLse(&planTensorBundle.statsTensor));
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        directTensorBundle.qTensor,
        directTensorBundle.kTensor,
        directTensorBundle.vTensor,
        directTensorBundle.oTensor,
        SdpaFwdOptions<float>{}
            .setScale(scaleHostValue)
            .setMask(noMask)
            .setLse(&directTensorBundle.statsTensor));
    auto graphTuple = buildSdpaBwdGraph(
        planTensorBundle, DataType::FLOAT, /*runtimeScaleHostPtr=*/&scaleHostValue);
    const auto& graph = std::get<0>(graphTuple);
    const auto& variantPack = std::get<1>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaBackwardAttributes();
    ASSERT_TRUE(nodeAttributes->scale_tensor_uid().has_value());

    const SdpaBwdPlanBuilder builder;
    const auto builtPlan = builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));
    builtPlan->execute(variantPack);

    // Direct reference with the same explicit scale value.
    CpuFpReferenceSdpa::backward<float, float, float, float, float, float, float, float>(
        directTensorBundle.qTensor,
        directTensorBundle.kTensor,
        directTensorBundle.vTensor,
        directTensorBundle.oTensor,
        directTensorBundle.doTensor,
        directTensorBundle.dqTensor,
        directTensorBundle.dkTensor,
        directTensorBundle.dvTensor,
        SdpaBwdOptions<float>{}.setScale(scaleHostValue).setLse(&directTensorBundle.statsTensor));

    const float tolerance = 1e-4f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dqTensor, planTensorBundle.dqTensor));
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dkTensor, planTensorBundle.dkTensor));
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dvTensor, planTensorBundle.dvTensor));
}

namespace
{

struct MaskSpelling
{
    bool causalMask;
    bool causalMaskBottomRight;
    std::optional<int64_t> leftBound;
    std::optional<int64_t> rightBound;
    hipdnn_frontend::DiagonalAlignment alignment;
};

struct DeprecatedCausalMaskMergeCase
{
    const char* name;
    MaskSpelling deprecated;
    int64_t mergedLeftBound;
    int64_t mergedRightBound;
    hipdnn_frontend::DiagonalAlignment mergedAlignment;
};

class TestSdpaBwdPlanDeprecatedCausalMask : public TestWithParam<DeprecatedCausalMaskMergeCase>
{
};

void executeSdpaBwdPlan(SdpaBwdTensorBundle<float>& bundle, const MaskSpelling& mask)
{
    auto graphTuple = buildSdpaBwdGraph(bundle,
                                        DataType::FLOAT,
                                        /*runtimeScaleHostPtr=*/nullptr,
                                        mask.causalMask,
                                        mask.causalMaskBottomRight,
                                        mask.leftBound,
                                        mask.rightBound,
                                        mask.alignment);
    const auto& graph = std::get<0>(graphTuple);
    const auto& variantPack = std::get<1>(graphTuple);
    auto [bin, err] = graph->to_binary();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    const GraphWrapper wrapper(bin.data(), bin.size());

    const SdpaBwdPlanBuilder builder;
    builder.buildNodePlan(wrapper, wrapper.getNode(0))->execute(variantPack);
}

} // namespace

TEST_P(TestSdpaBwdPlanDeprecatedCausalMask, MatchesMergedExplicitBounds)
{
    const auto& param = GetParam();
    // Sq != Skv so TOP_LEFT and BOTTOM_RIGHT alignments produce different gradients.
    const std::vector<int64_t> qDims = {1, 2, 2, 8};
    const std::vector<int64_t> kvDims = {1, 2, 4, 8};
    const unsigned int seed = getGlobalTestSeed();
    SdpaBwdTensorBundle<float> deprecatedBundle(qDims, kvDims, kvDims, seed);
    SdpaBwdTensorBundle<float> mergedBundle(qDims, kvDims, kvDims, seed);

    const bool mergedTopLeft
        = param.mergedAlignment == hipdnn_frontend::DiagonalAlignment::TOP_LEFT;
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    for(auto* bundle : {&deprecatedBundle, &mergedBundle})
    {
        CpuFpReferenceSdpa::forward<float, float, float, float>(
            bundle->qTensor,
            bundle->kTensor,
            bundle->vTensor,
            bundle->oTensor,
            SdpaFwdOptions<float>{}
                .setMask(noMask)
                .setBand(param.mergedLeftBound, param.mergedRightBound, mergedTopLeft)
                .setLse(&bundle->statsTensor));
    }

    executeSdpaBwdPlan(deprecatedBundle, param.deprecated);
    executeSdpaBwdPlan(
        mergedBundle,
        {false, false, param.mergedLeftBound, param.mergedRightBound, param.mergedAlignment});

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(deprecatedBundle.dqTensor, mergedBundle.dqTensor));
    EXPECT_TRUE(exactValidation.allClose(deprecatedBundle.dkTensor, mergedBundle.dkTensor));
    EXPECT_TRUE(exactValidation.allClose(deprecatedBundle.dvTensor, mergedBundle.dvTensor));
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestSdpaBwdPlanDeprecatedCausalMask,
    Values(
        DeprecatedCausalMaskMergeCase{
            "Causal",
            {true, false, std::nullopt, std::nullopt, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            -1,
            0,
            hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
        DeprecatedCausalMaskMergeCase{
            "BottomRight",
            {false, true, std::nullopt, std::nullopt, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            -1,
            0,
            hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT},
        DeprecatedCausalMaskMergeCase{"CausalWithBottomRightAlignment",
                                      {true,
                                       false,
                                       std::nullopt,
                                       std::nullopt,
                                       hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT},
                                      -1,
                                      0,
                                      hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT},
        DeprecatedCausalMaskMergeCase{
            "CausalWithLeftBound",
            {true, false, 1, std::nullopt, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            1,
            0,
            hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
        DeprecatedCausalMaskMergeCase{
            "CausalWithUnboundedRight",
            {true, false, std::nullopt, -1, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            -1,
            0,
            hipdnn_frontend::DiagonalAlignment::TOP_LEFT}),
    [](const TestParamInfo<DeprecatedCausalMaskMergeCase>& info) {
        return std::string(info.param.name);
    });

TEST(TestSdpaBwdPlan, BothDeprecatedCausalMasksThrow)
{
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    SdpaBwdTensorBundle<float> bundle(dims, dims, dims, getGlobalTestSeed());

    // The frontend rejects the pair, so the second flag is set on the serialized graph, as a
    // graph that bypasses the frontend would carry it.
    auto graphTuple = buildSdpaBwdGraph(bundle,
                                        DataType::FLOAT,
                                        /*runtimeScaleHostPtr=*/nullptr,
                                        /*causalMask=*/true,
                                        /*causalMaskBottomRight=*/false);
    const auto& graph = std::get<0>(graphTuple);
    auto [bin, err] = graph->to_binary();
    ASSERT_TRUE(err.is_good()) << err.get_message();

    const auto graphT = std::unique_ptr<GraphT>(GetGraph(bin.data())->UnPack());
    auto* attrs = graphT->nodes.front()->attributes.AsSdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);
    attrs->causal_mask_bottom_right = true;
    flatbuffers::FlatBufferBuilder bothFlags;
    bothFlags.Finish(CreateGraph(bothFlags, graphT.get()));
    const GraphWrapper wrapper(bothFlags.GetBufferPointer(), bothFlags.GetSize());

    const SdpaBwdPlanBuilder builder;
    EXPECT_THROW(builder.buildNodePlan(wrapper, wrapper.getNode(0)), std::invalid_argument);
}

namespace
{

template <class MaskT>
std::vector<uint8_t> serializeSdpaBwdGraph(SdpaBwdTensorBundle<float, MaskT>& bundle,
                                           std::unordered_map<int64_t, void*>* variantPack
                                           = nullptr)
{
    auto graphTuple = buildSdpaBwdGraph(bundle, DataType::FLOAT);
    if(variantPack != nullptr)
    {
        *variantPack = std::get<1>(graphTuple);
    }
    auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
    EXPECT_TRUE(serErr.is_good()) << serErr.get_message();
    return serializedGraph;
}

// Runs the bundle's graph through the CPU reference executor (registry -> plan).
template <class MaskT>
void executeSdpaBwd(SdpaBwdTensorBundle<float, MaskT>& bundle)
{
    std::unordered_map<int64_t, void*> variantPack;
    auto serializedGraph = serializeSdpaBwdGraph(bundle, &variantPack);
    CpuReferenceGraphExecutor executor;
    executor.execute(serializedGraph.data(), serializedGraph.size(), variantPack);
}

} // namespace

template <class MaskT>
class SdpaBwdPlanMaskDtype : public Test
{
};

using SupportedMaskTypes
    = Types<float, hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::bfloat16>;
TYPED_TEST_SUITE(SdpaBwdPlanMaskDtype, SupportedMaskTypes, );

// A half/bfloat16 mask must give exactly the gradients of the same graph with a float mask
// holding the same values. Reading the mask buffer as float instead gives different gradients.
TYPED_TEST(SdpaBwdPlanMaskDtype, GradientsMatchFloatMask)
{
    const unsigned int seed = getGlobalTestSeed();

    SdpaBwdTensorBundle<float, float> floatMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS, seed);
    emplaceNonUniformMask(floatMaskBundle);
    ASSERT_NO_FATAL_FAILURE(executeSdpaBwd(floatMaskBundle));

    SdpaBwdTensorBundle<float, TypeParam> typedMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS, seed);
    emplaceNonUniformMask(typedMaskBundle);
    ASSERT_NO_FATAL_FAILURE(executeSdpaBwd(typedMaskBundle));

    const CpuFpReferenceValidation<float> exact(EXACT_TOLERANCE, EXACT_TOLERANCE);
    EXPECT_TRUE(exact.allClose(floatMaskBundle.dqTensor, typedMaskBundle.dqTensor));
    EXPECT_TRUE(exact.allClose(floatMaskBundle.dkTensor, typedMaskBundle.dkTensor));
    EXPECT_TRUE(exact.allClose(floatMaskBundle.dvTensor, typedMaskBundle.dvTensor));

    // The mask must actually influence the gradients, otherwise the comparison is vacuous.
    SdpaBwdTensorBundle<float, float> noMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS, seed);
    ASSERT_NO_FATAL_FAILURE(executeSdpaBwd(noMaskBundle));
    EXPECT_FALSE(exact.allClose(noMaskBundle.dvTensor, typedMaskBundle.dvTensor));
}

TYPED_TEST(SdpaBwdPlanMaskDtype, ExecutorAcceptsGraph)
{
    SdpaBwdTensorBundle<float, TypeParam> bundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    emplaceNonUniformMask(bundle);
    auto serializedGraph = serializeSdpaBwdGraph(bundle);

    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(serializedGraph.data(), serializedGraph.size()));
}

TEST(TestSdpaBwdPlanMask, ExecutorAcceptsGraphWithoutMask)
{
    SdpaBwdTensorBundle<float> bundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    auto serializedGraph = serializeSdpaBwdGraph(bundle);

    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(serializedGraph.data(), serializedGraph.size()));
}

TEST(TestSdpaBwdPlanMask, UnsupportedMaskDtypeHasNoPlan)
{
    SdpaBwdTensorBundle<float, int32_t> bundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    bundle.maskTensor.emplace(std::vector<int64_t>{1, 2, 4, 6});
    std::unordered_map<int64_t, void*> variantPack;
    auto serializedGraph = serializeSdpaBwdGraph(bundle, &variantPack);

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(serializedGraph.data(), serializedGraph.size()));

    try
    {
        executor.execute(serializedGraph.data(), serializedGraph.size(), variantPack);
        FAIL() << "An INT32 mask must not resolve to a plan";
    }
    catch(const CpuReferenceNotApplicableError& e)
    {
        EXPECT_NE(std::string(e.what()).find("not applicable"), std::string::npos) << e.what();
    }
}

TEST(TestSdpaBwdPlanMask, MaskTensorWithUnsetDtypeIsNotApplicable)
{
    const auto graphBuilder = makeRawSdpaBwdGraph(SdpaBackwardAttributesT{}, DataType::UNSET);

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
    EXPECT_THROW(executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), {}),
                 CpuReferenceNotApplicableError);
}

// Attributes the backward reference does not implement must make the graph not applicable rather
// than be ignored: an ignored attribute lets a provider that also ignores it pass validation.
struct UnsupportedBwdAttributeCase
{
    const char* name;
    void (*apply)(SdpaBackwardAttributesT&);
};

class TestSdpaBwdPlanUnsupportedAttribute : public TestWithParam<UnsupportedBwdAttributeCase>
{
};

TEST(TestSdpaBwdPlan, RawBaselineGraphIsApplicable)
{
    const auto graphBuilder = makeRawSdpaBwdGraph(SdpaBackwardAttributesT{});

    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
}

// The runtime scale may be an ordinary FLOAT tensor (its host buffer is in the variant pack), as
// on the GPU. It must give the same gradients as the same scale baked as attn_scale_value.
TEST(TestSdpaBwdPlanScale, OrdinaryScaleTensorMatchesBakedScale)
{
    constexpr int64_t SCALE_UID = 20;
    constexpr float SCALE = 0.5F;
    SdpaBackwardAttributesT tensorScaleAttrs;
    tensorScaleAttrs.scale_tensor_uid = SCALE_UID;
    const auto tensorScaleGraph
        = makeRawSdpaBwdGraph(tensorScaleAttrs,
                              std::nullopt,
                              std::nullopt,
                              {1, 2, 4, 1},
                              DataType::FLOAT,
                              {RawBwdExtraTensor{SCALE_UID, DataType::FLOAT, {1, 1, 1, 1}}});
    SdpaBackwardAttributesT bakedScaleAttrs;
    bakedScaleAttrs.attn_scale_value = SCALE;
    const auto bakedScaleGraph = makeRawSdpaBwdGraph(bakedScaleAttrs);
    const auto unscaledGraph = makeRawSdpaBwdGraph(SdpaBackwardAttributesT{});

    CpuReferenceGraphExecutor executor;
    ASSERT_TRUE(
        executor.isApplicable(tensorScaleGraph.GetBufferPointer(), tensorScaleGraph.GetSize()));

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    const unsigned int seed = getGlobalTestSeed();
    SdpaBwdTensorBundle<float> tensorScale(dims, dims, dims, seed);
    SdpaBwdTensorBundle<float> bakedScale(dims, dims, dims, seed);
    SdpaBwdTensorBundle<float> unscaled(dims, dims, dims, seed);
    hipdnn_data_sdk::utilities::Tensor<float> scale({1, 1, 1, 1});
    scale.fillWithValue(SCALE);

    // Fixed UIDs of makeRawSdpaBwdGraph: Q=1, K=2, V=3, O=4, dO=5, Stats=6, dQ=7, dK=8, dV=9.
    const auto variantPack = [](SdpaBwdTensorBundle<float>& bundle) {
        return std::unordered_map<int64_t, void*>{{1, bundle.qTensor.memory().hostData()},
                                                  {2, bundle.kTensor.memory().hostData()},
                                                  {3, bundle.vTensor.memory().hostData()},
                                                  {4, bundle.oTensor.memory().hostData()},
                                                  {5, bundle.doTensor.memory().hostData()},
                                                  {6, bundle.statsTensor.memory().hostData()},
                                                  {7, bundle.dqTensor.memory().hostData()},
                                                  {8, bundle.dkTensor.memory().hostData()},
                                                  {9, bundle.dvTensor.memory().hostData()}};
    };
    auto tensorScalePack = variantPack(tensorScale);
    tensorScalePack[SCALE_UID] = scale.memory().hostData();

    ASSERT_NO_THROW(executor.execute(
        tensorScaleGraph.GetBufferPointer(), tensorScaleGraph.GetSize(), tensorScalePack));
    ASSERT_NO_THROW(executor.execute(
        bakedScaleGraph.GetBufferPointer(), bakedScaleGraph.GetSize(), variantPack(bakedScale)));
    ASSERT_NO_THROW(executor.execute(
        unscaledGraph.GetBufferPointer(), unscaledGraph.GetSize(), variantPack(unscaled)));

    // Same arithmetic on the same inputs.
    const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
    EXPECT_TRUE(exact.allClose(bakedScale.dqTensor, tensorScale.dqTensor));
    EXPECT_TRUE(exact.allClose(bakedScale.dkTensor, tensorScale.dkTensor));
    EXPECT_TRUE(exact.allClose(bakedScale.dvTensor, tensorScale.dvTensor));

    // The scale must change the gradients, otherwise the comparison is vacuous.
    EXPECT_FALSE(exact.allClose(unscaled.dqTensor, tensorScale.dqTensor));
}

TEST_P(TestSdpaBwdPlanUnsupportedAttribute, IsNotApplicable)
{
    SdpaBackwardAttributesT attrs;
    GetParam().apply(attrs);
    const auto graphBuilder = makeRawSdpaBwdGraph(attrs);

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
    EXPECT_THROW(executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), {}),
                 CpuReferenceNotApplicableError);
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestSdpaBwdPlanUnsupportedAttribute,
    Values(UnsupportedBwdAttributeCase{"AlibiMask",
                                       [](SdpaBackwardAttributesT& a) { a.alibi_mask = true; }},
           // cuDNN: padding_mask requires both seq_len tensors.
           UnsupportedBwdAttributeCase{"PaddingMaskWithoutSeqLens",
                                       [](SdpaBackwardAttributesT& a) { a.padding_mask = true; }},
           // Only the probability is set: no seed/offset/mask tensors accompany it.
           UnsupportedBwdAttributeCase{
               "DropoutProbability",
               [](SdpaBackwardAttributesT& a) { a.dropout_probability = 0.1F; }},
           // dBias has the bias tensor's shape, so it cannot be produced without a bias.
           UnsupportedBwdAttributeCase{
               "DbiasWithoutMask", [](SdpaBackwardAttributesT& a) { a.dbias_tensor_uid = 11; }}),
    [](const TestParamInfo<UnsupportedBwdAttributeCase>& info) { return info.param.name; });

// dBias must have exactly the mask's shape and dtype (cuDNN: the bias gradient is reduced back to
// the bias tensor's shape). The raw graph's mask is FLOAT [1, 1, 4, 4].
TEST(TestSdpaBwdPlanDbias, MatchingShapeAndDtypeIsApplicable)
{
    const auto graphBuilder = makeRawSdpaBwdGraph(
        SdpaBackwardAttributesT{}, DataType::FLOAT, RawDbiasSpec{DataType::FLOAT, {1, 1, 4, 4}});

    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
}

TEST(TestSdpaBwdPlanDbias, DtypeMismatchIsNotApplicable)
{
    const auto graphBuilder = makeRawSdpaBwdGraph(
        SdpaBackwardAttributesT{}, DataType::FLOAT, RawDbiasSpec{DataType::HALF, {1, 1, 4, 4}});

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
}

TEST(TestSdpaBwdPlanDbias, ShapeMismatchIsNotApplicable)
{
    const auto graphBuilder = makeRawSdpaBwdGraph(
        SdpaBackwardAttributesT{}, DataType::FLOAT, RawDbiasSpec{DataType::FLOAT, {1, 2, 4, 4}});

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
}

// The plan writes dBias, and it equals the reference called directly.
TEST(TestSdpaBwdPlanDbias, ExecuteMatchesDirectReference)
{
    const auto graphBuilder = makeRawSdpaBwdGraph(
        SdpaBackwardAttributesT{}, DataType::FLOAT, RawDbiasSpec{DataType::FLOAT, {1, 1, 4, 4}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dO(dims);
    hipdnn_data_sdk::utilities::Tensor<float> stats({1, 2, 4, 1});
    hipdnn_data_sdk::utilities::Tensor<float> mask({1, 1, 4, 4});
    q.fillWithRandomValues(-1.0F, 1.0F, 91);
    k.fillWithRandomValues(-1.0F, 1.0F, 92);
    v.fillWithRandomValues(-1.0F, 1.0F, 93);
    dO.fillWithRandomValues(-1.0F, 1.0F, 94);
    mask.fillWithRandomValues(-1.0F, 1.0F, 95);
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(&mask).setLse(&stats));

    hipdnn_data_sdk::utilities::Tensor<float> dQ(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dK(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dV(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dBias({1, 1, 4, 4});
    dBias.fillWithValue(std::numeric_limits<float>::quiet_NaN());
    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, k.memory().hostData()},
                                                            {3, v.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {5, dO.memory().hostData()},
                                                            {6, stats.memory().hostData()},
                                                            {7, dQ.memory().hostData()},
                                                            {8, dK.memory().hostData()},
                                                            {9, dV.memory().hostData()},
                                                            {10, mask.memory().hostData()},
                                                            {11, dBias.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    hipdnn_data_sdk::utilities::Tensor<float> dQRef(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dKRef(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dVRef(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dBiasRef({1, 1, 4, 4});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQRef,
        dKRef,
        dVRef,
        SdpaBwdOptions<float>{}.setLse(&stats).setMask(&mask).setDBias(&dBiasRef));

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(dBias, dBiasRef));
    EXPECT_TRUE(exactValidation.allClose(dQ, dQRef));
}

// Explicit-mask dropout (cuDNN custom dropout): FLOAT mask [B|1, H|1, Sq, Skv], one-element FLOAT
// dropout_scale, optional one-element FLOAT dropout_scale_inv. The raw graph is [1, 2, 4, 8].
constexpr int64_t BWD_DROPOUT_MASK_UID = 20;
constexpr int64_t BWD_DROPOUT_SCALE_UID = 21;
constexpr int64_t BWD_DROPOUT_SCALE_INV_UID = 22;

TEST(TestSdpaBwdPlanDropout, Applicability)
{
    const auto applicable = [](bool withScale,
                               bool withScaleInv,
                               DataType maskType,
                               const std::vector<int64_t>& maskDims) {
        SdpaBackwardAttributesT attrs;
        attrs.dropout_mask_tensor_uid = BWD_DROPOUT_MASK_UID;
        std::vector<RawBwdExtraTensor> extras = {{BWD_DROPOUT_MASK_UID, maskType, maskDims}};
        if(withScale)
        {
            attrs.dropout_scale_tensor_uid = BWD_DROPOUT_SCALE_UID;
            extras.push_back({BWD_DROPOUT_SCALE_UID, DataType::FLOAT, {1, 1, 1, 1}});
        }
        if(withScaleInv)
        {
            attrs.dropout_scale_inv_tensor_uid = BWD_DROPOUT_SCALE_INV_UID;
            extras.push_back({BWD_DROPOUT_SCALE_INV_UID, DataType::FLOAT, {1, 1, 1, 1}});
        }
        const auto graphBuilder = makeRawSdpaBwdGraph(
            attrs, std::nullopt, std::nullopt, {1, 2, 4, 1}, DataType::FLOAT, extras);
        CpuReferenceGraphExecutor executor;
        return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    };
    EXPECT_TRUE(applicable(true, true, DataType::FLOAT, {1, 2, 4, 4}));
    EXPECT_TRUE(applicable(true, false, DataType::FLOAT, {1, 1, 4, 4}));
    EXPECT_FALSE(applicable(false, false, DataType::FLOAT, {1, 2, 4, 4}));
    EXPECT_FALSE(applicable(true, true, DataType::HALF, {1, 2, 4, 4}));
    EXPECT_FALSE(applicable(true, true, DataType::FLOAT, {1, 2, 4, 5}));
}

// The executor wires the mask and both scales from the variant pack into the reference.
TEST(TestSdpaBwdPlanDropout, ExecuteMatchesDirectReference)
{
    SdpaBackwardAttributesT attrs;
    attrs.dropout_mask_tensor_uid = BWD_DROPOUT_MASK_UID;
    attrs.dropout_scale_tensor_uid = BWD_DROPOUT_SCALE_UID;
    attrs.dropout_scale_inv_tensor_uid = BWD_DROPOUT_SCALE_INV_UID;
    const auto graphBuilder
        = makeRawSdpaBwdGraph(attrs,
                              std::nullopt,
                              std::nullopt,
                              {1, 2, 4, 1},
                              DataType::FLOAT,
                              {{BWD_DROPOUT_MASK_UID, DataType::FLOAT, {1, 2, 4, 4}},
                               {BWD_DROPOUT_SCALE_UID, DataType::FLOAT, {1, 1, 1, 1}},
                               {BWD_DROPOUT_SCALE_INV_UID, DataType::FLOAT, {1, 1, 1, 1}}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dO(dims);
    hipdnn_data_sdk::utilities::Tensor<float> stats({1, 2, 4, 1});
    hipdnn_data_sdk::utilities::Tensor<float> mask({1, 2, 4, 4});
    hipdnn_data_sdk::utilities::Tensor<float> scale({1, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<float> scaleInv({1, 1, 1, 1});
    q.fillWithRandomValues(-1.0F, 1.0F, 101);
    k.fillWithRandomValues(-1.0F, 1.0F, 102);
    v.fillWithRandomValues(-1.0F, 1.0F, 103);
    dO.fillWithRandomValues(-1.0F, 1.0F, 104);
    // Drop every third (head, query, key) position.
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t sq = 0; sq < 4; ++sq)
        {
            for(int64_t skv = 0; skv < 4; ++skv)
            {
                mask.setHostValue(((h + sq + skv) % 3 == 0) ? 0.0F : 1.0F, 0, h, sq, skv);
            }
        }
    }
    scale.fillWithValue(1.5F);
    scaleInv.fillWithValue(1.0F / 1.5F);
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setLse(&stats));

    hipdnn_data_sdk::utilities::Tensor<float> dQ(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dK(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dV(dims);
    const std::unordered_map<int64_t, void*> variantPack
        = {{1, q.memory().hostData()},
           {2, k.memory().hostData()},
           {3, v.memory().hostData()},
           {4, o.memory().hostData()},
           {5, dO.memory().hostData()},
           {6, stats.memory().hostData()},
           {7, dQ.memory().hostData()},
           {8, dK.memory().hostData()},
           {9, dV.memory().hostData()},
           {BWD_DROPOUT_MASK_UID, mask.memory().hostData()},
           {BWD_DROPOUT_SCALE_UID, scale.memory().hostData()},
           {BWD_DROPOUT_SCALE_INV_UID, scaleInv.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    hipdnn_data_sdk::utilities::Tensor<float> dQRef(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dKRef(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dVRef(dims);
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQRef,
        dKRef,
        dVRef,
        SdpaBwdOptions<float>{}.setLse(&stats).setDropout(&mask, 1.5F, 1.0F / 1.5F));

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(dQ, dQRef));
    EXPECT_TRUE(exactValidation.allClose(dK, dKRef));
    EXPECT_TRUE(exactValidation.allClose(dV, dVRef));

    // The graph's scales matter: without them the gradients differ.
    hipdnn_data_sdk::utilities::Tensor<float> dVNoScale(dims);
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQRef,
        dKRef,
        dVNoScale,
        SdpaBwdOptions<float>{}.setLse(&stats).setDropout(&mask, std::nullopt, std::nullopt));
    EXPECT_FALSE(exactValidation.allClose(dV, dVNoScale));
}

// Each case changes one field of an accepted explicit-mask dropout graph: FLOAT mask [1, 2, 4, 4]
// (extras[0]), one-element FLOAT dropout_scale (extras[1]) and dropout_scale_inv (extras[2]).
// Philox inputs (seed / offset) are declined even without dropout_probability, the mask's rows
// must be Sq, and both scales must be FLOAT; dropout_scale_inv must be one element and needs a
// mask.
struct BwdDropoutFieldCase
{
    const char* name;
    void (*apply)(SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>&);
    bool applicable;
};

class TestSdpaBwdPlanDropoutFields : public TestWithParam<BwdDropoutFieldCase>
{
};

TEST_P(TestSdpaBwdPlanDropoutFields, MatchesContract)
{
    SdpaBackwardAttributesT attrs;
    attrs.dropout_mask_tensor_uid = BWD_DROPOUT_MASK_UID;
    attrs.dropout_scale_tensor_uid = BWD_DROPOUT_SCALE_UID;
    attrs.dropout_scale_inv_tensor_uid = BWD_DROPOUT_SCALE_INV_UID;
    std::vector<RawBwdExtraTensor> extras
        = {{BWD_DROPOUT_MASK_UID, DataType::FLOAT, {1, 2, 4, 4}},
           {BWD_DROPOUT_SCALE_UID, DataType::FLOAT, {1, 1, 1, 1}},
           {BWD_DROPOUT_SCALE_INV_UID, DataType::FLOAT, {1, 1, 1, 1}}};
    GetParam().apply(attrs, extras);
    const auto graphBuilder = makeRawSdpaBwdGraph(
        attrs, std::nullopt, std::nullopt, {1, 2, 4, 1}, DataType::FLOAT, extras);

    CpuReferenceGraphExecutor executor;
    EXPECT_EQ(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()),
              GetParam().applicable);
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestSdpaBwdPlanDropoutFields,
    Values(BwdDropoutFieldCase{"ExplicitMask",
                               [](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>&) {},
                               true},
           BwdDropoutFieldCase{"WithoutScaleInv",
                               [](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
                                   a.dropout_scale_inv_tensor_uid.reset();
                                   e.pop_back();
                               },
                               true},
           BwdDropoutFieldCase{"SeedWithoutProbability",
                               [](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
                                   a.seed_tensor_uid = 23;
                                   e.push_back({23, DataType::INT64, {1}});
                               },
                               false},
           BwdDropoutFieldCase{"OffsetWithoutProbability",
                               [](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
                                   a.offset_tensor_uid = 24;
                                   e.push_back({24, DataType::INT64, {1}});
                               },
                               false},
           BwdDropoutFieldCase{"HalfScale",
                               [](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>& e) {
                                   e[1].dataType = DataType::HALF;
                               },
                               false},
           BwdDropoutFieldCase{"MaskRowsDifferFromSq",
                               [](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>& e) {
                                   e[0].dims = {1, 2, 3, 4};
                               },
                               false},
           BwdDropoutFieldCase{"HalfScaleInv",
                               [](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>& e) {
                                   e[2].dataType = DataType::HALF;
                               },
                               false},
           BwdDropoutFieldCase{"MultiElementScaleInv",
                               [](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>& e) {
                                   e[2].dims = {1, 1, 1, 2};
                               },
                               false},
           // Without a mask there is no dropout for dropout_scale_inv to undo.
           BwdDropoutFieldCase{"ScaleInvWithoutMask",
                               [](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
                                   a.dropout_mask_tensor_uid.reset();
                                   a.dropout_scale_tensor_uid.reset();
                                   e.erase(e.begin(), e.begin() + 2);
                               },
                               false},
           // The shared gate's no-mask rule: a dropout_scale with no mask to scale is declined
           // (dropout_scale_inv is dropped too, so its own mask rule cannot decline first).
           BwdDropoutFieldCase{"ScaleWithoutMask",
                               [](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
                                   a.dropout_mask_tensor_uid.reset();
                                   a.dropout_scale_inv_tensor_uid.reset();
                                   e.pop_back();
                                   e.erase(e.begin());
                               },
                               false},
           // The shared gate's element-count rule: dropout_scale must hold one element.
           BwdDropoutFieldCase{"MultiElementScale",
                               [](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>& e) {
                                   e[1].dims = {1, 1, 1, 2};
                               },
                               false},
           // The shared gate's broadcast rule: the mask's head dim is neither H (2) nor 1.
           BwdDropoutFieldCase{"MaskHeadsNeitherHNorOne",
                               [](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>& e) {
                                   e[0].dims = {1, 3, 4, 4};
                               },
                               false}),
    [](const TestParamInfo<BwdDropoutFieldCase>& info) { return std::string(info.param.name); });

// Dropout probability 0 with no mask, dropout_scale or dropout_scale_inv is no dropout
// (isSdpaZeroProbabilityDropout): dQ, dK and dV are bit-identical to the graph without dropout
// fields, whether a seed and an offset are named or absent. A named one must be in the graph.
TEST(TestSdpaBwdPlanZeroDropout, MatchesTheGraphWithoutDropoutFields)
{
    constexpr int64_t SEED_UID = 23;
    constexpr int64_t OFFSET_UID = 24;
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    const unsigned int seed = getGlobalTestSeed();
    hipdnn_data_sdk::utilities::Tensor<int64_t> seedTensor({1, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int64_t> offsetTensor({1, 1, 1, 1});
    seedTensor.fillWithValue(1234);
    offsetTensor.fillWithValue(7);

    const auto gradients = [&](bool zeroProbability, bool withSeed, bool withOffset) {
        SdpaBackwardAttributesT attrs;
        std::vector<RawBwdExtraTensor> extras;
        if(zeroProbability)
        {
            attrs.dropout_probability = 0.0F;
        }
        if(withSeed)
        {
            attrs.seed_tensor_uid = SEED_UID;
            extras.push_back({SEED_UID, DataType::INT64, {1, 1, 1, 1}});
        }
        if(withOffset)
        {
            attrs.offset_tensor_uid = OFFSET_UID;
            extras.push_back({OFFSET_UID, DataType::INT64, {1, 1, 1, 1}});
        }
        const auto graph = makeRawSdpaBwdGraph(
            attrs, std::nullopt, std::nullopt, {1, 2, 4, 1}, DataType::FLOAT, extras);
        CpuReferenceGraphExecutor executor;
        EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
        auto bundle = std::make_unique<SdpaBwdTensorBundle<float>>(dims, dims, dims, seed);
        const std::unordered_map<int64_t, void*> pack{
            {1, bundle->qTensor.memory().hostData()},
            {2, bundle->kTensor.memory().hostData()},
            {3, bundle->vTensor.memory().hostData()},
            {4, bundle->oTensor.memory().hostData()},
            {5, bundle->doTensor.memory().hostData()},
            {6, bundle->statsTensor.memory().hostData()},
            {7, bundle->dqTensor.memory().hostData()},
            {8, bundle->dkTensor.memory().hostData()},
            {9, bundle->dvTensor.memory().hostData()},
            {SEED_UID, seedTensor.memory().hostData()},
            {OFFSET_UID, offsetTensor.memory().hostData()}};
        EXPECT_NO_THROW(executor.execute(graph.GetBufferPointer(), graph.GetSize(), pack));
        return bundle;
    };

    const auto plain = gradients(false, false, false);
    const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
    for(const auto& [withSeed, withOffset] : {std::pair{false, false},
                                              std::pair{true, true},
                                              std::pair{true, false},
                                              std::pair{false, true}})
    {
        SCOPED_TRACE(std::string("seed ") + (withSeed ? "named" : "absent") + ", offset "
                     + (withOffset ? "named" : "absent"));
        const auto zero = gradients(true, withSeed, withOffset);
        EXPECT_TRUE(exact.allClose(plain->dqTensor, zero->dqTensor));
        EXPECT_TRUE(exact.allClose(plain->dkTensor, zero->dkTensor));
        EXPECT_TRUE(exact.allClose(plain->dvTensor, zero->dvTensor));
    }
}

// Probability 0 keeps the other dropout fields' rules, and a seed or offset no tensor backs is declined.
TEST(TestSdpaBwdPlanZeroDropout, KeepsTheOtherFieldRules)
{
    const auto applicable
        = [](void (*edit)(SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>&)) {
              SdpaBackwardAttributesT attrs;
              attrs.dropout_probability = 0.0F;
              std::vector<RawBwdExtraTensor> extras;
              edit(attrs, extras);
              const auto graph = makeRawSdpaBwdGraph(
                  attrs, std::nullopt, std::nullopt, {1, 2, 4, 1}, DataType::FLOAT, extras);
              CpuReferenceGraphExecutor executor;
              return executor.isApplicable(graph.GetBufferPointer(), graph.GetSize());
          };
    EXPECT_TRUE(applicable([](SdpaBackwardAttributesT&, std::vector<RawBwdExtraTensor>&) {}));
    EXPECT_FALSE(applicable([](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>&) {
        a.seed_tensor_uid = 23;
    }));
    EXPECT_FALSE(applicable([](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>&) {
        a.offset_tensor_uid = 24;
    }));
    EXPECT_FALSE(applicable([](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
        a.dropout_scale_inv_tensor_uid = BWD_DROPOUT_SCALE_INV_UID;
        e.push_back({BWD_DROPOUT_SCALE_INV_UID, DataType::FLOAT, {1, 1, 1, 1}});
    }));
    EXPECT_FALSE(applicable([](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
        a.dropout_scale_tensor_uid = BWD_DROPOUT_SCALE_UID;
        e.push_back({BWD_DROPOUT_SCALE_UID, DataType::FLOAT, {1, 1, 1, 1}});
    }));
    EXPECT_FALSE(applicable([](SdpaBackwardAttributesT& a, std::vector<RawBwdExtraTensor>& e) {
        a.dropout_mask_tensor_uid = BWD_DROPOUT_MASK_UID;
        e.push_back({BWD_DROPOUT_MASK_UID, DataType::FLOAT, {1, 2, 4, 4}});
    }));
}

// Stats may be rank-3 [B, H, Sq] (the checked-in backward bundles use it) or rank-4
// [B, H, Sq, 1]; both give identical gradients. Stats must be FLOAT.
TEST(TestSdpaBwdPlanStats, Rank3StatsEqualRank4)
{
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dO(dims);
    hipdnn_data_sdk::utilities::Tensor<float> stats({1, 2, 4, 1});
    q.fillWithRandomValues(-1.0F, 1.0F, 61);
    k.fillWithRandomValues(-1.0F, 1.0F, 62);
    v.fillWithRandomValues(-1.0F, 1.0F, 63);
    dO.fillWithRandomValues(-1.0F, 1.0F, 64);
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setLse(&stats));

    std::vector<hipdnn_data_sdk::utilities::Tensor<float>> grads;
    for(const auto& statsDims : {std::vector<int64_t>{1, 2, 4, 1}, std::vector<int64_t>{1, 2, 4}})
    {
        const auto graphBuilder
            = makeRawSdpaBwdGraph(SdpaBackwardAttributesT{}, std::nullopt, std::nullopt, statsDims);
        grads.emplace_back(dims);
        grads.emplace_back(dims);
        grads.emplace_back(dims);
        const auto n = grads.size();
        const std::unordered_map<int64_t, void*> variantPack
            = {{1, q.memory().hostData()},
               {2, k.memory().hostData()},
               {3, v.memory().hostData()},
               {4, o.memory().hostData()},
               {5, dO.memory().hostData()},
               {6, stats.memory().hostData()},
               {7, grads[n - 3].memory().hostData()},
               {8, grads[n - 2].memory().hostData()},
               {9, grads[n - 1].memory().hostData()}};
        CpuReferenceGraphExecutor executor;
        ASSERT_TRUE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
        executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);
    }
    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    for(size_t i = 0; i < 3; ++i)
    {
        EXPECT_TRUE(exactValidation.allClose(grads[i], grads[i + 3])) << "gradient " << i;
    }
}

TEST(TestSdpaBwdPlanStats, NonFloatOrBadShapeIsNotApplicable)
{
    CpuReferenceGraphExecutor executor;
    for(const auto& [statsDims, type] :
        {std::pair{std::vector<int64_t>{1, 2, 4, 1}, DataType::HALF},
         std::pair{std::vector<int64_t>{1, 2, 4, 2}, DataType::FLOAT},
         std::pair{std::vector<int64_t>{8}, DataType::FLOAT}})
    {
        const auto graphBuilder = makeRawSdpaBwdGraph(
            SdpaBackwardAttributesT{}, std::nullopt, std::nullopt, statsDims, type);
        EXPECT_FALSE(
            executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
    }
}

TEST(TestSdpaBwdPlanMask, DanglingMaskUidIsNotApplicable)
{
    SdpaBackwardAttributesT attrs;
    attrs.attn_mask_tensor_uid = 99;
    const auto graphBuilder = makeRawSdpaBwdGraph(attrs);

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
    EXPECT_THROW(executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), {}),
                 CpuReferenceNotApplicableError);
}

// The builder takes the mask dtype from the graph: FLOAT and HALF masks and no mask are
// all applicable, while an INT32 mask is declined by the shared rule.
TEST(TestSdpaBwdPlanMask, BuilderAcceptsEverySupportedMaskDtype)
{
    using hipdnn_data_sdk::types::half;

    SdpaBwdTensorBundle<float, half> halfMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    emplaceNonUniformMask(halfMaskBundle);
    auto halfMaskGraph = serializeSdpaBwdGraph(halfMaskBundle);
    const GraphWrapper halfMaskWrapper(halfMaskGraph.data(), halfMaskGraph.size());

    SdpaBwdTensorBundle<float, float> floatMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    emplaceNonUniformMask(floatMaskBundle);
    auto floatMaskGraph = serializeSdpaBwdGraph(floatMaskBundle);
    const GraphWrapper floatMaskWrapper(floatMaskGraph.data(), floatMaskGraph.size());

    SdpaBwdTensorBundle<float, float> noMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    auto noMaskGraph = serializeSdpaBwdGraph(noMaskBundle);
    const GraphWrapper noMaskWrapper(noMaskGraph.data(), noMaskGraph.size());

    SdpaBwdTensorBundle<float, int32_t> int32MaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    int32MaskBundle.maskTensor.emplace(std::vector<int64_t>{1, 2, 4, 6});
    auto int32MaskGraph = serializeSdpaBwdGraph(int32MaskBundle);
    const GraphWrapper int32MaskWrapper(int32MaskGraph.data(), int32MaskGraph.size());

    const SdpaBwdPlanBuilder builder;
    EXPECT_TRUE(builder.isApplicable(halfMaskWrapper.getNode(0), halfMaskWrapper.getTensorMap()));
    EXPECT_TRUE(builder.isApplicable(floatMaskWrapper.getNode(0), floatMaskWrapper.getTensorMap()));
    EXPECT_TRUE(builder.isApplicable(noMaskWrapper.getNode(0), noMaskWrapper.getTensorMap()));
    EXPECT_FALSE(
        builder.isApplicable(int32MaskWrapper.getNode(0), int32MaskWrapper.getTensorMap()));
}

namespace
{
constexpr int64_t BWD_SINK_UID = 30;
constexpr int64_t BWD_DSINK_UID = 31;
constexpr int64_t BWD_RNG_DUMP_UID = 32;
constexpr int64_t BWD_SEED_UID = 33;
constexpr int64_t BWD_OFFSET_UID = 34;

// Q/K/V/dO (random) and the buffers of the raw graph's [1, 2, 4, 8] problem in io type T, with the
// uids of makeRawSdpaBwdGraph.
template <typename T>
struct RawBwdData
{
    explicit RawBwdData(unsigned int seed)
        : q(dims())
        , k(dims())
        , v(dims())
        , o(dims())
        , dO(dims())
        , stats({1, 2, 4, 1})
        , dQ(dims())
        , dK(dims())
        , dV(dims())
    {
        fillRandom(q, seed);
        fillRandom(k, seed + 1);
        fillRandom(v, seed + 2);
        fillRandom(dO, seed + 3);
    }

    static std::vector<int64_t> dims()
    {
        return {1, 2, 4, 8};
    }

    static void fillRandom(hipdnn_data_sdk::utilities::Tensor<T>& tensor, unsigned int seed)
    {
        hipdnn_data_sdk::utilities::Tensor<float> source(tensor.dims());
        source.fillWithRandomValues(-1.0F, 1.0F, seed);
        for(size_t i = 0; i < tensor.elementCount(); ++i)
        {
            tensor.memory().hostData()[i] = safeConvert<T>(source.memory().hostData()[i]);
        }
    }

    std::unordered_map<int64_t, void*> pack()
    {
        return {{1, q.memory().hostData()},
                {2, k.memory().hostData()},
                {3, v.memory().hostData()},
                {4, o.memory().hostData()},
                {5, dO.memory().hostData()},
                {6, stats.memory().hostData()},
                {7, dQ.memory().hostData()},
                {8, dK.memory().hostData()},
                {9, dV.memory().hostData()}};
    }

    hipdnn_data_sdk::utilities::Tensor<T> q;
    hipdnn_data_sdk::utilities::Tensor<T> k;
    hipdnn_data_sdk::utilities::Tensor<T> v;
    hipdnn_data_sdk::utilities::Tensor<T> o;
    hipdnn_data_sdk::utilities::Tensor<T> dO;
    hipdnn_data_sdk::utilities::Tensor<float> stats;
    hipdnn_data_sdk::utilities::Tensor<T> dQ;
    hipdnn_data_sdk::utilities::Tensor<T> dK;
    hipdnn_data_sdk::utilities::Tensor<T> dV;
};

bool isApplicableRaw(const flatbuffers::FlatBufferBuilder& graphBuilder)
{
    CpuReferenceGraphExecutor executor;
    return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
}

void executeRaw(const flatbuffers::FlatBufferBuilder& graphBuilder,
                const std::unordered_map<int64_t, void*>& variantPack)
{
    CpuReferenceGraphExecutor executor;
    ASSERT_TRUE(isApplicableRaw(graphBuilder));
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);
}

template <typename T>
void expectSameValues(const hipdnn_data_sdk::utilities::Tensor<T>& expected,
                      const hipdnn_data_sdk::utilities::Tensor<T>& actual,
                      const char* name)
{
    ASSERT_EQ(expected.elementCount(), actual.elementCount()) << name;
    for(size_t i = 0; i < expected.elementCount(); ++i)
    {
        EXPECT_EQ(static_cast<float>(expected.memory().hostData()[i]),
                  static_cast<float>(actual.memory().hostData()[i]))
            << name << " at " << i;
    }
}

// The raw graph with a sink [1, 2, 1, 1] of sinkType and, optionally, a dSink of dSinkType.
flatbuffers::FlatBufferBuilder sinkGraph(DataType sinkType,
                                         std::optional<DataType> dSinkType,
                                         DataType ioType = DataType::FLOAT,
                                         bool withSink = true,
                                         const std::vector<int64_t>& sinkDims = {1, 2, 1, 1},
                                         const std::vector<int64_t>& dSinkDims = {1, 2, 1, 1})
{
    SdpaBackwardAttributesT attrs;
    std::vector<RawBwdExtraTensor> extras;
    if(withSink)
    {
        attrs.sink_token_tensor_uid = BWD_SINK_UID;
        extras.push_back({BWD_SINK_UID, sinkType, sinkDims});
    }
    if(dSinkType.has_value())
    {
        attrs.dsink_token_tensor_uid = BWD_DSINK_UID;
        extras.push_back({BWD_DSINK_UID, dSinkType.value(), dSinkDims});
    }
    return makeRawSdpaBwdGraph(
        attrs, std::nullopt, std::nullopt, {1, 2, 4, 1}, DataType::FLOAT, extras, ioType);
}
} // namespace

// The sink and its gradient are FLOAT or the Q dtype [1, H, 1, 1]; the gradient needs the sink and
// has its dtype and shape.
TEST(TestSdpaBwdPlanSink, Applicability)
{
    constexpr auto FLOAT = DataType::FLOAT;
    constexpr auto HALF = DataType::HALF;
    // Sink alone, and a sink with its gradient, in both dtypes (Q is FLOAT or HALF).
    EXPECT_TRUE(isApplicableRaw(sinkGraph(FLOAT, std::nullopt)));
    EXPECT_TRUE(isApplicableRaw(sinkGraph(FLOAT, FLOAT)));
    EXPECT_TRUE(isApplicableRaw(sinkGraph(HALF, HALF, HALF)));
    EXPECT_TRUE(isApplicableRaw(sinkGraph(HALF, std::nullopt, HALF)));
    EXPECT_TRUE(isApplicableRaw(sinkGraph(FLOAT, FLOAT, HALF)));
    // A dtype that is neither FLOAT nor Q's.
    EXPECT_FALSE(isApplicableRaw(sinkGraph(HALF, std::nullopt, FLOAT)));
    EXPECT_FALSE(isApplicableRaw(sinkGraph(DataType::BFLOAT16, std::nullopt, HALF)));
    EXPECT_FALSE(isApplicableRaw(sinkGraph(DataType::INT32, std::nullopt)));
    // Wrong shape: head count, rank, a non-unit leading dim.
    EXPECT_FALSE(isApplicableRaw(sinkGraph(FLOAT, std::nullopt, FLOAT, true, {1, 3, 1, 1})));
    EXPECT_FALSE(isApplicableRaw(sinkGraph(FLOAT, std::nullopt, FLOAT, true, {1, 2, 1})));
    EXPECT_FALSE(isApplicableRaw(sinkGraph(FLOAT, std::nullopt, FLOAT, true, {2, 2, 1, 1})));
    // dSink: another dtype than the sink's (either way round), another shape, or no sink at all.
    EXPECT_FALSE(isApplicableRaw(sinkGraph(FLOAT, HALF, HALF)));
    EXPECT_FALSE(isApplicableRaw(sinkGraph(HALF, FLOAT, HALF)));
    EXPECT_FALSE(isApplicableRaw(sinkGraph(FLOAT, FLOAT, FLOAT, true, {1, 2, 1, 1}, {1, 4, 1, 1})));
    EXPECT_FALSE(isApplicableRaw(sinkGraph(FLOAT, FLOAT, FLOAT, false)));
    // The sink uid must resolve to a tensor.
    SdpaBackwardAttributesT dangling;
    dangling.sink_token_tensor_uid = BWD_SINK_UID;
    EXPECT_FALSE(isApplicableRaw(makeRawSdpaBwdGraph(dangling)));
}

// A FLOAT sink and a Q-dtype sink holding the same values give the same dQ, dK, dV; a Q-dtype dSink
// is the FLOAT dSink rounded once to the Q dtype.
TEST(TestSdpaBwdPlanSink, ComputesInBothDtypes)
{
    using hipdnn_data_sdk::types::half;
    using hipdnn_data_sdk::utilities::Tensor;

    Tensor<float> sinkFloat({1, 2, 1, 1});
    sinkFloat.setHostValue(0.5F, 0, 0, 0, 0);
    sinkFloat.setHostValue(-0.25F, 0, 1, 0, 0);
    Tensor<half> sinkHalf({1, 2, 1, 1});
    for(int64_t h = 0; h < 2; ++h)
    {
        sinkHalf.setHostValue(safeConvert<half>(sinkFloat.getHostValue(0, h, 0, 0)), 0, h, 0, 0);
    }

    RawBwdData<half> withFloatSink(301);
    RawBwdData<half> withHalfSink(301);
    for(auto* data : {&withFloatSink, &withHalfSink})
    {
        CpuFpReferenceSdpa::forward(
            data->q,
            data->k,
            data->v,
            data->o,
            SdpaFwdOptions<float>{}.setSink(&sinkFloat).setLse(&data->stats));
    }

    Tensor<float> dSinkFloat({1, 2, 1, 1});
    Tensor<half> dSinkHalf({1, 2, 1, 1});
    auto floatPack = withFloatSink.pack();
    floatPack[BWD_SINK_UID] = sinkFloat.memory().hostData();
    floatPack[BWD_DSINK_UID] = dSinkFloat.memory().hostData();
    auto halfPack = withHalfSink.pack();
    halfPack[BWD_SINK_UID] = sinkHalf.memory().hostData();
    halfPack[BWD_DSINK_UID] = dSinkHalf.memory().hostData();
    executeRaw(sinkGraph(DataType::FLOAT, DataType::FLOAT, DataType::HALF), floatPack);
    executeRaw(sinkGraph(DataType::HALF, DataType::HALF, DataType::HALF), halfPack);

    expectSameValues(withFloatSink.dQ, withHalfSink.dQ, "dQ");
    expectSameValues(withFloatSink.dK, withHalfSink.dK, "dK");
    expectSameValues(withFloatSink.dV, withHalfSink.dV, "dV");

    // The reference called directly gives the FLOAT dSink, and the Q-dtype one is that rounded.
    RawBwdData<half> direct(301);
    CpuFpReferenceSdpa::forward(direct.q,
                                direct.k,
                                direct.v,
                                direct.o,
                                SdpaFwdOptions<float>{}.setSink(&sinkFloat).setLse(&direct.stats));
    Tensor<float> dSinkDirect({1, 2, 1, 1});
    CpuFpReferenceSdpa::backward(
        direct.q,
        direct.k,
        direct.v,
        direct.o,
        direct.dO,
        direct.dQ,
        direct.dK,
        direct.dV,
        SdpaBwdOptions<float>{}.setLse(&direct.stats).setSink(&sinkFloat, &dSinkDirect));
    for(int64_t h = 0; h < 2; ++h)
    {
        const float exact = dSinkDirect.getHostValue(0, h, 0, 0);
        ASSERT_NE(exact, 0.0F) << "head " << h;
        EXPECT_EQ(dSinkFloat.getHostValue(0, h, 0, 0), exact) << "head " << h;
        EXPECT_EQ(static_cast<float>(dSinkHalf.getHostValue(0, h, 0, 0)),
                  static_cast<float>(safeConvert<half>(exact)))
            << "head " << h;
    }
    expectSameValues(direct.dQ, withFloatSink.dQ, "dQ vs direct");
}

namespace
{
// Gradients of the raw graph with `attrs` equal those of the same graph without any attribute.
void expectGradientsUnchangedBy(const SdpaBackwardAttributesT& attrs)
{
    RawBwdData<float> plain(311);
    RawBwdData<float> withAttrs(311);
    for(auto* data : {&plain, &withAttrs})
    {
        CpuFpReferenceSdpa::forward(
            data->q, data->k, data->v, data->o, SdpaFwdOptions<float>{}.setLse(&data->stats));
    }
    executeRaw(makeRawSdpaBwdGraph(SdpaBackwardAttributesT{}), plain.pack());
    executeRaw(makeRawSdpaBwdGraph(attrs), withAttrs.pack());
    expectSameValues(plain.dQ, withAttrs.dQ, "dQ");
    expectSameValues(plain.dK, withAttrs.dK, "dK");
    expectSameValues(plain.dV, withAttrs.dV, "dV");
}
} // namespace

// The references are deterministic (sequential loops), so a determinism request is served.
TEST(TestSdpaBwdPlan, DeterministicAccepted)
{
    SdpaBackwardAttributesT attrs;
    attrs.is_deterministic_algorithm = true;
    EXPECT_TRUE(isApplicableRaw(makeRawSdpaBwdGraph(attrs)));
    expectGradientsUnchangedBy(attrs);
}

// max_total_seq_len_q/kv only size an engine's workspace; the references ignore them.
TEST(TestSdpaBwdPlan, MaxTotalSeqLenIgnored)
{
    SdpaBackwardAttributesT attrs;
    attrs.max_total_seq_len_q = 7;
    attrs.max_total_seq_len_kv = 9;
    EXPECT_TRUE(isApplicableRaw(makeRawSdpaBwdGraph(attrs)));
    expectGradientsUnchangedBy(attrs);
}

namespace
{
constexpr float PHILOX_P = 0.4F;

// Philox dropout with an rng_dump output: probability P, INT64 [1] seed and offset, and the dump
// FLOAT [1, 2, 4, 4]; each argument can break one rule of the shared gate.
flatbuffers::FlatBufferBuilder philoxGraph(bool withDump = true,
                                           std::optional<float> probability = PHILOX_P,
                                           bool withSeed = true,
                                           bool withOffset = true,
                                           DataType dumpType = DataType::FLOAT,
                                           const std::vector<int64_t>& dumpDims = {1, 2, 4, 4},
                                           bool withExplicitMask = false,
                                           DataType seedType = DataType::INT64,
                                           DataType offsetType = DataType::INT64,
                                           const std::vector<int64_t>& seedDims = {1},
                                           const std::vector<int64_t>& offsetDims = {1})
{
    SdpaBackwardAttributesT attrs;
    std::vector<RawBwdExtraTensor> extras;
    attrs.dropout_probability = probability;
    if(withDump)
    {
        attrs.rng_dump_tensor_uid = BWD_RNG_DUMP_UID;
        extras.push_back({BWD_RNG_DUMP_UID, dumpType, dumpDims});
    }
    if(withSeed)
    {
        attrs.seed_tensor_uid = BWD_SEED_UID;
        extras.push_back({BWD_SEED_UID, seedType, seedDims});
    }
    if(withOffset)
    {
        attrs.offset_tensor_uid = BWD_OFFSET_UID;
        extras.push_back({BWD_OFFSET_UID, offsetType, offsetDims});
    }
    if(withExplicitMask)
    {
        attrs.dropout_mask_tensor_uid = BWD_DROPOUT_MASK_UID;
        attrs.dropout_scale_tensor_uid = BWD_DROPOUT_SCALE_UID;
        extras.push_back({BWD_DROPOUT_MASK_UID, DataType::FLOAT, {1, 2, 4, 4}});
        extras.push_back({BWD_DROPOUT_SCALE_UID, DataType::FLOAT, {1, 1, 1, 1}});
    }
    return makeRawSdpaBwdGraph(
        attrs, std::nullopt, std::nullopt, {1, 2, 4, 1}, DataType::FLOAT, extras);
}

// A dropout_scale_inv tensor needs an explicit dropout mask, so a Philox node that also carries
// one is declined: the references derive scale_inv from p and would not read it.
flatbuffers::FlatBufferBuilder philoxGraphWithScaleInv(bool withDump = true)
{
    SdpaBackwardAttributesT attrs;
    attrs.dropout_probability = PHILOX_P;
    attrs.seed_tensor_uid = BWD_SEED_UID;
    attrs.offset_tensor_uid = BWD_OFFSET_UID;
    attrs.dropout_scale_inv_tensor_uid = BWD_DROPOUT_SCALE_INV_UID;
    std::vector<RawBwdExtraTensor> extras
        = {{BWD_SEED_UID, DataType::INT64, {1}},
           {BWD_OFFSET_UID, DataType::INT64, {1}},
           {BWD_DROPOUT_SCALE_INV_UID, DataType::FLOAT, {1, 1, 1, 1}}};
    if(withDump)
    {
        attrs.rng_dump_tensor_uid = BWD_RNG_DUMP_UID;
        extras.push_back({BWD_RNG_DUMP_UID, DataType::FLOAT, {1, 2, 4, 4}});
    }
    return makeRawSdpaBwdGraph(
        attrs, std::nullopt, std::nullopt, {1, 2, 4, 1}, DataType::FLOAT, extras);
}
} // namespace

// Philox dropout is served when the reference can draw the mask (INT32 or INT64 single-element seed
// and offset, p in (0, 1)), or, with an rng_dump (p in [0, 1), a [B, H, Sq, Skv] FLOAT dump), when
// it draws the mask and writes it into the dump; never together with an explicit mask.
TEST(TestSdpaBwdPlanDropout, PhiloxIsServedWithOrWithoutAnRngDump)
{
    EXPECT_TRUE(isApplicableRaw(philoxGraph()));
    EXPECT_TRUE(isApplicableRaw(philoxGraph(true, 0.0F)));

    // Without an rng_dump the graph is accepted when it names a seed and an offset and its
    // probability is in (0, 1).
    EXPECT_TRUE(isApplicableRaw(philoxGraph(/*withDump=*/false)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false, PHILOX_P, /*withSeed=*/false)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false, PHILOX_P, true, /*withOffset=*/false)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false, 1.0F)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false, -0.1F)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false, std::numeric_limits<float>::quiet_NaN())));
    EXPECT_TRUE(isApplicableRaw(philoxGraph(
        false, PHILOX_P, true, true, DataType::FLOAT, {1, 2, 4, 4}, false, DataType::INT32)));
    EXPECT_TRUE(isApplicableRaw(philoxGraph(
        true, PHILOX_P, true, true, DataType::FLOAT, {1, 2, 4, 4}, false, DataType::INT32)));
    EXPECT_TRUE(isApplicableRaw(philoxGraph(false,
                                            PHILOX_P,
                                            true,
                                            true,
                                            DataType::FLOAT,
                                            {1, 2, 4, 4},
                                            false,
                                            DataType::INT64,
                                            DataType::INT32)));
    EXPECT_TRUE(isApplicableRaw(philoxGraph(true,
                                            PHILOX_P,
                                            true,
                                            true,
                                            DataType::FLOAT,
                                            {1, 2, 4, 4},
                                            false,
                                            DataType::INT64,
                                            DataType::INT32)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(
        false, PHILOX_P, true, true, DataType::FLOAT, {1, 2, 4, 4}, false, DataType::FLOAT)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(
        true, PHILOX_P, true, true, DataType::FLOAT, {1, 2, 4, 4}, false, DataType::FLOAT)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false,
                                             PHILOX_P,
                                             true,
                                             true,
                                             DataType::FLOAT,
                                             {1, 2, 4, 4},
                                             false,
                                             DataType::INT64,
                                             DataType::FLOAT)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true,
                                             PHILOX_P,
                                             true,
                                             true,
                                             DataType::FLOAT,
                                             {1, 2, 4, 4},
                                             false,
                                             DataType::INT64,
                                             DataType::FLOAT)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false,
                                             PHILOX_P,
                                             true,
                                             true,
                                             DataType::FLOAT,
                                             {1, 2, 4, 4},
                                             false,
                                             DataType::INT64,
                                             DataType::INT64,
                                             {2})));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true,
                                             PHILOX_P,
                                             true,
                                             true,
                                             DataType::FLOAT,
                                             {1, 2, 4, 4},
                                             false,
                                             DataType::INT64,
                                             DataType::INT64,
                                             {2})));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(false,
                                             PHILOX_P,
                                             true,
                                             true,
                                             DataType::FLOAT,
                                             {1, 2, 4, 4},
                                             false,
                                             DataType::INT64,
                                             DataType::INT64,
                                             {1},
                                             {2})));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true,
                                             PHILOX_P,
                                             true,
                                             true,
                                             DataType::FLOAT,
                                             {1, 2, 4, 4},
                                             false,
                                             DataType::INT64,
                                             DataType::INT64,
                                             {1},
                                             {2})));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true, PHILOX_P, /*withSeed=*/false)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true, PHILOX_P, true, /*withOffset=*/false)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true, 1.0F)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true, -0.1F)));
    // A dump with no dropout to dump is not read by anything.
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true, std::nullopt)));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(true, PHILOX_P, true, true, DataType::HALF)));
    EXPECT_FALSE(
        isApplicableRaw(philoxGraph(true, PHILOX_P, true, true, DataType::FLOAT, {1, 2, 4, 5})));
    EXPECT_FALSE(
        isApplicableRaw(philoxGraph(true, PHILOX_P, true, true, DataType::FLOAT, {1, 2, 3, 4})));
    EXPECT_FALSE(isApplicableRaw(philoxGraph(
        true, PHILOX_P, true, true, DataType::FLOAT, {1, 2, 4, 4}, /*withExplicitMask=*/true)));
    EXPECT_FALSE(isApplicableRaw(philoxGraphWithScaleInv()));
    EXPECT_FALSE(isApplicableRaw(philoxGraphWithScaleInv(/*withDump=*/false)));
}

namespace
{

// Runs the Philox graph and the explicit-mask graph fed @p keepMask with scale 1 / (1 - p) and
// scale_inv 1 - p on the same data, and expects equal gradients, exactly. @p philoxInputs are the
// extra variant-pack entries the Philox graph reads.
void expectPhiloxEqualsExplicitMask(const flatbuffers::FlatBufferBuilder& philoxBuilder,
                                    hipdnn_data_sdk::utilities::Tensor<float>& keepMask,
                                    const std::unordered_map<int64_t, void*>& philoxInputs)
{
    const float scale = 1.0F / (1.0F - PHILOX_P);
    const float scaleInv = 1.0F - PHILOX_P;
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor({1, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<float> scaleInvTensor({1, 1, 1, 1});
    scaleTensor.fillWithValue(scale);
    scaleInvTensor.fillWithValue(scaleInv);

    // O and Stats come from the forward with the same mask and scale.
    RawBwdData<float> philox(321);
    RawBwdData<float> explicitMask(321);
    RawBwdData<float> noDropout(321);
    for(auto* data : {&philox, &explicitMask, &noDropout})
    {
        CpuFpReferenceSdpa::forward(
            data->q,
            data->k,
            data->v,
            data->o,
            SdpaFwdOptions<float>{}.setDropout(&keepMask, scale).setLse(&data->stats));
    }

    auto philoxPack = philox.pack();
    philoxPack.insert(philoxInputs.begin(), philoxInputs.end());
    executeRaw(philoxBuilder, philoxPack);

    SdpaBackwardAttributesT attrs;
    attrs.dropout_mask_tensor_uid = BWD_DROPOUT_MASK_UID;
    attrs.dropout_scale_tensor_uid = BWD_DROPOUT_SCALE_UID;
    attrs.dropout_scale_inv_tensor_uid = BWD_DROPOUT_SCALE_INV_UID;
    auto explicitPack = explicitMask.pack();
    explicitPack[BWD_DROPOUT_MASK_UID] = keepMask.memory().hostData();
    explicitPack[BWD_DROPOUT_SCALE_UID] = scaleTensor.memory().hostData();
    explicitPack[BWD_DROPOUT_SCALE_INV_UID] = scaleInvTensor.memory().hostData();
    executeRaw(makeRawSdpaBwdGraph(attrs,
                                   std::nullopt,
                                   std::nullopt,
                                   {1, 2, 4, 1},
                                   DataType::FLOAT,
                                   {{BWD_DROPOUT_MASK_UID, DataType::FLOAT, {1, 2, 4, 4}},
                                    {BWD_DROPOUT_SCALE_UID, DataType::FLOAT, {1, 1, 1, 1}},
                                    {BWD_DROPOUT_SCALE_INV_UID, DataType::FLOAT, {1, 1, 1, 1}}}),
               explicitPack);
    executeRaw(makeRawSdpaBwdGraph(SdpaBackwardAttributesT{}), noDropout.pack());

    expectSameValues(explicitMask.dQ, philox.dQ, "dQ");
    expectSameValues(explicitMask.dK, philox.dK, "dK");
    expectSameValues(explicitMask.dV, philox.dV, "dV");
    // The mask and scales matter: without dropout the gradients differ.
    const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
    EXPECT_FALSE(exact.allClose(noDropout.dV, philox.dV));
    EXPECT_FALSE(exact.allClose(noDropout.dQ, philox.dQ));
}

} // namespace

// With an rng_dump the reference draws the mask from the seed, the offset and the probability,
// writes it into the dump whatever the dump held, and applies it: the gradients equal the
// explicit-mask plan fed the same mask, and the dump holds that mask.
TEST(TestSdpaBwdPlanDropout, PhiloxWithRngDumpWritesTheDrawnMask)
{
    int64_t seed = 1234;
    int64_t offset = 5;
    const PhiloxMaskShape shape{1, 2, 4, 4};
    hipdnn_data_sdk::utilities::Tensor<float> keepMask({1, 2, 4, 4});
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t sq = 0; sq < 4; ++sq)
        {
            for(int64_t skv = 0; skv < 4; ++skv)
            {
                const bool keeps = philoxKeeps(static_cast<uint64_t>(seed),
                                               static_cast<uint64_t>(offset),
                                               PHILOX_P,
                                               shape,
                                               0,
                                               h,
                                               sq,
                                               skv);
                keepMask.setHostValue(keeps ? 1.0F : 0.0F, 0, h, sq, skv);
            }
        }
    }
    hipdnn_data_sdk::utilities::Tensor<float> dump({1, 2, 4, 4});
    dump.fillWithValue(7.0F);
    expectPhiloxEqualsExplicitMask(philoxGraph(),
                                   keepMask,
                                   {{BWD_RNG_DUMP_UID, dump.memory().hostData()},
                                    {BWD_SEED_UID, &seed},
                                    {BWD_OFFSET_UID, &offset}});
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t sq = 0; sq < 4; ++sq)
        {
            for(int64_t skv = 0; skv < 4; ++skv)
            {
                EXPECT_EQ(dump.getHostValue(0, h, sq, skv), keepMask.getHostValue(0, h, sq, skv))
                    << "dump element (" << h << ", " << sq << ", " << skv << ")";
            }
        }
    }
}

// Without an rng_dump the reference draws the mask from the seed, the offset and the probability
// (SEM-015): the plan equals the explicit-mask plan fed the mask element by element.
TEST(TestSdpaBwdPlanDropout, PhiloxWithoutRngDumpDrawsTheMask)
{
    int64_t seed = 1234;
    int64_t offset = 5;
    const PhiloxMaskShape shape{1, 2, 4, 4};
    hipdnn_data_sdk::utilities::Tensor<float> keepMask({1, 2, 4, 4});
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t sq = 0; sq < 4; ++sq)
        {
            for(int64_t skv = 0; skv < 4; ++skv)
            {
                const bool keeps = philoxKeeps(static_cast<uint64_t>(seed),
                                               static_cast<uint64_t>(offset),
                                               PHILOX_P,
                                               shape,
                                               0,
                                               h,
                                               sq,
                                               skv);
                keepMask.setHostValue(keeps ? 1.0F : 0.0F, 0, h, sq, skv);
            }
        }
    }
    expectPhiloxEqualsExplicitMask(philoxGraph(/*withDump=*/false),
                                   keepMask,
                                   {{BWD_SEED_UID, &seed}, {BWD_OFFSET_UID, &offset}});
}

TEST(TestSdpaBwdPlanDropout, PhiloxInt32SeedAndOffsetMatchInt64SignExtended)
{
    int32_t seed = -3;
    int32_t offset = -7;
    const PhiloxMaskShape shape{1, 2, 4, 4};
    hipdnn_data_sdk::utilities::Tensor<float> keepMask({1, 2, 4, 4});
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t sq = 0; sq < 4; ++sq)
        {
            for(int64_t skv = 0; skv < 4; ++skv)
            {
                const bool keeps = philoxKeeps(static_cast<uint64_t>(static_cast<int64_t>(seed)),
                                               static_cast<uint64_t>(static_cast<int64_t>(offset)),
                                               PHILOX_P,
                                               shape,
                                               0,
                                               h,
                                               sq,
                                               skv);
                keepMask.setHostValue(keeps ? 1.0F : 0.0F, 0, h, sq, skv);
            }
        }
    }
    hipdnn_data_sdk::utilities::Tensor<float> dump({1, 2, 4, 4});
    dump.fillWithValue(7.0F);
    expectPhiloxEqualsExplicitMask(philoxGraph(true,
                                               PHILOX_P,
                                               true,
                                               true,
                                               DataType::FLOAT,
                                               {1, 2, 4, 4},
                                               false,
                                               DataType::INT32,
                                               DataType::INT32),
                                   keepMask,
                                   {{BWD_RNG_DUMP_UID, dump.memory().hostData()},
                                    {BWD_SEED_UID, &seed},
                                    {BWD_OFFSET_UID, &offset}});
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t sq = 0; sq < 4; ++sq)
        {
            for(int64_t skv = 0; skv < 4; ++skv)
            {
                EXPECT_EQ(dump.getHostValue(0, h, sq, skv), keepMask.getHostValue(0, h, sq, skv))
                    << "dump element (" << h << ", " << sq << ", " << skv << ")";
            }
        }
    }
}
