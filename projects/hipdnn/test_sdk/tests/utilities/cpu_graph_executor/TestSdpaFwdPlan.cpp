// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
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
#include <hipdnn_test_sdk/utilities/SdpaFwdTestGraphs.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaFwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;
using hipdnn_data_sdk::utilities::Tensor;

namespace
{

/// Build an SDPA forward graph with explicit per-tensor input/output data types and
/// optional per-tensor Q/K/V descale tensors. Used to exercise the FP8 + descale
/// paths of SdpaFwdPlanBuilder/SdpaFwdPlan on the CPU (no GPU kernels involved).
/// Fixed UIDs: Q=1, K=2, V=3, O=4, descaleQ=5, descaleK=6, descaleV=7.
std::shared_ptr<hipdnn_frontend::graph::Graph>
    buildDescaleSdpaFwdGraph(const std::vector<int64_t>& qDims,
                             const std::vector<int64_t>& kDims,
                             const std::vector<int64_t>& vDims,
                             hipdnn_frontend::DataType inputDataType,
                             hipdnn_frontend::DataType outputDataType,
                             bool withDescale,
                             bool withDescaleS = false,
                             hipdnn_frontend::DataType descaleDataType
                             = hipdnn_frontend::DataType::FLOAT)
{
    using hipdnn_data_sdk::utilities::generateStrides;
    using hipdnn_frontend::DataType;
    using hipdnn_frontend::graph::Graph;
    using hipdnn_frontend::graph::SdpaAttributes;
    using hipdnn_frontend::graph::TensorAttributes;

    const auto makeAttr = [](const std::string& name,
                             DataType dataType,
                             const std::vector<int64_t>& dims,
                             int64_t uid) {
        auto attr = std::make_shared<TensorAttributes>();
        attr->set_name(name)
            .set_data_type(dataType)
            .set_dim(dims)
            .set_stride(generateStrides(dims))
            .set_uid(uid);
        return attr;
    };

    auto graph = std::make_shared<Graph>();
    graph->set_name("SdpaFwdDescaleTest");
    graph->set_io_data_type(inputDataType)
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT);

    const auto qAttr = makeAttr("Q", inputDataType, qDims, 1);
    const auto kAttr = makeAttr("K", inputDataType, kDims, 2);
    const auto vAttr = makeAttr("V", inputDataType, vDims, 3);

    SdpaAttributes sdpaAttrs;
    sdpaAttrs.set_name("SdpaFwdDescale");
    if(withDescale)
    {
        const std::vector<int64_t> scalarDims = {1, 1, 1, 1};
        sdpaAttrs.set_descale_q(makeAttr("DESCALE_Q", descaleDataType, scalarDims, 5));
        sdpaAttrs.set_descale_k(makeAttr("DESCALE_K", descaleDataType, scalarDims, 6));
        sdpaAttrs.set_descale_v(makeAttr("DESCALE_V", descaleDataType, scalarDims, 7));
        if(withDescaleS)
        {
            // Softmax descale without scale_s: the plan declines it (cuDNN sdpa_fp8 pairs them).
            sdpaAttrs.set_descale_s(makeAttr("DESCALE_S", DataType::FLOAT, scalarDims, 8));
        }
    }

    auto [oAttr, statsAttr] = graph->sdpa(qAttr, kAttr, vAttr, sdpaAttrs);
    if(!oAttr->has_uid())
    {
        oAttr->set_uid(4);
    }
    const std::vector<int64_t> oDims = {qDims[0], qDims[1], qDims[2], vDims[3]};
    oAttr->set_data_type(outputDataType)
        .set_dim(oDims)
        .set_stride(generateStrides(oDims))
        .set_is_virtual(false);

    return graph;
}

/// Build a FLOAT SDPA forward graph with a [1, H, 1, 1] attention-sink input and the stats (LSE)
/// output, so the sink's lowering and its LSE contribution are both exercised.
/// Fixed UIDs: Q=1, K=2, V=3, O=4, Stats=5, Sink=6.
std::shared_ptr<hipdnn_frontend::graph::Graph>
    buildSinkSdpaFwdGraph(const std::vector<int64_t>& qDims,
                          const std::vector<int64_t>& kDims,
                          const std::vector<int64_t>& vDims,
                          float attnScale)
{
    using hipdnn_data_sdk::utilities::generateStrides;
    using hipdnn_frontend::DataType;
    using hipdnn_frontend::graph::Graph;
    using hipdnn_frontend::graph::SdpaAttributes;
    using hipdnn_frontend::graph::TensorAttributes;

    const auto makeAttr
        = [](const std::string& name, const std::vector<int64_t>& dims, int64_t uid) {
              auto attr = std::make_shared<TensorAttributes>();
              attr->set_name(name)
                  .set_data_type(DataType::FLOAT)
                  .set_dim(dims)
                  .set_stride(generateStrides(dims))
                  .set_uid(uid);
              return attr;
          };

    auto graph = std::make_shared<Graph>();
    graph->set_name("SdpaFwdSinkTest");
    graph->set_io_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT);

    SdpaAttributes sdpaAttrs;
    sdpaAttrs.set_name("SdpaFwdSink");
    sdpaAttrs.set_generate_stats(true);
    sdpaAttrs.set_attn_scale(attnScale);
    sdpaAttrs.set_diagonal_band_right_bound(0);
    sdpaAttrs.set_sink_token(makeAttr("SINK", {1, qDims[1], 1, 1}, 6));

    auto [oAttr, statsAttr] = graph->sdpa(
        makeAttr("Q", qDims, 1), makeAttr("K", kDims, 2), makeAttr("V", vDims, 3), sdpaAttrs);
    const std::vector<int64_t> oDims = {qDims[0], qDims[1], qDims[2], vDims[3]};
    oAttr->set_uid(4)
        .set_data_type(DataType::FLOAT)
        .set_dim(oDims)
        .set_stride(generateStrides(oDims))
        .set_is_virtual(false);
    const std::vector<int64_t> statsDims = {qDims[0], qDims[1], qDims[2], 1};
    statsAttr->set_uid(5)
        .set_data_type(DataType::FLOAT)
        .set_dim(statsDims)
        .set_stride(generateStrides(statsDims))
        .set_is_virtual(false);

    return graph;
}

} // namespace

namespace
{

// Builds a minimal single-node SDPA-forward flatbuffer graph directly, so tests can set fields
// and tensors the frontend graph builder does not emit or would reject. `attrs` carries the
// field under test; the q/k/v/o uids and a packed float [1, 2, 4, 8] shape are filled in here.
//
// When `maskDataType` is engaged (any dtype, including DataType::UNSET), a [1, 1, 4, 4] mask
// tensor of that dtype is added under uid 5 and attrs.attn_mask_tensor_uid is set to 5. When
// disengaged the mask is left as `attrs` has it, so a caller-set attn_mask_tensor_uid dangles
// (no tensor behind it).
// When `seqLens` is engaged, seq_len tensors with that dtype and dims are added under uids 6 (Q)
// and 7 (KV) and wired into attrs; `includeKv = false` adds only the Q one.
// When `sink` is engaged, a sink tensor with that dtype and dims is added under uid 10 (the caller
// sets attrs.sink_token_tensor_uid).
// Any additional tensor (uid, name, dtype, dims); the caller wires the uid into attrs.
struct RawExtraTensor
{
    int64_t uid;
    const char* name;
    DataType dataType;
    std::vector<int64_t> dims;
};

struct RawSinkSpec
{
    DataType dataType;
    std::vector<int64_t> dims;
};

struct RawSeqLenSpec
{
    DataType dataType;
    std::vector<int64_t> dims;
    bool includeKv = true;
};

flatbuffers::FlatBufferBuilder
    makeRawSdpaFwdGraph(SdpaAttributesT attrs,
                        std::optional<DataType> maskDataType = std::nullopt,
                        const std::optional<RawSeqLenSpec>& seqLens = std::nullopt,
                        const std::optional<RawSinkSpec>& sink = std::nullopt,
                        const std::vector<RawExtraTensor>& extras = {},
                        DataType ioDataType = DataType::FLOAT)
{
    constexpr int64_t SEQ_LEN_Q_UID = 6;
    constexpr int64_t SEQ_LEN_KV_UID = 7;
    constexpr int64_t Q_UID = 1;
    constexpr int64_t K_UID = 2;
    constexpr int64_t V_UID = 3;
    constexpr int64_t O_UID = 4;
    constexpr int64_t MASK_UID = 5;
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    const std::vector<int64_t> maskDims = {1, 1, 4, 4};
    const auto maskStrides = hipdnn_data_sdk::utilities::generateStrides(maskDims);

    attrs.q_tensor_uid = Q_UID;
    attrs.k_tensor_uid = K_UID;
    attrs.v_tensor_uid = V_UID;
    attrs.o_tensor_uid = O_UID;
    if(maskDataType.has_value())
    {
        attrs.attn_mask_tensor_uid = MASK_UID;
    }

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, Q_UID, "Q", ioDataType, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, K_UID, "K", ioDataType, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, V_UID, "V", ioDataType, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, O_UID, "O", ioDataType, &strides, &dims));
    if(maskDataType.has_value())
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, MASK_UID, "Mask", maskDataType.value(), &maskStrides, &maskDims));
    }
    std::vector<int64_t> seqLenStrides;
    if(seqLens.has_value())
    {
        seqLenStrides = hipdnn_data_sdk::utilities::generateStrides(seqLens->dims);
        attrs.seq_len_q_tensor_uid = SEQ_LEN_Q_UID;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, SEQ_LEN_Q_UID, "SeqLenQ", seqLens->dataType, &seqLenStrides, &seqLens->dims));
        if(seqLens->includeKv)
        {
            attrs.seq_len_kv_tensor_uid = SEQ_LEN_KV_UID;
            tensors.push_back(CreateTensorAttributesDirect(builder,
                                                           SEQ_LEN_KV_UID,
                                                           "SeqLenKv",
                                                           seqLens->dataType,
                                                           &seqLenStrides,
                                                           &seqLens->dims));
        }
    }

    std::vector<int64_t> sinkStrides;
    if(sink.has_value())
    {
        sinkStrides = hipdnn_data_sdk::utilities::generateStrides(sink->dims);
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 10, "Sink", sink->dataType, &sinkStrides, &sink->dims));
    }

    std::vector<std::vector<int64_t>> extraStrides;
    extraStrides.reserve(extras.size());
    for(const auto& extra : extras)
    {
        extraStrides.push_back(hipdnn_data_sdk::utilities::generateStrides(extra.dims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, extra.uid, extra.name, extra.dataType, &extraStrides.back(), &extra.dims));
    }

    const auto sdpaAttrs = CreateSdpaAttributes(builder, &attrs);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_fwd_node",
                                     DataType::FLOAT,
                                     NodeAttributes::SdpaAttributes,
                                     sdpaAttrs.Union()));
    const auto graph = CreateGraphDirect(builder,
                                         "SdpaFwdRejectGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);
    return builder;
}

} // namespace

TEST(TestSdpaFwdPlan, ExecutePlan)
{
    // [B=1, H=2, Sq=4, Skv=4, D=8] — standard MHA (numHeads == numKvHeads)
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    const unsigned int seed = getGlobalTestSeed();
    SdpaFwdTensorBundle<float> planTensorBundle(qDims, kDims, vDims, seed);
    SdpaFwdTensorBundle<float> directTensorBundle(qDims, kDims, vDims, seed);

    auto graphTuple = buildSdpaFwdGraph(planTensorBundle, DataType::FLOAT);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    const auto& tensorMap = graphWrapper.getTensorMap();

    SdpaFwdParams params(*tensorMap.at(nodeAttributes->q_tensor_uid()),
                         *tensorMap.at(nodeAttributes->k_tensor_uid()),
                         *tensorMap.at(nodeAttributes->v_tensor_uid()),
                         *tensorMap.at(nodeAttributes->o_tensor_uid()),
                         std::nullopt,
                         /*leftBound=*/-1,
                         /*rightBound=*/-1,
                         /*topLeftAlignment=*/true);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[nodeAttributes->q_tensor_uid()] = planTensorBundle.qTensor.memory().hostData();
    variantPack[nodeAttributes->k_tensor_uid()] = planTensorBundle.kTensor.memory().hostData();
    variantPack[nodeAttributes->v_tensor_uid()] = planTensorBundle.vTensor.memory().hostData();
    variantPack[nodeAttributes->o_tensor_uid()] = planTensorBundle.oTensor.memory().hostData();

    CpuFpReferenceSdpa::forward<float, float, float, float>(directTensorBundle.qTensor,
                                                            directTensorBundle.kTensor,
                                                            directTensorBundle.vTensor,
                                                            directTensorBundle.oTensor);

    SdpaFwdPlan patient(std::move(params));
    patient.execute(variantPack);

    const float tolerance = 1e-5f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.oTensor, planTensorBundle.oTensor));
}

TEST(TestSdpaFwdPlan, ExecutePlanWithRuntimeScaleFromPack)
{
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    const unsigned int seed = getGlobalTestSeed();
    SdpaFwdTensorBundle<float> planTensorBundle(qDims, kDims, vDims, seed);
    SdpaFwdTensorBundle<float> directTensorBundle(qDims, kDims, vDims, seed);

    // Pure runtime pass-by-value scale delivered through the variant pack.
    float scaleHostValue = 0.25f;
    auto graphTuple = buildSdpaFwdGraph(planTensorBundle,
                                        DataType::FLOAT,
                                        /*causalMask=*/false,
                                        /*causalMaskBottomRight=*/false,
                                        /*leftBound=*/std::nullopt,
                                        /*rightBound=*/std::nullopt,
                                        hipdnn_frontend::DiagonalAlignment::TOP_LEFT,
                                        /*alibiMask=*/false,
                                        /*generateStats=*/false,
                                        /*runtimeScaleHostPtr=*/&scaleHostValue);
    const auto& graph = std::get<0>(graphTuple);
    const auto& variantPack = std::get<1>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    ASSERT_TRUE(nodeAttributes->scale_tensor_uid().has_value());

    const SdpaFwdPlanBuilder builder;
    const auto builtPlan = builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));
    builtPlan->execute(variantPack);

    // Direct reference with the same explicit scale value.
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        directTensorBundle.qTensor,
        directTensorBundle.kTensor,
        directTensorBundle.vTensor,
        directTensorBundle.oTensor,
        SdpaFwdOptions<float>{}.setScale(scaleHostValue));

    const float tolerance = 1e-5f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.oTensor, planTensorBundle.oTensor));
}

TEST(TestSdpaFwdPlan, ExecutePlanWithCausalMask)
{
    // [B=1, H=2, Sq=4, Skv=4, D=8] with causal mask
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    const unsigned int seed = getGlobalTestSeed();
    SdpaFwdTensorBundle<float> planTensorBundle(qDims, kDims, vDims, seed);
    SdpaFwdTensorBundle<float> directTensorBundle(qDims, kDims, vDims, seed);

    auto graphTuple = buildSdpaFwdGraph(planTensorBundle, DataType::FLOAT, /*causalMask=*/true);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    const auto& tensorMap = graphWrapper.getTensorMap();

    SdpaFwdParams params(*tensorMap.at(nodeAttributes->q_tensor_uid()),
                         *tensorMap.at(nodeAttributes->k_tensor_uid()),
                         *tensorMap.at(nodeAttributes->v_tensor_uid()),
                         *tensorMap.at(nodeAttributes->o_tensor_uid()),
                         std::nullopt,
                         /*leftBound=*/-1,
                         /*rightBound=*/0,
                         /*topLeftAlignment=*/true);

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[nodeAttributes->q_tensor_uid()] = planTensorBundle.qTensor.memory().hostData();
    variantPack[nodeAttributes->k_tensor_uid()] = planTensorBundle.kTensor.memory().hostData();
    variantPack[nodeAttributes->v_tensor_uid()] = planTensorBundle.vTensor.memory().hostData();
    variantPack[nodeAttributes->o_tensor_uid()] = planTensorBundle.oTensor.memory().hostData();

    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        directTensorBundle.qTensor,
        directTensorBundle.kTensor,
        directTensorBundle.vTensor,
        directTensorBundle.oTensor,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));

    SdpaFwdPlan patient(std::move(params));
    patient.execute(variantPack);

    const float tolerance = 1e-5f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.oTensor, planTensorBundle.oTensor));
}

TEST(TestSdpaFwdPlanBuilder, ExecutePlanWithAsymmetricWindow)
{
    // Regression test for a bug where SdpaFwdPlanBuilder forwarded the same value
    // (left_bound) for both leftBound and rightBound to CpuFpReferenceSdpa::forward,
    // ignoring right_bound. With leftBound == rightBound (e.g. for symmetric windows
    // or causal masks where both are -1/0), that bug is invisible. This test uses an
    // asymmetric window (leftBound=2, rightBound=1) so that any confusion of the two
    // bounds produces a different attention pattern and a divergent output.
    //
    // Compares the output of the dispatched plan (graph → SdpaFwdPlanBuilder →
    // SdpaFwdPlan::execute) against a direct call to CpuFpReferenceSdpa::forward
    // with the same asymmetric window parameters.
    //
    // [B=1, H=2, Sq=4, Skv=4, D=8] with leftBound=2, rightBound=1, TopLeft alignment.
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    constexpr int64_t LEFT_BOUND = 2;
    constexpr int64_t RIGHT_BOUND = 1;

    const unsigned int seed = getGlobalTestSeed();
    SdpaFwdTensorBundle<float> planTensorBundle(qDims, kDims, vDims, seed);
    SdpaFwdTensorBundle<float> directTensorBundle(qDims, kDims, vDims, seed);

    auto graphTuple = buildSdpaFwdGraph(planTensorBundle,
                                        DataType::FLOAT,
                                        /*causalMask=*/false,
                                        /*causalMaskBottomRight=*/false,
                                        /*leftBound=*/LEFT_BOUND,
                                        /*rightBound=*/RIGHT_BOUND,
                                        hipdnn_frontend::DiagonalAlignment::TOP_LEFT);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    // Build the plan through SdpaFwdPlanBuilder so the dispatcher's left/right bound
    // extraction is exercised (this is where the original bug lived).
    const SdpaFwdPlanBuilder planBuilder;
    const auto plan = planBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[nodeAttributes->q_tensor_uid()] = planTensorBundle.qTensor.memory().hostData();
    variantPack[nodeAttributes->k_tensor_uid()] = planTensorBundle.kTensor.memory().hostData();
    variantPack[nodeAttributes->v_tensor_uid()] = planTensorBundle.vTensor.memory().hostData();
    variantPack[nodeAttributes->o_tensor_uid()] = planTensorBundle.oTensor.memory().hostData();
    plan->execute(variantPack);

    // Direct CPU reference with the same asymmetric window parameters.
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        directTensorBundle.qTensor,
        directTensorBundle.kTensor,
        directTensorBundle.vTensor,
        directTensorBundle.oTensor,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, true));

    const float tolerance = 1e-5f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.oTensor, planTensorBundle.oTensor))
        << "Plan output (via SdpaFwdPlanBuilder) does not match direct CpuFpReferenceSdpa "
           "with leftBound="
        << LEFT_BOUND << ", rightBound=" << RIGHT_BOUND
        << ". This indicates the dispatcher is not forwarding the two bounds distinctly.";
}

TEST(TestSdpaFwdPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    SdpaFwdTensorBundle<float> tensorBundle(qDims, kDims, vDims, /*seed=*/1);

    auto graphTuple = buildSdpaFwdGraph(tensorBundle, DataType::FLOAT);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const SdpaFwdPlanBuilder patient;
    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<SdpaFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestSdpaFwdPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    SdpaFwdTensorBundle<float> tensorBundle(qDims, kDims, vDims, /*seed=*/1);

    auto graphTuple = buildSdpaFwdGraph(tensorBundle, DataType::FLOAT);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    // Dense FLOAT Q/K/V/O: applicable
    const SdpaFwdPlanBuilder planBuilder;
    EXPECT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // Data types the shared rule declines (INT8 Q/K/V/O): not applicable
    namespace graphs = hipdnn_test_sdk::utilities::sdpa_graph_test;
    graphs::SdpaGraphSpec int8Spec;
    int8Spec.fp8Type = DataType::INT8;
    int8Spec.oType = DataType::INT8;
    int8Spec.descales = 0;
    const auto int8Graph = graphs::makeSdpaGraph(int8Spec);
    const GraphWrapper int8Wrapper(int8Graph.GetBufferPointer(), int8Graph.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(int8Wrapper.getNode(0), int8Wrapper.getTensorMap()));

    // Missing tensor in map: not applicable
    auto tensorMapCopy = graphWrapper.getTensorMap();
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    tensorMapCopy.erase(nodeAttributes->k_tensor_uid());
    EXPECT_FALSE(planBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));
}

TEST(TestSdpaFwdPlanBuilder, IsApplicableRejectsAlibiMask)
{
    // ALiBi needs top-left causal masking (right_bound = 0), as in cuDNN; this graph has no
    // band, so the plan must decline it rather than run it.
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    SdpaFwdTensorBundle<float> tensorBundle(qDims, kDims, vDims, /*seed=*/1);

    auto graphTuple = buildSdpaFwdGraph(tensorBundle,
                                        DataType::FLOAT,
                                        /*causalMask=*/false,
                                        /*causalMaskBottomRight=*/false,
                                        /*leftBound=*/std::nullopt,
                                        /*rightBound=*/std::nullopt,
                                        hipdnn_frontend::DiagonalAlignment::TOP_LEFT,
                                        /*alibiMask=*/true);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const SdpaFwdPlanBuilder planBuilder;
    EXPECT_FALSE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()))
        << "SdpaFwdPlanBuilder must reject nodes with alibi_mask=true";
}

// Padding (seq_len_q/kv): both INT32 tensors with one value per batch, or neither. padding_mask
// without the tensors is declined (cuDNN requires them); the tensors without padding_mask are
// accepted, as hipDNN graphs omit the flag (register SEM-008). The raw graph has batch 1.
struct FwdPaddingApplicabilityCase
{
    const char* name;
    bool paddingMask;
    std::optional<RawSeqLenSpec> seqLens;
    bool applicable;
};

class TestSdpaFwdPlanPaddingApplicability : public TestWithParam<FwdPaddingApplicabilityCase>
{
};

TEST_P(TestSdpaFwdPlanPaddingApplicability, MatchesContract)
{
    const auto& p = GetParam();
    SdpaAttributesT attrs;
    attrs.padding_mask = p.paddingMask;
    const auto graphBuilder = makeRawSdpaFwdGraph(attrs, std::nullopt, p.seqLens);

    CpuReferenceGraphExecutor executor;
    EXPECT_EQ(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()),
              p.applicable);
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestSdpaFwdPlanPaddingApplicability,
    Values(FwdPaddingApplicabilityCase{"SeqLensWithoutFlag",
                                       false,
                                       RawSeqLenSpec{DataType::INT32, {1, 1, 1, 1}},
                                       true},
           FwdPaddingApplicabilityCase{
               "SeqLensWithFlag", true, RawSeqLenSpec{DataType::INT32, {1, 1, 1, 1}}, true},
           FwdPaddingApplicabilityCase{"FlagWithoutSeqLens", true, std::nullopt, false},
           FwdPaddingApplicabilityCase{
               "OnlySeqLenQ", false, RawSeqLenSpec{DataType::INT32, {1, 1, 1, 1}, false}, false},
           FwdPaddingApplicabilityCase{
               "FloatSeqLens", false, RawSeqLenSpec{DataType::FLOAT, {1, 1, 1, 1}}, false},
           FwdPaddingApplicabilityCase{
               "WrongElementCount", false, RawSeqLenSpec{DataType::INT32, {1, 2, 1, 1}}, false}),
    [](const TestParamInfo<FwdPaddingApplicabilityCase>& info) {
        return std::string(info.param.name);
    });

// A padded graph runs through the executor and equals the reference called directly.
TEST(TestSdpaFwdPlanPadding, ExecuteMatchesDirectReference)
{
    SdpaAttributesT attrs;
    attrs.padding_mask = true;
    const auto graphBuilder
        = makeRawSdpaFwdGraph(attrs, std::nullopt, RawSeqLenSpec{DataType::INT32, {1, 1, 1, 1}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o(dims);
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenQ({1, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenKv({1, 1, 1, 1});
    q.fillWithRandomValues(-1.0F, 1.0F, 31);
    k.fillWithRandomValues(-1.0F, 1.0F, 32);
    v.fillWithRandomValues(-1.0F, 1.0F, 33);
    seqLenQ.fillWithValue(3);
    seqLenKv.fillWithValue(2);
    o.fillWithValue(std::numeric_limits<float>::quiet_NaN());

    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, k.memory().hostData()},
                                                            {3, v.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {6, seqLenQ.memory().hostData()},
                                                            {7, seqLenKv.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    hipdnn_data_sdk::utilities::Tensor<float> oRef(dims);
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, oRef, SdpaFwdOptions<float>{}.setMask(noMask).setSeqLens(&seqLenQ, &seqLenKv));

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(o, oRef));
    // Row 3 is padding: O = 0 (it was NaN before the run).
    EXPECT_EQ(o.getHostValue(0, 1, 3, 0), 0.0F);
}

// Paged KV cache (cuDNN layout). The frontend cannot build these graphs (its node validation
// requires K/V batch == Q batch, but a paged container's first dim is the block count), so they
// are built raw. Q is FLOAT [2, 2, 3, 8]; paged K/V containers are by default [5, 2, 2, 8] (block
// size 2); page tables are by default INT32 [2, 1, 3, 1] (capacity 6). UIDs: Q=1 K=2 V=3 O=4 SeqLenQ=6 SeqLenKv=7
// PageTableK=8 PageTableV=9.
namespace
{

struct RawPagedGraphSpec
{
    bool pageK = true;
    bool pageV = true;
    bool seqLens = true;
    DataType pageTableType = DataType::INT32;
    std::optional<int32_t> maxSeqLenKv;
    // A FLOAT bias [1, 1, 3, biasSkv] (uid 10), from which cuDNN infers the extent.
    std::optional<int64_t> biasSkv;
    // Both page tables' dims, and both paged containers' dims.
    std::vector<int64_t> pageTableDims = {2, 1, 3, 1};
    std::vector<int64_t> containerDims = {5, 2, 2, 8};
    // A packed K page table: it carries a ragged offset (INT32 [3, 1, 1, 1], uid 11).
    bool packedPageTableK = false;
    // An explicit dropout mask FLOAT [2, 2, 3, dropoutMaskSkv] (uid 12) with its scale (uid 13).
    std::optional<int64_t> dropoutMaskSkv = std::nullopt;
};

RawPagedGraphSpec pagedWithDropoutMask(int64_t maskSkv)
{
    RawPagedGraphSpec spec;
    spec.dropoutMaskSkv = maskSkv;
    return spec;
}

flatbuffers::FlatBufferBuilder makeRawPagedSdpaFwdGraph(const RawPagedGraphSpec& spec)
{
    const std::vector<int64_t> qDims = {2, 2, 3, 8};
    const auto& cDims = spec.containerDims;
    const std::vector<int64_t> denseKvDims = {2, 2, 6, 8};
    const std::vector<int64_t> lenDims = {2, 1, 1, 1};
    const auto& tableDims = spec.pageTableDims;
    const auto qStrides = hipdnn_data_sdk::utilities::generateStrides(qDims);
    const auto cStrides = hipdnn_data_sdk::utilities::generateStrides(cDims);
    const auto denseKvStrides = hipdnn_data_sdk::utilities::generateStrides(denseKvDims);
    const auto lenStrides = hipdnn_data_sdk::utilities::generateStrides(lenDims);
    const auto tableStrides = hipdnn_data_sdk::utilities::generateStrides(tableDims);

    SdpaAttributesT attrs;
    attrs.q_tensor_uid = 1;
    attrs.k_tensor_uid = 2;
    attrs.v_tensor_uid = 3;
    attrs.o_tensor_uid = 4;
    attrs.padding_mask = spec.seqLens;
    attrs.max_seq_len_kv = spec.maxSeqLenKv;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    const auto add = [&](int64_t uid,
                         const char* name,
                         DataType type,
                         const std::vector<int64_t>& strides,
                         const std::vector<int64_t>& dims) {
        tensors.push_back(CreateTensorAttributesDirect(builder, uid, name, type, &strides, &dims));
    };
    add(1, "Q", DataType::FLOAT, qStrides, qDims);
    add(2,
        "K",
        DataType::FLOAT,
        spec.pageK ? cStrides : denseKvStrides,
        spec.pageK ? cDims : denseKvDims);
    add(3,
        "V",
        DataType::FLOAT,
        spec.pageV ? cStrides : denseKvStrides,
        spec.pageV ? cDims : denseKvDims);
    add(4, "O", DataType::FLOAT, qStrides, qDims);
    if(spec.seqLens)
    {
        attrs.seq_len_q_tensor_uid = 6;
        attrs.seq_len_kv_tensor_uid = 7;
        add(6, "SeqLenQ", DataType::INT32, lenStrides, lenDims);
        add(7, "SeqLenKv", DataType::INT32, lenStrides, lenDims);
    }
    if(spec.pageK)
    {
        attrs.page_table_k_tensor_uid = 8;
        if(spec.packedPageTableK)
        {
            const std::vector<int64_t> offsetDims = {3, 1, 1, 1};
            const auto offsetStrides = hipdnn_data_sdk::utilities::generateStrides(offsetDims);
            add(11, "PageTableKOffset", DataType::INT32, offsetStrides, offsetDims);
            tensors.push_back(CreateTensorAttributesDirect(builder,
                                                           8,
                                                           "PageTableK",
                                                           spec.pageTableType,
                                                           &tableStrides,
                                                           &tableDims,
                                                           false,
                                                           TensorValue::NONE,
                                                           0,
                                                           false,
                                                           int64_t{11}));
        }
        else
        {
            add(8, "PageTableK", spec.pageTableType, tableStrides, tableDims);
        }
    }
    if(spec.pageV)
    {
        attrs.page_table_v_tensor_uid = 9;
        add(9, "PageTableV", spec.pageTableType, tableStrides, tableDims);
    }
    if(spec.biasSkv.has_value())
    {
        const std::vector<int64_t> biasDims = {1, 1, 3, spec.biasSkv.value()};
        attrs.attn_mask_tensor_uid = 10;
        add(10,
            "Bias",
            DataType::FLOAT,
            hipdnn_data_sdk::utilities::generateStrides(biasDims),
            biasDims);
    }
    if(spec.dropoutMaskSkv.has_value())
    {
        const std::vector<int64_t> maskDims = {2, 2, 3, spec.dropoutMaskSkv.value()};
        const std::vector<int64_t> scaleDims = {1, 1, 1, 1};
        attrs.dropout_mask_tensor_uid = 12;
        attrs.dropout_scale_tensor_uid = 13;
        add(12,
            "DropoutMask",
            DataType::FLOAT,
            hipdnn_data_sdk::utilities::generateStrides(maskDims),
            maskDims);
        add(13,
            "DropoutScale",
            DataType::FLOAT,
            hipdnn_data_sdk::utilities::generateStrides(scaleDims),
            scaleDims);
    }

    const auto sdpaAttrs = CreateSdpaAttributes(builder, &attrs);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_fwd_node",
                                     DataType::FLOAT,
                                     NodeAttributes::SdpaAttributes,
                                     sdpaAttrs.Union()));
    const auto graph = CreateGraphDirect(builder,
                                         "SdpaFwdPagedGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);
    return builder;
}

} // namespace

struct PagedApplicabilityCase
{
    const char* name;
    RawPagedGraphSpec spec;
    bool applicable;
};

class TestSdpaFwdPlanPagedApplicability : public TestWithParam<PagedApplicabilityCase>
{
};

TEST_P(TestSdpaFwdPlanPagedApplicability, MatchesContract)
{
    const auto graphBuilder = makeRawPagedSdpaFwdGraph(GetParam().spec);
    CpuReferenceGraphExecutor executor;
    EXPECT_EQ(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()),
              GetParam().applicable);
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestSdpaFwdPlanPagedApplicability,
    Values(
        PagedApplicabilityCase{"PagedKv", {}, true},
        // cuDNN infers the extent from the dense V when only K is paged (6), so the table
        // (3 blocks of 2) fits.
        PagedApplicabilityCase{
            "PagedKOnly", {true, false, true, DataType::INT32, std::nullopt, std::nullopt}, true},
        PagedApplicabilityCase{
            "MaxSeqLenWithinCapacity", {true, true, true, DataType::INT32, 5, std::nullopt}, true},
        // cuDNN: paging needs padding.
        PagedApplicabilityCase{"WithoutSeqLens",
                               {true, true, false, DataType::INT32, std::nullopt, std::nullopt},
                               false},
        PagedApplicabilityCase{
            "MaxSeqLenBeyondCapacity", {true, true, true, DataType::INT32, 7, std::nullopt}, false},
        // cuDNN: the table has exactly ceil(max_seq_len_kv / block size) entries (2, not 3).
        PagedApplicabilityCase{
            "TableWiderThanMaxSeqLen", {true, true, true, DataType::INT32, 4, std::nullopt}, false},
        // cuDNN infers an unset extent from the bias when both sides are paged.
        PagedApplicabilityCase{
            "ExtentFromBias", {true, true, true, DataType::INT32, std::nullopt, 6}, true},
        PagedApplicabilityCase{
            "ExtentFromShortBias", {true, true, true, DataType::INT32, std::nullopt, 4}, false},
        PagedApplicabilityCase{"FloatPageTable",
                               {true, true, true, DataType::FLOAT, std::nullopt, std::nullopt},
                               false},
        // cuDNN: max_seq_len_kv without paging is rejected.
        PagedApplicabilityCase{"MaxSeqLenWithoutPaging",
                               {false, false, true, DataType::INT32, 6, std::nullopt},
                               false},
        // An explicit max_seq_len_kv wins over the bias; the bias's last dim must then be
        // max_seq_len_kv or 1.
        PagedApplicabilityCase{
            "BiasMatchingMaxSeqLen", {true, true, true, DataType::INT32, 6, 6}, true},
        PagedApplicabilityCase{
            "BroadcastBiasWithMaxSeqLen", {true, true, true, DataType::INT32, 6, 1}, true},
        PagedApplicabilityCase{
            "BiasNarrowerThanMaxSeqLen", {true, true, true, DataType::INT32, 6, 4}, false},
        PagedApplicabilityCase{
            "BiasWiderThanMaxSeqLen", {true, true, true, DataType::INT32, 5, 6}, false},
        // A dense V sets the extent (6) when only K is paged; the bias must still match it.
        PagedApplicabilityCase{
            "PagedKOnlyNarrowBias", {true, false, true, DataType::INT32, std::nullopt, 4}, false},
        // cuDNN 9.10.2+ accepts a packed page table and the frontend allows it. The references
        // read tables unpacked: the dense plans decline any ragged tensor and the ragged rewrite
        // declines a ragged tensor that is not a primary, so the graph is declined.
        PagedApplicabilityCase{"PackedPageTableK",
                               {true,
                                true,
                                true,
                                DataType::INT32,
                                std::nullopt,
                                std::nullopt,
                                {2, 1, 3, 1},
                                {5, 2, 2, 8},
                                true},
                               false},
        // The dense side must span the extent: max_seq_len_kv 5 fits K's table (3 blocks of 2)
        // but the dense V has 6 keys.
        PagedApplicabilityCase{"PagedKOnlyDenseVBeyondMaxSeqLen",
                               {true, false, true, DataType::INT32, 5, std::nullopt},
                               false},
        // Each page table is [B, 1, tableSize, 1] with B the query batch (2).
        PagedApplicabilityCase{
            "TableBatchDiffersFromQuery",
            {true, true, true, DataType::INT32, std::nullopt, std::nullopt, {1, 1, 3, 1}},
            false},
        PagedApplicabilityCase{
            "TableRank3",
            {true, true, true, DataType::INT32, std::nullopt, std::nullopt, {2, 3, 1}},
            false},
        PagedApplicabilityCase{
            "TableDim1NotOne",
            {true, true, true, DataType::INT32, std::nullopt, std::nullopt, {2, 2, 3, 1}},
            false},
        PagedApplicabilityCase{
            "TableDim3NotOne",
            {true, true, true, DataType::INT32, std::nullopt, std::nullopt, {2, 1, 3, 2}},
            false},
        // Each paged container is rank 4 [blocks, H, blockSize, D] with a positive block size.
        PagedApplicabilityCase{"ContainerRank3",
                               {true,
                                true,
                                true,
                                DataType::INT32,
                                std::nullopt,
                                std::nullopt,
                                {2, 1, 3, 1},
                                {5, 2, 16}},
                               false},
        PagedApplicabilityCase{
            "ZeroBlockSize",
            {true, true, true, DataType::INT32, 5, std::nullopt, {2, 1, 3, 1}, {5, 2, 0, 8}},
            false},
        // An explicit dropout mask spans the paged key extent (3 blocks of 2 = 6), not the
        // container's block size (2), which the references would reject at execute.
        PagedApplicabilityCase{"DropoutMaskSpansPagedExtent", pagedWithDropoutMask(6), true},
        PagedApplicabilityCase{"DropoutMaskSizedToBlock", pagedWithDropoutMask(2), false}),
    [](const TestParamInfo<PagedApplicabilityCase>& info) { return std::string(info.param.name); });

// A paged graph runs through the executor and equals gathering the cache and running the dense
// padded reference directly.
TEST(TestSdpaFwdPlanPaged, ExecuteMatchesGatherThenDense)
{
    const auto graphBuilder = makeRawPagedSdpaFwdGraph({});

    hipdnn_data_sdk::utilities::Tensor<float> q({2, 2, 3, 8});
    hipdnn_data_sdk::utilities::Tensor<float> kCache({5, 2, 2, 8});
    hipdnn_data_sdk::utilities::Tensor<float> vCache({5, 2, 2, 8});
    hipdnn_data_sdk::utilities::Tensor<float> o({2, 2, 3, 8});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenQ({2, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenKv({2, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> pageTable({2, 1, 3, 1});
    q.fillWithRandomValues(-1.0F, 1.0F, 41);
    kCache.fillWithRandomValues(-1.0F, 1.0F, 42);
    vCache.fillWithRandomValues(-1.0F, 1.0F, 43);
    seqLenQ.setHostValue(3, 0, 0, 0, 0);
    seqLenQ.setHostValue(2, 1, 0, 0, 0);
    seqLenKv.setHostValue(5, 0, 0, 0, 0);
    seqLenKv.setHostValue(2, 1, 0, 0, 0);
    // Batch 0 uses blocks 4, 1, 3; batch 1 uses block 2, then the null block 0.
    const std::vector<int32_t> blocks = {4, 1, 3, 2, 0, 0};
    for(int64_t i = 0; i < 6; ++i)
    {
        pageTable.setHostValue(blocks[static_cast<size_t>(i)], i / 3, 0, i % 3, 0);
    }
    o.fillWithValue(std::numeric_limits<float>::quiet_NaN());

    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, kCache.memory().hostData()},
                                                            {3, vCache.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {6, seqLenQ.memory().hostData()},
                                                            {7, seqLenKv.memory().hostData()},
                                                            {8, pageTable.memory().hostData()},
                                                            {9, pageTable.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    const auto kDense = CpuFpReferenceSdpa::gatherPagedKv(kCache, pageTable, seqLenKv, 6);
    const auto vDense = CpuFpReferenceSdpa::gatherPagedKv(vCache, pageTable, seqLenKv, 6);
    hipdnn_data_sdk::utilities::Tensor<float> oRef({2, 2, 3, 8});
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q,
        kDense,
        vDense,
        oRef,
        SdpaFwdOptions<float>{}.setMask(noMask).setSeqLens(&seqLenQ, &seqLenKv));

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(o, oRef));
}

// An explicit dropout mask over paged K/V spans the paged key extent (6): the graph is accepted,
// runs, and equals the gathered dense reference with the same mask.
TEST(TestSdpaFwdPlanPaged, DropoutMaskOverPagedKvMatchesGatherThenDense)
{
    const auto graphBuilder = makeRawPagedSdpaFwdGraph(pagedWithDropoutMask(6));

    hipdnn_data_sdk::utilities::Tensor<float> q({2, 2, 3, 8});
    hipdnn_data_sdk::utilities::Tensor<float> kCache({5, 2, 2, 8});
    hipdnn_data_sdk::utilities::Tensor<float> vCache({5, 2, 2, 8});
    hipdnn_data_sdk::utilities::Tensor<float> o({2, 2, 3, 8});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenQ({2, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenKv({2, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> pageTable({2, 1, 3, 1});
    hipdnn_data_sdk::utilities::Tensor<float> mask({2, 2, 3, 6});
    hipdnn_data_sdk::utilities::Tensor<float> scale({1, 1, 1, 1});
    q.fillWithRandomValues(-1.0F, 1.0F, 51);
    kCache.fillWithRandomValues(-1.0F, 1.0F, 52);
    vCache.fillWithRandomValues(-1.0F, 1.0F, 53);
    seqLenQ.setHostValue(3, 0, 0, 0, 0);
    seqLenQ.setHostValue(2, 1, 0, 0, 0);
    seqLenKv.setHostValue(5, 0, 0, 0, 0);
    seqLenKv.setHostValue(2, 1, 0, 0, 0);
    const std::vector<int32_t> blocks = {4, 1, 3, 2, 0, 0};
    for(int64_t i = 0; i < 6; ++i)
    {
        pageTable.setHostValue(blocks[static_cast<size_t>(i)], i / 3, 0, i % 3, 0);
    }
    // Drop every third key of the gathered row, with the 1 / keep-probability scale.
    for(int64_t b = 0; b < 2; ++b)
    {
        for(int64_t h = 0; h < 2; ++h)
        {
            for(int64_t sq = 0; sq < 3; ++sq)
            {
                for(int64_t skv = 0; skv < 6; ++skv)
                {
                    mask.setHostValue((skv + sq + h + b) % 3 == 0 ? 0.0F : 1.0F, b, h, sq, skv);
                }
            }
        }
    }
    scale.fillWithValue(1.5F);
    o.fillWithValue(std::numeric_limits<float>::quiet_NaN());

    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, kCache.memory().hostData()},
                                                            {3, vCache.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {6, seqLenQ.memory().hostData()},
                                                            {7, seqLenKv.memory().hostData()},
                                                            {8, pageTable.memory().hostData()},
                                                            {9, pageTable.memory().hostData()},
                                                            {12, mask.memory().hostData()},
                                                            {13, scale.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    ASSERT_TRUE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    const auto kDense = CpuFpReferenceSdpa::gatherPagedKv(kCache, pageTable, seqLenKv, 6);
    const auto vDense = CpuFpReferenceSdpa::gatherPagedKv(vCache, pageTable, seqLenKv, 6);
    hipdnn_data_sdk::utilities::Tensor<float> oRef({2, 2, 3, 8});
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(q,
                                kDense,
                                vDense,
                                oRef,
                                SdpaFwdOptions<float>{}
                                    .setMask(noMask)
                                    .setSeqLens(&seqLenQ, &seqLenKv)
                                    .setDropout(&mask, 1.5F));

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(o, oRef));
}

// End to end: a paged graph built through the frontend (num_blocks != batch) validates,
// serializes, and runs on the CPU reference with the same result as gather-then-dense.
TEST(TestSdpaFwdPlanPaged, FrontendGraphValidatesAndExecutes)
{
    using hipdnn_frontend::graph::TensorAttributes;
    const auto tensorAttr = [](int64_t uid,
                               const char* name,
                               hipdnn_frontend::DataType type,
                               const std::vector<int64_t>& dims) {
        auto t = std::make_shared<TensorAttributes>();
        t->set_uid(uid).set_name(name).set_data_type(type).set_dim(dims).set_stride(
            hipdnn_data_sdk::utilities::generateStrides(dims));
        return t;
    };
    constexpr auto F32 = hipdnn_frontend::DataType::FLOAT;
    constexpr auto I32 = hipdnn_frontend::DataType::INT32;

    const auto graph = std::make_shared<hipdnn_frontend::graph::Graph>();
    graph->set_name("SdpaFwdPagedFrontend")
        .set_io_data_type(F32)
        .set_compute_data_type(F32)
        .set_intermediate_data_type(F32);
    const auto q = tensorAttr(1, "Q", F32, {2, 2, 3, 8});
    const auto k = tensorAttr(2, "K", F32, {5, 2, 2, 8});
    const auto v = tensorAttr(3, "V", F32, {5, 2, 2, 8});
    const auto seqQ = tensorAttr(6, "SeqLenQ", I32, {2, 1, 1, 1});
    const auto seqKv = tensorAttr(7, "SeqLenKv", I32, {2, 1, 1, 1});
    const auto tableK = tensorAttr(8, "PageTableK", I32, {2, 1, 3, 1});
    const auto tableV = tensorAttr(9, "PageTableV", I32, {2, 1, 3, 1});

    hipdnn_frontend::graph::SdpaAttributes attrs;
    attrs.set_name("SdpaFwdPaged")
        .set_padding_mask(true)
        .set_seq_len_q(seqQ)
        .set_seq_len_kv(seqKv)
        .set_paged_attention_k_table(tableK)
        .set_paged_attention_v_table(tableV)
        .set_paged_attention_max_seq_len_kv(6);
    auto [o, stats] = graph->sdpa(q, k, v, attrs);
    o->set_uid(4)
        .set_data_type(F32)
        .set_dim({2, 2, 3, 8})
        .set_stride(hipdnn_data_sdk::utilities::generateStrides({2, 2, 3, 8}));
    o->set_is_virtual(false);

    const auto validateErr = graph->validate();
    ASSERT_TRUE(validateErr.is_good()) << validateErr.get_message();
    auto [bin, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    hipdnn_data_sdk::utilities::Tensor<float> qT({2, 2, 3, 8});
    hipdnn_data_sdk::utilities::Tensor<float> kCache({5, 2, 2, 8});
    hipdnn_data_sdk::utilities::Tensor<float> vCache({5, 2, 2, 8});
    hipdnn_data_sdk::utilities::Tensor<float> oT({2, 2, 3, 8});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenQ({2, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqLenKv({2, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> pageTable({2, 1, 3, 1});
    qT.fillWithRandomValues(-1.0F, 1.0F, 51);
    kCache.fillWithRandomValues(-1.0F, 1.0F, 52);
    vCache.fillWithRandomValues(-1.0F, 1.0F, 53);
    seqLenQ.setHostValue(3, 0, 0, 0, 0);
    seqLenQ.setHostValue(1, 1, 0, 0, 0);
    seqLenKv.setHostValue(6, 0, 0, 0, 0);
    seqLenKv.setHostValue(3, 1, 0, 0, 0);
    const std::vector<int32_t> blocks = {3, 0, 4, 2, 1, 0};
    for(int64_t i = 0; i < 6; ++i)
    {
        pageTable.setHostValue(blocks[static_cast<size_t>(i)], i / 3, 0, i % 3, 0);
    }

    const std::unordered_map<int64_t, void*> variantPack = {{1, qT.memory().hostData()},
                                                            {2, kCache.memory().hostData()},
                                                            {3, vCache.memory().hostData()},
                                                            {4, oT.memory().hostData()},
                                                            {6, seqLenQ.memory().hostData()},
                                                            {7, seqLenKv.memory().hostData()},
                                                            {8, pageTable.memory().hostData()},
                                                            {9, pageTable.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    ASSERT_TRUE(executor.isApplicable(bin.data(), bin.size()));
    executor.execute(bin.data(), bin.size(), variantPack);

    const auto kDense = CpuFpReferenceSdpa::gatherPagedKv(kCache, pageTable, seqLenKv, 6);
    const auto vDense = CpuFpReferenceSdpa::gatherPagedKv(vCache, pageTable, seqLenKv, 6);
    hipdnn_data_sdk::utilities::Tensor<float> oRef({2, 2, 3, 8});
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        qT,
        kDense,
        vDense,
        oRef,
        SdpaFwdOptions<float>{}.setMask(noMask).setSeqLens(&seqLenQ, &seqLenKv));
    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(oT, oRef));
}

// The shared band rule rejects left_bound = 0 and values below -1 (hipDNN's band domain), and
// passes positive bounds and -1 through unchanged; an unset left_bound is unbounded (-1). The
// frontend rejects 0 too, so the graph is built raw.
TEST(TestSdpaFwdPlanBand, LeftBoundZeroIsRejected)
{
    const auto extract = [](std::optional<int64_t> left) {
        SdpaAttributesT attrs;
        attrs.left_bound = left;
        attrs.right_bound = 0;
        const auto graphBuilder = makeRawSdpaFwdGraph(attrs);
        const auto* node = GetGraph(graphBuilder.GetBufferPointer())->nodes()->Get(0);
        return extractDiagonalBandParams(*node->attributes_as_SdpaAttributes(), "test");
    };
    EXPECT_EQ(extract(1).leftBound, 1);
    EXPECT_EQ(extract(-1).leftBound, -1);
    EXPECT_EQ(extract(std::nullopt).leftBound, -1);
    EXPECT_THROW(extract(0), std::invalid_argument);
    EXPECT_THROW(extract(-2), std::invalid_argument);
}

// Attention sink: FLOAT [1, H, 1, 1] (cuDNN). The raw graph has H = 2.
TEST(TestSdpaFwdPlanSink, ApplicabilityFollowsCudnnShape)
{
    const auto applicable = [](DataType type, const std::vector<int64_t>& dims) {
        SdpaAttributesT attrs;
        attrs.sink_token_tensor_uid = 10;
        const auto graphBuilder
            = makeRawSdpaFwdGraph(attrs, std::nullopt, std::nullopt, RawSinkSpec{type, dims});
        CpuReferenceGraphExecutor executor;
        return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    };
    EXPECT_TRUE(applicable(DataType::FLOAT, {1, 2, 1, 1}));
    EXPECT_FALSE(applicable(DataType::HALF, {1, 2, 1, 1}));
    EXPECT_FALSE(applicable(DataType::FLOAT, {1, 1, 1, 1}));
    EXPECT_FALSE(applicable(DataType::FLOAT, {2}));
}

// The sink is FLOAT (cuDNN) or the Q dtype: both are applicable with Q = HALF and give the same O,
// the reference's with the sink; another dtype is declined.
TEST(TestSdpaFwdPlanSink, BothDtypes)
{
    using hipdnn_data_sdk::types::half;

    const auto graphFor = [](DataType sinkType, DataType ioType) {
        SdpaAttributesT attrs;
        attrs.sink_token_tensor_uid = 10;
        return makeRawSdpaFwdGraph(
            attrs, std::nullopt, std::nullopt, RawSinkSpec{sinkType, {1, 2, 1, 1}}, {}, ioType);
    };
    CpuReferenceGraphExecutor executor;
    const auto applicable = [&](DataType sinkType, DataType ioType) {
        const auto graphBuilder = graphFor(sinkType, ioType);
        return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    };
    EXPECT_TRUE(applicable(DataType::FLOAT, DataType::HALF));
    EXPECT_TRUE(applicable(DataType::HALF, DataType::HALF));
    EXPECT_FALSE(applicable(DataType::BFLOAT16, DataType::HALF));
    EXPECT_FALSE(applicable(DataType::HALF, DataType::FLOAT));

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    Tensor<half> q(dims);
    Tensor<half> k(dims);
    Tensor<half> v(dims);
    for(auto* tensor : {&q, &k, &v})
    {
        Tensor<float> source(dims);
        source.fillWithRandomValues(-1.0F, 1.0F, 91 + static_cast<unsigned int>(tensor == &k));
        for(size_t i = 0; i < tensor->elementCount(); ++i)
        {
            tensor->memory().hostData()[i] = safeConvert<half>(source.memory().hostData()[i]);
        }
    }
    Tensor<float> sinkFloat({1, 2, 1, 1});
    Tensor<half> sinkHalf({1, 2, 1, 1});
    sinkFloat.setHostValue(0.5F, 0, 0, 0, 0);
    sinkFloat.setHostValue(-0.25F, 0, 1, 0, 0);
    for(int64_t h = 0; h < 2; ++h)
    {
        sinkHalf.setHostValue(safeConvert<half>(sinkFloat.getHostValue(0, h, 0, 0)), 0, h, 0, 0);
    }

    Tensor<half> oFloatSink(dims);
    Tensor<half> oHalfSink(dims);
    const auto run = [&](DataType sinkType, void* sink, Tensor<half>& o) {
        const auto graphBuilder = graphFor(sinkType, DataType::HALF);
        executor.execute(graphBuilder.GetBufferPointer(),
                         graphBuilder.GetSize(),
                         {{1, q.memory().hostData()},
                          {2, k.memory().hostData()},
                          {3, v.memory().hostData()},
                          {4, o.memory().hostData()},
                          {10, sink}});
    };
    run(DataType::FLOAT, sinkFloat.memory().hostData(), oFloatSink);
    run(DataType::HALF, sinkHalf.memory().hostData(), oHalfSink);

    Tensor<half> oRef(dims);
    Tensor<half> oNoSink(dims);
    CpuFpReferenceSdpa::forward(q, k, v, oRef, SdpaFwdOptions<float>{}.setSink(&sinkFloat));
    CpuFpReferenceSdpa::forward(q, k, v, oNoSink);
    bool sinkMatters = false;
    for(size_t i = 0; i < oRef.elementCount(); ++i)
    {
        const auto expected = static_cast<float>(oRef.memory().hostData()[i]);
        EXPECT_EQ(static_cast<float>(oFloatSink.memory().hostData()[i]), expected) << i;
        EXPECT_EQ(static_cast<float>(oHalfSink.memory().hostData()[i]), expected) << i;
        sinkMatters |= expected != static_cast<float>(oNoSink.memory().hostData()[i]);
    }
    EXPECT_TRUE(sinkMatters);
}

// A sink uid with no tensor behind it is not applicable.
TEST(TestSdpaFwdPlanSink, DanglingSinkUidIsNotApplicable)
{
    SdpaAttributesT attrs;
    attrs.sink_token_tensor_uid = 60;
    const auto graphBuilder = makeRawSdpaFwdGraph(attrs);
    const GraphWrapper graphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const SdpaFwdPlanBuilder planBuilder;
    EXPECT_FALSE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
}

// A frontend graph with a sink lowers, the dense plan claims it, and its O and LSE match the
// direct reference given the same sink (GQA, causal, scale); the sink reaches the softmax.
TEST(TestSdpaFwdPlanSink, FrontendGraphExecutesLikeTheDirectReference)
{
    const std::vector<int64_t> qDims = {1, 4, 8, 16};
    const std::vector<int64_t> kDims = {1, 2, 8, 16};
    const std::vector<int64_t> vDims = {1, 2, 8, 8};
    const std::vector<int64_t> oDims = {1, 4, 8, 8};
    const std::vector<int64_t> lseDims = {1, 4, 8, 1};
    const float attnScale = 0.25F;

    const auto graph = buildSinkSdpaFwdGraph(qDims, kDims, vDims, attnScale);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    ASSERT_TRUE(nodeAttributes->sink_token_tensor_uid().has_value());
    EXPECT_EQ(nodeAttributes->sink_token_tensor_uid().value(), 6);

    const SdpaFwdPlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
    const auto builtPlan = planBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const unsigned int seed = getGlobalTestSeed();
    Tensor<float> q(qDims);
    Tensor<float> k(kDims);
    Tensor<float> v(vDims);
    Tensor<float> sink({1, qDims[1], 1, 1});
    q.fillWithRandomValues(-1.0F, 1.0F, seed);
    k.fillWithRandomValues(-1.0F, 1.0F, seed + 1);
    v.fillWithRandomValues(-1.0F, 1.0F, seed + 2);
    const std::vector<float> sinkValues = {-1.0F, 0.5F, 2.0F, 4.0F};
    for(int64_t h = 0; h < qDims[1]; ++h)
    {
        sink.setHostValue(sinkValues[static_cast<size_t>(h)], 0, h, 0, 0);
    }

    Tensor<float> o(oDims);
    Tensor<float> lse(lseDims);
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = q.memory().hostData();
    variantPack[2] = k.memory().hostData();
    variantPack[3] = v.memory().hostData();
    variantPack[4] = o.memory().hostData();
    variantPack[5] = lse.memory().hostData();
    variantPack[6] = sink.memory().hostData();
    builtPlan->execute(variantPack);

    const auto options = SdpaFwdOptions<float>{}.setScale(attnScale).setBand(-1, 0, true);
    Tensor<float> oRef(oDims);
    Tensor<float> lseRef(lseDims);
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        q, k, v, oRef, SdpaFwdOptions<float>{options}.setSink(&sink).setLse(&lseRef));

    const float tolerance = 1e-5F;
    const CpuFpReferenceValidation<float> validation(tolerance, tolerance);
    EXPECT_TRUE(validation.allClose(oRef, o));
    EXPECT_TRUE(validation.allClose(lseRef, lse));

    // The sink adds mass to every row's denominator, so head 3's LSE (sink 4) rises on every row.
    Tensor<float> oNoSink(oDims);
    Tensor<float> lseNoSink(lseDims);
    CpuFpReferenceSdpa::forward<float, float, float, float>(
        q, k, v, oNoSink, SdpaFwdOptions<float>{options}.setLse(&lseNoSink));
    for(int64_t sq = 0; sq < qDims[2]; ++sq)
    {
        EXPECT_GT(lse.getHostValue(0, 3, sq, 0), lseNoSink.getHostValue(0, 3, sq, 0))
            << "sq=" << sq;
    }
}

// Dropout: cuDNN's explicit-mask form (FLOAT mask [B|1, H|1, Sq, Skv] + one-element FLOAT
// dropout_scale) is supported; Philox dropout, RNG_DUMP, a mask without a scale, or a non-FLOAT
// mask are declined. The raw graph is [1, 2, 4, 8] with Sq = Skv = 4; mask uid 20, scale uid 21.
TEST(TestSdpaFwdPlanDropout, Applicability)
{
    const auto applicable = [](SdpaAttributesT attrs, const std::vector<RawExtraTensor>& extras) {
        const auto graphBuilder
            = makeRawSdpaFwdGraph(attrs, std::nullopt, std::nullopt, std::nullopt, extras);
        CpuReferenceGraphExecutor executor;
        return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    };
    SdpaAttributesT withMask;
    withMask.dropout_mask_tensor_uid = 20;
    withMask.dropout_scale_tensor_uid = 21;
    const RawExtraTensor mask{20, "DropoutMask", DataType::FLOAT, {1, 1, 4, 4}};
    const RawExtraTensor scale{21, "DropoutScale", DataType::FLOAT, {1}};
    EXPECT_TRUE(applicable(withMask, {mask, scale}));
    EXPECT_TRUE(applicable(withMask, {{20, "DropoutMask", DataType::FLOAT, {1, 2, 4, 4}}, scale}));
    EXPECT_FALSE(applicable(withMask, {{20, "DropoutMask", DataType::HALF, {1, 1, 4, 4}}, scale}));
    EXPECT_FALSE(applicable(withMask, {{20, "DropoutMask", DataType::FLOAT, {1, 1, 4, 3}}, scale}));

    SdpaAttributesT maskOnly;
    maskOnly.dropout_mask_tensor_uid = 20;
    EXPECT_FALSE(applicable(maskOnly, {mask}));

    SdpaAttributesT philox = withMask;
    philox.dropout_probability = 0.1F;
    EXPECT_FALSE(applicable(philox, {mask, scale}));

    SdpaAttributesT rngDump = withMask;
    rngDump.rng_dump_tensor_uid = 22;
    EXPECT_FALSE(applicable(rngDump, {mask, scale}));
}

// Each case changes one field of an accepted explicit-mask dropout graph: FLOAT mask [1, 2, 4, 4]
// (extras[0], uid 20) and one-element FLOAT dropout_scale (extras[1], uid 21). A Philox seed or
// offset is declined even without dropout_probability, the mask's rows must be Sq, and the scale
// must be FLOAT.
struct FwdDropoutFieldCase
{
    const char* name;
    void (*apply)(SdpaAttributesT&, std::vector<RawExtraTensor>&);
    bool applicable;
};

class TestSdpaFwdPlanDropoutFields : public TestWithParam<FwdDropoutFieldCase>
{
};

TEST_P(TestSdpaFwdPlanDropoutFields, MatchesContract)
{
    SdpaAttributesT attrs;
    attrs.dropout_mask_tensor_uid = 20;
    attrs.dropout_scale_tensor_uid = 21;
    std::vector<RawExtraTensor> extras = {{20, "DropoutMask", DataType::FLOAT, {1, 2, 4, 4}},
                                          {21, "DropoutScale", DataType::FLOAT, {1}}};
    GetParam().apply(attrs, extras);
    const auto graphBuilder
        = makeRawSdpaFwdGraph(attrs, std::nullopt, std::nullopt, std::nullopt, extras);

    CpuReferenceGraphExecutor executor;
    EXPECT_EQ(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()),
              GetParam().applicable);
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestSdpaFwdPlanDropoutFields,
    Values(FwdDropoutFieldCase{"ExplicitMask",
                               [](SdpaAttributesT&, std::vector<RawExtraTensor>&) {},
                               true},
           FwdDropoutFieldCase{"SeedWithoutProbability",
                               [](SdpaAttributesT& a, std::vector<RawExtraTensor>& e) {
                                   a.seed_tensor_uid = 23;
                                   e.push_back({23, "Seed", DataType::INT64, {1}});
                               },
                               false},
           FwdDropoutFieldCase{"OffsetWithoutProbability",
                               [](SdpaAttributesT& a, std::vector<RawExtraTensor>& e) {
                                   a.offset_tensor_uid = 24;
                                   e.push_back({24, "Offset", DataType::INT64, {1}});
                               },
                               false},
           FwdDropoutFieldCase{"HalfScale",
                               [](SdpaAttributesT&, std::vector<RawExtraTensor>& e) {
                                   e[1].dataType = DataType::HALF;
                               },
                               false},
           FwdDropoutFieldCase{
               "MaskRowsDifferFromSq",
               [](SdpaAttributesT&, std::vector<RawExtraTensor>& e) { e[0].dims = {1, 2, 3, 4}; },
               false},
           // The no-mask rule: a dropout_scale with no mask to scale is declined.
           FwdDropoutFieldCase{"ScaleWithoutMask",
                               [](SdpaAttributesT& a, std::vector<RawExtraTensor>& e) {
                                   a.dropout_mask_tensor_uid.reset();
                                   e.erase(e.begin());
                               },
                               false},
           // The element-count rule: a FLOAT dropout_scale must hold one element.
           FwdDropoutFieldCase{
               "MultiElementScale",
               [](SdpaAttributesT&, std::vector<RawExtraTensor>& e) { e[1].dims = {2}; },
               false},
           // The broadcast rule: the mask's head dim is neither H (2) nor 1.
           FwdDropoutFieldCase{
               "MaskHeadsNeitherHNorOne",
               [](SdpaAttributesT&, std::vector<RawExtraTensor>& e) { e[0].dims = {1, 3, 4, 4}; },
               false}),
    [](const TestParamInfo<FwdDropoutFieldCase>& info) { return std::string(info.param.name); });

// A dropout graph runs through the executor and equals the reference called directly.
TEST(TestSdpaFwdPlanDropout, ExecuteMatchesDirectReference)
{
    SdpaAttributesT attrs;
    attrs.dropout_mask_tensor_uid = 20;
    attrs.dropout_scale_tensor_uid = 21;
    const auto graphBuilder
        = makeRawSdpaFwdGraph(attrs,
                              std::nullopt,
                              std::nullopt,
                              std::nullopt,
                              {{20, "DropoutMask", DataType::FLOAT, {1, 2, 4, 4}},
                               {21, "DropoutScale", DataType::FLOAT, {1}}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o(dims);
    hipdnn_data_sdk::utilities::Tensor<float> keepMask({1, 2, 4, 4});
    hipdnn_data_sdk::utilities::Tensor<float> scale({1});
    q.fillWithRandomValues(-1.0F, 1.0F, 71);
    k.fillWithRandomValues(-1.0F, 1.0F, 72);
    v.fillWithRandomValues(-1.0F, 1.0F, 73);
    for(size_t i = 0; i < keepMask.elementCount(); ++i)
    {
        keepMask.memory().hostData()[i] = (i % 3 == 0) ? 0.0F : 1.0F;
    }
    scale.fillWithValue(1.5F);

    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, k.memory().hostData()},
                                                            {3, v.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {20, keepMask.memory().hostData()},
                                                            {21, scale.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    hipdnn_data_sdk::utilities::Tensor<float> oRef(dims);
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, oRef, SdpaFwdOptions<float>{}.setMask(noMask).setDropout(&keepMask, 1.5F));
    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(o, oRef));
}

// Philox dropout with dropout_probability in (0, 1), seed and offset is drawn by the reference
// (SEM-015). With an rng_dump output FLOAT [B, H, Sq, Skv] the reference also writes the mask it
// drew into the dump, whatever the dump held.
// Raw graph [1, 2, 4, 8]; seed uid 23, offset uid 24, rng_dump uid 22.
TEST(TestSdpaFwdPlanDropout, PhiloxIsServedWithOrWithoutAnRngDump)
{
    const auto applicable = [](SdpaAttributesT attrs, const std::vector<RawExtraTensor>& extras) {
        const auto graphBuilder
            = makeRawSdpaFwdGraph(attrs, std::nullopt, std::nullopt, std::nullopt, extras);
        CpuReferenceGraphExecutor executor;
        return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    };
    SdpaAttributesT philox;
    philox.dropout_probability = 0.25F;
    philox.seed_tensor_uid = 23;
    philox.offset_tensor_uid = 24;
    const RawExtraTensor seed{23, "Seed", DataType::INT64, {1}};
    const RawExtraTensor offset{24, "Offset", DataType::INT64, {1}};
    const RawExtraTensor dump{22, "RngDump", DataType::FLOAT, {1, 2, 4, 4}};
    EXPECT_TRUE(applicable(philox, {seed, offset}));

    // Without an rng_dump the plan needs the seed, the offset and a probability in (0, 1), and
    // reads the seed and offset as INT32 or INT64.
    SdpaAttributesT noSeed = philox;
    noSeed.seed_tensor_uid.reset();
    EXPECT_FALSE(applicable(noSeed, {offset}));
    SdpaAttributesT noOffset = philox;
    noOffset.offset_tensor_uid.reset();
    EXPECT_FALSE(applicable(noOffset, {seed}));
    for(const float p : {1.0F, -0.1F, std::numeric_limits<float>::quiet_NaN()})
    {
        SdpaAttributesT outOfRange = philox;
        outOfRange.dropout_probability = p;
        EXPECT_FALSE(applicable(outOfRange, {seed, offset}));
    }
    EXPECT_TRUE(applicable(philox, {{23, "Seed", DataType::INT32, {1}}, offset}));
    EXPECT_TRUE(applicable(philox, {seed, {24, "Offset", DataType::INT32, {1}}}));
    EXPECT_FALSE(applicable(philox, {{23, "Seed", DataType::FLOAT, {1}}, offset}));
    EXPECT_FALSE(applicable(philox, {seed, {24, "Offset", DataType::FLOAT, {1}}}));
    EXPECT_FALSE(applicable(philox, {{23, "Seed", DataType::INT64, {2}}, offset}));
    EXPECT_FALSE(applicable(philox, {seed, {24, "Offset", DataType::INT64, {2}}}));

    SdpaAttributesT withDump = philox;
    withDump.rng_dump_tensor_uid = 22;
    EXPECT_TRUE(applicable(withDump, {seed, offset, dump}));
    EXPECT_FALSE(
        applicable(withDump, {seed, offset, {22, "RngDump", DataType::FLOAT, {1, 1, 4, 4}}}));
    EXPECT_FALSE(
        applicable(withDump, {seed, offset, {22, "RngDump", DataType::HALF, {1, 2, 4, 4}}}));
    // The plan reads the seed and offset to draw the dump, so they must be INT32 or INT64 single
    // elements.
    EXPECT_TRUE(applicable(withDump, {{23, "Seed", DataType::INT32, {1}}, offset, dump}));
    EXPECT_TRUE(applicable(withDump, {seed, {24, "Offset", DataType::INT32, {1}}, dump}));
    EXPECT_FALSE(applicable(withDump, {{23, "Seed", DataType::FLOAT, {1}}, offset, dump}));
    EXPECT_FALSE(applicable(withDump, {seed, {24, "Offset", DataType::FLOAT, {1}}, dump}));
    EXPECT_FALSE(applicable(withDump, {{23, "Seed", DataType::INT64, {2}}, offset, dump}));
    EXPECT_FALSE(applicable(withDump, {seed, {24, "Offset", DataType::INT64, {2}}, dump}));

    SdpaAttributesT certainDrop = withDump;
    certainDrop.dropout_probability = 1.0F;
    EXPECT_FALSE(applicable(certainDrop, {seed, offset, dump}));
}

TEST(TestSdpaFwdPlanDropout, PhiloxWithRngDumpWritesTheDrawnMask)
{
    constexpr float P = 0.25F;
    constexpr int64_t SEED_VALUE = 1234;
    constexpr int64_t OFFSET_VALUE = 5;
    SdpaAttributesT attrs;
    attrs.dropout_probability = P;
    attrs.seed_tensor_uid = 23;
    attrs.offset_tensor_uid = 24;
    attrs.rng_dump_tensor_uid = 22;
    const auto graphBuilder = makeRawSdpaFwdGraph(attrs,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  {{23, "Seed", DataType::INT64, {1}},
                                                   {24, "Offset", DataType::INT64, {1}},
                                                   {22, "RngDump", DataType::FLOAT, {1, 2, 4, 4}}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dump({1, 2, 4, 4});
    hipdnn_data_sdk::utilities::Tensor<int64_t> seed({1});
    hipdnn_data_sdk::utilities::Tensor<int64_t> offset({1});
    q.fillWithRandomValues(-1.0F, 1.0F, 81);
    k.fillWithRandomValues(-1.0F, 1.0F, 82);
    v.fillWithRandomValues(-1.0F, 1.0F, 83);
    dump.fillWithValue(7.0F);
    seed.fillWithValue(SEED_VALUE);
    offset.fillWithValue(OFFSET_VALUE);

    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, k.memory().hostData()},
                                                            {3, v.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {22, dump.memory().hostData()},
                                                            {23, seed.memory().hostData()},
                                                            {24, offset.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    const PhiloxMaskShape shape{1, 2, 4, 4};
    hipdnn_data_sdk::utilities::Tensor<float> keepMask({1, 2, 4, 4});
    int64_t dropped = 0;
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t i = 0; i < 4; ++i)
        {
            for(int64_t j = 0; j < 4; ++j)
            {
                const bool keeps = philoxKeeps(static_cast<uint64_t>(SEED_VALUE),
                                               static_cast<uint64_t>(OFFSET_VALUE),
                                               P,
                                               shape,
                                               0,
                                               h,
                                               i,
                                               j);
                dropped += keeps ? 0 : 1;
                keepMask.setHostValue(keeps ? 1.0F : 0.0F, 0, h, i, j);
                EXPECT_EQ(dump.getHostValue(0, h, i, j), keeps ? 1.0F : 0.0F)
                    << "dump element (" << h << ", " << i << ", " << j << ")";
            }
        }
    }
    EXPECT_GT(dropped, 0);

    hipdnn_data_sdk::utilities::Tensor<float> oRef(dims);
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        oRef,
        SdpaFwdOptions<float>{}.setMask(noMask).setDropout(&keepMask, 1.0F / (1.0F - P)));
    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(o, oRef));
}

TEST(TestSdpaFwdPlanDropout, PhiloxInt32SeedAndOffsetMatchInt64SignExtended)
{
    constexpr float P = 0.25F;
    constexpr int32_t SEED32 = -3;
    constexpr int32_t OFFSET32 = -7;
    constexpr int64_t SEED64 = SEED32;
    constexpr int64_t OFFSET64 = OFFSET32;

    SdpaAttributesT attrs;
    attrs.dropout_probability = P;
    attrs.seed_tensor_uid = 23;
    attrs.offset_tensor_uid = 24;
    attrs.rng_dump_tensor_uid = 22;
    const auto graph32 = makeRawSdpaFwdGraph(attrs,
                                             std::nullopt,
                                             std::nullopt,
                                             std::nullopt,
                                             {{23, "Seed", DataType::INT32, {1}},
                                              {24, "Offset", DataType::INT32, {1}},
                                              {22, "RngDump", DataType::FLOAT, {1, 2, 4, 4}}});
    const auto graph64 = makeRawSdpaFwdGraph(attrs,
                                             std::nullopt,
                                             std::nullopt,
                                             std::nullopt,
                                             {{23, "Seed", DataType::INT64, {1}},
                                              {24, "Offset", DataType::INT64, {1}},
                                              {22, "RngDump", DataType::FLOAT, {1, 2, 4, 4}}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o32(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o64(dims);
    hipdnn_data_sdk::utilities::Tensor<float> dump32({1, 2, 4, 4});
    hipdnn_data_sdk::utilities::Tensor<float> dump64({1, 2, 4, 4});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seed32({1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> offset32({1});
    hipdnn_data_sdk::utilities::Tensor<int64_t> seed64({1});
    hipdnn_data_sdk::utilities::Tensor<int64_t> offset64({1});
    q.fillWithRandomValues(-1.0F, 1.0F, 81);
    k.fillWithRandomValues(-1.0F, 1.0F, 82);
    v.fillWithRandomValues(-1.0F, 1.0F, 83);
    dump32.fillWithValue(7.0F);
    dump64.fillWithValue(7.0F);
    seed32.fillWithValue(SEED32);
    offset32.fillWithValue(OFFSET32);
    seed64.fillWithValue(SEED64);
    offset64.fillWithValue(OFFSET64);

    CpuReferenceGraphExecutor executor;
    executor.execute(graph32.GetBufferPointer(),
                     graph32.GetSize(),
                     {{1, q.memory().hostData()},
                      {2, k.memory().hostData()},
                      {3, v.memory().hostData()},
                      {4, o32.memory().hostData()},
                      {22, dump32.memory().hostData()},
                      {23, seed32.memory().hostData()},
                      {24, offset32.memory().hostData()}});
    executor.execute(graph64.GetBufferPointer(),
                     graph64.GetSize(),
                     {{1, q.memory().hostData()},
                      {2, k.memory().hostData()},
                      {3, v.memory().hostData()},
                      {4, o64.memory().hostData()},
                      {22, dump64.memory().hostData()},
                      {23, seed64.memory().hostData()},
                      {24, offset64.memory().hostData()}});

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(dump32, dump64));
    EXPECT_TRUE(exactValidation.allClose(o32, o64));
}

// Without an rng_dump the reference draws the mask from the seed, the offset and the probability
// (SEM-015): O equals the explicit-mask plan fed the mask element by element, with scale
// 1 / (1 - p). Raw graph [1, 2, 4, 8]; seed uid 23, offset uid 24.
TEST(TestSdpaFwdPlanDropout, PhiloxWithoutRngDumpDrawsTheMask)
{
    constexpr float P = 0.25F;
    constexpr int64_t SEED_VALUE = 1234;
    constexpr int64_t OFFSET_VALUE = 5;
    SdpaAttributesT attrs;
    attrs.dropout_probability = P;
    attrs.seed_tensor_uid = 23;
    attrs.offset_tensor_uid = 24;
    const auto graphBuilder = makeRawSdpaFwdGraph(
        attrs,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        {{23, "Seed", DataType::INT64, {1}}, {24, "Offset", DataType::INT64, {1}}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    Tensor<float> q(dims);
    Tensor<float> k(dims);
    Tensor<float> v(dims);
    Tensor<float> o(dims);
    Tensor<int64_t> seed({1});
    Tensor<int64_t> offset({1});
    q.fillWithRandomValues(-1.0F, 1.0F, 81);
    k.fillWithRandomValues(-1.0F, 1.0F, 82);
    v.fillWithRandomValues(-1.0F, 1.0F, 83);
    seed.fillWithValue(SEED_VALUE);
    offset.fillWithValue(OFFSET_VALUE);

    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, k.memory().hostData()},
                                                            {3, v.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {23, seed.memory().hostData()},
                                                            {24, offset.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    const PhiloxMaskShape shape{1, 2, 4, 4};
    Tensor<float> keepMask({1, 2, 4, 4});
    int64_t dropped = 0;
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t i = 0; i < 4; ++i)
        {
            for(int64_t j = 0; j < 4; ++j)
            {
                const bool keeps = philoxKeeps(static_cast<uint64_t>(SEED_VALUE),
                                               static_cast<uint64_t>(OFFSET_VALUE),
                                               P,
                                               shape,
                                               0,
                                               h,
                                               i,
                                               j);
                dropped += keeps ? 0 : 1;
                keepMask.setHostValue(keeps ? 1.0F : 0.0F, 0, h, i, j);
            }
        }
    }
    EXPECT_GT(dropped, 0);

    Tensor<float> oRef(dims);
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        oRef,
        SdpaFwdOptions<float>{}.setMask(noMask).setDropout(&keepMask, 1.0F / (1.0F - P)));
    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(o, oRef));
}

// cuDNN's Max and Sum_exp row statistics are FLOAT outputs [B, H, Sq, 1]; a missing or non-FLOAT
// tensor is not applicable. The raw graph is [1, 2, 4, 8].
TEST(TestSdpaFwdPlanRowStats, ApplicabilityRequiresFloatOutputs)
{
    const auto applicable = [](bool max, DataType type, bool present) {
        SdpaAttributesT attrs;
        std::vector<RawExtraTensor> extras;
        if(max)
        {
            attrs.max_tensor_uid = 50;
        }
        else
        {
            attrs.sum_exp_tensor_uid = 50;
        }
        if(present)
        {
            extras.push_back({50, "stat", type, {1, 2, 4, 1}});
        }
        const auto graphBuilder
            = makeRawSdpaFwdGraph(attrs, std::nullopt, std::nullopt, std::nullopt, extras);
        CpuReferenceGraphExecutor executor;
        return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    };
    for(const bool max : {true, false})
    {
        EXPECT_TRUE(applicable(max, DataType::FLOAT, true)) << max;
        EXPECT_FALSE(applicable(max, DataType::HALF, true)) << max;
        EXPECT_FALSE(applicable(max, DataType::FLOAT, false)) << max;
    }
}

// cuDNN ALiBi is applicable only with top-left causal masking (SEM-021): right bound 0 (directly
// or through causal_mask) and top-left alignment.
TEST(TestSdpaFwdPlanAlibi, ApplicableOnlyWithTopLeftCausal)
{
    const auto applicable = [](SdpaAttributesT attrs) {
        attrs.alibi_mask = true;
        const auto graphBuilder = makeRawSdpaFwdGraph(attrs);
        CpuReferenceGraphExecutor executor;
        return executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    };
    SdpaAttributesT causal;
    causal.right_bound = 0;
    EXPECT_TRUE(applicable(causal));
    SdpaAttributesT deprecatedCausal;
    deprecatedCausal.causal_mask = true;
    EXPECT_TRUE(applicable(deprecatedCausal));
    EXPECT_FALSE(applicable(SdpaAttributesT{}));
    SdpaAttributesT window;
    window.right_bound = 2;
    EXPECT_FALSE(applicable(window));
    SdpaAttributesT bottomRight;
    bottomRight.right_bound = 0;
    bottomRight.diagonal_alignment = DiagonalAlignment::BOTTOM_RIGHT;
    EXPECT_FALSE(applicable(bottomRight));
}

// The executor writes Max and Sum_exp from the same row statistics as the LSE:
// LSE = Max + log(Sum_exp), and both equal the reference called directly.
TEST(TestSdpaFwdPlanRowStats, ExecuteWritesMaxAndSumExpConsistentWithLse)
{
    SdpaAttributesT attrs;
    attrs.stats_tensor_uid = 49;
    attrs.max_tensor_uid = 50;
    attrs.sum_exp_tensor_uid = 51;
    attrs.right_bound = 0;
    const auto graphBuilder = makeRawSdpaFwdGraph(attrs,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  {{49, "lse", DataType::FLOAT, {1, 2, 4, 1}},
                                                   {50, "max", DataType::FLOAT, {1, 2, 4, 1}},
                                                   {51, "sum_exp", DataType::FLOAT, {1, 2, 4, 1}}});

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    hipdnn_data_sdk::utilities::Tensor<float> q(dims);
    hipdnn_data_sdk::utilities::Tensor<float> k(dims);
    hipdnn_data_sdk::utilities::Tensor<float> v(dims);
    hipdnn_data_sdk::utilities::Tensor<float> o(dims);
    hipdnn_data_sdk::utilities::Tensor<float> lse({1, 2, 4, 1});
    hipdnn_data_sdk::utilities::Tensor<float> rowMax({1, 2, 4, 1});
    hipdnn_data_sdk::utilities::Tensor<float> rowSumExp({1, 2, 4, 1});
    q.fillWithRandomValues(-1.0F, 1.0F, 61);
    k.fillWithRandomValues(-1.0F, 1.0F, 62);
    v.fillWithRandomValues(-1.0F, 1.0F, 63);
    const std::unordered_map<int64_t, void*> variantPack = {{1, q.memory().hostData()},
                                                            {2, k.memory().hostData()},
                                                            {3, v.memory().hostData()},
                                                            {4, o.memory().hostData()},
                                                            {49, lse.memory().hostData()},
                                                            {50, rowMax.memory().hostData()},
                                                            {51, rowSumExp.memory().hostData()}};
    CpuReferenceGraphExecutor executor;
    executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    hipdnn_data_sdk::utilities::Tensor<float> oRef(dims);
    hipdnn_data_sdk::utilities::Tensor<float> maxRef({1, 2, 4, 1});
    hipdnn_data_sdk::utilities::Tensor<float> sumExpRef({1, 2, 4, 1});
    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        oRef,
        SdpaFwdOptions<float>{}.setBand(-1, 0, true).setRowStats(&maxRef, &sumExpRef));
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t sq = 0; sq < 4; ++sq)
        {
            const auto m = rowMax.getHostValue(0, h, sq, 0);
            const auto se = rowSumExp.getHostValue(0, h, sq, 0);
            EXPECT_NEAR(m, maxRef.getHostValue(0, h, sq, 0), 1e-6F);
            EXPECT_NEAR(se, sumExpRef.getHostValue(0, h, sq, 0), 1e-5F);
            EXPECT_GE(se, 1.0F); // the max term contributes exp(0)
            EXPECT_NEAR(lse.getHostValue(0, h, sq, 0), m + std::log(se), 1e-5F);
        }
    }
}

TEST(TestSdpaFwdPlanBuilder, IsApplicableCuSeqLenRules)
{
    const SdpaFwdPlanBuilder planBuilder;

    // Control: the same graph without cu_seq_len is accepted.
    {
        const auto baseline = makeRawSdpaFwdGraph(SdpaAttributesT{});
        const GraphWrapper baselineWrapper(baseline.GetBufferPointer(), baseline.GetSize());
        ASSERT_TRUE(
            planBuilder.isApplicable(baselineWrapper.getNode(0), baselineWrapper.getTensorMap()));
    }

    const auto checkCu = [&](bool paddingMask,
                             bool useCuQ,
                             bool useCuKv,
                             bool useSeqQ,
                             bool useSeqKv,
                             const std::vector<int64_t>& cuDims = {2, 1, 1, 1},
                             const std::vector<int64_t>& cuStrides = {1, 1, 1, 1}) {
        SdpaAttributesT attrs;
        attrs.padding_mask = paddingMask;
        std::vector<RawExtraTensor> extras;
        if(useCuQ)
        {
            attrs.cu_seq_len_q_tensor_uid = 52;
            extras.push_back({52, "CuSeqLenQ", DataType::INT32, cuDims});
        }
        if(useCuKv)
        {
            attrs.cu_seq_len_kv_tensor_uid = 53;
            extras.push_back({53, "CuSeqLenKv", DataType::INT32, cuDims});
        }
        std::optional<RawSeqLenSpec> seqSpec;
        if(useSeqQ || useSeqKv)
        {
            seqSpec = RawSeqLenSpec{DataType::INT32, {1, 1, 1, 1}, true};
        }
        auto graphBuffer
            = makeRawSdpaFwdGraph(attrs, std::nullopt, seqSpec, std::nullopt, extras).Release();
        if(!useSeqQ && seqSpec.has_value())
        {
            auto graphT = UnPackGraph(graphBuffer.data());
            graphT->nodes[0]->attributes.AsSdpaAttributes()->seq_len_q_tensor_uid.reset();
            flatbuffers::FlatBufferBuilder fbb;
            fbb.Finish(CreateGraph(fbb, graphT.get()));
            graphBuffer = fbb.Release();
        }
        if(!useSeqKv && seqSpec.has_value())
        {
            auto graphT = UnPackGraph(graphBuffer.data());
            graphT->nodes[0]->attributes.AsSdpaAttributes()->seq_len_kv_tensor_uid.reset();
            flatbuffers::FlatBufferBuilder fbb;
            fbb.Finish(CreateGraph(fbb, graphT.get()));
            graphBuffer = fbb.Release();
        }
        if(cuStrides != std::vector<int64_t>{1, 1, 1, 1})
        {
            auto graphT = UnPackGraph(graphBuffer.data());
            for(auto& t : graphT->tensors)
            {
                if(t->uid == 52 || t->uid == 53)
                {
                    t->strides = cuStrides;
                }
            }
            flatbuffers::FlatBufferBuilder fbb;
            fbb.Finish(CreateGraph(fbb, graphT.get()));
            graphBuffer = fbb.Release();
        }
        const GraphWrapper graphWrapper(graphBuffer.data(), graphBuffer.size());
        return planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap());
    };

    // padding_mask == false with cu_seq_len is rejected on each side and both.
    EXPECT_FALSE(checkCu(false, true, false, false, false));
    EXPECT_FALSE(checkCu(false, false, true, false, false));
    EXPECT_FALSE(checkCu(false, true, true, false, false));

    // padding_mask == true with both cu_seq_len and both mixed forms is accepted.
    EXPECT_TRUE(checkCu(true, true, true, false, false));
    EXPECT_TRUE(checkCu(true, true, false, false, true));
    EXPECT_TRUE(checkCu(true, false, true, true, false));

    // Single-side cu_seq_len and same-side seq_len + cu_seq_len are rejected.
    EXPECT_FALSE(checkCu(true, true, false, false, false));
    EXPECT_FALSE(checkCu(true, false, true, false, false));
    EXPECT_FALSE(checkCu(true, true, false, true, true));
    EXPECT_FALSE(checkCu(true, false, true, true, true));

    // Invalid cu_seq_len shape or non-unit stride is rejected.
    EXPECT_FALSE(checkCu(true, true, true, false, false, {1, 1, 1, 1}));
    EXPECT_FALSE(checkCu(true, true, true, false, false, {2, 1, 1, 1}, {2, 1, 1, 1}));
}

TEST(TestSdpaFwdPlanBuilder, ExecutesWithCuSeqLenAndMixedFormsBitForBitIdenticalToSeqLen)
{
    const std::vector<int64_t> qDims = {2, 2, 4, 8};
    const std::vector<int64_t> kvDims = {2, 2, 5, 8};
    SdpaFwdTensorBundle<float> refBundle(qDims, kvDims, kvDims, /*seed=*/17);

    Tensor<int32_t> seqLenQ({2, 1, 1, 1});
    Tensor<int32_t> seqLenKv({2, 1, 1, 1});
    seqLenQ.setHostValue(3, 0, 0, 0, 0);
    seqLenQ.setHostValue(1, 1, 0, 0, 0);
    seqLenKv.setHostValue(4, 0, 0, 0, 0);
    seqLenKv.setHostValue(2, 1, 0, 0, 0);

    // Prefix sums matching seqLenQ = {3, 1} and seqLenKv = {4, 2}.
    Tensor<int32_t> cuSeqLenQ({3, 1, 1, 1});
    Tensor<int32_t> cuSeqLenKv({3, 1, 1, 1});
    cuSeqLenQ.setHostValue(0, 0, 0, 0, 0);
    cuSeqLenQ.setHostValue(3, 1, 0, 0, 0);
    cuSeqLenQ.setHostValue(4, 2, 0, 0, 0);
    cuSeqLenKv.setHostValue(0, 0, 0, 0, 0);
    cuSeqLenKv.setHostValue(4, 1, 0, 0, 0);
    cuSeqLenKv.setHostValue(6, 2, 0, 0, 0);

    Tensor<float> oRef({2, 2, 4, 8});
    Tensor<float> lseRef({2, 2, 4, 1});
    CpuFpReferenceSdpa::forward(
        refBundle.qTensor,
        refBundle.kTensor,
        refBundle.vTensor,
        oRef,
        SdpaFwdOptions<float>{}.setSeqLens(&seqLenQ, &seqLenKv).setLse(&lseRef));

    const auto runVariant = [&](bool cuQ, bool cuKv) {
        const auto baseGraph = makeRawSdpaFwdGraph(SdpaAttributesT{});
        auto graphT = UnPackGraph(baseGraph.GetBufferPointer());
        const auto qStrides = hipdnn_data_sdk::utilities::generateStrides(qDims);
        const auto kvStrides = hipdnn_data_sdk::utilities::generateStrides(kvDims);
        for(auto& t : graphT->tensors)
        {
            if(t->uid == 1 || t->uid == 4)
            {
                t->dims = qDims;
                t->strides = qStrides;
            }
            else if(t->uid == 2 || t->uid == 3)
            {
                t->dims = kvDims;
                t->strides = kvStrides;
            }
        }
        auto lseTensor = std::make_unique<TensorAttributesT>();
        lseTensor->uid = 50;
        lseTensor->name = "Stats";
        lseTensor->data_type = DataType::FLOAT;
        lseTensor->dims = {2, 2, 4, 1};
        lseTensor->strides = hipdnn_data_sdk::utilities::generateStrides(lseTensor->dims);
        graphT->tensors.push_back(std::move(lseTensor));

        const auto addLenTensor = [&](int64_t uid, const std::vector<int64_t>& dims) {
            auto t = std::make_unique<TensorAttributesT>();
            t->uid = uid;
            t->data_type = DataType::INT32;
            t->dims = dims;
            t->strides = {1, 1, 1, 1};
            graphT->tensors.push_back(std::move(t));
        };
        auto* attrs = graphT->nodes[0]->attributes.AsSdpaAttributes();
        attrs->padding_mask = true;
        attrs->stats_tensor_uid = 50;
        if(cuQ)
        {
            addLenTensor(60, {3, 1, 1, 1});
            attrs->cu_seq_len_q_tensor_uid = 60;
        }
        else
        {
            addLenTensor(60, {2, 1, 1, 1});
            attrs->seq_len_q_tensor_uid = 60;
        }
        if(cuKv)
        {
            addLenTensor(61, {3, 1, 1, 1});
            attrs->cu_seq_len_kv_tensor_uid = 61;
        }
        else
        {
            addLenTensor(61, {2, 1, 1, 1});
            attrs->seq_len_kv_tensor_uid = 61;
        }

        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const auto buf = fbb.Release();

        Tensor<float> oOut(qDims);
        Tensor<float> lseOut({2, 2, 4, 1});
        oOut.fillWithValue(std::numeric_limits<float>::quiet_NaN());
        lseOut.fillWithValue(std::numeric_limits<float>::quiet_NaN());
        const std::unordered_map<int64_t, void*> pack = {
            {1, refBundle.qTensor.memory().hostData()},
            {2, refBundle.kTensor.memory().hostData()},
            {3, refBundle.vTensor.memory().hostData()},
            {4, oOut.memory().hostData()},
            {50, lseOut.memory().hostData()},
            {60, cuQ ? cuSeqLenQ.memory().hostData() : seqLenQ.memory().hostData()},
            {61, cuKv ? cuSeqLenKv.memory().hostData() : seqLenKv.memory().hostData()},
        };
        CpuReferenceGraphExecutor executor;
        ASSERT_TRUE(executor.isApplicable(const_cast<uint8_t*>(buf.data()), buf.size()));
        executor.execute(const_cast<uint8_t*>(buf.data()), buf.size(), pack);

        const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
        const CpuFpReferenceValidation<float> exactLse(0.0F, 0.0F, MatchingInfinities::ACCEPTED);
        EXPECT_TRUE(exact.allClose(oOut, oRef)) << "cuQ=" << cuQ << " cuKv=" << cuKv;
        EXPECT_TRUE(exactLse.allClose(lseOut, lseRef)) << "cuQ=" << cuQ << " cuKv=" << cuKv;
    };

    runVariant(true, true);
    runVariant(true, false);
    runVariant(false, true);
    // Clamping: cu[b+1] - cu[b] > maxSeq clamps to maxSeq, and cu[b+1] < cu[b] clamps to 0.
    cuSeqLenQ.setHostValue(10, 1, 0, 0, 0); // batch 0: 10 - 0 -> clamped to 4; batch 1: 4 - 10 -> 0
    cuSeqLenKv.setHostValue(9, 1, 0, 0, 0); // batch 0: 9 - 0 -> clamped to 5; batch 1: 6 - 9 -> 0
    seqLenQ.setHostValue(4, 0, 0, 0, 0);
    seqLenQ.setHostValue(0, 1, 0, 0, 0);
    seqLenKv.setHostValue(5, 0, 0, 0, 0);
    seqLenKv.setHostValue(0, 1, 0, 0, 0);
    CpuFpReferenceSdpa::forward(
        refBundle.qTensor,
        refBundle.kTensor,
        refBundle.vTensor,
        oRef,
        SdpaFwdOptions<float>{}.setSeqLens(&seqLenQ, &seqLenKv).setLse(&lseRef));
    runVariant(true, true);
}

TEST(TestSdpaFwdPlanBuilder, IsApplicableAndExecutesWithStatsOutput)
{
    // A graph configured to emit the softmax log-sum-exp (LSE) stats output is supported.
    // The plan must be applicable, build into the concrete SdpaFwdPlan, report the stats uid
    // among its output tensor ids, and write rank-4 [B, H, Sq, 1] LSE values when executed.
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    SdpaFwdTensorBundle<float> tensorBundle(qDims, kDims, vDims, /*seed=*/1);

    auto graphTuple = buildSdpaFwdGraph(tensorBundle,
                                        DataType::FLOAT,
                                        /*causalMask=*/false,
                                        /*causalMaskBottomRight=*/false,
                                        /*leftBound=*/std::nullopt,
                                        /*rightBound=*/std::nullopt,
                                        hipdnn_frontend::DiagonalAlignment::TOP_LEFT,
                                        /*alibiMask=*/false,
                                        /*generateStats=*/true);
    const auto& graph = std::get<0>(graphTuple);
    auto& variantPack = std::get<1>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    ASSERT_TRUE(nodeAttributes->stats_tensor_uid().has_value());
    const int64_t statsUid = nodeAttributes->stats_tensor_uid().value();

    const SdpaFwdPlanBuilder planBuilder;
    EXPECT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    const auto builtPlan = planBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));
    auto* concretePlan = dynamic_cast<SdpaFwdPlan*>(builtPlan.get());
    ASSERT_NE(concretePlan, nullptr);

    // The stats uid must be reported as an output so the harness binds and validates it.
    const auto outputIds = concretePlan->getOutputTensorIds();
    EXPECT_NE(std::find(outputIds.begin(), outputIds.end(), statsUid), outputIds.end());

    // Allocate the rank-4 LSE output buffer and bind it before executing.
    hipdnn_data_sdk::utilities::Tensor<float> lseTensor({qDims[0], qDims[1], qDims[2], 1});
    lseTensor.fillWithValue(-1.0f);
    variantPack[statsUid] = lseTensor.memory().hostData();

    builtPlan->execute(variantPack);

    // Independently compute the expected LSE via the direct reference and compare.
    SdpaFwdTensorBundle<float> directBundle(qDims, kDims, vDims, /*seed=*/1);
    hipdnn_data_sdk::utilities::Tensor<float> directLse({qDims[0], qDims[1], qDims[2], 1});
    CpuFpReferenceSdpa::forward<float, float, float, float, float>(
        directBundle.qTensor,
        directBundle.kTensor,
        directBundle.vTensor,
        directBundle.oTensor,
        SdpaFwdOptions<float>{}.setLse(&directLse));

    const float tolerance = 1e-5f;
    const CpuFpReferenceValidation<float> lseValidation(tolerance, tolerance);
    EXPECT_TRUE(lseValidation.allClose(directLse, lseTensor))
        << "Plan-produced LSE does not match the direct CpuFpReferenceSdpa LSE output.";
}

TEST(TestSdpaFwdPlanBuilder, DeprecatedCausalMaskMatchesExplicitTopLeftBounds)
{
    // The dispatcher in SdpaFwdPlanBuilder maps the deprecated causal_mask=true flag
    // to (leftBound=-1, rightBound=0, TOP_LEFT). This test verifies that mapping by
    // running two graphs that should produce bit-for-bit identical output:
    //   (a) causal_mask=true                         (deprecated path)
    //   (b) leftBound=-1, rightBound=0, TOP_LEFT     (modern path)
    const std::vector<int64_t> qDims = {1, 2, 4, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    const unsigned int seed = getGlobalTestSeed();
    SdpaFwdTensorBundle<float> deprecatedBundle(qDims, kDims, vDims, seed);
    SdpaFwdTensorBundle<float> explicitBundle(qDims, kDims, vDims, seed);

    // (a) Deprecated causal_mask=true
    auto deprecatedGraphTuple = buildSdpaFwdGraph(deprecatedBundle,
                                                  DataType::FLOAT,
                                                  /*causalMask=*/true);
    const auto& deprecatedGraph = std::get<0>(deprecatedGraphTuple);
    auto [depBin, depErr] = deprecatedGraph->to_binary();
    ASSERT_TRUE(depErr.is_good()) << depErr.get_message();
    const GraphWrapper depWrapper(depBin.data(), depBin.size());

    // (b) Explicit (leftBound=-1, rightBound=0, TOP_LEFT)
    auto explicitGraphTuple = buildSdpaFwdGraph(explicitBundle,
                                                DataType::FLOAT,
                                                /*causalMask=*/false,
                                                /*causalMaskBottomRight=*/false,
                                                /*leftBound=*/-1,
                                                /*rightBound=*/0,
                                                hipdnn_frontend::DiagonalAlignment::TOP_LEFT);
    const auto& explicitGraph = std::get<0>(explicitGraphTuple);
    auto [expBin, expErr] = explicitGraph->to_binary();
    ASSERT_TRUE(expErr.is_good()) << expErr.get_message();
    const GraphWrapper expWrapper(expBin.data(), expBin.size());

    const SdpaFwdPlanBuilder planBuilder;

    // Execute deprecated-path plan
    {
        const auto plan = planBuilder.buildNodePlan(depWrapper, depWrapper.getNode(0));
        const auto* attrs = depWrapper.getNode(0).attributes_as_SdpaAttributes();
        std::unordered_map<int64_t, void*> vp;
        vp[attrs->q_tensor_uid()] = deprecatedBundle.qTensor.memory().hostData();
        vp[attrs->k_tensor_uid()] = deprecatedBundle.kTensor.memory().hostData();
        vp[attrs->v_tensor_uid()] = deprecatedBundle.vTensor.memory().hostData();
        vp[attrs->o_tensor_uid()] = deprecatedBundle.oTensor.memory().hostData();
        plan->execute(vp);
    }

    // Execute explicit-bounds plan
    {
        const auto plan = planBuilder.buildNodePlan(expWrapper, expWrapper.getNode(0));
        const auto* attrs = expWrapper.getNode(0).attributes_as_SdpaAttributes();
        std::unordered_map<int64_t, void*> vp;
        vp[attrs->q_tensor_uid()] = explicitBundle.qTensor.memory().hostData();
        vp[attrs->k_tensor_uid()] = explicitBundle.kTensor.memory().hostData();
        vp[attrs->v_tensor_uid()] = explicitBundle.vTensor.memory().hostData();
        vp[attrs->o_tensor_uid()] = explicitBundle.oTensor.memory().hostData();
        plan->execute(vp);
    }

    // Both code paths feed the same arguments into CpuFpReferenceSdpa::forward, so
    // results must match to within bit-for-bit tolerance.
    const float tolerance = 0.0f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(deprecatedBundle.oTensor, explicitBundle.oTensor))
        << "Deprecated causal_mask=true should produce identical output to "
           "leftBound=-1, rightBound=0, TOP_LEFT alignment.";
}

TEST(TestSdpaFwdPlanBuilder, DeprecatedCausalMaskBottomRightMatchesExplicitBottomRightBounds)
{
    // The dispatcher maps the deprecated causal_mask_bottom_right=true flag to
    // (leftBound=-1, rightBound=0, BOTTOM_RIGHT). Verify by comparing against an
    // explicit bottom-right window configuration. Use Sq != Skv so that TOP_LEFT
    // and BOTTOM_RIGHT alignments produce different output, catching any bug
    // where the dispatcher forgets to set the alignment to BOTTOM_RIGHT.
    const std::vector<int64_t> qDims = {1, 2, 2, 8};
    const std::vector<int64_t> kDims = {1, 2, 4, 8};
    const std::vector<int64_t> vDims = {1, 2, 4, 8};

    const unsigned int seed = getGlobalTestSeed();
    SdpaFwdTensorBundle<float> deprecatedBundle(qDims, kDims, vDims, seed);
    SdpaFwdTensorBundle<float> explicitBundle(qDims, kDims, vDims, seed);

    // (a) Deprecated causal_mask_bottom_right=true
    auto deprecatedGraphTuple = buildSdpaFwdGraph(deprecatedBundle,
                                                  DataType::FLOAT,
                                                  /*causalMask=*/false,
                                                  /*causalMaskBottomRight=*/true,
                                                  /*leftBound=*/std::nullopt,
                                                  /*rightBound=*/std::nullopt,
                                                  hipdnn_frontend::DiagonalAlignment::TOP_LEFT);
    const auto& deprecatedGraph = std::get<0>(deprecatedGraphTuple);
    auto [depBin, depErr] = deprecatedGraph->to_binary();
    ASSERT_TRUE(depErr.is_good()) << depErr.get_message();
    const GraphWrapper depWrapper(depBin.data(), depBin.size());

    // (b) Explicit (leftBound=-1, rightBound=0, BOTTOM_RIGHT)
    auto explicitGraphTuple = buildSdpaFwdGraph(explicitBundle,
                                                DataType::FLOAT,
                                                /*causalMask=*/false,
                                                /*causalMaskBottomRight=*/false,
                                                /*leftBound=*/-1,
                                                /*rightBound=*/0,
                                                hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT);
    const auto& explicitGraph = std::get<0>(explicitGraphTuple);
    auto [expBin, expErr] = explicitGraph->to_binary();
    ASSERT_TRUE(expErr.is_good()) << expErr.get_message();
    const GraphWrapper expWrapper(expBin.data(), expBin.size());

    const SdpaFwdPlanBuilder planBuilder;

    // Execute deprecated-path plan
    {
        const auto plan = planBuilder.buildNodePlan(depWrapper, depWrapper.getNode(0));
        const auto* attrs = depWrapper.getNode(0).attributes_as_SdpaAttributes();
        std::unordered_map<int64_t, void*> vp;
        vp[attrs->q_tensor_uid()] = deprecatedBundle.qTensor.memory().hostData();
        vp[attrs->k_tensor_uid()] = deprecatedBundle.kTensor.memory().hostData();
        vp[attrs->v_tensor_uid()] = deprecatedBundle.vTensor.memory().hostData();
        vp[attrs->o_tensor_uid()] = deprecatedBundle.oTensor.memory().hostData();
        plan->execute(vp);
    }

    // Execute explicit-bounds plan
    {
        const auto plan = planBuilder.buildNodePlan(expWrapper, expWrapper.getNode(0));
        const auto* attrs = expWrapper.getNode(0).attributes_as_SdpaAttributes();
        std::unordered_map<int64_t, void*> vp;
        vp[attrs->q_tensor_uid()] = explicitBundle.qTensor.memory().hostData();
        vp[attrs->k_tensor_uid()] = explicitBundle.kTensor.memory().hostData();
        vp[attrs->v_tensor_uid()] = explicitBundle.vTensor.memory().hostData();
        vp[attrs->o_tensor_uid()] = explicitBundle.oTensor.memory().hostData();
        plan->execute(vp);
    }

    const float tolerance = 0.0f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(deprecatedBundle.oTensor, explicitBundle.oTensor))
        << "Deprecated causal_mask_bottom_right=true should produce identical output to "
           "leftBound=-1, rightBound=0, BOTTOM_RIGHT alignment.";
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
    MaskSpelling merged;
};

class TestSdpaFwdPlanBuilderDeprecatedCausalMask
    : public TestWithParam<DeprecatedCausalMaskMergeCase>
{
};

void executeSdpaFwdPlan(SdpaFwdTensorBundle<float>& bundle, const MaskSpelling& mask)
{
    auto graphTuple = buildSdpaFwdGraph(bundle,
                                        DataType::FLOAT,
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

    const SdpaFwdPlanBuilder planBuilder;
    planBuilder.buildNodePlan(wrapper, wrapper.getNode(0))->execute(variantPack);
}

} // namespace

TEST_P(TestSdpaFwdPlanBuilderDeprecatedCausalMask, MatchesMergedExplicitBounds)
{
    const auto& param = GetParam();
    // Sq != Skv so TOP_LEFT and BOTTOM_RIGHT alignments produce different output.
    const std::vector<int64_t> qDims = {1, 2, 2, 8};
    const std::vector<int64_t> kvDims = {1, 2, 4, 8};
    const unsigned int seed = getGlobalTestSeed();
    SdpaFwdTensorBundle<float> deprecatedBundle(qDims, kvDims, kvDims, seed);
    SdpaFwdTensorBundle<float> mergedBundle(qDims, kvDims, kvDims, seed);

    executeSdpaFwdPlan(deprecatedBundle, param.deprecated);
    executeSdpaFwdPlan(mergedBundle, param.merged);

    const CpuFpReferenceValidation<float> exactValidation(0.0f, 0.0f);
    EXPECT_TRUE(exactValidation.allClose(deprecatedBundle.oTensor, mergedBundle.oTensor));
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestSdpaFwdPlanBuilderDeprecatedCausalMask,
    Values(
        DeprecatedCausalMaskMergeCase{
            "CausalWithRightBoundOnly",
            {true, false, std::nullopt, 0, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            {false, false, -1, 0, hipdnn_frontend::DiagonalAlignment::TOP_LEFT}},
        DeprecatedCausalMaskMergeCase{
            "CausalWithUnboundedRight",
            {true, false, std::nullopt, -1, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            {false, false, -1, 0, hipdnn_frontend::DiagonalAlignment::TOP_LEFT}},
        DeprecatedCausalMaskMergeCase{
            "CausalWithLeftBoundOnly",
            {true, false, 1, std::nullopt, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            {false, false, 1, 0, hipdnn_frontend::DiagonalAlignment::TOP_LEFT}},
        DeprecatedCausalMaskMergeCase{
            "CausalWithBottomRightAlignment",
            {true,
             false,
             std::nullopt,
             std::nullopt,
             hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT},
            {false, false, -1, 0, hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT}},
        DeprecatedCausalMaskMergeCase{
            "BottomRightWithRightBoundOnly",
            {false, true, std::nullopt, 1, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            {false, false, -1, 1, hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT}},
        DeprecatedCausalMaskMergeCase{
            "BottomRightWithLeftBoundOnly",
            {false, true, 1, std::nullopt, hipdnn_frontend::DiagonalAlignment::TOP_LEFT},
            {false, false, 1, 0, hipdnn_frontend::DiagonalAlignment::BOTTOM_RIGHT}}),
    [](const TestParamInfo<DeprecatedCausalMaskMergeCase>& info) {
        return std::string(info.param.name);
    });

TEST(TestSdpaFwdPlanBuilder, BothDeprecatedCausalMasksThrow)
{
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    SdpaFwdTensorBundle<float> bundle(dims, dims, dims, getGlobalTestSeed());

    // The frontend rejects the pair, so the second flag is set on the serialized graph, as a
    // graph that bypasses the frontend would carry it.
    auto graphTuple = buildSdpaFwdGraph(bundle,
                                        DataType::FLOAT,
                                        /*causalMask=*/true,
                                        /*causalMaskBottomRight=*/false);
    const auto& graph = std::get<0>(graphTuple);
    auto [bin, err] = graph->to_binary();
    ASSERT_TRUE(err.is_good()) << err.get_message();

    const auto graphT = std::unique_ptr<GraphT>(GetGraph(bin.data())->UnPack());
    auto* attrs = graphT->nodes.front()->attributes.AsSdpaAttributes();
    ASSERT_NE(attrs, nullptr);
    attrs->causal_mask_bottom_right = true;
    flatbuffers::FlatBufferBuilder bothFlags;
    bothFlags.Finish(CreateGraph(bothFlags, graphT.get()));
    const GraphWrapper wrapper(bothFlags.GetBufferPointer(), bothFlags.GetSize());

    const SdpaFwdPlanBuilder planBuilder;
    EXPECT_THROW(planBuilder.buildNodePlan(wrapper, wrapper.getNode(0)), std::invalid_argument);
}

TEST(TestSdpaFwdPlanBuilder, IsApplicableFp8RequiresDescale)
{
    // FP8 inputs require q/k/v descales (mirrors AITER's TORCH_CHECK). The dispatcher
    // must reject fp8-without-descale and accept fp8-with-descale.
    const std::vector<int64_t> dims = {1, 2, 4, 8};

    const SdpaFwdPlanBuilder fp8Builder;

    {
        const auto graph = buildDescaleSdpaFwdGraph(dims,
                                                    dims,
                                                    dims,
                                                    hipdnn_frontend::DataType::FP8_E4M3,
                                                    hipdnn_frontend::DataType::BFLOAT16,
                                                    /*withDescale=*/false);
        auto [bin, err] = graph->to_binary();
        ASSERT_TRUE(err.is_good()) << err.get_message();
        const GraphWrapper wrapper(bin.data(), bin.size());
        EXPECT_FALSE(fp8Builder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()))
            << "FP8 inputs without descales must be rejected";
    }

    {
        const auto graph = buildDescaleSdpaFwdGraph(dims,
                                                    dims,
                                                    dims,
                                                    hipdnn_frontend::DataType::FP8_E4M3,
                                                    hipdnn_frontend::DataType::BFLOAT16,
                                                    /*withDescale=*/true);
        auto [bin, err] = graph->to_binary();
        ASSERT_TRUE(err.is_good()) << err.get_message();
        const GraphWrapper wrapper(bin.data(), bin.size());
        EXPECT_TRUE(fp8Builder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()))
            << "FP8 inputs with q/k/v descales must be accepted";
    }
}

TEST(TestSdpaFwdPlanBuilder, IsApplicableRejectsDescaleForNonFp8)
{
    // Non-FP8 inputs must not carry descales; the dispatcher rejects such graphs.
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    const auto graph = buildDescaleSdpaFwdGraph(dims,
                                                dims,
                                                dims,
                                                hipdnn_frontend::DataType::FLOAT,
                                                hipdnn_frontend::DataType::FLOAT,
                                                /*withDescale=*/true);
    auto [bin, err] = graph->to_binary();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    const GraphWrapper wrapper(bin.data(), bin.size());
    const SdpaFwdPlanBuilder floatBuilder;
    EXPECT_FALSE(floatBuilder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()))
        << "Non-FP8 inputs carrying descales must be rejected";
}

// The plan reads descales as float, so another dtype is declined rather than misread.
TEST(TestSdpaFwdPlanBuilder, IsApplicableRejectsNonFloatDescale)
{
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    const auto graph = buildDescaleSdpaFwdGraph(dims,
                                                dims,
                                                dims,
                                                hipdnn_frontend::DataType::FP8_E4M3,
                                                hipdnn_frontend::DataType::BFLOAT16,
                                                /*withDescale=*/true,
                                                /*withDescaleS=*/false,
                                                hipdnn_frontend::DataType::HALF);
    auto [bin, err] = graph->to_binary();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    const GraphWrapper wrapper(bin.data(), bin.size());
    const SdpaFwdPlanBuilder fp8Builder;
    EXPECT_FALSE(fp8Builder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()));
}

TEST(TestSdpaFwdPlanBuilder, IsApplicableRejectsFp8WithSoftmaxDescale)
{
    // cuDNN sdpa_fp8 pairs descale_s with scale_s, so an fp8 graph that carries descale_s
    // without scale_s must be declined even though q/k/v descales are present.
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    const auto graph = buildDescaleSdpaFwdGraph(dims,
                                                dims,
                                                dims,
                                                hipdnn_frontend::DataType::FP8_E4M3,
                                                hipdnn_frontend::DataType::BFLOAT16,
                                                /*withDescale=*/true,
                                                /*withDescaleS=*/true);
    auto [bin, err] = graph->to_binary();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    const GraphWrapper wrapper(bin.data(), bin.size());
    const SdpaFwdPlanBuilder fp8Builder;
    EXPECT_FALSE(fp8Builder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()))
        << "fp8 graphs carrying descale_s (softmax quant) must be rejected";
}

// The cuDNN sdpa_fp8 scales and amax outputs: one-element FLOAT tensors, scale_s and descale_s
// together, fp8 inputs only, no dropout (the GPU plan test asserts the same rules). Each case
// changes one field of an accepted graph.
TEST(TestSdpaFwdPlanBuilder, Fp8ScalingApplicabilityGatesEveryField)
{
    namespace graphs = hipdnn_test_sdk::utilities::sdpa_graph_test;
    const SdpaFwdPlanBuilder builder;
    const auto applicable = [&builder](const graphs::SdpaGraphSpec& spec) {
        const auto graphBuilder = graphs::makeSdpaGraph(spec);
        const GraphWrapper wrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        return builder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap());
    };

    graphs::SdpaGraphSpec spec;
    EXPECT_TRUE(applicable(spec));
    spec.withFullScaling();
    EXPECT_TRUE(applicable(spec));
    spec.oType = DataType::FP8_E4M3;
    EXPECT_TRUE(applicable(spec)) << "fp8 output";
    spec.fp8Type = DataType::FP8_E4M3_FNUZ;
    spec.oType = DataType::FP8_E4M3_FNUZ;
    EXPECT_TRUE(applicable(spec)) << "FNUZ output";

    spec = {};
    spec.withFullScaling().scaleS = false;
    EXPECT_FALSE(applicable(spec)) << "descale_s without scale_s";
    spec = {};
    spec.withFullScaling().descaleS = false;
    EXPECT_FALSE(applicable(spec)) << "scale_s without descale_s";
    for(auto graphs::SdpaGraphSpec::*const field : {&graphs::SdpaGraphSpec::scaleO,
                                                    &graphs::SdpaGraphSpec::amaxS,
                                                    &graphs::SdpaGraphSpec::amaxO})
    {
        spec = {};
        spec.*field = true;
        EXPECT_TRUE(applicable(spec)) << "each of scale_o / amax_s / amax_o alone";
    }
    spec = {};
    spec.withFullScaling().scalingType = DataType::HALF;
    EXPECT_FALSE(applicable(spec)) << "scales are read as float";
    spec = {};
    spec.withFullScaling().scalingDims = {1, 2, 1, 1};
    EXPECT_FALSE(applicable(spec)) << "scales are single elements";
    spec = {};
    spec.withFullScaling().dropout = true;
    EXPECT_FALSE(applicable(spec)) << "dropout does not combine with fp8 scaling";
    spec = {};
    spec.fp8Type = DataType::BFLOAT16;
    spec.descales = 0;
    EXPECT_TRUE(applicable(spec));
    spec.scaleO = true;
    EXPECT_FALSE(applicable(spec)) << "scale_o on bf16 inputs";
}

// cuDNN's block mask (SEM-025): UINT8 with cuDNN's tile shape [B, H_q, ceil(Sq / 128),
// ceil(ceil(Skv / 128) / 8)]. Each case changes one field of an accepted graph (the GPU plan test
// asserts the same rules).
TEST(TestSdpaFwdPlanBuilder, BlockMaskApplicabilityGatesEveryField)
{
    namespace graphs = hipdnn_test_sdk::utilities::sdpa_graph_test;
    const SdpaFwdPlanBuilder builder;
    const auto applicable = [&builder](const graphs::SdpaGraphSpec& spec) {
        const auto graphBuilder = graphs::makeSdpaGraph(spec);
        const GraphWrapper wrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        return builder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap());
    };
    graphs::SdpaGraphSpec spec;
    spec.fp8Type = DataType::BFLOAT16;
    spec.descales = 0;
    spec.blockMaskType = DataType::UINT8;
    EXPECT_TRUE(applicable(spec));
    spec.blockMaskType = DataType::INT8;
    EXPECT_FALSE(applicable(spec)) << "UINT8 only";
    spec.blockMaskType = DataType::UINT8;
    for(const auto& dims : std::vector<std::vector<int64_t>>{
            {2, 2, 1, 1}, {1, 1, 1, 1}, {1, 2, 2, 1}, {1, 2, 1, 2}, {1, 2, 1}})
    {
        spec.blockMaskDims = dims;
        EXPECT_FALSE(applicable(spec)) << "dims must be [B, H_q, ceil(Sq/128), ceil(tiles/8)]";
    }
}

TEST(TestSdpaFwdPlan, ExecuteFp8WithDescale)
{
    // Drives the full FP8 path through SdpaFwdPlanBuilder -> SdpaFwdPlan::execute:
    // descale UIDs are read in buildNodePlan and the descale tensors are passed to
    // CpuFpReferenceSdpa. Validates against an independent dequantized-float reference.
    using hipdnn_data_sdk::types::bfloat16;
    using hipdnn_data_sdk::types::fp8_e4m3;

    const int64_t batch = 1;
    const int64_t numHeads = 2;
    const int64_t seqLen = 4;
    const int64_t headDim = 8;
    const std::vector<int64_t> dims = {batch, numHeads, seqLen, headDim};

    Tensor<fp8_e4m3> qTensor(dims);
    Tensor<fp8_e4m3> kTensor(dims);
    Tensor<fp8_e4m3> vTensor(dims);
    Tensor<bfloat16> oTensor(dims);

    // Deterministic, exactly-representable fp8 values (small multiples of 1/4).
    const auto fillPattern = [&](Tensor<fp8_e4m3>& t, int64_t phase) {
        int64_t flat = 0;
        for(int64_t b = 0; b < batch; ++b)
        {
            for(int64_t h = 0; h < numHeads; ++h)
            {
                for(int64_t s = 0; s < seqLen; ++s)
                {
                    for(int64_t d = 0; d < headDim; ++d)
                    {
                        const float value = static_cast<float>(((flat + phase) % 5) - 2) * 0.25f;
                        t.setHostValue(fp8_e4m3(value), b, h, s, d);
                        ++flat;
                    }
                }
            }
        }
    };
    fillPattern(qTensor, 0);
    fillPattern(kTensor, 1);
    fillPattern(vTensor, 2);

    Tensor<float> descaleQ({1, 1, 1, 1});
    Tensor<float> descaleK({1, 1, 1, 1});
    Tensor<float> descaleV({1, 1, 1, 1});
    descaleQ.fillWithValue(2.0f);
    descaleK.fillWithValue(0.5f);
    descaleV.fillWithValue(1.5f);

    const auto graph = buildDescaleSdpaFwdGraph(dims,
                                                dims,
                                                dims,
                                                hipdnn_frontend::DataType::FP8_E4M3,
                                                hipdnn_frontend::DataType::BFLOAT16,
                                                /*withDescale=*/true);
    auto [bin, err] = graph->to_binary();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    const GraphWrapper wrapper(bin.data(), bin.size());

    const SdpaFwdPlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()));
    const auto plan = planBuilder.buildNodePlan(wrapper, wrapper.getNode(0));

    const auto* nodeAttributes = wrapper.getNode(0).attributes_as_SdpaAttributes();
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[nodeAttributes->q_tensor_uid()] = qTensor.memory().hostData();
    variantPack[nodeAttributes->k_tensor_uid()] = kTensor.memory().hostData();
    variantPack[nodeAttributes->v_tensor_uid()] = vTensor.memory().hostData();
    variantPack[nodeAttributes->o_tensor_uid()] = oTensor.memory().hostData();
    variantPack[nodeAttributes->descale_q_tensor_uid().value()] = descaleQ.memory().hostData();
    variantPack[nodeAttributes->descale_k_tensor_uid().value()] = descaleK.memory().hostData();
    variantPack[nodeAttributes->descale_v_tensor_uid().value()] = descaleV.memory().hostData();
    plan->execute(variantPack);

    // Independent reference: dequantize inputs to float (decode(fp8) * descale) and run
    // the plain (descale-free) reference.
    Tensor<float> qF(dims);
    Tensor<float> kF(dims);
    Tensor<float> vF(dims);
    Tensor<bfloat16> oExpected(dims);
    for(int64_t b = 0; b < batch; ++b)
    {
        for(int64_t h = 0; h < numHeads; ++h)
        {
            for(int64_t s = 0; s < seqLen; ++s)
            {
                for(int64_t d = 0; d < headDim; ++d)
                {
                    qF.setHostValue(
                        static_cast<float>(qTensor.getHostValue(b, h, s, d)) * 2.0f, b, h, s, d);
                    kF.setHostValue(
                        static_cast<float>(kTensor.getHostValue(b, h, s, d)) * 0.5f, b, h, s, d);
                    vF.setHostValue(
                        static_cast<float>(vTensor.getHostValue(b, h, s, d)) * 1.5f, b, h, s, d);
                }
            }
        }
    }
    CpuFpReferenceSdpa::forward<float, float, float, bfloat16, float>(qF, kF, vF, oExpected);

    const float tolerance = 1e-2f;
    const CpuFpReferenceValidation<bfloat16> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(oExpected, oTensor))
        << "FP8 plan output does not match the dequantized-input reference";
}

namespace
{

template <class MaskT>
std::vector<uint8_t> serializeSdpaFwdGraph(SdpaFwdTensorBundle<float, MaskT>& bundle,
                                           std::unordered_map<int64_t, void*>* variantPack
                                           = nullptr)
{
    auto graphTuple = buildSdpaFwdGraph(bundle, DataType::FLOAT);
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
void executeSdpaFwd(SdpaFwdTensorBundle<float, MaskT>& bundle)
{
    std::unordered_map<int64_t, void*> variantPack;
    auto serializedGraph = serializeSdpaFwdGraph(bundle, &variantPack);
    CpuReferenceGraphExecutor executor;
    executor.execute(serializedGraph.data(), serializedGraph.size(), variantPack);
}

} // namespace

template <class MaskT>
class SdpaFwdPlanMaskDtype : public Test
{
};

using SupportedMaskTypes
    = Types<float, hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::bfloat16>;
TYPED_TEST_SUITE(SdpaFwdPlanMaskDtype, SupportedMaskTypes, );

// A half/bfloat16 mask must give exactly the result of the same graph with a float mask holding
// the same values. Reading the mask buffer as float instead gives a different result.
TYPED_TEST(SdpaFwdPlanMaskDtype, OutputMatchesFloatMask)
{
    const unsigned int seed = getGlobalTestSeed();

    SdpaFwdTensorBundle<float, float> floatMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS, seed);
    emplaceNonUniformMask(floatMaskBundle);
    ASSERT_NO_FATAL_FAILURE(executeSdpaFwd(floatMaskBundle));

    SdpaFwdTensorBundle<float, TypeParam> typedMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS, seed);
    emplaceNonUniformMask(typedMaskBundle);
    ASSERT_NO_FATAL_FAILURE(executeSdpaFwd(typedMaskBundle));

    const CpuFpReferenceValidation<float> exact(EXACT_TOLERANCE, EXACT_TOLERANCE);
    EXPECT_TRUE(exact.allClose(floatMaskBundle.oTensor, typedMaskBundle.oTensor));

    // The mask must actually influence the result, otherwise the comparison above is vacuous.
    SdpaFwdTensorBundle<float, float> noMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS, seed);
    ASSERT_NO_FATAL_FAILURE(executeSdpaFwd(noMaskBundle));
    EXPECT_FALSE(exact.allClose(noMaskBundle.oTensor, typedMaskBundle.oTensor));
}

TYPED_TEST(SdpaFwdPlanMaskDtype, ExecutorAcceptsGraph)
{
    SdpaFwdTensorBundle<float, TypeParam> bundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    emplaceNonUniformMask(bundle);
    auto serializedGraph = serializeSdpaFwdGraph(bundle);

    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(serializedGraph.data(), serializedGraph.size()));
}

TEST(TestSdpaFwdPlanMask, ExecutorAcceptsGraphWithoutMask)
{
    SdpaFwdTensorBundle<float> bundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    auto serializedGraph = serializeSdpaFwdGraph(bundle);

    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(serializedGraph.data(), serializedGraph.size()));
}

TEST(TestSdpaFwdPlanMask, UnsupportedMaskDtypeHasNoPlan)
{
    SdpaFwdTensorBundle<float, int32_t> bundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    bundle.maskTensor.emplace(std::vector<int64_t>{1, 2, 4, 6});
    std::unordered_map<int64_t, void*> variantPack;
    auto serializedGraph = serializeSdpaFwdGraph(bundle, &variantPack);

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

TEST(TestSdpaFwdPlanMask, MaskTensorWithUnsetDtypeIsNotApplicable)
{
    const auto graphBuilder = makeRawSdpaFwdGraph(SdpaAttributesT{}, DataType::UNSET);

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
    EXPECT_THROW(executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), {}),
                 CpuReferenceNotApplicableError);
}

TEST(TestSdpaFwdPlanMask, DanglingMaskUidIsNotApplicable)
{
    SdpaAttributesT attrs;
    attrs.attn_mask_tensor_uid = 99;
    const auto graphBuilder = makeRawSdpaFwdGraph(attrs);

    CpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
    EXPECT_THROW(executor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), {}),
                 CpuReferenceNotApplicableError);
}

// The builder takes the mask dtype from the graph: FLOAT and HALF masks and no mask are all
// applicable, while an INT32 mask is declined by the shared rule.
TEST(TestSdpaFwdPlanMask, BuilderAcceptsEverySupportedMaskDtype)
{
    using hipdnn_data_sdk::types::half;

    SdpaFwdTensorBundle<float, half> halfMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    emplaceNonUniformMask(halfMaskBundle);
    auto halfMaskGraph = serializeSdpaFwdGraph(halfMaskBundle);
    const GraphWrapper halfMaskWrapper(halfMaskGraph.data(), halfMaskGraph.size());

    SdpaFwdTensorBundle<float, float> floatMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    emplaceNonUniformMask(floatMaskBundle);
    auto floatMaskGraph = serializeSdpaFwdGraph(floatMaskBundle);
    const GraphWrapper floatMaskWrapper(floatMaskGraph.data(), floatMaskGraph.size());

    SdpaFwdTensorBundle<float, float> noMaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    auto noMaskGraph = serializeSdpaFwdGraph(noMaskBundle);
    const GraphWrapper noMaskWrapper(noMaskGraph.data(), noMaskGraph.size());

    SdpaFwdTensorBundle<float, int32_t> int32MaskBundle(MASK_QDIMS, MASK_KDIMS, MASK_VDIMS);
    int32MaskBundle.maskTensor.emplace(std::vector<int64_t>{1, 2, 4, 6});
    auto int32MaskGraph = serializeSdpaFwdGraph(int32MaskBundle);
    const GraphWrapper int32MaskWrapper(int32MaskGraph.data(), int32MaskGraph.size());

    const SdpaFwdPlanBuilder builder;
    EXPECT_TRUE(builder.isApplicable(halfMaskWrapper.getNode(0), halfMaskWrapper.getTensorMap()));
    EXPECT_TRUE(builder.isApplicable(floatMaskWrapper.getNode(0), floatMaskWrapper.getTensorMap()));
    EXPECT_TRUE(builder.isApplicable(noMaskWrapper.getNode(0), noMaskWrapper.getTensorMap()));
    EXPECT_FALSE(
        builder.isApplicable(int32MaskWrapper.getNode(0), int32MaskWrapper.getTensorMap()));
}

// The runtime scale may be an ordinary FLOAT tensor (its host buffer is in the variant pack), as
// on the GPU. It must give the same output as the same scale baked as attn_scale_value.
TEST(TestSdpaFwdPlanScale, OrdinaryScaleTensorMatchesBakedScale)
{
    SdpaAttributesT tensorScaleAttrs;
    tensorScaleAttrs.scale_tensor_uid = 20;
    const auto tensorScaleGraph
        = makeRawSdpaFwdGraph(tensorScaleAttrs,
                              std::nullopt,
                              std::nullopt,
                              std::nullopt,
                              {RawExtraTensor{20, "Scale", DataType::FLOAT, {1, 1, 1, 1}}});
    SdpaAttributesT bakedScaleAttrs;
    bakedScaleAttrs.attn_scale_value = 0.5F;
    const auto bakedScaleGraph = makeRawSdpaFwdGraph(bakedScaleAttrs);

    CpuReferenceGraphExecutor executor;
    ASSERT_TRUE(
        executor.isApplicable(tensorScaleGraph.GetBufferPointer(), tensorScaleGraph.GetSize()));

    const std::vector<int64_t> dims = {1, 2, 4, 8};
    Tensor<float> q(dims);
    Tensor<float> k(dims);
    Tensor<float> v(dims);
    Tensor<float> oTensorScale(dims);
    Tensor<float> oBakedScale(dims);
    q.fillWithRandomValues(-1.0F, 1.0F, 101);
    k.fillWithRandomValues(-1.0F, 1.0F, 102);
    v.fillWithRandomValues(-1.0F, 1.0F, 103);
    Tensor<float> scale({1, 1, 1, 1});
    scale.fillWithValue(0.5F);

    ASSERT_NO_THROW(executor.execute(tensorScaleGraph.GetBufferPointer(),
                                     tensorScaleGraph.GetSize(),
                                     {{1, q.memory().hostData()},
                                      {2, k.memory().hostData()},
                                      {3, v.memory().hostData()},
                                      {4, oTensorScale.memory().hostData()},
                                      {20, scale.memory().hostData()}}));
    ASSERT_NO_THROW(executor.execute(bakedScaleGraph.GetBufferPointer(),
                                     bakedScaleGraph.GetSize(),
                                     {{1, q.memory().hostData()},
                                      {2, k.memory().hostData()},
                                      {3, v.memory().hostData()},
                                      {4, oBakedScale.memory().hostData()}}));

    // Same arithmetic on the same inputs.
    const CpuFpReferenceValidation<float> validation(0.0F, 0.0F);
    EXPECT_TRUE(validation.allClose(oBakedScale, oTensorScale));
}

// A scale tensor is read as one float: more than one element, or a non-FLOAT tensor, is declined
// rather than accepted and then thrown on at execute time.
TEST(TestSdpaFwdPlanScale, ScaleTensorMustBeOneFloatElement)
{
    CpuReferenceGraphExecutor executor;
    for(const auto& [dataType, dims] :
        {std::pair{DataType::HALF, std::vector<int64_t>{1, 1, 1, 1}},
         std::pair{DataType::FLOAT, std::vector<int64_t>{1, 1, 1, 2}}})
    {
        SdpaAttributesT attrs;
        attrs.scale_tensor_uid = 20;
        const auto graph = makeRawSdpaFwdGraph(attrs,
                                               std::nullopt,
                                               std::nullopt,
                                               std::nullopt,
                                               {RawExtraTensor{20, "Scale", dataType, dims}});
        EXPECT_FALSE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()))
            << "scale " << EnumNameDataType(dataType) << " with " << dims.back() << " elements";
    }
}

// A non-finite baked attn_scale_value turns every output into NaN, so it is declined.
TEST(TestSdpaFwdPlanScale, NonFiniteBakedScaleIsDeclined)
{
    CpuReferenceGraphExecutor executor;
    for(const float value : {0.5F,
                             std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()})
    {
        SdpaAttributesT attrs;
        attrs.attn_scale_value = value;
        const auto graph = makeRawSdpaFwdGraph(attrs);
        EXPECT_EQ(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()),
                  std::isfinite(value))
            << "attn_scale_value " << value;
    }
}

// A pass-by-value or baked descale is a scalar, not a buffer: the plan stages it rather than
// reading the variant-pack slot as tensor memory (a baked operand has no slot at all). Each must
// give the output of the same descale held in a tensor.
TEST(TestSdpaFwdPlanDescale, ScalarDescalesMatchTensorDescales)
{
    using namespace hipdnn_test_sdk::utilities::sdpa_graph_test;
    using hipdnn_data_sdk::types::bfloat16;
    using hipdnn_data_sdk::types::fp8_e4m3;
    const std::vector<int64_t> dims = {1, 2, 4, 8};
    Tensor<fp8_e4m3> q(dims);
    Tensor<fp8_e4m3> k(dims);
    Tensor<fp8_e4m3> v(dims);
    q.fillWithRandomValues(fp8_e4m3(-1.0F), fp8_e4m3(1.0F), 111);
    k.fillWithRandomValues(fp8_e4m3(-1.0F), fp8_e4m3(1.0F), 112);
    v.fillWithRandomValues(fp8_e4m3(-1.0F), fp8_e4m3(1.0F), 113);
    Tensor<float> descale({1});
    descale.fillWithValue(0.5F);

    CpuReferenceGraphExecutor executor;
    const auto run = [&](OperandStorage storage, Tensor<bfloat16>& o) {
        SdpaGraphSpec spec;
        spec.descaleStorage = storage;
        spec.bakedDescale = 0.5F;
        const auto graph = makeSdpaGraph(spec);
        ASSERT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
        std::unordered_map<int64_t, void*> pack = {{Q, q.memory().hostData()},
                                                   {K, k.memory().hostData()},
                                                   {V, v.memory().hostData()},
                                                   {O, o.memory().hostData()}};
        if(storage != OperandStorage::BAKED)
        {
            for(const int64_t uid : {DESCALE_Q, DESCALE_K, DESCALE_V})
            {
                pack[uid] = descale.memory().hostData();
            }
        }
        ASSERT_NO_THROW(executor.execute(graph.GetBufferPointer(), graph.GetSize(), pack));
    };
    Tensor<bfloat16> oTensor(dims);
    Tensor<bfloat16> oPassByValue(dims);
    Tensor<bfloat16> oBaked(dims);
    run(OperandStorage::TENSOR, oTensor);
    run(OperandStorage::RUNTIME_PASS_BY_VALUE, oPassByValue);
    run(OperandStorage::BAKED, oBaked);

    const CpuFpReferenceValidation<bfloat16> validation(0.0F, 0.0F);
    EXPECT_TRUE(validation.allClose(oTensor, oPassByValue));
    EXPECT_TRUE(validation.allClose(oTensor, oBaked));
}

// A pass-by-value descale is staged as one value, so more than one element is declined; the same
// shape held in a tensor (a per-KV-head descale) is accepted.
TEST(TestSdpaFwdPlanDescale, MultiElementPassByValueDescaleIsDeclined)
{
    using namespace hipdnn_test_sdk::utilities::sdpa_graph_test;
    CpuReferenceGraphExecutor executor;
    SdpaGraphSpec spec;
    spec.descaleKDims = {1, 2, 1, 1};
    const auto tensorGraph = makeSdpaGraph(spec);
    EXPECT_TRUE(executor.isApplicable(tensorGraph.GetBufferPointer(), tensorGraph.GetSize()));
    spec.descaleStorage = OperandStorage::RUNTIME_PASS_BY_VALUE;
    const auto passByValueGraph = makeSdpaGraph(spec);
    EXPECT_FALSE(
        executor.isApplicable(passByValueGraph.GetBufferPointer(), passByValueGraph.GetSize()));
}
