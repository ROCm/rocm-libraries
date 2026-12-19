// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesBatchNorm.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesLayerNorm.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesRMSNorm.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "ScalarTestUtils.hpp"
#include "harness/TestSettings.hpp"
#include "harness/ValidationSite.hpp"
#include "harness/bundle/OutputComparison.hpp"
#include "harness/input-init/FillRecipe.hpp"
#include "harness/tolerance/BatchnormDynamicTolerance.hpp"
#include "harness/tolerance/DynamicToleranceCommon.hpp"
#include "harness/tolerance/DynamicToleranceDispatcher.hpp"
#include "harness/tolerance/LayernormDynamicTolerance.hpp"
#include "harness/tolerance/RMSNormDynamicTolerance.hpp"

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

using namespace hipdnn_flatbuffers_sdk::data_objects;
namespace fb = hipdnn_flatbuffers_sdk::flatbuffer_utilities;
namespace tol = hipdnn_integration_tests::tolerance;
namespace bundle = hipdnn_integration_tests::bundle;
namespace bn_sdk = hipdnn_test_sdk::utilities::batchnorm;
namespace ln_sdk = hipdnn_test_sdk::utilities::layernorm;
namespace rms_sdk = hipdnn_test_sdk::utilities::rmsnorm;
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_integration_tests::FillRecipe;
using hipdnn_integration_tests::TestSettings;
using hipdnn_integration_tests::ValidationSite;
using hipdnn_integration_tests::test_utils::createScalarTensorAttributes;
using hipdnn_test_sdk::utilities::claimScratchDirectory;

namespace
{

TestSettings writeTempSettings(const std::string& folder, const std::string& tomlBody)
{
    const auto dir = claimScratchDirectory(folder);
    const auto path = dir.path() / "settings.toml";
    {
        std::ofstream ofs(path);
        ofs << "[meta]\nversion = 1\n\n" << tomlBody;
    }
    return TestSettings(path);
}

tol::InputMoments freeUnitMoments()
{
    return tol::recipeMoments(FillRecipe::free(-1.0f, 1.0f));
}

flatbuffers::DetachedBuffer buildBnInfGraph(bool withVariance,
                                            bool fusedRelu,
                                            DataType ioType,
                                            DataType intermediateType,
                                            DataType computeType = DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> ioDims = {2, 4, 8, 8};
    const std::vector<int64_t> chDims = {1, 4, 1, 1};
    const std::vector<int64_t> ones = {1, 1, 1, 1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "mean", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(
            b, 2, withVariance ? "variance" : "inv_var", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 3, "scale", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 4, "bias", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(
            b, 5, "y", fusedRelu ? intermediateType : ioType, &ones, &ioDims, fusedRelu),
    };

    std::vector<flatbuffers::Offset<Node>> nodes;
    if(withVariance)
    {
        tensors.push_back(createScalarTensorAttributes(b, 6, 1e-5, DataType::FLOAT, "epsilon"));
        const auto bn = CreateBatchnormInferenceAttributesVarianceExt(b, 0, 1, 2, 3, 4, 5, 6);
        nodes.push_back(CreateNodeDirect(b,
                                         "bn_inf_var",
                                         computeType,
                                         NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                                         bn.Union()));
    }
    else
    {
        const auto bn = CreateBatchnormInferenceAttributes(b, 0, 1, 2, 3, 4, 5);
        nodes.push_back(CreateNodeDirect(
            b, "bn_inf", computeType, NodeAttributes::BatchnormInferenceAttributes, bn.Union()));
    }

    if(fusedRelu)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 7, "y_out", ioType, &ones, &ioDims, false));
        const auto relu = CreatePointwiseAttributes(b,
                                                    PointwiseMode::RELU_FWD,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    5,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    7);
        nodes.push_back(CreateNodeDirect(
            b, "relu", DataType::FLOAT, NodeAttributes::PointwiseAttributes, relu.Union()));
    }

    const auto graph = CreateGraphDirect(
        b, "bn_inf_graph", computeType, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer buildBnTrainGraph(const std::vector<int64_t>& ioDims,
                                              DataType ioType,
                                              bool fusedRelu,
                                              bool withAuxOutputs,
                                              bool withPeerStats = false,
                                              DataType computeType = DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> chDims = {1, ioDims[1], 1, 1};
    const std::vector<int64_t> ones = {1, 1, 1, 1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "scale", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 2, "bias", DataType::FLOAT, &ones, &chDims, false),
        createScalarTensorAttributes(b, 3, 1e-5, DataType::FLOAT, "epsilon"),
        CreateTensorAttributesDirect(
            b, 4, "y", fusedRelu ? DataType::HALF : ioType, &ones, &ioDims, fusedRelu),
    };

    flatbuffers::Optional<int64_t> meanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVarUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> prevMeanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> prevVarUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> momentumUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> nextMeanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> nextVarUid = flatbuffers::nullopt;

    if(withAuxOutputs)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 5, "mean", DataType::FLOAT, &ones, &chDims, false));
        tensors.push_back(
            CreateTensorAttributesDirect(b, 6, "inv_var", DataType::FLOAT, &ones, &chDims, false));
        tensors.push_back(CreateTensorAttributesDirect(
            b, 7, "prev_mean", DataType::FLOAT, &ones, &chDims, false));
        tensors.push_back(
            CreateTensorAttributesDirect(b, 8, "prev_var", DataType::FLOAT, &ones, &chDims, false));
        tensors.push_back(createScalarTensorAttributes(b, 9, 0.1, DataType::FLOAT, "momentum"));
        tensors.push_back(CreateTensorAttributesDirect(
            b, 10, "next_mean", DataType::FLOAT, &ones, &chDims, false));
        tensors.push_back(CreateTensorAttributesDirect(
            b, 11, "next_var", DataType::FLOAT, &ones, &chDims, false));
        meanUid = 5;
        invVarUid = 6;
        prevMeanUid = 7;
        prevVarUid = 8;
        momentumUid = 9;
        nextMeanUid = 10;
        nextVarUid = 11;
    }

    flatbuffers::Offset<flatbuffers::Vector<int64_t>> peerStats = 0;
    if(withPeerStats)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 12, "peer", DataType::FLOAT, &ones, &chDims, false));
        const std::vector<int64_t> peerIds = {12};
        peerStats = b.CreateVector(peerIds);
    }

    std::vector<flatbuffers::Offset<Node>> nodes;
    const auto bn = CreateBatchnormAttributes(b,
                                              0,
                                              1,
                                              2,
                                              3,
                                              peerStats,
                                              prevMeanUid,
                                              prevVarUid,
                                              momentumUid,
                                              4,
                                              meanUid,
                                              invVarUid,
                                              nextMeanUid,
                                              nextVarUid);
    nodes.push_back(CreateNodeDirect(
        b, "bn_train", computeType, NodeAttributes::BatchnormAttributes, bn.Union()));

    if(fusedRelu)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 13, "y_out", ioType, &ones, &ioDims, false));
        const auto relu = CreatePointwiseAttributes(b,
                                                    PointwiseMode::RELU_FWD,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    4,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    13);
        nodes.push_back(CreateNodeDirect(
            b, "relu", DataType::FLOAT, NodeAttributes::PointwiseAttributes, relu.Union()));
    }

    const auto graph = CreateGraphDirect(
        b, "bn_train_graph", computeType, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer buildBnBwdGraph(const std::vector<int64_t>& ioDims,
                                            DataType ioType,
                                            bool withSavedStats,
                                            DataType computeType = DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> chDims = {1, ioDims[1], 1, 1};
    const std::vector<int64_t> ones = {1, 1, 1, 1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "dy", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 2, "scale", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 3, "dx", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 4, "dscale", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 5, "dbias", DataType::FLOAT, &ones, &chDims, false),
    };

    flatbuffers::Optional<int64_t> meanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVarUid = flatbuffers::nullopt;
    if(withSavedStats)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 6, "mean", DataType::FLOAT, &ones, &chDims, false));
        tensors.push_back(
            CreateTensorAttributesDirect(b, 7, "inv_var", DataType::FLOAT, &ones, &chDims, false));
        meanUid = 6;
        invVarUid = 7;
    }

    const auto bn = CreateBatchnormBackwardAttributes(b, 0, 1, meanUid, invVarUid, 2, 0, 3, 4, 5);
    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(
            b, "bn_bwd", computeType, NodeAttributes::BatchnormBackwardAttributes, bn.Union()),
    };
    const auto graph = CreateGraphDirect(
        b, "bn_bwd_graph", computeType, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer buildBnInfReluBwdGraph(DataType ioType,
                                                   DataType dyVirtType,
                                                   DataType pwComputeType,
                                                   flatbuffers::Optional<float> leakySlope,
                                                   bool reverseNodeOrder = false)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> ioDims = {2, 4, 8, 8};
    const std::vector<int64_t> chDims = {1, 4, 1, 1};
    const std::vector<int64_t> ones = {1, 1, 1, 1};

    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "mean", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 2, "inv_var", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 3, "scale", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 4, "bias", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 5, "y_inf", DataType::FLOAT, &ones, &ioDims, true),
        CreateTensorAttributesDirect(b, 6, "dy_in", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 7, "dy_virt", dyVirtType, &ones, &ioDims, true),
        CreateTensorAttributesDirect(b, 8, "dx", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 9, "dscale", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 10, "dbias", DataType::FLOAT, &ones, &chDims, false),
    };

    const auto bnInf = CreateBatchnormInferenceAttributes(b, 0, 1, 2, 3, 4, 5);
    const auto reluBwd = CreatePointwiseAttributes(b,
                                                   PointwiseMode::RELU_BWD,
                                                   flatbuffers::nullopt,
                                                   flatbuffers::nullopt,
                                                   leakySlope,
                                                   flatbuffers::nullopt,
                                                   6,
                                                   5,
                                                   flatbuffers::nullopt,
                                                   7);
    const auto bnBwd = CreateBatchnormBackwardAttributes(b, 7, 0, 1, 2, 3, 0, 8, 9, 10);

    const auto nInf = CreateNodeDirect(
        b, "bn_inf", DataType::FLOAT, NodeAttributes::BatchnormInferenceAttributes, bnInf.Union());
    const auto nPw = CreateNodeDirect(
        b, "relu_bwd", pwComputeType, NodeAttributes::PointwiseAttributes, reluBwd.Union());
    const auto nBwd = CreateNodeDirect(
        b, "bn_bwd", DataType::FLOAT, NodeAttributes::BatchnormBackwardAttributes, bnBwd.Union());

    std::vector<flatbuffers::Offset<Node>> nodes;
    if(reverseNodeOrder)
    {
        nodes = {nBwd, nPw, nInf};
    }
    else
    {
        nodes = {nInf, nPw, nBwd};
    }

    const auto graph = CreateGraphDirect(
        b, "bn_inf_relu_bwd", DataType::FLOAT, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer buildLnFwdGraph(const std::vector<int64_t>& ioDims,
                                            int64_t normalizedDimCount,
                                            DataType ioType,
                                            bool withAuxOutputs,
                                            bool fusedRelu)
{
    flatbuffers::FlatBufferBuilder b;
    const size_t rank = ioDims.size();
    const size_t outerRank = rank - static_cast<size_t>(normalizedDimCount);
    std::vector<int64_t> scaleDims(rank, 1);
    for(size_t i = outerRank; i < rank; ++i)
    {
        scaleDims[i] = ioDims[i];
    }
    std::vector<int64_t> statsDims(rank, 1);
    for(size_t i = 0; i < outerRank; ++i)
    {
        statsDims[i] = ioDims[i];
    }
    const std::vector<int64_t> ones(rank, 1);

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "scale", DataType::FLOAT, &ones, &scaleDims, false),
        CreateTensorAttributesDirect(b, 2, "bias", DataType::FLOAT, &ones, &scaleDims, false),
        createScalarTensorAttributes(b, 3, 1e-5, DataType::FLOAT, "epsilon"),
        CreateTensorAttributesDirect(
            b, 4, "y", fusedRelu ? DataType::HALF : ioType, &ones, &ioDims, fusedRelu),
    };

    flatbuffers::Optional<int64_t> meanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVarUid = flatbuffers::nullopt;
    if(withAuxOutputs)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 5, "mean", DataType::FLOAT, &ones, &statsDims, false));
        tensors.push_back(CreateTensorAttributesDirect(
            b, 6, "inv_var", DataType::FLOAT, &ones, &statsDims, false));
        meanUid = 5;
        invVarUid = 6;
    }

    std::vector<flatbuffers::Offset<Node>> nodes;
    const auto ln = CreateLayernormAttributes(
        b, 0, 1, 2, 3, 4, normalizedDimCount, meanUid, invVarUid, NormFwdPhase::TRAINING);
    nodes.push_back(CreateNodeDirect(
        b, "ln_fwd", DataType::FLOAT, NodeAttributes::LayernormAttributes, ln.Union()));

    if(fusedRelu)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 7, "y_out", ioType, &ones, &ioDims, false));
        const auto relu = CreatePointwiseAttributes(b,
                                                    PointwiseMode::RELU_FWD,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    4,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    7);
        nodes.push_back(CreateNodeDirect(
            b, "relu", DataType::FLOAT, NodeAttributes::PointwiseAttributes, relu.Union()));
    }

    const auto graph = CreateGraphDirect(
        b, "ln_fwd_graph", DataType::FLOAT, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer buildLnBwdGraph(const std::vector<int64_t>& ioDims,
                                            int64_t normalizedDimCount,
                                            DataType ioType,
                                            bool withSavedStats,
                                            bool withEpsilon = false)
{
    flatbuffers::FlatBufferBuilder b;
    const size_t rank = ioDims.size();
    const size_t outerRank = rank - static_cast<size_t>(normalizedDimCount);
    std::vector<int64_t> scaleDims(rank, 1);
    for(size_t i = outerRank; i < rank; ++i)
    {
        scaleDims[i] = ioDims[i];
    }
    std::vector<int64_t> statsDims(rank, 1);
    for(size_t i = 0; i < outerRank; ++i)
    {
        statsDims[i] = ioDims[i];
    }
    const std::vector<int64_t> ones(rank, 1);

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "dy", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 2, "scale", DataType::FLOAT, &ones, &scaleDims, false),
        CreateTensorAttributesDirect(b, 3, "dx", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 4, "dscale", DataType::FLOAT, &ones, &scaleDims, false),
        CreateTensorAttributesDirect(b, 5, "dbias", DataType::FLOAT, &ones, &scaleDims, false),
    };

    flatbuffers::Optional<int64_t> meanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVarUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> epsUid = flatbuffers::nullopt;
    if(withSavedStats)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 6, "mean", DataType::FLOAT, &ones, &statsDims, false));
        tensors.push_back(CreateTensorAttributesDirect(
            b, 7, "inv_var", DataType::FLOAT, &ones, &statsDims, false));
        meanUid = 6;
        invVarUid = 7;
    }
    if(withEpsilon)
    {
        tensors.push_back(createScalarTensorAttributes(b, 8, 1e-4, DataType::FLOAT, "epsilon"));
        epsUid = 8;
    }

    const auto lnBwd = CreateLayernormBackwardAttributes(
        b, 0, 1, 2, meanUid, invVarUid, epsUid, 3, 4, 5, normalizedDimCount);
    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(b,
                         "ln_bwd",
                         DataType::FLOAT,
                         NodeAttributes::LayernormBackwardAttributes,
                         lnBwd.Union()),
    };
    const auto graph = CreateGraphDirect(
        b, "ln_bwd_graph", DataType::FLOAT, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer buildRmsFwdGraph(const std::vector<int64_t>& ioDims,
                                             const std::vector<int64_t>& scaleDims,
                                             const std::optional<std::vector<int64_t>>& invRmsDims,
                                             DataType ioType,
                                             bool withBias,
                                             bool fusedRelu)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> ones(ioDims.size(), 1);

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "scale", DataType::FLOAT, &ones, &scaleDims, false),
        createScalarTensorAttributes(b, 2, 1e-5, DataType::FLOAT, "epsilon"),
        CreateTensorAttributesDirect(
            b, 3, "y", fusedRelu ? DataType::HALF : ioType, &ones, &ioDims, fusedRelu),
    };

    flatbuffers::Optional<int64_t> biasUid = flatbuffers::nullopt;
    if(withBias)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 4, "bias", DataType::FLOAT, &ones, &scaleDims, false));
        biasUid = 4;
    }

    flatbuffers::Optional<int64_t> invRmsUid = flatbuffers::nullopt;
    if(invRmsDims.has_value())
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, 5, "inv_rms", DataType::FLOAT, &ones, &(*invRmsDims), false));
        invRmsUid = 5;
    }

    std::vector<flatbuffers::Offset<Node>> nodes;
    const auto rms
        = CreateRMSNormAttributes(b, 0, 1, 2, 3, biasUid, invRmsUid, NormFwdPhase::TRAINING);
    nodes.push_back(CreateNodeDirect(
        b, "rms_fwd", DataType::FLOAT, NodeAttributes::RMSNormAttributes, rms.Union()));

    if(fusedRelu)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 6, "y_out", ioType, &ones, &ioDims, false));
        const auto relu = CreatePointwiseAttributes(b,
                                                    PointwiseMode::RELU_FWD,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    3,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    6);
        nodes.push_back(CreateNodeDirect(
            b, "relu", DataType::FLOAT, NodeAttributes::PointwiseAttributes, relu.Union()));
    }

    const auto graph = CreateGraphDirect(
        b, "rms_fwd_graph", DataType::FLOAT, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer
    buildRmsBwdGraph(const std::vector<int64_t>& ioDims,
                     const std::vector<int64_t>& scaleDims,
                     const std::vector<int64_t>& invRmsDims,
                     DataType ioType,
                     bool withDbias,
                     std::optional<PointwiseMode> prologueMode = std::nullopt,
                     DataType dyVirtType = DataType::FLOAT,
                     flatbuffers::Optional<float> leakySlope = flatbuffers::nullopt,
                     bool reverseNodeOrder = false)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> ones(ioDims.size(), 1);

    const bool hasPrologue = prologueMode.has_value();
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(
            b, 0, "dy", hasPrologue ? dyVirtType : ioType, &ones, &ioDims, hasPrologue),
        CreateTensorAttributesDirect(b, 1, "x", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 2, "scale", DataType::FLOAT, &ones, &scaleDims, false),
        CreateTensorAttributesDirect(b, 3, "inv_rms", DataType::FLOAT, &ones, &invRmsDims, false),
        CreateTensorAttributesDirect(b, 4, "dx", ioType, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 5, "dscale", DataType::FLOAT, &ones, &scaleDims, false),
    };

    flatbuffers::Optional<int64_t> dbiasUid = flatbuffers::nullopt;
    if(withDbias)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 6, "dbias", DataType::FLOAT, &ones, &scaleDims, false));
        dbiasUid = 6;
    }

    std::vector<flatbuffers::Offset<Node>> nodes;
    const auto rmsBwd = CreateRMSNormBackwardAttributes(b, 0, 1, 2, 3, 4, 5, dbiasUid);
    const auto nBwd = CreateNodeDirect(
        b, "rms_bwd", DataType::FLOAT, NodeAttributes::RMSNormBackwardAttributes, rmsBwd.Union());

    if(hasPrologue)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 7, "dy_in", ioType, &ones, &ioDims, false));
        flatbuffers::Optional<int64_t> in1Uid = flatbuffers::nullopt;
        if(*prologueMode == PointwiseMode::RELU_BWD)
        {
            tensors.push_back(
                CreateTensorAttributesDirect(b, 8, "fwd_act", ioType, &ones, &ioDims, false));
            in1Uid = 8;
        }
        const auto pw = CreatePointwiseAttributes(b,
                                                  *prologueMode,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  leakySlope,
                                                  flatbuffers::nullopt,
                                                  7,
                                                  in1Uid,
                                                  flatbuffers::nullopt,
                                                  0);
        const auto nPw = CreateNodeDirect(
            b, "pw_prologue", DataType::FLOAT, NodeAttributes::PointwiseAttributes, pw.Union());
        if(reverseNodeOrder)
        {
            nodes = {nBwd, nPw};
        }
        else
        {
            nodes = {nPw, nBwd};
        }
    }
    else
    {
        nodes = {nBwd};
    }

    const auto graph = CreateGraphDirect(
        b, "rms_bwd_graph", DataType::FLOAT, DataType::FLOAT, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

} // namespace

TEST(TestNormDynamicTolerance, BatchnormInferenceStandardVarianceExtAndFusedEpilogue)
{
    const tol::InputMomentsLookup lookup = [](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 2)
        {
            return tol::recipeMoments(FillRecipe::free(0.25f, 1.0f));
        }
        return freeUnitMoments();
    };

    // Standalone BatchnormInference (inv_variance) matches SDK directly.
    const auto invBuf = buildBnInfGraph(false, false, DataType::HALF, DataType::FLOAT);
    const fb::GraphWrapper invWrapper(invBuf.data(), invBuf.size());
    tol::DynamicToleranceDispatcher invDisp(invWrapper, lookup, nullptr, "");
    const auto invTol = invDisp.toleranceFor(5, DataType::HALF);
    ASSERT_TRUE(invTol.has_value());

    const auto unitM = freeUnitMoments();
    const double unitRms = std::sqrt(unitM.meanSquare);
    const auto invVarM = tol::recipeMoments(FillRecipe::free(0.25f, 1.0f));
    bn_sdk::BatchnormInferenceToleranceParams invExpected;
    invExpected.rmsX = unitRms;
    invExpected.rmsMean = unitRms;
    invExpected.rmsInvVar = std::sqrt(invVarM.meanSquare);
    invExpected.rmsScale = unitRms;
    invExpected.rmsBias = unitRms;
    invExpected.outputScale = 1.0;
    invExpected.withVariance = false;
    const auto sdkInv = bn_sdk::calculateBatchnormInferenceOutputTolerance<half>(invExpected);
    EXPECT_DOUBLE_EQ(invTol->atol, sdkInv.atol);
    EXPECT_DOUBLE_EQ(invTol->rtol, sdkInv.rtol);

    // BatchnormInferenceVarianceExt uses variance minVal + epsilon and withVariance = true.
    const auto varBuf = buildBnInfGraph(true, false, DataType::HALF, DataType::FLOAT);
    const fb::GraphWrapper varWrapper(varBuf.data(), varBuf.size());
    tol::DynamicToleranceDispatcher varDisp(varWrapper, lookup, nullptr, "");
    const auto varTol = varDisp.toleranceFor(5, DataType::HALF);
    ASSERT_TRUE(varTol.has_value());

    bn_sdk::BatchnormInferenceToleranceParams varExpected = invExpected;
    varExpected.rmsInvVar = 1.0 / std::sqrt(0.25 + static_cast<double>(1e-5f));
    varExpected.withVariance = true;
    const auto sdkVar = bn_sdk::calculateBatchnormInferenceOutputTolerance<half>(varExpected);
    EXPECT_DOUBLE_EQ(varTol->atol, sdkVar.atol);
    EXPECT_DOUBLE_EQ(varTol->rtol, sdkVar.rtol);

    // Fused RELU_FWD with BFLOAT16 intermediate adds rounding point vs FLOAT intermediate.
    const auto fusedFloatBuf = buildBnInfGraph(false, true, DataType::BFLOAT16, DataType::FLOAT);
    const auto fusedBf16Buf = buildBnInfGraph(false, true, DataType::BFLOAT16, DataType::BFLOAT16);
    const fb::GraphWrapper fusedFloatWrapper(fusedFloatBuf.data(), fusedFloatBuf.size());
    const fb::GraphWrapper fusedBf16Wrapper(fusedBf16Buf.data(), fusedBf16Buf.size());
    tol::DynamicToleranceDispatcher fusedFloatDisp(fusedFloatWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher fusedBf16Disp(fusedBf16Wrapper, lookup, nullptr, "");
    const auto fusedFloatTol = fusedFloatDisp.toleranceFor(7, DataType::BFLOAT16);
    const auto fusedBf16Tol = fusedBf16Disp.toleranceFor(7, DataType::BFLOAT16);
    ASSERT_TRUE(fusedFloatTol.has_value());
    ASSERT_TRUE(fusedBf16Tol.has_value());
    EXPECT_GT(fusedBf16Tol->atol, fusedFloatTol->atol);

    // TOML [batchnorm_inf_tolerance.*] override routing.
    const auto settings = writeTempSettings("norm_bn_inf_override", R"(
[batchnorm_inf_tolerance.half]
lambda = 6.0
)");
    tol::DynamicToleranceDispatcher overrideDisp(invWrapper, lookup, &settings, "");
    const auto overrideTol = overrideDisp.toleranceFor(5, DataType::HALF);
    ASSERT_TRUE(overrideTol.has_value());
    EXPECT_GT(overrideTol->atol, invTol->atol);
}

TEST(TestNormDynamicTolerance, BatchnormTrainingOutputsEpilogueFallbacksAndKappa)
{
    const tol::InputMomentsLookup unitLookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    // Fused pointwise epilogue on y while aux outputs (mean, inv_variance, running stats) still
    // grade cleanly through the dispatcher.
    const auto fusedBuf = buildBnTrainGraph({2, 4, 8, 8}, DataType::FLOAT, true, true);
    const fb::GraphWrapper fusedWrapper(fusedBuf.data(), fusedBuf.size());
    tol::DynamicToleranceDispatcher disp(fusedWrapper, unitLookup, nullptr, "");

    const auto yTol = disp.toleranceFor(13, DataType::FLOAT);
    const auto meanTol = disp.toleranceFor(5, DataType::FLOAT);
    const auto invVarTol = disp.toleranceFor(6, DataType::FLOAT);
    const auto nextMeanTol = disp.toleranceFor(10, DataType::FLOAT);
    const auto nextVarTol = disp.toleranceFor(11, DataType::FLOAT);
    ASSERT_TRUE(yTol.has_value());
    ASSERT_TRUE(meanTol.has_value());
    ASSERT_TRUE(invVarTol.has_value());
    ASSERT_TRUE(nextMeanTol.has_value());
    ASSERT_TRUE(nextVarTol.has_value());

    // Compare y against unfused y to confirm sub-float virtual y widened atol.
    const auto plainBuf = buildBnTrainGraph({2, 4, 8, 8}, DataType::FLOAT, false, true);
    const fb::GraphWrapper plainWrapper(plainBuf.data(), plainBuf.size());
    tol::DynamicToleranceDispatcher plainDisp(plainWrapper, unitLookup, nullptr, "");
    const auto plainYTol = plainDisp.toleranceFor(4, DataType::FLOAT);
    ASSERT_TRUE(plainYTol.has_value());
    EXPECT_GT(yTol->atol, plainYTol->atol);

    // Shifted input [999, 1001] amplifies conditioning kappa vs [-1, 1] -> wider inv_var & y tol.
    const tol::InputMomentsLookup shiftedLookup
        = [](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 0)
        {
            return tol::recipeMoments(FillRecipe::free(999.0f, 1001.0f));
        }
        return freeUnitMoments();
    };
    tol::DynamicToleranceDispatcher shiftedDisp(plainWrapper, shiftedLookup, nullptr, "");
    const auto shiftedYTol = shiftedDisp.toleranceFor(4, DataType::FLOAT);
    const auto shiftedIvTol = shiftedDisp.toleranceFor(6, DataType::FLOAT);
    ASSERT_TRUE(shiftedYTol.has_value());
    ASSERT_TRUE(shiftedIvTol.has_value());
    EXPECT_GT(shiftedYTol->atol, plainYTol->atol);
    EXPECT_GT(shiftedIvTol->atol, invVarTol->atol);

    // NHW <= 4 fallback -> std::nullopt.
    const auto smallNhwBuf = buildBnTrainGraph({2, 4, 1, 2}, DataType::FLOAT, false, false);
    const fb::GraphWrapper smallNhwWrapper(smallNhwBuf.data(), smallNhwBuf.size());
    EXPECT_FALSE(tol::batchnormErrorScale(smallNhwWrapper, unitLookup, 4).has_value());

    // peer_stats fallback -> std::nullopt.
    const auto peerBuf = buildBnTrainGraph({2, 4, 8, 8}, DataType::FLOAT, false, false, true);
    const fb::GraphWrapper peerWrapper(peerBuf.data(), peerBuf.size());
    EXPECT_FALSE(tol::batchnormErrorScale(peerWrapper, unitLookup, 4).has_value());

    // TOML [batchnorm_train_tolerance.*] override routing.
    const auto settings = writeTempSettings("norm_bn_train_override", R"(
[batchnorm_train_tolerance.float]
summation_order = 8.0
lambda = 4.0
)");
    tol::DynamicToleranceDispatcher overrideDisp(plainWrapper, unitLookup, &settings, "");
    const auto overrideYTol = overrideDisp.toleranceFor(4, DataType::FLOAT);
    ASSERT_TRUE(overrideYTol.has_value());
    EXPECT_GT(overrideYTol->atol, plainYTol->atol);
}

TEST(TestNormDynamicTolerance, BatchnormBackwardSavedVsRecomputedAndThreeNodeReluPrologue)
{
    const tol::InputMomentsLookup lookup = [](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 7 || uid == 2)
        {
            return tol::recipeMoments(FillRecipe::free(0.25f, 1.0f));
        }
        return freeUnitMoments();
    };

    // NHW <= 4 without saved stats falls back; NHW <= 4 with saved stats is modeled.
    const auto smallNoStats = buildBnBwdGraph({2, 4, 1, 2}, DataType::FLOAT, false);
    const auto smallWithStats = buildBnBwdGraph({2, 4, 1, 2}, DataType::FLOAT, true);
    const fb::GraphWrapper smallNoStatsWrapper(smallNoStats.data(), smallNoStats.size());
    const fb::GraphWrapper smallWithStatsWrapper(smallWithStats.data(), smallWithStats.size());
    EXPECT_FALSE(tol::batchnormErrorScale(smallNoStatsWrapper, lookup, 3).has_value());
    EXPECT_TRUE(tol::batchnormErrorScale(smallWithStatsWrapper, lookup, 3).has_value());

    // Saved stats vs recomputed stats produce distinct scales matching SDK.
    const auto savedBuf = buildBnBwdGraph({2, 4, 8, 8}, DataType::FLOAT, true);
    const auto recompBuf = buildBnBwdGraph({2, 4, 8, 8}, DataType::FLOAT, false);
    const fb::GraphWrapper savedWrapper(savedBuf.data(), savedBuf.size());
    const fb::GraphWrapper recompWrapper(recompBuf.data(), recompBuf.size());
    tol::DynamicToleranceDispatcher savedDisp(savedWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher recompDisp(recompWrapper, lookup, nullptr, "");
    for(const int64_t uid : {3, 4, 5})
    {
        EXPECT_TRUE(savedDisp.toleranceFor(uid, DataType::FLOAT).has_value());
        EXPECT_TRUE(recompDisp.toleranceFor(uid, DataType::FLOAT).has_value());
    }

    // 3-node BatchnormInference -> Pointwise(RELU_BWD) -> BatchnormBackward (any node order).
    const auto chainFloatBuf = buildBnInfReluBwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, DataType::FLOAT, flatbuffers::nullopt);
    const auto chainBf16Buf = buildBnInfReluBwdGraph(
        DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, flatbuffers::nullopt, true);
    const auto chainLeakyBuf
        = buildBnInfReluBwdGraph(DataType::BFLOAT16, DataType::FLOAT, DataType::FLOAT, 2.5f);

    const fb::GraphWrapper chainFloatWrapper(chainFloatBuf.data(), chainFloatBuf.size());
    const fb::GraphWrapper chainBf16Wrapper(chainBf16Buf.data(), chainBf16Buf.size());
    const fb::GraphWrapper chainLeakyWrapper(chainLeakyBuf.data(), chainLeakyBuf.size());

    tol::DynamicToleranceDispatcher chainFloatDisp(chainFloatWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher chainBf16Disp(chainBf16Wrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher chainLeakyDisp(chainLeakyWrapper, lookup, nullptr, "");

    for(const int64_t uid : {8, 9, 10})
    {
        const DataType outType = (uid == 8) ? DataType::BFLOAT16 : DataType::FLOAT;
        const auto floatTol = chainFloatDisp.toleranceFor(uid, outType);
        const auto bf16Tol = chainBf16Disp.toleranceFor(uid, outType);
        const auto leakyTol = chainLeakyDisp.toleranceFor(uid, outType);
        ASSERT_TRUE(floatTol.has_value());
        ASSERT_TRUE(bf16Tol.has_value());
        ASSERT_TRUE(leakyTol.has_value());
        EXPECT_GT(bf16Tol->atol, floatTol->atol);
        EXPECT_GT(leakyTol->atol, floatTol->atol);
    }

    // TOML [batchnorm_bwd_tolerance.*] override routing.
    const auto settings = writeTempSettings("norm_bn_bwd_override", R"(
[batchnorm_bwd_tolerance.float]
lambda = 5.0
)");
    tol::DynamicToleranceDispatcher overrideDisp(savedWrapper, lookup, &settings, "");
    const auto baseDx = savedDisp.toleranceFor(3, DataType::FLOAT);
    const auto overDx = overrideDisp.toleranceFor(3, DataType::FLOAT);
    ASSERT_TRUE(baseDx.has_value());
    ASSERT_TRUE(overDx.has_value());
    EXPECT_GT(overDx->atol, baseDx->atol);
}

TEST(TestNormDynamicTolerance, LayernormForwardAndBackwardModesAndFallbacks)
{
    const tol::InputMomentsLookup lookup = [](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 7)
        {
            return tol::recipeMoments(FillRecipe::free(0.25f, 1.0f));
        }
        return freeUnitMoments();
    };

    // Normalized dim count 1 (M=8) vs 2 (M=32) vs full rank (M=64) scales M accordingly.
    const auto ln1Buf = buildLnFwdGraph({2, 4, 8}, 1, DataType::FLOAT, true, true);
    const auto ln2Buf = buildLnFwdGraph({2, 4, 8}, 2, DataType::FLOAT, true, false);
    const auto ln3Buf = buildLnFwdGraph({2, 4, 8}, 3, DataType::FLOAT, false, false);
    const fb::GraphWrapper ln1Wrapper(ln1Buf.data(), ln1Buf.size());
    const fb::GraphWrapper ln2Wrapper(ln2Buf.data(), ln2Buf.size());
    const fb::GraphWrapper ln3Wrapper(ln3Buf.data(), ln3Buf.size());

    const auto scale1 = tol::layernormErrorScale(ln1Wrapper, lookup, 7);
    const auto scale2 = tol::layernormErrorScale(ln2Wrapper, lookup, 4);
    const auto scale3 = tol::layernormErrorScale(ln3Wrapper, lookup, 4);
    ASSERT_TRUE(scale1.has_value());
    ASSERT_TRUE(scale2.has_value());
    ASSERT_TRUE(scale3.has_value());
    EXPECT_EQ(std::get<ln_sdk::LayernormFwdToleranceParams>(*scale1).normalizedSize, 8U);
    EXPECT_EQ(std::get<ln_sdk::LayernormFwdToleranceParams>(*scale2).normalizedSize, 32U);
    EXPECT_EQ(std::get<ln_sdk::LayernormFwdToleranceParams>(*scale3).normalizedSize, 64U);

    // Auxiliary mean and inv_variance grade cleanly even with fused epilogue on y.
    tol::DynamicToleranceDispatcher ln1Disp(ln1Wrapper, lookup, nullptr, "");
    EXPECT_TRUE(ln1Disp.toleranceFor(5, DataType::FLOAT).has_value());
    EXPECT_TRUE(ln1Disp.toleranceFor(6, DataType::FLOAT).has_value());
    EXPECT_TRUE(ln1Disp.toleranceFor(7, DataType::FLOAT).has_value());

    // M <= 4 fallback for forward.
    const auto smallFwdBuf = buildLnFwdGraph({8, 4}, 1, DataType::FLOAT, false, false);
    const fb::GraphWrapper smallFwdWrapper(smallFwdBuf.data(), smallFwdBuf.size());
    EXPECT_FALSE(tol::layernormErrorScale(smallFwdWrapper, lookup, 4).has_value());

    // Backward M <= 4 without saved stats falls back; with saved stats is modeled.
    const auto smallBwdNoStats = buildLnBwdGraph({8, 4}, 1, DataType::FLOAT, false);
    const auto smallBwdWithStats = buildLnBwdGraph({8, 4}, 1, DataType::FLOAT, true);
    const fb::GraphWrapper smallBwdNoStatsWrapper(smallBwdNoStats.data(), smallBwdNoStats.size());
    const fb::GraphWrapper smallBwdWithStatsWrapper(smallBwdWithStats.data(),
                                                    smallBwdWithStats.size());
    EXPECT_FALSE(tol::layernormErrorScale(smallBwdNoStatsWrapper, lookup, 3).has_value());
    EXPECT_TRUE(tol::layernormErrorScale(smallBwdWithStatsWrapper, lookup, 3).has_value());

    // Backward saved stats vs recomputed stats (with explicit epsilon) for dx, dscale, dbias.
    const auto bwdSavedBuf = buildLnBwdGraph({2, 4, 8}, 2, DataType::FLOAT, true, false);
    const auto bwdRecompBuf = buildLnBwdGraph({2, 4, 8}, 2, DataType::FLOAT, false, true);
    const fb::GraphWrapper bwdSavedWrapper(bwdSavedBuf.data(), bwdSavedBuf.size());
    const fb::GraphWrapper bwdRecompWrapper(bwdRecompBuf.data(), bwdRecompBuf.size());

    const auto dxScale = tol::layernormErrorScale(bwdSavedWrapper, lookup, 3);
    const auto dscaleScale = tol::layernormErrorScale(bwdSavedWrapper, lookup, 4);
    const auto dbiasScale = tol::layernormErrorScale(bwdSavedWrapper, lookup, 5);
    ASSERT_TRUE(dxScale.has_value());
    ASSERT_TRUE(dscaleScale.has_value());
    ASSERT_TRUE(dbiasScale.has_value());
    const auto& dxParams = std::get<ln_sdk::LayernormBwdToleranceParams>(*dxScale);
    EXPECT_EQ(dxParams.normalizedSize, 32U);
    EXPECT_EQ(dxParams.outerSize, 2U);

    tol::DynamicToleranceDispatcher bwdRecompDisp(bwdRecompWrapper, lookup, nullptr, "");
    EXPECT_TRUE(bwdRecompDisp.toleranceFor(3, DataType::FLOAT).has_value());
    EXPECT_TRUE(bwdRecompDisp.toleranceFor(4, DataType::FLOAT).has_value());
    EXPECT_TRUE(bwdRecompDisp.toleranceFor(5, DataType::FLOAT).has_value());

    // TOML [layernorm_fwd_tolerance.*] and [layernorm_bwd_tolerance.*] override routing.
    const auto settings = writeTempSettings("norm_ln_override", R"(
[layernorm_fwd_tolerance.float]
lambda = 5.0

[layernorm_bwd_tolerance.float]
lambda = 7.0
)");
    tol::DynamicToleranceDispatcher fwdBaseDisp(ln2Wrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher fwdOverDisp(ln2Wrapper, lookup, &settings, "");
    const auto fwdBaseTol = fwdBaseDisp.toleranceFor(4, DataType::FLOAT);
    const auto fwdOverTol = fwdOverDisp.toleranceFor(4, DataType::FLOAT);
    ASSERT_TRUE(fwdBaseTol.has_value());
    ASSERT_TRUE(fwdOverTol.has_value());
    EXPECT_GT(fwdOverTol->atol, fwdBaseTol->atol);

    tol::DynamicToleranceDispatcher bwdBaseDisp(bwdSavedWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher bwdOverDisp(bwdSavedWrapper, lookup, &settings, "");
    const auto bwdBaseTol = bwdBaseDisp.toleranceFor(3, DataType::FLOAT);
    const auto bwdOverTol = bwdOverDisp.toleranceFor(3, DataType::FLOAT);
    ASSERT_TRUE(bwdBaseTol.has_value());
    ASSERT_TRUE(bwdOverTol.has_value());
    EXPECT_GT(bwdOverTol->atol, bwdBaseTol->atol);
}

TEST(TestNormDynamicTolerance, RmsNormForwardAndBackwardProloguesAndOverrideRouting)
{
    const tol::InputMomentsLookup lookup = [](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 3)
        {
            return tol::recipeMoments(FillRecipe::free(0.25f, 1.0f));
        }
        return freeUnitMoments();
    };

    // Forward: with bias + inv_rms + fused epilogue on y; inv_rms still grades cleanly.
    const auto fwdWithInvRms = buildRmsFwdGraph(
        {2, 8, 16}, {1, 1, 16}, std::vector<int64_t>{2, 8, 1}, DataType::FLOAT, true, true);
    const fb::GraphWrapper fwdInvWrapper(fwdWithInvRms.data(), fwdWithInvRms.size());
    tol::DynamicToleranceDispatcher fwdInvDisp(fwdInvWrapper, lookup, nullptr, "");
    const auto yFusedTol = fwdInvDisp.toleranceFor(6, DataType::FLOAT);
    const auto invRmsTol = fwdInvDisp.toleranceFor(5, DataType::FLOAT);
    ASSERT_TRUE(yFusedTol.has_value());
    ASSERT_TRUE(invRmsTol.has_value());

    const auto fwdInvScale = tol::rmsnormErrorScale(fwdInvWrapper, lookup, 6);
    ASSERT_TRUE(fwdInvScale.has_value());
    const auto& fwdInvParams = std::get<rms_sdk::RMSNormFwdToleranceParams>(*fwdInvScale);
    EXPECT_EQ(fwdInvParams.normalizedSize, 16U);
    EXPECT_GT(fwdInvParams.rmsBias, 0.0);

    // Forward without inv_rms or bias derives normalizedSize C from scale dims (skipping batch axis 0).
    const auto fwdScaleOnly
        = buildRmsFwdGraph({2, 8, 16}, {1, 8, 16}, std::nullopt, DataType::FLOAT, false, false);
    const fb::GraphWrapper fwdScaleWrapper(fwdScaleOnly.data(), fwdScaleOnly.size());
    const auto fwdScaleDerived = tol::rmsnormErrorScale(fwdScaleWrapper, lookup, 3);
    ASSERT_TRUE(fwdScaleDerived.has_value());
    const auto& fwdScaleParams = std::get<rms_sdk::RMSNormFwdToleranceParams>(*fwdScaleDerived);
    EXPECT_EQ(fwdScaleParams.normalizedSize, 128U);
    EXPECT_DOUBLE_EQ(fwdScaleParams.rmsBias, 0.0);

    // Standalone RMSNormBackward (with and without dbias).
    const auto bwdStandBuf
        = buildRmsBwdGraph({2, 8, 16}, {1, 1, 16}, {2, 8, 1}, DataType::BFLOAT16, true);
    const auto bwdNoDbiasBuf
        = buildRmsBwdGraph({2, 8, 16}, {1, 1, 16}, {2, 8, 1}, DataType::BFLOAT16, false);
    const fb::GraphWrapper bwdStandWrapper(bwdStandBuf.data(), bwdStandBuf.size());
    const fb::GraphWrapper bwdNoDbiasWrapper(bwdNoDbiasBuf.data(), bwdNoDbiasBuf.size());

    tol::DynamicToleranceDispatcher bwdStandDisp(bwdStandWrapper, lookup, nullptr, "");
    const auto standDxTol = bwdStandDisp.toleranceFor(4, DataType::BFLOAT16);
    const auto standDscaleTol = bwdStandDisp.toleranceFor(5, DataType::FLOAT);
    const auto standDbiasTol = bwdStandDisp.toleranceFor(6, DataType::FLOAT);
    ASSERT_TRUE(standDxTol.has_value());
    ASSERT_TRUE(standDscaleTol.has_value());
    ASSERT_TRUE(standDbiasTol.has_value());
    EXPECT_FALSE(tol::rmsnormErrorScale(bwdNoDbiasWrapper, lookup, 6).has_value());

    // 2-node Pointwise(IDENTITY) -> RMSNormBackward.
    const auto idPrologueBuf = buildRmsBwdGraph({2, 8, 16},
                                                {1, 1, 16},
                                                {2, 8, 1},
                                                DataType::BFLOAT16,
                                                false,
                                                PointwiseMode::IDENTITY,
                                                DataType::FLOAT,
                                                flatbuffers::nullopt,
                                                true);
    const fb::GraphWrapper idPrologueWrapper(idPrologueBuf.data(), idPrologueBuf.size());
    tol::DynamicToleranceDispatcher idPrologueDisp(idPrologueWrapper, lookup, nullptr, "");
    const auto idDxTol = idPrologueDisp.toleranceFor(4, DataType::BFLOAT16);
    ASSERT_TRUE(idDxTol.has_value());
    EXPECT_DOUBLE_EQ(idDxTol->atol, standDxTol->atol);

    // 2-node Pointwise(RELU_BWD) -> RMSNormBackward with BFLOAT16 virtual dy and leaky slope > 1.
    const auto reluFloatBuf = buildRmsBwdGraph({2, 8, 16},
                                               {1, 1, 16},
                                               {2, 8, 1},
                                               DataType::BFLOAT16,
                                               true,
                                               PointwiseMode::RELU_BWD,
                                               DataType::FLOAT,
                                               flatbuffers::nullopt);
    const auto reluBf16Buf = buildRmsBwdGraph({2, 8, 16},
                                              {1, 1, 16},
                                              {2, 8, 1},
                                              DataType::BFLOAT16,
                                              true,
                                              PointwiseMode::RELU_BWD,
                                              DataType::BFLOAT16,
                                              flatbuffers::nullopt);
    const auto reluLeakyBuf = buildRmsBwdGraph({2, 8, 16},
                                               {1, 1, 16},
                                               {2, 8, 1},
                                               DataType::BFLOAT16,
                                               true,
                                               PointwiseMode::RELU_BWD,
                                               DataType::FLOAT,
                                               2.0f);
    const fb::GraphWrapper reluFloatWrapper(reluFloatBuf.data(), reluFloatBuf.size());
    const fb::GraphWrapper reluBf16Wrapper(reluBf16Buf.data(), reluBf16Buf.size());
    const fb::GraphWrapper reluLeakyWrapper(reluLeakyBuf.data(), reluLeakyBuf.size());

    tol::DynamicToleranceDispatcher reluFloatDisp(reluFloatWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher reluBf16Disp(reluBf16Wrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher reluLeakyDisp(reluLeakyWrapper, lookup, nullptr, "");

    for(const int64_t uid : {4, 5, 6})
    {
        const DataType outType = (uid == 4) ? DataType::BFLOAT16 : DataType::FLOAT;
        const auto floatTol = reluFloatDisp.toleranceFor(uid, outType);
        const auto bf16Tol = reluBf16Disp.toleranceFor(uid, outType);
        const auto leakyTol = reluLeakyDisp.toleranceFor(uid, outType);
        ASSERT_TRUE(floatTol.has_value());
        ASSERT_TRUE(bf16Tol.has_value());
        ASSERT_TRUE(leakyTol.has_value());
        EXPECT_GT(bf16Tol->atol, floatTol->atol);
        EXPECT_GT(leakyTol->atol, floatTol->atol);
    }

    // Reject unsupported prologue mode (e.g. RELU_FWD).
    const auto badPrologueBuf = buildRmsBwdGraph({2, 8, 16},
                                                 {1, 1, 16},
                                                 {2, 8, 1},
                                                 DataType::FLOAT,
                                                 false,
                                                 PointwiseMode::RELU_FWD,
                                                 DataType::FLOAT);
    const fb::GraphWrapper badPrologueWrapper(badPrologueBuf.data(), badPrologueBuf.size());
    EXPECT_FALSE(tol::rmsnormErrorScale(badPrologueWrapper, lookup, 4).has_value());

    // TOML [rmsnorm_fwd_tolerance.*] and [rmsnorm_bwd_tolerance.*] override routing.
    const auto settings = writeTempSettings("norm_rms_override", R"(
[rmsnorm_fwd_tolerance.float]
lambda = 4.0

[rmsnorm_bwd_tolerance.bfloat16]
lambda = 6.0
)");
    tol::DynamicToleranceDispatcher fwdOverDisp(fwdScaleWrapper, lookup, &settings, "");
    tol::DynamicToleranceDispatcher fwdBaseDisp(fwdScaleWrapper, lookup, nullptr, "");
    const auto fwdOverTol = fwdOverDisp.toleranceFor(3, DataType::FLOAT);
    const auto fwdBaseTol = fwdBaseDisp.toleranceFor(3, DataType::FLOAT);
    ASSERT_TRUE(fwdOverTol.has_value());
    ASSERT_TRUE(fwdBaseTol.has_value());
    EXPECT_GT(fwdOverTol->atol, fwdBaseTol->atol);

    tol::DynamicToleranceDispatcher bwdOverDisp(bwdStandWrapper, lookup, &settings, "");
    const auto bwdOverTol = bwdOverDisp.toleranceFor(4, DataType::BFLOAT16);
    ASSERT_TRUE(bwdOverTol.has_value());
    EXPECT_GT(bwdOverTol->atol, standDxTol->atol);

    // Unit-sized normalized dims with matched-rank inv_rms yield normalizedSize == 1 and
    // outerSize == prod(xDims).
    const auto unitNormBwdBuf
        = buildRmsBwdGraph({2, 3, 1, 1}, {1, 1, 1, 1}, {2, 3, 1, 1}, DataType::FLOAT, false);
    const fb::GraphWrapper unitNormBwdWrapper(unitNormBwdBuf.data(), unitNormBwdBuf.size());
    const auto unitNormBwdScale = tol::rmsnormErrorScale(unitNormBwdWrapper, lookup, 4);
    ASSERT_TRUE(unitNormBwdScale.has_value());
    const auto& unitNormBwdParams = std::get<rms_sdk::RMSNormBwdToleranceParams>(*unitNormBwdScale);
    EXPECT_EQ(unitNormBwdParams.normalizedSize, 1U);
    EXPECT_EQ(unitNormBwdParams.outerSize, 6U);
}

TEST(TestNormDynamicTolerance, CompareTensorHostBracketsAllNormalizationFamilies)
{
    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    const auto checkBracket = [&](const fb::GraphWrapper& wrapper,
                                  int64_t outUid,
                                  const std::vector<int64_t>& outDims) {
        tol::DynamicToleranceDispatcher disp(wrapper, lookup, nullptr, "");
        const auto dynTol = disp.toleranceFor(outUid, DataType::FLOAT);
        ASSERT_TRUE(dynTol.has_value());

        constexpr float REF_VAL = 1.0f;
        const double band = dynTol->atol + dynTol->rtol * static_cast<double>(std::abs(REF_VAL));
        ASSERT_GT(band, 0.0);

        const auto& outAttrs = *wrapper.getTensorMap().at(outUid);
        Tensor<float> expected(outDims);
        expected.fillWithValue(REF_VAL);

        Tensor<float> actualInside(outDims);
        actualInside.fillWithValue(REF_VAL + static_cast<float>(0.75 * band));

        Tensor<float> actualOutside(outDims);
        actualOutside.fillWithValue(REF_VAL + static_cast<float>(1.25 * band));

        const auto compTol = bundle::ComparisonTolerance::allClose(
            static_cast<float>(dynTol->atol), static_cast<float>(dynTol->rtol));

        EXPECT_FALSE(
            bundle::compareTensor(
                outUid, outAttrs, expected, actualInside, compTol, ValidationSite::HOST, "norm")
                .has_value());
        EXPECT_TRUE(
            bundle::compareTensor(
                outUid, outAttrs, expected, actualOutside, compTol, ValidationSite::HOST, "norm")
                .has_value());
    };

    const std::vector<int64_t> bnDims = {2, 4, 8, 8};
    const std::vector<int64_t> bnChDims = {1, 4, 1, 1};
    const auto bnInfBuf = buildBnInfGraph(false, false, DataType::FLOAT, DataType::FLOAT);
    const fb::GraphWrapper bnInfWrapper(bnInfBuf.data(), bnInfBuf.size());
    checkBracket(bnInfWrapper, 5, bnDims);

    const auto bnTrainBuf = buildBnTrainGraph(bnDims, DataType::FLOAT, false, true);
    const fb::GraphWrapper bnTrainWrapper(bnTrainBuf.data(), bnTrainBuf.size());
    checkBracket(bnTrainWrapper, 4, bnDims);
    checkBracket(bnTrainWrapper, 5, bnChDims);

    const auto bnBwdBuf = buildBnBwdGraph(bnDims, DataType::FLOAT, true);
    const fb::GraphWrapper bnBwdWrapper(bnBwdBuf.data(), bnBwdBuf.size());
    checkBracket(bnBwdWrapper, 3, bnDims);
    checkBracket(bnBwdWrapper, 4, bnChDims);

    const std::vector<int64_t> lnDims = {2, 4, 8};
    const std::vector<int64_t> lnScaleDims = {1, 1, 8};
    const auto lnFwdBuf = buildLnFwdGraph(lnDims, 1, DataType::FLOAT, true, false);
    const fb::GraphWrapper lnFwdWrapper(lnFwdBuf.data(), lnFwdBuf.size());
    checkBracket(lnFwdWrapper, 4, lnDims);

    const auto lnBwdBuf = buildLnBwdGraph(lnDims, 1, DataType::FLOAT, true);
    const fb::GraphWrapper lnBwdWrapper(lnBwdBuf.data(), lnBwdBuf.size());
    checkBracket(lnBwdWrapper, 3, lnDims);
    checkBracket(lnBwdWrapper, 4, lnScaleDims);

    const auto rmsFwdBuf = buildRmsFwdGraph(
        lnDims, lnScaleDims, std::vector<int64_t>{2, 4, 1}, DataType::FLOAT, false, false);
    const fb::GraphWrapper rmsFwdWrapper(rmsFwdBuf.data(), rmsFwdBuf.size());
    checkBracket(rmsFwdWrapper, 3, lnDims);

    const auto rmsBwdBuf = buildRmsBwdGraph(lnDims, lnScaleDims, {2, 4, 1}, DataType::FLOAT, true);
    const fb::GraphWrapper rmsBwdWrapper(rmsBwdBuf.data(), rmsBwdBuf.size());
    checkBracket(rmsBwdWrapper, 4, lnDims);
    checkBracket(rmsBwdWrapper, 5, lnScaleDims);
    checkBracket(rmsBwdWrapper, 6, lnScaleDims);
}

TEST(TestNormDynamicTolerance, LoadsRealMiopenSettingsAndQuarantinesVariantOneDefect)
{
    const auto tomlPath = std::filesystem::path(__FILE__).parent_path() / ".." / ".."
                          / "miopen-provider" / "config" / "MIOPEN_ENGINE.toml";
    if(!std::filesystem::exists(tomlPath))
    {
        GTEST_SKIP() << "Provider TOML not available in relocated test tree: " << tomlPath;
    }
    const TestSettings settings(tomlPath);

    EXPECT_EQ(settings.toleranceOverrideCount(), 4U);
    EXPECT_EQ(settings.skipEntryCount(), 3U);

    const auto convFwdBf16Gfx11 = settings.convToleranceCoefficients(
        hipdnn_integration_tests::ConvToleranceDirection::FWD, "bfloat16", "gfx1151");
    ASSERT_TRUE(convFwdBf16Gfx11.summationOrder.has_value());
    EXPECT_DOUBLE_EQ(*convFwdBf16Gfx11.summationOrder, 9.0);

    // Existing 3D BatchnormBackward override remains active.
    const auto bnBwd3d = settings.findToleranceOverride(
        "standard_BatchnormBackward_Default.1_16_8_112_112_fp32_ncdhw");
    ASSERT_TRUE(bnBwd3d.has_value());
    EXPECT_FLOAT_EQ(bnBwd3d->atol, 0.002f);
    EXPECT_FLOAT_EQ(bnBwd3d->rtol, 0.012f);

    // Upstream BatchnormInference fp16 large/tinyvar override remains active.
    for(const auto* infName :
        {"standard_BatchnormInference_Default.s1_3d_i8x8x8_n2c16_fp16_cl_large",
         "standard_BatchnormInference_Default.s1_3d_i8x8x8_n2c16_fp16_cl_tinyvar"})
    {
        const auto match = settings.findToleranceOverride(infName);
        ASSERT_TRUE(match.has_value()) << infName;
        EXPECT_FLOAT_EQ(match->atol, 5e-4f) << infName;
        EXPECT_FLOAT_EQ(match->rtol, 1e-3f) << infName;
    }

    // Narrow 65x65 / 66x63 channels-first fp32/fp16 training shapes match 4e-3 / 4e-3.
    for(const auto* matchingName : {"standard_Batchnorm_Default.1_32_65_65_fp32_nchw",
                                    "standard_Batchnorm_Variant2.1_32_65_65_fp16_nchw",
                                    "standard_Batchnorm_Default.1_64_65_65_fp32_nchw",
                                    "standard_Batchnorm_Default.2_16_65_65_fp16_nchw",
                                    "standard_Batchnorm_Default.1_32_66_63_fp32_nchw"})
    {
        const auto match = settings.findToleranceOverride(matchingName);
        ASSERT_TRUE(match.has_value()) << matchingName;
        EXPECT_FLOAT_EQ(match->atol, 4e-3f) << matchingName;
        EXPECT_FLOAT_EQ(match->rtol, 4e-3f) << matchingName;
    }

    // Narrow 65x65 / 66x63 channels-first bfp16 training shapes match 4e-3 / 8e-3.
    for(const auto* matchingBfp16Name : {"standard_Batchnorm_Default.1_32_65_65_bfp16_nchw",
                                         "standard_Batchnorm_Variant2.1_64_65_65_bfp16_nchw",
                                         "standard_Batchnorm_Default.2_16_65_65_bfp16_nchw",
                                         "standard_Batchnorm_Default.1_32_66_63_bfp16_nchw"})
    {
        const auto match = settings.findToleranceOverride(matchingBfp16Name);
        ASSERT_TRUE(match.has_value()) << matchingBfp16Name;
        EXPECT_FLOAT_EQ(match->atol, 4e-3f) << matchingBfp16Name;
        EXPECT_FLOAT_EQ(match->rtol, 8e-3f) << matchingBfp16Name;
    }

    // Clean shapes, channels-last, and backward do not match the quarantine overrides.
    for(const auto* cleanName : {"standard_Batchnorm_Default.1_32_64_64_fp32_nchw",
                                 "standard_Batchnorm_Default.1_32_65_65_fp32_nhwc",
                                 "standard_BatchnormBackward_Default.1_64_65_65_fp32_nchw"})
    {
        EXPECT_FALSE(settings.findToleranceOverride(cleanName).has_value()) << cleanName;
    }
}

TEST(TestNormDynamicTolerance, LoadsRealHipkernelLayernormFwdSettingsAndAppliesAllowance)
{
    const auto tomlPath = std::filesystem::path(__FILE__).parent_path() / ".." / ".."
                          / "hip-kernel-provider" / "config" / "hipkernel_LayernormFwd.toml";
    if(!std::filesystem::exists(tomlPath))
    {
        GTEST_SKIP() << "Provider TOML not available in relocated test tree: " << tomlPath;
    }
    const TestSettings settings(tomlPath);

    const auto floatCoeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::LAYERNORM_FWD, "float", "");
    const auto halfCoeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::LAYERNORM_FWD, "half", "");
    const auto bfp16Coeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::LAYERNORM_FWD, "bfloat16", "");
    ASSERT_TRUE(floatCoeffs.lambda.has_value());
    EXPECT_DOUBLE_EQ(*floatCoeffs.lambda, 4.5);
    EXPECT_FALSE(halfCoeffs.lambda.has_value());
    EXPECT_FALSE(bfp16Coeffs.lambda.has_value());

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };
    for(const auto ioType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        const auto buf = buildLnFwdGraph({2, 4, 8}, 1, ioType, false, false);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        tol::DynamicToleranceDispatcher sdkDisp(wrapper, lookup, nullptr, "");
        tol::DynamicToleranceDispatcher engDisp(wrapper, lookup, &settings, "");
        const auto sdkTol = sdkDisp.toleranceFor(4, ioType);
        const auto engTol = engDisp.toleranceFor(4, ioType);
        ASSERT_TRUE(sdkTol.has_value());
        ASSERT_TRUE(engTol.has_value());
        if(ioType == DataType::FLOAT)
        {
            EXPECT_GT(engTol->atol, sdkTol->atol);
        }
        else
        {
            EXPECT_DOUBLE_EQ(engTol->atol, sdkTol->atol);
            EXPECT_DOUBLE_EQ(engTol->rtol, sdkTol->rtol);
        }
    }
}

TEST(TestNormDynamicTolerance, MiopenBatchnormQuarantineSplitsQuarantinedShapesByPrecision)
{
    const auto settings = writeTempSettings("norm_miopen_quarantine_split", R"(
[[tolerance_overrides]]
filters = [
    "*_Batchnorm_*.1_32_65_65_fp32_nchw",
    "*_Batchnorm_*.1_64_65_65_fp32_nchw",
    "*_Batchnorm_*.2_16_65_65_fp32_nchw",
    "*_Batchnorm_*.1_32_66_63_fp32_nchw",
    "*_Batchnorm_*.1_32_65_65_fp16_nchw",
    "*_Batchnorm_*.1_64_65_65_fp16_nchw",
    "*_Batchnorm_*.2_16_65_65_fp16_nchw",
    "*_Batchnorm_*.1_32_66_63_fp16_nchw",
]
atol = 4e-3
rtol = 4e-3

[[tolerance_overrides]]
filters = [
    "*_Batchnorm_*.1_32_65_65_bfp16_nchw",
    "*_Batchnorm_*.1_64_65_65_bfp16_nchw",
    "*_Batchnorm_*.2_16_65_65_bfp16_nchw",
    "*_Batchnorm_*.1_32_66_63_bfp16_nchw",
]
atol = 4e-3
rtol = 8e-3
)");

    for(const auto* narrowName : {"standard_Batchnorm_Default.1_32_65_65_fp32_nchw",
                                  "standard_Batchnorm_Variant2.1_32_65_65_fp16_nchw",
                                  "standard_Batchnorm_Default.1_32_66_63_fp16_nchw"})
    {
        const auto match = settings.findToleranceOverride(narrowName);
        ASSERT_TRUE(match.has_value()) << narrowName;
        EXPECT_FLOAT_EQ(match->atol, 4e-3f) << narrowName;
        EXPECT_FLOAT_EQ(match->rtol, 4e-3f) << narrowName;
    }

    for(const auto* bfp16Name : {"standard_Batchnorm_Default.1_32_65_65_bfp16_nchw",
                                 "standard_Batchnorm_Variant2.1_32_66_63_bfp16_nchw"})
    {
        const auto match = settings.findToleranceOverride(bfp16Name);
        ASSERT_TRUE(match.has_value()) << bfp16Name;
        EXPECT_FLOAT_EQ(match->atol, 4e-3f) << bfp16Name;
        EXPECT_FLOAT_EQ(match->rtol, 8e-3f) << bfp16Name;
    }

    for(const auto* cleanName : {"standard_Batchnorm_Default.1_32_64_64_fp32_nchw",
                                 "standard_Batchnorm_Default.1_32_65_65_fp32_nhwc",
                                 "standard_BatchnormBackward_Default.1_64_65_65_fp32_nchw"})
    {
        EXPECT_FALSE(settings.findToleranceOverride(cleanName).has_value()) << cleanName;
    }
}

TEST(TestNormDynamicTolerance, HipkernelLayernormFwdAllowanceWidensOnlyMatchingPrecision)
{
    const auto settings = writeTempSettings("norm_layernorm_fwd_allowance", R"(
[layernorm_fwd_tolerance.float]
lambda = 4.5
)");
    const auto floatCoeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::LAYERNORM_FWD, "float", "");
    ASSERT_TRUE(floatCoeffs.lambda.has_value());
    EXPECT_DOUBLE_EQ(*floatCoeffs.lambda, 4.5);
    EXPECT_FALSE(settings
                     .opToleranceCoefficients(
                         hipdnn_integration_tests::OpToleranceKind::LAYERNORM_FWD, "half", "")
                     .lambda.has_value());
    EXPECT_FALSE(settings
                     .opToleranceCoefficients(
                         hipdnn_integration_tests::OpToleranceKind::LAYERNORM_FWD, "bfloat16", "")
                     .lambda.has_value());

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };
    for(const auto ioType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        const auto buf = buildLnFwdGraph({2, 4, 8}, 1, ioType, false, false);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        tol::DynamicToleranceDispatcher sdkDisp(wrapper, lookup, nullptr, "");
        tol::DynamicToleranceDispatcher engDisp(wrapper, lookup, &settings, "");
        const auto sdkTol = sdkDisp.toleranceFor(4, ioType);
        const auto engTol = engDisp.toleranceFor(4, ioType);
        ASSERT_TRUE(sdkTol.has_value());
        ASSERT_TRUE(engTol.has_value());
        if(ioType == DataType::FLOAT)
        {
            EXPECT_GT(engTol->atol, sdkTol->atol);
        }
        else
        {
            EXPECT_DOUBLE_EQ(engTol->atol, sdkTol->atol);
            EXPECT_DOUBLE_EQ(engTol->rtol, sdkTol->rtol);
        }
    }
}

TEST(TestNormDynamicTolerance, DoubleComputeAndInvalidGraphFallbacks)
{
    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    // DOUBLE compute is supported and propagates computeInDouble = true.
    const auto doubleBnInf
        = buildBnInfGraph(false, false, DataType::FLOAT, DataType::FLOAT, DataType::DOUBLE);
    const fb::GraphWrapper doubleBnInfWrapper(doubleBnInf.data(), doubleBnInf.size());
    const auto doubleScale = tol::batchnormErrorScale(doubleBnInfWrapper, lookup, 5);
    ASSERT_TRUE(doubleScale.has_value());
    EXPECT_TRUE(std::get<bn_sdk::BatchnormInferenceToleranceParams>(*doubleScale).computeInDouble);

    // HALF compute is rejected.
    const auto halfBnInf
        = buildBnInfGraph(false, false, DataType::HALF, DataType::FLOAT, DataType::HALF);
    const fb::GraphWrapper halfBnInfWrapper(halfBnInf.data(), halfBnInf.size());
    EXPECT_FALSE(tol::batchnormErrorScale(halfBnInfWrapper, lookup, 5).has_value());

    // Pointwise node consuming BatchnormTraining auxiliary output -> std::nullopt.
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> ioDims = {2, 4, 8, 8};
    const std::vector<int64_t> chDims = {1, 4, 1, 1};
    const std::vector<int64_t> ones = {1, 1, 1, 1};
    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "x", DataType::FLOAT, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 1, "scale", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 2, "bias", DataType::FLOAT, &ones, &chDims, false),
        createScalarTensorAttributes(b, 3, 1e-5, DataType::FLOAT, "epsilon"),
        CreateTensorAttributesDirect(b, 4, "y", DataType::FLOAT, &ones, &ioDims, false),
        CreateTensorAttributesDirect(b, 5, "mean", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 6, "inv_var", DataType::FLOAT, &ones, &chDims, false),
        CreateTensorAttributesDirect(b, 7, "mean_act", DataType::FLOAT, &ones, &chDims, false),
    };
    const auto bn = CreateBatchnormAttributes(b,
                                              0,
                                              1,
                                              2,
                                              3,
                                              0,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              4,
                                              5,
                                              6);
    const auto relu = CreatePointwiseAttributes(b,
                                                PointwiseMode::RELU_FWD,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                5,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                7);
    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(b, "bn", DataType::FLOAT, NodeAttributes::BatchnormAttributes, bn.Union()),
        CreateNodeDirect(
            b, "pw", DataType::FLOAT, NodeAttributes::PointwiseAttributes, relu.Union()),
    };
    const auto graph = CreateGraphDirect(
        b, "bn_aux_pw", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);
    const fb::GraphWrapper auxPwWrapper(b.GetBufferPointer(), b.GetSize());
    EXPECT_FALSE(tol::batchnormErrorScale(auxPwWrapper, lookup, 7).has_value());
}

TEST(TestNormDynamicTolerance, BatchnormTrainingRunningStatsMomentsScalingAndValidation)
{
    const auto buildTrainWithMomentum = [](double momentumVal) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ioDims = {2, 4, 8, 8};
        const std::vector<int64_t> chDims = {1, 4, 1, 1};
        const std::vector<int64_t> ones = {1, 1, 1, 1};

        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "x", DataType::FLOAT, &ones, &ioDims, false),
            CreateTensorAttributesDirect(b, 1, "scale", DataType::FLOAT, &ones, &chDims, false),
            CreateTensorAttributesDirect(b, 2, "bias", DataType::FLOAT, &ones, &chDims, false),
            createScalarTensorAttributes(b, 3, 1e-5, DataType::FLOAT, "epsilon"),
            CreateTensorAttributesDirect(b, 4, "y", DataType::FLOAT, &ones, &ioDims, false),
            CreateTensorAttributesDirect(b, 5, "mean", DataType::FLOAT, &ones, &chDims, false),
            CreateTensorAttributesDirect(b, 6, "inv_var", DataType::FLOAT, &ones, &chDims, false),
            CreateTensorAttributesDirect(b, 7, "prev_mean", DataType::FLOAT, &ones, &chDims, false),
            CreateTensorAttributesDirect(b, 8, "prev_var", DataType::FLOAT, &ones, &chDims, false),
            createScalarTensorAttributes(b, 9, momentumVal, DataType::FLOAT, "momentum"),
            CreateTensorAttributesDirect(
                b, 10, "next_mean", DataType::FLOAT, &ones, &chDims, false),
            CreateTensorAttributesDirect(b, 11, "next_var", DataType::FLOAT, &ones, &chDims, false),
        };
        const auto bn = CreateBatchnormAttributes(b, 0, 1, 2, 3, 0, 7, 8, 9, 4, 5, 6, 10, 11);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "bn_train", DataType::FLOAT, NodeAttributes::BatchnormAttributes, bn.Union()),
        };
        const auto graph = CreateGraphDirect(b,
                                             "bn_running_stats",
                                             DataType::FLOAT,
                                             DataType::FLOAT,
                                             DataType::FLOAT,
                                             &tensors,
                                             &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto xRecipe = FillRecipe::free(-2.0f, 2.0f);
    const auto prevMeanRecipe = FillRecipe::free(-3.0f, 3.0f);
    const auto prevVarRecipe = FillRecipe::free(0.5f, 4.0f);
    const auto xM = tol::recipeMoments(xRecipe);
    const auto prevMeanM = tol::recipeMoments(prevMeanRecipe);
    const auto prevVarM = tol::recipeMoments(prevVarRecipe);
    const auto unitM = freeUnitMoments();

    const tol::InputMomentsLookup exactLookup
        = [&](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 0)
        {
            return xM;
        }
        if(uid == 7)
        {
            return prevMeanM;
        }
        if(uid == 8)
        {
            return prevVarM;
        }
        return unitM;
    };

    // 1. Dispatcher matches SDK calculateBatchnormTrainingOutputTolerance for NEXT_RUNNING_MEAN
    // and NEXT_RUNNING_VARIANCE using prev_running_mean, prev_running_variance, and momentum.
    const auto baseBuf = buildTrainWithMomentum(0.1);
    const fb::GraphWrapper baseWrapper(baseBuf.data(), baseBuf.size());
    tol::DynamicToleranceDispatcher baseDisp(baseWrapper, exactLookup, nullptr, "");
    const auto nextMeanTol = baseDisp.toleranceFor(10, DataType::FLOAT);
    const auto nextVarTol = baseDisp.toleranceFor(11, DataType::FLOAT);
    const auto baseInvVarTol = baseDisp.toleranceFor(6, DataType::FLOAT);
    ASSERT_TRUE(nextMeanTol.has_value());
    ASSERT_TRUE(nextVarTol.has_value());
    ASSERT_TRUE(baseInvVarTol.has_value());

    bn_sdk::BatchnormTrainingToleranceParams expectedMeanParams;
    expectedMeanParams.kind = bn_sdk::BatchnormOutputKind::NEXT_RUNNING_MEAN;
    expectedMeanParams.nhw = 128;
    expectedMeanParams.rmsX = std::sqrt(xM.meanSquare);
    expectedMeanParams.varX = xM.variance;
    expectedMeanParams.rmsScale = std::sqrt(unitM.meanSquare);
    expectedMeanParams.rmsBias = std::sqrt(unitM.meanSquare);
    expectedMeanParams.epsilonBn = static_cast<double>(1e-5f);
    expectedMeanParams.momentum = static_cast<double>(0.1f);
    expectedMeanParams.rmsPrevRunningMean = std::sqrt(prevMeanM.meanSquare);
    const auto sdkNextMean
        = bn_sdk::calculateBatchnormTrainingOutputTolerance<float>(expectedMeanParams);
    EXPECT_DOUBLE_EQ(nextMeanTol->atol, sdkNextMean.atol);
    EXPECT_DOUBLE_EQ(nextMeanTol->rtol, sdkNextMean.rtol);

    bn_sdk::BatchnormTrainingToleranceParams expectedVarParams = expectedMeanParams;
    expectedVarParams.kind = bn_sdk::BatchnormOutputKind::NEXT_RUNNING_VARIANCE;
    expectedVarParams.rmsPrevRunningMean = 0.0;
    expectedVarParams.rmsPrevRunningVariance = std::sqrt(prevVarM.meanSquare);
    const auto sdkNextVar
        = bn_sdk::calculateBatchnormTrainingOutputTolerance<float>(expectedVarParams);
    EXPECT_DOUBLE_EQ(nextVarTol->atol, sdkNextVar.atol);
    EXPECT_DOUBLE_EQ(nextVarTol->rtol, sdkNextVar.rtol);

    // 2. Scaling X to [-100, 100] widens NEXT_RUNNING_VARIANCE dramatically while shrinking INV_VARIANCE.
    const tol::InputMomentsLookup bigXLookup
        = [&](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 0)
        {
            return tol::recipeMoments(FillRecipe::free(-100.0f, 100.0f));
        }
        return exactLookup(uid);
    };
    tol::DynamicToleranceDispatcher bigXDisp(baseWrapper, bigXLookup, nullptr, "");
    const auto bigXNextVar = bigXDisp.toleranceFor(11, DataType::FLOAT);
    const auto bigXInvVar = bigXDisp.toleranceFor(6, DataType::FLOAT);
    ASSERT_TRUE(bigXNextVar.has_value());
    ASSERT_TRUE(bigXInvVar.has_value());
    EXPECT_GT(bigXNextVar->atol, nextVarTol->atol * 100.0);
    EXPECT_LT(bigXInvVar->atol, baseInvVarTol->atol);

    // 3. Large prev_running_mean / prev_running_variance widens NEXT_RUNNING_MEAN / NEXT_RUNNING_VARIANCE
    // even when momentum is small.
    const auto smallMomBuf = buildTrainWithMomentum(0.01);
    const fb::GraphWrapper smallMomWrapper(smallMomBuf.data(), smallMomBuf.size());
    const tol::InputMomentsLookup largePrevLookup
        = [&](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 7)
        {
            return tol::recipeMoments(FillRecipe::free(-100.0f, 100.0f));
        }
        if(uid == 8)
        {
            return tol::recipeMoments(FillRecipe::free(100.0f, 200.0f));
        }
        return exactLookup(uid);
    };
    tol::DynamicToleranceDispatcher smallMomBaseDisp(smallMomWrapper, exactLookup, nullptr, "");
    tol::DynamicToleranceDispatcher smallMomLargePrevDisp(
        smallMomWrapper, largePrevLookup, nullptr, "");
    EXPECT_GT(smallMomLargePrevDisp.toleranceFor(10, DataType::FLOAT)->atol,
              smallMomBaseDisp.toleranceFor(10, DataType::FLOAT)->atol);
    EXPECT_GT(smallMomLargePrevDisp.toleranceFor(11, DataType::FLOAT)->atol,
              smallMomBaseDisp.toleranceFor(11, DataType::FLOAT)->atol);

    // 4. Non-finite prev_running_mean / prev_running_variance or invalid momentum -> nullopt.
    const tol::InputMoments nonFiniteM{
        1.0, 1.0, false, 0.0, 1.0, 0.0, std::numeric_limits<double>::infinity()};
    const tol::InputMomentsLookup badPrevMeanLookup
        = [&](int64_t uid) -> std::optional<tol::InputMoments> {
        return (uid == 7) ? nonFiniteM : exactLookup(uid);
    };
    const tol::InputMomentsLookup badPrevVarLookup
        = [&](int64_t uid) -> std::optional<tol::InputMoments> {
        return (uid == 8) ? nonFiniteM : exactLookup(uid);
    };
    tol::DynamicToleranceDispatcher badPrevMeanDisp(baseWrapper, badPrevMeanLookup, nullptr, "");
    tol::DynamicToleranceDispatcher badPrevVarDisp(baseWrapper, badPrevVarLookup, nullptr, "");
    EXPECT_FALSE(badPrevMeanDisp.toleranceFor(10, DataType::FLOAT).has_value());
    EXPECT_FALSE(badPrevVarDisp.toleranceFor(11, DataType::FLOAT).has_value());

    for(const double badMomentum : {-0.1, 1.5, std::numeric_limits<double>::quiet_NaN()})
    {
        const auto badMomBuf = buildTrainWithMomentum(badMomentum);
        const fb::GraphWrapper badMomWrapper(badMomBuf.data(), badMomBuf.size());
        tol::DynamicToleranceDispatcher badMomDisp(badMomWrapper, exactLookup, nullptr, "");
        EXPECT_FALSE(badMomDisp.toleranceFor(10, DataType::FLOAT).has_value());
        EXPECT_FALSE(badMomDisp.toleranceFor(11, DataType::FLOAT).has_value());
    }
}

TEST(TestNormDynamicTolerance, NormOutputTolerancePropagatesInvalidArgumentAndOverflow)
{
    // BatchNorm Inference
    bn_sdk::BatchnormInferenceToleranceParams badBnInf;
    badBnInf.rmsX = -1.0;
    EXPECT_THROW(tol::batchnormOutputTolerance(badBnInf, DataType::FLOAT), std::invalid_argument);
    bn_sdk::BatchnormInferenceToleranceParams hugeBnInf;
    hugeBnInf.rmsX = 1.0;
    hugeBnInf.rmsScale = 1e15;
    EXPECT_THROW(tol::batchnormOutputTolerance(hugeBnInf, DataType::HALF), std::overflow_error);

    // BatchNorm Training
    bn_sdk::BatchnormTrainingToleranceParams badBnTrain;
    badBnTrain.nhw = 0;
    EXPECT_THROW(tol::batchnormOutputTolerance(badBnTrain, DataType::FLOAT), std::invalid_argument);
    bn_sdk::BatchnormTrainingToleranceParams badMomTrain;
    badMomTrain.momentum = 1.5;
    EXPECT_THROW(tol::batchnormOutputTolerance(badMomTrain, DataType::FLOAT),
                 std::invalid_argument);
    bn_sdk::BatchnormTrainingToleranceParams hugeBnTrain;
    hugeBnTrain.nhw = 64;
    hugeBnTrain.rmsScale = 1e15;
    EXPECT_THROW(tol::batchnormOutputTolerance(hugeBnTrain, DataType::HALF), std::overflow_error);

    // BatchNorm Backward
    bn_sdk::BatchnormBackwardToleranceParams badBnBwd;
    badBnBwd.nhw = 0;
    EXPECT_THROW(tol::batchnormOutputTolerance(badBnBwd, DataType::FLOAT), std::invalid_argument);
    bn_sdk::BatchnormBackwardToleranceParams hugeBnBwd;
    hugeBnBwd.nhw = 64;
    hugeBnBwd.rmsDy = 1e15;
    EXPECT_THROW(tol::batchnormOutputTolerance(hugeBnBwd, DataType::HALF), std::overflow_error);

    // LayerNorm Forward & Backward
    ln_sdk::LayernormFwdToleranceParams badLnFwd;
    badLnFwd.normalizedSize = 0;
    EXPECT_THROW(tol::layernormOutputTolerance(badLnFwd, DataType::FLOAT), std::invalid_argument);
    ln_sdk::LayernormFwdToleranceParams hugeLnFwd;
    hugeLnFwd.normalizedSize = 64;
    hugeLnFwd.rmsScale = 1e15;
    EXPECT_THROW(tol::layernormOutputTolerance(hugeLnFwd, DataType::HALF), std::overflow_error);

    ln_sdk::LayernormBwdToleranceParams badLnBwd;
    badLnBwd.outerSize = 0;
    EXPECT_THROW(tol::layernormOutputTolerance(badLnBwd, DataType::FLOAT), std::invalid_argument);
    ln_sdk::LayernormBwdToleranceParams hugeLnBwd;
    hugeLnBwd.normalizedSize = 64;
    hugeLnBwd.outerSize = 16;
    hugeLnBwd.rmsDy = 1e15;
    EXPECT_THROW(tol::layernormOutputTolerance(hugeLnBwd, DataType::HALF), std::overflow_error);

    // RMSNorm Forward & Backward
    rms_sdk::RMSNormFwdToleranceParams badRmsFwd;
    badRmsFwd.normalizedSize = 0;
    EXPECT_THROW(tol::rmsnormOutputTolerance(badRmsFwd, DataType::FLOAT), std::invalid_argument);
    rms_sdk::RMSNormFwdToleranceParams hugeRmsFwd;
    hugeRmsFwd.normalizedSize = 64;
    hugeRmsFwd.rmsScale = 1e15;
    EXPECT_THROW(tol::rmsnormOutputTolerance(hugeRmsFwd, DataType::HALF), std::overflow_error);

    rms_sdk::RMSNormBwdToleranceParams badRmsBwd;
    badRmsBwd.outerSize = 0;
    EXPECT_THROW(tol::rmsnormOutputTolerance(badRmsBwd, DataType::FLOAT), std::invalid_argument);
    rms_sdk::RMSNormBwdToleranceParams hugeRmsBwd;
    hugeRmsBwd.normalizedSize = 64;
    hugeRmsBwd.outerSize = 16;
    hugeRmsBwd.rmsDy = 1e15;
    EXPECT_THROW(tol::rmsnormOutputTolerance(hugeRmsBwd, DataType::HALF), std::overflow_error);
}

// NOLINTEND(readability-identifier-naming)
