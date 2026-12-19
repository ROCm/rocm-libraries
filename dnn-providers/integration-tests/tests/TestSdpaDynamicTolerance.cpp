// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesSdpa.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "BundleFixtureFiles.hpp"
#include "HarnessTestSupport.hpp"
#include "ScalarTestUtils.hpp"
#include "harness/TestSettings.hpp"
#include "harness/ValidationSite.hpp"
#include "harness/bundle/IntegrationBundleVerificationHarness.hpp"
#include "harness/bundle/OutputComparison.hpp"
#include "harness/input-init/FillRecipe.hpp"
#include "harness/tolerance/DynamicToleranceCommon.hpp"
#include "harness/tolerance/DynamicToleranceDispatcher.hpp"
#include "harness/tolerance/ReferenceMaxAbs.hpp"
#include "harness/tolerance/SdpaDynamicTolerance.hpp"

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

using namespace hipdnn_flatbuffers_sdk::data_objects;
namespace fb = hipdnn_flatbuffers_sdk::flatbuffer_utilities;
namespace tol = hipdnn_integration_tests::tolerance;
namespace bundle = hipdnn_integration_tests::bundle;
namespace sdk = hipdnn_test_sdk::utilities::sdpa;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_integration_tests::FillRecipe;
using hipdnn_integration_tests::TestSettings;
using hipdnn_integration_tests::ValidationSite;
using hipdnn_integration_tests::test_utils::createScalarTensorAttributes;
using hipdnn_test_sdk::utilities::claimScratchDirectory;

namespace
{

tol::InputMoments freeUnitMoments()
{
    return tol::recipeMoments(FillRecipe::free(-1.0f, 1.0f));
}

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

flatbuffers::DetachedBuffer
    buildSdpaFwdGraph(DataType ioType,
                      DataType computeType,
                      const std::vector<int64_t>& qDims,
                      const std::vector<int64_t>& kDims,
                      const std::vector<int64_t>& vDims,
                      const std::vector<int64_t>& oDims,
                      flatbuffers::Optional<float> attnScaleValue = flatbuffers::nullopt,
                      bool withStats = false,
                      bool withMax = false,
                      bool withSumExp = false,
                      bool causalMask = false,
                      bool causalBottomRight = false,
                      flatbuffers::Optional<int64_t> leftBound = flatbuffers::nullopt,
                      flatbuffers::Optional<int64_t> rightBound = flatbuffers::nullopt,
                      DiagonalAlignment alignment = DiagonalAlignment::TOP_LEFT)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> ones = {1, 1, 1, 1};
    const std::vector<int64_t> statsDims = {qDims[0], qDims[1], qDims[2], 1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "q", ioType, &ones, &qDims, false),
        CreateTensorAttributesDirect(b, 1, "k", ioType, &ones, &kDims, false),
        CreateTensorAttributesDirect(b, 2, "v", ioType, &ones, &vDims, false),
        CreateTensorAttributesDirect(b, 3, "o", ioType, &ones, &oDims, false),
    };
    if(withStats)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 4, "stats", DataType::FLOAT, &ones, &statsDims, false));
    }
    if(withMax)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 5, "max", DataType::FLOAT, &ones, &statsDims, false));
    }
    if(withSumExp)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, 6, "sum_exp", DataType::FLOAT, &ones, &statsDims, false));
    }

    const auto sdpa = CreateSdpaAttributes(
        b,
        0,
        1,
        2,
        3,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        withStats ? flatbuffers::Optional<int64_t>(4) : flatbuffers::nullopt,
        withMax ? flatbuffers::Optional<int64_t>(5) : flatbuffers::nullopt,
        withSumExp ? flatbuffers::Optional<int64_t>(6) : flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        withStats ? flatbuffers::Optional<bool>(true) : flatbuffers::nullopt,
        false,
        false,
        causalMask,
        causalBottomRight,
        flatbuffers::nullopt,
        attnScaleValue,
        leftBound,
        rightBound,
        flatbuffers::nullopt,
        alignment);

    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(b, "sdpa_fwd", computeType, NodeAttributes::SdpaAttributes, sdpa.Union()),
    };
    const auto graph
        = CreateGraphDirect(b, "sdpa_fwd", computeType, ioType, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

flatbuffers::DetachedBuffer
    buildSdpaBwdGraph(DataType ioType,
                      DataType computeType,
                      int64_t batch,
                      int64_t hq,
                      int64_t hkv,
                      int64_t sq,
                      int64_t skv,
                      int64_t dqk,
                      int64_t dv,
                      flatbuffers::Optional<float> attnScaleValue = flatbuffers::nullopt,
                      bool causalMask = false,
                      std::optional<std::vector<int64_t>> dBiasDims = std::nullopt,
                      bool withDSink = false)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> ones = {1, 1, 1, 1};
    const std::vector<int64_t> qDims = {batch, hq, sq, dqk};
    const std::vector<int64_t> kDims = {batch, hkv, skv, dqk};
    const std::vector<int64_t> vDims = {batch, hkv, skv, dv};
    const std::vector<int64_t> oDims = {batch, hq, sq, dv};
    const std::vector<int64_t> statsDims = {batch, hq, sq, 1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        CreateTensorAttributesDirect(b, 0, "q", ioType, &ones, &qDims, false),
        CreateTensorAttributesDirect(b, 1, "k", ioType, &ones, &kDims, false),
        CreateTensorAttributesDirect(b, 2, "v", ioType, &ones, &vDims, false),
        CreateTensorAttributesDirect(b, 3, "o", ioType, &ones, &oDims, false),
        CreateTensorAttributesDirect(b, 4, "do", ioType, &ones, &oDims, false),
        CreateTensorAttributesDirect(b, 5, "stats", DataType::FLOAT, &ones, &statsDims, false),
        CreateTensorAttributesDirect(b, 6, "dq", ioType, &ones, &qDims, false),
        CreateTensorAttributesDirect(b, 7, "dk", ioType, &ones, &kDims, false),
        CreateTensorAttributesDirect(b, 8, "dv", ioType, &ones, &vDims, false),
    };
    if(dBiasDims.has_value())
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 9, "dbias", ioType, &ones, &(*dBiasDims), false));
    }
    if(withDSink)
    {
        const std::vector<int64_t> sinkDims = {1, hq, 1, 1};
        tensors.push_back(
            CreateTensorAttributesDirect(b, 10, "sink", DataType::FLOAT, &ones, &sinkDims, false));
        tensors.push_back(
            CreateTensorAttributesDirect(b, 11, "dsink", DataType::FLOAT, &ones, &sinkDims, false));
    }

    const auto bwd = CreateSdpaBackwardAttributes(
        b,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        dBiasDims ? flatbuffers::Optional<int64_t>(9) : flatbuffers::nullopt,
        false,
        false,
        causalMask,
        false,
        flatbuffers::nullopt,
        attnScaleValue,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        DiagonalAlignment::TOP_LEFT,
        withDSink ? flatbuffers::Optional<int64_t>(10) : flatbuffers::nullopt,
        withDSink ? flatbuffers::Optional<int64_t>(11) : flatbuffers::nullopt);

    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(
            b, "sdpa_bwd", computeType, NodeAttributes::SdpaBackwardAttributes, bwd.Union()),
    };
    const auto graph
        = CreateGraphDirect(b, "sdpa_bwd", computeType, ioType, ioType, &tensors, &nodes);
    b.Finish(graph);
    return b.Release();
}

} // namespace

TEST(TestSdpaDynamicTolerance, ForwardOutputsAndAbsentScaleDefaultToOne)
{
    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    const std::vector<int64_t> qDims = {2, 4, 32, 64};
    const std::vector<int64_t> kvDims = {2, 2, 64, 64};

    // Absent attn_scale_value and absent scale_tensor_uid -> scale = 1.0 (not 1 / sqrt(D)).
    const auto absentScaleBuf = buildSdpaFwdGraph(DataType::BFLOAT16,
                                                  DataType::FLOAT,
                                                  qDims,
                                                  kvDims,
                                                  kvDims,
                                                  qDims,
                                                  flatbuffers::nullopt,
                                                  true,
                                                  true,
                                                  true);
    const fb::GraphWrapper absentWrapper(absentScaleBuf.data(), absentScaleBuf.size());
    tol::DynamicToleranceDispatcher absentDisp(absentWrapper, lookup, nullptr, "");

    const double rms = std::sqrt(1.0 / 3.0);
    const double sigmaSOne = 1.0 * std::sqrt(64.0) * rms * rms;
    const sdk::SdpaFwdToleranceParams expectedO{
        sdk::SdpaOutputKind::O, 64, 64.0, sigmaSOne, rms, false, std::nullopt};
    const auto sdkO = sdk::calculateSdpaFwdOutputTolerance<bfloat16>(expectedO);
    const auto gotO = absentDisp.toleranceFor(3, DataType::BFLOAT16);
    ASSERT_TRUE(gotO.has_value());
    EXPECT_DOUBLE_EQ(gotO->atol, sdkO.atol);
    EXPECT_DOUBLE_EQ(gotO->rtol, sdkO.rtol);

    // Explicit 1/sqrt(D) scale gives a distinct tolerance from absent scale (= 1.0).
    const auto invSqrtDBuf = buildSdpaFwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, qDims, kvDims, kvDims, qDims, 1.0f / std::sqrt(64.0f));
    const fb::GraphWrapper invSqrtDWrapper(invSqrtDBuf.data(), invSqrtDBuf.size());
    tol::DynamicToleranceDispatcher invSqrtDDisp(invSqrtDWrapper, lookup, nullptr, "");
    const auto gotInvSqrtDO = invSqrtDDisp.toleranceFor(3, DataType::BFLOAT16);
    ASSERT_TRUE(gotInvSqrtDO.has_value());
    EXPECT_NE(gotInvSqrtDO->atol, gotO->atol);

    // Stats, Max, and SumExp outputs all match their SDK formulas.
    const auto gotStats = absentDisp.toleranceFor(4, DataType::FLOAT);
    const auto gotMax = absentDisp.toleranceFor(5, DataType::FLOAT);
    const auto gotSumExp = absentDisp.toleranceFor(6, DataType::FLOAT);
    ASSERT_TRUE(gotStats.has_value());
    ASSERT_TRUE(gotMax.has_value());
    ASSERT_TRUE(gotSumExp.has_value());

    const auto sdkStats = sdk::calculateSdpaFwdOutputTolerance<float>(
        {sdk::SdpaOutputKind::STATS, 64, 64.0, sigmaSOne, rms, false, std::nullopt});
    const auto sdkMax = sdk::calculateSdpaFwdOutputTolerance<float>(
        {sdk::SdpaOutputKind::MAX, 64, 64.0, sigmaSOne, rms, false, std::nullopt});
    const auto sdkSumExp = sdk::calculateSdpaFwdOutputTolerance<float>(
        {sdk::SdpaOutputKind::SUM_EXP, 64, 64.0, sigmaSOne, rms, false, std::nullopt});
    EXPECT_DOUBLE_EQ(gotStats->atol, sdkStats.atol);
    EXPECT_DOUBLE_EQ(gotStats->rtol, sdkStats.rtol);
    EXPECT_DOUBLE_EQ(gotMax->atol, sdkMax.atol);
    EXPECT_DOUBLE_EQ(gotMax->rtol, sdkMax.rtol);
    EXPECT_DOUBLE_EQ(gotSumExp->atol, sdkSumExp.atol);
    EXPECT_DOUBLE_EQ(gotSumExp->rtol, sdkSumExp.rtol);

    // Non-FLOAT node.compute_data_type (HALF / BFLOAT16) is STILL modeled, never rejected.
    for(const auto computeType : {DataType::HALF, DataType::BFLOAT16})
    {
        const auto nonFloatComputeBuf
            = buildSdpaFwdGraph(DataType::BFLOAT16, computeType, qDims, kvDims, kvDims, qDims);
        const fb::GraphWrapper nonFloatWrapper(nonFloatComputeBuf.data(),
                                               nonFloatComputeBuf.size());
        tol::DynamicToleranceDispatcher nonFloatDisp(nonFloatWrapper, lookup, nullptr, "");
        const auto nonFloatTol = nonFloatDisp.toleranceFor(3, DataType::BFLOAT16);
        ASSERT_TRUE(nonFloatTol.has_value());
        EXPECT_DOUBLE_EQ(nonFloatTol->atol, sdkO.atol);
        EXPECT_DOUBLE_EQ(nonFloatTol->rtol, sdkO.rtol);
    }
}

TEST(TestSdpaDynamicTolerance, ForwardBakedAndRuntimeScalesFp8InputsAndSem024)
{
    const auto buildFp8InputGraph = [](int64_t skv, bool withScaleS, bool withAmax) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<int64_t> qDims = {1, 2, 16, 64};
        const std::vector<int64_t> kvDims = {1, 2, skv, 64};
        const std::vector<int64_t> scalarDims = {1, 1, 1, 1};
        const std::vector<int64_t> scalarStrides = {1, 1, 1, 1};

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "q", DataType::FP8_E4M3, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 1, "k", DataType::FP8_E4M3, &ones, &kvDims, false),
            CreateTensorAttributesDirect(b, 2, "v", DataType::FP8_E4M3, &ones, &kvDims, false),
            CreateTensorAttributesDirect(b, 3, "o", DataType::BFLOAT16, &ones, &qDims, false),
            // Baked descale_q = 0.5, descale_k = 0.25 (is_runtime_pass_by_value = false)
            CreateTensorAttributesDirect(b,
                                         10,
                                         "descale_q",
                                         DataType::FLOAT,
                                         &scalarStrides,
                                         &scalarDims,
                                         false,
                                         TensorValue::Float32Value,
                                         b.CreateStruct(Float32Value(0.5f)).Union(),
                                         false),
            CreateTensorAttributesDirect(b,
                                         11,
                                         "descale_k",
                                         DataType::FLOAT,
                                         &scalarStrides,
                                         &scalarDims,
                                         false,
                                         TensorValue::Float32Value,
                                         b.CreateStruct(Float32Value(0.25f)).Union(),
                                         false),
            // Runtime pass-by-value descale_v and scale_o: placeholder baked values must be
            // ignored in favor of momentsFor(uid).
            CreateTensorAttributesDirect(b,
                                         12,
                                         "descale_v",
                                         DataType::FLOAT,
                                         &scalarStrides,
                                         &scalarDims,
                                         false,
                                         TensorValue::Float32Value,
                                         b.CreateStruct(Float32Value(999.0f)).Union(),
                                         true),
            CreateTensorAttributesDirect(b,
                                         13,
                                         "scale_o",
                                         DataType::FLOAT,
                                         &scalarStrides,
                                         &scalarDims,
                                         false,
                                         TensorValue::Float32Value,
                                         b.CreateStruct(Float32Value(888.0f)).Union(),
                                         true),
        };
        if(withScaleS)
        {
            tensors.push_back(
                CreateTensorAttributesDirect(b,
                                             14,
                                             "scale_s",
                                             DataType::FLOAT,
                                             &scalarStrides,
                                             &scalarDims,
                                             false,
                                             TensorValue::Float32Value,
                                             b.CreateStruct(Float32Value(1.0f)).Union(),
                                             false));
        }
        if(withAmax)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, 15, "amax_s", DataType::FLOAT, &scalarStrides, &scalarDims, false));
            tensors.push_back(CreateTensorAttributesDirect(
                b, 16, "amax_o", DataType::FLOAT, &scalarStrides, &scalarDims, false));
        }

        const auto sdpa = CreateSdpaAttributes(
            b,
            0,
            1,
            2,
            3,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::Optional<int64_t>(10),
            flatbuffers::Optional<int64_t>(11),
            flatbuffers::Optional<int64_t>(12),
            flatbuffers::nullopt,
            withScaleS ? flatbuffers::Optional<int64_t>(14) : flatbuffers::nullopt,
            flatbuffers::Optional<int64_t>(13),
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            withAmax ? flatbuffers::Optional<int64_t>(15) : flatbuffers::nullopt,
            withAmax ? flatbuffers::Optional<int64_t>(16) : flatbuffers::nullopt,
            flatbuffers::nullopt,
            false,
            false,
            false,
            false,
            flatbuffers::nullopt,
            0.125f);

        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "sdpa_fp8_in", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()),
        };
        const auto graph = CreateGraphDirect(b,
                                             "sdpa_fp8_in",
                                             DataType::FLOAT,
                                             DataType::FP8_E4M3,
                                             DataType::BFLOAT16,
                                             &tensors,
                                             &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const tol::InputMomentsLookup lookup = [](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 12)
        {
            return tol::recipeMoments(FillRecipe::fixed(2.0f));
        }
        if(uid == 13)
        {
            return tol::recipeMoments(FillRecipe::fixed(0.75f));
        }
        return freeUnitMoments();
    };

    // Skv = 64 <= 128 with scale_s: adds exact 0.0625 * rmsV_eff FP8 P-quantization term.
    const auto withScaleSBuf = buildFp8InputGraph(64, true, true);
    const auto noScaleSBuf = buildFp8InputGraph(64, false, false);
    const fb::GraphWrapper withScaleSWrapper(withScaleSBuf.data(), withScaleSBuf.size());
    const fb::GraphWrapper noScaleSWrapper(noScaleSBuf.data(), noScaleSBuf.size());

    tol::DynamicToleranceDispatcher withScaleSDisp(withScaleSWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher noScaleSDisp(noScaleSWrapper, lookup, nullptr, "");
    const auto withScaleSTol = withScaleSDisp.toleranceFor(3, DataType::BFLOAT16);
    const auto noScaleSTol = noScaleSDisp.toleranceFor(3, DataType::BFLOAT16);
    ASSERT_TRUE(withScaleSTol.has_value());
    ASSERT_TRUE(noScaleSTol.has_value());

    const double rms = std::sqrt(1.0 / 3.0);
    const double rmsVEff = 2.0 * rms * 0.75;
    const double sigmaS = 0.125 * std::sqrt(64.0) * (0.5 * rms) * (0.25 * rms);
    const auto expectedNoScaleS = sdk::calculateSdpaFwdOutputTolerance<bfloat16>(
        {sdk::SdpaOutputKind::O, 64, 64.0, sigmaS, rmsVEff, false, std::nullopt});
    const auto expectedWithScaleS = sdk::calculateSdpaFwdOutputTolerance<bfloat16>(
        {sdk::SdpaOutputKind::O, 64, 64.0, sigmaS, rmsVEff, true, std::nullopt});
    EXPECT_DOUBLE_EQ(noScaleSTol->atol, expectedNoScaleS.atol);
    EXPECT_DOUBLE_EQ(withScaleSTol->atol, expectedWithScaleS.atol);
    EXPECT_NEAR(withScaleSTol->atol - noScaleSTol->atol, 0.0625 * rmsVEff, 1e-12);

    // Amax_S (uid=15) and Amax_O (uid=16) return nullopt.
    EXPECT_FALSE(withScaleSDisp.toleranceFor(15, DataType::FLOAT).has_value());
    EXPECT_FALSE(withScaleSDisp.toleranceFor(16, DataType::FLOAT).has_value());

    // SEM-024: scale_s with Skv > 128 returns nullopt.
    const auto sem024Buf = buildFp8InputGraph(129, true, false);
    const fb::GraphWrapper sem024Wrapper(sem024Buf.data(), sem024Buf.size());
    tol::DynamicToleranceDispatcher sem024Disp(sem024Wrapper, lookup, nullptr, "");
    EXPECT_FALSE(sem024Disp.toleranceFor(3, DataType::BFLOAT16).has_value());
}

TEST(TestSdpaDynamicTolerance, ForwardCausalSlidingWindowAndPagedEffectiveSeqKv)
{
    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    const std::vector<int64_t> qDims = {1, 2, 16, 64};
    const std::vector<int64_t> kvDims = {1, 2, 128, 64};

    // Unmasked -> effectiveSeqKv = 128.
    const auto unmaskedBuf
        = buildSdpaFwdGraph(DataType::FLOAT, DataType::FLOAT, qDims, kvDims, kvDims, qDims, 0.125f);
    // Top-left causal (Sq = 16 < Skv = 128) -> effectiveSeqKv = 16.
    const auto topLeftBuf = buildSdpaFwdGraph(DataType::FLOAT,
                                              DataType::FLOAT,
                                              qDims,
                                              kvDims,
                                              kvDims,
                                              qDims,
                                              0.125f,
                                              false,
                                              false,
                                              false,
                                              true,
                                              false);
    // Bottom-right causal (Sq = 16 < Skv = 128) -> effectiveSeqKv = 128.
    const auto bottomRightBuf = buildSdpaFwdGraph(DataType::FLOAT,
                                                  DataType::FLOAT,
                                                  qDims,
                                                  kvDims,
                                                  kvDims,
                                                  qDims,
                                                  0.125f,
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  true);
    // Sliding window (left_bound = 8, right_bound = 4) -> effectiveSeqKv = 12.
    const auto windowBuf = buildSdpaFwdGraph(DataType::FLOAT,
                                             DataType::FLOAT,
                                             qDims,
                                             kvDims,
                                             kvDims,
                                             qDims,
                                             0.125f,
                                             false,
                                             false,
                                             false,
                                             false,
                                             false,
                                             8,
                                             4,
                                             DiagonalAlignment::BOTTOM_RIGHT);

    const fb::GraphWrapper unmaskedWrapper(unmaskedBuf.data(), unmaskedBuf.size());
    const fb::GraphWrapper topLeftWrapper(topLeftBuf.data(), topLeftBuf.size());
    const fb::GraphWrapper bottomRightWrapper(bottomRightBuf.data(), bottomRightBuf.size());
    const fb::GraphWrapper windowWrapper(windowBuf.data(), windowBuf.size());

    const auto unmaskedScale = tol::sdpaErrorScale(unmaskedWrapper, lookup, 3);
    const auto topLeftScale = tol::sdpaErrorScale(topLeftWrapper, lookup, 3);
    const auto bottomRightScale = tol::sdpaErrorScale(bottomRightWrapper, lookup, 3);
    const auto windowScale = tol::sdpaErrorScale(windowWrapper, lookup, 3);
    ASSERT_TRUE(unmaskedScale.has_value());
    ASSERT_TRUE(topLeftScale.has_value());
    ASSERT_TRUE(bottomRightScale.has_value());
    ASSERT_TRUE(windowScale.has_value());

    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*unmaskedScale).effectiveSeqKv, 128.0);
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*topLeftScale).effectiveSeqKv, 16.0);
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*bottomRightScale).effectiveSeqKv,
                     128.0);
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*windowScale).effectiveSeqKv, 12.0);

    // Paged KV: kDims[2] = block_size = 16, tableDims = {2, 1, 8, 1} -> capacity = 128.
    // With max_seq_len_kv = 100 -> effectiveSeqKv = 100 (not 16!).
    const auto buildPagedGraph = [&](flatbuffers::Optional<int32_t> maxSeqLenKv) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<int64_t> pagedQDims = {2, 4, 32, 64};
        const std::vector<int64_t> containerDims = {16, 2, 16, 64};
        const std::vector<int64_t> tableDims = {2, 1, 8, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "q", DataType::BFLOAT16, &ones, &pagedQDims, false),
            CreateTensorAttributesDirect(
                b, 1, "k_cache", DataType::BFLOAT16, &ones, &containerDims, false),
            CreateTensorAttributesDirect(
                b, 2, "v_cache", DataType::BFLOAT16, &ones, &containerDims, false),
            CreateTensorAttributesDirect(b, 3, "o", DataType::BFLOAT16, &ones, &pagedQDims, false),
            CreateTensorAttributesDirect(b, 4, "pt_k", DataType::INT32, &ones, &tableDims, false),
            CreateTensorAttributesDirect(b, 5, "pt_v", DataType::INT32, &ones, &tableDims, false),
        };
        const auto sdpa = CreateSdpaAttributes(b,
                                               0,
                                               1,
                                               2,
                                               3,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::Optional<int64_t>(4),
                                               flatbuffers::Optional<int64_t>(5),
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               false,
                                               false,
                                               false,
                                               false,
                                               flatbuffers::nullopt,
                                               0.125f,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               maxSeqLenKv);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "sdpa_paged", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()),
        };
        const auto graph = CreateGraphDirect(b,
                                             "sdpa_paged",
                                             DataType::FLOAT,
                                             DataType::BFLOAT16,
                                             DataType::BFLOAT16,
                                             &tensors,
                                             &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto pagedBoundedBuf = buildPagedGraph(100);
    const auto pagedFullBuf = buildPagedGraph(flatbuffers::nullopt);
    const fb::GraphWrapper pagedBoundedWrapper(pagedBoundedBuf.data(), pagedBoundedBuf.size());
    const fb::GraphWrapper pagedFullWrapper(pagedFullBuf.data(), pagedFullBuf.size());

    const auto pagedBoundedScale = tol::sdpaErrorScale(pagedBoundedWrapper, lookup, 3);
    const auto pagedFullScale = tol::sdpaErrorScale(pagedFullWrapper, lookup, 3);
    ASSERT_TRUE(pagedBoundedScale.has_value());
    ASSERT_TRUE(pagedFullScale.has_value());
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*pagedBoundedScale).effectiveSeqKv,
                     100.0);
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*pagedFullScale).effectiveSeqKv, 128.0);
}

TEST(TestSdpaDynamicTolerance, BackwardOutputsBroadcastBiasSinkAndSingleKeyCancellation)
{
    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };
    const double rms = std::sqrt(1.0 / 3.0);

    // Unmasked backward with GQA, broadcast dBias [1, 1, Sq, Skv] vs full [B, Hq, Sq, Skv], dSink.
    const auto bwdBroadcastBuf = buildSdpaBwdGraph(DataType::BFLOAT16,
                                                   DataType::FLOAT,
                                                   2,
                                                   4,
                                                   2,
                                                   32,
                                                   64,
                                                   64,
                                                   64,
                                                   flatbuffers::nullopt,
                                                   false,
                                                   std::vector<int64_t>{1, 1, 32, 64},
                                                   true);
    const auto bwdFullBiasBuf = buildSdpaBwdGraph(DataType::BFLOAT16,
                                                  DataType::FLOAT,
                                                  2,
                                                  4,
                                                  2,
                                                  32,
                                                  64,
                                                  64,
                                                  64,
                                                  flatbuffers::nullopt,
                                                  false,
                                                  std::vector<int64_t>{2, 4, 32, 64},
                                                  false);
    const fb::GraphWrapper bwdBroadcastWrapper(bwdBroadcastBuf.data(), bwdBroadcastBuf.size());
    const fb::GraphWrapper bwdFullBiasWrapper(bwdFullBiasBuf.data(), bwdFullBiasBuf.size());

    tol::DynamicToleranceDispatcher broadcastDisp(bwdBroadcastWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher fullBiasDisp(bwdFullBiasWrapper, lookup, nullptr, "");

    for(const auto& [uid, kind, type] :
        std::vector<std::tuple<int64_t, sdk::SdpaBwdOutputKind, DataType>>{
            {6, sdk::SdpaBwdOutputKind::DQ, DataType::BFLOAT16},
            {7, sdk::SdpaBwdOutputKind::DK, DataType::BFLOAT16},
            {8, sdk::SdpaBwdOutputKind::DV, DataType::BFLOAT16},
            {11, sdk::SdpaBwdOutputKind::DSINK, DataType::FLOAT},
        })
    {
        const auto got = broadcastDisp.toleranceFor(uid, type);
        ASSERT_TRUE(got.has_value());
        const sdk::SdpaBwdToleranceParams expected{
            kind, 32, 64, 64, 64, 2, 2, 1, 1.0, rms, rms, rms, rms, false, std::nullopt};
        const auto sdkTol = (type == DataType::BFLOAT16)
                                ? sdk::calculateSdpaBwdOutputTolerance<bfloat16>(expected)
                                : sdk::calculateSdpaBwdOutputTolerance<float>(expected);
        EXPECT_DOUBLE_EQ(got->atol, sdkTol.atol);
        EXPECT_DOUBLE_EQ(got->rtol, sdkTol.rtol);
    }

    const auto broadcastDBiasTol = broadcastDisp.toleranceFor(9, DataType::BFLOAT16);
    const auto fullDBiasTol = fullBiasDisp.toleranceFor(9, DataType::BFLOAT16);
    ASSERT_TRUE(broadcastDBiasTol.has_value());
    ASSERT_TRUE(fullDBiasTol.has_value());
    EXPECT_GT(broadcastDBiasTol->atol, fullDBiasTol->atol);

    const auto expectedBroadcastDBias
        = sdk::calculateSdpaBwdOutputTolerance<bfloat16>({sdk::SdpaBwdOutputKind::DBIAS,
                                                          32,
                                                          64,
                                                          64,
                                                          64,
                                                          2,
                                                          2,
                                                          8,
                                                          1.0,
                                                          rms,
                                                          rms,
                                                          rms,
                                                          rms,
                                                          false,
                                                          std::nullopt});
    EXPECT_DOUBLE_EQ(broadcastDBiasTol->atol, expectedBroadcastDBias.atol);

    // Causal vs unmasked differs for dQ/dK/dV.
    const auto causalBuf = buildSdpaBwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, 2, 4, 2, 32, 64, 64, 64, 0.125f, true);
    const auto unmaskedScaledBuf = buildSdpaBwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, 2, 4, 2, 32, 64, 64, 64, 0.125f, false);
    const fb::GraphWrapper causalWrapper(causalBuf.data(), causalBuf.size());
    const fb::GraphWrapper unmaskedScaledWrapper(unmaskedScaledBuf.data(),
                                                 unmaskedScaledBuf.size());
    tol::DynamicToleranceDispatcher causalDisp(causalWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher unmaskedDisp(unmaskedScaledWrapper, lookup, nullptr, "");
    EXPECT_NE(causalDisp.toleranceFor(6, DataType::BFLOAT16)->atol,
              unmaskedDisp.toleranceFor(6, DataType::BFLOAT16)->atol);

    // Skv == 1 cancellation floor on dQ and dK.
    const auto skvOneBuf
        = buildSdpaBwdGraph(DataType::HALF, DataType::FLOAT, 1, 2, 2, 64, 1, 64, 64, 0.125f, false);
    const fb::GraphWrapper skvOneWrapper(skvOneBuf.data(), skvOneBuf.size());
    tol::DynamicToleranceDispatcher skvOneDisp(skvOneWrapper, lookup, nullptr, "");
    const auto dqSkvOne = skvOneDisp.toleranceFor(6, DataType::HALF);
    const auto dkSkvOne = skvOneDisp.toleranceFor(7, DataType::HALF);
    ASSERT_TRUE(dqSkvOne.has_value());
    ASSERT_TRUE(dkSkvOne.has_value());
    const auto sdkDqSkvOne = sdk::calculateSdpaBwdOutputTolerance<half>({sdk::SdpaBwdOutputKind::DQ,
                                                                         64,
                                                                         1,
                                                                         64,
                                                                         64,
                                                                         1,
                                                                         1,
                                                                         1,
                                                                         0.125,
                                                                         rms,
                                                                         rms,
                                                                         rms,
                                                                         rms,
                                                                         false,
                                                                         std::nullopt});
    const auto sdkDkSkvOne = sdk::calculateSdpaBwdOutputTolerance<half>({sdk::SdpaBwdOutputKind::DK,
                                                                         64,
                                                                         1,
                                                                         64,
                                                                         64,
                                                                         1,
                                                                         1,
                                                                         1,
                                                                         0.125,
                                                                         rms,
                                                                         rms,
                                                                         rms,
                                                                         rms,
                                                                         false,
                                                                         std::nullopt});
    EXPECT_DOUBLE_EQ(dqSkvOne->atol, sdkDqSkvOne.atol);
    EXPECT_DOUBLE_EQ(dkSkvOne->atol, sdkDkSkvOne.atol);

    // Non-FLOAT compute_data_type (HALF) is STILL modeled.
    const auto halfComputeBuf
        = buildSdpaBwdGraph(DataType::HALF, DataType::HALF, 1, 2, 2, 64, 1, 64, 64, 0.125f, false);
    const fb::GraphWrapper halfComputeWrapper(halfComputeBuf.data(), halfComputeBuf.size());
    tol::DynamicToleranceDispatcher halfComputeDisp(halfComputeWrapper, lookup, nullptr, "");
    const auto halfComputeDq = halfComputeDisp.toleranceFor(6, DataType::HALF);
    ASSERT_TRUE(halfComputeDq.has_value());
    EXPECT_DOUBLE_EQ(halfComputeDq->atol, sdkDqSkvOne.atol);
}

TEST(TestSdpaDynamicTolerance, ChainedForwardBackwardGradesBackwardOutputs)
{
    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    const auto buildChainedGraph = [](int64_t bwdOUid, int64_t bwdStatsUid) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<int64_t> qDims = {2, 4, 32, 64};
        const std::vector<int64_t> kvDims = {2, 2, 48, 64};
        const std::vector<int64_t> statsDims = {2, 4, 32, 1};

        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "q", DataType::BFLOAT16, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 1, "k", DataType::BFLOAT16, &ones, &kvDims, false),
            CreateTensorAttributesDirect(b, 2, "v", DataType::BFLOAT16, &ones, &kvDims, false),
            CreateTensorAttributesDirect(b, 3, "o", DataType::BFLOAT16, &ones, &qDims, true),
            CreateTensorAttributesDirect(b, 4, "stats", DataType::FLOAT, &ones, &statsDims, true),
            CreateTensorAttributesDirect(b, 5, "do", DataType::BFLOAT16, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 6, "dq", DataType::BFLOAT16, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 7, "dk", DataType::BFLOAT16, &ones, &kvDims, false),
            CreateTensorAttributesDirect(b, 8, "dv", DataType::BFLOAT16, &ones, &kvDims, false),
        };
        const auto fwd = CreateSdpaAttributes(b,
                                              0,
                                              1,
                                              2,
                                              3,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::Optional<int64_t>(4),
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::Optional<bool>(true),
                                              false,
                                              false,
                                              true,
                                              false,
                                              flatbuffers::nullopt,
                                              0.125f);
        const auto bwd = CreateSdpaBackwardAttributes(b,
                                                      0,
                                                      1,
                                                      2,
                                                      bwdOUid,
                                                      5,
                                                      bwdStatsUid,
                                                      6,
                                                      7,
                                                      8,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      false,
                                                      false,
                                                      true,
                                                      false,
                                                      flatbuffers::nullopt,
                                                      0.125f);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, fwd.Union()),
            CreateNodeDirect(
                b, "bwd", DataType::FLOAT, NodeAttributes::SdpaBackwardAttributes, bwd.Union()),
        };
        const auto graph = CreateGraphDirect(b,
                                             "sdpa_chained",
                                             DataType::FLOAT,
                                             DataType::BFLOAT16,
                                             DataType::BFLOAT16,
                                             &tensors,
                                             &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto chainedBuf = buildChainedGraph(3, 4);
    const auto standaloneBuf = buildSdpaBwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, 2, 4, 2, 32, 48, 64, 64, 0.125f, true);
    const fb::GraphWrapper chainedWrapper(chainedBuf.data(), chainedBuf.size());
    const fb::GraphWrapper standaloneWrapper(standaloneBuf.data(), standaloneBuf.size());

    tol::DynamicToleranceDispatcher chainedDisp(chainedWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher standaloneDisp(standaloneWrapper, lookup, nullptr, "");

    for(const int64_t uid : {6, 7, 8})
    {
        const auto chainedTol = chainedDisp.toleranceFor(uid, DataType::BFLOAT16);
        const auto standaloneTol = standaloneDisp.toleranceFor(uid, DataType::BFLOAT16);
        ASSERT_TRUE(chainedTol.has_value());
        ASSERT_TRUE(standaloneTol.has_value());
        EXPECT_DOUBLE_EQ(chainedTol->atol, standaloneTol->atol);
        EXPECT_DOUBLE_EQ(chainedTol->rtol, standaloneTol->rtol);
    }

    // Mismatched chained O or Stats UID returns nullopt.
    const auto mismatchedOBuf = buildChainedGraph(99, 4);
    const auto mismatchedStatsBuf = buildChainedGraph(3, 99);
    const fb::GraphWrapper mismatchedOWrapper(mismatchedOBuf.data(), mismatchedOBuf.size());
    const fb::GraphWrapper mismatchedStatsWrapper(mismatchedStatsBuf.data(),
                                                  mismatchedStatsBuf.size());
    tol::DynamicToleranceDispatcher mismatchedODisp(mismatchedOWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher mismatchedStatsDisp(
        mismatchedStatsWrapper, lookup, nullptr, "");
    EXPECT_FALSE(mismatchedODisp.toleranceFor(6, DataType::BFLOAT16).has_value());
    EXPECT_FALSE(mismatchedStatsDisp.toleranceFor(6, DataType::BFLOAT16).has_value());
}

TEST(TestSdpaDynamicTolerance, FallbacksForFp8OutputPhiloxWithoutDumpAndUnboundedRagged)
{
    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    const std::vector<int64_t> qDims = {2, 2, 16, 64};

    // 1. FP8 outputs return nullopt (preserving fp8StepTolerance in defaultTolerance()).
    for(const auto fp8Out : {DataType::FP8_E4M3, DataType::FP8_E5M2})
    {
        const auto fp8Buf
            = buildSdpaFwdGraph(fp8Out, DataType::FLOAT, qDims, qDims, qDims, qDims, 0.125f);
        const fb::GraphWrapper fp8Wrapper(fp8Buf.data(), fp8Buf.size());
        EXPECT_FALSE(tol::sdpaErrorScale(fp8Wrapper, lookup, 3).has_value());
        tol::DynamicToleranceDispatcher disp(fp8Wrapper, lookup, nullptr, "");
        EXPECT_FALSE(disp.toleranceFor(3, fp8Out).has_value());
    }

    // 2. Philox dropout (dropout_probability > 0): without rng_dump -> nullopt; with rng_dump ->
    // scales rmsV by 1 / sqrt(1 - p).
    const auto buildDropoutFwd = [&](float p, bool withRngDump) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<int64_t> dumpDims = {2, 2, 16, 16};
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "q", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 1, "k", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 2, "v", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 3, "o", DataType::FLOAT, &ones, &qDims, false),
        };
        if(withRngDump)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, 4, "rng_dump", DataType::FLOAT, &ones, &dumpDims, false));
        }
        const auto sdpa = CreateSdpaAttributes(b,
                                               0,
                                               1,
                                               2,
                                               3,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               withRngDump ? flatbuffers::Optional<int64_t>(4)
                                                           : flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               false,
                                               false,
                                               false,
                                               false,
                                               flatbuffers::Optional<float>(p),
                                               0.125f);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "sdpa_drop", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "sdpa_drop", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto noDumpBuf = buildDropoutFwd(0.25f, false);
    const auto withDumpBuf = buildDropoutFwd(0.25f, true);
    const fb::GraphWrapper noDumpWrapper(noDumpBuf.data(), noDumpBuf.size());
    const fb::GraphWrapper withDumpWrapper(withDumpBuf.data(), withDumpBuf.size());
    EXPECT_FALSE(tol::sdpaErrorScale(noDumpWrapper, lookup, 3).has_value());
    const auto withDumpScale = tol::sdpaErrorScale(withDumpWrapper, lookup, 3);
    ASSERT_TRUE(withDumpScale.has_value());
    const double expectedRmsV = std::sqrt(1.0 / 3.0) / std::sqrt(1.0 - 0.25);
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*withDumpScale).vEffectiveRms,
                     expectedRmsV);

    // 3. Packed cu_seq_len_q -> nullopt; rank-3 ragged -> nullopt; mismatched offset -> nullopt;
    // 4D ragged with [B+1, 1, 1, 1] offset -> succeeds.
    {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<int64_t> cuDims = {3};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "q", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 1, "k", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 2, "v", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 3, "o", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 4, "cu_q", DataType::INT32, &ones, &cuDims, false),
        };
        const auto sdpa = CreateSdpaAttributes(b,
                                               0,
                                               1,
                                               2,
                                               3,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               false,
                                               false,
                                               false,
                                               false,
                                               flatbuffers::nullopt,
                                               0.125f,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               DiagonalAlignment::TOP_LEFT,
                                               DataType::UNSET,
                                               AttentionImplementation::AUTO,
                                               flatbuffers::Optional<int64_t>(4));
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "sdpa_cu", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "sdpa_cu", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());
        EXPECT_FALSE(tol::sdpaErrorScale(wrapper, lookup, 3).has_value());
    }

    const auto buildRaggedFwd = [&](const std::vector<int64_t>& tensorDims,
                                    const std::vector<int64_t>& offsetDims) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<int64_t> offStrides(offsetDims.size(), 1);
        const std::vector<int64_t> qStrides(tensorDims.size(), 1);
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b,
                                         0,
                                         "q",
                                         DataType::FLOAT,
                                         &qStrides,
                                         &tensorDims,
                                         false,
                                         TensorValue::NONE,
                                         0,
                                         false,
                                         flatbuffers::Optional<int64_t>(4)),
            CreateTensorAttributesDirect(b, 1, "k", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 2, "v", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b,
                                         3,
                                         "o",
                                         DataType::FLOAT,
                                         &qStrides,
                                         &tensorDims,
                                         false,
                                         TensorValue::NONE,
                                         0,
                                         false,
                                         flatbuffers::Optional<int64_t>(4)),
            CreateTensorAttributesDirect(
                b, 4, "rag_off", DataType::INT32, &offStrides, &offsetDims, false),
        };
        const auto sdpa = CreateSdpaAttributes(b, 0, 1, 2, 3);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "sdpa_rag", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "sdpa_rag", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto rank3RaggedBuf = buildRaggedFwd({32, 2, 64}, {3, 1, 1, 1});
    const auto badOffsetRaggedBuf = buildRaggedFwd(qDims, {2, 1, 1, 1});
    const auto validRaggedBuf = buildRaggedFwd(qDims, {3, 1, 1, 1});
    const fb::GraphWrapper rank3Wrapper(rank3RaggedBuf.data(), rank3RaggedBuf.size());
    const fb::GraphWrapper badOffsetWrapper(badOffsetRaggedBuf.data(), badOffsetRaggedBuf.size());
    const fb::GraphWrapper validRaggedWrapper(validRaggedBuf.data(), validRaggedBuf.size());
    EXPECT_FALSE(tol::sdpaErrorScale(rank3Wrapper, lookup, 3).has_value());
    EXPECT_FALSE(tol::sdpaErrorScale(badOffsetWrapper, lookup, 3).has_value());
    EXPECT_TRUE(tol::sdpaErrorScale(validRaggedWrapper, lookup, 3).has_value());

    // 4. Non-finite attn_scale_value -> nullopt.
    for(const float badScale :
        {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        const auto badScaleBuf = buildSdpaFwdGraph(
            DataType::FLOAT, DataType::FLOAT, qDims, qDims, qDims, qDims, badScale);
        const fb::GraphWrapper badScaleWrapper(badScaleBuf.data(), badScaleBuf.size());
        EXPECT_FALSE(tol::sdpaErrorScale(badScaleWrapper, lookup, 3).has_value());
    }
}

TEST(TestSdpaDynamicTolerance, LoadsRealAsmSdpaSettingsAndAppliesCalibratedAllowances)
{
    const auto tomlPath = std::filesystem::path(__FILE__).parent_path() / ".." / ".."
                          / "hip-kernel-provider" / "config" / "ASM_SDPA_ENGINE.toml";
    if(!std::filesystem::exists(tomlPath))
    {
        GTEST_SKIP() << "Provider TOML not available in relocated test tree: " << tomlPath;
    }
    const TestSettings settings(tomlPath);

    EXPECT_EQ(settings.toleranceOverrideCount(), 0U);
    EXPECT_EQ(settings.skipEntryCount(), 2U);

    const auto fwdBf16Coeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::SDPA_FWD, "bfloat16", "gfx942:sramecc+:xnack-");
    const auto bwdHalfCoeffs
        = settings.sdpaBwdToleranceCoefficients("half", "gfx942:sramecc+:xnack-");
    const auto bwdBf16Coeffs
        = settings.sdpaBwdToleranceCoefficients("bfloat16", "gfx942:sramecc+:xnack-");
    ASSERT_TRUE(fwdBf16Coeffs.lambda.has_value());
    EXPECT_DOUBLE_EQ(*fwdBf16Coeffs.lambda, 1.0);
    ASSERT_TRUE(bwdHalfCoeffs.dqLambda.has_value());
    ASSERT_TRUE(bwdHalfCoeffs.dkLambda.has_value());
    ASSERT_TRUE(bwdHalfCoeffs.dvLambda.has_value());
    ASSERT_TRUE(bwdHalfCoeffs.refDqLambda.has_value());
    ASSERT_TRUE(bwdBf16Coeffs.dqLambda.has_value());
    ASSERT_TRUE(bwdBf16Coeffs.dkLambda.has_value());
    ASSERT_TRUE(bwdBf16Coeffs.dvLambda.has_value());
    ASSERT_TRUE(bwdBf16Coeffs.refDqLambda.has_value());
    EXPECT_DOUBLE_EQ(*bwdHalfCoeffs.dqLambda, 4.4);
    EXPECT_DOUBLE_EQ(*bwdBf16Coeffs.dqLambda, 3.5);

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    // Forward: O (BFLOAT16) widens vs lambda = 0, while Stats (FLOAT) stays at lambda = 0.
    const std::vector<int64_t> dims = {2, 4, 32, 64};
    const auto fwdBuf = buildSdpaFwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, dims, dims, dims, dims, 0.125f, true);
    const fb::GraphWrapper fwdWrapper(fwdBuf.data(), fwdBuf.size());
    tol::DynamicToleranceDispatcher fwdSdkDisp(fwdWrapper, lookup, nullptr, "gfx942");
    tol::DynamicToleranceDispatcher fwdAsmDisp(fwdWrapper, lookup, &settings, "gfx942");

    const auto fwdSdkO = fwdSdkDisp.toleranceFor(3, DataType::BFLOAT16);
    const auto fwdAsmO = fwdAsmDisp.toleranceFor(3, DataType::BFLOAT16);
    const auto fwdSdkStats = fwdSdkDisp.toleranceFor(4, DataType::FLOAT);
    const auto fwdAsmStats = fwdAsmDisp.toleranceFor(4, DataType::FLOAT);
    ASSERT_TRUE(fwdSdkO.has_value());
    ASSERT_TRUE(fwdAsmO.has_value());
    ASSERT_TRUE(fwdSdkStats.has_value());
    ASSERT_TRUE(fwdAsmStats.has_value());
    EXPECT_GT(fwdAsmO->atol, fwdSdkO->atol);
    EXPECT_DOUBLE_EQ(fwdAsmStats->atol, fwdSdkStats->atol);
    EXPECT_DOUBLE_EQ(fwdAsmStats->rtol, fwdSdkStats->rtol);

    // Backward: dQ, dK, dV widen for both HALF and BFLOAT16 under ASM per-gradient allowances.
    for(const auto ioType : {DataType::HALF, DataType::BFLOAT16})
    {
        const auto bwdBuf
            = buildSdpaBwdGraph(ioType, DataType::FLOAT, 2, 4, 2, 32, 64, 64, 64, 0.125f);
        const fb::GraphWrapper bwdWrapper(bwdBuf.data(), bwdBuf.size());
        tol::DynamicToleranceDispatcher bwdSdkDisp(bwdWrapper, lookup, nullptr, "gfx942");
        tol::DynamicToleranceDispatcher bwdAsmDisp(bwdWrapper, lookup, &settings, "gfx942");
        for(const int64_t uid : {6, 7, 8})
        {
            const auto sdkTol = bwdSdkDisp.toleranceFor(uid, ioType);
            const auto asmTol = bwdAsmDisp.toleranceFor(uid, ioType);
            ASSERT_TRUE(sdkTol.has_value());
            ASSERT_TRUE(asmTol.has_value());
            EXPECT_GT(asmTol->atol, sdkTol->atol);
        }
    }
}

TEST(TestSdpaDynamicTolerance, CompareTensorHostBracketsForwardAndBackwardTolerances)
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
                outUid, outAttrs, expected, actualInside, compTol, ValidationSite::HOST, "sdpa")
                .has_value());
        EXPECT_TRUE(
            bundle::compareTensor(
                outUid, outAttrs, expected, actualOutside, compTol, ValidationSite::HOST, "sdpa")
                .has_value());
    };

    const std::vector<int64_t> qDims = {1, 2, 16, 64};
    const std::vector<int64_t> kvDims = {1, 1, 32, 64};
    const std::vector<int64_t> statsDims = {1, 2, 16, 1};
    const auto fwdBuf = buildSdpaFwdGraph(
        DataType::FLOAT, DataType::FLOAT, qDims, kvDims, kvDims, qDims, 0.125f, true);
    const fb::GraphWrapper fwdWrapper(fwdBuf.data(), fwdBuf.size());
    checkBracket(fwdWrapper, 3, qDims);
    checkBracket(fwdWrapper, 4, statsDims);

    const auto bwdBuf
        = buildSdpaBwdGraph(DataType::FLOAT, DataType::FLOAT, 1, 2, 1, 16, 32, 64, 64, 0.125f);
    const fb::GraphWrapper bwdWrapper(bwdBuf.data(), bwdBuf.size());
    checkBracket(bwdWrapper, 6, qDims);
    checkBracket(bwdWrapper, 7, kvDims);
    checkBracket(bwdWrapper, 8, kvDims);
}

TEST(TestSdpaDynamicTolerance, AsmSdpaAllowancesWidenCalibratedForwardAndBackwardPrecisions)
{
    const auto settings = writeTempSettings("sdpa_asm_allowances", R"(
[sdpa_fwd_tolerance.bfloat16]
lambda = 1.0

[sdpa_bwd_tolerance.half]
lambda = 4.5

[sdpa_bwd_tolerance.bfloat16]
lambda = 7.5
)");

    const auto fwdBf16Coeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::SDPA_FWD, "bfloat16", "gfx942:sramecc+:xnack-");
    const auto bwdHalfCoeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::SDPA_BWD, "half", "gfx942:sramecc+:xnack-");
    const auto bwdBf16Coeffs = settings.opToleranceCoefficients(
        hipdnn_integration_tests::OpToleranceKind::SDPA_BWD, "bfloat16", "gfx942:sramecc+:xnack-");
    ASSERT_TRUE(fwdBf16Coeffs.lambda.has_value());
    ASSERT_TRUE(bwdHalfCoeffs.lambda.has_value());
    ASSERT_TRUE(bwdBf16Coeffs.lambda.has_value());
    EXPECT_DOUBLE_EQ(*fwdBf16Coeffs.lambda, 1.0);
    EXPECT_DOUBLE_EQ(*bwdHalfCoeffs.lambda, 4.5);
    EXPECT_DOUBLE_EQ(*bwdBf16Coeffs.lambda, 7.5);

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    const std::vector<int64_t> dims = {2, 4, 32, 64};
    const auto fwdBuf = buildSdpaFwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, dims, dims, dims, dims, 0.125f, true);
    const fb::GraphWrapper fwdWrapper(fwdBuf.data(), fwdBuf.size());
    tol::DynamicToleranceDispatcher fwdSdkDisp(fwdWrapper, lookup, nullptr, "gfx942");
    tol::DynamicToleranceDispatcher fwdAsmDisp(fwdWrapper, lookup, &settings, "gfx942");

    const auto fwdSdkO = fwdSdkDisp.toleranceFor(3, DataType::BFLOAT16);
    const auto fwdAsmO = fwdAsmDisp.toleranceFor(3, DataType::BFLOAT16);
    const auto fwdSdkStats = fwdSdkDisp.toleranceFor(4, DataType::FLOAT);
    const auto fwdAsmStats = fwdAsmDisp.toleranceFor(4, DataType::FLOAT);
    ASSERT_TRUE(fwdSdkO.has_value());
    ASSERT_TRUE(fwdAsmO.has_value());
    ASSERT_TRUE(fwdSdkStats.has_value());
    ASSERT_TRUE(fwdAsmStats.has_value());
    EXPECT_GT(fwdAsmO->atol, fwdSdkO->atol);
    EXPECT_DOUBLE_EQ(fwdAsmStats->atol, fwdSdkStats->atol);
    EXPECT_DOUBLE_EQ(fwdAsmStats->rtol, fwdSdkStats->rtol);

    for(const auto ioType : {DataType::HALF, DataType::BFLOAT16})
    {
        const auto bwdBuf
            = buildSdpaBwdGraph(ioType, DataType::FLOAT, 2, 4, 2, 32, 64, 64, 64, 0.125f);
        const fb::GraphWrapper bwdWrapper(bwdBuf.data(), bwdBuf.size());
        tol::DynamicToleranceDispatcher bwdSdkDisp(bwdWrapper, lookup, nullptr, "gfx942");
        tol::DynamicToleranceDispatcher bwdAsmDisp(bwdWrapper, lookup, &settings, "gfx942");
        for(const int64_t uid : {6, 7, 8})
        {
            const auto sdkTol = bwdSdkDisp.toleranceFor(uid, ioType);
            const auto asmTol = bwdAsmDisp.toleranceFor(uid, ioType);
            ASSERT_TRUE(sdkTol.has_value());
            ASSERT_TRUE(asmTol.has_value());
            EXPECT_GT(asmTol->atol, sdkTol->atol);
        }
    }
}

TEST(TestSdpaDynamicTolerance, ExplicitDropoutMaskAndScaleModulateForwardAndBackwardScales)
{
    const std::vector<int64_t> qDims = {2, 2, 16, 64};
    const std::vector<int64_t> statsDims = {2, 2, 16, 1};
    const std::vector<int64_t> maskDims = {2, 2, 16, 16};
    const std::vector<int64_t> ones = {1, 1, 1, 1};

    const auto buildExplicitMaskFwd = [&](bool withMask, bool withScale, double scaleValue = 2.0) {
        flatbuffers::FlatBufferBuilder b;
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "q", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 1, "k", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 2, "v", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 3, "o", DataType::FLOAT, &ones, &qDims, false),
        };
        if(withMask)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, 10, "dropout_mask", DataType::FLOAT, &ones, &maskDims, false));
        }
        if(withScale)
        {
            tensors.push_back(
                createScalarTensorAttributes(b, 11, scaleValue, DataType::FLOAT, "dropout_scale"));
        }
        SdpaAttributesBuilder sdpa(b);
        sdpa.add_q_tensor_uid(0);
        sdpa.add_k_tensor_uid(1);
        sdpa.add_v_tensor_uid(2);
        sdpa.add_o_tensor_uid(3);
        if(withMask)
        {
            sdpa.add_dropout_mask_tensor_uid(10);
        }
        if(withScale)
        {
            sdpa.add_dropout_scale_tensor_uid(11);
        }
        sdpa.add_attn_scale_value(0.125f);
        const auto sdpaOff = sdpa.Finish();
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(b,
                             "sdpa_mask_fwd",
                             DataType::FLOAT,
                             NodeAttributes::SdpaAttributes,
                             sdpaOff.Union()),
        };
        const auto graph = CreateGraphDirect(b,
                                             "sdpa_mask_fwd",
                                             DataType::FLOAT,
                                             DataType::FLOAT,
                                             DataType::FLOAT,
                                             &tensors,
                                             &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto buildExplicitMaskBwd = [&](bool withMask, bool withScale, double scaleValue = 2.0) {
        flatbuffers::FlatBufferBuilder b;
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "q", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 1, "k", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 2, "v", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 3, "o", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 4, "do", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 5, "stats", DataType::FLOAT, &ones, &statsDims, false),
            CreateTensorAttributesDirect(b, 6, "dq", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 7, "dk", DataType::FLOAT, &ones, &qDims, false),
            CreateTensorAttributesDirect(b, 8, "dv", DataType::FLOAT, &ones, &qDims, false),
        };
        if(withMask)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, 10, "dropout_mask", DataType::FLOAT, &ones, &maskDims, false));
        }
        if(withScale)
        {
            tensors.push_back(
                createScalarTensorAttributes(b, 11, scaleValue, DataType::FLOAT, "dropout_scale"));
        }
        SdpaBackwardAttributesBuilder bwd(b);
        bwd.add_q_tensor_uid(0);
        bwd.add_k_tensor_uid(1);
        bwd.add_v_tensor_uid(2);
        bwd.add_o_tensor_uid(3);
        bwd.add_do_tensor_uid(4);
        bwd.add_stats_tensor_uid(5);
        bwd.add_dq_tensor_uid(6);
        bwd.add_dk_tensor_uid(7);
        bwd.add_dv_tensor_uid(8);
        if(withMask)
        {
            bwd.add_dropout_mask_tensor_uid(10);
        }
        if(withScale)
        {
            bwd.add_dropout_scale_tensor_uid(11);
        }
        bwd.add_attn_scale_value(0.125f);
        const auto bwdOff = bwd.Finish();
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(b,
                             "sdpa_mask_bwd",
                             DataType::FLOAT,
                             NodeAttributes::SdpaBackwardAttributes,
                             bwdOff.Union()),
        };
        const auto graph = CreateGraphDirect(b,
                                             "sdpa_mask_bwd",
                                             DataType::FLOAT,
                                             DataType::FLOAT,
                                             DataType::FLOAT,
                                             &tensors,
                                             &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const tol::InputMomentsLookup maskLookup = [](int64_t uid) -> std::optional<tol::InputMoments> {
        if(uid == 10)
        {
            return tol::recipeMoments(FillRecipe::values(std::vector<double>{1.0, 0.0}));
        }
        return freeUnitMoments();
    };
    const double unitRms = std::sqrt(1.0 / 3.0);
    const double maskRms = std::sqrt(0.5);

    // Forward: mask + scale (sqrt(0.5) * 2.0 = sqrt(2)), mask only (sqrt(0.5)), unpaired scale -> nullopt.
    const auto fwdBothBuf = buildExplicitMaskFwd(true, true, 2.0);
    const auto fwdMaskOnlyBuf = buildExplicitMaskFwd(true, false);
    const auto fwdUnpairedScaleBuf = buildExplicitMaskFwd(false, true, 2.0);
    const auto fwdNanScaleBuf
        = buildExplicitMaskFwd(true, true, std::numeric_limits<double>::quiet_NaN());

    const fb::GraphWrapper fwdBothWrap(fwdBothBuf.data(), fwdBothBuf.size());
    const fb::GraphWrapper fwdMaskOnlyWrap(fwdMaskOnlyBuf.data(), fwdMaskOnlyBuf.size());
    const fb::GraphWrapper fwdUnpairedWrap(fwdUnpairedScaleBuf.data(), fwdUnpairedScaleBuf.size());
    const fb::GraphWrapper fwdNanScaleWrap(fwdNanScaleBuf.data(), fwdNanScaleBuf.size());

    const auto fwdBothScale = tol::sdpaErrorScale(fwdBothWrap, maskLookup, 3);
    const auto fwdMaskOnlyScale = tol::sdpaErrorScale(fwdMaskOnlyWrap, maskLookup, 3);
    ASSERT_TRUE(fwdBothScale.has_value());
    ASSERT_TRUE(fwdMaskOnlyScale.has_value());
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*fwdBothScale).vEffectiveRms,
                     unitRms * maskRms * 2.0);
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaFwdToleranceParams>(*fwdMaskOnlyScale).vEffectiveRms,
                     unitRms * maskRms);
    EXPECT_FALSE(tol::sdpaErrorScale(fwdUnpairedWrap, maskLookup, 3).has_value());
    EXPECT_FALSE(tol::sdpaErrorScale(fwdNanScaleWrap, maskLookup, 3).has_value());

    // Backward: mask + scale modulates rmsDo; mask only; unpaired scale -> nullopt; non-finite -> nullopt.
    const auto bwdBothBuf = buildExplicitMaskBwd(true, true, 2.0);
    const auto bwdMaskOnlyBuf = buildExplicitMaskBwd(true, false);
    const auto bwdUnpairedScaleBuf = buildExplicitMaskBwd(false, true, 2.0);
    const auto bwdNanScaleBuf
        = buildExplicitMaskBwd(true, true, std::numeric_limits<double>::quiet_NaN());

    const fb::GraphWrapper bwdBothWrap(bwdBothBuf.data(), bwdBothBuf.size());
    const fb::GraphWrapper bwdMaskOnlyWrap(bwdMaskOnlyBuf.data(), bwdMaskOnlyBuf.size());
    const fb::GraphWrapper bwdUnpairedWrap(bwdUnpairedScaleBuf.data(), bwdUnpairedScaleBuf.size());
    const fb::GraphWrapper bwdNanScaleWrap(bwdNanScaleBuf.data(), bwdNanScaleBuf.size());

    const auto bwdBothScale = tol::sdpaErrorScale(bwdBothWrap, maskLookup, 8);
    const auto bwdMaskOnlyScale = tol::sdpaErrorScale(bwdMaskOnlyWrap, maskLookup, 8);
    ASSERT_TRUE(bwdBothScale.has_value());
    ASSERT_TRUE(bwdMaskOnlyScale.has_value());
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaBwdToleranceParams>(*bwdBothScale).rmsDo,
                     unitRms * maskRms * 2.0);
    EXPECT_DOUBLE_EQ(std::get<sdk::SdpaBwdToleranceParams>(*bwdMaskOnlyScale).rmsDo,
                     unitRms * maskRms);
    EXPECT_FALSE(tol::sdpaErrorScale(bwdUnpairedWrap, maskLookup, 8).has_value());
    EXPECT_FALSE(tol::sdpaErrorScale(bwdNanScaleWrap, maskLookup, 8).has_value());

    // Non-finite dropout_mask moments -> nullopt for both Fwd and Bwd.
    const tol::InputMoments nonFiniteM{
        1.0, 1.0, false, 0.0, 1.0, 0.0, std::numeric_limits<double>::infinity()};
    const tol::InputMomentsLookup badMaskLookup
        = [&](int64_t uid) -> std::optional<tol::InputMoments> {
        return (uid == 10) ? nonFiniteM : freeUnitMoments();
    };
    EXPECT_FALSE(tol::sdpaErrorScale(fwdBothWrap, badMaskLookup, 3).has_value());
    EXPECT_FALSE(tol::sdpaErrorScale(bwdBothWrap, badMaskLookup, 8).has_value());
}

TEST(TestSdpaDynamicTolerance, SdpaOutputTolerancePropagatesInvalidArgumentAndOverflow)
{
    sdk::SdpaFwdToleranceParams badFwd;
    badFwd.headDimQk = 0;
    EXPECT_THROW(tol::sdpaOutputTolerance(badFwd, DataType::FLOAT), std::invalid_argument);

    sdk::SdpaFwdToleranceParams hugeFwd;
    hugeFwd.headDimQk = 64;
    hugeFwd.effectiveSeqKv = 64.0;
    hugeFwd.vEffectiveRms = 1e15;
    EXPECT_THROW(tol::sdpaOutputTolerance(hugeFwd, DataType::HALF), std::overflow_error);

    sdk::SdpaBwdToleranceParams badBwd;
    badBwd.seqQ = 0;
    EXPECT_THROW(tol::sdpaOutputTolerance(badBwd, DataType::FLOAT), std::invalid_argument);

    sdk::SdpaBwdToleranceParams hugeBwd;
    hugeBwd.seqQ = 16;
    hugeBwd.seqKv = 16;
    hugeBwd.headDimQk = 64;
    hugeBwd.headDimV = 64;
    hugeBwd.rmsDo = 1e15;
    EXPECT_THROW(tol::sdpaOutputTolerance(hugeBwd, DataType::HALF), std::overflow_error);
}

TEST(TestSdpaDynamicTolerance, HostMaxAbsHandlesPackedStridedLargeAndNonFiniteTensors)
{
    // Dense packed: negative maximum, multithreaded large path (>= 1M elements), and non-finite.
    {
        Tensor<half> large({1, 1, 1024, 1024}); // 1,048,576 elements
        auto* raw = static_cast<half*>(large.rawHostData());
        for(size_t i = 0; i < large.elementCount(); ++i)
        {
            raw[i] = static_cast<half>(0.25f);
        }
        raw[987654] = static_cast<half>(-12.5f);
        const auto m = tol::hostMaxAbs(large, DataType::HALF);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 12.5);

        raw[12345] = std::numeric_limits<half>::quiet_NaN();
        EXPECT_FALSE(tol::hostMaxAbs(large, DataType::HALF).has_value());
    }

    {
        Tensor<bfloat16> bf({1, 1, 512, 256});
        auto* raw = static_cast<bfloat16*>(bf.rawHostData());
        for(size_t i = 0; i < bf.elementCount(); ++i)
        {
            raw[i] = static_cast<bfloat16>(0.5f);
        }
        raw[70000] = static_cast<bfloat16>(-7.5f);
        const auto m = tol::hostMaxAbs(bf, DataType::BFLOAT16);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 7.5);

        raw[10] = std::numeric_limits<bfloat16>::infinity();
        EXPECT_FALSE(tol::hostMaxAbs(bf, DataType::BFLOAT16).has_value());
    }

    // Strided non-packed tensor: padding gaps hold huge values and must not affect max|x|.
    {
        const std::vector<int64_t> dims = {2, 2, 3, 2};
        const std::vector<int64_t> strides = {48, 24, 8, 2};
        Tensor<float> strided(dims, strides);
        ASSERT_FALSE(strided.isPacked());
        auto* buf = static_cast<float*>(strided.rawHostData());
        for(size_t i = 0; i < strided.memory().count(); ++i)
        {
            buf[i] = 9999.0f;
        }
        for(int64_t b = 0; b < 2; ++b)
        {
            for(int64_t h = 0; h < 2; ++h)
            {
                for(int64_t s = 0; s < 3; ++s)
                {
                    for(int64_t d = 0; d < 2; ++d)
                    {
                        strided.setHostValue(1.5f, b, h, s, d);
                    }
                }
            }
        }
        strided.setHostValue(-4.25f, 1, 0, 2, 1);
        const auto m = tol::hostMaxAbs(strided, DataType::FLOAT);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 4.25);
    }

    // Packed FLOAT exercises IeeeBitTraits<float> bit-mask scan and NaN/Inf detection.
    {
        Tensor<float> fp32({1, 2, 16, 16});
        auto* raw = static_cast<float*>(fp32.rawHostData());
        for(size_t i = 0; i < fp32.elementCount(); ++i)
        {
            raw[i] = 0.75f;
        }
        raw[300] = -18.25f;
        const auto m = tol::hostMaxAbs(fp32, DataType::FLOAT);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 18.25);

        raw[10] = -std::numeric_limits<float>::infinity();
        EXPECT_FALSE(tol::hostMaxAbs(fp32, DataType::FLOAT).has_value());
    }

    // Packed and strided DOUBLE exercise DataType::DOUBLE dispatch.
    {
        Tensor<double> fp64({2, 2, 3, 2});
        auto* raw = static_cast<double*>(fp64.rawHostData());
        for(size_t i = 0; i < fp64.elementCount(); ++i)
        {
            raw[i] = 0.5;
        }
        raw[17] = -21.5;
        const auto m = tol::hostMaxAbs(fp64, DataType::DOUBLE);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 21.5);

        const std::vector<int64_t> dims = {2, 2, 2, 2};
        const std::vector<int64_t> strides = {32, 16, 8, 2};
        Tensor<double> strided64(dims, strides);
        auto* sbuf = static_cast<double*>(strided64.rawHostData());
        for(size_t i = 0; i < strided64.memory().count(); ++i)
        {
            sbuf[i] = 5000.0;
        }
        for(int64_t b = 0; b < 2; ++b)
        {
            for(int64_t h = 0; h < 2; ++h)
            {
                for(int64_t s = 0; s < 2; ++s)
                {
                    for(int64_t d = 0; d < 2; ++d)
                    {
                        strided64.setHostValue(1.0, b, h, s, d);
                    }
                }
            }
        }
        strided64.setHostValue(-8.75, 1, 1, 0, 1);
        const auto ms = tol::hostMaxAbs(strided64, DataType::DOUBLE);
        ASSERT_TRUE(ms.has_value());
        EXPECT_DOUBLE_EQ(*ms, 8.75);
    }

    // Empty dense tensor returns 0.0.
    {
        Tensor<bfloat16> empty(std::vector<int64_t>{}, std::vector<int64_t>{});
        ASSERT_EQ(empty.elementCount(), 0U);
        const auto m = tol::hostMaxAbs(empty, DataType::BFLOAT16);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 0.0);
    }

    // Unsupported integer type returns nullopt.
    Tensor<int32_t> ints({2, 2});
    EXPECT_FALSE(tol::hostMaxAbs(ints, DataType::INT32).has_value());
}

TEST(TestSdpaDynamicToleranceDevice, ReferenceMaxAbsDispatchHandlesFiniteAndNonFinite)
{
    SKIP_IF_NO_DEVICES();

    Tensor<bfloat16> dense({1, 2, 16, 32});
    auto* raw = static_cast<bfloat16*>(dense.rawHostData());
    for(size_t i = 0; i < dense.elementCount(); ++i)
    {
        raw[i] = static_cast<bfloat16>(0.5f);
    }
    raw[500] = static_cast<bfloat16>(-6.5f);
    dense.markHostModified();
    const auto m = tol::referenceMaxAbs(dense, DataType::BFLOAT16, ValidationSite::DEVICE);
    ASSERT_TRUE(m.has_value());
    EXPECT_NEAR(*m, 6.5, 1e-2);

    raw[10] = std::numeric_limits<bfloat16>::infinity();
    dense.markHostModified();
    EXPECT_FALSE(
        tol::referenceMaxAbs(dense, DataType::BFLOAT16, ValidationSite::DEVICE).has_value());
}

TEST(TestSdpaDynamicTolerance, LoadsRealFlydslSdpaSettingsAndAppliesHybridAllowances)
{
    const auto configDir = std::filesystem::path(__FILE__).parent_path() / ".." / ".."
                           / "hip-kernel-provider" / "config";
    const auto fwdToml = configDir / "hipkernel_flydsl_sdpa.toml";
    const auto bwdToml = configDir / "hipkernel_flydsl_sdpa_bwd.toml";
    if(!std::filesystem::exists(fwdToml) || !std::filesystem::exists(bwdToml))
    {
        GTEST_SKIP() << "Provider TOMLs not available in relocated test tree: " << configDir;
    }

    const TestSettings fwdSettings(fwdToml);
    const auto fwdBf16 = fwdSettings.sdpaFwdToleranceCoefficients("bfloat16", "gfx942");
    const auto fwdHalf = fwdSettings.sdpaFwdToleranceCoefficients("half", "gfx942");
    const auto fwdFloat = fwdSettings.sdpaFwdToleranceCoefficients("float", "gfx942");
    ASSERT_TRUE(fwdBf16.lambda.has_value());
    ASSERT_TRUE(fwdBf16.refLambda.has_value());
    EXPECT_DOUBLE_EQ(*fwdBf16.lambda, 1.0);
    EXPECT_DOUBLE_EQ(*fwdBf16.refLambda, 0.65);
    ASSERT_TRUE(fwdHalf.lambda.has_value());
    ASSERT_TRUE(fwdHalf.refLambda.has_value());
    EXPECT_DOUBLE_EQ(*fwdHalf.lambda, 1.0);
    EXPECT_DOUBLE_EQ(*fwdHalf.refLambda, 0.65);
    EXPECT_FALSE(fwdFloat.lambda.has_value());
    EXPECT_FALSE(fwdFloat.refLambda.has_value());

    const TestSettings bwdSettings(bwdToml);
    const auto bwdBf16 = bwdSettings.sdpaBwdToleranceCoefficients("bfloat16", "gfx942");
    const auto bwdHalf = bwdSettings.sdpaBwdToleranceCoefficients("half", "gfx942");
    const auto bwdFloat = bwdSettings.sdpaBwdToleranceCoefficients("float", "gfx942");
    ASSERT_TRUE(bwdBf16.dqLambda.has_value());
    ASSERT_TRUE(bwdBf16.dkLambda.has_value());
    ASSERT_TRUE(bwdBf16.dvLambda.has_value());
    ASSERT_TRUE(bwdBf16.dbiasLambda.has_value());
    ASSERT_TRUE(bwdBf16.dsinkLambda.has_value());
    ASSERT_TRUE(bwdBf16.refDqLambda.has_value());
    ASSERT_TRUE(bwdBf16.refDkLambda.has_value());
    ASSERT_TRUE(bwdBf16.refDvLambda.has_value());
    ASSERT_TRUE(bwdBf16.refDbiasLambda.has_value());
    ASSERT_TRUE(bwdBf16.refDsinkLambda.has_value());
    EXPECT_DOUBLE_EQ(*bwdBf16.dqLambda, 3.5);
    EXPECT_DOUBLE_EQ(*bwdBf16.dkLambda, 2.0);
    EXPECT_DOUBLE_EQ(*bwdBf16.dvLambda, 1.4);
    EXPECT_DOUBLE_EQ(*bwdBf16.refDqLambda, 0.55);
    EXPECT_DOUBLE_EQ(*bwdBf16.refDkLambda, 0.48);
    EXPECT_DOUBLE_EQ(*bwdBf16.refDvLambda, 0.55);
    EXPECT_DOUBLE_EQ(*bwdBf16.refDbiasLambda, 0.30);
    EXPECT_DOUBLE_EQ(*bwdBf16.refDsinkLambda, 0.55);
    EXPECT_FALSE(bwdHalf.lambda.has_value());
    EXPECT_FALSE(bwdHalf.dqLambda.has_value());
    EXPECT_FALSE(bwdHalf.refLambda.has_value());
    EXPECT_FALSE(bwdFloat.lambda.has_value());
    EXPECT_FALSE(bwdFloat.refLambda.has_value());
}

TEST(TestSdpaDynamicTolerance, HostMaxAbsHandlesRaggedAndLiveRowLayoutsAndSkipsPadding)
{
    // 1. Native RaggedTensor: out-of-block positions and RFC 0014 NaN padding are skipped.
    {
        const std::vector<int64_t> dims = {2, 2, 3, 2};
        const std::vector<int64_t> strides = {12, 2, 4, 1};
        const auto offsets = std::make_shared<Tensor<int32_t>>(std::vector<int64_t>{3, 1, 1, 1});
        offsets->setHostValue(0, 0, 0, 0, 0);
        offsets->setHostValue(8, 1, 0, 0, 0); // batch 0: 2 live rows (2 * stride 4)
        offsets->setHostValue(20, 2, 0, 0, 0); // batch 1: 3 live rows (3 * stride 4)
        hipdnn_data_sdk::utilities::RaggedTensor<float> ragged(dims, strides, 2, offsets);

        auto* buf = static_cast<float*>(ragged.rawHostData());
        for(size_t i = 0; i < ragged.memory().count(); ++i)
        {
            buf[i] = std::numeric_limits<float>::quiet_NaN();
        }
        // Populate live rows in batch 0 (s in {0, 1}) and batch 1 (s in {0, 1, 2}).
        for(int64_t h = 0; h < 2; ++h)
        {
            for(int64_t d = 0; d < 2; ++d)
            {
                ragged.setHostValue(1.0f, 0, h, 0, d);
                ragged.setHostValue(-3.5f, 0, h, 1, d);
                for(int64_t s = 0; s < 3; ++s)
                {
                    ragged.setHostValue(2.0f, 1, h, s, d);
                }
            }
        }
        // Leave one live position as NaN (RFC 0014 undefined marker): skipped without failing.
        ragged.setHostValue(std::numeric_limits<float>::quiet_NaN(), 1, 0, 0, 0);

        const auto m = tol::referenceMaxAbs(ragged, DataType::FLOAT, ValidationSite::DEVICE);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 3.5);

        // Live Inf in a ragged tensor still returns nullopt so caller degrades to O(1).
        ragged.setHostValue(std::numeric_limits<float>::infinity(), 0, 0, 0, 0);
        EXPECT_FALSE(
            tol::referenceMaxAbs(ragged, DataType::FLOAT, ValidationSite::HOST).has_value());
    }

    // 2. Dense tensor with LiveRows: huge garbage & NaN past live length are ignored.
    {
        Tensor<bfloat16> dense({2, 2, 4, 2});
        for(int64_t b = 0; b < 2; ++b)
        {
            for(int64_t h = 0; h < 2; ++h)
            {
                for(int64_t s = 0; s < 4; ++s)
                {
                    for(int64_t d = 0; d < 2; ++d)
                    {
                        dense.setHostValue(static_cast<bfloat16>(1000.0f), b, h, s, d);
                    }
                }
            }
        }
        // Live lengths: batch 0 has 1 live row, batch 1 has 2 live rows on axis 2.
        const bundle::LiveRows live{2, {1, 2}};
        for(int64_t h = 0; h < 2; ++h)
        {
            for(int64_t d = 0; d < 2; ++d)
            {
                dense.setHostValue(static_cast<bfloat16>(0.5f), 0, h, 0, d);
                dense.setHostValue(static_cast<bfloat16>(-2.25f), 1, h, 0, d);
                dense.setHostValue(static_cast<bfloat16>(1.25f), 1, h, 1, d);
            }
        }
        dense.setHostValue(std::numeric_limits<bfloat16>::quiet_NaN(), 0, 0, 3, 0);
        dense.setHostValue(std::numeric_limits<bfloat16>::infinity(), 1, 1, 3, 1);

        const auto m
            = tol::referenceMaxAbs(dense, DataType::BFLOAT16, ValidationSite::DEVICE, &live);
        ASSERT_TRUE(m.has_value());
        EXPECT_DOUBLE_EQ(*m, 2.25);

        // Zero live rows across all batches returns 0.0 (physics floor applies).
        const bundle::LiveRows emptyLive{2, {0, 0}};
        const auto mEmpty
            = tol::referenceMaxAbs(dense, DataType::BFLOAT16, ValidationSite::HOST, &emptyLive);
        ASSERT_TRUE(mEmpty.has_value());
        EXPECT_DOUBLE_EQ(*mEmpty, 0.0);
    }
}

TEST(TestSdpaDynamicTolerance, HybridDispatcherHandlesStandaloneChainedRaggedAndSinkOutputs)
{
    const auto scratchDir = claimScratchDirectory("sdpa_bwd_hybrid_dispatcher");
    const auto tomlPath = scratchDir.path() / "hybrid.toml";
    {
        std::ofstream out(tomlPath);
        out << "[meta]\nversion = 1\n\n"
            << "[sdpa_bwd_tolerance.bfloat16]\n"
            << "dq_lambda = 3.5\n"
            << "dk_lambda = 2.0\n"
            << "dv_lambda = 1.4\n"
            << "dbias_lambda = 1.5\n"
            << "dsink_lambda = 1.5\n"
            << "ref_dq_lambda = 0.55\n"
            << "ref_dk_lambda = 0.48\n"
            << "ref_dv_lambda = 0.55\n"
            << "ref_dbias_lambda = 0.30\n"
            << "ref_dsink_lambda = 0.55\n";
    }
    const TestSettings settings(tomlPath);

    // Build a standalone SdpaBackward graph with dQ (8), dK (9), dV (10), dBias (11), dSink (12).
    const auto buildBwdAllOutputs = [](bool chained, bool ragged) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> qDims = {2, 4, 64, 64};
        const std::vector<int64_t> kvDims = {2, 2, 64, 64};
        const std::vector<int64_t> statsDims = {2, 4, 64, 1};
        const std::vector<int64_t> biasDims = {1, 4, 64, 64};
        const std::vector<int64_t> sinkDims = {1, 4, 1, 1};
        const std::vector<int64_t> offDims = {3, 1, 1, 1};

        const auto mkStrides = [](const std::vector<int64_t>& d) {
            std::vector<int64_t> s(d.size(), 1);
            for(size_t i = d.size() - 1; i > 0; --i)
            {
                s[i - 1] = s[i] * d[i];
            }
            return s;
        };

        const auto mkT = [&](int64_t uid,
                             const char* name,
                             const std::vector<int64_t>& d,
                             DataType dt,
                             bool isVirt = false,
                             flatbuffers::Optional<int64_t> ragOff = flatbuffers::nullopt) {
            const auto st = mkStrides(d);
            return CreateTensorAttributesDirect(
                b, uid, name, dt, &st, &d, isVirt, TensorValue::NONE, 0, false, ragOff);
        };

        const flatbuffers::Optional<int64_t> offQ
            = ragged ? flatbuffers::Optional<int64_t>(20) : flatbuffers::nullopt;
        const flatbuffers::Optional<int64_t> offKv
            = ragged ? flatbuffers::Optional<int64_t>(21) : flatbuffers::nullopt;

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            mkT(0, "Q", qDims, DataType::BFLOAT16, false, offQ),
            mkT(1, "K", kvDims, DataType::BFLOAT16, false, offKv),
            mkT(2, "V", kvDims, DataType::BFLOAT16, false, offKv),
            mkT(3, "O", qDims, DataType::BFLOAT16, chained, offQ),
            mkT(4, "Stats", statsDims, DataType::FLOAT, chained),
            mkT(5, "dO", qDims, DataType::BFLOAT16, false, offQ),
            mkT(6, "Bias", biasDims, DataType::BFLOAT16),
            mkT(7, "Sink", sinkDims, DataType::BFLOAT16),
            mkT(8, "dQ", qDims, DataType::BFLOAT16, false, offQ),
            mkT(9, "dK", kvDims, DataType::BFLOAT16, false, offKv),
            mkT(10, "dV", kvDims, DataType::BFLOAT16, false, offKv),
            mkT(11, "dBias", biasDims, DataType::BFLOAT16),
            mkT(12, "dSink", sinkDims, DataType::BFLOAT16),
        };
        if(ragged)
        {
            tensors.push_back(mkT(20, "offQ", offDims, DataType::INT32));
            tensors.push_back(mkT(21, "offKv", offDims, DataType::INT32));
        }

        std::vector<flatbuffers::Offset<Node>> nodes;
        if(chained)
        {
            const auto fwd = CreateSdpaAttributes(b,
                                                  0,
                                                  1,
                                                  2,
                                                  3,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::Optional<int64_t>(4),
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::Optional<bool>(true),
                                                  false,
                                                  false,
                                                  false,
                                                  false,
                                                  flatbuffers::nullopt,
                                                  0.125f);
            nodes.push_back(CreateNodeDirect(
                b, "fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, fwd.Union()));
        }
        const auto bwd = CreateSdpaBackwardAttributes(b,
                                                      0,
                                                      1,
                                                      2,
                                                      3,
                                                      5,
                                                      4,
                                                      8,
                                                      9,
                                                      10,
                                                      6,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      11,
                                                      false,
                                                      false,
                                                      false,
                                                      false,
                                                      flatbuffers::nullopt,
                                                      0.125f,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      DiagonalAlignment::TOP_LEFT,
                                                      7,
                                                      12);
        nodes.push_back(CreateNodeDirect(
            b, "bwd", DataType::FLOAT, NodeAttributes::SdpaBackwardAttributes, bwd.Union()));

        const auto g = CreateGraphDirect(b,
                                         "sdpa_bwd_hybrid",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::BFLOAT16,
                                         &tensors,
                                         &nodes);
        b.Finish(g);
        return std::vector<uint8_t>(b.GetBufferPointer(), b.GetBufferPointer() + b.GetSize());
    };

    const auto unitLookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    for(const auto [chained, ragged] :
        std::vector<std::pair<bool, bool>>{{false, false}, {true, false}, {false, true}})
    {
        const auto buf = buildBwdAllOutputs(chained, ragged);
        const fb::GraphWrapper wrap(buf.data(), buf.size());

        int lookupCalls = 0;
        const tol::ReferenceMaxAbsLookup smallRef
            = [&](int64_t, DataType) -> std::optional<double> {
            ++lookupCalls;
            return 0.05;
        };

        tol::DynamicToleranceDispatcher hybridDisp(wrap, unitLookup, &settings, "gfx942", smallRef);
        tol::DynamicToleranceDispatcher o1Disp(wrap, unitLookup, &settings, "gfx942");

        for(const int64_t outUid : {int64_t{8}, int64_t{9}, int64_t{10}, int64_t{11}, int64_t{12}})
        {
            const auto tHybrid = hybridDisp.toleranceFor(outUid, DataType::BFLOAT16);
            const auto tO1 = o1Disp.toleranceFor(outUid, DataType::BFLOAT16);
            ASSERT_TRUE(tHybrid.has_value());
            ASSERT_TRUE(tO1.has_value());
            EXPECT_LT(tHybrid->atol, tO1->atol);
        }
        EXPECT_EQ(lookupCalls, 5);
        // Repeat lookup hits cache (no additional reference scans).
        static_cast<void>(hybridDisp.toleranceFor(10, DataType::BFLOAT16));
        EXPECT_EQ(lookupCalls, 5);

        // No settings -> no refLambda -> refMaxAbsFor is never invoked.
        int noSettingsCalls = 0;
        tol::DynamicToleranceDispatcher defaultDisp(
            wrap, unitLookup, nullptr, "gfx942", [&](int64_t, DataType) -> std::optional<double> {
                ++noSettingsCalls;
                return 0.05;
            });
        EXPECT_TRUE(defaultDisp.toleranceFor(10, DataType::BFLOAT16).has_value());
        EXPECT_EQ(noSettingsCalls, 0);
    }
}

TEST(TestSdpaDynamicTolerance, FwdHybridDispatcherTightensAttentionOutputOnlyAndCachesScan)
{
    const auto settings = writeTempSettings("sdpa_fwd_hybrid_dispatcher",
                                            "[sdpa_fwd_tolerance.bfloat16]\n"
                                            "lambda = 1.0\n"
                                            "ref_lambda = 0.55\n");
    const auto buf = buildSdpaFwdGraph(DataType::BFLOAT16,
                                       DataType::FLOAT,
                                       {2, 4, 64, 128},
                                       {2, 4, 512, 128},
                                       {2, 4, 512, 128},
                                       {2, 4, 64, 128},
                                       0.0883883476f,
                                       true,
                                       true,
                                       true);
    const fb::GraphWrapper wrap(buf.data(), buf.size());
    const auto unitLookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    int lookupCalls = 0;
    const tol::ReferenceMaxAbsLookup smallRef = [&](int64_t, DataType) -> std::optional<double> {
        ++lookupCalls;
        return 0.12;
    };

    tol::DynamicToleranceDispatcher hybridDisp(wrap, unitLookup, &settings, "gfx942", smallRef);
    tol::DynamicToleranceDispatcher o1Disp(wrap, unitLookup, &settings, "gfx942");

    // Attention output O (uid 3) is tightened by ref_lambda and scanned once.
    const auto oHybrid = hybridDisp.toleranceFor(3, DataType::BFLOAT16);
    const auto oO1 = o1Disp.toleranceFor(3, DataType::BFLOAT16);
    ASSERT_TRUE(oHybrid.has_value());
    ASSERT_TRUE(oO1.has_value());
    EXPECT_LT(oHybrid->atol, oO1->atol);
    EXPECT_EQ(lookupCalls, 1);

    // Repeat lookup hits cache.
    static_cast<void>(hybridDisp.toleranceFor(3, DataType::BFLOAT16));
    EXPECT_EQ(lookupCalls, 1);

    // STATS (4), MAX (5), and SUM_EXP (6) remain pure O(1) and never trigger a reference scan.
    for(const int64_t statUid : {int64_t{4}, int64_t{5}, int64_t{6}})
    {
        const auto sHybrid = hybridDisp.toleranceFor(statUid, DataType::FLOAT);
        const auto sO1 = o1Disp.toleranceFor(statUid, DataType::FLOAT);
        ASSERT_TRUE(sHybrid.has_value());
        ASSERT_TRUE(sO1.has_value());
        EXPECT_DOUBLE_EQ(sHybrid->atol, sO1->atol);
    }
    EXPECT_EQ(lookupCalls, 1);

    // Without ref_lambda (e.g. null settings), O never triggers a reference scan.
    int noSettingsCalls = 0;
    tol::DynamicToleranceDispatcher defaultDisp(
        wrap, unitLookup, nullptr, "gfx942", [&](int64_t, DataType) -> std::optional<double> {
            ++noSettingsCalls;
            return 0.12;
        });
    EXPECT_TRUE(defaultDisp.toleranceFor(3, DataType::BFLOAT16).has_value());
    EXPECT_EQ(noSettingsCalls, 0);
}

TEST(TestSdpaDynamicTolerance, BundleHarnessGradesSdpaHybridDenseLiveRowsRaggedAndOverrides)
{
    using ::testing::_;
    using namespace hipdnn_integration_tests;
    namespace fixtures = bundle::fixtures;
    namespace ts = bundle::testing_support;

    ts::ensureTestConfigInitialized();
    const auto scoped = claimScratchDirectory("sdpa_hybrid_harness");
    const auto& tempDir = scoped.path();

    const auto parseReportedAtol
        = [](const std::string& messages, int64_t uid) -> std::optional<double> {
        const std::regex pattern(
            R"(Tensor: [^\n]*\(UID )" + std::to_string(uid)
            + R"(, output\)\n[^\n]*\n  Tolerance: atol=([^ ]+) rtol=([^\s]+))");
        std::smatch match;
        if(!std::regex_search(messages, match, pattern))
        {
            return std::nullopt;
        }
        return std::stod(match[1].str());
    };

    const auto writeSdpaFwdBundle = [&](const std::string& name, bool ragged, bool withLiveRows) {
        using nlohmann::json;
        const auto dir = tempDir / name;
        std::filesystem::create_directories(dir);
        const std::vector<int64_t> dims = {2, 2, 4, 8};
        // BSHD strides when ragged (seq outer to head); BHSD otherwise.
        const std::vector<int64_t> strides
            = ragged ? std::vector<int64_t>{64, 8, 16, 1} : std::vector<int64_t>{64, 32, 8, 1};

        json inputs = {{"q_tensor_uid", 0}, {"k_tensor_uid", 1}, {"v_tensor_uid", 2}};
        for(const auto* k : {"attn_mask_tensor_uid",
                             "scale_tensor_uid",
                             "seq_len_q_tensor_uid",
                             "seq_len_kv_tensor_uid",
                             "seed_tensor_uid",
                             "offset_tensor_uid",
                             "dropout_mask_tensor_uid",
                             "dropout_scale_tensor_uid",
                             "page_table_k_tensor_uid",
                             "page_table_v_tensor_uid",
                             "block_mask_tensor_uid",
                             "sink_token_tensor_uid",
                             "descale_q_tensor_uid",
                             "descale_k_tensor_uid",
                             "descale_v_tensor_uid",
                             "descale_s_tensor_uid",
                             "scale_s_tensor_uid",
                             "scale_o_tensor_uid"})
        {
            inputs[k] = nullptr;
        }
        if(withLiveRows)
        {
            inputs["seq_len_q_tensor_uid"] = 5;
        }
        json outputs = {{"o_tensor_uid", 3},
                        {"stats_tensor_uid", nullptr},
                        {"max_tensor_uid", nullptr},
                        {"sum_exp_tensor_uid", nullptr},
                        {"rng_dump_tensor_uid", nullptr},
                        {"amax_s_tensor_uid", nullptr},
                        {"amax_o_tensor_uid", nullptr}};
        const json attributes = {{"generate_stats", nullptr},
                                 {"alibi_mask", false},
                                 {"padding_mask", withLiveRows},
                                 {"causal_mask", false},
                                 {"causal_mask_bottom_right", false},
                                 {"dropout_probability", nullptr},
                                 {"attn_scale_value", 0.25},
                                 {"left_bound", nullptr},
                                 {"right_bound", nullptr},
                                 {"max_seq_len_kv", nullptr},
                                 {"diagonal_alignment", "TOP_LEFT"},
                                 {"mma_core_mode", "unset"},
                                 {"implementation", "AUTO"}};

        const auto makePrimary = [&](int64_t uid, const char* tname, bool isRaggedTensor) {
            json t = {{"uid", uid},
                      {"name", tname},
                      {"dims", dims},
                      {"strides", strides},
                      {"data_type", "bfloat16"},
                      {"virtual", false}};
            if(isRaggedTensor)
            {
                t["ragged_offset_tensor_uid"] = 4;
                t["ragged_offset_multiplier"] = 1;
            }
            return t;
        };
        json tensors = json::array({makePrimary(0, "q", ragged),
                                    makePrimary(1, "k", false),
                                    makePrimary(2, "v", false),
                                    makePrimary(3, "o", ragged)});
        if(ragged)
        {
            tensors.push_back({{"uid", 4},
                               {"name", "ragged_off"},
                               {"dims", std::vector<int64_t>{3, 1, 1, 1}},
                               {"strides", std::vector<int64_t>{1, 1, 1, 1}},
                               {"data_type", "int32"},
                               {"virtual", false}});
        }
        if(withLiveRows)
        {
            tensors.push_back({{"uid", 5},
                               {"name", "seq_len_q"},
                               {"dims", std::vector<int64_t>{2, 1, 1, 1}},
                               {"strides", std::vector<int64_t>{1, 1, 1, 1}},
                               {"data_type", "int32"},
                               {"virtual", false}});
        }
        const json graph = {{"name", name},
                            {"io_data_type", "bfloat16"},
                            {"compute_data_type", "float"},
                            {"intermediate_data_type", "float"},
                            {"tensors", tensors},
                            {"nodes",
                             json::array({{{"name", "sdpa"},
                                           {"type", "SdpaAttributes"},
                                           {"compute_data_type", "float"},
                                           {"inputs", inputs},
                                           {"outputs", outputs},
                                           {"attributes", attributes}}})}};
        std::ofstream(dir / (name + ".json")) << graph.dump(2);

        if(withLiveRows)
        {
            const json meta
                = {{"format_version", 2},
                   {"operation", "SdpaFwd"},
                   {"seed", 7},
                   {"inputs", {{"5", {{"kind", "values"}, {"values", {2, 1}}, {"repeat", false}}}}},
                   {"live_rows", json::array({{{"uid", 3}, {"axis", 2}, {"lengths", 5}}})}};
            std::ofstream(dir / (name + ".meta.json")) << meta.dump(2);
        }
        else if(ragged)
        {
            // Ragged offsets in elements (BSHD stride[2]=16): batch 0 has 2 rows (32), batch 1 has 1 row (16).
            const json meta
                = {{"format_version", 2},
                   {"operation", "SdpaFwd"},
                   {"seed", 7},
                   {"inputs",
                    {{"4", {{"kind", "values"}, {"values", {0, 32, 48}}, {"repeat", false}}}}}};
            std::ofstream(dir / (name + ".meta.json")) << meta.dump(2);
        }
        else
        {
            fixtures::writeMetadata(dir, name);
        }
        return fixtures::loadWrittenBundle(dir, name);
    };

    const auto runCase = [&](const std::shared_ptr<bundle::IntegrationTestBundle>& b,
                             const TestSettings& settings,
                             float refLiveVal,
                             float engineLiveVal,
                             bool poisonLiveRowsPadding,
                             bool isRagged = false,
                             ValidatorDevice validatorMode = ValidatorDevice::AUTO) {
        ts::HarnessMocks mocks;
        const size_t elemCount = isRagged ? 48U : 128U;
        const auto fillTensor = [](void* ptr,
                                   size_t count,
                                   float liveVal,
                                   bool poisonPad,
                                   bool raggedMode,
                                   bool withNaN) {
            auto* out = static_cast<bfloat16*>(ptr);
            for(size_t i = 0; i < count; ++i)
            {
                out[i] = static_cast<bfloat16>(liveVal);
            }
            if(poisonPad)
            {
                // Pad rows beyond live length: batch 0 s>=2 and batch 1 s>=1 (BHSD).
                for(size_t batch = 0; batch < 2; ++batch)
                {
                    const size_t liveS = (batch == 0) ? 2U : 1U;
                    for(size_t h = 0; h < 2; ++h)
                    {
                        for(size_t s = liveS; s < 4; ++s)
                        {
                            for(size_t d = 0; d < 8; ++d)
                            {
                                const size_t idx = batch * 64 + h * 32 + s * 8 + d;
                                out[idx] = withNaN ? std::numeric_limits<bfloat16>::quiet_NaN()
                                                   : static_cast<bfloat16>(500.0f);
                            }
                        }
                    }
                }
            }
            if(raggedMode && withNaN)
            {
                // RFC 0014 undefined NaN marker inside ragged output must be skipped by referenceMaxAbs.
                out[1] = std::numeric_limits<bfloat16>::quiet_NaN();
            }
        };
        ts::engineWrites(
            mocks.engineRunner,
            [=](VariantPack& pack, float v) {
                fillTensor(pack.at(3), elemCount, v, poisonLiveRowsPadding, isRagged, false);
            },
            engineLiveVal);
        for(auto* ref : {&mocks.cpuReference, &mocks.gpuReference})
        {
            ON_CALL(*ref, execute(_, _, _))
                .WillByDefault([=](void*, size_t, const VariantPack& pack) {
                    fillTensor(
                        pack.at(3), elemCount, refLiveVal, poisonLiveRowsPadding, isRagged, true);
                });
        }

        auto policy = ts::hostPolicy(VerificationMode::CPU);
        policy.testSettings = &settings;
        policy.arch = "gfx942:sramecc+:xnack-";
        policy.validator = validatorMode;
        bundle::IntegrationBundleVerificationHarness harness(mocks.dependencies(std::move(policy)));
        harness.setBundle(b, "sdpa-hybrid-harness");

        ::testing::TestPartResultArray results;
        ts::driveHarness(harness, &results);
        return std::make_pair(ts::anyFailed(results), ts::allMessages(results));
    };

    const auto hybridSettings
        = writeTempSettings("sdpa_hybrid_toml", R"([sdpa_fwd_tolerance.bfloat16]
lambda = 2.0
ref_lambda = 0.55
)");
    const auto o1OnlySettings = writeTempSettings("sdpa_o1_toml", R"([sdpa_fwd_tolerance.bfloat16]
lambda = 2.0
)");
    const auto overrideSettings
        = writeTempSettings("sdpa_override_toml", R"([sdpa_fwd_tolerance.bfloat16]
lambda = 2.0
ref_lambda = 0.55
[[tolerance_overrides]]
filters = ["TestSdpaDynamicTolerance.BundleHarnessGradesSdpaHybrid*"]
atol = 0.5
rtol = 0.25
)");

    // 1. Dense SDPA Fwd hybrid tightens atol strictly below O(1) ceiling.
    const auto denseBundle = writeSdpaFwdBundle("dense_sdpa_fwd", false, false);
    const auto [o1Failed, o1Msg] = runCase(denseBundle, o1OnlySettings, 0.25f, 16.0f, false);
    ASSERT_TRUE(o1Failed) << o1Msg;
    const auto o1Atol = parseReportedAtol(o1Msg, 3);
    ASSERT_TRUE(o1Atol.has_value()) << o1Msg;

    const auto [hybFailed, hybMsg] = runCase(denseBundle, hybridSettings, 0.25f, 16.0f, false);
    ASSERT_TRUE(hybFailed) << hybMsg;
    const auto hybAtol = parseReportedAtol(hybMsg, 3);
    ASSERT_TRUE(hybAtol.has_value()) << hybMsg;
    EXPECT_LT(*hybAtol, *o1Atol);
    const double expectedHyb
        = 0.55 * static_cast<double>(std::numeric_limits<bfloat16>::epsilon()) * 0.25;
    EXPECT_NEAR(*hybAtol, expectedHyb, 1e-4);

    // 2. [[tolerance_overrides]] takes precedence and bypasses hybrid tightening.
    const auto [ovFailed, ovMsg] = runCase(denseBundle, overrideSettings, 0.25f, 16.0f, false);
    ASSERT_TRUE(ovFailed) << ovMsg;
    const auto ovAtol = parseReportedAtol(ovMsg, 3);
    ASSERT_TRUE(ovAtol.has_value()) << ovMsg;
    EXPECT_NEAR(*ovAtol, 0.5, 1e-4);

    // 3. live_rows ignores NaN/garbage in padded rows and tightens to the live refMaxAbs.
    const auto liveBundle = writeSdpaFwdBundle("live_sdpa_fwd", false, true);
    const auto [liveFailed, liveMsg] = runCase(liveBundle, hybridSettings, 0.25f, 16.0f, true);
    ASSERT_TRUE(liveFailed) << liveMsg;
    const auto liveAtol = parseReportedAtol(liveMsg, 3);
    ASSERT_TRUE(liveAtol.has_value()) << liveMsg;
    EXPECT_NEAR(*liveAtol, *hybAtol, 1e-4);

    // 4. Ragged bundle skips RFC 0014 NaN markers and tightens on HOST.
    const auto raggedBundle = writeSdpaFwdBundle("ragged_sdpa_fwd", true, false);
    const auto [ragFailed, ragMsg]
        = runCase(raggedBundle, hybridSettings, 0.25f, 16.0f, false, true);
    ASSERT_TRUE(ragFailed) << ragMsg;
    const auto ragAtol = parseReportedAtol(ragMsg, 3);
    ASSERT_TRUE(ragAtol.has_value()) << ragMsg;
    EXPECT_NEAR(*ragAtol, *hybAtol, 1e-4);
}

// NOLINTEND(readability-identifier-naming)
