// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesMatmul.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesPointwise.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesReduction.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesResample.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "harness/TestSettings.hpp"
#include "harness/ValidationSite.hpp"
#include "harness/bundle/OutputComparison.hpp"
#include "harness/input-init/FillRecipe.hpp"
#include "harness/tolerance/DynamicToleranceCommon.hpp"
#include "harness/tolerance/DynamicToleranceDispatcher.hpp"

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

using namespace hipdnn_flatbuffers_sdk::data_objects;
namespace fb = hipdnn_flatbuffers_sdk::flatbuffer_utilities;
namespace tol = hipdnn_integration_tests::tolerance;
namespace bundle = hipdnn_integration_tests::bundle;
namespace matmul_sdk = hipdnn_test_sdk::utilities::matmul;
namespace pw_sdk = hipdnn_test_sdk::utilities::pointwise;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_integration_tests::FillRecipe;
using hipdnn_integration_tests::TestSettings;
using hipdnn_integration_tests::ValidationSite;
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

} // namespace

TEST(TestCoreOpDynamicTolerance, MatmulPlainAndFusedBiasSwishWithNarrowRoundingAndOverride)
{
    constexpr int64_t A_UID = 0;
    constexpr int64_t B_UID = 1;
    constexpr int64_t C_UID = 2;
    constexpr int64_t BIAS_UID = 3;
    constexpr int64_t ADD_OUT_UID = 4;
    constexpr int64_t OUT_UID = 5;

    const auto buildMatmulGraph = [=](bool fused, DataType intermediateType) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> aDims = {4, 64};
        const std::vector<int64_t> bDims = {64, 8};
        const std::vector<int64_t> cDims = {4, 8};
        const std::vector<int64_t> biasDims = {1, 8};
        const std::vector<int64_t> ones = {1, 1};

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, A_UID, "a", DataType::BFLOAT16, &ones, &aDims, false),
            CreateTensorAttributesDirect(b, B_UID, "b", DataType::BFLOAT16, &ones, &bDims, false),
            CreateTensorAttributesDirect(
                b, C_UID, "c", fused ? intermediateType : DataType::BFLOAT16, &ones, &cDims, fused),
        };
        std::vector<flatbuffers::Offset<Node>> nodes;
        const auto matmul = CreateMatmulAttributes(b, A_UID, B_UID, C_UID);
        nodes.push_back(CreateNodeDirect(
            b, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmul.Union()));

        if(fused)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, BIAS_UID, "bias", DataType::BFLOAT16, &ones, &biasDims, false));
            tensors.push_back(CreateTensorAttributesDirect(
                b, ADD_OUT_UID, "add_out", intermediateType, &ones, &cDims, true));
            tensors.push_back(CreateTensorAttributesDirect(
                b, OUT_UID, "out", DataType::BFLOAT16, &ones, &cDims, false));

            const auto add = CreatePointwiseAttributes(b,
                                                       PointwiseMode::ADD,
                                                       flatbuffers::nullopt,
                                                       flatbuffers::nullopt,
                                                       flatbuffers::nullopt,
                                                       flatbuffers::nullopt,
                                                       C_UID,
                                                       BIAS_UID,
                                                       flatbuffers::nullopt,
                                                       ADD_OUT_UID);
            const auto swish = CreatePointwiseAttributes(b,
                                                         PointwiseMode::SWISH_FWD,
                                                         flatbuffers::nullopt,
                                                         flatbuffers::nullopt,
                                                         flatbuffers::nullopt,
                                                         flatbuffers::nullopt,
                                                         ADD_OUT_UID,
                                                         flatbuffers::nullopt,
                                                         flatbuffers::nullopt,
                                                         OUT_UID);
            nodes.push_back(CreateNodeDirect(
                b, "add", DataType::FLOAT, NodeAttributes::PointwiseAttributes, add.Union()));
            nodes.push_back(CreateNodeDirect(
                b, "swish", DataType::FLOAT, NodeAttributes::PointwiseAttributes, swish.Union()));
        }

        const auto graph = CreateGraphDirect(
            b, "matmul", DataType::FLOAT, DataType::BFLOAT16, DataType::BFLOAT16, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    // Plain matmul matches SDK formula directly.
    const auto plainBuf = buildMatmulGraph(false, DataType::FLOAT);
    const fb::GraphWrapper plainWrapper(plainBuf.data(), plainBuf.size());
    tol::DynamicToleranceDispatcher plainDispatcher(plainWrapper, lookup, nullptr, "");
    const auto plainTol = plainDispatcher.toleranceFor(C_UID, DataType::BFLOAT16);
    ASSERT_TRUE(plainTol.has_value());
    const double expectedSigma = std::sqrt(64.0 * (1.0 / 3.0) * (1.0 / 3.0));
    const auto sdkPlainTol
        = matmul_sdk::calculateMatmulOutputTolerance<hipdnn_data_sdk::types::bfloat16>(
            64, expectedSigma);
    EXPECT_DOUBLE_EQ(plainTol->atol, sdkPlainTol.atol);
    EXPECT_DOUBLE_EQ(plainTol->rtol, sdkPlainTol.rtol);

    // Fused Bias + Swish with BFLOAT16 intermediates adds rounding points vs FLOAT intermediates.
    const auto fusedFloatBuf = buildMatmulGraph(true, DataType::FLOAT);
    const auto fusedBf16Buf = buildMatmulGraph(true, DataType::BFLOAT16);
    const fb::GraphWrapper fusedFloatWrapper(fusedFloatBuf.data(), fusedFloatBuf.size());
    const fb::GraphWrapper fusedBf16Wrapper(fusedBf16Buf.data(), fusedBf16Buf.size());
    tol::DynamicToleranceDispatcher floatIntermDispatcher(fusedFloatWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher bf16IntermDispatcher(fusedBf16Wrapper, lookup, nullptr, "");
    const auto fusedFloatTol = floatIntermDispatcher.toleranceFor(OUT_UID, DataType::BFLOAT16);
    const auto fusedBf16Tol = bf16IntermDispatcher.toleranceFor(OUT_UID, DataType::BFLOAT16);
    ASSERT_TRUE(fusedFloatTol.has_value());
    ASSERT_TRUE(fusedBf16Tol.has_value());
    EXPECT_GT(fusedBf16Tol->atol, fusedFloatTol->atol);

    // Settings override via [matmul_tolerance.bfloat16] and arch-scoped sub-table.
    const auto settings = writeTempSettings("core_op_matmul_override", R"(
[matmul_tolerance.bfloat16]
lambda = 5.0

[matmul_tolerance.bfloat16.gfx942]
lambda = 12.0
)");
    tol::DynamicToleranceDispatcher genericDisp(plainWrapper, lookup, &settings, "gfx90a");
    tol::DynamicToleranceDispatcher archDisp(
        plainWrapper, lookup, &settings, "gfx942:sramecc+:xnack-");
    const auto genericTol = genericDisp.toleranceFor(C_UID, DataType::BFLOAT16);
    const auto archTol = archDisp.toleranceFor(C_UID, DataType::BFLOAT16);
    ASSERT_TRUE(genericTol.has_value());
    ASSERT_TRUE(archTol.has_value());
    EXPECT_GT(genericTol->atol, plainTol->atol);
    EXPECT_GT(archTol->atol, genericTol->atol);
}

TEST(TestCoreOpDynamicTolerance, MatmulRejectsConstantOperandsNarrowComputeAndBlockScaleNode)
{
    constexpr int64_t A_RAW_UID = 0;
    constexpr int64_t SCALE_UID = 1;
    constexpr int64_t A_UID = 2;
    constexpr int64_t B_UID = 3;
    constexpr int64_t C_UID = 4;

    const auto buildSimpleMatmul = [](DataType computeType) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> dims = {4, 4};
        const std::vector<int64_t> ones = {1, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, A_UID, "a", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, B_UID, "b", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, C_UID, "c", DataType::FLOAT, &ones, &dims, false),
        };
        const auto matmul = CreateMatmulAttributes(b, A_UID, B_UID, C_UID);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "matmul", computeType, NodeAttributes::MatmulAttributes, matmul.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "matmul", computeType, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    // Both operands constant -> nullopt.
    {
        const auto buf = buildSimpleMatmul(DataType::FLOAT);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        const tol::InputMomentsLookup constLookup
            = [](int64_t) -> std::optional<tol::InputMoments> {
            return tol::recipeMoments(FillRecipe::fixed(1.0f));
        };
        tol::DynamicToleranceDispatcher dispatcher(wrapper, constLookup, nullptr, "");
        EXPECT_FALSE(dispatcher.toleranceFor(C_UID, DataType::FLOAT).has_value());
    }

    // Non-float compute -> nullopt.
    {
        const auto buf = buildSimpleMatmul(DataType::HALF);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        const tol::InputMomentsLookup lookup
            = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };
        tol::DynamicToleranceDispatcher dispatcher(wrapper, lookup, nullptr, "");
        EXPECT_FALSE(dispatcher.toleranceFor(C_UID, DataType::FLOAT).has_value());
    }

    // Upstream BlockScaleDequantizeAttributes -> nullopt.
    {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> dims = {4, 4};
        const std::vector<int64_t> scaleDims = {1, 1};
        const std::vector<int64_t> ones = {1, 1};
        const std::vector<int32_t> blockSize = {1, 4};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(
                b, A_RAW_UID, "a_raw", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(
                b, SCALE_UID, "scale", DataType::FLOAT, &ones, &scaleDims, false),
            CreateTensorAttributesDirect(b, A_UID, "a", DataType::FLOAT, &ones, &dims, true),
            CreateTensorAttributesDirect(b, B_UID, "b", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, C_UID, "c", DataType::FLOAT, &ones, &dims, false),
        };
        const auto dequant = CreateBlockScaleDequantizeAttributesDirect(
            b, A_RAW_UID, SCALE_UID, A_UID, &blockSize);
        const auto matmul = CreateMatmulAttributes(b, A_UID, B_UID, C_UID);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(b,
                             "dequant",
                             DataType::FLOAT,
                             NodeAttributes::BlockScaleDequantizeAttributes,
                             dequant.Union()),
            CreateNodeDirect(
                b, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmul.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "bs_matmul", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());
        const tol::InputMomentsLookup lookup
            = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };
        tol::DynamicToleranceDispatcher dispatcher(wrapper, lookup, nullptr, "");
        EXPECT_FALSE(dispatcher.toleranceFor(C_UID, DataType::FLOAT).has_value());
    }
}

TEST(TestCoreOpDynamicTolerance, ReductionCoversAllNineModesHighPrecisionComputeAndSettingsOverride)
{
    constexpr int64_t IN_UID = 0;
    constexpr int64_t OUT_UID = 1;

    const auto buildReductionGraph = [](ReductionMode mode,
                                        DataType inType,
                                        DataType outType,
                                        DataType computeType,
                                        const std::vector<int64_t>& inDims,
                                        const std::vector<int64_t>& outDims) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, IN_UID, "in", inType, &ones, &inDims, false),
            CreateTensorAttributesDirect(b, OUT_UID, "out", outType, &ones, &outDims, false),
        };
        const auto red = CreateReductionAttributes(b, mode, IN_UID, OUT_UID);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "red", computeType, NodeAttributes::ReductionAttributes, red.Union()),
        };
        const auto graph
            = CreateGraphDirect(b, "red", computeType, inType, outType, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    // Selection modes: exact when same input/output type, rounded when cast.
    for(const auto selMode : {ReductionMode::MIN_OP, ReductionMode::MAX_OP, ReductionMode::AMAX})
    {
        const auto sameBuf = buildReductionGraph(
            selMode, DataType::HALF, DataType::HALF, DataType::FLOAT, {2, 4, 8, 8}, {2, 1, 1, 1});
        const fb::GraphWrapper sameWrapper(sameBuf.data(), sameBuf.size());
        tol::DynamicToleranceDispatcher sameDisp(sameWrapper, lookup, nullptr, "");
        const auto sameTol = sameDisp.toleranceFor(OUT_UID, DataType::HALF);
        ASSERT_TRUE(sameTol.has_value());
        EXPECT_DOUBLE_EQ(sameTol->atol, 0.0);
        EXPECT_DOUBLE_EQ(sameTol->rtol, 0.0);

        const auto castBuf = buildReductionGraph(
            selMode, DataType::FLOAT, DataType::HALF, DataType::FLOAT, {2, 4, 8, 8}, {2, 1, 1, 1});
        const fb::GraphWrapper castWrapper(castBuf.data(), castBuf.size());
        tol::DynamicToleranceDispatcher castDisp(castWrapper, lookup, nullptr, "");
        const auto castTol = castDisp.toleranceFor(OUT_UID, DataType::HALF);
        ASSERT_TRUE(castTol.has_value());
        EXPECT_GT(castTol->atol, 0.0);
        EXPECT_GT(castTol->rtol, 0.0);
    }

    // All arithmetic modes succeed and DOUBLE compute tightens tolerance vs FLOAT compute.
    for(const auto arithMode : {ReductionMode::ADD,
                                ReductionMode::AVG,
                                ReductionMode::NORM1,
                                ReductionMode::NORM2,
                                ReductionMode::MUL,
                                ReductionMode::MUL_NO_ZEROS})
    {
        const auto f32Buf = buildReductionGraph(arithMode,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                {2, 4, 8, 8},
                                                {2, 1, 1, 1});
        const auto f64Buf = buildReductionGraph(arithMode,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::DOUBLE,
                                                {2, 4, 8, 8},
                                                {2, 1, 1, 1});
        const fb::GraphWrapper f32Wrapper(f32Buf.data(), f32Buf.size());
        const fb::GraphWrapper f64Wrapper(f64Buf.data(), f64Buf.size());
        tol::DynamicToleranceDispatcher f32Disp(f32Wrapper, lookup, nullptr, "");
        tol::DynamicToleranceDispatcher f64Disp(f64Wrapper, lookup, nullptr, "");
        const auto f32Tol = f32Disp.toleranceFor(OUT_UID, DataType::FLOAT);
        const auto f64Tol = f64Disp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(f32Tol.has_value());
        ASSERT_TRUE(f64Tol.has_value());
        EXPECT_LT(f64Tol->atol, f32Tol->atol);
        EXPECT_LT(f64Tol->rtol, f32Tol->rtol);
    }

    // Settings override via [reduction_tolerance.float].
    const auto settings = writeTempSettings("core_op_reduction_override", R"(
[reduction_tolerance.float]
summation_order = 16.0
)");
    const auto addBuf = buildReductionGraph(ReductionMode::ADD,
                                            DataType::FLOAT,
                                            DataType::FLOAT,
                                            DataType::FLOAT,
                                            {2, 4, 8, 8},
                                            {2, 1, 1, 1});
    const fb::GraphWrapper addWrapper(addBuf.data(), addBuf.size());
    tol::DynamicToleranceDispatcher defaultAddDisp(addWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher overrideAddDisp(addWrapper, lookup, &settings, "");
    const auto defaultAddTol = defaultAddDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    const auto overrideAddTol = overrideAddDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    ASSERT_TRUE(defaultAddTol.has_value());
    ASSERT_TRUE(overrideAddTol.has_value());
    EXPECT_GT(overrideAddTol->atol, defaultAddTol->atol);
    EXPECT_GT(overrideAddTol->rtol, defaultAddTol->rtol);

    // Constant-fill ADD, AVG, NORM1, and NORM2 fall back to nullopt, while non-constant NORM1/NORM2
    // still succeed.
    const tol::InputMomentsLookup constLookup = [](int64_t) -> std::optional<tol::InputMoments> {
        return tol::recipeMoments(FillRecipe::fixed(0.1f));
    };
    for(const auto constMode :
        {ReductionMode::ADD, ReductionMode::AVG, ReductionMode::NORM1, ReductionMode::NORM2})
    {
        const auto constBuf = buildReductionGraph(constMode,
                                                  DataType::FLOAT,
                                                  DataType::FLOAT,
                                                  DataType::FLOAT,
                                                  {2, 4, 8, 8},
                                                  {2, 1, 1, 1});
        const fb::GraphWrapper constWrapper(constBuf.data(), constBuf.size());
        tol::DynamicToleranceDispatcher constDisp(constWrapper, constLookup, nullptr, "");
        EXPECT_FALSE(constDisp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
        if(constMode == ReductionMode::NORM1 || constMode == ReductionMode::NORM2)
        {
            tol::DynamicToleranceDispatcher nonConstDisp(constWrapper, lookup, nullptr, "");
            EXPECT_TRUE(nonConstDisp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
        }
    }
    // Huge-K MUL (k * uC >= 0.05) falls back to nullopt.
    const auto hugeMulBuf = buildReductionGraph(ReductionMode::MUL,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                {1, 1000, 1000, 1},
                                                {1, 1, 1, 1});
    const fb::GraphWrapper hugeMulWrapper(hugeMulBuf.data(), hugeMulBuf.size());
    tol::DynamicToleranceDispatcher hugeMulDisp(hugeMulWrapper, lookup, nullptr, "");
    EXPECT_FALSE(hugeMulDisp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
}

TEST(TestCoreOpDynamicTolerance, ResampleForwardAndBackwardBorderWindowIndexAndSettingsOverride)
{
    constexpr int64_t IN_UID = 0;
    constexpr int64_t OUT_UID = 1;
    constexpr int64_t IDX_UID = 2;

    const auto buildResampleFwd = [=](ResampleMode mode,
                                      PaddingMode padMode,
                                      const std::vector<int64_t>& inDims,
                                      const std::vector<int64_t>& outDims,
                                      const std::vector<int64_t>& prePad,
                                      const std::vector<int64_t>& postPad,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& window,
                                      bool withIndex) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, IN_UID, "x", DataType::FLOAT, &ones, &inDims, false),
            CreateTensorAttributesDirect(b, OUT_UID, "y", DataType::FLOAT, &ones, &outDims, false),
        };
        if(withIndex)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, IDX_UID, "idx", DataType::INT32, &ones, &outDims, false));
        }
        const auto resample = CreateResampleFwdAttributesDirect(
            b,
            IN_UID,
            OUT_UID,
            withIndex ? flatbuffers::Optional<int64_t>(IDX_UID) : flatbuffers::nullopt,
            &prePad,
            &postPad,
            &stride,
            &window,
            mode,
            padMode,
            withIndex ? flatbuffers::Optional<bool>(true) : flatbuffers::nullopt);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(b,
                             "resample_fwd",
                             DataType::FLOAT,
                             NodeAttributes::ResampleFwdAttributes,
                             resample.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "resample_fwd", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto buildResampleBwd = [](ResampleMode mode,
                                     const std::vector<int64_t>& dyDims,
                                     const std::vector<int64_t>& dxDims,
                                     const std::vector<int64_t>& prePad,
                                     const std::vector<int64_t>& postPad,
                                     const std::vector<int64_t>& stride,
                                     const std::vector<int64_t>& window) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, IN_UID, "dy", DataType::FLOAT, &ones, &dyDims, false),
            CreateTensorAttributesDirect(b, OUT_UID, "dx", DataType::FLOAT, &ones, &dxDims, false),
        };
        const auto resample = CreateResampleBwdAttributesDirect(b,
                                                                IN_UID,
                                                                OUT_UID,
                                                                flatbuffers::nullopt,
                                                                &prePad,
                                                                &postPad,
                                                                &stride,
                                                                &window,
                                                                mode,
                                                                PaddingMode::ZERO_PAD);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(b,
                             "resample_bwd",
                             DataType::FLOAT,
                             NodeAttributes::ResampleBwdAttributes,
                             resample.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "resample_bwd", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const tol::InputMomentsLookup lookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    // Analytical border W_min: padded 5x5 with w=3, s=2, pre=1, out=3x3 -> W_min = 4 < W = 9,
    // giving wider atol than non-padded 7x7 with w=3, s=2, pre=0, out=3x3 where W_min = 9.
    const auto paddedAvgBuf = buildResampleFwd(ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                               PaddingMode::ZERO_PAD,
                                               {1, 4, 5, 5},
                                               {1, 4, 3, 3},
                                               {1, 1},
                                               {1, 1},
                                               {2, 2},
                                               {3, 3},
                                               false);
    const auto unpaddedAvgBuf = buildResampleFwd(ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                                 PaddingMode::ZERO_PAD,
                                                 {1, 4, 7, 7},
                                                 {1, 4, 3, 3},
                                                 {0, 0},
                                                 {0, 0},
                                                 {2, 2},
                                                 {3, 3},
                                                 false);
    const fb::GraphWrapper paddedWrapper(paddedAvgBuf.data(), paddedAvgBuf.size());
    const fb::GraphWrapper unpaddedWrapper(unpaddedAvgBuf.data(), unpaddedAvgBuf.size());
    tol::DynamicToleranceDispatcher paddedDisp(paddedWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher unpaddedDisp(unpaddedWrapper, lookup, nullptr, "");
    const auto paddedTol = paddedDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    const auto unpaddedTol = unpaddedDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    ASSERT_TRUE(paddedTol.has_value());
    ASSERT_TRUE(unpaddedTol.has_value());
    EXPECT_GT(paddedTol->atol, unpaddedTol->atol);

    // AVGPOOL_INCLUDE_PADDING forward & backward.
    const auto inclFwdBuf = buildResampleFwd(ResampleMode::AVGPOOL_INCLUDE_PADDING,
                                             PaddingMode::ZERO_PAD,
                                             {1, 4, 5, 5},
                                             {1, 4, 3, 3},
                                             {1, 1},
                                             {1, 1},
                                             {2, 2},
                                             {3, 3},
                                             false);
    const fb::GraphWrapper inclFwdWrapper(inclFwdBuf.data(), inclFwdBuf.size());
    tol::DynamicToleranceDispatcher inclFwdDisp(inclFwdWrapper, lookup, nullptr, "");
    EXPECT_TRUE(inclFwdDisp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());

    // MAXPOOL with INT32 index output: y gets tolerance (0, 0), index output gets nullopt.
    const auto maxIdxBuf = buildResampleFwd(ResampleMode::MAXPOOL,
                                            PaddingMode::NEG_INF_PAD,
                                            {1, 4, 5, 5},
                                            {1, 4, 3, 3},
                                            {1, 1},
                                            {1, 1},
                                            {2, 2},
                                            {3, 3},
                                            true);
    const fb::GraphWrapper maxIdxWrapper(maxIdxBuf.data(), maxIdxBuf.size());
    tol::DynamicToleranceDispatcher maxIdxDisp(maxIdxWrapper, lookup, nullptr, "");
    const auto maxTol = maxIdxDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    ASSERT_TRUE(maxTol.has_value());
    EXPECT_DOUBLE_EQ(maxTol->atol, 0.0);
    EXPECT_DOUBLE_EQ(maxTol->rtol, 0.0);
    EXPECT_FALSE(maxIdxDisp.toleranceFor(IDX_UID, DataType::INT32).has_value());

    // NEG_INF_PAD with all-padding window (pre=3, w=3 -> validAt(0) == 0) returns nullopt.
    const auto allPadBuf = buildResampleFwd(ResampleMode::MAXPOOL,
                                            PaddingMode::NEG_INF_PAD,
                                            {1, 4, 5, 5},
                                            {1, 4, 3, 3},
                                            {3, 3},
                                            {3, 3},
                                            {2, 2},
                                            {3, 3},
                                            false);
    const fb::GraphWrapper allPadWrapper(allPadBuf.data(), allPadBuf.size());
    tol::DynamicToleranceDispatcher allPadDisp(allPadWrapper, lookup, nullptr, "");
    EXPECT_FALSE(allPadDisp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());

    // ResampleBwd across MAXPOOL (overlapping), AVGPOOL_EXCLUDE_PADDING, AVGPOOL_INCLUDE_PADDING.
    for(const auto bwdMode : {ResampleMode::MAXPOOL,
                              ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                              ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        const auto bwdBuf
            = buildResampleBwd(bwdMode, {1, 4, 3, 3}, {1, 4, 5, 5}, {1, 1}, {1, 1}, {2, 2}, {3, 3});
        const fb::GraphWrapper bwdWrapper(bwdBuf.data(), bwdBuf.size());
        tol::DynamicToleranceDispatcher bwdDisp(bwdWrapper, lookup, nullptr, "");
        const auto bwdTol = bwdDisp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(bwdTol.has_value());
        EXPECT_GT(bwdTol->atol, 0.0);
    }

    // Settings overrides for both [resample_fwd_tolerance.float] and [resample_bwd_tolerance.float].
    const auto settings = writeTempSettings("core_op_resample_override", R"(
[resample_fwd_tolerance.float]
summation_order = 12.0

[resample_bwd_tolerance.float]
summation_order = 14.0
)");
    tol::DynamicToleranceDispatcher fwdOverrideDisp(paddedWrapper, lookup, &settings, "");
    const auto fwdOverrideTol = fwdOverrideDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    ASSERT_TRUE(fwdOverrideTol.has_value());
    EXPECT_GT(fwdOverrideTol->atol, paddedTol->atol);

    const auto bwdBuf = buildResampleBwd(ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                         {1, 4, 3, 3},
                                         {1, 4, 5, 5},
                                         {1, 1},
                                         {1, 1},
                                         {2, 2},
                                         {3, 3});
    const fb::GraphWrapper bwdWrapper(bwdBuf.data(), bwdBuf.size());
    tol::DynamicToleranceDispatcher bwdDefaultDisp(bwdWrapper, lookup, nullptr, "");
    tol::DynamicToleranceDispatcher bwdOverrideDisp(bwdWrapper, lookup, &settings, "");
    const auto bwdDefaultTol = bwdDefaultDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    const auto bwdOverrideTol = bwdOverrideDisp.toleranceFor(OUT_UID, DataType::FLOAT);
    ASSERT_TRUE(bwdDefaultTol.has_value());
    ASSERT_TRUE(bwdOverrideTol.has_value());
    EXPECT_GT(bwdOverrideTol->atol, bwdDefaultTol->atol);
}

TEST(TestCoreOpDynamicTolerance, PointwiseStandaloneClassesLeakyReluSelectAndSettingsOverride)
{
    constexpr int64_t IN0_UID = 0;
    constexpr int64_t IN1_UID = 1;
    constexpr int64_t IN2_UID = 2;
    constexpr int64_t OUT_UID = 3;

    const auto buildPointwise = [=](PointwiseMode mode,
                                    DataType outType,
                                    bool hasIn1,
                                    bool hasIn2,
                                    DataType in2Type,
                                    flatbuffers::Optional<float> reluSlope = flatbuffers::nullopt) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> dims = {2, 8};
        const std::vector<int64_t> ones = {1, 1};
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, IN0_UID, "in0", outType, &ones, &dims, false),
            CreateTensorAttributesDirect(b, OUT_UID, "out", outType, &ones, &dims, false),
        };
        if(hasIn1)
        {
            tensors.push_back(
                CreateTensorAttributesDirect(b, IN1_UID, "in1", outType, &ones, &dims, false));
        }
        if(hasIn2)
        {
            tensors.push_back(
                CreateTensorAttributesDirect(b, IN2_UID, "in2", in2Type, &ones, &dims, false));
        }
        const auto pw = CreatePointwiseAttributes(
            b,
            mode,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            reluSlope,
            flatbuffers::nullopt,
            IN0_UID,
            hasIn1 ? flatbuffers::Optional<int64_t>(IN1_UID) : flatbuffers::nullopt,
            hasIn2 ? flatbuffers::Optional<int64_t>(IN2_UID) : flatbuffers::nullopt,
            OUT_UID);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "pw", DataType::FLOAT, NodeAttributes::PointwiseAttributes, pw.Union()),
        };
        const auto graph
            = CreateGraphDirect(b, "pw", DataType::FLOAT, outType, outType, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const tol::InputMomentsLookup unitLookup
        = [](int64_t) -> std::optional<tol::InputMoments> { return freeUnitMoments(); };

    // Plain RELU_FWD and RELU_BWD: BITWISE exact (0, 0).
    for(const auto reluMode : {PointwiseMode::RELU_FWD, PointwiseMode::RELU_BWD})
    {
        const auto buf = buildPointwise(
            reluMode, DataType::FLOAT, reluMode == PointwiseMode::RELU_BWD, false, DataType::FLOAT);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        tol::DynamicToleranceDispatcher disp(wrapper, unitLookup, nullptr, "");
        const auto t = disp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(t.has_value());
        EXPECT_DOUBLE_EQ(t->atol, 0.0);
        EXPECT_DOUBLE_EQ(t->rtol, 0.0);
    }

    // Leaky RELU_FWD and RELU_BWD: non-zero slope overrides to LINEAR (non-zero tolerance).
    for(const auto reluMode : {PointwiseMode::RELU_FWD, PointwiseMode::RELU_BWD})
    {
        const auto buf = buildPointwise(reluMode,
                                        DataType::FLOAT,
                                        reluMode == PointwiseMode::RELU_BWD,
                                        false,
                                        DataType::FLOAT,
                                        0.01f);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        tol::DynamicToleranceDispatcher disp(wrapper, unitLookup, nullptr, "");
        const auto t = disp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(t.has_value());
        EXPECT_GT(t->atol, 0.0);
        EXPECT_GT(t->rtol, 0.0);
    }

    // BINARY_SELECT with BOOLEAN in_2 mask succeeds without querying momentsFor(IN2_UID).
    {
        const auto buf = buildPointwise(
            PointwiseMode::BINARY_SELECT, DataType::FLOAT, true, true, DataType::BOOLEAN);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        bool queriedIn2 = false;
        const tol::InputMomentsLookup selectLookup
            = [&](int64_t uid) -> std::optional<tol::InputMoments> {
            if(uid == IN2_UID)
            {
                queriedIn2 = true;
                return std::nullopt;
            }
            return freeUnitMoments();
        };
        tol::DynamicToleranceDispatcher disp(wrapper, selectLookup, nullptr, "");
        const auto t = disp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(t.has_value());
        EXPECT_FALSE(queriedIn2);
        EXPECT_DOUBLE_EQ(t->atol, 0.0);
        EXPECT_DOUBLE_EQ(t->rtol, 0.0);
    }

    // Bounded SIGMOID_FWD outputScale == 1.0 even when input maxAbs is large.
    {
        const auto buf = buildPointwise(
            PointwiseMode::SIGMOID_FWD, DataType::FLOAT, false, false, DataType::FLOAT);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        const tol::InputMomentsLookup largeLookup
            = [](int64_t) -> std::optional<tol::InputMoments> {
            return tol::recipeMoments(FillRecipe::free(-10.0f, 10.0f));
        };
        tol::DynamicToleranceDispatcher disp(wrapper, largeLookup, nullptr, "");
        const auto t = disp.toleranceFor(OUT_UID, DataType::FLOAT);
        const auto expected = pw_sdk::calculatePointwiseOutputTolerance<float>(
            pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_FWD, 1.0, true, false);
        ASSERT_TRUE(t.has_value());
        EXPECT_DOUBLE_EQ(t->atol, expected.atol);
        EXPECT_DOUBLE_EQ(t->rtol, expected.rtol);
    }

    // Unbounded ADD, EXP and backward SIGMOID_BWD, TANH_BWD, GELU_BWD.
    {
        const auto addBuf
            = buildPointwise(PointwiseMode::ADD, DataType::FLOAT, true, false, DataType::FLOAT);
        const fb::GraphWrapper addWrapper(addBuf.data(), addBuf.size());
        tol::DynamicToleranceDispatcher addDisp(addWrapper, unitLookup, nullptr, "");
        const auto addTol = addDisp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(addTol.has_value());
        EXPECT_GT(addTol->atol, 0.0);

        const auto expBuf
            = buildPointwise(PointwiseMode::EXP, DataType::FLOAT, false, false, DataType::FLOAT);
        const fb::GraphWrapper expWrapper(expBuf.data(), expBuf.size());
        tol::DynamicToleranceDispatcher expDisp(expWrapper, unitLookup, nullptr, "");
        EXPECT_TRUE(expDisp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());

        for(const auto bwdMode :
            {PointwiseMode::SIGMOID_BWD, PointwiseMode::TANH_BWD, PointwiseMode::GELU_BWD})
        {
            const auto bwdBuf
                = buildPointwise(bwdMode, DataType::FLOAT, true, false, DataType::FLOAT);
            const fb::GraphWrapper bwdWrapper(bwdBuf.data(), bwdBuf.size());
            tol::DynamicToleranceDispatcher bwdDisp(bwdWrapper, unitLookup, nullptr, "");
            const auto bwdTol = bwdDisp.toleranceFor(OUT_UID, DataType::FLOAT);
            ASSERT_TRUE(bwdTol.has_value());
            EXPECT_GT(bwdTol->atol, 0.0);
        }

        // Settings override via [pointwise_tolerance.float].
        const auto settings = writeTempSettings("core_op_pointwise_override", R"(
[pointwise_tolerance.float]
lambda = 10.0
)");
        tol::DynamicToleranceDispatcher overrideDisp(addWrapper, unitLookup, &settings, "");
        const auto overrideTol = overrideDisp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(overrideTol.has_value());
        EXPECT_GT(overrideTol->atol, addTol->atol);
    }
}

TEST(TestCoreOpDynamicTolerance, PointwiseRejectsSingularitiesNonFiniteInputsMultiNodeAndMaskOutput)
{
    constexpr int64_t IN0_UID = 0;
    constexpr int64_t IN1_UID = 1;
    constexpr int64_t MID_UID = 2;
    constexpr int64_t OUT_UID = 3;

    const auto buildSingle = [=](PointwiseMode mode,
                                 DataType outType,
                                 bool hasIn1,
                                 flatbuffers::Optional<float> slope = flatbuffers::nullopt,
                                 flatbuffers::Optional<float> eluAlpha = flatbuffers::nullopt) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> dims = {2, 8};
        const std::vector<int64_t> ones = {1, 1};
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, IN0_UID, "in0", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, OUT_UID, "out", outType, &ones, &dims, false),
        };
        if(hasIn1)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, IN1_UID, "in1", DataType::FLOAT, &ones, &dims, false));
        }
        const auto pw = CreatePointwiseAttributes(b,
                                                  mode,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  slope,
                                                  flatbuffers::nullopt,
                                                  IN0_UID,
                                                  hasIn1 ? flatbuffers::Optional<int64_t>(IN1_UID)
                                                         : flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  OUT_UID,
                                                  flatbuffers::nullopt,
                                                  eluAlpha);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "pw", DataType::FLOAT, NodeAttributes::PointwiseAttributes, pw.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "pw", DataType::FLOAT, DataType::FLOAT, outType, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto checkRejected = [&](PointwiseMode mode,
                                   bool hasIn1,
                                   const tol::InputMoments& in0M,
                                   const tol::InputMoments& in1M) {
        const auto buf = buildSingle(mode, DataType::FLOAT, hasIn1);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        const tol::InputMomentsLookup lookup
            = [&](int64_t uid) -> std::optional<tol::InputMoments> {
            return (uid == IN0_UID) ? in0M : in1M;
        };
        tol::DynamicToleranceDispatcher disp(wrapper, lookup, nullptr, "");
        EXPECT_FALSE(disp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
    };

    const tol::InputMoments safePos = tol::recipeMoments(FillRecipe::free(0.5f, 2.0f));
    const tol::InputMoments crossingZero = tol::recipeMoments(FillRecipe::free(-1.0f, 1.0f));
    const tol::InputMoments nearZero = tol::recipeMoments(FillRecipe::free(5e-4f, 1.0f));
    const tol::InputMoments boundaryLog = tol::recipeMoments(FillRecipe::free(1e-3f, 2.0f));
    const tol::InputMoments largeTan = tol::recipeMoments(FillRecipe::free(-1.5f, 1.5f));
    const tol::InputMoments largeExp = tol::recipeMoments(FillRecipe::free(-1.0f, 10.1f));

    // Singularity guards.
    checkRejected(PointwiseMode::DIV, true, safePos, crossingZero);
    checkRejected(PointwiseMode::DIV, true, safePos, nearZero);
    checkRejected(PointwiseMode::RECIPROCAL, false, crossingZero, safePos);
    checkRejected(PointwiseMode::RECIPROCAL, false, nearZero, safePos);
    checkRejected(PointwiseMode::LOG, false, boundaryLog, safePos);
    checkRejected(PointwiseMode::SQRT, false, boundaryLog, safePos);
    checkRejected(PointwiseMode::RSQRT, false, boundaryLog, safePos);
    checkRejected(PointwiseMode::TAN, false, largeTan, safePos);
    checkRejected(PointwiseMode::EXP, false, largeExp, safePos);

    // Non-finite attribute (NaN slope / elu_alpha).
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    {
        const auto nanSlopeBuf
            = buildSingle(PointwiseMode::RELU_FWD, DataType::FLOAT, false, nanVal);
        const fb::GraphWrapper wrapper(nanSlopeBuf.data(), nanSlopeBuf.size());
        const tol::InputMomentsLookup lookup
            = [&](int64_t) -> std::optional<tol::InputMoments> { return safePos; };
        tol::DynamicToleranceDispatcher disp(wrapper, lookup, nullptr, "");
        EXPECT_FALSE(disp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
    }
    {
        const auto nanAlphaBuf = buildSingle(
            PointwiseMode::ELU_FWD, DataType::FLOAT, false, flatbuffers::nullopt, nanVal);
        const fb::GraphWrapper wrapper(nanAlphaBuf.data(), nanAlphaBuf.size());
        const tol::InputMomentsLookup lookup
            = [&](int64_t) -> std::optional<tol::InputMoments> { return safePos; };
        tol::DynamicToleranceDispatcher disp(wrapper, lookup, nullptr, "");
        EXPECT_FALSE(disp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
    }

    // Non-finite moment guard.
    checkRejected(
        PointwiseMode::SIGMOID_FWD,
        false,
        tol::InputMoments{1.0, 1.0, false, 0.0, 1.0, -std::numeric_limits<double>::infinity(), 1.0},
        safePos);

    // BOOLEAN output fallback.
    {
        const auto boolBuf = buildSingle(PointwiseMode::CMP_GT, DataType::BOOLEAN, true);
        const fb::GraphWrapper wrapper(boolBuf.data(), boolBuf.size());
        const tol::InputMomentsLookup lookup
            = [&](int64_t) -> std::optional<tol::InputMoments> { return safePos; };
        tol::DynamicToleranceDispatcher disp(wrapper, lookup, nullptr, "");
        EXPECT_FALSE(disp.toleranceFor(OUT_UID, DataType::BOOLEAN).has_value());
    }

    // Multi-node pointwise graph fallback.
    {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> dims = {2, 8};
        const std::vector<int64_t> ones = {1, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, IN0_UID, "in0", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, MID_UID, "mid", DataType::FLOAT, &ones, &dims, true),
            CreateTensorAttributesDirect(b, OUT_UID, "out", DataType::FLOAT, &ones, &dims, false),
        };
        const auto n0 = CreatePointwiseAttributes(b,
                                                  PointwiseMode::RELU_FWD,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  IN0_UID,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  MID_UID);
        const auto n1 = CreatePointwiseAttributes(b,
                                                  PointwiseMode::SIGMOID_FWD,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  MID_UID,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  OUT_UID);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "pw0", DataType::FLOAT, NodeAttributes::PointwiseAttributes, n0.Union()),
            CreateNodeDirect(
                b, "pw1", DataType::FLOAT, NodeAttributes::PointwiseAttributes, n1.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "multi_pw", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());
        const tol::InputMomentsLookup lookup
            = [&](int64_t) -> std::optional<tol::InputMoments> { return safePos; };
        tol::DynamicToleranceDispatcher disp(wrapper, lookup, nullptr, "");
        EXPECT_FALSE(disp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
    }
}

TEST(TestCoreOpDynamicTolerance, CompareTensorHostBracketsToleranceForAllFourFamilies)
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
                outUid, outAttrs, expected, actualInside, compTol, ValidationSite::HOST, "core_op")
                .has_value());
        EXPECT_TRUE(
            bundle::compareTensor(
                outUid, outAttrs, expected, actualOutside, compTol, ValidationSite::HOST, "core_op")
                .has_value());
    };

    // 1. Matmul
    {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> aDims = {2, 32};
        const std::vector<int64_t> bDims = {32, 2};
        const std::vector<int64_t> cDims = {2, 2};
        const std::vector<int64_t> ones = {1, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "a", DataType::FLOAT, &ones, &aDims, false),
            CreateTensorAttributesDirect(b, 1, "b", DataType::FLOAT, &ones, &bDims, false),
            CreateTensorAttributesDirect(b, 2, "c", DataType::FLOAT, &ones, &cDims, false),
        };
        const auto matmul = CreateMatmulAttributes(b, 0, 1, 2);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmul.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "matmul", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());
        checkBracket(wrapper, 2, cDims);
    }

    // 2. Reduction (ADD)
    {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> inDims = {2, 16, 4, 4};
        const std::vector<int64_t> outDims = {2, 1, 1, 1};
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "in", DataType::FLOAT, &ones, &inDims, false),
            CreateTensorAttributesDirect(b, 1, "out", DataType::FLOAT, &ones, &outDims, false),
        };
        const auto red = CreateReductionAttributes(b, ReductionMode::ADD, 0, 1);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "red", DataType::FLOAT, NodeAttributes::ReductionAttributes, red.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "red", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());
        checkBracket(wrapper, 1, outDims);
    }

    // 3. Resample (AVGPOOL_EXCLUDE_PADDING)
    {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> inDims = {1, 2, 5, 5};
        const std::vector<int64_t> outDims = {1, 2, 3, 3};
        const std::vector<int64_t> ones = {1, 1, 1, 1};
        const std::vector<int64_t> pad = {1, 1};
        const std::vector<int64_t> stride = {2, 2};
        const std::vector<int64_t> window = {3, 3};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "x", DataType::FLOAT, &ones, &inDims, false),
            CreateTensorAttributesDirect(b, 1, "y", DataType::FLOAT, &ones, &outDims, false),
        };
        const auto res = CreateResampleFwdAttributesDirect(b,
                                                           0,
                                                           1,
                                                           flatbuffers::nullopt,
                                                           &pad,
                                                           &pad,
                                                           &stride,
                                                           &window,
                                                           ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                                           PaddingMode::ZERO_PAD);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "res", DataType::FLOAT, NodeAttributes::ResampleFwdAttributes, res.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "res", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());
        checkBracket(wrapper, 1, outDims);
    }

    // 4. Pointwise (ADD)
    {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> dims = {2, 4};
        const std::vector<int64_t> ones = {1, 1};
        const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, 0, "in0", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, 1, "in1", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, 2, "out", DataType::FLOAT, &ones, &dims, false),
        };
        const auto pw = CreatePointwiseAttributes(b,
                                                  PointwiseMode::ADD,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  0,
                                                  1,
                                                  flatbuffers::nullopt,
                                                  2);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "pw", DataType::FLOAT, NodeAttributes::PointwiseAttributes, pw.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "pw", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        const fb::GraphWrapper wrapper(b.GetBufferPointer(), b.GetSize());
        checkBracket(wrapper, 2, dims);
    }
}

TEST(TestCoreOpDynamicTolerance, PointwiseValidInputsMatchSdkAcrossRemainingModes)
{
    constexpr int64_t IN0_UID = 0;
    constexpr int64_t IN1_UID = 1;
    constexpr int64_t OUT_UID = 2;

    const auto buildModeledPointwise = [=](PointwiseMode mode,
                                           bool hasIn1,
                                           flatbuffers::Optional<float> eluAlpha
                                           = flatbuffers::nullopt,
                                           flatbuffers::Optional<float> softplusBeta
                                           = flatbuffers::nullopt,
                                           flatbuffers::Optional<float> swishBeta
                                           = flatbuffers::nullopt) {
        flatbuffers::FlatBufferBuilder b;
        const std::vector<int64_t> dims = {2, 8};
        const std::vector<int64_t> ones = {1, 1};
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
            CreateTensorAttributesDirect(b, IN0_UID, "in0", DataType::FLOAT, &ones, &dims, false),
            CreateTensorAttributesDirect(b, OUT_UID, "out", DataType::FLOAT, &ones, &dims, false),
        };
        if(hasIn1)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                b, IN1_UID, "in1", DataType::FLOAT, &ones, &dims, false));
        }
        const auto pw = CreatePointwiseAttributes(b,
                                                  mode,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  IN0_UID,
                                                  hasIn1 ? flatbuffers::Optional<int64_t>(IN1_UID)
                                                         : flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  OUT_UID,
                                                  swishBeta,
                                                  eluAlpha,
                                                  softplusBeta);
        const std::vector<flatbuffers::Offset<Node>> nodes = {
            CreateNodeDirect(
                b, "pw", DataType::FLOAT, NodeAttributes::PointwiseAttributes, pw.Union()),
        };
        const auto graph = CreateGraphDirect(
            b, "pw", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        b.Finish(graph);
        return b.Release();
    };

    const auto checkExactSdk = [&](PointwiseMode mode,
                                   bool hasIn1,
                                   const tol::InputMoments& in0M,
                                   const tol::InputMoments& in1M,
                                   pw_sdk::PointwiseErrorClass expectedClass,
                                   double expectedScale,
                                   flatbuffers::Optional<float> eluAlpha = flatbuffers::nullopt,
                                   flatbuffers::Optional<float> softplusBeta = flatbuffers::nullopt,
                                   flatbuffers::Optional<float> swishBeta = flatbuffers::nullopt) {
        const auto buf = buildModeledPointwise(mode, hasIn1, eluAlpha, softplusBeta, swishBeta);
        const fb::GraphWrapper wrapper(buf.data(), buf.size());
        const tol::InputMomentsLookup lookup
            = [&](int64_t uid) -> std::optional<tol::InputMoments> {
            return (uid == IN0_UID) ? in0M : in1M;
        };
        tol::DynamicToleranceDispatcher disp(wrapper, lookup, nullptr, "");
        const auto got = disp.toleranceFor(OUT_UID, DataType::FLOAT);
        ASSERT_TRUE(got.has_value()) << static_cast<int>(mode);
        const auto expected = pw_sdk::calculatePointwiseOutputTolerance<float>(
            expectedClass, expectedScale, true, false);
        EXPECT_DOUBLE_EQ(got->atol, expected.atol) << static_cast<int>(mode);
        EXPECT_DOUBLE_EQ(got->rtol, expected.rtol) << static_cast<int>(mode);
    };

    const tol::InputMoments symUnit = tol::recipeMoments(FillRecipe::free(-1.0f, 1.0f));
    const tol::InputMoments safePos = tol::recipeMoments(FillRecipe::free(0.5f, 2.0f));
    const tol::InputMoments safeTan = tol::recipeMoments(FillRecipe::free(-0.5f, 0.5f));
    const tol::InputMoments largeSym = tol::recipeMoments(FillRecipe::free(-10.0f, 10.0f));
    const tol::InputMoments spLow = tol::recipeMoments(FillRecipe::free(-1.0f, 2.0f));
    const tol::InputMoments spHigh = tol::recipeMoments(FillRecipe::free(0.0f, 15.0f));

    // 1. DIV: m0 / min(|minVal|, |maxVal|) = 1.0 / 0.5 = 2.0
    checkExactSdk(
        PointwiseMode::DIV, true, symUnit, safePos, pw_sdk::PointwiseErrorClass::RATIONAL, 2.0);
    // 2. RECIPROCAL: 1.0 / 0.5 = 2.0
    checkExactSdk(PointwiseMode::RECIPROCAL,
                  false,
                  safePos,
                  safePos,
                  pw_sdk::PointwiseErrorClass::RATIONAL,
                  2.0);
    // 3. SQRT: sqrt(2.0)
    checkExactSdk(PointwiseMode::SQRT,
                  false,
                  safePos,
                  safePos,
                  pw_sdk::PointwiseErrorClass::RATIONAL,
                  std::sqrt(2.0));
    // 4. RSQRT: 1 / sqrt(0.5)
    checkExactSdk(PointwiseMode::RSQRT,
                  false,
                  safePos,
                  safePos,
                  pw_sdk::PointwiseErrorClass::RATIONAL,
                  1.0 / std::sqrt(0.5));
    // 5. LOG: max(|log(0.5)|, |log(2.0)|)
    checkExactSdk(PointwiseMode::LOG,
                  false,
                  safePos,
                  safePos,
                  pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_FWD,
                  std::max(std::abs(std::log(0.5)), std::abs(std::log(2.0))));
    // 6. TAN: tan(0.5)
    checkExactSdk(PointwiseMode::TAN,
                  false,
                  safeTan,
                  safePos,
                  pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_FWD,
                  std::tan(0.5));
    // 7. ADD_SQUARE: m0 + m1^2 = 1.0 + 4.0 = 5.0
    checkExactSdk(PointwiseMode::ADD_SQUARE,
                  true,
                  symUnit,
                  safePos,
                  pw_sdk::PointwiseErrorClass::LINEAR,
                  5.0);
    // 8. ERF: bounded outputScale = 1.0
    checkExactSdk(PointwiseMode::ERF,
                  false,
                  largeSym,
                  safePos,
                  pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_FWD,
                  1.0);
    // 9. SIN: bounded outputScale = 1.0
    checkExactSdk(PointwiseMode::SIN,
                  false,
                  largeSym,
                  safePos,
                  pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_FWD,
                  1.0);
    // 10. ELU_FWD: explicit elu_alpha=2.0 -> max(1.0, 2.0) = 2.0; default -> max(0.5, 1.0) = 1.0
    checkExactSdk(PointwiseMode::ELU_FWD,
                  false,
                  symUnit,
                  safePos,
                  pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_FWD,
                  2.0,
                  2.0f);
    checkExactSdk(PointwiseMode::ELU_FWD,
                  false,
                  safeTan,
                  safePos,
                  pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_FWD,
                  1.0);
    // 11. SOFTPLUS_FWD: bx <= 20 branch, bx > 20 linear asymptote branch, and beta <= 0 fallback
    checkExactSdk(PointwiseMode::SOFTPLUS_FWD,
                  false,
                  spLow,
                  safePos,
                  pw_sdk::PointwiseErrorClass::COMPOSITE_FWD,
                  std::log1p(std::exp(4.0)) / 2.0,
                  flatbuffers::nullopt,
                  2.0f);
    checkExactSdk(PointwiseMode::SOFTPLUS_FWD,
                  false,
                  spHigh,
                  safePos,
                  pw_sdk::PointwiseErrorClass::COMPOSITE_FWD,
                  15.0,
                  flatbuffers::nullopt,
                  2.0f);
    for(const float badBeta : {0.0f, -1.0f})
    {
        const auto badBuf = buildModeledPointwise(
            PointwiseMode::SOFTPLUS_FWD, false, flatbuffers::nullopt, badBeta);
        const fb::GraphWrapper badWrapper(badBuf.data(), badBuf.size());
        const tol::InputMomentsLookup spLookup
            = [&](int64_t) -> std::optional<tol::InputMoments> { return spLow; };
        tol::DynamicToleranceDispatcher badDisp(badWrapper, spLookup, nullptr, "");
        EXPECT_FALSE(badDisp.toleranceFor(OUT_UID, DataType::FLOAT).has_value());
    }
    // 12. ELU_BWD: max(1.0, |elu_alpha|) * m0 = 2.5 * 1.0 = 2.5
    checkExactSdk(PointwiseMode::ELU_BWD,
                  true,
                  symUnit,
                  symUnit,
                  pw_sdk::PointwiseErrorClass::TRANSCENDENTAL_BWD,
                  2.5,
                  2.5f);
    // 13. GELU_APPROX_TANH_BWD: 1.2 * m0 = 1.2
    checkExactSdk(PointwiseMode::GELU_APPROX_TANH_BWD,
                  true,
                  symUnit,
                  symUnit,
                  pw_sdk::PointwiseErrorClass::COMPOSITE_BWD,
                  1.2);
    // 14. SOFTPLUS_BWD: m0 = 1.0
    checkExactSdk(PointwiseMode::SOFTPLUS_BWD,
                  true,
                  symUnit,
                  symUnit,
                  pw_sdk::PointwiseErrorClass::COMPOSITE_BWD,
                  1.0);
    // 15. SWISH_BWD: max(1.0, |swish_beta|) * 1.2 * m0 = 2.0 * 1.2 * 1.0 = 2.4
    checkExactSdk(PointwiseMode::SWISH_BWD,
                  true,
                  symUnit,
                  symUnit,
                  pw_sdk::PointwiseErrorClass::COMPOSITE_BWD,
                  2.4,
                  flatbuffers::nullopt,
                  flatbuffers::nullopt,
                  2.0f);
}

TEST(TestCoreOpDynamicTolerance, OutputTolerancePropagatesInvalidArgumentAndOverflow)
{
    namespace red_sdk = hipdnn_test_sdk::utilities::reduction;
    namespace res_sdk = hipdnn_test_sdk::utilities::resample;

    EXPECT_THROW(tol::matmulOutputTolerance(tol::MatmulErrorScale{0, 1.0, {}}, DataType::FLOAT),
                 std::invalid_argument);
    EXPECT_THROW(tol::matmulOutputTolerance(tol::MatmulErrorScale{16, -1.0, {}}, DataType::FLOAT),
                 std::invalid_argument);
    EXPECT_THROW(tol::matmulOutputTolerance(tol::MatmulErrorScale{16, 1e15, {}}, DataType::HALF),
                 std::overflow_error);

    EXPECT_THROW(
        tol::reductionOutputTolerance(
            tol::ReductionErrorScale{red_sdk::ReductionToleranceMode::ADD, 0, 1.0, true, false},
            DataType::FLOAT),
        std::invalid_argument);
    EXPECT_THROW(
        tol::reductionOutputTolerance(
            tol::ReductionErrorScale{red_sdk::ReductionToleranceMode::ADD, 16, -1.0, true, false},
            DataType::FLOAT),
        std::invalid_argument);
    EXPECT_THROW(
        tol::reductionOutputTolerance(
            tol::ReductionErrorScale{red_sdk::ReductionToleranceMode::ADD, 16, 1e15, true, false},
            DataType::HALF),
        std::overflow_error);

    EXPECT_THROW(
        tol::resampleOutputTolerance(
            tol::ResampleErrorScale{true,
                                    res_sdk::ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING,
                                    0,
                                    1,
                                    1,
                                    1.0,
                                    true,
                                    false},
            DataType::FLOAT),
        std::invalid_argument);
    EXPECT_THROW(
        tol::resampleOutputTolerance(
            tol::ResampleErrorScale{false,
                                    res_sdk::ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING,
                                    9,
                                    0,
                                    1,
                                    1.0,
                                    true,
                                    false},
            DataType::FLOAT),
        std::invalid_argument);
    EXPECT_THROW(
        tol::resampleOutputTolerance(
            tol::ResampleErrorScale{true,
                                    res_sdk::ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING,
                                    9,
                                    1,
                                    9,
                                    1e15,
                                    true,
                                    false},
            DataType::HALF),
        std::overflow_error);
    EXPECT_THROW(
        tol::resampleOutputTolerance(
            tol::ResampleErrorScale{false,
                                    res_sdk::ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING,
                                    9,
                                    4,
                                    9,
                                    1e15,
                                    true,
                                    false},
            DataType::HALF),
        std::overflow_error);

    EXPECT_THROW(
        tol::pointwiseOutputTolerance(
            tol::PointwiseErrorScale{pw_sdk::PointwiseErrorClass::LINEAR, -1.0, true, false},
            DataType::FLOAT),
        std::invalid_argument);
    EXPECT_THROW(
        tol::pointwiseOutputTolerance(
            tol::PointwiseErrorScale{pw_sdk::PointwiseErrorClass::LINEAR, 1e15, true, false},
            DataType::HALF),
        std::overflow_error);
}

// NOLINTEND(readability-identifier-naming)
