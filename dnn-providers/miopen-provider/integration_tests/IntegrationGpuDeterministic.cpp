// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstring>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>

#include "../tests/common/ActivationCommon.hpp"
#include "../tests/common/BatchnormCommon.hpp"
#include "../tests/common/ConvolutionCommon.hpp"
#include "../tests/common/PointwiseCommon.hpp"
#include "../tests/common/TestWorkarounds.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace test_conv_common;
using namespace test_bn_common;

namespace
{

// ============================================================================
// Helper Functions
// ============================================================================

/// Populates a GraphTensorBundle from a built graph by visiting all nodes
/// and creating tensors for non-virtual tensor attributes.
void populateBundleFromGraph(Graph& graph, GraphTensorBundle& bundle)
{
    graph.visit([&](const INode& node) {
        for(const auto& tensorAttr : node.getNodeOutputTensorAttributes())
        {
            const int64_t tensorId = tensorAttr->get_uid();
            if(!tensorAttr->get_is_virtual()
               && bundle.tensors.find(tensorId) == bundle.tensors.end())
            {
                bundle.addTensor(*tensorAttr, createTensorFromAttribute(*tensorAttr));
            }
        }
        for(const auto& tensorAttr : node.getNodeInputTensorAttributes())
        {
            const int64_t tensorId = tensorAttr->get_uid();
            if(!tensorAttr->get_is_virtual()
               && bundle.tensors.find(tensorId) == bundle.tensors.end())
            {
                bundle.addTensor(*tensorAttr, createTensorFromAttribute(*tensorAttr));
            }
        }
    });
}

/// Randomizes all tensors in a bundle with the given seed.
void randomizeBundle(GraphTensorBundle& bundle,
                     unsigned int seed,
                     float min = -1.0f,
                     float max = 1.0f)
{
    for(auto& [tensorId, tensor] : bundle.tensors)
    {
        bundle.randomizeTensor(tensorId, min, max, seed);
    }
}

/// Compares output tensors between two bundles for bit-exact equality.
/// Uses raw byte comparison to handle all data types correctly.
void assertBundleOutputsMatch(GraphTensorBundle& bundle1,
                              GraphTensorBundle& bundle2,
                              int64_t outputTensorId,
                              hipStream_t stream)
{
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const auto& tensor1 = bundle1.tensors.at(outputTensorId);
    const auto& tensor2 = bundle2.tensors.at(outputTensorId);

    tensor1->markDeviceModified();
    tensor2->markDeviceModified();

    auto* host1 = static_cast<const uint8_t*>(tensor1->rawHostData());
    auto* host2 = static_cast<const uint8_t*>(tensor2->rawHostData());

    const size_t elementCount = tensor1->elementCount();
    const size_t elementSize = tensor1->elementSize();
    const size_t totalBytes = elementCount * elementSize;

    ASSERT_EQ(elementCount, tensor2->elementCount()) << "Output tensor sizes differ";

    const int mismatchResult = std::memcmp(host1, host2, totalBytes);
    ASSERT_EQ(mismatchResult, 0) << "Output tensors are not bit-exact";
}

// ============================================================================
// Base Test Fixture for Deterministic Tests
// Manages hipdnn handle and HIP stream lifecycle
// ============================================================================

template <typename TestCaseType>
class DeterministicTestBase : public ::testing::TestWithParam<TestCaseType>
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();

        ASSERT_EQ(hipInit(0), hipSuccess);
        ASSERT_EQ(hipGetDevice(&_deviceId), hipSuccess);
        ASSERT_EQ(hipdnnCreate(&_handle), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamCreate(&_stream), hipSuccess);
        ASSERT_EQ(hipdnnSetStream(_handle, _stream), HIPDNN_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            EXPECT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
        }
        if(_stream != nullptr)
        {
            EXPECT_EQ(hipStreamDestroy(_stream), hipSuccess);
        }
    }

    hipdnnHandle_t _handle = nullptr;
    hipStream_t _stream = nullptr;
    int _deviceId = 0;
};

// ============================================================================
// Deterministic Batchnorm Test Cases (for no-solver verification)
// ============================================================================

inline std::vector<BatchnormTestCase> getDeterministicBnTestCases()
{
    unsigned seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();

    return {
        {{1, 3, 14, 14}, seed}, // Basic inference case
        {{2, 3, 14, 14}, seed}, // Basic training case
    };
}

// ============================================================================
// Fused Convolution Test Cases
// ============================================================================

using FusedConvTestCase = std::tuple<ConvTestCase, bool, test_activation_common::ActivTestCase>;

inline std::vector<FusedConvTestCase> getDeterministicFusedConvTestCases()
{
    unsigned seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();

    const std::vector<ConvTestCase> convCases = {
        {{1, 16, 16, 16}, {1, 16, 3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, seed},
    };

    const auto activCases = test_activation_common::createFwdActivationSmokeCases();

    std::vector<FusedConvTestCase> fusedCases;
    for(const auto& convCase : convCases)
    {
        for(const auto& activCase : activCases)
        {
            fusedCases.emplace_back(convCase, true, activCase); // With bias
            fusedCases.emplace_back(convCase, false, activCase); // Without bias
        }
    }
    return fusedCases;
}

// ============================================================================
// Convolution Forward Determinism Test
// ============================================================================

template <typename DataType>
class DeterministicConvForward : public DeterministicTestBase<ConvTestCase>
{
protected:
    void runDeterminismTest(const TensorLayout& layout = TensorLayout::NCHW)
    {
        SKIP_IF_WINDOWS();

        const ConvTestCase& testCase = DeterministicTestBase<ConvTestCase>::GetParam();

        // Build the graph
        Graph graphObj;
        graphObj.set_name("DeterministicConvForwardTest");
        graphObj.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

        const auto dataType = getDataTypeEnumFromType<DataType>();
        graphObj.set_intermediate_data_type(dataType)
            .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_io_data_type(dataType);

        const auto xTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "x", testCase.xDims, generateStrides(testCase.xDims, layout.strideOrder)));
        const auto wTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "w", testCase.wDims, generateStrides(testCase.wDims, layout.strideOrder)));

        ConvFpropAttributes convAttrs;
        convAttrs.set_pre_padding(testCase.convPrePadding);
        convAttrs.set_post_padding(testCase.convPostPadding);
        convAttrs.set_stride(testCase.convStride);
        convAttrs.set_dilation(testCase.convDilation);

        const auto yAttr = graphObj.conv_fprop(xTensorAttr, wTensorAttr, convAttrs);
        yAttr->set_output(true);

        auto result = graphObj.build(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        // Create two bundles with same random values for determinism check
        GraphTensorBundle bundle1;
        GraphTensorBundle bundle2;
        populateBundleFromGraph(graphObj, bundle1);
        populateBundleFromGraph(graphObj, bundle2);
        randomizeBundle(bundle1, testCase.seed);
        randomizeBundle(bundle2, testCase.seed);

        // Execute twice
        int64_t workspaceSize;
        result = graphObj.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const Workspace workspace(static_cast<size_t>(workspaceSize));

        auto variantPack1 = bundle1.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack1, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        auto variantPack2 = bundle2.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack2, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        assertBundleOutputsMatch(bundle1, bundle2, yAttr->get_uid(), _stream);
    }
};

using IntegrationGpuDeterministicConvFwdNchwFp32 = DeterministicConvForward<float>;
using IntegrationGpuDeterministicConvFwdNchwBfp16 = DeterministicConvForward<bfloat16>;
using IntegrationGpuDeterministicConvFwdNchwFp16 = DeterministicConvForward<half>;

using IntegrationGpuDeterministicConvFwdNhwcFp32 = DeterministicConvForward<float>;
using IntegrationGpuDeterministicConvFwdNhwcBfp16 = DeterministicConvForward<bfloat16>;
using IntegrationGpuDeterministicConvFwdNhwcFp16 = DeterministicConvForward<half>;

using IntegrationGpuDeterministicConvFwd5dNcdhwFp32 = DeterministicConvForward<float>;
using IntegrationGpuDeterministicConvFwd5dNcdhwBfp16 = DeterministicConvForward<bfloat16>;
using IntegrationGpuDeterministicConvFwd5dNcdhwFp16 = DeterministicConvForward<half>;

using IntegrationGpuDeterministicConvFwd5dNdhwcFp32 = DeterministicConvForward<float>;
using IntegrationGpuDeterministicConvFwd5dNdhwcBfp16 = DeterministicConvForward<bfloat16>;
using IntegrationGpuDeterministicConvFwd5dNdhwcFp16 = DeterministicConvForward<half>;

// ============================================================================
// Convolution Backward Data (Dgrad) Determinism Test
// ============================================================================

template <typename DataType>
class DeterministicConvDgrad : public DeterministicTestBase<ConvTestCase>
{
protected:
    void runDeterminismTest(const TensorLayout& layout = TensorLayout::NCHW)
    {
        SKIP_IF_WINDOWS();
        const ConvTestCase& testCase = DeterministicTestBase<ConvTestCase>::GetParam();

        Graph graphObj;
        graphObj.set_name("DeterministicConvDgradTest");
        graphObj.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

        const auto dataType = getDataTypeEnumFromType<DataType>();
        graphObj.set_intermediate_data_type(dataType)
            .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_io_data_type(dataType);

        const auto dyTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "dy", testCase.yDims, generateStrides(testCase.yDims, layout.strideOrder)));
        const auto wTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "w", testCase.wDims, generateStrides(testCase.wDims, layout.strideOrder)));

        ConvDgradAttributes convAttrs;
        convAttrs.set_pre_padding(testCase.convPrePadding);
        convAttrs.set_post_padding(testCase.convPostPadding);
        convAttrs.set_stride(testCase.convStride);
        convAttrs.set_dilation(testCase.convDilation);

        const auto dxTensorAttr = graphObj.conv_dgrad(dyTensorAttr, wTensorAttr, convAttrs);
        dxTensorAttr->set_output(true);
        dxTensorAttr->set_dim(testCase.xDims);
        dxTensorAttr->set_stride(generateStrides(testCase.xDims, layout.strideOrder));

        auto result = graphObj.build(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        GraphTensorBundle bundle1;
        GraphTensorBundle bundle2;
        populateBundleFromGraph(graphObj, bundle1);
        populateBundleFromGraph(graphObj, bundle2);
        randomizeBundle(bundle1, testCase.seed);
        randomizeBundle(bundle2, testCase.seed);

        int64_t workspaceSize;
        result = graphObj.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const Workspace workspace(static_cast<size_t>(workspaceSize));

        auto variantPack1 = bundle1.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack1, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        auto variantPack2 = bundle2.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack2, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        assertBundleOutputsMatch(bundle1, bundle2, dxTensorAttr->get_uid(), _stream);
    }
};

using IntegrationGpuDeterministicConvDgradNchwFp32 = DeterministicConvDgrad<float>;
using IntegrationGpuDeterministicConvDgradNchwBfp16 = DeterministicConvDgrad<bfloat16>;
using IntegrationGpuDeterministicConvDgradNchwFp16 = DeterministicConvDgrad<half>;

using IntegrationGpuDeterministicConvDgradNhwcFp32 = DeterministicConvDgrad<float>;
using IntegrationGpuDeterministicConvDgradNhwcBfp16 = DeterministicConvDgrad<bfloat16>;
using IntegrationGpuDeterministicConvDgradNhwcFp16 = DeterministicConvDgrad<half>;

using IntegrationGpuDeterministicConvDgrad5dNcdhwFp32 = DeterministicConvDgrad<float>;
using IntegrationGpuDeterministicConvDgrad5dNcdhwBfp16 = DeterministicConvDgrad<bfloat16>;
using IntegrationGpuDeterministicConvDgrad5dNcdhwFp16 = DeterministicConvDgrad<half>;

using IntegrationGpuDeterministicConvDgrad5dNdhwcFp32 = DeterministicConvDgrad<float>;
using IntegrationGpuDeterministicConvDgrad5dNdhwcBfp16 = DeterministicConvDgrad<bfloat16>;
using IntegrationGpuDeterministicConvDgrad5dNdhwcFp16 = DeterministicConvDgrad<half>;

// ============================================================================
// Convolution Backward Weights (Wgrad) Determinism Test
// ============================================================================

template <typename DataType>
class DeterministicConvWgrad : public DeterministicTestBase<ConvTestCase>
{
protected:
    void runDeterminismTest(const TensorLayout& layout = TensorLayout::NCHW)
    {
        SKIP_IF_WINDOWS();

        const ConvTestCase& testCase = DeterministicTestBase<ConvTestCase>::GetParam();

        Graph graphObj;
        graphObj.set_name("DeterministicConvWgradTest");
        graphObj.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

        const auto dataType = getDataTypeEnumFromType<DataType>();
        graphObj.set_intermediate_data_type(dataType)
            .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_io_data_type(dataType);

        const auto xTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "x", testCase.xDims, generateStrides(testCase.xDims, layout.strideOrder)));
        const auto dyTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "dy", testCase.yDims, generateStrides(testCase.yDims, layout.strideOrder)));

        ConvWgradAttributes convAttrs;
        convAttrs.set_pre_padding(testCase.convPrePadding);
        convAttrs.set_post_padding(testCase.convPostPadding);
        convAttrs.set_stride(testCase.convStride);
        convAttrs.set_dilation(testCase.convDilation);

        const auto dwTensorAttr = graphObj.conv_wgrad(dyTensorAttr, xTensorAttr, convAttrs);
        dwTensorAttr->set_output(true);
        dwTensorAttr->set_dim(testCase.wDims);
        dwTensorAttr->set_stride(generateStrides(testCase.wDims, layout.strideOrder));

        auto result = graphObj.build(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        GraphTensorBundle bundle1;
        GraphTensorBundle bundle2;
        populateBundleFromGraph(graphObj, bundle1);
        populateBundleFromGraph(graphObj, bundle2);
        randomizeBundle(bundle1, testCase.seed);
        randomizeBundle(bundle2, testCase.seed);

        int64_t workspaceSize;
        result = graphObj.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const Workspace workspace(static_cast<size_t>(workspaceSize));

        auto variantPack1 = bundle1.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack1, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        auto variantPack2 = bundle2.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack2, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        assertBundleOutputsMatch(bundle1, bundle2, dwTensorAttr->get_uid(), _stream);
    }
};

using IntegrationGpuDeterministicConvWgradNchwFp32 = DeterministicConvWgrad<float>;
using IntegrationGpuDeterministicConvWgradNchwBfp16 = DeterministicConvWgrad<bfloat16>;
using IntegrationGpuDeterministicConvWgradNchwFp16 = DeterministicConvWgrad<half>;

using IntegrationGpuDeterministicConvWgradNhwcFp32 = DeterministicConvWgrad<float>;
using IntegrationGpuDeterministicConvWgradNhwcBfp16 = DeterministicConvWgrad<bfloat16>;
using IntegrationGpuDeterministicConvWgradNhwcFp16 = DeterministicConvWgrad<half>;

using IntegrationGpuDeterministicConvWgrad5dNcdhwFp32 = DeterministicConvWgrad<float>;
using IntegrationGpuDeterministicConvWgrad5dNcdhwBfp16 = DeterministicConvWgrad<bfloat16>;
using IntegrationGpuDeterministicConvWgrad5dNcdhwFp16 = DeterministicConvWgrad<half>;

using IntegrationGpuDeterministicConvWgrad5dNdhwcFp32 = DeterministicConvWgrad<float>;
using IntegrationGpuDeterministicConvWgrad5dNdhwcBfp16 = DeterministicConvWgrad<bfloat16>;
using IntegrationGpuDeterministicConvWgrad5dNdhwcFp16 = DeterministicConvWgrad<half>;

// ============================================================================
// Fused Convolution Forward + Bias + Activation Determinism Test
// ============================================================================

template <typename DataType>
class DeterministicConvFwdBiasActiv : public DeterministicTestBase<FusedConvTestCase>
{
protected:
    void runDeterminismTest(const TensorLayout& layout = TensorLayout::NCHW)
    {
        SKIP_IF_WINDOWS();

        const auto& [convTestCase, doBias, activTestCase]
            = DeterministicTestBase<FusedConvTestCase>::GetParam();

        Graph graphObj;
        graphObj.set_name(doBias ? "DeterministicConvFwdBiasActivTest"
                                 : "DeterministicConvFwdActivTest");
        graphObj.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

        const auto dataType = getDataTypeEnumFromType<DataType>();
        graphObj.set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_io_data_type(dataType);

        const auto xTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "x", convTestCase.xDims, generateStrides(convTestCase.xDims, layout.strideOrder)));
        const auto wTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "w", convTestCase.wDims, generateStrides(convTestCase.wDims, layout.strideOrder)));

        ConvFpropAttributes convAttrs;
        convAttrs.set_pre_padding(convTestCase.convPrePadding);
        convAttrs.set_post_padding(convTestCase.convPostPadding);
        convAttrs.set_stride(convTestCase.convStride);
        convAttrs.set_dilation(convTestCase.convDilation);

        const auto yConvTensorAttr = graphObj.conv_fprop(xTensorAttr, wTensorAttr, convAttrs);

        std::shared_ptr<TensorAttributes> biasTensorAttr;
        std::shared_ptr<TensorAttributes> yBiasTensorAttr;
        if(doBias)
        {
            const auto biasDims = getDerivedShape(convTestCase.yDims);
            biasTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
                "bias", biasDims, generateStrides(biasDims, layout.strideOrder)));

            PointwiseAttributes biasAttrs;
            biasAttrs.set_mode(PointwiseMode::ADD);
            biasAttrs.set_compute_data_type(dataType);

            yBiasTensorAttr = graphObj.pointwise(yConvTensorAttr, biasTensorAttr, biasAttrs);
        }

        PointwiseAttributes activAttrs;
        activAttrs.set_mode(sdkToFrontendPointwiseMode(activTestCase.mode));
        if(activTestCase.reluLowerClip.has_value())
        {
            activAttrs.set_relu_lower_clip(activTestCase.reluLowerClip.value());
        }
        if(activTestCase.reluUpperClip.has_value())
        {
            activAttrs.set_relu_upper_clip(activTestCase.reluUpperClip.value());
        }

        const auto yTensorAttr
            = graphObj.pointwise(doBias ? yBiasTensorAttr : yConvTensorAttr, activAttrs);
        yTensorAttr->set_output(true);

        auto result = graphObj.build(_handle);
        // Inline rather than the IntegrationGraphVerificationHarness hook
        // pattern: this fixture inherits from a different base
        // (DeterministicTestBase), so the harness's
        // shouldSkipOnEngineConfigResult override isn't available here.
        SKIP_IF_WORKAROUND_ISSUE_6979(result);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        GraphTensorBundle bundle1;
        GraphTensorBundle bundle2;
        populateBundleFromGraph(graphObj, bundle1);
        populateBundleFromGraph(graphObj, bundle2);
        randomizeBundle(bundle1, convTestCase.seed);
        randomizeBundle(bundle2, convTestCase.seed);

        int64_t workspaceSize;
        result = graphObj.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const Workspace workspace(static_cast<size_t>(workspaceSize));

        auto variantPack1 = bundle1.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack1, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        auto variantPack2 = bundle2.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack2, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        assertBundleOutputsMatch(bundle1, bundle2, yTensorAttr->get_uid(), _stream);
    }
};

using IntegrationGpuDeterministicConvFwdBiasActivNchwFp32 = DeterministicConvFwdBiasActiv<float>;
using IntegrationGpuDeterministicConvFwdBiasActivNchwBfp16
    = DeterministicConvFwdBiasActiv<bfloat16>;
using IntegrationGpuDeterministicConvFwdBiasActivNchwFp16 = DeterministicConvFwdBiasActiv<half>;

// ============================================================================
// Batchnorm No-Solver Test
// Verifies that deterministic engine does not support batchnorm operations
// ============================================================================

class IntegrationGpuDeterministicBnNoSolver : public DeterministicTestBase<BatchnormTestCase>
{
protected:
    void runNoSolverTest()
    {
        const BatchnormTestCase& testCase = GetParam();
        const auto derivedDims = getDerivedShape(testCase.dims);

        Graph graphObj;
        graphObj.set_name("IntegrationGpuDeterministicBnNoSolverTest");
        graphObj.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

        const auto dataType = hipdnn_frontend::DataType::FLOAT;
        graphObj.set_intermediate_data_type(dataType)
            .set_compute_data_type(dataType)
            .set_io_data_type(dataType);

        const auto xTensorAttr = std::make_shared<TensorAttributes>(
            makeTensorAttributes("X", testCase.dims, generateStrides(testCase.dims)));
        const auto meanTensorAttr = std::make_shared<TensorAttributes>(
            makeTensorAttributes("mean", dataType, derivedDims, generateStrides(derivedDims)));
        const auto invVarianceTensorAttr = std::make_shared<TensorAttributes>(makeTensorAttributes(
            "inv_variance", dataType, derivedDims, generateStrides(derivedDims)));
        const auto scaleTensorAttr = std::make_shared<TensorAttributes>(
            makeTensorAttributes("scale", dataType, derivedDims, generateStrides(derivedDims)));
        const auto biasTensorAttr = std::make_shared<TensorAttributes>(
            makeTensorAttributes("bias", dataType, derivedDims, generateStrides(derivedDims)));

        const BatchnormInferenceAttributes bnAttrs;

        const auto yTensorAttr = graphObj.batchnorm_inference(xTensorAttr,
                                                              meanTensorAttr,
                                                              invVarianceTensorAttr,
                                                              scaleTensorAttr,
                                                              biasTensorAttr,
                                                              bnAttrs);
        yTensorAttr->set_output(true);

        auto result = graphObj.validate();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        result = graphObj.build_operation_graph(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        std::vector<int64_t> rankedEngineIds;
        result = graphObj.get_ranked_engine_ids(rankedEngineIds);

        bool deterministicEngineFound = false;
        for(const auto engineId : rankedEngineIds)
        {
            if(engineId == MIOPEN_ENGINE_DETERMINISTIC_ID)
            {
                deterministicEngineFound = true;
                break;
            }
        }

        EXPECT_FALSE(deterministicEngineFound)
            << "Deterministic engine should not support batchnorm operations";
    }
};

// ============================================================================
// Unary Activation Determinism Test
// ============================================================================
// No SKIP_IF_WINDOWS/SKIP_IF_ASAN here (unlike the conv fixtures above):
// those guard rocBLAS/Tensile/CK GEMM-library issues that don't apply to
// miopenActivationForward's plain elementwise kernels.

template <typename DataType>
class DeterministicUnaryActivation
    : public DeterministicTestBase<test_activation_common::ActivTestCase>
{
protected:
    void runDeterminismTest()
    {
        const auto& testCase
            = DeterministicTestBase<test_activation_common::ActivTestCase>::GetParam();

        const std::vector<int64_t> dims = {1, 3, 14, 14};
        const unsigned seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();

        Graph graphObj;
        graphObj.set_name("DeterministicUnaryActivationTest");
        graphObj.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

        const auto dataType = getDataTypeEnumFromType<DataType>();
        graphObj.set_intermediate_data_type(dataType)
            .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_io_data_type(dataType);

        const auto xTensorAttr = std::make_shared<TensorAttributes>(
            makeTensorAttributes("x", dims, generateStrides(dims)));

        PointwiseAttributes pwAttrs;
        pwAttrs.set_mode(sdkToFrontendPointwiseMode(testCase.mode));
        if(testCase.reluLowerClip.has_value())
        {
            pwAttrs.set_relu_lower_clip(testCase.reluLowerClip.value());
        }
        if(testCase.reluUpperClip.has_value())
        {
            pwAttrs.set_relu_upper_clip(testCase.reluUpperClip.value());
        }
        if(testCase.reluLowerClipSlope.has_value())
        {
            pwAttrs.set_relu_lower_clip_slope(testCase.reluLowerClipSlope.value());
        }

        const auto yTensorAttr = graphObj.pointwise(xTensorAttr, pwAttrs);
        yTensorAttr->set_output(true);

        auto result = graphObj.build(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        GraphTensorBundle bundle1;
        GraphTensorBundle bundle2;
        populateBundleFromGraph(graphObj, bundle1);
        populateBundleFromGraph(graphObj, bundle2);
        randomizeBundle(bundle1, seed);
        randomizeBundle(bundle2, seed);

        int64_t workspaceSize;
        result = graphObj.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const Workspace workspace(static_cast<size_t>(workspaceSize));

        auto variantPack1 = bundle1.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack1, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        auto variantPack2 = bundle2.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack2, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        assertBundleOutputsMatch(bundle1, bundle2, yTensorAttr->get_uid(), _stream);
    }
};

using IntegrationGpuDeterministicUnaryActivationFp32 = DeterministicUnaryActivation<float>;
using IntegrationGpuDeterministicUnaryActivationFp16 = DeterministicUnaryActivation<half>;

// ============================================================================
// Activation Backward Determinism Test
// ============================================================================
// No SKIP_IF_WINDOWS/SKIP_IF_ASAN here either, for the same reason as unary
// activation above: miopenActivationBackward and the forward recompute that
// feeds it are plain elementwise kernels, not a rocBLAS/Tensile/CK GEMM path.

template <typename T>
class DeterministicActivationBackward : public DeterministicTestBase<PointwiseMode>
{
protected:
    void runDeterminismTest()
    {
        constexpr size_t ELEMENTS = 588;
        constexpr size_t BYTES = ELEMENTS * sizeof(T);
        const auto mode = DeterministicActivationBackward::GetParam();
        const auto type = getDataTypeEnumFromType<T>();
        const std::vector<int64_t> dims = {1, 3, 14, 14};
        const auto strides = generateStrides(dims);
        Graph graph;
        graph.set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_intermediate_data_type(type)
            .set_io_data_type(type);
        const auto dy
            = std::make_shared<TensorAttributes>(makeTensorAttributes("dy", dims, strides));
        const auto x = std::make_shared<TensorAttributes>(makeTensorAttributes("x", dims, strides));
        PointwiseAttributes attrs;
        attrs.set_mode(mode);
        const auto dx = graph.pointwise(dy, x, attrs);
        dx->set_output(true);
        const auto assertOk
            = [](const auto& result) { ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg; };
        ASSERT_NO_FATAL_FAILURE(assertOk(graph.validate()));
        ASSERT_NO_FATAL_FAILURE(assertOk(graph.build_operation_graph(this->_handle)));
        ASSERT_NO_FATAL_FAILURE(
            assertOk(graph.create_execution_plan_ext(MIOPEN_ENGINE_DETERMINISTIC_ID, {})));
        ASSERT_NO_FATAL_FAILURE(assertOk(graph.build_plans()));
        int64_t selected = -1;
        ASSERT_NO_FATAL_FAILURE(assertOk(graph.get_execution_plan_engine_id(selected)));
        ASSERT_EQ(selected, MIOPEN_ENGINE_DETERMINISTIC_ID);
        int64_t workspaceBytes = -1;
        ASSERT_NO_FATAL_FAILURE(assertOk(graph.get_workspace_size(workspaceBytes)));
        ASSERT_EQ(workspaceBytes,
                  mode == PointwiseMode::RELU_BWD ? 0 : static_cast<int64_t>(BYTES));

        std::vector<T> hostX(ELEMENTS);
        std::vector<T> hostDy(ELEMENTS);
        std::vector<unsigned char> first(BYTES);
        std::vector<unsigned char> second(BYTES);
        for(size_t i = 0; i < hostX.size(); ++i)
        {
            hostX[i] = T(static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0f);
            hostDy[i] = T(static_cast<float>(1 + i % 13) / 8.0f);
        }
        const Workspace deviceX(BYTES);
        const Workspace deviceDy(BYTES);
        const Workspace deviceDx(BYTES);
        const Workspace scratch(static_cast<size_t>(workspaceBytes));
        ASSERT_EQ(hipMemcpy(deviceX.get(), hostX.data(), BYTES, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(deviceDy.get(), hostDy.data(), BYTES, hipMemcpyHostToDevice),
                  hipSuccess);
        std::unordered_map<int64_t, void*> pack{{x->get_uid(), deviceX.get()},
                                                {dy->get_uid(), deviceDy.get()},
                                                {dx->get_uid(), deviceDx.get()}};
        const auto run
            = [&](int outputSentinel, int scratchSentinel, std::vector<unsigned char>& output) {
                  ASSERT_EQ(hipMemsetAsync(deviceDx.get(), outputSentinel, BYTES, this->_stream),
                            hipSuccess);
                  if(workspaceBytes != 0)
                  {
                      ASSERT_EQ(hipMemsetAsync(scratch.get(),
                                               scratchSentinel,
                                               static_cast<size_t>(workspaceBytes),
                                               this->_stream),
                                hipSuccess);
                  }
                  const auto result = graph.execute(
                      this->_handle, pack, workspaceBytes != 0 ? scratch.get() : nullptr);
                  ASSERT_EQ(hipStreamSynchronize(this->_stream), hipSuccess);
                  ASSERT_NO_FATAL_FAILURE(assertOk(result));
                  ASSERT_EQ(hipMemcpy(output.data(), deviceDx.get(), BYTES, hipMemcpyDeviceToHost),
                            hipSuccess);
              };
        ASSERT_NO_FATAL_FAILURE(run(0xA5, 0x3C, first));
        ASSERT_NO_FATAL_FAILURE(run(0x5A, 0xC3, second));
        EXPECT_EQ(first, second);
    }
};

using IntegrationGpuDeterministicActivationBackwardFp32 = DeterministicActivationBackward<float>;
using IntegrationGpuDeterministicActivationBackwardFp16 = DeterministicActivationBackward<half>;

// ============================================================================
// Binary Pointwise Determinism Test
// ============================================================================
// No SKIP_IF_WINDOWS/SKIP_IF_ASAN here either, for the same reason as unary
// activation above: miopenOpTensor is a plain elementwise kernel, not a
// rocBLAS/Tensile/CK GEMM path.

template <typename DataType>
class DeterministicBinaryPointwise : public DeterministicTestBase<pointwise_common::ModeCase>
{
protected:
    void runDeterminismTest()
    {
        const auto& testCase = DeterministicTestBase<pointwise_common::ModeCase>::GetParam();

        const std::vector<int64_t> dims = {2, 4, 8, 8};
        const unsigned seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();

        Graph graphObj;
        graphObj.set_name("DeterministicBinaryPointwiseTest");
        graphObj.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

        const auto dataType = getDataTypeEnumFromType<DataType>();
        graphObj.set_intermediate_data_type(dataType)
            .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
            .set_io_data_type(dataType);

        const auto xTensorAttr = std::make_shared<TensorAttributes>(
            makeTensorAttributes("x", dims, generateStrides(dims)));
        const auto yTensorAttr = std::make_shared<TensorAttributes>(
            makeTensorAttributes("y", dims, generateStrides(dims)));

        PointwiseAttributes pwAttrs;
        pwAttrs.set_mode(sdkToFrontendPointwiseMode(testCase.mode));

        const auto outTensorAttr = graphObj.pointwise(xTensorAttr, yTensorAttr, pwAttrs);
        outTensorAttr->set_output(true);

        auto result = graphObj.build(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        GraphTensorBundle bundle1;
        GraphTensorBundle bundle2;
        populateBundleFromGraph(graphObj, bundle1);
        populateBundleFromGraph(graphObj, bundle2);
        randomizeBundle(bundle1, seed);
        randomizeBundle(bundle2, seed);

        int64_t workspaceSize;
        result = graphObj.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const Workspace workspace(static_cast<size_t>(workspaceSize));

        auto variantPack1 = bundle1.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack1, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        auto variantPack2 = bundle2.toDeviceVariantPack();
        result = graphObj.execute(_handle, variantPack2, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        assertBundleOutputsMatch(bundle1, bundle2, outTensorAttr->get_uid(), _stream);
    }
};

using IntegrationGpuDeterministicBinaryPointwiseFp32 = DeterministicBinaryPointwise<float>;
using IntegrationGpuDeterministicBinaryPointwiseFp16 = DeterministicBinaryPointwise<half>;

} // namespace

// ============================================================================
// Convolution Forward Determinism Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicConvFwdNchwFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvFwdNchwBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvFwdNchwFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdNchwFp32,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdNchwBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdNchwFp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

// NHWC Layout Tests
TEST_P(IntegrationGpuDeterministicConvFwdNhwcFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

TEST_P(IntegrationGpuDeterministicConvFwdNhwcBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

TEST_P(IntegrationGpuDeterministicConvFwdNhwcFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdNhwcFp32,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdNhwcBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdNhwcFp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

// 5D NCDHW Layout Tests
TEST_P(IntegrationGpuDeterministicConvFwd5dNcdhwFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

TEST_P(IntegrationGpuDeterministicConvFwd5dNcdhwBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

TEST_P(IntegrationGpuDeterministicConvFwd5dNcdhwFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwd5dNcdhwFp32,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwd5dNcdhwBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwd5dNcdhwFp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

// 5D NDHWC Layout Tests
TEST_P(IntegrationGpuDeterministicConvFwd5dNdhwcFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

TEST_P(IntegrationGpuDeterministicConvFwd5dNdhwcBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

TEST_P(IntegrationGpuDeterministicConvFwd5dNdhwcFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwd5dNdhwcFp32,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwd5dNdhwcBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwd5dNdhwcFp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

// ============================================================================
// Convolution Backward Data (Dgrad) Determinism Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicConvDgradNchwFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvDgradNchwBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvDgradNchwFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgradNchwFp32,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgradNchwBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgradNchwFp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

// NHWC Layout Tests
TEST_P(IntegrationGpuDeterministicConvDgradNhwcFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

TEST_P(IntegrationGpuDeterministicConvDgradNhwcBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

TEST_P(IntegrationGpuDeterministicConvDgradNhwcFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgradNhwcFp32,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgradNhwcBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgradNhwcFp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

// 5D NCDHW Layout Tests
TEST_P(IntegrationGpuDeterministicConvDgrad5dNcdhwFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

TEST_P(IntegrationGpuDeterministicConvDgrad5dNcdhwBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

TEST_P(IntegrationGpuDeterministicConvDgrad5dNcdhwFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgrad5dNcdhwFp32,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgrad5dNcdhwBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgrad5dNcdhwFp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

// 5D NDHWC Layout Tests
TEST_P(IntegrationGpuDeterministicConvDgrad5dNdhwcFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

TEST_P(IntegrationGpuDeterministicConvDgrad5dNdhwcBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

TEST_P(IntegrationGpuDeterministicConvDgrad5dNdhwcFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgrad5dNdhwcFp32,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgrad5dNdhwcBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvDgrad5dNdhwcFp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

// ============================================================================
// Convolution Backward Weights (Wgrad) Determinism Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicConvWgradNchwFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvWgradNchwBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvWgradNchwFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgradNchwFp32,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgradNchwBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgradNchwFp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

// NHWC Layout Tests
TEST_P(IntegrationGpuDeterministicConvWgradNhwcFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

TEST_P(IntegrationGpuDeterministicConvWgradNhwcBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

TEST_P(IntegrationGpuDeterministicConvWgradNhwcFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NHWC);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgradNhwcFp32,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgradNhwcBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgradNhwcFp16,
                         testing::ValuesIn(getDeterministicConvTestCases4D()));

// 5D NCDHW Layout Tests
TEST_P(IntegrationGpuDeterministicConvWgrad5dNcdhwFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

TEST_P(IntegrationGpuDeterministicConvWgrad5dNcdhwBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

TEST_P(IntegrationGpuDeterministicConvWgrad5dNcdhwFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCDHW);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgrad5dNcdhwFp32,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgrad5dNcdhwBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgrad5dNcdhwFp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

// 5D NDHWC Layout Tests
TEST_P(IntegrationGpuDeterministicConvWgrad5dNdhwcFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

TEST_P(IntegrationGpuDeterministicConvWgrad5dNdhwcBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

TEST_P(IntegrationGpuDeterministicConvWgrad5dNdhwcFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NDHWC);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgrad5dNdhwcFp32,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgrad5dNdhwcBfp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvWgrad5dNdhwcFp16,
                         testing::ValuesIn(getDeterministicConvTestCases5D()));

// ============================================================================
// Fused Convolution Forward + Bias + Activation Determinism Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicConvFwdBiasActivNchwFp32, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvFwdBiasActivNchwBfp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

TEST_P(IntegrationGpuDeterministicConvFwdBiasActivNchwFp16, Determinism)
{
    runDeterminismTest(TensorLayout::NCHW);
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdBiasActivNchwFp32,
                         testing::ValuesIn(getDeterministicFusedConvTestCases()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdBiasActivNchwBfp16,
                         testing::ValuesIn(getDeterministicFusedConvTestCases()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicConvFwdBiasActivNchwFp16,
                         testing::ValuesIn(getDeterministicFusedConvTestCases()));

// ============================================================================
// Batchnorm No-Solver Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicBnNoSolver, NoSolverAvailable)
{
    runNoSolverTest();
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicBnNoSolver,
                         testing::ValuesIn(getDeterministicBnTestCases()));

// ============================================================================
// Unary Activation Determinism Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicUnaryActivationFp32, Determinism)
{
    runDeterminismTest();
}

TEST_P(IntegrationGpuDeterministicUnaryActivationFp16, Determinism)
{
    runDeterminismTest();
}

INSTANTIATE_TEST_SUITE_P(
    Smoke,
    IntegrationGpuDeterministicUnaryActivationFp32,
    testing::ValuesIn(test_activation_common::createFwdActivationSmokeCases()));

INSTANTIATE_TEST_SUITE_P(
    Smoke,
    IntegrationGpuDeterministicUnaryActivationFp16,
    testing::ValuesIn(test_activation_common::createFwdActivationSmokeCases()));

namespace
{

// Kept out of createFwdActivationSmokeCases(), which also drives the fused convolution tests.
std::vector<test_activation_common::ActivTestCase> createAbsIdentityCases()
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    return {test_activation_common::ActivTestCase(PointwiseMode::ABS),
            test_activation_common::ActivTestCase(PointwiseMode::IDENTITY)};
}

} // namespace

INSTANTIATE_TEST_SUITE_P(SmokeAbsIdentity,
                         IntegrationGpuDeterministicUnaryActivationFp32,
                         testing::ValuesIn(createAbsIdentityCases()));

INSTANTIATE_TEST_SUITE_P(SmokeAbsIdentity,
                         IntegrationGpuDeterministicUnaryActivationFp16,
                         testing::ValuesIn(createAbsIdentityCases()));

// ============================================================================
// Activation Backward Determinism Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicActivationBackwardFp32, Determinism)
{
    runDeterminismTest();
}

TEST_P(IntegrationGpuDeterministicActivationBackwardFp16, Determinism)
{
    runDeterminismTest();
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicActivationBackwardFp32,
                         testing::Values(PointwiseMode::RELU_BWD,
                                         PointwiseMode::SIGMOID_BWD,
                                         PointwiseMode::TANH_BWD));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicActivationBackwardFp16,
                         testing::Values(PointwiseMode::RELU_BWD,
                                         PointwiseMode::SIGMOID_BWD,
                                         PointwiseMode::TANH_BWD));

// ============================================================================
// Binary Pointwise Determinism Tests
// ============================================================================

TEST_P(IntegrationGpuDeterministicBinaryPointwiseFp32, Determinism)
{
    runDeterminismTest();
}

TEST_P(IntegrationGpuDeterministicBinaryPointwiseFp16, Determinism)
{
    runDeterminismTest();
}

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicBinaryPointwiseFp32,
                         testing::ValuesIn(pointwise_common::getBinaryModeCases()));

INSTANTIATE_TEST_SUITE_P(Smoke,
                         IntegrationGpuDeterministicBinaryPointwiseFp16,
                         testing::ValuesIn(pointwise_common::getBinaryModeCases()));
