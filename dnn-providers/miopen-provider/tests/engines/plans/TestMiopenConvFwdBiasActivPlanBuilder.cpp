/* Copyright © Advanced Micro Devices, Inc., or its affiliates. */
/* SPDX-License-Identifier:  MIT */

#include "MiopenApi.hpp"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/ConvolutionFpropAttributes.hpp>
#include <hipdnn_frontend/attributes/PointwiseAttributes.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "engines/plans/MiopenConvFwdBiasActivPlanBuilder.hpp"
#include "tests/common/ActivationCommon.hpp"
#include "tests/common/ConvolutionCommon.hpp"
#include "tests/common/MiopenTensorAlignmentTestUtils.hpp"
#include "tests/common/TestWorkarounds.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace miopen_plugin;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_frontend::graph;

class TestMiopenConvFwdBiasActivPlanBuilder : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        // No #6979 SKIP here: every TEST_F in this fixture exercises non-CBA
        // graphs or mocks, so isApplicable returns false regardless of whether
        // the device has a CBA solver. The skip belongs in the GPU fixture
        // below where buildPlan is actually invoked on a CBA graph.
        _dummyHandle = std::make_unique<HipdnnMiopenHandle>();
    }

    MiopenConvFwdBiasActivPlanBuilder _planBuilder;
    std::unique_ptr<HipdnnMiopenHandle> _dummyHandle;
};

enum class TypeKey
{
    X,
    W,
    BIAS,
    Y_CONV,
    Y_BIAS,
    Y,
    BIAS_COMPUTE,
    CONV_COMPUTE,
    ACTIV_COMPUTE
};

enum class FusedOp
{
    CA,
    CBA
};

static std::ostream& operator<<(std::ostream& os, TypeKey tk)
{
    std::vector<const char*> keyMap{"x",
                                    "y",
                                    "bias",
                                    "y_conv",
                                    "y_bias",
                                    "y",
                                    "bias_compute_type",
                                    "conv_compute_type",
                                    "activation_compute_type"};
    os << keyMap[static_cast<size_t>(tk)];
    return os;
}

static std::ostream& operator<<(std::ostream& os, FusedOp op)
{
    std::vector<const char*> keyMap{"CA", "CBA"};
    os << keyMap[static_cast<size_t>(op)];
    return os;
}

struct ConvolutionBiasActivationTestParam
{
    FusedOp op;
    test_conv_common::ConvTestCase convTestCase;
    hipdnn_data_sdk::utilities::TensorLayout layout;
    test_activation_common::ActivTestCase activTestCase;
    hipdnn_frontend::DataType defaultDataType;
    std::unordered_map<TypeKey, hipdnn_frontend::DataType> dataTypes;
    std::vector<TypeKey> virtualTensors;
    bool isApplicable;

    std::string label;

    // Dims of the ADD operand that is not the convolution output. Empty: the per-channel bias
    // getDerivedShape(yDims).
    // Explicit init avoids -Wmissing-field-initializers on the Param{...} that stop at label.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<int64_t> biasDimsOverride{};
    // Pass that operand as the first input of the ADD (bias + y_conv) instead of the second.
    bool biasFirst = false;

    friend std::ostream& operator<<(std::ostream& os, const ConvolutionBiasActivationTestParam& tc)
    {
        using namespace hipdnn_data_sdk::utilities;
        os << tc.label;
        os << ", Operation:" << tc.op;
        os << ", Conv: " << tc.convTestCase;
        os << ", Layout: "
           << (tc.layout.name.empty() ? vecToString(tc.layout.strideOrder) : tc.layout.name);
        os << ", Activ: " << tc.activTestCase;
        os << ", DefaultDataType: " << tc.defaultDataType;
        os << ", DataTypes: [";
        for(const auto& [typeKey, dataType] : tc.dataTypes)
        {
            os << typeKey << ": " << dataType << ", ";
        }
        os << "], ";
        os << "Virtual tensors: " << vecToString(tc.virtualTensors);
        os << ", Bias dims override: " << vecToString(tc.biasDimsOverride);
        os << ", Bias first: " << tc.biasFirst;

        return os;
    }
};

class TestGpuMiopenConvFwdBiasActivPlanBuilder
    : public ::testing::TestWithParam<ConvolutionBiasActivationTestParam>
{
protected:
    void SetUp() override
    {
        // Re-enable in Windows once CK is supported
        SKIP_IF_WINDOWS();

        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();

        auto param = GetParam();
        const auto& convTestCase = param.convTestCase;
        auto& activTestCase = param.activTestCase;
        const auto& layout = param.layout;

        const auto isVirtual = [&param](TypeKey key) {
            return std::find(param.virtualTensors.begin(), param.virtualTensors.end(), key)
                   != param.virtualTensors.end();
        };

        _graphObj.set_compute_data_type(
            hipdnn_frontend::DataType::
                FLOAT); // Consider for simplicity making this the data type too

        _graphObj.set_intermediate_data_type(param.defaultDataType);
        _graphObj.set_io_data_type(param.defaultDataType);

        auto xTensorAttrObj
            = makeTensorAttributes("x",
                                   param.dataTypes[TypeKey::X],
                                   convTestCase.xDims,
                                   generateStrides(convTestCase.xDims, layout.strideOrder));
        const auto xTensorAttr = std::make_shared<TensorAttributes>(std::move(xTensorAttrObj));
        xTensorAttr->set_is_virtual(isVirtual(TypeKey::X));

        auto wTensorAttrObj
            = makeTensorAttributes("w",
                                   param.dataTypes[TypeKey::W],
                                   convTestCase.wDims,
                                   generateStrides(convTestCase.wDims, param.layout.strideOrder));
        const auto wTensorAttr = std::make_shared<TensorAttributes>(std::move(wTensorAttrObj));
        wTensorAttr->set_is_virtual(isVirtual(TypeKey::W));

        ConvFpropAttributes convAttrs;
        convAttrs.set_pre_padding(convTestCase.convPrePadding);
        convAttrs.set_post_padding(convTestCase.convPostPadding);
        convAttrs.set_stride(convTestCase.convStride);
        convAttrs.set_dilation(convTestCase.convDilation);
        convAttrs.set_compute_data_type(param.dataTypes[TypeKey::CONV_COMPUTE]);

        const auto yConvTensorAttr = _graphObj.conv_fprop(xTensorAttr, wTensorAttr, convAttrs);
        yConvTensorAttr->set_data_type(param.dataTypes[TypeKey::Y_CONV]);
        yConvTensorAttr->set_dim(convTestCase.yDims);
        yConvTensorAttr->set_stride(generateStrides(convTestCase.yDims, layout.strideOrder));
        yConvTensorAttr->set_is_virtual(isVirtual(TypeKey::Y_CONV));
        std::shared_ptr<TensorAttributes> yBiasTensorAttr;
        if(param.op == FusedOp::CBA)
        {
            const auto biasDims = param.biasDimsOverride.empty()
                                      ? getDerivedShape(convTestCase.yDims)
                                      : param.biasDimsOverride;

            auto biasTensorAttrObj
                = makeTensorAttributes("bias",
                                       param.dataTypes[TypeKey::BIAS],
                                       biasDims,
                                       generateStrides(biasDims, layout.strideOrder));
            const auto biasTensorAttr
                = std::make_shared<TensorAttributes>(std::move(biasTensorAttrObj));
            biasTensorAttr->set_is_virtual(isVirtual(TypeKey::BIAS));

            PointwiseAttributes biasAttrs;
            biasAttrs.set_name("bias");
            biasAttrs.set_mode(hipdnn_frontend::PointwiseMode::ADD);
            biasAttrs.set_compute_data_type(param.dataTypes[TypeKey::BIAS_COMPUTE]);

            yBiasTensorAttr = param.biasFirst
                                  ? _graphObj.pointwise(biasTensorAttr, yConvTensorAttr, biasAttrs)
                                  : _graphObj.pointwise(yConvTensorAttr, biasTensorAttr, biasAttrs);
            yBiasTensorAttr->set_name("y_bias");
            yBiasTensorAttr->set_data_type(param.dataTypes[TypeKey::Y_BIAS]);
            yBiasTensorAttr->set_dim(convTestCase.yDims);
            yBiasTensorAttr->set_stride(generateStrides(convTestCase.yDims, layout.strideOrder));
            yBiasTensorAttr->set_is_virtual(isVirtual(TypeKey::Y_BIAS));
        }

        PointwiseAttributes activAttrs;
        activAttrs.set_name("activation_forward");
        activAttrs.set_mode(sdkToFrontendPointwiseMode(activTestCase.mode));
        activAttrs.set_compute_data_type(param.dataTypes[TypeKey::ACTIV_COMPUTE]);
        if(activTestCase.reluLowerClip.has_value())
        {
            activAttrs.set_relu_lower_clip(activTestCase.reluLowerClip.value());
        }
        if(activTestCase.reluUpperClip.has_value())
        {
            activAttrs.set_relu_upper_clip(activTestCase.reluUpperClip.value());
        }
        if(activTestCase.reluLowerClipSlope.has_value())
        {
            activAttrs.set_relu_lower_clip_slope(activTestCase.reluLowerClipSlope.value());
        }
        if(activTestCase.swishBeta.has_value())
        {
            activAttrs.set_swish_beta(activTestCase.swishBeta.value());
        }
        if(activTestCase.eluAlpha.has_value())
        {
            activAttrs.set_elu_alpha(activTestCase.eluAlpha.value());
        }
        if(activTestCase.softplusBeta.has_value())
        {
            activAttrs.set_softplus_beta(activTestCase.softplusBeta.value());
        }

        const auto yTensorAttr = _graphObj.pointwise(
            param.op == FusedOp::CBA ? yBiasTensorAttr : yConvTensorAttr, activAttrs);
        yTensorAttr->set_data_type(param.dataTypes[TypeKey::Y]);
        yTensorAttr->set_dim(convTestCase.yDims);
        yTensorAttr->set_stride(generateStrides(convTestCase.yDims, layout.strideOrder));
        yTensorAttr->set_output(true);
        yTensorAttr->set_is_virtual(isVirtual(TypeKey::Y));

        const auto status = _graphObj.validate();
        ASSERT_TRUE(status.is_good());

        _isApplicable = param.isApplicable;
    }

    MiopenConvFwdBiasActivPlanBuilder _planBuilder;
    std::unique_ptr<HipdnnMiopenHandle> _handle;

    Graph _graphObj;
    bool _isApplicable;
};

static test_conv_common::ConvTestCase validConvTestCase4d()
{
    return {{2, 3, 4, 4}, {1, 3, 2, 2}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, 0};
}

static test_conv_common::ConvTestCase validConvTestCase5d()
{
    return {{2, 3, 4, 4, 4}, {1, 3, 2, 2, 2}, {0, 0, 0}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, 0};
};

static test_conv_common::ConvTestCase validConvTestCase4dMultiChannel()
{
    return {{2, 3, 4, 4}, {4, 3, 2, 2}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, 0};
}

static test_activation_common::ActivTestCase validActivTestCase()
{
    return {hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.0,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt};
};

static std::vector<ConvolutionBiasActivationTestParam> testParams()
{
    using Param = ConvolutionBiasActivationTestParam;
    using DataType = hipdnn_frontend::DataType;

    std::vector<Param> params = {
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid NCHW"},
        Param{FusedOp::CBA,
              validConvTestCase5d(),
              TensorLayout::NCDHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid NCDHW"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NHWC,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid NHWC"},
        Param{FusedOp::CBA,
              validConvTestCase5d(),
              TensorLayout::NDHWC,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid NDHWC"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout{"", {0, 1, 2, 3}},
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Unsupported layout WHCN"},
        Param{FusedOp::CBA,
              validConvTestCase5d(),
              TensorLayout{"", {0, 1, 2, 3, 4}},
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Unsupported layout WHDCN"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV},
              true,
              "Valid NCHW"},
        Param{FusedOp::CA,
              validConvTestCase5d(),
              TensorLayout::NCDHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV},
              true,
              "Valid NCDHW"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NHWC,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV},
              true,
              "Valid NHWC"},
        Param{FusedOp::CA,
              validConvTestCase5d(),
              TensorLayout::NDHWC,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV},
              true,
              "Valid NDHWC"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout{"", {0, 1, 2, 3}},
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV},
              false,
              "Unsupported layout WHCN"},
        Param{FusedOp::CA,
              validConvTestCase5d(),
              TensorLayout{"", {0, 1, 2, 3, 4}},
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV},
              false,
              "Unsupported layout WHDCN"},

        // Virtual checks
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV},
              false,
              "Invalid, y_bias is non-virtual"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_BIAS},
              false,
              "Invalid, y_conv is non-virtual"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {},
              false,
              "Invalid, y_conv is non-virtual"},

        // Intermediate datatypes and compute type
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::BFLOAT16,
              {{TypeKey::BIAS_COMPUTE, DataType::BFLOAT16}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid Bfloat16"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::BFLOAT16,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Bfloat16, bias compute_data_type should be Bfloat16"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::CONV_COMPUTE, DataType::BFLOAT16},
               {TypeKey::BIAS_COMPUTE, DataType::BFLOAT16}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Bfloat16, conv compute_data_type should be Float"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::ACTIV_COMPUTE, DataType::BFLOAT16},
               {TypeKey::BIAS_COMPUTE, DataType::BFLOAT16}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Bfloat16, activation compute_data_type should be float"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::BIAS_COMPUTE, DataType::BFLOAT16}, {TypeKey::Y_CONV, DataType::HALF}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Bfloat16, y_conv intermediate tensor must be Bfloat16 or Float"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::BIAS_COMPUTE, DataType::BFLOAT16}, {TypeKey::Y_BIAS, DataType::HALF}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Bfloat16, y_bias intermediate tensor must be Bfloat16 or Float"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::BFLOAT16,
              {{TypeKey::Y_CONV, DataType::FLOAT}},
              {TypeKey::Y_CONV},
              true,
              "Valid Bfloat16"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::CONV_COMPUTE, DataType::BFLOAT16}},
              {TypeKey::Y_CONV},
              false,
              "Invalid Bfloat16, conv compute_data_type should be Float"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::ACTIV_COMPUTE, DataType::BFLOAT16}},
              {TypeKey::Y_CONV},
              false,
              "Invalid Bfloat16, activation compute_data_type should be float"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::Y_CONV, DataType::BFLOAT16}},
              {TypeKey::Y_CONV},
              false,
              "Invalid Bfloat16, y_conv intermediate tensor must be Float"},

        // Bias operand: a per-channel bias [1, K, 1, 1] of the io data type is the only operand the
        // fused solver computes correctly (ALMIOPEN-3014, ALMIOPEN-3016). The valid cases above
        // are the controls for the shapes and types below; a negative is discriminating only on a
        // device that has a fused solver for its graph.
        Param{FusedOp::CBA,
              validConvTestCase4dMultiChannel(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid per-channel bias, K > 1"},
        Param{FusedOp::CBA,
              validConvTestCase4dMultiChannel(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid per-channel bias as the first add operand",
              {},
              true},
        Param{FusedOp::CBA,
              validConvTestCase4dMultiChannel(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid, the add operand is a full-size residual",
              {2, 4, 3, 3}},
        Param{FusedOp::CBA,
              validConvTestCase4dMultiChannel(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid, the add operand is a full-size residual as the first add operand",
              {2, 4, 3, 3},
              true},
        Param{FusedOp::CBA,
              validConvTestCase4dMultiChannel(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid, the add operand is a scalar while K > 1",
              {1, 1, 1, 1}},
        Param{FusedOp::CBA,
              validConvTestCase4dMultiChannel(),
              TensorLayout::NHWC,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid, the add operand is a full-size residual in NHWC",
              {2, 4, 3, 3}},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid, the add operand is a full-size residual while K == 1",
              {2, 1, 3, 3}},

        // Bias data type: it must equal the io data type. An fp32 bias on a half or bfloat16
        // convolution passes the intermediate data type checks because the convolution
        // intermediate is float, so the intermediates and the bias compute type are float here.
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::HALF,
              {{TypeKey::BIAS_COMPUTE, DataType::HALF}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Valid Half"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::HALF,
              {{TypeKey::BIAS, DataType::FLOAT},
               {TypeKey::BIAS_COMPUTE, DataType::FLOAT},
               {TypeKey::Y_CONV, DataType::FLOAT},
               {TypeKey::Y_BIAS, DataType::FLOAT}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Half, the bias is Float"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::HALF,
              {{TypeKey::BIAS, DataType::FLOAT},
               {TypeKey::BIAS_COMPUTE, DataType::FLOAT},
               {TypeKey::Y_CONV, DataType::FLOAT},
               {TypeKey::Y_BIAS, DataType::FLOAT}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Half, the bias is Float and the first add operand",
              {},
              true},
        // The bias data type is compared with the input, not with the weights: with a Half input
        // and Float weights, a Float bias (the data type of the weights) is not applicable.
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::HALF,
              {{TypeKey::W, DataType::FLOAT},
               {TypeKey::BIAS, DataType::FLOAT},
               {TypeKey::BIAS_COMPUTE, DataType::FLOAT},
               {TypeKey::Y_CONV, DataType::FLOAT},
               {TypeKey::Y_BIAS, DataType::FLOAT}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Half input and Float weights, the bias is Float"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::HALF,
              {{TypeKey::W, DataType::FLOAT},
               {TypeKey::BIAS, DataType::FLOAT},
               {TypeKey::BIAS_COMPUTE, DataType::FLOAT},
               {TypeKey::Y_CONV, DataType::FLOAT},
               {TypeKey::Y_BIAS, DataType::FLOAT}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Half input and Float weights, the bias is Float and the first add operand",
              {},
              true},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::BFLOAT16,
              {{TypeKey::BIAS, DataType::FLOAT},
               {TypeKey::BIAS_COMPUTE, DataType::FLOAT},
               {TypeKey::Y_CONV, DataType::FLOAT},
               {TypeKey::Y_BIAS, DataType::FLOAT}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Bfloat16, the bias is Float"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::FLOAT,
              {{TypeKey::BIAS, DataType::HALF}, {TypeKey::BIAS_COMPUTE, DataType::HALF}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Float, the bias is Half"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              validActivTestCase(),
              hipdnn_frontend::DataType::BFLOAT16,
              {{TypeKey::BIAS, DataType::HALF},
               {TypeKey::BIAS_COMPUTE, DataType::HALF},
               {TypeKey::Y_CONV, DataType::FLOAT},
               {TypeKey::Y_BIAS, DataType::FLOAT}},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Invalid Bfloat16, the bias is Half"},
        // Activation modes
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, std::nullopt, 0.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Clipped RELU is supported"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, 0.0, 1.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "CLAMP is supported"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                  std::nullopt,
                  std::nullopt,
                  1.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Leaky RELU is NOT supported"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                  std::nullopt,
                  std::nullopt,
                  0.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "RELU with zero slope is supported"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, -1.0, 1.0, 0.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "CLAMP with zero slope is supported"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, 0.5, std::nullopt},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "CLAMP with a lower clip only is supported"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, 0.5, std::nullopt},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "CLAMP with a lower clip only is supported"},
        Param{FusedOp::CBA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                  0.5,
                  std::nullopt,
                  0.01},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Leaky RELU with a lower clip is NOT supported"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, std::nullopt, 0.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Clipped RELU is supported"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, 0.0, 1.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "CLAMP is supported"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                  std::nullopt,
                  std::nullopt,
                  1.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              false,
              "Leaky RELU is NOT supported"},
        Param{FusedOp::CA,
              validConvTestCase4d(),
              TensorLayout::NCHW,
              test_activation_common::ActivTestCase{
                  hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                  std::nullopt,
                  6.0,
                  0.0},
              hipdnn_frontend::DataType::FLOAT,
              {},
              {TypeKey::Y_CONV, TypeKey::Y_BIAS},
              true,
              "Clipped RELU with zero slope is supported"},
    };

    return params;
}

TEST_P(TestGpuMiopenConvFwdBiasActivPlanBuilder, IsApplicableGetWorkspaceSizeAndBuildPlan)
{
    auto [graphBuffer, serErr] = _graphObj.to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const auto graph = GraphWrapper(graphBuffer.data(), graphBuffer.size());
    const MockEngineConfig mockEngineConfig;

    // Per ROCm/rocm-libraries#6979: when this case expects an applicable engine
    // but the device's MIOpen has no CBA solver, skip rather than fail.
    // Negative cases (`_isApplicable == false`) intentionally proceed: their
    // rejection assertion passes either way.
    if(_isApplicable)
    {
        SKIP_IF_NO_APPLICABLE_CBA_ENGINE(*_handle, _planBuilder, graph);
    }

    EXPECT_EQ(_planBuilder.isApplicable(*_handle, graph), _isApplicable);

    if(_isApplicable)
    {
        const HipdnnMiopenSettings settings;
        EXPECT_NO_THROW(_planBuilder.getMaxWorkspaceSize(*_handle, graph, settings));

        HipdnnMiopenContext ctx;
        ASSERT_NO_THROW(_planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuMiopenConvFwdBiasActivPlanBuilder,
                         testing::ValuesIn(testParams()));

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, IsApplicableReturnsFalseForUnsupportedGraph)
{
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
        EXPECT_FALSE(applicable);
    }
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormBwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
        EXPECT_FALSE(applicable);
    }
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
        EXPECT_FALSE(applicable);
    }
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
        EXPECT_FALSE(applicable);
    }
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
        EXPECT_FALSE(applicable);
    }
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, IsApplicableReturnsFalseForOverrideShapeEnabledGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdBiasActivGraph(
        {4, 4, 4, 4},
        {64, 16, 4, 1},
        {4, 4, 1, 1},
        {4, 1, 1, 1},
        {4, 4, 4, 4},
        {64, 16, 4, 1},
        {0, 0},
        {0, 0},
        {1, 1},
        {1, 1},
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        /*overrideShapeEnabled=*/true);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
    EXPECT_FALSE(applicable);
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, IsApplicableReturnsFalseForWrongNodeCountGraph)
{
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(1));
        const bool applicable = _planBuilder.isApplicable(*_dummyHandle, mockGraph);
        EXPECT_FALSE(applicable);
    }
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(4));
        const bool applicable = _planBuilder.isApplicable(*_dummyHandle, mockGraph);
        EXPECT_FALSE(applicable);
    }
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, GetWorkspaceSizeThrowsForWrongNodeCountGraph)
{
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(1));

        const HipdnnMiopenSettings settings;
        EXPECT_THROW(_planBuilder.getMaxWorkspaceSize(*_dummyHandle, mockGraph, settings),
                     hipdnn_plugin_sdk::HipdnnPluginException);
    }
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(4));

        const HipdnnMiopenSettings settings;
        EXPECT_THROW(_planBuilder.getMaxWorkspaceSize(*_dummyHandle, mockGraph, settings),
                     hipdnn_plugin_sdk::HipdnnPluginException);
    }
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, GetWorkspaceSizeThrowsForUnsupportedGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const HipdnnMiopenSettings settings;
    EXPECT_THROW(_planBuilder.getMaxWorkspaceSize(*_dummyHandle, graph, settings),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, BuildPlanThrowsForWrongNodeCountGraph)
{
    const MockEngineConfig mockConfig;

    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(1));
        HipdnnMiopenContext ctx;

        EXPECT_THROW(_planBuilder.buildPlan(*_dummyHandle, mockGraph, mockConfig, ctx),
                     hipdnn_plugin_sdk::HipdnnPluginException);
        EXPECT_FALSE(ctx.hasValidPlan());
    }
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(4));
        HipdnnMiopenContext ctx;

        EXPECT_THROW(_planBuilder.buildPlan(*_dummyHandle, mockGraph, mockConfig, ctx),
                     hipdnn_plugin_sdk::HipdnnPluginException);
        EXPECT_FALSE(ctx.hasValidPlan());
    }
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, BuildPlanThrowsForUnsupportedGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    HipdnnMiopenContext ctx;
    const MockEngineConfig mockConfig;

    EXPECT_THROW(_planBuilder.buildPlan(*_dummyHandle, graph, mockConfig, ctx),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_FALSE(ctx.hasValidPlan());
}

// The handle-free checks of isApplicable, runnable without a device.
namespace
{

bool isCbaGraphApplicable(const flatbuffers::FlatBufferBuilder& builder)
{
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    return MiopenConvFwdBiasActivPlanBuilder::isGraphApplicable(graph);
}

flatbuffers::FlatBufferBuilder editCbaTensor(
    const flatbuffers::FlatBufferBuilder& source,
    const std::string& name,
    const std::function<void(hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT&)>& edit)
{
    return mutateGraph(source, [&](hipdnn_flatbuffers_sdk::data_objects::GraphT& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->name == name)
            {
                edit(*tensor);
            }
        }
    });
}

flatbuffers::FlatBufferBuilder cbaGraphWithPassByValueTensor(const std::string& tensorName)
{
    return editCbaTensor(createValidConvFwdBiasActivGraph(),
                         tensorName,
                         [](hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& t) {
                             t.is_runtime_pass_by_value = true;
                         });
}

// x is NCHW; a channels-last final output does not match the fused descriptor.
flatbuffers::FlatBufferBuilder cbaGraphWithFinalOutputLayoutMismatch()
{
    return editCbaTensor(createValidConvFwdBiasActivGraph(),
                         "y",
                         [](hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& t) {
                             t.strides = {64, 1, 16, 4};
                         });
}

struct GraphWithDeclinedTensors
{
    flatbuffers::FlatBufferBuilder builder;
    const char* reason;
};

flatbuffers::FlatBufferBuilder cbaGraphWithInputAboveSizeLimit(bool withBias)
{
    const std::vector<int64_t> xDims = {1, 1, 46341, 46341};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 23171, 23171};
    const auto xStrides = generateStrides(xDims);
    const auto wStrides = generateStrides(wDims);
    const auto yStrides = generateStrides(yDims);
    return withBias
               ? createValidConvFwdBiasActivGraph(
                     xDims, xStrides, wDims, wStrides, yDims, yStrides, {0, 0}, {0, 0}, {2, 2})
               : createValidConvFwdActivGraph(
                     xDims, xStrides, wDims, wStrides, yDims, yStrides, {0, 0}, {0, 0}, {2, 2});
}

flatbuffers::FlatBufferBuilder cbaGraphWithOutputAboveSizeLimit(bool withBias)
{
    const std::vector<int64_t> xDims = {1, 1, 40000, 40000};
    const std::vector<int64_t> wDims = {2, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 2, 40000, 40000};
    const auto xStrides = generateStrides(xDims);
    const auto wStrides = generateStrides(wDims);
    const auto yStrides = generateStrides(yDims);
    return withBias
               ? createValidConvFwdBiasActivGraph(xDims, xStrides, wDims, wStrides, yDims, yStrides)
               : createValidConvFwdActivGraph(xDims, xStrides, wDims, wStrides, yDims, yStrides);
}

// Descending input strides put the zero-extent dim outermost so packedStridesInLayoutOrder would
// multiply HUGE_DIM * HUGE_DIM before reaching dim 0, overflowing int64_t into wrappedOutputStrides
// if the saturatingExtent guard in checkOutputMatchesFusedDescriptor were omitted.
flatbuffers::FlatBufferBuilder cbaGraphWithZeroExtentOutputOverflowingDims()
{
    constexpr int64_t HUGE_DIM = int64_t{1} << 40;
    const std::vector<int64_t> dims = {0, HUGE_DIM, HUGE_DIM, 1};
    const std::vector<int64_t> inputStrides = {4, 3, 2, 1};
    const std::vector<int64_t> wrappedOutputStrides = {0, HUGE_DIM, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const auto wStrides = generateStrides(wDims);
    return createValidConvFwdActivGraph(
        dims, inputStrides, wDims, wStrides, dims, wrappedOutputStrides);
}

// Graphs that pass the node-level checks of isApplicable and are declined by the tensor checks,
// with the decline reason of each.
std::vector<GraphWithDeclinedTensors> graphsWithDeclinedTensors()
{
    std::vector<GraphWithDeclinedTensors> graphs;
    graphs.push_back({test_conv_common::cbaGraphWithFloatBiasOnHalfGraph(),
                      test_conv_common::FLOAT_BIAS_ON_HALF_GRAPH_REASON});
    graphs.push_back({cbaGraphWithFinalOutputLayoutMismatch(),
                      "Fused convolution output must be packed in the same layout as the input"});
    graphs.push_back({cbaGraphWithInputAboveSizeLimit(/*withBias=*/true),
                      "Convolution forward: tensor x has more than 2147483647 elements"});
    graphs.push_back({cbaGraphWithOutputAboveSizeLimit(/*withBias=*/false),
                      "Convolution forward: tensor y has more than 2147483647 elements"});
    graphs.push_back(
        {cbaGraphWithZeroExtentOutputOverflowingDims(),
         "Fused convolution output has dims whose element count reaches the 64-bit limit"});
    return graphs;
}

} // namespace

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, AcceptsLegalGraphs)
{
    EXPECT_TRUE(isCbaGraphApplicable(createValidConvFwdBiasActivGraph()));
    EXPECT_TRUE(isCbaGraphApplicable(createValidConvFwdActivGraph()));
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, DeclinesPassByValueTensor)
{
    for(const char* name : {"x", "w", "bias", "y"})
    {
        const auto builder = cbaGraphWithPassByValueTensor(name);
        EXPECT_FALSE(isCbaGraphApplicable(builder)) << name;
    }
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, DeclinesFinalOutputLayoutMismatch)
{
    const auto builder = cbaGraphWithFinalOutputLayoutMismatch();
    EXPECT_FALSE(isCbaGraphApplicable(builder));
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, DeclinesForwardSizeAboveLimit)
{
    for(const bool withBias : {false, true})
    {
        SCOPED_TRACE(withBias ? "CBA" : "CA");
        EXPECT_FALSE(isCbaGraphApplicable(cbaGraphWithInputAboveSizeLimit(withBias)));
        EXPECT_FALSE(isCbaGraphApplicable(cbaGraphWithOutputAboveSizeLimit(withBias)));
    }
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, AcceptsForwardSizeAtLimit)
{
    constexpr int64_t MAX_ELEMENTS = std::numeric_limits<int32_t>::max();
    const std::vector<int64_t> dims = {1, 1, MAX_ELEMENTS, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const auto strides = generateStrides(dims);
    const auto wStrides = generateStrides(wDims);

    EXPECT_TRUE(isCbaGraphApplicable(
        createValidConvFwdBiasActivGraph(dims, strides, wDims, wStrides, dims, strides)));
    EXPECT_TRUE(isCbaGraphApplicable(
        createValidConvFwdActivGraph(dims, strides, wDims, wStrides, dims, strides)));
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability,
     DeclinesZeroExtentOutputWithOverflowingDims)
{
    EXPECT_FALSE(isCbaGraphApplicable(cbaGraphWithZeroExtentOutputOverflowingDims()));
}

// isApplicable must apply the handle-free checks before consulting the device.
TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, IsApplicableDeclinesPassByValueTensor)
{
    for(const char* name : {"x", "w", "bias", "y"})
    {
        const auto builder = cbaGraphWithPassByValueTensor(name);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(_planBuilder.isApplicable(*_dummyHandle, graph)) << name;
    }
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, IsApplicableDeclinesFinalOutputLayoutMismatch)
{
    const auto builder = cbaGraphWithFinalOutputLayoutMismatch();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(*_dummyHandle, graph));
}

// getMaxWorkspaceSize and buildPlan are reachable without isApplicable, so each must refuse a graph
// whose tensors the tensor checks decline, with their reason, before any MIOpen work.
TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, GetWorkspaceSizeThrowsForGraphWithDeclinedTensors)
{
    const HipdnnMiopenSettings settings;

    for(const auto& declined : graphsWithDeclinedTensors())
    {
        SCOPED_TRACE(declined.reason);
        const GraphWrapper graph(declined.builder.GetBufferPointer(), declined.builder.GetSize());
        ASSERT_FALSE(_planBuilder.isApplicable(*_dummyHandle, graph));

        EXPECT_THAT([&]() { _planBuilder.getMaxWorkspaceSize(*_dummyHandle, graph, settings); },
                    ::testing::ThrowsMessage<hipdnn_plugin_sdk::HipdnnPluginException>(
                        ::testing::HasSubstr(declined.reason)));
    }
}

TEST_F(TestMiopenConvFwdBiasActivPlanBuilder, BuildPlanThrowsForGraphWithDeclinedTensors)
{
    const MockEngineConfig mockConfig;

    for(const auto& declined : graphsWithDeclinedTensors())
    {
        SCOPED_TRACE(declined.reason);
        const GraphWrapper graph(declined.builder.GetBufferPointer(), declined.builder.GetSize());
        ASSERT_FALSE(_planBuilder.isApplicable(*_dummyHandle, graph));

        HipdnnMiopenContext ctx;
        EXPECT_THAT([&]() { _planBuilder.buildPlan(*_dummyHandle, graph, mockConfig, ctx); },
                    ::testing::ThrowsMessage<hipdnn_plugin_sdk::HipdnnPluginException>(
                        ::testing::HasSubstr(declined.reason)));
        EXPECT_FALSE(ctx.hasValidPlan());
    }
}

// Tensor ragged and byte-alignment applicability of the fused builder, runnable without a device.
namespace
{

using TensorAttributesT = hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;

using test_tensor_alignment_common::withDeviceTensorAlignment;
using test_tensor_alignment_common::withExemptTensorAlignment;
using test_tensor_alignment_common::withUnreferencedRaggedTensor;

struct NamedCbaGraph
{
    std::string name;
    flatbuffers::FlatBufferBuilder builder;
    std::vector<std::string> deviceTensorNames;
};

// 3-node (Conv + Bias + Activ) and 2-node (Conv + Activ) graphs with the names of their device
// tensors.
std::vector<NamedCbaGraph> allCbaGraphs()
{
    std::vector<NamedCbaGraph> graphs;
    graphs.push_back(
        {"convBiasActiv", createValidConvFwdBiasActivGraph(), {"x", "w", "bias", "y"}});
    graphs.push_back({"convActiv", createValidConvFwdActivGraph(), {"x", "w", "y"}});
    return graphs;
}

} // namespace

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, DeclinesRaggedTensor)
{
    for(const auto& graph : allCbaGraphs())
    {
        ASSERT_TRUE(isCbaGraphApplicable(graph.builder)) << graph.name;
        EXPECT_FALSE(
            isCbaGraphApplicable(makeGraphWithRaggedTensor(graph.builder.GetBufferPointer())))
            << graph.name;
        EXPECT_FALSE(isCbaGraphApplicable(withUnreferencedRaggedTensor(graph.builder)))
            << graph.name;
    }
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, AcceptsAlignmentFourAndEight)
{
    for(const auto& graph : allCbaGraphs())
    {
        for(const int64_t alignment : {int64_t{4}, int64_t{8}})
        {
            EXPECT_TRUE(isCbaGraphApplicable(withDeviceTensorAlignment(graph.builder, alignment)))
                << graph.name << " all tensors alignment " << alignment;
            for(const auto& tensorName : graph.deviceTensorNames)
            {
                const auto builder
                    = editCbaTensor(graph.builder, tensorName, [alignment](TensorAttributesT& t) {
                          t.alignment = alignment;
                      });
                EXPECT_TRUE(isCbaGraphApplicable(builder))
                    << graph.name << " " << tensorName << " alignment " << alignment;
            }
        }
    }
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, DeclinesAlignmentBelowFour)
{
    for(const auto& graph : allCbaGraphs())
    {
        for(const int64_t alignment : {int64_t{2}, int64_t{1}})
        {
            EXPECT_FALSE(isCbaGraphApplicable(withDeviceTensorAlignment(graph.builder, alignment)))
                << graph.name << " all tensors alignment " << alignment;
            for(const auto& tensorName : graph.deviceTensorNames)
            {
                const auto builder
                    = editCbaTensor(graph.builder, tensorName, [alignment](TensorAttributesT& t) {
                          t.alignment = alignment;
                      });
                EXPECT_FALSE(isCbaGraphApplicable(builder))
                    << graph.name << " " << tensorName << " alignment " << alignment;
            }
        }
    }
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability,
     DeclinesNonMultipleAndNonPositiveAlignment)
{
    for(const auto& graph : allCbaGraphs())
    {
        for(const int64_t alignment : {int64_t{6}, int64_t{0}, int64_t{-4}})
        {
            EXPECT_FALSE(isCbaGraphApplicable(withDeviceTensorAlignment(graph.builder, alignment)))
                << graph.name << " all tensors alignment " << alignment;
            for(const auto& tensorName : graph.deviceTensorNames)
            {
                const auto builder
                    = editCbaTensor(graph.builder, tensorName, [alignment](TensorAttributesT& t) {
                          t.alignment = alignment;
                      });
                EXPECT_FALSE(isCbaGraphApplicable(builder))
                    << graph.name << " " << tensorName << " alignment " << alignment;
            }
        }
    }
}

// The virtual convolution (and bias) intermediates have no device pointer.
TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, ExemptsVirtualIntermediateAlignments)
{
    for(const auto& graph : allCbaGraphs())
    {
        size_t exemptCount = 0;
        const auto builder = withExemptTensorAlignment(graph.builder, 1, exemptCount);
        EXPECT_GT(exemptCount, 0U) << graph.name;
        EXPECT_TRUE(isCbaGraphApplicable(builder)) << graph.name;
    }

    size_t biasGraphExempt = 0;
    EXPECT_TRUE(isCbaGraphApplicable(
        withExemptTensorAlignment(createValidConvFwdBiasActivGraph(), 1, biasGraphExempt)));
    EXPECT_EQ(biasGraphExempt, 2U) << "virtual conv and bias intermediates";
}

TEST(TestMiopenConvFwdBiasActivPlanBuilderGraphApplicability, LogsDeclineReasonForMisalignedTensor)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const auto misaligned = editCbaTensor(
        createValidConvFwdBiasActivGraph(), "x", [](TensorAttributesT& t) { t.alignment = 2; });
    EXPECT_FALSE(isCbaGraphApplicable(misaligned));

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "ConvFwdBiasActiv plan builder: "))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Tensor uid 1 byte alignment 2"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "required 4 bytes"))
        << recorder.getRecordedLogsAsString();
}
