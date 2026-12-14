// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "MiopenUtils.hpp"
#include "Workarounds.hpp"
#include "engines/plans/MiopenConvApplicabilityChecks.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivChecks.hpp"

namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability
{

using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;

namespace
{

constexpr auto LOG_PREFIX = "ConvFwdBiasResAddActiv plan builder: ";
constexpr size_t EXPECTED_NODE_COUNT = 4U;
constexpr size_t NDHWC_RANK = 5U;
constexpr size_t SPATIAL_DIM_COUNT = 3U;
constexpr int64_t TWO_GIB = int64_t{1} << 31;
constexpr int64_t MAX_INT32 = std::numeric_limits<int32_t>::max();

constexpr std::array<std::string_view, 3> XDL_SUPPORTED_ARCHS = {
    "gfx908",
    "gfx942",
    "gfx950",
};

constexpr std::array<std::string_view, 14> WMMA_SUPPORTED_ARCHS = {
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
    "gfx1170",
    "gfx1171",
    "gfx1200",
    "gfx1201",
    "gfx1250",
    "gfx1250-strict",
    "gfx1251",
};

[[noreturn]] void decline(const std::string& reason)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM, reason);
}

bool isSupportedIoDataType(DataType dataType)
{
    return dataType == DataType::FLOAT || dataType == DataType::HALF
           || dataType == DataType::BFLOAT16;
}

bool isFloatOrIoDataType(DataType candidate, DataType ioDataType)
{
    return candidate == DataType::FLOAT || candidate == ioDataType;
}

const TensorAttributes&
    lookupTensor(const conv_applicability::TensorMap& tensorMap, int64_t uid, const char* role)
{
    const auto it = tensorMap.find(uid);
    if(it == tensorMap.end() || it->second == nullptr)
    {
        decline(std::string(role) + " tensor (uid " + std::to_string(uid)
                + ") does not resolve in the graph's tensor map");
    }
    return miopen_utils::findTensorAttributes(tensorMap, uid);
}

void validateTensorCommon(const TensorAttributes& attr, bool expectedVirtual, const char* role)
{
    if(attr.virtual_() != expectedVirtual)
    {
        decline(std::string(role) + " tensor must " + (expectedVirtual ? "" : "not ")
                + "be virtual");
    }
    if(attr.ragged_offset_tensor_uid().has_value())
    {
        decline(std::string(role) + " tensor must not be ragged");
    }
    if(attr.dims() == nullptr || attr.strides() == nullptr
       || attr.dims()->size() != attr.strides()->size())
    {
        decline(std::string(role) + " tensor must have non-null dims and strides of equal length");
    }
}

std::vector<int64_t> toVector(const flatbuffers::Vector<int64_t>* values)
{
    return {values->begin(), values->end()};
}

void validateDimsAndStridesRange(const std::vector<int64_t>& dims,
                                 const std::vector<int64_t>& strides,
                                 const char* role)
{
    if(dims.empty())
    {
        decline(std::string(role) + " tensor must not have empty dims");
    }
    for(const int64_t dim : dims)
    {
        if(dim <= 0 || dim > MAX_INT32)
        {
            decline(std::string(role) + " tensor dimension " + std::to_string(dim)
                    + " must be in [1, INT32_MAX]");
        }
    }
    for(const int64_t stride : strides)
    {
        if(stride < 0 || stride > MAX_INT32)
        {
            decline(std::string(role) + " tensor stride " + std::to_string(stride)
                    + " must be in [0, INT32_MAX]");
        }
    }
}

void validateCkTensorSizeLimit(const std::vector<int64_t>& dims,
                               DataType dataType,
                               const char* role)
{
    const int64_t elemBytes = (dataType == DataType::FLOAT) ? 4 : 2;
    int64_t total = 1;
    for(const int64_t dim : dims)
    {
        if(dim > (TWO_GIB - 1) / total)
        {
            decline(std::string(role) + " tensor element count reaches or exceeds 2^31");
        }
        total *= dim;
    }
    if(total * elemBytes > TWO_GIB)
    {
        decline(std::string(role) + " tensor size in bytes exceeds 2 GiB");
    }
}

int64_t extractExternalAddOperand(const PointwiseAttributes& addAttr,
                                  int64_t expectedInputUid,
                                  const char* nodeLabel)
{
    if(!addAttr.in_1_tensor_uid().has_value())
    {
        decline(std::string(nodeLabel) + " must have two input tensors");
    }
    if(addAttr.in_2_tensor_uid().has_value())
    {
        decline(std::string(nodeLabel) + " must not have a third input tensor");
    }

    const int64_t in0 = addAttr.in_0_tensor_uid();
    const int64_t in1 = *addAttr.in_1_tensor_uid();
    const bool in0Matches = (in0 == expectedInputUid);
    const bool in1Matches = (in1 == expectedInputUid);
    if(in0Matches == in1Matches)
    {
        decline(std::string(nodeLabel)
                + " must consume the previous node's output in exactly one operand");
    }
    return in0Matches ? in1 : in0;
}

bool isCanonicalPackedNdhwc(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
{
    if(dims.size() != NDHWC_RANK || strides.size() != NDHWC_RANK)
    {
        return false;
    }
    const auto expectedStrides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::strideOrderNhwc(NDHWC_RANK));
    return strides == expectedStrides;
}

bool isFullShapeCandidate(const std::vector<int64_t>& dims,
                          const std::vector<int64_t>& strides,
                          const std::vector<int64_t>& convYDims)
{
    return dims == convYDims && isCanonicalPackedNdhwc(dims, strides);
}

bool isPerChannelBiasCandidate(const TensorAttributes& candidate,
                               const TensorAttributes& convOutput)
{
    try
    {
        conv_applicability::checkBiasIsPerChannel(candidate, convOutput);
        return true;
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
    {
        return false;
    }
}

} // namespace

ConvFwdBiasResAddActivConfig resolve(const IGraph& opGraph)
{
    // 1. Graph count & pass-by-value
    if(opGraph.nodeCount() != EXPECTED_NODE_COUNT)
    {
        decline("Expected 4 nodes, found " + std::to_string(opGraph.nodeCount()));
    }

    const auto& tensorMap = opGraph.getTensorMap();
    if(conv_applicability::hasPassByValueTensor(tensorMap))
    {
        decline("Pass-by-value tensors are not supported");
    }

    // 2. Node kinds & ops (topological order)
    const auto& convNode = opGraph.getNodeWrapper(0);
    if(convNode.attributesType() != NodeAttributes::ConvolutionFwdAttributes)
    {
        decline("Node 0 must be ConvolutionFwdAttributes, found "
                + std::string(
                    hipdnn_flatbuffers_sdk::data_objects::toString(convNode.attributesType())));
    }
    if(opGraph.getNode(0).compute_data_type() != DataType::FLOAT)
    {
        decline("Convolution forward node compute data type must be FLOAT");
    }
    const auto& convAttr = convNode.attributesAs<ConvolutionFwdAttributes>();

    const auto& add1Node = opGraph.getNodeWrapper(1);
    if(add1Node.attributesType() != NodeAttributes::PointwiseAttributes)
    {
        decline("Node 1 must be PointwiseAttributes");
    }
    const auto& add1Attr = add1Node.attributesAs<PointwiseAttributes>();
    if(add1Attr.operation() != PointwiseMode::ADD)
    {
        decline("Node 1 pointwise operation must be ADD");
    }

    const auto& add2Node = opGraph.getNodeWrapper(2);
    if(add2Node.attributesType() != NodeAttributes::PointwiseAttributes)
    {
        decline("Node 2 must be PointwiseAttributes");
    }
    const auto& add2Attr = add2Node.attributesAs<PointwiseAttributes>();
    if(add2Attr.operation() != PointwiseMode::ADD)
    {
        decline("Node 2 pointwise operation must be ADD");
    }

    const auto& activNode = opGraph.getNodeWrapper(3);
    if(activNode.attributesType() != NodeAttributes::PointwiseAttributes)
    {
        decline("Node 3 must be PointwiseAttributes");
    }
    const auto& activAttr = activNode.attributesAs<PointwiseAttributes>();
    if(activAttr.operation() != PointwiseMode::RELU_FWD)
    {
        decline("Node 3 pointwise operation must be RELU_FWD");
    }
    if(opGraph.getNode(3).compute_data_type() != DataType::FLOAT)
    {
        decline("Activation node compute data type must be FLOAT");
    }

    // 3. Node 3 activation params (plain ReLU only — MIOpen CK hardcodes max(0, x))
    if(activAttr.in_1_tensor_uid().has_value() || activAttr.in_2_tensor_uid().has_value())
    {
        decline("Activation node must be unary");
    }
    if(activAttr.elu_alpha().has_value() || activAttr.softplus_beta().has_value()
       || activAttr.swish_beta().has_value() || activAttr.relu_upper_clip().has_value()
       || miopen_utils::hasLeakyReluSlope(activAttr)
       || (activAttr.relu_lower_clip().has_value() && *activAttr.relu_lower_clip() != 0.0f))
    {
        decline("Only plain ReLU (no clip or leaky slope) is supported");
    }

    // 4. Linear edge wiring
    const int64_t ext1Uid = extractExternalAddOperand(add1Attr, convAttr.y_tensor_uid(), "Node 1");
    const int64_t ext2Uid
        = extractExternalAddOperand(add2Attr, add1Attr.out_0_tensor_uid(), "Node 2");
    if(activAttr.in_0_tensor_uid() != add2Attr.out_0_tensor_uid())
    {
        decline("Node 3 must consume Node 2's output");
    }

    // 5. Tensor lookup, virtuality, raggedness, non-null dims/strides
    const auto& x = lookupTensor(tensorMap, convAttr.x_tensor_uid(), "x");
    const auto& w = lookupTensor(tensorMap, convAttr.w_tensor_uid(), "w");
    const auto& convY = lookupTensor(tensorMap, convAttr.y_tensor_uid(), "convY");
    const auto& ext1 = lookupTensor(tensorMap, ext1Uid, "add1 external");
    const auto& t1 = lookupTensor(tensorMap, add1Attr.out_0_tensor_uid(), "add1 output");
    const auto& ext2 = lookupTensor(tensorMap, ext2Uid, "add2 external");
    const auto& t2 = lookupTensor(tensorMap, add2Attr.out_0_tensor_uid(), "add2 output");
    const auto& y = lookupTensor(tensorMap, activAttr.out_0_tensor_uid(), "y");

    validateTensorCommon(x, false, "x");
    validateTensorCommon(w, false, "w");
    validateTensorCommon(convY, true, "convY");
    validateTensorCommon(ext1, false, "add1 external");
    validateTensorCommon(t1, true, "add1 output");
    validateTensorCommon(ext2, false, "add2 external");
    validateTensorCommon(t2, true, "add2 output");
    validateTensorCommon(y, false, "y");

    const auto xDims = toVector(x.dims());
    const auto xStrides = toVector(x.strides());
    const auto wDims = toVector(w.dims());
    const auto wStrides = toVector(w.strides());
    const auto convYDims = toVector(convY.dims());
    const auto convYStrides = toVector(convY.strides());
    const auto ext1Dims = toVector(ext1.dims());
    const auto ext1Strides = toVector(ext1.strides());
    const auto ext2Dims = toVector(ext2.dims());
    const auto ext2Strides = toVector(ext2.strides());
    const auto yDims = toVector(y.dims());
    const auto yStrides = toVector(y.strides());

    // 6. Rank and WORKAROUND_ALMIOPEN_3485
    const size_t rank = xDims.size();
    if(WORKAROUND_ALMIOPEN_3485_DECLINES_RANK(rank))
    {
        decline("2D NHWC residual-add convolution fusion is declined due to MIOpen stride bug "
                "(ALMIOPEN-3485)");
    }
    if(rank != NDHWC_RANK || wDims.size() != NDHWC_RANK || convYDims.size() != NDHWC_RANK
       || yDims.size() != NDHWC_RANK)
    {
        decline("Only 3D (rank 5) NDHWC residual-add convolution fusion is supported");
    }

    // 7. Data types & compute types
    const DataType dataType = x.data_type();
    if(!isSupportedIoDataType(dataType))
    {
        decline("Unsupported IO data type: "
                + std::string(hipdnn_flatbuffers_sdk::data_objects::toString(dataType)));
    }
    if(w.data_type() != dataType || ext1.data_type() != dataType || ext2.data_type() != dataType
       || y.data_type() != dataType)
    {
        decline("All external tensors (x, w, z, bias, y) must share the same data type");
    }
    if(!isFloatOrIoDataType(convY.data_type(), dataType)
       || !isFloatOrIoDataType(t1.data_type(), dataType)
       || !isFloatOrIoDataType(t2.data_type(), dataType))
    {
        decline("Virtual intermediate tensors must use FLOAT or the IO data type");
    }
    if(!isFloatOrIoDataType(opGraph.getNode(1).compute_data_type(), dataType)
       || !isFloatOrIoDataType(opGraph.getNode(2).compute_data_type(), dataType))
    {
        decline("ADD node compute data type must be FLOAT or the IO data type");
    }

    // 8. Positive dims, int32_t bounds, and CK 2 GiB limits
    validateDimsAndStridesRange(xDims, xStrides, "x");
    validateDimsAndStridesRange(wDims, wStrides, "w");
    validateDimsAndStridesRange(convYDims, convYStrides, "convY");
    validateDimsAndStridesRange(ext1Dims, ext1Strides, "add1 external");
    validateDimsAndStridesRange(ext2Dims, ext2Strides, "add2 external");
    validateDimsAndStridesRange(yDims, yStrides, "y");

    validateCkTensorSizeLimit(xDims, dataType, "x");
    validateCkTensorSizeLimit(wDims, dataType, "w");
    validateCkTensorSizeLimit(ext1Dims, dataType, "add1 external");
    validateCkTensorSizeLimit(ext2Dims, dataType, "add2 external");
    validateCkTensorSizeLimit(yDims, dataType, "y");

    // 9. Convolution parameters, groupCount, and output dimensions
    if(convAttr.conv_mode() != ConvMode::CROSS_CORRELATION)
    {
        decline("Only CROSS_CORRELATION convolution mode is supported");
    }
    if(convAttr.pre_padding() == nullptr || convAttr.post_padding() == nullptr
       || convAttr.stride() == nullptr || convAttr.dilation() == nullptr)
    {
        decline("Convolution padding, stride, and dilation attributes must be present");
    }
    if(convAttr.pre_padding()->size() != SPATIAL_DIM_COUNT
       || convAttr.post_padding()->size() != SPATIAL_DIM_COUNT
       || convAttr.stride()->size() != SPATIAL_DIM_COUNT
       || convAttr.dilation()->size() != SPATIAL_DIM_COUNT)
    {
        decline("Convolution padding, stride, and dilation must have 3 spatial elements");
    }

    std::array<int64_t, SPATIAL_DIM_COUNT> pad{};
    std::array<int64_t, SPATIAL_DIM_COUNT> stride{};
    std::array<int64_t, SPATIAL_DIM_COUNT> dilation{};
    for(size_t i = 0; i < SPATIAL_DIM_COUNT; ++i)
    {
        const auto flatIdx = static_cast<flatbuffers::uoffset_t>(i);
        const int64_t prePad = convAttr.pre_padding()->Get(flatIdx);
        const int64_t postPad = convAttr.post_padding()->Get(flatIdx);
        const int64_t s = convAttr.stride()->Get(flatIdx);
        const int64_t d = convAttr.dilation()->Get(flatIdx);

        if(prePad != postPad)
        {
            decline("Asymmetric convolution padding is not supported");
        }
        if(prePad < 0 || prePad > MAX_INT32)
        {
            decline("Convolution padding must be in [0, INT32_MAX]");
        }
        if(s < 1 || s > MAX_INT32)
        {
            decline("Convolution stride must be in [1, INT32_MAX]");
        }
        if(d < 1 || d > MAX_INT32)
        {
            decline("Convolution dilation must be in [1, INT32_MAX]");
        }

        pad[i] = prePad;
        stride[i] = s;
        dilation[i] = d;
    }

    if(xDims[1] % wDims[1] != 0)
    {
        decline("Input channel count must be divisible by filter input channel count");
    }
    const int64_t groupCount64 = xDims[1] / wDims[1];
    if(groupCount64 < 1 || wDims[0] % groupCount64 != 0)
    {
        decline("Output channel count must be divisible by group count");
    }

    std::vector<int64_t> expectedOut(NDHWC_RANK, 0);
    expectedOut[0] = xDims[0];
    expectedOut[1] = wDims[0];
    for(size_t i = 0; i < SPATIAL_DIM_COUNT; ++i)
    {
        const int64_t numerator = xDims[i + 2] + 2 * pad[i] - dilation[i] * (wDims[i + 2] - 1) - 1;
        if(numerator < 0)
        {
            decline("Convolution kernel with dilation exceeds padded input spatial extent");
        }
        expectedOut[i + 2] = numerator / stride[i] + 1;
    }
    if(convYDims != expectedOut)
    {
        decline("Convolution output tensor dims do not match convolution parameters");
    }

    // 10. z vs bias disambiguation (both ADD orders)
    const bool ext1Full = isFullShapeCandidate(ext1Dims, ext1Strides, convYDims);
    const bool ext2Full = isFullShapeCandidate(ext2Dims, ext2Strides, convYDims);
    const bool ext1Bias = isPerChannelBiasCandidate(ext1, convY);
    const bool ext2Bias = isPerChannelBiasCandidate(ext2, convY);

    int64_t zUid = 0;
    const std::vector<int64_t>* zDimsPtr = nullptr;
    const std::vector<int64_t>* zStridesPtr = nullptr;
    int64_t biasUid = 0;

    if(ext1Full && ext2Bias)
    {
        // Covers both the unambiguous (ext1=z, ext2=bias) case and the [1, K, 1, 1, 1] tie where
        // both externals satisfy full-shape and bias predicates (ADD is commutative for unit
        // scales).
        zUid = ext1Uid;
        zDimsPtr = &ext1Dims;
        zStridesPtr = &ext1Strides;
        biasUid = ext2Uid;
    }
    else if(ext2Full && ext1Bias)
    {
        zUid = ext2Uid;
        zDimsPtr = &ext2Dims;
        zStridesPtr = &ext2Strides;
        biasUid = ext1Uid;
    }
    else
    {
        decline("ADD nodes must provide one full-shape NDHWC residual tensor and one per-channel "
                "bias tensor");
    }

    // 11. Packed canonical NDHWC check on x, w, z, y
    if(yDims != convYDims)
    {
        decline("Output tensor y dims must match convolution output dims");
    }
    if(!isCanonicalPackedNdhwc(xDims, xStrides) || !isCanonicalPackedNdhwc(wDims, wStrides)
       || !isCanonicalPackedNdhwc(*zDimsPtr, *zStridesPtr)
       || !isCanonicalPackedNdhwc(yDims, yStrides))
    {
        decline("Tensors x, w, z, and y must have canonical packed NDHWC strides");
    }

    ConvFwdBiasResAddActivConfig config;
    config.convAttr = &convAttr;
    config.activAttr = &activAttr;
    config.dataType = dataType;
    config.groupCount = static_cast<int>(groupCount64);
    config.xUid = convAttr.x_tensor_uid();
    config.xDims = xDims;
    config.wUid = convAttr.w_tensor_uid();
    config.wDims = wDims;
    config.zUid = zUid;
    config.zDims = *zDimsPtr;
    config.biasUid = biasUid;
    config.outputChannels = convYDims[1];
    config.yUid = activAttr.out_0_tensor_uid();
    config.yDims = yDims;
    return config;
}

bool isSupported(const IGraph& opGraph)
{
    try
    {
        static_cast<void>(resolve(opGraph));
        return true;
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(LOG_PREFIX << e.what());
        return false;
    }
}

bool isArchAndDataTypeSupported(std::string_view deviceArch, DataType dataType)
{
    if(!isSupportedIoDataType(dataType))
    {
        return false;
    }

    const std::string_view baseArch = hipdnn_plugin_sdk::stripArchFeatures(deviceArch);
    if(std::find(XDL_SUPPORTED_ARCHS.begin(), XDL_SUPPORTED_ARCHS.end(), baseArch)
       != XDL_SUPPORTED_ARCHS.end())
    {
        return true;
    }

    if((dataType == DataType::HALF || dataType == DataType::BFLOAT16)
       && std::find(WMMA_SUPPORTED_ARCHS.begin(), WMMA_SUPPORTED_ARCHS.end(), baseArch)
              != WMMA_SUPPORTED_ARCHS.end())
    {
        return true;
    }

    return false;
}

} // namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability
