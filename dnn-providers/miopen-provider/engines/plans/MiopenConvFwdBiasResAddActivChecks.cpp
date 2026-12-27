// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "MiopenUtils.hpp"
#include "engines/plans/MiopenConvApplicabilityChecks.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivChecks.hpp"
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>

namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability
{

using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;
using hipdnn_flatbuffers_sdk::data_objects::TensorValue;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;

namespace
{

constexpr auto LOG_PREFIX = "ConvFwdBiasResAddActiv plan builder: ";
constexpr uint32_t MIN_NODE_COUNT = 4U;
constexpr uint32_t MAX_NODE_COUNT = 5U;
constexpr size_t NHWC_RANK = 4U;
constexpr size_t NDHWC_RANK = 5U;
constexpr size_t MAX_SPATIAL_DIM_COUNT = 3U;
constexpr int64_t TWO_GIB = int64_t{1} << 31;
constexpr int64_t MAX_INT32 = std::numeric_limits<int32_t>::max();

// Runtime gfx90a gating is owned solely by REJECT_IF_WORKAROUND_ISSUE_5409 in
// MiopenConvFwdBiasResAddActivPlanBuilder::isApplicable. These static tables assume MIOpen is
// built with CK plugins enabled (follow-up: delegate to a non-executing MIOpen query API once
// available).
constexpr std::array<std::string_view, 4> XDL_SUPPORTED_ARCHS = {
    "gfx908",
    "gfx90a",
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

constexpr int GFX12_MAX_GROUP_COUNT = 65535;
// CK DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3 launches gdy = arg.num_group_ / 1
// (device_grouped_conv_fwd_multiple_abd_wmma_cshuffle_v3.hpp:1083) on 16-bit blockIdx.y
// (gridwise_gemm_wmma_cshuffle_v3.hpp:998) on gfx12 / gfx12.5.
constexpr std::array<std::string_view, 5> GFX12_16BIT_GRID_Y_ARCHS = {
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
    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&attr))
    {
        decline(std::string(role) + " tensor must not be pass-by-value");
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

bool consumesExactlyOnce(const PointwiseAttributes& attr, int64_t targetUid)
{
    if(!attr.in_1_tensor_uid().has_value() || attr.in_2_tensor_uid().has_value())
    {
        return false;
    }
    const bool in0Matches = (attr.in_0_tensor_uid() == targetUid);
    const bool in1Matches = (*attr.in_1_tensor_uid() == targetUid);
    return in0Matches != in1Matches;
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

float extractCompileTimeConstantAlpha2(const TensorAttributes& attr, size_t maxRank)
{
    if(attr.virtual_())
    {
        decline("alpha2 scalar must not be virtual");
    }
    if(attr.ragged_offset_tensor_uid().has_value())
    {
        decline("alpha2 scalar must not be ragged");
    }
    if(attr.is_runtime_pass_by_value())
    {
        decline("alpha2 scalar must be a compile-time constant, not runtime pass-by-value");
    }
    if(attr.value_type() == TensorValue::NONE)
    {
        decline("alpha2 scalar must have an embedded compile-time constant value");
    }

    if(attr.dims() != nullptr && !attr.dims()->empty())
    {
        if(attr.dims()->size() > maxRank)
        {
            decline("alpha2 scalar rank must not exceed convolution rank");
        }
        for(const int64_t dim : *attr.dims())
        {
            if(dim != 1)
            {
                decline("alpha2 scalar dims must all equal 1");
            }
        }
        if(attr.strides() == nullptr || attr.strides()->size() != attr.dims()->size())
        {
            decline("alpha2 scalar strides must match dims length when dims are present");
        }
    }
    else if(attr.strides() != nullptr && !attr.strides()->empty())
    {
        decline("alpha2 scalar strides must be empty or null when dims are empty");
    }

    const DataType alpha2Type = attr.data_type();
    if(alpha2Type != DataType::FLOAT && alpha2Type != DataType::HALF
       && alpha2Type != DataType::BFLOAT16 && alpha2Type != DataType::DOUBLE)
    {
        decline("alpha2 scalar must have FLOAT, HALF, BFLOAT16, or DOUBLE data type");
    }

    double raw = 0.0;
    try
    {
        raw = hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(&attr, "alpha2");
    }
    catch(const std::runtime_error& e)
    {
        decline(e.what());
    }

    if(!std::isfinite(raw)
       || std::fabs(raw) > static_cast<double>(std::numeric_limits<float>::max()))
    {
        decline("alpha2 scalar must be finite and within float range");
    }

    auto value = static_cast<float>(raw);
    if(alpha2Type == DataType::HALF)
    {
        value = static_cast<float>(static_cast<hipdnn_data_sdk::types::half>(value));
    }
    else if(alpha2Type == DataType::BFLOAT16)
    {
        value = static_cast<float>(static_cast<hipdnn_data_sdk::types::bfloat16>(value));
    }

    if(!std::isfinite(value))
    {
        decline("alpha2 scalar must be finite");
    }
    return value;
}

bool isCanonicalPackedChannelsLast(const std::vector<int64_t>& dims,
                                   const std::vector<int64_t>& strides,
                                   size_t expectedRank)
{
    if(dims.size() != expectedRank || strides.size() != expectedRank)
    {
        return false;
    }
    const auto expectedStrides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::strideOrderNhwc(expectedRank));
    return strides == expectedStrides;
}

bool isFullShapeCandidate(const std::vector<int64_t>& dims,
                          const std::vector<int64_t>& strides,
                          const std::vector<int64_t>& convYDims)
{
    return dims == convYDims && isCanonicalPackedChannelsLast(dims, strides, convYDims.size());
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
    // 1. Node count (4-node unscaled or 5-node scaled residual)
    const auto nodeCountRaw = opGraph.nodeCount();
    if(nodeCountRaw != MIN_NODE_COUNT && nodeCountRaw != MAX_NODE_COUNT)
    {
        decline("Expected 4 or 5 nodes, found " + std::to_string(nodeCountRaw));
    }
    const auto nodeCount = static_cast<uint32_t>(nodeCountRaw);

    // 2. Role-based node scan (independent of topological ordering)
    std::optional<uint32_t> convIdx;
    std::optional<uint32_t> activIdx;
    std::optional<uint32_t> mulIdx;
    std::vector<uint32_t> addIndices;

    for(uint32_t i = 0; i < nodeCount; ++i)
    {
        const auto& nodeWrapper = opGraph.getNodeWrapper(i);
        const auto attrType = nodeWrapper.attributesType();
        if(attrType == NodeAttributes::ConvolutionFwdAttributes)
        {
            if(convIdx.has_value())
            {
                decline("Expected exactly one ConvolutionFwdAttributes node");
            }
            if(opGraph.getNode(i).compute_data_type() != DataType::FLOAT)
            {
                decline("Convolution forward node compute data type must be FLOAT");
            }
            convIdx = i;
            continue;
        }

        if(attrType != NodeAttributes::PointwiseAttributes)
        {
            decline("Unsupported node attribute type: "
                    + std::string(hipdnn_flatbuffers_sdk::data_objects::toString(attrType)));
        }

        const auto& pwAttr = nodeWrapper.attributesAs<PointwiseAttributes>();
        switch(pwAttr.operation())
        {
        case PointwiseMode::RELU_FWD:
            if(activIdx.has_value())
            {
                decline("Expected exactly one RELU_FWD node");
            }
            if(opGraph.getNode(i).compute_data_type() != DataType::FLOAT)
            {
                decline("Activation node compute data type must be FLOAT");
            }
            if(pwAttr.in_1_tensor_uid().has_value() || pwAttr.in_2_tensor_uid().has_value())
            {
                decline("Activation node must be unary");
            }
            if(pwAttr.elu_alpha().has_value() || pwAttr.softplus_beta().has_value()
               || pwAttr.swish_beta().has_value() || pwAttr.relu_upper_clip().has_value()
               || miopen_utils::hasLeakyReluSlope(pwAttr)
               || (pwAttr.relu_lower_clip().has_value() && *pwAttr.relu_lower_clip() != 0.0f))
            {
                decline("Only plain ReLU (no clip or leaky slope) is supported");
            }
            activIdx = i;
            break;
        case PointwiseMode::ADD:
            if(!pwAttr.in_1_tensor_uid().has_value() || pwAttr.in_2_tensor_uid().has_value())
            {
                decline("ADD node must be binary");
            }
            addIndices.push_back(i);
            break;
        case PointwiseMode::MUL:
            if(nodeCount != MAX_NODE_COUNT)
            {
                decline("MUL node is only valid in 5-node scaled residual graphs");
            }
            if(mulIdx.has_value())
            {
                decline("Expected at most one MUL node");
            }
            if(!pwAttr.in_1_tensor_uid().has_value() || pwAttr.in_2_tensor_uid().has_value())
            {
                decline("MUL node must be binary");
            }
            mulIdx = i;
            break;
        default:
            decline(
                "Unsupported pointwise operation: "
                + std::string(hipdnn_flatbuffers_sdk::data_objects::toString(pwAttr.operation())));
        }
    }

    if(!convIdx.has_value() || !activIdx.has_value() || addIndices.size() != 2U
       || mulIdx.has_value() != (nodeCount == MAX_NODE_COUNT))
    {
        decline("Graph must contain ConvFwd, two ADDs, plain ReLU_FWD, and optional MUL");
    }

    const auto& convAttr
        = opGraph.getNodeWrapper(*convIdx).attributesAs<ConvolutionFwdAttributes>();
    const auto& activAttr = opGraph.getNodeWrapper(*activIdx).attributesAs<PointwiseAttributes>();

    // 3. Dataflow trunk wiring: convY -> add1 -> t1 -> add2 -> t2 -> activ -> y
    const int64_t convYUid = convAttr.y_tensor_uid();
    const auto& addCand0
        = opGraph.getNodeWrapper(addIndices[0]).attributesAs<PointwiseAttributes>();
    const auto& addCand1
        = opGraph.getNodeWrapper(addIndices[1]).attributesAs<PointwiseAttributes>();
    const bool add0ConsumesConv = consumesExactlyOnce(addCand0, convYUid);
    const bool add1ConsumesConv = consumesExactlyOnce(addCand1, convYUid);
    if(add0ConsumesConv == add1ConsumesConv)
    {
        decline("Exactly one ADD node must consume the convolution output in one operand");
    }

    const uint32_t add1Idx = add0ConsumesConv ? addIndices[0] : addIndices[1];
    const uint32_t add2Idx = add0ConsumesConv ? addIndices[1] : addIndices[0];
    const auto& add1Attr = opGraph.getNodeWrapper(add1Idx).attributesAs<PointwiseAttributes>();
    const auto& add2Attr = opGraph.getNodeWrapper(add2Idx).attributesAs<PointwiseAttributes>();

    const int64_t ext1Uid = extractExternalAddOperand(add1Attr, convYUid, "add1");
    const int64_t t1Uid = add1Attr.out_0_tensor_uid();
    const int64_t ext2Uid = extractExternalAddOperand(add2Attr, t1Uid, "add2");
    const int64_t t2Uid = add2Attr.out_0_tensor_uid();
    if(activAttr.in_0_tensor_uid() != t2Uid)
    {
        decline("Activation node must consume the second ADD node's output");
    }
    if(convYUid == t1Uid || convYUid == t2Uid || t1Uid == t2Uid)
    {
        decline("Virtual intermediate tensor UIDs must be distinct");
    }
    std::optional<int64_t> scaledZUidOpt;
    if(mulIdx.has_value())
    {
        scaledZUidOpt = opGraph.getNodeWrapper(*mulIdx)
                            .attributesAs<PointwiseAttributes>()
                            .out_0_tensor_uid();
        if(*scaledZUidOpt == convYUid || *scaledZUidOpt == t1Uid || *scaledZUidOpt == t2Uid)
        {
            decline("Virtual intermediate tensor UIDs must be distinct");
        }
        if((ext1Uid == *scaledZUidOpt) == (ext2Uid == *scaledZUidOpt))
        {
            decline("MUL output must feed exactly one ADD node");
        }
    }

    // 4. Tensor lookup, virtuality, non-PBV, raggedness, non-null dims/strides
    const auto& tensorMap = opGraph.getTensorMap();
    const auto& x = lookupTensor(tensorMap, convAttr.x_tensor_uid(), "x");
    const auto& w = lookupTensor(tensorMap, convAttr.w_tensor_uid(), "w");
    const auto& convY = lookupTensor(tensorMap, convYUid, "convY");
    const auto& ext1 = lookupTensor(tensorMap, ext1Uid, "add1 external");
    const auto& t1 = lookupTensor(tensorMap, t1Uid, "add1 output");
    const auto& ext2 = lookupTensor(tensorMap, ext2Uid, "add2 external");
    const auto& t2 = lookupTensor(tensorMap, t2Uid, "add2 output");
    const auto& y = lookupTensor(tensorMap, activAttr.out_0_tensor_uid(), "y");

    validateTensorCommon(x, false, "x");
    validateTensorCommon(w, false, "w");
    validateTensorCommon(convY, true, "convY");
    validateTensorCommon(
        ext1, scaledZUidOpt.has_value() && ext1Uid == *scaledZUidOpt, "add1 external");
    validateTensorCommon(t1, true, "add1 output");
    validateTensorCommon(
        ext2, scaledZUidOpt.has_value() && ext2Uid == *scaledZUidOpt, "add2 external");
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
    const auto t1Dims = toVector(t1.dims());
    const auto t2Dims = toVector(t2.dims());
    const auto ext2Dims = toVector(ext2.dims());
    const auto ext2Strides = toVector(ext2.strides());
    const auto yDims = toVector(y.dims());
    const auto yStrides = toVector(y.strides());

    // 6. Rank (2D NHWC or 3D NDHWC)
    const size_t rank = xDims.size();
    if((rank != NHWC_RANK && rank != NDHWC_RANK) || wDims.size() != rank || convYDims.size() != rank
       || yDims.size() != rank)
    {
        decline("Only 2D (NHWC) and 3D (NDHWC) residual-add convolution fusion is supported");
    }
    const size_t spatialDimCount = rank - 2U;

    // 7. Data types & compute types
    const DataType dataType = x.data_type();
    if(!isSupportedIoDataType(dataType))
    {
        decline("Unsupported IO data type: "
                + std::string(hipdnn_flatbuffers_sdk::data_objects::toString(dataType)));
    }
    if(w.data_type() != dataType || y.data_type() != dataType)
    {
        decline("All external tensors (x, w, z, bias, y) must share the same data type");
    }
    if(!isFloatOrIoDataType(convY.data_type(), dataType)
       || !isFloatOrIoDataType(t1.data_type(), dataType)
       || !isFloatOrIoDataType(t2.data_type(), dataType)
       || !isFloatOrIoDataType(ext1.data_type(), dataType)
       || !isFloatOrIoDataType(ext2.data_type(), dataType))
    {
        decline("Intermediate and ADD operand tensors must use FLOAT or the IO data type");
    }
    if(!isFloatOrIoDataType(opGraph.getNode(add1Idx).compute_data_type(), dataType)
       || !isFloatOrIoDataType(opGraph.getNode(add2Idx).compute_data_type(), dataType))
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
    if(convAttr.pre_padding()->size() != spatialDimCount
       || convAttr.post_padding()->size() != spatialDimCount
       || convAttr.stride()->size() != spatialDimCount
       || convAttr.dilation()->size() != spatialDimCount)
    {
        decline("Convolution padding, stride, and dilation must match spatial dimension count");
    }

    std::array<int64_t, MAX_SPATIAL_DIM_COUNT> pad{};
    std::array<int64_t, MAX_SPATIAL_DIM_COUNT> stride{};
    std::array<int64_t, MAX_SPATIAL_DIM_COUNT> dilation{};
    for(size_t i = 0; i < spatialDimCount; ++i)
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

    std::vector<int64_t> expectedOut(rank, 0);
    expectedOut[0] = xDims[0];
    expectedOut[1] = wDims[0];
    for(size_t i = 0; i < spatialDimCount; ++i)
    {
        // xDims[i+2] and pad[i] are <= MAX_INT32, so xDims[i+2] + 2*pad[i] <= 3*MAX_INT32 (no int64 overflow).
        const int64_t paddedInputExtent = xDims[i + 2] + 2 * pad[i];
        if(paddedInputExtent > MAX_INT32)
        {
            decline("Padded input spatial extent exceeds INT32_MAX");
        }
        // Both factors <= MAX_INT32, so product < 2^62 (no int64 overflow).
        const int64_t dilatedKernelSpan = dilation[i] * (wDims[i + 2] - 1);
        if(dilatedKernelSpan > MAX_INT32 - 1)
        {
            decline("Dilated convolution kernel extent exceeds INT32_MAX");
        }
        const int64_t numerator = paddedInputExtent - dilatedKernelSpan - 1;
        if(numerator < 0)
        {
            decline("Convolution kernel with dilation exceeds padded input spatial extent");
        }
        const int64_t outDim = numerator / stride[i] + 1;
        if(outDim > MAX_INT32)
        {
            decline("Convolution output spatial extent exceeds INT32_MAX");
        }
        // Guard MIOpen ProblemInterpreter::GetAdjustedInputRightPad{D,H,W} int32_t calculation:
        // 1 + (w - 1) * dilation + (out - 1) * stride <= MAX_INT32 without adding two ~2^62 terms.
        const int64_t outSpan = (outDim - 1) * stride[i];
        if(outSpan > MAX_INT32 - 1 - dilatedKernelSpan)
        {
            decline("Effective padded spatial extent exceeds INT32_MAX");
        }
        expectedOut[i + 2] = outDim;
    }
    if(convYDims != expectedOut)
    {
        decline("Convolution output tensor dims do not match convolution parameters");
    }
    if(t1Dims != convYDims || t2Dims != convYDims)
    {
        decline("Virtual ADD intermediate tensor dims (t1, t2) must match convolution output dims");
    }

    // 10. z, bias, and optional alpha2 operand resolution
    int64_t zUid = 0;
    std::vector<int64_t> zDims;
    std::vector<int64_t> zStrides;
    int64_t biasUid = 0;
    std::optional<int64_t> alpha2Uid;
    float alpha2 = 1.0f;

    if(!mulIdx.has_value())
    {
        if(ext1.data_type() != dataType || ext2.data_type() != dataType)
        {
            decline("All external tensors (x, w, z, bias, y) must share the same data type");
        }
        validateCkTensorSizeLimit(ext1Dims, dataType, "add1 external");
        validateCkTensorSizeLimit(ext2Dims, dataType, "add2 external");

        const bool ext1Full = isFullShapeCandidate(ext1Dims, ext1Strides, convYDims);
        const bool ext2Full = isFullShapeCandidate(ext2Dims, ext2Strides, convYDims);
        const bool ext1Bias = isPerChannelBiasCandidate(ext1, convY);
        const bool ext2Bias = isPerChannelBiasCandidate(ext2, convY);

        if(ext1Full && ext2Bias)
        {
            // Covers both the unambiguous (ext1=z, ext2=bias) case and the [1, K, 1, 1, 1] tie
            // where both externals satisfy full-shape and bias predicates (ADD is commutative for
            // unit scales).
            zUid = ext1Uid;
            zDims = ext1Dims;
            zStrides = ext1Strides;
            biasUid = ext2Uid;
        }
        else if(ext2Full && ext1Bias)
        {
            zUid = ext2Uid;
            zDims = ext2Dims;
            zStrides = ext2Strides;
            biasUid = ext1Uid;
        }
        else
        {
            decline("ADD nodes must provide one full-shape NDHWC residual tensor and one "
                    "per-channel bias tensor");
        }
    }
    else
    {
        const auto& mulNode = opGraph.getNode(*mulIdx);
        const auto& mulAttr = opGraph.getNodeWrapper(*mulIdx).attributesAs<PointwiseAttributes>();
        if(!isFloatOrIoDataType(mulNode.compute_data_type(), dataType))
        {
            decline("MUL node compute data type must be FLOAT or the IO data type");
        }

        const int64_t scaledZUid = *scaledZUidOpt;
        const bool ext1IsScaledZ = (ext1Uid == scaledZUid);
        const auto& scaledZDims = ext1IsScaledZ ? ext1Dims : ext2Dims;
        if(scaledZDims != convYDims)
        {
            decline("MUL output tensor dims must match convolution output dims");
        }

        const TensorAttributes& biasAttr = ext1IsScaledZ ? ext2 : ext1;
        const auto& biasDims = ext1IsScaledZ ? ext2Dims : ext1Dims;
        biasUid = ext1IsScaledZ ? ext2Uid : ext1Uid;
        if(biasAttr.data_type() != dataType)
        {
            decline("All external tensors (x, w, z, bias, y) must share the same data type");
        }
        validateCkTensorSizeLimit(biasDims, dataType, "bias");
        conv_applicability::checkBiasIsPerChannel(biasAttr, convY);

        const int64_t mulIn0Uid = mulAttr.in_0_tensor_uid();
        const int64_t mulIn1Uid = *mulAttr.in_1_tensor_uid();
        const auto& mulIn0 = lookupTensor(tensorMap, mulIn0Uid, "mul in0");
        const auto& mulIn1 = lookupTensor(tensorMap, mulIn1Uid, "mul in1");
        const bool in0IsPbv = hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&mulIn0);
        const bool in1IsPbv = hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&mulIn1);
        if(in0IsPbv == in1IsPbv)
        {
            decline("MUL node must take one device residual tensor and one pass-by-value scalar");
        }

        const TensorAttributes& alpha2Attr = in0IsPbv ? mulIn0 : mulIn1;
        const TensorAttributes& zAttr = in0IsPbv ? mulIn1 : mulIn0;
        alpha2Uid = in0IsPbv ? mulIn0Uid : mulIn1Uid;
        zUid = in0IsPbv ? mulIn1Uid : mulIn0Uid;

        alpha2 = extractCompileTimeConstantAlpha2(alpha2Attr, rank);

        validateTensorCommon(zAttr, false, "z");
        if(zAttr.data_type() != dataType)
        {
            decline("All external tensors (x, w, z, bias, y) must share the same data type");
        }
        zDims = toVector(zAttr.dims());
        zStrides = toVector(zAttr.strides());
        validateDimsAndStridesRange(zDims, zStrides, "z");
        validateCkTensorSizeLimit(zDims, dataType, "z");
        if(!isFullShapeCandidate(zDims, zStrides, convYDims))
        {
            decline("Residual tensor z must match convolution output dims with canonical packed "
                    "NHWC/NDHWC strides");
        }
    }

    // Reject any stray pass-by-value tensor in the graph other than alpha2
    for(const auto& [uid, tensorPtr] : tensorMap)
    {
        if(uid != alpha2Uid && hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensorPtr))
        {
            decline("Pass-by-value tensors are not supported except for the alpha2 scalar");
        }
    }

    const int64_t xUid = convAttr.x_tensor_uid();
    const int64_t wUid = convAttr.w_tensor_uid();
    const int64_t yUid = activAttr.out_0_tensor_uid();
    if(yUid == xUid || yUid == wUid || yUid == zUid || yUid == biasUid)
    {
        decline("does not support in-place execution; output tensor y UID must differ from "
                "x, w, z, and bias");
    }

    // 11. Packed canonical NHWC/NDHWC check on x, w, z, y
    if(yDims != convYDims)
    {
        decline("Output tensor y dims must match convolution output dims");
    }
    if(!isCanonicalPackedChannelsLast(xDims, xStrides, rank)
       || !isCanonicalPackedChannelsLast(wDims, wStrides, rank)
       || !isCanonicalPackedChannelsLast(zDims, zStrides, rank)
       || !isCanonicalPackedChannelsLast(yDims, yStrides, rank))
    {
        decline("Tensors x, w, z, and y must have canonical packed NHWC/NDHWC strides");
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
    config.zDims = zDims;
    config.biasUid = biasUid;
    config.outputChannels = convYDims[1];
    config.yUid = activAttr.out_0_tensor_uid();
    config.yDims = yDims;
    config.alpha2 = alpha2;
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

bool isGroupCountSupportedOnArch(std::string_view deviceArch, int groupCount)
{
    if(groupCount < 1)
    {
        return false;
    }

    const std::string_view baseArch = hipdnn_plugin_sdk::stripArchFeatures(deviceArch);
    return groupCount <= GFX12_MAX_GROUP_COUNT
           || std::find(GFX12_16BIT_GRID_Y_ARCHS.begin(), GFX12_16BIT_GRID_Y_ARCHS.end(), baseArch)
                  == GFX12_16BIT_GRID_Y_ARCHS.end();
}

} // namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability
