// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_common_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file ConvAotGraphPredicates.hpp
/// The tensor and attribute checks of the conv AOT engines' graph contracts (gfx942, gfx950
/// and gfx1250), the same for every direction: the single-node prologue keyed on the
/// engine's target, which tensors the kernels can address, packed NHWC or NCHW strides, 2-D
/// symmetric cross-correlation attributes, distinct bindings and groups from the filter.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{

/// A 16-bit floating-point element type: fp16 or bf16.
inline bool isHalfType(hipdnn_flatbuffers_sdk::data_objects::DataType dtype)
{
    return dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF
           || dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
}

/// A tensor the kernels can address, whatever its element type: non-virtual, passed by
/// pointer, not ragged, 16-byte aligned.
inline bool
    isAddressableTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    return tensor != nullptr && !tensor->virtual_()
           && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor)
           && !tensor->ragged_offset_tensor_uid().has_value() && tensor->alignment() >= 16
           && tensor->alignment() % 16 == 0;
}

/// A tensor the kernels address as a 16-bit operand: addressable, fp16 or bf16.
inline bool isDeviceTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    return isAddressableTensor(tensor) && isHalfType(tensor->data_type());
}

/// The memory orders of hipDNN [N, C, H, W] dims a conv AOT engine accepts: its kernels
/// address NHWC, and an NCHW tensor reaches them through an NHWC copy in the workspace
/// (ConvNchwTranspose.hpp).
enum class Layout : int64_t
{
    NHWC = 0,
    NCHW = 1,
};

/// The Layout a matcher's problem token recorded as @p value (static_cast<int64_t> of
/// the enum); anything but NCHW reads as NHWC.
inline Layout layoutOf(int64_t value)
{
    return value == static_cast<int64_t>(Layout::NCHW) ? Layout::NCHW : Layout::NHWC;
}

/// Whether @p tensor's hipDNN [N, C, H, W] dims are stored packed in @p layout (an
/// activation as NHWC/NHWK or NCHW/NKHW, a filter [K, C/G, Y, X] as KYXC or KCYX), its
/// @p elementBytes-byte elements spanning less than 2^62 bytes.
inline bool hasPackedStrides(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor,
                             Layout layout,
                             int64_t elementBytes = 2)
{
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != 4 || tensor->strides()->size() != 4)
    {
        return false;
    }
    const auto* dims = tensor->dims();
    const std::array<int64_t, 4> extents{dims->Get(0), dims->Get(1), dims->Get(2), dims->Get(3)};
    if(std::any_of(extents.begin(), extents.end(), [](int64_t e) { return e <= 0; })
       || !wideProduct({extents[0], extents[1], extents[2], extents[3], elementBytes}))
    {
        return false;
    }
    // The byte-size guard above bounds every multiplication here.
    const std::array<int64_t, 4> expected
        = layout == Layout::NHWC
              ? std::array<int64_t, 4>{extents[1] * extents[2] * extents[3],
                                       1,
                                       extents[1] * extents[3],
                                       extents[1]}
              : std::array<int64_t, 4>{
                    extents[1] * extents[2] * extents[3], extents[2] * extents[3], extents[3], 1};
    for(flatbuffers::uoffset_t axis = 0; axis < 4; ++axis)
    {
        // A unit-extent axis never contributes to an address, whatever its stride.
        if(extents[axis] != 1 && tensor->strides()->Get(axis) != expected[axis])
        {
            return false;
        }
    }
    return true;
}

/// hasPackedStrides(tensor, Layout::NHWC, elementBytes).
inline bool
    hasPackedNhwcStrides(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor,
                         int64_t elementBytes = 2)
{
    return hasPackedStrides(tensor, Layout::NHWC, elementBytes);
}

/// The packed layout @p tensor is stored in, if any. A tensor both layouts describe (one
/// channel, or a 1x1 image) is the same bytes either way and reads as NHWC, which needs no
/// copy.
inline std::optional<Layout>
    packedLayout(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    if(hasPackedStrides(tensor, Layout::NHWC))
    {
        return Layout::NHWC;
    }
    if(hasPackedStrides(tensor, Layout::NCHW))
    {
        return Layout::NCHW;
    }
    return std::nullopt;
}

/// A 2-D convolution attribute (stride, dilation, padding): two values.
inline bool hasSpatialRankTwo(const flatbuffers::Vector<int64_t>* values)
{
    return values != nullptr && values->size() == 2;
}

/// The node every conv AOT pack's graph contract starts from: a valid graph with no shape
/// override, on a device of @p arch (a gcnArchName prefix) at @p waveSize lanes, holding
/// one node of attributes type @p type with FLOAT accumulation. That node's attributes,
/// or nullptr. @p Context is the ingestor's MatchContext.
template <typename Attributes, typename Context>
const Attributes* singleConvNode(const Context& context,
                                 std::string_view arch,
                                 int64_t waveSize,
                                 hipdnn_flatbuffers_sdk::data_objects::NodeAttributes type)
{
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled()
       || !hipdnn_plugin_sdk::archMatches(
           context.deviceProperties.gcnArchName, arch, hipdnn_plugin_sdk::ArchMatchMode::PREFIX)
       || context.deviceProperties.warpSize != waveSize || context.graph.nodeCount() != 1)
    {
        return nullptr;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != type || node.attributes() == nullptr
       || node.computeDataType() != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        return nullptr;
    }
    return &node.template attributesAs<Attributes>();
}

/// The attribute checks every direction's contract shares: cross-correlation, 2-D
/// padding, stride and dilation, and symmetric padding (pre == post on both axes).
template <typename Attributes>
bool isSymmetric2dCrossCorrelation(const Attributes& attributes)
{
    if(attributes.conv_mode() != hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION
       || !hasSpatialRankTwo(attributes.pre_padding())
       || !hasSpatialRankTwo(attributes.post_padding()) || !hasSpatialRankTwo(attributes.stride())
       || !hasSpatialRankTwo(attributes.dilation()))
    {
        return false;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < 2; ++axis)
    {
        if(attributes.pre_padding()->Get(axis) != attributes.post_padding()->Get(axis))
        {
            return false;
        }
    }
    return true;
}

/// The three tensors of a conv node are bound to distinct uids.
inline bool distinctUids(int64_t a, int64_t b, int64_t c)
{
    return a != b && a != c && b != c;
}

/// hipDNN carries no groups attribute: a filter holding C / groups channels encodes it.
/// groups = @p channels / @p filterChannels, or nullopt unless that divides exactly.
inline std::optional<int64_t> groupsFromFilter(int64_t channels, int64_t filterChannels)
{
    if(filterChannels <= 0 || channels % filterChannels != 0)
    {
        return std::nullopt;
    }
    return channels / filterChannels;
}

/// A conv whose filter covers its whole unpadded input (H = Y, W = X, no padding, no
/// dilation, more than one tap) has a 1x1 output, and in NCHW / KCYX storage its operands are
/// the same bytes as a 1x1 conv on C * H * W channels (filter [K, C/G * Y * X, 1, 1], groups
/// unchanged): a view, no copy. The extents that view plans with.
struct FullWindowView
{
    int64_t channels; ///< X's (dX's) channel count, C * H * W
    int64_t channelsPerGroup; ///< the filter's channels per group, C/G * Y * X
};

/// The FullWindowView of a conv over [N, @p c, @p h, @p w] with a filter [K, @p cpg, @p y,
/// @p x], when it applies: @p xLayout and @p wLayout are the layouts of the activation and
/// the filter (both must be NCHW-contiguous, which a 1x1-image or one-channel tensor is
/// under either name), no padding, dilation 1, h == y, w == x, y * x > 1. A grouped conv
/// (@p cpg != @p c) is viewed only when @p groupedOk.
inline std::optional<FullWindowView> fullWindowView(int64_t c,
                                                    int64_t h,
                                                    int64_t w,
                                                    int64_t cpg,
                                                    int64_t y,
                                                    int64_t x,
                                                    int64_t padH,
                                                    int64_t padW,
                                                    int64_t dilationH,
                                                    int64_t dilationW,
                                                    bool activationNchw,
                                                    bool filterNchw,
                                                    bool groupedOk)
{
    if(!groupedOk && cpg != c)
    {
        return std::nullopt;
    }
    if(h != y || w != x || y * x <= 1 || padH != 0 || padW != 0 || dilationH != 1 || dilationW != 1
       || !activationNchw || !filterNchw)
    {
        return std::nullopt;
    }
    return FullWindowView{c * h * w, cpg * y * x};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
