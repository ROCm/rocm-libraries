// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>

#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file ConvAotGraphPredicates.hpp
/// The tensor and attribute checks of the conv AOT engines' graph contracts, the
/// same for every direction: which tensors the kernels can address, packed NHWC or NCHW
/// strides, 2-D attributes.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{

/// A tensor the kernels address: non-virtual, passed by pointer, not ragged, 16-byte
/// aligned, fp16 or bf16.
inline bool isDeviceTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    return tensor != nullptr && !tensor->virtual_()
           && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor)
           && !tensor->ragged_offset_tensor_uid().has_value() && tensor->alignment() >= 16
           && tensor->alignment() % 16 == 0
           && (tensor->data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF
               || tensor->data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16);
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
/// 16-bit elements spanning less than 2^62 bytes.
inline bool hasPackedStrides(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor,
                             Layout layout)
{
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != 4 || tensor->strides()->size() != 4)
    {
        return false;
    }
    const auto* dims = tensor->dims();
    const std::array<int64_t, 4> extents{dims->Get(0), dims->Get(1), dims->Get(2), dims->Get(3)};
    if(std::any_of(extents.begin(), extents.end(), [](int64_t e) { return e <= 0; })
       || !wideProduct({extents[0], extents[1], extents[2], extents[3], 2}))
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

/// hipDNN [N, C, H, W] dims stored packed NHWC (an activation as NHWC or NHWK, a filter
/// [K, C/G, Y, X] as KYXC), whose 16-bit elements span less than 2^62 bytes.
inline bool
    hasPackedNhwcStrides(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    return hasPackedStrides(tensor, Layout::NHWC);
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


/// A conv whose filter covers its whole unpadded input (H = Y, W = X, no padding, no
/// dilation, more than one tap) has a 1x1 output, and in NCHW / KCYX storage its operands are
/// the same bytes as a 1x1 conv on C * H * W channels (filter [K, C/G * Y * X, 1, 1], groups
/// unchanged): a view, no copy. The extents that view plans with.
struct FullWindowView
{
    int64_t channels;         ///< X's (dX's) channel count, C * H * W
    int64_t channelsPerGroup; ///< the filter's channels per group, C/G * Y * X
};

/// The FullWindowView of a conv over [N, @p c, @p h, @p w] with a filter [K, @p cpg, @p y,
/// @p x], when it applies: @p xLayout and @p wLayout are the layouts of the activation and
/// the filter (both must be NCHW-contiguous, which a 1x1-image or one-channel tensor is
/// under either name), no padding, dilation 1, h == y, w == x, y * x > 1. A grouped conv
/// (@p cpg != @p c) is viewed only when @p groupedOk.
inline std::optional<FullWindowView> fullWindowView(
    int64_t c, int64_t h, int64_t w, int64_t cpg, int64_t y, int64_t x, int64_t padH, int64_t padW,
    int64_t dilationH, int64_t dilationW, bool activationNchw, bool filterNchw, bool groupedOk)
{
    if(!groupedOk && cpg != c)
    {
        return std::nullopt;
    }
    if(h != y || w != x || y * x <= 1 || padH != 0 || padW != 0 || dilationH != 1
       || dilationW != 1 || !activationNchw || !filterNchw)
    {
        return std::nullopt;
    }
    return FullWindowView{c * h * w, cpg * y * x};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
