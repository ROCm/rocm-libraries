// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_common_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"

/// @file ConvAot3d.hpp
/// The 3-D (rank-5) graph contract of the conv AOT engines, the same for every direction:
/// one conv node on [N, C, D, H, W] activations and a [K, C/G, Z, Y, X] filter, each packed
/// NDHWC or NCDHW, reduced to a Problem3d. An engine's graph matcher binds it as one token
/// (PROBLEM3D_TOKEN) when a 3-D pack serves it (trueConv3dServed); the matchers of that pack
/// read it back with match3dFromBound.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{
struct Match3d;
}

namespace hip_kernel_provider::kernel_ingestor_engine::conv_dw3d
{
/// The native-NCDHW depthwise 3x3x3 pack (ConvDw3dNative.cpp).
bool serves(const conv_aot::Match3d& match);
}

namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{

/// The direction of a conv node.
enum class Direction : int64_t
{
    FWD = 0,
    DGRAD = 1,
    WGRAD = 2,
};

/// The extents of a 3-D convolution, in the forward problem's terms for every direction:
/// X (or dX) [n, c, di, hi, wi], W (or dW) [k, c / groups, z, y, x], Y (or dY)
/// [n, k, dout, ho, wo]. Padding is symmetric on each axis.
struct Problem3d
{
    int64_t n;
    int64_t c;
    int64_t k;
    int64_t di;
    int64_t hi;
    int64_t wi;
    int64_t z;
    int64_t y;
    int64_t x;
    int64_t strideD;
    int64_t strideH;
    int64_t strideW;
    int64_t padD;
    int64_t padH;
    int64_t padW;
    int64_t dilationD;
    int64_t dilationH;
    int64_t dilationW;
    int64_t groups;
    int64_t dout;
    int64_t ho;
    int64_t wo;
};

/// The 3-D graphs a 2-D problem computes (foldTo2d) that a conv AOT engine plans as that
/// problem, for its 2-D kernels.
enum class Folds
{
    NONE,
    /// Those no 3-D pack covers.
    UNCOVERED,
    ALL,
};

/// How a conv AOT engine takes 3-D graphs.
struct Conv3dSupport
{
    /// Whether it binds them for the 3-D packs.
    bool packs = false;
    Folds folds = Folds::NONE;
};

/// The compute units the 3-D packs plan launches for: an MI300X's on gfx942, else an MI355X's.
constexpr int64_t planComputeUnits(std::string_view arch)
{
    return arch == GFX942.arch ? 304 : 256;
}

/// A matched 3-D conv node: its problem and, by forward role (X or dX, W or dW, Y or dY),
/// the tensors' uids and packed layouts (NHWC: channels last, NDHWC / KZYXC; NCHW: channels
/// first, NCDHW / KCZYX).
struct Match3d
{
    Direction direction;
    hipdnn_flatbuffers_sdk::data_objects::DataType dtype;
    std::array<int64_t, 3> uids;
    std::array<Layout, 3> layouts;
    Problem3d problem;
    /// planComputeUnits() of the engine's architecture.
    int64_t computeUnits = planComputeUnits({});
    /// Whether only the 3-D packs can serve the graph on this engine: it does not plan the
    /// 2-D problem, if any, of the graph (Conv3dSupport::folds).
    bool packsOnly = false;
};

/// Whether @p tensor's rank-5 dims are stored packed in @p layout, its 16-bit elements
/// spanning less than 2^62 bytes: hasPackedStrides for [N, C, D, H, W].
inline bool hasPackedStrides3d(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor,
                               Layout layout)
{
    constexpr flatbuffers::uoffset_t RANK = 5;
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != RANK || tensor->strides()->size() != RANK)
    {
        return false;
    }
    std::array<int64_t, RANK> extents{};
    for(flatbuffers::uoffset_t axis = 0; axis < RANK; ++axis)
    {
        extents[axis] = tensor->dims()->Get(axis);
        if(extents[axis] <= 0)
        {
            return false;
        }
    }
    if(!wideProduct({extents[0], extents[1], extents[2], extents[3], extents[4], 2}))
    {
        return false;
    }
    // Innermost to outermost axis.
    const std::array<flatbuffers::uoffset_t, RANK> order
        = layout == Layout::NHWC ? std::array<flatbuffers::uoffset_t, RANK>{1, 4, 3, 2, 0}
                                 : std::array<flatbuffers::uoffset_t, RANK>{4, 3, 2, 1, 0};
    int64_t expected = 1;
    for(const auto axis : order)
    {
        // A unit-extent axis never contributes to an address, whatever its stride.
        if(extents[axis] != 1 && tensor->strides()->Get(axis) != expected)
        {
            return false;
        }
        expected *= extents[axis];
    }
    return true;
}

/// The packed layout of a rank-5 @p tensor, if any; one both layouts describe reads as NHWC
/// (packedLayout).
inline std::optional<Layout>
    packedLayout3d(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    if(hasPackedStrides3d(tensor, Layout::NHWC))
    {
        return Layout::NHWC;
    }
    if(hasPackedStrides3d(tensor, Layout::NCHW))
    {
        return Layout::NCHW;
    }
    return std::nullopt;
}

/// The direction of a conv node's attributes and its tensors' uids by forward role.
struct NodeRoles
{
    Direction direction;
    std::array<int64_t, 3> uids;
};
inline NodeRoles
    rolesOf(const hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes& attributes)
{
    return {Direction::FWD,
            {attributes.x_tensor_uid(), attributes.w_tensor_uid(), attributes.y_tensor_uid()}};
}
inline NodeRoles
    rolesOf(const hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributes& attributes)
{
    return {Direction::DGRAD,
            {attributes.dx_tensor_uid(), attributes.w_tensor_uid(), attributes.dy_tensor_uid()}};
}
inline NodeRoles
    rolesOf(const hipdnn_flatbuffers_sdk::data_objects::ConvolutionWrwAttributes& attributes)
{
    return {Direction::WGRAD,
            {attributes.x_tensor_uid(), attributes.dw_tensor_uid(), attributes.dy_tensor_uid()}};
}

/// The 3-D conv @p context's graph holds: one node of @p Type on @p arch (a gcnArchName
/// prefix) at @p waveSize with FLOAT accumulation, cross-correlation, three values of
/// stride, dilation and symmetric padding, three distinct packed rank-5 device tensors of
/// one 16-bit dtype, groups = C / W.dims[1] dividing C and K, and Y's dims equal to the
/// convolution's output. nullopt for anything else, a 2-D graph included.
template <typename Attributes, auto Type>
std::optional<Match3d> matchConv3d(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                   std::string_view arch,
                                   int64_t waveSize)
{
    const auto* attributes = singleConvNode<Attributes>(context, arch, waveSize, Type);
    if(attributes == nullptr
       || attributes->conv_mode()
              != hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        return std::nullopt;
    }
    for(const auto* values : {attributes->pre_padding(),
                              attributes->post_padding(),
                              attributes->stride(),
                              attributes->dilation()})
    {
        if(values == nullptr || values->size() != 3)
        {
            return std::nullopt;
        }
    }
    const auto roles = rolesOf(*attributes);
    const auto tensors = deviceTensorTriple(context, roles.uids);
    if(!tensors)
    {
        return std::nullopt;
    }
    std::array<Layout, 3> layouts{};
    for(size_t i = 0; i < layouts.size(); ++i)
    {
        const auto layout = packedLayout3d((*tensors)[i]);
        if(!layout)
        {
            return std::nullopt;
        }
        layouts[i] = *layout;
    }
    const auto* x = (*tensors)[0]->dims();
    const auto* w = (*tensors)[1]->dims();
    const auto* y = (*tensors)[2]->dims();
    std::array<int64_t, 3> out{};
    for(flatbuffers::uoffset_t axis = 0; axis < 3; ++axis)
    {
        const auto pad = attributes->pre_padding()->Get(axis);
        const auto stride = attributes->stride()->Get(axis);
        const auto dilation = attributes->dilation()->Get(axis);
        // Bounded, so the sums below cannot overflow.
        constexpr int64_t LIMIT = int64_t{1} << 30;
        const auto extent = x->Get(axis + 2);
        const auto taps = w->Get(axis + 2);
        if(pad != attributes->post_padding()->Get(axis) || pad < 0 || pad > LIMIT || stride < 1
           || stride > LIMIT || dilation < 1 || dilation > LIMIT || extent > LIMIT || taps > LIMIT)
        {
            return std::nullopt;
        }
        const auto span = extent + 2 * pad - dilation * (taps - 1) - 1;
        if(span < 0)
        {
            return std::nullopt;
        }
        out[axis] = span / stride + 1;
    }
    const auto groups = groupsFromFilter(x->Get(1), w->Get(1));
    if(!groups || w->Get(0) % *groups != 0 || x->Get(0) != y->Get(0) || w->Get(0) != y->Get(1)
       || y->Get(2) != out[0] || y->Get(3) != out[1] || y->Get(4) != out[2])
    {
        return std::nullopt;
    }
    const auto* s = attributes->stride();
    const auto* p = attributes->pre_padding();
    const auto* d = attributes->dilation();
    return Match3d{roles.direction,
                   (*tensors)[0]->data_type(),
                   roles.uids,
                   layouts,
                   Problem3d{x->Get(0), x->Get(1), w->Get(0), x->Get(2), x->Get(3), x->Get(4),
                             w->Get(2), w->Get(3), w->Get(4), s->Get(0), s->Get(1), s->Get(2),
                             p->Get(0), p->Get(1), p->Get(2), d->Get(0), d->Get(1), d->Get(2),
                             *groups,   out[0],    out[1],    out[2]},
                   planComputeUnits(arch)};
}

/// The bound token holding a graph's Match3d (match3dTokenValues). Private (`_`): the graph
/// features already describe the problem.
constexpr std::string_view PROBLEM3D_TOKEN = "_conv3d.problem";

/// PROBLEM3D_TOKEN's value: direction, dtype, the uids, the layouts, Problem3d's fields in
/// order, the compute units, then whether only the 3-D packs serve the graph.
inline std::vector<int64_t> match3dTokenValues(const Match3d& m)
{
    const auto& p = m.problem;
    return {static_cast<int64_t>(m.direction),
            static_cast<int64_t>(m.dtype),
            m.uids[0],
            m.uids[1],
            m.uids[2],
            static_cast<int64_t>(m.layouts[0]),
            static_cast<int64_t>(m.layouts[1]),
            static_cast<int64_t>(m.layouts[2]),
            p.n,
            p.c,
            p.k,
            p.di,
            p.hi,
            p.wi,
            p.z,
            p.y,
            p.x,
            p.strideD,
            p.strideH,
            p.strideW,
            p.padD,
            p.padH,
            p.padW,
            p.dilationD,
            p.dilationH,
            p.dilationW,
            p.groups,
            p.dout,
            p.ho,
            p.wo,
            m.computeUnits,
            m.packsOnly ? 1 : 0};
}

/// The Match3d an engine's graph matcher bound, for the kernel matcher, score and dispatch
/// handler of a 3-D pack; nullopt when the graph is not a true 3-D conv the engine serves.
inline std::optional<Match3d>
    match3dFromBound(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound)
{
    const auto it = bound.find(std::string(PROBLEM3D_TOKEN));
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    if(values == nullptr || values->size() != 32)
    {
        return std::nullopt;
    }
    const auto& v = *values;
    return Match3d{static_cast<Direction>(v[0]),
                   static_cast<hipdnn_flatbuffers_sdk::data_objects::DataType>(v[1]),
                   {v[2], v[3], v[4]},
                   {layoutOf(v[5]), layoutOf(v[6]), layoutOf(v[7])},
                   Problem3d{v[8],  v[9],  v[10], v[11], v[12], v[13], v[14], v[15],
                             v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23],
                             v[24], v[25], v[26], v[27], v[28], v[29]},
                   v[30],
                   v[31] != 0};
}

/// The tokens an engine's graph matcher binds for a true 3-D graph: the tensors' uids under
/// the engine's own binding tokens (@p uidTokens, in forward roles: X, W, Y) and the Match3d.
inline hipdnn_plugin_sdk::ingestor::BoundTokens
    bindConv3d(const Match3d& match, const std::array<std::string_view, 3>& uidTokens)
{
    return {{std::string(uidTokens[0]), match.uids[0]},
            {std::string(uidTokens[1]), match.uids[1]},
            {std::string(uidTokens[2]), match.uids[2]},
            {std::string(PROBLEM3D_TOKEN), match3dTokenValues(match)}};
}

/// The problems of the 3-D dense forward and backward-data pack (Conv3dDenseNative.cpp): an
/// ungrouped bf16 3x3x3 filter, unit strides and dilations, no padding, all three tensors
/// channels last. Its instances' own admission narrows them (conv3d_dense::makePlan).
inline bool servesDense3d(const Match3d& match)
{
    const auto& p = match.problem;
    return match.direction != Direction::WGRAD
           && match.dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16
           && match.layouts == std::array<Layout, 3>{Layout::NHWC, Layout::NHWC, Layout::NHWC}
           && p.groups == 1 && p.z == 3 && p.y == 3 && p.x == 3 && p.strideD == 1 && p.strideH == 1
           && p.strideW == 1 && p.padD == 0 && p.padH == 0 && p.padW == 0 && p.dilationD == 1
           && p.dilationH == 1 && p.dilationW == 1;
}

/// The problems of the 3-D dense wgrad pack (Conv3dWgradNative.cpp): an ungrouped bf16
/// 3x3x3 filter, unit strides and dilations, no padding, all three tensors channels last.
/// Its instances' own admission narrows them (conv3d_wgrad::makePlan).
inline bool servesDenseWgrad3d(const Match3d& match)
{
    const auto& p = match.problem;
    return match.direction == Direction::WGRAD
           && match.dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16
           && match.layouts == std::array<Layout, 3>{Layout::NHWC, Layout::NHWC, Layout::NHWC}
           && p.groups == 1 && p.z == 3 && p.y == 3 && p.x == 3 && p.strideD == 1 && p.strideH == 1
           && p.strideW == 1 && p.padD == 0 && p.padH == 0 && p.padW == 0 && p.dilationD == 1
           && p.dilationH == 1 && p.dilationW == 1;
}

/// The problems of the 3-D grouped packs (Conv3dGroupedNative.cpp), of every direction: fp16
/// NCDHW tensors, 4, 8, 16 or 32 channels per group on both sides, a 3x3x3 filter, padding 1,
/// no dilation and one stride of 1 or 2 on all three axes.
inline bool servesGrouped3d(const Match3d& match)
{
    const auto& p = match.problem;
    const auto cpg = p.c / p.groups;
    return match.dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF
           && match.layouts == std::array<Layout, 3>{Layout::NCHW, Layout::NCHW, Layout::NCHW}
           && p.groups > 1 && p.c == p.k && (cpg == 4 || cpg == 8 || cpg == 16 || cpg == 32)
           && p.z == 3 && p.y == 3 && p.x == 3 && p.padD == 1 && p.padH == 1 && p.padW == 1
           && p.dilationD == 1 && p.dilationH == 1 && p.dilationW == 1
           && (p.strideD == 1 || p.strideD == 2) && p.strideH == p.strideD
           && p.strideW == p.strideD;
}

/// Whether a 3-D pack serves @p match, a graph no 2-D fold covers.
/// A 3-D pack adds its own condition here, one line per pack.
inline bool trueConv3dServed(const Match3d& match)
{
    return servesDense3d(match) || servesDenseWgrad3d(match) || conv_dw3d::serves(match)
           || servesGrouped3d(match);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
