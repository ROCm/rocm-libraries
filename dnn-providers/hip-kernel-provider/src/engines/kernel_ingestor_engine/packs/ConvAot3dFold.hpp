// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"

/// @file ConvAot3dFold.hpp
/// The 3-D convolutions that are 2-D ones on the same bytes or behind the layout copies the
/// conv AOT engines make anyway (foldTo2d): their gfx950 graph matchers plan them as that 2-D
/// problem.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{

/// What a folded 3-D graph changes in how its 2-D problem's operands are stored; the default
/// is a 2-D graph (or a fold that is a view of the same bytes), which changes nothing.
struct DepthFold
{
    /// The planes of one volume the 2-D problem runs as consecutive images: its batch is
    /// N * planes. NDHWC stores such images packed; in NCDHW (NCHW here) a channel's planes
    /// are contiguous instead, so an NCHW operand is N images of planes * H * W pixels to an
    /// NHWC copy, and a native-NCHW kernel reads or writes packed images copied from or to it
    /// (stagePlaneCopy).
    int64_t planes = 1;
    /// The 2-D problem runs over the dense samples of a strided 1x1x1 convolution's X (dX),
    /// which is NCDHW and is staged through ConvNcdhwGather16 / ConvNcdhwScatter16.
    std::optional<conv_nchw::resample::Args> samples = std::nullopt;

    /// Whether every operand is packed as the 2-D problem's own tensor would be, so kernels
    /// may address the graph's NCHW tensors directly.
    bool addressable() const
    {
        return planes == 1 && !samples;
    }
};

/// A 3-D convolution as a 2-D one, in the forward problem's terms.
struct Fold2d
{
    int64_t n;
    int64_t c;
    int64_t k;
    int64_t hi;
    int64_t wi;
    int64_t y;
    int64_t x;
    int64_t strideH;
    int64_t strideW;
    int64_t padH;
    int64_t padW;
    /// The layouts of X, W and Y in the 2-D problem.
    std::array<Layout, 3> layouts;
    DepthFold depth;
};

/// The 2-D convolution that computes @p match, for a non-grouped, undilated problem whose
/// filter spans the depth axis only or the image axes only:
///  - Z x 1 x 1, image axes unstrided and unpadded: H = D, W = H * W, filter Z x 1. The same
///    bytes in both layouts.
///  - 1 x Y x X, depth unstrided and unpadded: the D planes are images, batch N * D.
///  - 1 x 1 x 1 unpadded with strides on both: the pointwise problem on X's dense samples,
///    for an NCDHW X.
/// nullopt for every other problem (a true 3-D one).
inline std::optional<Fold2d> foldTo2d(const Match3d& match)
{
    constexpr int64_t EXTENT_MAX = int64_t{1} << 30;
    const auto& p = match.problem;
    if(p.groups != 1 || p.dilationD != 1 || p.dilationH != 1 || p.dilationW != 1 || p.n > EXTENT_MAX
       || p.c > EXTENT_MAX || p.k > EXTENT_MAX)
    {
        return std::nullopt;
    }
    if(p.y == 1 && p.x == 1 && p.strideH == 1 && p.strideW == 1 && p.padH == 0 && p.padW == 0)
    {
        return Fold2d{
            p.n, p.c, p.k, p.di, p.hi * p.wi, p.z, 1, p.strideD, 1, p.padD, 0, match.layouts, {}};
    }
    if(p.z == 1 && p.strideD == 1 && p.padD == 0)
    {
        return Fold2d{p.n * p.di,
                      p.c,
                      p.k,
                      p.hi,
                      p.wi,
                      p.y,
                      p.x,
                      p.strideH,
                      p.strideW,
                      p.padH,
                      p.padW,
                      match.layouts,
                      {p.di, std::nullopt}};
    }
    if(p.z == 1 && p.y == 1 && p.x == 1 && p.padD == 0 && p.padH == 0 && p.padW == 0
       && match.layouts[0] == Layout::NCHW)
    {
        const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
        return Fold2d{p.n,
                      p.c,
                      p.k,
                      p.dout,
                      p.ho * p.wo,
                      1,
                      1,
                      1,
                      1,
                      0,
                      0,
                      match.layouts,
                      {1,
                       conv_nchw::resample::Args{i32(p.n),
                                                 i32(p.c),
                                                 i32(p.di),
                                                 i32(p.hi),
                                                 i32(p.wi),
                                                 i32(p.strideD),
                                                 i32(p.strideH),
                                                 i32(p.strideW),
                                                 i32(p.dout),
                                                 i32(p.ho),
                                                 i32(p.wo)}}};
    }
    return std::nullopt;
}

/// Stages activation @p operand of a native-NCHW kernel (@p images images of @p channels
/// channels and @p pixels pixels) as packed images at the end of @p staging when @p fold runs
/// an NCHW volume's planes (conv_nchw::planeCopy). A tensor of one channel or pixel, which
/// @p layout names NHWC, holds packed images already. An input of @p realChannels > 0 channels
/// in the graph's tensor is always copied, zero-padded to @p channels.
inline void stagePlaneCopy(conv_nchw::Staging& staging,
                           const DepthFold& fold,
                           Layout layout,
                           size_t operand,
                           bool input,
                           int64_t images,
                           int64_t channels,
                           int64_t pixels,
                           int64_t realChannels = 0)
{
    if((fold.planes != 1 || realChannels > 0) && layout == Layout::NCHW)
    {
        conv_nchw::planeCopy(
            staging, operand, input, fold.planes, images, channels, pixels, realChannels);
    }
}

/// The values a problem token carries for a DepthFold after its 2-D problem: planes, then the
/// resample arguments (all 0 without one). A default fold, so every 2-D graph, adds none.
constexpr size_t DEPTH_FOLD_VALUES = 1 + conv_nchw::resample::ARG_COUNT;

inline void appendDepthFold(std::vector<int64_t>& values, const DepthFold& fold)
{
    if(fold.addressable())
    {
        return;
    }
    values.push_back(fold.planes);
    const auto args = conv_nchw::resampleValues(fold.samples.value_or(conv_nchw::resample::Args{}));
    values.insert(values.end(), args.begin(), args.end());
}

/// Whether @p values is a problem token of @p problemValues values, with or without a fold.
inline bool isProblemToken(const std::vector<int64_t>* values, size_t problemValues)
{
    return values != nullptr
           && (values->size() == problemValues
               || values->size() == problemValues + DEPTH_FOLD_VALUES);
}

/// The DepthFold appendDepthFold wrote after the first @p problemValues of @p values.
inline DepthFold depthFoldOf(const std::vector<int64_t>& values, size_t problemValues)
{
    DepthFold fold;
    if(values.size() != problemValues + DEPTH_FOLD_VALUES)
    {
        return fold;
    }
    fold.planes = values[problemValues];
    if(values[problemValues + 1] != 0)
    {
        const auto i32 = [&](size_t i) { return static_cast<int32_t>(values[problemValues + i]); };
        fold.samples = conv_nchw::resample::Args{i32(1),
                                                 i32(2),
                                                 i32(3),
                                                 i32(4),
                                                 i32(5),
                                                 i32(6),
                                                 i32(7),
                                                 i32(8),
                                                 i32(9),
                                                 i32(10),
                                                 i32(11)};
    }
    return fold;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
