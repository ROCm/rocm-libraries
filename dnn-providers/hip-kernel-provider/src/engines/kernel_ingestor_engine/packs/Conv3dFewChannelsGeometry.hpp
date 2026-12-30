// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file Conv3dFewChannelsGeometry.hpp
/// The launch plans of the NDHWC bf16 3x3x3 instances for three output channels
/// (rocke/library/builders/common/convolution_few_channels_3d.py), whose kernels are in
/// rocke/library/kernels/common/conv3d_few_channels.py. Pure functions of the problem and
/// the instance's label.
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_few_channels
{

inline constexpr std::string_view LABEL_PREFIX = "few3d-";
inline constexpr std::string_view LABEL_SUFFIX = "-gfx942-llvm24";
/// The output channels the kernels are built for, and a filter's values per input channel.
inline constexpr int64_t OUT_CHANNELS = 3;
inline constexpr int64_t FILTER_COLUMNS = 27 * OUT_CHANNELS;
inline constexpr int64_t WAVE = 64;
/// Pixels of a run, which one wave computes at a time.
inline constexpr int64_t RUN = 16;
/// The elements of dW a fold workgroup stores (fold_elements()).
inline constexpr int64_t FOLD_ELEMENTS = 64;

/// What the plans read of an instance (FewChannelsSpec).
struct Instance
{
    conv_aot::Direction direction;
    int64_t channels;
    int64_t waves;
    int64_t runs; ///< of a box along w
    int64_t ldsWords;
    int64_t xcds;

    bool fwd() const
    {
        return direction == conv_aot::Direction::FWD;
    }
    /// The width of the box a workgroup owns: of Y (fwd; its two halo pixels of X belong to
    /// the runs), else of X or dX.
    int64_t boxWidth() const
    {
        return RUN * runs - (fwd() ? 2 : 0);
    }
};

/// The instance @p label names; nullopt when it is not one of this pack's.
inline std::optional<Instance> parseInstance(std::string_view label)
{
    const auto eat = [&label](std::string_view token) {
        if(label.substr(0, token.size()) != token)
        {
            return false;
        }
        label.remove_prefix(token.size());
        return true;
    };
    const auto number = [&](std::string_view tag, int64_t& value) {
        if(!eat(tag))
        {
            return false;
        }
        const auto [end, error] = std::from_chars(label.data(), label.data() + label.size(), value);
        label.remove_prefix(static_cast<size_t>(end - label.data()));
        return error == std::errc{} && value >= 1 && value <= conv_aot::I32_MAX;
    };
    if(!eat(LABEL_PREFIX))
    {
        return std::nullopt;
    }
    Instance s{};
    if(eat("fwd"))
    {
        s.direction = conv_aot::Direction::FWD;
    }
    else if(eat("dgrad"))
    {
        s.direction = conv_aot::Direction::DGRAD;
    }
    else if(eat("wgrad"))
    {
        s.direction = conv_aot::Direction::WGRAD;
    }
    else
    {
        return std::nullopt;
    }
    constexpr int64_t MAX_WAVES = 16;
    constexpr int64_t MAX_RUNS = 8;
    constexpr int64_t MAX_LDS_WORDS = 65536 / 4;
    return number("-c", s.channels) && number("-w", s.waves) && number("-b", s.runs)
                   && number("-l", s.ldsWords) && number("-x", s.xcds) && label == LABEL_SUFFIX
                   && s.waves <= MAX_WAVES && s.runs <= MAX_RUNS && s.ldsWords <= MAX_LDS_WORDS
               ? std::optional<Instance>(s)
               : std::nullopt;
}

struct Launch
{
    std::array<int64_t, 3> grid;
    int64_t block;
};

struct Plan
{
    Launch conv;
    /// The kernarg integers after the three pointers: X's depth, height and width, the box's
    /// depth and height, the boxes, the workgroups.
    std::array<int32_t, 7> args;
    std::array<int64_t, 3> bytes; ///< of X, W, Y (by forward role)
    /// Backward weight: one fp32 slab of dW per workgroup, and the launch that adds them up.
    int64_t workspaceBytes;
    Launch fold;
    double cost; ///< Relative, of the convolution's launch.
};

/// A box a workgroup owns, @p width pixels wide.
struct Box
{
    int64_t depth;
    int64_t height;
    int64_t boxes; ///< of the problem
    double cost;
};

/// The LDS words a box takes: the sums of its rows of Y and a spare row (fwd), or the
/// window of Y it reads.
inline int64_t ldsWords(const Instance& s, int64_t depth, int64_t height)
{
    const auto window = (depth + 2) * (height + 2) * (s.boxWidth() + 2);
    switch(s.direction)
    {
    case conv_aot::Direction::FWD:
        return (depth * height + 1) * (s.boxWidth() + 4) * OUT_CHANNELS;
    case conv_aot::Direction::DGRAD:
        return window * 2;
    default:
        return window * OUT_CHANNELS;
    }
}

/// The box of the lowest estimated time: rounds of boxes over the compute units, each the
/// runs of its busiest wave plus a constant for the staging, and a small term for the pixels
/// read in all. Fitted on the timings of every box of a set of image and video problems.
inline Box pickBox(const Instance& s, const conv_aot::Problem3d& p, int64_t computeUnits)
{
    using conv_aot::ceilDiv;
    const auto owned = s.fwd() ? std::array<int64_t, 3>{p.dout, p.ho, p.wo}
                               : std::array<int64_t, 3>{p.di, p.hi, p.wi};
    const int64_t halo = s.fwd() ? 2 : 0;
    const double staging = s.fwd() ? 1.0 : 4.0;
    constexpr double READ_WEIGHT = 0.25;
    constexpr int64_t MAX_DEPTH = 8;
    Box best{};
    for(int64_t depth = 1; depth <= std::min(owned[0], MAX_DEPTH); ++depth)
    {
        for(int64_t height = 1; height <= owned[1] && ldsWords(s, depth, height) <= s.ldsWords;
            ++height)
        {
            const auto rows = (depth + halo) * (height + halo);
            // Fwd: a wave takes every third row group, in three phases.
            const auto trips
                = s.fwd() ? 3 * ceilDiv(height + halo, 3 * s.waves) * (depth + halo) * s.runs
                          : ceilDiv(rows * s.runs, s.waves);
            const auto boxes = p.n * ceilDiv(owned[0], depth) * ceilDiv(owned[1], height)
                               * ceilDiv(owned[2], s.boxWidth());
            const auto cost = static_cast<double>(ceilDiv(boxes, computeUnits))
                                  * (static_cast<double>(trips) + staging)
                              + READ_WEIGHT * static_cast<double>(boxes * rows * s.runs)
                                    / static_cast<double>(s.waves * computeUnits);
            if(best.boxes == 0 || cost < best.cost)
            {
                best = {depth, height, boxes, cost};
            }
        }
    }
    return best;
}

/// The launches of @p s on @p match; nullopt when it does not serve it.
inline std::optional<Plan> makePlan(const Instance& s, const conv_aot::Match3d& match)
{
    const auto& p = match.problem;
    if(match.direction != s.direction || p.k != OUT_CHANNELS || p.c != s.channels
       || !(conv_aot::servesDense3d(match) || conv_aot::servesDenseWgrad3d(match)))
    {
        return std::nullopt;
    }
    // The kernels address every tensor by a 32-bit element index.
    const auto xElements = conv_aot::boundedProduct({p.n, p.c, p.di, p.hi, p.wi});
    const auto yElements = conv_aot::boundedProduct({p.n, p.k, p.dout, p.ho, p.wo});
    if(!xElements || !yElements || match.computeUnits < 1)
    {
        return std::nullopt;
    }
    const auto box = pickBox(s, p, match.computeUnits);
    if(box.boxes == 0)
    {
        return std::nullopt;
    }
    const bool wgrad = s.direction == conv_aot::Direction::WGRAD;
    const auto workgroups = wgrad ? std::min(box.boxes, match.computeUnits) : box.boxes;
    const auto wElements = FILTER_COLUMNS * p.c;
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    Plan plan{};
    plan.conv = {{workgroups, 1, 1}, s.waves * WAVE};
    if(!conv_aot::gridFits(plan.conv.grid, plan.conv.block, conv_aot::I32_MAX))
    {
        return std::nullopt;
    }
    plan.args = {i32(p.di),
                 i32(p.hi),
                 i32(p.wi),
                 i32(box.depth),
                 i32(box.height),
                 i32(box.boxes),
                 i32(workgroups)};
    plan.bytes = {2 * *xElements, 2 * wElements, 2 * *yElements};
    if(wgrad)
    {
        plan.workspaceBytes = workgroups * wElements * static_cast<int64_t>(sizeof(float));
        plan.fold = {{conv_aot::ceilDiv(wElements, FOLD_ELEMENTS), 1, 1}, WAVE};
    }
    plan.cost = box.cost;
    return plan;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_few_channels
