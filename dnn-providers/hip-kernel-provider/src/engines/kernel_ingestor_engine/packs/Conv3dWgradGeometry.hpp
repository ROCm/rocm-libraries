// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file Conv3dWgradGeometry.hpp
/// The launch plan of the 3-D dense wgrad instances of hipkernel:Gfx950ConvWgradAot
/// (rocke/library/builders/common/convolution_wgrad_3d.py): rocKE's tiled direct wgrad with
/// the filter plane as a grid axis (DirectWgradTiledSpec.kd in conv_direct_wgrad_tiled.py,
/// whose launch_geometry, n_splits and cell_walk_splits this restates), then, for a `slab`
/// instance, the fold of its fp32 slabs into dW. Pure functions of the problem and the
/// instance's label.
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad
{

inline constexpr std::string_view LABEL_PREFIX
    = "wgrad3d-direct_wgrad_tiled-bf16-3d-f3x3x3-p0x0x0-s1x1x1-d1x1x1-c0k0-";
inline constexpr std::string_view LABEL_SUFFIX = "-wave64-gfx950-llvm24";
inline constexpr const char* CONV_LAUNCH = "conv";
inline constexpr const char* FOLD2_LAUNCH = "fold2";
inline constexpr const char* FOLD8_LAUNCH = "fold8";

/// The knobs of an instance the plan reads (DirectWgradTiledSpec's names and defaults for
/// an absent one); a label setting any other knob is refused unless it selects code only.
struct Instance
{
    int64_t waveK16 = 2;
    int64_t waveC16 = 2;
    int64_t wavesK = 4;
    int64_t wavesC = 2;
    int64_t rowsPerSeg = 30;
    int64_t targetBlocks = 256;
    int64_t unfoldN = 1;
    int64_t qGroups = 1;
    int64_t sfRot = 0;
    bool slab = false;
    bool cw = false;
    bool oneSplit = false;
    bool dw16 = false;
    bool kpad = false;
    bool kpk = false;
};

/// The instance @p label names, or nullopt for any other label.
inline std::optional<Instance> parseInstance(std::string_view label)
{
    if(label.size() <= LABEL_PREFIX.size() + LABEL_SUFFIX.size()
       || label.substr(0, LABEL_PREFIX.size()) != LABEL_PREFIX
       || label.substr(label.size() - LABEL_SUFFIX.size()) != LABEL_SUFFIX)
    {
        return std::nullopt;
    }
    label.remove_prefix(LABEL_PREFIX.size());
    label.remove_suffix(LABEL_SUFFIX.size());
    Instance instance;
    while(!label.empty())
    {
        const auto end = label.find('-');
        const auto part = label.substr(0, end);
        label = end == std::string_view::npos ? std::string_view{} : label.substr(end + 1);
        const auto equals = part.find('=');
        if(equals == std::string_view::npos)
        {
            return std::nullopt;
        }
        const auto name = part.substr(0, equals);
        const auto text = part.substr(equals + 1);
        if(text == "true")
        {
            if(name == "slab")
            {
                instance.slab = true;
            }
            else if(name == "cw")
            {
                instance.cw = true;
            }
            else if(name == "one_split")
            {
                instance.oneSplit = true;
            }
            else if(name == "dw16")
            {
                instance.dw16 = true;
            }
            else if(name == "kpad")
            {
                instance.kpad = true;
            }
            else if(name == "kpk")
            {
                instance.kpk = true;
            }
            // Code selection only: the launch is the same.
            else if(name != "pingpong" && name != "pp_tight" && name != "pp_sched"
                    && name != "row_tail" && name != "seg_tail")
            {
                return std::nullopt;
            }
            continue;
        }
        int64_t value = 0;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
        if(parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < 0)
        {
            return std::nullopt;
        }
        int64_t* target = name == "wave_k16"        ? &instance.waveK16
                          : name == "wave_c16"      ? &instance.waveC16
                          : name == "waves_k"       ? &instance.wavesK
                          : name == "waves_c"       ? &instance.wavesC
                          : name == "rows_per_seg"  ? &instance.rowsPerSeg
                          : name == "target_blocks" ? &instance.targetBlocks
                          : name == "unfold_n"      ? &instance.unfoldN
                          : name == "q_groups"      ? &instance.qGroups
                          : name == "sf_rot"        ? &instance.sfRot
                                                    : nullptr;
        if(target != nullptr)
        {
            *target = value;
        }
        else if(name != "prefetch" && name != "row_unroll")
        {
            return std::nullopt;
        }
    }
    const bool positive
        = instance.waveK16 > 0 && instance.waveC16 > 0 && instance.wavesK > 0 && instance.wavesC > 0
          && instance.targetBlocks > 0
          && (instance.unfoldN == 1 || instance.unfoldN == 2 || instance.unfoldN == 4)
          && instance.qGroups > 0;
    // dW is stored whole by one split, or as the splits' fp32 slabs.
    const bool stores
        = instance.slab ? !instance.oneSplit && !instance.dw16 : instance.oneSplit && instance.dw16;
    return positive && stores ? std::optional<Instance>(instance) : std::nullopt;
}

/// The splits of a `cw` launch: cell_walk_splits (conv_direct_wgrad_tiled.py; the kernel
/// computes the same).
inline int64_t cellWalkSplits(int64_t tiles, int64_t segments, int64_t dwElements, int64_t slots)
{
    constexpr int64_t MAX_SPLITS = 16;
    constexpr int64_t SLAB_ELEMENTS = int64_t{1} << 25;
    const auto most
        = std::min({segments, MAX_SPLITS, std::max<int64_t>(1, SLAB_ELEMENTS / dwElements)});
    int64_t best = 1;
    int64_t bestCost = conv_aot::ceilDiv(tiles, slots) * segments;
    for(int64_t s = 2; s <= most; ++s)
    {
        const auto cost = conv_aot::ceilDiv(tiles * s, slots) * conv_aot::ceilDiv(segments, s);
        if(cost < bestCost)
        {
            best = s;
            bestCost = cost;
        }
    }
    return best;
}

/// One launch: its grid in workgroups and its workgroup's x extent.
struct Launch
{
    std::array<int64_t, 3> grid;
    int64_t block;
};

/// The launches of one instance on one problem.
struct Plan
{
    int64_t splits;
    Launch conv;
    /// The gradient kernel's i32 kernargs, in kernarg order.
    std::vector<int32_t> convArgs;
    /// The slab fold's launch name (empty: dW is stored by the gradient kernel), launch and
    /// kernargs.
    std::string foldLaunch;
    Launch fold;
    std::vector<int32_t> foldArgs;
    /// The fp32 slabs (0: no workspace).
    int64_t workspaceBytes;
    /// dY, X and dW.
    std::array<int64_t, 3> graphBytes;
    /// A static cost, in arbitrary units, for the fallback score.
    double cost;
};

/// The kernarg names of the gradient kernel after its three pointers (conv_direct_arg_names
/// for wgrad, then `kd`'s p_Do) and of the slab fold after its two.
inline constexpr std::array<std::string_view, 18> CONV_KERNARG_NAMES{"A_bytes",
                                                                     "B_bytes",
                                                                     "D_bytes",
                                                                     "p_N",
                                                                     "p_Hi",
                                                                     "p_Wi",
                                                                     "p_Ho",
                                                                     "p_Wo",
                                                                     "p_groups",
                                                                     "p_total_c",
                                                                     "p_total_k",
                                                                     "p_dY_stride_n",
                                                                     "p_dY_stride_ho",
                                                                     "p_dY_stride_wo",
                                                                     "p_X_stride_n",
                                                                     "p_X_stride_hi",
                                                                     "p_X_stride_wi",
                                                                     "p_Do"};
inline constexpr std::array<std::string_view, 4> FOLD_KERNARG_NAMES{
    "A_bytes", "D_bytes", "parts", "n_elems"};

/// Whether @p instance keeps the bf16 dW of a @p terms long reduction inside the 16-bit
/// tolerance: the worst error of an fp32 dW element is about 1e-8 * terms / sqrt(chains)
/// for zero-mean unit operands (measured), `chains` the partial sums each element is
/// accumulated in; a rotating flush (sf_rot) restarts each chain and halves it. The bound
/// keeps it under 3/4 of the 1e-3 absolute tolerance.
inline bool accurate(const Instance& instance, int64_t terms, int64_t splits)
{
    constexpr double MAX_TERMS = 75000.0;
    const auto chains = static_cast<double>(splits * instance.qGroups);
    const double scale = instance.sfRot > 0 ? 0.5 : 1.0;
    return scale * static_cast<double>(terms) / std::sqrt(chains) <= MAX_TERMS;
}

/// The plan of @p instance on @p p (conv_aot::servesDenseWgrad3d's problems), or nullopt
/// when it does not serve it.
inline std::optional<Plan> makePlan(const Instance& instance, const conv_aot::Problem3d& p)
{
    using conv_aot::ceilDiv;
    constexpr int64_t WAVE = 64;
    constexpr int64_t STRIP = 32;
    constexpr int64_t FOLD_THREADS = 256;
    constexpr int64_t BUFFER_LIMIT = conv_aot::I32_MAX;
    const auto waveK = 16 * instance.waveK16;
    const auto waveC = 16 * instance.waveC16;
    // kpad pads K up to one wave tile; every other instance needs a whole one. kpk loads
    // whole 16-byte chunks per 8 columns, the others chunks of 8 channels at 8 bytes.
    if((p.k < waveK) != instance.kpad || p.c < waveC || p.c % 8 != 0
       || (instance.kpk ? p.k > 16 || p.wo % 8 != 0 : p.k % 4 != 0))
    {
        return std::nullopt;
    }
    // A 16-channel block pays its whole row walk per 16 input channels: only for a problem of
    // that many.
    if(waveC * instance.wavesC == 16 && p.c > 16)
    {
        return std::nullopt;
    }
    const auto dyBytes = conv_aot::boundedProduct({p.n, p.dout, p.ho, p.wo, p.k, 2});
    const auto xBytes = conv_aot::boundedProduct({p.n, p.di, p.hi, p.wi, p.c, 2});
    const auto dwElements = conv_aot::boundedProduct({p.k, p.z, p.y, p.x, p.c});
    if(!dyBytes || !xBytes || !dwElements || *dyBytes >= BUFFER_LIMIT || *xBytes >= BUFFER_LIMIT
       || *dwElements % 4 != 0)
    {
        return std::nullopt;
    }
    const auto planes = p.n * p.dout;
    const auto tiles
        = p.z * ceilDiv(p.k, waveK * instance.wavesK) * ceilDiv(p.c, waveC * instance.wavesC);
    const auto segments = ceilDiv(planes, instance.unfoldN)
                          * ceilDiv(p.wo, STRIP / instance.unfoldN)
                          * (instance.rowsPerSeg > 0 ? ceilDiv(p.hi, instance.rowsPerSeg) : 1);
    const auto groupSegments = ceilDiv(segments, instance.qGroups);
    int64_t splits = 1;
    if(!instance.oneSplit)
    {
        splits = instance.cw
                     ? cellWalkSplits(tiles, groupSegments, *dwElements, instance.targetBlocks)
                     : std::min(groupSegments,
                                instance.rowsPerSeg > 0
                                    ? ceilDiv(instance.targetBlocks, tiles)
                                    : std::max<int64_t>(1, instance.targetBlocks / tiles));
    }
    const auto dBytes = instance.slab ? conv_aot::boundedProduct({splits, *dwElements, 4})
                                      : conv_aot::boundedProduct({*dwElements, 2});
    const auto waves = instance.wavesK * instance.wavesC * instance.qGroups;
    Plan plan{};
    plan.splits = splits;
    plan.conv = {{tiles * splits, 1, 1}, waves * WAVE};
    if(!dBytes || *dBytes >= BUFFER_LIMIT || !accurate(instance, planes * p.ho * p.wo, splits)
       || !conv_aot::gridFits(plan.conv.grid, plan.conv.block, conv_aot::I32_MAX))
    {
        return std::nullopt;
    }
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    // Every stride is a factor of a byte count bounded above.
    plan.convArgs = {i32(*dyBytes),
                     i32(*xBytes),
                     i32(*dBytes),
                     i32(planes),
                     i32(p.hi),
                     i32(p.wi),
                     i32(p.ho),
                     i32(p.wo),
                     1,
                     i32(p.c),
                     i32(p.k),
                     i32(p.ho * p.wo * p.k),
                     i32(p.wo * p.k),
                     i32(p.k),
                     i32(p.hi * p.wi * p.c),
                     i32(p.wi * p.c),
                     i32(p.c),
                     i32(p.dout)};
    plan.graphBytes = {*dyBytes, *xBytes, *dwElements * 2};
    // The slowest block's rows, each no shorter than its row DMAs, in rounds of one block
    // of eight waves per compute unit; then the slabs' two passes over memory.
    const auto rows = instance.rowsPerSeg > 0 ? std::min(instance.rowsPerSeg, p.hi) : p.hi;
    const auto rowCost = std::max(
        600.0, static_cast<double>(waves * p.y * p.x * instance.waveK16 * instance.waveC16) * 4.5);
    plan.cost = static_cast<double>(ceilDiv(tiles * splits * waves, 2048)
                                    * ceilDiv(groupSegments, splits) * rows)
                * rowCost;
    if(instance.slab)
    {
        const int64_t slices = splits <= 2 ? 2 : 8;
        const auto perBlock = 4 * FOLD_THREADS / slices;
        plan.foldLaunch = slices == 2 ? FOLD2_LAUNCH : FOLD8_LAUNCH;
        plan.fold = {{ceilDiv(*dwElements, perBlock), 1, 1}, FOLD_THREADS};
        plan.foldArgs = {i32(*dBytes), i32(*dwElements * 2), i32(splits), i32(*dwElements)};
        plan.workspaceBytes = *dBytes;
        plan.cost += 7000.0 + static_cast<double>(*dBytes) / 1000.0;
        if(!conv_aot::gridFits(plan.fold.grid, plan.fold.block, conv_aot::I32_MAX))
        {
            return std::nullopt;
        }
    }
    return plan;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad
