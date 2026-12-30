// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file Conv3dIgGeometry.hpp
/// The launch plan of the 3-D implicit-GEMM instances of hipkernel:Gfx950ConvFwdAot
/// (rocke/library/builders/common/convolution_ig_3d.py): one launch over N tiles x M tiles,
/// whose kernargs are the forward 3-D block of rocKE's conv_abi.py. Pure functions of the
/// problem and the instance's label.
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_ig
{

inline constexpr std::string_view LABEL_PREFIX
    = "fwd3d-implicit_gemm-bf16-3d-f3x3x3-p0x0x0-s1x1x1-d1x1x1-";
inline constexpr std::string_view LABEL_SUFFIX = "-a32x32x16-wave64-gfx950-llvm24";

/// What the plan reads of an instance: the input channels the kernel bakes, its tile and its
/// wave grid.
struct Instance
{
    int64_t c;
    int64_t tileM;
    int64_t tileN;
    int64_t tileK;
    int64_t warpM;
    int64_t warpN;
};

/// The instance @p label names ("c<C>k0-t<M>x<N>x<K>-w<M>x<N>" between the prefix and the
/// suffix), or nullopt for any other label.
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
    constexpr std::array<std::string_view, 6> BEFORE{"c", "k0-t", "x", "x", "-w", "x"};
    std::array<int64_t, 6> values{};
    for(size_t i = 0; i < values.size(); ++i)
    {
        if(label.substr(0, BEFORE[i].size()) != BEFORE[i])
        {
            return std::nullopt;
        }
        label.remove_prefix(BEFORE[i].size());
        const auto parsed = std::from_chars(label.data(), label.data() + label.size(), values[i]);
        if(parsed.ec != std::errc{} || values[i] < 1)
        {
            return std::nullopt;
        }
        label.remove_prefix(static_cast<size_t>(parsed.ptr - label.data()));
    }
    if(!label.empty())
    {
        return std::nullopt;
    }
    return Instance{values[0], values[1], values[2], values[3], values[4], values[5]};
}

/// One launch: its grid in workgroups and its workgroup's x extent.
struct Launch
{
    std::array<int64_t, 3> grid;
    int64_t block;
};

/// A kernarg's name and value.
struct Argument
{
    std::string_view name;
    int64_t value;
};

/// The launch of one instance on one problem.
struct Plan
{
    Launch launch;
    /// The i32 kernargs after the three pointers (X, W, Y), in kernarg order.
    std::vector<Argument> arguments;
    /// X, W and Y.
    std::array<int64_t, 3> graphBytes;
    /// A static cost, in arbitrary units, for the fallback score.
    double cost;
};

/// The plan of @p instance on @p p (conv_aot::servesDense3d's forward problems), or nullopt
/// when it does not serve it.
inline std::optional<Plan> makePlan(const Instance& instance, const conv_aot::Problem3d& p)
{
    using conv_aot::ceilDiv;
    constexpr int64_t WAVE = 64;
    // The kernel's loads and stores are runs of eight channels.
    constexpr int64_t RUN = 8;
    if(p.c != instance.c || p.k % RUN != 0)
    {
        return std::nullopt;
    }
    const auto xBytes = conv_aot::boundedProduct({p.n, p.di, p.hi, p.wi, p.c, 2});
    const auto wBytes = conv_aot::boundedProduct({p.k, p.z, p.y, p.x, p.c, 2});
    const auto yBytes = conv_aot::boundedProduct({p.n, p.dout, p.ho, p.wo, p.k, 2});
    if(!xBytes || !wBytes || !yBytes || *xBytes >= conv_aot::I32_MAX || *wBytes >= conv_aot::I32_MAX
       || *yBytes >= conv_aot::I32_MAX)
    {
        return std::nullopt;
    }
    const auto pixels = p.n * p.dout * p.ho * p.wo;
    const auto reduction = p.z * p.y * p.x * p.c;
    const auto tilesM = ceilDiv(pixels, instance.tileM);
    const auto tilesN = ceilDiv(p.k, instance.tileN);
    Plan plan{};
    plan.launch = {{tilesN, tilesM, 1}, instance.warpM * instance.warpN * WAVE};
    plan.graphBytes = {*xBytes, *wBytes, *yBytes};
    if(!conv_aot::gridFits(plan.launch.grid, plan.launch.block, conv_aot::I32_MAX))
    {
        return std::nullopt;
    }
    const auto magicM = [&](int64_t extent) { return conv_aot::magicDivision(extent); };
    const auto depth = magicM(p.dout);
    const auto height = magicM(p.ho);
    const auto width = magicM(p.wo);
    const auto tapsY = magicM(p.y);
    const auto tapsX = magicM(p.x);
    const auto channels = magicM(p.c);
    if(!depth || !height || !width || !tapsY || !tapsX || !channels)
    {
        return std::nullopt;
    }
    // Every extent and stride is a factor of a byte count bounded above.
    plan.arguments = {{"A_bytes", *xBytes},
                      {"B_bytes", *wBytes},
                      {"D_bytes", *yBytes},
                      {"p_N", p.n},
                      {"p_Hi", p.hi},
                      {"p_Wi", p.wi},
                      {"p_C", p.c},
                      {"p_K", p.k},
                      {"p_Y", p.y},
                      {"p_X", p.x},
                      {"p_Z", p.z},
                      {"p_Di", p.di},
                      {"p_sH", p.strideH},
                      {"p_sW", p.strideW},
                      {"p_pH", p.padH},
                      {"p_pW", p.padW},
                      {"p_dH", p.dilationH},
                      {"p_dW", p.dilationW},
                      {"p_sD", p.strideD},
                      {"p_pD", p.padD},
                      {"p_dD", p.dilationD},
                      {"p_groups", 1},
                      {"p_Ho", p.ho},
                      {"p_Wo", p.wo},
                      {"p_Do", p.dout},
                      {"p_cpg", p.c},
                      {"p_kpg", p.k},
                      {"p_K_gemm", reduction},
                      {"p_M", pixels},
                      {"p_A_stride_n", p.di * p.hi * p.wi * p.c},
                      {"p_A_stride_di", p.hi * p.wi * p.c},
                      {"p_A_stride_hi", p.wi * p.c},
                      {"p_A_stride_wi", p.c},
                      {"p_B_stride_k", reduction},
                      {"p_B_stride_z", p.y * p.x * p.c},
                      {"p_B_stride_y", p.x * p.c},
                      {"p_B_stride_x", p.c},
                      {"p_D_stride_n", p.dout * p.ho * p.wo * p.k},
                      {"p_D_stride_do", p.ho * p.wo * p.k},
                      {"p_D_stride_ho", p.wo * p.k},
                      {"p_D_stride_wo", p.k},
                      {"p_magic_m_Do_mult", depth->multiplier},
                      {"p_magic_m_Do_shift", depth->shift},
                      {"p_magic_m_Ho_mult", height->multiplier},
                      {"p_magic_m_Ho_shift", height->shift},
                      {"p_magic_m_Wo_mult", width->multiplier},
                      {"p_magic_m_Wo_shift", width->shift},
                      {"p_magic_k_Y_mult", tapsY->multiplier},
                      {"p_magic_k_Y_shift", tapsY->shift},
                      {"p_magic_k_X_mult", tapsX->multiplier},
                      {"p_magic_k_X_shift", tapsX->shift},
                      {"p_magic_k_cpg_mult", channels->multiplier},
                      {"p_magic_k_cpg_shift", channels->shift},
                      {"p_num_pid_m", tilesM},
                      {"p_num_pid_n", tilesN}};
    // Rounds of eight waves per compute unit, each a wave's MFMAs plus its loads.
    const auto waves = tilesM * tilesN * instance.warpM * instance.warpN;
    const auto perWave = static_cast<double>(instance.tileM * instance.tileN)
                         / static_cast<double>(instance.warpM * instance.warpN);
    plan.cost = static_cast<double>(ceilDiv(waves, 2048)) * static_cast<double>(reduction)
                * (perWave + 512.0);
    return plan;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_ig
