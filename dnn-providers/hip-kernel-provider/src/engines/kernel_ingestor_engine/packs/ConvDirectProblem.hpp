// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"

/// @file ConvDirectProblem.hpp
/// rocKE's DirectConvProblem (C and K per group, one stride, a column padding), the graph
/// problem it is built from, and identity_supports_problem's baked-capability check: shared
/// by the flex (ConvFlexGeometry.hpp) and generic label (ConvDirectLabelGeometry.hpp)
/// launch plans so the two mirrors of the Python cannot drift apart.
/// It also holds what both plans' dgrad paths share: the transposed problem a stride-1
/// dgrad runs as a forward over dY (dgrad_4c_transposed_problem) and the dgrad ABI's
/// kernarg block.
/// Pure C++ (no HIP), so the geometry harnesses compile it alone.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
{

/// rocKE's DirectConvProblem: C and K per group, one stride, a column padding.
struct DirectProblem
{
    int64_t n;
    int64_t h;
    int64_t w;
    int64_t groups;
    int64_t cpg;
    int64_t kpg;
    int64_t kh;
    int64_t kw;
    int64_t padH;
    int64_t padW;
    int64_t stride;
    int64_t dilH;
    int64_t dilW;

    int64_t totalC() const
    {
        return groups * cpg;
    }
    int64_t totalK() const
    {
        return groups * kpg;
    }
    int64_t ho() const
    {
        return conv_aot::floorDiv(h + 2 * padH - (kh - 1) * dilH - 1, stride) + 1;
    }
    int64_t wo() const
    {
        return conv_aot::floorDiv(w + 2 * padW - (kw - 1) * dilW - 1, stride) + 1;
    }
};

/// The forward problem of a graph (hipDNN terms: totals over the groups; dgrad: H / W are
/// dX's), as DirectConvProblem holds it, or nullopt for two strides.
inline std::optional<DirectProblem> directProblem(Problem p)
{
    // One input row, a one-row filter and no row padding: the row stride is moot (one
    // output row for any stride), so a two-stride 1-D problem takes its column stride.
    if(p.h == 1 && p.kh == 1 && p.padH == 0)
    {
        p.strideH = p.strideW;
    }
    if(p.strideH != p.strideW || p.groups < 1 || p.c % p.groups != 0 || p.k % p.groups != 0)
    {
        return std::nullopt;
    }
    return DirectProblem{p.n,
                         p.h,
                         p.w,
                         p.groups,
                         p.c / p.groups,
                         p.k / p.groups,
                         p.kh,
                         p.kw,
                         p.padH,
                         p.padW,
                         p.strideH,
                         p.dilH,
                         p.dilW};
}

/// dgrad_4c_transposed_problem: the forward problem a single-kernel dgrad of forward
/// problem @p p runs over dY (H, W = Ho, Wo; cpg' = kpg, kpg' = cpg; the flipped padding
/// dil * (KH - 1) - PAD per axis; stride and dilation kept, so the forward rules refuse a
/// strided or dilated dgrad), or nullopt when a flipped padding is negative (PAD past
/// dil * (KH - 1), which every forward validator refuses) or dY is empty.
inline std::optional<DirectProblem> dgradTransposedProblem(const DirectProblem& p)
{
    const DirectProblem t{p.n,
                          p.ho(),
                          p.wo(),
                          p.groups,
                          p.kpg,
                          p.cpg,
                          p.kh,
                          p.kw,
                          p.dilH * (p.kh - 1) - p.padH,
                          p.dilW * (p.kw - 1) - p.padW,
                          p.stride,
                          p.dilH,
                          p.dilW};
    if(t.padH < 0 || t.padW < 0 || t.h < 1 || t.w < 1)
    {
        return std::nullopt;
    }
    return t;
}

/// ConvArgs.from_problem(p, "dgrad").to_launch_values(..)[6:]: the dgrad direct-conv ABI's
/// 14 i32 values after (A*, B*, D*, A_bytes, B_bytes, D_bytes), with dY's NHWK strides
/// first and dX's NHWC strides last (p is the forward problem of the dgrad, H / W dX's).
inline std::array<int32_t, 14> dgradKernargs(const DirectProblem& p)
{
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    const auto ho = p.ho();
    const auto wo = p.wo();
    const auto c = p.totalC();
    const auto k = p.totalK();
    return {i32(p.n),
            i32(p.h),
            i32(p.w),
            i32(ho),
            i32(wo),
            i32(p.groups),
            i32(c),
            i32(k),
            i32(ho * wo * k),
            i32(wo * k),
            i32(k),
            i32(p.h * p.w * c),
            i32(p.w * c),
            i32(c)};
}

/// identity_supports_problem's baked capabilities: filter, padding, stride (one for both
/// axes), dilation and the baked channel counts per group (0: any).
inline bool capsServe(const Caps& c, const DirectProblem& p)
{
    return c.kh == p.kh && c.kw == p.kw && c.strideH == p.stride && c.strideW == p.stride
           && c.dilH == p.dilH && c.dilW == p.dilW && c.padH == p.padH && c.padW == p.padW
           && (c.cpg == 0 || c.cpg == p.cpg) && (c.kpg == 0 || c.kpg == p.kpg);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
