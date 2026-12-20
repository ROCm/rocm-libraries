// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"

/// @file ConvFlexGeometry.hpp
/// rocKE's flattened-pixel LDS-DMA MFMA direct conv (direct_fwd_flex_mfma and its strided
/// dgrad form direct_dgrad_flex_mfma, rocke/library/kernels/common/conv_direct_fwd_flex_mfma.py)
/// as instances of the gfx950 conv AOT engines' NCHW plans. The kernel is an NHWC kernel:
/// the engines' NCHW transposes stage X / dY into NHWC copies, the filter into KRSC (KYXC)
/// and write Y / dX back, exactly as for their own NHWC kernels; this header restates only
/// what rocKE's plan_for (benchmarks/common/direct_kernel_sweep.py) computes for the kernel
/// itself: whether the binary serves the problem (identity_supports_problem, then
/// fwd_flex_mfma_reason on the real problem), its persistent grid, its kernargs and its
/// split-C fold.
///
/// Three plans:
///  - forward: direct_fwd_flex_mfma (no wt) on the forward problem, forward ABI; split_c > 1
///    writes fp32 slabs [split_c, N, Ho, Wo, K] that direct_split_reduce folds into Y
///    over the same problem;
///  - strided dgrad: direct_dgrad_flex_mfma (ds, wt) on the dgrad problem, dgrad ABI, one
///    launch (split_c 1: _dgrad_flex_plan);
///  - stride-1 dgrad via forward: direct_fwd_flex_mfma with wt on the dgrad's transposed
///    problem (dgrad_4c_transposed_problem), forward ABI, reading the dgrad's own KRSC
///    filter (dgrad_via_fwd_plans, split_c 1).
///
/// An instance's descriptor names the kernel by its rocKE label (instance_id, layout NCHW,
/// kernel_family KERNEL_FAMILY); the label is parsed by conv_nchw_native::parseLabel.
/// Pure C++ (no HIP), so tools/nchw_flex_harness compiles it alone.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_flex
{

using conv_nchw_native::Label;

/// kernel_family of a flex instance in the conv AOT KMDs (0 implicit GEMM, 1 NHWC direct,
/// 2 native NCHW; KERNEL_FAMILY_FLEX in convolution_nchw_native.py).
constexpr int64_t KERNEL_FAMILY = 3;
constexpr int64_t WAVE_SIZE = 64;
/// FwdFlexMfmaSpec.threads_per_block: 8 waves.
constexpr int64_t THREADS = 8 * WAVE_SIZE;
/// PERSIST (DIRECT_PERSISTENT_BLOCKS): blocks of the persistent grid.
constexpr int64_t PERSIST = 256;
/// _CK: channels per reduction chunk.
constexpr int64_t CHUNK = 64;
constexpr int64_t I32_MAX = 2147483647;
/// ZF_BITS: the zf epilogue's dX pixel index bits.
constexpr int64_t ZF_BITS = 26;
/// ZL_PX: phase pixels of a zl light zero unit.
constexpr int64_t ZL_PX = 64;
/// direct_split_reduce (DirectSplitReduceSpec.threads, _REDUCE_VEC).
constexpr int64_t SPLIT_REDUCE_THREADS = 256;
constexpr int64_t SPLIT_REDUCE_VECTOR = 8;

/// A flex instance: its label and the FwdFlexMfmaSpec fields, with the dataclass defaults
/// where the label leaves a knob out.
struct Instance
{
    Label label;
    /// direct_dgrad_flex_mfma: the strided dgrad in one launch (spec ds=True).
    bool ds = false;
    int64_t bk = 256;
    int64_t splitC = 1;
    int64_t bx = 256;
    int64_t cs = 1;
    bool xcd = false;
    bool kmaj = false;
    bool cTail = false;
    bool wt = false;
    bool h1 = false;
    bool zf = false;
    /// zl: zf's light zero units (0 off): ZL_PX phase pixels per unit after the items.
    int64_t zl = 0;
    bool kTail = false;
    bool flat = false;
    bool xt8 = false;
    bool grp = false;
    bool sw = false;
    /// onchw: the epilogue stores the output NCHW (a stride-1 dgrad through the forward
    /// kernel writes the graph's dX, no dX copy).
    bool onchw = false;
    /// rb: the emitter's register-budget mode (scheduler / lane-base forming); no effect on
    /// the launch geometry.
    int64_t rb = 0;
    /// cold_pf: the emitter's cold-robust load schedule (a third LDS stage, two steps of DMA
    /// look-ahead); no effect on the geometry, the grid or the workspace.
    int64_t coldPf = 0;
    /// spx: the emitter's split-C item order (XCD-local pieces); no effect on the geometry,
    /// the grid or the workspace.
    bool spx = false;
    /// hcw: the emitter's cs 2 counted-wait schedule; no effect on the geometry, the grid or
    /// the workspace.
    bool hcw = false;
    /// pf: the grid is filled to PERSIST blocks; the blocks past the compute blocks
    /// prefetch the weights (no effect on the workspace).
    int64_t pf = 0;
};

/// @p text as a flex instance of the gfx950 engines, or nullopt: a fp16 / bf16 wave64
/// gfx950 label of direct_fwd_flex_mfma (fwd direction) or direct_dgrad_flex_mfma (dgrad
/// direction) whose every knob this header knows.
inline std::optional<Instance> parseInstance(std::string_view text)
{
    auto label = conv_nchw_native::parseLabel(text);
    if(!label || label->waveSize != WAVE_SIZE || label->arch != "gfx950"
       || (label->dtype != "fp16" && label->dtype != "bf16"))
    {
        return std::nullopt;
    }
    Instance instance;
    if(label->direction == "fwd" && label->algorithm == "direct_fwd_flex_mfma")
    {
        instance.ds = false;
    }
    else if(label->direction == "dgrad" && label->algorithm == "direct_dgrad_flex_mfma")
    {
        instance.ds = true;
    }
    else
    {
        return std::nullopt;
    }
    conv_nchw_native::detail::KnobReader read(*label);
    read.integer("bk", instance.bk);
    read.integer("split_c", instance.splitC);
    read.integer("bx", instance.bx);
    read.integer("cs", instance.cs);
    read.flag("xcd", instance.xcd);
    read.flag("kmaj", instance.kmaj);
    read.flag("c_tail", instance.cTail);
    read.flag("wt", instance.wt);
    read.flag("h1", instance.h1);
    read.flag("zf", instance.zf);
    read.integer("zl", instance.zl);
    read.flag("k_tail", instance.kTail);
    read.flag("flat", instance.flat);
    read.flag("xt8", instance.xt8);
    read.flag("grp", instance.grp);
    read.flag("sw", instance.sw);
    read.flag("onchw", instance.onchw);
    read.integer("rb", instance.rb);
    read.integer("cold_pf", instance.coldPf);
    read.flag("spx", instance.spx);
    read.flag("hcw", instance.hcw);
    read.integer("pf", instance.pf);
    if(!read.complete())
    {
        return std::nullopt;
    }
    instance.label = std::move(*label);
    return instance;
}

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
        return floorDiv(h + 2 * padH - (kh - 1) * dilH - 1, stride) + 1;
    }
    int64_t wo() const
    {
        return floorDiv(w + 2 * padW - (kw - 1) * dilW - 1, stride) + 1;
    }
    static int64_t floorDiv(int64_t a, int64_t b)
    {
        const auto q = a / b;
        return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
    }
};

namespace detail
{

inline int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// One axis of ds_phases: per output phase a < st, (taps t, input offset pa).
inline std::vector<std::pair<int64_t, int64_t>> axisPhases(int64_t n, int64_t pad, int64_t st)
{
    std::vector<std::pair<int64_t, int64_t>> out;
    for(int64_t a = 0; a < st; ++a)
    {
        const auto r0 = (a + pad) % st;
        const auto t = (n - r0 + st - 1) / st;
        const auto q = (a + pad - r0) / st;
        out.emplace_back(t, t - 1 - q);
    }
    return out;
}

struct Phases
{
    int64_t sh;
    int64_t sw;
    std::vector<std::pair<int64_t, int64_t>> rows;
    std::vector<std::pair<int64_t, int64_t>> cols;

    /// len(ds_order(spec)): every phase, or (zf) those with taps.
    int64_t order(bool zf) const
    {
        int64_t count = 0;
        for(const auto& r : rows)
        {
            for(const auto& c : cols)
            {
                count += !zf || r.first * c.first > 0;
            }
        }
        return count;
    }
};

inline Phases phases(const Instance& s, const DirectProblem& p)
{
    const auto sh = s.h1 ? 1 : p.stride;
    return Phases{sh, p.stride, axisPhases(p.kh, p.padH, sh), axisPhases(p.kw, p.padW, p.stride)};
}

/// FwdFlexMfmaSpec.workspace_bytes.
inline int64_t workspaceBytes(const Instance& s, const DirectProblem& p, bool ds)
{
    if(s.splitC == 1)
    {
        return 0;
    }
    if(ds)
    {
        return 4 * s.splitC * p.n * p.h * p.w * p.totalC();
    }
    return 4 * s.splitC * p.n * p.ho() * p.wo() * p.totalK();
}

/// The problem rules of fwd_flex_mfma_reason (with ds as given); the rules on the spec
/// alone and the baked capabilities held for the packaged binary at pack time.
inline bool reasonOk(const Instance& s, DirectProblem p, bool ds)
{
    if(ds)
    {
        if(p.stride < 2 || p.dilH != 1 || p.dilW != 1 || p.groups != 1)
        {
            return false;
        }
        if(s.h1 && (p.h != 1 || p.kh != 1 || p.padH != 0))
        {
            return false;
        }
        const auto ph = phases(s, p);
        if(s.zf)
        {
            if(s.splitC != 1 || s.h1 || !s.wt)
            {
                return false;
            }
            if(ph.order(true) != 1 || ph.sh * ph.sw - 1 + ZF_BITS > 31)
            {
                return false;
            }
            if(s.zl != 0 && (s.zl < 0 || s.cs != 1 || s.xcd || s.kTail))
            {
                return false;
            }
            if(p.n * p.h * p.w >= (int64_t{1} << ZF_BITS))
            {
                return false;
            }
            for(const auto* axis : {&ph.rows, &ph.cols})
            {
                for(const auto& [t, pa] : *axis)
                {
                    if(t > 0 && pa < -64)
                    {
                        return false;
                    }
                }
            }
        }
        else
        {
            for(const auto* axis : {&ph.rows, &ph.cols})
            {
                for(const auto& [t, pa] : *axis)
                {
                    if(t < 1 || pa < -64)
                    {
                        return false;
                    }
                }
            }
        }
        if(p.ho() < 1 || p.wo() < 1)
        {
            return false;
        }
        if(2 * p.n * p.h * p.w * p.totalC() > I32_MAX
           || 2 * p.totalK() * p.kh * p.kw * p.totalC() > I32_MAX
           || workspaceBytes(s, p, true) > I32_MAX)
        {
            return false;
        }
        int64_t tr = 0;
        int64_t ts = 0;
        for(const auto& r : ph.rows)
        {
            tr = std::max(tr, r.first);
        }
        for(const auto& c : ph.cols)
        {
            ts = std::max(ts, c.first);
        }
        if(tr * ts > 32)
        {
            return false;
        }
        // The forward over dY the kernel runs.
        p = DirectProblem{p.n, p.ho(), p.wo(), 1, p.kpg, p.cpg, 1, 1, 0, 0, 1, 1, 1};
    }
    const auto totalC = p.totalC();
    if(s.cs == 2 && totalC % CHUNK != 0)
    {
        return false;
    }
    if(s.cs == 4 && (totalC % CHUNK != 0 || totalC < 2 * CHUNK * s.splitC))
    {
        return false;
    }
    // problem_dims_reason
    for(const auto value : {p.n, p.h, p.w, p.groups, p.cpg, p.kpg, p.kh, p.kw})
    {
        if(value < 1)
        {
            return false;
        }
    }
    if(s.grp ? p.groups < 2 : p.groups != 1)
    {
        return false;
    }
    const auto cc = s.grp ? p.cpg : totalC;
    const auto kk = s.grp ? p.kpg : p.totalK();
    if(p.stride < 1 || p.dilH < 1 || p.dilW < 1 || p.padW < 0)
    {
        return false;
    }
    if(s.flat)
    {
        if(totalC % 8 != 0 || totalC % CHUNK == 0
           || s.splitC > ceilDiv(p.kh * p.kw * totalC, CHUNK))
        {
            return false;
        }
    }
    else if(s.cTail)
    {
        if(cc % 8 != 0 || cc % CHUNK == 0)
        {
            return false;
        }
    }
    else if(cc % CHUNK != 0)
    {
        return false;
    }
    if(s.kTail ? kk % 8 == 0 : kk % 8 != 0)
    {
        return false;
    }
    if(s.splitC < 1 || (!s.flat && s.splitC > ceilDiv(cc, CHUNK)))
    {
        return false;
    }
    if(p.kh * p.kw > 32 || p.ho() < 1 || p.wo() < 1)
    {
        return false;
    }
    const auto nx = p.n * p.ho() * p.wo();
    if(2 * p.n * p.h * p.w * totalC > I32_MAX || 2 * nx * p.totalK() > I32_MAX
       || 2 * p.totalK() * p.kh * p.kw * totalC > I32_MAX
       || (s.splitC > 1 && 4 * nx * p.totalK() > I32_MAX))
    {
        return false;
    }
    return workspaceBytes(s, p, false) <= I32_MAX;
}

/// identity_supports_problem's baked capabilities (filter, padding, stride, dilation,
/// channels per group; one stride for both axes).
inline bool capsServe(const Label& label, const DirectProblem& p)
{
    const auto& c = label.caps;
    return c.kh == p.kh && c.kw == p.kw && c.strideH == p.stride && c.strideW == p.stride
           && c.dilH == p.dilH && c.dilW == p.dilW && c.padH == p.padH && c.padW == p.padW
           && (c.cpg == 0 || c.cpg == p.cpg) && (c.kpg == 0 || c.kpg == p.kpg);
}

/// FwdFlexMfmaSpec.items().
inline int64_t items(const Instance& s, const DirectProblem& p, bool ds)
{
    if(ds)
    {
        const auto ph = phases(s, p);
        const auto nxp = p.n * ceilDiv(p.h, ph.sh) * ceilDiv(p.w, ph.sw);
        return ph.order(s.zf) * ceilDiv(nxp, s.bx) * ceilDiv(p.totalC(), s.bk) * s.splitC;
    }
    return ceilDiv(p.n * p.ho() * p.wo(), s.bx) * p.groups * ceilDiv(p.kpg, s.bk) * s.splitC;
}

} // namespace detail

/// Which ABI the conv launch takes (conv_direct_arg_names(direction=...)).
enum class Abi
{
    FWD,
    DGRAD,
};

/// The kernel's launch on a problem (and the split-C fold of a forward instance).
struct Plan
{
    Abi abi = Abi::FWD;
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = THREADS;
    /// The 14 i32 values after (A*, B*, D*, A_bytes, B_bytes, D_bytes):
    /// ConvArgs.from_problem(problem, direction).to_launch_values(..)[6:].
    std::array<int32_t, 14> kernargs{};
    /// The fold (direct_split_reduce over the same problem, forward ABI and kernargs) when
    /// split_c > 1.
    std::optional<std::array<int64_t, 3>> reduceGrid = std::nullopt;
    /// The fold's kernargs (forward ABI over the fold problem: the conv's own for a
    /// forward plan, a 1x1 problem of dX's extents for the strided dgrad).
    std::array<int32_t, 14> reduceKernargs{};
    /// The fp32 slabs of a split-C instance (FwdFlexMfmaSpec.workspace_bytes).
    int64_t workspaceBytes = 0;
    /// A dgrad instance without wt: the runtime-channel filter transpose launched first
    /// (direct_dgrad_transpose_rtc, tiled), W into the flipped C/K-swapped filter of
    /// transposeBytes the kernel reads; its two i32 arguments are the dgrad's cpg and kpg.
    std::optional<std::array<int64_t, 3>> transposeGrid = std::nullopt;
    int64_t transposeBlock = 256;
    std::array<int32_t, 2> transposeArgs{};
    int64_t transposeBytes = 0;
};

/// The forward problem of a graph (hipDNN terms: totals over the groups; dgrad: H / W are
/// dX's), as DirectConvProblem holds it, or nullopt for two strides.
inline std::optional<DirectProblem> directProblem(conv_nchw_native::Problem p)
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

namespace detail
{

inline std::array<int32_t, 14> fwdKernargs(const DirectProblem& p)
{
    const auto v = conv_nchw_native::directKernargs(
        p.n, p.h, p.w, p.ho(), p.wo(), p.groups, p.totalC(), p.totalK());
    return v;
}

inline std::optional<Plan> forwardOn(const Instance& s, const DirectProblem& p)
{
    if(!capsServe(s.label, p) || !reasonOk(s, p, false))
    {
        return std::nullopt;
    }
    Plan plan;
    plan.abi = Abi::FWD;
    plan.grid = {s.pf != 0 ? PERSIST : std::min(items(s, p, false), PERSIST), 1, 1};
    plan.kernargs = fwdKernargs(p);
    plan.reduceKernargs = plan.kernargs;
    if(s.splitC > 1)
    {
        const auto outputs = p.n * p.ho() * p.wo() * p.totalK();
        plan.reduceGrid
            = std::array<int64_t, 3>{ceilDiv(outputs, SPLIT_REDUCE_THREADS * SPLIT_REDUCE_VECTOR), 1, 1};
        plan.workspaceBytes = workspaceBytes(s, p, false);
    }
    return plan;
}

} // namespace detail

/// The forward plan of a forward-direction instance (no ds, no wt) on @p problem.
inline std::optional<Plan> fwdPlan(const Instance& s, const conv_nchw_native::Problem& problem)
{
    const auto p = directProblem(problem);
    if(s.ds || s.wt || !p)
    {
        return std::nullopt;
    }
    return detail::forwardOn(s, *p);
}

namespace detail
{

/// The filter transpose a dgrad instance without wt launches first (direct_dgrad_transpose_rtc
/// with the tiled knob: 64 x 64 (k, c) tiles of one tap per block of 256).
inline void addTranspose(Plan& plan, const DirectProblem& p)
{
    plan.transposeGrid
        = std::array<int64_t, 3>{p.groups * p.kh * p.kw, ceilDiv(p.kpg, 64), ceilDiv(p.cpg, 64)};
    plan.transposeBlock = 256;
    plan.transposeArgs = {static_cast<int32_t>(p.cpg), static_cast<int32_t>(p.kpg)};
    plan.transposeBytes = 2 * p.totalC() * p.kh * p.kw * p.kpg;
}

} // namespace detail

/// The dgrad plan of an instance on the dgrad of forward @p problem: the strided dgrad of
/// a ds instance (_dgrad_flex_plan), or the stride-1 dgrad as a forward over dY of a
/// forward instance (dgrad_via_fwd_plans); without wt the filter transpose runs first,
/// with split_c > 1 the fold last. @p prepFlip: the caller makes the flipped filter itself
/// (a merged prep launch, groups 1), so a forward instance without wt launches no transpose.
inline std::optional<Plan> dgradPlan(const Instance& s,
                                     const conv_nchw_native::Problem& problem,
                                     bool prepFlip = false)
{
    const auto p = directProblem(problem);
    if(!p)
    {
        return std::nullopt;
    }
    if(s.ds)
    {
        if(!detail::capsServe(s.label, *p) || !detail::reasonOk(s, *p, true))
        {
            return std::nullopt;
        }
        Plan plan;
        plan.abi = Abi::DGRAD;
        auto blocks = detail::items(s, *p, true);
        if(s.zl != 0)
        {
            // FwdFlexMfmaSpec.grid(): the light zero units after the items
            const auto ph = detail::phases(s, *p);
            const auto nxp = p->n * detail::ceilDiv(p->h, ph.sh) * detail::ceilDiv(p->w, ph.sw);
            blocks += detail::ceilDiv(nxp, ZL_PX);
        }
        plan.grid = {std::min(blocks, PERSIST), 1, 1};
        const auto ho = p->ho();
        const auto wo = p->wo();
        const auto c = p->totalC();
        const auto k = p->totalK();
        const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
        plan.kernargs = {i32(p->n),
                         i32(p->h),
                         i32(p->w),
                         i32(ho),
                         i32(wo),
                         i32(p->groups),
                         i32(c),
                         i32(k),
                         i32(ho * wo * k),
                         i32(wo * k),
                         i32(k),
                         i32(p->h * p->w * c),
                         i32(p->w * c),
                         i32(c)};
        if(!s.wt)
        {
            detail::addTranspose(plan, *p);
        }
        if(s.splitC > 1)
        {
            // the fold over a 1x1 problem of dX's extents (fp in _dgrad_flex_plan)
            const DirectProblem fp{p->n, p->h, p->w, 1, c, c, 1, 1, 0, 0, 1, 1, 1};
            plan.reduceGrid = std::array<int64_t, 3>{
                detail::ceilDiv(p->n * p->h * p->w * c, SPLIT_REDUCE_THREADS * SPLIT_REDUCE_VECTOR),
                1,
                1};
            plan.reduceKernargs = detail::fwdKernargs(fp);
            plan.workspaceBytes = detail::workspaceBytes(s, *p, true);
        }
        return plan;
    }
    if(p->stride != 1)
    {
        return std::nullopt;
    }
    // dgrad_4c_transposed_problem: H = Ho, W = Wo, cpg' = kpg, kpg' = cpg, the flipped
    // padding dil (KH - 1) - PAD per axis.
    const DirectProblem t{p->n,
                          p->ho(),
                          p->wo(),
                          p->groups,
                          p->kpg,
                          p->cpg,
                          p->kh,
                          p->kw,
                          p->dilH * (p->kh - 1) - p->padH,
                          p->dilW * (p->kw - 1) - p->padW,
                          1,
                          p->dilH,
                          p->dilW};
    if(t.padH < 0 || t.padW < 0 || p->ho() < 1 || p->wo() < 1)
    {
        return std::nullopt;
    }
    // dgrad_via_fwd_plans takes the tiled transpose only on channel counts of 8s (the
    // engine ships no other)
    if(prepFlip && (s.wt || s.splitC != 1 || p->groups != 1))
    {
        return std::nullopt;
    }
    if(!s.wt && !prepFlip && (p->cpg % 8 != 0 || p->kpg % 8 != 0))
    {
        return std::nullopt;
    }
    auto plan = detail::forwardOn(s, t);
    if(plan && !s.wt && !prepFlip)
    {
        detail::addTranspose(*plan, *p);
    }
    return plan;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_flex
