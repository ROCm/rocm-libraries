// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"

/// @file ConvNchwNativeDgradGeometry.hpp
/// The native-NCHW dgrad instances of hipkernel:Gfx950ConvDgradAot: rocKE's direct_nchw_*
/// backward-data kernels (rocke/library/kernels/common/conv_direct_nchw_dgrad.py,
/// conv_direct_nchw_dw_bwd.py, conv_direct_nchw_patch.py), the stride-1 dgrad through the
/// native forward (direct_nchw_dgrad_fprop, the fused Winograd F(2,3) with flip) and the
/// 1x1 stride-2 dgrad as a 1x1 forward plus a scatter ("dpw:" instances). dY is read and
/// dX written in NCHW as the graph holds them; only the filter is staged per call, into
/// the dgrad's [C][KH][KW][K] repack (repack_weights_cyxk: per group
/// [G*cpg][KH][KW][kpg], K zero-padded where the binary needs it) through the engine's
/// NCHW transpose.
///
/// The problem is the forward one (Problem: H, W are dX's extents). Every family restates
/// the rules rocKE's plan_for (benchmarks/common/direct_kernel_sweep.py) applies on it --
/// identity_supports_problem, direct_spec_for_problem (the spec's validate() on the
/// problem) and the launch -- as ConvNchwNativeGeometry.hpp does for the forward. Rules
/// that read only the spec and the baked capabilities hold for every packaged binary.
/// tools/nchw_native_harness proves this header equal to the Python over the corpus.
///
/// Pure C++ (no HIP), so the harness compiles it alone.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
{

/// The native dgrad families this header launches.
enum class DgradFamily
{
    DENSE, // direct_nchw_dgrad (incl. grouped, c_tail, c_mask, w_tail, row_bands, tap_gemm)
    FPROP, // direct_nchw_dgrad_fprop: the native forward over the transposed problem
    DEPTHWISE, // direct_nchw_dw_dgrad
    WINO23, // fwd-direct_nchw_wino23 with flip (fused filter transform, fp16)
    PATCH, // direct_nchw_patch_dgrad
    PW, // "dpw:": the 1x1 stride-1 forward over the flat dY, then direct_nchw_scatter2
};

/// How a native dgrad kernel reads the filter: as the graph holds it (KCYX), or repacked
/// per call into [G*cpg][KH][KW][kpg] with kpg zero-padded to a multiple of kAlign
/// (repack_weights_cyxk(W, k_align, groups)).
enum class DgradWeightLayout
{
    KCYX,
    CYXK,
};

/// A native dgrad instance: its label and the spec fields its launch reads, with the
/// dataclass defaults where the label leaves a knob out. FPROP, WINO23, DEPTHWISE and PW
/// keep their launch fields in @c fwd (the forward family they run).
struct DgradInstance
{
    DgradFamily family = DgradFamily::DENSE;
    Label label;
    bool bf16 = false;
    // DirectNchwDgradSpec
    int64_t tileI = 8;
    int64_t tileJ = 32;
    int64_t tileC = 64;
    int64_t ck = 32;
    int64_t wavesM = 2;
    int64_t wavesN = 2;
    int64_t tapGemm = 0;
    int64_t tgNg = 0;
    int64_t tgKchunks = 1;
    bool grouped = false;
    bool cMask = false;
    bool cTail = false;
    bool wTail = false;
    /// w_kcyx: the kernel reads the graph's KCYX filter (no per-call repack).
    bool wKcyx = false;
    // DirectNchwPatchDgradSpec
    int64_t tm = 2;
    int64_t tn = 2;
    /// The forward instance an FPROP / WINO23 / DEPTHWISE / PW instance runs.
    FwdInstance fwd;

    /// spec.weight_k_align (DirectNchwDgradSpec), or for the families through the forward
    /// kernel its weight_c_align (the transposed problem's C is the dgrad's K).
    int64_t weightKAlign() const
    {
        switch(family)
        {
        case DgradFamily::DENSE:
            return cMask ? ALIGN : 1;
        case DgradFamily::FPROP:
        case DgradFamily::PW:
            return fwd.weightCAlign();
        default:
            return 1;
        }
    }
    DgradWeightLayout weightLayout() const
    {
        return family == DgradFamily::DEPTHWISE || family == DgradFamily::WINO23
                       || (family == DgradFamily::DENSE && wKcyx)
                       || (family == DgradFamily::FPROP && fwd.wKcyx)
                   ? DgradWeightLayout::KCYX
                   : DgradWeightLayout::CYXK;
    }
};

namespace detail
{

/// @p text with its leading "<direction>-<algorithm>" replaced by "fwd-<algorithm>", so a
/// dgrad label of a family whose spec is a forward one parses as that forward label.
inline std::string asForwardLabel(std::string_view text, std::string_view algorithm)
{
    const auto first = text.find('-');
    const auto second = first == std::string_view::npos ? first : text.find('-', first + 1);
    if(second == std::string_view::npos)
    {
        return {};
    }
    return "fwd-" + std::string(algorithm) + std::string(text.substr(second));
}

/// @p text without its "-<knob>" token ("-flip=true").
inline std::string withoutToken(std::string_view text, std::string_view token)
{
    const auto at = text.find(token);
    if(at == std::string_view::npos)
    {
        return std::string(text);
    }
    return std::string(text.substr(0, at)) + std::string(text.substr(at + token.size()));
}

} // namespace detail

/// The native dgrad instance @p instanceId names, or nullopt when it is not one this header
/// launches (or holds a knob its family's spec does not take).
inline std::optional<DgradInstance> parseDgradInstance(std::string_view instanceId)
{
    DgradInstance instance;
    if(instanceId.substr(0, 4) == "dpw:")
    {
        // The label's own 1x1 stride-1 forward kernel of runtime channels.
        auto fwd = parseFwdInstance(instanceId.substr(4));
        if(!fwd || fwd->family != FwdFamily::DENSE || fwd->recipe != FwdRecipe::DIRECT)
        {
            return std::nullopt;
        }
        const auto& c = fwd->label.caps;
        if(c.kh != 1 || c.kw != 1 || c.strideH != 1 || c.strideW != 1 || c.padH != 0
           || c.padW != 0 || c.cpg != 0 || c.kpg != 0 || fwd->splitC != 1)
        {
            return std::nullopt;
        }
        instance.family = DgradFamily::PW;
        instance.bf16 = fwd->bf16;
        instance.label = fwd->label;
        instance.fwd = std::move(*fwd);
        return instance;
    }
    auto label = parseLabel(instanceId);
    if(!label || label->waveSize != WAVE_SIZE || (label->dtype != "fp16" && label->dtype != "bf16"))
    {
        return std::nullopt;
    }
    instance.bf16 = label->dtype == "bf16";
    if(label->direction == "fwd" && label->algorithm == "direct_nchw_wino23")
    {
        // The stride-1 dgrad through the fused Winograd forward: flip reads the dgrad's W.
        const auto it = label->knobs.find("flip");
        if(it == label->knobs.end() || it->second != "true")
        {
            return std::nullopt;
        }
        auto fwd = parseFwdInstance(detail::withoutToken(instanceId, "-flip=true"));
        if(!fwd || fwd->family != FwdFamily::WINO23)
        {
            return std::nullopt;
        }
        instance.family = DgradFamily::WINO23;
        instance.fwd = std::move(*fwd);
        instance.label = std::move(*label);
        return instance;
    }
    if(label->direction != "dgrad")
    {
        return std::nullopt;
    }
    if(label->algorithm == "direct_nchw_dgrad_fprop" || label->algorithm == "direct_nchw_dw_dgrad")
    {
        // DirectNchwFwdSpec (w_flip) / DirectNchwDwDgradSpec: the forward specs' knobs.
        const bool fprop = label->algorithm == "direct_nchw_dgrad_fprop";
        auto fwd = parseFwdInstance(
            detail::asForwardLabel(instanceId, fprop ? "direct_nchw_fwd" : "direct_nchw_dw_fwd"));
        if(!fwd || fwd->recipe != FwdRecipe::DIRECT
           || fwd->family != (fprop ? FwdFamily::DENSE : FwdFamily::DEPTHWISE))
        {
            return std::nullopt;
        }
        // w_flip: no small-K forward.
        if(fprop && fwd->smallk)
        {
            return std::nullopt;
        }
        instance.family = fprop ? DgradFamily::FPROP : DgradFamily::DEPTHWISE;
        instance.fwd = std::move(*fwd);
        instance.label = std::move(*label);
        return instance;
    }
    detail::KnobReader read(*label);
    if(label->algorithm == "direct_nchw_dgrad")
    {
        instance.family = DgradFamily::DENSE;
        read.integer("tile_i", instance.tileI);
        read.integer("tile_j", instance.tileJ);
        read.integer("tile_c", instance.tileC);
        read.integer("ck", instance.ck);
        read.integer("waves_m", instance.wavesM);
        read.integer("waves_n", instance.wavesN);
        read.integer("tap_gemm", instance.tapGemm);
        read.integer("tg_ng", instance.tgNg);
        read.integer("tg_kchunks", instance.tgKchunks);
        read.flag("grouped", instance.grouped);
        read.flag("c_mask", instance.cMask);
        read.flag("c_tail", instance.cTail);
        read.flag("w_tail", instance.wTail);
        read.flag("w_kcyx", instance.wKcyx);
        for(const auto* name : {"atom", "lds_pad", "stage_group", "row_bands"})
        {
            read.compileOnly(name);
        }
        if(!detail::atomShape(read.text("atom", "32x32x16")))
        {
            return std::nullopt;
        }
    }
    else if(label->algorithm == "direct_nchw_patch_dgrad")
    {
        instance.family = DgradFamily::PATCH;
        read.integer("tm", instance.tm);
        read.integer("tn", instance.tn);
        read.integer("waves_m", instance.wavesM);
        read.integer("waves_n", instance.wavesN);
        read.compileOnly("ku");
    }
    else
    {
        return std::nullopt;
    }
    if(!read.complete())
    {
        return std::nullopt;
    }
    instance.label = std::move(*label);
    return instance;
}

/// The scatter launch of a dpw: instance (ScatterSpec, scatter_values in
/// conv_direct_nchw_phase.py): dXs [N][C][Ho*Wo] from the workspace into dX, the even
/// (h, w) of dX from dXs, every other element zero; its kernargs after Xs and dX.
struct ScatterPlan
{
    Launch launch;
    /// n, H, W2, Ho, Wo, mW2, sW2, mH, sH.
    std::array<int32_t, 9> args{};
    int64_t xsBytes = 0;
};

/// The kernarg names of direct_nchw_scatter2 after Xs and dX (scatter_signature).
constexpr std::array<std::string_view, 9> SCATTER_KERNARG_NAMES{
    "n", "H", "W2", "Ho", "Wo", "mW2", "sW2", "mH", "sH"};
/// ScatterSpec: 256 threads, 8 column pairs each.
constexpr int64_t SCATTER_THREADS = 256;
constexpr int64_t SCATTER_PAIRS = 8;

/// The launches of a native dgrad instance on one problem: its kernel (forward ABI, A =
/// dY, B = the filter as it reads it, D = dX; an FPROP / WINO23 kernel over the transposed
/// problem), a split-C FPROP's fold (through the fp32 workspace of splitWorkspaceBytes),
/// or a dpw: instance's scatter (the kernel writes dXs at the start of the workspace).
struct DgradPlan
{
    Launch conv;
    DirectKernargs convArgs{};
    /// A_bytes, B_bytes, D_bytes of the conv launch: dY, the filter as the kernel reads it
    /// (weightBytes), dX -- or the split-C workspace / dXs in place of dX.
    std::array<int64_t, 3> convBytes{};
    std::optional<Launch> reduce;
    DirectKernargs reduceArgs{};
    std::array<int64_t, 3> reduceBytes{};
    int64_t splitWorkspaceBytes = 0;
    std::optional<ScatterPlan> scatter;
    DgradWeightLayout weightLayout = DgradWeightLayout::KCYX;
    int64_t weightKAlign = 1;
    /// Bytes of the filter the kernel reads (CYXK with K per group padded to weightKAlign).
    int64_t weightBytes = 0;
    /// Bytes of the graph's dY, W and dX (what the launch must not see overlap).
    std::array<int64_t, 3> graphBytes{};
};

namespace detail
{

/// dgrad_4c_transposed_problem: the forward problem a stride-1 dgrad runs (dY in, dX
/// out): H = Ho, W = Wo, C and K swapped, the flipped padding dil*(KH-1)-PAD per axis
/// (negative when the padding exceeds the filter; every family refuses that).
inline Problem dgradTransposed(const Problem& p)
{
    return Problem{p.n,
                   p.k,
                   p.c,
                   p.ho(),
                   p.wo(),
                   p.kh,
                   p.kw,
                   p.strideH,
                   p.strideW,
                   p.dilH * (p.kh - 1) - p.padH,
                   p.dilW * (p.kw - 1) - p.padW,
                   p.dilH,
                   p.dilW,
                   p.groups};
}

/// The capabilities of a label as seen by the transposed problem.
inline Caps transposedCaps(const Caps& c)
{
    return Caps{c.kh,
                c.kw,
                c.dilH * (c.kh - 1) - c.padH,
                c.dilW * (c.kw - 1) - c.padW,
                c.strideH,
                c.strideW,
                c.dilH,
                c.dilW,
                c.kpg,
                c.cpg};
}

/// DirectNchwDgradSpec.validate() (and tapgemm_reason) on the problem: the rules that read
/// its extents and channel counts.
inline bool dgradServes(const DgradInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    const auto cpg = p.cpg();
    const auto kpg = p.kpg();
    if(s.grouped)
    {
        if(p.groups < 2 || cpg < 2 || kpg < 2)
        {
            return false;
        }
    }
    else if(p.groups != 1)
    {
        return false;
    }
    const auto big = std::max({ELEMENT_BYTES * p.n * p.k * ho * wo,
                               ELEMENT_BYTES * p.c * p.k * p.kh * p.kw,
                               ELEMENT_BYTES * p.n * p.c * p.h * p.w});
    const bool fits = big + ELEMENT_BYTES * s.ck * ho * wo <= OOB_BASE;
    if(s.tapGemm != 0)
    {
        // tapgemm_reason: C baked as tap_gemm, K % ck (K == ck * tg_kchunks for the
        // column-group form), Wo % 8 and an even W unless w_tail.
        if(cpg != s.tapGemm || kpg % s.ck != 0)
        {
            return false;
        }
        if(s.tgNg != 0 && kpg != s.ck * s.tgKchunks)
        {
            return false;
        }
        if(s.wTail ? wo % ALIGN == 0 : (wo % ALIGN != 0 || p.w % 2 != 0))
        {
            return false;
        }
        return fits;
    }
    if(s.cMask)
    {
        if(kpg % ALIGN == 0)
        {
            return false;
        }
    }
    else if(s.cTail)
    {
        if(kpg % s.ck == 0 || kpg % ALIGN != 0)
        {
            return false;
        }
    }
    else if(kpg % s.ck != 0)
    {
        return false;
    }
    if(s.wTail ? wo % ALIGN == 0 : wo % ALIGN != 0)
    {
        return false;
    }
    return fits;
}

inline Launch dgradLaunch(const DgradInstance& s, const Problem& p)
{
    // DirectNchwDgradSpec.grid / threads_per_block over the stride-phase grid.
    const auto hp = ceilDiv(p.h, p.strideH);
    const auto wp = ceilDiv(p.w, p.strideH);
    const auto cTiles = s.grouped ? p.groups * ceilDiv(p.cpg(), s.tileC)
                        : s.tapGemm != 0 ? 1
                                         : ceilDiv(p.c, s.tileC);
    Launch launch;
    launch.grid[0] = ceilDiv(wp, s.tileJ) * ceilDiv(hp, s.tileI) * p.n * cTiles;
    launch.block = s.wavesM * s.wavesN * WAVE_SIZE;
    return launch;
}

/// DirectNchwPatchDgradSpec.validate() on the problem, and its grid (patch_row_step: a 1-D
/// row, H == KH == 1 without row padding, takes the row stride 1).
inline std::optional<Launch> patchDgradLaunch(const DgradInstance& s, const Problem& p,
                                              int64_t ho, int64_t wo)
{
    constexpr int64_t ATOM = 32;
    constexpr int64_t FRAG = 4;
    const auto rowStep = p.kh == 1 && p.h == 1 && p.padH == 0 ? 1 : p.strideH;
    const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                               ELEMENT_BYTES * p.c * p.k * p.kh * p.kw,
                               ELEMENT_BYTES * p.n * p.k * ho * wo});
    if(p.groups != 1 || big >= OOB_BASE || p.w % FRAG != 0 || p.kh % rowStep != 0
       || (p.kh / rowStep != 1 && p.kh / rowStep != 2) || p.kpg() % ALIGN != 0)
    {
        return std::nullopt;
    }
    const auto hq = ceilDiv(p.h + p.padH, rowStep);
    const auto wq = ceilDiv(p.w + p.padW, p.strideW);
    const auto m = p.c * rowStep * p.strideW;
    const auto n = p.n * hq * wq;
    Launch launch;
    launch.grid[0]
        = ceilDiv(m, s.wavesM * s.tm * ATOM) * ceilDiv(n, s.wavesN * s.tn * ATOM);
    launch.block = s.wavesM * s.wavesN * WAVE_SIZE;
    return launch;
}

/// The FwdPlan of a forward kernel as a DgradPlan (same launches and byte counts).
inline DgradPlan fromForward(const FwdPlan& f)
{
    DgradPlan plan;
    plan.conv = f.conv;
    plan.convArgs = f.convArgs;
    plan.convBytes = f.convBytes;
    plan.reduce = f.reduce;
    plan.reduceArgs = f.reduceArgs;
    plan.reduceBytes = f.reduceBytes;
    plan.splitWorkspaceBytes = f.splitWorkspaceBytes;
    plan.weightBytes = f.weightBytes;
    plan.graphBytes = f.graphBytes;
    return plan;
}

/// A 1-D row (H == KH == 1, no row padding) has one output row whatever its row stride,
/// so it runs at its column stride: the hipDNN graph of an audio layer holds stride
/// (1, S), rocKE's problem (one stride) S (patch_row_step's case).
inline Problem foldRowStride(Problem p)
{
    if(p.h == 1 && p.kh == 1 && p.padH == 0)
    {
        p.strideH = p.strideW;
    }
    return p;
}

inline bool validProblem(const Problem& p)
{
    return p.n >= 1 && p.c >= 1 && p.k >= 1 && p.h >= 1 && p.w >= 1 && p.groups >= 1
           && p.c % p.groups == 0 && p.k % p.groups == 0 && p.strideH >= 1 && p.strideW >= 1
           && p.dilH >= 1 && p.dilW >= 1 && p.padH >= 0 && p.padW >= 0;
}

} // namespace detail

/// The dpw: plan (run_ps_dgrad.py in the nm3 kit): pw_s2_dgrad_reason(p) holds -- groups
/// 1, no dilation, 1x1, no padding, stride 2, an even W -- the label's kernel serves the
/// flat forward problem N x K x 1 x (Ho*Wo) -> C (pw_s2_dgrad_problem), and dX fits the
/// i32 offsets (the engine's rule).
inline std::optional<DgradPlan> pwDgradPlan(const DgradInstance& instance, const Problem& graph)
{
    using namespace detail;
    const auto p = foldRowStride(graph);
    if(!validProblem(p) || p.groups != 1 || p.dilH != 1 || p.dilW != 1 || p.kh != 1
       || p.kw != 1 || p.padH != 0 || p.padW != 0 || p.strideH != 2 || p.strideW != 2
       || p.w % 2 != 0)
    {
        return std::nullopt;
    }
    const auto ho = p.ho();
    const auto wo = p.wo();
    const Problem flat{p.n, p.k, p.c, 1, ho * wo, 1, 1, 1, 1, 0, 0, 1, 1, 1};
    const auto forward = directFwdPlan(instance.fwd, flat);
    const auto mW2 = conv_aot::magicDivision(p.w / 2);
    const auto mH = conv_aot::magicDivision(p.h);
    const auto dxBytes = ELEMENT_BYTES * p.n * p.c * p.h * p.w;
    if(!forward || forward->reduce || !mW2 || !mH || dxBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    auto plan = fromForward(*forward);
    ScatterPlan scatter;
    const auto pairs = p.n * p.c * p.h * p.w / 2;
    scatter.launch.grid[0] = ceilDiv(pairs, SCATTER_THREADS * SCATTER_PAIRS);
    scatter.launch.block = SCATTER_THREADS;
    scatter.xsBytes = forward->convBytes[2];
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    scatter.args = {i32(pairs),
                    i32(p.h),
                    i32(p.w / 2),
                    i32(ho),
                    i32(wo),
                    mW2->multiplier,
                    mW2->shift,
                    mH->multiplier,
                    mH->shift};
    if(!launchFits(scatter.launch))
    {
        return std::nullopt;
    }
    plan.scatter = scatter;
    plan.weightLayout = DgradWeightLayout::CYXK;
    plan.weightKAlign = instance.weightKAlign();
    plan.graphBytes = {ELEMENT_BYTES * p.n * p.k * ho * wo,
                       ELEMENT_BYTES * p.k * p.c,
                       dxBytes};
    return plan;
}

/// The plan of @p instance on the forward problem @p graph, or nullopt where rocKE's plan_for
/// refuses the binary (and where its launch would leave the i32 ABI or the hardware grid).
inline std::optional<DgradPlan> dgradPlan(const DgradInstance& instance, const Problem& graph)
{
    using namespace detail;
    if(instance.family == DgradFamily::PW)
    {
        return pwDgradPlan(instance, graph);
    }
    const auto p = foldRowStride(graph);
    if(!validProblem(p) || !capsServe(instance.family == DgradFamily::WINO23
                                          ? transposedCaps(instance.fwd.label.caps)
                                          : instance.label.caps,
                                      p))
    {
        return std::nullopt;
    }
    const auto ho = p.ho();
    const auto wo = p.wo();
    if(ho < 1 || wo < 1)
    {
        return std::nullopt;
    }
    if(instance.family == DgradFamily::FPROP || instance.family == DgradFamily::WINO23)
    {
        // The forward of dY over the transposed problem: the fprop binary's caps are the
        // dgrad's (transposed here), the Winograd label's the transposed problem's own.
        const auto transposed = dgradTransposed(p);
        if(transposed.padH < 0 || transposed.padW < 0)
        {
            return std::nullopt;
        }
        auto forward = instance.fwd;
        if(instance.family == DgradFamily::FPROP)
        {
            forward.label.caps = transposedCaps(instance.label.caps);
        }
        const auto f = directFwdPlan(forward, transposed);
        if(!f)
        {
            return std::nullopt;
        }
        // w_kcyx with w_flip: 16-byte aligned W rows (K' * KH * KW % 8 of the pass).
        if(instance.family == DgradFamily::FPROP && instance.fwd.wKcyx
           && (transposed.kpg() * transposed.kh * transposed.kw) % ALIGN != 0)
        {
            return std::nullopt;
        }
        auto plan = fromForward(*f);
        plan.weightLayout = instance.weightLayout();
        plan.weightKAlign = instance.weightKAlign();
        return plan;
    }
    DgradPlan plan;
    plan.weightLayout = instance.weightLayout();
    plan.weightKAlign = instance.weightKAlign();
    const auto taps = p.kh * p.kw;
    const auto paddedKpg = ceilDiv(p.kpg(), plan.weightKAlign) * plan.weightKAlign;
    plan.weightBytes = ELEMENT_BYTES * p.groups * p.cpg() * taps * paddedKpg;
    const auto dyBytes = ELEMENT_BYTES * p.n * p.k * ho * wo;
    const auto dxBytes = ELEMENT_BYTES * p.n * p.c * p.h * p.w;
    switch(instance.family)
    {
    case DgradFamily::DENSE:
        // w_kcyx: 16-byte aligned W rows (C * KH * KW % 8).
        if(instance.wKcyx && (p.cpg() * taps) % ALIGN != 0)
        {
            return std::nullopt;
        }
        if(!dgradServes(instance, p, ho, wo))
        {
            return std::nullopt;
        }
        plan.conv = dgradLaunch(instance, p);
        break;
    case DgradFamily::DEPTHWISE:
    {
        // DirectNchwDwDgradSpec: the depthwise forward's rules and launch over dX's
        // extents (out_hw = H x W).
        if(!depthwiseServes(p, ho, wo, taps))
        {
            return std::nullopt;
        }
        plan.conv = depthwiseLaunch(instance.fwd, p, p.h, p.w);
        break;
    }
    case DgradFamily::PATCH:
    {
        const auto launch = patchDgradLaunch(instance, p, ho, wo);
        if(!launch)
        {
            return std::nullopt;
        }
        plan.conv = *launch;
        break;
    }
    default:
        return std::nullopt;
    }
    if(!launchFits(plan.conv) || dyBytes > OOB_BASE || dxBytes > OOB_BASE
       || plan.weightBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    plan.convArgs = directKernargs(p.n, p.h, p.w, ho, wo, p.groups, p.c, p.k);
    plan.convBytes = {dyBytes, plan.weightBytes, dxBytes};
    plan.graphBytes = {dyBytes, ELEMENT_BYTES * p.k * p.cpg() * taps, dxBytes};
    return plan;
}

/// The staging of @p plan's filter on @p problem, after the kernel's own region (a dpw:
/// plan's dXs, or a split-C plan's partial sums): the graph's W [G][kpg][cpg*KH*KW] is
/// transposed per group into [G][cpg*KH*KW][kpg] (one batched transpose; nothing to do
/// when either extent is 1), and for a padded binary copied into rows of the padded kpg.
inline WeightStaging dgradWeightStaging(const DgradPlan& plan, const Problem& p)
{
    WeightStaging staging;
    const auto base = plan.scatter ? plan.scatter->xsBytes : plan.splitWorkspaceBytes;
    staging.workspaceBytes = base;
    if(plan.weightLayout != DgradWeightLayout::CYXK)
    {
        return staging;
    }
    const auto columns = p.cpg() * p.kh * p.kw;
    staging.transpose = p.kpg() > 1 && columns > 1;
    staging.pad = p.kpg() % plan.weightKAlign != 0;
    if(!staging.transpose && !staging.pad)
    {
        return staging; // The graph's filter is its CYXK repack already.
    }
    staging.staged = true;
    staging.batch = p.groups;
    staging.rows = p.kpg();
    staging.cols = columns;
    staging.kernelOffset = alignStaging(base);
    auto end = staging.kernelOffset + plan.weightBytes;
    staging.transposeBytes = ELEMENT_BYTES * p.k * columns;
    if(staging.pad && staging.transpose)
    {
        staging.transposeOffset = alignStaging(end);
        end = staging.transposeOffset + staging.transposeBytes;
    }
    else
    {
        staging.transposeOffset = staging.kernelOffset;
    }
    staging.workspaceBytes = end;
    return staging;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
