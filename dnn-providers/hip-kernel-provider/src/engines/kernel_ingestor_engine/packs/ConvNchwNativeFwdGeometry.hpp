// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"

/// @file ConvNchwNativeFwdGeometry.hpp
/// Native-NCHW direct conv forward instances of the gfx950/gfx942 conv AOT engines:
/// rocKE's direct_nchw_* kernels (rocke/library/kernels/common/conv_direct_nchw_*.py),
/// which read X and write Y in NCHW as the graph holds them. Only the filter is staged per
/// call (KCYX to KRSC through the engines' NCHW transposes, zero-padded where a c_mask
/// binary needs it).
///
/// The label layer (ConvNchwNativeGeometry.hpp) parses the instance's rocKE label; this
/// header restates, per forward family, the rules rocKE's plan_for
/// (benchmarks/common/direct_kernel_sweep.py) applies on the real problem:
/// identity_supports_problem, direct_spec_for_problem (the spec's validate() on the
/// problem) and the launch geometry. Rules that read only the spec and the baked
/// capabilities hold for every packaged binary (convolution_nchw_native.py validated them
/// at pack time) and are not restated. tools/nchw_native_harness proves this header equal
/// to the Python over every catalog entry and graph of the corpus.
///
/// Pure C++ (no HIP), so the harness compiles it alone.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
{

/// How the kernel reads the filter: as the graph holds it (KCYX), or repacked per call
/// into [K][KH][KW][C] with C zero-padded to a multiple of cAlign
/// (repack_weights_krsc(W, spec.weight_c_align)).
enum class WeightLayout
{
    KCYX,
    KRSC,
};

/// The native forward families this header launches.
enum class FwdFamily
{
    DENSE, // direct_nchw_fwd (incl. grouped, c_tail, c_mask, w_tail, persist, smallk)
    DEPTHWISE, // direct_nchw_dw_fwd
    PATCH, // direct_nchw_patch_fwd
};

/// How an instance runs: its kernel alone, or a multi-launch recipe around it
/// (instance_id "<recipe>:<label>", RECIPES in convolution_nchw_native.py).
enum class FwdRecipe
{
    DIRECT,
    /// "pw:": a 1x1 stride-2 unpadded forward as Xs = X[:, :, ::2, ::2]
    /// (direct_nchw_subsample2, conv_direct_nchw_phase.py) and the label's 1x1 stride-1
    /// kernel over the flat Xs (pw_s2_problem(p, flat=True)).
    PW,
};

/// A native forward instance: its label and the spec fields its launch reads, with the
/// dataclass defaults of the family's spec where the label leaves a knob out.
struct FwdInstance
{
    FwdFamily family = FwdFamily::DENSE;
    FwdRecipe recipe = FwdRecipe::DIRECT;
    Label label;
    bool bf16 = false;
    // DirectNchwFwdSpec
    int64_t tileI = 8;
    int64_t tileJ = 32;
    int64_t tileK = 64;
    int64_t ck = 32;
    int64_t wavesM = 2;
    int64_t wavesN = 2;
    int64_t splitC = 1;
    int64_t persist = 0;
    int64_t numCus = 256;
    bool grouped = false;
    bool cMask = false;
    bool cTail = false;
    bool wTail = false;
    bool smallk = false;
    /// w_kcyx: the kernel reads the graph's KCYX filter (no per-call repack).
    bool wKcyx = false;
    /// volume: the images are the planes of NCDHW volumes, addressed in place; the plane count
    /// is the groups kernarg (volumeKernargs). Its c_mask / w_tail binaries serve every C / W.
    bool volume = false;
    /// depth_taps (a volume kernel's): the problem's C counts (channel, depth tap) pairs, which
    /// the kernel gathers from the planes of the graph's X of C / depthTaps channels. The depth
    /// is unstrided and padded by depthTaps / 2, so X has Y's planes.
    int64_t depthTaps = 1;
    // DirectNchwDwFwdSpec
    int64_t tileH = 16;
    int64_t tileW = 32;
    int64_t rows = 2;
    int64_t vec = 4;
    int64_t planes = 4;
    bool mfma = false;
    // _PatchSpec
    int64_t tm = 2;
    int64_t tn = 2;

    /// spec.weight_c_align: 8 for a c_mask binary that reads the KRSC copy, 1 otherwise (a
    /// w_kcyx c_mask binary pads C in registers).
    int64_t weightCAlign() const
    {
        return family == FwdFamily::DENSE && cMask && !wKcyx ? ALIGN : 1;
    }
    WeightLayout weightLayout() const
    {
        return family == FwdFamily::DENSE && !wKcyx ? WeightLayout::KRSC : WeightLayout::KCYX;
    }
};

namespace detail
{

/// MFMA atoms DirectNchwFwdSpec takes (_ATOMS): output tile and reduction depth.
inline std::optional<std::pair<int64_t, int64_t>> atomShape(const std::string& atom)
{
    if(atom == "32x32x16")
    {
        return std::pair<int64_t, int64_t>{32, 16};
    }
    if(atom == "32x32x8")
    {
        return std::pair<int64_t, int64_t>{32, 8};
    }
    if(atom == "16x16x32")
    {
        return std::pair<int64_t, int64_t>{16, 32};
    }
    if(atom == "16x16x16")
    {
        return std::pair<int64_t, int64_t>{16, 16};
    }
    return std::nullopt;
}

} // namespace detail

/// The forward instance @p labelText names, or nullopt when it is not a label of a
/// family this header launches (or holds a knob the family's spec does not take).
inline std::optional<FwdInstance> parseFwdInstance(std::string_view instanceId)
{
    auto recipe = FwdRecipe::DIRECT;
    auto labelText = instanceId;
    if(instanceId.substr(0, 3) == "pw:")
    {
        recipe = FwdRecipe::PW;
        labelText.remove_prefix(3);
    }
    auto label = parseLabel(labelText);
    if(!label || label->direction != "fwd" || label->waveSize != WAVE_SIZE
       || (label->dtype != "fp16" && label->dtype != "bf16"))
    {
        return std::nullopt;
    }
    FwdInstance instance;
    instance.recipe = recipe;
    instance.bf16 = label->dtype == "bf16";
    detail::KnobReader read(*label);
    read.compileOnly("waves_per_eu");
    if(label->algorithm == "direct_nchw_fwd")
    {
        instance.family = FwdFamily::DENSE;
        read.integer("tile_i", instance.tileI);
        read.integer("tile_j", instance.tileJ);
        read.integer("tile_k", instance.tileK);
        read.integer("ck", instance.ck);
        read.integer("waves_m", instance.wavesM);
        read.integer("waves_n", instance.wavesN);
        read.integer("split_c", instance.splitC);
        read.integer("persist", instance.persist, 0);
        read.integer("num_cus", instance.numCus);
        read.flag("grouped", instance.grouped);
        read.flag("c_mask", instance.cMask);
        read.flag("c_tail", instance.cTail);
        read.flag("w_tail", instance.wTail);
        read.flag("smallk", instance.smallk);
        read.flag("w_kcyx", instance.wKcyx);
        read.flag("volume", instance.volume);
        read.integer("depth_taps", instance.depthTaps);
        for(const auto* name : {"atom",
                                "lds_pad",
                                "lds_wpad",
                                "stage_group",
                                "col_split",
                                "pin_prefetch",
                                "whole_halo",
                                "chiplet_swizzle",
                                "swizzle_wgm",
                                "chiplet_chunk",
                                "num_xcds",
                                "commit_skew",
                                "load_spread",
                                "persist_ep",
                                "row_bands"})
        {
            read.compileOnly(name);
        }
        if(!detail::atomShape(read.text("atom", "32x32x16")))
        {
            return std::nullopt;
        }
        // DirectNchwFwdSpec.validate()'s depth_taps rules.
        if(instance.depthTaps != 1
           && (instance.depthTaps % 2 == 0 || !instance.volume || !instance.cMask || instance.wTail
               || instance.splitC > 1))
        {
            return std::nullopt;
        }
    }
    else if(label->algorithm == "direct_nchw_dw_fwd")
    {
        instance.family = FwdFamily::DEPTHWISE;
        read.integer("tile_h", instance.tileH);
        read.integer("tile_w", instance.tileW);
        read.integer("rows", instance.rows);
        read.integer("vec", instance.vec);
        read.integer("planes", instance.planes);
        read.flag("mfma", instance.mfma);
        read.compileOnly("dot2");
    }
    else if(label->algorithm == "direct_nchw_patch_fwd")
    {
        instance.family = FwdFamily::PATCH;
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
    if(recipe == FwdRecipe::PW)
    {
        // The flat 1x1 stride-1 problem of runtime channels, one launch (no split-C).
        const auto& c = label->caps;
        if(instance.family != FwdFamily::DENSE || c.kh != 1 || c.kw != 1 || c.strideH != 1
           || c.strideW != 1 || c.padH != 0 || c.padW != 0 || c.cpg != 0 || c.kpg != 0
           || instance.splitC != 1)
        {
            return std::nullopt;
        }
    }
    instance.label = std::move(*label);
    return instance;
}

/// The subsample launch of a pw: instance (SubsampleSpec, subsample_values): X into the
/// workspace image Xs [N][C][Ho][Wo]; its kernargs after the three pointers (X, Xs, Z).
struct SubsamplePlan
{
    Launch launch;
    /// n, H, W, Ho, Wo, z8, mWo, sWo, mHo, sHo.
    std::array<int32_t, 10> args{};
    int64_t xsBytes = 0;
};

/// The pointer names of direct_nchw_subsample2 and its kernarg names after them
/// (subsample_signature in conv_direct_nchw_phase.py).
constexpr std::array<std::string_view, 3> SUBSAMPLE_POINTER_NAMES{"X", "Xs", "Z"};
constexpr std::array<std::string_view, 10> SUBSAMPLE_KERNARG_NAMES{
    "n", "H", "W", "Ho", "Wo", "z8", "mWo", "sWo", "mHo", "sHo"};
/// SubsampleSpec: 256 threads, 8 elements each.
constexpr int64_t SUBSAMPLE_THREADS = 256;
constexpr int64_t SUBSAMPLE_ELEMENTS = 8;

/// The launches of a native forward instance on one problem. A split-C instance runs
/// its conv pass into an fp32 workspace of splitWorkspaceBytes, then direct_split_reduce
/// (reduce, with its own kernargs over the flat fold problem) into Y.
struct FwdPlan
{
    Launch conv;
    DirectKernargs convArgs{};
    /// A_bytes, B_bytes, D_bytes of the conv launch: X, the filter as the kernel reads it
    /// (weightBytes), Y -- or the split-C workspace in place of Y.
    std::array<int64_t, 3> convBytes{};
    std::optional<Launch> reduce;
    DirectKernargs reduceArgs{};
    std::array<int64_t, 3> reduceBytes{};
    int64_t splitWorkspaceBytes = 0;
    /// A pw: instance's first launch (its conv pass reads Xs from offset 0 of the
    /// workspace).
    std::optional<SubsamplePlan> subsample;
    WeightLayout weightLayout = WeightLayout::KCYX;
    int64_t weightCAlign = 1;
    /// Bytes of the filter the kernel reads (KRSC with C padded to weightCAlign).
    int64_t weightBytes = 0;
    /// Bytes of the graph's X, W and Y (what the launch must not see overlap).
    std::array<int64_t, 3> graphBytes{};
};

/// Whether an operand the matcher read as packed NHWC is also packed NCHW: with one
/// channel or one pixel, every element has the same offset in both layouts
/// (conv_aot::packedLayout reports such a tensor as NHWC). A depthwise filter
/// [K, 1, Y, X], a 1x1 filter and a 1x1 image are such operands.
inline bool nhwcIsAlsoNchw(int64_t channels, int64_t pixels)
{
    return channels == 1 || pixels == 1;
}

namespace detail
{

/// identity_supports_problem for a direct identity (kernels/conv/kernel_identity.py):
/// every baked filter, stride, dilation and padding equal, a baked channel count equal.
/// direct_spec_for_problem's padding rule: the native forward families all take a column
/// padding of their own (PER_AXIS_PAD_VARIANTS). DirectConvProblem holds one stride.
inline bool capsServe(const Caps& caps, const Problem& p)
{
    return p.strideH == p.strideW && caps.kh == p.kh && caps.kw == p.kw && caps.strideH == p.strideH
           && caps.strideW == p.strideW && caps.dilH == p.dilH && caps.dilW == p.dilW
           && caps.padH == p.padH && caps.padW == p.padW && (caps.cpg == 0 || caps.cpg == p.cpg())
           && (caps.kpg == 0 || caps.kpg == p.kpg());
}

/// DirectNchwFwdSpec.validate() (and smallk_reason) on the problem: the rules that read
/// the problem's extents and channel counts.
inline bool denseServes(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    const auto cpg = p.cpg();
    const auto kpg = p.kpg();
    // validate() bounds the masked-offset reach first, small-K included.
    const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                               ELEMENT_BYTES * p.c * p.k * p.kh * p.kw,
                               ELEMENT_BYTES * p.n * p.k * ho * wo});
    if(big + ELEMENT_BYTES * s.ck * p.h * p.w > OOB_BASE)
    {
        return false;
    }
    if(s.smallk)
    {
        // smallk_reason: kpg <= SMALLK_MAX_K is baked (caps kpg); Wo % 2. validate():
        // groups 1, C % ck, W % 8.
        return wo % 2 == 0 && p.groups == 1 && cpg % s.ck == 0 && p.w % ALIGN == 0;
    }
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
    if(cpg % s.depthTaps != 0)
    {
        return false;
    }
    if(s.cMask)
    {
        if(cpg % ALIGN == 0 && !s.volume)
        {
            return false;
        }
    }
    else if(s.cTail)
    {
        if(cpg % s.ck == 0 || cpg % ALIGN != 0)
        {
            return false;
        }
    }
    else if(cpg % s.ck != 0)
    {
        return false;
    }
    if(!s.cMask && (cpg / s.ck) % s.splitC != 0)
    {
        return false;
    }
    if(s.splitC > 1 && 4 * s.splitC * p.n * p.k * ho * wo > OOB_BASE)
    {
        return false;
    }
    if(s.wTail ? p.w % ALIGN == 0 && !s.volume : p.w % ALIGN != 0)
    {
        return false;
    }
    return true;
}

inline Launch denseLaunch(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    // DirectNchwFwdSpec.grid / threads_per_block.
    const auto kTiles = s.grouped ? p.groups * ceilDiv(p.kpg(), s.tileK) : ceilDiv(p.k, s.tileK);
    const auto tiles = ceilDiv(wo, s.tileJ) * ceilDiv(ho, s.tileI) * p.n * kTiles;
    Launch launch;
    launch.grid[0]
        = s.persist != 0 ? std::min(tiles * s.splitC, s.persist * s.numCus) : tiles * s.splitC;
    launch.block = s.wavesM * s.wavesN * WAVE_SIZE;
    return launch;
}

/// DirectNchwDwFwdSpec.validate() on the problem (cpg == kpg == 1 is baked).
inline bool depthwiseServes(const Problem& p, int64_t ho, int64_t wo, int64_t taps)
{
    if(ho < 1 || wo < 1)
    {
        return false;
    }
    const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                               ELEMENT_BYTES * p.n * p.c * ho * wo,
                               ELEMENT_BYTES * p.c * taps});
    return big <= OOB_BASE;
}

inline Launch depthwiseLaunch(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    // DirectNchwDwFwdSpec.grid / threads_per_block.
    Launch launch;
    launch.grid[0] = ceilDiv(wo, s.tileW) * ceilDiv(ho, s.tileH) * ceilDiv(p.n * p.c, s.planes);
    const auto perPlane = s.mfma ? s.rows * WAVE_SIZE : (s.tileH / s.rows) * (s.tileW / s.vec);
    launch.block = s.planes * perPlane;
    return launch;
}

/// _PatchSpec._validate_common / DirectNchwPatchFwdSpec.validate() on the problem.
inline bool patchServes(const Problem& p, int64_t ho, int64_t wo)
{
    if(p.groups != 1 || p.w % 4 != 0 || (p.cpg() * p.kh * p.kw) % 8 != 0)
    {
        return false;
    }
    const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                               ELEMENT_BYTES * p.c * p.k * p.kh * p.kw,
                               ELEMENT_BYTES * p.n * p.k * ho * wo});
    return big <= OOB_BASE;
}

inline Launch patchLaunch(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    // DirectNchwPatchFwdSpec.grid: (N*Ho*Wo / block_m) x (K / block_n) MFMA blocks.
    constexpr int64_t ATOM = 32;
    Launch launch;
    launch.grid[0]
        = ceilDiv(p.n * ho * wo, s.wavesM * s.tm * ATOM) * ceilDiv(p.k, s.wavesN * s.tn * ATOM);
    launch.block = s.wavesM * s.wavesN * WAVE_SIZE;
    return launch;
}

/// The hardware launch limits (conv_aot::gridFits): a block of [1, 1024] threads, grid x
/// at most a 32-bit dispatch in work-items, y and z at most HIP_GRID_YZ_MAX.
inline bool launchFits(const Launch& launch)
{
    return conv_aot::gridFits(launch.grid, launch.block, conv_aot::MAX_DISPATCH_ITEMS);
}

} // namespace detail

/// The kernargs @p args of a volume kernel whose images are the @p planes planes of NCDHW
/// volumes: such a problem has one group, and the kernel reads that argument as the planes.
inline DirectKernargs volumeKernargs(DirectKernargs args, int64_t planes)
{
    constexpr size_t GROUPS = 5;
    args[GROUPS] = static_cast<int32_t>(planes);
    return args;
}

namespace detail
{

/// Makes @p plan (its weightBytes set) a split-C one, as plan_for: the conv pass writes
/// @p splitC fp32 slabs of the @p outputs output elements, then direct_split_reduce folds them
/// over the flat problem N=H=W=1, cpg 8, kpg = outputs. False when that launch does not fit.
template <typename PlanType>
bool addSplitReduce(PlanType& plan, int64_t splitC, int64_t outputs)
{
    plan.splitWorkspaceBytes = 4 * splitC * outputs;
    plan.convBytes[2] = plan.splitWorkspaceBytes;
    Launch reduce;
    reduce.grid[0] = ceilDiv(outputs, SPLIT_REDUCE_THREADS * SPLIT_REDUCE_VECTOR);
    reduce.block = SPLIT_REDUCE_THREADS;
    if(!launchFits(reduce))
    {
        return false;
    }
    plan.reduce = reduce;
    plan.reduceArgs = directKernargs(1, 1, 1, 1, 1, 1, ALIGN, outputs);
    plan.reduceBytes = {plan.splitWorkspaceBytes, plan.weightBytes, ELEMENT_BYTES * outputs};
    return true;
}

} // namespace detail

/// The plan of @p instance on @p problem (directFwdPlan, or pwFwdPlan for a pw: label).
inline std::optional<FwdPlan> fwdPlan(const FwdInstance& instance, const Problem& p);

/// The plan of the label's own kernel (fwdPlan without a recipe) on @p problem, or nullopt where rocKE's plan_for refuses the
/// binary (and where its launch would leave the i32 ABI or the hardware grid). Also
/// nullopt where plan_for would run the binary in batch chunks (nchw_batch_chunks, a
/// batch past the masked-access offset): the engine has no chunked native plan, and its
/// transposed NHWC plans serve such a graph instead.
inline std::optional<FwdPlan> directFwdPlan(const FwdInstance& instance, const Problem& p)
{
    using namespace detail;
    if(p.n < 1 || p.c < 1 || p.k < 1 || p.h < 1 || p.w < 1 || p.groups < 1 || p.c % p.groups != 0
       || p.k % p.groups != 0 || p.strideH < 1 || p.strideW < 1 || p.dilH < 1 || p.dilW < 1
       || p.padH < 0 || p.padW < 0 || !capsServe(instance.label.caps, p))
    {
        return std::nullopt;
    }
    const auto ho = p.ho();
    const auto wo = p.wo();
    if(ho < 1 || wo < 1)
    {
        return std::nullopt;
    }
    FwdPlan plan;
    plan.weightLayout = instance.weightLayout();
    plan.weightCAlign = instance.weightCAlign();
    const auto paddedCpg = ceilDiv(p.cpg(), plan.weightCAlign) * plan.weightCAlign;
    plan.weightBytes = ELEMENT_BYTES * p.k * p.kh * p.kw * paddedCpg;
    const auto xBytes = ELEMENT_BYTES * p.n * p.c * p.h * p.w / instance.depthTaps;
    const auto yBytes = ELEMENT_BYTES * p.n * p.k * ho * wo;
    switch(instance.family)
    {
    case FwdFamily::DENSE:
        if(!denseServes(instance, p, ho, wo))
        {
            return std::nullopt;
        }
        plan.conv = denseLaunch(instance, p, ho, wo);
        break;
    case FwdFamily::DEPTHWISE:
        if(!depthwiseServes(p, ho, wo, p.kh * p.kw))
        {
            return std::nullopt;
        }
        plan.conv = depthwiseLaunch(instance, p, ho, wo);
        break;
    case FwdFamily::PATCH:
        if(!patchServes(p, ho, wo))
        {
            return std::nullopt;
        }
        plan.conv = patchLaunch(instance, p, ho, wo);
        break;
    default:
        return std::nullopt;
    }
    // Every byte count is an i32 kernarg; the families' bounds above keep each tensor
    // below OOB_BASE, but the filter is not bounded by every family.
    if(!launchFits(plan.conv) || xBytes > OOB_BASE || yBytes > OOB_BASE
       || plan.weightBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    plan.convArgs = directKernargs(p.n, p.h, p.w, ho, wo, p.groups, p.c, p.k);
    plan.convBytes = {xBytes, plan.weightBytes, yBytes};
    plan.graphBytes = {xBytes, ELEMENT_BYTES * p.k * p.cpg() * p.kh * p.kw, yBytes};
    if(instance.family == FwdFamily::DENSE && instance.splitC > 1)
    {
        if(!addSplitReduce(plan, instance.splitC, p.n * p.k * ho * wo))
        {
            return std::nullopt;
        }
    }
    return plan;
}

/// The pw: plan: pw_s2_reason(p) holds -- groups 1, no dilation, 1x1, no padding,
/// stride 2 -- and the label's kernel serves the flat problem N x C x 1 x (Ho*Wo)
/// (pw_s2_problem(p, flat=True)).
inline std::optional<FwdPlan> pwFwdPlan(const FwdInstance& instance, const Problem& p)
{
    using namespace detail;
    if(p.groups != 1 || p.dilH != 1 || p.dilW != 1 || p.kh != 1 || p.kw != 1 || p.padH != 0
       || p.padW != 0 || p.strideH != 2 || p.strideW != 2 || p.n < 1 || p.c < 1 || p.k < 1
       || p.h < 1 || p.w < 1)
    {
        return std::nullopt;
    }
    const auto ho = p.ho();
    const auto wo = p.wo();
    const Problem flat{p.n, p.c, p.k, 1, ho * wo, 1, 1, 1, 1, 0, 0, 1, 1, 1};
    auto plan = directFwdPlan(instance, flat);
    const auto mWo = conv_aot::magicDivision(wo);
    const auto mHo = conv_aot::magicDivision(ho);
    const auto xBytes = ELEMENT_BYTES * p.n * p.c * p.h * p.w;
    if(!plan || plan->reduce || !mWo || !mHo || xBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    SubsamplePlan subsample;
    const auto elements = p.n * p.c * ho * wo;
    subsample.launch.grid[0] = ceilDiv(elements, SUBSAMPLE_THREADS * SUBSAMPLE_ELEMENTS);
    subsample.launch.block = SUBSAMPLE_THREADS;
    subsample.xsBytes = ELEMENT_BYTES * elements;
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    subsample.args = {i32(elements),
                      i32(p.h),
                      i32(p.w),
                      i32(ho),
                      i32(wo),
                      0,
                      mWo->multiplier,
                      mWo->shift,
                      mHo->multiplier,
                      mHo->shift};
    if(!launchFits(subsample.launch))
    {
        return std::nullopt;
    }
    plan->subsample = subsample;
    plan->graphBytes[0] = xBytes;
    return plan;
}

inline std::optional<FwdPlan> fwdPlan(const FwdInstance& instance, const Problem& p)
{
    return instance.recipe == FwdRecipe::PW ? pwFwdPlan(instance, p) : directFwdPlan(instance, p);
}

/// Where the per-call filter staging of a plan lives in the workspace, after the
/// kernel's own (pw: Xs, split-C) region: the kernel's KRSC filter, and, for a padded one
/// (c_mask) with a spatial filter, the unpadded transpose it is copied from.
struct WeightStaging
{
    /// Whether the kernel reads a staged copy (false: the graph's filter as is).
    bool staged = false;
    /// The transpose W[K][C/G][KH*KW] -> [K][KH*KW][C/G] runs (a 1x1 filter needs none).
    bool transpose = false;
    /// The transposed filter is zero-padded along C into the kernel's copy.
    bool pad = false;
    int64_t batch = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    /// The kernel's filter (weightBytes of the plan).
    int64_t kernelOffset = 0;
    /// The transpose's destination: kernelOffset without padding.
    int64_t transposeOffset = 0;
    int64_t transposeBytes = 0;
    int64_t workspaceBytes = 0;
};

/// The staging alignment of the engines' NCHW copies.
using conv_aot::alignStaging;

/// The staging of @p plan's filter on @p problem.
inline WeightStaging weightStaging(const FwdPlan& plan, const Problem& p)
{
    WeightStaging staging;
    // The kernel's own region first: a pw: plan's Xs, or a split-C plan's partial sums.
    const auto base = plan.subsample ? plan.subsample->xsBytes : plan.splitWorkspaceBytes;
    staging.workspaceBytes = base;
    if(plan.weightLayout != WeightLayout::KRSC)
    {
        return staging;
    }
    const auto taps = p.kh * p.kw;
    staging.transpose = taps > 1;
    staging.pad = p.cpg() % plan.weightCAlign != 0;
    if(!staging.transpose && !staging.pad)
    {
        return staging; // A 1x1 KCYX filter is KRSC already.
    }
    staging.staged = true;
    staging.batch = p.k;
    staging.rows = p.cpg();
    staging.cols = taps;
    staging.kernelOffset = alignStaging(base);
    auto end = staging.kernelOffset + plan.weightBytes;
    staging.transposeBytes = ELEMENT_BYTES * p.k * p.cpg() * taps;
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
