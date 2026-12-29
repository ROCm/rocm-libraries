// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeFwdGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"

/// @file ConvNchwNativeWgradGeometry.hpp
/// Native-NCHW backward-weight (wgrad) instances of hipkernel:Gfx950ConvWgradAot: rocKE's
/// direct_nchw_wgrad, direct_nchw_dw_wgrad and direct_nchw_patch_wgrad kernels
/// (rocke/library/kernels/common/conv_direct_nchw_{wgrad,dw_bwd,patch}.py), which read dY
/// and X in NCHW and write dW in KCYX as the graph holds them -- no operand is staged.
///
/// An instance is a descriptor whose instance_id is a rocKE KernelIdentity label, or
/// "<recipe>:<label>" for a multi-launch recipe (RECIPES in convolution_nchw_native.py),
/// and, for direct_nchw_wgrad, the launch-time split degree in the descriptor's split_k
/// (make_conv_nchw_native_kdp.py writes one catalog entry per (instance_id, split)).
/// The plans restate what rocKE launches:
///
/// * dense (direct_nchw_wgrad): dW zero-filled, then one launch whose packed 16-bit
///   atomics add every split's partials (direct_nchw_wgrad_launch_values,
///   spec.launch_grid(split));
/// * depthwise / patch: the pass stores fp32 partial slots into the workspace, then
///   direct_wgrad_fold sums them into the 16-bit dW (plan_for under
///   PlanOptions.wgrad_fold16: the fold writes the dW dtype itself);
/// * pw: / pwf: a 1x1 stride-2 wgrad as direct_nchw_subsample2 (Xs into the workspace,
///   zeroing dW) and the label's 1x1 stride-1 kernel over Xs (pwf: as one flat row);
/// * stem: a stride-2 odd stem (C <= 4) as the phase split (Xp into the workspace,
///   zeroing the phase-domain dW'), the label's T x T stride-1 phase kernel into dW' and
///   the gather into dW.
/// * two-stage (a direct_nchw_wgrad label with two_stage=true, any recipe above): the
///   dense kernel adds its partials with f32 atomics into a zeroed fp32 KCYX workspace
///   region instead of 16-bit atomics into dW (or dW'), and a cast launch (rocKE's
///   direct_wgrad_reduce at one replica) writes the 16-bit dW (dW' for a stem, before
///   the gather).
///
/// Every plan is a list of steps (kernel, grid, block, pointer operands, i32 kernargs),
/// which the engine launches in order and tools/nchw_native_harness proves equal to the
/// Python over every catalog entry and graph of the corpus. Pure C++ (no HIP).
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
{

/// The native wgrad families this header launches.
enum class WgradFamily
{
    DENSE, // direct_nchw_wgrad (incl. grouped, w_tail, c_tail, c_mask, pp)
    DEPTHWISE, // direct_nchw_dw_wgrad
    PATCH, // direct_nchw_patch_wgrad
};

/// How a wgrad instance runs (RECIPES in convolution_nchw_native.py).
enum class WgradRecipe
{
    DIRECT,
    PW,
    PWF,
    STEM,
};

/// A native wgrad instance: its label, its split and the spec fields its launch reads,
/// with the dataclass defaults where the label leaves a knob out.
struct WgradInstance
{
    WgradFamily family = WgradFamily::DENSE;
    WgradRecipe recipe = WgradRecipe::DIRECT;
    Label label;
    bool bf16 = false;
    /// The launch-time split of a direct_nchw_wgrad instance (split_k); 0 otherwise.
    int64_t split = 0;
    // DirectNchwWgradSpec
    int64_t tileM = 64;
    int64_t tileC = 64;
    int64_t tileH = 4;
    int64_t tileW = 32;
    int64_t wavesM = 2;
    int64_t wavesC = 2;
    int64_t wavesT = 1;
    int64_t yGroups = 1;
    int64_t stageGroup = 4;
    bool xcdRemap = true;
    bool epilogueLds = true;
    bool atomic = true;
    bool wTail = false;
    bool cTail = false;
    bool cMask = false;
    bool grouped = false;
    bool pp = false;
    int64_t ppDepth = 2;
    bool ppPong = true;
    /// two_stage: f32 atomics into the fp32 workspace, then the cast launch.
    bool twoStage = false;
    // DirectNchwDwWgradSpec (DirectNchwDwFwdSpec's fields)
    int64_t dwTileH = 16;
    int64_t dwTileW = 32;
    int64_t rows = 2;
    int64_t vec = 4;
    int64_t planes = 4;
    bool mfma = false;
    // DirectNchwPatchWgradSpec (_PatchSpec's fields)
    int64_t tm = 2;
    int64_t tn = 2;
    int64_t patchWavesM = 2;
    int64_t patchWavesN = 2;
    /// target_blocks: 1024 for both folded families.
    int64_t targetBlocks = 1024;
};

/// The kernel a plan step launches; it fixes the step's ABI.
enum class WgradKernel
{
    /// direct_nchw_wgrad_signature: dY, X, dW, then dY_bytes, X_bytes, split, N, C, K,
    /// H, W, Ho, Wo, nwt_magic, nwt_shift, nht_magic, nht_shift, num_xcds [, groups].
    NCHW_WGRAD,
    /// conv_direct_args_signature(direction="wgrad"): A = dY, B = X, D = the fp32 slots,
    /// then A_bytes, B_bytes, D_bytes and the 14 direct-conv extents and strides.
    DIRECT_WGRAD,
    /// dw_wgrad_fold_signature: A = the slots, D = dW, then A_bytes, D_bytes, parts,
    /// channels.
    FOLD,
    /// subsample_signature: X, Xs, Z, then n, H, W, Ho, Wo, z8, mWo, sWo, mHo, sHo.
    SUBSAMPLE,
    /// stem_phase_split_signature: X, Xp, Z, then n16, H, W, z8.
    PHASE_SPLIT,
    /// stem_gather_signature: Wp, dW, then n, C.
    GATHER,
    /// wgrad_reduce_signature (one replica): ws_ptr = the fp32 workspace, dw_ptr = the
    /// 16-bit dW, then wg_M, wg_N, ws_bytes, dw_bytes, groups.
    CAST,
};

/// The buffer a pointer operand binds: a graph tensor or a workspace region.
enum class WgradBuffer
{
    DY,
    X,
    DW,
    WORKSPACE,
};

struct WgradOperand
{
    WgradBuffer buffer = WgradBuffer::DY;
    /// Byte offset into the workspace (WORKSPACE only).
    int64_t offset = 0;
};

/// One launch of a plan.
struct WgradStep
{
    WgradKernel kernel = WgradKernel::NCHW_WGRAD;
    /// The launch of the descriptor's `sources` ("" for a single-launch kernel).
    std::string launchName;
    Launch launch;
    /// The leading pointer operands (3, or 2 for FOLD and GATHER).
    std::vector<WgradOperand> pointers;
    /// The i32 kernargs after the pointers, in ABI order.
    std::vector<int32_t> args;
};

struct WgradPlan
{
    std::vector<WgradStep> steps;
    /// dW is zero-filled on the stream before the steps (the dense atomic kernels).
    bool zeroDw = false;
    /// The workspace region [zeroWsOffset, zeroWsOffset + zeroWsBytes) is zero-filled
    /// before the steps (a two-stage plan's fp32 accumulator; 0 bytes: none).
    int64_t zeroWsOffset = 0;
    int64_t zeroWsBytes = 0;
    int64_t workspaceBytes = 0;
    /// Bytes of the graph's dY, X and dW.
    std::array<int64_t, 3> graphBytes{};
};

/// The num_xcds kernarg of an NCHW_WGRAD step in a plan (rocKE's DEFAULT_NUM_XCDS: the 8
/// XCDs of gfx950 and of the 304-CU gfx942 part). The dispatch replaces it with the
/// device's XCD count when the device reports one (withDeviceXcds).
constexpr int64_t DEFAULT_NUM_XCDS = 8;
/// The index of num_xcds in an NCHW_WGRAD step's args.
constexpr size_t NCHW_WGRAD_NUM_XCDS_ARG = 14;

/// The kernarg names of each step ABI after its pointers (and the pointer names), in
/// rocKE's order; the engine declares the signatures from these.
constexpr std::array<std::string_view, 3> NCHW_WGRAD_POINTER_NAMES{"dY", "X", "dW"};
constexpr std::array<std::string_view, 15> NCHW_WGRAD_KERNARG_NAMES{"dY_bytes",
                                                                    "X_bytes",
                                                                    "split",
                                                                    "N",
                                                                    "C",
                                                                    "K",
                                                                    "H",
                                                                    "W",
                                                                    "Ho",
                                                                    "Wo",
                                                                    "nwt_magic",
                                                                    "nwt_shift",
                                                                    "nht_magic",
                                                                    "nht_shift",
                                                                    "num_xcds"};
constexpr std::array<std::string_view, 3> DIRECT_WGRAD_POINTER_NAMES{"A", "B", "D"};
constexpr std::array<std::string_view, 17> DIRECT_WGRAD_KERNARG_NAMES_NATIVE{"A_bytes",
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
                                                                             "p_X_stride_wi"};
constexpr std::array<std::string_view, 2> FOLD_POINTER_NAMES{"A", "D"};
constexpr std::array<std::string_view, 4> FOLD_KERNARG_NAMES_NATIVE{
    "A_bytes", "D_bytes", "parts", "channels"};
// SUBSAMPLE_POINTER_NAMES, SUBSAMPLE_KERNARG_NAMES, SUBSAMPLE_THREADS and SUBSAMPLE_ELEMENTS (direct_nchw_subsample2,
// shared with the forward pw: recipe) live in ConvNchwNativeFwdGeometry.hpp.
constexpr std::array<std::string_view, 3> PHASE_SPLIT_POINTER_NAMES{"X", "Xp", "Z"};
constexpr std::array<std::string_view, 4> PHASE_SPLIT_KERNARG_NAMES{"n16", "H", "W", "z8"};
constexpr std::array<std::string_view, 2> GATHER_POINTER_NAMES{"Wp", "dW"};
constexpr std::array<std::string_view, 2> GATHER_KERNARG_NAMES{"n", "C"};
constexpr std::array<std::string_view, 2> CAST_POINTER_NAMES{"ws_ptr", "dw_ptr"};
constexpr std::array<std::string_view, 5> CAST_KERNARG_NAMES{
    "wg_M", "wg_N", "ws_bytes", "dw_bytes", "groups"};

/// The launch names of each recipe's `sources` (RECIPE_LAUNCHES in
/// make_conv_nchw_native_kdp.py).
constexpr const char* WGRAD_CONV_LAUNCH = "conv";
constexpr const char* WGRAD_FOLD_LAUNCH = "fold";
constexpr const char* WGRAD_SUBSAMPLE_LAUNCH = "subsample";
constexpr const char* WGRAD_SPLIT_LAUNCH = "split";
constexpr const char* WGRAD_GATHER_LAUNCH = "gather";
constexpr const char* WGRAD_CAST_LAUNCH = "cast";

/// PP_MAX_DEPTH (conv_direct_nchw_wgrad_pp.py): the deepest pp ring a label may name.
constexpr int64_t PP_MAX_DEPTH = 8;
/// MFMA atom of the dense wgrad (16x16x32).
constexpr int64_t WGRAD_ATOM = 16;
/// STEM_MAX_SPLIT (conv_direct_nchw_stem_wgrad.py).
constexpr int64_t STEM_MAX_SPLIT_FP16 = 1024;
constexpr int64_t STEM_MAX_SPLIT_BF16 = 128;
/// stem_reason's bound on a stem's input channels, past which rocKE plans the dense kernel.
constexpr int64_t STEM_MAX_C = 4;
/// The stem phase split and gather: 256 threads, 16 input elements per split thread.
constexpr int64_t STEM_THREADS = 256;
constexpr int64_t STEM_SPLIT_ELEMENTS = 16;
// The fold (direct_wgrad_fold) and cast (WgradReduceSpec) launch shapes have one home:
// conv_wgrad_aot::foldGeometry and conv_wgrad_aot::REDUCE_TILE_M / REDUCE_TILE_N.
/// Bytes of one fp32 workspace element.
constexpr int64_t F32_BYTES = 4;

/// The wgrad instance @p instanceId names with launch-time @p split, or nullopt when it
/// is not a label of a family this header launches (or holds a knob its spec does not
/// take).
inline std::optional<WgradInstance> parseWgradInstance(std::string_view instanceId, int64_t split)
{
    auto recipe = WgradRecipe::DIRECT;
    auto labelText = instanceId;
    for(const auto& [prefix, value] :
        {std::pair<std::string_view, WgradRecipe>{"pw:", WgradRecipe::PW},
         {"pwf:", WgradRecipe::PWF},
         {"stem:", WgradRecipe::STEM}})
    {
        if(instanceId.substr(0, prefix.size()) == prefix)
        {
            recipe = value;
            labelText.remove_prefix(prefix.size());
            break;
        }
    }
    auto label = parseLabel(labelText);
    if(!label || label->direction != "wgrad" || label->waveSize != WAVE_SIZE
       || (label->dtype != "fp16" && label->dtype != "bf16"))
    {
        return std::nullopt;
    }
    WgradInstance instance;
    instance.recipe = recipe;
    instance.bf16 = label->dtype == "bf16";
    detail::KnobReader read(*label);
    read.compileOnly("waves_per_eu");
    if(label->algorithm == "direct_nchw_wgrad")
    {
        instance.family = WgradFamily::DENSE;
        instance.split = split;
        read.integer("tile_m", instance.tileM);
        read.integer("tile_c", instance.tileC);
        // A pp binary takes tile_h 0 (the finest row blocking, pp_unroll); checked below.
        read.integer("tile_h", instance.tileH, 0);
        read.integer("tile_w", instance.tileW);
        read.integer("waves_m", instance.wavesM);
        read.integer("waves_c", instance.wavesC);
        read.integer("waves_t", instance.wavesT);
        read.integer("y_groups", instance.yGroups);
        read.integer("stage_group", instance.stageGroup);
        read.integer("pp_depth", instance.ppDepth);
        read.flag("xcd_remap", instance.xcdRemap);
        read.flag("atomic", instance.atomic);
        read.flag("w_tail", instance.wTail);
        read.flag("c_tail", instance.cTail);
        read.flag("c_mask", instance.cMask);
        read.flag("grouped", instance.grouped);
        read.flag("pp", instance.pp);
        read.flag("pp_pong", instance.ppPong);
        read.flag("two_stage", instance.twoStage);
        const auto epilogue = read.text("epilogue", "lds");
        if(epilogue != "lds" && epilogue != "direct")
        {
            return std::nullopt;
        }
        instance.epilogueLds = epilogue == "lds";
        for(const auto* name :
            {"epilogue", "lds_pad", "mfma_order", "prefetch", "kmap", "lds_wpad", "lds_buffers"})
        {
            read.compileOnly(name);
        }
        if(split < 1 || (!instance.atomic && split != 1) || (instance.twoStage && !instance.atomic)
           || (instance.tileH < 1 && !instance.pp)
           || (instance.pp && (instance.ppDepth < 1 || instance.ppDepth > PP_MAX_DEPTH)))
        {
            return std::nullopt;
        }
    }
    else if(label->algorithm == "direct_nchw_dw_wgrad")
    {
        instance.family = WgradFamily::DEPTHWISE;
        read.integer("tile_h", instance.dwTileH);
        read.integer("tile_w", instance.dwTileW);
        read.integer("rows", instance.rows);
        read.integer("vec", instance.vec);
        read.integer("planes", instance.planes);
        read.integer("target_blocks", instance.targetBlocks);
        read.flag("mfma", instance.mfma);
        read.compileOnly("dot2");
    }
    else if(label->algorithm == "direct_nchw_patch_wgrad")
    {
        instance.family = WgradFamily::PATCH;
        read.integer("tm", instance.tm);
        read.integer("tn", instance.tn);
        read.integer("waves_m", instance.patchWavesM);
        read.integer("waves_n", instance.patchWavesN);
        read.integer("target_blocks", instance.targetBlocks);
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
    const auto& c = label->caps;
    if(recipe == WgradRecipe::PW || recipe == WgradRecipe::PWF)
    {
        // The 1x1 stride-1 unpadded kernel of runtime channels.
        if(instance.family != WgradFamily::DENSE || c.kh != 1 || c.kw != 1 || c.strideH != 1
           || c.strideW != 1 || c.padH != 0 || c.padW != 0 || c.cpg != 0 || c.kpg != 0)
        {
            return std::nullopt;
        }
    }
    if(recipe == WgradRecipe::STEM)
    {
        // The T x T stride-1 phase kernel padded T / 2 (stem_phase_geometry of the
        // "same"-padded R = 2T - 1 stem).
        if(instance.family != WgradFamily::DENSE || c.kh != c.kw || c.kh < 2 || c.padH != c.kh / 2
           || c.padW != c.kh / 2 || c.strideH != 1 || c.strideW != 1 || c.dilH != 1 || c.dilW != 1
           || c.cpg != 0 || c.kpg != 0)
        {
            return std::nullopt;
        }
    }
    instance.label = std::move(*label);
    return instance;
}

namespace detail
{

inline int32_t wgradI32(int64_t value)
{
    return static_cast<int32_t>(value);
}

/// DirectNchwWgradSpec.validate() on the problem (pp_validate for a pp binary): the rules
/// that read the problem's extents and channel counts. @p ho / @p wo are the problem's
/// output extents (a stem's phase problem pins them to the phase image).
inline bool denseWgradServes(const WgradInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    const auto taps = p.kh * p.kw;
    if(s.pp)
    {
        if(s.grouped || p.groups != 1 || p.h != ho || p.w != wo || p.w % ALIGN != 0
           || (p.c % 2 != 0 && !s.twoStage))
        {
            return false;
        }
        const auto big
            = std::max(ELEMENT_BYTES * p.n * p.c * p.h * p.w, ELEMENT_BYTES * p.n * p.k * ho * wo);
        return big + 64 < (int64_t{1} << 31) - 1;
    }
    if(s.grouped)
    {
        if(p.groups < 2 || p.cpg() < 2 || p.kpg() < 2)
        {
            return false;
        }
    }
    else if(p.groups != 1)
    {
        return false;
    }
    if(s.wTail ? (p.w % ALIGN == 0 && wo % ALIGN == 0) : (p.w % ALIGN != 0 || wo % ALIGN != 0))
    {
        return false;
    }
    const auto cc = s.grouped ? p.cpg() : p.c;
    const auto kk = s.grouped ? p.kpg() : p.k;
    const auto kRem = kk % s.tileM;
    const auto cRem = cc % s.tileC;
    const auto edges = s.cTail || s.cMask;
    if((kRem != 0 || cRem != 0) && !edges)
    {
        return false;
    }
    if(s.cMask)
    {
        if(cc % ALIGN == 0 && kk % ALIGN == 0)
        {
            return false;
        }
        if(s.epilogueLds && (cc * taps) % 2 != 0)
        {
            return false;
        }
        if((p.k * cc * taps) % 2 != 0)
        {
            return false;
        }
    }
    if(s.cTail)
    {
        if(kRem == 0 && cRem == 0)
        {
            return false;
        }
        if(cc % ALIGN != 0 || kk % ALIGN != 0)
        {
            return false;
        }
    }
    if(cc % 2 != 0 && !s.cMask)
    {
        return false;
    }
    const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                               ELEMENT_BYTES * p.n * p.k * ho * wo,
                               ELEMENT_BYTES * p.k * p.c * taps});
    return big + ELEMENT_BYTES * s.stageGroup * p.h * p.w + 64 <= OOB_BASE;
}

/// pp_unroll (conv_direct_nchw_wgrad_pp.py): lcm of the ring depths and KH.
inline int64_t ppUnroll(const WgradInstance& s, int64_t kh)
{
    const auto buffers = s.ppDepth + (s.ppPong ? 2 : 1);
    const auto yBuffers = buffers + (s.tileW == 64 ? kh - 1 : 0);
    return std::lcm(std::lcm(buffers, yBuffers), kh);
}

/// DirectNchwWgradSpec.n_tiles_hw: (row tiles, column tiles) of the reduction.
inline std::array<int64_t, 2>
    denseTilesHw(const WgradInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    if(s.pp)
    {
        const auto rows = s.tileH != 0 ? s.tileH : ppUnroll(s, p.kh);
        return {ceilDiv(p.h, rows), ceilDiv(p.w, s.tileW)};
    }
    return {ceilDiv(ho, s.tileH), ceilDiv(wo, s.tileW)};
}

/// The hardware grid limit of a 1-D or 3-D launch (launchFits) plus i32 extents.
inline bool wgradLaunchFits(const Launch& launch)
{
    return launchFits(launch);
}

/// The dense launch of @p s on @p p with dY / X of @p dyBytes / @p xBytes bound at
/// @p pointers: grid spec.launch_grid(split), block spec.threads, values
/// direct_nchw_wgrad_launch_values.
inline std::optional<WgradStep> denseWgradStep(const WgradInstance& s,
                                               const Problem& p,
                                               int64_t ho,
                                               int64_t wo,
                                               int64_t dyBytes,
                                               int64_t xBytes,
                                               std::vector<WgradOperand> pointers,
                                               std::string launchName)
{
    if(!denseWgradServes(s, p, ho, wo))
    {
        return std::nullopt;
    }
    const auto tiles = denseTilesHw(s, p, ho, wo);
    const auto nTiles = p.n * tiles[0] * tiles[1];
    // dnat_splits / stem_splits: at most one spatial tile per split.
    if(s.split < 1 || s.split > nTiles)
    {
        return std::nullopt;
    }
    const auto nwt = conv_aot::magicDivision(tiles[1]);
    const auto nht = conv_aot::magicDivision(tiles[0]);
    if(!nwt || !nht)
    {
        return std::nullopt;
    }
    std::array<int64_t, 3> grid{};
    if(s.grouped)
    {
        grid = {
            ceilDiv(p.cpg(), s.tileC) * s.yGroups, ceilDiv(p.kpg(), s.tileM) * p.groups, s.split};
    }
    else if(s.cTail || s.cMask || s.pp)
    {
        grid = {ceilDiv(p.c, s.tileC) * s.yGroups, ceilDiv(p.k, s.tileM), s.split};
    }
    else
    {
        grid = {p.c / s.tileC * s.yGroups, p.k / s.tileM, s.split};
    }
    WgradStep step;
    step.kernel = WgradKernel::NCHW_WGRAD;
    step.launchName = std::move(launchName);
    step.launch.grid
        = s.xcdRemap ? std::array<int64_t, 3>{grid[0] * grid[1] * grid[2], 1, 1} : grid;
    step.launch.block = s.wavesM * s.wavesC * s.wavesT * WAVE_SIZE;
    if(!wgradLaunchFits(step.launch))
    {
        return std::nullopt;
    }
    step.pointers = std::move(pointers);
    step.args = {wgradI32(dyBytes),
                 wgradI32(xBytes),
                 wgradI32(s.split),
                 wgradI32(p.n),
                 wgradI32(p.c),
                 wgradI32(p.k),
                 wgradI32(p.h),
                 wgradI32(p.w),
                 wgradI32(ho),
                 wgradI32(wo),
                 nwt->multiplier,
                 nwt->shift,
                 nht->multiplier,
                 nht->shift,
                 static_cast<int32_t>(DEFAULT_NUM_XCDS)};
    if(s.grouped)
    {
        step.args.push_back(wgradI32(p.groups));
    }
    return step;
}

/// The direct-conv wgrad kernarg block after the pointers: A_bytes, B_bytes, D_bytes,
/// then ConvArgs.from_problem(problem, direction="wgrad").to_launch_values(..)[6:].
inline std::vector<int32_t> directWgradArgs(
    const Problem& p, int64_t ho, int64_t wo, int64_t aBytes, int64_t bBytes, int64_t dBytes)
{
    return {wgradI32(aBytes),
            wgradI32(bBytes),
            wgradI32(dBytes),
            wgradI32(p.n),
            wgradI32(p.h),
            wgradI32(p.w),
            wgradI32(ho),
            wgradI32(wo),
            wgradI32(p.groups),
            wgradI32(p.c),
            wgradI32(p.k),
            wgradI32(ho * wo * p.k),
            wgradI32(wo * p.k),
            wgradI32(p.k),
            wgradI32(p.h * p.w * p.c),
            wgradI32(p.w * p.c),
            wgradI32(p.c)};
}

/// The pass + fold plan of a depthwise / patch instance (plan_for's _WGRAD_FOLDED arm).
inline std::optional<WgradPlan> foldedWgradPlan(const WgradInstance& s, const Problem& p)
{
    const auto ho = p.ho();
    const auto wo = p.wo();
    const auto taps = p.kh * p.kw;
    const auto dyBytes = ELEMENT_BYTES * p.n * p.k * ho * wo;
    const auto xBytes = ELEMENT_BYTES * p.n * p.c * p.h * p.w;
    const auto dwBytes = ELEMENT_BYTES * p.k * p.cpg() * taps;
    Launch pass;
    int64_t parts = 0;
    int64_t foldTaps = 0;
    int64_t channels = 0;
    if(s.family == WgradFamily::DEPTHWISE)
    {
        // DirectNchwDwFwdSpec.validate on the problem (cpg == kpg == 1 is baked).
        const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                                   ELEMENT_BYTES * p.n * p.c * ho * wo,
                                   ELEMENT_BYTES * p.c * taps});
        if(big > OOB_BASE)
        {
            return std::nullopt;
        }
        const auto units = ceilDiv(p.n, s.planes) * ceilDiv(ho, s.dwTileH) * ceilDiv(wo, s.dwTileW);
        parts = std::min(units, ceilDiv(s.targetBlocks, p.c));
        foldTaps = taps;
        channels = p.groups;
        pass.grid = {p.c, parts, 1};
        const auto perPlane
            = s.mfma ? s.rows * WAVE_SIZE : (s.dwTileH / s.rows) * (s.dwTileW / s.vec);
        pass.block = s.planes * perPlane;
    }
    else
    {
        // DirectNchwPatchWgradSpec: _validate_common, K % 4, slots below 2 GiB.
        if(p.groups != 1 || p.kpg() % 4 != 0)
        {
            return std::nullopt;
        }
        const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                                   ELEMENT_BYTES * p.c * p.k * taps,
                                   ELEMENT_BYTES * p.n * p.k * ho * wo});
        if(big >= OOB_BASE)
        {
            return std::nullopt;
        }
        constexpr int64_t ATOM = 32;
        foldTaps = p.cpg() * taps;
        const auto tiles = ceilDiv(p.k, s.patchWavesM * s.tm * ATOM)
                           * ceilDiv(foldTaps, s.patchWavesN * s.tn * ATOM);
        parts = std::max<int64_t>(1, std::min(s.targetBlocks / tiles, p.n * ho));
        channels = p.k;
        pass.grid = {tiles * parts, 1, 1};
        pass.block = s.patchWavesM * s.patchWavesN * WAVE_SIZE;
        if(4 * parts * p.k * foldTaps >= OOB_BASE)
        {
            return std::nullopt;
        }
    }
    const auto wsBytes
        = s.family == WgradFamily::DEPTHWISE ? parts * taps * p.c * 4 : 4 * parts * p.k * foldTaps;
    WgradStep fold;
    fold.kernel = WgradKernel::FOLD;
    fold.launchName = WGRAD_FOLD_LAUNCH;
    const auto foldShape = conv_wgrad_aot::foldGeometry(channels, foldTaps);
    fold.launch.grid = foldShape.grid;
    fold.launch.block = foldShape.block;
    // Every byte count is an i32 kernarg below the masked-access offset.
    if(!wgradLaunchFits(pass) || !wgradLaunchFits(fold.launch) || wsBytes > OOB_BASE
       || dyBytes > OOB_BASE || xBytes > OOB_BASE || dwBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    WgradStep main;
    main.kernel = WgradKernel::DIRECT_WGRAD;
    main.launchName = WGRAD_CONV_LAUNCH;
    main.launch = pass;
    main.pointers = {{WgradBuffer::DY, 0}, {WgradBuffer::X, 0}, {WgradBuffer::WORKSPACE, 0}};
    main.args = directWgradArgs(p, ho, wo, dyBytes, xBytes, wsBytes);
    fold.pointers = {{WgradBuffer::WORKSPACE, 0}, {WgradBuffer::DW, 0}};
    fold.args = {wgradI32(wsBytes), wgradI32(dwBytes), wgradI32(parts), wgradI32(channels)};
    WgradPlan plan;
    plan.steps = {std::move(main), std::move(fold)};
    plan.workspaceBytes = wsBytes;
    plan.graphBytes = {dyBytes, xBytes, dwBytes};
    return plan;
}

/// The cast of a two-stage plan: the fp32 [wgM][wgN] accumulator at workspace offset
/// @p wsOffset into the 16-bit tensor @p dst (wgrad_reduce_grid: ceil(wgN / 64) x
/// ceil(wgM / 4), one group; block 256).
inline std::optional<WgradStep> castStep(
    int64_t wsOffset, WgradOperand dst, int64_t wgM, int64_t wgN, int64_t wsBytes, int64_t dstBytes)
{
    WgradStep step;
    step.kernel = WgradKernel::CAST;
    step.launchName = WGRAD_CAST_LAUNCH;
    using conv_wgrad_aot::REDUCE_TILE_M;
    using conv_wgrad_aot::REDUCE_TILE_N;
    step.launch.grid = {ceilDiv(wgN, REDUCE_TILE_N), ceilDiv(wgM, REDUCE_TILE_M), 1};
    step.launch.block = REDUCE_TILE_M * REDUCE_TILE_N;
    if(!wgradLaunchFits(step.launch) || wsBytes > OOB_BASE || dstBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    step.pointers = {{WgradBuffer::WORKSPACE, wsOffset}, dst};
    step.args = {wgradI32(wgM), wgradI32(wgN), wgradI32(wsBytes), wgradI32(dstBytes), 1};
    return step;
}

} // namespace detail

/// @p plan with the num_xcds kernarg of every NCHW_WGRAD step set to @p xcdCount, the
/// device's XCD count (DeviceProperties::xcdCount); a count the device did not report
/// (0) keeps DEFAULT_NUM_XCDS. Any count >= 1 computes the same dW: it only changes which
/// XCD's L2 a workgroup's tiles share.
inline void withDeviceXcds(WgradPlan& plan, int xcdCount)
{
    if(xcdCount < 1)
    {
        return;
    }
    for(auto& step : plan.steps)
    {
        if(step.kernel == WgradKernel::NCHW_WGRAD)
        {
            step.args.at(NCHW_WGRAD_NUM_XCDS_ARG) = static_cast<int32_t>(xcdCount);
        }
    }
}

/// The plan of @p instance on @p p, or nullopt where rocKE refuses the binary (and where
/// a launch would leave the i32 ABI or the hardware grid). @p stemMaxC: the most input
/// channels a stem: plan takes; its launches compute any count.
inline std::optional<WgradPlan>
    wgradPlan(const WgradInstance& s, const Problem& graph, int64_t stemMaxC = STEM_MAX_C)
{
    using namespace detail;
    auto p = graph;
    if(p.h == 1 && p.kh == 1 && p.padH == 0 && p.strideH == 1)
    {
        // parse_miopen_cmd_direct: a 1-D conv's single output row makes its column stride
        // the problem's one stride.
        p.strideH = p.strideW;
    }
    if(p.n < 1 || p.c < 1 || p.k < 1 || p.h < 1 || p.w < 1 || p.groups < 1 || p.c % p.groups != 0
       || p.k % p.groups != 0 || p.strideH < 1 || p.strideW < 1 || p.dilH < 1 || p.dilW < 1
       || p.padH < 0 || p.padW < 0 || p.strideH != p.strideW)
    {
        return std::nullopt;
    }
    const auto ho = p.ho();
    const auto wo = p.wo();
    if(ho < 1 || wo < 1)
    {
        return std::nullopt;
    }
    const auto taps = p.kh * p.kw;
    const auto dyBytes = ELEMENT_BYTES * p.n * p.k * ho * wo;
    const auto xBytes = ELEMENT_BYTES * p.n * p.c * p.h * p.w;
    const auto dwBytes = ELEMENT_BYTES * p.k * p.cpg() * taps;
    if(dyBytes > OOB_BASE || xBytes > OOB_BASE || dwBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    const std::array<int64_t, 3> graphBytes{dyBytes, xBytes, dwBytes};
    if(s.recipe == WgradRecipe::DIRECT)
    {
        if(!capsServe(s.label.caps, p))
        {
            return std::nullopt;
        }
        if(s.family != WgradFamily::DENSE)
        {
            return foldedWgradPlan(s, p);
        }
        if(s.twoStage)
        {
            // conv into the fp32 workspace at 0, then the cast into dW.
            const auto wsBytes = F32_BYTES * p.k * p.cpg() * taps;
            auto conv = denseWgradStep(
                s,
                p,
                ho,
                wo,
                dyBytes,
                xBytes,
                {{WgradBuffer::DY, 0}, {WgradBuffer::X, 0}, {WgradBuffer::WORKSPACE, 0}},
                WGRAD_CONV_LAUNCH);
            auto cast = castStep(0, {WgradBuffer::DW, 0}, p.k, p.cpg() * taps, wsBytes, dwBytes);
            if(!conv || !cast)
            {
                return std::nullopt;
            }
            WgradPlan plan;
            plan.steps = {std::move(*conv), std::move(*cast)};
            plan.zeroWsBytes = wsBytes;
            plan.workspaceBytes = wsBytes;
            plan.graphBytes = graphBytes;
            return plan;
        }
        auto step
            = denseWgradStep(s,
                             p,
                             ho,
                             wo,
                             dyBytes,
                             xBytes,
                             {{WgradBuffer::DY, 0}, {WgradBuffer::X, 0}, {WgradBuffer::DW, 0}},
                             "");
        if(!step)
        {
            return std::nullopt;
        }
        WgradPlan plan;
        plan.steps = {std::move(*step)};
        // An atomic binary adds every split's partials into dW; a plain-store one
        // (split 1) writes it whole.
        plan.zeroDw = s.atomic;
        plan.graphBytes = graphBytes;
        return plan;
    }
    if(s.recipe == WgradRecipe::PW || s.recipe == WgradRecipe::PWF)
    {
        // pw_s2_reason: groups 1, no dilation, 1x1, no padding, stride 2.
        if(p.groups != 1 || p.dilH != 1 || p.dilW != 1 || p.kh != 1 || p.kw != 1 || p.padH != 0
           || p.padW != 0 || p.strideH != 2)
        {
            return std::nullopt;
        }
        // pw_s2_problem(p, flat): the 1x1 stride-1 problem over Xs [N][C][Ho][Wo] (pwf:
        // one 1 x Ho*Wo row).
        const auto flat = s.recipe == WgradRecipe::PWF;
        const Problem q{
            p.n, p.c, p.k, flat ? 1 : ho, flat ? ho * wo : wo, 1, 1, 1, 1, 0, 0, 1, 1, 1};
        const auto elements = p.n * p.c * ho * wo;
        const auto xsBytes = ELEMENT_BYTES * elements;
        // subsample_values zeroes dW (z_elems = dW.numel): whole 8-element runs, at most
        // one per Xs element.
        const auto zElements = p.k * p.c;
        if(!capsServe(s.label.caps, q) || zElements % 8 != 0 || zElements / 8 > elements)
        {
            return std::nullopt;
        }
        // two_stage: the conv adds into the fp32 accumulator past Xs, the cast writes dW
        // (the subsample still zeroes dW; the cast overwrites it whole).
        const auto accOffset = alignStaging(xsBytes);
        const auto accBytes = F32_BYTES * zElements;
        const WgradOperand convOut = s.twoStage ? WgradOperand{WgradBuffer::WORKSPACE, accOffset}
                                                : WgradOperand{WgradBuffer::DW, 0};
        auto conv = denseWgradStep(s,
                                   q,
                                   q.ho(),
                                   q.wo(),
                                   dyBytes,
                                   xsBytes,
                                   {{WgradBuffer::DY, 0}, {WgradBuffer::WORKSPACE, 0}, convOut},
                                   WGRAD_CONV_LAUNCH);
        const auto mWo = conv_aot::magicDivision(wo);
        const auto mHo = conv_aot::magicDivision(ho);
        if(!conv || !mWo || !mHo)
        {
            return std::nullopt;
        }
        WgradStep subsample;
        subsample.kernel = WgradKernel::SUBSAMPLE;
        subsample.launchName = WGRAD_SUBSAMPLE_LAUNCH;
        subsample.launch.grid[0] = ceilDiv(elements, SUBSAMPLE_THREADS * SUBSAMPLE_ELEMENTS);
        subsample.launch.block = SUBSAMPLE_THREADS;
        if(!wgradLaunchFits(subsample.launch))
        {
            return std::nullopt;
        }
        subsample.pointers
            = {{WgradBuffer::X, 0}, {WgradBuffer::WORKSPACE, 0}, {WgradBuffer::DW, 0}};
        subsample.args = {wgradI32(elements),
                          wgradI32(p.h),
                          wgradI32(p.w),
                          wgradI32(ho),
                          wgradI32(wo),
                          wgradI32(zElements / 8),
                          mWo->multiplier,
                          mWo->shift,
                          mHo->multiplier,
                          mHo->shift};
        WgradPlan plan;
        plan.steps = {std::move(subsample), std::move(*conv)};
        plan.workspaceBytes = xsBytes;
        if(s.twoStage)
        {
            auto cast = castStep(accOffset, {WgradBuffer::DW, 0}, p.k, p.c, accBytes, dwBytes);
            if(!cast)
            {
                return std::nullopt;
            }
            plan.steps.push_back(std::move(*cast));
            plan.zeroWsOffset = accOffset;
            plan.zeroWsBytes = accBytes;
            plan.workspaceBytes = accOffset + accBytes;
        }
        plan.graphBytes = graphBytes;
        return plan;
    }
    // stem: stem_reason(p), and the stem the label's phase kernel serves.
    const auto t = s.label.caps.kh;
    if(p.groups != 1 || p.strideH != 2 || p.kh != p.kw || p.kh % 2 == 0 || p.padH != p.padW
       || p.dilH != 1 || p.dilW != 1 || p.c > stemMaxC || p.h % 2 != 0 || p.w % 16 != 0
       || ho != p.h / 2 || wo != p.w / 2 || p.kh != 2 * t - 1 || p.padH != t - 1)
    {
        return std::nullopt;
    }
    if(s.split > (s.bf16 ? STEM_MAX_SPLIT_BF16 : STEM_MAX_SPLIT_FP16))
    {
        return std::nullopt;
    }
    // stem_phase_problem: 4C channels over the H/2 x W/2 phase image, T x T, padding
    // ceil(P / 2), stride 1; its output extent is pinned to the phase image.
    const Problem q{p.n,
                    4 * p.c,
                    p.k,
                    p.h / 2,
                    p.w / 2,
                    t,
                    t,
                    1,
                    1,
                    (p.padH + 1) / 2,
                    (p.padH + 1) / 2,
                    1,
                    1,
                    1};
    const auto xpOffset = int64_t{0};
    const auto wpOffset = alignStaging(xBytes);
    const auto wpElements = q.k * q.c * t * t;
    const auto wpBytes = ELEMENT_BYTES * wpElements;
    const auto n16 = p.n * p.c * p.h * p.w / STEM_SPLIT_ELEMENTS;
    WgradStep split;
    split.kernel = WgradKernel::PHASE_SPLIT;
    split.launchName = WGRAD_SPLIT_LAUNCH;
    split.launch.grid[0] = ceilDiv(n16, STEM_THREADS);
    split.launch.block = STEM_THREADS;
    // The split's threads below z8 zero eight dW' elements each: every one of them must
    // be a thread of its grid.
    if(!capsServe(s.label.caps, q) || wpElements % 8 != 0
       || wpElements / 8 > split.launch.grid[0] * STEM_THREADS || wpBytes > OOB_BASE)
    {
        return std::nullopt;
    }
    // two_stage: the conv adds into an fp32 dW' past dW', the cast writes dW' (16-bit),
    // the gather reads it as before.
    const auto accOffset = alignStaging(wpOffset + wpBytes);
    const auto accBytes = F32_BYTES * wpElements;
    auto conv = denseWgradStep(s,
                               q,
                               q.h,
                               q.w,
                               dyBytes,
                               xBytes,
                               {{WgradBuffer::DY, 0},
                                {WgradBuffer::WORKSPACE, xpOffset},
                                {WgradBuffer::WORKSPACE, s.twoStage ? accOffset : wpOffset}},
                               WGRAD_CONV_LAUNCH);
    if(!conv)
    {
        return std::nullopt;
    }
    split.pointers = {{WgradBuffer::X, 0},
                      {WgradBuffer::WORKSPACE, xpOffset},
                      {WgradBuffer::WORKSPACE, wpOffset}};
    split.args = {wgradI32(n16), wgradI32(p.h), wgradI32(p.w), wgradI32(wpElements / 8)};
    WgradStep gather;
    gather.kernel = WgradKernel::GATHER;
    gather.launchName = WGRAD_GATHER_LAUNCH;
    const auto outputs = p.k * p.c * p.kh * p.kw;
    gather.launch.grid[0] = ceilDiv(outputs, STEM_THREADS);
    gather.launch.block = STEM_THREADS;
    if(!wgradLaunchFits(split.launch) || !wgradLaunchFits(gather.launch))
    {
        return std::nullopt;
    }
    gather.pointers = {{WgradBuffer::WORKSPACE, wpOffset}, {WgradBuffer::DW, 0}};
    gather.args = {wgradI32(outputs), wgradI32(p.c)};
    WgradPlan plan;
    plan.steps = {std::move(split), std::move(*conv)};
    plan.workspaceBytes = wpOffset + wpBytes;
    if(s.twoStage)
    {
        auto cast = castStep(
            accOffset, {WgradBuffer::WORKSPACE, wpOffset}, q.k, q.c * t * t, accBytes, wpBytes);
        if(!cast)
        {
            return std::nullopt;
        }
        plan.steps.push_back(std::move(*cast));
        plan.zeroWsOffset = accOffset;
        plan.zeroWsBytes = accBytes;
        plan.workspaceBytes = accOffset + accBytes;
    }
    plan.steps.push_back(std::move(gather));
    plan.graphBytes = graphBytes;
    return plan;
}

/// The launches @p plan runs from the kernel's `sources` (make_conv_nchw_native_kdp's
/// RECIPE_LAUNCHES): none for a single-launch plan.
inline std::set<std::string> planLaunchNames(const WgradPlan& plan)
{
    std::set<std::string> names;
    for(const auto& step : plan.steps)
    {
        if(!step.launchName.empty())
        {
            names.insert(step.launchName);
        }
    }
    return names;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
