// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file ConvNchwNativeGeometry.hpp
/// Native-NCHW direct conv instances of the gfx950 conv AOT engines: rocKE's
/// direct_nchw_* kernels (rocke/library/kernels/common/conv_direct_nchw_*.py), which read
/// X / dY and write Y / dX in NCHW as the graph holds them. Only the filter is staged per
/// call (KCYX to KRSC through the engines' NCHW transposes, zero-padded where a c_mask
/// binary needs it).
///
/// A native instance's descriptor names the kernel by its rocKE KernelIdentity label
/// (instance_id, kernels/conv/kernel_label.py). The label holds the baked capabilities
/// (filter, padding, stride, dilation, channels per group) and the tuning knobs that
/// leave the spec defaults; this header parses it and restates, per family, the rules
/// rocKE's plan_for (benchmarks/common/direct_kernel_sweep.py) applies on the real
/// problem: identity_supports_problem, direct_spec_for_problem (the spec's validate() on
/// the problem) and the launch geometry. Rules that read only the spec and the baked
/// capabilities hold for every packaged binary (convolution_nchw_native.py validated them
/// at pack time) and are not restated. tools/nchw_native_harness proves this header equal
/// to the Python over every catalog entry and graph of the corpus.
///
/// Pure C++ (no HIP), so the harness compiles it alone.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
{

/// Every operand offset of the native kernels is an i32 buffer offset below the
/// masked-access base (_OOB_BASE in the kernel modules).
constexpr int64_t OOB_BASE = 0x7F000000;
/// kernel_family of a native-NCHW instance in the conv AOT KMDs (0 implicit GEMM, 1 NHWC
/// direct; KERNEL_FAMILY_NATIVE_NCHW in convolution_nchw_native.py).
constexpr int64_t KERNEL_FAMILY = 2;
constexpr int64_t ELEMENT_BYTES = 2; // fp16 and bf16
constexpr int64_t WAVE_SIZE = 64;
constexpr int64_t ALIGN = 8; // 16-bit elements in 16 bytes
/// direct_split_reduce (DirectSplitReduceSpec.threads, _REDUCE_VEC).
constexpr int64_t SPLIT_REDUCE_THREADS = 256;
constexpr int64_t SPLIT_REDUCE_VECTOR = 8;

/// The capabilities a direct identity bakes (KernelIdentity filter_*, pad_*, stride_*,
/// dilation_*, cpg, kpg; a channel count of 0 is taken at run time).
struct Caps
{
    int64_t kh = 0;
    int64_t kw = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t strideH = 0;
    int64_t strideW = 0;
    int64_t dilH = 0;
    int64_t dilW = 0;
    int64_t cpg = 0;
    int64_t kpg = 0;
};

/// A parsed direct-conv label:
/// <direction>-<algorithm>-<dtype>-2d-f<KH>x<KW>-p<H>x<W>-s<H>x<W>-d<H>x<W>-c<cpg>k<kpg>
/// -<key=value>...-wave<N>-<arch>-<llvm flavor>.
struct Label
{
    std::string direction;
    std::string algorithm;
    std::string dtype;
    Caps caps;
    std::map<std::string, std::string, std::less<>> knobs;
    int64_t waveSize = 0;
    std::string arch;
};

namespace detail
{

inline std::optional<int64_t> parseInt(std::string_view text)
{
    int64_t value = 0;
    if(text.empty())
    {
        return std::nullopt;
    }
    const auto* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if(result.ec != std::errc() || result.ptr != end)
    {
        return std::nullopt;
    }
    return value;
}

/// "<prefix><a>x<b>" -> (a, b).
inline bool parsePair(std::string_view token, char prefix, int64_t& a, int64_t& b)
{
    if(token.size() < 4 || token.front() != prefix)
    {
        return false;
    }
    token.remove_prefix(1);
    const auto x = token.find('x');
    if(x == std::string_view::npos)
    {
        return false;
    }
    const auto first = parseInt(token.substr(0, x));
    const auto second = parseInt(token.substr(x + 1));
    if(!first || !second)
    {
        return false;
    }
    a = *first;
    b = *second;
    return true;
}

inline int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

} // namespace detail

/// @p text as a direct-conv label, or nullopt for any other form (an implicit-GEMM
/// label, a tag this parser does not know, a 3-D label).
inline std::optional<Label> parseLabel(std::string_view text)
{
    std::vector<std::string_view> tokens;
    size_t start = 0;
    while(start <= text.size())
    {
        const auto dash = text.find('-', start);
        const auto end = dash == std::string_view::npos ? text.size() : dash;
        tokens.push_back(text.substr(start, end - start));
        if(dash == std::string_view::npos)
        {
            break;
        }
        start = dash + 1;
    }
    // direction, algorithm, dtype, 2d, f, p, s, d, ck, wave, arch, flavor at least.
    if(tokens.size() < 12 || tokens[3] != "2d")
    {
        return std::nullopt;
    }
    Label label;
    label.direction = std::string(tokens[0]);
    label.algorithm = std::string(tokens[1]);
    label.dtype = std::string(tokens[2]);
    auto& caps = label.caps;
    if(!detail::parsePair(tokens[4], 'f', caps.kh, caps.kw)
       || !detail::parsePair(tokens[5], 'p', caps.padH, caps.padW)
       || !detail::parsePair(tokens[6], 's', caps.strideH, caps.strideW)
       || !detail::parsePair(tokens[7], 'd', caps.dilH, caps.dilW))
    {
        return std::nullopt;
    }
    const auto channels = tokens[8];
    const auto k = channels.find('k');
    if(channels.size() < 4 || channels.front() != 'c' || k == std::string_view::npos)
    {
        return std::nullopt;
    }
    const auto cpg = detail::parseInt(channels.substr(1, k - 1));
    const auto kpg = detail::parseInt(channels.substr(k + 1));
    if(!cpg || !kpg)
    {
        return std::nullopt;
    }
    caps.cpg = *cpg;
    caps.kpg = *kpg;
    const auto n = tokens.size();
    const auto wave = tokens[n - 3];
    if(wave.substr(0, 4) != "wave")
    {
        return std::nullopt;
    }
    const auto waveSize = detail::parseInt(wave.substr(4));
    if(!waveSize)
    {
        return std::nullopt;
    }
    label.waveSize = *waveSize;
    label.arch = std::string(tokens[n - 2]);
    for(size_t i = 9; i + 3 < n; ++i)
    {
        const auto token = tokens[i];
        const auto eq = token.find('=');
        if(eq == std::string_view::npos || eq == 0 || token.front() == '@')
        {
            return std::nullopt;
        }
        label.knobs.emplace(std::string(token.substr(0, eq)), std::string(token.substr(eq + 1)));
    }
    return label;
}

/// One forward-direction convolution problem as rocKE's DirectConvProblem holds it, in
/// hipDNN's terms: C and K are totals over the groups.
struct Problem
{
    int64_t n;
    int64_t c;
    int64_t k;
    int64_t h;
    int64_t w;
    int64_t kh;
    int64_t kw;
    int64_t strideH;
    int64_t strideW;
    int64_t padH;
    int64_t padW;
    int64_t dilH;
    int64_t dilW;
    int64_t groups;

    int64_t cpg() const
    {
        return c / groups;
    }
    int64_t kpg() const
    {
        return k / groups;
    }
    /// DirectConvProblem.Ho / Wo: Python's floor division, so a filter wider than the
    /// padded input gives an extent below 1 (which every family refuses).
    int64_t ho() const
    {
        return floorDiv(h + 2 * padH - (kh - 1) * dilH - 1, strideH) + 1;
    }
    int64_t wo() const
    {
        return floorDiv(w + 2 * padW - (kw - 1) * dilW - 1, strideW) + 1;
    }

private:
    static int64_t floorDiv(int64_t a, int64_t b)
    {
        const auto q = a / b;
        return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
    }
};

/// One launch: grid and the workgroup size along x.
struct Launch
{
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 0;
};

/// The forward direct-conv kernarg block after the six leading arguments
/// (conv_direct_arg_names(direction="fwd") in conv_abi.py): ConvArgs.to_launch_values of
/// a DirectConvProblem. The strides are the NHWC-named block rocKE fills for every
/// direct kernel; the native kernels read their NCHW tensors from the extents.
using DirectKernargs = std::array<int32_t, 14>;

/// ConvArgs.from_problem(problem, direction="fwd").to_launch_values(..)[6:].
inline DirectKernargs directKernargs(int64_t n,
                                     int64_t h,
                                     int64_t w,
                                     int64_t ho,
                                     int64_t wo,
                                     int64_t groups,
                                     int64_t c,
                                     int64_t k)
{
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    return DirectKernargs{i32(n),
                          i32(h),
                          i32(w),
                          i32(ho),
                          i32(wo),
                          i32(groups),
                          i32(c),
                          i32(k),
                          i32(h * w * c),
                          i32(w * c),
                          i32(c),
                          i32(ho * wo * k),
                          i32(wo * k),
                          i32(k)};
}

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
    DENSE,     // direct_nchw_fwd (incl. grouped, c_tail, c_mask, w_tail, persist, smallk)
    DEPTHWISE, // direct_nchw_dw_fwd
    WINO23,    // direct_nchw_wino23 (fused filter transform, ft=true)
    PATCH,     // direct_nchw_patch_fwd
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
    // DirectNchwDwFwdSpec
    int64_t tileH = 16;
    int64_t tileW = 32;
    int64_t rows = 2;
    int64_t vec = 4;
    int64_t planes = 4;
    bool mfma = false;
    // NchwWino23Spec
    int64_t nb = 2;
    int64_t waves = 4;
    int64_t resident = 0;
    int64_t occ = 1;
    bool ft = false;
    bool grp = false;
    bool tw2 = false;
    bool blk = false;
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

/// Reads every knob of @p label into @p out through @p read (one call per knob the
/// family's spec takes); false when the label holds a knob the family does not take or
/// a value of the wrong form.
class KnobReader
{
public:
    explicit KnobReader(const Label& label)
        : _label(label)
    {
    }

    void integer(const char* name, int64_t& field)
    {
        const auto it = _label.knobs.find(name);
        if(it == _label.knobs.end())
        {
            return;
        }
        ++_used;
        const auto value = parseInt(it->second);
        if(!value)
        {
            _ok = false;
            return;
        }
        field = *value;
    }

    void flag(const char* name, bool& field)
    {
        const auto it = _label.knobs.find(name);
        if(it == _label.knobs.end())
        {
            return;
        }
        ++_used;
        if(it->second == "true")
        {
            field = true;
        }
        else if(it->second == "false")
        {
            field = false;
        }
        else
        {
            _ok = false;
        }
    }

    /// A knob that only shapes the code (LDS layout, scheduling): present or not, its
    /// value does not reach the launch.
    void compileOnly(const char* name)
    {
        if(_label.knobs.count(name) != 0)
        {
            ++_used;
        }
    }

    std::string text(const char* name, const std::string& fallback) const
    {
        const auto it = _label.knobs.find(name);
        return it == _label.knobs.end() ? fallback : it->second;
    }

    bool complete() const
    {
        return _ok && _used == _label.knobs.size();
    }

private:
    const Label& _label;
    size_t _used = 0;
    bool _ok = true;
};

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
        read.integer("persist", instance.persist);
        read.integer("num_cus", instance.numCus);
        read.flag("grouped", instance.grouped);
        read.flag("c_mask", instance.cMask);
        read.flag("c_tail", instance.cTail);
        read.flag("w_tail", instance.wTail);
        read.flag("smallk", instance.smallk);
        read.flag("w_kcyx", instance.wKcyx);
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
    else if(label->algorithm == "direct_nchw_wino23")
    {
        instance.family = FwdFamily::WINO23;
        read.integer("nb", instance.nb);
        read.integer("waves", instance.waves);
        read.integer("resident", instance.resident);
        read.integer("occ", instance.occ);
        read.integer("num_cus", instance.numCus);
        read.flag("ft", instance.ft);
        read.flag("grp", instance.grp);
        read.flag("tw2", instance.tw2);
        read.flag("blk", instance.blk);
        for(const auto* name : {"lds_u", "st32", "rowwise", "pf", "xcd"})
        {
            read.compileOnly(name);
        }
        // The fused filter transform only: the pre-kernel form needs a filter workspace
        // and a second launch, which no packaged instance takes. fp16 only.
        if(!instance.ft || instance.bf16)
        {
            return std::nullopt;
        }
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

/// The kernarg names of direct_nchw_subsample2 after X, Xs and Z
/// (subsample_signature in conv_direct_nchw_phase.py).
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
    return p.strideH == p.strideW && caps.kh == p.kh && caps.kw == p.kw
           && caps.strideH == p.strideH && caps.strideW == p.strideW && caps.dilH == p.dilH
           && caps.dilW == p.dilW && caps.padH == p.padH && caps.padW == p.padW
           && (caps.cpg == 0 || caps.cpg == p.cpg()) && (caps.kpg == 0 || caps.kpg == p.kpg());
}

/// DirectNchwFwdSpec.validate() (and smallk_reason) on the problem: the rules that read
/// the problem's extents and channel counts.
inline bool denseServes(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    const auto cpg = p.cpg();
    const auto kpg = p.kpg();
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
    if(s.cMask)
    {
        if(cpg % ALIGN == 0)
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
    if((cpg / s.ck) % s.splitC != 0)
    {
        return false;
    }
    if(s.splitC > 1 && 4 * s.splitC * p.n * p.k * ho * wo > OOB_BASE)
    {
        return false;
    }
    if(s.wTail ? p.w % ALIGN == 0 : p.w % ALIGN != 0)
    {
        return false;
    }
    const auto big = std::max({ELEMENT_BYTES * p.n * p.c * p.h * p.w,
                               ELEMENT_BYTES * p.c * p.k * p.kh * p.kw,
                               ELEMENT_BYTES * p.n * p.k * ho * wo});
    return big + ELEMENT_BYTES * s.ck * p.h * p.w <= OOB_BASE;
}

inline Launch denseLaunch(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    // DirectNchwFwdSpec.grid / threads_per_block.
    const auto kTiles
        = s.grouped ? p.groups * ceilDiv(p.kpg(), s.tileK) : ceilDiv(p.k, s.tileK);
    const auto tiles = ceilDiv(wo, s.tileJ) * ceilDiv(ho, s.tileI) * p.n * kTiles;
    Launch launch;
    launch.grid[0] = s.persist != 0 ? std::min(tiles * s.splitC, s.persist * s.numCus)
                                    : tiles * s.splitC;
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
    launch.grid[0]
        = ceilDiv(wo, s.tileW) * ceilDiv(ho, s.tileH) * ceilDiv(p.n * p.c, s.planes);
    const auto perPlane
        = s.mfma ? s.rows * WAVE_SIZE : (s.tileH / s.rows) * (s.tileW / s.vec);
    launch.block = s.planes * perPlane;
    return launch;
}

/// NchwWino23Spec.validate() on the problem (3x3 / stride 1 / dilation 1 / padding baked).
inline bool wino23Serves(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    if(p.groups != 1 && !s.grp)
    {
        return false;
    }
    if(s.grp && p.cpg() % ALIGN != 0)
    {
        return false;
    }
    if(p.c % ALIGN != 0)
    {
        return false;
    }
    if(s.resident != 0 && (s.grp ? p.cpg() : p.c) > 32 * s.resident)
    {
        return false;
    }
    if(ho < 1 || wo < 1)
    {
        return false;
    }
    const auto xBytes = p.n * p.c * p.h * p.w * ELEMENT_BYTES;
    const auto yBytes = p.n * p.k * ho * wo * ELEMENT_BYTES;
    return std::max(xBytes, yBytes) < OOB_BASE;
}

inline Launch wino23Launch(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    // NchwWino23Spec.grid / threads_per_block.
    auto kTiles = ceilDiv(p.k, 16 * s.nb);
    if(s.grp)
    {
        kTiles = p.groups * ceilDiv(p.kpg(), 16 * s.nb);
    }
    const auto tiles = s.tw2 ? p.n * ceilDiv(ho, 2) * ceilDiv(ceilDiv(wo, 2), 2)
                             : p.n * ceilDiv(ho, 2) * ceilDiv(wo, 2);
    const auto tileBlocks = ceilDiv(tiles, 16 * s.waves);
    Launch launch;
    launch.block = s.waves * WAVE_SIZE;
    if(s.resident != 0 && s.blk)
    {
        launch.grid = {s.numCus * s.occ, 1, 1};
    }
    else if(s.resident != 0)
    {
        const auto perK = std::max<int64_t>(s.numCus * s.occ / kTiles, 1);
        launch.grid = {std::min(perK, tileBlocks), kTiles, 1};
    }
    else
    {
        launch.grid = {tileBlocks, kTiles, 1};
    }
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
    return big < OOB_BASE;
}

inline Launch patchLaunch(const FwdInstance& s, const Problem& p, int64_t ho, int64_t wo)
{
    // DirectNchwPatchFwdSpec.grid: (N*Ho*Wo / block_m) x (K / block_n) MFMA blocks.
    constexpr int64_t ATOM = 32;
    Launch launch;
    launch.grid[0] = ceilDiv(p.n * ho * wo, s.wavesM * s.tm * ATOM)
                     * ceilDiv(p.k, s.wavesN * s.tn * ATOM);
    launch.block = s.wavesM * s.wavesN * WAVE_SIZE;
    return launch;
}

/// The hardware launch limits: a grid of at most 2^32 - 1 work-items per axis and
/// i32 kernargs.
inline bool launchFits(const Launch& launch)
{
    constexpr int64_t MAX_ITEMS = std::numeric_limits<uint32_t>::max();
    return launch.block >= 1 && launch.block <= 1024 && launch.grid[0] >= 1
           && launch.grid[1] >= 1 && launch.grid[2] >= 1
           && launch.grid[0] * launch.block <= MAX_ITEMS && launch.grid[1] <= 65535
           && launch.grid[2] <= 65535;
}

} // namespace detail

inline std::optional<FwdPlan> directFwdPlan(const FwdInstance& instance, const Problem& p);

/// The pw: plan: pw_s2_reason(p) holds -- groups 1, no
/// dilation, 1x1, no padding, stride 2 -- and the label's kernel serves the flat problem
/// N x C x 1 x (Ho*Wo).
inline std::optional<FwdPlan> pwFwdPlan(const FwdInstance& instance, const Problem& p)
{
    using namespace detail;
    if(p.groups != 1 || p.dilH != 1 || p.dilW != 1 || p.kh != 1 || p.kw != 1 || p.padH != 0
       || p.padW != 0 || p.strideH != 2 || p.strideW != 2 || p.n < 1 || p.c < 1 || p.h < 1
       || p.w < 1)
    {
        return std::nullopt;
    }
    const auto ho = p.ho();
    const auto wo = p.wo();
    const Problem flat{p.n, p.c, p.k, 1, ho * wo, 1, 1, 1, 1, 0, 0, 1, 1, 1};
    auto plan = directFwdPlan(instance, flat);
    const auto mWo = conv_aot::magicDivision(wo);
    const auto mHo = conv_aot::magicDivision(ho);
    if(!plan || plan->reduce || !mWo || !mHo)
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
    if(!launchFits(subsample.launch) || ELEMENT_BYTES * p.n * p.c * p.h * p.w > OOB_BASE)
    {
        return std::nullopt;
    }
    plan->subsample = subsample;
    plan->graphBytes[0] = ELEMENT_BYTES * p.n * p.c * p.h * p.w;
    return plan;
}

/// The plan of @p instance on @p problem, or nullopt where rocKE's plan_for refuses the
/// binary (and where its launch would leave the i32 ABI or the hardware grid).
inline std::optional<FwdPlan> fwdPlan(const FwdInstance& instance, const Problem& p)
{
    return instance.recipe == FwdRecipe::PW ? pwFwdPlan(instance, p) : directFwdPlan(instance, p);
}

/// The plan of the label's own kernel on @p p (fwdPlan without a recipe).
inline std::optional<FwdPlan> directFwdPlan(const FwdInstance& instance, const Problem& p)
{
    using namespace detail;
    if(p.n < 1 || p.c < 1 || p.k < 1 || p.h < 1 || p.w < 1 || p.groups < 1
       || p.c % p.groups != 0 || p.k % p.groups != 0 || p.strideH < 1 || p.strideW < 1
       || p.dilH < 1 || p.dilW < 1 || p.padH < 0 || p.padW < 0
       || !capsServe(instance.label.caps, p))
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
    const auto xBytes = ELEMENT_BYTES * p.n * p.c * p.h * p.w;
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
    case FwdFamily::WINO23:
        if(!wino23Serves(instance, p, ho, wo))
        {
            return std::nullopt;
        }
        plan.conv = wino23Launch(instance, p, ho, wo);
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
        // plan_for: the conv pass writes [split_c, N, K, Ho, Wo] fp32 partial sums, then
        // direct_split_reduce folds them over the flat problem N=H=W=1, cpg 8,
        // kpg = N*K*Ho*Wo.
        plan.splitWorkspaceBytes = 4 * instance.splitC * p.n * p.k * ho * wo;
        plan.convBytes[2] = plan.splitWorkspaceBytes;
        const auto outputs = p.n * p.k * ho * wo;
        Launch reduce;
        reduce.grid[0] = ceilDiv(outputs, SPLIT_REDUCE_THREADS * SPLIT_REDUCE_VECTOR);
        reduce.block = SPLIT_REDUCE_THREADS;
        if(!launchFits(reduce))
        {
            return std::nullopt;
        }
        plan.reduce = reduce;
        plan.reduceArgs = directKernargs(1, 1, 1, 1, 1, 1, ALIGN, outputs);
        plan.reduceBytes = {plan.splitWorkspaceBytes, plan.weightBytes, yBytes};
    }
    return plan;
}

/// Where the per-call filter staging of a plan lives in the workspace, after the
/// kernel's own (split-C) region: the kernel's KRSC filter, and, for a padded one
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

/// The staging alignment of the engines' NCHW copies (conv_nchw::STAGING_ALIGNMENT).
constexpr int64_t STAGING_ALIGNMENT = 256;

inline int64_t alignStaging(int64_t bytes)
{
    return detail::ceilDiv(bytes, STAGING_ALIGNMENT) * STAGING_ALIGNMENT;
}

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
