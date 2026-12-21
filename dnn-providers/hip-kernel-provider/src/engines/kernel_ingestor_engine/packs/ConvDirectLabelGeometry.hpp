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

#include "engines/kernel_ingestor_engine/packs/ConvDirectProblem.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"

/// @file ConvDirectLabelGeometry.hpp
/// Generic label instances of the gfx950 conv AOT engines (kernel_family 3, layout NHWC;
/// rocke/library/builders/common/convolution_direct_label.py): rocKE NHWC direct kernels
/// the engines' specs do not describe. The descriptor names the kernel by its rocKE
/// KernelIdentity label (instance_id); this header parses it and restates, per family, what
/// rocKE's plan_for (benchmarks/common/direct_kernel_sweep.py) does on the real problem:
/// identity_supports_problem (the baked capabilities), direct_spec_for_problem (the
/// spec's validate() rules that read the problem) and the launch geometry. Rules that read
/// only the label hold for every packaged binary (checked at pack time) and are not
/// restated. Every family takes the direct-conv kernarg block of ConvArgs.from_problem;
/// all tensors are NHWC (the engines stage NCHW graphs through their transposes).
///
/// Families: direct_fwd_tap1d_mfma, direct_fwd_smallc_mfma, direct_fwd_smallk_mfma,
/// direct_fwd_rowstream_mfma, direct_fwd_pp_mfma (forward engine) and
/// direct_dgrad_pp_mfma (dgrad engine: one forward launch over the transposed problem,
/// dY in, dX out, reading the dgrad's own filter).
///
/// Pure C++ (no HIP); tools/direct_label_harness proves it equal to the Python.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_direct_label
{

/// kernel_family of a generic label instance (KERNEL_FAMILY_DIRECT_LABEL).
constexpr int64_t KERNEL_FAMILY = 3;
constexpr int64_t WAVE_SIZE = 64;
/// The i32 buffer range of every family's byte offsets (rocKE I32_MAX), lowered to the
/// engines' masked-access bound so no operand reaches the redirected offset.
constexpr int64_t MAX_TENSOR_BYTES = 0x7F000000;

enum class Family
{
    TAP1D,
    SMALLC,
    SMALLK,
    ROWSTREAM,
    PP_FWD,
    PP_DGRAD,
    /// direct_depthwise_win: the windowed Toeplitz MFMA dgrad kernel run forward
    /// (DirectDepthwiseDgradWindowedSpec(fwd=True, mfma=True) on dw_win_fwd_problem).
    WIN_FWD,
    /// direct_depthwise_dgrad_win: the windowed depthwise / grouped dgrad (dgrad ABI).
    WIN_DGRAD,
    /// direct_fwd_rr_mfma: two launches, the weight format (direct_fwd_rr_wfmt) into the
    /// workspace, then the persistent conv reading it.
    RR,
    /// direct_dgrad_smallc_mfma: the small-C stride-1 dgrad (GEMM over the flattened
    /// filter into an LDS column tile, col2im in LDS; dgrad ABI, C baked).
    SMALLC_DGRAD,
};

/// Which kernarg block a plan's launch takes (conv_direct_arg_names(direction=...)).
enum class Abi
{
    FWD,
    DGRAD,
};

/// A parsed instance: the label and the spec fields the launch reads (the spec dataclass
/// defaults where the label leaves a knob out).
struct Instance
{
    Family family = Family::TAP1D;
    conv_nchw_native::Label label;
    // tap1d (FwdTap1dMfmaSpec)
    int64_t bk = 128;
    int64_t nwv = 8;
    int64_t seg = 9;
    int64_t ck = 64;
    bool one = false;
    // smallc (FwdSmallcMfmaSpec)
    int64_t wavesK = 1;
    int64_t wavesP = 4;
    int64_t tilesK = 4;
    int64_t tilesP = 2;
    int64_t outH = 4;
    int64_t outW = 32;
    int64_t tilesPerBlock = 1;
    /// smallc patch: the stride == filter stem kernel, whose 8-channel (quad: 16) output
    /// stores need K % 8 (quad: K % 16).
    bool patch = false;
    bool quad = false;
    // smallk (FwdSmallkMfmaSpec; outH / outW shared, defaults 16 / 16)
    int64_t waves = 4;
    // rowstream (FwdRowstreamMfmaSpec)
    int64_t c = 64;
    int64_t k = 64;
    int64_t pw = 32;
    int64_t hs = 8;
    // pp (PpMfmaSpec)
    int64_t blockK = 128;
    // windowed (DirectDepthwiseDgradWindowedSpec; blockH shared default 8)
    int64_t blockH = 8;
    int64_t blockW = 8;
    int64_t blockWaves = 1;
    int64_t chPerLane = 1;
    int64_t wFold = 1;
    bool mfma = false;
    bool dense = false;
    // rr (FwdRrMfmaSpec)
    int64_t kw16 = 4;
    bool oddC = false;
    bool k4w = false;
    bool cTail = false;
    bool oneC = false;
    bool grp = false;
    /// rr chunk: the tile's 32 columns are 4 slots of 8 columns over the (image, chunk) axis.
    bool chunk = false;
    /// rr wt8: the dgrad engine's weight format runs one thread per 8 x 8 (C, K) block.
    bool wt8 = false;
};

namespace detail
{

using conv_nchw_native::detail::ceilDiv;

using conv_nchw_native::detail::KnobReader;

} // namespace detail

/// @p text as a generic label instance, or nullopt (another form, an unknown family or
/// knob, a malformed value).
inline std::optional<Instance> parseInstance(std::string_view text)
{
    auto label = conv_nchw_native::parseLabel(text);
    if(!label || label->waveSize != WAVE_SIZE || label->arch != "gfx950"
       || (label->dtype != "fp16" && label->dtype != "bf16"))
    {
        return std::nullopt;
    }
    Instance s;
    s.label = *label;
    detail::KnobReader r(s.label);
    const auto& a = s.label.algorithm;
    if(s.label.direction == "fwd" && a == "direct_fwd_tap1d_mfma")
    {
        s.family = Family::TAP1D;
        r.integer("bk", s.bk);
        r.integer("nwv", s.nwv);
        r.integer("seg", s.seg);
        r.integer("ck", s.ck);
        r.flag("one", s.one);
    }
    else if(s.label.direction == "fwd" && a == "direct_fwd_smallc_mfma")
    {
        s.family = Family::SMALLC;
        r.integer("waves_k", s.wavesK);
        r.integer("waves_p", s.wavesP);
        r.integer("tiles_k", s.tilesK);
        r.integer("tiles_p", s.tilesP);
        r.integer("out_h", s.outH);
        r.integer("out_w", s.outW);
        r.integer("tiles_per_block", s.tilesPerBlock);
        bool nt = false;
        r.flag("patch", s.patch);
        r.flag("quad", s.quad);
        r.flag("nt", nt);
        r.compileOnly("prefetch");
        // nt / quad are patch-mode fields (fwd_smallc_mfma_reason).
        if(!s.patch && (s.quad || nt))
        {
            return std::nullopt;
        }
    }
    else if(s.label.direction == "fwd" && a == "direct_fwd_smallk_mfma")
    {
        s.family = Family::SMALLK;
        s.outH = 16;
        s.outW = 16;
        r.integer("waves", s.waves);
        r.integer("out_h", s.outH);
        r.integer("out_w", s.outW);
    }
    else if(s.label.direction == "fwd" && a == "direct_fwd_rowstream_mfma")
    {
        s.family = Family::ROWSTREAM;
        r.integer("c", s.c);
        r.integer("k", s.k);
        r.integer("pw", s.pw);
        r.integer("hs", s.hs);
    }
    else if(s.label.direction == "fwd" && a == "direct_fwd_pp_mfma")
    {
        s.family = Family::PP_FWD;
        r.integer("block_k", s.blockK);
    }
    else if(s.label.direction == "dgrad" && a == "direct_dgrad_pp_mfma")
    {
        s.family = Family::PP_DGRAD;
        r.integer("block_k", s.blockK);
    }
    else if(s.label.direction == "dgrad" && a == "direct_dgrad_smallc_mfma")
    {
        // DgradSmallcMfmaSpec defaults: waves 4, out_h 4, out_w 16, ck 64.
        s.family = Family::SMALLC_DGRAD;
        s.waves = 4;
        s.outH = 4;
        s.outW = 16;
        s.ck = 64;
        r.integer("waves", s.waves);
        r.integer("out_h", s.outH);
        r.integer("out_w", s.outW);
        r.integer("ck", s.ck);
        if(s.label.caps.cpg < 1 || s.label.caps.kpg != 0)
        {
            return std::nullopt;
        }
    }
    else if((s.label.direction == "fwd" && a == "direct_depthwise_win")
            || (s.label.direction == "dgrad" && a == "direct_depthwise_dgrad_win"))
    {
        s.family = s.label.direction == "fwd" ? Family::WIN_FWD : Family::WIN_DGRAD;
        r.integer("block_h", s.blockH);
        r.integer("block_w", s.blockW);
        r.integer("block_waves", s.blockWaves);
        r.integer("ch_per_lane", s.chPerLane);
        r.integer("w_fold", s.wFold);
        r.flag("mfma", s.mfma);
        r.flag("dense", s.dense);
        r.compileOnly("dot2");
        r.compileOnly("prefetch_rows");
        r.compileOnly("lds_swz");
        r.compileOnly("xcd_tiles");
        if(s.family == Family::WIN_FWD)
        {
            s.mfma = true;
        }
        // The channel counts are baked (the grouped rules are then pack-time ones).
        if(s.label.caps.cpg < 1 || s.label.caps.kpg < 1 || s.blockH < 1 || s.blockW < 1
           || s.blockWaves < 1 || s.chPerLane < 1 || s.wFold < 1)
        {
            return std::nullopt;
        }
    }
    else if(s.label.direction == "fwd" && a == "direct_fwd_rr_mfma")
    {
        s.family = Family::RR;
        bool unfold = false;
        r.integer("kw16", s.kw16);
        r.flag("odd_c", s.oddC);
        r.flag("k4w", s.k4w);
        r.flag("c_tail", s.cTail);
        r.flag("one_c", s.oneC);
        r.flag("grp", s.grp);
        r.flag("unfold", unfold);
        r.flag("chunk", s.chunk);
        r.flag("wt8", s.wt8);
        r.compileOnly("c64");
        r.compileOnly("xcd");
        // unfold runs a 1xS layer as Sx1 over a reshaped problem the engine does not stage.
        if(unfold || (s.kw16 != 4 && s.kw16 != 3 && s.kw16 != 2))
        {
            return std::nullopt;
        }
    }
    else
    {
        return std::nullopt;
    }
    if(!r.complete())
    {
        return std::nullopt;
    }
    // Positive divisors and tile extents (the pack-time validation proved the rest).
    if(s.bk < 32 || s.nwv < 1 || s.seg < 1 || s.ck < 1 || s.wavesK < 1 || s.wavesP < 1
       || s.tilesK < 1 || s.tilesP < 1 || s.outH < 1 || s.outW < 1 || s.tilesPerBlock < 1
       || s.waves < 1 || s.k < 16 || s.pw < 1 || s.hs < 1 || s.blockK < 1)
    {
        return std::nullopt;
    }
    return s;
}

using conv_nchw_native::DirectProblem;

/// One launch: grid, workgroup size along x, and the 14 i32 values after (A*, B*, D*,
/// A_bytes, B_bytes, D_bytes) of the forward direct-conv ABI
/// (ConvArgs.from_problem(problem, "fwd").to_launch_values(..)[6:]).
struct Plan
{
    Abi abi = Abi::FWD;
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 0;
    std::array<int32_t, 14> kernargs{};
    /// rr: the weight-format launch run first (direct_fwd_rr_wfmt: W in, the formatted
    /// weights at workspace offset 0 out; its i32 arguments are C and K per group), and the
    /// bytes of the formatted weights the conv then reads as its filter.
    std::optional<std::array<int64_t, 3>> wfmtGrid = std::nullopt;
    int64_t wfmtBlock = 256;
    std::array<int32_t, 2> wfmtArgs{};
    int64_t workspaceBytes = 0;
};

namespace detail
{

using conv_nchw_native::capsServe;
using conv_nchw_native::directProblem;

/// problem_dims_reason plus the i32 tensor bounds every family checks.
inline bool dimsServe(const DirectProblem& p)
{
    if(p.n < 1 || p.h < 1 || p.w < 1 || p.groups < 1 || p.cpg < 1 || p.kpg < 1 || p.kh < 1
       || p.kw < 1 || p.ho() < 1 || p.wo() < 1)
    {
        return false;
    }
    const auto x = 2 * p.n * p.h * p.w * p.totalC();
    const auto y = 2 * p.n * p.ho() * p.wo() * p.totalK();
    const auto w = 2 * p.totalK() * p.kh * p.kw * p.cpg;
    return std::max({x, y, w}) <= MAX_TENSOR_BYTES;
}

/// The *_tile_efficiency >= 0.5 gate: real work at least half the padded tile grid.
inline bool halfReal(int64_t real, int64_t padded)
{
    return 2 * real >= padded;
}

inline Plan fwdPlanOf(const DirectProblem& p, std::array<int64_t, 3> grid, int64_t block)
{
    Plan plan;
    plan.grid = grid;
    plan.block = block;
    plan.kernargs = conv_nchw_native::directKernargs(
        p.n, p.h, p.w, p.ho(), p.wo(), p.groups, p.totalC(), p.totalK());
    return plan;
}

/// The windowed kernel's launch on its spec problem @p q (dw_win_fwd_problem of the
/// forward problem, or the dgrad problem itself): DirectDepthwiseDgradWindowedSpec.grid()
/// and the problem rules of _depthwise_dgrad_win_check.
inline std::optional<std::pair<std::array<int64_t, 3>, int64_t>>
    windowedLaunch(const Instance& s, const DirectProblem& q)
{
    constexpr int64_t MFMA_CH = 8; // DW_DGRAD_MFMA_CH
    constexpr int64_t DENSE_CH = 16; // DW_WIN_DENSE_CH
    constexpr int64_t MAX_TENSOR = (int64_t{1} << 30) - 1; // DW_DGRAD_WIN_MAX_TENSOR_BYTES
    constexpr int64_t MAX_GRID = 65535; // DIRECT_MAX_GRID_DIM
    if(q.padH < 0 || q.ho() <= 0 || q.wo() <= 0)
    {
        return std::nullopt;
    }
    const bool grouped = q.cpg > 1;
    if(s.mfma && !grouped && q.groups % MFMA_CH != 0)
    {
        return std::nullopt;
    }
    if(!s.mfma && q.groups % s.chPerLane != 0)
    {
        return std::nullopt;
    }
    const auto dy = q.n * q.ho() * q.wo() * q.totalC() * 2;
    const auto dx = q.n * q.h * q.w * q.totalC() * 2;
    if(std::max(dy, dx) > MAX_TENSOR)
    {
        return std::nullopt;
    }
    const auto threads = s.blockWaves * WAVE_SIZE;
    const auto mfmaCh = s.dense ? DENSE_CH : MFMA_CH;
    const auto blockCh = s.mfma ? s.blockWaves * mfmaCh : threads * s.chPerLane;
    int64_t tileW = s.blockW;
    if(s.mfma)
    {
        tileW = (s.dense ? 16 : 32) / s.wFold;
    }
    const auto nTiles = s.mfma ? ceilDiv(q.n, s.wFold) : q.n;
    const auto hTiles = ceilDiv(q.h, s.blockH);
    if(tileW < 1 || nTiles * hTiles > MAX_GRID)
    {
        return std::nullopt;
    }
    return std::make_pair(
        std::array<int64_t, 3>{ceilDiv(q.w, tileW), ceilDiv(q.totalC(), blockCh), nTiles * hTiles},
        threads);
}

/// ConvArgs.from_problem(p, "dgrad").to_launch_values(..)[6:] (dY, dX strides; p is the
/// forward problem of the dgrad, H / W dX's).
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

/// The forward plan of a forward family on @p p (its caps already matched).
inline std::optional<Plan> forwardOn(const Instance& s, const DirectProblem& p)
{
    if(!dimsServe(p))
    {
        return std::nullopt;
    }
    switch(s.family)
    {
    case Family::RR:
    {
        // fwd_rr_mfma_reason on the problem (3x3 / 3x1, stride 1, padding: baked).
        constexpr int64_t CK = 64;
        constexpr int64_t TQ = 32;
        constexpr int64_t PERSIST = 256;
        constexpr int64_t I32_MAX = 0x7FFFFFFF;
        const auto nwk = s.k4w ? 4 : 2;
        const auto tk = int64_t{16} * nwk * s.kw16;
        const auto tp = s.k4w ? 8 : 16;
        if(s.grp ? (p.groups < 2 || p.kpg % tk != 0) : p.groups != 1)
        {
            return std::nullopt;
        }
        if(p.kw == 1 && p.wo() <= 8)
        {
            return std::nullopt;
        }
        // chunk: k4w, a 3-wide filter, no grp; > 8 output columns; two images per window.
        if(s.chunk
           && (!s.k4w || p.kw != 3 || s.grp || p.wo() <= 8 || 4 * p.h * p.w * p.totalC() >= I32_MAX
               || 4 * p.ho() * p.wo() * p.totalK() >= I32_MAX))
        {
            return std::nullopt;
        }
        int64_t chunks = 0;
        if(s.oneC)
        {
            if(p.cpg > CK || p.cpg % 8 != 0 || (p.cpg < CK) != s.cTail || s.oddC)
            {
                return std::nullopt;
            }
            chunks = 1;
        }
        else if(s.cTail)
        {
            if(p.cpg % 8 != 0 || p.cpg % CK == 0)
            {
                return std::nullopt;
            }
            chunks = ceilDiv(p.cpg, CK);
        }
        else if(p.cpg % CK != 0)
        {
            return std::nullopt;
        }
        else
        {
            chunks = p.cpg / CK;
        }
        if(!s.oneC && (s.oddC ? (chunks % 2 == 0 || chunks < 3) : chunks % 2 != 0))
        {
            return std::nullopt;
        }
        if(p.totalK() % tk != 0)
        {
            return std::nullopt;
        }
        const auto weightBytes = 2 * p.totalK() * 3 * p.kw * ceilDiv(p.cpg, CK) * CK;
        if(2 * p.h * p.w * p.totalC() > I32_MAX || 2 * p.ho() * p.wo() * p.totalK() > I32_MAX
           || weightBytes > I32_MAX)
        {
            return std::nullopt;
        }
        const auto cols
            = s.chunk ? ceilDiv(p.n * ceilDiv(p.wo(), 8), 4) : p.n * ceilDiv(p.wo(), TQ);
        const auto tiles = cols * ceilDiv(p.ho(), tp) * (p.totalK() / tk);
        if(tiles > I32_MAX)
        {
            return std::nullopt;
        }
        auto plan = fwdPlanOf(p, {std::min(tiles, PERSIST), 1, 1}, 8 * WAVE_SIZE);
        // FwdRrWfmtSpec.launch_geometry: one thread per 16-byte granule.
        plan.wfmtGrid = std::array<int64_t, 3>{ceilDiv(weightBytes / 2 / 8, 256), 1, 1};
        if(s.wt8)
        {
            // FwdRrWfmtSpec.t8: one thread per 8 x 8 block, K groups of 64 padded.
            plan.wfmtGrid = std::array<int64_t, 3>{
                ceilDiv(ceilDiv(p.totalK(), 64) * ceilDiv(p.cpg, CK) * CK * 3 * p.kw, 256), 1, 1};
        }
        plan.wfmtArgs = {static_cast<int32_t>(p.cpg), static_cast<int32_t>(p.kpg)};
        plan.workspaceBytes = weightBytes;
        return plan;
    }
    case Family::WIN_FWD:
    {
        // dw_win_fwd_problem: square filter, stride 1 or 2 (baked); the stride-1 grid of
        // stride x the output extents, padding KH - 1 - PAD.
        if(p.kh != p.kw || (p.stride != 1 && p.stride != 2))
        {
            return std::nullopt;
        }
        DirectProblem q = p;
        q.h = p.stride * p.ho();
        q.w = p.stride * p.wo();
        q.padH = p.kh - 1 - p.padH;
        q.padW = q.padH;
        q.stride = 1;
        const auto launch = windowedLaunch(s, q);
        if(!launch)
        {
            return std::nullopt;
        }
        return fwdPlanOf(p, launch->first, launch->second);
    }
    case Family::TAP1D:
    {
        // fwd_tap1d_mfma_reason: groups 1; C % ck, one == (C == ck), K % bk.
        if(p.groups != 1 || p.totalC() % s.ck != 0 || s.one != (p.totalC() == s.ck)
           || p.totalK() % s.bk != 0)
        {
            return std::nullopt;
        }
        const auto nwk = s.bk / 32;
        if(nwk < 1 || s.nwv % nwk != 0)
        {
            return std::nullopt;
        }
        const auto nwx = s.nwv / nwk;
        const auto ncol = p.dilW * (nwx * 16 / p.dilW);
        const auto bx = ncol * s.seg;
        if(bx < 1)
        {
            return std::nullopt;
        }
        return fwdPlanOf(
            p, {p.n * p.ho() * ceilDiv(p.wo(), bx) * (p.totalK() / s.bk), 1, 1}, s.nwv * WAVE_SIZE);
    }
    case Family::SMALLC:
    {
        // fwd_smallc_mfma_reason: groups 1 (baked caps: square, undilated, one padding);
        // K % 4, and a patch kernel's K % 8 (quad: K % 16); its other rules read only the
        // baked caps and the spec.
        const int64_t patchKAlign = s.quad ? 16 : 8;
        if(p.groups != 1 || p.kpg % (s.patch ? patchKAlign : 4) != 0)
        {
            return std::nullopt;
        }
        const auto tiles = p.n * ceilDiv(p.ho(), s.outH) * ceilDiv(p.wo(), s.outW);
        const auto blockK = s.wavesK * s.tilesK * 16;
        // direct_spec_for_problem: offered where half the padded tile grid is real work
        // and the output-channel block is not mostly past K.
        if(!halfReal(p.ho() * p.wo(),
                     ceilDiv(p.ho(), s.outH) * s.outH * ceilDiv(p.wo(), s.outW) * s.outW)
           || blockK > 2 * p.kpg)
        {
            return std::nullopt;
        }
        return fwdPlanOf(p,
                         {ceilDiv(tiles, s.tilesPerBlock), ceilDiv(p.totalK(), blockK), 1},
                         s.wavesK * s.wavesP * WAVE_SIZE);
    }
    case Family::SMALLK:
    {
        // fwd_smallk_mfma_reason: groups 1; C % 8.
        if(p.groups != 1 || p.cpg % 8 != 0
           || !halfReal(p.ho() * p.wo(),
                        ceilDiv(p.ho(), s.outH) * s.outH * ceilDiv(p.wo(), s.outW) * s.outW))
        {
            return std::nullopt;
        }
        return fwdPlanOf(p,
                         {p.n * ceilDiv(p.ho(), s.outH) * ceilDiv(p.wo(), s.outW), 1, 1},
                         s.waves * WAVE_SIZE);
    }
    case Family::ROWSTREAM:
    {
        // fwd_rowstream_mfma_reason: groups 1, K == k, C == c.
        if(p.groups != 1 || p.totalK() != s.k || p.totalC() != s.c)
        {
            return std::nullopt;
        }
        const auto wt = s.pw * (4 / (s.k / 16));
        if(wt < 1)
        {
            return std::nullopt;
        }
        return fwdPlanOf(
            p, {p.n * ceilDiv(p.ho(), s.hs) * ceilDiv(p.wo(), wt), 1, 1}, 4 * WAVE_SIZE);
    }
    case Family::PP_FWD:
    case Family::PP_DGRAD:
    {
        // pp_mfma_reason: groups 1; C % 8, K % 4; per-image bounds within the whole ones.
        if(p.groups != 1 || p.cpg % 8 != 0 || p.kpg % 4 != 0
           || !halfReal(p.ho() * p.wo() * p.totalK(),
                        ceilDiv(p.ho(), 16) * 16 * ceilDiv(p.wo(), 16) * 16
                            * ceilDiv(p.totalK(), s.blockK) * s.blockK))
        {
            return std::nullopt;
        }
        return fwdPlanOf(
            p,
            {p.n * ceilDiv(p.ho(), 16) * ceilDiv(p.wo(), 16) * ceilDiv(p.totalK(), s.blockK), 1, 1},
            8 * WAVE_SIZE);
    }
    default:
        return std::nullopt;
    }
}

/// Selection rule of the rr chunk cells (A/B-derived): a chunk cell serves a problem only
/// when its 8-column slots pad fewer output columns than the 32-column tile does, and the
/// output has at least @p minPixels pixels (N * Ho * Wo; small layers run too few tiles), and
/// the reduction has at least 256 channels.
inline bool chunkServes(const Instance& s, const DirectProblem& p, int64_t minPixels)
{
    if(!s.chunk)
    {
        return true;
    }
    return ceilDiv(p.wo(), 32) * 32 > ceilDiv(p.wo(), 8) * 8 && p.n * p.ho() * p.wo() >= minPixels
           && p.cpg >= 256;
}

} // namespace detail

/// The plan of a forward-engine instance on @p problem (hipDNN terms), or nullopt when the
/// binary does not serve it.
inline std::optional<Plan> fwdPlan(const Instance& s, const conv_nchw_native::Problem& problem)
{
    // wt8 (the dg weight format's block form) exists only in the dgrad engine.
    if(s.family == Family::PP_DGRAD || s.family == Family::WIN_DGRAD
       || s.family == Family::SMALLC_DGRAD || s.wt8)
    {
        return std::nullopt;
    }
    const auto p = detail::directProblem(problem);
    if(!p || !detail::capsServe(s.label.caps, *p) || !detail::chunkServes(s, *p, 16384))
    {
        return std::nullopt;
    }
    return detail::forwardOn(s, *p);
}

/// The plan of a dgrad-engine instance on @p problem (the forward problem of the graph:
/// X = dX's extents): one forward launch over the transposed problem
/// (dgrad_4c_transposed_problem: H, W = Ho, Wo, C and K swapped, PAD' = dil*(KH-1) - PAD)
/// with dY as its input and dX as its output, reading the dgrad's own filter.
inline std::optional<Plan> dgradPlan(const Instance& s, const conv_nchw_native::Problem& problem)
{
    if(s.family == Family::WIN_DGRAD)
    {
        // The windowed dgrad on the dgrad problem itself (dgrad ABI).
        const auto p = detail::directProblem(problem);
        if(!p || !detail::capsServe(s.label.caps, *p) || !detail::dimsServe(*p))
        {
            return std::nullopt;
        }
        const auto launch = detail::windowedLaunch(s, *p);
        if(!launch)
        {
            return std::nullopt;
        }
        Plan plan;
        plan.abi = Abi::DGRAD;
        plan.grid = launch->first;
        plan.block = launch->second;
        plan.kernargs = detail::dgradKernargs(*p);
        return plan;
    }
    if(s.family == Family::SMALLC_DGRAD)
    {
        // The small-C dgrad on the dgrad problem itself (dgrad ABI): dgrad_smallc_mfma_reason
        // on the problem (ungrouped, stride 1, K % ck, the i32 offsets past a K row) and the
        // tile efficiency >= 0.5 gate; grid (column tiles, row tiles, images).
        constexpr int64_t MAX_GRID = 65535;
        const auto p = detail::directProblem(problem);
        if(!p || !detail::capsServe(s.label.caps, *p) || !detail::dimsServe(*p) || p->groups != 1
           || p->stride != 1 || p->dilH != 1 || p->dilW != 1 || p->padH != p->padW || s.ck < 32
           || p->kpg % s.ck != 0)
        {
            return std::nullopt;
        }
        const auto x = 2 * p->n * p->h * p->w * p->totalC();
        const auto y = 2 * p->n * p->ho() * p->wo() * p->totalK();
        if(std::max(x, y) > MAX_TENSOR_BYTES - 2 * p->totalK())
        {
            return std::nullopt;
        }
        const auto tilesW = detail::ceilDiv(p->w, s.outW);
        const auto tilesH = detail::ceilDiv(p->h, s.outH);
        if(!detail::halfReal(p->h * p->w, tilesH * s.outH * tilesW * s.outW) || tilesH > MAX_GRID
           || p->n > MAX_GRID)
        {
            return std::nullopt;
        }
        Plan plan;
        plan.abi = Abi::DGRAD;
        plan.grid = {tilesW, tilesH, p->n};
        plan.block = s.waves * WAVE_SIZE;
        plan.kernargs = detail::dgradKernargs(*p);
        return plan;
    }
    if(s.family != Family::PP_DGRAD && s.family != Family::PP_FWD && s.family != Family::RR
       && s.family != Family::TAP1D)
    {
        return std::nullopt;
    }
    const auto p = detail::directProblem(problem);
    if(!p || !detail::dimsServe(*p)
       || (s.family == Family::PP_DGRAD && !detail::capsServe(s.label.caps, *p)))
    {
        return std::nullopt;
    }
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
                          p->stride,
                          p->dilH,
                          p->dilW};
    if(s.family == Family::RR)
    {
        // rr: the forward plan of the transposed problem (its caps are the transposed
        // problem's), dense only (the dg weight format reads a dense filter), stride 1.
        if(p->stride != 1 || p->groups != 1 || t.padH < 0 || t.padW < 0 || t.ho() < 1 || t.wo() < 1
           || !detail::capsServe(s.label.caps, t) || !detail::dimsServe(t)
           || !detail::chunkServes(s, t, 4096))
        {
            return std::nullopt;
        }
        return detail::forwardOn(s, t);
    }
    if(s.family == Family::TAP1D)
    {
        // tap1d: the forward plan of the transposed problem (its caps are the transposed
        // problem's) over dY, reading the filter the engine's NCHW prep launch flips (taps
        // reversed, C and K swapped): 1-D, stride 1, ungrouped, dX's own extent.
        if(p->stride != 1 || p->groups != 1 || p->kh != 1 || p->h != 1 || t.padH != 0 || t.padW < 0
           || t.ho() != p->h || t.wo() != p->w || !detail::capsServe(s.label.caps, t))
        {
            return std::nullopt;
        }
        return detail::forwardOn(s, t);
    }
    // pp_fwd: the forward pp kernel over dY on the transposed problem (its caps are the
    // transposed problem's), reading the filter the engine's prep launch flips; ungrouped.
    if(s.family == Family::PP_FWD
       && (p->groups != 1 || !detail::capsServe(s.label.caps, t) || !detail::dimsServe(t)))
    {
        return std::nullopt;
    }
    // The forward validator on the transposed problem: stride 1, undilated, square odd
    // 'same' filters (baked), so the transposed output is dX's extent.
    if(t.stride != 1 || t.dilH != 1 || t.dilW != 1 || t.padH != t.padW || t.ho() != p->h
       || t.wo() != p->w)
    {
        return std::nullopt;
    }
    return detail::forwardOn(s, t);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_direct_label
