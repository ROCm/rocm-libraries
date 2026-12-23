// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file ConvNchwNativeGeometry.hpp
/// The label layer of the label-carried direct conv instances of the gfx950/gfx942 conv
/// AOT engines (native NCHW in ConvNchwNativeFwdGeometry.hpp and
/// ConvNchwNativeDgradGeometry.hpp, for gfx950 and gfx942; flex in ConvFlexGeometry.hpp and
/// the generic label family in ConvDirectLabelGeometry.hpp, gfx950 only).
///
/// Such an instance's descriptor names the kernel by its rocKE KernelIdentity label
/// (instance_id, kernels/conv/kernel_label.py). The label holds the baked capabilities
/// (filter, padding, stride, dilation, channels per group) and the tuning knobs that
/// leave the spec defaults; this header parses it, holds the problem in rocKE's
/// DirectConvProblem terms and builds the forward direct-conv kernarg block. The family
/// headers restate, per family, the rules rocKE's plan_for
/// (benchmarks/common/direct_kernel_sweep.py) applies on the real problem.
///
/// Pure C++ (no HIP), so the geometry harnesses compile it alone.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
{

/// Every operand offset of the native kernels is an i32 buffer offset below the
/// masked-access base (_OOB_BASE in the kernel modules).
constexpr int64_t OOB_BASE = 0x7F000000;
/// kernel_family of a native-NCHW instance in the conv AOT KMDs (0 implicit GEMM, 1 NHWC
/// direct; KERNEL_FAMILY_NATIVE_NCHW in convolution_nchw_native.py).
constexpr int64_t KERNEL_FAMILY = 2;
/// kernel_family of the label-carried direct kernels (rocKE KERNEL_FAMILY_FLEX ==
/// KERNEL_FAMILY_DIRECT_LABEL): one value for the flex instances (layout NCHW,
/// ConvFlexGeometry.hpp) and the generic label instances (layout NHWC,
/// ConvDirectLabelGeometry.hpp); the descriptor's layout tells them apart.
constexpr int64_t KERNEL_FAMILY_DIRECT_LABEL = 3;
constexpr int64_t ELEMENT_BYTES = 2; // fp16 and bf16
constexpr int64_t WAVE_SIZE = 64;
/// The archs whose conv AOT engines serve native-NCHW instances (ARCHES in
/// convolution_nchw_native.py, in the same order; test_convolution_nchw_native_packaging.py
/// pins the two lists together).
// Keep this declaration on one line, in this form: test_the_cpp_decoders_serve_the_packaged_archs
// (rocKE's test_convolution_nchw_native_packaging.py and IngestorGenerator's
// test_make_conv_nchw_native_kdp.py) parses it.
// clang-format off
constexpr std::array<std::string_view, 2> ARCHES{conv_aot::GFX950.arch, conv_aot::GFX942.arch};
// clang-format on

/// Whether the conv AOT engine of @p arch serves native-NCHW instances; the label's own
/// arch must still be @p arch.
constexpr bool servesArch(std::string_view arch)
{
    for(const auto served : ARCHES)
    {
        if(served == arch)
        {
            return true;
        }
    }
    return false;
}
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
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const auto result = std::from_chars(begin, end, value);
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

using conv_aot::ceilDiv;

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
        // A knob named twice is malformed: which value the binary was built with is
        // ambiguous (rocKE's own decode refuses a repeated token).
        if(!label.knobs.emplace(std::string(token.substr(0, eq)), std::string(token.substr(eq + 1)))
                .second)
        {
            return std::nullopt;
        }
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
        return conv_aot::floorDiv(h + 2 * padH - (kh - 1) * dilH - 1, strideH) + 1;
    }
    int64_t wo() const
    {
        return conv_aot::floorDiv(w + 2 * padW - (kw - 1) * dilW - 1, strideW) + 1;
    }
};

/// @p p, an engine's graph problem (the conv AOT engines' conv::Problem and
/// dgrad::Problem: totals over the groups, hi / wi the input extents, y / x the filter), as
/// a Problem.
template <typename GraphProblem>
Problem problemOf(const GraphProblem& p)
{
    return Problem{p.n,
                   p.c,
                   p.k,
                   p.hi,
                   p.wi,
                   p.y,
                   p.x,
                   p.strideH,
                   p.strideW,
                   p.padH,
                   p.padW,
                   p.dilationH,
                   p.dilationW,
                   p.groups};
}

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
inline DirectKernargs directKernargs(
    int64_t n, int64_t h, int64_t w, int64_t ho, int64_t wo, int64_t groups, int64_t c, int64_t k)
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

    /// Values below @p minimum are refused: tiles, waves and channel steps divide the
    /// problem's extents, so a 0 would fault in the matcher.
    void integer(const char* name, int64_t& field, int64_t minimum = 1)
    {
        const auto it = _label.knobs.find(name);
        if(it == _label.knobs.end())
        {
            return;
        }
        ++_used;
        const auto value = parseInt(it->second);
        if(!value || *value < minimum)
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

    /// A knob the spec holds as a bool or an int (False / True / 2 / 3): "true" reads as
    /// 1, "false" as 0, an integer as itself (the caller checks its closed set).
    void flagOrInteger(const char* name, int64_t& field)
    {
        const auto it = _label.knobs.find(name);
        if(it == _label.knobs.end())
        {
            return;
        }
        ++_used;
        if(it->second == "true" || it->second == "false")
        {
            field = it->second == "true" ? 1 : 0;
            return;
        }
        const auto value = parseInt(it->second);
        if(!value)
        {
            _ok = false;
            return;
        }
        field = *value;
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

} // namespace detail

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
