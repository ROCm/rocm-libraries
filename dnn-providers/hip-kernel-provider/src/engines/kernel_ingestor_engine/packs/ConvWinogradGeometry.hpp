// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/Gfx950ConvFwdGeometry.hpp"

/// @file ConvWinogradGeometry.hpp
/// rocKE's shape-generic Winograd F(mh x mw, 3 x 3) pipeline
/// (rocke/library/kernels/common/conv_winograd_fwd_rt.py, run by
/// benchmarks/common/benchmark_winograd_aot.py) as one multi-launch instance of the gfx950
/// conv AOT engines: K1 filter transform (w -> U), K2a per-pixel input maxima (bf16 split
/// prescale), K2 input transform (x -> V), K3 a grouped 1x1 implicit-GEMM conv (V x U -> M,
/// one group per Winograd bin) and K4 output transform (M -> y), all over NHWC tensors (an
/// nchw K2 reads X in NCHW). The instance_id is the pipeline label
/// (builders/common/convolution_winograd_aot.py, which also holds the Python plan this file
/// restates: winograd_plan). The dgrad engine runs a dense stride-1 dgrad as the forward over
/// dY with padding 2 * dilation - pad, its K1 reading the dgrad's own KYXC filter.
/// Pure C++ (no HIP), so tools/winograd_harness compiles it alone.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_wino
{

/// kernel_family of a Winograd instance (KERNEL_FAMILY_WINOGRAD).
constexpr int64_t KERNEL_FAMILY = 4;
constexpr int64_t WAVE_SIZE = 64;
constexpr int64_t WS_ALIGN = 256;
/// _MAX_BUFFER_BYTES (= _OOB) of conv_winograd_fwd.py.
constexpr int64_t MAX_BUFFER_BYTES = 0x7FFF0000;
constexpr int64_t FILTER_BLOCK = 128;
constexpr int64_t PRESCALE_BLOCK = 256;
constexpr int64_t DGL_KT = 32;
constexpr int64_t DGL_CT = 64;
constexpr int64_t DGL_VEC = 8;
constexpr int64_t DGL_BLOCK = 256;
constexpr int64_t PRESCALE_LOG2_LIMIT = 14;

enum class Stage
{
    K1,
    K2A,
    K2,
    K4
};

/// One transform binary, parsed from its kernel name (RtFilterSpec / RtPrescaleSpec /
/// RtInputSpec / RtOutputSpec .kernel_name()).
struct Transform
{
    Stage stage = Stage::K1;
    int64_t mh = 0;
    int64_t mw = 0;
    std::string io;
    std::string op;
    int64_t vec = 0;
    // K1
    int64_t filterRows = 1;
    bool dgrad = false;
    bool dgLds = false;
    // K2 / K4
    int64_t block = 256;
    bool prescale = false;
    // K2
    int64_t tilesPerThread = 1;
    int64_t ldsH = 0;
    int64_t ldsW = 0;
    int64_t ldsLanes = 16;
    bool fused = false;
    bool nchw = false;
    int64_t nchwW = 0;
    bool ntStores = true;
};

/// The K3 implicit-GEMM config (k3_label + vector widths).
struct K3
{
    std::string dtype;
    int64_t tileM = 0;
    int64_t tileN = 0;
    int64_t tileK = 0;
    int64_t warpM = 0;
    int64_t warpN = 0;
    int64_t warpTile = 0;
    std::string pipeline;
    std::string epilogue;
    int64_t va = 0;
    int64_t vc = 0;
};

struct Instance
{
    std::string label;
    std::string io;
    int64_t mh = 0;
    int64_t mw = 0;
    std::string op;
    bool prescale = false;
    Transform k1;
    std::optional<Transform> k2a;
    Transform k2;
    K3 k3;
    Transform k4;
};

namespace detail
{

inline std::vector<std::string_view> split(std::string_view text, char sep)
{
    std::vector<std::string_view> out;
    size_t start = 0;
    while(true)
    {
        const auto at = text.find(sep, start);
        out.push_back(text.substr(start, at == std::string_view::npos ? text.size() - start
                                                                       : at - start));
        if(at == std::string_view::npos)
        {
            return out;
        }
        start = at + 1;
    }
}

/// A non-negative decimal (no sign, no leading '+'), or nullopt.
inline std::optional<int64_t> number(std::string_view text)
{
    if(text.empty() || text.size() > 9)
    {
        return std::nullopt;
    }
    int64_t value = 0;
    for(const char c : text)
    {
        if(c < '0' || c > '9')
        {
            return std::nullopt;
        }
        value = value * 10 + (c - '0');
    }
    return value;
}

inline bool startsWith(std::string_view text, std::string_view prefix)
{
    return text.substr(0, prefix.size()) == prefix;
}

/// "<prefix><number>" -> number.
inline std::optional<int64_t> tagged(std::string_view token, std::string_view prefix)
{
    if(!startsWith(token, prefix))
    {
        return std::nullopt;
    }
    return number(token.substr(prefix.size()));
}

/// "<a>x<b>" -> (a, b).
inline std::optional<std::pair<int64_t, int64_t>> pairOf(std::string_view text)
{
    const auto at = text.find('x');
    if(at == std::string_view::npos)
    {
        return std::nullopt;
    }
    const auto a = number(text.substr(0, at));
    const auto b = number(text.substr(at + 1));
    if(!a || !b)
    {
        return std::nullopt;
    }
    return std::pair{*a, *b};
}

/// _tile_tag: "f<m>" (square) or "f<mh>x<mw>".
inline bool parseTile(std::string_view token, Transform& t)
{
    if(!startsWith(token, "f"))
    {
        return false;
    }
    const auto body = token.substr(1);
    if(body.find('x') == std::string_view::npos)
    {
        const auto m = number(body);
        if(!m)
        {
            return false;
        }
        t.mh = t.mw = *m;
    }
    else
    {
        const auto p = pairOf(body);
        if(!p || p->first == p->second)
        {
            return false;
        }
        t.mh = p->first;
        t.mw = p->second;
    }
    const auto ok = [](int64_t m) { return m == 2 || m == 4 || m == 6; };
    return ok(t.mh) && ok(t.mw);
}

inline bool isDtype(std::string_view text)
{
    return text == "fp16" || text == "bf16";
}

/// The leading "<tile>_<io>_op<op>_v<vec>" of K1 / K2 / K4 names, from token @p i.
inline bool parseHead(const std::vector<std::string_view>& tok, size_t& i, Transform& t)
{
    if(i + 4 > tok.size() || !parseTile(tok[i], t) || !isDtype(tok[i + 1])
       || !startsWith(tok[i + 2], "op") || !isDtype(tok[i + 2].substr(2)))
    {
        return false;
    }
    t.io = std::string(tok[i + 1]);
    t.op = std::string(tok[i + 2].substr(2));
    const auto v = tagged(tok[i + 3], "v");
    if(!v || (*v != 1 && *v != 2 && *v != 4 && *v != 8))
    {
        return false;
    }
    t.vec = *v;
    i += 4;
    // _check_common: bf16 operands only for F(2,3) with bf16 I/O.
    return t.op != "bf16" || (t.mh == 2 && t.mw == 2 && t.io == "bf16");
}

inline bool validBlock(int64_t b)
{
    return b >= 32 && b <= 1024 && (b & (b - 1)) == 0;
}

} // namespace detail

/// A transform binary's spec from its kernel name; nullopt for a name no spec prints.
inline std::optional<Transform> parseTransform(std::string_view name)
{
    using namespace detail;
    const auto tok = split(name, '_');
    Transform t;
    size_t i = 0;
    if(tok.size() < 3 || tok[0] != "wino" || tok[1] != "rt")
    {
        return std::nullopt;
    }
    const auto kind = tok[2];
    i = 3;
    if(kind == "pmax")
    {
        if(tok.size() != 5 || !isDtype(tok[3]))
        {
            return std::nullopt;
        }
        t.stage = Stage::K2A;
        t.io = std::string(tok[3]);
        const auto v = tagged(tok[4], "v");
        if(!v || (*v != 1 && *v != 2 && *v != 4 && *v != 8))
        {
            return std::nullopt;
        }
        t.vec = *v;
        return t;
    }
    if(kind == "filter")
    {
        t.stage = Stage::K1;
        if(!parseHead(tok, i, t) || i >= tok.size())
        {
            return std::nullopt;
        }
        const auto fr = tagged(tok[i++], "fr");
        if(!fr || *fr < 1 || (t.mh + 2) % *fr != 0)
        {
            return std::nullopt;
        }
        t.filterRows = *fr;
        if(i < tok.size() && tok[i] == "dg")
        {
            t.dgrad = true;
            ++i;
        }
        if(i < tok.size() && tok[i] == "lds")
        {
            t.dgLds = true;
            ++i;
        }
        if(i != tok.size() || (t.dgLds && (!t.dgrad || t.vec != DGL_VEC)))
        {
            return std::nullopt;
        }
        return t;
    }
    if(kind == "output")
    {
        t.stage = Stage::K4;
        if(!parseHead(tok, i, t) || i >= tok.size())
        {
            return std::nullopt;
        }
        const auto b = tagged(tok[i++], "b");
        if(!b || !validBlock(*b))
        {
            return std::nullopt;
        }
        t.block = *b;
        if(i < tok.size() && tok[i] == "ps")
        {
            t.prescale = true;
            ++i;
        }
        if(i < tok.size() && tok[i] == "rt")
        {
            t.ntStores = false;
            ++i;
        }
        return i == tok.size() ? std::optional<Transform>(t) : std::nullopt;
    }
    if(kind != "input")
    {
        return std::nullopt;
    }
    t.stage = Stage::K2;
    if(!parseHead(tok, i, t) || i >= tok.size())
    {
        return std::nullopt;
    }
    if(startsWith(tok[i], "lds"))
    {
        const auto p = pairOf(tok[i].substr(3));
        if(!p || p->first < 1 || p->second < 1 || i + 3 > tok.size())
        {
            return std::nullopt;
        }
        t.ldsH = p->first;
        t.ldsW = p->second;
        const auto ll = tagged(tok[i + 1], "ll");
        const auto tt = tagged(tok[i + 2], "t");
        if(!ll || !tt || *ll < 1 || (*ll & (*ll - 1)) != 0 || *tt < 1
           || (t.ldsH * t.ldsW) % *tt != 0)
        {
            return std::nullopt;
        }
        t.ldsLanes = *ll;
        t.tilesPerThread = *tt;
        const auto ldsBlock = t.ldsH * t.ldsW * t.ldsLanes / t.tilesPerThread;
        if(ldsBlock > 1024)
        {
            return std::nullopt;
        }
        i += 3;
    }
    else if(startsWith(tok[i], "nchw"))
    {
        const auto w = tagged(tok[i], "nchw");
        if(!w || *w < 1 || i + 4 > tok.size())
        {
            return std::nullopt;
        }
        const auto ll = tagged(tok[i + 1], "ll");
        const auto b = tagged(tok[i + 2], "b");
        const auto tt = tagged(tok[i + 3], "t");
        if(!ll || !b || !tt || *ll < 1 || (*ll & (*ll - 1)) != 0 || !validBlock(*b) || *tt < 1)
        {
            return std::nullopt;
        }
        t.nchw = true;
        t.nchwW = *w;
        t.ldsLanes = *ll;
        t.block = *b;
        t.tilesPerThread = *tt;
        i += 4;
    }
    else
    {
        if(i + 2 > tok.size())
        {
            return std::nullopt;
        }
        const auto b = tagged(tok[i], "b");
        const auto r = tagged(tok[i + 1], "r");
        if(!b || !r || !validBlock(*b) || *r < 1)
        {
            return std::nullopt;
        }
        t.block = *b;
        t.tilesPerThread = *r;
        i += 2;
    }
    if(i < tok.size() && (tok[i] == "ps" || tok[i] == "psf"))
    {
        t.prescale = true;
        t.fused = tok[i] == "psf";
        ++i;
    }
    if(i < tok.size() && tok[i] == "rt")
    {
        t.ntStores = false;
        ++i;
    }
    if(i != tok.size() || (t.nchw && (t.prescale || t.ldsH > 0))
       || (t.fused && t.ldsH > 0))
    {
        return std::nullopt;
    }
    return t;
}

/// wino_rt_k3i_<dt>_<tm>x<tn>x<tk>_w<wm>x<wn>_a<wt>_<pipe>_<epi>_va<va>_vc<vc>.
inline std::optional<K3> parseK3(std::string_view name)
{
    using namespace detail;
    const auto tok = split(name, '_');
    if(tok.size() != 11 || tok[0] != "wino" || tok[1] != "rt" || tok[2] != "k3i"
       || !isDtype(tok[3]))
    {
        return std::nullopt;
    }
    K3 k;
    k.dtype = std::string(tok[3]);
    const auto dims = split(tok[4], 'x');
    std::optional<std::pair<int64_t, int64_t>> warps;
    if(startsWith(tok[5], "w"))
    {
        warps = pairOf(tok[5].substr(1));
    }
    const auto wt = tagged(tok[6], "a");
    const auto va = tagged(tok[9], "va");
    const auto vc = tagged(tok[10], "vc");
    if(dims.size() != 3 || !warps || !wt || !va || !vc)
    {
        return std::nullopt;
    }
    const auto tm = number(dims[0]);
    const auto tn = number(dims[1]);
    const auto tk = number(dims[2]);
    if(!tm || !tn || !tk || *tm < 1 || *tn < 1 || warps->first < 1 || warps->second < 1
       || warps->first * warps->second * WAVE_SIZE > 1024)
    {
        return std::nullopt;
    }
    k.tileM = *tm;
    k.tileN = *tn;
    k.tileK = *tk;
    k.warpM = warps->first;
    k.warpN = warps->second;
    k.warpTile = *wt;
    k.pipeline = std::string(tok[7]);
    k.epilogue = std::string(tok[8]);
    k.va = *va;
    k.vc = *vc;
    const auto vecOk = [](int64_t v) { return v == 1 || v == 2 || v == 4 || v == 8; };
    if(!vecOk(k.va) || !vecOk(k.vc) || (k.epilogue == "default" && k.vc != 1))
    {
        return std::nullopt;
    }
    return k;
}

/// The instance a pipeline label describes (label_reason's structural rules; the label's
/// binaries exist because the catalog tool packaged them).
inline std::optional<Instance> parseInstance(std::string_view label)
{
    using namespace detail;
    const auto tok = split(label, '-');
    if(tok.size() < 9 || tok[0] != "winograd" || !isDtype(tok[1]) || !startsWith(tok[2], "F"))
    {
        return std::nullopt;
    }
    Instance in;
    in.label = std::string(label);
    in.io = std::string(tok[1]);
    const auto tile = pairOf(tok[2].substr(1));
    if(!tile || !startsWith(tok[3], "op=") || !isDtype(tok[3].substr(3)))
    {
        return std::nullopt;
    }
    in.mh = tile->first;
    in.mw = tile->second;
    in.op = std::string(tok[3].substr(3));
    if(tok[4] == "ps=1")
    {
        in.prescale = true;
    }
    else if(tok[4] != "ps=0")
    {
        return std::nullopt;
    }
    size_t i = 5;
    const auto field = [&](std::string_view key) -> std::optional<std::string_view> {
        if(i < tok.size() && startsWith(tok[i], key))
        {
            return tok[i++].substr(key.size());
        }
        return std::nullopt;
    };
    const auto k1 = field("k1=");
    const auto k2a = field("k2a=");
    const auto k2 = field("k2=");
    const auto k3 = field("k3=implicit:");
    const auto k4 = field("k4=");
    if(!k1 || !k2 || !k3 || !k4 || i != tok.size())
    {
        return std::nullopt;
    }
    const auto t1 = parseTransform(*k1);
    const auto t2 = parseTransform(*k2);
    const auto t4 = parseTransform(*k4);
    const auto t3 = parseK3(*k3);
    if(!t1 || !t2 || !t4 || !t3 || t1->stage != Stage::K1 || t2->stage != Stage::K2
       || t4->stage != Stage::K4)
    {
        return std::nullopt;
    }
    for(const auto* t : {&*t1, &*t2, &*t4})
    {
        if(t->mh != in.mh || t->mw != in.mw || t->io != in.io || t->op != in.op)
        {
            return std::nullopt;
        }
    }
    // pipeline_dtypes: the prescale for bf16 I/O with a tile side of 4 or more.
    const bool ps = in.io == "bf16" && std::max(in.mh, in.mw) >= 4;
    if(in.prescale != ps || t2->prescale != ps || t4->prescale != ps || t3->dtype != in.op)
    {
        return std::nullopt;
    }
    if(k2a)
    {
        const auto ta = parseTransform(*k2a);
        if(!ta || ta->stage != Stage::K2A || ta->io != in.io || !ps || t2->fused)
        {
            return std::nullopt;
        }
        in.k2a = *ta;
    }
    else if(ps && !t2->fused)
    {
        return std::nullopt;
    }
    in.k1 = *t1;
    in.k2 = *t2;
    in.k3 = *t3;
    in.k4 = *t4;
    return in;
}

/// The engine's problem in forward terms (NHWC X [n][hi][wi][c], KYXC W, NHWK Y).
struct Problem
{
    int64_t n;
    int64_t c;
    int64_t k;
    int64_t hi;
    int64_t wi;
    int64_t y;
    int64_t x;
    int64_t strideH;
    int64_t strideW;
    int64_t padH;
    int64_t padW;
    int64_t dilationH;
    int64_t dilationW;
    int64_t groups = 1;
};

/// Buffers a kernel argument binds. X / Y are the conv's (NHWC copies or the graph's).
enum class Buf
{
    X,
    W,
    Y,
    U,
    V,
    M,
    E
};

struct Arg
{
    std::string name;
    bool pointer = false;
    int32_t value = 0;
    Buf buf = Buf::X;
    int64_t offset = 0;
};

struct Step
{
    /// "k1", "k2a", "k2", "k3", "k4": the launch name in the kernel's sources.
    std::string launch;
    int64_t chunk = 0;
    std::array<int64_t, 3> grid{};
    int64_t block = 0;
    std::vector<Arg> args;
};

struct Plan
{
    int64_t chunks = 1;
    /// (offset, bytes) of U, V, M, e in the workspace.
    std::array<std::pair<int64_t, int64_t>, 4> workspace{};
    int64_t workspaceBytes = 0;
    int64_t xChunkBytes = 0;
    int64_t yChunkBytes = 0;
    std::vector<Step> steps;
};

namespace detail
{

inline int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

inline int64_t floorDiv(int64_t a, int64_t b)
{
    const auto q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

inline int64_t pow2Ceil(int64_t n)
{
    int64_t p = 1;
    while(p < n)
    {
        p *= 2;
    }
    return p;
}

inline int32_t asI32(int64_t v)
{
    return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(v) & 0xFFFFFFFFULL));
}

/// magic_div: (magic, shift) with n // d == umulhi(n, magic) >> shift; d == 1 -> (0, 0).
inline std::pair<int32_t, int32_t> magicDiv(int64_t d)
{
    if(d == 1)
    {
        return {0, 0};
    }
    int64_t lg = 0;
    while((int64_t{1} << lg) < d)
    {
        ++lg;
    }
    // ceil(2^(31 + lg) / d); 31 + lg <= 62 for d < 2^31.
    const auto num = uint64_t{1} << (31 + lg);
    const auto magic = (num + static_cast<uint64_t>(d) - 1) / static_cast<uint64_t>(d);
    return {asI32(static_cast<int64_t>(magic)), static_cast<int32_t>(lg - 1)};
}

/// One problem chunk's extents for tile (mh, mw) (RtGeometry).
struct Geometry
{
    Problem p;
    int64_t ho;
    int64_t wo;
    int64_t mh;
    int64_t mw;
    bool xNchw;

    int64_t cpg() const
    {
        return p.c / p.groups;
    }
    int64_t n2() const
    {
        return (mh + 2) * (mw + 2);
    }
    int64_t tilesH() const
    {
        return ceilDiv(ceilDiv(ho, p.dilationH), mh);
    }
    int64_t tilesW() const
    {
        return ceilDiv(ceilDiv(wo, p.dilationW), mw);
    }
    int64_t numTiles() const
    {
        return p.n * p.dilationH * p.dilationW * tilesH() * tilesW();
    }
    /// buffer_bytes: x, w, y, U, V, M, e.
    std::array<int64_t, 7> bytes(bool prescale) const
    {
        const auto t = numTiles();
        return {p.n * p.hi * p.wi * p.c * 2,
                p.k * 9 * cpg() * 2,
                p.n * ho * wo * p.k * 2,
                n2() * p.k * cpg() * 2,
                t * n2() * p.c * 2,
                t * n2() * p.k * 2,
                prescale ? t * 4 + p.n * p.hi * p.wi * 4 : 4};
    }
    bool check(bool prescale) const
    {
        if(ho <= 0 || wo <= 0)
        {
            return false;
        }
        for(const auto b : bytes(prescale))
        {
            if(b > MAX_BUFFER_BYTES)
            {
                return false;
            }
        }
        return true;
    }
    /// The bits of the f32 prescale_scale: beta / 2^L.
    int32_t psBits() const
    {
        const auto beta = [](int64_t m) { return m == 2 ? 4.0 : (m == 4 ? 100.0 : 225.0); };
        const double b = std::sqrt(beta(mh) * beta(mw));
        const auto lim = PRESCALE_LOG2_LIMIT
                         - static_cast<int64_t>(std::ceil(std::log2(static_cast<double>(cpg())) / 2));
        const auto scale = static_cast<float>(b / std::ldexp(1.0, static_cast<int>(lim)));
        int32_t bits = 0;
        std::memcpy(&bits, &scale, sizeof(bits));
        return bits;
    }
};

using Values = std::vector<std::pair<std::string, int64_t>>;

inline void addDiv(Values& vals, const std::string& name, int64_t d)
{
    const auto [mg, sh] = magicDiv(d);
    vals.emplace_back(name, d);
    vals.emplace_back(name + "_mg", mg);
    vals.emplace_back(name + "_sh", sh);
}

/// _run_values: values in _run_sig order, and the grid's x extent.
inline int64_t runValues(const Geometry& g, int64_t nvec, int64_t tiles, int64_t block, Values& vals)
{
    const auto tpc = std::min(pow2Ceil(nvec), block);
    const auto cx = ceilDiv(nvec, tpc);
    const auto rpw = block / tpc;
    const auto rpr = ceilDiv(g.tilesW(), tiles);
    const auto rows = g.numTiles() / g.tilesW();
    const auto numRuns = rows * rpr;
    int64_t lg = 0;
    while((int64_t{1} << (lg + 1)) <= tpc)
    {
        ++lg;
    }
    vals.emplace_back("nvec", nvec);
    vals.emplace_back("tpc_lg", lg);
    vals.emplace_back("rpw", rpw);
    vals.emplace_back("num_runs", numRuns);
    vals.emplace_back("tiles_w", g.tilesW());
    addDiv(vals, "cx", cx);
    addDiv(vals, "rpr", rpr);
    addDiv(vals, "th", g.tilesH());
    addDiv(vals, "ddw", g.p.dilationW);
    addDiv(vals, "ddh", g.p.dilationH);
    return ceilDiv(numRuns, rpw) * cx;
}

inline int64_t bitLength(int64_t v)
{
    int64_t n = 0;
    while(v > 0)
    {
        ++n;
        v >>= 1;
    }
    return n;
}

/// spec.reason(geo) == None.
inline bool fits(const Transform& t, const Geometry& g)
{
    const auto& p = g.p;
    if(t.stage == Stage::K2A)
    {
        return p.c % t.vec == 0;
    }
    if(t.mh != g.mh || t.mw != g.mw)
    {
        return false;
    }
    switch(t.stage)
    {
    case Stage::K1:
        return g.cpg() % t.vec == 0 && !(t.dgrad && p.groups != 1)
               && !(t.dgLds && p.k % DGL_VEC != 0);
    case Stage::K4:
        return p.k % t.vec == 0;
    case Stage::K2:
    default:
        break;
    }
    if(p.c % t.vec != 0 || t.nchw != g.xNchw)
    {
        return false;
    }
    if(t.nchw)
    {
        if(p.groups != 1)
        {
            return false;
        }
        const auto need = p.dilationW * (g.tilesW() * t.mw + 2);
        if(need > t.nchwW || p.padW >= t.nchwW)
        {
            return false;
        }
        if(p.dilationW * g.tilesW() * t.ldsLanes > t.block * t.tilesPerThread)
        {
            return false;
        }
    }
    return !(t.fused && pow2Ceil(p.c / t.vec) > t.block);
}

/// stage_launch: (grid, block, scalar values in signature order) or nullopt.
struct StageLaunch
{
    std::array<int64_t, 3> grid;
    int64_t block;
    Values values;
};

inline std::optional<StageLaunch> stageLaunch(const Transform& t, const Geometry& g, bool prescale)
{
    const auto& p = g.p;
    const bool ps = t.stage == Stage::K2A || ((t.stage == Stage::K2 || t.stage == Stage::K4)
                                              && t.prescale);
    (void)prescale;
    if(!g.check(ps) || !fits(t, g))
    {
        return std::nullopt;
    }
    StageLaunch out{{1, 1, 1}, 0, {}};
    auto& vals = out.values;
    switch(t.stage)
    {
    case Stage::K1:
    {
        if(t.dgLds)
        {
            const auto kt = ceilDiv(p.k, DGL_KT);
            vals = {{"K", p.k}, {"cg", g.cpg()}, {"items", p.k * (g.cpg() / t.vec)}};
            addDiv(vals, "cgv", kt);
            out.grid = {kt * ceilDiv(g.cpg(), DGL_CT), (t.mh + 2) / t.filterRows, 1};
            out.block = DGL_BLOCK;
            break;
        }
        const auto cgv = g.cpg() / t.vec;
        const auto items = p.k * cgv;
        vals = {{"K", p.k}, {"cg", g.cpg()}, {"items", items}};
        addDiv(vals, "cgv", t.dgrad ? p.k : cgv);
        out.grid = {ceilDiv(items, FILTER_BLOCK), (t.mh + 2) / t.filterRows, 1};
        out.block = FILTER_BLOCK;
        break;
    }
    case Stage::K2A:
    {
        const auto nv = p.c / t.vec;
        const auto tpc = std::min<int64_t>(pow2Ceil(nv), 32);
        const auto npix = p.n * p.hi * p.wi;
        vals = {{"C", p.c},
                {"nvec", nv},
                {"tpc_lg", bitLength(tpc) - 1},
                {"loads", ceilDiv(nv, tpc)},
                {"npix", npix},
                {"T", g.numTiles()}};
        out.grid = {ceilDiv(npix, PRESCALE_BLOCK / tpc), 1, 1};
        out.block = PRESCALE_BLOCK;
        break;
    }
    case Stage::K2:
    {
        vals = {{"C", p.c},
                {"Hi", p.hi},
                {"Wi", p.wi},
                {"pH", p.padH},
                {"pW", p.padW},
                {"dH", p.dilationH},
                {"dW", p.dilationW},
                {"dHm", p.dilationH * t.mh},
                {"dWm", p.dilationW * t.mw},
                {"T", g.numTiles()},
                {"ps_bits", g.psBits()}};
        const auto nv = p.c / t.vec;
        if(t.nchw)
        {
            const auto cx = ceilDiv(nv, t.ldsLanes);
            vals.emplace_back("nvec", nv);
            vals.emplace_back("tiles_h", g.tilesH());
            vals.emplace_back("tiles_w", g.tilesW());
            addDiv(vals, "cx", cx);
            addDiv(vals, "th", g.tilesH());
            addDiv(vals, "ddh", p.dilationH);
            addDiv(vals, "ddw", p.dilationW);
            addDiv(vals, "ntw", g.tilesW());
            out.grid = {p.n * p.dilationH * g.tilesH() * cx, 1, 1};
            out.block = t.block;
        }
        else if(t.ldsH > 0)
        {
            const auto cx = ceilDiv(nv, t.ldsLanes);
            const auto nbh = ceilDiv(g.tilesH(), t.ldsH);
            const auto nbw = ceilDiv(g.tilesW(), t.ldsW);
            vals.emplace_back("nvec", nv);
            vals.emplace_back("tiles_h", g.tilesH());
            vals.emplace_back("tiles_w", g.tilesW());
            addDiv(vals, "cx", cx);
            addDiv(vals, "nbw", nbw);
            addDiv(vals, "nbh", nbh);
            addDiv(vals, "ddw", p.dilationW);
            addDiv(vals, "ddh", p.dilationH);
            out.grid = {p.n * p.dilationH * p.dilationW * nbh * nbw * cx, 1, 1};
            out.block = t.ldsH * t.ldsW * t.ldsLanes / t.tilesPerThread;
        }
        else
        {
            out.grid = {runValues(g, nv, t.tilesPerThread, t.block, vals), 1, 1};
            out.block = t.block;
        }
        break;
    }
    case Stage::K4:
    default:
    {
        vals = {{"K", p.k},
                {"Ho", g.ho},
                {"Wo", g.wo},
                {"dH", p.dilationH},
                {"dW", p.dilationW},
                {"dHm", p.dilationH * t.mh},
                {"dWm", p.dilationW * t.mw}};
        out.grid = {runValues(g, p.k / t.vec, 1, t.block, vals), 1, 1};
        out.block = t.block;
        break;
    }
    }
    if(std::min({out.grid[0], out.grid[1], out.grid[2]}) <= 0 || out.grid[0] >= (int64_t{1} << 31))
    {
        return std::nullopt;
    }
    return out;
}

} // namespace detail

/// The kernel argument names of a transform launch, in ABI order, and whether each is a
/// pointer (filter_signature / prescale_signature / input_signature / output_signature).
inline std::vector<std::pair<std::string, bool>> transformSignature(const Transform& t)
{
    std::vector<std::pair<std::string, bool>> sig;
    const auto ptrs = [&](std::initializer_list<const char*> names) {
        for(const auto* n : names)
        {
            sig.emplace_back(n, true);
        }
    };
    const auto ints = [&](std::initializer_list<const char*> names) {
        for(const auto* n : names)
        {
            sig.emplace_back(n, false);
        }
    };
    const auto divs = [&](std::initializer_list<const char*> names) {
        for(const auto* n : names)
        {
            sig.emplace_back(n, false);
            sig.emplace_back(std::string(n) + "_mg", false);
            sig.emplace_back(std::string(n) + "_sh", false);
        }
    };
    const auto run = [&] {
        ints({"nvec", "tpc_lg", "rpw", "num_runs", "tiles_w"});
        divs({"cx", "rpr", "th", "ddw", "ddh"});
    };
    switch(t.stage)
    {
    case Stage::K1:
        ptrs({"w", "u"});
        ints({"w_bytes", "u_bytes", "K", "cg", "items"});
        divs({"cgv"});
        break;
    case Stage::K2A:
        ptrs({"x", "e"});
        ints({"x_bytes", "e_bytes", "C", "nvec", "tpc_lg", "loads", "npix", "T"});
        break;
    case Stage::K2:
        ptrs({"x", "v", "e"});
        ints({"x_bytes", "v_bytes", "e_bytes", "C", "Hi", "Wi", "pH", "pW", "dH", "dW", "dHm",
              "dWm", "T", "ps_bits"});
        if(t.nchw)
        {
            ints({"nvec", "tiles_h", "tiles_w"});
            divs({"cx", "th", "ddh", "ddw", "ntw"});
        }
        else if(t.ldsH > 0)
        {
            ints({"nvec", "tiles_h", "tiles_w"});
            divs({"cx", "nbw", "nbh", "ddw", "ddh"});
        }
        else
        {
            run();
        }
        break;
    case Stage::K4:
    default:
        ptrs({"mm", "e", "y"});
        ints({"m_bytes", "y_bytes", "K", "Ho", "Wo", "dH", "dW", "dHm", "dWm"});
        run();
        break;
    }
    return sig;
}

/// The K3 ABI: (A*, B*, D*, A_bytes, B_bytes, D_bytes) then IMPLICIT_GEMM_KERNARG_NAMES.
inline std::vector<std::pair<std::string, bool>> k3Signature()
{
    std::vector<std::pair<std::string, bool>> sig{
        {"A", true}, {"B", true}, {"D", true}, {"A_bytes", false}, {"B_bytes", false},
        {"D_bytes", false}};
    for(const auto name : gfx950_conv_fwd::IMPLICIT_GEMM_KERNARG_NAMES)
    {
        sig.emplace_back(std::string(name), false);
    }
    return sig;
}

/// Whether the engine's problem is a dense stride-1 3x3 2-D dgrad the pipeline runs as a
/// forward over dY (dgrad_reason).
inline bool dgradServes(const Problem& p)
{
    return p.y == 3 && p.x == 3 && p.strideH == 1 && p.strideW == 1 && p.groups == 1
           && p.padH >= 0 && p.padH <= 2 * p.dilationH && p.padW >= 0
           && p.padW <= 2 * p.dilationW;
}

/// winograd_plan: the launches of @p in on @p problem (the engine's own problem: the forward
/// one, or for @p dgrad the dgrad's forward description, dX = X), X in NCHW when @p xNchw.
inline std::optional<Plan> plan(const Instance& in, const Problem& problem, bool dgrad, bool xNchw)
{
    using namespace detail;
    if(in.k1.dgrad != dgrad || in.k2.nchw != xNchw)
    {
        return std::nullopt;
    }
    auto p = problem;
    if(p.y != 3 || p.x != 3 || p.strideH != 1 || p.strideW != 1 || p.n < 1 || p.c < 1 || p.k < 1
       || p.groups < 1 || p.c % p.groups != 0 || p.k % p.groups != 0 || p.dilationH < 1
       || p.dilationW < 1 || p.padH < 0 || p.padW < 0)
    {
        return std::nullopt;
    }
    const auto outH = [](int64_t hi, int64_t pad, int64_t dil) {
        return floorDiv(hi + 2 * pad - dil * 2 - 1, 1) + 1;
    };
    if(dgrad)
    {
        if(!dgradServes(p))
        {
            return std::nullopt;
        }
        const auto ho = outH(p.hi, p.padH, p.dilationH);
        const auto wo = outH(p.wi, p.padW, p.dilationW);
        if(ho <= 0 || wo <= 0)
        {
            return std::nullopt;
        }
        p = Problem{p.n, p.k, p.c, ho, wo, 3, 3, 1, 1, 2 * p.dilationH - p.padH,
                    2 * p.dilationW - p.padW, p.dilationH, p.dilationW, 1};
    }
    const auto ho = outH(p.hi, p.padH, p.dilationH);
    const auto wo = outH(p.wi, p.padW, p.dilationW);
    if(ho <= 0 || wo <= 0)
    {
        return std::nullopt;
    }
    const auto geometryOf = [&](int64_t images) {
        auto sub = p;
        sub.n = images;
        return Geometry{sub, ho, wo, in.mh, in.mw, xNchw};
    };
    int64_t chunks = 0;
    for(int64_t c = 1; c <= p.n; ++c)
    {
        if(p.n % c != 0)
        {
            continue;
        }
        const auto g = geometryOf(p.n / c);
        if(!g.check(in.prescale))
        {
            continue;
        }
        const auto t = g.numTiles();
        const auto gg = g.n2() * p.groups;
        const auto cg = p.c / p.groups;
        const auto kg = p.k / p.groups;
        if(2 * std::max({t * gg * cg, gg * kg * cg, t * gg * kg}) < (int64_t{1} << 31))
        {
            chunks = c;
            break;
        }
    }
    if(chunks == 0)
    {
        return std::nullopt;
    }
    const auto g = geometryOf(p.n / chunks);
    const auto sizes = g.bytes(in.prescale);
    Plan out;
    out.chunks = chunks;
    int64_t off = 0;
    for(size_t i = 0; i < 4; ++i)
    {
        const auto n = std::max<int64_t>(sizes[3 + i], 4);
        out.workspace[i] = {off, n};
        off = ceilDiv(off + n, WS_ALIGN) * WS_ALIGN;
    }
    out.workspaceBytes = off;
    out.xChunkBytes = sizes[0];
    out.yChunkBytes = sizes[2];
    const auto bufBytes = [&](Buf b) -> int64_t {
        switch(b)
        {
        case Buf::X:
            return sizes[0];
        case Buf::W:
            return sizes[1];
        case Buf::Y:
            return sizes[2];
        case Buf::U:
            return out.workspace[0].second;
        case Buf::V:
            return out.workspace[1].second;
        case Buf::M:
            return out.workspace[2].second;
        case Buf::E:
        default:
            return out.workspace[3].second;
        }
    };
    const auto bufOf = [](const std::string& name) -> std::optional<Buf> {
        if(name == "w")
            return Buf::W;
        if(name == "u")
            return Buf::U;
        if(name == "x")
            return Buf::X;
        if(name == "v")
            return Buf::V;
        if(name == "e")
            return Buf::E;
        if(name == "mm" || name == "m")
            return Buf::M;
        if(name == "y")
            return Buf::Y;
        return std::nullopt;
    };
    const auto stageStep = [&](const char* launch, const Transform& t, int64_t chunk)
        -> std::optional<Step> {
        const auto sl = stageLaunch(t, g, in.prescale);
        if(!sl)
        {
            return std::nullopt;
        }
        Step step{launch, chunk, sl->grid, sl->block, {}};
        for(const auto& entry : transformSignature(t))
        {
            const auto& name = entry.first;
            const bool pointer = entry.second;
            Arg arg;
            arg.name = name;
            const auto it = std::find_if(sl->values.begin(),
                                         sl->values.end(),
                                         [&](const auto& v) { return v.first == name; });
            if(it != sl->values.end())
            {
                arg.value = asI32(it->second);
            }
            else if(name.size() > 6 && name.compare(name.size() - 6, 6, "_bytes") == 0)
            {
                const auto b = bufOf(name.substr(0, name.size() - 6));
                if(!b)
                {
                    return std::nullopt;
                }
                arg.value = asI32(bufBytes(*b));
            }
            else
            {
                const auto b = bufOf(name);
                if(!b || !pointer)
                {
                    return std::nullopt;
                }
                arg.pointer = true;
                arg.buf = *b;
                arg.offset = *b == Buf::X ? chunk * sizes[0] : (*b == Buf::Y ? chunk * sizes[2] : 0);
            }
            step.args.push_back(std::move(arg));
        }
        return step;
    };
    // K3: the grouped 1x1 GEMM conv over the tiles.
    const auto& k3 = in.k3;
    const gfx950_conv_fwd::Problem gp{g.numTiles(), g.n2() * p.c, g.n2() * p.k, 1, 1, 1, 1, 1, 1,
                                      0, 0, 1, 1, g.n2() * p.groups};
    if((gp.c / gp.groups) % k3.va != 0 || (gp.k / gp.groups) % k3.vc != 0)
    {
        return std::nullopt;
    }
    const auto gpGeometry = gfx950_conv_fwd::Geometry{1, 1, gp.n, {0, 0, 0}};
    const auto k3Launch = gfx950_conv_fwd::launchGeometry(
        gp, gpGeometry, k3.tileM, k3.tileN, k3.warpM, k3.warpN, WAVE_SIZE);
    if(!k3Launch)
    {
        return std::nullopt;
    }
    const auto k3Args = gfx950_conv_fwd::implicitGemmKernargs(gp, gpGeometry, *k3Launch);
    if(!k3Args)
    {
        return std::nullopt;
    }
    Step k3Step{"k3",
                0,
                {k3Launch->gridX, k3Launch->gridY, k3Launch->gridZ},
                static_cast<int64_t>(k3Launch->blockX),
                {}};
    {
        const std::array<Buf, 3> bufs{Buf::V, Buf::U, Buf::M};
        const auto sig = k3Signature();
        for(size_t i = 0; i < sig.size(); ++i)
        {
            Arg arg;
            arg.name = sig[i].first;
            if(i < 3)
            {
                arg.pointer = true;
                arg.buf = bufs[i];
            }
            else if(i < 6)
            {
                arg.value = asI32(bufBytes(bufs[i - 3]));
            }
            else
            {
                arg.value = (*k3Args)[i - 6];
            }
            k3Step.args.push_back(std::move(arg));
        }
    }
    const auto s1 = stageStep("k1", in.k1, 0);
    if(!s1)
    {
        return std::nullopt;
    }
    out.steps.push_back(*s1);
    for(int64_t i = 0; i < chunks; ++i)
    {
        if(in.k2a)
        {
            const auto s = stageStep("k2a", *in.k2a, i);
            if(!s)
            {
                return std::nullopt;
            }
            out.steps.push_back(*s);
        }
        const auto s2 = stageStep("k2", in.k2, i);
        const auto s4 = stageStep("k4", in.k4, i);
        if(!s2 || !s4)
        {
            return std::nullopt;
        }
        out.steps.push_back(*s2);
        auto s3 = k3Step;
        s3.chunk = i;
        out.steps.push_back(std::move(s3));
        out.steps.push_back(*s4);
    }
    return out;
}

/// The launch names of @p in's kernel sources.
inline std::vector<std::string> launchNames(const Instance& in)
{
    if(in.k2a)
    {
        return {"k1", "k2a", "k2", "k3", "k4"};
    }
    return {"k1", "k2", "k3", "k4"};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_wino
