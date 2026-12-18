// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Device test of the CONV_DIRECT port (src/engines/jitkc/conv/direct/kernels/conv_direct): every shipped catalog config the target
// admits (conv_direct_fwd, conv_direct_fwd_tf32) runs through the whole launch sequence the engine uses -
// conv_direct_format (weights), conv_tf32_split (three-bf16 input), the main kernel, conv_split_reduce (split
// configs) - against an f64 CPU reference, forward and backward data (the forward form of dy with the format
// pass rotating the filter), with partial channel chunks and column blocks, asymmetric padding, true
// convolution, KCRS and KRSC filter layouts, 2-D and 3-D. Each config also relaunches and must reproduce its
// bits. A fused bias + relu epilogue runs on one config of each kind. Images past 2^31 bytes run through the
// conv_direct_large build (64-bit window bases) with inputs in {-1, 0, 1}, so sampled outputs must equal the
// exact integer sums. Emulated (JITKC_TEST_CASES=emu): the first config of each emuClass with all its problems,
// the fused epilogue as above, one large run (the first 2-D matrix-core f16 config, one chunk of channels, only the
// sampled outputs' input windows uploaded).
//   test_conv_direct <tree root> <target> [config filter substring]
#include "conv_common_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

using conv_common_test::Args;
using conv_common_test::DevMem;
using conv_common_test::Kernel;
using conv_common_test::loadKernel;
using json = nlohmann::json;

namespace
{

constexpr const char* BIAS_RELU = R"({"schema": "jitkc.fusion/v0",
 "params": [{"name": "bias", "type": "ptr<f32,global>", "readonly": true}],
 "hooks": {"y": [{"op": "add", "rhs": {"param": "bias", "index": ["i5"]}}, {"op": "relu"}]}})";

size_t eb(const std::string& t)
{
    return t == "f32" ? 4 : 2;
}

float loadElem(const std::vector<uint8_t>& h, size_t i, const std::string& t)
{
    if(t == "f32")
    {
        float v;
        std::memcpy(&v, &h[i * 4], 4);
        return v;
    }
    uint16_t b;
    std::memcpy(&b, &h[i * 2], 2);
    return jitkc_test::fromBits(b, t);
}

void storeElem(std::vector<uint8_t>& h, size_t i, float v, const std::string& t)
{
    if(t == "f32")
    {
        std::memcpy(&h[i * 4], &v, 4);
        return;
    }
    const uint16_t b = jitkc_test::toBits(v, t);
    std::memcpy(&h[i * 2], &b, 2);
}

/// A catalog config (the descriptor's knob vector) and what the planner needs of it.
struct Cfg
{
    json knobs;
    std::string kind, atom, dtype, xt;
    int math = 0, kd = 1, r = 3, s = 3, bm = 0, bn = 0, bc = 0, vec = 1, ring = 0, bl = 0,
        split = 0, run = 0;
    int tm = 0, tn = 0, nt = 0, threads = 0;
    int pw = 0, fn = 0, wp = 0, wq = 0, wk = 0, un = 1, line = 0, dil = 1, bpu = 1, cf = 0;

    explicit Cfg(const json& k)
        : knobs(k)
    {
        kind = k["kind"];
        atom = k["atom"];
        dtype = k["dtype"];
        xt = k["xt"];
        math = k["math"];
        kd = k["kd"];
        r = k["r"];
        s = k["s"];
        bm = k["bm"];
        bn = k["bn"];
        bc = k["bc"];
        vec = k["vec"];
        ring = k["ring"];
        bl = k["bl"];
        split = k["split"];
        run = k["run"];
        tm = k["tm"];
        tn = k["tn"];
        nt = k["nt"];
        threads = k["threads"];
        pw = k["pw"];
        fn = k["fn"];
        wp = k["wp"];
        wq = k["wq"];
        wk = k["wk"];
        un = std::max(1, k["un"].get<int>());
        line = k["line"];
        dil = k["dil"];
        bpu = k["bpu"];
        cf = k["cf"];
    }
    bool rows() const
    {
        return kind == "rows";
    }
    bool fma() const
    {
        return kind == "fma";
    }
    bool zring() const
    {
        return kind == "zring";
    }
    int pixels() const
    {
        if(rows())
        {
            return wp * pw * wq * 16;
        }
        return fma() ? (threads / nt) * tm : bm;
    }
    int columns() const
    {
        if(rows())
        {
            return wk * fn * 16;
        }
        return fma() ? nt * tn : bn;
    }
    /// The atom's reduction step (the weight format granule for bl 0).
    int atomKa() const
    {
        if(atom == "mfma16")
        {
            return xt == "f32" ? 4 : 16;
        }
        if(atom == "mfma32")
        {
            return xt == "f32" ? 2 : 8;
        }
        if(atom == "mfma16x32")
        {
            return 32;
        }
        if(atom == "mfma16_908")
        {
            return 8;
        }
        if(atom == "mfma32_908")
        {
            return 4;
        }
        if(atom == "wmma125")
        {
            return xt == "f32" ? 4 : 32;
        }
        if(atom == "fma")
        {
            return 1;
        }
        return 16;
    }
    int formatKa() const
    {
        // z-ring weights come in 64-byte channel blocks (32 16-bit channels).
        if(zring())
        {
            return 32;
        }
        return bl != 0 ? bc : atomKa();
    }
    std::string name() const
    {
        std::ostringstream o;
        o << kind << "." << atom << "." << dtype << (math ? ".x3" : "") << "." << kd << "x" << r
          << "x" << s << ".bm" << bm << ".bn" << bn << ".bc" << bc << ".v" << vec << ".ring" << ring
          << ".bl" << bl << ".split" << split << ".xpf" << knobs["xpf"].get<int>() << ".run" << run;
        if(fma())
        {
            o << ".tm" << tm << ".tn" << tn << ".nt" << nt << ".pipe" << knobs["pipe"].get<int>();
        }
        if(rows())
        {
            o << ".pw" << pw << ".fn" << fn << ".w" << wp << "x" << wq << "x" << wk << ".epi"
              << knobs["epi"].get<int>() << ".line" << line << ".dil" << dil << ".bpu" << bpu;
        }
        return o.str();
    }
};

/// A convolution in forward roles plus the direction it is run in.
struct Problem
{
    int n = 1, c = 8, k = 8, d = 1, h = 8, w = 8;
    int pd = 0, ph = 1, pw = 1; // leading padding
    int od = 1, oh = 8, ow = 8; // output extents (the trailing padding follows)
    bool backward = false;
    bool flip = false;
    bool krsc = false; // filter layout: K T R S C (else K C T R S)
    int dil = 1; // dilation of the h and w axes
    std::string what() const
    {
        std::ostringstream o;
        o << (backward ? "bwd" : "fwd") << " n" << n << " c" << c << " k" << k << " in " << d << "x"
          << h << "x" << w << " out " << od << "x" << oh << "x" << ow << " pad " << pd << "," << ph
          << "," << pw << (flip ? " conv" : "") << (krsc ? " krsc" : " kcrs");
        return o.str();
    }
};

/// The halo-tile planner (ConvDirectNative.cpp tileFor / runTileFor, conv branch 59049d015af).
struct Tile
{
    int th = 0, tw = 0, ds = 0, tilesW = 0, tilesH = 0, tilesD = 0;
    long long blocks = 0;
    bool edges
        = false; ///< zring: an output plane not whole tiles (the edges build, tilesD narrow tiles)
};

int haloMax(int bm, int r, int s)
{
    int best = 0;
    for(int tw = 8; tw <= 16; ++tw)
    {
        const int th = std::max(1, bm / tw);
        best = std::max(best, (th + r - 1) * (tw + s - 1));
    }
    return best;
}

int runHalo(int bm, int r, int s, int ws)
{
    const int rows = bm % ws == 0 ? bm / ws : (ws - 1 + bm + ws - 1) / ws;
    return (rows + r - 1) * (ws + s - 1);
}

long long divUp(long long a, long long b)
{
    return (a + b - 1) / b;
}

/// The forward form's extents.
struct Form
{
    int n, c, k, di, hi, wi, dout, ho, wo, pd, ph, pw;
};

std::optional<Tile> tileFor(const Form& a, const Cfg& cfg, long long columnBlocks, long long cus)
{
    const int pixels = cfg.pixels();
    const int run = cfg.fma() ? cfg.tm : 1;
    // Channels-first halo tiles: at least 32 columns where the output is (8 at least), whole 8-column runs,
    // 3/2 of the halo bound.
    const bool cf = cfg.cf != 0;
    const int hm = haloMax(pixels, cfg.r, cfg.s) * (cf ? 3 : 2) / 2;
    const int step = cf ? 8 : run;
    const int narrowest = cf ? std::min(32, std::max(8, a.wo / 8 * 8)) : run;
    Tile best;
    double bestCost = -1.0;
    const int widest = std::min<long long>(pixels, divUp(a.wo, step) * step);
    for(int tw = narrowest; tw <= widest; tw += step)
    {
        int th = std::min(pixels / tw, a.ho);
        while(th > 0 && (th + cfg.r - 1) * (tw + cfg.s - 1) > hm)
        {
            --th;
        }
        if(th < 1)
        {
            continue;
        }
        const double tiles
            = static_cast<double>(divUp(a.ho, th)) * static_cast<double>(divUp(a.wo, tw));
        const double cost = tiles * (pixels + 0.5 * (th + cfg.r - 1) * (tw + cfg.s - 1));
        const bool whole = tw % 16 == 0 && best.tw % 16 != 0;
        if(bestCost < 0 || cost < bestCost || (cost == bestCost && whole))
        {
            bestCost = cost;
            best.th = th;
            best.tw = tw;
        }
    }
    if(best.th < 1)
    {
        return std::nullopt;
    }
    best.tilesW = static_cast<int>(divUp(a.wo, best.tw));
    best.tilesH = static_cast<int>(divUp(a.ho, best.th));
    const int minDs = cfg.ring != 0 ? cfg.kd : 1;
    const long long spatial
        = static_cast<long long>(best.tilesW) * best.tilesH * a.n * columnBlocks;
    const long long target = (minDs == 1 ? 8 : 4) * std::max<long long>(1, cus);
    best.ds = a.dout;
    while(best.ds > minDs && spatial * divUp(a.dout, best.ds) < target)
    {
        best.ds = std::max(minDs, (best.ds + 1) / 2);
    }
    best.tilesD = static_cast<int>(divUp(a.dout, best.ds));
    best.blocks = spatial * best.tilesD;
    return best;
}

std::optional<Tile> runTileFor(const Form& a, const Cfg& cfg, long long columnBlocks)
{
    constexpr int STRIP = 16;
    const long long trailH = static_cast<long long>(a.ho) + cfg.r - 1 - a.hi - a.ph;
    const long long hv = std::max<long long>(a.ho, a.hi + std::max<long long>(a.ph, trailH));
    const long long raster = static_cast<long long>(a.dout) * hv;
    const int ws = std::min(a.wo, STRIP);
    const int full = a.wo / ws;
    const int rest = a.wo - full * ws;
    if(runHalo(cfg.bm, cfg.r, cfg.s, ws) > cfg.run
       || (rest > 0 && runHalo(cfg.bm, cfg.r, cfg.s, rest) > cfg.run))
    {
        return std::nullopt;
    }
    const long long perStrip = divUp(raster * ws, cfg.bm);
    const long long tiles = full * perStrip + (rest > 0 ? divUp(raster * rest, cfg.bm) : 0);
    Tile t;
    t.th = static_cast<int>(hv);
    t.tw = ws;
    t.ds = static_cast<int>(perStrip);
    t.tilesW = static_cast<int>(tiles);
    t.tilesH = 1;
    t.tilesD = 1;
    t.blocks = tiles * a.n * columnBlocks;
    return t;
}

/// The rows tile (ConvDirectNative.cpp planFor, rows): fixed, wp pw rows x 16 wq columns (a line tile: wp pw
/// segments of 16 wq columns of the one row); the launch is at most bpu blocks per unit, walking the tiles.
std::optional<Tile> rowsTileFor(const Form& a, const Cfg& cfg, long long columnBlocks)
{
    Tile t;
    t.th = cfg.line != 0 ? 1 : cfg.wp * cfg.pw;
    t.tw = cfg.line != 0 ? cfg.wp * cfg.pw * cfg.wq * 16 : cfg.wq * 16 / cfg.un;
    t.ds = 1;
    t.tilesW = static_cast<int>(divUp(a.wo, t.tw));
    t.tilesH = static_cast<int>(divUp(a.ho, t.th));
    t.tilesD = 1;
    t.blocks
        = static_cast<long long>(t.tilesW) * t.tilesH * divUp(a.n, cfg.un) * a.dout * columnBlocks;
    return t;
}

/// The z-ring tile (JitkcConvDirect.cpp planFor, zring): bm / 16 rows x 16 columns of every output plane; with
/// edges the whole 16-column strips take tilesH tile rows each and the columns left over tilesD narrow tiles.
/// The units are (tile, output plane) pairs, one block per unit (the planner's minimum units a dispatch unit is
/// not the kernel's: the test runs small problems).
std::optional<Tile> zringTileFor(const Form& a, const Cfg& cfg, long long columnBlocks)
{
    Tile t;
    t.th = cfg.bm / 16;
    t.tw = 16;
    t.ds = a.dout;
    t.tilesW = static_cast<int>(divUp(a.wo, 16));
    t.tilesH = static_cast<int>(divUp(a.ho, t.th));
    t.tilesD = 1;
    long long tilesPer = static_cast<long long>(t.tilesW) * t.tilesH;
    t.edges = a.wo % 16 != 0 || a.ho % t.th != 0;
    if(t.edges)
    {
        const int rem = a.wo % 16;
        t.tilesW = a.wo / 16;
        t.tilesD = rem > 0 ? static_cast<int>(divUp(
                                 a.ho, (cfg.bm / 16 / cfg.knobs["wm"].get<int>()) * (16 / rem)))
                           : 0;
        tilesPer = static_cast<long long>(t.tilesW) * t.tilesH + t.tilesD;
    }
    t.blocks = tilesPer * a.n * columnBlocks * a.dout;
    return t;
}

/// The tile of any kind.
std::optional<Tile> anyTileFor(const Form& a, const Cfg& cfg, long long columnBlocks, long long cus)
{
    if(cfg.rows())
    {
        return rowsTileFor(a, cfg, columnBlocks);
    }
    if(cfg.zring())
    {
        return zringTileFor(a, cfg, columnBlocks);
    }
    return cfg.run != 0 ? runTileFor(a, cfg, columnBlocks) : tileFor(a, cfg, columnBlocks, cus);
}

/// Everything the test compiles, cached by key.
struct Kernels
{
    jitkcContext_t* ctx = nullptr;
    std::string root, target;
    jitkcKernel_t* fwd = nullptr;
    jitkcKernel_t* large = nullptr;
    jitkcKernel_t* format = nullptr;
    jitkcKernel_t* reduce = nullptr;
    jitkcKernel_t* split = nullptr;
    std::map<std::string, std::unique_ptr<Kernel>> cache;

    const Kernel* get(jitkcKernel_t* kern,
                      const std::string& tag,
                      const json& knobs,
                      const char* fusion = nullptr)
    {
        const std::string key = tag + knobs.dump() + (fusion != nullptr ? fusion : "");
        auto it = cache.find(key);
        if(it == cache.end())
        {
            it = cache
                     .emplace(key,
                              std::make_unique<Kernel>(ctx, kern, knobs.dump(), target, fusion))
                     .first;
        }
        return it->second->art != nullptr ? it->second.get() : nullptr;
    }
};

struct Device
{
    int cus = 0;
    int xcds = 0;
};

/// The device buffers and host data of one case.
struct Data
{
    std::vector<uint8_t> x, w, y; // host: forward-form input (graph x or dy), graph filter, output
    std::vector<double> ref;
};

/// Element offset of filter element (k, c, t, r, s) in the case's layout (forward roles K C T R S).
long long filterOffset(const Problem& p, const Cfg& cfg, int k, int c, int t, int r, int s)
{
    if(p.krsc)
    {
        return (((static_cast<long long>(k) * cfg.kd + t) * cfg.r + r) * cfg.s + s) * p.c + c;
    }
    return (((static_cast<long long>(k) * p.c + c) * cfg.kd + t) * cfg.r + r) * cfg.s + s;
}

std::array<long long, 5> filterStrides(const Problem& p, const Cfg& cfg)
{
    if(p.krsc)
    {
        const long long ss = p.c;
        const long long sr = ss * cfg.s;
        const long long st = sr * cfg.r;
        return {st * cfg.kd, 1, st, sr, ss};
    }
    const long long sr = cfg.s;
    const long long st = sr * cfg.r;
    const long long sc = st * cfg.kd;
    return {sc * p.c, sc, st, sr, 1};
}

/// The case's forward form: forward x -> y, or backward dy -> dx with padding (F - 1) - p.
Form formOf(const Problem& p, const Cfg& cfg)
{
    if(!p.backward)
    {
        return {p.n, p.c, p.k, p.d, p.h, p.w, p.od, p.oh, p.ow, p.pd, p.ph, p.pw};
    }
    return {p.n,
            p.k,
            p.c,
            p.od,
            p.oh,
            p.ow,
            p.d,
            p.h,
            p.w,
            cfg.kd - 1 - p.pd,
            (cfg.r - 1) * p.dil - p.ph,
            (cfg.s - 1) * p.dil - p.pw};
}

/// f64 reference of the forward form's output, channels-last. Filter taps reflect for true convolution.
void reference(const Problem& p, const Cfg& cfg, const std::string& dt, Data& d)
{
    const auto f = formOf(p, cfg);
    d.ref.assign(static_cast<size_t>(f.n) * f.dout * f.ho * f.wo * f.k, 0.0);
    for(int n = 0; n < f.n; ++n)
    {
        for(int z = 0; z < f.dout; ++z)
        {
            for(int y = 0; y < f.ho; ++y)
            {
                for(int x = 0; x < f.wo; ++x)
                {
                    const size_t o
                        = (((static_cast<size_t>(n) * f.dout + z) * f.ho + y) * f.wo + x) * f.k;
                    for(int t = 0; t < cfg.kd; ++t)
                    {
                        // Forward: input plane z - pd + t. Backward: dx(z) gathers dy(z + pd - t).
                        const int iz = p.backward ? z + p.pd - t : z - f.pd + t;
                        if(iz < 0 || iz >= f.di)
                        {
                            continue;
                        }
                        for(int r = 0; r < cfg.r; ++r)
                        {
                            const int iy = p.backward ? y + p.ph - r * p.dil : y - f.ph + r * p.dil;
                            if(iy < 0 || iy >= f.hi)
                            {
                                continue;
                            }
                            for(int s = 0; s < cfg.s; ++s)
                            {
                                const int ix
                                    = p.backward ? x + p.pw - s * p.dil : x - f.pw + s * p.dil;
                                if(ix < 0 || ix >= f.wi)
                                {
                                    continue;
                                }
                                const int tf = p.flip ? cfg.kd - 1 - t : t;
                                const int rf = p.flip ? cfg.r - 1 - r : r;
                                const int sf = p.flip ? cfg.s - 1 - s : s;
                                const size_t ib
                                    = (((static_cast<size_t>(n) * f.di + iz) * f.hi + iy) * f.wi
                                       + ix)
                                      * f.c;
                                for(int kk = 0; kk < f.k; ++kk)
                                {
                                    double acc = 0.0;
                                    for(int cc = 0; cc < f.c; ++cc)
                                    {
                                        // forward roles: the graph filter's (k, c)
                                        const int gk = p.backward ? cc : kk;
                                        const int gc = p.backward ? kk : cc;
                                        acc += static_cast<double>(loadElem(d.x, ib + cc, dt))
                                               * static_cast<double>(loadElem(
                                                   d.w,
                                                   filterOffset(p, cfg, gk, gc, tf, rf, sf),
                                                   dt));
                                    }
                                    d.ref[o + kk] += acc;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

struct Result
{
    int failures = 0;
    int runs = 0;
};

/// Packed channels-last (n, pixels, c) <-> channels-first (n, c, pixels) copies of @p src, elements of @p eb
/// bytes (channels-first rows configs read and write the graph's channels-first activations in place).
std::vector<uint8_t>
    toChannelsFirst(const std::vector<uint8_t>& src, size_t n, size_t pixels, size_t c, size_t eb)
{
    std::vector<uint8_t> dst(src.size());
    for(size_t b = 0; b < n; ++b)
        for(size_t q = 0; q < pixels; ++q)
            for(size_t k = 0; k < c; ++k)
                std::memcpy(&dst[((b * c + k) * pixels + q) * eb],
                            &src[((b * pixels + q) * c + k) * eb],
                            eb);
    return dst;
}
std::vector<uint8_t>
    toChannelsLast(const std::vector<uint8_t>& src, size_t n, size_t pixels, size_t c, size_t eb)
{
    std::vector<uint8_t> dst(src.size());
    for(size_t b = 0; b < n; ++b)
        for(size_t q = 0; q < pixels; ++q)
            for(size_t k = 0; k < c; ++k)
                std::memcpy(&dst[((b * pixels + q) * c + k) * eb],
                            &src[((b * c + k) * pixels + q) * eb],
                            eb);
    return dst;
}

/// The top-of-range weight of a topRange run: past bf16's overflow (3.3962e38), below TF32's and FLT_MAX.
constexpr float TOP_RANGE_WEIGHT = 3.3965e38f;

/// Runs one config on one problem through the engine's launch sequence; compares with the reference. topRange (f32
/// only): weight element 0 is TOP_RANGE_WEIGHT, and every output must have the reference's class (finite outputs
/// stay finite, as in PyTorch: the three-bf16 split never turns a finite weight into infinities) and a finite one
/// must be within 1e-3 of the reference, relative (the precision checks of the other runs do not scale to it).
int runCase(Kernels& ks,
            const Device& dev,
            const Cfg& cfg,
            const Problem& p,
            const char* fusion,
            uint32_t seed,
            bool topRange = false)
{
    const std::string dt = cfg.dtype;
    const auto f = formOf(p, cfg);
    const long long red = static_cast<long long>(f.c) * (cfg.math ? 3 : 1);
    if(red % cfg.vec != 0)
    {
        return 0;
    }
    const long long columnBlocks = divUp(f.k, cfg.columns());
    const long long kpad = columnBlocks * cfg.columns();
    const long long chunks = divUp(red, cfg.bc);
    const long long cpad = chunks * cfg.bc;
    const int kaf = cfg.formatKa();
    std::optional<Tile> tile = anyTileFor(f, cfg, columnBlocks, dev.cus);
    if(!tile.has_value())
    {
        std::printf("  skip %s: %s (no tile)\n", cfg.name().c_str(), p.what().c_str());
        return 0;
    }
    int splits = 1;
    int cps = static_cast<int>(chunks);
    if(cfg.split != 0)
    {
        splits = static_cast<int>(std::max<long long>(1, std::min<long long>(4, chunks / 2)));
        cps = static_cast<int>(divUp(chunks, splits));
        splits = static_cast<int>(divUp(chunks, cps));
    }
    Data d;
    const size_t xElems = static_cast<size_t>(f.n) * f.di * f.hi * f.wi * f.c;
    const size_t yElems = static_cast<size_t>(f.n) * f.dout * f.ho * f.wo * f.k;
    const size_t wElems = static_cast<size_t>(p.k) * p.c * cfg.kd * cfg.r * cfg.s;
    d.x.resize(xElems * eb(dt));
    d.w.resize(wElems * eb(dt));
    conv_common_test::randomFill(d.x, dt, seed);
    conv_common_test::randomFill(d.w, dt, seed * 7 + 3);
    if(topRange)
    {
        std::memcpy(d.w.data(), &TOP_RANGE_WEIGHT, sizeof(float));
    }
    reference(p, cfg, dt, d);
    std::vector<float> bias(f.k);
    for(int i = 0; i < f.k; ++i)
    {
        bias[i] = 0.25f * static_cast<float>((i % 7) - 3);
    }

    DevMem dx(d.x.size());
    DevMem dw(d.w.size());
    DevMem dy(yElems * eb(dt));
    const size_t wfBytes = static_cast<size_t>(cfg.kd) * cfg.r * cfg.s * cpad * kpad * eb(cfg.xt);
    DevMem dwf(wfBytes);
    DevMem dxs(cfg.math ? xElems * 3 * 2 : 1);
    DevMem dws(cfg.split ? static_cast<size_t>(splits) * yElems * 4 : 1);
    DevMem dbias(bias.size() * 4);
    // Channels-first rows configs take x (and give y) packed channels-first; the reference stays channels-last.
    const size_t inPixels = static_cast<size_t>(f.di) * f.hi * f.wi;
    const size_t outPixels = static_cast<size_t>(f.dout) * f.ho * f.wo;
    if(cfg.cf != 0)
    {
        const auto xcf = toChannelsFirst(d.x, f.n, inPixels, f.c, eb(dt));
        dx.up(0, xcf.data(), xcf.size());
    }
    else
    {
        dx.up(0, d.x.data(), d.x.size());
    }
    dw.up(0, d.w.data(), d.w.size());
    dbias.up(0, bias.data(), bias.size() * 4);

    // Weights.
    json fk = {{"src", dt},
               {"dst", cfg.xt},
               {"form",
                cfg.rows() ? "rows"
                : cfg.math ? "split3"
                           : "mma"}};
    if(cfg.rows())
    {
        fk["rsplit3"] = cfg.math != 0;
        // The planner's LDS-tiled rows format (16 fn x ka tiles; the three-bf16 values stay element-wise).
        if(cfg.math == 0 && cfg.fn > 0 && kaf % 4 == 0 && kpad % (16 * cfg.fn) == 0
           && cpad % kaf == 0)
        {
            fk["tfn"] = cfg.fn;
            fk["tkpl"] = kaf / 4;
        }
    }
    const Kernel* fmt = ks.get(ks.format, "format", fk);
    const auto ws = filterStrides(p, cfg);
    if(fmt == nullptr)
    {
        std::printf("  FAIL %s: format did not compile\n", cfg.name().c_str());
        return 1;
    }
    Args fa;
    fa.ptr("w", dw.p).ptr("wf", dwf.p);
    fa.i("ws_k", ws[0]).i("ws_c", ws[1]).i("ws_t", ws[2]).i("ws_r", ws[3]).i("ws_s", ws[4]);
    fa.i("k0", p.k).i("c0", p.c).i("kd", cfg.kd).i("r", cfg.r).i("s", cfg.s);
    fa.i("kpad", kpad)
        .i("cpad", cpad)
        .i("ka", kaf)
        .i("backward", p.backward ? 1 : 0)
        .i("flip", p.flip ? 1 : 0)
        .i("fn", cfg.rows() ? cfg.fn : 1)
        .i("alt",
           cfg.math != 0 && cfg.atom == "wmma" && (cfg.ring == 0 || cfg.kd == 1) && cfg.bl == 0
                   && cfg.split == 0
               ? cfg.bc
               : 0);
    HIP_OK(hipMemset(dwf.p, 0x7f, wfBytes)); // every element must be written
    if(!fmt->run(fa))
    {
        std::printf("  FAIL %s: format launch\n", cfg.name().c_str());
        return 1;
    }
    // Three-bf16 input.
    void* xin = dx.p;
    if(cfg.math)
    {
        const Kernel* sp = ks.get(ks.split, "split", json::object());
        Args sa;
        sa.ptr("a_src", dx.p)
            .ptr("a_dst", dxs.p)
            .i("a_outer", static_cast<int64_t>(xElems / f.c))
            .i("a_groups", 1);
        sa.i("a_cg", f.c).i("a_inner", 1).i("a_pattern", 24);
        sa.ptr("b_src", dx.p)
            .ptr("b_dst", dxs.p)
            .i("b_outer", 0)
            .i("b_groups", 1)
            .i("b_cg", 1)
            .i("b_inner", 1);
        sa.i("b_pattern", 0);
        if(sp == nullptr || !sp->run(sa))
        {
            std::printf("  FAIL %s: tf32 split\n", cfg.name().c_str());
            return 1;
        }
        xin = dxs.p;
    }
    const bool fused = fusion != nullptr && cfg.split == 0;
    // A z-ring problem whose output planes are not whole tiles runs the edges build (conv_direct_large, as the
    // planner picks it).
    json mk = cfg.knobs;
    if(tile->edges)
    {
        mk["large"] = 0;
        mk["edges"] = 1;
    }
    const Kernel* main = tile->edges ? ks.get(ks.large, "edges", mk, fused ? fusion : nullptr)
                                     : ks.get(ks.fwd, "main", mk, fused ? fusion : nullptr);
    if(main == nullptr)
    {
        std::printf("  FAIL %s: main did not compile\n", cfg.name().c_str());
        return 1;
    }
    Args a;
    a.ptr("x", xin).ptr("w", dwf.p).ptr("y", dy.p).ptr("ws", cfg.split ? dws.p : dy.p);
    a.i("n", f.n).i("c", red).i("k", f.k).i("di", f.di).i("hi", f.hi).i("wi", f.wi);
    a.i("dout", f.dout)
        .i("ho", f.ho)
        .i("wo", f.wo)
        .i("pad_d", f.pd)
        .i("pad_h", f.ph)
        .i("pad_w", f.pw);
    a.i("kpad", kpad).i("ca", cpad / kaf).i("th", tile->th).i("tw", tile->tw).i("ds", tile->ds);
    a.i("tiles_w", tile->tilesW).i("tiles_h", tile->tilesH).i("tiles_d", tile->tilesD);
    a.i("splits", splits).i("cps", cps).i("xcds", dev.xcds);
    a.i("xcd_run", dev.xcds > 1 ? std::max(1, 2 * dev.cus / dev.xcds) : 0);
    a.i("rows_grid",
        cfg.rows()
            ? std::min<long long>(tile->blocks * splits, static_cast<long long>(dev.cus) * cfg.bpu)
        : cfg.zring() ? std::min<long long>(tile->blocks, dev.cus)
                      : 1);
    if(fused)
    {
        a.ptr("bias", dbias.p);
    }
    std::vector<uint8_t> out(yElems * eb(dt));
    std::vector<uint8_t> again(out.size());
    const Kernel* red2 = nullptr;
    Args ra;
    if(cfg.split)
    {
        red2 = ks.get(ks.reduce,
                      "reduce",
                      {{"otype", dt}, {"groups", 1}, {"blend", false}, {"depth", 4}},
                      fusion != nullptr ? fusion : nullptr);
        ra.ptr("partial", dws.p).ptr("y", dy.p);
        ra.i("e0", 1).i("e1", f.n).i("e2", f.dout).i("e3", f.ho).i("e4", f.wo).i("e5", f.k);
        ra.i("slab", static_cast<int64_t>(yElems)).i("splits", splits);
        ra.i("y_s0", 0).i("y_s1", static_cast<int64_t>(yElems / f.n));
        ra.i("y_s2", static_cast<int64_t>(f.ho) * f.wo * f.k)
            .i("y_s3", static_cast<int64_t>(f.wo) * f.k);
        ra.i("y_s4", f.k).i("y_s5", 1).f("alpha", 1.0).f("beta", 0.0);
        if(fusion != nullptr)
        {
            ra.ptr("bias", dbias.p);
        }
        if(red2 == nullptr)
        {
            std::printf("  FAIL %s: reduce did not compile\n", cfg.name().c_str());
            return 1;
        }
    }
    for(int rep = 0; rep < 2; ++rep)
    {
        HIP_OK(hipMemset(dy.p, 0x7f, out.size()));
        if(cfg.split)
        {
            HIP_OK(hipMemset(dws.p, 0x7f, static_cast<size_t>(splits) * yElems * 4));
        }
        if(!main->run(a) || (red2 != nullptr && !red2->run(ra)))
        {
            std::printf("  FAIL %s: launch (%s)\n", cfg.name().c_str(), p.what().c_str());
            return 1;
        }
        dy.down(0, rep == 0 ? out.data() : again.data(), out.size());
    }
    if(cfg.cf != 0)
    {
        out = toChannelsLast(out, f.n, outPixels, f.k, eb(dt));
        again = toChannelsLast(again, f.n, outPixels, f.k, eb(dt));
    }
    const bool withEpi = fusion != nullptr;
    const double epsT = dt == "f32" ? 1.1920929e-7 : dt == "f16" ? 9.765625e-4 : 7.8125e-3;
    const double perTerm = cfg.math ? 3e-5 : 2e-6;
    const double nterms = static_cast<double>(f.c) * cfg.kd * cfg.r * cfg.s;
    int bad = 0;
    double worst = 0.0;
    for(size_t i = 0; i < yElems; ++i)
    {
        double ref = d.ref[i];
        if(withEpi)
        {
            ref = std::max(0.0, ref + bias[i % f.k]);
        }
        const double got = loadElem(out, i, dt);
        const double tol = perTerm * nterms + 2.0 * epsT * (std::fabs(ref) + 1e-3);
        const double err = std::fabs(got - ref);
        const bool ok = !topRange         ? err <= tol
                        : std::isnan(ref) ? std::isnan(got)
                        : std::isinf(ref)
                            ? got == ref
                            : std::isfinite(got) && err <= 1e-3 * std::fabs(ref) + tol;
        if(!ok)
        {
            if(bad < 5)
            {
                std::printf("    mismatch at %zu: got %.7g ref %.7g\n", i, got, ref);
            }
            ++bad;
        }
        worst = std::max(worst, err / (std::fabs(ref) + 1e-3));
    }
    const bool repeat = std::memcmp(out.data(), again.data(), out.size()) == 0;
    std::printf("  %s %s: %s tile %dx%dx%d splits %d (%s)%s, worst rel %.3g\n",
                bad == 0 && repeat ? "ok  " : "FAIL",
                cfg.name().c_str(),
                p.what().c_str(),
                tile->th,
                tile->tw,
                tile->ds,
                splits,
                withEpi ? "bias+relu" : "plain",
                repeat ? "" : " NOT REPEATABLE",
                worst);
    return bad == 0 && repeat ? 0 : 1;
}

/// The problems a config runs: forward and backward data, one each with true convolution, asymmetric
/// padding, partial channel chunks (C = 2 bc + vec) and partial column blocks.
std::vector<Problem> problemsFor(const Cfg& cfg)
{
    std::vector<Problem> ps;
    // Split configs: 7 chunks, so the copies are 3 + 3 + 1 (a ragged last split); else 2 chunks and a part.
    // z-ring stages are whole bc channels: c = 2 bc.
    const int c = cfg.zring() ? 2 * cfg.bc : (cfg.split != 0 ? 6 : 2) * cfg.bc + cfg.vec;
    const int k = cfg.columns() + 8;
    Problem a;
    a.n = 2;
    a.c = c;
    a.k = k;
    a.dil = cfg.dil;
    if(cfg.kd > 1)
    {
        a.n = 1;
        a.d = 5;
        // A rows tile is one output plane's fixed tile: one whole tile and a ragged one along each axis.
        a.h = cfg.rows() ? cfg.wp * cfg.pw + 5 : cfg.zring() ? 2 * (cfg.bm / 16) : 7;
        a.w = cfg.rows() ? cfg.wq * 16 + 9 : cfg.zring() ? 32 : 9;
        a.pd = cfg.kd / 2;
        a.od = a.d + a.pd + (cfg.kd / 2 + 1) - cfg.kd + 1;
    }
    else if(cfg.line != 0)
    {
        // A one-row image (a line tile's shape): long enough for several tiles and a ragged last one.
        a.h = 1;
        a.w = 3 * cfg.pixels() + 37;
    }
    else if(cfg.rows())
    {
        // One whole rows tile and a ragged one along each axis; batch unfold (un > 1): a whole group of un images
        // and a ragged one.
        a.h = cfg.wp * cfg.pw + 5;
        a.w = cfg.wq * 16 / cfg.un + 9;
        a.n = cfg.un > 1 ? cfg.un + 1 : a.n;
    }
    else
    {
        a.h = 11;
        a.w = 19;
    }
    if(cfg.cf != 0)
    {
        // Channels-first rows read whole 16-byte runs on gfx950 (cf 1), dwords elsewhere: widths a multiple of 8.
        a.w = (a.w + 7) / 8 * 8;
    }
    a.ph = (cfg.r / 2) * a.dil;
    a.pw = (cfg.s / 2) * a.dil;
    // One extra trailing row of padding (none on a one-row image).
    a.oh = a.h + a.ph + (cfg.r / 2) * a.dil + (cfg.line != 0 ? 0 : 1) - (cfg.r - 1) * a.dil;
    a.ow = a.w + a.pw + (cfg.s / 2) * a.dil - (cfg.s - 1) * a.dil;
    ps.push_back(a);
    Problem b = a;
    b.backward = true;
    b.flip = true;
    b.krsc = true;
    // backward data: C becomes the forward form's output channels and K its reduction.
    b.c = cfg.columns() + 8;
    b.k = c;
    ps.push_back(b);
    if(cfg.zring())
    {
        // Output planes not whole tiles: the edges build (narrow tiles of 4 rows a fragment past the last whole
        // 16-column strip, a partial tile row).
        for(size_t i = 0; i < 2; ++i)
        {
            Problem e = ps[i];
            const int dh = (cfg.bm / 16 + 3) - e.h, dw = 20 - e.w;
            e.h += dh;
            e.oh += dh;
            e.w += dw;
            e.ow += dw;
            ps.push_back(e);
        }
    }
    return ps;
}

/// An image past 2^31 bytes through the large build: inputs and weights in {-1, 0, 1}, sampled outputs exact.
int runLarge(Kernels& ks, const Device& dev, const Cfg& cfg)
{
    const std::string dt = cfg.dtype;
    Problem p;
    p.n = 1;
    p.c = 16;
    p.k = 16;
    if(cfg.kd > 1)
    {
        p.d = 4;
        p.h = 4100;
        p.w = 4100;
        p.pd = 1;
        p.od = p.d + 2 * p.pd - cfg.kd + 1;
    }
    else
    {
        p.h = 8200;
        p.w = 8200;
    }
    if(cfg.cf != 0)
    {
        // Channels-first rows address a chunk's bc channels (every input plane of each) from one window, which
        // the planner keeps under 2 GiB: smaller planes, more channels, the image still past 2 GiB.
        p.c = std::max(72, 2 * cfg.bc);
        p.h = cfg.kd > 1 ? 2000 : 4000;
        p.w = p.h;
    }
    if(cfg.zring())
    {
        // z-ring stages are whole bc channels; 2900 x 2900 planes are not whole tiles, so this runs the large
        // build with its edge tiles (4 rows per narrow fragment).
        p.c = cfg.bc;
        p.h = 2900;
        p.w = 2900;
    }
    else if(jitkc_test::emuCases() && cfg.cf == 0 && cfg.kd == 1)
    {
        // Emulated: one whole chunk of channels and the smallest square image past 2^31 bytes (half the matrix
        // steps of 16 channels padded to a chunk).
        p.c = cfg.bc;
        p.h = 100;
        while(static_cast<size_t>(p.h) * p.h * p.c * eb(dt) <= (size_t{1} << 31))
        {
            p.h += 100;
        }
        p.w = p.h;
    }
    p.ph = cfg.r / 2;
    p.pw = cfg.s / 2;
    p.oh = p.h + 2 * p.ph - cfg.r + 1;
    p.ow = p.w + 2 * p.pw - cfg.s + 1;
    const auto f = formOf(p, cfg);
    if(f.c % cfg.vec != 0 || cfg.split != 0 || cfg.math != 0 || cfg.line != 0 || cfg.dil != 1)
    {
        return 0;
    }
    const size_t xElems = static_cast<size_t>(f.n) * f.di * f.hi * f.wi * f.c;
    const size_t yElems = static_cast<size_t>(f.n) * f.dout * f.ho * f.wo * f.k;
    if(xElems * eb(dt) < (size_t{1} << 31)
       || !conv_common_test::deviceHas((xElems + yElems) * eb(dt)))
    {
        std::printf("  skip large %s (memory)\n", cfg.name().c_str());
        return 0;
    }
    const long long columnBlocks = divUp(f.k, cfg.columns());
    const long long kpad = columnBlocks * cfg.columns();
    const long long chunks = divUp(f.c, cfg.bc);
    const long long cpad = chunks * cfg.bc;
    const int kaf = cfg.formatKa();
    // The config's own tile form: a rows config's fixed tile, else the halo / run planner's.
    auto tile = anyTileFor(f, cfg, columnBlocks, dev.cus);
    if(!tile.has_value())
    {
        return 0;
    }
    std::vector<uint8_t> hx(xElems * eb(dt));
    std::vector<uint8_t> hw(static_cast<size_t>(p.k) * p.c * cfg.kd * cfg.r * cfg.s * eb(dt));
    uint32_t st = 12345u;
    auto tri = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int>((st >> 20) % 3) - 1);
    };
    for(size_t i = 0; i < xElems; ++i)
    {
        storeElem(hx, i, tri(), dt);
    }
    for(size_t i = 0; i < hw.size() / eb(dt); ++i)
    {
        storeElem(hw, i, tri(), dt);
    }
    // Samples: outputs fed by input elements past 2^31 bytes, each plane's ends, random positions.
    std::vector<size_t> sample;
    const size_t pix = static_cast<size_t>(f.dout) * f.ho * f.wo;
    for(size_t q = 0; q < 2000; ++q)
    {
        sample.push_back((q * 2654435761u) % pix);
    }
    const size_t pastBytes = (size_t{1} << 31) / eb(dt) / f.c; // the input pixel at byte 2^31
    for(size_t q = 0; q < 64; ++q)
    {
        sample.push_back(std::min(pix - 1, pastBytes + q * 7));
    }
    sample.push_back(pix - 1);
    DevMem dx(hx.size());
    DevMem dw(hw.size());
    DevMem dy(yElems * eb(dt));
    DevMem dwf(static_cast<size_t>(cfg.kd) * cfg.r * cfg.s * cpad * kpad * eb(dt));
    if(cfg.cf != 0)
    {
        // Channels-first rows: x packed N C D H W (n = 1 here, so a channel is one contiguous plane run).
        const auto xcf
            = toChannelsFirst(hx, f.n, static_cast<size_t>(f.di) * f.hi * f.wi, f.c, eb(dt));
        dx.up(0, xcf.data(), xcf.size());
    }
    else if(jitkc_test::emuCases())
    {
        // Emulated: the kernel takes no strides (packed x), so the image stays past 2^31 bytes, but only the input
        // windows of the sampled outputs are uploaded (merged runs of a filter row's pixels); the other outputs
        // read x as allocated and are never checked.
        std::vector<std::pair<size_t, size_t>> runs; // [first, last) elements of x
        for(size_t pp : sample)
        {
            const int x = static_cast<int>(pp % f.wo);
            const int y = static_cast<int>((pp / f.wo) % f.ho);
            const int z = static_cast<int>(pp / (static_cast<size_t>(f.wo) * f.ho));
            const int ix0 = std::max(0, x - f.pw);
            const int ix1 = std::min(f.wi, x - f.pw + cfg.s);
            for(int t = 0; t < cfg.kd; ++t)
            {
                for(int r = 0; r < cfg.r; ++r)
                {
                    const int iz = z - f.pd + t;
                    const int iy = y - f.ph + r;
                    if(iz < 0 || iz >= f.di || iy < 0 || iy >= f.hi || ix0 >= ix1)
                    {
                        continue;
                    }
                    const size_t row = (static_cast<size_t>(iz) * f.hi + iy) * f.wi;
                    runs.emplace_back((row + ix0) * f.c, (row + ix1) * f.c);
                }
            }
        }
        std::sort(runs.begin(), runs.end());
        size_t i = 0;
        while(i < runs.size())
        {
            const size_t first = runs[i].first;
            size_t last = runs[i].second;
            for(++i; i < runs.size() && runs[i].first <= last; ++i)
            {
                last = std::max(last, runs[i].second);
            }
            dx.up(first * eb(dt), hx.data() + first * eb(dt), (last - first) * eb(dt));
        }
    }
    else
    {
        dx.up(0, hx.data(), hx.size());
    }
    dw.up(0, hw.data(), hw.size());
    json lk = cfg.knobs;
    lk["large"] = 1;
    lk["edges"] = tile->edges ? 1 : 0;
    const Kernel* main = ks.get(ks.large, "large", lk);
    json lfk = {{"src", dt}, {"dst", dt}, {"form", cfg.rows() ? "rows" : "mma"}};
    if(cfg.rows())
    {
        lfk["rsplit3"] = false;
        if(cfg.fn > 0 && kaf % 4 == 0 && kpad % (16 * cfg.fn) == 0 && cpad % kaf == 0)
        {
            lfk["tfn"] = cfg.fn;
            lfk["tkpl"] = kaf / 4;
        }
    }
    const Kernel* fmt = ks.get(ks.format, "format", lfk);
    if(main == nullptr || fmt == nullptr)
    {
        std::printf("  FAIL large %s: compile\n", cfg.name().c_str());
        return 1;
    }
    const auto ws = filterStrides(p, cfg);
    Args fa;
    fa.ptr("w", dw.p).ptr("wf", dwf.p);
    fa.i("ws_k", ws[0]).i("ws_c", ws[1]).i("ws_t", ws[2]).i("ws_r", ws[3]).i("ws_s", ws[4]);
    fa.i("k0", p.k).i("c0", p.c).i("kd", cfg.kd).i("r", cfg.r).i("s", cfg.s);
    fa.i("kpad", kpad)
        .i("cpad", cpad)
        .i("ka", kaf)
        .i("backward", 0)
        .i("flip", 0)
        .i("fn", cfg.rows() ? cfg.fn : 1)
        .i("alt", 0);
    Args a;
    a.ptr("x", dx.p).ptr("w", dwf.p).ptr("y", dy.p).ptr("ws", dy.p);
    a.i("n", f.n).i("c", f.c).i("k", f.k).i("di", f.di).i("hi", f.hi).i("wi", f.wi);
    a.i("dout", f.dout)
        .i("ho", f.ho)
        .i("wo", f.wo)
        .i("pad_d", f.pd)
        .i("pad_h", f.ph)
        .i("pad_w", f.pw);
    a.i("kpad", kpad).i("ca", cpad / kaf).i("th", tile->th).i("tw", tile->tw).i("ds", tile->ds);
    a.i("tiles_w", tile->tilesW).i("tiles_h", tile->tilesH).i("tiles_d", tile->tilesD);
    a.i("splits", 1).i("cps", chunks).i("xcds", dev.xcds);
    a.i("xcd_run", dev.xcds > 1 ? std::max(1, 2 * dev.cus / dev.xcds) : 0);
    a.i("rows_grid",
        cfg.rows()    ? std::min<long long>(tile->blocks, static_cast<long long>(dev.cus) * cfg.bpu)
        : cfg.zring() ? std::min<long long>(tile->blocks, dev.cus)
                      : 1);
    if(!fmt->run(fa) || !main->run(a))
    {
        std::printf("  FAIL large %s: launch\n", cfg.name().c_str());
        return 1;
    }
    int bad = 0;
    std::vector<uint8_t> o(f.k * eb(dt));
    for(size_t pp : sample)
    {
        const int x = static_cast<int>(pp % f.wo);
        const int y = static_cast<int>((pp / f.wo) % f.ho);
        const int z = static_cast<int>(pp / (static_cast<size_t>(f.wo) * f.ho));
        if(cfg.cf != 0)
        {
            // Channels-first: channel kk of pixel pp at kk pix + pp.
            for(int kk = 0; kk < f.k; ++kk)
            {
                dy.down(
                    (static_cast<size_t>(kk) * pix + pp) * eb(dt), o.data() + kk * eb(dt), eb(dt));
            }
        }
        else
        {
            dy.down(pp * f.k * eb(dt), o.data(), o.size());
        }
        for(int kk = 0; kk < f.k; ++kk)
        {
            long long acc = 0;
            for(int t = 0; t < cfg.kd; ++t)
            {
                for(int r = 0; r < cfg.r; ++r)
                {
                    for(int s = 0; s < cfg.s; ++s)
                    {
                        const int iz = z - f.pd + t;
                        const int iy = y - f.ph + r;
                        const int ix = x - f.pw + s;
                        if(iz < 0 || iz >= f.di || iy < 0 || iy >= f.hi || ix < 0 || ix >= f.wi)
                        {
                            continue;
                        }
                        const size_t ib = ((static_cast<size_t>(iz) * f.hi + iy) * f.wi + ix) * f.c;
                        for(int c = 0; c < f.c; ++c)
                        {
                            acc += static_cast<long long>(loadElem(hx, ib + c, dt))
                                   * static_cast<long long>(
                                       loadElem(hw, filterOffset(p, cfg, kk, c, t, r, s), dt));
                        }
                    }
                }
            }
            const double got = loadElem(o, kk, dt);
            if(got != static_cast<double>(acc))
            {
                if(bad < 5)
                {
                    std::printf(
                        "    large mismatch pixel %zu k %d: got %g ref %lld\n", pp, kk, got, acc);
                }
                ++bad;
            }
        }
    }
    std::printf("  %s large %s: %s (%zu samples)\n",
                bad == 0 ? "ok  " : "FAIL",
                cfg.name().c_str(),
                p.what().c_str(),
                sample.size());
    return bad == 0 ? 0 : 1;
}

/// The emulator's class of a config: kind, atom, dtype, three-bf16, every knob that selects a code form (split,
/// weight tiles, prefetch, run tiles, channels-first, line, dilation, ring, fma pipeline, rows forms), the halo
/// load (one element or a 16-byte vector) and the filter geometry: R x R, 1 x S, R x 1, 3-D (scalar loads: 2-D or
/// 3-D). Tile sizes (bm, bn, bc, waves, fma micro tile) and the filter extent within a geometry collapse.
std::string emuClass(const Cfg& cfg)
{
    const bool scalar = cfg.vec == 1;
    const std::string geom = cfg.kd > 1   ? "3d"
                             : scalar     ? "2d"
                             : cfg.r == 1 ? "1xS"
                             : cfg.s == 1 ? "Rx1"
                                          : "RxR";
    std::ostringstream o;
    o << cfg.kind << " " << cfg.atom << " " << cfg.dtype << (cfg.math ? " x3" : "") << " " << geom
      << (scalar ? " v1" : " v16B") << " split" << cfg.split << " bl" << cfg.bl << " xpf"
      << cfg.knobs["xpf"].get<int>() << " run" << (cfg.run != 0) << " cf" << cfg.cf << " line"
      << cfg.line << " dil" << (cfg.dil > 1) << " ring" << cfg.ring;
    if(cfg.fma())
    {
        o << " pipe" << cfg.knobs["pipe"].get<int>();
    }
    if(cfg.rows())
    {
        o << " un" << (cfg.un > 1) << " pp" << cfg.knobs["pp"].get<int>() << " epi"
          << cfg.knobs["epi"].get<int>();
    }
    return o.str();
}

std::vector<json> catalogOf(const std::string& path)
{
    std::ifstream in(path);
    const json d = json::parse(in);
    std::vector<json> out;
    for(const auto& e : d["hipdnn"]["catalog"])
    {
        out.push_back(e);
    }
    return out;
}

/// The z-ring tile's applicability needs output channels in fours: its 4-channel buffer stores must lie wholly
/// inside the output's resource (a straddling vector store loses its in-range dwords where the range check covers the
/// whole vector, gfx1250). A host-side check of the descriptor (jitkcKernelCheckArgs, a CDNA target the z-ring
/// admits): K = 64 admitted, K = 62 declined.
int zringChannelsInFours(const jitkcKernel_t* fwd, const std::string& dir)
{
    const json* z = nullptr;
    const auto catalog = catalogOf(dir + "conv_direct_fwd.jitkcd.json");
    for(const auto& e : catalog)
    {
        if(e.value("kind", "") == "zring")
        {
            z = &e;
            break;
        }
    }
    if(z == nullptr)
    {
        std::printf("FAIL zring applicability: no z-ring catalog vector\n");
        return 1;
    }
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(fwd, &kn);
    jitkcDiag_t* dg = nullptr;
    jitkcKnobsSetJson(kn, z->dump().c_str(), &dg);
    jitkcDiagDestroy(dg);
    const auto admits = [&](int64_t k) {
        jitkcArgs_t* a = nullptr;
        jitkcArgsCreate(&a);
        jitkcArgsSetInt(a, "k", k);
        jitkcDiag_t* d = nullptr;
        const bool ok = jitkcKernelCheckArgs(fwd, kn, "gfx942", a, &d) == JITKC_STATUS_SUCCESS;
        jitkcDiagDestroy(d);
        jitkcArgsDestroy(a);
        return ok;
    };
    const bool fours = admits(64);
    const bool other = admits(62);
    jitkcKnobsDestroy(kn);
    const bool ok = fours && !other;
    std::printf("%s zring applicability: K 64 %s, K 62 %s\n",
                ok ? "PASS" : "FAIL",
                fours ? "admitted" : "declined",
                other ? "admitted" : "declined");
    return ok ? 0 : 1;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx942";
    const std::string only = argc > 3 ? argv[3] : "";
    Kernels ks;
    ks.root = root;
    ks.target = target;
    jitkcContextCreate(nullptr, &ks.ctx);
    const std::string dir = root + "/direct/kernels/conv_direct/";
    ks.fwd = loadKernel(ks.ctx, dir + "conv_direct_fwd.jitkcd.json");
    jitkcKernel_t* tf32 = loadKernel(ks.ctx, dir + "conv_direct_fwd_tf32.jitkcd.json");
    ks.large = loadKernel(ks.ctx, dir + "conv_direct_large.jitkcd.json");
    ks.format = loadKernel(ks.ctx, dir + "conv_direct_format.jitkcd.json");
    ks.reduce = loadKernel(ks.ctx, conv_common_test::descriptorPath(root, "conv_split_reduce"));
    ks.split = loadKernel(ks.ctx, conv_common_test::descriptorPath(root, "conv_tf32_split"));
    if(ks.fwd == nullptr || tf32 == nullptr || ks.large == nullptr || ks.format == nullptr
       || ks.reduce == nullptr || ks.split == nullptr)
    {
        return 1;
    }
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, 0));
    Device dev;
    dev.cus = prop.multiProcessorCount;
    const std::string base = target.substr(0, target.find(':'));
    dev.xcds = base == "gfx942" || base == "gfx950" ? 8 : 0;

    int failures = zringChannelsInFours(ks.fwd, dir);
    int runs = 0;
    int admitted = 0;
    std::map<std::string, bool> fusedKind;
    std::map<std::string, bool> largeKind;
    std::vector<std::pair<json, jitkcKernel_t*>> all;
    for(const auto& e : catalogOf(dir + "conv_direct_fwd.jitkcd.json"))
    {
        all.emplace_back(e, ks.fwd);
    }
    for(const auto& e : catalogOf(dir + "conv_direct_fwd_tf32.jitkcd.json"))
    {
        all.emplace_back(e, tf32);
    }
    uint32_t seed = 1;
    jitkc_test::EmuSample sample;
    if(jitkc_test::emuCases())
    {
        std::setvbuf(stdout, nullptr, _IOLBF, 0); // progress in the log of a long emulated run
    }
    for(const auto& [knobs, kern] : all)
    {
        const Cfg cfg(knobs);
        if(!only.empty() && cfg.name().find(only) == std::string::npos)
        {
            continue;
        }
        // The config's constraints decide whether the target admits it (ship list, atom on target).
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(kern, &kn);
        jitkcDiag_t* dg = nullptr;
        jitkcKnobsSetJson(kn, knobs.dump().c_str(), &dg);
        const bool valid = jitkcCheck(kern, kn, target.c_str(), &dg) == JITKC_STATUS_SUCCESS;
        jitkcKnobsDestroy(kn);
        if(!valid)
        {
            continue;
        }
        ++admitted;
        if(!sample.keep(emuClass(cfg)))
        {
            continue;
        }
        const jitkcKernel_t* saved = ks.fwd;
        ks.fwd = kern;
        for(const auto& p : problemsFor(cfg))
        {
            failures += runCase(ks, dev, cfg, p, nullptr, seed++);
            ++runs;
        }
        const std::string kindKey
            = cfg.kind + (cfg.split ? "split" : "") + (cfg.kd > 1 ? "3d" : "2d");
        // Three-bf16: a weight past bf16's overflow keeps its outputs finite (once a kind).
        if(cfg.math && cfg.dtype == "f32" && !fusedKind["top" + kindKey])
        {
            fusedKind["top" + kindKey] = true;
            failures += runCase(ks, dev, cfg, problemsFor(cfg)[0], nullptr, seed++, true);
            ++runs;
        }
        if(!cfg.math && !fusedKind[kindKey])
        {
            fusedKind[kindKey] = true;
            failures += runCase(ks, dev, cfg, problemsFor(cfg)[0], BIAS_RELU, seed++);
            ++runs;
        }
        // Emulated: one large run overall, on the first 2-D matrix-core config (an fma or 3-D image past 2 GiB
        // takes hours on the emulator).
        const bool emu = jitkc_test::emuCases();
        const std::string largeKey = emu ? "one"
                                         : cfg.kind + (cfg.kd > 1 ? "3d" : "2d")
                                               + (cfg.run ? "run" : "") + (cfg.line ? "line" : "")
                                               + (cfg.dil > 1 ? "dil" : "");
        if(!cfg.math && cfg.split == 0 && cfg.dtype == "f16" && !largeKind[largeKey]
           && (!emu || (!cfg.fma() && cfg.kd == 1 && cfg.cf == 0)))
        {
            largeKind[largeKey] = true;
            failures += runLarge(ks, dev, cfg);
            ++runs;
        }
        ks.fwd = const_cast<jitkcKernel_t*>(saved);
    }
    sample.report("conv_direct catalog (admitted)");
    std::printf("%s: %d configs admitted on %s, %d runs, %d failures\n",
                failures == 0 && admitted > 0 ? "ALL PASS" : "FAILED",
                admitted,
                target.c_str(),
                runs,
                failures);
    return failures == 0 && admitted > 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return runTest(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
