// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_fft_{fwd,bwd,wrw}: overlap-save tiled FFT convolution, through the C API JIT, every stage of every direction
// launched in the engine's order (the plan below mirrors src/engines/jitkc/conv/fft/JitkcConvFft.cpp launchesOf), against a
// CPU f64 direct convolution of the device-rounded inputs. Cases: dense 2-D NCHW and NHWC, groups, dilation,
// asymmetric padding, convolution mode, 1-D rows, 1 x s filters on 2-D tiles, depthwise (fused forward / backward
// data, partitioned backward weights), a 31 x 31 filter on 64 x 64 tiles, several chunks (wrw: chunk 0 writes,
// later chunks add), every product tile (gn 16 / 32 / 64, tm 4 / 8), f32 / f16 / bf16, and a tensor past 2^31
// elements (x read, dx written past 2^31; when the device has the memory).
// Bound (the original's gtest bound, FFT error model): |y - ref| <= 8 log2(th tw) u32 max|ref| + 2 eps |ref|, eps
// the storage type's unit roundoff. Every output is poisoned first; a second run must reproduce the bits.
// Emulator (JITKC_TEST_CASES=emu): every case and direction runs once a tile class (the 1-D / 2-D / 64 x 64 tiles,
// depthwise, chunked), dense in every dtype; the chunked case on one image (three chunks, the last ragged); the
// non-finite fallback once a path and direction (dense bf16 with the twin check, depthwise and chunked f32 with
// infinities), without the plain engine's INFO runs; the past-2^31 case as on hardware.
#include "conv_common_test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace conv_common_test;
using namespace jitkc_test;

namespace
{

struct Prob
{
    std::string name;
    int64_t n = 1, g = 1, cg = 1, kg = 1, h = 1, w = 1, r = 1, s = 1;
    int64_t padH = 0, padW = 0, postH = 0, postW = 0, dilH = 1, dilW = 1;
    int flip = 0;
    bool nhwc = false;
    int64_t xsn = 0; // x's n stride (0: packed); past 2^31 tests
    int64_t spanH() const
    {
        return (r - 1) * dilH + 1;
    }
    int64_t spanW() const
    {
        return (s - 1) * dilW + 1;
    }
    int64_t ho() const
    {
        return h + padH + postH - spanH() + 1;
    }
    int64_t wo() const
    {
        return w + padW + postW - spanW() + 1;
    }
    int64_t c() const
    {
        return g * cg;
    }
    int64_t k() const
    {
        return g * kg;
    }
    bool depthwise() const
    {
        return cg == 1 && kg == 1;
    }
};

struct Cfg
{
    int64_t th, tw, pb, tb, gn = 64, tm = 4;
    int64_t forcedChunk = 0; // tiles a chunk (0: one chunk)
    bool nanfix = false; // the non-finite fallback
    bool inject = false; // one +inf and one NaN in the input read (x for fwd / wrw, dy for bwd)
    int64_t bins() const
    {
        return th * (tw / 2 + 1);
    }
};

struct View
{
    int64_t h, w, sn, sc, sh, sw;
};

/// Packed strides (n, c, h, w) of an activation.
View act(const Prob& p, int64_t c, int64_t h, int64_t w, bool nhwc, int64_t snOverride = 0)
{
    View v{h, w, 0, 0, 0, 0};
    if(nhwc)
    {
        v.sc = 1;
        v.sw = c;
        v.sh = c * w;
        v.sn = c * w * h;
    }
    else
    {
        v.sw = 1;
        v.sh = w;
        v.sc = w * h;
        v.sn = c * w * h;
    }
    if(snOverride != 0)
    {
        v.sn = snOverride;
    }
    (void)p;
    return v;
}

struct Launch
{
    std::string desc; // fwd / bwd / wrw
    std::string knobs;
    std::map<std::string, std::string> ptrs; // param -> "x" "w" "y" "fixed" "spec_a" "spec_b"
    std::map<std::string, int64_t> ints;
};

struct Plan
{
    std::vector<Launch> launches;
    int64_t fixedBytes = 0, aBytes = 0, bBytes = 0, flagsBytes = 0, dwfixBytes = 0;
    std::string why;
};

int64_t divUp(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

std::string knobsJson(const std::string& dir,
                      const std::string& dt,
                      const std::string& stage,
                      int64_t th,
                      int64_t tw,
                      int64_t pb,
                      int64_t tb,
                      int64_t gn,
                      int64_t tm,
                      bool nanfix = false)
{
    char buf[512];
    std::snprintf(
        buf,
        sizeof buf,
        R"({"direction":"%s","dtype":"%s","stage":"%s","th":%lld,"tw":%lld,"pb":%lld,"tb":%lld,"gn":%lld,"tm":%lld,"nanfix":%s})",
        dir.c_str(),
        dt.c_str(),
        stage.c_str(),
        static_cast<long long>(th),
        static_cast<long long>(tw),
        static_cast<long long>(pb),
        static_cast<long long>(tb),
        static_cast<long long>(gn),
        static_cast<long long>(tm),
        nanfix ? "true" : "false");
    return buf;
}

/// The engine's plan (JitkcConvFft.cpp planFft + launchesOf) for one config, the floor off.
Plan planFor(
    const Prob& p, const std::string& dir, const std::string& dt, const Cfg& c, int64_t units)
{
    Plan pl;
    const bool bwd = dir == "bwd";
    const bool wrw = dir == "wrw";
    const int64_t oh = c.th == 1 ? 1 : c.th - p.spanH() + 1;
    const int64_t ow = c.tw - p.spanW() + 1;
    if(oh < 1 || ow < 1 || (c.th == 1 && p.spanH() != 1))
    {
        pl.why = "does not fit";
        return pl;
    }
    const int64_t bins = c.bins();
    const int64_t ca = bwd ? p.kg : p.cg;
    const int64_t cb = bwd ? p.cg : p.kg;
    const int64_t dstH = bwd ? p.h : p.ho();
    const int64_t dstW = bwd ? p.w : p.wo();
    const int64_t tilesH = divUp(dstH, oh);
    const int64_t tilesW = divUp(dstW, ow);
    const int64_t tiles = p.n * tilesH * tilesW;
    const View x = act(p, p.c(), p.h, p.w, p.nhwc, p.xsn);
    const View y = act(p, p.k(), p.ho(), p.wo(), p.nhwc);
    const View wv{p.r, p.s, p.cg * p.r * p.s, p.r * p.s, p.s, 1};
    const int64_t flip = p.flip;

    std::map<std::string, int64_t> base;
    for(const char* name :
        {"chans",   "src_h",    "src_w",      "pad_t",   "pad_l",         "valid_h",
         "valid_w", "src_sn",   "src_sc",     "src_sh",  "src_sw",        "src2_h",
         "src2_w",  "valid2_h", "valid2_w",   "src2_sn", "src2_sc",       "src2_sh",
         "src2_sw", "dst_sn",   "dst_sc",     "dst_sh",  "dst_sw",        "p0",
         "pc",      "pc_grid",  "accumulate", "parts",   "tiles_per_part"})
    {
        base[name] = 0;
    }
    base["G"] = p.g;
    base["R"] = p.r;
    base["S"] = p.s;
    base["dil_h"] = p.dilH;
    base["dil_w"] = p.dilW;
    base["reflect"] = bwd ? 1 - flip : flip;
    base["ca"] = ca;
    base["cb"] = cb;
    base["dst_h"] = dstH;
    base["dst_w"] = dstW;
    base["oh"] = oh;
    base["ow"] = ow;
    base["tiles_h"] = tilesH;
    base["tiles_w"] = tilesW;
    base["bins"] = bins;
    base["flt_sk"] = wv.sn;
    base["flt_sc"] = wv.sc;
    base["flt_sr"] = wv.sh;
    base["flt_ss"] = wv.sw;

    const auto setSrc = [](std::map<std::string, int64_t>& m,
                           const View& v,
                           int64_t pt,
                           int64_t plft,
                           int64_t vh,
                           int64_t vw) {
        m["src_h"] = v.h;
        m["src_w"] = v.w;
        m["src_sn"] = v.sn;
        m["src_sc"] = v.sc;
        m["src_sh"] = v.sh;
        m["src_sw"] = v.sw;
        m["pad_t"] = pt;
        m["pad_l"] = plft;
        m["valid_h"] = vh;
        m["valid_w"] = vw;
    };
    const auto setDst = [](std::map<std::string, int64_t>& m, const View& v) {
        m["dst_sn"] = v.sn;
        m["dst_sc"] = v.sc;
        m["dst_sh"] = v.sh;
        m["dst_sw"] = v.sw;
    };
    // The fallback's stages (the engine's overlay): data, output, dw, and the filter stage that clears the marks
    // (not on the depthwise path, which marks its tiles in LDS).
    const auto tk = [&](const std::string& stage) {
        const bool fix = c.nanfix && (stage != "filter" || !p.depthwise());
        return knobsJson(dir, dt, stage, c.th, c.tw, c.pb, c.tb, 64, 4, fix);
    };
    const auto pk = [&](const std::string& stage) {
        return knobsJson(
            dir, "f32", stage, 16, 16, 8, 64, c.gn, c.tm, c.nanfix && stage == "wgrad");
    };
    const auto add = [&](const std::string& knobs,
                         std::map<std::string, std::string> ptrs,
                         std::map<std::string, int64_t> ints,
                         int64_t blocks) {
        for(const char* pname : {"src", "src2", "dst"})
        {
            ptrs.emplace(pname, "x");
        }
        ptrs["filt"] = "w";
        for(const char* pname : {"ws_out", "ws_a", "ws_b", "ws_y"})
        {
            ptrs.emplace(pname, "fixed");
        }
        ptrs["flags"] = "flags";
        ints["blocks"] = blocks;
        pl.launches.push_back(Launch{dir, knobs, std::move(ptrs), std::move(ints)});
    };

    // nanfix, backward weights: the clear at the start, each chunk's direct sums of its marked tiles.
    const int64_t dwElements = p.g * cb * ca * p.r * p.s;
    const auto addClear = [&](int64_t pcGrid) {
        auto clear = base;
        clear["pc_grid"] = pcGrid;
        add(tk("nf_clear"),
            {{"ws_out", "dwfix"}},
            clear,
            std::clamp<int64_t>(divUp(std::max(p.g * pcGrid + 1, dwElements), 256), 1, 4096));
    };
    const auto addFix = [&](std::map<std::string, int64_t> fix) {
        setSrc(fix, x, p.padH, p.padW, c.th, c.tw);
        fix["src2_h"] = y.h;
        fix["src2_w"] = y.w;
        fix["src2_sn"] = y.sn;
        fix["src2_sc"] = y.sc;
        fix["src2_sh"] = y.sh;
        fix["src2_sw"] = y.sw;
        add(tk("wfix"),
            {{"src", "x"}, {"src2", "y"}, {"ws_out", "dwfix"}},
            fix,
            divUp(dwElements, 256));
    };
    if(c.nanfix && wrw)
    {
        pl.dwfixBytes = dwElements * 4;
    }
    if(p.depthwise())
    {
        if(c.gn != 64 || c.tm != 4)
        {
            pl.why = "depthwise takes gn 64 / tm 4";
            return pl;
        }
        pl.fixedBytes = p.g * bins * 8;
        if(wrw)
        {
            const int64_t blocks = divUp(tiles, c.pb);
            const int64_t parts = std::clamp<int64_t>(divUp(4 * units, p.g), 1, blocks);
            const int64_t perPart = divUp(blocks, parts) * c.pb;
            const int64_t nparts = divUp(tiles, perPart);
            pl.aBytes = nparts * pl.fixedBytes;
            auto partial = base;
            partial["p0"] = 0;
            partial["pc"] = tiles;
            partial["pc_grid"] = tiles;
            partial["parts"] = nparts;
            partial["tiles_per_part"] = perPart;
            setSrc(partial, x, p.padH, p.padW, c.th, c.tw);
            partial["src2_h"] = y.h;
            partial["src2_w"] = y.w;
            partial["src2_sn"] = y.sn;
            partial["src2_sc"] = y.sc;
            partial["src2_sh"] = y.sh;
            partial["src2_sw"] = y.sw;
            partial["valid2_h"] = oh;
            partial["valid2_w"] = ow;
            if(c.nanfix)
            {
                pl.flagsBytes = (p.g * tiles + 1) * 4;
                addClear(tiles);
            }
            add(tk("dw_wgrad"),
                {{"src", "x"}, {"src2", "y"}, {"ws_out", "spec_a"}},
                partial,
                p.g * nparts);
            if(c.nanfix)
            {
                addFix(partial);
            }
            auto fold = base;
            fold["parts"] = nparts;
            add(knobsJson(dir, "f32", "dw_fold", c.th, c.tw, c.pb, c.tb, 64, 4),
                {{"ws_a", "spec_a"}, {"ws_y", "fixed"}},
                fold,
                divUp(p.g * bins, 256));
            auto inv = base;
            inv["reflect"] = flip;
            setDst(inv, wv);
            add(tk("wgrad_out"), {{"dst", "w"}, {"ws_y", "fixed"}, {"ws_out", "dwfix"}}, inv, p.g);
            return pl;
        }
        add(tk("filter"), {{"ws_out", "fixed"}}, base, p.g);
        auto fused = base;
        fused["p0"] = 0;
        fused["pc"] = tiles;
        fused["pc_grid"] = tiles;
        setSrc(fused,
               bwd ? y : x,
               bwd ? p.spanH() - 1 - p.padH : p.padH,
               bwd ? p.spanW() - 1 - p.padW : p.padW,
               c.th,
               c.tw);
        setDst(fused, bwd ? x : y);
        add(tk("dw"),
            {{"src", bwd ? "y" : "x"}, {"dst", bwd ? "x" : "y"}, {"ws_b", "fixed"}},
            fused,
            p.g * divUp(tiles, c.pb));
        return pl;
    }

    const int64_t chunk = c.forcedChunk > 0 ? std::min(c.forcedChunk, tiles) : tiles;
    const int64_t chunks = divUp(tiles, chunk);
    pl.fixedBytes = p.g * bins * ca * cb * 8;
    pl.aBytes = p.g * bins * ca * chunk * 8;
    pl.bBytes = p.g * bins * cb * chunk * 8;
    const auto dataGrid = [&](int64_t ch) { return divUp(chunk, c.pb) * p.g * ch; };
    pl.flagsBytes = c.nanfix ? (p.g * chunk + 1) * 4 : 0;
    if(wrw)
    {
        if(c.nanfix)
        {
            addClear(chunk);
        }
        for(int64_t k = 0; k < chunks; ++k)
        {
            auto args = base;
            args["p0"] = k * chunk;
            args["pc"] = std::min(chunk, tiles - k * chunk);
            args["pc_grid"] = chunk;
            auto dx = args;
            setSrc(dx, x, p.padH, p.padW, c.th, c.tw);
            dx["chans"] = ca;
            add(tk("data"), {{"src", "x"}, {"ws_out", "spec_a"}}, dx, dataGrid(ca));
            auto dd = args;
            setSrc(dd, y, 0, 0, oh, ow);
            dd["chans"] = cb;
            add(tk("data"), {{"src", "y"}, {"ws_out", "spec_b"}}, dd, dataGrid(cb));
            auto pr = args;
            pr["accumulate"] = k > 0 ? 1 : 0;
            add(pk("wgrad"),
                {{"ws_a", "spec_a"}, {"ws_b", "spec_b"}, {"ws_y", "fixed"}},
                pr,
                p.g * bins * divUp(cb, c.gn) * divUp(ca, 4096 / c.gn));
            if(c.nanfix)
            {
                addFix(args);
            }
        }
        auto inv = base;
        inv["reflect"] = flip;
        setDst(inv, wv);
        add(tk("wgrad_out"),
            {{"dst", "w"}, {"ws_y", "fixed"}, {"ws_out", "dwfix"}},
            inv,
            p.g * cb * divUp(ca, c.pb));
        return pl;
    }
    auto filter = base;
    filter["pc_grid"] = chunk;
    add(tk("filter"), {{"ws_out", "fixed"}}, filter, p.g * ca * divUp(cb, c.pb));
    const int64_t bm = (256 / (c.gn / 4)) * c.tm;
    for(int64_t k = 0; k < chunks; ++k)
    {
        auto args = base;
        args["p0"] = k * chunk;
        args["pc"] = std::min(chunk, tiles - k * chunk);
        args["pc_grid"] = chunk;
        auto data = args;
        setSrc(data,
               bwd ? y : x,
               bwd ? p.spanH() - 1 - p.padH : p.padH,
               bwd ? p.spanW() - 1 - p.padW : p.padW,
               c.th,
               c.tw);
        data["chans"] = ca;
        add(tk("data"), {{"src", bwd ? "y" : "x"}, {"ws_out", "spec_a"}}, data, dataGrid(ca));
        add(pk("product"),
            {{"ws_a", "spec_a"}, {"ws_b", "fixed"}, {"ws_y", "spec_b"}},
            args,
            p.g * bins * divUp(cb, c.gn) * divUp(chunk, bm));
        auto out = data; // the data stage's view of src: the fallback correlates it directly
        out["chans"] = 0;
        setDst(out, bwd ? x : y);
        add(tk("output"),
            {{"src", bwd ? "y" : "x"}, {"dst", bwd ? "x" : "y"}, {"ws_y", "spec_b"}},
            out,
            dataGrid(cb));
    }
    return pl;
}

/// Host tensors in compact packed form (the reference's view) and their device copies, which may use a larger n
/// stride (x of the past-2^31 case).
struct Tensor
{
    std::string dt;
    int64_t images = 1;
    int64_t perImage = 0; // elements an image (compact)
    int64_t devSn = 0; // device n stride (elements)
    std::vector<float> val; // rounded values, compact
    std::unique_ptr<DevMem> dev;

    Tensor(const std::string& d, int64_t n, int64_t per, int64_t sn)
        : dt(d)
        , images(n)
        , perImage(per)
        , devSn(sn == 0 ? per : sn)
        , val(static_cast<size_t>(n * per))
    {
        dev = std::make_unique<DevMem>(static_cast<size_t>(((n - 1) * devSn + per) * es()));
    }
    size_t es() const
    {
        return elemBytes(dt);
    }
    void fill(uint32_t seed)
    {
        std::vector<uint8_t> bits(val.size() * es());
        randomFill(bits, dt, seed);
        for(size_t i = 0; i < val.size(); ++i)
        {
            if(es() == 4)
            {
                std::memcpy(&val[i], &bits[i * 4], 4);
            }
            else
            {
                uint16_t b;
                std::memcpy(&b, &bits[i * 2], 2);
                val[i] = fromBits(b, dt);
            }
        }
        upload(bits);
    }
    void upload(const std::vector<uint8_t>& bits) const
    {
        for(int64_t n = 0; n < images; ++n)
        {
            dev->up(static_cast<size_t>(n * devSn) * es(),
                    &bits[static_cast<size_t>(n * perImage) * es()],
                    static_cast<size_t>(perImage) * es());
        }
    }
    void poison() const
    {
        for(int64_t n = 0; n < images; ++n)
        {
            HIP_OK(hipMemset(dev->at(static_cast<size_t>(n * devSn) * es()),
                             0xff,
                             static_cast<size_t>(perImage) * es()));
        }
    }
    std::vector<uint8_t> download() const
    {
        std::vector<uint8_t> bits(val.size() * es());
        for(int64_t n = 0; n < images; ++n)
        {
            dev->down(static_cast<size_t>(n * devSn) * es(),
                      &bits[static_cast<size_t>(n * perImage) * es()],
                      static_cast<size_t>(perImage) * es());
        }
        return bits;
    }
    /// Element i (compact) set to v on the host and the device (bits of the element type).
    void setOne(size_t i, float v)
    {
        uint8_t b[4];
        if(es() == 4)
        {
            std::memcpy(b, &v, 4);
        }
        else
        {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            // inf and NaN have exact f16 / bf16 forms.
            const uint16_t h = dt == "bf16"
                                   ? static_cast<uint16_t>((u >> 16) | (std::isnan(v) ? 0x40u : 0u))
                                   : toBits(v, dt);
            std::memcpy(b, &h, 2);
        }
        val[i] = v;
        const int64_t n = static_cast<int64_t>(i) / perImage;
        const int64_t r = static_cast<int64_t>(i) % perImage;
        dev->up(static_cast<size_t>(n * devSn + r) * es(), b, es());
    }
    float valueOf(const std::vector<uint8_t>& bits, size_t i) const
    {
        if(es() == 4)
        {
            float v;
            std::memcpy(&v, &bits[i * 4], 4);
            return v;
        }
        uint16_t b;
        std::memcpy(&b, &bits[i * 2], 2);
        return fromBits(b, dt);
    }
};

/// Compact index of an activation element (n, c, h, w) in the layout's packed order.
int64_t actIndex(
    const Prob& p, int64_t C, int64_t H, int64_t W, int64_t n, int64_t c, int64_t h, int64_t w)
{
    return p.nhwc ? ((n * H + h) * W + w) * C + c : ((n * C + c) * H + h) * W + w;
}

std::vector<double> reference(
    const Prob& p, const std::string& dir, const Tensor& x, const Tensor& w, const Tensor& y)
{
    const int64_t C = p.c(), K = p.k(), H = p.h, Wd = p.w, P = p.ho(), Q = p.wo();
    const auto xi = [&](int64_t n, int64_t c, int64_t h, int64_t ww) {
        return actIndex(p, C, H, Wd, n, c, h, ww);
    };
    const auto yi = [&](int64_t n, int64_t k, int64_t h, int64_t ww) {
        return actIndex(p, K, P, Q, n, k, h, ww);
    };
    const auto wi = [&](int64_t k, int64_t c, int64_t r, int64_t s) {
        return ((k * p.cg + c) * p.r + r) * p.s + s;
    };
    std::vector<double> out;
    if(dir == "fwd")
    {
        out.assign(static_cast<size_t>(p.n * K * P * Q), 0.0);
        for(int64_t n = 0; n < p.n; ++n)
            for(int64_t k = 0; k < K; ++k)
                for(int64_t oh = 0; oh < P; ++oh)
                    for(int64_t ow = 0; ow < Q; ++ow)
                    {
                        const int64_t g = k / p.kg;
                        double acc = 0;
                        for(int64_t c = 0; c < p.cg; ++c)
                            for(int64_t r = 0; r < p.r; ++r)
                                for(int64_t s = 0; s < p.s; ++s)
                                {
                                    const int64_t ih = oh - p.padH + r * p.dilH;
                                    const int64_t iw = ow - p.padW + s * p.dilW;
                                    if(ih < 0 || ih >= H || iw < 0 || iw >= Wd)
                                        continue;
                                    const int64_t rr = p.flip ? p.r - 1 - r : r;
                                    const int64_t ss = p.flip ? p.s - 1 - s : s;
                                    acc += static_cast<double>(x.val[xi(n, g * p.cg + c, ih, iw)])
                                           * w.val[wi(k, c, rr, ss)];
                                }
                        out[yi(n, k, oh, ow)] = acc;
                    }
    }
    else if(dir == "bwd")
    {
        out.assign(static_cast<size_t>(p.n * C * H * Wd), 0.0);
        for(int64_t n = 0; n < p.n; ++n)
            for(int64_t k = 0; k < K; ++k)
                for(int64_t oh = 0; oh < P; ++oh)
                    for(int64_t ow = 0; ow < Q; ++ow)
                    {
                        const int64_t g = k / p.kg;
                        const double dy = y.val[yi(n, k, oh, ow)];
                        for(int64_t c = 0; c < p.cg; ++c)
                            for(int64_t r = 0; r < p.r; ++r)
                                for(int64_t s = 0; s < p.s; ++s)
                                {
                                    const int64_t ih = oh - p.padH + r * p.dilH;
                                    const int64_t iw = ow - p.padW + s * p.dilW;
                                    if(ih < 0 || ih >= H || iw < 0 || iw >= Wd)
                                        continue;
                                    const int64_t rr = p.flip ? p.r - 1 - r : r;
                                    const int64_t ss = p.flip ? p.s - 1 - s : s;
                                    out[xi(n, g * p.cg + c, ih, iw)]
                                        += dy * w.val[wi(k, c, rr, ss)];
                                }
                    }
    }
    else
    {
        out.assign(static_cast<size_t>(K * p.cg * p.r * p.s), 0.0);
        for(int64_t n = 0; n < p.n; ++n)
            for(int64_t k = 0; k < K; ++k)
                for(int64_t oh = 0; oh < P; ++oh)
                    for(int64_t ow = 0; ow < Q; ++ow)
                    {
                        const int64_t g = k / p.kg;
                        const double dy = y.val[yi(n, k, oh, ow)];
                        for(int64_t c = 0; c < p.cg; ++c)
                            for(int64_t r = 0; r < p.r; ++r)
                                for(int64_t s = 0; s < p.s; ++s)
                                {
                                    const int64_t ih = oh - p.padH + r * p.dilH;
                                    const int64_t iw = ow - p.padW + s * p.dilW;
                                    if(ih < 0 || ih >= H || iw < 0 || iw >= Wd)
                                        continue;
                                    const int64_t rr = p.flip ? p.r - 1 - r : r;
                                    const int64_t ss = p.flip ? p.s - 1 - s : s;
                                    out[wi(k, c, rr, ss)]
                                        += dy * x.val[xi(n, g * p.cg + c, ih, iw)];
                                }
                    }
    }
    return out;
}

double storageEps(const std::string& dt)
{
    return dt == "f32"   ? std::ldexp(1.0, -24)
           : dt == "f16" ? std::ldexp(1.0, -11)
                         : std::ldexp(1.0, -8);
}

struct Ctx
{
    jitkcContext_t* ctx = nullptr;
    std::map<std::string, jitkcKernel_t*> kern; // fwd / bwd / wrw
    std::map<std::string, std::unique_ptr<Kernel>> cache;
    std::string target;

    Kernel* get(const std::string& dir, const std::string& knobs)
    {
        const std::string key = dir + knobs;
        auto it = cache.find(key);
        if(it == cache.end())
        {
            it = cache.emplace(key, std::make_unique<Kernel>(ctx, kern[dir], knobs, target)).first;
        }
        return it->second->art != nullptr ? it->second.get() : nullptr;
    }
};

/// Runs one (problem, direction, dtype, config); returns the failures (0 or 1).
int runCase(Ctx& cx,
            const Prob& p,
            const std::string& dir,
            const std::string& dt,
            const Cfg& c,
            int64_t units = 8,
            std::vector<uint8_t>* outBits = nullptr)
{
    char label[256];
    std::snprintf(label,
                  sizeof label,
                  "%-14s %s %-4s t%lldx%lld pb%lld tb%lld g%lld m%lld%s",
                  p.name.c_str(),
                  dir.c_str(),
                  dt.c_str(),
                  static_cast<long long>(c.th),
                  static_cast<long long>(c.tw),
                  static_cast<long long>(c.pb),
                  static_cast<long long>(c.tb),
                  static_cast<long long>(c.gn),
                  static_cast<long long>(c.tm),
                  c.forcedChunk > 0 ? " chunked" : "");
    std::string tag = label;
    tag += c.nanfix ? " nanfix" : "";
    tag += c.inject ? " inf+nan" : "";
    std::snprintf(label, sizeof label, "%s", tag.c_str());
    const Plan pl = planFor(p, dir, dt, c, units);
    if(!pl.why.empty())
    {
        std::printf("%s  FAIL (plan: %s)\n", label, pl.why.c_str());
        return 1;
    }
    Tensor x(dt, p.n, p.c() * p.h * p.w, p.xsn);
    Tensor w(dt, 1, p.k() * p.cg * p.r * p.s, 0);
    Tensor y(dt, p.n, p.k() * p.ho() * p.wo(), 0);
    Tensor* out = dir == "fwd" ? &y : dir == "bwd" ? &x : &w;
    if(dir != "bwd")
    {
        x.fill(11);
    }
    if(dir != "wrw")
    {
        w.fill(23);
    }
    if(dir != "fwd")
    {
        y.fill(37);
    }
    if(c.inject)
    {
        Tensor& src = dir == "bwd" ? y : x;
        src.setOne(src.val.size() / 5, INFINITY);
        src.setOne((3 * src.val.size()) / 4, NAN);
    }
    const auto ref = reference(p, dir, x, w, y);
    const DevMem fixed(static_cast<size_t>(pl.fixedBytes));
    const DevMem specA(static_cast<size_t>(pl.aBytes));
    const DevMem specB(static_cast<size_t>(pl.bBytes));
    const DevMem flags(static_cast<size_t>(pl.flagsBytes));
    const DevMem dwfix(static_cast<size_t>(pl.dwfixBytes));
    if(pl.dwfixBytes > 0)
    {
        HIP_OK(hipMemset(dwfix.p, 0x5a, dwfix.bytes)); // the nf_clear stage must clear it
    }
    if(pl.flagsBytes > 0)
    {
        HIP_OK(hipMemset(flags.p, 0x5a, flags.bytes)); // the filter stage must clear it
    }
    const auto ptrOf = [&](const std::string& what) -> const void* {
        if(what == "x")
            return x.dev->p;
        if(what == "w")
            return w.dev->p;
        if(what == "y")
            return y.dev->p;
        if(what == "spec_a")
            return specA.p;
        if(what == "spec_b")
            return specB.p;
        if(what == "flags")
            return flags.p;
        if(what == "dwfix")
            return dwfix.p;
        return fixed.p;
    };
    std::vector<uint8_t> first;
    for(int round = 0; round < 2; ++round)
    {
        out->poison();
        HIP_OK(hipMemset(fixed.p, 0xff, fixed.bytes));
        for(const Launch& l : pl.launches)
        {
            Kernel* k = cx.get(l.desc, l.knobs);
            if(k == nullptr)
            {
                std::printf("%s  FAIL (compile %s)\n", label, l.knobs.c_str());
                return 1;
            }
            Args a;
            for(const auto& [n, v] : l.ptrs)
            {
                a.ptr(n, ptrOf(v));
            }
            for(const auto& [n, v] : l.ints)
            {
                a.i(n, v);
            }
            if(!k->run(a))
            {
                std::printf("%s  FAIL (launch %s)\n", label, l.knobs.c_str());
                return 1;
            }
        }
        auto bits = out->download();
        if(round == 0)
        {
            first = std::move(bits);
        }
        else if(bits != first)
        {
            std::printf("%s  FAIL (relaunch differs)\n", label);
            return 1;
        }
    }
    if(outBits != nullptr)
    {
        *outBits = first;
    }
    if(c.inject)
    {
        // PyTorch's non-finite outputs: each one the same class (NaN, +inf, -inf) here, every finite one within
        // the bound. Without the fallback the FFT poisons whole tiles: counted, not graded.
        double maxFinite = 0;
        for(const double v : ref)
        {
            maxFinite = std::isfinite(v) ? std::max(maxFinite, std::abs(v)) : maxFinite;
        }
        const double bound0
            = 8.0 * std::log2(static_cast<double>(c.th * c.tw)) * std::ldexp(1.0, -24) * maxFinite;
        size_t refBad = 0, gotBad = 0, classDiff = 0, extra = 0, finiteBad = 0;
        for(size_t i = 0; i < ref.size(); ++i)
        {
            const double got = out->valueOf(first, i);
            const bool rf = std::isfinite(ref[i]);
            const bool gf = std::isfinite(got);
            refBad += rf ? 0 : 1;
            gotBad += gf ? 0 : 1;
            if(!rf)
            {
                const bool same = std::isnan(ref[i]) ? std::isnan(got) : got == ref[i];
                classDiff += same ? 0 : 1;
            }
            else if(!gf)
            {
                ++extra;
            }
            else if(!(std::abs(got - ref[i]) <= bound0 + 2 * storageEps(dt) * std::abs(ref[i])))
            {
                ++finiteBad;
            }
        }
        const bool pass = !c.nanfix || (classDiff == 0 && extra == 0 && finiteBad == 0);
        std::printf(
            "%s  %s  torch non-finite %zu, here %zu (class differs %zu, extra %zu), finite out of "
            "bound %zu\n",
            label,
            c.nanfix ? (pass ? "PASS" : "FAIL") : "INFO",
            refBad,
            gotBad,
            classDiff,
            extra,
            finiteBad);
        return pass ? 0 : 1;
    }
    double maxRef = 0, sq = 0;
    for(const double v : ref)
    {
        maxRef = std::max(maxRef, std::abs(v));
        sq += v * v;
    }
    const double rms = std::sqrt(sq / static_cast<double>(std::max<size_t>(ref.size(), 1)));
    const double u32 = std::ldexp(1.0, -24);
    const double absBound = 8.0 * std::log2(static_cast<double>(c.th * c.tw)) * u32 * maxRef;
    const double eps = storageEps(dt);
    double worst = 0, maxErr = 0;
    size_t bad = 0, firstBad = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        const double got = out->valueOf(first, i);
        const double err = std::abs(got - ref[i]);
        const double bound = absBound + 2 * eps * std::abs(ref[i]);
        if(!(err <= bound))
        {
            if(bad++ == 0)
            {
                firstBad = i;
            }
        }
        maxErr = std::max(maxErr, std::isnan(err) ? INFINITY : err);
        worst = std::max(worst, std::isnan(err) ? INFINITY : err / bound);
    }
    std::printf("%s  %s  max|err|/rms %.2f u32, worst/bound %.3f, %zu outputs%s\n",
                label,
                bad == 0 ? "PASS" : "FAIL",
                rms > 0 ? maxErr / rms / u32 : 0.0,
                worst,
                ref.size(),
                bad == 0 ? "" : " (relaunch ok)");
    if(bad != 0)
    {
        std::printf("    %zu bad, first at %zu: got %.9g ref %.9g\n",
                    bad,
                    firstBad,
                    out->valueOf(first, firstBad),
                    ref[firstBad]);
    }
    return bad == 0 ? 0 : 1;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    Ctx cx;
    cx.target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContextCreate(nullptr, &cx.ctx);
    for(const char* d : {"fwd", "bwd", "wrw"})
    {
        const std::string desc = root + "/fft/kernels/conv_fft/conv_fft_" + d + ".jitkcd.json";
        cx.kern[d] = loadKernel(cx.ctx, desc);
        if(cx.kern[d] == nullptr)
        {
            return 1;
        }
    }
    const std::vector<std::string> dirs{"fwd", "bwd", "wrw"};
    const char* facts = jitkcTargetFactsJson(cx.target.c_str());
    const std::string f = facts != nullptr ? facts : "";
    const bool wave32Gfx11Plus = f.find("\"wave_size\":32") != std::string::npos
                                 && f.find("\"gfx_major\":1") != std::string::npos
                                 && f.find("\"gfx_major\":10") == std::string::npos;
    const int64_t oneTile64Threads = wave32Gfx11Plus ? 64 : 256;
    const std::vector<std::string> dts{"f32", "f16", "bf16"};

    Prob dense{
        .name = "dense5x5", .n = 2, .g = 1, .cg = 6, .kg = 10, .h = 19, .w = 23, .r = 5, .s = 5};
    dense.padH = dense.padW = dense.postH = dense.postW = 2;
    Prob nhwc{
        .name = "nhwc-g2-dil", .n = 2, .g = 2, .cg = 4, .kg = 6, .h = 17, .w = 29, .r = 3, .s = 7};
    nhwc.padH = 1;
    nhwc.padW = 3;
    nhwc.postH = 3;
    nhwc.postW = 0;
    nhwc.dilH = 2;
    nhwc.flip = 1;
    nhwc.nhwc = true;
    Prob row{
        .name = "1d-k15", .n = 3, .g = 1, .cg = 16, .kg = 8, .h = 1, .w = 100, .r = 1, .s = 15};
    row.padW = row.postW = 7;
    Prob onexs{.name = "1xs-2d", .n = 2, .g = 1, .cg = 5, .kg = 7, .h = 5, .w = 40, .r = 1, .s = 9};
    onexs.padW = 4;
    onexs.postW = 4;
    onexs.nhwc = true;
    Prob dw{.name = "depthwise13",
            .n = 2,
            .g = 6,
            .cg = 1,
            .kg = 1,
            .h = 30,
            .w = 27,
            .r = 13,
            .s = 13};
    dw.padH = dw.padW = dw.postH = dw.postW = 6;
    dw.flip = 1;
    Prob big31{
        .name = "dense31x31", .n = 1, .g = 1, .cg = 3, .kg = 4, .h = 40, .w = 40, .r = 31, .s = 31};
    big31.padH = big31.padW = big31.postH = big31.postW = 15;
    Prob small{
        .name = "chunked3x3", .n = 4, .g = 1, .cg = 9, .kg = 70, .h = 20, .w = 13, .r = 3, .s = 3};
    small.padH = small.padW = small.postH = small.postW = 1;
    if(emuCases())
    {
        small.n = 1; // the 8 x 8 tiles: 12 tiles, chunks of 5, 5 and 2
    }

    int failures = 0;
    int runs = 0;
    // The emulator's class: the direction, the case, its tile class and (dense) the dtype. The plain outputs it
    // keeps are the non-finite twins' reference.
    EmuSample emu;
    std::map<std::string, std::vector<uint8_t>> plainBits;
    const auto plainKey
        = [](const Prob& p, const std::string& d, const std::string& t, const Cfg& c) {
              return d + " " + p.name + " " + t + " " + std::to_string(c.th) + "x"
                     + std::to_string(c.tw) + " pb" + std::to_string(c.pb) + " tb"
                     + std::to_string(c.tb) + " g" + std::to_string(c.gn) + " m"
                     + std::to_string(c.tm) + " k" + std::to_string(c.forcedChunk);
          };
    const auto run = [&](const Prob& p, const std::string& d, const std::string& t, const Cfg& c) {
        const std::string tiles
            = c.forcedChunk > 0 ? "chunked" : std::to_string(c.th) + "x" + std::to_string(c.tw);
        if(!emu.keep(d + " " + p.name + " " + tiles + (p.name == "dense5x5" ? " " + t : "")))
        {
            return;
        }
        std::vector<uint8_t> bits;
        failures += runCase(cx, p, d, t, c, 8, emuCases() ? &bits : nullptr);
        if(emuCases())
        {
            plainBits[plainKey(p, d, t, c)] = std::move(bits);
        }
        ++runs;
    };
    for(const auto& d : dirs)
    {
        for(const auto& t : dts)
        {
            run(dense, d, t, Cfg{16, 16, 8, 64, 64, 4});
            run(nhwc, d, t, Cfg{32, 32, 4, 64, 16, 4});
            run(row, d, t, Cfg{1, 64, 32, 64, 32, 4});
            run(dw, d, t, Cfg{32, 32, 2, 64, 64, 4});
        }
        run(onexs, d, "f32", Cfg{1, 32, 64, 64, 64, d == "wrw" ? 4 : 8});
        // The one-tile 64 x 64 block at 256 threads is declined on wave32 gfx11 / gfx12 (it spills there): the
        // descriptors' applicability. Those targets run it at 64 threads.
        run(big31, d, "f32", Cfg{64, 64, 1, oneTile64Threads, 64, 4});
        run(big31, d, "bf16", Cfg{64, 64, 2, 256, 32, 4});
        run(dw, d, "f16", Cfg{16, 16, 16, 256, 64, 4});
        run(small, d, "f32", Cfg{8, 8, 16, 64, 64, d == "wrw" ? 4 : 8, 5});
        run(small, d, "f16", Cfg{16, 16, 4, 64, 16, 4, 3});
    }
    // The non-finite fallback (every direction): with finite inputs its outputs are the plain engine's bit for bit; with
    // one +inf and one NaN it matches PyTorch's non-finite outputs (class by class), the plain engine's count is
    // reported beside it.
    for(const std::string d : {"fwd", "bwd", "wrw"})
    {
        struct Twin
        {
            const Prob* p;
            Cfg c;
        };
        for(const Twin& t : {Twin{&dense, Cfg{16, 16, 8, 64, 64, 4}},
                             Twin{&nhwc, Cfg{32, 32, 4, 64, 16, 4}},
                             Twin{&row, Cfg{1, 64, 32, 64, 32, 4}},
                             Twin{&dw, Cfg{32, 32, 2, 64, 64, 4}},
                             Twin{&small, Cfg{8, 8, 16, 64, 64, d == "wrw" ? 4 : 8, 5}}})
        {
            for(const std::string dt : {"f32", "bf16"})
            {
                // The emulator: the dense path (bf16) with the twin check, the depthwise and chunked ones (f32)
                // with infinities only.
                const std::string& name = t.p->name;
                const bool twin = !emuCases() || (name == "dense5x5" && dt == "bf16");
                const bool infinities
                    = twin || ((name == "depthwise13" || name == "chunked3x3") && dt == "f32");
                if(!infinities)
                {
                    continue;
                }
                Cfg c = t.c;
                if(twin)
                {
                    std::vector<uint8_t> plain, fixed;
                    const auto kept = plainBits.find(plainKey(*t.p, d, dt, c));
                    if(kept != plainBits.end())
                    {
                        plain = kept->second;
                    }
                    else
                    {
                        failures += runCase(cx, *t.p, d, dt, c, 8, &plain);
                        ++runs;
                    }
                    c.nanfix = true;
                    failures += runCase(cx, *t.p, d, dt, c, 8, &fixed);
                    const bool same = !plain.empty() && plain == fixed;
                    std::printf("%-14s %s %-4s nanfix twin bits %s\n",
                                t.p->name.c_str(),
                                d.c_str(),
                                dt.c_str(),
                                same ? "PASS (identical)" : "FAIL (differ)");
                    failures += same ? 0 : 1;
                    ++runs;
                }
                c.inject = true;
                if(!emuCases())
                {
                    c.nanfix = false;
                    runCase(cx, *t.p, d, dt, c); // INFO: the plain engine's tile poisoning
                    ++runs;
                }
                c.nanfix = true;
                failures += runCase(cx, *t.p, d, dt, c);
                ++runs;
            }
        }
    }
    // Past 2^31 elements: x's second image starts 64 elements below 2^31, so x is read (fwd, wrw) and dx is written
    // (bwd) past 2^31; f16, about 4 GiB.
    Prob huge{
        .name = "past2^31", .n = 2, .g = 1, .cg = 4, .kg = 4, .h = 16, .w = 16, .r = 5, .s = 5};
    huge.padH = huge.padW = huge.postH = huge.postW = 2;
    huge.xsn = (int64_t{1} << 31) - 64;
    if(deviceHas((size_t{1} << 32) + (size_t{1} << 20)))
    {
        for(const auto& d : dirs)
        {
            run(huge, d, "f16", Cfg{16, 16, 8, 64, 64, 4});
        }
    }
    else
    {
        std::printf("past2^31: skipped (device memory)\n");
    }
    emu.report("conv_fft plain runs");
    std::printf("%d runs, %d failures\n", runs, failures);
    return failures == 0 ? 0 : 1;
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
