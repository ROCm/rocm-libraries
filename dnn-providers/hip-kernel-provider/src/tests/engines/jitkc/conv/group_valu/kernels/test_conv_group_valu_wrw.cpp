// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_group_valu_wrw: grouped convolution backward weights on vector ALU, against an f64 CPU reference, through the
// C API JIT.
//
// Every case runs in f32, f16 and bf16 with every catalog tile of its filter class whose channels it divides (dot2
// twins included for f16 NCHW; the ring-form tiles on channels-first 2-D cases at unit height stride), each twice:
// one split (dw written by the kernel) and several splits (the f32 partials, added here in split order, the
// fixed-order reduce's job in an engine). Cases: groups of 4, dense ragged widths in
// both layouts, width stride 2, pointwise 2-D and 1-D, 5x5, convolution mode, height stride / dilation / padding,
// 3-D at stride 1 and 2, a depth dilation, 3-D convolution mode, depthwise in every filter class of the set (3x3,
// 3x3 stride 2, 5x5, 5x5 stride 2, 7x7) in both layouts, a channels-last view, the inf-at-row-end parity cases, and
// one sampled case per dtype whose last images start past element 2^31. dw (or the partials) is poisoned first and
// must be written everywhere; a second launch must reproduce the bits.
//
// The planner here mirrors the engine's (lanes a row, the pass reach gate, load widths, the ragged variants, rows a
// split); a tile it declines for a case is skipped, and every case must run at least one tile. Under the emulator
// (emuCases()) each case runs one tile per class (emuSample).
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace jitkc_test;

namespace
{

using Dims3 = std::array<int64_t, 3>;
using Strides5 = std::array<int64_t, 5>;

enum class Layout
{
    NCHW,
    NHWC,
    VIEW
};

struct Case
{
    const char* name;
    int64_t n, c, k, g;
    Dims3 in, filter, pad, stride, dil;
    Layout layout;
    bool flip = false;
    bool infAtRowEnd = false;

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + 2 * pad[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
    bool channelsLast() const
    {
        return layout != Layout::NCHW;
    }
};

Strides5 stridesFor(int64_t n, int64_t c, const Dims3& sp, Layout layout, int64_t& span)
{
    Strides5 s{};
    if(layout == Layout::NCHW)
    {
        s = {c * sp[0] * sp[1] * sp[2], sp[0] * sp[1] * sp[2], sp[1] * sp[2], sp[2], 1};
        span = n * s[0];
        return s;
    }
    const int64_t row = layout == Layout::VIEW ? c + 3 : c;
    s = {0, 1, sp[1] * sp[2] * row, sp[2] * row, row};
    s[0] = sp[0] * s[2] + (layout == Layout::VIEW ? 5 : 0);
    span = n * s[0];
    return s;
}

int64_t offset(const Strides5& s, int64_t a, int64_t b, int64_t d, int64_t h, int64_t w)
{
    return a * s[0] + b * s[1] + d * s[2] + h * s[3] + w * s[4];
}

// ---- the catalog tiles (the hip kernel provider's shipped pass-form lists: valu, mma, depthwise) ----------------

struct FilterClass
{
    int fr, fs, sw, dw, pw;
};
struct Tile
{
    int cb, kb, p, nw;
};
struct ClassTiles
{
    FilterClass f;
    std::vector<Tile> tiles;
};

/// The ring-form tiles of a filter class (channels-first; valu, mma and depthwise).
std::vector<Tile> ringTiles(const FilterClass& f)
{
    if(f.fr == 3 && f.sw == 1)
    {
        return {{4, 4, 2, 2},
                {4, 4, 4, 2},
                {2, 4, 4, 2},
                {2, 4, 2, 2},
                {2, 4, 8, 2},
                {4, 2, 4, 2},
                {4, 2, 4, 4},
                {1, 1, 2, 2},
                {1, 1, 4, 2}};
    }
    if(f.fr == 5 && f.sw == 1)
    {
        return {{2, 2, 4, 2}, {1, 1, 2, 2}, {1, 1, 4, 2}};
    }
    if(f.fr == 7)
    {
        return {{1, 1, 4, 2}};
    }
    return {};
}

std::vector<ClassTiles> catalog()
{
    return {{{3, 3, 1, 1, 1},
             {{4, 4, 8, 2},
              {2, 8, 8, 2},
              {1, 4, 8, 2},
              {1, 4, 4, 2},
              {1, 4, 2, 2},
              {4, 4, 8, 4},
              {1, 8, 4, 2},
              {2, 8, 4, 2},
              {1, 4, 4, 4},
              {1, 8, 2, 4},
              {1, 8, 2, 2},
              {1, 1, 2, 2},
              {1, 1, 4, 2},
              {1, 1, 8, 2},
              {1, 1, 2, 4}}},
            {{3, 3, 2, 1, 1},
             {{4, 4, 4, 2},
              {2, 4, 4, 2},
              {1, 4, 4, 2},
              {1, 4, 2, 2},
              {1, 8, 2, 4},
              {1, 8, 2, 2},
              {1, 1, 2, 2},
              {1, 1, 4, 2},
              {1, 1, 2, 4}}},
            {{1, 1, 1, 1, 0}, {{4, 4, 8, 2}, {8, 8, 8, 2}, {8, 8, 4, 2}, {8, 16, 4, 2}}},
            {{5, 5, 1, 1, 2}, {{1, 4, 4, 2}, {2, 2, 8, 2}, {1, 1, 2, 2}, {1, 1, 4, 2}}},
            {{5, 5, 2, 1, 2}, {{1, 1, 2, 2}, {1, 1, 4, 2}}},
            {{7, 7, 1, 1, 3}, {{1, 1, 4, 2}, {1, 1, 8, 2}}}};
}

// ---- the planner (mirrors the engine's) -------------------------------------------------------------------------

struct Plan
{
    int vbx = 0;
    int vby = 0;
    bool ragged = false;
    bool colmask = false;
    int64_t rpw = 0; ///< rows a pass
    int64_t rows = 0;
};

int64_t divUp(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

int accessBytes(int64_t runBytes, const std::vector<int64_t>& strideBytes, int es)
{
    for(int vb = 16; vb > es; vb /= 2)
    {
        bool ok = runBytes % vb == 0;
        for(const int64_t s : strideBytes)
        {
            ok = ok && s % vb == 0;
        }
        if(ok)
        {
            return vb == 4 && es == 4 ? 0 : vb;
        }
    }
    return 0;
}

std::optional<Plan> planFor(const Case& cs,
                            const FilterClass& f,
                            const Tile& t,
                            bool dot2,
                            const Strides5& xs,
                            const Strides5& ys,
                            int es,
                            int wave,
                            int64_t itemsPerImage)
{
    const Dims3 o = cs.out();
    if(cs.filter[1] != f.fr || cs.filter[2] != f.fs || cs.stride[2] != f.sw || cs.dil[2] != f.dw
       || cs.pad[2] != f.pw)
    {
        return std::nullopt;
    }
    const int64_t cpg = cs.c / cs.g;
    const int64_t kpg = cs.k / cs.g;
    if(cpg % t.cb != 0 || kpg % t.kb != 0)
    {
        return std::nullopt;
    }
    const int64_t own = int64_t{t.p} * f.sw;
    const int64_t need = std::max(divUp(cs.in[2], own), divUp(o[2], t.p));
    int64_t lanes = 1;
    while(lanes < need)
    {
        lanes *= 2;
    }
    if(lanes > wave)
    {
        return std::nullopt;
    }
    Plan plan;
    plan.rpw = wave / lanes;
    const int64_t rowsAnImage = o[0] * o[1];
    plan.rows = cs.n * rowsAnImage;
    // The images one pass spans: a pass is rpw rows, or (ring form, itemsPerImage > 0) rpw items of an image's
    // itemsPerImage, so a ring pass can span several more images than a pass of rows.
    const int64_t images = std::min<int64_t>(
        cs.n, divUp(plan.rpw - 1, itemsPerImage > 0 ? itemsPerImage : rowsAnImage) + 1);
    const auto reach = [&](const Strides5& s, int64_t ch, const Dims3& ext, int64_t w) {
        return (images * s[0] + ch * s[1] + ext[0] * s[2] + ext[1] * s[3] + w * s[4]) * es;
    };
    if(reach(xs, t.cb, cs.in, lanes * own + own) >= (int64_t{1} << 31)
       || reach(ys, t.kb, o, lanes * t.p + t.p) >= (int64_t{1} << 31))
    {
        return std::nullopt;
    }
    const bool nchw = !cs.channelsLast();
    plan.ragged = nchw && (cs.in[2] % own != 0 || o[2] % t.p != 0);
    plan.colmask = o[2] % t.p != 0;
    if(nchw)
    {
        plan.vbx
            = plan.ragged
                  ? 0
                  : accessBytes(own * es, {xs[0] * es, xs[1] * es, xs[2] * es, xs[3] * es}, es);
        plan.vby = plan.ragged ? 0
                               : accessBytes(int64_t{t.p} * es,
                                             {ys[0] * es, ys[1] * es, ys[2] * es, ys[3] * es},
                                             es);
    }
    else
    {
        plan.vbx = accessBytes(
            int64_t{t.cb} * es, {xs[0] * es, xs[2] * es, xs[3] * es, xs[4] * es, cpg * es}, es);
        plan.vby = accessBytes(
            int64_t{t.kb} * es, {ys[0] * es, ys[2] * es, ys[3] * es, ys[4] * es, kpg * es}, es);
    }
    if(dot2 && (plan.ragged || plan.colmask || plan.vbx < 4 || plan.vby < 4))
    {
        return std::nullopt;
    }
    return plan;
}

// ---- the reference ----------------------------------------------------------------------------------------------

/// dw [K][C/G][T][R][S] in f64 (packed), from the device-rounded x and dy; convolution mode stores the gradient of the
/// reflected filter at the reflected position.
std::vector<double>
    reference(const Case& cs, const Buf& x, const Strides5& xs, const Buf& y, const Strides5& ys)
{
    const Dims3 out = cs.out();
    const int64_t cpg = cs.c / cs.g;
    const int64_t kpg = cs.k / cs.g;
    std::vector<double> dw(
        static_cast<size_t>(cs.k * cpg * cs.filter[0] * cs.filter[1] * cs.filter[2]));
    for(int64_t k = 0; k < cs.k; ++k)
    {
        for(int64_t c = 0; c < cpg; ++c)
        {
            const int64_t cin = (k / kpg) * cpg + c;
            for(int64_t t = 0; t < cs.filter[0]; ++t)
            {
                for(int64_t r = 0; r < cs.filter[1]; ++r)
                {
                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                    {
                        double acc = 0;
                        for(int64_t n = 0; n < cs.n; ++n)
                        {
                            for(int64_t oz = 0; oz < out[0]; ++oz)
                            {
                                const int64_t iz = oz * cs.stride[0] - cs.pad[0] + t * cs.dil[0];
                                if(iz < 0 || iz >= cs.in[0])
                                {
                                    continue;
                                }
                                for(int64_t op = 0; op < out[1]; ++op)
                                {
                                    const int64_t ih
                                        = op * cs.stride[1] - cs.pad[1] + r * cs.dil[1];
                                    if(ih < 0 || ih >= cs.in[1])
                                    {
                                        continue;
                                    }
                                    for(int64_t oq = 0; oq < out[2]; ++oq)
                                    {
                                        const int64_t iw
                                            = oq * cs.stride[2] - cs.pad[2] + s * cs.dil[2];
                                        if(iw < 0 || iw >= cs.in[2])
                                        {
                                            continue;
                                        }
                                        acc += static_cast<double>(x.get(static_cast<size_t>(
                                                   offset(xs, n, cin, iz, ih, iw))))
                                               * static_cast<double>(y.get(static_cast<size_t>(
                                                   offset(ys, n, k, oz, op, oq))));
                                    }
                                }
                            }
                        }
                        const int64_t ft = cs.flip ? cs.filter[0] - 1 - t : t;
                        const int64_t fr = cs.flip ? cs.filter[1] - 1 - r : r;
                        const int64_t fs = cs.flip ? cs.filter[2] - 1 - s : s;
                        dw[static_cast<size_t>(
                            (((k * cpg + c) * cs.filter[0] + ft) * cs.filter[1] + fr) * cs.filter[2]
                            + fs)]
                            = acc;
                    }
                }
            }
        }
    }
    return dw;
}

/// Max error, relative to max(1, |ref|); where the reference is not finite the result must not be finite either.
double maxError(const std::vector<double>& got, const std::vector<double>& ref, int64_t& nonFinite)
{
    double err = 0;
    nonFinite = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        if(!std::isfinite(ref[i]))
        {
            ++nonFinite;
            if(std::isfinite(got[i]))
            {
                err = INFINITY;
            }
            continue;
        }
        const double e = std::fabs(got[i] - ref[i]) / std::max(1.0, std::fabs(ref[i]));
        err = std::isnan(e) ? INFINITY : std::max(err, e);
    }
    return err;
}

// ---- compile and launch -----------------------------------------------------------------------------------------

struct Ints
{
    std::vector<std::pair<std::string, int64_t>> v;
};

/// The ring form's walk: rows an item, items an image, items a split (1 for the pass form).
struct RingWalk
{
    int64_t chunk = 1;
    int64_t itemsPerImage = 1;
    int64_t itemsPerSplit = 1;
};

Ints problemArgs(const RingWalk& ring,
                 const Case& cs,
                 const Strides5& xs,
                 const Strides5& ws,
                 const Strides5& ys,
                 int64_t rowsPerSplit)
{
    const Dims3 o = cs.out();
    return {{{"N", cs.n},
             {"C", cs.c},
             {"K", cs.k},
             {"G", cs.g},
             {"D", cs.in[0]},
             {"H", cs.in[1]},
             {"W", cs.in[2]},
             {"Z", o[0]},
             {"P", o[1]},
             {"Q", o[2]},
             {"T", cs.filter[0]},
             {"R", cs.filter[1]},
             {"S", cs.filter[2]},
             {"pad_d", cs.pad[0]},
             {"pad_h", cs.pad[1]},
             {"pad_w", cs.pad[2]},
             {"stride_d", cs.stride[0]},
             {"stride_h", cs.stride[1]},
             {"stride_w", cs.stride[2]},
             {"dil_d", cs.dil[0]},
             {"dil_h", cs.dil[1]},
             {"dil_w", cs.dil[2]},
             {"x_sn", xs[0]},
             {"x_sc", xs[1]},
             {"x_sd", xs[2]},
             {"x_sh", xs[3]},
             {"x_sw", xs[4]},
             {"w_sk", ws[0]},
             {"w_sc", ws[1]},
             {"w_sd", ws[2]},
             {"w_sh", ws[3]},
             {"w_sw", ws[4]},
             {"y_sn", ys[0]},
             {"y_sk", ys[1]},
             {"y_sz", ys[2]},
             {"y_sp", ys[3]},
             {"y_sq", ys[4]},
             {"flip", cs.flip ? 1 : 0},
             {"rows_per_split", rowsPerSplit},
             {"chunk", ring.chunk},
             {"items_per_image", ring.itemsPerImage},
             {"items_per_split", ring.itemsPerSplit}}};
}

class Compiler
{
public:
    Compiler(jitkcContext_t* ctx, jitkcKernel_t* kern, std::string target)
        : _ctx(ctx)
        , _kern(kern)
        , _target(std::move(target))
    {
    }
    ~Compiler()
    {
        for(auto& [key, art] : _cache)
        {
            if(art != nullptr)
            {
                jitkcArtifactDestroy(art);
            }
        }
    }
    Compiler(const Compiler&) = delete;
    Compiler& operator=(const Compiler&) = delete;

    jitkcArtifact_t* get(const std::string& knobsJson)
    {
        const auto found = _cache.find(knobsJson);
        if(found != _cache.end())
        {
            return found->second;
        }
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(_kern, &kn);
        jitkcDiag_t* d = nullptr;
        jitkcArtifact_t* art = nullptr;
        if(jitkcKnobsSetJson(kn, knobsJson.c_str(), &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "knobs %s: %s\n", knobsJson.c_str(), jitkcDiagMessage(d));
        }
        else
        {
            const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                             .emit = 0,
                                             .fusionJson = nullptr,
                                             .flags = 0};
            if(jitkcCompile(_ctx, _kern, kn, _target.c_str(), &opts, &art, &d)
               != JITKC_STATUS_SUCCESS)
            {
                std::fprintf(stderr, "compile %s: %s\n", knobsJson.c_str(), jitkcDiagMessage(d));
                art = nullptr;
            }
        }
        jitkcKnobsDestroy(kn);
        _cache[knobsJson] = art;
        return art;
    }

private:
    jitkcContext_t* _ctx;
    jitkcKernel_t* _kern;
    std::string _target;
    std::map<std::string, jitkcArtifact_t*> _cache;
};

bool launch(jitkcArtifact_t* art, const Ints& ints, void* x, void* w, void* y, void* part)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "x", x);
    jitkcArgsSetPtr(a, "w", w);
    jitkcArgsSetPtr(a, "y", y);
    jitkcArgsSetPtr(a, "part", part);
    for(const auto& [name, v] : ints.v)
    {
        jitkcArgsSetInt(a, name.c_str(), v);
    }
    jitkcDiag_t* d = nullptr;
    bool ok = jitkcArtifactCheckArgs(art, a, &d) == JITKC_STATUS_SUCCESS;
    if(!ok)
    {
        std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
    }
    else if(jitkcLaunch(art, a, nullptr, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
        ok = false;
    }
    jitkcArgsDestroy(a);
    return ok;
}

std::string knobsJson(const std::string& dt,
                      bool nhwc,
                      const FilterClass& f,
                      const Tile& t,
                      bool dot2,
                      const Plan& plan,
                      bool d3,
                      bool split,
                      bool ring)
{
    std::array<char, 512> b{};
    std::snprintf(
        b.data(),
        b.size(),
        R"({"dtype":"%s","layout":"%s","fr":%d,"fs":%d,"sw":%d,"dw":%d,"pw":%d,"cb":%d,"kb":%d,"p":%d,"nw":%d,)"
        R"("ring":%s,"dot2":%s,"d3":%s,"split":%s,"vbx":%d,"vby":%d,"ragged":%s,"colmask":%s})",
        dt.c_str(),
        nhwc ? "nhwc" : "nchw",
        f.fr,
        f.fs,
        f.sw,
        f.dw,
        f.pw,
        t.cb,
        t.kb,
        t.p,
        t.nw,
        ring ? "true" : "false",
        dot2 ? "true" : "false",
        d3 ? "true" : "false",
        split ? "true" : "false",
        plan.vbx,
        plan.vby,
        plan.ragged ? "true" : "false",
        plan.colmask ? "true" : "false");
    return b.data();
}

struct Env
{
    std::string target;
    int wave = 64;
};

/// x and dy on the device; `batchStride` > 0 puts each batch at that stride (the sampled past-2^31 case), uploading
/// only the images.
struct Tensors
{
    Strides5 xs{}, ys{}, xsHost{}, ysHost{};
    Buf x, y;
    void* xd = nullptr;
    void* yd = nullptr;
    bool sparse = false;
    int64_t xBatch = 0, yBatch = 0;

    static int64_t spanOf(const Case& cs, int64_t ch, const Dims3& sp)
    {
        int64_t span = 0;
        (void)stridesFor(cs.n, ch, sp, cs.layout, span);
        return span;
    }
    Tensors(const Case& cs, const std::string& dt, int64_t batchStride)
        : x(dt, static_cast<size_t>(spanOf(cs, cs.c, cs.in)))
        , y(dt, static_cast<size_t>(spanOf(cs, cs.k, cs.out())))
    {
        int64_t span = 0;
        xs = stridesFor(cs.n, cs.c, cs.in, cs.layout, span);
        ys = stridesFor(cs.n, cs.k, cs.out(), cs.layout, span);
        xsHost = xs;
        ysHost = ys;
        xBatch = xs[0];
        yBatch = ys[0];
        sparse = batchStride > 0;
        xd = x.dev;
        yd = y.dev;
        if(sparse)
        {
            xs[0] = batchStride;
            ys[0] = batchStride;
            const auto esz = static_cast<int64_t>(x.esz());
            HIP_OK(hipMalloc(&xd, static_cast<size_t>(((cs.n - 1) * xs[0] + xBatch) * esz)));
            HIP_OK(hipMalloc(&yd, static_cast<size_t>(((cs.n - 1) * ys[0] + yBatch) * esz)));
        }
    }
    ~Tensors()
    {
        if(sparse)
        {
            (void)hipFree(xd);
            (void)hipFree(yd);
        }
    }
    Tensors(const Tensors&) = delete;
    Tensors& operator=(const Tensors&) = delete;

    void upload(Buf& host, void* dev, int64_t batch, int64_t stride, int64_t n) const
    {
        if(!sparse)
        {
            host.up();
            return;
        }
        const auto esz = static_cast<int64_t>(host.esz());
        for(int64_t b = 0; b < n; ++b)
        {
            HIP_OK(hipMemcpy(static_cast<uint8_t*>(dev) + b * stride * esz,
                             host.host.data() + b * batch * esz,
                             static_cast<size_t>(batch * esz),
                             hipMemcpyHostToDevice));
        }
    }
};

/// The tile runs: all, or under the emulator one per class of (dtype, case, ring, dot2, load widths, ragged,
/// colmask, split); cb, kb, p and nw are tile sizes.
EmuSample& emuSample()
{
    static EmuSample s;
    return s;
}

/// Runs every catalog tile of the case's filter class it can, with one split and with several.
int runCase(Compiler& compiler,
            const Case& cs,
            const std::string& dt,
            const std::string& desc,
            const Env& env,
            int64_t batchStride = 0)
{
    Tensors tz(cs, dt, batchStride);
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&tz.x, &tz.y})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    if(cs.infAtRowEnd)
    {
        tz.x.set(static_cast<size_t>(offset(
                     tz.xsHost, cs.n - 1, cs.c - 1, cs.in[0] / 2, cs.in[1] / 2, cs.in[2] - 1)),
                 std::numeric_limits<float>::infinity());
    }
    tz.upload(tz.x, tz.xd, tz.xBatch, tz.xs[0], cs.n);
    tz.upload(tz.y, tz.yd, tz.yBatch, tz.ys[0], cs.n);
    const std::vector<double> ref = reference(cs, tz.x, tz.xsHost, tz.y, tz.ysHost);
    const int64_t elems = static_cast<int64_t>(ref.size());
    Buf dw(dt, static_cast<size_t>(elems));
    int64_t wspan = 0;
    const Strides5 ws = stridesFor(cs.k, cs.c / cs.g, cs.filter, Layout::NCHW, wspan);
    const int es = dt == "f32" ? 4 : 2;
    const bool d3 = cs.in[0] > 1 || cs.filter[0] > 1 || cs.out()[0] > 1;
    const Dims3 o = cs.out();
    const long reduction = static_cast<long>(cs.n * o[0] * o[1] * o[2]);

    int failures = 0;
    int ran = 0;
    for(const auto& ct : catalog())
    {
        for(const bool ring : {false, true})
        {
            // The ring form: channels-first, 2-D, unit height stride and dilation.
            if(ring && (cs.channelsLast() || cs.stride[1] != 1 || cs.dil[1] != 1 || d3))
            {
                continue;
            }
            for(const Tile& t : ring ? ringTiles(ct.f) : ct.tiles)
            {
                for(const bool dot2 : {false, true})
                {
                    if(dot2 && (dt != "f16" || cs.channelsLast() || ct.f.sw != 1 || t.p % 2 != 0))
                    {
                        continue;
                    }
                    // The units a split walks: rows (pass form) or items of `chunk` rows (ring form, chunk a
                    // multiple of the filter rows, about two items an image).
                    RingWalk walk;
                    if(ring)
                    {
                        walk.chunk = divUp(divUp(o[1], 2), ct.f.fr) * ct.f.fr;
                        walk.itemsPerImage = divUp(o[1], walk.chunk);
                    }
                    const auto plan = planFor(cs,
                                              ct.f,
                                              t,
                                              dot2,
                                              tz.xs,
                                              tz.ys,
                                              es,
                                              env.wave,
                                              ring ? walk.itemsPerImage : 0);
                    if(!plan.has_value())
                    {
                        continue;
                    }
                    const int64_t units = ring ? cs.n * walk.itemsPerImage : plan->rows;
                    // One split, then about three (whole passes a split).
                    const int64_t perPass = plan->rpw;
                    const int64_t threeway = divUp(divUp(units, 3), perPass) * perPass;
                    for(const int64_t perSplit : {units, threeway})
                    {
                        const int64_t splits = divUp(units, perSplit);
                        const bool split = splits > 1;
                        if(split == (perSplit == units))
                        {
                            continue;
                        }
                        if(!emuSample().keep(
                               dt + "/" + cs.name + (ring ? "/ring" : "") + (dot2 ? "/dot2" : "")
                               + "/" + std::to_string(plan->vbx) + "/" + std::to_string(plan->vby)
                               + (plan->ragged ? "/ragged" : "") + (plan->colmask ? "/colmask" : "")
                               + (split ? "/split" : "")))
                        {
                            continue;
                        }
                        const int64_t rowsPerSplit = ring ? 1 : perSplit;
                        walk.itemsPerSplit = ring ? perSplit : 1;
                        jitkcArtifact_t* art = compiler.get(knobsJson(
                            dt, cs.channelsLast(), ct.f, t, dot2, *plan, d3, split, ring));
                        ++ran;
                        std::array<char, 112> tag{};
                        std::snprintf(tag.data(),
                                      tag.size(),
                                      "c%dk%dp%dw%d%s%s vb%d/%d%s%s s%lld",
                                      t.cb,
                                      t.kb,
                                      t.p,
                                      t.nw,
                                      ring ? " ring" : "",
                                      dot2 ? " dot2" : "",
                                      plan->vbx,
                                      plan->vby,
                                      plan->ragged ? " ragged" : "",
                                      plan->colmask ? " colmask" : "",
                                      static_cast<long long>(splits));
                        if(art == nullptr)
                        {
                            std::printf("wrw %-4s %-30s %-40s FAIL (compile)\n",
                                        dt.c_str(),
                                        cs.name,
                                        tag.data());
                            ++failures;
                            continue;
                        }
                        void* part = nullptr;
                        const size_t partBytes = static_cast<size_t>(splits * elems) * 4;
                        HIP_OK(hipMalloc(&part, partBytes));
                        const Ints ints = problemArgs(walk, cs, tz.xs, ws, tz.ys, rowsPerSplit);
                        std::vector<double> got(static_cast<size_t>(elems));
                        std::vector<uint8_t> first;
                        std::vector<uint8_t> bytes;
                        bool ok = true;
                        for(int rep = 0; rep < 2 && ok; ++rep)
                        {
                            // Poison: NaN in the partials, 0x7f in dw: everything must be written.
                            HIP_OK(hipMemset(part, 0xff, partBytes));
                            HIP_OK(hipMemset(dw.dev, 0x7f, dw.host.size()));
                            ok = launch(art, ints, tz.xd, dw.dev, tz.yd, part);
                            HIP_OK(hipDeviceSynchronize());
                            if(split)
                            {
                                bytes.resize(partBytes);
                                HIP_OK(hipMemcpy(
                                    bytes.data(), part, partBytes, hipMemcpyDeviceToHost));
                            }
                            else
                            {
                                dw.down();
                                bytes = dw.host;
                            }
                            if(rep == 0)
                            {
                                first = bytes;
                            }
                        }
                        (void)hipFree(part);
                        if(!ok)
                        {
                            std::printf("wrw %-4s %-30s %-40s FAIL (check / launch)\n",
                                        dt.c_str(),
                                        cs.name,
                                        tag.data());
                            ++failures;
                            continue;
                        }
                        if(split)
                        {
                            // The fixed-order reduce: the splits added in order, in f32.
                            std::vector<float> p(static_cast<size_t>(splits * elems));
                            std::memcpy(p.data(), bytes.data(), partBytes);
                            for(int64_t i = 0; i < elems; ++i)
                            {
                                float sum = 0.0f;
                                for(int64_t s = 0; s < splits; ++s)
                                {
                                    sum += p[static_cast<size_t>(s * elems + i)];
                                }
                                got[static_cast<size_t>(i)] = sum;
                            }
                        }
                        else
                        {
                            for(int64_t i = 0; i < elems; ++i)
                            {
                                got[static_cast<size_t>(i)] = dw.get(static_cast<size_t>(i));
                            }
                        }
                        const bool repeatable = first == bytes;
                        int64_t nonFinite = 0;
                        const double err = maxError(got, ref, nonFinite);
                        const bool pass
                            = policy::ErrorBudget(
                                  policy::tolerance(desc, "dot", split ? "f32" : dt, reduction))
                                  .ok(err)
                              && repeatable && (!cs.infAtRowEnd || nonFinite > 0);
                        std::printf("wrw %-4s %-30s %-40s max err %.2e%s %s\n",
                                    dt.c_str(),
                                    cs.name,
                                    tag.data(),
                                    err,
                                    repeatable ? "" : " NOT REPEATABLE",
                                    pass ? "PASS" : "FAIL");
                        failures += pass ? 0 : 1;
                    }
                }
            }
        }
    }
    if(ran == 0)
    {
        std::printf("wrw %-4s %-30s FAIL (no tile serves the case)\n", dt.c_str(), cs.name);
        ++failures;
    }
    return failures;
}

Case conv(const char* name,
          int64_t n,
          int64_t c,
          int64_t k,
          int64_t g,
          Dims3 in,
          Dims3 filter,
          Dims3 pad,
          Dims3 stride,
          Layout layout)
{
    return Case{.name = name,
                .n = n,
                .c = c,
                .k = k,
                .g = g,
                .in = in,
                .filter = filter,
                .pad = pad,
                .stride = stride,
                .dil = {1, 1, 1},
                .layout = layout};
}

std::vector<Case> cases()
{
    const auto NCHW = Layout::NCHW;
    const auto NHWC = Layout::NHWC;
    std::vector<Case> c{
        conv("grouped 4 nchw", 3, 16, 16, 4, {1, 14, 14}, {1, 3, 3}, {0, 1, 1}, {1, 1, 1}, NCHW),
        conv("grouped 4 nhwc", 3, 16, 16, 4, {1, 14, 14}, {1, 3, 3}, {0, 1, 1}, {1, 1, 1}, NHWC),
        conv("dense ragged nchw", 2, 8, 8, 1, {1, 13, 11}, {1, 3, 3}, {0, 1, 1}, {1, 1, 1}, NCHW),
        conv("dense ragged nhwc", 2, 8, 8, 1, {1, 13, 11}, {1, 3, 3}, {0, 1, 1}, {1, 1, 1}, NHWC),
        conv("stride 2 nchw", 2, 8, 8, 2, {1, 15, 17}, {1, 3, 3}, {0, 1, 1}, {1, 2, 2}, NCHW),
        conv("stride 2 nhwc", 2, 8, 8, 2, {1, 15, 16}, {1, 3, 3}, {0, 1, 1}, {1, 2, 2}, NHWC),
        conv("pointwise nchw", 3, 16, 16, 1, {1, 9, 10}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}, NCHW),
        conv("pointwise nhwc", 3, 16, 16, 1, {1, 9, 10}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}, NHWC),
        conv("1-D pointwise", 5, 16, 16, 1, {1, 1, 37}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}, NCHW),
        conv("5x5 nchw", 2, 8, 8, 1, {1, 12, 16}, {1, 5, 5}, {0, 2, 2}, {1, 1, 1}, NCHW),
        conv("3-D nchw", 2, 8, 8, 2, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, NCHW),
        conv("3-D nhwc", 2, 8, 8, 2, {5, 6, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, NHWC),
        conv("3-D stride 2", 3, 8, 16, 2, {7, 8, 9}, {3, 3, 3}, {1, 1, 1}, {2, 2, 2}, NCHW),
        conv("many rows (splits)", 33, 8, 8, 2, {1, 20, 16}, {1, 3, 3}, {0, 1, 1}, {1, 1, 1}, NCHW),
        conv("view, narrow rows",
             3,
             8,
             8,
             2,
             {1, 6, 5},
             {1, 3, 3},
             {0, 1, 1},
             {1, 1, 1},
             Layout::VIEW),
    };
    auto convolution = conv(
        "convolution mode", 2, 16, 16, 4, {1, 10, 12}, {1, 3, 3}, {0, 1, 1}, {1, 1, 1}, NCHW);
    convolution.flip = true;
    c.push_back(convolution);
    auto height = conv(
        "height stride, dilation", 2, 8, 8, 2, {1, 17, 16}, {1, 3, 3}, {0, 2, 1}, {1, 2, 1}, NCHW);
    height.dil = {1, 2, 1};
    c.push_back(height);
    auto depthDil
        = conv("3-D depth dilation", 2, 8, 8, 2, {9, 6, 8}, {3, 3, 3}, {2, 1, 1}, {1, 1, 1}, NCHW);
    depthDil.dil = {2, 1, 1};
    c.push_back(depthDil);
    auto conv3d = conv(
        "3-D convolution mode", 2, 8, 8, 2, {4, 6, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, NCHW);
    conv3d.flip = true;
    c.push_back(conv3d);
    for(const Layout l : {NCHW, NHWC})
    {
        const bool nhwc = l == NHWC;
        c.push_back(conv(nhwc ? "depthwise 3x3 nhwc" : "depthwise 3x3 nchw",
                         2,
                         16,
                         16,
                         16,
                         {1, 13, 11},
                         {1, 3, 3},
                         {0, 1, 1},
                         {1, 1, 1},
                         l));
        c.push_back(conv(nhwc ? "depthwise 3x3 s2 nhwc" : "depthwise 3x3 s2 nchw",
                         2,
                         16,
                         16,
                         16,
                         {1, 13, 12},
                         {1, 3, 3},
                         {0, 1, 1},
                         {1, 2, 2},
                         l));
        c.push_back(conv(nhwc ? "depthwise 5x5 nhwc" : "depthwise 5x5 nchw",
                         2,
                         16,
                         16,
                         16,
                         {1, 12, 14},
                         {1, 5, 5},
                         {0, 2, 2},
                         {1, 1, 1},
                         l));
        c.push_back(conv(nhwc ? "depthwise 5x5 s2 nhwc" : "depthwise 5x5 s2 nchw",
                         2,
                         16,
                         16,
                         16,
                         {1, 13, 14},
                         {1, 5, 5},
                         {0, 2, 2},
                         {1, 2, 2},
                         l));
        c.push_back(conv(nhwc ? "depthwise 7x7 nhwc" : "depthwise 7x7 nchw",
                         2,
                         16,
                         16,
                         16,
                         {1, 14, 13},
                         {1, 7, 7},
                         {0, 3, 3},
                         {1, 1, 1},
                         l));
        c.push_back(conv(nhwc ? "depthwise 3-D nhwc" : "depthwise 3-D nchw",
                         2,
                         16,
                         16,
                         16,
                         {4, 7, 9},
                         {3, 3, 3},
                         {1, 1, 1},
                         {1, 1, 1},
                         l));
        auto inf = conv(nhwc ? "inf at row end nhwc" : "inf at row end nchw",
                        2,
                        8,
                        8,
                        2,
                        {1, 7, 13},
                        {1, 3, 3},
                        {0, 1, 1},
                        {1, 1, 1},
                        l);
        inf.infAtRowEnd = true;
        c.push_back(inf);
    }
    return c;
}

/// The last images of x and dy start past element 2^31. The batch stride keeps one pass within 2^31 bytes (the
/// engine's gate) for the ring form too, whose wave64 pass spans five images here (eight items of two an image);
/// only the images are uploaded. The emulator runs 4-row images (the same two ring items an image, the same row
/// widths, so the same tile classes) at the largest 4096-element multiple batch stride a pass's images still fit
/// within 2^31 bytes at its wave size (wave32: 3 images, a quarter of 2^31 bytes): 18 (f32) / 10 (f16, bf16)
/// images instead of 34 / 18.
int runLargeOffsets(Compiler& compiler,
                    const std::string& dt,
                    const std::string& desc,
                    const Env& env)
{
    const int64_t es = dt == "f32" ? 4 : 2;
    int64_t stride = (int64_t{1} << 28) / es - 4096;
    int64_t rows = 8;
    if(emuCases())
    {
        // The most images a pass spans: rpw = wave / 8 rows or ring items (8 lanes at least: 60 columns, 8 a
        // lane), two items an image.
        const int64_t perPass = divUp(env.wave / 8 - 1, 2) + 1;
        stride = ((int64_t{1} << 31) / es / (perPass + 1) / 4096 - 1) * 4096;
        rows = 4;
    }
    const int64_t n = (int64_t{1} << 31) / stride + 2;
    const Case cs = conv("images past element 2^31",
                         n,
                         8,
                         8,
                         2,
                         {1, rows, 60},
                         {1, 3, 3},
                         {0, 1, 1},
                         {1, 1, 1},
                         Layout::NCHW);
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>(2 * n * stride * es) + (size_t{1} << 30);
    if(freeBytes < need)
    {
        std::printf("wrw %-4s %-30s skipped (needs %zu MiB of device memory)\n",
                    dt.c_str(),
                    cs.name,
                    need >> 20);
        return 0;
    }
    return runCase(compiler, cs, dt, desc, env, stride);
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    Env env;
    env.target = argc > 2 ? argv[2] : "gfx1151";
    int device = 0;
    HIP_OK(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, device));
    env.wave = prop.warpSize;
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int failures = 0;
    const std::string desc
        = root + "/group_valu/kernels/conv_group_valu_wrw/conv_group_valu_wrw.jitkcd.json";
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        jitkcContextDestroy(ctx);
        return 1;
    }
    {
        Compiler compiler(ctx, kern, env.target);
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            for(const Case& cs : cases())
            {
                failures += runCase(compiler, cs, dt, desc, env);
            }
            failures += runLargeOffsets(compiler, dt, desc, env);
        }
    }
    jitkcKernelDestroy(kern);
    jitkcContextDestroy(ctx);
    emuSample().report("conv_group_valu_wrw tile runs");
    std::printf("%s\n", failures != 0 ? "FAILED" : "ALL PASS");
    return failures != 0 ? 1 : 0;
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
    }
    catch(...)
    {
        std::fprintf(stderr, "error: unknown exception\n");
    }
    return 1;
}
