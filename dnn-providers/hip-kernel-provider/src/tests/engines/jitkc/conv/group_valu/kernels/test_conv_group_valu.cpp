// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_group_valu_{fwd,bwd}: grouped convolution forward and backward data on vector ALU (two stages: prepare the
// fp32 filter into a workspace, then the main kernel), against an f64 CPU reference, through the C API JIT.
//
// Every case runs in f32, f16 and bf16 with every catalog tile of its filter class whose channels it divides (the
// valu and the mma tiles: the arch split is the engine's, so the kernel is checked with all of them). Cases: groups
// of 4 and 8, odd batch, NCHW and NHWC, a channels-last view (padded channel rows and batch stride), ragged widths,
// width stride 2, 3-D 3x3x3 at stride 1 and 2, convolution mode, height stride / dilation / padding, backward data
// at a height dilation, the inf-at-row-end parity cases (an inf at a row's last column reaches exactly the outputs the
// reference reaches it with), narrow rows several to a wave, and one sampled case per direction and dtype whose last
// images start past element 2^31 (64-bit image bases, 32-bit offsets within a pass). The written tensor is
// poisoned first and must be written everywhere; a second launch must reproduce the bits.
//
// The planner here mirrors the engine's (lanes a row, the pass reach gate, load and store widths, the ragged and
// upsampling variants, rows a workgroup); a tile it declines for a case is skipped, and every case must run at least
// one tile. Under the emulator (emuCases()) each case runs one tile per class (emuSample).
//
// Fused forward cases (channels-first ragged, channels-last view) compile the main stage with a fused epilogue at its
// hook y (i32 coordinates): a per-channel bias, a per-element residual at (n, k, p, q) through i32 stride params, a
// clipped leaky relu and + 1; one tile of each load / store class runs, against the reference through the same chain.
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

using Dims3 = std::array<int64_t, 3>; // d, h, w (2-D leads with extent 1)
using Strides5 = std::array<int64_t, 5>; // n, c, d, h, w (w: k, c, t, r, s)

enum class Layout
{
    NCHW,
    NHWC,
    VIEW // channels-last with padded channel rows and batch stride (a slice of a larger tensor)
};

struct Case
{
    const char* name;
    int64_t n, c, k, g;
    Dims3 in, filter, pad, stride, dil;
    Layout layout;
    bool flip = false;
    bool infAtRowEnd = false;
    bool fused = false; // forward only: fusedRequest at the main stage's hook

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

enum class Direction
{
    FWD,
    BWD
};

const char* directionName(Direction d)
{
    return d == Direction::FWD ? "fwd" : "bwd";
}

// ---- the catalog tiles (the hip kernel provider's shipped lists: valu and mma) --------------------------------

struct FilterClass
{
    int fd, fr, fs, sw, dw, pw;
};
struct Tile
{
    int kb, cb, p, nw;
};
struct ClassTiles
{
    FilterClass f;
    std::vector<Tile> tiles;
};

std::vector<ClassTiles> catalog(Direction dir)
{
    const FilterClass f3{1, 3, 3, 1, 1, 1};
    const FilterClass f3s2{1, 3, 3, 2, 1, 1};
    const FilterClass f333{3, 3, 3, 1, 1, 1};
    const FilterClass f333s2{3, 3, 3, 2, 1, 1};
    const std::vector<Tile> f3Tiles{{8, 1, 8, 4},
                                    {4, 1, 8, 2},
                                    {4, 1, 2, 2},
                                    {2, 4, 2, 2},
                                    {4, 1, 8, 4},
                                    {16, 1, 4, 2},
                                    {8, 1, 4, 4},
                                    {16, 1, 2, 4},
                                    {4, 4, 4, 2},
                                    {2, 1, 8, 2},
                                    {1, 1, 4, 2},
                                    {4, 2, 8, 2},
                                    {8, 2, 4, 2}};
    const std::vector<Tile> f333Tiles{{8, 1, 2, 4},
                                      {4, 1, 4, 4},
                                      {4, 1, 2, 2},
                                      {2, 1, 2, 4},
                                      {8, 1, 4, 2},
                                      {4, 2, 2, 2},
                                      {8, 1, 2, 2},
                                      {1, 1, 4, 2},
                                      {4, 2, 4, 2}};
    if(dir == Direction::FWD)
    {
        return {
            {f3, f3Tiles},
            {f3s2,
             {{8, 1, 8, 4},
              {16, 1, 2, 4},
              {4, 1, 4, 4},
              {4, 1, 2, 4},
              {2, 1, 2, 4},
              {1, 1, 4, 2},
              {4, 2, 4, 2}}},
            {f333, f333Tiles},
            {f333s2,
             {{4, 1, 2, 2}, {8, 1, 2, 4}, {4, 1, 2, 4}, {2, 1, 2, 2}, {1, 1, 4, 2}, {4, 2, 4, 2}}}};
    }
    return {{f3, f3Tiles},
            {f3s2,
             {{4, 4, 8, 4}, {8, 2, 2, 4}, {16, 1, 2, 4}, {8, 4, 2, 4}, {1, 1, 4, 2}, {4, 2, 4, 2}}},
            {f333, f333Tiles},
            {f333s2, {{8, 4, 4, 4}, {4, 4, 4, 4}, {4, 4, 2, 4}, {1, 1, 4, 2}, {4, 2, 4, 2}}}};
}

// ---- the planner (mirrors the engine's) ---------------------------------------------------------------------------

struct Plan
{
    int vbx = 0;
    int vby = 0;
    bool ragged = false;
    bool colmask = false;
    int64_t rowsPerBlock = 0;
};

int64_t divUp(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// The widest access (16, 8 or 4 bytes) every run and stride allows; 0: one element.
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

std::optional<Plan> planFor(Direction dir,
                            const Case& cs,
                            const FilterClass& f,
                            const Tile& t,
                            const Strides5& xs,
                            const Strides5& ys,
                            int es,
                            int wave,
                            int computeUnits)
{
    const bool bwd = dir == Direction::BWD;
    const Dims3 o = cs.out();
    if(cs.filter[0] != f.fd || cs.filter[1] != f.fr || cs.filter[2] != f.fs || cs.stride[2] != f.sw
       || cs.dil[2] != f.dw || cs.pad[2] != f.pw)
    {
        return std::nullopt;
    }
    const int64_t ci = bwd ? cs.k / cs.g : cs.c / cs.g;
    const int64_t ko = bwd ? cs.c / cs.g : cs.k / cs.g;
    if(ko % t.kb != 0 || ci % t.cb != 0 || t.kb * t.p > 64 || (bwd && t.p % f.sw != 0))
    {
        return std::nullopt;
    }
    const Dims3 kin = bwd ? o : cs.in;
    const Dims3 kout = bwd ? cs.in : o;
    if(bwd && ((f.fd - 1) * cs.dil[0] < cs.pad[0] || (f.fr - 1) * cs.dil[1] < cs.pad[1]))
    {
        return std::nullopt;
    }
    const int64_t own = bwd ? t.p / f.sw : t.p * f.sw;
    const int64_t need = std::max(divUp(kin[2], own), divUp(kout[2], t.p));
    int64_t lanes = 1;
    while(lanes < need)
    {
        lanes *= 2;
    }
    if(lanes > wave)
    {
        return std::nullopt;
    }
    const int64_t rpw = wave / lanes;
    const int64_t rowsAnImage = kout[0] * kout[1];
    const int64_t rows = cs.n * rowsAnImage;
    const Strides5& is = bwd ? ys : xs;
    const Strides5& os = bwd ? xs : ys;
    const int64_t images = std::min<int64_t>(cs.n, divUp(rpw - 1, rowsAnImage) + 1);
    const auto reach = [&](const Strides5& s, int64_t ch, const Dims3& ext, int64_t w) {
        return (images * s[0] + ch * s[1] + ext[0] * s[2] + ext[1] * s[3] + w * s[4]) * es;
    };
    if(reach(is, ci, kin, lanes * own + own) >= (int64_t{1} << 31)
       || reach(os, ko, kout, lanes * t.p + t.p) >= (int64_t{1} << 31)
       || rows > std::numeric_limits<int32_t>::max())
    {
        return std::nullopt;
    }
    Plan plan;
    const bool nchw = !cs.channelsLast();
    plan.ragged = nchw && (kin[2] % own != 0 || kout[2] % t.p != 0);
    plan.colmask = nchw && kout[2] % t.p != 0;
    if(nchw)
    {
        plan.vbx
            = plan.ragged
                  ? 0
                  : accessBytes(own * es, {is[0] * es, is[1] * es, is[2] * es, is[3] * es}, es);
        plan.vby
            = plan.colmask
                  ? 0
                  : accessBytes(t.p * es, {os[0] * es, os[1] * es, os[2] * es, os[3] * es}, es);
    }
    else
    {
        plan.vbx = accessBytes(
            int64_t{t.cb} * es, {is[0] * es, is[2] * es, is[3] * es, is[4] * es, ci * es}, es);
        plan.vby = accessBytes(
            int64_t{t.kb} * es, {os[0] * es, os[2] * es, os[3] * es, os[4] * es, ko * es}, es);
    }
    const int64_t blocksY = cs.g * (ko / t.kb);
    const int64_t units = computeUnits > 0 ? computeUnits : 64;
    const int64_t perBlock = t.nw * rpw;
    const int64_t rowBlocks = std::clamp<int64_t>(
        divUp(4 * units, blocksY), 1, std::max<int64_t>(1, divUp(rows, perBlock)));
    plan.rowsPerBlock = divUp(divUp(rows, rowBlocks), rpw) * rpw;
    return plan;
}

// ---- the reference ------------------------------------------------------------------------------------------------

/// y (forward) or dx (backward data) in f64, logical order [N, K or C, d, h, w], from the device-rounded inputs: every
/// (output position, input channel, tap) term scattered into the element it belongs to. A non-finite input makes
/// exactly the elements it reaches non-finite.
std::vector<double> reference(Direction dir,
                              const Case& cs,
                              const Buf& x,
                              const Strides5& xs,
                              const Buf& w,
                              const Strides5& ws,
                              const Buf& y,
                              const Strides5& ys)
{
    const Dims3 out = cs.out();
    const int64_t cpg = cs.c / cs.g;
    const int64_t kpg = cs.k / cs.g;
    const bool fwd = dir == Direction::FWD;
    const Dims3 written = fwd ? out : cs.in;
    const int64_t lead1 = fwd ? cs.k : cs.c;
    std::vector<double> result(
        static_cast<size_t>(cs.n * lead1 * written[0] * written[1] * written[2]));
    const auto at = [&](int64_t a, int64_t b, int64_t d, int64_t h, int64_t ww) -> double& {
        return result[static_cast<size_t>(
            (((a * lead1 + b) * written[0] + d) * written[1] + h) * written[2] + ww)];
    };
    const auto get = [](const Buf& t,
                        const Strides5& st,
                        int64_t a,
                        int64_t b,
                        int64_t d,
                        int64_t h,
                        int64_t ww) {
        return static_cast<double>(t.get(static_cast<size_t>(offset(st, a, b, d, h, ww))));
    };
    for(int64_t n = 0; n < cs.n; ++n)
    {
        for(int64_t k = 0; k < cs.k; ++k)
        {
            for(int64_t oz = 0; oz < out[0]; ++oz)
            {
                for(int64_t op = 0; op < out[1]; ++op)
                {
                    for(int64_t oq = 0; oq < out[2]; ++oq)
                    {
                        for(int64_t c = 0; c < cpg; ++c)
                        {
                            const int64_t cin = (k / kpg) * cpg + c;
                            for(int64_t t = 0; t < cs.filter[0]; ++t)
                            {
                                const int64_t iz = oz * cs.stride[0] - cs.pad[0] + t * cs.dil[0];
                                for(int64_t r = 0; r < cs.filter[1]; ++r)
                                {
                                    const int64_t ih
                                        = op * cs.stride[1] - cs.pad[1] + r * cs.dil[1];
                                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                                    {
                                        const int64_t iw
                                            = oq * cs.stride[2] - cs.pad[2] + s * cs.dil[2];
                                        if(iz < 0 || iz >= cs.in[0] || ih < 0 || ih >= cs.in[1]
                                           || iw < 0 || iw >= cs.in[2])
                                        {
                                            continue;
                                        }
                                        const int64_t ft = cs.flip ? cs.filter[0] - 1 - t : t;
                                        const int64_t fr = cs.flip ? cs.filter[1] - 1 - r : r;
                                        const int64_t fs = cs.flip ? cs.filter[2] - 1 - s : s;
                                        const double wv = get(w, ws, k, c, ft, fr, fs);
                                        if(fwd)
                                        {
                                            at(n, k, oz, op, oq)
                                                += get(x, xs, n, cin, iz, ih, iw) * wv;
                                        }
                                        else
                                        {
                                            at(n, cin, iz, ih, iw)
                                                += get(y, ys, n, k, oz, op, oq) * wv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return result;
}

/// Max error over the written tensor's logical elements, relative to max(1, |ref|); where the reference is not
/// finite the result must not be finite either (the inf-at-row-end parity), else the error is infinite.
double maxError(Direction dir,
                const Case& cs,
                const Buf& got,
                const Strides5& st,
                const std::vector<double>& ref,
                int64_t& nonFinite)
{
    const Dims3 sp = dir == Direction::FWD ? cs.out() : cs.in;
    const int64_t a1 = dir == Direction::FWD ? cs.k : cs.c;
    double err = 0;
    size_t i = 0;
    nonFinite = 0;
    for(int64_t a = 0; a < cs.n; ++a)
    {
        for(int64_t b = 0; b < a1; ++b)
        {
            for(int64_t d = 0; d < sp[0]; ++d)
            {
                for(int64_t h = 0; h < sp[1]; ++h)
                {
                    for(int64_t ww = 0; ww < sp[2]; ++ww)
                    {
                        const double v = got.get(static_cast<size_t>(offset(st, a, b, d, h, ww)));
                        const double want = ref[i++];
                        if(!std::isfinite(want))
                        {
                            ++nonFinite;
                            if(std::isfinite(v))
                            {
                                err = INFINITY;
                            }
                            continue;
                        }
                        const double e = std::fabs(v - want) / std::max(1.0, std::fabs(want));
                        err = std::isnan(e) ? INFINITY : std::max(err, e);
                    }
                }
            }
        }
    }
    return err;
}

// ---- compile and launch -------------------------------------------------------------------------------------------

struct Ints
{
    std::vector<std::pair<std::string, int64_t>> v;
};

Ints problemArgs(const Case& cs,
                 const Strides5& xs,
                 const Strides5& ws,
                 const Strides5& ys,
                 int64_t rowsPerBlock)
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
             {"rows_per_block", rowsPerBlock}}};
}

/// Compiled artifacts, one per knob vector, kept for the whole run (the prepare stage repeats across tiles).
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

    /// @p fusion: a jitkc.fusion/v0 request, or empty.
    jitkcArtifact_t* get(const std::string& knobsJson, const std::string& fusion = {})
    {
        const std::string key = knobsJson + fusion;
        const auto found = _cache.find(key);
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
                                             .fusionJson
                                             = fusion.empty() ? nullptr : fusion.c_str(),
                                             .flags = 0};
            if(jitkcCompile(_ctx, _kern, kn, _target.c_str(), &opts, &art, &d)
               != JITKC_STATUS_SUCCESS)
            {
                std::fprintf(stderr, "compile %s: %s\n", knobsJson.c_str(), jitkcDiagMessage(d));
                art = nullptr;
            }
        }
        jitkcKnobsDestroy(kn);
        _cache[key] = art;
        return art;
    }

private:
    jitkcContext_t* _ctx;
    jitkcKernel_t* _kern;
    std::string _target;
    std::map<std::string, jitkcArtifact_t*> _cache;
};

/// The fused operands of a fused forward case: a per-channel bias, a residual at the strides rs (n, k, p, q).
struct FusedArgs
{
    void* bias = nullptr;
    void* res = nullptr;
    std::array<int64_t, 4> rs{};
};

/// Checks the facts and applicability, then launches on the null stream.
bool launch(jitkcArtifact_t* art,
            const Ints& ints,
            void* x,
            void* w,
            void* y,
            void* wt,
            const FusedArgs* fused = nullptr)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "x", x);
    jitkcArgsSetPtr(a, "w", w);
    jitkcArgsSetPtr(a, "y", y);
    jitkcArgsSetPtr(a, "wt", wt);
    jitkcArgsSetPtr(a, "wt_out", wt);
    for(const auto& [name, v] : ints.v)
    {
        jitkcArgsSetInt(a, name.c_str(), v);
    }
    if(fused != nullptr)
    {
        jitkcArgsSetPtr(a, "bias", fused->bias);
        jitkcArgsSetPtr(a, "res", fused->res);
        const std::array<const char*, 4> names{"rs_n", "rs_k", "rs_p", "rs_q"};
        for(size_t i = 0; i < names.size(); ++i)
        {
            jitkcArgsSetInt(a, names[i], fused->rs[i]);
        }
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
                      const Plan& plan,
                      bool prepare)
{
    std::array<char, 512> b{};
    if(prepare)
    {
        // Only the dtype, the filter class and kb shape the prepared filter: one compile serves every tile.
        std::snprintf(b.data(),
                      b.size(),
                      R"({"dtype":"%s","stage":"prepare","fd":%d,"fr":%d,"fs":%d,"sw":%d,"kb":%d})",
                      dt.c_str(),
                      f.fd,
                      f.fr,
                      f.fs,
                      f.sw,
                      t.kb);
        return b.data();
    }
    std::snprintf(b.data(),
                  b.size(),
                  R"({"dtype":"%s","layout":"%s","fd":%d,"fr":%d,"fs":%d,"sw":%d,"dw":%d,"pw":%d,)"
                  R"("kb":%d,"cb":%d,"p":%d,"nw":%d,"vbx":%d,"vby":%d,"ragged":%s,"colmask":%s})",
                  dt.c_str(),
                  nhwc ? "nhwc" : "nchw",
                  f.fd,
                  f.fr,
                  f.fs,
                  f.sw,
                  f.dw,
                  f.pw,
                  t.kb,
                  t.cb,
                  t.p,
                  t.nw,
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
    int computeUnits = 0;
};

/// The tensors of one case on the device (x, w, y); `dense` false puts each batch of x and y at a batch stride of
/// `batchStride` elements instead (the sampled past-2^31 case), uploading only the images.
struct Tensors
{
    Strides5 xs{}, ws{}, ys{};
    Buf x, w, y; // host copies, compact
    Strides5 xsHost{}, ysHost{};
    void* xd = nullptr;
    void* yd = nullptr;
    int64_t xElems = 0, yElems = 0;
    bool sparse = false;
    int64_t xBatch = 0, yBatch = 0;

    static int64_t spanOf(const Case& cs, int64_t ch, const Dims3& sp)
    {
        int64_t span = 0;
        (void)stridesFor(cs.n, ch, sp, cs.layout, span);
        return span;
    }
    Tensors(const Case& cs, const std::string& dt, int64_t xBatchStride, int64_t yBatchStride)
        : x(dt, static_cast<size_t>(spanOf(cs, cs.c, cs.in)))
        , w(dt,
            static_cast<size_t>(cs.k * (cs.c / cs.g) * cs.filter[0] * cs.filter[1] * cs.filter[2]))
        , y(dt, static_cast<size_t>(spanOf(cs, cs.k, cs.out())))
    {
        int64_t span = 0;
        xs = stridesFor(cs.n, cs.c, cs.in, cs.layout, span);
        ws = stridesFor(cs.k, cs.c / cs.g, cs.filter, Layout::NCHW, span);
        ys = stridesFor(cs.n, cs.k, cs.out(), cs.layout, span);
        xsHost = xs;
        ysHost = ys;
        xBatch = xs[0];
        yBatch = ys[0];
        sparse = xBatchStride > 0;
        if(sparse)
        {
            xs[0] = xBatchStride;
            ys[0] = yBatchStride;
        }
        const auto esz = static_cast<int64_t>(x.esz());
        xElems = (cs.n - 1) * xs[0] + xBatch;
        yElems = (cs.n - 1) * ys[0] + yBatch;
        if(sparse)
        {
            HIP_OK(hipMalloc(&xd, static_cast<size_t>(xElems * esz)));
            HIP_OK(hipMalloc(&yd, static_cast<size_t>(yElems * esz)));
        }
        else
        {
            xd = x.dev;
            yd = y.dev;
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

    void move(Buf& host, void* dev, int64_t batch, int64_t stride, int64_t n, bool up) const
    {
        const auto esz = static_cast<int64_t>(host.esz());
        if(!sparse)
        {
            if(up)
            {
                host.up();
            }
            else
            {
                host.down();
            }
            return;
        }
        for(int64_t b = 0; b < n; ++b)
        {
            auto* d = static_cast<uint8_t*>(dev) + b * stride * esz;
            uint8_t* h = host.host.data() + b * batch * esz;
            const auto bytes = static_cast<size_t>(batch * esz);
            HIP_OK(up ? hipMemcpy(d, h, bytes, hipMemcpyHostToDevice)
                      : hipMemcpy(h, d, bytes, hipMemcpyDeviceToHost));
        }
    }
    void poison(void* dev, int64_t batch, int64_t stride, int64_t n, size_t esz) const
    {
        if(!sparse)
        {
            HIP_OK(hipMemset(dev, 0x7f, static_cast<size_t>(n * batch) * esz));
            return;
        }
        for(int64_t b = 0; b < n; ++b)
        {
            HIP_OK(hipMemset(static_cast<uint8_t*>(dev) + b * stride * static_cast<int64_t>(esz),
                             0x7f,
                             static_cast<size_t>(batch) * esz));
        }
    }
};

/// The tiles that run: all, or under the emulator one per class of (direction, dtype, case, load / store widths,
/// ragged, colmask); kb, cb, p and nw are tile sizes.
EmuSample& emuSample()
{
    static EmuSample s;
    return s;
}

/// The fused epilogue of the fused forward cases (kb/language/fusion.md): a per-channel f32 bias, a per-element
/// residual in the kernel's dtype at (n, k, p, q) with i32 stride params (the hook's coordinates are i32), a clipped
/// leaky relu and + 1 (f(0) != 0).
std::string fusedRequest(const std::string& dt)
{
    return std::string(R"({"schema":"jitkc.fusion/v0","params":[)")
           + R"({"name":"bias","type":"ptr<f32,global>","readonly":true},)"
           + R"({"name":"res","type":"ptr<)" + dt + R"(,global>","readonly":true},)"
           + R"({"name":"rs_n","type":"i32"},{"name":"rs_k","type":"i32"},)"
           + R"({"name":"rs_p","type":"i32"},{"name":"rs_q","type":"i32"}],)"
           + R"("hooks":{"y":[{"op":"add","rhs":{"param":"bias","index":["k"]}},)"
           + R"({"op":"add","rhs":{"param":"res","index":["n","k","p","q"],)"
           + R"("strides":["rs_n","rs_k","rs_p","rs_q"]}},)"
           + R"({"op":"relu","lo":-0.25,"hi":0.75,"slope":0.1},{"op":"add","rhs":1.0}]}})";
}

/// fusedRequest's chain on one conv result, in f64.
double fusedChain(double v, double bias, double res)
{
    v = v + bias + res;
    v = v <= -0.25 ? 0.1 * (v + 0.25) - 0.25 : (v >= 0.75 ? 0.75 : v);
    return v + 1.0;
}

/// Runs every catalog tile of the case's filter class it can; returns failures, adds tiles run to `ran`.
int runCase(Direction dir,
            Compiler& compiler,
            const Case& cs,
            const std::string& dt,
            const std::string& desc,
            const Env& env,
            int64_t xBatchStride = 0,
            int64_t yBatchStride = 0)
{
    const bool bwd = dir == Direction::BWD;
    if(cs.fused && bwd)
    {
        return 0;
    }
    Tensors tz(cs, dt, xBatchStride, yBatchStride);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    Buf& in = bwd ? tz.y : tz.x;
    for(Buf* b : {&in, &tz.w})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    if(cs.infAtRowEnd)
    {
        // The last image's last channel, middle row, last column.
        const Dims3 sp = bwd ? cs.out() : cs.in;
        const int64_t ch = bwd ? cs.k : cs.c;
        const Strides5& st = bwd ? tz.ysHost : tz.xsHost;
        in.set(static_cast<size_t>(offset(st, cs.n - 1, ch - 1, sp[0] / 2, sp[1] / 2, sp[2] - 1)),
               std::numeric_limits<float>::infinity());
    }
    tz.w.up();
    if(bwd)
    {
        tz.move(tz.y, tz.yd, tz.yBatch, tz.ys[0], cs.n, true);
    }
    else
    {
        tz.move(tz.x, tz.xd, tz.xBatch, tz.xs[0], cs.n, true);
    }
    std::vector<double> ref = reference(dir, cs, tz.x, tz.xsHost, tz.w, tz.ws, tz.y, tz.ysHost);
    // A fused case: the operands, and the chain on the reference (in maxError's order). The chain adds at most the
    // residual's and the store's roundings: two units of the storage type on the tolerance.
    Buf bias("f32", cs.fused ? static_cast<size_t>(cs.k) : 1);
    Buf res(dt, cs.fused ? tz.y.n : 1);
    FusedArgs fusedArgs{
        bias.dev, res.dev, {tz.ysHost[0], tz.ysHost[1], tz.ysHost[3], tz.ysHost[4]}};
    const std::string request = cs.fused ? fusedRequest(dt) : std::string();
    double extraTol = 0;
    std::map<std::string, bool> fusedClasses;
    if(cs.fused)
    {
        for(Buf* b : {&bias, &res})
        {
            for(size_t i = 0; i < b->n; ++i)
            {
                b->set(i, u(rng));
            }
            b->up();
        }
        const Dims3 o = cs.out();
        size_t i = 0;
        for(int64_t a = 0; a < cs.n; ++a)
            for(int64_t k = 0; k < cs.k; ++k)
                for(int64_t d = 0; d < o[0]; ++d)
                    for(int64_t h = 0; h < o[1]; ++h)
                        for(int64_t ww = 0; ww < o[2]; ++ww, ++i)
                        {
                            ref[i] = fusedChain(
                                ref[i],
                                bias.get(static_cast<size_t>(k)),
                                res.get(static_cast<size_t>(offset(tz.ysHost, a, k, d, h, ww))));
                        }
        extraTol = 2 * (dt == "f32" ? 0x1p-23 : dt == "f16" ? 0x1p-10 : 0x1p-7);
    }
    Buf& outHost = bwd ? tz.x : tz.y;
    void* outDev = bwd ? tz.xd : tz.yd;
    const int64_t outBatch = bwd ? tz.xBatch : tz.yBatch;
    const int64_t outStride = bwd ? tz.xs[0] : tz.ys[0];
    const Strides5& outHostStrides = bwd ? tz.xsHost : tz.ysHost;
    const int es = dt == "f32" ? 4 : 2;
    const long reduction = static_cast<long>((bwd ? cs.k / cs.g : cs.c / cs.g) * cs.filter[0]
                                             * cs.filter[1] * cs.filter[2]);

    int failures = 0;
    int ran = 0;
    for(const auto& ct : catalog(dir))
    {
        for(const Tile& t : ct.tiles)
        {
            const auto plan
                = planFor(dir, cs, ct.f, t, tz.xs, tz.ys, es, env.wave, env.computeUnits);
            if(!plan.has_value()
               || !emuSample().keep(std::string(directionName(dir)) + "/" + dt + "/" + cs.name + "/"
                                    + std::to_string(plan->vbx) + "/" + std::to_string(plan->vby)
                                    + (plan->ragged ? "/ragged" : "")
                                    + (plan->colmask ? "/colmask" : "")))
            {
                continue;
            }
            jitkcArtifact_t* prep
                = compiler.get(knobsJson(dt, cs.channelsLast(), ct.f, t, *plan, true));
            const std::string cls = std::to_string(plan->vbx) + "/" + std::to_string(plan->vby)
                                    + (plan->ragged ? "/ragged" : "")
                                    + (plan->colmask ? "/colmask" : "");
            if(cs.fused && fusedClasses[cls])
            {
                continue;
            }
            fusedClasses[cls] = true;
            jitkcArtifact_t* main
                = compiler.get(knobsJson(dt, cs.channelsLast(), ct.f, t, *plan, false), request);
            ++ran;
            std::array<char, 96> tag{};
            std::snprintf(tag.data(),
                          tag.size(),
                          "k%dc%dp%dw%d vb%d/%d%s%s",
                          t.kb,
                          t.cb,
                          t.p,
                          t.nw,
                          plan->vbx,
                          plan->vby,
                          plan->ragged ? " ragged" : "",
                          plan->colmask ? " colmask" : "");
            if(prep == nullptr || main == nullptr)
            {
                std::printf("%s %-4s %-30s %-34s FAIL (compile)\n",
                            directionName(dir),
                            dt.c_str(),
                            cs.name,
                            tag.data());
                ++failures;
                continue;
            }
            const int64_t ko = bwd ? cs.c / cs.g : cs.k / cs.g;
            const int64_t ci = bwd ? cs.k / cs.g : cs.c / cs.g;
            const int64_t wtCount = cs.g * ko * ci * cs.filter[0] * cs.filter[1] * cs.filter[2];
            void* wt = nullptr;
            HIP_OK(hipMalloc(&wt, static_cast<size_t>(wtCount) * 4));
            HIP_OK(hipMemset(
                wt, 0xff, static_cast<size_t>(wtCount) * 4)); // NaN: every element must be prepared
            const Ints ints = problemArgs(cs, tz.xs, tz.ws, tz.ys, plan->rowsPerBlock);
            std::vector<uint8_t> first;
            bool ok = true;
            for(int rep = 0; rep < 2 && ok; ++rep)
            {
                tz.poison(outDev, outBatch, outStride, cs.n, outHost.esz());
                ok = launch(prep, ints, tz.xd, tz.w.dev, tz.yd, wt)
                     && launch(
                         main, ints, tz.xd, tz.w.dev, tz.yd, wt, cs.fused ? &fusedArgs : nullptr);
                HIP_OK(hipDeviceSynchronize());
                tz.move(outHost, outDev, outBatch, outStride, cs.n, false);
                if(rep == 0)
                {
                    first = outHost.host;
                }
            }
            (void)hipFree(wt);
            if(!ok)
            {
                std::printf("%s %-4s %-30s %-34s FAIL (check / launch)\n",
                            directionName(dir),
                            dt.c_str(),
                            cs.name,
                            tag.data());
                ++failures;
                continue;
            }
            const bool repeatable = first == outHost.host;
            int64_t nonFinite = 0;
            const double err = maxError(dir, cs, outHost, outHostStrides, ref, nonFinite);
            const bool pass
                = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, reduction) + extraTol)
                      .ok(err)
                  && repeatable && (!cs.infAtRowEnd || nonFinite > 0);
            std::printf("%s %-4s %-30s %-34s max err %.2e%s%s %s\n",
                        directionName(dir),
                        dt.c_str(),
                        cs.name,
                        tag.data(),
                        err,
                        cs.fused ? " [fused]" : "",
                        repeatable ? "" : " NOT REPEATABLE",
                        pass ? "PASS" : "FAIL");
            failures += pass ? 0 : 1;
        }
    }
    if(ran == 0)
    {
        std::printf("%s %-4s %-30s FAIL (no tile serves the case)\n",
                    directionName(dir),
                    dt.c_str(),
                    cs.name);
        ++failures;
    }
    return failures;
}

std::vector<Case> cases()
{
    const Dims3 one{1, 1, 1};
    const Dims3 pad1{0, 1, 1};
    return {
        {.name = "grouped 4 nchw",
         .n = 3,
         .c = 16,
         .k = 16,
         .g = 4,
         .in = {1, 14, 14},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW},
        {.name = "grouped 8 nhwc",
         .n = 3,
         .c = 32,
         .k = 16,
         .g = 4,
         .in = {1, 9, 13},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NHWC},
        // 10 columns: p = 4 needs 3 lanes a row and takes 4, p = 2 needs 5 and takes 8, so each row's last
        // lanes lie past the row (their loads go out of range; the next row's pixels are not theirs).
        {.name = "lanes past the row nhwc",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 7, 10},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NHWC},
        {.name = "ragged nchw",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 13, 11},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW},
        {.name = "stride 2 nchw",
         .n = 2,
         .c = 16,
         .k = 16,
         .g = 4,
         .in = {1, 15, 17},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = {1, 2, 2},
         .dil = one,
         .layout = Layout::NCHW},
        {.name = "stride 2 nhwc",
         .n = 2,
         .c = 16,
         .k = 16,
         .g = 4,
         .in = {1, 15, 16},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = {1, 2, 2},
         .dil = one,
         .layout = Layout::NHWC},
        {.name = "3-D",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {5, 6, 7},
         .filter = {3, 3, 3},
         .pad = {1, 1, 1},
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW},
        {.name = "3-D nhwc",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {5, 6, 7},
         .filter = {3, 3, 3},
         .pad = {1, 1, 1},
         .stride = one,
         .dil = one,
         .layout = Layout::NHWC},
        {.name = "3-D stride 2",
         .n = 2,
         .c = 8,
         .k = 16,
         .g = 2,
         .in = {7, 8, 9},
         .filter = {3, 3, 3},
         .pad = {1, 1, 1},
         .stride = {2, 2, 2},
         .dil = one,
         .layout = Layout::NCHW},
        {.name = "convolution mode",
         .n = 2,
         .c = 16,
         .k = 16,
         .g = 4,
         .in = {1, 10, 12},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW,
         .flip = true},
        {.name = "height stride, dilation",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 17, 16},
         .filter = {1, 3, 3},
         .pad = {0, 2, 1},
         .stride = {1, 2, 1},
         .dil = {1, 2, 1},
         .layout = Layout::NCHW},
        {.name = "height dilation",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 11, 12},
         .filter = {1, 3, 3},
         .pad = {0, 2, 1},
         .stride = one,
         .dil = {1, 2, 1},
         .layout = Layout::NCHW},
        {.name = "view, narrow rows, odd batch",
         .n = 3,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 6, 5},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::VIEW},
        {.name = "inf at row end nchw",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 7, 13},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW,
         .infAtRowEnd = true},
        {.name = "inf at row end nhwc",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 7, 13},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NHWC,
         .infAtRowEnd = true},
        {.name = "fused ragged nchw",
         .n = 2,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 13, 11},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW,
         .fused = true},
        {.name = "fused view, odd batch",
         .n = 3,
         .c = 8,
         .k = 8,
         .g = 2,
         .in = {1, 6, 5},
         .filter = {1, 3, 3},
         .pad = pad1,
         .stride = one,
         .dil = one,
         .layout = Layout::VIEW,
         .fused = true},
    };
}

/// The last images of x and y start past element 2^31: 64-bit image bases. The batch strides keep one pass within
/// 2^31 bytes (the engine's gate); only the images are uploaded.
int runLargeOffsets(Direction dir,
                    Compiler& compiler,
                    const std::string& dt,
                    const std::string& desc,
                    const Env& env)
{
    const int64_t es = dt == "f32" ? 4 : 2;
    // A pass spans at most two images: their batch stride stays below 2^30 bytes.
    const int64_t stride = (int64_t{1} << 30) / es - 4096;
    const int64_t n = (int64_t{1} << 31) / stride + 2;
    const Case cs{.name = "images past element 2^31",
                  .n = n,
                  .c = 8,
                  .k = 8,
                  .g = 2,
                  .in = {1, 8, 60},
                  .filter = {1, 3, 3},
                  .pad = {0, 1, 1},
                  .stride = {1, 1, 1},
                  .dil = {1, 1, 1},
                  .layout = Layout::NCHW};
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>(2 * n * stride * es) + (size_t{1} << 30);
    if(freeBytes < need)
    {
        std::printf("%s %-4s %-30s skipped (needs %zu MiB of device memory)\n",
                    directionName(dir),
                    dt.c_str(),
                    cs.name,
                    need >> 20);
        return 0;
    }
    return runCase(dir, compiler, cs, dt, desc, env, stride, stride);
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
    env.computeUnits = prop.multiProcessorCount;
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int failures = 0;
    for(const Direction dir : {Direction::FWD, Direction::BWD})
    {
        const std::string desc = root + "/group_valu/kernels/conv_group_valu/conv_group_valu_"
                                 + directionName(dir) + ".jitkcd.json";
        jitkcKernel_t* kern = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
            ++failures;
            continue;
        }
        {
            Compiler compiler(ctx, kern, env.target);
            for(const std::string dt : {"f32", "f16", "bf16"})
            {
                for(const Case& cs : cases())
                {
                    failures += runCase(dir, compiler, cs, dt, desc, env);
                }
                failures += runLargeOffsets(dir, compiler, dt, desc, env);
            }
        }
        jitkcKernelDestroy(kern);
    }
    jitkcContextDestroy(ctx);
    emuSample().report("conv_group_valu tiles");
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
