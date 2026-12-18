// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_narrow_{fwd,bwd} (+ conv_narrow_prepare): the narrow-output convolution forward and backward data, against
// an f64 CPU reference, through the C API JIT. For every case and dtype, every knob vector of the descriptor's
// catalog that the descriptor admits for the problem on this target runs (prepare, then main): the original's
// device cases (output-layer 3x3 / 3x3x3 / 1x1 / 1x7 heads, stem gradients 7x7 s2, 3x7x7, 3x3 s1 / s2, 3x3x3, 1x1;
// odd extents over several strips and bands, channel counts that are and are not whole vectors, padding 0-3,
// dilation, true convolution) in NCHW, NHWC and a sliced channels-last view, with infinities and NaN planted in
// the streamed operand. The plan values (strips, bands, segments) come from a copy of the original's planner
// (ConvNarrowPlan.cpp planFor). The written tensor is poisoned first and must be written everywhere; a relaunch
// must reproduce the bits. A last case puts the fifth image of a channels-last x at 2 GiB (64-bit image
// bases), when the device has the memory.
// Emulator (JITKC_TEST_CASES=emu): every case runs once (on the first config that admits it) and every config
// class (atom, the tile's pixels a step, waves, prefetch, depth streaming; its width / rows split collapses) once on
// each filter class it is admitted for; each dtype and vector form (av) once an atom, each layout once a dtype, the
// infinities once a dtype. The 2 GiB case keeps its 64-bit image base on two 64 x 64 images: x's batch stride puts
// image 1 at byte 2^31 and only the two images are uploaded (the emulator runs a big kernel on one worker thread).
// Fused forward cases (one a layout) compile the main kernel with a fused epilogue at its hook y (per-channel bias,
// per-element residual at (n, k, p, q) through stride params, clipped leaky relu, + 1) and run the first config of
// each atom and vector form, against the reference through the same chain.
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"
#include "narrow_test_util.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace jitkc_test;
using namespace jitkc_test::narrow;

namespace
{

/// Emulator case selection over several class keys: a config runs when one of its keys is new. Real hardware runs
/// every config.
class EmuCover
{
public:
    bool keep(const std::vector<std::string>& keys)
    {
        ++seen_;
        if(emuCases() && std::none_of(keys.begin(), keys.end(), [&](const std::string& k) {
               return taken_.count(k) == 0;
           }))
        {
            return false;
        }
        taken_.insert(keys.begin(), keys.end());
        ++kept_;
        return true;
    }
    void report(const char* what) const
    {
        if(emuCases())
        {
            std::printf(
                "emulator cases (JITKC_TEST_CASES=emu): %s: %zu of %zu configs, one per class\n",
                what,
                kept_,
                seen_);
        }
    }

private:
    std::set<std::string> taken_;
    size_t seen_ = 0;
    size_t kept_ = 0;
};

struct Case
{
    const char* name;
    bool bwd;
    int64_t n, c, k;
    Dims3 in, filter, pad, stride, dil;
    Layout layout;
    bool flip = false;
    bool specials = false; // infinities and NaN in the streamed operand
    bool large = false; // channels-last x of 5 images, the fourth past 2 GiB; one config
    bool fused
        = false; // forward with fusedRequest at the main kernel's hook: one config an atom and vector form

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + 2 * pad[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
};

// ---- the plan (ConvNarrowPlan.cpp planFor), from the config's resolved lets

/// The kernels' roles of a case: in (streamed) and out (written).
struct Roles
{
    int64_t ci, ko;
    Dims3 in, out;
    Strides5 is, os;
};

struct Plan
{
    int64_t tw, strips, rs, bands, dseg, segs, cpad, inBytes, prepared, ncp, gt;
    bool valu;
};

std::optional<Plan> planFor(const Case& cs,
                            const Roles& r,
                            const nlohmann::json& let,
                            int64_t wave,
                            int64_t computeUnits,
                            int64_t es)
{
    const auto L = [&](const char* name) { return let.at(name).get<int64_t>(); };
    const bool valu = let.at("is_valu").get<bool>();
    const int64_t wr = L("wr"), nw = L("nw"), op = L("op"), fd = L("fd"), fr = L("fr"),
                  fs = L("fs"), sw = L("sw"), ncp = L("ncp"), cstep = L("cstep");
    const bool stream = L("ds") == 1;
    const int64_t threads = nw * wave;
    const int64_t pw = cs.pad[2], dw = cs.dil[2];
    const int64_t reach = (fs - 1) * dw;
    int64_t tw = 0;
    if(!cs.bwd)
    {
        if(wr - 1 - reach < 0)
        {
            return std::nullopt;
        }
        tw = (wr - 1 - reach) / sw + 1;
    }
    else
    {
        const int64_t first = ceilDivS(pw - reach, sw);
        for(int64_t t = sw; t <= wr * sw + reach + sw; t += sw)
        {
            if(floorDiv(t - 1 + pw, sw) - first + 1 > wr)
            {
                break;
            }
            tw = t;
        }
        if(tw == 0)
        {
            return std::nullopt;
        }
    }
    const int64_t pixels = threads * op;
    const int64_t wo = r.out[2];
    tw = std::min(tw, cs.bwd ? divUp(wo, sw) * sw : wo);
    tw = std::min(tw, cs.bwd ? pixels / sw * sw : pixels);
    if(tw < 1)
    {
        return std::nullopt;
    }
    const int64_t strips = divUp(wo, tw);
    const int64_t ho = r.out[1], dOut = r.out[0];
    const int64_t target = 4 * (computeUnits > 0 ? computeUnits : 64);
    int64_t rs = std::min(pixels / tw, ho);
    int64_t ds = stream ? dOut : 1;
    const int64_t rowHalo = (fr - 1) * cs.dil[1];
    const int64_t planeHalo = stream ? fd - 1 : 0;
    const auto blocksOf
        = [&](int64_t rr, int64_t dd) { return cs.n * divUp(dOut, dd) * divUp(ho, rr) * strips; };
    while(blocksOf(rs, ds) < target && (rs > 4 || ds > 1))
    {
        const int64_t rs2 = divUp(rs, 2), ds2 = divUp(ds, 2);
        const double rowCost = rs > 4 ? double(rowHalo + rs2) / double(rs2) : 1e9;
        const double planeCost = ds > 1 ? double(planeHalo + ds2) / double(ds2) : 1e9;
        if(rowCost <= planeCost)
        {
            rs = rs2;
        }
        else
        {
            ds = ds2;
        }
    }
    if(rs < 1 || blocksOf(rs, ds) > std::numeric_limits<int>::max())
    {
        return std::nullopt;
    }
    const int64_t cpad = valu ? r.ci : divUp(r.ci, cstep) * cstep;
    const int64_t gt = stream ? fd : 1;
    const int64_t groups = stream ? 1 : fd;
    return Plan{tw,
                strips,
                rs,
                divUp(ho, rs),
                ds,
                divUp(dOut, ds),
                cpad,
                imageBytes(r.ci, r.in, r.is, es),
                groups * cpad * ncp,
                ncp,
                gt,
                valu};
}

// ---- the reference: every (output, channel, tap) term of the forward convolution scattered into the
// tensor the direction writes (cross-correlation; convolution reflects the filter), in f64.
std::vector<double> reference(const Case& cs,
                              const Buf& x,
                              const Strides5& xs,
                              const Buf& w,
                              const Strides5& ws,
                              const Buf& y,
                              const Strides5& ys,
                              int64_t onlyImage = -1)
{
    const Dims3 o = cs.out();
    const Dims3 wr = cs.bwd ? cs.in : o;
    const int64_t lead1 = cs.bwd ? cs.c : cs.k;
    std::vector<double> res(static_cast<size_t>(cs.n * lead1 * wr[0] * wr[1] * wr[2]));
    const auto at = [&](int64_t a, int64_t b, int64_t d, int64_t h, int64_t ww) -> double& {
        return res[static_cast<size_t>((((a * lead1 + b) * wr[0] + d) * wr[1] + h) * wr[2] + ww)];
    };
    for(int64_t n = 0; n < cs.n; ++n)
    {
        if(onlyImage >= 0 && n != onlyImage)
        {
            continue;
        }
        for(int64_t k = 0; k < cs.k; ++k)
            for(int64_t oz = 0; oz < o[0]; ++oz)
                for(int64_t op = 0; op < o[1]; ++op)
                    for(int64_t oq = 0; oq < o[2]; ++oq)
                        for(int64_t t = 0; t < cs.filter[0]; ++t)
                        {
                            const int64_t iz = oz * cs.stride[0] - cs.pad[0] + t * cs.dil[0];
                            if(iz < 0 || iz >= cs.in[0])
                            {
                                continue;
                            }
                            for(int64_t rr = 0; rr < cs.filter[1]; ++rr)
                            {
                                const int64_t ih = op * cs.stride[1] - cs.pad[1] + rr * cs.dil[1];
                                if(ih < 0 || ih >= cs.in[1])
                                {
                                    continue;
                                }
                                for(int64_t s = 0; s < cs.filter[2]; ++s)
                                {
                                    const int64_t iw
                                        = oq * cs.stride[2] - cs.pad[2] + s * cs.dil[2];
                                    if(iw < 0 || iw >= cs.in[2])
                                    {
                                        continue;
                                    }
                                    const int64_t ft = cs.flip ? cs.filter[0] - 1 - t : t;
                                    const int64_t fr = cs.flip ? cs.filter[1] - 1 - rr : rr;
                                    const int64_t fs = cs.flip ? cs.filter[2] - 1 - s : s;
                                    for(int64_t c = 0; c < cs.c; ++c)
                                    {
                                        const double wv = w.get(
                                            static_cast<size_t>(offset(ws, k, c, ft, fr, fs)));
                                        if(cs.bwd)
                                        {
                                            const double yv = y.get(
                                                static_cast<size_t>(offset(ys, n, k, oz, op, oq)));
                                            at(n, c, iz, ih, iw) += yv * wv;
                                        }
                                        else
                                        {
                                            const double xv = x.get(
                                                static_cast<size_t>(offset(xs, n, c, iz, ih, iw)));
                                            at(n, k, oz, op, oq) += xv * wv;
                                        }
                                    }
                                }
                            }
                        }
    }
    return res;
}

/// Max error relative to max(1, |ref|) over the written tensor; a non-finite reference must be met by the
/// same class (both NaN, or the same infinity), else the error is infinite.
double maxError(const Case& cs,
                const Buf& got,
                const Strides5& st,
                const std::vector<double>& ref,
                int64_t onlyImage = -1)
{
    const Dims3 sp = cs.bwd ? cs.in : cs.out();
    const int64_t a1 = cs.bwd ? cs.c : cs.k;
    double err = 0;
    for(int64_t a = 0; a < cs.n; ++a)
        for(int64_t b = 0; b < a1; ++b)
            for(int64_t d = 0; d < sp[0]; ++d)
                for(int64_t h = 0; h < sp[1]; ++h)
                    for(int64_t ww = 0; ww < sp[2]; ++ww)
                    {
                        if(onlyImage >= 0 && a != onlyImage)
                        {
                            continue;
                        }
                        const size_t i = static_cast<size_t>(
                            (((a * a1 + b) * sp[0] + d) * sp[1] + h) * sp[2] + ww);
                        const double v = got.get(static_cast<size_t>(offset(st, a, b, d, h, ww)));
                        if(!std::isfinite(ref[i]))
                        {
                            const bool same = std::isnan(ref[i]) ? std::isnan(v) : v == ref[i];
                            err = same ? err : INFINITY;
                            continue;
                        }
                        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
                        err = std::isnan(e) ? INFINITY : std::max(err, e);
                    }
    return err;
}

/// A config's emulator class keys: the case once; the config class on each filter class; each dtype and vector
/// form an atom; each layout a dtype; the infinities a dtype. The class: the atom and the tile's structure (pixels a
/// step, w x r; waves, prefetch depth, depth streaming); the width / rows split alone only sizes it.
std::vector<std::string> emuKeys(const Case& cs, const nlohmann::json& kn, const std::string& dt)
{
    int w = 0, r = 0, n = 0, o = 0, p = 0, d = 0;
    const std::string tile = kn.at("tile").get<std::string>();
    std::sscanf(tile.c_str(), "w%dr%dn%do%dp%dd%d", &w, &r, &n, &o, &p, &d);
    const std::string dir = cs.bwd ? "bwd " : "fwd ";
    const std::string cls = dir + kn.at("atom").get<std::string>() + " m" + std::to_string(w * r)
                            + " n" + std::to_string(n) + " p" + std::to_string(p) + " d"
                            + std::to_string(d);
    const char* layout = cs.layout == Layout::NCHW   ? "nchw"
                         : cs.layout == Layout::NHWC ? "nhwc"
                                                     : "view";
    std::vector<std::string> keys{dir + "case " + cs.name,
                                  cls + " " + kn.at("filt").get<std::string>(),
                                  dir + kn.at("atom").get<std::string>() + " " + dt + " av"
                                      + std::to_string(kn.at("av").get<int>()),
                                  dir + layout + " " + dt};
    if(cs.specials)
    {
        keys.push_back(dir + "infinities " + dt);
    }
    return keys;
}

/// The fused epilogue of the forward cases (kb/language/fusion.md): a per-channel f32 bias, a per-element residual
/// in the kernel's dtype at (n, k, p, q) with i64 stride params, a clipped leaky relu and + 1 (f(0) != 0). The
/// main kernel's hook y on (n, k, z, p, q) in i64.
std::string fusedRequest(const std::string& dt)
{
    return std::string(R"({"schema":"jitkc.fusion/v0","params":[)")
           + R"({"name":"bias","type":"ptr<f32,global>","readonly":true},)"
           + R"({"name":"res","type":"ptr<)" + dt + R"(,global>","readonly":true},)"
           + R"({"name":"rs_n","type":"i64"},{"name":"rs_k","type":"i64"},)"
           + R"({"name":"rs_p","type":"i64"},{"name":"rs_q","type":"i64"}],)"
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

int runCase(Kernels& ks,
            const Device& dev,
            const Case& cs,
            const std::string& dt,
            const std::string& root,
            EmuCover& emu)
{
    const std::string name = cs.bwd ? "conv_narrow_bwd" : "conv_narrow_fwd";
    const std::string descPath = root + "/narrow/kernels/conv_narrow/" + name + ".jitkcd.json";
    const int64_t es = dt == "f32" ? 4 : 2;
    const Dims3 o = cs.out();
    int64_t xSpan = 0, wSpan = 0, ySpan = 0;
    const Strides5 xs = stridesFor(cs.n, cs.c, cs.in, cs.layout, xSpan);
    const Strides5 ws = stridesFor(cs.k, cs.c, cs.filter, Layout::NCHW, wSpan);
    const Strides5 ys = stridesFor(cs.n, cs.k, o, cs.layout, ySpan);
    // The device's x: the host's (packed) except in the emulated large case, whose batch stride puts image 1 at
    // byte 2^31; only the images are uploaded, the gap is never read.
    Strides5 xsDev = xs;
    int64_t xDevSpan = xSpan;
    if(cs.large && emuCases())
    {
        xsDev[0] = (int64_t{1} << 31) / es;
        xDevSpan = xsDev[0] * (cs.n - 1) + xs[0];
    }

    size_t freeBytes = 0, totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    if(cs.large && freeBytes < static_cast<size_t>((xDevSpan + ySpan) * es) + (size_t{1} << 30))
    {
        std::printf("%s %-4s %-36s skipped (device memory)\n", name.c_str(), dt.c_str(), cs.name);
        return 0;
    }
    Buf x(dt, static_cast<size_t>(xSpan));
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf y(dt, static_cast<size_t>(ySpan));
    Buf& written = cs.bwd ? x : y;
    Buf& streamed = cs.bwd ? y : x;
    // The fused cases' operands: a residual in y's strides, a per-channel bias.
    Buf res(dt, cs.fused ? static_cast<size_t>(ySpan) : 1);
    Buf bias("f32", cs.fused ? static_cast<size_t>(cs.k) : 1);
    struct DevBlock
    {
        void* p = nullptr;
        ~DevBlock()
        {
            (void)devFree(p);
        }
    } xBig;
    if(xDevSpan != xSpan)
    {
        HIP_OK(devAlloc(&xBig.p, static_cast<size_t>(xDevSpan * es)));
    }
    void* const xDev = xBig.p != nullptr ? xBig.p : x.dev;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&x, &w, &y})
    {
        if(b == &written)
        {
            continue;
        }
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    for(Buf* b : {&res, &bias})
    {
        for(size_t i = 0; cs.fused && i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
        if(cs.fused)
        {
            b->up();
        }
    }
    if(cs.specials)
    {
        // +inf at the first pixel of image 0 (a border: its padding taps are never gathered), NaN at a
        // central pixel of the last image, -inf in channel 1 of a central row.
        const Dims3 sp = cs.bwd ? o : cs.in;
        const Strides5& ss = cs.bwd ? ys : xs;
        const int64_t last = cs.n - 1;
        streamed.set(static_cast<size_t>(offset(ss, 0, 0, 0, 0, 0)), INFINITY);
        streamed.set(static_cast<size_t>(offset(ss, last, 0, sp[0] / 2, sp[1] / 2, sp[2] / 2)),
                     NAN);
        streamed.set(static_cast<size_t>(offset(ss, 0, 1, 0, sp[1] / 2, sp[2] - 1)), -INFINITY);
    }
    // The inputs go up before the first config runs (none when the emulator's classes are covered).
    bool uploaded = false;
    const auto upload = [&] {
        for(Buf* b : {&x, &w, &y})
        {
            if(b != &written && !uploaded)
            {
                if(b == &x && xBig.p != nullptr)
                {
                    for(int64_t img = 0; img < cs.n; ++img)
                    {
                        HIP_OK(hipMemcpy(static_cast<uint8_t*>(xBig.p) + img * xsDev[0] * es,
                                         x.host.data() + img * xs[0] * es,
                                         static_cast<size_t>(xs[0] * es),
                                         hipMemcpyHostToDevice));
                    }
                    continue;
                }
                b->up();
            }
        }
        uploaded = true;
    };

    Roles r{};
    r.ci = cs.bwd ? cs.k : cs.c;
    r.ko = cs.bwd ? cs.c : cs.k;
    r.in = cs.bwd ? o : cs.in;
    r.out = cs.bwd ? cs.in : o;
    r.is = cs.bwd ? ys : xs;
    r.os = cs.bwd ? xs : ys;
    Ints base{{"N", cs.n},
              {"C", cs.c},
              {"K", cs.k},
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
              {"x_sn", xsDev[0]},
              {"x_sc", xs[1]},
              {"x_sd", xs[2]},
              {"x_sh", xs[3]},
              {"x_sw", xs[4]},
              {"y_sn", ys[0]},
              {"y_sk", ys[1]},
              {"y_sz", ys[2]},
              {"y_sp", ys[3]},
              {"y_sq", ys[4]},
              {"in_align", alignmentOf(cs.bwd ? streamed.dev : xDev)}};

    // The reference once (the inputs do not change).
    const int64_t onlyImage = cs.large ? cs.n - 1 : -1;
    std::vector<double> ref = reference(cs, x, xs, w, ws, y, ys, onlyImage);
    const long red = static_cast<long>(r.ci * cs.filter[0] * cs.filter[1] * cs.filter[2]);
    double tol = policy::tolerance(descPath, "dot", dt, red);
    const std::string request = cs.fused ? fusedRequest(dt) : std::string();
    std::set<std::string> fusedForms; // the atoms and vector forms a fused case ran
    if(cs.fused)
    {
        // The chain on the reference (ordered as maxError walks it); it adds at most the residual's and the
        // store's roundings: two units of the storage type.
        size_t i = 0;
        for(int64_t n = 0; n < cs.n; ++n)
            for(int64_t k = 0; k < cs.k; ++k)
                for(int64_t d = 0; d < o[0]; ++d)
                    for(int64_t h = 0; h < o[1]; ++h)
                        for(int64_t ww = 0; ww < o[2]; ++ww, ++i)
                        {
                            ref[i] = fusedChain(
                                ref[i],
                                bias.get(static_cast<size_t>(k)),
                                res.get(static_cast<size_t>(offset(ys, n, k, d, h, ww))));
                        }
        tol += 2 * (dt == "f32" ? 0x1p-23 : dt == "f16" ? 0x1p-10 : 0x1p-7);
    }

    jitkcKernel_t* kd = ks.desc.at(name);
    int failures = 0, runs = 0, emuSkipped = 0;
    jitkcArgs_t* matchArgs = makeArgs(base);
    for(const auto& kn : domain(kd, dt))
    {
        jitkcKnobs_t* k = ks.knobs(name, kn);
        jitkcDiag_t* d = nullptr;
        const bool admitted
            = jitkcKernelCheckArgs(kd, k, ks.target.c_str(), matchArgs, &d) == JITKC_STATUS_SUCCESS;
        const char* resolved = nullptr;
        nlohmann::json let;
        if(admitted
           && jitkcKernelResolveJson(kd, k, ks.target.c_str(), matchArgs, &resolved, &d)
                  == JITKC_STATUS_SUCCESS)
        {
            let = nlohmann::json::parse(resolved).at("let");
        }
        jitkcKnobsDestroy(k);
        if(!admitted)
        {
            continue;
        }
        const auto plan = planFor(cs, r, let, dev.wave, dev.cus, es);
        if(!plan)
        {
            continue;
        }
        if(cs.large && runs > 0)
        {
            break;
        }
        if(cs.fused
           && !fusedForms
                   .insert(kn.at("atom").get<std::string>() + " av"
                           + std::to_string(kn.at("av").get<int>()))
                   .second)
        {
            continue;
        }
        if(!emu.keep(emuKeys(cs, kn, dt)))
        {
            ++emuSkipped;
            continue;
        }
        upload();
        ++runs;
        const std::string tag = kn.dump();
        jitkcArtifact_t* prep = ks.compile(
            "conv_narrow_prepare", {{"dtype", dt}, {"layout", plan->valu ? "valu" : "mma"}});
        jitkcArtifact_t* main = ks.compile(name, kn, cs.fused ? request.c_str() : nullptr);
        if(prep == nullptr || main == nullptr)
        {
            std::printf("%s %-4s %-36s %s FAIL (compile)\n",
                        name.c_str(),
                        dt.c_str(),
                        cs.name,
                        tag.c_str());
            ++failures;
            continue;
        }
        void* wp = nullptr;
        HIP_OK(hipMalloc(&wp, static_cast<size_t>(plan->prepared * (plan->valu ? 4 : es))));
        Ints pi{{"C", cs.c},
                {"K", cs.k},
                {"T", cs.filter[0]},
                {"R", cs.filter[1]},
                {"S", cs.filter[2]},
                {"w_sk", ws[0]},
                {"w_sc", ws[1]},
                {"w_sd", ws[2]},
                {"w_sh", ws[3]},
                {"w_sw", ws[4]},
                {"flip", cs.flip ? 1 : 0},
                {"bwd", cs.bwd ? 1 : 0},
                {"kmax", kn.at("ko").get<int64_t>()},
                {"gt", plan->gt},
                {"ncp", plan->ncp},
                {"cpad", plan->cpad},
                {"prepared", plan->prepared}};
        jitkcArgs_t* pa = makeArgs(pi);
        jitkcArgsSetPtr(pa, "w", w.dev);
        jitkcArgsSetPtr(pa, "wp", wp);
        Ints mi = base;
        for(const auto& [n, v] : Ints{{"in_bytes", plan->inBytes},
                                      {"cpad", plan->cpad},
                                      {"tw", plan->tw},
                                      {"strips", plan->strips},
                                      {"rs", plan->rs},
                                      {"bands", plan->bands},
                                      {"dseg", plan->dseg},
                                      {"segs", plan->segs}})
        {
            mi.emplace_back(n, v);
        }
        jitkcArgs_t* ma = makeArgs(mi);
        jitkcArgsSetPtr(ma, "x", xDev);
        jitkcArgsSetPtr(ma, "y", y.dev);
        jitkcArgsSetPtr(ma, "wp", wp);
        if(cs.fused)
        {
            jitkcArgsSetPtr(ma, "bias", bias.dev);
            jitkcArgsSetPtr(ma, "res", res.dev);
            jitkcArgsSetInt(ma, "rs_n", ys[0]);
            jitkcArgsSetInt(ma, "rs_k", ys[1]);
            jitkcArgsSetInt(ma, "rs_p", ys[3]);
            jitkcArgsSetInt(ma, "rs_q", ys[4]);
        }
        HIP_OK(hipMemset(written.dev, 0x7f, written.host.size()));
        bool ok = launch(prep, pa) && launch(main, ma);
        HIP_OK(hipDeviceSynchronize());
        std::vector<uint8_t> first;
        if(ok)
        {
            written.down();
            first = written.host;
            HIP_OK(
                hipMemset(wp, 0x5a, static_cast<size_t>(plan->prepared * (plan->valu ? 4 : es))));
            ok = launch(prep, pa) && launch(main, ma);
            HIP_OK(hipDeviceSynchronize());
            written.down();
        }
        jitkcArgsDestroy(pa);
        jitkcArgsDestroy(ma);
        (void)hipFree(wp);
        if(!ok)
        {
            std::printf(
                "%s %-4s %-36s %s FAIL (launch)\n", name.c_str(), dt.c_str(), cs.name, tag.c_str());
            ++failures;
            continue;
        }
        const bool repeatable = first == written.host;
        const double err = maxError(cs, written, cs.bwd ? xs : ys, ref, onlyImage);
        const bool pass = policy::ErrorBudget(tol).ok(err) && repeatable;
        if(!pass)
        {
            std::printf("%s %-4s %-36s %s max err %.2e %sFAIL\n",
                        name.c_str(),
                        dt.c_str(),
                        cs.name,
                        tag.c_str(),
                        err,
                        repeatable ? "" : "NOT REPEATABLE ");
            ++failures;
        }
    }
    jitkcArgsDestroy(matchArgs);
    std::printf("%s %-4s %-36s %d configs %s\n",
                name.c_str(),
                dt.c_str(),
                cs.name,
                runs,
                failures != 0 ? "FAIL"
                : runs == 0
                    ? (emuSkipped > 0 ? "none run (emulator: classes covered)" : "none admitted")
                    : "PASS");
    return failures;
}

Case conv(const char* name,
          bool bwd,
          int64_t c,
          int64_t k,
          Dims3 in,
          Dims3 filter,
          Dims3 stride,
          Dims3 pad,
          Layout layout,
          int64_t n = 2)
{
    return Case{.name = name,
                .bwd = bwd,
                .n = n,
                .c = c,
                .k = k,
                .in = in,
                .filter = filter,
                .pad = pad,
                .stride = stride,
                .dil = {1, 1, 1},
                .layout = layout};
}

/// The original's device cases (TestGpuConvNarrow.cpp), conv(c, k, extents...) in graph roles: forward reduces
/// C into K; backward data reduces K into C.
std::vector<Case> cases()
{
    std::vector<Case> out;
    const Dims3 one{1, 1, 1};
    for(const Layout l : {Layout::NHWC, Layout::NCHW, Layout::VIEW})
    {
        const bool F = false, B = true;
        out.push_back(conv("3x3K3", F, 32, 3, {1, 37, 75}, {1, 3, 3}, one, {0, 1, 1}, l));
        out.push_back(conv("3x3K3OddC", F, 19, 3, {1, 13, 41}, {1, 3, 3}, one, {0, 1, 1}, l));
        out.push_back(conv("3x3K4", F, 40, 4, {1, 21, 33}, {1, 3, 3}, one, {0, 1, 1}, l, 1));
        out.push_back(conv("3x3K8", F, 24, 8, {1, 11, 19}, {1, 3, 3}, one, {0, 1, 1}, l, 1));
        out.push_back(conv("3x3K2Pad0", F, 48, 2, {1, 17, 23}, {1, 3, 3}, one, {0, 0, 0}, l, 1));
        out.push_back(conv("3x3x3K3", F, 24, 3, {5, 9, 37}, {3, 3, 3}, one, one, l, 1));
        out.push_back(conv("3x3x3K3Pad0", F, 96, 3, {6, 11, 70}, {3, 3, 3}, one, {0, 0, 0}, l, 1));
        out.push_back(conv("1x1K3", F, 64, 3, {1, 9, 17}, one, one, {0, 0, 0}, l));
        out.push_back(conv("1x7K1", F, 32, 1, {1, 1, 150}, {1, 1, 7}, one, {0, 0, 3}, l));
        out.push_back(conv("3x3K3Pad3", F, 40, 3, {1, 9, 13}, {1, 3, 3}, one, {0, 3, 3}, l, 1));
        auto dil = conv("3x3K3Dilation2", F, 40, 3, {1, 19, 27}, {1, 3, 3}, one, {0, 2, 2}, l, 1);
        dil.dil = {1, 2, 2};
        out.push_back(dil);
        auto mode
            = conv("3x3K3ConvolutionMode", F, 32, 3, {1, 15, 21}, {1, 3, 3}, one, {0, 1, 1}, l, 1);
        mode.flip = true;
        out.push_back(mode);
        auto mode3 = conv("3x3x3K4ConvolutionMode", F, 24, 4, {4, 7, 9}, {3, 3, 3}, one, one, l, 1);
        mode3.flip = true;
        out.push_back(mode3);
        auto spec = conv("3x3K3Specials", F, 32, 3, {1, 13, 37}, {1, 3, 3}, one, {0, 1, 1}, l, 1);
        spec.specials = true;
        out.push_back(spec);
        auto fused = conv("3x3K3OddCFused", F, 19, 3, {1, 13, 41}, {1, 3, 3}, one, {0, 1, 1}, l);
        fused.fused = true;
        out.push_back(fused);

        out.push_back(
            conv("Bwd7x7S2C3", B, 3, 64, {1, 45, 61}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}, l));
        out.push_back(
            conv("Bwd7x7S2C1", B, 1, 24, {1, 20, 21}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}, l, 1));
        out.push_back(
            conv("Bwd3x3S2C3", B, 3, 24, {1, 31, 39}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, l, 1));
        out.push_back(
            conv("Bwd3x3S2C3Pad0", B, 3, 32, {1, 29, 35}, {1, 3, 3}, {1, 2, 2}, {0, 0, 0}, l, 1));
        out.push_back(conv("Bwd3x3S1C4", B, 4, 40, {1, 19, 37}, {1, 3, 3}, one, {0, 1, 1}, l, 1));
        out.push_back(conv("Bwd3x3x3C1", B, 1, 32, {7, 9, 11}, {3, 3, 3}, one, one, l, 1));
        out.push_back(
            conv("Bwd3x7x7S122C3", B, 3, 24, {6, 30, 30}, {3, 7, 7}, {1, 2, 2}, {1, 3, 3}, l, 1));
        out.push_back(conv("Bwd1x1C3", B, 3, 48, {1, 13, 17}, one, one, {0, 0, 0}, l, 1));
        auto bmode = conv("Bwd7x7S2ConvolutionMode",
                          B,
                          3,
                          40,
                          {1, 21, 19},
                          {1, 7, 7},
                          {1, 2, 2},
                          {0, 3, 3},
                          l,
                          1);
        bmode.flip = true;
        out.push_back(bmode);
        auto bspec = conv(
            "Bwd7x7S2Specials", B, 3, 24, {1, 23, 30}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}, l, 1);
        bspec.specials = true;
        out.push_back(bspec);
    }
    // Five channels-last images of 2^28 bf16 elements each (C = 64 at 2048 x 2048): image 4 starts at byte
    // 2^31, on a 64-bit image base. Checked on image 4. Emulated: two 64 x 64 images, image 1 at byte 2^31 through
    // x's batch stride (runCase), checked on image 1.
    const bool emu = emuCases();
    auto large = conv("NhwcLargeTensor1x1K1",
                      false,
                      64,
                      1,
                      emu ? Dims3{1, 64, 64} : Dims3{1, 2048, 2048},
                      {1, 1, 1},
                      one,
                      {0, 0, 0},
                      Layout::NHWC,
                      emu ? 2 : 5);
    large.large = true;
    out.push_back(large);
    return out;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    Kernels ks;
    ks.target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContextCreate(nullptr, &ks.ctx);
    for(const char* n : {"conv_narrow_fwd", "conv_narrow_bwd", "conv_narrow_prepare"})
    {
        const std::string p = root + "/narrow/kernels/conv_narrow/" + n + ".jitkcd.json";
        jitkcKernel_t* k = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKernelLoadFile(ks.ctx, p.c_str(), &k, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "load %s: %s\n", p.c_str(), jitkcDiagMessage(d));
            return 1;
        }
        ks.desc[n] = k;
    }
    Device dev;
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, 0));
    dev.wave = prop.warpSize;
    dev.cus = prop.multiProcessorCount;
    int failures = 0, cases_ = 0;
    EmuCover emu;
    for(const Case& cs : cases())
    {
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            if(cs.large && dt != "bf16")
            {
                continue;
            }
            failures += runCase(ks, dev, cs, dt, root, emu);
            ++cases_;
        }
    }
    emu.report("conv_narrow fwd / bwd");
    const int compileFailures = ks.compileFailures;
    std::printf("%d case x dtype runs, %d compiles (%d failed), %s\n",
                cases_,
                ks.compiles,
                compileFailures,
                failures != 0 ? "FAILED" : "ALL PASS");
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
    return 1;
}
