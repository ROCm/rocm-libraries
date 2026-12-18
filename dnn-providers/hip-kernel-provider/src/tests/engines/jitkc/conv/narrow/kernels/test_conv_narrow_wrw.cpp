// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_narrow_wrw (+ conv_narrow_wrw_reduce): the narrow backward weights, against an f64 CPU reference, through the
// C API JIT. For every case and dtype, every knob vector of the descriptor's catalog that it admits for the problem on
// this target runs (main, then reduce): the original's device cases (output layers, side k: 3x3, 3x3x3, 1x1, 1x7,
// dilation, stride 2, many channel blocks; stems, side c: 7x7 s2, 3x3 s2, 3x3x3, 3x7x7, 4x4 s4, convolution mode) in
// NCHW, NHWC and a sliced channels-last view, with infinities and NaN in the wide operand where an explicitly padded
// GEMM and the reference agree: anywhere in an output layer's x (its taps that reach no dy pixel make no product, in
// both), and at a stem's central dy pixels (whose taps all reach x). The plan values (splits, channel blocks, window)
// come from a copy of the original's planner (ConvNarrowPlan.cpp planWrw). dw is poisoned first and must be written
// everywhere; a relaunch must reproduce the bits.
// Emulator (JITKC_TEST_CASES=emu): every case runs once (on the first config that admits it) and every config class
// (atom, row tiles or column groups a wave; tile widths, rows and waves collapse) once on each side and filter class
// it is admitted for; each dtype and vector form (av) once an atom, each layout once a dtype, the infinities once a
// dtype. The 2 GiB case keeps its 64-bit image base on two 64 x 64 images: x's batch stride puts image 1 at byte
// 2^31 and only the two images are uploaded (the emulator runs a big kernel on one worker thread).
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"
#include "narrow_test_util.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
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
    int64_t n, c, k;
    Dims3 in, filter, pad, stride, dil;
    Layout layout;
    bool flip = false;
    bool specials = false;
    bool large = false; // channels-last x of 5 images, the last at 2 GiB; one config

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + 2 * pad[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
    bool sideK() const
    {
        return k < c; // an output layer: K narrow, x wide
    }
};

struct Plan
{
    int64_t strips, bands, steps, splits, cblocks, xw, inBytes, narBytes, ncp, partElems;
};

/// planWrw (ConvNarrowPlan.cpp) from the config's resolved lets.
std::optional<Plan> planWrw(const Case& cs, const nlohmann::json& let, int64_t wave, int64_t cus)
{
    const auto L = [&](const char* name) { return let.at(name).get<int64_t>(); };
    const bool valu = let.at("is_valu").get<bool>();
    const int64_t wr = L("wr"), rb = L("rb"), nw = L("nw"), mpw = L("mpw"), fs = L("fs"),
                  ncp = L("ncp");
    const bool sideK = cs.sideK();
    const Dims3 o = cs.out();
    const Dims3 in = sideK ? cs.in : o; // the wide operand's extents
    const int64_t ci = sideK ? cs.c : cs.k;
    const int64_t threads = nw * wave;
    const int64_t cpb = valu ? threads / mpw : mpw * nw * 16;
    const int64_t reachW = (fs - 1) * cs.dil[2];
    const int64_t sw = cs.stride[2];
    const int64_t xw = sideK ? (wr - 1 + reachW) / sw + 2 : (wr - 1) * sw + reachW + 1;
    const int64_t strips = divUp(in[2], wr);
    const int64_t bands = divUp(in[1], rb);
    const int64_t steps = cs.n * in[0] * bands * strips;
    const int64_t cblocks = divUp(ci, cpb);
    if(steps > std::numeric_limits<int>::max())
    {
        return std::nullopt;
    }
    const int64_t units = cus > 0 ? cus : 64;
    int64_t splits
        = std::clamp<int64_t>(divUp(2 * units, cblocks), 1, std::max<int64_t>(1, steps / 4));
    const int64_t partBytes = ci * ncp * 4;
    splits = std::max<int64_t>(1, std::min(splits, (int64_t{256} << 20) / partBytes));
    return Plan{strips, bands, steps, splits, cblocks, xw, 0, 0, ncp, splits * ci * ncp};
}

/// dw [K, C, T, R, S] in f64 from the device-rounded inputs (convolution mode stores it reflected).
std::vector<double>
    reference(const Case& cs, const Buf& x, const Strides5& xs, const Buf& y, const Strides5& ys)
{
    const Dims3 o = cs.out();
    const Dims3& f = cs.filter;
    std::vector<double> dw(static_cast<size_t>(cs.k * cs.c * f[0] * f[1] * f[2]));
    for(int64_t n = 0; n < cs.n; ++n)
        for(int64_t k = 0; k < cs.k; ++k)
            for(int64_t oz = 0; oz < o[0]; ++oz)
                for(int64_t op = 0; op < o[1]; ++op)
                    for(int64_t oq = 0; oq < o[2]; ++oq)
                    {
                        const double yv = y.get(static_cast<size_t>(offset(ys, n, k, oz, op, oq)));
                        for(int64_t t = 0; t < f[0]; ++t)
                        {
                            const int64_t iz = oz * cs.stride[0] - cs.pad[0] + t * cs.dil[0];
                            if(iz < 0 || iz >= cs.in[0])
                            {
                                continue;
                            }
                            for(int64_t r = 0; r < f[1]; ++r)
                            {
                                const int64_t ih = op * cs.stride[1] - cs.pad[1] + r * cs.dil[1];
                                if(ih < 0 || ih >= cs.in[1])
                                {
                                    continue;
                                }
                                for(int64_t s = 0; s < f[2]; ++s)
                                {
                                    const int64_t iw
                                        = oq * cs.stride[2] - cs.pad[2] + s * cs.dil[2];
                                    if(iw < 0 || iw >= cs.in[2])
                                    {
                                        continue;
                                    }
                                    const int64_t ft = cs.flip ? f[0] - 1 - t : t;
                                    const int64_t fr = cs.flip ? f[1] - 1 - r : r;
                                    const int64_t fsr = cs.flip ? f[2] - 1 - s : s;
                                    for(int64_t c = 0; c < cs.c; ++c)
                                    {
                                        const double xv = x.get(
                                            static_cast<size_t>(offset(xs, n, c, iz, ih, iw)));
                                        dw[static_cast<size_t>(
                                            (((k * cs.c + c) * f[0] + ft) * f[1] + fr) * f[2]
                                            + fsr)]
                                            += xv * yv;
                                    }
                                }
                            }
                        }
                    }
    return dw;
}

double maxError(const Case& cs, const Buf& got, const Strides5& ws, const std::vector<double>& ref)
{
    const Dims3& f = cs.filter;
    double err = 0;
    size_t i = 0;
    for(int64_t k = 0; k < cs.k; ++k)
        for(int64_t c = 0; c < cs.c; ++c)
            for(int64_t t = 0; t < f[0]; ++t)
                for(int64_t r = 0; r < f[1]; ++r)
                    for(int64_t s = 0; s < f[2]; ++s, ++i)
                    {
                        const double v = got.get(static_cast<size_t>(offset(ws, k, c, t, r, s)));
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

/// A config's emulator class keys: the case once; the config class on each side and filter class; each dtype and
/// vector form an atom; each layout a dtype; the infinities a dtype. The class: the atom and the tile's row tiles (m)
/// or column groups (g) a wave; the tile's widths, rows and waves only size it.
std::vector<std::string> emuKeys(const Case& cs, const nlohmann::json& kn, const std::string& dt)
{
    int w = 0, r = 0, n = 0, per = 0;
    char form = '?';
    const std::string tile = kn.at("tile").get<std::string>();
    std::sscanf(tile.c_str(), "w%dr%dn%d%c%d", &w, &r, &n, &form, &per);
    const std::string cls
        = kn.at("atom").get<std::string>() + " " + std::string(1, form) + std::to_string(per);
    const char* layout = cs.layout == Layout::NCHW   ? "nchw"
                         : cs.layout == Layout::NHWC ? "nhwc"
                                                     : "view";
    std::vector<std::string> keys{std::string("case ") + cs.name,
                                  cls + " side " + kn.at("side").get<std::string>() + " "
                                      + kn.at("filt").get<std::string>(),
                                  kn.at("atom").get<std::string>() + " " + dt + " av"
                                      + std::to_string(kn.at("av").get<int>()),
                                  std::string(layout) + " " + dt};
    if(cs.specials)
    {
        keys.push_back("infinities " + dt);
    }
    return keys;
}

int runCase(Kernels& ks,
            const Device& dev,
            const Case& cs,
            const std::string& dt,
            const std::string& root,
            EmuCover& emu)
{
    const std::string name = "conv_narrow_wrw";
    const std::string descPath = root + "/narrow/kernels/conv_narrow_wrw/" + name + ".jitkcd.json";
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
        std::printf("wrw %-4s %-36s skipped (device memory)\n", dt.c_str(), cs.name);
        return 0;
    }
    Buf x(dt, static_cast<size_t>(xSpan));
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf y(dt, static_cast<size_t>(ySpan));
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
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&x, &y})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    const bool sideK = cs.sideK();
    if(cs.specials)
    {
        if(sideK)
        {
            // x: +inf at a corner (a border pixel), NaN in the middle of the last image, -inf at a
            // stride-2 column no output reads when the stride is 2.
            x.set(static_cast<size_t>(offset(xs, 0, 0, 0, 0, 0)), INFINITY);
            x.set(static_cast<size_t>(
                      offset(xs, cs.n - 1, 1, cs.in[0] / 2, cs.in[1] / 2, cs.in[2] / 2)),
                  NAN);
            x.set(static_cast<size_t>(offset(xs, 0, 2, 0, cs.in[1] - 1, cs.in[2] - 1)), -INFINITY);
        }
        else
        {
            // dy: +inf at the centre of image 0 (every tap reaches x)
            y.set(static_cast<size_t>(offset(ys, 0, 0, o[0] / 2, o[1] / 2, o[2] / 2)), INFINITY);
        }
    }
    // The inputs go up before the first config runs (none when the emulator's classes are covered).
    bool uploaded = false;
    const auto upload = [&] {
        if(!uploaded)
        {
            if(xBig.p != nullptr)
            {
                for(int64_t img = 0; img < cs.n; ++img)
                {
                    HIP_OK(hipMemcpy(static_cast<uint8_t*>(xBig.p) + img * xsDev[0] * es,
                                     x.host.data() + img * xs[0] * es,
                                     static_cast<size_t>(xs[0] * es),
                                     hipMemcpyHostToDevice));
                }
            }
            else
            {
                x.up();
            }
            y.up();
        }
        uploaded = true;
    };
    const Strides5& wideS = sideK ? xs : ys;
    const Buf& wide = sideK ? x : y;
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
              {"in_align", alignmentOf(sideK ? xDev : wide.dev)}};
    (void)wideS;
    const std::vector<double> ref = reference(cs, x, xs, y, ys);
    const long red = static_cast<long>(cs.n * o[0] * o[1] * o[2]);
    const double tol = policy::tolerance(descPath, "dot", dt, red);
    jitkcKernel_t* kd = ks.desc.at(name);
    int failures = 0, runs = 0, emuSkipped = 0;
    for(const auto& kn : domain(kd, dt))
    {
        // the plan's window length first: the applicability reads it
        jitkcKnobs_t* k = ks.knobs(name, kn);
        jitkcDiag_t* d = nullptr;
        const char* resolved = nullptr;
        jitkcArgs_t* pre = makeArgs(base);
        nlohmann::json let;
        if(jitkcKernelResolveJson(kd, k, ks.target.c_str(), pre, &resolved, &d)
           == JITKC_STATUS_SUCCESS)
        {
            let = nlohmann::json::parse(resolved).at("let");
        }
        jitkcArgsDestroy(pre);
        std::optional<Plan> plan;
        if(!let.is_null())
        {
            plan = planWrw(cs, let, dev.wave, dev.cus);
        }
        bool admitted = false;
        if(plan)
        {
            const Dims3 wideExt = sideK ? cs.in : o;
            const Dims3 narExt = sideK ? o : cs.in;
            plan->inBytes = imageBytes(sideK ? cs.c : cs.k, wideExt, sideK ? xs : ys, es);
            plan->narBytes = imageBytes(sideK ? cs.k : cs.c, narExt, sideK ? ys : xs, es);
            Ints mi = base;
            for(const auto& [n, v] : Ints{{"in_bytes", plan->inBytes},
                                          {"nar_bytes", plan->narBytes},
                                          {"strips", plan->strips},
                                          {"bands", plan->bands},
                                          {"steps", plan->steps},
                                          {"splits", plan->splits},
                                          {"cblocks", plan->cblocks},
                                          {"xw", plan->xw}})
            {
                mi.emplace_back(n, v);
            }
            jitkcArgs_t* ma = makeArgs(mi);
            admitted
                = jitkcKernelCheckArgs(kd, k, ks.target.c_str(), ma, &d) == JITKC_STATUS_SUCCESS
                  && !(cs.large && runs > 0);
            if(admitted && !emu.keep(emuKeys(cs, kn, dt)))
            {
                admitted = false;
                ++emuSkipped;
            }
            if(admitted)
            {
                upload();
                ++runs;
                jitkcArtifact_t* main = ks.compile(name, kn);
                jitkcArtifact_t* red2 = ks.compile("conv_narrow_wrw_reduce", {{"dtype", dt}});
                if(main == nullptr || red2 == nullptr)
                {
                    std::printf("wrw %-4s %-36s %s FAIL (compile)\n",
                                dt.c_str(),
                                cs.name,
                                kn.dump().c_str());
                    ++failures;
                }
                else
                {
                    void* part = nullptr;
                    HIP_OK(hipMalloc(&part, static_cast<size_t>(plan->partElems * 4)));
                    jitkcArgsSetPtr(ma, "x", xDev);
                    jitkcArgsSetPtr(ma, "y", y.dev);
                    jitkcArgsSetPtr(ma, "part", part);
                    Ints ri{{"C", cs.c},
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
                            {"wide_is_c", sideK ? 1 : 0},
                            {"kmax", kn.at("ko").get<int64_t>()},
                            {"ncp", plan->ncp},
                            {"splits", plan->splits},
                            {"dw_elems", cs.k * cs.c * cs.filter[0] * cs.filter[1] * cs.filter[2]}};
                    jitkcArgs_t* ra = makeArgs(ri);
                    jitkcArgsSetPtr(ra, "part", part);
                    jitkcArgsSetPtr(ra, "w", w.dev);
                    HIP_OK(hipMemset(w.dev, 0x7f, w.host.size()));
                    bool ok = launch(main, ma) && launch(red2, ra);
                    HIP_OK(hipDeviceSynchronize());
                    std::vector<uint8_t> first;
                    if(ok)
                    {
                        w.down();
                        first = w.host;
                        HIP_OK(hipMemset(part, 0x5a, static_cast<size_t>(plan->partElems * 4)));
                        ok = launch(main, ma) && launch(red2, ra);
                        HIP_OK(hipDeviceSynchronize());
                        w.down();
                    }
                    jitkcArgsDestroy(ra);
                    (void)hipFree(part);
                    if(!ok)
                    {
                        std::printf("wrw %-4s %-36s %s FAIL (launch)\n",
                                    dt.c_str(),
                                    cs.name,
                                    kn.dump().c_str());
                        ++failures;
                    }
                    else
                    {
                        const bool repeatable = first == w.host;
                        const double err = maxError(cs, w, ws, ref);
                        if(!(policy::ErrorBudget(tol).ok(err) && repeatable))
                        {
                            std::printf("wrw %-4s %-36s %s max err %.2e %sFAIL\n",
                                        dt.c_str(),
                                        cs.name,
                                        kn.dump().c_str(),
                                        err,
                                        repeatable ? "" : "NOT REPEATABLE ");
                            ++failures;
                        }
                    }
                }
            }
            jitkcArgsDestroy(ma);
        }
        jitkcKnobsDestroy(k);
    }
    std::printf("wrw %-4s %-36s %d configs %s\n",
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
          int64_t c,
          int64_t k,
          Dims3 in,
          Dims3 filter,
          Dims3 stride,
          Dims3 pad,
          Layout l,
          int64_t n = 2)
{
    return Case{.name = name,
                .n = n,
                .c = c,
                .k = k,
                .in = in,
                .filter = filter,
                .pad = pad,
                .stride = stride,
                .dil = {1, 1, 1},
                .layout = l};
}

/// The original's device cases (TestGpuConvNarrow.cpp, backward weights), conv(c, k, x extents, ...).
std::vector<Case> cases()
{
    std::vector<Case> out;
    const Dims3 one{1, 1, 1};
    for(const Layout l : {Layout::NHWC, Layout::NCHW, Layout::VIEW})
    {
        out.push_back(conv("3x3K3", 32, 3, {1, 37, 75}, {1, 3, 3}, one, {0, 1, 1}, l));
        out.push_back(conv("3x3K3OddC", 19, 3, {1, 13, 41}, {1, 3, 3}, one, {0, 1, 1}, l, 1));
        out.push_back(
            conv("3x3K4ManyChannels", 200, 4, {1, 9, 17}, {1, 3, 3}, one, {0, 1, 1}, l, 1));
        out.push_back(conv("3x3x3K3", 24, 3, {5, 9, 37}, {3, 3, 3}, one, one, l, 1));
        out.push_back(conv("3x3x3K3Pad0", 96, 3, {6, 11, 70}, {3, 3, 3}, one, {0, 0, 0}, l, 1));
        out.push_back(conv("1x1K2", 48, 2, {1, 9, 17}, one, one, {0, 0, 0}, l));
        out.push_back(conv("1x7K1", 32, 1, {1, 1, 150}, {1, 1, 7}, one, {0, 0, 3}, l));
        auto dil = conv("3x3K3Dilation2", 40, 3, {1, 19, 27}, {1, 3, 3}, one, {0, 2, 2}, l, 1);
        dil.dil = {1, 2, 2};
        out.push_back(dil);
        out.push_back(
            conv("3x3K3Stride2", 24, 3, {1, 13, 37}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, l, 1));
        out.push_back(conv("7x7S2C3", 3, 64, {1, 45, 61}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}, l));
        out.push_back(conv("3x3S2C3", 3, 24, {1, 31, 39}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}, l, 1));
        out.push_back(conv("3x3x3C1", 1, 32, {7, 9, 11}, {3, 3, 3}, one, one, l, 1));
        out.push_back(
            conv("3x7x7S122C3", 3, 24, {6, 30, 30}, {3, 7, 7}, {1, 2, 2}, {1, 3, 3}, l, 1));
        out.push_back(conv("4x4S4C3", 3, 48, {1, 36, 44}, {1, 4, 4}, {1, 4, 4}, {0, 0, 0}, l, 1));
        auto mode = conv(
            "7x7S2ConvolutionMode", 3, 40, {1, 21, 19}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}, l, 1);
        mode.flip = true;
        out.push_back(mode);
        auto mode3 = conv("3x3x3K3ConvolutionMode", 24, 3, {4, 7, 9}, {3, 3, 3}, one, one, l, 1);
        mode3.flip = true;
        out.push_back(mode3);
        auto spec = conv("3x3K3Specials", 32, 3, {1, 13, 37}, {1, 3, 3}, one, {0, 1, 1}, l, 1);
        spec.specials = true;
        out.push_back(spec);
        auto spec2 = conv(
            "3x3K3Stride2Specials", 32, 3, {1, 14, 38}, {1, 3, 3}, {1, 2, 2}, {0, 0, 0}, l, 1);
        spec2.specials = true;
        out.push_back(spec2);
        auto spec3
            = conv("7x7S2C3Specials", 3, 24, {1, 23, 30}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}, l, 1);
        spec3.specials = true;
        out.push_back(spec3);
    }
    // Five channels-last images of 2^28 bf16 elements each (C = 64 at 2048 x 2048): image 4 starts at
    // byte 2^31, on a 64-bit image base. Emulated: two 64 x 64 images, image 1 at byte 2^31 through x's batch
    // stride (runCase).
    const bool emu = emuCases();
    auto large = conv("NhwcLargeTensor1x1K1",
                      64,
                      1,
                      emu ? Dims3{1, 64, 64} : Dims3{1, 2048, 2048},
                      one,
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
    for(const char* n : {"conv_narrow_wrw", "conv_narrow_wrw_reduce"})
    {
        const std::string p = root + "/narrow/kernels/conv_narrow_wrw/" + n + ".jitkcd.json";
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
    int failures = 0, runs = 0;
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
            ++runs;
        }
    }
    emu.report("conv_narrow_wrw");
    std::printf("%d case x dtype runs, %d compiles (%d failed), %s\n",
                runs,
                ks.compiles,
                ks.compileFailures,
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
