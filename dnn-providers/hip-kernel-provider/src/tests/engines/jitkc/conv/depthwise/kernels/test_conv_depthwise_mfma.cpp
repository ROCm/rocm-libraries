// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_depthwise_mfma_{fwd,bwd}: every shipped knob vector the target runs (both layouts, both atoms, every
// filter, stride and block, f16 and bf16) on every case of the list below it admits, through the C API JIT,
// against an f64 CPU reference (conv_dw_test.h). The cases cover channels-last 2-D with 8 to 128 channels
// (every block width), channels-first with odd channel counts, each baked filter at stride 1 and the forward
// stride-2 filters, convolution mode, asymmetric padding, images narrower than a column tile (fold), taller
// than a row chunk, and a 1 x 1 output. Every vector must run at least one case. A last part puts x and y
// past 2^31 bytes (3x3, both layouts; sampled outputs) when the device has the memory.
//
// Non-finite twins: every shipped vector again on a case of its layout, filter and stride whose read tensor
// (x forward, dy backward data) holds +inf, -inf and NaN (inside the image and on its border) and whose
// filter holds +inf and NaN taps (a corner tap, which also lies over padding). The reference follows PyTorch
// (CPU f64 F.conv2d and grad.conv2d_input, checked against torch on these patterns: dw2/scratch/naninf):
// forward multiplies every tap with the zero-padded input (an inf tap over padding gives NaN); backward
// data sums only the dy that exist (conv_dw_test.h's reference). Each output must match the reference's
// class (NaN, +inf, -inf) or, finite, its value within the tolerance.
//
// A third argument "ab" times instead of testing: every shipped vector admitting each shape of abShapes()
// with the non-finite check (fastnf 0) against without it (fastnf 1), alternating, finite random data.
// Per config: 3 warm-up launches of each, then 9 rounds of 20 launches of each between hipEvents (the order
// swapped every round); the speedup is without / with per round, reported as the median and the min..max
// over the rounds, and as a geomean over the configs of each direction x layout. Per shape it also reports the
// fastest config with the check against the fastest without it (what an autotune would pick on each side).
// JITKC_DW_AB_SHAPES replaces the shapes: space-separated n.c.h.w.k.stride tokens (k x k filter, pad k / 2).
#include "conv_dw_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace jitkc_test;
using namespace jitkc_test::dw;

namespace
{

std::vector<Case> cases()
{
    const bool L = true;
    const bool F = false;
    return {
        // Channels-last: C a multiple of 8 x waves (128 admits every block width).
        c2("nhwc 3x3 s1 p1 c128", 2, 128, 19, 45, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 3x3 c8", 2, 8, 33, 34, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, L, true),
        c2("nhwc 3x3 narrow conv mode", 5, 64, 9, 7, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, L, true),
        c2("nhwc 3x3 asymmetric", 2, 128, 17, 21, 3, 3, {0, 2}, {2, 0}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 3x3 to 1 pixel", 4, 128, 3, 3, 3, 3, {0, 0}, {0, 0}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 5x5 p2 tall", 2, 128, 70, 33, 5, 5, {2, 2}, {2, 2}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 5x5 narrow flip", 5, 32, 12, 6, 5, 5, {2, 2}, {2, 2}, {1, 1}, {1, 1}, L, true),
        c2("nhwc 7x7 p3 conv mode", 3, 128, 23, 12, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, L, true),
        c2("nhwc 7x7 p3 wide", 2, 128, 14, 70, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 9x9 p4", 2, 128, 18, 40, 9, 9, {4, 4}, {4, 4}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 9x9 narrow", 5, 16, 11, 7, 9, 9, {4, 4}, {4, 4}, {1, 1}, {1, 1}, L, true),
        c2("nhwc 3x3 s2 p1", 3, 128, 29, 70, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, L, false),
        c2("nhwc 3x3 s2 narrow", 5, 32, 13, 9, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, L, true),
        c2("nhwc 5x5 s2 p2 conv mode",
           2,
           128,
           33,
           31,
           5,
           5,
           {2, 2},
           {2, 2},
           {2, 2},
           {1, 1},
           L,
           true),
        c2("nhwc 5x5 s2 asymmetric",
           2,
           128,
           20,
           17,
           5,
           5,
           {1, 2},
           {2, 1},
           {2, 2},
           {1, 1},
           L,
           false),
        // Channels-first: any channel count (a missing pair channel reads and writes nothing).
        c2("nchw 3x3 s1 p1", 2, 5, 70, 130, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, F, false),
        c2("nchw 3x3 narrow conv mode", 9, 3, 9, 10, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, F, true),
        c2("nchw 3x3 asymmetric", 2, 4, 17, 21, 3, 3, {0, 2}, {2, 0}, {1, 1}, {1, 1}, F, false),
        c2("nchw 3x3 to 1 pixel", 3, 6, 3, 3, 3, 3, {0, 0}, {0, 0}, {1, 1}, {1, 1}, F, false),
        c2("nchw 5x5 p2 conv mode", 2, 7, 33, 40, 5, 5, {2, 2}, {2, 2}, {1, 1}, {1, 1}, F, true),
        c2("nchw 7x7 p3", 2, 3, 23, 140, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, F, false),
        c2("nchw 7x7 narrow", 9, 2, 12, 7, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, F, true),
        c2("nchw 9x9 p4", 2, 5, 20, 33, 9, 9, {4, 4}, {4, 4}, {1, 1}, {1, 1}, F, false),
        c2("nchw 3x3 s2 p1", 2, 5, 29, 261, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, F, false),
        c2("nchw 3x3 s2 narrow", 9, 3, 13, 9, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, F, true),
        c2("nchw 5x5 s2 p2 conv mode", 2, 3, 33, 31, 5, 5, {2, 2}, {2, 2}, {2, 2}, {1, 1}, F, true),
    };
}

/// Non-finite twins of cases(): one per layout x filter x stride, small, with the injections below.
std::vector<Case> nonFiniteCases()
{
    const bool L = true;
    const bool F = false;
    std::vector<Case> c;
    static std::vector<std::string> s_names;
    struct Kind
    {
        int64_t k, s;
    };
    for(const auto& kd : std::vector<Kind>{{3, 1}, {5, 1}, {7, 1}, {9, 1}, {3, 2}, {5, 2}})
    {
        for(const bool nhwc : {L, F})
        {
            s_names.push_back(std::string(nhwc ? "nhwc" : "nchw") + " non-finite k"
                              + std::to_string(kd.k) + " s" + std::to_string(kd.s));
        }
    }
    size_t name = 0;
    for(const auto& kd : std::vector<Kind>{{3, 1}, {5, 1}, {7, 1}, {9, 1}, {3, 2}, {5, 2}})
    {
        const int64_t p = kd.k / 2;
        for(const bool nhwc : {L, F})
        {
            c.push_back(c2(s_names[name++].c_str(),
                           2,
                           nhwc ? 128 : 5,
                           12,
                           nhwc ? 40 : 140,
                           kd.k,
                           kd.k,
                           {p, p},
                           {p, p},
                           {kd.s, kd.s},
                           {1, 1},
                           nhwc,
                           kd.k == 5));
        }
    }
    return c;
}

/// Forward in PyTorch's terms: every tap times the zero-padded input (so 0 x inf = NaN), [N, K, P, Q] in f64.
std::vector<double> paddedForward(
    const Case& cs, const Buf& x, const Strides5& xs, const Buf& w, const Strides5& ws)
{
    const Dims3 o = cs.out();
    std::vector<double> out;
    for(int64_t n = 0; n < cs.n; ++n)
    {
        for(int64_t k = 0; k < cs.c; ++k)
        {
            for(int64_t p = 0; p < o[1]; ++p)
            {
                for(int64_t q = 0; q < o[2]; ++q)
                {
                    double acc = 0;
                    for(int64_t r = 0; r < cs.filter[1]; ++r)
                    {
                        for(int64_t t = 0; t < cs.filter[2]; ++t)
                        {
                            const int64_t ih = p * cs.stride[1] - cs.pre[1] + r;
                            const int64_t iw = q * cs.stride[2] - cs.pre[2] + t;
                            const bool in = ih >= 0 && ih < cs.in[1] && iw >= 0 && iw < cs.in[2];
                            const double xv
                                = in ? static_cast<double>(
                                           x.get(static_cast<size_t>(offset(xs, n, k, 0, ih, iw))))
                                     : 0.0;
                            const int64_t fr = cs.flip ? cs.filter[1] - 1 - r : r;
                            const int64_t ft = cs.flip ? cs.filter[2] - 1 - t : t;
                            acc += xv
                                   * static_cast<double>(
                                       w.get(static_cast<size_t>(offset(ws, k, 0, 0, fr, ft))));
                        }
                    }
                    out.push_back(acc);
                }
            }
        }
    }
    return out;
}

/// One non-finite twin: injections into the read tensor and the filter, both launches, class-exact check.
int runNonFinite(Direction dir,
                 const Compiled& k,
                 const Case& cs,
                 const std::string& dt,
                 const std::string& desc,
                 const std::string& label)
{
    const Dims3 o = cs.out();
    const Strides5 xs = packed(cs.c, cs.in, cs.nhwc);
    const Strides5 ys = packed(cs.k(), o, cs.nhwc);
    const Strides5 ws = filterStrides(cs.filter);
    const auto elems = [](int64_t a, int64_t b, const Dims3& sp) {
        return static_cast<size_t>(a * b * sp[0] * sp[1] * sp[2]);
    };
    Buf x(dt, elems(cs.n, cs.c, cs.in));
    Buf w(dt, elems(cs.k(), 1, cs.filter));
    Buf y(dt, elems(cs.n, cs.k(), o));
    const bool fwd = dir == Direction::FWD;
    Buf& in = fwd ? x : y;
    Buf& out = fwd ? y : x;
    const Strides5& is = fwd ? xs : ys;
    const Dims3 isp = fwd ? cs.in : o;
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&in, &w})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const int64_t lc = cs.c - 1;
    // Inside the image, on its first pixel, on its last row; channels 0, 3 % C and the last.
    in.set(static_cast<size_t>(offset(is, 0, 3 % cs.c, 0, isp[1] / 2, isp[2] / 3)), inf);
    in.set(static_cast<size_t>(offset(is, 1, 0, 0, 0, 0)), -inf);
    in.set(static_cast<size_t>(offset(is, 0, lc, 0, isp[1] - 1, isp[2] / 2)), nan);
    // A corner tap (over padding at the borders) and the centre tap.
    const int64_t kk = cs.filter[1];
    w.set(static_cast<size_t>(offset(ws, 1 % cs.c, 0, 0, 0, 0)), inf);
    w.set(static_cast<size_t>(offset(ws, 2 % cs.c, 0, 0, kk / 2, kk / 2)), nan);
    in.up();
    w.up();
    HIP_OK(hipMemset(out.dev, 0x7f, out.host.size()));
    const auto ints = problemArgs(cs, xs, ws, ys);
    std::vector<uint8_t> first;
    for(int launch = 0; launch < 2; ++launch)
    {
        jitkcArgs_t* a = makeArgs(ints, x.dev, w.dev, y.dev);
        jitkcDiag_t* d = nullptr;
        const bool ok = jitkcLaunch(k.art, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
        jitkcArgsDestroy(a);
        HIP_OK(hipDeviceSynchronize());
        if(!ok)
        {
            std::printf("%s %-4s %-60s %-34s FAIL (launch: %s)\n",
                        directionName(dir),
                        dt.c_str(),
                        label.c_str(),
                        cs.name,
                        jitkcDiagMessage(d));
            return 1;
        }
        out.down();
        if(launch == 0)
        {
            first = out.host;
        }
    }
    const bool repeatable = first == out.host;
    const std::vector<double> ref
        = fwd ? paddedForward(cs, x, xs, w, ws) : reference(dir, cs, x, xs, w, ws, y, ys);
    const Dims3 sp = fwd ? o : cs.in;
    const Strides5& st = fwd ? ys : xs;
    const double tol = policy::tolerance(desc, "dot", dt, reductionOf(dir, cs));
    size_t i = 0;
    int64_t bad = 0;
    int64_t nonFinite = 0;
    for(int64_t a = 0; a < cs.n; ++a)
    {
        for(int64_t b = 0; b < cs.c; ++b)
        {
            for(int64_t hh = 0; hh < sp[1]; ++hh)
            {
                for(int64_t ww = 0; ww < sp[2]; ++ww)
                {
                    const double v = out.get(static_cast<size_t>(offset(st, a, b, 0, hh, ww)));
                    const double r = ref[i++];
                    bool same = false;
                    if(std::isnan(r))
                    {
                        same = std::isnan(v);
                    }
                    else if(std::isinf(r))
                    {
                        same = v == r;
                    }
                    else
                    {
                        same = std::isfinite(v)
                               && std::fabs(v - r) / std::max(1.0, std::fabs(r)) <= tol;
                    }
                    nonFinite += std::isfinite(r) ? 0 : 1;
                    if(!same && ++bad <= 3)
                    {
                        std::printf("  %s %s n%lld c%lld p%lld q%lld: got %g, reference %g\n",
                                    label.c_str(),
                                    cs.name,
                                    static_cast<long long>(a),
                                    static_cast<long long>(b),
                                    static_cast<long long>(hh),
                                    static_cast<long long>(ww),
                                    v,
                                    r);
                    }
                }
            }
        }
    }
    const bool pass = bad == 0 && repeatable && nonFinite > 0;
    if(!pass)
    {
        std::printf("%s %-4s %-60s %-34s %lld mismatches, %lld non-finite outputs %s%s\n",
                    directionName(dir),
                    dt.c_str(),
                    label.c_str(),
                    cs.name,
                    static_cast<long long>(bad),
                    static_cast<long long>(nonFinite),
                    repeatable ? "" : "NOT REPEATABLE ",
                    "FAIL");
    }
    return pass ? 0 : 1;
}

/// Every shipped vector on the non-finite twin of its layout, filter and stride.
int runNonFiniteDescriptor(jitkcContext_t* ctx,
                           Direction dir,
                           const std::string& desc,
                           const std::string& target,
                           int& runs)
{
    jitkcKernel_t* kern = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, nullptr) != JITKC_STATUS_SUCCESS)
    {
        return 1;
    }
    const auto twins = nonFiniteCases();
    int failures = 0;
    for(const auto& knobs : shippedVectors(desc, kern, target))
    {
        const std::string dt = nlohmann::json::parse(knobs).at("dtype");
        const std::string label = shortLabel(knobs);
        const Compiled k(ctx, kern, knobs, target);
        if(k.art == nullptr)
        {
            ++failures;
            continue;
        }
        int ran = 0;
        for(const Case& cs : twins)
        {
            if(!admits(k, cs))
            {
                continue;
            }
            failures += runNonFinite(dir, k, cs, dt, desc, label);
            ++ran;
            ++runs;
        }
        if(ran == 0)
        {
            std::printf("%s %-4s %-60s FAIL (no non-finite twin admits it)\n",
                        directionName(dir),
                        dt.c_str(),
                        label.c_str());
            ++failures;
        }
    }
    std::printf("%s non-finite twins: %s\n", directionName(dir), failures != 0 ? "FAIL" : "PASS");
    jitkcKernelDestroy(kern);
    return failures;
}

/// Timing shapes of the A/B: generic depthwise classes (3x3 to 9x9, stride 1 and 2, 7 to 56 pixels).
std::vector<Case> abShapes(bool nhwc)
{
    return {
        c2("ab 3x3 s1 c128 56", 16, 128, 56, 56, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, nhwc, false),
        c2("ab 3x3 s1 c256 28", 32, 256, 28, 28, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, nhwc, false),
        c2("ab 5x5 s1 c512 14", 32, 512, 14, 14, 5, 5, {2, 2}, {2, 2}, {1, 1}, {1, 1}, nhwc, false),
        c2("ab 7x7 s1 c192 56", 16, 192, 56, 56, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, nhwc, false),
        c2("ab 7x7 s1 c768 7", 32, 768, 7, 7, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, nhwc, false),
        c2("ab 9x9 s1 c256 28", 16, 256, 28, 28, 9, 9, {4, 4}, {4, 4}, {1, 1}, {1, 1}, nhwc, false),
        c2("ab 3x3 s2 c128 56", 16, 128, 56, 56, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, nhwc, false),
        c2("ab 5x5 s2 c256 28", 16, 256, 28, 28, 5, 5, {2, 2}, {2, 2}, {2, 2}, {1, 1}, nhwc, false),
    };
}

/// The A/B shapes: JITKC_DW_AB_SHAPES when set (n.c.h.w.k.stride tokens), else abShapes().
std::vector<Case> abShapesFor(bool nhwc)
{
    const char* env = std::getenv("JITKC_DW_AB_SHAPES");
    if(env == nullptr || *env == '\0')
    {
        return abShapes(nhwc);
    }
    static std::deque<std::string> names;
    std::vector<Case> out;
    std::istringstream in(env);
    std::string tok;
    while(in >> tok)
    {
        int64_t v[6] = {};
        std::istringstream f(tok);
        std::string part;
        int i = 0;
        while(i < 6 && std::getline(f, part, '.'))
        {
            v[i++] = std::stoll(part);
        }
        if(i != 6)
        {
            std::fprintf(
                stderr, "JITKC_DW_AB_SHAPES: bad token %s (want n.c.h.w.k.stride)\n", tok.c_str());
            continue;
        }
        const int64_t p = v[4] / 2;
        names.push_back("n" + std::to_string(v[0]) + " c" + std::to_string(v[1]) + " "
                        + std::to_string(v[2]) + "x" + std::to_string(v[3]) + " k"
                        + std::to_string(v[4]) + " s" + std::to_string(v[5]));
        out.push_back(c2(names.back().c_str(),
                         v[0],
                         v[1],
                         v[2],
                         v[3],
                         v[4],
                         v[4],
                         {p, p},
                         {p, p},
                         {v[5], v[5]},
                         {1, 1},
                         nhwc,
                         false));
    }
    return out;
}

/// One artifact ready to launch with plain HIP calls: its module loaded and its kernel arguments packed
/// once, so the timing holds no host work of the jitkc launch path (argument checks and packing, about
/// 0.1 ms a launch, which hid the kernels' time in the first A/B).
struct Timed
{
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    std::vector<uint8_t> args;
    size_t size = 0;
    uint32_t grid[3] = {1, 1, 1};
    uint32_t block[3] = {1, 1, 1};
    uint32_t lds = 0;
    Timed(const Compiled& k, jitkcArgs_t* a)
    {
        const void* co = nullptr;
        size_t coSize = 0;
        jitkcArtifactCodeObject(k.art, &co, &coSize);
        HIP_OK(hipModuleLoadData(&mod, co));
        HIP_OK(hipModuleGetFunction(&fn, mod, jitkcArtifactSymbol(k.art)));
        jitkcArtifactPackKernargs(k.art, a, nullptr, 0, &size, nullptr);
        args.resize(size);
        jitkcArtifactPackKernargs(k.art, a, args.data(), args.size(), &size, nullptr);
        jitkcArtifactLaunchDims(k.art, a, grid, block, &lds, nullptr);
    }
    ~Timed()
    {
        (void)hipModuleUnload(mod);
    }
    Timed(const Timed&) = delete;
    Timed& operator=(const Timed&) = delete;
    void launch()
    {
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                       args.data(),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                       &size,
                       HIP_LAUNCH_PARAM_END};
        HIP_OK(hipModuleLaunchKernel(fn,
                                     grid[0],
                                     grid[1],
                                     grid[2],
                                     block[0],
                                     block[1],
                                     block[2],
                                     lds,
                                     nullptr,
                                     nullptr,
                                     cfg));
    }
};

/// Milliseconds a launch, over @p launches back-to-back launches between hipEvents.
double timeLaunches(Timed& k, int launches)
{
    hipEvent_t e0 = nullptr;
    hipEvent_t e1 = nullptr;
    HIP_OK(hipEventCreate(&e0));
    HIP_OK(hipEventCreate(&e1));
    HIP_OK(hipEventRecord(e0, nullptr));
    for(int i = 0; i < launches; ++i)
    {
        k.launch();
    }
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    float ms = 0;
    HIP_OK(hipEventElapsedTime(&ms, e0, e1));
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    return ms / launches;
}

int runAb(jitkcContext_t* ctx, const std::string& root, const std::string& target)
{
    std::map<std::string, std::vector<double>> byClass;
    for(const Direction dir : {Direction::FWD, Direction::BWD})
    {
        const std::string name = std::string("conv_depthwise_mfma_") + directionName(dir);
        const std::string desc = root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json";
        jitkcKernel_t* kern = nullptr;
        if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, nullptr) != JITKC_STATUS_SUCCESS)
        {
            return 1;
        }
        const auto vectors = shippedVectors(desc, kern, target);
        for(const bool nhwc : {true, false})
        {
            for(const Case& cs : abShapesFor(nhwc))
            {
                double bestExact = 1e30;
                double bestFast = 1e30;
                const Dims3 o = cs.out();
                const Strides5 xs = packed(cs.c, cs.in, cs.nhwc);
                const Strides5 ys = packed(cs.k(), o, cs.nhwc);
                const Strides5 ws = filterStrides(cs.filter);
                Buf x("f16", static_cast<size_t>(cs.n * cs.c * cs.in[1] * cs.in[2]));
                Buf w("f16", static_cast<size_t>(cs.c * cs.filter[1] * cs.filter[2]));
                Buf y("f16", static_cast<size_t>(cs.n * cs.c * o[1] * o[2]));
                std::mt19937 rng(5);
                std::uniform_real_distribution<float> u(-1.f, 1.f);
                for(Buf* b : {&x, &w, &y})
                {
                    for(size_t i = 0; i < b->n; ++i)
                    {
                        b->set(i, u(rng));
                    }
                    b->up();
                }
                jitkcArgs_t* args = makeArgs(problemArgs(cs, xs, ws, ys), x.dev, w.dev, y.dev);
                for(const auto& knobs : vectors)
                {
                    auto kv = nlohmann::json::parse(knobs);
                    if(kv.at("dtype") != "f16")
                    {
                        continue;
                    }
                    const Compiled exact(ctx, kern, kv.dump(), target);
                    kv["fastnf"] = 1;
                    const Compiled fast(ctx, kern, kv.dump(), target);
                    if(exact.art == nullptr || fast.art == nullptr || !admits(exact, cs))
                    {
                        continue;
                    }
                    Timed te(exact, args);
                    Timed tf(fast, args);
                    timeLaunches(te, 3);
                    timeLaunches(tf, 3);
                    std::vector<double> ratios;
                    double tExact = 1e30;
                    double tFast = 1e30;
                    for(int round = 0; round < 9; ++round)
                    {
                        double a = 0;
                        double b = 0;
                        if(round % 2 == 0)
                        {
                            a = timeLaunches(te, 20);
                            b = timeLaunches(tf, 20);
                        }
                        else
                        {
                            b = timeLaunches(tf, 20);
                            a = timeLaunches(te, 20);
                        }
                        ratios.push_back(b / a);
                        tExact = std::min(tExact, a);
                        tFast = std::min(tFast, b);
                    }
                    std::sort(ratios.begin(), ratios.end());
                    const double median = ratios[ratios.size() / 2];
                    const std::string cls
                        = std::string(directionName(dir)) + " " + (nhwc ? "NHWC" : "NCHW");
                    byClass[cls].push_back(median);
                    bestExact = std::min(bestExact, tExact);
                    bestFast = std::min(bestFast, tFast);
                    std::printf(
                        "AB %s %-20s %-60s fast %.4f ms exact %.4f ms speedup %.3f [%.3f..%.3f]\n",
                        cls.c_str(),
                        cs.name,
                        shortLabel(knobs).c_str(),
                        tFast,
                        tExact,
                        median,
                        ratios.front(),
                        ratios.back());
                }
                jitkcArgsDestroy(args);
                std::printf("AB best %s %s %-24s %s\n",
                            directionName(dir),
                            nhwc ? "NHWC" : "NCHW",
                            cs.name,
                            bestExact < 1e29
                                ? ("fastest without check " + std::to_string(bestFast)
                                   + " ms, with check " + std::to_string(bestExact)
                                   + " ms, speedup " + std::to_string(bestFast / bestExact))
                                      .c_str()
                                : "no shipped config admits it");
            }
        }
        jitkcKernelDestroy(kern);
    }
    for(const auto& [cls, r] : byClass)
    {
        double logSum = 0;
        for(const double v : r)
        {
            logSum += std::log(v);
        }
        std::printf("AB geomean %s: speedup (without check / with check) %.4f over %zu configs, "
                    "min %.3f max %.3f\n",
                    cls.c_str(),
                    std::exp(logSum / static_cast<double>(r.size())),
                    r.size(),
                    *std::min_element(r.begin(), r.end()),
                    *std::max_element(r.begin(), r.end()));
    }
    return 0;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx942";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    if(argc > 3 && std::string(argv[3]) == "ab")
    {
        const int rc = runAb(ctx, root, target);
        jitkcContextDestroy(ctx);
        return rc;
    }
    int failures = 0;
    int runs = 0;
    for(const Direction dir : {Direction::FWD, Direction::BWD})
    {
        const std::string name = std::string("conv_depthwise_mfma_") + directionName(dir);
        const std::string desc = root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json";
        failures += runDescriptor(ctx, dir, desc, target, cases(), runs);
        failures += runNonFiniteDescriptor(ctx, dir, desc, target, runs);
        failures += runLarge(ctx, dir, desc, target, {true, false}, runs);
    }
    jitkcContextDestroy(ctx);
    std::printf("%d runs, %s\n", runs, failures != 0 ? "FAILED" : "ALL PASS");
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
