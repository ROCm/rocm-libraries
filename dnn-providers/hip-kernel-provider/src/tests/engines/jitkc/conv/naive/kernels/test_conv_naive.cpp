// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_naive_{fwd,bwd,wrw}: the naive convolution, forward, backward data and backward weights, against an f64
// CPU reference, through the C API JIT. Every case runs in every direction in f32, f16 and bf16: NCHW and NHWC, a
// sliced view (padded channel and batch strides), 1-D / 2-D / 3-D, groups and a depthwise multiplier, asymmetric
// padding with stride and dilation, convolution mode (reflected filter), output extent 1, and a long reduction.
// The reference scatters every (output, tap) product into the tensor the direction writes, a formulation
// independent of the kernels' gathers. The written tensor is poisoned first and must be written everywhere
// (backward data: also the dx elements no output reaches); a second launch must reproduce the bits. A last case
// per direction puts batch 1 of x and y past element 2^31 (64-bit offsets); it runs when the device has the
// memory.
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

using namespace jitkc_test;

namespace
{

using Dims3 = std::array<int64_t, 3>; // d, h, w (1-D and 2-D lead with extent 1)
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
    Dims3 in, filter, pre, post, stride, dil;
    Layout layout;
    bool flip;

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + pre[a] + post[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
};

/// Strides of a [n, c, d, h, w] tensor in @p layout, and the elements its storage spans.
Strides5 stridesFor(int64_t n, int64_t c, const Dims3& sp, Layout layout, int64_t& span)
{
    Strides5 s{};
    if(layout == Layout::NCHW)
    {
        s = {c * sp[0] * sp[1] * sp[2], sp[0] * sp[1] * sp[2], sp[1] * sp[2], sp[2], 1};
        span = n * s[0];
        return s;
    }
    const int64_t row = layout == Layout::VIEW ? c + 3 : c; // channel padding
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
    BWD,
    WRW
};

/// The value of @p fwd, @p bwd or @p wrw that belongs to direction @p d.
template <typename T>
T pick(Direction d, T fwd, T bwd, T wrw)
{
    switch(d)
    {
    case Direction::FWD:
        return fwd;
    case Direction::BWD:
        return bwd;
    case Direction::WRW:
        return wrw;
    }
    return fwd;
}

const char* directionName(Direction d)
{
    return pick<const char*>(d, "fwd", "bwd", "wrw");
}

/// The written tensor of @p dir in f64, in its logical order ([N,K,Z,P,Q] y, [N,C,D,H,W] dx or [K,C/G,T,R,S]
/// dw), from the device-rounded inputs: every (output position, input channel, tap) term scattered into the
/// element it belongs to (cross-correlation; convolution reflects the filter).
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
    const Dims3 written = pick(dir, out, cs.in, cs.filter);
    const int64_t lead0 = dir == Direction::WRW ? cs.k : cs.n;
    const int64_t lead1 = pick(dir, cs.k, cs.c, cpg);
    std::vector<double> result(
        static_cast<size_t>(lead0 * lead1 * written[0] * written[1] * written[2]));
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
                                const int64_t iz = oz * cs.stride[0] - cs.pre[0] + t * cs.dil[0];
                                for(int64_t r = 0; r < cs.filter[1]; ++r)
                                {
                                    const int64_t ih
                                        = op * cs.stride[1] - cs.pre[1] + r * cs.dil[1];
                                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                                    {
                                        const int64_t iw
                                            = oq * cs.stride[2] - cs.pre[2] + s * cs.dil[2];
                                        if(iz < 0 || iz >= cs.in[0] || ih < 0 || ih >= cs.in[1]
                                           || iw < 0 || iw >= cs.in[2])
                                        {
                                            continue;
                                        }
                                        const int64_t ft = cs.flip ? cs.filter[0] - 1 - t : t;
                                        const int64_t fr = cs.flip ? cs.filter[1] - 1 - r : r;
                                        const int64_t fs = cs.flip ? cs.filter[2] - 1 - s : s;
                                        const double xv = get(x, xs, n, cin, iz, ih, iw);
                                        const double wv = get(w, ws, k, c, ft, fr, fs);
                                        const double yv = get(y, ys, n, k, oz, op, oq);
                                        switch(dir)
                                        {
                                        case Direction::FWD:
                                            at(n, k, oz, op, oq) += xv * wv;
                                            break;
                                        case Direction::BWD:
                                            at(n, cin, iz, ih, iw) += yv * wv;
                                            break;
                                        case Direction::WRW:
                                            at(k, c, ft, fr, fs) += xv * yv;
                                            break;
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

struct Problem
{
    std::vector<std::pair<const char*, int64_t>> ints;
};

Problem problemArgs(const Case& cs, const Strides5& xs, const Strides5& ws, const Strides5& ys)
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
             {"pad_d", cs.pre[0]},
             {"pad_h", cs.pre[1]},
             {"pad_w", cs.pre[2]},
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
             {"flip", cs.flip ? 1 : 0}}};
}

/// Compiles the dtype's kernel once per test.
struct Kernel
{
    jitkcArtifact_t* art = nullptr;
    Kernel(jitkcContext_t* ctx,
           jitkcKernel_t* kern,
           const std::string& dt,
           const std::string& target)
    {
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(kern, &kn);
        jitkcKnobsSetEnum(kn, "dtype", dt.c_str(), nullptr);
        jitkcDiag_t* d = nullptr;
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = nullptr,
                                         .flags = 0};
        if(jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "compile %s: %s\n", dt.c_str(), jitkcDiagMessage(d));
            art = nullptr;
        }
        jitkcKnobsDestroy(kn);
    }
    ~Kernel()
    {
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
    }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    /// Checks the facts and applicability, then launches on the null stream and waits.
    bool run(const Problem& p, void* x, void* w, void* y) const
    {
        jitkcArgs_t* a = nullptr;
        jitkcArgsCreate(&a);
        jitkcArgsSetPtr(a, "x", x);
        jitkcArgsSetPtr(a, "w", w);
        jitkcArgsSetPtr(a, "y", y);
        for(const auto& [name, v] : p.ints)
        {
            jitkcArgsSetInt(a, name, v);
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
        HIP_OK(hipDeviceSynchronize());
        return ok;
    }
};

std::vector<Case> cases()
{
    const Dims3 one{1, 1, 1};
    const Dims3 zero{0, 0, 0};
    return {
        {.name = "nchw 2-D",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {1, 7, 6},
         .filter = {1, 3, 2},
         .pre = zero,
         .post = zero,
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW,
         .flip = false},
        {.name = "nhwc 2-D padded",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {1, 7, 6},
         .filter = {1, 3, 2},
         .pre = {0, 1, 1},
         .post = {0, 1, 1},
         .stride = one,
         .dil = one,
         .layout = Layout::NHWC,
         .flip = false},
        {.name = "1-D stride 2 dilation 2",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {1, 1, 11},
         .filter = {1, 1, 3},
         .pre = {0, 0, 1},
         .post = {0, 0, 2},
         .stride = {1, 1, 2},
         .dil = {1, 1, 2},
         .layout = Layout::NCHW,
         .flip = false},
        {.name = "3-D channels-last mixed",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {4, 5, 6},
         .filter = {2, 3, 2},
         .pre = {0, 1, 1},
         .post = {1, 1, 0},
         .stride = {1, 2, 1},
         .dil = {1, 1, 2},
         .layout = Layout::NHWC,
         .flip = false},
        {.name = "grouped 3",
         .n = 2,
         .c = 6,
         .k = 9,
         .g = 3,
         .in = {1, 7, 6},
         .filter = {1, 3, 2},
         .pre = {0, 1, 0},
         .post = {0, 1, 0},
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW,
         .flip = false},
        {.name = "depthwise multiplier 2",
         .n = 2,
         .c = 5,
         .k = 10,
         .g = 5,
         .in = {1, 8, 9},
         .filter = {1, 3, 3},
         .pre = {0, 1, 1},
         .post = {0, 1, 1},
         .stride = one,
         .dil = one,
         .layout = Layout::NHWC,
         .flip = false},
        {.name = "asymmetric pad, stride, dilation",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {1, 12, 11},
         .filter = {1, 3, 3},
         .pre = {0, 2, 0},
         .post = {0, 1, 3},
         .stride = {1, 2, 3},
         .dil = {1, 2, 1},
         .layout = Layout::NCHW,
         .flip = false},
        {.name = "convolution mode",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {1, 7, 6},
         .filter = {1, 3, 2},
         .pre = {0, 1, 1},
         .post = {0, 0, 1},
         .stride = {1, 2, 1},
         .dil = one,
         .layout = Layout::NCHW,
         .flip = true},
        {.name = "stride 2 output 1",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {1, 4, 4},
         .filter = {1, 3, 3},
         .pre = zero,
         .post = zero,
         .stride = {1, 2, 2},
         .dil = one,
         .layout = Layout::NHWC,
         .flip = false},
        {.name = "3-D stride 2 output 1 deep",
         .n = 2,
         .c = 4,
         .k = 6,
         .g = 1,
         .in = {3, 6, 5},
         .filter = {3, 3, 3},
         .pre = {0, 1, 1},
         .post = {0, 1, 1},
         .stride = {2, 2, 2},
         .dil = one,
         .layout = Layout::NCHW,
         .flip = false},
        {.name = "sliced view, grouped, 3-D flipped",
         .n = 3,
         .c = 8,
         .k = 4,
         .g = 2,
         .in = {3, 5, 7},
         .filter = {2, 2, 3},
         .pre = {1, 0, 1},
         .post = {0, 1, 1},
         .stride = {1, 1, 2},
         .dil = {1, 2, 1},
         .layout = Layout::VIEW,
         .flip = true},
        // Backward weights sums 8 x 1024 output positions a dw element: 32 terms a lane, then the tree.
        {.name = "long reduction 1-D",
         .n = 8,
         .c = 16,
         .k = 16,
         .g = 1,
         .in = {1, 1, 1024},
         .filter = {1, 1, 3},
         .pre = {0, 0, 1},
         .post = {0, 0, 1},
         .stride = one,
         .dil = one,
         .layout = Layout::NCHW,
         .flip = false},
    };
}

/// The reduction length behind one written element (the tolerance scales with it).
long reductionOf(Direction dir, const Case& cs)
{
    const Dims3 o = cs.out();
    const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
    switch(dir)
    {
    case Direction::FWD:
        return static_cast<long>((cs.c / cs.g) * taps);
    case Direction::BWD:
        return static_cast<long>((cs.k / cs.g) * taps);
    case Direction::WRW:
        return static_cast<long>(cs.n * o[0] * o[1] * o[2]);
    }
    return 1;
}

/// Max error over the written tensor's logical elements, relative to max(1, |ref|); NaN is infinite.
double maxError(Direction dir,
                const Case& cs,
                const Buf& got,
                const Strides5& st,
                const std::vector<double>& ref)
{
    const Dims3 o = cs.out();
    const Dims3 sp = pick(dir, o, cs.in, cs.filter);
    const int64_t a0 = dir == Direction::WRW ? cs.k : cs.n;
    const int64_t a1 = pick(dir, cs.k, cs.c, cs.c / cs.g);
    double err = 0;
    size_t i = 0;
    for(int64_t a = 0; a < a0; ++a)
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
                        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
                        ++i;
                        err = std::isnan(e) ? INFINITY : std::max(err, e);
                    }
                }
            }
        }
    }
    return err;
}

int runCase(Direction dir,
            const Kernel& kernel,
            const Case& cs,
            const std::string& dt,
            const std::string& desc)
{
    const Dims3 o = cs.out();
    int64_t xSpan = 0;
    int64_t wSpan = 0;
    int64_t ySpan = 0;
    const Strides5 xs = stridesFor(cs.n, cs.c, cs.in, cs.layout, xSpan);
    const Strides5 ws = stridesFor(cs.k, cs.c / cs.g, cs.filter, cs.layout, wSpan);
    const Strides5 ys = stridesFor(cs.n, cs.k, o, cs.layout, ySpan);

    Buf x(dt, static_cast<size_t>(xSpan));
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf y(dt, static_cast<size_t>(ySpan));
    Buf* written = pick(dir, &y, &x, &w);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&x, &w, &y})
    {
        if(b == written)
        {
            continue;
        }
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
        b->up();
    }
    HIP_OK(hipMemset(
        written->dev, 0x7f, written->host.size())); // poison: every element must be written

    const Problem p = problemArgs(cs, xs, ws, ys);
    if(!kernel.run(p, x.dev, w.dev, y.dev))
    {
        std::printf(
            "%s %-4s %-36s FAIL (check / launch)\n", directionName(dir), dt.c_str(), cs.name);
        return 1;
    }
    written->down();
    const std::vector<uint8_t> first = written->host;
    if(!kernel.run(p, x.dev, w.dev, y.dev))
    {
        return 1;
    }
    written->down();
    const bool repeatable = first == written->host;

    const std::vector<double> ref = reference(dir, cs, x, xs, w, ws, y, ys);
    const Strides5 wst = pick(dir, ys, xs, ws);
    const double err = maxError(dir, cs, *written, wst, ref);
    const bool ok
        = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, reductionOf(dir, cs))).ok(err)
          && repeatable;
    std::printf("%s %-4s %-36s max err %.2e %s%s\n",
                directionName(dir),
                dt.c_str(),
                cs.name,
                err,
                repeatable ? "" : "NOT REPEATABLE ",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// Batch 1 of x and y starts past element 2^31: the offsets need 64 bits. Only the touched
/// elements are uploaded; the rest of each buffer is never read.
int runLargeOffsets(Direction dir,
                    const Kernel& kernel,
                    const std::string& dt,
                    const std::string& desc)
{
    const Case cs{.name = "x, y offsets past 2^31",
                  .n = 2,
                  .c = 3,
                  .k = 2,
                  .g = 1,
                  .in = {1, 5, 5},
                  .filter = {1, 3, 3},
                  .pre = {0, 1, 1},
                  .post = {0, 1, 1},
                  .stride = {1, 1, 1},
                  .dil = {1, 1, 1},
                  .layout = Layout::NCHW,
                  .flip = false};
    const Dims3 o = cs.out();
    int64_t xSpan = 0;
    int64_t wSpan = 0;
    int64_t ySpan = 0;
    Strides5 xs = stridesFor(cs.n, cs.c, cs.in, cs.layout, xSpan);
    const Strides5 ws = stridesFor(cs.k, cs.c, cs.filter, cs.layout, wSpan);
    Strides5 ys = stridesFor(cs.n, cs.k, o, cs.layout, ySpan);
    const int64_t xBatch = cs.c * xs[1];
    const int64_t yBatch = cs.k * ys[1];
    const int64_t past = (int64_t{1} << 31) + 256;
    xs[0] = past;
    ys[0] = past + 512;
    const int64_t xElems = xs[0] + xBatch;
    const int64_t yElems = ys[0] + yBatch;
    const auto esz = static_cast<int64_t>(dt == "f32" ? 4 : 2);

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>((xElems + yElems) * esz) + (size_t{1} << 30);
    if(freeBytes < need)
    {
        std::printf("%s %-4s %-36s skipped (needs %zu MiB of device memory)\n",
                    directionName(dir),
                    dt.c_str(),
                    cs.name,
                    need >> 20);
        return 0;
    }

    // Host copies hold only batch 0 and batch 1 of x and y; Buf would mirror the whole span.
    Buf xh(dt, static_cast<size_t>(2 * xBatch));
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf yh(dt, static_cast<size_t>(2 * yBatch));
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&xh, &w, &yh})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    if(dir == Direction::WRW)
    {
        HIP_OK(hipMemset(w.dev, 0x7f, w.host.size()));
    }
    else
    {
        w.up();
    }
    void* xd = nullptr;
    void* yd = nullptr;
    HIP_OK(hipMalloc(&xd, static_cast<size_t>(xElems * esz)));
    HIP_OK(hipMalloc(&yd, static_cast<size_t>(yElems * esz)));
    auto* xb = static_cast<uint8_t*>(xd);
    auto* yb = static_cast<uint8_t*>(yd);
    // Moves both batches of a compact host copy to (or from) their places in a device buffer.
    const auto batches = [&](uint8_t* dev, Buf& host, int64_t batch, int64_t stride, bool up) {
        for(int64_t b = 0; b < 2; ++b)
        {
            uint8_t* d = dev + b * stride * esz;
            uint8_t* h = host.host.data() + b * batch * esz;
            const auto bytes = static_cast<size_t>(batch * esz);
            if(up)
            {
                HIP_OK(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice));
            }
            else
            {
                HIP_OK(hipMemcpy(h, d, bytes, hipMemcpyDeviceToHost));
            }
        }
    };
    if(dir == Direction::BWD)
    {
        HIP_OK(hipMemset(xb, 0x7f, static_cast<size_t>(xBatch * esz)));
        HIP_OK(hipMemset(xb + xs[0] * esz, 0x7f, static_cast<size_t>(xBatch * esz)));
    }
    else
    {
        batches(xb, xh, xBatch, xs[0], true);
    }
    if(dir == Direction::FWD)
    {
        HIP_OK(hipMemset(yb, 0x7f, static_cast<size_t>(yBatch * esz)));
        HIP_OK(hipMemset(yb + ys[0] * esz, 0x7f, static_cast<size_t>(yBatch * esz)));
    }
    else
    {
        batches(yb, yh, yBatch, ys[0], true);
    }

    const bool ran = kernel.run(problemArgs(cs, xs, ws, ys), xd, w.dev, yd);
    if(dir == Direction::FWD)
    {
        batches(yb, yh, yBatch, ys[0], false);
    }
    else if(dir == Direction::BWD)
    {
        batches(xb, xh, xBatch, xs[0], false);
    }
    else
    {
        w.down();
    }
    (void)hipFree(xd);
    (void)hipFree(yd);
    if(!ran)
    {
        std::printf(
            "%s %-4s %-36s FAIL (check / launch)\n", directionName(dir), dt.c_str(), cs.name);
        return 1;
    }

    // The reference on the compact host copies (batch strides xBatch / yBatch). The written copy was
    // overwritten by the result, so the reference reads its inputs from a copy taken before.
    Strides5 xsHost = xs;
    xsHost[0] = xBatch;
    Strides5 ysHost = ys;
    ysHost[0] = yBatch;
    std::mt19937 rng2(9);
    Buf xr(dt, xh.n);
    Buf wr(dt, w.n);
    Buf yr(dt, yh.n);
    for(Buf* b : {&xr, &wr, &yr})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng2));
        }
    }
    const std::vector<double> ref = reference(dir, cs, xr, xsHost, wr, ws, yr, ysHost);
    const Buf& got = *pick<const Buf*>(dir, &yh, &xh, &w);
    const Strides5 gst = pick(dir, ysHost, xsHost, ws);
    const double err = maxError(dir, cs, got, gst, ref);
    const bool ok
        = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, reductionOf(dir, cs))).ok(err);
    std::printf("%s %-4s %-36s max err %.2e %s\n",
                directionName(dir),
                dt.c_str(),
                cs.name,
                err,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_conv_naive");
    int failures = 0;
    int runs = 0;
    for(const Direction dir : {Direction::FWD, Direction::BWD, Direction::WRW})
    {
        std::string name = "conv_naive_";
        name += directionName(dir);
        std::string desc = root;
        desc.append("/naive/kernels/").append(name).append("/").append(name).append(".jitkcd.json");
        jitkcKernel_t* kern = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
            ++failures;
            continue;
        }
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            const Kernel kernel(ctx, kern, dt, target);
            if(kernel.art == nullptr)
            {
                ++failures;
                continue;
            }
            for(const Case& cs : cases())
            {
                failures += runCase(dir, kernel, cs, dt, desc);
                ++runs;
            }
            failures += runLargeOffsets(dir, kernel, dt, desc);
            ++runs;
        }
        jitkcKernelDestroy(kern);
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
