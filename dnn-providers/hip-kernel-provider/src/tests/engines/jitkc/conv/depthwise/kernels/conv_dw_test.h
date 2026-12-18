// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared harness of the depthwise convolution kernel tests (conv_depthwise_*): problems, packed
// layouts, an f64 CPU reference for the three directions, the descriptor's shipped catalog, and a
// runner that runs every shipped knob vector on every case it admits through the C API JIT.
//
// The reference scatters every (output, tap) product into the tensor the direction writes, a
// formulation independent of the kernels' gathers. The written tensor is poisoned first and must be
// written everywhere; a second launch must reproduce the bits. Every shipped vector must run at least
// one case.
#pragma once

#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace jitkc_test::dw
{

using Dims3 = std::array<int64_t, 3>; // d, h, w (1-D and 2-D lead with extent 1)
using Strides5 = std::array<int64_t, 5>; // n, c, d, h, w

enum class Direction
{
    FWD,
    BWD,
    WRW
};

inline const char* directionName(Direction d)
{
    return d == Direction::FWD ? "fwd" : d == Direction::BWD ? "bwd" : "wrw";
}

/// One depthwise problem: groups == C, K = mult * C (mult 1 except for backward weights' multiplier).
struct Case
{
    const char* name;
    int64_t n, c;
    Dims3 in, filter, pre, post, stride, dil;
    bool nhwc;
    bool flip;
    int64_t mult = 1;

    int64_t k() const
    {
        return c * mult;
    }
    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + pre[a] + post[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
    bool threeD() const
    {
        return in[0] > 1 || filter[0] > 1 || out()[0] > 1;
    }
};

/// Packed strides of a [n, c, d, h, w] tensor, channels-last or channels-first.
inline Strides5 packed(int64_t c, const Dims3& sp, bool nhwc)
{
    if(nhwc)
    {
        return {sp[0] * sp[1] * sp[2] * c, 1, sp[1] * sp[2] * c, sp[2] * c, c};
    }
    return {c * sp[0] * sp[1] * sp[2], sp[0] * sp[1] * sp[2], sp[1] * sp[2], sp[2], 1};
}

/// The filter [K, 1, T, R, S], packed.
inline Strides5 filterStrides(const Dims3& f)
{
    const int64_t taps = f[0] * f[1] * f[2];
    return {taps, taps, f[1] * f[2], f[2], 1};
}

inline int64_t offset(const Strides5& s, int64_t a, int64_t b, int64_t d, int64_t h, int64_t w)
{
    return a * s[0] + b * s[1] + d * s[2] + h * s[3] + w * s[4];
}

/// The written tensor of @p dir in f64, in logical order ([N,K,Z,P,Q] y, [N,C,D,H,W] dx or [K,1,T,R,S] dw).
/// Non-finite values follow PyTorch's outputs (torch f64 on the same inputs): forward and backward weights
/// multiply the padding as zeros, backward data sums the existing dy only.
inline std::vector<double> reference(Direction dir,
                                     const Case& cs,
                                     const Buf& x,
                                     const Strides5& xs,
                                     const Buf& w,
                                     const Strides5& ws,
                                     const Buf& y,
                                     const Strides5& ys)
{
    const Dims3 out = cs.out();
    const Dims3 written = dir == Direction::FWD ? out : dir == Direction::BWD ? cs.in : cs.filter;
    const int64_t lead0 = dir == Direction::WRW ? cs.k() : cs.n;
    const int64_t lead1 = dir == Direction::FWD ? cs.k() : dir == Direction::BWD ? cs.c : 1;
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
        for(int64_t k = 0; k < cs.k(); ++k)
        {
            const int64_t cin = k / cs.mult;
            for(int64_t oz = 0; oz < out[0]; ++oz)
            {
                for(int64_t op = 0; op < out[1]; ++op)
                {
                    for(int64_t oq = 0; oq < out[2]; ++oq)
                    {
                        for(int64_t t = 0; t < cs.filter[0]; ++t)
                        {
                            const int64_t iz = oz * cs.stride[0] - cs.pre[0] + t * cs.dil[0];
                            for(int64_t r = 0; r < cs.filter[1]; ++r)
                            {
                                const int64_t ih = op * cs.stride[1] - cs.pre[1] + r * cs.dil[1];
                                for(int64_t s = 0; s < cs.filter[2]; ++s)
                                {
                                    const int64_t iw
                                        = oq * cs.stride[2] - cs.pre[2] + s * cs.dil[2];
                                    const int64_t ft = cs.flip ? cs.filter[0] - 1 - t : t;
                                    const int64_t fr = cs.flip ? cs.filter[1] - 1 - r : r;
                                    const int64_t fs = cs.flip ? cs.filter[2] - 1 - s : s;
                                    if(iz < 0 || iz >= cs.in[0] || ih < 0 || ih >= cs.in[1]
                                       || iw < 0 || iw >= cs.in[2])
                                    {
                                        // PyTorch's own outputs (torch f64, checked per direction):
                                        // forward and backward weights multiply the padding as
                                        // zeros (0 x inf is NaN); backward data sums existing dy
                                        // only.
                                        if(dir == Direction::FWD)
                                        {
                                            at(n, k, oz, op, oq)
                                                += 0.0 * get(w, ws, k, 0, ft, fr, fs);
                                        }
                                        else if(dir == Direction::WRW)
                                        {
                                            at(k, 0, ft, fr, fs)
                                                += 0.0 * get(y, ys, n, k, oz, op, oq);
                                        }
                                        continue;
                                    }
                                    if(dir == Direction::FWD)
                                    {
                                        at(n, k, oz, op, oq) += get(x, xs, n, cin, iz, ih, iw)
                                                                * get(w, ws, k, 0, ft, fr, fs);
                                    }
                                    else if(dir == Direction::BWD)
                                    {
                                        at(n, cin, iz, ih, iw) += get(y, ys, n, k, oz, op, oq)
                                                                  * get(w, ws, k, 0, ft, fr, fs);
                                    }
                                    else
                                    {
                                        at(k, 0, ft, fr, fs) += get(x, xs, n, cin, iz, ih, iw)
                                                                * get(y, ys, n, k, oz, op, oq);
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

/// Every runtime name a depthwise kernel may declare (kernels take the subset they declare).
inline std::vector<std::pair<std::string, int64_t>>
    problemArgs(const Case& cs, const Strides5& xs, const Strides5& ws, const Strides5& ys)
{
    const Dims3 o = cs.out();
    std::vector<std::pair<std::string, int64_t>> a{{"N", cs.n},
                                                   {"C", cs.c},
                                                   {"K", cs.k()},
                                                   {"G", cs.c},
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
                                                   {"flip", cs.flip ? 1 : 0}};
    const std::array<const char*, 5> xn{"x_sn", "x_sc", "x_sd", "x_sh", "x_sw"};
    const std::array<const char*, 5> wn{"w_sk", "w_sc", "w_sd", "w_sh", "w_sw"};
    const std::array<const char*, 5> yn{"y_sn", "y_sk", "y_sz", "y_sp", "y_sq"};
    for(size_t i = 0; i < 5; ++i)
    {
        a.emplace_back(xn[i], xs[i]);
        a.emplace_back(wn[i], ws[i]);
        a.emplace_back(yn[i], ys[i]);
    }
    return a;
}

/// The shipped knob vectors of a descriptor: every hipdnn.catalog entry's product (an unnamed enum knob
/// over its domain, any other unnamed knob at 0: the depthwise descriptors pin unused knobs to 0 in their
/// constraints) that passes the constraints on @p target. Each vector is a JSON object text.
inline std::vector<std::string>
    shippedVectors(const std::string& desc, const jitkcKernel_t* kern, const std::string& target)
{
    std::ifstream f(desc);
    const nlohmann::json d = nlohmann::json::parse(f);
    std::vector<std::string> out;
    for(const auto& entry : d.at("hipdnn").at("catalog"))
    {
        std::vector<std::vector<std::pair<std::string, nlohmann::json>>> axes;
        for(const auto& k : d.at("knobs"))
        {
            const std::string n = k.at("name");
            std::vector<std::pair<std::string, nlohmann::json>> vals;
            if(entry.contains(n))
            {
                const auto& v = entry.at(n);
                if(v.is_array())
                {
                    for(const auto& e : v)
                    {
                        vals.emplace_back(n, e);
                    }
                }
                else
                {
                    vals.emplace_back(n, v);
                }
            }
            else if(k.value("type", "int") == "enum")
            {
                for(const auto& e : k.at("values"))
                {
                    vals.emplace_back(n, e);
                }
            }
            else
            {
                vals.emplace_back(n, 0);
            }
            axes.push_back(vals);
        }
        std::vector<size_t> idx(axes.size(), 0);
        for(bool more = true; more;)
        {
            nlohmann::json kv = nlohmann::json::object();
            for(size_t i = 0; i < axes.size(); ++i)
            {
                kv[axes[i][idx[i]].first] = axes[i][idx[i]].second;
            }
            jitkcKnobs_t* kn = nullptr;
            jitkcKnobsCreate(kern, &kn);
            const std::string text = kv.dump();
            if(jitkcKnobsSetJson(kn, text.c_str(), nullptr) == JITKC_STATUS_SUCCESS
               && jitkcCheck(kern, kn, target.c_str(), nullptr) == JITKC_STATUS_SUCCESS
               && std::find(out.begin(), out.end(), text) == out.end())
            {
                out.push_back(text);
            }
            jitkcKnobsDestroy(kn);
            more = false;
            for(size_t i = 0; i < axes.size() && !more; ++i)
            {
                if(++idx[i] < axes[i].size())
                {
                    more = true;
                }
                else
                {
                    idx[i] = 0;
                }
            }
        }
    }
    return out;
}

/// A compiled knob vector (with @p fusion, a jitkc.fusion/v0 request, when set).
struct Compiled
{
    jitkcArtifact_t* art = nullptr;
    std::string err;
    Compiled(jitkcContext_t* ctx,
             const jitkcKernel_t* kern,
             const std::string& knobs,
             const std::string& target,
             const char* fusion = nullptr)
    {
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(kern, &kn);
        jitkcDiag_t* d = nullptr;
        jitkcKnobsSetJson(kn, knobs.c_str(), nullptr);
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = fusion,
                                         .flags = 0};
        if(jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d) != JITKC_STATUS_SUCCESS)
        {
            err = jitkcDiagMessage(d);
            art = nullptr;
        }
        jitkcKnobsDestroy(kn);
    }
    ~Compiled()
    {
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
    }
    Compiled(const Compiled&) = delete;
    Compiled& operator=(const Compiled&) = delete;
};

inline jitkcArgs_t*
    makeArgs(const std::vector<std::pair<std::string, int64_t>>& ints, void* x, void* w, void* y)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "x", x);
    jitkcArgsSetPtr(a, "w", w);
    jitkcArgsSetPtr(a, "y", y);
    for(const auto& [name, v] : ints)
    {
        jitkcArgsSetInt(a, name.c_str(), v);
    }
    return a;
}

/// Whether the compiled vector admits the case (facts and applicability), without a launch. @p fused: the vector
/// was compiled with fusedRequest, whose params are bound too (a missing one fails the check).
inline bool admits(const Compiled& k, const Case& cs, bool fused = false)
{
    const Dims3 o = cs.out();
    const Strides5 xs = packed(cs.c, cs.in, cs.nhwc);
    const Strides5 ys = packed(cs.k(), o, cs.nhwc);
    const Strides5 ws = filterStrides(cs.filter);
    jitkcArgs_t* a = makeArgs(problemArgs(cs, xs, ws, ys), nullptr, nullptr, nullptr);
    if(fused)
    {
        jitkcArgsSetPtr(a, "bias", nullptr);
        jitkcArgsSetPtr(a, "res", nullptr);
        jitkcArgsSetInt(a, "rs_n", ys[0]);
        jitkcArgsSetInt(a, "rs_k", ys[1]);
        jitkcArgsSetInt(a, "rs_p", ys[3]);
        jitkcArgsSetInt(a, "rs_q", ys[4]);
    }
    const bool ok = jitkcArtifactCheckArgs(k.art, a, nullptr) == JITKC_STATUS_SUCCESS;
    jitkcArgsDestroy(a);
    return ok;
}

/// The reduction length behind one written element (the tolerance scales with it).
inline long reductionOf(Direction dir, const Case& cs)
{
    const Dims3 o = cs.out();
    const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
    if(dir == Direction::WRW)
    {
        return static_cast<long>(cs.n * o[0] * o[1] * o[2]);
    }
    return static_cast<long>(dir == Direction::BWD ? taps * cs.mult : taps);
}

/// Special values (PyTorch semantics twins): +inf and NaN in the first input, -inf in the second, at fixed
/// offsets (the perf harness's pattern). Inputs: fwd x, w; bwd dy, w; wrw x, dy.
inline void plantSpecials(Buf& a, Buf& b)
{
    a.set(0, INFINITY);
    a.set(a.n / 3, NAN);
    b.set((2 * b.n) / 3, -INFINITY);
}

/// The class of a value: 0 finite, 1 NaN, 2 +inf, 3 -inf.
inline int valueClass(double v)
{
    return std::isnan(v) ? 1 : std::isinf(v) ? (v > 0 ? 2 : 3) : 0;
}

/// Runs one admitted case: poisoned output, launch twice (bitwise repeat), f64 reference. 0 when it passes.
/// special: the inputs carry +inf / NaN / -inf (plantSpecials) and every output must have the reference's class
/// (PyTorch's outputs: forward and backward weights multiply the padding as zeros, backward data sums existing dy
/// only), finite outputs within the tolerance.
inline int runCase(Direction dir,
                   const Compiled& k,
                   const Case& cs,
                   const std::string& dt,
                   const std::string& desc,
                   const std::string& label,
                   bool special = false)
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
    Buf* written = dir == Direction::FWD ? &y : dir == Direction::BWD ? &x : &w;
    std::mt19937 rng(11);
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
    }
    if(special)
    {
        Buf& first = dir == Direction::BWD ? y : x;
        Buf& second = dir == Direction::WRW ? y : w;
        plantSpecials(first, second);
    }
    for(Buf* b : {&x, &w, &y})
    {
        if(b != written)
        {
            b->up();
        }
    }
    HIP_OK(hipMemset(written->dev, 0x7f, written->host.size()));
    const auto ints = problemArgs(cs, xs, ws, ys);
    const auto launch = [&]() {
        jitkcArgs_t* a = makeArgs(ints, x.dev, w.dev, y.dev);
        jitkcDiag_t* d = nullptr;
        const bool ok = jitkcLaunch(k.art, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
        if(!ok)
        {
            std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
        }
        jitkcArgsDestroy(a);
        HIP_OK(hipDeviceSynchronize());
        return ok;
    };
    if(!launch())
    {
        std::printf("%s %-4s %-60s %-34s FAIL (launch)\n",
                    directionName(dir),
                    dt.c_str(),
                    label.c_str(),
                    cs.name);
        return 1;
    }
    written->down();
    const std::vector<uint8_t> first = written->host;
    if(!launch())
    {
        return 1;
    }
    written->down();
    const bool repeatable = first == written->host;
    const std::vector<double> ref = reference(dir, cs, x, xs, w, ws, y, ys);
    const Dims3 sp = dir == Direction::FWD ? o : dir == Direction::BWD ? cs.in : cs.filter;
    const Strides5 st = dir == Direction::FWD ? ys : dir == Direction::BWD ? xs : ws;
    const int64_t a0 = dir == Direction::WRW ? cs.k() : cs.n;
    const int64_t a1 = dir == Direction::FWD ? cs.k() : dir == Direction::BWD ? cs.c : 1;
    double err = 0;
    size_t i = 0;
    int64_t classMismatches = 0;
    for(int64_t a = 0; a < a0; ++a)
    {
        for(int64_t b = 0; b < a1; ++b)
        {
            for(int64_t dd = 0; dd < sp[0]; ++dd)
            {
                for(int64_t hh = 0; hh < sp[1]; ++hh)
                {
                    for(int64_t ww = 0; ww < sp[2]; ++ww)
                    {
                        const double v
                            = written->get(static_cast<size_t>(offset(st, a, b, dd, hh, ww)));
                        if(valueClass(v) != valueClass(ref[i]))
                        {
                            ++classMismatches;
                        }
                        if(valueClass(ref[i]) != 0)
                        {
                            ++i;
                            continue;
                        }
                        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
                        ++i;
                        err = std::isnan(e) ? INFINITY : std::max(err, e);
                    }
                }
            }
        }
    }
    const bool ok
        = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, reductionOf(dir, cs))).ok(err)
          && repeatable && classMismatches == 0;
    if(!ok)
    {
        std::printf("%s %-4s %-60s %-34s%s max err %.2e, %lld non-finite class mismatches %s%s\n",
                    directionName(dir),
                    dt.c_str(),
                    label.c_str(),
                    cs.name,
                    special ? " [specials]" : "",
                    err,
                    static_cast<long long>(classMismatches),
                    repeatable ? "" : "NOT REPEATABLE ",
                    "FAIL");
    }
    return ok ? 0 : 1;
}

/// The knob vector without the zero-valued and dtype fields, for messages.
inline std::string shortLabel(const std::string& knobs)
{
    const nlohmann::json kv = nlohmann::json::parse(knobs);
    std::string s;
    for(auto it = kv.begin(); it != kv.end(); ++it)
    {
        if(it.key() == "dtype" || (it.value().is_number() && it.value().get<int64_t>() == 0))
        {
            continue;
        }
        s += (s.empty() ? "" : " ") + it.key() + "="
             + (it.value().is_string() ? it.value().get<std::string>() : it.value().dump());
    }
    return s;
}

inline Case c2(const char* name,
               int64_t n,
               int64_t c,
               int64_t h,
               int64_t w,
               int64_t r,
               int64_t s,
               std::array<int64_t, 2> pre,
               std::array<int64_t, 2> post,
               std::array<int64_t, 2> st,
               std::array<int64_t, 2> dil,
               bool nhwc,
               bool flip)
{
    return Case{.name = name,
                .n = n,
                .c = c,
                .in = {1, h, w},
                .filter = {1, r, s},
                .pre = {0, pre[0], pre[1]},
                .post = {0, post[0], post[1]},
                .stride = {1, st[0], st[1]},
                .dil = {1, dil[0], dil[1]},
                .nhwc = nhwc,
                .flip = flip};
}

/// Past 2^31 bytes: x and y f16 of 2 x 64 x 2900 x 2900 (2.15 GB each), 3x3 stride 1 pad 1, in each of
/// @p layouts (true: channels-last), checked at sampled outputs (the first and last rows, and
/// pseudo-random points), with every shipped f16 vector that admits it. Skipped without the memory.
inline int runLarge(jitkcContext_t* ctx,
                    Direction dir,
                    const std::string& desc,
                    const std::string& target,
                    const std::vector<bool>& layouts,
                    int& runs)
{
    const bool fwd = dir == Direction::FWD;
    int failures = 0;
    for(const bool nhwc : layouts)
    {
        const Case cs = c2(nhwc ? "nhwc past 2^31 bytes" : "nchw past 2^31 bytes",
                           2,
                           64,
                           2900,
                           2900,
                           3,
                           3,
                           {1, 1},
                           {1, 1},
                           {1, 1},
                           {1, 1},
                           nhwc,
                           false);
        const size_t elems = static_cast<size_t>(cs.n * cs.c * cs.in[1] * cs.in[2]);
        size_t freeBytes = 0;
        size_t totalBytes = 0;
        HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
        if(freeBytes < 2 * elems * 2 + (size_t{1} << 30))
        {
            std::printf("%s past 2^31 bytes: skipped (needs %zu MiB of device memory)\n",
                        directionName(dir),
                        (2 * elems * 2) >> 20);
            return 0;
        }
        jitkcKernel_t* kern = nullptr;
        if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, nullptr) != JITKC_STATUS_SUCCESS)
        {
            return 1;
        }
        const Strides5 st = packed(cs.c, cs.in, nhwc);
        const Strides5 ws = filterStrides(cs.filter);
        std::vector<uint16_t> in(elems);
        uint32_t s = 12345;
        for(auto& v : in)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            v = toBits(static_cast<float>(static_cast<int>(s % 2001) - 1000) / 1000.f, "f16");
        }
        std::vector<uint16_t> wt(static_cast<size_t>(cs.c * 9));
        for(size_t i = 0; i < wt.size(); ++i)
        {
            wt[i] = toBits(static_cast<float>(static_cast<int>((i * 37) % 17) - 8) / 8.f, "f16");
        }
        void* src = nullptr;
        void* dst = nullptr;
        void* wd = nullptr;
        HIP_OK(hipMalloc(&src, elems * 2));
        HIP_OK(hipMalloc(&dst, elems * 2));
        HIP_OK(hipMalloc(&wd, wt.size() * 2));
        HIP_OK(hipMemcpy(src, in.data(), elems * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(wd, wt.data(), wt.size() * 2, hipMemcpyHostToDevice));
        // fwd: x = src, y = dst; bwd: y (dy) = src, x (dx) = dst. Same extents (3x3, pad 1, stride 1).
        void* xp = fwd ? src : dst;
        void* yp = fwd ? dst : src;
        std::vector<int64_t> samples;
        for(int64_t q = 0; q < cs.in[2]; ++q)
        {
            samples.push_back(q);
            samples.push_back(static_cast<int64_t>((cs.n * cs.in[1] - 1) * cs.in[2] + q));
        }
        for(int64_t i = 0; i < 4096; ++i)
        {
            samples.push_back((i * 2654435761LL) % (cs.n * cs.in[1] * cs.in[2]));
        }
        std::vector<uint16_t> res(elems);
        for(const auto& knobs : shippedVectors(desc, kern, target))
        {
            const auto kv = nlohmann::json::parse(knobs);
            if(kv.at("dtype") != "f16")
            {
                continue;
            }
            const Compiled k(ctx, kern, knobs, target);
            if(k.art == nullptr || !admits(k, cs))
            {
                continue;
            }
            HIP_OK(hipMemset(dst, 0x7f, elems * 2));
            jitkcArgs_t* a = makeArgs(problemArgs(cs, st, ws, st), xp, wd, yp);
            const bool ok = jitkcLaunch(k.art, a, nullptr, nullptr) == JITKC_STATUS_SUCCESS;
            jitkcArgsDestroy(a);
            HIP_OK(hipDeviceSynchronize());
            HIP_OK(hipMemcpy(res.data(), dst, elems * 2, hipMemcpyDeviceToHost));
            double err = 0;
            for(const int64_t px : samples)
            {
                const int64_t q = px % cs.in[2];
                const int64_t p = (px / cs.in[2]) % cs.in[1];
                const int64_t n = px / (cs.in[2] * cs.in[1]);
                for(int64_t c = 0; c < cs.c; ++c)
                {
                    const uint16_t got = res[static_cast<size_t>(offset(st, n, c, 0, p, q))];
                    double ref = 0;
                    for(int64_t r = 0; r < 3; ++r)
                    {
                        for(int64_t t = 0; t < 3; ++t)
                        {
                            // fwd: x[p - 1 + r][q - 1 + t] * w[r][t]; bwd (stride 1): dy[p + 1 - r][q + 1 - t] * w[r][t].
                            const int64_t ih = fwd ? p - 1 + r : p + 1 - r;
                            const int64_t iw = fwd ? q - 1 + t : q + 1 - t;
                            if(ih < 0 || ih >= cs.in[1] || iw < 0 || iw >= cs.in[2])
                            {
                                continue;
                            }
                            ref += static_cast<double>(fromBits(
                                       in[static_cast<size_t>(offset(st, n, c, 0, ih, iw))], "f16"))
                                   * fromBits(wt[static_cast<size_t>(c * 9 + r * 3 + t)], "f16");
                        }
                    }
                    const double e
                        = std::fabs(fromBits(got, "f16") - ref) / std::max(1.0, std::fabs(ref));
                    err = std::isnan(e) ? INFINITY : std::max(err, e);
                }
            }
            const bool pass
                = ok && policy::ErrorBudget(policy::tolerance(desc, "dot", "f16", 9)).ok(err);
            std::printf("%s f16  %-60s %-34s max err %.2e %s\n",
                        directionName(dir),
                        shortLabel(knobs).c_str(),
                        cs.name,
                        err,
                        pass ? "PASS" : "FAIL");
            failures += pass ? 0 : 1;
            ++runs;
        }
        (void)hipFree(src);
        (void)hipFree(dst);
        (void)hipFree(wd);
        jitkcKernelDestroy(kern);
    }
    return failures;
}

/// Runs every shipped vector of @p desc on every case it admits (cross-correlation and convolution mode
/// both, where the case list says so). Returns the failures; counts runs into @p runs.
inline int runDescriptor(jitkcContext_t* ctx,
                         Direction dir,
                         const std::string& desc,
                         const std::string& target,
                         const std::vector<Case>& cases,
                         int& runs)
{
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    int failures = 0;
    const auto vectors = shippedVectors(desc, kern, target);
    std::printf("%s: %zu shipped vectors on %s\n", desc.c_str(), vectors.size(), target.c_str());
    for(const auto& knobs : vectors)
    {
        const std::string dt = nlohmann::json::parse(knobs).at("dtype");
        const std::string label = shortLabel(knobs);
        const Compiled k(ctx, kern, knobs, target);
        if(k.art == nullptr)
        {
            std::printf("%s %-4s %-60s COMPILE FAIL: %s\n",
                        directionName(dir),
                        dt.c_str(),
                        label.c_str(),
                        k.err.c_str());
            ++failures;
            continue;
        }
        int ran = 0;
        int bad = 0;
        for(const Case& cs : cases)
        {
            if(!admits(k, cs))
            {
                continue;
            }
            bad += runCase(dir, k, cs, dt, desc, label);
            // Its special-values twin (PyTorch semantics for inf / NaN).
            bad += runCase(dir, k, cs, dt, desc, label, true);
            ++ran;
            runs += 2;
        }
        failures += bad;
        std::printf("%s %-4s %-60s %3d cases %s\n",
                    directionName(dir),
                    dt.c_str(),
                    label.c_str(),
                    ran,
                    ran == 0   ? "FAIL (no case admits it)"
                    : bad != 0 ? "FAIL"
                               : "PASS");
        if(ran == 0)
        {
            ++failures;
        }
    }
    jitkcKernelDestroy(kern);
    return failures;
}

/// The fused epilogue of the forward kernel tests (kb/language/fusion.md): a per-channel f32 bias, a per-element
/// residual in the kernel's dtype at (n, k, p, q) with i64 stride params, a clipped leaky relu and + 1, so a value
/// the hook would see outside the output (f(0) != 0) cannot pass unnoticed. Hook "y" on (n, k, z, p, q) in i64.
inline std::string fusedRequest(const std::string& dt)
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
inline double fusedChain(double v, double bias, double res)
{
    v = v + bias + res;
    v = v <= -0.25 ? 0.1 * (v + 0.25) - 0.25 : (v >= 0.75 ? 0.75 : v);
    return v + 1.0;
}

/// Runs one admitted forward case on a vector compiled with fusedRequest(dt): poisoned y, launch twice (bitwise
/// repeat), the f64 reference through fusedChain. The chain adds at most the residual's and the store's roundings
/// to the convolution's error: the tolerance is the unfused one plus two units of the storage type. 0 when it passes.
inline int runFusedCase(const Compiled& k,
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
    Buf res(dt, y.n);
    Buf bias("f32", static_cast<size_t>(cs.k()));
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&x, &w, &res, &bias})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
        b->up();
    }
    HIP_OK(hipMemset(y.dev, 0x7f, y.host.size()));
    const auto ints = problemArgs(cs, xs, ws, ys);
    const auto launch = [&]() {
        jitkcArgs_t* a = makeArgs(ints, x.dev, w.dev, y.dev);
        jitkcArgsSetPtr(a, "bias", bias.dev);
        jitkcArgsSetPtr(a, "res", res.dev);
        jitkcArgsSetInt(a, "rs_n", ys[0]);
        jitkcArgsSetInt(a, "rs_k", ys[1]);
        jitkcArgsSetInt(a, "rs_p", ys[3]);
        jitkcArgsSetInt(a, "rs_q", ys[4]);
        jitkcDiag_t* d = nullptr;
        const bool ok = jitkcLaunch(k.art, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
        if(!ok)
        {
            std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
        }
        jitkcArgsDestroy(a);
        HIP_OK(hipDeviceSynchronize());
        return ok;
    };
    if(!launch())
    {
        std::printf(
            "fwd %-4s %-60s %-34s [fused] FAIL (launch)\n", dt.c_str(), label.c_str(), cs.name);
        return 1;
    }
    y.down();
    const std::vector<uint8_t> first = y.host;
    if(!launch())
    {
        return 1;
    }
    y.down();
    const bool repeatable = first == y.host;
    const std::vector<double> ref = reference(Direction::FWD, cs, x, xs, w, ws, y, ys);
    double err = 0;
    size_t i = 0;
    for(int64_t n = 0; n < cs.n; ++n)
    {
        for(int64_t c = 0; c < cs.k(); ++c)
        {
            for(int64_t dd = 0; dd < o[0]; ++dd)
            {
                for(int64_t hh = 0; hh < o[1]; ++hh)
                {
                    for(int64_t ww = 0; ww < o[2]; ++ww)
                    {
                        const auto at = static_cast<size_t>(offset(ys, n, c, dd, hh, ww));
                        const double want
                            = fusedChain(ref[i++], bias.get(static_cast<size_t>(c)), res.get(at));
                        const double e
                            = std::fabs(y.get(at) - want) / std::max(1.0, std::fabs(want));
                        err = std::isnan(e) ? INFINITY : std::max(err, e);
                    }
                }
            }
        }
    }
    const double unit = dt == "f32" ? 0x1p-23 : dt == "f16" ? 0x1p-10 : 0x1p-7;
    const double tol
        = policy::tolerance(desc, "dot", dt, reductionOf(Direction::FWD, cs)) + 2 * unit;
    const bool ok = policy::ErrorBudget(tol).ok(err) && repeatable;
    std::printf("fwd %-4s %-60s %-34s [fused] max err %.2e %s%s\n",
                dt.c_str(),
                label.c_str(),
                cs.name,
                err,
                repeatable ? "" : "NOT REPEATABLE ",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// The fused forward runs of @p desc: the first shipped vector of each (variant, dtype) compiled with fusedRequest
/// runs the first case it admits (on the emulator, f32 only). Returns the failures; counts runs into @p runs.
inline int runFusedDescriptor(jitkcContext_t* ctx,
                              const std::string& desc,
                              const std::string& target,
                              const std::vector<Case>& cases,
                              int& runs)
{
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    int failures = 0;
    std::map<std::string, bool> done;
    std::set<std::string> seen;
    for(const auto& knobs : shippedVectors(desc, kern, target))
    {
        const auto kv = nlohmann::json::parse(knobs);
        const std::string dt = kv.at("dtype");
        const std::string cls = kv.at("variant").get<std::string>() + " " + dt;
        if(done.count(cls) != 0 || (emuCases() && dt != "f32"))
        {
            continue;
        }
        seen.insert(cls);
        const std::string request = fusedRequest(dt);
        const Compiled k(ctx, kern, knobs, target, request.c_str());
        if(k.art == nullptr)
        {
            std::printf("fwd %-4s %-60s [fused] COMPILE FAIL: %s\n",
                        dt.c_str(),
                        shortLabel(knobs).c_str(),
                        k.err.c_str());
            ++failures;
            done[cls] = true;
            continue;
        }
        for(const Case& cs : cases)
        {
            if(admits(k, cs, /*fused=*/true))
            {
                failures += runFusedCase(k, cs, dt, desc, shortLabel(knobs));
                ++runs;
                done[cls] = true;
                break;
            }
        }
    }
    // Each (variant, dtype) that ships must run one fused case: a class no case admits fails rather than passing
    // with nothing run.
    for(const auto& cls : seen)
    {
        if(done.count(cls) == 0)
        {
            std::printf("fwd %-60s [fused] FAIL: no case admitted a vector of the class\n",
                        cls.c_str());
            ++failures;
        }
    }
    jitkcKernelDestroy(kern);
    return failures;
}

} // namespace jitkc_test::dw
