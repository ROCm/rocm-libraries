// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared pieces of the conv_group kernel tests (test_conv_group, test_conv_group_wrw): the case list (the hip kernel
// provider's TestGpuConvGroup device cases), host data rounded to the element type, f64 references in logical order,
// the descriptors' hipdnn.catalog entries, a parallel compile cache over the C API, and launch helpers.
#pragma once

#include "conv_common_test.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace conv_group_test
{

using namespace conv_common_test;
using namespace jitkc_test;

// ---- problem ---------------------------------------------------------------------------------------------------

struct Shape
{
    std::string name;
    int n = 2, c = 64, g = 16;
    int d = 1, h = 9, w = 9; // input extents (forward x, backward dx)
    int t = 1, r = 3, s = 3;
    int pd = 0, ph = 1, pw = 1; // pre-padding
    int qd = 0, qh = 1, qw = 1; // post-padding
    int sd = 1, st = 1; // depth stride; row and column stride
    bool conv = false; // convolution mode (reflected filter)

    int z() const
    {
        return (d + pd + qd - t) / sd + 1;
    }
    int p() const
    {
        return (h + ph + qh - r) / st + 1;
    }
    int q() const
    {
        return (w + pw + qw - s) / st + 1;
    }
    int cg() const
    {
        return c / g;
    }
};

inline Shape dense(
    const std::string& name, int c, int g, std::vector<int> in, int t, int pad, int stride = 1)
{
    Shape s;
    s.name = name;
    s.c = c;
    s.g = g;
    s.t = t;
    if(in.size() == 3)
    {
        s.d = in[0];
        s.h = in[1];
        s.w = in[2];
        s.pd = s.qd = t == 3 ? pad : 0;
    }
    else
    {
        s.h = in[0];
        s.w = in[1];
    }
    s.ph = s.pw = s.qh = s.qw = pad;
    s.st = stride;
    return s;
}

inline std::vector<Shape> cases()
{
    std::vector<Shape> v;
    v.push_back(dense("Groups4", 64, 16, {9, 37}, 1, 1));
    v.push_back(dense("Groups8", 64, 8, {7, 21}, 1, 1));
    v.push_back(dense("Groups16", 64, 4, {6, 19}, 1, 1));
    v.push_back(dense("Groups2", 32, 16, {5, 17}, 1, 1));
    v.push_back(dense("Groups4Blocks8", 128, 32, {9, 13}, 1, 1));
    v.push_back(dense("Groups4Stride2", 64, 16, {13, 34}, 1, 1, 2));
    v.push_back(dense("Groups32", 64, 2, {9, 21}, 1, 1));
    v.push_back(dense("Groups56", 112, 2, {7, 19}, 1, 1));
    v.push_back(dense("Groups48Stride2", 96, 2, {11, 17}, 1, 1, 2));
    v.push_back(dense("Groups32Stride2", 64, 2, {10, 17}, 1, 1, 2));
    v.push_back(dense("Groups24Deep", 48, 2, {4, 6, 13}, 3, 1));
    v.push_back(dense("Groups4Stride2OneRow", 32, 8, {1, 21}, 1, 1, 2));
    auto first = dense("Groups8Stride2RowPad0", 32, 4, {12, 19}, 1, 1, 2);
    first.ph = first.qh = 0;
    v.push_back(first);
    auto asym = dense("Groups4AsymmetricPadding", 32, 8, {10, 18}, 1, 0);
    asym.ph = 2;
    asym.qh = 0;
    asym.pw = 0;
    asym.qw = 1;
    v.push_back(asym);
    v.push_back(dense("Groups8NoPadding", 32, 4, {8, 20}, 1, 0));
    auto conv = dense("Groups8ConvolutionMode", 64, 8, {9, 17}, 1, 1);
    conv.conv = true;
    v.push_back(conv);
    v.push_back(dense("Groups4Deep", 32, 8, {4, 7, 19}, 3, 1));
    auto flat = dense("Groups8Deep1x3x3", 64, 8, {3, 6, 11}, 1, 1);
    v.push_back(flat);
    auto deepS = dense("Groups8DeepStride2", 32, 4, {5, 9, 18}, 3, 1, 2);
    deepS.sd = 2;
    v.push_back(deepS);
    auto deepD = dense("Groups2DepthStride2", 32, 16, {6, 7, 9}, 3, 1);
    deepD.sd = 2;
    deepD.pw = deepD.qw = 0;
    v.push_back(deepD);
    auto deepConv = dense("Groups4DeepConvolutionMode", 64, 16, {3, 5, 11}, 3, 1);
    deepConv.conv = true;
    v.push_back(deepConv);
    return v;
}

// ---- host data -----------------------------------------------------------------------------------------------

/// A tensor's values as the device holds them (rounded to the element type), in logical order.
struct Host
{
    std::string dt;
    std::vector<double> v;
};

inline double roundTo(double x, const std::string& dt)
{
    const auto f = static_cast<float>(x);
    if(dt == "f32")
    {
        return f;
    }
    return fromBits(toBits(f, dt), dt);
}

inline Host randomHost(size_t n, const std::string& dt, uint32_t seed)
{
    Host h{dt, std::vector<double>(n)};
    uint32_t s = seed * 2654435761u + 7u;
    for(auto& x : h.v)
    {
        s = s * 1664525u + 1013904223u;
        x = roundTo(static_cast<double>(s >> 8) / static_cast<double>(1u << 23) - 1.0, dt);
    }
    return h;
}

/// Logical (n, c, d, h, w) to the element of a channels-last (cl) or channels-first tensor.
inline size_t at5(bool cl, int n, int c, int d, int h, int w, int C, int D, int H, int W)
{
    if(cl)
    {
        return (((static_cast<size_t>(n) * D + d) * H + h) * W + w) * C + c;
    }
    return (((static_cast<size_t>(n) * C + c) * D + d) * H + h) * W + w;
}

inline std::vector<uint8_t> toBytes(const Host& h, const std::vector<size_t>& order)
{
    const size_t eb = elemBytes(h.dt);
    std::vector<uint8_t> out(h.v.size() * eb);
    for(size_t i = 0; i < h.v.size(); ++i)
    {
        const size_t o = order.empty() ? i : order[i];
        if(eb == 4)
        {
            const auto f = static_cast<float>(h.v[i]);
            std::memcpy(&out[o * 4], &f, 4);
        }
        else
        {
            const uint16_t b = toBits(static_cast<float>(h.v[i]), h.dt);
            std::memcpy(&out[o * 2], &b, 2);
        }
    }
    return out;
}

inline double elemAt(const std::vector<uint8_t>& bytes, size_t i, const std::string& dt)
{
    if(dt == "f32")
    {
        float f = 0;
        std::memcpy(&f, &bytes[i * 4], 4);
        return f;
    }
    uint16_t b = 0;
    std::memcpy(&b, &bytes[i * 2], 2);
    return fromBits(b, dt);
}

/// Activation (N C D H W logical) element order for a layout.
inline std::vector<size_t> actOrder(bool cl, int N, int C, int D, int H, int W)
{
    std::vector<size_t> o(static_cast<size_t>(N) * C * D * H * W);
    size_t i = 0;
    for(int n = 0; n < N; ++n)
        for(int c = 0; c < C; ++c)
            for(int d = 0; d < D; ++d)
                for(int h = 0; h < H; ++h)
                    for(int w = 0; w < W; ++w)
                        o[i++] = at5(cl, n, c, d, h, w, C, D, H, W);
    return o;
}

/// f64 references. x [N][C][D][H][W], w [K][C/g][T][R][S], y [N][K][Z][P][Q] (logical).
inline std::vector<double> refFwd(const Shape& s, const Host& x, const Host& w)
{
    const int Z = s.z(), P = s.p(), Q = s.q(), cg = s.cg();
    std::vector<double> y(static_cast<size_t>(s.n) * s.c * Z * P * Q);
    size_t yi = 0;
    for(int n = 0; n < s.n; ++n)
        for(int k = 0; k < s.c; ++k)
            for(int z = 0; z < Z; ++z)
                for(int p = 0; p < P; ++p)
                    for(int q = 0; q < Q; ++q)
                    {
                        double acc = 0;
                        const int g = k / cg;
                        for(int ci = 0; ci < cg; ++ci)
                            for(int t = 0; t < s.t; ++t)
                                for(int r = 0; r < s.r; ++r)
                                    for(int u = 0; u < s.s; ++u)
                                    {
                                        const int id = z * s.sd - s.pd + t,
                                                  ih = p * s.st - s.ph + r,
                                                  iw = q * s.st - s.pw + u;
                                        if(id < 0 || id >= s.d || ih < 0 || ih >= s.h || iw < 0
                                           || iw >= s.w)
                                            continue;
                                        const int ft = s.conv ? s.t - 1 - t : t,
                                                  fr = s.conv ? s.r - 1 - r : r,
                                                  fs = s.conv ? s.s - 1 - u : u;
                                        acc += x.v[at5(false,
                                                       n,
                                                       g * cg + ci,
                                                       id,
                                                       ih,
                                                       iw,
                                                       s.c,
                                                       s.d,
                                                       s.h,
                                                       s.w)]
                                               * w.v[(((static_cast<size_t>(k) * cg + ci) * s.t
                                                       + ft)
                                                          * s.r
                                                      + fr)
                                                         * s.s
                                                     + fs];
                                    }
                        y[yi++] = acc;
                    }
    return y;
}

inline std::vector<double> refBwd(const Shape& s, const Host& dy, const Host& w)
{
    const int Z = s.z(), P = s.p(), Q = s.q(), cg = s.cg();
    std::vector<double> dx(static_cast<size_t>(s.n) * s.c * s.d * s.h * s.w, 0.0);
    for(int n = 0; n < s.n; ++n)
        for(int k = 0; k < s.c; ++k)
            for(int z = 0; z < Z; ++z)
                for(int p = 0; p < P; ++p)
                    for(int q = 0; q < Q; ++q)
                    {
                        const double v = dy.v[at5(false, n, k, z, p, q, s.c, Z, P, Q)];
                        const int g = k / cg;
                        for(int ci = 0; ci < cg; ++ci)
                            for(int t = 0; t < s.t; ++t)
                                for(int r = 0; r < s.r; ++r)
                                    for(int u = 0; u < s.s; ++u)
                                    {
                                        const int id = z * s.sd - s.pd + t,
                                                  ih = p * s.st - s.ph + r,
                                                  iw = q * s.st - s.pw + u;
                                        if(id < 0 || id >= s.d || ih < 0 || ih >= s.h || iw < 0
                                           || iw >= s.w)
                                            continue;
                                        const int ft = s.conv ? s.t - 1 - t : t,
                                                  fr = s.conv ? s.r - 1 - r : r,
                                                  fs = s.conv ? s.s - 1 - u : u;
                                        dx[at5(
                                            false, n, g * cg + ci, id, ih, iw, s.c, s.d, s.h, s.w)]
                                            += v
                                               * w.v[(((static_cast<size_t>(k) * cg + ci) * s.t
                                                       + ft)
                                                          * s.r
                                                      + fr)
                                                         * s.s
                                                     + fs];
                                    }
                    }
    return dx;
}

// ---- catalog ---------------------------------------------------------------------------------------------------

/// The descriptor's hipdnn.catalog entries (one flat JSON object a line, as the descriptor writes them) as
/// (knob, raw JSON value) lists.
inline std::vector<std::vector<std::pair<std::string, std::string>>>
    catalogOf(const std::string& path)
{
    std::ifstream in(path);
    std::string line;
    bool inside = false;
    std::vector<std::vector<std::pair<std::string, std::string>>> out;
    while(std::getline(in, line))
    {
        if(line.find("\"catalog\": [") != std::string::npos)
        {
            inside = true;
            continue;
        }
        if(!inside)
            continue;
        const auto open = line.find('{');
        if(open == std::string::npos)
            break;
        const auto close = line.find('}', open);
        std::string body = line.substr(open + 1, close - open - 1);
        std::vector<std::pair<std::string, std::string>> kv;
        std::stringstream ss(body);
        std::string item;
        while(std::getline(ss, item, ','))
        {
            const auto colon = item.find(':');
            auto key = item.substr(0, colon);
            auto val = item.substr(colon + 1);
            const auto trim = [](std::string x) {
                const auto a = x.find_first_not_of(" \"");
                const auto b = x.find_last_not_of(" \"");
                return a == std::string::npos ? std::string() : x.substr(a, b - a + 1);
            };
            kv.emplace_back(trim(key), val.substr(val.find_first_not_of(' ')));
        }
        out.push_back(kv);
    }
    return out;
}

inline std::string getKnob(const std::vector<std::pair<std::string, std::string>>& e,
                           const std::string& k)
{
    for(const auto& [n, v] : e)
        if(n == k)
            return v;
    return "";
}

inline int intKnob(const std::vector<std::pair<std::string, std::string>>& e, const std::string& k)
{
    const auto v = getKnob(e, k);
    return v.empty() ? 0 : std::atoi(v.c_str());
}

inline std::string jsonOf(const std::vector<std::pair<std::string, std::string>>& e)
{
    std::string j = "{";
    for(const auto& [n, v] : e)
        j += (j.size() > 1 ? "," : "") + std::string("\"") + n + "\":" + v;
    return j + "}";
}

// ---- compile cache (parallel) ---------------------------------------------------------------------------------

struct Compiled
{
    jitkcArtifact_t* art = nullptr;
    bool unsupported = false; // constraints decline the vector on this target
    std::string diag;
};

class Cache
{
public:
    Cache(jitkcContext_t* ctx, std::string target)
        : _ctx(ctx)
        , _target(std::move(target))
    {
    }
    ~Cache()
    {
        for(auto& [k, c] : _done)
            if(c.art != nullptr)
                jitkcArtifactDestroy(c.art);
    }
    const std::string& target() const
    {
        return _target;
    }
    void want(jitkcKernel_t* k, const std::string& knobs)
    {
        const auto key = keyOf(k, knobs);
        if(_done.count(key) == 0 && std::find(_keys.begin(), _keys.end(), key) == _keys.end())
        {
            _keys.push_back(key);
            _todo.emplace_back(k, knobs);
        }
    }
    void compileAll()
    {
        const char* env = std::getenv("JITKC_WORKER_POOL");
        const int threads = std::max(1, env != nullptr ? std::atoi(env) : 8);
        std::atomic<size_t> next{0};
        std::mutex mu;
        std::vector<std::thread> pool;
        for(int i = 0; i < threads; ++i)
        {
            pool.emplace_back([&] {
                for(size_t j = next++; j < _todo.size(); j = next++)
                {
                    auto c = compileOne(_todo[j].first, _todo[j].second);
                    const std::lock_guard<std::mutex> lock(mu);
                    _done[keyOf(_todo[j].first, _todo[j].second)] = c;
                }
            });
        }
        for(auto& t : pool)
            t.join();
        _todo.clear();
        _keys.clear();
    }
    /// @p fusion: a jitkc.fusion/v0 request, or empty.
    const Compiled& get(jitkcKernel_t* k, const std::string& knobs, const std::string& fusion = {})
    {
        const auto key = keyOf(k, knobs) + fusion;
        auto it = _done.find(key);
        if(it == _done.end())
        {
            _done[key] = compileOne(k, knobs, fusion);
            it = _done.find(key);
        }
        return it->second;
    }

private:
    static std::string keyOf(jitkcKernel_t* k, const std::string& knobs)
    {
        return std::string(jitkcKernelName(k)) + "|" + knobs;
    }
    Compiled
        compileOne(jitkcKernel_t* k, const std::string& knobs, const std::string& fusion = {}) const
    {
        Compiled c;
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(k, &kn);
        jitkcDiag_t* d = nullptr;
        if(jitkcKnobsSetJson(kn, knobs.c_str(), &d) != JITKC_STATUS_SUCCESS)
        {
            c.diag = std::string("knobs: ") + jitkcDiagMessage(d);
            jitkcKnobsDestroy(kn);
            return c;
        }
        if(jitkcCheck(k, kn, _target.c_str(), &d) != JITKC_STATUS_SUCCESS)
        {
            c.unsupported = true;
            c.diag = jitkcDiagMessage(d);
            jitkcKnobsDestroy(kn);
            return c;
        }
        jitkcCompileOptions_t opts{};
        opts.structSize = sizeof(opts);
        opts.fusionJson = fusion.empty() ? nullptr : fusion.c_str();
        if(jitkcCompile(_ctx, k, kn, _target.c_str(), &opts, &c.art, &d) != JITKC_STATUS_SUCCESS)
        {
            c.art = nullptr;
            c.diag = jitkcDiagMessage(d);
        }
        jitkcKnobsDestroy(kn);
        return c;
    }
    jitkcContext_t* _ctx;
    std::string _target;
    std::vector<std::pair<jitkcKernel_t*, std::string>> _todo;
    std::vector<std::string> _keys;
    std::map<std::string, Compiled> _done;
};

// ---- launches --------------------------------------------------------------------------------------------------

inline bool launch(const Compiled& c, const Args& a, std::string* why = nullptr)
{
    jitkcArgs_t* args = Kernel::bind(a);
    jitkcDiag_t* d = nullptr;
    bool ok = jitkcArtifactCheckArgs(c.art, args, &d) == JITKC_STATUS_SUCCESS;
    if(!ok && why != nullptr)
        *why = jitkcDiagMessage(d);
    if(ok && jitkcLaunch(c.art, args, nullptr, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
        ok = false;
    }
    jitkcArgsDestroy(args);
    return ok;
}

/// "" when the config's applicability takes the arguments, else why not.
inline std::string admits(const Compiled& c, const Args& a)
{
    jitkcArgs_t* args = Kernel::bind(a);
    jitkcDiag_t* d = nullptr;
    std::string why;
    if(jitkcArtifactCheckArgs(c.art, args, &d) != JITKC_STATUS_SUCCESS)
        why = jitkcDiagMessage(d);
    jitkcArgsDestroy(args);
    return why;
}

inline int cdiv(int a, int b)
{
    return (a + b - 1) / b;
}

} // namespace conv_group_test
