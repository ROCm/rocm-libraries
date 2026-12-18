// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_winograd_nd_fwd (the dilated Winograd F(2,3) engine, gfx1250) through the C API JIT, run as the engine runs it:
// every knob vector of the catalog, each launched stage by stage (filter, then per chunk of tiles input, main and
// output) with the (n0, r0, tiles) values the engine's planner gives each chunk. Checked against an f64 CPU reference
// with the original's F(2,3) FP32 tolerance: 1e-5 times the largest sum of |products| among the outputs one dilated
// step away (the residue tile's reach), plus two storage epsilons of the value. Cases: dilations 2 x 4, 4 x 2, one
// axis dilated, dilations past the image (windows wholly in the padding), asymmetric padding, groups, true
// convolution, NCHW / NHWC and a strided view with KCRS / KRSC filters, channel counts across the GEMM's 16-deep step
// and 64 / 128 row blocks, and chunks of the vector's size and of 37 tiles (chunks that start inside an image). The
// output is poisoned first; every output must be written, and a second launch must reproduce it bit for bit. A last
// case puts the images past element 2^31 (64-bit image offsets) when the device has the memory. A fused epilogue
// (FUSED: per-channel bias, a per-element residual indexed by the hook's (n, k, p, q) with stride params, and a relu
// with a negative clip, so outputs whose window is wholly in the padding still read f(0) != 0) runs on each vector's
// output stage in three cases, in chunks of 37 tiles (chunks that start inside an image). gfx1250 only. Under the
// emulator (emuCases()) one vector per gemm_bm runs every case.
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace jitkc_test;

namespace
{

struct KnobsDel
{
    void operator()(jitkcKnobs_t* k) const
    {
        jitkcKnobsDestroy(k);
    }
};
using Knobs = std::unique_ptr<jitkcKnobs_t, KnobsDel>;

Knobs knobsOf(const jitkcKernel_t* kern, const std::string& json)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    if(jitkcKnobsSetJson(kn, json.c_str(), nullptr) != JITKC_STATUS_SUCCESS)
    {
        jitkcKnobsDestroy(kn);
        return nullptr;
    }
    return Knobs(kn);
}

/// Every vector of the descriptor's hipdnn.catalog valid on @p target (entries expanded over their lists).
std::vector<nlohmann::json>
    catalogOn(const jitkcKernel_t* kern, const std::string& desc, const std::string& target)
{
    std::ifstream f(desc);
    const auto d = nlohmann::json::parse(f);
    std::vector<nlohmann::json> out;
    for(const auto& entry : d["hipdnn"]["catalog"])
    {
        std::vector<nlohmann::json> partial{nlohmann::json::object()};
        for(auto it = entry.begin(); it != entry.end(); ++it)
        {
            std::vector<nlohmann::json> next;
            const auto values
                = it.value().is_array() ? it.value() : nlohmann::json::array({it.value()});
            for(const auto& p : partial)
            {
                for(const auto& v : values)
                {
                    auto q = p;
                    q[it.key()] = v;
                    next.push_back(q);
                }
            }
            partial = std::move(next);
        }
        for(const auto& kv : partial)
        {
            const auto kn = knobsOf(kern, kv.dump());
            if(kn && jitkcCheck(kern, kn.get(), target.c_str(), nullptr) == JITKC_STATUS_SUCCESS)
            {
                out.push_back(kv);
            }
        }
    }
    return out;
}

/// The fused epilogue the output stage runs in the fused cases: y = relu(conv + bias[k] + res[n, k, p, q]) with
/// lo -0.25 and slope 0.1 (the engine's request form: f32 operands, i64 stride params).
constexpr const char* FUSED = R"({"schema": "jitkc.fusion/v0",
 "params": [{"name": "bias", "type": "ptr<f32,global>", "readonly": true},
            {"name": "res", "type": "ptr<f32,global>", "readonly": true},
            {"name": "rs_n", "type": "i64"}, {"name": "rs_k", "type": "i64"},
            {"name": "rs_p", "type": "i64"}, {"name": "rs_q", "type": "i64"}],
 "hooks": {"y": [{"op": "add", "rhs": {"param": "bias", "index": ["k"]}},
                 {"op": "add", "rhs": {"param": "res", "index": ["n", "k", "p", "q"],
                                       "strides": ["rs_n", "rs_k", "rs_p", "rs_q"]}},
                 {"op": "relu", "lo": -0.25, "slope": 0.1}]}})";

double fusedRef(double v, double bias, double res)
{
    v += bias + res;
    return v <= -0.25 ? 0.1 * (v + 0.25) - 0.25 : v;
}

jitkcArtifact_t* compile(jitkcContext_t* ctx,
                         const jitkcKernel_t* kern,
                         const std::string& target,
                         const std::string& vector,
                         const char* fusion = nullptr)
{
    const auto kn = knobsOf(kern, vector);
    jitkcArtifact_t* art = nullptr;
    jitkcDiag_t* d = nullptr;
    const jitkcCompileOptions_t opts{
        .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = fusion, .flags = 0};
    if(!kn
       || jitkcCompile(ctx, kern, kn.get(), target.c_str(), &opts, &art, &d)
              != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr,
                     "compile %s: %s\n",
                     vector.c_str(),
                     d != nullptr ? jitkcDiagMessage(d) : "bad knobs");
        art = nullptr;
    }
    jitkcDiagDestroy(d);
    return art;
}

enum class Act
{
    NCHW,
    NHWC,
    VIEW, // channels-first with padded rows, planes and batch
};

enum class Filt
{
    KCRS,
    KRSC,
};

/// A 2-D 3x3 dilated forward convolution in graph terms.
struct Case
{
    const char* name;
    int n, c, k, g, h, w;
    int preH, postH, preW, postW;
    int dh, dw;
    bool flip;
    Act act;
    Filt filt;
    int p() const
    {
        return h + preH + postH - 2 * dh;
    }
    int q() const
    {
        return w + preW + postW - 2 * dw;
    }
};

using S4 = std::array<int64_t, 4>; // n, c, h, w element strides (filter: k, c, r, s)

S4 actStrides(Act a, int64_t c, int64_t h, int64_t w)
{
    if(a == Act::NCHW)
    {
        return {c * h * w, h * w, w, 1};
    }
    if(a == Act::NHWC)
    {
        return {h * w * c, 1, w * c, c};
    }
    const int64_t row = w + 3;
    const int64_t plane = row * h + 5;
    return {plane * c + 7, plane, row, 1};
}

int64_t spanOf(const S4& s, int64_t n, int64_t c, int64_t h, int64_t w)
{
    return (n - 1) * s[0] + (c - 1) * s[1] + (h - 1) * s[2] + (w - 1) * s[3] + 1;
}

int64_t at(const S4& s, int64_t a, int64_t b, int64_t c, int64_t d)
{
    return a * s[0] + b * s[1] + c * s[2] + d * s[3];
}

int64_t cdiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

struct Dev
{
    void* p = nullptr;
    size_t bytes = 0;
    explicit Dev(size_t b)
        : bytes(std::max<size_t>(b, 4))
    {
        HIP_OK(hipMalloc(&p, bytes));
    }
    ~Dev()
    {
        (void)hipFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

bool launch(jitkcArtifact_t* art,
            const std::vector<std::pair<const char*, const void*>>& ptrs,
            const std::vector<std::pair<std::string, int64_t>>& ints,
            std::string* why)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    for(const auto& [n, p] : ptrs)
        jitkcArgsSetPtr(a, n, p);
    for(const auto& [n, v] : ints)
        jitkcArgsSetInt(a, n.c_str(), v);
    jitkcDiag_t* d = nullptr;
    const bool ok = jitkcLaunch(art, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
    if(!ok && why != nullptr)
        *why = d != nullptr ? jitkcDiagMessage(d) : "launch failed";
    jitkcDiagDestroy(d);
    jitkcArgsDestroy(a);
    return ok;
}

using Arts = std::map<std::string, jitkcArtifact_t*>;

/// One run of a vector's four compiled stages @p arts on case @p c in chunks of @p chunk tiles; @p bigStride (> 0)
/// replaces the image strides of x and y; @p fused runs the output stage compiled with FUSED (arts "output_fused").
/// Returns failures (0 or 1).
int runOne(const std::string& vec,
           const Arts& arts,
           const Case& c,
           int64_t chunk,
           int64_t bigStride,
           int& runs,
           bool fused = false)
{
    const int P = c.p(), Q = c.q(), cg = c.c / c.g, kg = c.k / c.g;
    S4 xs = actStrides(c.act, c.c, c.h, c.w);
    S4 ys = actStrides(c.act == Act::NHWC ? Act::NCHW : Act::NHWC, c.k, P, Q); // the other layout
    if(bigStride > 0)
    {
        xs[0] = bigStride;
        ys[0] = bigStride;
    }
    const S4 ws = c.filt == Filt::KCRS ? S4{cg * 9, 9, 3, 1} : S4{9 * cg, 1, 3 * cg, cg};
    const int64_t xspan = spanOf(xs, c.n, c.c, c.h, c.w);
    const int64_t yspan = spanOf(ys, c.n, c.k, P, Q);
    const int64_t wspan = spanOf(ws, c.k, cg, 3, 3);
    // The host keeps one image after another (an image's span apart), so a view past element 2^31 needs only its
    // images on the host; image n sits at n s_n on the device.
    const int64_t ximg = spanOf(xs, 1, c.c, c.h, c.w);
    const int64_t yimg = spanOf(ys, 1, c.k, P, Q);
    const auto hx = [&](int64_t n, int64_t ch, int64_t i, int64_t j) {
        return static_cast<size_t>(n * ximg + at(xs, 0, ch, i, j));
    };
    const auto hy = [&](int64_t n, int64_t k, int64_t i, int64_t j) {
        return static_cast<size_t>(n * yimg + at(ys, 0, k, i, j));
    };
    std::mt19937 rng(1234 + c.n * 7 + c.c * 13 + c.k);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(c.n * ximg), 0.0f),
        w(static_cast<size_t>(wspan), 0.0f);
    for(int n = 0; n < c.n; ++n)
        for(int ch = 0; ch < c.c; ++ch)
            for(int i = 0; i < c.h; ++i)
                for(int j = 0; j < c.w; ++j)
                    x[hx(n, ch, i, j)] = uni(rng);
    for(int k = 0; k < c.k; ++k)
        for(int ch = 0; ch < cg; ++ch)
            for(int r = 0; r < 3; ++r)
                for(int s = 0; s < 3; ++s)
                    w[at(ws, k, ch, r, s)] = uni(rng);

    // f64 reference and sum of |products|, logical (n, k, p, q) row-major.
    std::vector<double> ref(size_t(c.n) * c.k * P * Q, 0.0), mag(ref.size(), 0.0);
    for(int n = 0; n < c.n; ++n)
        for(int k = 0; k < c.k; ++k)
            for(int oh = 0; oh < P; ++oh)
                for(int ow = 0; ow < Q; ++ow)
                {
                    double a = 0, m = 0;
                    for(int ch = 0; ch < cg; ++ch)
                        for(int r = 0; r < 3; ++r)
                        {
                            const int hh = oh - c.preH + r * c.dh;
                            if(hh < 0 || hh >= c.h)
                                continue;
                            for(int s = 0; s < 3; ++s)
                            {
                                const int vv = ow - c.preW + s * c.dw;
                                if(vv < 0 || vv >= c.w)
                                    continue;
                                const double xv = x[hx(n, (k / kg) * cg + ch, hh, vv)];
                                const double wv
                                    = w[at(ws, k, ch, c.flip ? 2 - r : r, c.flip ? 2 - s : s)];
                                a += xv * wv;
                                m += std::fabs(xv * wv);
                            }
                        }
                    const size_t o = ((size_t(n) * c.k + k) * P + oh) * Q + ow;
                    ref[o] = a;
                    mag[o] = m;
                }

    // The planner's tiling and chunks.
    const int64_t rh = std::min(c.dh, P), rw = std::min(c.dw, Q);
    const int64_t per = rh * cdiv(cdiv(P, c.dh), 2) * rw * cdiv(cdiv(Q, c.dw), 2);
    const int64_t total = c.n * per;
    const int64_t tiles = std::min(chunk, total);
    // The fused epilogue's operands: bias[k], and res packed (n, k, p, q).
    std::vector<float> bias(size_t(c.k)), res(ref.size());
    for(auto& b : bias)
        b = uni(rng);
    for(auto& r : res)
        r = uni(rng);
    Dev dbias(bias.size() * 4), dres(res.size() * 4);
    HIP_OK(hipMemcpy(dbias.p, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dres.p, res.data(), res.size() * 4, hipMemcpyHostToDevice));
    Dev dx(size_t(xspan) * 4), dw(size_t(wspan) * 4), dy(size_t(yspan) * 4);
    Dev u(size_t(c.g) * 16 * kg * cg * 4), v(size_t(c.c) * 16 * tiles * 4),
        mw(size_t(c.k) * 16 * tiles * 4);
    for(int n = 0; n < c.n; ++n)
    {
        HIP_OK(hipMemcpy(static_cast<char*>(dx.p) + size_t(n) * xs[0] * 4,
                         x.data() + size_t(n) * ximg,
                         size_t(ximg) * 4,
                         hipMemcpyHostToDevice));
    }
    HIP_OK(hipMemcpy(dw.p, w.data(), size_t(wspan) * 4, hipMemcpyHostToDevice));
    const std::vector<std::pair<const char*, const void*>> ptrs{
        {"x", dx.p}, {"w", dw.p}, {"y", dy.p}, {"u", u.p}, {"v", v.p}, {"mw", mw.p}};
    auto fusedPtrs = ptrs;
    fusedPtrs.push_back({"bias", dbias.p});
    fusedPtrs.push_back({"res", dres.p});
    const auto ints = [&](int64_t first, int64_t count) {
        return std::vector<std::pair<std::string, int64_t>>{
            {"N", c.n},          {"C", c.c},          {"K", c.k},       {"G", c.g},
            {"H", c.h},          {"W", c.w},          {"P", P},         {"Q", Q},
            {"pad_h", c.preH},   {"pad_w", c.preW},   {"dil_h", c.dh},  {"dil_w", c.dw},
            {"n0", first / per}, {"r0", first % per}, {"tiles", count}, {"flip", c.flip ? 1 : 0},
            {"x_sn", xs[0]},     {"x_sc", xs[1]},     {"x_sh", xs[2]},  {"x_sw", xs[3]},
            {"w_sk", ws[0]},     {"w_sc", ws[1]},     {"w_sh", ws[2]},  {"w_sw", ws[3]},
            {"y_sn", ys[0]},     {"y_sk", ys[1]},     {"y_sp", ys[2]},  {"y_sq", ys[3]}};
    };
    std::vector<float> first;
    for(int rep = 0; rep < 2; ++rep)
    {
        // NaN: every output must be written. Under the emulator the 2^31 case poisons only its images (the
        // emulator moves memory slowly; the gaps are never written).
        if(bigStride > 0 && emuCases())
        {
            for(int n = 0; n < c.n; ++n)
                HIP_OK(hipMemset(
                    static_cast<char*>(dy.p) + size_t(n) * ys[0] * 4, 0xff, size_t(yimg) * 4));
        }
        else
        {
            HIP_OK(hipMemset(dy.p, 0xff, dy.bytes));
        }
        std::string why;
        bool ok = launch(arts.at("filter"), ptrs, ints(0, tiles), &why);
        for(int64_t f = 0; ok && f < total; f += tiles)
        {
            const auto in = ints(f, std::min(tiles, total - f));
            auto out = in;
            if(fused)
            {
                out.push_back({"rs_n", int64_t{c.k} * P * Q});
                out.push_back({"rs_k", int64_t{P} * Q});
                out.push_back({"rs_p", Q});
                out.push_back({"rs_q", 1});
            }
            ok = launch(arts.at("input"), ptrs, in, &why) && launch(arts.at("main"), ptrs, in, &why)
                 && launch(arts.at(fused ? "output_fused" : "output"),
                           fused ? fusedPtrs : ptrs,
                           out,
                           &why);
        }
        HIP_OK(hipDeviceSynchronize());
        if(!ok)
        {
            std::printf("FAIL %s %s: %s\n", c.name, vec.c_str(), why.c_str());
            return 1;
        }
        std::vector<float> got(static_cast<size_t>(c.n * yimg));
        for(int n = 0; n < c.n; ++n)
        {
            HIP_OK(hipMemcpy(got.data() + size_t(n) * yimg,
                             static_cast<const char*>(dy.p) + size_t(n) * ys[0] * 4,
                             size_t(yimg) * 4,
                             hipMemcpyDeviceToHost));
        }
        if(rep == 0)
        {
            first = std::move(got);
        }
        else if(std::memcmp(got.data(), first.data(), got.size() * 4) != 0)
        {
            std::printf("FAIL %s %s: a relaunch differs\n", c.name, vec.c_str());
            return 1;
        }
    }
    ++runs;
    int bad = 0;
    double worst = 0;
    for(int n = 0; n < c.n; ++n)
        for(int k = 0; k < c.k; ++k)
            for(int i = 0; i < P; ++i)
                for(int j = 0; j < Q; ++j)
                {
                    const size_t o = ((size_t(n) * c.k + k) * P + i) * Q + j;
                    double scale = 0;
                    for(int di = -1; di <= 1; ++di)
                        for(int dj = -1; dj <= 1; ++dj)
                        {
                            const int ii = i + di * c.dh, jj = j + dj * c.dw;
                            if(ii >= 0 && ii < P && jj >= 0 && jj < Q)
                                scale = std::max(scale,
                                                 mag[((size_t(n) * c.k + k) * P + ii) * Q + jj]);
                        }
                    const double got = first[hy(n, k, i, j)];
                    // The chain's slope is at most 1: the conv bound carries through, plus its own roundings.
                    const double want = fused ? fusedRef(ref[o], bias[size_t(k)], res[o]) : ref[o];
                    const double tol
                        = 1e-5 * scale
                          + 2.0 * std::ldexp(1.0, -24)
                                * (std::fabs(ref[o]) + (fused ? 4.0 + std::fabs(want) : 0.0))
                          + 1e-6;
                    const double err = std::fabs(got - want);
                    worst = std::max(worst, err / tol);
                    if(!(err <= tol) && ++bad <= 3)
                        std::printf("  at n%d k%d h%d w%d: got %g want %g tol %g\n",
                                    n,
                                    k,
                                    i,
                                    j,
                                    got,
                                    want,
                                    tol);
                }
    if(bad > 0)
    {
        std::printf("FAIL %s%s %s chunk %lld: %d outputs off (worst %.2f x tol)\n",
                    c.name,
                    fused ? " fused" : "",
                    vec.c_str(),
                    static_cast<long long>(chunk),
                    bad,
                    worst);
        return 1;
    }
    return 0;
}

std::vector<Case> cases()
{
    // name, n, c, k, g, h, w, preH, postH, preW, postW, dh, dw, flip, act, filt
    return {
        {"nchw-2x4-groups", 1, 6, 10, 2, 17, 19, 2, 2, 4, 4, 2, 4, false, Act::NCHW, Filt::KCRS},
        {"nhwc-4x2-flip", 2, 6, 10, 2, 13, 17, 5, 3, 1, 3, 4, 2, true, Act::NHWC, Filt::KRSC},
        {"view-2x4-asym", 2, 4, 6, 1, 13, 17, 3, 1, 3, 5, 2, 4, false, Act::VIEW, Filt::KCRS},
        {"nchw-4x1", 2, 3, 5, 1, 9, 8, 4, 4, 1, 1, 4, 1, false, Act::NCHW, Filt::KCRS},
        {"nhwc-1x3", 1, 3, 5, 1, 7, 12, 1, 1, 3, 3, 1, 3, true, Act::NHWC, Filt::KCRS},
        {"nchw-6x12-asym", 1, 4, 6, 1, 13, 17, 7, 5, 11, 13, 6, 12, false, Act::NCHW, Filt::KCRS},
        {"nchw-24x36-past-image",
         1,
         2,
         4,
         1,
         5,
         6,
         25,
         25,
         36,
         36,
         24,
         36,
         false,
         Act::NCHW,
         Filt::KCRS},
        {"nchw-deep-17x65", 3, 34, 130, 2, 13, 17, 3, 1, 3, 5, 2, 4, false, Act::NCHW, Filt::KCRS},
        {"nhwc-deep-33x129-flip",
         4,
         66,
         258,
         2,
         13,
         17,
         5,
         3,
         1,
         3,
         4,
         2,
         true,
         Act::NHWC,
         Filt::KRSC},
    };
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    requireWmmaLayout(target, {"gfx1250"});
    jitkcContext_t* ctx = nullptr;
    jitkcContextOptions_t copts{};
    copts.structSize = sizeof copts;
    jitkcContextCreate(&copts, &ctx);
    requireJit(ctx, "test_conv_winograd_nd");
    const std::string desc
        = root + "/winograd_nd/kernels/conv_winograd_nd/conv_winograd_nd_fwd.jitkcd.json";
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    const auto catalog = catalogOn(kern, desc, target);
    std::printf("conv_winograd_nd_fwd on %s: %zu knob vectors\n", target.c_str(), catalog.size());
    int failures = catalog.size() == 4 ? 0 : 1;
    int runs = 0;
    // Under the emulator one vector per GEMM row block (chunk is a plan choice: the same kernels; every vector
    // still runs chunks of 37 tiles besides its own).
    EmuSample sample;
    for(const auto& v : catalog)
    {
        if(!sample.keep("bm" + std::to_string(v["gemm_bm"].get<int>())))
            continue;
        Arts arts;
        bool compiled = true;
        for(const char* stage : {"filter", "input", "main", "output"})
        {
            auto sv = v;
            sv["stage"] = stage;
            arts[stage] = compile(ctx, kern, target, sv.dump());
            compiled = compiled && arts[stage] != nullptr;
        }
        {
            auto sv = v;
            sv["stage"] = "output";
            arts["output_fused"] = compile(ctx, kern, target, sv.dump(), FUSED);
            compiled = compiled && arts["output_fused"] != nullptr;
        }
        if(!compiled)
        {
            std::printf("FAIL %s: a stage did not compile\n", v.dump().c_str());
            ++failures;
        }
        else
        {
            for(const auto& c : cases())
            {
                for(const int64_t chunk : {v["chunk"].get<int64_t>(), int64_t{37}})
                {
                    failures += runOne(v.dump(), arts, c, chunk, 0, runs);
                }
            }
            // The fused epilogue: groups and channels-first, and the other layout with a flipped filter and
            // windows wholly in the padding, in chunks that start inside an image.
            for(const auto& c : cases())
            {
                const std::string name = c.name;
                if(name == "nchw-2x4-groups" || name == "nhwc-4x2-flip"
                   || name == "nchw-24x36-past-image")
                {
                    failures += runOne(v.dump(), arts, c, 37, 0, runs, /*fused=*/true);
                }
            }
            // Images past element 2^31: the first vector, once, when the device has the memory.
            if(&v == &catalog.front())
            {
                const Case big{"large-nchw",
                               2,
                               4,
                               4,
                               1,
                               10,
                               12,
                               2,
                               2,
                               4,
                               4,
                               2,
                               4,
                               false,
                               Act::NCHW,
                               Filt::KCRS};
                const int64_t stride = (int64_t{1} << 31) + 4096;
                const size_t need = size_t(stride + 4 * 10 * 12) * 4 * 2 + (size_t{1} << 30);
                size_t freeB = 0, totalB = 0;
                HIP_OK(hipMemGetInfo(&freeB, &totalB));
                if(freeB < need)
                    std::printf("skipped %s: needs %zu bytes\n", big.name, need);
                else
                    failures += runOne(v.dump(), arts, big, 256, stride, runs);
            }
        }
        for(auto& [stage, a] : arts)
            if(a != nullptr)
                jitkcArtifactDestroy(a);
    }
    sample.report("conv_winograd_nd_fwd");
    jitkcKernelDestroy(kern);
    jitkcContextDestroy(ctx);
    std::printf("%d runs, %s\n", runs, failures != 0 ? "FAILED" : "ALL PASS");
    return failures != 0 ? 1 : 0;
}

} // namespace

int main(int argc, char** argv)
{
    return runTest(argc, argv);
}
