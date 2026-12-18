// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_winograd_wrw (Winograd backward weights F(3,r), K5) through the C API JIT, run as the engine runs it: per batch
// slice the x and dy transforms and the GEMM into f32 partials (later slices adding onto them), then the dW pass. Every
// knob vector of the catalog valid on the target runs; cases cover NCHW / NHWC packed and strided views, KCRS and KRSC
// dw, groups, padding 0-2, odd extents, true convolution, one or several slices and splits. Checked against an f64
// reference with the original's dynamic-tolerance band (K products per dW element, sigma = sqrt(K mean(x^2)
// mean(dy^2)); fp16 lambda 12, bf16 the same absolute level, fp32 summation c 4). dw is poisoned first, and a second
// run over a re-poisoned workspace must reproduce it bit for bit. Each vector's first case runs again with
// infinities and a NaN in x and dy: non-finite dW elements must match PyTorch's (the padding's zeros multiplied),
// finite ones the band. A last case puts x and dy past element 2^31. Under
// the emulator (emuCases()) one vector per class (atom, dtype, operand type, r) runs every case.
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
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

std::vector<nlohmann::json>
    catalogOn(const jitkcKernel_t* kern, const std::string& desc, const std::string& target)
{
    std::ifstream f(desc);
    const auto d = nlohmann::json::parse(f);
    std::map<std::string, nlohmann::json> out;
    for(const auto& kv : d["hipdnn"]["catalog"])
    {
        const auto kn = knobsOf(kern, kv.dump());
        if(kn && jitkcCheck(kern, kn.get(), target.c_str(), nullptr) == JITKC_STATUS_SUCCESS)
        {
            out[kv.dump()] = kv;
        }
    }
    std::vector<nlohmann::json> v;
    for(auto& [k, j] : out)
    {
        v.push_back(j);
    }
    return v;
}

std::map<std::string, jitkcArtifact_t*> compileAll(jitkcContext_t* ctx,
                                                   const jitkcKernel_t* kern,
                                                   const std::string& target,
                                                   const std::vector<std::string>& vectors)
{
    std::map<std::string, jitkcArtifact_t*> out;
    std::mutex m;
    std::atomic<size_t> next{0};
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    std::vector<std::thread> pool;
    for(unsigned t = 0; t < threads; ++t)
    {
        pool.emplace_back([&] {
            for(size_t i = next++; i < vectors.size(); i = next++)
            {
                const auto kn = knobsOf(kern, vectors[i]);
                jitkcArtifact_t* art = nullptr;
                jitkcDiag_t* d = nullptr;
                const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                                 .emit = 0,
                                                 .fusionJson = nullptr,
                                                 .flags = 0};
                if(!kn
                   || jitkcCompile(ctx, kern, kn.get(), target.c_str(), &opts, &art, &d)
                          != JITKC_STATUS_SUCCESS)
                {
                    std::fprintf(stderr,
                                 "compile %s: %s\n",
                                 vectors[i].c_str(),
                                 d != nullptr ? jitkcDiagMessage(d) : "bad knobs");
                    jitkcDiagDestroy(d);
                    art = nullptr;
                }
                const std::lock_guard<std::mutex> lock(m);
                out[vectors[i]] = art;
            }
        });
    }
    for(auto& t : pool)
    {
        t.join();
    }
    return out;
}

enum class Act
{
    NCHW,
    NHWC,
    VIEW,
};

struct Case
{
    const char* name;
    int n, c, k, g, h, w, pad;
    bool flip;
    Act act;
    bool dwKrsc;
    bool sliceEach; // one image a slice
    int splits; // splits wanted
    int p() const
    {
        return h + 2 * pad - 2;
    }
    int q() const
    {
        return w + 2 * pad - 2;
    }
};

using S4 = std::array<int64_t, 4>;

S4 actStrides(Act a, int64_t c, int64_t h, int64_t w)
{
    if(a == Act::NCHW)
        return {c * h * w, h * w, w, 1};
    if(a == Act::NHWC)
        return {h * w * c, 1, w * c, c};
    const int64_t row = w + 3, chan = row * h + 5;
    return {chan * c + 7, chan, row, 1};
}

int64_t spanOf(const S4& s, int64_t n, int64_t c, int64_t h, int64_t w)
{
    return (n - 1) * s[0] + (c - 1) * s[1] + (h - 1) * s[2] + (w - 1) * s[3] + 1;
}

struct HostT
{
    std::string dt;
    std::vector<uint8_t> bytes;
    float get(int64_t off) const
    {
        if(dt == "f32")
        {
            float v;
            std::memcpy(&v, &bytes[off * 4], 4);
            return v;
        }
        uint16_t b;
        std::memcpy(&b, &bytes[off * 2], 2);
        return fromBits(b, dt);
    }
    void set(int64_t off, float v)
    {
        if(dt == "f32")
        {
            std::memcpy(&bytes[off * 4], &v, 4);
        }
        else
        {
            const uint16_t b = toBits(v, dt);
            std::memcpy(&bytes[off * 2], &b, 2);
        }
    }
};

int64_t at(const S4& s, int64_t a, int64_t b, int64_t c, int64_t d)
{
    return a * s[0] + b * s[1] + c * s[2] + d * s[3];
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
    char* at(size_t off) const
    {
        return static_cast<char*>(p) + off;
    }
};

struct Bound
{
    std::vector<std::pair<std::string, const void*>> ptrs;
    std::vector<std::pair<std::string, int64_t>> ints;
};

bool launch(jitkcArtifact_t* art, const Bound& b, std::string* why)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    for(const auto& [n, p] : b.ptrs)
        jitkcArgsSetPtr(a, n.c_str(), p);
    for(const auto& [n, v] : b.ints)
        jitkcArgsSetInt(a, n.c_str(), v);
    jitkcDiag_t* d = nullptr;
    const bool ok = jitkcLaunch(art, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
    if(!ok && why != nullptr)
        *why = d != nullptr ? jitkcDiagMessage(d) : "launch failed";
    jitkcDiagDestroy(d);
    jitkcArgsDestroy(a);
    return ok;
}

int64_t cdiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

std::string stageVec(nlohmann::json v, const char* stage)
{
    v["stage"] = stage;
    return v.dump();
}

int runOne(const std::string& name,
           const nlohmann::json& v,
           const std::map<std::string, jitkcArtifact_t*>& arts,
           const Case& c,
           int64_t bigStride,
           int& runs,
           bool special = false)
{
    const std::string dt = v["dtype"];
    const int r = v["r"];
    const std::string op = v["optype"];
    const size_t eb = dt == "f32" ? 4 : 2, ob = op == "f32" ? 4 : 2;
    const int P = c.p(), Q = c.q(), cg = c.c / c.g, kg = c.k / c.g;
    S4 xs = actStrides(c.act, c.c, c.h, c.w);
    S4 ys = actStrides(c.act, c.k, P, Q);
    if(bigStride > 0)
    {
        xs[0] = bigStride;
        ys[0] = bigStride;
    }
    const S4 ws = c.dwKrsc ? S4{9 * cg, 1, 3 * cg, cg} : S4{9 * cg, 9, 3, 1};
    const int64_t xspan = spanOf(xs, c.n, c.c, c.h, c.w), yspan = spanOf(ys, c.n, c.k, P, Q);
    const int64_t wspan = int64_t(c.k) * 9 * cg;
    std::mt19937 rng(77 + c.n + c.c * 3 + c.k * 5);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    HostT x{dt, std::vector<uint8_t>(xspan * eb)}, dy{dt, std::vector<uint8_t>(yspan * eb)},
        dw{dt, std::vector<uint8_t>(wspan * eb)};
    double sx = 0, sy = 0;
    for(int n = 0; n < c.n; ++n)
        for(int ch = 0; ch < c.c; ++ch)
            for(int i = 0; i < c.h; ++i)
                for(int j = 0; j < c.w; ++j)
                {
                    x.set(at(xs, n, ch, i, j), uni(rng));
                    const double v2 = x.get(at(xs, n, ch, i, j));
                    sx += v2 * v2;
                }
    for(int n = 0; n < c.n; ++n)
        for(int ch = 0; ch < c.k; ++ch)
            for(int i = 0; i < P; ++i)
                for(int j = 0; j < Q; ++j)
                {
                    dy.set(at(ys, n, ch, i, j), uni(rng));
                    const double v2 = dy.get(at(ys, n, ch, i, j));
                    sy += v2 * v2;
                }
    if(special)
    {
        // Non-finite twin (after the tolerance's moments, which stay the finite data's): an infinity next to the
        // padding and a NaN in x, a negative infinity in dy. A non-finite dW element must come back as PyTorch's
        // (the padding's zeros multiplied, 0 x inf = NaN), and no finite one may turn non-finite.
        x.set(at(xs, 0, 0, 0, 0), INFINITY);
        x.set(at(xs, c.n - 1, c.c / 2, c.h / 2, c.w / 3), NAN);
        dy.set(at(ys, 0, c.k - 1, P - 1, Q / 2), -INFINITY);
    }
    // Reference dw[k][c][u][v] (correlation taps; the graph's tap is reflected under true convolution). PyTorch's
    // weight gradient of the padded input: the padding's zeros multiply dy.
    std::vector<double> ref(size_t(c.k) * cg * 9, 0.0);
    for(int k = 0; k < c.k; ++k)
    {
        const int g = k / kg;
        for(int ch = 0; ch < cg; ++ch)
            for(int u = 0; u < 3; ++u)
                for(int vv = 0; vv < 3; ++vv)
                {
                    double s = 0;
                    for(int n = 0; n < c.n; ++n)
                        for(int i = 0; i < P; ++i)
                        {
                            const int hh = i + u - c.pad;
                            for(int j = 0; j < Q; ++j)
                            {
                                const int ww = j + vv - c.pad;
                                const double d = dy.get(at(ys, n, k, i, j));
                                if(hh < 0 || hh >= c.h || ww < 0 || ww >= c.w)
                                {
                                    s += d * 0.0;
                                    continue;
                                }
                                s += d * x.get(at(xs, n, g * cg + ch, hh, ww));
                            }
                        }
                    const int gu = c.flip ? 2 - u : u, gv = c.flip ? 2 - vv : vv;
                    ref[(size_t(k) * cg + ch) * 9 + gu * 3 + gv] = s;
                }
    }
    const double red = double(c.n) * P * Q;
    const double sigma = std::sqrt(red * (sx / (double(c.n) * c.c * c.h * c.w))
                                   * (sy / (double(c.n) * c.k * P * Q)));
    double eps = std::ldexp(1.0, -7), lambda = 1.5;
    if(dt == "f32")
    {
        eps = std::ldexp(1.0, -23);
        lambda = 0.0;
    }
    else if(dt == "f16")
    {
        eps = std::ldexp(1.0, -10);
        lambda = 12.0;
    }
    const double summation = (dt == "f32" ? 4.0 : 1.0) * std::sqrt(red) * std::ldexp(1.0, -24);
    const double minNormal = dt == "f16" ? std::ldexp(1.0, -14) : std::ldexp(1.0, -126);

    // The plan.
    const int64_t A = r + 2, Pn = A * A;
    const int64_t th = cdiv(P, r), tw = cdiv(Q, r), perImage = th * tw;
    const int slice = c.sliceEach ? 1 : c.n;
    const int64_t ldt = cdiv(slice * perImage, 64) * 64;
    int64_t splits = std::clamp<int64_t>(c.splits, 1, ldt / 64);
    const int64_t splitTiles = cdiv(cdiv(ldt, splits), 64) * 64;
    splits = cdiv(ldt, splitTiles);
    Dev dx(x.bytes.size()), ddy(dy.bytes.size()), ddw(dw.bytes.size());
    Dev du(size_t(c.g) * Pn * kg * ldt * ob), dv(size_t(c.g) * Pn * cg * ldt * ob),
        dpart(size_t(splits) * c.g * Pn * kg * cg * 4);
    // The whole spans, or under the emulator only the images of the 2^31 case (its gaps are never read; the
    // emulator moves memory slowly).
    const auto upload = [&](const Dev& d, const HostT& t, const S4& s, int64_t span) {
        if(bigStride > 0 && emuCases())
        {
            const auto img = size_t(span - (c.n - 1) * s[0]) * eb;
            for(int i = 0; i < c.n; ++i)
            {
                const auto off = size_t(i * s[0]) * eb;
                HIP_OK(hipMemcpy(d.at(off), t.bytes.data() + off, img, hipMemcpyHostToDevice));
            }
            return;
        }
        HIP_OK(hipMemcpy(d.p, t.bytes.data(), t.bytes.size(), hipMemcpyHostToDevice));
    };
    upload(dx, x, xs, xspan);
    upload(ddy, dy, ys, yspan);
    const auto bound = [&](int64_t ni, int64_t n0, bool acc) {
        Bound b;
        b.ptrs = {{"x", dx.at(size_t(n0) * xs[0] * eb)},
                  {"dy", ddy.at(size_t(n0) * ys[0] * eb)},
                  {"dw", ddw.p},
                  {"u", du.p},
                  {"v", dv.p},
                  {"part", dpart.p}};
        b.ints = {{"ni", ni},
                  {"C", c.c},
                  {"K", c.k},
                  {"G", c.g},
                  {"H", c.h},
                  {"W", c.w},
                  {"P", P},
                  {"Q", Q},
                  {"pad_h", c.pad},
                  {"pad_w", c.pad},
                  {"th", th},
                  {"tw", tw},
                  {"tiles", ni * perImage},
                  {"ldt", ldt},
                  {"flip", c.flip ? 1 : 0},
                  {"splits", splits},
                  {"split_tiles", splitTiles},
                  {"accumulate", acc ? 1 : 0},
                  {"x_sn", xs[0]},
                  {"x_sc", xs[1]},
                  {"x_sh", xs[2]},
                  {"x_sw", xs[3]},
                  {"y_sn", ys[0]},
                  {"y_sk", ys[1]},
                  {"y_sp", ys[2]},
                  {"y_sq", ys[3]},
                  {"w_sk", ws[0]},
                  {"w_sc", ws[1]},
                  {"w_sh", ws[2]},
                  {"w_sw", ws[3]}};
        return b;
    };
    const auto art = [&](const char* st) { return arts.at(stageVec(v, st)); };
    for(const char* st : {"x", "dy", "main", "out"})
    {
        if(art(st) == nullptr)
        {
            std::printf("FAIL %s %s: stage %s did not compile\n", c.name, v.dump().c_str(), st);
            return 1;
        }
    }
    std::vector<uint8_t> first;
    for(int rep = 0; rep < 2; ++rep)
    {
        HIP_OK(hipMemset(ddw.p, 0xff, ddw.bytes));
        HIP_OK(hipMemset(du.p, rep == 0 ? 0x7f : 0x5a, du.bytes));
        HIP_OK(hipMemset(dv.p, rep == 0 ? 0x7f : 0x5a, dv.bytes));
        HIP_OK(hipMemset(dpart.p, rep == 0 ? 0x7f : 0x5a, dpart.bytes));
        std::string why;
        bool ok = true;
        for(int n0 = 0; ok && n0 < c.n; n0 += slice)
        {
            const int ni = std::min(slice, c.n - n0);
            const Bound b = bound(ni, n0, n0 > 0);
            ok = launch(art("x"), b, &why) && launch(art("dy"), b, &why)
                 && launch(art("main"), b, &why);
        }
        // The dW pass takes the whole batch as ni (its non-finite fix-up sums over it), as the engine's plan.
        Bound out = bound(slice, 0, false);
        for(auto& [n, val] : out.ints)
            if(n == "ni")
                val = c.n;
        ok = ok && launch(art("out"), out, &why);
        HIP_OK(hipDeviceSynchronize());
        if(!ok)
        {
            std::printf("FAIL %s %s %s: %s\n", name.c_str(), c.name, v.dump().c_str(), why.c_str());
            return 1;
        }
        std::vector<uint8_t> got(ddw.bytes);
        HIP_OK(hipMemcpy(got.data(), ddw.p, ddw.bytes, hipMemcpyDeviceToHost));
        if(rep == 0)
            first = std::move(got);
        else if(got != first)
        {
            std::printf("FAIL %s %s %s: a rerun differs\n", name.c_str(), c.name, v.dump().c_str());
            return 1;
        }
    }
    ++runs;
    dw.bytes.assign(first.begin(), first.begin() + dw.bytes.size());
    int bad = 0;
    for(int k = 0; k < c.k; ++k)
        for(int ch = 0; ch < cg; ++ch)
            for(int u = 0; u < 3; ++u)
                for(int vv = 0; vv < 3; ++vv)
                {
                    const double got = dw.get(at(ws, k, ch, u, vv));
                    const double want = ref[(size_t(k) * cg + ch) * 9 + u * 3 + vv];
                    if(!std::isfinite(want))
                    {
                        const bool same = std::isnan(want) ? std::isnan(got) : got == want;
                        if(!same && ++bad <= 3)
                            std::printf(
                                "  at k%d c%d (%d,%d): got %g want %g\n", k, ch, u, vv, got, want);
                        continue;
                    }
                    const double tol
                        = (2.0 * eps + (dt == "f32" ? summation : 0.0)) * std::fabs(want)
                          + (summation + lambda * eps) * sigma + minNormal;
                    if(!(std::fabs(got - want) <= tol) && ++bad <= 3)
                        std::printf("  at k%d c%d (%d,%d): got %g want %g tol %g\n",
                                    k,
                                    ch,
                                    u,
                                    vv,
                                    got,
                                    want,
                                    tol);
                }
    if(bad > 0)
    {
        std::printf("FAIL %s %s%s %s: %d dw elements off\n",
                    name.c_str(),
                    c.name,
                    special ? " (non-finite)" : "",
                    v.dump().c_str(),
                    bad);
        return 1;
    }
    return 0;
}

std::vector<Case> cases()
{
    // name, n, c, k, g, h, w, pad, flip, act, dwKrsc, sliceEach, splits
    return {
        {"nchw-pad1", 2, 16, 24, 1, 14, 14, 1, false, Act::NCHW, false, false, 1},
        {"nchw-split3-flip", 2, 8, 16, 1, 13, 11, 1, true, Act::NCHW, false, false, 3},
        {"nhwc-krsc-groups", 2, 16, 32, 2, 10, 12, 1, false, Act::NHWC, true, false, 2},
        {"view-pad0-slices", 3, 12, 20, 1, 9, 10, 0, false, Act::VIEW, false, true, 2},
        {"nchw-pad2-deep", 4, 40, 36, 1, 16, 16, 2, false, Act::NCHW, true, true, 1},
        // 4608 products a dW element: fp32 F(3,4) runs (several GEMM steps a split: the two-level sum).
        {"nchw-long", 8, 8, 12, 1, 24, 24, 1, false, Act::NCHW, false, false, 1},
    };
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    const std::string desc = root + "/winograd/kernels/conv_winograd/conv_winograd_wrw.jitkcd.json";
    jitkcContext_t* ctx = nullptr;
    jitkcContextOptions_t copts{};
    copts.structSize = sizeof copts;
    copts.workerPoolSize = std::max(2u, std::min(16u, std::thread::hardware_concurrency() / 2));
    jitkcContextCreate(&copts, &ctx);
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    const auto catalog = catalogOn(kern, desc, target);
    std::printf("conv_winograd_wrw on %s: %zu knob vectors\n", target.c_str(), catalog.size());
    if(catalog.empty())
        return SKIP_EXIT;
    // The vectors that run: all, or under the emulator one per class (atom, dtype, operand type, F(3,r)); the GEMM
    // block, step and thread-tile extents are tile sizes. The 2^31 case's vector (first f16 of each atom) runs too.
    EmuSample sample;
    std::vector<nlohmann::json> plan;
    for(const auto& v : catalog)
    {
        const std::string cls = v["atom"].get<std::string>() + "/" + v["dtype"].get<std::string>()
                                + "/" + v["optype"].get<std::string>() + "/r"
                                + std::to_string(v["r"].get<int>());
        if(sample.keep(cls))
            plan.push_back(v);
    }
    std::vector<std::string> vecs;
    std::set<std::string> atoms;
    for(const auto& v : catalog)
    {
        const bool big = v["dtype"] == "f16" && atoms.insert(v["atom"]).second;
        if(!big && std::find(plan.begin(), plan.end(), v) == plan.end())
            continue;
        for(const char* st : {"x", "dy", "main", "out"})
            vecs.push_back(stageVec(v, st));
    }
    const auto arts = compileAll(ctx, kern, target, vecs);
    int failures = 0, runs = 0;
    for(const auto& v : plan)
    {
        bool twin = false;
        for(const auto& c : cases())
        {
            // fp32 F(3,4) needs 2048 products per dW element (the engine's rule).
            if(v["dtype"] == "f32" && v["r"] == 4
               && c.n * (c.h + 2 * c.pad - 2) * (c.w + 2 * c.pad - 2) < 2048)
                continue;
            failures += runOne("wrw", v, arts, c, 0, runs);
            // Its first case again with non-finite inputs (PyTorch's NaN / Inf).
            if(!twin)
                failures += runOne("wrw", v, arts, c, 0, runs, true);
            twin = true;
        }
    }
    sample.report("conv_winograd_wrw");
    // Past element 2^31: x and dy images 2^31 + 4096 elements apart (f16, the first catalog vector of each atom).
    std::set<std::string> done;
    for(const auto& v : catalog)
    {
        if(v["dtype"] != "f16" || done.count(v["atom"]) != 0)
            continue;
        done.insert(v["atom"]);
        const int64_t big = (int64_t{1} << 31) + 4096;
        size_t freeB = 0, totalB = 0;
        HIP_OK(hipMemGetInfo(&freeB, &totalB));
        if(freeB < size_t(big) * 2 * 2 * 2 + (size_t{1} << 30))
        {
            std::printf("skipped the 2^31 case: device memory\n");
            break;
        }
        const Case big2{"large", 2, 8, 8, 1, 10, 10, 1, false, Act::NCHW, false, false, 1};
        failures += runOne("wrw", v, arts, big2, big, runs);
        std::printf("ran %s past 2^31\n", v.dump().c_str());
    }
    for(auto& [k, a] : arts)
        if(a != nullptr)
            jitkcArtifactDestroy(a);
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
