// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_igemm_{fwd,bwd}: the implicit-GEMM convolution, forward and backward data, against an f64 CPU reference,
// through the C API JIT. Every config the descriptor ships for the test target (its catalog's base tiles, for each
// dtype, times every legal value of the variant knobs) is compiled; each case then runs on every config whose
// applicability admits it. Cases (packed NDHWC, the original's device cases restated for channels-last):
// 3x3 with tile edges, 1x1, few channels, a narrow reduction, groups with stride, 1-D dilated, 1-D k4 stride 2,
// 3x3x3, asymmetric padding with dilation and stride, groups of 8 and 4 channels (tap packing), 1-D k8 stride 4,
// stride 2 to an output of extent 1 (backward data: dx elements no tap reaches), "same" layers the halo serves,
// and channel counts the k-steps do not divide (flat reduction). The written tensor is poisoned first; a second
// launch must reproduce the bits; every config must run at least once and every case on at least one config.
// Backward data also runs each case with an infinite filter element: dx must sum only the dy positions that
// exist (PyTorch's semantics), so its NaN / inf pattern matches the reference's.
// A last case per direction and dtype puts the last images past element 2^31 (64-bit block bases) on one config of
// each atom family; it runs when the device has the memory.
// On the emulator (JITKC_TEST_CASES=emu, emuPlan) every case runs on each atom that admits it and every knob value
// of each atom runs at least once; only those configs compile. The large case runs in f16 (runLarge).
#include "common/error_budget.h"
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
#include <exception>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace jitkc_test;

namespace
{

using Dims3 = std::array<int64_t, 3>; // d, h, w

struct Case
{
    std::string name;
    int64_t n, c, k, g;
    Dims3 in, filter, pre, post, stride, dil;

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + pre[a] + post[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
    int64_t xElems() const
    {
        return n * in[0] * in[1] * in[2] * c;
    }
    int64_t yElems() const
    {
        const auto o = out();
        return n * o[0] * o[1] * o[2] * k;
    }
    int64_t wElems() const
    {
        return k * filter[0] * filter[1] * filter[2] * (c / g);
    }
};

Case dense(const std::string& name, int64_t c, int64_t k, Dims3 in, Dims3 f, Dims3 pad)
{
    return Case{name, 2, c, k, 1, in, f, pad, pad, {1, 1, 1}, {1, 1, 1}};
}

std::vector<Case> cases()
{
    std::vector<Case> cs;
    cs.push_back(dense("3x3", 24, 40, {1, 13, 11}, {1, 3, 3}, {0, 1, 1}));
    cs.push_back(dense("3x3 wide", 64, 96, {1, 17, 19}, {1, 3, 3}, {0, 1, 1}));
    cs.push_back(dense("1x1", 64, 32, {1, 7, 9}, {1, 1, 1}, {0, 0, 0}));
    cs.push_back(dense("few channels", 3, 16, {1, 17, 15}, {1, 3, 3}, {0, 1, 1}));
    cs.push_back(dense("1x1 narrow reduction", 64, 6, {1, 9, 11}, {1, 1, 1}, {0, 0, 0}));
    cs.push_back(dense("1x1 narrow output", 6, 64, {1, 9, 11}, {1, 1, 1}, {0, 0, 0}));
    auto grouped = dense("groups 4 stride 2", 32, 48, {1, 12, 13}, {1, 3, 3}, {0, 1, 1});
    grouped.g = 4;
    grouped.stride = {1, 2, 2};
    cs.push_back(grouped);
    auto dil1d = dense("1-D dilated", 32, 32, {1, 1, 100}, {1, 1, 7}, {0, 0, 9});
    dil1d.dil = {1, 1, 3};
    cs.push_back(dil1d);
    auto up = dense("1-D k4 stride 2", 16, 16, {1, 1, 50}, {1, 1, 4}, {0, 0, 1});
    up.stride = {1, 1, 2};
    cs.push_back(up);
    cs.push_back(dense("3x3x3", 16, 24, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}));
    auto asym
        = dense("asymmetric padding, dilation, stride", 16, 24, {1, 12, 13}, {1, 5, 3}, {0, 2, 1});
    asym.post = {0, 0, 3};
    asym.dil = {1, 2, 1};
    asym.stride = {1, 1, 2};
    cs.push_back(asym);
    auto g8 = dense("groups of 8", 64, 64, {1, 9, 10}, {1, 3, 3}, {0, 2, 2});
    g8.g = 8;
    g8.dil = {1, 2, 2};
    cs.push_back(g8);
    auto g4 = dense("3x3x3 groups of 4 stride 2", 16, 16, {5, 7, 6}, {3, 3, 3}, {1, 1, 1});
    g4.g = 4;
    g4.stride = {2, 2, 2};
    cs.push_back(g4);
    auto up8 = dense("1-D k8 stride 4", 40, 72, {1, 1, 37}, {1, 1, 8}, {0, 0, 2});
    up8.stride = {1, 1, 4};
    cs.push_back(up8);
    auto toOne = dense("stride 2 to extent 1", 32, 24, {1, 4, 4}, {1, 3, 3}, {0, 0, 0});
    toOne.stride = {1, 2, 2};
    cs.push_back(toOne);
    auto toOneDeep = dense("3x3x3 stride 2 to extent 1", 16, 16, {3, 6, 6}, {3, 3, 3}, {0, 1, 1});
    toOneDeep.stride = {2, 2, 2};
    cs.push_back(toOneDeep);
    cs.push_back(dense("same 3x3 (halo)", 32, 64, {1, 6, 9}, {1, 3, 3}, {0, 1, 1}));
    cs.push_back(dense("same 1-D k5 (halo)", 16, 32, {1, 1, 77}, {1, 1, 5}, {0, 0, 2}));
    cs.push_back(dense("40 channels (flat reduction)", 40, 48, {1, 9, 9}, {1, 3, 3}, {0, 1, 1}));
    cs.push_back(
        dense("24 channels 3x3x3 (flat reduction)", 24, 16, {3, 5, 5}, {3, 3, 3}, {1, 1, 1}));
    return cs;
}

enum class Dir
{
    FWD,
    BWD
};

/// The f64 reference of the tensor the direction writes, by scattering every (output, tap) product:
/// forward y, backward data dx (zero where no tap reaches).
std::vector<double> reference(Dir dir, const Case& cs, const Buf& x, const Buf& w, const Buf& y)
{
    const Dims3 o = cs.out();
    const int64_t cg = cs.c / cs.g;
    const int64_t kg = cs.k / cs.g;
    std::vector<double> out(static_cast<size_t>(dir == Dir::FWD ? cs.yElems() : cs.xElems()), 0.0);
    for(int64_t n = 0; n < cs.n; ++n)
        for(int64_t z = 0; z < o[0]; ++z)
            for(int64_t p = 0; p < o[1]; ++p)
                for(int64_t q = 0; q < o[2]; ++q)
                    for(int64_t t = 0; t < cs.filter[0]; ++t)
                        for(int64_t r = 0; r < cs.filter[1]; ++r)
                            for(int64_t s = 0; s < cs.filter[2]; ++s)
                            {
                                const int64_t id = z * cs.stride[0] - cs.pre[0] + t * cs.dil[0];
                                const int64_t ih = p * cs.stride[1] - cs.pre[1] + r * cs.dil[1];
                                const int64_t iw = q * cs.stride[2] - cs.pre[2] + s * cs.dil[2];
                                if(id < 0 || id >= cs.in[0] || ih < 0 || ih >= cs.in[1] || iw < 0
                                   || iw >= cs.in[2])
                                {
                                    continue;
                                }
                                const int64_t xb
                                    = (((n * cs.in[0] + id) * cs.in[1] + ih) * cs.in[2] + iw)
                                      * cs.c;
                                const int64_t yb = (((n * o[0] + z) * o[1] + p) * o[2] + q) * cs.k;
                                for(int64_t k = 0; k < cs.k; ++k)
                                {
                                    const int64_t g = k / kg;
                                    const int64_t wb = (((k * cs.filter[0] + t) * cs.filter[1] + r)
                                                            * cs.filter[2]
                                                        + s)
                                                       * cg;
                                    for(int64_t c = 0; c < cg; ++c)
                                    {
                                        const double wv = w.get(static_cast<size_t>(wb + c));
                                        const auto xi = static_cast<size_t>(xb + g * cg + c);
                                        const auto yi = static_cast<size_t>(yb + k);
                                        if(dir == Dir::FWD)
                                        {
                                            out[yi] += x.get(xi) * wv;
                                        }
                                        else
                                        {
                                            out[xi] += y.get(yi) * wv;
                                        }
                                    }
                                }
                            }
    return out;
}

std::vector<std::pair<const char*, int64_t>> problemInts(const Case& cs)
{
    const Dims3 o = cs.out();
    return {{"N", cs.n},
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
            {"xcds", 8}};
}

jitkcArgs_t* argsFor(const Case& cs, void* x, void* w, void* y)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "x", x);
    jitkcArgsSetPtr(a, "w", w);
    jitkcArgsSetPtr(a, "y", y);
    for(const auto& [name, v] : problemInts(cs))
    {
        jitkcArgsSetInt(a, name, v);
    }
    return a;
}

/// One compiled config.
struct Config
{
    std::string knobs; // JSON
    std::string atom;
    jitkcArtifact_t* art = nullptr;
    int runs = 0;
    bool planned = false; // emulator: in the plan (compiled)
};

/// The emulator's config features: the atom with each knob value (tile sizes, load width, variant knobs).
std::vector<std::string> featuresOf(const std::string& knobs)
{
    const auto kv = nlohmann::json::parse(knobs);
    const std::string atom = kv["atom"].get<std::string>();
    std::vector<std::string> out;
    for(const auto& [k, v] : kv.items())
    {
        if(k != "atom" && k != "dtype")
        {
            out.push_back(atom + " " + k + "=" + v.dump());
        }
    }
    return out;
}

/// The knob vectors the descriptor ships for @p target and @p dt: its catalog's base tiles times every value
/// of the variant knobs, kept where jitkcCheck accepts them.
std::vector<std::string> catalogFor(jitkcKernel_t* kern,
                                    const nlohmann::json& desc,
                                    const std::string& target,
                                    const std::string& dt)
{
    std::map<std::string, std::vector<nlohmann::json>> domains;
    for(const auto& k : desc["knobs"])
    {
        domains[k["name"].get<std::string>()] = k["values"].get<std::vector<nlohmann::json>>();
    }
    const std::vector<std::string> variants = {"xcd", "halo", "swz", "dma", "pack"};
    std::vector<std::string> out;
    for(const auto& e : desc["hipdnn"]["catalog"])
    {
        const auto dts = e["dtype"].get<std::vector<std::string>>();
        if(std::find(dts.begin(), dts.end(), dt) == dts.end())
        {
            continue;
        }
        std::vector<nlohmann::json> vecs{nlohmann::json::object()};
        for(const auto& v : variants)
        {
            std::vector<nlohmann::json> next;
            for(const auto& base : vecs)
            {
                for(const auto& value : domains[v])
                {
                    auto kv = base;
                    kv[v] = value;
                    next.push_back(kv);
                }
            }
            vecs = next;
        }
        for(auto kv : vecs)
        {
            for(const char* f : {"atom", "bm", "bn", "bk", "wm", "wn", "vec"})
            {
                kv[f] = e[f];
            }
            kv["dtype"] = dt;
            const std::string text = kv.dump();
            jitkcKnobs_t* kn = nullptr;
            jitkcKnobsCreate(kern, &kn);
            jitkcDiag_t* d = nullptr;
            const bool ok = jitkcKnobsSetJson(kn, text.c_str(), &d) == JITKC_STATUS_SUCCESS
                            && jitkcCheck(kern, kn, target.c_str(), &d) == JITKC_STATUS_SUCCESS;
            jitkcKnobsDestroy(kn);
            if(ok)
            {
                out.push_back(text);
            }
        }
    }
    return out;
}

bool compile(jitkcContext_t* ctx, jitkcKernel_t* kern, const std::string& target, Config& cfg)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    jitkcDiag_t* d = nullptr;
    jitkcKnobsSetJson(kn, cfg.knobs.c_str(), &d);
    const jitkcCompileOptions_t opts{
        .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = nullptr, .flags = 0};
    const bool ok
        = jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &cfg.art, &d) == JITKC_STATUS_SUCCESS;
    if(!ok)
    {
        std::fprintf(stderr, "compile %s: %s\n", cfg.knobs.c_str(), jitkcDiagMessage(d));
        cfg.art = nullptr;
    }
    jitkcKnobsDestroy(kn);
    return ok;
}

/// Whether @p cfg's applicability admits the case, without compiling (the emulator's selection).
bool admits(jitkcKernel_t* kern, const std::string& target, const Config& cfg, const Case& cs)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    jitkcArgs_t* a = argsFor(cs, nullptr, nullptr, nullptr);
    const bool ok
        = jitkcKnobsSetJson(kn, cfg.knobs.c_str(), nullptr) == JITKC_STATUS_SUCCESS
          && jitkcKernelCheckArgs(kern, kn, target.c_str(), a, nullptr) == JITKC_STATUS_SUCCESS;
    jitkcArgsDestroy(a);
    jitkcKnobsDestroy(kn);
    return ok;
}

/// The emulator's plan, per case (cases() order) the configs it runs on: a config the case admits runs when it
/// brings a knob value its atom has not run yet or its atom has not served the case yet. So every case runs on
/// every atom that admits it and every knob value of every atom runs at least once. Admission is checked without
/// compiling.
std::vector<std::vector<Config*>>
    emuPlan(jitkcKernel_t* kern, const std::string& target, std::vector<Config>& cfgs)
{
    std::vector<std::vector<Config*>> plan;
    std::set<std::string> seen;
    for(const Case& cs : cases())
    {
        auto& sel = plan.emplace_back();
        std::set<std::string> atoms;
        for(auto& cfg : cfgs)
        {
            if(!admits(kern, target, cfg, cs))
            {
                continue;
            }
            const auto fs = featuresOf(cfg.knobs);
            const bool fresh = std::any_of(
                fs.begin(), fs.end(), [&](const std::string& f) { return !seen.contains(f); });
            if(fresh || !atoms.contains(cfg.atom))
            {
                seen.insert(fs.begin(), fs.end());
                atoms.insert(cfg.atom);
                cfg.planned = true;
                sel.push_back(&cfg);
            }
        }
    }
    return plan;
}

/// Compiles every config (the emulator: the planned ones, two at a time as the context's two workers); the
/// number compiled.
int compileConfigs(jitkcContext_t* ctx,
                   jitkcKernel_t* kern,
                   const std::string& target,
                   std::vector<Config>& cfgs)
{
    if(!emuCases())
    {
        int compiled = 0;
        for(auto& c : cfgs)
        {
            compiled += compile(ctx, kern, target, c) ? 1 : 0;
        }
        return compiled;
    }
    std::atomic<size_t> next{0};
    std::atomic<int> compiled{0};
    std::vector<std::thread> pool;
    for(int t = 0; t < 2; ++t)
    {
        pool.emplace_back([&] {
            for(size_t i = next++; i < cfgs.size(); i = next++)
            {
                if(cfgs[i].planned && compile(ctx, kern, target, cfgs[i]))
                {
                    ++compiled;
                }
            }
        });
    }
    for(auto& t : pool)
    {
        t.join();
    }
    return compiled;
}

/// Launches @p cfg on the case if its applicability admits it; false when not admitted.
bool launch(const Config& cfg, const Case& cs, void* x, void* w, void* y, bool& launched)
{
    jitkcArgs_t* a = argsFor(cs, x, w, y);
    jitkcDiag_t* d = nullptr;
    launched = false;
    bool ok = true;
    if(jitkcArtifactCheckArgs(cfg.art, a, &d) == JITKC_STATUS_SUCCESS)
    {
        launched = true;
        ok = jitkcLaunch(cfg.art, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
        if(!ok)
        {
            std::fprintf(stderr, "launch %s: %s\n", cfg.knobs.c_str(), jitkcDiagMessage(d));
        }
        HIP_OK(hipDeviceSynchronize());
    }
    jitkcArgsDestroy(a);
    return ok;
}

double maxError(const Buf& got, const std::vector<double>& ref)
{
    double e = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        const double v = got.get(i);
        if(!std::isfinite(v))
        {
            return INFINITY;
        }
        e = std::max(e, std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i])));
    }
    return e;
}

void fill(Buf& b, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(size_t i = 0; i < b.n; ++i)
    {
        b.set(i, u(rng));
    }
}

int64_t reductionOf(Dir dir, const Case& cs)
{
    const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
    return taps * (dir == Dir::FWD ? cs.c / cs.g : cs.k / cs.g);
}

/// NaN / infinity class of a value: 0 finite, 1 NaN, 2 +inf, 3 -inf.
int nonFiniteClass(double v)
{
    if(std::isnan(v))
    {
        return 1;
    }
    if(std::isinf(v))
    {
        return v > 0 ? 2 : 3;
    }
    return 0;
}

/// Backward data with an infinite filter element (output channel 0, tap 0, channel 0): dx sums only the dy
/// positions that exist (PyTorch's semantics), so a dx element whose tap 0 falls past the dy edge stays finite,
/// one it reaches is infinite. Every element must match the reference's class, finite ones within tol.
int checkInfFilter(const Case& cs, std::vector<Config*>& cfgs, Buf& x, Buf& w, Buf& y, double tol)
{
    const float keep = static_cast<float>(w.get(0));
    w.set(0, INFINITY);
    w.up();
    const auto ref = reference(Dir::BWD, cs, x, w, y);
    int bad = 0;
    for(Config* cfg : cfgs)
    {
        HIP_OK(hipMemset(x.dev, 0x7f, x.host.size()));
        bool launched = false;
        if(!launch(*cfg, cs, x.dev, w.dev, y.dev, launched) || !launched)
        {
            ++bad;
            std::printf("  FAIL %s: inf filter launch\n", cfg->knobs.c_str());
            continue;
        }
        x.down();
        size_t wrong = 0;
        double err = 0;
        for(size_t i = 0; i < ref.size(); ++i)
        {
            const double v = x.get(i);
            const int cr = nonFiniteClass(ref[i]);
            if(cr != nonFiniteClass(v))
            {
                ++wrong;
            }
            else if(cr == 0)
            {
                err = std::max(err, std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i])));
            }
        }
        if(wrong != 0 || !policy::ErrorBudget(tol).ok(err))
        {
            ++bad;
            std::printf(
                "  FAIL %s: inf filter, %zu elements of the wrong NaN/inf class, max err %.2e\n",
                cfg->knobs.c_str(),
                wrong,
                err);
        }
    }
    w.set(0, keep);
    w.up();
    return bad;
}

/// Every case on every config that admits it (the emulator: on the configs @p plan gives it).
int runCases(Dir dir,
             std::vector<Config>& cfgs,
             const std::vector<std::vector<Config*>>* plan,
             const std::string& dt,
             const std::string& desc)
{
    int failures = 0;
    const std::vector<Case> all = cases();
    for(size_t ci = 0; ci < all.size(); ++ci)
    {
        const Case& cs = all[ci];
        Buf x(dt, static_cast<size_t>(cs.xElems()));
        Buf w(dt, static_cast<size_t>(cs.wElems()));
        Buf y(dt, static_cast<size_t>(cs.yElems()));
        fill(x, 1);
        fill(w, 2);
        fill(y, 3);
        const auto ref = reference(dir, cs, x, w, y);
        Buf& out = dir == Dir::FWD ? y : x;
        Buf& in = dir == Dir::FWD ? x : y;
        in.up();
        w.up();
        const double tol
            = policy::tolerance(desc, "dot", dt, static_cast<long>(reductionOf(dir, cs)));
        int ran = 0;
        int bad = 0;
        double worst = 0;
        std::vector<Config*> admitted;
        std::vector<Config*> sel;
        for(auto& cfg : cfgs)
        {
            sel.push_back(&cfg);
        }
        for(Config* c : plan != nullptr ? (*plan)[ci] : sel)
        {
            Config& cfg = *c;
            if(cfg.art == nullptr)
            {
                continue;
            }
            HIP_OK(hipMemset(out.dev, 0x7f, out.host.size()));
            bool launched = false;
            if(!launch(cfg, cs, x.dev, w.dev, y.dev, launched))
            {
                ++bad;
                continue;
            }
            if(!launched)
            {
                continue;
            }
            ++ran;
            ++cfg.runs;
            admitted.push_back(&cfg);
            out.down();
            const std::vector<uint8_t> first = out.host;
            const double err = maxError(out, ref);
            worst = std::max(worst, err);
            HIP_OK(hipMemset(out.dev, 0x55, out.host.size()));
            bool again = false;
            launch(cfg, cs, x.dev, w.dev, y.dev, again);
            out.down();
            const bool repeat = out.host == first;
            if(!policy::ErrorBudget(tol).ok(err) || !repeat)
            {
                ++bad;
                std::printf("  FAIL %s: max err %.2e%s\n",
                            cfg.knobs.c_str(),
                            err,
                            repeat ? "" : " NOT REPEATABLE");
            }
        }
        if(ran == 0)
        {
            std::printf("%s %-4s %-40s FAIL (no config admits it)\n",
                        dir == Dir::FWD ? "fwd" : "bwd",
                        dt.c_str(),
                        cs.name.c_str());
            ++failures;
            continue;
        }
        if(dir == Dir::BWD)
        {
            bad += checkInfFilter(cs, admitted, x, w, y, tol);
        }
        std::printf("%s %-4s %-40s %3d configs, worst err %.2e %s\n",
                    dir == Dir::FWD ? "fwd" : "bwd",
                    dt.c_str(),
                    cs.name.c_str(),
                    ran,
                    worst,
                    bad == 0 ? "PASS" : "FAIL");
        failures += bad;
    }
    for(const auto& cfg : cfgs)
    {
        if(cfg.art != nullptr && cfg.runs == 0)
        {
            std::printf("  FAIL never admitted by any case: %s\n", cfg.knobs.c_str());
            ++failures;
        }
    }
    return failures;
}

/// The last images start past element 2^31 of x and y (packed, many images): the block bases are 64-bit.
/// Only the last two images are filled and checked; the rest stay zero. The emulator (the 3x3 layer's 2^31
/// outputs are past its reach) runs 1x1 layers whose read tensor alone passes 2^31 and leaves its unchecked
/// images unwritten. The kernel takes no strides (packed only), so big images keep the image count, and with
/// it the outputs, small: forward at stride 256 (one output position of a 256x256 image, 4098 images, 32784
/// outputs), backward data with padding 512 around a 4x4 dx (dy 1028x1028 an image, 256 images, 32768 outputs).
int runLarge(Dir dir, const Config& cfg, const std::string& dt, const std::string& desc)
{
    const int64_t esz = dt == "f32" ? 4 : 2;
    Case cs = dense("images past element 2^31", 8, 8, {1, 32, 32}, {1, 3, 3}, {0, 1, 1});
    if(emuCases() && dir == Dir::FWD)
    {
        cs = dense("x images past 2^31, 1x1 stride 256", 8, 8, {1, 256, 256}, {1, 1, 1}, {0, 0, 0});
        cs.stride = {1, 256, 256};
    }
    else if(emuCases())
    {
        cs = dense("dy images past 2^31, 1x1 pad 512", 8, 8, {1, 4, 4}, {1, 1, 1}, {0, 512, 512});
    }
    cs.n = 1;
    const int64_t readImg = dir == Dir::FWD ? cs.xElems() : cs.yElems();
    cs.n = (int64_t{1} << 31) / readImg + 2;
    const int64_t xImg = cs.xElems() / cs.n;
    const int64_t yImg = cs.yElems() / cs.n;
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>((cs.xElems() + cs.yElems()) * esz) + (size_t{1} << 30);
    const char* d = dir == Dir::FWD ? "fwd" : "bwd";
    if(freeBytes < need)
    {
        std::printf(
            "%s %-4s %-40s skipped (needs %zu MiB)\n", d, dt.c_str(), cs.name.c_str(), need >> 20);
        return 0;
    }
    void* xd = nullptr;
    void* yd = nullptr;
    HIP_OK(hipMalloc(&xd, static_cast<size_t>(cs.xElems() * esz)));
    HIP_OK(hipMalloc(&yd, static_cast<size_t>(cs.yElems() * esz)));
    if(!emuCases() || dir == Dir::BWD)
    {
        HIP_OK(hipMemset(xd, 0, static_cast<size_t>(cs.xElems() * esz)));
    }
    if(!emuCases() || dir == Dir::FWD)
    {
        HIP_OK(hipMemset(yd, 0, static_cast<size_t>(cs.yElems() * esz)));
    }
    // The last two images as a small case of their own (same per-image layout).
    Case tail = cs;
    tail.n = 2;
    Buf xt(dt, static_cast<size_t>(tail.xElems()));
    Buf w(dt, static_cast<size_t>(cs.wElems()));
    Buf yt(dt, static_cast<size_t>(tail.yElems()));
    fill(xt, 4);
    fill(w, 5);
    fill(yt, 6);
    w.up();
    const int64_t first = cs.n - 2;
    auto* xb = static_cast<uint8_t*>(xd) + first * xImg * esz;
    auto* yb = static_cast<uint8_t*>(yd) + first * yImg * esz;
    Buf& inT = dir == Dir::FWD ? xt : yt;
    HIP_OK(hipMemcpy(
        dir == Dir::FWD ? xb : yb, inT.host.data(), inT.host.size(), hipMemcpyHostToDevice));
    bool launched = false;
    const bool ok = launch(cfg, cs, xd, w.dev, yd, launched);
    Buf& outT = dir == Dir::FWD ? yt : xt;
    HIP_OK(hipMemcpy(
        outT.host.data(), dir == Dir::FWD ? yb : xb, outT.host.size(), hipMemcpyDeviceToHost));
    (void)hipFree(xd);
    (void)hipFree(yd);
    if(!ok || !launched)
    {
        std::printf("%s %-4s %-40s FAIL (%s) %s\n",
                    d,
                    dt.c_str(),
                    cs.name.c_str(),
                    launched ? "launch" : "not admitted",
                    cfg.knobs.c_str());
        return 1;
    }
    Buf xr(dt, xt.n);
    Buf yr(dt, yt.n);
    fill(xr, 4);
    fill(yr, 6);
    const auto ref = reference(dir, tail, xr, w, yr);
    const double err = maxError(outT, ref);
    const bool pass
        = policy::ErrorBudget(
              policy::tolerance(desc, "dot", dt, static_cast<long>(reductionOf(dir, cs))))
              .ok(err);
    std::printf("%s %-4s %-40s max err %.2e %s (%s)\n",
                d,
                dt.c_str(),
                cs.name.c_str(),
                err,
                pass ? "PASS" : "FAIL",
                cfg.knobs.c_str());
    return pass ? 0 : 1;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int failures = 0;
    for(const Dir dir : {Dir::FWD, Dir::BWD})
    {
        const std::string name = dir == Dir::FWD ? "conv_igemm_fwd" : "conv_igemm_bwd";
        const std::string desc = root + "/igemm/kernels/conv_igemm/" + name + ".jitkcd.json";
        std::ifstream f(desc);
        const auto json = nlohmann::json::parse(f);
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
            std::vector<Config> cfgs;
            for(const auto& k : catalogFor(kern, json, target, dt))
            {
                Config c;
                c.knobs = k;
                c.atom = nlohmann::json::parse(k)["atom"].get<std::string>();
                cfgs.push_back(c);
            }
            std::vector<std::vector<Config*>> plan;
            if(emuCases())
            {
                plan = emuPlan(kern, target, cfgs);
            }
            const auto planned = static_cast<int>(
                emuCases() ? std::count_if(cfgs.begin(),
                                           cfgs.end(),
                                           [](const Config& c) { return c.planned; })
                           : cfgs.size());
            const int compiled = compileConfigs(ctx, kern, target, cfgs);
            std::printf("%s %s: %zu configs for %s, %d compiled\n",
                        name.c_str(),
                        dt.c_str(),
                        cfgs.size(),
                        target.c_str(),
                        compiled);
            if(emuCases())
            {
                std::printf(
                    "emulator cases (JITKC_TEST_CASES=emu): %s %s: %d of %zu configs (every "
                    "knob value of each atom once, every case on each atom)\n",
                    name.c_str(),
                    dt.c_str(),
                    planned,
                    cfgs.size());
            }
            failures += planned - compiled;
            failures += runCases(dir, cfgs, emuCases() ? &plan : nullptr, dt, desc);
            // The emulator: in f16 (see runLarge).
            const bool large = !emuCases() || dt == "f16";
            std::set<std::string> done;
            for(const auto& c : cfgs)
            {
                const auto kv = nlohmann::json::parse(c.knobs);
                const bool plain
                    = kv["xcd"] == 0 && kv["halo"] == 0 && kv["swz"] == 0 && kv["pack"] == 0;
                if(large && c.art != nullptr && plain && done.insert(c.atom).second)
                {
                    failures += runLarge(dir, c, dt, desc);
                }
            }
            for(auto& c : cfgs)
            {
                if(c.art != nullptr)
                {
                    jitkcArtifactDestroy(c.art);
                }
            }
        }
        jitkcKernelDestroy(kern);
    }
    jitkcContextDestroy(ctx);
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
