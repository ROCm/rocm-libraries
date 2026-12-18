// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_igemm_{fwd,bwd}, the K1b forms: backward data reading the engine's staged [g][tap][c][k] filter
// (wdirect 0) and split-K (split 1: fp32 partial slabs through the output pointer, summed here in split
// order), against an f64 CPU reference, through the C API JIT. Every staged-filter config the descriptor ships
// for the test target is compiled, and one split config per atom and variant set; each case then runs on every
// config whose applicability admits it (split configs at 2, 3 and 5 splits). The cases are test_conv_igemm's.
// The written tensor (or slabs) is poisoned first; a second launch must reproduce the bits; every config must
// run at least once and every case on at least one config. Backward data also runs each case with an infinite
// filter element (dx sums only the dy positions that exist, PyTorch's semantics: every element's NaN / inf class
// must match the reference's, split slabs summed first), and, through the staged filter, a case whose last images
// start past element 2^31 on one config of each atom family.
// On the emulator (JITKC_TEST_CASES=emu, emuPlan) every case runs on each atom that admits it and every knob value
// of each atom runs at least once; only those configs compile. The large case runs in f16 and TF32 (runLarge).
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
#include <memory>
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
    auto g16 = dense("groups of 16 (fused 16)", 64, 64, {1, 9, 10}, {1, 3, 3}, {0, 1, 1});
    g16.g = 16;
    cs.push_back(g16);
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
    // Col2im's regime: a "valid" 3x3x3 layer over a map a few positions wide (dy far smaller than dx).
    cs.push_back(dense("valid 3x3x3 small map (col2im)", 16, 24, {4, 5, 4}, {3, 3, 3}, {0, 0, 0}));
    // Patch convolutions (filter equal to the stride, no padding, whole patches): the patch view.
    auto rgb = dense("patch 4x4 RGB", 3, 16, {1, 16, 12}, {1, 4, 4}, {0, 0, 0});
    rgb.stride = {1, 4, 4};
    cs.push_back(rgb);
    auto p2 = dense("patch 2x2", 16, 24, {1, 8, 10}, {1, 2, 2}, {0, 0, 0});
    p2.stride = {1, 2, 2};
    cs.push_back(p2);
    // Patch reductions S C of 8 (whole taps a 16-wide k-step, pack 1) and 24 (flat, pack 2); backward
    // data's patch view reduces over the 8 output channels (pack 1 at a 16-wide k-step).
    auto p4 = dense("patch 2x2, 4 channels", 4, 8, {1, 8, 8}, {1, 2, 2}, {0, 0, 0});
    p4.stride = {1, 2, 2};
    cs.push_back(p4);
    auto p12 = dense("patch 2x2, 12 channels", 12, 24, {1, 6, 8}, {1, 2, 2}, {0, 0, 0});
    p12.stride = {1, 2, 2};
    cs.push_back(p12);
    auto p3 = dense("patch 2x2x2", 8, 16, {4, 6, 6}, {2, 2, 2}, {0, 0, 0});
    p3.stride = {2, 2, 2};
    cs.push_back(p3);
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

/// Arguments of one launch: the problem, the pointers, and the split count (split configs).
jitkcArgs_t* argsFor(const Case& cs, void* x, void* w, void* y, int64_t splits)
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
    jitkcArgsSetInt(a, "splits", splits);
    return a;
}

/// One compiled config.
struct Config
{
    std::string knobs; // JSON
    std::string atom;
    bool split = false;
    bool staged = false; // backward data reading the staged [g][tap][c][k] filter
    std::string math; // the TF32-class descriptors' knob (bf16x3, xf32); empty for the exact ones
    bool columns = false; // backward data's col2im form (patch 3): fp32 columns, summed here
    int64_t fuse = 0; // group fusion: the expanded filter, G / fuse groups
    bool cf = false; // the output written packed channels-first (read back into channels-last here)
    bool cfx = false; // the gathered input read packed channels-first (launch passes such a copy)
    bool backward = false;
    size_t eb = 0; // element bytes
    jitkcArtifact_t* art = nullptr;
    int runs = 0;
    bool planned = false; // emulator: in the plan (compiled)
};

/// The emulator's config features: the atom with each knob value (tile sizes, load width, variant and K1b knobs).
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

/// The knob vectors of the K1b forms the descriptor ships for @p target and @p dt: its catalog's base
/// tiles times every legal value of the variant knobs, kept where jitkcCheck accepts them and a K1b knob is
/// on (backward data wdirect 0, or split 1; the rest is test_conv_igemm's). Split vectors are sampled: one
/// per (atom, variant set, vector width).
std::vector<std::string> catalogFor(jitkcKernel_t* kern,
                                    const nlohmann::json& desc,
                                    const std::string& target,
                                    const std::string& dt,
                                    bool backward,
                                    bool everything)
{
    std::map<std::string, std::vector<nlohmann::json>> domains;
    for(const auto& k : desc["knobs"])
    {
        domains[k["name"].get<std::string>()] = k["values"].get<std::vector<nlohmann::json>>();
    }
    std::vector<std::string> variants
        = {"xcd", "halo", "swz", "dma", "pack", "split", "patch", "fuse", "cf", "cfx"};
    if(backward)
    {
        variants.emplace_back("wdirect");
    }
    std::vector<std::string> out;
    std::set<std::string> sampled;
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
            // A knob the catalog entry pins (patch 2 on the patch-tile tiles) takes only that value, as
            // `jitkc hipdnn` expands the catalog.
            const std::vector<nlohmann::json> values
                = e.contains(v) ? std::vector<nlohmann::json>{e[v]} : domains[v];
            std::vector<nlohmann::json> next;
            for(const auto& base : vecs)
            {
                for(const auto& value : values)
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
            const bool split = kv["split"] == 1;
            const bool flex = e.contains("flex") && e["flex"] != 0;
            const bool staged = backward && kv["wdirect"] == 0;
            const bool patch = kv["patch"] != 0 || kv["fuse"] != 0 || kv["cf"] != 0
                               || (kv.contains("cfx") && kv["cfx"] != 0);
            if(!split && !staged && !flex && !patch && !everything)
            {
                continue;
            }
            for(const char* f : {"atom", "bm", "bn", "bk", "wm", "wn", "vec", "math", "flex"})
            {
                if(e.contains(f))
                {
                    kv[f] = e[f];
                }
            }
            kv["dtype"] = dt;
            const std::string text = kv.dump();
            jitkcKnobs_t* kn = nullptr;
            jitkcKnobsCreate(kern, &kn);
            jitkcDiag_t* d = nullptr;
            const bool ok = jitkcKnobsSetJson(kn, text.c_str(), &d) == JITKC_STATUS_SUCCESS
                            && jitkcCheck(kern, kn, target.c_str(), &d) == JITKC_STATUS_SUCCESS;
            jitkcKnobsDestroy(kn);
            if(!ok)
            {
                continue;
            }
            if(split && !everything && !flex)
            {
                const std::string key = kv["atom"].dump() + kv["xcd"].dump() + kv["halo"].dump()
                                        + kv["swz"].dump() + kv["dma"].dump() + kv["pack"].dump()
                                        + (backward ? kv["wdirect"].dump() : "")
                                        + (kv["vec"] == 1 ? "v1" : "");
                if(!sampled.insert(key).second)
                {
                    continue;
                }
            }
            out.push_back(text);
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

/// Launches @p cfg on the case if its applicability admits it; false on a launch failure.
bool launch(
    const Config& cfg, const Case& cs, void* x, void* w, void* y, int64_t splits, bool& launched)
{
    launched = false;
    if(cfg.fuse > 0 && cs.g % cfg.fuse != 0)
    {
        return true; // the engine's plan declines it
    }
    // A cfx config reads the gathered input (forward x, backward data dy) packed channels-first: a
    // channels-first copy of the channels-last tensor.
    void* cfIn = nullptr;
    if(cfg.cfx)
    {
        const int64_t chans = cfg.backward ? cs.k : cs.c;
        const Dims3 sp = cfg.backward ? cs.out() : cs.in;
        const int64_t pix = sp[0] * sp[1] * sp[2];
        const size_t eb = cfg.eb;
        const size_t bytes = static_cast<size_t>(cs.n * chans * pix) * eb;
        std::vector<uint8_t> cl(bytes), cf(bytes);
        HIP_OK(hipMemcpy(cl.data(), cfg.backward ? y : x, bytes, hipMemcpyDeviceToHost));
        for(int64_t i = 0; i < cs.n; ++i)
            for(int64_t p = 0; p < pix; ++p)
                for(int64_t c = 0; c < chans; ++c)
                {
                    std::memcpy(&cf[static_cast<size_t>((i * chans + c) * pix + p) * eb],
                                &cl[static_cast<size_t>((i * pix + p) * chans + c) * eb],
                                eb);
                }
        HIP_OK(hipMalloc(&cfIn, bytes));
        HIP_OK(hipMemcpy(cfIn, cf.data(), bytes, hipMemcpyHostToDevice));
        (cfg.backward ? y : x) = cfIn;
    }
    jitkcArgs_t* a = argsFor(cs, x, w, y, splits);
    if(cfg.fuse > 0)
    {
        jitkcArgsSetInt(a, "G", cs.g / cfg.fuse); // the engine passes the fused group count
    }
    jitkcDiag_t* d = nullptr;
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
    if(cfIn != nullptr)
    {
        HIP_OK(hipFree(cfIn));
    }
    return ok;
}

/// Whether @p cfg's applicability admits the case (split configs: at any of their split counts), without
/// compiling (the emulator's plan): launch()'s arguments, checked against the kernel.
bool admits(jitkcKernel_t* kern, const std::string& target, const Config& cfg, const Case& cs)
{
    if(cfg.fuse > 0 && cs.g % cfg.fuse != 0)
    {
        return false;
    }
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    bool ok = false;
    if(jitkcKnobsSetJson(kn, cfg.knobs.c_str(), nullptr) == JITKC_STATUS_SUCCESS)
    {
        for(const int64_t splits :
            cfg.split ? std::vector<int64_t>{2, 3, 5} : std::vector<int64_t>{1})
        {
            jitkcArgs_t* a = argsFor(cs, nullptr, nullptr, nullptr, splits);
            if(cfg.fuse > 0)
            {
                jitkcArgsSetInt(a, "G", cs.g / cfg.fuse);
            }
            ok = ok
                 || jitkcKernelCheckArgs(kern, kn, target.c_str(), a, nullptr)
                        == JITKC_STATUS_SUCCESS;
            jitkcArgsDestroy(a);
        }
    }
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

void fill(Buf& b, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(size_t i = 0; i < b.n; ++i)
    {
        b.set(i, u(rng));
    }
}

/// The engine's staged backward-data filter: K T R S C/g -> [g][tap][c][k], the bits unchanged.
void stageFilter(const Case& cs, const Buf& w, Buf& st)
{
    const int64_t cg = cs.c / cs.g;
    const int64_t kg = cs.k / cs.g;
    const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
    const size_t esz = w.esz();
    for(int64_t g = 0; g < cs.g; ++g)
        for(int64_t t = 0; t < taps; ++t)
            for(int64_t c = 0; c < cg; ++c)
                for(int64_t k = 0; k < kg; ++k)
                {
                    const auto from = static_cast<size_t>(((g * kg + k) * taps + t) * cg + c);
                    const auto to = static_cast<size_t>(((g * taps + t) * cg + c) * kg + k);
                    std::memcpy(&st.host[to * esz], &w.host[from * esz], esz);
                }
}

int64_t reductionOf(Dir dir, const Case& cs)
{
    const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
    return taps * (dir == Dir::FWD ? cs.c / cs.g : cs.k / cs.g);
}

/// The output of one launch, as doubles: the written tensor, or (split) its slabs summed in order;
/// nullopt-like INFINITY entries where an element (or a partial) is not finite.
/// The filters a run may read: the graph's K T R S C/g, the staged [g][tap][c][k] copy, and group
/// fusion's expanded copies (conv_igemm_expand on the host: F groups as one block-diagonal group, packed
/// K T R S (F C/g)), built on first use from the graph filter's current host values.
struct Filters
{
    const Case& cs;
    Buf& w;
    Buf& st;
    std::map<int64_t, std::unique_ptr<Buf>> fused;

    void* forConfig(const Config& cfg)
    {
        if(cfg.fuse > 0)
        {
            auto& e = fused[cfg.fuse];
            if(!e)
            {
                const int64_t f = cfg.fuse;
                const int64_t cg = cs.c / cs.g;
                const int64_t kg = cs.k / cs.g;
                const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
                e = std::make_unique<Buf>(w.dt, static_cast<size_t>(cs.k * taps * f * cg));
                for(int64_t k = 0; k < cs.k; ++k)
                    for(int64_t t = 0; t < taps; ++t)
                        for(int64_t fc = 0; fc < f * cg; ++fc)
                        {
                            const bool own = (k % (f * kg)) / kg == fc / cg;
                            const auto to = static_cast<size_t>((k * taps + t) * f * cg + fc);
                            e->set(to,
                                   own ? w.get(static_cast<size_t>((k * taps + t) * cg + fc % cg))
                                       : 0.f);
                        }
                e->up();
            }
            return e->dev;
        }
        return cfg.staged ? st.dev : w.dev;
    }
};

/// Elements of the col2im form's fp32 columns: dy positions x T R S C.
size_t columnsOf(const Case& cs)
{
    const Dims3 o = cs.out();
    return static_cast<size_t>(cs.n * o[0] * o[1] * o[2] * cs.c * cs.filter[0] * cs.filter[1]
                               * cs.filter[2]);
}

/// conv_igemm_col2im on the host: dx(n, id, ih, iw, c) sums the columns of the taps whose dy position
/// exists, in filter order, in f32 (as the kernel).
std::vector<double> hostCol2im(const Case& cs, const std::vector<float>& cols)
{
    const Dims3 o = cs.out();
    const int64_t row = cs.filter[0] * cs.filter[1] * cs.filter[2] * cs.c;
    std::vector<double> dx(static_cast<size_t>(cs.xElems()));
    for(int64_t n = 0; n < cs.n; ++n)
        for(int64_t id = 0; id < cs.in[0]; ++id)
            for(int64_t ih = 0; ih < cs.in[1]; ++ih)
                for(int64_t iw = 0; iw < cs.in[2]; ++iw)
                    for(int64_t c = 0; c < cs.c; ++c)
                    {
                        float sum = 0.f;
                        const std::array<int64_t, 3> i{id, ih, iw};
                        for(int64_t t = 0; t < cs.filter[0]; ++t)
                            for(int64_t r = 0; r < cs.filter[1]; ++r)
                                for(int64_t s = 0; s < cs.filter[2]; ++s)
                                {
                                    const std::array<int64_t, 3> q{t, r, s};
                                    std::array<int64_t, 3> od{};
                                    bool ok = true;
                                    for(size_t a = 0; a < 3; ++a)
                                    {
                                        const int64_t v = i[a] + cs.pre[a] - q[a] * cs.dil[a];
                                        od[a] = v / cs.stride[a];
                                        ok = ok && v >= 0 && v % cs.stride[a] == 0 && od[a] < o[a];
                                    }
                                    if(ok)
                                    {
                                        const int64_t p
                                            = ((n * o[0] + od[0]) * o[1] + od[1]) * o[2] + od[2];
                                        sum += cols[static_cast<size_t>(
                                            p * row
                                            + ((t * cs.filter[1] + r) * cs.filter[2] + s) * cs.c
                                            + c)];
                                    }
                                }
                        dx[static_cast<size_t>(
                            (((n * cs.in[0] + id) * cs.in[1] + ih) * cs.in[2] + iw) * cs.c + c)]
                            = sum;
                    }
    return dx;
}

/// A channels-first output (N C D H W, the cf configs) as the channels-last values the reference holds.
std::vector<double> fromChannelsFirst(const Buf& out, int64_t n, int64_t c, const Dims3& sp)
{
    const int64_t pix = sp[0] * sp[1] * sp[2];
    std::vector<double> v(out.n);
    for(int64_t i = 0; i < n; ++i)
        for(int64_t ch = 0; ch < c; ++ch)
            for(int64_t p = 0; p < pix; ++p)
            {
                v[static_cast<size_t>((i * pix + p) * c + ch)]
                    = out.get(static_cast<size_t>((i * c + ch) * pix + p));
            }
    return v;
}

std::vector<double> resultOf(const Buf& out, const std::vector<float>& partials, int64_t splits)
{
    std::vector<double> got(out.n);
    for(size_t i = 0; i < out.n; ++i)
    {
        if(splits <= 1)
        {
            got[i] = out.get(i);
            continue;
        }
        float sum = 0.f;
        for(int64_t s = 0; s < splits; ++s)
        {
            sum += partials[static_cast<size_t>(s) * out.n + i];
        }
        got[i] = sum;
    }
    return got;
}

double maxError(const std::vector<double>& got, const std::vector<double>& ref)
{
    double e = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        if(!std::isfinite(got[i]))
        {
            return INFINITY;
        }
        e = std::max(e, std::fabs(got[i] - ref[i]) / std::max(1.0, std::fabs(ref[i])));
    }
    return e;
}

/// The bound of a run: the descriptor's dot-product row for the exact forms; for the TF32-class forms a
/// statistical bound on random [-1, 1] data, sqrt(K) times about 4x the per-product error (xf32: two 2^-11
/// operand roundings; bf16x3: the dropped lo x lo term and the split's rounding, about 2^-16), above the f32
/// accumulation.
double tolFor(const Config& cfg, double exact, int64_t reduction)
{
    if(cfg.math.empty())
    {
        return exact;
    }
    const double perTerm = cfg.math == "xf32" ? 2e-3 : 1e-4;
    return exact + perTerm * std::sqrt(static_cast<double>(reduction));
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

/// One admitted run of a case: the config and its split count.
struct Admitted
{
    Config* cfg;
    int64_t splits;
};

/// Backward data with an infinite filter element (output channel 0, tap 0, channel 0), through the staged
/// filter and the split partials: dx sums only the dy positions that exist (PyTorch's semantics), so every element
/// must match the reference's NaN / inf class, finite ones within tol. Split slabs are summed in order first.
int checkInfFilter(const Case& cs,
                   const std::vector<Admitted>& runs,
                   Buf& x,
                   Buf& w,
                   Buf& st,
                   Buf& y,
                   void* part,
                   double tol)
{
    const float keep = static_cast<float>(w.get(0));
    w.set(0, INFINITY);
    w.up();
    stageFilter(cs, w, st);
    st.up();
    Filters filters{cs, w, st, {}};
    const auto ref = reference(Dir::BWD, cs, x, w, y);
    std::vector<float> partials(std::max(x.n * 5, columnsOf(cs)));
    int bad = 0;
    for(const auto& r : runs)
    {
        void* outDev = r.splits > 1 || r.cfg->columns ? part : x.dev;
        const size_t outBytes = r.cfg->columns ? columnsOf(cs) * sizeof(float)
                                : r.splits > 1 ? x.n * r.splits * sizeof(float)
                                               : x.host.size();
        HIP_OK(hipMemset(outDev, 0x7f, outBytes));
        bool launched = false;
        if(!launch(*r.cfg, cs, outDev, filters.forConfig(*r.cfg), y.dev, r.splits, launched)
           || !launched)
        {
            ++bad;
            std::printf("  FAIL %s: inf filter launch\n", r.cfg->knobs.c_str());
            continue;
        }
        if(r.splits > 1 || r.cfg->columns)
        {
            HIP_OK(hipMemcpy(partials.data(), part, outBytes, hipMemcpyDeviceToHost));
        }
        else
        {
            x.down();
        }
        const auto got = r.cfg->columns ? hostCol2im(cs, partials)
                         : r.cfg->cf    ? fromChannelsFirst(x, cs.n, cs.c, cs.in)
                                        : resultOf(x, partials, r.splits);
        size_t wrong = 0;
        double err = 0;
        for(size_t i = 0; i < ref.size(); ++i)
        {
            const int cr = nonFiniteClass(ref[i]);
            if(cr != nonFiniteClass(got[i]))
            {
                ++wrong;
            }
            else if(cr == 0)
            {
                err = std::max(err, std::fabs(got[i] - ref[i]) / std::max(1.0, std::fabs(ref[i])));
            }
        }
        if(wrong != 0
           || !policy::ErrorBudget(tolFor(*r.cfg, tol, reductionOf(Dir::BWD, cs))).ok(err))
        {
            ++bad;
            std::printf("  FAIL %s splits %lld: inf filter, %zu elements of the wrong NaN/inf "
                        "class, max err "
                        "%.2e\n",
                        r.cfg->knobs.c_str(),
                        static_cast<long long>(r.splits),
                        wrong,
                        err);
        }
    }
    w.set(0, keep);
    w.up();
    stageFilter(cs, w, st);
    st.up();
    return bad;
}

/// Forward with an infinite input element (image 0, the first pixel, channel 0 of group 0): only outputs of
/// group 0 whose window reaches it may be infinite or NaN (the grouped convolution; group fusion's zero blocks
/// must not leak it into the other groups). Every element must match the reference's NaN / inf class, finite
/// ones within tol. Split slabs are summed in order first.
int checkInfInput(const Case& cs,
                  const std::vector<Admitted>& runs,
                  Buf& x,
                  Buf& w,
                  Buf& st,
                  Buf& y,
                  void* part,
                  double tol)
{
    const float keep = static_cast<float>(x.get(0));
    x.set(0, INFINITY);
    x.up();
    Filters filters{cs, w, st, {}};
    const auto ref = reference(Dir::FWD, cs, x, w, y);
    std::vector<float> partials(y.n * 5);
    int bad = 0;
    for(const auto& r : runs)
    {
        void* outDev = r.splits > 1 ? part : y.dev;
        const size_t outBytes = r.splits > 1 ? y.n * r.splits * sizeof(float) : y.host.size();
        HIP_OK(hipMemset(outDev, 0x7f, outBytes));
        bool launched = false;
        if(!launch(*r.cfg, cs, x.dev, filters.forConfig(*r.cfg), outDev, r.splits, launched)
           || !launched)
        {
            ++bad;
            std::printf("  FAIL %s: inf input launch\n", r.cfg->knobs.c_str());
            continue;
        }
        if(r.splits > 1)
        {
            HIP_OK(hipMemcpy(partials.data(), part, outBytes, hipMemcpyDeviceToHost));
        }
        else
        {
            y.down();
        }
        const auto got = r.cfg->cf ? fromChannelsFirst(y, cs.n, cs.k, cs.out())
                                   : resultOf(y, partials, r.splits);
        size_t wrong = 0;
        double err = 0;
        for(size_t i = 0; i < ref.size(); ++i)
        {
            const int cr = nonFiniteClass(ref[i]);
            if(cr != nonFiniteClass(got[i]))
            {
                ++wrong;
            }
            else if(cr == 0)
            {
                err = std::max(err, std::fabs(got[i] - ref[i]) / std::max(1.0, std::fabs(ref[i])));
            }
        }
        if(wrong != 0
           || !policy::ErrorBudget(tolFor(*r.cfg, tol, reductionOf(Dir::FWD, cs))).ok(err))
        {
            ++bad;
            std::printf("  FAIL %s splits %lld: inf input, %zu elements of the wrong NaN/inf "
                        "class, max err "
                        "%.2e\n",
                        r.cfg->knobs.c_str(),
                        static_cast<long long>(r.splits),
                        wrong,
                        err);
        }
    }
    x.set(0, keep);
    x.up();
    return bad;
}

/// Every case on every config that admits it (the emulator: on the configs @p plan gives it); split configs at
/// 2, 3 and 5 splits.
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
        Buf st(dt, static_cast<size_t>(cs.wElems()));
        Buf y(dt, static_cast<size_t>(cs.yElems()));
        fill(x, 1);
        fill(w, 2);
        fill(y, 3);
        stageFilter(cs, w, st);
        const auto ref = reference(dir, cs, x, w, y);
        Buf& out = dir == Dir::FWD ? y : x;
        Buf& in = dir == Dir::FWD ? x : y;
        in.up();
        w.up();
        st.up();
        Filters filters{cs, w, st, {}};
        constexpr int64_t MAX_SPLITS = 5;
        void* part = nullptr;
        const size_t partN = std::max(out.n * MAX_SPLITS, columnsOf(cs));
        HIP_OK(hipMalloc(&part, partN * sizeof(float)));
        std::vector<float> partials(partN);
        const double tol
            = policy::tolerance(desc, "dot", dt, static_cast<long>(reductionOf(dir, cs)));
        int ran = 0;
        int bad = 0;
        double worst = 0;
        std::vector<Admitted> admitted;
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
            const std::vector<int64_t> splitCounts
                = cfg.split ? std::vector<int64_t>{2, 3, 5} : std::vector<int64_t>{1};
            for(const int64_t splits : splitCounts)
            {
                void* outDev = splits > 1 || cfg.columns ? part : out.dev;
                const size_t outBytes = cfg.columns  ? columnsOf(cs) * sizeof(float)
                                        : splits > 1 ? out.n * splits * sizeof(float)
                                                     : out.host.size();
                void* wDev = filters.forConfig(cfg);
                void* xDev = dir == Dir::FWD ? x.dev : outDev;
                void* yDev = dir == Dir::FWD ? outDev : y.dev;
                HIP_OK(hipMemset(outDev, 0x7f, outBytes));
                bool launched = false;
                if(!launch(cfg, cs, xDev, wDev, yDev, splits, launched))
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
                admitted.push_back({&cfg, splits});
                std::vector<uint8_t> first(outBytes);
                HIP_OK(hipMemcpy(first.data(), outDev, outBytes, hipMemcpyDeviceToHost));
                if(splits > 1 || cfg.columns)
                {
                    std::memcpy(partials.data(), first.data(), outBytes);
                }
                else
                {
                    out.host = first;
                }
                const double err
                    = maxError(cfg.columns ? hostCol2im(cs, partials)
                               : cfg.cf    ? fromChannelsFirst(out,
                                                            cs.n,
                                                            dir == Dir::FWD ? cs.k : cs.c,
                                                            dir == Dir::FWD ? cs.out() : cs.in)
                                           : resultOf(out, partials, splits),
                               ref);
                worst = std::max(worst, err);
                HIP_OK(hipMemset(outDev, 0x55, outBytes));
                bool again = false;
                launch(cfg, cs, xDev, wDev, yDev, splits, again);
                std::vector<uint8_t> second(outBytes);
                HIP_OK(hipMemcpy(second.data(), outDev, outBytes, hipMemcpyDeviceToHost));
                const bool repeat = second == first;
                if(!policy::ErrorBudget(tolFor(cfg, tol, reductionOf(dir, cs))).ok(err) || !repeat)
                {
                    ++bad;
                    std::printf("  FAIL %s splits %lld: max err %.2e%s\n",
                                cfg.knobs.c_str(),
                                static_cast<long long>(splits),
                                err,
                                repeat ? "" : " NOT REPEATABLE");
                }
            }
        }
        if(dir == Dir::BWD && ran != 0)
        {
            bad += checkInfFilter(cs, admitted, x, w, st, y, part, tol);
        }
        if(dir == Dir::FWD && ran != 0)
        {
            bad += checkInfInput(cs, admitted, x, w, st, y, part, tol);
        }
        (void)hipFree(part);
        // The TF32 forms load 4-channel vectors only (as the original): a reduction of other
        // channel counts is not theirs.
        const int64_t reductionChannels = (dir == Dir::FWD ? cs.c : cs.k) / cs.g;
        if(ran == 0
           && (desc.find("_tf32") != std::string::npos || desc.find("_xf32") != std::string::npos)
           && reductionChannels % 4 != 0)
        {
            std::printf("%s %-4s %-40s skip (TF32 forms: 4-channel vectors)\n",
                        dir == Dir::FWD ? "fwd" : "bwd",
                        dt.c_str(),
                        cs.name.c_str());
            continue;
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
        std::printf("%s %-4s %-40s %3d runs, worst err %.2e %s\n",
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

/// Backward data through the staged filter with the last images past element 2^31 of dx and dy (64-bit
/// block bases); only the last two images are filled and checked. The emulator (the 3x3 layer's 2^31 dx elements
/// are past its reach) runs a 1x1 layer with padding 512 around a 4x4 dx: dy (1028x1028 an image) alone passes
/// 2^31, its unchecked images left unwritten. The kernel takes no strides (packed only), so the big dy images
/// keep the image count, and with it the outputs, small (256 images, 32768 dx elements).
int runLarge(const Config& cfg, const std::string& dt, const std::string& desc)
{
    const int64_t esz = dt == "f32" ? 4 : 2;
    Case cs = dense("images past element 2^31", 8, 8, {1, 32, 32}, {1, 3, 3}, {0, 1, 1});
    if(emuCases())
    {
        cs = dense("dy images past 2^31, 1x1 pad 512", 8, 8, {1, 4, 4}, {1, 1, 1}, {0, 512, 512});
    }
    cs.n = 1;
    const int64_t xImg = cs.xElems();
    const int64_t yImg = cs.yElems();
    cs.n = (int64_t{1} << 31) / yImg + 2;
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>((cs.xElems() + cs.yElems()) * esz) + (size_t{1} << 30);
    if(freeBytes < need)
    {
        std::printf(
            "bwd %-4s %-40s skipped (needs %zu MiB)\n", dt.c_str(), cs.name.c_str(), need >> 20);
        return 0;
    }
    void* xd = nullptr;
    void* yd = nullptr;
    HIP_OK(hipMalloc(&xd, static_cast<size_t>(cs.xElems() * esz)));
    HIP_OK(hipMalloc(&yd, static_cast<size_t>(cs.yElems() * esz)));
    HIP_OK(hipMemset(xd, 0, static_cast<size_t>(cs.xElems() * esz)));
    if(!emuCases())
    {
        HIP_OK(hipMemset(yd, 0, static_cast<size_t>(cs.yElems() * esz)));
    }
    Case tail = cs;
    tail.n = 2;
    Buf xt(dt, static_cast<size_t>(tail.xElems()));
    Buf w(dt, static_cast<size_t>(cs.wElems()));
    Buf st(dt, static_cast<size_t>(cs.wElems()));
    Buf yt(dt, static_cast<size_t>(tail.yElems()));
    fill(xt, 4);
    fill(w, 5);
    fill(yt, 6);
    stageFilter(cs, w, st);
    st.up();
    const int64_t first = cs.n - 2;
    auto* xb = static_cast<uint8_t*>(xd) + first * xImg * esz;
    auto* yb = static_cast<uint8_t*>(yd) + first * yImg * esz;
    HIP_OK(hipMemcpy(yb, yt.host.data(), yt.host.size(), hipMemcpyHostToDevice));
    bool launched = false;
    const bool ok = launch(cfg, cs, xd, st.dev, yd, 1, launched);
    HIP_OK(hipMemcpy(xt.host.data(), xb, xt.host.size(), hipMemcpyDeviceToHost));
    (void)hipFree(xd);
    (void)hipFree(yd);
    if(!ok || !launched)
    {
        std::printf("bwd %-4s %-40s FAIL (%s) %s\n",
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
    const auto ref = reference(Dir::BWD, tail, xr, w, yr);
    const double err = maxError(resultOf(xt, {}, 1), ref);
    // The run's bound as runCases takes it: the TF32-class forms' statistical bound over the exact row.
    const int64_t reduction = reductionOf(Dir::BWD, cs);
    const bool pass
        = policy::ErrorBudget(
              tolFor(
                  cfg, policy::tolerance(desc, "dot", dt, static_cast<long>(reduction)), reduction))
              .ok(err);
    std::printf("bwd %-4s %-40s max err %.2e %s (%s)\n",
                dt.c_str(),
                cs.name.c_str(),
                err,
                pass ? "PASS" : "FAIL",
                cfg.knobs.c_str());
    return pass ? 0 : 1;
}

// The test runs in three parts so each stays within the ctest timeout (the wrappers
// test_conv_igemm_k1b_bwd.cpp and test_conv_igemm_k1b_rest.cpp define K1B_PART 2 and 3):
// 1 the forward descriptor, 2 backward data in f32 and f16, 3 backward data in bf16 and the TF32-class
// descriptors.
#ifndef K1B_PART
#define K1B_PART 1
#endif

bool inPart(const std::string& name, const std::string& dt)
{
    const bool exactFwd = name == "conv_igemm_fwd";
    const bool exactBwd = name == "conv_igemm_bwd";
    switch(K1B_PART)
    {
    case 1:
        return exactFwd;
    case 2:
        return exactBwd && dt != "bf16";
    default:
        return (exactBwd && dt == "bf16") || (!exactFwd && !exactBwd);
    }
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int failures = 0;
    for(const std::string name : {"conv_igemm_fwd",
                                  "conv_igemm_bwd",
                                  "conv_igemm_fwd_tf32",
                                  "conv_igemm_bwd_tf32",
                                  "conv_igemm_fwd_xf32",
                                  "conv_igemm_bwd_xf32"})
    {
        const bool backward = name.find("_bwd") != std::string::npos;
        const bool tf32
            = name.find("_tf32") != std::string::npos || name.find("_xf32") != std::string::npos;
        const Dir dir = backward ? Dir::BWD : Dir::FWD;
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
            if((tf32 && dt != "f32") || !inPart(name, dt))
            {
                continue;
            }
            std::vector<Config> cfgs;
            for(const auto& k : catalogFor(kern, json, target, dt, backward, tf32))
            {
                const auto kv = nlohmann::json::parse(k);
                Config c;
                c.knobs = k;
                c.atom = kv["atom"].get<std::string>();
                c.split = kv["split"] == 1;
                c.staged = backward && kv["wdirect"] == 0;
                c.columns = backward && kv["patch"] == 3;
                c.fuse = kv.contains("fuse") ? kv["fuse"].get<int64_t>() : 0;
                c.cf = kv.contains("cf") && kv["cf"] == 1;
                c.cfx = kv.contains("cfx") && kv["cfx"] == 1;
                c.backward = backward;
                c.eb = dt == "f32" ? 4 : 2;
                c.math = kv.contains("math") ? kv["math"].get<std::string>() : "";
                cfgs.push_back(c);
            }
            if(cfgs.empty())
            {
                // A TF32-class form whose atoms this target lacks (xf32: gfx942 only).
                std::printf(
                    "%s %s: no K1b configs for %s\n", name.c_str(), dt.c_str(), target.c_str());
                continue;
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
            std::printf("%s %s: %zu K1b configs for %s, %d compiled\n",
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
            // The emulator: the exact forms in f16 and the TF32 forms (see runLarge).
            const bool large = !emuCases() || dt == "f16" || tf32;
            std::set<std::string> done;
            for(const auto& c : cfgs)
            {
                const auto kv = nlohmann::json::parse(c.knobs);
                const bool plain = kv["xcd"] == 0 && kv["halo"] == 0 && kv["swz"] == 0
                                   && kv["pack"] == 0 && !c.split && !c.cf && c.fuse == 0
                                   && !c.columns && kv["patch"] == 0;
                if(large && backward && c.art != nullptr && plain && c.staged
                   && done.insert(c.atom).second)
                {
                    failures += runLarge(c, dt, desc);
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
