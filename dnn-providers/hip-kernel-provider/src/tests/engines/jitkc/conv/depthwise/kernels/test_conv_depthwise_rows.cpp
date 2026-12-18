// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_depthwise_rows_{fwd,bwd}: every shipped knob vector (tile, band, phase, lanes; every filter and
// block, every dtype) on every case of the list below it admits, through the C API JIT, against an f64
// CPU reference (conv_dw_test.h). The cases cover channels-first 1-D rows and 2-D planes with each baked
// filter and runtime filters, dilation on the grid and off it, strides, asymmetric padding, convolution
// mode, and strided row-separable backward data (depthwise ConvTranspose1d) in both layouts with each
// baked tap count and stride. Every vector must run at least one case. A last part puts x and y past
// 2^31 bytes (channels-first 3x3; sampled outputs) when the device has the memory. The forward kernel's fused
// epilogue runs on the first vector of each variant and dtype (runFusedDescriptor: bias, residual, clipped
// relu, + 1, against the f64 reference through the same chain).
//
// On the emulator (JITKC_TEST_CASES=emu) a subset runs: see emuSelect and runLargeOne.
#include "conv_dw_test.h"

#include <cstdio>
#include <exception>
#include <set>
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
    std::vector<Case> c = {
        // 2-D planes, channels-first.
        c2("nchw 3x3 s1 p1", 2, 5, 30, 33, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, F, false),
        c2("nchw 3x3 s1 p1 conv mode", 1, 4, 17, 70, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, F, true),
        c2("nchw 3x3 dilation 2", 2, 3, 34, 40, 3, 3, {2, 2}, {2, 2}, {1, 1}, {2, 2}, F, false),
        c2("nchw 3x3 dilation 4 conv mode",
           1,
           3,
           40,
           37,
           3,
           3,
           {4, 4},
           {4, 4},
           {1, 1},
           {4, 4},
           F,
           true),
        c2("nchw 3x3 s2 p1", 2, 4, 29, 31, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, F, false),
        c2("nchw 3x3 asymmetric", 2, 3, 19, 23, 3, 3, {0, 2}, {2, 0}, {1, 1}, {1, 1}, F, false),
        c2("nchw 5x5 s1 p2", 2, 4, 28, 30, 5, 5, {2, 2}, {2, 2}, {1, 1}, {1, 1}, F, false),
        c2("nchw 5x5 dilation 2", 1, 3, 26, 27, 5, 5, {4, 4}, {4, 4}, {1, 1}, {2, 2}, F, true),
        c2("nchw 9x9 s1 p4", 2, 3, 20, 21, 9, 9, {4, 4}, {4, 4}, {1, 1}, {1, 1}, F, false),
        c2("nchw 9x9 conv mode", 1, 2, 18, 65, 9, 9, {4, 4}, {4, 4}, {1, 1}, {1, 1}, F, true),
        c2("nchw 7x7 runtime filter", 2, 3, 15, 16, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, F, false),
        c2("nchw 2x4 runtime filter stride 2",
           2,
           3,
           13,
           17,
           2,
           4,
           {1, 0},
           {0, 2},
           {2, 1},
           {1, 1},
           F,
           true),
        c2("nchw 3x3 to 1 pixel", 2, 4, 3, 3, 3, 3, {0, 0}, {0, 0}, {1, 1}, {1, 1}, F, false),
        // 1-D rows (height 1), channels-first.
        c2("nchw 1-D k3 p1", 2, 6, 1, 1000, 1, 3, {0, 1}, {0, 1}, {1, 1}, {1, 1}, F, false),
        c2("nchw 1-D k3 dilation 3 conv mode",
           2,
           4,
           1,
           500,
           1,
           3,
           {0, 3},
           {0, 3},
           {1, 1},
           {1, 3},
           F,
           true),
        c2("nchw 1-D k7 p3", 2, 5, 1, 777, 1, 7, {0, 3}, {0, 3}, {1, 1}, {1, 1}, F, false),
        c2("nchw 1-D k9 p4", 2, 4, 1, 600, 1, 9, {0, 4}, {0, 4}, {1, 1}, {1, 1}, F, false),
        c2("nchw 1-D k31 p15", 2, 3, 1, 600, 1, 31, {0, 15}, {0, 15}, {1, 1}, {1, 1}, F, false),
        c2("nchw 1-D k31 conv mode", 1, 2, 1, 300, 1, 31, {0, 30}, {0, 0}, {1, 1}, {1, 1}, F, true),
        c2("nchw 1-D k5 runtime filter stride 2",
           2,
           3,
           1,
           401,
           1,
           5,
           {0, 2},
           {0, 2},
           {1, 2},
           {1, 1},
           F,
           false),
    };
    // Strided row-separable backward data (ConvTranspose1d): every baked (taps, stride) and runtime ones,
    // both layouts, rows of height 1 and 3.
    struct Phase
    {
        int64_t k, s, pad, w;
    };
    const std::vector<Phase> phases = {{12, 2, 5, 100},
                                       {29, 2, 14, 160},
                                       {43, 3, 21, 240},
                                       {8, 2, 3, 90},
                                       {6, 3, 2, 70},
                                       {16, 4, 6, 130},
                                       {10, 5, 4, 120},
                                       {16, 8, 4, 160},
                                       {3, 2, 1, 33},
                                       {64, 2, 31, 200}};
    static std::vector<std::string> s_names;
    for(const auto& p : phases)
    {
        for(const bool nhwc : {F, L})
        {
            for(const int64_t h : {1, 3})
            {
                s_names.push_back(std::string(nhwc ? "nhwc" : "nchw") + " transpose1d k"
                                  + std::to_string(p.k) + " s" + std::to_string(p.s) + " h"
                                  + std::to_string(h));
            }
        }
    }
    size_t name = 0;
    for(const auto& p : phases)
    {
        for(const bool nhwc : {F, L})
        {
            for(const int64_t h : {1, 3})
            {
                // in = dx extents; a transposed convolution's dx is the forward convolution's input.
                c.push_back(c2(s_names[name++].c_str(),
                               2,
                               nhwc ? 9 : 4,
                               h,
                               p.w,
                               1,
                               p.k,
                               {0, p.pad},
                               {0, p.pad},
                               {1, p.s},
                               {1, 1},
                               nhwc,
                               (p.k % 2) == 0));
            }
        }
    }
    return c;
}

// ---- The emulator's subset (JITKC_TEST_CASES=emu) ----

/// The knobs of a vector but @p skip, as a key.
std::string keyOf(const nlohmann::json& kv, const std::set<std::string>& skip)
{
    std::string s;
    for(auto it = kv.begin(); it != kv.end(); ++it)
    {
        if(skip.count(it.key()) == 0)
        {
            s += it.key() + "=" + it.value().dump() + " ";
        }
    }
    return s;
}

/// A vector's emulator classes: its path (variant, layout, ...), its baked filter and stride values, its forms (knob
/// values that select other code within the path) and whether its geometry is runtime.
struct EmuKeys
{
    std::string path, baked;
    std::vector<std::string> forms;
    bool runtime;
};

/// The classes here: the path (variant, layout), the baked filter and stride (kh, kw, stride), the block (tile) as
/// the form of the tile and phase variants (1-D rows or 2-D planes, register tiles, phases a thread; a band's block
/// only sizes it).
EmuKeys emuKeys(const nlohmann::json& kv)
{
    return {keyOf(kv, {"dtype", "tile", "kh", "kw", "stride"}),
            kv.at("kh").dump() + " " + kv.at("kw").dump() + " " + kv.at("stride").dump(),
            kv.at("variant") == "band" ? std::vector<std::string>{}
                                       : std::vector<std::string>{kv.at("tile").get<std::string>()},
            kv.at("kh") == 0 && kv.at("kw") == 0};
}

/// The problem kinds a case exercises beyond a plain one.
std::vector<std::string> kindsOf(const Case& cs)
{
    const Dims3 o = cs.out();
    std::vector<std::string> k;
    const auto add = [&](bool on, const char* kind) {
        if(on)
        {
            k.emplace_back(kind);
        }
    };
    add(cs.flip, "conv mode");
    add(cs.stride != Dims3{1, 1, 1}, "stride");
    add(cs.dil != Dims3{1, 1, 1}, "dilation");
    add(cs.pre != cs.post, "asymmetric padding");
    add(cs.in[1] == 1 && cs.filter[1] == 1 && !cs.threeD(), "1-D");
    add(cs.in[1] > 1 && !cs.threeD(), "2-D");
    add(cs.threeD(), "3-D");
    add(o[0] * o[1] * o[2] == 1, "1 pixel");
    add(cs.c % 4 != 0, "channels off a vector");
    return k;
}

/// Whether the vector admits the case, without compiling (the kernel's facts and applicability).
bool admitsKnobs(const jitkcKernel_t* kern,
                 const std::string& knobs,
                 const std::string& target,
                 const Case& cs)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    jitkcKnobsSetJson(kn, knobs.c_str(), nullptr);
    jitkcArgs_t* a = makeArgs(problemArgs(cs,
                                          packed(cs.c, cs.in, cs.nhwc),
                                          filterStrides(cs.filter),
                                          packed(cs.k(), cs.out(), cs.nhwc)),
                              nullptr,
                              nullptr,
                              nullptr);
    const bool ok
        = jitkcKernelCheckArgs(kern, kn, target.c_str(), a, nullptr) == JITKC_STATUS_SUCCESS;
    jitkcArgsDestroy(a);
    jitkcKnobsDestroy(kn);
    return ok;
}

struct EmuRun
{
    std::string knobs;
    std::vector<std::pair<const Case*, bool>> cases; // (case, special-values twin)
};

/// The emulator's runs of one descriptor. Each baked filter and stride of a path, each form of a path and each dtype
/// of a variant is a class (a tile only sizes the same code unless it is a form). The first vector of each class runs
/// its first case as the special-values twin (its finite outputs are checked as well); one with new baked values also
/// runs every case it admits that brings a problem kind new to its path (runtime and baked geometry apart). Every
/// shipped vector must still admit a case (checked without compiling): @p unadmitted collects those that do not.
std::vector<EmuRun> emuSelect(const jitkcKernel_t* kern,
                              const std::string& target,
                              const std::vector<std::string>& vectors,
                              const std::vector<Case>& cases,
                              EmuKeys (*keysOf)(const nlohmann::json&),
                              std::vector<std::string>& unadmitted)
{
    std::set<std::string> classes;
    std::set<std::string> kinds;
    std::vector<EmuRun> out;
    for(const auto& knobs : vectors)
    {
        const auto kv = nlohmann::json::parse(knobs);
        std::vector<const Case*> admitted;
        for(const Case& cs : cases)
        {
            if(admitsKnobs(kern, knobs, target, cs))
            {
                admitted.push_back(&cs);
            }
        }
        if(admitted.empty())
        {
            unadmitted.push_back(knobs);
            continue;
        }
        const EmuKeys keys = keysOf(kv);
        const bool first = classes.insert("baked " + keys.path + keys.baked).second;
        const bool dtypeFirst
            = classes.insert("dtype " + kv.at("variant").dump() + kv.at("dtype").dump()).second;
        bool formFirst = false;
        for(const auto& f : keys.forms)
        {
            formFirst = classes.insert("form " + keys.path + f).second || formFirst;
        }
        if(!first && !dtypeFirst && !formFirst)
        {
            continue;
        }
        const std::string path = keys.path + (keys.runtime ? "runtime" : "baked");
        EmuRun r{knobs, {{admitted.front(), true}}};
        for(const auto& k : kindsOf(*admitted.front()))
        {
            kinds.insert(path + k);
        }
        for(size_t i = 1; first && i < admitted.size(); ++i)
        {
            bool adds = false;
            for(const auto& k : kindsOf(*admitted[i]))
            {
                adds = kinds.insert(path + k).second || adds;
            }
            if(adds)
            {
                r.cases.emplace_back(admitted[i], false);
            }
        }
        out.push_back(std::move(r));
    }
    return out;
}

/// runCase on the emulator: one launch. The repeat launch (bitwise determinism) is left out: the emulator runs the
/// waves in one fixed order, so a race cannot show there.
int runCaseOnce(Direction dir,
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
          && classMismatches == 0;
    if(!ok)
    {
        std::printf("%s %-4s %-60s %-34s%s max err %.2e, %lld non-finite class mismatches FAIL\n",
                    directionName(dir),
                    dt.c_str(),
                    label.c_str(),
                    cs.name,
                    special ? " [specials]" : "",
                    err,
                    static_cast<long long>(classMismatches));
    }
    return ok ? 0 : 1;
}

/// runDescriptor's emulator form: the runs of emuSelect, compiling only the vectors that run.
int runDescriptorEmu(jitkcContext_t* ctx,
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
    const auto vectors = shippedVectors(desc, kern, target);
    std::printf("%s: %zu shipped vectors on %s\n", desc.c_str(), vectors.size(), target.c_str());
    std::vector<std::string> unadmitted;
    const auto plan = emuSelect(kern, target, vectors, cases, emuKeys, unadmitted);
    int failures = 0;
    for(const auto& knobs : unadmitted)
    {
        std::printf("%s %-60s FAIL (no case admits it)\n", directionName(dir), knobs.c_str());
        ++failures;
    }
    size_t caseRuns = 0;
    for(const EmuRun& r : plan)
    {
        const std::string dt = nlohmann::json::parse(r.knobs).at("dtype");
        const std::string label = shortLabel(r.knobs);
        const Compiled k(ctx, kern, r.knobs, target);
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
        int bad = 0;
        for(const auto& [cs, special] : r.cases)
        {
            bad += runCaseOnce(dir, k, *cs, dt, desc, label, special);
            ++runs;
        }
        caseRuns += r.cases.size();
        failures += bad;
        std::printf("%s %-4s %-60s %3zu cases %s\n",
                    directionName(dir),
                    dt.c_str(),
                    label.c_str(),
                    r.cases.size(),
                    bad != 0 ? "FAIL" : "PASS");
    }
    std::printf(
        "emulator cases (JITKC_TEST_CASES=emu): %s: %zu of %zu configs (each class, each variant, "
        "layout and dtype), %zu case runs\n",
        directionName(dir),
        plan.size(),
        vectors.size(),
        caseRuns);
    jitkcKernelDestroy(kern);
    return failures;
}

/// runLarge's emulator form: the first shipped f32 vector that admits the problem, in one layout. The kernels take
/// packed tensors only (their strides follow the extents), so x and y past 2^31 bytes means computing a whole tensor
/// that large: f32 reaches it with half runLarge's f16 elements (2 x 64 x 2050 x 2050, 2.15e9 bytes; the last plane's later rows
/// lie past 2^31 bytes), the same 64-bit offsets at half the emulated work.
int runLargeOne(jitkcContext_t* ctx,
                Direction dir,
                const std::string& desc,
                const std::string& target,
                bool nhwc,
                int& runs)
{
    const bool fwd = dir == Direction::FWD;
    const Case cs = c2(nhwc ? "nhwc past 2^31 bytes" : "nchw past 2^31 bytes",
                       2,
                       64,
                       2050,
                       2050,
                       3,
                       3,
                       {1, 1},
                       {1, 1},
                       {1, 1},
                       {1, 1},
                       nhwc,
                       false);
    const size_t elems = static_cast<size_t>(cs.n * cs.c * cs.in[1] * cs.in[2]);
    const size_t eb = sizeof(float);
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    if(freeBytes < 2 * elems * eb + (size_t{1} << 30))
    {
        std::printf("%s past 2^31 bytes: skipped (needs %zu MiB of device memory)\n",
                    directionName(dir),
                    (2 * elems * eb) >> 20);
        return 0;
    }
    jitkcKernel_t* kern = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, nullptr) != JITKC_STATUS_SUCCESS)
    {
        return 1;
    }
    std::string knobs;
    for(const auto& v : shippedVectors(desc, kern, target))
    {
        if(nlohmann::json::parse(v).at("dtype") == "f32" && admitsKnobs(kern, v, target, cs))
        {
            knobs = v;
            break;
        }
    }
    if(knobs.empty())
    {
        jitkcKernelDestroy(kern);
        return 0;
    }
    const Strides5 st = packed(cs.c, cs.in, nhwc);
    const Strides5 ws = filterStrides(cs.filter);
    std::vector<float> in(elems);
    uint32_t s = 12345;
    for(auto& v : in)
    {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        v = static_cast<float>(static_cast<int>(s % 2001) - 1000) / 1000.f;
    }
    std::vector<float> wt(static_cast<size_t>(cs.c * 9));
    for(size_t i = 0; i < wt.size(); ++i)
    {
        wt[i] = static_cast<float>(static_cast<int>((i * 37) % 17) - 8) / 8.f;
    }
    void* src = nullptr;
    void* dst = nullptr;
    void* wd = nullptr;
    HIP_OK(hipMalloc(&src, elems * eb));
    HIP_OK(hipMalloc(&dst, elems * eb));
    HIP_OK(hipMalloc(&wd, wt.size() * eb));
    HIP_OK(hipMemcpy(src, in.data(), elems * eb, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(wd, wt.data(), wt.size() * eb, hipMemcpyHostToDevice));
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
    std::vector<float> res(elems);
    const Compiled k(ctx, kern, knobs, target);
    bool ok = k.art != nullptr;
    if(ok)
    {
        HIP_OK(hipMemset(dst, 0x7f, elems * eb));
        jitkcArgs_t* a = makeArgs(problemArgs(cs, st, ws, st), xp, wd, yp);
        ok = jitkcLaunch(k.art, a, nullptr, nullptr) == JITKC_STATUS_SUCCESS;
        jitkcArgsDestroy(a);
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemcpy(res.data(), dst, elems * eb, hipMemcpyDeviceToHost));
    }
    double err = 0;
    for(const int64_t px : samples)
    {
        const int64_t q = px % cs.in[2];
        const int64_t p = (px / cs.in[2]) % cs.in[1];
        const int64_t n = px / (cs.in[2] * cs.in[1]);
        for(int64_t c = 0; c < cs.c; ++c)
        {
            const float got = res[static_cast<size_t>(offset(st, n, c, 0, p, q))];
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
                    ref += static_cast<double>(in[static_cast<size_t>(offset(st, n, c, 0, ih, iw))])
                           * wt[static_cast<size_t>(c * 9 + r * 3 + t)];
                }
            }
            const double e = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
            err = std::isnan(e) ? INFINITY : std::max(err, e);
        }
    }
    const bool pass = ok && policy::ErrorBudget(policy::tolerance(desc, "dot", "f32", 9)).ok(err);
    std::printf("%s f32  %-60s %-34s max err %.2e %s\n",
                directionName(dir),
                shortLabel(knobs).c_str(),
                cs.name,
                err,
                pass ? "PASS" : "FAIL");
    ++runs;
    (void)hipFree(src);
    (void)hipFree(dst);
    (void)hipFree(wd);
    jitkcKernelDestroy(kern);
    return pass ? 0 : 1;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int failures = 0;
    int runs = 0;
    for(const Direction dir : {Direction::FWD, Direction::BWD})
    {
        const std::string name = std::string("conv_depthwise_rows_") + directionName(dir);
        const std::string desc = root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json";
        if(emuCases())
        {
            failures += runDescriptorEmu(ctx, dir, desc, target, cases(), runs);
            continue;
        }
        failures += runDescriptor(ctx, dir, desc, target, cases(), runs);
        failures += runLarge(ctx, dir, desc, target, {false}, runs);
    }
    {
        const std::string name = "conv_depthwise_rows_fwd";
        failures
            += runFusedDescriptor(ctx,
                                  root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json",
                                  target,
                                  cases(),
                                  runs);
    }
    if(emuCases())
    {
        // The large problem once, last (forward, channels-first).
        const std::string name = "conv_depthwise_rows_fwd";
        failures += runLargeOne(ctx,
                                Direction::FWD,
                                root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json",
                                target,
                                false,
                                runs);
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
