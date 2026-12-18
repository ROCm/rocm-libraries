// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_depthwise_valu_{fwd,bwd}: every shipped knob vector (every variant, filter, tile and dtype) on
// every case of the list below it admits, through the C API JIT, against an f64 CPU reference
// (conv_dw_test.h). The cases cover channels-last and channels-first, 1-D / 2-D / 3-D, each baked
// filter at unit stride and stride 2, other strides, dilation, asymmetric padding, convolution mode,
// channel counts off every tile and vector width, 1-pixel outputs. Every vector must run at least one
// case. A last part puts x and y past 2^31 bytes (the floors' 64-bit body, rowtile's per-row bases,
// the gather) and checks sampled outputs; it runs when the device has the memory.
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
    const bool L = true; // channels-last
    const bool F = false; // channels-first
    return {
        c2("nhwc 3x3 s1 p1", 2, 24, 13, 17, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 3x3 s1 p1 conv mode",
           2,
           24,
           13,
           17,
           3,
           3,
           {1, 1},
           {1, 1},
           {1, 1},
           {1, 1},
           L,
           true),
        c2("nhwc 3x3 s2 p1", 2, 20, 15, 14, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, L, false),
        c2("nhwc 3x3 s2 p1 conv mode",
           1,
           18,
           16,
           15,
           3,
           3,
           {1, 1},
           {0, 1},
           {2, 2},
           {1, 1},
           L,
           true),
        c2("nhwc 5x5 s1 p2", 2, 36, 11, 12, 5, 5, {2, 2}, {2, 2}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 5x5 s1 p2 c64 conv mode",
           1,
           64,
           20,
           19,
           5,
           5,
           {2, 2},
           {2, 2},
           {1, 1},
           {1, 1},
           L,
           true),
        c2("nhwc 5x5 s2 p2", 2, 10, 13, 13, 5, 5, {2, 2}, {2, 2}, {2, 2}, {1, 1}, L, false),
        c2("nhwc 7x7 s1 p3", 2, 40, 9, 15, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 7x7 s1 p3 small image conv mode",
           3,
           32,
           7,
           7,
           7,
           7,
           {3, 3},
           {3, 3},
           {1, 1},
           {1, 1},
           L,
           true),
        c2("nhwc 7x7 s2 p3", 2, 16, 14, 12, 7, 7, {3, 3}, {3, 3}, {2, 2}, {1, 1}, L, false),
        c2("nhwc 9x9 s1 p4", 2, 24, 10, 11, 9, 9, {4, 4}, {4, 4}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 9x9 s1 p4 c33 conv mode",
           1,
           33,
           9,
           8,
           9,
           9,
           {4, 4},
           {4, 4},
           {1, 1},
           {1, 1},
           L,
           true),
        c2("nhwc 3x3 asymmetric pad", 2, 64, 7, 7, 3, 3, {0, 1}, {2, 0}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 3x3 dilation 2", 2, 8, 12, 11, 3, 3, {2, 2}, {2, 2}, {1, 1}, {2, 2}, L, false),
        c2("nhwc 1-D 1x5", 2, 16, 1, 40, 1, 5, {0, 2}, {0, 2}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 3x3 stride 1x3 / 2", 2, 6, 17, 16, 3, 3, {1, 0}, {0, 2}, {3, 2}, {1, 1}, L, true),
        c2("nhwc 3x3 to 1 pixel", 2, 8, 3, 3, 3, 3, {0, 0}, {0, 0}, {1, 1}, {1, 1}, L, false),
        c2("nhwc 5x5 to 1 pixel stride 2",
           1,
           6,
           5,
           5,
           5,
           5,
           {0, 0},
           {0, 0},
           {2, 2},
           {1, 1},
           L,
           false),
        c2("nchw 3x3 s1 p1 wide", 2, 5, 18, 70, 3, 3, {1, 1}, {1, 1}, {1, 1}, {1, 1}, F, false),
        c2("nchw 3x3 s1 p1 14x14 c17 conv mode",
           2,
           17,
           14,
           14,
           3,
           3,
           {1, 1},
           {1, 1},
           {1, 1},
           {1, 1},
           F,
           true),
        c2("nchw 3x3 s2 p1", 2, 6, 15, 13, 3, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}, F, false),
        c2("nchw 5x5 s1 p2", 2, 9, 21, 35, 5, 5, {2, 2}, {2, 2}, {1, 1}, {1, 1}, F, false),
        c2("nchw 5x5 s2 p2 conv mode", 2, 4, 12, 11, 5, 5, {2, 2}, {2, 2}, {2, 2}, {1, 1}, F, true),
        c2("nchw 7x7 s1 p3 conv mode", 2, 6, 16, 16, 7, 7, {3, 3}, {3, 3}, {1, 1}, {1, 1}, F, true),
        c2("nchw 7x7 s1 p3 asymmetric",
           1,
           11,
           13,
           18,
           7,
           7,
           {2, 3},
           {4, 1},
           {1, 1},
           {1, 1},
           F,
           false),
        c2("nchw 7x7 s2 p3", 2, 3, 14, 14, 7, 7, {3, 3}, {3, 3}, {2, 2}, {1, 1}, F, false),
        c2("nchw 1-D dilated", 2, 4, 1, 33, 1, 3, {0, 2}, {0, 2}, {1, 1}, {1, 2}, F, false),
        Case{.name = "ndhwc 3x3x3 s1 p1",
             .n = 2,
             .c = 12,
             .in = {6, 9, 10},
             .filter = {3, 3, 3},
             .pre = {1, 1, 1},
             .post = {1, 1, 1},
             .stride = {1, 1, 1},
             .dil = {1, 1, 1},
             .nhwc = L,
             .flip = false},
        Case{.name = "ndhwc 3x3x3 asymmetric conv mode",
             .n = 1,
             .c = 16,
             .in = {5, 6, 7},
             .filter = {3, 3, 3},
             .pre = {1, 0, 1},
             .post = {0, 2, 1},
             .stride = {1, 1, 1},
             .dil = {1, 1, 1},
             .nhwc = L,
             .flip = true},
        Case{.name = "ncdhw 3x3x3 s2 p1",
             .n = 2,
             .c = 4,
             .in = {5, 7, 6},
             .filter = {3, 3, 3},
             .pre = {1, 1, 1},
             .post = {1, 1, 1},
             .stride = {2, 2, 2},
             .dil = {1, 1, 1},
             .nhwc = F,
             .flip = false},
        Case{.name = "ndhwc 2x3x2 mixed stride dilation",
             .n = 2,
             .c = 5,
             .in = {4, 8, 7},
             .filter = {2, 3, 2},
             .pre = {0, 1, 1},
             .post = {1, 1, 0},
             .stride = {1, 2, 1},
             .dil = {1, 1, 2},
             .nhwc = L,
             .flip = true},
        Case{.name = "ncdhw 3x3x3 s1 conv mode",
             .n = 1,
             .c = 3,
             .in = {4, 5, 6},
             .filter = {3, 3, 3},
             .pre = {1, 1, 1},
             .post = {1, 1, 1},
             .stride = {1, 1, 1},
             .dil = {1, 1, 1},
             .nhwc = F,
             .flip = true},
    };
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

/// The classes here: the path (variant, layout, ndims), the baked filter extent and stride (k, stride), the vector
/// width (vec) as the form.
EmuKeys emuKeys(const nlohmann::json& kv)
{
    return {keyOf(kv, {"dtype", "tile", "vec", "k", "stride"}),
            kv.at("k").dump() + " " + kv.at("stride").dump(),
            {"vec " + kv.at("vec").dump()},
            kv.at("k") == 0};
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
/// that large: f32 reaches it with half runLarge's f16 elements (2 x 64 x 2050 x 2050, 2.15e9 bytes; image 1's later rows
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
        const std::string name = std::string("conv_depthwise_valu_") + directionName(dir);
        const std::string desc = root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json";
        if(emuCases())
        {
            failures += runDescriptorEmu(ctx, dir, desc, target, cases(), runs);
            continue;
        }
        failures += runDescriptor(ctx, dir, desc, target, cases(), runs);
        failures += runLarge(ctx, dir, desc, target, {true, false}, runs);
    }
    if(emuCases())
    {
        // The large problem once, last (forward, channels-last: the floor's 64-bit body).
        const std::string name = "conv_depthwise_valu_fwd";
        failures += runLargeOne(ctx,
                                Direction::FWD,
                                root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json",
                                target,
                                true,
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
