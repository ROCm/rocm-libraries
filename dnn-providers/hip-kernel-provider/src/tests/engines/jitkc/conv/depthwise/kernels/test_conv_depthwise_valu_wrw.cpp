// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_depthwise_valu_wrw and its fold (conv_depthwise_valu_wrw_fold): every shipped knob vector
// (floor, tile, vtile; every filter, multiplier and dtype) on every case of the list below it admits,
// through the C API JIT, against an f64 CPU reference (conv_dw_test.h). Each run takes three
// partitionings of the reduction rows: one partition (direct: the partial kernel writes dw), three
// partitions and one row a partition, the last two followed by the fold. dw and the workspace are poisoned first; a second run must
// reproduce the bits, and every partitioning must agree with the reference. The cases cover
// channels-last and channels-first, 1-D / 2-D / 3-D, each baked filter at unit stride and at stride 2,
// dilation, asymmetric padding, convolution mode, depth multiplier 2, channel counts past one block
// and off every vector width, and rows whose width is off every strip. Every vector must run at least
// one case. On the emulator (JITKC_TEST_CASES=emu) a subset runs: see emuSelect and runEmu.
#include "conv_dw_test.h"

#include <cstdio>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace jitkc_test;
using namespace jitkc_test::dw;

namespace
{

std::deque<std::string>& names()
{
    static std::deque<std::string> s_names;
    return s_names;
}

const char* keep(const std::string& s)
{
    names().push_back(s);
    return names().back().c_str();
}

Case make(const std::string& name,
          int64_t n,
          int64_t c,
          Dims3 in,
          Dims3 filter,
          Dims3 pre,
          Dims3 post,
          Dims3 stride,
          Dims3 dil,
          bool nhwc,
          bool flip,
          int64_t mult)
{
    return Case{.name = keep(name),
                .n = n,
                .c = c,
                .in = in,
                .filter = filter,
                .pre = pre,
                .post = post,
                .stride = stride,
                .dil = dil,
                .nhwc = nhwc,
                .flip = flip,
                .mult = mult};
}

std::vector<Case> cases()
{
    std::vector<Case> c;
    for(const bool nhwc : {false, true})
    {
        const std::string l = nhwc ? "nhwc " : "nchw ";
        for(const int64_t mult : {int64_t{1}, int64_t{2}})
        {
            const std::string m = mult == 2 ? " mult 2" : "";
            // Each baked filter at unit stride (width 33: off every strip) and at stride 2.
            c.push_back(make(l + "3x3 s1 p1" + m,
                             2,
                             24,
                             {1, 13, 33},
                             {1, 3, 3},
                             {0, 1, 1},
                             {0, 1, 1},
                             {1, 1, 1},
                             {1, 1, 1},
                             nhwc,
                             false,
                             mult));
            c.push_back(make(l + "3x3 s2 p1 conv mode" + m,
                             2,
                             8,
                             {1, 15, 17},
                             {1, 3, 3},
                             {0, 1, 1},
                             {0, 1, 1},
                             {1, 2, 2},
                             {1, 1, 1},
                             nhwc,
                             true,
                             mult));
            c.push_back(make(l + "5x5 s1 p2 conv mode" + m,
                             2,
                             16,
                             {1, 11, 21},
                             {1, 5, 5},
                             {0, 2, 2},
                             {0, 2, 2},
                             {1, 1, 1},
                             {1, 1, 1},
                             nhwc,
                             true,
                             mult));
            c.push_back(make(l + "7x7 s1 p3" + m,
                             1,
                             8,
                             {1, 12, 26},
                             {1, 7, 7},
                             {0, 3, 3},
                             {0, 3, 3},
                             {1, 1, 1},
                             {1, 1, 1},
                             nhwc,
                             false,
                             mult));
            c.push_back(make(l + "7x7 s2 p3" + m,
                             2,
                             8,
                             {1, 14, 15},
                             {1, 7, 7},
                             {0, 3, 3},
                             {0, 3, 3},
                             {1, 2, 2},
                             {1, 1, 1},
                             nhwc,
                             false,
                             mult));
            c.push_back(make(l + "1x4 asymmetric" + m,
                             2,
                             6,
                             {1, 3, 40},
                             {1, 1, 4},
                             {0, 0, 2},
                             {0, 0, 1},
                             {1, 1, 1},
                             {1, 1, 1},
                             nhwc,
                             true,
                             mult));
            c.push_back(make(l + "1-D k31 p15" + m,
                             2,
                             5,
                             {1, 1, 300},
                             {1, 1, 31},
                             {0, 0, 15},
                             {0, 0, 15},
                             {1, 1, 1},
                             {1, 1, 1},
                             nhwc,
                             false,
                             mult));
            c.push_back(make(l + "3x3x3 s1 p1" + m,
                             2,
                             6,
                             {5, 6, 7},
                             {3, 3, 3},
                             {1, 1, 1},
                             {1, 1, 1},
                             {1, 1, 1},
                             {1, 1, 1},
                             nhwc,
                             mult == 2,
                             mult));
            c.push_back(make(l + "3x3x3 s2 asymmetric" + m,
                             1,
                             4,
                             {6, 7, 8},
                             {3, 3, 3},
                             {1, 0, 1},
                             {0, 2, 1},
                             {2, 2, 2},
                             {1, 1, 1},
                             nhwc,
                             false,
                             mult));
            // Runtime filters (floor only): dilation, mixed strides, 1-D, 3-D.
            c.push_back(make(l + "3x3 dilation 2" + m,
                             2,
                             5,
                             {1, 16, 18},
                             {1, 3, 3},
                             {0, 2, 2},
                             {0, 2, 2},
                             {1, 1, 1},
                             {1, 2, 2},
                             nhwc,
                             true,
                             mult));
            c.push_back(make(l + "2x3x2 mixed stride dilation" + m,
                             2,
                             3,
                             {4, 8, 7},
                             {2, 3, 2},
                             {0, 1, 1},
                             {1, 1, 0},
                             {1, 2, 1},
                             {2, 1, 1},
                             nhwc,
                             false,
                             mult));
        }
    }
    // Channels past one block of 64 (channels-last floor / tile) and the vector tiles' lanes: 520 = 65
    // vectors of 8, more than 64; 3x3 and 5x5 at width 9, off every strip.
    for(const auto& [r, w] : std::vector<std::pair<int64_t, int64_t>>{{3, 9}, {5, 9}, {7, 10}})
    {
        c.push_back(make("nhwc " + std::to_string(r) + "x" + std::to_string(r) + " 520 channels",
                         1,
                         520,
                         {1, 4, w},
                         {1, r, r},
                         {0, r / 2, r / 2},
                         {0, r / 2, r / 2},
                         {1, 1, 1},
                         {1, 1, 1},
                         true,
                         r == 5,
                         1));
    }
    // The hankel configs (channels-last, 16-bit, C a multiple of 8, stride 1 or 2): 5x5 at stride 2 (no case above
    // takes it), several q-column tiles with the last one crossing wo (70 columns), channels past one and two
    // 64-channel groups (136), and stride 2 with 7x7 over an odd width.
    c.push_back(make("nhwc 5x5 s2 p2 conv mode",
                     2,
                     24,
                     {1, 17, 19},
                     {1, 5, 5},
                     {0, 2, 2},
                     {0, 2, 2},
                     {1, 2, 2},
                     {1, 1, 1},
                     true,
                     true,
                     1));
    c.push_back(make("nhwc 3x3 s1 p1 wide",
                     2,
                     16,
                     {1, 9, 70},
                     {1, 3, 3},
                     {0, 1, 1},
                     {0, 1, 1},
                     {1, 1, 1},
                     {1, 1, 1},
                     true,
                     false,
                     1));
    c.push_back(make("nhwc 7x7 s2 p3 136 channels",
                     1,
                     136,
                     {1, 11, 23},
                     {1, 7, 7},
                     {0, 3, 3},
                     {0, 3, 3},
                     {1, 2, 2},
                     {1, 1, 1},
                     true,
                     false,
                     1));
    c.push_back(make("nchw 3x3 70 channels to 1 pixel",
                     3,
                     70,
                     {1, 3, 3},
                     {1, 3, 3},
                     {0, 0, 0},
                     {0, 0, 0},
                     {1, 1, 1},
                     {1, 1, 1},
                     false,
                     false,
                     1));
    return c;
}

/// The reduction rows (N x output depth x output rows) cut into about @p want partitions.
struct Split
{
    int64_t partitions, rowsPerPartition;
};

Split splitOf(const Case& cs, int64_t want)
{
    const Dims3 o = cs.out();
    const int64_t rows = cs.n * o[0] * o[1];
    const int64_t per = (rows + want - 1) / want;
    return {(rows + per - 1) / per, per};
}

std::vector<std::pair<std::string, int64_t>> argsOf(const Case& cs, const Split& s)
{
    const Dims3 o = cs.out();
    auto a = problemArgs(
        cs, packed(cs.c, cs.in, cs.nhwc), filterStrides(cs.filter), packed(cs.k(), o, cs.nhwc));
    a.emplace_back("partitions", s.partitions);
    a.emplace_back("rows_per_partition", s.rowsPerPartition);
    a.emplace_back("direct", s.partitions == 1 ? 1 : 0);
    // hipMalloc'd: 256-byte aligned.
    a.emplace_back("x_align", 256);
    a.emplace_back("y_align", 256);
    return a;
}

bool admitsWrw(const Compiled& k, const Case& cs)
{
    jitkcArgs_t* a = makeArgs(argsOf(cs, splitOf(cs, 3)), nullptr, nullptr, nullptr);
    jitkcArgsSetPtr(a, "partial", nullptr);
    const bool ok = jitkcArtifactCheckArgs(k.art, a, nullptr) == JITKC_STATUS_SUCCESS;
    jitkcArgsDestroy(a);
    return ok;
}

/// One admitted case under one partitioning: poisoned dw and workspace, partial and fold twice
/// (bitwise repeat), f64 reference. 0 when it passes. special: x and dy carry +inf / NaN / -inf and
/// every dw element must have the reference's class (PyTorch semantics).
int runSplit(const Compiled& partial,
             const Compiled& fold,
             const Case& cs,
             int64_t want,
             const std::string& dt,
             const std::string& desc,
             const std::string& label,
             bool special = false)
{
    const Dims3 o = cs.out();
    const Strides5 xs = packed(cs.c, cs.in, cs.nhwc);
    const Strides5 ys = packed(cs.k(), o, cs.nhwc);
    const Strides5 ws = filterStrides(cs.filter);
    const Split s = splitOf(cs, want);
    const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
    Buf x(dt, static_cast<size_t>(cs.n * cs.c * cs.in[0] * cs.in[1] * cs.in[2]));
    Buf w(dt, static_cast<size_t>(cs.k() * taps));
    Buf y(dt, static_cast<size_t>(cs.n * cs.k() * o[0] * o[1] * o[2]));
    Buf ws32("f32", static_cast<size_t>(s.partitions * cs.k() * taps));
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&x, &y})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    if(special)
    {
        plantSpecials(x, y);
    }
    x.up();
    y.up();
    HIP_OK(hipMemset(w.dev, 0x7f, w.host.size()));
    HIP_OK(hipMemset(ws32.dev, 0x7f, ws32.host.size()));
    const auto ints = argsOf(cs, s);
    const auto launch = [&](const Compiled& k) {
        jitkcArgs_t* a = makeArgs(ints, x.dev, w.dev, y.dev);
        jitkcArgsSetPtr(a, "partial", ws32.dev);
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
    const auto run = [&]() { return launch(partial) && (s.partitions == 1 || launch(fold)); };
    const std::string split = std::to_string(s.partitions) + "p";
    if(!run())
    {
        std::printf("wrw %-4s %-60s %-40s %-5s FAIL (launch)\n",
                    dt.c_str(),
                    label.c_str(),
                    cs.name,
                    split.c_str());
        return 1;
    }
    w.down();
    const std::vector<uint8_t> first = w.host;
    // The repeat run (bitwise determinism) is left out on the emulator, which runs the waves in one fixed order: a
    // race cannot show there.
    if(!emuCases())
    {
        if(!run())
        {
            return 1;
        }
        w.down();
    }
    const bool repeatable = first == w.host;
    const std::vector<double> ref = reference(Direction::WRW, cs, x, xs, w, ws, y, ys);
    double err = 0;
    int64_t classMismatches = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        const double v = w.get(i);
        if(valueClass(v) != valueClass(ref[i]))
        {
            ++classMismatches;
        }
        if(valueClass(ref[i]) != 0)
        {
            continue;
        }
        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
        err = std::isnan(e) ? INFINITY : std::max(err, e);
    }
    const bool ok
        = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, reductionOf(Direction::WRW, cs)))
              .ok(err)
          && repeatable && classMismatches == 0;
    if(!ok)
    {
        std::printf(
            "wrw %-4s %-60s %-40s %-5s%s max err %.2e, %lld non-finite class mismatches %sFAIL\n",
            dt.c_str(),
            label.c_str(),
            cs.name,
            split.c_str(),
            special ? " [specials]" : "",
            err,
            static_cast<long long>(classMismatches),
            repeatable ? "" : "NOT REPEATABLE ");
    }
    return ok ? 0 : 1;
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

/// The classes here: the path (variant, layout, depth multiplier), the baked filter (filter, hstride), the forms: the
/// vector tile's channels a thread and strip columns, the hankel schedule and body. The partitions' target (bpc,
/// fill) only steers the engine's plan: one class.
EmuKeys emuKeys(const nlohmann::json& kv)
{
    const std::string vt = kv.at("vtile");
    const size_t s = vt.find('s');
    return {keyOf(kv, {"dtype", "filter", "hstride", "vtile", "bpc", "fill", "hankel", "form"}),
            kv.at("filter").dump() + " " + kv.at("hstride").dump(),
            {"channels " + vt.substr(0, s),
             "strip " + (s == std::string::npos ? std::string() : vt.substr(s)),
             "hankel " + kv.at("hankel").dump(),
             "form " + kv.at("form").dump()},
            kv.at("filter") == "none"};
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
    add(cs.c > 64, "channels past 64");
    return k;
}

/// admitsWrw without compiling (the kernel's facts and applicability).
bool admitsKnobs(const jitkcKernel_t* kern,
                 const std::string& knobs,
                 const std::string& target,
                 const Case& cs)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    jitkcKnobsSetJson(kn, knobs.c_str(), nullptr);
    jitkcArgs_t* a = makeArgs(argsOf(cs, splitOf(cs, 3)), nullptr, nullptr, nullptr);
    jitkcArgsSetPtr(a, "partial", nullptr);
    const bool ok
        = jitkcKernelCheckArgs(kern, kn, target.c_str(), a, nullptr) == JITKC_STATUS_SUCCESS;
    jitkcArgsDestroy(a);
    jitkcKnobsDestroy(kn);
    return ok;
}

struct EmuRun
{
    std::string knobs;
    std::vector<std::pair<const Case*, bool>>
        cases; // (case, first: the twin and every partitioning)
};

/// The emulator's runs of the descriptor. Each baked filter and stride of a path, each form of a path and each dtype
/// of a variant is a class (a tile only sizes the same code unless it is a form). The first vector of each class runs
/// its first case (every partitioning, the special-values twin on three); one with new baked values also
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

/// The emulator's runs (emuSelect): a vector's first case under one partition (direct), three (its special-values
/// twin) and one row a partition; its other cases under three.
int runEmu(jitkcContext_t* ctx,
           const jitkcKernel_t* kern,
           const jitkcKernel_t* foldKern,
           const std::string& desc,
           const std::string& target,
           const std::vector<std::string>& vectors,
           const std::vector<Case>& all,
           std::map<std::string, std::unique_ptr<Compiled>>& folds,
           int& runs)
{
    std::vector<std::string> unadmitted;
    const auto plan = emuSelect(kern, target, vectors, all, emuKeys, unadmitted);
    int failures = 0;
    for(const auto& knobs : unadmitted)
    {
        std::printf("wrw %-60s FAIL (no case admits it)\n", knobs.c_str());
        ++failures;
    }
    size_t splitRuns = 0;
    for(const EmuRun& r : plan)
    {
        const std::string dt = nlohmann::json::parse(r.knobs).at("dtype");
        const std::string label = shortLabel(r.knobs);
        const Compiled partial(ctx, kern, r.knobs, target);
        auto& fold = folds[dt];
        if(!fold)
        {
            fold = std::make_unique<Compiled>(
                ctx, foldKern, nlohmann::json{{"dtype", dt}}.dump(), target);
        }
        if(partial.art == nullptr || fold->art == nullptr)
        {
            std::printf("wrw %-4s %-60s COMPILE FAIL: %s\n",
                        dt.c_str(),
                        label.c_str(),
                        partial.art == nullptr ? partial.err.c_str() : fold->err.c_str());
            ++failures;
            continue;
        }
        int bad = 0;
        for(const auto& [cs, first] : r.cases)
        {
            const Dims3 o = cs->out();
            for(const int64_t want : {int64_t{1}, int64_t{3}, cs->n * o[0] * o[1]})
            {
                if(first || want == 3)
                {
                    bad += runSplit(partial, *fold, *cs, want, dt, desc, label, first && want == 3);
                    ++runs;
                    ++splitRuns;
                }
            }
        }
        failures += bad;
        std::printf("wrw %-4s %-60s %3zu cases %s\n",
                    dt.c_str(),
                    label.c_str(),
                    r.cases.size(),
                    bad != 0 ? "FAIL" : "PASS");
    }
    std::printf("emulator cases (JITKC_TEST_CASES=emu): wrw: %zu of %zu configs (each class, each "
                "variant and "
                "dtype), %zu partitioned runs\n",
                plan.size(),
                vectors.size(),
                splitRuns);
    return failures;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    const std::string name = "conv_depthwise_valu_wrw";
    const std::string desc = root + "/depthwise/kernels/" + name + "/" + name + ".jitkcd.json";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        jitkcContextDestroy(ctx);
        return 1;
    }
    const std::vector<Case> all = cases();
    const auto vectors = shippedVectors(desc, kern, target);
    std::printf("%s: %zu shipped vectors on %s\n", desc.c_str(), vectors.size(), target.c_str());
    const std::string foldName = name + "_fold";
    const std::string foldDesc
        = root + "/depthwise/kernels/" + foldName + "/" + foldName + ".jitkcd.json";
    jitkcKernel_t* foldKern = nullptr;
    if(jitkcKernelLoadFile(ctx, foldDesc.c_str(), &foldKern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", foldDesc.c_str(), jitkcDiagMessage(d));
        jitkcKernelDestroy(kern);
        jitkcContextDestroy(ctx);
        return 1;
    }
    std::map<std::string, std::unique_ptr<Compiled>> folds;
    int failures = 0;
    int runs = 0;
    if(emuCases())
    {
        failures += runEmu(ctx, kern, foldKern, desc, target, vectors, all, folds, runs);
    }
    for(const auto& knobs : emuCases() ? std::vector<std::string>{} : vectors)
    {
        const std::string dt = nlohmann::json::parse(knobs).at("dtype");
        const std::string label = shortLabel(knobs);
        const Compiled partial(ctx, kern, knobs, target);
        auto& fold = folds[dt];
        if(!fold)
        {
            fold = std::make_unique<Compiled>(
                ctx, foldKern, nlohmann::json{{"dtype", dt}}.dump(), target);
        }
        if(partial.art == nullptr || fold->art == nullptr)
        {
            std::printf("wrw %-4s %-60s COMPILE FAIL: %s\n",
                        dt.c_str(),
                        label.c_str(),
                        partial.art == nullptr ? partial.err.c_str() : fold->err.c_str());
            ++failures;
            continue;
        }
        int ran = 0;
        int bad = 0;
        for(const Case& cs : all)
        {
            if(!admitsWrw(partial, cs))
            {
                continue;
            }
            const Dims3 o = cs.out();
            for(const int64_t want : {int64_t{1}, int64_t{3}, cs.n * o[0] * o[1]})
            {
                bad += runSplit(partial, *fold, cs, want, dt, desc, label);
                ++runs;
                if(want == 3)
                {
                    // The special-values twin (PyTorch semantics for inf / NaN), on the fold path.
                    bad += runSplit(partial, *fold, cs, want, dt, desc, label, true);
                    ++runs;
                }
            }
            ++ran;
        }
        failures += bad;
        std::printf("wrw %-4s %-60s %3d cases %s\n",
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
    folds.clear();
    jitkcKernelDestroy(foldKern);
    jitkcKernelDestroy(kern);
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
