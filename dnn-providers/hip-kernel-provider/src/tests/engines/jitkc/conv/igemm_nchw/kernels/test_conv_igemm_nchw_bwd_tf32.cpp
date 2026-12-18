// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_igemm_nchw_bwd_tf32: the three-bf16 (TF32) sibling of conv_igemm_nchw_bwd against an f64 CPU reference of
// the f32 inputs, through the C API JIT, as the engine plans it: conv_tf32_split writes dy as N x 3K x (Z P Q) bf16
// with k blocks [hi | hi' | lo] and the filter as 3K x (C T R S) with [hi | lo | hi'], then the kernel runs the bf16
// problem with 3K reduction channels and writes dx in f32. Every knob vector of the descriptor's catalog that the
// target admits (the original's f32x3 configs) runs at least once: the cases cover every (stride, taps, flat) class
// of the catalog, 1-D through 3-D (the kernel is the same at every rank; the engine admits 3-D strided problems
// only, which the 3-D cases stand for), the edges (padding past the stride, k tails), and non-finite twins
// (infinities on edge filter taps and NaN in dy: PyTorch's semantics, through the split's hi' blocks and the
// kernel's fix-up). dx is poisoned first and must be written everywhere; a second launch must reproduce the bits.
// On the emulator (JITKC_TEST_CASES=emu, emuThin) every case runs and every knob value (tile fields apart) runs at
// least once; cases of two images run one.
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
#include <deque>
#include <exception>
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

using Dims3 = std::array<int64_t, 3>; // d, h, w (1-D and 2-D lead with extent 1)

struct Case
{
    const char* name;
    int64_t n, c, k;
    Dims3 in, filter, pre, post, stride, dil;
    bool specials = false; // infinities and NaN planted in w and dy

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + pre[a] + post[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
    int64_t dyPlane() const
    {
        const Dims3 o = out();
        return o[0] * o[1] * o[2];
    }
    int64_t filterRun() const
    {
        return c * filter[0] * filter[1] * filter[2];
    }
    int64_t dxElems() const
    {
        return n * c * in[0] * in[1] * in[2];
    }
    int64_t dyElems() const
    {
        return n * k * dyPlane();
    }
    int64_t wElems() const
    {
        return k * filterRun();
    }
};

constexpr Dims3 ONE{1, 1, 1};
constexpr Dims3 ZERO{0, 0, 0};

Case line(const char* name,
          int64_t n,
          int64_t c,
          int64_t k,
          int64_t w,
          int64_t s,
          int64_t stride,
          int64_t pad,
          int64_t post)
{
    return {.name = name,
            .n = n,
            .c = c,
            .k = k,
            .in = {1, 1, w},
            .filter = {1, 1, s},
            .pre = {0, 0, pad},
            .post = {0, 0, post},
            .stride = {1, 1, stride},
            .dil = ONE};
}

std::vector<Case> cases()
{
    std::vector<Case> c;
    // Stride 1 (one phase): every taps class of the catalog (3, 5, 7, 9; 11 with the 16-element halo).
    c.push_back(line("s1 S3", 2, 70, 40, 301, 3, 1, 1, 1));
    c.push_back(line("s1 S5", 2, 48, 72, 203, 5, 1, 2, 2));
    c.push_back(line("s1 S7", 2, 40, 33, 190, 7, 1, 3, 3));
    c.push_back(line("s1 S9", 2, 40, 36, 230, 9, 1, 4, 4));
    c.push_back(line("s1 S11", 1, 64, 64, 260, 11, 1, 5, 5));
    // Strides 2-8: one and two taps a phase, three at stride 3, padding past the stride.
    c.push_back(line("s2 S1 odd row", 2, 72, 40, 199, 1, 2, 0, 0));
    c.push_back(line("s2 S4 pad 1", 2, 48, 40, 254, 4, 2, 1, 1));
    c.push_back(line("s2 S3 pad 5", 2, 32, 36, 241, 3, 2, 5, 4));
    c.push_back(line("s3 S7", 2, 40, 32, 300, 7, 3, 2, 2));
    c.push_back(line("s4 S1", 2, 40, 33, 397, 1, 4, 0, 0));
    c.push_back(line("s4 S8 pad 2", 2, 32, 40, 400, 8, 4, 2, 2));
    c.push_back(line("s5 S10", 2, 32, 40, 400, 10, 5, 3, 2));
    c.push_back(line("s6 S12", 2, 32, 40, 480, 12, 6, 3, 3));
    c.push_back(line("s8 S16", 2, 32, 32, 512, 16, 8, 4, 4));
    // Flat problems (no padding, filter <= stride, dx = stride x dy) whose planes the 8-element vector divides:
    // strided 1x1 (flat 1) and 2x2 patchify (flat 2), 2-D and 3-D.
    c.push_back({.name = "flat s2 1x1",
                 .n = 2,
                 .c = 40,
                 .k = 48,
                 .in = {1, 16, 32},
                 .filter = {1, 1, 1},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "flat s2 2x2 patchify",
                 .n = 3,
                 .c = 64,
                 .k = 40,
                 .in = {1, 16, 32},
                 .filter = {1, 2, 2},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "flat s2 2x2x2",
                 .n = 2,
                 .c = 64,
                 .k = 32,
                 .in = {4, 8, 16},
                 .filter = {2, 2, 2},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {2, 2, 2},
                 .dil = ONE});
    // The class the engine admits: 3-D, stride 2 or more on every axis, at least 27 taps.
    c.push_back({.name = "3-D 3x3x3 s2",
                 .n = 2,
                 .c = 32,
                 .k = 20,
                 .in = {7, 9, 11},
                 .filter = {3, 3, 3},
                 .pre = {1, 1, 1},
                 .post = {1, 1, 1},
                 .stride = {2, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "3-D 3x3x3 s2 wide",
                 .n = 1,
                 .c = 64,
                 .k = 48,
                 .in = {9, 17, 66},
                 .filter = {3, 3, 3},
                 .pre = {1, 1, 1},
                 .post = {1, 1, 1},
                 .stride = {2, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "3-D 3x3x3 s3",
                 .n = 1,
                 .c = 32,
                 .k = 24,
                 .in = {8, 10, 50},
                 .filter = {3, 3, 3},
                 .pre = {1, 1, 1},
                 .post = {1, 1, 1},
                 .stride = {3, 3, 3},
                 .dil = ONE});
    c.push_back({.name = "3-D 4x4x4 s2",
                 .n = 1,
                 .c = 32,
                 .k = 16,
                 .in = {6, 8, 40},
                 .filter = {4, 4, 4},
                 .pre = {1, 1, 1},
                 .post = {1, 1, 1},
                 .stride = {2, 2, 2},
                 .dil = ONE});
    // Non-finite twins: infinities on filter taps whose dy lies past the row for the edge outputs, NaN in dy.
    for(const char* name : {"s2 S3 pad 5", "3-D 3x3x3 s2", "flat s2 2x2 patchify"})
    {
        for(const Case& b : std::vector<Case>(c))
        {
            if(std::string(b.name) == name)
            {
                static std::deque<std::string> s_names; // stable storage for the twins' names
                Case t = b;
                t.specials = true;
                t.name = s_names.emplace_back(std::string(b.name) + " specials").c_str();
                c.push_back(t);
            }
        }
    }
    if(emuCases())
    {
        // The emulator: one image where the case has two (three stay: several images, an odd count).
        for(Case& x : c)
        {
            x.n = x.n == 2 ? 1 : x.n;
        }
    }
    return c;
}

/// dx in f64, [N, C, D, H, W], from the f32 dy and w: per dx element a gather over (k, filter tap).
std::vector<double> reference(const Case& cs, const Buf& dy, const Buf& w)
{
    const Dims3 o = cs.out();
    std::vector<double> dx(static_cast<size_t>(cs.dxElems()), 0.0);
    const auto coord = [&](size_t a, int64_t i, int64_t t) -> int64_t {
        const int64_t v = i + cs.pre[a] - t * cs.dil[a];
        if(v < 0 || v % cs.stride[a] != 0 || v / cs.stride[a] >= o[a])
        {
            return -1;
        }
        return v / cs.stride[a];
    };
    size_t idx = 0;
    for(int64_t n = 0; n < cs.n; ++n)
    {
        for(int64_t c = 0; c < cs.c; ++c)
        {
            for(int64_t d = 0; d < cs.in[0]; ++d)
            {
                for(int64_t h = 0; h < cs.in[1]; ++h)
                {
                    for(int64_t xw = 0; xw < cs.in[2]; ++xw, ++idx)
                    {
                        double acc = 0;
                        for(int64_t t = 0; t < cs.filter[0]; ++t)
                        {
                            const int64_t z = coord(0, d, t);
                            for(int64_t r = 0; z >= 0 && r < cs.filter[1]; ++r)
                            {
                                const int64_t p = coord(1, h, r);
                                for(int64_t s = 0; p >= 0 && s < cs.filter[2]; ++s)
                                {
                                    const int64_t q = coord(2, xw, s);
                                    if(q < 0)
                                    {
                                        continue;
                                    }
                                    for(int64_t k = 0; k < cs.k; ++k)
                                    {
                                        const auto yi = static_cast<size_t>(
                                            (((n * cs.k + k) * o[0] + z) * o[1] + p) * o[2] + q);
                                        const auto wi = static_cast<size_t>(
                                            (((k * cs.c + c) * cs.filter[0] + t) * cs.filter[1] + r)
                                                * cs.filter[2]
                                            + s);
                                        acc += static_cast<double>(dy.get(yi))
                                               * static_cast<double>(w.get(wi));
                                    }
                                }
                            }
                        }
                        dx[idx] = acc;
                    }
                }
            }
        }
    }
    return dx;
}

/// The kernel's runtime values for the tripled problem (K = 3K, the split's packed strides), as the engine binds
/// them (JitkcConvIgemmNchw.cpp, igemmNchwTf32Plan).
std::vector<std::pair<const char*, int64_t>> problemInts(const Case& cs)
{
    const Dims3 o = cs.out();
    const int64_t k3 = cs.k * 3;
    const int64_t dxPlane = cs.in[0] * cs.in[1] * cs.in[2];
    const int64_t taps = cs.filter[0] * cs.filter[1] * cs.filter[2];
    return {{"N", cs.n},
            {"C", cs.c},
            {"K", k3},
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
            {"G", 1},
            {"flip", 0},
            {"x_sn", cs.c * dxPlane},
            {"x_sc", dxPlane},
            {"x_sd", cs.in[1] * cs.in[2]},
            {"x_sh", cs.in[2]},
            {"x_sw", 1},
            {"w_sk", cs.c * taps},
            {"w_sc", taps},
            {"w_sd", cs.filter[1] * cs.filter[2]},
            {"w_sh", cs.filter[2]},
            {"w_sw", 1},
            {"y_sn", k3 * cs.dyPlane()},
            {"y_sk", cs.dyPlane()},
            {"y_sz", o[1] * o[2]},
            {"y_sp", o[2]},
            {"y_sq", 1}};
}

struct ArgsDeleter
{
    void operator()(jitkcArgs_t* a) const
    {
        jitkcArgsDestroy(a);
    }
};
using Args = std::unique_ptr<jitkcArgs_t, ArgsDeleter>;

Args argsFor(const Case& cs, void* dx, void* wsplit, void* ysplit)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "x", dx);
    jitkcArgsSetPtr(a, "w", wsplit);
    jitkcArgsSetPtr(a, "y", ysplit);
    for(const auto& [name, v] : problemInts(cs))
    {
        jitkcArgsSetInt(a, name, v);
    }
    return Args(a);
}

/// The split's arguments: dy [hi | hi' | lo] (pattern 24) and the filter [hi | lo | hi'] (36) along K.
Args splitArgsFor(const Case& cs, void* dy, void* ysplit, void* w, void* wsplit)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "a_src", dy);
    jitkcArgsSetPtr(a, "a_dst", ysplit);
    jitkcArgsSetPtr(a, "b_src", w);
    jitkcArgsSetPtr(a, "b_dst", wsplit);
    const std::vector<std::pair<const char*, int64_t>> ints = {{"a_outer", cs.n},
                                                               {"a_groups", 1},
                                                               {"a_cg", cs.k},
                                                               {"a_inner", cs.dyPlane()},
                                                               {"a_pattern", 24},
                                                               {"b_outer", 1},
                                                               {"b_groups", 1},
                                                               {"b_cg", cs.k},
                                                               {"b_inner", cs.filterRun()},
                                                               {"b_pattern", 36}};
    for(const auto& [name, v] : ints)
    {
        jitkcArgsSetInt(a, name, v);
    }
    return Args(a);
}

/// The descriptor's knob domains (schema).
struct Domains
{
    std::vector<int64_t> stride, taps, flat, tile;
};

Domains domainsOf(const jitkcKernel_t* kern)
{
    const auto schema = nlohmann::json::parse(jitkcKernelSchemaJson(kern));
    Domains d;
    for(const auto& kj : schema["knobs"])
    {
        const std::string n = kj["name"];
        const std::map<std::string, std::vector<int64_t>*> fields{
            {"stride", &d.stride}, {"taps", &d.taps}, {"flat", &d.flat}, {"tile", &d.tile}};
        const auto it = fields.find(n);
        if(it != fields.end())
        {
            for(const auto& v : kj["values"])
            {
                it->second->push_back(v.get<int64_t>());
            }
        }
    }
    return d;
}

std::string knobJson(int64_t stride, int64_t taps, int64_t flat, int64_t tile)
{
    const nlohmann::json j = {{"dtype", "f32"},
                              {"math", "bf16x3"},
                              {"mma", 16},
                              {"stride", stride},
                              {"taps", taps},
                              {"flat", flat},
                              {"hdil", 1},
                              {"vec", 8},
                              {"tile", tile}};
    return j.dump();
}

struct KnobsDeleter
{
    void operator()(jitkcKnobs_t* k) const
    {
        jitkcKnobsDestroy(k);
    }
};
using Knobs = std::unique_ptr<jitkcKnobs_t, KnobsDeleter>;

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

/// Every vector of the catalog that is valid on @p target (knob domains and constraints).
std::set<std::string>
    catalogOn(const jitkcKernel_t* kern, const Domains& d, const std::string& target)
{
    std::set<std::string> out;
    for(const int64_t st : d.stride)
    {
        for(const int64_t tp : d.taps)
        {
            for(const int64_t fl : d.flat)
            {
                for(const int64_t tile : d.tile)
                {
                    const auto j = knobJson(st, tp, fl, tile);
                    const auto kn = knobsOf(kern, j);
                    if(kn
                       && jitkcCheck(kern, kn.get(), target.c_str(), nullptr)
                              == JITKC_STATUS_SUCCESS)
                    {
                        out.insert(j);
                    }
                }
            }
        }
    }
    return out;
}

/// The vectors that serve @p cs on @p target (constraints, facts and applicability of the tripled problem).
std::vector<std::string>
    admitted(const jitkcKernel_t* kern, const Domains& d, const std::string& target, const Case& cs)
{
    const Args args = argsFor(cs, nullptr, nullptr, nullptr);
    std::vector<std::string> out;
    const int64_t stride = cs.stride[2];
    const int64_t taps = (cs.filter[2] + stride - 1) / stride;
    for(const int64_t fl : d.flat)
    {
        for(const int64_t tile : d.tile)
        {
            const auto j = knobJson(stride, taps, fl, tile);
            const auto kn = knobsOf(kern, j);
            if(kn
               && jitkcKernelCheckArgs(kern, kn.get(), target.c_str(), args.get(), nullptr)
                      == JITKC_STATUS_SUCCESS)
            {
                out.push_back(j);
            }
        }
    }
    return out;
}

jitkcArtifact_t* compileOne(jitkcContext_t* ctx,
                            const jitkcKernel_t* kern,
                            const std::string& target,
                            const std::string& json)
{
    const auto kn = knobsOf(kern, json);
    jitkcArtifact_t* art = nullptr;
    jitkcDiag_t* d = nullptr;
    const jitkcCompileOptions_t opts{
        .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = nullptr, .flags = 0};
    if(!kn
       || jitkcCompile(ctx, kern, kn.get(), target.c_str(), &opts, &art, &d)
              != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr,
                     "compile %s: %s\n",
                     json.c_str(),
                     d != nullptr ? jitkcDiagMessage(d) : "bad knobs");
        jitkcDiagDestroy(d);
        art = nullptr;
    }
    return art;
}

/// The emulator's config features: each knob value, the tile by its fields (bmq, bn, a, b, c, d).
std::vector<std::string> featuresOf(const std::string& json)
{
    const auto j = nlohmann::json::parse(json);
    std::vector<std::string> out;
    for(const char* k : {"stride", "taps", "flat"})
    {
        out.push_back(std::string(k) + "=" + j[k].dump());
    }
    const int64_t tile = j["tile"].get<int64_t>();
    const std::array<std::pair<const char*, int64_t>, 6> fields = {{{"bmq", tile / 10000000},
                                                                    {"bn", tile / 10000 % 1000},
                                                                    {"a", tile / 1000 % 10},
                                                                    {"b", tile / 100 % 10},
                                                                    {"c", tile / 10 % 10},
                                                                    {"d", tile % 10}}};
    for(const auto& [k, v] : fields)
    {
        out.push_back(std::string(k) + "=" + std::to_string(v));
    }
    return out;
}

/// The emulator's thinning of one case's admitted vectors (in case order, @p seen carried across): the first
/// vector, and each later one that brings a feature not run yet. So every case runs and every feature runs at
/// least once.
std::vector<std::string> emuThin(const std::vector<std::string>& vectors,
                                 std::set<std::string>& seen)
{
    std::vector<std::string> keep;
    for(const auto& j : vectors)
    {
        const auto fs = featuresOf(j);
        const bool fresh = std::any_of(
            fs.begin(), fs.end(), [&](const std::string& f) { return !seen.contains(f); });
        if(fresh || keep.empty())
        {
            seen.insert(fs.begin(), fs.end());
            keep.push_back(j);
        }
    }
    return keep;
}

/// Compiles every vector in @p vectors, several at a time; the artifacts by vector (null on failure).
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
    pool.reserve(threads);
    for(unsigned t = 0; t < threads; ++t)
    {
        pool.emplace_back([&] {
            for(size_t i = next++; i < vectors.size(); i = next++)
            {
                jitkcArtifact_t* art = compileOne(ctx, kern, target, vectors[i]);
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

/// Launches @p art with @p a (facts and applicability checked first) and waits.
bool launch(const jitkcArtifact_t* art, const Args& a)
{
    jitkcDiag_t* d = nullptr;
    bool ok = jitkcArtifactCheckArgs(art, a.get(), &d) == JITKC_STATUS_SUCCESS;
    if(!ok)
    {
        std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
    }
    else if(jitkcLaunch(art, a.get(), nullptr, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
        ok = false;
    }
    jitkcDiagDestroy(d);
    HIP_OK(hipDeviceSynchronize());
    return ok;
}

/// Max error relative to max(1, |ref|); NaN is infinite, a non-finite reference needs the same class.
double maxError(const Buf& got, const std::vector<double>& ref)
{
    double err = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        const double v = got.get(i);
        if(!std::isfinite(ref[i]))
        {
            const bool same = std::isnan(ref[i]) ? std::isnan(v) : v == ref[i];
            err = same ? err : INFINITY;
            continue;
        }
        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
        err = std::isnan(e) ? INFINITY : std::max(err, e);
    }
    return err;
}

/// A short config name: stride, taps, tile, flat.
std::string configName(const std::string& json)
{
    const auto j = nlohmann::json::parse(json);
    std::array<char, 96> b{};
    std::snprintf(b.data(),
                  b.size(),
                  "s%dt%d t%lld f%d",
                  j["stride"].get<int>(),
                  j["taps"].get<int>(),
                  static_cast<long long>(j["tile"].get<int64_t>()),
                  j["flat"].get<int>());
    return b.data();
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    const std::string desc
        = root + "/igemm_nchw/kernels/conv_igemm_nchw_bwd/conv_igemm_nchw_bwd_tf32.jitkcd.json";
    const std::string splitDesc
        = root + "/common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json";
    jitkcContextOptions_t copts{};
    copts.structSize = sizeof copts;
    copts.workerPoolSize = std::max(2u, std::min(16u, std::thread::hardware_concurrency() / 2));
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(&copts, &ctx);
    jitkcKernel_t* kern = nullptr;
    jitkcKernel_t* splitKern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(ctx, splitDesc.c_str(), &splitKern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    const Domains dom = domainsOf(kern);
    const std::set<std::string> catalog = catalogOn(kern, dom, target);
    std::printf("catalog on %s: %zu knob vectors\n", target.c_str(), catalog.size());
    if(catalog.empty())
    {
        // No bf16 matrix atom on this target (the engine does not ship here).
        std::printf("no TF32 config on %s: skipped\n", target.c_str());
        jitkcKernelDestroy(splitKern);
        jitkcKernelDestroy(kern);
        jitkcContextDestroy(ctx);
        return 0;
    }

    struct Planned
    {
        const Case* cs;
        std::vector<std::string> vectors;
    };
    const std::vector<Case> all = cases();
    std::vector<Planned> plan;
    std::set<std::string> unique; // every admitted vector (the catalog coverage)
    std::set<std::string> chosen; // the vectors that run (the emulator: emuThin's)
    std::set<std::string> seen;
    size_t admittedRuns = 0;
    size_t runsPlanned = 0;
    for(const Case& cs : all)
    {
        Planned p{.cs = &cs, .vectors = admitted(kern, dom, target, cs)};
        unique.insert(p.vectors.begin(), p.vectors.end());
        admittedRuns += p.vectors.size();
        if(emuCases())
        {
            p.vectors = emuThin(p.vectors, seen);
        }
        runsPlanned += p.vectors.size();
        chosen.insert(p.vectors.begin(), p.vectors.end());
        plan.push_back(std::move(p));
    }
    const auto arts
        = compileAll(ctx, kern, target, std::vector<std::string>(chosen.begin(), chosen.end()));
    jitkcArtifact_t* split = compileOne(ctx, splitKern, target, "{}");
    std::printf("compiled %zu knob vectors and the split\n", arts.size());
    if(emuCases())
    {
        std::printf("emulator cases (JITKC_TEST_CASES=emu): conv_igemm_nchw_bwd_tf32: %zu of %zu "
                    "runs, %zu of "
                    "%zu vectors (every feature once, every case)\n",
                    runsPlanned,
                    admittedRuns,
                    chosen.size(),
                    unique.size());
    }

    int failures = split == nullptr ? 1 : 0;
    int runs = 0;
    for(const Planned& p : plan)
    {
        const Case& cs = *p.cs;
        if(p.vectors.empty())
        {
            // A class whose configs this target's catalog lacks (the wave32 register bound).
            std::printf("f32x3 %-36s no admitted vector on %s\n", cs.name, target.c_str());
            continue;
        }
        Buf dy("f32", static_cast<size_t>(cs.dyElems()));
        Buf w("f32", static_cast<size_t>(cs.wElems()));
        Buf dx("f32", static_cast<size_t>(cs.dxElems()));
        Buf ysplit("bf16", static_cast<size_t>(cs.dyElems() * 3));
        Buf wsplit("bf16", static_cast<size_t>(cs.wElems() * 3));
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for(Buf* b : {&dy, &w})
        {
            for(size_t i = 0; i < b->n; ++i)
            {
                b->set(i, u(rng));
            }
        }
        if(cs.specials)
        {
            // +inf on the first and -inf on the last width tap of (k 0, c 0) and (k 1, c 1): the edge outputs
            // multiply them by dy past the row; NaN at a central dy position of the last image.
            const int64_t fs = cs.filter[0] * cs.filter[1] * cs.filter[2];
            w.set(0, INFINITY);
            w.set(static_cast<size_t>(fs - 1), -INFINITY);
            w.set(static_cast<size_t>((cs.c + 1) * fs), INFINITY);
            w.set(static_cast<size_t>((cs.c + 1) * fs + fs - 1), -INFINITY);
            dy.set(static_cast<size_t>(cs.dyElems() - cs.dyElems() / cs.n / 2), NAN);
        }
        dy.up();
        w.up();
        const std::vector<double> ref = reference(cs, dy, w);
        const double tol = policy::tolerance(
            desc, "dot", "f32", cs.k * cs.filter[0] * cs.filter[1] * cs.filter[2]);
        if(split == nullptr
           || !launch(split, splitArgsFor(cs, dy.dev, ysplit.dev, w.dev, wsplit.dev)))
        {
            std::printf("f32x3 %-36s FAIL (split)\n", cs.name);
            ++failures;
            continue;
        }
        int caseFails = 0;
        double worst = 0;
        for(const auto& j : p.vectors)
        {
            ++runs;
            const jitkcArtifact_t* art = arts.at(j);
            const Args a = argsFor(cs, dx.dev, wsplit.dev, ysplit.dev);
            HIP_OK(
                hipMemset(dx.dev, 0x7f, dx.host.size())); // poison: every element must be written
            if(art == nullptr || !launch(art, a))
            {
                std::printf("f32x3 %-36s %-28s FAIL (compile / check / launch)\n",
                            cs.name,
                            configName(j).c_str());
                ++caseFails;
                continue;
            }
            dx.down();
            const std::vector<uint8_t> first = dx.host;
            launch(art, a);
            dx.down();
            const bool repeatable = first == dx.host;
            const double err = maxError(dx, ref);
            worst = std::max(worst, err);
            if(!policy::ErrorBudget(tol).ok(err) || !repeatable)
            {
                std::printf("f32x3 %-36s %-28s max err %.2e %sFAIL\n",
                            cs.name,
                            configName(j).c_str(),
                            err,
                            repeatable ? "" : "NOT REPEATABLE ");
                ++caseFails;
            }
        }
        std::printf("f32x3 %-36s %3zu configs, max err %.2e %s\n",
                    cs.name,
                    p.vectors.size(),
                    worst,
                    caseFails == 0 ? "PASS" : "FAIL");
        failures += caseFails;
    }
    // Every catalog vector of this target ran on at least one case.
    size_t missing = 0;
    for(const auto& j : catalog)
    {
        if(!unique.contains(j) && ++missing <= 10)
        {
            std::printf("catalog vector no case admits: %s\n", j.c_str());
        }
    }
    std::printf("catalog coverage: %zu of %zu vectors %s\n",
                catalog.size() - missing,
                catalog.size(),
                emuCases() ? "admitted by a case" : "ran");
    failures += missing != 0 ? 1 : 0;
    for(const auto& [j, art] : arts)
    {
        jitkcArtifactDestroy(art);
    }
    jitkcArtifactDestroy(split);
    jitkcKernelDestroy(splitKern);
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
