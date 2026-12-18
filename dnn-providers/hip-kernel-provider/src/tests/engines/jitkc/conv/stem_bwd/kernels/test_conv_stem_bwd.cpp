// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_stem_bwd with its filter transform conv_stem_bwd_transform: every knob vector the target admits, against an
// f64 CPU reference, through the C API JIT. Each config first runs the transform into a workspace, then the main
// kernel, as the engine's two-launch plan does; the transform's runtime values (reduction length kp and kpr, window
// offsets, space-to-depth shifts) come from the main descriptor's lets, never restated here. Per config: a filter
// and padding that give its window, dy in the config's layout with channels and widths its vector loads admit,
// dx in the same layout, then dx in the other layout with fewer channels, convolution mode and one-sided padding
// (and, for 3-D, depth padding). One config per (geometry, dtype, atom) also runs a case of many tiles. The written
// tensor is poisoned first and must be written everywhere; a second launch over a scrambled workspace must
// reproduce the bits. Each case also runs a non-finite twin (inf, -inf, NaN in dy and the filter) whose dx elements
// must have PyTorch's class (only existing dy times real taps). A last case per dtype puts the last dy and dx images past element 2^31 (64-bit batch
// offsets); it checks a sample of that image's elements and runs when the device has the memory.
// Emulated (JITKC_TEST_CASES=emu): the configs of emuConfigs with all their cases; no large case (packed tensors only).
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace jitkc_test;

namespace
{

using Dims3 = std::array<int64_t, 3>; // d, h, w
using Strides5 = std::array<int64_t, 5>; // n, c, d, h, w (w: k, c, t, r, s)

struct Geometry
{
    const char* name;
    int stride, window, taps, sd;
    int filter, pad; // a filter and padding with this window
};

/// The descriptor's geometries, each with one (filter, padding) that gives its window.
const std::vector<Geometry>& geometries()
{
    static const std::vector<Geometry> s_g{{"s2u4", 2, 4, 0, 0, 7, 3},
                                           {"s2u2", 2, 2, 0, 0, 3, 1},
                                           {"s2u3", 2, 3, 0, 0, 5, 2},
                                           {"s2u1", 2, 1, 0, 0, 2, 0},
                                           {"s1u3", 1, 3, 0, 0, 3, 1},
                                           {"s1u5", 1, 5, 0, 0, 5, 2},
                                           {"s1u7", 1, 7, 0, 0, 7, 3},
                                           {"s1u1", 1, 1, 0, 0, 1, 0},
                                           {"s4u1", 4, 1, 0, 0, 4, 0},
                                           {"s4u4", 4, 4, 0, 0, 11, 2},
                                           {"s2u4t1", 2, 4, 1, 0, 7, 3},
                                           {"s2u4t3", 2, 4, 3, 0, 7, 3},
                                           {"s1u3t3", 1, 3, 3, 0, 3, 1},
                                           {"sd2u2", 1, 2, 0, 2, 3, 1},
                                           {"sd2u3", 1, 3, 0, 2, 5, 2},
                                           {"sd2u4", 1, 4, 0, 2, 7, 3}};
    return s_g;
}

const Geometry& geometryOf(const std::string& name)
{
    for(const auto& g : geometries())
    {
        if(name == g.name)
        {
            return g;
        }
    }
    throw std::runtime_error("unknown geometry " + name);
}

enum class Layout
{
    NCHW,
    NHWC
};

struct Case
{
    std::string name;
    int64_t n, c, k;
    Dims3 in, filter, pre, post, stride;
    Layout dyLayout, dxLayout, wLayout;
    bool flip;

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + pre[a] + post[a] - (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
};

Strides5 packedStrides(int64_t n, int64_t c, const Dims3& sp, Layout layout, int64_t& span)
{
    Strides5 s{};
    if(layout == Layout::NCHW)
    {
        s = {c * sp[0] * sp[1] * sp[2], sp[0] * sp[1] * sp[2], sp[1] * sp[2], sp[2], 1};
    }
    else
    {
        s = {sp[0] * sp[1] * sp[2] * c, 1, sp[1] * sp[2] * c, sp[2] * c, c};
    }
    span = n * s[0];
    return s;
}

int64_t offset(const Strides5& s, int64_t a, int64_t b, int64_t d, int64_t h, int64_t w)
{
    return a * s[0] + b * s[1] + d * s[2] + h * s[3] + w * s[4];
}

/// dx [N,C,D,H,W] in f64 from the device-rounded dy and w: every (dy position, channel, tap) term scattered.
std::vector<double> reference(const Case& cs,
                              const Buf& dx,
                              const Strides5& xs,
                              const Buf& w,
                              const Strides5& ws,
                              const Buf& dy,
                              const Strides5& ys)
{
    (void)dx;
    (void)xs;
    const Dims3 o = cs.out();
    std::vector<double> r(static_cast<size_t>(cs.n * cs.c * cs.in[0] * cs.in[1] * cs.in[2]));
    for(int64_t n = 0; n < cs.n; ++n)
        for(int64_t k = 0; k < cs.k; ++k)
            for(int64_t oz = 0; oz < o[0]; ++oz)
                for(int64_t op = 0; op < o[1]; ++op)
                    for(int64_t oq = 0; oq < o[2]; ++oq)
                    {
                        const double yv = dy.get(static_cast<size_t>(offset(ys, n, k, oz, op, oq)));
                        for(int64_t c = 0; c < cs.c; ++c)
                            for(int64_t t = 0; t < cs.filter[0]; ++t)
                            {
                                const int64_t iz = oz * cs.stride[0] - cs.pre[0] + t;
                                for(int64_t rr = 0; rr < cs.filter[1]; ++rr)
                                {
                                    const int64_t ih = op * cs.stride[1] - cs.pre[1] + rr;
                                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                                    {
                                        const int64_t iw = oq * cs.stride[2] - cs.pre[2] + s;
                                        if(iz < 0 || iz >= cs.in[0] || ih < 0 || ih >= cs.in[1]
                                           || iw < 0 || iw >= cs.in[2])
                                        {
                                            continue;
                                        }
                                        const int64_t ft = cs.flip ? cs.filter[0] - 1 - t : t;
                                        const int64_t fr = cs.flip ? cs.filter[1] - 1 - rr : rr;
                                        const int64_t fs = cs.flip ? cs.filter[2] - 1 - s : s;
                                        r[static_cast<size_t>(
                                            (((n * cs.c + c) * cs.in[0] + iz) * cs.in[1] + ih)
                                                * cs.in[2]
                                            + iw)]
                                            += yv
                                               * w.get(static_cast<size_t>(
                                                   offset(ws, k, c, ft, fr, fs)));
                                    }
                                }
                            }
                    }
    return r;
}

using Ints = std::vector<std::pair<std::string, int64_t>>;

Ints problemArgs(const Case& cs, const Strides5& xs, const Strides5& ws, const Strides5& ys)
{
    const Dims3 o = cs.out();
    return {{"N", cs.n},
            {"C", cs.c},
            {"K", cs.k},
            {"G", 1},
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
            {"dil_d", 1},
            {"dil_h", 1},
            {"dil_w", 1},
            {"x_sn", xs[0]},
            {"x_sc", xs[1]},
            {"x_sd", xs[2]},
            {"x_sh", xs[3]},
            {"x_sw", xs[4]},
            {"w_sk", ws[0]},
            {"w_sc", ws[1]},
            {"w_sd", ws[2]},
            {"w_sh", ws[3]},
            {"w_sw", ws[4]},
            {"y_sn", ys[0]},
            {"y_sk", ys[1]},
            {"y_sz", ys[2]},
            {"y_sp", ys[3]},
            {"y_sq", ys[4]},
            {"flip", cs.flip ? 1 : 0}};
}

struct ArgsGuard
{
    jitkcArgs_t* a = nullptr;
    explicit ArgsGuard(const Ints& ints)
    {
        jitkcArgsCreate(&a);
        for(const auto& [name, v] : ints)
        {
            jitkcArgsSetInt(a, name.c_str(), v);
        }
    }
    ~ArgsGuard()
    {
        jitkcArgsDestroy(a);
    }
    ArgsGuard(const ArgsGuard&) = delete;
    ArgsGuard& operator=(const ArgsGuard&) = delete;
};

struct Config
{
    std::string dtype, atom, geom;
    int layout, vec, nb, kc, th, fm;

    std::string str() const
    {
        std::array<char, 160> b{};
        std::snprintf(b.data(),
                      b.size(),
                      "%s %s %s l%d v%d nb%d kc%d th%d fm%d",
                      dtype.c_str(),
                      atom.c_str(),
                      geom.c_str(),
                      layout,
                      vec,
                      nb,
                      kc,
                      th,
                      fm);
        return b.data();
    }
};

jitkcKnobs_t* knobsOf(jitkcKernel_t* kern, const Config& c)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    jitkcKnobsSetEnum(kn, "dtype", c.dtype.c_str(), nullptr);
    jitkcKnobsSetEnum(kn, "atom", c.atom.c_str(), nullptr);
    jitkcKnobsSetEnum(kn, "geom", c.geom.c_str(), nullptr);
    for(const auto& [name, v] : std::vector<std::pair<const char*, int>>{{"layout", c.layout},
                                                                         {"vec", c.vec},
                                                                         {"nb", c.nb},
                                                                         {"kc", c.kc},
                                                                         {"th", c.th},
                                                                         {"fm", c.fm}})
    {
        jitkcKnobsSetInt(kn, name, v, nullptr);
    }
    return kn;
}

std::vector<Config> admittedConfigs(jitkcKernel_t* kern, const std::string& target)
{
    std::vector<Config> out;
    for(const char* dt : {"f32", "f16", "bf16"})
        for(const char* atom : {"mfma", "mfma_x32", "wmma", "wmma125", "fma"})
            for(const auto& g : geometries())
                for(int layout : {0, 1})
                    for(int vec : {1, 4, 8})
                        for(int nb : {3, 4, 12, 16, 48, 64})
                            for(int kc : {8, 16, 32, 64})
                                for(int th : {2, 4, 8, 16, 32})
                                    for(int fm : {1, 2, 4})
                                    {
                                        const Config c{
                                            dt, atom, g.name, layout, vec, nb, kc, th, fm};
                                        jitkcKnobs_t* kn = knobsOf(kern, c);
                                        jitkcDiag_t* d = nullptr;
                                        if(jitkcCheck(kern, kn, target.c_str(), &d)
                                           == JITKC_STATUS_SUCCESS)
                                        {
                                            out.push_back(c);
                                        }
                                        jitkcDiagDestroy(d);
                                        jitkcKnobsDestroy(kn);
                                    }
    return out;
}

/// The geometry's form: stride and whether the window is one tap, 3-D, or space-to-depth.
std::string geometryForm(const std::string& name)
{
    const Geometry& g = geometryOf(name);
    if(g.taps != 0)
    {
        return "3d";
    }
    if(g.sd != 0)
    {
        return "sd";
    }
    return "s" + std::to_string(g.stride) + (g.window == 1 ? "u1" : "u");
}

/// Emulated (JITKC_TEST_CASES=emu): a subset of @p all. Per atom, one config per slot: on a matrix atom with
/// 16-bit types every geometry, else (f32's K4 atom, fma) every geometry form (geometryForm). Along each slot
/// group's configs the dtype (f16 / bf16), the dy layout and load (channels-first or -last, one element or 16
/// bytes) and the channel columns nb take turns, and the tile knobs (kc, th, fm: sizes only) vary. Then any
/// (dtype, layout, vec) of the atom not yet run adds its first config. Real hardware: every config.
std::vector<Config> emuConfigs(const std::vector<Config>& all)
{
    if(!emuCases())
    {
        return all;
    }
    std::vector<bool> take(all.size(), false);
    std::vector<std::string> atoms;
    for(const Config& c : all)
    {
        if(std::find(atoms.begin(), atoms.end(), c.atom) == atoms.end())
        {
            atoms.push_back(c.atom);
        }
    }
    const auto values = [&](const std::vector<size_t>& idx, auto field) {
        std::vector<decltype(field(all[0]))> v;
        for(size_t i : idx)
        {
            if(std::find(v.begin(), v.end(), field(all[i])) == v.end())
            {
                v.push_back(field(all[i]));
            }
        }
        return v;
    };
    // Narrows @p idx to the configs whose field is @p want, unless none is.
    const auto prefer = [&](std::vector<size_t>& idx, auto field, const auto& want) {
        std::vector<size_t> kept;
        for(size_t i : idx)
        {
            if(field(all[i]) == want)
            {
                kept.push_back(i);
            }
        }
        if(!kept.empty())
        {
            idx = kept;
        }
    };
    const auto width = [](const Config& c) { return std::string(c.dtype == "f32" ? "f32" : "16"); };
    const auto slotOf = [&](const Config& c) {
        const bool each = c.atom != "fma" && c.dtype != "f32";
        return width(c) + " " + (each ? c.geom : geometryForm(c.geom));
    };
    const auto dtype = [](const Config& c) { return c.dtype; };
    const auto load = [](const Config& c) { return std::make_pair(c.layout, c.vec); };
    const auto nb = [](const Config& c) { return c.nb; };
    for(const std::string& atom : atoms)
    {
        std::vector<size_t> ofAtom;
        for(size_t i = 0; i < all.size(); ++i)
        {
            if(all[i].atom == atom)
            {
                ofAtom.push_back(i);
            }
        }
        std::map<std::string, size_t> turn; // configs taken so far per width
        std::set<std::string> slots;
        for(size_t i : ofAtom)
        {
            const std::string slot = slotOf(all[i]);
            if(!slots.insert(slot).second)
            {
                continue;
            }
            std::vector<size_t> cand;
            for(size_t j : ofAtom)
            {
                if(slotOf(all[j]) == slot)
                {
                    cand.push_back(j);
                }
            }
            const auto dts = values(cand, dtype);
            const auto loads = values(cand, load);
            const auto nbs = values(cand, nb);
            const size_t t = turn[width(all[i])]++;
            prefer(cand, dtype, dts[t % dts.size()]);
            prefer(cand, load, loads[(t / dts.size()) % loads.size()]);
            prefer(cand, nb, nbs[t % nbs.size()]);
            take[cand[(t * 7) % cand.size()]] = true;
        }
        // Every (dtype, layout, vec) of the atom.
        std::set<std::tuple<std::string, int, int>> forms;
        for(size_t i : ofAtom)
        {
            if(take[i])
            {
                forms.insert({all[i].dtype, all[i].layout, all[i].vec});
            }
        }
        for(size_t i : ofAtom)
        {
            if(forms.insert({all[i].dtype, all[i].layout, all[i].vec}).second)
            {
                take[i] = true;
            }
        }
    }
    std::vector<Config> out;
    for(size_t i = 0; i < all.size(); ++i)
    {
        if(take[i])
        {
            out.push_back(all[i]);
        }
    }
    std::printf(
        "emulator cases (JITKC_TEST_CASES=emu): %zu of %zu configs\n", out.size(), all.size());
    return out;
}

/// JITKC_TEST_SHARD="k/n": this run takes every n-th config from the k-th (0-based), so a slow device can split
/// the catalog over several runs, each within the test's time limit. Unset: one run takes every config.
struct Shard
{
    int index = 0;
    int count = 1;
};

Shard testShard()
{
    Shard s;
    const char* text = std::getenv("JITKC_TEST_SHARD");
    if(text != nullptr && std::sscanf(text, "%d/%d", &s.index, &s.count) == 2 && s.count >= 1
       && s.index >= 0 && s.index < s.count)
    {
        return s;
    }
    return {};
}

template <typename T>
std::vector<T> shardOf(const std::vector<T>& all, const Shard& s)
{
    std::vector<T> out;
    for(size_t i = static_cast<size_t>(s.index); i < all.size(); i += static_cast<size_t>(s.count))
    {
        out.push_back(all[i]);
    }
    return out;
}

int64_t letValue(const std::string& json, const std::string& name)
{
    const std::string key = "\"" + name + "\":";
    const size_t at = json.find(key);
    if(at == std::string::npos)
    {
        throw std::runtime_error("let " + name + " missing in " + json);
    }
    const char* p = json.c_str() + at + key.size();
    if(std::strncmp(p, "true", 4) == 0)
    {
        return 1;
    }
    if(std::strncmp(p, "false", 5) == 0)
    {
        return 0;
    }
    return std::strtoll(p, nullptr, 10);
}

struct Artifact
{
    jitkcArtifact_t* art = nullptr;
    std::string error;
    Artifact(jitkcContext_t* ctx, jitkcKernel_t* kern, jitkcKnobs_t* kn, const std::string& target)
    {
        jitkcDiag_t* d = nullptr;
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = nullptr,
                                         .flags = 0};
        if(jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d) != JITKC_STATUS_SUCCESS)
        {
            error = jitkcDiagMessage(d);
            art = nullptr;
        }
        jitkcDiagDestroy(d);
    }
    ~Artifact()
    {
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
    }
    Artifact(const Artifact&) = delete;
    Artifact& operator=(const Artifact&) = delete;

    bool run(const Ints& ints, const std::vector<std::pair<const char*, void*>>& ptrs) const
    {
        ArgsGuard g(ints);
        for(const auto& [name, p] : ptrs)
        {
            jitkcArgsSetPtr(g.a, name, p);
        }
        jitkcDiag_t* d = nullptr;
        bool ok = jitkcArtifactCheckArgs(art, g.a, &d) == JITKC_STATUS_SUCCESS;
        if(!ok)
        {
            std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
        }
        else if(jitkcLaunch(art, g.a, nullptr, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
            ok = false;
        }
        jitkcDiagDestroy(d);
        HIP_OK(hipDeviceSynchronize());
        return ok;
    }
};

/// Compiles every config's knob vector, several at a time (jitkcCompile is thread-safe; each compile runs in a
/// pooled worker), so a catalog of thousands compiles within the test's time limit.
template <typename Make>
std::vector<std::unique_ptr<Artifact>> compileAll(size_t count, Make make)
{
    std::vector<std::unique_ptr<Artifact>> out(count);
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned threads = std::max(1U, std::min(16U, hw / 2));
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for(unsigned t = 0; t < threads; ++t)
    {
        pool.emplace_back([&]() {
            for(size_t i = next++; i < count; i = next++)
            {
                out[i] = make(i);
            }
        });
    }
    for(auto& th : pool)
    {
        th.join();
    }
    return out;
}

struct Env
{
    jitkcContext_t* ctx = nullptr;
    jitkcKernel_t* main = nullptr;
    jitkcKernel_t* transform = nullptr;
    std::string desc;
    std::string target;
    std::map<std::string, std::unique_ptr<Artifact>> transforms;
};

struct Plan
{
    Ints transformInts;
    Ints mainInts;
    int64_t wsBytes = 0;
};

/// The transform's runtime values from the main descriptor's lets; @p admitted false when the config's
/// applicability declines the problem.
bool planFor(const Env& env,
             const Config& c,
             const Case& cs,
             const Strides5& xs,
             const Strides5& ws,
             const Strides5& ys,
             Plan& plan,
             bool& admitted,
             std::string* why = nullptr)
{
    jitkcKnobs_t* kn = knobsOf(env.main, c);
    const Ints ints = problemArgs(cs, xs, ws, ys);
    ArgsGuard g(ints);
    jitkcDiag_t* d = nullptr;
    admitted
        = jitkcKernelCheckArgs(env.main, kn, env.target.c_str(), g.a, &d) == JITKC_STATUS_SUCCESS;
    if(!admitted && why != nullptr)
    {
        *why = jitkcDiagMessage(d);
    }
    jitkcDiagDestroy(d);
    d = nullptr;
    if(!admitted)
    {
        jitkcKnobsDestroy(kn);
        return true;
    }
    const char* json = nullptr;
    const bool resolved = jitkcKernelResolveJson(env.main, kn, env.target.c_str(), g.a, &json, &d)
                          == JITKC_STATUS_SUCCESS;
    const std::string text = resolved ? json : "";
    jitkcDiagDestroy(d);
    jitkcKnobsDestroy(kn);
    if(!resolved)
    {
        return false;
    }
    const int64_t u = letValue(text, "u");
    const int64_t kp = letValue(text, "kp");
    plan.transformInts = ints;
    for(const auto& [name, let] :
        std::vector<std::pair<const char*, const char*>>{{"sb_kp", "kp"},
                                                         {"sb_kpr", "kpr"},
                                                         {"sb_oh", "woh"},
                                                         {"sb_ow", "wow"},
                                                         {"sb_phh", "ph"},
                                                         {"sb_phw", "ph"},
                                                         {"sb_ft", "ft"},
                                                         {"sb_sd", "sd"},
                                                         {"sb_sdv", "sdv"},
                                                         {"sb_dh", "sdh"},
                                                         {"sb_dw", "sdw"},
                                                         {"sb_u", "u"}})
    {
        plan.transformInts.emplace_back(name, letValue(text, let));
    }
    plan.transformInts.emplace_back("sb_nb", c.nb);
    plan.transformInts.emplace_back("sb_kc", c.kc);
    plan.mainInts = ints;
    plan.wsBytes = c.nb * u * u * kp * (c.dtype == "f32" ? 4 : 2);
    return true;
}

/// A problem with the config's window whose dy widths and channels its vector loads admit; dy in @p dyLayout.
Case caseFor(const Config& c, int variant, bool many)
{
    const Geometry& g = geometryOf(c.geom);
    const bool fwdLayoutCL = c.layout == 1;
    const int ev = c.dtype == "f32" ? 4 : 8;
    const int ph = g.sd != 0 ? g.sd : g.stride;
    Case cs;
    cs.n = 2;
    cs.c = std::min<int64_t>(4, c.nb / (ph * ph));
    if(variant == 1)
    {
        cs.c = std::max<int64_t>(1, cs.c - 1);
    }
    const bool d3 = g.taps != 0;
    cs.filter = {d3 ? g.taps : 1, g.filter, g.filter};
    cs.stride = {1, g.stride, g.stride};
    cs.pre = {d3 ? g.taps / 2 : 0, g.pad, g.pad};
    cs.post = {d3 ? g.taps / 2 : 0, g.pad + (variant == 1 ? 1 : 0), g.pad};
    cs.dyLayout = fwdLayoutCL ? Layout::NHWC : Layout::NCHW;
    cs.dxLayout = variant == 1 ? (fwdLayoutCL ? Layout::NCHW : Layout::NHWC) : cs.dyLayout;
    cs.wLayout = variant == 1 ? Layout::NHWC : Layout::NCHW;
    cs.flip = variant == 1;
    // Channels-last vectors need K whole vectors, single elements K that is not.
    cs.k = c.layout == 1 ? (c.vec == 1 ? 45 : (many ? 64 : 24)) : (many ? 70 : 13);
    int64_t h = many ? 75 : 19;
    int64_t w = many ? 90 : 23;
    if(many && emuCases())
    {
        // Emulated: the many-tiles case sized from the config's own tiling, where that is smaller: two whole blocks
        // and a ragged third along rows (th super-rows), columns (fm x 16 super-columns) and output channels (kc
        // chunks; channels-last vectors stay whole). It took 92% of the test's emulated time at 75 x 90.
        h = std::min<int64_t>(h, (2 * c.th + 1) * ph + 1);
        w = std::min<int64_t>(w, (2 * c.fm * 16 + 1) * ph + 1);
        cs.k = std::min<int64_t>(cs.k, 2 * c.kc + (c.layout == 1 && c.vec > 1 ? ev : 1));
    }
    cs.in = {d3 ? 4 : 1, h, w};
    // Channels-first column vectors need dy rows of whole vectors; space-to-depth scalars rows that are not.
    for(int tries = 0; tries < 64 && c.layout == 0; ++tries)
    {
        const int64_t q = cs.out()[2];
        const bool whole = q % ev == 0;
        if((c.vec > 1 && whole) || (c.vec == 1 && (g.sd == 0 || !whole)))
        {
            break;
        }
        cs.in[2] = ++w;
    }
    cs.name
        = std::string(many ? "many tiles"
                           : (variant == 0 ? "own layout" : "other dx layout, flipped, fewer C"))
          + (d3 ? " 3-D" : "");
    return cs;
}

double maxError(const Case& cs, const Buf& got, const Strides5& st, const std::vector<double>& ref)
{
    double err = 0;
    size_t i = 0;
    for(int64_t a = 0; a < cs.n; ++a)
        for(int64_t b = 0; b < cs.c; ++b)
            for(int64_t d = 0; d < cs.in[0]; ++d)
                for(int64_t h = 0; h < cs.in[1]; ++h)
                    for(int64_t ww = 0; ww < cs.in[2]; ++ww)
                    {
                        const double v = got.get(static_cast<size_t>(offset(st, a, b, d, h, ww)));
                        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
                        ++i;
                        err = std::isnan(e) ? INFINITY : std::max(err, e);
                    }
    return err;
}

int runCase(const Env& env, const Artifact& mainArt, const Config& c, const Case& cs, bool& ran)
{
    ran = false;
    const std::string& dt = c.dtype;
    int64_t xSpan = 0;
    int64_t wSpan = 0;
    int64_t ySpan = 0;
    const Strides5 xs = packedStrides(cs.n, cs.c, cs.in, cs.dxLayout, xSpan);
    const Strides5 ws = packedStrides(cs.k, cs.c, cs.filter, cs.wLayout, wSpan);
    const Strides5 ys = packedStrides(cs.n, cs.k, cs.out(), cs.dyLayout, ySpan);
    Plan plan;
    bool admitted = false;
    std::string why;
    if(!planFor(env, c, cs, xs, ws, ys, plan, admitted, &why))
    {
        std::printf("%-46s %-36s FAIL (resolve)\n", c.str().c_str(), cs.name.c_str());
        return 1;
    }
    if(!admitted)
    {
        if(std::getenv("JITKC_STEM_VERBOSE") != nullptr)
        {
            std::printf(
                "%-46s %-36s not admitted: %s\n", c.str().c_str(), cs.name.c_str(), why.c_str());
        }
        return 0;
    }
    ran = true;
    Buf dx(dt, static_cast<size_t>(xSpan));
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf dy(dt, static_cast<size_t>(ySpan));
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&w, &dy})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
        b->up();
    }
    HIP_OK(hipMemset(dx.dev, 0x7f, dx.host.size()));
    void* wsp = nullptr;
    HIP_OK(jitkc_test::devAlloc(&wsp, static_cast<size_t>(plan.wsBytes) + 256));
    HIP_OK(hipMemset(wsp, 0x5a, static_cast<size_t>(plan.wsBytes) + 256));
    const Artifact& tr = *env.transforms.at(dt);
    const auto both = [&]() {
        return tr.run(plan.transformInts, {{"w", w.dev}, {"b", wsp}})
               && mainArt.run(plan.mainInts,
                              {{"dy", dy.dev}, {"b", wsp}, {"w", w.dev}, {"dx", dx.dev}});
    };
    if(!both())
    {
        (void)jitkc_test::devFree(wsp);
        std::printf("%-46s %-36s FAIL (check / launch)\n", c.str().c_str(), cs.name.c_str());
        return 1;
    }
    dx.down();
    const std::vector<uint8_t> first = dx.host;
    HIP_OK(hipMemset(wsp, 0xa5, static_cast<size_t>(plan.wsBytes) + 256));
    const bool again = both();
    (void)jitkc_test::devFree(wsp);
    if(!again)
    {
        return 1;
    }
    dx.down();
    const bool repeatable = first == dx.host;
    const std::vector<double> ref = reference(cs, dx, xs, w, ws, dy, ys);
    const double err = maxError(cs, dx, xs, ref);
    const long reduction = static_cast<long>(cs.k * cs.filter[0] * cs.filter[1] * cs.filter[2]);
    const policy::ErrorBudget budget(policy::tolerance(env.desc, "dot", dt, reduction));
    bool ok = budget.ok(err) && repeatable;
    // The non-finite twin: the same problem with inf, -inf and NaN in dy and the filter (dy's first and an
    // interior element, a tap two thirds in). Each dx element must have PyTorch's class (finite, NaN, +inf,
    // -inf: dx sums only the products of existing dy with real taps), finite ones within the budget.
    if(ok)
    {
        dy.set(0, INFINITY);
        dy.set(dy.n / 3, NAN);
        dy.set(dy.n / 2, -INFINITY);
        w.set((2 * w.n) / 3, -INFINITY);
        dy.up();
        w.up();
        HIP_OK(jitkc_test::devAlloc(&wsp, static_cast<size_t>(plan.wsBytes) + 256));
        HIP_OK(hipMemset(dx.dev, 0x7f, dx.host.size()));
        const bool twinRan = both();
        (void)jitkc_test::devFree(wsp);
        dx.down();
        const std::vector<double> nref = reference(cs, dx, xs, w, ws, dy, ys);
        int64_t wrong = 0;
        double ferr = 0;
        size_t i = 0;
        for(int64_t a = 0; a < cs.n; ++a)
            for(int64_t b = 0; b < cs.c; ++b)
                for(int64_t d = 0; d < cs.in[0]; ++d)
                    for(int64_t h = 0; h < cs.in[1]; ++h)
                        for(int64_t ww = 0; ww < cs.in[2]; ++ww)
                        {
                            const double v
                                = dx.get(static_cast<size_t>(offset(xs, a, b, d, h, ww)));
                            const double e = nref[i++];
                            if(std::isfinite(e))
                            {
                                ferr
                                    = std::isfinite(v)
                                          ? std::max(ferr,
                                                     std::fabs(v - e) / std::max(1.0, std::fabs(e)))
                                          : INFINITY;
                            }
                            else if(std::isnan(e) != std::isnan(v) || (!std::isnan(e) && v != e))
                            {
                                ++wrong;
                            }
                        }
        const bool nfOk = twinRan && wrong == 0 && budget.ok(ferr);
        if(!nfOk)
        {
            std::printf(
                "%-46s %-36s non-finite twin: %lld non-finite elements of another class, finite "
                "max err %.2e FAIL\n",
                c.str().c_str(),
                cs.name.c_str(),
                static_cast<long long>(wrong),
                ferr);
        }
        ok = nfOk;
    }
    if(!ok || std::getenv("JITKC_STEM_VERBOSE") != nullptr)
    {
        std::printf("%-46s %-36s max err %.2e %s%s\n",
                    c.str().c_str(),
                    cs.name.c_str(),
                    err,
                    repeatable ? "" : "NOT REPEATABLE ",
                    ok ? "PASS" : "FAIL");
    }
    return ok ? 0 : 1;
}

/// The last dy and dx images start past element 2^31: 7x7 stride 2, dy channels-first with column vectors.
/// Only the last image holds data (the others are zeros); a sample of its dx elements is checked against a
/// gathered f64 reference.
int runLargeOffsets(const Env& env, const std::vector<Config>& configs, const std::string& dt)
{
    Case cs;
    cs.name = "last image past element 2^31";
    cs.c = 3;
    cs.k = 16;
    cs.filter = {1, 7, 7};
    cs.stride = {1, 2, 2};
    cs.pre = {0, 3, 3};
    cs.post = {0, 3, 3};
    cs.in = {1, 8000, 8000};
    cs.dyLayout = Layout::NCHW;
    cs.dxLayout = Layout::NCHW;
    cs.wLayout = Layout::NCHW;
    cs.flip = false;
    if(emuCases())
    {
        // The kernel admits packed tensors only (batch stride = image size), so a dy image past element 2^31 means
        // more than 2^31 elements of real work: about 17 min on one emulator thread on a laptop, over 2 h on a
        // shared CPU node. Not run on the emulator; a hardware check.
        std::printf("%-4s %-36s skipped on the emulator: packed tensors only, so the 64-bit batch "
                    "path needs 2^31 "
                    "elements of work\n",
                    dt.c_str(),
                    cs.name.c_str());
        return 0;
    }
    const Dims3 o = cs.out();
    const int64_t dyImage = cs.k * o[1] * o[2];
    cs.n = (int64_t{1} << 31) / dyImage + 2; // the last image starts past element 2^31
    int64_t xSpan = 0;
    int64_t wSpan = 0;
    int64_t ySpan = 0;
    const Strides5 xs = packedStrides(cs.n, cs.c, cs.in, cs.dxLayout, xSpan);
    const Strides5 ws = packedStrides(cs.k, cs.c, cs.filter, cs.wLayout, wSpan);
    const Strides5 ys = packedStrides(cs.n, cs.k, o, cs.dyLayout, ySpan);
    const auto esz = static_cast<int64_t>(dt == "f32" ? 4 : 2);
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>((xSpan + ySpan) * esz) + (size_t{2} << 30);
    if(freeBytes < need)
    {
        std::printf("%-4s %-36s skipped (needs %zu MiB of device memory)\n",
                    dt.c_str(),
                    cs.name.c_str(),
                    need >> 20);
        return 0;
    }
    const Config* chosen = nullptr;
    Plan plan;
    for(const Config& c : configs)
    {
        bool admitted = false;
        if(c.dtype == dt && planFor(env, c, cs, xs, ws, ys, plan, admitted) && admitted)
        {
            chosen = &c;
            break;
        }
    }
    if(chosen == nullptr)
    {
        std::printf("%-4s %-36s FAIL (no config admits it)\n", dt.c_str(), cs.name.c_str());
        return 1;
    }
    jitkcKnobs_t* kn = knobsOf(env.main, *chosen);
    const Artifact art(env.ctx, env.main, kn, env.target);
    jitkcKnobsDestroy(kn);
    if(art.art == nullptr)
    {
        std::printf("%s compile FAIL: %s\n", chosen->str().c_str(), art.error.c_str());
        return 1;
    }
    // The last images on the host: dy random, w random.
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf dyLast(dt, static_cast<size_t>(dyImage));
    Buf dxLast(dt, static_cast<size_t>(xs[0]));
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(size_t i = 0; i < w.n; ++i)
    {
        w.set(i, u(rng));
    }
    w.up();
    for(size_t i = 0; i < dyLast.n; ++i)
    {
        dyLast.set(i, u(rng));
    }
    void* dyd = nullptr;
    void* dxd = nullptr;
    void* wsp = nullptr;
    HIP_OK(jitkc_test::devAlloc(&dyd, static_cast<size_t>(ySpan * esz)));
    HIP_OK(jitkc_test::devAlloc(&dxd, static_cast<size_t>(xSpan * esz)));
    HIP_OK(jitkc_test::devAlloc(&wsp, static_cast<size_t>(plan.wsBytes)));
    HIP_OK(hipMemset(dyd, 0, static_cast<size_t>(ySpan * esz)));
    HIP_OK(hipMemset(dxd, 0x7f, static_cast<size_t>(xSpan * esz)));
    const int64_t last = cs.n - 1;
    HIP_OK(hipMemcpy(static_cast<uint8_t*>(dyd) + last * ys[0] * esz,
                     dyLast.host.data(),
                     dyLast.host.size(),
                     hipMemcpyHostToDevice));
    const bool ran
        = env.transforms.at(dt)->run(plan.transformInts, {{"w", w.dev}, {"b", wsp}})
          && art.run(plan.mainInts, {{"dy", dyd}, {"b", wsp}, {"w", w.dev}, {"dx", dxd}});
    HIP_OK(hipMemcpy(dxLast.host.data(),
                     static_cast<uint8_t*>(dxd) + last * xs[0] * esz,
                     dxLast.host.size(),
                     hipMemcpyDeviceToHost));
    // Image 0 must hold zeros (its dy is zero) wherever it was written: one row checked.
    Buf dx0(dt, static_cast<size_t>(cs.in[2]));
    HIP_OK(hipMemcpy(dx0.host.data(), dxd, dx0.host.size(), hipMemcpyDeviceToHost));
    (void)jitkc_test::devFree(dyd);
    (void)jitkc_test::devFree(dxd);
    (void)jitkc_test::devFree(wsp);
    if(!ran)
    {
        std::printf("%-46s %-36s FAIL (check / launch)\n", chosen->str().c_str(), cs.name.c_str());
        return 1;
    }
    double err = 0;
    for(size_t i = 0; i < dx0.n; ++i)
    {
        err = std::max(err, std::fabs(static_cast<double>(dx0.get(i))));
    }
    std::mt19937 pick(17);
    const Dims3 in = cs.in;
    const Strides5 yl{0, ys[1], ys[2], ys[3], ys[4]};
    const Strides5 xl{0, xs[1], xs[2], xs[3], xs[4]};
    for(int sample = 0; sample < 20000; ++sample)
    {
        // The first rows and columns (padding edges) and random interior elements.
        const int64_t c = sample % cs.c;
        const int64_t h = sample < 4000 ? (sample / 3) % 8 : static_cast<int64_t>(pick() % in[1]);
        const int64_t x = sample < 4000 ? static_cast<int64_t>(pick() % in[2])
                                        : static_cast<int64_t>(pick() % in[2]);
        double ref = 0;
        for(int64_t k = 0; k < cs.k; ++k)
            for(int64_t r = 0; r < cs.filter[1]; ++r)
                for(int64_t s = 0; s < cs.filter[2]; ++s)
                {
                    const int64_t ph = h + cs.pre[1] - r;
                    const int64_t pw = x + cs.pre[2] - s;
                    if(ph < 0 || pw < 0 || ph % cs.stride[1] != 0 || pw % cs.stride[2] != 0)
                    {
                        continue;
                    }
                    const int64_t op = ph / cs.stride[1];
                    const int64_t oq = pw / cs.stride[2];
                    if(op >= o[1] || oq >= o[2])
                    {
                        continue;
                    }
                    ref += static_cast<double>(
                               dyLast.get(static_cast<size_t>(offset(yl, 0, k, 0, op, oq))))
                           * static_cast<double>(
                               w.get(static_cast<size_t>(offset(ws, k, c, 0, r, s))));
                }
        const double v = dxLast.get(static_cast<size_t>(offset(xl, 0, c, 0, h, x)));
        const double e = std::fabs(v - ref) / std::max(1.0, std::fabs(ref));
        err = std::isnan(e) ? INFINITY : std::max(err, e);
    }
    const long reduction = static_cast<long>(cs.k * cs.filter[1] * cs.filter[2]);
    const bool ok = policy::ErrorBudget(policy::tolerance(env.desc, "dot", dt, reduction)).ok(err);
    std::printf("%-46s %-36s max err %.2e %s\n",
                chosen->str().c_str(),
                cs.name.c_str(),
                err,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    Env env;
    env.target = argc > 2 ? argv[2] : "gfx1151";
    if(emuCases())
    {
        std::setvbuf(stdout, nullptr, _IOLBF, 0); // progress in the log of a long emulated run
    }
    jitkcContextCreate(nullptr, &env.ctx);
    env.desc = root + "/stem_bwd/kernels/conv_stem_bwd/conv_stem_bwd.jitkcd.json";
    const std::string tdesc
        = root + "/stem_bwd/kernels/conv_stem_bwd_transform/conv_stem_bwd_transform.jitkcd.json";
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(env.ctx, env.desc.c_str(), &env.main, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(env.ctx, tdesc.c_str(), &env.transform, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    int failures = 0;
    for(const char* dt : {"f32", "f16", "bf16"})
    {
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(env.transform, &kn);
        jitkcKnobsSetEnum(kn, "dtype", dt, nullptr);
        env.transforms[dt] = std::make_unique<Artifact>(env.ctx, env.transform, kn, env.target);
        jitkcKnobsDestroy(kn);
        if(env.transforms[dt]->art == nullptr)
        {
            std::printf("transform %s: compile FAIL %s\n", dt, env.transforms[dt]->error.c_str());
            ++failures;
        }
    }
    if(failures != 0)
    {
        return 1;
    }
    const std::vector<Config> allConfigs = admittedConfigs(env.main, env.target);
    const Shard shard = testShard();
    const std::vector<Config> configs = shardOf(emuConfigs(allConfigs), shard);
    std::printf("conv_stem_bwd: %zu configs on %s\n", configs.size(), env.target.c_str());
    int runs = 0;
    std::set<std::tuple<std::string, std::string, std::string>> manyDone;
    const auto arts = compileAll(configs.size(), [&](size_t i) {
        jitkcKnobs_t* kn = knobsOf(env.main, configs[i]);
        auto a = std::make_unique<Artifact>(env.ctx, env.main, kn, env.target);
        jitkcKnobsDestroy(kn);
        return a;
    });
    for(size_t ci = 0; ci < configs.size(); ++ci)
    {
        const Config& c = configs[ci];
        const Artifact& art = *arts[ci];
        if(art.art == nullptr)
        {
            std::printf("%-46s compile FAIL: %s\n", c.str().c_str(), art.error.c_str());
            ++failures;
            continue;
        }
        int ranCases = 0;
        std::vector<Case> cases{caseFor(c, 0, false), caseFor(c, 1, false)};
        if(manyDone.insert(std::make_tuple(c.dtype, c.atom, c.geom)).second)
        {
            cases.push_back(caseFor(c, 0, true));
        }
        for(const Case& cs : cases)
        {
            bool ran = false;
            failures += runCase(env, art, c, cs, ran);
            ranCases += ran ? 1 : 0;
            runs += ran ? 1 : 0;
        }
        if(ranCases == 0)
        {
            std::printf("%-46s FAIL: no case admitted\n", c.str().c_str());
            ++failures;
        }
    }
    for(const char* dt : {"f32", "f16", "bf16"})
    {
        if(shard.index != 0)
        {
            break;
        }
        if(emuCases() && std::string(dt) != "f16")
        {
            continue; // emulated: one large case, f16
        }
        failures += runLargeOffsets(env, allConfigs, dt);
        ++runs;
    }
    jitkcKernelDestroy(env.main);
    jitkcKernelDestroy(env.transform);
    jitkcContextDestroy(env.ctx);
    std::printf("%d runs over %zu configs, %d failures: %s\n",
                runs,
                configs.size(),
                failures,
                failures != 0 ? "FAILED" : "ALL PASS");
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
