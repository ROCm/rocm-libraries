// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_smallc_{fwd,bwd} with their weight pre-pass conv_smallc_format: every knob vector the target admits, against
// an f64 CPU reference, through the C API JIT. Each config first runs the format kernel into a workspace, then the
// main kernel, as the engine's two-launch plan does (the format's row length kpl and row count kpad come from the
// main descriptor's lets kp and bn, never restated here). Per config: an NCHW case, a channels-last case with fewer
// channels than the bound, convolution mode and one-sided padding, and a sliced view (padded channel and batch
// strides); one config per (geometry, dtype, atom, epilogue) also runs a case of many tiles in every grid dimension.
// Backward data adds padding past the filter (negative forward padding). The written tensor is poisoned first and
// must be written everywhere; a second launch must reproduce the bits. Each case also runs a non-finite twin (inf,
// -inf, NaN in the read tensor and the filter) whose elements must have PyTorch's class. A last case per direction and dtype puts
// batch 1 of x and y past element 2^31 (64-bit batch offsets); it runs when the device has the memory.
// Emulated (JITKC_TEST_CASES=emu): the configs of emuConfigs with all their cases (many tiles: three blocks a tiled
// extent), one large case per direction.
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

enum class Layout
{
    NCHW,
    NHWC,
    VIEW // channels-last with padded channel rows and batch stride (a slice of a larger tensor)
};

enum class Direction
{
    FWD,
    BWD
};

const char* directionName(Direction d)
{
    return d == Direction::FWD ? "fwd" : "bwd";
}

struct Case
{
    std::string name;
    int64_t n, c, k;
    Dims3 in, filter, pre, post, stride;
    Layout layout;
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

/// Strides of a [n, c, d, h, w] tensor in @p layout, and the elements its storage spans.
Strides5 stridesFor(int64_t n, int64_t c, const Dims3& sp, Layout layout, int64_t& span)
{
    Strides5 s{};
    if(layout == Layout::NCHW)
    {
        s = {c * sp[0] * sp[1] * sp[2], sp[0] * sp[1] * sp[2], sp[1] * sp[2], sp[2], 1};
        span = n * s[0];
        return s;
    }
    const int64_t row = layout == Layout::VIEW ? c + 3 : c;
    s = {0, 1, sp[1] * sp[2] * row, sp[2] * row, row};
    s[0] = sp[0] * s[2] + (layout == Layout::VIEW ? 5 : 0);
    span = n * s[0];
    return s;
}

int64_t offset(const Strides5& s, int64_t a, int64_t b, int64_t d, int64_t h, int64_t w)
{
    return a * s[0] + b * s[1] + d * s[2] + h * s[3] + w * s[4];
}

/// The written tensor in f64, logical order ([N,K,Z,P,Q] y or [N,C,D,H,W] dx), from the device-rounded inputs:
/// every (output position, input channel, tap) term scattered into the element it belongs to.
std::vector<double> reference(Direction dir,
                              const Case& cs,
                              const Buf& x,
                              const Strides5& xs,
                              const Buf& w,
                              const Strides5& ws,
                              const Buf& y,
                              const Strides5& ys)
{
    const Dims3 out = cs.out();
    const Dims3 written = dir == Direction::FWD ? out : cs.in;
    const int64_t lead1 = dir == Direction::FWD ? cs.k : cs.c;
    std::vector<double> result(
        static_cast<size_t>(cs.n * lead1 * written[0] * written[1] * written[2]));
    const auto at = [&](int64_t a, int64_t b, int64_t d, int64_t h, int64_t ww) -> double& {
        return result[static_cast<size_t>(
            (((a * lead1 + b) * written[0] + d) * written[1] + h) * written[2] + ww)];
    };
    const auto get = [](const Buf& t,
                        const Strides5& st,
                        int64_t a,
                        int64_t b,
                        int64_t d,
                        int64_t h,
                        int64_t ww) {
        return static_cast<double>(t.get(static_cast<size_t>(offset(st, a, b, d, h, ww))));
    };
    for(int64_t n = 0; n < cs.n; ++n)
    {
        for(int64_t k = 0; k < cs.k; ++k)
        {
            for(int64_t oz = 0; oz < out[0]; ++oz)
            {
                for(int64_t op = 0; op < out[1]; ++op)
                {
                    for(int64_t oq = 0; oq < out[2]; ++oq)
                    {
                        const double yv
                            = dir == Direction::BWD ? get(y, ys, n, k, oz, op, oq) : 0.0;
                        double sum = 0.0;
                        for(int64_t c = 0; c < cs.c; ++c)
                        {
                            for(int64_t t = 0; t < cs.filter[0]; ++t)
                            {
                                const int64_t iz = oz * cs.stride[0] - cs.pre[0] + t;
                                for(int64_t r = 0; r < cs.filter[1]; ++r)
                                {
                                    const int64_t ih = op * cs.stride[1] - cs.pre[1] + r;
                                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                                    {
                                        const int64_t iw = oq * cs.stride[2] - cs.pre[2] + s;
                                        const int64_t ft = cs.flip ? cs.filter[0] - 1 - t : t;
                                        const int64_t fr = cs.flip ? cs.filter[1] - 1 - r : r;
                                        const int64_t fs = cs.flip ? cs.filter[2] - 1 - s : s;
                                        const double wv = get(w, ws, k, c, ft, fr, fs);
                                        if(iz < 0 || iz >= cs.in[0] || ih < 0 || ih >= cs.in[1]
                                           || iw < 0 || iw >= cs.in[2])
                                        {
                                            // PyTorch: forward multiplies the zero padding (0 x inf
                                            // = NaN); backward data has no product there.
                                            if(dir == Direction::FWD)
                                            {
                                                sum += 0.0 * wv;
                                            }
                                            continue;
                                        }
                                        if(dir == Direction::FWD)
                                        {
                                            sum += get(x, xs, n, c, iz, ih, iw) * wv;
                                        }
                                        else
                                        {
                                            at(n, c, iz, ih, iw) += yv * wv;
                                        }
                                    }
                                }
                            }
                        }
                        if(dir == Direction::FWD)
                        {
                            at(n, k, oz, op, oq) = sum;
                        }
                    }
                }
            }
        }
    }
    return result;
}

using Ints = std::vector<std::pair<std::string, int64_t>>;

/// The problem's runtime values under the jitkc convolution names (bindConvArgs).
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

/// A knob vector of the main descriptor.
struct Config
{
    std::string dtype, atom;
    int kd, r, sd, sh, cmax, fm, fn, wm, wq, wn, ep;

    std::string str() const
    {
        std::array<char, 200> b{};
        std::snprintf(b.data(),
                      b.size(),
                      "%s %s c%d %dx%dx%d s%d,%d m%d n%d w%dx%dx%d e%d",
                      dtype.c_str(),
                      atom.c_str(),
                      cmax,
                      kd,
                      r,
                      r,
                      sd,
                      sh,
                      fm,
                      fn,
                      wm,
                      wq,
                      wn,
                      ep);
        return b.data();
    }
};

jitkcKnobs_t* knobsOf(jitkcKernel_t* kern, const Config& c, Direction dir)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    jitkcKnobsSetEnum(kn, "dtype", c.dtype.c_str(), nullptr);
    jitkcKnobsSetEnum(kn, "atom", c.atom.c_str(), nullptr);
    std::vector<std::pair<const char*, int>> ints{{"kd", c.kd},
                                                  {"r", c.r},
                                                  {"cmax", c.cmax},
                                                  {"fm", c.fm},
                                                  {"fn", c.fn},
                                                  {"wm", c.wm},
                                                  {"wq", c.wq},
                                                  {"wn", c.wn},
                                                  {"ep", c.ep}};
    if(dir == Direction::FWD)
    {
        ints.emplace_back("sd", c.sd);
        ints.emplace_back("sh", c.sh);
    }
    for(const auto& [name, v] : ints)
    {
        jitkcKnobsSetInt(kn, name, v, nullptr);
    }
    return kn;
}

/// Every knob vector the descriptor admits on @p target (domains as the descriptor's).
std::vector<Config> admittedConfigs(jitkcKernel_t* kern, Direction dir, const std::string& target)
{
    std::vector<Config> out;
    const bool fwd = dir == Direction::FWD;
    const std::vector<int> kds{1, 3};
    const std::vector<int> rs = fwd ? std::vector<int>{3, 4, 7} : std::vector<int>{1, 3};
    const std::vector<int> sds = fwd ? std::vector<int>{1, 2} : std::vector<int>{1};
    const std::vector<int> shs = fwd ? std::vector<int>{1, 2, 4} : std::vector<int>{1};
    const std::vector<int> cmaxs = fwd ? std::vector<int>{1, 3, 4} : std::vector<int>{3, 4, 8};
    for(const char* dt : {"f32", "f16", "bf16"})
    {
        for(const char* atom : {"mfma", "mfma_x32", "wmma", "wmma125", "fma"})
        {
            for(int kd : kds)
                for(int r : rs)
                    for(int sd : sds)
                        for(int sh : shs)
                            for(int cmax : cmaxs)
                                for(int fm : {2, 4, 8})
                                    for(int fn : {2, 4, 8, 16})
                                        for(int wm : {2, 4, 8})
                                            for(int wq : {1, 2})
                                                for(int wn : {1, 2, 4})
                                                    for(int ep : {0, 1})
                                                    {
                                                        const Config c{dt,
                                                                       atom,
                                                                       kd,
                                                                       r,
                                                                       sd,
                                                                       sh,
                                                                       cmax,
                                                                       fm,
                                                                       fn,
                                                                       wm,
                                                                       wq,
                                                                       wn,
                                                                       ep};
                                                        jitkcKnobs_t* kn = knobsOf(kern, c, dir);
                                                        jitkcDiag_t* d = nullptr;
                                                        if(jitkcCheck(kern, kn, target.c_str(), &d)
                                                           == JITKC_STATUS_SUCCESS)
                                                        {
                                                            out.push_back(c);
                                                        }
                                                        jitkcDiagDestroy(d);
                                                        jitkcKnobsDestroy(kn);
                                                    }
        }
    }
    return out;
}

/// Emulated (JITKC_TEST_CASES=emu): a subset of @p all. Per atom, one config per (geometry, element width): the
/// geometry is kd, r, sd, sh; the width f32 or 16-bit (the atom's K step and lane packing differ). Along each
/// width's configs the dtype (f16 / bf16), the epilogue form and the channel bound take turns, and the tile knobs
/// (fm, fn, wm, wq, wn: sizes only) vary. Then any (dtype, epilogue) pair or channel bound of the atom not yet run
/// adds its first config. Real hardware: every config.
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
    const auto geometry = [](const Config& c) { return std::make_tuple(c.kd, c.r, c.sd, c.sh); };
    const auto dtype = [](const Config& c) { return c.dtype; };
    const auto ep = [](const Config& c) { return c.ep; };
    const auto cmax = [](const Config& c) { return c.cmax; };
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
        const auto eps = values(ofAtom, ep);
        std::map<std::string, size_t> turn; // configs taken so far per width
        std::set<std::pair<std::tuple<int, int, int, int>, std::string>> slots;
        for(size_t i : ofAtom)
        {
            const auto slot = std::make_pair(geometry(all[i]), width(all[i]));
            if(!slots.insert(slot).second)
            {
                continue;
            }
            std::vector<size_t> cand;
            for(size_t j : ofAtom)
            {
                if(geometry(all[j]) == slot.first && width(all[j]) == slot.second)
                {
                    cand.push_back(j);
                }
            }
            const auto dts = values(cand, dtype);
            const auto cmaxs = values(cand, cmax);
            const size_t t = turn[slot.second]++;
            prefer(cand, dtype, dts[t % dts.size()]);
            prefer(cand, ep, eps[(t / dts.size()) % eps.size()]);
            prefer(cand, cmax, cmaxs[t % cmaxs.size()]);
            take[cand[(t * 7) % cand.size()]] = true;
        }
        // Every (dtype, epilogue) pair and channel bound of the atom.
        std::set<std::pair<std::string, int>> pairs;
        std::set<int> bounds;
        for(size_t i : ofAtom)
        {
            if(take[i])
            {
                pairs.insert({all[i].dtype, all[i].ep});
                bounds.insert(all[i].cmax);
            }
        }
        for(size_t i : ofAtom)
        {
            const bool newPair = pairs.insert({all[i].dtype, all[i].ep}).second;
            const bool newBound = bounds.insert(all[i].cmax).second;
            if(newPair || newBound)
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

/// An integer let of the resolved JSON (`"name": value`).
int64_t letValue(const std::string& json, const std::string& name)
{
    const std::string key = "\"" + name + "\":";
    const size_t at = json.find(key);
    if(at == std::string::npos)
    {
        throw std::runtime_error("let " + name + " missing in " + json);
    }
    return std::strtoll(json.c_str() + at + key.size(), nullptr, 10);
}

int64_t pow2(int64_t v)
{
    int64_t p = 1;
    while(p < v)
    {
        p *= 2;
    }
    return p;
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

/// The format kernels, one per dtype.
struct Formats
{
    std::map<std::string, std::unique_ptr<Artifact>> byDtype;
};

struct Env
{
    jitkcContext_t* ctx = nullptr;
    jitkcKernel_t* main = nullptr;
    jitkcKernel_t* format = nullptr;
    std::string desc;
    std::string target;
    Direction dir = Direction::FWD;
    Formats formats;
};

/// The cases of a config: its geometry, its channel bound, layouts its epilogue serves.
std::vector<Case> casesFor(const Config& c, Direction dir, bool many)
{
    const Dims3 filter{c.kd, c.r, c.r};
    const Dims3 stride{c.sd, c.sh, c.sh};
    const int64_t ph = c.r / 2;
    const int64_t pd = c.kd / 2;
    const auto in2 = [&](int64_t h, int64_t w) { return Dims3{c.kd == 1 ? 1 : 5, h, w}; };
    // Many tiles: several blocks along every grid dimension (smaller in 3-D, where the CPU reference is costly).
    int64_t manyK = c.kd == 1 ? 133 : 70;
    Dims3 manyIn = c.kd == 1 ? Dims3{1, 81, 91} : Dims3{3, 41, 45};
    if(emuCases())
    {
        // Emulated: where smaller, three blocks along each tiled extent of the written tensor (rows th, columns tw,
        // channels bn: the descriptor's lets), the last one ragged; the same grid decode and tile edges with fewer
        // outputs. Forward tiles y (the input extent whose output has 2 t + 1 positions), backward data dx.
        const int64_t th = c.atom == "fma" ? c.wm : c.wm * c.fm;
        const int64_t tw = c.wq * 16;
        const int64_t bn = c.atom == "fma" ? c.wn * 16 : c.wn * c.fn * 16;
        const auto extent = [&](int64_t t) {
            return dir == Direction::FWD ? 2 * t * c.sh + c.r - 2 * ph : 2 * t + 1;
        };
        manyK = std::min(manyK, 2 * bn + 1);
        manyIn[1] = std::min(manyIn[1], extent(th));
        manyIn[2] = std::min(manyIn[2], extent(tw));
    }
    std::vector<Case> out;
    if(dir == Direction::FWD)
    {
        if(many)
        {
            out.push_back({"many tiles",
                           2,
                           c.cmax,
                           manyK,
                           manyIn,
                           filter,
                           {pd, ph, ph},
                           {pd, ph, ph},
                           stride,
                           Layout::NHWC,
                           false});
            out.push_back({"many tiles nchw",
                           2,
                           c.cmax,
                           manyK,
                           manyIn,
                           filter,
                           {pd, ph, ph},
                           {pd, ph, ph},
                           stride,
                           Layout::NCHW,
                           false});
            return out;
        }
        out.push_back({"nchw",
                       2,
                       c.cmax,
                       37,
                       in2(23, 29),
                       filter,
                       {pd, ph, ph},
                       {pd, ph, ph},
                       stride,
                       Layout::NCHW,
                       false});
        out.push_back({"nhwc fewer channels, flipped, one-sided pad",
                       2,
                       std::max(1, c.cmax - 1),
                       24,
                       in2(21, 26),
                       filter,
                       {pd, ph, ph},
                       {0, ph + 1, 0},
                       stride,
                       Layout::NHWC,
                       true});
        out.push_back({"view",
                       1,
                       c.cmax,
                       19,
                       in2(17, 19),
                       filter,
                       {pd, ph, ph},
                       {pd, ph, ph},
                       stride,
                       Layout::VIEW,
                       false});
        return out;
    }
    // Backward data: k = dy channels (<= cmax), c = dx channels.
    const int64_t pastFilter = c.r == 1 ? 0 : c.r;
    if(many)
    {
        out.push_back({"many tiles",
                       2,
                       manyK,
                       c.cmax,
                       manyIn,
                       filter,
                       {pd, ph, ph},
                       {pd, ph, ph},
                       stride,
                       Layout::NHWC,
                       false});
        out.push_back({"many tiles nchw",
                       2,
                       manyK,
                       c.cmax,
                       manyIn,
                       filter,
                       {pd, ph, ph},
                       {pd, ph, ph},
                       stride,
                       Layout::NCHW,
                       false});
        return out;
    }
    out.push_back({"nchw",
                   2,
                   37,
                   c.cmax,
                   in2(23, 29),
                   filter,
                   {pd, ph, ph},
                   {pd, ph, ph},
                   stride,
                   Layout::NCHW,
                   false});
    out.push_back({"nhwc fewer channels, flipped, padding past filter",
                   2,
                   24,
                   std::max(1, c.cmax - 1),
                   in2(21, 26),
                   filter,
                   {pd, pastFilter, ph},
                   {pd, pastFilter, 0},
                   stride,
                   Layout::NHWC,
                   true});
    out.push_back({"view",
                   1,
                   19,
                   c.cmax,
                   in2(17, 19),
                   filter,
                   {pd, ph, ph},
                   {pd, ph, ph},
                   stride,
                   Layout::VIEW,
                   false});
    return out;
}

double maxError(const Case& cs,
                Direction dir,
                const Buf& got,
                const Strides5& st,
                const std::vector<double>& ref)
{
    const Dims3 sp = dir == Direction::FWD ? cs.out() : cs.in;
    const int64_t a1 = dir == Direction::FWD ? cs.k : cs.c;
    double err = 0;
    size_t i = 0;
    for(int64_t a = 0; a < cs.n; ++a)
        for(int64_t b = 0; b < a1; ++b)
            for(int64_t d = 0; d < sp[0]; ++d)
                for(int64_t h = 0; h < sp[1]; ++h)
                    for(int64_t ww = 0; ww < sp[2]; ++ww)
                    {
                        const double v = got.get(static_cast<size_t>(offset(st, a, b, d, h, ww)));
                        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
                        ++i;
                        err = std::isnan(e) ? INFINITY : std::max(err, e);
                    }
    return err;
}

/// The two launches of one (config, problem): the format into @p ws, then the main kernel. False when the
/// config does not admit the problem (applicability), with @p admitted cleared.
struct Plan
{
    Ints formatInts;
    Ints mainInts;
    int64_t wsBytes = 0;
};

bool planFor(const Env& env,
             const Config& c,
             const Case& cs,
             const Strides5& xs,
             const Strides5& ws,
             const Strides5& ys,
             Plan& plan,
             bool& admitted)
{
    jitkcKnobs_t* kn = knobsOf(env.main, c, env.dir);
    const Ints ints = problemArgs(cs, xs, ws, ys);
    ArgsGuard g(ints);
    jitkcDiag_t* d = nullptr;
    admitted
        = jitkcKernelCheckArgs(env.main, kn, env.target.c_str(), g.a, &d) == JITKC_STATUS_SUCCESS;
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
    std::string text = resolved ? json : "";
    jitkcDiagDestroy(d);
    jitkcKnobsDestroy(kn);
    if(!resolved)
    {
        return false;
    }
    const int64_t kp = letValue(text, "kp");
    const int64_t bn = letValue(text, "bn");
    const int64_t outChannels = env.dir == Direction::FWD ? cs.k : cs.c;
    const int64_t redChannels = env.dir == Direction::FWD ? cs.c : cs.k;
    const int64_t kpad = (outChannels + bn - 1) / bn * bn;
    // Filter strides in the main kernel's roles: backward data swaps k and c.
    const int64_t fsn = env.dir == Direction::FWD ? ws[0] : ws[1];
    const int64_t fsc = env.dir == Direction::FWD ? ws[1] : ws[0];
    plan.formatInts = {{"fk", outChannels},
                       {"fc", redChannels},
                       {"T", cs.filter[0]},
                       {"R", cs.filter[1]},
                       {"S", cs.filter[2]},
                       {"f_sn", fsn},
                       {"f_sc", fsc},
                       {"f_st", ws[2]},
                       {"f_sr", ws[3]},
                       {"f_ss", ws[4]},
                       {"sp", pow2(cs.filter[2])},
                       {"kpl", kp},
                       {"kpad", kpad},
                       {"flipf", (cs.flip != (env.dir == Direction::BWD)) ? 1 : 0},
                       {"bn", c.atom == "fma" ? bn : 0}};
    plan.mainInts = ints;
    plan.wsBytes = kpad * kp * (c.dtype == "f32" ? 4 : 2);
    return true;
}

int runCase(const Env& env, const Artifact& mainArt, const Config& c, const Case& cs, bool& ran)
{
    ran = false;
    const std::string& dt = c.dtype;
    const Dims3 o = cs.out();
    int64_t xSpan = 0;
    int64_t wSpan = 0;
    int64_t ySpan = 0;
    const Strides5 xs = stridesFor(cs.n, cs.c, cs.in, cs.layout, xSpan);
    const Strides5 ws = stridesFor(
        cs.k, cs.c, cs.filter, cs.layout == Layout::NCHW ? Layout::NCHW : Layout::NHWC, wSpan);
    const Strides5 ys = stridesFor(cs.n, cs.k, o, cs.layout, ySpan);
    Plan plan;
    bool admitted = false;
    if(!planFor(env, c, cs, xs, ws, ys, plan, admitted))
    {
        std::printf("%s %-40s %-44s FAIL (resolve)\n",
                    directionName(env.dir),
                    c.str().c_str(),
                    cs.name.c_str());
        return 1;
    }
    if(!admitted)
    {
        return 0;
    }
    ran = true;
    Buf x(dt, static_cast<size_t>(xSpan));
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf y(dt, static_cast<size_t>(ySpan));
    Buf* written = env.dir == Direction::FWD ? &y : &x;
    std::mt19937 rng(7);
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
        b->up();
    }
    HIP_OK(hipMemset(written->dev, 0x7f, written->host.size()));
    void* wsp = nullptr;
    HIP_OK(hipMalloc(&wsp, static_cast<size_t>(plan.wsBytes) + 256));
    HIP_OK(hipMemset(
        wsp, 0x5a, static_cast<size_t>(plan.wsBytes) + 256)); // garbage: the format writes it all
    const Artifact& fmt = *env.formats.byDtype.at(dt);
    const auto mainPtrs
        = env.dir == Direction::FWD
              ? std::vector<std::pair<const char*, void*>>{{"x", x.dev}, {"wf", wsp}, {"y", y.dev}}
              : std::vector<std::pair<const char*, void*>>{
                    {"dy", y.dev}, {"wf", wsp}, {"dx", x.dev}};
    const auto both = [&]() {
        return fmt.run(plan.formatInts, {{"w", w.dev}, {"wf", wsp}})
               && mainArt.run(plan.mainInts, mainPtrs);
    };
    if(!both())
    {
        (void)hipFree(wsp);
        std::printf("%s %-40s %-44s FAIL (check / launch)\n",
                    directionName(env.dir),
                    c.str().c_str(),
                    cs.name.c_str());
        return 1;
    }
    written->down();
    const std::vector<uint8_t> first = written->host;
    HIP_OK(hipMemset(wsp, 0xa5, static_cast<size_t>(plan.wsBytes) + 256));
    const bool again = both();
    (void)hipFree(wsp);
    if(!again)
    {
        return 1;
    }
    written->down();
    const bool repeatable = first == written->host;
    const std::vector<double> ref = reference(env.dir, cs, x, xs, w, ws, y, ys);
    const Strides5& wst = env.dir == Direction::FWD ? ys : xs;
    const double err = maxError(cs, env.dir, *written, wst, ref);
    const long reduction = static_cast<long>((env.dir == Direction::FWD ? cs.c : cs.k)
                                             * cs.filter[0] * cs.filter[1] * cs.filter[2]);
    const policy::ErrorBudget budget(policy::tolerance(env.desc, "dot", dt, reduction));
    bool ok = budget.ok(err) && repeatable;
    // The non-finite twin: inf, -inf and NaN in the read tensor (its first and an interior element) and a
    // tap two thirds in. Each written element must have PyTorch's class (finite, NaN, +inf, -inf: forward
    // multiplies the zero padding, backward data only existing dy), finite ones within the budget.
    if(ok)
    {
        Buf& in = env.dir == Direction::FWD ? x : y;
        in.set(0, INFINITY);
        in.set(in.n / 3, NAN);
        in.set(in.n / 2, -INFINITY);
        w.set((2 * w.n) / 3, -INFINITY);
        in.up();
        w.up();
        HIP_OK(hipMalloc(&wsp, static_cast<size_t>(plan.wsBytes) + 256));
        HIP_OK(hipMemset(written->dev, 0x7f, written->host.size()));
        const bool twinRan = both();
        (void)hipFree(wsp);
        written->down();
        const std::vector<double> nref = reference(env.dir, cs, x, xs, w, ws, y, ys);
        const Dims3 sp = env.dir == Direction::FWD ? o : cs.in;
        const int64_t a1 = env.dir == Direction::FWD ? cs.k : cs.c;
        int64_t wrong = 0;
        double ferr = 0;
        size_t i = 0;
        for(int64_t a = 0; a < cs.n; ++a)
            for(int64_t b = 0; b < a1; ++b)
                for(int64_t d = 0; d < sp[0]; ++d)
                    for(int64_t h = 0; h < sp[1]; ++h)
                        for(int64_t ww = 0; ww < sp[2]; ++ww)
                        {
                            const double v
                                = written->get(static_cast<size_t>(offset(wst, a, b, d, h, ww)));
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
                "%s %-40s %-44s non-finite twin: %lld non-finite elements of another class, "
                "finite max err %.2e FAIL\n",
                directionName(env.dir),
                c.str().c_str(),
                cs.name.c_str(),
                static_cast<long long>(wrong),
                ferr);
        }
        ok = nfOk;
    }
    if(!ok || std::getenv("JITKC_SMALLC_VERBOSE") != nullptr)
    {
        std::printf("%s %-40s %-44s max err %.2e %s%s\n",
                    directionName(env.dir),
                    c.str().c_str(),
                    cs.name.c_str(),
                    err,
                    repeatable ? "" : "NOT REPEATABLE ",
                    ok ? "PASS" : "FAIL");
    }
    return ok ? 0 : 1;
}

/// Batch 1 of x and y starts past element 2^31 (the 64-bit batch strides). Only the touched elements are
/// uploaded; the rest of each buffer is never read.
int runLargeOffsets(const Env& env, const Artifact& mainArt, const Config& c)
{
    const std::string& dt = c.dtype;
    Case cs{"x, y offsets past 2^31",
            2,
            0,
            0,
            {c.kd == 1 ? 1 : 3, 9, 10},
            {c.kd, c.r, c.r},
            {c.kd / 2, c.r / 2, c.r / 2},
            {c.kd / 2, c.r / 2, c.r / 2},
            {c.sd, c.sh, c.sh},
            Layout::NCHW,
            false};
    cs.c = env.dir == Direction::FWD ? c.cmax : 5;
    cs.k = env.dir == Direction::FWD ? 5 : c.cmax;
    const Dims3 o = cs.out();
    int64_t xSpan = 0;
    int64_t wSpan = 0;
    int64_t ySpan = 0;
    Strides5 xs = stridesFor(cs.n, cs.c, cs.in, cs.layout, xSpan);
    const Strides5 ws = stridesFor(cs.k, cs.c, cs.filter, cs.layout, wSpan);
    Strides5 ys = stridesFor(cs.n, cs.k, o, cs.layout, ySpan);
    const int64_t xBatch = cs.c * xs[1];
    const int64_t yBatch = cs.k * ys[1];
    const int64_t past = (int64_t{1} << 31) + 256;
    xs[0] = past;
    ys[0] = past + 512;
    const int64_t xElems = xs[0] + xBatch;
    const int64_t yElems = ys[0] + yBatch;
    const auto esz = static_cast<int64_t>(dt == "f32" ? 4 : 2);
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>((xElems + yElems) * esz) + (size_t{1} << 30);
    if(freeBytes < need)
    {
        std::printf("%s %-40s %-44s skipped (needs %zu MiB of device memory)\n",
                    directionName(env.dir),
                    c.str().c_str(),
                    cs.name.c_str(),
                    need >> 20);
        return 0;
    }
    Plan plan;
    bool admitted = false;
    if(!planFor(env, c, cs, xs, ws, ys, plan, admitted) || !admitted)
    {
        std::printf("%s %-40s %-44s FAIL (not admitted)\n",
                    directionName(env.dir),
                    c.str().c_str(),
                    cs.name.c_str());
        return 1;
    }
    Buf xh(dt, static_cast<size_t>(2 * xBatch));
    Buf w(dt, static_cast<size_t>(wSpan));
    Buf yh(dt, static_cast<size_t>(2 * yBatch));
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&xh, &w, &yh})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    w.up();
    void* xd = nullptr;
    void* yd = nullptr;
    void* wsp = nullptr;
    HIP_OK(hipMalloc(&xd, static_cast<size_t>(xElems * esz)));
    HIP_OK(hipMalloc(&yd, static_cast<size_t>(yElems * esz)));
    HIP_OK(hipMalloc(&wsp, static_cast<size_t>(plan.wsBytes)));
    auto* xb = static_cast<uint8_t*>(xd);
    auto* yb = static_cast<uint8_t*>(yd);
    const auto batches = [&](uint8_t* dev, Buf& host, int64_t batch, int64_t stride, bool up) {
        for(int64_t b = 0; b < 2; ++b)
        {
            uint8_t* d = dev + b * stride * esz;
            uint8_t* h = host.host.data() + b * batch * esz;
            const auto bytes = static_cast<size_t>(batch * esz);
            if(up)
            {
                HIP_OK(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice));
            }
            else
            {
                HIP_OK(hipMemcpy(h, d, bytes, hipMemcpyDeviceToHost));
            }
        }
    };
    const bool fwd = env.dir == Direction::FWD;
    if(fwd)
    {
        batches(xb, xh, xBatch, xs[0], true);
        HIP_OK(hipMemset(yb, 0x7f, static_cast<size_t>(yBatch * esz)));
        HIP_OK(hipMemset(yb + ys[0] * esz, 0x7f, static_cast<size_t>(yBatch * esz)));
    }
    else
    {
        batches(yb, yh, yBatch, ys[0], true);
        HIP_OK(hipMemset(xb, 0x7f, static_cast<size_t>(xBatch * esz)));
        HIP_OK(hipMemset(xb + xs[0] * esz, 0x7f, static_cast<size_t>(xBatch * esz)));
    }
    const Artifact& fmt = *env.formats.byDtype.at(dt);
    const auto mainPtrs
        = fwd ? std::vector<std::pair<const char*, void*>>{{"x", xd}, {"wf", wsp}, {"y", yd}}
              : std::vector<std::pair<const char*, void*>>{{"dy", yd}, {"wf", wsp}, {"dx", xd}};
    const bool ran = fmt.run(plan.formatInts, {{"w", w.dev}, {"wf", wsp}})
                     && mainArt.run(plan.mainInts, mainPtrs);
    if(fwd)
    {
        batches(yb, yh, yBatch, ys[0], false);
    }
    else
    {
        batches(xb, xh, xBatch, xs[0], false);
    }
    (void)hipFree(xd);
    (void)hipFree(yd);
    (void)hipFree(wsp);
    if(!ran)
    {
        std::printf("%s %-40s %-44s FAIL (check / launch)\n",
                    directionName(env.dir),
                    c.str().c_str(),
                    cs.name.c_str());
        return 1;
    }
    Strides5 xsHost = xs;
    xsHost[0] = xBatch;
    Strides5 ysHost = ys;
    ysHost[0] = yBatch;
    std::mt19937 rng2(9);
    Buf xr(dt, xh.n);
    Buf wr(dt, w.n);
    Buf yr(dt, yh.n);
    for(Buf* b : {&xr, &wr, &yr})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng2));
        }
    }
    const std::vector<double> ref = reference(env.dir, cs, xr, xsHost, wr, ws, yr, ysHost);
    const double err = maxError(cs, env.dir, fwd ? yh : xh, fwd ? ysHost : xsHost, ref);
    const long reduction
        = static_cast<long>((fwd ? cs.c : cs.k) * cs.filter[0] * cs.filter[1] * cs.filter[2]);
    const bool ok = policy::ErrorBudget(policy::tolerance(env.desc, "dot", dt, reduction)).ok(err);
    std::printf("%s %-40s %-44s max err %.2e %s\n",
                directionName(env.dir),
                c.str().c_str(),
                cs.name.c_str(),
                err,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int runDirection(jitkcContext_t* ctx,
                 const std::string& root,
                 const std::string& target,
                 Direction dir,
                 int& runs)
{
    Env env;
    env.ctx = ctx;
    env.target = target;
    env.dir = dir;
    const std::string name = std::string("conv_smallc_") + directionName(dir);
    env.desc = root + "/smallc/kernels/" + name + "/" + name + ".jitkcd.json";
    const std::string fdesc
        = root + "/smallc/kernels/conv_smallc_format/conv_smallc_format.jitkcd.json";
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, env.desc.c_str(), &env.main, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(ctx, fdesc.c_str(), &env.format, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    int failures = 0;
    for(const char* dt : {"f32", "f16", "bf16"})
    {
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(env.format, &kn);
        jitkcKnobsSetEnum(kn, "dtype", dt, nullptr);
        env.formats.byDtype[dt] = std::make_unique<Artifact>(ctx, env.format, kn, target);
        jitkcKnobsDestroy(kn);
        if(env.formats.byDtype[dt]->art == nullptr)
        {
            std::printf("format %s: compile FAIL %s\n", dt, env.formats.byDtype[dt]->error.c_str());
            ++failures;
        }
    }
    if(failures != 0)
    {
        return failures;
    }
    const Shard shard = testShard();
    const std::vector<Config> configs
        = shardOf(emuConfigs(admittedConfigs(env.main, dir, target)), shard);
    std::printf("%s: %zu configs on %s (shard %d/%d)\n",
                name.c_str(),
                configs.size(),
                target.c_str(),
                shard.index,
                shard.count);
    std::set<std::tuple<std::string, std::string, int, int, int, int, int>> manyDone;
    std::set<std::string> largeDone;
    int configsRun = 0;
    const auto arts = compileAll(configs.size(), [&](size_t i) {
        jitkcKnobs_t* kn = knobsOf(env.main, configs[i], dir);
        auto a = std::make_unique<Artifact>(ctx, env.main, kn, target);
        jitkcKnobsDestroy(kn);
        return a;
    });
    for(size_t ci = 0; ci < configs.size(); ++ci)
    {
        const Config& c = configs[ci];
        const Artifact& art = *arts[ci];
        if(art.art == nullptr)
        {
            std::printf("%s %-40s compile FAIL: %s\n",
                        directionName(dir),
                        c.str().c_str(),
                        art.error.c_str());
            ++failures;
            continue;
        }
        int ranCases = 0;
        for(const Case& cs : casesFor(c, dir, false))
        {
            bool ran = false;
            failures += runCase(env, art, c, cs, ran);
            ranCases += ran ? 1 : 0;
            runs += ran ? 1 : 0;
        }
        const auto key = std::make_tuple(c.dtype, c.atom, c.kd, c.r, c.sh, c.cmax, c.ep);
        if(manyDone.insert(key).second)
        {
            for(const Case& cs : casesFor(c, dir, true))
            {
                bool ran = false;
                failures += runCase(env, art, c, cs, ran);
                ranCases += ran ? 1 : 0;
                runs += ran ? 1 : 0;
            }
        }
        // Emulated: f16 only, one large case per direction.
        if(shard.index == 0 && c.ep == 0 && (!emuCases() || c.dtype == "f16")
           && largeDone.insert(c.dtype).second)
        {
            failures += runLargeOffsets(env, art, c);
            ++runs;
        }
        if(ranCases == 0)
        {
            std::printf("%s %-40s FAIL: no case admitted\n", directionName(dir), c.str().c_str());
            ++failures;
        }
        ++configsRun;
    }
    std::printf("%s: %d configs run, %d failures\n", name.c_str(), configsRun, failures);
    jitkcKernelDestroy(env.main);
    jitkcKernelDestroy(env.format);
    return failures;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    if(emuCases())
    {
        std::setvbuf(stdout, nullptr, _IOLBF, 0); // progress in the log of a long emulated run
    }
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int runs = 0;
    int failures = 0;
    for(const Direction dir : {Direction::FWD, Direction::BWD})
    {
        failures += runDirection(ctx, root, target, dir, runs);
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
