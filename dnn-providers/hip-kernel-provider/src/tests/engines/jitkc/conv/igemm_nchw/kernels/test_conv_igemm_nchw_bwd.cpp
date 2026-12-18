// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_igemm_nchw_bwd: channels-first backward data (implicit GEMM with the col2im fused by stride phase) against
// an f64 CPU reference, through the C API JIT, in f32, f16 and bf16. Every knob vector of the descriptor's catalog
// that the target admits runs at least once: the cases cover every (stride, taps) class of the catalog, flat and
// per-row problems, both window halos, and the edges (padding past the stride, rows no dy row reaches, height and
// depth strides and dilation, channel and k tails, output extent 1). For each case every admitted vector runs;
// the written dx is poisoned first and must be written everywhere, and a second launch must reproduce the bits.
// The reference is a gather over (k, filter tap) per dx element, independent of the kernel's phase decomposition.
// Twins with infinities and NaN planted check PyTorch's non-finite semantics (only dy that exists is summed).
// A last case puts dx past element 2^31 and dy past byte 2^31 (64-bit image bases); it runs two configs when the
// device has the memory.
// On the emulator (JITKC_TEST_CASES=emu, emuThin) every case and dtype runs on each kernel (FMA, matrix core) that
// admits it and every knob value (tile fields apart) of each kernel and element size runs at least once; cases of
// two images run one. The large case pads a small dx so that dy alone passes 2^31 (runLarge).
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
    int64_t dxElems() const
    {
        return n * c * in[0] * in[1] * in[2];
    }
    int64_t dyElems() const
    {
        const Dims3 o = out();
        return n * k * o[0] * o[1] * o[2];
    }
    int64_t wElems() const
    {
        return k * c * filter[0] * filter[1] * filter[2];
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
          int64_t post,
          int64_t dil)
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
            .dil = {1, 1, dil}};
}

std::vector<Case> cases()
{
    std::vector<Case> c;
    // Stride 1 (one phase): every taps class, the unit-dilation and the dilation-5 halos.
    c.push_back(line("s1 S3", 2, 70, 40, 301, 3, 1, 1, 1, 1));
    c.push_back(line("s1 S3 dil 3", 2, 32, 48, 257, 3, 1, 3, 3, 3));
    c.push_back(line("s1 S5", 2, 48, 72, 203, 5, 1, 2, 2, 1));
    c.push_back(line("s1 S5 dil 5", 1, 32, 32, 300, 5, 1, 10, 10, 5));
    c.push_back(line("s1 S7", 2, 40, 33, 190, 7, 1, 3, 3, 1));
    c.push_back(line("s1 S9 dil 2", 2, 32, 40, 211, 9, 1, 8, 8, 2));
    c.push_back(line("s1 S9", 2, 40, 36, 230, 9, 1, 4, 4, 1));
    c.push_back(line("s1 S11", 1, 64, 64, 260, 11, 1, 5, 5, 1));
    c.push_back(line("s1 S11 dil 5", 1, 16, 24, 300, 11, 1, 25, 25, 5));
    // Stride 2: one tap (strided 1x1), two taps (k3, k4, past-stride padding).
    c.push_back(line("s2 S1 odd row", 2, 70, 40, 199, 1, 2, 0, 0, 1));
    c.push_back(line("s2 S2 pad 1", 2, 32, 48, 160, 2, 2, 1, 1, 1));
    c.push_back(line("s2 S4 pad 1", 2, 48, 40, 254, 4, 2, 1, 1, 1));
    c.push_back(line("s2 S3 pad 5", 2, 32, 36, 241, 3, 2, 5, 4, 1));
    // Stride 3, 5, 6, 8 (transposed-convolution k = 2s and odd filter widths).
    c.push_back(line("s3 S7", 2, 40, 32, 300, 7, 3, 2, 2, 1));
    c.push_back(line("s3 S9", 1, 32, 48, 299, 9, 3, 3, 3, 1));
    c.push_back(line("s5 S10", 2, 32, 40, 400, 10, 5, 3, 2, 1));
    c.push_back(line("s5 S6", 1, 40, 32, 351, 6, 5, 1, 0, 1));
    c.push_back(line("s6 S12", 2, 24, 40, 480, 12, 6, 3, 3, 1));
    c.push_back(line("s8 S16", 2, 32, 32, 512, 16, 8, 4, 4, 1));
    c.push_back(line("s8 S9 pad 7", 1, 48, 40, 501, 9, 8, 7, 3, 1));
    // Stride 4: one tap and two taps per phase.
    c.push_back(line("s4 S1", 2, 40, 33, 397, 1, 4, 0, 0, 1));
    c.push_back(line("s4 S8 pad 2", 2, 32, 40, 400, 8, 4, 2, 2, 1));
    c.push_back(line("s4 S5", 1, 48, 32, 333, 5, 4, 1, 0, 1));
    // Flat problems (no padding, filter <= stride, dx = stride x dy): strided 1x1 and patchify, 2-D and 3-D.
    c.push_back({.name = "flat s2 1x1",
                 .n = 2,
                 .c = 40,
                 .k = 48,
                 .in = {1, 14, 18},
                 .filter = {1, 1, 1},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "flat s2 2x2 patchify",
                 .n = 3,
                 .c = 32,
                 .k = 40,
                 .in = {1, 16, 22},
                 .filter = {1, 2, 2},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "flat s2 2x2x2",
                 .n = 2,
                 .c = 24,
                 .k = 32,
                 .in = {6, 8, 10},
                 .filter = {2, 2, 2},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {2, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "flat s4 1x1",
                 .n = 2,
                 .c = 40,
                 .k = 32,
                 .in = {1, 8, 28},
                 .filter = {1, 1, 1},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 4, 4},
                 .dil = ONE});
    c.push_back({.name = "flat s4 4x4 patchify",
                 .n = 2,
                 .c = 32,
                 .k = 48,
                 .in = {1, 12, 16},
                 .filter = {1, 4, 4},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 4, 4},
                 .dil = ONE});
    // Flat planes the 16-byte vector divides (the narrow planes above take only vec 1).
    for(const int64_t st : {2, 4})
    {
        c.push_back({.name = st == 2 ? "flat s2 1x1 wide" : "flat s4 1x1 wide",
                     .n = 2,
                     .c = 40,
                     .k = 48,
                     .in = {1, 16, 32},
                     .filter = {1, 1, 1},
                     .pre = ZERO,
                     .post = ZERO,
                     .stride = {1, st, st},
                     .dil = ONE});
    }
    c.push_back({.name = "flat s4 4x4 wide",
                 .n = 2,
                 .c = 32,
                 .k = 48,
                 .in = {1, 16, 32},
                 .filter = {1, 4, 4},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 4, 4},
                 .dil = ONE});
    c.push_back({.name = "flat s4 3x3",
                 .n = 1,
                 .c = 24,
                 .k = 40,
                 .in = {1, 8, 20},
                 .filter = {1, 3, 3},
                 .pre = ZERO,
                 .post = ZERO,
                 .stride = {1, 4, 4},
                 .dil = ONE});
    // Rows: height and depth strides (rows no dy row reaches are zero), height dilation, 3-D 3x3x3 s2.
    c.push_back({.name = "3x3 s2 rows",
                 .n = 2,
                 .c = 36,
                 .k = 40,
                 .in = {1, 13, 27},
                 .filter = {1, 3, 3},
                 .pre = {0, 1, 1},
                 .post = {0, 1, 1},
                 .stride = {1, 2, 2},
                 .dil = ONE});
    c.push_back({.name = "row stride 3 R1 (unreached rows)",
                 .n = 2,
                 .c = 20,
                 .k = 24,
                 .in = {1, 7, 33},
                 .filter = {1, 1, 3},
                 .pre = {0, 0, 1},
                 .post = {0, 0, 1},
                 .stride = {1, 3, 1},
                 .dil = ONE});
    c.push_back({.name = "height dilation 2",
                 .n = 1,
                 .c = 24,
                 .k = 32,
                 .in = {1, 9, 40},
                 .filter = {1, 3, 4},
                 .pre = {0, 2, 1},
                 .post = {0, 2, 1},
                 .stride = {1, 1, 2},
                 .dil = {1, 2, 1}});
    c.push_back({.name = "3-D 3x3x3 s2",
                 .n = 2,
                 .c = 24,
                 .k = 20,
                 .in = {7, 9, 11},
                 .filter = {3, 3, 3},
                 .pre = {1, 1, 1},
                 .post = {1, 1, 1},
                 .stride = {2, 2, 2},
                 .dil = ONE});
    c.push_back(line("output extent 1", 3, 16, 24, 4, 4, 2, 0, 0, 1));
    // Non-finite twins (PyTorch's backward data sums the dy that exists): infinities on filter taps whose dy lies
    // past the row for the edge outputs, NaN in dy; both kernels, every class shape below.
    for(const char* name :
        {"s1 S5 dil 5", "s2 S3 pad 5", "s8 S9 pad 7", "3x3 s2 rows", "flat s2 2x2 patchify"})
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

/// dx in f64, [N, C, D, H, W], from the device-rounded dy and w: per dx element a gather over (k, filter tap).
std::vector<double> reference(const Case& cs, const Buf& dy, const Buf& w)
{
    const Dims3 o = cs.out();
    std::vector<double> dx(static_cast<size_t>(cs.dxElems()), 0.0);
    std::vector<double> wd(static_cast<size_t>(cs.wElems()));
    for(size_t i = 0; i < wd.size(); ++i)
    {
        wd[i] = w.get(i);
    }
    std::vector<double> yd(static_cast<size_t>(cs.dyElems()));
    for(size_t i = 0; i < yd.size(); ++i)
    {
        yd[i] = dy.get(i);
    }
    // Output coordinate of input coordinate i through tap t along one axis, or -1.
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
                                        acc += yd[static_cast<size_t>(
                                                   (((n * cs.k + k) * o[0] + z) * o[1] + p) * o[2]
                                                   + q)]
                                               * wd[static_cast<size_t>(
                                                   (((k * cs.c + c) * cs.filter[0] + t)
                                                        * cs.filter[1]
                                                    + r)
                                                       * cs.filter[2]
                                                   + s)];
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

/// The problem's runtime values under the descriptor's names (packed channels-first strides).
std::vector<std::pair<const char*, int64_t>> problemInts(const Case& cs)
{
    const Dims3 o = cs.out();
    const std::array<int64_t, 5> xs = {cs.c * cs.in[0] * cs.in[1] * cs.in[2],
                                       cs.in[0] * cs.in[1] * cs.in[2],
                                       cs.in[1] * cs.in[2],
                                       cs.in[2],
                                       1};
    const std::array<int64_t, 5> ws = {cs.c * cs.filter[0] * cs.filter[1] * cs.filter[2],
                                       cs.filter[0] * cs.filter[1] * cs.filter[2],
                                       cs.filter[1] * cs.filter[2],
                                       cs.filter[2],
                                       1};
    const std::array<int64_t, 5> ys
        = {cs.k * o[0] * o[1] * o[2], o[0] * o[1] * o[2], o[1] * o[2], o[2], 1};
    return {{"N", cs.n},
            {"C", cs.c},
            {"K", cs.k},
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
            {"y_sq", ys[4]}};
}

struct ArgsDeleter
{
    void operator()(jitkcArgs_t* a) const
    {
        jitkcArgsDestroy(a);
    }
};
using Args = std::unique_ptr<jitkcArgs_t, ArgsDeleter>;

Args argsFor(const Case& cs, void* dx, void* w, void* dy)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "x", dx);
    jitkcArgsSetPtr(a, "w", w);
    jitkcArgsSetPtr(a, "y", dy);
    for(const auto& [name, v] : problemInts(cs))
    {
        jitkcArgsSetInt(a, name, v);
    }
    return Args(a);
}

/// The descriptor's knob domains (schema).
struct Domains
{
    std::vector<int64_t> mma, stride, taps, flat, hdil, vec, tile;
};

Domains domainsOf(const jitkcKernel_t* kern)
{
    const auto schema = nlohmann::json::parse(jitkcKernelSchemaJson(kern));
    Domains d;
    for(const auto& kj : schema["knobs"])
    {
        const std::string n = kj["name"];
        const std::map<std::string, std::vector<int64_t>*> fields{{"mma", &d.mma},
                                                                  {"stride", &d.stride},
                                                                  {"taps", &d.taps},
                                                                  {"flat", &d.flat},
                                                                  {"hdil", &d.hdil},
                                                                  {"vec", &d.vec},
                                                                  {"tile", &d.tile}};
        const auto it = fields.find(n);
        std::vector<int64_t>* into = it == fields.end() ? nullptr : it->second;
        if(into != nullptr)
        {
            for(const auto& v : kj["values"])
            {
                into->push_back(v.get<int64_t>());
            }
        }
    }
    return d;
}

std::string knobJson(const std::string& dt,
                     int64_t mma,
                     int64_t stride,
                     int64_t taps,
                     int64_t flat,
                     int64_t hdil,
                     int64_t vec,
                     int64_t tile)
{
    const nlohmann::json j = {{"dtype", dt},
                              {"mma", mma},
                              {"stride", stride},
                              {"taps", taps},
                              {"flat", flat},
                              {"hdil", hdil},
                              {"vec", vec},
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
    for(const std::string dt : {"f32", "f16", "bf16"})
    {
        for(const int64_t st : d.stride)
        {
            for(const int64_t tp : d.taps)
            {
                for(const int64_t fl : d.flat)
                {
                    for(const int64_t hd : d.hdil)
                    {
                        for(const int64_t vec : d.vec)
                        {
                            for(const int64_t mma : d.mma)
                            {
                                for(const int64_t tile : d.tile)
                                {
                                    const auto j = knobJson(dt, mma, st, tp, fl, hd, vec, tile);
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
                }
            }
        }
    }
    return out;
}

/// The vectors of @p dt that serve @p cs on @p target (constraints, facts and applicability).
std::vector<std::string> admitted(const jitkcKernel_t* kern,
                                  const Domains& d,
                                  const std::string& target,
                                  const Case& cs,
                                  const std::string& dt)
{
    const Args args = argsFor(cs, nullptr, nullptr, nullptr);
    std::vector<std::string> out;
    const int64_t stride = cs.stride[2];
    const int64_t taps = (cs.filter[2] + stride - 1) / stride;
    for(const int64_t fl : d.flat)
    {
        for(const int64_t hd : d.hdil)
        {
            for(const int64_t vec : d.vec)
            {
                for(const int64_t mma : d.mma)
                {
                    for(const int64_t tile : d.tile)
                    {
                        const auto j = knobJson(dt, mma, stride, taps, fl, hd, vec, tile);
                        const auto kn = knobsOf(kern, j);
                        if(kn
                           && jitkcKernelCheckArgs(
                                  kern, kn.get(), target.c_str(), args.get(), nullptr)
                                  == JITKC_STATUS_SUCCESS)
                        {
                            out.push_back(j);
                        }
                    }
                }
            }
        }
    }
    return out;
}

/// The emulator's config features: the kernel (FMA or matrix core) in its element-size class with each knob value,
/// the tile by its fields (bmq, bn, a, b, c, d).
std::vector<std::string> featuresOf(const std::string& json)
{
    const auto j = nlohmann::json::parse(json);
    const std::string kernel
        = std::string(j["dtype"] == "f32" ? "f32" : "16-bit") + " mma" + j["mma"].dump() + " ";
    std::vector<std::string> out;
    for(const char* k : {"stride", "taps", "flat", "hdil", "vec"})
    {
        out.push_back(kernel + k + "=" + j[k].dump());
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
        out.push_back(kernel + k + "=" + std::to_string(v));
    }
    return out;
}

/// The emulator's thinning of one case's admitted vectors (in case and dtype order, @p seen carried across): a
/// vector runs when it brings a feature not run yet or its kernel (FMA or matrix core) has not served the case
/// and dtype yet. So every case runs on each kernel that admits it and every feature runs at least once.
std::vector<std::string> emuThin(const std::vector<std::string>& vectors,
                                 std::set<std::string>& seen)
{
    std::vector<std::string> keep;
    std::set<int64_t> kernels;
    for(const auto& j : vectors)
    {
        const auto fs = featuresOf(j);
        const int64_t mma = nlohmann::json::parse(j)["mma"].get<int64_t>();
        const bool fresh = std::any_of(
            fs.begin(), fs.end(), [&](const std::string& f) { return !seen.contains(f); });
        if(fresh || !kernels.contains(mma))
        {
            seen.insert(fs.begin(), fs.end());
            kernels.insert(mma);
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

/// Launches @p art on the problem (facts and applicability checked first) and waits.
bool launch(const jitkcArtifact_t* art, const Case& cs, void* dx, void* w, void* dy)
{
    const Args a = argsFor(cs, dx, w, dy);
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
            // A non-finite reference must be met by the same class (both NaN, or the same infinity).
            const bool same = std::isnan(ref[i]) ? std::isnan(v) : v == ref[i];
            err = same ? err : INFINITY;
            continue;
        }
        const double e = std::fabs(v - ref[i]) / std::max(1.0, std::fabs(ref[i]));
        err = std::isnan(e) ? INFINITY : std::max(err, e);
    }
    return err;
}

/// A short config name: mma, tile, vec, flat, hdil.
std::string configName(const std::string& json)
{
    const auto j = nlohmann::json::parse(json);
    std::array<char, 96> b{};
    std::snprintf(b.data(),
                  b.size(),
                  "mma%d t%lld v%d f%d h%d",
                  j["mma"].get<int>(),
                  static_cast<long long>(j["tile"].get<int64_t>()),
                  j["vec"].get<int>(),
                  j["flat"].get<int>(),
                  j["hdil"].get<int>());
    return b.data();
}

/// dx past element 2^31 and dy past byte 2^31 (64-bit image bases): 1-D, stride 2, k4, 9 images of 2^22 dy
/// positions by 32 channels, f16. Runs the first admitted matrix-core vector and the first FMA vector; checks samples of the last
/// image against the f64 gather. The emulator (dx's 2^31 elements are past its reach) pads a 128-wide dx row by 2^20
/// on each side: dy alone passes element 2^31 (dx is small), and only its last image is written.
int runLarge(jitkcContext_t* ctx,
             const jitkcKernel_t* kern,
             const Domains& dom,
             const std::string& target,
             const std::string& desc,
             int& runs)
{
    const std::string dt = "f16";
    Case cs = line("dx past 2^31 elements", 9, 32, 32, (int64_t{1} << 23), 4, 2, 1, 1, 1);
    if(emuCases())
    {
        cs = line("dy past 2^31 elements, pad 2^20", 1, 32, 32, 128, 4, 2, 1 << 20, 1 << 20, 1);
        cs.n = (int64_t{1} << 31) / cs.dyElems() + 2;
    }
    const int64_t dxN = cs.dxElems();
    const int64_t dyN = cs.dyElems();
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>((dxN + dyN) * 2) + (size_t{1} << 30);
    if(freeBytes < need)
    {
        std::printf("%-4s %-36s skipped (needs %zu MiB of device memory)\n",
                    dt.c_str(),
                    cs.name,
                    need >> 20);
        return 0;
    }
    std::vector<std::string> pick;
    bool haveMma = false;
    bool haveFma = false;
    for(const auto& j : admitted(kern, dom, target, cs, dt))
    {
        const bool mma = nlohmann::json::parse(j)["mma"].get<int>() > 0;
        if((mma && !haveMma) || (!mma && !haveFma))
        {
            pick.push_back(j);
            (mma ? haveMma : haveFma) = true;
        }
    }
    const auto arts = compileAll(ctx, kern, target, pick);
    Buf w(dt, static_cast<size_t>(cs.wElems()));
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(size_t i = 0; i < w.n; ++i)
    {
        w.set(i, u(rng));
    }
    w.up();
    // dy on the host as 16-bit bits (a hash of the index in [-1, 1): 1.2e9 values), uploaded once; from dyFrom on
    // (the emulator: the last image, the one checked).
    const int64_t dyFrom = emuCases() ? (cs.n - 1) * (dyN / cs.n) : 0;
    std::vector<uint16_t> dyHost(static_cast<size_t>(dyN - dyFrom));
    for(size_t i = 0; i < dyHost.size(); ++i)
    {
        const size_t e = static_cast<size_t>(dyFrom) + i;
        const uint32_t h = static_cast<uint32_t>(e) * 2654435761u ^ static_cast<uint32_t>(e >> 32);
        dyHost[i] = toBits(static_cast<float>(h >> 20) / 2048.0f - 1.0f, dt);
    }
    void* dyDev = nullptr;
    void* dxDev = nullptr;
    HIP_OK(hipMalloc(&dyDev, static_cast<size_t>(dyN) * 2));
    HIP_OK(hipMalloc(&dxDev, static_cast<size_t>(dxN) * 2));
    HIP_OK(hipMemcpy(static_cast<uint16_t*>(dyDev) + dyFrom,
                     dyHost.data(),
                     dyHost.size() * 2,
                     hipMemcpyHostToDevice));
    const Dims3 o = cs.out();
    int failures = 0;
    for(const auto& j : pick)
    {
        const jitkcArtifact_t* art = arts.at(j);
        ++runs;
        HIP_OK(hipMemset(dxDev, 0x7f, static_cast<size_t>(dxN) * 2));
        if(art == nullptr || !launch(art, cs, dxDev, w.dev, dyDev))
        {
            std::printf("%-4s %-36s %s FAIL (compile / check / launch)\n",
                        dt.c_str(),
                        cs.name,
                        configName(j).c_str());
            ++failures;
            continue;
        }
        // Samples of the last image: every channel's first, middle and last 64 positions.
        double err = 0;
        const int64_t img = cs.n - 1;
        for(int64_t c = 0; c < cs.c; ++c)
        {
            for(const int64_t start : {int64_t{0}, cs.in[2] / 2, cs.in[2] - 64})
            {
                std::vector<uint16_t> got(64);
                const int64_t base = (img * cs.c + c) * cs.in[2] + start;
                HIP_OK(hipMemcpy(got.data(),
                                 static_cast<uint16_t*>(dxDev) + base,
                                 size_t{64} * 2,
                                 hipMemcpyDeviceToHost));
                for(int64_t e = 0; e < 64; ++e)
                {
                    const int64_t xw = start + e;
                    double ref = 0;
                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                    {
                        const int64_t v = xw + cs.pre[2] - s;
                        if(v < 0 || v % 2 != 0 || v / 2 >= o[2])
                        {
                            continue;
                        }
                        for(int64_t k = 0; k < cs.k; ++k)
                        {
                            ref += static_cast<double>(
                                       fromBits(dyHost[static_cast<size_t>((img * cs.k + k) * o[2]
                                                                           + v / 2 - dyFrom)],
                                                dt))
                                   * w.get(static_cast<size_t>((k * cs.c + c) * cs.filter[2] + s));
                        }
                    }
                    const double g = fromBits(got[static_cast<size_t>(e)], dt);
                    const double eabs = std::fabs(g - ref) / std::max(1.0, std::fabs(ref));
                    err = std::isnan(eabs) ? INFINITY : std::max(err, eabs);
                }
            }
        }
        const bool ok
            = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, cs.k * cs.filter[2])).ok(err);
        std::printf("%-4s %-36s %-34s max err %.2e %s\n",
                    dt.c_str(),
                    cs.name,
                    configName(j).c_str(),
                    err,
                    ok ? "PASS" : "FAIL");
        failures += ok ? 0 : 1;
    }
    for(const auto& [j, art] : arts)
    {
        jitkcArtifactDestroy(art);
    }
    (void)hipFree(dyDev);
    (void)hipFree(dxDev);
    return failures;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    const std::string desc
        = root + "/igemm_nchw/kernels/conv_igemm_nchw_bwd/conv_igemm_nchw_bwd.jitkcd.json";
    jitkcContextOptions_t copts{};
    copts.structSize = sizeof copts;
    copts.workerPoolSize = std::max(2u, std::min(16u, std::thread::hardware_concurrency() / 2));
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(&copts, &ctx);
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    const Domains dom = domainsOf(kern);
    const std::set<std::string> catalog = catalogOn(kern, dom, target);
    std::printf("catalog on %s: %zu knob vectors\n", target.c_str(), catalog.size());

    // Every case's admitted vectors, compiled once each.
    struct Planned
    {
        const Case* cs;
        std::string dt;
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
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            Planned p{.cs = &cs, .dt = dt, .vectors = admitted(kern, dom, target, cs, dt)};
            unique.insert(p.vectors.begin(), p.vectors.end());
            admittedRuns += p.vectors.size();
            if(emuCases() && !p.vectors.empty())
            {
                p.vectors = emuThin(p.vectors, seen);
            }
            runsPlanned += p.vectors.size();
            chosen.insert(p.vectors.begin(), p.vectors.end());
            plan.push_back(std::move(p));
        }
    }
    const auto arts
        = compileAll(ctx, kern, target, std::vector<std::string>(chosen.begin(), chosen.end()));
    std::printf("compiled %zu knob vectors\n", arts.size());
    if(emuCases())
    {
        std::printf("emulator cases (JITKC_TEST_CASES=emu): conv_igemm_nchw_bwd: %zu of %zu runs, "
                    "%zu of %zu "
                    "vectors (every feature once, every case and dtype on each kernel)\n",
                    runsPlanned,
                    admittedRuns,
                    chosen.size(),
                    unique.size());
    }

    int failures = 0;
    int runs = 0;
    for(const Planned& p : plan)
    {
        const Case& cs = *p.cs;
        if(p.vectors.empty())
        {
            std::printf("%-4s %-36s no admitted vector: FAIL\n", p.dt.c_str(), cs.name);
            ++failures;
            continue;
        }
        Buf dy(p.dt, static_cast<size_t>(cs.dyElems()));
        Buf w(p.dt, static_cast<size_t>(cs.wElems()));
        Buf dx(p.dt, static_cast<size_t>(cs.dxElems()));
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
            desc, "dot", p.dt, cs.k * cs.filter[0] * cs.filter[1] * cs.filter[2]);
        int caseFails = 0;
        double worst = 0;
        for(const auto& j : p.vectors)
        {
            ++runs;
            const jitkcArtifact_t* art = arts.at(j);
            HIP_OK(
                hipMemset(dx.dev, 0x7f, dx.host.size())); // poison: every element must be written
            if(art == nullptr || !launch(art, cs, dx.dev, w.dev, dy.dev))
            {
                std::printf("%-4s %-36s %-34s FAIL (compile / check / launch)\n",
                            p.dt.c_str(),
                            cs.name,
                            configName(j).c_str());
                ++caseFails;
                continue;
            }
            dx.down();
            const std::vector<uint8_t> first = dx.host;
            launch(art, cs, dx.dev, w.dev, dy.dev);
            dx.down();
            const bool repeatable = first == dx.host;
            const double err = maxError(dx, ref);
            worst = std::max(worst, err);
            if(!policy::ErrorBudget(tol).ok(err) || !repeatable)
            {
                std::printf("%-4s %-36s %-34s max err %.2e %sFAIL\n",
                            p.dt.c_str(),
                            cs.name,
                            configName(j).c_str(),
                            err,
                            repeatable ? "" : "NOT REPEATABLE ");
                ++caseFails;
            }
        }
        std::printf("%-4s %-36s %3zu configs, max err %.2e %s\n",
                    p.dt.c_str(),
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
        if(!unique.contains(j))
        {
            if(++missing <= 10)
            {
                std::printf("catalog vector no case admits: %s\n", j.c_str());
            }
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
    failures += runLarge(ctx, kern, dom, target, desc, runs);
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
