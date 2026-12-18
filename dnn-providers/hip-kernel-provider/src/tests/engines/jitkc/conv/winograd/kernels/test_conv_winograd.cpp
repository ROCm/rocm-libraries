// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_winograd (forward and backward data, K5) through the C API JIT, run as the engines run it: the six forward-form
// descriptors (conv_winograd_{fwd,bwd}{,_bf16,_f43}), every knob vector of each catalog valid on the target, each
// launched stage by stage (the variant's filter pass, then per batch slice its passes and main kernel) with the
// forward-form values the engine's planner computes. Checked against an f64 CPU reference with the original's
// Winograd tolerance: the largest sum of |products| among the outputs within the tile's reach, times f32 1e-5
// (F(2,3), F(3,2)) / 5e-5 (F(4,3)), f16 2e-3, bf16 1.6e-2, plus two storage epsilons of the value.
// Cases: forward and backward data, stride 1 and 2, padding 0-2 and asymmetric, groups, odd extents (partial tiles),
// true convolution, NCHW / NHWC packed and a strided view with KCRS / KRSC / view filters, deep channels; the llc
// vectors slice the batch one image a launch. For every run the output is poisoned first, and a second launch must
// reproduce it bit for bit. Each vector's first admitted case runs again with infinities and a NaN in the source and
// the filter: non-finite outputs must match PyTorch's (forward multiplies the padding's zeros, backward data sums
// in-range dy only), finite ones the usual tolerance. A last case puts the images past element 2^31 (64-bit image strides) when the device
// has the memory. Under the emulator (emuCases()) one vector per class runs (emuClass); the first of each transform
// class runs every case, the others their first admitted case; the 2^31 case keeps packed host copies and moves only
// its images.
// Fused forward: on the forward engines the first vector of each transform class runs its first admitted case again
// with a fused epilogue compiled into the stage that writes y (multipass: output; the persistent variants: main) at
// hook y (i64 coordinates): a per-channel bias, a per-element residual at (n, k, p, q) through stride params, a
// clipped leaky relu and + 1, against the reference through the same chain.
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

/// Every vector of the descriptor's hipdnn.catalog valid on @p target (entries expanded over their lists).
std::vector<nlohmann::json>
    catalogOn(const jitkcKernel_t* kern, const std::string& desc, const std::string& target)
{
    std::ifstream f(desc);
    const auto d = nlohmann::json::parse(f);
    std::map<std::string, nlohmann::json> out;
    for(const auto& entry : d["hipdnn"]["catalog"])
    {
        std::vector<nlohmann::json> partial{nlohmann::json::object()};
        for(auto it = entry.begin(); it != entry.end(); ++it)
        {
            std::vector<nlohmann::json> values;
            if(it.value().is_array())
            {
                values.assign(it.value().begin(), it.value().end());
            }
            else
            {
                values.push_back(it.value());
            }
            std::vector<nlohmann::json> next;
            for(const auto& p : partial)
            {
                for(const auto& v : values)
                {
                    auto q = p;
                    q[it.key()] = v;
                    next.push_back(q);
                }
            }
            partial = std::move(next);
        }
        for(const auto& kv : partial)
        {
            const auto kn = knobsOf(kern, kv.dump());
            if(kn && jitkcCheck(kern, kn.get(), target.c_str(), nullptr) == JITKC_STATUS_SUCCESS)
            {
                out[kv.dump()] = kv;
            }
        }
    }
    std::vector<nlohmann::json> v;
    for(auto& [k, j] : out)
    {
        v.push_back(j);
    }
    return v;
}

/// Compiles every knob vector (JSON text) in parallel, with the fusion request @p fusion when set; nullptr for a
/// failed compile (diagnostic printed).
std::map<std::string, jitkcArtifact_t*> compileAll(jitkcContext_t* ctx,
                                                   const jitkcKernel_t* kern,
                                                   const std::string& target,
                                                   const std::vector<std::string>& vectors,
                                                   const char* fusion = nullptr)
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
                                                 .fusionJson = fusion,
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
    VIEW, // channels-first with padded rows, channels and batch
    ROWS, // W-contiguous rows, channels interleaved by row (n, h, c, w): the last row in memory is the last channel's
};

enum class Filt
{
    KCRS,
    KRSC,
    VIEW, // KCRS with padded channel and kernel strides
};

/// A 2-D 3x3 convolution in graph terms.
struct Case
{
    const char* name;
    bool fwd;
    int n, c, k, g, h, w;
    int stride;
    int pre, post; // padding on both axes (post shapes the output only)
    bool flip;
    Act act;
    Filt filt;
    int p() const
    {
        return (h + pre + post - 3) / stride + 1;
    }
    int q() const
    {
        return (w + pre + post - 3) / stride + 1;
    }
};

using S4 = std::array<int64_t, 4>; // n, c, h, w element strides (filter: k, c, r, s)

S4 actStrides(Act a, int64_t n, int64_t c, int64_t h, int64_t w, int64_t* span)
{
    S4 s{};
    if(a == Act::NCHW)
    {
        s = {c * h * w, h * w, w, 1};
    }
    else if(a == Act::NHWC)
    {
        s = {h * w * c, 1, w * c, c};
    }
    else if(a == Act::ROWS)
    {
        s = {h * c * w, w, c * w, 1};
    }
    else
    {
        const int64_t row = w + 3;
        const int64_t plane = row * h + 5;
        const int64_t chan = plane;
        s = {chan * c + 7, chan, row, 1};
    }
    *span = (n - 1) * s[0] + (c - 1) * s[1] + (h - 1) * s[2] + (w - 1) * s[3] + 1;
    (void)n;
    return s;
}

S4 filtStrides(Filt f, int64_t k, int64_t cg, int64_t* span)
{
    S4 s{};
    if(f == Filt::KCRS)
    {
        s = {cg * 9, 9, 3, 1};
    }
    else if(f == Filt::KRSC)
    {
        s = {9 * cg, 1, 3 * cg, cg};
    }
    else
    {
        s = {cg * 11 + 2, 11, 3, 1};
    }
    *span = (k - 1) * s[0] + (cg - 1) * s[1] + 2 * s[2] + 2 * s[3] + 1;
    return s;
}

/// The forward-form values of a case (the engine planner's), for tile size m.
struct Form
{
    int ci, co, hi, wi, ho, wo, ph, pw, xh, xw, xph, xpw;
};

Form formOf(const Case& c)
{
    Form f{};
    f.xh = c.h;
    f.xw = c.w;
    f.xph = c.pre;
    f.xpw = c.pre;
    if(c.fwd)
    {
        f.ci = c.c;
        f.co = c.k;
        f.hi = c.h;
        f.wi = c.w;
        f.ho = c.p();
        f.wo = c.q();
        f.ph = c.pre;
        f.pw = c.pre;
        if(c.stride == 2)
        {
            f.ci = 4 * c.c;
            f.hi = f.ho + 1;
            f.wi = f.wo + 1;
            f.ph = 0;
            f.pw = 0;
        }
    }
    else
    {
        f.ci = c.k;
        f.co = c.c;
        f.hi = c.p();
        f.wi = c.q();
        f.ho = c.h;
        f.wo = c.w;
        f.ph = 2 - c.pre;
        f.pw = 2 - c.pre;
        if(c.stride == 2)
        {
            f.co = 4 * c.c;
            f.ph = 1;
            f.pw = 1;
            f.ho = (c.h - 1 + c.pre) / 2 + 1;
            f.wo = (c.w - 1 + c.pre) / 2 + 1;
        }
    }
    return f;
}

/// Host copy of a strided tensor (n, c, h, w) in its dtype.
struct HostT
{
    std::string dt;
    std::vector<uint8_t> bytes; // the whole span
    size_t eb() const
    {
        return dt == "f32" ? 4 : 2;
    }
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

/// |p|, or 0 for a non-finite product (the magnitude scales the finite outputs' tolerance).
double finiteAbs(double p)
{
    return std::isfinite(p) ? std::fabs(p) : 0.0;
}

/// f64 reference and magnitude (sum of |finite products|) of the written tensor, logical (n, ch, h, w) row-major.
/// PyTorch's NaN / Inf semantics: forward multiplies the padding's zeros (padded input), backward data sums only
/// the dy elements whose window holds an output.
void reference(const Case& c,
               const HostT& x,
               const S4& xs,
               const HostT& w,
               const S4& ws,
               const HostT& dy,
               const S4& ys,
               std::vector<double>& ref,
               std::vector<double>& mag)
{
    const int P = c.p(), Q = c.q(), cg = c.c / c.g, kg = c.k / c.g;
    const auto tap = [&](int r) { return c.flip ? 2 - r : r; };
    if(c.fwd)
    {
        ref.assign(size_t(c.n) * c.k * P * Q, 0.0);
        mag.assign(ref.size(), 0.0);
        for(int n = 0; n < c.n; ++n)
            for(int k = 0; k < c.k; ++k)
                for(int p = 0; p < P; ++p)
                    for(int q = 0; q < Q; ++q)
                    {
                        double a = 0, m = 0;
                        const int g = k / kg;
                        for(int ch = 0; ch < cg; ++ch)
                            for(int r = 0; r < 3; ++r)
                            {
                                const int hh = p * c.stride - c.pre + r;
                                for(int s = 0; s < 3; ++s)
                                {
                                    const int ww = q * c.stride - c.pre + s;
                                    const double wv = w.get(at(ws, k, ch, tap(r), tap(s)));
                                    // PyTorch multiplies the padding's zeros (0 x inf = NaN).
                                    if(hh < 0 || hh >= c.h || ww < 0 || ww >= c.w)
                                    {
                                        a += 0.0 * wv;
                                        continue;
                                    }
                                    const double xv = x.get(at(xs, n, g * cg + ch, hh, ww));
                                    a += xv * wv;
                                    m += finiteAbs(xv * wv);
                                }
                            }
                        const size_t o = ((size_t(n) * c.k + k) * P + p) * Q + q;
                        ref[o] = a;
                        mag[o] = m;
                    }
        return;
    }
    ref.assign(size_t(c.n) * c.c * c.h * c.w, 0.0);
    mag.assign(ref.size(), 0.0);
    for(int n = 0; n < c.n; ++n)
        for(int k = 0; k < c.k; ++k)
        {
            const int g = k / kg;
            for(int p = 0; p < P; ++p)
                for(int q = 0; q < Q; ++q)
                {
                    const double dv = dy.get(at(ys, n, k, p, q));
                    for(int ch = 0; ch < cg; ++ch)
                        for(int r = 0; r < 3; ++r)
                        {
                            const int hh = p * c.stride - c.pre + r;
                            if(hh < 0 || hh >= c.h)
                                continue;
                            for(int s = 0; s < 3; ++s)
                            {
                                const int ww = q * c.stride - c.pre + s;
                                if(ww < 0 || ww >= c.w)
                                    continue;
                                const double wv = w.get(at(ws, k, ch, tap(r), tap(s)));
                                const size_t o
                                    = ((size_t(n) * c.c + g * cg + ch) * c.h + hh) * c.w + ww;
                                ref[o] += dv * wv;
                                mag[o] += finiteAbs(dv * wv);
                            }
                        }
                }
        }
}

/// The largest magnitude within @p reach of each output (the scale Winograd's error is relative to).
std::vector<double>
    tileScale(const std::vector<double>& mag, int n, int ch, int h, int w, int reach)
{
    std::vector<double> out(mag.size(), 0.0);
    for(int a = 0; a < n * ch; ++a)
        for(int i = 0; i < h; ++i)
            for(int j = 0; j < w; ++j)
            {
                double big = 0;
                for(int di = -reach; di <= reach; ++di)
                    for(int dj = -reach; dj <= reach; ++dj)
                    {
                        const int ii = i + di, jj = j + dj;
                        if(ii >= 0 && ii < h && jj >= 0 && jj < w)
                            big = std::max(big, mag[(size_t(a) * h + ii) * w + jj]);
                    }
                out[(size_t(a) * h + i) * w + j] = big;
            }
    return out;
}

double winogradBound(const std::string& dt, int m)
{
    if(dt == "f32")
        return m == 4 ? 5e-5 : 1e-5;
    return dt == "f16" ? 2e-3 : 1.6e-2;
}

double storageEps(const std::string& dt)
{
    return dt == "f32" ? std::ldexp(1.0, -24)
                       : (dt == "f16" ? std::ldexp(1.0, -11) : std::ldexp(1.0, -8));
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
    bool ok = jitkcLaunch(art, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
    if(!ok && why != nullptr)
        *why = d != nullptr ? jitkcDiagMessage(d) : "launch failed";
    jitkcDiagDestroy(d);
    jitkcArgsDestroy(a);
    return ok;
}

/// Whether the vector's descriptor/knobs serve the case (the engine's admission rule).
bool admits(const nlohmann::json& v, const std::string& dir, const Case& c, const std::string& dt)
{
    if(v["dtype"] != dt || (dir == "fwd") != c.fwd)
        return false;
    const int m = v["m"];
    if((m == 3) != (c.stride == 2))
        return false;
    const std::string variant = v["variant"];
    if((variant == "coop" || variant == "sreg" || variant == "wreg") && c.act == Act::NHWC)
        return false; // its 12-byte row loads need W-contiguous rows: the engine stages channels-last input
    if(variant == "multipass")
    {
        const std::string layout = v["layout"];
        const Act want = layout == "nhwc" ? Act::NHWC : Act::NCHW;
        // An nchw config also takes every non-packed layout (the original stages those to NCHW).
        if(!(c.act == want || (layout == "nchw" && (c.act == Act::VIEW || c.act == Act::ROWS))))
            return false;
    }
    return true;
}

/// The fused epilogue of the fused forward runs (kb/language/fusion.md): a per-channel f32 bias, a per-element
/// residual in the kernel's dtype at (n, k, p, q) with i64 stride params, a clipped leaky relu and + 1 (f(0) != 0).
std::string fusedRequest(const std::string& dt)
{
    return std::string(R"({"schema":"jitkc.fusion/v0","params":[)")
           + R"({"name":"bias","type":"ptr<f32,global>","readonly":true},)"
           + R"({"name":"res","type":"ptr<)" + dt + R"(,global>","readonly":true},)"
           + R"({"name":"rs_n","type":"i64"},{"name":"rs_k","type":"i64"},)"
           + R"({"name":"rs_p","type":"i64"},{"name":"rs_q","type":"i64"}],)"
           + R"("hooks":{"y":[{"op":"add","rhs":{"param":"bias","index":["k"]}},)"
           + R"({"op":"add","rhs":{"param":"res","index":["n","k","p","q"],)"
           + R"("strides":["rs_n","rs_k","rs_p","rs_q"]}},)"
           + R"({"op":"relu","lo":-0.25,"hi":0.75,"slope":0.1},{"op":"add","rhs":1.0}]}})";
}

/// fusedRequest's chain on one conv result, in f64.
double fusedChain(double v, double bias, double res)
{
    v = v + bias + res;
    v = v <= -0.25 ? 0.1 * (v + 0.25) - 0.25 : (v >= 0.75 ? 0.75 : v);
    return v + 1.0;
}

/// The stage of a vector that writes y (and so carries the fused epilogue).
const char* hookStage(const nlohmann::json& v)
{
    return v["variant"] == "multipass" ? "output" : "main";
}

struct Engine
{
    std::string name, dir, desc;
    jitkcKernel_t* kern = nullptr;
    std::vector<nlohmann::json> catalog;
};

std::string stageVec(nlohmann::json v, const char* stage)
{
    v["stage"] = stage;
    return v.dump();
}

int64_t cdiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// One run of vector @p v on case @p c: every stage in the engine's order. Returns failures (0 or 1). With
/// @p fusedArts (forward, finite inputs), the stage that writes y is its fusedRequest artifact.
int runOne(const Engine& e,
           const nlohmann::json& v,
           const std::map<std::string, jitkcArtifact_t*>& arts,
           const Case& c,
           int64_t bigStride,
           int& runs,
           bool special = false,
           const std::map<std::string, jitkcArtifact_t*>* fusedArts = nullptr)
{
    const bool fused = fusedArts != nullptr;
    const std::string dt = v["dtype"];
    const int m = v["m"];
    const std::string variant = v["variant"];
    const bool llc = v.value("llc", 0) == 1;
    const size_t eb = dt == "f32" ? 4 : 2;
    const Form f = formOf(c);
    const int P = c.p(), Q = c.q(), cg = c.c / c.g;

    // Graph tensors: x (N C H W), w (K C/G 3 3), dy / y (N K P Q).
    int64_t xspan = 0, wspan = 0, yspan = 0;
    S4 xs = actStrides(c.act, c.n, c.c, c.h, c.w, &xspan);
    S4 ys = actStrides(c.act, c.n, c.k, P, Q, &yspan);
    const S4 wsr = filtStrides(c.filt, c.k, cg, &wspan);
    // Under the emulator the 2^31 case keeps its host copies packed (hxs / hys): only the device tensors carry the
    // big batch stride, and each image moves between its packed host place and its device place.
    const bool compact = bigStride > 0 && emuCases();
    const S4 pxs = xs, pys = ys;
    const int64_t pxspan = xspan, pyspan = yspan;
    if(bigStride > 0)
    {
        // Images past element 2^31: the batch stride alone moves them.
        xs[0] = bigStride;
        ys[0] = bigStride;
        xspan = (c.n - 1) * xs[0] + (c.c - 1) * xs[1] + (c.h - 1) * xs[2] + (c.w - 1) * xs[3] + 1;
        yspan = (c.n - 1) * ys[0] + (c.k - 1) * ys[1] + (P - 1) * ys[2] + (Q - 1) * ys[3] + 1;
    }
    const S4 hxs = compact ? pxs : xs, hys = compact ? pys : ys;
    const int64_t hxspan = compact ? pxspan : xspan, hyspan = compact ? pyspan : yspan;
    std::mt19937 rng(1234 + c.n * 7 + c.c * 13 + c.k);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    HostT x{dt, std::vector<uint8_t>(hxspan * eb)}, w{dt, std::vector<uint8_t>(wspan * eb)},
        y{dt, std::vector<uint8_t>(hyspan * eb)};
    // Fill only the logical elements (a 2^31 view's gaps stay 0 and are never read).
    const auto fill = [&](HostT& t, const S4& s, int a, int b, int hh, int ww) {
        for(int i = 0; i < a; ++i)
            for(int j = 0; j < b; ++j)
                for(int r = 0; r < hh; ++r)
                    for(int q = 0; q < ww; ++q)
                        t.set(at(s, i, j, r, q), uni(rng));
    };
    fill(w, wsr, c.k, cg, 3, 3);
    if(c.fwd)
        fill(x, hxs, c.n, c.c, c.h, c.w);
    else
        fill(y, hys, c.n, c.k, P, Q);
    if(special)
    {
        // Non-finite twin: infinities of both signs and a NaN in the source (one in a corner, next to the
        // padding) and filter infinities. A non-finite Winograd output must come back as PyTorch's direct value
        // (inf, -inf or NaN), and no finite output may turn non-finite.
        HostT& sh = c.fwd ? x : y;
        const S4& ssh = c.fwd ? hxs : hys;
        const int sc = c.fwd ? c.c : c.k, shh = c.fwd ? c.h : P, sww = c.fwd ? c.w : Q;
        sh.set(at(ssh, 0, 0, 0, 0), INFINITY);
        sh.set(at(ssh, c.n - 1, 1 % sc, shh / 2, sww / 2), NAN);
        sh.set(at(ssh, 0, sc - 1, shh - 1, std::min(1, sww - 1)), -INFINITY);
        w.set(at(wsr, 0, 0, 0, 0), INFINITY);
        w.set(at(wsr, c.k - 1, cg - 1, 2, 1), -INFINITY);
    }
    std::vector<double> ref, mag;
    reference(c, x, hxs, w, wsr, y, hys, ref, mag);
    const int outC = c.fwd ? c.k : c.c, outH = c.fwd ? P : c.h, outW = c.fwd ? Q : c.w;
    const auto scale = tileScale(mag, c.n, outC, outH, outW, (!c.fwd && c.stride == 2) ? 5 : 3);
    // Fused: a per-channel bias and a residual in y's strides; the chain on the reference.
    HostT bias{"f32", std::vector<uint8_t>(size_t(outC) * 4)};
    HostT res{dt, std::vector<uint8_t>(fused ? size_t(hyspan) * eb : eb)};
    if(fused)
    {
        for(int ch = 0; ch < outC; ++ch)
            bias.set(ch, uni(rng));
        for(int n = 0; n < c.n; ++n)
            for(int ch = 0; ch < outC; ++ch)
                for(int i = 0; i < outH; ++i)
                    for(int j = 0; j < outW; ++j)
                    {
                        res.set(at(hys, n, ch, i, j), uni(rng));
                        const size_t o = ((size_t(n) * outC + ch) * outH + i) * outW + j;
                        ref[o] = fusedChain(ref[o], bias.get(ch), res.get(at(hys, n, ch, i, j)));
                    }
    }
    Dev dBias(bias.bytes.size()), dRes(res.bytes.size());
    HIP_OK(hipMemcpy(dBias.p, bias.bytes.data(), bias.bytes.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dRes.p, res.bytes.data(), res.bytes.size(), hipMemcpyHostToDevice));

    HostT& srcH = c.fwd ? x : y;
    HostT& dstH = c.fwd ? y : x;
    const S4 ss = c.fwd ? xs : ys;
    const S4 ds = c.fwd ? ys : xs;
    const S4 hds = c.fwd ? hys : hxs;
    const int64_t sspan = c.fwd ? xspan : yspan;
    const int64_t dspan = c.fwd ? yspan : xspan;
    // Byte ranges moved and poisoned (device offset, host offset, length): the whole span, or under the emulator
    // only the images of the 2^31 case (its gaps are never read or written; the emulator moves memory slowly),
    // each from its packed host image.
    struct Win
    {
        size_t dev, host, len;
    };
    const auto windows = [&](const S4& s, const S4& hs, int64_t span) {
        std::vector<Win> win;
        if(compact)
        {
            const int64_t img = span - (c.n - 1) * s[0];
            for(int i = 0; i < c.n; ++i)
                win.push_back({size_t(i * s[0]) * eb, size_t(i * hs[0]) * eb, size_t(img) * eb});
        }
        else
        {
            win.push_back({0, 0, size_t(span) * eb});
        }
        return win;
    };
    const auto srcWin = c.fwd ? windows(xs, hxs, xspan) : windows(ys, hys, yspan);
    const auto dstWin = windows(ds, hds, dspan);
    Dev src(sspan * eb), wt(w.bytes.size()), dst(dspan * eb);
    for(const auto& [off, hoff, len] : srcWin)
        HIP_OK(hipMemcpy(src.at(off), srcH.bytes.data() + hoff, len, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(wt.p, w.bytes.data(), w.bytes.size(), hipMemcpyHostToDevice));

    // The plan: slices of images (llc vectors: one image a launch), the workspace for one slice.
    const int A = m == 4 ? 6 : 4;
    const int64_t Pn = int64_t(A) * A;
    const int64_t th = cdiv(f.ho, m), tw = cdiv(f.wo, m);
    const bool coopV = variant == "coop";
    const bool sregV = variant == "sreg";
    const bool wmmaV = variant == "wmma" || variant == "wreg"; // k5.wmma's U
    const bool fusedV
        = variant == "fused" || coopV || sregV || wmmaV; // the persistent variants: filter + main
    // llc vectors slice one image a launch; the fused kernels address one launch's input in 32 bits, so the
    // 2^31 case runs them one image a launch (the engine's slicing).
    const int slice = (llc || (fusedV && bigStride > 0)) ? 1 : c.n;
    const int64_t cgi = f.ci / c.g, cgo = f.co / c.g;
    const int64_t vw = dt == "f16" ? 2 : 1;
    int64_t uBytes
        = fusedV ? c.g * 16 * ((cgi + vw - 1) / vw) * cgo * 4 : c.g * Pn * cgo * cgi * eb;
    if(coopV)
    {
        uBytes = c.g * 16 * cdiv(cgo, 16) * 16 * cdiv(cgi, 16) * 16 * eb;
    }
    if(sregV)
    {
        uBytes += 4 * v["bk"].get<int64_t>();
    }
    if(wmmaV)
    {
        uBytes = c.g * 16 * cgo * cdiv(cgi, 16) * 16 * eb;
    }
    const int64_t vBytes = c.g * Pn * cgi * th * tw * slice * eb;
    const int64_t mBytes = c.g * Pn * cgo * th * tw * slice * 4;
    Dev u(uBytes), vv(vBytes), mw(mBytes);

    const auto base = [&](int64_t ni, int64_t n0, const void* s, const void* d) {
        Bound b;
        b.ptrs = {{"src", s}, {"wt", wt.p}, {"dst", d}, {"u", u.p}, {"v", vv.p}, {"mw", mw.p}};
        b.ints = {{"ni", ni},
                  {"n0", n0},
                  {"G", c.g},
                  {"ci", f.ci},
                  {"co", f.co},
                  {"hi", f.hi},
                  {"wi", f.wi},
                  {"ho", f.ho},
                  {"wo", f.wo},
                  {"ph", f.ph},
                  {"pw", f.pw},
                  {"th", th},
                  {"tw", tw},
                  {"tiles", ni * th * tw},
                  {"flip", c.flip ? 1 : 0},
                  {"xh", f.xh},
                  {"xw", f.xw},
                  {"xph", f.xph},
                  {"xpw", f.xpw},
                  {"s_n", ss[0]},
                  {"s_c", ss[1]},
                  {"s_h", ss[2]},
                  {"s_w", ss[3]},
                  {"d_n", ds[0]},
                  {"d_c", ds[1]},
                  {"d_h", ds[2]},
                  {"d_w", ds[3]},
                  {"f_k", wsr[0]},
                  {"f_c", wsr[1]},
                  {"f_r", wsr[2]},
                  {"f_s", wsr[3]},
                  {"order", 0},
                  {"pblocks", 1}};
        if(fusedV)
        {
            // A few persistent blocks, so every block walks several items.
            const int64_t bkI
                = coopV ? 16 * v["mt"].get<int>() * v["kw"].get<int>() : v["bk"].get<int>();
            // The 16-bin coop layout: waves / kw tile waves an item.
            const int64_t tileWaves
                = v.value("bins", 0) == 16 ? v["waves"].get<int>() / v["kw"].get<int>() : 1;
            const int64_t btI = coopV               ? 16 * v["nt"].get<int>() * tileWaves
                                : variant == "wmma" ? 32
                                                    : v["bt"].get<int>();
            const int64_t items = c.g * cdiv(cgo, bkI) * cdiv(ni * th * tw, btI);
            b.ints.back().second = std::min<int64_t>(items, 5);
        }
        return b;
    };
    const std::string hook = hookStage(v);
    const auto art = [&](const char* stage) {
        return fused && hook == stage ? fusedArts->at(stageVec(v, stage))
                                      : arts.at(stageVec(v, stage));
    };
    // The bound of the stage that writes y: the fused operands (the residual from y's base, the hook's n absolute).
    const auto hooked = [&](Bound b) {
        if(fused)
        {
            b.ptrs.emplace_back("bias", dBias.p);
            b.ptrs.emplace_back("res", dRes.p);
            b.ints.emplace_back("rs_n", ys[0]);
            b.ints.emplace_back("rs_k", ys[1]);
            b.ints.emplace_back("rs_p", ys[2]);
            b.ints.emplace_back("rs_q", ys[3]);
        }
        return b;
    };
    const std::vector<const char*> stages
        = fusedV ? std::vector<const char*>{"filter", "main"}
                 : std::vector<const char*>{"filter", "input", "main", "output"};
    for(const char* st : stages)
    {
        if(art(st) == nullptr)
        {
            std::printf("FAIL %s %s %s: stage %s did not compile\n",
                        e.name.c_str(),
                        c.name,
                        v.dump().c_str(),
                        st);
            return 1;
        }
    }
    std::vector<uint8_t> first;
    for(int rep = 0; rep < 2; ++rep)
    {
        for(const auto& [off, hoff, len] : dstWin)
            HIP_OK(hipMemset(
                dst.at(off), 0xff, len)); // NaN in every dtype: every output must be written
        std::string why;
        bool ok = launch(art("filter"), base(c.n, 0, src.p, dst.p), &why);
        for(int n0 = 0; ok && n0 < c.n; n0 += slice)
        {
            const int ni = std::min(slice, c.n - n0);
            const Bound b
                = base(ni, n0, src.at(size_t(n0) * ss[0] * eb), dst.at(size_t(n0) * ds[0] * eb));
            ok = fusedV ? launch(art("main"), hooked(b), &why)
                        : launch(art("input"), b, &why) && launch(art("main"), b, &why)
                              && launch(art("output"), hooked(b), &why);
        }
        HIP_OK(hipDeviceSynchronize());
        if(!ok)
        {
            std::printf(
                "FAIL %s %s %s: %s\n", e.name.c_str(), c.name, v.dump().c_str(), why.c_str());
            return 1;
        }
        std::vector<uint8_t> got(compact ? dstH.bytes.size() : dst.bytes);
        for(const auto& [off, hoff, len] : dstWin)
            HIP_OK(hipMemcpy(got.data() + hoff, dst.at(off), len, hipMemcpyDeviceToHost));
        if(rep == 0)
        {
            first = std::move(got);
        }
        else if(got != first)
        {
            std::printf(
                "FAIL %s %s %s: a relaunch differs\n", e.name.c_str(), c.name, v.dump().c_str());
            return 1;
        }
    }
    ++runs;
    dstH.bytes.assign(first.begin(), first.end());
    const double rel = winogradBound(dt, m), eps = storageEps(dt);
    int bad = 0;
    double worst = 0;
    for(int n = 0; n < c.n; ++n)
        for(int ch = 0; ch < outC; ++ch)
            for(int i = 0; i < outH; ++i)
                for(int j = 0; j < outW; ++j)
                {
                    const size_t o = ((size_t(n) * outC + ch) * outH + i) * outW + j;
                    const double got = dstH.get(at(hds, n, ch, i, j));
                    const double want = ref[o];
                    if(!std::isfinite(want))
                    {
                        // inf / -inf / NaN as PyTorch's sum gives it.
                        const bool same = std::isnan(want) ? std::isnan(got) : got == want;
                        if(!same && ++bad <= 3)
                            std::printf(
                                "  at n%d c%d h%d w%d: got %g want %g\n", n, ch, i, j, got, want);
                        continue;
                    }
                    // Fused: the residual's and the store's roundings on top, two units of the storage type.
                    const double tol = rel * scale[o] + 2.0 * eps * std::fabs(want) + 1e-6
                                       + (fused ? 4.0 * eps : 0.0);
                    const double err = std::fabs(got - want);
                    worst = std::max(worst, err / std::max(tol, 1e-30));
                    if(!(err <= tol) && ++bad <= 3)
                        std::printf("  at n%d c%d h%d w%d: got %g want %g tol %g\n",
                                    n,
                                    ch,
                                    i,
                                    j,
                                    got,
                                    want,
                                    tol);
                }
    if(bad > 0)
    {
        std::printf("FAIL %s %s%s%s %s: %d outputs off (worst %.2f x tol)\n",
                    e.name.c_str(),
                    c.name,
                    special ? " (non-finite)" : "",
                    fused ? " (fused)" : "",
                    v.dump().c_str(),
                    bad,
                    worst);
        return 1;
    }
    return 0;
}

std::vector<Case> cases()
{
    // name, fwd, n, c, k, g, h, w, stride, pre, post, flip, act, filt
    std::vector<Case> out;
    for(bool fwd : {true, false})
    {
        out.push_back(
            {"nchw-pad1", fwd, 2, 16, 24, 1, 14, 14, 1, 1, 1, false, Act::NCHW, Filt::KCRS});
        out.push_back(
            {"nchw-odd-pad0-flip", fwd, 1, 5, 7, 1, 11, 9, 1, 0, 0, true, Act::NCHW, Filt::KCRS});
        out.push_back(
            {"nchw-pad2-groups", fwd, 2, 12, 8, 4, 9, 10, 1, 2, 2, false, Act::NCHW, Filt::KRSC});
        out.push_back(
            {"nchw-asym", fwd, 1, 8, 8, 1, 13, 12, 1, 2, 0, false, Act::NCHW, Filt::VIEW});
        out.push_back(
            {"nhwc-pad1", fwd, 2, 16, 20, 1, 10, 15, 1, 1, 1, false, Act::NHWC, Filt::KRSC});
        out.push_back(
            {"nhwc-groups-flip", fwd, 1, 8, 12, 2, 7, 7, 1, 1, 1, true, Act::NHWC, Filt::KCRS});
        out.push_back({"view-pad1", fwd, 2, 6, 10, 1, 9, 8, 1, 1, 1, false, Act::VIEW, Filt::VIEW});
        // Rows interleaved by channel, right padding past the last row in memory (the row loads' end test).
        out.push_back(
            {"rows-pad1-2", fwd, 2, 8, 8, 1, 9, 10, 1, 1, 2, false, Act::ROWS, Filt::KCRS});
        out.push_back(
            {"rows-odd-groups", fwd, 1, 12, 8, 2, 7, 9, 1, 1, 2, false, Act::ROWS, Filt::KCRS});
        out.push_back(
            {"nchw-deep", fwd, 1, 96, 40, 1, 6, 6, 1, 1, 1, false, Act::NCHW, Filt::KCRS});
        out.push_back(
            {"nchw-s2-pad1", fwd, 2, 8, 12, 1, 14, 13, 2, 1, 1, false, Act::NCHW, Filt::KCRS});
        out.push_back(
            {"nchw-s2-pad0-flip", fwd, 1, 6, 8, 2, 11, 12, 2, 0, 0, true, Act::NCHW, Filt::KRSC});
        out.push_back(
            {"nhwc-s2-pad1", fwd, 2, 8, 8, 1, 9, 10, 2, 1, 1, false, Act::NHWC, Filt::KCRS});
        out.push_back(
            {"view-s2-asym", fwd, 1, 4, 6, 1, 12, 11, 2, 2, 1, false, Act::VIEW, Filt::KCRS});
    }
    return out;
}

/// The case for images past element 2^31 (the 64-bit image strides), forward and backward data.
std::vector<Case> largeCases()
{
    return {{"large-fwd", true, 2, 8, 8, 1, 10, 10, 1, 1, 1, false, Act::NCHW, Filt::KCRS},
            {"large-bwd", false, 2, 8, 8, 1, 10, 10, 1, 1, 1, false, Act::NCHW, Filt::KCRS}};
}

/// The input / output transforms a vector runs: engine (direction, dtype family, F(m,3)), dtype, variant, tile m and
/// (multipass) the transforms' layout. Its first vector runs every case under the emulator.
std::string transformClass(const std::string& engine, const nlohmann::json& v)
{
    return engine + "/" + v["dtype"].get<std::string>() + "/" + v["variant"].get<std::string>()
           + "/m" + std::to_string(v["m"].get<int>()) + "/" + v.value("layout", "");
}

/// The emulator's config class: every knob but the pure tile sizes (GEMM block, item and micro-tile extents); kw
/// only as one K wave group or several. Keeps atom (catom), llc slicing, pf, ccv, f16math, sb, bins and waves.
std::string emuClass(const std::string& engine, const nlohmann::json& v)
{
    nlohmann::json k = v;
    for(const char* tile : {"gemm_bm", "gemm_bn", "gemm_bk", "bk", "bt", "tm", "tn", "mt", "nt"})
        k.erase(tile);
    if(k.contains("kw"))
        k["kw"] = std::min(k["kw"].get<int>(), 2);
    return engine + "/" + k.dump();
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextOptions_t copts{};
    copts.structSize = sizeof copts;
    copts.workerPoolSize = std::max(2u, std::min(16u, std::thread::hardware_concurrency() / 2));
    jitkcContextCreate(&copts, &ctx);
    std::vector<Engine> engines;
    for(const auto& [name, dir] :
        std::vector<std::pair<std::string, std::string>>{{"conv_winograd_fwd", "fwd"},
                                                         {"conv_winograd_bwd", "bwd"},
                                                         {"conv_winograd_fwd_bf16", "fwd"},
                                                         {"conv_winograd_bwd_bf16", "bwd"},
                                                         {"conv_winograd_fwd_f43", "fwd"},
                                                         {"conv_winograd_bwd_f43", "bwd"}})
    {
        Engine e;
        e.name = name;
        e.dir = dir;
        e.desc = root + "/winograd/kernels/conv_winograd/" + name + ".jitkcd.json";
        jitkcDiag_t* d = nullptr;
        if(jitkcKernelLoadFile(ctx, e.desc.c_str(), &e.kern, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "load %s: %s\n", e.desc.c_str(), jitkcDiagMessage(d));
            return 1;
        }
        e.catalog = catalogOn(e.kern, e.desc, target);
        std::printf("%s on %s: %zu knob vectors\n", name.c_str(), target.c_str(), e.catalog.size());
        engines.push_back(std::move(e));
    }
    int failures = 0, runs = 0;
    const auto all = cases();
    const auto large = largeCases();
    for(const auto& e : engines)
    {
        // The vectors that run: all of them, or under the emulator the first of each class, which runs every
        // admitted case when it is the first of its transform class and its first admitted case otherwise.
        EmuSample sample;
        std::set<std::string> transforms;
        std::vector<std::pair<nlohmann::json, bool>> plan; // vector, every admitted case
        for(const auto& v : e.catalog)
        {
            if(sample.keep(emuClass(e.name, v)))
                plan.emplace_back(
                    v, transforms.insert(transformClass(e.name, v)).second || !emuCases());
        }
        // Past 2^31: the first nchw vector of each dtype with stride 1 (the 64-bit image strides).
        std::vector<nlohmann::json> bigVecs;
        std::set<std::string> doneLarge;
        for(const auto& v : e.catalog)
        {
            const std::string dt = v["dtype"];
            const std::string key = dt + "/" + v["variant"].get<std::string>();
            if(v["m"] == 3 || doneLarge.count(key) != 0 || v.value("layout", "nchw") != "nchw"
               || dt == "f32")
                continue;
            bigVecs.push_back(v);
            doneLarge.insert(key);
        }
        std::vector<std::string> vecs;
        std::set<std::string> listed;
        const auto addStages = [&](const nlohmann::json& v) {
            if(!listed.insert(v.dump()).second)
                return;
            const bool fz = v["variant"] != "multipass";
            for(const char* st : {"filter", "input", "main", "output"})
            {
                if(!fz || std::string(st) == "filter" || std::string(st) == "main")
                    vecs.push_back(stageVec(v, st));
            }
        };
        for(const auto& [v, every] : plan)
            addStages(v);
        for(const auto& v : bigVecs)
            addStages(v);
        const auto arts = compileAll(ctx, e.kern, target, vecs);
        // Fused (forward engines): the first vector of each transform class, its y stage with the fusion request
        // (one compile batch a dtype: the residual's type is the request's).
        std::map<std::string, jitkcArtifact_t*> fusedArts;
        std::set<std::string> fusedClasses, fusedVecs;
        if(e.dir == "fwd")
        {
            std::map<std::string, std::vector<std::string>> byDtype;
            for(const auto& [v, every] : plan)
            {
                if(fusedClasses.insert(transformClass(e.name, v)).second)
                {
                    fusedVecs.insert(v.dump());
                    byDtype[v["dtype"].get<std::string>()].push_back(stageVec(v, hookStage(v)));
                }
            }
            for(const auto& [dt, list] : byDtype)
            {
                const std::string request = fusedRequest(dt);
                for(auto& [k, a] : compileAll(ctx, e.kern, target, list, request.c_str()))
                    fusedArts[k] = a;
            }
        }
        for(const auto& [v, every] : plan)
        {
            int ran = 0;
            for(const auto& c : all)
            {
                if(!admits(v, e.dir, c, v["dtype"]))
                    continue;
                if(!every && ran > 0)
                    break;
                // f16 / bf16 at deep reductions: keep the run count bounded (every vector still runs several).
                failures += runOne(e, v, arts, c, 0, runs);
                // Its first admitted case again with non-finite inputs (PyTorch's NaN / Inf), and fused.
                if(ran == 0)
                {
                    failures += runOne(e, v, arts, c, 0, runs, true);
                    if(fusedVecs.count(v.dump()) != 0)
                    {
                        if(fusedArts.at(stageVec(v, hookStage(v))) == nullptr)
                        {
                            std::printf("FAIL %s %s: the fused stage did not compile\n",
                                        e.name.c_str(),
                                        v.dump().c_str());
                            ++failures;
                        }
                        else
                        {
                            failures += runOne(e, v, arts, c, 0, runs, false, &fusedArts);
                        }
                    }
                }
                ++ran;
            }
            if(ran == 0)
            {
                std::printf("FAIL %s: no case admits %s\n", e.name.c_str(), v.dump().c_str());
                ++failures;
            }
        }
        sample.report(e.name.c_str());
        for(const auto& v : bigVecs)
        {
            for(const auto& c : large)
            {
                if(c.fwd != (e.dir == "fwd"))
                    continue;
                const int64_t big = (int64_t{1} << 31) + 4096;
                const size_t need = size_t(big + 8 * 100) * 2 * 2 + (size_t{1} << 30);
                size_t freeB = 0, totalB = 0;
                HIP_OK(hipMemGetInfo(&freeB, &totalB));
                if(freeB < need)
                {
                    std::printf("skipped %s %s: needs %zu bytes\n", e.name.c_str(), c.name, need);
                    continue;
                }
                failures += runOne(e, v, arts, c, big, runs);
                std::printf("ran %s %s past 2^31\n", e.name.c_str(), c.name);
            }
        }
        for(auto& [k, a] : arts)
            if(a != nullptr)
                jitkcArtifactDestroy(a);
        for(auto& [k, a] : fusedArts)
            if(a != nullptr)
                jitkcArtifactDestroy(a);
    }
    for(auto& e : engines)
        jitkcKernelDestroy(e.kern);
    jitkcContextDestroy(ctx);
    std::printf("%d runs, %s\n", runs, failures != 0 ? "FAILED" : "ALL PASS");
    return failures != 0 ? 1 : 0;
}

} // namespace

int main(int argc, char** argv)
{
    return runTest(argc, argv);
}
