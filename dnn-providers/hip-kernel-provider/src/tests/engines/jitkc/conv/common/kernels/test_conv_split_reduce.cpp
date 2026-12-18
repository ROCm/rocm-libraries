// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_split_reduce: the fixed-order reduce of f32 partial slabs, through the C API JIT, for every output type
// (f32, f16, bf16), the split associations (groups 1 and 4 everywhere; 2, 8 and 16, the grouped wrw reduce's, on
// f16 and bf16) and blend off and on. Two oracles per case:
//   - bit for bit: a host emulation of the documented order in f32 (G = 1: splits in order from +0; G > 1: group j
//     sums splits j, j + G, ... from +0, then ((g0 + g1) + g2) + ... in group order), then alpha *,
//     fmaf(beta, y, .), the epilogue chain, one rounding. Any other association or rounding fails it;
//   - the f64 sum within the policy tolerance (class dot, n = splits).
// Cases: packed flat outputs (vector form), one split, no splits, many splits, element form (innermost not a
// multiple of 4, padded slabs), a backward-weights layout (partials [g][tap][k][c] into dw K C T R S, with and
// without reflected taps), a strided output view, blend (alpha 0.75, beta 0.5) and a fused epilogue (per-channel
// bias, then relu). The output is poisoned first and compared whole; a second launch must reproduce the bits.
// Past 2^31: split 1's slab starts at element 2^31 + 64 and output row 1 at element 2^31 + 256 (when the device has
// the memory). Split-loop depths 1, 2 and 8 run the packed cases once.
#include "common/error_budget.h"
#include "conv_common_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

using namespace conv_common_test;
using namespace jitkc_test;

namespace
{

using A6 = std::array<int64_t, 6>;

struct Case
{
    const char* name;
    A6 e;
    int64_t splits;
    A6 ys; // y strides
    int64_t slabPad = 0; // slab = elements + slabPad
    int64_t yOrigin = 0; // y element of index 0 (reflected taps point at the last tap)
    int64_t ySpan = 0; // y buffer elements (0: from the strides)

    int64_t elements() const
    {
        int64_t n = 1;
        for(const int64_t v : e)
        {
            n *= v;
        }
        return n;
    }
    int64_t slab() const
    {
        return elements() + slabPad;
    }
};

A6 packed(const A6& e)
{
    A6 s{};
    int64_t run = 1;
    for(int k = 5; k >= 0; --k)
    {
        s[static_cast<size_t>(k)] = run;
        run *= e[static_cast<size_t>(k)];
    }
    return s;
}

struct Combo
{
    std::string otype;
    int groups;
    bool blend;
    int depth;
    bool fused;
    std::string knobs() const
    {
        return std::string(R"({"otype":")") + otype + R"(","groups":)" + std::to_string(groups)
               + R"(,"blend":)" + (blend ? "true" : "false") + R"(,"depth":)"
               + std::to_string(depth) + "}";
    }
};

constexpr const char* FUSION = R"({"schema": "jitkc.fusion/v0",
 "params": [{"name": "bias", "type": "ptr<f32,global>", "readonly": true}],
 "hooks": {"y": [{"op": "add", "rhs": {"param": "bias", "index": ["i5"]}}, {"op": "relu"}]}})";

float bitsToFloat(const uint8_t* p, const std::string& t)
{
    if(t == "f32")
    {
        float v;
        std::memcpy(&v, p, 4);
        return v;
    }
    uint16_t b;
    std::memcpy(&b, p, 2);
    return fromBits(b, t);
}

void floatToBits(float v, uint8_t* p, const std::string& t)
{
    if(t == "f32")
    {
        std::memcpy(p, &v, 4);
        return;
    }
    const uint16_t b = toBits(v, t);
    std::memcpy(p, &b, 2);
}

/// The sum of one element's partials in the kernel's order (f32), and in f64.
float orderedSum(
    const std::vector<float>& p, int64_t slab, int64_t splits, int64_t f, int groups, double& exact)
{
    exact = 0;
    for(int64_t z = 0; z < splits; ++z)
    {
        exact += static_cast<double>(p[static_cast<size_t>(z * slab + f)]);
    }
    std::array<float, 16> acc{}; // one sum a split group, each from +0
    for(int64_t j = 0; j < groups; ++j)
    {
        for(int64_t z = j; z < splits; z += groups)
        {
            acc[static_cast<size_t>(j)]
                = acc[static_cast<size_t>(j)] + p[static_cast<size_t>(z * slab + f)];
        }
    }
    float s = acc[0];
    for(int j = 1; j < groups; ++j)
    {
        s = s + acc[static_cast<size_t>(j)];
    }
    return s;
}

/// Calls f(i) for every index i < e, the last axis fastest.
template <typename F>
void forEach(const A6& e, F&& f)
{
    for(int64_t k = 0; k < 6; ++k)
    {
        if(e[static_cast<size_t>(k)] == 0)
        {
            return;
        }
    }
    A6 i{};
    while(true)
    {
        f(i);
        size_t k = 6;
        while(k > 0)
        {
            --k;
            if(++i[k] < e[k])
            {
                break;
            }
            i[k] = 0;
            if(k == 0)
            {
                return;
            }
        }
    }
}

int64_t dot(const A6& i, const A6& s)
{
    int64_t o = 0;
    for(size_t k = 0; k < 6; ++k)
    {
        o += i[k] * s[k];
    }
    return o;
}

Args argsFor(
    const Case& c, const void* partial, const void* y, double alpha, double beta, const void* bias)
{
    Args a;
    a.ptr("partial", partial).ptr("y", y);
    for(size_t k = 0; k < 6; ++k)
    {
        a.i("e" + std::to_string(k), c.e[k]);
        a.i("y_s" + std::to_string(k), c.ys[k]);
    }
    a.i("slab", c.slab()).i("splits", c.splits).f("alpha", alpha).f("beta", beta);
    if(bias != nullptr)
    {
        a.ptr("bias", bias);
    }
    return a;
}

std::vector<Case> cases()
{
    std::vector<Case> v;
    const A6 flat{1, 1, 1, 1, 1, 1000};
    v.push_back({.name = "packed, 5 splits", .e = flat, .splits = 5, .ys = packed(flat)});
    v.push_back({.name = "packed, 1 split", .e = flat, .splits = 1, .ys = packed(flat)});
    v.push_back({.name = "packed, 0 splits", .e = flat, .splits = 0, .ys = packed(flat)});
    const A6 small{1, 1, 1, 1, 4, 16};
    v.push_back({.name = "packed, 37 splits", .e = small, .splits = 37, .ys = packed(small)});
    const A6 odd{1, 1, 1, 1, 3, 30};
    v.push_back({.name = "element form (innermost 30), 6 splits",
                 .e = odd,
                 .splits = 6,
                 .ys = packed(odd)});
    {
        Case c{.name = "element form (slab not a multiple of 4)",
               .e = flat,
               .splits = 3,
               .ys = packed(flat)};
        c.slabPad = 3;
        v.push_back(c);
    }
    {
        // partials [g][tap][k][c] (the wrw kernels' order) into dw K C T R S: wk = cg taps, wc = taps, wtap = 1
        const int64_t g = 2;
        const int64_t taps = 9;
        const int64_t kg = 3;
        const int64_t cg = 8;
        const int64_t wk = cg * taps;
        const A6 e{1, 1, g, taps, kg, cg};
        const Case c{.name = "wrw partials -> dw KCRS",
                     .e = e,
                     .splits = 7,
                     .ys = {0, 0, kg * wk, 1, wk, taps}};
        v.push_back(c);
        Case f{.name = "wrw partials -> dw KCRS, reflected taps",
               .e = e,
               .splits = 7,
               .ys = {0, 0, kg * wk, -1, wk, taps}};
        f.yOrigin = taps - 1;
        f.ySpan = g * kg * wk;
        v.push_back(f);
    }
    {
        // The grouped wrw kernel's partials [k][c][t][r][s] (rows of the filter's 3 columns) into dw K R S C/g;
        // 19 splits leave the split groups uneven at every G.
        const int64_t k = 8;
        const int64_t cg = 4;
        const A6 e{1, k, cg, 1, 3, 3};
        v.push_back({.name = "grouped wrw partials -> dw KRSC, 19 splits",
                     .e = e,
                     .splits = 19,
                     .ys = {0, 9 * cg, 1, 0, 3 * cg, cg}});
    }
    {
        const A6 e{1, 1, 1, 2, 5, 12};
        v.push_back(
            {.name = "strided output view", .e = e, .splits = 4, .ys = {0, 0, 0, 200, 40, 3}});
    }
    return v;
}

struct Result
{
    size_t wrongBits = 0;
    double err = 0;
    bool repeat = true;
};

int runCase(const Kernel& k, const Combo& cb, const Case& c, const std::string& desc)
{
    const std::string& ot = cb.otype;
    const size_t ob = elemBytes(ot);
    const int64_t elems = c.elements();
    const int64_t slab = c.slab();
    const int64_t pElems = std::max<int64_t>(1, c.splits * slab);
    std::vector<float> p(static_cast<size_t>(pElems));
    {
        std::vector<uint8_t> raw(p.size() * 4);
        randomFill(raw, "f32", 31);
        std::memcpy(p.data(), raw.data(), raw.size());
    }
    int64_t ySpan = c.ySpan;
    if(ySpan == 0)
    {
        ySpan = 1;
        for(size_t d = 0; d < 6; ++d)
        {
            ySpan += (c.e[d] - 1) * c.ys[d];
        }
    }
    std::vector<uint8_t> y0(static_cast<size_t>(ySpan) * ob);
    if(cb.blend)
    {
        randomFill(y0, ot, 37);
    }
    else
    {
        std::ranges::fill(y0, 0x7f);
    }
    std::vector<float> bias(static_cast<size_t>(c.e[5]));
    for(size_t i = 0; i < bias.size(); ++i)
    {
        bias[i] = 0.25f * static_cast<float>(i % 7) - 0.75f;
    }
    const double alpha = cb.blend ? 0.75 : 1.0;
    const double beta = cb.blend ? 0.5 : 0.0;

    // Host emulation of the kernel's order, and the f64 reference.
    std::vector<uint8_t> want = y0;
    double err = 0;
    forEach(c.e, [&](const A6& i) {
        const int64_t f
            = (((((i[0] * c.e[1] + i[1]) * c.e[2] + i[2]) * c.e[3] + i[3]) * c.e[4] + i[4])
               * c.e[5])
              + i[5];
        double exact = 0;
        const float s = orderedSum(p, slab, c.splits, f, cb.groups, exact);
        uint8_t* yp = &want[static_cast<size_t>(c.yOrigin + dot(i, c.ys)) * ob];
        float v = static_cast<float>(alpha) * s;
        double ref = alpha * exact;
        if(cb.blend)
        {
            const float old = bitsToFloat(yp, ot);
            v = std::fmaf(static_cast<float>(beta), old, v);
            ref += beta * static_cast<double>(old);
        }
        if(cb.fused)
        {
            v = v + bias[static_cast<size_t>(i[5])];
            v = v <= 0.0f ? 0.0f : v;
            ref += static_cast<double>(bias[static_cast<size_t>(i[5])]);
            ref = ref <= 0.0 ? 0.0 : ref;
        }
        floatToBits(v, yp, ot);
        const auto got = static_cast<double>(bitsToFloat(yp, ot));
        err = std::max(err, std::fabs(got - ref) / std::max(1.0, std::fabs(ref)));
    });

    const DevMem dp(static_cast<size_t>(pElems) * 4);
    const DevMem dy(y0.size());
    const DevMem db(bias.size() * 4);
    dp.up(0, p.data(), static_cast<size_t>(pElems) * 4);
    dy.up(0, y0.data(), y0.size());
    db.up(0, bias.data(), bias.size() * 4);
    const Args a = argsFor(c,
                           dp.p,
                           dy.at(static_cast<size_t>(c.yOrigin) * ob),
                           alpha,
                           beta,
                           cb.fused ? db.p : nullptr);
    if(!k.run(a))
    {
        std::printf("reduce %-62s %-42s FAIL (check / launch)\n", k.what.c_str(), c.name);
        return 1;
    }
    std::vector<uint8_t> got(y0.size());
    dy.down(0, got.data(), got.size());
    // Blend reads y: the relaunch starts from the same y.
    dy.up(0, y0.data(), y0.size());
    k.run(a);
    std::vector<uint8_t> again(y0.size());
    dy.down(0, again.data(), again.size());
    size_t bad = 0;
    for(size_t i = 0; i < got.size(); i += ob)
    {
        bad += std::memcmp(&got[i], &want[i], ob) != 0 ? 1 : 0;
    }
    const bool repeat = again == got;
    const double tol
        = policy::tolerance(desc, "dot", ot, static_cast<long>(std::max<int64_t>(1, c.splits)));
    const bool ok = bad == 0 && repeat && policy::ErrorBudget(tol).ok(err);
    std::printf("reduce %-62s %-42s %zu wrong bits, f64 err %.2e %s%s\n",
                (k.what + (cb.fused ? " fused" : "")).c_str(),
                c.name,
                bad,
                err,
                repeat ? "" : "NOT REPEATABLE ",
                ok ? "PASS" : "FAIL");
    (void)elems;
    return ok ? 0 : 1;
}

/// Split 1's slab starts at element 2^31 + 64 and output row 1 at element 2^31 + 256; only the touched windows
/// are moved. Two splits of two rows of 256 elements.
int runLargeOffsets(const Kernel& k, const std::string& ot)
{
    const size_t ob = elemBytes(ot);
    const int64_t slab = (int64_t{1} << 31) + 64;
    const int64_t yRow = (int64_t{1} << 31) + 256;
    Case c{.name = "slab and output row past 2^31",
           .e = {1, 1, 1, 1, 2, 256},
           .splits = 2,
           .ys = {0, 0, 0, 0, yRow, 1}};
    c.slabPad = slab - c.elements();
    const size_t pBytes = static_cast<size_t>(slab + 512) * 4;
    const size_t yBytes = static_cast<size_t>(yRow + 256) * ob;
    if(!deviceHas(pBytes + yBytes))
    {
        std::printf("reduce %-62s %-42s skipped (device memory)\n", k.what.c_str(), c.name);
        return 0;
    }
    const DevMem dp(pBytes);
    const DevMem dy(yBytes);
    std::vector<uint8_t> raw(size_t{2} * 512 * 4);
    randomFill(raw, "f32", 41);
    std::vector<float> p(1024);
    std::memcpy(p.data(), raw.data(), raw.size());
    dp.up(0, p.data(), size_t{512} * 4);
    dp.up(static_cast<size_t>(slab) * 4, p.data() + 512, size_t{512} * 4);
    HIP_OK(hipMemset(dy.at(0), 0x7f, 256 * ob));
    HIP_OK(hipMemset(dy.at(static_cast<size_t>(yRow) * ob), 0x7f, 256 * ob));
    const bool ran = k.run(argsFor(c, dp.p, dy.p, 1.0, 0.0, nullptr));
    std::vector<uint8_t> got(512 * ob);
    dy.down(0, got.data(), 256 * ob);
    dy.down(static_cast<size_t>(yRow) * ob, got.data() + 256 * ob, 256 * ob);
    size_t bad = 0;
    for(size_t i = 0; i < 512; ++i)
    {
        std::array<uint8_t, 4> w{};
        floatToBits(0.0f + p[i] + p[512 + i], w.data(), ot);
        bad += std::memcmp(&got[i * ob], w.data(), ob) != 0 ? 1 : 0;
    }
    const bool ok = ran && bad == 0;
    std::printf("reduce %-62s %-42s %zu wrong bits %s\n",
                k.what.c_str(),
                c.name,
                bad,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    const std::string desc = descriptorPath(root, "conv_split_reduce");
    jitkcKernel_t* kern = loadKernel(ctx, desc);
    if(kern == nullptr)
    {
        return 1;
    }
    std::vector<Combo> combos;
    for(const std::string ot : {"f32", "f16", "bf16"})
    {
        for(const int g : {1, 4})
        {
            for(const bool blend : {false, true})
            {
                combos.push_back(
                    {.otype = ot, .groups = g, .blend = blend, .depth = 4, .fused = false});
            }
        }
        combos.push_back({.otype = ot, .groups = 1, .blend = true, .depth = 4, .fused = true});
        combos.push_back({.otype = ot, .groups = 4, .blend = false, .depth = 4, .fused = true});
    }
    // The grouped wrw reduce's other split groups (the split count rounded up to a power of two, at most 16).
    for(const int g : {2, 8, 16})
    {
        combos.push_back({.otype = "f16", .groups = g, .blend = false, .depth = 4, .fused = false});
    }
    combos.push_back({.otype = "bf16", .groups = 16, .blend = true, .depth = 2, .fused = false});
    for(const int depth : {1, 2, 8})
    {
        combos.push_back(
            {.otype = "f32", .groups = 1, .blend = false, .depth = depth, .fused = false});
        combos.push_back(
            {.otype = "bf16", .groups = 4, .blend = true, .depth = depth, .fused = false});
    }
    int failures = 0;
    int runs = 0;
    for(const Combo& cb : combos)
    {
        const Kernel k(ctx, kern, cb.knobs(), target, cb.fused ? FUSION : nullptr);
        if(k.art == nullptr)
        {
            ++failures;
            continue;
        }
        for(const Case& c : cases())
        {
            failures += runCase(k, cb, c, desc);
            ++runs;
        }
        if(cb.depth == 4 && !cb.fused && !cb.blend)
        {
            failures += runLargeOffsets(k, cb.otype);
            ++runs;
        }
    }
    // A slab shorter than the logical tensor is refused by the facts.
    {
        const Kernel k(
            ctx,
            kern,
            Combo{.otype = "f32", .groups = 1, .blend = false, .depth = 4, .fused = false}.knobs(),
            target);
        Case bad{.name = "", .e = {1, 1, 1, 1, 1, 64}, .splits = 2, .ys = {0, 0, 0, 0, 0, 1}};
        bad.slabPad = -1;
        const bool refused
            = k.art != nullptr && !k.check(argsFor(bad, nullptr, nullptr, 1, 0, nullptr)).empty();
        std::printf(
            "reduce %-62s %-42s %s\n", "", "slab < elements refused", refused ? "PASS" : "FAIL");
        failures += refused ? 0 : 1;
        ++runs;
    }
    std::printf("%d runs, %d failures\n", runs, failures);
    jitkcKernelDestroy(kern);
    jitkcContextDestroy(ctx);
    return failures == 0 ? 0 : 1;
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
        return 1;
    }
}
