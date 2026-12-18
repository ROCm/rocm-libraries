// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_group_wrw (grouped backward weights) and its fixed-order reduce (conv_split_reduce) through the C API JIT,
// against an f64 CPU reference. For every case of the conv_group list and every dtype, every catalog tile (its
// hipdnn.catalog entries with the case's dtype and stride filled in) the target builds and the case admits runs at one
// split (the kernel writes dw itself) and at several (fp32 partials reduced in a fixed order), on channels-last or (cf)
// channels-first x and dy, into a K C T R S filter gradient (one case also into K T R S C). The output is poisoned
// first and compared whole; a second run must reproduce the bits. Past 2^31: x and dy hold images past element 2^31
// (zeros but for the last two, which carry data).
// TF32 sibling (conv_group_wrw_tf32): every fp32 case and its catalog (wide groups) on x and dy split into three bf16
// parts by conv_tf32_split (x [hi | hi' | lo], dy [hi | lo | hi'], image-outermost), the kernel reading them as three
// times the images, graded by the forward/backward-data TF32 siblings' tolerance row (about 2^-16 a product); it
// does not run past 2^31 (as theirs).
// Emulator (JITKC_TEST_CASES=emu): every case runs once on each config class (form, layout, wide output blocks;
// tile sizes collapse), at both split forms; each dtype and fma row segment (px) once a class; the past-2^31 case
// does not run (the dense layout makes every image emulated work).
// Environment: JITKC_K4_FILTER (substring of the case name), JITKC_WORKER_POOL (parallel compiles, default 8).
#include "conv_group_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <vector>

using namespace conv_common_test;
using namespace jitkc_test;
using namespace conv_group_test;

namespace
{

/// Emulator case selection over several class keys: a config runs when one of its keys is new. Real hardware runs
/// every config.
class EmuCover
{
public:
    bool wants(const std::vector<std::string>& keys) const
    {
        return !emuCases() || std::any_of(keys.begin(), keys.end(), [&](const std::string& k) {
            return taken_.count(k) == 0;
        });
    }
    bool keep(const std::vector<std::string>& keys)
    {
        ++seen_;
        if(!wants(keys))
        {
            return false;
        }
        taken_.insert(keys.begin(), keys.end());
        ++kept_;
        return true;
    }
    void report(const char* what) const
    {
        if(emuCases())
        {
            std::printf(
                "emulator cases (JITKC_TEST_CASES=emu): %s: %zu of %zu configs, one per class\n",
                what,
                kept_,
                seen_);
        }
    }

private:
    std::set<std::string> taken_;
    size_t seen_ = 0;
    size_t kept_ = 0;
};

/// Applicability on the host (no compile) for the problem values in `a`.
bool hostAdmits(jitkcKernel_t* k,
                const std::string& knobs,
                const std::string& target,
                const Args& a)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(k, &kn);
    jitkcDiag_t* d = nullptr;
    bool ok = jitkcKnobsSetJson(kn, knobs.c_str(), &d) == JITKC_STATUS_SUCCESS;
    jitkcArgs_t* args = Kernel::bind(a);
    ok = ok && jitkcKernelCheckArgs(k, kn, target.c_str(), args, &d) == JITKC_STATUS_SUCCESS;
    jitkcArgsDestroy(args);
    jitkcKnobsDestroy(kn);
    return ok;
}

/// A config's emulator class keys: the case on the config class and layout, and each dtype and fma row segment on
/// it.
std::vector<std::string> emuKeys(const std::vector<std::pair<std::string, std::string>>& e,
                                 const std::string& caseName,
                                 const std::string& dt,
                                 bool ktrsc,
                                 bool tf32)
{
    const int nbi = intKnob(e, "nbi");
    const std::string cls = getKnob(e, "form") + " cf" + std::to_string(intKnob(e, "cf"))
                            + (intKnob(e, "nbo") < nbi ? " nbo<nbi" : "") + (ktrsc ? " ktrsc" : "")
                            + (tf32 ? " tf32" : "");
    return {cls + " case " + caseName,
            cls + " dtype " + dt + " px" + std::to_string(intKnob(e, "px"))};
}

/// dw [K][cg][T][R][S] (logical) in f64: the cross-correlation gradient, reflected for convolution mode.
std::vector<double> refWrw(const Shape& s, const Host& x, const Host& dy)
{
    const int Z = s.z(), P = s.p(), Q = s.q(), cg = s.cg();
    std::vector<double> dw(static_cast<size_t>(s.c) * cg * s.t * s.r * s.s, 0.0);
    for(int n = 0; n < s.n; ++n)
        for(int k = 0; k < s.c; ++k)
            for(int z = 0; z < Z; ++z)
                for(int p = 0; p < P; ++p)
                    for(int q = 0; q < Q; ++q)
                    {
                        const double d = dy.v[at5(false, n, k, z, p, q, s.c, Z, P, Q)];
                        if(d == 0.0)
                            continue;
                        const int g = k / cg;
                        for(int c = 0; c < cg; ++c)
                            for(int t = 0; t < s.t; ++t)
                                for(int r = 0; r < s.r; ++r)
                                    for(int u = 0; u < s.s; ++u)
                                    {
                                        const int id = z * s.sd - s.pd + t,
                                                  ih = p * s.st - s.ph + r,
                                                  iw = q * s.st - s.pw + u;
                                        if(id < 0 || id >= s.d || ih < 0 || ih >= s.h || iw < 0
                                           || iw >= s.w)
                                            continue;
                                        const int ft = s.conv ? s.t - 1 - t : t,
                                                  fr = s.conv ? s.r - 1 - r : r,
                                                  fs = s.conv ? s.s - 1 - u : u;
                                        dw[(((static_cast<size_t>(k) * cg + c) * s.t + ft) * s.r
                                            + fr)
                                               * s.s
                                           + fs]
                                            += d
                                               * x.v[at5(false,
                                                         n,
                                                         g * cg + c,
                                                         id,
                                                         ih,
                                                         iw,
                                                         s.c,
                                                         s.d,
                                                         s.h,
                                                         s.w)];
                                    }
                    }
    return dw;
}

struct Kernels
{
    jitkcKernel_t* wrw = nullptr;
    jitkcKernel_t* wrwTf32 = nullptr;
    jitkcKernel_t* reduce = nullptr;
    jitkcKernel_t* split = nullptr;
};

std::string knobsFor(const std::vector<std::pair<std::string, std::string>>& e,
                     const Shape& s,
                     const std::string& dt)
{
    auto k = e;
    if(getKnob(e, "dtype").empty())
        k.emplace_back("dtype", "\"" + dt + "\"");
    k.emplace_back("stride", std::to_string(s.st));
    return jsonOf(k);
}

/// The reduce at the engine's split groups for `splits` (the original's k4WrwReduceGroups: the split count rounded up
/// to a power of two, at most 16).
std::string reduceKnobs(const std::string& dt, int splits)
{
    int groups = 1;
    while(groups < splits && groups < 16)
        groups *= 2;
    return "{\"otype\":\"" + dt + "\",\"groups\":" + std::to_string(groups)
           + ",\"blend\":false,\"depth\":4}";
}

/// dw element strides (k, c, t, r, s): packed K C T R S, or (ktrsc) K T R S C.
std::array<int64_t, 5> dwStrides(const Shape& s, bool ktrsc)
{
    const int64_t cg = s.cg(), taps = int64_t{s.t} * s.r * s.s;
    if(ktrsc)
        return {taps * cg, 1, int64_t{s.r} * s.s * cg, int64_t{s.s} * cg, cg};
    return {cg * taps, taps, int64_t{s.r} * s.s, s.s, 1};
}

/// The wrw kernel's integer arguments for a case at `splits` splits (`images`: the TF32 sibling's three parts, 3 N).
Args wrwInts(const Shape& s, bool ktrsc, int splits, int64_t images)
{
    const auto st = dwStrides(s, ktrsc);
    Args a;
    a.i("N", images)
        .i("C", s.c)
        .i("G", s.g)
        .i("ID", s.d)
        .i("IH", s.h)
        .i("IW", s.w)
        .i("OD", s.z())
        .i("OH", s.p())
        .i("OW", s.q());
    a.i("SD", s.sd)
        .i("PD", s.pd)
        .i("PH", s.ph)
        .i("PW", s.pw)
        .i("FT", s.t)
        .i("SPLITS", splits)
        .i("DIRECT", splits == 1 ? 1 : 0);
    a.i("REFLECT", s.conv ? 1 : 0)
        .i("sK", st[0])
        .i("sC", st[1])
        .i("sT", st[2])
        .i("sR", st[3])
        .i("sS", st[4]);
    return a;
}

/// Runs the wrw config at `splits` splits (1: direct) and returns its dw bytes; empty when declined.
std::vector<uint8_t> runOnce(Cache& cache,
                             const Kernels& ks,
                             const Compiled& main,
                             const Shape& s,
                             const std::string& dt,
                             const DevMem& dX,
                             const DevMem& dDy,
                             bool ktrsc,
                             int splits,
                             int64_t images,
                             bool& declined,
                             std::string& why)
{
    const size_t eb = elemBytes(dt);
    const int cg = s.cg();
    const int64_t taps = int64_t{s.t} * s.r * s.s;
    const int64_t partialElems = int64_t{s.c} * cg * taps;
    const auto st = dwStrides(s, ktrsc);
    const DevMem dDw(static_cast<size_t>(partialElems) * eb);
    const DevMem dPartial(static_cast<size_t>(splits > 1 ? splits : 1) * partialElems * 4);
    Args a = wrwInts(s, ktrsc, splits, images);
    a.ptr("x", dX.p).ptr("dy", dDy.p).ptr("partial", dPartial.p).ptr("dw", dDw.p);
    why = admits(main, a);
    if(!why.empty())
    {
        declined = true;
        return {};
    }
    HIP_OK(hipMemset(dDw.p, 0xff, dDw.bytes));
    if(!launch(main, a))
        return {};
    if(splits > 1)
    {
        const Compiled& reduce = cache.get(ks.reduce, reduceKnobs(dt, splits));
        if(reduce.art == nullptr)
        {
            why = "reduce compile: " + reduce.diag;
            return {};
        }
        Args r;
        r.ptr("partial", dPartial.p).ptr("y", dDw.p);
        r.i("e0", 1)
            .i("e1", s.c)
            .i("e2", cg)
            .i("e3", s.t)
            .i("e4", s.r)
            .i("e5", s.s)
            .i("slab", partialElems)
            .i("splits", splits);
        r.i("y_s0", 0)
            .i("y_s1", st[0])
            .i("y_s2", st[1])
            .i("y_s3", st[2])
            .i("y_s4", st[3])
            .i("y_s5", st[4]);
        r.f("alpha", 1.0).f("beta", 0.0);
        if(!launch(reduce, r, &why))
            return {};
    }
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> got(dDw.bytes);
    dDw.down(0, got.data(), got.size());
    return got;
}

struct Totals
{
    int runs = 0, failures = 0, declined = 0;
};

int compare(const std::vector<uint8_t>& got,
            const std::vector<double>& ref,
            const Shape& s,
            const std::string& dt,
            bool ktrsc,
            const std::string& what,
            bool tf32)
{
    const auto st = dwStrides(s, ktrsc);
    const int cg = s.cg();
    const int64_t red = int64_t{s.n} * s.z() * s.p() * s.q();
    int bad = 0;
    size_t i = 0;
    for(int k = 0; k < s.c; ++k)
        for(int c = 0; c < cg; ++c)
            for(int t = 0; t < s.t; ++t)
                for(int r = 0; r < s.r; ++r)
                    for(int u = 0; u < s.s; ++u, ++i)
                    {
                        const size_t at = static_cast<size_t>(k * st[0] + c * st[1] + t * st[2]
                                                              + r * st[3] + u * st[4]);
                        const double g = elemAt(got, at, dt);
                        const double eps = dt == "f32"   ? 1.1920929e-7
                                           : dt == "f16" ? 9.765625e-4
                                                         : 7.8125e-3;
                        // Three-bf16: about 2^-16 relative a product (the TF32 siblings' row).
                        const double tol = 2e-6 * static_cast<double>(red)
                                           + 2 * eps * (std::fabs(ref[i]) + 1e-3)
                                           + (tf32 ? 4e-5 * static_cast<double>(red) : 0.0);
                        if(!(std::fabs(g - ref[i]) <= tol))
                        {
                            if(bad < 3)
                                std::printf(
                                    "  mismatch %s k %d c %d tap %d,%d,%d got %.8g ref %.8g\n",
                                    what.c_str(),
                                    k,
                                    c,
                                    t,
                                    r,
                                    u,
                                    g,
                                    ref[i]);
                            ++bad;
                        }
                    }
    return bad;
}

int runConfig(Cache& cache,
              const Kernels& ks,
              const std::vector<std::pair<std::string, std::string>>& entry,
              const Shape& s,
              const std::string& dt,
              bool ktrsc,
              Totals& tot,
              EmuCover& emu,
              bool tf32 = false)
{
    if(tf32 && dt != "f32")
        return 0;
    const std::string knobs = knobsFor(entry, s, dt);
    if(getKnob(entry, "dtype").size() > 0 && getKnob(entry, "dtype") != "\"" + dt + "\"")
        return 0;
    jitkcKernel_t* const kernel = tf32 ? ks.wrwTf32 : ks.wrw;
    const int64_t images = tf32 ? int64_t{3} * s.n : s.n;
    const auto keys = emuKeys(entry, s.name, dt, ktrsc, tf32);
    if(emuCases())
    {
        // Compiles only what runs: the host applicability (the direct form), then a class not yet run.
        if(!hostAdmits(kernel, knobs, cache.target(), wrwInts(s, ktrsc, 1, images))
           || !emu.keep(keys))
            return 0;
    }
    const Compiled& main = cache.get(kernel, knobs);
    if(main.unsupported)
        return 0;
    if(main.art == nullptr)
    {
        std::printf("FAIL %s %s: compile: %s\n", s.name.c_str(), knobs.c_str(), main.diag.c_str());
        return 1;
    }
    const bool cf = intKnob(entry, "cf") == 1;
    const Host x = randomHost(static_cast<size_t>(s.n) * s.c * s.d * s.h * s.w, dt, 3);
    const Host dy = randomHost(static_cast<size_t>(s.n) * s.c * s.z() * s.p() * s.q(), dt, 5);
    const auto ref = refWrw(s, x, dy);
    const auto xb = toBytes(x, actOrder(!cf, s.n, s.c, s.d, s.h, s.w));
    const auto yb = toBytes(dy, actOrder(!cf, s.n, s.c, s.z(), s.p(), s.q()));
    const DevMem dX(xb.size()), dDy(yb.size());
    dX.up(0, xb.data(), xb.size());
    dDy.up(0, yb.data(), yb.size());
    // Three-bf16: x and dy split into their parts, each the case's N images (image-outermost).
    const int64_t xImage = int64_t{s.c} * s.d * s.h * s.w;
    const int64_t yImage = int64_t{s.c} * s.z() * s.p() * s.q();
    const DevMem dXs(tf32 ? static_cast<size_t>(images * xImage) * 2 : 1);
    const DevMem dYs(tf32 ? static_cast<size_t>(images * yImage) * 2 : 1);
    if(tf32)
    {
        const Compiled& split = cache.get(ks.split, "{}");
        Args a;
        a.ptr("a_src", dX.p).ptr("a_dst", dXs.p).ptr("b_src", dDy.p).ptr("b_dst", dYs.p);
        a.i("a_outer", 1).i("a_groups", 1).i("a_cg", s.n).i("a_inner", xImage).i("a_pattern", 24);
        a.i("b_outer", 1).i("b_groups", 1).i("b_cg", s.n).i("b_inner", yImage).i("b_pattern", 36);
        std::string why;
        if(split.art == nullptr || !launch(split, a, &why))
        {
            std::printf(
                "FAIL %s tf32 split: %s %s\n", s.name.c_str(), split.diag.c_str(), why.c_str());
            return 1;
        }
        HIP_OK(hipDeviceSynchronize());
    }
    const DevMem& xIn = tf32 ? dXs : dX;
    const DevMem& yIn = tf32 ? dYs : dDy;
    const int th = intKnob(entry, "th"), tw = intKnob(entry, "tw");
    const int64_t tiles = int64_t{s.n} * s.z() * cdiv(s.p(), th) * cdiv(s.q(), tw);
    int failures = 0;
    for(const int splits : {1, static_cast<int>(std::min<int64_t>(3, tiles))})
    {
        bool declined = false;
        std::string why;
        const std::string what = s.name + " " + dt + (tf32 ? " tf32 " : " ") + knobs + " splits "
                                 + std::to_string(splits) + (ktrsc ? " ktrsc" : "");
        const auto first
            = runOnce(cache, ks, main, s, dt, xIn, yIn, ktrsc, splits, images, declined, why);
        if(declined)
        {
            ++tot.declined;
            return failures;
        }
        if(first.empty())
        {
            std::printf("FAIL %s: %s\n", what.c_str(), why.c_str());
            ++failures;
            continue;
        }
        const auto second
            = runOnce(cache, ks, main, s, dt, xIn, yIn, ktrsc, splits, images, declined, why);
        if(second != first)
        {
            std::printf("FAIL %s: a second run differs\n", what.c_str());
            ++failures;
            continue;
        }
        const int bad = compare(first, ref, s, dt, ktrsc, what, tf32);
        ++tot.runs;
        if(bad != 0)
        {
            std::printf("FAIL %s: %d mismatches\n", what.c_str(), bad);
            ++failures;
        }
        if(splits == 1 && tiles == 1)
            break;
    }
    return failures;
}

/// x and dy hold images past element 2^31: zeros but for the last two images; dw depends on those only.
int runLarge(Cache& cache, const Kernels& ks, Totals& tot)
{
    struct Big
    {
        const char* name;
        std::string dt;
        std::string tile;
        int c, g;
    };
    const std::vector<Big> bigs{
        {"mma",
         "f16",
         R"({"form":"mma","th":4,"tw":16,"cb":1,"cf":0,"nbi":0,"nbo":0,"cg":0,"px":0})",
         64,
         16},
        {"mma-cf",
         "bf16",
         R"({"form":"mma","th":4,"tw":16,"cb":2,"cf":1,"nbi":0,"nbo":0,"cg":0,"px":0})",
         64,
         16},
        {"wide",
         "f16",
         R"({"form":"wide","th":4,"tw":16,"cb":0,"cf":0,"nbi":2,"nbo":2,"cg":0,"px":0})",
         64,
         2},
        {"fma",
         "f32",
         R"({"form":"fma","th":4,"tw":16,"cb":1,"cf":0,"nbi":0,"nbo":0,"cg":4,"px":4})",
         64,
         16},
    };
    int failures = 0;
    for(const auto& b : bigs)
    {
        Shape s = dense(std::string("Past2G-") + b.name, b.c, b.g, {16, 16}, 1, 1);
        const int64_t perImage = int64_t{s.c} * s.h * s.w;
        s.n = static_cast<int>((int64_t{1} << 31) / perImage + 2);
        const size_t eb = elemBytes(b.dt);
        const size_t bytes = static_cast<size_t>(s.n) * perImage * eb;
        if(!deviceHas(2 * bytes))
        {
            std::printf("skipped %s: needs %.1f GiB\n", s.name.c_str(), 2.0 * bytes / (1u << 30));
            continue;
        }
        std::vector<std::pair<std::string, std::string>> entry;
        {
            std::string t = b.tile.substr(1, b.tile.size() - 2);
            std::stringstream ss(t);
            std::string item;
            while(std::getline(ss, item, ','))
            {
                const auto colon = item.find(':');
                std::string key = item.substr(0, colon);
                key.erase(std::remove(key.begin(), key.end(), '"'), key.end());
                entry.emplace_back(key, item.substr(colon + 1));
            }
        }
        const Compiled& main = cache.get(ks.wrw, knobsFor(entry, s, b.dt));
        if(main.unsupported)
        {
            std::printf("skipped %s: %s\n", s.name.c_str(), main.diag.c_str());
            continue;
        }
        if(main.art == nullptr)
        {
            std::printf("FAIL %s compile: %s\n", s.name.c_str(), main.diag.c_str());
            ++failures;
            continue;
        }
        const bool cf = intKnob(entry, "cf") == 1;
        Shape tail = s;
        tail.n = 2;
        const Host x = randomHost(static_cast<size_t>(2) * perImage, b.dt, 3);
        const Host dy = randomHost(static_cast<size_t>(2) * perImage, b.dt, 5);
        const auto ref = refWrw(tail, x, dy);
        const auto xb = toBytes(x, actOrder(!cf, 2, s.c, 1, s.h, s.w));
        const auto yb = toBytes(dy, actOrder(!cf, 2, s.c, 1, s.h, s.w));
        const DevMem dX(bytes), dDy(bytes);
        HIP_OK(hipMemset(dX.p, 0, bytes));
        HIP_OK(hipMemset(dDy.p, 0, bytes));
        const size_t tailAt = (static_cast<size_t>(s.n) - 2) * perImage * eb;
        dX.up(tailAt, xb.data(), xb.size());
        dDy.up(tailAt, yb.data(), yb.size());
        bool declined = false;
        std::string why;
        const auto got = runOnce(cache, ks, main, s, b.dt, dX, dDy, false, 64, s.n, declined, why);
        if(declined || got.empty())
        {
            std::printf("FAIL %s: %s\n",
                        s.name.c_str(),
                        declined ? ("declined: " + why).c_str() : why.c_str());
            ++failures;
            continue;
        }
        // The reduction runs over every image: tolerance for the last two (zeros elsewhere add nothing).
        const int bad = compare(got, ref, tail, b.dt, false, s.name, false);
        ++tot.runs;
        std::printf("%s %s (N %d, %.2f GiB a tensor, last image at element %lld)\n",
                    bad ? "FAIL" : "PASS",
                    s.name.c_str(),
                    s.n,
                    static_cast<double>(bytes) / (1u << 30),
                    static_cast<long long>((static_cast<int64_t>(s.n) - 1) * perImage));
        failures += bad != 0;
    }
    return failures;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx942";
    const char* filter = std::getenv("JITKC_K4_FILTER");
    jitkcContextOptions_t opts{};
    opts.structSize = sizeof(opts);
    const char* pool = std::getenv("JITKC_WORKER_POOL");
    opts.workerPoolSize = pool != nullptr ? static_cast<uint32_t>(std::atoi(pool)) : 8;
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(&opts, &ctx);
    Kernels ks;
    ks.wrw = loadKernel(ctx, root + "/group/kernels/conv_group_wrw/conv_group_wrw.jitkcd.json");
    ks.wrwTf32
        = loadKernel(ctx, root + "/group/kernels/conv_group_wrw/conv_group_wrw_tf32.jitkcd.json");
    ks.reduce = loadKernel(ctx, descriptorPath(root, "conv_split_reduce"));
    ks.split = loadKernel(ctx, descriptorPath(root, "conv_tf32_split"));
    if(ks.wrw == nullptr || ks.wrwTf32 == nullptr || ks.reduce == nullptr || ks.split == nullptr)
        return 1;
    const auto cat = catalogOf(root + "/group/kernels/conv_group_wrw/conv_group_wrw.jitkcd.json");
    const auto catTf32
        = catalogOf(root + "/group/kernels/conv_group_wrw/conv_group_wrw_tf32.jitkcd.json");
    std::printf("catalog entries: %zu, TF32 %zu\n", cat.size(), catTf32.size());
    if(cat.empty() || catTf32.empty())
        return 1;
    Cache cache(ctx, target);
    const std::vector<std::string> dts{"f32", "f16", "bf16"};
    // Compile everything the cases ask for, in parallel (the emulator compiles its class representatives as they
    // run).
    for(const auto& s : cases())
    {
        if(emuCases() || (filter != nullptr && s.name.find(filter) == std::string::npos))
            continue;
        for(const auto& dt : dts)
            for(const auto& e : cat)
                cache.want(ks.wrw, knobsFor(e, s, dt));
        for(const auto& e : catTf32)
            cache.want(ks.wrwTf32, knobsFor(e, s, "f32"));
    }
    cache.want(ks.split, "{}");
    for(const auto& dt : dts)
        for(const int splits : {2, 3})
            cache.want(ks.reduce, reduceKnobs(dt, splits));
    cache.compileAll();
    Totals tot;
    EmuCover emu;
    int failures = 0;
    for(const auto& s : cases())
    {
        if(filter != nullptr && s.name.find(filter) == std::string::npos)
            continue;
        for(const auto& dt : dts)
        {
            const int before = tot.runs;
            for(const auto& e : cat)
                failures += runConfig(cache, ks, e, s, dt, false, tot, emu);
            std::printf("%s wrw %s: %d runs\n", s.name.c_str(), dt.c_str(), tot.runs - before);
            std::fflush(stdout);
        }
        const int before = tot.runs;
        for(const auto& e : catTf32)
            failures += runConfig(cache, ks, e, s, "f32", false, tot, emu, true);
        std::printf("%s wrw tf32: %d runs\n", s.name.c_str(), tot.runs - before);
        std::fflush(stdout);
    }
    // One case into a K T R S C filter gradient.
    if(filter == nullptr)
    {
        const auto s = cases().front();
        for(const auto& e : cat)
            failures += runConfig(cache, ks, e, s, "f16", true, tot, emu);
        // The TF32 sibling on a wide-group case.
        for(const auto& w : cases())
        {
            if(w.name == "Groups32")
            {
                for(const auto& e : catTf32)
                    failures += runConfig(cache, ks, e, w, "f32", true, tot, emu, true);
            }
        }
    }
    emu.report("conv_group_wrw");
    if(emuCases())
        std::printf(
            "Past2G: not run on the emulator (2^31 dense elements, every image emulated)\n");
    else if(filter == nullptr || std::string("Past2G").find(filter) != std::string::npos)
        failures += runLarge(cache, ks, tot);
    std::printf("%s: %d runs, %d failures, %d declined by applicability\n",
                failures == 0 ? "ALL PASS" : "FAILED",
                tot.runs,
                failures,
                tot.declined);
    if(tot.runs == 0)
    {
        std::printf("FAIL: no config ran\n");
        return 1;
    }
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
