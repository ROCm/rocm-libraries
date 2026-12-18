// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_group (fwd, bwd) and conv_group_expand through the C API JIT, against an f64 CPU reference.
// For every case (the hip kernel provider's TestGpuConvGroup device list: groups of 2, 4, 8, 16 channels and wide
// groups of 24, 32, 48, 56; stride 1 and 2; asymmetric and no padding; convolution mode; 2-D and 3-D; depth
// stride; a one-row dx) and every dtype, every catalog tile of the descriptor (its hipdnn.catalog entries, the
// case's filter and stride classes filled in) that the target builds and the case admits runs: the expansion of
// each stride phase's filter, then the gathers (one per phase, or one per depth phase phase-fused). Configs with
// cf 1 read and write channels-first data, the others channels-last, as the engine hands them over. The output is
// poisoned (NaN bits) first and compared whole; a second launch must reproduce the bits.
// Past 2^31: a case whose images reach past element 2^31 of the gathered tensor and of the output runs one config
// of each form and layout (the device must have the memory); the last images are checked against the reference.
// Emulator (JITKC_TEST_CASES=emu): every case runs once on each config class (form, layout, phase fusion, wide /
// rows-wide blocks, rows in flight, TF32 sibling; tile sizes collapse), each dtype once a class; the past-2^31 case
// does not run (the dense layout makes every image emulated work).
// Fused forward: on a few cases (narrow and wide groups, 3-D) the first admitted config of each form and layout, and
// each TF32 one, runs with a fused epilogue at the gather's hook y (i64 coordinates): a per-channel bias, a
// per-element residual at (n, k, z, p, q) through stride params, a clipped leaky relu and + 1, against the reference
// through the same chain.
// Environment: JITKC_K4_FILTER (substring of the case name), JITKC_WORKER_POOL (parallel compiles, default 8).
#include "common/error_budget.h"
#include "conv_group_test.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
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

/// A config's emulator class keys: the case on the config class and layout, and each dtype on it.
std::vector<std::string> emuKeys(const std::vector<std::pair<std::string, std::string>>& e,
                                 bool fwd,
                                 const std::string& caseName,
                                 const std::string& dt,
                                 bool tf32,
                                 bool special)
{
    const int nbi = intKnob(e, "nbi");
    const std::string cls
        = std::string(fwd ? "fwd" : "bwd") + " " + getKnob(e, "form") + " cf"
          + std::to_string(intKnob(e, "cf")) + " pf" + std::to_string(intKnob(e, "pf"))
          + (nbi > 0 ? " blocks" : "") + (intKnob(e, "nbo") < nbi ? " nbo<nbi" : "") + " rs"
          + std::to_string(intKnob(e, "rs")) + (tf32 ? " tf32" : "") + (special ? " inf" : "");
    return {cls + " case " + caseName + (special ? " " + dt : ""), cls + " dtype " + dt};
}

/// One axis of a backward-data stride phase (the original's phaseAxis): dx[st j + p] = sum over the compact taps
/// q < ceil(F / st) of dy[j + dmin + q] w[p + pad - st (dmin + q)], taps past the filter zero.
struct Axis
{
    int out = 0, pad = 0, tapBase = 0;
};
Axis phaseAxis(int in, int pad, int filter, int st, int p)
{
    const auto ceilDiv = [](int a, int b) { return a >= 0 ? (a + b - 1) / b : -((-a) / b); };
    const int dmin = ceilDiv(p + pad - filter + 1, st);
    return {cdiv(in - p, st), -dmin, p + pad - st * dmin};
}

struct Phase
{
    int pt, pr, pc;
    Axis d, h, w;
};

std::vector<Phase> phasesOf(const Shape& s)
{
    std::vector<Phase> v;
    for(int pt = 0; pt < s.sd; ++pt)
        for(int pr = 0; pr < s.st; ++pr)
            for(int pc = 0; pc < s.st; ++pc)
            {
                Phase p{pt,
                        pr,
                        pc,
                        phaseAxis(s.d, s.pd, s.t, s.sd, pt),
                        phaseAxis(s.h, s.ph, s.r, s.st, pr),
                        phaseAxis(s.w, s.pw, s.s, s.st, pc)};
                if(p.d.out >= 1 && p.h.out >= 1 && p.w.out >= 1)
                    v.push_back(p);
            }
    return v;
}

/// Backward data: one bit a live compact tap of `count` phases from `first` (bit q x taps + (td RC + tr) SC + ts),
/// as the plan computes it; dead taps (past the filter) are skipped by the kernel.
int liveTaps(const Shape& s, const std::vector<Phase>& phases, size_t first, size_t count)
{
    const int tc = cdiv(s.t, s.sd), rc = cdiv(s.r, s.st), sc = cdiv(s.s, s.st);
    const auto reaches
        = [](int base, int st, int k, int f) { return base - st * k >= 0 && base - st * k < f; };
    // Up to 32 bits (a 3-D phase-fused launch sets bit 31): built unsigned, passed as the signed i32
    // bit pattern the kernel's LIVE param takes.
    uint32_t mask = 0;
    for(size_t q = 0; q < count && first + q < phases.size(); ++q)
    {
        const Phase& p = phases[first + q];
        for(int td = 0; td < tc; ++td)
            for(int tr = 0; tr < rc; ++tr)
                for(int ts = 0; ts < sc; ++ts)
                    if(reaches(p.d.tapBase, s.sd, td, s.t) && reaches(p.h.tapBase, s.st, tr, s.r)
                       && reaches(p.w.tapBase, s.st, ts, s.s))
                        mask |= uint32_t{1}
                                << (static_cast<int>(q) * tc * rc * sc + (td * rc + tr) * sc + ts);
    }
    return static_cast<int32_t>(mask);
}

struct Kernels
{
    jitkcKernel_t* fwd = nullptr;
    jitkcKernel_t* bwd = nullptr;
    jitkcKernel_t* expand = nullptr;
    jitkcKernel_t* fwdTf32 = nullptr;
    jitkcKernel_t* bwdTf32 = nullptr;
    jitkcKernel_t* split = nullptr;
};

struct Totals
{
    int runs = 0, failures = 0, skipped = 0;
};

/// The knob vector of a catalog entry for a case.
std::string knobsFor(const std::vector<std::pair<std::string, std::string>>& e,
                     bool fwd,
                     const Shape& s,
                     const std::string& dt,
                     bool tf32 = false)
{
    auto k = e;
    k.emplace_back("dtype", "\"" + dt + "\"");
    k.emplace_back("t", std::to_string(s.t));
    k.emplace_back("r", std::to_string(s.r));
    k.emplace_back("s", std::to_string(s.s));
    k.emplace_back("stride", std::to_string(s.st));
    if(!fwd)
        k.emplace_back("dstride", std::to_string(s.t == 3 ? s.sd : 1));
    if(tf32)
        k.emplace_back("math", "1");
    // an entry may pin dtype (fma: f32): keep the first
    std::vector<std::pair<std::string, std::string>> out;
    for(const auto& kv : k)
    {
        bool seen = false;
        for(const auto& o : out)
            seen = seen || o.first == kv.first;
        if(!seen)
            out.push_back(kv);
    }
    return jsonOf(out);
}

/// The expansion's arguments for a phase (forward: the identity phase).
Args expandArgs(const Shape& s, const void* w, void* dst, int nbi, const Phase* ph)
{
    Args a;
    const int cg = s.cg();
    a.ptr("wsrc", w).ptr("wdst", dst);
    a.i("sK", int64_t{cg} * s.t * s.r * s.s)
        .i("sC", s.t * s.r * s.s)
        .i("sT", s.r * s.s)
        .i("sR", s.s)
        .i("sS", 1);
    a.i("C", s.c).i("CG", cg).i("FT", s.t).i("FR", s.r).i("FS", s.s);
    if(ph == nullptr)
    {
        a.i("TC", s.t)
            .i("RC", s.r)
            .i("SC", s.s)
            .i("TB", 0)
            .i("TSTEP", 1)
            .i("RB", 0)
            .i("RSTEP", 1)
            .i("SB", 0)
            .i("SSTEP", 1);
        a.i("SWAP", 0);
    }
    else
    {
        a.i("TC", cdiv(s.t, s.sd)).i("RC", cdiv(s.r, s.st)).i("SC", cdiv(s.s, s.st));
        a.i("TB", ph->d.tapBase)
            .i("TSTEP", -s.sd)
            .i("RB", ph->h.tapBase)
            .i("RSTEP", -s.st)
            .i("SB", ph->w.tapBase)
            .i("SSTEP", -s.st);
        a.i("SWAP", 1);
    }
    a.i("REFLECT", s.conv ? 1 : 0).i("NBI", nbi);
    return a;
}

int64_t expandedElems(const Shape& s, int nbi, bool fwd)
{
    const int64_t taps = fwd ? int64_t{s.t} * s.r * s.s
                             : int64_t{cdiv(s.t, s.sd)} * cdiv(s.r, s.st) * cdiv(s.s, s.st);
    return nbi > 0 ? int64_t{s.g} * nbi * nbi * taps * 256 : int64_t{s.c} / 16 * taps * 256;
}

/// The fused epilogue of the fused forward runs (kb/language/fusion.md): a per-channel f32 bias, a per-element residual
/// in the kernel's dtype at (n, k, z, p, q) with i64 stride params, a clipped leaky relu and + 1 (f(0) != 0).
std::string fusedRequest(const std::string& dt)
{
    return std::string(R"({"schema":"jitkc.fusion/v0","params":[)")
           + R"({"name":"bias","type":"ptr<f32,global>","readonly":true},)"
           + R"({"name":"res","type":"ptr<)" + dt + R"(,global>","readonly":true},)"
           + R"({"name":"rs_n","type":"i64"},{"name":"rs_k","type":"i64"},{"name":"rs_z","type":"i64"},)"
           + R"({"name":"rs_p","type":"i64"},{"name":"rs_q","type":"i64"}],)"
           + R"("hooks":{"y":[{"op":"add","rhs":{"param":"bias","index":["k"]}},)"
           + R"({"op":"add","rhs":{"param":"res","index":["n","k","z","p","q"],)"
           + R"("strides":["rs_n","rs_k","rs_z","rs_p","rs_q"]}},)"
           + R"({"op":"relu","lo":-0.25,"hi":0.75,"slope":0.1},{"op":"add","rhs":1.0}]}})";
}

/// fusedRequest's chain on one conv result, in f64.
double fusedChain(double v, double bias, double res)
{
    v = v + bias + res;
    v = v <= -0.25 ? 0.1 * (v + 0.25) - 0.25 : (v >= 0.75 ? 0.75 : v);
    return v + 1.0;
}

double tolerance(double ref, int64_t red, const std::string& dt)
{
    const double eps = dt == "f32" ? 1.1920929e-7 : dt == "f16" ? 9.765625e-4 : 7.8125e-3;
    return 2e-6 * static_cast<double>(red) + 2 * eps * (std::fabs(ref) + 1e-3);
}

/// Runs one config of a case (both directions' plans), returns failures.
int runConfig(Cache& cache,
              const Kernels& ks,
              const std::vector<std::pair<std::string, std::string>>& entry,
              bool fwd,
              const Shape& s,
              const std::string& dt,
              Totals& tot,
              std::string& log,
              EmuCover& emu,
              bool tf32 = false,
              bool special = false,
              bool fused = false)
{
    if((tf32 && dt != "f32") || (fused && (!fwd || special)))
    {
        return 0;
    }
    // A config pinned to another dtype (the fma form: f32) does not serve this case.
    const std::string pinned = getKnob(entry, "dtype");
    if(!pinned.empty() && pinned != "\"" + dt + "\"")
    {
        return 0;
    }
    const std::string knobs = knobsFor(entry, fwd, s, dt, tf32);
    jitkcKernel_t* const kernel = tf32 ? (fwd ? ks.fwdTf32 : ks.bwdTf32) : (fwd ? ks.fwd : ks.bwd);
    auto keys = emuKeys(entry, fwd, s.name, dt, tf32, special);
    if(fused)
    {
        for(auto& k : keys)
        {
            k += " fused";
        }
    }
    const std::string request = fused ? fusedRequest(dt) : std::string();
    if(emuCases())
    {
        // Compiles only what may run: the host applicability first, then a class not yet run.
        if(!hostAdmits(kernel, knobs, cache.target(), Args().i("N", s.n).i("C", s.c).i("G", s.g)))
        {
            return 0;
        }
        if(!emu.wants(keys))
        {
            emu.keep(keys);
            return 0;
        }
    }
    const Compiled& main = cache.get(kernel, knobs, request);
    if(main.unsupported)
    {
        return 0;
    }
    if(main.art == nullptr)
    {
        std::printf("FAIL %s %s %s: compile: %s\n",
                    s.name.c_str(),
                    fwd ? "fwd" : "bwd",
                    knobs.c_str(),
                    main.diag.c_str());
        return 1;
    }
    const Compiled& expand = cache.get(ks.expand, "{\"dtype\":\"" + dt + "\"}");
    if(expand.art == nullptr)
    {
        std::printf("FAIL expand %s: %s\n", dt.c_str(), expand.diag.c_str());
        return 1;
    }
    const bool cf = intKnob(entry, "cf") == 1;
    const bool pf = intKnob(entry, "pf") == 1;
    const int nbi = intKnob(entry, "nbi"); // wide and rows-wide read the dense per-group expansion
    const int Z = s.z(), P = s.p(), Q = s.q();
    const size_t eb = elemBytes(dt);
    // Inputs and the reference.
    Host w = randomHost(static_cast<size_t>(s.c) * s.cg() * s.t * s.r * s.s, dt, 11);
    Host in = fwd ? randomHost(static_cast<size_t>(s.n) * s.c * s.d * s.h * s.w, dt, 3)
                  : randomHost(static_cast<size_t>(s.n) * s.c * Z * P * Q, dt, 5);
    if(special)
    {
        // Infinities of both signs and a NaN in the gathered tensor: each output must be what an exact convolution
        // of its own group gives (inf, -inf, or NaN where both meet), never a NaN made by another group's infinity
        // meeting a structural zero of the block-diagonal expansion (PyTorch parity).
        for(size_t i = 0; i < in.v.size(); ++i)
        {
            if(i % 211 == 7)
                in.v[i] = INFINITY;
            else if(i % 307 == 11)
                in.v[i] = -INFINITY;
            else if(i % 401 == 23)
                in.v[i] = NAN;
        }
        // Backward data: filter infinities too. PyTorch's dx sums only the dy elements whose window holds it, so
        // a dx at the edge whose taps past dy meet an infinite filter value stays finite (the gather's staged
        // zeros there must not turn it NaN).
        if(!fwd)
        {
            for(size_t i = 0; i < w.v.size(); ++i)
            {
                if(i % 173 == 5)
                    w.v[i] = INFINITY;
                else if(i % 229 == 13)
                    w.v[i] = -INFINITY;
            }
        }
    }
    // gfx90a's 16-bit MFMA flushes denormal operands to zero (the f32 and FMA paths keep them): the
    // reference does the same there, so an infinity times a denormal weight is NaN on both sides.
    // Finite outputs move by at most a denormal a product, far inside the tolerance.
    const bool daz16
        = cache.target() == "gfx90a" && dt != "f32" && getKnob(entry, "form") != "\"fma\"";
    const auto flushed = [daz16](Host h) {
        if(daz16)
        {
            const double smallest = h.dt == "f16" ? 0x1p-14 : 0x1p-126;
            for(auto& v : h.v)
            {
                v = std::fabs(v) < smallest ? 0.0 : v;
            }
        }
        return h;
    };
    auto ref = fwd ? refFwd(s, flushed(in), flushed(w)) : refBwd(s, flushed(in), flushed(w));
    // Backward data rewrites a NaN output with the exact f32 sum (PyTorch's NaN / Inf), which keeps denormals: where
    // the flushed products make the reference NaN (an infinity times a flushed weight), the output is the exact
    // convolution's value. Flushing only adds NaNs, so every other non-finite output is the same either way.
    if(daz16 && !fwd && !tf32)
    {
        const auto exact = refBwd(s, in, w);
        for(size_t i = 0; i < ref.size(); ++i)
        {
            if(std::isnan(ref[i]))
            {
                ref[i] = exact[i];
            }
        }
    }
    const int ID = fwd ? s.d : Z, IH = fwd ? s.h : P, IW = fwd ? s.w : Q; // gathered tensor
    const int YD = fwd ? Z : s.d, YH = fwd ? P : s.h, YW = fwd ? Q : s.w; // written tensor
    // Fused: the operands (the residual in the output's layout), and the chain on the reference (logical order).
    const Host bias = randomHost(static_cast<size_t>(s.c), "f32", 17);
    const Host res = randomHost(fused ? ref.size() : 1, dt, 19);
    const auto resBytes
        = toBytes(res, fused ? actOrder(!cf, s.n, s.c, YD, YH, YW) : std::vector<size_t>{});
    const auto biasBytes = toBytes(bias, {});
    const DevMem dRes(resBytes.size()), dBias(biasBytes.size());
    dRes.up(0, resBytes.data(), resBytes.size());
    dBias.up(0, biasBytes.data(), biasBytes.size());
    const int64_t spatial = int64_t{YD} * YH * YW;
    const std::array<int64_t, 5> rs
        = cf ? std::array<int64_t, 5>{s.c * spatial, spatial, int64_t{YH} * YW, YW, 1}
             : std::array<int64_t, 5>{
                   s.c * spatial, 1, int64_t{YH} * YW * s.c, int64_t{YW} * s.c, s.c};
    if(fused)
    {
        for(size_t i = 0; i < ref.size(); ++i)
        {
            ref[i]
                = fusedChain(ref[i],
                             bias.v[(i / static_cast<size_t>(spatial)) % static_cast<size_t>(s.c)],
                             res.v[i]);
        }
    }
    const auto inBytes = toBytes(in, actOrder(!cf, s.n, s.c, ID, IH, IW));
    const auto wBytes = toBytes(w, {});
    const DevMem dIn(inBytes.size()), dW(wBytes.size()), dOut(ref.size() * eb);
    dIn.up(0, inBytes.data(), inBytes.size());
    dW.up(0, wBytes.data(), wBytes.size());

    // Launch arguments (applicability first: a config the case does not admit is skipped).
    std::vector<Args> mains;
    std::vector<Phase> phases;
    const Phase* phasePtr = nullptr;
    const int64_t E = expandedElems(s, nbi, fwd);
    auto base = [&](int od, int oh, int ow, int sdd, int pdd, int phh, int pww) {
        Args a;
        a.ptr("src", dIn.p).ptr("dst", dOut.p);
        a.i("N", s.n).i("C", s.c).i("G", s.g);
        a.i("ID", ID).i("IH", IH).i("IW", IW).i("OD", od).i("OH", oh).i("OW", ow).i("SD", sdd);
        a.i("PD", pdd).i("PH", phh).i("PW", pww).i("YD", YD).i("YH", YH).i("YW", YW);
        return a;
    };
    if(fwd)
    {
        auto a = base(Z, P, Q, s.sd, s.pd, s.ph, s.pw);
        a.i("YSD", 1).i("YSH", 1).i("YSW", 1).i("YOD", 0).i("YOH", 0).i("YOW", 0);
        mains.push_back(a);
    }
    else
    {
        phases = phasesOf(s);
        if(pf)
        {
            if(phases.size() % 4 != 0)
                return 0;
            for(size_t i = 0; i < phases.size(); i += 4)
            {
                for(size_t qq = 0; qq < 4; ++qq)
                    if(phases[i + qq].pr != static_cast<int>(qq / 2)
                       || phases[i + qq].pc != static_cast<int>(qq % 2)
                       || phases[i + qq].pt != phases[i].pt)
                        return 0;
                const auto& p0 = phases[i];
                auto a = base(p0.d.out, p0.h.out, p0.w.out, 1, p0.d.pad, p0.h.pad, p0.w.pad);
                a.i("YSD", s.sd)
                    .i("YSH", s.st)
                    .i("YSW", s.st)
                    .i("YOD", p0.pt)
                    .i("YOH", 0)
                    .i("YOW", 0);
                a.i("FPH0", p0.h.pad)
                    .i("FPH1", phases[i + 2].h.pad)
                    .i("FPW0", p0.w.pad)
                    .i("FPW1", phases[i + 1].w.pad);
                a.i("WPS", E);
                a.i("LIVE", liveTaps(s, phases, i, 4));
                a.ptr("wexp", nullptr);
                mains.push_back(a);
            }
        }
        else
        {
            for(size_t pi = 0; pi < phases.size(); ++pi)
            {
                const auto& p = phases[pi];
                auto a = base(p.d.out, p.h.out, p.w.out, 1, p.d.pad, p.h.pad, p.w.pad);
                a.i("LIVE", liveTaps(s, phases, pi, 1));
                a.i("YSD", s.sd)
                    .i("YSH", s.st)
                    .i("YSW", s.st)
                    .i("YOD", p.pt)
                    .i("YOH", p.pr)
                    .i("YOW", p.pc);
                if(!tf32)
                {
                    // The phase-fused params the backward-data descriptor declares, unused here.
                    a.i("FPH0", 0).i("FPH1", 0).i("FPW0", 0).i("FPW1", 0).i("WPS", 0);
                }
                mains.push_back(a);
            }
        }
    }
    for(auto& a : mains)
    {
        Args probe = a;
        probe.ptr("wexp", dW.p);
        if(tf32)
        {
            probe.i("XPS", 0).i("WPT", 0);
        }
        if(fused)
        {
            // The fusion request's params are kernel params too: bound as the launch binds them.
            probe.ptr("bias", dBias.p).ptr("res", dRes.p);
            probe.i("rs_n", rs[0])
                .i("rs_k", rs[1])
                .i("rs_z", rs[2])
                .i("rs_p", rs[3])
                .i("rs_q", rs[4]);
        }
        const std::string why = admits(main, probe);
        if(why.find("missing") != std::string::npos)
        {
            std::printf("FAIL %s %s: the test binds too few args: %s\n",
                        s.name.c_str(),
                        knobs.c_str(),
                        why.c_str());
            return 1;
        }
        if(!why.empty())
        {
            ++tot.skipped;
            return 0;
        }
    }
    if(!emu.keep(keys))
    {
        return 0;
    }
    const size_t nPhases = fwd ? 1 : phases.size();
    const DevMem dWexp(static_cast<size_t>(E) * nPhases * eb);
    for(size_t i = 0; i < nPhases; ++i)
    {
        phasePtr = fwd ? nullptr : &phases[i];
        if(!launch(expand,
                   expandArgs(s, dW.p, dWexp.at(i * static_cast<size_t>(E) * eb), nbi, phasePtr)))
        {
            std::printf("FAIL %s expand launch\n", s.name.c_str());
            return 1;
        }
    }
    // Three-bf16: the input and each phase's filter split into parts (hi | hi' | lo, hi | lo | hi').
    const int64_t inElems = int64_t{s.n} * s.c * ID * IH * IW;
    const DevMem dXs(tf32 ? static_cast<size_t>(inElems) * 3 * 2 : 1);
    const DevMem dWs(tf32 ? static_cast<size_t>(E) * nPhases * 3 * 2 : 1);
    if(tf32)
    {
        const Compiled& split = cache.get(ks.split, "{}");
        for(size_t i = 0; i < nPhases; ++i)
        {
            Args a;
            a.ptr("a_src", dWexp.at(i * static_cast<size_t>(E) * eb))
                .ptr("a_dst", dWs.at(i * static_cast<size_t>(E) * 3 * 2));
            a.i("a_outer", 1).i("a_groups", 1).i("a_cg", 1).i("a_inner", E).i("a_pattern", 36);
            if(i == 0)
            {
                a.ptr("b_src", dIn.p).ptr("b_dst", dXs.p);
                a.i("b_outer", 1)
                    .i("b_groups", 1)
                    .i("b_cg", 1)
                    .i("b_inner", inElems)
                    .i("b_pattern", 24);
            }
            else
            {
                a.ptr("b_src", nullptr).ptr("b_dst", nullptr);
                a.i("b_outer", 0).i("b_groups", 0).i("b_cg", 0).i("b_inner", 0).i("b_pattern", 0);
            }
            std::string why;
            if(split.art == nullptr || !launch(split, a, &why))
            {
                std::printf(
                    "FAIL %s tf32 split: %s %s\n", s.name.c_str(), split.diag.c_str(), why.c_str());
                return 1;
            }
        }
    }
    std::vector<uint8_t> first;
    for(int rep = 0; rep < 2; ++rep)
    {
        HIP_OK(hipMemset(dOut.p, 0xff, dOut.bytes)); // NaN bits: an element no launch writes fails
        size_t li = 0;
        for(auto& a : mains)
        {
            const size_t phaseIdx = fwd ? 0 : (pf ? li * 4 : li);
            Args b = a;
            if(tf32)
            {
                b.ptr("wexp", dWs.at(phaseIdx * static_cast<size_t>(E) * 3 * 2)).ptr("src", dXs.p);
                b.i("XPS", inElems).i("WPT", E);
            }
            else
            {
                b.ptr("wexp", dWexp.at(phaseIdx * static_cast<size_t>(E) * eb));
            }
            if(fused)
            {
                b.ptr("bias", dBias.p).ptr("res", dRes.p);
                b.i("rs_n", rs[0])
                    .i("rs_k", rs[1])
                    .i("rs_z", rs[2])
                    .i("rs_p", rs[3])
                    .i("rs_q", rs[4]);
            }
            if(!launch(main, b))
            {
                std::printf("FAIL %s launch %s\n", s.name.c_str(), knobs.c_str());
                return 1;
            }
            ++li;
        }
        HIP_OK(hipDeviceSynchronize());
        std::vector<uint8_t> got(dOut.bytes);
        dOut.down(0, got.data(), got.size());
        if(rep == 0)
        {
            first = got;
            continue;
        }
        if(got != first)
        {
            std::printf("FAIL %s %s %s %s: relaunch differs\n",
                        s.name.c_str(),
                        fwd ? "fwd" : "bwd",
                        dt.c_str(),
                        knobs.c_str());
            return 1;
        }
    }
    // Compare (logical order).
    const auto order = actOrder(!cf, s.n, s.c, YD, YH, YW);
    const int64_t red = int64_t{s.cg()} * s.t * s.r * s.s;
    int bad = 0;
    double worst = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        const double g = elemAt(first, order[i], dt);
        if(!std::isfinite(ref[i]))
        {
            // inf / -inf / NaN as the exact convolution gives it.
            const bool same = std::isnan(ref[i]) ? std::isnan(g) : g == ref[i];
            if(!same)
            {
                if(bad < 3)
                    std::printf("  mismatch %s %s %s [%zu] got %.8g ref %.8g\n",
                                s.name.c_str(),
                                dt.c_str(),
                                knobs.c_str(),
                                i,
                                g,
                                ref[i]);
                ++bad;
            }
            continue;
        }
        const double e = std::fabs(g - ref[i]);
        // Three-bf16: about 2^-16 relative a product.
        // Fused: the residual's and the store's roundings on top, two units of the storage type.
        const double fusedTol = fused ? 2
                                            * (dt == "f32"   ? 0x1p-23
                                               : dt == "f16" ? 0x1p-10
                                                             : 0x1p-7)
                                      : 0.0;
        const double tol = (tf32 ? tolerance(ref[i], red, dt) + 4e-5 * static_cast<double>(red)
                                 : tolerance(ref[i], red, dt))
                           + fusedTol;
        if(!(e <= tol))
        {
            if(bad < 3)
                std::printf("  mismatch %s %s %s [%zu] got %.8g ref %.8g\n",
                            s.name.c_str(),
                            dt.c_str(),
                            knobs.c_str(),
                            i,
                            g,
                            ref[i]);
            ++bad;
        }
        worst = std::max(worst, e / tol);
    }
    ++tot.runs;
    if(bad != 0)
    {
        std::printf("FAIL %s %s%s%s %s %s: %d of %zu elements\n",
                    s.name.c_str(),
                    fwd ? "fwd" : "bwd",
                    special ? " (infinities)" : "",
                    fused ? " (fused)" : "",
                    dt.c_str(),
                    knobs.c_str(),
                    bad,
                    ref.size());
        return 1;
    }
    log += ".";
    return 0;
}

// ---- past 2^31 -------------------------------------------------------------------------------------------------

/// The gathered tensor and the output both hold images past element 2^31 (zeros, but for the last two images,
/// which carry data and are checked). Forward and backward data; one config of each form and layout.
int runLarge(Cache& cache, const Kernels& ks, const std::string& target, Totals& tot)
{
    struct Big
    {
        const char* name;
        std::string dt;
        bool fwd;
        std::string tile; // a catalog entry
        int c, g;
    };
    const std::vector<Big> bigs{
        {"halo",
         "f16",
         true,
         R"({"form":"halo","th":4,"wp":2,"cb":2,"cf":0,"nbi":0,"nbo":0,"rs":0,"cg":0,"oc":0,"px":0})",
         64,
         16},
        {"halo-cf",
         "f16",
         true,
         R"({"form":"halo","th":4,"wp":2,"cb":2,"cf":1,"nbi":0,"nbo":0,"rs":0,"cg":0,"oc":0,"px":0})",
         64,
         16},
        {"rows",
         "bf16",
         true,
         R"({"form":"rows","th":32,"wp":2,"cb":4,"cf":0,"nbi":0,"nbo":0,"rs":1,"cg":0,"oc":0,"px":0})",
         64,
         16},
        {"wide",
         "f16",
         true,
         R"({"form":"wide","th":4,"wp":2,"cb":0,"cf":0,"nbi":2,"nbo":2,"rs":0,"cg":0,"oc":0,"px":0})",
         64,
         2},
        {"fma",
         "f32",
         true,
         R"({"form":"fma","th":4,"wp":0,"cb":1,"cf":0,"nbi":0,"nbo":0,"rs":0,"cg":4,"oc":4,"px":2})",
         64,
         16},
        {"halo-bwd",
         "f16",
         false,
         R"({"form":"halo","th":4,"wp":2,"cb":2,"cf":0,"pf":0,"nbi":0,"nbo":0,"rs":0,"cg":0,"oc":0,"px":0})",
         64,
         16},
    };
    int failures = 0;
    for(const auto& b : bigs)
    {
        Shape s = dense(std::string("Past2G-") + b.name, b.c, b.g, {16, 16}, 1, 1);
        const int64_t perImage
            = int64_t{s.c} * s.h * s.w; // stride 1, same padding: in and out alike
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
            // parse the tile JSON (flat)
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
        const std::string knobs = knobsFor(entry, b.fwd, s, b.dt);
        const Compiled& main = cache.get(b.fwd ? ks.fwd : ks.bwd, knobs);
        const Compiled& expand = cache.get(ks.expand, "{\"dtype\":\"" + b.dt + "\"}");
        if(main.unsupported)
        {
            std::printf(
                "skipped %s on %s: %s\n", s.name.c_str(), target.c_str(), main.diag.c_str());
            continue;
        }
        if(main.art == nullptr || expand.art == nullptr)
        {
            std::printf("FAIL %s compile: %s\n", s.name.c_str(), main.diag.c_str());
            ++failures;
            continue;
        }
        const bool cf = intKnob(entry, "cf") == 1;
        const int nbi = intKnob(entry, "nbi");
        // The last two images as a small case.
        Shape tail = s;
        tail.n = 2;
        const Host w = randomHost(static_cast<size_t>(s.c) * s.cg() * 9, b.dt, 11);
        const Host in = randomHost(static_cast<size_t>(2) * perImage, b.dt, 3);
        const auto ref = b.fwd ? refFwd(tail, in, w) : refBwd(tail, in, w);
        const auto inBytes = toBytes(in, actOrder(!cf, 2, s.c, 1, s.h, s.w));
        const auto wBytes = toBytes(w, {});
        const DevMem dIn(bytes), dOut(bytes), dW(wBytes.size());
        const int64_t E = expandedElems(s, nbi, b.fwd);
        const auto phases = b.fwd ? std::vector<Phase>{} : phasesOf(s);
        const size_t nph = b.fwd ? 1 : phases.size();
        const DevMem dWexp(static_cast<size_t>(E) * nph * eb);
        HIP_OK(hipMemset(dIn.p, 0, bytes));
        const size_t tailAt = (static_cast<size_t>(s.n) - 2) * perImage * eb;
        dIn.up(tailAt, inBytes.data(), inBytes.size());
        dW.up(0, wBytes.data(), wBytes.size());
        HIP_OK(hipMemset(dOut.p, 0xff, bytes));
        bool ok = true;
        for(size_t i = 0; i < nph && ok; ++i)
            ok = launch(expand,
                        expandArgs(s,
                                   dW.p,
                                   dWexp.at(i * static_cast<size_t>(E) * eb),
                                   nbi,
                                   b.fwd ? nullptr : &phases[i]));
        for(size_t i = 0; i < nph && ok; ++i)
        {
            Args a;
            a.ptr("src", dIn.p)
                .ptr("dst", dOut.p)
                .ptr("wexp", dWexp.at(i * static_cast<size_t>(E) * eb));
            a.i("N", s.n)
                .i("C", s.c)
                .i("G", s.g)
                .i("ID", 1)
                .i("IH", s.h)
                .i("IW", s.w)
                .i("SD", 1)
                .i("YD", 1)
                .i("YH", s.h)
                .i("YW", s.w);
            if(b.fwd)
                a.i("OD", 1)
                    .i("OH", s.p())
                    .i("OW", s.q())
                    .i("PD", 0)
                    .i("PH", s.ph)
                    .i("PW", s.pw)
                    .i("YSD", 1)
                    .i("YSH", 1)
                    .i("YSW", 1)
                    .i("YOD", 0)
                    .i("YOH", 0)
                    .i("YOW", 0);
            else
            {
                const auto& p = phases[i];
                a.i("OD", p.d.out)
                    .i("OH", p.h.out)
                    .i("OW", p.w.out)
                    .i("PD", p.d.pad)
                    .i("PH", p.h.pad)
                    .i("PW", p.w.pad);
                a.i("YSD", 1).i("YSH", 1).i("YSW", 1).i("YOD", p.pt).i("YOH", p.pr).i("YOW", p.pc);
                a.i("FPH0", 0).i("FPH1", 0).i("FPW0", 0).i("FPW1", 0).i("WPS", 0);
                a.i("LIVE", liveTaps(s, phases, i, 1));
            }
            std::string why;
            ok = launch(main, a, &why);
            if(!ok)
                std::printf("FAIL %s: %s\n", s.name.c_str(), why.c_str());
        }
        HIP_OK(hipDeviceSynchronize());
        if(!ok)
        {
            ++failures;
            continue;
        }
        std::vector<uint8_t> got(inBytes.size());
        dOut.down(tailAt, got.data(), got.size());
        const auto order = actOrder(!cf, 2, s.c, 1, s.h, s.w);
        int bad = 0;
        for(size_t i = 0; i < ref.size(); ++i)
        {
            const double g = elemAt(got, order[i], b.dt);
            if(!(std::fabs(g - ref[i]) <= tolerance(ref[i], int64_t{s.cg()} * 9, b.dt)))
            {
                if(bad < 3)
                    std::printf(
                        "  mismatch %s [%zu] got %.8g ref %.8g\n", s.name.c_str(), i, g, ref[i]);
                ++bad;
            }
        }
        // The first image read zeros: its output is zero (written, not the poison).
        std::vector<uint8_t> head(1024);
        dOut.down(0, head.data(), head.size());
        for(size_t i = 0; i < head.size() / eb; ++i)
            if(elemAt(head, i, b.dt) != 0.0)
                ++bad;
        ++tot.runs;
        std::printf("%s %s (N %d, %.2f GiB a tensor, last image at element %lld): %s\n",
                    bad ? "FAIL" : "PASS",
                    s.name.c_str(),
                    s.n,
                    static_cast<double>(bytes) / (1u << 30),
                    static_cast<long long>((static_cast<int64_t>(s.n) - 1) * perImage),
                    bad ? "mismatch" : "ok");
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
    const std::string dir = root + "/group/kernels/conv_group/";
    Kernels ks;
    ks.fwd = loadKernel(ctx, dir + "conv_group_fwd.jitkcd.json");
    ks.bwd = loadKernel(ctx, dir + "conv_group_bwd.jitkcd.json");
    ks.expand = loadKernel(ctx, dir + "conv_group_expand.jitkcd.json");
    ks.fwdTf32 = loadKernel(ctx, dir + "conv_group_fwd_tf32.jitkcd.json");
    ks.bwdTf32 = loadKernel(ctx, dir + "conv_group_bwd_tf32.jitkcd.json");
    ks.split = loadKernel(ctx, descriptorPath(root, "conv_tf32_split"));
    if(ks.fwd == nullptr || ks.bwd == nullptr || ks.expand == nullptr || ks.fwdTf32 == nullptr
       || ks.bwdTf32 == nullptr || ks.split == nullptr)
        return 1;
    const auto catFwdTf32 = catalogOf(dir + "conv_group_fwd_tf32.jitkcd.json");
    const auto catBwdTf32 = catalogOf(dir + "conv_group_bwd_tf32.jitkcd.json");
    const auto catFwd = catalogOf(dir + "conv_group_fwd.jitkcd.json");
    const auto catBwd = catalogOf(dir + "conv_group_bwd.jitkcd.json");
    std::printf("catalog entries: fwd %zu, bwd %zu\n", catFwd.size(), catBwd.size());
    if(catFwd.empty() || catBwd.empty())
    {
        std::printf("FAIL: no catalog entries read\n");
        return 1;
    }
    Cache cache(ctx, target);
    const std::vector<std::string> dts{"f32", "f16", "bf16"};
    const auto all = cases();
    // Compile everything the cases ask for, in parallel (the emulator compiles its class representatives as they
    // run).
    for(const auto& s : all)
    {
        if(emuCases() || (filter != nullptr && s.name.find(filter) == std::string::npos))
            continue;
        for(const bool fwd : {true, false})
            for(const auto& dt : dts)
            {
                for(const auto& e : fwd ? catFwd : catBwd)
                    cache.want(fwd ? ks.fwd : ks.bwd, knobsFor(e, fwd, s, dt));
                if(dt == "f32")
                    for(const auto& e : fwd ? catFwdTf32 : catBwdTf32)
                        cache.want(fwd ? ks.fwdTf32 : ks.bwdTf32, knobsFor(e, fwd, s, dt, true));
            }
    }
    for(const auto& dt : dts)
        cache.want(ks.expand, "{\"dtype\":\"" + dt + "\"}");
    cache.want(ks.split, "{}");
    cache.compileAll();
    std::printf("compiled\n");
    Totals tot;
    EmuCover emu;
    int failures = 0;
    for(const auto& s : all)
    {
        if(filter != nullptr && s.name.find(filter) == std::string::npos)
            continue;
        for(const bool fwd : {true, false})
            for(const auto& dt : dts)
            {
                std::string log;
                const int before = tot.runs;
                for(const auto& e : fwd ? catFwd : catBwd)
                    failures += runConfig(cache, ks, e, fwd, s, dt, tot, log, emu);
                // Infinity parity: forward, the block-diagonal forms (halo, rows) on groups narrower than the
                // block; backward data every form (also filter infinities against the dy edge).
                if(s.cg() < 16 || !fwd)
                {
                    for(const auto& e : fwd ? catFwd : catBwd)
                    {
                        const std::string form = getKnob(e, "form");
                        if(!fwd || form == "\"halo\"" || form == "\"rows\"")
                            failures
                                += runConfig(cache, ks, e, fwd, s, dt, tot, log, emu, false, true);
                    }
                }
                const int tf32Before = tot.runs;
                for(const auto& e : fwd ? catFwdTf32 : catBwdTf32)
                    failures += runConfig(cache, ks, e, fwd, s, dt, tot, log, emu, true);
                if(tot.runs > tf32Before)
                    std::printf("%s %s tf32: %d configs\n",
                                s.name.c_str(),
                                fwd ? "fwd" : "bwd",
                                tot.runs - tf32Before);
                std::printf("%s %s %s: %d configs\n",
                            s.name.c_str(),
                            fwd ? "fwd" : "bwd",
                            dt.c_str(),
                            tot.runs - before);
                std::fflush(stdout);
            }
    }
    // Fused forward: per case below and dtype, the first config of each form and layout (and each TF32 one) the
    // case admits.
    for(const auto& s : all)
    {
        if((s.name != "Groups8" && s.name != "Groups32Stride2" && s.name != "Groups4Deep")
           || (filter != nullptr && s.name.find(filter) == std::string::npos))
            continue;
        for(const auto& dt : dts)
        {
            std::string log;
            std::set<std::string> ran;
            const int before = tot.runs;
            for(const bool tf32 : {false, true})
                for(const auto& e : tf32 ? catFwdTf32 : catFwd)
                {
                    const std::string cls = getKnob(e, "form") + " cf"
                                            + std::to_string(intKnob(e, "cf"))
                                            + (tf32 ? " tf32" : "");
                    if(ran.count(cls) != 0)
                        continue;
                    const int runsBefore = tot.runs;
                    const int failed
                        = runConfig(cache, ks, e, true, s, dt, tot, log, emu, tf32, false, true);
                    failures += failed;
                    // A class is done once a config of it ran or failed (one failure a class, not one a config).
                    if(tot.runs > runsBefore || failed != 0)
                        ran.insert(cls);
                }
            std::printf(
                "%s fwd %s fused: %d configs\n", s.name.c_str(), dt.c_str(), tot.runs - before);
        }
    }
    emu.report("conv_group fwd / bwd");
    if(emuCases())
        std::printf(
            "Past2G: not run on the emulator (2^31 dense elements, every image emulated)\n");
    else if(filter == nullptr || std::string("Past2G").find(filter) != std::string::npos)
        failures += runLarge(cache, ks, target, tot);
    std::printf("%s: %d runs, %d failures, %d declined by applicability\n",
                failures == 0 ? "ALL PASS" : "FAILED",
                tot.runs,
                failures,
                tot.skipped);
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
