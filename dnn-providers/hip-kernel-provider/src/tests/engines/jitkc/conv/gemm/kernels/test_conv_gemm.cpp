// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_gemm_{fwd,bwd}: the 1x1 explicit-GEMM convolution, forward and backward data, against an f64 CPU reference,
// through the C API JIT. Every case runs in both directions, f32 / f16 / bf16, packed NHWC (layout cl) and NCHW
// (layout cf), on every tile class the target compiles (matrix-core tiles: two LDS buffers, one buffer with two
// tiles of register prefetch, a 32 x 32 tile; fma tiles): ragged rows, columns and reduction tails, odd spatial
// sizes (an NCHW tile across images with scalar loads), 1-D / 2-D / 3-D, channel counts no vector divides, and
// split-K (split 1: the partials summed in split order on the host). The written tensor is poisoned first and must
// be written everywhere; a second launch must reproduce the bits. NaN and Inf propagate as PyTorch's (a NaN input
// makes exactly its outputs NaN; Inf x 0 is NaN). Last, per direction and dtype, a channels-last activation past
// element 2^31 (the 64-bit window base of a tile, 32-bit offsets inside it), when the device has the memory.
// Emulated (JITKC_TEST_CASES=emu): one (direction, dtype, tile, layout) config per emuClass, every case on it, every
// NaN / Inf case, one large case (only its checked positions set and poisoned). JITKC_TEST_CASES=streamk: only the
// Stream-K bit-equality runs (f32 two-stage tiles: a tail computed as chunk units and reduced in chunk order, against
// the same tiles computed whole). JITKC_TEST_CASES=tf32parity: the cross-GPU TF32 comparison only (output hashes, mean
// errors and special operands of the exact, bf16x3 and xf32 forms on one knob vector). The TF32-class siblings (conv_gemm_{fwd,bwd}_tf32: bf16x3; _xf32: xf32, gfx942) run
// the matrix-core tiles on f32 data the same way, graded by their .test.json row against the f64 reference of the f32
// inputs: bf16x3 as the engine plans it (conv_tf32_split writes the read activation and the filter as three bf16
// parts, then the kernel runs on the tripled reduction), with its cases, split-K, NaN / Inf and Stream-K runs.
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace jitkc_test;

namespace
{

/// The tile knobs of one variant (the engine's planner sets layout, va, vb; this test does the same).
/// order: the transposed operands' chunk order (knobs xa / xb): "auto" (the descriptor default: k-major on MFMA) or "row".
struct Tile
{
    const char* name;
    std::string atom;
    int bm, bn, bk, wm, wn, stages;
    std::string order = "auto";
};

std::vector<Tile> tiles(const std::string& dt)
{
    const bool f32 = dt == "f32";
    return {
        {"mma 128x64x32", "mma", 128, 64, 32, 2, 2, 2, "auto"},
        {"mma 64x64x32 one stage", "mma", 64, 64, 32, 2, 2, 1, "auto"},
        {"mma 32x32x64", "mma", 32, 32, f32 ? 32 : 64, 1, 1, 2, "auto"},
        {"mma 64x128x16", "mma", 64, 128, 16, 2, 2, 2, "auto"},
        {"mma 128x64x16 one stage", "mma", 128, 64, 16, 2, 2, 1, "auto"},
        {"mma 64x128x16 row order", "mma", 64, 128, 16, 2, 2, 2, "row"},
        {"mma 128x64x32 one stage row order", "mma", 128, 64, 32, 2, 2, 1, "row"},
        f32 ? Tile{"mma 256x128x16 one stage", "mma", 256, 128, 16, 4, 2, 1, "auto"}
            : Tile{"mma 256x256x32 one stage", "mma", 256, 256, 32, 4, 2, 1, "auto"},
        {"fma 64x64x16", "fma", 64, 64, 16, 1, 1, 2, "auto"},
        {"fma 128x128x16", "fma", 128, 128, 16, 1, 1, 2, "auto"},
    };
}

struct Case
{
    const char* name;
    int64_t n, c, k, d, h, w;
};

std::vector<Case> cases()
{
    return {
        {"2-D 14x14", 2, 64, 96, 1, 14, 14},
        {"7x7 ragged (49 positions an image)", 3, 24, 40, 1, 7, 7},
        {"1-D", 2, 40, 24, 1, 1, 33},
        {"3-D", 1, 16, 8, 3, 5, 6},
        {"odd channels", 2, 3, 5, 1, 2, 5},
        {"one position", 5, 32, 16, 1, 1, 1},
        {"long reduction", 1, 1536, 64, 1, 2, 2},
    };
}

enum class Dir
{
    FWD,
    BWD
};

const char* dirName(Dir d)
{
    return d == Dir::FWD ? "fwd" : "bwd";
}

/// The form a run compiles: the exact descriptors (math empty) or a TF32-class sibling (knob math: bf16x3, whose
/// operands are the conv_tf32_split parts, or with operands "f32" the f32 tensors split in registers; or xf32).
struct Form
{
    std::string math;
    const jitkcArtifact_t* split = nullptr; // bf16x3: the compiled conv_tf32_split
    std::string operands; // bf16x3: "f32" splits in registers (no pass); empty: the parts
    bool parts() const
    {
        return math == "bf16x3" && operands != "f32";
    }
    bool registers() const
    {
        return math == "bf16x3" && operands == "f32";
    }
    /// The form's name in the log: @p exact for the exact descriptors.
    std::string name(const char* exact = "") const
    {
        return math.empty() ? exact : registers() ? math + " in registers" : math;
    }
};

const Form EXACT{};

/// Bytes of an operand element as the kernel reads it.
int64_t operandBytes(const Form& f, const std::string& dt)
{
    return dt == "f32" && !f.parts() ? 4 : 2;
}

int64_t widest(int64_t extent, int64_t elementBytes)
{
    int64_t v = 16 / elementBytes;
    while(v > 1 && extent % v != 0)
    {
        v /= 2;
    }
    return v;
}

/// Strides of a [n, c, s] activation (s the flattened spatial positions): channels-last or channels-first.
int64_t actIndex(bool cl, int64_t c, int64_t s, int64_t ni, int64_t ci, int64_t si)
{
    return cl ? (ni * s + si) * c + ci : (ni * c + ci) * s + si;
}

struct Problem
{
    std::vector<std::pair<const char*, int64_t>> ints;
};

/// The case the kernel computes: bf16x3 triples the reduction channels (C forward, K backward data), as the engine
/// binds them.
Case kernelCase(const Form& f, Dir dir, Case cs)
{
    if(f.parts())
    {
        (dir == Dir::FWD ? cs.c : cs.k) *= 3;
    }
    return cs;
}

/// The raster params as the planner sets them on an 8-XCD device (1 XCD for split plans; ignored on targets with
/// one), with a 3-row group: odd tile counts exercise the remap's uneven runs and the groups' short last block.
Problem problemArgs(const Case& cs, int64_t splits)
{
    return {{{"N", cs.n},     {"C", cs.c},        {"K", cs.k},
             {"D", cs.d},     {"H", cs.h},        {"W", cs.w},
             {"G", 1},        {"Z", cs.d},        {"P", cs.h},
             {"Q", cs.w},     {"T", 1},           {"R", 1},
             {"S", 1},        {"pad_d", 0},       {"pad_h", 0},
             {"pad_w", 0},    {"stride_d", 1},    {"stride_h", 1},
             {"stride_w", 1}, {"splits", splits}, {"xcds", splits > 1 ? 1 : 8},
             {"group", 3}}};
}

struct Kernel
{
    jitkcArtifact_t* art = nullptr;
    bool unsupported = false;
    Kernel(jitkcContext_t* ctx,
           jitkcKernel_t* kern,
           const std::string& knobs,
           const std::string& target)
    {
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(kern, &kn);
        jitkcDiag_t* d = nullptr;
        if(jitkcKnobsSetJson(kn, knobs.c_str(), &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "knobs %s: %s\n", knobs.c_str(), jitkcDiagMessage(d));
            jitkcKnobsDestroy(kn);
            return;
        }
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = nullptr,
                                         .flags = 0};
        const auto st = jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d);
        if(st != JITKC_STATUS_SUCCESS)
        {
            // A tile the target has no atom for (or no LDS for) is a constraint: not this target's.
            unsupported = st == JITKC_STATUS_UNSUPPORTED;
            if(!unsupported)
            {
                std::fprintf(stderr, "compile %s: %s\n", knobs.c_str(), jitkcDiagMessage(d));
            }
            art = nullptr;
        }
        jitkcKnobsDestroy(kn);
    }
    ~Kernel()
    {
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
    }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    static jitkcArgs_t* argsOf(const Problem& p, void* x, void* w, void* y)
    {
        jitkcArgs_t* a = nullptr;
        jitkcArgsCreate(&a);
        jitkcArgsSetPtr(a, "x", x);
        jitkcArgsSetPtr(a, "w", w);
        jitkcArgsSetPtr(a, "y", y);
        for(const auto& [name, v] : p.ints)
        {
            jitkcArgsSetInt(a, name, v);
        }
        return a;
    }

    /// Launches on a grid of @p gridX workgroups (the engine's execute-time grid), the workgroup and LDS
    /// jitkc evaluates; the code object loaded as its own module.
    bool runOnGrid(const Problem& p,
                   void* x,
                   void* w,
                   void* y,
                   unsigned int gridX,
                   unsigned int gridY = 1) const
    {
        jitkcArgs_t* a = argsOf(p, x, w, y);
        jitkcDiag_t* d = nullptr;
        std::array<uint32_t, 3> grid = {1, 1, 1};
        std::array<uint32_t, 3> block = {1, 1, 1};
        uint32_t lds = 0;
        size_t size = 0;
        bool ok
            = jitkcArtifactLaunchDims(art, a, grid.data(), block.data(), &lds, &d)
                  == JITKC_STATUS_SUCCESS
              && jitkcArtifactPackKernargs(art, a, nullptr, 0, &size, &d) == JITKC_STATUS_SUCCESS;
        std::vector<uint8_t> kernargs(size);
        ok = ok
             && jitkcArtifactPackKernargs(art, a, kernargs.data(), kernargs.size(), &size, &d)
                    == JITKC_STATUS_SUCCESS;
        jitkcArgsDestroy(a);
        if(!ok)
        {
            std::fprintf(stderr, "pack: %s\n", d != nullptr ? jitkcDiagMessage(d) : "");
            return false;
        }
        const void* code = nullptr;
        size_t codeSize = 0;
        jitkcArtifactCodeObject(art, &code, &codeSize);
        hipModule_t module = nullptr;
        hipFunction_t function = nullptr;
        HIP_OK(hipModuleLoadData(&module, code));
        HIP_OK(hipModuleGetFunction(&function, module, jitkcArtifactSymbol(art)));
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                         kernargs.data(),
                         HIP_LAUNCH_PARAM_BUFFER_SIZE,
                         &size,
                         HIP_LAUNCH_PARAM_END};
        HIP_OK(hipModuleLaunchKernel(
            function, gridX, gridY, 1, block[0], block[1], block[2], lds, nullptr, nullptr, extra));
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipModuleUnload(module));
        return true;
    }

    bool run(const Problem& p, void* x, void* w, void* y) const
    {
        jitkcArgs_t* a = argsOf(p, x, w, y);
        jitkcDiag_t* d = nullptr;
        bool ok = jitkcArtifactCheckArgs(art, a, &d) == JITKC_STATUS_SUCCESS;
        if(!ok)
        {
            std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
        }
        else if(jitkcLaunch(art, a, nullptr, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
            ok = false;
        }
        jitkcArgsDestroy(a);
        HIP_OK(hipDeviceSynchronize());
        return ok;
    }
};

std::string knobsJson(Dir dir,
                      const std::string& dt,
                      const Tile& t,
                      bool cl,
                      int64_t va,
                      int64_t vb,
                      int split,
                      const Form& f = EXACT)
{
    // xa exists only in the backward descriptor (forward never reads operand A transposed)
    const std::string order = t.order == "auto" ? std::string()
                              : dir == Dir::FWD
                                  ? R"(, "xb": ")" + t.order + "\""
                                  : R"(, "xa": ")" + t.order + R"(", "xb": ")" + t.order + "\"";
    char buf[512];
    std::snprintf(
        buf,
        sizeof(buf),
        R"({"dir": "%s", "dtype": "%s", "layout": "%s", "split": %d, "atom": "%s", "bm": %d, "bn": %d,)"
        R"( "bk": %d, "wm": %d, "wn": %d, "stages": %d, "va": %lld, "vb": %lld%s%s})",
        dirName(dir),
        dt.c_str(),
        cl ? "cl" : "cf",
        split,
        t.atom.c_str(),
        t.bm,
        t.bn,
        t.bk,
        t.wm,
        t.wn,
        t.stages,
        static_cast<long long>(va),
        static_cast<long long>(vb),
        order.c_str(),
        f.math.empty() ? ""
                       : (R"(, "math": ")" + f.math + "\""
                          + (f.operands.empty() ? "" : R"(, "operands": ")" + f.operands + "\""))
                             .c_str());
    return buf;
}

/// The planner's vector widths (JitkcConvGemm.cpp gemmPlan): A along the reduction (cl) or the filter's C (cf);
/// B along the filter's C (cl) or an image's positions (cf).
std::pair<int64_t, int64_t> vectors(Dir dir, const Case& cs, bool cl, int64_t eb)
{
    const int64_t red = dir == Dir::FWD ? cs.c : cs.k;
    const int64_t s = cs.d * cs.h * cs.w;
    return {widest(cl ? red : cs.c, eb), widest(cl ? cs.c : s, eb)};
}

/// The operands a run's kernel reads: the f32 / 16-bit inputs as they are, or (bf16x3) the conv_tf32_split parts of
/// them as the engine plans it (JitkcConvGemm.cpp splitOperands): the read activation [hi | hi' | lo] (pattern 24)
/// and the filter [hi | lo | hi'] (36) along the reduction, packed in the activation's layout ([pos][3r] or
/// [n][3r][s]) and as [K][3C] forward, [3K][C] backward data.
struct Operands
{
    void* in = nullptr;
    void* w = nullptr;
    std::unique_ptr<Buf> inParts, wParts;
};

bool operandsOf(
    const Form& f, Dir dir, const Case& cs, bool cl, const Buf& in, const Buf& w, Operands& ops)
{
    ops.in = in.dev;
    ops.w = w.dev;
    if(!f.parts())
    {
        return true;
    }
    if(f.split == nullptr)
    {
        return false;
    }
    const bool fwd = dir == Dir::FWD;
    const int64_t s = cs.d * cs.h * cs.w;
    const int64_t red = fwd ? cs.c : cs.k;
    ops.inParts = std::make_unique<Buf>("bf16", in.n * 3);
    ops.wParts = std::make_unique<Buf>("bf16", w.n * 3);
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "a_src", in.dev);
    jitkcArgsSetPtr(a, "a_dst", ops.inParts->dev);
    jitkcArgsSetPtr(a, "b_src", w.dev);
    jitkcArgsSetPtr(a, "b_dst", ops.wParts->dev);
    const std::array<std::pair<const char*, int64_t>, 10> ints
        = {{{"a_outer", cl ? cs.n * s : cs.n},
            {"a_groups", 1},
            {"a_cg", red},
            {"a_inner", cl ? 1 : s},
            {"a_pattern", 24},
            {"b_outer", fwd ? cs.k : 1},
            {"b_groups", 1},
            {"b_cg", fwd ? cs.c : cs.k},
            {"b_inner", fwd ? 1 : cs.c},
            {"b_pattern", 36}}};
    for(const auto& [name, v] : ints)
    {
        jitkcArgsSetInt(a, name, v);
    }
    jitkcDiag_t* d = nullptr;
    bool ok = jitkcArtifactCheckArgs(f.split, a, &d) == JITKC_STATUS_SUCCESS
              && jitkcLaunch(f.split, a, nullptr, &d) == JITKC_STATUS_SUCCESS;
    if(!ok)
    {
        std::fprintf(stderr, "split: %s\n", d != nullptr ? jitkcDiagMessage(d) : "");
    }
    jitkcArgsDestroy(a);
    HIP_OK(hipDeviceSynchronize());
    ops.in = ops.inParts->dev;
    ops.w = ops.wParts->dev;
    return ok;
}

/// The written tensor in f64, [n][outc][s] logical order, from the device-rounded inputs.
std::vector<double> reference(Dir dir, const Case& cs, bool cl, const Buf& in, const Buf& w)
{
    const int64_t s = cs.d * cs.h * cs.w;
    const int64_t outc = dir == Dir::FWD ? cs.k : cs.c;
    const int64_t red = dir == Dir::FWD ? cs.c : cs.k;
    std::vector<double> r(static_cast<size_t>(cs.n * outc * s), 0.0);
    for(int64_t ni = 0; ni < cs.n; ++ni)
    {
        for(int64_t o = 0; o < outc; ++o)
        {
            for(int64_t si = 0; si < s; ++si)
            {
                double acc = 0.0;
                for(int64_t q = 0; q < red; ++q)
                {
                    const double a = in.get(static_cast<size_t>(actIndex(cl, red, s, ni, q, si)));
                    // w is K x C: forward w[o][q], backward data w[q][o].
                    const double b
                        = w.get(static_cast<size_t>(dir == Dir::FWD ? o * cs.c + q : q * cs.c + o));
                    acc += a * b;
                }
                r[static_cast<size_t>((ni * outc + o) * s + si)] = acc;
            }
        }
    }
    return r;
}

/// 64-bit FNV-1a of @p bytes: the output's bits, compared across GPUs (JITKC_TEST_CASES=tf32parity).
uint64_t fnv1a(const std::vector<uint8_t>& bytes)
{
    uint64_t h = 1469598103934665603ULL;
    for(const uint8_t b : bytes)
    {
        h = (h ^ b) * 1099511628211ULL;
    }
    return h;
}

/// Mean relative error (the metric of maxError) over the written tensor's finite outputs.
double meanError(const Case& cs,
                 bool cl,
                 int64_t outc,
                 const std::vector<double>& got,
                 const std::vector<double>& ref)
{
    const int64_t s = cs.d * cs.h * cs.w;
    double sum = 0.0;
    int64_t n = 0;
    for(int64_t ni = 0; ni < cs.n; ++ni)
    {
        for(int64_t o = 0; o < outc; ++o)
        {
            for(int64_t si = 0; si < s; ++si)
            {
                const double v = got[static_cast<size_t>(actIndex(cl, outc, s, ni, o, si))];
                const double rv = ref[static_cast<size_t>((ni * outc + o) * s + si)];
                if(std::isfinite(v))
                {
                    sum += std::fabs(v - rv) / std::max(1.0, std::fabs(rv));
                    ++n;
                }
            }
        }
    }
    return n > 0 ? sum / static_cast<double>(n) : 0.0;
}

/// Relative error over the written tensor; NaN where the reference is finite is infinite.
double maxError(const Case& cs,
                bool cl,
                int64_t outc,
                const std::vector<double>& got,
                const std::vector<double>& ref)
{
    const int64_t s = cs.d * cs.h * cs.w;
    double err = 0.0;
    for(int64_t ni = 0; ni < cs.n; ++ni)
    {
        for(int64_t o = 0; o < outc; ++o)
        {
            for(int64_t si = 0; si < s; ++si)
            {
                const double v = got[static_cast<size_t>(actIndex(cl, outc, s, ni, o, si))];
                const double rv = ref[static_cast<size_t>((ni * outc + o) * s + si)];
                const double e = std::fabs(v - rv) / std::max(1.0, std::fabs(rv));
                err = std::isnan(e) ? INFINITY : std::max(err, e);
            }
        }
    }
    return err;
}

/// The split count the test runs a split variant at: the k-steps over at least two splits.
int64_t testSplits(const Case& cs, Dir dir, const Tile& t)
{
    const int64_t red = dir == Dir::FWD ? cs.c : cs.k;
    const int64_t steps = (red + t.bk - 1) / t.bk;
    return std::min<int64_t>(4, steps);
}

int runOne(jitkcContext_t* ctx,
           jitkcKernel_t* kern,
           const std::string& desc,
           const std::string& target,
           Dir dir,
           const std::string& dt,
           const Tile& t,
           const Case& cs,
           bool cl,
           int split,
           int* ran,
           const Form& f = EXACT)
{
    const Case kc = kernelCase(f, dir, cs);
    const auto [va, vb] = vectors(dir, kc, cl, operandBytes(f, dt));
    const Kernel kernel(ctx, kern, knobsJson(dir, dt, t, cl, va, vb, split, f), target);
    if(kernel.art == nullptr)
    {
        return kernel.unsupported ? 0 : 1;
    }
    const int64_t splits = split == 1 ? testSplits(kc, dir, t) : 1;
    if(split == 1 && splits < 2)
    {
        return 0;
    }
    const int64_t s = cs.d * cs.h * cs.w;
    const int64_t outc = dir == Dir::FWD ? cs.k : cs.c;
    const int64_t red = dir == Dir::FWD ? cs.c : cs.k;
    Buf in(dt, static_cast<size_t>(cs.n * red * s));
    Buf w(dt, static_cast<size_t>(cs.k * cs.c));
    const size_t outElems = static_cast<size_t>(cs.n * outc * s);
    Buf out(split == 1 ? std::string("f32") : dt, outElems * static_cast<size_t>(splits));
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&in, &w})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
        b->up();
    }
    HIP_OK(hipMemset(out.dev, 0x7f, out.host.size()));
    const Problem p = problemArgs(kc, splits);
    Operands ops;
    const bool operands = operandsOf(f, dir, cs, cl, in, w, ops);
    void* xp = dir == Dir::FWD ? ops.in : out.dev;
    void* yp = dir == Dir::FWD ? out.dev : ops.in;
    const std::string label
        = std::string(cl ? "nhwc" : "nchw") + (f.math.empty() ? "" : " " + f.name());
    if(!operands || !kernel.run(p, xp, ops.w, yp))
    {
        std::printf("%s %-4s %-4s %-24s %-34s split %d FAIL (check / launch)\n",
                    dirName(dir),
                    dt.c_str(),
                    label.c_str(),
                    t.name,
                    cs.name,
                    split);
        return 1;
    }
    out.down();
    const std::vector<uint8_t> first = out.host;
    if(!kernel.run(p, xp, ops.w, yp))
    {
        return 1;
    }
    out.down();
    const bool repeatable = first == out.host;
    // Split: the partials summed in split order (the reduce's association).
    std::vector<double> got(outElems);
    for(size_t i = 0; i < outElems; ++i)
    {
        if(split == 1)
        {
            float acc = 0.f;
            for(int64_t z = 0; z < splits; ++z)
            {
                acc += out.get(static_cast<size_t>(z) * outElems + i);
            }
            got[i] = acc;
        }
        else
        {
            got[i] = out.get(i);
        }
    }
    const auto ref = reference(dir, cs, cl, in, w);
    const double err = maxError(cs, cl, outc, got, ref);
    const bool ok
        = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, static_cast<long>(red))).ok(err)
          && repeatable;
    ++*ran;
    std::printf("%s %-4s %-4s %-24s %-34s split %d max err %.2e mean %.2e hash %016llx %s%s\n",
                dirName(dir),
                dt.c_str(),
                label.c_str(),
                t.name,
                cs.name,
                split,
                err,
                meanError(cs, cl, outc, got, ref),
                static_cast<unsigned long long>(fnv1a(first)),
                repeatable ? "" : "NOT REPEATABLE ",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// TF32 parity (JITKC_TEST_CASES=tf32parity): special operands through one form, each output printed as its bits, for
/// comparison across forms and GPUs. x is 0.25 and w 0.5 but for: output channel 1's weight at reduction channel 5 is
/// +Inf, output channel 2's at reduction channel 6 is 3.40e38 (between bf16's and TF32's overflow thresholds);
/// position 1 has x = +Inf at reduction channel 3, position 2 a NaN with only a low payload (0x7f800001), position 3
/// a denormal (1e-40) at reduction channel 5 (against the +Inf weight), position 4 x = 3.40e38 at reduction channel 4,
/// position 5 x = 0 at reduction channel 5 (0 x Inf). Exact fp32: p1 Inf, p2 NaN, p3 o1 Inf, p4 finite, p5 o1 NaN.
/// Every form must give each output the class of the f64 reference (NaN, Inf of its sign, finite; PyTorch's), and a
/// finite output within the form's tolerance row: the near-FLT_MAX operands (position 4, output channel 2) stay finite
/// in every form.
int runSpecialParity(jitkcContext_t* ctx,
                     jitkcKernel_t* kern,
                     const std::string& desc,
                     const std::string& target,
                     Dir dir,
                     const Form& f)
{
    const Case cs{"special parity", 1, 8, 8, 1, 1, 6};
    const Case kc = kernelCase(f, dir, cs);
    const int64_t s = cs.w;
    const int64_t outc = 8;
    const int64_t red = 8;
    const Tile t{"mma 64x64x32", "mma", 64, 64, 32, 2, 2, 2, "auto"};
    const auto [va, vb] = vectors(dir, kc, true, operandBytes(f, "f32"));
    const Kernel kernel(ctx, kern, knobsJson(dir, "f32", t, true, va, vb, 0, f), target);
    if(kernel.art == nullptr)
    {
        return kernel.unsupported ? 0 : 1;
    }
    Buf in("f32", static_cast<size_t>(s * red));
    Buf w("f32", static_cast<size_t>(cs.k * cs.c));
    Buf out("f32", static_cast<size_t>(s * outc));
    for(size_t i = 0; i < in.n; ++i)
    {
        in.set(i, 0.25f);
    }
    for(size_t i = 0; i < w.n; ++i)
    {
        w.set(i, 0.5f);
    }
    const auto wAt = [&](int64_t o, int64_t q) {
        return static_cast<size_t>(dir == Dir::FWD ? o * cs.c + q : q * cs.c + o);
    };
    const auto xAt = [&](int64_t pos, int64_t q) { return static_cast<size_t>(pos * red + q); };
    const float inf = std::numeric_limits<float>::infinity();
    const float nearMax = 3.40e38f;
    uint32_t lowNan = 0x7f800001u;
    float nanLow = 0.f;
    std::memcpy(&nanLow, &lowNan, 4);
    w.set(wAt(1, 5), inf);
    w.set(wAt(2, 6), nearMax);
    in.set(xAt(1, 3), inf);
    in.set(xAt(2, 3), nanLow);
    in.set(xAt(3, 5), 1e-40f);
    in.set(xAt(4, 4), nearMax);
    in.set(xAt(5, 5), 0.f);
    in.up();
    w.up();
    HIP_OK(hipMemset(out.dev, 0x7f, out.host.size()));
    Operands ops;
    if(!operandsOf(f, dir, cs, true, in, w, ops))
    {
        return 1;
    }
    void* xp = dir == Dir::FWD ? ops.in : out.dev;
    void* yp = dir == Dir::FWD ? out.dev : ops.in;
    if(!kernel.run(problemArgs(kc, 1), xp, ops.w, yp))
    {
        return 1;
    }
    out.down();
    const double tol = policy::tolerance(desc, "dot", "f32", static_cast<long>(red));
    int bad = 0;
    for(int64_t pos = 0; pos < 6; ++pos)
    {
        for(int64_t o = 0; o < outc; ++o)
        {
            double want = 0.0;
            for(int64_t q = 0; q < red; ++q)
            {
                want += static_cast<double>(in.get(xAt(pos, q)))
                        * static_cast<double>(w.get(wAt(o, q)));
            }
            const double got = out.get(static_cast<size_t>(pos * outc + o));
            const bool same
                = std::isnan(want) ? std::isnan(got)
                  : std::isinf(want)
                      ? got == want
                      : std::isfinite(got)
                            && std::fabs(got - want) / std::max(1.0, std::fabs(want)) <= tol;
            if(!same)
            {
                std::printf("parity %s %s position %lld output %lld: %g, want %g FAIL\n",
                            dirName(dir),
                            f.name("exact").c_str(),
                            static_cast<long long>(pos),
                            static_cast<long long>(o),
                            got,
                            want);
                ++bad;
            }
        }
        std::printf("parity %s %s target %s position %lld o0..o2:",
                    dirName(dir),
                    f.name("exact").c_str(),
                    target.c_str(),
                    static_cast<long long>(pos));
        for(int64_t o = 0; o < 3; ++o)
        {
            uint32_t bits = 0;
            const float v = out.get(static_cast<size_t>(pos * outc + o));
            std::memcpy(&bits, &v, 4);
            std::printf(" %08x (%g)", bits, static_cast<double>(v));
        }
        std::printf("\n");
    }
    std::printf("parity %s %s special operands %s\n",
                dirName(dir),
                f.name("exact").c_str(),
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}

/// NaN and Inf follow PyTorch: a NaN in one input position makes exactly that position's outputs NaN; an Inf
/// weight times a zero input is NaN in that output channel; other outputs stay finite. Channels-last f32 and
/// f16, the default matrix-core tile (or fma where the target has none), a ragged tile.
int runSpecialValues(jitkcContext_t* ctx,
                     jitkcKernel_t* kern,
                     const std::string& target,
                     Dir dir,
                     const std::string& dt,
                     int* ran,
                     const Form& f = EXACT)
{
    const Case cs{"special values", 2, 24, 40, 1, 5, 7};
    const Case kc = kernelCase(f, dir, cs);
    const int64_t s = cs.d * cs.h * cs.w;
    const int64_t outc = dir == Dir::FWD ? cs.k : cs.c;
    const int64_t red = dir == Dir::FWD ? cs.c : cs.k;
    for(const Tile& t : {Tile{"mma 64x64x32", "mma", 64, 64, 32, 2, 2, 2, "auto"},
                         Tile{"fma 64x64x16", "fma", 64, 64, 16, 1, 1, 2, "auto"}})
    {
        if(!f.math.empty() && t.atom == "fma")
        {
            continue; // the TF32-class descriptors have matrix-core tiles only
        }
        const auto [va, vb] = vectors(dir, kc, true, operandBytes(f, dt));
        const Kernel kernel(ctx, kern, knobsJson(dir, dt, t, true, va, vb, 0, f), target);
        if(kernel.art == nullptr)
        {
            if(kernel.unsupported)
            {
                continue;
            }
            return 1;
        }
        Buf in(dt, static_cast<size_t>(cs.n * red * s));
        Buf w(dt, static_cast<size_t>(cs.k * cs.c));
        Buf out(dt, static_cast<size_t>(cs.n * outc * s));
        for(size_t i = 0; i < in.n; ++i)
        {
            in.set(i, 0.25f);
        }
        for(size_t i = 0; i < w.n; ++i)
        {
            w.set(i, 0.5f);
        }
        // NaN at position (n 1, s 9) on reduction channel 3; reduction channel 5 is zero at position (n 0, s 4)
        // and its weight to output channel 2 is Inf.
        const int64_t nanPos = 1 * s + 9;
        const int64_t zeroPos = 4;
        in.set(static_cast<size_t>(nanPos * red + 3), std::numeric_limits<float>::quiet_NaN());
        in.set(static_cast<size_t>(zeroPos * red + 5), 0.f);
        const int64_t infOut = 2;
        w.set(static_cast<size_t>(dir == Dir::FWD ? infOut * cs.c + 5 : 5 * cs.c + infOut),
              std::numeric_limits<float>::infinity());
        in.up();
        w.up();
        HIP_OK(hipMemset(out.dev, 0x7f, out.host.size()));
        Operands ops;
        if(!operandsOf(f, dir, cs, true, in, w, ops))
        {
            return 1;
        }
        void* xp = dir == Dir::FWD ? ops.in : out.dev;
        void* yp = dir == Dir::FWD ? out.dev : ops.in;
        if(!kernel.run(problemArgs(kc, 1), xp, ops.w, yp))
        {
            return 1;
        }
        out.down();
        int bad = 0;
        for(int64_t pos = 0; pos < cs.n * s; ++pos)
        {
            for(int64_t o = 0; o < outc; ++o)
            {
                const float v = out.get(static_cast<size_t>(pos * outc + o));
                // Expected: NaN at the NaN position; at every position channel o == infOut is Inf (0.25 x Inf),
                // except NaN at the zero position (0 x Inf) and the NaN position.
                bool wantNan = pos == nanPos || (o == infOut && pos == zeroPos);
                bool wantInf = !wantNan && o == infOut;
                const bool okv = wantNan ? std::isnan(v)
                                         : (wantInf ? std::isinf(v) && v > 0 : std::isfinite(v));
                bad += okv ? 0 : 1;
            }
        }
        ++*ran;
        std::printf("%s %-4s nhwc%s %-24s %-34s %s\n",
                    dirName(dir),
                    dt.c_str(),
                    f.math.empty() ? "" : (" " + f.name()).c_str(),
                    t.name,
                    "NaN / Inf like PyTorch",
                    bad == 0 ? "PASS" : "FAIL");
        if(bad != 0)
        {
            return 1;
        }
    }
    return 0;
}

/// A channels-last activation past element 2^31: the A window of the last tiles starts past it (64-bit base,
/// 32-bit offsets inside). The activation read is 1.0 everywhere but its last 256 positions (random, uploaded);
/// those positions' outputs are checked against the reference, and the first positions' too (the sum of a
/// filter row). Forward reads x of N 1 x 4096 x 4100 positions x 128 channels; backward data reads dy likewise.
int runLargeOffsets(jitkcContext_t* ctx,
                    jitkcKernel_t* kern,
                    const std::string& desc,
                    const std::string& target,
                    Dir dir,
                    const std::string& dt,
                    int* ran)
{
    const int64_t eb = dt == "f32" ? 4 : 2;
    const Case cs = dir == Dir::FWD ? Case{"input past element 2^31", 1, 128, 8, 1, 4096, 4100}
                                    : Case{"dy past element 2^31", 1, 8, 128, 1, 4096, 4100};
    const int64_t s = cs.d * cs.h * cs.w;
    const int64_t outc = dir == Dir::FWD ? cs.k : cs.c;
    const int64_t red = dir == Dir::FWD ? cs.c : cs.k;
    const int64_t inElems = cs.n * red * s;
    const int64_t outElems = cs.n * outc * s;
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    HIP_OK(hipMemGetInfo(&freeBytes, &totalBytes));
    const auto need = static_cast<size_t>((inElems + outElems) * eb) + (size_t{1} << 30);
    if(freeBytes < need)
    {
        std::printf("%s %-4s %-34s skipped (needs %zu MiB of device memory)\n",
                    dirName(dir),
                    dt.c_str(),
                    cs.name,
                    need >> 20);
        return 0;
    }
    const Tile t{"mma 128x64x32", "mma", 128, 64, 32, 2, 2, 2};
    const Tile f{"fma 64x64x16", "fma", 64, 64, 16, 1, 1, 2};
    const auto [va, vb] = vectors(dir, cs, true, eb);
    auto kernel
        = std::make_unique<Kernel>(ctx, kern, knobsJson(dir, dt, t, true, va, vb, 0), target);
    if(kernel->art == nullptr && kernel->unsupported)
    {
        kernel
            = std::make_unique<Kernel>(ctx, kern, knobsJson(dir, dt, f, true, va, vb, 0), target);
    }
    if(kernel->art == nullptr)
    {
        return 1;
    }
    void* inDev = nullptr;
    void* outDev = nullptr;
    HIP_OK(hipMalloc(&inDev, static_cast<size_t>(inElems * eb)));
    HIP_OK(hipMalloc(&outDev, static_cast<size_t>(outElems * eb)));
    constexpr int64_t TAIL = 256;
    const int64_t tail0 = s - TAIL; // positions (n is 1)
    // Emulated: the kernel takes no strides (packed activation), so the tensor stays past element 2^31, but only
    // the checked positions are touched (the first TAIL set to 1.0, the last TAIL uploaded below, both outputs'
    // ranges poisoned); the other positions read the input as allocated and are never checked.
    const bool emu = emuCases();
    // 1.0 everywhere (emulated: on the first TAIL positions), as raw bits.
    const auto ones = static_cast<size_t>(emu ? TAIL * red : inElems);
    if(eb == 4)
    {
        HIP_OK(hipMemsetD32(static_cast<hipDeviceptr_t>(inDev), 0x3f800000u, ones));
    }
    else
    {
        HIP_OK(
            hipMemsetD16(static_cast<hipDeviceptr_t>(inDev), dt == "f16" ? 0x3c00 : 0x3f80, ones));
    }
    if(emu)
    {
        for(const int64_t pos : {int64_t{0}, tail0})
        {
            HIP_OK(hipMemset(static_cast<uint8_t*>(outDev) + pos * outc * eb,
                             0x7f,
                             static_cast<size_t>(TAIL * outc * eb)));
        }
    }
    else
    {
        HIP_OK(hipMemset(outDev, 0x7f, static_cast<size_t>(outElems * eb)));
    }
    Buf tail(dt, static_cast<size_t>(TAIL * red));
    Buf w(dt, static_cast<size_t>(cs.k * cs.c));
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&tail, &w})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
    }
    w.up();
    auto* inBytes = static_cast<uint8_t*>(inDev);
    HIP_OK(hipMemcpy(
        inBytes + tail0 * red * eb, tail.host.data(), tail.host.size(), hipMemcpyHostToDevice));
    void* xp = dir == Dir::FWD ? inDev : outDev;
    void* yp = dir == Dir::FWD ? outDev : inDev;
    const bool launched = kernel->run(problemArgs(cs, 1), xp, w.dev, yp);
    Buf head(dt, static_cast<size_t>(TAIL * outc));
    Buf last(dt, static_cast<size_t>(TAIL * outc));
    auto* outBytes = static_cast<uint8_t*>(outDev);
    HIP_OK(hipMemcpy(head.host.data(), outBytes, head.host.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(
        last.host.data(), outBytes + tail0 * outc * eb, last.host.size(), hipMemcpyDeviceToHost));
    (void)hipFree(inDev);
    (void)hipFree(outDev);
    if(!launched)
    {
        std::printf("%s %-4s %-34s FAIL (check / launch)\n", dirName(dir), dt.c_str(), cs.name);
        return 1;
    }
    double err = 0.0;
    for(int64_t pi = 0; pi < TAIL; ++pi)
    {
        for(int64_t o = 0; o < outc; ++o)
        {
            double refTail = 0.0;
            double refHead = 0.0;
            for(int64_t q = 0; q < red; ++q)
            {
                const double b
                    = w.get(static_cast<size_t>(dir == Dir::FWD ? o * cs.c + q : q * cs.c + o));
                refTail += static_cast<double>(tail.get(static_cast<size_t>(pi * red + q))) * b;
                refHead += b;
            }
            const double gt = last.get(static_cast<size_t>(pi * outc + o));
            const double gh = head.get(static_cast<size_t>(pi * outc + o));
            for(const auto& [g, r] :
                {std::pair<double, double>{gt, refTail}, std::pair<double, double>{gh, refHead}})
            {
                const double e = std::fabs(g - r) / std::max(1.0, std::fabs(r));
                err = std::isnan(e) ? INFINITY : std::max(err, e);
            }
        }
    }
    const bool ok
        = policy::ErrorBudget(policy::tolerance(desc, "dot", dt, static_cast<long>(red))).ok(err);
    ++*ran;
    std::printf("%s %-4s nhwc %-24s %-34s max err %.2e %s\n",
                dirName(dir),
                dt.c_str(),
                "large",
                cs.name,
                err,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// The emulator's class of a (direction, dtype, tile, layout) config. Every direction, dtype and layout runs on the
/// default matrix-core tile (two LDS buffers, 2 x 2 waves; the other tile sizes collapse into it); the one-stage
/// pipeline and the one-wave tile run once per element width (f32's exact K4 atom, 16-bit K32). fma runs f32 in
/// every direction and layout, and f16 and bf16 in both layouts forward (backward reads the filter transposed,
/// which f32 covers in both layouts).
std::string emuClass(Dir dir, const std::string& dt, const Tile& t, bool cl)
{
    const std::string layout = cl ? " nhwc" : " nchw";
    if(t.atom == "fma")
    {
        return dt == "f32" ? std::string("fma ") + dirName(dir) + " f32" + layout
                           : "fma 16-bit " + dt + layout;
    }
    if(t.stages == 1)
    {
        return std::string("mma one stage ") + (dt == "f32" ? "f32" : "16-bit");
    }
    if(t.wm * t.wn == 1)
    {
        return std::string("mma one wave ") + (dt == "f32" ? "f32" : "16-bit");
    }
    return std::string("mma ") + dirName(dir) + " " + dt + layout;
}

/// Whether the compiled kernel says it is a Stream-K tile (artifact note conv_gemm.stream_k is an object).
bool streamKNote(const jitkcArtifact_t* art)
{
    const std::string meta = jitkcArtifactMetadataJson(art);
    const std::string key = "\"conv_gemm.stream_k\"";
    const size_t at = meta.find(key);
    if(at == std::string::npos)
    {
        return false;
    }
    const size_t value = meta.find_first_not_of(" \t\n:", at + key.size());
    return value != std::string::npos && meta[value] == '{';
}

/// Stream-K tail (DESIGN.md): the f32 two-stage tiles sum in fixed chunks, so their tail tiles computed in pieces
/// (stage unit: piece 0 the running total of its chunks, a later piece each chunk's sum apart) and summed in chunk
/// order (stage reduce) give the bits of the same tiles computed whole. Main on every tile against main on all but
/// the last 3 tiles, unit on a 3 x c grid and reduce on 3 x RG workgroups, for c = 2, 3 and every chunk; the
/// outputs must be byte-equal. The chunked twin serves reductions of 64 k-tiles or more: 1040 and 1056 (7 chunks
/// of 10 k-tiles); forward's ends in a depth-padding tile (65 k-tiles of 16 rounded to 66).
int runStreamK(jitkcContext_t* ctx,
               jitkcKernel_t* kern,
               const std::string& target,
               Dir dir,
               int* ran,
               const Form& f = EXACT)
{
    const Case cs{"stream-k tail", 3, 1040, 1056, 1, 11, 13};
    const Case kc = kernelCase(f, dir, cs);
    const Tile t{"mma 128x64x16 two stage", "mma", 128, 64, 16, 2, 2, 2, "auto"};
    const int64_t s = cs.d * cs.h * cs.w;
    const int64_t outc = dir == Dir::FWD ? cs.k : cs.c;
    const int64_t red = dir == Dir::FWD ? kc.c : kc.k; // the kernel's reduction (its chunks)
    const std::string what = f.math.empty() ? "f32 " : "f32 " + f.name() + " ";
    int failures = 0;
    for(const bool cl : {true, false})
    {
        const auto [va, vb] = vectors(dir, kc, cl, operandBytes(f, "f32"));
        std::string knobs = knobsJson(dir, "f32", t, cl, va, vb, 0, f);
        knobs.pop_back();
        knobs += R"(, "chunk": 1)"; // the chunked twin
        const Kernel main(ctx, kern, knobs + "}", target);
        const Kernel unit(ctx, kern, knobs + R"(, "stage": "unit"})", target);
        const Kernel reduce(ctx, kern, knobs + R"(, "stage": "reduce"})", target);
        if(main.art == nullptr || unit.art == nullptr || reduce.art == nullptr)
        {
            if(main.unsupported)
            {
                continue; // no f32 matrix atom on this target
            }
            ++failures;
            continue;
        }
        if(!streamKNote(main.art))
        {
            std::printf("%s %s%-4s %-24s stream-k: not a chunked tile here, skipped\n",
                        dirName(dir),
                        what.c_str(),
                        cl ? "nhwc" : "nchw",
                        t.name);
            continue;
        }
        // The kernel's chunks: kper k-tiles rounded to the depth (2), chunks of align_up(max(ceil(kper / 8), 4), 2).
        const int64_t kper = ((red + t.bk - 1) / t.bk + 1) / 2 * 2;
        const int64_t chunk = (std::max<int64_t>((kper + 7) / 8, 4) + 1) / 2 * 2;
        const int64_t nchunks = (kper + chunk - 1) / chunk;
        const int64_t rows = cl ? cs.n * s : outc;
        const int64_t cols = cl ? outc : cs.n * s;
        const int64_t tiles = ((rows + t.bm - 1) / t.bm) * ((cols + t.bn - 1) / t.bn);
        const int64_t tail = 3;
        const int64_t rg = static_cast<int64_t>(t.bm) * t.bn / (t.wm * t.wn * 64 * 4);
        Buf in("f32", static_cast<size_t>(cs.n * (dir == Dir::FWD ? cs.c : cs.k) * s));
        Buf w("f32", static_cast<size_t>(cs.k * cs.c));
        const size_t outElems = static_cast<size_t>(cs.n * outc * s);
        Buf whole("f32", outElems);
        std::mt19937 rng(23);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for(Buf* b : {&in, &w})
        {
            for(size_t i = 0; i < b->n; ++i)
            {
                b->set(i, u(rng));
            }
            b->up();
        }
        HIP_OK(hipMemset(whole.dev, 0x7f, whole.host.size()));
        const Problem p = problemArgs(kc, 1);
        const bool fwd = dir == Dir::FWD;
        Operands ops;
        bool ok = operandsOf(f, dir, cs, cl, in, w, ops)
                  && main.run(p, fwd ? ops.in : whole.dev, ops.w, fwd ? whole.dev : ops.in);
        whole.down();
        std::vector<double> got(outElems);
        for(size_t i = 0; i < outElems; ++i)
        {
            got[i] = whole.get(i);
        }
        const double err = maxError(cs, cl, outc, got, reference(dir, cs, cl, in, w));
        for(int64_t pieces = 2; pieces <= nchunks; ++pieces)
        {
            if(pieces != 2 && pieces != 3 && pieces != nchunks)
            {
                continue;
            }
            const int64_t partials = nchunks - nchunks / pieces + 1;
            Buf split("f32", outElems);
            Buf work("f32", static_cast<size_t>(64 + tail * partials * t.bm * t.bn));
            HIP_OK(hipMemset(split.dev, 0x7f, split.host.size()));
            HIP_OK(hipMemset(work.dev, 0x7f, work.host.size()));
            bool run = ok
                       && main.runOnGrid(p,
                                         fwd ? ops.in : split.dev,
                                         ops.w,
                                         fwd ? split.dev : ops.in,
                                         static_cast<unsigned int>(tiles - tail));
            run = run
                  && unit.runOnGrid(p,
                                    fwd ? ops.in : work.dev,
                                    ops.w,
                                    fwd ? work.dev : ops.in,
                                    static_cast<unsigned int>(tail),
                                    static_cast<unsigned int>(pieces));
            run = run
                  && reduce.runOnGrid(p,
                                      fwd ? work.dev : split.dev,
                                      ops.w,
                                      fwd ? split.dev : work.dev,
                                      static_cast<unsigned int>(tail * rg));
            split.down();
            const bool same = run && whole.host == split.host;
            ++*ran;
            std::printf("%s %s%-4s %-24s stream-k: %lld tiles, tail 3 x %lld pieces of %lld "
                        "chunks: %s (max err "
                        "%.2e)\n",
                        dirName(dir),
                        what.c_str(),
                        cl ? "nhwc" : "nchw",
                        t.name,
                        static_cast<long long>(tiles),
                        static_cast<long long>(pieces),
                        static_cast<long long>(nchunks),
                        same ? "bit-equal PASS" : "FAIL",
                        err);
            failures += same ? 0 : 1;
        }
    }
    return failures;
}

/// The TF32-class siblings: conv_gemm_{fwd,bwd}_tf32 (bf16x3, after conv_tf32_split) and _xf32 (xf32), each on the
/// matrix-core tiles of its dtype class (bf16x3: the 16-bit tiles; xf32: the f32 ones), every case and layout,
/// split-K, NaN / Inf and the Stream-K tail; a target without the form's atoms compiles nothing (skipped).
/// JITKC_TEST_CASES=streamk: the Stream-K runs only.
int runTf32Forms(jitkcContext_t* ctx,
                 const std::string& root,
                 const std::string& target,
                 EmuSample& sample,
                 int* ran)
{
    const bool streamKOnly
        = jitkc::getEnv("JITKC_TEST_CASES") == std::optional<std::string>("streamk");
    const std::string splitDesc
        = root + "/common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json";
    jitkcKernel_t* splitKern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, splitDesc.c_str(), &splitKern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", splitDesc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    int failures = 0;
    {
        const Kernel split(ctx, splitKern, "{}", target);
        if(split.art == nullptr)
        {
            ++failures;
        }
        for(const Dir dir : {Dir::FWD, Dir::BWD})
        {
            for(const char* form : {"bf16x3", "bf16x3 in registers", "xf32"})
            {
                const std::string formName = form;
                const bool registers = formName == "bf16x3 in registers";
                const std::string math = registers ? "bf16x3" : formName;
                const Form f{math, split.art, registers ? "f32" : ""};
                const std::string name = std::string("conv_gemm_") + dirName(dir)
                                         + (math == "bf16x3" ? "_tf32" : "_xf32");
                const std::string desc = root + "/gemm/kernels/conv_gemm/" + name + ".jitkcd.json";
                jitkcKernel_t* kern = nullptr;
                if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
                {
                    std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
                    ++failures;
                    continue;
                }
                if(!streamKOnly)
                {
                    for(Tile t : tiles(math == "bf16x3" ? "bf16" : "f32"))
                    {
                        // In registers: half the f32 channels a k-step (3 x bk bf16 LDS columns).
                        t.bk = registers && t.bk > 16 ? t.bk / 2 : t.bk;
                        for(const bool cl : {true, false})
                        {
                            if(t.atom != "mma"
                               || !sample.keep(formName + " " + emuClass(dir, "f32", t, cl)))
                            {
                                continue;
                            }
                            for(const Case& cs : cases())
                            {
                                failures += runOne(
                                    ctx, kern, desc, target, dir, "f32", t, cs, cl, 0, ran, f);
                            }
                            for(const Case& cs : {cases()[0], cases()[6]})
                            {
                                failures += runOne(
                                    ctx, kern, desc, target, dir, "f32", t, cs, cl, 1, ran, f);
                            }
                        }
                    }
                    failures += runSpecialValues(ctx, kern, target, dir, "f32", ran, f);
                }
                if(streamKOnly || !emuCases())
                {
                    failures += runStreamK(ctx, kern, target, dir, ran, f);
                }
                jitkcKernelDestroy(kern);
            }
        }
    }
    jitkcKernelDestroy(splitKern);
    return failures;
}

/// JITKC_TEST_CASES=tf32parity: the exact f32 tile, bf16x3 and xf32 (where the target has it) on one knob vector
/// (128 x 64 x 32, two stages) for the 2-D and the long-reduction cases, both directions and layouts (max and mean
/// error, output hash: compare across GPUs), then the special operands (runSpecialParity).
int runTf32Parity(jitkcContext_t* ctx, const std::string& root, const std::string& target, int* ran)
{
    const std::string splitDesc
        = root + "/common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json";
    jitkcKernel_t* splitKern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, splitDesc.c_str(), &splitKern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", splitDesc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    int failures = 0;
    {
        const Kernel split(ctx, splitKern, "{}", target);
        const Tile t{"mma 128x64x32", "mma", 128, 64, 32, 2, 2, 2, "auto"};
        for(const Dir dir : {Dir::FWD, Dir::BWD})
        {
            for(const char* suffix : {"", "_tf32", "_xf32"})
            {
                const std::string sfx = suffix;
                const Form f{sfx.empty() ? "" : (sfx == "_tf32" ? "bf16x3" : "xf32"), split.art};
                const std::string desc = root + "/gemm/kernels/conv_gemm/conv_gemm_" + dirName(dir)
                                         + sfx + ".jitkcd.json";
                jitkcKernel_t* kern = nullptr;
                if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
                {
                    ++failures;
                    continue;
                }
                for(const bool cl : {true, false})
                {
                    for(const Case& cs : {cases()[0], cases()[6]})
                    {
                        failures
                            += runOne(ctx, kern, desc, target, dir, "f32", t, cs, cl, 0, ran, f);
                    }
                }
                failures += runSpecialParity(ctx, kern, desc, target, dir, f);
                jitkcKernelDestroy(kern);
            }
        }
    }
    jitkcKernelDestroy(splitKern);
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
    jitkc_test::requireJit(ctx, "test_conv_gemm");
    int failures = 0;
    int ran = 0;
    if(jitkc::getEnv("JITKC_TEST_CASES") == std::optional<std::string>("tf32parity"))
    {
        failures = runTf32Parity(ctx, root, target, &ran);
        jitkcContextDestroy(ctx);
        std::printf("%d runs, %s\n", ran, failures != 0 || ran == 0 ? "FAILED" : "ALL PASS");
        return failures != 0 || ran == 0 ? 1 : 0;
    }
    EmuSample sample;
    for(const Dir dir : {Dir::FWD, Dir::BWD})
    {
        const std::string name = std::string("conv_gemm_") + dirName(dir);
        const std::string desc = root + "/gemm/kernels/conv_gemm/" + name + ".jitkcd.json";
        jitkcKernel_t* kern = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
            ++failures;
            continue;
        }
        // JITKC_TEST_CASES=streamk: only the Stream-K bit-equality runs (a short device check).
        if(jitkc::getEnv("JITKC_TEST_CASES") == std::optional<std::string>("streamk"))
        {
            failures += runStreamK(ctx, kern, target, dir, &ran);
            jitkcKernelDestroy(kern);
            continue;
        }
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            for(const Tile& t : tiles(dt))
            {
                for(const bool cl : {true, false})
                {
                    if(!sample.keep(emuClass(dir, dt, t, cl)))
                    {
                        continue;
                    }
                    for(const Case& cs : cases())
                    {
                        failures += runOne(ctx, kern, desc, target, dir, dt, t, cs, cl, 0, &ran);
                    }
                    // Split-K on the cases with a reduction of several k-steps.
                    for(const Case& cs : {cases()[0], cases()[6]})
                    {
                        failures += runOne(ctx, kern, desc, target, dir, dt, t, cs, cl, 1, &ran);
                    }
                }
            }
            failures += runSpecialValues(ctx, kern, target, dir, dt, &ran);
            if(dt == "f32" && !emuCases())
            {
                failures += runStreamK(ctx, kern, target, dir, &ran);
            }
            // Emulated: one large run (forward f16 on the matrix-core tile); both directions read the
            // channels-last activation as operand A through the same 64-bit window base.
            if(!emuCases() || (dir == Dir::FWD && dt == "f16"))
            {
                failures += runLargeOffsets(ctx, kern, desc, target, dir, dt, &ran);
            }
        }
        jitkcKernelDestroy(kern);
    }
    failures += runTf32Forms(ctx, root, target, sample, &ran);
    jitkcContextDestroy(ctx);
    sample.report("conv_gemm (direction, dtype, tile, layout)");
    if(ran == 0)
    {
        std::printf("no case ran on %s: FAILED\n", target.c_str());
        return 1;
    }
    std::printf("%d runs, %s\n", ran, failures != 0 ? "FAILED" : "ALL PASS");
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
