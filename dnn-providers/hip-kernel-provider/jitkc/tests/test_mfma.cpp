// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-ctest: dir=tests
// std.mfma on the device, against CPU references.
//   jitkc_test_mfma <tests dir> [target]
//
// 1. Every MFMA form std.mfma describes (tests/mfma/mfma_form.jitkc: one atom on one wave, C = A B^T): on a
//    target that has the form, the result matches a double-precision CPU product, once with small integers
//    (exact: every lane-map, K-split or block error shows) and once with random values of the element type
//    (within the f32-accumulation bound; xf32 rounds its inputs to TF32 on both sides). On a target that lacks
//    the form, the compile must decline (UNSUPPORTED), never fail or succeed.
// 2. A GEMM tile through std.block.gemm over the target's default std.mma atom (tests/kernels/gemm_blocks,
//    128 x 128 x 256, f16 and bf16; on gfx908 bf16 is the CDNA1 32x32x4 form): integer inputs must give the
//    exact product bit for bit; random inputs must stay within the rounding bound. Each run prints an FNV-1a
//    hash of the output bits; the integer runs' hash equals the CPU's on every target, so gfx908 and gfx90a
//    agree bit for bit.
// gfx1250 (no MFMA, its own WMMA atoms) runs part 2 only: std.block.gemm over its std.mma atom.
// Exit 77 (skipped) on any other target without MFMA.
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/test_util.h"

using jitkc_test::Buf;

namespace
{

struct Form
{
    const char* ab;
    const char* shape;
    int sparse;
    int pat;
    std::vector<const char*> targets; // base processors that have it
};

const std::vector<const char*> ALL_MFMA = {"gfx908", "gfx90a", "gfx942", "gfx950"};
const std::vector<const char*> NO_908 = {"gfx90a", "gfx942", "gfx950"};
const std::vector<const char*> CDNA1_BF16 = {"gfx908", "gfx90a"};
const std::vector<const char*> ONLY_942 = {"gfx942"};
const std::vector<const char*> ONLY_950 = {"gfx950"};
const std::vector<const char*> SPARSE = {"gfx942", "gfx950"};

std::vector<Form> forms()
{
    return {
        {.ab = "f16", .shape = "32x32x8", .sparse = 0, .pat = 0, .targets = ALL_MFMA},
        {.ab = "f16", .shape = "16x16x16", .sparse = 0, .pat = 0, .targets = ALL_MFMA},
        {.ab = "f16", .shape = "4x4x4", .sparse = 0, .pat = 0, .targets = ALL_MFMA},
        {.ab = "bf16", .shape = "32x32x8", .sparse = 0, .pat = 0, .targets = NO_908},
        {.ab = "bf16", .shape = "16x16x16", .sparse = 0, .pat = 0, .targets = NO_908},
        {.ab = "bf16", .shape = "4x4x4", .sparse = 0, .pat = 0, .targets = NO_908},
        {.ab = "bf16", .shape = "32x32x4", .sparse = 0, .pat = 0, .targets = CDNA1_BF16},
        {.ab = "bf16", .shape = "16x16x8", .sparse = 0, .pat = 0, .targets = CDNA1_BF16},
        {.ab = "f32", .shape = "32x32x2", .sparse = 0, .pat = 0, .targets = ALL_MFMA},
        {.ab = "f32", .shape = "16x16x4", .sparse = 0, .pat = 0, .targets = ALL_MFMA},
        {.ab = "xf32", .shape = "32x32x4", .sparse = 0, .pat = 0, .targets = ONLY_942},
        {.ab = "xf32", .shape = "16x16x8", .sparse = 0, .pat = 0, .targets = ONLY_942},
        {.ab = "f16", .shape = "32x32x16", .sparse = 0, .pat = 0, .targets = ONLY_950},
        {.ab = "f16", .shape = "16x16x32", .sparse = 0, .pat = 0, .targets = ONLY_950},
        {.ab = "bf16", .shape = "32x32x16", .sparse = 0, .pat = 0, .targets = ONLY_950},
        {.ab = "bf16", .shape = "16x16x32", .sparse = 0, .pat = 0, .targets = ONLY_950},
        {.ab = "f16", .shape = "16x16x32", .sparse = 1, .pat = 0, .targets = SPARSE},
        {.ab = "f16", .shape = "16x16x32", .sparse = 1, .pat = 1, .targets = SPARSE},
        {.ab = "f16", .shape = "16x16x32", .sparse = 1, .pat = 2, .targets = SPARSE},
        {.ab = "bf16", .shape = "16x16x32", .sparse = 1, .pat = 0, .targets = SPARSE},
        {.ab = "bf16", .shape = "16x16x32", .sparse = 1, .pat = 1, .targets = SPARSE},
        {.ab = "bf16", .shape = "16x16x32", .sparse = 1, .pat = 2, .targets = SPARSE},
    };
}

// The sparse patterns of mfma_form.jitkc (POS): kept positions in K groups 0 and 1 of each 8.
const std::array<std::array<int, 4>, 3> POS = {{{0, 1, 2, 3}, {0, 2, 1, 3}, {1, 3, 0, 1}}};

std::string baseName(const std::string& t)
{
    const size_t c = t.find(':');
    return c == std::string::npos ? t : t.substr(0, c);
}

bool listed(const std::vector<const char*>& v, const std::string& t)
{
    for(const char* s : v)
    {
        if(t == s)
        {
            return true;
        }
    }
    return false;
}

uint64_t splitmix(uint64_t& s)
{
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Round-to-nearest-even to TF32 (10 mantissa bits); NaN quiet, inf kept (std.mfma Atom:round).
float tf32(float v)
{
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if((u & 0x7f800000u) == 0x7f800000u)
    {
        u |= (u & 0x7fffffu) != 0 ? 0x400000u : 0u;
    }
    else
    {
        u += 0xfffu + ((u >> 13) & 1u);
    }
    u &= 0xffffe000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

uint64_t fnv(const std::vector<uint8_t>& b)
{
    uint64_t h = 1469598103934665603ull;
    for(const uint8_t x : b)
    {
        h = (h ^ x) * 1099511628211ull;
    }
    return h;
}

struct Loaded
{
    jitkcArtifact_t* art = nullptr;
    hipModule_t mod{};
    hipFunction_t fn{};
};

// 0 compiled and loaded, 1 error, 2 declined (UNSUPPORTED).
int build(jitkcContext_t* ctx,
          const std::string& desc,
          const std::string& knobs,
          const std::string& target,
          Loaded& l,
          std::string& why)
{
    jitkcKernel_t* k = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &k, &d) != JITKC_STATUS_SUCCESS)
    {
        why = std::string("load: ") + jitkcDiagMessage(d);
        return 1;
    }
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(k, &kn);
    if(jitkcKnobsSetJson(kn, knobs.c_str(), &d) != JITKC_STATUS_SUCCESS)
    {
        why = std::string("knobs: ") + jitkcDiagMessage(d);
        return 1;
    }
    const jitkcStatus_t s = jitkcCompile(ctx, k, kn, target.c_str(), nullptr, &l.art, &d);
    jitkcKnobsDestroy(kn);
    jitkcKernelDestroy(k);
    if(s != JITKC_STATUS_SUCCESS)
    {
        why = jitkcDiagMessage(d);
        return s == JITKC_STATUS_UNSUPPORTED ? 2 : 1;
    }
    const void* co = nullptr;
    size_t cosz = 0;
    jitkcArtifactCodeObject(l.art, &co, &cosz);
    HIP_OK(hipModuleLoadData(&l.mod, co));
    HIP_OK(hipModuleGetFunction(&l.fn, l.mod, jitkcArtifactSymbol(l.art)));
    return 0;
}

void launch(Loaded& l, jitkcArgs_t* a)
{
    size_t ks = 0;
    jitkcArtifactPackKernargs(l.art, a, nullptr, 0, &ks, nullptr);
    std::vector<uint8_t> kbuf(ks);
    jitkcArtifactPackKernargs(l.art, a, kbuf.data(), ks, &ks, nullptr);
    std::array<uint32_t, 3> grid{};
    std::array<uint32_t, 3> block{};
    uint32_t lds = 0;
    jitkcArtifactLaunchDims(l.art, a, grid.data(), block.data(), &lds, nullptr);
    std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                kbuf.data(),
                                HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                &ks,
                                HIP_LAUNCH_PARAM_END};
    HIP_OK(hipModuleLaunchKernel(l.fn,
                                 grid[0],
                                 grid[1],
                                 grid[2],
                                 block[0],
                                 block[1],
                                 block[2],
                                 lds,
                                 nullptr,
                                 nullptr,
                                 cfg.data()));
    HIP_OK(hipDeviceSynchronize());
}

void unload(Loaded& l)
{
    (void)hipModuleUnload(l.mod);
    jitkcArtifactDestroy(l.art);
}

struct Dims
{
    int m, n, k, blocks;
};

Dims dims(const Form& f)
{
    // "MxNxK" (no sscanf: MSVC deprecates it, policy/portability.md).
    std::array<int, 3> mnk{};
    const char* p = f.shape;
    for(int& v : mnk)
    {
        char* end = nullptr;
        v = static_cast<int>(std::strtol(p, &end, 10));
        p = *end == 'x' ? end + 1 : end;
    }
    const int m = mnk[0];
    const int n = mnk[1];
    const int k = mnk[2];
    return {.m = m, .n = n, .k = k, .blocks = m == 4 ? 16 : 1};
}

// One form, one data set: 0 pass, 1 fail.
int runForm(Loaded& l, const Form& f, bool exact, uint64_t seed)
{
    const Dims d = dims(f);
    const std::string dt = std::string(f.ab) == "xf32" ? "f32" : f.ab;
    const int rows = d.m * d.blocks;
    const int cols = d.n * d.blocks;
    Buf a(dt, static_cast<size_t>(rows) * d.k);
    Buf b(dt, static_cast<size_t>(cols) * d.k);
    Buf c("f32", static_cast<size_t>(rows) * d.n);
    uint64_t s = seed;
    const auto value = [&](size_t i, int salt) {
        if(exact)
        {
            return static_cast<float>(
                static_cast<int>((i * (salt == 0 ? 7 : 5) + (salt == 0 ? 3 : 1)) % 9) - 4);
        }
        const double u = static_cast<double>(splitmix(s) >> 11) * 0x1.0p-53;
        return static_cast<float>(4.0 * u - 2.0);
    };
    for(size_t i = 0; i < a.n; ++i)
    {
        float v = value(i, 0);
        if(f.sparse != 0)
        {
            // keep only the pattern's positions in each group of 4 of each 8 K elements
            const int kk = static_cast<int>(i % static_cast<size_t>(d.k));
            const int g = (kk % 8) / 4;
            const int t = kk % 4;
            const auto& p = POS[static_cast<size_t>(f.pat)];
            if(t != p.at(static_cast<size_t>(g) * 2) && t != p.at((static_cast<size_t>(g) * 2) + 1))
            {
                v = 0.0f;
            }
        }
        a.set(i, v);
    }
    for(size_t i = 0; i < b.n; ++i)
    {
        b.set(i, value(i, 1));
    }
    for(size_t i = 0; i < c.n; ++i)
    {
        c.set(i, -12345.0f);
    }
    a.up();
    b.up();
    c.up();
    jitkcArgs_t* args = nullptr;
    jitkcArgsCreate(&args);
    jitkcArgsSetPtr(args, "a", a.dev);
    jitkcArgsSetPtr(args, "b", b.dev);
    jitkcArgsSetPtr(args, "c", c.dev);
    launch(l, args);
    jitkcArgsDestroy(args);
    c.down();
    const bool xf32 = std::string(f.ab) == "xf32";
    int bad = 0;
    for(int blk = 0; blk < d.blocks; ++blk)
    {
        for(int i = 0; i < d.m; ++i)
        {
            for(int j = 0; j < d.n; ++j)
            {
                double ref = 0.0;
                double mag = 0.0;
                for(int kk = 0; kk < d.k; ++kk)
                {
                    double x = a.get(static_cast<size_t>(blk * d.m + i) * d.k + kk);
                    double y = b.get(static_cast<size_t>(blk * d.n + j) * d.k + kk);
                    if(xf32)
                    {
                        x = tf32(static_cast<float>(x));
                        y = tf32(static_cast<float>(y));
                    }
                    ref += x * y;
                    mag += std::fabs(x * y);
                }
                const double got = c.get(static_cast<size_t>(blk * d.m + i) * d.n + j);
                const double tol = exact ? 0.0 : 2.0 * d.k * 0x1.0p-24 * mag + 1e-30;
                if(!(std::fabs(got - ref) <= tol))
                {
                    if(bad < 3)
                    {
                        std::printf("    block %d C[%d][%d]: got %.9g want %.9g (tol %.3g)\n",
                                    blk,
                                    i,
                                    j,
                                    got,
                                    ref,
                                    tol);
                    }
                    ++bad;
                }
            }
        }
    }
    std::printf("    %-6s %-8s%s %s: %s (%zu outputs, hash %016llx)\n",
                f.ab,
                f.shape,
                f.sparse != 0 ? (" sparse pat " + std::to_string(f.pat)).c_str() : "",
                exact ? "integers" : "random",
                bad != 0 ? "FAIL" : "PASS",
                c.n,
                static_cast<unsigned long long>(fnv(c.host)));
    return static_cast<int>(bad != 0);
}

const char* outcome(int r)
{
    if(r == 0)
    {
        return "compiled";
    }
    return r == 2 ? "declined" : "error";
}

int formTests(jitkcContext_t* ctx, const std::string& root, const std::string& target)
{
    const std::string desc = root + "/mfma/mfma_form.jitkcd.json";
    const std::string base = baseName(target);
    int failures = 0;
    for(const Form& f : forms())
    {
        const std::string knobs = std::string(R"({"ab":")") + f.ab + R"(","shape":")" + f.shape
                                  + R"(","sparse":)" + std::to_string(f.sparse) + R"(,"pat":)"
                                  + std::to_string(f.pat) + "}";
        Loaded l;
        std::string why;
        const int r = build(ctx, desc, knobs, target, l, why);
        const bool want = listed(f.targets, base);
        if(r == 1 || (r == 0) != want)
        {
            std::printf("  %-6s %-8s sparse %d pat %d: FAIL (%s; expected %s)\n",
                        f.ab,
                        f.shape,
                        f.sparse,
                        f.pat,
                        outcome(r),
                        want ? "a code object" : "a decline");
            if(!why.empty())
            {
                std::printf("    %s\n", why.c_str());
            }
            ++failures;
            if(r == 0)
            {
                unload(l);
            }
            continue;
        }
        if(r == 2)
        {
            std::printf("  %-6s %-8s sparse %d pat %d: declined as expected\n",
                        f.ab,
                        f.shape,
                        f.sparse,
                        f.pat);
            continue;
        }
        failures += runForm(l, f, true, 0);
        failures += runForm(l, f, false, 0x1234 + static_cast<uint64_t>(f.pat));
        unload(l);
    }
    return failures;
}

// The gemm_blocks tile (C = A B^T, 128 x 128 x 256) for dtype dt: 0 pass, 1 fail.
int gemmRun(Loaded& l, const std::string& dt, bool exact)
{
    const int m = 128;
    const int n = 128;
    const int k = 256;
    Buf a(dt, static_cast<size_t>(m) * k);
    Buf b(dt, static_cast<size_t>(n) * k);
    Buf c(dt, static_cast<size_t>(m) * n);
    Buf ws("f32", 1);
    uint64_t s = 99;
    for(size_t i = 0; i < a.n; ++i)
    {
        a.set(i,
              exact ? static_cast<float>(static_cast<int>((i * 7 + 3) % 5) - 2)
                    : static_cast<float>(static_cast<double>(splitmix(s) >> 11) * 0x1.0p-52 - 1.0));
    }
    for(size_t i = 0; i < b.n; ++i)
    {
        b.set(i,
              exact ? static_cast<float>(static_cast<int>((i * 5 + 1) % 3) - 1)
                    : static_cast<float>(static_cast<double>(splitmix(s) >> 11) * 0x1.0p-52 - 1.0));
    }
    a.up();
    b.up();
    c.up();
    jitkcArgs_t* args = nullptr;
    jitkcArgsCreate(&args);
    jitkcArgsSetPtr(args, "a", a.dev);
    jitkcArgsSetPtr(args, "b", b.dev);
    jitkcArgsSetPtr(args, "c", c.dev);
    jitkcArgsSetPtr(args, "ws", ws.dev);
    jitkcArgsSetInt(args, "M", m);
    jitkcArgsSetInt(args, "N", n);
    jitkcArgsSetInt(args, "K", k);
    launch(l, args);
    jitkcArgsDestroy(args);
    c.down();
    Buf want(dt, c.n);
    const double eps
        = dt == "f16" ? 0x1.0p-11 : 0x1.0p-8; // half an ulp of the output type, relative
    int bad = 0;
    for(int i = 0; i < m; ++i)
    {
        for(int j = 0; j < n; ++j)
        {
            double ref = 0.0;
            double mag = 0.0;
            for(int kk = 0; kk < k; ++kk)
            {
                const double x = a.get(static_cast<size_t>(i) * k + kk);
                const double y = b.get(static_cast<size_t>(j) * k + kk);
                ref += x * y;
                mag += std::fabs(x * y);
            }
            const size_t o = static_cast<size_t>(i) * n + j;
            want.set(o, static_cast<float>(ref));
            const double got = c.get(o);
            const bool ok
                = exact ? std::memcmp(&c.host[o * c.esz()], &want.host[o * c.esz()], c.esz()) == 0
                        : std::fabs(got - ref) <= eps * std::fabs(ref) + 2.0 * k * 0x1.0p-24 * mag;
            if(!ok)
            {
                if(bad < 3)
                {
                    std::printf("    C[%d][%d]: got %.9g want %.9g\n", i, j, got, ref);
                }
                ++bad;
            }
        }
    }
    std::printf("  gemm_blocks %-4s %s: %s (hash %016llx, CPU hash %016llx)\n",
                dt.c_str(),
                exact ? "integers" : "random  ",
                bad != 0 ? "FAIL" : "PASS",
                static_cast<unsigned long long>(fnv(c.host)),
                static_cast<unsigned long long>(fnv(want.host)));
    return static_cast<int>(bad != 0);
}

int gemmTests(jitkcContext_t* ctx, const std::string& root, const std::string& target)
{
    int failures = 0;
    for(const char* dt : {"f16", "bf16"})
    {
        Loaded l;
        std::string why;
        const int r = build(ctx,
                            root + "/kernels/gemm_blocks/gemm_blocks.jitkcd.json",
                            std::string(R"({"dtype":")") + dt + "\"}",
                            target,
                            l,
                            why);
        if(r != 0)
        {
            std::printf("  gemm_blocks %s: FAIL (%s: %s)\n",
                        dt,
                        r == 2 ? "declined" : "error",
                        why.c_str());
            ++failures;
            continue;
        }
        failures += gemmRun(l, dt, true);
        failures += gemmRun(l, dt, false);
        unload(l);
    }
    return failures;
}

} // namespace

int main(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "tests";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    const bool mfma = listed(ALL_MFMA, baseName(target));
    const bool gfx1250 = baseName(target) == "gfx1250";
    if(!mfma && !gfx1250)
    {
        std::printf("skipped: no MFMA on %s\n", target.c_str());
        return jitkc_test::SKIP_EXIT;
    }
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int failures = 0;
    if(mfma)
    {
        std::printf("MFMA forms on %s\n", target.c_str());
        failures += formTests(ctx, root, target);
    }
    std::printf("GEMM tile through std.block.gemm (std.mma -> %s) on %s\n",
                mfma ? "std.mfma" : "std.wmma",
                target.c_str());
    failures += gemmTests(ctx, root, target);
    jitkcContextDestroy(ctx);
    std::printf("%s on %s: %d failure(s)\n",
                failures != 0 ? "FAILED" : "ALL PASS",
                target.c_str(),
                failures);
    return failures != 0 ? 1 : 0;
}
