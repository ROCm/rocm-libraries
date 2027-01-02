// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-ctest: dir=tests/kernels/gemm_sched
// std.block.gemm's derived hot-loop schedule (std.sched.hotloop) on the device, against a CPU product.
//   jitkc_test_gemm_sched <tests/kernels/gemm_sched dir> [target]
//
// The target's test kernel (gemm_sched_mfma on CDNA, gemm_sched_wmma on WMMA targets) runs C = A B^T
// (256 x 256 x 512, f16 and bf16) with LDS layouts pad and auto, every sched value and, on gemm_sched_mfma, the
// main loops overlap and fused (std.block.gemm compute_fused) and K-major A / B operands (std.block.gemm
// a_kmajor / b_kmajor: ds_read_b64_tr_b16 reads on gfx950, gathers elsewhere and with kread gather; the same
// fragments, so the same bits) and AGPR accumulators on other tiles (std.block.gemm acc; the same MFMAs in the same
// order, so the same bits) and K-major operands loaded straight into registers (kread regs: std.block.gemm kmajor =
// "regs", the operand's rows permuted, the outputs mapped back; the same bits) (VARIANTS), each for the atom shapes
// in SHAPES; plus non-power-of-two AGPR tiles on their
// own M (ODD, against the CPU only). The last two run both kernels on 128x128 tiles (WMMA: 64x64 a wave, 128
// accumulators a lane on wave32)
// (gemm_sched_mfma: the default atom as std.block.gemm runs it, 32x32x16 on gfx950, and 32x32x8):
//   - small-integer inputs: the output equals the CPU product bit for bit (gfx11: within the f32 bound, as random
//     inputs: its WMMA is not exact on integer inputs, an exact 0 sum came out -7.9e-6 on gfx1151; the std.mma
//     self-test records the same, tests/std/selftest/mma.jitkc);
//   - random inputs: within the rounding bound of the output type and f32 accumulation;
//   - every variant of a shape gives that shape's reference bits (a schedule hint never changes the arithmetic:
//     each accumulator sees its MFMAs / WMMAs in the same order).
// Which kernel and variant runs where comes from the target facts (expectedOn), not from what compiles: a variant
// that declines where it is expected to compile fails, and so does one that compiles where it is expected to
// decline. Exit 77 (skipped) only on a target with neither kernel. A third argument --compile-only compiles every
// variant for the target and runs nothing (ctest jitkc_gemm_sched_compile_<target>, label nogpu: the CPU gate of
// the same variants).
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "common/test_util.h"

using jitkc_test::Buf;

namespace
{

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
          std::string& why,
          bool load)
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
        jitkcKnobsDestroy(kn);
        jitkcKernelDestroy(k);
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
    if(!load)
    {
        return 0;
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

uint64_t splitmix(uint64_t& s)
{
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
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

// (lds, sched, loop): the first is the reference every other output must equal bit for bit. loop is a
// gemm_sched_mfma knob ("" leaves it out: gemm_sched_wmma has none).
struct Variant
{
    const char* lds;
    const char* sched;
    const char* loop;
    const char*
        major; // "", "a", "b" or "ab": the operands stored K-major (gemm_sched_mfma a_major / b_major k)
    const char* kread; // "" (auto) or the k-major fragment read
    const char* extra; // more gemm_sched_mfma knobs, a JSON fragment (",\"acc\":\"agpr\"") or ""
};
// AGPR accumulators (acc agpr: the same MFMAs in the same order) and other tiles (each output element sums its K
// products in the same order whatever the tile) give the reference's bits too.
const std::array<Variant, 25> VARIANTS = {
    {{.lds = "pad", .sched = "none", .loop = "", .major = "", .kread = "", .extra = ""},
     {.lds = "pad", .sched = "hotloop", .loop = "", .major = "", .kread = "", .extra = ""},
     {.lds = "pad", .sched = "auto", .loop = "", .major = "", .kread = "", .extra = ""},
     {.lds = "auto", .sched = "none", .loop = "", .major = "", .kread = "", .extra = ""},
     {.lds = "auto", .sched = "hotloop", .loop = "", .major = "", .kread = "", .extra = ""},
     {.lds = "auto", .sched = "auto", .loop = "", .major = "", .kread = "", .extra = ""},
     {.lds = "pad", .sched = "none", .loop = "overlap", .major = "", .kread = "", .extra = ""},
     {.lds = "pad", .sched = "none", .loop = "fused", .major = "", .kread = "", .extra = ""},
     {.lds = "auto", .sched = "none", .loop = "fused", .major = "", .kread = "", .extra = ""},
     {.lds = "pad", .sched = "none", .loop = "kloop", .major = "b", .kread = "", .extra = ""},
     {.lds = "pad", .sched = "none", .loop = "fused", .major = "a", .kread = "", .extra = ""},
     {.lds = "pad",
      .sched = "none",
      .loop = "kloop",
      .major = "ab",
      .kread = "gather",
      .extra = ""},
     {.lds = "auto", .sched = "none", .loop = "overlap", .major = "ab", .kread = "", .extra = ""},
     {.lds = "pad",
      .sched = "none",
      .loop = "kloop",
      .major = "",
      .kread = "",
      .extra = R"(,"acc":"agpr")"},
     {.lds = "pad",
      .sched = "none",
      .loop = "fused",
      .major = "b",
      .kread = "",
      .extra = R"(,"acc":"agpr")"},
     {.lds = "pad",
      .sched = "none",
      .loop = "kloop",
      .major = "",
      .kread = "",
      .extra = R"(,"acc":"agpr","bm":256,"wn":1)"},
     {.lds = "pad",
      .sched = "none",
      .loop = "kloop",
      .major = "",
      .kread = "",
      .extra = R"(,"acc":"auto","bm":256,"wn":1,"stages":1)"},
     {.lds = "pad",
      .sched = "none",
      .loop = "kloop",
      .major = "b",
      .kread = "regs",
      .extra = R"(,"depth":1)"},
     {.lds = "pad", .sched = "none", .loop = "overlap", .major = "b", .kread = "regs", .extra = ""},
     {.lds = "pad",
      .sched = "none",
      .loop = "kloop",
      .major = "b",
      .kread = "regs",
      .extra = R"(,"bn":256,"wn":1,"acc":"agpr","depth":1)"},
     {.lds = "pad",
      .sched = "none",
      .loop = "kloop",
      .major = "a",
      .kread = "regs",
      .extra = R"(,"bm":256,"wm":1,"acc":"agpr","depth":1)"},
     {.lds = "pad",
      .sched = "none",
      .loop = "",
      .major = "",
      .kread = "",
      .extra = R"(,"bm":128,"bn":128,"depth":1)"},
     {.lds = "auto",
      .sched = "none",
      .loop = "",
      .major = "",
      .kread = "",
      .extra = R"(,"bm":128,"bn":128)"},
     {.lds = "pad",
      .sched = "none",
      .loop = "",
      .major = "",
      .kread = "",
      .extra = R"(,"rep":"xchg")"},
     {.lds = "pad",
      .sched = "none",
      .loop = "",
      .major = "",
      .kread = "",
      .extra = R"(,"bm":128,"bn":128,"depth":1,"rep":"xchg")"}}};

// Non-power-of-two and AGPR tiles on their own problem (M a multiple of the tile), against the CPU: {M, knobs}.
struct Odd
{
    bool mfma; // the kernel it runs on: gemm_sched_mfma (true) or gemm_sched_wmma
    int m;
    const char* knobs;
};
// gemm_sched_wmma rep xchg_k: the upper half-wave's fragments in their own K order (a different summation order, so
// only the CPU check)
const std::array<Odd, 4> ODD
    = {{{.mfma = true,
         .m = 576,
         .knobs = R"(,"bm":288,"bn":128,"wm":1,"wn":4,"stages":1,"acc":"agpr")"},
        {.mfma = true,
         .m = 512,
         .knobs = R"(,"bm":256,"bn":128,"wm":2,"wn":1,"stages":1,"acc":"auto")"},
        {.mfma = false, .m = 256, .knobs = R"(,"rep":"xchg_k")"},
        {.mfma = false, .m = 256, .knobs = R"(,"bm":128,"bn":128,"depth":1,"rep":"xchg_k")"}}};

const std::array<const char*, 2> SHAPES = {"auto", "32x32x8"};

/// Whether `kernel` with these knobs is expected to compile for a target with `facts`: gemm_sched_mfma on MFMA
/// targets; gemm_sched_wmma on the WMMA layouts it is written for, with its replicated-fragment options (rep other
/// than lds) on gfx11 only. Returns the reason it is expected to decline, or "" when it is expected to compile.
std::string expectedDecline(bool mfma, const std::string& knobs, const nlohmann::json& facts)
{
    if(mfma)
    {
        return facts.value("has_mfma", false) ? "" : "no MFMA";
    }
    const std::string layout = facts.value("wmma_layout", "");
    if(layout != "gfx11" && layout != "gfx12" && layout != "gfx1250")
    {
        return "no gfx11, gfx12 or gfx1250 WMMA";
    }
    if(knobs.find(R"("rep")") != std::string::npos && layout != "gfx11")
    {
        return "rep is a gfx11 WMMA option";
    }
    return "";
}

constexpr int MDEF = 256;
constexpr int N = 256;
constexpr int K = 512;

// One run: fills A and B (exact: small integers), checks C against the CPU, returns C's bytes in `out`.
int run(Loaded& l,
        int m,
        const std::string& dt,
        const std::string& major,
        bool exact,
        bool bitExact,
        const std::string& label,
        std::vector<uint8_t>& out)
{
    Buf a(dt, static_cast<size_t>(m) * K);
    Buf b(dt, static_cast<size_t>(N) * K);
    Buf c(dt, static_cast<size_t>(m) * N);
    uint64_t s = 7;
    const auto value = [&](size_t i, int mul, int add, int mod) {
        if(exact)
        {
            const int half = mod / 2;
            return static_cast<float>(static_cast<int>((i * mul + add) % mod) - half);
        }
        return static_cast<float>(static_cast<double>(splitmix(s) >> 11) * 0x1.0p-52 - 1.0);
    };
    // logical element (row, kk) of A (M x K) and B (N x K) at its place in memory: K-major operands are stored
    // K x M / K x N
    const bool akm = major.find('a') != std::string::npos;
    const bool bkm = major.find('b') != std::string::npos;
    const auto aAt = [&](size_t r, size_t kk) { return akm ? kk * m + r : r * K + kk; };
    const auto bAt = [&](size_t r, size_t kk) { return bkm ? kk * N + r : r * K + kk; };
    for(size_t i = 0; i < a.n; ++i)
    {
        a.set(aAt(i / K, i % K), value(i, 7, 3, 5));
    }
    for(size_t i = 0; i < b.n; ++i)
    {
        b.set(bAt(i / K, i % K), value(i, 5, 1, 3));
    }
    a.up();
    b.up();
    c.up();
    jitkcArgs_t* args = nullptr;
    jitkcArgsCreate(&args);
    jitkcArgsSetPtr(args, "a", a.dev);
    jitkcArgsSetPtr(args, "b", b.dev);
    jitkcArgsSetPtr(args, "c", c.dev);
    jitkcArgsSetInt(args, "M", m);
    jitkcArgsSetInt(args, "N", N);
    jitkcArgsSetInt(args, "K", K);
    launch(l, args);
    jitkcArgsDestroy(args);
    c.down();
    const double eps = dt == "f16" ? 0x1.0p-11 : 0x1.0p-8; // half an ulp of the output, relative
    Buf want(dt, c.n);
    int bad = 0;
    for(int i = 0; i < m; ++i)
    {
        for(int j = 0; j < N; ++j)
        {
            double ref = 0.0;
            double mag = 0.0;
            for(int kk = 0; kk < K; ++kk)
            {
                const double x = a.get(aAt(i, kk));
                const double y = b.get(bAt(j, kk));
                ref += x * y;
                mag += std::fabs(x * y);
            }
            const size_t o = static_cast<size_t>(i) * N + j;
            want.set(o, static_cast<float>(ref));
            const double got = c.get(o);
            const bool ok
                = exact && bitExact
                      ? std::memcmp(&c.host[o * c.esz()], &want.host[o * c.esz()], c.esz()) == 0
                      : std::fabs(got - ref) <= eps * std::fabs(ref) + 2.0 * K * 0x1.0p-24 * mag;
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
    std::printf("  %-8s %-4s %s: %s (hash %016llx)\n",
                label.c_str(),
                dt.c_str(),
                exact ? "integers" : "random  ",
                bad != 0 ? "FAIL" : "PASS",
                static_cast<unsigned long long>(fnv(c.host)));
    out = c.host;
    return static_cast<int>(bad != 0);
}

int runTest(int argc, char** argv)
{
    const std::string dir = argc > 1 ? argv[1] : "tests/kernels/gemm_sched";
    const std::string target = argc > 2 ? argv[2] : "gfx942";
    // --compile-only: every variant compiles for `target` (no GPU, no HIP call): the nogpu gate of this test
    const bool compileOnly = argc > 3 && std::string(argv[3]) == "--compile-only";
    const bool gfx11 = target.starts_with("gfx11");
    const nlohmann::json facts = jitkc_test::targetFacts(target);
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_gemm_sched");
    int failures = 0;
    int ran = 0;
    int declined = 0;
    // r: build's result. Counts an expected decline, fails an unexpected decline or an unexpected compile.
    // Returns true when the variant compiled (and is expected to).
    const auto settle = [&](int r,
                            const std::string& expect,
                            const std::string& label,
                            const char* dt,
                            const std::string& why,
                            Loaded& l) {
        if(r == 2 && !expect.empty())
        {
            ++declined;
            return false;
        }
        if(r == 2)
        {
            std::printf("  %s %s: FAIL (declined, expected to compile: %s)\n",
                        label.c_str(),
                        dt,
                        why.c_str());
            ++failures;
            return false;
        }
        if(r != 0)
        {
            std::printf("  %s %s: FAIL (%s)\n", label.c_str(), dt, why.c_str());
            ++failures;
            return false;
        }
        if(!expect.empty())
        {
            std::printf("  %s %s: FAIL (compiled, expected to decline: %s)\n",
                        label.c_str(),
                        dt,
                        expect.c_str());
            ++failures;
            if(l.mod != nullptr)
            {
                unload(l);
            }
            else
            {
                jitkcArtifactDestroy(l.art);
            }
            return false;
        }
        return true;
    };
    for(const char* kernel : {"gemm_sched_mfma", "gemm_sched_wmma"})
    {
        const std::string desc = dir + "/" + kernel + ".jitkcd.json";
        const bool mfma = std::string(kernel) == "gemm_sched_mfma";
        for(size_t si = 0; si < (mfma ? SHAPES.size() : 1); ++si)
        {
            for(const char* dt : {"f16", "bf16"})
            {
                const std::string shape = mfma ? SHAPES.at(si) : "";
                std::array<std::vector<uint8_t>, 2> base{};
                bool first = true;
                for(const auto& [lds, sched, loop, major, kread, extra] : VARIANTS)
                {
                    if(*loop != '\0' && !mfma)
                    {
                        continue;
                    }
                    if(mfma && std::strstr(extra, R"("rep")") != nullptr)
                    {
                        continue; // gfx11 WMMA fragment option
                    }
                    Loaded l;
                    std::string why;
                    const std::string knobs
                        = std::string(R"({"dtype":")") + dt + R"(","lds":")" + lds
                          + R"(","sched":")" + sched + "\""
                          + (*loop != '\0' ? std::string(R"(,"loop":")") + loop + "\"" : "")
                          + (!shape.empty() ? R"(,"shape":")" + shape + "\"" : "")
                          + (std::strchr(major, 'a') != nullptr ? R"(,"a_major":"k")" : "")
                          + (std::strchr(major, 'b') != nullptr ? R"(,"b_major":"k")" : "")
                          + (*kread != '\0' ? std::string(R"(,"kread":")") + kread + "\"" : "")
                          + extra + "}";
                    const int r = build(ctx, desc, knobs, target, l, why, !compileOnly);
                    const std::string label
                        = std::string(kernel).substr(11) + (!shape.empty() ? "/" + shape : "") + "/"
                          + lds + "/" + sched + (*loop != '\0' ? std::string("/") + loop : "")
                          + (*major != '\0' ? std::string("/kmajor-") + major : "")
                          + (*kread != '\0' ? std::string("/") + kread : "") + extra;
                    if(!settle(r, expectedDecline(mfma, knobs, facts), label, dt, why, l))
                    {
                        continue;
                    }
                    ++ran;
                    if(compileOnly)
                    {
                        jitkcArtifactDestroy(l.art);
                        continue;
                    }
                    for(int e = 0; e < 2; ++e)
                    {
                        std::vector<uint8_t> out;
                        failures += run(l, MDEF, dt, major, e == 0, !gfx11, label, out);
                        if(first)
                        {
                            base.at(static_cast<size_t>(e)) = out;
                        }
                        else if(out != base.at(static_cast<size_t>(e)))
                        {
                            std::printf("  %s %s: FAIL (output bits differ from this shape's lds "
                                        "pad, sched none)\n",
                                        label.c_str(),
                                        dt);
                            ++failures;
                        }
                    }
                    first = false;
                    unload(l);
                }
                for(const auto& [omfma, m, oknobs] : ODD)
                {
                    if(omfma != mfma)
                    {
                        continue;
                    }
                    Loaded l;
                    std::string why;
                    const std::string knobs
                        = std::string(R"({"dtype":")") + dt + "\""
                          + (!shape.empty() ? R"(,"shape":")" + shape + "\"" : "") + oknobs + "}";
                    const std::string label = std::string(kernel).substr(11) + "/" + shape + "/M"
                                              + std::to_string(m) + oknobs;
                    const int r = build(ctx, desc, knobs, target, l, why, !compileOnly);
                    if(!settle(r, expectedDecline(mfma, knobs, facts), label, dt, why, l))
                    {
                        continue;
                    }
                    ++ran;
                    if(compileOnly)
                    {
                        jitkcArtifactDestroy(l.art);
                        continue;
                    }
                    for(int e = 0; e < 2; ++e)
                    {
                        std::vector<uint8_t> out;
                        failures += run(l, m, dt, "", e == 0, !gfx11, label, out);
                    }
                    unload(l);
                }
            }
        }
    }
    jitkcContextDestroy(ctx);
    if(failures == 0 && ran == 0)
    {
        std::printf("skipped: no gemm_sched kernel for %s (%d declines, all expected)\n",
                    target.c_str(),
                    declined);
        return jitkc_test::SKIP_EXIT;
    }
    std::printf("%s on %s: %d compiled%s, %d declined as expected, %d failure(s)\n",
                failures != 0 ? "FAILED" : "ALL PASS",
                target.c_str(),
                ran,
                compileOnly ? "" : " and run",
                declined,
                failures);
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
        std::fprintf(stderr, "jitkc_test_gemm_sched: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "jitkc_test_gemm_sched: unknown exception\n");
    }
    return 1;
}
