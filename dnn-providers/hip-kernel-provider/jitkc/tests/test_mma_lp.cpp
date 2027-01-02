// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-ctest: dir=tests/mma_lp
// std's low-precision matrix atoms on the device, against CPU references.
//   jitkc_test_mma_lp <tests/mma_lp dir> [target]
//
// Every form std describes for the device's family (tests/mma_lp/mma_lp.jitkc: one atom on one wave, C = A B^T
// from packed K-contiguous rows): std.mfma fp8 / bf8 (FNUZ on gfx942, OCP on gfx950) and i8, the gfx950 scaled
// f8f6f4 atoms; std.wmma fp8 / bf8 (gfx12, gfx1250), iu8 and iu4 (gfx11, gfx12), the gfx1250 scaled atoms. A target
// without a form must decline it (UNSUPPORTED), never fail. Per form:
//   - decode: every code of A's format (then B's) through a product with 1.0 must give the CPU's value of the code
//     exactly (OCP E4M3 / E5M2 and the FNUZ variants, E2M3, E3M2, E2M1, i8 / u8 / i4 / u4; NaN codes give NaN):
//     the hardware reads the format bit for bit as the reference decoder (PyTorch's float8_e4m3fn / e5m2 /
//     e4m3fnuz / e5m2fnuz, OCP MX);
//   - exact: small values (|v| <= 2 floats, |v| <= 4 integers; scales 2^-2 .. 2^2): the output equals the CPU sum
//     bit for bit (every partial sum is exact in f32);
//   - random: random finite codes (scales 2^-7 .. 2^7): within 2 K 2^-24 sum |a b| of the double-precision sum
//     (integers: exact; gfx950 floats: plus K 2^-15 max |a b|, see GFX950_F8_TERM_TOL).
// MFMA modifiers (blgp, cbsz / abid): the instruction with the modifier must give the same bits as the plain
// instruction fed what std documents the modifier does (mma_lp.jitkc emu = 1).
// Exit 77 (skipped) on a target without MFMA or WMMA.
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "common/test_util.h"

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

// ---- formats -----------------------------------------------------------------------------------------

enum class Special
{
    NONE, // every code finite (E2M3, E3M2, E2M1)
    E4M3FN, // OCP E4M3: S.1111.111 NaN, no infinity
    E5M2, // OCP E5M2: IEEE-like, exponent 31 infinity / NaN
    FNUZ, // 0x80 is the only NaN, no infinity, no -0
};

struct Fmt
{
    int bits;
    bool isInt;
    bool isSigned;
    int ebits;
    int mbits;
    int bias;
    Special special;
};

// The format of a type name on this device; gfx942 reads fp8 / bf8 as FNUZ outside the scaled atoms.
Fmt fmtOf(const std::string& t, bool fnuz)
{
    if(t == "i8" || t == "u8")
    {
        return {.bits = 8,
                .isInt = true,
                .isSigned = t == "i8",
                .ebits = 0,
                .mbits = 0,
                .bias = 0,
                .special = Special::NONE};
    }
    if(t == "i4" || t == "u4")
    {
        return {.bits = 4,
                .isInt = true,
                .isSigned = t == "i4",
                .ebits = 0,
                .mbits = 0,
                .bias = 0,
                .special = Special::NONE};
    }
    if(t == "fp8")
    {
        return fnuz ? Fmt{.bits = 8,
                          .isInt = false,
                          .isSigned = true,
                          .ebits = 4,
                          .mbits = 3,
                          .bias = 8,
                          .special = Special::FNUZ}
                    : Fmt{.bits = 8,
                          .isInt = false,
                          .isSigned = true,
                          .ebits = 4,
                          .mbits = 3,
                          .bias = 7,
                          .special = Special::E4M3FN};
    }
    if(t == "bf8")
    {
        return fnuz ? Fmt{.bits = 8,
                          .isInt = false,
                          .isSigned = true,
                          .ebits = 5,
                          .mbits = 2,
                          .bias = 16,
                          .special = Special::FNUZ}
                    : Fmt{.bits = 8,
                          .isInt = false,
                          .isSigned = true,
                          .ebits = 5,
                          .mbits = 2,
                          .bias = 15,
                          .special = Special::E5M2};
    }
    if(t == "fp6")
    {
        return {.bits = 6,
                .isInt = false,
                .isSigned = true,
                .ebits = 2,
                .mbits = 3,
                .bias = 1,
                .special = Special::NONE};
    }
    if(t == "bf6")
    {
        return {.bits = 6,
                .isInt = false,
                .isSigned = true,
                .ebits = 3,
                .mbits = 2,
                .bias = 3,
                .special = Special::NONE};
    }
    // fp4
    return {.bits = 4,
            .isInt = false,
            .isSigned = true,
            .ebits = 2,
            .mbits = 1,
            .bias = 1,
            .special = Special::NONE};
}

double decode(const Fmt& f, uint32_t code)
{
    const uint32_t n = 1u << f.bits;
    code &= n - 1;
    if(f.isInt)
    {
        return f.isSigned && code >= n / 2 ? static_cast<double>(code) - n
                                           : static_cast<double>(code);
    }
    const bool neg = (code >> (f.bits - 1)) != 0;
    const uint32_t e = (code >> f.mbits) & ((1u << f.ebits) - 1);
    const uint32_t m = code & ((1u << f.mbits) - 1);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    if(f.special == Special::FNUZ && code == 0x80)
    {
        return qnan;
    }
    if(f.special == Special::E4M3FN && e == 15 && m == 7)
    {
        return qnan;
    }
    if(f.special == Special::E5M2 && e == 31)
    {
        if(m != 0)
        {
            return qnan;
        }
        const double inf = std::numeric_limits<double>::infinity();
        return neg ? -inf : inf;
    }
    const double mag = e == 0 ? std::ldexp(static_cast<double>(m), 1 - f.bias - f.mbits)
                              : std::ldexp(1.0 + std::ldexp(static_cast<double>(m), -f.mbits),
                                           static_cast<int>(e) - f.bias);
    return neg ? -mag : mag;
}

// The first code (by value) whose decode is v, or -1.
int encode(const Fmt& f, double v)
{
    for(uint32_t c = 0; c < (1u << f.bits); ++c)
    {
        const double d = decode(f, c);
        if(d == v && std::signbit(d) == std::signbit(v))
        {
            return static_cast<int>(c);
        }
    }
    return -1;
}

// K-contiguous packed rows, values from the low bit.
struct Packed
{
    int bits;
    int k;
    std::vector<uint8_t> bytes;
    Packed(int rows, int kk, int b)
        : bits(b)
        , k(kk)
        , bytes(static_cast<size_t>(rows) * kk * b / 8)
    {
    }
    void set(int r, int kk, uint32_t code)
    {
        const size_t bit = (static_cast<size_t>(r) * k + kk) * bits;
        for(int i = 0; i < bits; ++i)
        {
            const size_t at = bit + i;
            uint8_t& byte = bytes[at / 8];
            const auto mask = static_cast<uint8_t>(1u << (at % 8));
            byte = ((code >> i) & 1u) != 0 ? static_cast<uint8_t>(byte | mask)
                                           : static_cast<uint8_t>(byte & ~mask);
        }
    }
    uint32_t get(int r, int kk) const
    {
        const size_t bit = (static_cast<size_t>(r) * k + kk) * bits;
        uint32_t v = 0;
        for(int i = 0; i < bits; ++i)
        {
            const size_t at = bit + i;
            v |= static_cast<uint32_t>((bytes[at / 8] >> (at % 8)) & 1u) << i;
        }
        return v;
    }
};

struct DevBuf
{
    void* dev = nullptr;
    explicit DevBuf(size_t n)
    {
        HIP_OK(hipMalloc(&dev, n == 0 ? 4 : n));
    }
    ~DevBuf()
    {
        (void)hipFree(dev);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&&) = delete;
    DevBuf& operator=(DevBuf&&) = delete;
};

// ---- forms -------------------------------------------------------------------------------------------

struct Form
{
    std::string fa;
    std::string fb;
    std::string shape; // MFMA shape; "default" on WMMA
    int k; // WMMA K (0 on MFMA)
    int scaled;
    int block; // WMMA scale block
    int blgp;
    int cbsz;
    int abid;
    bool mfma;
    std::vector<std::string>
        targets; // base processors (or "gfx11*" / "gfx12*" prefixes) that have it
};

struct Dims
{
    int m, n, k, blocks;
};

Dims dims(const Form& f)
{
    if(!f.mfma)
    {
        return {.m = 16, .n = 16, .k = f.scaled != 0 ? 128 : f.k, .blocks = 1};
    }
    std::array<int, 3> mnk{};
    const char* p = f.shape.c_str();
    for(int& v : mnk)
    {
        char* end = nullptr;
        v = static_cast<int>(std::strtol(p, &end, 10));
        p = *end == 'x' ? end + 1 : end;
    }
    return {.m = mnk[0], .n = mnk[1], .k = mnk[2], .blocks = mnk[0] == 4 ? 16 : 1};
}

bool listed(const Form& f, const std::string& base)
{
    for(const std::string& t : f.targets)
    {
        if(t == base || (t.back() == '*' && base.starts_with(t.substr(0, t.size() - 1))))
        {
            return true;
        }
    }
    return false;
}

std::vector<Form> forms()
{
    const std::vector<std::string> g94 = {"gfx942", "gfx950"};
    const std::vector<std::string> cdna12 = {"gfx908", "gfx90a"};
    const std::vector<std::string> allMfma = {"gfx908", "gfx90a", "gfx942", "gfx950"};
    const std::vector<std::string> g950 = {"gfx950"};
    const std::vector<std::string> rdna = {"gfx11*", "gfx120*"};
    const std::vector<std::string> r12 = {"gfx120*"};
    const std::vector<std::string> r1250 = {"gfx1250"};
    std::vector<Form> v;
    const auto mf = [&](const std::string& a,
                        const std::string& b,
                        const std::string& sh,
                        const std::vector<std::string>& t,
                        int scaled = 0,
                        int blgp = 0,
                        int cbsz = 0,
                        int abid = 0) {
        v.push_back({.fa = a,
                     .fb = b,
                     .shape = sh,
                     .k = 0,
                     .scaled = scaled,
                     .block = 32,
                     .blgp = blgp,
                     .cbsz = cbsz,
                     .abid = abid,
                     .mfma = true,
                     .targets = t});
    };
    const auto wf = [&](const std::string& a,
                        const std::string& b,
                        int k,
                        const std::vector<std::string>& t,
                        int scaled = 0,
                        int block = 32) {
        v.push_back({.fa = a,
                     .fb = b,
                     .shape = "default",
                     .k = k,
                     .scaled = scaled,
                     .block = block,
                     .blgp = 0,
                     .cbsz = 0,
                     .abid = 0,
                     .mfma = false,
                     .targets = t});
    };
    for(const char* sh : {"32x32x16", "16x16x32"})
    {
        for(const char* a : {"fp8", "bf8"})
        {
            for(const char* b : {"fp8", "bf8"})
            {
                mf(a, b, sh, g94);
            }
        }
    }
    mf("i8", "i8", "32x32x8", cdna12);
    mf("i8", "i8", "16x16x16", cdna12);
    mf("i8", "i8", "32x32x16", g94);
    mf("i8", "i8", "16x16x32", g94);
    mf("i8", "i8", "4x4x4", allMfma);
    mf("i8", "i8", "32x32x32", g950);
    mf("i8", "i8", "16x16x64", g950);
    for(const char* sh : {"32x32x64", "16x16x128"})
    {
        for(const char* a : {"fp8", "bf8", "fp6", "bf6", "fp4"})
        {
            for(const char* b : {"fp8", "bf8", "fp6", "bf6", "fp4"})
            {
                mf(a, b, sh, g950, 1);
            }
        }
    }
    // modifiers
    // blgp on single-block shapes: std describes it for gfx908 / gfx90a only (gfx942 / gfx950 decline it)
    for(const int blgp : {1, 2, 3, 4, 6})
    {
        mf("i8", "i8", "32x32x8", cdna12, 0, blgp);
        mf("i8", "i8", "32x32x16", {}, 0, blgp);
    }
    mf("fp8", "fp8", "16x16x32", {}, 0, 3);
    mf("i8", "i8", "4x4x4", allMfma, 0, 0, 2, 1);
    mf("i8", "i8", "4x4x4", allMfma, 0, 5, 4, 3);
    mf("i8", "i8", "4x4x4", allMfma, 0, 1);
    mf("i8", "i8", "4x4x4", allMfma, 0, 3);
    // WMMA
    for(const char* a : {"fp8", "bf8"})
    {
        for(const char* b : {"fp8", "bf8"})
        {
            wf(a, b, 16, r12);
            wf(a, b, 64, r1250);
        }
    }
    wf("fp8", "fp8", 128, r1250);
    for(const char* a : {"i8", "u8"})
    {
        for(const char* b : {"i8", "u8"})
        {
            wf(a, b, 16, rdna);
        }
    }
    for(const char* a : {"i4", "u4"})
    {
        for(const char* b : {"i4", "u4"})
        {
            wf(a, b, 16, rdna);
            wf(a, b, 32, r12);
        }
    }
    for(const int block : {32, 16})
    {
        for(const char* a : {"fp8", "bf8", "fp6", "bf6", "fp4"})
        {
            for(const char* b : {"fp8", "bf8", "fp6", "bf6", "fp4"})
            {
                wf(a, b, 0, r1250, 1, block);
            }
        }
    }
    return v;
}

std::string knobsOf(const Form& f, int emu)
{
    return std::string(R"({"family":")") + (f.mfma ? "mfma" : "wmma") + R"(","fa":")" + f.fa
           + R"(","fb":")" + f.fb + R"(","shape":")" + f.shape + R"(","k":)" + std::to_string(f.k)
           + R"(,"scaled":)" + std::to_string(f.scaled) + R"(,"block":)" + std::to_string(f.block)
           + R"(,"blgp":)" + std::to_string(f.blgp) + R"(,"cbsz":)" + std::to_string(f.cbsz)
           + R"(,"abid":)" + std::to_string(f.abid) + R"(,"emu":)" + std::to_string(emu) + "}";
}

std::string nameOf(const Form& f)
{
    std::string s = f.fa + "x" + f.fb + " "
                    + (f.mfma ? f.shape : ("k" + std::to_string(f.scaled != 0 ? 128 : f.k)));
    if(f.scaled != 0)
    {
        s += f.mfma ? " scaled" : (" scaled/" + std::to_string(f.block));
    }
    if(f.blgp != 0 || f.cbsz != 0)
    {
        s += " blgp " + std::to_string(f.blgp) + " cbsz " + std::to_string(f.cbsz) + " abid "
             + std::to_string(f.abid);
    }
    return s;
}

// One problem: packed A, B, scales; runs the kernel; returns C's bits.
struct Problem
{
    Dims d;
    Fmt fa, fb;
    int nb; // scale blocks per row
    Packed a, b;
    std::vector<uint8_t> sa, sb;
    Problem(const Dims& dd, const Fmt& x, const Fmt& y, int scaleBlock)
        : d(dd)
        , fa(x)
        , fb(y)
        , nb(dd.k / scaleBlock)
        , a(dd.m * dd.blocks, dd.k, x.bits)
        , b(dd.n * dd.blocks, dd.k, y.bits)
        , sa(static_cast<size_t>(dd.m) * nb, 127)
        , sb(static_cast<size_t>(dd.n) * nb, 127)
    {
    }
};

std::vector<uint32_t> runOnce(Loaded& l, const Problem& p)
{
    const DevBuf a(p.a.bytes.size());
    const DevBuf b(p.b.bytes.size());
    const DevBuf sa(p.sa.size());
    const DevBuf sb(p.sb.size());
    const size_t nc = static_cast<size_t>(p.d.m) * p.d.blocks * p.d.n;
    const DevBuf c(nc * 4);
    HIP_OK(hipMemcpy(a.dev, p.a.bytes.data(), p.a.bytes.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(b.dev, p.b.bytes.data(), p.b.bytes.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(sa.dev, p.sa.data(), p.sa.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(sb.dev, p.sb.data(), p.sb.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(c.dev, 0x5A, nc * 4));
    jitkcArgs_t* args = nullptr;
    jitkcArgsCreate(&args);
    jitkcArgsSetPtr(args, "a", a.dev);
    jitkcArgsSetPtr(args, "b", b.dev);
    jitkcArgsSetPtr(args, "sa", sa.dev);
    jitkcArgsSetPtr(args, "sb", sb.dev);
    jitkcArgsSetPtr(args, "c", c.dev);
    launch(l, args);
    jitkcArgsDestroy(args);
    std::vector<uint32_t> out(nc);
    HIP_OK(hipMemcpy(out.data(), c.dev, nc * 4, hipMemcpyDeviceToHost));
    return out;
}

// Checks C against the double-precision reference; tol: false = exact, else the f32-accumulation bound plus
// termTol * max |a b| (the gfx950 8-bit-float allowance). worst: the largest |error| / max |a b| seen.
int check(const Problem& p,
          const std::vector<uint32_t>& got,
          bool tol,
          bool isInt,
          const std::string& label,
          double termTol = 0.0,
          double* worst = nullptr)
{
    int bad = 0;
    const int blk = p.d.k / p.nb;
    for(int bl = 0; bl < p.d.blocks; ++bl)
    {
        for(int i = 0; i < p.d.m; ++i)
        {
            for(int j = 0; j < p.d.n; ++j)
            {
                double ref = 0.0;
                double mag = 0.0;
                double maxTerm = 0.0;
                int64_t iref = 0;
                for(int kk = 0; kk < p.d.k; ++kk)
                {
                    const double x
                        = decode(p.fa, p.a.get(bl * p.d.m + i, kk))
                          * std::ldexp(1.0, p.sa[static_cast<size_t>(i) * p.nb + kk / blk] - 127);
                    const double y
                        = decode(p.fb, p.b.get(bl * p.d.n + j, kk))
                          * std::ldexp(1.0, p.sb[static_cast<size_t>(j) * p.nb + kk / blk] - 127);
                    ref += x * y;
                    mag += std::fabs(x * y);
                    maxTerm = std::max(maxTerm, std::fabs(x * y));
                    if(isInt)
                    {
                        iref += static_cast<int64_t>(x) * static_cast<int64_t>(y);
                    }
                }
                const uint32_t g = got[(static_cast<size_t>(bl) * p.d.m + i) * p.d.n + j];
                bool ok = false;
                double gv = 0.0;
                if(isInt)
                {
                    gv = static_cast<double>(static_cast<int32_t>(g));
                    ok = static_cast<int64_t>(static_cast<int32_t>(g)) == iref;
                    ref = static_cast<double>(iref);
                }
                else
                {
                    float gf = 0.0f;
                    std::memcpy(&gf, &g, 4);
                    gv = gf;
                    const auto rf = static_cast<float>(ref);
                    if(std::isnan(rf) || std::isnan(gf))
                    {
                        ok = std::isnan(rf) && std::isnan(gf);
                    }
                    else if(tol)
                    {
                        ok = std::fabs(gv - ref)
                             <= (2.0 * p.d.k * 0x1.0p-24 * mag) + (termTol * maxTerm) + 1e-30;
                        if(worst != nullptr && maxTerm > 0.0)
                        {
                            *worst = std::max(*worst, std::fabs(gv - ref) / maxTerm);
                        }
                    }
                    else
                    {
                        ok = gf == rf;
                    }
                }
                if(!ok)
                {
                    if(bad < 3)
                    {
                        std::printf("      %s C[%d][%d]: got %.9g want %.9g\n",
                                    label.c_str(),
                                    bl * p.d.m + i,
                                    j,
                                    gv,
                                    ref);
                    }
                    ++bad;
                }
            }
        }
    }
    return bad;
}

// Finite codes of a format; small: those with |v| <= 2 (floats, on the grid of 0.5) or |v| <= 4 (integers).
std::vector<uint32_t> codes(const Fmt& f, bool small)
{
    std::vector<uint32_t> v;
    for(uint32_t c = 0; c < (1u << f.bits); ++c)
    {
        const double d = decode(f, c);
        if(!std::isfinite(d))
        {
            continue;
        }
        if(small
           && (f.isInt ? std::fabs(d) > 4.0
                       : (std::fabs(d) > 2.0 || std::fmod(d * 2.0, 1.0) != 0.0)))
        {
            continue;
        }
        v.push_back(c);
    }
    return v;
}

// gfx950 does not sum the products of a float atom with an 8-bit operand (and the scaled E3M2 x E3M2 pair) to f32
// accuracy: the error stays within K 2^-15 of the largest product (products aligned to the largest with ~16
// fraction bits; worst measured on MI355X 2^-9.7 at K = 64, 2^-11.7 at K = 16; gfx942's fp8 and gfx950's other 6- /
// 4-bit pairs meet the f32 bound). The gfx950 float allowance is K 2^-15 max |a b|; each random float run prints its
// worst ratio.
constexpr double GFX950_F8_TERM_TOL = 0x1.0p-15; // times K

int formTest(Loaded& l, const Form& f, bool fnuz, bool gfx950)
{
    const Dims d = dims(f);
    const Fmt fa = fmtOf(f.fa, fnuz && f.scaled == 0);
    const Fmt fb = fmtOf(f.fb, fnuz && f.scaled == 0);
    int scaleBlock = d.k;
    if(f.scaled != 0)
    {
        scaleBlock = f.mfma ? 32 : f.block;
    }
    const bool isInt = fa.isInt;
    int fails = 0;
    // decode A, then B: one code per row at K = 0 times 1.0
    for(int side = 0; side < 2; ++side)
    {
        if(side == 1 && f.fa == f.fb)
        {
            break;
        }
        const Fmt& fx = side == 0 ? fa : fb;
        const Fmt& fy = side == 0 ? fb : fa;
        const int rows = side == 0 ? d.m * d.blocks : d.n * d.blocks;
        const auto one = static_cast<uint32_t>(encode(fy, 1.0));
        const int ncodes = 1 << fx.bits;
        int bad = 0;
        for(int q = 0; q * rows < ncodes; ++q)
        {
            Problem p(d, fa, fb, scaleBlock);
            Packed& x = side == 0 ? p.a : p.b;
            Packed& y = side == 0 ? p.b : p.a;
            for(int r = 0; r < rows; ++r)
            {
                const int c = q * rows + r;
                x.set(r, 0, c < ncodes ? static_cast<uint32_t>(c) : 0u);
            }
            for(int r = 0; r < (side == 0 ? d.n : d.m) * d.blocks; ++r)
            {
                y.set(r, 0, one);
            }
            bad += check(p, runOnce(l, p), false, isInt, side == 0 ? "decode A" : "decode B");
        }
        std::printf("    %-34s decode %s (%d codes): %s\n",
                    nameOf(f).c_str(),
                    side == 0 ? "A" : "B",
                    ncodes,
                    bad != 0 ? "FAIL" : "PASS");
        fails += static_cast<int>(bad != 0);
    }
    // exact and random
    for(int r = 0; r < 2; ++r)
    {
        const bool small = r == 0;
        Problem p(d, fa, fb, scaleBlock);
        uint64_t s = 0x9E37 + static_cast<uint64_t>(r);
        const std::vector<uint32_t> ca = codes(fa, small);
        const std::vector<uint32_t> cb = codes(fb, small);
        for(int i = 0; i < d.m * d.blocks; ++i)
        {
            for(int kk = 0; kk < d.k; ++kk)
            {
                p.a.set(i, kk, ca[splitmix(s) % ca.size()]);
            }
        }
        for(int j = 0; j < d.n * d.blocks; ++j)
        {
            for(int kk = 0; kk < d.k; ++kk)
            {
                p.b.set(j, kk, cb[splitmix(s) % cb.size()]);
            }
        }
        if(f.scaled != 0)
        {
            for(uint8_t& x : p.sa)
            {
                x = static_cast<uint8_t>(small ? 125 + splitmix(s) % 5 : 120 + splitmix(s) % 15);
            }
            for(uint8_t& x : p.sb)
            {
                x = static_cast<uint8_t>(small ? 125 + splitmix(s) % 5 : 120 + splitmix(s) % 15);
            }
        }
        double worst = 0.0;
        const double termTol = gfx950 && !isInt ? GFX950_F8_TERM_TOL * d.k : 0.0;
        const int bad
            = check(p, runOnce(l, p), !small, isInt, small ? "exact" : "random", termTol, &worst);
        std::printf("    %-34s %s: %s",
                    nameOf(f).c_str(),
                    small ? "exact " : "random",
                    bad != 0 ? "FAIL" : "PASS");
        if(!small && !isInt)
        {
            std::printf(" (max |error| / max |a b| = 2^%.1f)",
                        worst > 0.0 ? std::log2(worst) : -99.0);
        }
        std::printf("\n");
        fails += static_cast<int>(bad != 0);
    }
    return fails;
}

// The modifier's instruction vs the plain instruction fed what the modifier does: same bits.
int modsTest(Loaded& hw, Loaded& emu, const Form& f, bool fnuz)
{
    const Dims d = dims(f);
    const Fmt fa = fmtOf(f.fa, fnuz);
    const Fmt fb = fmtOf(f.fb, fnuz);
    Problem p(d, fa, fb, d.k);
    uint64_t s = 0x51;
    const std::vector<uint32_t> ca = codes(fa, true);
    const std::vector<uint32_t> cb = codes(fb, true);
    for(int i = 0; i < d.m * d.blocks; ++i)
    {
        for(int kk = 0; kk < d.k; ++kk)
        {
            p.a.set(i, kk, ca[splitmix(s) % ca.size()]);
        }
    }
    for(int j = 0; j < d.n * d.blocks; ++j)
    {
        for(int kk = 0; kk < d.k; ++kk)
        {
            p.b.set(j, kk, cb[splitmix(s) % cb.size()]);
        }
    }
    const bool same = runOnce(hw, p) == runOnce(emu, p);
    std::printf(
        "    %-34s modifier = documented remap: %s\n", nameOf(f).c_str(), same ? "PASS" : "FAIL");
    return static_cast<int>(!same);
}

const char* outcome(int r)
{
    if(r == 0)
    {
        return "compiled";
    }
    return r == 2 ? "declined" : "error";
}

std::string baseName(const std::string& t)
{
    const size_t c = t.find(':');
    return c == std::string::npos ? t : t.substr(0, c);
}

} // namespace

int main(int argc, char** argv)
{
    const std::string dir = argc > 1 ? argv[1] : "tests/mma_lp";
    const std::string target = argc > 2 ? argv[2] : "gfx942";
    const std::string base = baseName(target);
    const bool isMfma
        = base == "gfx908" || base == "gfx90a" || base == "gfx942" || base == "gfx950";
    const bool isWmma = base.starts_with("gfx11") || base.starts_with("gfx12");
    if(!isMfma && !isWmma)
    {
        std::printf("skipped: no MFMA or WMMA on %s\n", target.c_str());
        return jitkc_test::SKIP_EXIT;
    }
    const bool fnuz = base == "gfx942";
    const std::string desc = dir + "/mma_lp.jitkcd.json";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    int failures = 0;
    int ran = 0;
    for(const Form& f : forms())
    {
        if(f.mfma != isMfma)
        {
            continue;
        }
        const bool mods = f.blgp != 0 || f.cbsz != 0;
        Loaded l;
        std::string why;
        const int r = build(ctx, desc, knobsOf(f, 0), target, l, why);
        const bool want = listed(f, base);
        if(r == 1 || (r == 0) != want)
        {
            std::printf("  %-34s FAIL (%s; expected %s)\n    %s\n",
                        nameOf(f).c_str(),
                        outcome(r),
                        want ? "a code object" : "a decline",
                        why.c_str());
            ++failures;
            if(r == 0)
            {
                unload(l);
            }
            continue;
        }
        if(r == 2)
        {
            std::printf("  %-34s declined as expected\n", nameOf(f).c_str());
            continue;
        }
        ++ran;
        if(mods)
        {
            Loaded e;
            if(build(ctx, desc, knobsOf(f, 1), target, e, why) != 0)
            {
                std::printf("  %-34s FAIL (emulation: %s)\n", nameOf(f).c_str(), why.c_str());
                ++failures;
            }
            else
            {
                failures += modsTest(l, e, f, fnuz);
                unload(e);
            }
        }
        else
        {
            failures += formTest(l, f, fnuz, base == "gfx950");
        }
        unload(l);
    }
    jitkcContextDestroy(ctx);
    std::printf("%s on %s: %d forms run, %d failure(s)\n",
                failures != 0 ? "FAILED" : "ALL PASS",
                target.c_str(),
                ran,
                failures);
    return failures != 0 ? 1 : 0;
}
