// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_tf32_split: the three-bf16 split of an f32 operand pair, through the C API JIT, bit for bit against a host
// implementation of the hip kernel provider's k1FloatToBf / k1BfLo / k1BfFinite (round to nearest even on the
// bits; an infinity stays infinite, a NaN stays a NaN with the quiet bit set when its payload is only in the low
// half; the low part of an infinity is 0; the finite high part zeroes infinities), except that the high part of a
// finite value saturates at the largest finite bf16 of its sign instead of rounding to an infinity (convc.bf16
// hi_sat), so every finite value splits into finite parts. Inputs mix random values with specials: +-0, +-inf, quiet
// and signalling NaNs (payload high and low), f32 denormals, values on bf16 rounding ties, and values whose rounding
// overflows (saturated; each also checked: finite parts whose sum is the value to bf16 precision). Cases: whole-vector blocks and element-form blocks (block not a
// multiple of 8), both patterns of a pair ([hi | hi' | lo] and [hi | lo | hi']) and two others, b absent, groups,
// the direct engine's input split (pixels x C) and the wrw split (one block), misaligned pointers. Outputs are
// poisoned first and compared whole; a relaunch gives the same bits. Past 2^31: an operand of 2^31 + 3 * 2^20
// elements (blocks of 2^20), checked in windows at its start, around element 2^31 and at its end. Under the emulator
// (emuCases()) every case runs (one config); the 2^31 case poisons only its checked windows.
#include "conv_common_test.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

using namespace conv_common_test;

namespace
{

uint32_t bitsOf(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float floatOf(uint32_t u)
{
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t hiBits(float v)
{
    const uint32_t u = bitsOf(v);
    const uint32_t special = (u >> 16) | ((u & 0xffffu) != 0 ? 0x40u : 0u);
    const uint32_t rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>((u & 0x7f800000u) == 0x7f800000u ? special : rounded);
}
uint16_t loBits(float v, uint16_t h)
{
    const float r = v - floatOf(static_cast<uint32_t>(h) << 16);
    return hiBits(r == r ? r : 0.0f);
}
uint16_t finiteBits(uint16_t h)
{
    return (h & 0x7fffu) == 0x7f80u ? static_cast<uint16_t>(0) : h;
}

/// hiBits, saturated: a finite value whose bf16 rounding overflows takes 0x7f7f / 0xff7f.
uint16_t hiSatBits(float v)
{
    const uint16_t h = hiBits(v);
    const bool finite = (bitsOf(v) & 0x7f800000u) != 0x7f800000u;
    return finite && (h & 0x7fffu) == 0x7f80u ? static_cast<uint16_t>((h & 0x8000u) | 0x7f7fu) : h;
}

uint16_t partBits(float v, int kind)
{
    const uint16_t h = hiSatBits(v);
    if(kind == 1)
    {
        return loBits(v, h);
    }
    return kind == 2 ? finiteBits(h) : h;
}

struct Operand
{
    int64_t outer = 0, groups = 0, cg = 0, inner = 0;
    int pattern = 0;
    int64_t shift = 0; // elements before src and dst (misalignment)
    int64_t total() const
    {
        return outer * groups * cg * inner;
    }
};

struct Case
{
    const char* name;
    Operand a, b;
};

constexpr int PATTERN_A = 0 | (2 << 2) | (1 << 4); // [hi | hi' | lo]
constexpr int PATTERN_B = 0 | (1 << 2) | (2 << 4); // [hi | lo | hi']

std::vector<Case> cases()
{
    return {
        {.name = "whole vectors, pair patterns",
         .a = {.outer = 3, .groups = 2, .cg = 24, .inner = 9, .pattern = PATTERN_A},
         .b = {.outer = 8, .groups = 1, .cg = 16, .inner = 8, .pattern = PATTERN_B}},
        {.name = "element form (block 15), pair patterns",
         .a = {.outer = 3, .groups = 3, .cg = 3, .inner = 5, .pattern = PATTERN_A},
         .b = {.outer = 5, .groups = 1, .cg = 7, .inner = 1, .pattern = PATTERN_B}},
        {.name = "other patterns (lo lo lo, hi' hi' hi)",
         .a = {.outer = 2, .groups = 2, .cg = 8, .inner = 4, .pattern = 1 | (1 << 2) | (1 << 4)},
         .b = {.outer = 2, .groups = 1, .cg = 5, .inner = 3, .pattern = 2 | (2 << 2)}},
        {.name = "b absent",
         .a = {.outer = 4, .groups = 1, .cg = 12, .inner = 6, .pattern = PATTERN_A},
         .b = {}},
        {.name = "direct input split (pixels x C)",
         .a = {.outer = 77, .groups = 1, .cg = 24, .inner = 1, .pattern = PATTERN_A},
         .b = {.outer = 77, .groups = 1, .cg = 5, .inner = 1, .pattern = PATTERN_A}},
        {.name = "wrw split (one block)",
         .a = {.outer = 1, .groups = 1, .cg = 1, .inner = 999, .pattern = PATTERN_A},
         .b = {.outer = 1, .groups = 1, .cg = 1, .inner = 1000, .pattern = PATTERN_B}},
        {.name = "misaligned pointers",
         .a = {.outer = 2, .groups = 2, .cg = 16, .inner = 8, .pattern = PATTERN_A, .shift = 1},
         .b = {.outer = 2, .groups = 2, .cg = 16, .inner = 8, .pattern = PATTERN_B, .shift = 3}},
    };
}

/// Random values with specials at fixed positions.
std::vector<float> inputs(int64_t n, uint32_t seed)
{
    std::vector<uint8_t> raw(static_cast<size_t>(n) * 4);
    randomFill(raw, "f32", seed);
    std::vector<float> v(static_cast<size_t>(n));
    std::memcpy(v.data(), raw.data(), raw.size());
    const std::array<uint32_t, 17> specials{
        0x00000000u, // +0
        0x80000000u, // -0
        0x7f800000u, // +inf
        0xff800000u, // -inf
        0x7fc00000u, // quiet NaN
        0x7f800001u, // signalling NaN, payload low only
        0x7fa00000u, // signalling NaN, payload high
        0x00000001u, // smallest denormal
        0x807fffffu, // largest negative denormal
        0x3f808000u, // 1 + 2^-8: a tie, rounds to even (down)
        0x3f818000u, // 1 + 3 2^-8: a tie, rounds to even (up)
        0x7f7fffffu, // largest finite: its rounding overflows (saturated to 0x7f7f)
        0xff7f8000u, // a tie at the top: its rounding overflows to -inf (saturated to 0xff7f)
        0x3f7fffffu, // just below 1
        0x33800000u, // 2^-24
        0xc2f6e979u, // -123.456
        0x04800800u, // 2^-118 + 2^-130: the low part is an f32 denormal (kept, not flushed)
    };
    for(size_t i = 0; i < specials.size() && i < v.size(); ++i)
    {
        v[(i * 7) % v.size()] = floatOf(specials[i]);
    }
    return v;
}

void reference(const Operand& t, const std::vector<float>& src, std::vector<uint16_t>& dst)
{
    const int64_t block = t.cg * t.inner;
    for(int64_t i = 0; i < t.total(); ++i)
    {
        const int64_t q = i / block;
        const int64_t r = i % block;
        for(int p = 0; p < 3; ++p)
        {
            dst[static_cast<size_t>(t.shift + q * 3 * block + p * block + r)]
                = partBits(src[static_cast<size_t>(t.shift + i)], (t.pattern >> (2 * p)) & 3);
        }
    }
}

Args argsFor(const Operand& a, const void* as, void* ad, const Operand& b, const void* bs, void* bd)
{
    Args x;
    x.ptr("a_src", as)
        .ptr("a_dst", ad)
        .i("a_outer", a.outer)
        .i("a_groups", a.groups)
        .i("a_cg", a.cg)
        .i("a_inner", a.inner)
        .i("a_pattern", a.pattern)
        .ptr("b_src", bs)
        .ptr("b_dst", bd)
        .i("b_outer", b.outer)
        .i("b_groups", b.groups)
        .i("b_cg", b.cg)
        .i("b_inner", b.inner)
        .i("b_pattern", b.pattern);
    return x;
}

int runCase(const Kernel& k, const Case& c)
{
    struct Side
    {
        const Operand* t;
        std::vector<float> src;
        std::vector<uint16_t> want;
        std::unique_ptr<DevMem> ds;
        std::unique_ptr<DevMem> dd;
    };
    std::array<Side, 2> sides{Side{.t = &c.a, .src = {}, .want = {}, .ds = nullptr, .dd = nullptr},
                              Side{.t = &c.b, .src = {}, .want = {}, .ds = nullptr, .dd = nullptr}};
    for(size_t s = 0; s < 2; ++s)
    {
        Side& sd = sides[s];
        const int64_t n = sd.t->total();
        if(n == 0)
        {
            continue;
        }
        sd.src = inputs(sd.t->shift + n, static_cast<uint32_t>(51 + s));
        sd.want.assign(static_cast<size_t>(sd.t->shift + 3 * n), 0x7f7f);
        reference(*sd.t, sd.src, sd.want);
        sd.ds = std::make_unique<DevMem>(sd.src.size() * 4);
        sd.dd = std::make_unique<DevMem>(sd.want.size() * 2);
        sd.ds->up(0, sd.src.data(), sd.src.size() * 4);
        HIP_OK(hipMemset(sd.dd->p, 0x7f, sd.want.size() * 2));
    }
    const auto ptr = [&](const Side& sd, bool dst) -> void* {
        if(sd.ds == nullptr)
        {
            return nullptr;
        }
        const auto off = static_cast<size_t>(sd.t->shift);
        return dst ? sd.dd->at(off * 2) : sd.ds->at(off * 4);
    };
    const Args a = argsFor(c.a,
                           ptr(sides[0], false),
                           ptr(sides[0], true),
                           c.b,
                           ptr(sides[1], false),
                           ptr(sides[1], true));
    bool ok = k.run(a);
    size_t bad = 0;
    bool repeat = true;
    for(int pass = 0; pass < 2 && ok; ++pass)
    {
        if(pass == 1)
        {
            ok = k.run(a);
        }
        for(const Side& sd : sides)
        {
            if(sd.dd == nullptr)
            {
                continue;
            }
            std::vector<uint16_t> got(sd.want.size());
            sd.dd->down(0, got.data(), got.size() * 2);
            for(size_t i = 0; i < got.size(); ++i)
            {
                const bool wrong = got[i] != sd.want[i];
                if(pass == 0)
                {
                    if(wrong && bad < 4)
                    {
                        std::printf("    [%zu] got 0x%04x want 0x%04x\n", i, got[i], sd.want[i]);
                    }
                    bad += wrong ? 1 : 0;
                }
                else
                {
                    repeat = repeat && !wrong;
                }
            }
        }
    }
    ok = ok && bad == 0 && repeat;
    std::printf("split %-48s %zu wrong %s%s\n",
                c.name,
                bad,
                repeat ? "" : "NOT REPEATABLE ",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// An operand of 2^31 + 3 * 2^20 elements in blocks of 2^20 (outer 2051): windows of two blocks at the start,
/// around element 2^31 and at the end are uploaded (the rest of the source is a constant) and checked.
int runLarge(const Kernel& k)
{
    const int64_t block = int64_t{1} << 20;
    const Operand t{.outer = 2051, .groups = 1, .cg = 1, .inner = block, .pattern = PATTERN_A};
    const int64_t n = t.total();
    const size_t sBytes = static_cast<size_t>(n) * 4;
    const size_t dBytes = static_cast<size_t>(3 * n) * 2;
    const char* name = "operand of 2^31 + 3 2^20 elements";
    if(!deviceHas(sBytes + dBytes))
    {
        std::printf("split %-48s skipped (device memory)\n", name);
        return 0;
    }
    const DevMem ds(sBytes);
    const DevMem dd(dBytes);
    const std::array<int64_t, 3> firstBlocks{0, 2047, 2049}; // block 2048 starts at element 2^31
    if(jitkc_test::emuCases())
    {
        // The emulator moves memory slowly: only the checked windows are poisoned (the source outside them is
        // never checked, so it is left as allocated).
        for(const int64_t q : firstBlocks)
        {
            HIP_OK(hipMemset(dd.at(static_cast<size_t>(3 * q * block) * 2),
                             0x7f,
                             static_cast<size_t>(6 * block) * 2));
        }
    }
    else
    {
        HIP_OK(hipMemset(ds.p, 0x3f, sBytes)); // 0x3f3f3f3f everywhere else
        HIP_OK(hipMemset(dd.p, 0x7f, dBytes));
    }
    std::vector<std::vector<float>> win;
    for(size_t w = 0; w < firstBlocks.size(); ++w)
    {
        win.push_back(inputs(2 * block, static_cast<uint32_t>(61 + w)));
        ds.up(static_cast<size_t>(firstBlocks[w] * block) * 4,
              win[w].data(),
              static_cast<size_t>(2 * block) * 4);
    }
    const Operand none{};
    bool ok = k.run(argsFor(t, ds.p, dd.p, none, nullptr, nullptr));
    size_t bad = 0;
    for(size_t w = 0; w < firstBlocks.size() && ok; ++w)
    {
        // Two source blocks q, q + 1 land at [3 q block, 3 (q + 2) block) of the destination.
        std::vector<uint16_t> got(static_cast<size_t>(6 * block));
        dd.down(static_cast<size_t>(3 * firstBlocks[w] * block) * 2, got.data(), got.size() * 2);
        for(int64_t qq = 0; qq < 2; ++qq)
        {
            for(int p = 0; p < 3; ++p)
            {
                for(int64_t r = 0; r < block; ++r)
                {
                    const uint16_t want = partBits(win[w][static_cast<size_t>(qq * block + r)],
                                                   (t.pattern >> (2 * p)) & 3);
                    bad += got[static_cast<size_t>((qq * 3 + p) * block + r)] != want ? 1 : 0;
                }
            }
        }
    }
    ok = ok && bad == 0;
    std::printf("split %-48s %zu wrong %s\n", name, bad, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// The saturated high part on its own: each finite value at the top of the range splits into finite parts, the
/// high part the largest finite bf16 of the value's sign, and hi + lo within a bf16 step of the low part's size.
int checkSaturation()
{
    int bad = 0;
    for(const uint32_t u : {0x7f7f8000u, 0x7f7fffffu, 0x7f7fc000u, 0xff7f8000u, 0xff7fffffu})
    {
        const float v = floatOf(u);
        const uint16_t h = partBits(v, 0);
        const uint16_t l = partBits(v, 1);
        const float hv = floatOf(static_cast<uint32_t>(h) << 16);
        const float lv = floatOf(static_cast<uint32_t>(l) << 16);
        const double sum = static_cast<double>(hv) + static_cast<double>(lv);
        const bool ok = (h & 0x7fffu) == 0x7f7fu && (l & 0x7f80u) != 0x7f80u
                        && std::fabs(sum - static_cast<double>(v))
                               <= std::fabs(static_cast<double>(lv)) / 128.0;
        std::printf("saturation %08x: hi %04x lo %04x %s\n", u, h, l, ok ? "PASS" : "FAIL");
        bad += ok ? 0 : 1;
    }
    return bad;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    jitkcKernel_t* kern = loadKernel(ctx, descriptorPath(root, "conv_tf32_split"));
    if(kern == nullptr)
    {
        return 1;
    }
    int failures = checkSaturation(); // the host reference's saturation (no device)
    int runs = 1;
    const Kernel k(ctx, kern, "{}", target);
    if(k.art == nullptr)
    {
        ++failures;
    }
    else
    {
        for(const Case& c : cases())
        {
            failures += runCase(k, c);
            ++runs;
        }
        failures += runLarge(k);
        ++runs;
        // A pattern block of kind 3 is refused by the facts.
        const Operand bad{.outer = 1, .groups = 1, .cg = 1, .inner = 8, .pattern = 3};
        const bool refused
            = !k.check(argsFor(bad, nullptr, nullptr, Operand{}, nullptr, nullptr)).empty();
        std::printf("split %-48s %s\n", "pattern kind 3 refused", refused ? "PASS" : "FAIL");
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
