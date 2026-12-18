// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_copy_strided: the rank-6 strided copy against a host copy of the same views, bit for bit, through the C API
// JIT, in f32, f16 and bf16 at every unroll. Cases: packed (whole vectors and a tail), NCHW -> NHWC as a gather,
// channels-last views with padded rows (element form and vector form), the rank-6 filter permute of the backward
// data staging, reflected taps (negative strides), short rows (a lane takes a whole row), long rows (several row
// tiles), a zero extent, misaligned pointers, strided innermost on both sides and a broadcast source. The
// destination is poisoned first and compared whole: elements outside the view must stay untouched. A second
// launch must give the same bits. Past 2^31: rows 2^31 elements apart (every dtype), and more than 2^31 rows
// (64-bit row decode, f16); they run when the device has the memory. JITKC_BENCH=1 times copies of large tensors
// against the device's peak bandwidth and a device-to-device hipMemcpy. Under the emulator (emuCases()) bf16 runs one
// unroll and the 2^31-rows case is skipped.
#include "conv_common_test.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

using namespace conv_common_test;

namespace
{

using A6 = std::array<int64_t, 6>;

struct Case
{
    const char* name;
    A6 e, s, d;
    int64_t srcShift = 0; // extra elements before the source view (misalignment)
    int64_t dstShift = 0;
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

/// The offset (elements) of the view's index 0 from its lowest element, and the elements it spans.
void spanOf(const A6& e, const A6& s, int64_t& origin, int64_t& span)
{
    int64_t lo = 0;
    int64_t hi = 0;
    for(size_t k = 0; k < 6; ++k)
    {
        if(e[k] == 0)
        {
            origin = 0;
            span = 1;
            return;
        }
        const int64_t reach = (e[k] - 1) * s[k];
        (reach < 0 ? lo : hi) += reach;
    }
    origin = -lo;
    span = hi - lo + 1;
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

Args argsFor(const Case& c, const void* src, const void* dst)
{
    Args a;
    a.ptr("src", src).ptr("dst", dst);
    for(size_t k = 0; k < 6; ++k)
    {
        a.i("e" + std::to_string(k), c.e[k]);
        a.i("s" + std::to_string(k), c.s[k]);
        a.i("d" + std::to_string(k), c.d[k]);
    }
    return a;
}

std::vector<Case> cases()
{
    std::vector<Case> v;
    {
        const A6 e{1, 1, 1, 1, 1, 4096};
        v.push_back({.name = "packed, whole vectors", .e = e, .s = packed(e), .d = packed(e)});
    }
    {
        const A6 e{1, 1, 1, 1, 1, 1003};
        v.push_back({.name = "packed, tail", .e = e, .s = packed(e), .d = packed(e)});
    }
    {
        // dims (n, h, w, c) of an NCHW source, NHWC destination
        const int64_t n = 2;
        const int64_t c = 5;
        const int64_t h = 6;
        const int64_t w = 7;
        const A6 e{1, 1, n, h, w, c};
        v.push_back({.name = "NCHW -> NHWC gather",
                     .e = e,
                     .s = {0, 0, c * h * w, w, 1, h * w},
                     .d = packed(e)});
    }
    {
        const int64_t n = 2;
        const int64_t d = 3;
        const int64_t h = 4;
        const int64_t w = 5;
        const int64_t c = 12;
        const int64_t row = c + 3;
        const A6 e{1, n, d, h, w, c};
        v.push_back({.name = "channels-last view (row c+3) -> packed",
                     .e = e,
                     .s = {0, d * h * w * row + 5, h * w * row, w * row, row, 1},
                     .d = packed(e)});
    }
    {
        const int64_t n = 3;
        const int64_t h = 5;
        const int64_t w = 6;
        const int64_t c = 16;
        const int64_t row = c + 8;
        const A6 e{1, 1, n, h, w, c};
        v.push_back({.name = "channels-last view (row c+8) -> packed",
                     .e = e,
                     .s = {0, 0, h * w * row + 16, w * row, row, 1},
                     .d = packed(e)});
    }
    {
        // [g][t][r][s][c][k] from a K C T R S filter (backward data staging)
        const int64_t g = 2;
        const int64_t kg = 3;
        const int64_t cg = 4;
        const int64_t t = 2;
        const int64_t r = 3;
        const int64_t s = 3;
        const int64_t wk = cg * t * r * s;
        const A6 e{g, t, r, s, cg, kg};
        v.push_back({.name = "rank-6 filter permute",
                     .e = e,
                     .s = {kg * wk, r * s, s, 1, t * r * s, wk},
                     .d = packed(e)});
        v.push_back({.name = "reflected taps (negative strides)",
                     .e = e,
                     .s = {kg * wk, -r * s, -s, -1, t * r * s, wk},
                     .d = packed(e)});
    }
    {
        const A6 e{1, 1, 1, 1, 5000, 3};
        v.push_back(
            {.name = "short rows (lane per row)", .e = e, .s = {0, 0, 0, 0, 4, 1}, .d = packed(e)});
    }
    {
        const A6 e{1, 1, 1, 1, 3, 5000};
        v.push_back({.name = "long rows (several row tiles)",
                     .e = e,
                     .s = packed(e),
                     .d = {0, 0, 0, 0, 5008, 1}});
    }
    {
        const A6 e{2, 3, 0, 4, 5, 64};
        v.push_back({.name = "zero extent", .e = e, .s = packed(e), .d = packed(e)});
    }
    {
        const A6 e{1, 1, 1, 1, 7, 256};
        Case cs{.name = "misaligned pointers", .e = e, .s = packed(e), .d = packed(e)};
        cs.srcShift = 1;
        cs.dstShift = 3;
        v.push_back(cs);
    }
    {
        const A6 e{1, 1, 1, 2, 3, 37};
        v.push_back({.name = "strided innermost, both sides",
                     .e = e,
                     .s = {0, 0, 0, 400, 120, 3},
                     .d = {0, 0, 0, 230, 75, 2}});
    }
    {
        const A6 e{1, 1, 1, 1, 9, 40};
        v.push_back({.name = "broadcast source", .e = e, .s = {0, 0, 0, 0, 0, 1}, .d = packed(e)});
    }
    return v;
}

int runCase(const Kernel& k, const Case& c, const std::string& dt)
{
    const size_t eb = elemBytes(dt);
    int64_t so = 0;
    int64_t sspan = 0;
    int64_t dorg = 0;
    int64_t dspan = 0;
    spanOf(c.e, c.s, so, sspan);
    spanOf(c.e, c.d, dorg, dspan);
    so += c.srcShift;
    dorg += c.dstShift;
    sspan += c.srcShift;
    dspan += c.dstShift;
    std::vector<uint8_t> src(static_cast<size_t>(sspan) * eb);
    randomFill(src, dt, 11);
    std::vector<uint8_t> want(static_cast<size_t>(dspan) * eb, 0x7f);
    forEach(c.e, [&](const A6& i) {
        std::memcpy(&want[static_cast<size_t>(dorg + dot(i, c.d)) * eb],
                    &src[static_cast<size_t>(so + dot(i, c.s)) * eb],
                    eb);
    });
    const DevMem ds(src.size());
    const DevMem dd(want.size());
    ds.up(0, src.data(), src.size());
    HIP_OK(hipMemset(dd.p, 0x7f, want.size()));
    const Args a
        = argsFor(c, ds.at(static_cast<size_t>(so) * eb), dd.at(static_cast<size_t>(dorg) * eb));
    if(!k.run(a))
    {
        std::printf(
            "copy %-4s %-12s %-44s FAIL (check / launch)\n", dt.c_str(), k.what.c_str(), c.name);
        return 1;
    }
    std::vector<uint8_t> got(want.size());
    dd.down(0, got.data(), got.size());
    const bool exact = got == want;
    k.run(a);
    std::vector<uint8_t> again(want.size());
    dd.down(0, again.data(), again.size());
    const bool repeat = again == got;
    size_t bad = 0;
    for(size_t i = 0; i < got.size(); i += eb)
    {
        bad += std::memcmp(&got[i], &want[i], eb) != 0 ? 1 : 0;
    }
    std::printf("copy %-4s %-12s %-44s %zu wrong %s%s\n",
                dt.c_str(),
                k.what.c_str(),
                c.name,
                bad,
                repeat ? "" : "NOT REPEATABLE ",
                exact && repeat ? "PASS" : "FAIL");
    return exact && repeat ? 0 : 1;
}

/// Two rows of 64 elements 2^31 + 64 (source) and 2^31 + 128 (destination) elements apart; only the rows are
/// uploaded and compared.
int runLargeOffsets(const Kernel& k, const std::string& dt)
{
    const size_t eb = elemBytes(dt);
    const int64_t past = (int64_t{1} << 31) + 64;
    const Case c{.name = "rows 2^31 apart",
                 .e = {1, 1, 1, 1, 2, 64},
                 .s = {0, 0, 0, 0, past, 1},
                 .d = {0, 0, 0, 0, past + 64, 1}};
    const size_t sbytes = static_cast<size_t>(past + 64) * eb;
    // Row 1 at past + 64, plus one guard element on each side of it.
    const size_t dbytes = static_cast<size_t>(past + 64 + 64 + 1) * eb;
    if(!deviceHas(sbytes + dbytes))
    {
        std::printf(
            "copy %-4s %-12s %-44s skipped (device memory)\n", dt.c_str(), k.what.c_str(), c.name);
        return 0;
    }
    const DevMem ds(sbytes);
    const DevMem dd(dbytes);
    std::vector<uint8_t> rows(size_t{128} * eb);
    randomFill(rows, dt, 5);
    const size_t rb = 64 * eb;
    ds.up(0, rows.data(), rb);
    ds.up(static_cast<size_t>(past) * eb, rows.data() + rb, rb);
    HIP_OK(hipMemset(dd.at(0), 0x7f, rb + eb));
    HIP_OK(hipMemset(dd.at(static_cast<size_t>(past + 64) * eb - eb), 0x7f, rb + 2 * eb));
    const bool ran = k.run(argsFor(c, ds.p, dd.p));
    std::vector<uint8_t> g0(rb + eb);
    std::vector<uint8_t> g1(rb + 2 * eb);
    dd.down(0, g0.data(), g0.size());
    dd.down(static_cast<size_t>(past + 64) * eb - eb, g1.data(), g1.size());
    std::vector<uint8_t> poison(eb, 0x7f);
    const bool ok = ran && std::memcmp(g0.data(), rows.data(), rb) == 0
                    && std::memcmp(g0.data() + rb, poison.data(), eb) == 0
                    && std::memcmp(g1.data(), poison.data(), eb) == 0
                    && std::memcmp(g1.data() + eb, rows.data() + rb, rb) == 0
                    && std::memcmp(g1.data() + eb + rb, poison.data(), eb) == 0;
    std::printf(
        "copy %-4s %-12s %-44s %s\n", dt.c_str(), k.what.c_str(), c.name, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// More than 2^31 rows (the 64-bit row decode): dst[2 i + j] = src[i] for i < 2^30 + 3, j < 2.
int runManyRows(const Kernel& k, const std::string& dt)
{
    const size_t eb = elemBytes(dt);
    const int64_t n = (int64_t{1} << 30) + 3;
    const Case c{.name = "2^31 + 6 rows (64-bit row decode)",
                 .e = {1, 1, 1, n, 2, 1},
                 .s = {0, 0, 0, 1, 0, 1},
                 .d = {0, 0, 0, 2, 1, 1}};
    const size_t sbytes = static_cast<size_t>(n) * eb;
    const size_t dbytes = static_cast<size_t>(2 * n) * eb;
    if(!deviceHas(sbytes + dbytes))
    {
        std::printf(
            "copy %-4s %-12s %-44s skipped (device memory)\n", dt.c_str(), k.what.c_str(), c.name);
        return 0;
    }
    std::vector<uint8_t> src(sbytes);
    randomFill(src, dt, 3);
    const DevMem ds(sbytes);
    const DevMem dd(dbytes);
    ds.up(0, src.data(), sbytes);
    HIP_OK(hipMemset(dd.p, 0x7f, dbytes));
    const bool ran = k.run(argsFor(c, ds.p, dd.p));
    std::vector<uint8_t> got(dbytes);
    dd.down(0, got.data(), dbytes);
    size_t bad = 0;
    for(size_t i = 0; i < static_cast<size_t>(n); ++i)
    {
        for(size_t j = 0; j < 2; ++j)
        {
            bad += std::memcmp(&got[(2 * i + j) * eb], &src[i * eb], eb) != 0 ? 1 : 0;
        }
    }
    const bool ok = ran && bad == 0;
    std::printf("copy %-4s %-12s %-44s %zu wrong %s\n",
                dt.c_str(),
                k.what.c_str(),
                c.name,
                bad,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// JITKC_BENCH=1: large copies, bandwidth against the device's peak and a device-to-device hipMemcpy.
void bench(jitkcContext_t* ctx, jitkcKernel_t* kern, const std::string& target)
{
    const double peak = peakGBs();
    const size_t bytes = size_t{1} << 30;
    const double d2d = memcpyGBs(bytes);
    for(const std::string dt : {"f32", "f16"})
    {
        const auto eb = static_cast<int64_t>(elemBytes(dt));
        for(const int u : {1, 2, 4})
        {
            const Kernel k(ctx,
                           kern,
                           R"({"dtype":")" + dt + R"(","unroll":)" + std::to_string(u) + "}",
                           target);
            if(k.art == nullptr)
            {
                continue;
            }
            const int64_t n = static_cast<int64_t>(bytes) / eb;
            const DevMem s(bytes);
            const DevMem d(bytes);
            HIP_OK(hipMemset(s.p, 1, bytes));
            {
                const A6 e{1, 1, 1, 1, 1, n};
                const Case c{.name = "packed 1 GiB", .e = e, .s = packed(e), .d = packed(e)};
                reportBandwidth(
                    ("copy " + dt + " unroll " + std::to_string(u) + " packed 1 GiB").c_str(),
                    2.0 * static_cast<double>(bytes),
                    k.time(argsFor(c, s.p, d.p)),
                    peak,
                    d2d);
            }
            {
                // channels-last activation view with C = 64 of a 72-channel row -> packed (vector form)
                const int64_t c = 64;
                const int64_t row = 72;
                const int64_t pix = n / row;
                const A6 e{1, 1, 1, 1, pix, c};
                const Case cs{.name = "view", .e = e, .s = {0, 0, 0, 0, row, 1}, .d = packed(e)};
                reportBandwidth(
                    ("copy " + dt + " unroll " + std::to_string(u) + " NHWC view C 64 of 72")
                        .c_str(),
                    2.0 * static_cast<double>(pix * c * eb),
                    k.time(argsFor(cs, s.p, d.p)),
                    peak,
                    d2d);
            }
            {
                // short rows: C = 3 of a channels-last stem input, padded to 4 (element form, lane per row)
                const int64_t pix = n / 4;
                const A6 e{1, 1, 1, 1, pix, 3};
                const Case cs{.name = "stem", .e = e, .s = {0, 0, 0, 0, 4, 1}, .d = packed(e)};
                reportBandwidth(
                    ("copy " + dt + " unroll " + std::to_string(u) + " NHWC C 3 of 4 (element)")
                        .c_str(),
                    2.0 * static_cast<double>(pix * 3 * eb),
                    k.time(argsFor(cs, s.p, d.p)),
                    peak,
                    d2d);
            }
        }
    }
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    const std::string desc = descriptorPath(root, "conv_copy_strided");
    jitkcKernel_t* kern = loadKernel(ctx, desc);
    if(kern == nullptr)
    {
        return 1;
    }
    int failures = 0;
    int runs = 0;
    if(benchMode())
    {
        bench(ctx, kern, target);
    }
    else
    {
        // Under the emulator bf16 runs one unroll: it moves the same 2-byte elements as f16, whose every unroll
        // runs (the 2^31 offsets too).
        jitkc_test::EmuSample sample;
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            for(const int u : {1, 2, 4})
            {
                if(!sample.keep(dt == "bf16" ? dt : dt + "/" + std::to_string(u)))
                {
                    continue;
                }
                const Kernel k(ctx,
                               kern,
                               R"({"dtype":")" + dt + R"(","unroll":)" + std::to_string(u) + "}",
                               target);
                if(k.art == nullptr)
                {
                    ++failures;
                    continue;
                }
                for(const Case& c : cases())
                {
                    failures += runCase(k, c, dt);
                    ++runs;
                }
                if(u == 2)
                {
                    failures += runLargeOffsets(k, dt);
                    ++runs;
                    // A negative extent is refused by the facts.
                    const Case bad{
                        .name = "fact rejection", .e = {1, 1, 1, 1, -1, 4}, .s = {}, .d = {}};
                    const bool refused = !k.check(argsFor(bad, nullptr, nullptr)).empty();
                    std::printf("copy %-4s %-12s %-44s %s\n",
                                dt.c_str(),
                                k.what.c_str(),
                                "negative extent refused",
                                refused ? "PASS" : "FAIL");
                    failures += refused ? 0 : 1;
                    ++runs;
                    // 2^31 rows are 2^31 lanes' work: hours on the emulator.
                    if(dt == "f16" && !jitkc_test::emuCases())
                    {
                        failures += runManyRows(k, dt);
                        ++runs;
                    }
                }
            }
        }
        sample.report("conv_copy_strided");
        if(jitkc_test::emuCases())
        {
            std::printf("emulator: the 2^31 + 6 rows case skipped (2^31 lanes' work)\n");
        }
        std::printf("%d runs, %d failures\n", runs, failures);
    }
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
