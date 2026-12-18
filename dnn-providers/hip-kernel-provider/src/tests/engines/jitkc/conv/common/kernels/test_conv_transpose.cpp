// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_transpose: the batched LDS-tiled transpose against a host transpose, bit for bit, through the C API JIT,
// in f32, f16 and bf16 at both tile sizes. Cases: NCHW -> NHWC and NHWC -> NCHW activations (2-D and 3-D, with
// and without whole 16-byte rows), KCRS -> KRSC and KRSC -> KCRS filters, a per-group filter transpose, strided
// views on both sides, single rows and columns, misaligned pointers, zero batches, and more tiles than the
// grid (grid-strided). The destination is poisoned first and compared whole (elements outside the view stay
// untouched); a second launch gives the same bits. Past 2^31: batch 1 starts 2^31 + 128 elements into the
// source and the destination (every dtype; when the device has the memory). JITKC_BENCH=1 times NCHW <-> NHWC on
// large activations against the device's peak bandwidth and a device-to-device hipMemcpy. Under the emulator
// (emuCases()) bf16 runs one tile and the more-tiles-than-the-grid case is skipped.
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

struct Case
{
    const char* name;
    int64_t batches, rows, cols;
    int64_t srcRowPad = 0, dstRowPad = 0, srcBatchPad = 0, dstBatchPad = 0;
    int64_t srcShift = 0, dstShift = 0;

    int64_t srcSr() const
    {
        return cols + srcRowPad;
    }
    int64_t dstSr() const
    {
        return rows + dstRowPad;
    }
    int64_t srcSb() const
    {
        return rows * srcSr() + srcBatchPad;
    }
    int64_t dstSb() const
    {
        return cols * dstSr() + dstBatchPad;
    }
};

Args argsFor(const Case& c, const void* src, const void* dst)
{
    Args a;
    a.ptr("src", src)
        .ptr("dst", dst)
        .i("batches", c.batches)
        .i("rows", c.rows)
        .i("cols", c.cols)
        .i("src_sb", c.srcSb())
        .i("src_sr", c.srcSr())
        .i("dst_sb", c.dstSb())
        .i("dst_sr", c.dstSr());
    return a;
}

std::vector<Case> cases()
{
    return {
        {.name = "NCHW -> NHWC, HW 7x9", .batches = 2, .rows = 5, .cols = 63},
        {.name = "NCHW -> NHWC, HW 8x16, C 64", .batches = 2, .rows = 64, .cols = 128},
        {.name = "NCDHW -> NDHWC, DHW 3x5x7, C 24", .batches = 2, .rows = 24, .cols = 105},
        {.name = "NHWC -> NCHW, HW 7x9, C 40", .batches = 3, .rows = 63, .cols = 40},
        {.name = "NHWC -> NCHW, HW 16x8, C 96", .batches = 2, .rows = 128, .cols = 96},
        {.name = "KCRS -> KRSC, 3x3", .batches = 6, .rows = 5, .cols = 9},
        {.name = "KRSC -> KCRS, 3x3, C 32", .batches = 16, .rows = 9, .cols = 32},
        {.name = "per-group [K/G][taps C/G] -> [taps C/G][K/G]",
         .batches = 4,
         .rows = 8,
         .cols = 27},
        {.name = "strided views",
         .batches = 3,
         .rows = 70,
         .cols = 90,
         .srcRowPad = 6,
         .dstRowPad = 10,
         .srcBatchPad = 17,
         .dstBatchPad = 9},
        {.name = "strided views, whole vectors",
         .batches = 2,
         .rows = 72,
         .cols = 96,
         .srcRowPad = 8,
         .dstRowPad = 16,
         .srcBatchPad = 32,
         .dstBatchPad = 64},
        {.name = "one row", .batches = 3, .rows = 1, .cols = 77},
        {.name = "one column", .batches = 3, .rows = 77, .cols = 1},
        {.name = "misaligned pointers",
         .batches = 2,
         .rows = 64,
         .cols = 64,
         .srcRowPad = 0,
         .dstRowPad = 0,
         .srcBatchPad = 0,
         .dstBatchPad = 0,
         .srcShift = 1,
         .dstShift = 3},
        {.name = "zero batches", .batches = 0, .rows = 16, .cols = 16},
        {.name = "more tiles than the grid (2^20 + 5 batches)",
         .batches = (int64_t{1} << 20) + 5,
         .rows = 1,
         .cols = 2},
    };
}

void reference(const Case& c,
               const std::vector<uint8_t>& src,
               std::vector<uint8_t>& want,
               size_t eb)
{
    for(int64_t b = 0; b < c.batches; ++b)
    {
        for(int64_t r = 0; r < c.rows; ++r)
        {
            for(int64_t col = 0; col < c.cols; ++col)
            {
                const auto s
                    = static_cast<size_t>(c.srcShift + b * c.srcSb() + r * c.srcSr() + col);
                const auto d
                    = static_cast<size_t>(c.dstShift + b * c.dstSb() + col * c.dstSr() + r);
                std::memcpy(&want[d * eb], &src[s * eb], eb);
            }
        }
    }
}

int runCase(const Kernel& k, const Case& c, const std::string& dt)
{
    const size_t eb = elemBytes(dt);
    const int64_t sElems = c.srcShift + std::max<int64_t>(1, c.batches * c.srcSb());
    const int64_t dElems = c.dstShift + std::max<int64_t>(1, c.batches * c.dstSb());
    std::vector<uint8_t> src(static_cast<size_t>(sElems) * eb);
    randomFill(src, dt, 17);
    std::vector<uint8_t> want(static_cast<size_t>(dElems) * eb, 0x7f);
    reference(c, src, want, eb);
    const DevMem ds(src.size());
    const DevMem dd(want.size());
    ds.up(0, src.data(), src.size());
    HIP_OK(hipMemset(dd.p, 0x7f, want.size()));
    const Args a = argsFor(c,
                           ds.at(static_cast<size_t>(c.srcShift) * eb),
                           dd.at(static_cast<size_t>(c.dstShift) * eb));
    if(!k.run(a))
    {
        std::printf("transpose %-4s %-24s %-48s FAIL (check / launch)\n",
                    dt.c_str(),
                    k.what.c_str(),
                    c.name);
        return 1;
    }
    std::vector<uint8_t> got(want.size());
    dd.down(0, got.data(), got.size());
    k.run(a);
    std::vector<uint8_t> again(want.size());
    dd.down(0, again.data(), again.size());
    size_t bad = 0;
    for(size_t i = 0; i < got.size(); i += eb)
    {
        bad += std::memcmp(&got[i], &want[i], eb) != 0 ? 1 : 0;
    }
    const bool repeat = again == got;
    const bool ok = bad == 0 && repeat;
    std::printf("transpose %-4s %-24s %-48s %zu wrong %s%s\n",
                dt.c_str(),
                k.what.c_str(),
                c.name,
                bad,
                repeat ? "" : "NOT REPEATABLE ",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/// Batch 1 starts 2^31 + 128 elements into both tensors; only the two batches are moved and compared.
int runLargeOffsets(const Kernel& k, const std::string& dt)
{
    const size_t eb = elemBytes(dt);
    Case c{.name = "batch 1 past element 2^31", .batches = 2, .rows = 40, .cols = 72};
    const int64_t past = (int64_t{1} << 31) + 128;
    c.srcBatchPad = past - c.rows * c.srcSr();
    c.dstBatchPad = past - c.cols * c.dstSr();
    const int64_t per = c.rows * c.cols;
    const size_t bytes = static_cast<size_t>(past + per) * eb;
    if(!deviceHas(2 * bytes))
    {
        std::printf("transpose %-4s %-24s %-48s skipped (device memory)\n",
                    dt.c_str(),
                    k.what.c_str(),
                    c.name);
        return 0;
    }
    const DevMem ds(bytes);
    const DevMem dd(bytes);
    std::vector<uint8_t> src(static_cast<size_t>(2 * per) * eb);
    randomFill(src, dt, 23);
    const size_t pb = static_cast<size_t>(per) * eb;
    ds.up(0, src.data(), pb);
    ds.up(static_cast<size_t>(past) * eb, src.data() + pb, pb);
    HIP_OK(hipMemset(dd.at(0), 0x7f, pb));
    HIP_OK(hipMemset(dd.at(static_cast<size_t>(past) * eb), 0x7f, pb));
    const bool ran = k.run(argsFor(c, ds.p, dd.p));
    std::vector<uint8_t> got(2 * pb);
    dd.down(0, got.data(), pb);
    dd.down(static_cast<size_t>(past) * eb, got.data() + pb, pb);
    // The reference on the compact copies (batch stride rows * cols on both sides).
    const Case compact{.name = c.name, .batches = 2, .rows = c.rows, .cols = c.cols};
    std::vector<uint8_t> want(2 * pb, 0x7f);
    reference(compact, src, want, eb);
    const bool ok = ran && got == want;
    std::printf("transpose %-4s %-24s %-48s %s\n",
                dt.c_str(),
                k.what.c_str(),
                c.name,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

void bench(jitkcContext_t* ctx, jitkcKernel_t* kern, const std::string& target)
{
    const double peak = peakGBs();
    const double d2d = memcpyGBs(size_t{1} << 30);
    struct Shape
    {
        const char* name;
        int64_t n, c, hw;
    };
    // Activation classes: early layers (few channels, large planes), mid layers, late layers (many channels).
    // The batch is scaled so each tensor holds at least 1 GiB: smaller ones stay in the last-level cache between
    // launches and read faster than memory.
    const std::array<Shape, 4> shapes{
        {{.name = "C 64 HW 112x112", .n = 0, .c = 64, .hw = int64_t{112} * 112},
         {.name = "C 256 HW 56x56", .n = 0, .c = 256, .hw = int64_t{56} * 56},
         {.name = "C 1024 HW 14x14", .n = 0, .c = 1024, .hw = int64_t{14} * 14},
         {.name = "C 32 DHW 32x64x64 (3-D)", .n = 0, .c = 32, .hw = int64_t{32} * 64 * 64}}};
    for(const std::string dt : {"f32", "f16"})
    {
        const auto eb = static_cast<int64_t>(elemBytes(dt));
        for(const int tile : {32, 64})
        {
            const Kernel k(ctx,
                           kern,
                           R"({"dtype":")" + dt + R"(","tile":)" + std::to_string(tile) + "}",
                           target);
            if(k.art == nullptr)
            {
                continue;
            }
            for(Shape s : shapes)
            {
                s.n = ((int64_t{1} << 30) / eb + s.c * s.hw - 1) / (s.c * s.hw);
                const int64_t elems = s.n * s.c * s.hw;
                const DevMem a(static_cast<size_t>(elems * eb));
                const DevMem b(static_cast<size_t>(elems * eb));
                HIP_OK(hipMemset(a.p, 1, a.bytes));
                const Case toNhwc{.name = "", .batches = s.n, .rows = s.c, .cols = s.hw};
                const Case toNchw{.name = "", .batches = s.n, .rows = s.hw, .cols = s.c};
                const double bytes = 2.0 * static_cast<double>(elems * eb);
                const std::string tag = "transpose " + dt + " tile " + std::to_string(tile) + " ";
                reportBandwidth(
                    (tag + "NCHW->NHWC N " + std::to_string(s.n) + " " + s.name).c_str(),
                    bytes,
                    k.time(argsFor(toNhwc, a.p, b.p)),
                    peak,
                    d2d);
                reportBandwidth(
                    (tag + "NHWC->NCHW N " + std::to_string(s.n) + " " + s.name).c_str(),
                    bytes,
                    k.time(argsFor(toNchw, a.p, b.p)),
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
    jitkcKernel_t* kern = loadKernel(ctx, descriptorPath(root, "conv_transpose"));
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
        // Under the emulator bf16 runs one tile: it moves the same 2-byte elements as f16, whose both tiles run
        // (the 2^31 offsets too).
        jitkc_test::EmuSample sample;
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            for(const int tile : {32, 64})
            {
                if(!sample.keep(dt == "bf16" ? dt : dt + "/" + std::to_string(tile)))
                {
                    continue;
                }
                const Kernel k(ctx,
                               kern,
                               R"({"dtype":")" + dt + R"(","tile":)" + std::to_string(tile) + "}",
                               target);
                if(k.art == nullptr)
                {
                    ++failures;
                    continue;
                }
                for(const Case& c : cases())
                {
                    // More tiles than the grid: 2^20 + 5 workgroups of 256 lanes, hours on the emulator.
                    if(jitkc_test::emuCases() && c.batches > (int64_t{1} << 20))
                    {
                        continue;
                    }
                    failures += runCase(k, c, dt);
                    ++runs;
                }
                if(tile == 64)
                {
                    failures += runLargeOffsets(k, dt);
                    ++runs;
                    // A source row stride shorter than the row is refused by the facts.
                    const Case bad{.name = "", .batches = 1, .rows = 4, .cols = 8, .srcRowPad = -1};
                    const bool refused = !k.check(argsFor(bad, nullptr, nullptr)).empty();
                    std::printf("transpose %-4s %-24s %-48s %s\n",
                                dt.c_str(),
                                k.what.c_str(),
                                "src_sr < cols refused",
                                refused ? "PASS" : "FAIL");
                    failures += refused ? 0 : 1;
                    ++runs;
                }
            }
        }
        sample.report("conv_transpose");
        if(jitkc_test::emuCases())
        {
            std::printf(
                "emulator: the more-tiles-than-the-grid case skipped (2^20 + 5 workgroups)\n");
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
