// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// jitkc-ctest: dir=tests/ctl
// GPU checks of device loop exits (jitkc.while_, jitkc.break_, jitkc.continue_): tests/ctl/ctl_gpu.jitkc.
//   jitkc_test_ctl <tests/ctl dir> [target]
// Every case runs in both block orders and is compared with a CPU reference: uniform and divergent while_
// conditions, carried values with break_ / continue_, nested loops (break from the inner one only), zero-trip
// loops, continue_ in for_, persistent loops over an atomic counter (per lane and per workgroup with barriers),
// a search with early exit, an if_ with results whose then body breaks, a device function whose loop breaks.
#include "common/rowwise_test_util.h"

#include <algorithm>

using rw::Compiled;
using rw::DevBuf;

namespace
{

template <typename T>
std::vector<T> get(const DevBuf& b, size_t n)
{
    std::vector<uint8_t> raw = b.download();
    std::vector<T> v(n);
    std::memcpy(v.data(), raw.data(), n * sizeof(T));
    return v;
}

template <typename T>
void put(DevBuf& b, const std::vector<T>& v)
{
    std::vector<uint8_t> raw(v.size() * sizeof(T));
    std::memcpy(raw.data(), v.data(), raw.size());
    b.upload(raw);
}

struct Run
{
    const char* kase;
    int m;
    int kb;
    int grid; // 0: one lane per element
};

} // namespace

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::fprintf(stderr, "usage: %s <tests/ctl dir> [target]\n", argv[0]);
        return 2;
    }
    const char* target = argc > 2 ? argv[2] : "gfx1151";
    const std::string desc = std::string(argv[1]) + "/ctl_gpu.jitkcd.json";
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkcKernel_t* k;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &k, &d) != JITKC_STATUS_SUCCESS)
    {
        std::printf("load failed: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    int fails = 0;
    const auto check = [&](const std::string& what, bool ok, const std::string& detail) {
        std::printf("  %-44s %s %s\n", what.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
        fails += !ok;
    };
    const int n = 5000; // not a multiple of 256: the last workgroup has idle lanes
    const int nwg = (n + 255) / 256;
    const int tiles = 20; // persistent_wg: tiles of 256 items
    const size_t cap = 8192;
    std::vector<int32_t> iin(n);
    std::vector<float> x(n);
    for(int i = 0; i < n; ++i)
    {
        iin[i] = (i * 37) % 101 + 1;
        x[i] = static_cast<float>((i * 29) % 17 - 5) * 0.25f; // exact in f32
    }
    DevBuf diin(static_cast<size_t>(n) * 4);
    DevBuf dx(static_cast<size_t>(n) * 4);
    DevBuf dout(cap * 4);
    DevBuf dout2(cap * 4);
    DevBuf doutf(cap * 4);
    DevBuf dctr(64);
    put(diin, iin);
    put(dx, x);
    const std::vector<Run> runs = {{.kase = "collatz", .m = 200, .kb = 0, .grid = 0},
                                   {.kase = "uniform", .m = 50, .kb = 31, .grid = 0},
                                   {.kase = "uniform", .m = 50, .kb = 1000, .grid = 0},
                                   {.kase = "zero_trip", .m = 0, .kb = 0, .grid = 0},
                                   {.kase = "nested", .m = 6, .kb = 9, .grid = 0},
                                   {.kase = "continue_for", .m = 40, .kb = 0, .grid = 0},
                                   {.kase = "persistent", .m = 0, .kb = 0, .grid = 3},
                                   {.kase = "persistent_wg", .m = tiles, .kb = 0, .grid = 4},
                                   {.kase = "search", .m = 60, .kb = 50, .grid = 0},
                                   {.kase = "search", .m = 60, .kb = 1000, .grid = 0},
                                   {.kase = "if_exit", .m = 30, .kb = 90, .grid = 0},
                                   {.kase = "func_loop", .m = 30, .kb = 95, .grid = 0}};
    for(const char* order : {"default", "program"})
    {
        for(const Run& r : runs)
        {
            const std::string name = std::string(r.kase) + " (" + order + ", m="
                                     + std::to_string(r.m) + ", kb=" + std::to_string(r.kb) + ")";
            Compiled cc;
            if(!cc.build(ctx,
                         k,
                         std::string(R"({"case":")") + r.kase + R"(","order":")" + order + "\"}",
                         target))
            {
                check(name, false, cc.err);
                continue;
            }
            dout.fill(0);
            dout2.fill(0);
            doutf.fill(0);
            dctr.fill(0);
            const int grid = r.grid != 0 ? r.grid : nwg;
            jitkcArgs_t* a;
            jitkcArgsCreate(&a);
            jitkcArgsSetPtr(a, "iin", diin.p);
            jitkcArgsSetPtr(a, "x", dx.p);
            jitkcArgsSetPtr(a, "out", dout.p);
            jitkcArgsSetPtr(a, "out2", dout2.p);
            jitkcArgsSetPtr(a, "outf", doutf.p);
            jitkcArgsSetPtr(a, "ctr", dctr.p);
            jitkcArgsSetInt(a, "n", n);
            jitkcArgsSetInt(a, "m", r.m);
            jitkcArgsSetInt(a, "kb", r.kb);
            jitkcArgsSetInt(a, "z", 0);
            jitkcArgsSetInt(a, "nwg", grid);
            const bool ok = cc.launch(a);
            RW_HIP(hipDeviceSynchronize());
            jitkcArgsDestroy(a);
            if(!ok)
            {
                check(name, false, cc.err);
                continue;
            }
            const auto o = get<int32_t>(dout, cap);
            const auto o2 = get<int32_t>(dout2, cap);
            const auto of = get<float>(doutf, cap);
            // Reference values per element: e1 -> out, e2 -> out2, ef -> outf (unchecked when absent).
            std::vector<int32_t> e1(cap, 0);
            std::vector<int32_t> e2(cap, 0);
            std::vector<float> ef(cap, 0.0f);
            const std::string c = r.kase;
            for(int i = 0; i < n; ++i)
            {
                if(c == "collatz")
                {
                    int v = iin[i];
                    int s = 0;
                    while(v != 1 && s < r.m)
                    {
                        v = (v % 2 == 0) ? v / 2 : v * 3 + 1;
                        ++s;
                    }
                    e1[i] = s;
                    e2[i] = v;
                }
                else if(c == "uniform")
                {
                    int kk = 0;
                    int acc = 0;
                    while(kk < r.m)
                    {
                        if(kk % 3 == 0)
                        {
                            ++kk;
                            continue;
                        }
                        if(kk == r.kb)
                        {
                            acc += 1000;
                            break;
                        }
                        acc += kk * iin[i];
                        ++kk;
                    }
                    e1[i] = acc;
                    e2[i] = kk;
                }
                else if(c == "zero_trip")
                {
                    e1[i] = iin[i];
                    ef[i] = 1.5f;
                }
                else if(c == "nested")
                {
                    int acc = 0;
                    for(int row = 0; row < r.m; ++row)
                    {
                        if(row % 2 == 1)
                        {
                            acc += 1;
                            continue;
                        }
                        int j = 0;
                        while(j < r.kb)
                        {
                            if(iin[(i + row * 7 + j) % n] % 5 == 0)
                            {
                                break;
                            }
                            ++j;
                        }
                        acc += j * (row + 1);
                    }
                    e1[i] = acc;
                }
                else if(c == "continue_for")
                {
                    float s = 0.0f;
                    int cnt = 0;
                    for(int j = 0; j < r.m; ++j)
                    {
                        const float v = x[(i + j) % n];
                        if(v < 0.0f)
                        {
                            continue;
                        }
                        s += v;
                        ++cnt;
                    }
                    int cv = 0;
                    for(int j = 0; j < r.m + i % 5; ++j)
                    {
                        cv += (j % 4 == 0) ? j : 0;
                    }
                    ef[i] = s;
                    e1[i] = cnt;
                    e2[i] = cv;
                }
                else if(c == "search")
                {
                    int j = 0;
                    int found = -1;
                    while(j < r.m)
                    {
                        if(iin[(i * 13 + j) % n] == r.kb)
                        {
                            found = j;
                            break;
                        }
                        ++j;
                    }
                    e1[i] = found;
                    e2[i] = j;
                }
                else if(c == "if_exit")
                {
                    int s = 0;
                    for(int j = 0; j < r.m; ++j)
                    {
                        const int v = iin[(i + j) % n];
                        if(v > r.kb)
                        {
                            break;
                        }
                        s += v;
                    }
                    e1[i] = s;
                }
                else if(c == "func_loop")
                {
                    int res = -1;
                    for(int j = 0; j < r.m; ++j)
                    {
                        if(iin[(i + j) % n] >= r.kb)
                        {
                            res = j;
                            break;
                        }
                    }
                    e1[i] = res;
                }
                else if(c == "persistent")
                {
                    e1[i] = i * 3 + 1;
                    e2[i] = 1; // every work item taken exactly once
                }
            }
            if(c == "persistent_wg")
            {
                for(int e = 0; e < tiles * 256; ++e)
                {
                    e1[e] = e + 7;
                    e2[e] = 1;
                }
            }
            int bad = 0;
            int first = -1;
            for(size_t e = 0; e < cap; ++e)
            {
                const bool wrong = o[e] != e1[e] || o2[e] != e2[e] || of[e] != ef[e];
                if(wrong && first < 0)
                {
                    first = static_cast<int>(e);
                }
                bad += static_cast<int>(wrong);
            }
            std::string detail = std::to_string(bad) + " wrong";
            if(first >= 0)
            {
                detail += "; first at " + std::to_string(first) + ": got "
                          + std::to_string(o[first]) + "/" + std::to_string(o2[first]) + "/"
                          + std::to_string(of[first]) + ", want " + std::to_string(e1[first]) + "/"
                          + std::to_string(e2[first]) + "/" + std::to_string(ef[first]);
            }
            check(name, bad == 0, detail);
        }
    }
    std::printf("%s\n", (fails != 0) ? "FAILED" : "ALL PASSED");
    jitkcKernelDestroy(k);
    jitkcContextDestroy(ctx);
    return (fails != 0) ? 1 : 0;
}
