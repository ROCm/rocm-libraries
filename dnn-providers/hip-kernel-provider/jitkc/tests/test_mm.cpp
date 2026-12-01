// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// jitkc-ctest: dir=tests/mm
// GPU checks of the memory model: tests/mm/mm_gpu.jitkc.
//   jitkc_test_mm <tests/mm dir> [target]
// atomics: f32 add/max (no_fine_grained), i32 add/max/xor, a CAS with exactly one winner;
// last_block: per-workgroup partials, an acq_rel arrival counter, the last workgroup sums (std.xwg);
// spin: workgroup 0 releases a flag, the others spin with an acquire load and copy its data.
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

} // namespace

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::fprintf(stderr, "usage: %s <tests/mm dir> [target]\n", argv[0]);
        return 2;
    }
    const char* target = argc > 2 ? argv[2] : "gfx1151";
    std::string desc = std::string(argv[1]) + "/mm_gpu.jitkcd.json";
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_kernel* k;
    jitkc_diag* d = nullptr;
    if(jitkc_kernel_load_file(ctx, desc.c_str(), &k, &d) != JITKC_OK)
    {
        std::printf("load failed: %s\n", jitkc_diag_message(d));
        return 1;
    }
    int fails = 0;
    auto check = [&](const char* what, bool ok, const std::string& detail) {
        std::printf("  %-44s %s %s\n", what, ok ? "PASS" : "FAIL", detail.c_str());
        fails += !ok;
    };
    const int n = 10000, nwg = (n + 255) / 256;
    std::vector<float> x(n);
    double sum = 0;
    float mx = -1e30f;
    for(int i = 0; i < n; ++i)
    {
        x[i] = (float)((i * 37) % 101) * 0.25f; // exact in f32: sums are exact, order-independent
        sum += x[i];
        mx = std::max(mx, x[i]);
    }
    DevBuf dx(n * 4), dout(64), diout(4 * 256 * 64), dws(nwg * 4), dflag(64);
    std::vector<uint8_t> raw(n * 4);
    std::memcpy(raw.data(), x.data(), raw.size());
    dx.upload(raw);
    for(const char* c : {"atomics", "last_block", "spin"})
    {
        Compiled cc;
        if(!cc.build(ctx, k, std::string("{\"case\":\"") + c + "\"}", target))
        {
            check(c, false, cc.err);
            continue;
        }
        const int grid = std::string(c) == "spin" ? 16 : nwg;
        dout.fill(0);
        diout.fill(0);
        dws.fill(0);
        dflag.fill(0);
        if(std::string(c) == "atomics")
        {
            std::vector<uint8_t> init(64, 0);
            float neg = -1e30f;
            std::memcpy(&init[4], &neg, 4);
            dout.upload(init);
        }
        jitkc_args* a;
        jitkc_args_create(&a);
        jitkc_args_set_ptr(a, "x", dx.p);
        jitkc_args_set_ptr(a, "out", dout.p);
        jitkc_args_set_ptr(a, "iout", diout.p);
        jitkc_args_set_ptr(a, "ws", dws.p);
        jitkc_args_set_ptr(a, "flag", dflag.p);
        jitkc_args_set_int(a, "n", n);
        jitkc_args_set_int(a, "nwg", grid);
        bool ok = cc.launch(a);
        RW_HIP(hipDeviceSynchronize());
        jitkc_args_destroy(a);
        if(!ok)
        {
            check(c, false, cc.err);
            continue;
        }
        auto f = get<float>(dout, 2);
        auto iv = get<int32_t>(diout, 256 * 16);
        if(std::string(c) == "atomics")
        {
            int xr = 0;
            for(int i = 0; i < n; ++i)
                xr ^= i;
            check("atomics: f32 add (native, no_fine_grained)",
                  f[0] == (float)sum,
                  std::to_string(f[0]) + " vs " + std::to_string(sum));
            check("atomics: f32 max", f[1] == mx, std::to_string(f[1]));
            check("atomics: i32 add / max / xor",
                  iv[0] == n && iv[1] == n - 1 && iv[2] == xr,
                  std::to_string(iv[0]) + " " + std::to_string(iv[1]) + " "
                      + std::to_string(iv[2]));
            check("atomics: CAS has exactly one winner", iv[3] == 1, std::to_string(iv[3]));
        }
        else if(std::string(c) == "last_block")
            check("last_block: acq_rel counter + last-workgroup sum",
                  f[0] == (float)sum,
                  std::to_string(f[0]) + " vs " + std::to_string(sum));
        else
        {
            int bad = 0;
            for(int w = 1; w < grid; ++w)
                for(int t = 0; t < 256; ++t)
                    bad += iv[w * 256 + t] != t * 3 + 7 + w;
            check("spin: release flag / repeat_until acquire",
                  bad == 0,
                  std::to_string(bad) + " wrong of " + std::to_string((grid - 1) * 256));
        }
    }
    std::printf("%s\n", fails ? "FAILED" : "ALL PASSED");
    jitkc_kernel_destroy(k);
    jitkc_context_destroy(ctx);
    return fails ? 1 : 0;
}
