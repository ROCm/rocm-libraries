// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-ctest: dir=tests/std
// jitkc-std self-tests (wave32 and wave64).
//   jitkc_test_std <tests/std dir> [target] [name...]
//
// 1. tests/std/std_selftest: the RDNA wave32 shuffle / buffer / swizzled-LDS checks with expected values
//    held here (skipped on other targets).
// 2. Every tests/std/selftest/<module>.jitkcd.json (or the names given): a module self-test kernel. Each one
//    computes, per slot s and thread t, the module's result `got[s * NT + t]` and an independently
//    computed reference `want[s * NT + t]` (plain jitkc ops, or a closed form), both as i32 bit patterns;
//    the runner compares bits. Params (by convention): got, want (ptr<i32,global>, 256 slots x 1024 threads,
//    pre-filled with the same sentinel, so untouched slots compare equal), x (4096 i32 inputs,
//    x[i] = splitmix32(i)), n (4096), scratch (ptr<i32,global>, 4096 zeros), tol (ptr<i32,global>, per
//    slot and thread: 0 = bits must match, k > 0 = f32 values within k ulps, same sign). One workgroup per launch
//    (the descriptor's launch.workgroup; a test may size it from target.wave_size). A target the test
//    declines (constraints, jitkc.require) is SKIP. Adding a module test needs no change here.
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "common/test_util.h"

namespace
{

struct Loaded
{
    jitkc_artifact* art = nullptr;
    hipModule_t mod{};
    hipFunction_t fn{};
};

// Compiles and loads; returns 0 ok, 1 error, 2 unsupported (skip).
int build(jitkc_context* ctx, const std::string& desc, const std::string& target, Loaded& L)
{
    jitkc_kernel* k;
    jitkc_diag* d = nullptr;
    if(jitkc_kernel_load_file(ctx, desc.c_str(), &k, &d) != JITKC_OK)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkc_diag_message(d));
        return 1;
    }
    jitkc_status s = jitkc_compile(ctx, k, nullptr, target.c_str(), nullptr, &L.art, &d);
    if(s == JITKC_ERROR_UNSUPPORTED)
    {
        std::printf("    (declined: %s)\n", jitkc_diag_message(d));
        return 2;
    }
    if(s != JITKC_OK)
    {
        std::fprintf(stderr, "compile %s: %s\n", desc.c_str(), jitkc_diag_message(d));
        return 1;
    }
    const void* co;
    size_t cosz;
    jitkc_artifact_code_object(L.art, &co, &cosz);
    HIP_OK(hipModuleLoadData(&L.mod, co));
    HIP_OK(hipModuleGetFunction(&L.fn, L.mod, jitkc_artifact_symbol(L.art)));
    return 0;
}

void launch(Loaded& L, jitkc_args* a, uint32_t* threads)
{
    size_t ks = 0;
    jitkc_artifact_pack_kernargs(L.art, a, nullptr, 0, &ks, nullptr);
    std::vector<uint8_t> kbuf(ks);
    jitkc_artifact_pack_kernargs(L.art, a, kbuf.data(), ks, &ks, nullptr);
    uint32_t grid[3], block[3], lds;
    jitkc_artifact_launch_dims(L.art, a, grid, block, &lds, nullptr);
    if(threads)
        *threads = block[0] * block[1] * block[2];
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                   kbuf.data(),
                   HIP_LAUNCH_PARAM_BUFFER_SIZE,
                   &ks,
                   HIP_LAUNCH_PARAM_END};
    HIP_OK(hipModuleLaunchKernel(
        L.fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], lds, nullptr, nullptr, cfg));
    HIP_OK(hipDeviceSynchronize());
}

// The original RDNA wave32 self-test (expected values computed here).
int legacy(jitkc_context* ctx, const std::string& root, const std::string& target)
{
    Loaded L;
    int b = build(ctx, root + "/std_selftest.jitkcd.json", target, L);
    if(b == 2)
    {
        std::printf("std_selftest           SKIP\n");
        return 0;
    }
    if(b)
        return 1;
    const int slots = 16, n = 10;
    std::vector<int32_t> x(n + 64, 0), y(slots * 32, -7);
    for(int i = 0; i < n + 64; ++i)
        x[i] = 1000 + i;
    void *dx, *dy;
    HIP_OK(hipMalloc(&dx, x.size() * 4));
    HIP_OK(hipMalloc(&dy, y.size() * 4));
    HIP_OK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dy, y.data(), y.size() * 4, hipMemcpyHostToDevice));
    jitkc_args* a;
    jitkc_args_create(&a);
    jitkc_args_set_ptr(a, "y", dy);
    jitkc_args_set_ptr(a, "x", dx);
    jitkc_args_set_int(a, "n", n);
    launch(L, a, nullptr);
    HIP_OK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    std::vector<int32_t> x2(x.size());
    HIP_OK(hipMemcpy(x2.data(), dx, x.size() * 4, hipMemcpyDeviceToHost));

    const char* names[slots] = {"xor16",
                                "dpp row_shr(1)",
                                "dpp row_xmask(3)",
                                "swizzle xor(5)",
                                "from_lane(31-l)",
                                "reduce add 32",
                                "reduce max 8",
                                "ballot(l<5)",
                                "perm HI_HALVES",
                                "tree add",
                                "dpp row_mirror",
                                "swizzle bcast(2,8)",
                                "buffer load (OOB->0)",
                                "buffer masked",
                                "lds xor swizzle",
                                "lds swizzle offset"};
    int failures = 0;
    for(int s = 0; s < slots; ++s)
    {
        int bad = 0;
        for(int l = 0; l < 32; ++l)
        {
            int cc = (l * 7) % 32;
            int32_t want = 0;
            switch(s)
            {
            case 0:
                want = l ^ 16;
                break;
            case 1:
                want = (l % 16) == 0 ? 0 : l - 1;
                break;
            case 2:
                want = l ^ 3;
                break;
            case 3:
                want = l ^ 5;
                break;
            case 4:
                want = 31 - l;
                break;
            case 5:
                want = 496;
                break;
            case 6:
                want = l | 7;
                break;
            case 7:
                want = 0x1f;
                break;
            case 8:
                want = 0x44338877;
                break;
            case 9:
                want = 6 * l;
                break;
            case 10:
                want = (l & ~15) + 15 - (l & 15);
                break;
            case 11:
                want = (l & ~7) + 2;
                break;
            case 12:
                want = l < n ? 1000 + l : 0;
                break;
            case 13:
                want = l < 3 ? 1000 + l : 0;
                break;
            case 14:
                want = 100 * l + cc;
                break;
            case 15:
                want = l * 32 + (((cc / 8) ^ (l % 4)) * 8) + cc % 8;
                break;
            }
            if(y[s * 32 + l] != want)
            {
                if(!bad)
                    std::printf("  %s: lane %d got %d want %d\n", names[s], l, y[s * 32 + l], want);
                ++bad;
            }
        }
        std::printf("  %-22s %s\n", names[s], bad ? "FAIL" : "PASS");
        failures += bad != 0;
    }
    bool untouched = x2 == x;
    std::printf("  %-22s %s\n", "buffer OOB store", untouched ? "PASS" : "FAIL");
    failures += !untouched;
    (void)hipModuleUnload(L.mod);
    std::printf("std_selftest           %s\n", failures ? "FAIL" : "PASS");
    return failures != 0;
}

uint32_t splitmix32(uint32_t i)
{
    uint64_t z = (uint64_t(i) + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return uint32_t(z ^ (z >> 31));
}

// One module self-test: 0 pass, 1 fail, 2 skip.
int module_test(jitkc_context* ctx, const std::string& desc, const std::string& target)
{
    std::string name = std::filesystem::path(desc).stem().stem().string();
    Loaded L;
    int b = build(ctx, desc, target, L);
    if(b == 2)
    {
        std::printf("%-22s SKIP\n", name.c_str());
        return 2;
    }
    if(b)
    {
        std::printf("%-22s FAIL (build)\n", name.c_str());
        return 1;
    }
    const size_t SLOTS = 256, MAXT = 1024, N = 4096;
    const int32_t SENT = -0x5a5a5a5b;
    std::vector<int32_t> x(N), zero(N, 0), got(SLOTS * MAXT, SENT), tol0(SLOTS * MAXT, 0);
    for(size_t i = 0; i < N; ++i)
        x[i] = int32_t(splitmix32(uint32_t(i)));
    void *dg, *dw, *dx, *ds, *dt;
    HIP_OK(hipMalloc(&dt, got.size() * 4));
    HIP_OK(hipMemcpy(dt, tol0.data(), got.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMalloc(&dg, got.size() * 4));
    HIP_OK(hipMalloc(&dw, got.size() * 4));
    HIP_OK(hipMalloc(&dx, N * 4));
    HIP_OK(hipMalloc(&ds, N * 4));
    HIP_OK(hipMemcpy(dg, got.data(), got.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw, got.data(), got.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dx, x.data(), N * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ds, zero.data(), N * 4, hipMemcpyHostToDevice));
    jitkc_args* a;
    jitkc_args_create(&a);
    jitkc_args_set_ptr(a, "got", dg);
    jitkc_args_set_ptr(a, "want", dw);
    jitkc_args_set_ptr(a, "x", dx);
    jitkc_args_set_ptr(a, "scratch", ds);
    jitkc_args_set_ptr(a, "tol", dt);
    jitkc_args_set_int(a, "n", int(N));
    uint32_t nt = 0;
    launch(L, a, &nt);
    std::vector<int32_t> want(got.size());
    HIP_OK(hipMemcpy(got.data(), dg, got.size() * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(want.data(), dw, want.size() * 4, hipMemcpyDeviceToHost));
    std::vector<int32_t> tol(got.size());
    HIP_OK(hipMemcpy(tol.data(), dt, tol.size() * 4, hipMemcpyDeviceToHost));
    // tol[i] > 0: got and want are f32 bit patterns that may differ by up to tol[i] ulps (same sign).
    auto close = [&](size_t i) {
        if(got[i] == want[i])
            return true;
        if(tol[i] <= 0 || ((got[i] ^ want[i]) < 0))
            return false;
        long d = long(got[i]) - long(want[i]);
        return (d < 0 ? -d : d) <= tol[i];
    };
    int badSlots = 0, used = 0;
    for(size_t s = 0; s < SLOTS; ++s)
    {
        int bad = 0, touched = 0;
        for(size_t t = 0; t < nt; ++t)
        {
            size_t i = s * nt + t;
            touched += got[i] != SENT || want[i] != SENT;
            if(!close(i))
            {
                if(!bad)
                    std::printf("  %s slot %zu thread %zu: got 0x%08x want 0x%08x\n",
                                name.c_str(),
                                s,
                                t,
                                uint32_t(got[i]),
                                uint32_t(want[i]));
                ++bad;
            }
        }
        used += touched != 0;
        if(bad)
        {
            std::printf("  %s slot %zu: %d/%u threads differ\n", name.c_str(), s, bad, nt);
            ++badSlots;
        }
    }
    (void)hipModuleUnload(L.mod);
    (void)hipFree(dg);
    (void)hipFree(dw);
    (void)hipFree(dx);
    (void)hipFree(ds);
    (void)hipFree(dt);
    std::printf("%-22s %s (%d slots x %u threads)\n",
                name.c_str(),
                badSlots ? "FAIL" : (used ? "PASS" : "FAIL (no slot written)"),
                used,
                nt);
    return (badSlots || !used) ? 1 : 0;
}

} // namespace

int main(int argc, char** argv)
{
    std::string root = argc > 1 ? argv[1] : "tests/std";
    std::string target = argc > 2 ? argv[2] : "gfx1151";
    std::vector<std::string> only(argv + std::min(argc, 3), argv + argc);
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    int failures = 0, skipped = 0, passed = 0;
    if(only.empty())
        failures += legacy(ctx, root, target);
    std::vector<std::string> descs;
    for(const auto& e : std::filesystem::directory_iterator(root + "/selftest"))
    {
        std::string p = e.path().string();
        if(p.size() > 10 && p.substr(p.size() - 10) == ".jitkcd.json")
        {
            std::string nm = e.path().stem().stem().string();
            if(only.empty() || std::find(only.begin(), only.end(), nm) != only.end())
                descs.push_back(p);
        }
    }
    std::sort(descs.begin(), descs.end());
    for(const std::string& d : descs)
    {
        int r = module_test(ctx, d, target);
        failures += r == 1;
        skipped += r == 2;
        passed += r == 0;
    }
    std::printf("%s on %s: %d module tests passed, %d failed, %d skipped\n",
                failures ? "FAILED" : "ALL PASS",
                target.c_str(),
                passed,
                failures,
                skipped);
    return failures != 0;
}
