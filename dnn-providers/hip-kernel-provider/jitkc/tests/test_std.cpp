// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-ctest: dir=tests/std
// jitkc-std self-tests (wave32 and wave64).
//   jitkc_test_std <tests/std dir> [target] [name...]
//
// 1. tests/std/std_selftest: the RDNA wave32 shuffle / buffer / swizzled-LDS checks with expected values
//    held here. It must compile on RDNA wave32 targets and decline elsewhere (target facts is_rdna and
//    wave_size, what its constraints read); either other outcome fails.
// 2. Every tests/std/selftest/<module>.jitkcd.json (or the names given): a module self-test kernel. Each one
//    computes, per slot s and thread t, the module's result `got[s * NT + t]` and an independently
//    computed reference `want[s * NT + t]` (plain jitkc ops, or a closed form), both as i32 bit patterns;
//    the runner compares bits. Params (by convention): got, want (ptr<i32,global>, 256 slots x 1024 threads,
//    pre-filled with the same sentinel, so untouched slots compare equal), x (4096 i32 inputs,
//    x[i] = splitmix32(i)), n (4096), scratch (ptr<i32,global>, 4096 zeros), tol (ptr<i32,global>, per
//    slot and thread: 0 = bits must match, k > 0 = f32 values within k ulps, same sign). One workgroup per launch
//    (the descriptor's launch.workgroup; a test may size it from target.wave_size). A target the test
//    module self-test must compile on every target: none declines on any target in jitkc's table, so a decline
//    (constraints, jitkc.require) fails, and so does a run with no module test passed. Adding a module test
//    needs no change here.
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <filesystem>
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

// Compiles and loads; returns 0 ok, 1 error, 2 declined (UNSUPPORTED).
int build(jitkcContext_t* ctx, const std::string& desc, const std::string& target, Loaded& l)
{
    jitkcKernel_t* k;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &k, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    const jitkcStatus_t s = jitkcCompile(ctx, k, nullptr, target.c_str(), nullptr, &l.art, &d);
    if(s == JITKC_STATUS_UNSUPPORTED)
    {
        std::printf("    (declined: %s)\n", jitkcDiagMessage(d));
        return 2;
    }
    if(s != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "compile %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    const void* co;
    size_t cosz;
    jitkcArtifactCodeObject(l.art, &co, &cosz);
    HIP_OK(hipModuleLoadData(&l.mod, co));
    HIP_OK(hipModuleGetFunction(&l.fn, l.mod, jitkcArtifactSymbol(l.art)));
    return 0;
}

void launch(Loaded& l, jitkcArgs_t* a, uint32_t* threads)
{
    size_t ks = 0;
    jitkcArtifactPackKernargs(l.art, a, nullptr, 0, &ks, nullptr);
    std::vector<uint8_t> kbuf(ks);
    jitkcArtifactPackKernargs(l.art, a, kbuf.data(), ks, &ks, nullptr);
    std::array<uint32_t, 3> grid{};
    std::array<uint32_t, 3> block{};
    uint32_t lds;
    jitkcArtifactLaunchDims(l.art, a, grid.data(), block.data(), &lds, nullptr);
    if(threads != nullptr)
    {
        *threads = block[0] * block[1] * block[2];
    }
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

// The original RDNA wave32 self-test (expected values computed here).
int legacy(jitkcContext_t* ctx, const std::string& root, const std::string& target)
{
    Loaded l;
    const nlohmann::json facts = jitkc_test::targetFacts(target);
    const bool rdna32 = facts.value("is_rdna", false) && facts.value("wave_size", 0) == 32;
    const int b = build(ctx, root + "/std_selftest.jitkcd.json", target, l);
    if(b == 2 && !rdna32)
    {
        std::printf("std_selftest           n/a (declined as expected: not RDNA wave32)\n");
        return 0;
    }
    if(b == 2)
    {
        std::printf("std_selftest           FAIL (declined on an RDNA wave32 target)\n");
        return 1;
    }
    if(b != 0)
    {
        return 1;
    }
    if(!rdna32)
    {
        std::printf("std_selftest           FAIL (compiled on a target that is not RDNA wave32)\n");
        (void)hipModuleUnload(l.mod);
        jitkcArtifactDestroy(l.art);
        return 1;
    }
    const int slots = 16;
    const int n = 10;
    std::vector<int32_t> x(n + 64, 0);
    std::vector<int32_t> y(static_cast<size_t>(slots) * 32, -7);
    for(int i = 0; i < n + 64; ++i)
    {
        x[i] = 1000 + i;
    }
    void* dx;
    void* dy;
    HIP_OK(hipMalloc(&dx, x.size() * 4));
    HIP_OK(hipMalloc(&dy, y.size() * 4));
    HIP_OK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dy, y.data(), y.size() * 4, hipMemcpyHostToDevice));
    jitkcArgs_t* a;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "y", dy);
    jitkcArgsSetPtr(a, "x", dx);
    jitkcArgsSetInt(a, "n", n);
    launch(l, a, nullptr);
    HIP_OK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    std::vector<int32_t> x2(x.size());
    HIP_OK(hipMemcpy(x2.data(), dx, x.size() * 4, hipMemcpyDeviceToHost));

    const std::array<const char*, slots> names = {"xor16",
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
        for(int lane = 0; lane < 32; ++lane)
        {
            const int cc = (lane * 7) % 32;
            int32_t want = 0;
            switch(s)
            {
            case 0:
                want = lane ^ 16;
                break;
            case 1:
                want = (lane % 16) == 0 ? 0 : lane - 1;
                break;
            case 2:
                want = lane ^ 3;
                break;
            case 3:
                want = lane ^ 5;
                break;
            case 4:
                want = 31 - lane;
                break;
            case 5:
                want = 496;
                break;
            case 6:
                want = lane | 7;
                break;
            case 7:
                want = 0x1f;
                break;
            case 8:
                want = 0x44338877;
                break;
            case 9:
                want = 6 * lane;
                break;
            case 10:
                want = (lane & ~15) + 15 - (lane & 15);
                break;
            case 11:
                want = (lane & ~7) + 2;
                break;
            case 12:
                want = lane < n ? 1000 + lane : 0;
                break;
            case 13:
                want = lane < 3 ? 1000 + lane : 0;
                break;
            case 14:
                want = 100 * lane + cc;
                break;
            case 15:
                want = lane * 32 + (((cc / 8) ^ (lane % 4)) * 8) + cc % 8;
                break;
            default:
                break;
            }
            if(y[s * 32 + lane] != want)
            {
                if(bad == 0)
                {
                    std::printf(
                        "  %s: lane %d got %d want %d\n", names[s], lane, y[s * 32 + lane], want);
                }
                ++bad;
            }
        }
        std::printf("  %-22s %s\n", names[s], (bad != 0) ? "FAIL" : "PASS");
        failures += static_cast<int>(bad != 0);
    }
    const bool untouched = x2 == x;
    std::printf("  %-22s %s\n", "buffer OOB store", untouched ? "PASS" : "FAIL");
    failures += static_cast<int>(!untouched);
    (void)hipModuleUnload(l.mod);
    std::printf("std_selftest           %s\n", (failures != 0) ? "FAIL" : "PASS");
    return static_cast<int>(failures != 0);
}

uint32_t splitmix32(uint32_t i)
{
    uint64_t z = (uint64_t(i) + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return uint32_t(z ^ (z >> 31));
}

// Slots where the rocjitsu emulator (JITKC_TEST_CASES=emu, tools/emu_run.py) is known to differ from the hardware
// the slot checks: not counted there, with the reason printed. They stay hardware-day checks.
const char* emulatorDivergence(const std::string& module, size_t slot)
{
    if(!jitkc_test::emuCases())
    {
        return nullptr;
    }
    if(module == "buffer" && slot == 9)
    {
        return "rocjitsu range-checks a straddling buffer access dword by dword but drops its last "
               "in-range "
               "dword, not gfx1250's whole-vector check (lane 24's straddling vector reads its "
               "first dword)";
    }
    if(module == "convert" && slot == 0)
    {
        return "rocjitsu's v_cvt_pk_bf16_f32 keeps a signalling NaN's payload instead of quieting "
               "it (its gfx950 "
               "model does the same)";
    }
    return nullptr;
}

// One module self-test: 0 pass, 1 fail (a decline included).
int moduleTest(jitkcContext_t* ctx, const std::string& desc, const std::string& target)
{
    const std::string name = std::filesystem::path(desc).stem().stem().string();
    Loaded l;
    const int b = build(ctx, desc, target, l);
    if(b == 2)
    {
        std::printf("%-22s FAIL (declined: module self-tests must compile on every target)\n",
                    name.c_str());
        return 1;
    }
    if(b != 0)
    {
        std::printf("%-22s FAIL (build)\n", name.c_str());
        return 1;
    }
    const size_t slots = 256;
    const size_t maxt = 1024;
    const size_t n = 4096;
    const int32_t sent = -0x5a5a5a5b;
    std::vector<int32_t> x(n);
    std::vector<int32_t> zero(n, 0);
    std::vector<int32_t> got(slots * maxt, sent);
    std::vector<int32_t> tol0(slots * maxt, 0);
    for(size_t i = 0; i < n; ++i)
    {
        x[i] = int32_t(splitmix32(uint32_t(i)));
    }
    void* dg;
    void* dw;
    void* dx;
    void* ds;
    void* dt;
    HIP_OK(hipMalloc(&dt, got.size() * 4));
    HIP_OK(hipMemcpy(dt, tol0.data(), got.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMalloc(&dg, got.size() * 4));
    HIP_OK(hipMalloc(&dw, got.size() * 4));
    HIP_OK(hipMalloc(&dx, n * 4));
    HIP_OK(hipMalloc(&ds, n * 4));
    HIP_OK(hipMemcpy(dg, got.data(), got.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw, got.data(), got.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ds, zero.data(), n * 4, hipMemcpyHostToDevice));
    jitkcArgs_t* a;
    jitkcArgsCreate(&a);
    jitkcArgsSetPtr(a, "got", dg);
    jitkcArgsSetPtr(a, "want", dw);
    jitkcArgsSetPtr(a, "x", dx);
    jitkcArgsSetPtr(a, "scratch", ds);
    jitkcArgsSetPtr(a, "tol", dt);
    jitkcArgsSetInt(a, "n", int(n));
    uint32_t nt = 0;
    launch(l, a, &nt);
    std::vector<int32_t> want(got.size());
    HIP_OK(hipMemcpy(got.data(), dg, got.size() * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(want.data(), dw, want.size() * 4, hipMemcpyDeviceToHost));
    std::vector<int32_t> tol(got.size());
    HIP_OK(hipMemcpy(tol.data(), dt, tol.size() * 4, hipMemcpyDeviceToHost));
    // tol[i] > 0: got and want are f32 bit patterns that may differ by up to tol[i] ulps (same sign).
    const auto close = [&](size_t i) {
        if(got[i] == want[i])
        {
            return true;
        }
        if(tol[i] <= 0 || ((got[i] ^ want[i]) < 0))
        {
            return false;
        }
        const long d = long(got[i]) - long(want[i]);
        return (d < 0 ? -d : d) <= tol[i];
    };
    int badSlots = 0;
    int used = 0;
    for(size_t s = 0; s < slots; ++s)
    {
        int bad = 0;
        int touched = 0;
        for(size_t t = 0; t < nt; ++t)
        {
            const size_t i = s * nt + t;
            touched += static_cast<int>(got[i] != sent || want[i] != sent);
            if(!close(i))
            {
                if(bad == 0)
                {
                    std::printf("  %s slot %zu thread %zu: got 0x%08x want 0x%08x\n",
                                name.c_str(),
                                s,
                                t,
                                uint32_t(got[i]),
                                uint32_t(want[i]));
                }
                ++bad;
            }
        }
        used += static_cast<int>(touched != 0);
        const char* excused = bad != 0 ? emulatorDivergence(name, s) : nullptr;
        if(excused != nullptr)
        {
            std::printf("  %s slot %zu: %d/%u threads differ, not counted on the emulator: %s\n",
                        name.c_str(),
                        s,
                        bad,
                        nt,
                        excused);
        }
        else if(bad != 0)
        {
            std::printf("  %s slot %zu: %d/%u threads differ\n", name.c_str(), s, bad, nt);
            ++badSlots;
        }
    }
    (void)hipModuleUnload(l.mod);
    (void)hipFree(dg);
    (void)hipFree(dw);
    (void)hipFree(dx);
    (void)hipFree(ds);
    (void)hipFree(dt);
    const char* verdict = "PASS";
    if(badSlots != 0)
    {
        verdict = "FAIL";
    }
    else if(used == 0)
    {
        verdict = "FAIL (no slot written)";
    }
    std::printf("%-22s %s (%d slots x %u threads)\n", name.c_str(), verdict, used, nt);
    return ((badSlots != 0) || (used == 0)) ? 1 : 0;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "tests/std";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    std::vector<std::string> only(argv + std::min(argc, 3), argv + argc);
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_std");
    int failures = 0;
    int passed = 0;
    if(only.empty())
    {
        failures += legacy(ctx, root, target);
    }
    std::vector<std::string> descs;
    for(const auto& e : std::filesystem::directory_iterator(root + "/selftest"))
    {
        const std::string p = e.path().string();
        if(p.ends_with(".jitkcd.json"))
        {
            const std::string nm = e.path().stem().stem().string();
            if(only.empty() || std::ranges::find(only, nm) != only.end())
            {
                descs.push_back(p);
            }
        }
    }
    std::ranges::sort(descs);
    // A run that finds no module test (or none of the names given) proves nothing: fail it.
    if(descs.empty())
    {
        std::printf("FAILED on %s: no module self-test found under %s/selftest\n",
                    target.c_str(),
                    root.c_str());
        return 1;
    }
    for(const std::string& d : descs)
    {
        const int r = moduleTest(ctx, d, target);
        failures += static_cast<int>(r != 0);
        passed += static_cast<int>(r == 0);
    }
    const bool ok = failures == 0 && passed > 0;
    std::printf("%s on %s: %d module tests passed, %d failed\n",
                ok ? "ALL PASS" : "FAILED",
                target.c_str(),
                passed,
                failures);
    return static_cast<int>(!ok);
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
        std::fprintf(stderr, "jitkc_test_std: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "jitkc_test_std: unknown exception\n");
    }
    return 1;
}
