// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Load/unload cycles of libjitkc leave no heap behind (Linux, glibc). A host that unloads and reloads the
// library (a hipDNN plugin linking jitkc's client, under HIPDNN_PLUGIN_UNLOAD_EAGER) must not grow by the
// library's process-wide caches (artifact cache, worker pools, launch module cache, expression cache) on each
// cycle. Each cycle dlopens the library, compiles a kernel through a worker (filling those caches), destroys
// every handle and dlcloses it; the heap in use after the warm-up cycles must stay flat.
//
//   jitkc_test_unload <libjitkc.so> <descriptor> <worker>

#include "jitkc/jitkc.h"

#include <cstdio>

#if defined(__linux__)
#include <dlfcn.h>
#include <malloc.h>

#include <cstdlib>
#include <string>
#include <vector>

namespace
{

template <class F>
F sym(void* lib, const char* name)
{
    void* p = ::dlsym(lib, name);
    if(p == nullptr)
    {
        std::fprintf(stderr, "FAIL: %s not found\n", name);
        std::exit(2);
    }
    return reinterpret_cast<F>(p);
}

// One cycle: load, compile, unload. False when the compile failed.
bool cycle(const char* libPath, const char* descriptor, const char* worker)
{
    void* lib = ::dlopen(libPath, RTLD_NOW | RTLD_LOCAL);
    if(lib == nullptr)
    {
        std::fprintf(stderr, "FAIL: dlopen %s: %s\n", libPath, ::dlerror());
        std::exit(2);
    }
    const auto contextCreate = sym<decltype(&jitkcContextCreate)>(lib, "jitkcContextCreate");
    const auto contextDestroy = sym<decltype(&jitkcContextDestroy)>(lib, "jitkcContextDestroy");
    const auto kernelLoadFile = sym<decltype(&jitkcKernelLoadFile)>(lib, "jitkcKernelLoadFile");
    const auto kernelDestroy = sym<decltype(&jitkcKernelDestroy)>(lib, "jitkcKernelDestroy");
    const auto knobsCreate = sym<decltype(&jitkcKnobsCreate)>(lib, "jitkcKnobsCreate");
    const auto knobsDestroy = sym<decltype(&jitkcKnobsDestroy)>(lib, "jitkcKnobsDestroy");
    const auto compile = sym<decltype(&jitkcCompile)>(lib, "jitkcCompile");
    const auto artifactDestroy = sym<decltype(&jitkcArtifactDestroy)>(lib, "jitkcArtifactDestroy");
    const auto diagDestroy = sym<decltype(&jitkcDiagDestroy)>(lib, "jitkcDiagDestroy");
    const auto diagMessage = sym<decltype(&jitkcDiagMessage)>(lib, "jitkcDiagMessage");

    jitkcContextOptions_t co{};
    co.structSize = sizeof(co);
    co.workerPath = worker;
    jitkcContext_t* ctx = nullptr;
    jitkcKernel_t* k = nullptr;
    jitkcKnobs_t* kn = nullptr;
    jitkcArtifact_t* a = nullptr;
    jitkcDiag_t* d = nullptr;
    bool ok = contextCreate(&co, &ctx) == JITKC_STATUS_SUCCESS
              && kernelLoadFile(ctx, descriptor, &k, &d) == JITKC_STATUS_SUCCESS
              && knobsCreate(k, &kn) == JITKC_STATUS_SUCCESS;
    if(ok)
    {
        const jitkcCompileOptions_t opts{
            .structSize = sizeof(opts), .emit = 0, .fusionJson = nullptr, .flags = 0};
        ok = compile(ctx, k, kn, "gfx1151", &opts, &a, &d) == JITKC_STATUS_SUCCESS;
    }
    if(!ok)
    {
        std::fprintf(stderr, "FAIL: compile: %s\n", d != nullptr ? diagMessage(d) : "");
    }
    diagDestroy(d);
    artifactDestroy(a);
    knobsDestroy(kn);
    kernelDestroy(k);
    contextDestroy(ctx);
    ::dlclose(lib);
    void* still = ::dlopen(libPath, RTLD_NOW | RTLD_NOLOAD);
    if(still != nullptr)
    {
        std::fprintf(
            stderr, "FAIL: %s stays loaded after dlclose; the cycle tests nothing\n", libPath);
        std::exit(2);
    }
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc != 4)
    {
        std::fprintf(stderr, "usage: jitkc_test_unload <libjitkc.so> <descriptor> <worker>\n");
        return 2;
    }
    constexpr int WARMUP = 3;
    constexpr int CYCLES = 12;
    std::vector<size_t> inUse;
    for(int i = 0; i < WARMUP + CYCLES; ++i)
    {
        if(!cycle(argv[1], argv[2], argv[3]))
        {
            return 1;
        }
        inUse.push_back(::mallinfo2().uordblks);
    }
    const long long growth
        = static_cast<long long>(inUse.back()) - static_cast<long long>(inUse[WARMUP - 1]);
    const double perCycle = static_cast<double>(growth) / CYCLES;
    std::printf("heap in use after warm-up %zu bytes, after %d more cycles %zu bytes: %.0f bytes "
                "per cycle\n",
                inUse[WARMUP - 1],
                CYCLES,
                inUse.back(),
                perCycle);
    // A kernel's artifact and the caches around it are over 10 KiB a cycle when they leak; a bare dlopen/dlclose
    // of the library leaves about 250 bytes in glibc itself.
    constexpr double LIMIT = 1024;
    if(perCycle > LIMIT)
    {
        std::printf("FAIL: the heap grows by %.0f bytes per load/unload cycle (limit %.0f)\n",
                    perCycle,
                    LIMIT);
        return 1;
    }
    std::printf("unload: 0 failure(s)\n");
    return 0;
}

#else
// Built on Linux only (cmake/JitkcTests.cmake).
int main()
{
    std::printf("skipped: Linux-only (dlopen/dlclose and glibc's mallinfo2)\n");
    return 0;
}
#endif
