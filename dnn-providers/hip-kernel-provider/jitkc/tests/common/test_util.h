// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared GPU test helpers: HIP error checks, f16/bf16 host conversion, device buffers, target gates.
#pragma once

#include <hip/hip_runtime_api.h>

#include "jitkc/jitkc.h"

#include "core/env.h" // jitkc::getEnv (no std::getenv: MSVC deprecates it); src/core, part of jitkc::test_support
#include "core/portable_math.h" // f16 <-> f32 without _Float16 (MSVC has none); src/core, part of jitkc::test_support

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#define HIP_OK(x)                                                        \
    do                                                                   \
    {                                                                    \
        const hipError_t e_ = (x);                                       \
        if(e_ != hipSuccess)                                             \
        {                                                                \
            std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); \
            std::exit(1);                                                \
        }                                                                \
    } while(0)

// A knob setter's status (jitkcKnobsSetInt / SetEnum): a misspelt knob name or a value of the wrong type is an
// error, and a test that ignored it would compile the defaults and report the variant it meant to run.
#define KNOB_OK(x)                                                                   \
    do                                                                               \
    {                                                                                \
        const jitkcStatus_t s_ = (x);                                                \
        if(s_ != JITKC_STATUS_SUCCESS)                                               \
        {                                                                            \
            std::fprintf(stderr, "FAIL: %s: status %d\n", #x, static_cast<int>(s_)); \
            std::exit(1);                                                            \
        }                                                                            \
    } while(0)

namespace jitkc_test
{

// The exit code a gpu test returns when it does not apply to the target: ctest reports it as skipped
// (SKIP_RETURN_CODE, cmake/JitkcTesting.cmake).
constexpr int SKIP_EXIT = 77;

// Case selection on an emulated GPU. tools/emu_run.py (JITKC_TEST_EMULATOR) sets JITKC_TEST_CASES=emu, where a
// device test runs a representative subset instead of its full lists: every config class (atom, dtype, layout,
// variant, direction, fusion, split form: whatever selects different code) and every edge, NaN / Inf and
// large-index case at least once, on fewer configs and small shapes. Real hardware (unset, or "all") runs everything.
inline bool emuCases()
{
    static const bool emu = jitkc::getEnv("JITKC_TEST_CASES") == std::optional<std::string>("emu");
    return emu;
}

// Keeps one config per class under emuCases(): keep(cls) is always true on real hardware; on the emulator only
// the first time `cls` is seen. report() prints how many configs ran (for the log: an emulated run says so).
class EmuSample
{
public:
    bool keep(const std::string& cls)
    {
        ++seen_;
        if(!emuCases() || classes_.insert(cls).second)
        {
            ++kept_;
            return true;
        }
        return false;
    }
    void report(const char* what) const
    {
        if(emuCases())
        {
            std::printf(
                "emulator cases (JITKC_TEST_CASES=emu): %s: %zu of %zu configs, one per class\n",
                what,
                kept_,
                seen_);
        }
    }

private:
    std::set<std::string> classes_;
    size_t seen_ = 0;
    size_t kept_ = 0;
};

// For a test that compiles kernels: checks that `ctx` can JIT-compile (jitkcContextJitAvailable) and,
// when it cannot, fails (exit 1) with the diagnostic, which names every place the worker was searched.
// A test that cannot compile has not passed; it must not report "0 runs" or skip quietly. The only
// opt-out is explicit: JITKC_TEST_ALLOW_NO_JIT=1 turns it into a skip (SKIP_EXIT) with the same message.
inline void requireJit(jitkcContext_t* ctx, const char* test)
{
    jitkcDiag_t* d = nullptr;
    const char* worker = nullptr;
    if(jitkcContextJitAvailable(ctx, &worker, &d) == JITKC_STATUS_SUCCESS)
    {
        jitkcDiagDestroy(d);
        return;
    }
    const bool skip = jitkc::getEnv("JITKC_TEST_ALLOW_NO_JIT") == std::optional<std::string>("1");
    std::fprintf(stderr,
                 "%s: %s: %s\n",
                 test,
                 skip ? "skipped (JITKC_TEST_ALLOW_NO_JIT=1)" : "FAIL, no JIT",
                 (d != nullptr) ? jitkcDiagMessage(d) : "jitkcContextJitAvailable failed");
    jitkcDiagDestroy(d);
    std::exit(skip ? SKIP_EXIT : 1);
}

// The target's facts (jitkcTargetFactsJson: the facts the kernels' constraints read). A target the table does not
// know (a misspelt JITKC_TEST_TARGET, a trailing space) fails the test (exit 1): it is not a target the test
// does not apply to.
inline nlohmann::json targetFacts(const std::string& target)
{
    const char* facts = jitkcTargetFactsJson(target.c_str());
    if(facts == nullptr)
    {
        std::fprintf(
            stderr, "FAIL: unknown target '%s' (not in jitkc's target table)\n", target.c_str());
        std::exit(1);
    }
    nlohmann::json f = nlohmann::json::parse(facts, nullptr, false);
    if(f.is_discarded() || !f.is_object())
    {
        std::fprintf(stderr,
                     "FAIL: target facts of '%s' are not a JSON object: %s\n",
                     target.c_str(),
                     facts);
        std::exit(1);
    }
    return f;
}

// For a test whose kernels are written for RDNA WMMA only: exits with SKIP_EXIT unless `target` has WMMA with
// one of `layouts` (target.wmma_layout: "gfx11", "gfx12"), the same facts the kernels' constraints read. An
// unknown target fails (targetFacts).
inline void requireWmmaLayout(const std::string& target, std::initializer_list<const char*> layouts)
{
    const nlohmann::json f = targetFacts(target);
    if(f.value("has_wmma", false))
    {
        const std::string layout = f.value("wmma_layout", "");
        for(const char* l : layouts)
        {
            if(layout == l)
            {
                return;
            }
        }
    }
    std::string want;
    for(const char* l : layouts)
    {
        want += (want.empty() ? "" : " or ") + std::string(l);
    }
    std::printf(
        "skipped: RDNA WMMA test (wmma_layout %s); target %s\n", want.c_str(), target.c_str());
    std::exit(SKIP_EXIT);
}

inline uint16_t toBits(float f, const std::string& dt)
{
    if(dt == "f16")
    {
        return jitkc::floatToHalfBits(f);
    }
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
inline float fromBits(uint16_t b, const std::string& dt)
{
    if(dt == "f16")
    {
        return jitkc::halfBitsToFloat(b);
    }
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Device memory for tests: hipMalloc / hipFree, except under emuCases(), where freed blocks are kept and reused
// (best fit; never returned). The rocjitsu emulator can leave part of a new allocation without a host page after
// many hipMalloc / hipFree cycles of MB-sized buffers (a host-to-device copy into it then faults; repro and notes:
// the jitkc conv rocjitsu lane); reusing blocks keeps a test's device memory at its peak working set instead.
inline std::multimap<size_t, void*>& emuFreeBlocks()
{
    static std::multimap<size_t, void*> blocks;
    return blocks;
}
inline std::map<void*, size_t>& emuBlockSizes()
{
    static std::map<void*, size_t> sizes;
    return sizes;
}
inline hipError_t devAlloc(void** p, size_t bytes)
{
    if(!emuCases())
    {
        return hipMalloc(p, bytes);
    }
    auto& pool = emuFreeBlocks();
    const auto it = pool.lower_bound(bytes);
    if(it != pool.end())
    {
        *p = it->second;
        pool.erase(it);
        return hipSuccess;
    }
    const hipError_t e = hipMalloc(p, bytes);
    if(e == hipSuccess)
    {
        emuBlockSizes()[*p] = bytes;
    }
    return e;
}
inline hipError_t devFree(void* p)
{
    if(p == nullptr)
    {
        return hipSuccess;
    }
    const auto it = emuBlockSizes().find(p);
    if(!emuCases() || it == emuBlockSizes().end())
    {
        return hipFree(p);
    }
    emuFreeBlocks().emplace(it->second, p);
    return hipSuccess;
}

struct Buf
{
    std::string dt;
    size_t n;
    std::vector<uint8_t> host;
    void* dev = nullptr;
    size_t esz() const
    {
        return dt == "f32" ? 4 : 2;
    }
    Buf(const std::string& d, size_t count)
        : dt(d)
        , n(count)
        , host(count * (d == "f32" ? 4 : 2))
    {
        HIP_OK(devAlloc(&dev, host.size()));
    }
    ~Buf()
    {
        (void)devFree(dev);
    }
    void set(size_t i, float v)
    {
        if(dt == "f32")
        {
            std::memcpy(&host[i * 4], &v, 4);
        }
        else
        {
            uint16_t b = toBits(v, dt);
            std::memcpy(&host[i * 2], &b, 2);
        }
    }
    float get(size_t i) const
    {
        if(dt == "f32")
        {
            float v;
            std::memcpy(&v, &host[i * 4], 4);
            return v;
        }
        uint16_t b;
        std::memcpy(&b, &host[i * 2], 2);
        return fromBits(b, dt);
    }
    void up()
    {
        HIP_OK(hipMemcpy(dev, host.data(), host.size(), hipMemcpyHostToDevice));
    }
    void down()
    {
        HIP_OK(hipMemcpy(host.data(), dev, host.size(), hipMemcpyDeviceToHost));
    }
};

} // namespace jitkc_test
