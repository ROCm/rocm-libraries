// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// core/sanitizers.h: a sanitizer build sets no memory cap. Built twice (cmake/JitkcTests.cmake): plainly, where
// the cap is the requested one, and with -fsanitize=address where the compiler has it, where the cap is none.
// JITKC_EXPECT_SANITIZED says which build this is. In the sanitized build on Linux it also shows why: once
// AddressSanitizer has mapped its shadow, a 4 GiB RLIMIT_AS (the worker's default cap) makes the next mapping
// fail.

#include "core/sanitizers.h"

#include <cstdint>
#include <cstdio>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifndef JITKC_EXPECT_SANITIZED
#error "build with -DJITKC_EXPECT_SANITIZED=0 or 1"
#endif

namespace
{

int gFailures = 0;
#define CHECK(cond, ...)                                                  \
    do                                                                    \
    {                                                                     \
        if(!(cond))                                                       \
        {                                                                 \
            ++gFailures;                                                  \
            std::printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                     \
            std::printf("\n");                                            \
        }                                                                 \
    } while(0)

constexpr uint64_t FOUR_GIB = uint64_t(4) << 30;

#if defined(__linux__)
// In a child: cap the address space at 4 GiB, then map 64 MiB. True when the mapping failed.
bool mappingFailsUnderCap()
{
    const pid_t pid = ::fork();
    if(pid == 0)
    {
        const rlimit lim{.rlim_cur = FOUR_GIB, .rlim_max = FOUR_GIB};
        if(::setrlimit(RLIMIT_AS, &lim) != 0)
        {
            ::_exit(2);
        }
        void* p = ::mmap(
            nullptr, size_t(64) << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ::_exit(p == MAP_FAILED ? 0 : 1);
    }
    int st = 0;
    if(pid < 0 || ::waitpid(pid, &st, 0) != pid)
    {
        return false;
    }
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}
#endif

} // namespace

int main()
{
    constexpr bool EXPECT_SANITIZED = JITKC_EXPECT_SANITIZED != 0;
    CHECK(jitkc::SANITIZER_BUILD == EXPECT_SANITIZED,
          "SANITIZER_BUILD is %d in a build that expects %d",
          int(jitkc::SANITIZER_BUILD),
          int(EXPECT_SANITIZED));
    // The decision itself, both ways.
    CHECK(jitkc::effectiveMemoryCap(FOUR_GIB, false) == FOUR_GIB, "an unsanitized build caps");
    CHECK(jitkc::effectiveMemoryCap(FOUR_GIB, true) == 0, "a sanitized build sets no cap");
    CHECK(jitkc::effectiveMemoryCap(0, false) == 0, "no cap requested, none applied");
    // This build's default.
    CHECK(jitkc::effectiveMemoryCap(FOUR_GIB) == (EXPECT_SANITIZED ? 0 : FOUR_GIB),
          "this build's cap is %llu",
          static_cast<unsigned long long>(jitkc::effectiveMemoryCap(FOUR_GIB)));
#if defined(__linux__)
    if(EXPECT_SANITIZED)
    {
        // The reason for the exemption: under the sanitizer's shadow, the default cap leaves no address space.
        CHECK(mappingFailsUnderCap(), "a 64 MiB mapping succeeded under a 4 GiB RLIMIT_AS");
    }
#endif
    std::printf(
        "sanitizer_cap (%s): %d failure(s)\n", EXPECT_SANITIZED ? "sanitized" : "plain", gFailures);
    return gFailures == 0 ? 0 : 1;
}
