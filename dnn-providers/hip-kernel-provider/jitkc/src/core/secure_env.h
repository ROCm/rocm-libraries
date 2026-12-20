// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Reading a variable that chooses code to run or load (JITKC_WORKER_PATH, JITKC_HIP_RUNTIME): ignored in
// secure execution, as hipDNN's getSecureEnv does for its plugin and descriptor paths. Separate from env.h
// because <sys/auxv.h> brings <elf.h>'s macros (SHT_SYMTAB, ...) into every includer.
#pragma once

#include "core/env.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>

#if !defined(_WIN32)
#if defined(__linux__)
#include <sys/auxv.h>
#else
#include <unistd.h>
#endif
#endif

namespace jitkc
{

// Whether the process runs in secure-execution mode (set-user-ID or set-group-ID, or capabilities gained across
// execve), where the invoker's environment must not choose code to run. Linux reads AT_SECURE and fails closed
// (an unreadable entry counts as secure); other POSIX systems compare real and effective IDs; Windows has no
// such mode.
inline bool isSecureExecution()
{
#if defined(_WIN32)
    return false;
#elif defined(__linux__)
    errno = 0;
    const unsigned long secure = getauxval(AT_SECURE);
    return secure != 0 || errno != 0;
#else
    return getuid() != geteuid() || getgid() != getegid();
#endif
}

// getEnv, or std::nullopt in secure execution. `secure` is for tests.
inline std::optional<std::string> getSecureEnv(const char* name, bool secure = isSecureExecution())
{
    if(secure)
    {
        return std::nullopt;
    }
    return getEnv(name);
}

// A limit the environment may relax (a memory cap, a walk budget): unset or empty, or in secure execution, gives
// `def`; a value that is not a decimal number gives `def` and sets `err`; 0 ("none") or more than `max` gives
// `max`, so an override never removes the limit. `secure` is for tests.
inline uint64_t boundedLimitFromEnv(const char* name,
                                    uint64_t def,
                                    uint64_t max,
                                    std::string& err,
                                    bool secure = isSecureExecution())
{
    const auto v = getSecureEnv(name, secure);
    if(!v || v->empty())
    {
        return def;
    }
    if(v->find_first_not_of("0123456789") != std::string::npos)
    {
        err = std::string(name) + ": '" + *v + "' is not a number";
        return def;
    }
    errno = 0;
    const unsigned long long n = std::strtoull(v->c_str(), nullptr, 10);
    if(errno == ERANGE || n == 0 || n > max)
    {
        return max;
    }
    return n;
}

} // namespace jitkc
