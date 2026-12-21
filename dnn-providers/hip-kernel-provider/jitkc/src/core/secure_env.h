// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Reading a variable that chooses code to run or load (JITKC_WORKER_PATH, JITKC_HIP_RUNTIME), changes the
// code object or relaxes a check or limit: ignored in secure execution, as hipDNN's getSecureEnv does for
// its plugin and descriptor paths. Separate from env.h because <sys/auxv.h> brings <elf.h>'s macros
// (SHT_SYMTAB, ...) into every includer.
#pragma once

#include "core/env.h"

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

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

// Every variable read through getSecureEnv. The one list both sides use: the readers take only these names
// (SecureEnvName), and in secure execution none of them reaches the compile worker
// (worker::proc::buildWorkerEnvironment), which is not itself in secure execution and would apply them.
inline constexpr auto SECURE_ENV_NAMES = std::to_array<std::string_view>({
    "JITKC_DEBUG_LINES", // code object: line tables (part of the content key)
    "JITKC_EXPERIMENT_NO_INTRINSIC_TABLE", // relaxes: drops the intrinsic-table check
    "JITKC_HIP_RUNTIME", // code to load: the HIP runtime library
    "JITKC_INPUT_LIMITS", // relaxes: input size limits
    "JITKC_KERNARG_PRELOAD", // code object: kernarg preload (part of the content key)
    "JITKC_KNOB_WALK_BUDGET", // relaxes: the knob-space walk budget
    "JITKC_LLVM_ARGS", // relaxes: code generator options outside jitkc.llvm_option's allow-list
    "JITKC_MEMORY_CAP_MB", // relaxes: the jitkc CLI's memory cap
    "JITKC_WORKER_CORE", // relaxes: the worker's core-dump limit
    "JITKC_WORKER_DEADLINE_MS", // relaxes: the compile deadline
    "JITKC_WORKER_MEMORY_MB", // relaxes: the worker's memory cap
    "JITKC_WORKER_PATH", // code to run: the compile worker
    "JITKC_WORKER_POOL", // relaxes: the worker pool size
});

// A name from SECURE_ENV_NAMES: constructed only at compile time, and a name outside the list does not
// compile, so a new secure-read switch cannot miss the worker-environment filter.
class SecureEnvName
{
public:
    // Implicit, so readers pass a string literal.
    consteval SecureEnvName(const char* name)
        : _name(name)
    {
        bool listed = false;
        for(const std::string_view n : SECURE_ENV_NAMES)
        {
            listed = listed || n == name;
        }
        if(!listed)
        {
            throw "a getSecureEnv name must be listed in SECURE_ENV_NAMES (core/secure_env.h)";
        }
    }

    const char* c_str() const
    {
        return _name;
    }

private:
    const char* _name;
};

// getEnv, or std::nullopt in secure execution. `secure` is for tests.
inline std::optional<std::string> getSecureEnv(SecureEnvName name,
                                               bool secure = isSecureExecution())
{
    if(secure)
    {
        return std::nullopt;
    }
    return getEnv(name.c_str());
}

// A limit the environment may relax (a memory cap, a walk budget): unset or empty, or in secure execution, gives
// `def`; a value that is not a decimal number gives `def` and sets `err`; 0 ("none") or more than `max` gives
// `max`, so an override never removes the limit. `secure` is for tests.
inline uint64_t boundedLimitFromEnv(SecureEnvName name,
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
        err = std::string(name.c_str()) + ": '" + *v + "' is not a number";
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
