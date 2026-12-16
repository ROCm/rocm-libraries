// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Reading a variable that chooses code to run or load (JITKC_WORKER_PATH, JITKC_HIP_RUNTIME): ignored in
// secure execution, as hipDNN's getSecureEnv does for its plugin and descriptor paths. Separate from env.h
// because <sys/auxv.h> brings <elf.h>'s macros (SHT_SYMTAB, ...) into every includer.
#pragma once

#include "core/env.h"

#if !defined(_WIN32)
#include <cerrno>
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

} // namespace jitkc
