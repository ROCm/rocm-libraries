// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The phase a jitkc process is in (descriptor load, enumerate, front end, LLVM optimization, comgr link,
// ...), for the out-of-memory diagnostics of the jitkc CLI and the compile worker: when a process reaches
// its memory cap, the diagnostic names the phase that was growing. A phase is a string literal (no
// allocation, readable from a new-handler); one current phase per process.
#pragma once

#include <atomic>

namespace jitkc
{

inline std::atomic<const char*> gPhase{"start"};

inline void setPhase(const char* literal)
{
    gPhase.store(literal, std::memory_order_relaxed);
}

inline const char* currentPhase()
{
    return gPhase.load(std::memory_order_relaxed);
}

} // namespace jitkc
