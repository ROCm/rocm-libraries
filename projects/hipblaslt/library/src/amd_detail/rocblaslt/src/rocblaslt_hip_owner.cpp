// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "rocblaslt_hip_owner.hpp"
#include "utility.hpp"

namespace rocblaslt::hip
{
    void LibrarySinks::log(const char* call, hipError_t error, bool kept)
    {
        log_error("~Owner",
                  call,
                  kept ? "failed (kept for a later retry)" : "failed (leaked)",
                  hipGetErrorString(error),
                  "hipError",
                  int(error));
    }

    // Nothing in the library uses the owners yet. Instantiating them here keeps
    // the library's own versions compiling until the handle does.
    template class Owner<DeviceFree>;
    template class Owner<PinnedHostFree>;
    template class Owner<EventDestroy>;
    template class Owner<ModuleUnload>;
    template class BasicPinnedHostBuffer<>;
} // namespace rocblaslt::hip
