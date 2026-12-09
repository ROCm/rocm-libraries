// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Keeps a buffer whose free HIP refused because a stream capture was in progress,
// when no handle can own it, so that later hipblasLtCreate calls, and
// hipblasLtDestroy calls with a handle, retry it, best-effort: with hipHostFree if
// `host` is set, otherwise with hipFree. Never allocates, locks or throws. Returns
// false when it finds no free slot among the 32; the caller then logs that, and
// the buffer leaks.
bool hipblaslt_keep_refused_free(void* buffer, bool host) noexcept;
