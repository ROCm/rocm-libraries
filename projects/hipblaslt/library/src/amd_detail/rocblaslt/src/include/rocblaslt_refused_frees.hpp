// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Keeps a buffer whose free HIP refused because a stream capture was in progress,
// when no handle can own it, so that the next hipblasLtCreate or hipblasLtDestroy
// retries it: with hipHostFree if `host` is set, otherwise with hipFree. Never
// allocates, locks or throws. Returns false when the buffer can't be recorded (up
// to 32 are kept at a time); the caller then logs that, and the buffer leaks.
bool hipblaslt_keep_refused_free(void* buffer, bool host) noexcept;
