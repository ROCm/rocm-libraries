// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/miopen.h>

// Export on MIOpen_private only: on Windows both MIOpen and MIOpen_private define
// MIOpen_EXPORTS, so MIOPEN_EXPORT must be gated on MIOPEN_BUILDING_PRIVATE.
#ifdef MIOPEN_BUILDING_PRIVATE
#define MIOPEN_PRIVATE_ACCESSOR_EXPORT MIOPEN_EXPORT
#else
#define MIOPEN_PRIVATE_ACCESSOR_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

MIOPEN_PRIVATE_ACCESSOR_EXPORT miopenStatus_t
miopen_private_get_handle_device(miopenHandle_t handle, int* device);

#ifdef __cplusplus
}
#endif
