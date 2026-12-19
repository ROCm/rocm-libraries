// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Test hooks exported from libhipblaslt. Not part of any supported interface.
// The library and the tests both include this file, so a signature change
// fails to compile instead of failing to link.

#pragma once

#include <hipblaslt/hipblaslt-export.h>

#include <cstddef>
#include <cstdint>

extern "C" {

// Writes the gcnArchName and CU count the tuning key records for deviceId, and
// returns nonzero, or returns zero for a device it does not know.
typedef int (*rocblaslt_testing_device_identity_fn)(int      deviceId,
                                                    char*    archName,
                                                    size_t   archNameSize,
                                                    int32_t* cuCount);

// Replaces the device properties the tuning key is built from, so devices of
// one model can be told apart, until set back to nullptr.
HIPBLASLT_EXPORT void
    rocblaslt_testing_set_device_identity_for_test(rocblaslt_testing_device_identity_fn identity);
}
