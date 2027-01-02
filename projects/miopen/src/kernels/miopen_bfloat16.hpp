// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#ifndef MIOPEN_HIP_RUNTIME_COMPILE
#include <hip/hip_bf16.h>
#endif

// The BF16 type for kernels that hiprtc compiles. hiprtc has the native type since HIP 7.14. The
// alias has its own name because hiprtc can be newer than the HIP version that MIOpen was built
// with.
#if !defined(MIOPEN_HIP_RUNTIME_COMPILE) || HIP_PACKAGE_VERSION_FLAT >= 7014000000ULL
using MIOpenBfloat16 = __hip_bfloat16;
#else
using MIOpenBfloat16 = hip_bfloat16;
#endif
