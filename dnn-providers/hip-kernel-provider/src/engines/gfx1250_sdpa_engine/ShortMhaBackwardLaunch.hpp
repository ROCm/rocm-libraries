// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime_api.h>

#include "engines/kernel_ingestor_engine/descriptors/HipGfx1250Sdpa/kernels/ShortMhaBackwardContract.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
{
// Only B1/H4,8,16,32, packed BF16 BSHD data and contiguous BHSD FP32 LSE.
// One launch: z=0 owns dQ, z=1 owns dK/dV; there are no partials or workspace.
hipError_t resolveKernels(hipModule_t module, int heads);
hipError_t launch(hipModule_t module, hipStream_t stream, int heads, float scale, Buffers buffers);
hipError_t resolveKvOwnedKernels(hipModule_t module);
hipError_t launchKvOwned(hipModule_t module,
                         hipStream_t stream,
                         int seq,
                         int heads,
                         float scale,
                         Buffers buffers,
                         float* partials,
                         float* delta);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
