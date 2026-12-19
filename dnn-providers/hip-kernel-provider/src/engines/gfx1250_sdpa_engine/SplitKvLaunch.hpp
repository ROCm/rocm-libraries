// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime_api.h>

#include "engines/kernel_ingestor_engine/descriptors/HipGfx1250Sdpa/kernels/SplitKvContract.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
{
hipError_t resolveKernels(hipModule_t module, bool bf16, bool paged, const Forward& shape);
hipError_t launchPagedForward(hipModule_t module,
                              bool bf16,
                              const PagedForward& shape,
                              const PagedBuffers& buffers,
                              hipStream_t stream);
hipError_t launchForward(hipModule_t module,
                         bool bf16,
                         const Forward& shape,
                         const Buffers& buffers,
                         hipStream_t stream);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
