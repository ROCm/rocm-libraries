// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime_api.h>

#include "engines/kernel_ingestor_engine/descriptors/HipGfx1250Sdpa/kernels/Fp32BackwardContract.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward
{
hipError_t resolveKernels(hipModule_t module);
hipError_t
    launch(hipModule_t module, const Problem& problem, const Buffers& buffers, hipStream_t stream);

} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward
