// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime_api.h>

#include "engines/kernel_ingestor_engine/descriptors/HipGfx1250Sdpa/kernels/Fp32PrefixContract.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
{
hipError_t resolveKernels(hipModule_t module, bool onlineSchedule);
uint64_t workspaceBytes(const Shape& shape);
hipError_t launch(hipModule_t module,
                  const Shape& shape,
                  const Buffers& buffers,
                  uint64_t bytes,
                  hipStream_t stream);

// Opt-in, zero-workspace schedule for the exact packed BSHD D128/H8/Hk2/Q384/K768
// top-left causal cohort. Unsupported shapes return UINT64_MAX.
uint64_t onlineWorkspaceBytes(const Shape& shape);
hipError_t launchOnline(hipModule_t module,
                        const Shape& shape,
                        const Buffers& buffers,
                        uint64_t bytes,
                        hipStream_t stream);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
