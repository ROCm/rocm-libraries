// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime_api.h>

#include "engines/kernel_ingestor_engine/descriptors/HipGfx1250Sdpa/kernels/SingleVisibleBackwardContract.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
{
hipError_t resolveKernels(hipModule_t module, const Geometry& g);
hipError_t launch(hipModule_t module, hipStream_t stream, const Geometry& g, Buffers buffers);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
