/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/launch_limits.h -- C twin of kernels/common/launch_limits.py: the HIP
 * launch limits the host-side plans and spec validators check a grid against.
 * Host arithmetic only; no kernel reads them. tests/test_launch_limits.py pins
 * the two together.
 */
#ifndef ROCKE_LAUNCH_LIMITS_H
#define ROCKE_LAUNCH_LIMITS_H

/* The largest gridDim.y / gridDim.z a HIP launch takes (HIP_GRID_YZ_MAX). */
#define ROCKE_HIP_GRID_YZ_MAX 65535

#endif /* ROCKE_LAUNCH_LIMITS_H */
