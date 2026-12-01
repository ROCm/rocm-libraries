// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hip/hip_runtime.h>

struct HipdnnEnginePluginHandle
{
    hipStream_t stream;
};
