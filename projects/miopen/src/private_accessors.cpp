// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "private/miopen_private_accessors.h"

#include <miopen/errors.hpp>
#include <miopen/handle.hpp>

extern "C" miopenStatus_t miopen_private_get_handle_device(miopenHandle_t handle, int* device)
{
    return miopen::try_([&] { miopen::deref(device) = miopen::deref(handle).GetDeviceId(); });
}
