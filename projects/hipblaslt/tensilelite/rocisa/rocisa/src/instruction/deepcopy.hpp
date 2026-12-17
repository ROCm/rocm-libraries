// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>

namespace rocisa::detail
{
    // With rv_policy::copy, nanobind copy-constructs the result in Python storage.
    template <typename T>
    const T& deepcopyInstruction(const T& self, const nanobind::dict&)
    {
        return self;
    }
} // namespace rocisa::detail
