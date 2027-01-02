// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <string>

namespace hip_kernel_provider::compilation
{

struct CodeObjectValidationResult
{
    bool valid = false;
    std::string reason;
};

/// Returns true when [data, data + size) starts with ELF64 or Clang offload-bundle magic.
bool hasCodeObjectMagic(const void* data, size_t size) noexcept;

/// Verifies that [data, data + size) is a structurally bounded ELF64 image or
/// __CLANG_OFFLOAD_BUNDLE__ whose headers, tables, and referenced payload extents all
/// lie within [0, size) without integer overflow. Safe to call on untrusted bytes.
CodeObjectValidationResult validateCodeObjectBounds(const void* data, size_t size);

} // namespace hip_kernel_provider::compilation
