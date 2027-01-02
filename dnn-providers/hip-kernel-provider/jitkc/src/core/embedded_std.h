// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The std library compiled into jitkc_client. The build generates the table from
// B/std (cmake/embed_std.cmake): every *.lua file and VERSION, by path relative to std/, sorted.
#pragma once

#include <cstddef>
#include <span>

namespace jitkc::embedded
{

struct File
{
    const char* path; // "wmma.lua", "block/gemm.lua", "VERSION"
    const unsigned char* data;
    size_t size;
};

// Every embedded file, sorted by path.
extern const std::span<const File> STD;

} // namespace jitkc::embedded
