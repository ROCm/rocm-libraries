// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

/// @file ConvDgradTableUploadContract.hpp
/// The launch contract of ConvDgradTableUpload, shared by the kernel and by the dgrad AOT
/// native pack (packs/ConvDgradAotNative.cpp) that launches it.
///
/// The kernel writes one chunk of an implicit-GEMM plan's record tables into the caller's
/// workspace, the chunk's words passed by value as a kernel argument. The table then
/// reaches the device on the launch stream without a host copy: a pageable
/// hipMemcpyAsync waits on the host for all earlier work on the stream, and a graph
/// captured from it re-reads the host image on every replay.
namespace hkp_conv_dgrad_table_upload
{

/// Words in one chunk. The whole argument block (destination, word count, chunk) stays
/// within 4 KiB.
constexpr int32_t CHUNK_WORDS = 1000;
/// The one workgroup a launch runs; each thread writes every BLOCK_THREADS-th word.
constexpr int32_t BLOCK_THREADS = 256;

struct Chunk
{
    // The kernel argument block is a plain struct of the launch ABI.
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    int32_t words[CHUNK_WORDS];
};

static_assert(sizeof(Chunk) == 4000, "conv dgrad table upload launch ABI");

} // namespace hkp_conv_dgrad_table_upload
