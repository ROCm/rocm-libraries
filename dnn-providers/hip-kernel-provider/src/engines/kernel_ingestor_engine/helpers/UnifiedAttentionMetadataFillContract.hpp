// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifndef HIP_KERNEL_PROVIDER_UNIFIED_ATTENTION_METADATA_FILL_CONTRACT_HPP
#define HIP_KERNEL_PROVIDER_UNIFIED_ATTENTION_METADATA_FILL_CONTRACT_HPP

// The by-value argument block shared by the host launch code and the metadata fill kernel
// (UnifiedAttentionMetadataFill.cpp).
//
// This header is compiled twice: by the host compiler, and by hipRTC as an in-memory include
// of the kernel source, where no standard header is available. It therefore uses builtin
// types only. The static_asserts below pin the layout both sides must agree on, because a
// by-value kernel argument is copied byte for byte and a drift in either compiler's padding
// would read garbage as pointers.
//
// Do not write an at-sign anywhere in this file or in the kernel source: the build embeds
// both through configure_file, which substitutes text between two at-signs.

namespace hip_kernel_provider::kernel_ingestor_engine::metadata_fill
{

/// Workgroup size. The kernel derives its thread index from this constant instead of from
/// blockDim, and is compiled with a matching launch bound, so the host must launch with it.
constexpr int BLOCK_THREADS = 256;

/// Arrays one launch can fill: the most any unified-attention engine needs (block table,
/// seq_lens, query_start_len) plus one spare.
constexpr int MAX_SECTIONS = 4;

/// Most workgroups one launch uses. The kernel's loop strides over the grid, so a larger
/// array is still covered; capping keeps the stride within int.
constexpr int MAX_GRID_BLOCKS = 65535;

/// Most entries one section may have: INT32_MAX less one full grid's threads. A thread's index
/// advances by a whole grid per pass, so with at most this many entries the last index any
/// thread forms (below the count, plus the stride) still fits int. The host refuses a longer
/// section; the kernel keeps 64-bit indices regardless.
constexpr int MAX_SECTION_ENTRIES = 2147483647 - MAX_GRID_BLOCKS * BLOCK_THREADS;

/// One int32 array the kernel writes: dst[i] = start + i * step for i in [0, count).
struct Section
{
    int* dst;
    int count;
    int start;
    int step;
};

/// Everything one launch needs. gridThreads is the launch's total thread count, the stride
/// of the kernel's loop.
struct Args
{
    // A plain array: hipRTC has no std::array, and this block is copied byte for byte into the
    // kernel's arguments.
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    Section sections[MAX_SECTIONS];
    int numSections;
    int gridThreads;
};

static_assert(sizeof(int) == 4, "the contract is written in 32-bit ints");
static_assert(sizeof(int*) == 8, "the contract assumes 64-bit device pointers");
static_assert(sizeof(Section) == 24, "Section is a pointer and three ints, padded to 8");
static_assert(alignof(Section) == 8, "Section is aligned like its pointer");
static_assert(__builtin_offsetof(Section, dst) == 0, "Section.dst offset");
static_assert(__builtin_offsetof(Section, count) == 8, "Section.count offset");
static_assert(__builtin_offsetof(Section, start) == 12, "Section.start offset");
static_assert(__builtin_offsetof(Section, step) == 16, "Section.step offset");
static_assert(sizeof(Args) == 104, "Args is four sections and two ints, padded to 8");
static_assert(alignof(Args) == 8, "Args is aligned like its pointers");
static_assert(__builtin_offsetof(Args, sections) == 0, "Args.sections offset");
static_assert(__builtin_offsetof(Args, numSections) == 96, "Args.numSections offset");
static_assert(__builtin_offsetof(Args, gridThreads) == 100, "Args.gridThreads offset");
static_assert(BLOCK_THREADS * MAX_GRID_BLOCKS <= 2147483647,
              "gridThreads must fit the int that carries it");
static_assert(MAX_SECTION_ENTRIES + BLOCK_THREADS * MAX_GRID_BLOCKS == 2147483647,
              "a section's count plus one grid stride must stay within int");

} // namespace hip_kernel_provider::kernel_ingestor_engine::metadata_fill

#endif // HIP_KERNEL_PROVIDER_UNIFIED_ATTENTION_METADATA_FILL_CONTRACT_HPP
