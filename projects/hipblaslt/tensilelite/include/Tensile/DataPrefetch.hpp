// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Which bytes of A and B the command processor loads into GL2 before a gfx1250 kernel starts: small
// matrices whole, of larger ones the rows that the first work-groups read. HIP takes them as the
// launch attribute hipLaunchAttributeExtDynDataPrefetch, so the kernel does not change. This is
// arithmetic only; ContractionSolution::dataPrefetch decides when it applies.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>

#include <tensilelitehost/export.h>

namespace TensileLite::DataPrefetch
{
    // The numbers are the values of HIPBLASLT_LAUNCH_PREFETCH_AB.
    enum class Mode
    {
        Off = 0,
        // The rows as one contiguous range, in bursts of 512 KB.
        OneD = 1,
        // Each matrix by itself: the same range if it takes up to kMaxWholeBytes, else one burst
        // per row, holding only the K tiles that are read first. For a batch with gaps between its
        // matrices, one burst per matrix.
        TwoD = 2
    };
    // HIP sends the stride between bursts in units of 256 bytes, as hsa/amd_launch_descriptor.h
    // defines it. Current firmware reads bytes, so all bursts of a region land on or right behind
    // the first one. Regions of one burst, up to 512 KB, are not affected; there is no workaround
    // for larger ones here.

    // None if value is not 0, 1 or 2.
    TENSILELITEHOST_EXPORT std::optional<Mode> parseMode(std::string_view value);

    // The mode of this process: the variable as it is at the first call. Warns about a value that
    // parseMode does not know, and is Off then.
    TENSILELITEHOST_EXPORT Mode currentMode();

    // The limits of hipExtDynDataPrefetchRegion.
    constexpr size_t kLine      = 256; // unit of address, width and stride
    constexpr size_t kMaxWidth  = 512 * 1024;
    constexpr size_t kMaxHeight = 65536;
    constexpr size_t kMaxStride = ((size_t(1) << 24) - 1) * kLine;

    // A matrix of up to this many bytes, padding included, is loaded whole, in one burst, whatever
    // the transposes are and whatever part of it the first work-groups read. TwoD does the same
    // with the first rows of a larger one.
    //
    // This is as far as it was measured, not an optimum. Two BF16 GEMMs with 320 to 512 KB in each
    // matrix were 4 to 39 % faster when the command processor loaded all of A and B than when the
    // kernel itself prefetched the first two K tiles of every row at its start and the later ones
    // in its loop (PrefetchGL2). The former stood in for one burst per row, which current firmware
    // cannot place. Measure it again, with longer ranges as well, once the stride is fixed.
    constexpr size_t kMaxWholeBytes = kMaxWidth;

    // Both regions together. The hardware does not allow more than the capacity of GL2, 96 MB
    // (hsa/amd_launch_descriptor.h). Each GL2 has that much and gets a full copy, as was measured
    // for the cooperative prefetch that HIP always asks for.
    constexpr size_t kBudget = size_t(96) << 20;

    // height bursts of width bytes, stride bytes from start to start. height 0: unused.
    struct Region
    {
        void const* address = nullptr;
        size_t      stride  = 0;
        size_t      width   = 0;
        size_t      height  = 0;
    };

    // Used regions come first.
    using Regions = std::array<Region, 2>;

    // Tiles, or work-groups, along M and N.
    struct Grid
    {
        size_t m;
        size_t n;
    };

    // What the first work-groups of a launch read: whole matrices of the first batches - 1 GEMMs
    // of a batched one, and of the next GEMM the first tiles of A (along M) and of B (along N).
    struct FirstTiles
    {
        size_t batches;
        Grid   last;
    };

    // count > 0: how many work-groups. tiles: of one GEMM of the batch.
    //
    // Every launch hands out the tiles of one GEMM of the batch after those of the one before it:
    // linear and persistent launches number them that way, and in a cluster launch the batch is the
    // outermost dimension. Within a GEMM the result is exact for a linear launch with wgm >= -1 and
    // for a persistent one, whose work-group i starts with tile i. It is an upper bound for:
    //   - wgm < -1, which spreads a linear launch along N;
    //   - GSU > 1, which hands out every tile GSU times;
    //   - cluster kernels. They hand out whole clusters, and the library does not record how: M
    //     first (ClusterAIDMapping -1), or in the order of WorkGroupMapping, in cluster units, or
    //     along the shorter side of the matrix (-2). The result covers all three.
    //
    // Work-groups that start further inside the grid are left out: with ClusterAIDMapping -2 those
    // of the second GL2, which start in the middle of the matrix, and all but those of the first
    // XCC where WorkGroupMappingXCC gives each XCC its own part of the tiles (without clusters). A
    // region that reached them would also load everything before them.
    TENSILELITEHOST_EXPORT FirstTiles firstTiles(
        size_t count, Grid tiles, size_t batches, size_t gsu, Grid tileSize, Grid cluster, int wgm);

    // One operand: batches matrices, batchStride bytes from start to start, of rows of rowBytes,
    // stride bytes from start to start.
    struct Operand
    {
        void const* base;
        size_t      rows; // M of A, N of B; K if K is not contiguous
        size_t      rowBytes;
        size_t      stride;
        size_t      firstRows; // to prefetch of a large matrix, the last one of firstBatches
        size_t      firstBytes; // of each row, the K tiles that are read first
        size_t      batches      = 1;
        size_t      batchStride  = 0;
        size_t      firstBatches = 1; // matrices to prefetch: all rows of all but the last one
    };

    // A first, then B. A region holds whole lines and starts and ends inside its matrix; an operand
    // without a whole line gets none. When both need more than kBudget, each gets half and what the
    // other one leaves of its half.
    //
    // Matrices that follow each other without a gap are one matrix with the rows of all of them.
    // Nothing says that a gap is mapped memory, and a region has one stride only, so matrices with
    // gaps get one burst each, in the TwoD form and if a burst can hold one. Else it is the first
    // matrix alone.
    TENSILELITEHOST_EXPORT Regions regions(Mode mode, Operand const& a, Operand const& b);
} // namespace TensileLite::DataPrefetch
