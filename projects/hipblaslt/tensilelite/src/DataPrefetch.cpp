// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Tensile/DataPrefetch.hpp>
#include <Tensile/Utils.hpp>

#include <origami/gemm.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace TensileLite::DataPrefetch
{
    std::optional<Mode> parseMode(std::string_view value)
    {
        if(value.size() != 1 || value[0] < '0' || value[0] > '2')
            return std::nullopt;
        return static_cast<Mode>(value[0] - '0');
    }

    Mode currentMode()
    {
        static Mode const mode = [] {
            char const* value = std::getenv("HIPBLASLT_LAUNCH_PREFETCH_AB");
            if(value == nullptr || *value == '\0')
                return Mode::Off;
            auto const parsed = parseMode(value);
            if(!parsed)
                std::fprintf(stderr,
                             "hipBLASLt warning: HIPBLASLT_LAUNCH_PREFETCH_AB=%s ignored, "
                             "expected 0, 1 or 2\n",
                             value);
            return parsed.value_or(Mode::Off);
        }();
        return mode;
    }

    namespace
    {
        // The corner of grid that holds the first count positions of a WorkGroupMapping walk.
        Grid walk(size_t count, Grid grid, int wgm)
        {
            auto const tiles
                = origami::gemm::count_unique_range({1, grid.m, grid.n, 1}, wgm, 0, count);
            return {tiles.m, tiles.n};
        }

        // The first tiles along M and N that the first count work-groups on one GEMM read.
        Grid firstTilesOfOne(size_t count, Grid tiles, Grid tileSize, Grid cluster, int wgm)
        {
            if(count >= tiles.m * tiles.n)
                return tiles;
            if(cluster.m * cluster.n <= 1)
            {
                if(wgm < -1)
                    return {std::min(tiles.m, RoundUpToMultiple<size_t>(count, -wgm)), tiles.n};
                return walk(count, tiles, std::max(wgm, 1));
            }

            size_t const clusters = CeilDivide(count, cluster.m * cluster.n);
            Grid const   grid{CeilDivide(tiles.m, cluster.m), CeilDivide(tiles.n, cluster.n)};
            if(wgm >= -1 && wgm <= 1)
                wgm = tiles.m * tileSize.m > tiles.n * tileSize.n ? -1 : 1; // -1: N first
            Grid const a = walk(clusters, grid, 1);
            Grid const b = walk(clusters, grid, wgm);
            return {std::min(tiles.m, std::max(a.m, b.m) * cluster.m),
                    std::min(tiles.n, std::max(a.n, b.n) * cluster.n)};
        }

        // Whether op is loaded whole, however little of it the first work-groups read.
        bool isSmall(Operand const& op)
        {
            return op.batches == 1 && op.rows * op.stride <= kMaxWholeBytes;
        }

        // op as one matrix: all of the batch if there is no gap inside it. Else the first matrix,
        // of which all rows are read when a second one is.
        Operand asOneMatrix(Operand op)
        {
            if(op.batches > 1 && op.batchStride == op.rows * op.stride)
            {
                op.firstRows += (op.firstBatches - 1) * op.rows;
                op.rows *= op.batches;
                op.batches = op.firstBatches = 1;
            }
            else if(op.firstBatches > 1)
                op.firstRows = op.rows;
            if(isSmall(op))
                op.firstRows = op.rows;
            return op;
        }

        // One past the last byte of the matrix, from its first one.
        size_t matrixBytes(Operand const& op)
        {
            return (op.rows - 1) * op.stride + op.rowBytes;
        }

        // From the first byte of the matrix to the first whole line in it.
        size_t bytesToLine(Operand const& op)
        {
            auto const base = reinterpret_cast<uintptr_t>(op.base);
            return RoundUpToMultiple<uintptr_t>(base, kLine) - base;
        }

        // Bytes per burst if op gets one burst per matrix of the batch, else 0.
        size_t burstPerMatrix(Mode mode, Operand const& op)
        {
            size_t const end = matrixBytes(op), skip = bytesToLine(op);
            if(mode != Mode::TwoD || op.firstBatches < 2 || end < skip)
                return 0;
            size_t const width = (end - skip) / kLine * kLine;
            bool const   valid = width <= op.batchStride && width <= kMaxWidth
                               && op.batchStride % kLine == 0 && op.batchStride <= kMaxStride;
            return valid ? width : 0;
        }

        // Bytes per burst if op gets one burst per row, of a long one its first kMaxWidth bytes.
        // Else 0: op is loaded whole, its first rows fit into one burst, the bursts would touch
        // each other (then the rows are one contiguous range anyway) or HIP could not express them.
        size_t burstPerRow(Mode mode, Operand const& op)
        {
            size_t const width = std::min(RoundUpToMultiple(op.firstBytes, kLine), kMaxWidth);
            bool const   valid = !isSmall(op) && op.firstRows * op.stride > kMaxWidth
                               && width < op.stride && op.stride % kLine == 0
                               && op.stride <= kMaxStride;
            return mode == Mode::TwoD && valid ? width : 0;
        }

        // The size of the region of op without a limit, or a little more.
        size_t prefetchBytes(Mode mode, Operand const& op)
        {
            if(size_t const width = burstPerMatrix(mode, op))
                return std::min(op.firstBatches, kMaxHeight) * width;
            if(size_t const width = burstPerRow(mode, op))
                return std::min(op.firstRows, kMaxHeight) * width;
            return RoundUpToMultiple(std::min(op.firstRows * op.stride, matrixBytes(op)),
                                     kMaxWidth);
        }

        // The region of op, of at most limit (>= kMaxWidth) bytes.
        Region region(Mode mode, Operand const& op, size_t limit)
        {
            size_t const      skip  = bytesToLine(op);
            size_t const      end   = matrixBytes(op);
            void const* const first = static_cast<char const*>(op.base) + skip;

            if(size_t const width = burstPerMatrix(mode, op))
                return {first,
                        op.batchStride,
                        width,
                        std::min({op.firstBatches, limit / width, kMaxHeight})};

            if(size_t const width = burstPerRow(mode, op))
            {
                size_t height = std::min({op.firstRows, limit / width, kMaxHeight});
                // Rounded up to whole lines, the burst of the last row can pass the end.
                if(height > 0 && skip + (height - 1) * op.stride + width > end)
                    --height;
                if(height > 0)
                    return {first, op.stride, width, height};
            }

            size_t const range = std::min(op.firstRows * op.stride, end);
            if(range < skip + kLine)
                return {};
            size_t const bytes = (range - skip) / kLine * kLine;
            if(bytes <= kMaxWidth)
                return {first, bytes, bytes, 1};

            // The last burst may pass the end of the matrix. Shorten every burst then. In the OneD
            // form drop the last one instead if that takes more than a little: the first burst has
            // to stay long there, as current firmware puts the others on top of it.
            size_t const room = (end - skip) / kLine * kLine;
            size_t height = std::min({CeilDivide(bytes, kMaxWidth), limit / kMaxWidth, kMaxHeight});
            size_t width  = kMaxWidth;
            if(height * width > room)
            {
                width = room / height / kLine * kLine;
                if(mode == Mode::OneD && width < kMaxWidth / 16 * 15)
                {
                    width = kMaxWidth;
                    --height;
                }
            }
            return {first, width, width, height};
        }
    }

    FirstTiles firstTiles(
        size_t count, Grid tiles, size_t batches, size_t gsu, Grid tileSize, Grid cluster, int wgm)
    {
        size_t const perGemm = tiles.m * tiles.n * std::max<size_t>(gsu, 1);
        size_t const first   = std::min(batches, CeilDivide(count, perGemm));
        return {first,
                firstTilesOfOne(count - (first - 1) * perGemm, tiles, tileSize, cluster, wgm)};
    }

    Regions regions(Mode mode, Operand const& batchA, Operand const& batchB)
    {
        Operand const    a     = asOneMatrix(batchA);
        Operand const    b     = asOneMatrix(batchB);
        constexpr size_t half  = kBudget / 2;
        size_t const     needA = prefetchBytes(mode, a);
        size_t const     needB = prefetchBytes(mode, b);

        Region const regionA = region(mode, a, kBudget - std::min(needB, half));
        Region const regionB = region(mode, b, kBudget - std::min(needA, half));
        // The command processor loads the first region to its end before it begins the second one.
        // One that is not used has to be the second.
        bool const aFirst = regionA.height > 0;
        return aFirst ? Regions{regionA, regionB} : Regions{regionB, regionA};
    }
} // namespace TensileLite::DataPrefetch
