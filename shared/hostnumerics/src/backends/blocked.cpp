// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "detail/checked_arithmetic.hpp"
#include "detail/gemm_invocation.hpp"
#include "detail/gemm_operand.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics {
namespace {
using detail::GemmSupportInfo;

constexpr size_t outputBlockRows = 64;
constexpr size_t outputBlockColumns = 32;
constexpr size_t reductionBlockElements = 64;

struct SelectedOutputLocation {
    size_t blockRow;
    size_t blockColumn;
    size_t localIndex;
};

struct PlannedOutputBlock {
    size_t rowBase;
    size_t columnBase;
    size_t firstSelectedOutput;
    size_t selectedOutputCount;
};

struct SelectedOutputBlockPlan {
    std::vector<PlannedOutputBlock> blocks;
    std::vector<SelectedOutputLocation> locations;
};

template <typename Accumulator>
class BlockScaleReader {
   public:
    explicit BlockScaleReader(const MatmulBlockScale& scale)
        : m_scales(scale.scales),
          m_blockSize(scale.blockSize),
          m_freeBlockSize(scale.freeBlockSize) {}

    size_t remainingInBlock(size_t reduction) const {
        return m_blockSize - reduction % m_blockSize;
    }

    Accumulator operator()(size_t free, size_t reduction) const {
        return m_scales(free / m_freeBlockSize, reduction / m_blockSize);
    }

   private:
    detail::RuntimeMatrixReader<Accumulator> m_scales;
    size_t m_blockSize;
    size_t m_freeBlockSize;
};

SelectedOutputBlockPlan planSelectedOutputBlocks(const GemmInvocation& invocation) {
    SelectedOutputBlockPlan plan;
    auto& locations = plan.locations;
    locations.reserve(invocation.selection.size());
    invocation.selection.forEachCoordinate(
        invocation.d.shape(), [&](std::span<const size_t> coordinates) {
            const size_t row = coordinates[0];
            const size_t column = coordinates[1];
            locations.push_back({
                .blockRow = row / outputBlockRows,
                .blockColumn = column / outputBlockColumns,
                .localIndex =
                    (row % outputBlockRows) * outputBlockColumns + column % outputBlockColumns,
            });
        });

    // A bound range or set has unique coordinates. Group them by output tile.
    std::sort(locations.begin(), locations.end(),
              [](const SelectedOutputLocation& left, const SelectedOutputLocation& right) {
                  if (left.blockRow != right.blockRow) return left.blockRow < right.blockRow;
                  if (left.blockColumn != right.blockColumn)
                      return left.blockColumn < right.blockColumn;
                  return left.localIndex < right.localIndex;
              });
    for (size_t index = 0; index < locations.size(); ++index) {
        const SelectedOutputLocation& location = locations[index];
        const size_t rowBase = location.blockRow * outputBlockRows;
        const size_t columnBase = location.blockColumn * outputBlockColumns;
        if (plan.blocks.empty() || plan.blocks.back().rowBase != rowBase ||
            plan.blocks.back().columnBase != columnBase) {
            plan.blocks.push_back({
                .rowBase = rowBase,
                .columnBase = columnBase,
                .firstSelectedOutput = index,
                .selectedOutputCount = 0,
            });
        }
        ++plan.blocks.back().selectedOutputCount;
    }
    return plan;
}

template <typename T, typename AccumulateProduct>
void accumulateRow(std::span<T> output, std::span<const T> left, std::span<const T> right,
                   const AccumulateProduct& accumulateProduct) {
    const auto update = [&](std::span<T> sums) {
        for (size_t reduction = 0; reduction < left.size(); ++reduction)
            for (size_t column = 0; column < sums.size(); ++column)
                accumulateProduct(sums[column], left[reduction],
                                  right[reduction * sums.size() + column]);
    };
    if (output.size() == outputBlockColumns) {
        // A fixed, non-aliasing row lets the compiler keep the sums in registers across K.
        std::array<T, outputBlockColumns> sums;
        std::copy_n(output.begin(), outputBlockColumns, sums.begin());
        update(sums);
        std::copy(sums.begin(), sums.end(), output.begin());
    } else {
        update(output);
    }
}

template <typename Accumulator, bool QuantizeAccumulator>
GemmExecutionInfo runBlocked(const GemmInvocation& problem) {
    using namespace detail;
    constexpr bool needsExplicitArithmetic =
        QuantizeAccumulator || (std::is_integral_v<Accumulator> && std::is_signed_v<Accumulator>);

    const size_t m = problem.a.shape()[0];
    const size_t k = problem.a.shape()[1];
    const size_t n = problem.b.shape()[1];
    const size_t outputElementsWritten = problem.selection.size();
    size_t outputElementsCovered = 0;
    std::optional<SelectedOutputBlockPlan> selectedPlan;
    const bool fullOutput = outputElementsWritten == problem.d.elementCount();
    if (!fullOutput) {
        selectedPlan = planSelectedOutputBlocks(problem);
        for (const PlannedOutputBlock& block : selectedPlan->blocks)
            outputElementsCovered += std::min(outputBlockRows, m - block.rowBase) *
                                     std::min(outputBlockColumns, n - block.columnBase);
    }

    const GemmOperandReader<Accumulator> a(problem.a, problem.computeTypeA,
                                           problem.preQuantizationScalesA, problem.conjugateA,
                                           problem.mathMode);
    const GemmOperandReader<Accumulator> b(problem.b, problem.computeTypeB,
                                           problem.preQuantizationScalesB, problem.conjugateB,
                                           problem.mathMode);
    const RuntimeQuantizer<Accumulator> roundAccumulator(
        QuantizeAccumulator ? std::optional{problem.accumulatorType} : std::nullopt);
    const auto multiply = [&](Accumulator left, Accumulator right) {
        if constexpr (QuantizeAccumulator) return roundAccumulator(wrappingMultiply(left, right));
        return wrappingMultiply(left, right);
    };
    const auto add = [&](Accumulator left, Accumulator right) {
        if constexpr (QuantizeAccumulator) return roundAccumulator(wrappingAdd(left, right));
        return wrappingAdd(left, right);
    };
    const auto accumulateProduct = [&](Accumulator& sum, Accumulator left, Accumulator right) {
        if constexpr (needsExplicitArithmetic)
            sum = add(sum, multiply(left, right));
        else
            sum += left * right;
    };
    const RuntimeMatrixWriter<Accumulator> output(problem.d);
    std::optional<BlockScaleReader<Accumulator>> blockScaleA;
    std::optional<BlockScaleReader<Accumulator>> blockScaleB;
    if (problem.blockScaleA) blockScaleA.emplace(*problem.blockScaleA);
    if (problem.blockScaleB) blockScaleB.emplace(*problem.blockScaleB);

    const bool hasBlockScale = blockScaleA.has_value() || blockScaleB.has_value();
    const auto forEachScaleSegment = [&](auto&& visit) {
        for (size_t begin = 0; begin < k;) {
            size_t length = k - begin;
            if (blockScaleA) length = std::min(length, blockScaleA->remainingInBlock(begin));
            if (blockScaleB) length = std::min(length, blockScaleB->remainingInBlock(begin));
            visit(begin, begin + length);
            begin += length;
        }
    };

    const auto executeSelectedOutput = [&](const SelectedOutputLocation& selected) {
        const size_t row =
            selected.blockRow * outputBlockRows + selected.localIndex / outputBlockColumns;
        const size_t column =
            selected.blockColumn * outputBlockColumns + selected.localIndex % outputBlockColumns;
        Accumulator accumulator = Accumulator(0);
        std::array<Accumulator, reductionBlockElements> aValues;
        std::array<Accumulator, reductionBlockElements> bValues;

        const auto accumulateRange = [&](Accumulator& destination, size_t reductionBegin,
                                         size_t reductionEnd) {
            for (size_t reductionBase = reductionBegin; reductionBase < reductionEnd;) {
                const size_t reductions =
                    std::min(reductionBlockElements, reductionEnd - reductionBase);
                const std::span<Accumulator> aBlock(aValues.data(), reductions);
                const std::span<Accumulator> bBlock(bValues.data(), reductions);
                a.loadBlock(row, reductionBase, 1, reductions, aBlock, multiply);
                b.loadBlock(reductionBase, column, reductions, 1, bBlock, multiply);

                for (size_t reduction = 0; reduction < reductions; ++reduction) {
                    const Accumulator product = multiply(aBlock[reduction], bBlock[reduction]);
                    destination = add(destination, product);
                }
                reductionBase += reductions;
            }
        };

        if (!hasBlockScale) {
            accumulateRange(accumulator, 0, k);
        } else {
            forEachScaleSegment([&](size_t begin, size_t end) {
                Accumulator partial = Accumulator(0);
                accumulateRange(partial, begin, end);

                Accumulator scale = Accumulator(1);
                if (blockScaleA) scale = multiply(scale, (*blockScaleA)(row, begin));
                if (blockScaleB) scale = multiply(scale, (*blockScaleB)(column, begin));
                accumulator = add(accumulator, multiply(partial, scale));
            });
        }

        output.store(row, column, accumulator);
    };

    const auto executeBlock = [&](size_t rowBase, size_t columnBase, bool storeAllOutputs,
                                  std::span<const SelectedOutputLocation> selectedOutputs) {
        const size_t rows = std::min(outputBlockRows, m - rowBase);
        const size_t columns = std::min(outputBlockColumns, n - columnBase);
        const size_t accumulatorElements = rows * columns;
        const size_t maximumReductions = std::min(reductionBlockElements, k);
        // Full rows fit the fixed-width accumulator. For a narrower tail,
        // keep the longer of the two output dimensions contiguous.
        const bool columnMajor = columns < outputBlockColumns && rows > columns;
        const auto tileIndex = [&](size_t row, size_t column) {
            return columnMajor ? column * rows + row : row * columns + column;
        };
        const size_t aBlockElements = columnMajor ? rows : rows * maximumReductions;
        const size_t bBlockElements = maximumReductions * columns;
        const size_t partialElements = hasBlockScale ? accumulatorElements : 0;
        // Reuse one buffer per worker so a matrix with many output tiles does not allocate for
        // every tile. OpenMP nested execution is disabled by forEachParallelIndex.
        thread_local std::vector<Accumulator> scratch;
        scratch.resize(accumulatorElements + aBlockElements + bBlockElements + partialElements);
        std::span<Accumulator> accumulator(scratch.data(), accumulatorElements);
        std::span<Accumulator> aBlock(scratch.data() + accumulatorElements, aBlockElements);
        std::span<Accumulator> bBlock(aBlock.data() + aBlockElements, bBlockElements);
        std::span<Accumulator> partial(bBlock.data() + bBlockElements, partialElements);
        std::fill(accumulator.begin(), accumulator.end(), Accumulator(0));

        const auto accumulateTile = [&](std::span<Accumulator> destination, size_t reductionBase,
                                        size_t reductions) {
            b.loadBlock(reductionBase, columnBase, reductions, columns, bBlock, multiply);
            if (columnMajor) {
                for (size_t reduction = 0; reduction < reductions; ++reduction) {
                    a.loadBlock(rowBase, reductionBase + reduction, rows, 1, aBlock, multiply);
                    for (size_t column = 0; column < columns; ++column) {
                        const Accumulator bValue = bBlock[reduction * columns + column];
                        for (size_t row = 0; row < rows; ++row)
                            accumulateProduct(destination[column * rows + row], aBlock[row],
                                              bValue);
                    }
                }
                return;
            }
            a.loadBlock(rowBase, reductionBase, rows, reductions, aBlock, multiply);
            for (size_t row = 0; row < rows; ++row)
                accumulateRow<Accumulator>(destination.subspan(row * columns, columns),
                                           aBlock.subspan(row * reductions, reductions), bBlock,
                                           accumulateProduct);
        };

        const auto accumulateRange = [&](std::span<Accumulator> destination, size_t begin,
                                         size_t end) {
            while (begin < end) {
                const size_t count = std::min(reductionBlockElements, end - begin);
                accumulateTile(destination, begin, count);
                begin += count;
            }
        };
        if (!hasBlockScale) {
            accumulateRange(accumulator, 0, k);
        } else {
            forEachScaleSegment([&](size_t begin, size_t end) {
                std::fill(partial.begin(), partial.end(), Accumulator(0));
                accumulateRange(partial, begin, end);
                std::array<Accumulator, outputBlockColumns> bScales;
                for (size_t column = 0; column < columns; ++column)
                    bScales[column] =
                        blockScaleB ? (*blockScaleB)(columnBase + column, begin) : Accumulator(1);
                for (size_t row = 0; row < rows; ++row) {
                    const Accumulator aScale =
                        blockScaleA ? (*blockScaleA)(rowBase + row, begin) : Accumulator(1);
                    for (size_t column = 0; column < columns; ++column) {
                        const size_t index = tileIndex(row, column);
                        accumulateProduct(accumulator[index], partial[index],
                                          multiply(aScale, bScales[column]));
                    }
                }
            });
        }

        if (storeAllOutputs) {
            for (size_t row = 0; row < rows; ++row) {
                for (size_t column = 0; column < columns; ++column) {
                    output.store(rowBase + row, columnBase + column,
                                 accumulator[tileIndex(row, column)]);
                }
            }
        } else {
            for (const SelectedOutputLocation& selected : selectedOutputs) {
                const size_t row = selected.localIndex / outputBlockColumns;
                const size_t column = selected.localIndex % outputBlockColumns;
                const Accumulator value = accumulator[tileIndex(row, column)];
                output.store(rowBase + row, columnBase + column, value);
            }
        }
    };

    // Validation proved distinct element offsets. Packed elements can still share a byte.
    const bool parallelOutput = !scalarTypeInfo(problem.d.type()).isPacked();
    if (fullOutput) {
        const size_t rowBlockCount = detail::ceilDivide(m, outputBlockRows);
        const size_t columnBlockCount = detail::ceilDivide(n, outputBlockColumns);
        const size_t blockCount = rowBlockCount * columnBlockCount;
        outputElementsCovered = m * n;
        detail::forEachParallelIndex(
            blockCount, detail::saturatedProduct(outputElementsCovered, k), parallelOutput,
            1'000'000, [&](size_t block) {
                const size_t rowBase = (block / columnBlockCount) * outputBlockRows;
                const size_t columnBase = (block % columnBlockCount) * outputBlockColumns;
                executeBlock(rowBase, columnBase, true, {});
            });
    } else {
        const std::span<const SelectedOutputLocation> selectedOutputs(selectedPlan->locations);
        const size_t selectedWork = detail::saturatedProduct(selectedOutputs.size(), k);
        const size_t blockedWork = detail::saturatedProduct(outputElementsCovered, k);
        constexpr size_t minimumSelectedWorkPerThread = 16'384;
        const size_t selectedThreads = static_cast<size_t>(
            detail::operationThreadCount(selectedWork, minimumSelectedWorkPerThread));
        const size_t blockedThreads =
            std::min(selectedPlan->blocks.size(),
                     static_cast<size_t>(detail::operationThreadCount(blockedWork, 1'000'000)));
        constexpr long double blockedThroughputAdvantage = 20.0L;
        const long double selectedCost =
            static_cast<long double>(selectedWork) / static_cast<long double>(selectedThreads);
        const long double blockedCost =
            static_cast<long double>(blockedWork) /
            static_cast<long double>(std::max<size_t>(1, blockedThreads)) /
            blockedThroughputAdvantage;

        if (selectedCost < blockedCost) {
            outputElementsCovered = selectedOutputs.size();
            detail::forEachParallelIndex(
                selectedOutputs.size(), selectedWork, parallelOutput, minimumSelectedWorkPerThread,
                [&](size_t index) { executeSelectedOutput(selectedOutputs[index]); });
        } else {
            detail::forEachParallelIndex(
                selectedPlan->blocks.size(), blockedWork, parallelOutput, 1'000'000,
                [&](size_t index) {
                    const PlannedOutputBlock& block = selectedPlan->blocks[index];
                    executeBlock(block.rowBase, block.columnBase, false,
                                 selectedOutputs.subspan(block.firstSelectedOutput,
                                                         block.selectedOutputCount));
                });
        }
    }

    return {
        .backendUsed = GemmBackend::Blocked,
        .fallbackReason = std::nullopt,
        .outputElementsWritten = outputElementsWritten,
        .outputElementsCovered = outputElementsCovered,
    };
}
}  // namespace

GemmExecutionInfo detail::executeGemm(const GemmInvocation& problem, GemmBackend backend) {
    const GemmSupportInfo support = queryGemmSupport(problem, backend);
    if (!support) throw std::runtime_error(support.reason);
    return executeValidatedBlockedGemm(problem);
}

GemmExecutionInfo detail::executeValidatedBlockedGemm(const GemmInvocation& problem) {
    switch (problem.accumulatorType) {
        case ScalarType::Float16:
        case ScalarType::BFloat16:
            if (problem.accumulationRounding == AccumulationRounding::FullPrecision)
                return runBlocked<float, false>(problem);
            return runBlocked<float, true>(problem);
        case ScalarType::Float32:
            return runBlocked<float, false>(problem);
        case ScalarType::Float64:
            return runBlocked<double, false>(problem);
        case ScalarType::Int32:
            return runBlocked<int32_t, false>(problem);
        case ScalarType::ComplexFloat32:
            return runBlocked<std::complex<float>, false>(problem);
        case ScalarType::ComplexFloat64:
            return runBlocked<std::complex<double>, false>(problem);
        default:
            throw std::runtime_error("Blocked backend accumulator type is unsupported.");
    }
}

}  // namespace roc::hostnumerics
