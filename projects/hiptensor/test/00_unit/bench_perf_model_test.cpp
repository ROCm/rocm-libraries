/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <algorithm>
#include <sstream>

#include <gtest/gtest.h>

#include "01_contraction/contraction_perf_model.hpp"
#include "frequency_monitor.hpp"
#include "hiptensor_bench_utils.hpp"

using hiptensor::test::classifyContraction;
using hiptensor::test::ContractionOperand;
using hiptensor::test::contractionPerf;
using hiptensor::test::summarizeTimings;

namespace
{
    // Packed operand, first mode fastest.
    ContractionOperand
        operand(std::vector<int32_t> modes, std::vector<size_t> lengths, size_t elementBytes = 4)
    {
        return ContractionOperand{std::move(modes), std::move(lengths), {}, elementBytes};
    }

    // Operand of a TCCG-style index string ("abcd"), every extent equal to `extent`.
    ContractionOperand indices(std::string const& s, size_t extent = 8)
    {
        std::vector<int32_t> modes(s.begin(), s.end());
        return operand(modes, std::vector<size_t>(s.size(), extent));
    }

    std::string classOf(std::string const& d, std::string const& a, std::string const& b)
    {
        return classifyContraction(indices(a), indices(b), indices(d));
    }
} // namespace

TEST(BenchTimingStats, EmptyInput)
{
    auto stats = summarizeTimings({});
    EXPECT_EQ(stats.iterations, 0);
    EXPECT_EQ(stats.meanMs, 0.0);
}

TEST(BenchTimingStats, OddCount)
{
    auto stats = summarizeTimings({3.0f, 1.0f, 2.0f});
    EXPECT_EQ(stats.iterations, 3);
    EXPECT_DOUBLE_EQ(stats.minMs, 1.0);
    EXPECT_DOUBLE_EQ(stats.maxMs, 3.0);
    EXPECT_DOUBLE_EQ(stats.medianMs, 2.0);
    EXPECT_DOUBLE_EQ(stats.meanMs, 2.0);
    EXPECT_DOUBLE_EQ(stats.stdevMs, 1.0);
}

TEST(BenchTimingStats, EvenCountAndSingle)
{
    auto stats = summarizeTimings({4.0f, 1.0f, 2.0f, 3.0f});
    EXPECT_DOUBLE_EQ(stats.medianMs, 2.5);
    EXPECT_DOUBLE_EQ(stats.meanMs, 2.5);

    auto one = summarizeTimings({5.0f});
    EXPECT_EQ(one.iterations, 1);
    EXPECT_DOUBLE_EQ(one.medianMs, 5.0);
    EXPECT_DOUBLE_EQ(one.stdevMs, 0.0);
}

TEST(BenchTimingStats, MinBenchMsIsNotNegative)
{
    hiptensor::test::setMinBenchMs(-5.0);
    EXPECT_EQ(hiptensor::test::minBenchMs(), 0.0);
    hiptensor::test::setMinBenchMs(100.0);
    EXPECT_EQ(hiptensor::test::minBenchMs(), 100.0);
    hiptensor::test::setMinBenchMs(0.0);
}

TEST(ContractionPerfModel, CanonicalRank2Flops)
{
    // A[m0 m1 k0 k1], B[n0 n1 k0 k1], D[m0 m1 n0 n1]
    auto a = operand({0, 1, 4, 5}, {2, 3, 5, 7});
    auto b = operand({2, 3, 4, 5}, {11, 13, 5, 7});
    auto d = operand({0, 1, 2, 3}, {2, 3, 11, 13});

    auto perf = contractionPerf(a, b, &d, d, false, false);
    EXPECT_DOUBLE_EQ(perf.flops, 2.0 * 2 * 3 * 11 * 13 * 5 * 7);
    EXPECT_EQ(perf.contractedLength, 35u);
    EXPECT_EQ(perf.problemClass, "canonical");
    // A + B + D + C (read because beta != 0)
    uint64_t bytes = (2 * 3 * 5 * 7 + 11 * 13 * 5 * 7 + 2 * 2 * 3 * 11 * 13) * 4;
    EXPECT_EQ(perf.bytesMoved, bytes);
    EXPECT_EQ(perf.footprintBytes, bytes);
}

TEST(ContractionPerfModel, NonCanonicalModeOrderFlops)
{
    // The old count assumed A = [m.., k..]; here K is first in A and the mode counts differ.
    auto a = operand({4, 0}, {6, 10}); // A[k m]
    auto b = operand({4, 2, 3}, {6, 3, 5}); // B[k n0 n1]
    auto d = operand({2, 0, 3}, {3, 10, 5}); // D[n0 m n1]

    auto perf = contractionPerf(a, b, nullptr, d, false, true);
    EXPECT_DOUBLE_EQ(perf.flops, 2.0 * 6 * 10 * 3 * 5);
    EXPECT_EQ(perf.contractedLength, 6u);
    EXPECT_EQ(perf.bytesMoved, uint64_t(60 + 90 + 150) * 4);
    EXPECT_EQ(perf.footprintBytes, perf.bytesMoved);
}

TEST(ContractionPerfModel, ComplexIsEightFlopsPerMultiplyAdd)
{
    auto a    = operand({0, 2}, {4, 4}, 8);
    auto b    = operand({1, 2}, {4, 4}, 8);
    auto d    = operand({0, 1}, {4, 4}, 8);
    auto perf = contractionPerf(a, b, &d, d, true, false);
    EXPECT_DOUBLE_EQ(perf.flops, 8.0 * 64);
}

TEST(ContractionPerfModel, CIsReadOnlyWhenBetaIsNotZero)
{
    auto a = operand({0, 2}, {4, 4}, 2);
    auto b = operand({1, 2}, {4, 4}, 2);
    auto c = operand({0, 1}, {4, 4}, 4); // C type wider than D
    auto d = operand({0, 1}, {4, 4}, 2);

    auto withBeta = contractionPerf(a, b, &c, d, false, false);
    auto noBeta   = contractionPerf(a, b, &c, d, false, true);
    EXPECT_EQ(withBeta.bytesMoved, uint64_t(32 + 32 + 32 + 64));
    EXPECT_EQ(noBeta.bytesMoved, uint64_t(32 + 32 + 32));
    EXPECT_EQ(noBeta.footprintBytes, withBeta.bytesMoved);
}

TEST(ContractionPerfModel, Classes)
{
    // GEMM C[m,n] = A[m,k] B[k,n] in TCCG notation (C-A-B, first index fastest).
    EXPECT_EQ(classOf("ab", "ac", "bc"), "canonical");
    EXPECT_EQ(classOf("ab", "ac", "cb"), "gemm-transposed"); // K fastest in B
    EXPECT_EQ(classOf("ab", "ca", "cb"), "gemm-transposed"); // K fastest in A and B
    EXPECT_EQ(classOf("ba", "ac", "bc"), "gemm-transposed"); // output transposed
    EXPECT_EQ(classOf("abcd", "abef", "cdef"), "canonical");

    // TCCG cases marked "LoG impossible"
    EXPECT_EQ(classOf("abc", "bda", "dc"), "stride1-conflict");
    EXPECT_EQ(classOf("abcd", "dbea", "ec"), "stride1-conflict");
    EXPECT_EQ(classOf("abcdef", "dega", "gfbc"), "stride1-conflict");

    // TCCG cases where a loop over GEMMs keeps unit stride
    EXPECT_EQ(classOf("abc", "dca", "bd"), "interleaved");
    EXPECT_EQ(classOf("abcd", "aebf", "dfce"), "interleaved");
    EXPECT_EQ(classOf("abcdef", "degb", "gfac"), "interleaved");

    // Batched mode (in A, B and D)
    EXPECT_EQ(classOf("abz", "acz", "bcz"), "other");
}

TEST(ContractionPerfModel, StridesDecideTheFastestMode)
{
    // A[m k] declared in this order, but with strides that make k the fastest mode.
    ContractionOperand a{{0, 2}, {4, 8}, {8, 1}, 4};
    auto               b = operand({1, 2}, {6, 8});
    auto               d = operand({0, 1}, {4, 6});
    EXPECT_EQ(classifyContraction(a, b, d), "gemm-transposed");
}

TEST(BenchColumns, HeaderAndSkippedRowHaveTheSameWidth)
{
    std::ostringstream header, skipped, row;
    hiptensor::test::printBenchHeader(header);
    hiptensor::test::printBenchColumnsSkipped(skipped);
    hiptensor::test::printBenchColumns(row, hiptensor::test::BenchReport{});

    // 11 columns, plus the clock columns when HIPTENSOR_BENCH_FREQ(_ALL) is set: the engine
    // clocks of the slowest XCD (or of every XCD), then the memory clocks, each averaged and
    // median
    auto&     monitor = getFrequencyMonitor();
    ptrdiff_t columns = 11;
    if(monitor.enabled())
    {
        columns += (monitor.detailedReport() ? 2 * monitor.xcdCount() : 2) + 2;
    }
    auto commas = [](std::string const& s) { return std::count(s.begin(), s.end(), ','); };
    EXPECT_EQ(commas(header.str()), columns);
    EXPECT_EQ(commas(skipped.str()), commas(header.str()));
    EXPECT_EQ(commas(row.str()), commas(header.str()));
}

TEST(BenchPermutationClass, Classes)
{
    using hiptensor::test::permutationClass;
    EXPECT_EQ(permutationClass({0, 1, 2}, {0, 1, 2}), "identity");
    EXPECT_EQ(permutationClass({0, 1, 2}, {0, 2, 1}), "stride1-kept");
    EXPECT_EQ(permutationClass({0, 1, 2}, {2, 1, 0}), "reversed");
    EXPECT_EQ(permutationClass({0, 1, 2}, {1, 2, 0}), "general");
    EXPECT_EQ(permutationClass({0, 1}, {1, 0}), "reversed");
    // Row major: the last mode is the fastest.
    EXPECT_EQ(permutationClass({0, 1, 2}, {1, 0, 2}, true), "stride1-kept");
}

TEST(BenchReductionClass, Classes)
{
    using hiptensor::test::reductionClass;
    EXPECT_EQ(reductionClass({0, 1, 2}, {}), "full");
    EXPECT_EQ(reductionClass({0, 1, 2}, {0, 2}), "fastest-kept");
    EXPECT_EQ(reductionClass({0, 1, 2}, {1, 2}), "fastest-reduced");
    EXPECT_EQ(reductionClass({0, 1, 2}, {0, 1}, true), "fastest-reduced");
}

TEST(BenchFlush, CopyCount)
{
    using hiptensor::test::flushCopyCount;

    // 1000 and 2000 bytes take 1024 and 2048 bytes each with the 256 byte alignment
    std::vector<size_t> const bytes = {1000, 2000};

    // Off: no batch count, no memory size
    EXPECT_EQ(flushCopyCount(bytes, 1, 0, 0), 1u);

    // A batch count is used as is, and wins over a memory size
    EXPECT_EQ(flushCopyCount(bytes, 4, 0, 0), 4u);
    EXPECT_EQ(flushCopyCount(bytes, 4, 1u << 20, 0), 4u);

    // A memory size is divided by the aligned bytes of a call, rounded up
    EXPECT_EQ(flushCopyCount(bytes, 1, 3072 * 3, 0), 3u);
    EXPECT_EQ(flushCopyCount(bytes, 1, 3072 * 3 + 1, 0), 4u);

    // Capped to 1 + the copies that fit in nine tenths of the free memory
    EXPECT_EQ(flushCopyCount(bytes, 100, 0, 3072 * 20), 1u + 3072 * 18 / 3072);
    EXPECT_EQ(flushCopyCount(bytes, 5, 0, 3072 * 20), 5u);

    // No operands, no copies
    EXPECT_EQ(flushCopyCount({}, 4, 0, 0), 1u);
}

TEST(BenchFlush, Options)
{
    using hiptensor::test::flushBatchCount;
    using hiptensor::test::flushMemorySize;
    using hiptensor::test::setFlush;

    setFlush(0, 0);
    EXPECT_EQ(flushBatchCount(), 1u); // at least one copy
    setFlush(3, 1024);
    EXPECT_EQ(flushBatchCount(), 3u);
    EXPECT_EQ(flushMemorySize(), 1024u);
    setFlush(1, 0);
}

TEST(BenchFlush, Align)
{
    using hiptensor::test::flushAlign;
    EXPECT_EQ(flushAlign(0), 0u);
    EXPECT_EQ(flushAlign(1), 256u);
    EXPECT_EQ(flushAlign(256), 256u);
    EXPECT_EQ(flushAlign(257), 512u);
}

TEST(BenchFlush, RotatingBuffersHoldTheOperands)
{
    int devices = 0;
    if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    {
        GTEST_SKIP() << "no GPU";
    }

    // Two operands of sizes that are not multiples of the 256 byte alignment
    std::vector<std::vector<uint8_t>> host
        = {std::vector<uint8_t>(1000), std::vector<uint8_t>(300)};
    std::vector<std::pair<void*, size_t>> operands;
    for(size_t i = 0; i < host.size(); ++i)
    {
        for(size_t j = 0; j < host[i].size(); ++j)
        {
            host[i][j] = static_cast<uint8_t>(i * 7 + j * 13);
        }
        void* device = nullptr;
        ASSERT_EQ(hipMalloc(&device, host[i].size()), hipSuccess);
        ASSERT_EQ(hipMemcpy(device, host[i].data(), host[i].size(), hipMemcpyHostToDevice),
                  hipSuccess);
        operands.push_back({device, host[i].size()});
    }

    {
        // 5 copies exercise the doubling copy loop (1, then 2, then 1 copy)
        hiptensor::test::RotatingBuffers rotating(operands, 5);
        ASSERT_EQ(rotating.copies(), 5u);
        for(size_t call = 0; call < 10; ++call)
        {
            for(size_t i = 0; i < operands.size(); ++i)
            {
                void* copy = rotating.get(i, call);
                EXPECT_EQ(reinterpret_cast<uintptr_t>(copy) % 256, 0u);
                EXPECT_EQ(copy == operands[i].first, call % 5 == 0);

                std::vector<uint8_t> back(host[i].size());
                ASSERT_EQ(hipMemcpy(back.data(), copy, back.size(), hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_EQ(back, host[i]) << "operand " << i << ", call " << call;
            }
        }
    }

    {
        // One copy is the operands themselves
        hiptensor::test::RotatingBuffers rotating(operands, 1);
        EXPECT_EQ(rotating.copies(), 1u);
        EXPECT_EQ(rotating.get(1, 3), operands[1].first);
    }

    for(auto& operand : operands)
    {
        EXPECT_EQ(hipFree(operand.first), hipSuccess);
    }
}
