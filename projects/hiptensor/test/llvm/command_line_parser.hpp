/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2021-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#pragma once

#include <string>

#include <cstdint>

namespace hiptensor
{
    void parseOptions(int argc, char** argv);

    // Prints the hipTensor test options, as --help does, without exiting.
    void printHelp(char* programName);

    namespace test
    {
        // Minimum time, in milliseconds, of a benchmark's timed loop (--min_bench_ms, default
        // 0): the loop runs at least --hot_runs calls and keeps going until it reaches it.
        double minBenchMs();
        void   setMinBenchMs(double ms);

        // Cache flushing of the timing loop (--flush_batch_count, default 1, and
        // --flush_memory_size in bytes, default 0): see flushCopyCount() in
        // hiptensor_bench_utils.hpp. Only one of the two is set.
        uint64_t flushBatchCount();
        uint64_t flushMemorySize();
        void     setFlush(uint64_t batchCount, uint64_t memorySize);

        // Plan cache file (--plan_cache_file, default none): see readPlanCache() and
        // writePlanCache() in hiptensor_bench_utils.hpp.
        std::string const& planCacheFile();
        void               setPlanCacheFile(std::string const& fileName);
    }
}
