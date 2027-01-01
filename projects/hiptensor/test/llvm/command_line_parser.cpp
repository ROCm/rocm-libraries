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

#include <algorithm>
#include <cstdint>
#include <iostream>

#include <hiptensor/hiptensor.h>
#include <llvm/Support/CommandLine.h>

#include "command_line_parser.hpp"
#include "hiptensor_options.hpp"

// Get input/output file names
llvm::cl::OptionCategory   HiptensorCategory("hipTensor Options",
                                           "Options for hipTensor testing framework");
llvm::cl::opt<std::string> hiptensorInputFilename("y",
                                                  llvm::cl::desc("Specify input YAML filename"),
                                                  llvm::cl::value_desc("filename"),
                                                  llvm::cl::cat(HiptensorCategory));
llvm::cl::opt<std::string> hiptensorOutputFilename("o",
                                                   llvm::cl::desc("Specify output CSV filename"),
                                                   llvm::cl::value_desc("filename"),
                                                   llvm::cl::cat(HiptensorCategory));
llvm::cl::opt<std::string> hiptensorLogFilename("l",
                                                llvm::cl::desc("Specify log filename"),
                                                llvm::cl::value_desc("filename"),
                                                llvm::cl::cat(HiptensorCategory));
llvm::cl::opt<std::string>
    hiptensorValidationOption("v",
                              llvm::cl::desc("Specify whether to perform validation"),
                              llvm::cl::value_desc("ON/OFF"),
                              llvm::cl::cat(HiptensorCategory));
llvm::cl::opt<int32_t>
    hiptensorHotRuns("hot_runs",
                     llvm::cl::desc("Specify number of benchmark runs to include in the timing"),
                     llvm::cl::value_desc("integer number"),
                     llvm::cl::init(1),
                     llvm::cl::cat(HiptensorCategory));

llvm::cl::opt<int32_t> hiptensorColdRuns(
    "cold_runs",
    llvm::cl::desc(
        "Specify number of benchmark runs to exclude from timing, but to warm up frequency"),
    llvm::cl::value_desc("integer number"),
    llvm::cl::init(0),
    llvm::cl::cat(HiptensorCategory));

llvm::cl::opt<double> hiptensorMinBenchMs(
    "min_bench_ms",
    llvm::cl::desc("Specify the minimum total time of the timed runs, in milliseconds: the timing "
                   "loop runs at least hot_runs times and keeps going until it reaches this time"),
    llvm::cl::value_desc("milliseconds"),
    llvm::cl::init(0.0),
    llvm::cl::cat(HiptensorCategory));

llvm::cl::opt<uint64_t> hiptensorFlushBatchCount(
    "flush_batch_count",
    llvm::cl::desc("Specify the number of copies of the operands the timing loop cycles through, "
                   "using another copy on each call, so each copy is evicted from the caches "
                   "before it is used again (cannot be combined with flush_memory_size)"),
    llvm::cl::value_desc("integer number"),
    llvm::cl::init(1),
    llvm::cl::cat(HiptensorCategory));

llvm::cl::opt<uint64_t> hiptensorFlushMemorySize(
    "flush_memory_size",
    llvm::cl::desc("Specify the bytes of operand copies the timing loop cycles through: the "
                   "number of copies is this size over the bytes of one call's operands, rounded "
                   "up (cannot be combined with flush_batch_count)"),
    llvm::cl::value_desc("bytes"),
    llvm::cl::init(0),
    llvm::cl::cat(HiptensorCategory));

llvm::cl::opt<std::string> hiptensorPlanCacheFile(
    "plan_cache_file",
    llvm::cl::desc("Specify a plan cache file: each handle reads the kernels selected by earlier "
                   "runs from it, when it exists, and writes them back with the kernels it "
                   "selects, so kernel selection runs once per problem across runs"),
    llvm::cl::value_desc("filename"),
    llvm::cl::init(""),
    llvm::cl::cat(HiptensorCategory));

llvm::cl::opt<int32_t>
    hiptensorOmitMask("omit",
                      llvm::cl::desc("Output verbosity omission\n 0x1 - Skipped Result\n 0x2 - "
                                     "Failed Result\n 0x4 - Passed Result\n 0x8 - Cout Messages"),
                      llvm::cl::value_desc("Bitmask [3:0]"),
                      llvm::cl::cat(HiptensorCategory));

namespace hiptensor
{
    namespace test
    {
        namespace
        {
            double      sMinBenchMs      = 0.0;
            uint64_t    sFlushBatchCount = 1;
            uint64_t    sFlushMemorySize = 0;
            std::string sPlanCacheFile;
        }

        std::string const& planCacheFile()
        {
            return sPlanCacheFile;
        }

        void setPlanCacheFile(std::string const& fileName)
        {
            sPlanCacheFile = fileName;
        }

        double minBenchMs()
        {
            return sMinBenchMs;
        }

        void setMinBenchMs(double ms)
        {
            sMinBenchMs = std::max(0.0, ms);
        }

        uint64_t flushBatchCount()
        {
            return sFlushBatchCount;
        }

        uint64_t flushMemorySize()
        {
            return sFlushMemorySize;
        }

        void setFlush(uint64_t batchCount, uint64_t memorySize)
        {
            sFlushBatchCount = std::max<uint64_t>(1, batchCount);
            sFlushMemorySize = memorySize;
        }
    } // namespace test

    void parseOptions(int argc, char** argv)
    {
        using Options = hiptensor::HiptensorOptions;
        auto& options = Options::instance();

        // Setup LLVM command line parser
        llvm::cl::SetVersionPrinter([](llvm::raw_ostream& os) {
            os << "hipTensor version: " << std::to_string(hiptensorGetVersion()) << "\n";
        });

        llvm::cl::HideUnrelatedOptions(HiptensorCategory);
        llvm::cl::ParseCommandLineOptions(argc, argv);

        // set I/O files if present
        options->setInputYAMLFilename(hiptensorInputFilename);
        options->setOutputStreamFilename(hiptensorOutputFilename);
        options->setLogStreamFilename(hiptensorLogFilename);

        options->setOmits(hiptensorOmitMask);

        options->setValidation(hiptensorValidationOption);

        options->setHotRuns(hiptensorHotRuns);
        options->setColdRuns(hiptensorColdRuns);
        test::setMinBenchMs(hiptensorMinBenchMs);
        if(hiptensorFlushBatchCount > 1 && hiptensorFlushMemorySize > 0)
        {
            std::cerr << "hipTensor test: --flush_batch_count and --flush_memory_size cannot "
                         "both be set; using --flush_batch_count "
                      << hiptensorFlushBatchCount << std::endl;
            test::setFlush(hiptensorFlushBatchCount, 0);
        }
        else
        {
            test::setFlush(hiptensorFlushBatchCount, hiptensorFlushMemorySize);
        }

        test::setPlanCacheFile(hiptensorPlanCacheFile);

        // Load testing params from YAML file if present
        if(!options->inputFilename().empty())
        {
            options->setDefaultParams(false);
        }

        // Initialize output stream
        if(!options->outputFilename().empty())
        {
            options->setOstream(options->outputFilename());
        }

        // Initialize log stream
        if(!options->logFilename().empty())
        {
            options->setLogOstream(options->logFilename());
        }
    }

    void printHelp(char* programName)
    {
        // Parse just the program name so the usage line names the binary.
        char* args[] = {programName};
        llvm::cl::HideUnrelatedOptions(HiptensorCategory);
        llvm::cl::ParseCommandLineOptions(1, args);
        // --help shows --help-list when it prints categorized help; do the same.
        if(auto helpList = llvm::cl::getRegisteredOptions().find("help-list");
           helpList != llvm::cl::getRegisteredOptions().end())
        {
            helpList->second->setHiddenFlag(llvm::cl::NotHidden);
        }
        llvm::cl::PrintHelpMessage(/*Hidden=*/false, /*Categorized=*/true);
    }
}
