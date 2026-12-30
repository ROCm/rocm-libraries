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
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>

#include <data_types.hpp>

#include "backends/common/backend.hpp"
#include "hiptensor_bench_utils.hpp"
#include "hiptensor_options.hpp"

namespace hiptensor
{
    namespace test
    {
        TimingStats summarizeTimings(std::vector<float> const& timesMs)
        {
            TimingStats stats;
            if(timesMs.empty())
            {
                return stats;
            }

            std::vector<double> sorted(timesMs.begin(), timesMs.end());
            std::sort(sorted.begin(), sorted.end());

            auto const n     = sorted.size();
            stats.iterations = static_cast<int32_t>(n);
            stats.minMs      = sorted.front();
            stats.maxMs      = sorted.back();
            stats.medianMs
                = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
            stats.meanMs = std::accumulate(sorted.begin(), sorted.end(), 0.0) / n;
            if(n > 1)
            {
                double sumSq = 0.0;
                for(auto t : sorted)
                {
                    sumSq += (t - stats.meanMs) * (t - stats.meanMs);
                }
                stats.stdevMs = std::sqrt(sumSq / (n - 1));
            }
            return stats;
        }

        PlanKernelInfo planKernelInfo(hiptensorPlan_t plan)
        {
            PlanKernelInfo info;
            if(plan == nullptr || plan->mBackend == nullptr || plan->mBackend->primary == nullptr)
            {
                return info;
            }

            auto const& id  = plan->mBackend->primary->kernelId();
            info.backend    = id.backend.empty() ? "n/a" : id.backend;
            info.kernelName = id.specKey.empty() ? "n/a" : id.specKey;
            // Kernel names hold template argument lists; keep the CSV field intact.
            std::replace(info.kernelName.begin(), info.kernelName.end(), ',', ';');
            std::replace(info.kernelName.begin(), info.kernelName.end(), '\n', ' ');
            return info;
        }

        void readPlanCache(hiptensorHandle_t handle)
        {
            auto const& fileName = planCacheFile();
            if(fileName.empty() || handle == nullptr)
            {
                return;
            }
            auto            status = HIPTENSOR_STATUS_SUCCESS;
            std::error_code error;
            if(std::filesystem::exists(fileName, error))
            {
                uint32_t lines = 0;
                status = hiptensorHandleReadPlanCacheFromFile(handle, fileName.c_str(), &lines);
            }
            // After the read, which sets the capacity the file was written with
            if(status == HIPTENSOR_STATUS_SUCCESS)
            {
                status = hiptensorHandleResizePlanCache(handle, kBenchPlanCacheLines);
            }
            if(status != HIPTENSOR_STATUS_SUCCESS)
            {
                std::cerr << "hipTensor test: cannot read the plan cache file " << fileName << ": "
                          << hiptensorGetErrorString(status) << std::endl;
            }
        }

        void writePlanCache(hiptensorHandle_t handle)
        {
            auto const& fileName = planCacheFile();
            if(fileName.empty() || handle == nullptr)
            {
                return;
            }
            // Written to a temporary file then renamed, so an interrupted run leaves no partial
            // file. The temporary file has a random name, so clients writing the same file
            // at once don't write into each other's; the last rename wins, and the selections
            // of the other clients are made again by the next run.
            auto const      temporary = fileName + ".tmp." + std::to_string(std::random_device{}());
            auto            status = hiptensorHandleWritePlanCacheToFile(handle, temporary.c_str());
            std::error_code error;
            if(status == HIPTENSOR_STATUS_SUCCESS && std::filesystem::exists(temporary, error))
            {
                std::filesystem::rename(temporary, fileName, error);
                status = error ? HIPTENSOR_STATUS_IO_ERROR : status;
            }
            if(status != HIPTENSOR_STATUS_SUCCESS)
            {
                std::cerr << "hipTensor test: cannot write the plan cache file " << fileName << ": "
                          << hiptensorGetErrorString(status) << std::endl;
            }
        }

        hiptensorStatus_t createPlanTimed(hiptensorHandle_t                    handle,
                                          hiptensorPlan_t*                     plan,
                                          const hiptensorOperationDescriptor_t desc,
                                          const hiptensorPlanPreference_t      pref,
                                          uint64_t                             workspaceSizeLimit,
                                          double&                              planMs)
        {
            auto start  = std::chrono::steady_clock::now();
            auto status = hiptensorCreatePlan(handle, plan, desc, pref, workspaceSizeLimit);
            auto stop   = std::chrono::steady_clock::now();
            planMs      = std::chrono::duration<double, std::milli>(stop - start).count();
            return status;
        }

        bool isRowMajor(hiptensorMemoryLayout_t memoryLayout)
        {
            return memoryLayout == HIPTENSOR_MEMORY_LAYOUT_ROW_MAJOR
                   || (memoryLayout == HIPTENSOR_MEMORY_LAYOUT_DEFAULT
                       && !HiptensorOptions::instance()->isColMajorStrides());
        }

        std::string permutationClass(std::vector<int> const& inModes,
                                     std::vector<int> const& outModes,
                                     bool                    rowMajor)
        {
            std::vector<int> in(inModes), out(outModes);
            if(rowMajor)
            {
                std::reverse(in.begin(), in.end());
                std::reverse(out.begin(), out.end());
            }
            if(in == out)
            {
                return "identity";
            }
            if(!in.empty() && !out.empty() && in.front() == out.front())
            {
                return "stride1-kept";
            }
            if(std::equal(in.begin(), in.end(), out.rbegin(), out.rend()))
            {
                return "reversed";
            }
            return "general";
        }

        std::string reductionClass(std::vector<int> const& inModes,
                                   std::vector<int> const& outModes,
                                   bool                    rowMajor)
        {
            if(outModes.empty())
            {
                return "full";
            }
            if(inModes.empty())
            {
                return "n/a";
            }
            int fastest = rowMajor ? inModes.back() : inModes.front();
            return std::find(outModes.begin(), outModes.end(), fastest) != outModes.end()
                       ? "fastest-kept"
                       : "fastest-reduced";
        }

        size_t flushCopyCount(std::vector<size_t> const& bytes,
                              uint64_t                   batchCount,
                              uint64_t                   memorySize,
                              size_t                     freeBytes)
        {
            size_t perCall = 0;
            for(auto b : bytes)
            {
                perCall += flushAlign(b);
            }
            if(perCall == 0)
            {
                return 1;
            }

            size_t count = 1;
            if(batchCount > 1)
            {
                count = batchCount;
            }
            else if(memorySize > 0)
            {
                count = 1 + (memorySize - 1) / perCall;
            }

            // Copy 0 is the existing operands; keep a tenth of the free memory in reserve.
            if(count > 1 && freeBytes > 0)
            {
                size_t fit = 1 + (freeBytes / 10 * 9) / perCall;
                if(count > fit)
                {
                    std::cerr << "hipTensor test: cache flushing needs " << count << " copies of "
                              << perCall << " bytes, only " << fit << " fit in device memory"
                              << std::endl;
                    count = fit;
                }
            }
            return count;
        }

        size_t flushCopyCount(std::vector<size_t> const& bytes, size_t reserveBytes)
        {
            if(flushBatchCount() <= 1 && flushMemorySize() == 0)
            {
                return 1;
            }
            size_t freeBytes = 0, totalBytes = 0;
            if(hipMemGetInfo(&freeBytes, &totalBytes) != hipSuccess)
            {
                static_cast<void>(hipGetLastError());
                freeBytes = 0;
            }
            else
            {
                // Keep at least one byte free, so that the copies are capped rather than uncapped
                // (0) when the reserve takes all the free memory.
                freeBytes = freeBytes > reserveBytes ? freeBytes - reserveBytes : 1;
            }
            return flushCopyCount(bytes, flushBatchCount(), flushMemorySize(), freeBytes);
        }

        RotatingBuffers::RotatingBuffers(std::vector<std::pair<void*, size_t>> const& operands,
                                         size_t                                       copies)
            : mOperands(operands)
            , mCopies(std::max<size_t>(1, copies))
        {
            for(auto const& operand : mOperands)
            {
                mOffsets.push_back(mStride);
                mStride += flushAlign(operand.second);
            }
            if(mCopies == 1 || mStride == 0)
            {
                mCopies = 1;
                return;
            }

            // A failed allocation (or a size that overflows) leaves only copy 0: the loop then
            // runs unflushed, which the OperandCopies column reports, rather than ending the run.
            if(mCopies - 1 > std::numeric_limits<size_t>::max() / mStride
               || hipMalloc(reinterpret_cast<void**>(&mData), (mCopies - 1) * mStride)
                      != hipSuccess)
            {
                static_cast<void>(hipGetLastError());
                std::cerr << "hipTensor test: cannot allocate " << mCopies - 1 << " copies of "
                          << mStride << " bytes for cache flushing; timing without it" << std::endl;
                mData   = nullptr;
                mCopies = 1;
                return;
            }

            // Seed copy 1, then double the initialized copies with each transfer.
            for(size_t i = 0; i < mOperands.size(); ++i)
            {
                CHECK_HIP_ERROR(hipMemcpy(mData + mOffsets[i],
                                          mOperands[i].first,
                                          mOperands[i].second,
                                          hipMemcpyDeviceToDevice));
            }
            for(size_t done = 1; done < mCopies - 1; done *= 2)
            {
                size_t copies = std::min(done, mCopies - 1 - done);
                CHECK_HIP_ERROR(hipMemcpy(
                    mData + done * mStride, mData, copies * mStride, hipMemcpyDeviceToDevice));
            }
        }

        RotatingBuffers::~RotatingBuffers()
        {
            if(mData != nullptr)
            {
                static_cast<void>(hipFree(mData));
            }
        }

        void* RotatingBuffers::get(size_t operand, size_t call) const
        {
            size_t copy = call % mCopies;
            if(copy == 0)
            {
                return mOperands[operand].first;
            }
            return mData + (copy - 1) * mStride + mOffsets[operand];
        }

        ClockReport readClocks()
        {
            ClockReport clocks;
            auto&       monitor = getFrequencyMonitor();
            if(monitor.enabled())
            {
                clocks.averageEngine       = monitor.getAllAverageSYSCLK();
                clocks.medianEngine        = monitor.getAllMedianSYSCLK();
                clocks.lowestAverageEngine = monitor.getLowestAverageSYSCLK();
                clocks.lowestMedianEngine  = monitor.getLowestMedianSYSCLK();
                clocks.averageMemory       = monitor.getAverageMEMCLK();
                clocks.medianMemory        = monitor.getMedianMEMCLK();
            }
            return clocks;
        }

        namespace
        {
            // Clock columns, named as in rocblas-bench, hipblas-bench and hipblaslt-bench: the
            // slowest XCD (HIPTENSOR_BENCH_FREQ) or every XCD (HIPTENSOR_BENCH_FREQ_ALL), then
            // the memory clock. None when the monitor is off.
            std::vector<std::string> clockColumnNames()
            {
                std::vector<std::string> names;
                auto&                    monitor = getFrequencyMonitor();
                if(!monitor.enabled())
                {
                    return names;
                }
                if(monitor.detailedReport())
                {
                    int xcds = monitor.xcdCount();
                    for(int i = 0; i < xcds; ++i)
                    {
                        names.push_back("avg-freq_" + std::to_string(i));
                    }
                    for(int i = 0; i < xcds; ++i)
                    {
                        names.push_back("median-freq_" + std::to_string(i));
                    }
                }
                else
                {
                    names.push_back("lowest-avg-freq");
                    names.push_back("lowest-median-freq");
                }
                names.push_back("avg-MCLK");
                names.push_back("median-MCLK");
                return names;
            }

            // The values of clockColumnNames(), one per column
            std::vector<double> clockColumnValues(ClockReport const& clocks)
            {
                std::vector<double> values;
                auto&               monitor = getFrequencyMonitor();
                if(!monitor.enabled())
                {
                    return values;
                }
                if(monitor.detailedReport())
                {
                    size_t xcds = static_cast<size_t>(monitor.xcdCount());
                    for(size_t i = 0; i < xcds; ++i)
                    {
                        values.push_back(i < clocks.averageEngine.size() ? clocks.averageEngine[i]
                                                                         : 0.0);
                    }
                    for(size_t i = 0; i < xcds; ++i)
                    {
                        values.push_back(i < clocks.medianEngine.size() ? clocks.medianEngine[i]
                                                                        : 0.0);
                    }
                }
                else
                {
                    values.push_back(clocks.lowestAverageEngine);
                    values.push_back(clocks.lowestMedianEngine);
                }
                values.push_back(clocks.averageMemory);
                values.push_back(clocks.medianMemory);
                return values;
            }
        }

        std::ostream& printBenchHeader(std::ostream& stream)
        {
            stream << ", Backend"
                   << ", KernelName"
                   << ", PlanMs"
                   << ", MedianMs"
                   << ", MinMs"
                   << ", MaxMs"
                   << ", StdevMs"
                   << ", Iterations"
                   << ", FootprintBytes"
                   << ", ProblemClass"
                   << ", OperandCopies";
            for(auto const& name : clockColumnNames())
            {
                stream << ", " << name;
            }
            return stream;
        }

        std::ostream& printBenchColumns(std::ostream& stream, BenchReport const& report)
        {
            stream << ", " << report.kernel.backend << ", " << report.kernel.kernelName << ", "
                   << report.planMs << ", " << report.timing.medianMs << ", " << report.timing.minMs
                   << ", " << report.timing.maxMs << ", " << report.timing.stdevMs << ", "
                   << report.timing.iterations << ", " << report.footprintBytes << ", "
                   << report.problemClass << ", " << report.operandCopies;
            for(auto value : clockColumnValues(report.timing.clocks))
            {
                stream << ", " << value;
            }
            return stream;
        }

        std::ostream& printBenchColumnsSkipped(std::ostream& stream)
        {
            size_t columns = 11 + clockColumnNames().size();
            for(size_t i = 0; i < columns; ++i)
            {
                stream << ", n/a";
            }
            return stream;
        }

    } // namespace test
} // namespace hiptensor
