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
#include <numeric>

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

        std::ostream& printBenchHeader(std::ostream& stream)
        {
            return stream << ", Backend"
                          << ", KernelName"
                          << ", PlanMs"
                          << ", MedianMs"
                          << ", MinMs"
                          << ", MaxMs"
                          << ", StdevMs"
                          << ", Iterations"
                          << ", FootprintBytes"
                          << ", ProblemClass";
        }

        std::ostream& printBenchColumns(std::ostream& stream, BenchReport const& report)
        {
            return stream << ", " << report.kernel.backend << ", " << report.kernel.kernelName
                          << ", " << report.planMs << ", " << report.timing.medianMs << ", "
                          << report.timing.minMs << ", " << report.timing.maxMs << ", "
                          << report.timing.stdevMs << ", " << report.timing.iterations << ", "
                          << report.footprintBytes << ", " << report.problemClass;
        }

        std::ostream& printBenchColumnsSkipped(std::ostream& stream)
        {
            for(int i = 0; i < 10; ++i)
            {
                stream << ", n/a";
            }
            return stream;
        }

    } // namespace test
} // namespace hiptensor
