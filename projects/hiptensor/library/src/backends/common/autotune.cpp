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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

#include <algorithm>
#include <array>
#include <cstring>

#include "autotune.hpp"
#include "data_types.hpp"

namespace hiptensor
{
    namespace backend
    {
        namespace
        {
            struct DeviceBuffer
            {
                void* ptr = nullptr;
                ~DeviceBuffer()
                {
                    if(ptr != nullptr)
                    {
                        static_cast<void>(hipFree(ptr));
                    }
                }
            };

            struct TimingStream
            {
                hipStream_t             stream = nullptr;
                std::vector<hipEvent_t> events;
                TimingStream()
                {
                    if(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess)
                    {
                        stream = nullptr;
                    }
                }
                ~TimingStream()
                {
                    for(auto e : events)
                    {
                        if(e != nullptr)
                        {
                            static_cast<void>(hipEventDestroy(e));
                        }
                    }
                    if(stream != nullptr)
                    {
                        static_cast<void>(hipStreamSynchronize(stream));
                        static_cast<void>(hipStreamDestroy(stream));
                    }
                }
            };

            // The value 1 in a scalar type (real or complex).
            struct One
            {
                alignas(16) unsigned char bytes[16] = {};
            };

            One oneOf(hiptensorDataType_t type)
            {
                One o;
                switch(type)
                {
                case HIPTENSOR_R_16F:
                {
                    _Float16 const v = 1;
                    std::memcpy(o.bytes, &v, sizeof(v));
                    break;
                }
                case HIPTENSOR_R_16BF:
                {
                    uint16_t const v = 0x3F80;
                    std::memcpy(o.bytes, &v, sizeof(v));
                    break;
                }
                case HIPTENSOR_R_64F:
                case HIPTENSOR_C_64F:
                {
                    double const v = 1;
                    std::memcpy(o.bytes, &v, sizeof(v));
                    break;
                }
                default:
                {
                    float const v = 1;
                    std::memcpy(o.bytes, &v, sizeof(v));
                    break;
                }
                }
                return o;
            }

            hiptensorStatus_t timeAll(Problem const&                       problem,
                                      std::vector<IPrepared const*> const& candidates,
                                      PlanContext const&                   context,
                                      int                                  reps,
                                      TimingResult&                        result)
            {
                // The problem's tensors and the largest workspace.
                std::array<uint64_t, 5> bytes{};
                uint64_t                need = 0, workspace = 0;
                for(int s = 0; s < 5; s++)
                {
                    auto const& t = problem.t[s];
                    if(t.present)
                    {
                        bytes[s]
                            = std::max<uint64_t>(256,
                                                 uint64_t(std::max<int64_t>(t.spanElements(), 0))
                                                     * hiptensorDataTypeSize(t.type));
                        need += bytes[s];
                    }
                }
                for(auto const* c : candidates)
                {
                    workspace = std::max(workspace, c->workspaceSize());
                }
                need += workspace;
                size_t freeBytes = 0, totalBytes = 0;
                if(hipMemGetInfo(&freeBytes, &totalBytes) != hipSuccess || need > freeBytes / 2)
                {
                    result.note = "the problem's tensors and workspace do not fit in half of the "
                                  "free device memory";
                    return HIPTENSOR_STATUS_SUCCESS;
                }
                std::array<DeviceBuffer, 5> tensors;
                DeviceBuffer                ws;
                for(int s = 0; s < 5; s++)
                {
                    if(bytes[s] == 0)
                    {
                        continue;
                    }
                    if(hipMalloc(&tensors[s].ptr, bytes[s]) != hipSuccess)
                    {
                        tensors[s].ptr = nullptr;
                        result.note    = "cannot allocate the timing buffers";
                        return HIPTENSOR_STATUS_SUCCESS;
                    }
                    if(hipMemset(tensors[s].ptr, 0x3C, bytes[s]) != hipSuccess)
                    {
                        result.note = "cannot initialize the timing buffers";
                        return HIPTENSOR_STATUS_SUCCESS;
                    }
                }
                if(workspace > 0 && hipMalloc(&ws.ptr, workspace) != hipSuccess)
                {
                    ws.ptr      = nullptr;
                    result.note = "cannot allocate the timing workspace";
                    return HIPTENSOR_STATUS_SUCCESS;
                }
                TimingStream timing;
                if(timing.stream == nullptr)
                {
                    return HIPTENSOR_STATUS_HIP_ERROR;
                }
                Buffers buffers;
                buffers.A         = tensors[0].ptr;
                buffers.B         = tensors[1].ptr;
                buffers.C         = tensors[2].ptr;
                buffers.D         = tensors[3].ptr;
                buffers.out       = tensors[problem.outputSlot()].ptr;
                One const     one = oneOf(problem.scalarType);
                Scalars const scalars{one.bytes, one.bytes, one.bytes};
                LaunchConfig  cfg;
                cfg.stream = timing.stream;

                // One untimed run each; a candidate that does not launch is not timed.
                std::vector<int> live;
                for(int i = 0; i < int(candidates.size()); i++)
                {
                    auto const status
                        = candidates[i]->run(context, scalars, buffers, ws.ptr, workspace, cfg);
                    if(status == HIPTENSOR_STATUS_SUCCESS)
                    {
                        live.push_back(i);
                    }
                    else
                    {
                        result.note += (result.note.empty() ? "" : ", ")
                                       + candidates[i]->kernelId().specKey + " did not launch ("
                                       + hiptensorGetErrorString(status) + ")";
                    }
                }
                if(hipStreamSynchronize(timing.stream) != hipSuccess)
                {
                    return HIPTENSOR_STATUS_HIP_ERROR;
                }
                if(live.empty())
                {
                    return HIPTENSOR_STATUS_SUCCESS;
                }

                // Interleaved timed repetitions.
                timing.events.resize(2 * size_t(reps) * live.size(), nullptr);
                for(auto& e : timing.events)
                {
                    if(hipEventCreate(&e) != hipSuccess)
                    {
                        e = nullptr;
                        return HIPTENSOR_STATUS_HIP_ERROR;
                    }
                }
                size_t e = 0;
                for(int r = 0; r < reps; r++)
                {
                    for(auto i : live)
                    {
                        if(hipEventRecord(timing.events[e], timing.stream) != hipSuccess
                           || candidates[i]->run(context, scalars, buffers, ws.ptr, workspace, cfg)
                                  != HIPTENSOR_STATUS_SUCCESS
                           || hipEventRecord(timing.events[e + 1], timing.stream) != hipSuccess)
                        {
                            return HIPTENSOR_STATUS_HIP_ERROR;
                        }
                        e += 2;
                    }
                }
                if(hipStreamSynchronize(timing.stream) != hipSuccess)
                {
                    return HIPTENSOR_STATUS_HIP_ERROR;
                }
                std::vector<std::vector<float>> times(live.size());
                e = 0;
                for(int r = 0; r < reps; r++)
                {
                    for(size_t j = 0; j < live.size(); j++)
                    {
                        float ms = 0.0f;
                        if(hipEventElapsedTime(&ms, timing.events[e], timing.events[e + 1])
                           != hipSuccess)
                        {
                            return HIPTENSOR_STATUS_HIP_ERROR;
                        }
                        times[j].push_back(ms);
                        e += 2;
                    }
                }
                double best = -1.0;
                for(size_t j = 0; j < live.size(); j++)
                {
                    auto& t = times[j];
                    std::sort(t.begin(), t.end());
                    double const median
                        = t.size() % 2 == 1 ? double(t[t.size() / 2])
                                            : 0.5 * (double(t[t.size() / 2 - 1]) + t[t.size() / 2]);
                    result.medianUs[live[j]] = 1000.0 * median;
                    if(best < 0.0 || result.medianUs[live[j]] < best)
                    {
                        best          = result.medianUs[live[j]];
                        result.winner = live[j];
                    }
                }
                return HIPTENSOR_STATUS_SUCCESS;
            }
        } // namespace

        hiptensorStatus_t timeCandidates(Problem const&                       problem,
                                         std::vector<IPrepared const*> const& candidates,
                                         PlanContext const&                   context,
                                         int                                  reps,
                                         TimingResult&                        result)
        {
            result = TimingResult{};
            result.medianUs.assign(candidates.size(), -1.0);
            auto const status = timeAll(problem, candidates, context, std::max(reps, 1), result);
            // failed launches leave a HIP error that must not reach a later launch
            static_cast<void>(hipGetLastError());
            return status;
        }
    } // namespace backend
} // namespace hiptensor
