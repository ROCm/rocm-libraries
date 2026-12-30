/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#include "frequency_monitor.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>

#if defined(HIPTENSOR_HAVE_AMD_SMI)

#include <amd_smi/amdsmi.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <thread>

namespace
{
    bool env_set(const char* name)
    {
        return std::getenv(name) != nullptr;
    }

    double mean(const std::vector<double>& data)
    {
        return data.empty() ? 0.0 : std::accumulate(data.begin(), data.end(), 0.0) / data.size();
    }

    double median(std::vector<double> data)
    {
        if(data.empty())
            return 0.0;
        size_t mid = data.size() / 2;
        std::nth_element(data.begin(), data.begin() + mid, data.end());
        if(data.size() % 2)
            return data[mid];
        return (data[mid] + *std::max_element(data.begin(), data.begin() + mid)) / 2.0;
    }

    // HIP keeps the error of a failed call until hipGetLastError() reads it, and CK checks
    // hipGetLastError() after its next kernel launch. The monitor is optional, so a HIP call it
    // makes that fails must not fail the benchmark: its error is cleared.
    bool hip_ok(hipError_t status)
    {
        if(status == hipSuccess)
            return true;
        (void)hipGetLastError();
        return false;
    }

    // amd-smi reports unsupported gpu_metrics fields as all ones
    bool valid_clock(uint16_t mhz)
    {
        return mhz != 0 && mhz != UINT16_MAX;
    }

    // amd-smi is initialized once and shared by the monitors of all threads
    std::mutex& smi_mutex()
    {
        static std::mutex mutex;
        return mutex;
    }

    bool smi_init()
    {
        static bool ok = amdsmi_init(AMDSMI_INIT_AMD_GPUS) == AMDSMI_STATUS_SUCCESS;
        return ok;
    }

    // Match the HIP device to an amd-smi processor by PCI bus/device/function
    amdsmi_processor_handle find_processor(int hip_device)
    {
        // The PCI bus id string ("dddd:bb:dd.f") has the function, which the device properties
        // do not
        char         bus_id[64] = {};
        unsigned int domain = 0, bus = 0, dev = 0, function = 0;
        if(!hip_ok(hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), hip_device))
           || std::sscanf(bus_id, "%x:%x:%x.%x", &domain, &bus, &dev, &function) != 4)
            return nullptr;

        uint64_t hip_bdf = ((uint64_t(domain) & 0xffffffff) << 32) | ((uint64_t(bus) & 0xff) << 8)
                           | ((uint64_t(dev) & 0x1f) << 3) | (uint64_t(function) & 0x7);

        uint32_t socket_count = 0;
        if(amdsmi_get_socket_handles(&socket_count, nullptr) != AMDSMI_STATUS_SUCCESS)
            return nullptr;
        std::vector<amdsmi_socket_handle> sockets(socket_count);
        if(amdsmi_get_socket_handles(&socket_count, sockets.data()) != AMDSMI_STATUS_SUCCESS)
            return nullptr;

        for(auto socket : sockets)
        {
            uint32_t processor_count = 0;
            if(amdsmi_get_processor_handles(socket, &processor_count, nullptr)
               != AMDSMI_STATUS_SUCCESS)
                continue;
            std::vector<amdsmi_processor_handle> processors(processor_count);
            if(amdsmi_get_processor_handles(socket, &processor_count, processors.data())
               != AMDSMI_STATUS_SUCCESS)
                continue;

            for(auto processor : processors)
            {
                uint64_t smi_bdf = 0;
                // bits 31:16 may hold a partition id, which HIP does not report
                if(amdsmi_get_gpu_bdf_id(processor, &smi_bdf) == AMDSMI_STATUS_SUCCESS
                   && (smi_bdf & ~uint64_t(0xffff0000)) == hip_bdf)
                    return processor;
            }
        }
        return nullptr;
    }
}

class FrequencyMonitorImp : public FrequencyMonitor
{
public:
    FrequencyMonitorImp()
        : m_enabled(env_set("HIPTENSOR_BENCH_FREQ") || env_set("HIPTENSOR_BENCH_FREQ_ALL"))
        , m_detailed(env_set("HIPTENSOR_BENCH_FREQ_ALL"))
    {
    }

    FrequencyMonitorImp(const FrequencyMonitorImp&)            = delete;
    FrequencyMonitorImp& operator=(const FrequencyMonitorImp&) = delete;

    ~FrequencyMonitorImp() override
    {
        if(!m_thread.joinable())
            return;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_exit = true;
        }
        m_cv.notify_all();
        m_thread.join();
    }

    bool enabled() override
    {
        return m_enabled;
    }

    bool detailedReport() override
    {
        return m_enabled && m_detailed;
    }
    int xcdCount() override
    {
        if(m_enabled)
            bind_device();
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_XCDCount;
    }

    void start() override
    {
        begin(nullptr);
    }

    void start(hipStream_t stream) override
    {
        if(!m_enabled)
            return;
        // The sampling thread waits for this event, which the stream reaches when the timed calls
        // queued after it start. An event is recorded only on streams of its own device, so there
        // is one per device. They are never destroyed: the sampling thread may be waiting on one,
        // and the monitor is thread_local and may outlive the HIP runtime at exit.
        hipEvent_t anchor = nullptr;
        int        device = -1;
        if(hip_ok(hipGetDevice(&device)))
        {
            hipEvent_t& event = m_anchors[device];
            if(!event && !hip_ok(hipEventCreateWithFlags(&event, hipEventDisableTiming)))
                event = nullptr;
            if(event && hip_ok(hipEventRecord(event, stream)))
                anchor = event;
        }
        begin(anchor);
    }

    void stop() override
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_active = false;
        }
        m_cv.notify_all();
    }

    double getLowestAverageSYSCLK() override
    {
        return lowest(getAllAverageSYSCLK());
    }

    double getLowestMedianSYSCLK() override
    {
        return lowest(getAllMedianSYSCLK());
    }

    std::vector<double> getAllAverageSYSCLK() override
    {
        // one entry per XCD, 0 where nothing was sampled (also when amd-smi cannot query the
        // device), so the clock columns are always present
        std::lock_guard<std::mutex> lock(m_mutex);
        std::vector<double>         clocks(m_XCDCount, 0.0);
        for(size_t i = 0; i < m_SYSCLK.size() && i < clocks.size(); i++)
            clocks[i] = mean(m_SYSCLK[i]);
        return clocks;
    }

    std::vector<double> getAllMedianSYSCLK() override
    {
        // one entry per XCD, 0 where nothing was sampled (also when amd-smi cannot query the
        // device), so the clock columns are always present
        std::lock_guard<std::mutex> lock(m_mutex);
        std::vector<double>         clocks(m_XCDCount, 0.0);
        for(size_t i = 0; i < m_SYSCLK.size() && i < clocks.size(); i++)
            clocks[i] = median(m_SYSCLK[i]);
        return clocks;
    }

    double getAverageMEMCLK() override
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return mean(m_MEMCLK);
    }

    double getMedianMEMCLK() override
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return median(m_MEMCLK);
    }

private:
    struct sample
    {
        std::vector<double> gfx; // MHz per XCD, 0 when unavailable
        double              mem = 0;
    };

    // anchor: the event start(stream) recorded, or nullptr to sample from now
    void begin(hipEvent_t anchor)
    {
        if(!m_enabled)
            return;
        if(!bind_device())
        {
            // no samples for this run, rather than the last device's
            std::lock_guard<std::mutex> lock(m_mutex);
            m_SYSCLK.assign(m_XCDCount, {});
            m_MEMCLK.clear();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_SYSCLK.assign(m_XCDCount, {});
            m_MEMCLK.clear();
            m_anchor = anchor;
            m_active = true;
            ++m_run;
        }
        m_cv.notify_all();
    }

    // Lowest clock of the XCDs that reported one; the slowest XCD bounds the kernel
    static double lowest(const std::vector<double>& clocks)
    {
        double result = 0;
        for(double clock : clocks)
            if(clock > 0 && (result == 0 || clock < result))
                result = clock;
        return result;
    }

    // Called from the benchmark thread only. The sampling thread reads m_processor and
    // m_XCDCount under m_mutex, as a snapshot per run, so they change only under m_mutex.
    bool bind_device()
    {
        int device = -1;
        if(!hip_ok(hipGetDevice(&device)))
            return false;
        if(device == m_device)
            return m_processor != nullptr;

        m_device = device;

        amdsmi_processor_handle processor = nullptr;
        int                     xcd_count = 1;
        {
            std::lock_guard<std::mutex> lock(smi_mutex());
            if(smi_init())
                processor = find_processor(device);
#if AMDSMI_LIB_VERSION_MAJOR >= 25
            uint16_t count = 0;
            if(processor && amdsmi_get_gpu_xcd_counter(processor, &count) == AMDSMI_STATUS_SUCCESS
               && count > 0)
                xcd_count = std::min<int>(count, AMDSMI_MAX_NUM_GFX_CLKS);
#endif
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_processor = processor;
            m_XCDCount  = xcd_count;
        }
        if(!processor)
        {
            std::cerr << "hipTensor test: amd-smi cannot query HIP device " << device
                      << "; clock columns are reported as 0" << std::endl;
            return false;
        }

        if(!m_thread.joinable())
            m_thread = std::thread([this] { run(); });
        return true;
    }

    // processor and xcd_count are the run's snapshot, taken under m_mutex
    static sample read_sample(amdsmi_processor_handle processor, int xcd_count)
    {
        sample s;
        s.gfx.assign(xcd_count, 0.0);

        std::lock_guard<std::mutex> lock(smi_mutex());
        amdsmi_frequencies_t        freq;

#if AMDSMI_LIB_VERSION_MAJOR >= 25
        amdsmi_gpu_metrics_t metrics;
        bool                 have_metrics
            = amdsmi_get_gpu_metrics_info(processor, &metrics) == AMDSMI_STATUS_SUCCESS;
        if(have_metrics)
            for(int i = 0; i < xcd_count; i++)
                if(valid_clock(metrics.current_gfxclks[i]))
                    s.gfx[i] = metrics.current_gfxclks[i];
#endif
        if(s.gfx[0] == 0
           && amdsmi_get_clk_freq(processor, AMDSMI_CLK_TYPE_SYS, &freq) == AMDSMI_STATUS_SUCCESS
           && freq.current < freq.num_supported)
            s.gfx[0] = freq.frequency[freq.current] * 1e-6;

        if(amdsmi_get_clk_freq(processor, AMDSMI_CLK_TYPE_MEM, &freq) == AMDSMI_STATUS_SUCCESS
           && freq.current < freq.num_supported)
            s.mem = freq.frequency[freq.current] * 1e-6;
#if AMDSMI_LIB_VERSION_MAJOR >= 25
        // Some GPUs report the memory clock only as the UMC clock in gpu_metrics, or report 0
        // through the clock query
        if(s.mem == 0 && have_metrics && valid_clock(metrics.current_uclk))
            s.mem = metrics.current_uclk;
#endif
        return s;
    }

    // m_mutex must be held
    void store(const sample& s)
    {
        for(size_t i = 0; i < s.gfx.size() && i < m_SYSCLK.size(); i++)
            if(s.gfx[i] > 0)
                m_SYSCLK[i].push_back(s.gfx[i]);
        if(s.mem > 0)
            m_MEMCLK.push_back(s.mem);
    }

    void run()
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        while(!m_exit)
        {
            m_cv.wait(lock, [this] { return m_exit || m_active; });

            const uint64_t                run       = m_run;
            const hipEvent_t              anchor    = m_anchor;
            const amdsmi_processor_handle processor = m_processor;
            const int                     xcd_count = m_XCDCount;
            auto stopped = [this, run] { return m_exit || !m_active || run != m_run; };

            // start(stream): wait until the stream reaches the timed calls; start() is called
            // before the timer synchronizes, so cold calls may still be running
            if(anchor)
            {
                lock.unlock();
                (void)hip_ok(hipEventSynchronize(anchor));
                lock.lock();
                if(stopped())
                    continue;
            }

            // The first sample is 5 ms after the timed calls start, so loops shorter than that
            // report 0 (no sample)
            if(m_cv.wait_for(lock, std::chrono::milliseconds(5), stopped))
                continue;

            // then sample every 50 ms, as hipBLASLt does
            do
            {
                lock.unlock();
                sample s = read_sample(processor, xcd_count);
                lock.lock();
                if(!stopped())
                    store(s);
            } while(!m_cv.wait_for(lock, std::chrono::milliseconds(50), stopped));
        }
    }

    const bool m_enabled;
    const bool m_detailed;

    int                     m_device    = -1;
    amdsmi_processor_handle m_processor = nullptr;
    int                     m_XCDCount  = 1;

    std::thread             m_thread;
    std::mutex              m_mutex;
    std::condition_variable m_cv;
    bool                    m_active = false;
    bool                    m_exit   = false;
    uint64_t                m_run    = 0;
    hipEvent_t              m_anchor = nullptr; // the run's start(stream) event, under m_mutex

    std::map<int, hipEvent_t> m_anchors; // one start(stream) event per HIP device

    std::vector<std::vector<double>> m_SYSCLK;
    std::vector<double>              m_MEMCLK;
};

#else // no amd-smi

class FrequencyMonitorImp : public FrequencyMonitor
{
public:
    FrequencyMonitorImp()
    {
        // initialized once, thread-safely
        static const bool warned = [] {
            if(std::getenv("HIPTENSOR_BENCH_FREQ") || std::getenv("HIPTENSOR_BENCH_FREQ_ALL"))
                std::cerr
                    << "hipTensor test: built without amd-smi; HIPTENSOR_BENCH_FREQ is ignored"
                    << std::endl;
            return true;
        }();
        (void)warned;
    }

    bool enabled() override
    {
        return false;
    }

    bool detailedReport() override
    {
        return false;
    }
    int xcdCount() override
    {
        return 0;
    }

    void start() override {}
    void start(hipStream_t) override {}
    void stop() override {}

    double getLowestAverageSYSCLK() override
    {
        return 0.0;
    }

    double getLowestMedianSYSCLK() override
    {
        return 0.0;
    }

    std::vector<double> getAllAverageSYSCLK() override
    {
        return {};
    }

    std::vector<double> getAllMedianSYSCLK() override
    {
        return {};
    }

    double getAverageMEMCLK() override
    {
        return 0.0;
    }

    double getMedianMEMCLK() override
    {
        return 0.0;
    }
};

#endif

FrequencyMonitor& getFrequencyMonitor()
{
    thread_local FrequencyMonitorImp monitor;
    return monitor;
}
