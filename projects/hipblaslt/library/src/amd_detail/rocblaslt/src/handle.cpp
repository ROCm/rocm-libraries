/* ************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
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
 * ************************************************************************ */

#include "handle.h"
#include "check_numerics_matrix.hpp"
#include "definitions.h"
#include "logging.h"
#include "rocblaslt_refused_frees.hpp"
#include "rocblaslt_secure_env.hpp"
#include "rocroller_host.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <iostream>
#include <mutex>
#include <string>

namespace
{
    // Env-var names: shared between ctor parser and dtor's bisect hint.
    constexpr const char* kEnvCheckNumerics = "HIPBLASLT_CHECK_NUMERICS";
    constexpr const char* kEnvScanEvery     = "HIPBLASLT_CHECK_NUMERICS_SCAN_EVERY";
    constexpr const char* kEnvScanFrom      = "HIPBLASLT_CHECK_NUMERICS_SCAN_FROM";
    constexpr const char* kEnvScanUntil     = "HIPBLASLT_CHECK_NUMERICS_SCAN_UNTIL";
    constexpr const char* kEnvStopOnFirst   = "HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST";
    constexpr const char* kEnvCheckSynchronizer = "HIPBLASLT_CHECK_SYNCHRONIZER";

    template <typename Write>
    void logCheckNumericsSetupWarning(Write write) noexcept
    {
        try
        {
            std::lock_guard<std::mutex> lk(log_mutex);
            auto*                       sink = get_logger_os();
            write(sink ? *sink : std::cerr);
        }
        catch(...)
        {
            // A failed diagnostic write must not interrupt handle construction.
        }
    }

    // Frees a buffer the constructor allocated but won't use. No handle will own
    // it, so a free HIP refuses during a stream capture goes to the library's retry
    // table, as hipblasLtCreate's rollback frees do, and any other failure leaks
    // it. Either way the failure is logged, best-effort.
    void releaseSetupBuffer(void* buffer, bool host) noexcept
    {
        const hipError_t e = host ? hipHostFree(buffer) : hipFree(buffer);
        if(e == hipSuccess)
            return;
        const bool kept
            = e == hipErrorStreamCaptureUnsupported && hipblaslt_keep_refused_free(buffer, host);
        try
        {
            log_error("hipblasLtCreate",
                      kept ? "free during handle setup (kept for a later retry)"
                           : "free during handle setup (buffer leaked)",
                      hipGetErrorString(e),
                      "hipError",
                      int(e));
        }
        catch(...)
        {
        }
    }
} // namespace

/*******************************************************************************
 * constructor
 ******************************************************************************/
_rocblaslt_handle::_rocblaslt_handle()
{
    // Default device is active device
    THROW_IF_HIP_ERROR(hipGetDevice(&device));
    THROW_IF_HIP_ERROR(hipGetDeviceProperties(&properties, device));

    // Device wavefront size
    wavefront_size = properties.warpSize;

    // ASIC revision
    asic_rev = properties.asicRevision;

    // TODO(ROCM-33832): uniform summation order disables StaggerU on every arch. That
    // slows RDNA GEMMs, so RDNA defaults it off; remove once RDNA is as fast with it on.
    // gfx942 also defaults it off. The other archs default it on, so their GEMMs run
    // without StaggerU unless the caller turns it off.
    const std::string arch = properties.gcnArchName;
    if(arch.find("gfx11") != std::string::npos || arch.find("gfx120") != std::string::npos
       || arch.find("gfx942") != std::string::npos)
        uniform_summation_order = 0;

#ifdef HIPBLASLT_USE_ROCROLLER
    rocroller_create_handle(&rocroller_handle);
#endif
    const char* rocRollerEnvVal = std::getenv("HIPBLASLT_USE_ROCROLLER");
    if((std::string(properties.gcnArchName).find("gfx1250") != std::string::npos))
    {
        useRocRoller = 0;
    }
    else if(rocRollerEnvVal)
    {
        if(strncmp(rocRollerEnvVal, "1", 1) == 0)
        {
            useRocRoller = 1;
        }
        else
        {
            useRocRoller = 0;
        }
    }
    else
    {
        useRocRoller = -1;
    }

    // HIPBLASLT_CHECK_NUMERICS: 1/info, 2/warn, 0/none/off. Anything else
    // (including the removed =4 fail bit) collapses to no_check.
    if(const char* cn = std::getenv(kEnvCheckNumerics))
    {
        const std::string s = rocblaslt::normalizeEnv(cn);
        if(s == "info" || s == "1")
            check_numerics = hipblaslt_check_numerics_mode_info;
        else if(s == "warn" || s == "2")
            check_numerics = hipblaslt_check_numerics_mode_warn;
    }

    // SCAN_EVERY=N: scan only every Nth matmul. 0/negative/garbage -> 1.
    if(const char* se = std::getenv(kEnvScanEvery))
    {
        const int v = std::atoi(se);
        check_numerics_scan_every = (v > 0) ? static_cast<uint32_t>(v) : 1u;
    }
    if(const char* sf = std::getenv(kEnvScanFrom))
    {
        const int v = std::atoi(sf);
        check_numerics_scan_from = (v > 0) ? static_cast<uint32_t>(v) : 1u;
    }
    if(const char* su = std::getenv(kEnvScanUntil))
    {
        const int v = std::atoi(su);
        check_numerics_scan_until = (v > 0) ? static_cast<uint32_t>(v) : ~uint32_t(0);
    }
    // Inverted window: warn (so a typo doesn't silently mask every NaN) and
    // restore defaults.
    if(check_numerics_scan_from > check_numerics_scan_until)
    {
        logCheckNumericsSetupWarning([&](std::ostream& sink) {
            sink << hipblaslt_check_numerics_ts() << "[hipBLASLt CHECK_NUMERICS] " << kEnvScanFrom
                 << "=" << check_numerics_scan_from << " > " << kEnvScanUntil << "="
                 << check_numerics_scan_until
                 << " is inverted; resetting to defaults (full range scanned)." << std::endl;
        });
        check_numerics_scan_from  = 1u;
        check_numerics_scan_until = ~uint32_t(0);
    }

    if(const char* sof = std::getenv(kEnvStopOnFirst))
    {
        const std::string s          = rocblaslt::normalizeEnv(sof);
        check_numerics_stop_on_first = (s == "1" || s == "on" || s == "true");
    }

    adaptive_sm = rocblaslt::adaptive_sm::Controller::create(
        c_syncSkStreamSlots, uint32_t(properties.multiProcessorCount));

    // Allocate the device flag the scanner claims with atomicCAS. The atomic
    // stays in device memory: targeting hipHostMalloc(MAPPED) makes it a PCIe
    // AtomicOp, and a root port without an AtomicOp completer (typical of a
    // PCH-attached GPU) drops it. The slot then stays 0 through a later device
    // sync, so both the host peek and hipblasLtCheckNumericsDrain miss the
    // NaN. STOP_ON_FIRST publishes the winning call_id with a plain store to a
    // coherent host mirror so scan_D can still peek without syncing. If that
    // mirror cannot be allocated, drains and teardown still report the device
    // flag. If hipMalloc itself fails we disable scanning -- the matmul is
    // unaffected.
    if(check_numerics != hipblaslt_check_numerics_mode_no_check)
    {
        const hipError_t alloc_err = hipMalloc(&check_numerics_flag, sizeof(uint32_t));
        const hipError_t memset_err
            = (alloc_err == hipSuccess)
                  ? hipMemset(check_numerics_flag, 0, sizeof(uint32_t))
                  : hipSuccess;
        if(alloc_err != hipSuccess || memset_err != hipSuccess)
        {
            if(check_numerics_flag)
            {
                releaseSetupBuffer(check_numerics_flag, false);
                check_numerics_flag = nullptr;
            }
            check_numerics = hipblaslt_check_numerics_mode_no_check;
            logCheckNumericsSetupWarning([&](std::ostream& sink) {
                sink << hipblaslt_check_numerics_ts()
                     << "[hipBLASLt CHECK_NUMERICS] scanner disabled: "
                     << (alloc_err != hipSuccess ? "hipMalloc" : "hipMemset")
                     << "(4B) failed (hipError="
                     << static_cast<int>(alloc_err != hipSuccess ? alloc_err : memset_err) << "). "
                     << kEnvCheckNumerics << " was set but no scans will run for this handle."
                     << std::endl;
            });
        }
        else if(check_numerics_stop_on_first)
        {
            hipError_t mapped_err
                = hipHostMalloc(reinterpret_cast<void**>(&check_numerics_flag_host),
                                sizeof(uint32_t),
                                hipHostMallocMapped | hipHostMallocCoherent);
            if(mapped_err == hipSuccess && check_numerics_flag_host)
            {
                __atomic_store_n(check_numerics_flag_host, 0u, __ATOMIC_RELAXED);
                mapped_err = hipHostGetDevicePointer(
                    reinterpret_cast<void**>(&check_numerics_flag_host_dev),
                    check_numerics_flag_host,
                    0);
            }
            if(mapped_err != hipSuccess || !check_numerics_flag_host
               || !check_numerics_flag_host_dev)
            {
                if(check_numerics_flag_host)
                {
                    releaseSetupBuffer(check_numerics_flag_host, true);
                    check_numerics_flag_host = nullptr;
                }
                check_numerics_flag_host_dev = nullptr;
                logCheckNumericsSetupWarning([&](std::ostream& sink) {
                    sink << hipblaslt_check_numerics_ts() << "[hipBLASLt CHECK_NUMERICS] "
                         << kEnvStopOnFirst << ": host-mapped mirror unavailable (hipError="
                         << static_cast<int>(mapped_err)
                         << "); host-peek auto-drain disabled. Explicit drains and"
                         << " handle teardown still report the first NaN." << std::endl;
                });
            }
        }
    }

    // HIPBLASLT_CHECK_SYNCHRONIZER: opt-in debug check that a Stream-K or GSU
    // MBSK kernel leaves the handle's flag buffers all-zero on exit.
    if(const char* cs = std::getenv(kEnvCheckSynchronizer))
    {
        const std::string s = rocblaslt::normalizeEnv(cs);
        check_synchronizer  = (s == "1" || s == "on" || s == "true");
    }
}

_rocblaslt_handle::~_rocblaslt_handle()
{
    try
    {
        static_cast<void>(releaseAuxiliaryBuffers());
    }
    catch(...)
    {
    }
}

hipError_t _rocblaslt_handle::releaseAuxiliaryBuffers()
{
    if(!check_numerics_flag && !check_numerics_flag_host && !adaptive_sm)
        return hipSuccess;

    // Pin the thread to this handle's device: drain runs hipDeviceSynchronize
    // + hipMemcpy on the current device, and the dtor may run on any thread.
    int prev_device = -1;
    static_cast<void>(hipGetDevice(&prev_device));
    if(prev_device != device)
        static_cast<void>(hipSetDevice(device));

    if(!check_numerics_drained && check_numerics_flag)
    {
        // Drained only once the flag has been read: a read that fails, for
        // example during a stream capture, is retried by the next call while the
        // handle still holds the flag.
        hipError_t read = hipErrorUnknown;
        // The dtor does NOT relaunch a scanner for the unscanned tail: the user's
        // last.D pointer may already have been hipFree'd, making any kernel launch
        // a use-after-free. The drain and the report write to the log, and a
        // failed write must not keep the buffers from being freed.
        try
        {
            const uint32_t every = check_numerics_scan_every ? check_numerics_scan_every : 1u;
            const uint32_t call_id_snapshot
                = check_numerics_call_id.load(std::memory_order_relaxed);
            const uint32_t first_nan
                = hipblaslt_drain_check_numerics_window(check_numerics_flag,
                                                        check_numerics,
                                                        1u,
                                                        call_id_snapshot,
                                                        every,
                                                        check_numerics_scan_from,
                                                        check_numerics_scan_until,
                                                        "handle teardown",
                                                        check_numerics_stop_on_first,
                                                        &check_numerics_short_circuit,
                                                        &read);
            if(read == hipSuccess)
                reportCheckNumericsTail(call_id_snapshot, every, first_nan);
        }
        catch(...)
        {
        }
        check_numerics_drained = read == hipSuccess;
        // If no free below is refused, the handle is destroyed and its teardown
        // report is lost, so the failed read is logged.
        if(!check_numerics_drained)
        {
            try
            {
                log_error("hipblasLtDestroy",
                          "hipMemcpy(check-numerics drain)",
                          hipGetErrorString(read),
                          "hipError",
                          int(read));
            }
            catch(...)
            {
            }
        }
    }

    // A capture refusal keeps the handle and the buffers whose frees failed.
    hipError_t refused = hipSuccess;
    hipError_t failed  = hipSuccess;
    auto       note    = [&](hipError_t e, const char* call) {
        if(e == hipSuccess)
            return true;
        try
        {
            log_error("hipblasLtDestroy", call, hipGetErrorString(e), "hipError", int(e));
        }
        catch(...)
        {
        }
        if(e == hipErrorStreamCaptureUnsupported)
            refused = e;
        else if(failed == hipSuccess)
            failed = e;
        return false;
    };
    const bool hostFreed
        = !check_numerics_flag_host
          || note(hipHostFree(check_numerics_flag_host), "hipHostFree(CheckNumericsMirror)");
    const bool deviceFreed
        = !check_numerics_flag || note(hipFree(check_numerics_flag), "hipFree(CheckNumericsFlag)");
    if(adaptive_sm)
        note(adaptive_sm->releaseProbeBuffer(refused != hipSuccess),
             "hipHostFree(AdaptiveSmProbe)");
    if(hostFreed || refused == hipSuccess)
    {
        check_numerics_flag_host     = nullptr;
        check_numerics_flag_host_dev = nullptr;
    }
    if(deviceFreed || refused == hipSuccess)
        check_numerics_flag = nullptr;
    if(refused == hipSuccess)
        adaptive_sm.reset();
    if(prev_device != -1 && prev_device != device)
        static_cast<void>(hipSetDevice(prev_device));
    return refused != hipSuccess ? refused : failed;
}

void _rocblaslt_handle::reportCheckNumericsTail(uint32_t call_id_snapshot,
                                                uint32_t every,
                                                uint32_t first_nan)
{
    // Tail report: the slice of [scan_from..min(call_id, scan_until)] that
    // never had a scanner fire. Under STOP_ON_FIRST we report the deliberately
    // skipped post-NaN range instead so the user isn't told to chase calls
    // they explicitly opted out of.
    if(call_id_snapshot > 0
       && (check_numerics & (hipblaslt_check_numerics_mode_info
                             | hipblaslt_check_numerics_mode_warn)))
    {
        const bool short_circuited
            = check_numerics_short_circuit.load(std::memory_order_acquire);
        std::lock_guard<std::mutex> lk(log_mutex);
        std::ostream*               sink = get_logger_os();
        if(!sink)
            sink = &std::cerr;

        if(short_circuited && first_nan > 0 && call_id_snapshot > first_nan)
        {
            *sink << hipblaslt_check_numerics_ts()
                  << "[hipBLASLt CHECK_NUMERICS] handle teardown: matmul calls ("
                  << first_nan << ".." << call_id_snapshot
                  << "] were intentionally skipped due to "
                  << kEnvStopOnFirst << "=1 (first NaN at call #"
                  << first_nan << ")." << std::endl;
        }
        else if(!short_circuited)
        {
            const uint32_t observed_hi
                = std::min(call_id_snapshot, check_numerics_scan_until);
            const uint32_t last_sampled = (observed_hi / every) * every;
            const bool     had_sample
                = last_sampled >= check_numerics_scan_from && last_sampled > 0;
            const uint32_t tail_lo
                = had_sample ? last_sampled + 1 : check_numerics_scan_from;
            const uint32_t tail_hi = observed_hi;
            if(tail_hi >= tail_lo)
                *sink << hipblaslt_check_numerics_ts()
                      << "[hipBLASLt CHECK_NUMERICS] handle teardown: matmul calls ["
                      << tail_lo << ".." << tail_hi
                      << "] were NOT scanned (scan_every=" << every
                      << ", scan_from=" << check_numerics_scan_from
                      << ", scan_until=" << check_numerics_scan_until
                      << "). To inspect this range on a re-run, set:\n"
                      << "    " << kEnvCheckNumerics << "=1\n"
                      << "    " << kEnvScanEvery     << "=1\n"
                      << "    " << kEnvScanFrom      << "=" << tail_lo << "\n"
                      << "    " << kEnvScanUntil     << "=" << tail_hi
                      << std::endl;
        }
    }
}

_rocblaslt_attribute::~_rocblaslt_attribute()
{
    clear();
}

void _rocblaslt_attribute::clear()
{
    set(nullptr, 0);
}

const void* _rocblaslt_attribute::data()
{
    return _data;
}
size_t _rocblaslt_attribute::length()
{
    return _data_size;
}

size_t _rocblaslt_attribute::get(void* out, size_t size)
{
    if(out != nullptr && _data != nullptr && _data_size >= size)
    {
        memcpy(out, _data, size);
        return size;
    }
    return 0;
}

void _rocblaslt_attribute::set(const void* in, size_t size)
{
    if(in == nullptr || (_data != nullptr && _data_size != size))
    {
        free(_data);
        _data      = nullptr;
        _data_size = 0;
    }
    if(in != nullptr)
    {
        if(_data == nullptr)
            _data = malloc(size);
        memcpy(_data, in, size);
        _data_size = size;
    }
}
