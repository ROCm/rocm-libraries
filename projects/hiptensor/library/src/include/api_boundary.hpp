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

#pragma once

#include <cstdio>
#include <cstring>
#include <exception>
#include <new>

#include <hiptensor/hiptensor_types.h>

#include "hip_device.hpp"
#include "logger.hpp"

// No exception may leave a function of the C API: a C caller cannot catch it, and it would end
// the process. Every API function that can reach throwing code (the standard library, the
// logger callback, Composable Kernel) is a function-try-block whose handler returns
// hiptensor::statusFromException():
//
//     hiptensorStatus_t hiptensorFoo(...)
//     try
//     {
//         ...
//     }
//     catch(...)
//     {
//         return hiptensor::statusFromException("hiptensorFoo");
//     }
namespace hiptensor
{
    // Logs the exception being handled and returns its status: HIPTENSOR_STATUS_ALLOC_FAILED
    // for std::bad_alloc, HIPTENSOR_STATUS_INTERNAL_ERROR for any other exception. Call only
    // from a catch handler.
    inline hiptensorStatus_t statusFromException(char const* apiFuncName) noexcept
    {
        // The exception may come from a failed HIP call (CK throws on one), whose error HIP keeps
        // until hipGetLastError() reads it: CK checks hipGetLastError() after every launch, so a
        // later call would fail on it.
        clearHipError();

        auto status = HIPTENSOR_STATUS_INTERNAL_ERROR;
        char msg[512];
        try
        {
            throw;
        }
        catch(std::bad_alloc const& e)
        {
            status = HIPTENSOR_STATUS_ALLOC_FAILED;
            snprintf(msg, sizeof(msg), "Exception: %s", e.what());
        }
        catch(std::exception const& e)
        {
            snprintf(msg, sizeof(msg), "Exception: %s", e.what());
        }
        catch(...)
        {
            snprintf(msg, sizeof(msg), "Unknown exception");
        }

        // The status is returned even if logging fails, e.g. when the logger callback throws.
        try
        {
            Logger::instance()->logError(apiFuncName, msg);
        }
        catch(...)
        {
        }

        return status;
    }

    // Stores a new object in the output argument *out of a create function, and keeps it there
    // only if the function succeeds. Unless commit() is called, the destructor deletes the
    // object and restores the previous value of *out, so a create function that fails after
    // storing the object, by an exception or an early return, leaves *out unchanged.
    template <typename T>
    class OutputGuard
    {
    public:
        OutputGuard(T** out, T* object) noexcept
            : mOut(out)
            , mObject(object)
        {
            // The previous value is kept as bytes: the caller may not have initialized it.
            std::memcpy(mPrevious, mOut, sizeof(mPrevious));
            *mOut = mObject;
        }

        ~OutputGuard()
        {
            if(mObject != nullptr)
            {
                std::memcpy(mOut, mPrevious, sizeof(mPrevious));
                delete mObject;
            }
        }

        OutputGuard(OutputGuard const&)            = delete;
        OutputGuard& operator=(OutputGuard const&) = delete;

        void commit() noexcept
        {
            mObject = nullptr;
        }

    private:
        T**           mOut;
        unsigned char mPrevious[sizeof(T*)];
        T*            mObject;
    };
} // namespace hiptensor
