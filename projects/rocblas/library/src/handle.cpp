/* ************************************************************************
 * Copyright (C) 2016-2025 Advanced Micro Devices, Inc. All rights reserved.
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
#include "handle.hpp"
#include <cstdarg>
#include <limits>

#ifdef WIN32
#include <windows.h>
#endif

#ifdef BUILD_WITH_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#endif

// rocblas_initialize is defined in tensile_host.cpp (always compiled).

// forcing early cleanup
extern "C" void rocblas_shutdown()
{
    rocblas_internal_ostream::clear_workers();
}

/* read environment variable */
/* On windows, getenv take a copy of the environment at the beginning of the process */
/* This behavior is not suited for the purpose of the tests */
static const char* read_env(const char* env_var)
{
#ifdef WIN32
    const DWORD              nSize = _MAX_PATH;
    static thread_local char lpBuffer[nSize];
    lpBuffer[0] = 0; // terminate for reuse
    if(GetEnvironmentVariableA(env_var, lpBuffer, nSize) == 0)
        return nullptr;
    else
        return lpBuffer;
#else
    return getenv(env_var);
#endif
}

// This variable can be set in hipBLAS or other libraries to change the initial
// device memory size of the next handle created on this thread. It is consumed
// (reset to 0) by that handle's constructor, so it applies to one handle only.
// It is ignored when ROCBLAS_DEVICE_MEMORY_SIZE is set. See
// rocblas_device_malloc_set_default_memory_size in rocblas-functions.h.
static thread_local size_t t_rocblas_device_malloc_default_memory_size;

extern "C" void rocblas_device_malloc_set_default_memory_size(size_t size)
{
    t_rocblas_device_malloc_default_memory_size = size;
}

/*******************************************************************************
 * constructor
 ******************************************************************************/
_rocblas_handle::_rocblas_handle()
    : device(getActiveDevice()) // getActiveDevice populates device_properties struct
    , arch(static_cast<int>(getActiveArch()))
    , mWarpSize(device_properties.warpSize)
{
    archMajor      = arch / 100; // this may need to switch to string handling in the future
    archMajorMinor = arch / 10;

    //ROCBLAS_STREAM_ORDER_ALLOC
    const char* stream_order_alloc_env = read_env("ROCBLAS_STREAM_ORDER_ALLOC");

    if(stream_order_alloc_env)
    {
        int stream_order_alloc_env_val = strtoul(stream_order_alloc_env, nullptr, 0);
        stream_order_alloc             = stream_order_alloc_env_val ? true : false;
    }

    //ROCBLAS_DEFAULT_ATOMICS_MODE
    const char* atomics_mode_env = read_env("ROCBLAS_DEFAULT_ATOMICS_MODE");
    if(atomics_mode_env)
    {
        atomics_mode = strtoul(atomics_mode_env, nullptr, 0) ? rocblas_atomics_allowed
                                                             : rocblas_atomics_not_allowed;
    }

    // Initial pool: ROCBLAS_DEVICE_MEMORY_SIZE if set, else the one-shot thread-local
    // size if set, else the architecture default.
    rocblas_status status = allocate_default_managed_device_memory(this, true);
    if(status != rocblas_status_success)
    {
        // The destructor does not run when a constructor throws. If a failed free left the
        // priming allocation behind, make one best-effort attempt to release it.
        // The original failure is what gets reported, so ignore this result.
        (void)free_existing_device_memory(this);
        throw status;
    }

    // Initialize logging
    init_logging();

    // Initialize numerical checking
    init_check_numerics();

#ifdef BUILD_WITH_HIPBLASLT
    const char* hipblasltEnvVal = read_env("ROCBLAS_USE_HIPBLASLT");

    if(hipblasltEnvVal)
    {
        if(strncmp(hipblasltEnvVal, "1", 1) == 0)
        {
            hipblasltEnvVar = 1;
        }
        else
        {
            hipblasltEnvVar = 0;
        }
    }
    else
    {
        hipblasltEnvVar = -1;
    }

    if(isHipBLASLtEnabled())
    {
        hipblasLtHandle                = std::make_shared<hipblasLtHandle_t>();
        hipblasStatus_t hipblas_status = hipblasLtCreate(&(*hipblasLtHandle));
        if(HIPBLAS_STATUS_SUCCESS != hipblas_status)
        {
            rocblas_cerr << "rocBLAS internal error: Unable to initialize hipblaslt: "
                         << hipblas_status << std::endl;
            rocblas_abort();
        }
    }
#endif
}

/*******************************************************************************
 * destructor
 ******************************************************************************/
_rocblas_handle::~_rocblas_handle()
{
    if(device_memory_in_use)
    {
        rocblas_cerr
            << "rocBLAS internal error: Handle object destroyed while device memory still in use."
            << std::endl;
        rocblas_abort();
    }
    // Free any allocation detached during stream capture. It is skipped (and so leaked)
    // only if the stream is still capturing.
    rocblas_status deferred_status = release_deferred_device_memory();
    if(deferred_status != rocblas_status_success)
        rocblas_cerr << "rocBLAS error during freeing of deferred device memory in handle "
                        "destructor: "
                     << rocblas_status_to_string(deferred_status) << std::endl;

    // Free device memory unless it's user-owned
    if(device_memory_owner != rocblas_device_memory_ownership::user_owned)
    {
        hipError_t hipStatus;
        if(!stream_order_alloc)
        {
            hipStatus = (hipFree)(device_memory);
            if(hipStatus != hipSuccess)
            {
                rocblas_cerr
                    << "rocBLAS error during freeing of allocated memory in handle destructor: "
                    << rocblas_status_to_string(
                           rocblas_internal_convert_hip_to_rocblas_status(hipStatus))
                    << std::endl;
                rocblas_abort();
            };
        }
        else
        {
            hipStatus = (device_memory) ? (hipFreeAsync)(device_memory, stream) : hipSuccess;
            if(hipStatus != hipSuccess)
            {
                rocblas_cerr << "rocBLAS error during freeing of allocated memory in handle "
                                "destructor (stream order allocation): "
                             << rocblas_status_to_string(
                                    rocblas_internal_convert_hip_to_rocblas_status(hipStatus))
                             << std::endl;
                rocblas_abort();
            };

            hipMemPool_t mem_pool;
            int          device;
            hipStatus = hipGetDevice(&device);
            if(hipStatus != hipSuccess)
            {
                rocblas_cerr << "rocBLAS error retreiving the device (deviceID: " << device << ")"
                             << std::endl;
                rocblas_abort();
            }
            hipStatus = hipDeviceGetDefaultMemPool(&mem_pool, device);
            if(hipStatus != hipSuccess)
            {
                rocblas_cerr << "rocBLAS error retreiving the device's memory pool (deviceID: "
                             << device << ")" << std::endl;
                rocblas_abort();
            }
            //Releases device memory back to OS
            hipStatus = hipMemPoolTrimTo(mem_pool, 0);
            if(hipStatus != hipSuccess)
            {
                rocblas_cerr << "rocBLAS error releasing the device's memory pool (deviceID: "
                             << device << ")" << std::endl;
                rocblas_abort();
            }
        }
    }

#ifdef BUILD_WITH_HIPBLASLT
    if(hipblasLtHandle.use_count() == 1)
    {
        hipblasStatus_t hipblas_status = hipblasLtDestroy(*hipblasLtHandle);
        if(HIPBLAS_STATUS_SUCCESS != hipblas_status)
        {
            rocblas_cerr << "rocBLAS internal error: Unable to destroy hipblaslt: "
                         << hipblas_status << std::endl;
            rocblas_abort();
        }
        hipblasLtHandle.reset();
    }
#endif
}

/*******************************************************************************
 * helper for allocating device memory
 ******************************************************************************/
bool _rocblas_handle::device_allocator(size_t size)
{
    bool success = size <= device_memory_size - device_memory_in_use;

    // A restored default pool is a size budget without an allocation. Allocate it on first use.
    if(success && size && !device_memory
       && device_memory_owner == rocblas_device_memory_ownership::rocblas_managed)
    {
        // cppcheck-suppress unreadVariable
        auto saved_device_id = push_device_id();

        if((hipMalloc)(&device_memory, device_memory_size) != hipSuccess)
        {
            // Leave the handle with no pool so the next request takes the growth path below
            device_memory      = nullptr;
            device_memory_size = 0;
            success            = false;
        }
        return success;
    }

    if(!success && device_memory_owner == rocblas_device_memory_ownership::rocblas_managed)
    {
        if(device_memory_in_use)
        {
            rocblas_cerr << "rocBLAS internal error: Cannot reallocate device memory while it is "
                            "already in use."
                         << std::endl;
            rocblas_abort();
        }

        // Temporarily change the thread's default device ID to the handle's device ID
        // cppcheck-suppress unreadVariable
        auto saved_device_id = push_device_id();

        device_memory_size = 0;

        //Add an additional device memory on top of default size.
        //This is to support kernels requiring large workspace with numerical checking enabled.
        size_t total_size = size + getDefaultDeviceMemorySize();

        if(!device_memory || (hipFree)(device_memory) == hipSuccess)
        {
            success = (hipMalloc)(&device_memory, total_size) == hipSuccess;
            if(success)
                device_memory_size = total_size;
            else
                device_memory = nullptr;
        }
    }
    return success;
}

rocblas_status _rocblas_handle::set_stream(hipStream_t new_stream)
{
    // If the stream is unchanged, return immediately
    if(new_stream == stream)
        return rocblas_status_success;

    //Verify if the new stream is in capture mode
    hipStreamCaptureStatus stream_status = hipStreamCaptureStatusNone;
    if(new_stream != 0)
    {
        bool status = hipStreamIsCapturing(new_stream, &stream_status) == hipSuccess;

        if(!status)
            return rocblas_status_invalid_value;
    }

    // Stream capture does not allow use of hipStreamQuery
    // If the current stream or new stream is in capture mode, skip use of hipStreamQuery()
    if((stream == 0 || !is_stream_in_capture_mode()) && stream_status == hipStreamCaptureStatusNone)
    {
        // The new stream must be valid
        if(new_stream != 0 && hipStreamQuery(new_stream) == hipErrorInvalidHandle)
            return rocblas_status_invalid_value;
    }

    /*
    if(stream_order_alloc)
    {
        // only if in stream_order_alloc can we release now as it will be async release
        // and we have to update our memory book keeping
        rocblas_status status = free_existing_device_memory(this);
        if(status != rocblas_status_success)
        {
            rocblas_cerr << "rocBLAS error during async freeing of allocated memory in handle "
                            "(stream order allocation)"
                         << std::endl;
            return status;
        }
    }*/

    stream = new_stream;
    return rocblas_status_success;
}

int _rocblas_handle::getActiveDevice()
{
    int deviceId;
    THROW_IF_HIP_ERROR(hipGetDevice(&deviceId));
    THROW_IF_HIP_ERROR(hipGetDeviceProperties(&device_properties, deviceId));
    return deviceId;
}

Processor _rocblas_handle::getActiveArch()
{
    // strip out xnack/ecc from name
    std::string deviceFullString(device_properties.gcnArchName);
    std::string deviceString = deviceFullString.substr(0, deviceFullString.find(":"));

    if(deviceString.find("gfx803") != std::string::npos)
    {
        return Processor::gfx803;
    }
    else if(deviceString.find("gfx900") != std::string::npos)
    {
        return Processor::gfx900;
    }
    else if(deviceString.find("gfx90c") != std::string::npos)
    {
        return Processor::gfx90c;
    }
    else if(deviceString.find("gfx906") != std::string::npos)
    {
        return Processor::gfx906;
    }
    else if(deviceString.find("gfx908") != std::string::npos)
    {
        return Processor::gfx908;
    }
    else if(deviceString.find("gfx90a") != std::string::npos)
    {
        return Processor::gfx90a;
    }
    else if(deviceString.find("gfx942") != std::string::npos)
    {
        return Processor::gfx942;
    }
    else if(deviceString.find("gfx950") != std::string::npos)
    {
        return Processor::gfx950;
    }
    else if(deviceString.find("gfx1010") != std::string::npos)
    {
        return Processor::gfx1010;
    }
    else if(deviceString.find("gfx1011") != std::string::npos)
    {
        return Processor::gfx1011;
    }
    else if(deviceString.find("gfx1012") != std::string::npos)
    {
        return Processor::gfx1012;
    }
    else if(deviceString.find("gfx1030") != std::string::npos)
    {
        return Processor::gfx1030;
    }
    else if(deviceString.find("gfx1031") != std::string::npos)
    {
        return Processor::gfx1031;
    }
    else if(deviceString.find("gfx1032") != std::string::npos)
    {
        return Processor::gfx1032;
    }
    else if(deviceString.find("gfx1033") != std::string::npos)
    {
        return Processor::gfx1033;
    }
    else if(deviceString.find("gfx1034") != std::string::npos)
    {
        return Processor::gfx1034;
    }
    else if(deviceString.find("gfx1035") != std::string::npos)
    {
        return Processor::gfx1035;
    }
    else if(deviceString.find("gfx1036") != std::string::npos)
    {
        return Processor::gfx1036;
    }
    else if(deviceString.find("gfx1100") != std::string::npos)
    {
        return Processor::gfx1100;
    }
    else if(deviceString.find("gfx1101") != std::string::npos)
    {
        return Processor::gfx1101;
    }
    else if(deviceString.find("gfx1102") != std::string::npos)
    {
        return Processor::gfx1102;
    }
    else if(deviceString.find("gfx1103") != std::string::npos)
    {
        return Processor::gfx1103;
    }
    else if(deviceString.find("gfx1150") != std::string::npos)
    {
        return Processor::gfx1150;
    }
    else if(deviceString.find("gfx1151") != std::string::npos)
    {
        return Processor::gfx1151;
    }
    else if(deviceString.find("gfx1152") != std::string::npos)
    {
        return Processor::gfx1152;
    }
    else if(deviceString.find("gfx1153") != std::string::npos)
    {
        return Processor::gfx1153;
    }
    else if(deviceString.find("gfx1170") != std::string::npos)
    {
        return Processor::gfx1170;
    }
    else if(deviceString.find("gfx1171") != std::string::npos)
    {
        return Processor::gfx1171;
    }
    else if(deviceString.find("gfx1200") != std::string::npos)
    {
        return Processor::gfx1200;
    }
    else if(deviceString.find("gfx1201") != std::string::npos)
    {
        return Processor::gfx1201;
    }
    else if(deviceString.find("gfx1250") != std::string::npos)
    {
        return Processor::gfx1250;
    }
    else if(deviceString.find("gfx1251") != std::string::npos)
    {
        return Processor::gfx1251;
    }
    return static_cast<Processor>(0);
}

/*******************************************************************************
 * Numeric_check initialization
 ******************************************************************************/
void _rocblas_handle::init_check_numerics()
{
    // set check_numerics from value of environment variable ROCBLAS_CHECK_NUMERICS
    const char* str_check_numerics_mode = read_env("ROCBLAS_CHECK_NUMERICS");
    if(str_check_numerics_mode)
    {
        check_numerics
            = static_cast<rocblas_check_numerics_mode>(strtol(str_check_numerics_mode, 0, 0));
    }
}

/*******************************************************************************
 * Set the external data packet pointer
 ******************************************************************************/
ROCBLAS_INTERNAL_EXPORT_NOINLINE rocblas_status
    rocblas_internal_set_data_ptr(rocblas_handle handle, std::shared_ptr<void>& data_ptr)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;
    handle->set_data_ptr(data_ptr);
    return rocblas_status_success;
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*******************************************************************************
 * Get the external data packet pointer
 ******************************************************************************/
ROCBLAS_INTERNAL_EXPORT_NOINLINE rocblas_status
    rocblas_internal_get_data_ptr(rocblas_handle handle, std::shared_ptr<void>& data_ptr)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;
    handle->get_data_ptr(data_ptr);
    return rocblas_status_success;
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*******************************************************************************
 * Get the handle cached const hipDeviceProp_t pointer
 ******************************************************************************/
ROCBLAS_INTERNAL_EXPORT_NOINLINE
const hipDeviceProp_t* rocblas_internal_get_device_prop(rocblas_handle handle)
try
{
    if(!handle)
        return nullptr;
    return &handle->device_properties;
}
catch(...)
{
    return nullptr;
}

/*******************************************************************************
 * start device memory size queries
 ******************************************************************************/
extern "C" rocblas_status rocblas_start_device_memory_size_query(rocblas_handle handle)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;
    if(handle->device_memory_size_query)
        return rocblas_status_size_query_mismatch;
    handle->device_memory_size_query = true;
    handle->device_memory_query_size = 0;
    return rocblas_status_success;
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*******************************************************************************
 * stop device memory size queries
 ******************************************************************************/
extern "C" rocblas_status rocblas_stop_device_memory_size_query(rocblas_handle handle, size_t* size)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;
    if(!handle->device_memory_size_query)
        return rocblas_status_size_query_mismatch;
    if(!size)
        return rocblas_status_invalid_pointer;
    *size                            = handle->device_memory_query_size;
    handle->device_memory_size_query = false;
    return rocblas_status_success;
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*******************************************************************************
 * Get the device memory size
 ******************************************************************************/
extern "C" rocblas_status rocblas_get_device_memory_size(rocblas_handle handle, size_t* size)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;
    if(!size)
        return rocblas_status_invalid_pointer;
    *size = handle->device_memory_size;
    return rocblas_status_success;
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*******************************************************************************
 * Free any allocated memory unless owned by user, and reset the handle to being
 * rocBLAS-managed
 ******************************************************************************/
static rocblas_status free_existing_device_memory(rocblas_handle handle)
{
    // Cannot change memory allocation when a device_malloc object is alive and
    // using device memory. This should never happen unless this function is
    // called from inside library code which borrows allocated device memory.
    if(handle->device_memory_in_use)
        return rocblas_status_internal_error;

    // Release any allocation detached earlier during stream capture (no-op while capturing)
    rocblas_status status = handle->release_deferred_device_memory();
    if(status != rocblas_status_success)
        return status;

    // Free existing device memory in handle, unless owned by user
    if(handle->device_memory
       && handle->device_memory_owner != rocblas_device_memory_ownership::user_owned)
    {
        if(handle->is_stream_in_capture_mode())
        {
            // hipFree/hipFreeAsync of memory allocated outside the capture is not permitted
            // while the stream is capturing. Detach it so a new workspace can be bound now,
            // and free it at the next change outside capture or in the destructor.
            if(handle->deferred_free_memory)
                return rocblas_status_internal_error;
            handle->deferred_free_memory = handle->device_memory;
        }
        else if(!handle->stream_order_alloc)
            RETURN_IF_HIP_ERROR((hipFree)(handle->device_memory));
        else
            RETURN_IF_HIP_ERROR((hipFreeAsync)(handle->device_memory, handle->stream));
    }

    // Clear the memory size and address, and set the memory to be rocBLAS-managed
    handle->device_memory_size  = 0;
    handle->device_memory       = nullptr;
    handle->device_memory_owner = rocblas_device_memory_ownership::rocblas_managed;

    return rocblas_status_success;
}

/*******************************************************************************
 * Free an allocation detached during stream capture. Stays deferred while the
 * stream is still capturing.
 ******************************************************************************/
rocblas_status _rocblas_handle::release_deferred_device_memory()
{
    if(!deferred_free_memory || is_stream_in_capture_mode())
        return rocblas_status_success;

    if(!stream_order_alloc)
        RETURN_IF_HIP_ERROR((hipFree)(deferred_free_memory));
    else
        RETURN_IF_HIP_ERROR((hipFreeAsync)(deferred_free_memory, stream));

    deferred_free_memory = nullptr;
    return rocblas_status_success;
}

/*******************************************************************************
 * Allocate the initial device-memory pool.
 *
 * Restore (for_new_handle == false): the pool is rocBLAS-managed at the
 * architecture default size. ROCBLAS_DEVICE_MEMORY_SIZE and the thread-local
 * size are ignored.
 *
 * New handle (for_new_handle == true): ROCBLAS_DEVICE_MEMORY_SIZE, when set,
 * wins. A positive value is user-managed; zero leaves the handle rocBLAS-managed
 * with no initial allocation. When the variable is unset, the one-shot
 * thread-local size is used if set, otherwise the architecture default. All
 * but a positive environment value are rocBLAS-managed.
 *
 * Caller has already released any previous allocation.
 ******************************************************************************/
static rocblas_status allocate_default_managed_device_memory(rocblas_handle handle,
                                                             bool           for_new_handle)
{
    const char* env  = for_new_handle ? read_env("ROCBLAS_DEVICE_MEMORY_SIZE") : nullptr;
    size_t      size = 0;
    if(env)
        size = strtoul(env, nullptr, 0);
    else if(for_new_handle && t_rocblas_device_malloc_default_memory_size)
    {
        size                                        = t_rocblas_device_malloc_default_memory_size;
        t_rocblas_device_malloc_default_memory_size = 0;
    }
    else
        size = static_cast<size_t>(handle->getDefaultDeviceMemorySize());

    if(env && size)
        handle->device_memory_owner = rocblas_device_memory_ownership::user_managed;
    else
        handle->device_memory_owner = rocblas_device_memory_ownership::rocblas_managed;

    // A restore only records the default size as the handle's budget. The allocation is made
    // by the first device_malloc that needs it (see _rocblas_handle::device_allocator), or
    // is not needed at all in stream-ordered mode, where each request allocates separately.
    // Frameworks such as PyTorch bind a workspace before each call and restore the default
    // afterwards with rocblas_set_workspace(handle, nullptr, 0). Allocating here would then
    // hipMalloc and hipFree the default pool around every call, and is not permitted while
    // the stream is capturing.
    if(!for_new_handle)
    {
        handle->device_memory_size = size;
        return rocblas_status_success;
    }

    if(!handle->stream_order_alloc)
    {
        if(!size)
            return rocblas_status_success;

        hipError_t hipStatus = (hipMalloc)(&handle->device_memory, size);
        if(hipStatus != hipSuccess)
        {
            handle->device_memory = nullptr;
            return rocblas_internal_convert_hip_to_rocblas_status(hipStatus);
        }
        handle->device_memory_size = size;
        return rocblas_status_success;
    }

    // Prime the pool, then keep only the size as the budget. Size 0 still primes, matching
    // a handle created with ROCBLAS_DEVICE_MEMORY_SIZE=0 and stream-ordered allocation.
    hipError_t hipStatus = (hipMallocAsync)(&handle->device_memory, size, handle->stream);
    if(hipStatus != hipSuccess)
    {
        handle->device_memory = nullptr;
        return rocblas_internal_convert_hip_to_rocblas_status(hipStatus);
    }

    // A fixed user-managed pool (ROCBLAS_DEVICE_MEMORY_SIZE > 0) is carved up by
    // device_allocator instead of allocating each request separately, so it must stay
    // allocated. Freeing it would leave a size with a null base address.
    if(handle->device_memory_owner == rocblas_device_memory_ownership::user_managed)
    {
        handle->device_memory_size = size;
        return rocblas_status_success;
    }

    // Keep the pointer until the free succeeds. If it fails, the allocation is still live and
    // the pointer is the only reference to it, so leave it for free_existing_device_memory()
    // and the destructor to retry. The size stays 0 so nothing allocates from it meanwhile.
    hipStatus = (hipFreeAsync)(handle->device_memory, handle->stream);
    if(hipStatus != hipSuccess)
        return rocblas_internal_convert_hip_to_rocblas_status(hipStatus);

    handle->device_memory      = nullptr;
    handle->device_memory_size = size;
    return rocblas_status_success;
}

/*******************************************************************************
 * Set the device memory size
 ******************************************************************************/
extern "C" rocblas_status rocblas_set_device_memory_size(rocblas_handle handle, size_t size)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;

    // Temporarily change the thread's default device ID to the handle's device ID
    auto saved_device_id = handle->push_device_id();

    // Free any allocated memory unless owned by user, and set device memory to
    // the default of being rocBLAS-managed
    rocblas_status status = free_existing_device_memory(handle);
    if(status != rocblas_status_success)
        return status;

    // A zero specified size returns the handle to rocBLAS-managed memory and
    // restores the default allocation a new handle receives.
    if(!size)
        return allocate_default_managed_device_memory(handle, false);

    // Allocate size rounded up to MIN_CHUNK_SIZE
    size = roundup_device_memory_size(size);

    hipError_t hipStatus;
    if(!handle->stream_order_alloc)
        hipStatus = (hipMalloc)(&handle->device_memory, size);
    else
        hipStatus = (hipMallocAsync)(&handle->device_memory, size, handle->stream);

    if(hipStatus != hipSuccess)
    {
        // If allocation fails, nullify device memory address and return error
        // Leave the memory under rocBLAS management for future calls
        handle->device_memory = nullptr;
        return rocblas_internal_convert_hip_to_rocblas_status(hipStatus);
    }
    else
    {
        // If allocation succeeds, set size, mark it under user-management, and return success
        handle->device_memory_size  = size;
        handle->device_memory_owner = rocblas_device_memory_ownership::user_managed;
        return rocblas_status_success;
    }
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*******************************************************************************
 * Set the device memory workspace
 ******************************************************************************/
extern "C" rocblas_status rocblas_set_workspace(rocblas_handle handle, void* addr, size_t size)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;

    // Temporarily change the thread's default device ID to the handle's device ID
    auto saved_device_id = handle->push_device_id();

    // Free any allocated memory unless owned by user, and set device memory to
    // the default of being rocBLAS-managed
    rocblas_status status = free_existing_device_memory(handle);
    if(status != rocblas_status_success)
        return status;

    // For nonzero size and non-nullptr address, mark device memory as user-owned,
    // with a specific size and address. A null address or zero size returns the
    // handle to rocBLAS-managed memory and restores the default allocation.
    if(size && addr)
    {
        handle->device_memory_owner = rocblas_device_memory_ownership::user_owned;
        handle->device_memory_size  = size;
        handle->device_memory       = addr;
        return rocblas_status_success;
    }

    return allocate_default_managed_device_memory(handle, false);
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*******************************************************************************
 * Returns whether device memory is rocblas-managed
 ******************************************************************************/
extern "C" bool rocblas_is_managing_device_memory(rocblas_handle handle)
{
    return handle
           && handle->device_memory_owner == rocblas_device_memory_ownership::rocblas_managed;
}

/*******************************************************************************
 * Returns whether device memory is user-managed
 ******************************************************************************/
extern "C" bool rocblas_is_user_managing_device_memory(rocblas_handle handle)
{
    return handle && handle->device_memory_owner == rocblas_device_memory_ownership::user_managed;
}

/* \brief
   \details
   Returns true if the handle is in device memory size query mode.
   @param[in]
   handle           rocblas handle
 ******************************************************************************/
extern "C" bool rocblas_is_device_memory_size_query(rocblas_handle handle)
{
    return handle && handle->is_device_memory_size_query();
}

// Helper function to round up sizes and compute total size
static inline size_t va_total_device_memory_size(size_t count, va_list ap)
{
    size_t total = 0;
    while(count--)
        total += roundup_device_memory_size(va_arg(ap, size_t));
    return total;
}

/* \brief
   \details
   Sets the optimal device memory size during a query
   Returns rocblas_status_size_increased if the maximum size was increased,
   rocblas_status_size_unchanged if the maximum size was unchanged, or
   rocblas_status_size_query_mismatch if the handle is not in query mode.
   @param[in]
   handle           rocblas handle
   count            number of sizes
   ...              sizes needed for optimal execution of the current kernel
 ******************************************************************************/
extern "C" rocblas_status
    rocblas_set_optimal_device_memory_size_impl(rocblas_handle handle, size_t count, ...)
{
    if(!handle)
        return rocblas_status_invalid_handle;
    va_list ap;
    va_start(ap, count);
    size_t total = va_total_device_memory_size(count, ap);
    va_end(ap);
    return handle->set_optimal_device_memory_size(total);
}

/*! \brief
    \details
    Borrows size bytes from the device memory allocated in handle.
    Returns rocblas_status_invalid_handle if handle is nullptr; rocblas_status_invalid_pointer if res is nullptr; otherwise rocblas_status_success
    @param[in]
    handle          rocblas handle
    count           number of sizes
    ...             sizes to allocate
    @param[out]
    res             pointer to pointer to struct rocblas_device_malloc_base
 ******************************************************************************/
extern "C" rocblas_status rocblas_device_malloc_alloc(rocblas_handle               handle,
                                                      rocblas_device_malloc_base** res,
                                                      size_t                       count,
                                                      ...)
try
{
    if(!handle)
        return rocblas_status_invalid_handle;
    if(!res)
        return rocblas_status_invalid_pointer;
    if(!count)
        return rocblas_status_invalid_size;

    *res = nullptr; // in case of exception

    // Compute the total of the rounded up sizes
    va_list ap;
    va_start(ap, count);
    size_t total = va_total_device_memory_size(count, ap);
    va_end(ap);

    // Borrow allocated memory from the handle
    auto mem = handle->device_malloc_count(count, total);

    // If unsuccessful
    if(!mem)
        return rocblas_status_memory_error;

    // Get the base of the allocated pointers
    char* addr = static_cast<char*>(mem[0]);

    // Compute each pointer based on offsets
    va_start(ap, count);
    for(size_t i = 0; i < count; ++i)
    {
        size_t size = roundup_device_memory_size(va_arg(ap, size_t));
        mem[i]      = size ? addr : nullptr;
        addr += size;
    }
    va_end(ap);

    // Move it to the heap
    *res = new auto(std::move(mem));

    return rocblas_status_success;
}
catch(...)
{
    return exception_to_rocblas_status();
}

/*! \brief
    \details
    Tells whether an allocation succeeded
    @param[in]
    ptr             pointer to struct rocblas_device_malloc_base
 ******************************************************************************/
extern "C" bool rocblas_device_malloc_success(rocblas_device_malloc_base* ptr)
{
    using _device_malloc = decltype(rocblas_handle {} -> device_malloc(0));
    return ptr && *static_cast<_device_malloc*>(ptr);
}

/*! \brief
    \details
    Converts rocblas_device_malloc() to a pointer if it only has one pointer.
    Retuns rocblas_status_invalid_pointer if ptr or res is nullptr, there is more than one pointer, or the underyling object is not from rocblas_device_malloc(); rocblas_status_success otherwise
    @param[in]
    ptr             pointer to struct rocblas_device_malloc_base
    @param[out]
    res             pointer to pointer to void
*/
extern "C" rocblas_status rocblas_device_malloc_ptr(rocblas_device_malloc_base* ptr, void** res)
try
{
    using _device_malloc = decltype(rocblas_handle {} -> device_malloc(0));
    if(!ptr || !res)
        return rocblas_status_invalid_pointer;
    *res = static_cast<void*>(*static_cast<_device_malloc*>(ptr));
    return rocblas_status_success;
}
catch(...)
{
    return rocblas_status_invalid_pointer;
}

/*! \brief
    \details
    Gets a pointer to device memory allocated by rocblas_device_malloc().
    Returns rocblas_status_invalid_pointer if ptr or res is nullptr or the underyling object is not from rocblas_device_malloc(); rocblas_status_success otherwise
    @param[in]
    ptr             pointer to struct rocblas_device_malloc_base
    index           index of the pointer to get
    @param[out]
    res             pointer to pointer to void
*/
extern "C" rocblas_status
    rocblas_device_malloc_get(rocblas_device_malloc_base* ptr, size_t index, void** res)
try
{
    using _device_malloc = decltype(rocblas_handle {} -> device_malloc(0));
    if(!ptr || !res)
        return rocblas_status_invalid_pointer;
    *res = (*static_cast<_device_malloc*>(ptr))[index];
    return rocblas_status_success;
}
catch(...)
{
    return rocblas_status_invalid_pointer;
}

/*! \brief
    \details
    Frees memory borrowed from the device memory allocated in handle.
    @param[in]
    ptr             pointer to struct rocblas_device_malloc_base
*/
extern "C" rocblas_status rocblas_device_malloc_free(rocblas_device_malloc_base* ptr)
{
    using _device_malloc = decltype(rocblas_handle {} -> device_malloc(0));
    delete static_cast<_device_malloc*>(ptr);
    return rocblas_status_success;
}

/**
 *  @brief Logging function
 *
 *  @details
 *  open_log_stream Return a stream opened for logging.
 *                  If the environment variable with name environment_variable_name
 *                  is set, then it indicates the name of the file to be opened.
 *                  If the environment variable with name environment_variable_name
 *                  is not set, and the environment variable ROCBLAS_LOG_PATH is set,
 *                  then ROCBLAS_LOG_PATH indicates the name of the file to open.
 *                  Otherwise open the stream to stderr.
 *
 *  @param[in]
 *  environment_variable_name   const char*
 *                              Name of environment variable that contains
 *                              the full logfile path.
 */

static auto open_log_stream(const char* environment_variable_name)
{
    const char* logfile;
    logfile = read_env(environment_variable_name);
    if(!logfile)
        logfile = read_env("ROCBLAS_LOG_PATH");
    return logfile ? std::make_unique<rocblas_internal_ostream>(logfile)
                   : std::make_unique<rocblas_internal_ostream>(STDERR_FILENO);
}

/*******************************************************************************
 * Logging initialization
 ******************************************************************************/
void _rocblas_handle::init_logging()
{
    // set layer_mode from value of environment variable ROCBLAS_LAYER
    const char* str_layer_mode = read_env("ROCBLAS_LAYER");
    if(str_layer_mode)
    {
        layer_mode = static_cast<rocblas_layer_mode>(strtol(str_layer_mode, 0, 0));

        // open log_trace file
        if(layer_mode
           & (rocblas_layer_mode_log_trace | rocblas_layer_mode_log_internal
              | rocblas_layer_mode_log_kernel_select))
            log_trace_os = open_log_stream("ROCBLAS_LOG_TRACE_PATH");

        // open log_bench file
        if(layer_mode & rocblas_layer_mode_log_bench)
            log_bench_os = open_log_stream("ROCBLAS_LOG_BENCH_PATH");

        // open log_profile file
        if(layer_mode & rocblas_layer_mode_log_profile)
            log_profile_os = open_log_stream("ROCBLAS_LOG_PROFILE_PATH");
    }
}

/*******************************************************************************
 * Solution fitness query, for internal testing only
 ******************************************************************************/
extern "C" rocblas_status rocblas_set_solution_fitness_query(rocblas_handle handle, double* fitness)
{
    if(!handle)
        return rocblas_status_invalid_handle;
    handle->solution_fitness_query = fitness;
    if(fitness)
        *fitness = std::numeric_limits<double>::lowest();
    return rocblas_status_success;
}

/*******************************************************************************
 * Choose performance metric used to select solution
 ******************************************************************************/
extern "C" rocblas_status rocblas_set_performance_metric(rocblas_handle             handle,
                                                         rocblas_performance_metric metric)
{
    if(!handle)
        return rocblas_status_invalid_handle;

    handle->performance_metric = metric;
    return rocblas_status_success;
}

extern "C" rocblas_status rocblas_get_performance_metric(rocblas_handle              handle,
                                                         rocblas_performance_metric* metric)
{
    if(!handle)
        return rocblas_status_invalid_handle;
    if(metric)
    {
        *metric = handle->performance_metric;
        return rocblas_status_success;
    }
    else
        return rocblas_status_invalid_pointer;
}
