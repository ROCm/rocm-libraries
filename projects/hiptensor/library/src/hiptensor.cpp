/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hiptensor/hiptensor.h>

#include "api_boundary.hpp"
#include "backends/common/registry.hpp"
#include "data_types.hpp"
#include "hiptensor_options.hpp"
#include "logger.hpp"
#include "plancache_autotune.hpp"
#include "util.hpp"

#if HIPTENSOR_ENABLE_COVERAGE
extern "C" {
uint64_t    __llvm_profile_get_size_for_buffer(void);
int         __llvm_profile_write_buffer(char* buffer);
const char* __llvm_profile_get_filename(void);
void        __llvm_profile_set_dumped(void);
int         __llvm_profile_register_write_file_atexit(void);
int         __llvm_profile_is_continuous_mode_enabled(void);
}

namespace
{
    // The profile runtime linked into libhiptensor.so writes the host profile at exit and then
    // collects device counters by looking up a per-TU device symbol. Some CK instance TUs get
    // that symbol without its CUID suffix (ROCm 10.1 compiler), so HIP aborts the lookup and
    // the process crashes at exit. This writes only the host profile, before the runtime does,
    // and marks it written so the runtime skips its own write.
    //
    // The profile is appended to the file. Without %m in LLVM_PROFILE_FILE, the runtime does the
    // same: it emptied the file when the process started, and an instrumented executable
    // appends its own profile to it. With %m, the runtime would merge the profile into the one
    // the file holds; appended, both are kept, and llvm-profdata adds up the profiles of a file.
    void writeHostProfile()
    {
        // In continuous mode the counters are in the file already: the runtime writes nothing.
        if(__llvm_profile_is_continuous_mode_enabled())
        {
            return;
        }

        std::vector<char> buffer(__llvm_profile_get_size_for_buffer());
        if(__llvm_profile_write_buffer(buffer.data()) == 0)
        {
            if(FILE* file = std::fopen(__llvm_profile_get_filename(), "ab"))
            {
                // Unbuffered, the profile is one write: processes that share the file each
                // append a whole profile.
                std::setvbuf(file, nullptr, _IONBF, 0);
                std::fwrite(buffer.data(), 1, buffer.size(), file);
                std::fclose(file);
            }
        }
        __llvm_profile_set_dumped();
    }

    // Runs when the library is loaded, before its static objects are constructed (101 is the
    // first priority open to user code), so that writeHostProfile runs after their destructors
    // and the profile includes them. Exit handlers run in reverse order of registration: the
    // runtime's write is registered first so that writeHostProfile runs before it.
    __attribute__((constructor(101))) void registerHostProfileWrite()
    {
        __llvm_profile_register_write_file_atexit();
        std::atexit(writeHostProfile);
    }
}
#endif

// The elementwise kernels walk a single index space defined by the output, so an input may only
// carry modes that the output also carries. Carrying fewer is allowed: the input is broadcast
// along every output mode it lacks. Three things are rejected here:
//  - a mode that appears in an input but not in the output, which would have to be reduced away
//    rather than broadcast;
//  - a mode repeated within one tensor, which leaves no unambiguous way to align that tensor to
//    the output's mode order;
//  - a mode shared with the output but with a different extent, which would send the walk over
//    the output's index space past the end of the input.
static hiptensorStatus_t checkElementwiseModes(char const*                     apiFuncName,
                                               std::vector<int32_t> const&     inModes,
                                               std::vector<std::size_t> const& inLengths,
                                               char const*                     inName,
                                               std::vector<int32_t> const&     outModes,
                                               std::vector<std::size_t> const& outLengths,
                                               char const*                     outName)
{
    auto& logger = *hiptensor::Logger::instance();
    char  msg[256];

    for(auto const& [modes, name] : {std::pair{&inModes, inName}, std::pair{&outModes, outName}})
    {
        auto seen = std::set<int32_t>();
        for(auto mode : *modes)
        {
            if(!seen.insert(mode).second)
            {
                snprintf(msg,
                         sizeof(msg),
                         "Elementwise operation where mode %s is repeated within %s is not "
                         "supported",
                         hiptensor::modeName(mode).c_str(),
                         name);
                logger.logError(apiFuncName, msg);
                return HIPTENSOR_STATUS_NOT_SUPPORTED;
            }
        }
    }

    for(std::size_t i = 0; i < inModes.size(); i++)
    {
        auto outMode = std::find(outModes.cbegin(), outModes.cend(), inModes[i]);
        if(outMode == outModes.cend())
        {
            snprintf(msg,
                     sizeof(msg),
                     "Elementwise operation where %s carries mode %s that %s does not carry "
                     "is not supported",
                     inName,
                     hiptensor::modeName(inModes[i]).c_str(),
                     outName);
            logger.logError(apiFuncName, msg);
            return HIPTENSOR_STATUS_NOT_SUPPORTED;
        }

        auto outExtent = outLengths[std::distance(outModes.cbegin(), outMode)];
        if(inLengths[i] != outExtent)
        {
            snprintf(msg,
                     sizeof(msg),
                     "Mode %s has extent %zu in %s but extent %zu in %s",
                     hiptensor::modeName(inModes[i]).c_str(),
                     inLengths[i],
                     inName,
                     outExtent,
                     outName);
            logger.logError(apiFuncName, msg);
            return HIPTENSOR_STATUS_INVALID_VALUE;
        }
    }

    return HIPTENSOR_STATUS_SUCCESS;
}

// A reduction computes D = alpha * reduce(opA(A)) + beta * opC(C), reducing the modes of A that C
// does not carry. Rejected here:
//  - D with a data type, extents, strides or modes other than C's
//    (HIPTENSOR_STATUS_NOT_SUPPORTED);
//  - a mode repeated within A or C, which leaves no unambiguous way to align C to A
//    (HIPTENSOR_STATUS_NOT_SUPPORTED);
//  - a mode of C that A does not carry, which would have to be broadcast rather than reduced
//    (HIPTENSOR_STATUS_NOT_SUPPORTED);
//  - a mode of C whose extent differs from its extent in A (HIPTENSOR_STATUS_INVALID_VALUE).
static hiptensorStatus_t checkReductionModes(char const*                      apiFuncName,
                                             hiptensorTensorDescriptor const& descA,
                                             std::vector<int32_t> const&      modeA,
                                             hiptensorTensorDescriptor const& descC,
                                             std::vector<int32_t> const&      modeC,
                                             hiptensorTensorDescriptor const& descD,
                                             std::vector<int32_t> const&      modeD)
{
    auto& logger = *hiptensor::Logger::instance();
    char  msg[256];

    // The alignment requirements of C and D may differ.
    auto const sameLayoutCD = descC.mType == descD.mType && descC.mLengths == descD.mLengths
                              && descC.mStrides == descD.mStrides;
    if(!sameLayoutCD || modeC != modeD)
    {
        snprintf(msg,
                 sizeof(msg),
                 "Reduction where D has a data type, extents, strides or modes other than C's is "
                 "not supported (%s)",
                 hiptensorGetErrorString(HIPTENSOR_STATUS_NOT_SUPPORTED));
        logger.logError(apiFuncName, msg);
        return HIPTENSOR_STATUS_NOT_SUPPORTED;
    }

    for(auto const& [modes, name] : {std::pair{&modeA, "A"}, std::pair{&modeC, "C"}})
    {
        auto seen = std::set<int32_t>();
        for(auto mode : *modes)
        {
            if(!seen.insert(mode).second)
            {
                snprintf(msg,
                         sizeof(msg),
                         "Reduction where mode %s is repeated within %s is not supported",
                         hiptensor::modeName(mode).c_str(),
                         name);
                logger.logError(apiFuncName, msg);
                return HIPTENSOR_STATUS_NOT_SUPPORTED;
            }
        }
    }

    for(std::size_t i = 0; i < modeC.size(); i++)
    {
        auto modeInA = std::find(modeA.cbegin(), modeA.cend(), modeC[i]);
        if(modeInA == modeA.cend())
        {
            snprintf(msg,
                     sizeof(msg),
                     "Reduction where C and D carry mode %s that A does not carry is not "
                     "supported",
                     hiptensor::modeName(modeC[i]).c_str());
            logger.logError(apiFuncName, msg);
            return HIPTENSOR_STATUS_NOT_SUPPORTED;
        }

        auto const extentA = descA.mLengths[std::distance(modeA.cbegin(), modeInA)];
        if(descC.mLengths[i] != extentA)
        {
            snprintf(msg,
                     sizeof(msg),
                     "Mode %s has extent %zu in A but extent %zu in C and D",
                     hiptensor::modeName(modeC[i]).c_str(),
                     extentA,
                     descC.mLengths[i]);
            logger.logError(apiFuncName, msg);
            return HIPTENSOR_STATUS_INVALID_VALUE;
        }
    }

    return HIPTENSOR_STATUS_SUCCESS;
}

hiptensorStatus_t hiptensorCreate(hiptensorHandle_t* handle)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API access
    char msg[384];
    snprintf(
        msg, sizeof(msg), "handle=0x%0*llX", 2 * (int)sizeof(void*), (unsigned long long)handle);
    logger->logAPITrace("hiptensorCreate", msg);

    if(handle == nullptr)
    {
        auto errorCode = HIPTENSOR_STATUS_INVALID_VALUE;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization Error : handle = nullptr (%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }

    *handle = nullptr;

    auto newHandle = std::unique_ptr<hiptensorHandle>(new(std::nothrow) hiptensorHandle);
    if(newHandle == nullptr)
    {
        auto errorCode = HIPTENSOR_STATUS_ALLOC_FAILED;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization Error : cannot allocate handle (%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }

    auto hip_status = hipInit(0);
    if(hip_status != hipSuccess)
    {
        hiptensor::clearHipError();
    }

    if(hip_status == hipErrorInvalidDevice)
    {
        auto errorCode = HIPTENSOR_STATUS_HIP_ERROR;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization error: invalid device (%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }
    else if(hip_status == hipErrorInvalidValue)
    {
        auto errorCode = HIPTENSOR_STATUS_INVALID_VALUE;
        snprintf(
            msg, sizeof(msg), "Initialization error: (%s)", hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }
    else if(hip_status != hipSuccess)
    {
        auto errorCode = HIPTENSOR_STATUS_HIP_ERROR;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization error: hipInit failed: %s (%s)",
                 hipGetErrorString(hip_status),
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }

    // The handle is bound to the device that is current on the calling thread.
    hipDevice_t deviceId = -1;
    hip_status           = hipGetDevice(&deviceId);
    if(hip_status == hipSuccess)
    {
        hip_status = newHandle->initDevice(deviceId);
    }

    if(hip_status != hipSuccess)
    {
        hiptensor::clearHipError();
        auto errorCode = HIPTENSOR_STATUS_HIP_ERROR;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization error: cannot query current device: %s (%s)",
                 hipGetErrorString(hip_status),
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }

    auto device = newHandle->getDevice();
    if(device.getGcnArch() == hiptensor::HipDevice::hipGcnArch_t::UNSUPPORTED_ARCH)
    {
        auto errorCode = HIPTENSOR_STATUS_ARCH_MISMATCH;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization error: device %d has unsupported architecture %s (%s)",
                 (int)deviceId,
                 device.getProperties().gcnArchName,
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }
    else if(device.warpSize() == hiptensor::HipDevice::hipWarpSize_t::UNSUPPORTED_WARP_SIZE)
    {
        auto errorCode = HIPTENSOR_STATUS_ARCH_MISMATCH;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization error: device %d has unsupported warp size %d (%s)",
                 (int)deviceId,
                 device.getProperties().warpSize,
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreate", msg);
        return errorCode;
    }

    if(hiptensor::checkEnvironmentVariableEnabled("HIPTENSOR_DISABLE_PLAN_CACHE"))
    {
        snprintf(msg, sizeof(msg), "Plan Cache is disabled.");
        logger->logAPITrace("hiptensorCreate", msg);
    }
    else
    {
        newHandle->setPlanCache(std::make_unique<hiptensor::PlanCache>(
            device.getArchName(), static_cast<uint32_t>(device.getCuCount())));
        snprintf(msg, sizeof(msg), "Plan Cache is enabled.");
        logger->logAPITrace("hiptensorCreate", msg);
    }

    // hiptensorDestroy uses the autotune manager. Create it before returning the handle: a
    // static object that owns the handle then finishes construction after the manager, so it
    // is destroyed before the manager at exit.
    hiptensor::PlancacheAutotuneMgr::instance();

    *handle = newHandle.release();
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreate");
}

hiptensorStatus_t hiptensorDestroy(hiptensorHandle_t handle)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API access
    char msg[128];
    snprintf(
        msg, sizeof(msg), "handle=0x%0*llX", 2 * (int)sizeof(void*), (unsigned long long)handle);
    logger->logAPITrace("hiptensorDestroy", msg);

    if(handle != nullptr)
    {
        hiptensor::PlancacheAutotuneMgr::instance()->releasePlanCache(handle->getPlanCache());
    }
    delete handle;

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorDestroy");
}

// Logs that the argument `name` of `apiFuncName` is null and returns `errorCode`.
static hiptensorStatus_t
    nullArgumentError(char const* apiFuncName, char const* name, hiptensorStatus_t errorCode)
{
    char msg[256];
    snprintf(msg,
             sizeof(msg),
             "Initialization Error : %s = nullptr (%s)",
             name,
             hiptensorGetErrorString(errorCode));
    hiptensor::Logger::instance()->logError(apiFuncName, msg);
    return errorCode;
}

hiptensorStatus_t hiptensorHandleResizePlanCache(hiptensorHandle_t handle,
                                                 const uint32_t    numEntries)
try
{
    if(handle == nullptr)
        return nullArgumentError(
            "hiptensorHandleResizePlanCache", "handle", HIPTENSOR_STATUS_NOT_INITIALIZED);

    if(numEntries < 1u)
        return HIPTENSOR_STATUS_INVALID_VALUE;

    if(handle->getPlanCache() == nullptr)
        return HIPTENSOR_STATUS_SUCCESS;

    handle->getPlanCache()->resize(numEntries);

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorHandleResizePlanCache");
}

hiptensorStatus_t hiptensorHandleWritePlanCacheToFile(const hiptensorHandle_t handle,
                                                      const char              fileName[])
try
{
    constexpr auto apiFuncName = "hiptensorHandleWritePlanCacheToFile";
    if(handle == nullptr)
        return nullArgumentError(apiFuncName, "handle", HIPTENSOR_STATUS_NOT_INITIALIZED);
    if(fileName == nullptr)
        return nullArgumentError(apiFuncName, "fileName", HIPTENSOR_STATUS_INVALID_VALUE);

    if(handle->getPlanCache() == nullptr)
        return HIPTENSOR_STATUS_SUCCESS;

    return handle->getPlanCache()->writeFile(fileName);
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorHandleWritePlanCacheToFile");
}

hiptensorStatus_t hiptensorHandleReadPlanCacheFromFile(hiptensorHandle_t handle,
                                                       const char        fileName[],
                                                       uint32_t*         numCachelinesRead)
try
{
    constexpr auto apiFuncName = "hiptensorHandleReadPlanCacheFromFile";
    if(handle == nullptr)
        return nullArgumentError(apiFuncName, "handle", HIPTENSOR_STATUS_NOT_INITIALIZED);
    if(fileName == nullptr)
        return nullArgumentError(apiFuncName, "fileName", HIPTENSOR_STATUS_INVALID_VALUE);
    if(numCachelinesRead == nullptr)
        return nullArgumentError(apiFuncName, "numCachelinesRead", HIPTENSOR_STATUS_INVALID_VALUE);

    // With the plan cache disabled there is nothing to read into.
    if(handle->getPlanCache() == nullptr)
    {
        *numCachelinesRead = 0;
        return HIPTENSOR_STATUS_SUCCESS;
    }

    return handle->getPlanCache()->readFile(fileName, *numCachelinesRead);
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorHandleReadPlanCacheFromFile");
}

// The kernel cache belongs to the backend that keeps one. Without such a backend there is
// nothing to write or read, and both calls succeed without touching the file.
hiptensorStatus_t hiptensorWriteKernelCacheToFile(const hiptensorHandle_t handle,
                                                  const char              fileName[])
try
{
    if(handle == nullptr)
    {
        return HIPTENSOR_STATUS_NOT_INITIALIZED;
    }
    if(fileName == nullptr)
    {
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }
    return hiptensor::backend::writeKernelCache(handle, fileName);
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorWriteKernelCacheToFile");
}

hiptensorStatus_t hiptensorReadKernelCacheFromFile(hiptensorHandle_t handle, const char fileName[])
try
{
    if(handle == nullptr)
    {
        return HIPTENSOR_STATUS_NOT_INITIALIZED;
    }
    if(fileName == nullptr)
    {
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }
    return hiptensor::backend::readKernelCache(handle, fileName);
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorReadKernelCacheFromFile");
}

hiptensorStatus_t hiptensorCreateTensorDescriptor(const hiptensorHandle_t      handle,
                                                  hiptensorTensorDescriptor_t* desc,
                                                  const uint32_t               numModes,
                                                  const int64_t                lens[],
                                                  const int64_t                strides[],
                                                  hiptensorDataType_t          dataType,
                                                  uint32_t                     alignmentRequirement)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API access
    char msg[256];
    snprintf(msg,
             sizeof(msg),
             "handle=0x%0*llX, numModes=0x%02X, lens=0x%llX, strides=0x%llX,"
             "dataType=0x%02X, alignmentRequirement=0x%02X",
             2 * (int)sizeof(void*),
             (unsigned long long)handle,
             (unsigned int)numModes,
             (unsigned long long)lens,
             (unsigned long long)strides,
             (unsigned int)dataType,
             (unsigned int)alignmentRequirement);
    logger->logAPITrace("hiptensorCreateTensorDescriptor", msg);

    if(handle == nullptr || desc == nullptr)
    {
        auto errorCode = HIPTENSOR_STATUS_NOT_INITIALIZED;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization Error : %s = nullptr (%s)",
                 handle == nullptr ? "handle" : "tensor descriptor",
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorCreateTensorDescriptor", msg);
        return errorCode;
    }

    if((lens == nullptr && strides != nullptr)
       || ((dataType != HIPTENSOR_R_16F) && (dataType != HIPTENSOR_R_16BF)
           && (dataType != HIPTENSOR_R_32F) && (dataType != HIPTENSOR_R_64F)
           && (dataType != HIPTENSOR_C_32F) && (dataType != HIPTENSOR_C_64F)))
    {
        auto errorCode = HIPTENSOR_STATUS_INVALID_VALUE;
        if(lens == nullptr && strides != nullptr)
        {
            snprintf(msg,
                     sizeof(msg),
                     "Tensor Initialization Error : lens = nullptr and strides != nullptr (%s)",
                     hiptensorGetErrorString(errorCode));
        }
        else
        {
            snprintf(msg,
                     sizeof(msg),
                     "Tensor Initialization Error : datatype should be float or double (%s)",
                     hiptensorGetErrorString(errorCode));
        }
        logger->logError("hiptensorCreateTensorDescriptor", msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    // Every mode needs a positive extent. Strides are kept as unsigned element offsets, so a
    // negative stride cannot be represented.
    if(numModes > 0 && lens == nullptr)
    {
        snprintf(msg,
                 sizeof(msg),
                 "Tensor Initialization Error : numModes = %u but lens = nullptr (%s)",
                 (unsigned int)numModes,
                 hiptensorGetErrorString(HIPTENSOR_STATUS_INVALID_VALUE));
        logger->logError("hiptensorCreateTensorDescriptor", msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }
    for(uint32_t i = 0; i < numModes; i++)
    {
        if(lens[i] <= 0)
        {
            snprintf(msg,
                     sizeof(msg),
                     "Tensor Initialization Error : lens[%u] = %lld, extents must be positive (%s)",
                     (unsigned int)i,
                     (long long)lens[i],
                     hiptensorGetErrorString(HIPTENSOR_STATUS_INVALID_VALUE));
            logger->logError("hiptensorCreateTensorDescriptor", msg);
            return HIPTENSOR_STATUS_INVALID_VALUE;
        }
        if(strides != nullptr && strides[i] < 0)
        {
            snprintf(msg,
                     sizeof(msg),
                     "Tensor Initialization Error : strides[%u] = %lld, negative strides are not "
                     "supported (%s)",
                     (unsigned int)i,
                     (long long)strides[i],
                     hiptensorGetErrorString(HIPTENSOR_STATUS_NOT_SUPPORTED));
            logger->logError("hiptensorCreateTensorDescriptor", msg);
            return HIPTENSOR_STATUS_NOT_SUPPORTED;
        }
    }

    if(dataType == HIPTENSOR_R_64F && !handle->getDevice().supportsF64())
    {
        return HIPTENSOR_STATUS_ARCH_MISMATCH;
    }

    auto descGuard = hiptensor::OutputGuard(desc, new hiptensorTensorDescriptor());

    if(strides)
    {
        // Construct with both given lengths and strides
        **desc = {dataType,
                  std::vector<std::size_t>(lens, lens + numModes),
                  std::vector<std::size_t>(strides, strides + numModes),
                  alignmentRequirement};
    }
    else
    {
        // Re-construct strides from lengths, assuming packed.
        if(numModes > 0)
        {
            using hiptensor::HiptensorOptions;
            auto& options = HiptensorOptions::instance();

            auto                     lensVector = std::vector<std::size_t>(lens, lens + numModes);
            std::vector<std::size_t> stridesVector
                = hiptensor::stridesFromLengths(lensVector, options->isColMajorStrides());
            **desc = {dataType, lensVector, stridesVector, alignmentRequirement};
        }
        else
        {
            **desc = {dataType,
                      std::vector<std::size_t>(),
                      std::vector<std::size_t>(),
                      alignmentRequirement};
        }
    }

    descGuard.commit();
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreateTensorDescriptor");
}

hiptensorStatus_t hiptensorDestroyTensorDescriptor(hiptensorTensorDescriptor_t desc)
{
    delete desc;
    return HIPTENSOR_STATUS_SUCCESS;
}

hiptensorStatus_t hiptensorDestroyOperationDescriptor(hiptensorOperationDescriptor_t desc)
{
    delete desc;
    return HIPTENSOR_STATUS_SUCCESS;
}

// Checks the handle and the object whose attribute is accessed.
static hiptensorStatus_t checkAttributeObject(char const*             apiFuncName,
                                              const hiptensorHandle_t handle,
                                              void const*             object,
                                              char const*             objectName)
{
    if(handle != nullptr && object != nullptr)
    {
        return HIPTENSOR_STATUS_SUCCESS;
    }

    auto errorCode = HIPTENSOR_STATUS_NOT_INITIALIZED;
    char msg[256];
    snprintf(msg,
             sizeof(msg),
             "Initialization Error : %s = nullptr (%s)",
             handle == nullptr ? "handle" : objectName,
             hiptensorGetErrorString(errorCode));
    hiptensor::Logger::instance()->logError(apiFuncName, msg);
    return errorCode;
}

// Checks the buffer of an attribute accessor: it must not be null, and its size must be the
// size of the attribute's value.
static hiptensorStatus_t checkAttributeBuffer(
    char const* apiFuncName, int attr, void const* buf, size_t sizeInBytes, size_t expectedSize)
{
    char msg[256];
    if(buf == nullptr)
    {
        snprintf(msg, sizeof(msg), "Attribute %d: buf = nullptr", attr);
        hiptensor::Logger::instance()->logError(apiFuncName, msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    if(sizeInBytes != expectedSize)
    {
        snprintf(msg,
                 sizeof(msg),
                 "Attribute %d: sizeInBytes is %zu but must be %zu",
                 attr,
                 sizeInBytes,
                 expectedSize);
        hiptensor::Logger::instance()->logError(apiFuncName, msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    return HIPTENSOR_STATUS_SUCCESS;
}

// The storage of an operation descriptor attribute and its size in bytes: one value for the
// scalar attributes, one uint32_t per mode of the output tensor for PADDING_LEFT and
// PADDING_RIGHT, and one element of the output tensor's data type for PADDING_VALUE. Empty for
// an unknown attribute.
static std::optional<std::pair<void*, size_t>>
    operationDescriptorAttribute(hiptensorOperationDescriptor_t          desc,
                                 hiptensorOperationDescriptorAttribute_t attr)
{
    switch(attr)
    {
    case HIPTENSOR_OPERATION_DESCRIPTOR_TAG:
        return std::pair{static_cast<void*>(&desc->mTag), sizeof(desc->mTag)};
    case HIPTENSOR_OPERATION_DESCRIPTOR_SCALAR_TYPE:
        return std::pair{static_cast<void*>(&desc->mScalarType), sizeof(desc->mScalarType)};
    case HIPTENSOR_OPERATION_DESCRIPTOR_FLOPS:
        return std::pair{static_cast<void*>(&desc->mFlops), sizeof(desc->mFlops)};
    case HIPTENSOR_OPERATION_DESCRIPTOR_MOVED_BYTES:
        return std::pair{static_cast<void*>(&desc->mMovedBytes), sizeof(desc->mMovedBytes)};
    case HIPTENSOR_OPERATION_DESCRIPTOR_PADDING_LEFT:
        return std::pair{static_cast<void*>(desc->mPaddingLeft.data()),
                         desc->mPaddingLeft.size() * sizeof(uint32_t)};
    case HIPTENSOR_OPERATION_DESCRIPTOR_PADDING_RIGHT:
        return std::pair{static_cast<void*>(desc->mPaddingRight.data()),
                         desc->mPaddingRight.size() * sizeof(uint32_t)};
    case HIPTENSOR_OPERATION_DESCRIPTOR_PADDING_VALUE:
        return std::pair{static_cast<void*>(desc->mPaddingValue.data()),
                         desc->mPaddingValue.size()};
    default:
        return std::nullopt;
    }
}

hiptensorStatus_t
    hiptensorOperationDescriptorSetAttribute(const hiptensorHandle_t                 handle,
                                             hiptensorOperationDescriptor_t          desc,
                                             hiptensorOperationDescriptorAttribute_t attr,
                                             const void*                             buf,
                                             size_t                                  sizeInBytes)
try
{
    constexpr auto apiFuncName = "hiptensorOperationDescriptorSetAttribute";
    if(auto status = checkAttributeObject(apiFuncName, handle, desc, "desc");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    auto storage = operationDescriptorAttribute(desc, attr);
    if(!storage)
    {
        return HIPTENSOR_STATUS_NOT_SUPPORTED;
    }

    auto [value, size] = *storage;
    if(auto status = checkAttributeBuffer(apiFuncName, attr, buf, sizeInBytes, size);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    if(size > 0)
    {
        std::memcpy(value, buf, size);
    }
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorOperationDescriptorSetAttribute");
}

hiptensorStatus_t
    hiptensorOperationDescriptorGetAttribute(const hiptensorHandle_t                 handle,
                                             hiptensorOperationDescriptor_t          desc,
                                             hiptensorOperationDescriptorAttribute_t attr,
                                             void*                                   buf,
                                             size_t                                  sizeInBytes)
try
{
    constexpr auto apiFuncName = "hiptensorOperationDescriptorGetAttribute";
    if(auto status = checkAttributeObject(apiFuncName, handle, desc, "desc");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    auto storage = operationDescriptorAttribute(desc, attr);
    if(!storage)
    {
        return HIPTENSOR_STATUS_NOT_SUPPORTED;
    }

    auto [value, size] = *storage;
    if(auto status = checkAttributeBuffer(apiFuncName, attr, buf, sizeInBytes, size);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    if(size > 0)
    {
        std::memcpy(buf, value, size);
    }
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorOperationDescriptorGetAttribute");
}

hiptensorStatus_t hiptensorCreatePermutation(const hiptensorHandle_t            handle,
                                             hiptensorOperationDescriptor_t*    desc,
                                             const hiptensorTensorDescriptor_t  descA,
                                             const int32_t                      modeA[],
                                             hiptensorOperator_t                opA,
                                             const hiptensorTensorDescriptor_t  descB,
                                             const int32_t                      modeB[],
                                             const hiptensorComputeDescriptor_t descCompute)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, desc);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descB);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA, modeA);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descB, modeB);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    auto modeAV = std::vector<int32_t>(modeA, modeA + descA->mLengths.size());
    auto modeBV = std::vector<int32_t>(modeB, modeB + descB->mLengths.size());

    if(auto status = checkElementwiseModes("hiptensorCreatePermutation",
                                           modeAV,
                                           descA->mLengths,
                                           "A",
                                           modeBV,
                                           descB->mLengths,
                                           "B");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    if(auto status = hiptensor::checkComputeDescriptor("hiptensorCreatePermutation", descCompute);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    if(auto status = hiptensor::checkUnaryOperator("hiptensorCreatePermutation", opA, "opA");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    auto descGuard = hiptensor::OutputGuard(desc, new hiptensorOperationDescriptor());

    (*desc)->mTag        = 0u;
    (*desc)->mScalarType = *hiptensor::convertToHipTensorDataType(descCompute);
    (*desc)->mFlops      = 0.0f;
    (*desc)->mMovedBytes = 0.0f;
    (*desc)->mPaddingLeft.assign(descB->mLengths.size(), 0u);
    (*desc)->mPaddingRight.assign(descB->mLengths.size(), 0u);
    (*desc)->mPaddingValue.assign(hiptensor::hiptensorDataTypeSize(descB->mType), 0u);

    (*desc)->mOperationType   = HIPTENSOR_PERMUTATION;
    (*desc)->mContractionOpId = 0;

    (*desc)->mDescA       = descA;
    (*desc)->mModeA       = std::move(modeAV);
    (*desc)->mOpA         = opA;
    (*desc)->mDescB       = descB;
    (*desc)->mModeB       = std::move(modeBV);
    (*desc)->mOpB         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescC       = nullptr;
    (*desc)->mModeC       = {};
    (*desc)->mOpC         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescD       = nullptr;
    (*desc)->mModeD       = {};
    (*desc)->mOpD         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescE       = nullptr;
    (*desc)->mModeE       = {};
    (*desc)->mOpAC        = HIPTENSOR_OP_IDENTITY;
    (*desc)->mOpABC       = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescCompute = descCompute;

    descGuard.commit();
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreatePermutation");
}

hiptensorStatus_t hiptensorCreateElementwiseBinary(const hiptensorHandle_t            handle,
                                                   hiptensorOperationDescriptor_t*    desc,
                                                   const hiptensorTensorDescriptor_t  descA,
                                                   const int32_t                      modeA[],
                                                   hiptensorOperator_t                opA,
                                                   const hiptensorTensorDescriptor_t  descC,
                                                   const int32_t                      modeC[],
                                                   hiptensorOperator_t                opC,
                                                   const hiptensorTensorDescriptor_t  descD,
                                                   const int32_t                      modeD[],
                                                   hiptensorOperator_t                opAC,
                                                   const hiptensorComputeDescriptor_t descCompute)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, desc);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descC);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descD);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA, modeA);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descC, modeC);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descD, modeD);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    auto modeAV = std::vector<int32_t>(modeA, modeA + descA->mLengths.size());
    auto modeCV = std::vector<int32_t>(modeC, modeC + descC->mLengths.size());
    auto modeDV = std::vector<int32_t>(modeD, modeD + descD->mLengths.size());

    for(auto const& [inModes, inDesc, inName] :
        {std::tuple{&modeAV, descA, "A"}, std::tuple{&modeCV, descC, "C"}})
    {
        if(auto status = checkElementwiseModes("hiptensorCreateElementwiseBinary",
                                               *inModes,
                                               inDesc->mLengths,
                                               inName,
                                               modeDV,
                                               descD->mLengths,
                                               "D");
           status != HIPTENSOR_STATUS_SUCCESS)
        {
            return status;
        }
    }

    if(auto status
       = hiptensor::checkComputeDescriptor("hiptensorCreateElementwiseBinary", descCompute);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    for(auto const& [op, opName] : {std::pair{opA, "opA"}, std::pair{opC, "opC"}})
    {
        if(auto status
           = hiptensor::checkUnaryOperator("hiptensorCreateElementwiseBinary", op, opName);
           status != HIPTENSOR_STATUS_SUCCESS)
        {
            return status;
        }
    }

    if(auto status
       = hiptensor::checkBinaryOperator("hiptensorCreateElementwiseBinary", opAC, "opAC");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    auto descGuard = hiptensor::OutputGuard(desc, new hiptensorOperationDescriptor());

    (*desc)->mTag        = 0u;
    (*desc)->mScalarType = *hiptensor::convertToHipTensorDataType(descCompute);
    (*desc)->mFlops      = 0.0f;
    (*desc)->mMovedBytes = 0.0f;
    (*desc)->mPaddingLeft.assign(descD->mLengths.size(), 0u);
    (*desc)->mPaddingRight.assign(descD->mLengths.size(), 0u);
    (*desc)->mPaddingValue.assign(hiptensor::hiptensorDataTypeSize(descD->mType), 0u);

    (*desc)->mOperationType   = HIPTENSOR_ELEMENTWISE_BINARY;
    (*desc)->mContractionOpId = 0;

    (*desc)->mDescA       = descA;
    (*desc)->mModeA       = std::move(modeAV);
    (*desc)->mOpA         = opA;
    (*desc)->mDescB       = nullptr;
    (*desc)->mModeB       = {};
    (*desc)->mOpB         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescC       = descC;
    (*desc)->mModeC       = std::move(modeCV);
    (*desc)->mOpC         = opC;
    (*desc)->mDescD       = descD;
    (*desc)->mModeD       = std::move(modeDV);
    (*desc)->mOpD         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescE       = nullptr;
    (*desc)->mModeE       = {};
    (*desc)->mOpAC        = opAC;
    (*desc)->mOpABC       = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescCompute = descCompute;

    descGuard.commit();
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreateElementwiseBinary");
}

hiptensorStatus_t hiptensorCreateElementwiseTrinary(const hiptensorHandle_t            handle,
                                                    hiptensorOperationDescriptor_t*    desc,
                                                    const hiptensorTensorDescriptor_t  descA,
                                                    const int32_t                      modeA[],
                                                    hiptensorOperator_t                opA,
                                                    const hiptensorTensorDescriptor_t  descB,
                                                    const int32_t                      modeB[],
                                                    hiptensorOperator_t                opB,
                                                    const hiptensorTensorDescriptor_t  descC,
                                                    const int32_t                      modeC[],
                                                    hiptensorOperator_t                opC,
                                                    const hiptensorTensorDescriptor_t  descD,
                                                    const int32_t                      modeD[],
                                                    hiptensorOperator_t                opAB,
                                                    hiptensorOperator_t                opABC,
                                                    const hiptensorComputeDescriptor_t descCompute)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, desc);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descB);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descC);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descD);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA, modeA);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descB, modeB);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descC, modeC);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descD, modeD);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    auto modeAV = std::vector<int32_t>(modeA, modeA + descA->mLengths.size());
    auto modeBV = std::vector<int32_t>(modeB, modeB + descB->mLengths.size());
    auto modeCV = std::vector<int32_t>(modeC, modeC + descC->mLengths.size());
    auto modeDV = std::vector<int32_t>(modeD, modeD + descD->mLengths.size());

    for(auto const& [inModes, inDesc, inName] : {std::tuple{&modeAV, descA, "A"},
                                                 std::tuple{&modeBV, descB, "B"},
                                                 std::tuple{&modeCV, descC, "C"}})
    {
        if(auto status = checkElementwiseModes("hiptensorCreateElementwiseTrinary",
                                               *inModes,
                                               inDesc->mLengths,
                                               inName,
                                               modeDV,
                                               descD->mLengths,
                                               "D");
           status != HIPTENSOR_STATUS_SUCCESS)
        {
            return status;
        }
    }

    if(auto status
       = hiptensor::checkComputeDescriptor("hiptensorCreateElementwiseTrinary", descCompute);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    for(auto const& [op, opName] :
        {std::pair{opA, "opA"}, std::pair{opB, "opB"}, std::pair{opC, "opC"}})
    {
        if(auto status
           = hiptensor::checkUnaryOperator("hiptensorCreateElementwiseTrinary", op, opName);
           status != HIPTENSOR_STATUS_SUCCESS)
        {
            return status;
        }
    }

    for(auto const& [op, opName] : {std::pair{opAB, "opAB"}, std::pair{opABC, "opABC"}})
    {
        if(auto status
           = hiptensor::checkBinaryOperator("hiptensorCreateElementwiseTrinary", op, opName);
           status != HIPTENSOR_STATUS_SUCCESS)
        {
            return status;
        }
    }

    auto descGuard = hiptensor::OutputGuard(desc, new hiptensorOperationDescriptor());

    (*desc)->mTag        = 0u;
    (*desc)->mScalarType = *hiptensor::convertToHipTensorDataType(descCompute);
    (*desc)->mFlops      = 0.0f;
    (*desc)->mMovedBytes = 0.0f;
    (*desc)->mPaddingLeft.assign(descD->mLengths.size(), 0u);
    (*desc)->mPaddingRight.assign(descD->mLengths.size(), 0u);
    (*desc)->mPaddingValue.assign(hiptensor::hiptensorDataTypeSize(descD->mType), 0u);

    (*desc)->mOperationType   = HIPTENSOR_ELEMENTWISE_TRINARY;
    (*desc)->mContractionOpId = 0;

    (*desc)->mDescA       = descA;
    (*desc)->mModeA       = std::move(modeAV);
    (*desc)->mOpA         = opA;
    (*desc)->mDescB       = descB;
    (*desc)->mModeB       = std::move(modeBV);
    (*desc)->mOpB         = opB;
    (*desc)->mDescC       = descC;
    (*desc)->mModeC       = std::move(modeCV);
    (*desc)->mOpC         = opC;
    (*desc)->mDescD       = descD;
    (*desc)->mModeD       = std::move(modeDV);
    (*desc)->mOpD         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescE       = nullptr;
    (*desc)->mModeE       = {};
    (*desc)->mOpAC        = opAB;
    (*desc)->mOpABC       = opABC;
    (*desc)->mDescCompute = descCompute;

    descGuard.commit();
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreateElementwiseTrinary");
}

hiptensorStatus_t hiptensorCreateReduction(const hiptensorHandle_t            handle,
                                           hiptensorOperationDescriptor_t*    desc,
                                           const hiptensorTensorDescriptor_t  descA,
                                           const int32_t                      modeA[],
                                           hiptensorOperator_t                opA,
                                           const hiptensorTensorDescriptor_t  descC,
                                           const int32_t                      modeC[],
                                           hiptensorOperator_t                opC,
                                           const hiptensorTensorDescriptor_t  descD,
                                           const int32_t                      modeD[],
                                           hiptensorOperator_t                opReduce,
                                           const hiptensorComputeDescriptor_t descCompute)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, desc);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descC);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descD);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA, modeA);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descC, modeC);
    CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descD, modeD);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    auto modeAV = std::vector<int32_t>(modeA, modeA + descA->mLengths.size());
    auto modeCV = std::vector<int32_t>(modeC, modeC + descC->mLengths.size());
    auto modeDV = std::vector<int32_t>(modeD, modeD + descD->mLengths.size());

    if(auto status = checkReductionModes(
           "hiptensorCreateReduction", *descA, modeAV, *descC, modeCV, *descD, modeDV);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    if(auto status = hiptensor::checkComputeDescriptor("hiptensorCreateReduction", descCompute);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    for(auto const& [op, opName] : {std::pair{opA, "opA"}, std::pair{opC, "opC"}})
    {
        if(auto status = hiptensor::checkUnaryOperator("hiptensorCreateReduction", op, opName);
           status != HIPTENSOR_STATUS_SUCCESS)
        {
            return status;
        }
    }

    if(auto status
       = hiptensor::checkBinaryOperator("hiptensorCreateReduction", opReduce, "opReduce");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    auto descGuard = hiptensor::OutputGuard(desc, new hiptensorOperationDescriptor());

    (*desc)->mTag        = 0u;
    (*desc)->mScalarType = *hiptensor::convertToHipTensorDataType(descCompute);
    (*desc)->mFlops      = 0.0f;
    (*desc)->mMovedBytes = 0.0f;
    (*desc)->mPaddingLeft.assign(descD->mLengths.size(), 0u);
    (*desc)->mPaddingRight.assign(descD->mLengths.size(), 0u);
    (*desc)->mPaddingValue.assign(hiptensor::hiptensorDataTypeSize(descD->mType), 0u);

    (*desc)->mOperationType   = HIPTENSOR_REDUCTION;
    (*desc)->mContractionOpId = 0;

    (*desc)->mDescA       = descA;
    (*desc)->mModeA       = std::move(modeAV);
    (*desc)->mOpA         = opA;
    (*desc)->mDescB       = nullptr;
    (*desc)->mModeB       = {};
    (*desc)->mOpB         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescC       = descC;
    (*desc)->mModeC       = std::move(modeCV);
    (*desc)->mOpC         = opC;
    (*desc)->mDescD       = descD;
    (*desc)->mModeD       = std::move(modeDV);
    (*desc)->mOpD         = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescE       = nullptr;
    (*desc)->mModeE       = {};
    (*desc)->mOpAC        = opReduce;
    (*desc)->mOpABC       = HIPTENSOR_OP_IDENTITY;
    (*desc)->mDescCompute = descCompute;

    descGuard.commit();
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreateReduction");
}

hiptensorStatus_t contractionCreatePlanPreference(const hiptensorHandle_t   handle,
                                                  hiptensorPlanPreference_t pref,
                                                  hiptensorAlgo_t           algo,
                                                  hiptensorJitMode_t        jitMode);

hiptensorStatus_t hiptensorCreatePlanPreference(const hiptensorHandle_t    handle,
                                                hiptensorPlanPreference_t* pref,
                                                hiptensorAlgo_t            algo,
                                                hiptensorJitMode_t         jitMode)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, pref);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    *pref = new hiptensorPlanPreference();

    (*pref)->mAutotuneMode     = HIPTENSOR_AUTOTUNE_MODE_NONE;
    (*pref)->mCacheMode        = HIPTENSOR_CACHE_MODE_PEDANTIC;
    (*pref)->mIncrementalCount = 0;
    (*pref)->mKernelRank       = 0;
    (*pref)->mJit              = jitMode;

    (*pref)->mSelectionAlgorithm = algo;
    (*pref)->mSolution.store(nullptr);

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreatePlanPreference");
}

hiptensorStatus_t hiptensorDestroyPlanPreference(hiptensorPlanPreference_t pref)
{
    delete pref;
    return HIPTENSOR_STATUS_SUCCESS;
}

// The storage of a plan preference attribute and its size in bytes. Empty for an unknown
// attribute.
static std::optional<std::pair<void*, size_t>>
    planPreferenceAttribute(hiptensorPlanPreference_t pref, hiptensorPlanPreferenceAttribute_t attr)
{
    switch(attr)
    {
    case HIPTENSOR_PLAN_PREFERENCE_AUTOTUNE_MODE:
        return std::pair{static_cast<void*>(&pref->mAutotuneMode), sizeof(pref->mAutotuneMode)};
    case HIPTENSOR_PLAN_PREFERENCE_CACHE_MODE:
        return std::pair{static_cast<void*>(&pref->mCacheMode), sizeof(pref->mCacheMode)};
    case HIPTENSOR_PLAN_PREFERENCE_INCREMENTAL_COUNT:
        return std::pair{static_cast<void*>(&pref->mIncrementalCount),
                         sizeof(pref->mIncrementalCount)};
    case HIPTENSOR_PLAN_PREFERENCE_ALGO:
        return std::pair{static_cast<void*>(&pref->mSelectionAlgorithm),
                         sizeof(pref->mSelectionAlgorithm)};
    case HIPTENSOR_PLAN_PREFERENCE_KERNEL_RANK:
        return std::pair{static_cast<void*>(&pref->mKernelRank), sizeof(pref->mKernelRank)};
    case HIPTENSOR_PLAN_PREFERENCE_JIT:
        return std::pair{static_cast<void*>(&pref->mJit), sizeof(pref->mJit)};
    default:
        return std::nullopt;
    }
}

hiptensorStatus_t hiptensorPlanPreferenceSetAttribute(const hiptensorHandle_t            handle,
                                                      hiptensorPlanPreference_t          pref,
                                                      hiptensorPlanPreferenceAttribute_t attr,
                                                      const void*                        buf,
                                                      size_t sizeInBytes)
try
{
    constexpr auto apiFuncName = "hiptensorPlanPreferenceSetAttribute";
    if(auto status = checkAttributeObject(apiFuncName, handle, pref, "pref");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    auto storage = planPreferenceAttribute(pref, attr);
    if(!storage)
    {
        return HIPTENSOR_STATUS_NOT_SUPPORTED;
    }

    auto [value, size] = *storage;
    if(auto status = checkAttributeBuffer(apiFuncName, attr, buf, sizeInBytes, size);
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    std::memcpy(value, buf, size);
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorPlanPreferenceSetAttribute");
}

hiptensorStatus_t hiptensorPlanGetAttribute(const hiptensorHandle_t  handle,
                                            const hiptensorPlan_t    plan,
                                            hiptensorPlanAttribute_t attr,
                                            void*                    buf,
                                            size_t                   sizeInBytes)
try
{
    constexpr auto apiFuncName = "hiptensorPlanGetAttribute";
    if(auto status = checkAttributeObject(apiFuncName, handle, plan, "plan");
       status != HIPTENSOR_STATUS_SUCCESS)
    {
        return status;
    }

    switch(attr)
    {
    case HIPTENSOR_PLAN_REQUIRED_WORKSPACE:
        if(auto status = checkAttributeBuffer(
               apiFuncName, attr, buf, sizeInBytes, sizeof(plan->mRequiredWorkspace));
           status != HIPTENSOR_STATUS_SUCCESS)
        {
            return status;
        }
        std::memcpy(buf, &plan->mRequiredWorkspace, sizeInBytes);
        return HIPTENSOR_STATUS_SUCCESS;
    default:
        return HIPTENSOR_STATUS_NOT_SUPPORTED;
    }
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorPlanGetAttribute");
}

hiptensorStatus_t hiptensorEstimateWorkspaceSize(const hiptensorHandle_t              handle,
                                                 const hiptensorOperationDescriptor_t desc,
                                                 const hiptensorPlanPreference_t      planPref,
                                                 const hiptensorWorksizePreference_t  workspacePref,
                                                 uint64_t* workspaceSizeEstimate)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, desc);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, workspaceSizeEstimate);
    if(checkResult == HIPTENSOR_STATUS_SUCCESS
       && (desc->mOperationType == HIPTENSOR_CONTRACTION
           || desc->mOperationType == HIPTENSOR_CONTRACTION_TRINARY))
    {
        // Contraction estimates depend on the preference on every backend.
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, planPref);
    }
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    // The backend a plan of this operation would select estimates its workspace.
    hiptensor::backend::EstimateContext context;
    context.handle        = handle;
    context.desc          = desc;
    context.planPref      = planPref;
    context.workspacePref = workspacePref;
    return hiptensor::backend::estimateWorkspace(context, *workspaceSizeEstimate);
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorEstimateWorkspaceSize");
}

hiptensorStatus_t hiptensorCreatePlan(const hiptensorHandle_t              handle,
                                      hiptensorPlan_t*                     plan,
                                      const hiptensorOperationDescriptor_t desc,
                                      const hiptensorPlanPreference_t      pref,
                                      uint64_t                             workspaceSizeLimit)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, plan);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, desc);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, pref);
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    // Owned here until it is returned, so a failed plan creation frees it and leaves *plan as is.
    auto            ownedPlan   = std::make_unique<hiptensorPlan>();
    hiptensorPlan_t newPlan     = ownedPlan.get();
    newPlan->mRequiredWorkspace = workspaceSizeLimit;

    // Deep-copy the tensor descriptors referenced by the operation descriptor
    if(desc->mDescA)
    {
        newPlan->mOwnedDescA = std::make_unique<hiptensorTensorDescriptor>(*desc->mDescA);
    }
    if(desc->mDescB)
    {
        newPlan->mOwnedDescB = std::make_unique<hiptensorTensorDescriptor>(*desc->mDescB);
    }
    if(desc->mDescC)
    {
        newPlan->mOwnedDescC = std::make_unique<hiptensorTensorDescriptor>(*desc->mDescC);
    }
    if(desc->mDescD)
    {
        newPlan->mOwnedDescD = std::make_unique<hiptensorTensorDescriptor>(*desc->mDescD);
    }
    if(desc->mDescE)
    {
        newPlan->mOwnedDescE = std::make_unique<hiptensorTensorDescriptor>(*desc->mDescE);
    }

    newPlan->mOwnedOpDesc         = std::make_unique<hiptensorOperationDescriptor>(*desc);
    newPlan->mOwnedOpDesc->mDescA = newPlan->mOwnedDescA.get();
    newPlan->mOwnedOpDesc->mDescB = newPlan->mOwnedDescB.get();
    newPlan->mOwnedOpDesc->mDescC = newPlan->mOwnedDescC.get();
    newPlan->mOwnedOpDesc->mDescD = newPlan->mOwnedDescD.get();
    newPlan->mOwnedOpDesc->mDescE = newPlan->mOwnedDescE.get();

    newPlan->mOwnedPref = std::make_unique<hiptensorPlanPreference>(*pref);

    newPlan->mOpDesc = newPlan->mOwnedOpDesc.get();
    newPlan->mPref   = newPlan->mOwnedPref.get();

    // The backend is selected and prepared now, for every operation. The plan keeps its own copy
    // of the descriptors, so the problem the backend checks is the one every execution runs.
    auto status = hiptensor::backend::createPlanBackend(handle, newPlan, workspaceSizeLimit);
    if(status == HIPTENSOR_STATUS_SUCCESS)
    {
        *plan = ownedPlan.release();
    }
    return status;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorCreatePlan");
}

hiptensorStatus_t hiptensorDestroyPlan(hiptensorPlan_t plan)
{
    delete plan;
    return HIPTENSOR_STATUS_SUCCESS;
}

const char* hiptensorGetErrorString(const hiptensorStatus_t error)
{
    // Log API access. The string is returned even if logging throws (e.g. from the logger
    // callback).
    try
    {
        char msg[128];
        snprintf(
            msg, sizeof(msg), "error=0x%0*llX", 2 * (int)sizeof(void*), (unsigned long long)error);
        hiptensor::Logger::instance()->logAPITrace("hiptensorGetErrorString", msg);
    }
    catch(...)
    {
    }

    if(error == HIPTENSOR_STATUS_SUCCESS)
        return "HIPTENSOR_STATUS_SUCCESS";
    else if(error == HIPTENSOR_STATUS_NOT_INITIALIZED)
        return "HIPTENSOR_STATUS_NOT_INITIALIZED";
    else if(error == HIPTENSOR_STATUS_ALLOC_FAILED)
        return "HIPTENSOR_STATUS_ALLOC_FAILED";
    else if(error == HIPTENSOR_STATUS_INVALID_VALUE)
        return "HIPTENSOR_STATUS_INVALID_VALUE";
    else if(error == HIPTENSOR_STATUS_ARCH_MISMATCH)
        return "HIPTENSOR_STATUS_ARCH_MISMATCH";
    else if(error == HIPTENSOR_STATUS_EXECUTION_FAILED)
        return "HIPTENSOR_STATUS_EXECUTION_FAILED";
    else if(error == HIPTENSOR_STATUS_INTERNAL_ERROR)
        return "HIPTENSOR_STATUS_INTERNAL_ERROR";
    else if(error == HIPTENSOR_STATUS_NOT_SUPPORTED)
        return "HIPTENSOR_STATUS_NOT_SUPPORTED";
    else if(error == HIPTENSOR_STATUS_CK_ERROR)
        return "HIPTENSOR_STATUS_CK_ERROR";
    else if(error == HIPTENSOR_STATUS_HIP_ERROR)
        return "HIPTENSOR_STATUS_HIP_ERROR";
    else if(error == HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE)
        return "HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE";
    else if(error == HIPTENSOR_STATUS_INSUFFICIENT_DRIVER)
        return "HIPTENSOR_STATUS_INSUFFICIENT_DRIVER";
    else if(error == HIPTENSOR_STATUS_IO_ERROR)
        return "HIPTENSOR_STATUS_IO_ERROR";
    else
        return "HIPTENSOR_STATUS_UNKNOWN";
}

hiptensorStatus_t hiptensorLoggerSetCallback(hiptensorLoggerCallback_t callback)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API access
    char msg[128];
    snprintf(msg,
             sizeof(msg),
             "callback=0x%0*llX",
             2 * (int)sizeof(void*),
             (unsigned long long)callback);
    logger->logAPITrace("hiptensorLoggerSetCallback", msg);

    // Check logger callback result
    auto loggerResult = logger->setCallback(callback);
    if(loggerResult != Logger::Status_t::SUCCESS)
    {
        snprintf(msg,
                 sizeof(msg),
                 "Error : logger set callback not successful (%s)",
                 logger->statusString(loggerResult));
        logger->logError("hiptensorLoggerSetCallback", msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorLoggerSetCallback");
}

hiptensorStatus_t hiptensorLoggerSetFile(FILE* file)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API access
    char msg[128];
    snprintf(msg, sizeof(msg), "file=0x%0*llX", 2 * (int)sizeof(void*), (unsigned long long)file);
    logger->logAPITrace("hiptensorLoggerSetFile", msg);

    // Check logger callback result
    auto loggerResult = logger->writeToStream(file);
    if(loggerResult != Logger::Status_t::SUCCESS)
    {
        snprintf(msg,
                 sizeof(msg),
                 "Error : logger set file not successful (%s)",
                 logger->statusString(loggerResult));
        logger->logError("hiptensorLoggerSetFile", msg);
        return HIPTENSOR_STATUS_IO_ERROR;
    }

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorLoggerSetFile");
}

hiptensorStatus_t hiptensorLoggerOpenFile(const char* logFile)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API trace
    char msg[2048];
    snprintf(msg, sizeof(msg), "logFile=%s", logFile);
    logger->logAPITrace("hiptensorLoggerOpenFile", msg);

    // Check logger open file result
    auto loggerResult = logger->openFileStream(logFile);
    if(loggerResult != Logger::Status_t::SUCCESS)
    {
        snprintf(msg, sizeof(msg), "fileName=%s (%s)", logFile, logger->statusString(loggerResult));
        logger->logError("hiptensorLoggerOpenFile", msg);
        return HIPTENSOR_STATUS_IO_ERROR;
    }

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorLoggerOpenFile");
}

hiptensorStatus_t hiptensorLoggerSetLevel(hiptensorLogLevel_t level)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API trace
    char msg[128];
    snprintf(msg, sizeof(msg), "log level=0x%02X", (unsigned int)level);
    logger->logAPITrace("hiptensorLoggerSetLevel", msg);

    // Check logger level
    auto loggerResult = logger->setLogLevel(Logger::LogLevel_t(level));
    if(loggerResult != Logger::Status_t::SUCCESS)
    {
        snprintf(msg,
                 sizeof(msg),
                 "level=0x%02X (%s)",
                 (unsigned int)level,
                 logger->statusString(loggerResult));
        logger->logError("hiptensorLoggerSetLevel", msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorLoggerSetLevel");
}

hiptensorStatus_t hiptensorLoggerSetMask(int32_t mask)
try
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();

    // Log API trace
    char msg[128];
    snprintf(msg, sizeof(msg), "mask=0x%02X", (unsigned int)mask);
    logger->logAPITrace("hiptensorLoggerSetMask", msg);

    // Check for logger error
    auto loggerResult = logger->setLogMask(mask);
    if(loggerResult != Logger::Status_t::SUCCESS)
    {
        snprintf(msg,
                 sizeof(msg),
                 "mask=0x%02X (%s)",
                 (unsigned int)mask,
                 logger->statusString(loggerResult));
        logger->logError("hiptensorLoggerSetMask", msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorLoggerSetMask");
}

hiptensorStatus_t hiptensorLoggerForceDisable()
try
{
    // Log API trace
    auto& logger = hiptensor::Logger::instance();
    logger->logAPITrace("hiptensorLoggerForceDisable", "Logging Disabled");
    logger->disable();
    return HIPTENSOR_STATUS_SUCCESS;
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorLoggerForceDisable");
}

int hiptensorGetHiprtVersion()
try
{
    // Log API trace
    auto& logger = hiptensor::Logger::instance();
    logger->logAPITrace("hiptensorGetHiprtVersion", "");

    int  version   = 0;
    auto hipResult = hipRuntimeGetVersion(&version);
    if(hipResult != hipError_t::hipSuccess)
    {
        char msg[256];
        snprintf(msg, sizeof(msg), "Hip error: (%s)", hipGetErrorString(hipResult));
        logger->logError("hiptensorGetHiprtVersion", msg);
        return -1;
    }

    return version;
}
catch(...)
{
    hiptensor::statusFromException("hiptensorGetHiprtVersion");
    return -1;
}

size_t hiptensorGetVersion()
{
    return HIPTENSOR_MAJOR_VERSION * 1e6 + HIPTENSOR_MINOR_VERSION * 1e3 + HIPTENSOR_PATCH_VERSION;
}
