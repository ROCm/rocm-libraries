// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime_api.h>

#include <cstdlib>
#include <dlfcn.h>

// Linked only into Linux shared-build tests that can interpose this HIP symbol.
extern "C" hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attribute, int device)
{
    if(attribute == hipDeviceAttributeNumberOfXccs && std::getenv("HIPBLASLT_TEST_MOCK_FOUR_XCDS"))
    {
        *value = 4;
        return hipSuccess;
    }

    static const auto real = reinterpret_cast<decltype(&hipDeviceGetAttribute)>(
        dlsym(RTLD_NEXT, "hipDeviceGetAttribute"));
    return real ? real(value, attribute, device) : hipErrorNotInitialized;
}
