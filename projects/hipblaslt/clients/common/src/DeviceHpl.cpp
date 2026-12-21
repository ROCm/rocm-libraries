// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipblaslt/client/DeviceHpl.hpp>

#include <algorithm>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hostnumerics/InitializationPolicy.hpp>
#include <roc/hostnumerics/detail/counter_random.hpp>

namespace hipblaslt::client
{
    namespace
    {
        template <typename T>
        __global__ void generateHpl(T* destination, size_t elements, int32_t blocks, uint64_t seed)
        {
            using namespace roc::hostnumerics::detail;
            for(size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
                index += size_t(gridDim.x) * blockDim.x)
            {
                const auto bits
                    = counterRandom(seed, generation_random_domain_version_1::realComponent, index);
                const float value = static_cast<float>(uniformRealFromMantissa(
                    bits >> 11, hostnumerics::hplLowerBound, hostnumerics::hplUpperBound));
                for(int32_t block = 0; block < blocks; ++block)
                    destination[size_t(block) * elements + index] = T(value);
            }
        }
    } // namespace

    hipError_t generateDenseHplInput(void*       destination,
                                     hipDataType type,
                                     size_t      elements,
                                     int32_t     blocks,
                                     uint64_t    seed,
                                     hipStream_t stream)
    {
        if(elements == 0 || blocks == 0)
            return hipSuccess;
        constexpr unsigned threads = 256;
        const unsigned     grid
            = static_cast<unsigned>(std::min<size_t>(1 + (elements - 1) / threads, 4096));
        if(type == HIP_R_32F)
            generateHpl<<<grid, threads, 0, stream>>>(
                static_cast<float*>(destination), elements, blocks, seed);
        else if(type == HIP_R_16BF)
            generateHpl<<<grid, threads, 0, stream>>>(
                static_cast<hip_bfloat16*>(destination), elements, blocks, seed);
        else
            return hipErrorInvalidValue;
        return hipGetLastError();
    }
} // namespace hipblaslt::client
