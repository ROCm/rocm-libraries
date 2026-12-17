// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefValidatorHelpers.hpp>

#include <string>

namespace hipdnn_gpu_ref
{
namespace detail
{

std::vector<std::string> buildValidatorDefines(const char* dataType, const char* computeType)
{
    std::vector<std::string> defines;
    defines.emplace_back(std::string("-DDATA_TYPE=") + dataType);
    defines.emplace_back(std::string("-DCOMPUTE_TYPE=") + computeType);
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(VALIDATOR_BLOCK_SIZE));
    return defines;
}

bool launchFlagValidatorKernel(hipFunction_t function, int64_t totalElements, ValidatorArgs& args)
{
    return launchKernelWithZeroedResult(
               function, totalElements, args, &ValidatorArgs::failureFlag, VALIDATOR_BLOCK_SIZE)
           == 0;
}

} // namespace detail
} // namespace hipdnn_gpu_ref
