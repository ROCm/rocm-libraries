// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "FlydslSdpaBwdPitchCopy.hpp"
#include <hip/hip_runtime.h>

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
template <int Width>
constexpr int paddedWidth = Width == 406 ? 416 : (Width + 7) / 8 * 8;

constexpr int BLOCK = 256;

template <int Width, bool Pack>
__global__ void copyRows(BwdPitchCopyArgs args)
{
    constexpr int padded = paddedWidth<Width>;
    constexpr int pitch = Pack ? padded : Width;
    const auto role = blockIdx.y;
    const auto index = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < args.rows[role] * pitch)
    {
        const auto row = index / pitch;
        const auto col = index % pitch;
        if constexpr(Pack)
        {
            args.destination[role][index] = col < Width ? args.source[role][row * Width + col] : 0;
        }
        else
        {
            args.destination[role][index] = args.source[role][row * padded + col];
        }
    }
}

template <int Width, bool Pack>
void copy(hipStream_t stream, const BwdPitchCopyArgs& args)
{
    constexpr int roles = Pack ? 5 : 3;
    constexpr int pitch = Pack ? paddedWidth<Width> : Width;
    int maxRows = 0;
    for(int i = 0; i < roles; ++i)
    {
        maxRows = maxRows < args.rows[i] ? args.rows[i] : maxRows;
    }
    const dim3 grid((maxRows * pitch + BLOCK - 1) / BLOCK, roles);
    copyRows<Width, Pack><<<grid, BLOCK, 0, stream>>>(args);
}

template <int Width>
hipError_t copy(hipStream_t stream, const BwdPitchCopyArgs& args, bool pack)
{
    if(pack)
    {
        copy<Width, true>(stream, args);
    }
    else
    {
        copy<Width, false>(stream, args);
    }
    return hipGetLastError();
}
} // namespace

hipError_t
    launchBwdPitchCopy(int width, hipStream_t stream, const BwdPitchCopyArgs& args, bool pack)
{
    switch(width)
    {
    case 59:
        return copy<59>(stream, args, pack);
    case 111:
        return copy<111>(stream, args, pack);
    case 203:
        return copy<203>(stream, args, pack);
    case 406:
        return copy<406>(stream, args, pack);
    default:
        return hipErrorInvalidValue;
    }
}
} // namespace hip_kernel_provider::kernel_ingestor_engine
