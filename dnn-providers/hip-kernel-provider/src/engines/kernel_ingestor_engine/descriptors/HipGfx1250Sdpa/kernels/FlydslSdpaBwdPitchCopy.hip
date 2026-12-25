// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "FlydslSdpaBwdPitchCopyContract.hpp"
#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <limits>

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
template <int Width>
constexpr int paddedWidth = Width == 406 ? 416 : (Width + 7) / 8 * 8;

constexpr int64_t BLOCK = 256;

template <int Width, bool Pack>
__device__ __forceinline__ void copyRowsImpl(BwdPitchCopyArgs args)
{
    constexpr int64_t PADDED = paddedWidth<Width>;
    constexpr int64_t PITCH = Pack ? PADDED : Width;
    const auto role = blockIdx.y;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                          + static_cast<int64_t>(threadIdx.x);
    if(index < static_cast<int64_t>(args.rows[role]) * PITCH)
    {
        const int64_t row = index / PITCH;
        const int64_t col = index % PITCH;
        if constexpr(Pack)
        {
            args.destination[role][index]
                = col < Width ? args.source[role][row * static_cast<int64_t>(Width) + col] : 0;
        }
        else
        {
            args.destination[role][index] = args.source[role][row * PADDED + col];
        }
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#define HKP_DEFINE_PITCH_COPY_KERNEL(W)                                            \
    extern "C" __global__ __launch_bounds__(256) void hkp_bwd_pitch_pack_##W(      \
        hip_kernel_provider::kernel_ingestor_engine::BwdPitchCopyArgs args)        \
    {                                                                              \
        hip_kernel_provider::kernel_ingestor_engine::copyRowsImpl<W, true>(args);  \
    }                                                                              \
    extern "C" __global__ __launch_bounds__(256) void hkp_bwd_pitch_unpack_##W(    \
        hip_kernel_provider::kernel_ingestor_engine::BwdPitchCopyArgs args)        \
    {                                                                              \
        hip_kernel_provider::kernel_ingestor_engine::copyRowsImpl<W, false>(args); \
    }

HKP_DEFINE_PITCH_COPY_KERNEL(59)
HKP_DEFINE_PITCH_COPY_KERNEL(111)
HKP_DEFINE_PITCH_COPY_KERNEL(203)
HKP_DEFINE_PITCH_COPY_KERNEL(406)
#undef HKP_DEFINE_PITCH_COPY_KERNEL
