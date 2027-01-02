#include "algorithm.h"

#include <array>

using hipconv::ConvAlgorithm;
using hipconv::ConvKernelGroup;
using hipconv::ConvParams;

// Symbols defined by autoshard
extern const ConvKernelGroup stream_pointwise_cdna5_kernels;
extern const ConvKernelGroup stream_pointwise_wgrad_cdna5_kernels;

namespace
{

bool is_applicable(const ConvParams& par)
{
    return par.kh == 1 && par.kw == 1 && par.kd == 1;
}

constexpr std::array<const ConvKernelGroup*, 2> kernel_groups = {
    &stream_pointwise_cdna5_kernels,
    &stream_pointwise_wgrad_cdna5_kernels,
};

} // namespace

// Host-only: the device linker must not see this object or its function pointer.
#ifndef __HIP_DEVICE_COMPILE__
extern const ConvAlgorithm stream_cdna5{is_applicable, kernel_groups};
#endif
