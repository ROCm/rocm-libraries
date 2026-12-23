#include "algorithm.h"

#include <array>

using hipconv::ConvAlgorithm;
using hipconv::ConvKernelGroup;
using hipconv::ConvParams;

// Symbols defined by autoshard
extern const ConvKernelGroup direct_cdna5_kernels;
extern const ConvKernelGroup direct_wgrad_cdna5_kernels;
extern const ConvKernelGroup stem_cdna5_kernels;

namespace
{

// Each kernel checks the dilation it supports itself.
bool is_applicable(const ConvParams&)
{
    return true;
}

constexpr std::array<const ConvKernelGroup*, 3> kernel_groups = {
    &direct_cdna5_kernels,
    &direct_wgrad_cdna5_kernels,
    &stem_cdna5_kernels,
};

} // namespace

// Host-only: the device linker must not see this object or its function pointer.
#ifndef __HIP_DEVICE_COMPILE__
extern const ConvAlgorithm direct_cdna5{is_applicable, kernel_groups};
#endif
