#include "algorithm.h"

#include <array>

using hipconv::ConvAlgorithm;
using hipconv::ConvKernelGroup;
using hipconv::ConvParams;

extern const ConvKernelGroup cook_toom_f43_cdna5_kernels;

namespace
{

bool is_applicable(const ConvParams& par)
{
    return par.groups == 1 && par.kw >= 3;
}

constexpr std::array<const ConvKernelGroup*, 1> kernel_groups = {
    &cook_toom_f43_cdna5_kernels,
};

} // namespace

// Host-only: the device linker must not see this object or its function pointer.
#ifndef __HIP_DEVICE_COMPILE__
extern const ConvAlgorithm fast_cdna5{is_applicable, kernel_groups};
#endif
