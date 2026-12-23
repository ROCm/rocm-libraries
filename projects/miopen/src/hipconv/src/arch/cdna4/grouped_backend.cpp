#include "algorithm.h"

#include <array>

using hipconv::ConvAlgorithm;
using hipconv::ConvKernelGroup;
using hipconv::ConvParams;

extern const ConvKernelGroup grouped_pointwise_cdna4_kernels;
extern const ConvKernelGroup grouped_pointwise_wgrad_cdna4_kernels;
extern const ConvKernelGroup grouped_4c_cdna4_kernels;
extern const ConvKernelGroup grouped_4c_wgrad_cdna4_kernels;
extern const ConvKernelGroup grouped_4c_wgrad_tf32_cdna4_kernels;
extern const ConvKernelGroup grouped_8c_cdna4_kernels;
extern const ConvKernelGroup grouped_8c_wgrad_cdna4_kernels;
extern const ConvKernelGroup grouped_8c_wgrad_tf32_cdna4_kernels;
extern const ConvKernelGroup grouped_16c_cdna4_kernels;
extern const ConvKernelGroup grouped_16c_wgrad_cdna4_kernels;
extern const ConvKernelGroup grouped_16c_wgrad_tf32_cdna4_kernels;
extern const ConvKernelGroup grouped_32c_cdna4_kernels;
extern const ConvKernelGroup grouped_32c_wgrad_cdna4_kernels;
extern const ConvKernelGroup grouped_32c_wgrad_tf32_cdna4_kernels;

namespace
{

bool is_applicable(const ConvParams& par)
{
    if(par.groups == 1)
        return false;
    return par.dilation_h == 1 && par.dilation_w == 1;
}

constexpr std::array<const ConvKernelGroup*, 14> kernel_groups = {
    &grouped_32c_cdna4_kernels,
    &grouped_32c_wgrad_cdna4_kernels,
    &grouped_32c_wgrad_tf32_cdna4_kernels,
    &grouped_16c_cdna4_kernels,
    &grouped_16c_wgrad_cdna4_kernels,
    &grouped_16c_wgrad_tf32_cdna4_kernels,
    &grouped_8c_cdna4_kernels,
    &grouped_8c_wgrad_cdna4_kernels,
    &grouped_8c_wgrad_tf32_cdna4_kernels,
    &grouped_4c_cdna4_kernels,
    &grouped_4c_wgrad_cdna4_kernels,
    &grouped_4c_wgrad_tf32_cdna4_kernels,
    &grouped_pointwise_cdna4_kernels,
    &grouped_pointwise_wgrad_cdna4_kernels,
};

} // namespace

// Host-only: the device linker must not see this object or its function pointer.
#ifndef __HIP_DEVICE_COMPILE__
extern const ConvAlgorithm grouped_cdna4{is_applicable, kernel_groups};
#endif
