#pragma once

#include "internal_api.h"

#include <cstdint>

namespace hipconv
{

// What the compiler gave one GPU kernel, as the AMDGPU metadata of its code object records it.
// The generated kernel resource table of a GPU library holds one for each kernel of the library.
// See docs/kernel-resources.md.
struct KernelResources
{
    // Vector registers per lane. On gfx90a and later these include the accumulation registers.
    std::uint32_t vgprs;
    std::uint32_t sgprs;
    // Static LDS bytes of a workgroup.
    std::uint32_t lds_bytes;
    // Scratch bytes per lane, which are the spills and the stack.
    std::uint32_t scratch_bytes;
    // The largest workgroup the kernel was compiled for, from its launch bounds.
    std::uint32_t max_flat_workgroup_size;
};

// The resources of the kernel whose host handle is `handle`, the value `&kernel<...>` has in host
// code; nullptr if the table has no such kernel.
//
// Defined by the generated table of a GPU library, so only a source that is compiled into such a
// library may call it. HIPCONV_INTERNAL_API: an unoptimized shared-library build can emit a
// family's vtable and inline get_launch_cost methods into a test binary rather than the library,
// so the lookup they call has to stay visible across that boundary too.
HIPCONV_INTERNAL_API const KernelResources* find_kernel_resources(const void* handle);

} // namespace hipconv
