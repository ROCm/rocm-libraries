#include "kernel_resources.h"

namespace hipconv
{

// Stands in for the generated kernel resource table of a platform whose compiled objects
// kernel_resources_gen cannot read: it reads ELF, and a Windows object is COFF.
//
// Every kernel's occupancy is then unknown, which get_launch_cost reports as 0 waves per SIMD, as
// it does for a kernel the table lacks.
const KernelResources* find_kernel_resources(const void* /*handle*/)
{
    return nullptr;
}

} // namespace hipconv
