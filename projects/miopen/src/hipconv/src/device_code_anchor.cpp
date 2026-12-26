#include <hip/hip_runtime.h>

namespace hipconv
{

// Never launched: has_device_code checks whether this kernel's code object loads on a device.
__global__ void device_code_anchor() {}

const void* device_code_anchor_address()
{
    return reinterpret_cast<const void*>(&device_code_anchor);
}

} // namespace hipconv
