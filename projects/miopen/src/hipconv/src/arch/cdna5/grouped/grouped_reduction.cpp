#include "reduction.hpp"
#include "types.h"
#include <hip/hip_runtime.h>

namespace hipconv::cdna5
{

template <typename DwT>
__global__ void conv2d_grouped_multi_g_wgrad_reduce_cdna5(DwT* __restrict__ dW,
                                                          const float* __restrict__ partials,
                                                          int num_partitions,
                                                          unsigned long long dW_total)
{
    const unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(e >= dW_total)
        return;
    float sum = 0.0f;
    for(int p = 0; p < num_partitions; p++)
        sum += partials[(unsigned long long)p * dW_total + e];
    dW[e] = static_cast<DwT>(sum);
}

template __global__ void
conv2d_grouped_multi_g_wgrad_reduce_cdna5<float>(float*, const float*, int, unsigned long long);
template __global__ void
conv2d_grouped_multi_g_wgrad_reduce_cdna5<fp16_t>(fp16_t*, const float*, int, unsigned long long);
template __global__ void
conv2d_grouped_multi_g_wgrad_reduce_cdna5<bf16_t>(bf16_t*, const float*, int, unsigned long long);

} // namespace hipconv::cdna5
