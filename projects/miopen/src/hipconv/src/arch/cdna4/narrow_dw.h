#pragma once

#include "hipconv/conv_params.hpp"
#include "conv_kernel.h"
#include "hip_util.h"
#include "mathutil.h"
#include "packed_ops.h"
#include "types.h"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace hipconv::cdna4
{

constexpr unsigned ROUND_THREADS = 256;

// A wgrad kernel that sums dW with fp32 atomics sums a 16-bit dW in the workspace and rounds it
// once, so it carries one rounding rather than one per atomic.
//
// Each thread rounds four elements; the last takes the n % 4 that do not fill a vector.
template <typename T>
__global__ void round_dw_cdna4(T* __restrict__ dw, const float* __restrict__ sum, size_t n)
{
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if(i + 4 <= n)
        *reinterpret_cast<packed_vec_t<T, 4>*>(dw + i) =
            packed_convert<T>(*reinterpret_cast<const packed_vec_t<float, 4>*>(sum + i));
    else
        for(size_t j = i; j < n; ++j)
            dw[j] = static_cast<T>(sum[j]);
}

// Workgroups of round_dw_cdna4 over n elements.
inline unsigned round_blocks(size_t n)
{
    return static_cast<unsigned>(divup(divup(n, size_t{4}), size_t{ROUND_THREADS}));
}

inline size_t dw_elems(const ConvParams& par)
{
    return (size_t)par.k * par.kd * par.kh * par.kw * par.channels_per_group();
}

inline size_t narrow_dw_workspace(const ConvParams& par)
{
    return par.weight_grad_type == DataType::fp32 ? 0 : dw_elems(par) * sizeof(float);
}

// The launch cost of run_fp32_sum_wgrad: zero the fp32 sum, run `conv`, which adds partial dW
// into the sum atomically, and round a 16-bit dW.
inline LaunchCost fp32_sum_wgrad_cost(const ConvParams& par, const PassCost& conv)
{
    const size_t n          = dw_elems(par);
    const double fp32_bytes = static_cast<double>(n) * sizeof(float);
    LaunchCost cost;
    cost.add({.kind = "memset", .bytes_written = fp32_bytes});
    cost.add(conv);
    if(par.weight_grad_type == DataType::fp32)
        return cost;
    const unsigned blocks = round_blocks(n);
    cost.add({.kind          = "round",
              .grid          = blocks,
              .block         = ROUND_THREADS,
              .tasks         = blocks,
              .other_flops   = static_cast<double>(n),
              .bytes_read    = fp32_bytes,
              .bytes_written = static_cast<double>(n * sizeof_data_type(par.weight_grad_type))});
    return cost;
}

// Zero the fp32 sum, have run() accumulate into it, and round it into dW if dW is 16-bit.
template <typename Run>
void run_fp32_sum_wgrad(const ConvParams& par,
                        void* out,
                        void* workspace,
                        hipStream_t stream,
                        Run&& run)
{
    const size_t n  = dw_elems(par);
    const bool fp32 = par.weight_grad_type == DataType::fp32;
    if(!fp32 && workspace == nullptr)
        throw HipError(hipErrorInvalidValue, "a 16-bit dW summed in fp32 needs a workspace");
    float* const sum = static_cast<float*>(fp32 ? out : workspace);
    HIP_CHECK(hipMemsetAsync(sum, 0, n * sizeof(float), stream));
    run(sum);
    if(fp32)
        return;
    const unsigned blocks = round_blocks(n);
    if(par.weight_grad_type == DataType::bf16)
        round_dw_cdna4<<<blocks, ROUND_THREADS, 0, stream>>>(static_cast<bf16_t*>(out), sum, n);
    else
        round_dw_cdna4<<<blocks, ROUND_THREADS, 0, stream>>>(static_cast<fp16_t*>(out), sum, n);
}

} // namespace hipconv::cdna4
