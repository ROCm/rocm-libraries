#pragma once

// CDNA4 grouped 1x1 weight gradient at 2, 4 or 8 channels and as many filters per group.
//
// The reduction runs over the pixels and reads X and dY once at under G FLOPs per byte, so like
// grouped_pointwise it runs on the VALU and is bound by HBM alone. Each workgroup sums every
// gridDim-th block of pixels in registers and LDS into a partial of dW in the workspace, and a
// second kernel sums the partials in a fixed order, so dW is the same from run to run.

#include "config.hpp"
#include "config_desc.hpp"
#include "config_table.hpp"
#include "../pointwise_layout.h"
#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "../../narrow_dw.h"
#include "conv_kernel.h"
#include "hip_util.h"
#include "input_type_dispatch.h"
#include "launch_params.h"
#include "resident_waves.h"
#include "packed_ops.h"
#include "types.h"
#include "hipconv/conv_params.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace hipconv::cdna4::grouped_pointwise_wgrad
{

using namespace pointwise_layout;

using bunnies::uint32x4;

template <typename T>
__device__ inline packed_vec_t<float, VEC> to_float(uint32x4 raw)
{
    return packed_convert<float>(__builtin_bit_cast(packed_vec_t<T, VEC>, raw));
}

// A workgroup writes a whole C * G partial of dW however few pixels it summed, so a small layer
// takes one workgroup per 128 KiB of X and dY rather than one per CU: n1_h16_w16_c2048 at 8c ran
// 16 us on 256 workgroups and 11-12 us on 16-64, the reduction included.
constexpr int64_t WGRAD_BYTES_PER_WG = 128 * 1024;
constexpr int WGRAD_MIN_WGS          = 8;

// Blocks of rows(par) pixels, which the workgroups take in turn.
inline int64_t pixel_blocks(const ConvParams& par)
{
    return (pixels(par) + rows(par) - 1) / rows(par);
}

inline int wgrad_wgs(const Config& cfg, const ConvParams& par, int cu_count)
{
    const int64_t blocks = pixel_blocks(par);
    const int64_t bytes =
        2 * pixels(par) * par.c * static_cast<int64_t>(sizeof_data_type(par.input_type));
    const int64_t by_bytes = (bytes + WGRAD_BYTES_PER_WG - 1) / WGRAD_BYTES_PER_WG;
    const int64_t wgs      = std::max(std::min<int64_t>(blocks, WGRAD_MIN_WGS), by_bytes);
    return static_cast<int>(std::min<int64_t>(wgs, int64_t{cu_count} * cfg.wgs_per_cu));
}

// Bytes of the fp32 partials of dW that `wgs` workgroups write to the workspace.
inline size_t partials_bytes(int wgs, const ConvParams& par)
{
    return static_cast<size_t>(wgs) * dw_elems(par) * sizeof(float);
}

// Steps that fold `height` rows pairwise into one.
inline int fold_steps(int height)
{
    int steps = 0;
    for(; height > 1; height = (height + 1) / 2)
        ++steps;
    return steps;
}

// Wgrad: the pixels one lane sums in its own accumulator.
inline int64_t wgrad_chain(const Config& cfg, const ConvParams& par, int cu_count)
{
    const int64_t stride = int64_t{wgrad_wgs(cfg, par, cu_count)} * rows(par);
    return (pixels(par) + stride - 1) / stride;
}

// dW[gG+i][j] = sum over pixels of dy[gG+i] x[gG+j]; a lane's VEC*G sums are dW's elements
// VEC*G*slot onward, in order. Workgroup b stores its sum as partial b of the workspace.
//
// The workgroups walk the pixels interleaved, a block of rows each in turn, so the ones in flight
// read one contiguous stretch. Contiguous ranges per workgroup started 256 streams a range apart,
// and ran up to 1.2x slower depending on how the range aliased across the DRAM channels.
template <typename T, int G, int UNROLL>
__global__ __launch_bounds__(BLOCK) void grouped_pointwise_wgrad_cdna4(const T* __restrict__ x,
                                                                       const T* __restrict__ dy,
                                                                       float* __restrict__ part,
                                                                       int64_t num_pixels)
{
    const int lanes   = static_cast<int>(blockDim.x);
    const int height  = static_cast<int>(blockDim.y);
    const int slot    = static_cast<int>(threadIdx.x);
    const int row     = static_cast<int>(threadIdx.y);
    const int64_t beg = static_cast<int64_t>(blockIdx.x) * height + row;
    const int64_t inc = static_cast<int64_t>(gridDim.x) * height;

    float acc[VEC * G] = {};
    // Takes the raw loads, so the prefetch below does not wait on them to convert.
    auto add = [&](uint32x4 x_raw, uint32x4 dy_raw) {
        const auto xv = to_float<T>(x_raw);
        const auto dv = to_float<T>(dy_raw);
#pragma unroll
        for(int g = 0; g < VEC / G; ++g)
#pragma unroll
            for(int i = 0; i < G; ++i)
#pragma unroll
                for(int j = 0; j < G; ++j)
                    acc[(g * G + i) * G + j] += dv[g * G + i] * xv[g * G + j];
    };

    // Software-pipelined: the next step's loads issue before this step's math, so a wave always
    // has 2 * UNROLL loads in flight. Without it the wave drained its loads every step, and the
    // small layers ran latency-bound at 5.6 TB/s.
    const int64_t step        = UNROLL * inc;
    const uint32x4* const xs  = reinterpret_cast<const uint32x4*>(x);
    const uint32x4* const dys = reinterpret_cast<const uint32x4*>(dy);
    uint32x4 xv[UNROLL], dv[UNROLL];
    auto fetch = [&](int64_t first) {
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            const int64_t pix = first + u * inc;
            const int64_t at  = pix * lanes + slot;
            xv[u]             = pix < num_pixels ? __builtin_nontemporal_load(xs + at) : uint32x4{};
            dv[u] = pix < num_pixels ? __builtin_nontemporal_load(dys + at) : uint32x4{};
        }
    };
    fetch(beg);
    for(int64_t pix = beg; pix < num_pixels; pix += step)
    {
        uint32x4 xc[UNROLL], dc[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            xc[u] = xv[u];
            dc[u] = dv[u];
        }
        if(pix + step < num_pixels)
            fetch(pix + step);
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
            add(xc[u], dc[u]);
    }

    // The rows fold pairwise, the upper half onto the lower, in log2(height) steps with every row
    // busy: summed serially, a few lanes of a small C's 256 rows doubled the kernel's time.
    using f32x4      = packed_vec_t<float, 4>;
    constexpr int Q4 = VEC * G / 4;
    __shared__ f32x4 fold[BLOCK / 2 * Q4];
    for(int s = height; s > 1;)
    {
        const int h = (s + 1) / 2;
        if(row >= h && row < s)
#pragma unroll
            for(int q = 0; q < Q4; ++q)
                fold[((row - h) * Q4 + q) * lanes + slot] =
                    f32x4{acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]};
        __syncthreads();
        if(row < s - h)
#pragma unroll
            for(int q = 0; q < Q4; ++q)
            {
                const f32x4 v = fold[(row * Q4 + q) * lanes + slot];
#pragma unroll
                for(int k = 0; k < 4; ++k)
                    acc[4 * q + k] += v[k];
            }
        __syncthreads();
        s = h;
    }
    if(row != 0)
        return;
    f32x4* const out =
        reinterpret_cast<f32x4*>(part + static_cast<int64_t>(blockIdx.x) * lanes * VEC * G) +
        slot * Q4;
#pragma unroll
    for(int q = 0; q < Q4; ++q)
        out[q] = f32x4{acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]};
}

constexpr int WAVE = bunnies::arch_cdna4::wave_size;

// Waves splitting the partials, which meet in LDS: dW is too small to fill the GPU by itself.
constexpr int REDUCE_SLICES = 8;

// dW = the sum of the wgrad workgroups' partials, each slice's in order and then the slices'.
// A lane sums four consecutive elements of dW; elems4 is dW's element count over four.
template <typename dw_t>
__global__ __launch_bounds__(REDUCE_SLICES* WAVE) void grouped_pointwise_reduce_cdna4(
    dw_t* __restrict__ dw,
    const float* __restrict__ part,
    int elems4,
    int parts)
{
    using f32x4 = packed_vec_t<float, 4>;
    __shared__ f32x4 slice_sum[REDUCE_SLICES][WAVE];
    const int lane         = bunnies::lane_id();
    const int slice        = bunnies::wave_id();
    const int i            = static_cast<int>(blockIdx.x) * WAVE + lane;
    const f32x4* const src = reinterpret_cast<const f32x4*>(part);

    // Several partials in flight at once: one accumulator walked serially waits a memory round
    // trip per partial.
    constexpr int U = 4;
    f32x4 acc[U]    = {};
    if(i < elems4)
    {
        int p = slice;
        for(; p + (U - 1) * REDUCE_SLICES < parts; p += U * REDUCE_SLICES)
#pragma unroll
            for(int u = 0; u < U; ++u)
                acc[u] += src[static_cast<int64_t>(p + u * REDUCE_SLICES) * elems4 + i];
        for(; p < parts; p += REDUCE_SLICES)
            acc[0] += src[static_cast<int64_t>(p) * elems4 + i];
    }
    slice_sum[slice][lane] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    __syncthreads();
    if(slice != 0 || i >= elems4)
        return;
    f32x4 sum = slice_sum[0][lane];
#pragma unroll
    for(int s = 1; s < REDUCE_SLICES; ++s)
        sum += slice_sum[s][lane];
    if constexpr(std::is_same_v<dw_t, float>)
        reinterpret_cast<f32x4*>(dw)[i] = sum;
    else
        reinterpret_cast<packed_vec_t<dw_t, 4>*>(dw)[i] = packed_convert<dw_t>(sum);
}

inline unsigned reduce_blocks(const ConvParams& par)
{
    const int elems4 = static_cast<int>(dw_elems(par) / 4);
    return static_cast<unsigned>((elems4 + WAVE - 1) / WAVE);
}

// The launch runs a wgrad pass that writes one fp32 partial of dW per workgroup, then a reduce
// pass that sums the partials.
//
// A task is one block of rows(par) pixels. Each lane adds cfg.unroll pixels per step, at
// VEC × group_size products each, and pixels past the last are counted. The workgroup then sums
// its rows pairwise.
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              const LaunchParams& lp,
                              int cu_count,
                              const KernelResources* conv_resources,
                              const KernelResources* reduce_resources)
{
    const int wgs        = static_cast<int>(lp.grid.x);
    const int height     = rows(par);
    const int64_t px     = pixels(par);
    const int64_t inc    = int64_t{wgs} * height;
    const int64_t step   = cfg.unroll * inc;
    const double steps   = static_cast<double>(inc * (px / step) + std::min(px % step, inc));
    const double elems   = static_cast<double>(dw_elems(par));
    const double partial = static_cast<double>(partials_bytes(wgs, par));
    const unsigned block = lp.block_size.x * lp.block_size.y;

    LaunchCost cost;
    cost.add({.kind           = "conv",
              .grid           = static_cast<std::uint32_t>(wgs),
              .block          = block,
              .tasks          = static_cast<std::uint64_t>(pixel_blocks(par)),
              .waves_per_simd = resident_waves_per_simd(
                  compiled_waves_per_simd(conv_resources, block), wgs, block, cu_count),
              .other_flops = steps * cfg.unroll * slots(par) * VEC * cfg.group_size * 2.0 +
                             static_cast<double>(wgs) * (height - 1) * elems,
              .bytes_read    = 2.0 * px * par.c * sizeof_data_type(par.input_type),
              .bytes_written = partial});
    const unsigned blocks           = reduce_blocks(par);
    constexpr unsigned reduce_block = REDUCE_SLICES * WAVE;
    cost.add({.kind  = "reduce",
              .grid  = blocks,
              .block = reduce_block,
              .tasks = blocks,
              .waves_per_simd =
                  resident_waves_per_simd(compiled_waves_per_simd(reduce_resources, reduce_block),
                                          blocks,
                                          reduce_block,
                                          cu_count),
              .other_flops   = (wgs - 1.0) * elems,
              .bytes_read    = partial,
              .bytes_written = elems * sizeof_data_type(par.weight_grad_type)});
    return cost;
}

// Call `f.template operator()<D>()` with the element type of dW. launch_impl and kernel_handles
// both dispatch on dW's type through it.
template <class F>
void dispatch_dw_type(DataType type, F&& f)
{
    if(type == DataType::fp32)
        f.template operator()<float>();
    else if(type == DataType::bf16)
        f.template operator()<bf16_t>();
    else
        f.template operator()<fp16_t>();
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device& /*dev*/,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    // `in` is X and `wei` carries dY; the workgroups' partials go to the workspace.
    if(workspace == nullptr)
        throw HipError(hipErrorInvalidValue, "grouped_pointwise_wgrad needs a workspace");
    float* const part = static_cast<float*>(workspace);
    const int elems4  = static_cast<int>(dw_elems(par) / 4);
    const int parts   = static_cast<int>(lp.grid.x);
    auto typed        = [&]<DataType DT>() {
        using T = ToType<DT>;
        grouped_pointwise_wgrad_cdna4<T, cfg.group_size, cfg.unroll>
            <<<lp.grid, lp.block_size, 0, stream>>>(
                static_cast<const T*>(in), static_cast<const T*>(wei), part, pixels(par));
    };
    auto reduce = [&]<typename D>() {
        grouped_pointwise_reduce_cdna4<D><<<reduce_blocks(par), REDUCE_SLICES * WAVE, 0, stream>>>(
            static_cast<D*>(out), part, elems4, parts);
    };
    dispatch_half_type(par.input_type, typed);
    dispatch_dw_type(par.weight_grad_type, reduce);
}

// The kernels launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        handles.main =
            kernel_handle(grouped_pointwise_wgrad_cdna4<ToType<DT>, cfg.group_size, cfg.unroll>);
    });
    dispatch_dw_type(par.weight_grad_type, [&]<typename D>() {
        handles.reduce = kernel_handle(grouped_pointwise_reduce_cdna4<D>);
    });
    return handles;
}

class Grouped_Pointwise_Wgrad_ConvKernel : public ConvKernel
{
public:
    constexpr Grouped_Pointwise_Wgrad_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : ConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "grouped_pointwise_wgrad";

    std::string_view name() const override { return FAMILY; }

    Algorithm algorithm() const override { return Algorithm::Grouped; }

    KVDescriptor config_descriptor() const override { return config_fields(cfg_); }

    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }

    // dW is fp32, or the operand type, which the reduction rounds to once.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        if(par.direction != Direction::Wgrad || !serves(par))
            return false;
        return par.weight_grad_type == DataType::fp32 || par.weight_grad_type == par.input_type;
    }

    bool is_valid_config(const Device& /*dev*/, const ConvParams& par) const override
    {
        return par.channels_per_group() == cfg_.group_size;
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        LaunchParams lp;
        lp.block_size = dim3(slots(par), rows(par), 1);
        lp.grid       = dim3(static_cast<unsigned>(wgrad_wgs(cfg_, par, dev.cu_count)), 1, 1);
        return lp;
    }

    size_t get_workspace_size(const Device& dev, const ConvParams& par) const override
    {
        return partials_bytes(wgrad_wgs(cfg_, par, dev.cu_count), par);
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        const KernelHandles kernels = launched_kernels(dev, par);
        return grouped_pointwise_wgrad::launch_cost(cfg_,
                                                    par,
                                                    get_launch_params(dev, par),
                                                    dev.cu_count,
                                                    resources_of(kernels.main),
                                                    resources_of(kernels.reduce));
    }

    // A lane chains its pixels, the workgroup folds its rows, then a slice sums its partials and
    // the reduction the slices.
    ReductionShape get_reduction_shape(const Device& dev, const ConvParams& par) const override
    {
        const int wgs = wgrad_wgs(cfg_, par, dev.cu_count);
        return {.instruction_k = 1,
                .chain         = static_cast<size_t>(wgrad_chain(cfg_, par, dev.cu_count)),
                .partials =
                    static_cast<size_t>(fold_steps(rows(par)) +
                                        (wgs + REDUCE_SLICES - 1) / REDUCE_SLICES + REDUCE_SLICES)};
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::grouped_pointwise_wgrad
